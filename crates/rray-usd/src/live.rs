//! Live edits: an interactive session's scene changed in memory, as Arnold's
//! IPR takes them, rather than loaded again. Kept when loading with
//! `SessionOptions::live`: the scene layer, the plain objects and USD
//! instances the top level is built from, the lights. An edit updates the
//! scene layer first, then rebuilds only what it touches:
//!
//! - a **transform**: the prim's objects placed anew, the top-level BVH built
//!   again around the same BLASes (and a light or camera moved);
//! - **visibility**: the prim's objects and lights in or out;
//! - a **light's attributes**: that light again, the light set again;
//! - the **RenderSettings'** attributes;
//! - a mesh's **points**, **point keys** (deformation blur) or **primvars**:
//!   that mesh built again (its BLASes), then the top level;
//! - a **shader's** inputs: its material compiled again (textures already
//!   loaded are reused), every slot using it replaced.
//!
//! Anything else (a path it can't map, an instance, a connection changed,
//! curves' points), it answers "load again" ([`Session::apply`] returns false).

use std::collections::HashSet;
use std::sync::Arc;

use rray_render::geom::{Blas, InstancingInput, Scene, SceneMotion};
use rray_render::lights::{LightDesc, LightSet};
use rray_scene as rs;

use rray_render::texturing::TextureKey;

use crate::links::Links;
use crate::session::Session;
use crate::{Ctx, KeptScene, M4};

/// A value an edit sets, by its USD attribute's name.
#[derive(Clone, Debug, PartialEq)]
pub enum LiveValue {
    Bool(bool),
    Int(i64),
    Ints(Vec<i64>),
    Float(f64),
    Floats(Vec<f64>),
    Token(String),
}

impl LiveValue {
    fn float(&self) -> Option<f64> {
        match self {
            LiveValue::Bool(b) => Some(*b as i32 as f64),
            LiveValue::Int(i) => Some(*i as f64),
            LiveValue::Float(f) => Some(*f),
            LiveValue::Ints(v) if v.len() == 1 => Some(v[0] as f64),
            LiveValue::Floats(v) if v.len() == 1 => Some(v[0]),
            _ => None,
        }
    }

    fn floats(&self) -> Option<Vec<f64>> {
        match self {
            LiveValue::Floats(v) => Some(v.clone()),
            LiveValue::Ints(v) => Some(v.iter().map(|&i| i as f64).collect()),
            _ => None,
        }
    }

    fn shader_value(&self) -> rs::ShaderValue {
        match self {
            LiveValue::Bool(b) => rs::ShaderValue::Bool(*b),
            LiveValue::Int(i) => rs::ShaderValue::Int(*i as i32),
            LiveValue::Float(f) => rs::ShaderValue::Float(*f as f32),
            LiveValue::Ints(v) => match v.as_slice() {
                [a, b] => rs::ShaderValue::Vec2([*a as f32, *b as f32]),
                [a, b, c] => rs::ShaderValue::Vec3([*a as f32, *b as f32, *c as f32]),
                _ => rs::ShaderValue::Int(v.first().copied().unwrap_or(0) as i32),
            },
            LiveValue::Floats(v) => match v.as_slice() {
                [a, b] => rs::ShaderValue::Vec2([*a as f32, *b as f32]),
                [a, b, c] => rs::ShaderValue::Vec3([*a as f32, *b as f32, *c as f32]),
                [a, b, c, d] => rs::ShaderValue::Vec4([*a as f32, *b as f32, *c as f32, *d as f32]),
                _ => rs::ShaderValue::Float(v.first().copied().unwrap_or(0.0) as f32),
            },
            LiveValue::Token(t) => rs::ShaderValue::String(t.clone()),
        }
    }
}

/// An edit, by prim path (the layer's).
#[derive(Clone, Debug, PartialEq)]
pub enum LiveEdit {
    /// Its world matrix, rows as USD writes them (translation last), in the
    /// stage's space.
    Transform { path: String, rows: [[f64; 4]; 4] },
    Visible { path: String, visible: bool },
    /// A light's attributes, by their USD names (`inputs:intensity`).
    Attributes { path: String, values: Vec<(String, LiveValue)> },
    /// The RenderSettings' attributes (`resolution`, `rray:samplesPerPixel`).
    Settings(Vec<(String, LiveValue)>),
    /// A mesh's points, as many as it had.
    Points { path: String, points: Arc<Vec<[f32; 3]>> },
    /// A mesh's points over the shutter: keys evenly from open to close.
    PointKeys { path: String, keys: Vec<Arc<Vec<[f32; 3]>>> },
    /// A mesh's primvars, set (added, or replacing one of the same name).
    Primvars { path: String, primvars: Vec<LivePrimvar> },
}

/// A primvar a live edit sets: its values, one per point, face or face corner.
#[derive(Clone, Debug, PartialEq)]
pub struct LivePrimvar {
    pub name: String,
    pub interpolation: LiveInterp,
    pub values: LiveValues,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiveInterp {
    Vertex,
    Uniform,
    FaceVarying,
    Constant,
}

#[derive(Clone, Debug, PartialEq)]
pub enum LiveValues {
    Int(Arc<Vec<i32>>),
    Float(Arc<Vec<f32>>),
    Float2(Arc<Vec<[f32; 2]>>),
    Float3(Arc<Vec<[f32; 3]>>),
}

/// What an interactive session keeps for live edits.
pub(crate) struct Live {
    scene: rs::Scene,
    root: M4,
    to_working: [[f32; 3]; 3],
    time: f64,
    /// Plain objects as built (id, BLAS, object→world) and each one's prim
    objects: Vec<(u32, Arc<Blas>, Option<[f32; 12]>)>,
    object_paths: Vec<String>,
    /// Each plain object's prim's world when it was placed last
    placed: Vec<M4>,
    instancing: Option<InstancingInput>,
    motion: SceneMotion,
    links: Links,
    link_maps: Vec<Vec<u16>>,
    /// The lights as built (name = prim path)
    lights: Vec<LightDesc>,
    /// Hidden prims (their subtrees are)
    hidden: HashSet<String>,
    /// How to build each plain mesh again, by prim path
    meshes: std::collections::HashMap<String, crate::LiveMesh>,
    materials: Materials,
}

/// What compiling a material again needs: the table's keys (`mat:<path>`),
/// each plain object's entry in the table, the textures loaded, the layer
/// (for MaterialX documents it references) and the working space.
pub(crate) struct Materials {
    pub keys: Vec<String>,
    pub objects: Vec<usize>,
    pub textures: std::collections::HashMap<TextureKey, Arc<rray_render::texturing::Texture>>,
    pub layer: std::path::PathBuf,
    pub working_space: rray_color::ColorSpace,
}

impl Live {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        kept: KeptScene,
        time: f64,
        objects: Vec<(u32, Arc<Blas>, Option<[f32; 12]>)>,
        object_paths: Vec<String>,
        instancing: Option<InstancingInput>,
        motion: SceneMotion,
        links: Links,
        link_maps: Vec<Vec<u16>>,
        lights: Vec<LightDesc>,
        meshes: Vec<crate::LiveMesh>,
        materials: Materials,
    ) -> Live {
        let KeptScene { scene, root, to_working } = kept;
        let placed = object_paths.iter().map(|p| world_of(&scene, &root, p, time)).collect();
        let meshes = meshes.into_iter().map(|m| (m.path.clone(), m)).collect();
        Live { scene, root, to_working, time, objects, object_paths, placed, instancing, motion, links, link_maps, lights, hidden: HashSet::new(), meshes, materials }
    }

    /// The mesh at `path` built again from the scene layer (its points and
    /// primvars as they are now, `motion` keys if it deforms): its chunks'
    /// BLASes replaced. False when it can't be (not a plain mesh it kept).
    fn rebuild_mesh(&mut self, path: &str, motion: Option<(Vec<f32>, Vec<Vec<[f32; 3]>>)>) -> bool {
        let Some(info) = self.meshes.get(path).cloned() else { return false };
        let Some(rs::PrimKind::Mesh(m)) = rs::Path::new(path).ok().and_then(|p| self.scene.get(&p)).map(|q| &q.kind) else { return false };
        let Some(points) = m.points.at(self.time) else { return false };
        let Some(mut input) = crate::from_scene::mesh_input(m, self.time, points, motion) else { return false };
        input.displace = info.displace.clone();
        // Plain meshes are built in their prim's space (placed by a transform)
        let mut parts = crate::mesh::build_parts(crate::mesh::mesh_job(input, info.level, M4::identity(), info.opaque));
        let mut by_chunk: std::collections::BTreeMap<usize, rray_render::geom::Part> = Default::default();
        for (bucket, ci) in &info.chunks {
            let part = parts.get_mut(*bucket as usize).map(std::mem::take).unwrap_or_default();
            by_chunk.entry(*ci).or_default().append(part);
        }
        for (ci, part) in by_chunk {
            if let Some(o) = self.objects.get_mut(ci) {
                o.1 = Arc::new(Blas::build(vec![part]));
            }
        }
        true
    }

    fn is_hidden(&self, path: &str) -> bool {
        self.hidden.iter().any(|h| under(path, h))
    }
}

/// A prim's world matrix in the renderer's space, from the scene layer.
fn world_of(sc: &rs::Scene, root: &M4, path: &str, t: f64) -> M4 {
    match rs::Path::new(path) {
        Ok(p) => root * m4(&sc.world_xform_at(&p, t)),
        Err(_) => *root,
    }
}

/// USD row-vector matrix → column-vector.
fn m4(m: &rs::Mat4d) -> M4 {
    M4::from_fn(|r, c| m.0[c][r])
}

/// `path` is `at` or below it.
fn under(path: &str, at: &str) -> bool {
    path == at || at == "/" || (path.starts_with(at) && path.as_bytes().get(at.len()) == Some(&b'/'))
}

impl Session {
    /// Whether this session takes live edits (loaded with `SessionOptions::live`).
    pub fn is_live(&self) -> bool {
        self.live.is_some()
    }

    /// Apply `edits` in memory. `Ok(true)`: applied, render again; `Ok(false)`:
    /// one can't be (or the session isn't live), load the scene again.
    pub fn apply(&mut self, edits: &[LiveEdit]) -> Result<bool, String> {
        let Some(live) = self.live.as_mut() else { return Ok(false) };
        // Every edit checked first, so none is half applied
        let (mut top, mut lights) = (false, false);
        for e in edits {
            match e {
                LiveEdit::Transform { path, .. } | LiveEdit::Visible { path, .. } | LiveEdit::Attributes { path, .. } => {
                    let Some(kind) = kind_of(live, path, &self.cameras) else { return Ok(false) };
                    match (e, kind) {
                        (LiveEdit::Attributes { .. }, Kind::Light) => lights = true,
                        (LiveEdit::Attributes { .. }, Kind::Dome) => {}
                        (LiveEdit::Attributes { values, .. }, Kind::Shader(m)) => {
                            // Only inputs it has as values (not connections), in a material it uses
                            if !live.materials.keys.iter().any(|k| *k == format!("mat:{m}")) || !shader_takes(&live.scene, &m, path, values) {
                                return Ok(false);
                            }
                        }
                        (LiveEdit::Attributes { .. }, _) => return Ok(false),
                        (LiveEdit::Transform { .. }, Kind::Objects) => {
                            // Moving objects (motion blur keys) load again
                            let ids: Vec<u32> = live.object_paths.iter().enumerate().filter(|(_, p)| *p == path).map(|(i, _)| live.objects[i].0).collect();
                            if ids.iter().any(|id| live.motion.objects.contains_key(id)) {
                                return Ok(false);
                            }
                            top = true;
                        }
                        (LiveEdit::Transform { .. }, Kind::Light) | (LiveEdit::Visible { .. }, Kind::Light) => lights = true,
                        (LiveEdit::Transform { .. }, Kind::Dome) | (LiveEdit::Visible { .. }, Kind::Dome) => return Ok(false),
                        (LiveEdit::Transform { .. }, Kind::Camera) | (LiveEdit::Visible { .. }, Kind::Camera) => {}
                        (LiveEdit::Visible { .. }, Kind::Objects) => top = true,
                        (LiveEdit::Visible { .. }, Kind::Group) => (top, lights) = (true, true),
                        (_, Kind::Group) | (_, Kind::Nothing) => {}
                        // (handled below, by path)
                        _ => {}
                    }
                }
                // A mesh built again: only plain meshes it kept; colours that
                // pick a material (displayColor) load again
                LiveEdit::Points { path, .. } | LiveEdit::PointKeys { path, .. } => {
                    if !live.meshes.contains_key(path) {
                        return Ok(false);
                    }
                    top = true;
                }
                LiveEdit::Primvars { path, primvars } => {
                    if !live.meshes.contains_key(path) || primvars.iter().any(|p| matches!(p.name.as_str(), "displayColor" | "displayOpacity" | "normals")) {
                        return Ok(false);
                    }
                    top = true;
                }
                // Motion blur on or off changes what is read: load again
                LiveEdit::Settings(values) => {
                    if values.iter().any(|(n, _)| matches!(n.as_str(), "rray:motionBlur" | "disableMotionBlur" | "camera")) {
                        return Ok(false);
                    }
                }
            }
        }
        let mut recompile: std::collections::BTreeSet<String> = Default::default();
        for e in edits {
            match e {
                LiveEdit::Transform { path, rows } => {
                    let world = live.root * M4::from_fn(|r, c| rows[c][r]);
                    // The scene layer: the local transform that gives this world
                    if let Ok(p) = rs::Path::new(path) {
                        let parent = p.parent().map_or(M4::identity(), |q| m4(&live.scene.world_xform_at(&q, live.time)));
                        let local = parent.try_inverse().unwrap_or(M4::identity()) * (live.root.try_inverse().unwrap_or(M4::identity()) * world);
                        let rows_local = rs::Mat4d(std::array::from_fn(|r| std::array::from_fn(|c| local[(c, r)])));
                        live.scene.edit(&p, rs::Dirty::TRANSFORM, |prim| prim.local_xform = rs::Sampled::constant(rows_local));
                    }
                    // Plain objects: moved by the change of their prim's world
                    for i in 0..live.objects.len() {
                        if live.object_paths[i] != *path {
                            continue;
                        }
                        let old = live.placed[i];
                        let delta = world * old.try_inverse().unwrap_or(M4::identity());
                        let now = delta * live.objects[i].2.map_or(M4::identity(), |r| crate::xform::from_rows(&r));
                        live.objects[i].2 = Some(crate::xform::to_rows(&now));
                        live.placed[i] = world;
                    }
                    // A camera
                    if let Some(c) = self.cameras.iter_mut().find(|c| c.name == *path) {
                        if let Some(rs::PrimKind::Camera(cam)) = rs::Path::new(path).ok().and_then(|p| live.scene.get(&p)).map(|q| &q.kind) {
                            *c = Ctx::camera_at(path, cam, &world, live.time, live.scene.info.meters_per_unit);
                        }
                    }
                }
                LiveEdit::Visible { path, visible } => {
                    if *visible {
                        live.hidden.remove(path);
                    } else {
                        live.hidden.insert(path.clone());
                    }
                }
                LiveEdit::Attributes { path, values } if shader_material(&live.scene, path).is_some() => {
                    let m = shader_material(&live.scene, path).unwrap_or_default();
                    if let Ok(mp) = rs::Path::new(&m) {
                        live.scene.edit(&mp, rs::Dirty::MATERIAL, |prim| {
                            if let rs::PrimKind::Material(mat) = &mut prim.kind {
                                if let Some(node) = mat.nodes.iter_mut().find(|n| n.path.as_str() == path) {
                                    for (name, v) in values {
                                        let name = name.strip_prefix("inputs:").unwrap_or(name);
                                        match node.inputs.iter_mut().find(|i| i.name == name) {
                                            Some(i) => i.value = v.shader_value(),
                                            // Set for the first time (was its default)
                                            None => node.inputs.push(rs::ShaderInput { name: name.to_string(), value: v.shader_value(), color_space: None }),
                                        }
                                    }
                                }
                            }
                        });
                    }
                    recompile.insert(m);
                }
                LiveEdit::Attributes { path, values } => {
                    if let Ok(p) = rs::Path::new(path) {
                        live.scene.edit(&p, rs::Dirty::PARAMS, |prim| {
                            if let rs::PrimKind::Light(l) = &mut prim.kind {
                                for (name, v) in values {
                                    set_light(l, name, v);
                                }
                            }
                        });
                    }
                    if let Some(d) = self.dome.as_mut().filter(|_| dome_path(&live.scene).as_deref() == Some(path.as_str())) {
                        // The dome: its intensity (a constant colour comes with its map)
                        if let Some(rs::PrimKind::Light(l)) = rs::Path::new(path).ok().and_then(|p| live.scene.get(&p)).map(|q| &q.kind) {
                            let i = l.intensity.at(live.time).unwrap_or(1.0) as f64 * 2f64.powf(l.exposure.at(live.time).unwrap_or(0.0) as f64);
                            d.intensity = i as f32;
                        }
                    }
                }
                LiveEdit::Points { path, points } => {
                    set_mesh(&mut live.scene, path, |m| m.points = rs::Sampled::constant(points.to_vec()));
                    if !live.rebuild_mesh(path, None) {
                        return Err(format!("{path}: its points could not be set"));
                    }
                }
                LiveEdit::PointKeys { path, keys } => {
                    let Some(first) = keys.first() else { continue };
                    set_mesh(&mut live.scene, path, |m| m.points = rs::Sampled::constant(first.to_vec()));
                    // Keys evenly over the shutter, as the renderer's times (0 = open)
                    let n = keys.len().max(2) - 1;
                    let motion = (keys.len() > 1).then(|| {
                        let times = (0..keys.len()).map(|i| i as f32 / n as f32).collect();
                        (times, keys[1..].iter().map(|k| k.to_vec()).collect())
                    });
                    if !live.rebuild_mesh(path, motion) {
                        return Err(format!("{path}: its point keys could not be set"));
                    }
                }
                LiveEdit::Primvars { path, primvars } => {
                    set_mesh(&mut live.scene, path, |m| {
                        for p in primvars {
                            let pv = rs::Primvar {
                                name: p.name.clone(),
                                interpolation: Some(match p.interpolation {
                                    LiveInterp::Vertex => rs::Interpolation::Vertex,
                                    LiveInterp::Uniform => rs::Interpolation::Uniform,
                                    LiveInterp::FaceVarying => rs::Interpolation::FaceVarying,
                                    LiveInterp::Constant => rs::Interpolation::Constant,
                                }),
                                values: rs::Sampled::constant(match &p.values {
                                    LiveValues::Int(v) => rs::PrimvarValues::Int(v.to_vec()),
                                    LiveValues::Float(v) => rs::PrimvarValues::Float(v.to_vec()),
                                    LiveValues::Float2(v) => rs::PrimvarValues::Float2(v.to_vec()),
                                    LiveValues::Float3(v) => rs::PrimvarValues::Float3(v.to_vec()),
                                }),
                                indices: None,
                            };
                            match m.primvars.iter_mut().find(|q| q.name == p.name) {
                                Some(q) => *q = pv,
                                None => m.primvars.push(pv),
                            }
                        }
                    });
                    if !live.rebuild_mesh(path, None) {
                        return Err(format!("{path}: its primvars could not be set"));
                    }
                }
                LiveEdit::Settings(values) => {
                    if let Some(rs) = self.render_settings.as_mut() {
                        for (name, v) in values {
                            if name == "resolution" {
                                if let Some(r) = v.floats().filter(|r| r.len() == 2) {
                                    rs.resolution = Some([r[0].max(1.0) as u32, r[1].max(1.0) as u32]);
                                }
                            } else if name.starts_with("rray:") {
                                let sv = v.shader_value();
                                match rs.rray.iter_mut().find(|(n, _)| n == name) {
                                    Some(slot) => slot.1 = sv,
                                    None => rs.rray.push((name.clone(), sv)),
                                }
                            }
                        }
                    }
                }
            }
        }
        for m in recompile {
            self.recompile(&m)?;
        }
        let Some(live) = self.live.as_mut() else { return Ok(false) };
        if lights {
            // Every light again from the scene layer, at its world now; hidden
            // ones left out; link bits as at load
            let mut warnings = vec![];
            let descs: Vec<LightDesc> = live
                .lights
                .iter()
                .filter(|d| !live.is_hidden(&d.name))
                .filter_map(|d| {
                    let p = rs::Path::new(&d.name).ok()?;
                    let rs::PrimKind::Light(l) = &live.scene.get(&p)?.kind else { return None };
                    let world = world_of(&live.scene, &live.root, &d.name, live.time);
                    let mut n = Ctx::light_desc(&d.name, l, &world, live.time, &live.to_working, &mut warnings)?;
                    (n.light_link, n.shadow_link) = (d.light_link, d.shadow_link);
                    Some(n)
                })
                .collect();
            let mut set = LightSet::new(&descs);
            if let Some(l) = Arc::get_mut(&mut set) {
                l.env_light_link = self.lights.env_light_link;
                l.env_shadow_link = self.lights.env_shadow_link;
                let dome = self.lights.groups.get(self.lights.env_group as usize).cloned().unwrap_or_default();
                l.env_group = l.group(&dome);
            }
            self.lights = set;
        }
        if top {
            // The top level again around the same BLASes, hidden objects left out
            let keep: Vec<usize> = (0..live.objects.len()).filter(|&i| !live.is_hidden(&live.object_paths[i])).collect();
            let objects: Vec<_> = keep.iter().map(|&i| live.objects[i].clone()).collect();
            let has_motion = !live.motion.objects.is_empty() || !live.motion.instances.is_empty();
            let mut scene = if has_motion {
                Scene::build_motion(objects, live.instancing.clone(), Some(&live.motion))
            } else {
                Scene::build(objects, live.instancing.clone())
            };
            if !live.links.is_empty() {
                let groups: Vec<u16> = keep.iter().map(|&i| live.links.objects.get(i).copied().unwrap_or(0)).collect();
                scene = scene.with_links(groups, live.link_maps.clone(), live.links.groups.clone());
            }
            scene.media = self.scene.media.clone();
            self.scene = Arc::new(scene);
        }
        Ok(true)
    }
}

impl Session {
    /// The material at `path` compiled again from the scene layer, put in
    /// every slot that uses it: the plain objects', and the table's.
    fn recompile(&mut self, path: &str) -> Result<(), String> {
        let Some(live) = self.live.as_mut() else { return Ok(()) };
        let key = format!("mat:{path}");
        let Some(entry) = live.materials.keys.iter().position(|k| *k == key) else { return Ok(()) };
        // An import context over an empty stage and the kept scene layer
        let empty = empty_stage()?;
        let opts = crate::UsdOptions { working_space: live.materials.working_space, ..Default::default() };
        let (mat, net) = {
            let mut ctx = crate::stage::new_ctx(&empty, Some(&live.scene), &live.materials.layer, &opts, Some(live.time), live.root, (0.0, 0.0), Default::default());
            ctx.resolve_material_scene(&live.scene, path)
        };
        // Its colours are in the working space, as authored
        let mut warnings = vec![];
        let net = crate::session::resolve_textures(vec![net.filter(|n| !n.is_empty()).map(Arc::new)], &mut live.materials.textures, &mut warnings, &mut |_| {})
            .pop()
            .flatten();
        let n_objects = live.objects.len();
        let slots: Vec<usize> = live.materials.objects.iter().enumerate().filter(|(_, &m)| m == entry).map(|(i, _)| i).chain(std::iter::once(n_objects + entry)).collect();
        for i in slots {
            if let Some(m) = self.materials.get_mut(i) {
                *m = mat;
            }
            if let Some(n) = self.networks.get_mut(i) {
                *n = net.clone();
            }
        }
        Ok(())
    }
}

/// An empty stage, for an import context that reads only the scene layer.
fn empty_stage() -> Result<openusd::usd::Stage, String> {
    let file = std::env::temp_dir().join(format!("rray-empty-{}.usda", std::process::id()));
    if !file.exists() {
        std::fs::write(&file, "#usda 1.0\n").map_err(|e| e.to_string())?;
    }
    openusd::usd::Stage::open(file.to_str().ok_or("temp path")?).map_err(|e| format!("{e}"))
}

/// What an edited path is to the renderer.
enum Kind {
    Objects,
    Light,
    Dome,
    Camera,
    /// A shader node of the material at this path
    Shader(String),
    /// A group: its subtree's objects and lights hidden or shown with it
    /// (moved, each drawn prim below it gets its own edit)
    Group,
    /// Nothing drawn (a material's prim, the RenderSettings): nothing to do
    Nothing,
}

/// What `path` is, or None when an edit on it needs a load (an instance, a
/// prim under an instancer, geometry it didn't keep).
fn kind_of(live: &Live, path: &str, cameras: &[crate::UsdCamera]) -> Option<Kind> {
    if live.object_paths.iter().any(|p| p == path) {
        return Some(Kind::Objects);
    }
    if live.lights.iter().any(|d| d.name == path) {
        return Some(Kind::Light);
    }
    if dome_path(&live.scene).as_deref() == Some(path) {
        return Some(Kind::Dome);
    }
    if cameras.iter().any(|c| c.name == path) {
        return Some(Kind::Camera);
    }
    if let Some(m) = shader_material(&live.scene, path) {
        return Some(Kind::Shader(m));
    }
    let p = rs::Path::new(path).ok()?;
    match &live.scene.get(&p)?.kind {
        // A group: only if nothing drawn is below it (Imago sends each shape's own edit)
        rs::PrimKind::Group => Some(Kind::Group),
        rs::PrimKind::Material(_) | rs::PrimKind::RenderSettings(_) => Some(Kind::Nothing),
        _ => None,
    }
}

/// The material whose network has a node at `path`.
fn shader_material(sc: &rs::Scene, path: &str) -> Option<String> {
    let mut at = rs::Path::new(path).ok()?.parent();
    while let Some(p) = at {
        if let Some(rs::PrimKind::Material(m)) = sc.get(&p).map(|q| &q.kind) {
            return m.nodes.iter().any(|n| n.path.as_str() == path).then(|| p.as_str().to_string());
        }
        at = p.parent();
    }
    None
}

/// Whether every one of `values` sets an input the node at `path` has as a
/// value, or has not set yet (a connection changed loads again).
fn shader_takes(sc: &rs::Scene, material: &str, path: &str, values: &[(String, LiveValue)]) -> bool {
    let Some(rs::PrimKind::Material(m)) = rs::Path::new(material).ok().and_then(|p| sc.get(&p)).map(|q| &q.kind) else { return false };
    let Some(node) = m.nodes.iter().find(|n| n.path.as_str() == path) else { return false };
    // Not a connected input (a new one, set for the first time, is added)
    values.iter().all(|(name, _)| {
        let name = name.strip_prefix("inputs:").unwrap_or(name);
        !node.inputs.iter().any(|i| i.name == name && matches!(i.value, rs::ShaderValue::Connection { .. }))
    })
}

/// Change the scene layer's mesh at `path`.
fn set_mesh(sc: &mut rs::Scene, path: &str, f: impl FnOnce(&mut rs::Mesh)) {
    if let Ok(p) = rs::Path::new(path) {
        sc.edit(&p, rs::Dirty::POINTS | rs::Dirty::PRIMVARS, |prim| {
            if let rs::PrimKind::Mesh(m) = &mut prim.kind {
                f(m);
            }
        });
    }
}

/// The scene's DomeLight, if it has one.
fn dome_path(sc: &rs::Scene) -> Option<String> {
    sc.traverse(&rs::Path::root())
        .into_iter()
        .find(|p| matches!(sc.get(p).map(|q| &q.kind), Some(rs::PrimKind::Light(l)) if matches!(l.kind, rs::LightKind::Dome { .. })))
        .map(|p| p.as_str().to_string())
}

/// A light attribute set on the scene layer's light (unknown names are left).
fn set_light(l: &mut rs::Light, name: &str, v: &LiveValue) {
    let name = name.strip_prefix("inputs:").unwrap_or(name);
    let f = || v.float().map(|x| x as f32);
    match name {
        "intensity" => {
            if let Some(x) = f() {
                l.intensity = rs::Sampled::constant(x);
            }
        }
        "exposure" => {
            if let Some(x) = f() {
                l.exposure = rs::Sampled::constant(x);
            }
        }
        "color" => {
            if let Some(c) = v.floats().filter(|c| c.len() == 3) {
                l.color = rs::Sampled::constant([c[0] as f32, c[1] as f32, c[2] as f32]);
            }
        }
        "normalize" => l.normalize = f().is_some_and(|x| x != 0.0),
        "enableColorTemperature" => l.enable_color_temperature = f().is_some_and(|x| x != 0.0),
        "colorTemperature" => {
            if let Some(x) = f() {
                l.color_temperature = x;
            }
        }
        "shaping:cone:angle" => l.cone_angle = f(),
        "shaping:cone:softness" => l.cone_softness = f(),
        "shaping:focus" => l.focus = f(),
        _ => {
            let Some(x) = f() else { return };
            match (&mut l.kind, name) {
                (rs::LightKind::Distant { angle }, "angle") => *angle = x,
                (rs::LightKind::Sphere { radius, .. }, "radius")
                | (rs::LightKind::Disk { radius }, "radius")
                | (rs::LightKind::Cylinder { radius, .. }, "radius") => *radius = x,
                (rs::LightKind::Sphere { treat_as_point, .. }, "treatAsPoint") => *treat_as_point = x != 0.0,
                (rs::LightKind::Rect { width, .. }, "width") => *width = x,
                (rs::LightKind::Rect { height, .. }, "height") => *height = x,
                (rs::LightKind::Cylinder { length, .. }, "length") => *length = x,
                _ => {}
            }
        }
    }
}
