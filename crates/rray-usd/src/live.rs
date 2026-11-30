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
//!
//! Anything else (a path it can't map, an instance, a shader, points), it
//! answers "load again" ([`Session::apply`] returns false).

use std::collections::HashSet;
use std::sync::Arc;

use rray_render::geom::{Blas, InstancingInput, Scene, SceneMotion};
use rray_render::lights::{LightDesc, LightSet};
use rray_scene as rs;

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
    ) -> Live {
        let KeptScene { scene, root, to_working } = kept;
        let placed = object_paths.iter().map(|p| world_of(&scene, &root, p, time)).collect();
        Live { scene, root, to_working, time, objects, object_paths, placed, instancing, motion, links, link_maps, lights, hidden: HashSet::new() }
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
                        (LiveEdit::Settings(_), _) => {}
                    }
                }
                // Motion blur on or off changes what is read: load again
                LiveEdit::Settings(values) => {
                    if values.iter().any(|(n, _)| matches!(n.as_str(), "rray:motionBlur" | "disableMotionBlur" | "camera")) {
                        return Ok(false);
                    }
                }
            }
        }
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
                            *c = Ctx::camera_at(path, cam, &world, live.time);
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
            self.scene = Arc::new(scene);
        }
        Ok(true)
    }
}

/// What an edited path is to the renderer.
enum Kind {
    Objects,
    Light,
    Dome,
    Camera,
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
    let p = rs::Path::new(path).ok()?;
    match &live.scene.get(&p)?.kind {
        // A group: only if nothing drawn is below it (Imago sends each shape's own edit)
        rs::PrimKind::Group => Some(Kind::Group),
        rs::PrimKind::Material(_) | rs::PrimKind::RenderSettings(_) => Some(Kind::Nothing),
        _ => None,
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
