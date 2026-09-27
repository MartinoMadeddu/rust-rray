//! Interactive GUI front end for the `bvh_raytracer` library (see `src/lib.rs`).

use bvh_raytracer::display::ViewTransform;
use bvh_raytracer::{envmap, output, render, sampling, scene, shading, texturing, usd};

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui;

use envmap::Environment;
use bvh_raytracer::lights::LightSet;
use render::{Camera, ProgressImage, RayCounters, RenderJob, RenderMode, RenderOutput, RenderSettings};
use sampling::SamplerKind;
use scene::{fmt_count, LoadedMesh, Scene, SceneObject};
use shading::network::{Param, ShadingNetwork};
use texturing::TextureKey;
use shading::Material;

fn main() -> Result<(), eframe::Error> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1400.0, 900.0])
            .with_title("BVH Raytracer"),
        ..Default::default()
    };
    eframe::run_native("BVH Raytracer", options, Box::new(|cc| Ok(Box::new(App::new(cc)))))
}

/// Messages from background workers back to the UI thread.
enum WorkerMsg {
    Rendered(RenderOutput),
    Loaded { path: PathBuf, result: Result<LoadedMesh, String> },
    Built { build_gen: u64, scene: Arc<Scene> },
    EnvLoaded { path: PathBuf, result: Result<Environment, String> },
    UsdLoaded { path: PathBuf, result: Result<usd::UsdImport, String> },
    /// Texture picked for an OBJ/demo object's base color
    TextureLoaded { object: u32, result: Result<Arc<texturing::Texture>, String> },
    /// Deferred scene textures finished loading
    TexturesLoaded { results: Vec<(TextureKey, Result<Arc<texturing::Texture>, String>)> },
}

/// Viewport = fast interactive shading; Render = full path tracing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ViewMode {
    Viewport,
    Render,
}

/// Resolution = render at a fixed pixel size; Free = follow the panel size.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ResMode {
    Fixed,
    Free,
}

const RESOLUTION_PRESETS: &[(&str, [usize; 2])] = &[
    ("HD 720p", [1280, 720]),
    ("Full HD 1080p", [1920, 1080]),
    ("QHD 1440p", [2560, 1440]),
    ("UHD 4K", [3840, 2160]),
    ("DCI 2K", [2048, 1080]),
    ("Scope 2.39", [2048, 858]),
    ("Square 1080", [1080, 1080]),
    ("Portrait 1080×1920", [1080, 1920]),
    ("Instagram 4:5", [1080, 1350]),
];

/// What the UI keeps about the last imported USD stage.
struct UsdState {
    name: String,
    path: PathBuf,
    stats: usd::UsdStats,
    warnings: Vec<String>,
    cameras: Vec<usd::UsdCamera>,
    n_lights: usize,
    dome: Option<usd::DomeInfo>,
    up_axis: String,
    meters_per_unit: Option<f64>,
    time_range: Option<(f64, f64)>,

    // Hierarchy (scene graph) view
    nodes: Vec<usd::UsdNode>,
    /// User visibility toggle per node (effective = AND of ancestors)
    vis: Vec<bool>,
    /// node -> indices into `chunks` attached directly to it
    node_chunks: Vec<Vec<usize>>,
    /// Render triangles per node, including descendants
    subtree_tris: Vec<usize>,
    /// Number of descendant USD prims per node (scene-graph size)
    subtree_prims: Vec<usize>,
    chunks: Vec<ChunkRef>,
    materials: Vec<(String, Material)>,
    networks: Vec<Option<Arc<ShadingNetwork>>>,
    selected: Option<usize>,

    // Instancing: prototypes stored once, placed by instances
    blas: Vec<Arc<scene::Blas>>,
    instances: Arc<Vec<scene::InstanceDesc>>,
    bindings: Vec<usd::UsdBinding>,
}

/// A scene object created from one USD prim + material.
struct ChunkRef {
    obj: u32,
    node: usize,
    material: usize,
}

struct App {
    // Scene
    objects: Vec<SceneObject>,
    next_id: u32,
    scene: Arc<Scene>,
    z_up_import: bool,

    // USD
    usd: Option<UsdState>,
    usd_lights: Arc<LightSet>,
    usd_object_ids: HashSet<u32>,
    usd_frame: f64,
    usd_apply_dome: bool,
    /// Import memory guard, in millions of triangles (0 = unlimited)
    usd_max_tris_m: u32,
    demo_ids: Vec<u32>,

    // Environment (HDRI)
    env: Option<Arc<Environment>>,
    env_texture: Option<egui::TextureHandle>,
    env_loading: bool,

    // View / settings
    camera: Camera,
    settings: RenderSettings,
    view_mode: ViewMode,
    res_mode: ResMode,
    fixed_res: [usize; 2],
    res_scale: f32,
    preview_scale: f32,
    threads: usize,
    max_threads: usize,
    pool: Arc<rayon::ThreadPool>,

    // Worker plumbing
    tx: Sender<WorkerMsg>,
    rx: Receiver<WorkerMsg>,
    generation: Arc<AtomicU64>,
    progress: Arc<AtomicUsize>,
    build_gen: u64,

    // Display
    texture: Option<egui::TextureHandle>,
    last_final: Option<RenderOutput>,
    viewport_px: [usize; 2],

    // State machine
    dirty: bool,
    need_final: bool,
    interacting: bool,
    rendering: bool,
    render_is_preview: bool,
    render_rows: usize,
    loading: usize,
    building: bool,
    frame_on_build: bool,

    status: String,
    render_info: String,
    /// Counters of the last finished render (Phase 0 instrumentation)
    last_counters: Option<RayCounters>,
    /// Bucket framebuffer of the render in flight (displayed as buckets finish)
    partial: Option<Arc<ProgressImage>>,
    /// Last linear image put on screen (w, h, RGBA, raw): redisplayed when the
    /// viewer transform changes, and the underlay for the next bucket render
    shown: Option<(usize, usize, Arc<Vec<f32>>, bool)>,
    /// Viewer transform (display only; never affects the render)
    view: ViewTransform,
    /// Bytes of the displayed image + the last final render kept for saving
    image_bytes: usize,
    /// Every texture loaded so far (reused across stage reloads and mode switches)
    texture_cache: HashMap<TextureKey, Arc<texturing::Texture>>,
    /// Textures that failed to load (not retried)
    texture_failed: HashSet<TextureKey>,
    textures_loading: bool,
    /// Process memory (resident), refreshed a couple of times per second
    process_mem: Option<usize>,
    process_mem_at: Option<Instant>,
}

fn make_pool(n: usize) -> Arc<rayon::ThreadPool> {
    Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .expect("failed to build rayon thread pool"),
    )
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let max_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let (tx, rx) = channel();
        let mut app = Self {
            objects: Vec::new(),
            next_id: 0,
            scene: Arc::new(Scene::empty()),
            z_up_import: false,
            usd: None,
            usd_lights: Arc::new(LightSet::default()),
            usd_object_ids: HashSet::new(),
            usd_frame: 0.0,
            usd_apply_dome: true,
            usd_max_tris_m: 200,
            demo_ids: Vec::new(),
            env: None,
            env_texture: None,
            env_loading: false,
            camera: Camera::default(),
            settings: RenderSettings::default(),
            res_scale: 1.0,
            view_mode: ViewMode::Viewport,
            res_mode: ResMode::Fixed,
            fixed_res: [1280, 720],
            preview_scale: 0.25,
            threads: max_threads,
            max_threads,
            pool: make_pool(max_threads),
            tx,
            rx,
            generation: Arc::new(AtomicU64::new(0)),
            progress: Arc::new(AtomicUsize::new(0)),
            build_gen: 0,
            texture: None,
            last_final: None,
            viewport_px: [0, 0],
            dirty: true,
            need_final: false,
            interacting: false,
            rendering: false,
            render_is_preview: false,
            render_rows: 1,
            loading: 0,
            building: false,
            frame_on_build: true,
            status: String::new(),
            render_info: String::new(),
            last_counters: None,
            partial: None,
            shown: None,
            view: ViewTransform::default(),
            image_bytes: 0,
            texture_cache: HashMap::new(),
            texture_failed: HashSet::new(),
            textures_loading: false,
            process_mem: None,
            process_mem_at: None,
        };
        // Build shared shading data on the main thread before any render/load job exists
        // (doing it on the render pool can deadlock it; see render::warm_up).
        render::warm_up();
        app.add_demo();
        app.request_rebuild(&cc.egui_ctx);
        app
    }

    fn push_object(&mut self, name: String, blas: Arc<scene::Blas>, material: Material) {
        self.push_object_with(name, blas, material, None);
    }

    fn push_object_with(&mut self, name: String, blas: Arc<scene::Blas>, material: Material, network: Option<Arc<ShadingNetwork>>) {
        let id = self.next_id;
        self.next_id += 1;
        let mut obj = SceneObject::new(id, name, blas, material);
        obj.network = network;
        self.objects.push(obj);
    }

    /// Texture files referenced by the scene's networks that aren't loaded yet
    /// (excluding ones that failed before).
    fn pending_texture_keys(&self) -> Vec<TextureKey> {
        let mut seen = HashSet::new();
        let mut keys = Vec::new();
        let usd_nets = self.usd.iter().flat_map(|u| u.networks.iter().flatten());
        for net in self.objects.iter().filter_map(|o| o.network.as_ref()).chain(usd_nets) {
            for k in net.texture_keys() {
                if !self.texture_failed.contains(&k) && seen.insert(k.clone()) {
                    keys.push(k);
                }
            }
        }
        keys
    }

    /// True when every referenced texture is resident (or known to be missing).
    fn textures_ready(&self) -> bool {
        !self.textures_loading && self.pending_texture_keys().is_empty()
    }

    /// Attach loaded textures to the networks. Networks are shared between
    /// objects and the USD material table, so each is rebuilt once and re-shared.
    fn resolve_networks(&mut self) {
        let cache = &self.texture_cache;
        let mut remap: HashMap<*const ShadingNetwork, Arc<ShadingNetwork>> = HashMap::new();
        let mut fix = |net: &Arc<ShadingNetwork>| -> Option<Arc<ShadingNetwork>> {
            let before = net.texture_keys().len();
            if before == 0 {
                return None;
            }
            if let Some(n) = remap.get(&Arc::as_ptr(net)) {
                return Some(n.clone());
            }
            let mut copy = (**net).clone();
            copy.resolve_textures(|k| cache.get(k).cloned());
            if copy.texture_keys().len() == before {
                return None;
            }
            let copy = Arc::new(copy);
            remap.insert(Arc::as_ptr(net), copy.clone());
            Some(copy)
        };
        for o in &mut self.objects {
            let replacement = o.network.as_ref().and_then(&mut fix);
            if let Some(n) = replacement {
                o.network = Some(n);
            }
        }
        if let Some(u) = &mut self.usd {
            for slot in &mut u.networks {
                let replacement = slot.as_ref().and_then(&mut fix);
                if let Some(n) = replacement {
                    *slot = Some(n);
                }
            }
        }
    }

    /// Make sure every texture the scene references is loaded (in the background).
    fn ensure_textures(&mut self, ctx: &egui::Context) {
        self.resolve_networks(); // anything already cached attaches immediately
        if self.textures_loading {
            return;
        }
        let keys: Vec<TextureKey> = self.pending_texture_keys().into_iter().filter(|k| !self.texture_cache.contains_key(k)).collect();
        if keys.is_empty() {
            return;
        }
        self.textures_loading = true;
        self.status = format!("Loading {} textures…", keys.len());
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        self.pool.spawn(move || {
            let results = texturing::load_all(&keys);
            let _ = tx.send(WorkerMsg::TexturesLoaded { results: keys.into_iter().zip(results).collect() });
            ctx.request_repaint();
        });
    }

    /// Load an image in the background and bind it to an object's base color.
    fn load_texture_for(&mut self, ctx: &egui::Context, object: u32) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("Images", &["png", "jpg", "jpeg", "tif", "tiff", "tga", "exr", "hdr", "tx", "PNG", "JPG", "JPEG", "TIF", "TIFF", "EXR"])
            .pick_file()
        else {
            return;
        };
        self.loading += 1;
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        self.pool.spawn(move || {
            let result = texturing::Texture::load(&path.to_string_lossy(), true).map(Arc::new);
            let _ = tx.send(WorkerMsg::TextureLoaded { object, result });
            ctx.request_repaint();
        });
    }

    fn add_demo(&mut self) {
        for (name, geoms, mat) in scene::demo_objects() {
            self.demo_ids.push(self.next_id);
            let blas = Arc::new(scene::Blas::build(vec![scene::Part::from_geoms(&geoms)]));
            self.push_object(name, blas, mat);
        }
    }

    fn load_usd(&mut self, ctx: &egui::Context, path: PathBuf, time: Option<f64>) {
        self.loading += 1;
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        let apply_dome = self.usd_apply_dome;
        let max_triangles = self.usd_max_tris_m as usize * 1_000_000;
        self.pool.spawn(move || {
            // The openusd Stage is !Send: open, traverse and drop it all on this worker
            // Textures are deferred: the viewport doesn't need them, Render loads them on demand
            let result = usd::load(&path, usd::UsdOptions { time, load_textures: false, max_triangles });
            let dome = result.as_ref().ok().and_then(|r| r.dome.clone());
            let _ = tx.send(WorkerMsg::UsdLoaded { path, result });
            ctx.request_repaint();

            // DomeLight -> environment map (texture if present, else its constant color)
            if let (true, Some(d)) = (apply_dome, dome) {
                let result = match &d.texture {
                    Some(tex) => envmap::load(tex),
                    None => Environment::from_pixels("USD DomeLight (constant)".into(), 16, 8, vec![d.color; 16 * 8]),
                };
                let path = d.texture.clone().unwrap_or_else(|| PathBuf::from("DomeLight"));
                let _ = tx.send(WorkerMsg::EnvLoaded { path, result });
                ctx.request_repaint();
            }
        });
    }

    fn apply_usd(&mut self, ctx: &egui::Context, imp: usd::UsdImport) {
        // Reloading the same stage (e.g. at another frame) replaces its objects in place
        // and keeps the user's visibility toggles / selection (matched by prim path)
        let reloading = self.usd.as_ref().is_some_and(|u| u.path == imp.path);
        let mut hidden_paths: HashSet<String> = HashSet::new();
        let mut selected_path: Option<String> = None;
        if let (true, Some(u)) = (reloading, &self.usd) {
            hidden_paths = u.nodes.iter().zip(&u.vis).filter(|(_, v)| !**v).map(|(n, _)| n.path.clone()).collect();
            selected_path = u.selected.map(|i| u.nodes[i].path.clone());
        }
        let old_ids = std::mem::take(&mut self.usd_object_ids);
        self.objects.retain(|o| !old_ids.contains(&o.id));
        // The demo scene would only get in the way
        if !self.demo_ids.is_empty() {
            self.objects.retain(|o| !self.demo_ids.contains(&o.id));
            self.demo_ids.clear();
        }

        // One scene object per (prim, material) chunk
        let mut chunks = Vec::with_capacity(imp.chunks.len());
        let mut node_chunks = vec![Vec::new(); imp.nodes.len()];
        let mut subtree_tris = vec![0usize; imp.nodes.len()];
        let mut subtree_prims = vec![0usize; imp.nodes.len()];
        for c in imp.chunks {
            let id = self.next_id;
            subtree_tris[c.node] += c.blas.triangles + c.blas.spheres;
            node_chunks[c.node].push(chunks.len());
            chunks.push(ChunkRef { obj: id, node: c.node, material: c.material });
            let name = imp.nodes[c.node].path.clone();
            self.push_object_with(name, c.blas, imp.materials[c.material].1, imp.networks[c.material].clone());
            if let Some(o) = self.objects.last_mut() {
                o.xform = c.xform; // local-space geometry, placed by the prim's world transform
            }
            self.usd_object_ids.insert(id);
        }
        // Instanced parts count toward the prim they belong to (as the renderer sees them)
        for inst in &imp.instances {
            let (Some(b), Some(blas)) = (imp.bindings.get(inst.map as usize), imp.prototypes.get(inst.blas as usize)) else {
                continue;
            };
            for (part, &node) in b.nodes.iter().enumerate() {
                if let (Some(slot), Some(&n)) = (subtree_tris.get_mut(node), blas.part_counts.get(part)) {
                    *slot += n;
                }
            }
        }
        // Parents precede children in the arena, so a reverse sweep accumulates subtrees
        for i in (1..imp.nodes.len()).rev() {
            if let Some(p) = imp.nodes[i].parent {
                subtree_tris[p] += subtree_tris[i];
                subtree_prims[p] += subtree_prims[i] + 1;
            }
        }
        let vis: Vec<bool> = imp.nodes.iter().map(|n| !hidden_paths.contains(&n.path)).collect();
        let selected = selected_path.and_then(|p| imp.nodes.iter().position(|n| n.path == p));

        self.usd_lights = LightSet::new(&imp.lights);
        if !reloading {
            if !self.usd_lights.is_empty() || imp.dome.is_some() {
                self.settings.sun_enabled = false; // the stage brings its own lighting
            }
            self.settings.ground = false; // USD scenes usually model their own floor
            if let Some(d) = &imp.dome {
                self.settings.env_intensity = d.intensity.clamp(0.01, 20.0);
                self.settings.env_rotation = d.yaw_deg.clamp(-180.0, 180.0);
            }
            self.frame_on_build = true;
        }
        if let Some(t) = imp.time {
            self.usd_frame = t;
        }
        self.status = format!(
            "Loaded {}: {} prims, {} triangles, {} materials, {} lights, {} cameras ({:.0} ms)",
            imp.name,
            fmt_count(imp.nodes.len().saturating_sub(1)),
            fmt_count(imp.stats.triangles),
            imp.materials.len(),
            imp.lights.len(),
            imp.cameras.len(),
            imp.stats.load_ms
        );
        self.usd = Some(UsdState {
            name: imp.name,
            path: imp.path,
            stats: imp.stats,
            warnings: imp.warnings,
            cameras: imp.cameras,
            n_lights: imp.lights.len(),
            dome: imp.dome,
            up_axis: imp.up_axis,
            meters_per_unit: imp.meters_per_unit,
            time_range: imp.time_range,
            nodes: imp.nodes,
            vis,
            node_chunks,
            subtree_tris,
            subtree_prims,
            chunks,
            materials: imp.materials,
            networks: imp.networks,
            blas: imp.prototypes,
            instances: Arc::new(imp.instances),
            bindings: imp.bindings,
            selected,
        });
        self.apply_usd_visibility();
        self.request_rebuild(ctx);
        if self.view_mode == ViewMode::Render || self.settings.textures {
            self.ensure_textures(ctx);
        }
    }

    /// Push the hierarchy's effective visibility onto the scene objects
    /// (instanced parts pick it up in `request_rebuild` via their material maps).
    fn apply_usd_visibility(&mut self) {
        let Some(u) = &self.usd else { return };
        let eff = effective_visibility(u);
        let index: HashMap<u32, usize> = self.objects.iter().enumerate().map(|(i, o)| (o.id, i)).collect();
        for c in &u.chunks {
            if let Some(&oi) = index.get(&c.obj) {
                self.objects[oi].visible = eff[c.node];
            }
        }
    }

    /// Edit a USD material: updates every object that uses it.
    fn set_usd_material(&mut self, mi: usize, mat: Material) {
        let Some(u) = &mut self.usd else { return };
        u.materials[mi].1 = mat;
        let index: HashMap<u32, usize> = self.objects.iter().enumerate().map(|(i, o)| (o.id, i)).collect();
        for c in u.chunks.iter().filter(|c| c.material == mi) {
            if let Some(&oi) = index.get(&c.obj) {
                self.objects[oi].material = mat;
            }
        }
        self.dirty = true;
    }

    fn remove_usd(&mut self, ctx: &egui::Context) {
        let ids = std::mem::take(&mut self.usd_object_ids);
        self.objects.retain(|o| !ids.contains(&o.id));
        self.usd = None;
        self.usd_lights = Arc::new(LightSet::default());
        self.request_rebuild(ctx);
    }

    /// Bounds of everything under a hierarchy node.
    fn usd_subtree_bounds(&self, root: usize) -> Option<(scene::P3, scene::P3)> {
        let u = self.usd.as_ref()?;
        let index: HashMap<u32, usize> = self.objects.iter().enumerate().map(|(i, o)| (o.id, i)).collect();
        let mut bounds: Option<(scene::P3, scene::P3)> = None;
        let mut grow = |mn: scene::P3, mx: scene::P3| {
            bounds = Some(match bounds {
                None => (mn, mx),
                Some((a, b)) => (a.inf(&mn), b.sup(&mx)),
            });
        };
        // Instanced geometry: any instance with a part under `root`
        let mut in_subtree = vec![false; u.nodes.len()];
        let mut stack = vec![root];
        while let Some(n) = stack.pop() {
            in_subtree[n] = true;
            stack.extend(&u.nodes[n].children);
        }
        let binding_hit: Vec<bool> = u.bindings.iter().map(|b| b.nodes.iter().any(|&n| in_subtree.get(n) == Some(&true))).collect();
        for inst in u.instances.iter() {
            if !binding_hit.get(inst.map as usize).copied().unwrap_or(false) {
                continue;
            }
            let Some((mn, mx)) = u.blas.get(inst.blas as usize).and_then(|b| b.bounds) else { continue };
            let xf = scene::Affine::from_rows(&inst.xform);
            for k in 0..8 {
                let c = scene::P3::new(
                    if k & 1 != 0 { mx.x } else { mn.x },
                    if k & 2 != 0 { mx.y } else { mn.y },
                    if k & 4 != 0 { mx.z } else { mn.z },
                );
                let w = xf.point(&c);
                grow(w, w);
            }
        }
        // Flat geometry
        let mut stack = vec![root];
        while let Some(n) = stack.pop() {
            stack.extend(&u.nodes[n].children);
            for &ci in &u.node_chunks[n] {
                let Some(&oi) = index.get(&u.chunks[ci].obj) else { continue };
                let obj = &self.objects[oi];
                if let Some(b) = obj.blas.bounds {
                    let (mn, mx) = match &obj.xform {
                        Some(x) => scene::transform_bounds(b, x),
                        None => b,
                    };
                    grow(mn, mx);
                }
            }
        }
        bounds
    }

    /// Point the orbit camera through a USD camera (roll is not supported).
    fn view_usd_camera(&mut self, cam: &usd::UsdCamera) {
        let fallback = self
            .scene
            .bounds
            .map(|(mn, mx)| {
                let c = nalgebra::center(&mn, &mx);
                (c - cam.eye).dot(&cam.forward).max((mx - mn).norm() * 0.05)
            })
            .unwrap_or(5.0);
        let dist = cam.focus_distance.unwrap_or(fallback).max(1e-3);
        self.camera.target = cam.eye + cam.forward * dist;
        self.camera.distance = dist;
        let back = -cam.forward;
        self.camera.pitch = back.y.clamp(-1.0, 1.0).asin().clamp(-1.55, 1.55);
        self.camera.yaw = back.x.atan2(back.z);
        self.camera.fov_deg = cam.vfov_deg.clamp(5.0, 120.0);
        self.dirty = true;
    }

    /// Rebuild the BVH in the background from all visible objects.
    fn request_rebuild(&mut self, ctx: &egui::Context) {
        self.build_gen += 1;
        let build_gen = self.build_gen;
        let parts: Vec<_> = self
            .objects
            .iter()
            .filter(|o| o.visible)
            .map(|o| (o.id, o.blas.clone(), o.xform))
            .collect();
        // Instanced geometry: prototypes are reused; only material maps (which also
        // encode per-prim visibility) and the top-level BVH are rebuilt
        let instancing = self.usd.as_ref().filter(|u| !u.instances.is_empty()).map(|u| {
            let eff = effective_visibility(u);
            let maps = u
                .bindings
                .iter()
                .map(|b| {
                    b.materials
                        .iter()
                        .zip(&b.nodes)
                        .map(|(&m, &n)| if eff.get(n).copied().unwrap_or(true) { m } else { scene::HIDDEN })
                        .collect()
                })
                .collect();
            scene::InstancingInput { blas: u.blas.clone(), instances: u.instances.clone(), maps }
        });
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        self.building = true;
        self.pool.spawn(move || {
            let scene = Arc::new(Scene::build(parts, instancing));
            let _ = tx.send(WorkerMsg::Built { build_gen, scene });
            ctx.request_repaint();
        });
    }

    fn load_files(&mut self, ctx: &egui::Context, paths: Vec<PathBuf>) {
        for path in paths {
            if usd::is_usd_file(&path) {
                self.load_usd(ctx, path, None);
                continue;
            }
            self.loading += 1;
            let tx = self.tx.clone();
            let ctx = ctx.clone();
            let z_up = self.z_up_import;
            self.pool.spawn(move || {
                let result = scene::load_mesh(&path, z_up);
                let _ = tx.send(WorkerMsg::Loaded { path, result });
                ctx.request_repaint();
            });
        }
    }

    fn load_env(&mut self, ctx: &egui::Context, path: PathBuf) {
        self.env_loading = true;
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        self.pool.spawn(move || {
            let result = envmap::load(&path);
            let _ = tx.send(WorkerMsg::EnvLoaded { path, result });
            ctx.request_repaint();
        });
    }

    /// Material and texture network per material slot of the built scene.
    /// Slots: one per flat object (in scene order), then the USD material table
    /// (used by instanced geometry, starting at `scene.usd_slot_base`).
    fn materials_for_scene(&self) -> (Vec<Material>, Vec<Option<Arc<ShadingNetwork>>>) {
        let by_id: HashMap<u32, &SceneObject> = self.objects.iter().map(|o| (o.id, o)).collect();
        let (mut mats, mut nets): (Vec<Material>, Vec<Option<Arc<ShadingNetwork>>>) = self
            .scene
            .object_ids
            .iter()
            .map(|id| match by_id.get(id) {
                Some(o) => (o.material, o.network.clone()),
                None => (Material::default(), None),
            })
            .unzip();
        if let Some(u) = &self.usd {
            mats.extend(u.materials.iter().map(|(_, m)| *m));
            nets.extend(u.networks.iter().cloned());
        }
        (mats, nets)
    }

    fn frame_all(&mut self) {
        if let Some((min, max)) = self.scene.bounds {
            self.camera.frame(min, max);
            self.dirty = true;
        }
    }

    /// Kick off a render on the rayon pool. Bumping `generation` cancels any in-flight render.
    fn start_render(&mut self, ctx: &egui::Context, preview: bool) -> bool {
        // Resolution mode: exactly the chosen size (interaction previews keep its aspect).
        // Free mode: follow the panel size times the resolution scale.
        let (base, scale) = match self.res_mode {
            ResMode::Fixed => (self.fixed_res, if preview { self.preview_scale } else { 1.0 }),
            ResMode::Free => (self.viewport_px, if preview { self.preview_scale } else { self.res_scale }),
        };
        let [vw, vh] = base;
        if vw == 0 || vh == 0 {
            return false;
        }
        let width = ((vw as f32 * scale).round() as usize).max(1);
        let height = ((vh as f32 * scale).round() as usize).max(1);

        // Interaction previews always use the fast integrator; so does everything in Viewport mode
        let fast = preview || self.view_mode == ViewMode::Viewport;
        let mut settings = self.settings.clone();
        if fast {
            settings.spp = if preview { 1 } else { settings.viewport_spp.max(1) };
        }
        // Networks only run when their textures are resident; otherwise image nodes would
        // return their (often black) defaults, so constant material values are used instead.
        // Render mode always wants textures; Viewport follows its toggle.
        let want_textures = if fast { self.settings.textures || self.view_mode == ViewMode::Render } else { true };
        settings.textures = want_textures && self.textures_ready();

        let generation = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
        let (materials, networks) = self.materials_for_scene();
        // Final renders (viewport and render mode) fill in as spiral buckets
        let buckets = (!preview).then(|| {
            let underlay = self.shown.as_ref().map(|(w, h, px, _)| (*w, *h, px.as_slice()));
            let raw = self.settings.mode != RenderMode::Shaded;
            Arc::new(ProgressImage::new(width, height, self.settings.bucket_size as usize, underlay, self.threads, raw))
        });
        self.partial = buckets.clone();
        let job = RenderJob {
            generation,
            width,
            height,
            view: self.camera.view(width, height),
            settings,
            materials,
            networks,
            scene: self.scene.clone(),
            env: self.env.clone(),
            lights: self.usd_lights.clone(),
            preview,
            fast,
            buckets: buckets.clone(),
        };

        let current = self.generation.clone();
        let progress = self.progress.clone();
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        let pool = self.pool.clone();

        self.progress.store(0, Ordering::Relaxed);
        self.render_rows = buckets.as_ref().map_or(height, |b| b.order.len());
        self.rendering = true;
        self.render_is_preview = preview;

        self.pool.spawn(move || {
            // `install` makes the par_iter inside use *this* pool (thread-count slider)
            let out = pool.install(|| render::render(job, &current, &progress));
            if let Some(out) = out {
                let _ = tx.send(WorkerMsg::Rendered(out));
                ctx.request_repaint();
            }
        });
        true
    }

    fn poll_workers(&mut self, ctx: &egui::Context) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                WorkerMsg::Rendered(out) => {
                    if out.generation != self.generation.load(Ordering::SeqCst) {
                        continue; // stale
                    }
                    self.rendering = false;
                    self.shown = Some((out.width, out.height, Arc::new(out.linear.clone()), out.raw));
                    self.upload_shown(ctx);
                    let secs = out.elapsed.as_secs_f64().max(1e-9);
                    self.render_info = format!(
                        "{}{}×{} in {:.1} ms\n{:.2} Mrays/s on {} threads",
                        if out.preview { "Preview " } else if out.fast { "Viewport " } else { "Render " },
                        out.width,
                        out.height,
                        secs * 1000.0,
                        out.rays as f64 / secs / 1e6,
                        self.threads,
                    );
                    self.last_counters = Some(out.counters);
                    let shown = out.linear.len() * 4;
                    self.partial = None;
                    if !out.preview {
                        self.last_final = Some(out);
                    }
                    self.image_bytes = shown + self.last_final.as_ref().map_or(0, |f| f.linear.len() * 4);
                }
                WorkerMsg::Loaded { path, result } => {
                    self.loading = self.loading.saturating_sub(1);
                    match result {
                        Ok(mesh) => {
                            let mut mat = Material::default();
                            if let Some(c) = mesh.color {
                                mat.base_color = c;
                            }
                            self.status = format!("Loaded {} ({} tris)", mesh.name, fmt_count(mesh.blas.triangles));
                            self.push_object(mesh.name, mesh.blas, mat);
                            self.frame_on_build = true;
                            self.request_rebuild(ctx);
                        }
                        Err(e) => self.status = format!("{}: {e}", path.display()),
                    }
                }
                WorkerMsg::Built { build_gen, scene } => {
                    if build_gen != self.build_gen {
                        continue; // superseded
                    }
                    self.building = false;
                    self.scene = scene;
                    if self.frame_on_build {
                        self.frame_on_build = false;
                        self.frame_all();
                    }
                    self.dirty = true;
                }
                WorkerMsg::TextureLoaded { object, result } => {
                    self.loading = self.loading.saturating_sub(1);
                    match result {
                        Ok(tex) => {
                            self.status = format!("Texture: {}", tex.describe());
                            if let Some(o) = self.objects.iter_mut().find(|o| o.id == object) {
                                o.network = Some(Arc::new(ShadingNetwork::single_image(Param::base_color, tex)));
                            }
                            self.dirty = true;
                        }
                        Err(e) => self.status = format!("Texture failed: {e}"),
                    }
                }
                WorkerMsg::TexturesLoaded { results } => {
                    self.textures_loading = false;
                    let (mut ok, mut bytes, mut errors) = (0usize, 0usize, Vec::new());
                    for (key, result) in results {
                        match result {
                            Ok(t) => {
                                ok += 1;
                                bytes += t.bytes();
                                self.texture_cache.insert(key, t);
                            }
                            Err(e) => {
                                self.texture_failed.insert(key);
                                errors.push(e);
                            }
                        }
                    }
                    self.resolve_networks();
                    self.status = format!("Loaded {ok} textures ({})", fmt_bytes(bytes));
                    if !errors.is_empty() {
                        self.status.push_str(&format!(" · {} failed (see Import notes)", errors.len()));
                        if let Some(u) = &mut self.usd {
                            let n = errors.len();
                            u.warnings.extend(errors.into_iter().take(10).map(|e| format!("Texture: {e}")));
                            if n > 10 {
                                u.warnings.push(format!("… and {} more texture errors", n - 10));
                            }
                        }
                    }
                    // Maybe a newer stage referenced more textures meanwhile
                    if self.view_mode == ViewMode::Render || self.settings.textures {
                        self.ensure_textures(ctx);
                    }
                    self.dirty = true;
                }
                WorkerMsg::UsdLoaded { path, result } => {
                    self.loading = self.loading.saturating_sub(1);
                    match result {
                        Ok(imp) => self.apply_usd(ctx, imp),
                        Err(e) => self.status = format!("{}: {e}", path.display()),
                    }
                }
                WorkerMsg::EnvLoaded { path, result } => {
                    self.env_loading = false;
                    match result {
                        Ok(env) => {
                            let (tw, th, px) = &env.thumb;
                            let img = egui::ColorImage::from_rgba_unmultiplied([*tw, *th], px);
                            self.env_texture = Some(ctx.load_texture("env_thumb", img, egui::TextureOptions::LINEAR));
                            self.status = format!("Loaded environment {} ({}×{})", env.name, env.width, env.height);
                            if self.env.is_none() {
                                // The HDRI usually carries its own sun; avoid double lighting
                                self.settings.sun_enabled = false;
                            }
                            self.env = Some(Arc::new(env));
                            self.dirty = true;
                        }
                        Err(e) => self.status = format!("{}: {e}", path.display()),
                    }
                }
            }
        }
    }

    /// Show the current linear image through the viewer transform.
    fn upload_shown(&mut self, ctx: &egui::Context) {
        let Some((w, h, lin, raw)) = &self.shown else { return };
        let px = self.view.image(lin, *raw);
        let img = egui::ColorImage::from_rgba_unmultiplied([*w, *h], &px);
        match &mut self.texture {
            Some(tex) => tex.set(img, egui::TextureOptions::LINEAR),
            None => self.texture = Some(ctx.load_texture("render", img, egui::TextureOptions::LINEAR)),
        }
    }

    /// Viewer transform changed: re-encode what's on screen (never re-renders).
    fn redisplay(&mut self, ctx: &egui::Context) {
        match (&self.partial, self.rendering) {
            (Some(p), true) => p.dirty.store(true, Ordering::Release),
            _ => self.upload_shown(ctx),
        }
    }

    /// Save the last final render: .exr keeps linear radiance, .png/.tif/.jpg the display view.
    fn save_png(&mut self) {
        let Some(out) = &self.last_final else { return };
        let Some(path) = rfd::FileDialog::new()
            .add_filter("OpenEXR (linear)", &["exr"])
            .add_filter("PNG (display)", &["png"])
            .add_filter("JPEG (display)", &["jpg", "jpeg"])
            .set_file_name("render.exr")
            .save_file()
        else {
            return;
        };
        // EXR stays linear; 8-bit formats get what the viewer currently shows
        let display = self.view.image(&out.linear, out.raw);
        let result = output::write_image(&path, out.width, out.height, &out.linear, &display);
        self.status = match result {
            Ok(()) => format!("Saved {}", path.display()),
            Err(e) => format!("Save failed: {e}"),
        };
    }

    /// Right panel: scene contents (loading, scene graph / object list).
    fn scene_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading("Scene");
        ui.horizontal_wrapped(|ui| {
            if ui
                .button("Open…")
                .on_hover_text("OBJ, STL or USD (.usd/.usda/.usdc/.usdz). You can also drag files onto the window.")
                .clicked()
            {
                if let Some(paths) = rfd::FileDialog::new()
                    .add_filter(
                        "Meshes & USD",
                        &["obj", "stl", "usd", "usda", "usdc", "usdz", "OBJ", "STL", "USD", "USDA", "USDC", "USDZ"],
                    )
                    .pick_files()
                {
                    self.load_files(ctx, paths);
                }
            }
            if ui.button("Demo scene").clicked() {
                self.objects.clear();
                self.add_demo();
                self.frame_on_build = true;
                self.request_rebuild(ctx);
            }
            if ui.button("Clear").clicked() {
                self.objects.clear();
                self.usd = None;
                self.usd_object_ids.clear();
                self.usd_lights = Arc::new(LightSet::default());
                self.request_rebuild(ctx);
            }
        });
        ui.checkbox(&mut self.z_up_import, "Import OBJ/STL as Z-up (convert to Y-up)");
        ui.checkbox(&mut self.usd_apply_dome, "USD: use DomeLight as environment");
        ui.horizontal(|ui| {
            ui.label("USD: max triangles");
            ui.add(egui::DragValue::new(&mut self.usd_max_tris_m).range(0..=10_000).suffix(" M"))
                .on_hover_text("Memory guard for huge stages: import stops after this many triangles (0 = unlimited).\nRoughly 250–400 bytes per triangle today, because instances are expanded.");
        });
        if self.loading > 0 {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(format!("Loading {} file(s)…", self.loading));
            });
        }
        if self.building {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Building BVH…");
            });
        }

        ui.add_space(4.0);
        let mut rebuild = false;
        let mut remove = None;
        let mut materials_changed = false;
        let mut texture_for: Option<u32> = None;
        let mut clear_texture: Option<u32> = None;
        for (i, obj) in self.objects.iter_mut().enumerate() {
            if self.usd_object_ids.contains(&obj.id) {
                continue; // shown in the USD hierarchy instead
            }
            let before = obj.material;
            egui::CollapsingHeader::new(format!("{}  ·  {}", obj.name, obj.summary()))
                .id_salt(obj.id)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if ui.checkbox(&mut obj.visible, "Visible").changed() {
                            rebuild = true;
                        }
                        if ui.button("Remove").clicked() {
                            remove = Some(i);
                        }
                    });
                    ui.horizontal(|ui| {
                        if ui.button("Texture…").on_hover_text("Bind an image to base_color (uses the mesh UVs)").clicked() {
                            texture_for = Some(obj.id);
                        }
                        if obj.network.is_some() && ui.button("Clear texture").clicked() {
                            clear_texture = Some(obj.id);
                        }
                    });
                    material_editor(ui, &mut obj.material, obj.network.as_deref());
                });
            if obj.material != before {
                materials_changed = true;
            }
        }
        if let Some(i) = remove {
            self.objects.remove(i);
            rebuild = true;
        }
        if let Some(id) = texture_for {
            self.load_texture_for(ctx, id);
        }
        if let Some(id) = clear_texture {
            if let Some(o) = self.objects.iter_mut().find(|o| o.id == id) {
                o.network = None;
            }
            self.dirty = true;
        }
        if rebuild {
            self.request_rebuild(ctx);
        }
        if materials_changed {
            self.dirty = true; // materials don't need a BVH rebuild
        }

        if self.usd.is_some() {
            self.usd_ui(ui, ctx);
        }
    }

    /// Left panel: render, lighting and output settings.
    fn settings_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        // ---- mode switch ----
        ui.horizontal(|ui| {
            let big = |t: &str| egui::RichText::new(t).size(16.0).strong();
            if ui
                .selectable_label(self.view_mode == ViewMode::Viewport, big("Viewport"))
                .on_hover_text("Fast interactive shading: direct light + environment lookups, no secondary rays")
                .clicked()
                && self.view_mode != ViewMode::Viewport
            {
                self.view_mode = ViewMode::Viewport;
                self.dirty = true;
            }
            if ui
                .selectable_label(self.view_mode == ViewMode::Render, big("Render"))
                .on_hover_text("Full path tracing with the settings below (click again to restart)")
                .clicked()
            {
                self.view_mode = ViewMode::Render;
                self.ensure_textures(ctx);
                self.dirty = true;
            }
        });
        if self.view_mode == ViewMode::Viewport {
            let before = self.settings.clone();
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.settings.viewport_shadows, "Shadows");
                ui.checkbox(&mut self.settings.textures, "Textures")
                    .on_hover_text("Load and show textures in the viewport (Render mode always uses them)");
                ui.add(egui::Slider::new(&mut self.settings.viewport_spp, 1..=8).text("AA samples"));
            });
            if self.textures_loading {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(egui::RichText::new("Loading textures…").small());
                });
            } else if !self.settings.textures {
                let pending = self.pending_texture_keys().len();
                if pending > 0 {
                    ui.label(egui::RichText::new(format!("{pending} textures not loaded")).weak().small());
                }
            }
            if self.settings.textures && !before.textures {
                self.ensure_textures(ctx);
            }
            if self.settings != before {
                self.dirty = true;
            }
        }

        // ---- output size ----
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if ui
                .selectable_label(self.res_mode == ResMode::Fixed, "Resolution")
                .on_hover_text("Render at a fixed pixel size, letterboxed in the view")
                .clicked()
                && self.res_mode != ResMode::Fixed
            {
                self.res_mode = ResMode::Fixed;
                self.dirty = true;
            }
            if ui
                .selectable_label(self.res_mode == ResMode::Free, "Free mode")
                .on_hover_text("Follow the size of the view panel")
                .clicked()
                && self.res_mode != ResMode::Free
            {
                self.res_mode = ResMode::Free;
                self.dirty = true;
            }
        });
        if self.res_mode == ResMode::Fixed {
            let before = self.fixed_res;
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut self.fixed_res[0]).range(16..=16384).speed(4.0));
                ui.label("×");
                ui.add(egui::DragValue::new(&mut self.fixed_res[1]).range(16..=16384).speed(4.0));
                if ui.small_button("⇄").on_hover_text("Swap width and height").clicked() {
                    self.fixed_res.swap(0, 1);
                }
                egui::ComboBox::from_id_salt("res_preset").selected_text("Presets").show_ui(ui, |ui| {
                    for (name, res) in RESOLUTION_PRESETS {
                        let text = format!("{name}  ({}×{})", res[0], res[1]);
                        if ui.selectable_label(self.fixed_res == *res, text).clicked() {
                            self.fixed_res = *res;
                        }
                    }
                });
            });
            if self.fixed_res != before {
                self.dirty = true;
            }
        } else {
            let [w, h] = self.viewport_px;
            let s = self.res_scale;
            ui.label(
                egui::RichText::new(format!("{}×{}", (w as f32 * s).round(), (h as f32 * s).round()))
                    .weak()
                    .small(),
            );
        }

        ui.separator();
        ui.heading("Render settings");
        let before = self.settings.clone();
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.settings.mode, RenderMode::Shaded, "Shaded");
            ui.selectable_value(&mut self.settings.mode, RenderMode::Normals, "Normals");
            ui.selectable_value(&mut self.settings.mode, RenderMode::BvhHeatmap, "Tri heatmap")
                .on_hover_text("Triangles tested per camera ray");
            ui.selectable_value(&mut self.settings.mode, RenderMode::NodeHeatmap, "Node heatmap")
                .on_hover_text("BVH nodes visited per camera ray");
        });
        ui.add(egui::Slider::new(&mut self.settings.spp, 1..=64).text("Samples / pixel"));
        ui.add(egui::Slider::new(&mut self.settings.max_bounces, 0..=8).text("Max bounces"));
        ui.checkbox(&mut self.settings.shadows, "Shadows");
        ui.checkbox(&mut self.settings.ground, "Ground plane");
        ui.horizontal(|ui| {
            ui.label("Sampler");
            for kind in [SamplerKind::ZSobol, SamplerKind::Random] {
                ui.selectable_value(&mut self.settings.sampler, kind, kind.label());
            }
        })
        .response
        .on_hover_text("Z-Sobol: Z-ordered Owen-scrambled Sobol (Ahmed & Wonka 2020, as in pbrt-v4). Random: independent samples (baseline).");
        ui.horizontal(|ui| {
            ui.label("Bucket size");
            for b in [16u32, 32, 64, 128] {
                ui.selectable_value(&mut self.settings.bucket_size, b, b.to_string());
            }
        });
        if matches!(self.settings.mode, RenderMode::BvhHeatmap | RenderMode::NodeHeatmap) {
            ui.add(egui::Slider::new(&mut self.settings.heatmap_max, 1..=4096).logarithmic(true).text("Heatmap max"));
        }
        if self.settings != before {
            self.dirty = true;
        }

        self.lighting_ui(ui, ctx);

        ui.separator();
        ui.heading("Camera & output");
        if ui.add(egui::Slider::new(&mut self.camera.fov_deg, 5.0..=120.0).text("FOV°")).changed() {
            self.dirty = true;
        }
        if self.res_mode == ResMode::Free
            && ui.add(egui::Slider::new(&mut self.res_scale, 0.25..=2.0).text("Resolution scale")).changed()
        {
            self.dirty = true;
        }
        if ui.add(egui::Slider::new(&mut self.threads, 1..=self.max_threads).text("Threads")).changed() {
            self.pool = make_pool(self.threads);
            self.dirty = true;
        }

        ui.horizontal(|ui| {
            if ui.button("Frame all").clicked() {
                self.frame_all();
            }
            if ui.add_enabled(self.last_final.is_some(), egui::Button::new("Save image…")).clicked() {
                self.save_png();
            }
        });

    }
}

impl App {
    /// Memory breakdown for the stats bar: (label, bytes) plus process total.
    fn memory_report(&mut self) -> (Option<usize>, Vec<(&'static str, usize)>) {
        // Process memory is a syscall: refresh it at most twice a second
        let stale = self.process_mem_at.map_or(true, |t| t.elapsed() > Duration::from_millis(500));
        if stale {
            self.process_mem = memory_stats::memory_stats().map(|m| m.physical_mem);
            self.process_mem_at = Some(Instant::now());
        }
        // Every resident BLAS once (objects, hidden or not, and USD prototypes)
        let mut blas_seen: HashSet<*const scene::Blas> = HashSet::new();
        let (mut geo, mut bvh) = (0usize, 0usize);
        let usd_blas = self.usd.iter().flat_map(|u| u.blas.iter());
        for b in self.objects.iter().map(|o| &o.blas).chain(usd_blas) {
            if blas_seen.insert(Arc::as_ptr(b)) {
                let (g, n) = b.memory();
                geo += g;
                bvh += n;
            }
        }
        let (tlas_bytes, instance_bytes) = self.scene.top_level_memory();
        // Textures are shared between materials: count each once
        let mut seen: HashSet<*const texturing::Texture> = HashSet::new();
        let mut textures = 0usize;
        let usd_nets = self.usd.iter().flat_map(|u| u.networks.iter().flatten());
        for net in self.objects.iter().filter_map(|o| o.network.as_ref()).chain(usd_nets) {
            for t in net.textures() {
                if seen.insert(Arc::as_ptr(t)) {
                    textures += t.bytes();
                }
            }
        }
        let env = self.env.as_ref().map_or(0, |e| e.bytes());
        (
            self.process_mem,
            vec![
                ("geometry", geo),
                ("BVH", bvh + tlas_bytes),
                ("instances", instance_bytes),
                ("textures", textures),
                ("env map", env),
                ("image", self.image_bytes),
            ],
        )
    }

    /// Status bar under the render view (5 rows, white on black):
    /// scene/BVH · memory · last frame · progress/status · controls.
    fn stats_ui(&mut self, ui: &mut egui::Ui) {
        const SIZE: f32 = 13.5;
        let label = |t: &str| egui::RichText::new(t).size(SIZE).color(egui::Color32::from_gray(150));
        let value = |t: String| egui::RichText::new(t).size(SIZE).monospace().color(egui::Color32::WHITE);
        let (process, parts) = self.memory_report();
        let s = &self.scene;
        ui.spacing_mut().item_spacing = egui::vec2(10.0, 4.0);

        // 1: scene + acceleration structure
        ui.horizontal(|ui| {
            ui.label(label("Geometry"));
            let total = s.triangles + s.instanced_triangles;
            let text = if s.usd_instances == 0 {
                format!("{} tris · {} spheres · {} objects", fmt_count(total), fmt_count(s.spheres), self.objects.len())
            } else {
                format!(
                    "{} tris ({} stored) · {} instances of {} prototypes · {} spheres",
                    fmt_count(total),
                    fmt_count(s.unique_triangles),
                    fmt_count(s.usd_instances),
                    s.usd_prototypes,
                    fmt_count(s.spheres)
                )
            };
            let text = if s.curves > 0 { format!("{text} · {} curve segs", fmt_count(s.curves)) } else { text };
            ui.label(value(text));
            ui.label(label("BVH"));
            ui.label(value(format!("{} nodes · {:.1} ms build", fmt_count(s.node_count), s.build_time.as_secs_f64() * 1000.0)));
        });
        // 2: memory
        ui.horizontal(|ui| {
            ui.label(label("Memory"));
            let total = process.map_or("n/a".to_string(), fmt_bytes);
            let breakdown: Vec<String> = parts.iter().map(|(n, b)| format!("{n} {}", fmt_bytes(*b))).collect();
            ui.label(value(format!("{total} process")))
                .on_hover_text("Resident memory of the whole application, as reported by the OS");
            ui.label(value(format!("· {}", breakdown.join(" · "))))
                .on_hover_text("Estimated sizes of the main renderer data structures");
        });
        // 3: last frame
        ui.horizontal(|ui| {
            ui.label(label("Last frame"));
            let info = if self.render_info.is_empty() { "—".to_string() } else { self.render_info.replace('\n', " · ") };
            ui.label(value(info));
        });
        // 4: progress / status message
        ui.horizontal(|ui| {
            if self.rendering && !self.render_is_preview {
                let done = self.progress.load(Ordering::Relaxed) as f32 / self.render_rows.max(1) as f32;
                ui.label(label("Rendering"));
                ui.add(egui::ProgressBar::new(done.min(1.0)).show_percentage().desired_width(220.0));
            } else {
                ui.label(label("Status"));
                let msg = if self.status.is_empty() { "Ready".to_string() } else { self.status.clone() };
                ui.label(value(msg));
            }
            ui.label(label("·  LMB orbit · RMB/MMB pan · wheel zoom · dbl-click frame"));
        });
        // 5: ray / traversal counters of the last render
        ui.horizontal(|ui| {
            ui.label(label("Rays"));
            match &self.last_counters {
                Some(c) => {
                    let per = |x: u64| {
                        let hits = (c.camera + c.bounce + c.shadow).max(1);
                        x as f64 / hits as f64
                    };
                    ui.label(value(format!(
                        "{} camera · {} bounce · {} shadow",
                        fmt_count(c.camera as usize),
                        fmt_count(c.bounce as usize),
                        fmt_count(c.shadow as usize)
                    )));
                    ui.label(label("per ray"));
                    ui.label(value(format!(
                        "{:.1} nodes · {:.1} tri tests · {:.2} instances",
                        per(c.nodes),
                        per(c.tri_tests),
                        per(c.instance_entries)
                    )))
                    .on_hover_text("Averages over every traced ray (camera, bounce and shadow)");
                }
                None => {
                    ui.label(value("—".to_string()));
                }
            }
        });
    }

    fn usd_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.separator();
        let mut remove = false;
        ui.horizontal(|ui| {
            ui.heading("USD stage");
            if ui.small_button("Remove").clicked() {
                remove = true;
            }
        });
        if remove {
            self.remove_usd(ctx);
            return;
        }

        let mut view: Option<usd::UsdCamera> = None;
        let mut reload: Option<PathBuf> = None;
        let mut vis_changed = false;
        let mut frame_node: Option<usize> = None;
        let mut mat_edits: Vec<(usize, Material)> = Vec::new();

        if let Some(u) = &mut self.usd {
            let mpu = u.meters_per_unit.map(|m| format!(", {m} m/unit")).unwrap_or_default();
            ui.label(format!("{}  (upAxis {}{})", u.name, u.up_axis, mpu));
            ui.label(
                egui::RichText::new(format!(
                    "{} prims · {} triangles ({} stored) · {} materials · {} instances of {} prototypes · {} texture files · {:.0} ms",
                    fmt_count(u.nodes.len().saturating_sub(1)),
                    fmt_count(u.stats.triangles),
                    fmt_count(u.stats.unique_triangles),
                    u.materials.len(),
                    fmt_count(u.stats.render_instances),
                    u.blas.len(),
                    u.stats.textures,
                    u.stats.load_ms
                ))
                .small(),
            );
            if let Some((start, end)) = u.time_range {
                ui.horizontal(|ui| {
                    ui.label("Frame");
                    ui.add(egui::DragValue::new(&mut self.usd_frame).range(start..=end).speed(0.25));
                    if ui.button("Reload at frame").clicked() {
                        reload = Some(u.path.clone());
                    }
                });
            }

            // ---------------- hierarchy ----------------
            ui.horizontal(|ui| {
                ui.strong("Hierarchy");
                if ui.small_button("Show all").clicked() {
                    u.vis.iter_mut().for_each(|v| *v = true);
                    vis_changed = true;
                }
            });
            let mut select = None;
            // Static height, independent of the window size
            let tree_height = 380.0;
            egui::Frame::group(ui.style()).show(ui, |ui| {
                egui::ScrollArea::both()
                    .id_salt("usd_tree")
                    // Always occupies the base height, even for short trees
                    .min_scrolled_height(tree_height)
                    .max_height(tree_height)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for k in 0..u.nodes[0].children.len() {
                            let c = u.nodes[0].children[k];
                            tree_node_ui(ui, u, c, 0, &mut vis_changed, &mut select);
                        }
                    });
            });
            if let Some(sel) = select {
                u.selected = if u.selected == Some(sel) { None } else { Some(sel) };
            }

            // ---------------- selected prim ----------------
            if let Some(sel) = u.selected {
                let n = &u.nodes[sel];
                ui.add_space(4.0);
                ui.strong("Selected prim");
                ui.label(egui::RichText::new(&n.path).monospace().small());
                let ty = if n.type_name.is_empty() { "(untyped)" } else { n.type_name.as_str() };
                let mut tags = Vec::new();
                let f = n.flags;
                for (on, t) in [
                    (f.instance, "instance"),
                    (f.instance_proxy, "instance proxy"),
                    (f.prototype, "prototype"),
                    (f.inactive, "inactive"),
                    (f.invisible, "invisible"),
                    (f.non_render_purpose, "guide/proxy purpose"),
                ] {
                    if on {
                        tags.push(t);
                    }
                }
                let tags = if tags.is_empty() { String::new() } else { format!("  [{}]", tags.join(", ")) };
                ui.label(format!(
                    "{ty}{tags}\n{} descendant prims · {} children · {} triangles",
                    fmt_count(u.subtree_prims[sel]),
                    n.children.len(),
                    fmt_count(u.subtree_tris[sel])
                ));

                let camera = u.cameras.iter().find(|c| c.name == n.path).cloned();
                ui.horizontal(|ui| {
                    if ui.button("Frame").on_hover_text("Frame this prim in the viewport").clicked() {
                        frame_node = Some(sel);
                    }
                    if ui.button("Isolate").on_hover_text("Hide everything else").clicked() {
                        u.vis.iter_mut().for_each(|v| *v = false);
                        // the prim, its ancestors and its descendants stay visible
                        let mut a = Some(sel);
                        while let Some(i) = a {
                            u.vis[i] = true;
                            a = u.nodes[i].parent;
                        }
                        let mut stack = vec![sel];
                        while let Some(i) = stack.pop() {
                            u.vis[i] = true;
                            stack.extend(&u.nodes[i].children);
                        }
                        vis_changed = true;
                    }
                    if let Some(cam) = camera {
                        if ui.button("View through").clicked() {
                            view = Some(cam);
                        }
                    }
                });

                // Materials used in this subtree (editable; edits apply everywhere the material is used)
                let mut used: Vec<usize> = Vec::new();
                let mut stack = vec![sel];
                while let Some(i) = stack.pop() {
                    stack.extend(&u.nodes[i].children);
                    for &ci in &u.node_chunks[i] {
                        let m = u.chunks[ci].material;
                        if !used.contains(&m) {
                            used.push(m);
                        }
                    }
                    if used.len() >= 32 {
                        break;
                    }
                }
                if !used.is_empty() {
                    ui.label(egui::RichText::new(format!("Materials ({}{})", used.len(), if used.len() >= 32 { "+" } else { "" })).weak());
                }
                for mi in used {
                    let (name, mat) = &u.materials[mi];
                    let mut m = *mat;
                    egui::CollapsingHeader::new(name.as_str()).id_salt(("usd_mat", mi)).show(ui, |ui| {
                        material_editor(ui, &mut m, u.networks[mi].as_deref());
                    });
                    if m != *mat {
                        mat_edits.push((mi, m));
                    }
                }
            }

            // ---------------- lights / cameras / notes ----------------
            if !u.cameras.is_empty() {
                egui::CollapsingHeader::new(format!("Cameras ({})", u.cameras.len())).id_salt("usd_cams").show(ui, |ui| {
                    for cam in &u.cameras {
                        ui.horizontal(|ui| {
                            if ui.small_button("View").clicked() {
                                view = Some(cam.clone());
                            }
                            ui.label(&cam.name);
                        });
                    }
                });
            }
            if let Some(d) = &u.dome {
                let tex = d
                    .texture
                    .as_ref()
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "constant color".into());
                ui.label(egui::RichText::new(format!("DomeLight: {tex}, intensity {:.2}", d.intensity)).small());
            }
            if !u.warnings.is_empty() {
                egui::CollapsingHeader::new(format!("Import notes ({})", u.warnings.len()))
                    .id_salt("usd_warnings")
                    .show(ui, |ui| {
                        for w in &u.warnings {
                            ui.label(w);
                        }
                    });
            }
        }

        if self.usd.as_ref().is_some_and(|u| u.n_lights > 0) {
            let before = self.settings.clone();
            let n = self.usd_lights.local_count() + self.usd_lights.distant.len();
            ui.checkbox(&mut self.settings.usd_lights, format!("USD lights ({n})"));
            ui.add(egui::Slider::new(&mut self.settings.light_samples, 1..=16).text("Light samples / hit"))
                .on_hover_text("Lights picked per shading point through the light BVH (importance-based)");
            ui.checkbox(&mut self.settings.lights_camera_visible, "Area lights visible to camera")
                .on_hover_text("Lights are always visible in reflections; this also shows them to camera rays");
            ui.add(
                egui::Slider::new(&mut self.settings.usd_light_scale, 0.0001..=100.0)
                    .logarithmic(true)
                    .text("USD light scale"),
            )
            .on_hover_text("USD light units vary between DCCs; scale them to taste (exposure works too).");
            if self.settings != before {
                self.dirty = true;
            }
        }

        for (mi, m) in mat_edits {
            self.set_usd_material(mi, m);
        }
        if vis_changed {
            self.apply_usd_visibility();
            self.request_rebuild(ctx);
        }
        if let Some(n) = frame_node {
            if let Some((mn, mx)) = self.usd_subtree_bounds(n) {
                self.camera.frame(mn, mx);
                self.dirty = true;
            }
        }
        if let Some(cam) = view {
            self.view_usd_camera(&cam);
        }
        if let Some(path) = reload {
            let t = self.usd_frame;
            self.load_usd(ctx, path, Some(t));
        }
    }

    fn lighting_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.separator();
        ui.heading("Lighting");
        ui.horizontal(|ui| {
            if ui
                .button("Load HDRI…")
                .on_hover_text("Equirectangular .exr / .hdr / .hdri (you can also drop it on the window)")
                .clicked()
            {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("HDR environment", &["exr", "hdr", "hdri", "EXR", "HDR", "HDRI"])
                    .pick_file()
                {
                    self.load_env(ctx, path);
                }
            }
            if ui.add_enabled(self.env.is_some(), egui::Button::new("Remove HDRI")).clicked() {
                self.env = None;
                self.env_texture = None;
                self.settings.sun_enabled = true;
                self.dirty = true;
            }
        });
        if self.env_loading {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Loading environment (building IBL tables)…");
            });
        }

        let before = self.settings.clone();
        if let (Some(env), Some(tex)) = (&self.env, &self.env_texture) {
            ui.label(format!("{}  ({}×{})", env.name, env.width, env.height));
            let w = ui.available_width().min(300.0);
            ui.image((tex.id(), egui::vec2(w, w * 0.5)));
            ui.add(egui::Slider::new(&mut self.settings.env_intensity, 0.01..=20.0).logarithmic(true).text("Intensity"));
            ui.add(egui::Slider::new(&mut self.settings.env_rotation, -180.0..=180.0).text("Rotation°"));
            ui.checkbox(&mut self.settings.env_background, "Show as background");
            ui.add(egui::Slider::new(&mut self.settings.ibl_samples, 1..=16).text("Env light samples / hit"))
                .on_hover_text("Importance-sampled environment shadow rays per shading point (MIS with BSDF sampling)");
        } else {
            ui.label("No HDRI loaded: using procedural sky.");
            ui.add(egui::Slider::new(&mut self.settings.ambient, 0.0..=2.0).text("Sky intensity"));
        }

        ui.checkbox(&mut self.settings.sun_enabled, "Sun (directional light)");
        if self.settings.sun_enabled {
            ui.add(egui::Slider::new(&mut self.settings.sun_intensity, 0.0..=20.0).text("Sun intensity"));
            ui.add(egui::Slider::new(&mut self.settings.light_azimuth, -180.0..=180.0).text("Sun azimuth°"));
            ui.add(egui::Slider::new(&mut self.settings.light_elevation, 1.0..=89.0).text("Sun elevation°"));
        }

        ui.add_space(4.0);
        ui.add(egui::Slider::new(&mut self.settings.clamp, 0.0..=100.0).text("Firefly clamp (0 = off)"));

        if self.settings != before {
            self.dirty = true;
        }

        // Viewer: display transform only, applied to the linear image (no re-render)
        ui.separator();
        ui.heading("Viewer");
        let view_before = self.view;
        ui.checkbox(&mut self.view.srgb, "sRGB curve")
            .on_hover_text("Encode linear pixels with the sRGB transfer function. Off shows raw linear values.");
        ui.add(egui::Slider::new(&mut self.view.exposure, -6.0..=6.0).text("Exposure (EV)"));
        ui.checkbox(&mut self.view.aces, "ACES look").on_hover_text("Optional filmic tone curve before encoding (viewer only)");
        if self.view != view_before {
            self.redisplay(ctx);
        }
    }
}

/// Effective visibility per hierarchy node: its toggle AND every ancestor's.
fn effective_visibility(u: &UsdState) -> Vec<bool> {
    let mut eff = vec![true; u.nodes.len()];
    for i in 0..u.nodes.len() {
        eff[i] = u.vis[i] && u.nodes[i].parent.map_or(true, |p| eff[p]);
    }
    eff
}

/// Human-readable byte count.
fn fmt_bytes(b: usize) -> String {
    let b = b as f64;
    if b >= 1024.0 * 1024.0 * 1024.0 {
        format!("{:.2} GB", b / (1024.0 * 1024.0 * 1024.0))
    } else if b >= 1024.0 * 1024.0 {
        format!("{:.0} MB", b / (1024.0 * 1024.0))
    } else if b >= 1024.0 {
        format!("{:.0} KB", b / 1024.0)
    } else {
        format!("{b:.0} B")
    }
}

/// One row of the stage hierarchy (recursive). Children are only laid out when expanded,
/// so even very large stages stay responsive.
fn tree_node_ui(
    ui: &mut egui::Ui,
    u: &mut UsdState,
    i: usize,
    depth: usize,
    vis_changed: &mut bool,
    select: &mut Option<usize>,
) {
    if u.nodes[i].children.is_empty() {
        ui.horizontal(|ui| {
            ui.add_space(ui.spacing().indent);
            node_row(ui, u, i, vis_changed, select);
        });
        return;
    }
    let id = ui.make_persistent_id(("usd_node", u.nodes[i].path.as_str()));
    egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, depth == 0)
        .show_header(ui, |ui| node_row(ui, u, i, vis_changed, select))
        .body(|ui| {
            for k in 0..u.nodes[i].children.len() {
                let c = u.nodes[i].children[k];
                tree_node_ui(ui, u, c, depth + 1, vis_changed, select);
            }
        });
}

fn node_row(ui: &mut egui::Ui, u: &mut UsdState, i: usize, vis_changed: &mut bool, select: &mut Option<usize>) {
    let n = &u.nodes[i];
    let f = n.flags;
    if ui.checkbox(&mut u.vis[i], "").on_hover_text("Show / hide (includes children)").changed() {
        *vis_changed = true;
    }
    let dim = f.inactive || f.invisible || f.non_render_purpose || f.display_only || f.prototype;
    let mut text = egui::RichText::new(&n.name);
    if dim {
        text = text.weak();
    }
    if f.instance || f.instance_proxy {
        text = text.italics();
    }
    if ui.selectable_label(u.selected == Some(i), text).clicked() {
        *select = Some(i);
    }
    let mut info = n.type_name.clone();
    if f.instance {
        info.push_str(" · instance");
    }
    // Groups show how many prims they contain; anything with geometry shows its triangles
    if u.subtree_prims[i] > 0 {
        info.push_str(&format!(" · {} prims", fmt_count(u.subtree_prims[i])));
    }
    if u.subtree_tris[i] > 0 {
        info.push_str(&format!(" · {} tris", fmt_count(u.subtree_tris[i])));
    }
    if !info.is_empty() {
        ui.label(egui::RichText::new(info).weak().small());
    }
}

/// OpenPBR parameter editor, grouped like the spec's parameter reference.
fn material_editor(ui: &mut egui::Ui, m: &mut Material, network: Option<&ShadingNetwork>) {
    if let Some(net) = network {
        ui.label(egui::RichText::new("Texture bindings (override the values below):").weak().small());
        for line in net.describe() {
            ui.label(egui::RichText::new(format!("  {line}")).monospace().small());
        }
    }
    let slider = |ui: &mut egui::Ui, v: &mut f32, range: std::ops::RangeInclusive<f32>, label: &str| {
        ui.add(egui::Slider::new(v, range).text(label));
    };
    let color = |ui: &mut egui::Ui, c: &mut [f32; 3], label: &str| {
        ui.horizontal(|ui| {
            ui.color_edit_button_rgb(c);
            ui.label(label);
        });
    };

    egui::ComboBox::from_id_salt("openpbr_preset")
        .selected_text("Preset…")
        .show_ui(ui, |ui| {
            for (name, preset) in shading::material::presets() {
                if ui.selectable_label(false, name).clicked() {
                    *m = preset;
                }
            }
        });

    egui::CollapsingHeader::new("Base").default_open(true).show(ui, |ui| {
        slider(ui, &mut m.base_weight, 0.0..=1.0, "Weight");
        color(ui, &mut m.base_color, "Color");
        slider(ui, &mut m.base_metalness, 0.0..=1.0, "Metalness");
        slider(ui, &mut m.base_diffuse_roughness, 0.0..=1.0, "Diffuse roughness");
    });
    egui::CollapsingHeader::new("Specular").default_open(true).show(ui, |ui| {
        slider(ui, &mut m.specular_weight, 0.0..=2.0, "Weight");
        color(ui, &mut m.specular_color, "Color / metal edge tint");
        slider(ui, &mut m.specular_roughness, 0.0..=1.0, "Roughness");
        slider(ui, &mut m.specular_roughness_anisotropy, 0.0..=1.0, "Anisotropy");
        slider(ui, &mut m.specular_ior, 1.0..=3.0, "IOR");
    });
    egui::CollapsingHeader::new("Transmission").show(ui, |ui| {
        slider(ui, &mut m.transmission_weight, 0.0..=1.0, "Weight");
        color(ui, &mut m.transmission_color, "Color");
        ui.add(egui::Slider::new(&mut m.transmission_depth, 0.0..=10.0).logarithmic(true).text("Depth"));
        slider(ui, &mut m.transmission_dispersion_scale, 0.0..=1.0, "Dispersion scale");
        slider(ui, &mut m.transmission_dispersion_abbe_number, 9.0..=91.0, "Abbe number");
    });
    egui::CollapsingHeader::new("Subsurface").show(ui, |ui| {
        slider(ui, &mut m.subsurface_weight, 0.0..=1.0, "Weight");
        color(ui, &mut m.subsurface_color, "Color");
        ui.label(egui::RichText::new("Rendered as diffuse for now (no volumetric random walk)").weak().small());
    });
    egui::CollapsingHeader::new("Coat").show(ui, |ui| {
        slider(ui, &mut m.coat_weight, 0.0..=1.0, "Weight");
        color(ui, &mut m.coat_color, "Color");
        slider(ui, &mut m.coat_roughness, 0.0..=1.0, "Roughness");
        slider(ui, &mut m.coat_roughness_anisotropy, 0.0..=1.0, "Anisotropy");
        slider(ui, &mut m.coat_ior, 1.0..=3.0, "IOR");
        slider(ui, &mut m.coat_darkening, 0.0..=1.0, "Darkening");
    });
    egui::CollapsingHeader::new("Fuzz").show(ui, |ui| {
        slider(ui, &mut m.fuzz_weight, 0.0..=1.0, "Weight");
        color(ui, &mut m.fuzz_color, "Color");
        slider(ui, &mut m.fuzz_roughness, 0.0..=1.0, "Roughness");
    });
    egui::CollapsingHeader::new("Thin film").show(ui, |ui| {
        slider(ui, &mut m.thin_film_weight, 0.0..=1.0, "Weight");
        slider(ui, &mut m.thin_film_thickness, 0.0..=2.0, "Thickness (µm)");
        slider(ui, &mut m.thin_film_ior, 1.0..=3.0, "IOR");
    });
    egui::CollapsingHeader::new("Emission").show(ui, |ui| {
        ui.add(egui::Slider::new(&mut m.emission_luminance, 0.0..=1000.0).logarithmic(true).text("Luminance"));
        color(ui, &mut m.emission_color, "Color");
    });
    egui::CollapsingHeader::new("Geometry").show(ui, |ui| {
        slider(ui, &mut m.geometry_opacity, 0.0..=1.0, "Opacity");
        ui.checkbox(&mut m.geometry_thin_walled, "Thin walled");
    });
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_workers(ctx);

        // Drag-and-drop mesh files
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().filter_map(|f| f.path.clone()).collect());
        if !dropped.is_empty() {
            let (envs, meshes): (Vec<PathBuf>, Vec<PathBuf>) =
                dropped.into_iter().partition(|p| envmap::is_env_file(p));
            if let Some(path) = envs.into_iter().last() {
                self.load_env(ctx, path);
            }
            if !meshes.is_empty() {
                self.load_files(ctx, meshes);
            }
        }

        // Layout: scene on the left, render view + stats in the middle, settings on the right
        // Show finished buckets of the render in flight
        if let (true, Some(p)) = (self.rendering, self.partial.clone()) {
            if p.dirty.swap(false, Ordering::Acquire) {
                let px = self.view.image(&p.linear.lock().unwrap(), p.raw);
                if px.len() == p.width * p.height * 4 {
                    let img = egui::ColorImage::from_rgba_unmultiplied([p.width, p.height], &px);
                    match &mut self.texture {
                        Some(tex) => tex.set(img, egui::TextureOptions::LINEAR),
                        None => self.texture = Some(ctx.load_texture("render", img, egui::TextureOptions::LINEAR)),
                    }
                }
            }
        }

        egui::SidePanel::left("scene")
            .resizable(true)
            .default_width(380.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().id_salt("scene_scroll").show(ui, |ui| self.scene_ui(ui, ctx));
            });
        egui::SidePanel::right("settings")
            .resizable(true)
            .default_width(320.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().id_salt("settings_scroll").show(ui, |ui| self.settings_ui(ui, ctx));
            });
        // Added after the side panels, so it only spans the middle column
        egui::TopBottomPanel::bottom("stats")
            .resizable(false)
            .exact_height(122.0) // room for 5 rows
            .frame(egui::Frame::default().fill(egui::Color32::BLACK).inner_margin(egui::Margin::symmetric(10, 6)))
            .show(ctx, |ui| {
                self.stats_ui(ui);
            });

        egui::CentralPanel::default()
            .frame(egui::Frame::default().fill(egui::Color32::from_gray(18)))
            .show(ctx, |ui| {
                let avail = ui.available_size();
                let ppp = ctx.pixels_per_point();
                let vp = [(avail.x * ppp) as usize, (avail.y * ppp) as usize];
                if vp != self.viewport_px {
                    self.viewport_px = vp;
                    // In Resolution mode a panel resize only changes the display, not the render
                    if self.res_mode == ResMode::Free {
                        self.dirty = true;
                    }
                }

                let (rect, resp) = ui.allocate_exact_size(avail, egui::Sense::click_and_drag());
                // Where the image goes: whole panel (free) or fitted & centred, never above 1:1 (fixed)
                let img_rect = match self.res_mode {
                    ResMode::Free => rect,
                    ResMode::Fixed => {
                        let size = egui::vec2(self.fixed_res[0] as f32 / ppp, self.fixed_res[1] as f32 / ppp);
                        let fit = (rect.width() / size.x).min(rect.height() / size.y).min(1.0);
                        egui::Rect::from_center_size(rect.center(), size * fit)
                    }
                };
                let painter = ui.painter_at(rect);
                if self.res_mode == ResMode::Fixed {
                    painter.rect_filled(rect, 0.0, egui::Color32::from_gray(38));
                }
                if let Some(tex) = &self.texture {
                    let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
                    painter.image(tex.id(), img_rect, uv, egui::Color32::WHITE);
                    // Outline the buckets being rendered right now
                    if let (true, Some(p)) = (self.rendering, &self.partial) {
                        let (sx, sy) = (img_rect.width() / p.width as f32, img_rect.height() / p.height as f32);
                        let stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(255, 170, 40));
                        for a in &p.active {
                            let k = a.load(Ordering::Relaxed);
                            if k == 0 || k as usize > p.order.len() {
                                continue;
                            }
                            let (x0, y0, x1, y1) = p.rect(k as usize - 1);
                            let r = egui::Rect::from_min_max(
                                img_rect.min + egui::vec2(x0 as f32 * sx, y0 as f32 * sy),
                                img_rect.min + egui::vec2(x1 as f32 * sx, y1 as f32 * sy),
                            );
                            painter.rect_stroke(r, 0.0, stroke, egui::StrokeKind::Inside);
                        }
                    }
                    if self.res_mode == ResMode::Fixed {
                        painter.rect_stroke(img_rect, 0.0, egui::Stroke::new(1.0_f32, egui::Color32::from_gray(70)), egui::StrokeKind::Outside);
                    }
                    // Mode badge
                    let label = match self.view_mode {
                        ViewMode::Viewport => "VIEWPORT".to_string(),
                        ViewMode::Render if self.rendering && !self.render_is_preview => format!(
                            "RENDERING {:.0}%",
                            100.0 * self.progress.load(Ordering::Relaxed) as f32 / self.render_rows.max(1) as f32
                        ),
                        ViewMode::Render if self.textures_loading => "LOADING TEXTURES…".to_string(),
                        ViewMode::Render => "RENDER".to_string(),
                    };
                    let label = match self.res_mode {
                        ResMode::Fixed => format!("{label}  {}×{}", self.fixed_res[0], self.fixed_res[1]),
                        ResMode::Free => label,
                    };
                    let pos = img_rect.left_top() + egui::vec2(10.0, 8.0);
                    painter.text(
                        pos + egui::vec2(1.0, 1.0),
                        egui::Align2::LEFT_TOP,
                        &label,
                        egui::FontId::monospace(12.0),
                        egui::Color32::from_black_alpha(160),
                    );
                    painter.text(pos, egui::Align2::LEFT_TOP, &label, egui::FontId::monospace(12.0), egui::Color32::from_gray(230));
                } else {
                    painter.text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "Open or drop an OBJ / STL file",
                        egui::FontId::proportional(18.0),
                        egui::Color32::GRAY,
                    );
                }

                // Camera controls
                let cam_before = self.camera;
                if resp.dragged_by(egui::PointerButton::Primary) {
                    let d = resp.drag_delta();
                    self.camera.orbit(d.x, d.y);
                }
                if resp.dragged_by(egui::PointerButton::Secondary) || resp.dragged_by(egui::PointerButton::Middle) {
                    let d = resp.drag_delta();
                    self.camera.pan(d.x, d.y, img_rect.height());
                }
                let mut scrolled = false;
                if resp.hovered() {
                    let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll != 0.0 {
                        self.camera.zoom((-scroll * 0.0025).exp());
                        scrolled = true;
                    }
                }
                if resp.double_clicked() {
                    self.frame_all();
                }
                if self.camera != cam_before {
                    self.dirty = true;
                }
                self.interacting = resp.dragged() || scrolled;
            });

        // Render scheduling:
        //  - any change -> fast low-res preview (never cancel an in-flight preview, just queue)
        //  - once idle  -> full-quality render
        if self.dirty {
            let can_start = !self.rendering || !self.render_is_preview;
            if can_start && self.start_render(ctx, true) {
                self.dirty = false;
                self.need_final = true;
            }
        } else if self.need_final && !self.interacting && !self.rendering {
            // Render mode: the full render waits until every texture is resident
            let waiting = self.view_mode == ViewMode::Render && !self.textures_ready();
            if waiting && !self.textures_loading {
                self.ensure_textures(ctx); // never wait on textures nobody is loading
            }
            if !waiting && self.start_render(ctx, false) {
                self.need_final = false;
            }
        }

        if self.rendering || self.building || self.loading > 0 || self.env_loading || self.textures_loading {
            ctx.request_repaint_after(Duration::from_millis(50));
        }
    }
}