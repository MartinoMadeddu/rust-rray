//! `rray-gui`: interactive front end for `rray-render` / `rray-usd`.
//!
//! * `main.rs`: app state and shared types
//! * `app.rs`: behaviour (scene management, render scheduling, workers, `update`)
//! * `scene_panel.rs` / `settings_panel.rs` / `stats_bar.rs`: UI

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui;
use rray_render::camera::Camera;
use rray_render::film::display::ViewTransform;
use rray_render::film::{output, ProgressImage};
use rray_render::geom as scene;
use rray_render::lights::environment::{self as envmap, Environment};
use rray_render::lights::LightSet;
use rray_render::render::{self, RayCounters, RenderJob, RenderMode, RenderOutput, RenderSettings};
use rray_render::sampling::SamplerKind;
use rray_render::shading::network::{Param, ShadingNetwork};
use rray_render::shading::{self, Material};
use rray_render::texturing::{self, TextureKey};
use rray_usd as usd;
use scene::{fmt_count, LoadedMesh, Scene, SceneObject};

mod app;
mod scene_panel;
mod settings_panel;
mod stats_bar;

use scene_panel::*;
use settings_panel::*;
use stats_bar::*;

fn main() -> Result<(), eframe::Error> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1400.0, 900.0])
            .with_title(format!("Rray Render - gui {}", rray_render::version())),
        ..Default::default()
    };
    eframe::run_native("Rray Render - gui", options, Box::new(|cc| Ok(Box::new(App::new(cc)))))
}

/// Messages from background workers back to the UI thread.
/// Phases of a USD load, from Open to the first image shown.
struct LoadTimer {
    start: Instant,
    /// Import finished and arrived on the UI thread
    imported: Option<f64>,
    /// `apply_usd` (hierarchy, materials, lights) on the UI thread
    apply: Option<f64>,
    /// Top-level scene built
    scene: Option<f64>,
}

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
    /// The materials as imported (edits are diffed against these when exporting)
    materials_imported: Vec<Material>,
    /// Per material: its USD material / surface shader (for exporting edits)
    material_sources: Vec<Option<usd::MaterialSource>>,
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
    /// Light linking of the stage: its groups, and each USD object's group
    usd_links: rray_usd::links::Links,
    link_by_object: std::collections::HashMap<u32, u16>,
    usd_object_ids: HashSet<u32>,
    usd_frame: f64,
    usd_apply_dome: bool,
    /// Import memory guard, in millions of triangles (0 = unlimited)
    usd_max_tris_m: u32,
    /// Catmull-Clark level for subdivision meshes (0 = cage)
    usd_subd_max: u32,
    /// DomeLight pole handling for USD imports
    usd_dome_pole: usd::DomePole,
    /// Import BasisCurves
    usd_import_curves: bool,
    /// Time-to-first-pixel profile of the current USD load
    load_timer: Option<LoadTimer>,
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
    /// Display views available (built-ins plus the baked ACES LUTs in `color/`)
    views: rray_render::film::display::Views,
    /// Working colour space: colour inputs are converted into it at load (changing
    /// it re-imports the stage and reloads the environment)
    working_space: rray_color::ColorSpace,
    /// The manually loaded HDRI (re-loaded, converted, when the working space changes)
    env_path: Option<PathBuf>,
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
