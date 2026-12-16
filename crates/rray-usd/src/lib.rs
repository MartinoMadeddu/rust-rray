//! `rray-usd`: OpenUSD → renderer translation (the only crate that depends on
//! `openusd`), plus the headless [`session`] used by the `rray` CLI.
//!
//! The composed stage (sublayers, references, payloads, variants, inherits…) is
//! resolved by `openusd`; this crate walks it and produces renderer data:
//!
//! | module | role |
//! |---|---|
//! | `stage` | entry point (`load`), translate → walk → assemble the import result |
//! | `to_scene` | USD stage → scene layer (`rray-scene`): the only code reading the stage |
//! | `from_scene` | scene-layer walk: transforms, visibility, bindings, hierarchy tree |
//! | `mesh` / `curves` / `gprims` | geometry builders (`emit_*`): triangulation, subdivision, parts |
//! | `instancing` | native instances, PointInstancer, prototypes |
//! | `scene_materials` | materials: networks → OpenPBR parameters and shading networks |
//! | `scene_lights` | UsdLux lights and the DomeLight |
//! | `camera` | cameras, RenderSettings, USD camera → renderer view |
//! | `materials` / `materialx` | material keys and sources, MaterialX documents and compilation |
//! | `xform` | xformOps, placement, quaternions |
//! | `export` | override-layer (`.usda`) export |
//! | `session` | headless sessions (`rray`): load, textures, scene build |
//! | `values` | `sdf::Value` conversions |
//!
//! `Stage` is `!Send`, so a load runs on one thread and only the translated
//! result crosses threads.

// Fast non-cryptographic hashing for internal maps (paths, keys, indices): the
// default SipHash guards against adversarial input, which a renderer doesn't need
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use nalgebra::{Matrix3, Matrix4, Rotation3, Vector3, Vector4};
use openusd::gf;
use openusd::vt::{Value, ValueKind};
use openusd::usd::{Prim, Stage, TimeCode};
use rayon::prelude::*;
use rray_render::geom::curves::{Basis, CurveSt, Wrap};
use rray_render::geom::{Blas, Geom, InstanceDesc, MotionKeys, Part, PartBuilder, P3, V3};
use rray_render::lights::{self, LightDesc, LightKind, Shape, Shaping};
use rray_mtlx as mtlx;
use rray_render::shading::network::{Param, ShadingNetwork, NORMAL_OUTPUT};
use rray_render::shading::Material;
use rray_render::texturing::{self, Texture, TextureKey};

pub mod links;
pub mod live;
mod camera;
mod curves;
mod displace;
mod from_scene;
mod gprims;
mod instancing;
mod materials;
mod materialx;
mod scene_lights;
mod scene_materials;
mod mesh;
pub mod session;
mod stage;
mod types;
mod values;
mod volumes;
pub mod to_scene;
pub mod export;
mod xform;

pub use camera::{apply_render_settings, filter_token, sampler_token, view_from_usd, RRAY_SETTINGS};
pub use live::{LiveEdit, LiveInterp, LivePrimvar, LiveValue, LiveValues};
pub use stage::load;
pub use to_scene::{translate as translate_to_scene, SceneOptions, Translated, CURVE_PRIMVAR_PREFIX};
pub use types::*;

// Crate-internal helpers, visible to every module through `use crate::*`
use materials::*;
use materialx::*;
use values::*;
use xform::*;

type M4 = Matrix4<f64>;

// ---------------------------------------------------------------------------
// Traversal context
// ---------------------------------------------------------------------------

const DEFAULT_KEY: &str = "default";

/// Upper bound on hierarchy nodes (instance proxies can multiply quickly)
const MAX_NODES: usize = 1_000_000;

#[derive(Clone, Default)]
struct Inherit {
    /// Bound material prim path, inherited down the hierarchy
    material: Option<String>,
    /// Shadow opacity override (`primvars:rray:opaque`), inherited like a primvar
    opaque: Option<bool>,
    /// Subdivision level and raster-space face size (pixels), inherited like
    /// primvars
    subdiv_level: Option<u32>,
    subdiv_pixels: Option<f32>,
    /// Hair noise settings (soft, far field), inherited like primvars
    hair: rray_render::geom::HairPrim,
}

/// Geometry tagged with a material key. `key == None` inside a prototype means
/// "inherit the binding of whatever instances me".
#[derive(Clone)]
struct Batch {
    key: Option<String>,
    /// Geometry in the prim's local space (flat prims) or prototype space (inside prototypes)
    part: PartSrc,
    /// Hierarchy node that owns this geometry (index into the tree being built)
    node: usize,
    /// Object→world placement for flat prims (row-major 3×4); None = already in place
    xform: Option<[f32; 12]>,
    /// World transforms across the shutter when the prim moves (motion blur)
    motion: Option<Arc<MotionKeys>>,
}

/// A batch's geometry: built, or a mesh still being built in parallel (resolved
/// after the walk, in order, so results don't depend on scheduling).
#[derive(Clone)]
enum PartSrc {
    Ready(Part),
    Pending { job: u32, bucket: u32 },
}

/// Material keys (None = inherit from whatever instances it) and hierarchy nodes
/// of a prototype's parts, in some context.
#[derive(Clone)]
struct Binding {
    /// Shared between instances: instances that resolve to the same keys (the
    /// prototype's own, or the same inherited material) share one list
    keys: Arc<[Option<String>]>,
    nodes: Vec<usize>,
}

/// A placed prototype: which BLAS, which binding, object→world (row-major 3×4).
#[derive(Clone, Copy)]
struct InstRef {
    proto: u32,
    binding: u32,
    xf: [f32; 12],
}

/// What a traversal produces: flat (world-space) geometry and instance references.
#[derive(Default)]
struct Emit {
    batches: Vec<Batch>,
    instances: Vec<InstRef>,
    /// Moving instances: (index in `instances`, world transforms across the shutter)
    inst_motion: Vec<(usize, Arc<MotionKeys>)>,
}

/// A prototype extracted once in its own local space, with its own mini hierarchy.
struct ProtoData {
    /// Index of its geometry in `Ctx::proto_geoms` (→ BLAS)
    id: u32,
    /// Local node arena; node 0 is a synthetic root standing for the instancing prim
    nodes: Vec<UsdNode>,
    /// Binding of its own parts (local nodes; keys None = inherit)
    own: Binding,
    /// Instances nested inside it, in its local space
    nested: Vec<InstRef>,
}

struct Ctx<'s> {
    stage: &'s Stage,
    /// The scene layer everything is built from (`None` only while it's created)
    scene: Option<&'s rray_scene::Scene>,
    /// Load profiling: time in attribute reads (openusd value decoding), and in
    /// mesh / curve translation
    t_attr: std::cell::Cell<std::time::Duration>,
    t_mesh: std::time::Duration,
    /// Parallel mesh building: total, and the part of it inside the walk
    t_mesh_build: std::time::Duration,
    t_mesh_build_in_walk: std::time::Duration,
    t_curve_read: std::time::Duration,
    t_curve_fill: std::time::Duration,
    time: Option<f64>,
    root: M4,
    base_dir: PathBuf,
    /// material key -> (display name, material)
    materials: HashMap<String, (String, Material)>,
    /// Material key → its USD source (for override-layer export)
    material_sources: HashMap<String, MaterialSource>,
    /// (prototype path, include root xform) -> local-space batches
    proto_cache: HashMap<(String, bool), Arc<ProtoData>>,
    /// Prototype geometry: per prototype, per part (local space)
    proto_geoms: Vec<Vec<PartSrc>>,
    /// Meshes waiting to be built in parallel, their queued raw bytes, the next
    /// job id, and finished parts by job id (one per material bucket)
    mesh_queue: Vec<(u32, mesh::MeshJob)>,
    mesh_queue_bytes: usize,
    next_mesh_job: u32,
    mesh_parts: Vec<Option<Vec<Part>>>,
    proto_names: Vec<String>,
    /// All bindings created while instancing (InstRef::binding indexes this)
    bindings: Vec<Binding>,
    /// remap_binding cache: source key list (by address) → (inherited material
    /// path, resolved key list). Key lists live as long as the import, so their
    /// addresses are stable identities
    remap_cache: HashMap<usize, Vec<(Option<String>, Arc<[Option<String>]>)>>,
    /// Hierarchy under construction (swapped out while extracting prototypes)
    tree: Vec<UsdNode>,
    cur_node: usize,
    /// The current prim's world transforms across the shutter, when it moves (set by
    /// the walk at the top level; `None` inside prototypes)
    cur_motion: Option<Arc<MotionKeys>>,
    nodes_capped: bool,
    proto_depth: usize,
    /// Shutter offsets from the frame time (motion blur)
    shutter: (f64, f64),
    /// Working colour space (colour inputs are converted into it)
    working: rray_color::ColorSpace,
    /// linear Rec.709 → working space (identity for linear Rec.709)
    to_working: [[f32; 3]; 3],
    /// Curve data moved out of the scene layer before the walk (prims drawn once)
    curve_payloads: HashMap<rray_scene::Path, rray_scene::Curves>,
    /// Scene-layer import: prototypes asked for that the scene layer doesn't hold
    missing_protos: usize,
    lights: Vec<LightDesc>,
    volumes: Vec<VolumeDesc>,
    /// VDB files' grids, read once per file: (headers, or why not)
    vdb_headers: HashMap<String, Result<Vec<VolumeGrid>, String>>,
    /// Live edits: keep what rebuilding a mesh needs
    keep_live: bool,
    /// Per plain mesh built: (its job, its node, subdivision level, shadow opacity)
    live_meshes: Vec<(u32, usize, u32, Option<bool>, Option<Arc<displace::Displace>>)>,
    /// Per light (as `lights`), then the dome's: its light and shadow links
    light_links: Vec<(Option<rray_scene::Collection>, Option<rray_scene::Collection>)>,
    dome_links: (Option<rray_scene::Collection>, Option<rray_scene::Collection>),
    /// The dome's light group (light path expressions)
    dome_group: String,
    cameras: Vec<UsdCamera>,
    dome: Option<DomeInfo>,
    render_settings: Option<UsdRenderSettings>,
    /// Stage metadata `renderSettingsPrimPath`
    render_settings_path: Option<String>,
    /// Displacements by material path, compiled once (`displace`)
    displacements: HashMap<String, Option<Arc<displace::Displace>>>,
    /// Textures displacements read, loaded once
    displacement_textures: std::collections::HashMap<TextureKey, Arc<Texture>>,
    /// The view meshes are diced for, once found (`None` inside: raster-space
    /// dicing off)
    dicing: Option<Option<displace::Dicing>>,
    /// The view to dice from when no Dicing Camera is named
    dicing_view: Option<DicingView>,
    stats: UsdStats,
    skipped: HashMap<String, usize>,
    /// Connections from a surface input that couldn't be translated to nodes
    textured_inputs: usize,
    /// material key -> network built from its shader graph
    networks: HashMap<String, ShadingNetwork>,
    /// shader ids we don't have a node for
    unsupported_nodes: HashMap<String, usize>,
    /// `.mtlx` references authored in the root `.usda` layer:
    /// prim path → (MaterialX file, referenced prim path)
    mtlx_refs: HashMap<String, (String, String)>,
    /// MaterialX documents read so far (file → document, `None` if unreadable)
    mtlx_docs: HashMap<String, Option<Arc<mtlx::Document>>>,
    skel_warned: bool,
    emitted: usize,
    max_triangles: usize,
    /// Cap on per-mesh subdivision levels (0 = never subdivide)
    subdiv_max: u32,
    dome_pole: DomePole,
    import_curves: bool,
    aborted: bool,
    warnings: Vec<String>,
}
