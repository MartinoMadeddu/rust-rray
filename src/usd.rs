//! OpenUSD import via the pure-Rust `openusd` crate.
//!
//! The composed stage (sublayers, references, payloads, variants, inherits…) is
//! resolved by `openusd`; this module walks the composed prims and flattens
//! everything the raytracer can draw into plain, `Send`-able data:
//!
//! * Geometry: `Mesh` (n-gons, holes, normals of any interpolation, GeomSubsets),
//!   `Sphere` (kept analytic), `Cube`, `Cylinder`, `Cone`, `Capsule`, `Plane`, `Points`
//! * Transforms: full `xformOpOrder` (translate/scale/rotate*/orient/transform,
//!   `!invert!`, `!resetXformStack!`), stage `upAxis`
//! * Instancing: native instanceable prototypes and `PointInstancer`
//! * Visibility / purpose (guide & proxy skipped) / active
//! * Materials: `material:binding` (inherited + GeomSubset), UsdPreviewSurface and
//!   OmniPBR-style inputs, interface connections, texture fallbacks, `displayColor`
//! * Lights: Distant, Sphere, Rect, Disk, Cylinder; DomeLight → environment
//! * Cameras
//! * Time samples: evaluated at a chosen frame
//!
//! `Stage` is `!Send`, so this whole function runs on one worker thread and
//! only the flattened result crosses back to the UI.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use nalgebra::{Matrix3, Matrix4, Rotation3, Vector3, Vector4};
use openusd::gf;
use openusd::sdf::{Value, ValueKind};
use openusd::usd::{Prim, Stage, TimeCode};

use crate::lights::{self, LightDesc, LightKind, Shape, Shaping};
use rayon::prelude::*;

use crate::curves::{self as crv, Basis, CurveSeg, Wrap};
use crate::scene::{Blas, Geom, InstanceDesc, Part, PartBuilder, P3, V3};
use crate::shading::network::{Channel, Input, Node, Nv, Param, ShadingNetwork};
use crate::shading::Material;
use crate::texturing::{self, AddressMode, Texture, TextureKey};

type M4 = Matrix4<f64>;


pub fn is_usd_file(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref(),
        Some("usd" | "usda" | "usdc" | "usdz")
    )
}

// ---------------------------------------------------------------------------
// Public result types
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct UsdCamera {
    pub name: String,
    pub eye: P3,
    /// Camera basis in world space (−Z view direction, +Y up, +X right; roll preserved)
    pub forward: V3,
    pub right: V3,
    pub up: V3,
    pub vfov_deg: f32,
    pub focus_distance: Option<f32>,
    /// Lens / film back (same units; only ratios matter for a pinhole)
    pub focal_length: f32,
    pub h_aperture: f32,
    pub v_aperture: f32,
    pub h_offset: f32,
    pub v_offset: f32,
    /// Clipping range (near, far)
    pub clipping: [f32; 2],
}

/// The stage's render settings prim (UsdRender), if any.
#[derive(Clone, Debug, Default)]
pub struct UsdRenderSettings {
    pub path: String,
    pub resolution: Option<[u32; 2]>,
    /// Camera prim path from the `camera` relationship
    pub camera: Option<String>,
}

#[derive(Clone, Debug)]
pub struct DomeInfo {
    /// Resolved texture path on disk, if any
    pub texture: Option<PathBuf>,
    /// Authored asset path (for diagnostics)
    pub texture_authored: Option<String>,
    pub color: [f32; 3],
    /// intensity * 2^exposure
    pub intensity: f32,
    pub yaw_deg: f32,
}

/// One prim in the composed stage hierarchy (arena node; parents always precede children).
#[derive(Clone, Debug)]
pub struct UsdNode {
    pub name: String,
    pub path: String,
    pub type_name: String,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub flags: NodeFlags,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NodeFlags {
    /// Instanceable prim whose contents come from a shared prototype
    pub instance: bool,
    /// Lives under an instance (read from the prototype)
    pub instance_proxy: bool,
    /// Prototype of a PointInstancer (not drawn directly)
    pub prototype: bool,
    pub inactive: bool,
    pub invisible: bool,
    /// guide / proxy purpose (skipped by the renderer)
    pub non_render_purpose: bool,
    /// Shading network / other non-renderable prim shown for completeness
    pub display_only: bool,
}

/// Material and hierarchy node of each part of a prototype, as used by a set of
/// instances (instances with the same inherited binding share one of these).
#[derive(Clone, Debug)]
pub struct UsdBinding {
    /// Part index → material index (into `UsdImport::materials`)
    pub materials: Vec<u32>,
    /// Part index → hierarchy node (for visibility and per-prim stats)
    pub nodes: Vec<usize>,
}

/// Geometry of one (non-instanced) prim with one material, built as its own BLAS
/// in the prim's local space and placed by `xform`.
pub struct UsdChunk {
    pub node: usize,
    pub material: usize,
    pub blas: Arc<Blas>,
    /// Object→world (row-major 3×4); None = identity
    pub xform: Option<[f32; 12]>,
}

#[derive(Default, Clone, Debug)]
pub struct UsdStats {
    pub prims: usize,
    pub meshes: usize,
    pub gprims: usize,
    pub instances: usize,
    pub point_instancers: usize,
    /// Render geometry produced (triangles + analytic spheres), after instancing expansion.
    /// Not to be confused with USD *prims* (scene-graph nodes), counted in `prims`.
    pub triangles: usize,
    pub materials: usize,
    pub textures: usize,
    pub texture_bytes: usize,
    /// Triangles actually stored (flat + each prototype once)
    pub unique_triangles: usize,
    /// Renderer instances (native instances + points + nested, flattened)
    pub render_instances: usize,
    pub load_ms: f64,
}

pub struct UsdImport {
    pub name: String,
    pub path: PathBuf,
    /// Stage hierarchy; index 0 is the pseudo-root "/"
    pub nodes: Vec<UsdNode>,
    pub chunks: Vec<UsdChunk>,
    /// (display name, material); indexed by `UsdChunk::material`
    pub materials: Vec<(String, Material)>,
    /// Texture/node network per material (same indexing as `materials`)
    pub networks: Vec<Option<Arc<ShadingNetwork>>>,
    /// Unique prototypes, each built once as a BLAS in its local space
    pub prototypes: Vec<Arc<Blas>>,
    pub prototype_names: Vec<String>,
    /// Placed prototypes (native instances, PointInstancer points, nested instances flattened)
    pub instances: Vec<InstanceDesc>,
    /// `InstanceDesc::map` indexes this
    pub bindings: Vec<UsdBinding>,
    pub lights: Vec<LightDesc>,
    pub cameras: Vec<UsdCamera>,
    pub dome: Option<DomeInfo>,
    pub render_settings: Option<UsdRenderSettings>,
    pub stats: UsdStats,
    pub warnings: Vec<String>,
    pub up_axis: String,
    pub meters_per_unit: Option<f64>,
    pub time_range: Option<(f64, f64)>,
    pub time: Option<f64>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct UsdOptions {
    /// Time code to evaluate at. `None` = stage start time (or default values).
    pub time: Option<f64>,
    /// Load texture pixels during import. When false (the fast default), image
    /// nodes only record which file they need; the app loads them on demand.
    pub load_textures: bool,
    /// Stop importing geometry after this many triangles (memory guard). 0 = unlimited.
    pub max_triangles: usize,
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

pub fn load(path: &Path, opts: UsdOptions) -> Result<UsdImport, String> {
    let t0 = Instant::now();
    let path_str = path.to_str().ok_or("USD path is not valid UTF-8")?;
    let stage = Stage::open(path_str).map_err(|e| format!("Failed to open stage: {e}"))?;

    let mut warnings: Vec<String> = stage
        .composition_errors()
        .iter()
        .take(20)
        .map(|e| format!("Composition: {e:?}"))
        .collect();

    let up_axis = stage
        .stage_metadata("upAxis")
        .ok()
        .flatten()
        .and_then(|v| tok(&v))
        .unwrap_or_else(|| "Y".to_string());
    let meters_per_unit = stage.stage_metadata("metersPerUnit").ok().flatten().and_then(scalar);
    let time_range = stage
        .has_authored_time_code_range()
        .then(|| (stage.start_time_code(), stage.end_time_code()));
    let time = opts.time.or(time_range.map(|r| r.0));

    // Bring Z-up stages into the renderer's Y-up world
    let root = if up_axis.eq_ignore_ascii_case("Z") { rot_axis('X', -90.0) } else { M4::identity() };

    let mut ctx = Ctx {
        stage: &stage,
        time,
        root,
        base_dir: path.parent().map(Path::to_path_buf).unwrap_or_default(),
        materials: HashMap::new(),
        proto_cache: HashMap::new(),
        proto_geoms: Vec::new(),
        proto_names: Vec::new(),
        bindings: Vec::new(),
        tree: vec![UsdNode {
            name: "/".into(),
            path: "/".into(),
            type_name: String::new(),
            parent: None,
            children: Vec::new(),
            flags: NodeFlags::default(),
        }],
        cur_node: 0,
        nodes_capped: false,
        proto_depth: 0,
        lights: Vec::new(),
        cameras: Vec::new(),
        dome: None,
        render_settings: None,
        render_settings_path: stage.stage_metadata("renderSettingsPrimPath").ok().flatten().and_then(|v| tok(&v)),
        stats: UsdStats::default(),
        skipped: HashMap::new(),
        textured_inputs: 0,
        networks: HashMap::new(),
        unsupported_nodes: HashMap::new(),
        skel_warned: false,
        emitted: 0,
        max_triangles: opts.max_triangles,
        aborted: false,
        warnings: Vec::new(),
    };

    let mut emit = Emit::default();
    let roots = stage.root_prims().map_err(|e| format!("Can't list root prims: {e}"))?;
    for name in roots {
        let p = format!("/{}", name.as_str());
        if let Ok(prim) = stage.prim(p.as_str()) {
            ctx.walk(&prim, &root, &Inherit::default(), 0, &mut emit);
        }
    }

    // Load every texture the networks reference, once each, in parallel
    let mut keys: Vec<TextureKey> = Vec::new();
    let mut seen: HashSet<TextureKey> = HashSet::new();
    for net in ctx.networks.values() {
        for k in net.texture_keys() {
            if seen.insert(k.clone()) {
                keys.push(k);
            }
        }
    }
    let results = if opts.load_textures { texturing::load_all(&keys) } else { Vec::new() };
    let mut loaded: HashMap<TextureKey, Arc<Texture>> = HashMap::new();
    let mut texture_errors = Vec::new();
    for (k, r) in keys.into_iter().zip(results) {
        match r {
            Ok(t) => {
                loaded.insert(k, t);
            }
            Err(e) => texture_errors.push(e),
        }
    }
    for net in ctx.networks.values_mut() {
        net.resolve_textures(|k| loaded.get(k).cloned());
    }
    let texture_bytes: usize = loaded.values().map(|t| t.bytes()).sum();

    // One chunk per (prim, material); materials deduplicated into a table
    let mut stats = ctx.stats.clone();
    stats.textures = seen.len(); // referenced files (loaded or not)
    stats.texture_bytes = texture_bytes;
    let mut networks: Vec<Option<Arc<ShadingNetwork>>> = Vec::new();
    let mut mat_index: HashMap<String, usize> = HashMap::new();
    let mut materials: Vec<(String, Material)> = Vec::new();
    let mut chunk_index: HashMap<(usize, usize), usize> = HashMap::new();
    let Emit { batches, instances: inst_refs } = emit;
    // Material key → index in the output table (registers new materials on first use)
    let ctx_materials = &ctx.materials;
    let ctx_networks = &ctx.networks;
    let mut material_of = |key: &str| -> usize {
        if let Some(&i) = mat_index.get(key) {
            return i;
        }
        networks.push(ctx_networks.get(key).filter(|n| !n.is_empty()).cloned().map(Arc::new));
        materials.push(
            ctx_materials.get(key).cloned().unwrap_or_else(|| ("Unbound (default)".to_string(), Material::default())),
        );
        mat_index.insert(key.to_string(), materials.len() - 1);
        materials.len() - 1
    };
    let mut chunk_parts: Vec<(usize, usize, Part, Option<[f32; 12]>)> = Vec::new();
    for b in batches {
        if b.part.is_empty() {
            continue;
        }
        let key = b.key.unwrap_or_else(|| DEFAULT_KEY.to_string());
        let mi = material_of(&key);
        let ci = *chunk_index.entry((b.node, mi)).or_insert_with(|| {
            // All batches of one prim share its placement
            chunk_parts.push((b.node, mi, Part::default(), b.xform));
            chunk_parts.len() - 1
        });
        chunk_parts[ci].2.append(b.part);
    }
    let flat_triangles: usize = chunk_parts.iter().map(|c| c.2.tris.len()).sum();

    // Instances: keep references to non-empty prototypes, compact the bindings they use
    let proto_parts: Vec<usize> = ctx.proto_geoms.iter().map(|p| p.iter().map(Part::primitive_count).sum()).collect();
    let mut binding_index: HashMap<u32, u32> = HashMap::new();
    let mut bindings: Vec<UsdBinding> = Vec::new();
    let mut instances: Vec<InstanceDesc> = Vec::with_capacity(inst_refs.len());
    for r in &inst_refs {
        if proto_parts.get(r.proto as usize).copied().unwrap_or(0) == 0 {
            continue;
        }
        let map = *binding_index.entry(r.binding).or_insert_with(|| {
            let b = &ctx.bindings[r.binding as usize];
            bindings.push(UsdBinding {
                materials: b.keys.iter().map(|k| material_of(k.as_deref().unwrap_or(DEFAULT_KEY)) as u32).collect(),
                nodes: b.nodes.clone(),
            });
            (bindings.len() - 1) as u32
        });
        instances.push(InstanceDesc { blas: r.proto, map, xform: r.xf });
    }
    drop(inst_refs);

    // Every non-instanced prim/material chunk becomes its own BLAS (placed as an identity instance)
    let chunks: Vec<UsdChunk> = chunk_parts
        .into_par_iter()
        .map(|(node, material, part, xform)| UsdChunk { node, material, blas: Arc::new(Blas::build(vec![part])), xform })
        .collect();

    // Build every prototype's BLAS once, in parallel
    let prototype_names = std::mem::take(&mut ctx.proto_names);
    let prototypes: Vec<Arc<Blas>> =
        std::mem::take(&mut ctx.proto_geoms).into_par_iter().map(|parts| Arc::new(Blas::build(parts))).collect();

    let instanced: usize = instances.iter().map(|i| prototypes[i.blas as usize].triangles).sum();
    stats.triangles = flat_triangles + instanced;
    stats.unique_triangles = flat_triangles + prototypes.iter().map(|b| b.triangles).sum::<usize>();
    stats.render_instances = instances.len();
    stats.materials = materials.len();
    stats.load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if ctx.nodes_capped {
        warnings.push(format!("Hierarchy display capped at {MAX_NODES} prims; deeper instance proxies aren't listed"));
    }

    let mut skipped: Vec<_> = ctx.skipped.iter().collect();
    skipped.sort();
    for (ty, n) in skipped {
        warnings.push(format!("Skipped {n} `{ty}` prim(s) (not supported by the renderer)"));
    }
    if ctx.textured_inputs > 0 {
        warnings.push(format!(
            "{} shader input connection(s) couldn't be translated to nodes; their constant values are used",
            ctx.textured_inputs
        ));
    }
    let mut unsupported: Vec<_> = ctx.unsupported_nodes.iter().collect();
    unsupported.sort();
    for (id, n) in unsupported {
        warnings.push(format!("Unsupported shader node `{id}` ({n}×)"));
    }
    let n_err = texture_errors.len();
    for e in texture_errors.into_iter().take(10) {
        warnings.push(format!("Texture: {e}"));
    }
    if n_err > 10 {
        warnings.push(format!("… and {} more texture errors", n_err - 10));
    }
    warnings.extend(ctx.warnings.drain(..));
    if stats.triangles == 0 {
        warnings.push("No renderable geometry found".into());
    }

    Ok(UsdImport {
        name: path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
        path: path.to_path_buf(),
        nodes: std::mem::take(&mut ctx.tree),
        chunks,
        materials,
        networks,
        prototypes,
        prototype_names,
        instances,
        bindings,
        lights: std::mem::take(&mut ctx.lights),
        cameras: std::mem::take(&mut ctx.cameras),
        dome: ctx.dome.take(),
        render_settings: ctx.render_settings.take(),
        stats,
        warnings,
        up_axis,
        meters_per_unit,
        time_range,
        time,
    })
}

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
}

/// Geometry tagged with a material key. `key == None` inside a prototype means
/// "inherit the binding of whatever instances me".
#[derive(Clone)]
struct Batch {
    key: Option<String>,
    /// Geometry in the prim's local space (flat prims) or prototype space (inside prototypes)
    part: Part,
    /// Hierarchy node that owns this geometry (index into the tree being built)
    node: usize,
    /// Object→world placement for flat prims (row-major 3×4); None = already in place
    xform: Option<[f32; 12]>,
}

/// Material keys (None = inherit from whatever instances it) and hierarchy nodes
/// of a prototype's parts, in some context.
#[derive(Clone)]
struct Binding {
    keys: Vec<Option<String>>,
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
    time: Option<f64>,
    root: M4,
    base_dir: PathBuf,
    /// material key -> (display name, material)
    materials: HashMap<String, (String, Material)>,
    /// (prototype path, include root xform) -> local-space batches
    proto_cache: HashMap<(String, bool), Arc<ProtoData>>,
    /// Prototype geometry: per prototype, per part (local space)
    proto_geoms: Vec<Vec<Part>>,
    proto_names: Vec<String>,
    /// All bindings created while instancing (InstRef::binding indexes this)
    bindings: Vec<Binding>,
    /// Hierarchy under construction (swapped out while extracting prototypes)
    tree: Vec<UsdNode>,
    cur_node: usize,
    nodes_capped: bool,
    proto_depth: usize,
    lights: Vec<LightDesc>,
    cameras: Vec<UsdCamera>,
    dome: Option<DomeInfo>,
    render_settings: Option<UsdRenderSettings>,
    /// Stage metadata `renderSettingsPrimPath`
    render_settings_path: Option<String>,
    stats: UsdStats,
    skipped: HashMap<String, usize>,
    /// Connections from a surface input that couldn't be translated to nodes
    textured_inputs: usize,
    /// material key -> network built from its shader graph
    networks: HashMap<String, ShadingNetwork>,
    /// shader ids we don't have a node for
    unsupported_nodes: HashMap<String, usize>,
    skel_warned: bool,
    emitted: usize,
    max_triangles: usize,
    aborted: bool,
    warnings: Vec<String>,
}

impl<'s> Ctx<'s> {
    // ----- attribute access ------------------------------------------------

    /// Resolve an attribute at the import time code (falls back to the default
    /// value, then to the earliest sample).
    fn attr(&self, prim: &Prim, name: &str) -> Option<Value> {
        let a = prim.attribute(name);
        let v = match self.time {
            Some(t) => a
                .get_at::<Value>(TimeCode::new(t))
                .ok()
                .flatten()
                .or_else(|| a.get::<Value>().ok().flatten()),
            None => a
                .get::<Value>()
                .ok()
                .flatten()
                .or_else(|| a.get_at::<Value>(TimeCode::EARLIEST).ok().flatten()),
        };
        match v {
            Some(Value::ValueBlock) | Some(Value::None) => None,
            other => other,
        }
    }

    fn attr_f(&self, prim: &Prim, names: &[&str], default: f64) -> f64 {
        names.iter().find_map(|n| self.attr(prim, n).and_then(scalar)).unwrap_or(default)
    }

    fn attr_tok(&self, prim: &Prim, name: &str) -> Option<String> {
        self.attr(prim, name).and_then(|v| tok(&v))
    }

    /// How geometry of a prim with transform `world` is stored:
    /// (matrix applied to the geometry, placement transform of the resulting object).
    /// Flat prims keep local-space geometry and are placed by their world transform;
    /// inside prototypes, geometry is combined into the prototype's space (one BLAS).
    fn placement(&self, world: &M4) -> (M4, Option<[f32; 12]>) {
        if self.proto_depth > 0 {
            (*world, None)
        } else if *world == M4::identity() {
            (M4::identity(), None)
        } else {
            (M4::identity(), Some(to_rows(world)))
        }
    }

    /// Track emitted render geometry against the user's triangle limit.
    fn count(&mut self, n: usize) {
        self.emitted += n;
        if self.max_triangles > 0 && self.emitted > self.max_triangles && !self.aborted {
            self.aborted = true;
            self.warnings.push(format!(
                "Triangle limit reached ({} M, set under Scene → Max triangles); the rest of the stage's geometry \
                 was not imported. Instanced geometry is currently expanded per instance, which multiplies triangle counts.",
                self.max_triangles / 1_000_000
            ));
        }
    }

    // ----- hierarchy -------------------------------------------------------

    fn add_node(&mut self, parent: usize, prim: &Prim, type_name: &str) -> usize {
        let path = prim.path().to_string();
        let name = path.rsplit('/').next().unwrap_or(&path).to_string();
        self.push_node(parent, name, path, type_name.to_string(), NodeFlags::default())
    }

    fn push_node(&mut self, parent: usize, name: String, path: String, type_name: String, flags: NodeFlags) -> usize {
        let i = self.tree.len();
        self.tree.push(UsdNode { name, path, type_name, parent: Some(parent), children: Vec::new(), flags });
        self.tree[parent].children.push(i);
        i
    }

    /// List a subtree in the hierarchy without importing anything from it.
    fn display_subtree(&mut self, prim: &Prim, node: usize) {
        for c in prim.children().unwrap_or_default() {
            if self.tree.len() >= MAX_NODES {
                self.nodes_capped = true;
                return;
            }
            let ty = type_of(&c);
            let n = self.add_node(node, &c, &ty);
            self.tree[n].flags = self.tree[node].flags;
            self.tree[n].flags.display_only = true;
            self.display_subtree(&c, n);
        }
    }

    fn walk(&mut self, prim: &Prim, parent: &M4, inh: &Inherit, parent_node: usize, out: &mut Emit) {
        if self.aborted {
            return;
        }
        self.stats.prims += 1;
        let ty = type_of(prim);
        let node = self.add_node(parent_node, prim, &ty);

        if !prim.is_active().unwrap_or(true) {
            self.tree[node].flags.inactive = true;
            return;
        }
        if prim.is_abstract().unwrap_or(false) {
            self.tree[node].flags.display_only = true;
            return;
        }
        if matches!(ty.as_str(), "Material" | "Shader" | "NodeGraph" | "GeomSubset") {
            self.tree[node].flags.display_only = true;
            self.display_subtree(prim, node);
            return;
        }
        if self.attr_tok(prim, "visibility").as_deref() == Some("invisible") {
            self.tree[node].flags.invisible = true;
            self.display_subtree(prim, node);
            return;
        }
        if matches!(self.attr_tok(prim, "purpose").as_deref(), Some("guide" | "proxy")) {
            self.tree[node].flags.non_render_purpose = true;
            self.display_subtree(prim, node);
            return;
        }

        let (local, reset) = self.local_xform(prim);
        let world = if reset { self.root * local } else { parent * local };

        let mut inh = inh.clone();
        if let Some(m) = binding(prim) {
            inh.material = Some(m);
        }

        // Native instancing: geometry lives under a shared /__Prototype_N
        if prim.is_instance().unwrap_or(false) {
            if let Ok(Some(proto)) = prim.prototype() {
                self.stats.instances += 1;
                self.tree[node].flags.instance = true;
                let data = self.prototype_data(&proto.to_string(), false);
                let map = self.graft(&data, node, NodeFlags { instance_proxy: true, ..NodeFlags::default() });
                self.emit_instance(&data, &world, &inh, Some(map.as_slice()), node, out);
                return;
            }
        }

        self.cur_node = node;
        match ty.as_str() {
            "Mesh" => self.mesh(prim, &world, &inh, out),
            "Sphere" | "Cube" | "Cylinder" | "Cylinder_1" | "Cone" | "Capsule" | "Capsule_1" | "Plane" => {
                self.gprim(prim, &ty, &world, &inh, out)
            }
            "Points" => self.points(prim, &world, &inh, out),
            "PointInstancer" => {
                self.point_instancer(prim, &world, &inh, node, out);
                return; // prototypes live below; never draw them directly
            }
            "DistantLight" | "SphereLight" | "RectLight" | "DiskLight" | "CylinderLight" => {
                if self.proto_depth == 0 {
                    self.light(prim, &ty, &world);
                }
            }
            "DomeLight" | "DomeLight_1" => {
                if self.proto_depth == 0 {
                    self.dome(prim, &world);
                }
            }
            "Camera" => {
                if self.proto_depth == 0 {
                    self.camera(prim, &world);
                }
            }
            "RenderSettings" => self.render_settings(prim),
            "Skeleton" | "SkelAnimation" => {
                if !self.skel_warned {
                    self.skel_warned = true;
                    self.warnings.push("UsdSkel skinning isn't applied; skinned meshes render in their authored pose".into());
                }
            }
            "BasisCurves" => self.basis_curves(prim, &world, &inh, out),
            "NurbsCurves" | "HermiteCurves" | "NurbsPatch" | "TetMesh" | "Volume" | "PortalLight"
            | "GeometryLight" => {
                *self.skipped.entry(ty.clone()).or_default() += 1;
            }
            _ => {}
        }

        for c in prim.children().unwrap_or_default() {
            self.walk(&c, &world, &inh, node, out);
        }
    }

    fn prototype_data(&mut self, path: &str, include_root: bool) -> Arc<ProtoData> {
        let key = (path.to_string(), include_root);
        if let Some(d) = self.proto_cache.get(&key) {
            return d.clone();
        }
        // Build the prototype in its own local space and its own node arena
        let saved_tree = std::mem::replace(
            &mut self.tree,
            vec![UsdNode {
                name: String::new(),
                path: String::new(),
                type_name: String::new(),
                parent: None,
                children: Vec::new(),
                flags: NodeFlags::default(),
            }],
        );
        let saved_cur = self.cur_node;
        let mut emit = Emit::default();
        if let Ok(p) = self.stage.prim(path) {
            self.proto_depth += 1;
            let id = M4::identity();
            if include_root {
                self.walk(&p, &id, &Inherit::default(), 0, &mut emit);
            } else {
                for c in p.children().unwrap_or_default() {
                    self.walk(&c, &id, &Inherit::default(), 0, &mut emit);
                }
            }
            self.proto_depth -= 1;
        }
        let nodes = std::mem::replace(&mut self.tree, saved_tree);
        self.cur_node = saved_cur;
        // Geometry is stored once per prototype; instances only reference it
        let id = self.proto_geoms.len() as u32;
        let own = Binding {
            keys: emit.batches.iter().map(|b| b.key.clone()).collect(),
            nodes: emit.batches.iter().map(|b| b.node).collect(),
        };
        self.proto_geoms.push(emit.batches.into_iter().map(|b| b.part).collect());
        self.proto_names.push(path.to_string());
        let data = Arc::new(ProtoData { id, nodes, own, nested: emit.instances });
        self.proto_cache.insert(key, data.clone());
        data
    }

    /// Copy a prototype's local hierarchy under `under`, rewriting paths into
    /// the instance's namespace. Returns local node index -> tree node index.
    fn graft(&mut self, data: &ProtoData, under: usize, extra: NodeFlags) -> Vec<usize> {
        let mut map = vec![under; data.nodes.len()];
        if self.tree.len() + data.nodes.len() > MAX_NODES {
            self.nodes_capped = true;
            return map;
        }
        for (i, n) in data.nodes.iter().enumerate().skip(1) {
            let parent = map[n.parent.unwrap_or(0)];
            let path = format!("{}/{}", self.tree[parent].path.trim_end_matches('/'), n.name);
            let mut flags = n.flags;
            flags.instance_proxy |= extra.instance_proxy;
            flags.prototype |= extra.prototype;
            map[i] = self.push_node(parent, n.name.clone(), path, n.type_name.clone(), flags);
        }
        map
    }

    /// Resolve a binding into a new context: inherited materials fill `None`
    /// keys, and local nodes map through `map` (or all to `node`).
    fn remap_binding(&mut self, src: &Binding, inh: &Inherit, map: Option<&[usize]>, node: usize) -> u32 {
        let inherited = inh.material.clone().map(|p| self.material_key(&p));
        let keys = src.keys.iter().map(|k| k.clone().or_else(|| inherited.clone())).collect();
        let nodes = src.nodes.iter().map(|&n| map.map_or(node, |mp| mp.get(n).copied().unwrap_or(node))).collect();
        self.bindings.push(Binding { keys, nodes });
        (self.bindings.len() - 1) as u32
    }

    /// Place a prototype with transform `m`: one instance reference for its own
    /// geometry, plus its nested instances with composed transforms (so the
    /// renderer's top level stays a single level). No geometry is copied.
    fn emit_instance(&mut self, data: &ProtoData, m: &M4, inh: &Inherit, map: Option<&[usize]>, node: usize, out: &mut Emit) {
        if !data.own.keys.is_empty() {
            let binding = self.remap_binding(&data.own, inh, map, node);
            out.instances.push(InstRef { proto: data.id, binding, xf: to_rows(m) });
        }
        for ni in &data.nested {
            let src = self.bindings[ni.binding as usize].clone();
            let binding = self.remap_binding(&src, inh, map, node);
            out.instances.push(InstRef { proto: ni.proto, binding, xf: to_rows(&(m * from_rows(&ni.xf))) });
        }
    }

    // ----- transforms ------------------------------------------------------

    fn local_xform(&self, prim: &Prim) -> (M4, bool) {
        let ops: Vec<String> = match self.attr(prim, "xformOpOrder") {
            Some(Value::TokenVec(v)) => v.iter().map(|t| t.as_str().to_string()).collect(),
            Some(Value::StringVec(v)) => v,
            _ => return (M4::identity(), false),
        };
        let mut m = M4::identity();
        let mut reset = false;
        for op in &ops {
            if op == "!resetXformStack!" {
                reset = true;
                m = M4::identity();
                continue;
            }
            let (inverse, name) = match op.strip_prefix("!invert!") {
                Some(n) => (true, n),
                None => (false, op.as_str()),
            };
            let Some(val) = self.attr(prim, name) else { continue };
            let kind = name.split(':').nth(1).unwrap_or("");
            let Some(mut om) = op_matrix(kind, val) else { continue };
            if inverse {
                om = om.try_inverse().unwrap_or(om);
            }
            // Column-vector convention: the first op in xformOpOrder is outermost
            m *= om;
        }
        (m, reset)
    }

    // ----- materials -------------------------------------------------------

    fn material_key(&mut self, mat_path: &str) -> String {
        let key = format!("mat:{mat_path}");
        if !self.materials.contains_key(&key) {
            let (mat, net) = self.resolve_material(mat_path);
            let name = mat_path.rsplit('/').next().unwrap_or(mat_path).to_string();
            self.materials.insert(key.clone(), (name, mat));
            if let Some(net) = net {
                self.networks.insert(key.clone(), net);
            }
        }
        key
    }

    fn color_key(&mut self, c: [f32; 3]) -> String {
        let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        let hex = format!("#{:02x}{:02x}{:02x}", q(c[0]), q(c[1]), q(c[2]));
        let key = format!("color:{hex}");
        self.materials
            .entry(key.clone())
            .or_insert_with(|| (format!("displayColor {hex}"), Material::dielectric(c, 0.5)));
        key
    }

    /// Material key for a gprim: its binding, else its displayColor, else none.
    fn surface_key(&mut self, prim: &Prim, inh: &Inherit) -> Option<String> {
        if let Some(m) = &inh.material {
            let m = m.clone();
            return Some(self.material_key(&m));
        }
        let dc = self.attr(prim, "primvars:displayColor").and_then(vec3_array)?;
        let c = dc.first().copied()?;
        Some(self.color_key(c))
    }

    fn resolve_material(&mut self, mat_path: &str) -> (Material, Option<ShadingNetwork>) {
        let Ok(mat) = self.stage.prim(mat_path) else { return (Material::default(), None) };

        // Find the surface shader: outputs:surface, else any render-context surface
        let mut conns = mat.attribute("outputs:surface").connections().unwrap_or_default();
        if conns.is_empty() {
            for n in mat.property_names().unwrap_or_default() {
                let n = n.as_str();
                if n.starts_with("outputs:") && n.ends_with(":surface") {
                    conns = mat.attribute(n).connections().unwrap_or_default();
                    if !conns.is_empty() {
                        break;
                    }
                }
            }
        }
        let Some(mut shader) = conns.first().and_then(|c| self.connected_prim(&c.to_string())) else {
            return (Material::default(), None);
        };
        // Follow NodeGraph outputs to the actual shader
        for _ in 0..4 {
            let ty = shader.type_name().ok().flatten().map(|t| t.as_str().to_string()).unwrap_or_default();
            if ty != "NodeGraph" {
                break;
            }
            let next = shader
                .attribute("outputs:surface")
                .connections()
                .unwrap_or_default()
                .first()
                .and_then(|c| self.connected_prim(&c.to_string()));
            match next {
                Some(n) => shader = n,
                None => break,
            }
        }

        // Map whatever surface shader we found onto OpenPBR
        let id = self.attr_tok(&shader, "info:id").unwrap_or_default();
        let color = |ctx: &mut Self, names: &[&str]| names.iter().find_map(|n| ctx.input(&shader, n, 0).and_then(vec3));
        let float = |ctx: &mut Self, names: &[&str]| names.iter().find_map(|n| ctx.input(&shader, n, 0).and_then(scalar));
        let boolean = |ctx: &mut Self, name: &str| match ctx.input(&shader, name, 0) {
            Some(Value::Bool(b)) => Some(b),
            Some(v) => scalar(v).map(|x| x != 0.0),
            None => None,
        };
        let mut m = Material::default();

        if id.contains("open_pbr_surface") {
            // MaterialX OpenPBR Surface: parameters map 1:1
            macro_rules! f {
                ($field:ident) => {
                    if let Some(v) = float(self, &[concat!("inputs:", stringify!($field))]) {
                        m.$field = v as f32;
                    }
                };
            }
            macro_rules! c {
                ($field:ident) => {
                    if let Some(v) = color(self, &[concat!("inputs:", stringify!($field))]) {
                        m.$field = v;
                    }
                };
            }
            f!(base_weight); c!(base_color); f!(base_metalness); f!(base_diffuse_roughness);
            f!(specular_weight); c!(specular_color); f!(specular_roughness); f!(specular_roughness_anisotropy); f!(specular_ior);
            f!(transmission_weight); c!(transmission_color); f!(transmission_depth); c!(transmission_scatter);
            f!(transmission_scatter_anisotropy); f!(transmission_dispersion_scale); f!(transmission_dispersion_abbe_number);
            f!(subsurface_weight); c!(subsurface_color); f!(subsurface_radius); c!(subsurface_radius_scale); f!(subsurface_scatter_anisotropy);
            f!(coat_weight); c!(coat_color); f!(coat_roughness); f!(coat_roughness_anisotropy); f!(coat_ior); f!(coat_darkening);
            f!(fuzz_weight); c!(fuzz_color); f!(fuzz_roughness);
            f!(thin_film_weight); f!(thin_film_thickness); f!(thin_film_ior);
            f!(emission_luminance); c!(emission_color);
            f!(geometry_opacity);
            if let Some(b) = boolean(self, "inputs:geometry_thin_walled") {
                m.geometry_thin_walled = b;
            }
        } else if id.contains("standard_surface") {
            // Autodesk Standard Surface (OpenPBR's predecessor) -> OpenPBR
            let g = |ctx: &mut Self, n: &str, d: f64| float(ctx, &[n]).unwrap_or(d) as f32;
            m.base_weight = g(self, "inputs:base", 0.8);
            m.base_color = color(self, &["inputs:base_color"]).unwrap_or([1.0; 3]);
            m.base_metalness = g(self, "inputs:metalness", 0.0);
            m.base_diffuse_roughness = g(self, "inputs:diffuse_roughness", 0.0);
            m.specular_weight = g(self, "inputs:specular", 1.0);
            m.specular_color = color(self, &["inputs:specular_color"]).unwrap_or([1.0; 3]);
            m.specular_roughness = g(self, "inputs:specular_roughness", 0.2);
            m.specular_roughness_anisotropy = g(self, "inputs:specular_anisotropy", 0.0);
            m.specular_ior = g(self, "inputs:specular_IOR", 1.5);
            m.transmission_weight = g(self, "inputs:transmission", 0.0);
            m.transmission_color = color(self, &["inputs:transmission_color"]).unwrap_or([1.0; 3]);
            m.transmission_depth = g(self, "inputs:transmission_depth", 0.0);
            m.transmission_dispersion_abbe_number = g(self, "inputs:transmission_dispersion", 0.0).max(0.0);
            m.transmission_dispersion_scale = if m.transmission_dispersion_abbe_number > 0.0 { 1.0 } else { 0.0 };
            m.subsurface_weight = g(self, "inputs:subsurface", 0.0);
            m.subsurface_color = color(self, &["inputs:subsurface_color"]).unwrap_or([1.0; 3]);
            m.coat_weight = g(self, "inputs:coat", 0.0);
            m.coat_color = color(self, &["inputs:coat_color"]).unwrap_or([1.0; 3]);
            m.coat_roughness = g(self, "inputs:coat_roughness", 0.1);
            m.coat_ior = g(self, "inputs:coat_IOR", 1.5);
            m.fuzz_weight = g(self, "inputs:sheen", 0.0);
            m.fuzz_color = color(self, &["inputs:sheen_color"]).unwrap_or([1.0; 3]);
            m.fuzz_roughness = g(self, "inputs:sheen_roughness", 0.3);
            let film_nm = g(self, "inputs:thin_film_thickness", 0.0);
            m.thin_film_weight = if film_nm > 0.0 { 1.0 } else { 0.0 };
            m.thin_film_thickness = film_nm / 1000.0;
            m.thin_film_ior = g(self, "inputs:thin_film_IOR", 1.5);
            let e = g(self, "inputs:emission", 0.0);
            m.emission_color = color(self, &["inputs:emission_color"]).unwrap_or([1.0; 3]);
            m.emission_luminance = e;
            if let Some(o) = color(self, &["inputs:opacity"]) {
                m.geometry_opacity = (o[0] + o[1] + o[2]) / 3.0;
            }
            m.geometry_thin_walled = boolean(self, "inputs:thin_walled").unwrap_or(false);
        } else {
            // UsdPreviewSurface, then OmniPBR / MDL-style names
            if let Some(c) = color(self, &["inputs:diffuseColor", "inputs:diffuse_color_constant", "inputs:base_color"]) {
                m.base_color = c.map(|x| x.clamp(0.0, 1.0));
            } else {
                m.base_color = [0.18; 3];
            }
            m.base_metalness =
                float(self, &["inputs:metallic", "inputs:metallic_constant", "inputs:metalness"]).unwrap_or(0.0) as f32;
            m.specular_roughness = float(self, &["inputs:roughness", "inputs:reflection_roughness_constant", "inputs:specular_roughness"])
                .unwrap_or(0.5) as f32;
            m.specular_ior = float(self, &["inputs:ior"]).unwrap_or(1.5) as f32;
            m.coat_weight = float(self, &["inputs:clearcoat"]).unwrap_or(0.0) as f32;
            m.coat_roughness = float(self, &["inputs:clearcoatRoughness"]).unwrap_or(0.01) as f32;
            // UsdPreviewSurface opacity < 1 is almost always glass in practice
            let opacity = float(self, &["inputs:opacity"]).unwrap_or(1.0) as f32;
            if opacity < 0.999 {
                m.transmission_weight = 1.0 - opacity;
            }
            let mut emission = color(self, &["inputs:emissiveColor", "inputs:emissive_color"]).unwrap_or([0.0; 3]);
            if let Some(i) = float(self, &["inputs:emissive_intensity"]) {
                // OmniPBR: emission is gated by enable_emission and scaled by intensity (nits)
                let enabled = matches!(self.input(&shader, "inputs:enable_emission", 0), Some(Value::Bool(true)));
                let s = if enabled { (i / 1000.0) as f32 } else { 0.0 };
                emission = emission.map(|c| c * s);
            }
            let strength = emission.iter().cloned().fold(0.0f32, f32::max);
            if strength > 0.0 {
                m.emission_color = emission.map(|c| c / strength);
                m.emission_luminance = strength;
            }
        }

        // Connected inputs become node-network bindings (textures etc.)
        let pairs: Vec<(String, Param)> = if id.contains("open_pbr_surface") {
            Param::all().iter().map(|p| (format!("inputs:{}", p.name()), *p)).collect()
        } else if id.contains("standard_surface") {
            STANDARD_SURFACE_INPUTS.iter().map(|(n, p)| (format!("inputs:{n}"), *p)).collect()
        } else {
            PREVIEW_SURFACE_INPUTS.iter().map(|(n, p)| (format!("inputs:{n}"), *p)).collect()
        };
        let mut builder = NetBuilder::default();
        for (input, param) in pairs {
            self.bind_input(&mut builder, &shader, &input, param);
        }
        let bound = |p: Param| builder.bindings.iter().any(|(q, _)| *q == p);
        if bound(Param::emission_color) && m.emission_luminance <= 0.0 {
            m.emission_luminance = 1.0;
        }
        if bound(Param::geometry_opacity) {
            m.transmission_weight = 0.0; // textured opacity is a cutout, not glass
        }
        let net = (!builder.bindings.is_empty()).then(|| ShadingNetwork { nodes: builder.nodes, bindings: builder.bindings });
        (m, net)
    }

    fn connected_prim(&self, target: &str) -> Option<Prim> {
        let prim_path = target.split('.').next()?;
        self.stage.prim(prim_path).ok()
    }

    /// Value of a shader input, following connections through interface inputs
    /// and substituting texture fallbacks.
    fn input(&mut self, prim: &Prim, name: &str, depth: usize) -> Option<Value> {
        let attr = prim.attribute(name);
        if let Some(c) = attr.connections().unwrap_or_default().first() {
            let s = c.to_string();
            let (pp, prop) = s.split_once('.')?;
            let src = self.stage.prim(pp).ok()?;
            if prop.starts_with("inputs:") && depth < 6 {
                return self.input(&src, prop, depth + 1);
            }
            let id = self.attr_tok(&src, "info:id").unwrap_or_default();
            if id == "UsdUVTexture" {
                return self.attr(&src, "inputs:fallback").or_else(|| self.attr(&src, "inputs:scale"));
            }
            if id.starts_with("UsdPrimvarReader") {
                return self.attr(&src, "inputs:fallback");
            }
            return None;
        }
        self.attr(prim, name)
    }

    // ----- geometry --------------------------------------------------------

    fn mesh(&mut self, prim: &Prim, world: &M4, inh: &Inherit, out: &mut Emit) {
        self.stats.meshes += 1;
        let Some(points) = self.attr(prim, "points").and_then(vec3_array) else { return };
        let counts = self.attr(prim, "faceVertexCounts").and_then(int_array).unwrap_or_default();
        let indices = self.attr(prim, "faceVertexIndices").and_then(int_array).unwrap_or_default();
        if points.is_empty() || indices.is_empty() || counts.is_empty() {
            return;
        }
        let holes: HashSet<usize> = self
            .attr(prim, "holeIndices")
            .and_then(int_array)
            .unwrap_or_default()
            .into_iter()
            .map(|i| i as usize)
            .collect();
        let left_handed = self.attr_tok(prim, "orientation").as_deref() == Some("leftHanded");

        // Normals: authored (any interpolation) or computed smooth for subdiv meshes
        let authored = self.normals(prim, points.len(), indices.len(), counts.len());
        let uvs = self.texcoords(prim, points.len(), indices.len(), counts.len());
        let scheme = self.attr_tok(prim, "subdivisionScheme").unwrap_or_else(|| "catmullClark".into());
        let computed = (authored.is_none() && scheme != "none")
            .then(|| vertex_normals(&points, &counts, &indices));

        // Per-face materials via GeomSubsets
        let base_key = self.surface_key(prim, inh);
        let subsets = self.subsets(prim);
        let mut face_bucket: HashMap<usize, usize> = HashMap::new();
        for (bi, (faces, _)) in subsets.iter().enumerate() {
            for &f in faces {
                face_bucket.insert(f, bi);
            }
        }
        // One indexed part per material bucket; vertices shared unless attributes differ
        let with_n = authored.is_some() || computed.is_some();
        let with_uv = uvs.is_some();
        let mut builders: Vec<PartBuilder> = (0..=subsets.len()).map(|_| PartBuilder::new(with_n, with_uv)).collect();
        let base_bucket = subsets.len();

        let (bake, place) = self.placement(world);
        let wp: Vec<P3> = points.iter().map(|p| xf_point(&bake, *p)).collect();
        let nm = normal_matrix(&bake);

        let mut cursor = 0usize;
        for (f, &c) in counts.iter().enumerate() {
            let c = c.max(0) as usize;
            if cursor + c > indices.len() {
                break;
            }
            if c >= 3 && !holes.contains(&f) {
                let bucket = face_bucket.get(&f).copied().unwrap_or(base_bucket);
                for k in 1..c - 1 {
                    let (f0, f1, f2) = if left_handed {
                        (cursor, cursor + k + 1, cursor + k)
                    } else {
                        (cursor, cursor + k, cursor + k + 1)
                    };
                    let vi = |fv: usize| indices[fv] as usize;
                    if [f0, f1, f2].iter().any(|&fv| vi(fv) >= wp.len()) {
                        continue;
                    }
                    let normal_at = |fv: usize| -> Option<V3> {
                        let n = match &authored {
                            Some((ns, Interp::Vertex)) => ns.get(vi(fv)),
                            Some((ns, Interp::FaceVarying)) => ns.get(fv),
                            Some((ns, Interp::Uniform)) => ns.get(f),
                            Some((ns, Interp::Constant)) => ns.first(),
                            None => return computed.as_ref().and_then(|c| c.get(vi(fv))).map(|n| xf_normal(&nm, *n)),
                        }?;
                        Some(xf_normal(&nm, V3::new(n[0], n[1], n[2])))
                    };
                    let uv_at = |fv: usize| -> Option<[f32; 2]> {
                        match &uvs {
                            Some((t, Interp::Vertex)) => t.get(vi(fv)).copied(),
                            Some((t, Interp::FaceVarying)) => t.get(fv).copied(),
                            Some((t, Interp::Uniform)) => t.get(f).copied(),
                            Some((t, Interp::Constant)) => t.first().copied(),
                            None => None,
                        }
                    };
                    let b = &mut builders[bucket];
                    let tri = [f0, f1, f2].map(|fv| {
                        let p = wp[vi(fv)];
                        let n = normal_at(fv).map_or([0.0; 3], |n| {
                            let len = n.norm();
                            if len > 0.0 { [n.x / len, n.y / len, n.z / len] } else { [0.0; 3] }
                        });
                        b.vertex([p.x, p.y, p.z], n, uv_at(fv).unwrap_or([0.0; 2]))
                    });
                    b.triangle(tri);
                }
            }
            cursor += c;
        }

        for (i, b) in builders.into_iter().enumerate() {
            let part = b.finish();
            if part.is_empty() {
                continue;
            }
            self.count(part.primitive_count());
            let key = if i == base_bucket { base_key.clone() } else { Some(subsets[i].1.clone()) };
            out.batches.push(Batch { key, part, node: self.cur_node, xform: place });
        }
    }

    fn normals(&self, prim: &Prim, n_points: usize, n_fv: usize, n_faces: usize) -> Option<(Vec<[f32; 3]>, Interp)> {
        for name in ["primvars:normals", "normals"] {
            let Some(mut vals) = self.attr(prim, name).and_then(vec3_array) else { continue };
            if let Some(idx) = self.attr(prim, &format!("{name}:indices")).and_then(int_array) {
                vals = idx.iter().filter_map(|&i| vals.get(i as usize).copied()).collect();
            }
            let meta = prim
                .attribute(name)
                .get_metadata::<Value>("interpolation")
                .ok()
                .flatten()
                .and_then(|v| tok(&v));
            // Trust the metadata when the counts agree, otherwise infer from length
            let by_len = |len: usize| {
                if len == n_fv {
                    Some(Interp::FaceVarying)
                } else if len == n_points {
                    Some(Interp::Vertex)
                } else if len == n_faces {
                    Some(Interp::Uniform)
                } else if len == 1 {
                    Some(Interp::Constant)
                } else {
                    None
                }
            };
            let interp = match meta.as_deref() {
                Some("faceVarying") if vals.len() >= n_fv => Some(Interp::FaceVarying),
                Some("vertex" | "varying") if vals.len() >= n_points => Some(Interp::Vertex),
                Some("uniform") if vals.len() >= n_faces => Some(Interp::Uniform),
                Some("constant") if !vals.is_empty() => Some(Interp::Constant),
                _ => by_len(vals.len()),
            };
            if let Some(i) = interp {
                return Some((vals, i));
            }
        }
        None
    }

    /// Primary texture coordinates (`primvars:st` and common aliases), any interpolation.
    fn texcoords(&self, prim: &Prim, n_points: usize, n_fv: usize, n_faces: usize) -> Option<(Vec<[f32; 2]>, Interp)> {
        for name in ["primvars:st", "primvars:st0", "primvars:UVMap", "primvars:uv", "primvars:map1", "primvars:st_0"] {
            let Some(mut vals) = self.attr(prim, name).and_then(vec2_array) else { continue };
            if let Some(idx) = self.attr(prim, &format!("{name}:indices")).and_then(int_array) {
                vals = idx.iter().filter_map(|&i| vals.get(i as usize).copied()).collect();
            }
            let meta = prim
                .attribute(name)
                .get_metadata::<Value>("interpolation")
                .ok()
                .flatten()
                .and_then(|v| tok(&v));
            let n = vals.len();
            let interp = match meta.as_deref() {
                Some("faceVarying") if n >= n_fv => Some(Interp::FaceVarying),
                Some("vertex" | "varying") if n >= n_points => Some(Interp::Vertex),
                Some("uniform") if n >= n_faces => Some(Interp::Uniform),
                Some("constant") if n > 0 => Some(Interp::Constant),
                _ if n == n_fv => Some(Interp::FaceVarying),
                _ if n == n_points => Some(Interp::Vertex),
                _ if n == n_faces => Some(Interp::Uniform),
                _ => None,
            };
            if let Some(i) = interp {
                return Some((vals, i));
            }
        }
        None
    }

    // ----- shading networks (MaterialX / UsdPreviewSurface graphs) --------

    /// Bind a connected surface input to `param` through a node network.
    fn bind_input(&mut self, b: &mut NetBuilder, shader: &Prim, input: &str, param: Param) {
        if shader.attribute(input).connections().unwrap_or_default().is_empty() {
            return;
        }
        match self.build_input(b, shader, input, 0) {
            Some(i @ Input::Node(..)) => b.bindings.push((param, i)),
            Some(Input::Const(_)) => {} // connected to a constant interface input: already applied
            None => self.textured_inputs += 1,
        }
    }

    /// Follow an input's connection (through NodeGraph outputs and interface
    /// inputs) and build the node it comes from; unconnected inputs become constants.
    fn build_input(&mut self, b: &mut NetBuilder, prim: &Prim, name: &str, depth: usize) -> Option<Input> {
        if depth > 32 {
            return None;
        }
        if let Some(c) = prim.attribute(name).connections().unwrap_or_default().first() {
            let target = c.to_string();
            let (pp, prop) = target.split_once('.')?;
            let src = self.stage.prim(pp).ok()?;
            let ty = type_of(&src);
            if prop.starts_with("inputs:") || ty == "NodeGraph" || ty == "Material" {
                return self.build_input(b, &src, prop, depth + 1);
            }
            let idx = self.build_node(b, &src, depth + 1)?;
            return Some(Input::Node(idx, Channel::from_output(prop)));
        }
        self.attr(prim, name).and_then(to_nv).map(Input::Const)
    }

    fn input_or(&mut self, b: &mut NetBuilder, prim: &Prim, name: &str, depth: usize, default: Nv) -> Input {
        self.build_input(b, prim, name, depth).unwrap_or(Input::Const(default))
    }

    /// Translate one shader prim into a node (by its `info:id`).
    fn build_node(&mut self, b: &mut NetBuilder, src: &Prim, d: usize) -> Option<usize> {
        let path = src.path().to_string();
        if let Some(&i) = b.visited.get(&path) {
            return Some(i);
        }
        let id = self.attr_tok(src, "info:id").unwrap_or_default();
        let v2 = |ctx: &Self, n: &str, def: [f32; 2]| ctx.attr(src, n).and_then(to_nv).map(|v| [v[0], v[1]]).unwrap_or(def);
        let angle = |ctx: &Self, n: &str| ctx.attr(src, n).and_then(scalar).unwrap_or(0.0) as f32;
        let node = if id.starts_with("ND_image_") || id.starts_with("ND_tiledimage_") || id == "UsdUVTexture" {
            self.image_node(b, src, &id, d)
        } else if id.starts_with("ND_texcoord_") || id.starts_with("UsdPrimvarReader_float2") || id.starts_with("ND_geompropvalue_vector2") {
            Node::TexCoord
        } else if id.starts_with("ND_constant_") {
            Node::Constant(self.input_or(b, src, "inputs:value", d, [0.0; 4]))
        } else if id.starts_with("ND_multiply_") {
            Node::Multiply(self.input_or(b, src, "inputs:in1", d, [0.0; 4]), self.input_or(b, src, "inputs:in2", d, [1.0; 4]))
        } else if id.starts_with("ND_add_") {
            Node::Add(self.input_or(b, src, "inputs:in1", d, [0.0; 4]), self.input_or(b, src, "inputs:in2", d, [0.0; 4]))
        } else if id.starts_with("ND_subtract_") {
            Node::Subtract(self.input_or(b, src, "inputs:in1", d, [0.0; 4]), self.input_or(b, src, "inputs:in2", d, [0.0; 4]))
        } else if id.starts_with("ND_mix_") {
            Node::Mix {
                fg: self.input_or(b, src, "inputs:fg", d, [0.0; 4]),
                bg: self.input_or(b, src, "inputs:bg", d, [0.0; 4]),
                mix: self.input_or(b, src, "inputs:mix", d, [0.0; 4]),
            }
        } else if id.starts_with("ND_extract_") {
            let index = self.attr(src, "inputs:index").and_then(scalar).unwrap_or(0.0).max(0.0) as usize;
            Node::Extract { input: self.input_or(b, src, "inputs:in", d, [0.0; 4]), index }
        } else if id.starts_with("ND_dot_") || id.starts_with("ND_convert_") {
            Node::Passthrough(self.input_or(b, src, "inputs:in", d, [0.0; 4]))
        } else if id.starts_with("ND_place2d_") {
            let input = match self.build_input(b, src, "inputs:texcoord", d) {
                Some(i) => i,
                None => {
                    b.nodes.push(Node::TexCoord);
                    Input::Node(b.nodes.len() - 1, Channel::All)
                }
            };
            let s = v2(self, "inputs:scale", [1.0, 1.0]);
            let inv = |x: f32| 1.0 / if x.abs() < 1e-6 { 1e-6f32.copysign(x) } else { x };
            let off = v2(self, "inputs:offset", [0.0, 0.0]);
            // place2d scales/rotates/offsets the *texture*, so coordinates get the inverse
            Node::Transform2d {
                input,
                scale: [inv(s[0]), inv(s[1])],
                rotation_deg: -angle(self, "inputs:rotate"),
                translation: [-off[0], -off[1]],
                pivot: v2(self, "inputs:pivot", [0.0, 0.0]),
            }
        } else if id == "UsdTransform2d" {
            Node::Transform2d {
                input: self.input_or(b, src, "inputs:in", d, [0.0; 4]),
                scale: v2(self, "inputs:scale", [1.0, 1.0]),
                rotation_deg: angle(self, "inputs:rotation"),
                translation: v2(self, "inputs:translation", [0.0, 0.0]),
                pivot: [0.0, 0.0],
            }
        } else {
            let label = if id.is_empty() { type_of(src) } else { id };
            *self.unsupported_nodes.entry(label).or_default() += 1;
            return None;
        };
        b.nodes.push(node);
        let i = b.nodes.len() - 1;
        b.visited.insert(path, i);
        Some(i)
    }

    /// ND_image_* / ND_tiledimage_* / UsdUVTexture → image node + texture request.
    fn image_node(&mut self, b: &mut NetBuilder, src: &Prim, id: &str, d: usize) -> Node {
        let usd = id == "UsdUVTexture";
        let tiled = id.starts_with("ND_tiledimage_");
        let file = match self.attr(src, "inputs:file") {
            Some(Value::AssetPath(ap)) if !ap.is_empty() => {
                Some(ap.resolved_path().map(str::to_string).unwrap_or_else(|| ap.asset_path().to_string()))
            }
            Some(Value::String(s)) if !s.is_empty() => Some(s),
            _ => None,
        };
        // Color space: authored metadata / sourceColorSpace, else by output type
        // (color outputs of 8/16-bit images are sRGB; float/vector outputs are data)
        let cs = src
            .attribute("inputs:file")
            .get_metadata::<Value>("colorSpace")
            .ok()
            .flatten()
            .and_then(|v| tok(&v))
            .or_else(|| if usd { self.attr_tok(src, "inputs:sourceColorSpace") } else { None })
            .unwrap_or_default()
            .to_ascii_lowercase();
        let color_output = usd || id.contains("color");
        let srgb = if ["raw", "lin", "acescg", "scene", "data", "utility"].iter().any(|t| cs.contains(t)) && !cs.contains("srgb") {
            false
        } else if cs.contains("srgb") {
            true
        } else {
            color_output
        };
        let key = file.map(|f| TextureKey { path: self.resolve_asset(&f), srgb });
        let texcoord = self.build_input(b, src, if usd { "inputs:st" } else { "inputs:texcoord" }, d);
        let default = if usd {
            self.input_or(b, src, "inputs:fallback", d, [0.0, 0.0, 0.0, 1.0])
        } else {
            self.input_or(b, src, "inputs:default", d, [0.0; 4])
        };
        let mode = |ctx: &Self, n: &str| ctx.attr_tok(src, n).map(|t| AddressMode::parse(&t)).unwrap_or(AddressMode::Periodic);
        let (uaddress, vaddress) = if usd {
            (mode(self, "inputs:wrapS"), mode(self, "inputs:wrapT"))
        } else {
            (mode(self, "inputs:uaddressmode"), mode(self, "inputs:vaddressmode"))
        };
        let v2 = |ctx: &Self, n: &str, def: [f32; 2]| ctx.attr(src, n).and_then(to_nv).map(|v| [v[0], v[1]]).unwrap_or(def);
        let (tiling, offset) =
            if tiled { (v2(self, "inputs:uvtiling", [1.0, 1.0]), v2(self, "inputs:uvoffset", [0.0, 0.0])) } else { ([1.0, 1.0], [0.0, 0.0]) };
        let v4 = |ctx: &Self, n: &str, def: Nv| ctx.attr(src, n).and_then(to_nv).unwrap_or(def);
        let (scale, bias) = if usd { (v4(self, "inputs:scale", [1.0; 4]), v4(self, "inputs:bias", [0.0; 4])) } else { ([1.0; 4], [0.0; 4]) };
        Node::Image { texture: None, key, texcoord, default, uaddress, vaddress, tiling, offset, scale, bias }
    }

    /// Absolute path for an asset (relative paths are relative to the root layer).
    fn resolve_asset(&self, f: &str) -> String {
        let p = PathBuf::from(f);
        if p.is_absolute() {
            f.to_string()
        } else {
            self.base_dir.join(p).to_string_lossy().into_owned()
        }
    }

    fn subsets(&mut self, prim: &Prim) -> Vec<(Vec<usize>, String)> {
        let mut out = Vec::new();
        for c in prim.children().unwrap_or_default() {
            let ty = c.type_name().ok().flatten().map(|t| t.as_str().to_string()).unwrap_or_default();
            if ty != "GeomSubset" {
                continue;
            }
            if self.attr_tok(&c, "elementType").map_or(false, |e| e != "face") {
                continue;
            }
            let Some(mat) = binding(&c) else { continue };
            let faces: Vec<usize> = self
                .attr(&c, "indices")
                .and_then(int_array)
                .unwrap_or_default()
                .into_iter()
                .map(|i| i as usize)
                .collect();
            if faces.is_empty() {
                continue;
            }
            let key = self.material_key(&mat);
            out.push((faces, key));
        }
        out
    }

    fn gprim(&mut self, prim: &Prim, ty: &str, world: &M4, inh: &Inherit, out: &mut Emit) {
        self.stats.gprims += 1;
        let axis = self.attr_tok(prim, "axis").unwrap_or_else(|| "Z".into());
        let axis_m = match axis.as_str() {
            "X" => rot_axis('Y', 90.0),
            "Y" => rot_axis('X', -90.0),
            _ => M4::identity(),
        };
        let local: Vec<Geom> = match ty {
            "Sphere" => {
                let r = self.attr_f(prim, &["radius"], 1.0) as f32;
                vec![Geom::Sphere { center: P3::origin(), radius: r }]
            }
            "Cube" => cube(self.attr_f(prim, &["size"], 2.0) as f32 * 0.5),
            "Cylinder" | "Cylinder_1" => {
                let r = self.attr_f(prim, &["radius", "radiusBottom"], 1.0) as f32;
                let h = self.attr_f(prim, &["height"], 2.0) as f32;
                cylinder(r, h)
            }
            "Cone" => cone(self.attr_f(prim, &["radius"], 1.0) as f32, self.attr_f(prim, &["height"], 2.0) as f32),
            "Capsule" | "Capsule_1" => capsule(
                self.attr_f(prim, &["radius", "radiusBottom"], 0.5) as f32,
                self.attr_f(prim, &["height"], 1.0) as f32,
            ),
            "Plane" => plane(self.attr_f(prim, &["width"], 2.0) as f32, self.attr_f(prim, &["length"], 2.0) as f32),
            _ => return,
        };
        let (bake, place) = self.placement(world);
        let m = if ty == "Sphere" { bake } else { bake * axis_m };
        let nm = normal_matrix(&m);
        let geoms: Vec<Geom> = local.iter().filter_map(|g| transform_geom(g, &m, &nm)).collect();
        let part = Part::from_geoms(&geoms);
        self.count(part.primitive_count());
        let key = self.surface_key(prim, inh);
        out.batches.push(Batch { key, part, node: self.cur_node, xform: place });
    }

    fn points(&mut self, prim: &Prim, world: &M4, inh: &Inherit, out: &mut Emit) {
        self.stats.gprims += 1;
        let Some(pts) = self.attr(prim, "points").and_then(vec3_array) else { return };
        let widths = self.attr(prim, "widths").and_then(float_array).unwrap_or_default();
        let (bake, place) = self.placement(world);
        let nm = normal_matrix(&bake);
        let geoms: Vec<Geom> = pts
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                let w = widths.get(i).or(widths.first()).copied().unwrap_or(0.1);
                let s = Geom::Sphere { center: P3::new(p[0], p[1], p[2]), radius: (w * 0.5).max(1e-6) };
                transform_geom(&s, &bake, &nm)
            })
            .collect();
        let part = Part::from_geoms(&geoms);
        self.count(part.primitive_count());
        let key = self.surface_key(prim, inh);
        out.batches.push(Batch { key, part, node: self.cur_node, xform: place });
    }

    /// UsdGeomBasisCurves → Bézier curve segments (in local or prototype space).
    fn basis_curves(&mut self, prim: &Prim, world: &M4, inh: &Inherit, out: &mut Emit) {
        self.stats.gprims += 1;
        let Some(points) = self.attr(prim, "points").and_then(vec3_array) else { return };
        let counts = self.attr(prim, "curveVertexCounts").and_then(int_array).unwrap_or_default();
        if points.is_empty() || counts.is_empty() {
            return;
        }
        let cubic = self.attr_tok(prim, "type").as_deref() != Some("linear");
        let basis = if !cubic {
            Basis::Linear
        } else {
            match self.attr_tok(prim, "basis").as_deref() {
                Some("bspline") => Basis::Bspline,
                Some("catmullRom") => Basis::CatmullRom,
                _ => Basis::Bezier,
            }
        };
        let wrap = match self.attr_tok(prim, "wrap").as_deref() {
            Some("periodic") => Wrap::Periodic,
            Some("pinned") => Wrap::Pinned,
            _ => Wrap::Nonperiodic,
        };
        let widths = self.attr(prim, "widths").and_then(float_array).unwrap_or_default();
        let normals = self.attr(prim, "normals").and_then(vec3_array).unwrap_or_default();

        let (bake, place) = self.placement(world);
        let nm = normal_matrix(&bake);
        let width_scale = bake.fixed_view::<3, 3>(0, 0).determinant().abs().cbrt() as f32;
        let n_points = points.len();
        let n_curves = counts.len();

        // Per-curve segment tables (needed to resolve "varying" primvars)
        let mut bases = Vec::with_capacity(n_curves);
        let mut segs_per_curve = Vec::with_capacity(n_curves);
        let mut base = 0usize;
        for &c in &counts {
            let c = c.max(0) as usize;
            bases.push(base);
            segs_per_curve.push(crv::segments(c, basis, wrap));
            base += c;
        }
        if base > n_points {
            self.warnings.push(format!("{}: curveVertexCounts exceed points", prim.path()));
            return;
        }
        let varying_total: usize = segs_per_curve
            .iter()
            .map(|s| if wrap == Wrap::Periodic { s.len() } else { s.len() + usize::from(!s.is_empty()) })
            .sum();
        // Interpolation inferred from array length (constant / uniform / vertex / varying)
        #[derive(Clone, Copy, PartialEq)]
        enum Interp {
            Constant,
            Uniform,
            Vertex,
            Varying,
            None,
        }
        let interp_of = |len: usize| {
            if len == 0 {
                Interp::None
            } else if len == n_points {
                Interp::Vertex
            } else if len == n_curves {
                Interp::Uniform
            } else if len == varying_total {
                Interp::Varying
            } else {
                Interp::Constant
            }
        };
        let (wi, ni) = (interp_of(widths.len()), interp_of(normals.len()));

        let mut part = Part::default();
        let mut vary_base = 0usize;
        for (ci, segs) in segs_per_curve.iter().enumerate() {
            let b0 = bases[ci];
            let c = counts[ci].max(0) as usize;
            if c < 2 {
                continue;
            }
            let pts: Vec<V3> = points[b0..b0 + c].iter().map(|p| xf_point(&bake, *p).coords).collect();
            let n_seg = segs.len();
            let value = |interp: Interp, vals_len: usize, s: usize, end: usize, vertex: usize| -> Option<usize> {
                match interp {
                    Interp::None => None,
                    Interp::Constant => Some(0),
                    Interp::Uniform => Some(ci),
                    Interp::Vertex => Some(b0 + vertex),
                    Interp::Varying => {
                        let k = if wrap == Wrap::Periodic { (s + end) % n_seg.max(1) } else { s + end };
                        Some((vary_base + k).min(vals_len.saturating_sub(1)))
                    }
                }
            };
            for (s, sg) in segs.iter().enumerate() {
                let raw = [crv::point(&pts, sg.pts[0]), crv::point(&pts, sg.pts[1]), crv::point(&pts, sg.pts[2]), crv::point(&pts, sg.pts[3])];
                let cp = crv::to_bezier(basis, raw);
                let w = |end: usize, vtx: usize| {
                    value(wi, widths.len(), s, end, vtx).and_then(|i| widths.get(i)).copied().unwrap_or(0.01) * width_scale
                };
                let (w0, w1) = (w(0, sg.ends.0), w(1, sg.ends.1));
                let nrm = |end: usize, vtx: usize| {
                    value(ni, normals.len(), s, end, vtx).and_then(|i| normals.get(i)).map(|n| {
                        let v = xf_normal(&nm, V3::new(n[0], n[1], n[2]));
                        let l = v.norm();
                        if l > 0.0 { v / l } else { v }
                    })
                };
                let (n0, n1) = (nrm(0, sg.ends.0), nrm(1, sg.ends.1));
                let oriented = n0.is_some() && n1.is_some();
                let (n0, n1) = (n0.unwrap_or(V3::z()), n1.unwrap_or(V3::z()));
                let seg = CurveSeg {
                    cp: cp.map(|q| [q.x, q.y, q.z]),
                    width: [w0, w1],
                    normal: [[n0.x, n0.y, n0.z], [n1.x, n1.y, n1.z]],
                    oriented,
                    u: [s as f32 / n_seg as f32, (s + 1) as f32 / n_seg as f32],
                };
                // Split long segments so BVH boxes stay tight
                let k = crv::pieces(&cp, w0.max(w1));
                if k == 1 {
                    part.curves.push(seg);
                } else {
                    for j in 0..k {
                        part.curves.push(seg.split(j as f32 / k as f32, (j + 1) as f32 / k as f32));
                    }
                }
            }
            vary_base += if wrap == Wrap::Periodic { n_seg } else { n_seg + usize::from(n_seg > 0) };
        }
        if part.curves.is_empty() {
            return;
        }
        self.count(part.primitive_count());
        let key = self.surface_key(prim, inh);
        out.batches.push(Batch { key, part, node: self.cur_node, xform: place });
    }

    fn point_instancer(&mut self, prim: &Prim, world: &M4, inh: &Inherit, node: usize, out: &mut Emit) {
        self.stats.point_instancers += 1;
        let protos: Vec<String> = prim
            .relationship("prototypes")
            .targets()
            .unwrap_or_default()
            .iter()
            .map(|p| p.to_string())
            .collect();
        let idx = self.attr(prim, "protoIndices").and_then(int_array).unwrap_or_default();
        let positions = self.attr(prim, "positions").and_then(vec3_array).unwrap_or_default();
        let scales = self.attr(prim, "scales").and_then(vec3_array).unwrap_or_default();
        let orients = self
            .attr(prim, "orientations")
            .or_else(|| self.attr(prim, "orientationsf"))
            .and_then(quat_matrices)
            .unwrap_or_default();
        if !self.attr(prim, "invisibleIds").and_then(int_array).unwrap_or_default().is_empty() {
            self.warnings.push("PointInstancer invisibleIds are ignored".into());
        }

        let proto_data: Vec<Arc<ProtoData>> = protos.iter().map(|p| self.prototype_data(p, true)).collect();
        // Show the prototypes in the hierarchy (their geometry is attributed to the instancer)
        for d in &proto_data {
            self.graft(d, node, NodeFlags { prototype: true, ..NodeFlags::default() });
        }
        // Bindings are the same for every point of a prototype: resolve them once
        let mut plans: Vec<Vec<(u32, u32, Option<[f32; 12]>)>> = Vec::with_capacity(proto_data.len());
        for d in &proto_data {
            let mut plan = Vec::new();
            if !d.own.keys.is_empty() {
                plan.push((d.id, self.remap_binding(&d.own, inh, None, node), None));
            }
            for ni in &d.nested {
                let src = self.bindings[ni.binding as usize].clone();
                plan.push((ni.proto, self.remap_binding(&src, inh, None, node), Some(ni.xf)));
            }
            plans.push(plan);
        }
        for (i, &pi) in idx.iter().enumerate() {
            let Some(plan) = plans.get(pi as usize) else { continue };
            let t = positions.get(i).map_or(M4::identity(), |p| {
                M4::new_translation(&Vector3::new(p[0] as f64, p[1] as f64, p[2] as f64))
            });
            let r = orients.get(i).copied().unwrap_or_else(M4::identity);
            let s = scales.get(i).map_or(M4::identity(), |s| {
                M4::new_nonuniform_scaling(&Vector3::new(s[0] as f64, s[1] as f64, s[2] as f64))
            });
            // USD applies scale, then orientation, then translation
            let m = world * t * r * s;
            for (proto, binding, local) in plan {
                let xf = match local {
                    Some(l) => m * from_rows(l),
                    None => m,
                };
                out.instances.push(InstRef { proto: *proto, binding: *binding, xf: to_rows(&xf) });
            }
        }
    }

    // ----- lights / cameras ------------------------------------------------

    /// UsdLux radiance: intensity · 2^exposure · color (· color temperature). Also returns the scalar part.
    fn light_radiance(&self, prim: &Prim) -> (V3, f32) {
        let intensity = self.attr_f(prim, &["inputs:intensity", "intensity"], 1.0);
        let exposure = self.attr_f(prim, &["inputs:exposure", "exposure"], 0.0);
        let color = ["inputs:color", "color"]
            .iter()
            .find_map(|n| self.attr(prim, n).and_then(vec3))
            .unwrap_or([1.0; 3]);
        let scale = (intensity * 2f64.powf(exposure)) as f32;
        let mut c = V3::new(color[0], color[1], color[2]);
        let use_temp = ["inputs:enableColorTemperature", "enableColorTemperature"]
            .iter()
            .any(|n| matches!(self.attr(prim, n), Some(Value::Bool(true))));
        if use_temp {
            let kelvin = self.attr_f(prim, &["inputs:colorTemperature", "colorTemperature"], 6500.0) as f32;
            c = c.component_mul(&lights::color_temperature(kelvin));
        }
        (c * scale, scale)
    }

    fn light_bool(&self, prim: &Prim, names: &[&str]) -> Option<bool> {
        names.iter().find_map(|n| match self.attr(prim, n) {
            Some(Value::Bool(b)) => Some(b),
            Some(v) => scalar(v).map(|x| x != 0.0),
            None => None,
        })
    }

    fn light(&mut self, prim: &Prim, ty: &str, world: &M4) {
        let (mut radiance, _) = self.light_radiance(prim);
        let normalize = self.light_bool(prim, &["inputs:normalize", "normalize"]).unwrap_or(false);
        let m3: Matrix3<f64> = world.fixed_view::<3, 3>(0, 0).into_owned();
        let vec = |x: f64, y: f64, z: f64| {
            let v = m3 * Vector3::new(x, y, z);
            V3::new(v.x as f32, v.y as f32, v.z as f32)
        };
        let center = xf_point(world, [0.0, 0.0, 0.0]);
        let axis = vec(0.0, 0.0, -1.0).normalize(); // lights emit along local −Z
        let unit_scale = m3.determinant().abs().cbrt() as f32;
        let f = |ctx: &Self, names: &[&str], def: f64| ctx.attr_f(prim, names, def);

        // ShapingAPI
        let cone_deg = f(self, &["inputs:shaping:cone:angle", "shaping:cone:angle"], 90.0) as f32;
        let softness = f(self, &["inputs:shaping:cone:softness", "shaping:cone:softness"], 0.0) as f32;
        let focus = f(self, &["inputs:shaping:focus", "shaping:focus"], 0.0) as f32;
        let shaping = (cone_deg < 89.9 || focus > 0.0).then(|| {
            let outer = cone_deg.clamp(0.0, 180.0).to_radians();
            let inner = outer * (1.0 - softness.clamp(0.0, 1.0));
            Shaping { cos_outer: if cone_deg < 89.9 { outer.cos() } else { -1.0 }, cos_inner: inner.cos(), focus }
        });
        let camera_visible =
            self.light_bool(prim, &["karma:light:renderlightgeo", "inputs:camera:visible", "primvars:visibleInCamera"]).unwrap_or(false);

        let kind = match ty {
            "DistantLight" => {
                let angle = f(self, &["inputs:angle", "angle"], 0.53) as f32;
                // +Z points toward the light. Intensity is treated as irradiance.
                LightKind::Distant { dir: -axis, angle: angle.to_radians() }
            }
            "SphereLight" => {
                let as_point = self.light_bool(prim, &["treatAsPoint", "inputs:treatAsPoint"]).unwrap_or(false);
                let r = f(self, &["inputs:radius", "radius"], 0.5) as f32 * unit_scale;
                if as_point || r <= 0.0 {
                    // Point light: radiant intensity of the equivalent small sphere
                    // (a sphere of radiance L has intensity L·πr²; normalized: L/4πr² · πr²)
                    radiance = if r <= 0.0 {
                        radiance
                    } else if normalize {
                        radiance / 4.0
                    } else {
                        radiance * (std::f32::consts::PI * r * r)
                    };
                    LightKind::Local(Shape::Point { pos: center })
                } else {
                    if normalize {
                        radiance /= 4.0 * std::f32::consts::PI * r * r;
                    }
                    LightKind::Local(Shape::Sphere { center, radius: r })
                }
            }
            "RectLight" => {
                let w = f(self, &["inputs:width", "width"], 1.0);
                let h = f(self, &["inputs:height", "height"], 1.0);
                let (ex, ey) = (vec(w, 0.0, 0.0), vec(0.0, h, 0.0));
                let area = ex.cross(&ey).norm();
                if normalize && area > 0.0 {
                    radiance /= area;
                }
                // Emission normal from the edges, so mirrored transforms stay consistent
                let n = -(ex.cross(&ey)).normalize();
                LightKind::Local(Shape::Rect { s: center - ex * 0.5 - ey * 0.5, ex, ey, n, area })
            }
            "DiskLight" => {
                let r = f(self, &["inputs:radius", "radius"], 0.5);
                let (ex, ey) = (vec(r, 0.0, 0.0), vec(0.0, r, 0.0));
                let area = std::f32::consts::PI * ex.cross(&ey).norm();
                if normalize && area > 0.0 {
                    radiance /= area;
                }
                let n = -(ex.cross(&ey)).normalize();
                LightKind::Local(Shape::Disk { center, ex, ey, n, area })
            }
            "CylinderLight" => {
                let r = f(self, &["inputs:radius", "radius"], 0.5);
                let len = f(self, &["inputs:length", "length"], 1.0);
                // UsdLux cylinders lie along X
                let (axis_v, ry, rz) = (vec(len * 0.5, 0.0, 0.0), vec(0.0, r, 0.0), vec(0.0, 0.0, r));
                let area = 2.0 * std::f32::consts::PI * 0.5 * (ry.norm() + rz.norm()) * 2.0 * axis_v.norm();
                if normalize && area > 0.0 {
                    radiance /= area;
                }
                LightKind::Local(Shape::Cylinder { center, axis: axis_v, ry, rz, area })
            }
            _ => return,
        };
        if matches!(ty, "RectLight") && self.attr(prim, "inputs:texture:file").is_some() {
            self.warnings.push(format!("{}: RectLight textures aren't supported yet (constant color used)", prim.path()));
        }
        self.lights.push(LightDesc { name: prim.path().to_string(), kind, radiance, axis, shaping, camera_visible });
    }

    fn dome(&mut self, prim: &Prim, world: &M4) {
        let (_, scale) = self.light_radiance(prim);
        let color = ["inputs:color", "color"]
            .iter()
            .find_map(|n| self.attr(prim, n).and_then(vec3))
            .unwrap_or([1.0; 3]);
        let authored = ["inputs:texture:file", "texture:file"].iter().find_map(|n| match self.attr(prim, n) {
            Some(Value::AssetPath(ap)) if !ap.is_empty() => {
                Some(ap.resolved_path().map(str::to_string).unwrap_or_else(|| ap.asset_path().to_string()))
            }
            _ => None,
        });
        let texture = authored.as_ref().and_then(|a| {
            let p = PathBuf::from(a);
            let p = if p.is_absolute() { p } else { self.base_dir.join(p) };
            p.exists().then_some(p)
        });
        if authored.is_some() && texture.is_none() {
            self.warnings.push(format!(
                "DomeLight texture {:?} couldn't be found on disk (textures packed inside .usdz aren't extracted)",
                authored.as_deref().unwrap_or("")
            ));
        }
        // Yaw of the dome around +Y
        let x = world.fixed_view::<3, 3>(0, 0) * Vector3::new(1.0, 0.0, 0.0);
        let yaw_deg = (-x.z).atan2(x.x).to_degrees() as f32;
        self.dome = Some(DomeInfo { texture, texture_authored: authored, color, intensity: scale, yaw_deg });
    }

    fn camera(&mut self, prim: &Prim, world: &M4) {
        let focal = self.attr_f(prim, &["focalLength"], 50.0);
        let hap = self.attr_f(prim, &["horizontalAperture"], 20.955);
        let vap = self.attr_f(prim, &["verticalAperture"], 15.2908);
        let hoff = self.attr_f(prim, &["horizontalApertureOffset"], 0.0);
        let voff = self.attr_f(prim, &["verticalApertureOffset"], 0.0);
        let clip = self.attr(prim, "clippingRange").and_then(to_nv).map_or([1.0, 1_000_000.0], |v| [v[0], v[1]]);
        let vfov = (2.0 * (vap / (2.0 * focal.max(1e-6))).atan()).to_degrees() as f32;
        let eye = xf_point(world, [0.0, 0.0, 0.0]);
        let m3 = world.fixed_view::<3, 3>(0, 0).into_owned();
        let axis = |x: f64, y: f64, z: f64| {
            let v = m3 * Vector3::new(x, y, z);
            V3::new(v.x as f32, v.y as f32, v.z as f32).normalize()
        };
        let focus = self.attr_f(prim, &["focusDistance"], 0.0) as f32;
        self.cameras.push(UsdCamera {
            name: prim.path().to_string(),
            eye,
            forward: axis(0.0, 0.0, -1.0),
            right: axis(1.0, 0.0, 0.0),
            up: axis(0.0, 1.0, 0.0),
            vfov_deg: vfov,
            focus_distance: (focus > 0.0).then_some(focus),
            focal_length: focal as f32,
            h_aperture: hap as f32,
            v_aperture: vap as f32,
            h_offset: hoff as f32,
            v_offset: voff as f32,
            clipping: clip,
        });
    }

    fn render_settings(&mut self, prim: &Prim) {
        let path = prim.path().to_string();
        // Prefer the prim named by the stage's renderSettingsPrimPath metadata
        let preferred = self.render_settings_path.as_deref() == Some(path.as_str());
        if self.render_settings.is_some() && !preferred {
            return;
        }
        let resolution = self.attr(prim, "resolution").and_then(|v| match v {
            Value::Vec2f(p) => Some([p.x as u32, p.y as u32]),
            other => match other.coerce_to_kind(ValueKind::Vec2f) {
                Ok(Value::Vec2f(p)) => Some([p.x as u32, p.y as u32]),
                _ => None,
            },
        });
        let camera = prim.relationship("camera").targets().ok().and_then(|t| t.first().map(|p| p.to_string()));
        self.render_settings = Some(UsdRenderSettings { path, resolution: resolution.filter(|r| r[0] > 0 && r[1] > 0), camera });
    }
}

#[derive(Clone, Copy)]
enum Interp {
    Vertex,
    FaceVarying,
    Uniform,
    Constant,
}

/// Accumulates the nodes and bindings of one material's network.
#[derive(Default)]
struct NetBuilder {
    nodes: Vec<Node>,
    bindings: Vec<(Param, Input)>,
    /// shader prim path -> node index (shared nodes are built once)
    visited: HashMap<String, usize>,
}

/// Autodesk Standard Surface input -> OpenPBR parameter (for texture bindings).
const STANDARD_SURFACE_INPUTS: &[(&str, Param)] = &[
    ("base", Param::base_weight),
    ("base_color", Param::base_color),
    ("metalness", Param::base_metalness),
    ("diffuse_roughness", Param::base_diffuse_roughness),
    ("specular", Param::specular_weight),
    ("specular_color", Param::specular_color),
    ("specular_roughness", Param::specular_roughness),
    ("specular_IOR", Param::specular_ior),
    ("specular_anisotropy", Param::specular_roughness_anisotropy),
    ("transmission", Param::transmission_weight),
    ("transmission_color", Param::transmission_color),
    ("subsurface", Param::subsurface_weight),
    ("subsurface_color", Param::subsurface_color),
    ("coat", Param::coat_weight),
    ("coat_color", Param::coat_color),
    ("coat_roughness", Param::coat_roughness),
    ("sheen", Param::fuzz_weight),
    ("sheen_color", Param::fuzz_color),
    ("sheen_roughness", Param::fuzz_roughness),
    ("emission_color", Param::emission_color),
];

/// UsdPreviewSurface input -> OpenPBR parameter (for texture bindings).
const PREVIEW_SURFACE_INPUTS: &[(&str, Param)] = &[
    ("diffuseColor", Param::base_color),
    ("metallic", Param::base_metalness),
    ("roughness", Param::specular_roughness),
    ("emissiveColor", Param::emission_color),
    ("clearcoat", Param::coat_weight),
    ("clearcoatRoughness", Param::coat_roughness),
    ("opacity", Param::geometry_opacity),
];

/// Any USD value → [f32; 4] (floats broadcast, vec2 → xy, color3/vec3 → xyz1).
fn to_nv(v: Value) -> Option<Nv> {
    match v {
        Value::Float(f) => Some([f; 4]),
        Value::Double(d) => Some([d as f32; 4]),
        Value::Int(i) => Some([i as f32; 4]),
        Value::Bool(b) => Some([if b { 1.0 } else { 0.0 }; 4]),
        Value::Vec2f(p) => Some([p.x, p.y, 0.0, 0.0]),
        Value::Vec3f(p) => Some([p.x, p.y, p.z, 1.0]),
        Value::Vec3d(p) => Some([p.x as f32, p.y as f32, p.z as f32, 1.0]),
        Value::Vec4f(p) => Some([p.x, p.y, p.z, p.w]),
        other => match other.coerce_to_kind(ValueKind::Vec3f) {
            Ok(Value::Vec3f(p)) => Some([p.x, p.y, p.z, 1.0]),
            Ok(_) => None,
            Err(_) => None,
        },
    }
}

fn vec2_array(v: Value) -> Option<Vec<[f32; 2]>> {
    match v {
        Value::Vec2fVec(a) => Some(a.iter().map(|p| [p.x, p.y]).collect()),
        other => match other.coerce_to_kind(ValueKind::Vec2fVec) {
            Ok(Value::Vec2fVec(a)) => Some(a.iter().map(|p| [p.x, p.y]).collect()),
            _ => None,
        },
    }
}

fn type_of(prim: &Prim) -> String {
    prim.type_name().ok().flatten().map(|t| t.as_str().to_string()).unwrap_or_default()
}

fn binding(prim: &Prim) -> Option<String> {
    for rel in ["material:binding", "material:binding:full", "material:binding:preview"] {
        if let Ok(targets) = prim.relationship(rel).targets() {
            if let Some(t) = targets.first() {
                return Some(t.to_string());
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Value helpers (sdf::Value -> plain Rust)
// ---------------------------------------------------------------------------

fn tok(v: &Value) -> Option<String> {
    match v {
        Value::Token(t) => Some(t.as_str().to_string()),
        Value::String(s) => Some(s.clone()),
        _ => None,
    }
}

fn scalar(v: Value) -> Option<f64> {
    match v {
        Value::Float(f) => Some(f as f64),
        Value::Double(d) => Some(d),
        Value::Int(i) => Some(i as f64),
        Value::Int64(i) => Some(i as f64),
        Value::Uint(u) => Some(u as f64),
        Value::Bool(b) => Some(if b { 1.0 } else { 0.0 }),
        Value::Vec4f(p) => Some(p.x as f64),
        other => match other.coerce_to_kind(ValueKind::Double) {
            Ok(Value::Double(d)) => Some(d),
            _ => None,
        },
    }
}

fn vec3(v: Value) -> Option<[f32; 3]> {
    match v {
        Value::Vec3f(p) => Some([p.x, p.y, p.z]),
        Value::Vec3d(p) => Some([p.x as f32, p.y as f32, p.z as f32]),
        Value::Vec4f(p) => Some([p.x, p.y, p.z]),
        Value::Float(f) => Some([f; 3]),
        other => match other.coerce_to_kind(ValueKind::Vec3f) {
            Ok(Value::Vec3f(p)) => Some([p.x, p.y, p.z]),
            _ => None,
        },
    }
}

fn vec3_array(v: Value) -> Option<Vec<[f32; 3]>> {
    match v {
        Value::Vec3fVec(a) => Some(a.iter().map(|p| [p.x, p.y, p.z]).collect()),
        Value::Vec3dVec(a) => Some(a.iter().map(|p| [p.x as f32, p.y as f32, p.z as f32]).collect()),
        other => match other.coerce_to_kind(ValueKind::Vec3fVec) {
            Ok(Value::Vec3fVec(a)) => Some(a.iter().map(|p| [p.x, p.y, p.z]).collect()),
            _ => None,
        },
    }
}

fn int_array(v: Value) -> Option<Vec<i64>> {
    match v {
        Value::IntVec(a) => Some(a.into_iter().map(i64::from).collect()),
        Value::Int64Vec(a) => Some(a),
        Value::UintVec(a) => Some(a.into_iter().map(i64::from).collect()),
        Value::Uint64Vec(a) => Some(a.into_iter().map(|x| x as i64).collect()),
        _ => None,
    }
}

fn float_array(v: Value) -> Option<Vec<f32>> {
    match v {
        Value::FloatVec(a) => Some(a),
        Value::DoubleVec(a) => Some(a.into_iter().map(|x| x as f32).collect()),
        other => match other.coerce_to_kind(ValueKind::FloatVec) {
            Ok(Value::FloatVec(a)) => Some(a),
            _ => None,
        },
    }
}

/// gf matrices are row-major with row vectors; nalgebra here uses column vectors.
fn gf_to_col(m: gf::Matrix4d) -> M4 {
    M4::from_row_slice(&m.0).transpose()
}

fn quat_matrix(v: Value) -> Option<M4> {
    let v = match v {
        Value::Quatf(_) => v,
        other => other.coerce_to_kind(ValueKind::Quatf).ok()?,
    };
    match v {
        Value::Quatf(q) => Some(gf_to_col(gf::Matrix4d::from_quat(q))),
        _ => None,
    }
}

fn quat_matrices(v: Value) -> Option<Vec<M4>> {
    let v = match v {
        Value::QuatfVec(_) => v,
        other => other.coerce_to_kind(ValueKind::QuatfVec).ok()?,
    };
    match v {
        Value::QuatfVec(qs) => Some(qs.into_iter().map(|q| gf_to_col(gf::Matrix4d::from_quat(q))).collect()),
        _ => None,
    }
}

fn rot_axis(axis: char, deg: f64) -> M4 {
    let a = match axis {
        'X' => Vector3::x_axis(),
        'Y' => Vector3::y_axis(),
        _ => Vector3::z_axis(),
    };
    Rotation3::from_axis_angle(&a, deg.to_radians()).to_homogeneous()
}

fn op_matrix(kind: &str, v: Value) -> Option<M4> {
    let t = |x: f64, y: f64, z: f64| M4::new_translation(&Vector3::new(x, y, z));
    let s = |x: f64, y: f64, z: f64| M4::new_nonuniform_scaling(&Vector3::new(x, y, z));
    Some(match kind {
        "translate" => {
            let p = vec3_f64(v)?;
            t(p[0], p[1], p[2])
        }
        "translateX" => t(scalar(v)?, 0.0, 0.0),
        "translateY" => t(0.0, scalar(v)?, 0.0),
        "translateZ" => t(0.0, 0.0, scalar(v)?),
        "scale" => {
            let p = vec3_f64(v)?;
            s(p[0], p[1], p[2])
        }
        "scaleX" => s(scalar(v)?, 1.0, 1.0),
        "scaleY" => s(1.0, scalar(v)?, 1.0),
        "scaleZ" => s(1.0, 1.0, scalar(v)?),
        "rotateX" => rot_axis('X', scalar(v)?),
        "rotateY" => rot_axis('Y', scalar(v)?),
        "rotateZ" => rot_axis('Z', scalar(v)?),
        k if k.len() == 9 && k.starts_with("rotate") => {
            // rotateXYZ etc.: first letter is applied first
            let a = vec3_f64(v)?;
            let mut r = M4::identity();
            for ch in k[6..].chars() {
                let ang = match ch {
                    'X' => a[0],
                    'Y' => a[1],
                    _ => a[2],
                };
                r = rot_axis(ch, ang) * r;
            }
            r
        }
        "orient" => quat_matrix(v)?,
        "transform" => match v {
            Value::Matrix4d(m) => gf_to_col(m),
            _ => return None,
        },
        _ => return None,
    })
}

fn vec3_f64(v: Value) -> Option<[f64; 3]> {
    match v {
        Value::Vec3d(p) => Some([p.x, p.y, p.z]),
        other => vec3(other).map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]),
    }
}

// ---------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------

/// Column-convention 4×4 → row-major 3×4 (the top three rows).
fn to_rows(m: &M4) -> [f32; 12] {
    std::array::from_fn(|i| m[(i / 4, i % 4)] as f32)
}

fn from_rows(r: &[f32; 12]) -> M4 {
    M4::new(
        r[0] as f64, r[1] as f64, r[2] as f64, r[3] as f64,
        r[4] as f64, r[5] as f64, r[6] as f64, r[7] as f64,
        r[8] as f64, r[9] as f64, r[10] as f64, r[11] as f64,
        0.0, 0.0, 0.0, 1.0,
    )
}

fn xf_point(m: &M4, p: [f32; 3]) -> P3 {
    let v = m * Vector4::new(p[0] as f64, p[1] as f64, p[2] as f64, 1.0);
    let w = if v.w.abs() > 1e-12 { v.w } else { 1.0 };
    P3::new((v.x / w) as f32, (v.y / w) as f32, (v.z / w) as f32)
}

fn normal_matrix(m: &M4) -> Matrix3<f64> {
    let m3: Matrix3<f64> = m.fixed_view::<3, 3>(0, 0).into_owned();
    m3.try_inverse().map(|i| i.transpose()).unwrap_or(m3)
}

fn xf_normal(nm: &Matrix3<f64>, n: V3) -> V3 {
    let v = nm * Vector3::new(n.x as f64, n.y as f64, n.z as f64);
    V3::new(v.x as f32, v.y as f32, v.z as f32)
}

fn transform_geom(g: &Geom, m: &M4, nm: &Matrix3<f64>) -> Option<Geom> {
    match g {
        Geom::Triangle { a, e1, e2, vn, uv, .. } => {
            let b = a + e1;
            let c = a + e2;
            let vn = vn.map(|ns| ns.map(|n| xf_normal(nm, n)));
            Geom::triangle_uv(xf_point(m, [a.x, a.y, a.z]), xf_point(m, [b.x, b.y, b.z]), xf_point(m, [c.x, c.y, c.z]), vn, *uv)
        }
        Geom::Sphere { center, radius } => {
            // Non-uniform scale is approximated by the average (cube-root) scale
            let s = m.fixed_view::<3, 3>(0, 0).determinant().abs().cbrt() as f32;
            Some(Geom::Sphere { center: xf_point(m, [center.x, center.y, center.z]), radius: radius * s })
        }
    }
}

fn vertex_normals(points: &[[f32; 3]], counts: &[i64], indices: &[i64]) -> Vec<V3> {
    let p = |i: i64| {
        let q = points[i as usize];
        V3::new(q[0], q[1], q[2])
    };
    let mut acc = vec![V3::zeros(); points.len()];
    let mut cursor = 0usize;
    for &c in counts {
        let c = c.max(0) as usize;
        if cursor + c > indices.len() {
            break;
        }
        for k in 1..c.saturating_sub(1) {
            let (i0, i1, i2) = (indices[cursor], indices[cursor + k], indices[cursor + k + 1]);
            if [i0, i1, i2].iter().any(|&i| i < 0 || i as usize >= points.len()) {
                continue;
            }
            let n = (p(i1) - p(i0)).cross(&(p(i2) - p(i0))); // area-weighted
            for i in [i0, i1, i2] {
                acc[i as usize] += n;
            }
        }
        cursor += c;
    }
    acc.into_iter().map(|n| if n.norm() > 0.0 { n.normalize() } else { V3::y() }).collect()
}

fn quad(out: &mut Vec<Geom>, a: P3, b: P3, c: P3, d: P3, n: Option<[V3; 4]>) {
    out.extend(Geom::triangle(a, b, c, n.map(|n| [n[0], n[1], n[2]])));
    out.extend(Geom::triangle(a, c, d, n.map(|n| [n[0], n[2], n[3]])));
}

fn cube(h: f32) -> Vec<Geom> {
    let c = |i: usize| {
        P3::new(if i & 1 != 0 { h } else { -h }, if i & 2 != 0 { h } else { -h }, if i & 4 != 0 { h } else { -h })
    };
    let faces = [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]];
    let mut out = Vec::with_capacity(12);
    for f in faces {
        quad(&mut out, c(f[0]), c(f[1]), c(f[2]), c(f[3]), None);
    }
    out
}

/// Surface of revolution around Z from (radius, z, normal_r, normal_z) samples.
fn revolve(profile: &[(f32, f32, f32, f32)], segs: usize) -> Vec<Geom> {
    let mut out = Vec::new();
    let tau = std::f32::consts::TAU;
    for i in 0..segs {
        let (s0, c0) = (i as f32 / segs as f32 * tau).sin_cos();
        let (s1, c1) = ((i + 1) as f32 / segs as f32 * tau).sin_cos();
        for w in profile.windows(2) {
            let (r0, z0, nr0, nz0) = w[0];
            let (r1, z1, nr1, nz1) = w[1];
            let p = |r: f32, z: f32, c: f32, s: f32| P3::new(r * c, r * s, z);
            let n = |nr: f32, nz: f32, c: f32, s: f32| V3::new(nr * c, nr * s, nz);
            quad(
                &mut out,
                p(r0, z0, c0, s0),
                p(r0, z0, c1, s1),
                p(r1, z1, c1, s1),
                p(r1, z1, c0, s0),
                Some([n(nr0, nz0, c0, s0), n(nr0, nz0, c1, s1), n(nr1, nz1, c1, s1), n(nr1, nz1, c0, s0)]),
            );
        }
    }
    out
}

fn disc(r: f32, z: f32, segs: usize) -> Vec<Geom> {
    let tau = std::f32::consts::TAU;
    (0..segs)
        .filter_map(|i| {
            let (s0, c0) = (i as f32 / segs as f32 * tau).sin_cos();
            let (s1, c1) = ((i + 1) as f32 / segs as f32 * tau).sin_cos();
            Geom::triangle(P3::new(0.0, 0.0, z), P3::new(r * c0, r * s0, z), P3::new(r * c1, r * s1, z), None)
        })
        .collect()
}

fn cylinder(r: f32, h: f32) -> Vec<Geom> {
    let mut v = revolve(&[(r, -h / 2.0, 1.0, 0.0), (r, h / 2.0, 1.0, 0.0)], 48);
    v.extend(disc(r, -h / 2.0, 48));
    v.extend(disc(r, h / 2.0, 48));
    v
}

fn cone(r: f32, h: f32) -> Vec<Geom> {
    let len = (r * r + h * h).sqrt().max(1e-6);
    let (nr, nz) = (h / len, r / len);
    let mut v = revolve(&[(r, -h / 2.0, nr, nz), (0.0, h / 2.0, nr, nz)], 48);
    v.extend(disc(r, -h / 2.0, 48));
    v
}

fn capsule(r: f32, h: f32) -> Vec<Geom> {
    let rings = 10;
    let mut prof = Vec::new();
    for i in 0..=rings {
        let phi = -std::f32::consts::FRAC_PI_2 + i as f32 / rings as f32 * std::f32::consts::FRAC_PI_2;
        prof.push((r * phi.cos(), -h / 2.0 + r * phi.sin(), phi.cos(), phi.sin()));
    }
    for i in 0..=rings {
        let phi = i as f32 / rings as f32 * std::f32::consts::FRAC_PI_2;
        prof.push((r * phi.cos(), h / 2.0 + r * phi.sin(), phi.cos(), phi.sin()));
    }
    revolve(&prof, 48)
}

fn plane(w: f32, l: f32) -> Vec<Geom> {
    let (x, y) = (w / 2.0, l / 2.0);
    let mut out = Vec::new();
    quad(&mut out, P3::new(-x, -y, 0.0), P3::new(x, -y, 0.0), P3::new(x, y, 0.0), P3::new(-x, y, 0.0), None);
    out
}