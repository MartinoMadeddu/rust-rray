//! Scene geometry, BVH construction and mesh loading.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bvh::aabb::{Aabb, Bounded};
use bvh::bounding_hierarchy::{BHShape, BoundingHierarchy};
use bvh::bvh::Bvh;
use nalgebra::{Matrix3, Point3, Vector3};
use rayon::prelude::*;

use crate::shading::network::ShadingNetwork;
use crate::shading::Material;

pub type P3 = Point3<f32>;
pub type V3 = Vector3<f32>;

// ---------------------------------------------------------------------------
// Primitives
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum Geom {
    Triangle {
        a: P3,
        e1: V3,
        e2: V3,
        /// Geometric (flat) normal
        n: V3,
        /// Optional per-vertex normals for smooth shading
        vn: Option<[V3; 3]>,
        /// Optional per-vertex texture coordinates
        uv: Option<[[f32; 2]; 3]>,
    },
    Sphere { center: P3, radius: f32 },
}

impl Geom {
    /// Returns None for degenerate (zero-area / NaN) triangles.
    pub fn triangle(a: P3, b: P3, c: P3, normals: Option<[V3; 3]>) -> Option<Geom> {
        Self::triangle_uv(a, b, c, normals, None)
    }

    /// Triangle with optional per-vertex normals and texture coordinates.
    pub fn triangle_uv(a: P3, b: P3, c: P3, normals: Option<[V3; 3]>, uvs: Option<[[f32; 2]; 3]>) -> Option<Geom> {
        let e1 = b - a;
        let e2 = c - a;
        let n = e1.cross(&e2);
        let len = n.norm();
        if !(len > 0.0) || !len.is_finite() {
            return None;
        }
        let vn = normals.and_then(|ns| {
            let ns = ns.map(|v| v.normalize());
            ns.iter()
                .all(|v| v.iter().all(|x| x.is_finite()))
                .then_some(ns)
        });
        let uv = uvs.filter(|t| t.iter().all(|p| p[0].is_finite() && p[1].is_finite()));
        Some(Geom::Triangle { a, e1, e2, n: n / len, vn, uv })
    }

    pub fn aabb(&self) -> Aabb<f32, 3> {
        let (min, max) = match self {
            Geom::Triangle { a, e1, e2, .. } => {
                let b = a + e1;
                let c = a + e2;
                (a.inf(&b).inf(&c), a.sup(&b).sup(&c))
            }
            Geom::Sphere { center, radius } => {
                let r = V3::repeat(*radius);
                (center - r, center + r)
            }
        };
        // Pad slightly so axis-aligned (flat) triangles don't get zero-thickness boxes.
        let pad = (max - min).max() * 1e-4 + 1e-6;
        Aabb::with_bounds(min - V3::repeat(pad), max + V3::repeat(pad))
    }
}

/// A primitive stored in the BVH.
#[derive(Clone, Debug)]
pub struct Shape {
    pub geom: Geom,
    /// Index into the per-render material table (one slot per scene object)
    pub material: u32,
    /// Cached bounding box (used by the BVH and for early-out in ordered traversal)
    pub aabb: Aabb<f32, 3>,
    node_index: usize,
}

impl Shape {
    pub fn new(geom: Geom, material: u32) -> Self {
        let aabb = geom.aabb();
        Self { geom, material, aabb, node_index: 0 }
    }

    /// Ray/primitive test. Returns (t, u, v). `d` must be normalized.
    ///
    /// Note: we don't use `bvh::ray::Ray::intersects_triangle` because it culls
    /// back faces, which makes meshes with inconsistent winding render with holes.
    #[inline]
    pub fn intersect(&self, o: &P3, d: &V3, t_max: f32) -> Option<(f32, f32, f32)> {
        match &self.geom {
            Geom::Triangle { a, e1, e2, .. } => {
                // Two-sided Möller–Trumbore
                let p = d.cross(e2);
                let det = e1.dot(&p);
                if det.abs() < 1e-20 {
                    return None;
                }
                let inv = 1.0 / det;
                let s = o - a;
                let u = s.dot(&p) * inv;
                if !(0.0..=1.0).contains(&u) {
                    return None;
                }
                let q = s.cross(e1);
                let v = d.dot(&q) * inv;
                if v < 0.0 || u + v > 1.0 {
                    return None;
                }
                let t = e2.dot(&q) * inv;
                (t > 0.0 && t < t_max).then_some((t, u, v))
            }
            Geom::Sphere { center, radius } => {
                let oc = o - center;
                let b = oc.dot(d);
                let c = oc.norm_squared() - radius * radius;
                let disc = b * b - c;
                if disc < 0.0 {
                    return None;
                }
                let sq = disc.sqrt();
                let mut t = -b - sq;
                if t <= 0.0 {
                    t = -b + sq;
                }
                (t > 0.0 && t < t_max).then_some((t, 0.0, 0.0))
            }
        }
    }

    /// Texture coordinates at a hit with barycentrics (u, v), plus the UV density
    /// (UV units per world unit) used to turn a ray-cone width into a UV footprint.
    #[inline]
    pub fn texcoord(&self, p: &P3, u: f32, v: f32) -> ([f32; 2], f32) {
        match &self.geom {
            Geom::Triangle { uv: Some([t0, t1, t2]), e1, e2, .. } => {
                let w = 1.0 - u - v;
                let st = [w * t0[0] + u * t1[0] + v * t2[0], w * t0[1] + u * t1[1] + v * t2[1]];
                let uv_area = ((t1[0] - t0[0]) * (t2[1] - t0[1]) - (t2[0] - t0[0]) * (t1[1] - t0[1])).abs();
                let world_area = e1.cross(e2).norm();
                let density = if world_area > 0.0 { (uv_area / world_area).sqrt() } else { 0.0 };
                (st, density)
            }
            Geom::Triangle { .. } => ([0.0, 0.0], 0.0),
            // Spherical (lat-long) mapping, v up
            Geom::Sphere { center, radius } => {
                let n = (p - center) / *radius;
                let st = [0.5 + n.z.atan2(n.x) / std::f32::consts::TAU, 0.5 + n.y.clamp(-1.0, 1.0).asin() / std::f32::consts::PI];
                (st, 1.0 / (4.44 * radius.max(1e-6)))
            }
        }
    }

    /// Geometric (true surface) normal at the hit point, not flipped.
    #[inline]
    pub fn geometric_normal(&self, p: &P3) -> V3 {
        match &self.geom {
            Geom::Triangle { n, .. } => *n,
            Geom::Sphere { center, radius } => (p - center) / *radius,
        }
    }

    /// Shading normal at hit point (not yet flipped toward the viewer).
    #[inline]
    pub fn normal(&self, p: &P3, u: f32, v: f32) -> V3 {
        match &self.geom {
            Geom::Triangle { n, vn, .. } => match vn {
                Some([n0, n1, n2]) => {
                    let s = n0 * (1.0 - u - v) + n1 * u + n2 * v;
                    let len = s.norm();
                    if len > 0.0 { s / len } else { *n }
                }
                None => *n,
            },
            Geom::Sphere { center, radius } => (p - center) / *radius,
        }
    }
}

impl Bounded<f32, 3> for Shape {
    fn aabb(&self) -> Aabb<f32, 3> {
        self.aabb
    }
}

impl BHShape<f32, 3> for Shape {
    fn set_bh_node_index(&mut self, index: usize) {
        self.node_index = index;
    }
    fn bh_node_index(&self) -> usize {
        self.node_index
    }
}

// ---------------------------------------------------------------------------
// Scene objects (UI-side) and the built scene (render-side)
// ---------------------------------------------------------------------------

/// A loaded geometry the user can toggle / restyle / remove.
pub struct SceneObject {
    pub id: u32,
    pub name: String,
    pub geoms: Arc<Vec<Geom>>,
    pub material: Material,
    /// Texture / node network driving some of the material's parameters
    pub network: Option<Arc<ShadingNetwork>>,
    pub visible: bool,
    pub triangles: usize,
    pub spheres: usize,
}

impl SceneObject {
    pub fn new(id: u32, name: String, geoms: Vec<Geom>, material: Material) -> Self {
        let triangles = geoms.iter().filter(|g| matches!(g, Geom::Triangle { .. })).count();
        let spheres = geoms.len() - triangles;
        Self { id, name, geoms: Arc::new(geoms), material, network: None, visible: true, triangles, spheres }
    }

    pub fn summary(&self) -> String {
        match (self.triangles, self.spheres) {
            (t, 0) => format!("{} tris", fmt_count(t)),
            (0, s) => format!("{} spheres", fmt_count(s)),
            (t, s) => format!("{} tris, {} spheres", fmt_count(t), fmt_count(s)),
        }
    }
}

pub fn fmt_count(n: usize) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1e6)
    } else if n >= 10_000 {
        format!("{:.1}k", n as f64 / 1e3)
    } else {
        n.to_string()
    }
}

// ---------------------------------------------------------------------------
// Instancing: prototypes (BLAS) + instances + top-level BVH (TLAS)
// ---------------------------------------------------------------------------

/// Bottom-level acceleration structure: one prototype's geometry, stored once in
/// its local space. Each shape's `material` is the prototype-local *part* index;
/// instances map parts to scene material slots.
pub struct Blas {
    pub shapes: Vec<Shape>,
    pub bvh: Option<Bvh<f32, 3>>,
    pub bounds: Option<(P3, P3)>,
    /// Number of primitives in each part (for per-prim triangle counts)
    pub part_counts: Vec<usize>,
    pub triangles: usize,
    pub spheres: usize,
}

impl Blas {
    /// Build from parts (each part = the geometry of one prim/material pair).
    pub fn build(parts: Vec<Vec<Geom>>) -> Blas {
        let part_counts: Vec<usize> = parts.iter().map(Vec::len).collect();
        let mut shapes: Vec<Shape> = parts
            .into_iter()
            .enumerate()
            .flat_map(|(i, part)| part.into_iter().map(move |g| Shape::new(g, i as u32)))
            .collect();
        let bvh = (!shapes.is_empty()).then(|| Bvh::build_par(&mut shapes));
        let bounds = bounds_of(shapes.iter().map(|s| &s.aabb));
        let triangles = shapes.iter().filter(|s| matches!(s.geom, Geom::Triangle { .. })).count();
        let spheres = shapes.len() - triangles;
        Blas { shapes, bvh, bounds, part_counts, triangles, spheres }
    }

    /// (primitive bytes, BVH node bytes)
    pub fn memory(&self) -> (usize, usize) {
        (
            self.shapes.capacity() * std::mem::size_of::<Shape>(),
            self.bvh.as_ref().map_or(0, |b| b.nodes.capacity() * std::mem::size_of::<bvh::bvh::BvhNode<f32, 3>>()),
        )
    }
}

fn bounds_of<'a>(boxes: impl Iterator<Item = &'a Aabb<f32, 3>>) -> Option<(P3, P3)> {
    boxes.fold(None, |acc, b| match acc {
        None => Some((b.min, b.max)),
        Some((mn, mx)) => Some((mn.inf(&b.min), mx.sup(&b.max))),
    })
}

/// Affine transform: p' = m·p + t.
#[derive(Clone, Copy, Debug)]
pub struct Affine {
    pub m: Matrix3<f32>,
    pub t: V3,
}

impl Affine {
    /// From a row-major 3×4 matrix [m | t].
    pub fn from_rows(r: &[f32; 12]) -> Self {
        Self {
            m: Matrix3::new(r[0], r[1], r[2], r[4], r[5], r[6], r[8], r[9], r[10]),
            t: V3::new(r[3], r[7], r[11]),
        }
    }

    #[inline]
    pub fn point(&self, p: &P3) -> P3 {
        P3::from(self.m * p.coords + self.t)
    }

    #[inline]
    pub fn vector(&self, v: &V3) -> V3 {
        self.m * v
    }

    pub fn inverse(&self) -> Option<Affine> {
        let mi = self.m.try_inverse()?;
        Some(Affine { m: mi, t: -(mi * self.t) })
    }
}

/// How the app describes an instance to the scene builder.
#[derive(Clone, Copy, Debug)]
pub struct InstanceDesc {
    /// Index into the prototype (BLAS) list
    pub blas: u32,
    /// Index into the material-map list (one map per distinct binding)
    pub map: u32,
    /// Object→world, row-major 3×4
    pub xform: [f32; 12],
}

/// Everything needed to add instanced geometry to a scene build.
pub struct InstancingInput {
    pub blas: Vec<Arc<Blas>>,
    pub instances: Arc<Vec<InstanceDesc>>,
    /// Per binding: part index → material index (app-side USD material table),
    /// or `u32::MAX` for hidden parts
    pub maps: Vec<Vec<u32>>,
}

/// One placed prototype in the top-level BVH.
pub struct Instance {
    pub blas: u32,
    pub map: u32,
    pub xf: Affine,
    pub inv: Affine,
    /// World-space bounds
    pub aabb: Aabb<f32, 3>,
    node_index: usize,
}

impl Bounded<f32, 3> for Instance {
    fn aabb(&self) -> Aabb<f32, 3> {
        self.aabb
    }
}

impl BHShape<f32, 3> for Instance {
    fn set_bh_node_index(&mut self, index: usize) {
        self.node_index = index;
    }
    fn bh_node_index(&self) -> usize {
        self.node_index
    }
}

/// Marks a hidden part in a material map.
pub const HIDDEN: u32 = u32::MAX;

/// Immutable, shareable (Arc) render scene: a two-level structure.
///
/// * flat geometry (OBJ/STL, demo, non-instanced USD) in one world-space BVH
/// * instanced geometry: prototypes (BLAS) placed by instances in a top-level BVH
pub struct Scene {
    pub shapes: Vec<Shape>,
    /// None when empty (bvh panics traversing an empty tree)
    pub bvh: Option<Bvh<f32, 3>>,
    pub bounds: Option<(P3, P3)>,
    /// Material slot -> SceneObject id (flat geometry); USD materials follow at `usd_slot_base`
    pub object_ids: Vec<u32>,
    pub triangles: usize,
    pub spheres: usize,
    pub node_count: usize,
    pub build_time: Duration,

    // ---- instancing ----
    pub blas: Vec<Arc<Blas>>,
    pub instances: Vec<Instance>,
    pub tlas: Option<Bvh<f32, 3>>,
    /// Per binding: part → material slot (already offset by `usd_slot_base`) or HIDDEN
    pub material_maps: Vec<Vec<u32>>,
    /// First material slot of the USD material table
    pub usd_slot_base: u32,
    /// Triangles as seen by rays (every instance counted)
    pub instanced_triangles: usize,
    /// Triangles actually stored (flat + each prototype once)
    pub unique_triangles: usize,
}

impl Scene {
    /// Approximate memory of the flat part: (primitives, BVH nodes).
    pub fn memory(&self) -> (usize, usize) {
        let shapes = self.shapes.capacity() * std::mem::size_of::<Shape>();
        let nodes = self.bvh.as_ref().map_or(0, |b| b.nodes.capacity() * std::mem::size_of::<bvh::bvh::BvhNode<f32, 3>>());
        (shapes, nodes)
    }

    /// Approximate memory of the instancing part: (prototype primitives, prototype + top-level
    /// BVH nodes, instance records).
    pub fn instancing_memory(&self) -> (usize, usize, usize) {
        let (mut geo, mut bvh) = (0, 0);
        for b in &self.blas {
            let (g, n) = b.memory();
            geo += g;
            bvh += n;
        }
        bvh += self.tlas.as_ref().map_or(0, |t| t.nodes.capacity() * std::mem::size_of::<bvh::bvh::BvhNode<f32, 3>>());
        let inst = self.instances.capacity() * std::mem::size_of::<Instance>()
            + self.material_maps.iter().map(|m| m.capacity() * 4).sum::<usize>();
        (geo, bvh, inst)
    }

    pub fn empty() -> Self {
        Self {
            shapes: Vec::new(),
            bvh: None,
            bounds: None,
            object_ids: Vec::new(),
            triangles: 0,
            spheres: 0,
            node_count: 0,
            build_time: Duration::ZERO,
            blas: Vec::new(),
            instances: Vec::new(),
            tlas: None,
            material_maps: Vec::new(),
            usd_slot_base: 0,
            instanced_triangles: 0,
            unique_triangles: 0,
        }
    }

    /// Build the flat BVH from objects and the top-level BVH from instances (both in parallel).
    /// Prototype BLASes are reused as-is: visibility changes only rebuild the cheap levels.
    pub fn build(parts: Vec<(u32, Arc<Vec<Geom>>)>, instancing: Option<InstancingInput>) -> Scene {
        let t0 = Instant::now();
        let object_ids: Vec<u32> = parts.iter().map(|(id, _)| *id).collect();

        let mut shapes: Vec<Shape> = parts
            .par_iter()
            .enumerate()
            .flat_map_iter(|(slot, (_, geoms))| geoms.iter().map(move |g| Shape::new(g.clone(), slot as u32)))
            .collect();
        // Parallel SAH build via the crate's rayon executor
        let bvh = (!shapes.is_empty()).then(|| Bvh::build_par(&mut shapes));
        let triangles = shapes.iter().filter(|s| matches!(s.geom, Geom::Triangle { .. })).count();
        let spheres = shapes.len() - triangles;
        let mut node_count = bvh.as_ref().map_or(0, |b| b.nodes.len());
        let mut bounds = bounds_of(shapes.iter().map(|s| &s.aabb));

        let usd_slot_base = object_ids.len() as u32;
        let mut scene = Scene { usd_slot_base, ..Scene::empty() };
        if let Some(input) = instancing {
            let maps: Vec<Vec<u32>> = input
                .maps
                .into_iter()
                .map(|m| m.into_iter().map(|x| if x == HIDDEN { HIDDEN } else { x + usd_slot_base }).collect())
                .collect();
            let blas = input.blas;
            let mut instances: Vec<Instance> = input
                .instances
                .par_iter()
                .filter_map(|d| {
                    let b = blas.get(d.blas as usize)?;
                    let (mn, mx) = b.bounds?;
                    let map = maps.get(d.map as usize)?;
                    if map.iter().all(|&x| x == HIDDEN) {
                        return None; // fully hidden: not in the TLAS at all
                    }
                    let xf = Affine::from_rows(&d.xform);
                    let inv = xf.inverse()?;
                    let mut wmin = P3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY);
                    let mut wmax = P3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
                    for k in 0..8 {
                        let c = P3::new(
                            if k & 1 != 0 { mx.x } else { mn.x },
                            if k & 2 != 0 { mx.y } else { mn.y },
                            if k & 4 != 0 { mx.z } else { mn.z },
                        );
                        let w = xf.point(&c);
                        wmin = wmin.inf(&w);
                        wmax = wmax.sup(&w);
                    }
                    Some(Instance { blas: d.blas, map: d.map, xf, inv, aabb: Aabb::with_bounds(wmin, wmax), node_index: 0 })
                })
                .collect();
            let tlas = (!instances.is_empty()).then(|| Bvh::build_par(&mut instances));
            node_count += tlas.as_ref().map_or(0, |t| t.nodes.len());
            if let Some(ib) = bounds_of(instances.iter().map(|i| &i.aabb)) {
                bounds = Some(match bounds {
                    None => ib,
                    Some((mn, mx)) => (mn.inf(&ib.0), mx.sup(&ib.1)),
                });
            }
            scene.instanced_triangles = instances.iter().map(|i| blas[i.blas as usize].triangles).sum();
            scene.unique_triangles = blas.iter().map(|b| b.triangles).sum();
            scene.blas = blas;
            scene.instances = instances;
            scene.tlas = tlas;
            scene.material_maps = maps;
        }
        scene.unique_triangles += triangles;
        Scene { shapes, bvh, bounds, object_ids, triangles, spheres, node_count, build_time: t0.elapsed(), ..scene }
    }
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

pub struct LoadedMesh {
    pub name: String,
    pub geoms: Vec<Geom>,
    pub color: Option<[f32; 3]>,
}

fn up_p(x: f32, y: f32, z: f32, z_up: bool) -> P3 {
    if z_up { P3::new(x, z, -y) } else { P3::new(x, y, z) }
}

fn up_v(x: f32, y: f32, z: f32, z_up: bool) -> V3 {
    if z_up { V3::new(x, z, -y) } else { V3::new(x, y, z) }
}

pub fn load_mesh(path: &Path, z_up: bool) -> Result<LoadedMesh, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    let name = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "mesh".into());

    let (geoms, color) = match ext.as_str() {
        "obj" => load_obj(path, z_up)?,
        "stl" => (load_stl(path, z_up)?, None),
        other => return Err(format!("Unsupported file type: .{other} (use .obj or .stl)")),
    };
    if geoms.is_empty() {
        return Err(format!("{name}: no triangles found"));
    }
    Ok(LoadedMesh { name, geoms, color })
}

fn load_obj(path: &Path, z_up: bool) -> Result<(Vec<Geom>, Option<[f32; 3]>), String> {
    let (models, materials) = tobj::load_obj(path, &tobj::GPU_LOAD_OPTIONS)
        .map_err(|e| format!("OBJ load failed: {e}"))?;
    let color = materials.ok().and_then(|m| m.iter().find_map(|m| m.diffuse));

    let mut geoms = Vec::new();
    for model in &models {
        let mesh = &model.mesh;
        let pos = |i: u32| {
            let i = i as usize * 3;
            up_p(mesh.positions[i], mesh.positions[i + 1], mesh.positions[i + 2], z_up)
        };
        let has_normals = !mesh.normals.is_empty() && mesh.normals.len() == mesh.positions.len();
        let has_uvs = !mesh.texcoords.is_empty() && mesh.texcoords.len() / 2 == mesh.positions.len() / 3;
        let uv = |i: u32| {
            let i = i as usize * 2;
            [mesh.texcoords[i], mesh.texcoords[i + 1]]
        };
        let nrm = |i: u32| {
            let i = i as usize * 3;
            up_v(mesh.normals[i], mesh.normals[i + 1], mesh.normals[i + 2], z_up)
        };
        geoms.reserve(mesh.indices.len() / 3);
        for tri in mesh.indices.chunks_exact(3) {
            let normals = has_normals.then(|| [nrm(tri[0]), nrm(tri[1]), nrm(tri[2])]);
            let uvs = has_uvs.then(|| [uv(tri[0]), uv(tri[1]), uv(tri[2])]);
            if let Some(g) = Geom::triangle_uv(pos(tri[0]), pos(tri[1]), pos(tri[2]), normals, uvs) {
                geoms.push(g);
            }
        }
    }
    Ok((geoms, color))
}

fn load_stl(path: &Path, z_up: bool) -> Result<Vec<Geom>, String> {
    let file = File::open(path).map_err(|e| format!("Can't open file: {e}"))?;
    let mut reader = BufReader::new(file);
    let mesh = stl_io::read_stl(&mut reader).map_err(|e| format!("STL load failed: {e}"))?;
    let v = |i: usize| {
        let p = &mesh.vertices[i];
        up_p(p[0], p[1], p[2], z_up)
    };
    Ok(mesh
        .faces
        .iter()
        .filter_map(|f| Geom::triangle(v(f.vertices[0]), v(f.vertices[1]), v(f.vertices[2]), None))
        .collect())
}

// ---------------------------------------------------------------------------
// Demo scene
// ---------------------------------------------------------------------------

pub fn demo_objects() -> Vec<(String, Vec<Geom>, Material)> {
    let mut out = Vec::new();

    // Smooth-shaded torus mesh
    let (big_r, small_r) = (1.0f32, 0.38f32);
    let (nu, nv) = (128usize, 48usize);
    let point = |i: usize, j: usize| {
        let u = i as f32 / nu as f32 * std::f32::consts::TAU;
        let v = j as f32 / nv as f32 * std::f32::consts::TAU;
        let (su, cu) = u.sin_cos();
        let (sv, cv) = v.sin_cos();
        let p = P3::new((big_r + small_r * cv) * cu, small_r * sv + small_r, (big_r + small_r * cv) * su);
        let n = V3::new(cv * cu, sv, cv * su);
        (p, n)
    };
    let mut torus = Vec::with_capacity(nu * nv * 2);
    for i in 0..nu {
        for j in 0..nv {
            let (p00, n00) = point(i, j);
            let (p10, n10) = point(i + 1, j);
            let (p01, n01) = point(i, j + 1);
            let (p11, n11) = point(i + 1, j + 1);
            let t = |a: usize, b: usize| [a as f32 / nu as f32 * 4.0, b as f32 / nv as f32];
            let (t00, t10, t01, t11) = (t(i, j), t(i + 1, j), t(i, j + 1), t(i + 1, j + 1));
            torus.extend(Geom::triangle_uv(p00, p10, p11, Some([n00, n10, n11]), Some([t00, t10, t11])));
            torus.extend(Geom::triangle_uv(p00, p11, p01, Some([n00, n11, n01]), Some([t00, t11, t01])));
        }
    }
    out.push((
        "Torus".to_string(),
        torus,
        // Car paint: metallic-flecked blue base under a clear coat
        Material { base_metalness: 0.4, coat_weight: 1.0, coat_roughness: 0.03, ..Material::dielectric([0.05, 0.14, 0.5], 0.35) },
    ));

    out.push((
        "Chrome sphere".to_string(),
        vec![Geom::Sphere { center: P3::new(-2.8, 1.0, -0.4), radius: 1.0 }],
        Material::metal([0.55, 0.556, 0.554], [0.9, 0.9, 0.9], 0.0),
    ));
    out.push((
        "Red sphere".to_string(),
        vec![Geom::Sphere { center: P3::new(2.7, 0.8, 0.3), radius: 0.8 }],
        Material::dielectric([0.7, 0.06, 0.05], 0.3),
    ));
    out.push((
        "Gold sphere".to_string(),
        vec![Geom::Sphere { center: P3::new(0.2, 0.6, 2.4), radius: 0.6 }],
        Material::metal([0.944, 0.776, 0.373], [0.998, 0.981, 0.751], 0.25),
    ));

    // A field of small spheres to give the BVH something to chew on
    let mut seed = 0x1234_5678u32;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    let mut field = Vec::new();
    for _ in 0..400 {
        let ang = rnd() * std::f32::consts::TAU;
        let dist = 4.0 + rnd() * 4.0;
        let r = 0.08 + rnd() * 0.18;
        field.push(Geom::Sphere { center: P3::new(ang.cos() * dist, r, ang.sin() * dist), radius: r });
    }
    out.push((
        "Sphere field".to_string(),
        field,
        Material::matte([0.85, 0.8, 0.7]),
    ));

    out.push((
        "Glass sphere".to_string(),
        vec![Geom::Sphere { center: P3::new(-1.3, 0.55, 2.3), radius: 0.55 }],
        Material::glass([0.55, 0.85, 1.0], 0.6, 0.0),
    ));

    out
}