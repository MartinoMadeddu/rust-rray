//! Scene geometry, BVH construction and mesh loading.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bvh::aabb::{Aabb, Bounded};
use bvh::bounding_hierarchy::BHShape;
use nalgebra::{Matrix3, Point3, Vector3};
use rayon::prelude::*;

use crate::curves::CurveSeg;
use crate::rt::FlatBvh;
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

// ---------------------------------------------------------------------------
// Indexed geometry
// ---------------------------------------------------------------------------

/// Indexed geometry of one *part* (one prim + material) before it goes into a BLAS.
/// Normals / UVs are per vertex; empty = not present (faceted / no UVs).
#[derive(Default, Clone, Debug)]
pub struct Part {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub tris: Vec<[u32; 3]>,
    /// Analytic spheres: center xyz, radius
    pub spheres: Vec<[f32; 4]>,
    /// Cubic Bézier curve segments (hair, fur, grass)
    pub curves: Vec<CurveSeg>,
}

impl Part {
    pub fn primitive_count(&self) -> usize {
        self.tris.len() + self.spheres.len() + self.curves.len()
    }

    pub fn is_empty(&self) -> bool {
        self.primitive_count() == 0
    }

    /// Append another part (indices re-based). If only one side has normals/UVs,
    /// the other is padded with zeros (zero normal = fall back to faceted).
    pub fn append(&mut self, mut o: Part) {
        let base = self.positions.len() as u32;
        let (n_self, n_other) = (self.positions.len(), o.positions.len());
        if !o.normals.is_empty() && self.normals.is_empty() {
            self.normals.resize(n_self, [0.0; 3]);
        }
        if !self.normals.is_empty() && o.normals.is_empty() {
            o.normals.resize(n_other, [0.0; 3]);
        }
        if !o.uvs.is_empty() && self.uvs.is_empty() {
            self.uvs.resize(n_self, [0.0; 2]);
        }
        if !self.uvs.is_empty() && o.uvs.is_empty() {
            o.uvs.resize(n_other, [0.0; 2]);
        }
        self.positions.extend(o.positions);
        self.normals.extend(o.normals);
        self.uvs.extend(o.uvs);
        self.tris.extend(o.tris.into_iter().map(|t| t.map(|i| i + base)));
        self.spheres.extend(o.spheres);
        self.curves.extend(o.curves);
    }

    /// Convert expanded per-triangle geometry (tessellated gprims, OBJ/STL, demo)
    /// into an indexed part, sharing identical vertices.
    pub fn from_geoms(geoms: &[Geom]) -> Part {
        let with_n = geoms.iter().any(|g| matches!(g, Geom::Triangle { vn: Some(_), .. }));
        let with_uv = geoms.iter().any(|g| matches!(g, Geom::Triangle { uv: Some(_), .. }));
        let mut b = PartBuilder::new(with_n, with_uv);
        for g in geoms {
            match g {
                Geom::Triangle { a, e1, e2, vn, uv, .. } => {
                    let ps = [*a, a + e1, a + e2];
                    let idx: [u32; 3] = std::array::from_fn(|k| {
                        let n = vn.map_or([0.0; 3], |ns| [ns[k].x, ns[k].y, ns[k].z]);
                        let t = uv.map_or([0.0; 2], |ts| ts[k]);
                        b.vertex([ps[k].x, ps[k].y, ps[k].z], n, t)
                    });
                    b.triangle(idx);
                }
                Geom::Sphere { center, radius } => b.sphere([center.x, center.y, center.z], *radius),
            }
        }
        b.finish()
    }
}

/// Builds a [`Part`], de-duplicating vertices by (position, normal, UV) bits,
/// so face-varying data only splits vertices along real seams.
pub struct PartBuilder {
    part: Part,
    map: std::collections::HashMap<[u32; 8], u32>,
    with_normals: bool,
    with_uvs: bool,
}

impl PartBuilder {
    pub fn new(with_normals: bool, with_uvs: bool) -> Self {
        Self { part: Part::default(), map: std::collections::HashMap::new(), with_normals, with_uvs }
    }

    pub fn vertex(&mut self, p: [f32; 3], n: [f32; 3], uv: [f32; 2]) -> u32 {
        let n = if self.with_normals { n } else { [0.0; 3] };
        let uv = if self.with_uvs { uv } else { [0.0; 2] };
        let key = [
            p[0].to_bits(),
            p[1].to_bits(),
            p[2].to_bits(),
            n[0].to_bits(),
            n[1].to_bits(),
            n[2].to_bits(),
            uv[0].to_bits(),
            uv[1].to_bits(),
        ];
        let part = &mut self.part;
        let (wn, wu) = (self.with_normals, self.with_uvs);
        *self.map.entry(key).or_insert_with(|| {
            part.positions.push(p);
            if wn {
                part.normals.push(n);
            }
            if wu {
                part.uvs.push(uv);
            }
            (part.positions.len() - 1) as u32
        })
    }

    /// Add a triangle; degenerate (zero-area / non-finite) ones are dropped.
    pub fn triangle(&mut self, t: [u32; 3]) {
        let p = |i: u32| V3::from(self.part.positions[i as usize]);
        let (a, b, c) = (p(t[0]), p(t[1]), p(t[2]));
        let area = (b - a).cross(&(c - a)).norm();
        if area > 0.0 && area.is_finite() {
            self.part.tris.push(t);
        }
    }

    pub fn sphere(&mut self, c: [f32; 3], r: f32) {
        if r > 0.0 && r.is_finite() {
            self.part.spheres.push([c[0], c[1], c[2], r]);
        }
    }

    pub fn finish(mut self) -> Part {
        self.part.positions.shrink_to_fit();
        self.part.normals.shrink_to_fit();
        self.part.uvs.shrink_to_fit();
        self.part.tris.shrink_to_fit();
        self.part
    }
}

/// 16-byte primitive record. Triangle: three vertex indices. Sphere: `v[0] == SPHERE`,
/// `v[1]` = sphere index. `part` = prototype-local part (→ material via the instance map).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Prim {
    pub v: [u32; 3],
    pub part: u32,
}

const SPHERE: u32 = u32::MAX;
/// Curve primitive: `v[1]` = curve segment index
const CURVE: u32 = u32::MAX - 1;

/// Temporary BVH build record.
struct BuildRef {
    prim: Prim,
    aabb: Aabb<f32, 3>,
    node_index: usize,
}

impl Bounded<f32, 3> for BuildRef {
    fn aabb(&self) -> Aabb<f32, 3> {
        self.aabb
    }
}

impl BHShape<f32, 3> for BuildRef {
    fn set_bh_node_index(&mut self, index: usize) {
        self.node_index = index;
    }
    fn bh_node_index(&self) -> usize {
        self.node_index
    }
}

fn padded(min: P3, max: P3) -> Aabb<f32, 3> {
    // Pad slightly so axis-aligned (flat) triangles don't get zero-thickness boxes
    let pad = (max - min).max() * 1e-4 + 1e-6;
    Aabb::with_bounds(min - V3::repeat(pad), max + V3::repeat(pad))
}

/// Shading data at a hit, in the BLAS's local space.
pub struct Surface {
    pub n: V3,
    pub ng: V3,
    /// Surface / fibre tangent (curves: along the curve)
    pub tangent: V3,
    pub uv: [f32; 2],
    /// UV units per (local) length unit
    pub uv_density: f32,
}

/// Bottom-level acceleration structure: indexed geometry stored once in local
/// space plus its BVH. Used both for prototypes and (as identity instances) for
/// ordinary objects.
pub struct Blas {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub sphere_data: Vec<[f32; 4]>,
    pub curve_data: Vec<CurveSeg>,
    /// Primitives in BVH leaf order
    pub prims: Vec<Prim>,
    pub bvh: Option<FlatBvh>,
    pub bounds: Option<(P3, P3)>,
    /// Number of primitives in each part (for per-prim counts)
    pub part_counts: Vec<usize>,
    pub triangles: usize,
    pub spheres: usize,
    pub curves: usize,
}

impl Blas {
    /// Build from parts (each part = the geometry of one prim/material pair).
    pub fn build(parts: Vec<Part>) -> Blas {
        let with_n = parts.iter().any(|p| !p.normals.is_empty());
        let with_uv = parts.iter().any(|p| !p.uvs.is_empty());
        let part_counts: Vec<usize> = parts.iter().map(Part::primitive_count).collect();
        let (mut positions, mut normals, mut uvs, mut sphere_data) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut curve_data: Vec<CurveSeg> = Vec::new();
        let mut refs: Vec<BuildRef> = Vec::with_capacity(part_counts.iter().sum());
        for (pi, part) in parts.into_iter().enumerate() {
            let base = positions.len() as u32;
            let nv = part.positions.len();
            positions.extend_from_slice(&part.positions);
            if with_n {
                if part.normals.len() == nv {
                    normals.extend_from_slice(&part.normals);
                } else {
                    normals.resize(normals.len() + nv, [0.0; 3]);
                }
            }
            if with_uv {
                if part.uvs.len() == nv {
                    uvs.extend_from_slice(&part.uvs);
                } else {
                    uvs.resize(uvs.len() + nv, [0.0; 2]);
                }
            }
            for t in &part.tris {
                let v = t.map(|i| i + base);
                let p = |i: u32| P3::from(positions[i as usize]);
                let (a, b, c) = (p(v[0]), p(v[1]), p(v[2]));
                refs.push(BuildRef { prim: Prim { v, part: pi as u32 }, aabb: padded(a.inf(&b).inf(&c), a.sup(&b).sup(&c)), node_index: 0 });
            }
            for s in &part.spheres {
                let si = sphere_data.len() as u32;
                sphere_data.push(*s);
                let (c, r) = (P3::new(s[0], s[1], s[2]), V3::repeat(s[3]));
                refs.push(BuildRef { prim: Prim { v: [SPHERE, si, 0], part: pi as u32 }, aabb: padded(c - r, c + r), node_index: 0 });
            }
            for c in &part.curves {
                let ci = curve_data.len() as u32;
                curve_data.push(*c);
                let (mn, mx) = c.bounds();
                refs.push(BuildRef { prim: Prim { v: [CURVE, ci, 0], part: pi as u32 }, aabb: padded(mn, mx), node_index: 0 });
            }
        }
        let bounds = bounds_of(refs.iter().map(|r| &r.aabb));
        let bvh = FlatBvh::build(&mut refs);
        let prims: Vec<Prim> = refs.into_iter().map(|r| r.prim).collect();
        let spheres = sphere_data.len();
        let curves = curve_data.len();
        let triangles = prims.len() - spheres - curves;
        positions.shrink_to_fit();
        curve_data.shrink_to_fit();
        Blas { positions, normals, uvs, sphere_data, curve_data, prims, bvh, bounds, part_counts, triangles, spheres, curves }
    }

    #[inline(always)]
    fn pos(&self, i: u32) -> V3 {
        let p = self.positions[i as usize];
        V3::new(p[0], p[1], p[2])
    }

    /// Ray/primitive test on primitive `i` (leaf order). Returns (t, u, v). `d` normalized.
    #[inline]
    pub fn intersect(&self, i: u32, o: &P3, d: &V3, t_max: f32) -> Option<(f32, f32, f32)> {
        let pr = &self.prims[i as usize];
        if pr.v[0] == CURVE {
            return self.curve_data[pr.v[1] as usize].intersect(o, d, t_max);
        }
        if pr.v[0] == SPHERE {
            let s = self.sphere_data[pr.v[1] as usize];
            let oc = o.coords - V3::new(s[0], s[1], s[2]);
            let b = oc.dot(d);
            let c = oc.norm_squared() - s[3] * s[3];
            let disc = b * b - c;
            if disc < 0.0 {
                return None;
            }
            let sq = disc.sqrt();
            let mut t = -b - sq;
            if t <= 0.0 {
                t = -b + sq;
            }
            return (t > 0.0 && t < t_max).then_some((t, 0.0, 0.0));
        }
        // Two-sided Möller–Trumbore on indexed vertices
        let a = self.pos(pr.v[0]);
        let e1 = self.pos(pr.v[1]) - a;
        let e2 = self.pos(pr.v[2]) - a;
        let p = d.cross(&e2);
        let det = e1.dot(&p);
        if det.abs() < 1e-20 {
            return None;
        }
        let inv = 1.0 / det;
        let s = o.coords - a;
        let u = s.dot(&p) * inv;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let q = s.cross(&e1);
        let v = d.dot(&q) * inv;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = e2.dot(&q) * inv;
        (t > 0.0 && t < t_max).then_some((t, u, v))
    }

    /// Part index of primitive `i` (for material maps / visibility).
    #[inline(always)]
    pub fn part_of(&self, i: u32) -> u32 {
        self.prims[i as usize].part
    }

    /// Shading data at a hit on primitive `i` (only called for the final hit).
    /// `d` is the ray direction in this BLAS's space (curves face the ray).
    pub fn surface(&self, i: u32, p: &P3, u: f32, v: f32, d: &V3) -> Surface {
        let pr = &self.prims[i as usize];
        if pr.v[0] == CURVE {
            let c = &self.curve_data[pr.v[1] as usize];
            let (n, ng, tangent) = c.surface(u, v, d);
            // uv: along the curve (root → tip), across the fibre
            return Surface { n, ng, tangent, uv: [c.curve_u(u), v], uv_density: 0.0 };
        }
        if pr.v[0] == SPHERE {
            let s = self.sphere_data[pr.v[1] as usize];
            let n = (p.coords - V3::new(s[0], s[1], s[2])) / s[3];
            let uv = [0.5 + n.z.atan2(n.x) / std::f32::consts::TAU, 0.5 + n.y.clamp(-1.0, 1.0).asin() / std::f32::consts::PI];
            let tangent = V3::y().cross(&n);
            let tangent = if tangent.norm_squared() > 1e-12 { tangent.normalize() } else { V3::x() };
            return Surface { n, ng: n, tangent, uv, uv_density: 1.0 / (4.44 * s[3].max(1e-6)) };
        }
        let [i0, i1, i2] = pr.v;
        let a = self.pos(i0);
        let cross = (self.pos(i1) - a).cross(&(self.pos(i2) - a));
        let world_area = cross.norm();
        let ng = if world_area > 0.0 { cross / world_area } else { V3::y() };
        let w = 1.0 - u - v;
        let n = if self.normals.is_empty() {
            ng
        } else {
            let f = |k: u32| V3::from(self.normals[k as usize]);
            let s = f(i0) * w + f(i1) * u + f(i2) * v;
            let len = s.norm();
            if len > 1e-8 { s / len } else { ng }
        };
        let (uv, uv_density) = if self.uvs.is_empty() {
            ([0.0, 0.0], 0.0)
        } else {
            let (t0, t1, t2) = (self.uvs[i0 as usize], self.uvs[i1 as usize], self.uvs[i2 as usize]);
            let st = [w * t0[0] + u * t1[0] + v * t2[0], w * t0[1] + u * t1[1] + v * t2[1]];
            let uv_area = ((t1[0] - t0[0]) * (t2[1] - t0[1]) - (t2[0] - t0[0]) * (t1[1] - t0[1])).abs();
            (st, if world_area > 0.0 { (uv_area / world_area).sqrt() } else { 0.0 })
        };
        let e1 = self.pos(i1) - a;
        let tangent = if e1.norm_squared() > 0.0 { e1.normalize() } else { V3::x() };
        Surface { n, ng, tangent, uv, uv_density }
    }

    /// (geometry bytes, BVH node bytes)
    pub fn memory(&self) -> (usize, usize) {
        let geo = self.positions.capacity() * 12
            + self.normals.capacity() * 12
            + self.uvs.capacity() * 8
            + self.sphere_data.capacity() * 16
            + self.curve_data.capacity() * std::mem::size_of::<CurveSeg>()
            + self.prims.capacity() * std::mem::size_of::<Prim>();
        (geo, self.bvh.as_ref().map_or(0, FlatBvh::memory))
    }
}

fn bounds_of<'a>(boxes: impl Iterator<Item = &'a Aabb<f32, 3>>) -> Option<(P3, P3)> {
    boxes.fold(None, |acc, b| match acc {
        None => Some((b.min, b.max)),
        Some((mn, mx)) => Some((mn.inf(&b.min), mx.sup(&b.max))),
    })
}

// ---------------------------------------------------------------------------
// Scene objects (UI-side)
// ---------------------------------------------------------------------------

/// A loaded geometry the user can toggle / restyle / remove. Its BLAS is built
/// once (in a worker) and placed in the scene as an identity instance.
pub struct SceneObject {
    pub id: u32,
    pub name: String,
    pub blas: Arc<Blas>,
    pub material: Material,
    /// Texture / node network driving some of the material's parameters
    pub network: Option<Arc<ShadingNetwork>>,
    /// Object→world placement (row-major 3×4); None = geometry already in world space
    pub xform: Option<[f32; 12]>,
    pub visible: bool,
    pub triangles: usize,
    pub spheres: usize,
    pub curves: usize,
}

impl SceneObject {
    pub fn new(id: u32, name: String, blas: Arc<Blas>, material: Material) -> Self {
        let (triangles, spheres, curves) = (blas.triangles, blas.spheres, blas.curves);
        Self { id, name, blas, material, network: None, xform: None, visible: true, triangles, spheres, curves }
    }

    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        if self.triangles > 0 {
            parts.push(format!("{} tris", fmt_count(self.triangles)));
        }
        if self.spheres > 0 {
            parts.push(format!("{} spheres", fmt_count(self.spheres)));
        }
        if self.curves > 0 {
            parts.push(format!("{} curve segs", fmt_count(self.curves)));
        }
        if parts.is_empty() { "empty".into() } else { parts.join(", ") }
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
// Instances + top-level BVH
// ---------------------------------------------------------------------------

/// Affine transform: p' = m·p + t.
#[derive(Clone, Copy, Debug)]
pub struct Affine {
    pub m: Matrix3<f32>,
    pub t: V3,
}

impl Affine {
    pub fn identity() -> Affine {
        Affine { m: Matrix3::identity(), t: V3::zeros() }
    }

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

/// How the app describes a USD instance to the scene builder.
#[derive(Clone, Copy, Debug)]
pub struct InstanceDesc {
    /// Index into the prototype (BLAS) list
    pub blas: u32,
    /// Index into the material-map list (one map per distinct binding)
    pub map: u32,
    /// Object→world, row-major 3×4
    pub xform: [f32; 12],
}

/// USD instanced geometry for a scene build.
pub struct InstancingInput {
    pub blas: Vec<Arc<Blas>>,
    pub instances: Arc<Vec<InstanceDesc>>,
    /// Per binding: part index → material index (app-side USD material table),
    /// or `HIDDEN` for hidden parts
    pub maps: Vec<Vec<u32>>,
}

/// One placed BLAS in the top-level BVH.
pub struct Instance {
    pub blas: u32,
    pub map: u32,
    /// Identity transform (plain objects): rays are used as-is
    pub identity: bool,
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

/// World bounds of local bounds placed by a row-major 3×4 transform.
pub fn transform_bounds((mn, mx): (P3, P3), xform: &[f32; 12]) -> (P3, P3) {
    let xf = Affine::from_rows(xform);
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
    (wmin, wmax)
}

fn make_instance(blas: &[Arc<Blas>], maps: &[Vec<u32>], b: u32, map: u32, xf: Option<Affine>) -> Option<Instance> {
    let (mn, mx) = blas.get(b as usize)?.bounds?;
    if maps.get(map as usize)?.iter().all(|&x| x == HIDDEN) {
        return None; // fully hidden: not in the TLAS at all
    }
    let Some(xf) = xf else {
        return Some(Instance { blas: b, map, identity: true, xf: Affine::identity(), inv: Affine::identity(), aabb: Aabb::with_bounds(mn, mx), node_index: 0 });
    };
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
    Some(Instance { blas: b, map, identity: false, xf, inv, aabb: Aabb::with_bounds(wmin, wmax), node_index: 0 })
}

/// Immutable, shareable (Arc) render scene. Everything is an instance of a BLAS:
/// plain objects are identity instances, USD instances are transformed ones.
/// Rebuilding only touches the top-level BVH; BLASes are shared and reused.
pub struct Scene {
    pub bounds: Option<(P3, P3)>,
    /// Material slot -> SceneObject id; USD materials follow at `usd_slot_base`
    pub object_ids: Vec<u32>,
    /// Visible plain-object geometry
    pub triangles: usize,
    pub spheres: usize,
    /// Curve segments (plain objects + instanced, as seen by rays)
    pub curves: usize,
    /// All BVH nodes (every BLAS in the scene + top level)
    pub node_count: usize,
    pub build_time: Duration,

    pub blas: Vec<Arc<Blas>>,
    /// Instances, in top-level BVH leaf order
    pub instances: Vec<Instance>,
    pub tlas: Option<FlatBvh>,
    /// Per map: part → material slot or HIDDEN
    pub material_maps: Vec<Vec<u32>>,
    /// First material slot of the USD material table
    pub usd_slot_base: u32,
    /// USD instanced triangles as seen by rays (every instance counted)
    pub instanced_triangles: usize,
    /// Triangles actually stored for the scene (each BLAS once)
    pub unique_triangles: usize,
    /// Number of USD (non-identity) instances
    pub usd_instances: usize,
    /// Number of USD prototypes
    pub usd_prototypes: usize,
}

impl Scene {
    pub fn empty() -> Self {
        Self {
            bounds: None,
            object_ids: Vec::new(),
            triangles: 0,
            spheres: 0,
            curves: 0,
            node_count: 0,
            build_time: Duration::ZERO,
            blas: Vec::new(),
            instances: Vec::new(),
            tlas: None,
            material_maps: Vec::new(),
            usd_slot_base: 0,
            instanced_triangles: 0,
            unique_triangles: 0,
            usd_instances: 0,
            usd_prototypes: 0,
        }
    }

    /// (top-level BVH bytes, instance record + material map bytes)
    pub fn top_level_memory(&self) -> (usize, usize) {
        let tlas = self.tlas.as_ref().map_or(0, FlatBvh::memory);
        let inst = self.instances.capacity() * std::mem::size_of::<Instance>()
            + self.material_maps.iter().map(|m| m.capacity() * 4).sum::<usize>();
        (tlas, inst)
    }

    /// Build the top-level BVH over plain objects (identity instances) and USD instances.
    /// `objects`: (object id, BLAS, placement). Objects without a placement are
    /// identity instances (geometry already in world space).
    pub fn build(objects: Vec<(u32, Arc<Blas>, Option<[f32; 12]>)>, instancing: Option<InstancingInput>) -> Scene {
        let t0 = Instant::now();
        let object_ids: Vec<u32> = objects.iter().map(|(id, _, _)| *id).collect();
        let usd_slot_base = object_ids.len() as u32;
        let (triangles, spheres) = objects.iter().fold((0, 0), |(t, s), (_, b, _)| (t + b.triangles, s + b.spheres));
        let mut curves: usize = objects.iter().map(|(_, b, _)| b.curves).sum();

        // Plain objects: BLAS i, map i (every part → slot i), placed by their transform
        let mut blas: Vec<Arc<Blas>> = objects.iter().map(|(_, b, _)| b.clone()).collect();
        let mut maps: Vec<Vec<u32>> =
            objects.iter().enumerate().map(|(i, (_, b, _))| vec![i as u32; b.part_counts.len().max(1)]).collect();
        let mut instances: Vec<Instance> = objects
            .iter()
            .enumerate()
            .filter_map(|(i, (_, _, xf))| make_instance(&blas, &maps, i as u32, i as u32, xf.as_ref().map(Affine::from_rows)))
            .collect();
        drop(objects);

        let mut scene = Scene { usd_slot_base, ..Scene::empty() };
        if let Some(input) = instancing {
            let (bb, mb) = (blas.len() as u32, maps.len() as u32);
            scene.usd_prototypes = input.blas.len();
            blas.extend(input.blas);
            maps.extend(
                input
                    .maps
                    .into_iter()
                    .map(|m| m.into_iter().map(|x| if x == HIDDEN { HIDDEN } else { x + usd_slot_base }).collect()),
            );
            let usd: Vec<Instance> = input
                .instances
                .par_iter()
                .filter_map(|d| make_instance(&blas, &maps, d.blas + bb, d.map + mb, Some(Affine::from_rows(&d.xform))))
                .collect();
            scene.usd_instances = usd.len();
            scene.instanced_triangles = usd.iter().map(|i| blas[i.blas as usize].triangles).sum();
            curves += usd.iter().map(|i| blas[i.blas as usize].curves).sum::<usize>();
            instances.extend(usd);
        }

        let bounds = bounds_of(instances.iter().map(|i| &i.aabb));
        let tlas = FlatBvh::build(&mut instances);
        let mut seen = std::collections::HashSet::new();
        let (mut unique, mut nodes) = (0usize, tlas.as_ref().map_or(0, |t| t.nodes.len()));
        for b in &blas {
            if seen.insert(Arc::as_ptr(b)) {
                unique += b.triangles;
                nodes += b.bvh.as_ref().map_or(0, |t| t.nodes.len());
            }
        }
        Scene {
            bounds,
            object_ids,
            triangles,
            spheres,
            curves,
            node_count: nodes,
            build_time: t0.elapsed(),
            blas,
            instances,
            tlas,
            material_maps: maps,
            unique_triangles: unique,
            ..scene
        }
    }
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

pub struct LoadedMesh {
    pub name: String,
    /// Built in the loading worker, ready to be instanced
    pub blas: Arc<Blas>,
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
    let blas = Arc::new(Blas::build(vec![Part::from_geoms(&geoms)]));
    Ok(LoadedMesh { name, blas, color })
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