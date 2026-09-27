//! Bottom-level acceleration structures: indexed geometry stored once in local space plus its BVH.

use bvh::aabb::{Aabb, Bounded};
use bvh::bounding_hierarchy::BHShape;
use crate::accel::FlatBvh;
use super::curves::CurveSeg;
use super::{bounds_of, Part, P3, V3};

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
