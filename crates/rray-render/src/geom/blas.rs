//! Bottom-level acceleration structures: indexed geometry stored once in local space plus its BVH.

use rayon::prelude::*;

use crate::accel::{Aabb3, BuildStats, FlatBvh};
use super::curves::{eval_window2, pieces, window_to_bezier, Basis, BezierSeg, CurveSt};
use super::{Part, P3, V3};

/// 16-byte primitive record.
///
/// * triangle: three vertex indices
/// * sphere: `v[0] == SPHERE`, `v[1]` = sphere index
/// * curve piece: `v[0] = CURVE_BASE | piece << 4 | pieces`, `v[1]` = first vertex of the
///   segment's window in `curve_verts`, `v[2]` = curve index (for the curve parameter)
///
/// `part` = BLAS-local part (→ material via the instance map).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Prim {
    pub v: [u32; 3],
    pub part: u32,
}

const SPHERE: u32 = u32::MAX;
/// `v[0]` values in `[CURVE_BASE, SPHERE)` mark curve pieces (triangle meshes must
/// stay below ~4.29 billion vertices per BLAS)
const CURVE_BASE: u32 = 0xFFF0_0000;

/// Append generated records, moving the vectors when the destination is empty
/// (the common single-part case) so large groom BLASes aren't copied.
fn append(prims: &mut Vec<Prim>, boxes: &mut Vec<Aabb3>, p: Vec<Prim>, b: Vec<Aabb3>) {
    if prims.is_empty() {
        *prims = p;
        *boxes = b;
    } else {
        prims.extend(p);
        boxes.extend(b);
    }
}

#[inline]
fn pad3(min: P3, max: P3) -> Aabb3 {
    // Pad slightly so axis-aligned (flat) primitives don't get zero-thickness boxes
    let pad = (max - min).max() * 1e-4 + 1e-6;
    Aabb3 { min: [min.x - pad, min.y - pad, min.z - pad], max: [max.x + pad, max.y + pad, max.z + pad] }
}


/// Shading data at a hit, in the BLAS's local space.
#[derive(Clone, Copy, Debug)]
pub struct Surface {
    pub n: V3,
    pub ng: V3,
    /// Surface / fibre tangent (curves: along the curve). For UV-mapped triangles
    /// this is ∂P/∂u, the direction normal maps' x axis follows
    pub tangent: V3,
    /// ∂P/∂v for UV-mapped triangles (normal maps' y axis); otherwise n × tangent
    pub bitangent: V3,
    /// Unnormalized ∂P/∂u, ∂P/∂v of the UV parameterization (zero without UVs)
    pub dpdu: V3,
    pub dpdv: V3,
    /// ∂P and ∂N (unit smooth normal) with respect to the two barycentrics
    /// (triangle edges; vertex-normal differences). Zero for non-triangles:
    /// ray differentials fall back to the ray cone there
    pub dpdb: [V3; 2],
    pub dndb: [V3; 2],
    pub uv: [f32; 2],
    /// UV units per (local) length unit
    pub uv_density: f32,
    /// Hit on a curve (ribbon normals are shading constructs; skip normal fix-ups)
    pub curve: bool,
    /// From the hit on the flat triangle to the smooth surface its vertex
    /// normals imply (Hanika 2021, "Hacking the shadow terminator"): where
    /// rays leaving its front start, so a smooth-shaded low-poly mesh's
    /// shadow edge doesn't step along its faces. Zero without vertex normals.
    pub lift: V3,
    /// A triangle with vertex normals: light above its smooth normal counts,
    /// leaving from the lifted point (the shadow terminator)
    pub smooth: bool,
    /// Curves: how far along the whole curve, root 0 → tip 1, and the
    /// curve's index (`u32::MAX` off curves)
    pub strand_v: f32,
    pub strand: u32,
    /// Curves: Soft Bounces and Far Field set on the prim
    pub hair: crate::geom::HairPrim,
}

/// Bottom-level acceleration structure: indexed geometry stored once in local
/// space plus its BVH. Used both for prototypes and (as identity instances) for
/// ordinary objects.
/// A deforming BLAS's vertex data at shutter times after the first (motion blur):
/// `times` start with 0 (the BLAS's own `positions` / `normals`); `positions[k]` /
/// `normals[k]` belong to `times[k + 1]`; `curve_verts[k]` likewise, for curves
/// (empty when no curve moves). Spheres stay put.
pub struct BlasMotion {
    pub times: Vec<f32>,
    pub positions: Vec<Vec<[f32; 3]>>,
    pub normals: Vec<Vec<[f32; 3]>>,
    pub curve_verts: Vec<Vec<[f32; 4]>>,
}

pub struct Blas {
    pub positions: Vec<[f32; 3]>,
    /// Deformation keys (motion blur); `None` for static geometry
    pub motion: Option<BlasMotion>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub sphere_data: Vec<[f32; 4]>,
    /// Curve control vertices `[x, y, z, radius]` in each part's native basis
    pub curve_verts: Vec<[f32; 4]>,
    /// Per curve vertex ribbon normals (only if some part has them)
    pub curve_normals: Vec<[f32; 3]>,
    /// Per curve: (first vertex, segment count)
    pub curve_table: Vec<[u32; 2]>,
    /// Per part: curve basis, and whether its curves are oriented ribbons
    pub part_basis: Vec<Basis>,
    pub part_oriented: Vec<bool>,
    /// Authored curve UVs: per curve vertex (aligned with `curve_verts`) and per curve
    /// (aligned with `curve_table`); each only present if some part uses it
    pub curve_st_vertex: Vec<[f32; 2]>,
    pub curve_st_curve: Vec<[f32; 2]>,
    /// Per part: 0 = no authored st, 1 = per curve, 2 = per vertex
    pub part_st: Vec<u8>,
    /// Named primvars of the triangles (see [`Blas::primvar`])
    pub primvars: Vec<BlasPrimvar>,
    /// Per part: shadow opacity override (see `Part::shadow_opaque`)
    pub part_opaque: Vec<Option<bool>>,
    /// Per part: hair settings (see `Part::hair`)
    pub part_hair: Vec<crate::geom::HairPrim>,
    /// Primitives in BVH leaf order
    pub prims: Vec<Prim>,
    pub bvh: Option<FlatBvh>,
    pub bounds: Option<(P3, P3)>,
    /// Number of primitives in each part (for per-prim counts)
    pub part_counts: Vec<usize>,
    pub triangles: usize,
    pub spheres: usize,
    /// Curve segments (not counting BVH pieces)
    pub curves: usize,
    /// Build timings (ms): primitive generation, BVH
    pub gen_ms: f32,
    pub bvh_ms: f32,
    /// BVH builder profile
    pub bvh_stats: BuildStats,
    /// Oriented-box fitting (curve BLASes): time and oriented nodes
    pub obb_ms: f32,
    pub obb_nodes: usize,
}

/// How curve BLASes are bounded (`RRAY_CURVE_OBB`):
/// unset: whole segments as primitives, oriented boxes at the bottom of the tree;
/// `whole`: whole segments, axis-aligned boxes only;
/// `0`: segments split into up to 3 axis-aligned pieces (the previous scheme).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CurveBounds {
    Oriented,
    Whole,
    Pieces,
}

pub fn curve_bounds_mode() -> CurveBounds {
    static MODE: std::sync::OnceLock<CurveBounds> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("RRAY_CURVE_OBB").as_deref() {
        Ok("0") => CurveBounds::Pieces,
        Ok("whole") => CurveBounds::Whole,
        _ => CurveBounds::Oriented,
    })
}

/// Largest subtree (in primitives) that gets an oriented box (`RRAY_OBB_MAX_PRIMS`,
/// default 4, i.e. leaves): where strands are locally parallel and boxes are much
/// tighter. Measured on a 70 M-segment groom, leaves give the full render gain of
/// larger subtrees (16, 64) with fewer boxes and less fitting time.
fn obb_max_prims() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("RRAY_OBB_MAX_PRIMS").ok().and_then(|v| v.parse().ok()).unwrap_or(4))
}

/// A named primvar across a BLAS's parts.
#[derive(Clone, Debug)]
pub struct BlasPrimvar {
    pub name: String,
    pub dims: u8,
    /// `dims` floats per BLAS vertex (zeros where a part has no per-vertex values)
    pub vertex: Vec<f32>,
    /// Per part: how this primvar is defined there
    part: Vec<PartPv>,
}

#[derive(Clone, Copy, Debug)]
enum PartPv {
    Absent,
    Vertex,
    Constant([f32; 4]),
}

/// Primvar names served from the BLAS's own UVs / normals.
const UV_NAMES: [&str; 6] = ["st", "uv", "st0", "st_0", "UVMap", "map1"];

impl Blas {
    /// The primvar `name` at primitive `j` (barycentrics `bu`, `bv` = weights of
    /// vertices 1 and 2), as [f32; 4]: floats broadcast, vector2 → (x, y, 0, 0),
    /// vector3 → (x, y, z, 1). `None` if the primitive's part doesn't have it.
    /// UV-set names (`st`, `uv`, …) and `normals` / `N` fall back to the
    /// geometry's own UVs and normals. Triangles only.
    pub fn primvar(&self, name: &str, j: u32, bu: f32, bv: f32) -> Option<[f32; 4]> {
        let pr = self.prims.get(j as usize)?;
        if pr.v[0] >= CURVE_BASE {
            return None;
        }
        let w = [1.0 - bu - bv, bu, bv];
        if let Some(pv) = self.primvars.iter().find(|p| p.name == name) {
            return match pv.part.get(pr.part as usize).copied().unwrap_or(PartPv::Absent) {
                PartPv::Absent => None,
                PartPv::Constant(c) => Some(c),
                PartPv::Vertex => {
                    let d = pv.dims as usize;
                    let mut out = [0.0f32; 4];
                    for (k, &vi) in pr.v.iter().enumerate() {
                        for c in 0..d {
                            out[c] += w[k] * pv.vertex.get(vi as usize * d + c).copied().unwrap_or(0.0);
                        }
                    }
                    Some(match d {
                        1 => [out[0]; 4],
                        2 => [out[0], out[1], 0.0, 0.0],
                        3 => [out[0], out[1], out[2], 1.0],
                        _ => out,
                    })
                }
            };
        }
        let interp = |vals: &dyn Fn(u32) -> [f32; 3]| -> [f32; 3] {
            let (a, b, c) = (vals(pr.v[0]), vals(pr.v[1]), vals(pr.v[2]));
            std::array::from_fn(|i| w[0] * a[i] + w[1] * b[i] + w[2] * c[i])
        };
        if UV_NAMES.contains(&name) && !self.uvs.is_empty() {
            let t = interp(&|i| {
                let uv = self.uvs[i as usize];
                [uv[0], uv[1], 0.0]
            });
            return Some([t[0], t[1], 0.0, 0.0]);
        }
        if (name == "normals" || name == "N") && !self.normals.is_empty() {
            let n = interp(&|i| self.normals[i as usize]);
            return Some([n[0], n[1], n[2], 1.0]);
        }
        None
    }

    /// Build from parts (each part = the geometry of one prim/material pair).
    pub fn build(parts: Vec<Part>) -> Blas {
        let t_start = std::time::Instant::now();
        let part_opaque: Vec<Option<bool>> = parts.iter().map(|p| p.shadow_opaque).collect();
        let part_hair: Vec<crate::geom::HairPrim> = parts.iter().map(|p| p.hair).collect();
        // Primvars: the union of names over the parts (largest component count wins)
        let mut primvars: Vec<BlasPrimvar> = Vec::new();
        for p in parts.iter().flat_map(|p| p.primvars.iter()) {
            match primvars.iter_mut().find(|b| b.name == p.name) {
                Some(b) => b.dims = b.dims.max(p.dims),
                None => primvars.push(BlasPrimvar { name: p.name.clone(), dims: p.dims, vertex: Vec::new(), part: Vec::new() }),
            }
        }
        let with_n = parts.iter().any(|p| !p.normals.is_empty());
        let with_uv = parts.iter().any(|p| !p.uvs.is_empty());
        let with_cn = parts.iter().any(|p| !p.curve_normals.is_empty());
        let with_st_v = parts.iter().any(|p| matches!(p.curve_st, CurveSt::PerVertex(_)));
        let with_st_c = parts.iter().any(|p| matches!(p.curve_st, CurveSt::PerCurve(_)));
        let (mut curve_st_vertex, mut curve_st_curve, mut part_st) = (Vec::new(), Vec::new(), Vec::with_capacity(parts.len()));
        let part_counts: Vec<usize> = parts.iter().map(Part::primitive_count).collect();
        // Deformation: every part's keys on the first moving part's times
        let motion_times: Option<Vec<f32>> = parts.iter().find_map(|p| p.motion.as_ref().map(|m| m.times.clone()));
        let n_keys = motion_times.as_ref().map_or(0, |t| t.len().saturating_sub(1));
        // Curve vertices per key, only when some part's curves move
        let curves_move = parts.iter().any(|p| p.motion.as_ref().is_some_and(|m| !m.curve_verts.is_empty()));
        let mut key_cverts: Vec<Vec<[f32; 4]>> = vec![Vec::new(); if curves_move { n_keys } else { 0 }];
        let (mut key_pos, mut key_nrm): (Vec<Vec<[f32; 3]>>, Vec<Vec<[f32; 3]>>) = (vec![Vec::new(); n_keys], vec![Vec::new(); n_keys]);
        let (mut positions, mut normals, mut uvs, mut sphere_data) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut curve_verts, mut curve_normals, mut curve_table) = (Vec::new(), Vec::new(), Vec::new());
        let (mut part_basis, mut part_oriented) = (Vec::with_capacity(parts.len()), Vec::with_capacity(parts.len()));
        // Filled by `append` (moved in for single-part BLASes, so no preallocation)
        let mut prims: Vec<Prim> = Vec::new();
        let mut boxes: Vec<Aabb3> = Vec::new();
        for (pi, part) in parts.into_iter().enumerate() {
            let pi32 = pi as u32;
            let base = positions.len() as u32;
            let nv = part.positions.len();
            positions.extend_from_slice(&part.positions);
            // This part's vertices at the later keys (static parts repeat theirs)
            let part_keys: Vec<Vec<[f32; 3]>> = if let Some(times) = &motion_times {
                let (kp, kn) = super::mesh::keys_on(&part.positions, &part.normals, part.motion.as_ref(), times);
                for (k, n) in kn.into_iter().enumerate() {
                    if with_n {
                        if n.len() == nv {
                            key_nrm[k].extend(n);
                        } else {
                            let len = key_nrm[k].len();
                            key_nrm[k].resize(len + nv, [0.0; 3]);
                        }
                    }
                }
                for (k, p) in kp.iter().enumerate() {
                    key_pos[k].extend_from_slice(p);
                }
                kp
            } else {
                Vec::new()
            };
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
            for bp in primvars.iter_mut() {
                let d = bp.dims as usize;
                match part.primvars.iter().find(|p| p.name == bp.name) {
                    Some(pp) => match &pp.values {
                        super::mesh::PrimvarValues::Constant(c) => {
                            bp.part.push(PartPv::Constant(*c));
                            bp.vertex.resize(bp.vertex.len() + nv * d, 0.0);
                        }
                        super::mesh::PrimvarValues::Vertex(_) => {
                            bp.part.push(PartPv::Vertex);
                            bp.vertex.extend(pp.to_vertex_pub(nv, bp.dims));
                        }
                    },
                    None => {
                        bp.part.push(PartPv::Absent);
                        bp.vertex.resize(bp.vertex.len() + nv * d, 0.0);
                    }
                }
            }
            // Triangle records and boxes, generated in parallel
            let (tp, tb): (Vec<Prim>, Vec<Aabb3>) = part
                .tris
                .par_iter()
                .map(|t| {
                    let v = t.map(|i| i + base);
                    let p = |i: u32| P3::from(positions[i as usize]);
                    let (a, b, c) = (p(v[0]), p(v[1]), p(v[2]));
                    let (mut lo, mut hi) = (a.inf(&b).inf(&c), a.sup(&b).sup(&c));
                    // Deforming: the box covers the triangle at every key (and so, by
                    // linearity, at every time between them)
                    for kp in &part_keys {
                        for &i in t {
                            let q = P3::from(kp[i as usize]);
                            lo = lo.inf(&q);
                            hi = hi.sup(&q);
                        }
                    }
                    (Prim { v, part: pi32 }, pad3(lo, hi))
                })
                .unzip();
            append(&mut prims, &mut boxes, tp, tb);
            for sp in &part.spheres {
                let si = sphere_data.len() as u32;
                sphere_data.push(*sp);
                let (c, r) = (P3::new(sp[0], sp[1], sp[2]), V3::repeat(sp[3]));
                prims.push(Prim { v: [SPHERE, si, 0], part: pi32 });
                boxes.push(pad3(c - r, c + r));
            }
            // Curves: vertices are shared; each segment (or BVH piece of one) is a 16-byte record
            let basis = part.curve_basis;
            part_basis.push(basis);
            part_oriented.push(!part.curve_normals.is_empty());
            let cv_base = curve_verts.len() as u32;
            let nverts = part.curve_verts.len();
            curve_verts.extend_from_slice(&part.curve_verts);
            // This part's curve vertices at the later keys (still ones repeat)
            let part_ckeys: Vec<Vec<[f32; 4]>> = match &motion_times {
                Some(times) if curves_move => super::mesh::curve_keys_on(&part.curve_verts, part.motion.as_ref(), times),
                _ => Vec::new(),
            };
            for (k, v) in part_ckeys.iter().enumerate() {
                key_cverts[k].extend_from_slice(v);
            }
            if with_cn {
                if part.curve_normals.len() == nverts {
                    curve_normals.extend_from_slice(&part.curve_normals);
                } else {
                    curve_normals.resize(curve_normals.len() + nverts, [0.0; 3]);
                }
            }
            // Authored st, padded so the arrays stay aligned with vertices / curves
            let ncurves = part.curves.len();
            match &part.curve_st {
                CurveSt::PerVertex(st) if st.len() == nverts => {
                    part_st.push(2);
                    curve_st_vertex.extend_from_slice(st);
                }
                CurveSt::PerCurve(st) if st.len() == ncurves => {
                    part_st.push(1);
                    curve_st_curve.extend_from_slice(st);
                }
                _ => part_st.push(0),
            }
            if with_st_v && curve_st_vertex.len() < curve_verts.len() {
                curve_st_vertex.resize(curve_verts.len(), [0.0; 2]);
            }
            if with_st_c && curve_st_curve.len() < curve_table.len() + ncurves {
                curve_st_curve.resize(curve_table.len() + ncurves, [0.0; 2]);
            }
            let (step, window) = (basis.step(), basis.window() as usize);
            let obb = curve_bounds_mode() != CurveBounds::Pieces;
            let ct0 = curve_table.len();
            curve_table.extend(part.curves.iter().map(|c| [c[0] + cv_base, c[1]]));
            // Curve piece records and boxes, generated in parallel over curves
            let (table, verts, ckeys) = (&curve_table, &curve_verts, &part_ckeys);
            let (cp_prims, cp_boxes): (Vec<Prim>, Vec<Aabb3>) = (ct0..table.len())
                .into_par_iter()
                .flat_map_iter(|ci| {
                    let [vstart, nseg] = table[ci];
                    (0..nseg).flat_map(move |s| {
                        let win = vstart + s * step;
                        let (cp, r) = window_to_bezier(basis, &verts[win as usize..win as usize + window]);
                        let seg = BezierSeg { cp, r, n: [V3::z(); 2], oriented: false };
                        // Moving: the segment at every later key too (the part's own
                        // vertex numbering)
                        let local = (win - cv_base) as usize;
                        let moved: Vec<BezierSeg> = ckeys
                            .iter()
                            .map(|kv| {
                                let (cp, r) = window_to_bezier(basis, &kv[local..local + window]);
                                BezierSeg { cp, r, n: [V3::z(); 2], oriented: false }
                            })
                            .collect();
                        // With oriented boxes, a segment stays one primitive (its box fits)
                        let k = if obb { 1 } else { moved.iter().fold(pieces(&cp, seg.max_radius()), |k, m| k.max(pieces(&m.cp, m.max_radius()))) };
                        (0..k).map(move |piece| {
                            let (a, b) = (piece as f32 / k as f32, (piece + 1) as f32 / k as f32);
                            let bounds = |s: &BezierSeg| if k == 1 { s.bounds() } else { s.split(a, b).bounds() };
                            // The box covers the piece at every key (and, as the
                            // vertices move linearly between keys, at every time
                            // between: a Bézier's points are linear in its vertices)
                            let (mut mn, mut mx) = bounds(&seg);
                            for m in &moved {
                                let (a, b) = bounds(m);
                                mn = mn.inf(&a);
                                mx = mx.sup(&b);
                            }
                            (Prim { v: [CURVE_BASE | (piece << 4) | k, win, ci as u32], part: pi32 }, pad3(mn, mx))
                        })
                    })
                })
                .unzip();
            append(&mut prims, &mut boxes, cp_prims, cp_boxes);
        }
        let bounds = boxes.iter().fold(None, |acc: Option<(P3, P3)>, b| {
            let (mn, mx) = (P3::new(b.min[0], b.min[1], b.min[2]), P3::new(b.max[0], b.max[1], b.max[2]));
            Some(match acc {
                None => (mn, mx),
                Some((a, c)) => (a.inf(&mn), c.sup(&mx)),
            })
        });
        let gen_ms = t_start.elapsed().as_secs_f32() * 1000.0;
        let t_bvh = std::time::Instant::now();
        let mut bvh_stats = BuildStats::default();
        let (bvh, prims) = if prims.is_empty() {
            (None, prims)
        } else {
            let (bvh, order, profile) = FlatBvh::build_boxes_profiled(boxes);
            bvh_stats = profile;
            let reordered: Vec<Prim> = order.par_iter().map(|&i| prims[i as usize]).collect();
            (Some(bvh), reordered)
        };
        let bvh_ms = t_bvh.elapsed().as_secs_f32() * 1000.0;
        let spheres = sphere_data.len();
        let curves = curve_table.iter().map(|c: &[u32; 2]| c[1] as usize).sum();
        let triangles = prims.iter().filter(|p| p.v[0] < CURVE_BASE).count();
        positions.shrink_to_fit();
        curve_verts.shrink_to_fit();
        let motion = motion_times.map(|times| BlasMotion { times, positions: key_pos, normals: if with_n { key_nrm } else { Vec::new() }, curve_verts: key_cverts });
        let mut blas = Blas {
            positions,
            motion,
            normals,
            uvs,
            primvars,
            part_opaque,
            part_hair,
            sphere_data,
            curve_verts,
            curve_normals,
            curve_table,
            part_basis,
            part_oriented,
            curve_st_vertex,
            curve_st_curve,
            part_st,
            prims,
            bvh,
            bounds,
            part_counts,
            triangles,
            spheres,
            curves,
            gen_ms,
            bvh_ms,
            bvh_stats,
            obb_ms: 0.0,
            obb_nodes: 0,
        };
        blas.fit_curve_obbs();
        blas
    }

    /// Oriented boxes for BLASes with curves (static ones: deforming geometry would
    /// need boxes covering every motion key).
    fn fit_curve_obbs(&mut self) {
        if curve_bounds_mode() != CurveBounds::Oriented || self.curves == 0 || self.motion.is_some() {
            return;
        }
        let Some(mut bvh) = self.bvh.take() else { return };
        let t = std::time::Instant::now();
        let this = &*self;
        self.obb_nodes = bvh.fit_obbs(obb_max_prims(), |pi, out| {
            let pr = &this.prims[pi as usize];
            if pr.v[0] == SPHERE {
                let s = this.sphere_data[pr.v[1] as usize];
                out.push([s[0], s[1], s[2]]);
                s[3]
            } else if pr.v[0] >= CURVE_BASE {
                let (seg, _, _) = this.curve_segment(pr, 0.0);
                out.extend(seg.cp.iter().map(|p| [p.x, p.y, p.z]));
                seg.max_radius()
            } else {
                out.extend(pr.v.iter().map(|&i| this.positions[i as usize]));
                0.0
            }
        });
        self.obb_ms = t.elapsed().as_secs_f32() * 1000.0;
        self.bvh = Some(bvh);
    }

    /// Rebuild a curve segment from its vertex window; returns (segment, piece, pieces).
    #[inline]
    /// A curve primitive's segment at shutter time `time` (moving curves; still
    /// ones as stored).
    fn curve_segment(&self, pr: &Prim, time: f32) -> (BezierSeg, u32, u32) {
        let code = pr.v[0] - CURVE_BASE;
        let (piece, count) = ((code >> 4) & 0xFFF, (code & 0xF).max(1));
        let part = pr.part as usize;
        let basis = self.part_basis[part];
        let win = pr.v[1] as usize;
        let window = basis.window() as usize;
        let (cp, r) = match self.motion.as_ref().filter(|m| !m.curve_verts.is_empty()) {
            Some(m) => {
                let (k, w) = Self::key_segment(m, time);
                let key = |k: usize| -> &[[f32; 4]] { if k == 0 { &self.curve_verts } else { &m.curve_verts[k - 1] } };
                let (a, b) = (&key(k)[win..win + window], &key(k + 1)[win..win + window]);
                let mut at = [[0.0f32; 4]; 4];
                for i in 0..window {
                    at[i] = std::array::from_fn(|c| a[i][c] + (b[i][c] - a[i][c]) * w);
                }
                window_to_bezier(basis, &at[..window])
            }
            None => window_to_bezier(basis, &self.curve_verts[win..win + window]),
        };
        let oriented = self.part_oriented[part];
        let n = if oriented {
            let (a, b) = basis.end_vertices();
            let nv = |i: usize| {
                let x = self.curve_normals[win + i];
                V3::new(x[0], x[1], x[2])
            };
            [nv(a), nv(b)]
        } else {
            [V3::z(); 2]
        };
        (BezierSeg { cp, r, n, oriented }, piece, count)
    }

    #[inline(always)]
    fn pos(&self, i: u32) -> V3 {
        let p = self.positions[i as usize];
        V3::new(p[0], p[1], p[2])
    }

    /// The key segment and weight for shutter time `t` (deforming BLASes).
    #[inline]
    fn key_segment(m: &BlasMotion, t: f32) -> (usize, f32) {
        let n = m.times.len();
        let mut i = 0;
        while i + 2 < n && t > m.times[i + 1] {
            i += 1;
        }
        let (t0, t1) = (m.times[i], m.times[i + 1]);
        (i, if t1 > t0 { ((t - t0) / (t1 - t0)).clamp(0.0, 1.0) } else { 0.0 })
    }

    /// Vertex `i` at shutter time `t` (as stored when the BLAS doesn't deform).
    #[inline(always)]
    fn pos_t(&self, i: u32, t: f32) -> V3 {
        let Some(m) = &self.motion else { return self.pos(i) };
        let (k, w) = Self::key_segment(m, t);
        let key = |k: usize| if k == 0 { self.positions[i as usize] } else { m.positions[k - 1][i as usize] };
        let (a, b) = (key(k), key(k + 1));
        V3::new(a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w, a[2] + (b[2] - a[2]) * w)
    }

    /// Shading normal of vertex `i` at shutter time `t`.
    #[inline]
    fn nrm_t(&self, i: u32, t: f32) -> V3 {
        let n0 = V3::from(self.normals[i as usize]);
        let Some(m) = self.motion.as_ref().filter(|m| !m.normals.is_empty()) else { return n0 };
        let (k, w) = Self::key_segment(m, t);
        let key = |k: usize| if k == 0 { n0 } else { V3::from(m.normals[k - 1][i as usize]) };
        key(k) + (key(k + 1) - key(k)) * w
    }

    /// Ray/primitive test on primitive `i` (leaf order). Returns (t, u, v). `d` normalized.
    #[inline]
    /// `spread` = ray footprint growth per unit distance (used to bound curve refinement).
    /// `time`: the ray's shutter time (deforming BLASes; ignored otherwise).
    pub fn intersect(&self, i: u32, o: &P3, d: &V3, t_max: f32, spread: f32, time: f32) -> Option<(f32, f32, f32)> {
        let pr = &self.prims[i as usize];
        if pr.v[0] >= CURVE_BASE && pr.v[0] != SPHERE {
            let (seg, piece, k) = self.curve_segment(pr, time);
            if k == 1 {
                return seg.intersect(o, d, t_max, spread);
            }
            let (a, b) = (piece as f32 / k as f32, (piece + 1) as f32 / k as f32);
            // u is reported for the whole segment so shading doesn't depend on the split
            return seg.split(a, b).intersect(o, d, t_max, spread).map(|(t, u, v)| (t, a + (b - a) * u, v));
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
        // Two-sided Möller–Trumbore on indexed vertices. The barycentric and distance
        // tests compare against det-scaled bounds, so the division happens only for
        // an accepted hit (most candidates are rejected)
        let a = self.pos_t(pr.v[0], time);
        let e1 = self.pos_t(pr.v[1], time) - a;
        let e2 = self.pos_t(pr.v[2], time) - a;
        let p = d.cross(&e2);
        let det = e1.dot(&p);
        if det.abs() < 1e-20 {
            return None;
        }
        // Work with |det| and flip the scaled values' sign for back-facing triangles
        let (adet, sgn) = if det > 0.0 { (det, 1.0) } else { (-det, -1.0) };
        let s = o.coords - a;
        let us = s.dot(&p) * sgn;
        if us < 0.0 || us > adet {
            return None;
        }
        let q = s.cross(&e1);
        let vs = d.dot(&q) * sgn;
        if vs < 0.0 || us + vs > adet {
            return None;
        }
        let ts = e2.dot(&q) * sgn;
        if ts <= 0.0 || ts >= t_max * adet {
            return None;
        }
        let inv = 1.0 / adet;
        Some((ts * inv, us * inv, vs * inv))
    }

    /// Part index of primitive `i` (for material maps / visibility).
    #[inline(always)]
    pub fn part_of(&self, i: u32) -> u32 {
        self.prims[i as usize].part
    }

    /// Shading data at a hit on primitive `i` (only called for the final hit).
    /// `d` is the ray direction in this BLAS's space (curves face the ray).
    /// `time`: the ray's shutter time (deforming BLASes; ignored otherwise).
    pub fn surface(&self, i: u32, p: &P3, u: f32, v: f32, d: &V3, time: f32) -> Surface {
        let pr = &self.prims[i as usize];
        if pr.v[0] >= CURVE_BASE && pr.v[0] != SPHERE {
            let (seg, _, _) = self.curve_segment(pr, time);
            let (n, ng, tangent) = seg.surface(u, v, d);
            // uv: the authored st if present, else (along the whole curve root → tip, across the fibre)
            let part = pr.part as usize;
            let along = {
                let [vstart, nseg] = self.curve_table[pr.v[2] as usize];
                let s = (pr.v[1] - vstart) / self.part_basis[part].step();
                (s as f32 + u) / nseg.max(1) as f32
            };
            let uv = match self.part_st.get(part).copied().unwrap_or(0) {
                1 => self.curve_st_curve[pr.v[2] as usize],
                2 => {
                    let basis = self.part_basis[part];
                    let win = pr.v[1] as usize;
                    eval_window2(basis, &self.curve_st_vertex[win..win + basis.window() as usize], u)
                }
                _ => [along, v],
            };
            return Surface {
                n,
                ng,
                tangent,
                bitangent: n.cross(&tangent),
                dpdu: V3::zeros(),
                dpdv: V3::zeros(),
                dpdb: [V3::zeros(); 2],
                dndb: [V3::zeros(); 2],
                uv,
                uv_density: 0.0,
                curve: true,
                lift: V3::zeros(),
                smooth: false,
                strand_v: along,
                strand: pr.v[2],
                hair: self.part_hair.get(part).copied().unwrap_or_default(),
            };
        }
        if pr.v[0] == SPHERE {
            let s = self.sphere_data[pr.v[1] as usize];
            let n = (p.coords - V3::new(s[0], s[1], s[2])) / s[3];
            let uv = [0.5 + n.z.atan2(n.x) / std::f32::consts::TAU, 0.5 + n.y.clamp(-1.0, 1.0).asin() / std::f32::consts::PI];
            let tangent = V3::y().cross(&n);
            let tangent = if tangent.norm_squared() > 1e-12 { tangent.normalize() } else { V3::x() };
            return Surface {
                n,
                ng: n,
                tangent,
                bitangent: n.cross(&tangent),
                dpdu: V3::zeros(),
                dpdv: V3::zeros(),
                dpdb: [V3::zeros(); 2],
                dndb: [V3::zeros(); 2],
                uv,
                uv_density: 1.0 / (4.44 * s[3].max(1e-6)),
                curve: false,
                lift: V3::zeros(),
                smooth: false,
                strand_v: 0.0,
                strand: u32::MAX,
                hair: crate::geom::HairPrim::default(),
            };
        }
        let [i0, i1, i2] = pr.v;
        let a = self.pos_t(i0, time);
        let cross = (self.pos_t(i1, time) - a).cross(&(self.pos_t(i2, time) - a));
        let world_area = cross.norm();
        let ng = if world_area > 0.0 { cross / world_area } else { V3::y() };
        let w = 1.0 - u - v;
        // Smooth normal and its derivatives with respect to the barycentrics
        // (derivative of the normalized interpolation: (I − nnᵀ)·∂s / |s|)
        let mut lift = V3::zeros();
        let (n, dndb) = if self.normals.is_empty() {
            (ng, [V3::zeros(); 2])
        } else {
            let f = |k: u32| self.nrm_t(k, time);
            let (n0, n1, n2) = (f(i0), f(i1), f(i2));
            // Each vertex's tangent plane, the hit pushed above those it is
            // below, blended by the barycentrics
            for (b, k, nk) in [(w, i0, n0), (u, i1, n1), (v, i2, n2)] {
                let nk = nk.try_normalize(1e-12).unwrap_or(ng);
                let below = (p.coords - self.pos_t(k, time)).dot(&nk).min(0.0);
                lift -= nk * (b * below);
            }
            let s = n0 * w + n1 * u + n2 * v;
            let len = s.norm();
            if len > 1e-8 {
                let n = s / len;
                let d = |ds: V3| (ds - n * n.dot(&ds)) / len;
                (n, [d(n1 - n0), d(n2 - n0)])
            } else {
                (ng, [V3::zeros(); 2])
            }
        };
        let (e1, e2) = (self.pos_t(i1, time) - a, self.pos_t(i2, time) - a);
        // Fallback frame: along the first edge
        let edge_t = if e1.norm_squared() > 0.0 { e1.normalize() } else { V3::x() };
        let (mut tangent, mut bitangent) = (edge_t, n.cross(&edge_t));
        let (mut dpdu, mut dpdv) = (V3::zeros(), V3::zeros());
        let (uv, uv_density) = if self.uvs.is_empty() {
            ([0.0, 0.0], 0.0)
        } else {
            let (t0, t1, t2) = (self.uvs[i0 as usize], self.uvs[i1 as usize], self.uvs[i2 as usize]);
            let st = [w * t0[0] + u * t1[0] + v * t2[0], w * t0[1] + u * t1[1] + v * t2[1]];
            let (du1, dv1, du2, dv2) = (t1[0] - t0[0], t1[1] - t0[1], t2[0] - t0[0], t2[1] - t0[1]);
            let det = du1 * dv2 - du2 * dv1;
            // UV-aligned tangent frame: ∂P/∂u and ∂P/∂v (normal maps are authored in it)
            if det.abs() > 1e-12 {
                let r = 1.0 / det;
                let (du, dv) = ((e1 * dv2 - e2 * dv1) * r, (e2 * du1 - e1 * du2) * r);
                if du.norm_squared() > 1e-20 && dv.norm_squared() > 1e-20 {
                    tangent = du.normalize();
                    bitangent = dv.normalize();
                    dpdu = du;
                    dpdv = dv;
                }
            }
            (st, if world_area > 0.0 { (det.abs() / world_area).sqrt() } else { 0.0 })
        };
        Surface { n, ng, tangent, bitangent, dpdu, dpdv, dpdb: [e1, e2], dndb, uv, uv_density, curve: false, lift, smooth: !self.normals.is_empty(), strand_v: 0.0, strand: u32::MAX, hair: crate::geom::HairPrim::default() }
    }

    /// (geometry bytes, BVH node bytes)
    pub fn memory(&self) -> (usize, usize) {
        let geo = self.positions.capacity() * 12
            + self.normals.capacity() * 12
            + self.uvs.capacity() * 8
            + self.sphere_data.capacity() * 16
            + self.curve_verts.capacity() * 16
            + self.curve_normals.capacity() * 12
            + self.curve_table.capacity() * 8
            + (self.curve_st_vertex.capacity() + self.curve_st_curve.capacity()) * 8
            + self.prims.capacity() * std::mem::size_of::<Prim>()
            + self.primvars.iter().map(|p| p.vertex.capacity() * 4).sum::<usize>();
        (geo, self.bvh.as_ref().map_or(0, FlatBvh::memory))
    }
}

#[cfg(test)]
mod motion_tests {
    use super::*;
    use crate::accel::bvh::{Counters, RtRay};
    use crate::geom::mesh::PartMotion;

    /// A vertical curve moving from x = 0 to x = 1 over the shutter: a ray
    /// straight at x = s hits it at time s, through the BVH, and misses it at
    /// other times.
    #[test]
    fn a_moving_curve_is_hit_where_it_is_at_each_time() {
        let mut part = Part { curve_basis: Basis::Linear, ..Part::default() };
        part.curve_verts = vec![[0.0, -1.0, 0.0, 0.025], [0.0, 1.0, 0.0, 0.025]];
        part.curves = vec![[0, 1]];
        part.motion = Some(PartMotion {
            times: vec![0.0, 1.0],
            positions: vec![Vec::new()],
            normals: Vec::new(),
            curve_verts: vec![vec![[1.0, -1.0, 0.0, 0.025], [1.0, 1.0, 0.0, 0.025]]],
        });
        let blas = Blas::build(vec![part]);
        let bvh = blas.bvh.as_ref().unwrap();
        let hit = |x: f32, time: f32| {
            let (o, d) = (P3::new(x, 0.0, 5.0), V3::new(0.0, 0.0, -1.0));
            let mut t_max = f32::INFINITY;
            let mut found = false;
            bvh.closest(&RtRay::new(o, d), &mut t_max, &mut Counters::default(), |f, n, tm, _| {
                for j in f..f + n {
                    if let Some((t, _, _)) = blas.intersect(j, &o, &d, *tm, 0.0, time) {
                        *tm = t;
                        found = true;
                    }
                }
            });
            found
        };
        for k in 0..=10 {
            let s = k as f32 / 10.0;
            assert!(hit(s, s), "at x = {s}, time {s}");
            assert!(!hit(s, (s + 0.5) % 1.0), "not at x = {s}, time {}", (s + 0.5) % 1.0);
        }
    }
}
