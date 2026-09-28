//! Authoring-side geometry: expanded primitives (`Geom`) and indexed parts.

use bvh::aabb::Aabb;
use super::curves::{Basis, CurveSt};
use super::{P3, V3};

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
    /// Curves: `[x, y, z, radius]` control vertices in `curve_basis` (phantom and
    /// periodic vertices already written out, so each segment is a vertex window)
    pub curve_verts: Vec<[f32; 4]>,
    /// Optional per-vertex ribbon normals (empty = ray-facing curves)
    pub curve_normals: Vec<[f32; 3]>,
    /// Per curve: (first vertex, segment count)
    pub curves: Vec<[u32; 2]>,
    pub curve_basis: Basis,
    /// Authored curve texture coordinates (per curve or per vertex)
    pub curve_st: CurveSt,
}

impl Part {
    pub fn primitive_count(&self) -> usize {
        self.tris.len() + self.spheres.len() + self.curve_segments()
    }

    /// Number of curve segments.
    pub fn curve_segments(&self) -> usize {
        self.curves.iter().map(|c| c[1] as usize).sum()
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
        // Curves: re-base vertex indices (one basis per part; parts come from one prim)
        let had_curves = !self.curves.is_empty();
        self.curve_st = match (had_curves, std::mem::take(&mut self.curve_st), std::mem::take(&mut o.curve_st)) {
            (false, _, st) => st,
            (true, CurveSt::PerCurve(mut a), CurveSt::PerCurve(b)) => {
                a.extend(b);
                CurveSt::PerCurve(a)
            }
            (true, CurveSt::PerVertex(mut a), CurveSt::PerVertex(b)) => {
                a.extend(b);
                CurveSt::PerVertex(a)
            }
            (true, CurveSt::None, CurveSt::None) => CurveSt::None,
            // Mixed rates in one part (not produced by the importer): drop authored UVs
            _ => CurveSt::None,
        };
        let cbase = self.curve_verts.len() as u32;
        if !o.curve_normals.is_empty() && self.curve_normals.is_empty() {
            self.curve_normals.resize(self.curve_verts.len(), [0.0; 3]);
        }
        if !self.curve_normals.is_empty() && o.curve_normals.is_empty() {
            self.curve_normals.resize(self.curve_verts.len() + o.curve_verts.len(), [0.0; 3]);
        } else {
            self.curve_normals.extend(o.curve_normals);
        }
        self.curve_verts.extend(o.curve_verts);
        self.curves.extend(o.curves.into_iter().map(|c| [c[0] + cbase, c[1]]));
        if !self.curves.is_empty() {
            self.curve_basis = o.curve_basis;
        }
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
