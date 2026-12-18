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

/// Hair settings of a prim's curves (`None` = the render settings')
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HairPrim {
    /// Soft Bounces (`primvars:rray:softHair`)
    pub soft: Option<bool>,
    /// Far Field (`primvars:rray:farHair`)
    pub far: Option<bool>,
}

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
    /// Named primvars of the triangles (constant, or one value per vertex)
    pub primvars: Vec<PartPrimvar>,
    /// Shadow override from the scene (`primvars:rray:opaque`): `Some(true)` = always
    /// blocks shadow rays, `Some(false)` = transmissive shadows even when the global
    /// setting is off, `None` = the global setting decides
    pub shadow_opaque: Option<bool>,
    /// Curves: Soft Bounces and Far Field for this prim (`None` = the render
    /// settings')
    pub hair: crate::geom::HairPrim,
    /// Deforming geometry (motion blur): vertex positions / normals at later times
    /// across the shutter; `positions` / `normals` are the first key (time 0)
    pub motion: Option<PartMotion>,
}

/// Vertex positions (and normals) of a deforming part at shutter times after the
/// first: `times` (normalized, ascending) start with 0, which is the part's own
/// `positions` / `normals`; `positions[k]` / `normals[k]` belong to `times[k + 1]`.
/// `normals` is empty when the part has none.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PartMotion {
    pub times: Vec<f32>,
    pub positions: Vec<Vec<[f32; 3]>>,
    pub normals: Vec<Vec<[f32; 3]>>,
    /// The part's curve vertices (`[x, y, z, radius]`, as `Part::curve_verts`) at
    /// the same later keys; empty when its curves don't move
    pub curve_verts: Vec<Vec<[f32; 4]>>,
}

/// A part's curve vertices at every key of `times` after the first, as
/// [`keys_on`] does for its points: its own keys where the times match,
/// interpolated between them otherwise, repeated when its curves don't move.
pub fn curve_keys_on(verts: &[[f32; 4]], motion: Option<&PartMotion>, times: &[f32]) -> Vec<Vec<[f32; 4]>> {
    let Some(m) = motion.filter(|m| !m.curve_verts.is_empty() && m.times.len() >= 2) else {
        return times.iter().skip(1).map(|_| verts.to_vec()).collect();
    };
    let key = |k: usize| -> &[[f32; 4]] { if k == 0 { verts } else { &m.curve_verts[k - 1] } };
    times
        .iter()
        .skip(1)
        .map(|&t| {
            if let Some(k) = m.times.iter().position(|&x| x == t).filter(|&k| k > 0) {
                return m.curve_verts[k - 1].clone();
            }
            let n = m.times.len();
            let mut i = 0;
            while i + 2 < n && t > m.times[i + 1] {
                i += 1;
            }
            let (t0, t1) = (m.times[i], m.times[i + 1]);
            let w = if t1 > t0 { ((t - t0) / (t1 - t0)).clamp(0.0, 1.0) } else { 0.0 };
            key(i).iter().zip(key(i + 1)).map(|(a, b)| std::array::from_fn(|c| a[c] + (b[c] - a[c]) * w)).collect()
        })
        .collect()
}

/// A part's vertex data at every key of `times` after the first (a static part
/// repeats its own; keys at other times are interpolated): (positions, normals).
pub fn keys_on(positions: &[[f32; 3]], normals: &[[f32; 3]], motion: Option<&PartMotion>, times: &[f32]) -> (Vec<Vec<[f32; 3]>>, Vec<Vec<[f32; 3]>>) {
    let at = |t: f32| -> (Vec<[f32; 3]>, Vec<[f32; 3]>) {
        let Some(m) = motion else { return (positions.to_vec(), normals.to_vec()) };
        // Key arrays including the first
        let key = |k: usize| -> (&[[f32; 3]], &[[f32; 3]]) {
            if k == 0 {
                (positions, normals)
            } else {
                (&m.positions[k - 1], m.normals.get(k - 1).map_or(normals, |n| n.as_slice()))
            }
        };
        let n = m.times.len();
        let mut i = 0;
        while i + 2 < n && t > m.times[i + 1] {
            i += 1;
        }
        if n < 2 {
            return (positions.to_vec(), normals.to_vec());
        }
        let (t0, t1) = (m.times[i], m.times[i + 1]);
        let w = if t1 > t0 { ((t - t0) / (t1 - t0)).clamp(0.0, 1.0) } else { 0.0 };
        let (pa, na) = key(i);
        let (pb, nb) = key(i + 1);
        let lerp = |a: &[[f32; 3]], b: &[[f32; 3]]| -> Vec<[f32; 3]> {
            a.iter().zip(b).map(|(x, y)| [x[0] + (y[0] - x[0]) * w, x[1] + (y[1] - x[1]) * w, x[2] + (y[2] - x[2]) * w]).collect()
        };
        (lerp(pa, pb), if na.len() == nb.len() && !na.is_empty() { lerp(na, nb) } else { na.to_vec() })
    };
    let mut ps = Vec::with_capacity(times.len().saturating_sub(1));
    let mut ns = Vec::with_capacity(times.len().saturating_sub(1));
    for &t in times.iter().skip(1) {
        // Same times as the part's own keys: take them as they are
        if let Some(m) = motion {
            if let Some(k) = m.times.iter().position(|&x| x == t).filter(|&k| k > 0) {
                ps.push(m.positions[k - 1].clone());
                ns.push(m.normals.get(k - 1).cloned().unwrap_or_else(|| normals.to_vec()));
                continue;
            }
        }
        let (p, n) = at(t);
        ps.push(p);
        ns.push(n);
    }
    (ps, ns)
}

/// A named primvar of a part's triangles. Face-varying and uniform primvars are
/// stored per vertex too: the part builder splits vertices where values differ.
#[derive(Clone, Debug)]
pub struct PartPrimvar {
    pub name: String,
    /// Components per value (1–4)
    pub dims: u8,
    pub values: PrimvarValues,
}

#[derive(Clone, Debug)]
pub enum PrimvarValues {
    Constant([f32; 4]),
    /// `dims` floats per vertex, aligned with `Part::positions`
    Vertex(Vec<f32>),
}

impl PartPrimvar {
    /// Per-vertex values for `nv` vertices with `dims` components (constants repeated).
    pub(crate) fn to_vertex_pub(&self, nv: usize, dims: u8) -> Vec<f32> {
        self.to_vertex(nv, dims)
    }

    fn to_vertex(&self, nv: usize, dims: u8) -> Vec<f32> {
        let d = dims as usize;
        match &self.values {
            PrimvarValues::Constant(c) => (0..nv).flat_map(|_| c[..d].iter().copied()).collect(),
            PrimvarValues::Vertex(v) if self.dims == dims => v.clone(),
            PrimvarValues::Vertex(v) => {
                let s = self.dims as usize;
                (0..nv).flat_map(|i| (0..d).map(move |k| if k < s { v[i * s + k] } else { 0.0 })).collect()
            }
        }
    }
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
        // Deformation keys: merged on one time list (a static side repeats its data)
        if self.motion.is_some() || o.motion.is_some() {
            let times = self.motion.as_ref().or(o.motion.as_ref()).map(|m| m.times.clone()).unwrap_or_default();
            let (mut sp, mut sn) = keys_on(&self.positions, &self.normals, self.motion.as_ref(), &times);
            let (op, on) = keys_on(&o.positions, &o.normals, o.motion.as_ref(), &times);
            for (a, b) in sp.iter_mut().zip(op) {
                a.extend(b);
            }
            let with_n = !self.normals.is_empty();
            for (a, b) in sn.iter_mut().zip(on) {
                a.extend(b);
            }
            // Curve vertices: kept per key when either side's curves move
            let curves_move = [&self.motion, &o.motion].iter().any(|m| m.as_ref().is_some_and(|m| !m.curve_verts.is_empty()));
            let curve_verts = if curves_move {
                let mut sc = curve_keys_on(&self.curve_verts, self.motion.as_ref(), &times);
                for (a, b) in sc.iter_mut().zip(curve_keys_on(&o.curve_verts, o.motion.as_ref(), &times)) {
                    a.extend(b);
                }
                sc
            } else {
                Vec::new()
            };
            self.motion = Some(PartMotion { times, positions: sp, normals: if with_n { sn } else { Vec::new() }, curve_verts });
            o.motion = None;
        }
        // Primvars by name: identical constants stay constant; otherwise both sides
        // become per-vertex (a side lacking the primvar contributes zeros)
        if self.shadow_opaque.is_none() {
            self.shadow_opaque = o.shadow_opaque;
        }
        self.hair.soft = self.hair.soft.or(o.hair.soft);
        self.hair.far = self.hair.far.or(o.hair.far);
        if !self.primvars.is_empty() || !o.primvars.is_empty() {
            let mut names: Vec<(String, u8)> = Vec::new();
            for p in self.primvars.iter().chain(o.primvars.iter()) {
                match names.iter_mut().find(|(n, _)| *n == p.name) {
                    Some((_, d)) => *d = (*d).max(p.dims),
                    None => names.push((p.name.clone(), p.dims)),
                }
            }
            let merged = names
                .into_iter()
                .map(|(name, dims)| {
                    let a = self.primvars.iter().find(|p| p.name == name);
                    let b = o.primvars.iter().find(|p| p.name == name);
                    if let (Some(PrimvarValues::Constant(x)), Some(PrimvarValues::Constant(y))) = (a.map(|p| &p.values), b.map(|p| &p.values)) {
                        if x == y {
                            return PartPrimvar { name, dims, values: PrimvarValues::Constant(*x) };
                        }
                    }
                    let side = |p: Option<&PartPrimvar>, nv: usize| p.map_or_else(|| vec![0.0; nv * dims as usize], |p| p.to_vertex(nv, dims));
                    let mut v = side(a, n_self);
                    v.extend(side(b, n_other));
                    PartPrimvar { name, dims, values: PrimvarValues::Vertex(v) }
                })
                .collect();
            self.primvars = merged;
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
/// and primvar values when there are any, so face-varying data only splits
/// vertices along real seams.
pub struct PartBuilder {
    part: Part,
    map: std::collections::HashMap<[u32; 8], u32>,
    with_normals: bool,
    with_uvs: bool,
    /// Per-vertex primvars: (name, components), their values, and the de-dup map
    /// keyed by attributes plus primvar bits
    pv_specs: Vec<(String, u8)>,
    pv_data: Vec<Vec<f32>>,
    pv_map: std::collections::HashMap<([u32; 8], Vec<u32>), u32>,
}

impl PartBuilder {
    pub fn new(with_normals: bool, with_uvs: bool) -> Self {
        Self {
            part: Part::default(),
            map: std::collections::HashMap::new(),
            with_normals,
            with_uvs,
            pv_specs: Vec::new(),
            pv_data: Vec::new(),
            pv_map: std::collections::HashMap::new(),
        }
    }

    /// Declare per-vertex primvars (name, components 1–4); values are then given
    /// to [`PartBuilder::vertex_pv`] in this order.
    pub fn with_primvars(mut self, specs: Vec<(String, u8)>) -> Self {
        self.pv_data = vec![Vec::new(); specs.len()];
        self.pv_specs = specs;
        self
    }

    /// A primvar with one value for the whole part.
    pub fn constant_primvar(&mut self, name: String, dims: u8, value: [f32; 4]) {
        self.part.primvars.push(PartPrimvar { name, dims, values: PrimvarValues::Constant(value) });
    }

    /// A vertex with primvar values (one per declared primvar).
    pub fn vertex_pv(&mut self, p: [f32; 3], n: [f32; 3], uv: [f32; 2], pv: &[[f32; 4]]) -> u32 {
        if self.pv_specs.is_empty() {
            return self.vertex(p, n, uv);
        }
        let n = if self.with_normals { n } else { [0.0; 3] };
        let uv = if self.with_uvs { uv } else { [0.0; 2] };
        let base = [p[0].to_bits(), p[1].to_bits(), p[2].to_bits(), n[0].to_bits(), n[1].to_bits(), n[2].to_bits(), uv[0].to_bits(), uv[1].to_bits()];
        let extra: Vec<u32> = self
            .pv_specs
            .iter()
            .enumerate()
            .flat_map(|(i, (_, d))| {
                let v = pv.get(i).copied().unwrap_or([0.0; 4]);
                (0..*d as usize).map(move |k| v[k].to_bits())
            })
            .collect();
        let (part, wn, wu) = (&mut self.part, self.with_normals, self.with_uvs);
        let (specs, data) = (&self.pv_specs, &mut self.pv_data);
        *self.pv_map.entry((base, extra)).or_insert_with(|| {
            part.positions.push(p);
            if wn {
                part.normals.push(n);
            }
            if wu {
                part.uvs.push(uv);
            }
            for (i, (_, d)) in specs.iter().enumerate() {
                let v = pv.get(i).copied().unwrap_or([0.0; 4]);
                data[i].extend_from_slice(&v[..*d as usize]);
            }
            (part.positions.len() - 1) as u32
        })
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
        for ((name, dims), data) in self.pv_specs.into_iter().zip(self.pv_data) {
            self.part.primvars.push(PartPrimvar { name, dims, values: PrimvarValues::Vertex(data) });
        }
        self.part.positions.shrink_to_fit();
        self.part.normals.shrink_to_fit();
        self.part.uvs.shrink_to_fit();
        self.part.tris.shrink_to_fit();
        self.part
    }
}
