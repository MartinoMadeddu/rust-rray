//! Curve primitives (UsdGeomBasisCurves): hair, fur, grass.
//!
//! Storage follows MoonRay / Embree: control vertices stay in their **native
//! basis** (linear, Bézier, B-spline, Catmull-Rom) in one shared buffer of
//! `[x, y, z, radius]` (16 bytes each). Phantom (pinned) and periodic vertices
//! are written into the buffer once, so every segment is simply a window of
//! consecutive vertices; a segment costs one 16-byte primitive record. Radius
//! is interpolated with the curve basis, as USD specifies for vertex widths.
//!
//! At intersection time the window is converted to a cubic Bézier ([`BezierSeg`])
//! and intersected PBRT-v4 style: project into a ray-aligned frame and
//! recursively subdivide to a depth derived from curvature vs width.
//!
//! * ray-facing ribbons (no normals authored): shaded with a rounded normal, so
//!   they read as round fibres; the default for hair and fur
//! * oriented ribbons (USD `normals`): width follows the ribbon's facing, e.g. grass

use crate::geom::{P3, V3};

/// A cubic Bézier curve segment built on the fly from a vertex window.
#[derive(Clone, Copy, Debug)]
pub struct BezierSeg {
    pub cp: [V3; 4],
    /// Radius control values (Bézier in the same parameter)
    pub r: [f32; 4],
    /// Ribbon normals at start / end (when `oriented`)
    pub n: [V3; 2],
    pub oriented: bool,
}

#[inline]
fn lerp(t: f32, a: V3, b: V3) -> V3 {
    a + (b - a) * t
}

/// Point and derivative of a cubic Bézier at `u`.
fn eval(cp: &[V3; 4], u: f32) -> (V3, V3) {
    let a = [lerp(u, cp[0], cp[1]), lerp(u, cp[1], cp[2]), lerp(u, cp[2], cp[3])];
    let b = [lerp(u, a[0], a[1]), lerp(u, a[1], a[2])];
    let d = b[1] - b[0];
    let deriv = if d.norm_squared() > 0.0 { d * 3.0 } else { cp[3] - cp[0] };
    (lerp(u, b[0], b[1]), deriv)
}

/// Split at u = 0.5 (de Casteljau): 7 points, halves share the middle one.
fn subdivide(cp: &[V3; 4]) -> [V3; 7] {
    [
        cp[0],
        (cp[0] + cp[1]) * 0.5,
        (cp[0] + cp[1] * 2.0 + cp[2]) * 0.25,
        (cp[0] + cp[1] * 3.0 + cp[2] * 3.0 + cp[3]) * 0.125,
        (cp[1] + cp[2] * 2.0 + cp[3]) * 0.25,
        (cp[2] + cp[3]) * 0.5,
        cp[3],
    ]
}

/// Blossom of a cubic Bézier (for extracting sub-ranges).
fn blossom(cp: &[V3; 4], u0: f32, u1: f32, u2: f32) -> V3 {
    let a = [lerp(u0, cp[0], cp[1]), lerp(u0, cp[1], cp[2]), lerp(u0, cp[2], cp[3])];
    let b = [lerp(u1, a[0], a[1]), lerp(u1, a[1], a[2])];
    lerp(u2, b[0], b[1])
}

#[inline]
fn bez1(r: &[f32; 4], u: f32) -> f32 {
    let t = 1.0 - u;
    t * t * t * r[0] + 3.0 * t * t * u * r[1] + 3.0 * t * u * u * r[2] + u * u * u * r[3]
}

fn blossom1(r: &[f32; 4], u0: f32, u1: f32, u2: f32) -> f32 {
    let l = |t: f32, a: f32, b: f32| a + (b - a) * t;
    let a = [l(u0, r[0], r[1]), l(u0, r[1], r[2]), l(u0, r[2], r[3])];
    let b = [l(u1, a[0], a[1]), l(u1, a[1], a[2])];
    l(u2, b[0], b[1])
}

impl BezierSeg {
    /// Largest radius on the segment (the Bézier radius stays within its control hull).
    #[inline]
    pub fn max_radius(&self) -> f32 {
        self.r[0].max(self.r[1]).max(self.r[2]).max(self.r[3]).max(0.0)
    }

    /// Bounds: convex hull of the control points grown by the maximum radius.
    pub fn bounds(&self) -> (P3, P3) {
        let mut mn = self.cp[0];
        let mut mx = self.cp[0];
        for q in &self.cp[1..] {
            mn = mn.inf(q);
            mx = mx.sup(q);
        }
        let r = V3::repeat(self.max_radius());
        (P3::from(mn - r), P3::from(mx + r))
    }

    /// The part between local parameters `a` and `b` (0..1).
    pub fn split(&self, a: f32, b: f32) -> BezierSeg {
        let c = [
            blossom(&self.cp, a, a, a),
            blossom(&self.cp, a, a, b),
            blossom(&self.cp, a, b, b),
            blossom(&self.cp, b, b, b),
        ];
        let r = [
            blossom1(&self.r, a, a, a),
            blossom1(&self.r, a, a, b),
            blossom1(&self.r, a, b, b),
            blossom1(&self.r, b, b, b),
        ];
        let n = [self.normal_at(a), self.normal_at(b)];
        BezierSeg { cp: c, r, n, oriented: self.oriented }
    }

    #[inline]
    fn width_at(&self, u: f32) -> f32 {
        2.0 * bez1(&self.r, u).max(0.0)
    }

    #[inline]
    fn normal_at(&self, u: f32) -> V3 {
        let v = lerp(u, self.n[0], self.n[1]);
        let l = v.norm();
        if l > 0.0 { v / l } else { V3::z() }
    }

    /// Ray/curve intersection. `d` must be normalized. Returns (t, u, v) with `u`
    /// local to this segment (0..1) and `v` across the width (0..1, 0.5 = centre).
    ///
    /// `spread` is the ray's footprint growth per unit distance (the camera's pixel
    /// angle). Subdivision stops once the curve is approximated to a fraction of the
    /// footprint, so distant, sub-pixel hair needs far fewer recursion levels.
    pub fn intersect(&self, o: &P3, d: &V3, t_max: f32, spread: f32) -> Option<(f32, f32, f32)> {
        let p = &self.cp;
        // Ray-aligned frame: z along the ray, "up" roughly across the segment
        let mut up = d.cross(&(p[3] - p[0]));
        if up.norm_squared() < 1e-20 {
            let a = if d.x.abs() > 0.9 { V3::y() } else { V3::x() };
            up = d.cross(&a);
        }
        let right = up.normalize().cross(d).normalize();
        let new_up = d.cross(&right);
        let to_ray = |q: V3| {
            let r = q - o.coords;
            V3::new(r.dot(&right), r.dot(&new_up), r.dot(d))
        };
        let cp = [to_ray(p[0]), to_ray(p[1]), to_ray(p[2]), to_ray(p[3])];

        let max_w = 2.0 * self.max_radius();
        if !overlaps(&cp, 0.5 * max_w, t_max) {
            return None;
        }
        // Refinement depth from curvature vs width (PBRT-v4)
        let mut l0 = 0.0f32;
        for i in 0..2 {
            let dd = cp[i] - cp[i + 1] * 2.0 + cp[i + 2];
            l0 = l0.max(dd.x.abs().max(dd.y.abs()).max(dd.z.abs()));
        }
        let mut depth = 0;
        if l0 > 0.0 && max_w > 0.0 {
            // Allowed approximation error: 5% of the width (PBRT-v4), or a quarter of the
            // ray footprint at the segment's distance, whichever is larger
            let dist = cp[0].z.min(cp[1].z).min(cp[2].z).min(cp[3].z).max(0.0);
            let eps = (max_w * 0.05).max(0.25 * spread * dist);
            let x = 1.414_213_6 * 6.0 * l0 / (8.0 * eps);
            if x >= 1.0 {
                depth = ((x.log2().floor() as i32) / 2).clamp(0, 10);
            }
        }
        let mut t_best = t_max;
        let mut best = None;
        self.recurse(&cp, 0.0, 1.0, depth, d, &mut t_best, &mut best);
        best
    }

    #[allow(clippy::too_many_arguments)]
    fn recurse(&self, cp: &[V3; 4], u0: f32, u1: f32, depth: i32, d: &V3, t_best: &mut f32, best: &mut Option<(f32, f32, f32)>) {
        if depth > 0 {
            let s = subdivide(cp);
            let um = 0.5 * (u0 + u1);
            for (half, (a, b)) in [(0usize, (u0, um)), (3usize, (um, u1))] {
                let c = [s[half], s[half + 1], s[half + 2], s[half + 3]];
                let w = self.width_at(a).max(self.width_at(b)).max(self.width_at(0.5 * (a + b)));
                if overlaps(&c, 0.5 * w, *t_best) {
                    self.recurse(&c, a, b, depth - 1, d, t_best, best);
                }
            }
            return;
        }
        // Near-linear piece: test against the perpendiculars at both ends
        let edge0 = (cp[1].y - cp[0].y) * -cp[0].y + cp[0].x * (cp[0].x - cp[1].x);
        if edge0 < 0.0 {
            return;
        }
        let edge1 = (cp[2].y - cp[3].y) * -cp[3].y + cp[3].x * (cp[3].x - cp[2].x);
        if edge1 < 0.0 {
            return;
        }
        let seg = (cp[3].x - cp[0].x, cp[3].y - cp[0].y);
        let denom = seg.0 * seg.0 + seg.1 * seg.1;
        if denom == 0.0 {
            return;
        }
        let w = (-cp[0].x * seg.0 - cp[0].y * seg.1) / denom;
        let u = (u0 + (u1 - u0) * w).clamp(u0, u1);
        let mut hit_w = self.width_at(u);
        if self.oriented {
            hit_w *= self.normal_at(u).dot(d).abs();
        }
        let (pc, dpc) = eval(cp, w.clamp(0.0, 1.0));
        let dist2 = pc.x * pc.x + pc.y * pc.y;
        if dist2 > hit_w * hit_w * 0.25 || pc.z <= 1e-7 || pc.z >= *t_best {
            return;
        }
        let dist = dist2.sqrt();
        let side = dpc.x * -pc.y + pc.x * dpc.y;
        let half = if hit_w > 0.0 { dist / hit_w } else { 0.0 };
        let v = if side > 0.0 { 0.5 + half } else { 0.5 - half };
        *t_best = pc.z;
        *best = Some((pc.z, u, v));
    }

    /// Shading frame at a hit: (shading normal, geometric normal, tangent).
    /// `d` = ray direction in the same space. Ray-facing ribbons get a normal
    /// rotated across the width so they shade like round fibres.
    pub fn surface(&self, u: f32, v: f32, d: &V3) -> (V3, V3, V3) {
        let (_, dp) = eval(&self.cp, u);
        let t = if dp.norm_squared() > 0.0 { dp.normalize() } else { V3::y() };
        if self.oriented {
            let mut n = self.normal_at(u);
            if n.dot(d) > 0.0 {
                n = -n;
            }
            return (n, n, t);
        }
        let mut facing = -(d - t * t.dot(d));
        if facing.norm_squared() < 1e-12 {
            facing = t.cross(&if t.x.abs() > 0.9 { V3::y() } else { V3::x() });
        }
        let facing = facing.normalize();
        let b = t.cross(&facing);
        let theta = (v - 0.5) * std::f32::consts::PI;
        let n = (facing * theta.cos() + b * theta.sin()).normalize();
        (n, facing, t)
    }
}

/// Does the (ray-space) segment's width-grown box contain the ray (x = y = 0, 0 ≤ z ≤ t_max)?
fn overlaps(cp: &[V3; 4], r: f32, t_max: f32) -> bool {
    let (mut mnx, mut mxx, mut mny, mut mxy, mut mnz, mut mxz) = (cp[0].x, cp[0].x, cp[0].y, cp[0].y, cp[0].z, cp[0].z);
    for q in &cp[1..] {
        mnx = mnx.min(q.x);
        mxx = mxx.max(q.x);
        mny = mny.min(q.y);
        mxy = mxy.max(q.y);
        mnz = mnz.min(q.z);
        mxz = mxz.max(q.z);
    }
    mnx - r <= 0.0 && mxx + r >= 0.0 && mny - r <= 0.0 && mxy + r >= 0.0 && mxz + r >= 0.0 && mnz - r <= t_max
}

// ---------------------------------------------------------------------------
// UsdGeomBasisCurves → Bézier segments
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Basis {
    Linear,
    #[default]
    Bezier,
    Bspline,
    CatmullRom,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wrap {
    Nonperiodic,
    Periodic,
    Pinned,
}

/// One segment of one curve: indices of its (up to 4) points, possibly phantom
/// (negative / ≥ count for pinned curves), plus the vertex indices that carry its
/// start / end width.
pub struct SegIndex {
    pub pts: [isize; 4],
    pub ends: (usize, usize),
}

/// Segments of a curve with `n` points (UsdGeomBasisCurves rules).
pub fn segments(n: usize, basis: Basis, wrap: Wrap) -> Vec<SegIndex> {
    let n_i = n as isize;
    let clamp = |i: isize| i.clamp(0, n_i - 1) as usize;
    let wrapi = |i: isize| if wrap == Wrap::Periodic { i.rem_euclid(n_i) } else { i };
    let mut out = Vec::new();
    match basis {
        Basis::Linear => {
            let count = if wrap == Wrap::Periodic { n } else { n.saturating_sub(1) };
            for s in 0..count as isize {
                let (a, b) = (wrapi(s), wrapi(s + 1));
                out.push(SegIndex { pts: [a, b, 0, 0], ends: (a as usize, b as usize) });
            }
        }
        Basis::Bezier => {
            let count = if wrap == Wrap::Periodic { n / 3 } else { n.saturating_sub(1) / 3 };
            for s in 0..count as isize {
                let i = 3 * s;
                let pts = [wrapi(i), wrapi(i + 1), wrapi(i + 2), wrapi(i + 3)];
                out.push(SegIndex { pts, ends: (pts[0] as usize, pts[3] as usize) });
            }
        }
        Basis::Bspline | Basis::CatmullRom => {
            let (first, count) = match wrap {
                Wrap::Periodic => (0isize, n as isize),
                Wrap::Pinned => (-1, n as isize - 1),
                Wrap::Nonperiodic => (0, n as isize - 3),
            };
            for s in 0..count.max(0) {
                let j = first + s;
                let pts = [wrapi(j), wrapi(j + 1), wrapi(j + 2), wrapi(j + 3)];
                let ends = if wrap == Wrap::Periodic {
                    (pts[1] as usize, pts[2] as usize)
                } else {
                    (clamp(j + 1), clamp(j + 2))
                };
                out.push(SegIndex { pts, ends });
            }
        }
    }
    out
}

/// Fetch a curve point, synthesizing pinned phantom points
/// (P[-1] = 2·P[0] − P[1], P[n] = 2·P[n−1] − P[n−2]).
pub fn point(pts: &[V3], i: isize) -> V3 {
    let n = pts.len() as isize;
    if i < 0 {
        if n >= 2 { pts[0] * 2.0 - pts[1] } else { pts[0] }
    } else if i >= n {
        if n >= 2 { pts[(n - 1) as usize] * 2.0 - pts[(n - 2) as usize] } else { pts[(n - 1) as usize] }
    } else {
        pts[i as usize]
    }
}

/// Bézier control points for one segment in a given basis.
pub fn to_bezier(basis: Basis, p: [V3; 4]) -> [V3; 4] {
    match basis {
        Basis::Linear => [p[0], lerp(1.0 / 3.0, p[0], p[1]), lerp(2.0 / 3.0, p[0], p[1]), p[1]],
        Basis::Bezier => p,
        Basis::Bspline => [
            (p[0] + p[1] * 4.0 + p[2]) / 6.0,
            (p[1] * 2.0 + p[2]) / 3.0,
            (p[1] + p[2] * 2.0) / 3.0,
            (p[1] + p[2] * 4.0 + p[3]) / 6.0,
        ],
        Basis::CatmullRom => [p[1], p[1] + (p[2] - p[0]) / 6.0, p[2] - (p[3] - p[1]) / 6.0, p[2]],
    }
}

impl Basis {
    /// Vertices between consecutive segment windows.
    #[inline]
    pub fn step(self) -> u32 {
        match self {
            Basis::Bezier => 3,
            _ => 1,
        }
    }

    /// Vertices in one segment window.
    #[inline]
    pub fn window(self) -> u32 {
        match self {
            Basis::Linear => 2,
            _ => 4,
        }
    }

    /// Segments of a curve with `n` (already expanded) vertices.
    #[inline]
    pub fn segment_count(self, n: u32) -> u32 {
        match self {
            Basis::Linear => n.saturating_sub(1),
            Basis::Bezier => n.saturating_sub(1) / 3,
            _ => n.saturating_sub(3),
        }
    }

    /// Offsets (within a window) of the vertices at the segment's start and end.
    #[inline]
    pub fn end_vertices(self) -> (usize, usize) {
        match self {
            Basis::Linear => (0, 1),
            Basis::Bezier => (0, 3),
            _ => (1, 2),
        }
    }
}

/// Basis → Bézier conversion matrices: row `i` gives Bézier control value `i` as a
/// weighted sum of the four window vertices.
const BSPLINE_TO_BEZIER: [[f32; 4]; 4] = [
    [1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0, 0.0],
    [0.0, 4.0 / 6.0, 2.0 / 6.0, 0.0],
    [0.0, 2.0 / 6.0, 4.0 / 6.0, 0.0],
    [0.0, 1.0 / 6.0, 4.0 / 6.0, 1.0 / 6.0],
];
const CATMULL_ROM_TO_BEZIER: [[f32; 4]; 4] = [
    [0.0, 1.0, 0.0, 0.0],
    [-1.0 / 6.0, 1.0, 1.0 / 6.0, 0.0],
    [0.0, 1.0 / 6.0, 1.0, -1.0 / 6.0],
    [0.0, 0.0, 1.0, 0.0],
];
const LINEAR_TO_BEZIER: [[f32; 4]; 4] =
    [[1.0, 0.0, 0.0, 0.0], [2.0 / 3.0, 1.0 / 3.0, 0.0, 0.0], [1.0 / 3.0, 2.0 / 3.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]];

/// Convert a window of `[x, y, z, radius]` vertices to Bézier control points and
/// radii in one pass (one small matrix product; positions and radius share the
/// basis). Linear windows use their first two vertices.
#[inline]
pub fn window_to_bezier(basis: Basis, w: &[[f32; 4]]) -> ([V3; 4], [f32; 4]) {
    let m = match basis {
        Basis::Bezier => {
            let v = |i: usize| V3::new(w[i][0], w[i][1], w[i][2]);
            return ([v(0), v(1), v(2), v(3)], [w[0][3], w[1][3], w[2][3], w[3][3]]);
        }
        Basis::Bspline => &BSPLINE_TO_BEZIER,
        Basis::CatmullRom => &CATMULL_ROM_TO_BEZIER,
        Basis::Linear => &LINEAR_TO_BEZIER,
    };
    let n = w.len().min(4);
    let mut cp = [V3::zeros(); 4];
    let mut r = [0.0f32; 4];
    for i in 0..4 {
        let (mut x, mut y, mut z, mut rr) = (0.0, 0.0, 0.0, 0.0);
        for j in 0..n {
            let k = m[i][j];
            if k != 0.0 {
                x += k * w[j][0];
                y += k * w[j][1];
                z += k * w[j][2];
                rr += k * w[j][3];
            }
        }
        cp[i] = V3::new(x, y, z);
        r[i] = rr;
    }
    (cp, r)
}

/// Authored curve texture coordinates (`primvars:st`), stored at their native rate.
#[derive(Clone, Debug, Default)]
pub enum CurveSt {
    /// Not authored: hits report (position along the curve, position across the fibre)
    #[default]
    None,
    /// One value per curve (USD `uniform` / `constant`), e.g. the scalp UV at a hair's root
    PerCurve(Vec<[f32; 2]>),
    /// One value per stored curve vertex (USD `vertex` / `varying`), aligned with the
    /// vertex buffer including phantom and periodic vertices
    PerVertex(Vec<[f32; 2]>),
}

/// Evaluate a per-vertex 2D primvar over a segment window with the curve basis
/// (how USD interpolates vertex primvars on cubic curves).
pub fn eval_window2(basis: Basis, w: &[[f32; 2]], u: f32) -> [f32; 2] {
    match basis {
        Basis::Linear => [w[0][0] + (w[1][0] - w[0][0]) * u, w[0][1] + (w[1][1] - w[0][1]) * u],
        _ => {
            let v = |i: usize| V3::new(w[i][0], w[i][1], 0.0);
            let b = to_bezier(basis, [v(0), v(1), v(2), v(3)]);
            let (p, _) = eval(&b, u);
            [p.x, p.y]
        }
    }
}

/// Maximum BVH pieces per segment (all pieces reference the same vertices).
pub const MAX_PIECES: u32 = 3;

/// How many BVH pieces a segment gets: long, thin segments get tighter boxes.
pub fn pieces(cp: &[V3; 4], max_radius: f32) -> u32 {
    let len = (cp[1] - cp[0]).norm() + (cp[2] - cp[1]).norm() + (cp[3] - cp[2]).norm();
    if max_radius <= 0.0 {
        return MAX_PIECES;
    }
    ((len / (16.0 * max_radius)).ceil() as u32).clamp(1, MAX_PIECES)
}
