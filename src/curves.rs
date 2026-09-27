//! Curve primitives (UsdGeomBasisCurves): hair, fur, grass.
//!
//! Every USD curve is converted to cubic Bézier segments ([`CurveSeg`]), which
//! live in a BLAS next to triangles and spheres. Intersection follows PBRT-v4's
//! `Curve`: project the segment into a ray-aligned frame, recursively subdivide
//! to a depth derived from its curvature and width, and test the resulting
//! near-linear piece against the (interpolated) width.
//!
//! * ray-facing ribbons (no normals authored): shaded with a rounded normal, so
//!   they read as round fibres; the default for hair and fur
//! * oriented ribbons (USD `normals`): width follows the ribbon's facing, e.g. grass

use crate::scene::{P3, V3};

/// One cubic Bézier curve segment in its BLAS's local space.
#[derive(Clone, Copy, Debug)]
pub struct CurveSeg {
    pub cp: [[f32; 3]; 4],
    /// Width at the segment start / end
    pub width: [f32; 2],
    /// Ribbon normals at start / end (used when `oriented`)
    pub normal: [[f32; 3]; 2],
    pub oriented: bool,
    /// Parametric range of this segment along the whole curve (0 = root, 1 = tip)
    pub u: [f32; 2],
}

#[inline]
fn v3(a: [f32; 3]) -> V3 {
    V3::new(a[0], a[1], a[2])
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

impl CurveSeg {
    fn points(&self) -> [V3; 4] {
        [v3(self.cp[0]), v3(self.cp[1]), v3(self.cp[2]), v3(self.cp[3])]
    }

    /// Bounds: convex hull of the control points grown by half the maximum width.
    pub fn bounds(&self) -> (P3, P3) {
        let p = self.points();
        let mut mn = p[0];
        let mut mx = p[0];
        for q in &p[1..] {
            mn = mn.inf(q);
            mx = mx.sup(q);
        }
        let r = V3::repeat(0.5 * self.width[0].max(self.width[1]));
        (P3::from(mn - r), P3::from(mx + r))
    }

    /// The part of this segment between local parameters `a` and `b` (0..1).
    pub fn split(&self, a: f32, b: f32) -> CurveSeg {
        let p = self.points();
        let c = [blossom(&p, a, a, a), blossom(&p, a, a, b), blossom(&p, a, b, b), blossom(&p, b, b, b)];
        let w = |t: f32| self.width[0] + (self.width[1] - self.width[0]) * t;
        let n = |t: f32| {
            let v = lerp(t, v3(self.normal[0]), v3(self.normal[1]));
            let l = v.norm();
            if l > 0.0 { v / l } else { v }
        };
        let (na, nb) = (n(a), n(b));
        let du = self.u[1] - self.u[0];
        CurveSeg {
            cp: c.map(|q| [q.x, q.y, q.z]),
            width: [w(a), w(b)],
            normal: [[na.x, na.y, na.z], [nb.x, nb.y, nb.z]],
            oriented: self.oriented,
            u: [self.u[0] + du * a, self.u[0] + du * b],
        }
    }

    #[inline]
    fn width_at(&self, u: f32) -> f32 {
        self.width[0] + (self.width[1] - self.width[0]) * u
    }

    #[inline]
    fn normal_at(&self, u: f32) -> V3 {
        let v = lerp(u, v3(self.normal[0]), v3(self.normal[1]));
        let l = v.norm();
        if l > 0.0 { v / l } else { V3::z() }
    }

    /// Ray/curve intersection. `d` must be normalized. Returns (t, u, v) with `u`
    /// local to this segment (0..1) and `v` across the width (0..1, 0.5 = centre).
    pub fn intersect(&self, o: &P3, d: &V3, t_max: f32) -> Option<(f32, f32, f32)> {
        let p = self.points();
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

        let max_w = self.width[0].max(self.width[1]);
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
            let eps = max_w * 0.05;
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
                let w = self.width_at(a).max(self.width_at(b));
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
        // Closest point of the piece's chord to the ray (the origin in ray space)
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
        let (_, dp) = eval(&self.points(), u);
        let t = if dp.norm_squared() > 0.0 { dp.normalize() } else { V3::y() };
        if self.oriented {
            let mut n = self.normal_at(u);
            if n.dot(d) > 0.0 {
                n = -n;
            }
            return (n, n, t);
        }
        // Normal facing the ray, perpendicular to the tangent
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

    /// Global parameter along the whole curve for a local `u`.
    pub fn curve_u(&self, u: f32) -> f32 {
        self.u[0] + (self.u[1] - self.u[0]) * u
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Basis {
    Linear,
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

/// How many pieces to split a segment into so BVH boxes stay tight.
pub fn pieces(cp: &[V3; 4], max_width: f32) -> usize {
    let len = (cp[1] - cp[0]).norm() + (cp[2] - cp[1]).norm() + (cp[3] - cp[2]).norm();
    if max_width <= 0.0 {
        return 8;
    }
    ((len / (4.0 * max_width)).ceil() as usize).clamp(1, 8)
}
