//! Light shapes: sampling (by solid angle where practical), PDFs and ray intersection.
//!
//! * rect: spherical rectangle sampling (Ureña, Fajardo & King 2013), area fallback
//! * sphere: spherical cap sampling from outside, area sampling from inside
//! * disk / cylinder: area sampling converted to solid angle
//! * point: delta

use std::f32::consts::PI;

use crate::scene::{P3, V3};

#[derive(Clone, Debug)]
pub enum Shape {
    Point { pos: P3 },
    Sphere { center: P3, radius: f32 },
    /// Corner `s`, full edge vectors `ex`, `ey`; one-sided along `n`
    Rect { s: P3, ex: V3, ey: V3, n: V3, area: f32 },
    /// Centre, semi-axis vectors; one-sided along `n`
    Disk { center: P3, ex: V3, ey: V3, n: V3, area: f32 },
    /// Centre, half-length axis vector, radius vectors (emits outward from the side)
    Cylinder { center: P3, axis: V3, ry: V3, rz: V3, area: f32 },
}

/// A point on a light: position, surface normal, solid-angle pdf from the shading point.
pub struct ShapeSample {
    pub p: P3,
    pub n: V3,
    pub pdf: f32,
}

fn concentric_disk(u: [f32; 2]) -> (f32, f32) {
    let (a, b) = (2.0 * u[0] - 1.0, 2.0 * u[1] - 1.0);
    if a == 0.0 && b == 0.0 {
        return (0.0, 0.0);
    }
    let (r, theta) = if a.abs() > b.abs() { (a, PI / 4.0 * (b / a)) } else { (b, PI / 2.0 - PI / 4.0 * (a / b)) };
    (r * theta.cos(), r * theta.sin())
}

/// Area pdf → solid-angle pdf at `p` for a light point `q` with normal `n`.
#[inline]
fn area_to_solid(p: &P3, q: &P3, n: &V3, area: f32) -> f32 {
    let d = q - p;
    let dist2 = d.norm_squared();
    let cos = n.dot(&d).abs() / dist2.sqrt().max(1e-12);
    if cos <= 1e-7 || area <= 0.0 {
        return 0.0;
    }
    dist2 / (cos * area)
}

/// Spherical rectangle setup (Ureña et al. 2013) for rectangle (s, ex, ey) seen from `o`.
struct SphQuad {
    o: P3,
    x: V3,
    y: V3,
    z: V3,
    z0: f32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    b0: f32,
    b1: f32,
    k: f32,
    solid_angle: f32,
}

impl SphQuad {
    fn new(s: &P3, ex: &V3, ey: &V3, o: &P3) -> Option<SphQuad> {
        let (exl, eyl) = (ex.norm(), ey.norm());
        if exl <= 0.0 || eyl <= 0.0 || ex.dot(ey).abs() > 1e-3 * exl * eyl {
            return None; // degenerate or not a rectangle: caller falls back to area sampling
        }
        let x = ex / exl;
        let y = ey / eyl;
        let mut z = x.cross(&y);
        let d = s - o;
        let mut z0 = d.dot(&z);
        if z0 > 0.0 {
            z = -z;
            z0 = -z0;
        }
        if z0.abs() < 1e-6 {
            return None; // in the plane of the rectangle
        }
        let (x0, y0) = (d.dot(&x), d.dot(&y));
        let (x1, y1) = (x0 + exl, y0 + eyl);
        let v00 = V3::new(x0, y0, z0);
        let v01 = V3::new(x0, y1, z0);
        let v10 = V3::new(x1, y0, z0);
        let v11 = V3::new(x1, y1, z0);
        let n0 = v00.cross(&v10).normalize();
        let n1 = v10.cross(&v11).normalize();
        let n2 = v11.cross(&v01).normalize();
        let n3 = v01.cross(&v00).normalize();
        let g0 = (-n0.dot(&n1)).clamp(-1.0, 1.0).acos();
        let g1 = (-n1.dot(&n2)).clamp(-1.0, 1.0).acos();
        let g2 = (-n2.dot(&n3)).clamp(-1.0, 1.0).acos();
        let g3 = (-n3.dot(&n0)).clamp(-1.0, 1.0).acos();
        let k = 2.0 * PI - g2 - g3;
        let solid_angle = g0 + g1 - k;
        if !(solid_angle > 1e-5) || !solid_angle.is_finite() {
            return None; // too small / far: area sampling is just as good and more stable
        }
        Some(SphQuad { o: *o, x, y, z, z0, x0, y0, x1, y1, b0: n0.z, b1: n2.z, k, solid_angle })
    }

    fn sample(&self, u: [f32; 2]) -> P3 {
        let au = u[0] * self.solid_angle + self.k;
        let fu = (au.cos() * self.b0 - self.b1) / au.sin();
        let cu = (1.0 / (fu * fu + self.b0 * self.b0).sqrt()).copysign(fu).clamp(-1.0, 1.0);
        let xu = (-(cu * self.z0) / (1.0 - cu * cu).max(1e-12).sqrt()).clamp(self.x0, self.x1);
        let d = (xu * xu + self.z0 * self.z0).sqrt();
        let h0 = self.y0 / (d * d + self.y0 * self.y0).sqrt();
        let h1 = self.y1 / (d * d + self.y1 * self.y1).sqrt();
        let hv = h0 + u[1] * (h1 - h0);
        let hv2 = hv * hv;
        let yv = if hv2 < 1.0 - 1e-6 { hv * d / (1.0 - hv2).sqrt() } else { self.y1 };
        self.o + self.x * xu + self.y * yv + self.z * self.z0
    }
}

impl Shape {
    pub fn is_delta(&self) -> bool {
        matches!(self, Shape::Point { .. })
    }

    /// Axis-aligned bounds.
    pub fn bounds(&self) -> (P3, P3) {
        let pts: Vec<P3> = match self {
            Shape::Point { pos } => vec![*pos],
            Shape::Sphere { center, radius } => {
                let r = V3::repeat(*radius);
                vec![center - r, center + r]
            }
            Shape::Rect { s, ex, ey, .. } => vec![*s, s + ex, s + ey, s + ex + ey],
            Shape::Disk { center, ex, ey, .. } => vec![center + ex + ey, center + ex - ey, center - ex + ey, center - ex - ey],
            Shape::Cylinder { center, axis, ry, rz, .. } => {
                let mut v = Vec::with_capacity(8);
                for a in [-1.0f32, 1.0] {
                    for b in [-1.0f32, 1.0] {
                        for c in [-1.0f32, 1.0] {
                            v.push(center + axis * a + ry * b + rz * c);
                        }
                    }
                }
                v
            }
        };
        let mut mn = pts[0];
        let mut mx = pts[0];
        for q in &pts[1..] {
            mn = mn.inf(q);
            mx = mx.sup(q);
        }
        (mn, mx)
    }

    pub fn area(&self) -> f32 {
        match self {
            Shape::Point { .. } => 0.0,
            Shape::Sphere { radius, .. } => 4.0 * PI * radius * radius,
            Shape::Rect { area, .. } | Shape::Disk { area, .. } | Shape::Cylinder { area, .. } => *area,
        }
    }

    /// Sample a point on the light as seen from `p`.
    pub fn sample(&self, p: &P3, u: [f32; 2]) -> Option<ShapeSample> {
        match self {
            Shape::Point { pos } => Some(ShapeSample { p: *pos, n: (p - pos).normalize(), pdf: 1.0 }),
            Shape::Sphere { center, radius } => {
                let r = *radius;
                let d2 = (center - p).norm_squared();
                if d2 <= r * r {
                    // Inside: uniform area
                    let z = 1.0 - 2.0 * u[0];
                    let s = (1.0 - z * z).max(0.0).sqrt();
                    let phi = 2.0 * PI * u[1];
                    let n = V3::new(s * phi.cos(), s * phi.sin(), z);
                    let q = center + n * r;
                    let pdf = area_to_solid(p, &q, &n, 4.0 * PI * r * r);
                    return (pdf > 0.0).then_some(ShapeSample { p: q, n, pdf });
                }
                // Outside: sample the cone of directions subtended by the sphere (PBRT-v4)
                let sin2_max = r * r / d2;
                let sin_max = sin2_max.sqrt();
                let cos_max = (1.0 - sin2_max).max(0.0).sqrt();
                let one_minus = if sin2_max < 0.000_685_23 { sin2_max / 2.0 } else { 1.0 - cos_max };
                let cos_t = (cos_max - 1.0) * u[0] + 1.0;
                let sin2_t = (1.0 - cos_t * cos_t).max(0.0);
                let cos_alpha = sin2_t / sin_max + cos_t * (1.0 - sin2_t / sin2_max).max(0.0).sqrt();
                let sin_alpha = (1.0 - cos_alpha * cos_alpha).max(0.0).sqrt();
                let phi = 2.0 * PI * u[1];
                let wc = (center - p).normalize();
                let (t1, t2) = basis(&wc);
                let w = t1 * (sin_alpha * phi.cos()) + t2 * (sin_alpha * phi.sin()) + wc * cos_alpha;
                let n = -w;
                Some(ShapeSample { p: center + n * r, n, pdf: 1.0 / (2.0 * PI * one_minus) })
            }
            Shape::Rect { s, ex, ey, n, area } => {
                if let Some(sq) = SphQuad::new(s, ex, ey, p) {
                    return Some(ShapeSample { p: sq.sample(u), n: *n, pdf: 1.0 / sq.solid_angle });
                }
                let q = s + ex * u[0] + ey * u[1];
                let pdf = area_to_solid(p, &q, n, *area);
                (pdf > 0.0).then_some(ShapeSample { p: q, n: *n, pdf })
            }
            Shape::Disk { center, ex, ey, n, area } => {
                let (a, b) = concentric_disk(u);
                let q = center + ex * a + ey * b;
                let pdf = area_to_solid(p, &q, n, *area);
                (pdf > 0.0).then_some(ShapeSample { p: q, n: *n, pdf })
            }
            Shape::Cylinder { center, axis, ry, rz, area } => {
                let x = 2.0 * u[0] - 1.0;
                let phi = 2.0 * PI * u[1];
                let radial = ry * phi.cos() + rz * phi.sin();
                let q = center + axis * x + radial;
                let n = radial.normalize();
                let pdf = area_to_solid(p, &q, &n, *area);
                (pdf > 0.0).then_some(ShapeSample { p: q, n, pdf })
            }
        }
    }

    /// Solid-angle pdf of `sample` producing light point `q` (normal `n`) from `p`.
    /// Must mirror the technique `sample` picks.
    pub fn pdf(&self, p: &P3, q: &P3, n: &V3) -> f32 {
        match self {
            Shape::Point { .. } => 0.0,
            Shape::Sphere { center, radius } => {
                let r = *radius;
                let d2 = (center - p).norm_squared();
                if d2 <= r * r {
                    return area_to_solid(p, q, n, 4.0 * PI * r * r);
                }
                let sin2_max = r * r / d2;
                let one_minus = if sin2_max < 0.000_685_23 { sin2_max / 2.0 } else { 1.0 - (1.0 - sin2_max).max(0.0).sqrt() };
                1.0 / (2.0 * PI * one_minus)
            }
            Shape::Rect { s, ex, ey, n: ln, area } => match SphQuad::new(s, ex, ey, p) {
                Some(sq) => 1.0 / sq.solid_angle,
                None => area_to_solid(p, q, ln, *area),
            },
            Shape::Disk { area, n: ln, .. } => area_to_solid(p, q, ln, *area),
            Shape::Cylinder { area, .. } => area_to_solid(p, q, n, *area),
        }
    }

    /// Ray hit on the light surface before `t_max`: (t, point, normal).
    pub fn intersect(&self, o: &P3, d: &V3, t_max: f32) -> Option<(f32, P3, V3)> {
        match self {
            Shape::Point { .. } => None,
            Shape::Sphere { center, radius } => {
                let oc = o - center;
                let b = oc.dot(d);
                let c = oc.norm_squared() - radius * radius;
                let disc = b * b - c;
                if disc < 0.0 {
                    return None;
                }
                let sq = disc.sqrt();
                let mut t = -b - sq;
                if t <= 1e-6 {
                    t = -b + sq;
                }
                if t <= 1e-6 || t >= t_max {
                    return None;
                }
                let q = o + d * t;
                Some((t, q, (q - center) / *radius))
            }
            Shape::Rect { s, ex, ey, n, .. } => {
                let t = plane_t(o, d, s, n, t_max)?;
                let q = o + d * t;
                let rel = q - s;
                let (a, b) = (rel.dot(ex) / ex.norm_squared(), rel.dot(ey) / ey.norm_squared());
                ((0.0..=1.0).contains(&a) && (0.0..=1.0).contains(&b)).then_some((t, q, *n))
            }
            Shape::Disk { center, ex, ey, n, .. } => {
                let t = plane_t(o, d, center, n, t_max)?;
                let q = o + d * t;
                let rel = q - center;
                let (a, b) = (rel.dot(ex) / ex.norm_squared(), rel.dot(ey) / ey.norm_squared());
                (a * a + b * b <= 1.0).then_some((t, q, *n))
            }
            Shape::Cylinder { center, axis, ry, rz, .. } => {
                let half = axis.norm();
                if half <= 0.0 {
                    return None;
                }
                let a = axis / half;
                let r = 0.5 * (ry.norm() + rz.norm());
                let oc = o - center;
                let dp = d - a * d.dot(&a);
                let op = oc - a * oc.dot(&a);
                let qa = dp.norm_squared();
                if qa < 1e-12 {
                    return None;
                }
                let qb = 2.0 * op.dot(&dp);
                let qc = op.norm_squared() - r * r;
                let disc = qb * qb - 4.0 * qa * qc;
                if disc < 0.0 {
                    return None;
                }
                let sq = disc.sqrt();
                for t in [(-qb - sq) / (2.0 * qa), (-qb + sq) / (2.0 * qa)] {
                    if t > 1e-6 && t < t_max {
                        let q = o + d * t;
                        let along = (q - center).dot(&a);
                        if along.abs() <= half {
                            let n = ((q - center) - a * along).normalize();
                            return Some((t, q, n));
                        }
                    }
                }
                None
            }
        }
    }
}

fn plane_t(o: &P3, d: &V3, on: &P3, n: &V3, t_max: f32) -> Option<f32> {
    let denom = n.dot(d);
    if denom.abs() < 1e-9 {
        return None;
    }
    let t = (on - o).dot(n) / denom;
    (t > 1e-6 && t < t_max).then_some(t)
}

/// Orthonormal pair perpendicular to a unit vector.
pub fn basis(w: &V3) -> (V3, V3) {
    let a = if w.x.abs() > 0.9 { V3::y() } else { V3::x() };
    let t1 = w.cross(&a).normalize();
    (t1, w.cross(&t1))
}
