//! Hair: Chiang et al. 2016, "A Practical and Controllable Hair and Fur Model
//! for Production Path Tracing", as MaterialX's `chiang_hair_bsdf` (and pbrt,
//! whose implementation this follows): R, TT, TRT and a residual lobe, each a
//! longitudinal (d'Eon) and an azimuthal (trimmed logistic) term, with
//! absorption inside the fibre and the cuticle's tilt.
//!
//! The fibre's frame: x along it, y across the ribbon (where `h`, the offset
//! across the fibre in [-1, 1], grows), z the ribbon's normal (facing the
//! ray). Directions come in the shading frame and are taken into it.

use crate::geom::V3;
use std::f32::consts::PI;

/// Lobes with an azimuthal term (R, TT, TRT); then the residual.
const P_MAX: usize = 3;
const SQRT_PI_OVER_8: f32 = 0.626_657_07;

/// Soft hair (indirect bounces): the least longitudinal variance and
/// azimuthal scale a lobe keeps, about Roughness Along 0.35 and Around 0.45.
pub const SOFT_V: f32 = 0.09;
pub const SOFT_S: f32 = 0.2;

/// Offsets across the fibre a spread hair averages over (far field)
const NH: usize = 4;

/// Lobes: R, TT, TRT, the residual, and the medulla's scattered light (S)
const N_L: usize = P_MAX + 2;
const S: usize = P_MAX + 1;
/// The medulla's scattering, per unit of the fibre's radius: high (air
/// cells), so its size decides how much it scatters
const SIGMA_M: f32 = 4.0;
/// The scattered lobe's longitudinal variance: broad
const V_S: f32 = 0.6;

/// MaterialX `chiang_hair_bsdf`'s inputs.
#[derive(Clone, Copy, Debug)]
pub struct HairParams {
    /// R, TT, TRT (the residual takes TRT's)
    pub tint: [V3; 3],
    pub ior: f32,
    /// Per lobe (R, TT, TRT): longitudinal variance `v`, azimuthal logistic
    /// scale `s`, as `chiang_hair_roughness` makes them
    pub roughness: [[f32; 2]; 3],
    /// [0, 1]: 0.5 no tilt (MaterialX: mapped to [-π/2, π/2])
    pub cuticle_angle: f32,
    /// σa inside the fibre, per unit of its radius
    pub absorption: V3,
    /// The medulla's radius over the fibre's (0 none): fur's scattering core
    pub medulla: f32,
}

/// One hit's hair lobe, ready to evaluate.
#[derive(Clone, Copy, Debug)]
pub struct Hair {
    /// The fibre's frame in the shading frame's coordinates
    x: V3,
    y: V3,
    z: V3,
    /// Offsets across the fibre: the hit's, or `NH` spread over it (`n_h`)
    hs: [f32; NH],
    n_h: usize,
    eta: f32,
    sigma_a: V3,
    v: [f32; N_L],
    s: [f32; P_MAX],
    sin2k: [f32; 3],
    cos2k: [f32; 3],
    tint: [V3; N_L],
    medulla: f32,
}

impl Hair {
    /// At a hit: the fibre's tangent `t` and facing normal `n` (shading-frame
    /// coordinates), `h` across it. `spread`: averaged across the whole
    /// fibre (`NH` offsets stratified from `h`), as a fibre narrower than a
    /// pixel is seen: far less noise from where on it a sample lands.
    pub fn new(p: &HairParams, t: V3, n: V3, h: f32, spread: bool) -> Option<Hair> {
        let x = t.try_normalize(1e-8)?;
        let z = (n - x * x.dot(&n)).try_normalize(1e-8)?;
        let y = z.cross(&x);
        let h = h.clamp(-0.999, 0.999);
        let mut hs = [h; NH];
        let n_h = if spread { NH } else { 1 };
        if spread {
            let u = (h + 1.0) * 0.5;
            for (k, x) in hs.iter_mut().enumerate() {
                *x = (2.0 * (k as f32 + u) / NH as f32 - 1.0).clamp(-0.999, 0.999);
            }
        }
        let alpha = p.cuticle_angle * PI - PI / 2.0;
        let mut sin2k = [0.0; 3];
        let mut cos2k = [0.0; 3];
        sin2k[0] = alpha.sin();
        cos2k[0] = safe_sqrt(1.0 - sin2k[0] * sin2k[0]);
        for i in 1..3 {
            sin2k[i] = 2.0 * cos2k[i - 1] * sin2k[i - 1];
            cos2k[i] = cos2k[i - 1] * cos2k[i - 1] - sin2k[i - 1] * sin2k[i - 1];
        }
        let v = |k: usize| p.roughness[k][0].max(1e-4);
        let s = |k: usize| p.roughness[k][1].max(1e-4);
        Some(Hair {
            x,
            y,
            z,
            hs,
            n_h,
            eta: p.ior.max(1.0001),
            sigma_a: p.absorption.map(|a| a.max(0.0)),
            v: [v(0), v(1), v(2), v(2), V_S],
            s: [s(0), s(1), s(2)],
            sin2k,
            cos2k,
            tint: [p.tint[0], p.tint[1], p.tint[2], p.tint[2], p.tint[2]],
            medulla: p.medulla.clamp(0.0, 0.99),
        })
    }

    fn local(&self, w: &V3) -> V3 {
        V3::new(w.dot(&self.x), w.dot(&self.y), w.dot(&self.z))
    }

    fn world(&self, w: &V3) -> V3 {
        self.x * w.x + self.y * w.y + self.z * w.z
    }

    /// θ'o for lobe `p`, the cuticle's tilt applied: (sin, |cos|).
    fn tilted(&self, p: usize, sin_o: f32, cos_o: f32) -> (f32, f32) {
        let (s, c) = match p {
            0 => (sin_o * self.cos2k[1] - cos_o * self.sin2k[1], cos_o * self.cos2k[1] + sin_o * self.sin2k[1]),
            1 => (sin_o * self.cos2k[0] + cos_o * self.sin2k[0], cos_o * self.cos2k[0] - sin_o * self.sin2k[0]),
            2 => (sin_o * self.cos2k[2] + cos_o * self.sin2k[2], cos_o * self.cos2k[2] - sin_o * self.sin2k[2]),
            _ => (sin_o, cos_o),
        };
        (s, c.abs())
    }

    /// What's shared by eval, pdf and sampling for a view direction (fibre
    /// frame): sinθo, cosθo, φo, γt, and each lobe's attenuation.
    fn setup(&self, wo: &V3, h: f32) -> (f32, f32, f32, f32, [V3; N_L]) {
        let sin_o = wo.x.clamp(-1.0, 1.0);
        let cos_o = safe_sqrt(1.0 - sin_o * sin_o);
        let phi_o = wo.z.atan2(wo.y);
        let sin_t = sin_o / self.eta;
        let cos_t = safe_sqrt(1.0 - sin_t * sin_t);
        let etap = safe_sqrt(self.eta * self.eta - sin_o * sin_o) / cos_o.max(1e-6);
        let sin_gt = (h / etap).clamp(-1.0, 1.0);
        let cos_gt = safe_sqrt(1.0 - sin_gt * sin_gt);
        let gamma_t = sin_gt.asin();
        let tr = (-self.sigma_a * (2.0 * cos_gt / cos_t.max(1e-6))).map(f32::exp);
        let a = ap(cos_o, self.eta, h, tr);
        // The medulla (Yan 2015, simplified): each pass inside crosses the
        // core when its offset is under the core's radius; what scatters
        // there leaves TT, TRT and the rest for the broad lobe S
        let k = self.medulla;
        let tm = if k > 0.0 && sin_gt.abs() < k {
            (-SIGMA_M * 2.0 * safe_sqrt(k * k - sin_gt * sin_gt) / cos_t.max(1e-6)).exp()
        } else {
            1.0
        };
        let (t2, t3) = (tm * tm, tm * tm * tm);
        let scattered = a[1] * (1.0 - tm) + a[2] * (1.0 - t2) + a[3] * (1.0 - t3);
        (sin_o, cos_o, phi_o, gamma_t, [a[0], a[1] * tm, a[2] * t2, a[3] * t3, scattered])
    }

    /// f·|cosθi| (Rray's `eval`) by lobe: R, TT, TRT, residual; averaged
    /// over the offsets.
    pub fn eval_lobes(&self, wo: &V3, wi: &V3) -> [V3; N_L] {
        let (wo, wi) = (self.local(wo), self.local(wi));
        let mut out = [V3::zeros(); N_L];
        let w = 1.0 / self.n_h as f32;
        for &h in &self.hs[..self.n_h] {
            let gamma_o = h.asin();
            let (sin_o, cos_o, phi_o, gamma_t, ap) = self.setup(&wo, h);
            let sin_i = wi.x.clamp(-1.0, 1.0);
            let cos_i = safe_sqrt(1.0 - sin_i * sin_i);
            let phi = wi.z.atan2(wi.y) - phi_o;
            for p in 0..P_MAX {
                let (s_op, c_op) = self.tilted(p, sin_o, cos_o);
                let m = mp(cos_i, c_op, sin_i, s_op, self.v[p]);
                let n = np(phi, p, self.s[p], gamma_o, gamma_t);
                out[p] += ap[p].component_mul(&self.tint[p]) * (m * n * w);
            }
            for p in [P_MAX, S] {
                let m = mp(cos_i, cos_o, sin_i, sin_o, self.v[p]);
                out[p] += ap[p].component_mul(&self.tint[p]) * (m * w / (2.0 * PI));
            }
        }
        out
    }

    pub fn eval(&self, wo: &V3, wi: &V3) -> V3 {
        self.eval_lobes(wo, wi).iter().fold(V3::zeros(), |a, b| a + b)
    }

    /// Each lobe's chance to be sampled: its attenuation, tinted (a dark
    /// Specular Color samples R less).
    fn ap_pdf(&self, ap: &[V3; N_L]) -> [f32; N_L] {
        let mut y = [0.0; N_L];
        for (k, a) in ap.iter().enumerate() {
            y[k] = a.component_mul(&self.tint[k]).mean();
        }
        let sum: f32 = y.iter().sum();
        if sum <= 0.0 {
            return [1.0 / N_L as f32; N_L];
        }
        y.map(|v| v / sum)
    }

    pub fn pdf(&self, wo: &V3, wi: &V3) -> f32 {
        let (wo, wi) = (self.local(wo), self.local(wi));
        let mut total = 0.0;
        for &h in &self.hs[..self.n_h] {
            let gamma_o = h.asin();
            let (sin_o, cos_o, phi_o, gamma_t, ap) = self.setup(&wo, h);
            let pdf_p = self.ap_pdf(&ap);
            let sin_i = wi.x.clamp(-1.0, 1.0);
            let cos_i = safe_sqrt(1.0 - sin_i * sin_i);
            let phi = wi.z.atan2(wi.y) - phi_o;
            let mut pdf = 0.0;
            for p in 0..P_MAX {
                let (s_op, c_op) = self.tilted(p, sin_o, cos_o);
                pdf += mp(cos_i, c_op, sin_i, s_op, self.v[p]) * pdf_p[p] * np(phi, p, self.s[p], gamma_o, gamma_t);
            }
            for p in [P_MAX, S] {
                pdf += mp(cos_i, cos_o, sin_i, sin_o, self.v[p]) * pdf_p[p] / (2.0 * PI);
            }
            total += pdf;
        }
        total / self.n_h as f32
    }

    /// A direction (shading frame): `u2` picks the offset, then `u0` the
    /// lobe and its longitudinal angle with `u1`; `u2` the azimuth.
    pub fn sample(&self, wo: &V3, u0: f32, u1: f32, u2: f32) -> Option<V3> {
        let wo = self.local(wo);
        let k = ((u2 * self.n_h as f32) as usize).min(self.n_h - 1);
        let u2 = (u2 * self.n_h as f32 - k as f32).clamp(0.0, 0.99999);
        let h = self.hs[k];
        let gamma_o = h.asin();
        let (sin_o, cos_o, phi_o, gamma_t, ap) = self.setup(&wo, h);
        let pdf_p = self.ap_pdf(&ap);
        let (mut p, mut u0) = (S, u0);
        for (k, &q) in pdf_p.iter().enumerate().take(S) {
            if u0 < q {
                p = k;
                break;
            }
            u0 -= q;
        }
        u0 /= pdf_p[p].max(1e-8);
        let u0 = u0.clamp(1e-5, 1.0);
        let (s_op, c_op) = self.tilted(p, sin_o, cos_o);
        // Longitudinal (d'Eon)
        let v = self.v[p];
        let cos_theta = 1.0 + v * (u0 + (1.0 - u0) * (-2.0 / v).exp()).ln();
        let sin_theta = safe_sqrt(1.0 - cos_theta * cos_theta);
        let cos_phi = (2.0 * PI * u1).cos();
        let sin_i = (-cos_theta * s_op + sin_theta * cos_phi * c_op).clamp(-1.0, 1.0);
        let cos_i = safe_sqrt(1.0 - sin_i * sin_i);
        // Azimuthal
        let dphi = if p < P_MAX {
            phi_of(p, gamma_o, gamma_t) + sample_trimmed_logistic(u2, self.s[p], -PI, PI)
        } else {
            2.0 * PI * u2
        };
        let phi_i = phi_o + dphi;
        let wi = V3::new(sin_i, cos_i * phi_i.cos(), cos_i * phi_i.sin());
        Some(self.world(&wi))
    }

    /// A guess of its reflectance, to weigh it among other lobes.
    pub fn albedo(&self) -> f32 {
        let (_, _, _, _, ap) = self.setup(&V3::new(0.0, 0.0, 1.0), self.hs[0]);
        ap.iter().zip(&self.tint).map(|(a, t)| a.component_mul(t).mean()).sum::<f32>().clamp(0.05, 1.0)
    }
}

fn safe_sqrt(x: f32) -> f32 {
    x.max(0.0).sqrt()
}

/// Attenuation of each lobe: Fresnel at the cuticle, absorption `tr` per pass.
fn ap(cos_o: f32, eta: f32, h: f32, tr: V3) -> [V3; P_MAX + 1] {
    let cos_go = safe_sqrt(1.0 - h * h);
    let f = fresnel(cos_o * cos_go, eta);
    let a0 = V3::repeat(f);
    let a1 = tr * ((1.0 - f) * (1.0 - f));
    let a2 = a1.component_mul(&tr) * f;
    let denom = (V3::repeat(1.0) - tr * f).map(|d| d.max(1e-4));
    let a3 = (a2.component_mul(&tr) * f).component_div(&denom);
    [a0, a1, a2, a3]
}

/// Unpolarised dielectric Fresnel from outside (n = 1) into `eta`.
fn fresnel(cos_i: f32, eta: f32) -> f32 {
    let cos_i = cos_i.clamp(0.0, 1.0);
    let sin_t = safe_sqrt(1.0 - cos_i * cos_i) / eta;
    if sin_t >= 1.0 {
        return 1.0;
    }
    let cos_t = safe_sqrt(1.0 - sin_t * sin_t);
    let rs = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    let rp = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    (rs * rs + rp * rp) / 2.0
}

/// d'Eon's longitudinal scattering, variance `v`.
fn mp(cos_i: f32, cos_o: f32, sin_i: f32, sin_o: f32, v: f32) -> f32 {
    let a = cos_i * cos_o / v;
    let b = sin_i * sin_o / v;
    let m = if v <= 0.1 {
        (log_i0(a) - b - 1.0 / v + 0.6931 + (1.0 / (2.0 * v)).ln()).exp()
    } else {
        (-b).exp() * i0(a) / ((1.0 / v).sinh() * 2.0 * v)
    };
    if m.is_finite() {
        m
    } else {
        0.0
    }
}

fn i0(x: f32) -> f32 {
    let (mut val, mut x2i, mut ifact, mut i4) = (0.0f32, 1.0f32, 1.0f32, 1.0f32);
    for i in 0..10 {
        if i > 1 {
            ifact *= i as f32;
        }
        val += x2i / (i4 * ifact * ifact);
        x2i *= x * x;
        i4 *= 4.0;
    }
    val
}

fn log_i0(x: f32) -> f32 {
    if x > 12.0 {
        x + 0.5 * (-(2.0 * PI).ln() + (1.0 / x).ln() + 1.0 / (8.0 * x))
    } else {
        i0(x).ln()
    }
}

/// The azimuth lobe `p` leaves at.
fn phi_of(p: usize, gamma_o: f32, gamma_t: f32) -> f32 {
    2.0 * p as f32 * gamma_t - 2.0 * gamma_o + p as f32 * PI
}

fn np(phi: f32, p: usize, s: f32, gamma_o: f32, gamma_t: f32) -> f32 {
    let mut d = phi - phi_of(p, gamma_o, gamma_t);
    while d > PI {
        d -= 2.0 * PI;
    }
    while d < -PI {
        d += 2.0 * PI;
    }
    trimmed_logistic(d, s, -PI, PI)
}

fn logistic(x: f32, s: f32) -> f32 {
    let x = x.abs();
    let e = (-x / s).exp();
    e / (s * (1.0 + e) * (1.0 + e))
}

fn logistic_cdf(x: f32, s: f32) -> f32 {
    1.0 / (1.0 + (-x / s).exp())
}

fn trimmed_logistic(x: f32, s: f32, a: f32, b: f32) -> f32 {
    logistic(x, s) / (logistic_cdf(b, s) - logistic_cdf(a, s))
}

fn sample_trimmed_logistic(u: f32, s: f32, a: f32, b: f32) -> f32 {
    let k = logistic_cdf(b, s) - logistic_cdf(a, s);
    let x = -s * (1.0 / (u * k + logistic_cdf(a, s)) - 1.0).ln();
    x.clamp(a, b)
}

/// MaterialX `chiang_hair_roughness`: (v, s) for R, TT, TRT from
/// longitudinal and azimuthal roughness in [0, 1], TT and TRT's longitudinal
/// scaled (pbrt's ¼ and 4 at the defaults 0.5 and 2).
pub fn roughness(longitudinal: f32, azimuthal: f32, scale_tt: f32, scale_trt: f32) -> [[f32; 2]; 3] {
    let (lr, ar) = (longitudinal.clamp(0.001, 1.0), azimuthal.clamp(0.001, 1.0));
    let v = 0.726 * lr + 0.812 * lr * lr + 3.7 * lr.powi(20);
    let v = v * v;
    let s = SQRT_PI_OVER_8 * (0.265 * ar + 1.194 * ar * ar + 5.372 * ar.powi(22));
    [[v, s], [v * scale_tt * scale_tt, s], [v * scale_trt * scale_trt, s]]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn white(r: f32) -> Hair {
        white_fur(r, 0.0)
    }

    fn white_fur(r: f32, medulla: f32) -> Hair {
        let p = HairParams {
            tint: [V3::repeat(1.0); 3],
            medulla,
            ior: 1.55,
            roughness: roughness(r, r, 0.5, 2.0),
            cuticle_angle: 0.5,
            absorption: V3::zeros(),
        };
        Hair::new(&p, V3::x(), V3::z(), 0.3, false).unwrap()
    }

    /// Spread over the fibre, a hair is its offsets' average.
    #[test]
    fn spread_is_the_average_across_the_fibre() {
        let p = HairParams {
            tint: [V3::repeat(1.0); 3],
            medulla: 0.0,
            ior: 1.55,
            roughness: roughness(0.3, 0.3, 0.5, 2.0),
            cuticle_angle: 0.517,
            absorption: V3::new(0.4, 0.8, 1.6),
        };
        for (wo, wi) in [
            (V3::new(0.3, 0.2, 0.9), V3::new(-0.2, 0.5, 0.6)),
            (V3::new(0.3, 0.2, 0.9), V3::new(0.1, -0.9, -0.3)),
            (V3::new(0.3, 0.2, 0.9), V3::new(-0.4, 0.1, -0.8)),
            // Seen square on, lit from behind (the test groom's sun)
            (V3::new(0.0, 0.0, 1.0), V3::new(0.342, 0.321, -0.883)),
            (V3::new(0.0, 0.0, 1.0), V3::new(0.342, -0.321, -0.883)),
        ] {
            let (wo, wi) = (wo.normalize(), wi.normalize());
            let n = 4096;
            let mut near = V3::zeros();
            for k in 0..n {
                let h = -1.0 + 2.0 * (k as f32 + 0.5) / n as f32;
                near += Hair::new(&p, V3::x(), V3::z(), h, false).unwrap().eval(&wo, &wi) / n as f32;
            }
            let mut far = V3::zeros();
            for k in 0..64 {
                let h = -1.0 + 2.0 * (k as f32 + 0.5) / 64.0;
                far += Hair::new(&p, V3::x(), V3::z(), h, true).unwrap().eval(&wo, &wi) / 64.0;
            }
            assert!((near - far).norm() < 0.02 * near.norm().max(1e-3), "{near:?} {far:?}");
        }
    }

    /// Without absorption, a fibre scatters all the light that reaches it
    /// (a white furnace): ∫ f·|cos| dωi = 1, by sampling.
    #[test]
    fn a_white_fibre_keeps_its_energy() {
        for (r, m) in [(0.2f32, 0.0), (0.4, 0.0), (0.7, 0.0), (0.3, 0.5), (0.4, 0.9)] {
            let h = white_fur(r, m);
            let wo = V3::new(0.3, 0.2, 0.9).normalize();
            let n = 200_000;
            let mut sum = 0.0f64;
            let mut seed = 1u32;
            let mut rnd = || {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                (seed as f32) / (u32::MAX as f32)
            };
            for _ in 0..n {
                let (a, b, c) = (rnd(), rnd(), rnd());
                let Some(wi) = h.sample(&wo, a, b, c) else { continue };
                let pdf = h.pdf(&wo, &wi);
                if pdf > 0.0 {
                    sum += (h.eval(&wo, &wi).mean() / pdf) as f64;
                }
            }
            let e = sum / n as f64;
            assert!((e - 1.0).abs() < 0.05, "roughness {r}, medulla {m}: {e}");
        }
    }

    /// Sampling matches the pdf: E[f/pdf] over sampled directions is ∫f,
    /// near and spread.
    #[test]
    fn sampling_matches_eval() {
        let p = HairParams {
            tint: [V3::repeat(1.0); 3],
            ior: 1.55,
            roughness: roughness(0.25, 0.3, 0.5, 2.0),
            cuticle_angle: 0.517,
            absorption: V3::new(0.2, 0.4, 0.9),
            medulla: 0.0,
        };
        let mut seed = 7u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32) / (u32::MAX as f32)
        };
        let wo = V3::new(0.2, 0.3, 0.93).normalize();
        for spread in [false, true] {
            let n = 400_000;
            let (mut by_sampling, mut by_sphere) = (0.0f64, 0.0f64);
            for _ in 0..n {
                let h = 2.0 * rnd() - 1.0;
                let hair = Hair::new(&p, V3::x(), V3::z(), h, spread).unwrap();
                let (a, b, c) = (rnd(), rnd(), rnd());
                if let Some(wi) = hair.sample(&wo, a, b, c) {
                    let pdf = hair.pdf(&wo, &wi);
                    if pdf > 0.0 {
                        by_sampling += (hair.eval(&wo, &wi).mean() / pdf) as f64;
                    }
                }
                // Uniform on the sphere: pdf 1/4π
                let z = 2.0 * rnd() - 1.0;
                let phi = 2.0 * PI * rnd();
                let r = (1.0 - z * z).max(0.0).sqrt();
                let wi = V3::new(r * phi.cos(), r * phi.sin(), z);
                by_sphere += (hair.eval(&wo, &wi).mean() * 4.0 * PI) as f64;
            }
            let (a, b) = (by_sampling / n as f64, by_sphere / n as f64);
            assert!((a - b).abs() < 0.03 * b, "spread {spread}: sampled {a}, sphere {b}");
        }
    }
}
