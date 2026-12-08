//! Subsurface scattering by random walk (as Arnold's `randomwalk` and
//! Cycles'): the light goes into the mesh, scatters inside it and comes out
//! somewhere else. A material's subsurface part is taken out of its surface
//! BSDF and given to the walk (`integrator::path`).
//!
//! From colour and radius to a medium: Chiang, Kutz & Burley 2016,
//! "Practical and controllable subsurface scattering for production path
//! tracing" (as Cycles maps them): the colour is the albedo after many
//! bounces, the radius the mean free path.

use crate::geom::V3;
use std::f32::consts::PI;

/// A hit's subsurface part.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Subsurface {
    /// Its share of the surface (what the BSDF gave up for it)
    pub weight: V3,
    /// Albedo after many bounces
    pub color: V3,
    /// Mean free path per channel (scene units)
    pub radius: V3,
    /// Henyey-Greenstein anisotropy, in (-1, 1)
    pub g: f32,
    /// The surface it is entered through: its IOR and roughness. The way in
    /// is refracted through it (as Cycles since 4.0); `None`, a cosine about
    /// the inward normal (a diffuse transmission)
    pub entry: Option<(f32, crate::shading::microfacet::Ggx)>,
}

impl Subsurface {
    /// (σt, single-scattering albedo) per channel. The albedo is the one whose
    /// walk, entered as this one is (refracted through its surface's IOR, or
    /// diffusely), comes back out as its colour (`remap`): the mapping alone
    /// assumes a diffuse way in, and a refracted one goes deeper and loses 10
    /// to 13% at skin's colours. The distance keeps the colour asked.
    pub fn medium(&self) -> (V3, V3) {
        let mut sigma_t = V3::zeros();
        let mut alpha = V3::zeros();
        let eta = self.entry.map_or(1.0, |(eta, _)| eta);
        for i in 0..3 {
            let c = self.color[i].clamp(0.0, 0.999);
            let ask = remap(c, eta);
            let a = 1.0 - (ask * (-5.09406 + ask * (2.61188 - ask * 4.31805))).exp();
            let s = 1.9 - c + 3.5 * (c - 0.8) * (c - 0.8);
            sigma_t[i] = 1.0 / (self.radius[i].max(1e-6) * s).max(1e-12);
            alpha[i] = a.clamp(0.0, 0.9999);
        }
        (sigma_t, alpha)
    }
}

/// The colour to give Chiang, Kutz & Burley's mapping so a walk entered by
/// refraction through `eta` (1: diffusely) comes out as `c`: measured by
/// walks in a flat medium under even light (`REMAP_R`: what comes out per
/// colour given, per IOR), read backwards. Past what a walk can give back
/// (about 0.92), the most there is.
pub fn remap(c: f32, eta: f32) -> f32 {
    let eta = eta.clamp(REMAP_ETA[0], REMAP_ETA[REMAP_ETA.len() - 1]);
    let k = REMAP_ETA.windows(2).position(|w| eta <= w[1]).unwrap_or(REMAP_ETA.len() - 2);
    let f = (eta - REMAP_ETA[k]) / (REMAP_ETA[k + 1] - REMAP_ETA[k]);
    let out = |j: usize| REMAP_R[k][j] * (1.0 - f) + REMAP_R[k + 1][j] * f;
    for j in 1..REMAP_C.len() {
        let (a, b) = (out(j - 1), out(j));
        if c <= b {
            let t = if b > a { (c - a) / (b - a) } else { 0.0 };
            return REMAP_C[j - 1] + t.clamp(0.0, 1.0) * (REMAP_C[j] - REMAP_C[j - 1]);
        }
    }
    REMAP_C[REMAP_C.len() - 1]
}

/// The colours `remap` is measured at, the IORs, and what a walk gives back
/// for each (`walk_albedo` in Rray's tools: 60 000 walks each, the light
/// cosine-weighted outside, refracted in, isotropic, out at the surface).
const REMAP_C: [f32; 25] = [0.0000, 0.0500, 0.1000, 0.1500, 0.2000, 0.2500, 0.3000, 0.3500, 0.4000, 0.4500, 0.5000, 0.5500, 0.6000, 0.6500, 0.7000, 0.7500, 0.8000, 0.8500, 0.9000, 0.9500, 0.9700, 0.9800, 0.9900, 0.9950, 0.9990];
const REMAP_ETA: [f32; 8] = [1.0000, 1.2000, 1.3300, 1.4000, 1.5000, 1.6000, 1.8000, 2.0000];
const REMAP_R: [[f32; 25]; 8] = [
    [0.0000, 0.0516, 0.1025, 0.1524, 0.2000, 0.2509, 0.3002, 0.3515, 0.3985, 0.4494, 0.5036, 0.5539, 0.6046, 0.6559, 0.7034, 0.7506, 0.7935, 0.8332, 0.8684, 0.8996, 0.9105, 0.9166, 0.9199, 0.9235, 0.9242],
    [0.0000, 0.0452, 0.0914, 0.1367, 0.1825, 0.2283, 0.2715, 0.3232, 0.3710, 0.4245, 0.4723, 0.5248, 0.5791, 0.6312, 0.6810, 0.7314, 0.7786, 0.8217, 0.8592, 0.8899, 0.9023, 0.9070, 0.9137, 0.9146, 0.9191],
    [0.0000, 0.0439, 0.0881, 0.1315, 0.1769, 0.2205, 0.2688, 0.3152, 0.3620, 0.4144, 0.4668, 0.5155, 0.5706, 0.6234, 0.6767, 0.7238, 0.7733, 0.8165, 0.8552, 0.8862, 0.9008, 0.9069, 0.9109, 0.9139, 0.9160],
    [0.0000, 0.0425, 0.0879, 0.1304, 0.1743, 0.2191, 0.2642, 0.3126, 0.3610, 0.4109, 0.4618, 0.5153, 0.5663, 0.6199, 0.6756, 0.7231, 0.7679, 0.8144, 0.8533, 0.8873, 0.9000, 0.9055, 0.9091, 0.9122, 0.9153],
    [0.0000, 0.0432, 0.0866, 0.1287, 0.1718, 0.2161, 0.2612, 0.3102, 0.3580, 0.4070, 0.4553, 0.5133, 0.5640, 0.6131, 0.6704, 0.7171, 0.7677, 0.8093, 0.8521, 0.8857, 0.8970, 0.9022, 0.9085, 0.9111, 0.9140],
    [0.0000, 0.0424, 0.0836, 0.1278, 0.1702, 0.2156, 0.2611, 0.3083, 0.3514, 0.4048, 0.4563, 0.5092, 0.5589, 0.6141, 0.6649, 0.7180, 0.7658, 0.8101, 0.8493, 0.8841, 0.8971, 0.9017, 0.9097, 0.9112, 0.9130],
    [0.0000, 0.0416, 0.0830, 0.1256, 0.1679, 0.2124, 0.2562, 0.3051, 0.3491, 0.4013, 0.4520, 0.5046, 0.5581, 0.6098, 0.6640, 0.7144, 0.7616, 0.8072, 0.8494, 0.8823, 0.8947, 0.9016, 0.9072, 0.9103, 0.9122],
    [0.0000, 0.0411, 0.0820, 0.1241, 0.1677, 0.2105, 0.2550, 0.2999, 0.3457, 0.3958, 0.4487, 0.5004, 0.5541, 0.6089, 0.6604, 0.7118, 0.7624, 0.8071, 0.8457, 0.8820, 0.8936, 0.8990, 0.9065, 0.9089, 0.9117],
];

/// A direction around `d` by Henyey-Greenstein `g`.
pub fn sample_hg(d: &V3, g: f32, u1: f32, u2: f32) -> V3 {
    let cos = if g.abs() < 1e-3 {
        1.0 - 2.0 * u1
    } else {
        let sq = (1.0 - g * g) / (1.0 - g + 2.0 * g * u1);
        ((1.0 + g * g - sq * sq) / (2.0 * g)).clamp(-1.0, 1.0)
    };
    let sin = (1.0 - cos * cos).max(0.0).sqrt();
    let phi = 2.0 * PI * u2;
    let t = if d.x.abs() > 0.9 { V3::y() } else { V3::x() };
    let t1 = d.cross(&t).normalize();
    let t2 = d.cross(&t1);
    (t1 * (sin * phi.cos()) + t2 * (sin * phi.sin()) + d * cos).normalize()
}

/// Henyey-Greenstein's density, per solid angle, at `cos` from the way in.
pub fn hg_pdf(cos: f32, g: f32) -> f32 {
    let d = (1.0 + g * g - 2.0 * g * cos).max(1e-12);
    (1.0 - g * g) / (4.0 * PI * d * d.sqrt())
}

/// Dwivedi's diffusion length for single-scattering albedo `alpha` (Meng,
/// Hanika & Dachsbacher 2016, eq. 2, as Cycles): past 1, nearer 1 the less
/// the medium absorbs (the more a walk is pulled back out).
pub fn dwivedi_length(alpha: f32) -> f32 {
    let a = alpha.clamp(0.01, 0.9999);
    let v = 1.0 / (1.0 - a.powf(2.44294 - 0.0215813 * a + 0.578637 / a)).max(1e-12).sqrt();
    v.max(1.0 + 1e-4)
}

/// Dwivedi's density in the cosine to the guiding direction (eq. 9):
/// `1 / ((v - cos) ln((v + 1) / (v - 1)))`, over -1 to 1.
pub fn dwivedi_pdf(v: f32, phase_log: f32, cos: f32) -> f32 {
    1.0 / ((v - cos).max(1e-12) * phase_log)
}

/// A cosine to the guiding direction, by Dwivedi's density (eq. 10).
pub fn sample_dwivedi(v: f32, phase_log: f32, u: f32) -> f32 {
    (v - (v + 1.0) * (-u * phase_log).exp()).clamp(-1.0, 1.0)
}

/// The direction at `cos` to `n`, turned by `u` about it.
pub fn about(n: &V3, cos: f32, u: f32) -> V3 {
    let sin = (1.0 - cos * cos).max(0.0).sqrt();
    let phi = 2.0 * PI * u;
    let t = if n.x.abs() > 0.9 { V3::y() } else { V3::x() };
    let t1 = n.cross(&t).normalize();
    let t2 = n.cross(&t1);
    (t1 * (sin * phi.cos()) + t2 * (sin * phi.sin()) + n * cos).normalize()
}

/// A small generator for the walk's own numbers (its steps vary in count).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Dwivedi's density is one over -1 to 1, its samples follow it (their
    /// mean as its), and Henyey-Greenstein's is one over the sphere.
    #[test]
    fn dwivedi_and_hg_densities() {
        for alpha in [0.3f32, 0.8, 0.99] {
            let v = dwivedi_length(alpha);
            assert!(v > 1.0, "{v}");
            let l = ((v + 1.0) / (v - 1.0)).ln();
            let n = 20000;
            let (mut integral, mut mean_pdf) = (0.0, 0.0);
            for k in 0..n {
                let c = -1.0 + 2.0 * (k as f32 + 0.5) / n as f32;
                integral += dwivedi_pdf(v, l, c) * 2.0 / n as f32;
                mean_pdf += c * dwivedi_pdf(v, l, c) * 2.0 / n as f32;
            }
            assert!((integral - 1.0).abs() < 1e-2, "{alpha}: {integral}");
            let mean_samples: f32 = (0..n).map(|k| sample_dwivedi(v, l, (k as f32 + 0.5) / n as f32)).sum::<f32>() / n as f32;
            assert!((mean_samples - mean_pdf).abs() < 2e-2, "{alpha}: {mean_samples} {mean_pdf}");
        }
        for g in [0.0f32, 0.5, -0.3] {
            let n = 20000;
            let s: f32 = (0..n).map(|k| hg_pdf(-1.0 + 2.0 * (k as f32 + 0.5) / n as f32, g) * 2.0 * PI * 2.0 / n as f32).sum();
            assert!((s - 1.0).abs() < 1e-2, "{g}: {s}");
        }
    }

    /// The remap: diffusely in, nearly the colour; refracted in, a lighter
    /// colour asked to give the same back.
    #[test]
    fn the_remap_gives_the_colour_back() {
        assert!((remap(0.25, 1.0) - 0.25).abs() < 0.01, "{}", remap(0.25, 1.0));
        let r = remap(0.25, 1.41);
        assert!(r > 0.27 && r < 0.3, "{r}");
        assert!(remap(0.41, 1.41) > 0.43);
        assert!(remap(0.0, 1.5) == 0.0 && remap(1.0, 1.5) >= 0.99);
    }

    /// White, the medium only scatters; darker, it absorbs more; a longer
    /// radius, a thinner medium.
    #[test]
    fn colour_and_radius_to_a_medium() {
        let s = |c: f32, r: f32| Subsurface { weight: V3::repeat(1.0), color: V3::repeat(c), radius: V3::repeat(r), g: 0.0, entry: None }.medium();
        let (_, white) = s(1.0, 1.0);
        let (_, grey) = s(0.5, 1.0);
        assert!(white.x > 0.99 && grey.x < white.x && grey.x > 0.5, "{white:?} {grey:?}");
        assert!(s(0.5, 2.0).0.x < s(0.5, 1.0).0.x);
    }
}
