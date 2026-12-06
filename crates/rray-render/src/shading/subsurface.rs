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
    /// (σt, single-scattering albedo) per channel.
    pub fn medium(&self) -> (V3, V3) {
        let mut sigma_t = V3::zeros();
        let mut alpha = V3::zeros();
        for i in 0..3 {
            let c = self.color[i].clamp(0.0, 0.999);
            let a = 1.0 - (c * (-5.09406 + c * (2.61188 - c * 4.31805))).exp();
            let s = 1.9 - c + 3.5 * (c - 0.8) * (c - 0.8);
            sigma_t[i] = 1.0 / (self.radius[i].max(1e-6) * s).max(1e-12);
            alpha[i] = a.clamp(0.0, 0.9999);
        }
        (sigma_t, alpha)
    }
}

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
