//! Directional-albedo lookup tables for energy compensation and layering.
//!
//! Adobe's reference implementation ships precomputed LUTs; here they are
//! integrated numerically once, at startup (~tens of ms with rayon), so the
//! tables always match the exact lobe models used in this renderer.
//!
//! * `ggx(μ, r)`: albedo of a GGX conductor with F = 1 (multi-scatter compensation)
//! * `spec(η, r, μ)`: albedo of a rough dielectric *reflection* (gloss / coat layering)
//! * `fuzz(r, μ)`: albedo of the sheen lobe
//! * `eon(μ, σ)`, `eon_avg(σ)`: Oren-Nayar directional and average albedo (EON)
//! * `fresnel_avg(η)`: hemispherical average of the dielectric Fresnel (coat darkening)

use std::sync::OnceLock;

use rayon::prelude::*;

use super::microfacet::{cosine_hemisphere, reflect, Ggx};
use super::{diffuse, fresnel, fuzz};
use crate::scene::V3;

const N: usize = 32; // μ and roughness resolution
const NE: usize = 16; // IOR resolution
const SQRT_SAMPLES: usize = 16; // 256 stratified samples per cell
const ETA_MIN: f32 = 1.0;
const ETA_MAX: f32 = 3.0;

pub struct Tables {
    ggx: Vec<f32>,
    spec: Vec<f32>,
    fuzz: Vec<f32>,
    eon: Vec<f32>,
    eon_avg: Vec<f32>,
    fresnel_avg: Vec<f32>,
}

static TABLES: OnceLock<Tables> = OnceLock::new();

/// The tables, built on first use.
pub fn tables() -> &'static Tables {
    TABLES.get_or_init(build)
}

fn mu_at(i: usize) -> f32 {
    (i as f32 / (N - 1) as f32).max(1e-3)
}
fn r_at(j: usize) -> f32 {
    j as f32 / (N - 1) as f32
}
fn eta_at(k: usize) -> f32 {
    ETA_MIN + (ETA_MAX - ETA_MIN) * k as f32 / (NE - 1) as f32
}
fn wo_of(mu: f32) -> V3 {
    V3::new((1.0 - mu * mu).max(0.0).sqrt(), 0.0, mu)
}

/// Mean of `f(u1, u2)` over a stratified grid.
fn integrate(f: impl Fn(f32, f32) -> f32) -> f32 {
    let mut sum = 0.0;
    for a in 0..SQRT_SAMPLES {
        for b in 0..SQRT_SAMPLES {
            let u1 = (a as f32 + 0.5) / SQRT_SAMPLES as f32;
            let u2 = (b as f32 + 0.5) / SQRT_SAMPLES as f32;
            sum += f(u1, u2);
        }
    }
    sum / (SQRT_SAMPLES * SQRT_SAMPLES) as f32
}

/// Albedo of a GGX reflection lobe with Fresnel `fr`, via VNDF sampling:
/// estimator weight = F · G2 / G1.
fn microfacet_albedo(mu: f32, r: f32, fr: impl Fn(f32) -> f32) -> f32 {
    let ggx = Ggx::from_roughness(r, 0.0);
    let wo = wo_of(mu);
    integrate(|u1, u2| {
        let m = ggx.sample_vndf(&wo, u1, u2);
        let wi = reflect(&wo, &m);
        if wi.z <= 0.0 {
            return 0.0;
        }
        fr(wo.dot(&m)) * ggx.g2(&wo, &wi) / ggx.g1(&wo)
    })
    .clamp(0.0, 1.0)
}

/// Albedo of a cosine-sampled lobe: mean of π·f.
fn cosine_albedo(mu: f32, f: impl Fn(&V3, &V3) -> f32) -> f32 {
    let wo = wo_of(mu);
    integrate(|u1, u2| {
        let wi = cosine_hemisphere(u1, u2);
        std::f32::consts::PI * f(&wo, &wi)
    })
}

fn build() -> Tables {
    let grid2 = |f: &(dyn Fn(usize, usize) -> f32 + Sync)| -> Vec<f32> {
        (0..N * N).into_par_iter().map(|k| f(k / N, k % N)).collect()
    };
    // [r][μ]
    let ggx = grid2(&|j, i| microfacet_albedo(mu_at(i), r_at(j), |_| 1.0));
    let fuzz = grid2(&|j, i| cosine_albedo(mu_at(i), |wo, wi| fuzz::fuzz_hat(wo, wi, r_at(j))).clamp(0.0, 1.0));
    let eon = grid2(&|j, i| cosine_albedo(mu_at(i), |wo, wi| diffuse::fon_hat(wo, wi, r_at(j))).clamp(0.0, 1.0));
    // [η][r][μ]
    let spec: Vec<f32> = (0..NE * N * N)
        .into_par_iter()
        .map(|k| {
            let (e, rest) = (k / (N * N), k % (N * N));
            let eta = eta_at(e);
            microfacet_albedo(mu_at(rest % N), r_at(rest / N), |c| fresnel::dielectric(c, eta))
        })
        .collect();
    // ⟨E⟩ = 2 ∫ E(μ) μ dμ (trapezoid over the μ grid)
    let eon_avg = (0..N)
        .map(|j| {
            let mut s = 0.0;
            for i in 0..N - 1 {
                let (m0, m1) = (mu_at(i), mu_at(i + 1));
                s += 0.5 * (eon[j * N + i] * m0 + eon[j * N + i + 1] * m1) * (m1 - m0);
            }
            (2.0 * s).clamp(0.0, 1.0)
        })
        .collect();
    let fresnel_avg = (0..NE)
        .map(|k| {
            let eta = eta_at(k);
            let steps = 512;
            let mut s = 0.0;
            for i in 0..steps {
                let mu = (i as f32 + 0.5) / steps as f32;
                s += fresnel::dielectric(mu, eta) * mu;
            }
            2.0 * s / steps as f32
        })
        .collect();
    Tables { ggx, spec, fuzz, eon, eon_avg, fresnel_avg }
}

/// Continuous index into a uniform grid: (i0, i1, t)
fn locate(x: f32, lo: f32, hi: f32, n: usize) -> (usize, usize, f32) {
    let f = ((x - lo) / (hi - lo)).clamp(0.0, 1.0) * (n - 1) as f32;
    let i0 = (f.floor() as usize).min(n - 1);
    let i1 = (i0 + 1).min(n - 1);
    (i0, i1, f - i0 as f32)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

impl Tables {
    fn bilinear(data: &[f32], offset: usize, r: f32, mu: f32) -> f32 {
        let (j0, j1, tj) = locate(r, 0.0, 1.0, N);
        let (i0, i1, ti) = locate(mu, 0.0, 1.0, N);
        let at = |j: usize, i: usize| data[offset + j * N + i];
        lerp(lerp(at(j0, i0), at(j0, i1), ti), lerp(at(j1, i0), at(j1, i1), ti), tj)
    }

    /// GGX conductor albedo (F = 1).
    pub fn ggx(&self, roughness: f32, mu: f32) -> f32 {
        Self::bilinear(&self.ggx, 0, roughness, mu)
    }

    /// Rough dielectric reflection albedo for IOR ratio `eta` (≥ 1; inverted otherwise).
    pub fn spec(&self, eta: f32, roughness: f32, mu: f32) -> f32 {
        let eta = if eta < 1.0 { 1.0 / eta } else { eta };
        let (k0, k1, tk) = locate(eta, ETA_MIN, ETA_MAX, NE);
        let a = Self::bilinear(&self.spec, k0 * N * N, roughness, mu);
        let b = Self::bilinear(&self.spec, k1 * N * N, roughness, mu);
        lerp(a, b, tk)
    }

    pub fn fuzz(&self, roughness: f32, mu: f32) -> f32 {
        Self::bilinear(&self.fuzz, 0, roughness, mu)
    }

    pub fn eon(&self, mu: f32, sigma: f32) -> f32 {
        Self::bilinear(&self.eon, 0, sigma, mu)
    }

    pub fn eon_avg(&self, sigma: f32) -> f32 {
        let (j0, j1, t) = locate(sigma, 0.0, 1.0, N);
        lerp(self.eon_avg[j0], self.eon_avg[j1], t)
    }

    pub fn fresnel_avg(&self, eta: f32) -> f32 {
        let eta = if eta < 1.0 { 1.0 / eta } else { eta };
        let (k0, k1, t) = locate(eta, ETA_MIN, ETA_MAX, NE);
        lerp(self.fresnel_avg[k0], self.fresnel_avg[k1], t)
    }
}
