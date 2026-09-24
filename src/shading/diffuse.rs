//! EON: energy-preserving Oren-Nayar (Portsmouth et al. 2024), the OpenPBR diffuse BRDF.
//! Fujii's Oren-Nayar plus a reciprocal multiple-scattering compensation term.

use super::tables::tables;
use crate::scene::V3;
use std::f32::consts::PI;

/// Fujii Oren-Nayar with ρ = 1 (includes the 1/π). Local z-up directions.
pub fn fon_hat(wo: &V3, wi: &V3, sigma: f32) -> f32 {
    let a = 1.0 / (1.0 + (0.5 - 2.0 / (3.0 * PI)) * sigma);
    let b = sigma * a;
    let s = wi.dot(wo) - wi.z * wo.z;
    let t = if s > 0.0 { wi.z.max(wo.z) } else { 1.0 };
    (a + b * s / t.max(1e-6)) / PI
}

/// Full EON BRDF value (not multiplied by the cosine).
pub fn eon(wo: &V3, wi: &V3, rho: V3, sigma: f32) -> V3 {
    if sigma < 1e-3 {
        return rho / PI; // Lambertian limit; compensation vanishes
    }
    let mut f = rho * fon_hat(wo, wi, sigma);
    let t = tables();
    let e_avg = t.eon_avg(sigma);
    if 1.0 - e_avg > 1e-4 {
        let (e_o, e_i) = (t.eon(wo.z, sigma), t.eon(wi.z, sigma));
        // ρ_ms chosen so that a white ρ passes the furnace test exactly
        let rho_ms = V3::from_fn(|i, _| {
            let r = rho[i];
            r * r * e_avg / ((1.0 - e_avg) * (1.0 - r * (1.0 - e_avg)).max(1e-4))
        });
        f += rho_ms * ((1.0 - e_o) * (1.0 - e_i) / PI);
    }
    f
}
