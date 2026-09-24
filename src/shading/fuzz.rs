//! Fuzz / sheen lobe.
//!
//! OpenPBR recommends Zeltner et al. 2022 (an LTC fit to a volumetric microflake
//! layer). Lacking those fitted tables, we use the "Charlie" sheen distribution
//! (Estevez & Kulla 2017) with Neubelt's visibility term, and tabulate its
//! directional albedo for the spec's albedo-scaling layering. Same parameters,
//! same role in the layer stack; lobe shape differs slightly.

use crate::scene::V3;
use std::f32::consts::PI;

fn alpha(roughness: f32) -> f32 {
    roughness.clamp(0.07, 1.0)
}

/// Sheen BRDF with unit color (not multiplied by the cosine).
pub fn fuzz_hat(wo: &V3, wi: &V3, roughness: f32) -> f32 {
    if wo.z <= 0.0 || wi.z <= 0.0 {
        return 0.0;
    }
    let h = (wo + wi).normalize();
    let a = alpha(roughness);
    let sin_h = (1.0 - h.z * h.z).max(0.0).sqrt();
    let d = (2.0 + 1.0 / a) * sin_h.powf(1.0 / a) / (2.0 * PI);
    let v = 1.0 / (4.0 * (wi.z + wo.z - wi.z * wo.z)).max(1e-4);
    d * v
}
