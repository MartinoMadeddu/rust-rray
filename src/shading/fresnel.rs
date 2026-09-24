//! Fresnel models used by OpenPBR.

use crate::scene::V3;

/// Unpolarized dielectric Fresnel reflectance. `eta` = n_transmitted / n_incident.
pub fn dielectric(cos_i: f32, eta: f32) -> f32 {
    let (mut cos_i, mut eta) = (cos_i.clamp(-1.0, 1.0), eta);
    if cos_i < 0.0 {
        eta = 1.0 / eta;
        cos_i = -cos_i;
    }
    let sin2_i = (1.0 - cos_i * cos_i).max(0.0);
    let sin2_t = sin2_i / (eta * eta);
    if sin2_t >= 1.0 {
        return 1.0; // total internal reflection
    }
    let cos_t = (1.0 - sin2_t).max(0.0).sqrt();
    let r_parl = (eta * cos_i - cos_t) / (eta * cos_i + cos_t);
    let r_perp = (cos_i - eta * cos_t) / (cos_i + eta * cos_t);
    0.5 * (r_parl * r_parl + r_perp * r_perp)
}

/// Normal-incidence reflectance of an IOR ratio.
pub fn f0_from_eta(eta: f32) -> f32 {
    let r = (eta - 1.0) / (eta + 1.0);
    r * r
}

/// OpenPBR `specular_weight` modulation of the IOR ratio (spec eq. "modulated_ior").
pub fn modulated_eta(eta: f32, weight: f32) -> f32 {
    let f_s = f0_from_eta(eta);
    if f_s <= 0.0 {
        return eta;
    }
    let xi = weight.clamp(0.0, 1.0 / f_s);
    let eps = (eta - 1.0).signum() * (xi * f_s).sqrt();
    (1.0 + eps) / (1.0 - eps).max(1e-4)
}

/// F82-tint metal Fresnel (Kutz et al. 2021) as specified by OpenPBR.
/// `f0` = base_weight * base_color, `edge_tint` = specular_color.
pub fn f82_tint(mu: f32, f0: V3, edge_tint: V3) -> V3 {
    let mu = mu.clamp(0.0, 1.0);
    let mu_bar: f32 = 1.0 / 7.0;
    let schlick = |mu: f32, f0: f32| f0 + (1.0 - f0) * (1.0 - mu).powi(5);
    let denom = mu_bar * (1.0 - mu_bar).powi(6);
    let k = mu * (1.0 - mu).powi(6) / denom;
    V3::from_fn(|i, _| {
        let s_bar = schlick(mu_bar, f0[i]);
        let f_bar = edge_tint[i] * s_bar;
        (schlick(mu, f0[i]) - k * (s_bar - f_bar)).clamp(0.0, 1.0)
    })
}

/// What sits under a thin film.
#[derive(Clone, Copy, Debug)]
pub enum FilmBase {
    /// Absolute IOR of the dielectric below the film
    Dielectric(f32),
    /// Fresnel reflectance of the conductor below the film
    Conductor(V3),
}

/// Thin-film interference reflectance (two-interface Airy summation), evaluated
/// at representative RGB wavelengths. Adequate for RGB rendering; the spec
/// recommends Belcour & Barla 2017 for fully spectral results.
pub fn thin_film(cos_i: f32, n1: f32, n_film: f32, thickness_um: f32, base: FilmBase) -> V3 {
    const LAMBDA_UM: [f32; 3] = [0.650, 0.550, 0.450];
    let cos1 = cos_i.clamp(0.0, 1.0);
    let sin1_2 = 1.0 - cos1 * cos1;
    let n2 = n_film.max(1e-3);
    let sin2_2 = sin1_2 * (n1 / n2) * (n1 / n2);
    if sin2_2 >= 1.0 {
        return V3::repeat(1.0);
    }
    let cos2 = (1.0 - sin2_2).sqrt();
    let r12_s = (n1 * cos1 - n2 * cos2) / (n1 * cos1 + n2 * cos2);
    let r12_p = (n2 * cos1 - n1 * cos2) / (n2 * cos1 + n1 * cos2);
    let (r23_s, r23_p): (V3, V3) = match base {
        FilmBase::Dielectric(n3) => {
            let sin3_2 = sin1_2 * (n1 / n3) * (n1 / n3);
            if sin3_2 >= 1.0 {
                (V3::repeat(1.0), V3::repeat(1.0))
            } else {
                let cos3 = (1.0 - sin3_2).sqrt();
                let s = (n2 * cos2 - n3 * cos3) / (n2 * cos2 + n3 * cos3);
                let p = (n3 * cos2 - n2 * cos3) / (n3 * cos2 + n2 * cos3);
                (V3::repeat(s), V3::repeat(p))
            }
        }
        // Metals reflect with a ~π phase shift; amplitude from the Fresnel reflectance
        FilmBase::Conductor(f) => {
            let r = f.map(|x| -x.clamp(0.0, 1.0).sqrt());
            (r, r)
        }
    };
    let airy = |a: f32, b: f32, phi: f32| {
        let c = 2.0 * a * b * phi.cos();
        ((a * a + b * b + c) / (1.0 + a * a * b * b + c)).clamp(0.0, 1.0)
    };
    V3::from_fn(|i, _| {
        let phi = 4.0 * std::f32::consts::PI * n2 * thickness_um * cos2 / LAMBDA_UM[i];
        0.5 * (airy(r12_s, r23_s[i], phi) + airy(r12_p, r23_p[i], phi))
    })
}

/// IOR at a wavelength from the Cauchy fit implied by an Abbe number (spec: dispersion).
pub fn cauchy_ior(n_d: f32, abbe: f32, lambda_nm: f32) -> f32 {
    if !(abbe > 0.0) || !abbe.is_finite() {
        return n_d;
    }
    let (lf, lc, ld) = (486.1f32, 656.3f32, 587.6f32);
    let b = (n_d - 1.0) / (abbe * (1.0 / (lf * lf) - 1.0 / (lc * lc)));
    let a = n_d - b / (ld * ld);
    a + b / (lambda_nm * lambda_nm)
}
