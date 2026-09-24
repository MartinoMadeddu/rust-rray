//! Anisotropic GGX microfacet distribution (local z-up space).

use crate::scene::V3;
use std::f32::consts::PI;

#[derive(Clone, Copy, Debug)]
pub struct Ggx {
    pub ax: f32,
    pub ay: f32,
}

impl Ggx {
    /// OpenPBR roughness/anisotropy mapping: α = r², stretched along the tangent
    /// while preserving αt² + αb² = 2α².
    pub fn from_roughness(roughness: f32, anisotropy: f32) -> Self {
        let r = roughness.clamp(0.0, 1.0);
        let a = anisotropy.clamp(0.0, 1.0);
        let alpha = r * r;
        let at = alpha * (2.0 / (1.0 + (1.0 - a) * (1.0 - a))).sqrt();
        let ab = (1.0 - a) * at;
        Self { ax: at.max(1e-4), ay: ab.max(1e-4) }
    }

    pub fn d(&self, m: &V3) -> f32 {
        if m.z <= 0.0 {
            return 0.0;
        }
        let e = (m.x / self.ax).powi(2) + (m.y / self.ay).powi(2) + m.z * m.z;
        1.0 / (PI * self.ax * self.ay * e * e)
    }

    pub fn lambda(&self, w: &V3) -> f32 {
        if w.z.abs() < 1e-7 {
            return 1e7;
        }
        let t = ((self.ax * w.x).powi(2) + (self.ay * w.y).powi(2)) / (w.z * w.z);
        0.5 * ((1.0 + t).sqrt() - 1.0)
    }

    pub fn g1(&self, w: &V3) -> f32 {
        1.0 / (1.0 + self.lambda(w))
    }

    /// Height-correlated Smith masking-shadowing.
    pub fn g2(&self, wo: &V3, wi: &V3) -> f32 {
        1.0 / (1.0 + self.lambda(wo) + self.lambda(wi))
    }

    /// Density of visible normals D_wo(m) (Heitz 2018).
    pub fn pdf_vndf(&self, wo: &V3, m: &V3) -> f32 {
        if wo.z <= 0.0 {
            return 0.0;
        }
        self.g1(wo) * wo.dot(m).max(0.0) * self.d(m) / wo.z
    }

    /// Sample a visible normal (Heitz 2018).
    pub fn sample_vndf(&self, wo: &V3, u1: f32, u2: f32) -> V3 {
        let vh = V3::new(self.ax * wo.x, self.ay * wo.y, wo.z).normalize();
        let lensq = vh.x * vh.x + vh.y * vh.y;
        let t1 = if lensq > 0.0 { V3::new(-vh.y, vh.x, 0.0) / lensq.sqrt() } else { V3::x() };
        let t2 = vh.cross(&t1);
        let r = u1.sqrt();
        let phi = 2.0 * PI * u2;
        let p1 = r * phi.cos();
        let s = 0.5 * (1.0 + vh.z);
        let p2 = (1.0 - s) * (1.0 - p1 * p1).max(0.0).sqrt() + s * r * phi.sin();
        let nh = t1 * p1 + t2 * p2 + vh * (1.0 - p1 * p1 - p2 * p2).max(0.0).sqrt();
        V3::new(self.ax * nh.x, self.ay * nh.y, nh.z.max(1e-6)).normalize()
    }

    /// Reflection-only microfacet lobe without Fresnel: returns (f·cosθi, pdf, m).
    pub fn reflection(&self, wo: &V3, wi: &V3) -> Option<(f32, f32, V3)> {
        if wo.z <= 0.0 || wi.z <= 0.0 {
            return None;
        }
        let m = (wo + wi).normalize();
        let d = self.d(&m);
        let value = d * self.g2(wo, wi) / (4.0 * wo.z);
        let pdf = d * self.g1(wo) / (4.0 * wo.z);
        Some((value, pdf, m))
    }
}

pub fn reflect(wo: &V3, m: &V3) -> V3 {
    -wo + m * (2.0 * wo.dot(m))
}

/// Refract `wi` about `n`; `eta` = n_t / n_i. Returns the transmitted direction.
pub fn refract(wi: &V3, n: &V3, eta: f32) -> Option<V3> {
    let (mut n, mut eta) = (*n, eta);
    let mut cos_i = n.dot(wi);
    if cos_i < 0.0 {
        eta = 1.0 / eta;
        cos_i = -cos_i;
        n = -n;
    }
    let sin2_i = (1.0 - cos_i * cos_i).max(0.0);
    let sin2_t = sin2_i / (eta * eta);
    if sin2_t >= 1.0 {
        return None;
    }
    let cos_t = (1.0 - sin2_t).sqrt();
    Some(-wi / eta + n * (cos_i / eta - cos_t))
}

/// Cosine-weighted hemisphere sample (local space).
pub fn cosine_hemisphere(u1: f32, u2: f32) -> V3 {
    let r = u1.sqrt();
    let phi = 2.0 * PI * u2;
    V3::new(r * phi.cos(), r * phi.sin(), (1.0 - u1).max(0.0).sqrt())
}
