//! Anisotropic GGX microfacet distribution (local z-up space).

use crate::geom::V3;
use std::f32::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq)]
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

    /// Bounded-VNDF constant k (Eto & Tokuyoshi 2023, eqs. 5–6): how much of the
    /// visible-normal spherical cap can be skipped because its reflections would
    /// point below the surface.
    #[inline]
    fn bounded_k(&self, wo: &V3) -> f32 {
        let a = self.ax.min(self.ay).clamp(0.0, 1.0);
        let s = 1.0 + (wo.x * wo.x + wo.y * wo.y).sqrt();
        let (a2, s2) = (a * a, s * s);
        (1.0 - a2) * s2 / (s2 + a2 * wo.z * wo.z)
    }

    /// Sample a reflected direction with **bounded VNDF sampling** (Eto & Tokuyoshi
    /// 2023, *Bounded VNDF Sampling for Smith–GGX Reflections*): visible normals
    /// whose reflection would point below the surface are mostly never drawn, so
    /// rough lobes waste far fewer samples. Same visible-normal distribution
    /// otherwise; pair with [`Ggx::pdf_reflection_bounded`].
    pub fn sample_reflection_bounded(&self, wo: &V3, u1: f32, u2: f32) -> Option<V3> {
        let i_std = V3::new(wo.x * self.ax, wo.y * self.ay, wo.z).normalize();
        let phi = 2.0 * PI * u1;
        let b = if wo.z > 0.0 { self.bounded_k(wo) * i_std.z } else { i_std.z };
        let z = (1.0 - u2) * (1.0 + b) - b;
        let sin_t = (1.0 - z * z).max(0.0).sqrt();
        let o_std = V3::new(sin_t * phi.cos(), sin_t * phi.sin(), z);
        let m_std = i_std + o_std;
        let m = V3::new(m_std.x * self.ax, m_std.y * self.ay, m_std.z).try_normalize(1e-12)?;
        let wi = m * (2.0 * wo.dot(&m)) - wo;
        (wi.z > 0.0).then_some(wi)
    }

    /// Solid-angle pdf of [`Ggx::sample_reflection_bounded`] for direction `wi`.
    pub fn pdf_reflection_bounded(&self, wo: &V3, wi: &V3) -> f32 {
        if wo.z <= 0.0 || wi.z <= 0.0 {
            return 0.0;
        }
        let m = (wo + wi).normalize();
        let ndf = self.d(&m);
        let len2 = (self.ax * wo.x).powi(2) + (self.ay * wo.y).powi(2);
        let t = (len2 + wo.z * wo.z).sqrt();
        ndf / (2.0 * (self.bounded_k(wo) * wo.z + t))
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
