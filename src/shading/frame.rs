//! Orthonormal shading frame. Local space is z-up: normal = +Z, tangent = +X.

use crate::scene::V3;

#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub t: V3,
    pub b: V3,
    pub n: V3,
}

impl Frame {
    /// Branchless ONB from a unit normal (Duff et al. 2017).
    /// Without mesh tangents the tangent direction is arbitrary but consistent.
    pub fn from_normal(n: V3) -> Self {
        let sign = 1.0f32.copysign(n.z);
        let a = -1.0 / (sign + n.z);
        let bb = n.x * n.y * a;
        let t = V3::new(1.0 + sign * n.x * n.x * a, sign * bb, -sign * n.x);
        let b = V3::new(bb, sign + n.y * n.y * a, -n.y);
        Self { t, b, n }
    }

    pub fn to_local(&self, v: &V3) -> V3 {
        V3::new(v.dot(&self.t), v.dot(&self.b), v.dot(&self.n))
    }

    pub fn to_world(&self, v: &V3) -> V3 {
        self.t * v.x + self.b * v.y + self.n * v.z
    }
}
