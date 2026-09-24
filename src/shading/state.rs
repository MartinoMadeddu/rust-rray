//! Geometric data at a shading point (MoonRay `shading::State`).

use crate::scene::{P3, V3};

#[derive(Clone, Copy, Debug)]
pub struct State {
    /// Hit position
    pub p: P3,
    /// Shading normal, on the same side as the viewer
    pub n: V3,
    /// Unit direction from the hit point toward the viewer (−ray direction)
    pub wo: V3,
    /// True when the ray hit the outside of the surface (geometric normal faced the ray)
    pub front: bool,
}

impl State {
    pub fn new(p: P3, n: V3, wo: V3, front: bool) -> Self {
        Self { p, n, wo, front }
    }
}
