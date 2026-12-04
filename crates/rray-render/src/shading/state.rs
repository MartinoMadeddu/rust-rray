//! Geometric data at a shading point (MoonRay `shading::State`).

use crate::geom::{P3, V3};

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
    /// On a curve: its tangent, its ribbon's facing normal, and `h` across
    /// it in [-1, 1] (a hair lobe's frame)
    pub fibre: Option<(V3, V3, f32)>,
    /// Subsurface by random walk: its part leaves the BSDF for the walk
    pub walk: bool,
    /// Hair lobes widened (an indirect bounce, `RenderSettings::soft_hair`)
    pub soft_hair: bool,
    /// Hair averaged across the fibre (`RenderSettings::far_hair`)
    pub spread_hair: bool,
}

impl State {
    pub fn new(p: P3, n: V3, wo: V3, front: bool) -> Self {
        Self { p, n, wo, front, fibre: None, walk: false, soft_hair: false, spread_hair: false }
    }
}
