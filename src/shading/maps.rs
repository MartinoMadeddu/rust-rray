//! Procedural maps (MoonRay "Maps"): patterns that drive material attributes.

use super::Material;
use crate::scene::P3;

/// Checkerboard on the XZ plane: returns `a` or `b`.
pub fn checkerboard(p: &P3, scale: f32, a: f32, b: f32) -> f32 {
    let cx = (p.x / scale).floor() as i64;
    let cz = (p.z / scale).floor() as i64;
    if (cx + cz) & 1 == 0 { a } else { b }
}

/// Material for the analytic ground plane.
pub fn ground_material(p: &P3, scale: f32) -> Material {
    let g = checkerboard(p, scale, 0.62, 0.42);
    Material::matte([g, g, g])
}
