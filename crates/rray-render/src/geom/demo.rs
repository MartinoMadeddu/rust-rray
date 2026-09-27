//! The built-in demo scene.

use crate::shading::Material;
use super::{Geom, P3, V3};

// ---------------------------------------------------------------------------
// Demo scene
// ---------------------------------------------------------------------------

pub fn demo_objects() -> Vec<(String, Vec<Geom>, Material)> {
    let mut out = Vec::new();

    // Smooth-shaded torus mesh
    let (big_r, small_r) = (1.0f32, 0.38f32);
    let (nu, nv) = (128usize, 48usize);
    let point = |i: usize, j: usize| {
        let u = i as f32 / nu as f32 * std::f32::consts::TAU;
        let v = j as f32 / nv as f32 * std::f32::consts::TAU;
        let (su, cu) = u.sin_cos();
        let (sv, cv) = v.sin_cos();
        let p = P3::new((big_r + small_r * cv) * cu, small_r * sv + small_r, (big_r + small_r * cv) * su);
        let n = V3::new(cv * cu, sv, cv * su);
        (p, n)
    };
    let mut torus = Vec::with_capacity(nu * nv * 2);
    for i in 0..nu {
        for j in 0..nv {
            let (p00, n00) = point(i, j);
            let (p10, n10) = point(i + 1, j);
            let (p01, n01) = point(i, j + 1);
            let (p11, n11) = point(i + 1, j + 1);
            let t = |a: usize, b: usize| [a as f32 / nu as f32 * 4.0, b as f32 / nv as f32];
            let (t00, t10, t01, t11) = (t(i, j), t(i + 1, j), t(i, j + 1), t(i + 1, j + 1));
            torus.extend(Geom::triangle_uv(p00, p10, p11, Some([n00, n10, n11]), Some([t00, t10, t11])));
            torus.extend(Geom::triangle_uv(p00, p11, p01, Some([n00, n11, n01]), Some([t00, t11, t01])));
        }
    }
    out.push((
        "Torus".to_string(),
        torus,
        // Car paint: metallic-flecked blue base under a clear coat
        Material { base_metalness: 0.4, coat_weight: 1.0, coat_roughness: 0.03, ..Material::dielectric([0.05, 0.14, 0.5], 0.35) },
    ));

    out.push((
        "Chrome sphere".to_string(),
        vec![Geom::Sphere { center: P3::new(-2.8, 1.0, -0.4), radius: 1.0 }],
        Material::metal([0.55, 0.556, 0.554], [0.9, 0.9, 0.9], 0.0),
    ));
    out.push((
        "Red sphere".to_string(),
        vec![Geom::Sphere { center: P3::new(2.7, 0.8, 0.3), radius: 0.8 }],
        Material::dielectric([0.7, 0.06, 0.05], 0.3),
    ));
    out.push((
        "Gold sphere".to_string(),
        vec![Geom::Sphere { center: P3::new(0.2, 0.6, 2.4), radius: 0.6 }],
        Material::metal([0.944, 0.776, 0.373], [0.998, 0.981, 0.751], 0.25),
    ));

    // A field of small spheres to give the BVH something to chew on
    let mut seed = 0x1234_5678u32;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed >> 8) as f32 / (1u32 << 24) as f32
    };
    let mut field = Vec::new();
    for _ in 0..400 {
        let ang = rnd() * std::f32::consts::TAU;
        let dist = 4.0 + rnd() * 4.0;
        let r = 0.08 + rnd() * 0.18;
        field.push(Geom::Sphere { center: P3::new(ang.cos() * dist, r, ang.sin() * dist), radius: r });
    }
    out.push((
        "Sphere field".to_string(),
        field,
        Material::matte([0.85, 0.8, 0.7]),
    ));

    out.push((
        "Glass sphere".to_string(),
        vec![Geom::Sphere { center: P3::new(-1.3, 0.55, 2.3), radius: 0.55 }],
        Material::glass([0.55, 0.85, 1.0], 0.6, 0.0),
    ));

    out
}
