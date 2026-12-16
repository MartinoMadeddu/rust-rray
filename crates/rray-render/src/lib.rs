//! `rray-render`: the renderer library.
//!
//! Scene translation (USD) lives in `rray-usd`; the `rray` CLI and `rray-gui`
//! are front ends. Modules:
//!
//! | module | contents |
//! |---|---|
//! | [`geom`] | meshes, curves, spheres, BLAS, instances, the two-level scene |
//! | [`accel`] | compact BVH and ray traversal |
//! | [`camera`] | renderer view and the orbit camera controller |
//! | [`shading`] | OpenPBR materials, lobes, shader networks |
//! | [`texturing`] | image textures, UDIM, mip maps |
//! | [`lights`] | UsdLux lights, light BVH, environment maps |
//! | [`sampling`] | fixed-dimension samplers (random, Z-Sobol) |
//! | `integrator` | path tracer, next-event estimation, fast viewport shading |
//! | [`render`] | settings, jobs, the bucket render driver |
//! | [`film`] | bucket framebuffer, display transform, image output |

/// Rray's version as the programs show it: `0.3.4 · build 12 (a1b2c3d)` for a
/// build from GitHub (`RRAY_BUILD` and `GITHUB_SHA`, set by the release
/// workflow), `0.3.4 (local)` when built anywhere else.
pub fn version() -> String {
    let v = env!("CARGO_PKG_VERSION");
    match (option_env!("RRAY_BUILD"), option_env!("GITHUB_SHA")) {
        (Some(build), Some(sha)) => format!("{v} · build {build} ({})", &sha[..sha.len().min(7)]),
        (Some(build), None) => format!("{v} · build {build}"),
        _ => format!("{v} (local)"),
    }
}

pub mod accel;
pub mod camera;
pub mod film;
pub mod geom;
mod integrator;
pub mod lights;
pub mod render;
pub mod sampling;
pub mod shading;
pub mod texturing;
pub mod volume;
