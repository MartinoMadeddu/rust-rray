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
