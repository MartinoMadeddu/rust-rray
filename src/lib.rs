//! `bvh_raytracer`: the renderer as a library.
//!
//! Front ends:
//! * `src/main.rs`: the interactive GUI
//! * `src/bin/rray.rs`: the `rray` command-line renderer
//!
//! Both sit on the same core (like moonray / moonray_gui / hdMoonray):
//! scene loading ([`usd`], [`scene`]), ray tracing ([`rt`]), shading ([`shading`],
//! [`texturing`]), sampling ([`sampling`]), integration ([`render`]), plus the
//! headless [`session`] API and image [`output`].

pub mod curves;
pub mod display;
pub mod envmap;
pub mod lights;
pub mod output;
pub mod render;
pub mod rt;
pub mod sampling;
pub mod scene;
pub mod session;
pub mod shading;
pub mod texturing;
pub mod usd;