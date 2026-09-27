//! Texturing library (after MoonRay's `lib/rendering/texturing`).
//!
//! * [`image`]: decoding and compact texel storage (8/16-bit or float), sRGB decode
//! * [`texture`]: a texture = one image or a set of UDIM tiles; filtered sampling
//!   with MaterialX address modes
//! * [`cache`]: de-duplicated, parallel loading of everything a scene references
//!
//! All I/O happens at scene-import time. The renderer only samples resident data.

pub mod cache;
pub mod image;
pub mod texture;

pub use cache::{load_all, TextureKey};
pub use texture::{AddressMode, Texture};
