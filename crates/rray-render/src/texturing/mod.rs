//! Texturing library (after MoonRay's `lib/rendering/texturing`).
//!
//! * [`image`]: decoding and compact texel storage (8/16-bit or float), sRGB decode
//! * [`texture`]: a texture = one image or a set of UDIM tiles; filtered sampling
//!   with MaterialX address modes
//! * [`cache`]: de-duplicated, parallel opening of everything a scene references
//! * [`tiled`]: tiled, mipmapped files (OpenEXR, TIFF / `.tx`) read one tile at a time
//! * [`tiff`]: minimal tiled-TIFF reader for OpenImageIO `.tx` files
//! * [`tilecache`]: the shared tile cache (memory budget, LRU-style eviction, stats)
//!
//! Tiled EXRs and `.tx` files are read on demand during rendering, only the tiles and mip levels
//! lookups touch; other images are decoded whole at load.

pub mod cache;
pub mod image;
pub mod texture;
pub mod tilecache;
pub mod tiff;
pub mod tiled;

pub use cache::{load_all, TextureKey};
pub use texture::set_max_anisotropy;
pub use tilecache::{set_budget_mb, stats as cache_stats, CacheStats};
pub use texture::{AddressMode, Texture};
