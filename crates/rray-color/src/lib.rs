//! # rray-color
//!
//! Colour management for rray, in pure Rust with no dependencies:
//!
//! * [`space`]: colour spaces (linear Rec.709, ACEScg, ACES2065-1), conversion
//!   matrices computed from their primaries and white points (Bradford chromatic
//!   adaptation, as in the ACES / OCIO configs), and transfer functions.
//! * [`lut`]: `.cube` 3D LUTs (Resolve / Adobe formats, with an optional 1D shaper),
//!   applied with tetrahedral interpolation.
//! * [`view`]: display views: plain sRGB, raw, and LUT views baked from OCIO (see
//!   `tools/bake_aces_luts.py`), listed in a `views.txt` manifest.

pub mod config;
pub mod lut;
pub mod space;
pub mod view;

pub use lut::Lut;
pub use space::{conversion, srgb_decode, srgb_encode, ColorSpace, M3};
pub use view::{Prepared, View, ViewKind, Views};
