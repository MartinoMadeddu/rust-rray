//! Film: pixel reconstruction filters, the framebuffer a render fills, the display
//! transform, and image output.

pub mod display;
pub mod filter;
mod framebuffer;
pub mod output;

pub use filter::{FilterSampler, PixelFilter};
pub use framebuffer::ProgressImage;
