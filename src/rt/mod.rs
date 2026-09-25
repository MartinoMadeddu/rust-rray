//! Ray-tracing core (the layer MoonRay delegates to Embree).
//!
//! * [`bvh`]: compact flattened BVH (32-byte nodes, multi-primitive leaves,
//!   primitives stored in leaf order) built from the `bvh` crate's SAH builder
//! * allocation-free, front-to-back traversal with distance culling for closest
//!   hits, and an early-out traversal for shadow rays
//!
//! Callers supply the primitive test through a leaf callback, so the same
//! traversal serves flat geometry, the top-level instance BVH and each prototype.

pub mod bvh;

pub use self::bvh::{Counters, FlatBvh, RtRay};
