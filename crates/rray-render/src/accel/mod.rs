//! Ray-tracing core (the layer MoonRay delegates to Embree).
//!
//! * [`bvh`]: compact BVH (32-byte nodes, multi-primitive leaves, primitives in
//!   leaf order) from our own parallel binned-SAH builder (~60 B/primitive of
//!   transient memory; subtrees build in parallel with `rayon::join`)
//! * allocation-free, front-to-back traversal with distance culling for closest
//!   hits, and an early-out traversal for shadow rays
//!
//! Callers supply the primitive test through a leaf callback, so the same
//! traversal serves flat geometry, the top-level instance BVH and each prototype.

pub mod bvh;

pub use self::bvh::{Aabb3, BuildStats, Counters, FlatBvh, Obb, RtRay, NO_OBB};
