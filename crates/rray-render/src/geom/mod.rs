//! Geometry: authoring-side primitives, indexed parts, curves, BLASes,
//! instances and the two-level render scene.

use bvh::aabb::Aabb;
use nalgebra::{Point3, Vector3};

mod blas;
pub mod curves;
mod demo;
mod instance;
mod loaders;
mod mesh;
mod scene;
pub mod subdiv;

pub use blas::{Blas, BlasMotion, BlasPrimvar, Prim, Surface};
pub use demo::demo_objects;
pub use instance::{transform_bounds, Affine, Instance, InstanceDesc, InstanceMotion, InstancingInput, MotionKeys, HIDDEN, INSTANCED, NO_MOTION};
pub use loaders::{load_mesh, LoadedMesh};
pub use mesh::{HairPrim, Geom, Part, PartBuilder, PartMotion, PartPrimvar, PrimvarValues};
pub use scene::{fmt_count, Scene, SceneMotion, SceneObject};

pub type P3 = Point3<f32>;
pub type V3 = Vector3<f32>;

pub(crate) fn bounds_of<'a>(boxes: impl Iterator<Item = &'a Aabb<f32, 3>>) -> Option<(P3, P3)> {
    boxes.fold(None, |acc, b| match acc {
        None => Some((b.min, b.max)),
        Some((mn, mx)) => Some((mn.inf(&b.min), mx.sup(&b.max))),
    })
}
