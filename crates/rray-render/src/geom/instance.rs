//! Instances: placed BLASes with transforms and per-part material maps.

use std::sync::Arc;
use bvh::aabb::{Aabb, Bounded};
use bvh::bounding_hierarchy::BHShape;
use nalgebra::Matrix3;
use super::{Blas, P3, V3};

// ---------------------------------------------------------------------------
// Instances + top-level BVH
// ---------------------------------------------------------------------------

/// Affine transform: p' = m·p + t.
#[derive(Clone, Copy, Debug)]
pub struct Affine {
    pub m: Matrix3<f32>,
    pub t: V3,
}

impl Affine {
    pub fn identity() -> Affine {
        Affine { m: Matrix3::identity(), t: V3::zeros() }
    }

    /// From a row-major 3×4 matrix [m | t].
    pub fn from_rows(r: &[f32; 12]) -> Self {
        Self {
            m: Matrix3::new(r[0], r[1], r[2], r[4], r[5], r[6], r[8], r[9], r[10]),
            t: V3::new(r[3], r[7], r[11]),
        }
    }

    #[inline]
    pub fn point(&self, p: &P3) -> P3 {
        P3::from(self.m * p.coords + self.t)
    }

    #[inline]
    pub fn vector(&self, v: &V3) -> V3 {
        self.m * v
    }

    pub fn inverse(&self) -> Option<Affine> {
        let mi = self.m.try_inverse()?;
        Some(Affine { m: mi, t: -(mi * self.t) })
    }
}

/// How the app describes a USD instance to the scene builder.
#[derive(Clone, Copy, Debug)]
pub struct InstanceDesc {
    /// Index into the prototype (BLAS) list
    pub blas: u32,
    /// Index into the material-map list (one map per distinct binding)
    pub map: u32,
    /// Object→world, row-major 3×4
    pub xform: [f32; 12],
}

/// USD instanced geometry for a scene build.
pub struct InstancingInput {
    pub blas: Vec<Arc<Blas>>,
    pub instances: Arc<Vec<InstanceDesc>>,
    /// Per binding: part index → material index (app-side USD material table),
    /// or `HIDDEN` for hidden parts
    pub maps: Vec<Vec<u32>>,
}

/// One placed BLAS in the top-level BVH.
pub struct Instance {
    pub blas: u32,
    pub map: u32,
    /// Stable id (unaffected by the TLAS reordering instances): a plain object's
    /// id, or `INSTANCED | n` for the n-th USD instance
    pub id: u32,
    /// Identity transform (plain objects): rays are used as-is
    pub identity: bool,
    pub xf: Affine,
    pub inv: Affine,
    /// World-space bounds
    pub aabb: Aabb<f32, 3>,
    node_index: usize,
}

impl Bounded<f32, 3> for Instance {
    fn aabb(&self) -> Aabb<f32, 3> {
        self.aabb
    }
}

impl BHShape<f32, 3> for Instance {
    fn set_bh_node_index(&mut self, index: usize) {
        self.node_index = index;
    }

    fn bh_node_index(&self) -> usize {
        self.node_index
    }
}

/// Marks a hidden part in a material map.
pub const HIDDEN: u32 = u32::MAX;

/// World bounds of local bounds placed by a row-major 3×4 transform.
pub fn transform_bounds((mn, mx): (P3, P3), xform: &[f32; 12]) -> (P3, P3) {
    let xf = Affine::from_rows(xform);
    let mut wmin = P3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY);
    let mut wmax = P3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for k in 0..8 {
        let c = P3::new(
            if k & 1 != 0 { mx.x } else { mn.x },
            if k & 2 != 0 { mx.y } else { mn.y },
            if k & 4 != 0 { mx.z } else { mn.z },
        );
        let w = xf.point(&c);
        wmin = wmin.inf(&w);
        wmax = wmax.sup(&w);
    }
    (wmin, wmax)
}

/// Flag bit marking ids of USD instances (as opposed to plain objects).
pub const INSTANCED: u32 = 1 << 31;

pub(crate) fn make_instance(blas: &[Arc<Blas>], maps: &[Vec<u32>], b: u32, map: u32, id: u32, xf: Option<Affine>) -> Option<Instance> {
    let (mn, mx) = blas.get(b as usize)?.bounds?;
    if maps.get(map as usize)?.iter().all(|&x| x == HIDDEN) {
        // Hidden when the scene is built: not in the top-level BVH at all (no memory or
        // build time spent on it); showing it later triggers a rebuild
        return None;
    }
    let Some(xf) = xf else {
        return Some(Instance { blas: b, map, id, identity: true, xf: Affine::identity(), inv: Affine::identity(), aabb: Aabb::with_bounds(mn, mx), node_index: 0 });
    };
    let inv = xf.inverse()?;
    let mut wmin = P3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY);
    let mut wmax = P3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for k in 0..8 {
        let c = P3::new(
            if k & 1 != 0 { mx.x } else { mn.x },
            if k & 2 != 0 { mx.y } else { mn.y },
            if k & 4 != 0 { mx.z } else { mn.z },
        );
        let w = xf.point(&c);
        wmin = wmin.inf(&w);
        wmax = wmax.sup(&w);
    }
    Some(Instance { blas: b, map, id, identity: false, xf, inv, aabb: Aabb::with_bounds(wmin, wmax), node_index: 0 })
}
