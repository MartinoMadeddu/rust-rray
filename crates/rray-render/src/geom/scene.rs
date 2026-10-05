//! The render scene (everything is an instance of a BLAS) and UI-side scene objects.

use std::sync::Arc;
use std::time::{Duration, Instant};
use crate::accel::FlatBvh;
use crate::shading::network::ShadingNetwork;
use crate::shading::Material;
use super::{bounds_of, Blas, Affine, Instance, InstancingInput, HIDDEN, P3};
use super::instance::{make_instance, INSTANCED};
use rayon::prelude::*;

// ---------------------------------------------------------------------------
// Scene objects (UI-side)
// ---------------------------------------------------------------------------

/// A loaded geometry the user can toggle / restyle / remove. Its BLAS is built
/// once (in a worker) and placed in the scene as an identity instance.
pub struct SceneObject {
    pub id: u32,
    pub name: String,
    pub blas: Arc<Blas>,
    pub material: Material,
    /// Texture / node network driving some of the material's parameters
    pub network: Option<Arc<ShadingNetwork>>,
    /// Object→world placement (row-major 3×4); None = geometry already in world space
    pub xform: Option<[f32; 12]>,
    pub visible: bool,
    pub triangles: usize,
    pub spheres: usize,
    pub curves: usize,
}

impl SceneObject {
    pub fn new(id: u32, name: String, blas: Arc<Blas>, material: Material) -> Self {
        let (triangles, spheres, curves) = (blas.triangles, blas.spheres, blas.curves);
        Self { id, name, blas, material, network: None, xform: None, visible: true, triangles, spheres, curves }
    }

    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        if self.triangles > 0 {
            parts.push(format!("{} tris", fmt_count(self.triangles)));
        }
        if self.spheres > 0 {
            parts.push(format!("{} spheres", fmt_count(self.spheres)));
        }
        if self.curves > 0 {
            parts.push(format!("{} curve segs", fmt_count(self.curves)));
        }
        if parts.is_empty() { "empty".into() } else { parts.join(", ") }
    }
}

pub fn fmt_count(n: usize) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", n as f64 / 1e6)
    } else if n >= 10_000 {
        format!("{:.1}k", n as f64 / 1e3)
    } else {
        n.to_string()
    }
}

/// Immutable, shareable (Arc) render scene. Everything is an instance of a BLAS:
/// plain objects are identity instances, USD instances are transformed ones.
/// Rebuilding only touches the top-level BVH; BLASes are shared and reused.
pub struct Scene {
    pub bounds: Option<(P3, P3)>,
    /// Material slot -> SceneObject id; USD materials follow at `usd_slot_base`
    pub object_ids: Vec<u32>,
    /// Visible plain-object geometry
    pub triangles: usize,
    pub spheres: usize,
    /// Curve segments (plain objects + instanced, as seen by rays)
    pub curves: usize,
    /// All BVH nodes (every BLAS in the scene + top level)
    pub node_count: usize,
    pub build_time: Duration,

    pub blas: Vec<Arc<Blas>>,
    /// Instances, in top-level BVH leaf order
    pub instances: Vec<Instance>,
    pub tlas: Option<FlatBvh>,
    /// Per map: part → material slot or HIDDEN
    pub material_maps: Vec<Vec<u32>>,
    /// First material slot of the USD material table
    pub usd_slot_base: u32,
    /// USD instanced triangles as seen by rays (every instance counted)
    pub instanced_triangles: usize,
    /// Triangles actually stored for the scene (each BLAS once)
    pub unique_triangles: usize,
    /// Number of USD (non-identity) instances
    pub usd_instances: usize,
    /// Number of USD prototypes
    pub usd_prototypes: usize,
}

impl Scene {
    pub fn empty() -> Self {
        Self {
            bounds: None,
            object_ids: Vec::new(),
            triangles: 0,
            spheres: 0,
            curves: 0,
            node_count: 0,
            build_time: Duration::ZERO,
            blas: Vec::new(),
            instances: Vec::new(),
            tlas: None,
            material_maps: Vec::new(),
            usd_slot_base: 0,
            instanced_triangles: 0,
            unique_triangles: 0,
            usd_instances: 0,
            usd_prototypes: 0,
        }
    }

    /// (top-level BVH bytes, instance record + material map bytes)
    pub fn top_level_memory(&self) -> (usize, usize) {
        let tlas = self.tlas.as_ref().map_or(0, FlatBvh::memory);
        let inst = self.instances.capacity() * std::mem::size_of::<Instance>()
            + self.material_maps.iter().map(|m| m.capacity() * 4).sum::<usize>();
        (tlas, inst)
    }

    /// Build the top-level BVH over plain objects (identity instances) and USD instances.
    /// `objects`: (object id, BLAS, placement). Objects without a placement are
    /// identity instances (geometry already in world space).
    pub fn build(objects: Vec<(u32, Arc<Blas>, Option<[f32; 12]>)>, instancing: Option<InstancingInput>) -> Scene {
        let t0 = Instant::now();
        let object_ids: Vec<u32> = objects.iter().map(|(id, _, _)| *id).collect();
        let usd_slot_base = object_ids.len() as u32;
        let (triangles, spheres) = objects.iter().fold((0, 0), |(t, s), (_, b, _)| (t + b.triangles, s + b.spheres));
        let mut curves: usize = objects.iter().map(|(_, b, _)| b.curves).sum();

        // Plain objects: BLAS i, map i (every part → slot i), placed by their transform
        let mut blas: Vec<Arc<Blas>> = objects.iter().map(|(_, b, _)| b.clone()).collect();
        let mut maps: Vec<Vec<u32>> =
            objects.iter().enumerate().map(|(i, (_, b, _))| vec![i as u32; b.part_counts.len().max(1)]).collect();
        let mut instances: Vec<Instance> = objects
            .iter()
            .enumerate()
            .filter_map(|(i, (id, _, xf))| make_instance(&blas, &maps, i as u32, i as u32, *id, xf.as_ref().map(Affine::from_rows)))
            .collect();
        drop(objects);

        let mut scene = Scene { usd_slot_base, ..Scene::empty() };
        if let Some(input) = instancing {
            let (bb, mb) = (blas.len() as u32, maps.len() as u32);
            scene.usd_prototypes = input.blas.len();
            blas.extend(input.blas);
            maps.extend(
                input
                    .maps
                    .into_iter()
                    .map(|m| m.into_iter().map(|x| if x == HIDDEN { HIDDEN } else { x + usd_slot_base }).collect()),
            );
            let usd: Vec<Instance> = input
                .instances
                .par_iter()
                .enumerate()
                .filter_map(|(n, d)| {
                    make_instance(&blas, &maps, d.blas + bb, d.map + mb, INSTANCED | n as u32, Some(Affine::from_rows(&d.xform)))
                })
                .collect();
            scene.usd_instances = usd.len();
            scene.instanced_triangles = usd.iter().map(|i| blas[i.blas as usize].triangles).sum();
            curves += usd.iter().map(|i| blas[i.blas as usize].curves).sum::<usize>();
            instances.extend(usd);
        }

        let bounds = bounds_of(instances.iter().map(|i| &i.aabb));
        // Top level: instances reordered into leaf order, so a leaf's instances are
        // contiguous in memory (entering instances through an index instead measured
        // 5.7× slower on the Moana island: cache misses into the instance array)
        let tlas = FlatBvh::build(&mut instances);
        let mut seen = std::collections::HashSet::new();
        let (mut unique, mut nodes) = (0usize, tlas.as_ref().map_or(0, |t| t.node_counts().0));
        for b in &blas {
            if seen.insert(Arc::as_ptr(b)) {
                unique += b.triangles;
                nodes += b.bvh.as_ref().map_or(0, |t| t.node_counts().0);
            }
        }
        Scene {
            bounds,
            object_ids,
            triangles,
            spheres,
            curves,
            node_count: nodes,
            build_time: t0.elapsed(),
            blas,
            instances,
            tlas,
            material_maps: maps,
            unique_triangles: unique,
            ..scene
        }
    }
}
