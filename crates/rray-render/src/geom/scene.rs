//! The render scene (everything is an instance of a BLAS) and UI-side scene objects.

use std::sync::Arc;
use std::time::{Duration, Instant};
use crate::accel::FlatBvh;
use crate::shading::network::ShadingNetwork;
use crate::shading::Material;
use super::{bounds_of, Blas, Affine, Instance, InstancingInput, HIDDEN, P3};
use super::instance::{make_instance, InstanceMotion, MotionKeys, INSTANCED, NO_MOTION};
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
    /// Instances, in top-level BVH leaf order (shared: visibility changes don't copy them)
    pub instances: Arc<Vec<Instance>>,
    pub tlas: Option<Arc<FlatBvh>>,
    /// Per map: part → material slot or HIDDEN
    pub material_maps: Arc<Vec<Vec<u32>>>,
    /// Light linking, indexed as `material_maps` (map, then part; a map of one
    /// entry covers all its parts): each part's link group, an index into
    /// `link_groups`. Empty = no light links ([`Scene::with_links`])
    pub link_maps: Arc<Vec<Vec<u16>>>,
    /// What each link group is left out of (group 0: nothing)
    pub link_groups: Arc<Vec<crate::lights::LinkMask>>,
    /// Per instance (same order as `instances`): skipped by rays. Things hidden *after*
    /// the build stay in the top-level BVH and are masked here, so hiding and showing
    /// them again is instant ([`Scene::with_visibility`]). Empty = nothing masked
    pub instance_hidden: Arc<Vec<bool>>,
    /// Per material map: fully hidden when the scene was built, so its instances were
    /// left out of the top-level BVH (showing them needs a rebuild)
    pub dropped_maps: Arc<Vec<bool>>,
    /// Moving instances' transforms over the shutter (`Instance::motion` indexes it)
    pub motions: Arc<Vec<InstanceMotion>>,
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
    /// Volumes (participating media), apart from the BVH: rays track them
    /// against their own boxes
    pub media: Arc<Vec<Arc<crate::volume::Medium>>>,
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
            instances: Arc::new(Vec::new()),
            tlas: None,
            material_maps: Arc::new(Vec::new()),
            link_maps: Arc::new(Vec::new()),
            link_groups: Arc::new(Vec::new()),
            instance_hidden: Arc::new(Vec::new()),
            dropped_maps: Arc::new(Vec::new()),
            motions: Arc::new(Vec::new()),
            usd_slot_base: 0,
            instanced_triangles: 0,
            unique_triangles: 0,
            usd_instances: 0,
            usd_prototypes: 0,
            media: Arc::new(Vec::new()),
        }
    }

    /// (top-level BVH bytes, instance record + material map bytes)
    pub fn top_level_memory(&self) -> (usize, usize) {
        let tlas = self.tlas.as_ref().map_or(0, |t| t.memory());
        let inst = self.instances.capacity() * std::mem::size_of::<Instance>()
            + self.material_maps.iter().map(|m| m.capacity() * 4).sum::<usize>();
        (tlas, inst)
    }

    /// Build the top-level BVH over plain objects (identity instances) and USD instances.
    /// `objects`: (object id, BLAS, placement). Objects without a placement are
    /// identity instances (geometry already in world space).
    pub fn build(objects: Vec<(u32, Arc<Blas>, Option<[f32; 12]>)>, instancing: Option<InstancingInput>) -> Scene {
        Scene::build_motion(objects, instancing, None)
    }

    /// [`Scene::build`] with motion blur: moving objects (by id) and USD instances (by
    /// index in `InstancingInput::instances`) get their transforms across the shutter.
    pub fn build_motion(
        objects: Vec<(u32, Arc<Blas>, Option<[f32; 12]>)>,
        instancing: Option<InstancingInput>,
        motion: Option<&SceneMotion>,
    ) -> Scene {
        // Motion table first, so instances can refer to it while being built in parallel
        let mut motions: Vec<InstanceMotion> = Vec::new();
        let mut object_motion: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        let mut instance_motion: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
        if let Some(mo) = motion {
            for (id, _, _) in &objects {
                if let Some(m) = mo.objects.get(id).and_then(InstanceMotion::from_keys) {
                    object_motion.insert(*id, motions.len() as u32);
                    motions.push(m);
                }
            }
            let mut keys: Vec<(&u32, &MotionKeys)> = mo.instances.iter().collect();
            keys.sort_by_key(|(n, _)| **n);
            for (n, k) in keys {
                if let Some(m) = InstanceMotion::from_keys(k) {
                    instance_motion.insert(*n, motions.len() as u32);
                    motions.push(m);
                }
            }
        }
        let motion_of = |idx: Option<&u32>| idx.map(|&i| (i, &motions[i as usize]));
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
            .filter_map(|(i, (id, _, xf))| {
                make_instance(&blas, &maps, i as u32, i as u32, *id, xf.as_ref().map(Affine::from_rows), motion_of(object_motion.get(id)))
            })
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
                    make_instance(
                        &blas,
                        &maps,
                        d.blas + bb,
                        d.map + mb,
                        INSTANCED | n as u32,
                        Some(Affine::from_rows(&d.xform)),
                        motion_of(instance_motion.get(&(n as u32))),
                    )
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
        let tlas = FlatBvh::build(&mut instances).map(Arc::new);
        let mut seen = std::collections::HashSet::new();
        let (mut unique, mut nodes) = (0usize, tlas.as_ref().map_or(0, |t| t.node_counts().0));
        // Instances whose every part was hidden were left out (see `make_instance`)
        let dropped_maps: Vec<bool> = maps.iter().map(|m| !m.is_empty() && m.iter().all(|&x| x == HIDDEN)).collect();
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
            instances: Arc::new(instances),
            tlas,
            material_maps: Arc::new(maps),
            instance_hidden: Arc::new(Vec::new()),
            dropped_maps: Arc::new(dropped_maps),
            motions: Arc::new(motions),
            unique_triangles: unique,
            ..scene
        }
    }

    /// The same scene with different visibility, in milliseconds: geometry, instances
    /// and the top-level BVH are shared, only the material maps and the per-instance
    /// hidden mask are new. `hidden_objects`: ids of plain objects to hide.
    /// `usd_maps`: new USD material maps (as given to [`Scene::build`], `HIDDEN` for
    /// hidden parts), or `None` to keep the current ones.
    ///
    /// Also returns whether the requested visibility shows instances that were left out
    /// of this scene (hidden when it was built): then a rebuild is needed to show them.
    /// (Plain objects left out are visible from `object_ids`; the caller checks those.)
    pub fn with_visibility(&self, hidden_objects: &std::collections::HashSet<u32>, usd_maps: Option<Vec<Vec<u32>>>) -> (Scene, bool) {
        let n_plain = self.usd_slot_base as usize;
        let base = self.usd_slot_base;
        let maps: Arc<Vec<Vec<u32>>> = match usd_maps {
            Some(um) => {
                let mut m: Vec<Vec<u32>> = self.material_maps[..n_plain.min(self.material_maps.len())].to_vec();
                m.extend(um.into_iter().map(|v| v.into_iter().map(|x| if x == HIDDEN { HIDDEN } else { x + base }).collect()));
                Arc::new(m)
            }
            None => self.material_maps.clone(),
        };
        let map_hidden: Vec<bool> = maps.iter().map(|m| !m.is_empty() && m.iter().all(|&x| x == HIDDEN)).collect();
        // A map dropped at build time that's no longer fully hidden: its instances aren't
        // in this scene, so showing them needs a rebuild
        let needs_rebuild = map_hidden.iter().enumerate().any(|(i, &h)| !h && self.dropped_maps.get(i).copied().unwrap_or(false));
        let hidden: Vec<bool> = self
            .instances
            .par_iter()
            .map(|i| {
                if i.id & INSTANCED != 0 {
                    map_hidden.get(i.map as usize).copied().unwrap_or(false)
                } else {
                    hidden_objects.contains(&i.id)
                }
            })
            .collect();
        let hidden = if hidden.iter().any(|&h| h) { hidden } else { Vec::new() };
        let scene = Scene {
            bounds: self.bounds,
            object_ids: self.object_ids.clone(),
            triangles: self.triangles,
            spheres: self.spheres,
            curves: self.curves,
            node_count: self.node_count,
            build_time: std::time::Duration::ZERO,
            blas: self.blas.clone(),
            instances: self.instances.clone(),
            tlas: self.tlas.clone(),
            material_maps: maps,
            link_maps: self.link_maps.clone(),
            link_groups: self.link_groups.clone(),
            instance_hidden: Arc::new(hidden),
            dropped_maps: self.dropped_maps.clone(),
            motions: self.motions.clone(),
            usd_slot_base: self.usd_slot_base,
            instanced_triangles: self.instanced_triangles,
            unique_triangles: self.unique_triangles,
            usd_instances: self.usd_instances,
            usd_prototypes: self.usd_prototypes,
            media: self.media.clone(),
        };
        (scene, needs_rebuild)
    }

    /// An instance's transform and inverse at shutter time `t` (its stored pair when it
    /// doesn't move).
    #[inline]
    pub fn instance_xf(&self, inst: &Instance, t: f32) -> (Affine, Affine) {
        if inst.motion == NO_MOTION {
            (inst.xf, inst.inv)
        } else {
            self.motions[inst.motion as usize].at(t)
        }
    }

    /// The scene with light links: `objects`, the link group of each plain
    /// object (by its index in the build, every part alike); `instanced`, per
    /// USD material map (as `InstancingInput::maps`), each part's group;
    /// `groups`, what each group is left out of (group 0 should be nothing).
    pub fn with_links(mut self, objects: Vec<u16>, instanced: Vec<Vec<u16>>, groups: Vec<crate::lights::LinkMask>) -> Scene {
        let mut maps: Vec<Vec<u16>> = objects.into_iter().map(|g| vec![g]).collect();
        maps.extend(instanced);
        self.link_maps = Arc::new(maps);
        self.link_groups = Arc::new(groups);
        self
    }

    /// The link group of `part` of material map `map` (0 without links).
    #[inline]
    pub fn link_of(&self, map: u32, part: u32) -> u16 {
        match self.link_maps.get(map as usize) {
            Some(m) if m.len() == 1 => m[0],
            Some(m) => m.get(part as usize).copied().unwrap_or(0),
            None => 0,
        }
    }

    /// What link group `g` is left out of.
    #[inline]
    pub fn link_mask(&self, g: u16) -> crate::lights::LinkMask {
        self.link_groups.get(g as usize).copied().unwrap_or_default()
    }

    /// Is the instance at `index` (top-level leaf order) hidden?
    #[inline(always)]
    pub fn instance_is_hidden(&self, index: u32) -> bool {
        self.instance_hidden.get(index as usize).copied().unwrap_or(false)
    }
}

/// Motion-blur input for [`Scene::build_motion`]: world transforms across the shutter
/// for moving plain objects (by object id) and USD instances (by index in
/// `InstancingInput::instances`). Static ones are simply absent.
#[derive(Clone, Debug, Default)]
pub struct SceneMotion {
    pub objects: std::collections::HashMap<u32, MotionKeys>,
    pub instances: std::collections::HashMap<u32, MotionKeys>,
}

