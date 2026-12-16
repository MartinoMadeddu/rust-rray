//! Integrators. [`Tracer`] holds a render's scene, materials, lights and settings
//! and turns camera rays into radiance:
//!
//! * `mod.rs`: shared state, two-level ray traversal, materials, environment
//! * [`path`]: unidirectional path tracer (next-event estimation, MIS, media)
//! * [`viewport`]: fast viewport shading (no secondary bounces)

use std::f32::consts::PI;
use std::sync::{Arc, OnceLock};

use bvh::ray::Ray;
use nalgebra::Matrix3;

use crate::accel::{Counters, RtRay};
use crate::film::{Aov, AovSample};
use crate::geom::{Affine, Instance, Scene, HIDDEN, NO_MOTION, P3, V3};
use crate::lights::environment::Environment;
use crate::lights::LightSet;
use crate::render::{RenderMode, RenderSettings};
use crate::sampling::{dim, PathSampler};
use crate::shading::network::ShadingNetwork;
use crate::shading::{maps, Frame, Material, OpenPbrBsdf, PathState, RayDiff, ShadingPoint, State, Surf};

mod path;
mod viewport;

// ---------------------------------------------------------------------------
// Tracer
// ---------------------------------------------------------------------------

/// Per-thread trace context: counters, summed into the render's [`RayCounters`],
/// and the current path's shutter time (passed to every traversal of the path).
#[derive(Default)]
pub(crate) struct Stats {
    /// Closest-hit rays (camera + bounces + viewport pass-throughs)
    pub(crate) hit_rays: u64,
    pub(crate) shadow_rays: u64,
    pub(crate) rt: Counters,
    /// The current path's time within the shutter, in [0, 1) (0 without motion
    /// blur). Not a statistic: carried here because every traversal gets `Stats`
    pub(crate) time: f32,
    /// Subsurface walks that found no way out of their mesh (open, or a
    /// single sheet): shaded as diffuse instead
    pub(crate) sss_lost: u64,
}

/// A hit, fully described (see [`ShadingPoint`]).
type Hit = ShadingPoint;

fn space_index(ws: rray_color::ColorSpace) -> usize {
    match ws {
        rray_color::ColorSpace::LinRec709 => 0,
        rray_color::ColorSpace::AcesCg => 1,
        rray_color::ColorSpace::Aces2065 => 2,
    }
}

/// Linear Rec.709 → `ws` (cached; exactly the identity for linear Rec.709).
fn rec709_to(ws: rray_color::ColorSpace) -> &'static [[f32; 3]; 3] {
    static M: [OnceLock<[[f32; 3]; 3]>; 3] = [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    M[space_index(ws)].get_or_init(|| rray_color::space::to_f32(&rray_color::conversion(rray_color::ColorSpace::LinRec709, ws)))
}

#[inline]
fn mul3(m: &[[f32; 3]; 3], c: V3) -> V3 {
    V3::new(
        m[0][0] * c.x + m[0][1] * c.y + m[0][2] * c.z,
        m[1][0] * c.x + m[1][1] * c.y + m[1][2] * c.z,
        m[2][0] * c.x + m[2][1] * c.y + m[2][2] * c.z,
    )
}

/// Procedural sky used as the environment light when no HDRI is loaded,
/// so sky lighting goes through the same importance-sampled path as HDRIs.
/// Its colours are linear Rec.709, converted into the working space `ws` (one
/// cached map per space).
pub(crate) fn procedural_sky(ws: rray_color::ColorSpace) -> &'static Environment {
    static SKY: [OnceLock<Environment>; 3] = [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    SKY[space_index(ws)].get_or_init(|| {
        let (w, h) = (256usize, 128usize);
        let m = rec709_to(ws);
        let pixels = (0..w * h)
            .map(|k| {
                let d = crate::lights::environment::uv_to_dir((k % w) as f32 / w as f32 + 0.5 / w as f32, (k / w) as f32 / h as f32 + 0.5 / h as f32);
                let c = mul3(m, sky_color(&d));
                [c.x, c.y, c.z]
            })
            .collect();
        Environment::from_pixels("Procedural sky".into(), w, h, pixels).expect("procedural sky")
    })
}

/// World → environment rotation: (yaw about +Y · dome orientation)⁻¹.
fn env_matrix(s: &RenderSettings) -> Matrix3<f32> {
    let o = &s.env_orient;
    let dome = Matrix3::new(o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7], o[8]);
    let (sn, cs) = s.env_rotation.to_radians().sin_cos();
    let yaw = Matrix3::new(cs, 0.0, sn, 0.0, 1.0, 0.0, -sn, 0.0, cs);
    (yaw * dome).transpose()
}

fn sky_color(d: &V3) -> V3 {
    let t = 0.5 * (d.y + 1.0);
    V3::new(1.0, 1.0, 1.0) * (1.0 - t) + V3::new(0.45, 0.65, 1.0) * t
}

pub(crate) struct Tracer<'a> {
    scene: &'a Scene,
    materials: &'a [Material],
    networks: &'a [Option<Arc<ShadingNetwork>>],
    /// Per material slot: can light pass through (transmission, cutouts)? Only
    /// used with transmissive shadows
    slot_transmits: Vec<bool>,
    /// Transmissive shadows are on and the scene has such materials
    transmissive_shadows: bool,
    s: &'a RenderSettings,
    env: &'a Environment,
    env_is_hdri: bool,
    /// The environment lights the scene: a map, or the default sky
    env_on: bool,
    /// The default sun lights the scene
    sun: bool,
    /// Radiance scale of the environment when used as a light
    env_scale: f32,
    lights: &'a LightSet,
    /// Fast viewport integrator instead of the path tracer
    fast: bool,
    /// Angular width of one pixel's ray cone (radians)
    pixel_spread: f32,
    /// (sin, cos) of environment rotation around +Y
    /// World → environment rotation (inverse of dome orientation × user yaw)
    env_m: Matrix3<f32>,
    light_dir: V3,
    eps: f32,
    ground_y: f32,
    checker: f32,
    /// The `restP` AOV is asked for
    rest_p: bool,
    /// Light path expression AOVs asked for, compiled over the lights'
    /// groups
    lpe: Option<crate::film::lpe::LpeSet>,
    /// The `light_groups` AOV is asked for
    light_groups: bool,
}

impl<'a> Tracer<'a> {
    pub(crate) fn new(
        scene: &'a Scene,
        materials: &'a [Material],
        networks: &'a [Option<Arc<ShadingNetwork>>],
        s: &'a RenderSettings,
        env: Option<&'a Environment>,
        lights: &'a LightSet,
        fast: bool,
        pixel_spread: f32,
    ) -> Self {
        let (az, el) = (s.light_azimuth.to_radians(), s.light_elevation.to_radians());
        let light_dir = V3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos()).normalize();
        let (radius, ground_y) = match scene.bounds {
            Some((min, max)) => (((max - min).norm() * 0.5).max(1e-3), min.y),
            None => (1.0, 0.0),
        };
        // Default light (sun, sky) only for a scene with no light and no map
        let default_on = s.default_light && env.is_none() && lights.is_empty();
        let (env, env_is_hdri, env_scale) = match env {
            Some(e) => (e, true, s.env_intensity),
            None => (procedural_sky(s.working_space), false, if default_on { s.ambient } else { 0.0 }),
        };
        let env_on = env_is_hdri || default_on;
        let sun = s.sun_enabled && s.default_light && lights.is_empty();
        // Materials light can pass through: transmission, cutout opacity, or a network
        // driving either; closure materials with transmissive lobes
        let slot_transmits: Vec<bool> = (0..materials.len().max(networks.len()))
            .map(|i| {
                let m = materials.get(i).copied().unwrap_or_default();
                let by_params = m.transmission_weight > 0.0 || m.geometry_opacity < 1.0;
                let by_net = networks.get(i).and_then(|n| n.as_ref()).is_some_and(|n| match n.surface() {
                    // Transmissive lobes, or an opacity that isn't the constant 1
                    Some(surface) => surface.bsdf.as_ref().is_some_and(closure_transmits) || n.closure_opacity_varies(),
                    None => n.bound_params().any(|p| matches!(p.name(), "transmission_weight" | "geometry_opacity")),
                });
                by_params || by_net
            })
            .collect();
        // Active if the global setting is on, or any object asks for transmissive shadows
        let any_override = scene.blas.iter().any(|b| b.part_opaque.iter().any(|o| *o == Some(false)));
        let transmissive_shadows = (s.transmissive_shadows || any_override) && slot_transmits.iter().any(|&t| t);
        Self {
            scene,
            materials,
            networks,
            slot_transmits,
            transmissive_shadows,
            s,
            env,
            env_is_hdri,
            env_on,
            sun,
            env_scale,
            lights,
            fast,
            pixel_spread,
            env_m: if env_is_hdri { env_matrix(s) } else { Matrix3::identity() },
            light_dir,
            eps: radius * 1e-4,
            ground_y,
            checker: radius * 0.15,
            rest_p: s.aovs.contains(&Aov::RestP),
            light_groups: s.aovs.contains(&Aov::LightGroups),
            lpe: (!s.lpes.is_empty()).then(|| {
                let exprs: Vec<String> = s.lpes.iter().map(|l| l.1.clone()).collect();
                crate::film::lpe::LpeSet::new(&exprs, &lights.groups)
            }),
        }
    }

    /// `light_groups`' AOVs: (place in `AovSample::groups`, name): the
    /// groups lighting this render (its lights', the dome's or the default
    /// sky's, the sun's), then `emission`.
    pub(crate) fn light_group_aovs(&self) -> Vec<(usize, String)> {
        let mut used = self.lights.used_groups();
        if self.env_on {
            used.push(self.lights.env_group);
        }
        if self.sun {
            used.push(0);
        }
        // Past the last, with the last
        let last = crate::film::aov::LIGHT_GROUPS - 1;
        for g in used.iter_mut() {
            *g = (*g).min(last as u16);
        }
        used.sort_unstable();
        used.dedup();
        let mut out: Vec<(usize, String)> = used
            .into_iter()
            .map(|g| (g as usize, self.lights.groups.get(g as usize).cloned().unwrap_or_else(|| "default".into())))
            .collect();
        out.push((crate::film::aov::LIGHT_GROUPS, "emission".into()));
        out
    }

    /// World → environment space
    #[inline]
    fn to_env(&self, d: &V3) -> V3 {
        self.env_m * d
    }

    /// Environment → world space (inverse of a rotation = transpose)
    #[inline]
    fn from_env(&self, d: &V3) -> V3 {
        self.env_m.tr_mul(d)
    }

    /// Linear radiance along a camera ray, plus coverage (1 if it hit geometry).
    /// Radiance along a camera ray. `diff` is its ray differential (texture
    /// filtering); without one, footprints come from the ray cone.
    /// With `aov` (path tracer only), its AOVs there.
    pub(crate) fn radiance(&self, ray: &Ray<f32, 3>, diff: Option<&RayDiff>, ps: &mut PathSampler, stats: &mut Stats, aov: Option<&mut AovSample>) -> (V3, f32) {
        match self.s.mode {
            RenderMode::Shaded if self.fast => self.shade_viewport(ray, stats),
            RenderMode::Shaded => self.trace_path(ray, diff.copied(), ps, stats, aov),
            RenderMode::Normals => match self.closest_hit(ray, stats) {
                Some(h) => ((h.N + V3::repeat(1.0)) * 0.5, 1.0),
                None => (V3::repeat(0.05), 0.0),
            },
            RenderMode::Position => match self.closest_hit(ray, stats) {
                Some(h) => (h.P.coords, 1.0),
                None => (V3::zeros(), 0.0),
            },
            RenderMode::Uv => match self.closest_hit(ray, stats) {
                Some(h) => (V3::new(h.uv[0], h.uv[1], 0.0), 1.0),
                None => (V3::zeros(), 0.0),
            },
            RenderMode::Primvar => match self.closest_hit(ray, stats) {
                Some(h) => {
                    let v = self
                        .scene
                        .blas
                        .get(h.geometry as usize)
                        .and_then(|b| b.primvar(&self.s.display_primvar, h.primitive, h.bu, h.bv))
                        .unwrap_or([0.0; 4]);
                    (V3::new(v[0], v[1], v[2]), 1.0)
                }
                None => (V3::zeros(), 0.0),
            },
            RenderMode::BvhHeatmap => {
                let before = stats.rt.tri_tests;
                let hit = self.closest_hit(ray, stats).is_some();
                (heat((stats.rt.tri_tests - before) as f32 / self.s.heatmap_max.max(1) as f32), hit as u8 as f32)
            }
            RenderMode::NodeHeatmap => {
                let before = stats.rt.nodes;
                let hit = self.closest_hit(ray, stats).is_some();
                (heat((stats.rt.nodes - before) as f32 / self.s.heatmap_max.max(1) as f32), hit as u8 as f32)
            }
        }
    }

    /// The rest position at a hit: the `rest`, `restP` or `Pref` primvar
    /// (black without one).
    fn rest_of(&self, h: &Hit) -> V3 {
        let Some(b) = self.scene.blas.get(h.geometry as usize) else { return V3::zeros() };
        ["rest", "restP", "Pref"]
            .iter()
            .find_map(|n| b.primvar(n, h.primitive, h.bu, h.bv))
            .map_or(V3::zeros(), |v| V3::new(v[0], v[1], v[2]))
    }

    /// Ray in an instance's BLAS space: (local ray, length scale).
    /// Local distances = world distances × scale. Identity instances pass through.
    #[inline]
    /// `inv`: the instance's inverse transform (at the path's time when it moves).
    fn to_instance(inst: &Instance, inv: &Affine, ray: &RtRay) -> Option<(RtRay, f32)> {
        if inst.identity {
            return Some((*ray, 1.0));
        }
        let lo = inv.point(&ray.o);
        let ld = inv.vector(&ray.d);
        let len = ld.norm();
        (len > 0.0 && len.is_finite()).then(|| (RtRay::new(lo, ld / len), len))
    }

    /// Is a BLAS part visible for this instance's material map?
    #[inline]
    fn part_visible(map: Option<&Vec<u32>>, part: u32) -> bool {
        map.map_or(true, |m| m.get(part as usize).is_some_and(|&x| x != HIDDEN))
    }

    fn closest_hit(&self, ray: &Ray<f32, 3>, stats: &mut Stats) -> Option<Hit> {
        stats.hit_rays += 1;
        // The path's shutter time (motion blur; 0 otherwise)
        let time = stats.time;
        let r = RtRay::new(ray.origin, ray.direction);
        let mut t_max = f32::INFINITY;
        // (instance index, primitive index, u, v, local length scale)
        let mut best: Option<(u32, u32, f32, f32, f32)> = None;

        // Top-level BVH over all instances; each entered instance is traced in its
        // BLAS's space, with the closest distance carried across instances
        if let Some(tlas) = &self.scene.tlas {
            let scene = self.scene;
            tlas.closest(&r, &mut t_max, &mut stats.rt, |first, count, t, c| {
                for ii in first..first + count {
                    // Hidden (GUI visibility): skipped before entering the instance
                    if scene.instance_is_hidden(ii) {
                        continue;
                    }
                    let inst = &scene.instances[ii as usize];
                    c.instance_entries += 1;
                    let blas = &scene.blas[inst.blas as usize];
                    let Some(bbvh) = &blas.bvh else { continue };
                    // Moving instances: the transform at this path's time (static ones as stored)
                    let moved;
                    let inv = if inst.motion == NO_MOTION {
                        &inst.inv
                    } else {
                        moved = scene.instance_xf(inst, time).1;
                        &moved
                    };
                    let Some((lr, len)) = Self::to_instance(inst, inv, &r) else { continue };
                    let map = scene.material_maps.get(inst.map as usize);
                    let mut lt = *t * len;
                    let mut local: Option<(u32, f32, f32)> = None;
                    bbvh.closest(&lr, &mut lt, c, |f, n, tm, c2| {
                        for j in f..f + n {
                            c2.tri_tests += 1;
                            if !Self::part_visible(map, blas.part_of(j)) {
                                continue;
                            }
                            if let Some((tt, u, v)) = blas.intersect(j, &lr.o, &lr.d, *tm, self.pixel_spread, time) {
                                *tm = tt;
                                local = Some((j, u, v));
                            }
                        }
                    });
                    if let Some((j, u, v)) = local {
                        *t = lt / len;
                        best = Some((ii, j, u, v, len));
                    }
                }
            });
        }

        let best_t = t_max;
        let mut hit = best.map(|(ii, j, u, v, len)| {
            let p = ray.origin + ray.direction * best_t;
            let inst = &self.scene.instances[ii as usize];
            let blas = &self.scene.blas[inst.blas as usize];
            let part = blas.part_of(j);
            let slot = self
                .scene
                .material_maps
                .get(inst.map as usize)
                .and_then(|m| m.get(part as usize))
                .copied()
                .unwrap_or(HIDDEN);
            // Shading data only for the final hit; instanced hits go back to world
            // space (normals through the inverse-transpose, directions through the transform)
            let (po, ps, sf, n, ng, tangent, bitangent, dpdu, dpdv, uv_density, dpdb, dndb) = if inst.identity {
                let sf = blas.surface(j, &p, u, v, &ray.direction, time);
                (p, p + sf.lift, sf, sf.n, sf.ng, sf.tangent, sf.bitangent, sf.dpdu, sf.dpdv, sf.uv_density, sf.dpdb, sf.dndb)
            } else {
                let (ixf, iinv) = self.scene.instance_xf(inst, time);
                let pl = iinv.point(&p);
                let dl = iinv.vector(&ray.direction).normalize();
                let nm = iinv.m.transpose();
                let sf = blas.surface(j, &pl, u, v, &dl, time);
                (
                    pl,
                    ixf.point(&(pl + sf.lift)),
                    sf,
                    (nm * sf.n).normalize(),
                    (nm * sf.ng).normalize(),
                    ixf.vector(&sf.tangent).normalize(),
                    ixf.vector(&sf.bitangent).normalize(),
                    ixf.vector(&sf.dpdu),
                    ixf.vector(&sf.dpdv),
                    sf.uv_density * len,
                    [ixf.vector(&sf.dpdb[0]), ixf.vector(&sf.dpdb[1])],
                    // Normal derivatives follow the normal transform (renormalization ignored)
                    [nm * sf.dndb[0], nm * sf.dndb[1]],
                )
            };
            Hit {
                P: p,
                Po: po,
                Ps: ps,
                smooth: sf.smooth,
                N: n,
                Ns: n,
                Ng: ng,
                tangent,
                bitangent,
                dPdu: dpdu,
                dPdv: dpdv,
                front: true,
                curve: sf.curve,
                uv: sf.uv,
                bu: u,
                bv: v,
                strand_v: sf.strand_v,
                strand: sf.strand,
                hair: sf.hair,
                uv_density,
                uv_footprint: 0.0,
                dPdx: V3::zeros(),
                dPdy: V3::zeros(),
                dNdx: V3::zeros(),
                dNdy: V3::zeros(),
                dudx: 0.0,
                dudy: 0.0,
                dvdx: 0.0,
                dvdy: 0.0,
                diff_exact: false,
                dPdb: dpdb,
                dNdb: dndb,
                Ro: ray.origin,
                Rd: ray.direction,
                Rl: best_t,
                instance: inst.id,
                geometry: inst.blas,
                part,
                primitive: j,
                surf: Surf::Mat(slot),
                link: self.scene.link_of(inst.map, part),
                object_to_world: inst.xf,
                world_to_object: inst.inv,
            }
        });

        // Analytic ground plane (kept out of the BVH so it doesn't bloat the root box)
        if self.s.ground && ray.direction.y.abs() > 1e-8 {
            let t = (self.ground_y - ray.origin.y) / ray.direction.y;
            if t > 0.0 && t < best_t {
                let p = ray.origin + ray.direction * t;
                hit = Some(Hit {
                    P: p,
                    Po: p,
                    Ps: p,
                    smooth: false,
                    N: V3::y(),
                    Ns: V3::y(),
                    Ng: V3::y(),
                    tangent: V3::x(),
                    bitangent: V3::z(),
                    dPdu: V3::zeros(),
                    dPdv: V3::zeros(),
                    front: true,
                    curve: false,
                    uv: [0.0, 0.0],
                    bu: 0.0,
                    bv: 0.0,
                    strand_v: 0.0,
                    strand: u32::MAX,
                    hair: crate::geom::HairPrim::default(),
                    uv_density: 0.0,
                    uv_footprint: 0.0,
                    dPdx: V3::zeros(),
                    dPdy: V3::zeros(),
                    dNdx: V3::zeros(),
                    dNdy: V3::zeros(),
                    dudx: 0.0,
                    dudy: 0.0,
                    dvdx: 0.0,
                    dvdy: 0.0,
                    diff_exact: false,
                    dPdb: [V3::zeros(); 2],
                    dNdb: [V3::zeros(); 2],
                    Ro: ray.origin,
                    Rd: ray.direction,
                    Rl: t,
                    instance: u32::MAX,
                    geometry: u32::MAX,
                    part: 0,
                    primitive: 0,
                    surf: Surf::Ground,
                    object_to_world: Affine::identity(),
                    world_to_object: Affine::identity(),
                    link: 0,
                });
            }
        }

        hit.map(|mut h| {
            h.front = h.Ng.dot(&ray.direction) < 0.0;
            if !h.front {
                h.Ng = -h.Ng;
            }
            if h.N.dot(&h.Ng) < 0.0 {
                h.N = -h.N;
            }
            h.Ns = h.N;
            Self::orthonormalize_frame(&mut h);
            h
        })
    }

    /// Shadow ray limited to `max_t`. `dir` must be normalized. `shadow`: the
    /// light's shadow-link bit (0: everything blocks it); surfaces left out of
    /// that link don't.
    fn occluded_dist(&self, origin: P3, dir: V3, max_t: f32, stats: &mut Stats, shadow: u64) -> bool {
        stats.shadow_rays += 1;
        let time = stats.time;
        // The infinite ground plane blocks everything below the horizon
        if self.s.ground && dir.y < 0.0 && origin.y > self.ground_y {
            let t = (self.ground_y - origin.y) / dir.y;
            if t < max_t {
                return true;
            }
        }
        let Some(tlas) = &self.scene.tlas else { return false };
        let r = RtRay::new(origin, dir);
        let scene = self.scene;
        tlas.any(&r, max_t, &mut stats.rt, |first, count, c| {
            for ii in first..first + count {
                if scene.instance_is_hidden(ii) {
                    continue;
                }
                let inst = &scene.instances[ii as usize];
                c.instance_entries += 1;
                let blas = &scene.blas[inst.blas as usize];
                let Some(bbvh) = &blas.bvh else { continue };
                // Moving instances: the transform at this path's time (static ones as stored)
                    let moved;
                    let inv = if inst.motion == NO_MOTION {
                        &inst.inv
                    } else {
                        moved = scene.instance_xf(inst, time).1;
                        &moved
                    };
                    let Some((lr, len)) = Self::to_instance(inst, inv, &r) else { continue };
                let map = scene.material_maps.get(inst.map as usize);
                let lt = max_t * len;
                let blocked = bbvh.any(&lr, lt, c, |f, n, c2| {
                    (f..f + n).any(|j| {
                        c2.tri_tests += 1;
                        let part = blas.part_of(j);
                        Self::part_visible(map, part)
                            && (shadow == 0 || scene.link_mask(scene.link_of(inst.map, part)).unshadowed & shadow == 0)
                            && blas.intersect(j, &lr.o, &lr.d, lt, self.pixel_spread, time).is_some()
                    })
                });
                if blocked {
                    return true;
                }
            }
            false
        })
    }

    /// Opaque-style shadow test (the viewport's fast integrator).
    fn occluded(&self, origin: P3, dir: V3, stats: &mut Stats) -> bool {
        self.occluded_dist(origin, dir, f32::INFINITY, stats, 0)
    }

    /// Light transmitted along a shadow ray up to `max_t`, and whether it crossed a
    /// surface with *refractive* transmission (where BSDF sampling is suppressed, so
    /// the light sample takes full MIS weight; cut-outs don't count, since BSDF rays
    /// pass through them too). Without transmissive shadows: 0 or 1. With them:
    /// opaque surfaces block; refractive / cut-out ones tint (see `shadow_tint`),
    /// refraction ignored.
    /// `shadow`: the light's shadow-link bit (see `occluded_dist`).
    /// With volumes, times their transmittance along the ray.
    fn visibility(&self, origin: P3, dir: V3, max_t: f32, stats: &mut Stats, shadow: u64) -> (V3, bool) {
        let (v, crossed) = self.surfaces_visibility(origin, dir, max_t, stats, shadow);
        if self.scene.media.is_empty() || v.max() <= 0.0 {
            return (v, crossed);
        }
        (v.component_mul(&self.media_transmittance(&origin, &dir, max_t)), crossed)
    }

    /// The volumes' transmittance along a ray, by ratio tracking: its random
    /// numbers seeded by the ray.
    fn media_transmittance(&self, o: &P3, d: &V3, max_t: f32) -> V3 {
        let seed = (o.x.to_bits() as u64) << 32 ^ (o.y.to_bits() as u64) << 21 ^ (o.z.to_bits() as u64) << 7 ^ (d.x.to_bits() as u64) << 40 ^ (d.y.to_bits() as u64) << 13 ^ d.z.to_bits() as u64;
        let mut rng = crate::shading::subsurface::Rng::new(seed);
        let mut tr = V3::repeat(1.0);
        for m in self.scene.media.iter() {
            tr = tr.component_mul(&m.transmittance(o, d, max_t, &mut rng));
            if tr.max() <= 0.0 {
                break;
            }
        }
        tr
    }

    /// Where along the ray before `t_max` the path scatters in a volume, if
    /// it does: its distance and medium, `throughput` weighted on the way
    /// (spectral tracking in each, in turn; the nearest scattering wins).
    /// Volumes that overlap are tracked one after the other: an
    /// approximation where they do.
    /// Their emission met on the way is added to `emitted`.
    fn media_collision(&self, ray: &Ray<f32, 3>, t_max: f32, throughput: &mut V3, emitted: &mut V3, rng: &mut crate::shading::subsurface::Rng) -> Option<(f32, usize)> {
        let mut best: Option<(f32, usize)> = None;
        for (i, m) in self.scene.media.iter().enumerate() {
            let limit = best.map_or(t_max, |b| b.0);
            if let Some(t) = m.sample_scattering(&ray.origin, &ray.direction, limit, throughput, emitted, rng) {
                best = Some((t, i));
            }
            if throughput.max() <= 0.0 {
                break;
            }
        }
        best
    }

    fn surfaces_visibility(&self, origin: P3, dir: V3, max_t: f32, stats: &mut Stats, shadow: u64) -> (V3, bool) {
        let (zero, one) = (V3::zeros(), V3::repeat(1.0));
        if !self.occluded_dist(origin, dir, max_t, stats, shadow) {
            return (one, false);
        }
        if !self.transmissive_shadows {
            return (zero, false);
        }
        // Something is in the way: walk the surfaces along the ray
        let (mut t, mut crossed) = (one, false);
        let (mut o, mut left) = (origin, max_t);
        for _ in 0..16 {
            let Some(mut h) = self.closest_hit(&Ray::new(o, dir), stats) else { return (t, crossed) };
            if h.Rl >= left {
                return (t, crossed);
            }
            // Left out of this light's shadow link: as if not there
            if shadow != 0 && self.scene.link_mask(h.link).unshadowed & shadow != 0 {
                left -= h.Rl;
                o = self.offset(&h, &dir);
                continue;
            }
            if !self.shadow_transmits(&h) {
                return (zero, crossed);
            }
            let (tint, refractive) = self.shadow_tint(&mut h);
            t = t.component_mul(&tint);
            crossed |= refractive;
            if t.max() < 1e-4 {
                return (zero, crossed);
            }
            left -= h.Rl;
            o = self.offset(&h, &dir);
        }
        (t, crossed)
    }

    /// Whether shadow rays pass through the surface at `h`: its material transmits
    /// (or is cut out), and the object's `primvars:rray:opaque` override (or, if
    /// unauthored, the global Transmissive shadows setting) allows it.
    fn shadow_transmits(&self, h: &Hit) -> bool {
        let Surf::Mat(i) = h.surf else { return false };
        if !self.transmissive_shadows || !self.slot_transmits.get(i as usize).copied().unwrap_or(false) {
            return false;
        }
        match self.scene.blas.get(h.geometry as usize).and_then(|b| b.part_opaque.get(h.part as usize).copied().flatten()) {
            Some(opaque) => !opaque,
            None => self.s.transmissive_shadows,
        }
    }

    /// Light passing straight through the surface at `h`: cutout opacity, and the
    /// material's transmission × (1 − Fresnel) at this angle (refraction ignored).
    /// Also whether the refractive part contributes (vs a pure cut-out).
    fn shadow_tint(&self, h: &mut Hit) -> (V3, bool) {
        let cone = h.Rl * self.pixel_spread;
        let (mat, closure) = self.shade(h, cone);
        let opacity = mat.geometry_opacity.clamp(0.0, 1.0);
        let trans = match closure.as_ref().and_then(|(net, outs)| net.surface().map(|s| (s, outs))) {
            Some((surface, outs)) => {
                let state = State::new(h.P, h.N, -h.Rd, h.front);
                OpenPbrBsdf::prepare_layered(surface, outs, &state, false).layered_transmission().unwrap_or_else(V3::zeros)
            }
            None if mat.transmission_weight > 0.0 => {
                let cos = h.Rd.dot(&h.N).abs().clamp(0.0, 1.0);
                // Entry-side Fresnel at both crossings. The shadow ray doesn't bend, so its
                // angle at the exit isn't the angle real (refracted) light meets it at;
                // evaluating glass→air there would fake total internal reflection over most
                // of the object. By Fresnel reciprocity the exit transmittance equals the
                // entry one, so a solid object transmits (1 − F)² overall: a natural dark rim.
                let f = crate::shading::fresnel::dielectric(cos, mat.specular_ior.max(1.0001)) * mat.specular_weight.clamp(0.0, 1.0);
                let tw = (mat.transmission_weight * (1.0 - mat.base_metalness)).clamp(0.0, 1.0);
                V3::from(mat.transmission_color).map(|c| c.clamp(0.0, 1.0)) * (tw * (1.0 - f))
            }
            None => V3::zeros(),
        };
        let refractive = trans.max() * opacity > 1e-4;
        (V3::repeat(1.0 - opacity) + trans * opacity, refractive)
    }

    /// Image derivatives at a hit (PBRT's `ComputeDifferentials`). With a ray
    /// differential, the offset rays are intersected with the hit's tangent plane
    /// to get the exact pixel footprint `dPdx`/`dPdy`, then solved against ∂P/∂u,v
    /// for the UV derivatives and against the triangle edges for the barycentric
    /// ones (which give `dNdx`/`dNdy`). Without one, or on curves, spheres and
    /// degenerate hits, an isotropic footprint of the ray cone's width is used.
    fn differentials(h: &mut Hit, diff: Option<&RayDiff>, cone_width: f32) {
        let exact = diff.filter(|_| !h.curve && h.dPdb[0].norm_squared() > 0.0).and_then(|d| {
            let n = h.Ng;
            let plane = n.dot(&h.P.coords);
            // Offset ray (o + dO, d + dD) ∩ tangent plane, relative to p
            let hit = |d_o: &V3, d_d: &V3| -> Option<V3> {
                let dir = h.Rd + *d_d;
                let den = n.dot(&dir);
                if den.abs() < 1e-8 {
                    return None;
                }
                let o = h.Ro + *d_o;
                let t = (plane - n.dot(&o.coords)) / den;
                let dp = o + dir * t - h.P;
                dp.iter().all(|x| x.is_finite()).then_some(dp)
            };
            Some((hit(&d.dodx, &d.dddx)?, hit(&d.dody, &d.dddy)?))
        });
        match exact {
            Some((dpdx, dpdy)) => {
                let (dudx, dvdx) = solve2(&h.dPdu, &h.dPdv, &dpdx);
                let (dudy, dvdy) = solve2(&h.dPdu, &h.dPdv, &dpdy);
                let (b0x, b1x) = solve2(&h.dPdb[0], &h.dPdb[1], &dpdx);
                let (b0y, b1y) = solve2(&h.dPdb[0], &h.dPdb[1], &dpdy);
                h.dPdx = dpdx;
                h.dPdy = dpdy;
                h.dNdx = h.dNdb[0] * b0x + h.dNdb[1] * b1x;
                h.dNdy = h.dNdb[0] * b0y + h.dNdb[1] * b1y;
                (h.dudx, h.dvdx, h.dudy, h.dvdy) = (dudx, dvdx, dudy, dvdy);
                // Mip selection (isotropic for now): the footprint's area-equivalent
                // width, √(|∂uv/∂x|·|∂uv/∂y|); anisotropic filtering will use both axes
                let ax = (dudx * dudx + dvdx * dvdx).sqrt();
                let ay = (dudy * dudy + dvdy * dvdy).sqrt();
                let f = (ax * ay).sqrt();
                // Degenerate UVs give no UV derivatives: a zero footprint would mean the
                // finest mip level, so fall back to the cone there
                h.uv_footprint = if f.is_finite() && f > 0.0 { f } else { cone_width * h.uv_density };
                h.diff_exact = true;
            }
            None => {
                let w = cone_width;
                h.dPdx = h.tangent * w;
                h.dPdy = h.bitangent * w;
                h.dNdx = V3::zeros();
                h.dNdy = V3::zeros();
                let f = w * h.uv_density;
                (h.dudx, h.dvdx, h.dudy, h.dvdy) = (f, 0.0, 0.0, f);
                h.uv_footprint = f;
                h.diff_exact = false;
            }
        }
    }

    /// Carry a ray differential through a specular bounce (PBRT-v3's
    /// `SpecularReflect` / `SpecularTransmit` differentials, Igehy 1999). `wi` is
    /// the new direction. The relative IOR of a refraction is recovered from the
    /// directions themselves (Snell: sinθt / sinθi), so no BSDF state is needed.
    fn propagate(h: &Hit, d: &RayDiff, wi: &V3, transmitted: bool) -> Option<RayDiff> {
        let wo = -h.Rd;
        let (dwodx, dwody) = (-d.dddx, -d.dddy);
        let (mut n, mut dndx, mut dndy) = (h.N, h.dNdx, h.dNdy);
        let (dddx, dddy) = if !transmitted {
            let dnx = dwodx.dot(&n) + wo.dot(&dndx);
            let dny = dwody.dot(&n) + wo.dot(&dndy);
            let c = wo.dot(&n);
            (-dwodx + (dndx * c + n * dnx) * 2.0, -dwody + (dndy * c + n * dny) * 2.0)
        } else {
            if wo.dot(&n) < 0.0 {
                n = -n;
                dndx = -dndx;
                dndy = -dndy;
            }
            let sin_i = (wo - n * wo.dot(&n)).norm();
            let sin_t = (wi - n * wi.dot(&n)).norm();
            // η_i / η_t; at normal incidence the ratio is undefined and bending vanishes
            let eta = if sin_i > 1e-4 { sin_t / sin_i } else { 1.0 };
            let (cos_o, cos_i) = (wo.dot(&n), wi.dot(&n).abs().max(1e-6));
            let mu = eta * cos_o - cos_i;
            let dnx = dwodx.dot(&n) + wo.dot(&dndx);
            let dny = dwody.dot(&n) + wo.dot(&dndy);
            let k = eta - eta * eta * cos_o / cos_i;
            (-dwodx * eta + dndx * mu + n * (k * dnx), -dwody * eta + dndy * mu + n * (k * dny))
        };
        let out = RayDiff { dodx: h.dPdx, dddx, dody: h.dPdy, dddy };
        out.is_finite().then_some(out)
    }

    /// Make the UV tangent frame orthonormal to the shading normal, keeping the
    /// bitangent's handedness (mirrored UVs).
    fn orthonormalize_frame(h: &mut Hit) {
        let n = h.N;
        let mut t = h.tangent - n * n.dot(&h.tangent);
        if t.norm_squared() < 1e-12 {
            t = Frame::from_normal(n).t;
        }
        let t = t.normalize();
        let side = if n.cross(&t).dot(&h.bitangent) < 0.0 { -1.0 } else { 1.0 };
        h.tangent = t;
        h.bitangent = n.cross(&t) * side;
    }

    /// The material at a hit, and (for closure materials) the network with its
    /// parameter values, from which the layered BSDF is built. A network driving
    /// the shading normal (normal map) updates `h.N` (`h.Ns` keeps the smooth one).
    /// `cone_width` is the ray cone's world-space width at the hit; with the UV
    /// density it gives the texture footprint (`h.uv_footprint`) for mip selection.
    fn shade(&self, h: &mut Hit, cone_width: f32) -> (Material, Option<(&'a ShadingNetwork, Vec<[f32; 4]>)>) {
        if !h.diff_exact {
            h.uv_footprint = cone_width * h.uv_density;
        }
        match h.surf {
            Surf::Mat(i) => {
                let mut m = self.materials.get(i as usize).copied().unwrap_or_default();
                if let Some(Some(net)) = self.networks.get(i as usize) {
                    // Named primvars of the hit geometry
                    let (geo, prim, bu, bv) = (h.geometry, h.primitive, h.bu, h.bv);
                    let blas = self.scene.blas.get(geo as usize);
                    let lookup = move |name: &str| blas.and_then(|b| b.primvar(name, prim, bu, bv));
                    if let Some(surface) = net.surface() {
                        // Run even without textures: the closure structure lives in the program
                        let outs = net.run_outputs(h, &lookup);
                        if let Some(o) = surface.opacity {
                            m.geometry_opacity = outs.get(o as usize).map_or(1.0, |v| v[0]);
                        }
                        return (m, Some((net.as_ref(), outs)));
                    }
                    // Texture/node network overrides its bound parameters at this hit
                    if self.s.textures {
                        if let Some(nm) = net.apply(&mut m, h, &lookup) {
                            let n = V3::new(nm[0], nm[1], nm[2]);
                            if n.norm_squared() > 1e-12 {
                                // Normal map: keep it on the viewer's side of the surface
                                let n = n.normalize();
                                h.N = if n.dot(&h.Ng) < 0.0 { -n } else { n };
                                Self::orthonormalize_frame(h);
                            }
                        }
                    }
                }
                (m, None)
            }
            Surf::Ground => (maps::ground_material(&h.P, self.checker), None),
        }
    }

    /// Ray origin for leaving the surface in direction `dir` (either side).
    /// Shading normal adaptation (Keller et al. 2017, "The Iray Light Transport
    /// Simulation and Rendering System"): if the view direction is (nearly) below
    /// the shading hemisphere, or its mirror reflection would point below the
    /// geometric surface, bend the shading normal toward the geometric normal, by
    /// the smallest amount that makes both valid. Curves keep their ribbon normal.
    fn adapt_normal(h: &mut Hit, wo: &V3) {
        if h.curve {
            return;
        }
        let (ng, n0) = (h.Ng, h.N);
        let ok = |n: &V3| {
            let c = wo.dot(n);
            c >= 1e-3 && (n * (2.0 * c) - wo).dot(&ng) >= 1e-3
        };
        if ok(&n0) {
            return;
        }
        let at = |t: f32| (n0 * (1.0 - t) + ng * t).normalize();
        let (mut lo, mut hi) = (0.0f32, 1.0f32);
        for _ in 0..12 {
            let t = 0.5 * (lo + hi);
            if ok(&at(t)) {
                hi = t;
            } else {
                lo = t;
            }
        }
        h.N = at(hi);
    }

    /// A direction is only valid if it's on the same side of the shading and the
    /// geometric normal (Veach 1997, §5.3). Otherwise light "above" the smooth
    /// shading normal but below the actual surface would leak through it.
    /// On a smooth-shaded mesh (vertex normals) light above the smooth normal
    /// counts though below the flat face, as Arnold and Cycles have it: its
    /// ray leaves from the smooth surface (`offset`). Refusing it lit each
    /// face whole or not at all along the shadow edge: steps, faceted.
    #[inline]
    fn consistent(h: &Hit, wi: &V3) -> bool {
        h.curve || (wi.dot(&h.Ng) > 0.0) == (wi.dot(&h.N) > 0.0) || (Self::lifts(h) && wi.dot(&h.N) > 0.0)
    }

    #[inline]
    fn lifts(h: &Hit) -> bool {
        h.smooth
    }

    /// Where a ray leaving `h` along `dir` starts: off the side it leaves by;
    /// on a smooth-shaded mesh, leaving its front, from the smooth surface the
    /// vertex normals imply (Hanika 2021), so it clears its own face.
    fn offset(&self, h: &Hit, dir: &V3) -> P3 {
        let lift = Self::lifts(h);
        if dir.dot(&h.Ng) >= 0.0 || (lift && dir.dot(&h.N) > 0.0) {
            let base = if lift && (h.Ps - h.P).dot(&h.Ng) > 0.0 { h.Ps } else { h.P };
            base + h.Ng * self.eps
        } else {
            h.P - h.Ng * self.eps
        }
    }

    /// Environment radiance as a light (consistent with its sampling density).
    fn env_light(&self, d: &V3) -> V3 {
        if !self.env_on {
            return V3::zeros();
        }
        self.env.radiance(&self.to_env(d)) * self.env_scale
    }

    /// What camera rays see when they miss everything.
    fn camera_background(&self, d: &V3) -> V3 {
        if !self.env_on {
            V3::zeros()
        } else if self.env_is_hdri {
            if self.s.env_background {
                self.env_light(d)
            } else {
                V3::repeat(0.05)
            }
        } else {
            let mut c = mul3(rec709_to(self.s.working_space), sky_color(d));
            if self.sun {
                c += V3::repeat(d.dot(&self.light_dir).max(0.0).powf(800.0) * 6.0);
            }
            c
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Uniform direction inside a cone of half-angle `half` around `axis`.
fn cone_sample(axis: &V3, half: f32, u: [f32; 2]) -> V3 {
    let cos_max = half.cos();
    let cos_t = 1.0 - u[0] * (1.0 - cos_max);
    let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
    let phi = 2.0 * PI * u[1];
    let a = if axis.x.abs() > 0.9 { V3::y() } else { V3::x() };
    let t = axis.cross(&a).normalize();
    let b = axis.cross(&t);
    (t * (sin_t * phi.cos()) + b * (sin_t * phi.sin()) + axis * cos_t).normalize()
}

/// Jet-style colormap: blue (few tests) -> red (many tests)
fn heat(t: f32) -> V3 {
    let t = t.clamp(0.0, 1.0) * 4.0;
    V3::new(
        (1.5 - (t - 3.0).abs()).clamp(0.0, 1.0),
        (1.5 - (t - 2.0).abs()).clamp(0.0, 1.0),
        (1.5 - (t - 1.0).abs()).clamp(0.0, 1.0),
    )
}

/// Least-squares (x, y) with p ≈ a·x + b·y; (0, 0) when a and b are degenerate.
fn solve2(a: &V3, b: &V3, p: &V3) -> (f32, f32) {
    let (aa, ab, bb) = (a.dot(a), a.dot(b), b.dot(b));
    let det = aa * bb - ab * ab;
    if det.abs() < 1e-20 {
        return (0.0, 0.0);
    }
    let (ap, bp) = (a.dot(p), b.dot(p));
    let (x, y) = ((bb * ap - ab * bp) / det, (aa * bp - ab * ap) / det);
    if x.is_finite() && y.is_finite() {
        (x, y)
    } else {
        (0.0, 0.0)
    }
}

/// Whether a closure tree has lobes that transmit light (for transmissive shadows).
fn closure_transmits(c: &rray_shade::Closure) -> bool {
    use rray_shade::{Closure, Scatter};
    match c {
        Closure::Dielectric { scatter, .. } | Closure::Schlick { scatter, .. } => *scatter != Scatter::R,
        Closure::Translucent { .. } => true,
        Closure::Layer { top, base } | Closure::Mix { fg: top, bg: base, .. } | Closure::Add { a: top, b: base } => {
            closure_transmits(top) || closure_transmits(base)
        }
        Closure::Scale { bsdf, .. } => closure_transmits(bsdf),
        _ => false,
    }
}
