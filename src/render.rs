//! Whitted-style raytracer on top of the `bvh` crate, parallelized with rayon,
//! with optional HDRI image-based lighting.

use std::f32::consts::PI;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use bvh::ray::Ray;
use rayon::prelude::*;

use crate::envmap::Environment;
use crate::rt::{Counters, RtRay};
use crate::scene::{Instance, Scene, HIDDEN, P3, V3};
use crate::shading::network::{EvalContext, ShadingNetwork};
use crate::shading::{maps, Material, OpenPbrBsdf, State};

// ---------------------------------------------------------------------------
// Camera
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub target: P3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub fov_deg: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Self { target: P3::origin(), yaw: 0.6, pitch: 0.35, distance: 8.0, fov_deg: 45.0 }
    }
}

impl Camera {
    pub fn eye(&self) -> P3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        self.target + V3::new(cp * sy, sp, cp * cy) * self.distance
    }

    /// (forward, right, up)
    pub fn basis(&self) -> (V3, V3, V3) {
        let fwd = (self.target - self.eye()).normalize();
        let right = fwd.cross(&V3::y()).normalize();
        let up = right.cross(&fwd);
        (fwd, right, up)
    }

    pub fn frame(&mut self, min: P3, max: P3) {
        let radius = ((max - min).norm() * 0.5).max(1e-3);
        self.target = nalgebra::center(&min, &max);
        let half = (self.fov_deg.to_radians() * 0.5).max(0.05);
        self.distance = radius / half.sin() * 1.05;
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.008;
        self.pitch = (self.pitch + dy * 0.008).clamp(-1.55, 1.55);
    }

    /// dx/dy in screen points; viewport_h in points.
    pub fn pan(&mut self, dx: f32, dy: f32, viewport_h: f32) {
        let (_, right, up) = self.basis();
        let scale = 2.0 * self.distance * (self.fov_deg.to_radians() * 0.5).tan() / viewport_h.max(1.0);
        self.target += (-right * dx + up * dy) * scale;
    }

    pub fn zoom(&mut self, factor: f32) {
        self.distance = (self.distance * factor).max(1e-4);
    }
}

// ---------------------------------------------------------------------------
// Settings / job / output
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderMode {
    Shaded,
    Normals,
    /// Colors each pixel by how many primitives its camera ray tested
    BvhHeatmap,
    /// Colors each pixel by how many BVH nodes its camera ray visited
    NodeHeatmap,
}

/// Scene lights (imported from USD).
#[derive(Clone, Debug, PartialEq)]
pub enum Light {
    /// Directional light; `dir` points toward the light, `angle` is the full cone angle (soft shadows).
    Distant { dir: V3, radiance: V3, angle: f32 },
    /// Sphere emitter (also used to approximate rect/disk/cylinder lights).
    /// `intensity` falls off with 1/d²; `facing` makes it one-sided.
    Sphere { pos: P3, radius: f32, intensity: V3, facing: Option<V3> },
}

#[derive(Clone, Debug, PartialEq)]
pub struct RenderSettings {
    pub mode: RenderMode,
    pub spp: u32,
    pub max_bounces: u32,
    pub shadows: bool,
    pub ground: bool,

    // Sun (directional light)
    pub sun_enabled: bool,
    pub sun_intensity: f32,
    pub light_azimuth: f32,
    pub light_elevation: f32,
    /// Procedural-sky ambient (only used without an HDRI)
    pub ambient: f32,

    // Environment / IBL
    pub env_intensity: f32,
    pub env_rotation: f32,
    pub env_background: bool,
    /// Environment light samples per shading point (next-event estimation)
    pub ibl_samples: u32,

    /// Evaluate texture / node networks (off = constant material values only).
    /// The app sets this per job: viewport toggle in Viewport mode, always on in Render.
    pub textures: bool,

    // Viewport (fast integrator)
    /// Cast one shadow ray per light in the viewport
    pub viewport_shadows: bool,
    /// Samples per pixel for the settled viewport image
    pub viewport_spp: u32,

    // USD lights
    pub usd_lights: bool,
    pub usd_light_scale: f32,

    // Film
    pub exposure: f32,
    pub filmic: bool,
    /// Max per-sample value (firefly suppression), 0 = off
    pub clamp: f32,

    pub heatmap_max: u32,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            mode: RenderMode::Shaded,
            spp: 4,
            max_bounces: 4,
            shadows: true,
            ground: true,
            sun_enabled: true,
            sun_intensity: 3.0,
            light_azimuth: 35.0,
            light_elevation: 50.0,
            ambient: 0.35,
            env_intensity: 1.0,
            env_rotation: 0.0,
            env_background: true,
            ibl_samples: 1,
            textures: false,
            viewport_shadows: true,
            viewport_spp: 1,
            usd_lights: true,
            usd_light_scale: 1.0,
            exposure: 0.0,
            filmic: true,
            clamp: 20.0,
            heatmap_max: 64,
        }
    }
}

pub struct RenderJob {
    pub generation: u64,
    pub width: usize,
    pub height: usize,
    pub camera: Camera,
    pub settings: RenderSettings,
    pub materials: Vec<Material>,
    /// Per material slot: optional texture/node network
    pub networks: Vec<Option<Arc<ShadingNetwork>>>,
    pub scene: Arc<Scene>,
    pub env: Option<Arc<Environment>>,
    pub lights: Vec<Light>,
    /// Low-resolution interaction preview
    pub preview: bool,
    /// Use the fast viewport integrator instead of the path tracer
    pub fast: bool,
}

pub struct RenderOutput {
    pub generation: u64,
    pub width: usize,
    pub height: usize,
    /// RGBA8
    pub pixels: Vec<u8>,
    pub elapsed: Duration,
    pub rays: u64,
    pub counters: RayCounters,
    pub preview: bool,
    pub fast: bool,
}

/// What one render traced (Phase 0 instrumentation).
#[derive(Clone, Copy, Debug, Default)]
pub struct RayCounters {
    pub camera: u64,
    /// Closest-hit rays after the camera ray (bounces, pass-throughs)
    pub bounce: u64,
    pub shadow: u64,
    pub nodes: u64,
    pub tri_tests: u64,
    pub instance_entries: u64,
}

impl RayCounters {
    pub fn total(&self) -> u64 {
        self.camera + self.bounce + self.shadow
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Renders on the *current* rayon pool. Returns None if cancelled
/// (i.e. `current_gen` moved on while rendering).
pub fn render(job: RenderJob, current_gen: &AtomicU64, progress: &AtomicUsize) -> Option<RenderOutput> {
    let start = Instant::now();
    let (w, h) = (job.width, job.height);
    let s = &job.settings;
    let lights: &[Light] = if s.usd_lights { &job.lights } else { &[] };
    // Ray-cone spread per pixel (radians), for texture mip selection
    let pixel_spread = 2.0 * (job.camera.fov_deg.to_radians() * 0.5).tan() / h as f32;
    let tracer = Tracer::new(&job.scene, &job.materials, &job.networks, s, job.env.as_deref(), lights, job.fast, pixel_spread);

    let eye = job.camera.eye();
    let (fwd, right, up) = job.camera.basis();
    let aspect = w as f32 / h as f32;
    let tan_half = (job.camera.fov_deg.to_radians() * 0.5).tan();
    let spp = s.spp.max(1);
    let shaded = s.mode == RenderMode::Shaded;
    let exposure = 2f32.powf(s.exposure);

    // Summed per scanline to keep atomic traffic low
    let hit_rays = AtomicU64::new(0);
    let shadow_rays = AtomicU64::new(0);
    let nodes = AtomicU64::new(0);
    let tri_tests = AtomicU64::new(0);
    let instance_entries = AtomicU64::new(0);
    progress.store(0, Ordering::Relaxed);
    let mut pixels = vec![0u8; w * h * 4];

    // One rayon task per scanline; work-stealing balances cheap sky rows vs. dense mesh rows.
    pixels.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
        if current_gen.load(Ordering::Relaxed) != job.generation {
            return; // cancelled
        }
        let mut stats = Stats::default();
        for x in 0..w {
            let mut acc = V3::zeros();
            for si in 0..spp {
                let mut rng = Rng::new(pcg_hash(x as u32 ^ pcg_hash(y as u32 ^ pcg_hash(si))));
                let (jx, jy) = if spp == 1 { (0.5, 0.5) } else { (rng.f32(), rng.f32()) };
                let px = (2.0 * (x as f32 + jx) / w as f32 - 1.0) * aspect * tan_half;
                let py = (1.0 - 2.0 * (y as f32 + jy) / h as f32) * tan_half;
                let ray = Ray::new(eye, fwd + right * px + up * py);
                let mut c = tracer.radiance(&ray, &mut rng, &mut stats);
                if !c.iter().all(|v| v.is_finite()) {
                    c = V3::zeros();
                }
                if shaded && s.clamp > 0.0 {
                    let m = c.max();
                    if m > s.clamp {
                        c *= s.clamp / m;
                    }
                }
                acc += c;
            }
            let mut c = acc / spp as f32;
            if shaded {
                c *= exposure;
                if s.filmic {
                    c = c.map(aces);
                }
            }
            let px = &mut row[x * 4..x * 4 + 4];
            px[0] = to_u8(c.x, shaded);
            px[1] = to_u8(c.y, shaded);
            px[2] = to_u8(c.z, shaded);
            px[3] = 255;
        }
        hit_rays.fetch_add(stats.hit_rays, Ordering::Relaxed);
        shadow_rays.fetch_add(stats.shadow_rays, Ordering::Relaxed);
        nodes.fetch_add(stats.rt.nodes, Ordering::Relaxed);
        tri_tests.fetch_add(stats.rt.tri_tests, Ordering::Relaxed);
        instance_entries.fetch_add(stats.rt.instance_entries, Ordering::Relaxed);
        progress.fetch_add(1, Ordering::Relaxed);
    });

    if current_gen.load(Ordering::Relaxed) != job.generation {
        return None;
    }
    let camera = (w * h) as u64 * spp as u64;
    let hits = hit_rays.into_inner();
    let counters = RayCounters {
        camera,
        bounce: hits.saturating_sub(camera),
        shadow: shadow_rays.into_inner(),
        nodes: nodes.into_inner(),
        tri_tests: tri_tests.into_inner(),
        instance_entries: instance_entries.into_inner(),
    };
    Some(RenderOutput {
        generation: job.generation,
        width: w,
        height: h,
        pixels,
        elapsed: start.elapsed(),
        rays: counters.total(),
        counters,
        preview: job.preview,
        fast: job.fast,
    })
}

// ---------------------------------------------------------------------------
// Tracer
// ---------------------------------------------------------------------------

/// Per-thread counters, summed into the render's [`RayCounters`].
#[derive(Default)]
struct Stats {
    /// Closest-hit rays (camera + bounces + viewport pass-throughs)
    hit_rays: u64,
    shadow_rays: u64,
    rt: Counters,
}

enum Surf {
    Mat(u32),
    Ground,
}

struct Hit {
    t: f32,
    p: P3,
    /// Shading normal, facing the incoming ray's side
    n: V3,
    /// Geometric normal, facing the incoming ray's side
    ng: V3,
    /// The ray hit the outside (front face) of the surface
    front: bool,
    /// Interpolated texture coordinates
    uv: [f32; 2],
    /// UV units per world unit at the hit (for texture footprints)
    uv_density: f32,
    surf: Surf,
}

/// Build the lazily-initialised shading data (OpenPBR albedo tables, procedural sky).
///
/// Must run on a thread that is *not* a worker of the render pool, before any
/// render starts: both initialisers use rayon internally, and a pool worker that
/// blocks inside a `OnceLock` initialiser can work-steal a render job that needs
/// the same `OnceLock`, deadlocking the whole pool.
pub fn warm_up() {
    crate::shading::tables::tables();
    procedural_sky();
}

/// Procedural sky used as the environment light when no HDRI is loaded,
/// so sky lighting goes through the same importance-sampled path as HDRIs.
fn procedural_sky() -> &'static Environment {
    static SKY: OnceLock<Environment> = OnceLock::new();
    SKY.get_or_init(|| {
        let (w, h) = (256usize, 128usize);
        let pixels = (0..w * h)
            .map(|k| {
                let d = crate::envmap::uv_to_dir((k % w) as f32 / w as f32 + 0.5 / w as f32, (k / w) as f32 / h as f32 + 0.5 / h as f32);
                let c = sky_color(&d);
                [c.x, c.y, c.z]
            })
            .collect();
        Environment::from_pixels("Procedural sky".into(), w, h, pixels).expect("procedural sky")
    })
}

fn sky_color(d: &V3) -> V3 {
    let t = 0.5 * (d.y + 1.0);
    V3::new(1.0, 1.0, 1.0) * (1.0 - t) + V3::new(0.45, 0.65, 1.0) * t
}

struct Tracer<'a> {
    scene: &'a Scene,
    materials: &'a [Material],
    networks: &'a [Option<Arc<ShadingNetwork>>],
    s: &'a RenderSettings,
    env: &'a Environment,
    env_is_hdri: bool,
    /// Radiance scale of the environment when used as a light
    env_scale: f32,
    lights: &'a [Light],
    /// Fast viewport integrator instead of the path tracer
    fast: bool,
    /// Angular width of one pixel's ray cone (radians)
    pixel_spread: f32,
    /// (sin, cos) of environment rotation around +Y
    env_rot: (f32, f32),
    light_dir: V3,
    eps: f32,
    ground_y: f32,
    checker: f32,
}

impl<'a> Tracer<'a> {
    fn new(
        scene: &'a Scene,
        materials: &'a [Material],
        networks: &'a [Option<Arc<ShadingNetwork>>],
        s: &'a RenderSettings,
        env: Option<&'a Environment>,
        lights: &'a [Light],
        fast: bool,
        pixel_spread: f32,
    ) -> Self {
        let (az, el) = (s.light_azimuth.to_radians(), s.light_elevation.to_radians());
        let light_dir = V3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos()).normalize();
        let (radius, ground_y) = match scene.bounds {
            Some((min, max)) => (((max - min).norm() * 0.5).max(1e-3), min.y),
            None => (1.0, 0.0),
        };
        let (env, env_is_hdri, env_scale) = match env {
            Some(e) => (e, true, s.env_intensity),
            None => (procedural_sky(), false, s.ambient),
        };
        Self {
            scene,
            materials,
            networks,
            s,
            env,
            env_is_hdri,
            env_scale,
            lights,
            fast,
            pixel_spread,
            env_rot: if env_is_hdri { s.env_rotation.to_radians().sin_cos() } else { (0.0, 1.0) },
            light_dir,
            eps: radius * 1e-4,
            ground_y,
            checker: radius * 0.15,
        }
    }

    /// World -> environment space (rotate by -rotation around Y)
    #[inline]
    fn to_env(&self, d: &V3) -> V3 {
        let (s, c) = self.env_rot;
        V3::new(c * d.x - s * d.z, d.y, s * d.x + c * d.z)
    }

    /// Environment -> world space
    #[inline]
    fn from_env(&self, d: &V3) -> V3 {
        let (s, c) = self.env_rot;
        V3::new(c * d.x + s * d.z, d.y, -s * d.x + c * d.z)
    }

    fn radiance(&self, ray: &Ray<f32, 3>, rng: &mut Rng, stats: &mut Stats) -> V3 {
        match self.s.mode {
            RenderMode::Shaded if self.fast => self.shade_viewport(ray, stats),
            RenderMode::Shaded => self.trace_path(ray, rng, stats),
            RenderMode::Normals => match self.closest_hit(ray, stats) {
                Some(h) => (h.n + V3::repeat(1.0)) * 0.5,
                None => V3::repeat(0.05),
            },
            RenderMode::BvhHeatmap => {
                let before = stats.rt.tri_tests;
                let _ = self.closest_hit(ray, stats);
                heat((stats.rt.tri_tests - before) as f32 / self.s.heatmap_max.max(1) as f32)
            }
            RenderMode::NodeHeatmap => {
                let before = stats.rt.nodes;
                let _ = self.closest_hit(ray, stats);
                heat((stats.rt.nodes - before) as f32 / self.s.heatmap_max.max(1) as f32)
            }
        }
    }

    /// Leaf test for flat (world-space) primitives.
    #[inline]
    fn test_flat(&self, ray: &RtRay, first: u32, count: u32, t_max: &mut f32, c: &mut Counters) -> Option<(u32, f32, f32)> {
        let mut best = None;
        for i in first..first + count {
            c.tri_tests += 1;
            if let Some((t, u, v)) = self.scene.shapes[i as usize].intersect(&ray.o, &ray.d, *t_max) {
                *t_max = t;
                best = Some((i, u, v));
            }
        }
        best
    }

    /// Ray in an instance's prototype space: (local ray, length scale).
    /// Local distances = world distances × scale.
    #[inline]
    fn to_instance(inst: &Instance, ray: &RtRay) -> Option<(RtRay, f32)> {
        let lo = inst.inv.point(&ray.o);
        let ld = inst.inv.vector(&ray.d);
        let len = ld.norm();
        (len > 0.0 && len.is_finite()).then(|| (RtRay::new(lo, ld / len), len))
    }

    /// Is a prototype part visible for this instance's material map?
    #[inline]
    fn part_visible(map: Option<&Vec<u32>>, part: u32) -> bool {
        map.map_or(true, |m| m.get(part as usize).is_some_and(|&x| x != HIDDEN))
    }

    fn closest_hit(&self, ray: &Ray<f32, 3>, stats: &mut Stats) -> Option<Hit> {
        stats.hit_rays += 1;
        let r = RtRay::new(ray.origin, ray.direction);
        let mut t_max = f32::INFINITY;
        // (primitive index, u, v, instance index, local length scale)
        let mut best: Option<(u32, f32, f32, Option<u32>, f32)> = None;

        // Flat (world-space) geometry
        if let Some(bvh) = &self.scene.bvh {
            bvh.closest(&r, &mut t_max, &mut stats.rt, |first, count, t, c| {
                if let Some((i, u, v)) = self.test_flat(&r, first, count, t, c) {
                    best = Some((i, u, v, None, 1.0));
                }
            });
        }
        // Instances: top-level BVH, each entered instance traced in its prototype's
        // space with the closest distance carried across instances
        if let Some(tlas) = &self.scene.tlas {
            let scene = self.scene;
            tlas.closest(&r, &mut t_max, &mut stats.rt, |first, count, t, c| {
                for ii in first..first + count {
                    let inst = &scene.instances[ii as usize];
                    c.instance_entries += 1;
                    let Some(blas) = scene.blas.get(inst.blas as usize) else { continue };
                    let Some(bbvh) = &blas.bvh else { continue };
                    let Some((lr, len)) = Self::to_instance(inst, &r) else { continue };
                    let map = scene.material_maps.get(inst.map as usize);
                    let mut lt = *t * len;
                    let mut local: Option<(u32, f32, f32)> = None;
                    bbvh.closest(&lr, &mut lt, c, |f, n, tm, c2| {
                        for j in f..f + n {
                            c2.tri_tests += 1;
                            let s = &blas.shapes[j as usize];
                            if !Self::part_visible(map, s.material) {
                                continue;
                            }
                            if let Some((tt, u, v)) = s.intersect(&lr.o, &lr.d, *tm) {
                                *tm = tt;
                                local = Some((j, u, v));
                            }
                        }
                    });
                    if let Some((j, u, v)) = local {
                        *t = lt / len;
                        best = Some((j, u, v, Some(ii), len));
                    }
                }
            });
        }

        let best_t = t_max;
        let mut hit = best.map(|(pi, u, v, inst, len)| {
            let p = ray.origin + ray.direction * best_t;
            match inst {
                None => {
                    let shape = &self.scene.shapes[pi as usize];
                    let (st, density) = shape.texcoord(&p, u, v);
                    Hit {
                        t: best_t,
                        p,
                        n: shape.normal(&p, u, v),
                        ng: shape.geometric_normal(&p),
                        front: true,
                        uv: st,
                        uv_density: density,
                        surf: Surf::Mat(shape.material),
                    }
                }
                Some(ii) => {
                    let inst = &self.scene.instances[ii as usize];
                    let shape = &self.scene.blas[inst.blas as usize].shapes[pi as usize];
                    // Shade in world space: normals go through the inverse-transpose
                    let pl = inst.inv.point(&p);
                    let nm = inst.inv.m.transpose();
                    let (st, density) = shape.texcoord(&pl, u, v);
                    let slot = self
                        .scene
                        .material_maps
                        .get(inst.map as usize)
                        .and_then(|m| m.get(shape.material as usize))
                        .copied()
                        .unwrap_or(HIDDEN);
                    Hit {
                        t: best_t,
                        p,
                        n: (nm * shape.normal(&pl, u, v)).normalize(),
                        ng: (nm * shape.geometric_normal(&pl)).normalize(),
                        front: true,
                        uv: st,
                        uv_density: density * len,
                        surf: Surf::Mat(slot),
                    }
                }
            }
        });

        // Analytic ground plane (kept out of the BVH so it doesn't bloat the root box)
        if self.s.ground && ray.direction.y.abs() > 1e-8 {
            let t = (self.ground_y - ray.origin.y) / ray.direction.y;
            if t > 0.0 && t < best_t {
                hit = Some(Hit {
                    t,
                    p: ray.origin + ray.direction * t,
                    n: V3::y(),
                    ng: V3::y(),
                    front: true,
                    uv: [0.0, 0.0],
                    uv_density: 0.0,
                    surf: Surf::Ground,
                });
            }
        }

        hit.map(|mut h| {
            h.front = h.ng.dot(&ray.direction) < 0.0;
            if !h.front {
                h.ng = -h.ng;
            }
            if h.n.dot(&h.ng) < 0.0 {
                h.n = -h.n;
            }
            h
        })
    }

    /// Shadow ray limited to `max_t`. `dir` must be normalized.
    fn occluded_dist(&self, origin: P3, dir: V3, max_t: f32, stats: &mut Stats) -> bool {
        stats.shadow_rays += 1;
        // The infinite ground plane blocks everything below the horizon
        if self.s.ground && dir.y < 0.0 && origin.y > self.ground_y {
            let t = (self.ground_y - origin.y) / dir.y;
            if t < max_t {
                return true;
            }
        }
        let r = RtRay::new(origin, dir);
        let scene = self.scene;
        if let Some(bvh) = &scene.bvh {
            let blocked = bvh.any(&r, max_t, &mut stats.rt, |first, count, c| {
                (first..first + count).any(|i| {
                    c.tri_tests += 1;
                    scene.shapes[i as usize].intersect(&r.o, &r.d, max_t).is_some()
                })
            });
            if blocked {
                return true;
            }
        }
        if let Some(tlas) = &scene.tlas {
            return tlas.any(&r, max_t, &mut stats.rt, |first, count, c| {
                for ii in first..first + count {
                    let inst = &scene.instances[ii as usize];
                    c.instance_entries += 1;
                    let Some(blas) = scene.blas.get(inst.blas as usize) else { continue };
                    let Some(bbvh) = &blas.bvh else { continue };
                    let Some((lr, len)) = Self::to_instance(inst, &r) else { continue };
                    let map = scene.material_maps.get(inst.map as usize);
                    let lt = max_t * len;
                    let blocked = bbvh.any(&lr, lt, c, |f, n, c2| {
                        (f..f + n).any(|j| {
                            c2.tri_tests += 1;
                            let s = &blas.shapes[j as usize];
                            Self::part_visible(map, s.material) && s.intersect(&lr.o, &lr.d, lt).is_some()
                        })
                    });
                    if blocked {
                        return true;
                    }
                }
                false
            });
        }
        false
    }

    fn occluded(&self, origin: P3, dir: V3, stats: &mut Stats) -> bool {
        self.occluded_dist(origin, dir, f32::INFINITY, stats)
    }

    /// Material at a hit. `cone_width` = world-space width of the ray cone at the
    /// hit; with the UV density it gives the texture footprint for mip selection.
    fn material(&self, h: &Hit, cone_width: f32) -> Material {
        match h.surf {
            Surf::Mat(i) => {
                let mut m = self.materials.get(i as usize).copied().unwrap_or_default();
                // Texture/node network overrides its bound parameters at this hit
                if self.s.textures {
                    if let Some(Some(net)) = self.networks.get(i as usize) {
                        net.apply(&mut m, &EvalContext { uv: h.uv, footprint: cone_width * h.uv_density });
                    }
                }
                m
            }
            Surf::Ground => maps::ground_material(&h.p, self.checker),
        }
    }

    /// Ray origin for leaving the surface in direction `dir` (either side).
    fn offset(&self, h: &Hit, dir: &V3) -> P3 {
        if dir.dot(&h.ng) >= 0.0 {
            h.p + h.ng * self.eps
        } else {
            h.p - h.ng * self.eps
        }
    }

    /// Environment radiance as a light (consistent with its sampling density).
    fn env_light(&self, d: &V3) -> V3 {
        self.env.radiance(&self.to_env(d)) * self.env_scale
    }

    /// What camera rays see when they miss everything.
    fn camera_background(&self, d: &V3) -> V3 {
        if self.env_is_hdri {
            if self.s.env_background {
                self.env_light(d)
            } else {
                V3::repeat(0.05)
            }
        } else {
            let mut c = sky_color(d);
            if self.s.sun_enabled {
                c += V3::repeat(d.dot(&self.light_dir).max(0.0).powf(800.0) * 6.0);
            }
            c
        }
    }

    /// Fast viewport shading: no secondary bounces, no MIS, no area/env light
    /// sampling. Direct light from each light's centre (optional shadow ray),
    /// environment from the prefiltered irradiance map plus one mirror lookup,
    /// and glass simply lets the scene behind show through (unrefracted).
    fn shade_viewport(&self, primary: &Ray<f32, 3>, stats: &mut Stats) -> V3 {
        let shadows = self.s.shadows && self.s.viewport_shadows;
        let mut ray = Ray::new(primary.origin, primary.direction);
        let mut throughput = V3::repeat(1.0);
        let mut color = V3::zeros();
        let mut travelled = 0.0f32;
        for pass in 0..6 {
            let Some(h) = self.closest_hit(&ray, stats) else {
                let bg = if pass == 0 { self.camera_background(&ray.direction) } else { self.env_light(&ray.direction) };
                return color + throughput.component_mul(&bg);
            };
            travelled += h.t;
            let mat = self.material(&h, travelled * self.pixel_spread);
            if mat.geometry_opacity < 0.5 {
                ray = Ray::new(self.offset(&h, &ray.direction), ray.direction);
                continue;
            }
            let state = State::new(h.p, h.n, -ray.direction, h.front);
            let bsdf = OpenPbrBsdf::prepare(&mat, &state, None, 0.5);
            let mut c = bsdf.emission;

            if self.s.sun_enabled {
                let l = self.light_dir;
                let f = bsdf.eval(&l);
                if f.max() > 0.0 && !(shadows && self.occluded(self.offset(&h, &l), l, stats)) {
                    c += f * self.s.sun_intensity;
                }
            }
            for light in self.lights {
                match light {
                    Light::Distant { dir, radiance, .. } => {
                        let f = bsdf.eval(dir);
                        if f.max() > 0.0 && !(shadows && self.occluded(self.offset(&h, dir), *dir, stats)) {
                            c += f.component_mul(radiance) * self.s.usd_light_scale;
                        }
                    }
                    Light::Sphere { pos, intensity, facing, .. } => {
                        let to = pos - h.p;
                        let dist2 = to.norm_squared().max(1e-12);
                        let dist = dist2.sqrt();
                        let l = to / dist;
                        let face = facing.map_or(1.0, |f| f.dot(&(-l)).max(0.0));
                        let f = bsdf.eval(&l);
                        if face > 0.0
                            && f.max() > 0.0
                            && !(shadows && self.occluded_dist(self.offset(&h, &l), l, dist - self.eps * 4.0, stats))
                        {
                            c += f.component_mul(intensity) * (self.s.usd_light_scale * face / dist2);
                        }
                    }
                }
            }

            // Environment without shadow rays: irradiance map + blurred mirror lookup
            let p = bsdf.preview;
            let irradiance = |d: &V3| self.env.irradiance(&self.to_env(d)) * self.env_scale;
            c += p.diffuse.component_mul(&irradiance(&h.n));
            let r = bsdf.reflect_dir();
            let spec_env = self.env_light(&r) * (1.0 - p.roughness) + irradiance(&r) * p.roughness;
            c += p.specular.component_mul(&spec_env);

            color += throughput.component_mul(&c);
            // Let transmissive surfaces show what's behind them, straight through
            if p.transmission.max() < 0.01 {
                return color;
            }
            throughput = throughput.component_mul(&p.transmission);
            ray = Ray::new(self.offset(&h, &ray.direction), ray.direction);
        }
        color
    }

    /// Unidirectional path tracer with next-event estimation.
    ///
    /// * delta / point lights (sun, USD lights) are sampled explicitly
    /// * the environment is sampled explicitly *and* reached by BSDF samples,
    ///   combined with the balance heuristic (MIS)
    /// * glass interiors attenuate by Beer's law; dispersion locks the path to one channel
    fn trace_path(&self, primary: &Ray<f32, 3>, rng: &mut Rng, stats: &mut Stats) -> V3 {
        let max_depth = self.s.max_bounces;
        let n_env = self.s.ibl_samples.max(1);
        let mut ray = Ray::new(primary.origin, primary.direction);
        let mut throughput = V3::repeat(1.0);
        let mut radiance = V3::zeros();
        let mut depth = 0u32;
        let mut last_pdf = 0.0f32; // pdf of the BSDF sample that produced `ray` (0 = camera)
        let mut medium: Option<V3> = None;
        let mut channel: Option<usize> = None;
        let mut cutouts = 0;
        // Ray cone: width at the current origin and angular spread (grows after bounces)
        let mut cone_width = 0.0f32;
        let mut cone_spread = self.pixel_spread;

        loop {
            let Some(h) = self.closest_hit(&ray, stats) else {
                let d = ray.direction;
                if depth == 0 {
                    radiance += throughput.component_mul(&self.camera_background(&d));
                } else {
                    let env_pdf = self.env.pdf(&self.to_env(&d)) * n_env as f32;
                    let w = if last_pdf > 0.0 { last_pdf / (last_pdf + env_pdf) } else { 1.0 };
                    radiance += throughput.component_mul(&self.env_light(&d)) * w;
                }
                break;
            };

            // Absorption inside a dielectric medium
            if let Some(mu) = medium {
                throughput = throughput.component_mul(&mu.map(|m| (-m * h.t).exp()));
            }

            cone_width += cone_spread * h.t;
            let mat = self.material(&h, cone_width);

            // geometry_opacity: stochastic cutout
            if mat.geometry_opacity < 1.0 && rng.f32() >= mat.geometry_opacity {
                cutouts += 1;
                if cutouts > 32 {
                    break;
                }
                ray = Ray::new(self.offset(&h, &ray.direction), ray.direction);
                continue;
            }

            let state = State::new(h.p, h.n, -ray.direction, h.front);
            let bsdf = OpenPbrBsdf::prepare(&mat, &state, channel, rng.f32());
            if let Some(w) = bsdf.channel_weight {
                throughput = throughput.component_mul(&w);
            }
            channel = bsdf.selected_channel;

            // Emissive surfaces are not light-sampled, so no MIS weight here
            radiance += throughput.component_mul(&bsdf.emission);

            radiance += throughput.component_mul(&self.direct_light(&bsdf, &h, n_env, rng, stats));
            if depth >= max_depth {
                break;
            }

            let Some(sample) = bsdf.sample([rng.f32(), rng.f32(), rng.f32(), rng.f32()]) else { break };
            throughput = throughput.component_mul(&sample.weight);
            last_pdf = sample.pdf;
            // Secondary rays see textures through wider cones (cheap ray-cone heuristic)
            cone_spread += if sample.pdf < 50.0 { 0.2 } else { self.pixel_spread };
            if sample.transmitted && !bsdf.thin_walled() {
                medium = if h.front { bsdf.interior_absorption } else { None };
            }
            ray = Ray::new(self.offset(&h, &sample.wi), sample.wi);
            depth += 1;

            // Russian roulette
            if depth >= 3 {
                let q = throughput.max().clamp(0.05, 0.95);
                if rng.f32() > q {
                    break;
                }
                throughput /= q;
            }
            if !throughput.iter().all(|x| x.is_finite()) {
                break;
            }
        }
        radiance
    }

    /// Next-event estimation: sun, USD lights and the environment.
    fn direct_light(&self, bsdf: &OpenPbrBsdf, h: &Hit, n_env: u32, rng: &mut Rng, stats: &mut Stats) -> V3 {
        let mut sum = V3::zeros();

        if self.s.sun_enabled {
            let l = self.light_dir;
            let f = bsdf.eval(&l);
            if f.max() > 0.0 && !(self.s.shadows && self.occluded(self.offset(h, &l), l, stats)) {
                sum += f * self.s.sun_intensity;
            }
        }

        for light in self.lights {
            match light {
                Light::Distant { dir, radiance, angle } => {
                    // Jitter inside the light's cone -> soft shadows
                    let l = if *angle > 0.0 { cone_sample(dir, *angle * 0.5, rng) } else { *dir };
                    let f = bsdf.eval(&l);
                    if f.max() <= 0.0 || (self.s.shadows && self.occluded(self.offset(h, &l), l, stats)) {
                        continue;
                    }
                    sum += f.component_mul(radiance) * self.s.usd_light_scale;
                }
                Light::Sphere { pos, radius, intensity, facing } => {
                    let target = if *radius > 0.0 { pos + rng.on_unit_sphere() * *radius } else { *pos };
                    let to = target - h.p;
                    let dist2 = to.norm_squared();
                    if dist2 < 1e-12 {
                        continue;
                    }
                    let dist = dist2.sqrt();
                    let l = to / dist;
                    let face = facing.map_or(1.0, |f| f.dot(&(-l)).max(0.0));
                    if face <= 0.0 {
                        continue;
                    }
                    let f = bsdf.eval(&l);
                    if f.max() <= 0.0 {
                        continue;
                    }
                    if self.s.shadows && self.occluded_dist(self.offset(h, &l), l, dist - self.eps * 4.0, stats) {
                        continue;
                    }
                    sum += f.component_mul(intensity) * (self.s.usd_light_scale * face / dist2);
                }
            }
        }

        // Environment: importance-sampled, MIS against BSDF sampling
        for _ in 0..n_env {
            let Some((d_env, env_pdf)) = self.env.sample(rng.f32(), rng.f32()) else { continue };
            let wi = self.from_env(&d_env);
            let f = bsdf.eval(&wi);
            if f.max() <= 0.0 || self.occluded(self.offset(h, &wi), wi, stats) {
                continue;
            }
            let light_pdf = env_pdf * n_env as f32;
            let w = light_pdf / (light_pdf + bsdf.pdf(&wi));
            sum += self.env.radiance(&d_env).component_mul(&f) * (self.env_scale * w / light_pdf);
        }
        sum
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Uniform direction inside a cone of half-angle `half` around `axis`.
fn cone_sample(axis: &V3, half: f32, rng: &mut Rng) -> V3 {
    let cos_max = half.cos();
    let cos_t = 1.0 - rng.f32() * (1.0 - cos_max);
    let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
    let phi = 2.0 * PI * rng.f32();
    let a = if axis.x.abs() > 0.9 { V3::y() } else { V3::x() };
    let t = axis.cross(&a).normalize();
    let b = axis.cross(&t);
    (t * (sin_t * phi.cos()) + b * (sin_t * phi.sin()) + axis * cos_t).normalize()
}

/// ACES filmic approximation (Narkowicz 2015)
fn aces(x: f32) -> f32 {
    let x = x.max(0.0);
    ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
}

fn to_u8(v: f32, gamma: bool) -> u8 {
    let v = v.clamp(0.0, 1.0);
    let v = if gamma { v.powf(1.0 / 2.2) } else { v };
    (v * 255.0 + 0.5) as u8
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

fn pcg_hash(i: u32) -> u32 {
    let state = i.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

/// Tiny xorshift RNG: deterministic per pixel/sample, no shared state between threads.
struct Rng(u32);

impl Rng {
    fn new(seed: u32) -> Self {
        Rng(seed | 1)
    }
    fn next(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }
    fn f32(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1u32 << 24) as f32
    }
    fn on_unit_sphere(&mut self) -> V3 {
        let v = self.in_unit_sphere();
        let n = v.norm();
        if n > 1e-6 { v / n } else { V3::y() }
    }
    fn in_unit_sphere(&mut self) -> V3 {
        loop {
            let v = V3::new(self.f32() * 2.0 - 1.0, self.f32() * 2.0 - 1.0, self.f32() * 2.0 - 1.0);
            if v.norm_squared() < 1.0 {
                return v;
            }
        }
    }
}
