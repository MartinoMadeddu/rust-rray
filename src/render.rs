//! Whitted-style raytracer on top of the `bvh` crate, parallelized with rayon,
//! with optional HDRI image-based lighting.

use std::f32::consts::PI;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use bvh::ray::Ray;
use rayon::prelude::*;

use crate::envmap::Environment;
use crate::lights::LightSet;
use crate::rt::{Counters, RtRay};
use crate::sampling::{dim, PathSampler, SamplerKind, SamplerSetup};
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

impl Camera {
    /// The orbit camera as a renderer view (vertical FOV, no roll).
    pub fn view(&self, width: usize, height: usize) -> View {
        let (fwd, right, up) = self.basis();
        let tan_y = (self.fov_deg.to_radians() * 0.5).tan();
        let tan_x = tan_y * width as f32 / height.max(1) as f32;
        View { eye: self.eye(), fwd, right, up, tan_x, tan_y, offset: [0.0, 0.0] }
    }
}

/// What the renderer actually uses as a camera: a pinhole with its full basis
/// (so roll is kept) and the film window as half-extent tangents plus offsets.
/// The GUI orbit camera and USD cameras both produce one.
#[derive(Clone, Copy, Debug)]
pub struct View {
    pub eye: P3,
    pub fwd: V3,
    pub right: V3,
    pub up: V3,
    /// tan(half horizontal / vertical field of view)
    pub tan_x: f32,
    pub tan_y: f32,
    /// Film offset in tangent units (USD aperture offsets / focal length)
    pub offset: [f32; 2],
}

impl View {
    /// Primary ray direction for film coordinates in [-1, 1] (x right, y up).
    #[inline]
    pub fn direction(&self, sx: f32, sy: f32) -> V3 {
        self.fwd + self.right * (sx * self.tan_x + self.offset[0]) + self.up * (sy * self.tan_y + self.offset[1])
    }

    /// USD camera: full transform basis, apertures and offsets. When the image
    /// aspect differs from the film back, the aperture is expanded to fit
    /// (USD's default `expandAperture` conform policy).
    pub fn from_usd(cam: &crate::usd::UsdCamera, width: usize, height: usize) -> View {
        let f = cam.focal_length.max(1e-6);
        let mut tan_x = cam.h_aperture / (2.0 * f);
        let mut tan_y = cam.v_aperture / (2.0 * f);
        let image_aspect = width as f32 / height.max(1) as f32;
        if tan_x / tan_y < image_aspect {
            tan_x = tan_y * image_aspect;
        } else {
            tan_y = tan_x / image_aspect;
        }
        View {
            eye: cam.eye,
            fwd: cam.forward,
            right: cam.right,
            up: cam.up,
            tan_x,
            tan_y,
            offset: [cam.h_offset / f, cam.v_offset / f],
        }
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
    /// Light samples per shading point (each picks a light through the light BVH)
    pub light_samples: u32,
    /// Area lights visible to camera rays (always visible in reflections)
    pub lights_camera_visible: bool,
    pub usd_light_scale: f32,

    // Film (render-side; the display transform lives in `display::ViewTransform`)
    /// Max per-sample value (firefly suppression), 0 = off
    pub clamp: f32,

    pub heatmap_max: u32,
    /// Sample generator
    pub sampler: SamplerKind,
    /// Bucket size in pixels (final renders)
    pub bucket_size: u32,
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
            light_samples: 1,
            lights_camera_visible: false,
            usd_light_scale: 1.0,
            clamp: 20.0,
            heatmap_max: 64,
            sampler: SamplerKind::ZSobol,
            bucket_size: 32,
        }
    }
}

pub struct RenderJob {
    pub generation: u64,
    pub width: usize,
    pub height: usize,
    pub view: View,
    pub settings: RenderSettings,
    pub materials: Vec<Material>,
    /// Per material slot: optional texture/node network
    pub networks: Vec<Option<Arc<ShadingNetwork>>>,
    pub scene: Arc<Scene>,
    pub env: Option<Arc<Environment>>,
    pub lights: Arc<LightSet>,
    /// Low-resolution interaction preview
    pub preview: bool,
    /// Use the fast viewport integrator instead of the path tracer
    pub fast: bool,
    /// Render in spiral buckets into this shared image (None = scanlines)
    pub buckets: Option<Arc<ProgressImage>>,
}

pub struct RenderOutput {
    pub generation: u64,
    pub width: usize,
    pub height: usize,
    /// Linear, scene-referred RGBA (alpha = camera-ray coverage)
    pub linear: Vec<f32>,
    /// Diagnostic (non-radiance) image: display without the view transform
    pub raw: bool,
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

/// A framebuffer that fills in bucket by bucket while a render runs, shared
/// with the UI (which uploads it whenever `dirty` is set).
pub struct ProgressImage {
    pub width: usize,
    pub height: usize,
    pub bucket: usize,
    /// Bucket grid cells in render order (square spiral from the centre)
    pub order: Vec<(usize, usize)>,
    /// Linear RGBA: finished buckets, and an upscaled preview elsewhere so
    /// unfinished areas aren't black
    pub linear: Mutex<Vec<f32>>,
    /// Diagnostic render (shown without the view transform)
    pub raw: bool,
    pub dirty: AtomicBool,
    /// Per worker: index into `order` + 1 of the bucket being rendered (0 = idle)
    pub active: Vec<AtomicU32>,
}

impl ProgressImage {
    pub fn new(width: usize, height: usize, bucket: usize, underlay: Option<(usize, usize, &[f32])>, workers: usize, raw: bool) -> Self {
        let bucket = bucket.max(8);
        let (bx, by) = (width.div_ceil(bucket), height.div_ceil(bucket));
        let mut linear = vec![0f32; width * height * 4];
        // Nearest-neighbour upscale of the last image shown (typically the interaction preview)
        match underlay {
            Some((uw, uh, src)) if uw > 0 && uh > 0 && src.len() == uw * uh * 4 => {
                for y in 0..height {
                    let sy = (y * uh / height).min(uh - 1);
                    for x in 0..width {
                        let sx = (x * uw / width).min(uw - 1);
                        let (d, s) = ((y * width + x) * 4, (sy * uw + sx) * 4);
                        linear[d..d + 4].copy_from_slice(&src[s..s + 4]);
                    }
                }
            }
            _ => linear.chunks_exact_mut(4).for_each(|p| p.copy_from_slice(&[0.005, 0.005, 0.005, 1.0])),
        }
        Self {
            width,
            height,
            bucket,
            order: spiral_order(bx, by),
            linear: Mutex::new(linear),
            raw,
            dirty: AtomicBool::new(true),
            active: (0..workers.max(1)).map(|_| AtomicU32::new(0)).collect(),
        }
    }

    /// Pixel rectangle (x0, y0, x1, y1) of the k-th bucket in render order.
    pub fn rect(&self, k: usize) -> (usize, usize, usize, usize) {
        let (bx, by) = self.order[k];
        let (x0, y0) = (bx * self.bucket, by * self.bucket);
        (x0, y0, (x0 + self.bucket).min(self.width), (y0 + self.bucket).min(self.height))
    }
}

/// Square spiral over a bx × by grid, starting at the centre cell.
fn spiral_order(bx: usize, by: usize) -> Vec<(usize, usize)> {
    let total = bx * by;
    let mut out = Vec::with_capacity(total);
    if total == 0 {
        return out;
    }
    let (mut x, mut y) = ((bx as i64 - 1) / 2, (by as i64 - 1) / 2);
    let inside = |x: i64, y: i64| x >= 0 && y >= 0 && (x as usize) < bx && (y as usize) < by;
    out.push((x as usize, y as usize));
    let dirs = [(1i64, 0i64), (0, 1), (-1, 0), (0, -1)];
    let (mut step, mut d) = (1i64, 0usize);
    let limit = 2 * bx.max(by) as i64 + 4;
    while out.len() < total && step <= limit {
        for _ in 0..2 {
            let (dx, dy) = dirs[d % 4];
            for _ in 0..step {
                x += dx;
                y += dy;
                if inside(x, y) {
                    out.push((x as usize, y as usize));
                }
            }
            d += 1;
        }
        step += 1;
    }
    out
}

/// Renders on the *current* rayon pool. Returns None if cancelled
/// (i.e. `current_gen` moved on while rendering).
///
/// Interaction previews render by scanline; everything else renders in spiral
/// buckets into `job.buckets`, which the UI displays as they complete.
pub fn render(job: RenderJob, current_gen: &AtomicU64, progress: &AtomicUsize) -> Option<RenderOutput> {
    let start = Instant::now();
    let (w, h) = (job.width, job.height);
    let s = &job.settings;
    let no_lights = LightSet::default();
    let lights: &LightSet = if s.usd_lights { &job.lights } else { &no_lights };
    // Ray-cone spread per pixel (radians), for texture mip selection
    let view = job.view;
    let pixel_spread = 2.0 * view.tan_y / h as f32;
    let tracer = Tracer::new(&job.scene, &job.materials, &job.networks, s, job.env.as_deref(), lights, job.fast, pixel_spread);

    let spp = s.spp.max(1);
    let shaded = s.mode == RenderMode::Shaded;
    let sampler = SamplerSetup::new(s.sampler, spp, w, h, 0x5eed_1234_abcd_0001);

    // Summed per bucket / scanline to keep atomic traffic low
    let hit_rays = AtomicU64::new(0);
    let shadow_rays = AtomicU64::new(0);
    let nodes = AtomicU64::new(0);
    let tri_tests = AtomicU64::new(0);
    let instance_entries = AtomicU64::new(0);
    let flush = |st: &Stats| {
        hit_rays.fetch_add(st.hit_rays, Ordering::Relaxed);
        shadow_rays.fetch_add(st.shadow_rays, Ordering::Relaxed);
        nodes.fetch_add(st.rt.nodes, Ordering::Relaxed);
        tri_tests.fetch_add(st.rt.tri_tests, Ordering::Relaxed);
        instance_entries.fetch_add(st.rt.instance_entries, Ordering::Relaxed);
    };
    progress.store(0, Ordering::Relaxed);
    let cancelled = || current_gen.load(Ordering::Relaxed) != job.generation;

    // One pixel: spp camera paths, firefly clamp, average. Linear RGBA out.
    let pixel = |x: usize, y: usize, stats: &mut Stats| -> [f32; 4] {
        let mut acc = V3::zeros();
        let mut coverage = 0.0f32;
        for si in 0..spp {
            let mut ps = PathSampler::new(&sampler, x as u32, y as u32, si);
            let [jx, jy] = if spp == 1 { [0.5, 0.5] } else { ps.camera() };
            let sx = 2.0 * (x as f32 + jx) / w as f32 - 1.0;
            let sy = 1.0 - 2.0 * (y as f32 + jy) / h as f32;
            let ray = Ray::new(view.eye, view.direction(sx, sy));
            let (mut c, hit) = tracer.radiance(&ray, &mut ps, stats);
            coverage += hit;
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
        let c = acc / spp as f32;
        [c.x, c.y, c.z, coverage / spp as f32]
    };

    let linear: Vec<f32> = match &job.buckets {
        // Spiral buckets: workers pull buckets in order from a shared counter
        Some(img) if img.width == w && img.height == h => {
            let next = AtomicUsize::new(0);
            let n = img.order.len();
            let workers = rayon::current_num_threads().min(img.active.len()).max(1);
            let (pixel, next, flush, cancelled) = (&pixel, &next, &flush, &cancelled);
            rayon::scope(|scope| {
                for wi in 0..workers {
                    scope.spawn(move |_| {
                        let mut stats = Stats::default();
                        let mut lin: Vec<f32> = Vec::new();
                        loop {
                            if cancelled() {
                                break;
                            }
                            let k = next.fetch_add(1, Ordering::Relaxed);
                            if k >= n {
                                break;
                            }
                            img.active[wi].store(k as u32 + 1, Ordering::Relaxed);
                            let (x0, y0, x1, y1) = img.rect(k);
                            lin.clear();
                            for y in y0..y1 {
                                for x in x0..x1 {
                                    lin.extend_from_slice(&pixel(x, y, &mut stats));
                                }
                            }
                            let row = (x1 - x0) * 4;
                            {
                                let mut lb = img.linear.lock().unwrap();
                                for (r, y) in (y0..y1).enumerate() {
                                    let d = (y * w + x0) * 4;
                                    lb[d..d + row].copy_from_slice(&lin[r * row..(r + 1) * row]);
                                }
                            }
                            img.dirty.store(true, Ordering::Release);
                            progress.fetch_add(1, Ordering::Relaxed);
                        }
                        img.active[wi].store(0, Ordering::Relaxed);
                        flush(&stats);
                    });
                }
            });
            if cancelled() {
                return None;
            }
            let lb = img.linear.lock().unwrap().clone();
            lb
        }
        // Scanlines (interaction previews): work-stealing balances cheap and dense rows
        _ => {
            let mut linear = vec![0f32; w * h * 4];
            linear.par_chunks_mut(w * 4).enumerate().for_each(|(y, row)| {
                if cancelled() {
                    return;
                }
                let mut stats = Stats::default();
                for x in 0..w {
                    row[x * 4..x * 4 + 4].copy_from_slice(&pixel(x, y, &mut stats));
                }
                flush(&stats);
                progress.fetch_add(1, Ordering::Relaxed);
            });
            linear
        }
    };

    if cancelled() {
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
        linear,
        raw: !shaded,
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
    /// Surface / fibre tangent (curves: along the curve)
    #[allow(dead_code)]
    tangent: V3,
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
    lights: &'a LightSet,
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

    /// Linear radiance along a camera ray, plus coverage (1 if it hit geometry).
    fn radiance(&self, ray: &Ray<f32, 3>, ps: &mut PathSampler, stats: &mut Stats) -> (V3, f32) {
        match self.s.mode {
            RenderMode::Shaded if self.fast => self.shade_viewport(ray, stats),
            RenderMode::Shaded => self.trace_path(ray, ps, stats),
            RenderMode::Normals => match self.closest_hit(ray, stats) {
                Some(h) => ((h.n + V3::repeat(1.0)) * 0.5, 1.0),
                None => (V3::repeat(0.05), 0.0),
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

    /// Ray in an instance's BLAS space: (local ray, length scale).
    /// Local distances = world distances × scale. Identity instances pass through.
    #[inline]
    fn to_instance(inst: &Instance, ray: &RtRay) -> Option<(RtRay, f32)> {
        if inst.identity {
            return Some((*ray, 1.0));
        }
        let lo = inst.inv.point(&ray.o);
        let ld = inst.inv.vector(&ray.d);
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
                    let inst = &scene.instances[ii as usize];
                    c.instance_entries += 1;
                    let blas = &scene.blas[inst.blas as usize];
                    let Some(bbvh) = &blas.bvh else { continue };
                    let Some((lr, len)) = Self::to_instance(inst, &r) else { continue };
                    let map = scene.material_maps.get(inst.map as usize);
                    let mut lt = *t * len;
                    let mut local: Option<(u32, f32, f32)> = None;
                    bbvh.closest(&lr, &mut lt, c, |f, n, tm, c2| {
                        for j in f..f + n {
                            c2.tri_tests += 1;
                            if !Self::part_visible(map, blas.part_of(j)) {
                                continue;
                            }
                            if let Some((tt, u, v)) = blas.intersect(j, &lr.o, &lr.d, *tm) {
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
            let slot = self
                .scene
                .material_maps
                .get(inst.map as usize)
                .and_then(|m| m.get(blas.part_of(j) as usize))
                .copied()
                .unwrap_or(HIDDEN);
            // Shading data only for the final hit; instanced hits go back to world
            // space through the inverse-transpose
            if inst.identity {
                let sf = blas.surface(j, &p, u, v, &ray.direction);
                Hit {
                    t: best_t,
                    p,
                    n: sf.n,
                    ng: sf.ng,
                    tangent: sf.tangent,
                    front: true,
                    uv: sf.uv,
                    uv_density: sf.uv_density,
                    surf: Surf::Mat(slot),
                }
            } else {
                let pl = inst.inv.point(&p);
                let dl = inst.inv.vector(&ray.direction).normalize();
                let nm = inst.inv.m.transpose();
                let sf = blas.surface(j, &pl, u, v, &dl);
                Hit {
                    t: best_t,
                    p,
                    n: (nm * sf.n).normalize(),
                    ng: (nm * sf.ng).normalize(),
                    // Tangents are directions: they transform with the object→world matrix
                    tangent: inst.xf.vector(&sf.tangent).normalize(),
                    front: true,
                    uv: sf.uv,
                    uv_density: sf.uv_density * len,
                    surf: Surf::Mat(slot),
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
                    tangent: V3::x(),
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
        let Some(tlas) = &self.scene.tlas else { return false };
        let r = RtRay::new(origin, dir);
        let scene = self.scene;
        tlas.any(&r, max_t, &mut stats.rt, |first, count, c| {
            for ii in first..first + count {
                let inst = &scene.instances[ii as usize];
                c.instance_entries += 1;
                let blas = &scene.blas[inst.blas as usize];
                let Some(bbvh) = &blas.bvh else { continue };
                let Some((lr, len)) = Self::to_instance(inst, &r) else { continue };
                let map = scene.material_maps.get(inst.map as usize);
                let lt = max_t * len;
                let blocked = bbvh.any(&lr, lt, c, |f, n, c2| {
                    (f..f + n).any(|j| {
                        c2.tri_tests += 1;
                        Self::part_visible(map, blas.part_of(j)) && blas.intersect(j, &lr.o, &lr.d, lt).is_some()
                    })
                });
                if blocked {
                    return true;
                }
            }
            false
        })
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
    fn shade_viewport(&self, primary: &Ray<f32, 3>, stats: &mut Stats) -> (V3, f32) {
        let shadows = self.s.shadows && self.s.viewport_shadows;
        let mut ray = Ray::new(primary.origin, primary.direction);
        let mut throughput = V3::repeat(1.0);
        let mut color = V3::zeros();
        let mut travelled = 0.0f32;
        let mut covered = false;
        for pass in 0..6 {
            let Some(h) = self.closest_hit(&ray, stats) else {
                let bg = if pass == 0 { self.camera_background(&ray.direction) } else { self.env_light(&ray.direction) };
                return (color + throughput.component_mul(&bg), if covered { 1.0 } else { 0.0 });
            };
            travelled += h.t;
            let mat = self.material(&h, travelled * self.pixel_spread);
            if mat.geometry_opacity < 0.5 {
                ray = Ray::new(self.offset(&h, &ray.direction), ray.direction);
                continue;
            }
            covered = true;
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
            for dl in &self.lights.distant {
                let f = bsdf.eval(&dl.dir);
                if f.max() > 0.0 && !(shadows && self.occluded(self.offset(&h, &dl.dir), dl.dir, stats)) {
                    c += f.component_mul(&dl.irradiance) * self.s.usd_light_scale;
                }
            }
            // Local lights approximated as points at their centres (first 256)
            for (l, dist, e) in self.lights.viewport_iter(&h.p) {
                let f = bsdf.eval(&l);
                if f.max() > 0.0 && !(shadows && self.occluded_dist(self.offset(&h, &l), l, dist * 0.999, stats)) {
                    c += f.component_mul(&e) * self.s.usd_light_scale;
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
                return (color, 1.0);
            }
            throughput = throughput.component_mul(&p.transmission);
            ray = Ray::new(self.offset(&h, &ray.direction), ray.direction);
        }
        (color, if covered { 1.0 } else { 0.0 })
    }

    /// Unidirectional path tracer with next-event estimation.
    ///
    /// * delta / point lights (sun, USD lights) are sampled explicitly
    /// * the environment is sampled explicitly *and* reached by BSDF samples,
    ///   combined with the balance heuristic (MIS)
    /// * glass interiors attenuate by Beer's law; dispersion locks the path to one channel
    fn trace_path(&self, primary: &Ray<f32, 3>, ps: &mut PathSampler, stats: &mut Stats) -> (V3, f32) {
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
        // Alpha: did the camera ray land on a (non-cutout) surface?
        let mut covered = false;

        // Previous shading point (for light-selection pdfs when a BSDF ray hits a light)
        let mut prev: Option<(P3, V3)> = None;
        let n_ls = self.s.light_samples.max(1) as f32;
        loop {
            let hit = self.closest_hit(&ray, stats);
            // Area lights along this ray (they don't occlude; the ray carries on)
            if self.lights.has_area_lights() {
                let t_scene = hit.as_ref().map_or(f32::INFINITY, |h| h.t);
                if let Some(lh) = self.lights.intersect(&ray.origin, &ray.direction, t_scene) {
                    let le = self.lights.hit_radiance(&lh, &ray.direction) * self.s.usd_light_scale;
                    if depth == 0 && cutouts == 0 {
                        if lh.camera_visible || self.s.lights_camera_visible {
                            radiance += throughput.component_mul(&le);
                        }
                    } else if le.max() > 0.0 {
                        // MIS against light sampling (power heuristic)
                        let w = match prev {
                            Some((pp, pn)) if last_pdf > 0.0 => {
                                let pl = self.lights.pdf_hit(&pp, &pn, &lh) * n_ls;
                                last_pdf * last_pdf / (last_pdf * last_pdf + pl * pl)
                            }
                            _ => 1.0,
                        };
                        radiance += throughput.component_mul(&le) * w;
                    }
                }
            }
            let Some(h) = hit else {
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

            // Fixed dimension block per path vertex (cutout pass-throughs get their own)
            ps.set_bounce(depth + 1000 * cutouts);
            // geometry_opacity: stochastic cutout
            if mat.geometry_opacity < 1.0 && ps.get1(dim::CUTOUT) >= mat.geometry_opacity {
                cutouts += 1;
                if cutouts > 32 {
                    break;
                }
                ray = Ray::new(self.offset(&h, &ray.direction), ray.direction);
                continue;
            }

            if depth == 0 {
                covered = true;
            }
            let state = State::new(h.p, h.n, -ray.direction, h.front);
            let bsdf = OpenPbrBsdf::prepare(&mat, &state, channel, ps.get1(dim::CHANNEL));
            if let Some(w) = bsdf.channel_weight {
                throughput = throughput.component_mul(&w);
            }
            channel = bsdf.selected_channel;

            // Emissive surfaces are not light-sampled, so no MIS weight here
            radiance += throughput.component_mul(&bsdf.emission);

            radiance += throughput.component_mul(&self.direct_light(&bsdf, &h, n_env, ps, stats));
            if depth >= max_depth {
                break;
            }

            let [u1, u2] = ps.get2(dim::BSDF);
            let Some(sample) = bsdf.sample([ps.get1(dim::LOBE), u1, u2, ps.get1(dim::REFRACT)]) else { break };
            prev = Some((h.p, h.n));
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
                if ps.get1(dim::RR) > q {
                    break;
                }
                throughput /= q;
            }
            if !throughput.iter().all(|x| x.is_finite()) {
                break;
            }
        }
        (radiance, if covered { 1.0 } else { 0.0 })
    }

    /// Next-event estimation: sun, USD lights and the environment.
    fn direct_light(&self, bsdf: &OpenPbrBsdf, h: &Hit, n_env: u32, ps: &mut PathSampler, stats: &mut Stats) -> V3 {
        let mut sum = V3::zeros();

        if self.s.sun_enabled {
            let l = self.light_dir;
            let f = bsdf.eval(&l);
            if f.max() > 0.0 && !(self.s.shadows && self.occluded(self.offset(h, &l), l, stats)) {
                sum += f * self.s.sun_intensity;
            }
        }

        // Distant USD lights: few and at infinity, sampled directly at every hit
        for (li, dl) in self.lights.distant.iter().enumerate() {
            let u = ps.get2(dim::DISTANT + 2 * li as u32);
            let l = if dl.angle > 0.0 { cone_sample(&dl.dir, dl.angle * 0.5, u) } else { dl.dir };
            let f = bsdf.eval(&l);
            if f.max() <= 0.0 || (self.s.shadows && self.occluded(self.offset(h, &l), l, stats)) {
                continue;
            }
            sum += f.component_mul(&dl.irradiance) * self.s.usd_light_scale;
        }

        // Local lights: picked through the light BVH by importance at this point,
        // sampled by solid angle, MIS-weighted against BSDF sampling (power heuristic)
        if self.lights.local_count() > 0 {
            let n_ls = self.s.light_samples.max(1);
            for k in 0..n_ls {
                let us = ps.get1(dim::LIGHTS + 3 * k);
                let u = ps.get2(dim::LIGHTS + 3 * k + 1);
                let Some(ls) = self.lights.sample_local(&h.p, &h.n, us, u) else { continue };
                let f = bsdf.eval(&ls.wi);
                if f.max() <= 0.0 {
                    continue;
                }
                if self.s.shadows && self.occluded_dist(self.offset(h, &ls.wi), ls.wi, ls.dist * (1.0 - 1e-4) - self.eps * 4.0, stats) {
                    continue;
                }
                let pl = ls.pdf * n_ls as f32;
                let w = if ls.delta {
                    1.0
                } else {
                    let pb = bsdf.pdf(&ls.wi);
                    pl * pl / (pl * pl + pb * pb)
                };
                sum += f.component_mul(&ls.radiance) * (self.s.usd_light_scale * w / pl);
            }
        }

        // Environment: importance-sampled, MIS against BSDF sampling
        for k in 0..n_env {
            let [e1, e2] = ps.get2(dim::ENV + 2 * k);
            let Some((d_env, env_pdf)) = self.env.sample(e1, e2) else { continue };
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