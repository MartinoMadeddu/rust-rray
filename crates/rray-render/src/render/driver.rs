//! The render driver: runs a job on the current rayon pool, by scanline or in
//! spiral buckets, and gathers the ray counters.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use bvh::ray::Ray;
use rayon::prelude::*;

use crate::film::{FilterSampler, PixelFilter};
use crate::geom::V3;
use crate::integrator::{Stats, Tracer};
use crate::lights::LightSet;
use crate::sampling::{PathSampler, SamplerSetup};

use super::{RayCounters, RenderJob, RenderMode, RenderOutput};

/// Build the lazily-initialised shading data (OpenPBR albedo tables, procedural sky).
///
/// Must run on a thread that is *not* a worker of the render pool, before any
/// render starts: both initialisers use rayon internally, and a pool worker that
/// blocks inside a `OnceLock` initialiser can work-steal a render job that needs
/// the same `OnceLock`, deadlocking the whole pool.
pub fn warm_up() {
    crate::shading::tables::tables();
    // Every working space's sky (each is a small 256×128 map)
    for ws in rray_color::ColorSpace::ALL {
        crate::integrator::procedural_sky(ws);
    }
}

/// Renders on the *current* rayon pool. Returns None if cancelled
/// (i.e. `current_gen` moved on while rendering).
///
/// Interaction previews render by scanline; everything else renders in spiral
/// buckets into `job.buckets`, which the UI displays as they complete, or with
/// `job.progressive`, in passes of more samples each over the whole frame, each
/// pass in the same spiral buckets (`progress` counts the passes done; see
/// [`pass_targets`]).
/// Per-pixel sums of a progressive render (see `samples` in [`render`]).
const SUMS: usize = 9;
type Sums = [f32; SUMS];

/// A pixel from its sums over `n` samples: the filter-weighted mean, or the
/// plain mean where negative filter lobes cancelled the weights out (rare).
fn resolve(s: &Sums, n: u32) -> [f32; 4] {
    if s[4] > 1e-3 * n as f32 {
        [s[0] / s[4], s[1] / s[4], s[2] / s[4], (s[3] / s[4]).clamp(0.0, 1.0)]
    } else {
        let k = 1.0 / n.max(1) as f32;
        [s[5] * k, s[6] * k, s[7] * k, s[8] * k]
    }
}

/// The samples per pixel reached after each pass of a progressive render of
/// `spp` samples: 1, 2, 4, 8, … then `spp` (each pass doubles the samples so
/// far; powers of two keep Z-Sobol's samples well spread at every pass).
pub fn pass_targets(spp: u32) -> Vec<u32> {
    let spp = spp.max(1);
    let mut out = vec![];
    let mut n = 1;
    while n < spp {
        out.push(n);
        n *= 2;
    }
    out.push(spp);
    out
}

pub fn render(job: RenderJob, current_gen: &AtomicU64, progress: &AtomicUsize) -> Option<RenderOutput> {
    // Texture tile cache: this render's budget; statistics restart (tiles stay cached)
    crate::texturing::set_budget_mb(job.settings.texture_cache_mb);
    crate::texturing::set_max_anisotropy(job.settings.texture_max_aniso);
    if !job.fast {
        crate::texturing::tilecache::reset_stats();
    }
    let start = Instant::now();
    let (w, h) = (job.width, job.height);
    let s = &job.settings;
    let no_lights = LightSet::default();
    let lights: &LightSet = if s.usd_lights { &job.lights } else { &no_lights };
    // Ray-cone spread per pixel (radians), for texture mip selection
    // Depth of field off: pinholes. Motion blur off: an instant
    let lens = |v: crate::camera::View| if s.depth_of_field { v } else { crate::camera::View { lens_radius: 0.0, ..v } };
    let view = lens(job.view);
    let view_close = job.view_close.map(lens);
    let motion_blur = s.motion_blur && s.allow_motion_blur;
    let pixel_spread = 2.0 * view.tan_y / h as f32;
    let tracer = Tracer::new(&job.scene, &job.materials, &job.networks, s, job.env.as_deref(), lights, job.fast, pixel_spread);

    let spp = s.spp.max(1);
    // Ray differentials span the texture footprint (1 pixel by default). No 1/√spp
    // shrinking as in PBRT: that reads much finer mip levels at high sample counts,
    // which makes large textures slow; production renderers keep ~1 pixel too
    let diff_scale = s.texture_footprint.clamp(0.05, 8.0);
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

    // One pixel: spp camera paths, average. Linear RGBA out. (The firefly clamp is
    // applied to indirect light inside the path tracer.)
    // Reconstruction filter, applied by filter importance sampling: sample positions
    // follow the filter's shape (possibly beyond the pixel) and carry its sign; the
    // pixel is the weighted mean of its own samples. Diagnostic modes use a 1-px box.
    let filter = if shaded { FilterSampler::new(s.filter, s.filter_width) } else { FilterSampler::new(PixelFilter::Box, 1.0) };
    // Samples [from, to) of one pixel, summed: (filter-weighted colour, coverage,
    // weight sum, unweighted colour, unweighted coverage), resolved by `resolve`
    let samples = |x: usize, y: usize, from: u32, to: u32, stats: &mut Stats| -> Sums {
        let mut sums = [0.0f32; SUMS];
        for si in from..to {
            let mut ps = PathSampler::new(&sampler, x as u32, y as u32, si);
            let (off, wt) = if spp == 1 { ([0.0, 0.0], 1.0) } else { filter.sample(ps.camera()) };
            let sx = 2.0 * (x as f32 + 0.5 + off[0]) / w as f32 - 1.0;
            let sy = 1.0 - 2.0 * (y as f32 + 0.5 + off[1]) / h as f32;
            // Motion blur: this path's time within the shutter, and the camera then
            // (only drawn when on, so static renders keep their sample sequence)
            stats.time = if motion_blur { ps.time() } else { 0.0 };
            let v = match (&view_close, motion_blur) {
                (Some(close), true) => view.lerp(close, stats.time),
                _ => view,
            };
            let lens = if v.lens_radius > 0.0 { ps.lens() } else { [0.0, 0.0] };
            let (origin, dir) = v.ray(sx, sy, lens);
            let ray = Ray::new(origin, dir);
            // Ray differential: one texture-footprint step (see `diff_scale`)
            let diff = v.differential(sx, sy, w, h, diff_scale);
            let (mut c, hit) = tracer.radiance(&ray, Some(&diff), &mut ps, stats);
            if !c.iter().all(|v| v.is_finite()) {
                c = V3::zeros();
            }
            let add = [c.x * wt, c.y * wt, c.z * wt, hit * wt, wt, c.x, c.y, c.z, hit];
            for (s, a) in sums.iter_mut().zip(add) {
                *s += a;
            }
        }
        sums
    };
    let pixel = |x: usize, y: usize, stats: &mut Stats| -> [f32; 4] { resolve(&samples(x, y, 0, spp, stats), spp) };

    let linear: Vec<f32> = match &job.buckets {
        // Progressive: the whole frame in passes of more samples each (1, 2, 4, …),
        // each pass in the spiral buckets from the centre, each bucket's samples
        // summed and resolved into `img` as it finishes
        Some(img) if job.progressive && img.width == w && img.height == h => {
            let n = img.order.len();
            let sums: Vec<Mutex<Vec<f32>>> = (0..n)
                .map(|k| {
                    let (x0, y0, x1, y1) = img.rect(k);
                    Mutex::new(vec![0.0f32; (x1 - x0) * (y1 - y0) * SUMS])
                })
                .collect();
            let workers = rayon::current_num_threads().min(img.active.len()).max(1);
            let mut done = 0u32;
            for to in pass_targets(spp) {
                let (from, next) = (done, AtomicUsize::new(0));
                let (samples, next, flush, cancelled, sums) = (&samples, &next, &flush, &cancelled, &sums);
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
                                let mut bucket = sums[k].lock().unwrap();
                                lin.clear();
                                let mut i = 0;
                                for y in y0..y1 {
                                    for x in x0..x1 {
                                        let add = samples(x, y, from, to, &mut stats);
                                        let px: &mut Sums = (&mut bucket[i * SUMS..(i + 1) * SUMS]).try_into().unwrap();
                                        for (s, a) in px.iter_mut().zip(add) {
                                            *s += a;
                                        }
                                        lin.extend_from_slice(&resolve(px, to));
                                        i += 1;
                                    }
                                }
                                drop(bucket);
                                let row = (x1 - x0) * 4;
                                {
                                    let mut lb = img.linear.lock().unwrap();
                                    for (r, y) in (y0..y1).enumerate() {
                                        let d = (y * w + x0) * 4;
                                        lb[d..d + row].copy_from_slice(&lin[r * row..(r + 1) * row]);
                                    }
                                }
                                img.dirty.store(true, Ordering::Release);
                            }
                            img.active[wi].store(0, Ordering::Relaxed);
                            flush(&stats);
                        });
                    }
                });
                if cancelled() {
                    return None;
                }
                done = to;
                progress.fetch_add(1, Ordering::Relaxed);
            }
            img.linear.lock().unwrap().clone()
        }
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
