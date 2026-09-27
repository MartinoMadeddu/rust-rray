//! The render driver: runs a job on the current rayon pool, by scanline or in
//! spiral buckets, and gathers the ray counters.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use bvh::ray::Ray;
use rayon::prelude::*;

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
    crate::integrator::procedural_sky();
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
