//! The render driver: runs a job on the current rayon pool, by scanline or in
//! spiral buckets, and gathers the ray counters.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use bvh::ray::Ray;
use rayon::prelude::*;

use crate::film::aov::FAR;
use crate::film::{Aov, AovImage, AovSample, FilterSampler, PixelFilter};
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
const SUMS: usize = 12;
/// In the sums after the beauty's: the samples' luminance, its square (for
/// adaptive sampling's noise estimate), and how many samples were taken
const LUM: usize = 9;
const LUM2: usize = 10;
const COUNT: usize = 11;

/// Whether a pixel's sums are clean enough to stop (adaptive sampling): at
/// least `min` samples, and the standard error of its luminance under
/// `threshold` of its brightness (floored, so dark pixels end too).
fn converged(s: &[f32], min: u32, threshold: f32) -> bool {
    let n = s[COUNT];
    if n < min.max(2) as f32 {
        return false;
    }
    let mean = s[LUM] / n;
    let var = ((s[LUM2] / n - mean * mean) * n / (n - 1.0)).max(0.0);
    (var / n).sqrt() <= threshold * mean.max(0.05)
}
/// The beauty's sums, then the AOVs' (each AOV's weighted sum, `Z`'s nearest)
const MAX_SUMS: usize = SUMS + 3 * crate::film::aov::COUNT + 3 * crate::film::lpe::MAX;
type Sums = [f32; MAX_SUMS];

/// An AOV's place in a pixel's sums.
#[derive(Clone, Copy)]
struct Slot {
    aov: Aov,
    at: usize,
    /// A light path expression's: its place in `RenderSettings::lpes`; a
    /// light group's: in `AovSample::groups`
    lpe: usize,
}

/// A pixel's sums before any sample (`Z` at its farthest).
fn fresh(slots: &[Slot]) -> Sums {
    let mut s = [0.0; MAX_SUMS];
    for sl in slots.iter().filter(|sl| sl.aov == Aov::Z) {
        s[sl.at] = FAR;
    }
    s
}

/// `add` (sums of more samples) into `px`: added, `Z` the nearer.
fn merge(px: &mut [f32], add: &Sums, slots: &[Slot]) {
    let z = slots.iter().find(|sl| sl.aov == Aov::Z).map(|sl| sl.at);
    for (i, (p, a)) in px.iter_mut().zip(add).enumerate() {
        if Some(i) == z {
            *p = p.min(*a);
        } else {
            *p += a;
        }
    }
}

/// A pixel's AOVs from its sums over `n` samples, onto `out`: weighted as the
/// beauty is, so the light AOVs add up to it; `Z` the nearest.
fn resolve_aovs(s: &[f32], n: u32, slots: &[Slot], out: &mut Vec<f32>) {
    let n = if s[COUNT] > 0.0 { s[COUNT] as u32 } else { n };
    let k = if s[4] > 1e-3 * n as f32 { 1.0 / s[4] } else { 1.0 / n.max(1) as f32 };
    for sl in slots {
        match sl.aov {
            Aov::Z => out.push(s[sl.at]),
            _ => out.extend(s[sl.at..sl.at + 3].iter().map(|v| v * k)),
        }
    }
}

/// A pixel from its sums over `n` samples: the filter-weighted mean, or the
/// plain mean where negative filter lobes cancelled the weights out (rare).
fn resolve(s: &[f32], n: u32) -> [f32; 4] {
    // Adaptive sampling stops pixels early: their own count
    let n = if s[COUNT] > 0.0 { s[COUNT] as u32 } else { n };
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
    let sss_lost = AtomicU64::new(0);
    let nodes = AtomicU64::new(0);
    let tri_tests = AtomicU64::new(0);
    let instance_entries = AtomicU64::new(0);
    let flush = |st: &Stats| {
        hit_rays.fetch_add(st.hit_rays, Ordering::Relaxed);
        shadow_rays.fetch_add(st.shadow_rays, Ordering::Relaxed);
        nodes.fetch_add(st.rt.nodes, Ordering::Relaxed);
        tri_tests.fetch_add(st.rt.tri_tests, Ordering::Relaxed);
        instance_entries.fetch_add(st.rt.instance_entries, Ordering::Relaxed);
        sss_lost.fetch_add(st.sss_lost, Ordering::Relaxed);
    };
    progress.store(0, Ordering::Relaxed);
    let cancelled = || current_gen.load(Ordering::Relaxed) != job.generation;

    // One pixel: spp camera paths, average. Linear RGBA out. (The firefly clamp is
    // applied to indirect light inside the path tracer.)
    // Reconstruction filter, applied by filter importance sampling: sample positions
    // follow the filter's shape (possibly beyond the pixel) and carry its sign; the
    // pixel is the weighted mean of its own samples. Diagnostic modes use a 1-px box.
    let filter = if shaded { FilterSampler::new(s.filter, s.filter_width) } else { FilterSampler::new(PixelFilter::Box, 1.0) };
    // AOVs: the path tracer's only, each AOV once
    let mut slots: Vec<Slot> = vec![];
    let mut names: Vec<String> = vec![];
    if shaded && !job.fast {
        let mut at = SUMS;
        for &aov in &s.aovs {
            if !matches!(aov, Aov::Lpe | Aov::LightGroups) && !slots.iter().any(|sl| sl.aov == aov) {
                slots.push(Slot { aov, at, lpe: 0 });
                names.push(aov.name().to_string());
                at += aov.channels();
            }
        }
        for lpe in 0..s.lpes.len().min(crate::film::lpe::MAX) {
            slots.push(Slot { aov: Aov::Lpe, at, lpe });
            names.push(s.lpes[lpe].0.clone());
            at += 3;
        }
        // Light groups: one AOV each, named after it
        if s.aovs.contains(&Aov::LightGroups) {
            for (group, name) in tracer.light_group_aovs() {
                slots.push(Slot { aov: Aov::LightGroups, at, lpe: group });
                names.push(name);
                at += 3;
            }
        }
        // A name taken twice (a light called `diffuse` beside the diffuse
        // AOV): the later one's `_group`
        for i in 1..names.len() {
            while names[..i].contains(&names[i]) {
                names[i].push_str("_group");
            }
        }
    }
    let ns = slots.last().map_or(SUMS, |sl| sl.at + sl.aov.channels());
    // Each pixel's AOVs, resolved
    let na = ns - SUMS;
    let slots = &slots[..];
    let aov_px = Mutex::new(if na > 0 { vec![0.0f32; w * h * na] } else { vec![] });
    // The caller's image gets the AOVs bucket by bucket too
    let shown = job.buckets.as_ref().filter(|img| na > 0 && img.width == w && img.height == h);
    if let Some(img) = shown {
        *img.aovs.lock().unwrap() =
            slots.iter().zip(&names).map(|(sl, name)| AovImage { aov: sl.aov, name: name.clone(), channels: sl.aov.channels(), data: vec![0.0; w * h * sl.aov.channels()] }).collect();
    }
    // A bucket's AOV rows (interleaved per pixel) into `aov_px`, and into the
    // caller's image
    let put_aovs = |x0: usize, x1: usize, y0: usize, y1: usize, rows: &[f32]| {
        if na == 0 {
            return;
        }
        let row = (x1 - x0) * na;
        {
            let mut px = aov_px.lock().unwrap();
            for (r, y) in (y0..y1).enumerate() {
                let d = (y * w + x0) * na;
                px[d..d + row].copy_from_slice(&rows[r * row..(r + 1) * row]);
            }
        }
        if let Some(img) = shown {
            let mut aovs = img.aovs.lock().unwrap();
            let mut off = 0;
            for a in aovs.iter_mut() {
                let ch = a.channels;
                for (r, y) in (y0..y1).enumerate() {
                    for x in x0..x1 {
                        let s = r * row + (x - x0) * na + off;
                        let d = (y * w + x) * ch;
                        a.data[d..d + ch].copy_from_slice(&rows[s..s + ch]);
                    }
                }
                off += ch;
            }
            drop(aovs);
            img.aov_rects.lock().unwrap().push((x0, y0, x1, y1));
        }
    };

    // Samples [from, to) of one pixel, summed: (filter-weighted colour, coverage,
    // weight sum, unweighted colour, unweighted coverage), resolved by `resolve`;
    // then the AOVs' (see `Slot`)
    // Adaptive sampling: a pixel stops once clean (`converged`)
    let adapt = (s.adaptive && shaded && spp > 1).then(|| (s.adaptive_min.clamp(1, spp), s.adaptive_threshold.max(1e-4)));
    let used = std::sync::atomic::AtomicU64::new(0);
    let samples = |x: usize, y: usize, from: u32, to: u32, stats: &mut Stats| -> Sums {
        let mut sums = fresh(slots);
        for si in from..to {
            // A whole pixel's samples at once (buckets): checked every 4
            if let Some((min, t)) = adapt {
                if from == 0 && si >= min && si % 4 == 0 && converged(&sums, min, t) {
                    break;
                }
            }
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
            let mut aov = AovSample::default();
            let (mut c, hit) = tracer.radiance(&ray, Some(&diff), &mut ps, stats, (na > 0).then_some(&mut aov));
            if !c.iter().all(|v| v.is_finite()) {
                c = V3::zeros();
                aov = AovSample::default();
            }
            let l = (0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z).min(16.0);
            let add = [c.x * wt, c.y * wt, c.z * wt, hit * wt, wt, c.x, c.y, c.z, hit, l, l * l, 1.0];
            for (s, a) in sums.iter_mut().zip(add) {
                *s += a;
            }
            for sl in slots {
                match sl.aov {
                    // Depth along the camera's axis, the nearest
                    Aov::Z => {
                        let z = if aov.hit { (aov.get(Aov::P) - v.eye.coords).dot(&v.fwd) } else { FAR };
                        sums[sl.at] = sums[sl.at].min(z);
                    }
                    a => {
                        let c = match a {
                            Aov::Lpe => aov.lpe[sl.lpe],
                            Aov::LightGroups => aov.groups[sl.lpe],
                            a => aov.get(a),
                        };
                        if c.iter().all(|v| v.is_finite()) {
                            for k in 0..3 {
                                sums[sl.at + k] += c[k] * wt;
                            }
                        }
                    }
                }
            }
        }
        used.fetch_add(sums[COUNT] as u64, Ordering::Relaxed);
        sums
    };

    let linear: Vec<f32> = match &job.buckets {
        // Progressive: the whole frame in passes of more samples each (1, 2, 4, …),
        // each pass in the spiral buckets from the centre, each bucket's samples
        // summed and resolved into `img` as it finishes
        Some(img) if job.progressive && img.width == w && img.height == h => {
            let n = img.order.len();
            let start = fresh(slots);
            let sums: Vec<Mutex<Vec<f32>>> = (0..n)
                .map(|k| {
                    let (x0, y0, x1, y1) = img.rect(k);
                    Mutex::new(start[..ns].repeat((x1 - x0) * (y1 - y0)))
                })
                .collect();
            let workers = rayon::current_num_threads().min(img.active.len()).max(1);
            let mut done = 0u32;
            let targets = pass_targets(spp);
            for to in targets {
                let (from, next) = (done, AtomicUsize::new(0));
                let (samples, next, flush, cancelled, sums, put_aovs) = (&samples, &next, &flush, &cancelled, &sums, &put_aovs);
                rayon::scope(|scope| {
                    for wi in 0..workers {
                        scope.spawn(move |_| {
                            let mut stats = Stats::default();
                            let (mut lin, mut aovs): (Vec<f32>, Vec<f32>) = (Vec::new(), Vec::new());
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
                                aovs.clear();
                                let mut i = 0;
                                for y in y0..y1 {
                                    for x in x0..x1 {
                                        let px = &mut bucket[i * ns..(i + 1) * ns];
                                        // Clean already: this pass leaves it
                                        if !adapt.is_some_and(|(min, t)| converged(px, min, t)) {
                                            let add = samples(x, y, from, to, &mut stats);
                                            merge(px, &add, slots);
                                        }
                                        lin.extend_from_slice(&resolve(px, to));
                                        resolve_aovs(px, to, slots, &mut aovs);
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
                                put_aovs(x0, x1, y0, y1, &aovs);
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
            let (samples, next, flush, cancelled, put_aovs) = (&samples, &next, &flush, &cancelled, &put_aovs);
            rayon::scope(|scope| {
                for wi in 0..workers {
                    scope.spawn(move |_| {
                        let mut stats = Stats::default();
                        let (mut lin, mut aovs): (Vec<f32>, Vec<f32>) = (Vec::new(), Vec::new());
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
                            aovs.clear();
                            for y in y0..y1 {
                                for x in x0..x1 {
                                    let px = samples(x, y, 0, spp, &mut stats);
                                    lin.extend_from_slice(&resolve(&px, spp));
                                    resolve_aovs(&px, spp, slots, &mut aovs);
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
                            put_aovs(x0, x1, y0, y1, &aovs);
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
                let mut aovs = vec![];
                for x in 0..w {
                    let px = samples(x, y, 0, spp, &mut stats);
                    row[x * 4..x * 4 + 4].copy_from_slice(&resolve(&px, spp));
                    resolve_aovs(&px, spp, slots, &mut aovs);
                }
                put_aovs(0, w, y, y + 1, &aovs);
                flush(&stats);
                progress.fetch_add(1, Ordering::Relaxed);
            });
            linear
        }
    };

    if cancelled() {
        return None;
    }
    // Camera samples taken (fewer than w·h·spp with adaptive sampling)
    let camera = used.load(Ordering::Relaxed);
    let hits = hit_rays.into_inner();
    let counters = RayCounters {
        camera,
        bounce: hits.saturating_sub(camera),
        shadow: shadow_rays.into_inner(),
        nodes: nodes.into_inner(),
        tri_tests: tri_tests.into_inner(),
        instance_entries: instance_entries.into_inner(),
        sss_lost: sss_lost.into_inner(),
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
        aovs: split_aovs(aov_px.into_inner().unwrap(), slots, na, &names),
    })
}

/// The AOVs, interleaved per pixel (`na` floats), as one image each.
fn split_aovs(px: Vec<f32>, slots: &[Slot], na: usize, names: &[String]) -> Vec<AovImage> {
    let mut off = 0;
    slots
        .iter()
        .zip(names)
        .map(|(sl, name)| {
            let ch = sl.aov.channels();
            let data = px.chunks_exact(na.max(1)).flat_map(|p| p[off..off + ch].iter().copied()).collect();
            off += ch;
            AovImage { aov: sl.aov, name: name.clone(), channels: ch, data }
        })
        .collect()
}
