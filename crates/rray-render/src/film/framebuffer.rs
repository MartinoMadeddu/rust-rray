//! Bucket framebuffer shared between render workers and the viewer.

use std::sync::atomic::{AtomicBool, AtomicU32};
use std::sync::Mutex;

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
    /// The AOVs asked for, as they fill in (black until their bucket is done)
    pub aovs: Mutex<Vec<crate::film::AovImage>>,
    /// Rectangles (x0, y0, x1, y1) whose AOVs changed since the caller last
    /// took them (`take_aov_rects`), so it copies only those
    pub aov_rects: Mutex<Vec<(usize, usize, usize, usize)>>,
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
            aovs: Mutex::new(Vec::new()),
            aov_rects: Mutex::new(Vec::new()),
        }
    }

    /// Buckets in `order` instead (spiral when made).
    pub fn ordered(mut self, order: crate::render::BucketOrder) -> Self {
        if order == crate::render::BucketOrder::Random {
            // Shuffled the same way each time (xorshift, Fisher-Yates)
            let mut s = 0x9E37_79B9_7F4A_7C15u64;
            for i in (1..self.order.len()).rev() {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                self.order.swap(i, (s % (i as u64 + 1)) as usize);
            }
        }
        self
    }

    /// The rectangles whose AOVs changed since last asked.
    pub fn take_aov_rects(&self) -> Vec<(usize, usize, usize, usize)> {
        std::mem::take(&mut *self.aov_rects.lock().unwrap())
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
