//! Pixel reconstruction filters, applied by **filter importance sampling**
//! (Ernst et al. 2006; the approach PBRT-v4 uses).
//!
//! Instead of splatting each sample into every pixel the filter covers, each
//! pixel draws its sample positions from the filter's shape (over the filter's
//! full width) and weights them by the filter's sign. The pixel is the weighted
//! mean of its own samples, so samples never touch neighbouring pixels: bucket
//! rendering, stratified samplers and adaptive sampling keep working unchanged.

/// Reconstruction filter kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PixelFilter {
    /// Uniform weight over the width (width 1 = each sample counts for its own pixel)
    #[default]
    Box,
    /// Mitchell–Netravali cubic, B = C = 1/3: sharp, little aliasing, slight ringing
    Mitchell,
}

impl PixelFilter {
    /// Default width in pixels (full width, not radius).
    pub fn default_width(self) -> f32 {
        match self {
            PixelFilter::Box => 1.0,
            PixelFilter::Mitchell => 4.0,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            PixelFilter::Box => "Box",
            PixelFilter::Mitchell => "Mitchell",
        }
    }
}

/// Mitchell–Netravali 1D kernel on |x| ∈ [0, 2].
fn mitchell_1d(x: f32) -> f32 {
    const B: f32 = 1.0 / 3.0;
    const C: f32 = 1.0 / 3.0;
    let x = x.abs();
    if x < 1.0 {
        ((12.0 - 9.0 * B - 6.0 * C) * x * x * x + (-18.0 + 12.0 * B + 6.0 * C) * x * x + (6.0 - 2.0 * B)) / 6.0
    } else if x < 2.0 {
        ((-B - 6.0 * C) * x * x * x + (6.0 * B + 30.0 * C) * x * x + (-12.0 * B - 48.0 * C) * x + (8.0 * B + 24.0 * C)) / 6.0
    } else {
        0.0
    }
}

const TABLE: usize = 256;

/// Samples sub-pixel offsets distributed like a (separable) filter.
#[derive(Clone, Debug)]
pub struct FilterSampler {
    kind: PixelFilter,
    radius: f32,
    /// 1D CDF of |f| over [−radius, radius] in `TABLE` bins (Mitchell)
    cdf: Vec<f32>,
}

impl FilterSampler {
    /// `width` in pixels; ≤ 0 uses the filter's default width.
    pub fn new(kind: PixelFilter, width: f32) -> FilterSampler {
        let width = if width > 0.0 { width } else { kind.default_width() };
        let radius = 0.5 * width;
        let cdf = match kind {
            PixelFilter::Box => Vec::new(),
            PixelFilter::Mitchell => {
                let mut cdf = vec![0.0f32; TABLE + 1];
                for i in 0..TABLE {
                    let x = -radius + (i as f32 + 0.5) / TABLE as f32 * 2.0 * radius;
                    cdf[i + 1] = cdf[i] + Self::eval_1d(kind, radius, x).abs();
                }
                let total = cdf[TABLE].max(1e-12);
                cdf.iter_mut().for_each(|c| *c /= total);
                cdf
            }
        };
        FilterSampler { kind, radius, cdf }
    }

    /// Filter value along one axis at offset `x` (pixels from the pixel centre).
    fn eval_1d(kind: PixelFilter, radius: f32, x: f32) -> f32 {
        match kind {
            PixelFilter::Box => {
                if x.abs() <= radius {
                    1.0
                } else {
                    0.0
                }
            }
            // The kernel spans |t| ≤ 2; stretch it to the requested radius
            PixelFilter::Mitchell => mitchell_1d(2.0 * x / radius),
        }
    }

    fn sample_1d(&self, u: f32) -> (f32, f32) {
        match self.kind {
            PixelFilter::Box => ((2.0 * u - 1.0) * self.radius, 1.0),
            PixelFilter::Mitchell => {
                // Invert the piecewise-constant CDF of |f|
                let i = self.cdf.partition_point(|&c| c <= u).clamp(1, TABLE) - 1;
                let (c0, c1) = (self.cdf[i], self.cdf[i + 1]);
                let t = if c1 > c0 { (u - c0) / (c1 - c0) } else { 0.5 };
                let x = -self.radius + (i as f32 + t) / TABLE as f32 * 2.0 * self.radius;
                let sign = if Self::eval_1d(self.kind, self.radius, x) < 0.0 { -1.0 } else { 1.0 };
                (x, sign)
            }
        }
    }

    /// Sub-pixel offset from the pixel centre (in pixels) for 2D sample `u`, and
    /// the sample's weight. With importance sampling proportional to |f| the
    /// weight's magnitude is constant, so only its sign matters.
    pub fn sample(&self, u: [f32; 2]) -> ([f32; 2], f32) {
        let (dx, sx) = self.sample_1d(u[0]);
        let (dy, sy) = self.sample_1d(u[1]);
        ([dx, dy], sx * sy)
    }

    pub fn kind(&self) -> PixelFilter {
        self.kind
    }
}
