//! Viewer / display transform.
//!
//! The renderer produces linear, scene-referred RGBA. Nothing here affects a
//! render; this only turns linear pixels into something for a screen or an
//! 8-bit file.

use rayon::prelude::*;

/// How linear pixels are shown.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewTransform {
    /// Viewer exposure in stops
    pub exposure: f32,
    /// Optional ACES filmic look (Narkowicz fit) before encoding
    pub aces: bool,
    /// Encode with the sRGB transfer function (off = raw linear values on screen)
    pub srgb: bool,
}

impl Default for ViewTransform {
    fn default() -> Self {
        Self { exposure: 0.0, aces: false, srgb: true }
    }
}

/// sRGB opto-electronic transfer function (IEC 61966-2-1).
#[inline]
pub fn srgb_encode(v: f32) -> f32 {
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// ACES filmic approximation (Narkowicz 2015).
#[inline]
pub fn aces(x: f32) -> f32 {
    let x = x.max(0.0);
    ((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)).clamp(0.0, 1.0)
}

#[inline]
fn quantize(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

impl ViewTransform {
    /// One linear RGBA pixel → display RGBA8. `raw` pixels (diagnostic modes such
    /// as normals or heatmaps) are data, shown as-is.
    #[inline]
    pub fn pixel(&self, c: [f32; 4], raw: bool) -> [u8; 4] {
        let alpha = quantize(c[3]);
        if raw {
            return [quantize(c[0]), quantize(c[1]), quantize(c[2]), alpha];
        }
        let gain = 2f32.powf(self.exposure);
        let enc = |v: f32| {
            let mut v = (v * gain).max(0.0);
            if self.aces {
                v = aces(v);
            }
            if self.srgb {
                v = srgb_encode(v.min(1.0));
            }
            quantize(v)
        };
        [enc(c[0]), enc(c[1]), enc(c[2]), alpha]
    }

    /// A whole linear RGBA image → display RGBA8 (parallel).
    pub fn image(&self, linear: &[f32], raw: bool) -> Vec<u8> {
        let mut out = vec![0u8; linear.len()];
        out.par_chunks_mut(4 * 1024).zip(linear.par_chunks(4 * 1024)).for_each(|(o, l)| {
            for (dst, src) in o.chunks_exact_mut(4).zip(l.chunks_exact(4)) {
                dst.copy_from_slice(&self.pixel([src[0], src[1], src[2], src[3]], raw));
            }
        });
        out
    }
}
