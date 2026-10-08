//! Viewer / display transform.
//!
//! The renderer produces linear, scene-referred RGBA in its working colour space.
//! Nothing here affects a render; this only turns linear pixels into something for a
//! screen or an 8-bit file, through a display view (see `rray_color::view`: plain
//! sRGB, raw, or an ACES view baked from OCIO into a LUT).

use std::sync::Arc;

use rayon::prelude::*;
pub use rray_color::{ColorSpace, View, Views};

/// How linear pixels are shown.
#[derive(Clone, Debug)]
pub struct ViewTransform {
    /// Viewer exposure in stops (applied before the view)
    pub exposure: f32,
    /// The display view
    pub view: Arc<View>,
    /// The colour space the pixels are in (the render's working space)
    pub working: ColorSpace,
}

impl Default for ViewTransform {
    fn default() -> Self {
        Self { exposure: 0.0, view: Arc::new(View::srgb()), working: ColorSpace::AcesCg }
    }
}

/// sRGB opto-electronic transfer function (IEC 61966-2-1).
pub use rray_color::srgb_encode;

#[inline]
fn quantize(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

impl ViewTransform {
    /// A view by name from `views`, else plain sRGB.
    pub fn named(views: &Views, name: &str) -> Option<ViewTransform> {
        views.find(name).map(|view| ViewTransform { view, ..ViewTransform::default() })
    }

    /// One linear RGBA pixel → display RGBA8. `raw` pixels (diagnostic modes such
    /// as normals or heatmaps) are data, shown as-is.
    pub fn pixel(&self, c: [f32; 4], raw: bool) -> [u8; 4] {
        let p = self.view.prepare(self.working);
        Self::encode(&p, 2f32.powf(self.exposure), c, raw)
    }

    #[inline]
    fn encode(p: &rray_color::view::Prepared, gain: f32, c: [f32; 4], raw: bool) -> [u8; 4] {
        let alpha = quantize(c[3]);
        if raw {
            return [quantize(c[0]), quantize(c[1]), quantize(c[2]), alpha];
        }
        let d = p.apply([(c[0] * gain).max(0.0), (c[1] * gain).max(0.0), (c[2] * gain).max(0.0)]);
        [quantize(d[0]), quantize(d[1]), quantize(d[2]), alpha]
    }

    /// A whole linear RGBA image → display RGBA8 (parallel; the view is prepared once).
    pub fn image(&self, linear: &[f32], raw: bool) -> Vec<u8> {
        let p = self.view.prepare(self.working);
        let gain = 2f32.powf(self.exposure);
        let mut out = vec![0u8; linear.len()];
        out.par_chunks_mut(4 * 1024).zip(linear.par_chunks(4 * 1024)).for_each(|(o, l)| {
            for (dst, src) in o.chunks_exact_mut(4).zip(l.chunks_exact(4)) {
                dst.copy_from_slice(&Self::encode(&p, gain, [src[0], src[1], src[2], src[3]], raw));
            }
        });
        out
    }
}
