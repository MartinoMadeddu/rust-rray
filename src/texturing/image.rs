//! Image decoding and texel access.

use std::path::Path;
use std::sync::OnceLock;

/// Texel storage in the file's native precision (keeps 8-bit textures at 1 byte/channel).
pub enum Pixels {
    U8(Vec<u8>),
    U16(Vec<u16>),
    F32(Vec<f32>),
}

pub struct Image {
    pub width: usize,
    pub height: usize,
    /// 1 = gray, 2 = gray+alpha, 3 = RGB, 4 = RGBA
    pub channels: usize,
    pixels: Pixels,
    /// Color channels are sRGB-encoded and get decoded to linear on fetch
    srgb: bool,
}

pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// 8-bit sRGB → linear lookup (trivial initializer: no rayon, safe anywhere).
fn srgb_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|i| srgb_to_linear(i as f32 / 255.0)))
}

impl Image {
    /// Decode an image file. `srgb` requests sRGB→linear decoding of color
    /// channels; it is ignored for floating-point images (always linear).
    pub fn load(path: &Path, srgb: bool) -> Result<Image, String> {
        let mut reader = ::image::ImageReader::open(path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .with_guessed_format()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        reader.no_limits();
        let img = reader.decode().map_err(|e| format!("{}: {e}", path.display()))?;
        let (width, height) = (img.width() as usize, img.height() as usize);
        use ::image::DynamicImage as D;
        let (channels, pixels) = match img {
            D::ImageLuma8(b) => (1, Pixels::U8(b.into_raw())),
            D::ImageLumaA8(b) => (2, Pixels::U8(b.into_raw())),
            D::ImageRgb8(b) => (3, Pixels::U8(b.into_raw())),
            D::ImageRgba8(b) => (4, Pixels::U8(b.into_raw())),
            D::ImageLuma16(b) => (1, Pixels::U16(b.into_raw())),
            D::ImageLumaA16(b) => (2, Pixels::U16(b.into_raw())),
            D::ImageRgb16(b) => (3, Pixels::U16(b.into_raw())),
            D::ImageRgba16(b) => (4, Pixels::U16(b.into_raw())),
            D::ImageRgb32F(b) => (3, Pixels::F32(b.into_raw())),
            D::ImageRgba32F(b) => (4, Pixels::F32(b.into_raw())),
            other => (4, Pixels::U8(other.to_rgba8().into_raw())),
        };
        let srgb = srgb && !matches!(pixels, Pixels::F32(_));
        Ok(Image { width, height, channels, pixels, srgb })
    }

    pub fn bytes(&self) -> usize {
        match &self.pixels {
            Pixels::U8(d) => d.len(),
            Pixels::U16(d) => d.len() * 2,
            Pixels::F32(d) => d.len() * 4,
        }
    }

    #[inline]
    fn value(&self, idx: usize, color: bool) -> f32 {
        match &self.pixels {
            Pixels::U8(d) => {
                if color && self.srgb {
                    srgb_lut()[d[idx] as usize]
                } else {
                    d[idx] as f32 / 255.0
                }
            }
            Pixels::U16(d) => {
                let v = d[idx] as f32 / 65535.0;
                if color && self.srgb {
                    srgb_to_linear(v)
                } else {
                    v
                }
            }
            Pixels::F32(d) => d[idx],
        }
    }

    /// Linear RGBA of one texel.
    #[inline]
    pub fn texel(&self, x: usize, y: usize) -> [f32; 4] {
        let i = (y * self.width + x) * self.channels;
        match self.channels {
            1 => {
                let l = self.value(i, true);
                [l, l, l, 1.0]
            }
            2 => {
                let l = self.value(i, true);
                [l, l, l, self.value(i + 1, false)]
            }
            3 => [self.value(i, true), self.value(i + 1, true), self.value(i + 2, true), 1.0],
            _ => [self.value(i, true), self.value(i + 1, true), self.value(i + 2, true), self.value(i + 3, false)],
        }
    }
}
