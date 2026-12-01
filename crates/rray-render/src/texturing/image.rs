//! Image decoding and texel access.
//!
//! OpenEXR files go through the `exr` crate directly (not `image`), so we keep
//! half-float precision (half the memory of f32), read only the channels we use,
//! and load every mip level stored in the file. Everything else uses `image`.

use std::path::Path;
use std::sync::OnceLock;

use exr::prelude::f16;

/// Texel storage in the file's native precision.
pub enum Pixels {
    U8(Vec<u8>),
    U16(Vec<u16>),
    F16(Vec<f16>),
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

fn is_exr(path: &Path) -> bool {
    if path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("exr")) {
        return true;
    }
    // Magic number 0x762f3101
    let mut magic = [0u8; 4];
    std::fs::File::open(path)
        .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut magic))
        .map(|_| magic == [0x76, 0x2f, 0x31, 0x01])
        .unwrap_or(false)
}

impl Image {
    /// 8/16-bit texels (as read; built mips are float)
    pub fn is_integer(&self) -> bool {
        matches!(self.pixels, Pixels::U8(_) | Pixels::U16(_))
    }
}

impl Image {
    /// Decode an image file into its mip chain (level 0 first; one level unless
    /// the file stores mip maps). `srgb` requests sRGB→linear decoding of color
    /// channels and is ignored for floating-point images (always linear).
    pub fn load_levels(path: &Path, srgb: bool) -> Result<Vec<Image>, String> {
        if is_exr(path) {
            return load_exr(path);
        }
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
        let srgb = srgb && matches!(pixels, Pixels::U8(_) | Pixels::U16(_));
        Ok(vec![Image { width, height, channels, pixels, srgb }])
    }

    pub fn bytes(&self) -> usize {
        match &self.pixels {
            Pixels::U8(d) => d.len(),
            Pixels::U16(d) => d.len() * 2,
            Pixels::F16(d) => d.len() * 2,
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
            Pixels::F16(d) => d[idx].to_f32(),
            Pixels::F32(d) => d[idx],
        }
    }

    /// Linear RGBA of one texel.
    #[inline]
    pub fn texel(&self, x: usize, y: usize) -> [f32; 4] {
        let i = (y * self.width + x) * self.channels;
        let nc = self.channels;
        // One match on the pixel format per texel (not per channel), and the sRGB
        // table fetched once: this runs for every texture lookup
        let mut c = [0.0f32, 0.0, 0.0, 1.0];
        match &self.pixels {
            Pixels::U8(d) => {
                let px = &d[i..i + nc];
                if self.srgb {
                    let lut = srgb_lut();
                    for k in 0..nc.min(3) {
                        c[k] = if nc == 2 && k == 1 { px[k] as f32 / 255.0 } else { lut[px[k] as usize] };
                    }
                    if nc >= 4 {
                        c[3] = px[3] as f32 / 255.0;
                    }
                } else {
                    for k in 0..nc.min(4) {
                        c[k] = px[k] as f32 / 255.0;
                    }
                }
            }
            Pixels::F16(d) => {
                for k in 0..nc.min(4) {
                    c[k] = d[i + k].to_f32();
                }
            }
            Pixels::F32(d) => {
                c[..nc.min(4)].copy_from_slice(&d[i..i + nc.min(4)]);
            }
            Pixels::U16(_) => {
                for k in 0..nc.min(4) {
                    let color = !(nc == 2 && k == 1 || k == 3);
                    c[k] = self.value(i + k, color);
                }
            }
        }
        match nc {
            1 => [c[0], c[0], c[0], 1.0],
            2 => [c[0], c[0], c[0], c[1]],
            3 => [c[0], c[1], c[2], 1.0],
            _ => c,
        }
    }
}

/// Size of mip level `lvl`, checked against the sample count (handles both
/// round-down and round-up level rounding modes).
fn level_size(w: usize, h: usize, lvl: usize, len: usize) -> Option<(usize, usize)> {
    let down = ((w >> lvl).max(1), (h >> lvl).max(1));
    if down.0 * down.1 == len {
        return Some(down);
    }
    let up = (w.div_ceil(1 << lvl).max(1), h.div_ceil(1 << lvl).max(1));
    (up.0 * up.1 == len).then_some(up)
}

/// OpenEXR → mip chain, keeping half floats as half and only R/G/B/A (or Y/first channel).
fn load_exr(path: &Path) -> Result<Vec<Image>, String> {
    use exr::image::{FlatSamples, Levels};
    use exr::prelude::*;

    let image = read()
        .no_deep_data()
        .all_resolution_levels()
        .all_channels()
        .all_layers()
        .all_attributes()
        .from_file(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;

    // Prefer a layer that has color channels
    let has = |layer: &Layer<AnyChannels<Levels<FlatSamples>>>, name: &str| {
        layer.channel_data.list.iter().any(|c| {
            let n = c.name.to_string();
            n.rsplit('.').next().unwrap_or(&n).eq_ignore_ascii_case(name)
        })
    };
    let layer = image
        .layer_data
        .iter()
        .find(|l| has(l, "R") && has(l, "G") && has(l, "B"))
        .or_else(|| image.layer_data.first())
        .ok_or_else(|| format!("{}: no layers", path.display()))?;
    let (w, h) = (layer.size.width(), layer.size.height());
    let chans = &layer.channel_data.list;
    let find = |name: &str| {
        chans.iter().position(|c| {
            let n = c.name.to_string();
            n.rsplit('.').next().unwrap_or(&n).eq_ignore_ascii_case(name)
        })
    };
    let (r, g, b, a) = (find("R"), find("G"), find("B"), find("A"));
    let picked: Vec<usize> = match (r, g, b) {
        (Some(r), Some(g), Some(b)) => [Some(r), Some(g), Some(b), a].into_iter().flatten().collect(),
        _ => [Some(find("Y").or(r).unwrap_or(0)), a].into_iter().flatten().collect(),
    };
    if chans.is_empty() {
        return Err(format!("{}: no channels", path.display()));
    }

    let levels_of = |c: usize| -> Vec<&FlatSamples> {
        match &chans[c].sample_data {
            Levels::Singular(s) => vec![s],
            Levels::Mip { level_data, .. } => level_data.iter().collect(),
            // Rip maps: only the full-resolution level is used
            Levels::Rip { level_data, .. } => level_data.map_data.first().into_iter().collect(),
        }
    };
    let per_channel: Vec<Vec<&FlatSamples>> = picked.iter().map(|&c| levels_of(c)).collect();
    let n_levels = per_channel.iter().map(|l| l.len()).min().unwrap_or(0);
    let all_half = per_channel.iter().all(|l| l.iter().all(|s| matches!(s, FlatSamples::F16(_))));
    let nc = picked.len();

    let mut out = Vec::with_capacity(n_levels);
    for lvl in 0..n_levels {
        let len = per_channel[0][lvl].len();
        let Some((lw, lh)) = level_size(w, h, lvl, len) else { break };
        if per_channel.iter().any(|c| c[lvl].len() != len) {
            break;
        }
        let pixels = if all_half {
            let mut v = Vec::with_capacity(len * nc);
            for i in 0..len {
                for ch in &per_channel {
                    if let FlatSamples::F16(d) = ch[lvl] {
                        v.push(d[i]);
                    }
                }
            }
            Pixels::F16(v)
        } else {
            let mut v = Vec::with_capacity(len * nc);
            for i in 0..len {
                for ch in &per_channel {
                    v.push(match ch[lvl] {
                        FlatSamples::F16(d) => d[i].to_f32(),
                        FlatSamples::F32(d) => d[i],
                        FlatSamples::U32(d) => d[i] as f32,
                    });
                }
            }
            Pixels::F32(v)
        };
        // `self::` because exr's prelude (imported in this fn) also has an `Image`
        out.push(self::Image { width: lw, height: lh, channels: nc, pixels, srgb: false });
    }
    if out.is_empty() {
        return Err(format!("{}: unreadable pixel data", path.display()));
    }
    Ok(out)
}
