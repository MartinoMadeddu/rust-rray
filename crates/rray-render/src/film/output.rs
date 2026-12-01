//! Writing rendered images to disk.
//!
//! * `.exr`: linear, scene-referred RGBA, half float (what a production pipeline wants);
//!   with AOVs, in the same file as channels `diffuse.R`, …, `Z` (one part, as
//!   Arnold and Nuke name them)
//! * `.png` / `.tif`: display-transformed 8-bit RGBA
//! * `.jpg`: display-transformed 8-bit RGB

use std::path::Path;

use exr::prelude::f16;

/// Write an image, choosing the format from the extension.
/// `linear` is RGBA f32 (scene-referred), `display` is RGBA8 (display-transformed).
pub fn write_image(path: &Path, width: usize, height: usize, linear: &[f32], display: &[u8]) -> Result<(), String> {
    write_image_in(path, width, height, linear, display, rray_color::ColorSpace::LinRec709)
}

/// [`write_image`] for a render in `space`: EXRs in a space other than linear Rec.709
/// are tagged with its chromaticities (the standard `chromaticities` attribute).
pub fn write_image_in(path: &Path, width: usize, height: usize, linear: &[f32], display: &[u8], space: rray_color::ColorSpace) -> Result<(), String> {
    let is_exr = path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("exr"));
    if is_exr && space != rray_color::ColorSpace::LinRec709 {
        if linear.len() != width * height * 4 {
            return Err("no linear image data to write".into());
        }
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(|e| format!("Can't create {}: {e}", dir.display()))?;
        }
        use exr::prelude::*;
        let channels = SpecificChannels::rgba(|Vec2(x, y): Vec2<usize>| {
            let i = (y * width + x) * 4;
            (f16::from_f32(linear[i]), f16::from_f32(linear[i + 1]), f16::from_f32(linear[i + 2]), f16::from_f32(linear[i + 3]))
        });
        let layer = Layer::new((width, height), LayerAttributes::default(), Encoding::FAST_LOSSLESS, channels);
        let mut image = Image::from_layer(layer);
        let (p, w) = space.chromaticities();
        let v = |c: [f64; 2]| Vec2(c[0] as f32, c[1] as f32);
        image.attributes.chromaticities = Some(exr::meta::attribute::Chromaticities { red: v(p[0]), green: v(p[1]), blue: v(p[2]), white: v(w) });
        return image.write().to_file(path).map_err(|e| format!("{}: {e}", path.display()));
    }
    write_untagged(path, width, height, linear, display)
}

/// [`write_image_in`] with AOVs: an EXR holds them beside the beauty, in one
/// part: `R G B A`, then `<aov>.R/G/B`, and `Z`. Light AOVs in half float,
/// positions, normals and depth in full float. Other formats: the beauty alone.
pub fn write_image_aovs(
    path: &Path,
    width: usize,
    height: usize,
    linear: &[f32],
    display: &[u8],
    space: rray_color::ColorSpace,
    aovs: &[crate::film::AovImage],
) -> Result<(), String> {
    let is_exr = path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("exr"));
    if !is_exr || aovs.is_empty() {
        return write_image_in(path, width, height, linear, display, space);
    }
    let n = width * height;
    if linear.len() != n * 4 || aovs.iter().any(|a| a.data.len() != n * a.channels) {
        return Err("no linear image data to write".into());
    }
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("Can't create {}: {e}", dir.display()))?;
    }
    use exr::prelude::*;
    let half = |name: String, f: &dyn Fn(usize) -> f32| AnyChannel::new(name.as_str(), FlatSamples::F16((0..n).map(|i| f16::from_f32(f(i))).collect()));
    let full = |name: String, f: &dyn Fn(usize) -> f32| AnyChannel::new(name.as_str(), FlatSamples::F32((0..n).map(f).collect()));
    let mut channels = vec![];
    for (k, c) in ["R", "G", "B", "A"].iter().enumerate() {
        channels.push(half(c.to_string(), &|i| linear[i * 4 + k]));
    }
    for a in aovs {
        if a.channels == 1 {
            channels.push(full(a.aov.name().to_string(), &|i| a.data[i]));
            continue;
        }
        for (k, c) in ["R", "G", "B"].iter().enumerate() {
            let name = format!("{}.{c}", a.aov.name());
            let f = |i: usize| a.data[i * 3 + k];
            channels.push(if a.aov.is_light() || a.aov == crate::film::Aov::DiffuseAlbedo { half(name, &f) } else { full(name, &f) });
        }
    }
    let layer = Layer::new((width, height), LayerAttributes::default(), Encoding::FAST_LOSSLESS, AnyChannels::sort(channels.into()));
    let mut image = Image::from_layer(layer);
    if space != rray_color::ColorSpace::LinRec709 {
        let (p, w) = space.chromaticities();
        let v = |c: [f64; 2]| Vec2(c[0] as f32, c[1] as f32);
        image.attributes.chromaticities = Some(exr::meta::attribute::Chromaticities { red: v(p[0]), green: v(p[1]), blue: v(p[2]), white: v(w) });
    }
    image.write().to_file(path).map_err(|e| format!("{}: {e}", path.display()))
}

fn write_untagged(path: &Path, width: usize, height: usize, linear: &[f32], display: &[u8]) -> Result<(), String> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("Can't create {}: {e}", dir.display()))?;
    }
    let ext = path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).unwrap_or_default();
    let (w, h) = (width as u32, height as u32);
    match ext.as_str() {
        "exr" => {
            if linear.len() != width * height * 4 {
                return Err("no linear image data to write".into());
            }
            exr::prelude::write_rgba_file(path, width, height, |x, y| {
                let i = (y * width + x) * 4;
                (
                    f16::from_f32(linear[i]),
                    f16::from_f32(linear[i + 1]),
                    f16::from_f32(linear[i + 2]),
                    f16::from_f32(linear[i + 3]),
                )
            })
            .map_err(|e| format!("{}: {e}", path.display()))
        }
        "png" | "tif" | "tiff" => image::save_buffer(path, display, w, h, image::ExtendedColorType::Rgba8)
            .map_err(|e| format!("{}: {e}", path.display())),
        "jpg" | "jpeg" => {
            let rgb: Vec<u8> = display.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
            image::save_buffer(path, &rgb, w, h, image::ExtendedColorType::Rgb8).map_err(|e| format!("{}: {e}", path.display()))
        }
        other => Err(format!("Unsupported output format `.{other}` (use .exr, .png, .tif or .jpg)")),
    }
}

/// Read an image as linear RGBA f32 (EXR/HDR stay linear; 8-bit formats are
/// returned as stored, so compare EXRs for meaningful numbers).
pub fn read_linear(path: &Path) -> Result<(usize, usize, Vec<f32>), String> {
    let img = image::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (w, h) = (img.width() as usize, img.height() as usize);
    Ok((w, h, img.into_rgba32f().into_raw()))
}

/// An image for comparisons: RGBA values, and whether they're **display-referred**
/// (8/16-bit integer formats such as PNG / JPEG: encoded for the screen, values as
/// stored in 0–1) rather than linear (float formats: EXR, HDR, float TIFF).
/// Write a linear RGBA float buffer (as read by [`read_for_compare`]) to an image
/// file; the format follows the extension (`.exr` keeps full float precision).
pub fn write_rgba_f32(path: &Path, w: usize, h: usize, data: Vec<f32>) -> Result<(), String> {
    image::Rgba32FImage::from_raw(w as u32, h as u32, data)
        .ok_or_else(|| "image buffer size doesn't match its dimensions".to_string())?
        .save(path)
        .map_err(|e| format!("{}: {e}", path.display()))
}

pub fn read_for_compare(path: &Path) -> Result<(usize, usize, Vec<f32>, bool), String> {
    let img = image::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (w, h) = (img.width() as usize, img.height() as usize);
    let display = !matches!(img.color(), image::ColorType::Rgb32F | image::ColorType::Rgba32F);
    Ok((w, h, img.into_rgba32f().into_raw(), display))
}

/// Error of a render against a reference (linear RGB, alpha ignored).
#[derive(Clone, Copy, Debug)]
pub struct ImageError {
    /// Root-mean-square error
    pub rmse: f64,
    /// Relative MSE: mean of (a − b)² / (b² + 0.01), robust for HDR values
    pub rel_mse: f64,
    /// Mean of the render and of the reference
    pub mean: f64,
    pub mean_ref: f64,
}

/// Compare two linear RGBA images of the same size.
pub fn compare(img: &[f32], reference: &[f32]) -> Result<ImageError, String> {
    if img.len() != reference.len() || img.is_empty() {
        return Err(format!("image sizes differ ({} vs {} values)", img.len() / 4, reference.len() / 4));
    }
    let (mut se, mut rel, mut sa, mut sb, mut n) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
    for (a, b) in img.chunks_exact(4).zip(reference.chunks_exact(4)) {
        for c in 0..3 {
            let (x, y) = (a[c] as f64, b[c] as f64);
            if !(x.is_finite() && y.is_finite()) {
                continue;
            }
            let d = x - y;
            se += d * d;
            rel += d * d / (y * y + 0.01);
            sa += x;
            sb += y;
            n += 1;
        }
    }
    let n = n.max(1) as f64;
    Ok(ImageError { rmse: (se / n).sqrt(), rel_mse: rel / n, mean: sa / n, mean_ref: sb / n })
}
