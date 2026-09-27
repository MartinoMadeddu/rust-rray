//! Writing rendered images to disk.
//!
//! * `.exr`: linear, scene-referred RGBA, half float (what a production pipeline wants)
//! * `.png` / `.tif`: display-transformed 8-bit RGBA
//! * `.jpg`: display-transformed 8-bit RGB

use std::path::Path;

use exr::prelude::f16;

/// Write an image, choosing the format from the extension.
/// `linear` is RGBA f32 (scene-referred), `display` is RGBA8 (display-transformed).
pub fn write_image(path: &Path, width: usize, height: usize, linear: &[f32], display: &[u8]) -> Result<(), String> {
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
