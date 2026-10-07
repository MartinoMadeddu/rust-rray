//! Cameras and RenderSettings, and USD camera → renderer view.

use crate::*;

use rray_render::camera::View;

/// USD camera: full transform basis, apertures and offsets. When the image
/// aspect differs from the film back, the aperture is expanded to fit
/// (USD's default `expandAperture` conform policy).
pub fn view_from_usd(cam: &UsdCamera, width: usize, height: usize) -> View {
    let f = cam.focal_length.max(1e-6);
    let mut tan_x = cam.h_aperture / (2.0 * f);
    let mut tan_y = cam.v_aperture / (2.0 * f);
    let image_aspect = width as f32 / height.max(1) as f32;
    if tan_x / tan_y < image_aspect {
        tan_x = tan_y * image_aspect;
    } else {
        tan_y = tan_x / image_aspect;
    }
    View {
        eye: cam.eye,
        fwd: cam.forward,
        right: cam.right,
        up: cam.up,
        tan_x,
        tan_y,
        offset: [cam.h_offset / f, cam.v_offset / f],
    }
}
