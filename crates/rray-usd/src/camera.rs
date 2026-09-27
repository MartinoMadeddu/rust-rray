//! Cameras and RenderSettings, and USD camera → renderer view.

use crate::*;

use rray_render::camera::View;

impl<'s> Ctx<'s> {
    pub(crate) fn camera(&mut self, prim: &Prim, world: &M4) {
        let focal = self.attr_f(prim, &["focalLength"], 50.0);
        let hap = self.attr_f(prim, &["horizontalAperture"], 20.955);
        let vap = self.attr_f(prim, &["verticalAperture"], 15.2908);
        let hoff = self.attr_f(prim, &["horizontalApertureOffset"], 0.0);
        let voff = self.attr_f(prim, &["verticalApertureOffset"], 0.0);
        let clip = self.attr(prim, "clippingRange").and_then(to_nv).map_or([1.0, 1_000_000.0], |v| [v[0], v[1]]);
        let vfov = (2.0 * (vap / (2.0 * focal.max(1e-6))).atan()).to_degrees() as f32;
        let eye = xf_point(world, [0.0, 0.0, 0.0]);
        let m3 = world.fixed_view::<3, 3>(0, 0).into_owned();
        let axis = |x: f64, y: f64, z: f64| {
            let v = m3 * Vector3::new(x, y, z);
            V3::new(v.x as f32, v.y as f32, v.z as f32).normalize()
        };
        let focus = self.attr_f(prim, &["focusDistance"], 0.0) as f32;
        self.cameras.push(UsdCamera {
            name: prim.path().to_string(),
            eye,
            forward: axis(0.0, 0.0, -1.0),
            right: axis(1.0, 0.0, 0.0),
            up: axis(0.0, 1.0, 0.0),
            vfov_deg: vfov,
            focus_distance: (focus > 0.0).then_some(focus),
            focal_length: focal as f32,
            h_aperture: hap as f32,
            v_aperture: vap as f32,
            h_offset: hoff as f32,
            v_offset: voff as f32,
            clipping: clip,
        });
    }

    pub(crate) fn render_settings(&mut self, prim: &Prim) {
        let path = prim.path().to_string();
        // Prefer the prim named by the stage's renderSettingsPrimPath metadata
        let preferred = self.render_settings_path.as_deref() == Some(path.as_str());
        if self.render_settings.is_some() && !preferred {
            return;
        }
        let resolution = self.attr(prim, "resolution").and_then(|v| match v {
            Value::Vec2f(p) => Some([p.x as u32, p.y as u32]),
            other => match other.coerce_to_kind(ValueKind::Vec2f) {
                Ok(Value::Vec2f(p)) => Some([p.x as u32, p.y as u32]),
                _ => None,
            },
        });
        let camera = prim.relationship("camera").targets().ok().and_then(|t| t.first().map(|p| p.to_string()));
        self.render_settings = Some(UsdRenderSettings { path, resolution: resolution.filter(|r| r[0] > 0 && r[1] > 0), camera });
    }
}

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
