//! Cameras and RenderSettings from the scene layer, and USD camera → renderer view.

use crate::*;
use rray_scene as rs;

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
        lens_radius: cam.lens_radius,
        focus: cam.focus_world,
        near: cam.near_world,
    }
}

/// The aperture's radius in scene units: a `focal` mm lens at `f_stop`, on a
/// stage of `meters_per_unit` (centimetres when unset); 0 without depth of
/// field (f-stop or focus distance 0).
pub(crate) fn lens_radius(focal: f64, f_stop: f32, focus: f32, meters_per_unit: Option<f64>) -> f32 {
    if f_stop <= 0.0 || focus <= 0.0 {
        return 0.0;
    }
    let mpu = meters_per_unit.filter(|m| *m > 0.0).unwrap_or(0.01);
    let focal_units = focal * 0.001 / mpu;
    (focal_units / f_stop as f64 * 0.5) as f32
}

impl<'s> Ctx<'s> {
    /// `camera`, from a scene-layer camera. With `close` (its world transform and time
    /// at shutter close), the camera moves during the shutter: `world` / `t` are then
    /// at shutter open, and the close pose is attached for motion blur.
    pub(crate) fn camera_scene(&mut self, name: &str, c: &rs::Camera, world: &M4, t: f64, close: Option<(&M4, f64)>) {
        let mpu = self.scene.and_then(|s| s.info.meters_per_unit);
        let mut cam = Self::camera_at(name, c, world, t, mpu);
        cam.at_close = close.map(|(w, tc)| Box::new(Self::camera_at(name, c, w, tc, mpu)));
        self.cameras.push(cam);
    }

    /// A camera's pose and lens at time `t` with world transform `world`, on a
    /// stage of `meters_per_unit` (USD's default, centimetres, when unset).
    pub(crate) fn camera_at(name: &str, c: &rs::Camera, world: &M4, t: f64, meters_per_unit: Option<f64>) -> UsdCamera {
        let focal = c.focal_length.at(t).unwrap_or(50.0) as f64;
        let (hap, vap) = (c.horizontal_aperture, c.vertical_aperture);
        let (hoff, voff) = (c.horizontal_aperture_offset, c.vertical_aperture_offset);
        let vfov = (2.0 * (vap / (2.0 * focal.max(1e-6))).atan()).to_degrees() as f32;
        let eye = xf_point(world, [0.0, 0.0, 0.0]);
        let m3 = world.fixed_view::<3, 3>(0, 0).into_owned();
        let axis = |x: f64, y: f64, z: f64| {
            let v = m3 * Vector3::new(x, y, z);
            V3::new(v.x as f32, v.y as f32, v.z as f32).normalize()
        };
        let focus = c.focus_distance.at(t).unwrap_or(0.0);
        // World units per camera unit (a scaled camera, a stage in other units)
        let unit = (m3.determinant().abs().cbrt() as f32).max(1e-12);
        // The lens in millimetres, whatever the stage's units (as DCCs and
        // cameras have it); f-stop 0 = no depth of field
        let f_stop = c.f_stop.at(t).unwrap_or(0.0);
        let lens_radius = lens_radius(focal, f_stop, focus, meters_per_unit) * unit;
        UsdCamera {
            name: name.to_string(),
            at_close: None,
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
            clipping: c.clipping_range,
            lens_radius,
            focus_world: focus * unit,
            near_world: c.clipping_range[0].max(0.0) * unit,
        }
    }

    /// `render_settings`, from a scene-layer RenderSettings prim.
    pub(crate) fn render_settings_scene(&mut self, path: &str, r: &rs::RenderSettings) {
        let preferred = self.render_settings_path.as_deref() == Some(path);
        if self.render_settings.is_some() && !preferred {
            return;
        }
        self.render_settings = Some(UsdRenderSettings {
            path: path.to_string(),
            resolution: r.resolution.filter(|r| r[0] > 0 && r[1] > 0),
            camera: r.camera.as_ref().map(|p| p.as_str().to_string()),
            rray: r.attributes.iter().filter(|(n, _)| n.starts_with("rray:")).cloned().collect(),
            aovs: r.aovs.clone(),
            lpes: r.lpes.clone(),
        });
    }
}

/// rray settings a RenderSettings prim can carry: (attribute, matching `rray` flag).
/// The export writes them; [`apply_render_settings`] reads them back.
pub const RRAY_SETTINGS: &[(&str, &str)] = &[
    ("rray:samplesPerPixel", "-spp"),
    ("rray:maxBounces", "-max-depth"),
    ("rray:pathRegularization", "-path-regularisation"),
    ("rray:transmissiveShadows", "-transmit-shadow"),
    ("rray:indirectClamp", "-clamp"),
    ("rray:sampler", "-sampler"),
    ("rray:pixelFilter", "-filter"),
    ("rray:filterWidth", "-filter-width"),
    ("rray:lightSamples", "-light-samples"),
    ("rray:envLightSamples", "-env-samples"),
    ("rray:defaultLight", "-default-light"),
    ("rray:motionBlur", "-motion-blur"),
    ("rray:depthOfField", "-dof"),
    ("rray:subsurfaceWalk", "-sss-walk"),
    ("rray:subsurfaceGuiding", "-sss-guiding"),
    ("rray:progressive", "-progressive"),
    ("rray:textureFootprint", "-texture-footprint"),
    ("rray:textureCache", "-texture-cache"),
    ("rray:bucketSize", "-bucket"),
    ("rray:threads", "-threads"),
    ("rray:subdivMax", "-subd-max"),
    ("rray:curves", "-no-curves"),
];

/// Sampler token as written in RenderSettings.
pub fn sampler_token(s: rray_render::sampling::SamplerKind) -> &'static str {
    use rray_render::sampling::SamplerKind as K;
    match s {
        K::Random => "random",
        K::ZSobol => "zsobol",
        K::ZSobol4D => "zsobol4d",
    }
}

/// Pixel filter token as written in RenderSettings.
pub fn filter_token(f: rray_render::film::PixelFilter) -> &'static str {
    match f {
        rray_render::film::PixelFilter::Box => "box",
        rray_render::film::PixelFilter::Mitchell => "mitchell",
    }
}

/// Apply a stage's RenderSettings (`rray:*` attributes) to render settings. `keep(attr)`
/// returning true leaves that setting alone (e.g. `rray` flags given explicitly win).
/// Resolution and camera are separate (`UsdRenderSettings::resolution` / `camera`).
/// Returns the attributes applied.
pub fn apply_render_settings(rs: &UsdRenderSettings, s: &mut rray_render::render::RenderSettings, keep: &dyn Fn(&str) -> bool) -> Vec<String> {
    use rray_scene::ShaderValue as V;
    let num = |v: &V| match v {
        V::Float(f) => Some(*f as f64),
        V::Int(i) => Some(*i as f64),
        V::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    };
    let text = |v: &V| match v {
        V::String(t) => Some(t.to_ascii_lowercase()),
        _ => None,
    };
    let mut applied = Vec::new();
    for (name, v) in &rs.rray {
        if keep(name) {
            continue;
        }
        let ok = match name.as_str() {
            "rray:samplesPerPixel" => num(v).map(|x| s.spp = (x as u32).max(1)).is_some(),
            "rray:maxBounces" => num(v).map(|x| s.max_bounces = x.max(0.0) as u32).is_some(),
            "rray:hairBounces" => num(v).map(|x| s.hair_bounces = x.max(0.0) as u32).is_some(),
            "rray:volumeDepth" => num(v).map(|x| s.volume_depth = x.max(0.0) as u32).is_some(),
            "rray:softHair" => num(v).map(|x| s.soft_hair = x != 0.0).is_some(),
            "rray:farHair" => num(v).map(|x| s.far_hair = x != 0.0).is_some(),
            "rray:adaptive" => num(v).map(|x| s.adaptive = x != 0.0).is_some(),
            "rray:adaptiveThreshold" => num(v).map(|x| s.adaptive_threshold = x.max(0.0) as f32).is_some(),
            "rray:adaptiveMinSamples" => num(v).map(|x| s.adaptive_min = x.max(1.0) as u32).is_some(),
            "rray:pathRegularization" => num(v).map(|x| s.regularize = x != 0.0).is_some(),
            "rray:transmissiveShadows" => num(v).map(|x| s.transmissive_shadows = x != 0.0).is_some(),
            "rray:indirectClamp" => num(v).map(|x| s.clamp = x.max(0.0) as f32).is_some(),
            "rray:filterWidth" => num(v).map(|x| s.filter_width = x.max(0.0) as f32).is_some(),
            "rray:textureFootprint" => num(v).map(|x| s.texture_footprint = (x as f32).max(0.01)).is_some(),
            "rray:textureCache" => num(v).map(|x| s.texture_cache_mb = x.max(16.0) as usize).is_some(),
            "rray:bucketSize" => num(v).map(|x| s.bucket_size = (x as u32).clamp(4, 512)).is_some(),
            "rray:threads" => num(v).map(|x| s.threads = x as i32).is_some(),
            // Read at load (`stage::load`): known, nothing to set here
            "rray:subdivMax" | "rray:curves" | "rray:curvePrimvars" => true,
            "rray:lightSamples" => num(v).map(|x| s.light_samples = (x as u32).max(1)).is_some(),
            "rray:envLightSamples" => num(v).map(|x| s.ibl_samples = (x as u32).max(1)).is_some(),
            "rray:defaultLight" => num(v).map(|x| s.default_light = x != 0.0).is_some(),
            "rray:motionBlur" => num(v).map(|x| s.allow_motion_blur = x != 0.0).is_some(),
            "rray:depthOfField" => num(v).map(|x| s.depth_of_field = x != 0.0).is_some(),
            "rray:subsurfaceWalk" => num(v).map(|x| s.subsurface_walk = x != 0.0).is_some(),
            "rray:subsurfaceGuiding" => num(v).map(|x| s.subsurface_guiding = x != 0.0).is_some(),
            "rray:progressive" => num(v).map(|x| s.progressive = x != 0.0).is_some(),
            "rray:bucketOrder" => match text(v).as_deref() {
                Some("spiral") => (s.bucket_order = rray_render::render::BucketOrder::Spiral, true).1,
                Some("random") => (s.bucket_order = rray_render::render::BucketOrder::Random, true).1,
                _ => false,
            },
            "rray:sampler" => match text(v).as_deref() {
                Some("random") => (s.sampler = rray_render::sampling::SamplerKind::Random, true).1,
                Some("zsobol") => (s.sampler = rray_render::sampling::SamplerKind::ZSobol, true).1,
                Some("zsobol4d") => (s.sampler = rray_render::sampling::SamplerKind::ZSobol4D, true).1,
                _ => false,
            },
            "rray:pixelFilter" => match text(v).as_deref() {
                Some("box") => (s.filter = rray_render::film::PixelFilter::Box, true).1,
                Some("mitchell") => (s.filter = rray_render::film::PixelFilter::Mitchell, true).1,
                _ => false,
            },
            _ => false,
        };
        if ok {
            applied.push(name.clone());
        }
    }
    // The RenderVars: the AOVs rray knows (the beauty, `RGBA` or `color`,
    // is always there); `keep("aovs")` keeps the caller's
    if !keep("aovs") {
        let (aovs, _) = rray_render::film::aov::parse(&rs.aovs.join(","));
        if !aovs.is_empty() {
            applied.push(format!("AOVs {}", aovs.iter().map(|a| a.name()).collect::<Vec<_>>().join(" ")));
        }
        s.aovs = aovs;
    }
    // Light path expressions: those read, the others said; `keep("lpes")`
    // keeps the caller's
    if !keep("lpes") {
        s.lpes.clear();
        for (name, expr) in &rs.lpes {
            match rray_render::film::lpe::check(expr) {
                Ok(()) if s.lpes.len() < rray_render::film::lpe::MAX => {
                    applied.push(format!("LPE {name} = {expr}"));
                    s.lpes.push((name.clone(), expr.clone()));
                }
                Ok(()) => applied.push(format!("LPE {name} left out: {} at most", rray_render::film::lpe::MAX)),
                Err(e) => applied.push(format!("LPE {name} left out: {expr}: {e}")),
            }
        }
    }
    applied
}


#[cfg(test)]
mod lens_tests {
    /// A 50 mm lens at f/8 opens 6.25 mm: radius 3.125 mm, in metres on a
    /// metre stage, in centimetres on a centimetre one (and when unset).
    #[test]
    fn the_lens_is_in_millimetres() {
        let r = super::lens_radius(50.0, 8.0, 2.0, Some(1.0));
        assert!((r - 0.003125).abs() < 1e-7, "{r}");
        let r = super::lens_radius(50.0, 8.0, 2.0, Some(0.01));
        assert!((r - 0.3125).abs() < 1e-6, "{r}");
        assert_eq!(super::lens_radius(50.0, 8.0, 2.0, None), r);
        assert_eq!(super::lens_radius(50.0, 0.0, 2.0, Some(1.0)), 0.0);
    }
}
