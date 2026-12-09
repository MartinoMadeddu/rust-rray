//! UsdLux lights and the DomeLight, built from the scene layer (`rray-scene`):
//! radiance (intensity · 2^exposure · color, color temperature), area normalization,
//! world-space shapes, spot shaping, and the dome's orientation and pole axis.
//! (Mirrors of the former stage readers, verified bit-identical before those were
//! removed in phase 2c.)

use crate::*;
use rray_scene as rs;

impl<'s> Ctx<'s> {
    /// `light_radiance`: intensity · 2^exposure · color (· color temperature), and the scalar part.
    /// Its radiance in the working space and its scale (intensity, exposure).
    /// The colour is authored in the working space, as every constant colour
    /// is; the colour temperature's colour, worked out in linear Rec.709, is
    /// converted with `to_working`.
    fn light_radiance_scene(l: &rs::Light, t: f64, to_working: &[[f32; 3]; 3]) -> (V3, f32) {
        let intensity = l.intensity.at(t).unwrap_or(1.0) as f64;
        let exposure = l.exposure.at(t).unwrap_or(0.0) as f64;
        let color = l.color.at(t).unwrap_or([1.0; 3]);
        let scale = (intensity * 2f64.powf(exposure)) as f32;
        let mut c = V3::new(color[0], color[1], color[2]);
        if l.enable_color_temperature {
            let k = lights::color_temperature(l.color_temperature);
            let m = to_working;
            let k = V3::new(
                m[0][0] * k.x + m[0][1] * k.y + m[0][2] * k.z,
                m[1][0] * k.x + m[1][1] * k.y + m[1][2] * k.z,
                m[2][0] * k.x + m[2][1] * k.y + m[2][2] * k.z,
            );
            c = c.component_mul(&k);
        }
        (c * scale, scale)
    }

    /// `light`, from a scene-layer light.
    pub(crate) fn light_scene(&mut self, name: &str, l: &rs::Light, world: &M4, t: f64) {
        if let Some(d) = Self::light_desc(name, l, world, t, &self.to_working, &mut self.warnings) {
            self.lights.push(d);
            self.light_links.push((l.light_link.clone(), l.shadow_link.clone()));
        }
    }

    /// A scene-layer light as the renderer's (None for a dome), its link bits
    /// left at 0. Also used by live edits (`crate::live`).
    pub(crate) fn light_desc(name: &str, l: &rs::Light, world: &M4, t: f64, to_working: &[[f32; 3]; 3], warnings: &mut Vec<String>) -> Option<LightDesc> {
        // In the working space already (see `light_radiance_scene`)
        let (mut radiance, _) = Self::light_radiance_scene(l, t, to_working);
        let normalize = l.normalize;
        let m3: Matrix3<f64> = world.fixed_view::<3, 3>(0, 0).into_owned();
        let vec = |x: f64, y: f64, z: f64| {
            let v = m3 * Vector3::new(x, y, z);
            V3::new(v.x as f32, v.y as f32, v.z as f32)
        };
        let center = xf_point(world, [0.0, 0.0, 0.0]);
        let axis = vec(0.0, 0.0, -1.0).normalize();
        let unit_scale = m3.determinant().abs().cbrt() as f32;
        let cone_deg = l.cone_angle.unwrap_or(90.0);
        let softness = l.cone_softness.unwrap_or(0.0);
        let focus = l.focus.unwrap_or(0.0);
        let shaping = (cone_deg < 89.9 || focus > 0.0).then(|| {
            let outer = cone_deg.clamp(0.0, 180.0).to_radians();
            let inner = outer * (1.0 - softness.clamp(0.0, 1.0));
            Shaping { cos_outer: if cone_deg < 89.9 { outer.cos() } else { -1.0 }, cos_inner: inner.cos(), focus }
        });
        let kind = match &l.kind {
            rs::LightKind::Distant { angle } => LightKind::Distant { dir: -axis, angle: angle.to_radians() },
            rs::LightKind::Sphere { radius, treat_as_point } => {
                let r = *radius * unit_scale;
                if *treat_as_point || r <= 0.0 {
                    radiance = if r <= 0.0 {
                        radiance
                    } else if normalize {
                        radiance / 4.0
                    } else {
                        radiance * (std::f32::consts::PI * r * r)
                    };
                    LightKind::Local(Shape::Point { pos: center })
                } else {
                    if normalize {
                        radiance /= 4.0 * std::f32::consts::PI * r * r;
                    }
                    LightKind::Local(Shape::Sphere { center, radius: r })
                }
            }
            rs::LightKind::Rect { width, height, texture } => {
                let (ex, ey) = (vec(*width as f64, 0.0, 0.0), vec(0.0, *height as f64, 0.0));
                let area = ex.cross(&ey).norm();
                if normalize && area > 0.0 {
                    radiance /= area;
                }
                if texture.is_some() {
                    warnings.push(format!("{name}: RectLight textures aren't supported yet (constant color used)"));
                }
                let n = -(ex.cross(&ey)).normalize();
                LightKind::Local(Shape::Rect { s: center - ex * 0.5 - ey * 0.5, ex, ey, n, area })
            }
            rs::LightKind::Disk { radius } => {
                let r = *radius as f64;
                let (ex, ey) = (vec(r, 0.0, 0.0), vec(0.0, r, 0.0));
                let area = std::f32::consts::PI * ex.cross(&ey).norm();
                if normalize && area > 0.0 {
                    radiance /= area;
                }
                let n = -(ex.cross(&ey)).normalize();
                LightKind::Local(Shape::Disk { center, ex, ey, n, area })
            }
            rs::LightKind::Cylinder { radius, length, .. } => {
                let (r, len) = (*radius as f64, *length as f64);
                let (axis_v, ry, rz) = (vec(len * 0.5, 0.0, 0.0), vec(0.0, r, 0.0), vec(0.0, 0.0, r));
                let area = 2.0 * std::f32::consts::PI * 0.5 * (ry.norm() + rz.norm()) * 2.0 * axis_v.norm();
                if normalize && area > 0.0 {
                    radiance /= area;
                }
                LightKind::Local(Shape::Cylinder { center, axis: axis_v, ry, rz, area })
            }
            rs::LightKind::Dome { .. } => return None,
        };
        Some(LightDesc {
            name: name.to_string(),
            kind,
            radiance,
            axis,
            shaping,
            camera_visible: l.camera_visible,
            light_link: 0,
            shadow_link: 0,
            group: group_of(l, name),
        })
    }

    /// `dome`, from a scene-layer dome light (`type_name`: `DomeLight` or `DomeLight_1`).
    pub(crate) fn dome_scene(&mut self, path: &str, type_name: &str, l: &rs::Light, world: &M4, t: f64) {
        let rs::LightKind::Dome { texture: authored, pole_axis, texture_colour, .. } = &l.kind else { return };
        let (_, scale) = Self::light_radiance_scene(l, t, &self.to_working);
        // The dome's colour is authored in the working space (its texture is
        // converted when loaded)
        let color = l.color.at(t).unwrap_or([1.0; 3]);
        let authored = authored.clone().filter(|a| !a.is_empty());
        let texture = authored.as_ref().and_then(|a| {
            let p = PathBuf::from(a);
            let p = if p.is_absolute() { p } else { self.base_dir.join(p) };
            p.exists().then_some(p)
        });
        if authored.is_some() && texture.is_none() {
            self.warnings.push(format!(
                "DomeLight texture {:?} couldn't be found on disk (textures packed inside .usdz aren't extracted)",
                authored.as_deref().unwrap_or("")
            ));
        }
        let m3: Matrix3<f64> = world.fixed_view::<3, 3>(0, 0).into_owned();
        let x = m3.column(0).normalize();
        let y = (m3.column(1) - x * x.dot(&m3.column(1))).normalize();
        let z = x.cross(&y);
        let mut rot = Matrix3::from_columns(&[x, y, z]);
        let z_pole = match self.dome_pole {
            DomePole::Y => false,
            DomePole::Z => true,
            DomePole::Auto => {
                type_name == "DomeLight_1" && {
                    let pole = pole_axis.clone().unwrap_or_else(|| "scene".into());
                    let z_up = self.root != M4::identity();
                    pole == "Z" || (pole == "scene" && z_up)
                }
            }
        };
        if z_pole {
            rot *= Matrix3::new(1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0);
        }
        let orientation: [f32; 9] = std::array::from_fn(|i| rot[(i / 3, i % 3)] as f32);
        self.dome_links = (l.light_link.clone(), l.shadow_link.clone());
        self.dome_group = group_of(l, path);
        self.dome = Some(DomeInfo { texture, texture_authored: authored, texture_colour: texture_colour.clone(), color, intensity: scale, orientation });
    }
}

/// A light's group: its Light Group, else its own name (the last part of its
/// path).
fn group_of(l: &rs::Light, path: &str) -> String {
    if l.group.is_empty() {
        path.rsplit('/').next().unwrap_or(path).to_string()
    } else {
        l.group.clone()
    }
}
