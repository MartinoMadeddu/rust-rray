//! UsdLux lights and the DomeLight.

use crate::*;

impl<'s> Ctx<'s> {
    // ----- lights / cameras ------------------------------------------------

    /// UsdLux radiance: intensity · 2^exposure · color (· color temperature). Also returns the scalar part.
    pub(crate) fn light_radiance(&self, prim: &Prim) -> (V3, f32) {
        let intensity = self.attr_f(prim, &["inputs:intensity", "intensity"], 1.0);
        let exposure = self.attr_f(prim, &["inputs:exposure", "exposure"], 0.0);
        let color = ["inputs:color", "color"]
            .iter()
            .find_map(|n| self.attr(prim, n).and_then(vec3))
            .unwrap_or([1.0; 3]);
        let scale = (intensity * 2f64.powf(exposure)) as f32;
        let mut c = V3::new(color[0], color[1], color[2]);
        let use_temp = ["inputs:enableColorTemperature", "enableColorTemperature"]
            .iter()
            .any(|n| matches!(self.attr(prim, n), Some(Value::Bool(true))));
        if use_temp {
            let kelvin = self.attr_f(prim, &["inputs:colorTemperature", "colorTemperature"], 6500.0) as f32;
            c = c.component_mul(&lights::color_temperature(kelvin));
        }
        (c * scale, scale)
    }

    pub(crate) fn light_bool(&self, prim: &Prim, names: &[&str]) -> Option<bool> {
        names.iter().find_map(|n| match self.attr(prim, n) {
            Some(Value::Bool(b)) => Some(b),
            Some(v) => scalar(v).map(|x| x != 0.0),
            None => None,
        })
    }

    pub(crate) fn light(&mut self, prim: &Prim, ty: &str, world: &M4) {
        let (mut radiance, _) = self.light_radiance(prim);
        let normalize = self.light_bool(prim, &["inputs:normalize", "normalize"]).unwrap_or(false);
        let m3: Matrix3<f64> = world.fixed_view::<3, 3>(0, 0).into_owned();
        let vec = |x: f64, y: f64, z: f64| {
            let v = m3 * Vector3::new(x, y, z);
            V3::new(v.x as f32, v.y as f32, v.z as f32)
        };
        let center = xf_point(world, [0.0, 0.0, 0.0]);
        let axis = vec(0.0, 0.0, -1.0).normalize(); // lights emit along local −Z
        let unit_scale = m3.determinant().abs().cbrt() as f32;
        let f = |ctx: &Self, names: &[&str], def: f64| ctx.attr_f(prim, names, def);

        // ShapingAPI
        let cone_deg = f(self, &["inputs:shaping:cone:angle", "shaping:cone:angle"], 90.0) as f32;
        let softness = f(self, &["inputs:shaping:cone:softness", "shaping:cone:softness"], 0.0) as f32;
        let focus = f(self, &["inputs:shaping:focus", "shaping:focus"], 0.0) as f32;
        let shaping = (cone_deg < 89.9 || focus > 0.0).then(|| {
            let outer = cone_deg.clamp(0.0, 180.0).to_radians();
            let inner = outer * (1.0 - softness.clamp(0.0, 1.0));
            Shaping { cos_outer: if cone_deg < 89.9 { outer.cos() } else { -1.0 }, cos_inner: inner.cos(), focus }
        });
        let camera_visible =
            self.light_bool(prim, &["karma:light:renderlightgeo", "inputs:camera:visible", "primvars:visibleInCamera"]).unwrap_or(false);

        let kind = match ty {
            "DistantLight" => {
                let angle = f(self, &["inputs:angle", "angle"], 0.53) as f32;
                // +Z points toward the light. Intensity is treated as irradiance.
                LightKind::Distant { dir: -axis, angle: angle.to_radians() }
            }
            "SphereLight" => {
                let as_point = self.light_bool(prim, &["treatAsPoint", "inputs:treatAsPoint"]).unwrap_or(false);
                let r = f(self, &["inputs:radius", "radius"], 0.5) as f32 * unit_scale;
                if as_point || r <= 0.0 {
                    // Point light: radiant intensity of the equivalent small sphere
                    // (a sphere of radiance L has intensity L·πr²; normalized: L/4πr² · πr²)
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
            "RectLight" => {
                let w = f(self, &["inputs:width", "width"], 1.0);
                let h = f(self, &["inputs:height", "height"], 1.0);
                let (ex, ey) = (vec(w, 0.0, 0.0), vec(0.0, h, 0.0));
                let area = ex.cross(&ey).norm();
                if normalize && area > 0.0 {
                    radiance /= area;
                }
                // Emission normal from the edges, so mirrored transforms stay consistent
                let n = -(ex.cross(&ey)).normalize();
                LightKind::Local(Shape::Rect { s: center - ex * 0.5 - ey * 0.5, ex, ey, n, area })
            }
            "DiskLight" => {
                let r = f(self, &["inputs:radius", "radius"], 0.5);
                let (ex, ey) = (vec(r, 0.0, 0.0), vec(0.0, r, 0.0));
                let area = std::f32::consts::PI * ex.cross(&ey).norm();
                if normalize && area > 0.0 {
                    radiance /= area;
                }
                let n = -(ex.cross(&ey)).normalize();
                LightKind::Local(Shape::Disk { center, ex, ey, n, area })
            }
            "CylinderLight" => {
                let r = f(self, &["inputs:radius", "radius"], 0.5);
                let len = f(self, &["inputs:length", "length"], 1.0);
                // UsdLux cylinders lie along X
                let (axis_v, ry, rz) = (vec(len * 0.5, 0.0, 0.0), vec(0.0, r, 0.0), vec(0.0, 0.0, r));
                let area = 2.0 * std::f32::consts::PI * 0.5 * (ry.norm() + rz.norm()) * 2.0 * axis_v.norm();
                if normalize && area > 0.0 {
                    radiance /= area;
                }
                LightKind::Local(Shape::Cylinder { center, axis: axis_v, ry, rz, area })
            }
            _ => return,
        };
        if matches!(ty, "RectLight") && self.attr(prim, "inputs:texture:file").is_some() {
            self.warnings.push(format!("{}: RectLight textures aren't supported yet (constant color used)", prim.path()));
        }
        self.lights.push(LightDesc { name: prim.path().to_string(), kind, radiance, axis, shaping, camera_visible });
    }

    pub(crate) fn dome(&mut self, prim: &Prim, world: &M4) {
        let (_, scale) = self.light_radiance(prim);
        let color = ["inputs:color", "color"]
            .iter()
            .find_map(|n| self.attr(prim, n).and_then(vec3))
            .unwrap_or([1.0; 3]);
        let authored = ["inputs:texture:file", "texture:file"].iter().find_map(|n| match self.attr(prim, n) {
            Some(Value::AssetPath(ap)) if !ap.is_empty() => {
                Some(ap.resolved_path().map(str::to_string).unwrap_or_else(|| ap.asset_path().to_string()))
            }
            _ => None,
        });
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
        // Orientation: the dome's full world rotation (scale/shear removed), as
        // MoonRay's EnvLight does (orthonormalized node_xform). The latlong pole is
        // +Y in dome space; DomeLight_1 with poleAxis "Z" (or "scene" on a Z-up
        // stage) gets USD's OrientToStageUpAxis correction, rotate X +90°.
        let m3: Matrix3<f64> = world.fixed_view::<3, 3>(0, 0).into_owned();
        let x = m3.column(0).normalize();
        let y = (m3.column(1) - x * x.dot(&m3.column(1))).normalize();
        let z = x.cross(&y);
        let mut rot = Matrix3::from_columns(&[x, y, z]);
        let z_pole = match self.dome_pole {
            DomePole::Y => false,
            DomePole::Z => true,
            DomePole::Auto => {
                type_of(prim) == "DomeLight_1" && {
                    let pole = self.attr_tok(prim, "poleAxis").unwrap_or_else(|| "scene".into());
                    let z_up = self.root != M4::identity();
                    pole == "Z" || (pole == "scene" && z_up)
                }
            }
        };
        if z_pole {
            rot *= Matrix3::new(1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0);
        }
        let orientation: [f32; 9] = std::array::from_fn(|i| rot[(i / 3, i % 3)] as f32);
        self.dome = Some(DomeInfo { texture, texture_authored: authored, color, intensity: scale, orientation });
    }
}
