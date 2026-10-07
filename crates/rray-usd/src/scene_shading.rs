//! Phase 2b-2: materials, lights, the dome, cameras and RenderSettings read from the
//! scene layer (`rray-scene`) instead of the USD stage.
//!
//! Each function mirrors its stage counterpart (`materials.rs`, `materialx.rs`,
//! `usdlux.rs`, `camera.rs`) value for value, so both import paths produce
//! identical render data; the stage versions go away with the direct path (2c).

use crate::*;
use rray_scene as rs;

/// Shader nodes of one material, by path.
type Nodes<'a> = HashMap<&'a str, &'a rs::ShaderNode>;

fn node_input<'a>(node: &'a rs::ShaderNode, name: &str) -> Option<&'a rs::ShaderInput> {
    node.inputs.iter().find(|i| i.name == name)
}

/// `values::scalar` for scene values.
fn sv_scalar(v: &rs::ShaderValue) -> Option<f64> {
    match v {
        rs::ShaderValue::Float(f) => Some(*f as f64),
        rs::ShaderValue::Int(i) => Some(*i as f64),
        rs::ShaderValue::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        rs::ShaderValue::Vec4(p) => Some(p[0] as f64),
        _ => None,
    }
}

/// `values::vec3` for scene values.
fn sv_vec3(v: &rs::ShaderValue) -> Option<[f32; 3]> {
    match v {
        rs::ShaderValue::Vec3(p) => Some(*p),
        rs::ShaderValue::Vec4(p) => Some([p[0], p[1], p[2]]),
        rs::ShaderValue::Float(f) => Some([*f; 3]),
        _ => None,
    }
}

/// `materialx::graph_value` for scene values (numbers as `to_nv` lays them out).
fn sv_graph_value(v: &rs::ShaderValue) -> Option<mtlx::Value> {
    let nv: [f32; 4] = match v {
        rs::ShaderValue::Asset(s) | rs::ShaderValue::String(s) => return Some(mtlx::Value::String(s.clone())),
        rs::ShaderValue::Float(f) => [*f; 4],
        rs::ShaderValue::Int(i) => [*i as f32; 4],
        rs::ShaderValue::Bool(b) => [if *b { 1.0 } else { 0.0 }; 4],
        rs::ShaderValue::Vec2(p) => [p[0], p[1], 0.0, 0.0],
        rs::ShaderValue::Vec3(p) => [p[0], p[1], p[2], 1.0],
        rs::ShaderValue::Vec4(p) => *p,
        rs::ShaderValue::Connection { .. } => return None,
    };
    Some(mtlx::Value::Floats(nv.to_vec()))
}

impl<'s> Ctx<'s> {
    // ----- materials -----------------------------------------------------------

    /// `resolve_material` from the scene layer's captured network.
    pub(crate) fn resolve_material_scene(&mut self, sc: &rs::Scene, mat_path: &str) -> (Material, Option<ShadingNetwork>) {
        let Some(rs::PrimKind::Material(mat)) = rs::Path::new(mat_path).ok().and_then(|p| sc.get(&p)).map(|p| &p.kind) else {
            return (Material::default(), None);
        };
        let nodes: Nodes = mat.nodes.iter().map(|n| (n.path.as_str(), n)).collect();
        let Some(shader) = mat.surface.as_ref().and_then(|(p, _)| nodes.get(p.as_str()).copied()) else {
            // No composed surface: the material may reference a MaterialX document
            if let Some(found) = self.mtlx_material(mat_path) {
                return found;
            }
            return (Material::default(), None);
        };
        let id = shader.id.clone();
        if id == "ND_surface" || id == "ND_surface_unlit" {
            let mut g = UsdGraph::default();
            self.graph_node_scene(&mut g, &nodes, shader);
            let base = self.base_dir.clone();
            let resolve = move |f: &str| {
                let p = PathBuf::from(f);
                if p.is_absolute() { f.to_string() } else { base.join(p).to_string_lossy().into_owned() }
            };
            let network = self.compile_closures(&g.graph, shader.path.as_str(), &resolve);
            return (Material::default(), network);
        }
        // `input()`: an input's value, with texture / primvar-reader fallbacks for
        // connected inputs (interface inputs were resolved to values at translation)
        let input = |name: &str| -> Option<rs::ShaderValue> {
            let name = name.strip_prefix("inputs:").unwrap_or(name);
            match &node_input(shader, name)?.value {
                rs::ShaderValue::Connection { node, .. } => {
                    let src = nodes.get(node.as_str())?;
                    let own = |n: &str| node_input(src, n).map(|i| i.value.clone()).filter(|v| !matches!(v, rs::ShaderValue::Connection { .. }));
                    if src.id == "UsdUVTexture" {
                        own("fallback").or_else(|| own("scale"))
                    } else if src.id.starts_with("UsdPrimvarReader") {
                        own("fallback")
                    } else {
                        None
                    }
                }
                v => Some(v.clone()),
            }
        };
        let color = |names: &[&str]| names.iter().find_map(|n| input(n).as_ref().and_then(sv_vec3));
        let float = |names: &[&str]| names.iter().find_map(|n| input(n).as_ref().and_then(sv_scalar));
        let boolean = |name: &str| match input(name) {
            Some(rs::ShaderValue::Bool(b)) => Some(b),
            Some(v) => sv_scalar(&v).map(|x| x != 0.0),
            None => None,
        };
        let mut m = Material::default();

        if id.contains("open_pbr_surface") {
            macro_rules! f {
                ($field:ident) => {
                    if let Some(v) = float(&[concat!("inputs:", stringify!($field))]) {
                        m.$field = v as f32;
                    }
                };
            }
            macro_rules! c {
                ($field:ident) => {
                    if let Some(v) = color(&[concat!("inputs:", stringify!($field))]) {
                        m.$field = v;
                    }
                };
            }
            f!(base_weight); c!(base_color); f!(base_metalness); f!(base_diffuse_roughness);
            f!(specular_weight); c!(specular_color); f!(specular_roughness); f!(specular_roughness_anisotropy); f!(specular_ior);
            f!(transmission_weight); c!(transmission_color); f!(transmission_depth); c!(transmission_scatter);
            f!(transmission_scatter_anisotropy); f!(transmission_dispersion_scale); f!(transmission_dispersion_abbe_number);
            f!(subsurface_weight); c!(subsurface_color); f!(subsurface_radius); c!(subsurface_radius_scale); f!(subsurface_scatter_anisotropy);
            f!(coat_weight); c!(coat_color); f!(coat_roughness); f!(coat_roughness_anisotropy); f!(coat_ior); f!(coat_darkening);
            f!(fuzz_weight); c!(fuzz_color); f!(fuzz_roughness);
            f!(thin_film_weight); f!(thin_film_thickness); f!(thin_film_ior);
            f!(emission_luminance); c!(emission_color);
            f!(geometry_opacity);
            if let Some(b) = boolean("inputs:geometry_thin_walled") {
                m.geometry_thin_walled = b;
            }
        } else if id.contains("standard_surface") {
            let g = |n: &str, d: f64| float(&[n]).unwrap_or(d) as f32;
            m.base_weight = g("inputs:base", 0.8);
            m.base_color = color(&["inputs:base_color"]).unwrap_or([1.0; 3]);
            m.base_metalness = g("inputs:metalness", 0.0);
            m.base_diffuse_roughness = g("inputs:diffuse_roughness", 0.0);
            m.specular_weight = g("inputs:specular", 1.0);
            m.specular_color = color(&["inputs:specular_color"]).unwrap_or([1.0; 3]);
            m.specular_roughness = g("inputs:specular_roughness", 0.2);
            m.specular_roughness_anisotropy = g("inputs:specular_anisotropy", 0.0);
            m.specular_ior = g("inputs:specular_IOR", 1.5);
            m.transmission_weight = g("inputs:transmission", 0.0);
            m.transmission_color = color(&["inputs:transmission_color"]).unwrap_or([1.0; 3]);
            m.transmission_depth = g("inputs:transmission_depth", 0.0);
            m.transmission_dispersion_abbe_number = g("inputs:transmission_dispersion", 0.0).max(0.0);
            m.transmission_dispersion_scale = if m.transmission_dispersion_abbe_number > 0.0 { 1.0 } else { 0.0 };
            m.subsurface_weight = g("inputs:subsurface", 0.0);
            m.subsurface_color = color(&["inputs:subsurface_color"]).unwrap_or([1.0; 3]);
            m.coat_weight = g("inputs:coat", 0.0);
            m.coat_color = color(&["inputs:coat_color"]).unwrap_or([1.0; 3]);
            m.coat_roughness = g("inputs:coat_roughness", 0.1);
            m.coat_ior = g("inputs:coat_IOR", 1.5);
            m.fuzz_weight = g("inputs:sheen", 0.0);
            m.fuzz_color = color(&["inputs:sheen_color"]).unwrap_or([1.0; 3]);
            m.fuzz_roughness = g("inputs:sheen_roughness", 0.3);
            let film_nm = g("inputs:thin_film_thickness", 0.0);
            m.thin_film_weight = if film_nm > 0.0 { 1.0 } else { 0.0 };
            m.thin_film_thickness = film_nm / 1000.0;
            m.thin_film_ior = g("inputs:thin_film_IOR", 1.5);
            let e = g("inputs:emission", 0.0);
            m.emission_color = color(&["inputs:emission_color"]).unwrap_or([1.0; 3]);
            m.emission_luminance = e;
            if let Some(o) = color(&["inputs:opacity"]) {
                m.geometry_opacity = (o[0] + o[1] + o[2]) / 3.0;
            }
            m.geometry_thin_walled = boolean("inputs:thin_walled").unwrap_or(false);
        } else {
            // UsdPreviewSurface, then OmniPBR / MDL-style names
            if let Some(c) = color(&["inputs:diffuseColor", "inputs:diffuse_color_constant", "inputs:base_color"]) {
                m.base_color = c.map(|x| x.clamp(0.0, 1.0));
            } else {
                m.base_color = [0.18; 3];
            }
            m.base_metalness = float(&["inputs:metallic", "inputs:metallic_constant", "inputs:metalness"]).unwrap_or(0.0) as f32;
            m.specular_roughness =
                float(&["inputs:roughness", "inputs:reflection_roughness_constant", "inputs:specular_roughness"]).unwrap_or(0.5) as f32;
            m.specular_ior = float(&["inputs:ior"]).unwrap_or(1.5) as f32;
            m.coat_weight = float(&["inputs:clearcoat"]).unwrap_or(0.0) as f32;
            m.coat_roughness = float(&["inputs:clearcoatRoughness"]).unwrap_or(0.01) as f32;
            let opacity = float(&["inputs:opacity"]).unwrap_or(1.0) as f32;
            if opacity < 0.999 {
                m.transmission_weight = 1.0 - opacity;
            }
            let mut emission = color(&["inputs:emissiveColor", "inputs:emissive_color"]).unwrap_or([0.0; 3]);
            if let Some(i) = float(&["inputs:emissive_intensity"]) {
                let enabled = matches!(input("inputs:enable_emission"), Some(rs::ShaderValue::Bool(true)));
                let s = if enabled { (i / 1000.0) as f32 } else { 0.0 };
                emission = emission.map(|c| c * s);
            }
            let strength = emission.iter().cloned().fold(0.0f32, f32::max);
            if strength > 0.0 {
                m.emission_color = emission.map(|c| c / strength);
                m.emission_luminance = strength;
            }
        }

        // Connected inputs become node-network bindings (textures etc.)
        let pairs: Vec<(String, Param)> = if id.contains("open_pbr_surface") {
            Param::all().iter().map(|p| (p.name().to_string(), *p)).collect()
        } else if id.contains("standard_surface") {
            STANDARD_SURFACE_INPUTS.iter().map(|(n, p)| (n.to_string(), *p)).collect()
        } else {
            PREVIEW_SURFACE_INPUTS.iter().map(|(n, p)| (n.to_string(), *p)).collect()
        };
        let connected = |name: &str| node_input(shader, name).is_some_and(|i| matches!(i.value, rs::ShaderValue::Connection { .. }));
        let mut graph = UsdGraph::default();
        let mut bindings: Vec<(String, mtlx::Input)> = Vec::new();
        for (input_name, param) in pairs {
            if !connected(&input_name) {
                continue;
            }
            match self.graph_input_scene(&mut graph, &nodes, shader, &input_name) {
                Some(src @ mtlx::Input::Node { .. }) => bindings.push((param.name().to_string(), src)),
                Some(_) => {}
                None => self.textured_inputs += 1,
            }
        }
        let normal_input = if id.contains("open_pbr_surface") { "geometry_normal" } else { "normal" };
        if connected(normal_input) {
            if let Some(src @ mtlx::Input::Node { .. }) = self.graph_input_scene(&mut graph, &nodes, shader, normal_input) {
                bindings.push((NORMAL_OUTPUT.to_string(), src));
            }
        }
        let net = self.compile_network(&graph, &bindings);
        let bound = |p: Param| net.as_ref().is_some_and(|n| n.bound_params().any(|q| q == p));
        if bound(Param::emission_color) && m.emission_luminance <= 0.0 {
            m.emission_luminance = 1.0;
        }
        if bound(Param::geometry_opacity) {
            m.transmission_weight = 0.0; // textured opacity is a cutout, not glass
        }
        (m, net)
    }

    /// `graph_input`: a node input as a graph input (a connection adds the source node).
    fn graph_input_scene(&mut self, g: &mut UsdGraph, nodes: &Nodes, node: &rs::ShaderNode, name: &str) -> Option<mtlx::Input> {
        match &node_input(node, name)?.value {
            rs::ShaderValue::Connection { node: src, output } => {
                let src = *nodes.get(src.as_str())?;
                self.graph_node_scene(g, nodes, src);
                Some(mtlx::Input::Node { node: src.path.as_str().to_string(), output: Some(output.clone()) })
            }
            v => sv_graph_value(v).map(mtlx::Input::Value),
        }
    }

    /// `graph_node`: add a shader node (and everything it depends on) to the graph.
    fn graph_node_scene(&mut self, g: &mut UsdGraph, nodes: &Nodes, src: &rs::ShaderNode) {
        let path = src.path.as_str().to_string();
        if !g.visited.insert(path.clone()) {
            return;
        }
        let id = &src.id;
        let (category, ty) = if id.is_empty() { (src.type_name.clone(), String::new()) } else { mtlx::split_nodedef(id) };
        let mut node = mtlx::Node { category, ty, nodedef: id.starts_with("ND_").then(|| id.clone()), ..mtlx::Node::default() };
        for i in &src.inputs {
            if let Some(input) = self.graph_input_scene(g, nodes, src, &i.name) {
                node.inputs.insert(i.name.clone(), input);
            }
        }
        if let Some(cs) = node_input(src, "file").and_then(|i| i.color_space.clone()) {
            node.colorspace.insert("file".to_string(), cs);
        }
        g.graph.nodes.insert(path, node);
    }

    // ----- lights, dome, cameras, settings ----------------------------------------

    /// `light_radiance`: intensity · 2^exposure · color (· color temperature), and the scalar part.
    fn light_radiance_scene(l: &rs::Light, t: f64) -> (V3, f32) {
        let intensity = l.intensity.at(t).unwrap_or(1.0) as f64;
        let exposure = l.exposure.at(t).unwrap_or(0.0) as f64;
        let color = l.color.at(t).unwrap_or([1.0; 3]);
        let scale = (intensity * 2f64.powf(exposure)) as f32;
        let mut c = V3::new(color[0], color[1], color[2]);
        if l.enable_color_temperature {
            c = c.component_mul(&lights::color_temperature(l.color_temperature));
        }
        (c * scale, scale)
    }

    /// `light`, from a scene-layer light.
    pub(crate) fn light_scene(&mut self, name: &str, l: &rs::Light, world: &M4, t: f64) {
        let (mut radiance, _) = Self::light_radiance_scene(l, t);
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
                    self.warnings.push(format!("{name}: RectLight textures aren't supported yet (constant color used)"));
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
            rs::LightKind::Dome { .. } => return,
        };
        self.lights.push(LightDesc { name: name.to_string(), kind, radiance, axis, shaping, camera_visible: l.camera_visible });
    }

    /// `dome`, from a scene-layer dome light (`type_name`: `DomeLight` or `DomeLight_1`).
    pub(crate) fn dome_scene(&mut self, type_name: &str, l: &rs::Light, world: &M4, t: f64) {
        let rs::LightKind::Dome { texture: authored, pole_axis, .. } = &l.kind else { return };
        let (_, scale) = Self::light_radiance_scene(l, t);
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
        self.dome = Some(DomeInfo { texture, texture_authored: authored, color, intensity: scale, orientation });
    }

    /// `camera`, from a scene-layer camera.
    pub(crate) fn camera_scene(&mut self, name: &str, c: &rs::Camera, world: &M4, t: f64) {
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
        self.cameras.push(UsdCamera {
            name: name.to_string(),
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
        });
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
        });
    }
}
