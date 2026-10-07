//! Material binding and surface shaders (OpenPBR, Standard Surface, UsdPreviewSurface,
//! OmniPBR) mapped onto OpenPBR parameters.

use crate::*;

impl<'s> Ctx<'s> {
    // ----- materials -------------------------------------------------------

    pub(crate) fn material_key(&mut self, mat_path: &str) -> String {
        let key = format!("mat:{mat_path}");
        if !self.materials.contains_key(&key) {
            // Through the scene layer: its captured network (phase 2b-2)
            let (mat, net) = match self.scene {
                Some(sc) => self.resolve_material_scene(sc, mat_path),
                None => self.resolve_material(mat_path),
            };
            let name = mat_path.rsplit('/').next().unwrap_or(mat_path).to_string();
            self.materials.insert(key.clone(), (name, mat));
            if let Some(net) = net {
                self.networks.insert(key.clone(), net);
            }
        }
        key
    }

    pub(crate) fn color_key(&mut self, c: [f32; 3]) -> String {
        let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        let hex = format!("#{:02x}{:02x}{:02x}", q(c[0]), q(c[1]), q(c[2]));
        let key = format!("color:{hex}");
        self.materials
            .entry(key.clone())
            .or_insert_with(|| (format!("displayColor {hex}"), Material::dielectric(c, 0.5)));
        key
    }

    /// Material key for a gprim: its binding, else its displayColor, else none.
    pub(crate) fn surface_key(&mut self, prim: &Prim, inh: &Inherit) -> Option<String> {
        if let Some(m) = &inh.material {
            let m = m.clone();
            return Some(self.material_key(&m));
        }
        let dc = self.attr(prim, "primvars:displayColor").and_then(vec3_array)?;
        let c = dc.first().copied()?;
        Some(self.color_key(c))
    }

    pub(crate) fn resolve_material(&mut self, mat_path: &str) -> (Material, Option<ShadingNetwork>) {
        let Ok(mat) = self.stage.prim(mat_path) else { return (Material::default(), None) };

        // Find the surface shader: outputs:surface, else any render-context surface
        let mut conns = mat.attribute("outputs:surface").connections().unwrap_or_default();
        if conns.is_empty() {
            for n in mat.property_names().unwrap_or_default() {
                let n = n.as_str();
                if n.starts_with("outputs:") && n.ends_with(":surface") {
                    conns = mat.attribute(n).connections().unwrap_or_default();
                    if !conns.is_empty() {
                        break;
                    }
                }
            }
        }
        let Some(mut shader) = conns.first().and_then(|c| self.connected_prim(&c.to_string())) else {
            // No composed surface: the material may reference a MaterialX document
            // (`references = @file.mtlx@</…>`), which USD composition can't read
            if let Some(found) = self.mtlx_material(mat_path) {
                return found;
            }
            return (Material::default(), None);
        };
        // Follow NodeGraph outputs to the actual shader
        for _ in 0..4 {
            let ty = shader.type_name().ok().flatten().map(|t| t.as_str().to_string()).unwrap_or_default();
            if ty != "NodeGraph" {
                break;
            }
            let next = shader
                .attribute("outputs:surface")
                .connections()
                .unwrap_or_default()
                .first()
                .and_then(|c| self.connected_prim(&c.to_string()));
            match next {
                Some(n) => shader = n,
                None => break,
            }
        }

        // Map whatever surface shader we found onto OpenPBR
        let id = self.attr_tok(&shader, "info:id").unwrap_or_default();
        // MaterialX closure surfaces authored in UsdShade (`ND_surface`): layered BSDF
        if id == "ND_surface" || id == "ND_surface_unlit" {
            let mut g = UsdGraph::default();
            self.graph_node(&mut g, &shader, 0);
            let path = shader.path().to_string();
            let base = self.base_dir.clone();
            let resolve = move |f: &str| {
                let p = PathBuf::from(f);
                if p.is_absolute() { f.to_string() } else { base.join(p).to_string_lossy().into_owned() }
            };
            let network = self.compile_closures(&g.graph, &path, &resolve);
            return (Material::default(), network);
        }
        let color = |ctx: &mut Self, names: &[&str]| names.iter().find_map(|n| ctx.input(&shader, n, 0).and_then(vec3));
        let float = |ctx: &mut Self, names: &[&str]| names.iter().find_map(|n| ctx.input(&shader, n, 0).and_then(scalar));
        let boolean = |ctx: &mut Self, name: &str| match ctx.input(&shader, name, 0) {
            Some(Value::Bool(b)) => Some(b),
            Some(v) => scalar(v).map(|x| x != 0.0),
            None => None,
        };
        let mut m = Material::default();

        if id.contains("open_pbr_surface") {
            // MaterialX OpenPBR Surface: parameters map 1:1
            macro_rules! f {
                ($field:ident) => {
                    if let Some(v) = float(self, &[concat!("inputs:", stringify!($field))]) {
                        m.$field = v as f32;
                    }
                };
            }
            macro_rules! c {
                ($field:ident) => {
                    if let Some(v) = color(self, &[concat!("inputs:", stringify!($field))]) {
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
            if let Some(b) = boolean(self, "inputs:geometry_thin_walled") {
                m.geometry_thin_walled = b;
            }
        } else if id.contains("standard_surface") {
            // Autodesk Standard Surface (OpenPBR's predecessor) -> OpenPBR
            let g = |ctx: &mut Self, n: &str, d: f64| float(ctx, &[n]).unwrap_or(d) as f32;
            m.base_weight = g(self, "inputs:base", 0.8);
            m.base_color = color(self, &["inputs:base_color"]).unwrap_or([1.0; 3]);
            m.base_metalness = g(self, "inputs:metalness", 0.0);
            m.base_diffuse_roughness = g(self, "inputs:diffuse_roughness", 0.0);
            m.specular_weight = g(self, "inputs:specular", 1.0);
            m.specular_color = color(self, &["inputs:specular_color"]).unwrap_or([1.0; 3]);
            m.specular_roughness = g(self, "inputs:specular_roughness", 0.2);
            m.specular_roughness_anisotropy = g(self, "inputs:specular_anisotropy", 0.0);
            m.specular_ior = g(self, "inputs:specular_IOR", 1.5);
            m.transmission_weight = g(self, "inputs:transmission", 0.0);
            m.transmission_color = color(self, &["inputs:transmission_color"]).unwrap_or([1.0; 3]);
            m.transmission_depth = g(self, "inputs:transmission_depth", 0.0);
            m.transmission_dispersion_abbe_number = g(self, "inputs:transmission_dispersion", 0.0).max(0.0);
            m.transmission_dispersion_scale = if m.transmission_dispersion_abbe_number > 0.0 { 1.0 } else { 0.0 };
            m.subsurface_weight = g(self, "inputs:subsurface", 0.0);
            m.subsurface_color = color(self, &["inputs:subsurface_color"]).unwrap_or([1.0; 3]);
            m.coat_weight = g(self, "inputs:coat", 0.0);
            m.coat_color = color(self, &["inputs:coat_color"]).unwrap_or([1.0; 3]);
            m.coat_roughness = g(self, "inputs:coat_roughness", 0.1);
            m.coat_ior = g(self, "inputs:coat_IOR", 1.5);
            m.fuzz_weight = g(self, "inputs:sheen", 0.0);
            m.fuzz_color = color(self, &["inputs:sheen_color"]).unwrap_or([1.0; 3]);
            m.fuzz_roughness = g(self, "inputs:sheen_roughness", 0.3);
            let film_nm = g(self, "inputs:thin_film_thickness", 0.0);
            m.thin_film_weight = if film_nm > 0.0 { 1.0 } else { 0.0 };
            m.thin_film_thickness = film_nm / 1000.0;
            m.thin_film_ior = g(self, "inputs:thin_film_IOR", 1.5);
            let e = g(self, "inputs:emission", 0.0);
            m.emission_color = color(self, &["inputs:emission_color"]).unwrap_or([1.0; 3]);
            m.emission_luminance = e;
            if let Some(o) = color(self, &["inputs:opacity"]) {
                m.geometry_opacity = (o[0] + o[1] + o[2]) / 3.0;
            }
            m.geometry_thin_walled = boolean(self, "inputs:thin_walled").unwrap_or(false);
        } else {
            // UsdPreviewSurface, then OmniPBR / MDL-style names
            if let Some(c) = color(self, &["inputs:diffuseColor", "inputs:diffuse_color_constant", "inputs:base_color"]) {
                m.base_color = c.map(|x| x.clamp(0.0, 1.0));
            } else {
                m.base_color = [0.18; 3];
            }
            m.base_metalness =
                float(self, &["inputs:metallic", "inputs:metallic_constant", "inputs:metalness"]).unwrap_or(0.0) as f32;
            m.specular_roughness = float(self, &["inputs:roughness", "inputs:reflection_roughness_constant", "inputs:specular_roughness"])
                .unwrap_or(0.5) as f32;
            m.specular_ior = float(self, &["inputs:ior"]).unwrap_or(1.5) as f32;
            m.coat_weight = float(self, &["inputs:clearcoat"]).unwrap_or(0.0) as f32;
            m.coat_roughness = float(self, &["inputs:clearcoatRoughness"]).unwrap_or(0.01) as f32;
            // UsdPreviewSurface opacity < 1 is almost always glass in practice
            let opacity = float(self, &["inputs:opacity"]).unwrap_or(1.0) as f32;
            if opacity < 0.999 {
                m.transmission_weight = 1.0 - opacity;
            }
            let mut emission = color(self, &["inputs:emissiveColor", "inputs:emissive_color"]).unwrap_or([0.0; 3]);
            if let Some(i) = float(self, &["inputs:emissive_intensity"]) {
                // OmniPBR: emission is gated by enable_emission and scaled by intensity (nits)
                let enabled = matches!(self.input(&shader, "inputs:enable_emission", 0), Some(Value::Bool(true)));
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
            Param::all().iter().map(|p| (format!("inputs:{}", p.name()), *p)).collect()
        } else if id.contains("standard_surface") {
            STANDARD_SURFACE_INPUTS.iter().map(|(n, p)| (format!("inputs:{n}"), *p)).collect()
        } else {
            PREVIEW_SURFACE_INPUTS.iter().map(|(n, p)| (format!("inputs:{n}"), *p)).collect()
        };
        let mut graph = UsdGraph::default();
        let mut bindings: Vec<(String, mtlx::Input)> = Vec::new();
        for (input, param) in pairs {
            if shader.attribute(&input).connections().unwrap_or_default().is_empty() {
                continue;
            }
            match self.graph_input(&mut graph, &shader, &input, 0) {
                Some(src @ mtlx::Input::Node { .. }) => bindings.push((param.name().to_string(), src)),
                Some(_) => {} // connected to a constant interface input: already applied
                None => self.textured_inputs += 1,
            }
        }
        // Normal map: the surface's normal input drives the shading normal
        let normal_input = if id.contains("open_pbr_surface") { "inputs:geometry_normal" } else { "inputs:normal" };
        if !shader.attribute(normal_input).connections().unwrap_or_default().is_empty() {
            if let Some(src @ mtlx::Input::Node { .. }) = self.graph_input(&mut graph, &shader, normal_input, 0) {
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

    pub(crate) fn connected_prim(&self, target: &str) -> Option<Prim> {
        let prim_path = target.split('.').next()?;
        self.stage.prim(prim_path).ok()
    }

    /// Value of a shader input, following connections through interface inputs
    /// and substituting texture fallbacks.
    pub(crate) fn input(&mut self, prim: &Prim, name: &str, depth: usize) -> Option<Value> {
        let attr = prim.attribute(name);
        if let Some(c) = attr.connections().unwrap_or_default().first() {
            let s = c.to_string();
            let (pp, prop) = s.split_once('.')?;
            let src = self.stage.prim(pp).ok()?;
            if prop.starts_with("inputs:") && depth < 6 {
                return self.input(&src, prop, depth + 1);
            }
            let id = self.attr_tok(&src, "info:id").unwrap_or_default();
            if id == "UsdUVTexture" {
                return self.attr(&src, "inputs:fallback").or_else(|| self.attr(&src, "inputs:scale"));
            }
            if id.starts_with("UsdPrimvarReader") {
                return self.attr(&src, "inputs:fallback");
            }
            return None;
        }
        self.attr(prim, name)
    }
}

/// Autodesk Standard Surface input -> OpenPBR parameter (for texture bindings).
pub(crate) const STANDARD_SURFACE_INPUTS: &[(&str, Param)] = &[
    ("base", Param::base_weight),
    ("base_color", Param::base_color),
    ("metalness", Param::base_metalness),
    ("diffuse_roughness", Param::base_diffuse_roughness),
    ("specular", Param::specular_weight),
    ("specular_color", Param::specular_color),
    ("specular_roughness", Param::specular_roughness),
    ("specular_IOR", Param::specular_ior),
    ("specular_anisotropy", Param::specular_roughness_anisotropy),
    ("transmission", Param::transmission_weight),
    ("transmission_color", Param::transmission_color),
    ("subsurface", Param::subsurface_weight),
    ("subsurface_color", Param::subsurface_color),
    ("coat", Param::coat_weight),
    ("coat_color", Param::coat_color),
    ("coat_roughness", Param::coat_roughness),
    ("sheen", Param::fuzz_weight),
    ("sheen_color", Param::fuzz_color),
    ("sheen_roughness", Param::fuzz_roughness),
    ("emission_color", Param::emission_color),
];

/// UsdPreviewSurface input -> OpenPBR parameter (for texture bindings).
pub(crate) const PREVIEW_SURFACE_INPUTS: &[(&str, Param)] = &[
    ("diffuseColor", Param::base_color),
    ("metallic", Param::base_metalness),
    ("roughness", Param::specular_roughness),
    ("emissiveColor", Param::emission_color),
    ("clearcoat", Param::coat_weight),
    ("clearcoatRoughness", Param::coat_roughness),
    ("opacity", Param::geometry_opacity),
];
