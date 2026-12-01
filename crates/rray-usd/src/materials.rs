//! Material binding and surface shaders (OpenPBR, Standard Surface, UsdPreviewSurface,
//! OmniPBR) mapped onto OpenPBR parameters.

use crate::*;

impl<'s> Ctx<'s> {
    // ----- materials -------------------------------------------------------

    pub(crate) fn material_key(&mut self, mat_path: &str) -> String {
        let key = format!("mat:{mat_path}");
        if !self.materials.contains_key(&key) {
            // From the scene layer's captured network
            let (mat, net) = match self.scene {
                Some(sc) => self.resolve_material_scene(sc, mat_path),
                None => (Material::default(), None),
            };
            // Remember where it came from (override-layer export edits its surface shader)
            if let Some(src) = self.scene.and_then(|sc| material_source(sc, mat_path)) {
                self.material_sources.insert(key.clone(), src);
            }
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
    ("subsurface_radius", Param::subsurface_radius_scale),
    ("subsurface_scale", Param::subsurface_radius),
    ("subsurface_anisotropy", Param::subsurface_scatter_anisotropy),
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

/// A material's USD source from the scene layer: its surface shader and connected inputs.
fn material_source(sc: &rray_scene::Scene, mat_path: &str) -> Option<MaterialSource> {
    let p = rray_scene::Path::new(mat_path).ok()?;
    let rray_scene::PrimKind::Material(m) = &sc.get(&p)?.kind else { return None };
    let (shader_path, _) = m.surface.as_ref()?;
    let node = m.nodes.iter().find(|n| n.path == *shader_path)?;
    Some(MaterialSource {
        material: mat_path.to_string(),
        shader: shader_path.as_str().to_string(),
        shader_id: node.id.clone(),
        connected: node
            .inputs
            .iter()
            .filter(|i| matches!(i.value, rray_scene::ShaderValue::Connection { .. }))
            .map(|i| i.name.clone())
            .collect(),
    })
}
