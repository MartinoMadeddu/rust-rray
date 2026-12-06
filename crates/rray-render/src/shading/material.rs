//! The OpenPBR Surface material: parameters only (like an rdl2 Material).
//! Names, ranges and defaults follow the OpenPBR 1.1 parameter reference.
//! Turning parameters into lobes is `openpbr::OpenPbrBsdf::prepare`.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Material {
    // Base
    pub base_weight: f32,
    pub base_color: [f32; 3],
    pub base_metalness: f32,
    pub base_diffuse_roughness: f32,
    // Specular
    pub specular_weight: f32,
    pub specular_color: [f32; 3],
    pub specular_roughness: f32,
    pub specular_roughness_anisotropy: f32,
    pub specular_ior: f32,
    // Transmission
    pub transmission_weight: f32,
    pub transmission_color: [f32; 3],
    pub transmission_depth: f32,
    pub transmission_scatter: [f32; 3],
    pub transmission_scatter_anisotropy: f32,
    pub transmission_dispersion_scale: f32,
    pub transmission_dispersion_abbe_number: f32,
    // Subsurface
    pub subsurface_weight: f32,
    pub subsurface_color: [f32; 3],
    pub subsurface_radius: f32,
    pub subsurface_radius_scale: [f32; 3],
    pub subsurface_scatter_anisotropy: f32,
    // Coat
    pub coat_weight: f32,
    pub coat_color: [f32; 3],
    pub coat_roughness: f32,
    pub coat_roughness_anisotropy: f32,
    pub coat_ior: f32,
    pub coat_darkening: f32,
    // Fuzz
    pub fuzz_weight: f32,
    pub fuzz_color: [f32; 3],
    pub fuzz_roughness: f32,
    // Thin film
    pub thin_film_weight: f32,
    pub thin_film_thickness: f32,
    pub thin_film_ior: f32,
    // Emission (luminance in scene units: 1.0 ≈ display white)
    pub emission_luminance: f32,
    pub emission_color: [f32; 3],
    // Geometry
    pub geometry_opacity: f32,
    pub geometry_thin_walled: bool,
}

impl Material {
    /// Path regularization (PBRT-v4 §13.4.1): roughen near-specular lobes on
    /// paths that have already bounced off a non-specular surface. GGX α = r²; α
    /// below 0.3 is doubled and clamped to [0.1, 0.3]. Blurs caustic paths
    /// (diffuse → glossy → bright light) that otherwise show up as fireflies.
    pub fn regularize(&mut self) {
        let fix = |r: f32| {
            let a = r * r;
            if a < 0.3 {
                (2.0 * a).clamp(0.1, 0.3).sqrt()
            } else {
                r
            }
        };
        self.specular_roughness = fix(self.specular_roughness);
        self.coat_roughness = fix(self.coat_roughness);
    }
}

impl Default for Material {
    /// OpenPBR specification defaults.
    fn default() -> Self {
        Self {
            base_weight: 1.0,
            base_color: [0.8, 0.8, 0.8],
            base_metalness: 0.0,
            base_diffuse_roughness: 0.0,
            specular_weight: 1.0,
            specular_color: [1.0, 1.0, 1.0],
            specular_roughness: 0.3,
            specular_roughness_anisotropy: 0.0,
            specular_ior: 1.5,
            transmission_weight: 0.0,
            transmission_color: [1.0, 1.0, 1.0],
            transmission_depth: 0.0,
            transmission_scatter: [0.0, 0.0, 0.0],
            transmission_scatter_anisotropy: 0.0,
            transmission_dispersion_scale: 0.0,
            transmission_dispersion_abbe_number: 20.0,
            subsurface_weight: 0.0,
            subsurface_color: [0.8, 0.8, 0.8],
            subsurface_radius: 1.0,
            subsurface_radius_scale: [1.0, 0.5, 0.25],
            subsurface_scatter_anisotropy: 0.0,
            coat_weight: 0.0,
            coat_color: [1.0, 1.0, 1.0],
            coat_roughness: 0.0,
            coat_roughness_anisotropy: 0.0,
            coat_ior: 1.6,
            coat_darkening: 1.0,
            fuzz_weight: 0.0,
            fuzz_color: [1.0, 1.0, 1.0],
            fuzz_roughness: 0.5,
            thin_film_weight: 0.0,
            thin_film_thickness: 0.5,
            thin_film_ior: 1.4,
            emission_luminance: 0.0,
            emission_color: [1.0, 1.0, 1.0],
            geometry_opacity: 1.0,
            geometry_thin_walled: false,
        }
    }
}

impl Material {
    /// Dielectric with a diffuse base (paint, plastic, wood…).
    /// Convert every colour parameter with `m` (linear RGB → linear RGB, e.g. linear
    /// Rec.709 → ACEScg for an ACEScg working space). Scalars, and the
    /// subsurface radius scale (a distance per channel), are unchanged.
    pub fn convert_colors(&mut self, m: &[[f32; 3]; 3]) {
        let c = |v: [f32; 3]| -> [f32; 3] { std::array::from_fn(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2]) };
        self.base_color = c(self.base_color);
        self.specular_color = c(self.specular_color);
        self.transmission_color = c(self.transmission_color);
        self.transmission_scatter = c(self.transmission_scatter);
        self.subsurface_color = c(self.subsurface_color);
        // Not the radius scale: colour-typed, but a distance per channel
        self.coat_color = c(self.coat_color);
        self.fuzz_color = c(self.fuzz_color);
        self.emission_color = c(self.emission_color);
    }

    pub fn dielectric(color: [f32; 3], roughness: f32) -> Self {
        Self { base_color: color, specular_roughness: roughness, ..Self::default() }
    }

    /// Mostly-diffuse surface (low, rough specular).
    pub fn matte(color: [f32; 3]) -> Self {
        Self { base_color: color, specular_roughness: 0.6, specular_weight: 0.5, ..Self::default() }
    }

    /// Metal from its normal-incidence color and edge tint.
    pub fn metal(color: [f32; 3], edge: [f32; 3], roughness: f32) -> Self {
        Self {
            base_color: color,
            base_metalness: 1.0,
            specular_color: edge,
            specular_roughness: roughness,
            ..Self::default()
        }
    }

    /// Clear or tinted glass; `depth` > 0 gives Beer-law absorption tinting.
    pub fn glass(tint: [f32; 3], depth: f32, roughness: f32) -> Self {
        Self {
            transmission_weight: 1.0,
            transmission_color: tint,
            transmission_depth: depth,
            specular_roughness: roughness,
            ..Self::default()
        }
    }

    /// Emission color * luminance.
    pub fn emitted(&self) -> [f32; 3] {
        self.emission_color.map(|c| c * self.emission_luminance)
    }
}

/// Named starting points for the material editor.
pub fn presets() -> Vec<(&'static str, Material)> {
    vec![
        ("Default (OpenPBR)", Material::default()),
        ("Matte white", Material::matte([0.8, 0.8, 0.8])),
        ("Plastic red", Material::dielectric([0.7, 0.05, 0.04], 0.25)),
        ("Rubber black", Material { base_diffuse_roughness: 0.5, ..Material::dielectric([0.03, 0.03, 0.03], 0.6) }),
        ("Clay", Material { base_diffuse_roughness: 1.0, specular_weight: 0.2, ..Material::dielectric([0.62, 0.38, 0.28], 0.8) }),
        ("Gold", Material::metal([0.944, 0.776, 0.373], [0.998, 0.981, 0.751], 0.2)),
        ("Silver", Material::metal([0.962, 0.949, 0.922], [0.999, 0.998, 0.998], 0.1)),
        ("Copper", Material::metal([0.926, 0.721, 0.504], [0.996, 0.957, 0.823], 0.25)),
        ("Aluminium brushed", Material { specular_roughness_anisotropy: 0.8, ..Material::metal([0.912, 0.914, 0.920], [0.970, 0.979, 0.989], 0.35) }),
        ("Chrome", Material::metal([0.55, 0.556, 0.554], [0.9, 0.9, 0.9], 0.0)),
        ("Glass clear", Material::glass([1.0, 1.0, 1.0], 0.0, 0.0)),
        ("Glass green", Material::glass([0.3, 0.8, 0.45], 0.5, 0.0)),
        ("Glass frosted", Material::glass([1.0, 1.0, 1.0], 0.0, 0.35)),
        ("Diamond (dispersive)", Material { specular_ior: 2.42, transmission_dispersion_scale: 1.0, transmission_dispersion_abbe_number: 55.0, ..Material::glass([1.0, 1.0, 1.0], 0.0, 0.0) }),
        ("Water", Material { specular_ior: 1.33, ..Material::glass([0.85, 0.95, 1.0], 2.0, 0.0) }),
        ("Car paint", Material { base_metalness: 0.4, coat_weight: 1.0, coat_roughness: 0.02, ..Material::dielectric([0.05, 0.12, 0.45], 0.35) }),
        ("Lacquered wood", Material { coat_weight: 1.0, coat_color: [0.9, 0.7, 0.45], coat_roughness: 0.05, ..Material::dielectric([0.45, 0.25, 0.12], 0.5) }),
        ("Velvet", Material { fuzz_weight: 1.0, fuzz_color: [0.9, 0.3, 0.5], fuzz_roughness: 0.3, specular_weight: 0.0, ..Material::matte([0.35, 0.02, 0.1]) }),
        ("Skin (approx.)", Material { subsurface_weight: 1.0, subsurface_color: [0.85, 0.55, 0.45], ..Material::dielectric([0.8, 0.55, 0.45], 0.4) }),
        ("Soap bubble", Material { thin_film_weight: 1.0, thin_film_thickness: 0.45, thin_film_ior: 1.33, specular_ior: 1.0, geometry_thin_walled: true, ..Material::glass([1.0, 1.0, 1.0], 0.0, 0.0) }),
        ("Emitter", Material { emission_luminance: 5.0, emission_color: [1.0, 0.9, 0.75], ..Material::matte([0.8, 0.8, 0.8]) }),
    ]
}
