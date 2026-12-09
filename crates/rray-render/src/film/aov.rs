//! AOVs: the beauty split into parts, and what the camera sees first.
//!
//! A path is classified at the first surface the camera sees (as Arnold
//! does): the lobe it leaves through picks its shading AOV, and light reaching
//! that surface from a light (or the dome, or an emissive surface) without a
//! bounce between is `direct`, the rest `indirect`. So the shading AOVs add up
//! to `direct` + `indirect`, and those plus `emission` and `background` add up
//! to the beauty.

use crate::geom::V3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Aov {
    Diffuse,
    Specular,
    Transmission,
    Sss,
    Coat,
    Sheen,
    DiffuseAlbedo,
    Direct,
    Indirect,
    Emission,
    Background,
    /// Hair's light, all its lobes (also in the shading AOVs): the beauty
    /// minus it is the beauty without the hair's shading
    HairCombined,
    /// The beauty split by light group: one AOV per group (a light's Light
    /// Group, else its name), and one of emissive surfaces; they add up to
    /// the beauty
    LightGroups,
    P,
    N,
    RestP,
    Z,
    /// A light path expression's (see [`crate::film::lpe`]; not in `ALL`,
    /// its name in [`AovImage::name`])
    Lpe,
}

/// How many AOVs there are.
pub const COUNT: usize = 17;

/// The most light groups `light_groups` tells apart (the rest go with the
/// last); its emission after them.
pub const LIGHT_GROUPS: usize = 32;

/// The shading AOVs, in the order [`crate::shading::OpenPbrBsdf::eval_parts`]
/// gives them.
pub const SHADING: [Aov; 6] = [Aov::Diffuse, Aov::Specular, Aov::Transmission, Aov::Sss, Aov::Coat, Aov::Sheen];

impl Aov {
    pub const ALL: [Aov; COUNT] = [
        Aov::Diffuse,
        Aov::Specular,
        Aov::Transmission,
        Aov::Sss,
        Aov::Coat,
        Aov::Sheen,
        Aov::DiffuseAlbedo,
        Aov::Direct,
        Aov::Indirect,
        Aov::Emission,
        Aov::Background,
        Aov::HairCombined,
        Aov::LightGroups,
        Aov::P,
        Aov::N,
        Aov::RestP,
        Aov::Z,
    ];

    /// Its name in images and RenderVars (`sourceName`).
    pub fn name(self) -> &'static str {
        match self {
            Aov::Diffuse => "diffuse",
            Aov::Specular => "specular",
            Aov::Transmission => "transmission",
            Aov::Sss => "sss",
            Aov::Coat => "coat",
            Aov::Sheen => "sheen",
            Aov::DiffuseAlbedo => "diffuse_albedo",
            Aov::Direct => "direct",
            Aov::Indirect => "indirect",
            Aov::Emission => "emission",
            Aov::Background => "background",
            Aov::HairCombined => "hair_combined",
            Aov::LightGroups => "light_groups",
            Aov::P => "P",
            Aov::N => "N",
            Aov::RestP => "restP",
            Aov::Z => "Z",
            Aov::Lpe => "lpe",
        }
    }

    pub fn named(name: &str) -> Option<Aov> {
        Aov::ALL.into_iter().find(|a| a.name() == name)
    }

    /// 1 for `Z`, 3 for the rest.
    pub fn channels(self) -> usize {
        if self == Aov::Z {
            1
        } else {
            3
        }
    }

    /// Light: added up over the paths (the others are what the camera sees).
    pub fn is_light(self) -> bool {
        !matches!(self, Aov::DiffuseAlbedo | Aov::P | Aov::N | Aov::RestP | Aov::Z)
    }
}

/// The AOVs asked for in `names` (comma or space separated), in order, once
/// each; the names not known.
pub fn parse(names: &str) -> (Vec<Aov>, Vec<String>) {
    let (mut aovs, mut unknown) = (vec![], vec![]);
    for n in names.split(|c: char| c == ',' || c.is_whitespace()).filter(|n| !n.is_empty()) {
        match Aov::named(n) {
            Some(a) if !aovs.contains(&a) => aovs.push(a),
            Some(_) => {}
            None => unknown.push(n.to_string()),
        }
    }
    (aovs, unknown)
}

/// One camera path's AOVs.
#[derive(Clone, Copy, Debug)]
pub struct AovSample {
    pub v: [V3; COUNT],
    /// The light path expressions' AOVs, in `RenderSettings::lpes` order
    pub lpe: [V3; crate::film::lpe::MAX],
    /// `light_groups`: per light group, then emission (`LIGHT_GROUPS`)
    pub groups: [V3; LIGHT_GROUPS + 1],
    /// The camera ray hit something (P, N, restP, Z are set)
    pub hit: bool,
}

impl Default for AovSample {
    fn default() -> Self {
        AovSample { v: [V3::zeros(); COUNT], lpe: [V3::zeros(); crate::film::lpe::MAX], groups: [V3::zeros(); LIGHT_GROUPS + 1], hit: false }
    }
}

impl AovSample {
    pub fn get(&self, a: Aov) -> V3 {
        self.v[a as usize]
    }

    pub fn add(&mut self, a: Aov, c: V3) {
        self.v[a as usize] += c;
    }

    pub fn set(&mut self, a: Aov, c: V3) {
        self.v[a as usize] = c;
    }

    /// Light `c` arriving at shading vertex `vertex` (0: the first surface),
    /// split by `parts` (per shading AOV, adding up to 1 per channel) when the
    /// path left the first surface.
    /// `parts[6]`: hair's share (`hair_combined`).
    pub fn light(&mut self, c: V3, vertex: u32, parts: Option<&[V3; 7]>) {
        self.add(if vertex == 0 { Aov::Direct } else { Aov::Indirect }, c);
        if let Some(p) = parts {
            for (a, f) in SHADING.iter().zip(p) {
                self.add(*a, c.component_mul(f));
            }
            self.add(Aov::HairCombined, c.component_mul(&p[6]));
        }
    }
}

/// A finished AOV: `channels` floats per pixel, rows from the top.
#[derive(Clone, Debug, PartialEq)]
pub struct AovImage {
    pub aov: Aov,
    /// Its name: the AOV's, or the light path expression's AOV name
    pub name: String,
    pub channels: usize,
    pub data: Vec<f32>,
}

/// Where no surface was seen, in `Z`.
pub const FAR: f32 = 1e30;
