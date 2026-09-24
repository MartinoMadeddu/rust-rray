//! Shader node networks: MoonRay-style "Maps" bound to material attributes.
//!
//! A [`ShadingNetwork`] is a small DAG of nodes whose names follow MaterialX
//! (`image`, `tiledimage`, `texcoord`, `multiply`, …) and UsdPreviewSurface
//! (`UsdUVTexture`, `UsdPrimvarReader_float2`, `UsdTransform2d`). Its outputs are
//! *bound* to OpenPBR parameters. At each hit, [`ShadingNetwork::apply`]
//! evaluates the bound inputs and overwrites those parameters of the material's
//! constant values, after which the BSDF is prepared as usual.
//!
//! Values are carried as `[f32; 4]`: floats are broadcast, color3/vector3 use
//! xyz (w = 1), vector2 uses xy. Consumers take what they need (floats read x).

use std::sync::Arc;

use super::Material;
use crate::texturing::{AddressMode, Texture, TextureKey};

pub type Nv = [f32; 4];

/// Per-hit data nodes can read (MoonRay's shading `State`, reduced to what maps need).
#[derive(Clone, Copy, Debug)]
pub struct EvalContext {
    /// Primary texture coordinates (USD `primvars:st`, OBJ `vt`)
    pub uv: [f32; 2],
    /// Width of the ray cone at the hit, in UV units (selects texture mip levels)
    pub footprint: f32,
}

/// Which part of a node's output feeds a connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    All,
    R,
    G,
    B,
    A,
}

impl Channel {
    /// From a USD output name, e.g. `outputs:rgb` → All, `outputs:r` → R.
    pub fn from_output(name: &str) -> Self {
        match name.rsplit(':').next().unwrap_or("") {
            "r" | "x" => Channel::R,
            "g" | "y" => Channel::G,
            "b" | "z" => Channel::B,
            "a" | "w" => Channel::A,
            _ => Channel::All,
        }
    }
}

#[derive(Clone, Debug)]
pub enum Input {
    Const(Nv),
    /// (node index, output channel)
    Node(usize, Channel),
}

#[derive(Clone, Debug)]
pub enum Node {
    /// ND_constant_*
    Constant(Input),
    /// ND_texcoord_vector2, UsdPrimvarReader_float2, ND_geompropvalue_vector2
    TexCoord,
    /// ND_image_*, ND_tiledimage_*, UsdUVTexture
    Image {
        texture: Option<Arc<Texture>>,
        /// Request resolved to `texture` after parallel loading
        key: Option<TextureKey>,
        /// None = primary UVs
        texcoord: Option<Input>,
        /// Returned when the file is missing or outside the texture (constant address mode)
        default: Input,
        uaddress: AddressMode,
        vaddress: AddressMode,
        /// tiledimage `uvtiling` / `uvoffset`
        tiling: [f32; 2],
        offset: [f32; 2],
        /// UsdUVTexture `scale` / `bias`
        scale: Nv,
        bias: Nv,
    },
    /// ND_multiply_*
    Multiply(Input, Input),
    /// ND_add_*
    Add(Input, Input),
    /// ND_subtract_*
    Subtract(Input, Input),
    /// ND_mix_*: bg·(1−mix) + fg·mix
    Mix { fg: Input, bg: Input, mix: Input },
    /// ND_extract_*: one channel, broadcast
    Extract { input: Input, index: usize },
    /// ND_dot_*, ND_convert_*: pass the value through
    Passthrough(Input),
    /// ND_place2d_vector2 / UsdTransform2d on texture coordinates
    Transform2d { input: Input, scale: [f32; 2], rotation_deg: f32, translation: [f32; 2], pivot: [f32; 2] },
}

/// OpenPBR parameters a network can drive (names = MaterialX/OpenPBR input names).
macro_rules! params {
    ( $( $field:ident : $kind:ident ),* $(,)? ) => {
        #[allow(non_camel_case_types)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Param { $( $field ),* }

        impl Param {
            pub fn from_name(name: &str) -> Option<Param> {
                match name {
                    $( stringify!($field) => Some(Param::$field), )*
                    _ => None,
                }
            }

            pub fn name(self) -> &'static str {
                match self {
                    $( Param::$field => stringify!($field), )*
                }
            }

            pub fn all() -> &'static [Param] {
                &[ $( Param::$field ),* ]
            }

            pub fn apply(self, m: &mut Material, v: Nv) {
                match self {
                    $( Param::$field => params!(@set m, $field, v, $kind), )*
                }
            }
        }
    };
    (@set $m:ident, $field:ident, $v:ident, f) => { $m.$field = $v[0] };
    (@set $m:ident, $field:ident, $v:ident, c) => { $m.$field = [$v[0], $v[1], $v[2]] };
}

params! {
    base_weight: f, base_color: c, base_metalness: f, base_diffuse_roughness: f,
    specular_weight: f, specular_color: c, specular_roughness: f, specular_roughness_anisotropy: f, specular_ior: f,
    transmission_weight: f, transmission_color: c, transmission_depth: f, transmission_scatter: c,
    transmission_scatter_anisotropy: f, transmission_dispersion_scale: f, transmission_dispersion_abbe_number: f,
    subsurface_weight: f, subsurface_color: c, subsurface_radius: f, subsurface_radius_scale: c, subsurface_scatter_anisotropy: f,
    coat_weight: f, coat_color: c, coat_roughness: f, coat_roughness_anisotropy: f, coat_ior: f, coat_darkening: f,
    fuzz_weight: f, fuzz_color: c, fuzz_roughness: f,
    thin_film_weight: f, thin_film_thickness: f, thin_film_ior: f,
    emission_luminance: f, emission_color: c,
    geometry_opacity: f,
}

#[derive(Clone, Debug, Default)]
pub struct ShadingNetwork {
    pub nodes: Vec<Node>,
    /// Parameter ← input bindings, applied in order
    pub bindings: Vec<(Param, Input)>,
}

const MAX_DEPTH: usize = 64;

fn map2(a: Nv, b: Nv, f: impl Fn(f32, f32) -> f32) -> Nv {
    std::array::from_fn(|i| f(a[i], b[i]))
}

impl ShadingNetwork {
    /// One texture driving one parameter (used by the "Texture…" button).
    pub fn single_image(param: Param, texture: Arc<Texture>) -> Self {
        Self {
            nodes: vec![Node::Image {
                texture: Some(texture),
                key: None,
                texcoord: None,
                default: Input::Const([0.0, 0.0, 0.0, 1.0]),
                uaddress: AddressMode::Periodic,
                vaddress: AddressMode::Periodic,
                tiling: [1.0, 1.0],
                offset: [0.0, 0.0],
                scale: [1.0; 4],
                bias: [0.0; 4],
            }],
            bindings: vec![(param, Input::Node(0, Channel::All))],
        }
    }

    pub fn is_empty(&self) -> bool {
        self.bindings.is_empty()
    }

    /// Overwrite the bound parameters of `m` with the network's values at this hit.
    pub fn apply(&self, m: &mut Material, ctx: &EvalContext) {
        for (param, input) in &self.bindings {
            param.apply(m, self.eval_input(input, ctx, 0));
        }
    }

    fn eval_input(&self, input: &Input, ctx: &EvalContext, depth: usize) -> Nv {
        match input {
            Input::Const(v) => *v,
            Input::Node(i, ch) => {
                let v = if depth < MAX_DEPTH { self.eval_node(*i, ctx, depth + 1) } else { [0.0; 4] };
                match ch {
                    Channel::All => v,
                    Channel::R => [v[0]; 4],
                    Channel::G => [v[1]; 4],
                    Channel::B => [v[2]; 4],
                    Channel::A => [v[3]; 4],
                }
            }
        }
    }

    fn eval_node(&self, i: usize, ctx: &EvalContext, depth: usize) -> Nv {
        let Some(node) = self.nodes.get(i) else { return [0.0; 4] };
        let ev = |inp: &Input| self.eval_input(inp, ctx, depth);
        match node {
            Node::Constant(v) => ev(v),
            Node::TexCoord => [ctx.uv[0], ctx.uv[1], 0.0, 0.0],
            Node::Image { texture, texcoord, default, uaddress, vaddress, tiling, offset, scale, bias, .. } => {
                let uv = match texcoord {
                    Some(t) => {
                        let v = ev(t);
                        [v[0], v[1]]
                    }
                    None => ctx.uv,
                };
                let uv = [uv[0] * tiling[0] + offset[0], uv[1] * tiling[1] + offset[1]];
                let footprint = ctx.footprint * tiling[0].abs().max(tiling[1].abs());
                match texture.as_ref().and_then(|t| t.sample(uv, footprint, *uaddress, *vaddress)) {
                    Some(s) => std::array::from_fn(|c| s[c] * scale[c] + bias[c]),
                    None => ev(default),
                }
            }
            Node::Multiply(a, b) => map2(ev(a), ev(b), |x, y| x * y),
            Node::Add(a, b) => map2(ev(a), ev(b), |x, y| x + y),
            Node::Subtract(a, b) => map2(ev(a), ev(b), |x, y| x - y),
            Node::Mix { fg, bg, mix } => {
                let (f, b, t) = (ev(fg), ev(bg), ev(mix)[0]);
                map2(f, b, |x, y| y + (x - y) * t)
            }
            Node::Extract { input, index } => [ev(input)[(*index).min(3)]; 4],
            Node::Passthrough(input) => ev(input),
            Node::Transform2d { input, scale, rotation_deg, translation, pivot } => {
                let v = ev(input);
                let (s, c) = rotation_deg.to_radians().sin_cos();
                let (x, y) = ((v[0] - pivot[0]) * scale[0], (v[1] - pivot[1]) * scale[1]);
                [c * x - s * y + pivot[0] + translation[0], s * x + c * y + pivot[1] + translation[1], v[2], v[3]]
            }
        }
    }

    /// Human-readable binding list for the UI, e.g. "base_color ← wood_diffuse.png (2048×2048)".
    pub fn describe(&self) -> Vec<String> {
        self.bindings
            .iter()
            .map(|(p, input)| {
                let mut textures = Vec::new();
                self.collect_textures(input, &mut textures, 0);
                let src = if textures.is_empty() { "node graph".to_string() } else { textures.join(", ") };
                format!("{} ← {}", p.name(), src)
            })
            .collect()
    }

    fn collect_textures(&self, input: &Input, out: &mut Vec<String>, depth: usize) {
        let Input::Node(i, _) = input else { return };
        if depth > MAX_DEPTH {
            return;
        }
        let Some(node) = self.nodes.get(*i) else { return };
        let d = depth + 1;
        match node {
            Node::Image { texture, key, texcoord, default, .. } => {
                let name = match (texture, key) {
                    (Some(t), _) => t.describe(),
                    (None, Some(k)) => format!("{} (missing)", k.path.rsplit('/').next().unwrap_or(&k.path)),
                    (None, None) => "(no file)".to_string(),
                };
                if !out.contains(&name) {
                    out.push(name);
                }
                if let Some(t) = texcoord {
                    self.collect_textures(t, out, d);
                }
                self.collect_textures(default, out, d);
            }
            Node::Constant(a) | Node::Passthrough(a) | Node::Extract { input: a, .. } | Node::Transform2d { input: a, .. } => {
                self.collect_textures(a, out, d)
            }
            Node::Multiply(a, b) | Node::Add(a, b) | Node::Subtract(a, b) => {
                self.collect_textures(a, out, d);
                self.collect_textures(b, out, d);
            }
            Node::Mix { fg, bg, mix } => {
                self.collect_textures(fg, out, d);
                self.collect_textures(bg, out, d);
                self.collect_textures(mix, out, d);
            }
            Node::TexCoord => {}
        }
    }

    /// Every loaded texture this network uses (for memory accounting).
    pub fn textures(&self) -> impl Iterator<Item = &Arc<Texture>> {
        self.nodes.iter().filter_map(|n| match n {
            Node::Image { texture: Some(t), .. } => Some(t),
            _ => None,
        })
    }

    /// All texture requests in this network (for parallel loading).
    pub fn texture_keys(&self) -> Vec<TextureKey> {
        self.nodes
            .iter()
            .filter_map(|n| match n {
                Node::Image { key: Some(k), texture: None, .. } => Some(k.clone()),
                _ => None,
            })
            .collect()
    }

    /// Attach loaded textures to their image nodes.
    pub fn resolve_textures(&mut self, lookup: impl Fn(&TextureKey) -> Option<Arc<Texture>>) {
        for n in &mut self.nodes {
            if let Node::Image { key: Some(k), texture, .. } = n {
                if texture.is_none() {
                    *texture = lookup(k);
                }
            }
        }
    }
}
