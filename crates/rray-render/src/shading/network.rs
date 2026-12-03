//! Shading networks: compiled shader graphs bound to material parameters.
//!
//! A [`ShadingNetwork`] wraps an [`rray_shade::Program`] (compiled from a
//! MaterialX / UsdShade graph by `rray-mtlx`) whose named outputs are OpenPBR
//! parameter names. At each hit, [`ShadingNetwork::apply`] runs the program
//! and overwrites those parameters of the material's constant values, after
//! which the BSDF is prepared as usual. Textures are loaded by the renderer and
//! bound to the program's texture slots.

use std::sync::Arc;

use rray_shade::{Address, Context, Needs, Op, Program, Surface, TextureSampler, TextureSlot};

use super::{Material, ShadingPoint};
use crate::texturing::{AddressMode, Texture, TextureKey};

pub type Nv = [f32; 4];

/// The program's view of a shading point. Optional data (object space,
/// barycentrics, ids) is only computed when the program `needs` it.
fn program_context(sp: &ShadingPoint, needs: Needs) -> Context {
    let v = |x: &crate::geom::V3| [x.x, x.y, x.z];
    let mut c = Context {
        uv: sp.uv,
        footprint: sp.uv_footprint,
        position: [sp.P.x, sp.P.y, sp.P.z],
        normal: v(&sp.N),
        tangent: v(&sp.tangent),
        bitangent: v(&sp.bitangent),
        view: v(&sp.Rd),
        geometric_normal: v(&sp.Ng),
        smooth_normal: v(&sp.Ns),
        dudx: sp.dudx,
        dudy: sp.dudy,
        dvdx: sp.dvdx,
        dvdy: sp.dvdy,
        dpdu: v(&sp.dPdu),
        dpdv: v(&sp.dPdv),
        ..Context::default()
    };
    if sp.strand != u32::MAX {
        c.strand_v = sp.strand_v;
        c.strand_random = strand_random(sp.strand, sp.geometry);
    }
    if needs.object_space {
        let w2o = &sp.world_to_object;
        // Normals go back through the inverse-transpose: (object→world)ᵀ
        let n_o = (sp.object_to_world.m.transpose() * sp.N).try_normalize(1e-12).unwrap_or(sp.N);
        let t_o = w2o.vector(&sp.tangent).try_normalize(1e-12).unwrap_or(sp.tangent);
        let b_o = w2o.vector(&sp.bitangent).try_normalize(1e-12).unwrap_or(sp.bitangent);
        c.position_object = [sp.Po.x, sp.Po.y, sp.Po.z];
        c.normal_object = v(&n_o);
        c.tangent_object = v(&t_o);
        c.bitangent_object = v(&b_o);
    }
    if needs.barycentric {
        c.barycentric = [sp.bu, sp.bv];
    }
    if needs.ids {
        c.instance_id = sp.instance & !crate::geom::INSTANCED;
        c.geometry_id = sp.geometry;
        c.part_id = sp.part;
        c.primitive_id = sp.primitive;
    }
    c
}

/// A random number 0–1 for curve `strand` of geometry `geometry`: the same
/// every frame while the curves keep their order.
pub fn strand_random(strand: u32, geometry: u32) -> f32 {
    // PCG hash (Jarzynski & Olano 2020)
    let mut x = strand.wrapping_mul(747_796_405).wrapping_add(geometry.wrapping_mul(2_891_336_453)).wrapping_add(1);
    x = ((x >> ((x >> 28) + 4)) ^ x).wrapping_mul(277_803_737);
    x = (x >> 22) ^ x;
    (x >> 8) as f32 / (1u32 << 24) as f32
}

/// Output name that overrides the shading normal (OpenPBR `geometry_normal`).
pub const NORMAL_OUTPUT: &str = "geometry_normal";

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
    pub program: Program,
    /// Parameter driven by each program output (outputs with unknown names: `None`)
    params: Vec<Option<Param>>,
    /// Loaded texture per program texture slot
    textures: Vec<Option<Arc<Texture>>>,
    /// Output index driving the shading normal (normal maps), if any
    normal_out: Option<usize>,
    /// Optional hit data the program reads
    needs: Needs,
}

fn address(a: Address) -> AddressMode {
    match a {
        Address::Periodic => AddressMode::Periodic,
        Address::Clamp => AddressMode::Clamp,
        Address::Mirror => AddressMode::Mirror,
        Address::Constant => AddressMode::Constant,
    }
}

/// Binds a network's loaded textures to its program's texture slots.
/// Looks up a named primvar at the current hit.
pub type PrimvarLookup<'a> = &'a dyn Fn(&str) -> Option<[f32; 4]>;

struct Slots<'a> {
    slots: &'a [TextureSlot],
    textures: &'a [Option<Arc<Texture>>],
    primvar_names: &'a [String],
    primvars: PrimvarLookup<'a>,
}

impl TextureSampler for Slots<'_> {
    #[inline]
    fn sample(&self, slot: u32, uv: [f32; 2], fp: rray_shade::Footprint) -> Option<Nv> {
        let (s, t) = (self.slots.get(slot as usize)?, self.textures.get(slot as usize)?.as_ref()?);
        t.sample_footprint(uv, fp.width, fp.dx, fp.dy, address(s.uaddress), address(s.vaddress))
    }

    fn primvar(&self, slot: u32) -> Option<Nv> {
        (self.primvars)(self.primvar_names.get(slot as usize)?)
    }
}

impl ShadingNetwork {
    /// Wrap a compiled program; outputs are matched to parameters by name.
    pub fn from_program(program: Program) -> Self {
        let params = program.outputs.iter().map(|(n, _)| Param::from_name(n)).collect();
        let textures = vec![None; program.textures.len()];
        let normal_out = if program.surface.is_none() { program.outputs.iter().position(|(n, _)| n == NORMAL_OUTPUT) } else { None };
        let needs = program.needs();
        Self { program, params, textures, normal_out, needs }
    }

    /// One texture driving one parameter (used by the "Texture…" button).
    pub fn single_image(param: Param, texture: Arc<Texture>) -> Self {
        let program = Program {
            registers: 3,
            consts: vec![(1, [0.0, 0.0, 0.0, 1.0])],
            ops: vec![Op::TexCoord { dst: 0 }, Op::Image { dst: 2, slot: 0, uv: 0, footprint_scale: 1.0, default: 1 }],
            outputs: vec![(param.name().to_string(), 2)],
            textures: vec![TextureSlot {
                file: texture.name.clone(),
                colour: String::new(),
                uaddress: Address::Periodic,
                vaddress: Address::Periodic,
            }],
            surface: None,
            primvars: Vec::new(),
        };
        Self { params: vec![Some(param)], textures: vec![Some(texture)], program, normal_out: None, needs: Needs::default() }
    }

    pub fn is_empty(&self) -> bool {
        !self.params.iter().any(Option::is_some) && self.program.surface.is_none() && self.normal_out.is_none()
    }

    /// Whether a closure surface's opacity can be below 1 somewhere: its opacity
    /// output is computed (e.g. textured) or a constant below 1. Closure surfaces
    /// always have an opacity output, constant 1 when unauthored.
    pub fn closure_opacity_varies(&self) -> bool {
        let Some(o) = self.program.surface.as_ref().and_then(|s| s.opacity) else { return false };
        let Some((_, reg)) = self.program.outputs.get(o as usize) else { return false };
        match self.program.consts.iter().find(|(r, _)| r == reg) {
            Some((_, v)) => v[0] < 1.0,
            None => true,
        }
    }

    /// The closure surface (MaterialX pbrlib BSDF tree), if this is a closure material.
    pub fn surface(&self) -> Option<&Surface> {
        self.program.surface.as_ref()
    }

    /// Run the program and return every output value (a closure material's
    /// parameters at this hit).
    pub fn run_outputs(&self, sp: &ShadingPoint, primvars: PrimvarLookup) -> Vec<Nv> {
        let slots = Slots { slots: &self.program.textures, textures: &self.textures, primvar_names: &self.program.primvars, primvars };
        let mut outs = vec![[0.0f32; 4]; self.program.outputs.len()];
        self.program.run(&program_context(sp, self.needs), &slots, |i, v| {
            if let Some(o) = outs.get_mut(i) {
                *o = v;
            }
        });
        outs
    }

    /// Run the program at a point given as its context (not a hit: a mesh's
    /// vertex, for displacement) and return every output value.
    pub fn run_context(&self, ctx: &rray_shade::Context, primvars: PrimvarLookup) -> Vec<Nv> {
        let slots = Slots { slots: &self.program.textures, textures: &self.textures, primvar_names: &self.program.primvars, primvars };
        let mut outs = vec![[0.0f32; 4]; self.program.outputs.len()];
        self.program.run(ctx, &slots, |i, v| {
            if let Some(o) = outs.get_mut(i) {
                *o = v;
            }
        });
        outs
    }

    /// Overwrite the bound parameters of `m` with the network's values at this hit.
    /// Returns the shading normal the network computes (normal map), if it drives one.
    /// `primvars` looks up named primvars at this hit.
    pub fn apply(&self, m: &mut Material, sp: &ShadingPoint, primvars: PrimvarLookup) -> Option<[f32; 3]> {
        let slots = Slots { slots: &self.program.textures, textures: &self.textures, primvar_names: &self.program.primvars, primvars };
        let (params, normal_out) = (&self.params, self.normal_out);
        let mut normal = None;
        self.program.run(&program_context(sp, self.needs), &slots, |i, v| {
            if let Some(Some(p)) = params.get(i) {
                p.apply(m, v);
            }
            if Some(i) == normal_out {
                normal = Some([v[0], v[1], v[2]]);
            }
        });
        normal
    }

    /// Parameters this network drives.
    pub fn bound_params(&self) -> impl Iterator<Item = Param> + '_ {
        self.params.iter().flatten().copied()
    }

    /// Human-readable binding list for the UI, e.g. "base_color ← wood_diffuse.png (2048×2048)".
    pub fn describe(&self) -> Vec<String> {
        let deps = self.program.textures_per_output();
        self.params
            .iter()
            .zip(deps)
            .filter_map(|(p, slots)| {
                let p = (*p)?;
                let names: Vec<String> = slots
                    .iter()
                    .map(|&s| match (self.textures.get(s as usize).and_then(Option::as_ref), self.program.textures.get(s as usize)) {
                        (Some(t), _) => t.describe(),
                        (None, Some(slot)) => format!("{} (missing)", slot.file.rsplit('/').next().unwrap_or(&slot.file)),
                        (None, None) => "(no file)".to_string(),
                    })
                    .collect();
                let src = if names.is_empty() { "node graph".to_string() } else { names.join(", ") };
                Some(format!("{} ← {}", p.name(), src))
            })
            .collect()
    }

    /// Every loaded texture this network uses (for memory accounting).
    pub fn textures(&self) -> impl Iterator<Item = &Arc<Texture>> {
        self.textures.iter().flatten()
    }

    /// Texture requests not loaded yet (for parallel loading).
    pub fn texture_keys(&self) -> Vec<TextureKey> {
        self.program
            .textures
            .iter()
            .zip(&self.textures)
            .filter(|(_, t)| t.is_none())
            .map(|(s, _)| TextureKey { path: s.file.clone(), colour: s.colour.clone() })
            .collect()
    }

    /// Attach loaded textures to their slots.
    pub fn resolve_textures(&mut self, lookup: impl Fn(&TextureKey) -> Option<Arc<Texture>>) {
        for (s, t) in self.program.textures.iter().zip(self.textures.iter_mut()) {
            if t.is_none() {
                *t = lookup(&TextureKey { path: s.file.clone(), colour: s.colour.clone() });
            }
        }
    }
}
