//! `rray-shade`: compiled shading programs and their executor.
//!
//! A [`Program`] is a flat, register-based instruction list produced by a shader
//! compiler (`rray-mtlx` compiles MaterialX / UsdShade graphs into it) and run by
//! the renderer at every hit. Graph work (resolving connections, inlining
//! compound nodes, folding constants, dropping unused nodes) happens once at load,
//! so evaluation is a straight loop over instructions.
//!
//! This crate has no dependencies and knows nothing about MaterialX or the
//! renderer: textures are reached through the [`TextureSampler`] trait, and
//! outputs are identified by name (the renderer maps them to its parameters).
//!
//! Values are `[f32; 4]` registers: floats are broadcast, color3 / vector3 use
//! xyz (w = 1), vector2 uses xy. Consumers take the components they need.
//!
//! A program can also carry a [`Surface`]: a tree of BSDF closures (MaterialX
//! pbrlib lobes combined by layer / mix / add / multiply) whose parameters are
//! program outputs. The renderer runs the program at a hit, then builds the BSDF
//! from the tree using those output values.

pub type V4 = [f32; 4];
pub type Reg = u16;

/// Texture address (wrap) mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Address {
    #[default]
    Periodic,
    Clamp,
    Mirror,
    /// Outside [0, 1] the image node returns its default value
    Constant,
}

impl Address {
    /// MaterialX (`periodic`, `clamp`, `mirror`, `constant`) and UsdUVTexture
    /// (`repeat`, `clamp`, `mirror`, `black`) names.
    pub fn parse(s: &str) -> Address {
        match s {
            "clamp" => Address::Clamp,
            "mirror" => Address::Mirror,
            "constant" | "black" => Address::Constant,
            _ => Address::Periodic,
        }
    }
}

/// A texture the program samples; the renderer loads and binds it by index.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TextureSlot {
    pub file: String,
    /// Decode 8/16-bit data as sRGB (float images are always linear)
    pub srgb: bool,
    pub uaddress: Address,
    pub vaddress: Address,
}

/// Per-hit data a program can read.
#[derive(Clone, Copy, Debug, Default)]
pub struct Context {
    /// Primary texture coordinates
    pub uv: [f32; 2],
    /// Ray-cone width at the hit in UV units (texture mip selection)
    pub footprint: f32,
}

/// Texture access, implemented by the renderer.
pub trait TextureSampler {
    /// Sample texture `slot`; `None` if it isn't loaded or `uv` falls outside a
    /// constant-address texture (the image node then returns its default).
    fn sample(&self, slot: u32, uv: [f32; 2], footprint: f32) -> Option<V4>;
}

/// One instruction. Operands are registers; constants live in registers too.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Op {
    /// dst = (u, v, 0, 0)
    TexCoord { dst: Reg },
    Add { dst: Reg, a: Reg, b: Reg },
    Sub { dst: Reg, a: Reg, b: Reg },
    Mul { dst: Reg, a: Reg, b: Reg },
    Div { dst: Reg, a: Reg, b: Reg },
    Min { dst: Reg, a: Reg, b: Reg },
    Max { dst: Reg, a: Reg, b: Reg },
    /// dst = a · b + c
    MulAdd { dst: Reg, a: Reg, b: Reg, c: Reg },
    /// dst = bg + (fg − bg) · t.x
    Mix { dst: Reg, fg: Reg, bg: Reg, t: Reg },
    /// dst = broadcast(src[index])
    Extract { dst: Reg, src: Reg, index: u8 },
    /// 2D affine transform of src.xy: (m0·x + m1·y + m2, m3·x + m4·y + m5); zw kept
    Affine2 { dst: Reg, src: Reg, m: [f32; 6] },
    /// Sample texture `slot` at uv.xy; the footprint is scaled by `footprint_scale`
    /// (UV tiling); `default` is used when the sample is unavailable
    Image { dst: Reg, slot: u32, uv: Reg, footprint_scale: f32, default: Reg },
}

/// Index of a program output (a closure parameter's value at the hit).
pub type Out = u16;

/// Which directions a dielectric or Schlick lobe scatters into.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Scatter {
    /// Reflection only
    #[default]
    R,
    /// Transmission only
    T,
    /// Both, split by Fresnel
    RT,
}

impl Scatter {
    /// MaterialX `scatter_mode`: `R`, `T`, `RT`.
    pub fn parse(s: &str) -> Scatter {
        match s {
            "T" => Scatter::T,
            "RT" => Scatter::RT,
            _ => Scatter::R,
        }
    }
}

/// A BSDF closure tree (MaterialX pbrlib). Every parameter is a program output.
/// Colors are color3 (xyz), roughness pairs are GGX α along tangent / bitangent
/// (xy), scalars use x.
#[derive(Clone, Debug, PartialEq)]
pub enum Closure {
    /// `oren_nayar_diffuse_bsdf` / `burley_diffuse_bsdf`
    Diffuse { weight: Out, color: Out, roughness: Out },
    /// `dielectric_bsdf`
    Dielectric { weight: Out, tint: Out, ior: Out, roughness: Out, scatter: Scatter, film_thickness: Out, film_ior: Out },
    /// `conductor_bsdf` (complex IOR)
    Conductor { weight: Out, ior: Out, extinction: Out, roughness: Out, film_thickness: Out, film_ior: Out },
    /// `generalized_schlick_bsdf`
    Schlick { weight: Out, color0: Out, color90: Out, exponent: Out, roughness: Out, scatter: Scatter },
    /// `sheen_bsdf`
    Sheen { weight: Out, color: Out, roughness: Out },
    /// `translucent_bsdf`
    Translucent { weight: Out, color: Out },
    /// `subsurface_bsdf` (rendered as diffuse for now)
    Subsurface { weight: Out, color: Out },
    /// `layer`: base attenuated by what the top reflects
    Layer { top: Box<Closure>, base: Box<Closure> },
    /// `mix`: fg · t + bg · (1 − t)
    Mix { fg: Box<Closure>, bg: Box<Closure>, mix: Out },
    /// `add`
    Add { a: Box<Closure>, b: Box<Closure> },
    /// `multiply` by a float or color3 weight
    Scale { bsdf: Box<Closure>, weight: Out },
}

/// A surface built from closures (MaterialX `surface` / `surface_unlit`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Surface {
    pub bsdf: Option<Closure>,
    /// Emitted radiance (color3)
    pub emission: Option<Out>,
    /// Cutout opacity
    pub opacity: Option<Out>,
}

/// A compiled shading program.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Program {
    /// Registers used (constants + temporaries)
    pub registers: u16,
    /// Constant registers, written before each run
    pub consts: Vec<(Reg, V4)>,
    pub ops: Vec<Op>,
    /// Named results (e.g. OpenPBR parameter names) and the register holding each
    pub outputs: Vec<(String, Reg)>,
    pub textures: Vec<TextureSlot>,
    /// Closure surface whose parameters are outputs, if this is a closure material
    pub surface: Option<Surface>,
}

#[inline]
fn map2(a: V4, b: V4, f: impl Fn(f32, f32) -> f32) -> V4 {
    [f(a[0], b[0]), f(a[1], b[1]), f(a[2], b[2]), f(a[3], b[3])]
}

/// Register file size kept on the stack; larger programs use the heap.
const STACK_REGS: usize = 64;

impl Program {
    pub fn is_empty(&self) -> bool {
        self.outputs.is_empty()
    }

    /// Run the program and report every output as `(output index, value)`.
    pub fn run(&self, ctx: &Context, textures: &dyn TextureSampler, mut out: impl FnMut(usize, V4)) {
        let n = self.registers as usize;
        if n <= STACK_REGS {
            let mut regs = [[0.0f32; 4]; STACK_REGS];
            self.exec(&mut regs[..n.max(1)], ctx, textures);
            for (i, (_, r)) in self.outputs.iter().enumerate() {
                out(i, regs[*r as usize]);
            }
        } else {
            let mut regs = vec![[0.0f32; 4]; n];
            self.exec(&mut regs, ctx, textures);
            for (i, (_, r)) in self.outputs.iter().enumerate() {
                out(i, regs[*r as usize]);
            }
        }
    }

    fn exec(&self, r: &mut [V4], ctx: &Context, textures: &dyn TextureSampler) {
        for &(reg, v) in &self.consts {
            r[reg as usize] = v;
        }
        for op in &self.ops {
            match *op {
                Op::TexCoord { dst } => r[dst as usize] = [ctx.uv[0], ctx.uv[1], 0.0, 0.0],
                Op::Add { dst, a, b } => r[dst as usize] = map2(r[a as usize], r[b as usize], |x, y| x + y),
                Op::Sub { dst, a, b } => r[dst as usize] = map2(r[a as usize], r[b as usize], |x, y| x - y),
                Op::Mul { dst, a, b } => r[dst as usize] = map2(r[a as usize], r[b as usize], |x, y| x * y),
                Op::Div { dst, a, b } => {
                    r[dst as usize] = map2(r[a as usize], r[b as usize], |x, y| if y != 0.0 { x / y } else { 0.0 })
                }
                Op::Min { dst, a, b } => r[dst as usize] = map2(r[a as usize], r[b as usize], f32::min),
                Op::Max { dst, a, b } => r[dst as usize] = map2(r[a as usize], r[b as usize], f32::max),
                Op::MulAdd { dst, a, b, c } => {
                    let (x, y, z) = (r[a as usize], r[b as usize], r[c as usize]);
                    r[dst as usize] = [x[0] * y[0] + z[0], x[1] * y[1] + z[1], x[2] * y[2] + z[2], x[3] * y[3] + z[3]];
                }
                Op::Mix { dst, fg, bg, t } => {
                    let t = r[t as usize][0];
                    r[dst as usize] = map2(r[fg as usize], r[bg as usize], |f, b| b + (f - b) * t);
                }
                Op::Extract { dst, src, index } => r[dst as usize] = [r[src as usize][(index as usize).min(3)]; 4],
                Op::Affine2 { dst, src, m } => {
                    let v = r[src as usize];
                    r[dst as usize] = [m[0] * v[0] + m[1] * v[1] + m[2], m[3] * v[0] + m[4] * v[1] + m[5], v[2], v[3]];
                }
                Op::Image { dst, slot, uv, footprint_scale, default } => {
                    let t = r[uv as usize];
                    r[dst as usize] =
                        textures.sample(slot, [t[0], t[1]], ctx.footprint * footprint_scale).unwrap_or(r[default as usize]);
                }
            }
        }
    }

    /// Texture slots each output depends on (for UI listings).
    pub fn textures_per_output(&self) -> Vec<Vec<u32>> {
        let mut deps: Vec<Vec<u32>> = vec![Vec::new(); self.registers as usize];
        let union = |deps: &Vec<Vec<u32>>, regs: &[Reg]| {
            let mut s: Vec<u32> = regs.iter().flat_map(|r| deps[*r as usize].iter().copied()).collect();
            s.sort_unstable();
            s.dedup();
            s
        };
        for op in &self.ops {
            let (dst, set) = match *op {
                Op::TexCoord { dst } => (dst, Vec::new()),
                Op::Add { dst, a, b }
                | Op::Sub { dst, a, b }
                | Op::Mul { dst, a, b }
                | Op::Div { dst, a, b }
                | Op::Min { dst, a, b }
                | Op::Max { dst, a, b } => (dst, union(&deps, &[a, b])),
                Op::MulAdd { dst, a, b, c } => (dst, union(&deps, &[a, b, c])),
                Op::Mix { dst, fg, bg, t } => (dst, union(&deps, &[fg, bg, t])),
                Op::Extract { dst, src, .. } | Op::Affine2 { dst, src, .. } => (dst, union(&deps, &[src])),
                Op::Image { dst, slot, uv, default, .. } => {
                    let mut s = union(&deps, &[uv, default]);
                    if !s.contains(&slot) {
                        s.push(slot);
                    }
                    (dst, s)
                }
            };
            deps[dst as usize] = set;
        }
        self.outputs.iter().map(|(_, r)| deps[*r as usize].clone()).collect()
    }
}
