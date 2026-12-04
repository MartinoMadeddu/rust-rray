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

pub mod noise;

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
    /// Its colour space, read through the OCIO config when loaded
    /// (`rray_color::config`): a name, empty for Auto (8/16-bit files sRGB,
    /// float files the rendering space), `raw` for data (not converted)
    pub colour: String,
    pub uaddress: Address,
    pub vaddress: Address,
}

/// Per-hit data a program can read. Vectors are world space.
#[derive(Clone, Copy, Debug, Default)]
pub struct Context {
    /// Primary texture coordinates
    pub uv: [f32; 2],
    /// Ray-cone width at the hit in UV units (texture mip selection)
    pub footprint: f32,
    pub position: [f32; 3],
    /// Shading normal (unit, facing the viewer)
    pub normal: [f32; 3],
    /// Unit tangent / bitangent along the texture's u / v directions, orthogonal
    /// to `normal` (the tangent space normal maps are authored in)
    pub tangent: [f32; 3],
    pub bitangent: [f32; 3],
    /// Direction of the incoming ray, toward the surface (MaterialX `viewdirection`)
    pub view: [f32; 3],
    /// Geometric normal, and the smooth interpolated normal before normal maps
    /// (world space, facing the viewer; always filled)
    pub geometric_normal: [f32; 3],
    pub smooth_normal: [f32; 3],
    /// Object-space position, normal and tangent frame (only filled when the
    /// program [`Needs`] them)
    pub position_object: [f32; 3],
    pub normal_object: [f32; 3],
    pub tangent_object: [f32; 3],
    pub bitangent_object: [f32; 3],
    /// Barycentric coordinates in the primitive
    pub barycentric: [f32; 2],
    /// Texture-coordinate derivatives per pixel (ray differentials; isotropic
    /// ray-cone estimate after non-specular bounces)
    pub dudx: f32,
    pub dudy: f32,
    pub dvdx: f32,
    pub dvdy: f32,
    /// World-space position derivatives along u and v (bump mapping)
    pub dpdu: [f32; 3],
    pub dpdv: [f32; 3],
    /// Instance (flag bit cleared), geometry, part and primitive ids
    pub instance_id: u32,
    pub geometry_id: u32,
    pub part_id: u32,
    pub primitive_id: u32,
    /// Curves: along the whole curve (root 0 → tip 1), and a random number
    /// 0–1 per curve, the same every frame
    pub strand_v: f32,
    pub strand_random: f32,
}

/// Which optional hit data a program reads (so the renderer only computes that).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Needs {
    /// Object-space position / normal / tangent frame
    pub object_space: bool,
    pub barycentric: bool,
    pub ids: bool,
}

/// Per-component unary functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unary {
    Abs,
    Floor,
    Ceil,
    Round,
    Sign,
    Fract,
    Sqrt,
    Exp,
    Ln,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
}

impl Unary {
    #[inline]
    pub fn apply(self, x: f32) -> f32 {
        match self {
            Unary::Abs => x.abs(),
            Unary::Floor => x.floor(),
            Unary::Ceil => x.ceil(),
            Unary::Round => x.round(),
            Unary::Sign => {
                if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            }
            Unary::Fract => x - x.floor(),
            Unary::Sqrt => x.max(0.0).sqrt(),
            Unary::Exp => x.exp(),
            // MaterialX guards ln against non-positive input
            Unary::Ln => x.max(1e-12).ln(),
            Unary::Sin => x.sin(),
            Unary::Cos => x.cos(),
            Unary::Tan => x.tan(),
            Unary::Asin => x.clamp(-1.0, 1.0).asin(),
            Unary::Acos => x.clamp(-1.0, 1.0).acos(),
            Unary::Atan => x.atan(),
        }
    }
}

/// Per-component binary functions (beyond the dedicated arithmetic ops).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binary {
    Pow,
    /// Sign-preserving power (MaterialX `safepower`)
    SafePow,
    /// Floored modulo (MaterialX `modulo`)
    Mod,
    Atan2,
}

impl Binary {
    #[inline]
    pub fn apply(self, a: f32, b: f32) -> f32 {
        match self {
            Binary::Pow => a.powf(b),
            Binary::SafePow => a.abs().powf(b).copysign(a),
            Binary::Mod => {
                if b == 0.0 {
                    0.0
                } else {
                    a - b * (a / b).floor()
                }
            }
            // MaterialX atan2(in1, in2) = atan(in1 / in2)
            Binary::Atan2 => a.atan2(b),
        }
    }
}

/// Comparison for conditional nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmp {
    Greater,
    GreaterEq,
    Equal,
}

impl Cmp {
    #[inline]
    pub fn test(self, a: f32, b: f32) -> bool {
        match self {
            Cmp::Greater => a > b,
            Cmp::GreaterEq => a >= b,
            Cmp::Equal => a == b,
        }
    }
}

/// Hit data readable by a program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Geom {
    /// World space
    Position,
    Normal,
    Tangent,
    Bitangent,
    View,
    /// Geometric normal / smooth normal before normal maps (world space)
    GeometricNormal,
    SmoothNormal,
    /// Object space
    PositionObject,
    NormalObject,
    TangentObject,
    BitangentObject,
    /// (bu, bv, 0)
    Barycentric,
    /// Ids, as floats (exact up to 2²⁴)
    InstanceId,
    GeometryId,
    PartId,
    PrimitiveId,
    /// Curves: root 0 → tip 1; a random 0–1 per curve (0 off curves)
    StrandV,
    StrandRandom,
}

/// MaterialX `artistic_ior` (Gulbrandsen 2014): reflectivity and edge colour →
/// complex IOR. Returns (ior, extinction) per channel.
#[inline]
pub fn artistic_ior(reflectivity: f32, edge: f32) -> (f32, f32) {
    let r = reflectivity.clamp(0.0, 0.99);
    let g = edge.clamp(0.0, 1.0);
    let rs = r.sqrt();
    let n_min = (1.0 - r) / (1.0 + r);
    let n_max = (1.0 + rs) / (1.0 - rs);
    let n = n_max + (n_min - n_max) * g;
    let k2 = ((n + 1.0) * (n + 1.0) * r - (n - 1.0) * (n - 1.0)) / (1.0 - r);
    (n, k2.max(0.0).sqrt())
}

/// Tangent-space normal map decode (MaterialX `normalmap`): `texel` in [0, 1]
/// → unit world-space normal in the frame (t, b, n), xy scaled by `scale`.
#[inline]
pub fn normal_map(texel: [f32; 3], scale: f32, t: [f32; 3], b: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    let x = (texel[0] * 2.0 - 1.0) * scale;
    let y = (texel[1] * 2.0 - 1.0) * scale;
    let z = texel[2] * 2.0 - 1.0;
    let v = [t[0] * x + b[0] * y + n[0] * z, t[1] * x + b[1] * y + n[1] * z, t[2] * x + b[2] * y + n[2] * z];
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-8 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        n
    }
}

/// The u and v steps of bump mapping's finite differences: half a pixel's
/// footprint, so the gradient is that of the texture as it is filtered there.
fn bump_steps(ctx: &Context) -> (f32, f32) {
    let du = 0.5 * (ctx.dudx.abs() + ctx.dudy.abs());
    let dv = 0.5 * (ctx.dvdx.abs() + ctx.dvdy.abs());
    let fallback = ctx.footprint.abs() * 0.5;
    let pick = |d: f32| if d.is_finite() && d > 0.0 { d } else { fallback }.clamp(1e-5, 0.05);
    (pick(du), pick(dv))
}

/// The normal of the surface moved by a height field along `n`: with the
/// height's gradient (dh/du, dh/dv) and the surface's (dP/du, dP/dv),
/// N' = normalize(N − ∇h), ∇h the surface gradient of h.
pub fn bump_normal(n: [f32; 3], dpdu: [f32; 3], dpdv: [f32; 3], dhdu: f32, dhdv: f32) -> [f32; 3] {
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let unit = |v: [f32; 3], or: [f32; 3]| {
        let l = dot(v, v).sqrt();
        if l > 1e-12 && l.is_finite() {
            [v[0] / l, v[1] / l, v[2] / l]
        } else {
            or
        }
    };
    // The surface derivatives in N's tangent plane
    let flat = |d: [f32; 3]| {
        let k = dot(d, n);
        [d[0] - n[0] * k, d[1] - n[1] * k, d[2] - n[2] * k]
    };
    let (pu, pv) = (flat(dpdu), flat(dpdv));
    // Surface gradient: ∇h = (dh/du · (Pv × N) + dh/dv · (N × Pu)) / (N · (Pu × Pv))
    let det = dot(n, cross(pu, pv));
    if det.abs() < 1e-20 || !det.is_finite() {
        return n;
    }
    let (ru, rv) = (cross(pv, n), cross(n, pu));
    let g = [
        (dhdu * ru[0] + dhdv * rv[0]) / det,
        (dhdu * ru[1] + dhdv * rv[1]) / det,
        (dhdu * ru[2] + dhdv * rv[2]) / det,
    ];
    unit([n[0] - g[0], n[1] - g[1], n[2] - g[2]], n)
}

/// Texture access, implemented by the renderer.
pub trait TextureSampler {
    /// Sample texture `slot`; `None` if it isn't loaded or `uv` falls outside a
    /// constant-address texture (the image node then returns its default).
    fn sample(&self, slot: u32, uv: [f32; 2], footprint: Footprint) -> Option<V4>;

    /// Value of the program's named primvar `slot` (see [`Program::primvars`])
    /// at the current hit; `None` if the geometry doesn't have it.
    fn primvar(&self, _slot: u32) -> Option<V4> {
        None
    }
}

/// A texture lookup's footprint in UV space: an isotropic width (mip selection
/// when nothing better is known) and the per-pixel UV derivatives `dx` =
/// (∂u/∂x, ∂v/∂x), `dy` = (∂u/∂y, ∂v/∂y), whose two axes allow anisotropic
/// filtering. Zero axes mean "isotropic only".
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Footprint {
    pub width: f32,
    pub dx: [f32; 2],
    pub dy: [f32; 2],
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
    /// dst = f(src) per component
    Unary { dst: Reg, src: Reg, f: Unary },
    /// dst = f(a, b) per component
    Binary { dst: Reg, a: Reg, b: Reg, f: Binary },
    /// dst = clamp(x, lo, hi) per component
    Clamp { dst: Reg, x: Reg, lo: Reg, hi: Reg },
    /// dst = smoothstep(lo, hi, x) per component
    Smoothstep { dst: Reg, x: Reg, lo: Reg, hi: Reg },
    /// dst = broadcast(dot of the first `n` components)
    Dot { dst: Reg, a: Reg, b: Reg, n: u8 },
    /// dst = a.xyz × b.xyz
    Cross { dst: Reg, a: Reg, b: Reg },
    /// dst = first `n` components normalized (others kept)
    Normalize { dst: Reg, src: Reg, n: u8 },
    /// dst = broadcast(length of the first `n` components)
    Length { dst: Reg, src: Reg, n: u8 },
    /// dst = cmp(a.x, b.x) ? t : f
    Select { dst: Reg, a: Reg, b: Reg, cmp: Cmp, t: Reg, f: Reg },
    /// dst = (x.x, y.x, z.x, w.x)
    Combine { dst: Reg, x: Reg, y: Reg, z: Reg, w: Reg },
    /// dst = hit data (xyz, w = 0)
    Geom { dst: Reg, what: Geom },
    /// dst = world normal from tangent-space texel.xyz, scaled by scale.x, in the
    /// frame (tangent, bitangent, normal) registers
    NormalMap { dst: Reg, texel: Reg, scale: Reg, normal: Reg, tangent: Reg, bitangent: Reg },
    /// (dst_ior, dst_ext) = artistic_ior(reflectivity, edge_color) per channel
    ArtisticIor { dst_ior: Reg, dst_ext: Reg, reflectivity: Reg, edge: Reg },
    /// dst = named primvar `slot` at the hit, or `default` if it doesn't exist
    Primvar { dst: Reg, slot: u32, default: Reg },
    /// Bump mapping: the surface moved along `normal` by `height`.x · `scale`.x
    /// (world units), its gradient from the program run again a step along u
    /// and v. `tangent_space` false: dst = the bumped world normal (MaterialX
    /// `bump`); true: dst = the tangent-space normal encoded in [0, 1], for a
    /// `normalmap` (MaterialX `heighttonormal`)
    Bump { dst: Reg, height: Reg, scale: Reg, normal: Reg, tangent_space: bool },
    /// dst = a MaterialX noise at `p` (`noise::eval`); `lacunarity` and
    /// `diminish` read for `fractal3d` only
    Noise { dst: Reg, p: Reg, kind: noise::Noise, vector: bool, octaves: u8, lacunarity: Reg, diminish: Reg },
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
/// (xy), scalars use x. `normal` is the lobe's own world-space shading normal
/// when its `normal` input is connected (e.g. a normal map); `None` = the
/// surface's shading normal.
#[derive(Clone, Debug, PartialEq)]
pub enum Closure {
    /// `oren_nayar_diffuse_bsdf` / `burley_diffuse_bsdf`
    Diffuse { weight: Out, color: Out, roughness: Out, normal: Option<Out> },
    /// `dielectric_bsdf`
    Dielectric { weight: Out, tint: Out, ior: Out, roughness: Out, scatter: Scatter, film_thickness: Out, film_ior: Out, normal: Option<Out> },
    /// `conductor_bsdf` (complex IOR)
    Conductor { weight: Out, ior: Out, extinction: Out, roughness: Out, film_thickness: Out, film_ior: Out, normal: Option<Out> },
    /// `generalized_schlick_bsdf`
    Schlick { weight: Out, color0: Out, color90: Out, exponent: Out, roughness: Out, scatter: Scatter, normal: Option<Out> },
    /// `sheen_bsdf`
    Sheen { weight: Out, color: Out, roughness: Out, normal: Option<Out> },
    /// `translucent_bsdf`
    Translucent { weight: Out, color: Out, normal: Option<Out> },
    /// `chiang_hair_bsdf` (curves): tints R, TT, TRT; roughness per lobe as
    /// (longitudinal variance, azimuthal scale), `chiang_hair_roughness`'s
    ChiangHair {
        weight: Out,
        tint_r: Out,
        tint_tt: Out,
        tint_trt: Out,
        ior: Out,
        roughness_r: Out,
        roughness_tt: Out,
        roughness_trt: Out,
        cuticle_angle: Out,
        absorption: Out,
        /// `rray_hair_bsdf`: the medulla's radius over the fibre's (0 none)
        medulla: Out,
    },
    /// `subsurface_bsdf`: a random walk (or a diffuse lobe, the walk off)
    Subsurface { weight: Out, color: Out, radius: Out, anisotropy: Out, normal: Option<Out> },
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
    /// Names of the primvars `Op::Primvar` reads (indexed by its `slot`)
    pub primvars: Vec<String>,
}

#[inline]
fn map2(a: V4, b: V4, f: impl Fn(f32, f32) -> f32) -> V4 {
    [f(a[0], b[0]), f(a[1], b[1]), f(a[2], b[2]), f(a[3], b[3])]
}

#[inline]
pub fn smoothstep(lo: f32, hi: f32, x: f32) -> f32 {
    if hi <= lo {
        return if x >= hi { 1.0 } else { 0.0 };
    }
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
pub fn normalize_n(v: V4, n: u8) -> V4 {
    let n = (n as usize).clamp(1, 4);
    let l = (0..n).map(|i| v[i] * v[i]).sum::<f32>().sqrt();
    let mut out = v;
    if l > 1e-12 {
        for c in out.iter_mut().take(n) {
            *c /= l;
        }
    }
    out
}

/// Register file size kept on the stack; larger programs use the heap.
const STACK_REGS: usize = 64;

impl Program {
    /// The optional hit data this program reads.
    pub fn needs(&self) -> Needs {
        let mut n = Needs::default();
        for op in &self.ops {
            if let Op::Geom { what, .. } = op {
                match what {
                    Geom::PositionObject | Geom::NormalObject | Geom::TangentObject | Geom::BitangentObject => n.object_space = true,
                    Geom::Barycentric => n.barycentric = true,
                    Geom::InstanceId | Geom::GeometryId | Geom::PartId | Geom::PrimitiveId => n.ids = true,
                    _ => {}
                }
            }
        }
        n
    }

    pub fn is_empty(&self) -> bool {
        self.outputs.is_empty()
    }

    /// Run the program and report every output as `(output index, value)`.
    pub fn run(&self, ctx: &Context, textures: &dyn TextureSampler, mut out: impl FnMut(usize, V4)) {
        let n = self.registers as usize;
        if self.ops.iter().any(|o| matches!(o, Op::Bump { .. })) {
            // Bump: the program a step along u and along v first, for the
            // height's gradient (three runs, only for such materials)
            let (du, dv) = bump_steps(ctx);
            let shifted = |su: f32, sv: f32| {
                let mut c = ctx.clone();
                c.uv = [ctx.uv[0] + su, ctx.uv[1] + sv];
                for k in 0..3 {
                    c.position[k] += ctx.dpdu[k] * su + ctx.dpdv[k] * sv;
                }
                c
            };
            let (cu, cv) = (shifted(du, 0.0), shifted(0.0, dv));
            let mut ru = vec![[0.0f32; 4]; n.max(1)];
            let mut rv = vec![[0.0f32; 4]; n.max(1)];
            self.exec(&mut ru, &cu, textures, None);
            self.exec(&mut rv, &cv, textures, None);
            let mut regs = vec![[0.0f32; 4]; n.max(1)];
            self.exec(&mut regs, ctx, textures, Some((&ru, &rv, du, dv)));
            for (i, (_, r)) in self.outputs.iter().enumerate() {
                out(i, regs[*r as usize]);
            }
        } else if n <= STACK_REGS {
            let mut regs = [[0.0f32; 4]; STACK_REGS];
            self.exec(&mut regs[..n.max(1)], ctx, textures, None);
            for (i, (_, r)) in self.outputs.iter().enumerate() {
                out(i, regs[*r as usize]);
            }
        } else {
            let mut regs = vec![[0.0f32; 4]; n];
            self.exec(&mut regs, ctx, textures, None);
            for (i, (_, r)) in self.outputs.iter().enumerate() {
                out(i, regs[*r as usize]);
            }
        }
    }

    /// `bump`: the registers of the runs a step along u and v, and the steps
    /// (None: a `Bump` op leaves the normal as it is).
    fn exec(&self, r: &mut [V4], ctx: &Context, textures: &dyn TextureSampler, bump: Option<(&[V4], &[V4], f32, f32)>) {
        for &(reg, v) in &self.consts {
            r[reg as usize] = v;
        }
        for op in &self.ops {
            match *op {
                Op::TexCoord { dst } => r[dst as usize] = [ctx.uv[0], ctx.uv[1], 0.0, 0.0],
                Op::Noise { dst, p, kind, vector, octaves, lacunarity, diminish } => {
                    r[dst as usize] = noise::eval(kind, r[p as usize], vector, octaves as u32, r[lacunarity as usize][0], r[diminish as usize][0])
                }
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
                    let s = footprint_scale;
                    let fp = Footprint {
                        width: ctx.footprint * s,
                        dx: [ctx.dudx * s, ctx.dvdx * s],
                        dy: [ctx.dudy * s, ctx.dvdy * s],
                    };
                    r[dst as usize] = textures.sample(slot, [t[0], t[1]], fp).unwrap_or(r[default as usize]);
                }
                Op::Unary { dst, src, f } => r[dst as usize] = r[src as usize].map(|x| f.apply(x)),
                Op::Binary { dst, a, b, f } => r[dst as usize] = map2(r[a as usize], r[b as usize], |x, y| f.apply(x, y)),
                Op::Clamp { dst, x, lo, hi } => {
                    let (x, lo, hi) = (r[x as usize], r[lo as usize], r[hi as usize]);
                    r[dst as usize] = std::array::from_fn(|i| x[i].max(lo[i]).min(hi[i]));
                }
                Op::Smoothstep { dst, x, lo, hi } => {
                    let (x, lo, hi) = (r[x as usize], r[lo as usize], r[hi as usize]);
                    r[dst as usize] = std::array::from_fn(|i| smoothstep(lo[i], hi[i], x[i]));
                }
                Op::Dot { dst, a, b, n } => {
                    let (x, y) = (r[a as usize], r[b as usize]);
                    let d: f32 = (0..(n as usize).min(4)).map(|i| x[i] * y[i]).sum();
                    r[dst as usize] = [d; 4];
                }
                Op::Cross { dst, a, b } => {
                    let (x, y) = (r[a as usize], r[b as usize]);
                    r[dst as usize] = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0], 0.0];
                }
                Op::Normalize { dst, src, n } => r[dst as usize] = normalize_n(r[src as usize], n),
                Op::Length { dst, src, n } => {
                    let v = r[src as usize];
                    let l = (0..(n as usize).min(4)).map(|i| v[i] * v[i]).sum::<f32>().sqrt();
                    r[dst as usize] = [l; 4];
                }
                Op::Select { dst, a, b, cmp, t, f } => {
                    r[dst as usize] = if cmp.test(r[a as usize][0], r[b as usize][0]) { r[t as usize] } else { r[f as usize] };
                }
                Op::Combine { dst, x, y, z, w } => r[dst as usize] = [r[x as usize][0], r[y as usize][0], r[z as usize][0], r[w as usize][0]],
                Op::Geom { dst, what } => {
                    let v = match what {
                        Geom::Position => ctx.position,
                        Geom::Normal => ctx.normal,
                        Geom::Tangent => ctx.tangent,
                        Geom::Bitangent => ctx.bitangent,
                        Geom::View => ctx.view,
                        Geom::GeometricNormal => ctx.geometric_normal,
                        Geom::SmoothNormal => ctx.smooth_normal,
                        Geom::PositionObject => ctx.position_object,
                        Geom::NormalObject => ctx.normal_object,
                        Geom::TangentObject => ctx.tangent_object,
                        Geom::BitangentObject => ctx.bitangent_object,
                        Geom::Barycentric => [ctx.barycentric[0], ctx.barycentric[1], 0.0],
                        Geom::InstanceId => [ctx.instance_id as f32; 3],
                        Geom::GeometryId => [ctx.geometry_id as f32; 3],
                        Geom::PartId => [ctx.part_id as f32; 3],
                        Geom::PrimitiveId => [ctx.primitive_id as f32; 3],
                        Geom::StrandV => [ctx.strand_v; 3],
                        Geom::StrandRandom => [ctx.strand_random; 3],
                    };
                    r[dst as usize] = [v[0], v[1], v[2], 0.0];
                }
                Op::NormalMap { dst, texel, scale, normal, tangent, bitangent } => {
                    let (t, s) = (r[texel as usize], r[scale as usize][0]);
                    let v3 = |q: V4| [q[0], q[1], q[2]];
                    let n = normal_map(v3(t), s, v3(r[tangent as usize]), v3(r[bitangent as usize]), v3(r[normal as usize]));
                    r[dst as usize] = [n[0], n[1], n[2], 0.0];
                }
                Op::Primvar { dst, slot, default } => {
                    r[dst as usize] = textures.primvar(slot).unwrap_or(r[default as usize]);
                }
                Op::Bump { dst, height, scale, normal, tangent_space } => {
                    let nr = r[normal as usize];
                    let n = [nr[0], nr[1], nr[2]];
                    let flat = if tangent_space { [0.5, 0.5, 1.0] } else { n };
                    let v = match bump {
                        None => flat,
                        Some((ru, rv, du, dv)) => {
                            let s = r[scale as usize][0];
                            let h = r[height as usize][0] * s;
                            let dhdu = (ru[height as usize][0] * s - h) / du;
                            let dhdv = (rv[height as usize][0] * s - h) / dv;
                            let b = bump_normal(n, ctx.dpdu, ctx.dpdv, dhdu, dhdv);
                            if tangent_space {
                                // In the frame `normalmap` decodes with, encoded in [0, 1]
                                let d = |a: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
                                [d(ctx.tangent) * 0.5 + 0.5, d(ctx.bitangent) * 0.5 + 0.5, d(n) * 0.5 + 0.5]
                            } else {
                                b
                            }
                        }
                    };
                    r[dst as usize] = [v[0], v[1], v[2], 0.0];
                }
                Op::ArtisticIor { dst_ior, dst_ext, reflectivity, edge } => {
                    let (a, b) = (r[reflectivity as usize], r[edge as usize]);
                    let mut ior = [0.0f32; 4];
                    let mut ext = [0.0f32; 4];
                    for i in 0..3 {
                        let (n, k) = artistic_ior(a[i], b[i]);
                        ior[i] = n;
                        ext[i] = k;
                    }
                    r[dst_ior as usize] = ior;
                    r[dst_ext as usize] = ext;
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
                Op::Noise { dst, p, lacunarity, diminish, .. } => (dst, union(&deps, &[p, lacunarity, diminish])),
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
                Op::Unary { dst, src, .. } | Op::Normalize { dst, src, .. } | Op::Length { dst, src, .. } => (dst, union(&deps, &[src])),
                Op::Binary { dst, a, b, .. } | Op::Dot { dst, a, b, .. } | Op::Cross { dst, a, b } => (dst, union(&deps, &[a, b])),
                Op::Clamp { dst, x, lo, hi } | Op::Smoothstep { dst, x, lo, hi } => (dst, union(&deps, &[x, lo, hi])),
                Op::Select { dst, a, b, t, f, .. } => (dst, union(&deps, &[a, b, t, f])),
                Op::Combine { dst, x, y, z, w } => (dst, union(&deps, &[x, y, z, w])),
                Op::Geom { dst, .. } => (dst, Vec::new()),
                Op::Primvar { dst, default, .. } => (dst, union(&deps, &[default])),
                Op::Bump { dst, height, scale, normal, .. } => (dst, union(&deps, &[height, scale, normal])),
                Op::NormalMap { dst, texel, scale, normal, tangent, bitangent } => {
                    (dst, union(&deps, &[texel, scale, normal, tangent, bitangent]))
                }
                Op::ArtisticIor { dst_ior, dst_ext, reflectivity, edge } => {
                    let s = union(&deps, &[reflectivity, edge]);
                    deps[dst_ext as usize] = s.clone();
                    (dst_ior, s)
                }
            };
            deps[dst as usize] = set;
        }
        self.outputs.iter().map(|(_, r)| deps[*r as usize].clone()).collect()
    }
}
