//! Sample generation (MoonRay keeps its samplers under `pbr`).
//!
//! Every random decision in a path draws from a **fixed dimension**, so the
//! sequence a pixel sample sees never shifts with branching:
//!
//! * dimensions 0–1: camera jitter
//! * then a block of [`STRIDE`] dimensions per bounce, laid out by [`dim`]
//!
//! Samplers:
//! * [`SamplerKind::Random`]: stateless hash per (pixel, sample, dimension); the baseline
//! * [`SamplerKind::ZSobol`]: Z sampling (Ahmed & Wonka 2020) as in pbrt-v4's
//!   `ZSobolSampler`: Morton-ordered pixels with per-digit random permutations
//!   (hierarchical shuffling) indexing an Owen-scrambled Sobol sequence. Lower
//!   error, spread as blue-noise-like grain across the image. Each 2D pair is
//!   padded independently.
//! * [`SamplerKind::ZSobol4D`]: the same Z ordering, but the decisions of one
//!   bounce (lobe choice, 2D direction, refraction choice) and of one light
//!   sample (light pick, 2D position) come from one **4D** Owen-scrambled Sobol
//!   point, so they're stratified jointly instead of combined at random.
//!
//! Progressive rendering later only needs to call [`PathSampler::new`] with
//! increasing sample indices; Z++ temporal ordering plugs into the Z index.

mod zsobol;

pub use zsobol::ZSobol;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SamplerKind {
    Random,
    ZSobol,
    ZSobol4D,
}

impl SamplerKind {
    pub fn label(self) -> &'static str {
        match self {
            SamplerKind::Random => "Random",
            SamplerKind::ZSobol => "Z-Sobol",
            SamplerKind::ZSobol4D => "Z-Sobol 4D",
        }
    }
}

/// Dimensions reserved per bounce.
pub const STRIDE: u32 = 256;
/// Dimensions before the first bounce (camera jitter).
const CAMERA_DIMS: u32 = 2;
/// The shutter-time dimension (motion blur): far beyond every bounce block, so
/// drawing it moves no other dimension and static renders stay bit-identical
const TIME_DIM: u32 = 0xFFFF_FF00;
/// The lens dimensions (depth of field, 2D), likewise apart
const LENS_DIM: u32 = 0xFFFF_FF02;

/// Offsets within a bounce's block.
pub mod dim {
    /// OpenPBR lobe selection (1D)
    pub const LOBE: u32 = 0;
    /// BSDF direction (2D)
    pub const BSDF: u32 = 1;
    /// Reflect / refract choice (1D)
    pub const REFRACT: u32 = 3;
    /// Dispersion channel (1D)
    pub const CHANNEL: u32 = 4;
    /// Opacity cutout (1D)
    pub const CUTOUT: u32 = 5;
    /// Russian roulette (1D)
    pub const RR: u32 = 6;
    /// Sun / distant-light cone (2D)
    pub const SUN: u32 = 7;
    /// Subsurface: walk or the rest of the BSDF (1D)
    pub const SSS: u32 = 9;
    /// Subsurface walk's first steps: the way in (2D), the channel (1D),
    /// the distance (1D), the first turn (2D)
    pub const SSS_IN: u32 = 10;
    pub const SSS_CHANNEL: u32 = 12;
    pub const SSS_STEP: u32 = 13;
    pub const SSS_TURN: u32 = 14;
    /// Environment light samples: 2D each, `ENV + 2k`
    pub const ENV: u32 = 16;
    /// Local-light samples: selection 1D + position 2D each, `LIGHTS + 3k` (up to 32)
    pub const LIGHTS: u32 = 64;
    /// Distant lights: cone 2D each, `DISTANT + 2k`
    pub const DISTANT: u32 = 160;
}

/// Sampler state shared by a whole render (resolution / spp dependent).
pub struct SamplerSetup {
    pub kind: SamplerKind,
    zsobol: ZSobol,
    seed: u64,
}

impl SamplerSetup {
    pub fn new(kind: SamplerKind, spp: u32, width: usize, height: usize, seed: u64) -> Self {
        Self { kind, zsobol: ZSobol::new(spp, width, height, seed), seed }
    }
}

/// The sampler for one pixel sample (one camera path).
pub struct PathSampler<'a> {
    setup: &'a SamplerSetup,
    x: u32,
    y: u32,
    index: u32,
    /// Z index of (pixel, sample), computed once
    morton: u64,
    bounce: u32,
}

impl<'a> PathSampler<'a> {
    pub fn new(setup: &'a SamplerSetup, x: u32, y: u32, index: u32) -> Self {
        let morton = setup.zsobol.morton_index(x, y, index);
        Self { setup, x, y, index, morton, bounce: 0 }
    }

    /// Select the dimension block of path vertex `bounce` (0 = camera hit).
    #[inline]
    pub fn set_bounce(&mut self, bounce: u32) {
        self.bounce = bounce;
    }

    #[inline]
    fn dimension(&self, slot: u32) -> u32 {
        CAMERA_DIMS + self.bounce * STRIDE + slot
    }

    /// Camera jitter (dimensions 0–1).
    pub fn camera(&mut self) -> [f32; 2] {
        self.get_abs2(0)
    }

    /// The path's time within the shutter, in [0, 1) (motion blur only).
    pub fn time(&mut self) -> f32 {
        match self.setup.kind {
            SamplerKind::Random => hash_f32(self.setup.seed, self.x, self.y, self.index, TIME_DIM),
            SamplerKind::ZSobol | SamplerKind::ZSobol4D => self.setup.zsobol.get1(self.morton, TIME_DIM),
        }
    }

    /// The point on the lens, in [0, 1)² (depth of field only).
    pub fn lens(&mut self) -> [f32; 2] {
        self.get_abs2(LENS_DIM)
    }

    #[inline]
    pub fn get1(&mut self, slot: u32) -> f32 {
        let d = self.dimension(slot);
        match self.setup.kind {
            SamplerKind::Random => hash_f32(self.setup.seed, self.x, self.y, self.index, d),
            SamplerKind::ZSobol | SamplerKind::ZSobol4D => self.setup.zsobol.get1(self.morton, d),
        }
    }

    /// The numbers for one BSDF sample: [lobe choice, direction u, direction v,
    /// refraction choice]. Z-Sobol 4D draws them as one jointly stratified 4D
    /// point (direction in its best 2D projection); the other samplers use the
    /// same separate dimensions as always.
    #[inline]
    pub fn bsdf_sample(&mut self) -> [f32; 4] {
        match self.setup.kind {
            SamplerKind::ZSobol4D => {
                let g = self.setup.zsobol.get4(self.morton, self.dimension(dim::BSDF));
                [g[2], g[0], g[1], g[3]]
            }
            _ => {
                let [u1, u2] = self.get2(dim::BSDF);
                [self.get1(dim::LOBE), u1, u2, self.get1(dim::REFRACT)]
            }
        }
    }

    /// The numbers for light sample `k`: (light pick, position on the light).
    #[inline]
    pub fn light_sample(&mut self, k: u32) -> (f32, [f32; 2]) {
        match self.setup.kind {
            SamplerKind::ZSobol4D => {
                let g = self.setup.zsobol.get4(self.morton, self.dimension(dim::LIGHTS + 3 * k));
                (g[2], [g[0], g[1]])
            }
            _ => (self.get1(dim::LIGHTS + 3 * k), self.get2(dim::LIGHTS + 3 * k + 1)),
        }
    }

    #[inline]
    pub fn get2(&mut self, slot: u32) -> [f32; 2] {
        self.get_abs2(self.dimension(slot))
    }

    #[inline]
    fn get_abs2(&self, d: u32) -> [f32; 2] {
        match self.setup.kind {
            SamplerKind::Random => [
                hash_f32(self.setup.seed, self.x, self.y, self.index, d),
                hash_f32(self.setup.seed, self.x, self.y, self.index, d + 1),
            ],
            SamplerKind::ZSobol | SamplerKind::ZSobol4D => self.setup.zsobol.get2(self.morton, d),
        }
    }
}

/// 64-bit finalizer (pbrt-v4 MixBits).
#[inline]
pub(crate) fn mix_bits(mut v: u64) -> u64 {
    v ^= v >> 31;
    v = v.wrapping_mul(0x7fb5_d329_728e_a185);
    v ^= v >> 27;
    v = v.wrapping_mul(0x81da_def4_bc2d_d44d);
    v ^= v >> 33;
    v
}

#[inline]
fn hash_f32(seed: u64, x: u32, y: u32, index: u32, d: u32) -> f32 {
    let h = mix_bits(seed ^ mix_bits(((x as u64) << 32 | y as u64) ^ mix_bits((index as u64) << 32 | d as u64)));
    ((h >> 40) as f32) * (1.0 / (1u64 << 24) as f32)
}
