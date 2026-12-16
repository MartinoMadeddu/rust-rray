//! Volumes: participating media read from VDB grids (smoke, clouds, fog).
//!
//! A medium is a density grid placed in the world, with coefficients per unit
//! of density, per unit of world distance ([`VolumeShading`], as Arnold's
//! `standard_volume`): scattering and absorption, each a colour, and a
//! Henyey-Greenstein phase.
//!
//! - **The grid** is kept as blocks of 8³ voxels ([`BlockGrid`]), only those
//!   holding active values: a lookup is two array reads, from every thread.
//! - **A majorant per block**, the largest density the block's trilinear
//!   lookups can return (its neighbours' voxels included), bounds the density
//!   for tracking: blocks are walked by DDA, empty ones skipped.
//! - **Spectral tracking** samples where a path ray scatters (Kutz et al.
//!   2017: delta tracking whose weights carry colour, no absorption event),
//!   **ratio tracking** gives a shadow ray's transmittance: both unbiased
//!   against the majorant (Novák et al. 2018). Grey, it is delta tracking.

use crate::geom::{P3, V3};
use crate::shading::subsurface::Rng;
use nalgebra::Matrix4;

/// Voxels along a block's side.
const B: i32 = 8;
const BV: usize = (B * B * B) as usize;
/// No block stored there: all zero.
const EMPTY: u32 = u32::MAX;

/// A sparse grid of float voxels in blocks of 8³.
#[derive(Clone, Debug, Default)]
pub struct BlockGrid {
    /// The first block's index (in blocks)
    origin: [i32; 3],
    /// Blocks along each axis
    dims: [i32; 3],
    /// Per block cell: its place in `blocks`, or EMPTY
    index: Vec<u32>,
    blocks: Vec<[f32; BV]>,
    /// Per block cell: the largest value trilinear lookups in it can return
    majorant: Vec<f32>,
}

/// An active value of a grid, as read: one voxel, or a tile of voxels all of
/// one value (inclusive index box).
pub struct GridValue {
    pub min: [i32; 3],
    pub max: [i32; 3],
    pub value: f32,
}

fn div_floor(a: i32, b: i32) -> i32 {
    a.div_euclid(b)
}

impl BlockGrid {
    /// A grid of the active values `values` (voxels and tiles; the rest 0).
    /// Negative values are kept as 0: a density is not negative.
    pub fn new(values: &[GridValue]) -> BlockGrid {
        match BlockGrid::layout(&[values]) {
            Some((origin, dims)) => BlockGrid::with_layout(values, origin, dims),
            None => BlockGrid::default(),
        }
    }

    /// Two grids in one layout (the same blocks, cell for cell): a volume's
    /// density and its emission, walked together.
    pub fn pair(a: &[GridValue], b: &[GridValue]) -> (BlockGrid, BlockGrid) {
        match BlockGrid::layout(&[a, b]) {
            Some((origin, dims)) => (BlockGrid::with_layout(a, origin, dims), BlockGrid::with_layout(b, origin, dims)),
            None => (BlockGrid::default(), BlockGrid::default()),
        }
    }

    /// The blocks covering every positive value of `lists`, with a block of
    /// margin all round (the majorant of a block next to the data covers
    /// lookups reaching into it): first block and count.
    fn layout(lists: &[&[GridValue]]) -> Option<([i32; 3], [i32; 3])> {
        let mut lo = [i32::MAX; 3];
        let mut hi = [i32::MIN; 3];
        for v in lists.iter().flat_map(|l| l.iter()).filter(|v| v.value > 0.0) {
            for i in 0..3 {
                lo[i] = lo[i].min(div_floor(v.min[i], B));
                hi[i] = hi[i].max(div_floor(v.max[i], B));
            }
        }
        (lo[0] <= hi[0]).then(|| ([lo[0] - 1, lo[1] - 1, lo[2] - 1], [hi[0] - lo[0] + 3, hi[1] - lo[1] + 3, hi[2] - lo[2] + 3]))
    }

    fn with_layout(values: &[GridValue], origin: [i32; 3], dims: [i32; 3]) -> BlockGrid {
        let cells = dims.iter().map(|d| *d as usize).product::<usize>();
        let mut g = BlockGrid { origin, dims, index: vec![EMPTY; cells], blocks: vec![], majorant: vec![0.0; cells] };
        for v in values.iter().filter(|v| v.value > 0.0) {
            for z in v.min[2]..=v.max[2] {
                for y in v.min[1]..=v.max[1] {
                    for x in v.min[0]..=v.max[0] {
                        g.set([x, y, z], v.value);
                    }
                }
            }
        }
        // Each block's largest value, then the largest of it and its 26
        // neighbours: trilinear lookups in a block read one voxel past it
        let own: Vec<f32> = g.index.iter().map(|&i| if i == EMPTY { 0.0 } else { g.blocks[i as usize].iter().fold(0.0f32, |m, v| m.max(*v)) }).collect();
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let mut m = 0.0f32;
                    for dz in -1..=1 {
                        for dy in -1..=1 {
                            for dx in -1..=1 {
                                if let Some(c) = g.cell([x + dx, y + dy, z + dz]) {
                                    m = m.max(own[c]);
                                }
                            }
                        }
                    }
                    let c = g.cell([x, y, z]).unwrap();
                    g.majorant[c] = m;
                }
            }
        }
        g
    }

    /// A block cell's place (block coordinates from `origin`).
    fn cell(&self, b: [i32; 3]) -> Option<usize> {
        ((0..3).all(|i| b[i] >= 0 && b[i] < self.dims[i])).then(|| (b[0] + self.dims[0] * (b[1] + self.dims[1] * b[2])) as usize)
    }

    fn set(&mut self, ijk: [i32; 3], v: f32) {
        let b = [div_floor(ijk[0], B) - self.origin[0], div_floor(ijk[1], B) - self.origin[1], div_floor(ijk[2], B) - self.origin[2]];
        let Some(c) = self.cell(b) else { return };
        if self.index[c] == EMPTY {
            self.index[c] = self.blocks.len() as u32;
            self.blocks.push([0.0; BV]);
        }
        let l = ijk.map(|x| x.rem_euclid(B));
        self.blocks[self.index[c] as usize][(l[0] + B * (l[1] + B * l[2])) as usize] = v;
    }

    /// The voxel at `ijk`.
    pub fn get(&self, ijk: [i32; 3]) -> f32 {
        let b = [div_floor(ijk[0], B) - self.origin[0], div_floor(ijk[1], B) - self.origin[1], div_floor(ijk[2], B) - self.origin[2]];
        match self.cell(b).map(|c| self.index[c]) {
            Some(i) if i != EMPTY => {
                let l = ijk.map(|x| x.rem_euclid(B));
                self.blocks[i as usize][(l[0] + B * (l[1] + B * l[2])) as usize]
            }
            _ => 0.0,
        }
    }

    /// Trilinear between voxel centres (voxel `i` centred at index `i`, as
    /// OpenVDB's).
    pub fn sample(&self, p: [f32; 3]) -> f32 {
        let f = p.map(|x| x.floor());
        let i = f.map(|x| x as i32);
        let t = [p[0] - f[0], p[1] - f[1], p[2] - f[2]];
        let mut v = 0.0;
        for k in 0..8 {
            let o = [k & 1, (k >> 1) & 1, (k >> 2) & 1];
            let w = (0..3).map(|a| if o[a] == 1 { t[a] } else { 1.0 - t[a] }).product::<f32>();
            if w > 0.0 {
                v += w * self.get([i[0] + o[0], i[1] + o[1], i[2] + o[2]]);
            }
        }
        v
    }

    /// Stored blocks (memory: 2 KB each).
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// The index box the blocks cover (lookups outside read 0).
    fn index_box(&self) -> ([f32; 3], [f32; 3]) {
        let lo = self.origin.map(|o| (o * B) as f32);
        let hi = [0, 1, 2].map(|i| ((self.origin[i] + self.dims[i]) * B) as f32);
        (lo, hi)
    }
}

/// How a volume shades: coefficients per unit of the density grid, per unit
/// of world distance, its phase, and its approximate multiple scattering.
#[derive(Clone, Debug, PartialEq)]
pub struct VolumeShading {
    /// The density grid's field (`density_channel`)
    pub density_channel: String,
    pub scattering: V3,
    pub absorption: V3,
    pub phase: Phase,
    /// Approximate multiple scattering (Wrenninge et al. 2015): its weight
    /// (0 off) and octaves
    pub multiple_scattering: f32,
    pub octaves: u32,
    pub emission: Emission,
}

/// Two Henyey-Greenstein lobes: `g` forwards, `back` with weight `mix`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Phase {
    pub g: f32,
    pub back: f32,
    pub mix: f32,
}

impl Phase {
    pub fn single(g: f32) -> Phase {
        Phase { g: g.clamp(-0.99, 0.99), back: 0.0, mix: 0.0 }
    }

    /// Its value for the cosine between the ray's direction and the new one
    /// (also its pdf: sampled exactly).
    pub fn eval(&self, cos: f32) -> f32 {
        use crate::shading::subsurface::hg_pdf;
        if self.mix <= 0.0 {
            return hg_pdf(cos, self.g);
        }
        (1.0 - self.mix) * hg_pdf(cos, self.g) + self.mix * hg_pdf(cos, self.back)
    }

    /// A new direction for a ray going along `d`: a lobe picked by its weight.
    pub fn sample(&self, d: &V3, pick: f32, u1: f32, u2: f32) -> V3 {
        let g = if pick < self.mix { self.back } else { self.g };
        crate::shading::subsurface::sample_hg(d, g, u1, u2)
    }

    /// The phase flattened by `c` (an octave of the multiple scattering).
    fn flattened(&self, c: f32) -> Phase {
        Phase { g: self.g * c, back: self.back * c, mix: self.mix }
    }
}

impl Default for VolumeShading {
    /// `standard_volume`'s defaults: extinction 1 (transparent e⁻¹ at depth
    /// 1), half of it scattered (scatter 1 of grey 0.5), isotropic.
    fn default() -> Self {
        VolumeShading::arnold(1.0, "density", 1.0, V3::repeat(0.5), V3::repeat(0.3679), 1.0, 0.0)
    }
}

/// The single-scattering albedo that makes a thick volume end up `colour`
/// after many bounces (Chiang et al. 2016's fit, as Disney's subsurface
/// uses): 0 stays 0, 1 stays 1, 0.5 becomes about 0.89.
pub fn albedo_from_colour(colour: f32) -> f32 {
    let a = colour.clamp(0.0, 0.999);
    let s = 4.09712 + 4.20863 * a - (9.59217 + 41.6808 * a + 17.7126 * a * a).sqrt();
    (1.0 - s * s).clamp(0.0, 1.0)
}

impl VolumeShading {
    /// From Arnold's `standard_volume`, as its documentation has it:
    /// **Transparent** (and its Depth) is the extinction: what is left of
    /// light after Transparent Depth at density 1, so the extinction is
    /// −ln(transparent) / depth, times `density`. **Scatter** × **Scatter
    /// Color** is the albedo: "the ratio of light that is scattered rather
    /// than absorbed". The rest is absorbed.
    pub fn arnold(density: f32, density_channel: &str, scatter: f32, scatter_color: V3, transparent: V3, transparent_depth: f32, anisotropy: f32) -> VolumeShading {
        let extinction = transparent.map(|t| -t.clamp(1e-6, 1.0).ln() / transparent_depth.max(1e-6)) * density.max(0.0);
        let albedo = scatter_color.map(|c| (c * scatter).clamp(0.0, 1.0));
        VolumeShading {
            density_channel: density_channel.to_string(),
            scattering: extinction.component_mul(&albedo),
            absorption: extinction.component_mul(&albedo.map(|a| 1.0 - a)),
            phase: Phase::single(anisotropy),
            multiple_scattering: 0.0,
            octaves: 0,
            emission: Emission::None,
        }
    }

    /// From Rray's own `rray_volume`: `density` the extinction; `color` what
    /// the volume ends up after many bounces (the albedo worked out from it);
    /// `transparency` extra absorption per channel, what light keeps through
    /// one unit at density 1 (white: none); two phase lobes; approximate
    /// multiple scattering.
    #[allow(clippy::too_many_arguments)]
    pub fn rray(density: f32, density_channel: &str, color: V3, transparency: V3, anisotropy: f32, back_anisotropy: f32, back_mix: f32, multiple_scattering: f32, octaves: u32) -> VolumeShading {
        let density = density.max(0.0);
        let albedo = color.map(albedo_from_colour);
        let extra = transparency.map(|t| -t.clamp(1e-6, 1.0).ln());
        VolumeShading {
            density_channel: density_channel.to_string(),
            scattering: albedo * density,
            absorption: (albedo.map(|a| 1.0 - a) + extra) * density,
            phase: Phase { g: anisotropy.clamp(-0.99, 0.99), back: back_anisotropy.clamp(-0.99, 0.99), mix: back_mix.clamp(0.0, 1.0) },
            multiple_scattering: multiple_scattering.max(0.0),
            octaves: octaves.min(16),
            emission: Emission::None,
        }
    }
}

/// Wrenninge et al. 2015's octaves: each one's extinction (a), contribution
/// (b) and phase (c) scaled by these to its power.
pub const OCTAVE_EXTINCTION: f32 = 0.5;
pub const OCTAVE_CONTRIBUTION: f32 = 0.5;
pub const OCTAVE_PHASE: f32 = 0.5;

impl Phase {
    /// Single scattering's phase times `tr`, plus, with approximate multiple
    /// scattering, its octaves: each its transmittance raised to aⁱ (the
    /// extinction scaled), its contribution bⁱ, its phase flattened by cⁱ.
    pub fn with_octaves(&self, cos: f32, tr: &V3, weight: f32, octaves: u32) -> V3 {
        let mut sum = tr * self.eval(cos);
        if weight <= 0.0 {
            return sum;
        }
        let (mut a, mut b, mut c) = (1.0f32, 1.0f32, 1.0f32);
        for _ in 1..=octaves {
            a *= OCTAVE_EXTINCTION;
            b *= OCTAVE_CONTRIBUTION;
            c *= OCTAVE_PHASE;
            sum += tr.map(|t| t.max(0.0).powf(a)) * (weight * b * self.flattened(c).eval(cos));
        }
        sum
    }
}

/// What a volume emits (radiance per unit of world distance, whatever its
/// density: flames show where there is little smoke).
#[derive(Clone, Debug, PartialEq, Default)]
pub enum Emission {
    #[default]
    None,
    /// A grid's value times `color`
    Channel { channel: String, color: V3 },
    /// Blackbody from a temperature grid: Kelvin = value × `scale` ×
    /// `kelvin`. Physical: Planck's law's visible brightness (1 at 1500 K,
    /// rising steeply: a hot core blows out, as real fire); else the colour
    /// alone, its brightness the grid's value × `scale`. Both × `intensity`.
    Blackbody { channel: String, scale: f32, kelvin: f32, intensity: f32, physical: bool },
}

impl Emission {
    /// The grid it reads, if any.
    pub fn channel(&self) -> Option<&str> {
        match self {
            Emission::None => None,
            Emission::Channel { channel, .. } | Emission::Blackbody { channel, .. } => Some(channel),
        }
    }

    /// Its radiance per unit length where the grid reads `v`.
    pub fn at(&self, v: f32) -> V3 {
        match self {
            Emission::None => V3::zeros(),
            Emission::Channel { color, .. } => color * v.max(0.0),
            Emission::Blackbody { scale, kelvin, intensity, physical, .. } => {
                let x = v * scale;
                if x <= 0.0 {
                    return V3::zeros();
                }
                let (colour, brightness) = blackbody(x * kelvin);
                colour * (intensity * if *physical { brightness } else { x })
            }
        }
    }
}

/// Planck's law seen through the CIE 1931 observer (Wyman, Sloan and
/// Shirley 2013's analytic curves), 380–780 nm: linear Rec.709 of unit
/// luminance, and the luminance relative to 1500 K's. Tabulated once, 400 K
/// to 12000 K every 25 K.
pub fn blackbody(kelvin: f32) -> (V3, f32) {
    use std::sync::OnceLock;
    const T0: f32 = 400.0;
    const STEP: f32 = 25.0;
    const N: usize = 465;
    static TABLE: OnceLock<Vec<(V3, f32)>> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        fn g(l: f64, mu: f64, s1: f64, s2: f64) -> f64 {
            let s = if l < mu { s1 } else { s2 };
            (-0.5 * ((l - mu) / s).powi(2)).exp()
        }
        let xyz = |t: f64| {
            let (mut x, mut y, mut z) = (0.0, 0.0, 0.0);
            let mut l: f64 = 380.0;
            while l <= 780.0 {
                let m = l * 1e-9;
                // 2hc²/λ⁵ / (e^(hc/λkT) − 1); its constant factor cancels
                let b = 1.0 / (m.powi(5) * ((1.4387769e-2 / (m * t)).exp() - 1.0));
                x += b * (1.056 * g(l, 599.8, 37.9, 31.0) + 0.362 * g(l, 442.0, 16.0, 26.7) - 0.065 * g(l, 501.1, 20.4, 26.2));
                y += b * (0.821 * g(l, 568.8, 46.9, 40.5) + 0.286 * g(l, 530.9, 16.3, 31.1));
                z += b * (1.217 * g(l, 437.0, 11.8, 36.0) + 0.681 * g(l, 459.0, 26.0, 13.8));
                l += 5.0;
            }
            (x, y, z)
        };
        let reference = xyz(1500.0).1;
        (0..N)
            .map(|i| {
                let (x, y, z) = xyz((T0 + STEP * i as f32) as f64);
                let rgb = V3::new(
                    (3.2404542 * x - 1.5371385 * y - 0.4985314 * z) as f32,
                    (-0.9692660 * x + 1.8760108 * y + 0.0415560 * z) as f32,
                    (0.0556434 * x - 0.2040259 * y + 1.0572252 * z) as f32,
                );
                ((rgb / y.max(1e-30) as f32).map(|c| c.max(0.0)), (y / reference) as f32)
            })
            .collect()
    });
    let f = ((kelvin - T0) / STEP).clamp(0.0, (N - 1) as f32);
    let i = (f as usize).min(N - 2);
    let t = f - i as f32;
    let (a, b) = (table[i], table[i + 1]);
    (a.0 * (1.0 - t) + b.0 * t, a.1 * (1.0 - t) + b.1 * t)
}

/// A medium to render.
#[derive(Clone, Debug)]
pub struct Medium {
    pub name: String,
    pub grid: BlockGrid,
    /// World → the grid's index space
    to_index: Matrix4<f32>,
    /// Its box in world space
    pub bounds: (P3, P3),
    /// Scattering and absorption per unit of the grid
    pub scattering: V3,
    pub absorption: V3,
    /// The largest channel of their sum: majorants are the grid's times it
    extinction_max: f32,
    pub phase: Phase,
    pub multiple_scattering: f32,
    pub octaves: u32,
    /// Its emission grid (in the density grid's layout) and what it emits
    emission: Option<(BlockGrid, Emission)>,
    /// Where it emits, the least majorant: steps about a voxel apart, so
    /// flames with no smoke are gathered too
    emission_rate: f32,
}

impl Medium {
    /// A medium of the grid `grid`, its index space placed in the world by
    /// `index_to_world`, shaded by `shading`.
    pub fn new(name: String, grid: BlockGrid, index_to_world: Matrix4<f64>, shading: &VolumeShading) -> Option<Medium> {
        Medium::emitting(name, grid, None, index_to_world, shading)
    }

    /// With `emission`, a grid in `grid`'s layout ([`BlockGrid::pair`]),
    /// emitting as `shading.emission` says.
    pub fn emitting(name: String, grid: BlockGrid, emission: Option<BlockGrid>, index_to_world: Matrix4<f64>, shading: &VolumeShading) -> Option<Medium> {
        let to_index = index_to_world.try_inverse()?.cast::<f32>();
        let (lo, hi) = grid.index_box();
        let m = index_to_world.cast::<f32>();
        let mut bmin = P3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY);
        let mut bmax = P3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for k in 0..8 {
            let c = P3::new(if k & 1 == 0 { lo[0] } else { hi[0] }, if k & 2 == 0 { lo[1] } else { hi[1] }, if k & 4 == 0 { lo[2] } else { hi[2] });
            let p = m.transform_point(&c);
            bmin = bmin.inf(&p);
            bmax = bmax.sup(&p);
        }
        let extinction_max = (shading.scattering + shading.absorption).max();
        let emission = emission.filter(|e| e.block_count() > 0 && shading.emission != Emission::None).map(|e| (e, shading.emission.clone()));
        // A voxel's length in the world: the shortest of its edges
        let voxel = [0, 1, 2].map(|i| m.fixed_view::<3, 1>(0, i).norm()).into_iter().fold(f32::INFINITY, f32::min);
        let emission_rate = if emission.is_some() { 2.0 / voxel.max(1e-6) } else { 0.0 };
        ((grid.block_count() > 0 && extinction_max > 0.0) || emission.is_some()).then_some(Medium {
            name,
            grid,
            to_index,
            bounds: (bmin, bmax),
            scattering: shading.scattering,
            absorption: shading.absorption,
            extinction_max,
            phase: shading.phase,
            multiple_scattering: shading.multiple_scattering,
            octaves: shading.octaves,
            emission,
            emission_rate,
        })
    }

    /// The world ray's span `[t0, t1]` inside the medium's box, cut to `t_max`.
    fn span(&self, o: &P3, d: &V3, t_max: f32) -> Option<(f32, f32)> {
        let (mut t0, mut t1) = (0.0f32, t_max);
        for i in 0..3 {
            let inv = 1.0 / d[i];
            let (mut a, mut b) = ((self.bounds.0[i] - o[i]) * inv, (self.bounds.1[i] - o[i]) * inv);
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            t0 = t0.max(a);
            t1 = t1.min(b);
        }
        (t0 < t1).then_some((t0, t1))
    }

    /// Walks the blocks the ray crosses in `[t0, t1]` (world distances along
    /// the world ray), giving each one's span and majorant (an extinction,
    /// every channel's below it): `f` returns false to stop.
    fn blocks(&self, o: &P3, d: &V3, t0: f32, t1: f32, mut f: impl FnMut(f32, f32, f32) -> bool) {
        // In index space, the same parameter t: o' + d' t
        let oi = self.to_index.transform_point(o);
        let di = self.to_index.transform_vector(d);
        // Blocks are [8b, 8b + 8) in the lookup position (trilinear reads one
        // voxel beyond: in the majorant)
        let p = oi + di * t0;
        let g = &self.grid;
        let mut b = [0, 1, 2].map(|i| ((p[i] / B as f32).floor() as i32 - g.origin[i]).clamp(-1, g.dims[i]));
        let step = [0, 1, 2].map(|i| if di[i] >= 0.0 { 1 } else { -1 });
        let delta = [0, 1, 2].map(|i| if di[i].abs() > 1e-12 { (B as f32 / di[i]).abs() } else { f32::INFINITY });
        let mut next = [0, 1, 2].map(|i| {
            if di[i].abs() <= 1e-12 {
                return f32::INFINITY;
            }
            let edge = ((b[i] + g.origin[i] + if step[i] > 0 { 1 } else { 0 }) * B) as f32;
            t0 + (edge - p[i]) / di[i]
        });
        let mut t = t0;
        while t < t1 {
            let axis = if next[0] < next[1] { if next[0] < next[2] { 0 } else { 2 } } else if next[1] < next[2] { 1 } else { 2 };
            let end = next[axis].min(t1);
            let mut maj = g.cell(b).map_or(0.0, |c| g.majorant[c]) * self.extinction_max;
            if let Some((e, _)) = &self.emission {
                if e.cell(b).is_some_and(|c| e.majorant[c] > 0.0) {
                    maj = maj.max(self.emission_rate);
                }
            }
            if end > t && !f(t, end, maj) {
                return;
            }
            t = end;
            b[axis] += step[axis];
            next[axis] += delta[axis];
            if b[axis] < -1 || b[axis] > g.dims[axis] {
                return;
            }
        }
    }

    /// The density grid at world point `p`.
    pub fn density(&self, p: &P3) -> f32 {
        let q = self.to_index.transform_point(p);
        self.grid.sample([q.x, q.y, q.z])
    }

    /// Spectral tracking: where along the ray, before `t_max`, a path
    /// scatters in the medium, `throughput` weighted on the way (and at the
    /// scattering, by what it scatters). None: it goes through (or, its
    /// throughput 0, is absorbed).
    /// Emission met on the way is added to `emitted`, weighted by the
    /// throughput there (at every tracking step, over the majorant: unbiased).
    pub fn sample_scattering(&self, o: &P3, d: &V3, t_max: f32, throughput: &mut V3, emitted: &mut V3, rng: &mut Rng) -> Option<f32> {
        let (t0, t1) = self.span(o, d, t_max)?;
        let mut hit = None;
        self.blocks(o, d, t0, t1, |a, b, maj| {
            if maj <= 0.0 {
                return true;
            }
            let mut t = a;
            loop {
                t -= (1.0 - rng.next()).max(1e-12).ln() / maj;
                if t >= b {
                    return true;
                }
                let x = o + d * t;
                let rho = self.density(&x);
                if let Some((e, what)) = &self.emission {
                    let q = self.to_index.transform_point(&x);
                    let le = what.at(e.sample([q.x, q.y, q.z]));
                    if le.max() > 0.0 {
                        *emitted += throughput.component_mul(&le) / maj;
                    }
                }
                let sigma_s = self.scattering * rho;
                let sigma_n = (V3::repeat(maj) - (self.scattering + self.absorption) * rho).map(|x| x.max(0.0));
                let cs = sigma_s.component_mul(throughput).abs().max();
                let cn = sigma_n.component_mul(throughput).abs().max();
                if cs + cn <= 0.0 {
                    *throughput = V3::zeros();
                    return false;
                }
                let ps = cs / (cs + cn);
                if rng.next() < ps {
                    *throughput = throughput.component_mul(&sigma_s) / (maj * ps);
                    hit = Some(t);
                    return false;
                }
                *throughput = throughput.component_mul(&sigma_n) / (maj * (1.0 - ps));
            }
        });
        hit
    }

    /// Ratio tracking: the transmittance along the ray up to `t_max`
    /// (unbiased; roulette once it is small).
    pub fn transmittance(&self, o: &P3, d: &V3, t_max: f32, rng: &mut Rng) -> V3 {
        let Some((t0, t1)) = self.span(o, d, t_max) else { return V3::repeat(1.0) };
        let mut tr = V3::repeat(1.0);
        let extinction = self.scattering + self.absorption;
        self.blocks(o, d, t0, t1, |a, b, maj| {
            if maj <= 0.0 {
                return true;
            }
            let mut t = a;
            loop {
                t -= (1.0 - rng.next()).max(1e-12).ln() / maj;
                if t >= b {
                    return true;
                }
                let rho = self.density(&(o + d * t));
                tr = tr.component_mul(&(V3::repeat(1.0) - extinction * (rho / maj)).map(|x| x.max(0.0)));
                if tr.max() < 0.1 {
                    if rng.next() < 0.5 {
                        tr = V3::zeros();
                        return false;
                    }
                    tr *= 2.0;
                }
            }
        });
        tr
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube(n: i32, v: f32) -> Vec<GridValue> {
        vec![GridValue { min: [0; 3], max: [n - 1; 3], value: v }]
    }

    #[test]
    fn lookups_and_majorants() {
        let g = BlockGrid::new(&cube(20, 2.0));
        assert_eq!(g.get([5, 5, 5]), 2.0);
        assert_eq!(g.get([20, 5, 5]), 0.0);
        assert_eq!(g.get([-1, 0, 0]), 0.0);
        // Half way between the last voxel and the first empty one
        assert!((g.sample([19.5, 5.0, 5.0]) - 1.0).abs() < 1e-6);
        assert!(g.majorant.iter().all(|m| *m == 0.0 || *m == 2.0));
    }

    #[test]
    fn a_slab_transmits_as_beer_lambert() {
        // Density 1 in voxels of 0.1: a box 2 wide, crossed in x. Scatters 1,
        // absorbs red and green less than blue
        let scale = Matrix4::new_scaling(0.1);
        let shading = VolumeShading { density_channel: "density".into(), scattering: V3::repeat(0.5), absorption: V3::new(0.0, 0.25, 1.0), phase: Phase::single(0.0), multiple_scattering: 0.0, octaves: 0, emission: Emission::None };
        let m = Medium::new("slab".into(), BlockGrid::new(&cube(20, 1.0)), scale, &shading).unwrap();
        let o = P3::new(-1.0, 1.0, 1.0);
        let d = V3::new(1.0, 0.0, 0.0);
        let mut rng = Rng::new(7);
        let n = 4000;
        let mean = (0..n).fold(V3::zeros(), |s, _| s + m.transmittance(&o, &d, f32::INFINITY, &mut rng)) / n as f32;
        // Through 2 units: the voxels' centres 0..1.9, and half a voxel's ramp
        // at each side from the trilinear lookups
        let expected = (shading.scattering + shading.absorption).map(|k| (-2.0 * k).exp());
        assert!((mean - expected).abs().max() < 0.02, "{mean:?} vs {expected:?}");
        // Spectral tracking agrees: what crosses without scattering carries
        // the same, per channel
        let through = (0..n).fold(V3::zeros(), |s, _| {
            let mut w = V3::repeat(1.0);
            match m.sample_scattering(&o, &d, f32::INFINITY, &mut w, &mut V3::zeros(), &mut rng) {
                None => s + w,
                Some(_) => s,
            }
        }) / n as f32;
        assert!((through - expected).abs().max() < 0.03, "{through:?} vs {expected:?}");
    }

    #[test]
    fn arnold_defaults() {
        // Extinction 1, half of it scattered
        let s = VolumeShading::default();
        assert!((s.scattering - V3::repeat(0.5)).abs().max() < 1e-3, "{s:?}");
        assert!((s.absorption - V3::repeat(0.5)).abs().max() < 1e-3, "{s:?}");
        // Scatter colour white: nothing absorbed
        let white = VolumeShading::arnold(2.0, "density", 1.0, V3::repeat(1.0), V3::repeat(0.3679), 1.0, 0.0);
        assert!((white.scattering - V3::repeat(2.0)).abs().max() < 1e-3 && white.absorption.max() < 1e-6, "{white:?}");
    }

    /// A thick volume of the albedo worked out from a colour ends up that
    /// colour: light sent into a half-space of it, isotropic, comes back out
    /// in about that share (a random walk).
    #[test]
    fn colour_comes_back_after_many_bounces() {
        assert!(albedo_from_colour(0.0) < 1e-4);
        assert!(albedo_from_colour(0.999) > 0.99);
        let mut rng = Rng::new(3);
        for colour in [0.2f32, 0.5, 0.8] {
            let albedo = albedo_from_colour(colour);
            let n = 20000;
            let mut out = 0.0f32;
            for _ in 0..n {
                // Light falling evenly on it (cosine-weighted), extinction 1
                let mut z = 0.0f32;
                let mut dz = -(rng.next()).sqrt();
                let mut w = 1.0f32;
                loop {
                    z += dz * -(1.0 - rng.next()).max(1e-12).ln();
                    if z > 0.0 {
                        out += w;
                        break;
                    }
                    w *= albedo;
                    if w < 1e-3 {
                        break;
                    }
                    dz = 1.0 - 2.0 * rng.next();
                }
            }
            let got = out / n as f32;
            assert!((got - colour).abs() < 0.06, "colour {colour}: albedo {albedo} gives {got}");
        }
    }

    #[test]
    fn two_lobes_integrate_to_one_and_sample_as_they_weigh() {
        let p = Phase { g: 0.7, back: -0.4, mix: 0.3 };
        // ∫ p dω over the sphere: 2π ∫ p(cos) dcos
        let n = 20000;
        let sum: f32 = (0..n).map(|i| p.eval(-1.0 + 2.0 * (i as f32 + 0.5) / n as f32)).sum::<f32>() * 2.0 / n as f32 * 2.0 * std::f32::consts::PI;
        assert!((sum - 1.0).abs() < 1e-2, "{sum}");
        let mut rng = Rng::new(9);
        let d = V3::new(0.0, 0.0, 1.0);
        let back = (0..n).filter(|_| p.sample(&d, rng.next(), rng.next(), rng.next()).z < 0.0).count() as f32 / n as f32;
        // What lies behind: ∫ from −1 to 0
        let expect: f32 = (0..n).map(|i| p.eval(-1.0 + (i as f32 + 0.5) / n as f32)).sum::<f32>() / n as f32 * 2.0 * std::f32::consts::PI;
        assert!((back - expect).abs() < 0.02, "{back} vs {expect}");
    }

    #[test]
    fn blackbody_colours_and_brightness() {
        let (warm, b1500) = blackbody(1500.0);
        assert!((b1500 - 1.0).abs() < 1e-3);
        assert!(warm.x > warm.y && warm.y > warm.z, "fire is red to yellow: {warm:?}");
        let (white, _) = blackbody(6500.0);
        assert!((white.x - white.z).abs() < 0.15, "6500 K about white: {white:?}");
        // Brighter, steeply, as it gets hotter
        assert!(blackbody(3000.0).1 > 50.0 * blackbody(1500.0).1);
        assert!(blackbody(1000.0).1 < 0.05);
    }

    /// A glowing slab with no density: what a ray gathers through it is the
    /// emission's integral (2 units at 0.5 per unit: 1).
    #[test]
    fn emission_is_gathered_without_density() {
        let scale = Matrix4::new_scaling(0.1);
        let shading = VolumeShading { emission: Emission::Channel { channel: "heat".into(), color: V3::repeat(0.5) }, ..VolumeShading::default() };
        let (density, heat) = BlockGrid::pair(&[], &cube(20, 1.0));
        let m = Medium::emitting("glow".into(), density, Some(heat), scale, &shading).unwrap();
        let o = P3::new(-1.0, 1.0, 1.0);
        let d = V3::new(1.0, 0.0, 0.0);
        let mut rng = Rng::new(5);
        let n = 2000;
        let mut sum = V3::zeros();
        for _ in 0..n {
            let mut w = V3::repeat(1.0);
            let mut e = V3::zeros();
            assert!(m.sample_scattering(&o, &d, f32::INFINITY, &mut w, &mut e, &mut rng).is_none());
            sum += e;
        }
        let mean = sum / n as f32;
        assert!((mean.x - 1.0).abs() < 0.03, "{mean:?}");
    }
}
