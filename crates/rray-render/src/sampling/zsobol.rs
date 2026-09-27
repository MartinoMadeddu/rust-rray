//! Z-ordered, Owen-scrambled Sobol sampling (Ahmed & Wonka 2020, "Screen-space
//! blue-noise diffusion of Monte Carlo sampling error via hierarchical ordering
//! of pixels"), following pbrt-v4's `ZSobolSampler`.
//!
//! The (pixel, sample) pair becomes a Morton index; each base-4 digit of it is
//! permuted with a hash of the higher digits and the dimension, and the result
//! indexes the first two Sobol dimensions, Owen-scrambled per dimension.

use super::mix_bits;

pub struct ZSobol {
    log2_spp: u32,
    n_base4_digits: u32,
    seed: u64,
}

/// All 24 permutations of {0,1,2,3}.
const PERMUTATIONS: [[u8; 4]; 24] = [
    [0, 1, 2, 3], [0, 1, 3, 2], [0, 2, 1, 3], [0, 2, 3, 1], [0, 3, 2, 1], [0, 3, 1, 2],
    [1, 0, 2, 3], [1, 0, 3, 2], [1, 2, 0, 3], [1, 2, 3, 0], [1, 3, 2, 0], [1, 3, 0, 2],
    [2, 1, 0, 3], [2, 1, 3, 0], [2, 0, 1, 3], [2, 0, 3, 1], [2, 3, 0, 1], [2, 3, 1, 0],
    [3, 1, 2, 0], [3, 1, 0, 2], [3, 2, 1, 0], [3, 2, 0, 1], [3, 0, 2, 1], [3, 0, 1, 2],
];

/// Spread the low 32 bits so there's a zero between each (for Morton codes).
fn left_shift2(mut x: u64) -> u64 {
    x &= 0xffff_ffff;
    x = (x ^ (x << 16)) & 0x0000_ffff_0000_ffff;
    x = (x ^ (x << 8)) & 0x00ff_00ff_00ff_00ff;
    x = (x ^ (x << 4)) & 0x0f0f_0f0f_0f0f_0f0f;
    x = (x ^ (x << 2)) & 0x3333_3333_3333_3333;
    x = (x ^ (x << 1)) & 0x5555_5555_5555_5555;
    x
}

fn encode_morton2(x: u32, y: u32) -> u64 {
    (left_shift2(y as u64) << 1) | left_shift2(x as u64)
}

/// Owen scrambling in the fast hash form used by pbrt-v4 (Laine-Karras style).
#[inline]
fn fast_owen(mut v: u32, seed: u32) -> u32 {
    v = v.reverse_bits();
    v ^= v.wrapping_mul(0x3d20_adea);
    v = v.wrapping_add(seed);
    v = v.wrapping_mul((seed >> 16) | 1);
    v ^= v.wrapping_mul(0x0552_6c56);
    v ^= v.wrapping_mul(0x53a2_2864);
    v.reverse_bits()
}

/// First two Sobol dimensions: van der Corput and the Pascal-matrix dimension.
#[inline]
fn sobol(index: u64, dim: u32) -> u32 {
    let mut v = 0u32;
    let mut a = index;
    let mut c = 0x8000_0000u32; // current generator column
    while a != 0 {
        if a & 1 != 0 {
            v ^= c;
        }
        a >>= 1;
        c = if dim == 0 { c >> 1 } else { c ^ (c >> 1) };
    }
    v
}

#[inline]
fn to_unit(v: u32) -> f32 {
    (v as f32 * (1.0 / 4_294_967_296.0)).min(1.0 - f32::EPSILON)
}

impl ZSobol {
    pub fn new(spp: u32, width: usize, height: usize, seed: u64) -> Self {
        let spp = spp.max(1).next_power_of_two();
        let log2_spp = spp.trailing_zeros();
        let res = (width.max(height).max(1) as u32).next_power_of_two();
        let log4_spp = (log2_spp + 1) / 2;
        Self { log2_spp, n_base4_digits: res.trailing_zeros() + log4_spp, seed }
    }

    /// Z index of (pixel, sample).
    pub fn morton_index(&self, x: u32, y: u32, sample: u32) -> u64 {
        (encode_morton2(x, y) << self.log2_spp) | sample as u64
    }

    /// Hierarchically shuffled sample index for a dimension.
    fn sample_index(&self, morton: u64, dimension: u32) -> u64 {
        let pow2 = self.log2_spp & 1 == 1;
        let last_digit = if pow2 { 1 } else { 0 };
        let mut index = 0u64;
        let mut i = self.n_base4_digits as i64 - 1;
        while i >= last_digit {
            let shift = 2 * i as u32 - if pow2 { 1 } else { 0 };
            let digit = ((morton >> shift) & 3) as usize;
            let higher = morton >> (shift + 2);
            let p = ((mix_bits(higher ^ (0x5555_5555u64.wrapping_mul(dimension as u64))) >> 24) % 24) as usize;
            index |= (PERMUTATIONS[p][digit] as u64) << shift;
            i -= 1;
        }
        if pow2 {
            let digit = morton & 1;
            index |= digit ^ (mix_bits((morton >> 1) ^ (0x5555_5555u64.wrapping_mul(dimension as u64))) & 1);
        }
        index
    }

    #[inline]
    fn dim_hash(&self, dimension: u32) -> u64 {
        mix_bits(((dimension as u64) << 32) ^ self.seed)
    }

    pub fn get1(&self, morton: u64, dimension: u32) -> f32 {
        let index = self.sample_index(morton, dimension);
        let h = self.dim_hash(dimension);
        to_unit(fast_owen(sobol(index, 0), h as u32))
    }

    pub fn get2(&self, morton: u64, dimension: u32) -> [f32; 2] {
        let index = self.sample_index(morton, dimension);
        let h = self.dim_hash(dimension);
        [to_unit(fast_owen(sobol(index, 0), h as u32)), to_unit(fast_owen(sobol(index, 1), (h >> 32) as u32))]
    }
}
