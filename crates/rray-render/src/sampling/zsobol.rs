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

const SOBOL_DIM2: [u32; 32] = [
    0x80000000, 0xc0000000, 0x60000000, 0x90000000, 0xe8000000, 0x5c000000, 0x8e000000, 0xc5000000,
    0x68800000, 0x9cc00000, 0xee600000, 0x55900000, 0x80680000, 0xc09c0000, 0x60ee0000, 0x90550000,
    0xe8808000, 0x5cc0c000, 0x8e606000, 0xc5909000, 0x6868e800, 0x9c9c5c00, 0xeeee8e00, 0x5555c500,
    0x8000e880, 0xc0005cc0, 0x60008e60, 0x9000c590, 0xe8006868, 0x5c009c9c, 0x8e00eeee, 0xc5005555,
];
const SOBOL_DIM3: [u32; 32] = [
    0x80000000, 0xc0000000, 0x20000000, 0x50000000, 0xf8000000, 0x74000000, 0xa2000000, 0x93000000,
    0xd8800000, 0x25400000, 0x59e00000, 0xe6d00000, 0x78080000, 0xb40c0000, 0x82020000, 0xc3050000,
    0x208f8000, 0x51474000, 0xfbea2000, 0x75d93000, 0xa0858800, 0x914e5400, 0xdbe79e00, 0x25db6d00,
    0x58800080, 0xe54000c0, 0x79e00020, 0xb6d00050, 0x800800f8, 0xc00c0074, 0x200200a2, 0x50050093,
];


/// Generator columns of the Pascal-matrix dimension (Sobol dimension 1).
const fn pascal_columns() -> [u32; 32] {
    let mut cols = [0u32; 32];
    let mut c = 0x8000_0000u32;
    let mut k = 0;
    while k < 32 {
        cols[k] = c;
        c ^= c >> 1;
        k += 1;
    }
    cols
}

/// Byte tables for a generator matrix: `t[b][x]` is the XOR of the columns
/// selected by byte `x` at byte position `b` of the index. A 32-bit index then
/// needs four lookups instead of a loop over its bits.
const fn byte_tables(cols: [u32; 32]) -> [[u32; 256]; 4] {
    let mut t = [[0u32; 256]; 4];
    let mut b = 0;
    while b < 4 {
        let mut x = 0;
        while x < 256 {
            let mut v = 0u32;
            let mut bit = 0;
            while bit < 8 {
                if x & (1 << bit) != 0 {
                    v ^= cols[b * 8 + bit];
                }
                bit += 1;
            }
            t[b][x] = v;
            x += 1;
        }
        b += 1;
    }
    t
}

static SOBOL_T1: [[u32; 256]; 4] = byte_tables(pascal_columns());
static SOBOL_T2: [[u32; 256]; 4] = byte_tables(SOBOL_DIM2);
static SOBOL_T3: [[u32; 256]; 4] = byte_tables(SOBOL_DIM3);

/// Generator matrix × index (low 32 bits) with byte tables.
#[inline(always)]
fn sobol_bytes(index: u64, t: &[[u32; 256]; 4]) -> u32 {
    let i = index as u32;
    t[0][(i & 0xff) as usize] ^ t[1][((i >> 8) & 0xff) as usize] ^ t[2][((i >> 16) & 0xff) as usize] ^ t[3][(i >> 24) as usize]
}

/// First two Sobol dimensions: van der Corput (a bit reversal) and the
/// Pascal-matrix dimension. Indices beyond 32 bits (huge images × sample
/// counts) fall back to the bit loop, whose higher Pascal columns are non-zero.
#[inline]
fn sobol(index: u64, dim: u32) -> u32 {
    if dim == 0 {
        // Columns beyond bit 31 shift out entirely, so only the low 32 bits matter
        return (index as u32).reverse_bits();
    }
    if index >> 32 == 0 {
        return sobol_bytes(index, &SOBOL_T1);
    }
    let mut v = 0u32;
    let mut a = index;
    let mut c = 0x8000_0000u32;
    while a != 0 {
        if a & 1 != 0 {
            v ^= c;
        }
        a >>= 1;
        c ^= c >> 1;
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

    /// One 4D point: Sobol dimensions 0–3 of the same shuffled index, each
    /// Owen-scrambled, so the four values are stratified jointly (Burley 2020's
    /// 4D padding, with Z-ordering for blue-noise error). Dimensions 0–1 have the
    /// best 2D distribution: put the main 2D decision there.
    pub fn get4(&self, morton: u64, dimension: u32) -> [f32; 4] {
        let index = self.sample_index(morton, dimension);
        let h = self.dim_hash(dimension);
        let h2 = mix_bits(h ^ 0x9e37_79b9_7f4a_7c15);
        [
            to_unit(fast_owen(sobol(index, 0), h as u32)),
            to_unit(fast_owen(sobol(index, 1), (h >> 32) as u32)),
            to_unit(fast_owen(sobol_bytes(index, &SOBOL_T2), h2 as u32)),
            to_unit(fast_owen(sobol_bytes(index, &SOBOL_T3), (h2 >> 32) as u32)),
        ]
    }
}
