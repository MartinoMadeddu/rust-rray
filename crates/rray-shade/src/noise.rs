//! MaterialX's noises, after its reference library (`mx_noise.glsl`): Perlin
//! gradient noise in 2D and 3D, its fractal sum, and cell noise, with the
//! same Jenkins hash, so patterns match other MaterialX renderers.

fn rotl(x: u32, k: u32) -> u32 {
    x.rotate_left(k)
}

fn bjfinal(mut a: u32, mut b: u32, mut c: u32) -> u32 {
    c ^= b;
    c = c.wrapping_sub(rotl(b, 14));
    a ^= c;
    a = a.wrapping_sub(rotl(c, 11));
    b ^= a;
    b = b.wrapping_sub(rotl(a, 25));
    c ^= b;
    c = c.wrapping_sub(rotl(b, 16));
    a ^= c;
    a = a.wrapping_sub(rotl(c, 4));
    b ^= a;
    b = b.wrapping_sub(rotl(a, 14));
    c ^= b;
    c.wrapping_sub(rotl(b, 24))
}

fn bjmix(a: &mut u32, b: &mut u32, c: &mut u32) {
    *a = a.wrapping_sub(*c);
    *a ^= rotl(*c, 4);
    *c = c.wrapping_add(*b);
    *b = b.wrapping_sub(*a);
    *b ^= rotl(*a, 6);
    *a = a.wrapping_add(*c);
    *c = c.wrapping_sub(*b);
    *c ^= rotl(*b, 8);
    *b = b.wrapping_add(*a);
    *a = a.wrapping_sub(*c);
    *a ^= rotl(*c, 16);
    *c = c.wrapping_add(*b);
    *b = b.wrapping_sub(*a);
    *b ^= rotl(*a, 19);
    *a = a.wrapping_add(*c);
    *c = c.wrapping_sub(*b);
    *c ^= rotl(*b, 4);
    *b = b.wrapping_add(*a);
}

fn seed(len: u32) -> u32 {
    0xdeadbeefu32.wrapping_add(len << 2).wrapping_add(13)
}

fn hash2(x: i32, y: i32) -> u32 {
    let s = seed(2);
    bjfinal(s.wrapping_add(x as u32), s.wrapping_add(y as u32), s)
}

fn hash3(x: i32, y: i32, z: i32) -> u32 {
    let s = seed(3);
    bjfinal(s.wrapping_add(x as u32), s.wrapping_add(y as u32), s.wrapping_add(z as u32))
}

fn hash4(x: i32, y: i32, z: i32, w: i32) -> u32 {
    let s = seed(4);
    let (mut a, mut b, mut c) = (s.wrapping_add(x as u32), s.wrapping_add(y as u32), s.wrapping_add(z as u32));
    bjmix(&mut a, &mut b, &mut c);
    a = a.wrapping_add(w as u32);
    bjfinal(a, b, c)
}

fn to01(bits: u32) -> f32 {
    bits as f32 / u32::MAX as f32
}

fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

fn neg(v: f32, b: bool) -> f32 {
    if b { -v } else { v }
}

fn grad2(h: u32, x: f32, y: f32) -> f32 {
    let h = h & 7;
    let u = if h < 4 { x } else { y };
    let v = 2.0 * if h < 4 { y } else { x };
    neg(u, h & 1 != 0) + neg(v, h & 2 != 0)
}

fn grad3(h: u32, x: f32, y: f32, z: f32) -> f32 {
    let h = h & 15;
    let u = if h < 8 { x } else { y };
    let v = if h < 4 {
        y
    } else if h == 12 || h == 14 {
        x
    } else {
        z
    };
    neg(u, h & 1 != 0) + neg(v, h & 2 != 0)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// Perlin noise in 2D, about −1..1; `byte` picks one of the hash's bytes
/// (a vector noise's channel), `None` the whole hash.
fn perlin2_by(p: [f32; 2], byte: Option<u32>) -> f32 {
    let (fx, fy) = (p[0].floor(), p[1].floor());
    let (x, y) = (fx as i32, fy as i32);
    let (dx, dy) = (p[0] - fx, p[1] - fy);
    let h = |i, j| {
        let v = hash2(x + i, y + j);
        byte.map_or(v, |b| (v >> (8 * b)) & 0xff)
    };
    let (u, v) = (fade(dx), fade(dy));
    let r = lerp(
        lerp(grad2(h(0, 0), dx, dy), grad2(h(1, 0), dx - 1.0, dy), u),
        lerp(grad2(h(0, 1), dx, dy - 1.0), grad2(h(1, 1), dx - 1.0, dy - 1.0), u),
        v,
    );
    0.6616 * r
}

/// Perlin noise in 3D, about −1..1.
fn perlin3_by(p: [f32; 3], byte: Option<u32>) -> f32 {
    let f = [p[0].floor(), p[1].floor(), p[2].floor()];
    let (x, y, z) = (f[0] as i32, f[1] as i32, f[2] as i32);
    let d = [p[0] - f[0], p[1] - f[1], p[2] - f[2]];
    let h = |i, j, k| {
        let v = hash3(x + i, y + j, z + k);
        byte.map_or(v, |b| (v >> (8 * b)) & 0xff)
    };
    let g = |i: i32, j: i32, k: i32| grad3(h(i, j, k), d[0] - i as f32, d[1] - j as f32, d[2] - k as f32);
    let (u, v, w) = (fade(d[0]), fade(d[1]), fade(d[2]));
    let r = lerp(
        lerp(lerp(g(0, 0, 0), g(1, 0, 0), u), lerp(g(0, 1, 0), g(1, 1, 0), u), v),
        lerp(lerp(g(0, 0, 1), g(1, 0, 1), u), lerp(g(0, 1, 1), g(1, 1, 1), u), v),
        w,
    );
    0.9820 * r
}

/// Which noise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Noise {
    /// `noise2d`: Perlin over a 2D position
    Perlin2,
    /// `noise3d`
    Perlin3,
    /// `fractal3d`: octaves of Perlin 3D
    Fractal3,
    /// `cellnoise2d`: one value 0..1 per unit cell
    Cell2,
    /// `cellnoise3d`
    Cell3,
}

/// One noise at `p` (x, y for 2D): a float in `.x`, or a vector in `.xyz`.
pub fn eval(kind: Noise, p: [f32; 4], vector: bool, octaves: u32, lacunarity: f32, diminish: f32) -> [f32; 4] {
    let p2 = [p[0], p[1]];
    let p3 = [p[0], p[1], p[2]];
    let one = |byte: Option<u32>, c: i32| -> f32 {
        match kind {
            Noise::Perlin2 => perlin2_by(p2, byte),
            Noise::Perlin3 => perlin3_by(p3, byte),
            Noise::Fractal3 => {
                let (mut sum, mut amp, mut q) = (0.0, 1.0, p3);
                for _ in 0..octaves.max(1) {
                    sum += amp * perlin3_by(q, byte);
                    amp *= diminish;
                    q = [q[0] * lacunarity, q[1] * lacunarity, q[2] * lacunarity];
                }
                sum
            }
            Noise::Cell2 => {
                let (x, y) = (p2[0].floor() as i32, p2[1].floor() as i32);
                to01(if vector { hash3(x, y, c) } else { hash2(x, y) })
            }
            Noise::Cell3 => {
                let (x, y, z) = (p3[0].floor() as i32, p3[1].floor() as i32, p3[2].floor() as i32);
                to01(if vector { hash4(x, y, z, c) } else { hash3(x, y, z) })
            }
        }
    };
    if vector {
        [one(Some(0), 0), one(Some(1), 1), one(Some(2), 2), 0.0]
    } else {
        let v = one(None, 0);
        [v, v, v, v]
    }
}
