//! HDR equirectangular environment maps for image-based lighting.
//!
//! Provides:
//!  - bilinear radiance lookup (background + reflections)
//!  - a small precomputed irradiance map (noise-free diffuse IBL, used for previews)
//!  - a 2D luminance distribution for importance sampling (sampled IBL with shadows)

use std::f32::consts::PI;
use std::path::Path;

use rayon::prelude::*;

use crate::geom::V3;

pub fn is_env_file(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref(),
        Some("exr" | "hdr" | "hdri")
    )
}

// ---------------------------------------------------------------------------
// Direction <-> equirect UV
// ---------------------------------------------------------------------------

/// +Y is up. u wraps around the horizon, v goes 0 (top) .. 1 (bottom).
#[inline]
pub fn dir_to_uv(d: &V3) -> (f32, f32) {
    // UsdLux / OpenEXR latlong, identical to MoonRay's EnvLight (uv2local +
    // sLocalOrientation): +Y is the top row, the image centre (u = 0.5) faces +Z,
    // u = 0.25 faces +X, the left/right edge faces −Z.
    let longitude = d.x.atan2(d.z);
    let u = 0.5 - longitude / (2.0 * PI);
    let v = d.y.clamp(-1.0, 1.0).acos() / PI;
    (u, v)
}

#[inline]
pub fn uv_to_dir(u: f32, v: f32) -> V3 {
    let (st, ct) = (v * PI).sin_cos();
    let (sl, cl) = ((0.5 - u) * 2.0 * PI).sin_cos();
    V3::new(st * sl, ct, st * cl)
}

#[inline]
fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

// ---------------------------------------------------------------------------
// Piecewise-constant 2D distribution (PBRT-style marginal/conditional CDFs)
// ---------------------------------------------------------------------------

struct Distribution2D {
    w: usize,
    h: usize,
    func: Vec<f32>,
    /// h rows of (w + 1) normalized CDF entries
    cond_cdf: Vec<f32>,
    /// h + 1 normalized entries
    marg_cdf: Vec<f32>,
    total: f32,
}

/// Index i such that cdf[i] <= u < cdf[i+1] (cdf has n+1 entries).
#[inline]
fn find_interval(cdf: &[f32], u: f32) -> usize {
    let n = cdf.len() - 1;
    cdf.partition_point(|&c| c <= u).saturating_sub(1).min(n - 1)
}

impl Distribution2D {
    fn new(func: Vec<f32>, w: usize, h: usize) -> Self {
        let mut cond_cdf = vec![0.0f32; h * (w + 1)];
        let mut row_sums = vec![0.0f64; h];
        cond_cdf
            .par_chunks_mut(w + 1)
            .zip(row_sums.par_iter_mut())
            .enumerate()
            .for_each(|(j, (cdf, row_sum))| {
                let row = &func[j * w..(j + 1) * w];
                let mut acc = 0.0f64;
                cdf[0] = 0.0;
                for (i, &f) in row.iter().enumerate() {
                    acc += f as f64;
                    cdf[i + 1] = acc as f32;
                }
                *row_sum = acc;
                if acc > 0.0 {
                    cdf.iter_mut().for_each(|c| *c = (*c as f64 / acc) as f32);
                } else {
                    cdf.iter_mut().enumerate().for_each(|(i, c)| *c = i as f32 / w as f32);
                }
            });

        let total: f64 = row_sums.iter().sum();
        let mut marg_cdf = vec![0.0f32; h + 1];
        let mut acc = 0.0f64;
        for (j, &s) in row_sums.iter().enumerate() {
            acc += s;
            marg_cdf[j + 1] = if total > 0.0 { (acc / total) as f32 } else { (j + 1) as f32 / h as f32 };
        }
        Self { w, h, func, cond_cdf, marg_cdf, total: total.max(1e-20) as f32 }
    }

    /// Sample a cell: returns the cell (i, j), the uniform position inside it
    /// (du, dv) and the cell's pdf over the unit square.
    fn sample_cell(&self, u1: f32, u2: f32) -> (usize, usize, f32, f32, f32) {
        let j = find_interval(&self.marg_cdf, u1);
        let (m0, m1) = (self.marg_cdf[j], self.marg_cdf[j + 1]);
        let dv = if m1 > m0 { ((u1 - m0) / (m1 - m0)).clamp(0.0, 0.999_999) } else { 0.5 };
        let cdf = &self.cond_cdf[j * (self.w + 1)..(j + 1) * (self.w + 1)];
        let i = find_interval(cdf, u2);
        let (c0, c1) = (cdf[i], cdf[i + 1]);
        let du = if c1 > c0 { ((u2 - c0) / (c1 - c0)).clamp(0.0, 0.999_999) } else { 0.5 };
        (i, j, du, dv, self.func[j * self.w + i] / self.total * (self.w * self.h) as f32)
    }

    fn bytes(&self) -> usize {
        (self.func.capacity() + self.cond_cdf.capacity() + self.marg_cdf.capacity()) * 4
    }
}

/// Fine sampling table inside one coarse cell: `nx` × `ny` bins (the cell's own
/// full-resolution pixels, up to 64 × 64), as a normalized CDF in row-major order.
struct CellTable {
    nx: u32,
    ny: u32,
    cdf: Vec<f32>,
}

const NO_TABLE: u32 = u32::MAX;

/// Hierarchical environment distribution: a coarse 2D distribution over the
/// sphere, and full-resolution tables in the coarse cells whose content is uneven
/// (part of a sun, a window edge, a city light). Smooth cells sample uniformly
/// inside; uneven ones sample their own pixels. Simulated on sun / window /
/// night-city maps, this matched a full-resolution distribution's variance (10–100×
/// lower than a single 1024-wide grid) with ~1 MB of tables instead of 67 MB (4k)
/// to ~1 GB (16k).
struct EnvDistribution {
    coarse: Distribution2D,
    /// Per coarse cell: index into `tables`, or `NO_TABLE`
    cell: Vec<u32>,
    tables: Vec<CellTable>,
}

impl EnvDistribution {
    /// (u, v, pdf over the unit square). The uniform position inside the chosen
    /// coarse cell is reused to pick a fine bin and the point inside it, so two
    /// random numbers still suffice.
    fn sample(&self, u1: f32, u2: f32) -> (f32, f32, f32) {
        let (cw, ch) = (self.coarse.w, self.coarse.h);
        let (i, j, du, dv, p) = self.coarse.sample_cell(u1, u2);
        let t = self.cell[j * cw + i];
        if t == NO_TABLE {
            return ((i as f32 + du) / cw as f32, (j as f32 + dv) / ch as f32, p);
        }
        let tab = &self.tables[t as usize];
        let k = find_interval(&tab.cdf, dv);
        let (c0, c1) = (tab.cdf[k], tab.cdf[k + 1]);
        let rv = if c1 > c0 { ((dv - c0) / (c1 - c0)).clamp(0.0, 0.999_999) } else { 0.5 };
        let (kx, ky) = ((k as u32 % tab.nx) as f32, (k as u32 / tab.nx) as f32);
        let su = (i as f32 + (kx + du) / tab.nx as f32) / cw as f32;
        let sv = (j as f32 + (ky + rv) / tab.ny as f32) / ch as f32;
        (su, sv, p * (c1 - c0) * (tab.nx * tab.ny) as f32)
    }

    fn pdf(&self, u: f32, v: f32) -> f32 {
        let (cw, ch) = (self.coarse.w, self.coarse.h);
        let fu = u.rem_euclid(1.0) * cw as f32;
        let fv = (v * ch as f32).clamp(0.0, ch as f32 - 1e-4);
        let (i, j) = ((fu as usize).min(cw - 1), (fv as usize).min(ch - 1));
        let p = self.coarse.func[j * cw + i] / self.coarse.total * (cw * ch) as f32;
        let t = self.cell[j * cw + i];
        if t == NO_TABLE {
            return p;
        }
        let tab = &self.tables[t as usize];
        let kx = (((fu - i as f32) * tab.nx as f32) as u32).min(tab.nx - 1);
        let ky = (((fv - j as f32) * tab.ny as f32) as u32).min(tab.ny - 1);
        let k = (ky * tab.nx + kx) as usize;
        p * (tab.cdf[k + 1] - tab.cdf[k]) * (tab.nx * tab.ny) as f32
    }

    fn bytes(&self) -> usize {
        self.coarse.bytes() + self.cell.capacity() * 4 + self.tables.iter().map(|t| t.cdf.capacity() * 4 + 16).sum::<usize>()
    }
}

/// Memory budget for the fine tables (cells with the most energy are refined first).
const REFINE_BUDGET_BYTES: usize = 32 << 20;

/// Build the fine tables: a coarse cell is refined when its brightest bin's
/// compensated luminance exceeds 1.25× the cell's mean (it's uneven inside).
fn refine_cells(pixels: &[[f32; 3]], w: usize, h: usize, coarse: &Distribution2D, mean_lum: f32) -> (Vec<u32>, Vec<CellTable>) {
    let (cw, ch) = (coarse.w, coarse.h);
    let mut cell = vec![NO_TABLE; cw * ch];
    if w <= cw && h <= ch {
        return (cell, Vec::new()); // cells are already pixels
    }
    let floor = 1e-6 * mean_lum + 1e-12;
    // Candidate tables for uneven cells, in parallel
    let mut cands: Vec<(usize, f32, CellTable)> = (0..cw * ch)
        .into_par_iter()
        .filter_map(|c| {
            if coarse.func[c] <= 0.0 {
                return None;
            }
            let (i, j) = (c % cw, c / cw);
            let (x0, x1) = (i * w / cw, ((i + 1) * w / cw).max(i * w / cw + 1).min(w));
            let (y0, y1) = (j * h / ch, ((j + 1) * h / ch).max(j * h / ch + 1).min(h));
            let (nx, ny) = ((x1 - x0).min(64), (y1 - y0).min(64));
            // Each bin is the average compensated luminance of its pixels (one pixel per
            // bin unless the cell is wider than 64 pixels, i.e. maps over 32k wide)
            let mut vals = Vec::with_capacity(nx * ny);
            let (mut vmax, mut vsum) = (0.0f32, 0.0f64);
            for ky in 0..ny {
                let (by0, by1) = (y0 + ky * (y1 - y0) / ny, y0 + (ky + 1) * (y1 - y0) / ny);
                let sin_t = (((by0 + by1) as f32 * 0.5) / h as f32 * PI).sin();
                for kx in 0..nx {
                    let (bx0, bx1) = (x0 + kx * (x1 - x0) / nx, x0 + (kx + 1) * (x1 - x0) / nx);
                    let mut acc = 0.0f64;
                    for y in by0..by1.max(by0 + 1) {
                        for x in bx0..bx1.max(bx0 + 1) {
                            acc += (luminance(pixels[y.min(h - 1) * w + x.min(w - 1)]) - mean_lum).max(0.0) as f64;
                        }
                    }
                    let comp = (acc / ((by1.max(by0 + 1) - by0) * (bx1.max(bx0 + 1) - bx0)) as f64) as f32;
                    vmax = vmax.max(comp);
                    vsum += comp as f64;
                    vals.push((comp + floor) * sin_t);
                }
            }
            let vmean = (vsum / (nx * ny) as f64) as f32;
            if !(vmax > 0.0 && vmax > 1.25 * vmean) {
                return None;
            }
            let mut cdf = Vec::with_capacity(vals.len() + 1);
            let mut acc = 0.0f64;
            cdf.push(0.0f32);
            for v in &vals {
                acc += *v as f64;
                cdf.push(acc as f32);
            }
            if acc <= 0.0 {
                return None;
            }
            cdf.iter_mut().for_each(|x| *x = (*x as f64 / acc) as f32);
            Some((c, coarse.func[c], CellTable { nx: nx as u32, ny: ny as u32, cdf }))
        })
        .collect();
    // Within the budget, the cells holding the most energy first
    cands.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut tables = Vec::new();
    let mut used = 0usize;
    for (c, _, t) in cands {
        let bytes = t.cdf.len() * 4 + 16;
        if used + bytes > REFINE_BUDGET_BYTES {
            break;
        }
        used += bytes;
        cell[c] = tables.len() as u32;
        tables.push(t);
    }
    (cell, tables)
}

// ---------------------------------------------------------------------------
// Environment
// ---------------------------------------------------------------------------

pub struct Environment {
    pub name: String,
    pub width: usize,
    pub height: usize,
    pixels: Vec<[f32; 3]>,
    dist: EnvDistribution,
    /// The sampled distribution covers little of the sphere (sun, studio lights,
    /// windows): MIS against BSDF sampling uses the power heuristic, which measured
    /// up to ~8× lower variance there; broad maps (overcast) keep the balance
    /// heuristic, which measured ~2× lower there
    power_mis: bool,
    irr_w: usize,
    irr_h: usize,
    irradiance: Vec<[f32; 3]>,
    /// Tonemapped RGBA thumbnail for the UI: (w, h, pixels)
    pub thumb: (usize, usize, Vec<u8>),
}

/// Load an HDR latlong map (linear; float EXR/HDR data is never color-converted).
pub fn load(path: &Path) -> Result<Environment, String> {
    load_tinted(path, [1.0; 3])
}

/// Load an HDR latlong map multiplied by `tint` (a DomeLight's `inputs:color`).
pub fn load_tinted(path: &Path, tint: [f32; 3]) -> Result<Environment, String> {
    load_in(path, tint, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
}

/// [`load_tinted`] for a working colour space: texels (linear Rec.709, as HDRIs
/// are) are converted with `to_working`, then multiplied by `tint` (already in the
/// working space).
pub fn load_in(path: &Path, tint: [f32; 3], to_working: [[f32; 3]; 3]) -> Result<Environment, String> {
    load_with(path, tint, rray_color::config::Transform { srgb: false, matrix: Some(to_working) }, None)
}

/// [`load_tinted`] in `working`, its texels in colour space `colour` (empty:
/// Auto) read through the OCIO config (`rray_color::config`), as textures are:
/// an HDRI in the rendering space (Imago's: ACEScg, not converted), an 8-bit
/// map sRGB. A note when the config's transform could not be followed
/// exactly.
pub fn load_colour(path: &Path, tint: [f32; 3], colour: &str, working: rray_color::ColorSpace) -> Result<(Environment, Option<String>), String> {
    let config = rray_color::config::get();
    let mut note = None;
    let env = load_with(path, tint, rray_color::config::Transform::NONE, Some(&mut |integer: bool| {
        let (t, n) = config.texture(colour, integer, working);
        note = n;
        t
    }))?;
    Ok((env, note))
}

/// Texels through `transform`, or the one `pick` gives once the file is
/// known to be 8/16-bit or float.
fn load_with(
    path: &Path,
    tint: [f32; 3],
    transform: rray_color::config::Transform,
    pick: Option<&mut dyn FnMut(bool) -> rray_color::config::Transform>,
) -> Result<Environment, String> {
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "environment".into());
    let ext = path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).unwrap_or_default();

    // Guess from file contents first (a ".hdri" may be EXR or Radiance), fall back to extension.
    let mut reader = image::ImageReader::open(path)
        .map_err(|e| format!("Can't open: {e}"))?
        .with_guessed_format()
        .map_err(|e| format!("Can't read: {e}"))?;
    if reader.format().is_none() {
        match ext.as_str() {
            "exr" => reader.set_format(image::ImageFormat::OpenExr),
            "hdr" | "hdri" => reader.set_format(image::ImageFormat::Hdr),
            other => return Err(format!("Unsupported environment format: .{other}")),
        }
    }
    reader.no_limits(); // big EXRs exceed the default allocation limit

    let decoded = reader.decode().map_err(|e| format!("Decode failed: {e}"))?;
    let integer = !matches!(decoded.color(), image::ColorType::Rgb32F | image::ColorType::Rgba32F);
    let t = match pick {
        Some(pick) => pick(integer),
        None => transform,
    };
    let img = decoded.into_rgb32f();
    let (w, h) = (img.width() as usize, img.height() as usize);
    // Not a number, infinite or negative: none. Bright values stay: a sun in a
    // float EXR goes far past half-float's 65504 (capped there, a sun of
    // 117 000 lit about a fifth too dimly)
    let clean = |v: f32| if v.is_finite() && v > 0.0 { v } else { 0.0 };
    let decode = |v: f32| if t.srgb && integer { rray_color::srgb_decode(v) } else { v };
    let pixels: Vec<[f32; 3]> = img
        .into_raw()
        .par_chunks_exact(3)
        .map(|c| {
            let (r, g, b) = (decode(clean(c[0])), decode(clean(c[1])), decode(clean(c[2])));
            let w = t.apply([r, g, b, 1.0]);
            [w[0].max(0.0) * tint[0], w[1].max(0.0) * tint[1], w[2].max(0.0) * tint[2]]
        })
        .collect();

    Environment::from_pixels(name, w, h, pixels)
}

/// Each pixel the brightest (per channel) of its 3 × 3 neighbourhood: the
/// wrap-around in u, clamped in v. Everything bilinear lookup can return near a
/// pixel is then under its sampling weight.
fn dilate(src: &[[f32; 3]], w: usize, h: usize) -> Vec<[f32; 3]> {
    (0..w * h)
        .into_par_iter()
        .map(|k| {
            let (x, y) = (k % w, k / w);
            let mut m = src[k];
            for dy in [-1i64, 0, 1] {
                let yy = (y as i64 + dy).clamp(0, h as i64 - 1) as usize;
                for dx in [w - 1, 0, 1] {
                    let p = src[yy * w + (x + dx) % w];
                    for c in 0..3 {
                        m[c] = m[c].max(p[c]);
                    }
                }
            }
            m
        })
        .collect()
}

/// Area-average resample to (ow, oh).
fn downsample(src: &[[f32; 3]], w: usize, h: usize, ow: usize, oh: usize) -> Vec<[f32; 3]> {
    (0..ow * oh)
        .into_par_iter()
        .map(|k| {
            let (i, j) = (k % ow, k / ow);
            let x0 = i * w / ow;
            let x1 = ((i + 1) * w / ow).max(x0 + 1).min(w);
            let y0 = j * h / oh;
            let y1 = ((j + 1) * h / oh).max(y0 + 1).min(h);
            let mut acc = [0.0f64; 3];
            for y in y0..y1 {
                for p in &src[y * w + x0..y * w + x1] {
                    acc[0] += p[0] as f64;
                    acc[1] += p[1] as f64;
                    acc[2] += p[2] as f64;
                }
            }
            let n = ((x1 - x0) * (y1 - y0)) as f64;
            [(acc[0] / n) as f32, (acc[1] / n) as f32, (acc[2] / n) as f32]
        })
        .collect()
}

fn bilinear(data: &[[f32; 3]], w: usize, h: usize, u: f32, v: f32) -> V3 {
    let x = u * w as f32 - 0.5;
    let y = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let xi0 = (x0 as i64).rem_euclid(w as i64) as usize;
    let xi1 = (xi0 + 1) % w;
    let yi0 = y0 as usize;
    let yi1 = (yi0 + 1).min(h - 1);
    let p = |xi: usize, yi: usize| {
        let c = data[yi * w + xi];
        V3::new(c[0], c[1], c[2])
    };
    p(xi0, yi0) * ((1.0 - fx) * (1.0 - fy))
        + p(xi1, yi0) * (fx * (1.0 - fy))
        + p(xi0, yi1) * ((1.0 - fx) * fy)
        + p(xi1, yi1) * (fx * fy)
}

impl Environment {
    pub fn from_pixels(name: String, w: usize, h: usize, pixels: Vec<[f32; 3]>) -> Result<Self, String> {
        if w < 2 || h < 2 || pixels.len() != w * h {
            return Err("Environment image is too small or malformed".into());
        }

        // --- Importance sampling distribution: a coarse <=512-wide grid, refined to full
        // resolution in the cells that are uneven inside (see EnvDistribution) ---
        // Built on the map widened by a pixel (each its 3 × 3 neighbourhood's
        // brightest): radiance is looked up bilinearly, so a small bright source
        // (a sun a few pixels across) lights from half a pixel around its own
        // pixels too. Sampled from its pixels alone, that rim, about a quarter of
        // such a sun, was left to BSDF sampling, which almost never finds it: the
        // sun lit about a quarter too dimly.
        let widened = dilate(&pixels, w, h);
        let factor = w.div_ceil(512).max(1);
        let (dw, dh) = ((w / factor).max(1), (h / factor).max(1));
        let small = downsample(&widened, w, h, dw, dh);
        // MIS compensation (Karlík et al. 2019): sample ∝ max(L − L̄, 0), where L̄ is the
        // map's average over the sphere. Light sampling then concentrates on the bright
        // parts; the flat remainder is covered by BSDF sampling through MIS (which
        // stays unbiased: every direction a BSDF can sample is still reachable).
        let sin_row = |j: usize| ((j as f32 + 0.5) / dh as f32 * PI).sin();
        let (sum_l, sum_w) = (0..dw * dh)
            .into_par_iter()
            .map(|k| {
                let w = sin_row(k / dw) as f64;
                (luminance(small[k]) as f64 * w, w)
            })
            .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
        let mean_lum = (sum_l / sum_w.max(1e-12)) as f32;
        let compensated: Vec<f32> = (0..dw * dh)
            .into_par_iter()
            .map(|k| ((luminance(small[k]) - mean_lum).max(0.0) + 1e-6 * mean_lum + 1e-12) * sin_row(k / dw))
            .collect();
        // A near-constant map has nothing above its average: sample by luminance instead
        let bright: f64 = compensated.par_iter().map(|&v| v as f64).sum();
        // Share of the sphere (by solid angle) above the average: small = peaky lighting
        let support = (0..dw * dh)
            .into_par_iter()
            .map(|k| if luminance(small[k]) > mean_lum { sin_row(k / dw) as f64 } else { 0.0 })
            .sum::<f64>()
            / sum_w.max(1e-12);
        let power_mis = support < 0.15;
        let func = if bright > 1e-3 * sum_l.max(1e-12) {
            compensated
        } else {
            (0..dw * dh).into_par_iter().map(|k| (luminance(small[k]) + 1e-8) * sin_row(k / dw)).collect()
        };
        let coarse = Distribution2D::new(func, dw, dh);
        let (cell, tables) = refine_cells(&widened, w, h, &coarse, mean_lum);
        drop(widened);
        let dist = EnvDistribution { coarse, cell, tables };

        // --- Diffuse irradiance map (brute-force cosine convolution) ---
        let (sw, sh) = (128usize, 64usize);
        let src = downsample(&pixels, w, h, sw, sh);
        let texel_dirs: Vec<(V3, f32)> = (0..sw * sh)
            .map(|k| {
                let (i, j) = (k % sw, k / sw);
                let v = (j as f32 + 0.5) / sh as f32;
                let d_omega = (2.0 * PI / sw as f32) * (PI / sh as f32) * (v * PI).sin();
                (uv_to_dir((i as f32 + 0.5) / sw as f32, v), d_omega)
            })
            .collect();
        let (irr_w, irr_h) = (64usize, 32usize);
        let irradiance: Vec<[f32; 3]> = (0..irr_w * irr_h)
            .into_par_iter()
            .map(|k| {
                let (i, j) = (k % irr_w, k / irr_w);
                let n = uv_to_dir((i as f32 + 0.5) / irr_w as f32, (j as f32 + 0.5) / irr_h as f32);
                let mut acc = V3::zeros();
                for (s, (dir, d_omega)) in texel_dirs.iter().enumerate() {
                    let c = n.dot(dir);
                    if c > 0.0 {
                        let l = src[s];
                        acc += V3::new(l[0], l[1], l[2]) * (c * d_omega);
                    }
                }
                acc /= PI; // store E/π so shading is just albedo * value
                [acc.x, acc.y, acc.z]
            })
            .collect();

        // --- UI thumbnail ---
        let (tw, th) = (256usize, 128usize);
        let thumb_px: Vec<u8> = downsample(&pixels, w, h, tw, th)
            .iter()
            .flat_map(|c| {
                let t = |v: f32| ((v / (1.0 + v)).powf(1.0 / 2.2) * 255.0) as u8;
                [t(c[0]), t(c[1]), t(c[2]), 255]
            })
            .collect();

        Ok(Self {
            name,
            width: w,
            height: h,
            pixels,
            dist,
            power_mis,
            irr_w,
            irr_h,
            irradiance,
            thumb: (tw, th, thumb_px),
        })
    }

    /// Approximate memory held (pixels, sampling tables, irradiance, thumbnail).
    pub fn bytes(&self) -> usize {
        self.pixels.capacity() * 12
            + self.dist.bytes()
            + self.irradiance.capacity() * 12
            + self.thumb.2.capacity()
    }

    /// Radiance arriving from env-space direction `d`.
    #[inline]
    pub fn radiance(&self, d: &V3) -> V3 {
        let (u, v) = dir_to_uv(d);
        bilinear(&self.pixels, self.width, self.height, u, v)
    }

    /// Cosine-convolved radiance (E/π) for env-space normal `n`.
    #[inline]
    pub fn irradiance(&self, n: &V3) -> V3 {
        let (u, v) = dir_to_uv(n);
        bilinear(&self.irradiance, self.irr_w, self.irr_h, u, v)
    }

    /// Importance-sample a direction proportional to luminance. Returns (env-space dir, solid-angle pdf).
    #[inline]
    pub fn sample(&self, u1: f32, u2: f32) -> Option<(V3, f32)> {
        let (u, v, pdf_uv) = self.dist.sample(u1, u2);
        let d = uv_to_dir(u, v);
        // sin θ is the direction's horizontal length (no second sin of v·π)
        let sin_theta = (d.x * d.x + d.z * d.z).sqrt();
        if sin_theta <= 1e-6 || pdf_uv <= 0.0 {
            return None;
        }
        Some((d, pdf_uv / (2.0 * PI * PI * sin_theta)))
    }

    /// MIS weight of the light-sampling strategy (pdf `light`, already × sample
    /// count) against BSDF sampling (pdf `bsdf`): power heuristic for peaky maps,
    /// balance for broad ones (see `power_mis`). The BSDF side's weight is 1 − this.
    #[inline]
    pub fn mis_light_weight(&self, light: f32, bsdf: f32) -> f32 {
        if self.power_mis {
            let (l2, b2) = (light * light, bsdf * bsdf);
            if l2 + b2 > 0.0 { l2 / (l2 + b2) } else { 0.0 }
        } else if light + bsdf > 0.0 {
            light / (light + bsdf)
        } else {
            0.0
        }
    }

    /// Whether environment MIS uses the power heuristic (peaky maps).
    pub fn power_mis(&self) -> bool {
        self.power_mis
    }

    /// Solid-angle pdf of `sample` generating env-space direction `d`.
    #[inline]
    pub fn pdf(&self, d: &V3) -> f32 {
        let (u, v) = dir_to_uv(d);
        // sin(acos(y)) = √(1 − y²): no sin of the round-tripped angle
        let sin_theta = (1.0 - d.y * d.y).max(0.0).sqrt();
        if sin_theta <= 1e-6 {
            return 0.0;
        }
        self.dist.pdf(u, v) / (2.0 * PI * PI * sin_theta)
    }
}
