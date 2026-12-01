//! Textures (single images or UDIM tile sets) and filtered sampling.
//!
//! Tiled OpenEXRs and tiled TIFFs (OpenImageIO `.tx`) are read **on demand**,
//! tile by tile and only at the mip levels lookups need, through the shared
//! [tile cache](super::tilecache) with its memory budget. Other images (scanline
//! EXR, PNG, JPEG, …) are decoded whole and stay resident. UDIM tiles are opened
//! lazily, on their first lookup. With ray-differential footprints, lookups are
//! **anisotropic**: several trilinear probes along the footprint's long axis.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use rray_color::config::Transform;
use std::sync::{Arc, OnceLock};

use super::image::Image;
use super::tiled::TiledFile;
use super::tilecache;

/// Behaviour outside [0,1] (MaterialX `uaddressmode`/`vaddressmode`,
/// UsdUVTexture `wrapS`/`wrapT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AddressMode {
    Periodic,
    Clamp,
    Mirror,
    /// Outside [0,1] returns the node's default/fallback value
    Constant,
}

impl AddressMode {
    pub fn parse(s: &str) -> Self {
        match s {
            "clamp" => AddressMode::Clamp,
            "mirror" => AddressMode::Mirror,
            "constant" | "black" => AddressMode::Constant,
            _ => AddressMode::Periodic, // "periodic", "repeat", "useMetadata", …
        }
    }
}

/// One image's mip levels (level 0 = full resolution).
enum Levels {
    /// Decoded whole and kept in memory
    Resident(Vec<Image>),
    /// Tiled file read tile by tile through the cache
    Tiled(Arc<TiledFile>),
}

/// How a texture's texels become the working space: for an 8/16-bit file,
/// for a float one (which it is is known once read).
#[derive(Clone, Copy, Debug)]
struct Colour {
    int: Transform,
    float: Transform,
}

/// A UDIM tile, opened on its first lookup.
struct UdimTile {
    path: PathBuf,
    colour: Colour,
    levels: OnceLock<Option<(Levels, Transform)>>,
}

impl UdimTile {
    fn levels(&self) -> Option<&(Levels, Transform)> {
        self.levels
            .get_or_init(|| match load_image(&self.path, self.colour) {
                Ok(l) => Some(l),
                Err(e) => {
                    eprintln!("rray: {e}");
                    None
                }
            })
            .as_ref()
    }
}

enum Kind {
    /// Its texels, and their transform to the working space
    Single(Levels, Transform),
    /// UDIM number (1001…) → tile
    Udim(HashMap<u32, UdimTile>),
}

pub struct Texture {
    pub name: String,
    kind: Kind,
}

impl std::fmt::Debug for Texture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Texture({})", self.describe())
    }
}

const UDIM_TOKENS: [&str; 3] = ["<UDIM>", "<udim>", "%(UDIM)d"];
/// Extensions tried when a `.tx` (OIIO tiled TIFF) can't be decoded directly
const TX_FALLBACKS: [&str; 8] = ["exr", "tif", "tiff", "png", "jpg", "jpeg", "tga", "hdr"];

/// Open an image: tiled EXRs by header only (tiles come later, on demand), other
/// files decoded whole.
/// With its texels' transform, picked by whether the file turned out 8/16-bit
/// (the sRGB decode is applied as texels are fetched, to those only).
fn load_image(path: &Path, colour: Colour) -> Result<(Levels, Transform), String> {
    let pick = |integer: bool| if integer { colour.int } else { colour.float };
    let srgb = colour.int.srgb;
    if path.extension().and_then(|x| x.to_str()).is_some_and(|x| x.eq_ignore_ascii_case("exr")) {
        if let Some(t) = TiledFile::open_exr(path)? {
            return Ok((Levels::Tiled(Arc::new(t)), colour.float));
        }
    } else if super::tiff::is_tiff(path) {
        // OIIO `.tx` (and any tiled TIFF): on demand when the reader supports it
        if let Some(t) = TiledFile::open_tiff(path, srgb)? {
            let transform = pick(t.integer);
            return Ok((Levels::Tiled(Arc::new(t)), transform));
        }
    }
    let chain = load_resident(path, srgb)?;
    let transform = pick(chain.first().is_some_and(Image::is_integer));
    Ok((Levels::Resident(chain), transform))
}

fn load_resident(path: &Path, srgb: bool) -> Result<Vec<Image>, String> {
    match Image::load_levels(path, srgb) {
        Ok(img) => Ok(img),
        Err(e) => {
            let is_tx = path.extension().and_then(|x| x.to_str()).is_some_and(|x| x.eq_ignore_ascii_case("tx"));
            if is_tx {
                for ext in TX_FALLBACKS {
                    let alt = path.with_extension(ext);
                    if alt.exists() {
                        return Image::load_levels(&alt, srgb);
                    }
                }
            }
            Err(e)
        }
    }
}

impl Texture {
    /// Load a file, or every existing tile of a UDIM pattern (`name.<UDIM>.exr`).
    /// `colour`: its colour space (`TextureSlot::colour`: a name, empty for
    /// Auto, `raw` for data), read through the OCIO config.
    pub fn load(path: &str, colour: &str) -> Result<Texture, String> {
        let (int, float, notes) = rray_color::config::texture_pair(colour);
        for n in notes {
            eprintln!("rray: {path}: {n}");
        }
        let colour = Colour { int, float };
        let name = Path::new(path).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| path.to_string());
        if let Some(token) = UDIM_TOKENS.iter().find(|t| path.contains(**t)) {
            // Only check which tiles exist; each opens on its first lookup
            let mut tiles = HashMap::new();
            for tile in 1001..=1100u32 {
                let p = PathBuf::from(path.replace(token, &tile.to_string()));
                let found = [p.clone(), p.with_extension("exr"), p.with_extension("png")].into_iter().find(|q| q.exists());
                if let Some(p) = found {
                    tiles.insert(tile, UdimTile { path: p, colour, levels: OnceLock::new() });
                }
            }
            if tiles.is_empty() {
                return Err(format!("{path}: no UDIM tiles found"));
            }
            return Ok(Texture { name, kind: Kind::Udim(tiles) });
        }
        let (levels, t) = load_image(Path::new(path), colour)?;
        Ok(Texture { name, kind: Kind::Single(levels, t) })
    }

    /// Resident memory (decoded untiled images). Tiled files live in the tile
    /// cache, reported by [`tilecache::stats`].
    pub fn bytes(&self) -> usize {
        let levels = |l: &Levels| match l {
            Levels::Resident(c) => c.iter().map(Image::bytes).sum::<usize>(),
            Levels::Tiled(_) => 0,
        };
        match &self.kind {
            Kind::Single(l, _) => levels(l),
            Kind::Udim(t) => t.values().filter_map(|u| u.levels.get().and_then(|l| l.as_ref())).map(|(l, _)| levels(l)).sum(),
        }
    }

    /// Whether this texture is read on demand (tiled) rather than resident.
    pub fn is_tiled(&self) -> bool {
        matches!(&self.kind, Kind::Single(Levels::Tiled(_), _))
    }

    pub fn describe(&self) -> String {
        match &self.kind {
            Kind::Single(Levels::Resident(c), _) => {
                let mips = if c.len() > 1 { format!(", {} mips", c.len()) } else { String::new() };
                format!("{} ({}×{}{}, resident)", self.name, c[0].width, c[0].height, mips)
            }
            Kind::Single(Levels::Tiled(t), _) => format!(
                "{} ({}×{}, {} mips, tiled {} {}×{}, on demand)",
                self.name,
                t.levels[0].w,
                t.levels[0].h,
                t.levels.len(),
                t.format,
                t.tile_w,
                t.tile_h
            ),
            Kind::Udim(t) => format!("{} ({} UDIM tiles, opened on demand)", self.name, t.len()),
        }
    }

    /// Filtered, linear RGBA at `uv` (v up, like USD/MaterialX). `footprint` is
    /// the width of the lookup in UV units (from the ray cone); it selects and
    /// blends mip levels when the texture has them (trilinear). 0 = sharpest.
    /// `None` means "outside the texture": the caller uses its default value.
    pub fn sample(&self, uv: [f32; 2], footprint: f32, ua: AddressMode, va: AddressMode) -> Option<[f32; 4]> {
        let [u, v] = uv;
        if !u.is_finite() || !v.is_finite() {
            return None;
        }
        match &self.kind {
            Kind::Single(levels, t) => sample_levels(levels, u, v, footprint, ua, va).map(|c| t.apply(c)),
            Kind::Udim(tiles) => {
                let (tu, tv) = (u.floor(), v.floor());
                if !(0.0..10.0).contains(&tu) || tv < 0.0 {
                    return None;
                }
                let tile = 1001 + tu as u32 + 10 * tv as u32;
                let (levels, t) = tiles.get(&tile)?.levels()?;
                sample_levels(levels, u - tu, v - tv, footprint, AddressMode::Clamp, AddressMode::Clamp).map(|c| t.apply(c))
            }
        }
    }
}

/// Maximum anisotropy (probes along the footprint's long axis); 1 = isotropic.
static MAX_ANISO: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(8);

/// Set the maximum anisotropy for texture lookups (1 = isotropic trilinear).
pub fn set_max_anisotropy(n: u32) {
    MAX_ANISO.store(n.clamp(1, 64), std::sync::atomic::Ordering::Relaxed);
}

impl Texture {
    /// Filtered lookup with a full UV footprint: `width` is the isotropic size,
    /// `dx`/`dy` the per-pixel UV derivatives. Anisotropic footprints take
    /// several trilinear probes along the long axis (OpenImageIO-style), with the
    /// mip level set by the short axis; isotropic ones a single trilinear lookup.
    pub fn sample_footprint(&self, uv: [f32; 2], width: f32, dx: [f32; 2], dy: [f32; 2], ua: AddressMode, va: AddressMode) -> Option<[f32; 4]> {
        let max_aniso = MAX_ANISO.load(std::sync::atomic::Ordering::Relaxed) as f32;
        let (lx, ly) = ((dx[0] * dx[0] + dx[1] * dx[1]).sqrt(), (dy[0] * dy[0] + dy[1] * dy[1]).sqrt());
        if max_aniso <= 1.0 || !(lx > 0.0 || ly > 0.0) || !lx.is_finite() || !ly.is_finite() {
            return self.sample(uv, width, ua, va);
        }
        let (major, l_major) = if lx >= ly { (dx, lx) } else { (dy, ly) };
        // Short extent = footprint area / long extent (robust for non-perpendicular axes)
        let area = (dx[0] * dy[1] - dx[1] * dy[0]).abs();
        let minor = area / l_major;
        let ratio = l_major / minor.max(1e-12);
        let n = ratio.min(max_aniso).ceil().max(1.0) as usize;
        if n <= 1 {
            return self.sample(uv, width, ua, va);
        }
        // Mip level from the short axis, but never sharper than long / max_aniso
        let probe_width = minor.max(l_major / max_aniso);
        let mut acc = [0.0f32; 4];
        let mut count = 0usize;
        for i in 0..n {
            let t = (i as f32 + 0.5) / n as f32 - 0.5;
            let p = [uv[0] + major[0] * t, uv[1] + major[1] * t];
            if let Some(c) = self.sample(p, probe_width, ua, va) {
                for k in 0..4 {
                    acc[k] += c[k];
                }
                count += 1;
            }
        }
        (count > 0).then(|| acc.map(|x| x / count as f32))
    }
}

fn sample_levels(levels: &Levels, u: f32, v: f32, footprint: f32, ua: AddressMode, va: AddressMode) -> Option<[f32; 4]> {
    match levels {
        Levels::Resident(chain) => sample_chain(chain, u, v, footprint, ua, va),
        Levels::Tiled(f) => sample_tiled(f, u, v, footprint, ua, va),
    }
}

/// Trilinear lookup in a tiled file, fetching texels through the tile cache.
fn sample_tiled(f: &TiledFile, u: f32, v: f32, footprint: f32, ua: AddressMode, va: AddressMode) -> Option<[f32; 4]> {
    let n = f.levels.len();
    if n == 1 || !(footprint > 0.0) {
        return bilinear_tiled(f, 0, u, v, ua, va);
    }
    let res = f.levels[0].w.max(f.levels[0].h) as f32;
    let lod = (footprint * res).max(1e-8).log2().clamp(0.0, (n - 1) as f32);
    let l0 = lod.floor() as usize;
    let t = lod - l0 as f32;
    let a = bilinear_tiled(f, l0, u, v, ua, va)?;
    if t < 1e-3 || l0 + 1 >= n {
        return Some(a);
    }
    let b = bilinear_tiled(f, l0 + 1, u, v, ua, va)?;
    Some(std::array::from_fn(|c| a[c] + (b[c] - a[c]) * t))
}

fn bilinear_tiled(f: &TiledFile, level: usize, u: f32, v: f32, ua: AddressMode, va: AddressMode) -> Option<[f32; 4]> {
    if (ua == AddressMode::Constant && !(0.0..=1.0).contains(&u)) || (va == AddressMode::Constant && !(0.0..=1.0).contains(&v)) {
        return None;
    }
    let lv = f.levels[level];
    // Image rows run top→bottom while v runs bottom→top
    let x = u * lv.w as f32 - 0.5;
    let y = (1.0 - v) * lv.h as f32 - 0.5;
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let (x0, y0) = (x0 as i64, y0 as i64);
    let (xa, xb) = (address(x0, lv.w, ua), address(x0 + 1, lv.w, ua));
    let (ya, yb) = (address(y0, lv.h, va), address(y0 + 1, lv.h, va));
    let texel = |x: usize, y: usize| -> Option<[f32; 4]> {
        let t = tilecache::tile(f, level, x / lv.tile_w, y / lv.tile_h)?;
        Some(t.texel(x % lv.tile_w, y % lv.tile_h))
    };
    let (t00, t10, t01, t11) = (texel(xa, ya)?, texel(xb, ya)?, texel(xa, yb)?, texel(xb, yb)?);
    Some(std::array::from_fn(|c| {
        let top = t00[c] + (t10[c] - t00[c]) * fx;
        let bottom = t01[c] + (t11[c] - t01[c]) * fx;
        top + (bottom - top) * fy
    }))
}

/// Trilinear lookup across the mip chain.
fn sample_chain(chain: &[Image], u: f32, v: f32, footprint: f32, ua: AddressMode, va: AddressMode) -> Option<[f32; 4]> {
    let base = chain.first()?;
    if chain.len() == 1 || !(footprint > 0.0) {
        return sample_image(base, u, v, ua, va);
    }
    let res = base.width.max(base.height) as f32;
    let lod = (footprint * res).max(1e-8).log2().clamp(0.0, (chain.len() - 1) as f32);
    let l0 = lod.floor() as usize;
    let t = lod - l0 as f32;
    let a = sample_image(&chain[l0], u, v, ua, va)?;
    if t < 1e-3 || l0 + 1 >= chain.len() {
        return Some(a);
    }
    let b = sample_image(&chain[l0 + 1], u, v, ua, va)?;
    Some(std::array::from_fn(|c| a[c] + (b[c] - a[c]) * t))
}

fn address(i: i64, n: usize, mode: AddressMode) -> usize {
    let n = n as i64;
    let r = match mode {
        AddressMode::Periodic => i.rem_euclid(n),
        AddressMode::Mirror => {
            let p = i.rem_euclid(2 * n);
            if p < n {
                p
            } else {
                2 * n - 1 - p
            }
        }
        AddressMode::Clamp | AddressMode::Constant => i.clamp(0, n - 1),
    };
    r as usize
}

fn sample_image(img: &Image, u: f32, v: f32, ua: AddressMode, va: AddressMode) -> Option<[f32; 4]> {
    if (ua == AddressMode::Constant && !(0.0..=1.0).contains(&u)) || (va == AddressMode::Constant && !(0.0..=1.0).contains(&v)) {
        return None;
    }
    if img.width == 0 || img.height == 0 {
        return None;
    }
    // Image rows run top→bottom while v runs bottom→top
    let x = u * img.width as f32 - 0.5;
    let y = (1.0 - v) * img.height as f32 - 0.5;
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let (x0, y0) = (x0 as i64, y0 as i64);
    let xa = address(x0, img.width, ua);
    let xb = address(x0 + 1, img.width, ua);
    let ya = address(y0, img.height, va);
    let yb = address(y0 + 1, img.height, va);
    let (t00, t10, t01, t11) = (img.texel(xa, ya), img.texel(xb, ya), img.texel(xa, yb), img.texel(xb, yb));
    Some(std::array::from_fn(|c| {
        let top = t00[c] + (t10[c] - t00[c]) * fx;
        let bottom = t01[c] + (t11[c] - t01[c]) * fx;
        top + (bottom - top) * fy
    }))
}
