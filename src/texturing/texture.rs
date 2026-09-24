//! Textures (single images or UDIM tile sets) and filtered sampling.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::image::Image;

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

enum Kind {
    Single(Image),
    /// UDIM number (1001…) → tile
    Udim(HashMap<u32, Image>),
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

fn load_image(path: &Path, srgb: bool) -> Result<Image, String> {
    match Image::load(path, srgb) {
        Ok(img) => Ok(img),
        Err(e) => {
            let is_tx = path.extension().and_then(|x| x.to_str()).is_some_and(|x| x.eq_ignore_ascii_case("tx"));
            if is_tx {
                for ext in TX_FALLBACKS {
                    let alt = path.with_extension(ext);
                    if alt.exists() {
                        return Image::load(&alt, srgb);
                    }
                }
            }
            Err(e)
        }
    }
}

impl Texture {
    /// Load a file, or every existing tile of a UDIM pattern (`name.<UDIM>.exr`).
    pub fn load(path: &str, srgb: bool) -> Result<Texture, String> {
        let name = Path::new(path).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| path.to_string());
        if let Some(token) = UDIM_TOKENS.iter().find(|t| path.contains(**t)) {
            let mut tiles = HashMap::new();
            let mut first_err = None;
            for tile in 1001..=1100u32 {
                let p = PathBuf::from(path.replace(token, &tile.to_string()));
                let exists = p.exists() || p.with_extension("exr").exists() || p.with_extension("png").exists();
                if !exists {
                    continue;
                }
                match load_image(&p, srgb) {
                    Ok(img) => {
                        tiles.insert(tile, img);
                    }
                    Err(e) => {
                        first_err.get_or_insert(e);
                    }
                }
            }
            if tiles.is_empty() {
                return Err(first_err.unwrap_or_else(|| format!("{path}: no UDIM tiles found")));
            }
            return Ok(Texture { name, kind: Kind::Udim(tiles) });
        }
        Ok(Texture { name, kind: Kind::Single(load_image(Path::new(path), srgb)?) })
    }

    pub fn bytes(&self) -> usize {
        match &self.kind {
            Kind::Single(i) => i.bytes(),
            Kind::Udim(t) => t.values().map(Image::bytes).sum(),
        }
    }

    pub fn describe(&self) -> String {
        match &self.kind {
            Kind::Single(i) => format!("{} ({}×{})", self.name, i.width, i.height),
            Kind::Udim(t) => format!("{} ({} UDIM tiles)", self.name, t.len()),
        }
    }

    /// Bilinearly filtered, linear RGBA at `uv` (v up, like USD/MaterialX).
    /// `None` means "outside the texture": the caller uses its default value.
    pub fn sample(&self, uv: [f32; 2], ua: AddressMode, va: AddressMode) -> Option<[f32; 4]> {
        let [u, v] = uv;
        if !u.is_finite() || !v.is_finite() {
            return None;
        }
        match &self.kind {
            Kind::Single(img) => sample_image(img, u, v, ua, va),
            Kind::Udim(tiles) => {
                let (tu, tv) = (u.floor(), v.floor());
                if !(0.0..10.0).contains(&tu) || tv < 0.0 {
                    return None;
                }
                let tile = 1001 + tu as u32 + 10 * tv as u32;
                let img = tiles.get(&tile)?;
                sample_image(img, u - tu, v - tv, AddressMode::Clamp, AddressMode::Clamp)
            }
        }
    }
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
