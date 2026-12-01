//! Textures' colour spaces through an OpenColorIO config, as XMS | Imago and
//! Arnold (given Imago's config) read them.
//!
//! The config: one set by the caller ([`set`], Imago gives its own), else
//! `$OCIO`, else Imago's (`imago.ocio`, built in: ACEScg rendering, sRGB
//! textures). A texture's colour space is its authored name (a space, alias
//! or role of the config), or Auto: 8/16-bit files the config's sRGB texture
//! space, float files the rendering space (as Arnold's `auto`: what Imago's
//! texture menu says). Data spaces (Raw) are not converted.
//!
//! Rray converts in two steps a texture lookup already has: the sRGB decode
//! of 8/16-bit texels, then a 3×3 matrix after filtering. The config's
//! transform is read off as those two by probing it; one that is neither
//! (a log or LUT space) is approximated by its matrix, with a note.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use crate::space::{srgb_encode, ColorSpace};

/// Imago's config, Rray's when none is given.
pub const IMAGO_CONFIG: &str = include_str!("../imago.ocio");

/// How a texture's texels become the working space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    /// Decode 8/16-bit texels from the sRGB curve first
    pub srgb: bool,
    /// Then this matrix (`out = M · rgb`), after filtering; `None`: as they are
    pub matrix: Option<[[f32; 3]; 3]>,
}

impl Transform {
    pub const NONE: Transform = Transform { srgb: false, matrix: None };

    /// `rgb` through the matrix.
    #[inline]
    pub fn apply(&self, c: [f32; 4]) -> [f32; 4] {
        match &self.matrix {
            None => c,
            Some(m) => {
                let r = |row: &[f32; 3]| row[0] * c[0] + row[1] * c[1] + row[2] * c[2];
                [r(&m[0]), r(&m[1]), r(&m[2]), c[3]]
            }
        }
    }
}

/// A config, and its transforms worked out so far.
pub struct Config {
    config: ocio::Config,
    /// Where it came from, for the log
    pub source: String,
    made: Mutex<HashMap<(String, bool, ColorSpace), (Transform, Option<String>)>>,
}

static CONFIG: OnceLock<RwLock<Option<Arc<Config>>>> = OnceLock::new();

/// The working space textures are converted to (set as a session loads).
static WORKING: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(1);

/// Textures loaded from now on convert to `working`.
pub fn set_working(working: ColorSpace) {
    let i = ColorSpace::ALL.iter().position(|c| *c == working).unwrap_or(1) as u8;
    WORKING.store(i, std::sync::atomic::Ordering::Relaxed);
}

/// The working space textures convert to (ACEScg unless set).
pub fn working() -> ColorSpace {
    ColorSpace::ALL.get(WORKING.load(std::sync::atomic::Ordering::Relaxed) as usize).copied().unwrap_or(ColorSpace::AcesCg)
}

/// A texture's two transforms, for its file 8/16-bit and float (known once
/// read), in colour space `name` (empty: Auto; `raw` or `data`: none); notes.
pub fn texture_pair(name: &str) -> (Transform, Transform, Vec<String>) {
    let n = name.trim().to_ascii_lowercase();
    if n == "raw" || n == "data" {
        return (Transform::NONE, Transform::NONE, vec![]);
    }
    let (c, w) = (get(), working());
    let (int, a) = c.texture(name, true, w);
    let (float, b) = c.texture(name, false, w);
    (int, float, a.into_iter().chain(b).collect())
}

fn slot() -> &'static RwLock<Option<Arc<Config>>> {
    CONFIG.get_or_init(|| RwLock::new(None))
}

/// The config textures are read through: as [`set`], else `$OCIO`, else
/// Imago's.
pub fn get() -> Arc<Config> {
    if let Some(c) = slot().read().unwrap_or_else(|e| e.into_inner()).as_ref() {
        return c.clone();
    }
    let c = Arc::new(from_env());
    *slot().write().unwrap_or_else(|e| e.into_inner()) = Some(c.clone());
    c
}

/// Read textures through the config at `path`, or the config text `yaml`
/// (Imago gives its own). An error keeps the one before.
pub fn set(path: Option<&str>, yaml: Option<&str>) -> Result<(), String> {
    let c = match (path, yaml) {
        (Some(p), _) => Config::new(ocio::Config::create_from_file(p).map_err(|e| format!("{p}: {e}"))?, p.to_string()),
        (None, Some(y)) => Config::new(ocio::Config::create_from_str(y).map_err(|e| format!("OCIO config: {e}"))?, "given".into()),
        (None, None) => from_env(),
    };
    *slot().write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(c));
    Ok(())
}

fn from_env() -> Config {
    if let Some(p) = std::env::var("OCIO").ok().filter(|p| !p.is_empty()) {
        match ocio::Config::create_from_file(&p) {
            Ok(c) => return Config::new(c, p),
            Err(e) => eprintln!("rray: $OCIO {p}: {e}; Imago's config instead"),
        }
    }
    Config::new(ocio::Config::create_from_str(IMAGO_CONFIG).expect("Imago's config loads"), "Imago's (built in)".into())
}

impl Config {
    fn new(config: ocio::Config, source: String) -> Config {
        Config { config, source, made: Mutex::new(HashMap::new()) }
    }

    /// The config's space for `working`, by its usual names and aliases.
    pub fn working_name(&self, working: ColorSpace) -> Option<String> {
        let names: &[&str] = match working {
            ColorSpace::AcesCg => &["ACEScg", "acescg", "lin_ap1", "lin_ap1_scene", "ACES - ACEScg"],
            ColorSpace::LinRec709 => &["Linear Rec.709 (sRGB)", "lin_rec709", "lin_srgb", "lin_rec709_scene", "Utility - Linear - sRGB"],
            ColorSpace::Aces2065 => &["ACES2065-1", "aces2065-1", "lin_ap0", "ACES - ACES2065-1"],
        };
        names.iter().find_map(|n| self.config.get_color_space(n)).map(|cs| cs.name().to_string())
    }

    /// The space renders are in: the `rendering` role, else `scene_linear`.
    pub fn rendering(&self) -> String {
        let r = self.config.role_color_space("rendering");
        if r.is_empty() { self.config.role_color_space("scene_linear") } else { r }.to_string()
    }

    /// 8/16-bit textures' space: sRGB texture by its usual names, else the
    /// `texture_paint` role (as Imago's).
    pub fn texture_space(&self) -> Option<String> {
        ["srgb_texture", "sRGB - Texture", "Utility - sRGB - Texture", "srgb_tx", "sRGB Encoded Rec.709 (sRGB)"]
            .iter()
            .find_map(|n| self.config.get_color_space(n))
            .map(|cs| cs.name().to_string())
            .or_else(|| {
                let r = self.config.role_color_space("texture_paint");
                (!r.is_empty()).then(|| r.to_string())
            })
    }

    /// The transform for a texture in colour space `name` (empty or `auto`:
    /// Auto) into `working`, its file 8/16-bit (`integer`) or float; and a note
    /// when it could not be followed exactly.
    pub fn texture(&self, name: &str, integer: bool, working: ColorSpace) -> (Transform, Option<String>) {
        let key = (name.to_string(), integer, working);
        if let Some(t) = self.made.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
            return t.clone();
        }
        let t = self.work_out(name, integer, working);
        self.made.lock().unwrap_or_else(|e| e.into_inner()).insert(key, t.clone());
        t
    }

    fn work_out(&self, name: &str, integer: bool, working: ColorSpace) -> (Transform, Option<String>) {
        let name = name.trim();
        let auto = name.is_empty() || name.eq_ignore_ascii_case("auto");
        let from = if auto {
            if integer { self.texture_space() } else { Some(self.rendering()) }
        } else {
            self.config.get_color_space(name).map(|cs| cs.name().to_string())
        };
        let Some(from) = from else {
            return (fallback(name, integer, working), Some(format!("colour space {name:?} not in the OCIO config ({}): read by its name", self.source)));
        };
        if self.config.get_color_space(&from).is_some_and(|cs| cs.is_data()) {
            return (Transform::NONE, None);
        }
        let Some(to) = self.working_name(working) else {
            return (fallback(name, integer, working), Some(format!("no {} in the OCIO config ({})", working.label(), self.source)));
        };
        if from == to {
            return (Transform::NONE, None);
        }
        let p = match self.config.get_processor(&from, &to) {
            Ok(p) => p.default_cpu_processor(),
            Err(e) => return (fallback(name, integer, working), Some(format!("{from} to {to}: {e}"))),
        };
        let f = |c: [f32; 3]| {
            let mut c = c;
            p.apply_rgb(&mut c);
            c
        };
        // Linear: a matrix as it is; else after the sRGB curve (sRGB
        // textures); else the nearer of the two, noted
        if let Some(m) = matrix_of(&f) {
            return (Transform { srgb: false, matrix: nonidentity(m) }, None);
        }
        let g = |c: [f32; 3]| f(c.map(srgb_encode));
        if let Some(m) = matrix_of(&g) {
            return (Transform { srgb: true, matrix: nonidentity(m) }, None);
        }
        let m = probe(&g);
        (
            Transform { srgb: true, matrix: nonidentity(m) },
            Some(format!("{from} is not a matrix from linear or sRGB: approximated (its primaries)")),
        )
    }
}

/// The matrix `f` is, if it is one over [0, 1] (to a thousandth).
fn matrix_of(f: &dyn Fn([f32; 3]) -> [f32; 3]) -> Option<[[f32; 3]; 3]> {
    let m = probe(f);
    let tests = [[0.18, 0.18, 0.18], [0.9, 0.2, 0.05], [0.03, 0.6, 0.4], [0.5, 0.5, 0.9]];
    for t in tests {
        let got = f(t);
        let want = [0, 1, 2].map(|r| m[r][0] * t[0] + m[r][1] * t[1] + m[r][2] * t[2]);
        if (0..3).any(|k| (got[k] - want[k]).abs() > 1e-3 * want[k].abs().max(0.01)) {
            return None;
        }
    }
    Some(m)
}

/// `f`'s columns: what it makes of red, green and blue.
fn probe(f: &dyn Fn([f32; 3]) -> [f32; 3]) -> [[f32; 3]; 3] {
    let cols = [f([1.0, 0.0, 0.0]), f([0.0, 1.0, 0.0]), f([0.0, 0.0, 1.0])];
    [0, 1, 2].map(|r| [cols[0][r], cols[1][r], cols[2][r]])
}

fn nonidentity(m: [[f32; 3]; 3]) -> Option<[[f32; 3]; 3]> {
    let id = (0..3).all(|r| (0..3).all(|c| (m[r][c] - if r == c { 1.0 } else { 0.0 }).abs() < 1e-5));
    (!id).then_some(m)
}

/// Without the config's say: by the name (Rray's rule before), linear
/// Rec.709 primaries unless it names ACEScg or ACES2065-1.
fn fallback(name: &str, integer: bool, working: ColorSpace) -> Transform {
    let n = name.to_ascii_lowercase();
    let from = ColorSpace::parse(&n).unwrap_or(if n.contains("acescg") || n.contains("ap1") {
        ColorSpace::AcesCg
    } else if n.contains("aces2065") || n.contains("ap0") {
        ColorSpace::Aces2065
    } else {
        ColorSpace::LinRec709
    });
    let srgb = integer && !["raw", "lin", "acescg", "scene", "data", "utility"].iter().any(|t| n.contains(t));
    let m = crate::space::to_f32(&crate::conversion(from, working));
    Transform { srgb, matrix: nonidentity(m) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn imago() -> Config {
        Config::new(ocio::Config::create_from_str(IMAGO_CONFIG).unwrap(), "test".into())
    }

    /// Auto, as Arnold given Imago's config: float files in the rendering
    /// space (ACEScg: not converted), 8-bit files sRGB (decoded, Rec.709 to
    /// ACEScg).
    #[test]
    fn auto_follows_the_config() {
        let c = imago();
        let (t, note) = c.texture("", false, ColorSpace::AcesCg);
        assert_eq!((t, note), (Transform::NONE, None), "a float file is in ACEScg already");
        let (t, note) = c.texture("auto", true, ColorSpace::AcesCg);
        assert!(note.is_none(), "{note:?}");
        assert!(t.srgb);
        let m = t.matrix.expect("Rec.709 to ACEScg");
        let want = crate::space::to_f32(&crate::conversion(ColorSpace::LinRec709, ColorSpace::AcesCg));
        for r in 0..3 {
            for k in 0..3 {
                assert!((m[r][k] - want[r][k]).abs() < 2e-3, "{m:?} {want:?}");
            }
        }
    }

    /// A named space: linear Rec.709 a matrix, Raw nothing, an unknown name
    /// by its name, noted.
    #[test]
    fn named_spaces() {
        let c = imago();
        let (t, note) = c.texture("Linear Rec.709 (sRGB)", false, ColorSpace::AcesCg);
        assert!(note.is_none() && !t.srgb && t.matrix.is_some(), "{t:?} {note:?}");
        assert_eq!(c.texture("lin_rec709", false, ColorSpace::AcesCg).0, t, "by alias");
        assert_eq!(c.texture("Raw", true, ColorSpace::AcesCg), (Transform::NONE, None));
        assert_eq!(c.texture("ACEScg", true, ColorSpace::AcesCg), (Transform::NONE, None));
        let (t, note) = c.texture("no such space", true, ColorSpace::AcesCg);
        assert!(note.is_some() && t.srgb && t.matrix.is_some());
    }
}
