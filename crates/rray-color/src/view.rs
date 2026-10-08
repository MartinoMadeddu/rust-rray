//! Display views: how linear, scene-referred pixels in the working space become
//! display-encoded values.
//!
//! Built in: **sRGB** (convert to linear Rec.709, clamp, sRGB-encode) and **Raw**.
//! Others come from LUTs baked with OCIO (`tools/bake_aces_luts.py`) and listed in a
//! `views.txt` manifest in the colour folder, one per line:
//!
//! ```text
//! # name | file (relative to the manifest) | the LUT's input colour space
//! ACES 2.0 - SDR 100 nits (sRGB) | aces/aces20_sdr_srgb.cube | acescg
//! ```

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use crate::lut::Lut;
use crate::space::{conversion, srgb_encode, to_f32, ColorSpace};

/// What a view does.
#[derive(Debug)]
pub enum ViewKind {
    /// Values shown as they are (data, debugging)
    Raw,
    /// Linear Rec.709, clamped, sRGB-encoded (a plain display, no tone mapping)
    Srgb,
    /// A baked LUT from `input` space to display-encoded values (loaded on first use)
    Lut { path: PathBuf, input: ColorSpace, lut: OnceLock<Result<Arc<Lut>, String>> },
}

#[derive(Debug)]
pub struct View {
    pub name: String,
    pub kind: ViewKind,
}

impl View {
    pub fn srgb() -> View {
        View { name: "sRGB".into(), kind: ViewKind::Srgb }
    }

    pub fn raw() -> View {
        View { name: "Raw".into(), kind: ViewKind::Raw }
    }

    /// The LUT, loading it on first use (`Err` if the file is missing or invalid).
    pub fn lut(&self) -> Option<Result<Arc<Lut>, String>> {
        match &self.kind {
            ViewKind::Lut { path, lut, .. } => Some(lut.get_or_init(|| Lut::load(path).map(Arc::new)).clone()),
            _ => None,
        }
    }

    /// Prepare to display pixels rendered in `working` (matrices resolved, LUT
    /// loaded). A LUT that can't be loaded falls back to plain sRGB.
    pub fn prepare(&self, working: ColorSpace) -> Prepared {
        match &self.kind {
            ViewKind::Raw => Prepared::Raw,
            ViewKind::Srgb => Prepared::Srgb(to_f32(&conversion(working, ColorSpace::LinRec709))),
            ViewKind::Lut { input, .. } => match self.lut() {
                Some(Ok(lut)) => Prepared::Lut(to_f32(&conversion(working, *input)), lut),
                _ => Prepared::Srgb(to_f32(&conversion(working, ColorSpace::LinRec709))),
            },
        }
    }
}

/// A view ready to apply: linear working-space RGB → display-encoded RGB in [0, 1].
#[derive(Clone)]
pub enum Prepared {
    Raw,
    Srgb([[f32; 3]; 3]),
    Lut([[f32; 3]; 3], Arc<Lut>),
}

#[inline]
fn mul(m: &[[f32; 3]; 3], c: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|i| m[i][0] * c[0] + m[i][1] * c[1] + m[i][2] * c[2])
}

impl Prepared {
    #[inline]
    pub fn apply(&self, rgb: [f32; 3]) -> [f32; 3] {
        match self {
            Prepared::Raw => rgb.map(|v| v.clamp(0.0, 1.0)),
            Prepared::Srgb(m) => mul(m, rgb).map(|v| srgb_encode(v.clamp(0.0, 1.0))),
            Prepared::Lut(m, lut) => lut.apply(mul(m, rgb)).map(|v| v.clamp(0.0, 1.0)),
        }
    }
}

/// The available views: built-ins, then those in the colour folder's manifest.
#[derive(Debug)]
pub struct Views {
    pub views: Vec<Arc<View>>,
    /// The colour folder found, if any
    pub dir: Option<PathBuf>,
    /// Manifest problems (bad lines, missing files)
    pub warnings: Vec<String>,
}

impl Views {
    /// Built-ins plus the manifest in the colour folder: `$RRAY_COLOR_DIR`, else a
    /// `color/` folder next to the executable or up to four folders above it, else
    /// the repository's `color/` (development builds).
    pub fn load() -> Views {
        Views::load_from(find_color_dir())
    }

    pub fn load_from(dir: Option<PathBuf>) -> Views {
        let mut views = vec![Arc::new(View::srgb()), Arc::new(View::raw())];
        let mut warnings = Vec::new();
        if let Some(d) = &dir {
            let manifest = d.join("views.txt");
            match std::fs::read_to_string(&manifest) {
                Ok(text) => {
                    for (ln, line) in text.lines().enumerate() {
                        let line = line.trim();
                        if line.is_empty() || line.starts_with('#') {
                            continue;
                        }
                        let parts: Vec<&str> = line.split('|').map(str::trim).collect();
                        if parts.len() != 3 {
                            warnings.push(format!("views.txt line {}: expected `name | file | input space`", ln + 1));
                            continue;
                        }
                        let Some(input) = ColorSpace::parse(parts[2]) else {
                            warnings.push(format!("views.txt line {}: unknown colour space `{}`", ln + 1, parts[2]));
                            continue;
                        };
                        let path = d.join(parts[1]);
                        if !path.exists() {
                            warnings.push(format!("views.txt line {}: {} not found", ln + 1, path.display()));
                            continue;
                        }
                        views.push(Arc::new(View { name: parts[0].to_string(), kind: ViewKind::Lut { path, input, lut: OnceLock::new() } }));
                    }
                }
                Err(_) => warnings.push(format!("no views.txt in {} (run tools/bake_aces_luts.py to bake the ACES views)", d.display())),
            }
        }
        Views { views, dir, warnings }
    }

    /// A view by name: exact (case-insensitive), else the first containing `name`.
    pub fn find(&self, name: &str) -> Option<Arc<View>> {
        let n = name.to_ascii_lowercase();
        self.views
            .iter()
            .find(|v| v.name.to_ascii_lowercase() == n)
            .or_else(|| self.views.iter().find(|v| v.name.to_ascii_lowercase().contains(&n)))
            .cloned()
    }

    /// The preferred default for viewing renders: ACES 2.0 SDR Rec.709 if baked, else
    /// ACES 1.0 SDR Rec.709, else any ACES view, else plain sRGB.
    pub fn preferred(&self) -> Arc<View> {
        let has = |v: &View, s: &str| v.name.to_ascii_lowercase().contains(s);
        let find = |p: &dyn Fn(&View) -> bool| self.views.iter().find(|v| p(v)).cloned();
        find(&|v| has(v, "aces 2") && has(v, "sdr") && has(v, "rec.709"))
            .or_else(|| find(&|v| has(v, "aces") && has(v, "sdr") && has(v, "rec.709")))
            .or_else(|| find(&|v| has(v, "aces")))
            .unwrap_or_else(|| self.views[0].clone())
    }
}

fn find_color_dir() -> Option<PathBuf> {
    let ok = |p: &Path| p.join("views.txt").exists();
    if let Ok(d) = std::env::var("RRAY_COLOR_DIR") {
        let p = PathBuf::from(d);
        if ok(&p) {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        let mut dir = exe.parent().map(Path::to_path_buf);
        for _ in 0..5 {
            let Some(d) = dir else { break };
            if ok(&d.join("color")) {
                return Some(d.join("color"));
            }
            dir = d.parent().map(Path::to_path_buf);
        }
    }
    let dev = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../../color"));
    ok(&dev).then_some(dev)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtins_and_srgb() {
        let v = Views::load_from(None);
        assert_eq!(v.views.len(), 2);
        assert_eq!(v.find("srgb").unwrap().name, "sRGB");
        assert_eq!(v.preferred().name, "sRGB");
        let p = View::srgb().prepare(ColorSpace::LinRec709);
        let o = p.apply([0.18, 1.0, 2.0]);
        assert!((o[0] - srgb_encode(0.18)).abs() < 1e-5 && (o[1] - 1.0).abs() < 1e-6 && (o[2] - 1.0).abs() < 1e-6);
        // From ACEScg: grey stays grey
        let g = View::srgb().prepare(ColorSpace::AcesCg).apply([0.18, 0.18, 0.18]);
        assert!((g[0] - g[1]).abs() < 1e-4 && (g[1] - g[2]).abs() < 1e-4);
    }

    #[test]
    fn manifest() {
        let dir = std::env::temp_dir().join(format!("rray_color_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // A 2³ identity LUT
        let mut cube = String::from("LUT_3D_SIZE 2\n");
        for b in 0..2 {
            for g in 0..2 {
                for r in 0..2 {
                    cube += &format!("{r} {g} {b}\n");
                }
            }
        }
        std::fs::write(dir.join("id.cube"), cube).unwrap();
        std::fs::write(
            dir.join("views.txt"),
            "# test\nACES 2.0 - SDR 100 nits (sRGB) | id.cube | acescg\nbroken line\nMissing | nope.cube | acescg\nBad | id.cube | xyz\n",
        )
        .unwrap();
        let v = Views::load_from(Some(dir.clone()));
        assert_eq!(v.views.len(), 3);
        assert_eq!(v.warnings.len(), 3);
        assert!(v.preferred().name.starts_with("ACES 2.0"), "falls back to any ACES view");
        let p = v.find("aces 2.0").unwrap().prepare(ColorSpace::AcesCg);
        let o = p.apply([0.25, 0.5, 0.75]);
        assert!((o[0] - 0.25).abs() < 1e-5 && (o[2] - 0.75).abs() < 1e-5);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
