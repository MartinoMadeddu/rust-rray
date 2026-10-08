//! Colour spaces, conversion matrices and transfer functions.

/// A 3×3 matrix, row-major (applied to column vectors: `out = M · rgb`).
pub type M3 = [[f64; 3]; 3];

/// Linear RGB colour spaces rray works with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColorSpace {
    /// Linear Rec.709 / sRGB primaries, D65 white
    LinRec709,
    /// ACEScg: AP1 primaries, ACES white (≈ D60)
    AcesCg,
    /// ACES2065-1: AP0 primaries, ACES white
    Aces2065,
}

const D65: [f64; 2] = [0.3127, 0.3290];
const ACES_WHITE: [f64; 2] = [0.32168, 0.33767];

impl ColorSpace {
    pub const ALL: [ColorSpace; 3] = [ColorSpace::LinRec709, ColorSpace::AcesCg, ColorSpace::Aces2065];

    /// Short, stable name (also what [`ColorSpace::parse`] accepts first).
    pub fn name(self) -> &'static str {
        match self {
            ColorSpace::LinRec709 => "lin_rec709",
            ColorSpace::AcesCg => "acescg",
            ColorSpace::Aces2065 => "aces2065-1",
        }
    }

    /// Display label.
    pub fn label(self) -> &'static str {
        match self {
            ColorSpace::LinRec709 => "Linear Rec.709 (sRGB)",
            ColorSpace::AcesCg => "ACEScg",
            ColorSpace::Aces2065 => "ACES2065-1",
        }
    }

    /// From a name as used by rray, OCIO configs, MaterialX or USD (case-insensitive).
    pub fn parse(s: &str) -> Option<ColorSpace> {
        let s = s.trim().to_ascii_lowercase();
        Some(match s.as_str() {
            "lin_rec709" | "lin_srgb" | "linear" | "linear rec.709 (srgb)" | "scene-linear rec.709-srgb" | "lin_rec709_scene" | "rec709" => {
                ColorSpace::LinRec709
            }
            "acescg" | "lin_ap1" | "lin_ap1_scene" | "aces - acescg" => ColorSpace::AcesCg,
            "aces2065-1" | "aces2065" | "lin_ap0" | "aces" | "aces - aces2065-1" => ColorSpace::Aces2065,
            _ => return None,
        })
    }

    /// CIE xy chromaticities: (red, green, blue primaries, white point).
    pub fn chromaticities(self) -> ([[f64; 2]; 3], [f64; 2]) {
        self.primaries()
    }

    fn primaries(self) -> ([[f64; 2]; 3], [f64; 2]) {
        match self {
            ColorSpace::LinRec709 => ([[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]], D65),
            ColorSpace::AcesCg => ([[0.713, 0.293], [0.165, 0.830], [0.128, 0.044]], ACES_WHITE),
            ColorSpace::Aces2065 => ([[0.7347, 0.2653], [0.0, 1.0], [0.0001, -0.077]], ACES_WHITE),
        }
    }
}

fn xyz(c: [f64; 2]) -> [f64; 3] {
    [c[0] / c[1], 1.0, (1.0 - c[0] - c[1]) / c[1]]
}

fn mul_m(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn mul_v(a: &M3, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).map(|k| a[i][k] * v[k]).sum())
}

fn inverse(m: &M3) -> M3 {
    let [[a, b, c], [d, e, f], [g, h, i]] = *m;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    let s = 1.0 / det;
    [
        [(e * i - f * h) * s, (c * h - b * i) * s, (b * f - c * e) * s],
        [(f * g - d * i) * s, (a * i - c * g) * s, (c * d - a * f) * s],
        [(d * h - e * g) * s, (b * g - a * h) * s, (a * e - b * d) * s],
    ]
}

/// RGB → CIE XYZ for a colour space (from its primaries and white point).
pub fn rgb_to_xyz(cs: ColorSpace) -> M3 {
    let (p, w) = cs.primaries();
    let cols = [xyz(p[0]), xyz(p[1]), xyz(p[2])];
    let pm: M3 = std::array::from_fn(|i| std::array::from_fn(|j| cols[j][i]));
    let s = mul_v(&inverse(&pm), xyz(w));
    std::array::from_fn(|i| std::array::from_fn(|j| pm[i][j] * s[j]))
}

/// Bradford chromatic adaptation between two white points (xy).
fn bradford(src: [f64; 2], dst: [f64; 2]) -> M3 {
    const MA: M3 = [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]];
    let (s, d) = (mul_v(&MA, xyz(src)), mul_v(&MA, xyz(dst)));
    let scale: M3 = [[d[0] / s[0], 0.0, 0.0], [0.0, d[1] / s[1], 0.0], [0.0, 0.0, d[2] / s[2]]];
    mul_m(&inverse(&MA), &mul_m(&scale, &MA))
}

/// The matrix converting linear RGB in `from` to linear RGB in `to` (Bradford
/// adaptation between white points, as the ACES / OCIO configs do).
pub fn conversion(from: ColorSpace, to: ColorSpace) -> M3 {
    if from == to {
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let (_, wf) = from.primaries();
    let (_, wt) = to.primaries();
    let to_xyz = rgb_to_xyz(from);
    let adapt = if wf == wt { [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] } else { bradford(wf, wt) };
    mul_m(&inverse(&rgb_to_xyz(to)), &mul_m(&adapt, &to_xyz))
}

/// Apply a conversion matrix to an RGB value.
#[inline]
pub fn apply(m: &M3, c: [f32; 3]) -> [f32; 3] {
    let v = [c[0] as f64, c[1] as f64, c[2] as f64];
    let r = mul_v(m, v);
    [r[0] as f32, r[1] as f32, r[2] as f32]
}

/// The same matrix in f32, for hot loops.
pub fn to_f32(m: &M3) -> [[f32; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| m[i][j] as f32))
}

/// sRGB opto-electronic transfer function (IEC 61966-2-1): linear → encoded.
#[inline]
pub fn srgb_encode(v: f32) -> f32 {
    if v <= 0.003_130_8 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    }
}

/// sRGB electro-optical transfer function: encoded → linear.
#[inline]
pub fn srgb_decode(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: &M3, b: &M3, tol: f64) -> bool {
        (0..3).all(|i| (0..3).all(|j| (a[i][j] - b[i][j]).abs() < tol))
    }

    #[test]
    fn rec709_to_acescg_matches_published_bradford() {
        let m = conversion(ColorSpace::LinRec709, ColorSpace::AcesCg);
        let known = [[0.6130974, 0.3395229, 0.0473793], [0.0701942, 0.9163556, 0.0134502], [0.0206156, 0.1095698, 0.8698146]];
        assert!(close(&m, &known, 1e-5), "{m:?}");
    }

    #[test]
    fn acescg_to_aces2065_matches_published() {
        let m = conversion(ColorSpace::AcesCg, ColorSpace::Aces2065);
        let known = [[0.6954522, 0.1406787, 0.1638690], [0.0447946, 0.8596711, 0.0955343], [-0.0055259, 0.0040253, 1.0015006]];
        assert!(close(&m, &known, 1e-5), "{m:?}");
    }

    #[test]
    fn white_maps_to_white_and_round_trips() {
        for a in ColorSpace::ALL {
            for b in ColorSpace::ALL {
                let m = conversion(a, b);
                let w = apply(&m, [1.0, 1.0, 1.0]);
                assert!(w.iter().all(|x| (x - 1.0).abs() < 1e-5), "{a:?}->{b:?} {w:?}");
                let back = apply(&conversion(b, a), apply(&m, [0.2, 0.5, 0.8]));
                assert!((back[0] - 0.2).abs() < 1e-5 && (back[1] - 0.5).abs() < 1e-5 && (back[2] - 0.8).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn srgb_round_trip_and_names() {
        for v in [0.0f32, 0.001, 0.2, 0.5, 1.0] {
            assert!((srgb_decode(srgb_encode(v)) - v).abs() < 1e-5);
        }
        assert_eq!(ColorSpace::parse("ACEScg"), Some(ColorSpace::AcesCg));
        assert_eq!(ColorSpace::parse("lin_rec709"), Some(ColorSpace::LinRec709));
        assert_eq!(ColorSpace::parse("nope"), None);
    }
}
