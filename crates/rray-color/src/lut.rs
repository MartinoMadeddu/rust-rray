//! `.cube` LUTs: the Resolve format (an optional 1D shaper followed by a 3D table,
//! with `LUT_1D_INPUT_RANGE` / `LUT_3D_INPUT_RANGE`) and the Adobe format
//! (`DOMAIN_MIN` / `DOMAIN_MAX`). 3D tables are applied with tetrahedral
//! interpolation, as OCIO does.

use std::path::Path;

/// A loaded `.cube` LUT: an optional per-channel 1D shaper, then an optional 3D table.
#[derive(Clone, Debug)]
pub struct Lut {
    pub title: String,
    /// 1D shaper entries (RGB per entry) and its input range
    shaper: Vec<[f32; 3]>,
    shaper_range: ([f32; 3], [f32; 3]),
    /// 3D table (red fastest), its size and input range
    cube: Vec<[f32; 3]>,
    size: usize,
    cube_range: ([f32; 3], [f32; 3]),
}

impl Lut {
    pub fn load(path: &Path) -> Result<Lut, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Lut::parse(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn parse(text: &str) -> Result<Lut, String> {
        let (mut n1, mut n3) = (0usize, 0usize);
        let mut title = String::new();
        let mut r1 = ([0.0f32; 3], [1.0f32; 3]);
        let mut r3 = ([0.0f32; 3], [1.0f32; 3]);
        let mut data: Vec<[f32; 3]> = Vec::new();
        for (ln, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut it = line.split_whitespace();
            let key = it.next().unwrap_or("");
            let nums = |it: std::str::SplitWhitespace| -> Result<Vec<f32>, String> {
                it.map(|t| t.parse::<f32>().map_err(|_| format!("line {}: bad number `{t}`", ln + 1))).collect()
            };
            match key {
                "TITLE" => title = line[5..].trim().trim_matches('"').to_string(),
                "LUT_1D_SIZE" => n1 = nums(it)?.first().copied().unwrap_or(0.0) as usize,
                "LUT_3D_SIZE" => n3 = nums(it)?.first().copied().unwrap_or(0.0) as usize,
                "LUT_1D_INPUT_RANGE" | "LUT_3D_INPUT_RANGE" => {
                    let v = nums(it)?;
                    if v.len() < 2 {
                        return Err(format!("line {}: {key} needs two numbers", ln + 1));
                    }
                    let r = ([v[0]; 3], [v[1]; 3]);
                    if key == "LUT_1D_INPUT_RANGE" {
                        r1 = r;
                    } else {
                        r3 = r;
                    }
                }
                "DOMAIN_MIN" | "DOMAIN_MAX" => {
                    let v = nums(it)?;
                    if v.len() < 3 {
                        return Err(format!("line {}: {key} needs three numbers", ln + 1));
                    }
                    let d = [v[0], v[1], v[2]];
                    // Adobe: the domain applies to whichever table the file holds
                    if key == "DOMAIN_MIN" {
                        r1.0 = d;
                        r3.0 = d;
                    } else {
                        r1.1 = d;
                        r3.1 = d;
                    }
                }
                _ if key.starts_with(|c: char| c == '-' || c == '.' || c.is_ascii_digit()) => {
                    let mut v = vec![key.parse::<f32>().map_err(|_| format!("line {}: bad number `{key}`", ln + 1))?];
                    v.extend(nums(it)?);
                    if v.len() != 3 {
                        return Err(format!("line {}: expected 3 values", ln + 1));
                    }
                    data.push([v[0], v[1], v[2]]);
                }
                _ => {} // other keywords (e.g. LUT_IN_VIDEO_RANGE) ignored
            }
        }
        if n1 == 0 && n3 == 0 {
            return Err("no LUT_1D_SIZE or LUT_3D_SIZE".into());
        }
        let need = n1 + n3 * n3 * n3;
        if data.len() != need {
            return Err(format!("expected {need} entries, found {}", data.len()));
        }
        let cube = data.split_off(n1);
        Ok(Lut { title, shaper: data, shaper_range: r1, cube, size: n3, cube_range: r3 })
    }

    /// 3D table size (0 when the LUT is 1D only).
    pub fn cube_size(&self) -> usize {
        self.size
    }

    #[inline]
    fn shaper_at(&self, c: usize, x: f32) -> f32 {
        let n = self.shaper.len();
        let (lo, hi) = (self.shaper_range.0[c], self.shaper_range.1[c]);
        let t = (((x - lo) / (hi - lo)).clamp(0.0, 1.0)) * (n - 1) as f32;
        let i = (t as usize).min(n - 2);
        let f = t - i as f32;
        self.shaper[i][c] + (self.shaper[i + 1][c] - self.shaper[i][c]) * f
    }

    #[inline]
    fn at(&self, r: usize, g: usize, b: usize) -> [f32; 3] {
        self.cube[r + self.size * (g + self.size * b)]
    }

    /// Apply to an RGB value: shaper (if any), then the 3D table (if any).
    pub fn apply(&self, rgb: [f32; 3]) -> [f32; 3] {
        let mut v = rgb;
        if self.shaper.len() >= 2 {
            v = [self.shaper_at(0, v[0]), self.shaper_at(1, v[1]), self.shaper_at(2, v[2])];
        }
        if self.size < 2 {
            return v;
        }
        let n = self.size;
        let s = (n - 1) as f32;
        let mut idx = [0usize; 3];
        let mut fr = [0f32; 3];
        for c in 0..3 {
            let (lo, hi) = (self.cube_range.0[c], self.cube_range.1[c]);
            let t = ((v[c] - lo) / (hi - lo)).clamp(0.0, 1.0) * s;
            let i = (t as usize).min(n - 2);
            idx[c] = i;
            fr[c] = t - i as f32;
        }
        let [r, g, b] = idx;
        let [fr, fg, fb] = fr;
        let c000 = self.at(r, g, b);
        let c111 = self.at(r + 1, g + 1, b + 1);
        let lerp3 = |a: [f32; 3], d: [f32; 3], w: f32| [a[0] + d[0] * w, a[1] + d[1] * w, a[2] + d[2] * w];
        let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        // Tetrahedral interpolation: the cube is split into six tetrahedra by the
        // order of the fractional coordinates
        let (p1, p2, w1, w2, w3) = if fr > fg {
            if fg > fb {
                (self.at(r + 1, g, b), self.at(r + 1, g + 1, b), fr, fg, fb)
            } else if fr > fb {
                (self.at(r + 1, g, b), self.at(r + 1, g, b + 1), fr, fb, fg)
            } else {
                (self.at(r, g, b + 1), self.at(r + 1, g, b + 1), fb, fr, fg)
            }
        } else if fb > fg {
            (self.at(r, g, b + 1), self.at(r, g + 1, b + 1), fb, fg, fr)
        } else if fb > fr {
            (self.at(r, g + 1, b), self.at(r, g + 1, b + 1), fg, fb, fr)
        } else {
            (self.at(r, g + 1, b), self.at(r + 1, g + 1, b), fg, fr, fb)
        };
        let out = lerp3(c000, sub(p1, c000), w1);
        let out = lerp3(out, sub(p2, p1), w2);
        lerp3(out, sub(c111, p2), w3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An identity 3D LUT of size n (red fastest), optionally with a shaper.
    fn identity(n: usize, shaper: Option<(usize, f32, f32)>) -> String {
        let mut s = String::from("TITLE \"identity\"\n");
        if let Some((m, lo, hi)) = shaper {
            // A linear shaper mapping [lo, hi] to [0, 1]
            s += &format!("LUT_1D_SIZE {m}\nLUT_1D_INPUT_RANGE {lo} {hi}\n");
        }
        s += &format!("LUT_3D_SIZE {n}\n");
        if let Some((m, _, _)) = shaper {
            for i in 0..m {
                let t = i as f32 / (m - 1) as f32;
                s += &format!("{t} {t} {t}\n");
            }
        }
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    let f = |i: usize| i as f32 / (n - 1) as f32;
                    s += &format!("{} {} {}\n", f(r), f(g), f(b));
                }
            }
        }
        s
    }

    #[test]
    fn identity_cube_reproduces_inputs() {
        let lut = Lut::parse(&identity(5, None)).unwrap();
        for v in [[0.0, 0.0, 0.0], [0.13, 0.57, 0.91], [1.0, 0.5, 0.25], [0.333, 0.333, 0.333]] {
            let o = lut.apply(v);
            assert!((0..3).all(|c| (o[c] - v[c]).abs() < 1e-5), "{v:?} -> {o:?}");
        }
    }

    #[test]
    fn shaper_and_ranges() {
        // Shaper maps [0, 4] to [0, 1]; the identity cube then returns the shaped value
        let lut = Lut::parse(&identity(3, Some((16, 0.0, 4.0)))).unwrap();
        let o = lut.apply([2.0, 1.0, 4.0]);
        assert!((o[0] - 0.5).abs() < 1e-5 && (o[1] - 0.25).abs() < 1e-5 && (o[2] - 1.0).abs() < 1e-5, "{o:?}");
        // Out of range clamps
        let o = lut.apply([-1.0, 9.0, 0.0]);
        assert!(o[0].abs() < 1e-6 && (o[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn tetrahedral_is_exact_for_affine_tables() {
        // A table holding an affine function of the input is reproduced exactly
        let n = 4;
        let mut s = format!("LUT_3D_SIZE {n}\n");
        let f = |r: f32, g: f32, b: f32| [0.2 * r + 0.5 * g + 0.1, 0.7 * b + 0.3 * r, 0.9 * g - 0.1 * b + 0.05];
        for b in 0..n {
            for g in 0..n {
                for r in 0..n {
                    let k = |i: usize| i as f32 / (n - 1) as f32;
                    let v = f(k(r), k(g), k(b));
                    s += &format!("{} {} {}\n", v[0], v[1], v[2]);
                }
            }
        }
        let lut = Lut::parse(&s).unwrap();
        for v in [[0.1f32, 0.2, 0.3], [0.9, 0.05, 0.6], [0.5, 0.5, 0.5], [0.77, 0.41, 0.12]] {
            let (o, e) = (lut.apply(v), f(v[0], v[1], v[2]));
            assert!((0..3).all(|c| (o[c] - e[c]).abs() < 1e-5), "{v:?}: {o:?} vs {e:?}");
        }
    }

    #[test]
    fn errors() {
        assert!(Lut::parse("LUT_3D_SIZE 2\n0 0 0\n").is_err());
        assert!(Lut::parse("# nothing\n").is_err());
    }
}
