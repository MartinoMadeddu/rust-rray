//! General layered BSDF, built from MaterialX pbrlib closure trees.
//!
//! A closure tree (lobes combined by `layer`, `mix`, `add`, `multiply`) is
//! flattened at each hit into a list of weighted lobes, as MaterialX's reference
//! code generators do:
//!
//! * `mix(fg, bg, t)`: fg weighted by t, bg by 1 − t
//! * `add(a, b)`: both
//! * `multiply(bsdf, w)`: weight scaled by w
//! * `layer(top, base)`: the base is attenuated by the top's directional albedo
//!   at the view direction (albedo scaling, as in our OpenPBR stack)
//!
//! Lobes with (near-)zero weight are dropped before any evaluation. Sampling
//! picks a lobe by its estimated reflectance at the view direction and
//! MIS-combines all lobes, like the OpenPBR stack.
//!
//! Lobes: EON diffuse (Oren-Nayar / Burley / subsurface), rough dielectric
//! (reflection, transmission or both, with thin film), rough conductor with exact
//! complex-IOR Fresnel (and thin film), generalized Schlick, Charlie sheen,
//! translucent. Approximations: Burley and subsurface use the EON diffuse lobe;
//! generalized Schlick transmission is not supported yet (reflection only).
//!
//! Per-lobe normals: a lobe whose `normal` input is connected (e.g. a normal
//! map) gets its own shading frame; it's evaluated and sampled there, while the
//! directions the integrator sees stay in the main shading frame.

use super::fresnel::{self, FilmBase};
use super::microfacet::{self, Ggx};
use super::tables::tables;
use super::point::LobeClass;
use super::{diffuse, fuzz, Frame};
use crate::geom::V3;
use rray_shade::{Closure, Scatter, Surface, V4};
use std::f32::consts::PI;

pub const MAX_LOBES: usize = 12;
/// Lobes contributing less than this (max channel of their weight) are dropped
const MIN_WEIGHT: f32 = 1e-4;

#[derive(Clone, Copy, Debug)]
struct Film {
    thickness_um: f32,
    ior: f32,
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    Diffuse { color: V3, sigma: f32 },
    Dielectric { eta: f32, tint: V3, ggx: Ggx, scatter: Scatter, film: Option<Film> },
    Conductor { eta: V3, k: V3, ggx: Ggx, film: Option<Film> },
    Schlick { c0: V3, c90: V3, exponent: f32, ggx: Ggx },
    Sheen { color: V3, roughness: f32 },
    Translucent { color: V3 },
    /// The hair lobe: its parameters are `Layered::hair` (one per point)
    Hair,
}

#[derive(Clone, Copy, Debug)]
struct Lobe {
    kind: Kind,
    weight: V3,
    /// Sampling probability
    prob: f32,
    /// The lobe's own frame (in main-frame coordinates) for a per-lobe normal
    frame: Option<Frame>,
    /// View direction in the lobe's frame
    wo: V3,
    /// Its shading AOV (`TAG_*`)
    tag: u8,
}

/// Shading AOV tags, as [`crate::film::aov::SHADING`] orders them; a
/// dielectric's refraction goes to transmission (2) whatever its tag.
const TAG_DIFFUSE: u8 = 0;
const TAG_SPECULAR: u8 = 1;
const TAG_SSS: u8 = 3;
const TAG_COAT: u8 = 4;
const TAG_SHEEN: u8 = 5;

impl Lobe {
    #[inline]
    fn to_lobe(&self, v: &V3) -> V3 {
        match &self.frame {
            Some(f) => f.to_local(v),
            None => *v,
        }
    }

    #[inline]
    fn from_lobe(&self, v: &V3) -> V3 {
        match &self.frame {
            Some(f) => f.to_world(v),
            None => *v,
        }
    }
}

/// A flattened closure tree at one shading point (local frame, z = normal).
#[derive(Clone, Copy, Debug)]
pub struct Layered {
    lobes: [Lobe; MAX_LOBES],
    n: usize,
    wo: V3,
    /// Lobes dropped because the list was full
    pub overflow: u32,
    /// While flattening: inside the top of a layer over other layers (a coat)
    in_coat: u8,
    /// The hair lobe's fibre, if any (`Kind::Hair`)
    pub hair: Option<super::hair::Hair>,
    /// The curve's fibre (tangent, facing normal, h) in this frame
    fibre: Option<(V3, V3, f32)>,
    /// Hair lobes widened (indirect bounces)
    soft_hair: bool,
    /// Hair averaged across the fibre (far field)
    spread_hair: bool,
    /// Subsurface by random walk (else a diffuse lobe)
    walk: bool,
    /// The subsurface part, for the walk
    pub subsurface: Option<super::subsurface::Subsurface>,
    /// The sampling estimate of every lobe but the diffuse ones (luminance
    /// of their reflectance at the view): what a subsurface walk is weighed
    /// against, with the diffuse albedo
    pub glossy: f32,
}

#[inline]
fn v3(v: V4) -> V3 {
    V3::new(v[0], v[1], v[2])
}

#[inline]
fn lum(c: &V3) -> f32 {
    0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
}

/// Exact Fresnel reflectance of a conductor (complex IOR η + iκ), unpolarized.
fn fresnel_conductor(cos_i: f32, eta: f32, k: f32) -> f32 {
    let c = cos_i.clamp(0.0, 1.0);
    let (c2, s2) = (c * c, 1.0 - c * c);
    let t0 = eta * eta - k * k - s2;
    let a2b2 = (t0 * t0 + 4.0 * eta * eta * k * k).max(0.0).sqrt();
    let t1 = a2b2 + c2;
    let a = (0.5 * (a2b2 + t0)).max(0.0).sqrt();
    let t2 = 2.0 * c * a;
    let rs = (t1 - t2) / (t1 + t2).max(1e-12);
    let t3 = c2 * a2b2 + s2 * s2;
    let t4 = t2 * s2;
    let rp = rs * (t3 - t4) / (t3 + t4).max(1e-12);
    (0.5 * (rp + rs)).clamp(0.0, 1.0)
}

fn fresnel_conductor_rgb(cos_i: f32, eta: &V3, k: &V3, film: Option<Film>) -> V3 {
    let f = V3::new(fresnel_conductor(cos_i, eta.x, k.x), fresnel_conductor(cos_i, eta.y, k.y), fresnel_conductor(cos_i, eta.z, k.z));
    match film {
        Some(fl) => fresnel::thin_film(cos_i, 1.0, fl.ior, fl.thickness_um, FilmBase::Conductor(f)),
        None => f,
    }
}

fn fresnel_dielectric(cos_i: f32, eta: f32, film: Option<Film>) -> V3 {
    match film {
        Some(fl) => fresnel::thin_film(cos_i, 1.0, fl.ior, fl.thickness_um, FilmBase::Dielectric(eta)),
        None => V3::repeat(fresnel::dielectric(cos_i, eta)),
    }
}

/// GGX from a MaterialX roughness pair (already α along tangent / bitangent).
fn ggx_alpha(v: V4, regularize: bool) -> Ggx {
    let fix = |a: f32| {
        let a = a.clamp(1e-4, 1.0);
        // Path regularization (PBRT-v4 §13.4.1), same rule as the OpenPBR path
        if regularize && a < 0.3 {
            (2.0 * a).clamp(0.1, 0.3)
        } else {
            a
        }
    };
    Ggx { ax: fix(v[0]), ay: fix(v[1]) }
}

/// Roughness value the albedo tables are indexed by (r with α = r²).
#[inline]
fn table_roughness(g: &Ggx) -> f32 {
    (0.5 * (g.ax + g.ay)).max(0.0).sqrt().clamp(0.0, 1.0)
}

impl Layered {
    /// Flatten `surface` at a hit. `outs` are the program's output values, `wo`
    /// the view direction in the local frame, `front` whether the ray hit the
    /// outside (dielectric IORs flip inside), `regularize` roughens microfacet
    /// lobes (path regularization).
    /// `main` is the shading frame (world ↔ local), used to bring per-lobe
    /// world-space normals into the local frame.
    /// `fibre`: on a curve, its tangent, facing normal (world) and h.
    pub fn build(surface: &Surface, outs: &[V4], wo: V3, front: bool, regularize: bool, main: &Frame, fibre: Option<(V3, V3, f32)>, walk: bool, soft_hair: bool, spread_hair: bool) -> Layered {
        let empty = Lobe { kind: Kind::Translucent { color: V3::zeros() }, weight: V3::zeros(), prob: 0.0, frame: None, wo, tag: TAG_DIFFUSE };
        let fibre = fibre.map(|(t, n, h)| (main.to_local(&t), main.to_local(&n), h));
        let mut l = Layered { lobes: [empty; MAX_LOBES], n: 0, wo, overflow: 0, in_coat: 0, hair: None, fibre, walk, soft_hair, spread_hair, subsurface: None, glossy: 0.0 };
        if let Some(c) = &surface.bsdf {
            l.flatten(c, outs, V3::repeat(1.0), front, regularize, main);
        }
        // The walk enters through the dielectric over it, if there is one
        if let Some(s) = l.subsurface.as_mut() {
            s.entry = l.lobes[..l.n].iter().find_map(|lobe| match lobe.kind {
                Kind::Dielectric { eta, ggx, .. } => Some((eta, ggx)),
                _ => None,
            });
        }
        // Sampling probabilities from estimated reflectance at the view direction
        let mut total = 0.0;
        for i in 0..l.n {
            let a = match (&l.lobes[i].kind, &l.hair) {
                (Kind::Hair, Some(h)) => lum(&l.lobes[i].weight) * h.albedo(),
                (k, _) => lum(&l.lobes[i].weight.component_mul(&Self::albedo(k, &l.lobes[i].wo, true))).max(0.0),
            };
            l.lobes[i].prob = a;
            total += a;
            if !matches!((&l.lobes[i].kind, l.lobes[i].tag), (Kind::Diffuse { .. } | Kind::Translucent { .. }, TAG_DIFFUSE)) {
                l.glossy += a;
            }
        }
        if total > 0.0 {
            for lobe in &mut l.lobes[..l.n] {
                lobe.prob /= total;
            }
        } else if l.n > 0 {
            let p = 1.0 / l.n as f32;
            l.lobes[..l.n].iter_mut().for_each(|lobe| lobe.prob = p);
        }
        l
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    fn get(outs: &[V4], i: u16) -> V4 {
        outs.get(i as usize).copied().unwrap_or([0.0; 4])
    }

    fn push(&mut self, kind: Kind, weight: V3, normal: Option<V3>, tag: u8) {
        if weight.max() <= MIN_WEIGHT {
            return;
        }
        if self.n == MAX_LOBES {
            self.overflow += 1;
            return;
        }
        // Per-lobe normal (local coordinates): bent back toward the shading normal
        // just enough that the view direction stays above it
        let frame = normal.and_then(|n| {
            let mut n = n.try_normalize(1e-8)?;
            if n.z < 0.0 {
                n = -n;
            }
            for _ in 0..8 {
                if n.dot(&self.wo) >= 0.02 {
                    break;
                }
                n = (n + V3::z()).normalize();
            }
            (n.z < 0.9999).then(|| Frame::from_normal(n))
        });
        let wo = match &frame {
            Some(f) => f.to_local(&self.wo),
            None => self.wo,
        };
        self.lobes[self.n] = Lobe { kind, weight, prob: 0.0, frame, wo, tag };
        self.n += 1;
    }

    fn flatten(&mut self, c: &Closure, outs: &[V4], w: V3, front: bool, regularize: bool, main: &Frame) {
        if w.max() <= MIN_WEIGHT {
            return;
        }
        let g = |i: u16| Self::get(outs, i);
        let film = |t: u16, n: u16| {
            let thickness_nm = g(t)[0];
            (thickness_nm > 0.0).then(|| Film { thickness_um: thickness_nm / 1000.0, ior: g(n)[0].max(1.0) })
        };
        let scalar = |i: u16| g(i)[0].max(0.0);
        // A lobe's world-space normal output → local (main-frame) coordinates
        let lobe_n = |n: &Option<u16>| n.map(|i| main.to_local(&v3(g(i))));
        let shiny = if self.in_coat > 0 { TAG_COAT } else { TAG_SPECULAR };
        match c {
            Closure::Diffuse { weight, color, roughness, normal } => {
                let sigma = g(*roughness)[0].clamp(0.0, 1.0);
                self.push(Kind::Diffuse { color: v3(g(*color)).map(|x| x.max(0.0)), sigma }, w * scalar(*weight), lobe_n(normal), TAG_DIFFUSE);
            }
            // Subsurface: a diffuse lobe with its color until random-walk SSS exists
            Closure::ChiangHair { weight, tint_r, tint_tt, tint_trt, ior, roughness_r, roughness_tt, roughness_trt, cuticle_angle, absorption, medulla } => {
                // On a surface (no fibre): along the frame's x, across the middle
                let (t, n, h) = self.fibre.unwrap_or((V3::x(), V3::z(), 0.0));
                // Widened on indirect bounces: light through a groom found by
                // narrow lobes alone makes fireflies (as path regularization)
                let soft = self.soft_hair;
                let r2 = |i: u16| {
                    let [v, s] = [g(i)[0], g(i)[1]];
                    if soft { [v.max(super::hair::SOFT_V), s.max(super::hair::SOFT_S)] } else { [v, s] }
                };
                let p = super::hair::HairParams {
                    tint: [v3(g(*tint_r)), v3(g(*tint_tt)), v3(g(*tint_trt))].map(|c| c.map(|x| x.max(0.0))),
                    ior: g(*ior)[0],
                    roughness: [r2(*roughness_r), r2(*roughness_tt), r2(*roughness_trt)],
                    cuticle_angle: g(*cuticle_angle)[0],
                    absorption: v3(g(*absorption)),
                    medulla: g(*medulla)[0].clamp(0.0, 0.99),
                };
                if self.hair.is_none() {
                    self.hair = super::hair::Hair::new(&p, t, n, h, self.spread_hair);
                }
                if self.hair.is_some() {
                    self.push(Kind::Hair, w * scalar(*weight), None, TAG_SPECULAR);
                }
            }
            Closure::Subsurface { weight, color, radius, anisotropy, normal } => {
                let color = v3(g(*color)).map(|x| x.max(0.0));
                let weight = w * scalar(*weight);
                // From outside, a random walk (one per point: the first)
                if self.walk && front && self.subsurface.is_none() && weight.max() > MIN_WEIGHT {
                    self.subsurface = Some(super::subsurface::Subsurface {
                        weight,
                        color,
                        radius: v3(g(*radius)).map(|x| x.max(0.0)),
                        g: g(*anisotropy)[0].clamp(-0.95, 0.95),
                        entry: None,
                    });
                } else {
                    self.push(Kind::Diffuse { color, sigma: 0.0 }, weight, lobe_n(normal), TAG_SSS);
                }
            }
            Closure::Dielectric { weight, tint, ior, roughness, scatter, film_thickness, film_ior, normal } => {
                let n = g(*ior)[0].max(1e-3);
                let eta = if front { n } else { 1.0 / n };
                let kind = Kind::Dielectric {
                    eta,
                    tint: v3(g(*tint)).map(|x| x.max(0.0)),
                    ggx: ggx_alpha(g(*roughness), regularize),
                    scatter: *scatter,
                    film: film(*film_thickness, *film_ior),
                };
                self.push(kind, w * scalar(*weight), lobe_n(normal), shiny);
            }
            Closure::Conductor { weight, ior, extinction, roughness, film_thickness, film_ior, normal } => {
                let kind = Kind::Conductor {
                    eta: v3(g(*ior)).map(|x| x.max(1e-3)),
                    k: v3(g(*extinction)).map(|x| x.max(0.0)),
                    ggx: ggx_alpha(g(*roughness), regularize),
                    film: film(*film_thickness, *film_ior),
                };
                self.push(kind, w * scalar(*weight), lobe_n(normal), shiny);
            }
            Closure::Schlick { weight, color0, color90, exponent, roughness, normal, .. } => {
                let kind = Kind::Schlick {
                    c0: v3(g(*color0)).map(|x| x.max(0.0)),
                    c90: v3(g(*color90)).map(|x| x.max(0.0)),
                    exponent: g(*exponent)[0].max(0.0),
                    ggx: ggx_alpha(g(*roughness), regularize),
                };
                self.push(kind, w * scalar(*weight), lobe_n(normal), shiny);
            }
            Closure::Sheen { weight, color, roughness, normal } => {
                let kind = Kind::Sheen { color: v3(g(*color)).map(|x| x.max(0.0)), roughness: g(*roughness)[0].clamp(0.0, 1.0) };
                self.push(kind, w * scalar(*weight), lobe_n(normal), TAG_SHEEN);
            }
            Closure::Translucent { weight, color, normal } => {
                self.push(Kind::Translucent { color: v3(g(*color)).map(|x| x.max(0.0)) }, w * scalar(*weight), lobe_n(normal), TAG_DIFFUSE);
            }
            Closure::Mix { fg, bg, mix } => {
                let t = g(*mix)[0].clamp(0.0, 1.0);
                self.flatten(fg, outs, w * t, front, regularize, main);
                self.flatten(bg, outs, w * (1.0 - t), front, regularize, main);
            }
            Closure::Add { a, b } => {
                self.flatten(a, outs, w, front, regularize, main);
                self.flatten(b, outs, w, front, regularize, main);
            }
            Closure::Scale { bsdf, weight } => {
                let s = g(*weight);
                self.flatten(bsdf, outs, w.component_mul(&V3::new(s[0], s[1], s[2]).map(|x| x.max(0.0))), front, regularize, main);
            }
            Closure::Layer { top, base } => {
                // Top's reflectance relative to its incoming weight → base attenuation
                let start = self.n;
                // A layer over other layers: its top is a coat (a standard or
                // OpenPBR surface's coat over its specular layer)
                let coat = has_layer(base);
                self.in_coat += coat as u8;
                self.flatten(top, outs, w, front, regularize, main);
                self.in_coat -= coat as u8;
                let mut refl = V3::zeros();
                for i in start..self.n {
                    refl += self.lobes[i].weight.component_mul(&Self::albedo(&self.lobes[i].kind, &self.lobes[i].wo, false));
                }
                let rel = V3::new(
                    if w.x > 0.0 { refl.x / w.x } else { 0.0 },
                    if w.y > 0.0 { refl.y / w.y } else { 0.0 },
                    if w.z > 0.0 { refl.z / w.z } else { 0.0 },
                );
                let atten = rel.map(|x| (1.0 - x).clamp(0.0, 1.0));
                self.flatten(base, outs, w.component_mul(&atten), front, regularize, main);
            }
        }
    }

    /// Directional albedo of a unit-weight lobe at the view direction. With
    /// `include_transmission`, transmitted energy counts too (for sampling);
    /// without, only reflection (for layering: what the top takes from the base).
    fn albedo(kind: &Kind, wo: &V3, include_transmission: bool) -> V3 {
        let t = tables();
        let mu = wo.z.clamp(1e-4, 1.0);
        match *kind {
            Kind::Hair => V3::repeat(0.5),
            Kind::Diffuse { color, .. } => color,
            Kind::Dielectric { eta, tint, ggx, scatter, film } => {
                let r = table_roughness(&ggx);
                let e_ref = t.spec(if eta >= 1.0 { eta } else { 1.0 / eta }, r, mu);
                let refl = match film {
                    Some(_) => fresnel_dielectric(mu, eta, film) * t.ggx(r, mu),
                    None => V3::repeat(e_ref),
                };
                match (scatter, include_transmission) {
                    (Scatter::R, _) => refl.component_mul(&tint),
                    (Scatter::T, false) => V3::zeros(),
                    (Scatter::RT, false) => refl,
                    (Scatter::T, true) => (V3::repeat(1.0) - refl).component_mul(&tint),
                    (Scatter::RT, true) => refl + (V3::repeat(1.0) - refl).component_mul(&tint),
                }
            }
            Kind::Conductor { eta, k, ggx, film } => fresnel_conductor_rgb(mu, &eta, &k, film) * t.ggx(table_roughness(&ggx), mu),
            Kind::Schlick { c0, c90, exponent, ggx } => {
                let f = c0 + (c90 - c0) * (1.0 - mu).powf(exponent);
                f * t.ggx(table_roughness(&ggx), mu)
            }
            Kind::Sheen { color, roughness } => color * t.fuzz(roughness, mu),
            Kind::Translucent { color } => {
                if include_transmission {
                    color
                } else {
                    V3::zeros()
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Evaluation (local frame)
    // ------------------------------------------------------------------

    /// f(ωo, ωi)·|cosθi|, summed over lobes.
    pub fn eval(&self, wi: &V3) -> V3 {
        let mut f = V3::zeros();
        for l in &self.lobes[..self.n] {
            f += l.weight.component_mul(&self.lobe_value(l, wi));
        }
        f
    }

    /// A lobe's f·|cosθi| (the hair lobe from `hair`).
    fn lobe_value(&self, l: &Lobe, wi: &V3) -> V3 {
        match (&l.kind, &self.hair) {
            (Kind::Hair, Some(h)) => h.eval(&l.wo, wi),
            (Kind::Hair, None) => V3::zeros(),
            (k, _) => Self::lobe_eval(k, &l.wo, &l.to_lobe(wi)),
        }
    }

    /// [`eval`](Self::eval) split by shading AOV; they add up to it.
    /// The 7th: hair's, all its lobes (`hair_combined`; also in the first six).
    pub fn eval_parts(&self, wi: &V3) -> [V3; 7] {
        let mut out = [V3::zeros(); 7];
        for l in &self.lobes[..self.n] {
            if let (Kind::Hair, Some(h)) = (&l.kind, &self.hair) {
                // R specular, TT transmission, TRT, the rest and the medulla's diffuse
                let [r, tt, trt, rest, med] = h.eval_lobes(&l.wo, wi).map(|c| l.weight.component_mul(&c));
                out[1] += r;
                out[2] += tt;
                out[0] += trt + rest + med;
                out[6] += r + tt + trt + rest + med;
                continue;
            }
            let c = l.weight.component_mul(&Self::lobe_eval(&l.kind, &l.wo, &l.to_lobe(wi)));
            let at = match l.kind {
                Kind::Dielectric { .. } if wi.z < 0.0 => 2,
                _ => l.tag as usize,
            };
            out[at] += c;
        }
        out
    }

    /// Its diffuse and translucent lobes' colours, unlit.
    pub fn diffuse_albedo(&self) -> V3 {
        let mut a = V3::zeros();
        for l in &self.lobes[..self.n] {
            match l.kind {
                Kind::Diffuse { color, .. } | Kind::Translucent { color } if l.tag == TAG_DIFFUSE => a += l.weight.component_mul(&color),
                _ => {}
            }
        }
        a
    }

    pub fn pdf(&self, wi: &V3) -> f32 {
        self.lobes[..self.n]
            .iter()
            .map(|l| {
                l.prob
                    * match (&l.kind, &self.hair) {
                        (Kind::Hair, Some(h)) => h.pdf(&l.wo, wi),
                        (Kind::Hair, None) => 0.0,
                        (k, _) => Self::lobe_pdf(k, &l.wo, &l.to_lobe(wi)),
                    }
            })
            .sum()
    }

    /// Sample a lobe by probability, then a direction from it. Returns the local
    /// direction, whether the chosen lobe is near-specular, its class, and the
    /// relative IOR of a refraction (1 otherwise).
    pub fn sample(&self, u: [f32; 4]) -> Option<(V3, bool, LobeClass, f32)> {
        if self.n == 0 {
            return None;
        }
        let mut chosen = self.n - 1;
        let mut acc = 0.0;
        for (i, l) in self.lobes[..self.n].iter().enumerate() {
            acc += l.prob;
            if u[0] < acc {
                chosen = i;
                break;
            }
        }
        let lobe = &self.lobes[chosen];
        let kind = &lobe.kind;
        let wi = match (kind, &self.hair) {
            (Kind::Hair, Some(h)) => h.sample(&lobe.wo, u[1], u[2], u[3])?,
            (Kind::Hair, None) => return None,
            _ => lobe.from_lobe(&Self::lobe_sample(kind, &lobe.wo, u[1], u[2], u[3])?),
        };
        let specular = match kind {
            Kind::Dielectric { ggx, .. } | Kind::Conductor { ggx, .. } | Kind::Schlick { ggx, .. } => ggx.ax.max(ggx.ay) < 0.01,
            _ => false,
        };
        let class = match kind {
            Kind::Diffuse { .. } | Kind::Sheen { .. } => LobeClass::Diffuse,
            Kind::Translucent { .. } => LobeClass::Transmission,
            _ if wi.z < 0.0 => LobeClass::Transmission,
            _ => LobeClass::Glossy,
        };
        let eta = match kind {
            Kind::Dielectric { eta, .. } if wi.z < 0.0 => *eta,
            _ => 1.0,
        };
        Some((wi, specular, class, eta))
    }

    fn lobe_eval(kind: &Kind, wo: &V3, wi: &V3) -> V3 {
        match *kind {
            Kind::Hair => V3::zeros(),
            Kind::Diffuse { color, sigma } => {
                if wi.z > 0.0 {
                    diffuse::eon(wo, wi, color, sigma) * wi.z
                } else {
                    V3::zeros()
                }
            }
            Kind::Sheen { color, roughness } => color * (fuzz::fuzz_hat(wo, wi, roughness) * wi.z.max(0.0)),
            Kind::Translucent { color } => {
                if wi.z < 0.0 {
                    color * (-wi.z / PI)
                } else {
                    V3::zeros()
                }
            }
            Kind::Conductor { eta, k, ggx, film } => match ggx.reflection(wo, wi) {
                Some((val, _, m)) => fresnel_conductor_rgb(wo.dot(&m), &eta, &k, film) * val,
                None => V3::zeros(),
            },
            Kind::Schlick { c0, c90, exponent, ggx } => match ggx.reflection(wo, wi) {
                Some((val, _, m)) => (c0 + (c90 - c0) * (1.0 - wo.dot(&m).clamp(0.0, 1.0)).powf(exponent)) * val,
                None => V3::zeros(),
            },
            Kind::Dielectric { eta, tint, ggx, scatter, film } => {
                if wi.z > 0.0 {
                    if scatter == Scatter::T {
                        return V3::zeros();
                    }
                    let tint_r = if scatter == Scatter::R { tint } else { V3::repeat(1.0) };
                    match ggx.reflection(wo, wi) {
                        Some((val, _, m)) => fresnel_dielectric(wo.dot(&m), eta, film).component_mul(&tint_r) * val,
                        None => V3::zeros(),
                    }
                } else if wi.z < 0.0 && scatter != Scatter::R {
                    let Some((wm, denom)) = refraction_half(wo, wi, eta) else { return V3::zeros() };
                    let f = fresnel_dielectric(wo.dot(&wm), eta, film);
                    let bt = ggx.d(&wm) * ggx.g2(wo, wi) * (wi.dot(&wm) * wo.dot(&wm) / (wi.z * wo.z * denom)).abs() / (eta * eta);
                    (V3::repeat(1.0) - f).component_mul(&tint) * (bt * wi.z.abs())
                } else {
                    V3::zeros()
                }
            }
        }
    }

    fn lobe_pdf(kind: &Kind, wo: &V3, wi: &V3) -> f32 {
        match *kind {
            Kind::Hair => 0.0,
            Kind::Diffuse { .. } | Kind::Sheen { .. } => {
                if wi.z > 0.0 {
                    wi.z / PI
                } else {
                    0.0
                }
            }
            Kind::Translucent { .. } => {
                if wi.z < 0.0 {
                    -wi.z / PI
                } else {
                    0.0
                }
            }
            // Pure reflection lobes: bounded VNDF sampling (Eto & Tokuyoshi 2023)
            Kind::Conductor { ggx, .. } | Kind::Schlick { ggx, .. } => ggx.pdf_reflection_bounded(wo, wi),
            Kind::Dielectric { eta, ggx, scatter, film, .. } => {
                if wi.z > 0.0 {
                    if scatter == Scatter::R {
                        return ggx.pdf_reflection_bounded(wo, wi);
                    }
                    // Reflect-or-refract lobes keep standard VNDF (the choice is per microfacet)
                    let Some((_, p, m)) = ggx.reflection(wo, wi) else { return 0.0 };
                    match scatter {
                        Scatter::R => p,
                        Scatter::T => 0.0,
                        Scatter::RT => p * fresnel_dielectric(wo.dot(&m), eta, film).mean(),
                    }
                } else if wi.z < 0.0 && scatter != Scatter::R {
                    let Some((wm, denom)) = refraction_half(wo, wi, eta) else { return 0.0 };
                    let p = ggx.pdf_vndf(wo, &wm) * wi.dot(&wm).abs() / denom;
                    match scatter {
                        Scatter::T => p,
                        _ => p * (1.0 - fresnel_dielectric(wo.dot(&wm), eta, film).mean()),
                    }
                } else {
                    0.0
                }
            }
        }
    }

    fn lobe_sample(kind: &Kind, wo: &V3, u1: f32, u2: f32, u3: f32) -> Option<V3> {
        // Pure reflection lobes: bounded VNDF sampling (fewer samples below the surface)
        let reflect_with = |ggx: &Ggx| ggx.sample_reflection_bounded(wo, u1, u2);
        match kind {
            Kind::Hair => None,
            Kind::Diffuse { .. } | Kind::Sheen { .. } => Some(microfacet::cosine_hemisphere(u1, u2)),
            Kind::Translucent { .. } => {
                let d = microfacet::cosine_hemisphere(u1, u2);
                Some(V3::new(d.x, d.y, -d.z))
            }
            Kind::Conductor { ggx, .. } | Kind::Schlick { ggx, .. } => reflect_with(ggx),
            Kind::Dielectric { ggx, scatter: Scatter::R, .. } => reflect_with(ggx),
            Kind::Dielectric { eta, ggx, scatter, film, .. } => {
                let m = ggx.sample_vndf(wo, u1, u2);
                let reflect = match scatter {
                    Scatter::R => true,
                    Scatter::T => false,
                    Scatter::RT => u3 < fresnel_dielectric(wo.dot(&m), *eta, *film).mean(),
                };
                if reflect {
                    let wi = microfacet::reflect(wo, &m);
                    (wi.z > 0.0).then_some(wi)
                } else {
                    let wi = microfacet::refract(wo, &m, *eta)?;
                    (wi.z < 0.0).then_some(wi)
                }
            }
        }
    }

    /// Caustics off: drop smooth reflection lobes (GGX α below `alpha_max`):
    /// reflection-only dielectrics, conductors and Schlick lobes. Transmissive
    /// dielectrics stay. Probabilities are renormalized.
    pub fn drop_smooth_reflection(&mut self, alpha_max: f32) {
        let mut n = 0;
        for i in 0..self.n {
            let drop = match self.lobes[i].kind {
                Kind::Dielectric { ggx, scatter, .. } => scatter == Scatter::R && ggx.ax.max(ggx.ay) < alpha_max,
                Kind::Conductor { ggx, .. } | Kind::Schlick { ggx, .. } => ggx.ax.max(ggx.ay) < alpha_max,
                _ => false,
            };
            if !drop {
                self.lobes[n] = self.lobes[i];
                n += 1;
            }
        }
        self.n = n;
        let total: f32 = self.lobes[..n].iter().map(|l| l.prob).sum();
        if total > 0.0 {
            for l in &mut self.lobes[..n] {
                l.prob /= total;
            }
        }
    }

    /// Light passing straight through the surface (transmissive shadows): the
    /// transmitted share of every lobe at the view direction, refraction ignored.
    pub fn transmission(&self) -> V3 {
        let mut t = V3::zeros();
        for l in &self.lobes[..self.n] {
            let all = Self::albedo(&l.kind, &l.wo, true);
            let refl = Self::albedo(&l.kind, &l.wo, false);
            t += l.weight.component_mul(&(all - refl).map(|x| x.max(0.0)));
        }
        t.map(|x| x.clamp(0.0, 1.0))
    }

    /// Cheap view-direction summary for the viewport integrator:
    /// (diffuse, specular, transmission, specular roughness).
    pub fn preview(&self) -> (V3, V3, V3, f32) {
        let (mut d, mut s, mut t, mut rough, mut rw) = (V3::zeros(), V3::zeros(), V3::zeros(), 0.0f32, 0.0f32);
        for l in &self.lobes[..self.n] {
            match l.kind {
                Kind::Diffuse { color, .. } => d += l.weight.component_mul(&color),
                Kind::Sheen { .. } => d += l.weight.component_mul(&Self::albedo(&l.kind, &l.wo, false)),
                Kind::Translucent { color } => t += l.weight.component_mul(&color),
                Kind::Hair => d += l.weight * self.hair.map_or(0.0, |h| h.albedo()),
                Kind::Dielectric { ggx, .. } | Kind::Conductor { ggx, .. } | Kind::Schlick { ggx, .. } => {
                    let refl = l.weight.component_mul(&Self::albedo(&l.kind, &l.wo, false));
                    let all = l.weight.component_mul(&Self::albedo(&l.kind, &l.wo, true));
                    s += refl;
                    t += (all - refl).map(|x| x.max(0.0));
                    let w = lum(&refl);
                    rough += table_roughness(&ggx) * w;
                    rw += w;
                }
            }
        }
        (d, s, t, if rw > 0.0 { rough / rw } else { 0.5 })
    }
}

/// Half vector of a refraction pair and the Jacobian denominator (Walter et al.).
fn refraction_half(wo: &V3, wi: &V3, eta: f32) -> Option<(V3, f32)> {
    let mut wm = wi * eta + wo;
    if wm.norm_squared() < 1e-12 {
        return None;
    }
    wm = wm.normalize();
    if wm.z < 0.0 {
        wm = -wm;
    }
    if wm.dot(wi) * wi.z < 0.0 || wm.dot(wo) * wo.z < 0.0 {
        return None;
    }
    let denom = (wi.dot(&wm) + wo.dot(&wm) / eta).powi(2);
    (denom > 1e-12).then_some((wm, denom))
}

/// `c` holds a layer, anywhere in it.
fn has_layer(c: &Closure) -> bool {
    match c {
        Closure::Layer { .. } => true,
        Closure::Mix { fg, bg, .. } => has_layer(fg) || has_layer(bg),
        Closure::Add { a, b } => has_layer(a) || has_layer(b),
        Closure::Scale { bsdf, .. } => has_layer(bsdf),
        _ => false,
    }
}
