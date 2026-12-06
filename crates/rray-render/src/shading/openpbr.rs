//! The OpenPBR Surface BSDF.
//!
//! OpenPBR defines the material physically as slabs combined by *layer* and *mix*:
//!
//! ```text
//! surface      = layer(coated_base, fuzz, fuzz_weight)
//! coated_base  = layer(base, coat, coat_weight)
//! base         = mix(dielectric_base, metal, base_metalness)
//! dielectric   = mix(opaque_base, translucent_base, transmission_weight)
//! opaque_base  = mix(glossy_diffuse, subsurface, subsurface_weight)
//! glossy_diff. = layer(diffuse, gloss)
//! ```
//!
//! Like Adobe's reference implementation (fuzz → coat → aggregate lobes) and the
//! spec's "reduction to a mixture of lobes", `prepare` turns this into a fixed
//! stack of lobes whose weights come from albedo scaling at the view direction:
//!
//! ```text
//! f = F·f_fuzz + (1 − F·E_fuzz) · [ C·f_coat + A_coat(ωi) · ( M·f_metal
//!       + (1−M)·( T·f_translucent + (1−T)·( f_gloss + (1 − E_gloss)·f_diffuse ) ) ) ]
//! ```
//!
//! where `A_coat` includes coat absorption (view-dependent), coat albedo scaling
//! and coat darkening. The integrator only sees `eval` (f·|cosθi|), `sample`
//! and `pdf`; sampling picks a lobe by estimated albedo and MIS-combines all lobes.
//!
//! Approximations (documented departures from the full physical model):
//! * subsurface is rendered as a diffuse lobe with `subsurface_color` (no random walk)
//! * the translucent medium is absorption-only (`transmission_scatter` ignored)
//! * fuzz uses a Charlie sheen lobe instead of the Zeltner LTC fit
//! * thin film uses an RGB Airy model instead of Belcour-Barla spectral integration
//! * without mesh tangents, the anisotropy direction is arbitrary but consistent

use super::fresnel::{self, FilmBase};
use super::microfacet::{self, Ggx};
use super::tables::tables;
use super::layered::Layered;
use super::point::LobeClass;
use super::{diffuse, fuzz, Frame, Material, State};
use crate::geom::V3;
use std::f32::consts::PI;

/// Representative wavelengths for the RGB channels (dispersion, thin film).
const LAMBDA_NM: [f32; 3] = [650.0, 550.0, 450.0];
const MAX_LOBES: usize = 6;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Fuzz,
    Coat,
    Metal,
    Gloss,
    Translucent,
    Diffuse,
}

#[derive(Clone, Copy, Debug)]
struct Lobe {
    kind: Kind,
    /// Albedo-scaling weight (per channel)
    weight: V3,
    /// Attenuated by the coat (absorption, albedo scaling, darkening)
    under_coat: bool,
    /// Sampling probability
    prob: f32,
}

#[derive(Clone, Copy, Debug)]
struct Film {
    weight: f32,
    n_outer: f32,
    n_film: f32,
    thickness: f32,
}

/// The BSDF collapsed to three colors at the view direction, for the fast
/// viewport integrator: what fraction of light is reflected diffusely,
/// specularly (around the mirror direction) and transmitted straight through.
#[derive(Clone, Copy, Debug, Default)]
pub struct PreviewTerms {
    pub diffuse: V3,
    pub specular: V3,
    pub transmission: V3,
    /// Roughness of the specular term (for blurring environment reflections)
    pub roughness: f32,
}

/// Result of importance-sampling the BSDF.
pub struct BsdfSample {
    /// Sampled incident-light direction (world space)
    pub wi: V3,
    /// f·|cosθi| / pdf, including all lobes (MIS over lobes)
    pub weight: V3,
    pub pdf: f32,
    /// The direction went through the surface
    pub transmitted: bool,
    /// Sampled from a near-specular lobe (GGX α < 0.01, i.e. roughness < 0.1);
    /// path regularization only starts after a non-specular bounce
    pub specular: bool,
    /// Class of the lobe the direction was sampled from (ray type, path depths)
    pub lobe: LobeClass,
    /// Relative IOR (η_t / η_i) of a refraction; 1 for reflection and for
    /// transmission without bending. Radiance is scaled by 1/η² across a
    /// refraction, which Russian roulette compensates for
    pub eta: f32,
}

pub struct OpenPbrBsdf {
    frame: Frame,
    wo: V3,
    lobes: [Lobe; MAX_LOBES],
    n_lobes: usize,
    spec: Ggx,
    coat: Ggx,
    /// Base dielectric IOR ratio: transmitted side / incident side
    eta: f32,
    /// Absolute IOR below the thin film
    n_base: f32,
    eta_coat: f32,
    spec_tint: V3,
    trans_tint: V3,
    metal_f0: V3,
    metal_edge: V3,
    /// specular_weight × multiple-scattering compensation (Turquin)
    metal_scale: V3,
    film: Option<Film>,
    rho: V3,
    /// Of the diffuse lobe, the part that is subsurface (per channel; the
    /// `sss` AOV)
    sss_frac: V3,
    sigma: f32,
    fuzz_roughness: f32,
    coat_weight: f32,
    /// (1 − E_coat) · darkening, applied to the coated fraction of the base
    coat_base_scale: V3,
    coat_color: V3,
    thin_walled: bool,
    /// Emitted radiance leaving the surface (after coat/fuzz attenuation)
    pub emission: V3,
    /// Absorption coefficient of the interior medium (Beer's law), if any
    pub interior_absorption: Option<V3>,
    /// The subsurface part, for a random walk (the BSDF holds the rest)
    pub subsurface: Option<super::subsurface::Subsurface>,
    /// The sampling estimate of the lobes other than diffuse (see
    /// [`Self::glossy_estimate`])
    glossy: f32,
    /// Wavelength channel this path is locked to (dispersion)
    pub selected_channel: Option<usize>,
    /// Throughput factor for a newly selected channel (3 × one-hot)
    pub channel_weight: Option<V3>,
    /// Cheap approximation used by the viewport integrator
    pub preview: PreviewTerms,
    /// A general lobe list (MaterialX closure material) replacing the OpenPBR stack
    layered: Option<Layered>,
}

fn v3(a: [f32; 3]) -> V3 {
    V3::new(a[0], a[1], a[2])
}
fn lum(c: &V3) -> f32 {
    0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
}
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
fn lerp_v(a: V3, b: V3, t: f32) -> V3 {
    a + (b - a) * t
}
fn c01(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

impl OpenPbrBsdf {
    /// Resolve the material at a shading point into a lobe stack.
    /// `channel` is the dispersion channel already chosen on this path (if any);
    /// `u_channel` is a random number used to pick one if needed.
    pub fn prepare(m: &Material, s: &State, channel: Option<usize>, u_channel: f32) -> Self {
        let frame = Frame::from_normal(s.n);
        let mut wo = frame.to_local(&s.wo);
        if wo.z < 1e-4 {
            wo.z = 1e-4;
            wo = wo.normalize();
        }
        let mu_o = wo.z;
        let t = tables();
        let thin = m.geometry_thin_walled;
        let outside = s.front || thin;

        let c_w = if outside { c01(m.coat_weight) } else { 0.0 };
        let f_w = if outside { c01(m.fuzz_weight) } else { 0.0 };
        let metal = c01(m.base_metalness);
        let trans = c01(m.transmission_weight);
        let sss = c01(m.subsurface_weight);

        // ---- coat ----
        let n_c = m.coat_ior.clamp(1.0, 3.0);
        let coat = Ggx::from_roughness(m.coat_roughness, m.coat_roughness_anisotropy);
        let e_coat = if c_w > 0.0 { t.spec(n_c, m.coat_roughness, mu_o) } else { 0.0 };

        // ---- base roughness, roughened by a rough coat (spec: coat roughening) ----
        let r_b = c01(m.specular_roughness);
        let r_c = c01(m.coat_roughness);
        let r_rough = lerp(r_b, (r_b.powi(4) + 2.0 * r_c.powi(4)).min(1.0).powf(0.25), c_w);
        let spec = Ggx::from_roughness(r_rough, m.specular_roughness_anisotropy);

        // ---- base IOR relative to its surroundings, with the coat TIR fix ----
        let n_b = m.specular_ior.max(1e-3);
        let n_bc = if n_c > n_b { n_c / n_b } else { n_b / n_c };
        let eta_unmod = lerp(n_b, n_bc, c_w);
        let mut eta_s = fresnel::modulated_eta(eta_unmod, m.specular_weight);

        // ---- dispersion: lock the path to one RGB channel's IOR ----
        let mut selected_channel = channel;
        let mut channel_weight = None;
        if trans > 0.0 && m.transmission_dispersion_scale > 0.0 {
            if selected_channel.is_none() {
                let c = ((u_channel * 3.0) as usize).min(2);
                selected_channel = Some(c);
                let mut w = V3::zeros();
                w[c] = 3.0;
                channel_weight = Some(w);
            }
            let abbe = m.transmission_dispersion_abbe_number / m.transmission_dispersion_scale;
            if let Some(c) = selected_channel {
                eta_s = fresnel::cauchy_ior(eta_s, abbe, LAMBDA_NM[c]);
            }
        }
        let mut eta = if outside { eta_s } else { 1.0 / eta_s };
        if (eta - 1.0).abs() < 1e-3 {
            eta = if eta >= 1.0 { 1.001 } else { 0.999 };
        }

        let film = (m.thin_film_weight > 0.0 && outside).then(|| Film {
            weight: c01(m.thin_film_weight),
            n_outer: lerp(1.0, n_c, c_w),
            n_film: m.thin_film_ior,
            thickness: m.thin_film_thickness.max(0.0),
        });

        // ---- colors and albedos at the view direction ----
        let base_color = v3(m.base_color) * c01(m.base_weight);
        let spec_tint = v3(m.specular_color);
        let e_gloss_rgb = spec_tint * t.spec(eta, r_rough, mu_o);
        // Subsurface: a random walk from outside (its part of the diffuse lobe
        // leaves the BSDF), else a diffuse lobe of its colour
        let walk = s.walk && sss > 0.0 && s.front && !thin;
        let (rho, sss_frac) = if walk {
            (base_color * (1.0 - sss), V3::zeros())
        } else {
            let rho = lerp_v(base_color, v3(m.subsurface_color), sss);
            (rho, V3::from_fn(|i, _| if rho[i] > 0.0 { (sss * m.subsurface_color[i].max(0.0) / rho[i]).clamp(0.0, 1.0) } else { 0.0 }))
        };
        let e_ggx = t.ggx(r_rough, mu_o).max(1e-3);
        let spec_w = m.specular_weight.max(0.0);
        let metal_scale = V3::from_fn(|i, _| spec_w * (1.0 + base_color[i] * (1.0 - e_ggx) / e_ggx));
        let e_fuzz = if f_w > 0.0 { t.fuzz(m.fuzz_roughness, mu_o).min(1.0) } else { 0.0 };
        let a_fuzz = 1.0 - f_w * e_fuzz;

        // ---- coat darkening (spec: interfaced-Lambertian approximation) ----
        let coat_color = v3(m.coat_color);
        let coat_base_scale = if c_w > 0.0 {
            let xi_fs = c01(m.specular_weight * fresnel::f0_from_eta(eta_unmod));
            let e_opaque = rho * (1.0 - xi_fs) + V3::repeat(xi_fs);
            let e_diel = lerp_v(e_opaque, V3::repeat(xi_fs), trans);
            let e_base = lerp_v(e_diel, base_color * spec_w, metal);
            let k_r = 1.0 - (1.0 - t.fresnel_avg(n_c)) / (n_c * n_c);
            let k_s = fresnel::dielectric(mu_o, n_c);
            let r_base = lerp(lerp(1.0, r_b, xi_fs), r_b, metal);
            let k = lerp(k_s, k_r, r_base);
            let delta = V3::from_fn(|i, _| (1.0 - k) / (1.0 - c01(e_base[i]) * k).max(1e-4));
            let dark = V3::repeat(1.0) + (delta - V3::repeat(1.0)) * c01(m.coat_darkening);
            dark * (1.0 - e_coat)
        } else {
            V3::repeat(1.0)
        };

        let trans_tint = if m.transmission_depth > 0.0 { V3::repeat(1.0) } else { v3(m.transmission_color) };
        let interior_absorption = (trans > 0.0 && !thin && m.transmission_depth > 0.0).then(|| {
            v3(m.transmission_color).map(|c| -c.max(1e-4).ln() / m.transmission_depth)
        });

        let mut bsdf = Self {
            frame,
            wo,
            lobes: [Lobe { kind: Kind::Diffuse, weight: V3::zeros(), under_coat: false, prob: 0.0 }; MAX_LOBES],
            n_lobes: 0,
            spec,
            coat,
            eta,
            n_base: lerp(1.0, n_c, c_w) * eta_s,
            eta_coat: n_c,
            spec_tint,
            trans_tint,
            metal_f0: base_color,
            metal_edge: spec_tint,
            metal_scale,
            film,
            rho,
            sss_frac,
            sigma: c01(m.base_diffuse_roughness),
            fuzz_roughness: m.fuzz_roughness,
            coat_weight: c_w,
            coat_base_scale,
            coat_color,
            thin_walled: thin,
            emission: V3::zeros(),
            interior_absorption,
            subsurface: None,
            glossy: 0.0,
            selected_channel,
            channel_weight,
            preview: PreviewTerms::default(),
            layered: None,
        };

        // ---- lobe weights (albedo scaling) and sampling estimates ----
        let atten0 = lum(&bsdf.coat_atten(mu_o)).max(0.0);
        let fuzz_color = v3(m.fuzz_color);
        let w_base = a_fuzz;
        let w_diel = w_base * (1.0 - metal);
        bsdf.push(Kind::Fuzz, fuzz_color * f_w, false, f_w * e_fuzz * lum(&fuzz_color));
        bsdf.push(Kind::Coat, V3::repeat(w_base * c_w), false, w_base * c_w * e_coat);
        bsdf.push(Kind::Metal, V3::repeat(w_base * metal), true, w_base * metal * atten0 * lum(&(base_color * spec_w)).max(0.05));
        let w_gloss = w_diel * (1.0 - trans);
        bsdf.push(Kind::Gloss, V3::repeat(w_gloss), true, w_gloss * atten0 * lum(&e_gloss_rgb).max(0.02));
        bsdf.push(Kind::Translucent, V3::repeat(w_diel * trans), true, w_diel * trans * atten0);
        let w_diffuse = (V3::repeat(1.0) - e_gloss_rgb).map(|x| x.max(0.0)) * w_gloss;
        bsdf.push(Kind::Diffuse, w_diffuse, true, lum(&w_diffuse.component_mul(&rho)) * atten0);
        let total: f32 = bsdf.lobes[..bsdf.n_lobes].iter().map(|l| l.prob).sum();
        bsdf.glossy = bsdf.lobes[..bsdf.n_lobes].iter().filter(|l| l.kind != Kind::Diffuse).map(|l| l.prob).sum();
        if total > 0.0 {
            for l in &mut bsdf.lobes[..bsdf.n_lobes] {
                l.prob /= total;
            }
        }

        // ---- viewport approximation: albedos at the view direction ----
        let atten0v = bsdf.coat_atten(mu_o);
        if walk {
            let r = m.subsurface_radius.max(0.0);
            bsdf.subsurface = Some(super::subsurface::Subsurface {
                weight: w_diffuse.component_mul(&atten0v) * sss,
                color: v3(m.subsurface_color).map(|x| x.max(0.0)),
                radius: v3(m.subsurface_radius_scale).map(|x| x.max(0.0) * r),
                g: m.subsurface_scatter_anisotropy.clamp(-0.95, 0.95),
                // Entered through the base's specular interface: its IOR
                // (the material's, whatever the specular weight) and roughness
                entry: Some((n_b, spec)),
            });
        }
        let metal_f = fresnel::f82_tint(mu_o, base_color, spec_tint).component_mul(&metal_scale);
        let base_spec = metal_f * (w_base * metal) + e_gloss_rgb * w_diel;
        bsdf.preview = PreviewTerms {
            diffuse: w_diffuse.component_mul(&rho).component_mul(&atten0v) + fuzz_color * (f_w * e_fuzz),
            specular: V3::repeat(w_base * c_w * e_coat) + base_spec.component_mul(&atten0v),
            transmission: (V3::repeat(1.0) - e_gloss_rgb).map(|x| x.max(0.0)).component_mul(&trans_tint).component_mul(&atten0v)
                * (w_diel * trans),
            roughness: if c_w > 0.5 { r_c.min(r_rough) } else { r_rough },
        };

        // ---- emission, attenuated by coat and fuzz ----
        let coat_emit = V3::repeat(1.0 - c_w) + coat_color * ((1.0 - e_coat) * c_w);
        bsdf.emission = v3(m.emitted()).component_mul(&coat_emit) * a_fuzz;
        bsdf
    }

    fn push(&mut self, kind: Kind, weight: V3, under_coat: bool, estimate: f32) {
        if weight.max() <= 0.0 || self.n_lobes >= MAX_LOBES {
            return;
        }
        self.lobes[self.n_lobes] = Lobe { kind, weight, under_coat, prob: estimate.max(1e-4) };
        self.n_lobes += 1;
    }

    /// A closure material (MaterialX pbrlib): the closure tree flattened into a
    /// weighted lobe list at this hit. `outs` are the material program's output
    /// values; `regularize` applies path regularization to its microfacet lobes.
    pub fn prepare_layered(surface: &rray_shade::Surface, outs: &[rray_shade::V4], s: &State, regularize: bool) -> Self {
        // Only the shading frame and view direction are shared with the OpenPBR stack;
        // the OpenPBR fields below are inert (every evaluation, pdf and sampling path
        // goes to `layered` first). Building them directly skips a full OpenPBR setup
        // (albedo tables, Fresnel, lobe list) per hit that used to be thrown away.
        let frame = Frame::from_normal(s.n);
        let mut wo = frame.to_local(&s.wo);
        if wo.z < 1e-4 {
            wo.z = 1e-4;
            wo = wo.normalize();
        }
        let layered = Layered::build(surface, outs, wo, s.front, regularize, &frame, s.fibre, s.walk, s.soft_hair, s.spread_hair);
        let emission = surface
            .emission
            .and_then(|e| outs.get(e as usize))
            .map_or(V3::zeros(), |v| V3::new(v[0], v[1], v[2]).map(|x| x.max(0.0)));
        let (diffuse, specular, transmission, roughness) = layered.preview();
        let inert_ggx = Ggx::from_roughness(0.5, 0.0);
        Self {
            frame,
            wo,
            lobes: [Lobe { kind: Kind::Diffuse, weight: V3::zeros(), under_coat: false, prob: 0.0 }; MAX_LOBES],
            n_lobes: 0,
            spec: inert_ggx,
            coat: inert_ggx,
            eta: 1.5,
            n_base: 1.5,
            eta_coat: 1.5,
            spec_tint: V3::zeros(),
            trans_tint: V3::zeros(),
            metal_f0: V3::zeros(),
            metal_edge: V3::zeros(),
            metal_scale: V3::zeros(),
            film: None,
            rho: V3::zeros(),
            sss_frac: V3::zeros(),
            sigma: 0.0,
            fuzz_roughness: 0.5,
            coat_weight: 0.0,
            coat_base_scale: V3::repeat(1.0),
            coat_color: V3::repeat(1.0),
            thin_walled: false,
            emission,
            interior_absorption: None,
            subsurface: layered.subsurface,
            glossy: 0.0,
            selected_channel: None,
            channel_weight: None,
            preview: PreviewTerms { diffuse, specular, transmission, roughness },
            layered: Some(layered),
        }
    }

    /// For closure materials: light passing straight through the surface
    /// (transmissive shadows). `None` for OpenPBR materials (see the material).
    pub fn layered_transmission(&self) -> Option<V3> {
        self.layered.as_ref().map(|l| l.transmission())
    }

    /// Caustics off: drop smooth *reflection* lobes (specular, coat, metal, and
    /// for closure materials dielectric-R / conductor / Schlick lobes) whose GGX α
    /// is below `alpha_max`. Used after a diffuse or rough bounce when path
    /// regularization is off, so paths no longer find mirror-like reflections of
    /// bright lights by chance (reflective caustic fireflies). Transmission and
    /// rough lobes stay. Sampling probabilities are renormalized.
    pub fn drop_smooth_reflection(&mut self, alpha_max: f32) {
        if let Some(l) = &mut self.layered {
            l.drop_smooth_reflection(alpha_max);
            return;
        }
        let (spec_smooth, coat_smooth) = (self.spec.ax.max(self.spec.ay) < alpha_max, self.coat.ax.max(self.coat.ay) < alpha_max);
        let mut n = 0;
        for i in 0..self.n_lobes {
            let drop = match self.lobes[i].kind {
                Kind::Coat => coat_smooth,
                Kind::Metal | Kind::Gloss => spec_smooth,
                _ => false,
            };
            if !drop {
                self.lobes[n] = self.lobes[i];
                n += 1;
            }
        }
        self.n_lobes = n;
        let total: f32 = self.lobes[..n].iter().map(|l| l.prob).sum();
        if total > 0.0 {
            for l in &mut self.lobes[..n] {
                l.prob /= total;
            }
        }
    }

    pub fn thin_walled(&self) -> bool {
        self.thin_walled
    }

    /// World-space mirror reflection of the view direction about the shading normal.
    pub fn reflect_dir(&self) -> V3 {
        self.frame.to_world(&V3::new(-self.wo.x, -self.wo.y, self.wo.z)).normalize()
    }

    /// Everything the coat does to the light reaching the base and back:
    /// view-dependent absorption, albedo scaling and darkening, by coverage.
    fn coat_atten(&self, mu_i: f32) -> V3 {
        if self.coat_weight <= 0.0 {
            return V3::repeat(1.0);
        }
        let eta2 = self.eta_coat * self.eta_coat;
        let refracted = |mu: f32| (1.0 - (1.0 - mu * mu) / eta2).max(1e-4).sqrt();
        let exponent = 0.5 * (1.0 / refracted(mu_i.max(1e-4)) + 1.0 / refracted(self.wo.z));
        let transmittance = self.coat_color.map(|c| c.max(1e-4).powf(exponent));
        V3::repeat(1.0 - self.coat_weight) + self.coat_base_scale.component_mul(&transmittance) * self.coat_weight
    }

    fn fresnel_dielectric_rgb(&self, cos: f32) -> V3 {
        let f = V3::repeat(fresnel::dielectric(cos, self.eta));
        match self.film {
            Some(film) => {
                let tf = fresnel::thin_film(cos, film.n_outer, film.n_film, film.thickness, FilmBase::Dielectric(self.n_base));
                lerp_v(f, tf, film.weight)
            }
            None => f,
        }
    }

    fn fresnel_metal(&self, cos: f32) -> V3 {
        let f = fresnel::f82_tint(cos, self.metal_f0, self.metal_edge);
        match self.film {
            Some(film) => {
                let tf = fresnel::thin_film(cos, film.n_outer, film.n_film, film.thickness, FilmBase::Conductor(f));
                lerp_v(f, tf, film.weight)
            }
            None => f,
        }
    }

    // ------------------------------------------------------------------
    // Public interface (world space)
    // ------------------------------------------------------------------

    /// f(ωo, ωi)·|cosθi| for a world-space light direction.
    pub fn eval(&self, wi: &V3) -> V3 {
        self.eval_local(&self.frame.to_local(wi))
    }

    /// [`eval`](Self::eval) split by shading AOV ([`crate::film::aov::SHADING`]:
    /// diffuse, specular, transmission, sss, coat, sheen); they add up to it.
    /// The 7th: hair's (`hair_combined`), also in the first six.
    pub fn eval_parts(&self, wi: &V3) -> [V3; 7] {
        let wi = self.frame.to_local(wi);
        if let Some(l) = &self.layered {
            return l.eval_parts(&wi);
        }
        let atten = self.coat_atten(wi.z.abs());
        let mut out = [V3::zeros(); 7];
        for l in &self.lobes[..self.n_lobes] {
            let v = self.lobe_eval(l.kind, &wi);
            if v.max() <= 0.0 {
                continue;
            }
            let w = if l.under_coat { l.weight.component_mul(&atten) } else { l.weight };
            let c = w.component_mul(&v);
            match l.kind {
                Kind::Diffuse => {
                    let s = c.component_mul(&self.sss_frac);
                    out[3] += s;
                    out[0] += c - s;
                }
                Kind::Metal | Kind::Gloss => out[1] += c,
                Kind::Translucent if wi.z < 0.0 => out[2] += c,
                Kind::Translucent => out[1] += c,
                Kind::Coat => out[4] += c,
                Kind::Fuzz => out[5] += c,
            }
        }
        out
    }

    /// The diffuse lobe's colour, unlit (the `diffuse_albedo` AOV).
    /// What the lobes other than diffuse reflect, roughly (their sampling
    /// estimates): with the diffuse albedo, what a subsurface walk is
    /// weighed against.
    pub fn glossy_estimate(&self) -> f32 {
        match &self.layered {
            Some(l) => l.glossy,
            None => self.glossy,
        }
    }

    pub fn diffuse_albedo(&self) -> V3 {
        if let Some(l) = &self.layered {
            return l.diffuse_albedo();
        }
        let mut a = V3::zeros();
        for l in &self.lobes[..self.n_lobes] {
            if l.kind == Kind::Diffuse {
                a += l.weight.component_mul(&self.rho).component_mul(&(V3::repeat(1.0) - self.sss_frac));
            }
        }
        a
    }

    /// Sampling density of `sample` for a world-space direction.
    pub fn pdf(&self, wi: &V3) -> f32 {
        self.pdf_local(&self.frame.to_local(wi))
    }

    /// Importance-sample an incident direction. `u` = four uniform random numbers.
    pub fn sample(&self, u: [f32; 4]) -> Option<BsdfSample> {
        if let Some(l) = &self.layered {
            let (wi, specular, lobe, eta) = l.sample(u)?;
            let (f, pdf) = (l.eval(&wi), l.pdf(&wi));
            if !(pdf > 0.0) || !f.iter().all(|x| x.is_finite()) || f.max() <= 0.0 {
                return None;
            }
            return Some(BsdfSample { wi: self.frame.to_world(&wi).normalize(), weight: f / pdf, pdf, transmitted: wi.z < 0.0, specular, lobe, eta });
        }
        if self.n_lobes == 0 {
            return None;
        }
        let mut chosen = self.n_lobes - 1;
        let mut acc = 0.0;
        for (i, l) in self.lobes[..self.n_lobes].iter().enumerate() {
            acc += l.prob;
            if u[0] < acc {
                chosen = i;
                break;
            }
        }
        let wi = self.lobe_sample(self.lobes[chosen].kind, u[1], u[2], u[3])?;
        let f = self.eval_local(&wi);
        let pdf = self.pdf_local(&wi);
        if !(pdf > 0.0) || !f.iter().all(|x| x.is_finite()) || f.max() <= 0.0 {
            return None;
        }
        let kind = self.lobes[chosen].kind;
        let specular = match kind {
            Kind::Coat => self.coat.ax.max(self.coat.ay) < 0.01,
            Kind::Metal | Kind::Gloss | Kind::Translucent => self.spec.ax.max(self.spec.ay) < 0.01,
            Kind::Fuzz | Kind::Diffuse => false,
        };
        let lobe = match kind {
            Kind::Fuzz | Kind::Diffuse => LobeClass::Diffuse,
            Kind::Translucent if wi.z < 0.0 => LobeClass::Transmission,
            _ => LobeClass::Glossy,
        };
        let eta = if matches!(kind, Kind::Translucent) && wi.z < 0.0 && !self.thin_walled { self.eta } else { 1.0 };
        Some(BsdfSample { wi: self.frame.to_world(&wi).normalize(), weight: f / pdf, pdf, transmitted: wi.z < 0.0, specular, lobe, eta })
    }

    // ------------------------------------------------------------------
    // Local-space lobe stack
    // ------------------------------------------------------------------

    fn eval_local(&self, wi: &V3) -> V3 {
        if let Some(l) = &self.layered {
            return l.eval(wi);
        }
        let atten = self.coat_atten(wi.z.abs());
        let mut f = V3::zeros();
        for l in &self.lobes[..self.n_lobes] {
            let v = self.lobe_eval(l.kind, wi);
            if v.max() <= 0.0 {
                continue;
            }
            let w = if l.under_coat { l.weight.component_mul(&atten) } else { l.weight };
            f += w.component_mul(&v);
        }
        f
    }

    fn pdf_local(&self, wi: &V3) -> f32 {
        if let Some(l) = &self.layered {
            return l.pdf(wi);
        }
        self.lobes[..self.n_lobes].iter().map(|l| l.prob * self.lobe_pdf(l.kind, wi)).sum()
    }

    fn lobe_eval(&self, kind: Kind, wi: &V3) -> V3 {
        let wo = &self.wo;
        match kind {
            Kind::Fuzz => V3::repeat(fuzz::fuzz_hat(wo, wi, self.fuzz_roughness) * wi.z.max(0.0)),
            Kind::Coat => match self.coat.reflection(wo, wi) {
                Some((val, _, m)) => V3::repeat(val * fresnel::dielectric(wo.dot(&m), self.eta_coat)),
                None => V3::zeros(),
            },
            Kind::Metal => match self.spec.reflection(wo, wi) {
                Some((val, _, m)) => self.fresnel_metal(wo.dot(&m)).component_mul(&self.metal_scale) * val,
                None => V3::zeros(),
            },
            Kind::Gloss => match self.spec.reflection(wo, wi) {
                Some((val, _, m)) => self.fresnel_dielectric_rgb(wo.dot(&m)).component_mul(&self.spec_tint) * val,
                None => V3::zeros(),
            },
            Kind::Translucent => self.translucent_eval(wi),
            Kind::Diffuse => {
                if wi.z <= 0.0 {
                    V3::zeros()
                } else {
                    diffuse::eon(wo, wi, self.rho, self.sigma) * wi.z
                }
            }
        }
    }

    fn lobe_pdf(&self, kind: Kind, wi: &V3) -> f32 {
        let wo = &self.wo;
        match kind {
            Kind::Fuzz | Kind::Diffuse => {
                if wi.z > 0.0 {
                    wi.z / PI
                } else {
                    0.0
                }
            }
            // Pure reflection lobes: bounded VNDF sampling (Eto & Tokuyoshi 2023)
            Kind::Coat => self.coat.pdf_reflection_bounded(wo, wi),
            Kind::Metal | Kind::Gloss => self.spec.pdf_reflection_bounded(wo, wi),
            Kind::Translucent => self.translucent_pdf(wi),
        }
    }

    fn lobe_sample(&self, kind: Kind, u1: f32, u2: f32, u3: f32) -> Option<V3> {
        let wo = &self.wo;
        // Pure reflection lobes: bounded VNDF sampling (fewer samples below the surface)
        let reflect_with = |ggx: &Ggx| ggx.sample_reflection_bounded(wo, u1, u2);
        match kind {
            Kind::Fuzz | Kind::Diffuse => Some(microfacet::cosine_hemisphere(u1, u2)),
            Kind::Coat => reflect_with(&self.coat),
            Kind::Metal | Kind::Gloss => reflect_with(&self.spec),
            Kind::Translucent => {
                let m = self.spec.sample_vndf(wo, u1, u2);
                let fr = self.fresnel_dielectric_rgb(wo.dot(&m)).mean();
                if u3 < fr {
                    let wi = microfacet::reflect(wo, &m);
                    (wi.z > 0.0).then_some(wi)
                } else if self.thin_walled {
                    let r = microfacet::reflect(wo, &m);
                    let wi = V3::new(r.x, r.y, -r.z);
                    (wi.z < 0.0).then_some(wi)
                } else {
                    let wi = microfacet::refract(wo, &m, self.eta)?;
                    (wi.z < 0.0).then_some(wi)
                }
            }
        }
    }

    // ---- rough dielectric (reflection + refraction), after Walter et al. / PBRT ----

    /// Half vector of a refraction pair and the Jacobian denominator.
    fn refraction_half(&self, wi: &V3) -> Option<(V3, f32)> {
        let wo = &self.wo;
        let mut wm = wi * self.eta + wo;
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
        let denom = (wi.dot(&wm) + wo.dot(&wm) / self.eta).powi(2);
        (denom > 1e-12).then_some((wm, denom))
    }

    fn translucent_eval(&self, wi: &V3) -> V3 {
        let wo = &self.wo;
        if wi.z == 0.0 {
            return V3::zeros();
        }
        if wi.z > 0.0 {
            return match self.spec.reflection(wo, wi) {
                Some((val, _, m)) => self.fresnel_dielectric_rgb(wo.dot(&m)).component_mul(&self.spec_tint) * val,
                None => V3::zeros(),
            };
        }
        if self.thin_walled {
            // Thin wall: light passes straight through, blurred like the reflection
            let mirrored = V3::new(wi.x, wi.y, -wi.z);
            return match self.spec.reflection(wo, &mirrored) {
                Some((val, _, m)) => {
                    (V3::repeat(1.0) - self.fresnel_dielectric_rgb(wo.dot(&m))).component_mul(&self.trans_tint) * val
                }
                None => V3::zeros(),
            };
        }
        let Some((wm, denom)) = self.refraction_half(wi) else { return V3::zeros() };
        let f = self.fresnel_dielectric_rgb(wo.dot(&wm));
        let bt = self.spec.d(&wm) * self.spec.g2(wo, wi) * (wi.dot(&wm) * wo.dot(&wm) / (wi.z * wo.z * denom)).abs()
            / (self.eta * self.eta);
        (V3::repeat(1.0) - f).component_mul(&self.trans_tint) * (bt * wi.z.abs())
    }

    fn translucent_pdf(&self, wi: &V3) -> f32 {
        let wo = &self.wo;
        if wi.z > 0.0 {
            let m = (wo + wi).normalize();
            let fr = self.fresnel_dielectric_rgb(wo.dot(&m)).mean();
            return self.spec.reflection(wo, wi).map_or(0.0, |(_, p, _)| p * fr);
        }
        if wi.z == 0.0 {
            return 0.0;
        }
        if self.thin_walled {
            let mirrored = V3::new(wi.x, wi.y, -wi.z);
            return match self.spec.reflection(wo, &mirrored) {
                Some((_, p, m)) => p * (1.0 - self.fresnel_dielectric_rgb(wo.dot(&m)).mean()),
                None => 0.0,
            };
        }
        let Some((wm, denom)) = self.refraction_half(wi) else { return 0.0 };
        let fr = self.fresnel_dielectric_rgb(wo.dot(&wm)).mean();
        self.spec.pdf_vndf(wo, &wm) * wi.dot(&wm).abs() / denom * (1.0 - fr)
    }
}
