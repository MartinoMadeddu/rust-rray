//! Unidirectional path tracer with next-event estimation (light BVH, environment,
//! distant lights) and MIS against BSDF sampling.

use super::*;
use crate::shading::material::Material;
use crate::shading::subsurface::{sample_hg, Rng, Subsurface};
use crate::film::lpe::LpePath;
use crate::shading::Frame;
use crate::shading::LobeClass;

/// GGX α below which reflection lobes count as smooth for "caustics off" (the same
/// threshold path regularization roughens up to).
const CAUSTIC_ALPHA: f32 = 0.3;

/// Lowest Russian-roulette survival probability (caps the boost of survivors at 20×).
const MIN_SURVIVAL: f32 = 0.05;

/// Light groups light path expressions and `light_groups` tell apart (the
/// rest go with the last).
const MAX_GROUPS: usize = crate::film::aov::LIGHT_GROUPS;
/// `light_groups`' emission, in `AovSample::groups`.
const EMITTED: usize = crate::film::aov::LIGHT_GROUPS;

/// Light group `g`'s place in `AovSample::groups`.
fn lg(g: u16) -> usize {
    (g as usize).min(MAX_GROUPS - 1)
}

impl<'a> Tracer<'a> {
    /// Unidirectional path tracer with next-event estimation.
    ///
    /// * delta / point lights (sun, USD lights) are sampled explicitly
    /// * the environment is sampled explicitly (MIS-compensated distribution) *and*
    ///   reached by BSDF samples, combined with the balance heuristic (measured
    ///   better than the power heuristic with compensation, one sample each)
    /// * glass interiors attenuate by Beer's law; dispersion locks the path to one channel
    /// * firefly clamp on indirect light only (contributions after ≥ 1 bounce)
    /// * path regularization: near-specular lobes are roughened once the path has
    ///   bounced off a non-specular surface (PBRT-v4 §13.4.1)
    ///
    /// With `aov`, what the path adds is also split into AOVs there (see
    /// [`crate::film::aov`]): `parts` is how the first surface's BSDF sample
    /// splits by shading AOV, set once the path leaves it.
    pub(super) fn trace_path(&self, primary: &Ray<f32, 3>, diff: Option<RayDiff>, ps: &mut PathSampler, stats: &mut Stats, mut aov: Option<&mut AovSample>) -> (V3, f32) {
        let mut parts: Option<[V3; 7]> = None;
        // Light path expressions: where the path stands in each (see
        // `crate::film::lpe`)
        let lpe = self.lpe.as_ref().filter(|_| aov.is_some());
        let mut lp = lpe.map(|l| l.start());
        // Light sampled, split by group and lobe: only with AOVs
        let groups = self.lights.groups.len().clamp(1, MAX_GROUPS);
        let mut by_group: Vec<[V3; 7]> = if aov.is_some() { vec![[V3::zeros(); 7]; groups] } else { Vec::new() };
        // Light `c` arriving by `event` into the expressions it ends
        let ends = |lp: &Option<LpePath>, a: &mut AovSample, event: u16, c: V3| {
            if let (Some(set), Some(p)) = (lpe, lp) {
                p.light(set, event, c, &mut a.lpe);
            }
        };
        let max_depth = self.s.max_bounces;
        // Bounces off hair count apart, up to their own limit: light goes
        // deep into a groom (light hair most)
        let max_hair = self.s.hair_bounces;
        let mut hair_depth = 0u32;
        // Scattering events in volumes, counted apart (their own limit)
        let mut volume_depth = 0u32;
        let volumes = !self.scene.media.is_empty();
        let mut vrng = Rng::new((primary.direction.x.to_bits() as u64) << 32 ^ (primary.direction.y.to_bits() as u64) << 16 ^ primary.direction.z.to_bits() as u64 ^ (primary.origin.x.to_bits() as u64) << 24);
        let n_env = self.s.ibl_samples.max(1);
        let mut ray = Ray::new(primary.origin, primary.direction);
        let mut throughput = V3::repeat(1.0);
        let mut radiance = V3::zeros();
        let mut last_pdf = 0.0f32; // pdf of the BSDF sample that produced `ray` (0 = camera)
        let mut medium: Option<V3> = None;
        let mut channel: Option<usize> = None;
        let mut cutouts = 0;
        // Path state: ray type, depths by lobe class, ray cone, non-specular bounce seen
        let mut path = PathState::camera(self.pixel_spread, diff);
        // Transmissive shadows: after a diffuse / rough bounce, the path has since passed
        // through a transmissive surface. Light it then reaches (environment, area
        // lights) is already delivered by the tinted shadow rays, so it isn't added
        // again ("caustics off"); emissive surfaces still are (shadow rays don't sample them)
        let mut through_transmission = false;
        // Where the path came into transmissive surfaces from, while
        // `through_transmission`: that vertex's BSDF pdf, its environment
        // samples, its link group, whether it skipped light sampling, and its
        // depth. The environment reached through them is added under MIS
        // against that vertex's environment sampling: compensated sampling
        // (`Environment`) leaves the parts of the map below its average to
        // BSDF sampling, so a shadow ray through glass can't carry them alone
        // (an eye's iris, lit from the dim side of an HDRI, went black).
        let mut before_glass: Option<(f32, u32, u16, bool, u32)> = None;
        // The previous vertex skipped light sampling (a transmissive surface reached
        // after a diffuse bounce), so its BSDF ray takes full MIS weight
        let mut prev_skipped_nee = false;
        // Product of η² over refractions so far (Russian roulette, PBRT-v4's etaScale)
        let mut eta_scale = 1.0f32;
        // Alpha: did the camera ray land on a (non-cutout) surface?
        let mut covered = false;

        // Previous shading point (for light-selection pdfs when a BSDF ray hits a light)
        let mut prev: Option<(P3, V3)> = None;
        // The last surface's link group: lights it is not linked to don't
        // reach it by BSDF sampling either
        let mut prev_link: u16 = 0;
        let n_ls = self.s.light_samples.max(1);
        // The light samples (environment, local) the previous vertex took
        let mut prev_counts = (n_env, n_ls);
        // Past the last shading vertex: this ray only collects what it sees directly
        // (environment, area lights, emission), completing the MIS of the previous
        // vertex's light sampling, then the path ends
        let mut terminal = false;
        // Add light arriving at shading vertex `vertex` (0 = the camera hit). Light at
        // vertex ≥ 1 has already bounced once before reaching the camera: clamp it.
        // Light sampling at vertex k passes k; light found by the ray leaving vertex k
        // (environment, area lights, emission) also belongs to vertex k, i.e. path.depth − 1.
        let clamp = self.s.clamp;
        // Returns what it added (clamped), for the AOVs
        let add = |radiance: &mut V3, c: V3, vertex: u32| -> V3 {
            let c = match c.max() {
                m if vertex >= 1 && clamp > 0.0 && m > clamp => c * (clamp / m),
                _ => c,
            };
            *radiance += c;
            c
        };
        loop {
            let hit = self.closest_hit(&ray, stats);
            // Volumes: where the ray collides in one before the surface, if
            // it does (delta tracking)
            let mut glow = V3::zeros();
            let collision = if volumes { self.media_collision(&ray, hit.as_ref().map_or(f32::INFINITY, |h| h.Rl), &mut throughput, &mut glow, &mut vrng) } else { None };
            // Volumes' emission along the ray (fire): not light-sampled, so no
            // MIS weight
            if glow.max() > 0.0 {
                let c = add(&mut radiance, glow, path.depth.saturating_sub(1));
                if let Some(a) = aov.as_deref_mut() {
                    match path.depth {
                        0 => a.add(Aov::Emission, c),
                        d => a.light(c, d - 1, None),
                    }
                }
            }
            if volumes && throughput.max() <= 0.0 {
                break;
            }
            // Area lights along this ray (they don't occlude; the ray carries on)
            if self.lights.has_area_lights() {
                let t_scene = collision.map_or_else(|| hit.as_ref().map_or(f32::INFINITY, |h| h.Rl), |c| c.0);
                if let Some(lh) = self.lights.intersect(&ray.origin, &ray.direction, t_scene) {
                    let le = self.lights.hit_radiance(&lh, &ray.direction) * self.s.usd_light_scale;
                    if path.depth == 0 && cutouts == 0 {
                        if lh.camera_visible || self.s.lights_camera_visible {
                            let c = throughput.component_mul(&le);
                            radiance += c;
                            if let Some(a) = aov.as_deref_mut() {
                                a.add(Aov::Emission, c);
                                a.groups[lg(lh.group)] += c;
                                ends(&lp, a, lpe.map_or(0, |l| l.alphabet.light(lh.group)), c);
                            }
                        }
                    } else if le.max() > 0.0 && !through_transmission && lh.light_link & self.scene.link_mask(prev_link).unlit == 0 {
                        // MIS against light sampling (power heuristic)
                        let w = match prev {
                            _ if prev_skipped_nee => 1.0,
                            Some((pp, pn)) if last_pdf > 0.0 => {
                                let pl = self.lights.pdf_hit(&pp, &pn, &lh) * prev_counts.1 as f32;
                                last_pdf * last_pdf / (last_pdf * last_pdf + pl * pl)
                            }
                            _ => 1.0,
                        };
                        let c = add(&mut radiance, throughput.component_mul(&le) * w, path.depth.saturating_sub(1));
                        if let Some(a) = aov.as_deref_mut() {
                            match path.depth {
                                0 => a.add(Aov::Emission, c),
                                d => a.light(c, d - 1, parts.as_ref()),
                            }
                            a.groups[lg(lh.group)] += c;
                            ends(&lp, a, lpe.map_or(0, |l| l.alphabet.light(lh.group)), c);
                        }
                    }
                }
            }
            // A collision in a volume: what its albedo scatters is lit there
            // (light sampled through the phase function), and, within the
            // volume depth, the path goes on in a direction the phase picks
            if let Some((t, mi)) = collision {
                let m = &self.scene.media[mi];
                if path.depth == 0 {
                    covered = true;
                }
                if terminal {
                    break;
                }
                // (throughput: weighted by what it scatters, by the tracking)
                let p = ray.origin + ray.direction * t;
                // Past the volume depth, light sampling takes all the weight
                let goes_on = volume_depth < self.s.volume_depth;
                ps.set_bounce(path.depth + 4000);
                let counts = (n_env, n_ls);
                let lit = self.direct_light_medium(&p, &ray.direction, m, counts, goes_on, ps, stats);
                let c = add(&mut radiance, throughput.component_mul(&lit), path.depth);
                if let Some(a) = aov.as_deref_mut() {
                    a.light(c, path.depth, None);
                }
                if !goes_on {
                    break;
                }
                volume_depth += 1;
                let wi = m.phase.sample(&ray.direction, vrng.next(), vrng.next(), vrng.next());
                last_pdf = m.phase.eval(ray.direction.dot(&wi));
                prev = Some((p, V3::zeros()));
                prev_counts = counts;
                prev_link = 0;
                prev_skipped_nee = false;
                through_transmission = false;
                before_glass = None;
                medium = None;
                path.diff = None;
                path.cone_spread += self.pixel_spread;
                ray = Ray::new(p, wi);
                path.bounce(LobeClass::Diffuse, false);
                if path.depth >= 3 {
                    let rr = throughput.max();
                    if rr < 1.0 {
                        let q = (1.0 - rr.max(MIN_SURVIVAL)).max(0.0);
                        if vrng.next() < q {
                            break;
                        }
                        throughput /= 1.0 - q;
                    }
                }
                if !throughput.iter().all(|x| x.is_finite()) {
                    break;
                }
                continue;
            }
            let Some(mut h) = hit else {
                let d = ray.direction;
                if path.depth == 0 {
                    let c = throughput.component_mul(&self.camera_background(&d));
                    radiance += c;
                    if let Some(a) = aov.as_deref_mut() {
                        a.add(Aov::Background, c);
                        // The dome's (or the sky's) group: the camera sees it
                        a.groups[lg(self.lights.env_group)] += c;
                        ends(&lp, a, crate::film::lpe::BACKGROUND, c);
                    }
                } else if through_transmission {
                    // Through glass, from the vertex before it: MIS against its
                    // environment sampling, whose shadow rays crossed the glass
                    if let Some((pdf, n, link, skipped, vertex)) = before_glass.filter(|_| self.env_on) {
                        if self.lights.env_light_link & self.scene.link_mask(link).unlit == 0 {
                            let env_pdf = self.env.pdf(&self.to_env(&d)) * n as f32;
                            let w = if pdf > 0.0 && !skipped { 1.0 - self.env.mis_light_weight(env_pdf, pdf) } else { 1.0 };
                            let c = add(&mut radiance, throughput.component_mul(&self.env_light(&d)) * w, vertex);
                            if let Some(a) = aov.as_deref_mut() {
                                a.light(c, vertex, parts.as_ref());
                                a.groups[lg(self.lights.env_group)] += c;
                                ends(&lp, a, lpe.map_or(0, |l| l.alphabet.light(self.lights.env_group)), c);
                            }
                        }
                    }
                } else if self.env_on && self.lights.env_light_link & self.scene.link_mask(prev_link).unlit == 0 {
                    // MIS against environment sampling (power or balance heuristic, per map)
                    let env_pdf = self.env.pdf(&self.to_env(&d)) * prev_counts.0 as f32;
                    let w = if last_pdf > 0.0 && !prev_skipped_nee { 1.0 - self.env.mis_light_weight(env_pdf, last_pdf) } else { 1.0 };
                    let c = add(&mut radiance, throughput.component_mul(&self.env_light(&d)) * w, path.depth - 1);
                    if let Some(a) = aov.as_deref_mut() {
                        a.light(c, path.depth - 1, parts.as_ref());
                        a.groups[lg(self.lights.env_group)] += c;
                        ends(&lp, a, lpe.map_or(0, |l| l.alphabet.light(self.lights.env_group)), c);
                    }
                }
                break;
            };

            // Absorption inside a dielectric medium
            if let Some(mu) = medium {
                throughput = throughput.component_mul(&mu.map(|m| (-m * h.Rl).exp()));
            }

            path.cone_width += path.cone_spread * h.Rl;
            // Image derivatives: exact from the ray differential, else from the cone
            Self::differentials(&mut h, path.diff.as_ref(), path.cone_width);
            let (mut mat, closure) = self.shade(&mut h, path.cone_width);
            if self.s.regularize && path.non_specular {
                mat.regularize();
            }

            // Fixed dimension block per path vertex (cutout pass-throughs get their own)
            ps.set_bounce(path.depth + 1000 * cutouts);
            // geometry_opacity: stochastic cutout
            if mat.geometry_opacity < 1.0 && ps.get1(dim::CUTOUT) >= mat.geometry_opacity {
                cutouts += 1;
                if cutouts > 32 {
                    break;
                }
                ray = Ray::new(self.offset(&h, &ray.direction), ray.direction);
                // Straight through: the differential's origin moves to the hit
                path.diff = path.diff.filter(|_| h.diff_exact).map(|d| RayDiff { dodx: h.dPdx, dody: h.dPdy, ..d });
                continue;
            }

            if path.depth == 0 {
                covered = true;
                if let Some(a) = aov.as_deref_mut() {
                    // What the camera sees first: P, N (after bump), restP
                    a.hit = true;
                    a.set(Aov::P, h.P.coords);
                    a.set(Aov::N, h.N);
                    if self.rest_p {
                        a.set(Aov::RestP, self.rest_of(&h));
                    }
                }
            }
            // Keep the shading normal consistent with the view and the real surface
            Self::adapt_normal(&mut h, &-ray.direction);
            let mut state = State::new(h.P, h.N, -ray.direction, h.front);
            state.walk = self.s.subsurface_walk;
            state.soft_hair = h.hair.soft.unwrap_or(self.s.soft_hair) && path.depth >= 1;
            state.spread_hair = h.hair.far.unwrap_or(self.s.far_hair);
            let on_hair = h.curve;
            if h.curve {
                // A hair lobe's frame: the fibre, its ribbon's facing normal, h
                state.fibre = Some((h.tangent, h.Ng, 2.0 * h.bv - 1.0));
            }
            let mut bsdf = match &closure {
                // Closure material: the closure tree flattened into a layered lobe list
                Some((net, outs)) => match net.surface() {
                    Some(surface) => OpenPbrBsdf::prepare_layered(surface, outs, &state, self.s.regularize && path.non_specular),
                    None => OpenPbrBsdf::prepare(&mat, &state, channel, ps.get1(dim::CHANNEL)),
                },
                None => OpenPbrBsdf::prepare(&mat, &state, channel, ps.get1(dim::CHANNEL)),
            };
            if let Some(w) = bsdf.channel_weight {
                throughput = throughput.component_mul(&w);
            }
            channel = bsdf.selected_channel;

            // Caustics off (path regularization off): after a diffuse bounce, smooth
            // reflections aren't followed. Otherwise a path occasionally finds a bright
            // light through a mirror-like reflection: reflective caustic fireflies. Only
            // after a diffuse bounce, as Arnold's caustics off: after a glossy one (a
            // polished metal seeing itself) they are kept, or interreflections go black
            if !self.s.regularize && path.diffuse_depth > 0 {
                bsdf.drop_smooth_reflection(CAUSTIC_ALPHA);
            }
            if path.depth == 0 {
                if let Some(a) = aov.as_deref_mut() {
                    a.set(Aov::DiffuseAlbedo, bsdf.diffuse_albedo());
                }
            }
            // Emissive surfaces are not light-sampled, so no MIS weight here
            let c = add(&mut radiance, throughput.component_mul(&bsdf.emission), path.depth.saturating_sub(1));
            if let Some(a) = aov.as_deref_mut() {
                match path.depth {
                    0 => a.add(Aov::Emission, c),
                    d => a.light(c, d - 1, parts.as_ref()),
                }
                if c.max() > 0.0 {
                    a.groups[EMITTED] += c;
                    ends(&lp, a, crate::film::lpe::EMISSION, c);
                }
            }
            if terminal {
                // The last ray meets glass its vertex's shadow rays cross: on
                // through it, straight and tinted as they are, to the
                // environment it completes the MIS of (else that light is lost)
                if self.transmissive_shadows && path.non_specular && cutouts <= 32 && self.shadow_transmits(&h) {
                    let (tint, _) = self.shadow_tint(&mut h);
                    throughput = throughput.component_mul(&tint);
                    if !through_transmission {
                        before_glass = Some((last_pdf, prev_counts.0, prev_link, prev_skipped_nee, path.depth.saturating_sub(1)));
                        through_transmission = true;
                    }
                    if throughput.max() > 1e-6 {
                        cutouts += 1;
                        ray = Ray::new(self.offset(&h, &ray.direction), ray.direction);
                        continue;
                    }
                }
                break;
            }

            // A transmissive surface reached after a diffuse / rough bounce: its light
            // sampling would add caustics on top of the transmissive shadows that already
            // carry that light, so skip it ("caustics off")
            // Does light actually pass through the surface at this hit? (transmission or
            // partial opacity in the evaluated material, not just the material type)
            let hit_transmits = mat.geometry_opacity < 1.0
                || match bsdf.layered_transmission() {
                    Some(t) => t.max() > 1e-4,
                    None => mat.transmission_weight > 0.0,
                };
            let skip_nee = self.transmissive_shadows && path.non_specular && hit_transmits && self.shadow_transmits(&h);
            let counts = (n_env, n_ls);
            if !skip_nee {
                // The first surface's light sampling, split by lobe exactly
                let split = path.depth == 0 && aov.is_some();
                let need = split || lp.is_some() || (self.light_groups && aov.is_some());
                if need {
                    by_group.fill([V3::zeros(); 7]);
                }
                let lit = self.direct_light(&bsdf, &h, counts, ps, stats, need.then_some(&mut by_group[..]));
                let t = throughput.component_mul(&lit);
                let c = add(&mut radiance, t, path.depth);
                if let Some(a) = aov.as_deref_mut() {
                    if split {
                        let mut by = [V3::zeros(); 7];
                        for g in &by_group {
                            for (b, p) in by.iter_mut().zip(g) {
                                *b += p;
                            }
                        }
                        a.add(Aov::Direct, c);
                        for (k, b) in crate::film::aov::SHADING.iter().zip(&by) {
                            a.add(*k, throughput.component_mul(b));
                        }
                        a.add(Aov::HairCombined, throughput.component_mul(&by[6]));
                    } else {
                        a.light(c, path.depth, parts.as_ref());
                    }
                    // As clamped
                    let k = if t.max() > 0.0 { c.max() / t.max() } else { 0.0 };
                    if self.light_groups {
                        Self::by_light_group(&by_group, throughput * k, &mut a.groups);
                    }
                    if let (Some(set), Some(p)) = (lpe, &lp) {
                        p.sampled(set, &by_group, throughput * k, &mut a.lpe);
                    }
                }
            }
            // Whether the vertex the ray arriving here came from skipped light
            // sampling (`before_glass`), before this one's is kept
            let arriving_skipped = prev_skipped_nee;
            prev_skipped_nee = skip_nee;
            // Last vertex: still sample the BSDF and trace that ray, so light sampling's
            // MIS partner (BSDF sampling) contributes; without it the MIS-weighted light
            // samples here would be missing their other half (energy loss + noise)
            let surface_depth = path.depth - hair_depth - volume_depth;
            if if on_hair { hair_depth >= max_hair } else { surface_depth >= max_depth } {
                terminal = true;
            }

            // Subsurface: by its share, a random walk inside the mesh in place of
            // the BSDF's sample; out of it, on as a white diffuse surface
            if let Some(sss) = bsdf.subsurface {
                let mean = |v: &V3| (v.x + v.y + v.z) / 3.0;
                // The walk against what the rest of the BSDF reflects (its
                // diffuse and its glossy lobes): all subsurface, always a walk
                let mine = mean(&sss.weight.component_mul(&sss.color));
                let rest = mean(&bsdf.diffuse_albedo()) + bsdf.glossy_estimate();
                let p = if rest <= 1e-4 { 1.0 } else { (mine / (mine + rest)).clamp(0.05, 0.98) };
                if ps.get1(dim::SSS) < p {
                    // Its first steps from the path's sampler (stratified
                    // across the pixel's samples), the rest from a generator
                    // seeded by it
                    let [in_u, in_v] = ps.get2(dim::SSS_IN);
                    let [turn_u, turn_v] = ps.get2(dim::SSS_TURN);
                    let first = [in_u, in_v, ps.get1(dim::SSS_CHANNEL), ps.get1(dim::SSS_STEP), turn_u, turn_v];
                    let seed = (h.P.x.to_bits() as u64) << 32 ^ (h.P.y.to_bits() as u64) << 16 ^ h.P.z.to_bits() as u64 ^ (ps.get1(dim::RR).to_bits() as u64) << 7 ^ path.depth as u64;
                    let mut rng = Rng::new(seed);
                    let (exit, w) = match self.walk(&h, &-ray.direction, &sss, first, &mut rng, stats) {
                        Walk::Out(hx, w) => (hx, w),
                        Walk::Absorbed => break,
                        Walk::Lost => {
                            // An open mesh: as the diffuse lobe it was
                            stats.sss_lost += 1;
                            (h, sss.color)
                        }
                    };
                    throughput = throughput.component_mul(&sss.weight.component_mul(&w)) / p;
                    if path.depth == 0 && aov.is_some() {
                        let mut one = [V3::zeros(); 7];
                        one[3] = V3::repeat(1.0);
                        parts = Some(one);
                    }
                    // The walk is the subsurface event; out of it, no other
                    if let (Some(set), Some(p)) = (lpe, lp.as_mut()) {
                        let mut sss_only = [V3::zeros(); 6];
                        sss_only[3] = V3::repeat(1.0);
                        p.bounce(set, &sss_only);
                    }
                    let white = Material { base_color: [1.0; 3], base_weight: 1.0, specular_weight: 0.0, ..Material::default() };
                    let lambert = OpenPbrBsdf::prepare(&white, &State::new(exit.P, exit.N, exit.N, true), None, 0.0);
                    let need = lp.is_some() || (self.light_groups && aov.is_some());
                    if need {
                        by_group.fill([V3::zeros(); 7]);
                    }
                    let lit = self.direct_light(&lambert, &exit, (n_env, n_ls), ps, stats, need.then_some(&mut by_group[..]));
                    let t = throughput.component_mul(&lit);
                    let c = add(&mut radiance, t, path.depth);
                    if let Some(a) = aov.as_deref_mut() {
                        a.light(c, path.depth, parts.as_ref());
                        let k = if t.max() > 0.0 { c.max() / t.max() } else { 0.0 };
                        if self.light_groups {
                            Self::by_light_group(&by_group, throughput * k, &mut a.groups);
                        }
                        if let (Some(set), Some(p)) = (lpe, &lp) {
                            p.sampled_here(set, &by_group, throughput * k, &mut a.lpe);
                        }
                    }
                    let Some(sample) = lambert.sample(ps.bsdf_sample()) else { break };
                    prev = Some((exit.P, exit.N));
                    prev_counts = (n_env, n_ls);
                    prev_link = exit.link;
                    throughput = throughput.component_mul(&sample.weight);
                    last_pdf = sample.pdf;
                    path.cone_spread += self.pixel_spread;
                    path.diff = None;
                    through_transmission = false;
                    before_glass = None;
                    ray = Ray::new(self.offset(&exit, &sample.wi), sample.wi);
                    path.bounce(sample.lobe, false);
                    if !terminal && path.depth >= 3 {
                        let rr = (throughput * eta_scale).max();
                        if rr < 1.0 {
                            let q = (1.0 - rr.max(MIN_SURVIVAL)).max(0.0);
                            if ps.get1(dim::RR) < q {
                                break;
                            }
                            throughput /= 1.0 - q;
                        }
                    }
                    if !throughput.iter().all(|x| x.is_finite()) {
                        break;
                    }
                    continue;
                }
                throughput /= 1.0 - p;
            }

            // Lobe choice, direction and refraction choice (one jointly stratified
            // 4D point with the Z-Sobol 4D sampler)
            let Some(sample) = bsdf.sample(ps.bsdf_sample()) else { break };
            // A sampled direction on opposite sides of the shading and geometric
            // normals would pass through the surface: end the path
            if !Self::consistent(&h, &sample.wi) {
                break;
            }
            // Leaving the first surface: how this direction splits by lobe
            if path.depth == 0 && aov.is_some() {
                let by = bsdf.eval_parts(&sample.wi);
                // The shading six add up to it (the 7th, hair's, is within them)
                let total = by[..6].iter().fold(V3::zeros(), |t, b| t + b);
                parts = Some(by.map(|b| V3::from_fn(|i, _| if total[i] > 0.0 { b[i] / total[i] } else { 0.0 })));
            }
            // The expressions: the path split among the lobes by their share
            // of this direction (a delta lobe's, which has none: by the
            // lobe sampled)
            if let (Some(set), Some(p)) = (lpe, lp.as_mut()) {
                let by = bsdf.eval_parts(&sample.wi);
                let total = by[..6].iter().fold(V3::zeros(), |t, b| t + b);
                let picked = match sample.lobe {
                    LobeClass::Diffuse => 0,
                    LobeClass::Glossy => 1,
                    LobeClass::Transmission => 2,
                };
                let shares: [V3; 6] = std::array::from_fn(|k| {
                    V3::from_fn(|i, _| if total[i] > 0.0 { by[k][i] / total[i] } else if k == picked { 1.0 } else { 0.0 })
                });
                p.bounce(set, &shares);
            }
            // The vertex this ray came from, for `before_glass`
            let arriving = (last_pdf, prev_counts.0, prev_link, arriving_skipped, path.depth.saturating_sub(1));
            prev = Some((h.P, h.N));
            prev_counts = counts;
            prev_link = h.link;
            throughput = throughput.component_mul(&sample.weight);
            // Refraction scales radiance by 1/η²; roulette compensates (PBRT's etaScale)
            if sample.transmitted {
                eta_scale *= sample.eta * sample.eta;
            }
            last_pdf = sample.pdf;
            // Secondary rays see textures through wider cones (cheap ray-cone heuristic)
            path.cone_spread += if sample.pdf < 50.0 { 0.2 } else { self.pixel_spread };
            if sample.transmitted && !bsdf.thin_walled() {
                medium = if h.front { bsdf.interior_absorption } else { None };
            }
            // Ray differentials survive specular bounces only; afterwards the cone is used
            path.diff = match path.diff {
                Some(d) if sample.specular && h.diff_exact => Self::propagate(&h, &d, &sample.wi, sample.transmitted),
                _ => None,
            };
            ray = Ray::new(self.offset(&h, &sample.wi), sample.wi);
            if self.transmissive_shadows {
                if sample.transmitted && path.non_specular && hit_transmits && self.shadow_transmits(&h) {
                    if !through_transmission {
                        before_glass = Some(arriving);
                    }
                    through_transmission = true;
                } else if !sample.transmitted && !sample.specular {
                    // A new diffuse / rough reflection: what follows is ordinary indirect light
                    through_transmission = false;
                    before_glass = None;
                }
            }
            path.bounce(sample.lobe, sample.specular);
            if on_hair {
                hair_depth += 1;
            }

            // Russian roulette (not needed for the final, emission-only ray)
            if !terminal {
                if self.s.legacy_roulette {
                    if path.depth >= 3 {
                        let q = throughput.max().clamp(0.05, 0.95);
                        if ps.get1(dim::RR) > q {
                            break;
                        }
                        throughput /= q;
                    }
                } else if path.depth >= 3 {
                    // From the 3rd bounce (starting at the 2nd, as PBRT-v4 does, measured up to
                    // 1.7× more noise in indirect-lit areas for ~10 % less time): survive with
                    // probability max(throughput · etaScale) when that's below 1, so bright paths
                    // always continue and refraction's radiance scaling doesn't make paths
                    // inside glass die early
                    // Survival is kept ≥ 5 % so surviving paths are boosted at most 20× (still
                    // unbiased; avoids rare, extreme samples from very dim paths)
                    let rr = (throughput * eta_scale).max();
                    if rr < 1.0 {
                        let q = (1.0 - rr.max(MIN_SURVIVAL)).max(0.0);
                        if ps.get1(dim::RR) < q {
                            break;
                        }
                        throughput /= 1.0 - q;
                    }
                }
            }
            if !throughput.iter().all(|x| x.is_finite()) {
                break;
            }
        }
        (radiance, if covered { 1.0 } else { 0.0 })
    }

    /// Light sampled, split by group (`by`, as `direct_light` gives it),
    /// times `scale`, into `groups`.
    fn by_light_group(by: &[[V3; 7]], scale: V3, groups: &mut [V3]) {
        for (g, parts) in by.iter().enumerate() {
            let total = parts[..6].iter().fold(V3::zeros(), |t, p| t + p);
            groups[lg(g as u16)] += total.component_mul(&scale);
        }
    }

    /// Next-event estimation: sun, USD lights and the environment.
    /// With `by`, also split by light group and shading AOV there (`by[g]`
    /// adding up to group `g`'s; `by` as long as `LightSet::groups`, at least
    /// one).
    fn direct_light(&self, bsdf: &OpenPbrBsdf, h: &Hit, (n_env, n_ls): (u32, u32), ps: &mut PathSampler, stats: &mut Stats, mut by: Option<&mut [[V3; 7]]>) -> V3 {
        let mut sum = V3::zeros();
        // f·k of group g into the sum, and its parts into `by`
        let mut put = |sum: &mut V3, g: u16, f: V3, k: V3, wi: &V3| {
            *sum += f.component_mul(&k);
            if let Some(by) = by.as_deref_mut() {
                let at = (g as usize).min(by.len() - 1);
                for (b, p) in by[at].iter_mut().zip(bsdf.eval_parts(wi)) {
                    *b += p.component_mul(&k);
                }
            }
        };

        if self.sun && Self::consistent(h, &self.light_dir) {
            let l = self.light_dir;
            let f = bsdf.eval(&l);
            if f.max() > 0.0 {
                let vis = if self.s.shadows { self.visibility(self.offset(h, &l), l, f32::INFINITY, stats, 0).0 } else { V3::repeat(1.0) };
                put(&mut sum, 0, f, vis * self.s.sun_intensity, &l);
            }
        }

        // Light linking: the links this surface is left out of
        let unlit = self.scene.link_mask(h.link).unlit;

        // Distant USD lights: few and at infinity, sampled directly at every hit
        for (li, dl) in self.lights.distant.iter().enumerate() {
            if dl.light_link & unlit != 0 {
                continue;
            }
            let u = ps.get2(dim::DISTANT + 2 * li as u32);
            let l = if dl.angle > 0.0 { cone_sample(&dl.dir, dl.angle * 0.5, u) } else { dl.dir };
            if !Self::consistent(h, &l) {
                continue;
            }
            let f = bsdf.eval(&l);
            if f.max() <= 0.0 {
                continue;
            }
            let vis = if self.s.shadows { self.visibility(self.offset(h, &l), l, f32::INFINITY, stats, dl.shadow_link).0 } else { V3::repeat(1.0) };
            if vis.max() <= 0.0 {
                continue;
            }
            put(&mut sum, dl.group, f, dl.irradiance.component_mul(&vis) * self.s.usd_light_scale, &l);
        }

        // Local lights: picked through the light BVH by importance at this point,
        // sampled by solid angle, MIS-weighted against BSDF sampling (power heuristic)
        if self.lights.local_count() > 0 {
            for k in 0..n_ls {
                // Light pick and position on it (jointly stratified with Z-Sobol 4D)
                let (us, u) = ps.light_sample(k);
                let Some(ls) = self.lights.sample_local(&h.P, &h.N, us, u) else { continue };
                if ls.light_link & unlit != 0 || !Self::consistent(h, &ls.wi) {
                    continue;
                }
                let f = bsdf.eval(&ls.wi);
                if f.max() <= 0.0 {
                    continue;
                }
                let (vis, crossed) = if self.s.shadows {
                    self.visibility(self.offset(h, &ls.wi), ls.wi, ls.dist * (1.0 - 1e-4) - self.eps * 4.0, stats, ls.shadow_link)
                } else {
                    (V3::repeat(1.0), false)
                };
                if vis.max() <= 0.0 {
                    continue;
                }
                let pl = ls.pdf * n_ls as f32;
                // Through a transmissive surface, BSDF sampling no longer delivers this
                // light (it's suppressed there), so the light sample takes full weight
                let w = if ls.delta || crossed {
                    1.0
                } else {
                    let pb = bsdf.pdf(&ls.wi);
                    pl * pl / (pl * pl + pb * pb)
                };
                put(&mut sum, ls.group, f, ls.radiance.component_mul(&vis) * (self.s.usd_light_scale * w / pl), &ls.wi);
            }
        }

        // Environment: importance-sampled (compensated), MIS against BSDF sampling
        // (power heuristic for peaky maps, balance for broad ones)
        let env_lit = self.env_on && self.lights.env_light_link & unlit == 0;
        for k in 0..if env_lit { n_env } else { 0 } {
            let [e1, e2] = ps.get2(dim::ENV + 2 * k);
            let Some((d_env, env_pdf)) = self.env.sample(e1, e2) else { continue };
            let wi = self.from_env(&d_env);
            if !Self::consistent(h, &wi) {
                continue;
            }
            let f = bsdf.eval(&wi);
            if f.max() <= 0.0 {
                continue;
            }
            let (vis, _) = self.visibility(self.offset(h, &wi), wi, f32::INFINITY, stats, self.lights.env_shadow_link);
            if vis.max() <= 0.0 {
                continue;
            }
            let light_pdf = env_pdf * n_env as f32;
            // MIS through transmissive surfaces too: BSDF sampling carries the
            // environment through them (`before_glass`), and must, as
            // compensated sampling leaves it the map's dim parts
            let w = self.env.mis_light_weight(light_pdf, bsdf.pdf(&wi));
            put(&mut sum, self.lights.env_group, f, self.env.radiance(&d_env).component_mul(&vis) * (self.env_scale * w / light_pdf), &wi);
        }
        sum
    }
}

impl Tracer<'_> {
    /// Next-event estimation at a point in a volume, seen along `d`: sun,
    /// USD lights and the environment, through the medium's phase, their
    /// shadow rays through surfaces and volumes. `mis`: the path goes on by
    /// sampling the phase, so light samples are weighed against it (power
    /// heuristic); else they take all the weight, and the medium's
    /// approximate multiple scattering, if it has some, stands in for the
    /// bounces not traced.
    #[allow(clippy::too_many_arguments)]
    fn direct_light_medium(&self, p: &P3, d: &V3, m: &crate::volume::Medium, (n_env, n_ls): (u32, u32), mis: bool, ps: &mut PathSampler, stats: &mut Stats) -> V3 {
        let mut sum = V3::zeros();
        let octaves = if mis { 0.0 } else { m.multiple_scattering };
        // The phase (and octaves) times what reaches p along wi: surfaces'
        // visibility, volumes' transmittance
        let lit = |wi: &V3, max_t: f32, link: u64, stats: &mut Stats| -> V3 {
            let (surf, _) = if self.s.shadows { self.surfaces_visibility(*p, *wi, max_t, stats, link) } else { (V3::repeat(1.0), false) };
            if surf.max() <= 0.0 {
                return V3::zeros();
            }
            let tr = if self.s.shadows { self.media_transmittance(p, wi, max_t) } else { V3::repeat(1.0) };
            surf.component_mul(&m.phase.with_octaves(d.dot(wi), &tr, octaves, m.octaves))
        };
        if self.sun {
            let l = self.light_dir;
            sum += lit(&l, f32::INFINITY, 0, stats) * self.s.sun_intensity;
        }
        for (li, dl) in self.lights.distant.iter().enumerate() {
            let u = ps.get2(dim::DISTANT + 2 * li as u32);
            let l = if dl.angle > 0.0 { cone_sample(&dl.dir, dl.angle * 0.5, u) } else { dl.dir };
            sum += dl.irradiance.component_mul(&lit(&l, f32::INFINITY, dl.shadow_link, stats)) * self.s.usd_light_scale;
        }
        if self.lights.local_count() > 0 {
            for k in 0..n_ls {
                let (us, u) = ps.light_sample(k);
                // No normal: lights picked by their power and distance alone
                let Some(ls) = self.lights.sample_local(p, &V3::zeros(), us, u) else { continue };
                let f = m.phase.eval(d.dot(&ls.wi));
                let l = lit(&ls.wi, ls.dist * (1.0 - 1e-4) - self.eps * 4.0, ls.shadow_link, stats);
                if l.max() <= 0.0 {
                    continue;
                }
                let pl = ls.pdf * n_ls as f32;
                let w = if ls.delta || !mis { 1.0 } else { pl * pl / (pl * pl + f * f) };
                sum += ls.radiance.component_mul(&l) * (self.s.usd_light_scale * w / pl);
            }
        }
        if self.env_on {
            for k in 0..n_env {
                let [e1, e2] = ps.get2(dim::ENV + 2 * k);
                let Some((d_env, env_pdf)) = self.env.sample(e1, e2) else { continue };
                let wi = self.from_env(&d_env);
                let f = m.phase.eval(d.dot(&wi));
                let l = lit(&wi, f32::INFINITY, self.lights.env_shadow_link, stats);
                if l.max() <= 0.0 {
                    continue;
                }
                let light_pdf = env_pdf * n_env as f32;
                let w = if mis { self.env.mis_light_weight(light_pdf, f) } else { 1.0 };
                sum += self.env.radiance(&d_env).component_mul(&l) * (self.env_scale * w / light_pdf);
            }
        }
        sum
    }
}

/// How a subsurface walk ended.
enum Walk {
    /// Out of the mesh there, with its weight
    Out(Hit, V3),
    /// Absorbed inside (roulette)
    Absorbed,
    /// No way out found: an open mesh or a single sheet
    Lost,
}

/// Steps before a walk gives up (absorbed).
const WALK_STEPS: usize = 256;

impl Tracer<'_> {
    /// A random walk into the mesh at `h` (from outside, seen from `wo`): in
    /// by a rough refraction through its surface (else a cosine about the
    /// inward normal), exponential steps, Henyey-Greenstein turns,
    /// until it crosses the same object's surface. Each step's distance by
    /// one channel, chosen by what the walk still carries of it (its weight
    /// times its albedo, as Cycles), the three weighed together (spectral
    /// MIS). `first`: the way in (2), the channel, the distance and the first
    /// turn (2), from the path's sampler; then `rng`.
    fn walk(&self, h: &Hit, wo: &V3, sss: &Subsurface, first: [f32; 6], rng: &mut Rng, stats: &mut Stats) -> Walk {
        let (sigma_t, alpha) = sss.medium();
        let inward = -h.Ng;
        let cosine = || Frame::from_normal(inward).to_world(&crate::shading::microfacet::cosine_hemisphere(first[0], first[1])).normalize();
        // In through the surface's specular interface (a rough refraction,
        // as Cycles since 4.0), else as a diffuse transmission. The energy
        // going in is already the BSDF's share: only the way in changes
        let mut dir = match sss.entry {
            Some((eta, ggx)) if eta > 1.0 + 1e-4 => {
                let f = Frame::from_normal(h.N);
                let wo_l = f.to_local(wo);
                let refracted = (wo_l.z > 1e-4)
                    .then(|| ggx.sample_vndf(&wo_l, first[0], first[1]))
                    .and_then(|m| crate::shading::microfacet::refract(&wo_l, &m, eta))
                    .map(|t| f.to_world(&t).normalize())
                    .filter(|d| d.dot(&h.Ng) < -1e-4);
                refracted.unwrap_or_else(cosine)
            }
            _ => cosine(),
        };
        // In by a step along the way in, counted as travelled: short beside
        // the shortest scattering distance (the scene-sized `eps` was up to a
        // whole one at small radii, and lost blue most: a warm tilt), but no
        // less than the position's float precision
        let lead = self
            .eps
            .min(1e-3 / sigma_t.max())
            .max(h.P.coords.amax().max(1.0) * 4e-6);
        let mut pos = h.P + dir * lead;
        let mut w = V3::repeat(1.0);
        // Dwivedi guiding (Křivánek & d'Eon 2014; Meng, Hanika & Dachsbacher
        // 2016, as Cycles since 3.0): some steps turned and stretched towards
        // the surface the walk came in by (or, near a far side, towards that
        // one), so a walk finds its way out in fewer steps, its weight kept
        // right by weighing the classic and the guided ways together (MIS).
        // One diffusion length for every channel, the least absorbing one's.
        let out_n = h.Ng;
        let guiding = self.s.subsurface_guiding;
        let v = crate::shading::subsurface::dwivedi_length(alpha.max());
        let phase_log = ((v + 1.0) / (v - 1.0)).ln();
        let guided_fraction = if guiding { 1.0 - 0.5f32.max(sss.g.abs().powf(0.125)) } else { 0.0 };
        // The far side, when the first step's ray found one near: its depth
        // below the way in
        let mut opposite: Option<f32> = None;
        for step in 0..WALK_STEPS {
            let (u_c, u_t) = if step == 0 { (first[2], first[3]) } else { (rng.next(), rng.next()) };
            // The channels' chances: what the walk carries of each
            let carried = w.component_mul(&alpha).map(|x| x.max(0.0));
            let sum = carried.x + carried.y + carried.z;
            let chance = if sum > 1e-12 { carried / sum } else { V3::repeat(1.0 / 3.0) };
            let c = if u_c < chance.x {
                0
            } else if u_c < chance.x + chance.y {
                1
            } else {
                2
            };
            // After the first step: a turn, classic (Henyey-Greenstein) or
            // guided, and how each way would have stretched this step
            let (mut fwd_factor, mut back_factor, mut fwd_stretch, mut back_stretch, mut back_fraction) = (0.0, 0.0, 1.0, 1.0, 0.0);
            let mut stretch = 1.0;
            if step > 0 {
                let (u1, u2) = if step == 1 { (first[4], first[5]) } else { (rng.next(), rng.next()) };
                let guided = guided_fraction > 0.0 && rng.next() < guided_fraction;
                let mut backward = false;
                if let Some(far) = opposite {
                    let x = (pos - h.P).dot(&-out_n).clamp(0.0, far);
                    back_fraction = 1.0 / (1.0 + ((far - 2.0 * x) / v).exp());
                    backward = guided && rng.next() < back_fraction;
                }
                let (new_dir, cos) = if guided {
                    let mut cos = crate::shading::subsurface::sample_dwivedi(v, phase_log, u1);
                    if backward {
                        cos = -cos;
                    }
                    (crate::shading::subsurface::about(&out_n, cos, u2), cos)
                } else {
                    let d = sample_hg(&dir, sss.g, u1, u2);
                    (d, d.dot(&out_n))
                };
                let hg = crate::shading::subsurface::hg_pdf(dir.dot(&new_dir), sss.g);
                dir = new_dir;
                let inv_2pi = 0.5 / PI;
                fwd_factor = inv_2pi * crate::shading::subsurface::dwivedi_pdf(v, phase_log, cos) / hg.max(1e-12);
                back_factor = inv_2pi * crate::shading::subsurface::dwivedi_pdf(v, phase_log, -cos) / hg.max(1e-12);
                fwd_stretch = 1.0 - cos / v;
                back_stretch = 1.0 + cos / v;
                if guided {
                    stretch = if backward { back_stretch } else { fwd_stretch };
                }
            }
            let t = -(1.0 - u_t).max(1e-12).ln() / (sigma_t[c] * stretch);
            let Some((mut hx, d)) = self.boundary(pos, dir, h.instance, stats) else { return Walk::Lost };
            // The first step's distances count from the surface
            let start = if step == 0 { lead } else { 0.0 };
            let d = d + start;
            if step == 0 && guiding {
                // A far side within reach: guiding may head for it
                let reach = t.max(10.0 / sigma_t.min());
                if d <= reach {
                    opposite = Some((hx.P - h.P).dot(&-out_n).max(0.0));
                }
            }
            let hit = d <= t;
            let t = if hit { d } else { t };
            let tr = (-sigma_t * t).map(f32::exp);
            // This step's chance per channel: classic, then with the guided
            // ways weighed in
            let chance_of = |s: f32| -> V3 {
                let tr_s = (-sigma_t * (s * t)).map(f32::exp);
                if hit { tr_s } else { (sigma_t * s).component_mul(&tr_s) }
            };
            let mut pdf = if hit { tr } else { sigma_t.component_mul(&tr) };
            if step > 0 && guided_fraction > 0.0 {
                let mut g_pdf = chance_of(fwd_stretch) * fwd_factor;
                if opposite.is_some() {
                    let back = chance_of(back_stretch) * back_factor;
                    g_pdf = g_pdf * (1.0 - back_fraction) + back * back_fraction;
                }
                pdf = pdf * (1.0 - guided_fraction) + g_pdf * guided_fraction;
            }
            let f = if hit { tr } else { alpha.component_mul(&sigma_t).component_mul(&tr) };
            w = w.component_mul(&f) / chance.dot(&pdf).max(1e-12);
            if hit {
                // Out
                let out = if hx.Ng.dot(&dir) > 0.0 { hx.Ng } else { -hx.Ng };
                hx.N = if hx.N.dot(&out) > 0.0 { hx.N } else { -hx.N };
                hx.Ng = out;
                hx.Ns = hx.N;
                hx.front = true;
                hx.Ps = hx.P;
                hx.smooth = false;
                return Walk::Out(hx, w);
            }
            // Scattered at t
            pos += dir * (t - start).max(0.0);
            if step >= 8 {
                let q = w.max().min(0.99);
                if rng.next() >= q {
                    return Walk::Absorbed;
                }
                w /= q;
            }
            if !w.iter().all(|x| x.is_finite()) {
                return Walk::Absorbed;
            }
        }
        Walk::Absorbed
    }

    /// The nearest surface of `instance` along a ray (others passed
    /// through), and its distance.
    fn boundary(&self, origin: P3, dir: V3, instance: u32, stats: &mut Stats) -> Option<(Hit, f32)> {
        let mut o = origin;
        let mut travelled = 0.0;
        for _ in 0..16 {
            let hx = self.closest_hit(&Ray::new(o, dir), stats)?;
            let d = (hx.P - o).norm();
            travelled += d;
            if hx.instance == instance {
                return Some((hx, travelled));
            }
            o = hx.P + dir * self.eps;
            travelled += self.eps;
        }
        None
    }
}
