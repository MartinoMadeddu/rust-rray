//! Fast viewport shading: direct light from light centres, environment lookups,
//! no secondary bounces or MIS.

use super::*;

impl<'a> Tracer<'a> {
    /// Fast viewport shading: no secondary bounces, no MIS, no area/env light
    /// sampling. Direct light from each light's centre (optional shadow ray),
    /// environment from the prefiltered irradiance map plus one mirror lookup,
    /// and glass simply lets the scene behind show through (unrefracted).
    pub(super) fn shade_viewport(&self, primary: &Ray<f32, 3>, stats: &mut Stats) -> (V3, f32) {
        let shadows = self.s.shadows && self.s.viewport_shadows;
        let mut ray = Ray::new(primary.origin, primary.direction);
        let mut throughput = V3::repeat(1.0);
        let mut color = V3::zeros();
        let mut travelled = 0.0f32;
        let mut covered = false;
        for pass in 0..6 {
            let Some(mut h) = self.closest_hit(&ray, stats) else {
                let bg = if pass == 0 { self.camera_background(&ray.direction) } else { self.env_light(&ray.direction) };
                return (color + throughput.component_mul(&bg), if covered { 1.0 } else { 0.0 });
            };
            travelled += h.t;
            let (mat, closure) = self.shade(&mut h, travelled * self.pixel_spread, &ray.direction);
            if mat.geometry_opacity < 0.5 {
                ray = Ray::new(self.offset(&h, &ray.direction), ray.direction);
                continue;
            }
            covered = true;
            let state = State::new(h.p, h.n, -ray.direction, h.front);
            let bsdf = match closure.as_ref().and_then(|(net, outs)| net.surface().map(|s| (s, outs))) {
                Some((surface, outs)) => OpenPbrBsdf::prepare_layered(surface, outs, &state, false),
                None => OpenPbrBsdf::prepare(&mat, &state, None, 0.5),
            };
            let mut c = bsdf.emission;

            if self.s.sun_enabled {
                let l = self.light_dir;
                let f = bsdf.eval(&l);
                if f.max() > 0.0 && !(shadows && self.occluded(self.offset(&h, &l), l, stats)) {
                    c += f * self.s.sun_intensity;
                }
            }
            for dl in &self.lights.distant {
                let f = bsdf.eval(&dl.dir);
                if f.max() > 0.0 && !(shadows && self.occluded(self.offset(&h, &dl.dir), dl.dir, stats)) {
                    c += f.component_mul(&dl.irradiance) * self.s.usd_light_scale;
                }
            }
            // Local lights approximated as points at their centres (first 256)
            for (l, dist, e) in self.lights.viewport_iter(&h.p) {
                let f = bsdf.eval(&l);
                if f.max() > 0.0 && !(shadows && self.occluded_dist(self.offset(&h, &l), l, dist * 0.999, stats)) {
                    c += f.component_mul(&e) * self.s.usd_light_scale;
                }
            }

            // Environment without shadow rays: irradiance map + blurred mirror lookup
            let p = bsdf.preview;
            let irradiance = |d: &V3| self.env.irradiance(&self.to_env(d)) * self.env_scale;
            c += p.diffuse.component_mul(&irradiance(&h.n));
            let r = bsdf.reflect_dir();
            let spec_env = self.env_light(&r) * (1.0 - p.roughness) + irradiance(&r) * p.roughness;
            c += p.specular.component_mul(&spec_env);

            color += throughput.component_mul(&c);
            // Let transmissive surfaces show what's behind them, straight through
            if p.transmission.max() < 0.01 {
                return (color, 1.0);
            }
            throughput = throughput.component_mul(&p.transmission);
            ray = Ray::new(self.offset(&h, &ray.direction), ray.direction);
        }
        (color, if covered { 1.0 } else { 0.0 })
    }
}
