//! Lights (MoonRay keeps these under `pbr/light`).
//!
//! * [`LightDesc`]: renderer-side description built from UsdLux (plain data)
//! * [`LightSet`]: what the integrator uses:
//!   - local lights (rect, disk, sphere, cylinder, point) picked through a
//!     [`bvh::LightBvh`] by importance at the shading point, sampled per shape by
//!     solid angle where practical ([`shapes`]), and intersectable so BSDF rays
//!     that hit them can be MIS-weighted
//!   - distant lights, sampled directly at every hit (they're few and at infinity)
//!
//! UsdLux semantics: radiance = intensity · 2^exposure · color (· blackbody color
//! temperature relative to D65); `normalize` divides by the light's area;
//! ShapingAPI cone angle / softness / focus shape the emission.

pub mod bvh;
pub mod environment;
pub mod shapes;

use std::sync::Arc;

use bvh::{LightBounds, LightBvh};
pub use shapes::Shape;

use crate::accel::{Counters, FlatBvh, RtRay};
use crate::geom::{P3, V3};

/// ShapingAPI: emission shaped around the light's −Z axis.
#[derive(Clone, Copy, Debug)]
pub struct Shaping {
    /// cos of the cone half-angle (outer edge)
    pub cos_outer: f32,
    /// cos where the softness ramp reaches full intensity
    pub cos_inner: f32,
    /// Focus exponent on cos θ (0 = none)
    pub focus: f32,
}

impl Shaping {
    #[inline]
    fn factor(&self, cos_t: f32) -> f32 {
        if cos_t <= self.cos_outer {
            return 0.0;
        }
        let cone = if self.cos_inner > self.cos_outer {
            let t = ((cos_t - self.cos_outer) / (self.cos_inner - self.cos_outer)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        } else {
            1.0
        };
        let focus = if self.focus > 0.0 { cos_t.max(0.0).powf(self.focus) } else { 1.0 };
        cone * focus
    }
}

#[derive(Clone, Debug)]
pub enum LightKind {
    /// Local light with a shape; `radiance` is surface radiance (points: radiant intensity)
    Local(Shape),
    /// Direction toward the light and full cone angle (radians); `radiance` is irradiance
    Distant { dir: V3, angle: f32 },
}

/// A light as imported (world space, UsdLux units already resolved).
#[derive(Clone, Debug)]
pub struct LightDesc {
    pub name: String,
    pub kind: LightKind,
    pub radiance: V3,
    /// Light's −Z axis in world space (emission / shaping axis)
    pub axis: V3,
    pub shaping: Option<Shaping>,
    /// Visible to camera rays (always visible in reflections)
    pub camera_visible: bool,
    /// Light linking: this light's bit among the scene's light links (0 = it
    /// lights everything), and among its shadow links (0 = everything
    /// shadows it). See [`LinkMask`].
    pub light_link: u64,
    pub shadow_link: u64,
    /// Its light group, for light path expressions (`<L.'group'>`) and
    /// `light_groups`; empty: `default`
    pub group: String,
}

/// What a surface is left out of: the light links it is not lit by and the
/// shadow links it casts no shadow for, as bits (a light's `light_link` /
/// `shadow_link`). Kept per link group (`Scene::link_groups`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LinkMask {
    pub unlit: u64,
    pub unshadowed: u64,
}

struct LocalLight {
    shape: Shape,
    radiance: V3,
    axis: V3,
    shaping: Option<Shaping>,
    camera_visible: bool,
    /// One-sided emitters (rect, disk) emit along `axis` only
    one_sided: bool,
    light_link: u64,
    shadow_link: u64,
    group: u16,
}

pub struct DistantLight {
    pub dir: V3,
    pub angle: f32,
    pub irradiance: V3,
    pub light_link: u64,
    pub shadow_link: u64,
    /// Its light group (in `LightSet::groups`)
    pub group: u16,
}

/// A sampled light point / direction for next-event estimation.
pub struct LightSample {
    pub wi: V3,
    pub dist: f32,
    /// Emitted radiance toward the shading point (points: intensity / dist²)
    pub radiance: V3,
    /// Solid-angle pdf including light selection
    pub pdf: f32,
    pub delta: bool,
    /// The light's link bits (see [`LightDesc`])
    pub light_link: u64,
    pub shadow_link: u64,
    /// Its light group (in `LightSet::groups`)
    pub group: u16,
}

/// A BSDF / camera ray hitting a light.
pub struct LightHit {
    pub light: usize,
    pub t: f32,
    pub p: P3,
    pub n: V3,
    pub camera_visible: bool,
    pub light_link: u64,
    /// Its light group (in `LightSet::groups`)
    pub group: u16,
}

/// Build record for the light intersection BVH.
struct LightRef {
    light: u32,
    aabb: ::bvh::aabb::Aabb<f32, 3>,
    node_index: usize,
}

impl ::bvh::aabb::Bounded<f32, 3> for LightRef {
    fn aabb(&self) -> ::bvh::aabb::Aabb<f32, 3> {
        self.aabb
    }
}

impl ::bvh::bounding_hierarchy::BHShape<f32, 3> for LightRef {
    fn set_bh_node_index(&mut self, i: usize) {
        self.node_index = i;
    }
    fn bh_node_index(&self) -> usize {
        self.node_index
    }
}

#[derive(Default)]
pub struct LightSet {
    local: Vec<LocalLight>,
    sampler: Option<LightBvh>,
    /// Intersection BVH over area lights, and light index per leaf primitive
    isect: Option<FlatBvh>,
    isect_order: Vec<u32>,
    pub distant: Vec<DistantLight>,
    /// The DomeLight's link bits (the environment), as a light's
    pub env_light_link: u64,
    pub env_shadow_link: u64,
    /// The lights' groups, for light path expressions: `default` first
    pub groups: Vec<String>,
    /// The environment's group (in `groups`)
    pub env_group: u16,
}

fn luminance(c: &V3) -> f32 {
    0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z
}

impl LightSet {
    pub fn new(descs: &[LightDesc]) -> Arc<LightSet> {
        let mut set = LightSet { groups: vec!["default".into()], ..LightSet::default() };
        for d in descs {
            let group = set.group(&d.group);
            match &d.kind {
                LightKind::Distant { dir, angle } => {
                    set.distant.push(DistantLight {
                        dir: dir.normalize(),
                        angle: *angle,
                        irradiance: d.radiance,
                        light_link: d.light_link,
                        shadow_link: d.shadow_link,
                        group,
                    })
                }
                LightKind::Local(shape) => set.local.push(LocalLight {
                    shape: shape.clone(),
                    radiance: d.radiance,
                    axis: d.axis,
                    shaping: d.shaping,
                    camera_visible: d.camera_visible,
                    one_sided: matches!(shape, Shape::Rect { .. } | Shape::Disk { .. }),
                    light_link: d.light_link,
                    shadow_link: d.shadow_link,
                    group,
                }),
            }
        }
        // Light BVH over local lights (importance-based selection)
        let bounds: Vec<LightBounds> = set.local.iter().map(light_bounds).collect();
        set.sampler = (!bounds.is_empty()).then(|| LightBvh::build(&bounds)).filter(|b| !b.is_empty());
        // Intersection BVH over area lights (points aren't hittable)
        let mut refs: Vec<LightRef> = set
            .local
            .iter()
            .enumerate()
            .filter(|(_, l)| !l.shape.is_delta())
            .map(|(i, l)| {
                let (mn, mx) = l.shape.bounds();
                let pad = V3::repeat((mx - mn).max() * 1e-4 + 1e-6);
                LightRef { light: i as u32, aabb: ::bvh::aabb::Aabb::with_bounds(mn - pad, mx + pad), node_index: 0 }
            })
            .collect();
        set.isect = FlatBvh::build(&mut refs);
        set.isect_order = refs.iter().map(|r| r.light).collect();
        Arc::new(set)
    }

    /// Group `name`'s place in `groups`, added when new (empty: `default`).
    pub fn group(&mut self, name: &str) -> u16 {
        let name = if name.is_empty() { "default" } else { name };
        if self.groups.is_empty() {
            self.groups.push("default".into());
        }
        match self.groups.iter().position(|g| g == name) {
            Some(i) => i as u16,
            None => {
                self.groups.push(name.to_string());
                (self.groups.len() - 1) as u16
            }
        }
    }

    /// The groups its lights are in (not the environment's), in order.
    pub fn used_groups(&self) -> Vec<u16> {
        let mut g: Vec<u16> = self.local.iter().map(|l| l.group).chain(self.distant.iter().map(|d| d.group)).collect();
        g.sort_unstable();
        g.dedup();
        g
    }

    pub fn local_count(&self) -> usize {
        self.local.len()
    }

    pub fn is_empty(&self) -> bool {
        self.local.is_empty() && self.distant.is_empty()
    }

    pub fn has_area_lights(&self) -> bool {
        self.isect.is_some()
    }

    /// Radiance emitted by local light `i` from point `q` toward direction `wo` (away from the light).
    #[inline]
    fn emitted(&self, i: usize, wo: &V3) -> V3 {
        let l = &self.local[i];
        let cos_axis = l.axis.dot(wo);
        if l.one_sided && cos_axis <= 0.0 {
            return V3::zeros();
        }
        match &l.shaping {
            Some(s) => l.radiance * s.factor(cos_axis),
            None => l.radiance,
        }
    }

    /// Pick and sample one local light for shading point `p` with normal `n`.
    pub fn sample_local(&self, p: &P3, n: &V3, u_select: f32, u: [f32; 2]) -> Option<LightSample> {
        let (i, pmf) = self.sampler.as_ref()?.sample(p, n, u_select)?;
        let l = &self.local[i];
        let ss = l.shape.sample(p, u)?;
        let d = ss.p - p;
        let dist = d.norm();
        if dist <= 1e-7 {
            return None;
        }
        let wi = d / dist;
        if l.shape.is_delta() {
            // Point light: radiant intensity / distance²
            let e = self.emitted(i, &-wi) / (dist * dist);
            return (e.max() > 0.0).then_some(LightSample {
                wi,
                dist,
                radiance: e,
                pdf: pmf,
                delta: true,
                light_link: l.light_link,
                shadow_link: l.shadow_link,
                group: l.group,
            });
        }
        // Surfaces emit from the side facing the shading point
        if ss.n.dot(&-wi) <= 0.0 && !matches!(l.shape, Shape::Sphere { .. }) {
            return None;
        }
        let radiance = self.emitted(i, &-wi);
        let pdf = ss.pdf * pmf;
        (radiance.max() > 0.0 && pdf > 0.0 && pdf.is_finite()).then_some(LightSample {
            wi,
            dist,
            radiance,
            pdf,
            delta: false,
            light_link: l.light_link,
            shadow_link: l.shadow_link,
            group: l.group,
        })
    }

    /// Solid-angle pdf (with selection) of `sample_local` producing the hit `h` from `p` / `n`.
    pub fn pdf_hit(&self, p: &P3, n: &V3, h: &LightHit) -> f32 {
        let Some(sampler) = &self.sampler else { return 0.0 };
        let pmf = sampler.pmf(p, n, h.light);
        if pmf <= 0.0 {
            return 0.0;
        }
        pmf * self.local[h.light].shape.pdf(p, &h.p, &h.n)
    }

    /// Radiance a ray travelling along `d` receives from a light hit.
    pub fn hit_radiance(&self, h: &LightHit, d: &V3) -> V3 {
        let wo = -d;
        let l = &self.local[h.light];
        if l.one_sided && h.n.dot(&wo) <= 0.0 {
            return V3::zeros();
        }
        self.emitted(h.light, &wo)
    }

    /// Closest area-light hit along a ray before `t_max`.
    pub fn intersect(&self, o: &P3, d: &V3, t_max: f32) -> Option<LightHit> {
        let bvh = self.isect.as_ref()?;
        let ray = RtRay::new(*o, *d);
        let mut t = t_max;
        let mut best: Option<(usize, P3, V3)> = None;
        let mut counters = Counters::default();
        bvh.closest(&ray, &mut t, &mut counters, |first, count, tm, _| {
            for k in first..first + count {
                let li = self.isect_order[k as usize] as usize;
                if let Some((tt, q, n)) = self.local[li].shape.intersect(o, d, *tm) {
                    *tm = tt;
                    best = Some((li, q, n));
                }
            }
        });
        best.map(|(light, p, n)| LightHit {
            light,
            t,
            p,
            n,
            camera_visible: self.local[light].camera_visible,
            light_link: self.local[light].light_link,
            group: self.local[light].group,
        })
    }

    /// Fast viewport approximation: each light as a point at its centre.
    /// Returns (direction, distance, irradiance at normal incidence) per light.
    pub fn viewport_iter<'a>(&'a self, p: &'a P3) -> impl Iterator<Item = (V3, f32, V3)> + 'a {
        self.local.iter().enumerate().take(256).filter_map(move |(i, l)| {
            let (mn, mx) = l.shape.bounds();
            let c = nalgebra::center(&mn, &mx);
            let d = c - p;
            let dist2 = d.norm_squared().max(1e-8);
            let dist = dist2.sqrt();
            let wi = d / dist;
            let (power_area, cos_l) = match &l.shape {
                Shape::Point { .. } => (1.0, 1.0),
                Shape::Sphere { radius, .. } => (std::f32::consts::PI * radius * radius, 1.0),
                Shape::Cylinder { area, .. } => (area / std::f32::consts::PI, 1.0),
                Shape::Rect { area, n, .. } | Shape::Disk { area, n, .. } => (*area, n.dot(&-wi).max(0.0)),
            };
            let e = self.emitted(i, &-wi) * (power_area * cos_l / dist2);
            (e.max() > 0.0).then_some((wi, dist, e))
        })
    }
}

/// Bounds for the light BVH (PBRT-v4 conventions).
fn light_bounds(l: &LocalLight) -> LightBounds {
    use std::f32::consts::PI;
    let (min, max) = l.shape.bounds();
    let lum = luminance(&l.radiance).max(0.0);
    let (w, cos_o, phi) = match &l.shape {
        Shape::Point { .. } => (V3::z(), -1.0, 4.0 * PI * lum),
        Shape::Rect { n, area, .. } | Shape::Disk { n, area, .. } => (*n, 1.0, PI * lum * area),
        Shape::Sphere { .. } | Shape::Cylinder { .. } => (V3::z(), -1.0, PI * lum * l.shape.area()),
    };
    // Emission falloff beyond the normal cone: a hemisphere, narrowed by a shaping cone
    let cos_e = match &l.shaping {
        Some(s) if s.cos_outer > 0.0 && cos_o > 0.0 => s.cos_outer,
        _ => 0.0, // cos 90°: a full hemisphere around each normal
    };
    LightBounds { min, max, w, phi: phi.max(1e-12), cos_o, cos_e, two_sided: false }
}

/// Blackbody color temperature (Kelvin) → linear Rec.709, relative to D65 white
/// (so 6500 K ≈ white), with unit luminance. Planckian locus fit by Kim et al. 2002.
pub fn color_temperature(kelvin: f32) -> V3 {
    fn raw(t: f32) -> V3 {
        let t = t.clamp(1667.0, 25000.0) as f64;
        let x = if t <= 4000.0 {
            -0.266_123_9e9 / (t * t * t) - 0.234_358_9e6 / (t * t) + 0.877_695_6e3 / t + 0.179_910
        } else {
            -3.025_846_9e9 / (t * t * t) + 2.107_037_9e6 / (t * t) + 0.222_634_7e3 / t + 0.240_390
        };
        let y = if t <= 2222.0 {
            -1.106_381_4 * x * x * x - 1.348_110_20 * x * x + 2.185_558_32 * x - 0.202_196_83
        } else if t <= 4000.0 {
            -0.954_947_6 * x * x * x - 1.374_185_93 * x * x + 2.091_370_15 * x - 0.167_488_67
        } else {
            3.081_758_0 * x * x * x - 5.873_386_70 * x * x + 3.751_129_97 * x - 0.370_014_83
        };
        let (cx, cy, cz) = (x / y, 1.0, (1.0 - x - y) / y);
        V3::new(
            (3.240_454_2 * cx - 1.537_138_5 * cy - 0.498_531_4 * cz) as f32,
            (-0.969_266_0 * cx + 1.876_010_8 * cy + 0.041_556_0 * cz) as f32,
            (0.055_643_4 * cx - 0.204_025_9 * cy + 1.057_225_2 * cz) as f32,
        )
    }
    let white = raw(6500.0);
    let c = raw(kelvin).component_div(&white).map(|v| v.max(0.0));
    let lum = luminance(&c);
    if lum > 0.0 {
        c / lum
    } else {
        V3::repeat(1.0)
    }
}
