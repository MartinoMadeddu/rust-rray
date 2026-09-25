//! Light BVH for many-light sampling (after PBRT-v4's `BVHLightSampler`,
//! itself based on Estevez & Kulla 2018 / Conty & Kulla 2018).
//!
//! Every light gets [`LightBounds`]: bounding box, power, and a cone bounding
//! its emission normals (axis `w`, spread θo) plus an emission falloff θe.
//! Nodes hold the union of their children's bounds. Sampling walks from the root,
//! choosing a child in proportion to its *importance* at the shading point (power
//! over distance², reduced by how far the emission cone and the surface normal
//! are turned away), so nearby, facing, bright lights get the samples.
//! Each light's left/right path is stored so the pmf of any light at any point can
//! be recomputed exactly for MIS.

use std::f32::consts::PI;

use crate::scene::{P3, V3};

#[derive(Clone, Copy, Debug)]
pub struct LightBounds {
    pub min: P3,
    pub max: P3,
    /// Emission normal cone axis
    pub w: V3,
    /// Total emitted power (luminance)
    pub phi: f32,
    /// Cosine of the normal cone spread θo (−1 = all directions)
    pub cos_o: f32,
    /// Cosine of the emission falloff angle θe beyond the normal cone
    pub cos_e: f32,
    pub two_sided: bool,
}

#[inline]
fn cos_sub_clamped(sin_a: f32, cos_a: f32, sin_b: f32, cos_b: f32) -> f32 {
    if cos_a > cos_b {
        1.0
    } else {
        cos_a * cos_b + sin_a * sin_b
    }
}

#[inline]
fn sin_sub_clamped(sin_a: f32, cos_a: f32, sin_b: f32, cos_b: f32) -> f32 {
    if cos_a > cos_b {
        0.0
    } else {
        sin_a * cos_b - cos_a * sin_b
    }
}

#[inline]
fn safe_sqrt(x: f32) -> f32 {
    x.max(0.0).sqrt()
}

fn rotate(v: &V3, axis: &V3, angle: f32) -> V3 {
    // Rodrigues' rotation
    let k = axis.normalize();
    let (s, c) = angle.sin_cos();
    v * c + k.cross(v) * s + k * (k.dot(v) * (1.0 - c))
}

/// Union of two direction cones (PBRT-v4 `Union(DirectionCone, DirectionCone)`).
fn cone_union(wa: V3, cos_a: f32, wb: V3, cos_b: f32) -> (V3, f32) {
    let theta_a = cos_a.clamp(-1.0, 1.0).acos();
    let theta_b = cos_b.clamp(-1.0, 1.0).acos();
    let theta_d = wa.dot(&wb).clamp(-1.0, 1.0).acos();
    if (theta_d + theta_b).min(PI) <= theta_a {
        return (wa, cos_a);
    }
    if (theta_d + theta_a).min(PI) <= theta_b {
        return (wb, cos_b);
    }
    let theta_o = (theta_a + theta_d + theta_b) / 2.0;
    if theta_o >= PI {
        return (wa, -1.0);
    }
    let theta_r = theta_o - theta_a;
    let wr = wa.cross(&wb);
    if wr.norm_squared() < 1e-12 {
        return (wa, -1.0);
    }
    (rotate(&wa, &wr, theta_r).normalize(), theta_o.cos())
}

impl LightBounds {
    fn centroid(&self) -> P3 {
        nalgebra::center(&self.min, &self.max)
    }

    pub fn union(&self, o: &LightBounds) -> LightBounds {
        if self.phi <= 0.0 {
            return *o;
        }
        if o.phi <= 0.0 {
            return *self;
        }
        let (w, cos_o) = cone_union(self.w, self.cos_o, o.w, o.cos_o);
        LightBounds {
            min: self.min.inf(&o.min),
            max: self.max.sup(&o.max),
            w,
            phi: self.phi + o.phi,
            cos_o,
            cos_e: self.cos_e.min(o.cos_e),
            two_sided: self.two_sided || o.two_sided,
        }
    }

    /// Estimated contribution to point `p` with surface normal `n` (PBRT-v4 `LightBounds::Importance`).
    pub fn importance(&self, p: &P3, n: &V3) -> f32 {
        let pc = self.centroid();
        let diag = self.max - self.min;
        let d2 = (p - pc).norm_squared().max(diag.norm() * diag.norm() / 4.0);
        // Angle between the cone axis and the direction to the point
        let wi = (p - pc).normalize();
        let mut cos_w = self.w.dot(&wi);
        if self.two_sided {
            cos_w = cos_w.abs();
        }
        let sin_w = safe_sqrt(1.0 - cos_w * cos_w);
        // Angle subtended by the bounds' bounding sphere
        let radius = diag.norm() / 2.0;
        let dist2 = (p - pc).norm_squared();
        let cos_b = if dist2 < radius * radius { -1.0 } else { safe_sqrt(1.0 - radius * radius / dist2) };
        let sin_b = safe_sqrt(1.0 - cos_b * cos_b);
        // θ' = max(0, θw − θo − θb)
        let sin_o = safe_sqrt(1.0 - self.cos_o * self.cos_o);
        let cos_x = cos_sub_clamped(sin_w, cos_w, sin_o, self.cos_o);
        let sin_x = sin_sub_clamped(sin_w, cos_w, sin_o, self.cos_o);
        let cos_p = cos_sub_clamped(sin_x, cos_x, sin_b, cos_b);
        if cos_p <= self.cos_e {
            return 0.0;
        }
        let mut importance = self.phi * cos_p / d2;
        // Surface normal term
        if n.norm_squared() > 0.0 {
            let cos_i = wi.dot(n).abs();
            let sin_i = safe_sqrt(1.0 - cos_i * cos_i);
            importance *= cos_sub_clamped(sin_i, cos_i, sin_b, cos_b);
        }
        importance.max(0.0)
    }
}

#[derive(Clone, Copy, Debug)]
struct Node {
    bounds: LightBounds,
    /// Interior: right child index (left child is the next node). Leaf: light index.
    index: u32,
    leaf: bool,
}

pub struct LightBvh {
    nodes: Vec<Node>,
    /// Per light: root-to-leaf path, bit i = went right at depth i
    trails: Vec<u64>,
}

/// PBRT-v4 split cost: power × emission solid angle measure × box area (with aspect term).
fn cost(b: &LightBounds, cmin: &P3, cmax: &P3, dim: usize) -> f32 {
    let theta_o = b.cos_o.clamp(-1.0, 1.0).acos();
    let theta_e = b.cos_e.clamp(-1.0, 1.0).acos();
    let theta_w = (theta_o + theta_e).min(PI);
    let sin_o = safe_sqrt(1.0 - b.cos_o * b.cos_o);
    let m_omega = 2.0 * PI * (1.0 - b.cos_o)
        + PI / 2.0 * (2.0 * theta_w * sin_o - (theta_o - 2.0 * theta_w).cos() - 2.0 * theta_o * sin_o + b.cos_o);
    let diag = cmax - cmin;
    let kr = diag.max() / diag[dim].max(1e-12);
    let d = b.max - b.min;
    let area = 2.0 * (d.x * d.y + d.y * d.z + d.z * d.x);
    b.phi * m_omega * kr * area.max(1e-12)
}

impl LightBvh {
    pub fn build(bounds: &[LightBounds]) -> LightBvh {
        let mut bvh = LightBvh { nodes: Vec::with_capacity(2 * bounds.len()), trails: vec![0; bounds.len()] };
        let mut items: Vec<(usize, LightBounds)> =
            bounds.iter().copied().enumerate().filter(|(_, b)| b.phi > 0.0).collect();
        if !items.is_empty() {
            bvh.build_rec(&mut items, 0, 0);
        }
        bvh
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    fn build_rec(&mut self, items: &mut [(usize, LightBounds)], trail: u64, depth: u32) -> (usize, LightBounds) {
        if items.len() == 1 {
            let (li, b) = items[0];
            let idx = self.nodes.len();
            self.nodes.push(Node { bounds: b, index: li as u32, leaf: true });
            self.trails[li] = trail;
            return (idx, b);
        }
        // Bounds of all lights and of their centroids
        let mut cmin = items[0].1.centroid();
        let mut cmax = cmin;
        let mut all = items[0].1;
        for (_, b) in items.iter().skip(1) {
            let c = b.centroid();
            cmin = cmin.inf(&c);
            cmax = cmax.sup(&c);
            all = all.union(b);
        }
        // Bucketed split search on all axes
        const BUCKETS: usize = 12;
        let mut best = (f32::INFINITY, 0usize, 0usize);
        for dim in 0..3 {
            let extent = cmax[dim] - cmin[dim];
            if extent <= 0.0 {
                continue;
            }
            let bucket_of = |b: &LightBounds| (((b.centroid()[dim] - cmin[dim]) / extent * BUCKETS as f32) as usize).min(BUCKETS - 1);
            let mut buckets: [Option<LightBounds>; BUCKETS] = [None; BUCKETS];
            for (_, b) in items.iter() {
                let k = bucket_of(b);
                buckets[k] = Some(buckets[k].map_or(*b, |x| x.union(b)));
            }
            for split in 0..BUCKETS - 1 {
                let merge = |r: std::ops::Range<usize>| r.filter_map(|k| buckets[k]).reduce(|a, b| a.union(&b));
                let (Some(l), Some(r)) = (merge(0..split + 1), merge(split + 1..BUCKETS)) else { continue };
                let c = cost(&l, &cmin, &cmax, dim) + cost(&r, &cmin, &cmax, dim);
                if c < best.0 {
                    best = (c, dim, split);
                }
            }
        }
        let mid = if best.0.is_finite() {
            let (dim, split) = (best.1, best.2);
            let extent = cmax[dim] - cmin[dim];
            let pivot = partition(items, |b| (((b.centroid()[dim] - cmin[dim]) / extent * BUCKETS as f32) as usize).min(BUCKETS - 1) <= split);
            if pivot == 0 || pivot == items.len() { items.len() / 2 } else { pivot }
        } else {
            items.len() / 2 // all centroids coincide
        };
        let idx = self.nodes.len();
        self.nodes.push(Node { bounds: all, index: 0, leaf: false });
        let bit = if depth < 64 { 1u64 << depth } else { 0 };
        let (left, right) = items.split_at_mut(mid);
        let (_, lb) = self.build_rec(left, trail, depth + 1);
        let (ri, rb) = self.build_rec(right, trail | bit, depth + 1);
        let bounds = lb.union(&rb);
        self.nodes[idx] = Node { bounds, index: ri as u32, leaf: false };
        (idx, bounds)
    }

    /// Pick a light for shading point `p` (normal `n`): (light index, pmf).
    pub fn sample(&self, p: &P3, n: &V3, mut u: f32) -> Option<(usize, f32)> {
        let mut i = 0usize;
        let mut pmf = 1.0f32;
        loop {
            let node = self.nodes.get(i)?;
            if node.leaf {
                if i > 0 || node.bounds.importance(p, n) > 0.0 {
                    return Some((node.index as usize, pmf));
                }
                return None;
            }
            let (c0, c1) = (i + 1, node.index as usize);
            let i0 = self.nodes[c0].bounds.importance(p, n);
            let i1 = self.nodes[c1].bounds.importance(p, n);
            if i0 <= 0.0 && i1 <= 0.0 {
                return None;
            }
            let p0 = i0 / (i0 + i1);
            if u < p0 {
                i = c0;
                u = (u / p0).min(1.0 - f32::EPSILON);
                pmf *= p0;
            } else {
                i = c1;
                u = ((u - p0) / (1.0 - p0)).min(1.0 - f32::EPSILON);
                pmf *= 1.0 - p0;
            }
        }
    }

    /// Probability that `sample` picks `light` at `p` (for MIS on light hits).
    pub fn pmf(&self, p: &P3, n: &V3, light: usize) -> f32 {
        let Some(&trail) = self.trails.get(light) else { return 0.0 };
        let mut i = 0usize;
        let mut pmf = 1.0f32;
        let mut depth = 0u32;
        loop {
            let Some(node) = self.nodes.get(i) else { return 0.0 };
            if node.leaf {
                return if node.index as usize == light { pmf } else { 0.0 };
            }
            let (c0, c1) = (i + 1, node.index as usize);
            let i0 = self.nodes[c0].bounds.importance(p, n);
            let i1 = self.nodes[c1].bounds.importance(p, n);
            if i0 <= 0.0 && i1 <= 0.0 {
                return 0.0;
            }
            let right = depth < 64 && (trail >> depth) & 1 == 1;
            pmf *= if right { i1 / (i0 + i1) } else { i0 / (i0 + i1) };
            i = if right { c1 } else { c0 };
            depth += 1;
        }
    }
}

/// In-place partition; returns the number of items satisfying `pred` (moved to the front).
fn partition(items: &mut [(usize, LightBounds)], pred: impl Fn(&LightBounds) -> bool) -> usize {
    let mut j = 0;
    for i in 0..items.len() {
        if pred(&items[i].1) {
            items.swap(i, j);
            j += 1;
        }
    }
    j
}
