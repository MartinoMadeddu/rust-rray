//! Compact BVH: our own parallel binned-SAH builder and allocation-free traversal.

use ::bvh::aabb::Bounded;
use rayon::prelude::*;

use crate::geom::{P3, V3};

/// Maximum primitives per leaf.
const MAX_LEAF: u32 = 4;
/// Traversal stack depth (SAH trees over tens of millions of primitives stay well below this).
const STACK: usize = 64;

/// 32-byte node. Interior: children at `first` and `first + 1`, `count == 0`.
/// Leaf: primitives `first .. first + count` of the (reordered) primitive array.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Node {
    pub min: [f32; 3],
    pub first: u32,
    pub max: [f32; 3],
    pub count: u32,
}

/// Per-thread traversal statistics.
#[derive(Clone, Copy, Debug, Default)]
pub struct Counters {
    pub nodes: u64,
    pub tri_tests: u64,
    pub instance_entries: u64,
}

impl Counters {
    pub fn add(&mut self, o: &Counters) {
        self.nodes += o.nodes;
        self.tri_tests += o.tri_tests;
        self.instance_entries += o.instance_entries;
    }
}

/// A ray prepared for box tests (inverse direction precomputed once).
#[derive(Clone, Copy, Debug)]
pub struct RtRay {
    pub o: P3,
    pub d: V3,
    inv: [f32; 3],
    o3: [f32; 3],
}

impl RtRay {
    /// `d` should be normalized when primitive tests assume it (spheres do).
    pub fn new(o: P3, d: V3) -> Self {
        Self { o, d, inv: [1.0 / d.x, 1.0 / d.y, 1.0 / d.z], o3: [o.x, o.y, o.z] }
    }

    /// Entry distance into a node's box, if it's hit before `t_max`.
    /// `f32::min/max` ignore NaN, which makes axis-parallel rays robust.
    #[inline(always)]
    fn enter(&self, n: &Node, t_max: f32) -> Option<f32> {
        let mut t0 = 0.0f32;
        let mut t1 = t_max;
        for a in 0..3 {
            let ta = (n.min[a] - self.o3[a]) * self.inv[a];
            let tb = (n.max[a] - self.o3[a]) * self.inv[a];
            t0 = t0.max(ta.min(tb));
            t1 = t1.min(ta.max(tb));
        }
        (t0 <= t1).then_some(t0)
    }
}

pub struct FlatBvh {
    pub nodes: Vec<Node>,
}

/// Axis-aligned box used by the builder.
#[derive(Clone, Copy, Debug)]
pub struct Aabb3 {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Aabb3 {
    pub const EMPTY: Aabb3 = Aabb3 { min: [f32::INFINITY; 3], max: [f32::NEG_INFINITY; 3] };

    #[inline]
    pub fn grow(&mut self, b: &Aabb3) {
        for a in 0..3 {
            self.min[a] = self.min[a].min(b.min[a]);
            self.max[a] = self.max[a].max(b.max[a]);
        }
    }

    #[inline]
    fn grow_point(&mut self, p: &[f32; 3]) {
        for a in 0..3 {
            self.min[a] = self.min[a].min(p[a]);
            self.max[a] = self.max[a].max(p[a]);
        }
    }

    #[inline]
    fn area(&self) -> f32 {
        let d = [self.max[0] - self.min[0], self.max[1] - self.min[1], self.max[2] - self.min[2]];
        if d[0] < 0.0 {
            return 0.0;
        }
        2.0 * (d[0] * d[1] + d[1] * d[2] + d[2] * d[0])
    }

    #[inline]
    fn centroid(&self) -> [f32; 3] {
        [0.5 * (self.min[0] + self.max[0]), 0.5 * (self.min[1] + self.max[1]), 0.5 * (self.min[2] + self.max[2])]
    }
}

/// Binned-SAH build tree (transient; flattened into [`Node`]s).
enum BuildNode {
    Leaf { bounds: Aabb3, start: u32, count: u32 },
    Inner { bounds: Aabb3, children: Box<[BuildNode; 2]> },
}

const BINS: usize = 16;
/// Subtrees larger than this build their halves in parallel
const PARALLEL_SPLIT: usize = 4096;
/// Slices larger than this compute bounds / bins in parallel chunks
const PARALLEL_SCAN: usize = 1 << 17;

type Bins = [[(Aabb3, u32); BINS]; 3];

fn empty_bins() -> Bins {
    [[(Aabb3::EMPTY, 0u32); BINS]; 3]
}

/// Bounds of the primitives and of their centroids.
fn slice_bounds(boxes: &[Aabb3], cents: &[[f32; 3]], idx: &[u32]) -> (Aabb3, Aabb3) {
    let fold = |ids: &[u32]| {
        let (mut b, mut c) = (Aabb3::EMPTY, Aabb3::EMPTY);
        for &i in ids {
            b.grow(&boxes[i as usize]);
            c.grow_point(&cents[i as usize]);
        }
        (b, c)
    };
    if idx.len() > PARALLEL_SCAN {
        idx.par_chunks(1 << 15).map(fold).reduce(
            || (Aabb3::EMPTY, Aabb3::EMPTY),
            |(mut b1, mut c1), (b2, c2)| {
                b1.grow(&b2);
                c1.grow(&c2);
                (b1, c1)
            },
        )
    } else {
        fold(idx)
    }
}

#[inline]
fn bin_of(c: f32, lo: f32, scale: f32) -> usize {
    (((c - lo) * scale) as usize).min(BINS - 1)
}

fn fill_bins(boxes: &[Aabb3], cents: &[[f32; 3]], idx: &[u32], cb: &Aabb3) -> Bins {
    let scale: [f32; 3] = std::array::from_fn(|a| {
        let ext = cb.max[a] - cb.min[a];
        if ext > 0.0 { BINS as f32 / ext } else { 0.0 }
    });
    let fold = |ids: &[u32]| {
        let mut bins = empty_bins();
        for &i in ids {
            let c = &cents[i as usize];
            for a in 0..3 {
                let k = bin_of(c[a], cb.min[a], scale[a]);
                bins[a][k].0.grow(&boxes[i as usize]);
                bins[a][k].1 += 1;
            }
        }
        bins
    };
    if idx.len() > PARALLEL_SCAN {
        idx.par_chunks(1 << 15).map(fold).reduce(empty_bins, |mut x, y| {
            for a in 0..3 {
                for k in 0..BINS {
                    x[a][k].0.grow(&y[a][k].0);
                    x[a][k].1 += y[a][k].1;
                }
            }
            x
        })
    } else {
        fold(idx)
    }
}

fn build_rec(boxes: &[Aabb3], cents: &[[f32; 3]], idx: &mut [u32], start: u32) -> BuildNode {
    let n = idx.len();
    let (bounds, cb) = slice_bounds(boxes, cents, idx);
    if n <= MAX_LEAF as usize {
        return BuildNode::Leaf { bounds, start, count: n as u32 };
    }
    // Binned SAH over all three axes
    let bins = fill_bins(boxes, cents, idx, &cb);
    let mut best = (f32::INFINITY, usize::MAX, 0usize);
    for a in 0..3 {
        if cb.max[a] - cb.min[a] <= 0.0 {
            continue;
        }
        let mut right_area = [0.0f32; BINS];
        let mut right_count = [0u32; BINS];
        let (mut acc, mut cnt) = (Aabb3::EMPTY, 0u32);
        for k in (1..BINS).rev() {
            acc.grow(&bins[a][k].0);
            cnt += bins[a][k].1;
            right_area[k] = acc.area();
            right_count[k] = cnt;
        }
        let (mut acc, mut cnt) = (Aabb3::EMPTY, 0u32);
        for k in 0..BINS - 1 {
            acc.grow(&bins[a][k].0);
            cnt += bins[a][k].1;
            if cnt == 0 || right_count[k + 1] == 0 {
                continue;
            }
            let cost = acc.area() * cnt as f32 + right_area[k + 1] * right_count[k + 1] as f32;
            if cost < best.0 {
                best = (cost, a, k);
            }
        }
    }
    // Small nodes that don't benefit from splitting become leaves
    let leaf_cost = bounds.area() * n as f32;
    if n <= 2 * MAX_LEAF as usize && best.0 >= leaf_cost {
        return BuildNode::Leaf { bounds, start, count: n as u32 };
    }
    let mid = if best.1 != usize::MAX {
        let (a, k) = (best.1, best.2);
        let scale = BINS as f32 / (cb.max[a] - cb.min[a]);
        let mut j = 0;
        for i in 0..n {
            if bin_of(cents[idx[i] as usize][a], cb.min[a], scale) <= k {
                idx.swap(i, j);
                j += 1;
            }
        }
        if j == 0 || j == n { n / 2 } else { j }
    } else {
        n / 2 // all centroids coincide
    };
    let (l, r) = idx.split_at_mut(mid);
    let (left, right) = if n > PARALLEL_SPLIT {
        rayon::join(|| build_rec(boxes, cents, l, start), || build_rec(boxes, cents, r, start + mid as u32))
    } else {
        (build_rec(boxes, cents, l, start), build_rec(boxes, cents, r, start + mid as u32))
    };
    BuildNode::Inner { bounds, children: Box::new([left, right]) }
}

impl FlatBvh {
    /// Build over `prims` and reorder them into leaf order.
    pub fn build<S: Bounded<f32, 3> + Send>(prims: &mut Vec<S>) -> Option<FlatBvh> {
        if prims.is_empty() {
            return None;
        }
        let boxes: Vec<Aabb3> = prims
            .iter()
            .map(|p| {
                let b = p.aabb();
                Aabb3 { min: [b.min[0], b.min[1], b.min[2]], max: [b.max[0], b.max[1], b.max[2]] }
            })
            .collect();
        let (bvh, order) = FlatBvh::build_boxes(&boxes);
        drop(boxes);
        permute(prims, &order);
        Some(bvh)
    }

    /// Parallel binned-SAH build over plain boxes. Returns the BVH and the
    /// primitive order it expects (leaf `first..first+count` index this order).
    pub fn build_boxes(boxes: &[Aabb3]) -> (FlatBvh, Vec<u32>) {
        let cents: Vec<[f32; 3]> = boxes.par_iter().map(Aabb3::centroid).collect();
        let mut idx: Vec<u32> = (0..boxes.len() as u32).collect();
        let tree = build_rec(boxes, &cents, &mut idx, 0);
        drop(cents);
        // Flatten: children always adjacent, iterative to avoid deep recursion
        let mut nodes: Vec<Node> = Vec::with_capacity(boxes.len() / 2 + 2);
        nodes.push(Node { min: [0.0; 3], first: 0, max: [0.0; 3], count: 0 });
        let mut stack: Vec<(&BuildNode, usize)> = vec![(&tree, 0)];
        while let Some((bn, at)) = stack.pop() {
            match bn {
                BuildNode::Leaf { bounds, start, count } => {
                    nodes[at] = Node { min: bounds.min, first: *start, max: bounds.max, count: *count };
                }
                BuildNode::Inner { bounds, children } => {
                    let li = nodes.len();
                    nodes.push(Node { min: [0.0; 3], first: 0, max: [0.0; 3], count: 0 });
                    nodes.push(Node { min: [0.0; 3], first: 0, max: [0.0; 3], count: 0 });
                    nodes[at] = Node { min: bounds.min, first: li as u32, max: bounds.max, count: 0 };
                    stack.push((&children[1], li + 1));
                    stack.push((&children[0], li));
                }
            }
        }
        drop(stack);
        drop(tree);
        nodes.shrink_to_fit();
        (FlatBvh { nodes }, idx)
    }

    pub fn memory(&self) -> usize {
        self.nodes.capacity() * std::mem::size_of::<Node>()
    }

    /// Closest-hit traversal: front to back, culling any node that starts beyond
    /// the current closest hit. `leaf(first, count, t_max, counters)` tests the
    /// leaf's primitives and lowers `t_max` when it finds a closer hit.
    #[inline]
    pub fn closest(
        &self,
        ray: &RtRay,
        t_max: &mut f32,
        c: &mut Counters,
        mut leaf: impl FnMut(u32, u32, &mut f32, &mut Counters),
    ) {
        let Some(root) = self.nodes.first() else { return };
        if ray.enter(root, *t_max).is_none() {
            return;
        }
        let mut stack = [(0u32, 0.0f32); STACK];
        let mut sp = 0usize;
        let mut idx = 0u32;
        loop {
            let n = &self.nodes[idx as usize];
            c.nodes += 1;
            if n.count > 0 {
                leaf(n.first, n.count, t_max, c);
            } else {
                let (l, r) = (n.first, n.first + 1);
                let dl = ray.enter(&self.nodes[l as usize], *t_max);
                let dr = ray.enter(&self.nodes[r as usize], *t_max);
                match (dl, dr) {
                    (Some(a), Some(b)) => {
                        let (near, far, dfar) = if a <= b { (l, r, b) } else { (r, l, a) };
                        if sp < STACK {
                            stack[sp] = (far, dfar);
                            sp += 1;
                        }
                        idx = near;
                        continue;
                    }
                    (Some(_), None) => {
                        idx = l;
                        continue;
                    }
                    (None, Some(_)) => {
                        idx = r;
                        continue;
                    }
                    (None, None) => {}
                }
            }
            // Pop the next node that still starts before the closest hit
            loop {
                if sp == 0 {
                    return;
                }
                sp -= 1;
                let (i, d) = stack[sp];
                if d <= *t_max {
                    idx = i;
                    break;
                }
            }
        }
    }

    /// Any-hit traversal for shadow rays: returns as soon as `leaf` reports a hit.
    #[inline]
    pub fn any(&self, ray: &RtRay, t_max: f32, c: &mut Counters, mut leaf: impl FnMut(u32, u32, &mut Counters) -> bool) -> bool {
        let Some(root) = self.nodes.first() else { return false };
        if ray.enter(root, t_max).is_none() {
            return false;
        }
        let mut stack = [0u32; STACK];
        let mut sp = 0usize;
        let mut idx = 0u32;
        loop {
            let n = &self.nodes[idx as usize];
            c.nodes += 1;
            if n.count > 0 {
                if leaf(n.first, n.count, c) {
                    return true;
                }
            } else {
                let (l, r) = (n.first, n.first + 1);
                let hl = ray.enter(&self.nodes[l as usize], t_max).is_some();
                let hr = ray.enter(&self.nodes[r as usize], t_max).is_some();
                match (hl, hr) {
                    (true, true) => {
                        if sp < STACK {
                            stack[sp] = r;
                            sp += 1;
                        }
                        idx = l;
                        continue;
                    }
                    (true, false) => {
                        idx = l;
                        continue;
                    }
                    (false, true) => {
                        idx = r;
                        continue;
                    }
                    (false, false) => {}
                }
            }
            if sp == 0 {
                return false;
            }
            sp -= 1;
            idx = stack[sp];
        }
    }
}

/// Reorder in place so that `v_new[i] = v_old[order[i]]` (`order` is a permutation).
fn permute<T>(v: &mut [T], order: &[u32]) {
    let mut done = vec![false; v.len()];
    for start in 0..v.len() {
        if done[start] {
            continue;
        }
        let mut cur = start;
        loop {
            done[cur] = true;
            let src = order[cur] as usize;
            if src == start {
                break;
            }
            v.swap(cur, src);
            cur = src;
        }
    }
}
