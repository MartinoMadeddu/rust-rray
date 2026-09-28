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

/// One primitive during the build: its box and original index, 32 bytes. Records
/// are *moved* as nodes are partitioned, so every level of the build reads memory
/// sequentially (indexing into the original arrays would miss the cache on nearly
/// every access once the order is shuffled).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct BuildPrim {
    min: [f32; 3],
    idx: u32,
    max: [f32; 3],
    _pad: u32,
}

impl BuildPrim {
    #[inline]
    fn centroid(&self, a: usize) -> f32 {
        0.5 * (self.min[a] + self.max[a])
    }

    #[inline]
    fn aabb(&self) -> Aabb3 {
        Aabb3 { min: self.min, max: self.max }
    }
}

/// Build tree above the small-subtree cutoff (transient; flattened into [`Node`]s).
enum BuildNode {
    /// A subtree built sequentially, already in flat layout: root at 0, child
    /// indices relative to this vector, leaf `first` absolute
    Flat { nodes: Vec<Node> },
    Inner { bounds: Aabb3, children: Box<[BuildNode; 2]> },
}

const BINS: usize = 16;
/// Subtrees up to this size are built sequentially straight into flat nodes
const SMALL: usize = 4096;
/// Slices larger than this compute bounds / bins in parallel chunks
const PARALLEL_SCAN: usize = 1 << 17;
const CHUNK: usize = 1 << 15;

type Bins = [[(Aabb3, u32); BINS]; 3];

fn empty_bins() -> Bins {
    [[(Aabb3::EMPTY, 0u32); BINS]; 3]
}

/// Bounds of the records and of their centroids.
fn slice_bounds(recs: &[BuildPrim]) -> (Aabb3, Aabb3) {
    let fold = |rs: &[BuildPrim]| {
        let (mut b, mut c) = (Aabb3::EMPTY, Aabb3::EMPTY);
        for r in rs {
            b.grow(&r.aabb());
            c.grow_point(&[r.centroid(0), r.centroid(1), r.centroid(2)]);
        }
        (b, c)
    };
    if recs.len() > PARALLEL_SCAN {
        recs.par_chunks(CHUNK).map(fold).reduce(
            || (Aabb3::EMPTY, Aabb3::EMPTY),
            |(mut b1, mut c1), (b2, c2)| {
                b1.grow(&b2);
                c1.grow(&c2);
                (b1, c1)
            },
        )
    } else {
        fold(recs)
    }
}

#[inline]
fn bin_of(c: f32, lo: f32, scale: f32) -> usize {
    (((c - lo) * scale) as usize).min(BINS - 1)
}

#[inline]
fn bin_scales(cb: &Aabb3) -> [f32; 3] {
    std::array::from_fn(|a| {
        let ext = cb.max[a] - cb.min[a];
        if ext > 0.0 { BINS as f32 / ext } else { 0.0 }
    })
}

fn fill_bins(recs: &[BuildPrim], cb: &Aabb3) -> Bins {
    let scale = bin_scales(cb);
    let fold = |rs: &[BuildPrim]| {
        let mut bins = empty_bins();
        for r in rs {
            let b = r.aabb();
            for a in 0..3 {
                let k = bin_of(r.centroid(a), cb.min[a], scale[a]);
                bins[a][k].0.grow(&b);
                bins[a][k].1 += 1;
            }
        }
        bins
    };
    if recs.len() > PARALLEL_SCAN {
        recs.par_chunks(CHUNK).map(fold).reduce(empty_bins, |mut x, y| {
            for a in 0..3 {
                for k in 0..BINS {
                    x[a][k].0.grow(&y[a][k].0);
                    x[a][k].1 += y[a][k].1;
                }
            }
            x
        })
    } else {
        fold(recs)
    }
}

/// Decide a node: `None` = make a leaf, else partition the records and return the
/// split point.
fn split(recs: &mut [BuildPrim], bounds: &Aabb3, cb: &Aabb3) -> Option<usize> {
    let n = recs.len();
    if n <= MAX_LEAF as usize {
        return None;
    }
    // Binned SAH over all three axes
    let bins = fill_bins(recs, cb);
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
    if n <= 2 * MAX_LEAF as usize && best.0 >= bounds.area() * n as f32 {
        return None;
    }
    if best.1 == usize::MAX {
        return Some(n / 2); // all centroids coincide
    }
    let (a, k) = (best.1, best.2);
    let (lo, scale) = (cb.min[a], BINS as f32 / (cb.max[a] - cb.min[a]));
    let left = |r: &BuildPrim| bin_of(r.centroid(a), lo, scale) <= k;
    // Two-pointer (Hoare) partition: each misplaced pair is swapped once
    let (mut i, mut j) = (0usize, n);
    loop {
        while i < j && left(&recs[i]) {
            i += 1;
        }
        while i < j && !left(&recs[j - 1]) {
            j -= 1;
        }
        if i >= j {
            break;
        }
        recs.swap(i, j - 1);
        i += 1;
        j -= 1;
    }
    Some(if i == 0 || i == n { n / 2 } else { i })
}

/// Build a small subtree sequentially into `nodes` (node `at` already reserved).
fn build_small(recs: &mut [BuildPrim], start: u32, nodes: &mut Vec<Node>, at: usize) {
    let (bounds, cb) = slice_bounds(recs);
    match split(recs, &bounds, &cb) {
        None => nodes[at] = Node { min: bounds.min, first: start, max: bounds.max, count: recs.len() as u32 },
        Some(mid) => {
            let li = nodes.len();
            nodes.push(Node::EMPTY);
            nodes.push(Node::EMPTY);
            nodes[at] = Node { min: bounds.min, first: li as u32, max: bounds.max, count: 0 };
            let (l, r) = recs.split_at_mut(mid);
            build_small(l, start, nodes, li);
            build_small(r, start + mid as u32, nodes, li + 1);
        }
    }
}

fn build_rec(recs: &mut [BuildPrim], start: u32) -> BuildNode {
    let n = recs.len();
    if n <= SMALL {
        let mut nodes = Vec::with_capacity(n.div_ceil(2) + 1);
        nodes.push(Node::EMPTY);
        build_small(recs, start, &mut nodes, 0);
        return BuildNode::Flat { nodes };
    }
    let (bounds, cb) = slice_bounds(recs);
    let mid = split(recs, &bounds, &cb).unwrap_or(n / 2);
    let (l, r) = recs.split_at_mut(mid);
    let (left, right) = rayon::join(|| build_rec(l, start), || build_rec(r, start + mid as u32));
    BuildNode::Inner { bounds, children: Box::new([left, right]) }
}

impl Node {
    const EMPTY: Node = Node { min: [0.0; 3], first: 0, max: [0.0; 3], count: 0 };
}

impl FlatBvh {
    /// Build over `prims` and reorder them into leaf order.
    pub fn build<S: Bounded<f32, 3> + Send + Sync>(prims: &mut Vec<S>) -> Option<FlatBvh> {
        if prims.is_empty() {
            return None;
        }
        let boxes: Vec<Aabb3> = prims
            .par_iter()
            .map(|p| {
                let b = p.aabb();
                Aabb3 { min: [b.min[0], b.min[1], b.min[2]], max: [b.max[0], b.max[1], b.max[2]] }
            })
            .collect();
        let (bvh, order) = FlatBvh::build_boxes(boxes);
        permute(prims, &order);
        Some(bvh)
    }

    /// Parallel binned-SAH build over plain boxes (consumed, so their memory is
    /// released as soon as the build records exist). Returns the BVH and the
    /// primitive order it expects (leaf `first..first+count` index this order).
    pub fn build_boxes(boxes: Vec<Aabb3>) -> (FlatBvh, Vec<u32>) {
        let n = boxes.len();
        let mut recs: Vec<BuildPrim> = boxes
            .par_iter()
            .enumerate()
            .map(|(i, b)| BuildPrim { min: b.min, idx: i as u32, max: b.max, _pad: 0 })
            .collect();
        drop(boxes);
        let tree = build_rec(&mut recs, 0);
        let order: Vec<u32> = recs.par_iter().map(|r| r.idx).collect();
        drop(recs);
        // Flatten: children adjacent; small subtrees are spliced in with offsets
        let mut nodes: Vec<Node> = Vec::with_capacity(n / 2 + 2);
        nodes.push(Node::EMPTY);
        let mut stack: Vec<(BuildNode, usize)> = vec![(tree, 0)];
        while let Some((bn, at)) = stack.pop() {
            match bn {
                BuildNode::Flat { nodes: sub } => {
                    // Sub-node k (k ≥ 1) goes to base + k − 1; the root replaces `at`
                    let base = nodes.len();
                    let remap = |nd: &Node| {
                        if nd.count == 0 {
                            Node { first: (base + nd.first as usize - 1) as u32, ..*nd }
                        } else {
                            *nd
                        }
                    };
                    nodes[at] = remap(&sub[0]);
                    nodes.extend(sub[1..].iter().map(remap));
                }
                BuildNode::Inner { bounds, children } => {
                    let li = nodes.len();
                    nodes.push(Node::EMPTY);
                    nodes.push(Node::EMPTY);
                    nodes[at] = Node { min: bounds.min, first: li as u32, max: bounds.max, count: 0 };
                    let [c0, c1] = *children;
                    stack.push((c1, li + 1));
                    stack.push((c0, li));
                }
            }
        }
        nodes.shrink_to_fit();
        (FlatBvh { nodes }, order)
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
