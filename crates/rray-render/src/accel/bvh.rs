//! Compact BVH: our own parallel binned-SAH builder and allocation-free traversal.

use ::bvh::aabb::Bounded;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, Ordering as AtomicOrdering};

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

    /// Entry distance into an oriented box: the ray is mapped into the box's unit-cube
    /// space (an affine map, so the ray parameter `t` is unchanged) and slab-tested.
    #[inline(always)]
    fn enter_obb(&self, b: &Obb, t_max: f32) -> Option<f32> {
        let m = &b.m;
        let mut t0 = 0.0f32;
        let mut t1 = t_max;
        for a in 0..3 {
            let r = &m[a * 4..a * 4 + 4];
            let o = r[0] * self.o3[0] + r[1] * self.o3[1] + r[2] * self.o3[2] + r[3];
            let d = r[0] * self.d.x + r[1] * self.d.y + r[2] * self.d.z;
            let inv = 1.0 / d;
            let ta = -o * inv;
            let tb = (1.0 - o) * inv;
            t0 = t0.max(ta.min(tb));
            t1 = t1.min(ta.max(tb));
        }
        (t0 <= t1).then_some(t0)
    }
}

/// An oriented bounding box (for hair and fur, after Woop et al. 2014): the rows of a
/// 3×4 affine map taking the box onto the unit cube [0, 1]³.
#[derive(Clone, Copy, Debug)]
pub struct Obb {
    pub m: [f32; 12],
}

/// Per-thread buffers for `FlatBvh::fit_obbs`.
#[derive(Default)]
struct ObbScratch {
    pts: Vec<[f32; 3]>,
    stack: Vec<u32>,
    all: Vec<[f32; 3]>,
    spans: Vec<(usize, usize)>,
    pads: Vec<f32>,
}

/// `FlatBvh::obb_of` for nodes with an axis-aligned box only.
pub const NO_OBB: u32 = u32::MAX;

/// Ray-tracing BVH: binary, 32-byte nodes, children adjacent.
pub struct FlatBvh {
    pub nodes: Vec<Node>,
    /// Per node: index into `obbs` when the node is tested with an oriented box
    /// (its `min` / `max` stay its axis-aligned box). Empty when no node has one.
    pub obb_of: Vec<u32>,
    pub obbs: Vec<Obb>,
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

}

/// One primitive during the build: its box and original index, 32 bytes. Records
/// are *moved* as nodes are partitioned, so every level of the build reads memory
/// sequentially.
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

/// Build profile (for the load timing report).
#[derive(Clone, Copy, Debug, Default)]
pub struct BuildStats {
    pub prims: usize,
    /// "SAH" (binned SAH throughout) or "hybrid" (Morton clusters + SAH)
    pub method: &'static str,
    /// Tree depth
    pub depth: u32,
    /// Hybrid: radix sort + gather, cluster subtree builds (parallel), SAH over clusters (ms)
    pub sort_ms: f32,
    pub cluster_ms: f32,
    pub top_ms: f32,
    pub clusters: usize,
}

/// Build tree above the small-subtree cutoff (transient; flattened into [`Node`]s).
enum BuildNode {
    /// A subtree built sequentially, already in flat layout: root at 0, child
    /// indices relative to this vector, leaf `first` absolute
    Flat { nodes: Vec<Node> },
    Inner { bounds: Aabb3, children: Box<[BuildNode; 2]> },
}

const BINS: usize = 16;
/// Subtrees up to this size are built sequentially straight into flat nodes; also
/// the cluster size of the hybrid builder
const SMALL: usize = 4096;
/// Nodes larger than this bin in parallel chunks
const PARALLEL_SCAN: usize = 1 << 17;
const CHUNK: usize = 1 << 15;
/// BLASes with more primitives than this use the hybrid (Morton + SAH) builder
const HYBRID_MIN: usize = 2_000_000;

/// One bin: bounds of the primitives' boxes and their count.
#[derive(Clone, Copy)]
struct Bin {
    b: Aabb3,
    n: u32,
}

impl Bin {
    const EMPTY: Bin = Bin { b: Aabb3::EMPTY, n: 0 };
}

type Bins = [[Bin; BINS]; 3];

/// Per-axis binning range over the centroid bounds.
#[derive(Clone, Copy)]
struct Range {
    lo: [f32; 3],
    scale: [f32; 3],
}

impl Range {
    fn from_bounds(cb: &Aabb3) -> Range {
        Range {
            lo: cb.min,
            scale: std::array::from_fn(|a| {
                let ext = cb.max[a] - cb.min[a];
                if ext > 0.0 { BINS as f32 / ext } else { 0.0 }
            }),
        }
    }

    #[inline]
    fn bin(&self, c: f32, a: usize) -> usize {
        // `as usize` saturates negative values to 0
        (((c - self.lo[a]) * self.scale[a]) as usize).min(BINS - 1)
    }

    /// Centroid coordinate where bin `k + 1` starts on axis `a`.
    #[inline]
    fn edge(&self, a: usize, k: usize) -> f32 {
        self.lo[a] + (k + 1) as f32 / self.scale[a]
    }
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

fn fill_bins(recs: &[BuildPrim], range: &Range) -> Bins {
    let fold = |rs: &[BuildPrim]| {
        let mut bins = [[Bin::EMPTY; BINS]; 3];
        for r in rs {
            let b = r.aabb();
            for a in 0..3 {
                let bin = &mut bins[a][range.bin(r.centroid(a), a)];
                bin.b.grow(&b);
                bin.n += 1;
            }
        }
        bins
    };
    if recs.len() > PARALLEL_SCAN {
        recs.par_chunks(CHUNK).map(fold).reduce(
            || [[Bin::EMPTY; BINS]; 3],
            |mut x, y| {
                for a in 0..3 {
                    for k in 0..BINS {
                        x[a][k].b.grow(&y[a][k].b);
                        x[a][k].n += y[a][k].n;
                    }
                }
                x
            },
        )
    } else {
        fold(recs)
    }
}

/// Best SAH split from bins: (cost, axis, last bin of the left side).
fn best_split(bins: &Bins, range: &Range) -> Option<(f32, usize, usize)> {
    let mut best: Option<(f32, usize, usize)> = None;
    for a in 0..3 {
        if range.scale[a] <= 0.0 {
            continue;
        }
        let mut right_area = [0.0f32; BINS];
        let mut right_count = [0u32; BINS];
        let (mut acc, mut cnt) = (Aabb3::EMPTY, 0u32);
        for k in (1..BINS).rev() {
            acc.grow(&bins[a][k].b);
            cnt += bins[a][k].n;
            right_area[k] = acc.area();
            right_count[k] = cnt;
        }
        let (mut acc, mut cnt) = (Aabb3::EMPTY, 0u32);
        for k in 0..BINS - 1 {
            acc.grow(&bins[a][k].b);
            cnt += bins[a][k].n;
            if cnt == 0 || right_count[k + 1] == 0 {
                continue;
            }
            let cost = acc.area() * cnt as f32 + right_area[k + 1] * right_count[k + 1] as f32;
            if best.map_or(true, |b| cost < b.0) {
                best = Some((cost, a, k));
            }
        }
    }
    best
}

/// Sequential two-pointer (Hoare) partition: each misplaced pair is swapped once.
fn partition_seq(recs: &mut [BuildPrim], left: impl Fn(&BuildPrim) -> bool) -> usize {
    let (mut i, mut j) = (0usize, recs.len());
    loop {
        while i < j && left(&recs[i]) {
            i += 1;
        }
        while i < j && !left(&recs[j - 1]) {
            j -= 1;
        }
        if i >= j {
            return i;
        }
        recs.swap(i, j - 1);
        i += 1;
        j -= 1;
    }
}

/// A decided split: where it is, and each side's (box bounds, centroid bounds).
struct Split {
    mid: usize,
    left: (Aabb3, Aabb3),
    right: (Aabb3, Aabb3),
}

/// Decide a node: `None` = leaf; otherwise the records are partitioned. Children's
/// box bounds come from the bins; their centroid bounds are the parent's, cut at
/// the split plane (conservative, which is all binning needs).
fn split(recs: &mut [BuildPrim], bounds: &Aabb3, cb: &Aabb3) -> Option<Split> {
    let n = recs.len();
    if n <= MAX_LEAF as usize {
        return None;
    }
    let range = Range::from_bounds(cb);
    let bins = fill_bins(recs, &range);
    let best = best_split(&bins, &range);
    // Small nodes that don't benefit from splitting become leaves
    if n <= 2 * MAX_LEAF as usize && best.map_or(true, |b| b.0 >= bounds.area() * n as f32) {
        return None;
    }
    let arbitrary = |recs: &mut [BuildPrim]| {
        let mid = n / 2;
        let (l, r) = recs.split_at(mid);
        Some(Split { mid, left: slice_bounds(l), right: slice_bounds(r) })
    };
    let Some((_, a, k)) = best else {
        return arbitrary(recs); // all centroids in one bin
    };
    let mid = partition_seq(recs, |r| range.bin(r.centroid(a), a) <= k);
    if mid == 0 || mid == n {
        return arbitrary(recs);
    }
    let mut lb = Bin::EMPTY;
    for bin in &bins[a][..=k] {
        lb.b.grow(&bin.b);
    }
    let mut rb = Bin::EMPTY;
    for bin in &bins[a][k + 1..] {
        rb.b.grow(&bin.b);
    }
    let plane = range.edge(a, k);
    let (mut lc, mut rc) = (*cb, *cb);
    lc.max[a] = plane.min(cb.max[a]);
    rc.min[a] = plane.max(cb.min[a]);
    Some(Split { mid, left: (lb.b, lc), right: (rb.b, rc) })
}

/// Build a small subtree sequentially into `nodes` (node `at` already reserved).
/// Returns the subtree's depth.
fn build_small(recs: &mut [BuildPrim], start: u32, bounds: Aabb3, cb: Aabb3, nodes: &mut Vec<Node>, at: usize) -> u32 {
    match split(recs, &bounds, &cb) {
        None => {
            nodes[at] = Node { min: bounds.min, first: start, max: bounds.max, count: recs.len() as u32 };
            0
        }
        Some(sp) => {
            let li = nodes.len();
            nodes.push(Node::EMPTY);
            nodes.push(Node::EMPTY);
            nodes[at] = Node { min: bounds.min, first: li as u32, max: bounds.max, count: 0 };
            let (l, r) = recs.split_at_mut(sp.mid);
            let dl = build_small(l, start, sp.left.0, sp.left.1, nodes, li);
            let dr = build_small(r, start + sp.mid as u32, sp.right.0, sp.right.1, nodes, li + 1);
            1 + dl.max(dr)
        }
    }
}

/// Binned-SAH build of the whole range (used for BLASes up to `HYBRID_MIN`).
fn build_rec(recs: &mut [BuildPrim], start: u32, bounds: Aabb3, cb: Aabb3, depth: u32, max_depth: &AtomicU32) -> BuildNode {
    let n = recs.len();
    if n <= SMALL {
        let mut nodes = Vec::with_capacity(n.div_ceil(2) + 1);
        nodes.push(Node::EMPTY);
        let d = build_small(recs, start, bounds, cb, &mut nodes, 0);
        max_depth.fetch_max(depth + d, AtomicOrdering::Relaxed);
        return BuildNode::Flat { nodes };
    }
    let sp = split(recs, &bounds, &cb).unwrap_or_else(|| {
        let mid = n / 2;
        let (l, r) = recs.split_at(mid);
        Split { mid, left: slice_bounds(l), right: slice_bounds(r) }
    });
    let (l, r) = recs.split_at_mut(sp.mid);
    let (left, right) = rayon::join(
        || build_rec(l, start, sp.left.0, sp.left.1, depth + 1, max_depth),
        || build_rec(r, start + sp.mid as u32, sp.right.0, sp.right.1, depth + 1, max_depth),
    );
    BuildNode::Inner { bounds, children: Box::new([left, right]) }
}

// ---------------------------------------------------------------------------
// Hybrid builder for very large BLASes (HLBVH-style)
// ---------------------------------------------------------------------------

/// Spread the low 10 bits of `v` so there are two zero bits between each.
#[inline]
fn expand_bits(v: u32) -> u32 {
    let mut v = v & 0x3ff;
    v = (v | (v << 16)) & 0x0300_00ff;
    v = (v | (v << 8)) & 0x0300_f00f;
    v = (v | (v << 4)) & 0x030c_30c3;
    v = (v | (v << 2)) & 0x0924_9249;
    v
}

/// Raw pointer that may be shared across rayon tasks writing *disjoint* indices.
struct SharedOut(*mut u64);
unsafe impl Sync for SharedOut {}
unsafe impl Send for SharedOut {}
impl SharedOut {
    #[inline]
    fn ptr(&self) -> *mut u64 {
        self.0
    }
}

/// Parallel LSD radix sort of `(morton << 32 | index)` keys by their high 32 bits.
fn radix_sort_keys(keys: &mut Vec<u64>) {
    let n = keys.len();
    let mut tmp = vec![0u64; n];
    let chunk = (n / (rayon::current_num_threads() * 4).max(1)).max(1 << 16);
    for pass in 0..4 {
        let shift = 32 + 8 * pass;
        let src: &[u64] = &keys[..];
        let hists: Vec<[usize; 256]> = src
            .par_chunks(chunk)
            .map(|c| {
                let mut h = [0usize; 256];
                for &x in c {
                    h[((x >> shift) & 0xff) as usize] += 1;
                }
                h
            })
            .collect();
        // Each chunk's write offset per bucket: all smaller buckets, then earlier chunks
        let mut offsets = vec![[0usize; 256]; hists.len()];
        let mut sum = 0usize;
        for b in 0..256 {
            for (i, h) in hists.iter().enumerate() {
                offsets[i][b] = sum;
                sum += h[b];
            }
        }
        let out = SharedOut(tmp.as_mut_ptr());
        src.par_chunks(chunk).zip(offsets.par_iter_mut()).for_each(|(c, off)| {
            for &x in c {
                let b = ((x >> shift) & 0xff) as usize;
                // SAFETY: offsets give every chunk its own disjoint output range per
                // bucket, all within `tmp` (the histograms sum to `n`)
                unsafe { *out.ptr().add(off[b]) = x };
                off[b] += 1;
            }
        });
        std::mem::swap(keys, &mut tmp);
    }
}

/// Split the Morton-sorted range into clusters of at most `SMALL` records, along
/// code bit boundaries (binary searches, no scanning).
fn make_clusters(keys: &[u64], lo: usize, hi: usize, bit: i32, out: &mut Vec<(usize, usize)>) {
    if hi - lo <= SMALL {
        out.push((lo, hi));
        return;
    }
    if bit < 0 {
        // Many identical codes: cut into fixed-size runs
        let mut s = lo;
        while s < hi {
            let e = (s + SMALL).min(hi);
            out.push((s, e));
            s = e;
        }
        return;
    }
    let mask = 1u64 << (32 + bit);
    let split = lo + keys[lo..hi].partition_point(|&k| k & mask == 0);
    if split == lo || split == hi {
        make_clusters(keys, lo, hi, bit - 1, out);
    } else {
        make_clusters(keys, lo, split, bit - 1, out);
        make_clusters(keys, split, hi, bit - 1, out);
    }
}

/// SAH tree over cluster boxes; every leaf is one cluster's subtree.
fn top_rec(crs: &mut [BuildPrim], subs: &mut [Option<BuildNode>], depth: u32, max_depth: &mut u32) -> BuildNode {
    if crs.len() == 1 {
        *max_depth = (*max_depth).max(depth);
        return subs[crs[0].idx as usize].take().expect("each cluster is placed once");
    }
    let (bounds, cb) = slice_bounds(crs);
    let range = Range::from_bounds(&cb);
    let bins = fill_bins(crs, &range);
    let n = crs.len();
    let mid = match best_split(&bins, &range) {
        Some((_, a, k)) => {
            let m = partition_seq(crs, |r| range.bin(r.centroid(a), a) <= k);
            if m == 0 || m == n { n / 2 } else { m }
        }
        None => n / 2,
    };
    let (l, r) = crs.split_at_mut(mid);
    let left = top_rec(l, subs, depth + 1, max_depth);
    let right = top_rec(r, subs, depth + 1, max_depth);
    BuildNode::Inner { bounds, children: Box::new([left, right]) }
}

/// Morton-sort the records, cut them into clusters, build each cluster with SAH in
/// parallel, then SAH over the cluster boxes. Returns the tree and the records in
/// leaf order.
fn build_hybrid(recs: Vec<BuildPrim>, cb: &Aabb3, stats: &mut BuildStats) -> (BuildNode, Vec<BuildPrim>) {
    let t = std::time::Instant::now();
    let inv: [f32; 3] = std::array::from_fn(|a| {
        let ext = cb.max[a] - cb.min[a];
        if ext > 0.0 { 1023.0 / ext } else { 0.0 }
    });
    let mut keys: Vec<u64> = recs
        .par_iter()
        .enumerate()
        .map(|(i, r)| {
            let q = |a: usize| ((r.centroid(a) - cb.min[a]) * inv[a]).clamp(0.0, 1023.0) as u32;
            let code = (expand_bits(q(0)) << 2) | (expand_bits(q(1)) << 1) | expand_bits(q(2));
            ((code as u64) << 32) | i as u64
        })
        .collect();
    radix_sort_keys(&mut keys);
    let mut sorted: Vec<BuildPrim> = keys.par_iter().map(|&k| recs[(k & 0xffff_ffff) as usize]).collect();
    drop(recs);
    let mut ranges = Vec::new();
    make_clusters(&keys, 0, keys.len(), 29, &mut ranges);
    drop(keys);
    stats.sort_ms = t.elapsed().as_secs_f32() * 1000.0;

    // Cluster subtrees: full binned SAH, in parallel, each on its own slice
    let t = std::time::Instant::now();
    let mut slices: Vec<(usize, &mut [BuildPrim])> = Vec::with_capacity(ranges.len());
    let mut rest: &mut [BuildPrim] = &mut sorted;
    let mut at = 0usize;
    for &(lo, hi) in &ranges {
        let (s, r) = std::mem::take(&mut rest).split_at_mut(hi - lo);
        debug_assert_eq!(at, lo);
        slices.push((lo, s));
        rest = r;
        at = hi;
    }
    let built: Vec<(BuildNode, Aabb3, u32)> = slices
        .into_par_iter()
        .map(|(lo, s)| {
            let (b, c) = slice_bounds(s);
            let mut nodes = Vec::with_capacity(s.len().div_ceil(2) + 1);
            nodes.push(Node::EMPTY);
            let d = build_small(s, lo as u32, b, c, &mut nodes, 0);
            (BuildNode::Flat { nodes }, b, d)
        })
        .collect();
    stats.cluster_ms = t.elapsed().as_secs_f32() * 1000.0;

    // Top of the tree: SAH over the cluster boxes
    let t = std::time::Instant::now();
    let sub_depth = built.iter().map(|x| x.2).max().unwrap_or(0);
    let mut crs: Vec<BuildPrim> = built
        .iter()
        .enumerate()
        .map(|(i, (_, b, _))| BuildPrim { min: b.min, idx: i as u32, max: b.max, _pad: 0 })
        .collect();
    let mut subs: Vec<Option<BuildNode>> = built.into_iter().map(|(n, _, _)| Some(n)).collect();
    stats.clusters = subs.len();
    let mut top_depth = 0u32;
    let tree = top_rec(&mut crs, &mut subs, 0, &mut top_depth);
    stats.top_ms = t.elapsed().as_secs_f32() * 1000.0;
    stats.depth = top_depth + sub_depth;
    (tree, sorted)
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

    /// Build over plain boxes (consumed, so their memory is released as soon as the
    /// build records exist). Returns the BVH and the primitive order it expects
    /// (leaf `first..first+count` index this order).
    pub fn build_boxes(boxes: Vec<Aabb3>) -> (FlatBvh, Vec<u32>) {
        let (bvh, order, _) = FlatBvh::build_boxes_profiled(boxes);
        (bvh, order)
    }

    /// [`FlatBvh::build_boxes`] plus a build profile. Binned SAH throughout for up to
    /// `HYBRID_MIN` primitives; above that, Morton clusters built with SAH plus SAH
    /// over the clusters.
    pub fn build_boxes_profiled(boxes: Vec<Aabb3>) -> (FlatBvh, Vec<u32>, BuildStats) {
        let n = boxes.len();
        let recs: Vec<BuildPrim> = boxes
            .par_iter()
            .enumerate()
            .map(|(i, b)| BuildPrim { min: b.min, idx: i as u32, max: b.max, _pad: 0 })
            .collect();
        drop(boxes);
        let mut stats = BuildStats { prims: n, ..BuildStats::default() };
        let (bounds, cb) = slice_bounds(&recs);
        let (tree, recs) = if n > HYBRID_MIN {
            stats.method = "hybrid";
            build_hybrid(recs, &cb, &mut stats)
        } else {
            stats.method = "SAH";
            let mut recs = recs;
            let max_depth = AtomicU32::new(0);
            let tree = build_rec(&mut recs, 0, bounds, cb, 0, &max_depth);
            stats.depth = max_depth.load(AtomicOrdering::Relaxed);
            (tree, recs)
        };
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
        (FlatBvh { nodes, obb_of: Vec::new(), obbs: Vec::new() }, order, stats)
    }

    /// Entry distance into node `i`'s box (oriented when it has one).
    #[inline(always)]
    fn enter_node(&self, ray: &RtRay, i: u32, t_max: f32) -> Option<f32> {
        if !self.obb_of.is_empty() {
            let k = self.obb_of[i as usize];
            if k != NO_OBB {
                return ray.enter_obb(&self.obbs[k as usize], t_max);
            }
        }
        ray.enter(&self.nodes[i as usize], t_max)
    }

    /// Give nodes with at most `max_prims` primitives below them an oriented box where
    /// it's clearly tighter than their axis-aligned one (surface area under 80%). The
    /// box follows the main direction of the primitives (`points` reports a primitive's
    /// points, its first-to-last direction defining its orientation, and returns the
    /// padding radius around them); primitive indices are in leaf order. Returns the
    /// number of oriented nodes.
    ///
    /// Every subtree's primitives form one contiguous leaf-order range (the builder
    /// partitions in place), so each topmost eligible subtree computes its primitives'
    /// points once, in one sequential pass, and fits itself and all its descendants
    /// from slices of them.
    pub fn fit_obbs(&mut self, max_prims: usize, points: impl Fn(u32, &mut Vec<[f32; 3]>) -> f32 + Sync) -> usize {
        let n = self.nodes.len();
        if n == 0 {
            return 0;
        }
        // Subtree primitive ranges [lo, hi): children come after their parent, so one
        // reverse pass accumulates them
        let mut lo = vec![0u32; n];
        let mut hi = vec![0u32; n];
        for i in (0..n).rev() {
            let nd = &self.nodes[i];
            if nd.count > 0 {
                (lo[i], hi[i]) = (nd.first, nd.first + nd.count);
            } else {
                let (l, r) = (nd.first as usize, nd.first as usize + 1);
                (lo[i], hi[i]) = (lo[l].min(lo[r]), hi[l].max(hi[r]));
            }
        }
        let eligible = |i: usize| hi[i] > lo[i] && (hi[i] - lo[i]) as usize <= max_prims;
        // Topmost eligible subtrees: the root if eligible, else eligible children of
        // ineligible interior nodes
        let mut roots: Vec<u32> = Vec::new();
        if eligible(0) {
            roots.push(0);
        }
        for i in 0..n {
            let nd = &self.nodes[i];
            if nd.count == 0 && !eligible(i) {
                for c in [nd.first, nd.first + 1] {
                    if eligible(c as usize) {
                        roots.push(c);
                    }
                }
            }
        }
        let nodes = &self.nodes;
        let (lo, hi) = (&lo, &hi);
        // Each thread fills one result vector with reused scratch (no per-subtree
        // allocations), and the threads' vectors are joined at the end
        let fitted: Vec<(u32, Obb)> = roots
            .par_iter()
            .fold(
                || (ObbScratch::default(), Vec::new()),
                |(mut sc, mut out), &root| {
                    let ObbScratch { pts, stack, all, spans, pads } = &mut sc;
                    let (r0, r1) = (lo[root as usize], hi[root as usize]);
                    // The subtree's primitives' points, once, sequentially
                    all.clear();
                    spans.clear();
                    pads.clear();
                    for p in r0..r1 {
                        pts.clear();
                        let r = points(p, pts);
                        spans.push((all.len(), all.len() + pts.len()));
                        all.extend_from_slice(pts);
                        pads.push(r);
                    }
                    // Fit the subtree's root and every descendant from slices of them
                    stack.clear();
                    stack.push(root);
                    while let Some(i) = stack.pop() {
                        let nd = &nodes[i as usize];
                        let (a, b) = ((lo[i as usize] - r0) as usize, (hi[i as usize] - r0) as usize);
                        if let Some(obb) = fit_one(nd, &spans[a..b], &pads[a..b], all) {
                            out.push((i, obb));
                        }
                        if nd.count == 0 {
                            stack.push(nd.first);
                            stack.push(nd.first + 1);
                        }
                    }
                    (sc, out)
                },
            )
            .map(|(_, out)| out)
            .reduce(Vec::new, |mut a, mut b| {
                if a.len() < b.len() {
                    std::mem::swap(&mut a, &mut b);
                }
                a.append(&mut b);
                a
            });
        if fitted.is_empty() {
            return 0;
        }
        self.obb_of = vec![NO_OBB; n];
        self.obbs = Vec::with_capacity(fitted.len());
        for (i, b) in fitted {
            self.obb_of[i as usize] = self.obbs.len() as u32;
            self.obbs.push(b);
        }
        self.obbs.len()
    }

    pub fn memory(&self) -> usize {
        self.obbs.capacity() * std::mem::size_of::<Obb>()
            + self.obb_of.capacity() * 4
            + self.nodes.capacity() * std::mem::size_of::<Node>()
    }

    /// Node count (kept as a method so callers don't depend on the layout).
    pub fn node_counts(&self) -> (usize, usize) {
        (self.nodes.len(), self.nodes.len())
    }

    /// Closest-hit traversal: front to back, culling any node that starts beyond
    /// the current closest hit. `leaf(first, count, t_max, counters)` tests the
    /// leaf's primitives and lowers `t_max` when it finds a closer hit.
    #[inline]
    pub fn closest(&self, ray: &RtRay, t_max: &mut f32, c: &mut Counters, leaf: impl FnMut(u32, u32, &mut f32, &mut Counters)) {
        self.closest_from(0, ray, t_max, c, leaf)
    }

    /// [`FlatBvh::closest`] over the subtree rooted at node `start` (re-braided
    /// top-level entries start partway down an instance's BVH).
    #[inline]
    pub fn closest_from(
        &self,
        start: u32,
        ray: &RtRay,
        t_max: &mut f32,
        c: &mut Counters,
        mut leaf: impl FnMut(u32, u32, &mut f32, &mut Counters),
    ) {
        if self.nodes.get(start as usize).is_none() {
            return;
        }
        if self.enter_node(ray, start, *t_max).is_none() {
            return;
        }
        let mut stack = [(0u32, 0.0f32); STACK];
        let mut sp = 0usize;
        let mut idx = start;
        loop {
            let n = &self.nodes[idx as usize];
            c.nodes += 1;
            if n.count > 0 {
                leaf(n.first, n.count, t_max, c);
            } else {
                let (l, r) = (n.first, n.first + 1);
                let dl = self.enter_node(ray, l, *t_max);
                let dr = self.enter_node(ray, r, *t_max);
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
    pub fn any(&self, ray: &RtRay, t_max: f32, c: &mut Counters, leaf: impl FnMut(u32, u32, &mut Counters) -> bool) -> bool {
        self.any_from(0, ray, t_max, c, leaf)
    }

    /// [`FlatBvh::any`] over the subtree rooted at node `start`.
    #[inline]
    pub fn any_from(&self, start: u32, ray: &RtRay, t_max: f32, c: &mut Counters, mut leaf: impl FnMut(u32, u32, &mut Counters) -> bool) -> bool {
        if self.nodes.get(start as usize).is_none() {
            return false;
        }
        if self.enter_node(ray, start, t_max).is_none() {
            return false;
        }
        let mut stack = [0u32; STACK];
        let mut sp = 0usize;
        let mut idx = start;
        loop {
            let n = &self.nodes[idx as usize];
            c.nodes += 1;
            if n.count > 0 {
                if leaf(n.first, n.count, c) {
                    return true;
                }
            } else {
                let (l, r) = (n.first, n.first + 1);
                let hl = self.enter_node(ray, l, t_max).is_some();
                let hr = self.enter_node(ray, r, t_max).is_some();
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

/// An oriented box for one node from its primitives' points (`spans` into `all`, with
/// padding radii `pads`), if clearly tighter than the node's axis-aligned box.
fn fit_one(nd: &Node, spans: &[(usize, usize)], pads: &[f32], all: &[[f32; 3]]) -> Option<Obb> {
    // Main direction: primitive directions (first to last point), sign-aligned
    let mut dir = [0.0f32; 3];
    for &(s, e) in spans {
        if e > s {
            let (a, b) = (all[s], all[e - 1]);
            let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let sg = if d[0] * dir[0] + d[1] * dir[1] + d[2] * dir[2] < 0.0 { -1.0 } else { 1.0 };
            for k in 0..3 {
                dir[k] += sg * d[k];
            }
        }
    }
    let len = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    if len <= 1e-12 {
        return None;
    }
    let z = [dir[0] / len, dir[1] / len, dir[2] / len];
    // Any perpendicular: cross with the axis least aligned with z
    let a = if z[0].abs() < 0.6 { [1.0, 0.0, 0.0] } else if z[1].abs() < 0.6 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] };
    let cross = |u: [f32; 3], v: [f32; 3]| [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    let x0 = cross(a, z);
    let xl = (x0[0] * x0[0] + x0[1] * x0[1] + x0[2] * x0[2]).sqrt();
    let x = [x0[0] / xl, x0[1] / xl, x0[2] / xl];
    let y0 = cross(z, x);
    let (s0, s1) = (spans.first()?.0, spans.last()?.1);
    let pts = &all[s0..s1];
    // Cross-section: rotate x / y onto the points' principal axis in the plane
    let cnt = pts.len().max(1) as f32;
    let mut mean = [0.0f32; 3];
    for p in pts {
        for k in 0..3 {
            mean[k] += p[k] / cnt;
        }
    }
    let (mut cxx, mut cxy, mut cyy) = (0.0f32, 0.0f32, 0.0f32);
    for p in pts {
        let q = [p[0] - mean[0], p[1] - mean[1], p[2] - mean[2]];
        let u = x[0] * q[0] + x[1] * q[1] + x[2] * q[2];
        let w = y0[0] * q[0] + y0[1] * q[1] + y0[2] * q[2];
        cxx += u * u;
        cxy += u * w;
        cyy += w * w;
    }
    let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
    let (sn, cs) = theta.sin_cos();
    let x = [cs * x[0] + sn * y0[0], cs * x[1] + sn * y0[1], cs * x[2] + sn * y0[2]];
    let y = cross(z, x);
    let axes = [x, y, z];
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for (k, &(s, e)) in spans.iter().enumerate() {
        let r = pads[k];
        for p in &all[s..e] {
            for (ax, v) in axes.iter().enumerate() {
                let q = v[0] * p[0] + v[1] * p[1] + v[2] * p[2];
                lo[ax] = lo[ax].min(q - r);
                hi[ax] = hi[ax].max(q + r);
            }
        }
    }
    let ext: [f32; 3] = std::array::from_fn(|k| {
        // A little padding, as for axis-aligned boxes
        let e = hi[k] - lo[k];
        let pad = e * 1e-5 + 1e-7 * (lo[k].abs().max(hi[k].abs()));
        lo[k] -= pad;
        (e + 2.0 * pad).max(1e-20)
    });
    let area = |e: [f32; 3]| e[0] * e[1] + e[1] * e[2] + e[2] * e[0];
    let aabb = [nd.max[0] - nd.min[0], nd.max[1] - nd.min[1], nd.max[2] - nd.min[2]];
    if area(ext) >= 0.8 * area(aabb) {
        return None;
    }
    let mut m = [0.0f32; 12];
    for k in 0..3 {
        let sc = 1.0 / ext[k];
        m[k * 4] = axes[k][0] * sc;
        m[k * 4 + 1] = axes[k][1] * sc;
        m[k * 4 + 2] = axes[k][2] * sc;
        m[k * 4 + 3] = -lo[k] * sc;
    }
    Some(Obb { m })
}
