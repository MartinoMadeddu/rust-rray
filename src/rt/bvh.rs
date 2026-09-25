//! Compact BVH and its traversal.

use ::bvh::bounding_hierarchy::{BHShape, BoundingHierarchy};
use ::bvh::bvh::{Bvh, BvhNode};

use crate::scene::{P3, V3};

/// Maximum primitives per leaf when collapsing the builder's tree.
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

impl FlatBvh {
    /// Build over `prims` with the crate's parallel SAH builder, flatten into
    /// compact nodes (collapsing subtrees of ≤ MAX_LEAF primitives into leaves)
    /// and reorder `prims` into leaf order. The crate's tree is dropped here.
    pub fn build<S: BHShape<f32, 3> + Send>(prims: &mut Vec<S>) -> Option<FlatBvh> {
        if prims.is_empty() {
            return None;
        }
        let bvh = Bvh::build_par(prims.as_mut_slice());
        let cn = &bvh.nodes;

        // Leaf counts per builder node (iterative post-order)
        let mut counts = vec![0u32; cn.len()];
        let mut st: Vec<(usize, bool)> = vec![(0, false)];
        while let Some((i, done)) = st.pop() {
            match &cn[i] {
                BvhNode::Leaf { .. } => counts[i] = 1,
                BvhNode::Node { child_l_index, child_r_index, .. } => {
                    if done {
                        counts[i] = counts[*child_l_index] + counts[*child_r_index];
                    } else {
                        st.push((i, true));
                        st.push((*child_l_index, false));
                        st.push((*child_r_index, false));
                    }
                }
            }
        }

        // Root bounds from the primitives
        let mut rmin = [f32::INFINITY; 3];
        let mut rmax = [f32::NEG_INFINITY; 3];
        for p in prims.iter() {
            let b = p.aabb();
            for a in 0..3 {
                rmin[a] = rmin[a].min(b.min[a]);
                rmax[a] = rmax[a].max(b.max[a]);
            }
        }

        let mut nodes: Vec<Node> = Vec::with_capacity(prims.len() / 2 + 2);
        let mut order: Vec<u32> = Vec::with_capacity(prims.len());
        nodes.push(Node { min: rmin, first: 0, max: rmax, count: 0 });
        // (builder node, our node) — children are always allocated as adjacent pairs
        let mut work: Vec<(usize, usize)> = vec![(0, 0)];
        while let Some((ci, oi)) = work.pop() {
            if counts[ci] <= MAX_LEAF {
                let first = order.len() as u32;
                let mut s = vec![ci];
                while let Some(i) = s.pop() {
                    match &cn[i] {
                        BvhNode::Leaf { shape_index, .. } => order.push(*shape_index as u32),
                        BvhNode::Node { child_l_index, child_r_index, .. } => {
                            s.push(*child_r_index);
                            s.push(*child_l_index);
                        }
                    }
                }
                nodes[oi].first = first;
                nodes[oi].count = order.len() as u32 - first;
                continue;
            }
            if let BvhNode::Node { child_l_index, child_l_aabb, child_r_index, child_r_aabb, .. } = &cn[ci] {
                let li = nodes.len();
                let bb = |b: &::bvh::aabb::Aabb<f32, 3>| ([b.min[0], b.min[1], b.min[2]], [b.max[0], b.max[1], b.max[2]]);
                let (lmin, lmax) = bb(child_l_aabb);
                let (rmn, rmx) = bb(child_r_aabb);
                nodes.push(Node { min: lmin, first: 0, max: lmax, count: 0 });
                nodes.push(Node { min: rmn, first: 0, max: rmx, count: 0 });
                nodes[oi].first = li as u32;
                nodes[oi].count = 0;
                work.push((*child_r_index, li + 1));
                work.push((*child_l_index, li));
            }
        }
        drop(counts);
        drop(bvh);
        nodes.shrink_to_fit();
        permute(prims, &order);
        Some(FlatBvh { nodes })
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
