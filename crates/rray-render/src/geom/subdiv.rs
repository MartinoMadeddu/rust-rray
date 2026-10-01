//! Catmull-Clark subdivision surfaces (uniform refinement + limit projection).
//!
//! Follows the rules OpenSubdiv / USD use for `subdivisionScheme = "catmullClark"`:
//!
//! * smooth rule for interior points; after the first level every face is a quad
//! * `interpolateBoundary`: boundary edges are sharp; with `edgeAndCorner` (the
//!   USD default) boundary vertices with a single face are pinned corners
//! * creases and corners with semi-sharp sharpness (DeRose et al. 1998):
//!   sharpness ≥ 1 uses the sharp rule and drops by 1 per level, fractional
//!   sharpness blends smooth and sharp results
//! * face-varying UVs are refined linearly
//! * final vertices are projected onto the limit surface, so a low level
//!   already gives the true smooth shape
//!
//! Every refined face remembers the base face it came from, so holes and
//! per-face materials (GeomSubsets) carry through.

use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    /// USD "none": treated like `edgeOnly`
    None,
    /// Boundary edges sharp, boundary corners smoothed
    EdgeOnly,
    /// Boundary edges sharp, single-face boundary vertices pinned (USD default)
    EdgeAndCorner,
}

/// A polygon mesh to subdivide.
#[derive(Clone, Debug, Default)]
pub struct SubdMesh {
    pub points: Vec<[f32; 3]>,
    pub counts: Vec<u32>,
    pub indices: Vec<u32>,
    /// Optional face-varying UVs (one per face-vertex, same order as `indices`)
    pub uvs: Option<Vec<[f32; 2]>>,
    /// Other face-varying channels (primvars), refined linearly like the UVs
    pub fvar: Vec<Vec<[f32; 4]>>,
    /// Base face each face came from (identity for an unrefined mesh)
    pub base_face: Vec<u32>,
}

/// Crease and corner tags (vertex indices into the base mesh).
#[derive(Clone, Debug, Default)]
pub struct Tags {
    /// (vertex a, vertex b, sharpness)
    pub creases: Vec<(u32, u32, f32)>,
    /// (vertex, sharpness)
    pub corners: Vec<(u32, f32)>,
}

type V = [f32; 3];

#[inline]
fn add(a: V, b: V) -> V {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
#[inline]
fn mul(a: V, s: f32) -> V {
    [a[0] * s, a[1] * s, a[2] * s]
}
#[inline]
fn lerp(a: V, b: V, t: f32) -> V {
    add(mul(a, 1.0 - t), mul(b, t))
}
#[inline]
fn key(a: u32, b: u32) -> (u32, u32) {
    if a < b { (a, b) } else { (b, a) }
}

/// Topology of one level.
struct Topo {
    /// Edge endpoints
    edges: Vec<(u32, u32)>,
    /// Faces adjacent to each edge
    edge_faces: Vec<Vec<u32>>,
    edge_index: HashMap<(u32, u32), u32>,
    /// Per vertex: incident edges, incident faces
    vert_edges: Vec<Vec<u32>>,
    vert_faces: Vec<Vec<u32>>,
    /// Face start offsets into `indices`
    offsets: Vec<usize>,
}

fn topology(m: &SubdMesh) -> Topo {
    let nv = m.points.len();
    let mut offsets = Vec::with_capacity(m.counts.len());
    let mut o = 0usize;
    for &c in &m.counts {
        offsets.push(o);
        o += c as usize;
    }
    let mut edges = Vec::new();
    let mut edge_faces: Vec<Vec<u32>> = Vec::new();
    let mut edge_index = HashMap::with_capacity(m.indices.len());
    let mut vert_edges = vec![Vec::new(); nv];
    let mut vert_faces = vec![Vec::new(); nv];
    for (f, &c) in m.counts.iter().enumerate() {
        let c = c as usize;
        let base = offsets[f];
        for i in 0..c {
            let a = m.indices[base + i];
            let b = m.indices[base + (i + 1) % c];
            vert_faces[a as usize].push(f as u32);
            let k = key(a, b);
            let e = *edge_index.entry(k).or_insert_with(|| {
                edges.push(k);
                edge_faces.push(Vec::new());
                vert_edges[k.0 as usize].push((edges.len() - 1) as u32);
                vert_edges[k.1 as usize].push((edges.len() - 1) as u32);
                (edges.len() - 1) as u32
            });
            edge_faces[e as usize].push(f as u32);
        }
    }
    Topo { edges, edge_faces, edge_index, vert_edges, vert_faces, offsets }
}

/// One Catmull-Clark step. `edge_sharp` / `vert_sharp` are keyed by vertex index
/// of this level and updated for the next.
fn refine(
    m: &SubdMesh,
    edge_sharp: &HashMap<(u32, u32), f32>,
    vert_sharp: &HashMap<u32, f32>,
    boundary: Boundary,
) -> (SubdMesh, HashMap<(u32, u32), f32>, HashMap<u32, f32>) {
    let t = topology(m);
    let (nv, ne, nf) = (m.points.len(), t.edges.len(), m.counts.len());
    let p = |i: u32| m.points[i as usize];

    // Sharpness per edge: boundary / non-manifold edges are infinitely sharp
    let sharp: Vec<f32> = (0..ne)
        .map(|e| {
            if t.edge_faces[e].len() != 2 {
                f32::INFINITY
            } else {
                edge_sharp.get(&t.edges[e]).copied().unwrap_or(0.0)
            }
        })
        .collect();

    // Face points
    let face_pts: Vec<V> = (0..nf)
        .map(|f| {
            let c = m.counts[f] as usize;
            let b = t.offsets[f];
            let mut s = [0.0; 3];
            for i in 0..c {
                s = add(s, p(m.indices[b + i]));
            }
            mul(s, 1.0 / c.max(1) as f32)
        })
        .collect();

    // Edge points
    let edge_pts: Vec<V> = (0..ne)
        .map(|e| {
            let (a, b) = t.edges[e];
            let mid = mul(add(p(a), p(b)), 0.5);
            let s = sharp[e];
            if s >= 1.0 {
                return mid;
            }
            let fs = &t.edge_faces[e];
            let smooth = mul(add(add(p(a), p(b)), add(face_pts[fs[0] as usize], face_pts[fs[1] as usize])), 0.25);
            if s > 0.0 { lerp(smooth, mid, s) } else { smooth }
        })
        .collect();

    // Vertex points
    let vert_pts: Vec<V> = (0..nv)
        .map(|v| {
            let pv = m.points[v];
            let ves = &t.vert_edges[v];
            let vfs = &t.vert_faces[v];
            if ves.is_empty() {
                return pv;
            }
            let n = ves.len() as f32;
            let smooth = {
                let q = vfs.iter().fold([0.0; 3], |acc, &f| add(acc, face_pts[f as usize]));
                let q = mul(q, 1.0 / vfs.len().max(1) as f32);
                let r = ves.iter().fold([0.0; 3], |acc, &e| {
                    let (a, b) = t.edges[e as usize];
                    add(acc, mul(add(p(a), p(b)), 0.5))
                });
                let r = mul(r, 1.0 / n);
                mul(add(add(q, mul(r, 2.0)), mul(pv, n - 3.0)), 1.0 / n)
            };
            // Sharp edges at this vertex
            let sharp_edges: Vec<u32> = ves.iter().copied().filter(|&e| sharp[e as usize] > 0.0).collect();
            let on_boundary = ves.iter().any(|&e| t.edge_faces[e as usize].len() != 2);
            let corner_s = vert_sharp.get(&(v as u32)).copied().unwrap_or(0.0);
            let pinned = corner_s >= 1.0 || (boundary == Boundary::EdgeAndCorner && on_boundary && vfs.len() == 1);
            if pinned {
                return pv;
            }
            let sharp_v = match sharp_edges.len() {
                0 | 1 => None,
                2 => {
                    let other = |e: u32| {
                        let (a, b) = t.edges[e as usize];
                        if a as usize == v { p(b) } else { p(a) }
                    };
                    Some(mul(add(add(other(sharp_edges[0]), other(sharp_edges[1])), mul(pv, 6.0)), 0.125))
                }
                _ => Some(pv),
            };
            let result = match sharp_v {
                None => smooth,
                Some(sv) => {
                    // Vertex sharpness: average of its sharp edges (infinite for boundaries)
                    let s: f32 = sharp_edges.iter().map(|&e| sharp[e as usize]).sum::<f32>() / sharp_edges.len() as f32;
                    if s >= 1.0 { sv } else { lerp(smooth, sv, s) }
                }
            };
            if corner_s > 0.0 { lerp(result, pv, corner_s) } else { result }
        })
        .collect();

    // New mesh: vertex points, then edge points, then face points
    let mut points = Vec::with_capacity(nv + ne + nf);
    points.extend(vert_pts);
    points.extend(edge_pts);
    points.extend(face_pts);
    let ep = |a: u32, b: u32| (nv + t.edge_index[&key(a, b)] as usize) as u32;
    let fp = |f: usize| (nv + ne + f) as u32;

    let total: usize = m.counts.iter().map(|&c| c as usize).sum();
    let mut counts = Vec::with_capacity(total);
    let mut indices = Vec::with_capacity(total * 4);
    let mut uvs = m.uvs.as_ref().map(|_| Vec::with_capacity(total * 4));
    let mut fvar: Vec<Vec<[f32; 4]>> = m.fvar.iter().map(|_| Vec::with_capacity(total * 4)).collect();
    let mut base_face = Vec::with_capacity(total);
    for f in 0..nf {
        let c = m.counts[f] as usize;
        let b = t.offsets[f];
        let corner = |i: usize| m.indices[b + (i % c)];
        let fuv = m.uvs.as_ref().map(|u| {
            let s = (0..c).fold([0.0f32; 2], |acc, i| [acc[0] + u[b + i][0], acc[1] + u[b + i][1]]);
            [s[0] / c as f32, s[1] / c as f32]
        });
        for i in 0..c {
            let (prev, cur, next) = (corner(i + c - 1), corner(i), corner(i + 1));
            counts.push(4);
            indices.extend_from_slice(&[cur, ep(cur, next), fp(f), ep(prev, cur)]);
            base_face.push(m.base_face[f]);
            if let (Some(out), Some(u), Some(fu)) = (uvs.as_mut(), m.uvs.as_ref(), fuv) {
                let uv = |k: usize| u[b + (k % c)];
                let mid = |a: [f32; 2], bb: [f32; 2]| [(a[0] + bb[0]) * 0.5, (a[1] + bb[1]) * 0.5];
                out.extend_from_slice(&[uv(i), mid(uv(i), uv(i + 1)), fu, mid(uv(i + c - 1), uv(i))]);
            }
            // Primvar channels: same linear rule (corner, edge midpoints, face centre)
            for (ch, out) in m.fvar.iter().zip(fvar.iter_mut()) {
                let at = |k: usize| ch[b + (k % c)];
                let centre = {
                    let s = (0..c).fold([0.0f32; 4], |acc, k| std::array::from_fn(|j| acc[j] + ch[b + k][j]));
                    s.map(|x| x / c as f32)
                };
                let mid = |a: [f32; 4], bb: [f32; 4]| std::array::from_fn::<f32, 4, _>(|j| (a[j] + bb[j]) * 0.5);
                out.extend_from_slice(&[at(i), mid(at(i), at(i + 1)), centre, mid(at(i + c - 1), at(i))]);
            }
        }
    }

    // Sharpness for the next level: children of sharp edges get s − 1
    let mut next_edges = HashMap::new();
    for e in 0..ne {
        let s = edge_sharp.get(&t.edges[e]).copied().unwrap_or(0.0);
        if s > 1.0 && t.edge_faces[e].len() == 2 {
            let (a, b) = t.edges[e];
            let mid = (nv + e) as u32;
            next_edges.insert(key(a, mid), s - 1.0);
            next_edges.insert(key(mid, b), s - 1.0);
        }
    }
    let next_verts = vert_sharp.iter().filter(|(_, &s)| s > 1.0).map(|(&v, &s)| (v, s - 1.0)).collect();

    (SubdMesh { points, counts, indices, uvs, fvar, base_face }, next_edges, next_verts)
}

/// Push vertices of an all-quad mesh onto the Catmull-Clark limit surface.
fn limit_project(m: &mut SubdMesh, edge_sharp: &HashMap<(u32, u32), f32>, vert_sharp: &HashMap<u32, f32>, boundary: Boundary) {
    let t = topology(m);
    let nv = m.points.len();
    let src = m.points.clone();
    for v in 0..nv {
        let ves = &t.vert_edges[v];
        let vfs = &t.vert_faces[v];
        if ves.is_empty() || vfs.iter().any(|&f| m.counts[f as usize] != 4) {
            continue;
        }
        let other = |e: u32| {
            let (a, b) = t.edges[e as usize];
            if a as usize == v { b } else { a }
        };
        let sharp_edges: Vec<u32> = ves
            .iter()
            .copied()
            .filter(|&e| t.edge_faces[e as usize].len() != 2 || edge_sharp.contains_key(&t.edges[e as usize]))
            .collect();
        let on_boundary = ves.iter().any(|&e| t.edge_faces[e as usize].len() != 2);
        let pinned = vert_sharp.contains_key(&(v as u32))
            || (boundary == Boundary::EdgeAndCorner && on_boundary && vfs.len() == 1)
            || sharp_edges.len() > 2;
        if pinned {
            continue;
        }
        let pv = src[v];
        m.points[v] = if sharp_edges.len() == 2 {
            // Crease / boundary limit: (a + 4p + b) / 6
            let (a, b) = (src[other(sharp_edges[0]) as usize], src[other(sharp_edges[1]) as usize]);
            mul(add(add(a, b), mul(pv, 4.0)), 1.0 / 6.0)
        } else if on_boundary {
            continue;
        } else {
            // Smooth limit for quads: (n²p + 4Σe + Σd) / (n(n + 5))
            let n = ves.len() as f32;
            let e_sum = ves.iter().fold([0.0; 3], |acc, &e| add(acc, src[other(e) as usize]));
            let d_sum = vfs.iter().fold([0.0; 3], |acc, &f| {
                let b = t.offsets[f as usize];
                let quad = &m.indices[b..b + 4];
                let i = quad.iter().position(|&q| q as usize == v).unwrap_or(0);
                add(acc, src[quad[(i + 2) % 4] as usize])
            });
            mul(add(add(mul(pv, n * n), mul(e_sum, 4.0)), d_sum), 1.0 / (n * (n + 5.0)))
        };
    }
}

/// Refine `levels` times (0 = unchanged) and project onto the limit surface.
pub fn catmull_clark(mesh: &SubdMesh, tags: &Tags, boundary: Boundary, levels: u32) -> SubdMesh {
    let mut m = mesh.clone();
    if m.base_face.len() != m.counts.len() {
        m.base_face = (0..m.counts.len() as u32).collect();
    }
    if levels == 0 {
        return m;
    }
    let mut edge_sharp: HashMap<(u32, u32), f32> =
        tags.creases.iter().filter(|c| c.2 > 0.0).map(|&(a, b, s)| (key(a, b), s)).collect();
    let mut vert_sharp: HashMap<u32, f32> = tags.corners.iter().filter(|c| c.1 > 0.0).map(|&(v, s)| (v, s)).collect();
    for _ in 0..levels {
        let (next, es, vs) = refine(&m, &edge_sharp, &vert_sharp, boundary);
        m = next;
        edge_sharp = es;
        vert_sharp = vs;
    }
    limit_project(&mut m, &edge_sharp, &vert_sharp, boundary);
    m
}

/// Area-weighted smooth vertex normals.
pub fn smooth_normals(points: &[[f32; 3]], counts: &[u32], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut n = vec![[0.0f32; 3]; points.len()];
    let mut o = 0usize;
    for &c in counts {
        let c = c as usize;
        let f = &indices[o..o + c];
        // Newell's method: robust for non-planar polygons
        let mut fnrm = [0.0f32; 3];
        for i in 0..c {
            let a = points[f[i] as usize];
            let b = points[f[(i + 1) % c] as usize];
            fnrm[0] += (a[1] - b[1]) * (a[2] + b[2]);
            fnrm[1] += (a[2] - b[2]) * (a[0] + b[0]);
            fnrm[2] += (a[0] - b[0]) * (a[1] + b[1]);
        }
        for &v in f {
            n[v as usize] = add(n[v as usize], fnrm);
        }
        o += c;
    }
    for v in &mut n {
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if l > 0.0 {
            *v = mul(*v, 1.0 / l);
        }
    }
    n
}
