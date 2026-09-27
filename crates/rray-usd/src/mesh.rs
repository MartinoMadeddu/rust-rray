//! Meshes: triangulation, normals / UV primvars of any interpolation, GeomSubsets.

use crate::*;

#[derive(Clone, Copy)]
pub(crate) enum Interp {
    Vertex,
    FaceVarying,
    Uniform,
    Constant,
}

impl<'s> Ctx<'s> {
    // ----- geometry --------------------------------------------------------

    pub(crate) fn mesh(&mut self, prim: &Prim, world: &M4, inh: &Inherit, out: &mut Emit) {
        self.stats.meshes += 1;
        let Some(points) = self.attr(prim, "points").and_then(vec3_array) else { return };
        let counts = self.attr(prim, "faceVertexCounts").and_then(int_array).unwrap_or_default();
        let indices = self.attr(prim, "faceVertexIndices").and_then(int_array).unwrap_or_default();
        if points.is_empty() || indices.is_empty() || counts.is_empty() {
            return;
        }
        let holes: HashSet<usize> = self
            .attr(prim, "holeIndices")
            .and_then(int_array)
            .unwrap_or_default()
            .into_iter()
            .map(|i| i as usize)
            .collect();
        let left_handed = self.attr_tok(prim, "orientation").as_deref() == Some("leftHanded");

        // Normals: authored (any interpolation) or computed smooth for subdiv meshes
        let authored = self.normals(prim, points.len(), indices.len(), counts.len());
        let uvs = self.texcoords(prim, points.len(), indices.len(), counts.len());
        let scheme = self.attr_tok(prim, "subdivisionScheme").unwrap_or_else(|| "catmullClark".into());
        let computed = (authored.is_none() && scheme != "none")
            .then(|| vertex_normals(&points, &counts, &indices));

        // Per-face materials via GeomSubsets
        let base_key = self.surface_key(prim, inh);
        let subsets = self.subsets(prim);
        let mut face_bucket: HashMap<usize, usize> = HashMap::new();
        for (bi, (faces, _)) in subsets.iter().enumerate() {
            for &f in faces {
                face_bucket.insert(f, bi);
            }
        }
        // One indexed part per material bucket; vertices shared unless attributes differ
        let with_n = authored.is_some() || computed.is_some();
        let with_uv = uvs.is_some();
        let mut builders: Vec<PartBuilder> = (0..=subsets.len()).map(|_| PartBuilder::new(with_n, with_uv)).collect();
        let base_bucket = subsets.len();

        let (bake, place) = self.placement(world);
        let wp: Vec<P3> = points.iter().map(|p| xf_point(&bake, *p)).collect();
        let nm = normal_matrix(&bake);

        let mut cursor = 0usize;
        for (f, &c) in counts.iter().enumerate() {
            let c = c.max(0) as usize;
            if cursor + c > indices.len() {
                break;
            }
            if c >= 3 && !holes.contains(&f) {
                let bucket = face_bucket.get(&f).copied().unwrap_or(base_bucket);
                for k in 1..c - 1 {
                    let (f0, f1, f2) = if left_handed {
                        (cursor, cursor + k + 1, cursor + k)
                    } else {
                        (cursor, cursor + k, cursor + k + 1)
                    };
                    let vi = |fv: usize| indices[fv] as usize;
                    if [f0, f1, f2].iter().any(|&fv| vi(fv) >= wp.len()) {
                        continue;
                    }
                    let normal_at = |fv: usize| -> Option<V3> {
                        let n = match &authored {
                            Some((ns, Interp::Vertex)) => ns.get(vi(fv)),
                            Some((ns, Interp::FaceVarying)) => ns.get(fv),
                            Some((ns, Interp::Uniform)) => ns.get(f),
                            Some((ns, Interp::Constant)) => ns.first(),
                            None => return computed.as_ref().and_then(|c| c.get(vi(fv))).map(|n| xf_normal(&nm, *n)),
                        }?;
                        Some(xf_normal(&nm, V3::new(n[0], n[1], n[2])))
                    };
                    let uv_at = |fv: usize| -> Option<[f32; 2]> {
                        match &uvs {
                            Some((t, Interp::Vertex)) => t.get(vi(fv)).copied(),
                            Some((t, Interp::FaceVarying)) => t.get(fv).copied(),
                            Some((t, Interp::Uniform)) => t.get(f).copied(),
                            Some((t, Interp::Constant)) => t.first().copied(),
                            None => None,
                        }
                    };
                    let b = &mut builders[bucket];
                    let tri = [f0, f1, f2].map(|fv| {
                        let p = wp[vi(fv)];
                        let n = normal_at(fv).map_or([0.0; 3], |n| {
                            let len = n.norm();
                            if len > 0.0 { [n.x / len, n.y / len, n.z / len] } else { [0.0; 3] }
                        });
                        b.vertex([p.x, p.y, p.z], n, uv_at(fv).unwrap_or([0.0; 2]))
                    });
                    b.triangle(tri);
                }
            }
            cursor += c;
        }

        for (i, b) in builders.into_iter().enumerate() {
            let part = b.finish();
            if part.is_empty() {
                continue;
            }
            self.count(part.primitive_count());
            let key = if i == base_bucket { base_key.clone() } else { Some(subsets[i].1.clone()) };
            out.batches.push(Batch { key, part, node: self.cur_node, xform: place });
        }
    }

    pub(crate) fn normals(&self, prim: &Prim, n_points: usize, n_fv: usize, n_faces: usize) -> Option<(Vec<[f32; 3]>, Interp)> {
        for name in ["primvars:normals", "normals"] {
            let Some(mut vals) = self.attr(prim, name).and_then(vec3_array) else { continue };
            if let Some(idx) = self.attr(prim, &format!("{name}:indices")).and_then(int_array) {
                vals = idx.iter().filter_map(|&i| vals.get(i as usize).copied()).collect();
            }
            let meta = prim
                .attribute(name)
                .get_metadata::<Value>("interpolation")
                .ok()
                .flatten()
                .and_then(|v| tok(&v));
            // Trust the metadata when the counts agree, otherwise infer from length
            let by_len = |len: usize| {
                if len == n_fv {
                    Some(Interp::FaceVarying)
                } else if len == n_points {
                    Some(Interp::Vertex)
                } else if len == n_faces {
                    Some(Interp::Uniform)
                } else if len == 1 {
                    Some(Interp::Constant)
                } else {
                    None
                }
            };
            let interp = match meta.as_deref() {
                Some("faceVarying") if vals.len() >= n_fv => Some(Interp::FaceVarying),
                Some("vertex" | "varying") if vals.len() >= n_points => Some(Interp::Vertex),
                Some("uniform") if vals.len() >= n_faces => Some(Interp::Uniform),
                Some("constant") if !vals.is_empty() => Some(Interp::Constant),
                _ => by_len(vals.len()),
            };
            if let Some(i) = interp {
                return Some((vals, i));
            }
        }
        None
    }

    /// Primary texture coordinates (`primvars:st` and common aliases), any interpolation.
    pub(crate) fn texcoords(&self, prim: &Prim, n_points: usize, n_fv: usize, n_faces: usize) -> Option<(Vec<[f32; 2]>, Interp)> {
        for name in ["primvars:st", "primvars:st0", "primvars:UVMap", "primvars:uv", "primvars:map1", "primvars:st_0"] {
            let Some(mut vals) = self.attr(prim, name).and_then(vec2_array) else { continue };
            if let Some(idx) = self.attr(prim, &format!("{name}:indices")).and_then(int_array) {
                vals = idx.iter().filter_map(|&i| vals.get(i as usize).copied()).collect();
            }
            let meta = prim
                .attribute(name)
                .get_metadata::<Value>("interpolation")
                .ok()
                .flatten()
                .and_then(|v| tok(&v));
            let n = vals.len();
            let interp = match meta.as_deref() {
                Some("faceVarying") if n >= n_fv => Some(Interp::FaceVarying),
                Some("vertex" | "varying") if n >= n_points => Some(Interp::Vertex),
                Some("uniform") if n >= n_faces => Some(Interp::Uniform),
                Some("constant") if n > 0 => Some(Interp::Constant),
                _ if n == n_fv => Some(Interp::FaceVarying),
                _ if n == n_points => Some(Interp::Vertex),
                _ if n == n_faces => Some(Interp::Uniform),
                _ => None,
            };
            if let Some(i) = interp {
                return Some((vals, i));
            }
        }
        None
    }

    pub(crate) fn subsets(&mut self, prim: &Prim) -> Vec<(Vec<usize>, String)> {
        let mut out = Vec::new();
        for c in prim.children().unwrap_or_default() {
            let ty = c.type_name().ok().flatten().map(|t| t.as_str().to_string()).unwrap_or_default();
            if ty != "GeomSubset" {
                continue;
            }
            if self.attr_tok(&c, "elementType").map_or(false, |e| e != "face") {
                continue;
            }
            let Some(mat) = binding(&c) else { continue };
            let faces: Vec<usize> = self
                .attr(&c, "indices")
                .and_then(int_array)
                .unwrap_or_default()
                .into_iter()
                .map(|i| i as usize)
                .collect();
            if faces.is_empty() {
                continue;
            }
            let key = self.material_key(&mat);
            out.push((faces, key));
        }
        out
    }
}

pub(crate) fn vertex_normals(points: &[[f32; 3]], counts: &[i64], indices: &[i64]) -> Vec<V3> {
    let p = |i: i64| {
        let q = points[i as usize];
        V3::new(q[0], q[1], q[2])
    };
    let mut acc = vec![V3::zeros(); points.len()];
    let mut cursor = 0usize;
    for &c in counts {
        let c = c.max(0) as usize;
        if cursor + c > indices.len() {
            break;
        }
        for k in 1..c.saturating_sub(1) {
            let (i0, i1, i2) = (indices[cursor], indices[cursor + k], indices[cursor + k + 1]);
            if [i0, i1, i2].iter().any(|&i| i < 0 || i as usize >= points.len()) {
                continue;
            }
            let n = (p(i1) - p(i0)).cross(&(p(i2) - p(i0))); // area-weighted
            for i in [i0, i1, i2] {
                acc[i as usize] += n;
            }
        }
        cursor += c;
    }
    acc.into_iter().map(|n| if n.norm() > 0.0 { n.normalize() } else { V3::y() }).collect()
}
