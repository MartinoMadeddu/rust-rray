//! BasisCurves → Bézier curve segments.

use crate::*;

impl<'s> Ctx<'s> {
    /// UsdGeomBasisCurves → Bézier curve segments (in local or prototype space).
    pub(crate) fn basis_curves(&mut self, prim: &Prim, world: &M4, inh: &Inherit, out: &mut Emit) {
        self.stats.gprims += 1;
        let Some(points) = self.attr(prim, "points").and_then(vec3_array) else { return };
        let counts = self.attr(prim, "curveVertexCounts").and_then(int_array).unwrap_or_default();
        if points.is_empty() || counts.is_empty() {
            return;
        }
        let cubic = self.attr_tok(prim, "type").as_deref() != Some("linear");
        let basis = if !cubic {
            Basis::Linear
        } else {
            match self.attr_tok(prim, "basis").as_deref() {
                Some("bspline") => Basis::Bspline,
                Some("catmullRom") => Basis::CatmullRom,
                _ => Basis::Bezier,
            }
        };
        let wrap = match self.attr_tok(prim, "wrap").as_deref() {
            Some("periodic") => Wrap::Periodic,
            Some("pinned") => Wrap::Pinned,
            _ => Wrap::Nonperiodic,
        };
        let widths = self.attr(prim, "widths").and_then(float_array).unwrap_or_default();
        let normals = self.attr(prim, "normals").and_then(vec3_array).unwrap_or_default();

        let (bake, place) = self.placement(world);
        let nm = normal_matrix(&bake);
        let width_scale = bake.fixed_view::<3, 3>(0, 0).determinant().abs().cbrt() as f32;
        let n_points = points.len();
        let n_curves = counts.len();

        // Per-curve segment tables (needed to resolve "varying" primvars)
        let mut bases = Vec::with_capacity(n_curves);
        let mut segs_per_curve = Vec::with_capacity(n_curves);
        let mut base = 0usize;
        for &c in &counts {
            let c = c.max(0) as usize;
            bases.push(base);
            segs_per_curve.push(crv::segments(c, basis, wrap));
            base += c;
        }
        if base > n_points {
            self.warnings.push(format!("{}: curveVertexCounts exceed points", prim.path()));
            return;
        }
        let varying_total: usize = segs_per_curve
            .iter()
            .map(|s| if wrap == Wrap::Periodic { s.len() } else { s.len() + usize::from(!s.is_empty()) })
            .sum();
        // Interpolation inferred from array length (constant / uniform / vertex / varying)
        #[derive(Clone, Copy, PartialEq)]
        enum Interp {
            Constant,
            Uniform,
            Vertex,
            Varying,
            None,
        }
        let interp_of = |len: usize| {
            if len == 0 {
                Interp::None
            } else if len == n_points {
                Interp::Vertex
            } else if len == n_curves {
                Interp::Uniform
            } else if len == varying_total {
                Interp::Varying
            } else {
                Interp::Constant
            }
        };
        let (wi, ni) = (interp_of(widths.len()), interp_of(normals.len()));

        let mut part = Part::default();
        let mut vary_base = 0usize;
        for (ci, segs) in segs_per_curve.iter().enumerate() {
            let b0 = bases[ci];
            let c = counts[ci].max(0) as usize;
            if c < 2 {
                continue;
            }
            let pts: Vec<V3> = points[b0..b0 + c].iter().map(|p| xf_point(&bake, *p).coords).collect();
            let n_seg = segs.len();
            let value = |interp: Interp, vals_len: usize, s: usize, end: usize, vertex: usize| -> Option<usize> {
                match interp {
                    Interp::None => None,
                    Interp::Constant => Some(0),
                    Interp::Uniform => Some(ci),
                    Interp::Vertex => Some(b0 + vertex),
                    Interp::Varying => {
                        let k = if wrap == Wrap::Periodic { (s + end) % n_seg.max(1) } else { s + end };
                        Some((vary_base + k).min(vals_len.saturating_sub(1)))
                    }
                }
            };
            for (s, sg) in segs.iter().enumerate() {
                let raw = [crv::point(&pts, sg.pts[0]), crv::point(&pts, sg.pts[1]), crv::point(&pts, sg.pts[2]), crv::point(&pts, sg.pts[3])];
                let cp = crv::to_bezier(basis, raw);
                let w = |end: usize, vtx: usize| {
                    value(wi, widths.len(), s, end, vtx).and_then(|i| widths.get(i)).copied().unwrap_or(0.01) * width_scale
                };
                let (w0, w1) = (w(0, sg.ends.0), w(1, sg.ends.1));
                let nrm = |end: usize, vtx: usize| {
                    value(ni, normals.len(), s, end, vtx).and_then(|i| normals.get(i)).map(|n| {
                        let v = xf_normal(&nm, V3::new(n[0], n[1], n[2]));
                        let l = v.norm();
                        if l > 0.0 { v / l } else { v }
                    })
                };
                let (n0, n1) = (nrm(0, sg.ends.0), nrm(1, sg.ends.1));
                let oriented = n0.is_some() && n1.is_some();
                let (n0, n1) = (n0.unwrap_or(V3::z()), n1.unwrap_or(V3::z()));
                let seg = CurveSeg {
                    cp: cp.map(|q| [q.x, q.y, q.z]),
                    width: [w0, w1],
                    normal: [[n0.x, n0.y, n0.z], [n1.x, n1.y, n1.z]],
                    oriented,
                    u: [s as f32 / n_seg as f32, (s + 1) as f32 / n_seg as f32],
                };
                // Split long segments so BVH boxes stay tight
                let k = crv::pieces(&cp, w0.max(w1));
                if k == 1 {
                    part.curves.push(seg);
                } else {
                    for j in 0..k {
                        part.curves.push(seg.split(j as f32 / k as f32, (j + 1) as f32 / k as f32));
                    }
                }
            }
            vary_base += if wrap == Wrap::Periodic { n_seg } else { n_seg + usize::from(n_seg > 0) };
        }
        if part.curves.is_empty() {
            return;
        }
        self.count(part.primitive_count());
        let key = self.surface_key(prim, inh);
        out.batches.push(Batch { key, part, node: self.cur_node, xform: place });
    }
}
