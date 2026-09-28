//! BasisCurves → native-basis curve vertices (converted to Bézier only at intersection time).

use crate::*;

impl<'s> Ctx<'s> {
    /// UsdGeomBasisCurves → native-basis control vertices (MoonRay/Embree layout).
    ///
    /// Vertices are stored once as `[x, y, z, radius]`; pinned phantom points and
    /// periodic wrap-around vertices are written out so every segment is a window
    /// of consecutive vertices. Nothing is converted or split here.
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
        // Texture coordinates: primvars:st (or a common alias), optionally indexed
        let st = ["primvars:st", "primvars:st0", "primvars:uv", "primvars:UVMap", "primvars:map1", "primvars:st_0"]
            .iter()
            .find_map(|&name| {
                let mut vals = self.attr(prim, name).and_then(vec2_array)?;
                if let Some(idx) = self.attr(prim, &format!("{name}:indices")).and_then(int_array) {
                    vals = idx.iter().filter_map(|&i| vals.get(i as usize).copied()).collect();
                }
                let interp = prim.attribute(name).get_metadata::<Value>("interpolation").ok().flatten().and_then(|v| tok(&v));
                Some((vals, interp))
            });

        let n_points = points.len();
        let n_curves = counts.len();
        let total: usize = counts.iter().map(|&c| c.max(0) as usize).sum();
        if total > n_points {
            self.warnings.push(format!("{}: curveVertexCounts exceed points", prim.path()));
            return;
        }
        // Width / normal interpolation, inferred from array length
        #[derive(Clone, Copy, PartialEq)]
        enum Rate {
            None,
            Constant,
            Uniform,
            Vertex,
            /// One value per segment end, spread over the curve's vertices
            Varying,
        }
        let rate_of = |len: usize| match len {
            0 => Rate::None,
            l if l == n_points => Rate::Vertex,
            l if l == n_curves => Rate::Uniform,
            1 => Rate::Constant,
            _ => Rate::Varying,
        };
        let (wr, nr) = (rate_of(widths.len()), rate_of(normals.len()));
        // st rate: authored interpolation, else inferred from the array length
        let (st_vals, st_rate) = match st {
            None => (Vec::new(), Rate::None),
            Some((vals, interp)) => {
                let rate = match interp.as_deref() {
                    Some("constant") => Rate::Constant,
                    Some("uniform") => Rate::Uniform,
                    Some("vertex") => Rate::Vertex,
                    Some("varying" | "faceVarying") => Rate::Varying,
                    _ => rate_of(vals.len()),
                };
                // Arrays too short for their rate are ignored rather than read out of bounds
                let ok = match rate {
                    Rate::Constant => !vals.is_empty(),
                    Rate::Uniform => vals.len() >= n_curves,
                    Rate::Vertex => vals.len() >= n_points,
                    Rate::Varying => !vals.is_empty(),
                    Rate::None => false,
                };
                if ok { (vals, rate) } else { (Vec::new(), Rate::None) }
            }
        };
        let st_per_vertex = matches!(st_rate, Rate::Vertex | Rate::Varying);
        let st_per_curve = matches!(st_rate, Rate::Constant | Rate::Uniform);
        let mut st_vertex: Vec<[f32; 2]> = Vec::new();
        let mut st_curve: Vec<[f32; 2]> = Vec::new();
        // Segments of an authored curve with `c` vertices (UsdGeomBasisCurves rules)
        let authored_segments = move |c: usize| -> usize {
            match (basis, wrap) {
                (Basis::Bspline | Basis::CatmullRom, Wrap::Pinned) => c.saturating_sub(1),
                (Basis::Bspline | Basis::CatmullRom, Wrap::Periodic) => c,
                (Basis::Bezier, Wrap::Periodic) => c / 3,
                (Basis::Linear, Wrap::Periodic) => c,
                _ => basis.segment_count(c as u32) as usize,
            }
        };
        let varying_per_curve = |c: usize| {
            let segs = authored_segments(c);
            if wrap == Wrap::Periodic { segs.max(1) } else { segs + 1 }
        };

        let (bake, place) = self.placement(world);
        let nm = normal_matrix(&bake);
        let radius_scale = 0.5 * bake.fixed_view::<3, 3>(0, 0).determinant().abs().cbrt() as f32;
        let oriented = nr != Rate::None;

        let mut part = Part { curve_basis: basis, ..Part::default() };
        part.curve_verts.reserve(total + 2 * n_curves);
        if oriented {
            part.curve_normals.reserve(total + 2 * n_curves);
        }
        let (mut base, mut vary_base) = (0usize, 0usize);
        for (ci, &c) in counts.iter().enumerate() {
            let c = c.max(0) as usize;
            let (b0, curve_vary) = (base, vary_base);
            base += c;
            // Varying arrays are laid out with the *authored* curve's segment count
            let any_varying = wr == Rate::Varying || nr == Rate::Varying || st_rate == Rate::Varying;
            vary_base += if any_varying { varying_per_curve(c) } else { 0 };
            if c < 2 {
                continue;
            }
            let radius = |i: usize| -> f32 {
                let w = match wr {
                    Rate::None => 0.01,
                    Rate::Constant => widths[0],
                    Rate::Uniform => widths[ci],
                    Rate::Vertex => widths[b0 + i],
                    Rate::Varying => {
                        let nv = varying_per_curve(c);
                        let k = if c > 1 { (i * (nv - 1) + (c - 1) / 2) / (c - 1) } else { 0 };
                        widths.get(curve_vary + k.min(nv - 1)).copied().unwrap_or(0.01)
                    }
                };
                w * radius_scale
            };
            let normal = |i: usize| -> [f32; 3] {
                let n = match nr {
                    Rate::None => return [0.0; 3],
                    Rate::Constant => normals[0],
                    Rate::Uniform => normals[ci],
                    Rate::Vertex => normals[b0 + i],
                    Rate::Varying => {
                        let nv = varying_per_curve(c);
                        let k = if c > 1 { (i * (nv - 1) + (c - 1) / 2) / (c - 1) } else { 0 };
                        normals.get(curve_vary + k.min(nv - 1)).copied().unwrap_or([0.0, 0.0, 1.0])
                    }
                };
                let v = xf_normal(&nm, V3::new(n[0], n[1], n[2]));
                let l = v.norm();
                if l > 0.0 { [v.x / l, v.y / l, v.z / l] } else { [0.0, 0.0, 1.0] }
            };
            let st_at = |i: usize| -> [f32; 2] {
                match st_rate {
                    Rate::Vertex => st_vals[b0 + i],
                    Rate::Varying => {
                        let nv = varying_per_curve(c);
                        let k = if c > 1 { (i * (nv - 1) + (c - 1) / 2) / (c - 1) } else { 0 };
                        st_vals.get(curve_vary + k.min(nv - 1)).copied().unwrap_or([0.0; 2])
                    }
                    _ => [0.0; 2],
                }
            };
            // Phantom points extrapolate st the same way as positions
            let st_phantom = |a: usize, b: usize| {
                let (p, q) = (st_at(a), st_at(b));
                [2.0 * p[0] - q[0], 2.0 * p[1] - q[1]]
            };
            let pos = |i: usize| xf_point(&bake, points[b0 + i]).coords;
            let vstart = part.curve_verts.len() as u32;
            let push = |part: &mut Part, stv: &mut Vec<[f32; 2]>, p: V3, r: f32, n: [f32; 3], st: [f32; 2]| {
                part.curve_verts.push([p.x, p.y, p.z, r]);
                if oriented {
                    part.curve_normals.push(n);
                }
                if st_per_vertex {
                    stv.push(st);
                }
            };
            let pinned = wrap == Wrap::Pinned && matches!(basis, Basis::Bspline | Basis::CatmullRom);
            // Pinned: phantom P[-1] = 2·P[0] − P[1]
            if pinned {
                push(&mut part, &mut st_vertex, pos(0) * 2.0 - pos(1), radius(0), normal(0), st_phantom(0, 1));
            }
            for i in 0..c {
                push(&mut part, &mut st_vertex, pos(i), radius(i), normal(i), st_at(i));
            }
            if pinned {
                push(&mut part, &mut st_vertex, pos(c - 1) * 2.0 - pos(c - 2), radius(c - 1), normal(c - 1), st_phantom(c - 1, c - 2));
            }
            // Periodic: repeat leading vertices so the last windows wrap around
            if wrap == Wrap::Periodic {
                let extra = match basis {
                    Basis::Bspline | Basis::CatmullRom => 3.min(c),
                    _ => 1,
                };
                for i in 0..extra {
                    push(&mut part, &mut st_vertex, pos(i), radius(i), normal(i), st_at(i));
                }
            }
            let expanded = part.curve_verts.len() as u32 - vstart;
            let nseg = match (basis, wrap) {
                (Basis::Bezier, Wrap::Periodic) => (c / 3) as u32,
                _ => basis.segment_count(expanded),
            };
            if nseg > 0 {
                part.curves.push([vstart, nseg]);
                if st_per_curve {
                    st_curve.push(if st_rate == Rate::Uniform { st_vals[ci] } else { st_vals[0] });
                }
            }
        }
        if part.curves.is_empty() {
            return;
        }
        part.curve_st = if st_per_vertex {
            CurveSt::PerVertex(st_vertex)
        } else if st_per_curve {
            CurveSt::PerCurve(st_curve)
        } else {
            CurveSt::None
        };
        part.curve_verts.shrink_to_fit();
        part.curve_normals.shrink_to_fit();
        self.stats.curve_prims += 1;
        self.stats.curve_segments += part.curve_segments();
        self.count(part.primitive_count());
        let key = self.surface_key(prim, inh);
        out.batches.push(Batch { key, part, node: self.cur_node, xform: place });
    }
}
