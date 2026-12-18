//! BasisCurves → native-basis curve vertices (converted to Bézier only at intersection time).

use crate::*;

impl<'s> Ctx<'s> {
    /// Everything after reading a BasisCurves prim (shared by both import paths).
    pub(crate) fn emit_curves(&mut self, input: CurveInput, world: &M4, inh: &Inherit, out: &mut Emit, t_read: Instant) {
        let CurveInput { points, counts, curve_type, basis, wrap, widths, normals, st, label, key, motion } = input;
        let cubic = curve_type.as_deref() != Some("linear");
        let basis = if !cubic {
            Basis::Linear
        } else {
            match basis.as_deref() {
                Some("bspline") => Basis::Bspline,
                Some("catmullRom") => Basis::CatmullRom,
                _ => Basis::Bezier,
            }
        };
        let wrap = match wrap.as_deref() {
            Some("periodic") => Wrap::Periodic,
            Some("pinned") => Wrap::Pinned,
            _ => Wrap::Nonperiodic,
        };

        let n_points = points.len();
        let n_curves = counts.len();
        let total: usize = counts.iter().map(|&c| c.max(0) as usize).sum();
        if total > n_points {
            self.warnings.push(format!("{label}: curveVertexCounts exceed points"));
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

        self.t_curve_read += t_read.elapsed();
        let t_fill = Instant::now();
        // ---- Layout (sequential, O(curves)): where each curve's vertices go ----
        // Only this pass and the attribute reads above need the stage's thread; the
        // per-vertex work below runs in parallel.
        struct Lay {
            ci: usize,
            b0: usize,
            c: usize,
            vary: usize,
            nvary: usize,
            out: usize,
            n_out: usize,
            nseg: u32,
        }
        let pinned = wrap == Wrap::Pinned && matches!(basis, Basis::Bspline | Basis::CatmullRom);
        let periodic_extra = |c: usize| match basis {
            Basis::Bspline | Basis::CatmullRom => 3.min(c),
            _ => 1,
        };
        let any_varying = wr == Rate::Varying || nr == Rate::Varying || st_rate == Rate::Varying;
        let mut lays: Vec<Lay> = Vec::with_capacity(n_curves);
        let (mut base, mut vary_base, mut out_len) = (0usize, 0usize, 0usize);
        for (ci, &c) in counts.iter().enumerate() {
            let c = c.max(0) as usize;
            let (b0, vary) = (base, vary_base);
            base += c;
            // Varying arrays are laid out with the *authored* curve's segment count
            let nvary = if any_varying { varying_per_curve(c) } else { 0 };
            vary_base += nvary;
            if c < 2 {
                continue;
            }
            let extra = if pinned {
                2
            } else if wrap == Wrap::Periodic {
                periodic_extra(c)
            } else {
                0
            };
            let n_out = c + extra;
            let nseg = match (basis, wrap) {
                (Basis::Bezier, Wrap::Periodic) => (c / 3) as u32,
                _ => basis.segment_count(n_out as u32),
            };
            if nseg == 0 {
                continue;
            }
            lays.push(Lay { ci, b0, c, vary, nvary, out: out_len, n_out, nseg });
            out_len += n_out;
        }
        if lays.is_empty() {
            return;
        }

        // ---- Fill (parallel over groups of curves, each writing its own slice) ----
        let mut verts = vec![[0.0f32; 4]; out_len];
        let mut key_verts: Vec<Vec<[f32; 4]>> = Vec::new();
        let mut nrms: Vec<[f32; 3]> = if oriented { vec![[0.0; 3]; out_len] } else { Vec::new() };
        let mut stv: Vec<[f32; 2]> = if st_per_vertex { vec![[0.0; 2]; out_len] } else { Vec::new() };
        {
            let (widths, normals, st_vals, bake, nm) = (&widths, &normals, &st_vals, &bake, &nm);
            // `points`: the frame's (or shutter open's), or a later motion key's;
            // `full`: normals and st written too (not for motion keys)
            let fill = |l: &Lay, v: &mut [[f32; 4]], n: &mut [[f32; 3]], s: &mut [[f32; 2]], points: &[[f32; 3]], full: bool| {
                let (oriented, st_per_vertex) = (oriented && full, st_per_vertex && full);
                let (b0, c) = (l.b0, l.c);
                // Map a vertex to its varying (per segment end) value
                let vary_index = |i: usize| {
                    let nv = l.nvary.max(1);
                    let k = if c > 1 { (i * (nv - 1) + (c - 1) / 2) / (c - 1) } else { 0 };
                    l.vary + k.min(nv - 1)
                };
                let radius = |i: usize| -> f32 {
                    let w = match wr {
                        Rate::None => 0.01,
                        Rate::Constant => widths[0],
                        Rate::Uniform => widths[l.ci],
                        Rate::Vertex => widths[b0 + i],
                        Rate::Varying => widths.get(vary_index(i)).copied().unwrap_or(0.01),
                    };
                    w * radius_scale
                };
                let normal = |i: usize| -> [f32; 3] {
                    let nn = match nr {
                        Rate::None => return [0.0; 3],
                        Rate::Constant => normals[0],
                        Rate::Uniform => normals[l.ci],
                        Rate::Vertex => normals[b0 + i],
                        Rate::Varying => normals.get(vary_index(i)).copied().unwrap_or([0.0, 0.0, 1.0]),
                    };
                    let q = xf_normal(nm, V3::new(nn[0], nn[1], nn[2]));
                    let len = q.norm();
                    if len > 0.0 { [q.x / len, q.y / len, q.z / len] } else { [0.0, 0.0, 1.0] }
                };
                let st_at = |i: usize| -> [f32; 2] {
                    match st_rate {
                        Rate::Vertex => st_vals[b0 + i],
                        Rate::Varying => st_vals.get(vary_index(i)).copied().unwrap_or([0.0; 2]),
                        _ => [0.0; 2],
                    }
                };
                let pos = |i: usize| xf_point(bake, points[b0 + i]).coords;
                let mut k = 0usize;
                let mut put = |p: V3, r: f32, nn: [f32; 3], st: [f32; 2]| {
                    v[k] = [p.x, p.y, p.z, r];
                    if oriented {
                        n[k] = nn;
                    }
                    if st_per_vertex {
                        s[k] = st;
                    }
                    k += 1;
                };
                // Pinned: phantom P[-1] = 2·P[0] − P[1] (st extrapolated the same way)
                if pinned {
                    let (s0, s1) = (st_at(0), st_at(1));
                    put(pos(0) * 2.0 - pos(1), radius(0), normal(0), [2.0 * s0[0] - s1[0], 2.0 * s0[1] - s1[1]]);
                }
                for i in 0..c {
                    put(pos(i), radius(i), normal(i), st_at(i));
                }
                if pinned {
                    let (s0, s1) = (st_at(c - 1), st_at(c - 2));
                    put(pos(c - 1) * 2.0 - pos(c - 2), radius(c - 1), normal(c - 1), [2.0 * s0[0] - s1[0], 2.0 * s0[1] - s1[1]]);
                }
                // Periodic: repeat leading vertices so the last windows wrap around
                if wrap == Wrap::Periodic {
                    for i in 0..periodic_extra(c) {
                        put(pos(i), radius(i), normal(i), st_at(i));
                    }
                }
            };
            // Split the outputs into disjoint slices, one per group of curves
            const GROUP: usize = 2048;
            let mut tasks = Vec::with_capacity(lays.len() / GROUP + 1);
            let (mut vrest, mut nrest, mut srest) = (&mut verts[..], &mut nrms[..], &mut stv[..]);
            for group in lays.chunks(GROUP) {
                let len: usize = group.iter().map(|l| l.n_out).sum();
                let (gv, rest) = std::mem::take(&mut vrest).split_at_mut(len);
                vrest = rest;
                let (gn, rest) = std::mem::take(&mut nrest).split_at_mut(if oriented { len } else { 0 });
                nrest = rest;
                let (gs, rest) = std::mem::take(&mut srest).split_at_mut(if st_per_vertex { len } else { 0 });
                srest = rest;
                tasks.push((group, gv, gn, gs));
            }
            tasks.into_par_iter().for_each(|(group, gv, gn, gs)| {
                let mut k = 0usize;
                for l in group {
                    let e = k + l.n_out;
                    let ns = if oriented { &mut gn[k..e] } else { &mut gn[..0] };
                    let ss = if st_per_vertex { &mut gs[k..e] } else { &mut gs[..0] };
                    fill(l, &mut gv[k..e], ns, ss, &points, true);
                    k = e;
                }
            });
            // Deforming (motion blur): the vertices again at each later key, the
            // radii, normals and st as at the first
            if let Some((_, keys)) = &motion {
                key_verts = keys
                    .iter()
                    .map(|kp| {
                        let mut kv = vec![[0.0f32; 4]; out_len];
                        let mut tasks = Vec::with_capacity(lays.len() / GROUP + 1);
                        let mut vrest = &mut kv[..];
                        for group in lays.chunks(GROUP) {
                            let len: usize = group.iter().map(|l| l.n_out).sum();
                            let (gv, rest) = std::mem::take(&mut vrest).split_at_mut(len);
                            vrest = rest;
                            tasks.push((group, gv));
                        }
                        tasks.into_par_iter().for_each(|(group, gv)| {
                            let mut k = 0usize;
                            for l in group {
                                let e = k + l.n_out;
                                fill(l, &mut gv[k..e], &mut [], &mut [], kp, false);
                                k = e;
                            }
                        });
                        kv
                    })
                    .collect();
            }
        }
        let mut part = Part { curve_basis: basis, shadow_opaque: inh.opaque, hair: inh.hair, ..Part::default() };
        part.curves = lays.iter().map(|l| [l.out as u32, l.nseg]).collect();
        let st_curve: Vec<[f32; 2]> = if st_per_curve {
            lays.iter().map(|l| if st_rate == Rate::Uniform { st_vals[l.ci] } else { st_vals[0] }).collect()
        } else {
            Vec::new()
        };
        let st_vertex = stv;
        part.curve_verts = verts;
        part.curve_normals = nrms;
        if let Some((times, keys)) = motion.filter(|_| !key_verts.is_empty()) {
            part.motion = Some(rray_render::geom::PartMotion {
                positions: vec![Vec::new(); keys.len()],
                times,
                normals: Vec::new(),
                curve_verts: key_verts,
            });
        }
        self.t_curve_fill += t_fill.elapsed();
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
        out.batches.push(Batch { key, part: PartSrc::Ready(part), node: self.cur_node, xform: place, motion: place.and(self.cur_motion.clone()) });
    }
}

/// UV-set names curves look up, in order.
pub(crate) const CURVE_ST_NAMES: [&str; 6] = ["st", "st0", "uv", "UVMap", "map1", "st_0"];

/// A BasisCurves prim as read from USD or the scene layer, before
/// [`Ctx::emit_curves`].
pub(crate) struct CurveInput {
    pub points: Vec<[f32; 3]>,
    pub counts: Vec<i64>,
    pub curve_type: Option<String>,
    pub basis: Option<String>,
    pub wrap: Option<String>,
    pub widths: Vec<f32>,
    pub normals: Vec<[f32; 3]>,
    /// UVs with their authored interpolation token
    pub st: Option<(Vec<[f32; 2]>, Option<String>)>,
    /// Prim path, for messages
    pub label: String,
    pub key: Option<String>,
    /// Deforming during the shutter (motion blur): normalized key times
    /// starting with 0 (`points` are the first), and the points at each later
    /// key, as meshes have them (`Ctx::point_keys`)
    pub motion: Option<(Vec<f32>, Vec<Vec<[f32; 3]>>)>,
}
