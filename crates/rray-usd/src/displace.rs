//! Displacement and dicing.
//!
//! A material's displacement terminal (MaterialX `displacement`, scalar or
//! vector, or UsdPreviewSurface's `displacement`) is compiled like a surface
//! input and run at each vertex of the mesh as built (after subdivision):
//! scalar along the vertex normal, vector in the (dPdu, dPdv, N) frame, both
//! times `scale`. The displaced points are the mesh: nothing is displaced at
//! hit time, so the BVH needs no padding.
//!
//! Dicing in raster space (`rray:subdivPixels` on the RenderSettings, 0 =
//! off): a subdivision mesh's level is chosen so its faces are about that
//! many pixels across, seen from the dicing camera (`rray:dicingCamera`,
//! else the render camera). Levels are chosen once, at load: an IPR keeps
//! them while the camera moves, until it starts again.

use crate::*;
use crate::mesh::Interp;
use crate::materialx::UsdGraph;
use rray_scene as rs;

/// The most a mesh is subdivided in raster space.
const MAX_RASTER_LEVEL: u32 = 6;

/// A compiled displacement.
pub(crate) struct Displace {
    net: Arc<ShadingNetwork>,
    /// Vector displacement (dPdu, dPdv, N); else scalar along the normal
    vector: bool,
    /// The program's outputs for the amount and the scale (by name: an
    /// input the compiler couldn't read is no output)
    amount: Option<usize>,
    scale: Option<usize>,
}

/// The view meshes are diced for.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Dicing {
    eye: [f64; 3],
    /// Pixels a unit spans at distance one
    scale: f64,
    /// The global override's face size in pixels (`rray:subdivPixels` on the
    /// RenderSettings, above 0), over every prim's own
    pub global: Option<f64>,
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add_scaled(a: &mut [f32; 3], b: [f32; 3], k: f32) {
    a[0] += b[0] * k;
    a[1] += b[1] * k;
    a[2] += b[2] * k;
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn normalized(a: [f32; 3]) -> Option<[f32; 3]> {
    let l = dot(a, a).sqrt();
    (l > 1e-12).then(|| [a[0] / l, a[1] / l, a[2] / l])
}
/// Any unit vector at right angles to `n`.
fn across(n: [f32; 3]) -> [f32; 3] {
    let a = if n[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
    normalized(cross(a, n)).unwrap_or([1.0, 0.0, 0.0])
}

impl std::fmt::Debug for Displace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Displace {{ vector: {} }}", self.vector)
    }
}

impl Displace {
    /// Move `points` (a mesh's, in its own space) by the displacement.
    /// `uvs` as the mesh has them; vertices take the first UV they're used with.
    pub(crate) fn apply(&self, points: &mut [[f32; 3]], counts: &[i64], indices: &[i64], uvs: Option<&(Vec<[f32; 2]>, Interp)>) {
        let n = points.len();
        let normals: Vec<[f32; 3]> = crate::mesh::vertex_normals(points, counts, indices).iter().map(|v| [v.x, v.y, v.z]).collect();
        let mut uv: Vec<Option<[f32; 2]>> = vec![None; n];
        let mut tangent = vec![[0.0f32; 3]; n];
        let mut cursor = 0usize;
        for (f, &c) in counts.iter().enumerate() {
            let c = c.max(0) as usize;
            if cursor + c > indices.len() {
                break;
            }
            let at = |fv: usize| -> Option<[f32; 2]> {
                let (vals, interp) = uvs?;
                match interp {
                    Interp::Vertex => vals.get(indices[fv] as usize),
                    Interp::FaceVarying => vals.get(fv),
                    Interp::Uniform => vals.get(f),
                    Interp::Constant => vals.first(),
                }
                .copied()
            };
            for k in 0..c {
                let v = indices[cursor + k] as usize;
                if v < n && uv[v].is_none() {
                    uv[v] = at(cursor + k);
                }
            }
            // dPdu of the face, from its first triangle, onto its vertices
            if self.vector && c >= 3 {
                let (i0, i1, i2) = (indices[cursor] as usize, indices[cursor + 1] as usize, indices[cursor + 2] as usize);
                if let (Some(t0), Some(t1), Some(t2)) = (at(cursor), at(cursor + 1), at(cursor + 2)) {
                    if i0 < n && i1 < n && i2 < n {
                        let (e1, e2) = (sub(points[i1], points[i0]), sub(points[i2], points[i0]));
                        let (du1, dv1, du2, dv2) = (t1[0] - t0[0], t1[1] - t0[1], t2[0] - t0[0], t2[1] - t0[1]);
                        let det = du1 * dv2 - du2 * dv1;
                        if det.abs() > 1e-12 {
                            let r = 1.0 / det;
                            let t = [(e1[0] * dv2 - e2[0] * dv1) * r, (e1[1] * dv2 - e2[1] * dv1) * r, (e1[2] * dv2 - e2[2] * dv1) * r];
                            for k in 0..c {
                                let v = indices[cursor + k] as usize;
                                if v < n {
                                    add_scaled(&mut tangent[v], t, 1.0);
                                }
                            }
                        }
                    }
                }
            }
            cursor += c;
        }
        let net = &*self.net;
        let none = |_: &str| None;
        let moved: Vec<[f32; 3]> = (0..n)
            .into_par_iter()
            .map(|i| {
                let (p, nn) = (points[i], normals[i]);
                // The frame: dPdu made square to N, dPdv across both
                let t = normalized(sub(tangent[i], {
                    let k = dot(tangent[i], nn);
                    [nn[0] * k, nn[1] * k, nn[2] * k]
                }))
                .unwrap_or_else(|| across(nn));
                let b = cross(nn, t);
                let ctx = rray_shade::Context {
                    uv: uv[i].unwrap_or([0.0, 0.0]),
                    position: p,
                    position_object: p,
                    normal: nn,
                    normal_object: nn,
                    smooth_normal: nn,
                    geometric_normal: nn,
                    tangent: t,
                    bitangent: b,
                    tangent_object: t,
                    bitangent_object: b,
                    dpdu: t,
                    dpdv: b,
                    ..Default::default()
                };
                let outs = net.run_context(&ctx, &none);
                let d = self.amount.and_then(|i| outs.get(i)).copied().unwrap_or([0.0; 4]);
                let s = self.scale.and_then(|i| outs.get(i)).map_or(1.0, |o| o[0]);
                let mut q = p;
                if self.vector {
                    add_scaled(&mut q, t, d[0] * s);
                    add_scaled(&mut q, b, d[1] * s);
                    add_scaled(&mut q, nn, d[2] * s);
                } else {
                    add_scaled(&mut q, nn, d[0] * s);
                }
                q
            })
            .collect();
        points.copy_from_slice(&moved);
    }
}

impl Dicing {
    /// A subdivision level for a mesh of `faces` faces whose points, placed in
    /// the world by `world`, are `points`: its faces about `pixels` across.
    pub(crate) fn level(&self, points: &[[f32; 3]], world: &M4, faces: usize, pixels: f64) -> u32 {
        let (mut lo, mut hi) = ([f64::MAX; 3], [f64::MIN; 3]);
        for p in points {
            let q = xf_point(world, *p);
            for (a, v) in [q.x, q.y, q.z].into_iter().enumerate() {
                lo[a] = lo[a].min(v as f64);
                hi[a] = hi[a].max(v as f64);
            }
        }
        if lo[0] > hi[0] {
            return 0;
        }
        let c = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
        let r = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt() * 0.5;
        let d = ((c[0] - self.eye[0]).powi(2) + (c[1] - self.eye[1]).powi(2) + (c[2] - self.eye[2]).powi(2)).sqrt();
        // The nearest of it; inside it, a quarter of its size away
        let near = (d - r).max(r * 0.25).max(1e-6);
        let across_px = 2.0 * r * self.scale / near;
        let face_px = across_px / (faces.max(1) as f64).sqrt();
        if face_px <= pixels {
            return 0;
        }
        ((face_px / pixels).log2().ceil() as u32).min(MAX_RASTER_LEVEL)
    }
}

impl Ctx<'_> {
    /// The displacement of the material at `mat_path`, compiled once.
    pub(crate) fn displacement(&mut self, mat_path: &str) -> Option<Arc<Displace>> {
        if let Some(d) = self.displacements.get(mat_path) {
            return d.clone();
        }
        let d = self.compile_displacement(mat_path).map(Arc::new);
        self.displacements.insert(mat_path.to_string(), d.clone());
        d
    }

    fn compile_displacement(&mut self, mat_path: &str) -> Option<Displace> {
        let sc = self.scene?;
        let Some(rs::PrimKind::Material(mat)) = rs::Path::new(mat_path).ok().and_then(|p| sc.get(&p)).map(|p| &p.kind) else {
            return None;
        };
        let (path, _) = mat.displacement.as_ref()?;
        let nodes: crate::scene_materials::Nodes = mat.nodes.iter().map(|n| (n.path.as_str(), n)).collect();
        let node = *nodes.get(path.as_str())?;
        let mut g = UsdGraph::default();
        self.graph_node_scene(&mut g, &nodes, node);
        let n = g.graph.nodes.get(node.path.as_str())?;
        let mut bindings = vec![("displacement".to_string(), n.inputs.get("displacement")?.clone())];
        if let Some(s) = n.inputs.get("scale") {
            bindings.push(("scale".to_string(), s.clone()));
        }
        let vector = node.id.contains("vector3");
        let net = self.compile_outputs(&g, &bindings)?;
        let mut warnings = vec![];
        let net = crate::session::resolve_textures(vec![Some(Arc::new(net))], &mut self.displacement_textures, &mut warnings, &mut |_| {})
            .into_iter()
            .next()
            .flatten()?;
        self.warnings.extend(warnings);
        let out = |name: &str| net.program.outputs.iter().position(|(n, _)| n == name);
        let (amount, scale) = (out("displacement"), out("scale"));
        // Nothing to move by (its input unsupported): no displacement
        amount?;
        Some(Displace { net, vector, amount, scale })
    }

    /// The view meshes are diced for, and the global override, found once:
    /// `None` with no view (no camera, none given).
    pub(crate) fn dicing(&mut self, t: f64) -> Option<Dicing> {
        if let Some(d) = self.dicing {
            return d;
        }
        let d = self.find_dicing(t);
        self.dicing = Some(d);
        d
    }

    fn find_dicing(&self, t: f64) -> Option<Dicing> {
        let sc = self.scene?;
        let settings = |p: &rs::Path| match sc.get(p).map(|q| &q.kind) {
            Some(rs::PrimKind::RenderSettings(r)) => Some(r.as_ref().clone()),
            _ => None,
        };
        let r = self
            .render_settings_path
            .as_deref()
            .and_then(|p| rs::Path::new(p).ok())
            .and_then(|p| settings(&p))
            .or_else(|| sc.traverse(&rs::Path::root()).iter().find_map(settings));
        let get = |name: &str| {
            r.as_ref()
                .and_then(|r| r.attributes.iter().find(|(n, _)| n == name).map(|(_, v)| v.clone()))
        };
        let global = match get("rray:subdivPixels") {
            Some(rs::ShaderValue::Float(f)) => Some(f as f64),
            Some(rs::ShaderValue::Int(i)) => Some(i as f64),
            _ => None,
        }
        .filter(|p| *p > 0.0);
        let named = match get("rray:dicingCamera") {
            Some(rs::ShaderValue::String(s) | rs::ShaderValue::Asset(s)) if !s.trim().is_empty() => rs::Path::new(s.trim()).ok(),
            _ => None,
        };
        // No camera named: the view given (a viewer's), else the render camera
        if let (None, Some(v)) = (&named, self.dicing_view) {
            return Some(Dicing { eye: v.eye, scale: v.pixels_per_unit, global });
        }
        let cam = named.or_else(|| r.as_ref().and_then(|r| r.camera.clone())).or_else(|| {
            let cams: Vec<rs::Path> = sc
                .traverse(&rs::Path::root())
                .into_iter()
                .filter(|p| matches!(sc.get(p).map(|q| &q.kind), Some(rs::PrimKind::Camera(_))))
                .collect();
            (cams.len() == 1).then(|| cams[0].clone())
        })?;
        let Some(rs::PrimKind::Camera(c)) = sc.get(&cam).map(|q| &q.kind) else {
            return None;
        };
        let world = self.root * crate::from_scene::m4_from(&sc.world_xform_at(&cam, t));
        let eye = xf_point(&world, [0.0; 3]);
        let width = r.as_ref().and_then(|r| r.resolution).map_or(1920.0, |res| res[0] as f64);
        let focal = c.focal_length.at(t).unwrap_or(50.0) as f64;
        let scale = width * focal / c.horizontal_aperture.max(1e-6);
        Some(Dicing { eye: [eye.x as f64, eye.y as f64, eye.z as f64], scale, global })
    }
}
