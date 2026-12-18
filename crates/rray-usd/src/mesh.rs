//! Meshes: triangulation, normals / UV primvars of any interpolation, GeomSubsets.

use crate::*;

use rray_render::geom::subdiv::{catmull_clark, Boundary, SubdMesh, Tags};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Interp {
    Vertex,
    FaceVarying,
    Uniform,
    Constant,
}

impl<'s> Ctx<'s> {
   /// Everything after reading a mesh (shared by the USD and scene-layer paths):
    /// subdivision choice, placement, triangle budget, and queueing for the
    /// parallel build.
    pub(crate) fn emit_mesh(&mut self, m: MeshInput, world: &M4, inh: &Inherit, out: &mut Emit) {
        // Subdivision surfaces: uniform Catmull-Clark + limit projection, at a level chosen
        // per mesh (only an *authored* catmullClark / loop scheme: see `mesh_job`)
        let tagged = matches!(m.scheme.as_deref(), Some("catmullClark" | "loop"));
        let level = match (tagged, m.raster_level) {
            (false, _) => 0,
            (true, Some(l)) if self.subdiv_max > 0 => l,
            (true, _) => self.subd_level(m.authored_level, m.counts.len()),
        };
        let displace = m.displace.clone();
        let (bake, place) = self.placement(world);
        let (base_key, subset_keys): (Option<String>, Vec<String>) = (m.base_key.clone(), m.subsets.iter().map(|s| s.1.clone()).collect());
        let job_data = mesh_job(m, level, bake, inh.opaque);
        let (counts, subdivide) = (&job_data.counts, job_data.subdiv.is_some());

        // Triangle budget from the output size (subdivision quadruples quads per level)
        let tris: usize = if subdivide {
            counts.iter().map(|&c| c.max(0) as usize).sum::<usize>() * 2 * 4usize.pow(level.saturating_sub(1))
        } else {
            counts.iter().map(|&c| (c.max(0) as usize).saturating_sub(2)).sum()
        };
        self.count(tris);
        // Live edits: how to build this mesh again (only plain prims)
        if self.keep_live && self.proto_depth == 0 {
            self.live_meshes.push((self.next_mesh_job, self.cur_node, level, inh.opaque, displace));
        }

        // The heavy work (subdivision, normals, triangulation, part building) runs later,
        // in parallel with other meshes; batches hold placeholders until then
        let job = self.next_mesh_job;
        self.next_mesh_job += 1;
        let base_bucket = subset_keys.len();
        for i in 0..=base_bucket {
            let key = if i == base_bucket { base_key.clone() } else { Some(subset_keys[i].clone()) };
            out.batches.push(Batch { key, part: PartSrc::Pending { job, bucket: i as u32 }, node: self.cur_node, xform: place, motion: place.and(self.cur_motion.clone()) });
        }
        self.queue_mesh(job, job_data);
    }

    /// Queue a mesh for parallel building; flush when enough raw data is waiting
    /// (bounds the memory held by queued meshes).
    fn queue_mesh(&mut self, job: u32, data: MeshJob) {
        self.mesh_queue_bytes += data.bytes();
        self.mesh_queue.push((job, data));
        if self.mesh_queue_bytes > MESH_QUEUE_BYTES {
            self.flush_meshes(true);
        }
    }

    /// Build every queued mesh in parallel and keep the parts for resolution.
    /// `in_walk`: called during the walk (its time is then part of `t_mesh`).
    pub(crate) fn flush_meshes(&mut self, in_walk: bool) {
        if self.mesh_queue.is_empty() {
            return;
        }
        let t = Instant::now();
        let jobs = std::mem::take(&mut self.mesh_queue);
        self.mesh_queue_bytes = 0;
        let built: Vec<(u32, BuiltMesh)> = jobs.into_par_iter().map(|(id, job)| (id, build_mesh(job))).collect();
        for (id, b) in built {
            if let Some((level, faces)) = b.subdivided {
                self.stats.subdivided += 1;
                self.stats.subdiv_levels[level.min(6) as usize] += 1;
                self.stats.subdiv_faces += faces;
            }
            let i = id as usize;
            if self.mesh_parts.len() <= i {
                self.mesh_parts.resize_with(i + 1, || None);
            }
            self.mesh_parts[i] = Some(b.parts);
        }
        let dt = t.elapsed();
        self.t_mesh_build += dt;
        if in_walk {
            self.t_mesh_build_in_walk += dt;
        }
    }

    /// The finished part behind a batch's placeholder (empty if it produced nothing).
    pub(crate) fn resolve_part(&mut self, src: PartSrc) -> Part {
        match src {
            PartSrc::Ready(p) => p,
            PartSrc::Pending { job, bucket } => self
                .mesh_parts
                .get_mut(job as usize)
                .and_then(|p| p.as_mut())
                .and_then(|parts| parts.get_mut(bucket as usize))
                .map(std::mem::take)
                .unwrap_or_default(),
        }
    }

    /// Refinement level for one subdivision mesh:
    /// 1. an authored level: `primvars:rray:subdivLevel` or Arnold's `primvars:arnold:subdiv_iterations`
    /// 2. otherwise adaptive: aim for ~20k refined faces (each level ×4), levels 1–3
    ///
    /// then capped by the import option (0 disables subdivision).
    /// Refinement level for a tagged mesh: the authored level, else adaptive (about
    /// 20k faces), capped by the import setting.
    pub(crate) fn subd_level(&self, authored: Option<u32>, base_faces: usize) -> u32 {
        if self.subdiv_max == 0 {
            return 0;
        }
        let level = authored.unwrap_or_else(|| {
            const TARGET_FACES: f64 = 20_000.0;
            let ratio = TARGET_FACES / base_faces.max(1) as f64;
            (ratio.log(4.0).round().max(1.0) as u32).min(3)
        });
        level.min(self.subdiv_max)
    }
}

/// Subdivision creases and corners from their USD arrays (shared by both import paths).
pub(crate) fn tags_from(crease_idx: &[i64], crease_len: &[i64], crease_sharp: &[f32], corner_idx: &[i64], corner_sharp: &[f32]) -> Tags {
    {
        let mut tags = Tags::default();
        // Sharpness is either one per crease or one per crease edge
        let per_edge = crease_sharp.len() != crease_len.len();
        let (mut cursor, mut edge_k) = (0usize, 0usize);
        for (k, &len) in crease_len.iter().enumerate() {
            let len = len.max(0) as usize;
            for j in 0..len.saturating_sub(1) {
                if cursor + j + 1 >= crease_idx.len() {
                    break;
                }
                let s = if per_edge { crease_sharp.get(edge_k) } else { crease_sharp.get(k) }.copied().unwrap_or(0.0);
                tags.creases.push((crease_idx[cursor + j] as u32, crease_idx[cursor + j + 1] as u32, s));
                edge_k += 1;
            }
            cursor += len;
        }
        for (k, &v) in corner_idx.iter().enumerate() {
            tags.corners.push((v as u32, corner_sharp.get(k).copied().unwrap_or(0.0)));
        }
        tags
    }
}

impl<'s> Ctx<'s> {

    pub(crate) fn normals(&self, prim: &Prim, n_points: usize, n_fv: usize, n_faces: usize) -> Option<(Vec<[f32; 3]>, Interp)> {
        for name in ["primvars:normals", "normals"] {
            let Some(mut vals) = self.attr(prim, name).and_then(vec3_array) else { continue };
            if let Some(idx) = self.attr(prim, &format!("{name}:indices")).and_then(int_array) {
                vals = idx.iter().filter_map(|&i| vals.get(i as usize).copied()).collect();
            }
            let meta = prim
                .attribute(name)
                .metadata::<Value>("interpolation")
                .ok()
                .flatten()
                .and_then(|v| tok(&v));
            // Trust the metadata when the counts agree, otherwise infer from length
            let interp = normals_interp(meta.as_deref(), vals.len(), n_points, n_fv, n_faces);
            if let Some(i) = interp {
                return Some((vals, i));
            }
        }
        None
    }

    /// Primary texture coordinates (`primvars:st` and common aliases), any interpolation.
    /// Named primvars of a mesh: every numeric `primvars:<name>` attribute (with
    /// `:indices` applied), except normals, the UV sets (stored separately and
    /// served by name from the geometry) and renderer-namespaced ones
    /// (`primvars:rray:…`, `primvars:arnold:…`).
    pub(crate) fn primvars(&self, prim: &Prim, n_points: usize, n_fv: usize, n_faces: usize) -> Vec<MeshPrimvar> {
        let mut out = Vec::new();
        for prop in prim.property_names().unwrap_or_default() {
            let full = prop.as_str();
            let Some(name) = full.strip_prefix("primvars:") else { continue };
            if name.contains(':') || PRIMVAR_SKIP.contains(&name) {
                continue; // `…:indices`, namespaced, or stored elsewhere
            }
            let Some((dims, mut values)) = self.attr(prim, full).and_then(numeric_values) else { continue };
            if let Some(idx) = self.attr(prim, &format!("{full}:indices")).and_then(int_array) {
                values = idx.iter().filter_map(|&i| values.get(i as usize).copied()).collect();
            }
            let meta = prim.attribute(full).metadata::<Value>("interpolation").ok().flatten().and_then(|v| tok(&v));
            let interp = primvar_interp(meta.as_deref(), values.len(), n_points, n_fv, n_faces);
            if let Some(interp) = interp {
                out.push(MeshPrimvar { name: name.to_string(), dims: dims.clamp(1, 4), values, interp });
            }
        }
        out
    }

    pub(crate) fn texcoords(&self, prim: &Prim, n_points: usize, n_fv: usize, n_faces: usize) -> Option<(Vec<[f32; 2]>, Interp)> {
        for name in ["primvars:st", "primvars:st0", "primvars:UVMap", "primvars:uv", "primvars:map1", "primvars:st_0"] {
            let Some(mut vals) = self.attr(prim, name).and_then(vec2_array) else { continue };
            if let Some(idx) = self.attr(prim, &format!("{name}:indices")).and_then(int_array) {
                vals = idx.iter().filter_map(|&i| vals.get(i as usize).copied()).collect();
            }
            let meta = prim
                .attribute(name)
                .metadata::<Value>("interpolation")
                .ok()
                .flatten()
                .and_then(|v| tok(&v));
            let interp = texcoord_interp(meta.as_deref(), vals.len(), n_points, n_fv, n_faces);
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

/// A mesh as read from USD or the scene layer, before [`Ctx::emit_mesh`].
pub(crate) struct MeshInput {
    pub points: Vec<[f32; 3]>,
    pub counts: Vec<i64>,
    pub indices: Vec<i64>,
    pub holes: HashSet<usize>,
    pub left_handed: bool,
    pub authored: Option<(Vec<[f32; 3]>, Interp)>,
    pub uvs: Option<(Vec<[f32; 2]>, Interp)>,
    pub primvars: Vec<MeshPrimvar>,
    /// Authored `subdivisionScheme`
    pub scheme: Option<String>,
    pub authored_level: Option<u32>,
    pub boundary: Option<String>,
    pub tags: Tags,
    pub base_key: Option<String>,
    pub subsets: Vec<(Vec<usize>, String)>,
    /// Its material's displacement
    pub displace: Option<Arc<crate::displace::Displace>>,
    /// The level raster-space dicing chose (`displace::Dicing`)
    pub raster_level: Option<u32>,
    /// Deforming during the shutter (motion blur): (normalized key times starting
    /// with 0 = `points`, the points at each later key)
    pub motion: Option<(Vec<f32>, Vec<Vec<[f32; 3]>>)>,
}

/// Normals interpolation: the authored one when the counts agree, else inferred
/// from the array length (shared by both import paths).
pub(crate) fn normals_interp(meta: Option<&str>, len: usize, n_points: usize, n_fv: usize, n_faces: usize) -> Option<Interp> {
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
    match meta {
        Some("faceVarying") if len >= n_fv => Some(Interp::FaceVarying),
        Some("vertex" | "varying") if len >= n_points => Some(Interp::Vertex),
        Some("uniform") if len >= n_faces => Some(Interp::Uniform),
        Some("constant") if len > 0 => Some(Interp::Constant),
        _ => by_len(len),
    }
}

/// Texture-coordinate interpolation (shared by both import paths).
pub(crate) fn texcoord_interp(meta: Option<&str>, n: usize, n_points: usize, n_fv: usize, n_faces: usize) -> Option<Interp> {
    match meta {
        Some("faceVarying") if n >= n_fv => Some(Interp::FaceVarying),
        Some("vertex" | "varying") if n >= n_points => Some(Interp::Vertex),
        Some("uniform") if n >= n_faces => Some(Interp::Uniform),
        Some("constant") if n > 0 => Some(Interp::Constant),
        _ if n == n_fv => Some(Interp::FaceVarying),
        _ if n == n_points => Some(Interp::Vertex),
        _ if n == n_faces => Some(Interp::Uniform),
        _ => None,
    }
}

/// Named-primvar interpolation; unauthored single values are constant (shared).
pub(crate) fn primvar_interp(meta: Option<&str>, n: usize, n_points: usize, n_fv: usize, n_faces: usize) -> Option<Interp> {
    match meta {
        Some("faceVarying") if n >= n_fv => Some(Interp::FaceVarying),
        Some("vertex" | "varying") if n >= n_points => Some(Interp::Vertex),
        Some("uniform") if n >= n_faces => Some(Interp::Uniform),
        Some("constant") if n > 0 => Some(Interp::Constant),
        None if n == 1 => Some(Interp::Constant),
        _ if n == n_fv => Some(Interp::FaceVarying),
        _ if n == n_points => Some(Interp::Vertex),
        _ if n == n_faces => Some(Interp::Uniform),
        _ => None,
    }
}

/// Primvar names stored elsewhere than as named primvars (normals, UV sets).
pub(crate) const PRIMVAR_SKIP: [&str; 8] = ["normals", "st", "st0", "st_0", "uv", "UVMap", "map1", "uvs"];
/// UV-set names in lookup order.
pub(crate) const TEXCOORD_NAMES: [&str; 6] = ["st", "st0", "UVMap", "uv", "map1", "st_0"];

/// Raw data of one mesh, read during the walk and built later in parallel.
#[derive(Clone)]
pub(crate) struct MeshJob {
    points: Vec<[f32; 3]>,
    counts: Vec<i64>,
    indices: Vec<i64>,
    holes: HashSet<usize>,
    left_handed: bool,
    authored: Option<(Vec<[f32; 3]>, Interp)>,
    uvs: Option<(Vec<[f32; 2]>, Interp)>,
    primvars: Vec<MeshPrimvar>,
    smooth_normals: bool,
    /// (level, creases / corners, boundary rule) for subdivision surfaces
    subdiv: Option<(u32, Tags, Boundary)>,
    /// GeomSubset face lists (their material keys are on the batches)
    subsets: Vec<Vec<usize>>,
    /// Points → output space
    bake: M4,
    /// Shadow opacity override for the mesh's parts
    opaque: Option<bool>,
    /// Deformation keys (see `MeshInput::motion`)
    motion: Option<(Vec<f32>, Vec<Vec<[f32; 3]>>)>,
    /// Its material's displacement, run after subdivision
    displace: Option<Arc<crate::displace::Displace>>,
}

impl MeshJob {
    fn bytes(&self) -> usize {
        self.points.len() * 12
            + (self.counts.len() + self.indices.len()) * 8
            + self.authored.as_ref().map_or(0, |a| a.0.len() * 12)
            + self.uvs.as_ref().map_or(0, |u| u.0.len() * 8)
            + self.primvars.iter().map(|p| p.values.len() * 16).sum::<usize>()
            + self.motion.as_ref().map_or(0, |(_, k)| k.iter().map(|p| p.len() * 12).sum::<usize>())
    }
}

/// A built mesh: one part per material bucket (subsets first, the rest last),
/// and (level, refined faces) if it was subdivided.
pub(crate) struct BuiltMesh {
    parts: Vec<Part>,
    subdivided: Option<(u32, usize)>,
}

/// A mesh's build job: subdivided at `level` (0 = not), points by `bake` into
/// the output space. Shared by the load and by live edits.
pub(crate) fn mesh_job(m: MeshInput, level: u32, bake: M4, opaque: Option<bool>) -> MeshJob {
    let MeshInput { points, counts, indices, holes, left_handed, authored, uvs, primvars, scheme, authored_level: _, boundary, tags, base_key: _, subsets, motion, displace, raster_level: _ } = m;
    // Without authored normals, smooth normals unless the mesh says "none" (faceted)
    let smooth_normals = scheme.as_deref() != Some("none");
    // USD says authored normals are ignored for subdivided meshes; normals come from
    // the limit surface
    let subdivide = level > 0 && counts.iter().all(|&c| c >= 3) && indices.iter().all(|&i| i >= 0 && (i as usize) < points.len());
    let subdiv = subdivide.then(|| {
        let boundary = match boundary.as_deref() {
            Some("none") => Boundary::None,
            Some("edgeOnly") => Boundary::EdgeOnly,
            _ => Boundary::EdgeAndCorner,
        };
        (level, tags, boundary)
    });
    MeshJob {
        points,
        counts,
        indices,
        holes,
        left_handed,
        authored,
        uvs,
        primvars,
        smooth_normals,
        subdiv,
        subsets: subsets.into_iter().map(|(faces, _)| faces).collect(),
        bake,
        motion,
        opaque,
        displace,
    }
}

/// A mesh built now, outside a load: its parts, one per bucket (each subset,
/// then the rest). For live edits.
pub(crate) fn build_parts(job: MeshJob) -> Vec<Part> {
    build_mesh(job).parts
}

/// Queued meshes are built once this much raw data waits (bounds memory).
const MESH_QUEUE_BYTES: usize = 256 << 20;

/// Build a mesh job; a deforming mesh is built once more per motion key with only
/// its points swapped (subdivision is linear in the points, and normals,
/// triangulation and vertex splitting depend only on the topology, so every key
/// gives the same vertices in the same order), and each part gets its keys.
fn build_mesh(mut job: MeshJob) -> BuiltMesh {
    let Some((times, keys)) = job.motion.take() else { return build_static_mesh(job) };
    let per_key: Vec<Vec<Part>> = keys
        .into_iter()
        .map(|pts| {
            let mut j = job.clone();
            j.points = pts;
            build_static_mesh(j).parts
        })
        .collect();
    let mut built = build_static_mesh(job);
    for (pi, part) in built.parts.iter_mut().enumerate() {
        let n = part.positions.len();
        let matches = per_key.iter().all(|k| k.get(pi).is_some_and(|q| q.positions.len() == n));
        if !matches || n == 0 {
            continue; // shouldn't happen (same topology); stay static rather than misapply
        }
        let positions = per_key.iter().map(|k| k[pi].positions.clone()).collect();
        let normals = if part.normals.is_empty() { Vec::new() } else { per_key.iter().map(|k| k[pi].normals.clone()).collect() };
        part.motion = Some(rray_render::geom::PartMotion { times: times.clone(), positions, normals, curve_verts: Vec::new() });
    }
    built
}

/// Subdivide, compute normals, triangulate and split into parts: everything
/// heavy about a mesh, on its own data only, so meshes build in parallel.
fn build_static_mesh(job: MeshJob) -> BuiltMesh {
    let MeshJob {
        points,
        counts,
        indices,
        holes,
        left_handed,
        mut authored,
        mut uvs,
        mut primvars,
        smooth_normals,
        subdiv,
        subsets,
        bake,
        opaque,
        motion: _,
        displace,
    } = job;
    let mut base_face: Option<Vec<u32>> = None;
    let mut subdivided = None;
    let subdivide = subdiv.is_some();
    let (level, tags, boundary) = subdiv.unwrap_or((0, Tags::default(), Boundary::EdgeAndCorner));
    let (points, counts, indices) = if subdivide {
        let fv_uvs = uvs.as_ref().map(|(vals, interp)| {
            let mut out = Vec::with_capacity(indices.len());
            let mut cursor = 0usize;
            for (f, &c) in counts.iter().enumerate() {
                for k in 0..c as usize {
                    let fv = cursor + k;
                    let v = match interp {
                        Interp::Vertex => vals.get(indices[fv] as usize),
                        Interp::FaceVarying => vals.get(fv),
                        Interp::Uniform => vals.get(f),
                        Interp::Constant => vals.first(),
                    };
                    out.push(v.copied().unwrap_or([0.0; 2]));
                }
                cursor += c as usize;
            }
            out
        });
        // Non-constant primvars go through refinement as face-varying channels
        let fvar: Vec<Vec<[f32; 4]>> = primvars
            .iter()
            .filter(|p| p.interp != Interp::Constant)
            .map(|p| {
                let mut out = Vec::with_capacity(indices.len());
                let mut cursor = 0usize;
                for (f, &c) in counts.iter().enumerate() {
                    for k in 0..c as usize {
                        let fv = cursor + k;
                        let v = match p.interp {
                            Interp::Vertex => p.values.get(indices[fv] as usize),
                            Interp::FaceVarying => p.values.get(fv),
                            Interp::Uniform => p.values.get(f),
                            Interp::Constant => p.values.first(),
                        };
                        out.push(v.copied().unwrap_or([0.0; 4]));
                    }
                    cursor += c as usize;
                }
                out
            })
            .collect();
        let base = SubdMesh {
            points: points.clone(),
            counts: counts.iter().map(|&c| c as u32).collect(),
            indices: indices.iter().map(|&i| i as u32).collect(),
            uvs: fv_uvs,
            fvar,
            base_face: Vec::new(),
        };
        let refined = catmull_clark(&base, &tags, boundary, level);
        subdivided = Some((level, refined.counts.len()));
        authored = None;
        uvs = refined.uvs.map(|u| (u, Interp::FaceVarying));
        let mut channels = refined.fvar.into_iter();
        for p in primvars.iter_mut().filter(|p| p.interp != Interp::Constant) {
            if let Some(ch) = channels.next() {
                p.values = ch;
                p.interp = Interp::FaceVarying;
            }
        }
        base_face = Some(refined.base_face);
        (
            refined.points,
            refined.counts.iter().map(|&c| c as i64).collect::<Vec<i64>>(),
            refined.indices.iter().map(|&i| i as i64).collect::<Vec<i64>>(),
        )
    } else {
        (points, counts, indices)
    };
    // Displaced: the points moved, normals from the new surface
    let mut points = points;
    if let Some(d) = &displace {
        d.apply(&mut points, &counts, &indices, uvs.as_ref());
        authored = None;
    }
    let computed = ((authored.is_none() && smooth_normals) || displace.is_some())
        .then(|| vertex_normals(&points, &counts, &indices));

    let mut face_bucket: HashMap<usize, usize> = HashMap::default();
    for (bi, faces) in subsets.iter().enumerate() {
        for &f in faces {
            face_bucket.insert(f, bi);
        }
    }
    // One indexed part per material bucket; vertices shared unless attributes differ
    let with_n = authored.is_some() || computed.is_some();
    let with_uv = uvs.is_some();
    let varying: Vec<&MeshPrimvar> = primvars.iter().filter(|p| p.interp != Interp::Constant).collect();
    let specs: Vec<(String, u8)> = varying.iter().map(|p| (p.name.clone(), p.dims)).collect();
    let mut builders: Vec<PartBuilder> =
        (0..=subsets.len()).map(|_| PartBuilder::new(with_n, with_uv).with_primvars(specs.clone())).collect();
    for p in primvars.iter().filter(|p| p.interp == Interp::Constant) {
        if let Some(v) = p.values.first() {
            for b in builders.iter_mut() {
                b.constant_primvar(p.name.clone(), p.dims, *v);
            }
        }
    }
    let base_bucket = subsets.len();

    let wp: Vec<P3> = points.iter().map(|p| xf_point(&bake, *p)).collect();
    let nm = normal_matrix(&bake);

    let mut cursor = 0usize;
    for (f, &c) in counts.iter().enumerate() {
        let c = c.max(0) as usize;
        if cursor + c > indices.len() {
            break;
        }
        // Holes and GeomSubsets refer to base faces
        let bf = base_face.as_ref().map_or(f, |b| b[f] as usize);
        if c >= 3 && !holes.contains(&bf) {
            let bucket = face_bucket.get(&bf).copied().unwrap_or(base_bucket);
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
                let pv_at = |fv: usize| -> Vec<[f32; 4]> {
                    varying
                        .iter()
                        .map(|p| {
                            let v = match p.interp {
                                Interp::Vertex => p.values.get(vi(fv)),
                                Interp::FaceVarying => p.values.get(fv),
                                Interp::Uniform => p.values.get(f),
                                Interp::Constant => p.values.first(),
                            };
                            v.copied().unwrap_or([0.0; 4])
                        })
                        .collect()
                };
                let b = &mut builders[bucket];
                let tri = [f0, f1, f2].map(|fv| {
                    let p = wp[vi(fv)];
                    let n = normal_at(fv).map_or([0.0; 3], |n| {
                        let len = n.norm();
                        if len > 0.0 { [n.x / len, n.y / len, n.z / len] } else { [0.0; 3] }
                    });
                    b.vertex_pv([p.x, p.y, p.z], n, uv_at(fv).unwrap_or([0.0; 2]), &pv_at(fv))
                });
                b.triangle(tri);
            }
        }
        cursor += c;
    }

    let parts = builders
        .into_iter()
        .map(|b| {
            let mut p = b.finish();
            p.shadow_opaque = opaque;
            p
        })
        .collect();
    BuiltMesh { parts, subdivided }
}

/// One named primvar of a mesh, as authored (values padded to [f32; 4]).
#[derive(Clone)]
pub(crate) struct MeshPrimvar {
    pub name: String,
    pub dims: u8,
    pub values: Vec<[f32; 4]>,
    pub interp: Interp,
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
