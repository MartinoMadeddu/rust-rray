//! OBJ / STL loading into a ready-to-instance BLAS.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::sync::Arc;
use super::{Blas, Geom, Part, P3, V3};

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

pub struct LoadedMesh {
    pub name: String,
    /// Built in the loading worker, ready to be instanced
    pub blas: Arc<Blas>,
    pub color: Option<[f32; 3]>,
}

fn up_p(x: f32, y: f32, z: f32, z_up: bool) -> P3 {
    if z_up { P3::new(x, z, -y) } else { P3::new(x, y, z) }
}

fn up_v(x: f32, y: f32, z: f32, z_up: bool) -> V3 {
    if z_up { V3::new(x, z, -y) } else { V3::new(x, y, z) }
}

pub fn load_mesh(path: &Path, z_up: bool) -> Result<LoadedMesh, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    let name = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "mesh".into());

    let (geoms, color) = match ext.as_str() {
        "obj" => load_obj(path, z_up)?,
        "stl" => (load_stl(path, z_up)?, None),
        other => return Err(format!("Unsupported file type: .{other} (use .obj or .stl)")),
    };
    if geoms.is_empty() {
        return Err(format!("{name}: no triangles found"));
    }
    let blas = Arc::new(Blas::build(vec![Part::from_geoms(&geoms)]));
    Ok(LoadedMesh { name, blas, color })
}

fn load_obj(path: &Path, z_up: bool) -> Result<(Vec<Geom>, Option<[f32; 3]>), String> {
    let (models, materials) = tobj::load_obj(path, &tobj::GPU_LOAD_OPTIONS)
        .map_err(|e| format!("OBJ load failed: {e}"))?;
    let color = materials.ok().and_then(|m| m.iter().find_map(|m| m.diffuse));

    let mut geoms = Vec::new();
    for model in &models {
        let mesh = &model.mesh;
        let pos = |i: u32| {
            let i = i as usize * 3;
            up_p(mesh.positions[i], mesh.positions[i + 1], mesh.positions[i + 2], z_up)
        };
        let has_normals = !mesh.normals.is_empty() && mesh.normals.len() == mesh.positions.len();
        let has_uvs = !mesh.texcoords.is_empty() && mesh.texcoords.len() / 2 == mesh.positions.len() / 3;
        let uv = |i: u32| {
            let i = i as usize * 2;
            [mesh.texcoords[i], mesh.texcoords[i + 1]]
        };
        let nrm = |i: u32| {
            let i = i as usize * 3;
            up_v(mesh.normals[i], mesh.normals[i + 1], mesh.normals[i + 2], z_up)
        };
        geoms.reserve(mesh.indices.len() / 3);
        for tri in mesh.indices.chunks_exact(3) {
            let normals = has_normals.then(|| [nrm(tri[0]), nrm(tri[1]), nrm(tri[2])]);
            let uvs = has_uvs.then(|| [uv(tri[0]), uv(tri[1]), uv(tri[2])]);
            if let Some(g) = Geom::triangle_uv(pos(tri[0]), pos(tri[1]), pos(tri[2]), normals, uvs) {
                geoms.push(g);
            }
        }
    }
    Ok((geoms, color))
}

fn load_stl(path: &Path, z_up: bool) -> Result<Vec<Geom>, String> {
    let file = File::open(path).map_err(|e| format!("Can't open file: {e}"))?;
    let mut reader = BufReader::new(file);
    let mesh = stl_io::read_stl(&mut reader).map_err(|e| format!("STL load failed: {e}"))?;
    let v = |i: usize| {
        let p = &mesh.vertices[i];
        up_p(p[0], p[1], p[2], z_up)
    };
    Ok(mesh
        .faces
        .iter()
        .filter_map(|f| Geom::triangle(v(f.vertices[0]), v(f.vertices[1]), v(f.vertices[2]), None))
        .collect())
}
