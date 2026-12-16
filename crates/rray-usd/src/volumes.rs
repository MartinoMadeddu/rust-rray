//! Volumes: the grids of OpenVDB files, read with the `vdb` crate (a Rust
//! port of OpenVDB). Here, their headers (names, types, voxel sizes, boxes)
//! as a volume is found; their voxels when it renders.

use crate::types::VolumeGrid;
use nalgebra::{Matrix4, Point3};

/// The grids of the VDB file `file`, from its header and each grid's
/// metadata: no voxels are read.
pub(crate) fn headers(file: &str) -> Result<Vec<VolumeGrid>, String> {
    use vdb::math::bbox::BBoxd;
    use vdb::math::vec3::Vec3;
    let metas = vdb::io::read_grid_metadata(file).map_err(|e| format!("{file}: {e}"))?;
    let mut seen: Vec<String> = vec![];
    Ok(metas
        .iter()
        .map(|m| {
            let meta = |name: &str| m.metadata.get(name);
            let stored = meta("file_bbox_min").and_then(|v| v.as_vec3i()).zip(meta("file_bbox_max").and_then(|v| v.as_vec3i()));
            // The voxels' whole extent: half a voxel below the first centre to
            // half a voxel above the last.
            let bounds = stored.zip(m.transform.as_ref()).filter(|((lo, hi), _)| (0..3).all(|i| lo.0[i] <= hi.0[i])).map(|((lo, hi), t)| {
                let corner = |c: [i32; 3], d: f64| Vec3(c.map(|x| x as f64 + d));
                let b = t.index_to_world_bboxd(&BBoxd::new(corner(lo.0, -0.5), corner(hi.0, 0.5)));
                (b.min().0, b.max().0)
            });
            let name = m.descriptor.grid_name.clone();
            let index = seen.iter().filter(|n| **n == name).count();
            seen.push(name.clone());
            VolumeGrid {
                field: String::new(),
                file: file.to_string(),
                grid: name,
                index,
                value_type: m.descriptor.value_type().unwrap_or(&m.descriptor.grid_type).to_string(),
                voxel_size: m.transform.as_ref().map_or([0.0; 3], |t| t.voxel_size().0),
                bounds,
                active_voxels: meta("file_voxel_count").and_then(|v| v.as_i64()).map(|n| n.max(0) as u64),
            }
        })
        .collect())
}

/// The world box of a volume's grids, placed by `world`: each grid's eight
/// corners transformed. None when no grid has voxels.
pub(crate) fn world_bounds(grids: &[VolumeGrid], world: &Matrix4<f64>) -> Option<([f64; 3], [f64; 3])> {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for (a, b) in grids.iter().filter_map(|g| g.bounds) {
        for k in 0..8 {
            let c = [if k & 1 == 0 { a[0] } else { b[0] }, if k & 2 == 0 { a[1] } else { b[1] }, if k & 4 == 0 { a[2] } else { b[2] }];
            let p = world.transform_point(&Point3::new(c[0], c[1], c[2]));
            for i in 0..3 {
                lo[i] = lo[i].min(p[i]);
                hi[i] = hi[i].max(p[i]);
            }
        }
    }
    (lo[0] <= hi[0]).then_some((lo, hi))
}

/// A volume's medium to render: its density grid's voxels (the field named
/// `density`, else its first float grid) read and placed. Until volume
/// shaders are read, Arnold's `standard_volume` defaults: density 1, a grey
/// scatter (0.5), isotropic. None, with why, when it has no such grid.
pub(crate) fn medium(v: &crate::types::VolumeDesc) -> Result<rray_render::volume::Medium, String> {
    use rray_render::volume::{BlockGrid, GridValue, Medium};
    let g = v
        .grids
        .iter()
        .find(|g| g.field == "density" && g.value_type == "float")
        .or_else(|| v.grids.iter().find(|g| g.value_type == "float"))
        .ok_or_else(|| "no float grid (density) to render".to_string())?;
    let grid = if g.index == 0 {
        vdb::io::read_grid(&g.file, &g.grid).map_err(|e| format!("{}: {e}", g.file))?
    } else {
        let (_, all) = vdb::io::read_file(&g.file).map_err(|e| format!("{}: {e}", g.file))?;
        all.into_iter().filter(|a| a.name() == g.grid).nth(g.index).ok_or_else(|| format!("{}: no grid {} #{}", g.file, g.grid, g.index))?
    };
    let vdb::grid::AnyGrid::Float(grid) = grid else {
        return Err(format!("grid {} is not a float grid", g.grid));
    };
    let t = grid.transform();
    if !t.is_linear() {
        return Err(format!("grid {}: a frustum transform is not supported yet", g.grid));
    }
    let values: Vec<GridValue> = grid
        .tree()
        .iter_values_on()
        .map(|item| {
            let (lo, hi) = (item.bbox.min, item.bbox.max);
            GridValue { min: lo.0, max: hi.0, value: item.value }
        })
        .collect();
    // Index → the file's world: from where the origin and the axes go
    let at = |x: f64, y: f64, z: f64| t.index_to_world(vdb::math::vec3::Vec3([x, y, z])).0;
    let o = at(0.0, 0.0, 0.0);
    let (ax, ay, az) = (at(1.0, 0.0, 0.0), at(0.0, 1.0, 0.0), at(0.0, 0.0, 1.0));
    let col = |p: [f64; 3]| [p[0] - o[0], p[1] - o[1], p[2] - o[2]];
    let (cx, cy, cz) = (col(ax), col(ay), col(az));
    let index_to_file = Matrix4::new(cx[0], cy[0], cz[0], o[0], cx[1], cy[1], cz[1], o[1], cx[2], cy[2], cz[2], o[2], 0.0, 0.0, 0.0, 1.0);
    let grey = nalgebra::Vector3::repeat(0.5f32);
    Medium::new(v.path.clone(), BlockGrid::new(&values), v.world * index_to_file, 1.0, grey, 0.0).ok_or_else(|| format!("grid {}: no voxels with density", g.grid))
}
