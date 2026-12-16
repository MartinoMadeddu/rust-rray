//! Volumes: a USD `Volume` naming a VDB file's grid is found with its grid's
//! header and its box in the world.

use vdb::prelude::*;

#[test]
fn a_volume_is_found_with_its_grids() {
    let dir = std::env::temp_dir().join(format!("rray-volume-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // A sphere of radius 1, voxels of 0.1, named density
    let mut sphere: FloatGrid = vdb::tools::level_set_sphere::create_level_set_sphere(1.0, Vec3f::zero(), 0.1, 3.0, false).unwrap();
    sphere.set_name("density");
    vdb::io::write_file(dir.join("smoke.vdb"), &[sphere.into()], &MetaMap::new()).unwrap();
    let usda = dir.join("smoke.usda");
    std::fs::write(
        &usda,
        r#"#usda 1.0
def Volume "smoke" (
)
{
    double3 xformOp:translate = (10, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    rel field:density = </smoke/density>
    rel field:missing = </smoke/missing>
    def OpenVDBAsset "density"
    {
        asset filePath = @./smoke.vdb@
        token fieldName = "density"
    }
    def OpenVDBAsset "missing"
    {
        asset filePath = @./smoke.vdb@
        token fieldName = "temperature"
    }
}
"#,
    )
    .unwrap();
    let imp = rray_usd::load(&usda, rray_usd::UsdOptions::default()).unwrap();
    assert_eq!(imp.stats.volumes, 1);
    assert_eq!(imp.volumes.len(), 1);
    let v = &imp.volumes[0];
    assert_eq!(v.path, "/smoke");
    let names: Vec<&str> = v.grids.iter().map(|g| g.field.as_str()).collect();
    assert_eq!(names, ["density"], "the missing grid left out");
    assert!(imp.warnings.iter().any(|w| w.contains("no grid temperature")), "{:?}", imp.warnings);
    let g = &v.grids[0];
    assert!((g.voxel_size[0] - 0.1).abs() < 1e-6);
    // The sphere's narrow band, about 1.3 around the origin, moved 10 along X
    let (lo, hi) = v.bounds.unwrap();
    assert!((lo[0] - 8.7).abs() < 0.2 && (hi[0] - 11.3).abs() < 0.2, "{lo:?} {hi:?}");
    assert!((lo[1] + 1.3).abs() < 0.2 && (hi[1] - 1.3).abs() < 0.2, "{lo:?} {hi:?}");
    std::fs::remove_dir_all(&dir).ok();
}
