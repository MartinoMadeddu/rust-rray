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

/// A fog sphere (radius 1, density 1 inside, a soft edge) over a ground lit
/// from straight above, seen from the side and above.
fn smoke_scene(dir: &std::path::Path, volume: bool) -> std::path::PathBuf {
    let mut fog: FloatGrid = vdb::tools::level_set_sphere::create_level_set_sphere(1.0, Vec3f::zero(), 0.05, 3.0, false).unwrap();
    vdb::tools::level_set_util::sdf_to_fog_volume(&mut fog, 0.15);
    fog.set_name("density");
    vdb::io::write_file(dir.join("fog.vdb"), &[fog.into()], &MetaMap::new()).unwrap();
    let vol = if volume {
        r#"def Volume "smoke" {
    double3 xformOp:translate = (0, 1.3, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    rel field:density = </smoke/density>
    def OpenVDBAsset "density" { asset filePath = @./fog.vdb@ token fieldName = "density" }
}"#
    } else {
        ""
    };
    let usda = format!(
        r#"#usda 1.0
(upAxis = "Y")
def Camera "cam" {{ float focalLength = 20
 double3 xformOp:translate = (0, 2.5, 6) float3 xformOp:rotateXYZ = (-15, 0, 0)
 uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"] }}
def Mesh "ground" {{ int[] faceVertexCounts=[4] int[] faceVertexIndices=[0,1,2,3]
 point3f[] points=[(-6,0,6),(6,0,6),(6,0,-6),(-6,0,-6)] }}
def DistantLight "sun" {{ float inputs:intensity = 3 float inputs:angle = 1
 float3 xformOp:rotateXYZ = (-90, 0, 0) uniform token[] xformOpOrder = ["xformOp:rotateXYZ"] }}
{vol}
"#
    );
    let file = dir.join(if volume { "smoke.usda" } else { "ground.usda" });
    std::fs::write(&file, usda).unwrap();
    file
}

const W: usize = 96;
const H: usize = 72;

fn render(file: &std::path::Path, volume_depth: u32) -> Vec<f32> {
    use rray_render::render::RenderSettings;
    use rray_usd::session::{Session, SessionOptions};
    let s = Session::load_usd(file, &SessionOptions::default(), &mut |_| {}).expect("loads");
    let mut settings = s.settings_for(RenderSettings::default());
    settings.spp = 16;
    settings.volume_depth = volume_depth;
    let view = rray_usd::view_from_usd(s.camera(None).expect("a camera"), W, H);
    s.render(view, None, W, H, &settings, Some(2), &mut |_| {}).expect("renders").linear
}

/// Mean luminance of the rows `rows` (from the top).
fn mean(img: &[f32], rows: std::ops::Range<usize>, cols: std::ops::Range<usize>) -> f32 {
    let ch = img.len() / (W * H);
    let mut s = 0.0;
    let mut n = 0;
    for y in rows {
        for x in cols.clone() {
            let p = (y * W + x) * ch;
            s += (img[p] + img[p + 1] + img[p + 2]) / 3.0;
            n += 1;
        }
    }
    s / n as f32
}

#[test]
fn a_fog_sphere_renders_and_shadows_the_ground() {
    let dir = std::env::temp_dir().join(format!("rray-smoke-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let with = render(&smoke_scene(&dir, true), 0);
    let without = render(&smoke_scene(&dir, false), 0);
    if let Ok(out) = std::env::var("RRAY_VOLUME_PNG") {
        let ch = with.len() / (W * H);
        let px: Vec<u8> = (0..W * H).flat_map(|i| (0..3).map(move |c| i * ch + c)).map(|k| ((with[k].max(0.0) / (1.0 + with[k].max(0.0))).powf(1.0 / 2.2) * 255.0) as u8).collect();
        image::save_buffer(out, &px, W as u32, H as u32, image::ColorType::Rgb8).unwrap();
    }
    // The sphere, in the middle of the image: lit from above, greyer than the
    // ground behind it
    let centre_with = mean(&with, H / 2 - 6..H / 2, W / 2 - 6..W / 2 + 6);
    let centre_without = mean(&without, H / 2 - 6..H / 2, W / 2 - 6..W / 2 + 6);
    assert!((centre_with - centre_without).abs() > 0.05 * centre_without, "the volume shows: {centre_with} vs {centre_without}");
    // Its shadow, on the ground below it (straight down: under its middle)
    let below_with = mean(&with, H * 2 / 3..H * 2 / 3 + 4, W / 2 - 3..W / 2 + 3);
    let below_without = mean(&without, H * 2 / 3..H * 2 / 3 + 4, W / 2 - 3..W / 2 + 3);
    assert!(below_with < 0.6 * below_without, "a shadow below: {below_with} vs {below_without}");
    // Light scattered more than once inside it: a brighter sphere
    let deeper = render(&smoke_scene(&dir, true), 8);
    let top = |img: &[f32]| mean(img, H / 2 - 12..H / 2 - 6, W / 2 - 6..W / 2 + 6);
    assert!(top(&deeper) > 1.1 * top(&with), "multiple scattering adds light: {} vs {}", top(&deeper), top(&with));
    std::fs::remove_dir_all(&dir).ok();
}
