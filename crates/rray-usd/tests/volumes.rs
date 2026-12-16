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
    shaded_scene(dir, volume, "")
}

/// The fog sphere with `material` (USD, a `Material` at `/mat`) bound when
/// given.
fn shaded_scene(dir: &std::path::Path, volume: bool, material: &str) -> std::path::PathBuf {
    let mut fog: FloatGrid = vdb::tools::level_set_sphere::create_level_set_sphere(1.0, Vec3f::zero(), 0.05, 3.0, false).unwrap();
    vdb::tools::level_set_util::sdf_to_fog_volume(&mut fog, 0.15);
    fog.set_name("density");
    let mut temperature = fog.clone();
    temperature.set_name("temperature");
    vdb::io::write_file(dir.join("fog.vdb"), &[fog.into(), temperature.into()], &MetaMap::new()).unwrap();
    let binding = if material.is_empty() { "" } else { "rel material:binding = </mat>" };
    let vol = if volume {
        r#"def Volume "smoke" ( prepend apiSchemas = ["MaterialBindingAPI"] ) {
    BINDING
    double3 xformOp:translate = (0, 1.3, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    rel field:density = </smoke/density>
    rel field:temperature = </smoke/temperature>
    def OpenVDBAsset "density" { asset filePath = @./fog.vdb@ token fieldName = "density" }
    def OpenVDBAsset "temperature" { asset filePath = @./fog.vdb@ token fieldName = "temperature" }
}"#
    } else {
        ""
    }
    .replace("BINDING", binding);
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
{material}
"#
    );
    let file = dir.join(if !material.is_empty() { "shaded.usda" } else if volume { "smoke.usda" } else { "ground.usda" });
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

/// Arnold's `standard_volume`, as Imago writes it, with `inputs`.
fn standard_volume(inputs: &str) -> String {
    format!(
        r#"def Material "mat" {{
    token outputs:arnold:volume.connect = </mat/vol.outputs:volume>
    def Shader "vol" {{
        uniform token info:id = "arnold:standard_volume"
        token inputs:emission_mode = "none"
        {inputs}
        token outputs:volume
    }}
}}"#
    )
}

#[test]
fn a_standard_volume_shades_it() {
    let dir = std::env::temp_dir().join(format!("rray-shaded-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let imp = rray_usd::load(&shaded_scene(&dir, true, &standard_volume("float inputs:density = 2\n color3f inputs:scatter_color = (0.9, 0.2, 0.2)")), rray_usd::UsdOptions::default()).unwrap();
    let s = &imp.volumes[0].shading;
    // Extinction 2 (transparent's default, at density 2), the scatter colour
    // the share scattered
    assert!((s.scattering.x - 1.8).abs() < 1e-3 && (s.scattering.z - 0.4).abs() < 1e-3, "{s:?}");
    assert!((s.absorption.x - 0.2).abs() < 1e-3 && (s.absorption.z - 1.6).abs() < 1e-3, "{s:?}");
    // Red, lit from above
    let red = render(&shaded_scene(&dir, true, &standard_volume("color3f inputs:scatter_color = (0.9, 0.2, 0.2)")), 0);
    let ch = red.len() / (W * H);
    let (mut r, mut b) = (0.0, 0.0);
    for y in H / 2 - 12..H / 2 - 6 {
        for x in W / 2 - 6..W / 2 + 6 {
            r += red[(y * W + x) * ch];
            b += red[(y * W + x) * ch + 2];
        }
    }
    assert!(r > 2.5 * b, "a red volume: {r} vs {b}");
    // Twice as dense: a darker shadow
    let dense = render(&shaded_scene(&dir, true, &standard_volume("float inputs:density = 2")), 0);
    let plain = render(&shaded_scene(&dir, true, &standard_volume("")), 0);
    let below = |img: &[f32]| mean(img, H * 2 / 3..H * 2 / 3 + 4, W / 2 - 3..W / 2 + 3);
    assert!(below(&dense) < 0.7 * below(&plain), "denser: {} vs {}", below(&dense), below(&plain));
    std::fs::remove_dir_all(&dir).ok();
}

/// Rray's own `rray_volume`, as Imago writes it, with `inputs`.
fn rray_volume(inputs: &str) -> String {
    format!(
        r#"def Material "mat" {{
    token outputs:mtlx:volume.connect = </mat/vol.outputs:out>
    def Shader "vol" {{
        uniform token info:id = "ND_rray_volume"
        {inputs}
        token outputs:out
    }}
}}"#
    )
}

#[test]
fn rray_volume_shades_it() {
    let dir = std::env::temp_dir().join(format!("rray-own-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let imp = rray_usd::load(
        &shaded_scene(&dir, true, &rray_volume("float inputs:density = 2\n color3f inputs:color = (1, 1, 1)\n float inputs:anisotropy = 0.7\n float inputs:back_mix = 0.25\n float inputs:multiple_scattering = 1\n int inputs:octaves = 3")),
        rray_usd::UsdOptions::default(),
    )
    .unwrap();
    let s = &imp.volumes[0].shading;
    // White: everything scattered, nothing absorbed
    assert!((s.scattering.x - 2.0).abs() < 0.03 && s.absorption.max() < 0.05, "{s:?}");
    assert!((s.phase.g - 0.7).abs() < 1e-6 && (s.phase.mix - 0.25).abs() < 1e-6 && s.octaves == 3 && s.multiple_scattering == 1.0, "{s:?}");
    // Approximate multiple scattering: brighter at Volume Bounces 0
    let plain = render(&shaded_scene(&dir, true, &rray_volume("color3f inputs:color = (0.9, 0.9, 0.9)")), 0);
    let fast = render(&shaded_scene(&dir, true, &rray_volume("color3f inputs:color = (0.9, 0.9, 0.9)\n float inputs:multiple_scattering = 1")), 0);
    let top = |img: &[f32]| mean(img, H / 2 - 12..H / 2 - 6, W / 2 - 6..W / 2 + 6);
    assert!(top(&fast) > 1.15 * top(&plain), "octaves add light: {} vs {}", top(&fast), top(&plain));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn blackbody_fire_glows() {
    let dir = std::env::temp_dir().join(format!("rray-fire-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let thin = "float inputs:density = 0.2\n color3f inputs:color = (0.2, 0.2, 0.2)";
    let plain = render(&shaded_scene(&dir, true, &rray_volume(thin)), 0);
    let fire = render(&shaded_scene(&dir, true, &rray_volume(&format!("{thin}\n string inputs:emission_mode = \"blackbody\"\n float inputs:temperature_scale = 0.3"))), 0);
    if let Ok(out) = std::env::var("RRAY_FIRE_PNG") {
        let ch = fire.len() / (W * H);
        let px: Vec<u8> = (0..W * H).flat_map(|i| (0..3).map(move |c| i * ch + c)).map(|k| ((fire[k].max(0.0) / (1.0 + fire[k].max(0.0))).powf(1.0 / 2.2) * 255.0) as u8).collect();
        image::save_buffer(out, &px, W as u32, H as u32, image::ColorType::Rgb8).unwrap();
    }
    let ch = fire.len() / (W * H);
    let at = |img: &[f32], c: usize| {
        let mut s = 0.0;
        for y in H / 2 - 12..H / 2 - 6 {
            for x in W / 2 - 6..W / 2 + 6 {
                s += img[(y * W + x) * ch + c];
            }
        }
        s
    };
    // 1500 K: it glows, red over blue
    assert!(at(&fire, 0) > 2.0 * at(&plain, 0), "it glows: {} vs {}", at(&fire, 0), at(&plain, 0));
    assert!(at(&fire, 0) - at(&plain, 0) > 2.0 * (at(&fire, 2) - at(&plain, 2)), "orange, not white");
    std::fs::remove_dir_all(&dir).ok();
}
