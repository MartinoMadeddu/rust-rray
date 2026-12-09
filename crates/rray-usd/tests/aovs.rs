//! AOVs add up to the beauty, and asking for them leaves the beauty as it was.

use rray_render::film::{Aov, AovImage};
use rray_render::render::RenderSettings;
use rray_usd::session::{Session, SessionOptions};

/// A floor, a coated ball, a metal ball, an emissive card, a sphere light and
/// a dome: every kind of light path.
const SCENE: &str = r#"#usda 1.0
(upAxis = "Y")
def Camera "cam" { double3 xformOp:translate = (0, 1.5, 7)
 uniform token[] xformOpOrder = ["xformOp:translate"] }
def Mesh "floor" ( prepend apiSchemas = ["MaterialBindingAPI"] ) {
 int[] faceVertexCounts=[4] int[] faceVertexIndices=[0,1,2,3]
 point3f[] points=[(-4,0,4),(4,0,4),(4,0,-4),(-4,0,-4)]
 point3f[] primvars:rest = [(-4,1,4),(4,1,4),(4,1,-4),(-4,1,-4)] ( interpolation = "vertex" )
 rel material:binding = </mat/matte> }
def Sphere "coated" ( prepend apiSchemas = ["MaterialBindingAPI"] ) { double radius = 0.8
 double3 xformOp:translate = (-1, 0.8, 0) uniform token[] xformOpOrder = ["xformOp:translate"]
 rel material:binding = </mat/coated> }
def Sphere "metal" ( prepend apiSchemas = ["MaterialBindingAPI"] ) { double radius = 0.8
 double3 xformOp:translate = (1, 0.8, 0) uniform token[] xformOpOrder = ["xformOp:translate"]
 rel material:binding = </mat/metal> }
def Mesh "card" ( prepend apiSchemas = ["MaterialBindingAPI"] ) {
 int[] faceVertexCounts=[4] int[] faceVertexIndices=[0,1,2,3]
 point3f[] points=[(-0.3,1.3,1.5),(0.3,1.3,1.5),(0.3,1.7,1.5),(-0.3,1.7,1.5)]
 rel material:binding = </mat/glow> }
def SphereLight "key" { float inputs:intensity = 60 float inputs:radius = 0.3
 double3 xformOp:translate = (0, 4, 2) uniform token[] xformOpOrder = ["xformOp:translate"] }
def DomeLight "sky" { float inputs:intensity = 0.3 color3f inputs:color = (0.4, 0.6, 1) }
def Scope "mat" {
 def Material "matte" { token outputs:surface.connect = </mat/matte/s.outputs:surface>
  def Shader "s" { uniform token info:id = "UsdPreviewSurface"
   color3f inputs:diffuseColor = (0.7, 0.7, 0.7) token outputs:surface } }
 def Material "coated" { token outputs:surface.connect = </mat/coated/s.outputs:surface>
  def Shader "s" { uniform token info:id = "UsdPreviewSurface"
   color3f inputs:diffuseColor = (0.8, 0.2, 0.1) float inputs:clearcoat = 1
   float inputs:clearcoatRoughness = 0.05 float inputs:roughness = 0.5 token outputs:surface } }
 def Material "metal" { token outputs:surface.connect = </mat/metal/s.outputs:surface>
  def Shader "s" { uniform token info:id = "UsdPreviewSurface"
   color3f inputs:diffuseColor = (0.9, 0.8, 0.5) float inputs:metallic = 1
   float inputs:roughness = 0.2 token outputs:surface } }
 def Material "glow" { token outputs:surface.connect = </mat/glow/s.outputs:surface>
  def Shader "s" { uniform token info:id = "UsdPreviewSurface"
   color3f inputs:diffuseColor = (0, 0, 0) color3f inputs:emissiveColor = (3, 2, 1) token outputs:surface } }
}
"#;

const W: usize = 40;
const H: usize = 30;

fn session() -> Session {
    let dir = std::env::temp_dir().join(format!("rray-aovs-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("aovs.usda");
    std::fs::write(&file, SCENE).unwrap();
    Session::load_usd(&file, &SessionOptions::default(), &mut |_| {}).expect("loads")
}

fn render(s: &Session, aovs: &[Aov]) -> (Vec<f32>, Vec<AovImage>) {
    let mut settings = s.settings_for(RenderSettings::default());
    settings.spp = 4;
    settings.aovs = aovs.to_vec();
    let view = rray_usd::view_from_usd(s.camera(None).expect("a camera"), W, H);
    let out = s.render(view, None, W, H, &settings, Some(2), &mut |_| {}).expect("renders");
    (out.linear, out.aovs)
}

fn image<'a>(aovs: &'a [AovImage], a: Aov) -> &'a [f32] {
    &aovs.iter().find(|i| i.aov == a).expect("asked for").data
}

/// The largest difference between `a` and the sum of `parts`, per RGB channel
/// (`a` RGBA or RGB), relative to 1 or the value.
fn off(a: &[f32], stride: usize, parts: &[&[f32]]) -> f32 {
    let mut worst = 0.0f32;
    for p in 0..W * H {
        for c in 0..3 {
            let sum: f32 = parts.iter().map(|x| x[p * 3 + c]).sum();
            let want = a[p * stride + c];
            worst = worst.max((sum - want).abs() / want.abs().max(1.0));
        }
    }
    worst
}

fn total(img: &[f32]) -> f32 {
    img.iter().sum()
}

#[test]
fn aovs_add_up_to_the_beauty() {
    let s = session();
    let light = [Aov::Direct, Aov::Indirect, Aov::Emission, Aov::Background];
    let shading = [Aov::Diffuse, Aov::Specular, Aov::Transmission, Aov::Sss, Aov::Coat, Aov::Sheen];
    // Light groups apart (one AOV per group: tests/light_groups.rs)
    let all: Vec<Aov> = Aov::ALL.into_iter().filter(|a| *a != Aov::LightGroups).collect();
    let (beauty, aovs) = render(&s, &all);
    assert_eq!(aovs.len(), all.len());

    // Direct + indirect + emission + background = the beauty
    let parts: Vec<&[f32]> = light.iter().map(|a| image(&aovs, *a)).collect();
    let d = off(&beauty, 4, &parts);
    assert!(d < 1e-3, "light AOVs off the beauty by {d}");

    // The shading AOVs = direct + indirect
    let lit: Vec<f32> = image(&aovs, Aov::Direct).iter().zip(image(&aovs, Aov::Indirect)).map(|(a, b)| a + b).collect();
    let parts: Vec<&[f32]> = shading.iter().map(|a| image(&aovs, *a)).collect();
    let d = off(&lit, 3, &parts);
    assert!(d < 1e-3, "shading AOVs off direct + indirect by {d}");

    // Each kind of light there
    for a in [Aov::Diffuse, Aov::Specular, Aov::Coat, Aov::Direct, Aov::Indirect, Aov::Emission, Aov::Background, Aov::DiffuseAlbedo] {
        assert!(total(image(&aovs, a)) > 0.0, "{} is black", a.name());
    }
    // Nothing transmits, scatters under the surface or has sheen here
    for a in [Aov::Transmission, Aov::Sss, Aov::Sheen] {
        assert!(total(image(&aovs, a)) < 1e-6, "{} is not black", a.name());
    }

    // Z: one channel, the nearest depth; the sky far away; the camera 7 from
    // the balls
    let z = image(&aovs, Aov::Z);
    assert_eq!(z.len(), W * H);
    assert_eq!(z[0], rray_render::film::aov::FAR, "the top-left corner sees the sky");
    let near = z.iter().copied().fold(f32::INFINITY, f32::min);
    assert!(near > 5.0 && near < 7.0, "nearest {near}");
    // P: the floor at y = 0 at the bottom row's middle; N up there
    let mid = ((H - 1) * W + W / 2) * 3;
    assert!(image(&aovs, Aov::P)[mid + 1].abs() < 1e-3);
    assert!((image(&aovs, Aov::N)[mid + 1] - 1.0).abs() < 1e-3);
    // restP: the floor's rest primvar, a unit above it
    let rest = image(&aovs, Aov::RestP);
    assert!((rest[mid + 1] - 1.0).abs() < 1e-3 && (rest[mid] - image(&aovs, Aov::P)[mid]).abs() < 1e-2, "{:?}", &rest[mid..mid + 3]);
}

#[test]
fn asking_for_aovs_leaves_the_beauty_as_it_was() {
    let s = session();
    let (plain, none) = render(&s, &[]);
    assert!(none.is_empty());
    let (with, _) = render(&s, &Aov::ALL);
    assert_eq!(plain, with);
}

/// A progressive render hands its AOVs over bucket by bucket, every pass, as
/// the beauty: the caller's image holds the final AOVs at the end, and was
/// told which rectangles changed.
#[test]
fn aovs_fill_in_as_buckets_finish() {
    use rray_render::film::ProgressImage;
    use rray_render::render::{render, RenderJob};
    use std::sync::atomic::{AtomicU64, AtomicUsize};
    use std::sync::Arc;
    let s = session();
    let mut settings = s.settings_for(RenderSettings::default());
    settings.spp = 4;
    settings.aovs = vec![Aov::Diffuse, Aov::Z];
    let view = rray_usd::view_from_usd(s.camera(None).expect("a camera"), W, H);
    let image = Arc::new(ProgressImage::new(W, H, 16, None, 2, false));
    let job = RenderJob {
        generation: 1,
        width: W,
        height: H,
        view,
        view_close: None,
        settings,
        materials: s.materials.clone(),
        networks: s.networks.clone(),
        scene: s.scene.clone(),
        env: s.env.clone(),
        lights: s.lights.clone(),
        preview: false,
        fast: false,
        buckets: Some(image.clone()),
        progressive: true,
    };
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    let out = pool.install(|| render(job, &AtomicU64::new(1), &AtomicUsize::new(0))).expect("renders");
    let shown = image.aovs.lock().unwrap().clone();
    assert_eq!(shown, out.aovs);
    // 3 passes (1, 2, 4 samples) of 6 buckets (40 x 30 in 16s)
    assert_eq!(image.take_aov_rects().len(), 3 * 6);
    assert!(image.take_aov_rects().is_empty(), "taken");
}
