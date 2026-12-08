//! Subsurface keeps the colour asked: a skin-coloured ball, its scattering
//! short beside its size, comes out as the same ball shaded diffuse, channel
//! by channel, as Arnold's does (it lost 10 to 15% of green and blue before
//! the colour was remapped for the refracted way in). And at a radius
//! small beside the scene, in a scene grown large: the walk once started a
//! scene-sized step under the surface, which lost blue most.

use rray_render::render::RenderSettings;
use rray_usd::session::{Session, SessionOptions};

const W: usize = 64;
const H: usize = 64;

fn render(sss: bool, radius: f32, far: bool) -> [f64; 3] {
    let weight = if sss { 1 } else { 0 };
    // A small ball far off: the scene ten times as big
    let far = if far { r#"def Sphere "far" { double radius = 0.1 double3 xformOp:translate = (0, 0, 40) uniform token[] xformOpOrder = ["xformOp:translate"] }"# } else { "" };
    let scene = format!(
        r#"#usda 1.0
(upAxis = "Y")
def Camera "cam" {{ double3 xformOp:translate = (0, 0, 4) uniform token[] xformOpOrder = ["xformOp:translate"] float focalLength = 50 }}
def DomeLight "dome" {{ float inputs:intensity = 1 }}
def RenderSettings "rs" {{ int2 resolution = ({W}, {H}) bool rray:defaultLight = 0 rel camera = </cam> }}
def Sphere "ball" ( prepend apiSchemas = ["MaterialBindingAPI"] ) {{
 double radius = 1
 rel material:binding = </mtl/skin>
}}
{far}
def Scope "mtl" {{
 def Material "skin" {{
  token outputs:mtlx:surface.connect = </mtl/skin/surf.outputs:out>
  def Shader "surf" {{
   uniform token info:id = "ND_open_pbr_surface_surfaceshader"
   color3f inputs:base_color = (0.41, 0.25, 0.2)
   float inputs:specular_weight = 1
   float inputs:specular_roughness = 0.4
   float inputs:specular_ior = 1.41
   float inputs:subsurface_weight = {weight}
   color3f inputs:subsurface_color = (0.41, 0.25, 0.2)
   float inputs:subsurface_radius = {radius}
   color3f inputs:subsurface_radius_scale = (1, 0.406, 0.25)
   token outputs:out
  }}
 }}
}}
"#
    );
    let dir = std::env::temp_dir().join(format!("rray-sss-colour-{}-{sss}-{radius}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("s.usda");
    std::fs::write(&file, scene).unwrap();
    let s = Session::load_usd(&file, &SessionOptions::default(), &mut |_| {}).expect("loads");
    let mut settings = s.settings_for(RenderSettings::default());
    settings.spp = 64;
    let view = rray_usd::view_from_usd(s.camera(None).expect("a camera"), W, H);
    let img = s.render(view, None, W, H, &settings, Some(4), &mut |_| {}).expect("renders").linear;
    let _ = std::fs::remove_dir_all(&dir);
    let (mut sum, mut n) = ([0.0f64; 3], 0.0);
    for p in img.chunks_exact(4).filter(|p| p[3] > 0.99) {
        for c in 0..3 {
            sum[c] += p[c] as f64;
        }
        n += 1.0;
    }
    sum.map(|v| v / n)
}

#[test]
fn subsurface_keeps_the_colour_asked() {
    check(0.01, false);
}

#[test]
fn small_radius_in_a_big_scene_keeps_it_too() {
    check(0.001, true);
}

fn check(radius: f32, far: bool) {
    let diffuse = render(false, radius, far);
    let sss = render(true, radius, far);
    for c in 0..3 {
        let ratio = sss[c] / diffuse[c];
        eprintln!("channel {c}: subsurface / diffuse {ratio:.3}");
        assert!((ratio - 1.0).abs() < 0.06, "channel {c}: subsurface {sss:?}, diffuse {diffuse:?}");
    }
}
