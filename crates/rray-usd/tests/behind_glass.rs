//! A diffuse ball inside a glass shell (an eye's iris inside its cornea),
//! lit by an HDRI that is dim all round but for a hot patch behind it: the
//! side the camera sees is lit by the dim part only. Environment sampling is
//! compensated (the map's average taken off), so it leaves that part to BSDF
//! sampling; through the glass, that must still reach the ball. It went
//! black: shadow rays through glass carried the environment alone.

use rray_render::render::RenderSettings;
use rray_usd::session::{Session, SessionOptions};

const W: usize = 40;
const H: usize = 30;

/// The middle of the picture's mean value: the inner ball, through the
/// glass or not.
fn render(glass: bool) -> f32 {
    // Behind the ball as the camera sees it: alone, the dim sky lights the
    // side seen (0.5 × 0.2)
    render_with(glass, |x, y| x < 8 && (12..20).contains(&y))
}

fn render_with(glass: bool, hot: impl Fn(u32, u32) -> bool) -> f32 {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let dir = std::env::temp_dir().join(format!("rray-behind-glass-{}-{glass}-{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    std::fs::create_dir_all(&dir).unwrap();
    // Dim grey, and a hot patch where `hot` says
    let hdr = dir.join("sky.hdr");
    let img = image::Rgb32FImage::from_fn(64, 32, |x, y| image::Rgb(if hot(x, y) { [400.0; 3] } else { [0.2; 3] }));
    image::DynamicImage::ImageRgb32F(img).save(&hdr).unwrap();
    let shell = if glass {
        r#"def Sphere "cornea" ( prepend apiSchemas = ["MaterialBindingAPI"] ) {
 double radius = 1
 rel material:binding = </mtl/glass>
}"#
    } else {
        ""
    };
    let scene = format!(
        r#"#usda 1.0
(upAxis = "Y")
def Camera "cam" {{ double3 xformOp:translate = (0, 0, 4) uniform token[] xformOpOrder = ["xformOp:translate"] float focalLength = 50 }}
def DomeLight "sky" {{ asset inputs:texture:file = @{}@ }}
def RenderSettings "rs" {{ int2 resolution = ({W}, {H}) bool rray:defaultLight = 0 rel camera = </cam> }}
def Sphere "iris" ( prepend apiSchemas = ["MaterialBindingAPI"] ) {{
 double radius = 0.6
 rel material:binding = </mtl/matte>
}}
{shell}
def Scope "mtl" {{
 def Material "matte" {{
  token outputs:mtlx:surface.connect = </mtl/matte/surf.outputs:out>
  def Shader "surf" {{
   uniform token info:id = "ND_open_pbr_surface_surfaceshader"
   color3f inputs:base_color = (0.5, 0.5, 0.5)
   float inputs:specular_weight = 0
   token outputs:out
  }}
 }}
 def Material "glass" {{
  token outputs:mtlx:surface.connect = </mtl/glass/surf.outputs:out>
  def Shader "surf" {{
   uniform token info:id = "ND_open_pbr_surface_surfaceshader"
   float inputs:transmission_weight = 1
   float inputs:specular_roughness = 0
   float inputs:specular_ior = 1.376
   token outputs:out
  }}
 }}
}}
"#,
        hdr.display()
    );
    let file = dir.join("s.usda");
    std::fs::write(&file, scene).unwrap();
    let s = Session::load_usd(&file, &SessionOptions::default(), &mut |_| {}).expect("loads");
    let mut settings = s.settings_for(RenderSettings::default());
    settings.spp = 256;
    let view = rray_usd::view_from_usd(s.camera(None).expect("a camera"), W, H);
    let out = s.render(view, None, W, H, &settings, Some(4), &mut |_| {}).expect("renders").linear;
    let _ = std::fs::remove_dir_all(&dir);
    let (mut sum, mut n) = (0.0f64, 0.0);
    for y in H / 2 - 3..H / 2 + 3 {
        for x in W / 2 - 3..W / 2 + 3 {
            let p = &out[(y * W + x) * 4..][..3];
            sum += ((p[0] + p[1] + p[2]) / 3.0) as f64;
            n += 1.0;
        }
    }
    (sum / n) as f32
}

#[test]
fn the_dim_side_of_an_hdri_lights_what_is_behind_glass() {
    let open = render(false);
    let behind = render(true);
    eprintln!("inner ball: {open:.4} in the open, {behind:.4} behind glass");
    assert!(open > 0.02, "the dim sky lights the ball in the open: {open}");
    // The glass takes its Fresnel share off, twice (a few percent), and
    // refraction moves what is seen a little: close, not black
    let ratio = behind / open;
    assert!((0.75..1.1).contains(&ratio), "behind glass {behind}, in the open {open} (ratio {ratio:.3})");
}

