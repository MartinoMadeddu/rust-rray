//! Dwivedi guiding changes how a subsurface walk finds its way out, not what
//! it brings back: a skin-like sphere rendered with and without it comes out
//! as bright, channel by channel.

use rray_render::render::RenderSettings;
use rray_usd::session::{Session, SessionOptions};

const W: usize = 64;
const H: usize = 48;

fn render(guided: bool) -> Vec<f32> {
    render_at(guided, 64)
}

fn render_at(guided: bool, spp: u32) -> Vec<f32> {
    let scale: f32 = std::env::var("SSS_SCALE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.3);
    let thin = std::env::var("SSS_THIN").is_ok();
    let squash = if thin { "(1, 1, 0.06)" } else { "(1, 1, 1)" };
    let sun = if thin { "(-10, 175, 0)" } else { "(-20, 40, 0)" };
    let scene = format!(
        r#"#usda 1.0
(upAxis = "Y")
def Camera "cam" {{ double3 xformOp:translate = (0, 0, 3.2) uniform token[] xformOpOrder = ["xformOp:translate"] float focalLength = 35 }}
def DistantLight "sun" {{ float inputs:intensity = 3 float inputs:angle = 2 float3 xformOp:rotateXYZ = {sun} uniform token[] xformOpOrder = ["xformOp:rotateXYZ"] }}
def RenderSettings "rs" {{ int2 resolution = ({W}, {H}) bool rray:defaultLight = 0 rel camera = </cam> }}
def Sphere "ball" ( prepend apiSchemas = ["MaterialBindingAPI"] ) {{
 double radius = 1
 float3 xformOp:scale = {squash}
 uniform token[] xformOpOrder = ["xformOp:scale"]
 rel material:binding = </mtl/skin>
}}
def Scope "mtl" {{
 def Material "skin" {{
  token outputs:mtlx:surface.connect = </mtl/skin/surf.outputs:out>
  def Shader "surf" {{
   uniform token info:id = "ND_standard_surface_surfaceshader"
   float inputs:base = 1
   color3f inputs:base_color = (0.8, 0.5, 0.4)
   float inputs:specular = 0
   float inputs:subsurface = 1
   color3f inputs:subsurface_color = (0.8, 0.5, 0.4)
   color3f inputs:subsurface_radius = (1, 0.4, 0.2)
   float inputs:subsurface_scale = {scale}
   token outputs:out
  }}
 }}
}}
"#
    );
    let dir = std::env::temp_dir().join(format!("rray-sss-guiding-{}-{guided}-{spp}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("s.usda");
    std::fs::write(&file, scene).unwrap();
    let s = Session::load_usd(&file, &SessionOptions::default(), &mut |_| {}).expect("loads");
    let mut settings = s.settings_for(RenderSettings::default());
    settings.spp = std::env::var("SSS_SPP").ok().and_then(|v| v.parse().ok()).unwrap_or(spp) as _;
    settings.subsurface_guiding = guided;
    let view = rray_usd::view_from_usd(s.camera(None).expect("a camera"), W, H);
    let out = s.render(view, None, W, H, &settings, Some(4), &mut |_| {}).expect("renders").linear;
    let _ = std::fs::remove_dir_all(&dir);
    out
}

#[test]
fn guiding_keeps_the_subsurface_as_bright() {
    let sum = |img: &[f32]| {
        img.chunks_exact(4)
            .filter(|p| p[3] > 0.99)
            .fold([0.0f64; 3], |a, p| [a[0] + p[0] as f64, a[1] + p[1] as f64, a[2] + p[2] as f64])
    };
    let classic = sum(&render(false));
    let guided = sum(&render(true));
    for c in 0..3 {
        assert!(classic[c] > 1.0, "{classic:?}");
        let ratio = guided[c] / classic[c];
        eprintln!("channel {c}: guided / classic {ratio:.4}");
        assert!((ratio - 1.0).abs() < 0.04, "channel {c}: guided {guided:?} classic {classic:?}");
    }
}

/// How much nearer a reference each gets at a few samples (printed; run by
/// hand with `--ignored --nocapture`; `SSS_SCALE=3` for a longer radius,
/// `SSS_THIN=1` for a thin sheet lit from behind). Measured at 256 × 192:
/// 0.0734 classic, 0.0743 guided (scale 0.3); 0.0478, 0.0503 (3); thin,
/// 0.0758, 0.0776 (0.3) and 0.0702, 0.0701 (1).
#[test]
#[ignore]
fn guiding_noise() {
    let reference = render_at(true, 1024);
    let err = |img: &[f32]| {
        let (mut e, mut n) = (0.0f64, 0);
        for (a, b) in img.chunks_exact(4).zip(reference.chunks_exact(4)) {
            if b[3] > 0.99 {
                for c in 0..3 {
                    e += ((a[c] - b[c]) as f64).powi(2);
                }
                n += 3;
            }
        }
        (e / n as f64).sqrt()
    };
    let t = std::time::Instant::now();
    let classic = err(&render_at(false, 16));
    let tc = t.elapsed().as_secs_f64();
    let t = std::time::Instant::now();
    let guided = err(&render_at(true, 16));
    let tg = t.elapsed().as_secs_f64();
    println!("time: classic {tc:.2} s, guided {tg:.2} s");
    println!("16 spp RMS error: classic {classic:.5}, guided {guided:.5}");
}
