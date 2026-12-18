//! Curves deforming during the shutter blur, as meshes do: a vertical
//! curve whose points move one unit sideways between two frames smears into
//! a band across that unit with the shutter open, and stays a line with it
//! closed.

use rray_render::render::RenderSettings;
use rray_usd::session::{Session, SessionOptions};

const W: usize = 80;
const H: usize = 40;

/// The middle row, each pixel's value (mean of R, G, B).
fn render(shutter: (f64, f64)) -> Vec<f32> {
    let dir = std::env::temp_dir().join(format!("rray-curve-blur-{}-{}", std::process::id(), shutter.1));
    std::fs::create_dir_all(&dir).unwrap();
    let scene = r#"#usda 1.0
(upAxis = "Y" startTimeCode = 1 endTimeCode = 2)
def Camera "cam" { double3 xformOp:translate = (0.5, 0, 6) uniform token[] xformOpOrder = ["xformOp:translate"] float focalLength = 35 }
def RenderSettings "rs" { int2 resolution = (80, 40) rel camera = </cam> }
def BasisCurves "hair" {
 uniform token type = "linear"
 int[] curveVertexCounts = [2]
 point3f[] points.timeSamples = { 1: [(0, -1, 0), (0, 1, 0)], 2: [(1, -1, 0), (1, 1, 0)] }
 float[] widths = [0.05]
}
"#;
    let file = dir.join("s.usda");
    std::fs::write(&file, scene).unwrap();
    let opts = SessionOptions { time: Some(1.0), shutter: Some(shutter), ..Default::default() };
    let s = Session::load_usd(&file, &opts, &mut |_| {}).expect("loads");
    let mut settings = s.settings_for(RenderSettings::default());
    settings.spp = 256;
    // As the command line does: on when the shutter is open
    settings.motion_blur = shutter.1 > shutter.0;
    // Every pixel its every sample: adaptive sampling stops a pixel whose first
    // samples agree, and a thin curve crossing it fast is in few of them
    settings.adaptive = false;
    let view = rray_usd::view_from_usd(s.camera(None).expect("a camera"), W, H);
    let out = s.render(view, None, W, H, &settings, Some(4), &mut |_| {}).expect("renders").linear;
    let _ = std::fs::remove_dir_all(&dir);
    let y = H / 2;
    (0..W).map(|x| { let p = &out[(y * W + x) * 4..][..3]; (p[0] + p[1] + p[2]) / 3.0 }).collect()
}

#[test]
fn moving_curves_blur() {
    let still = render((0.0, 0.0));
    let moving = render((0.0, 1.0));
    // The default sky lights it, behind it too: the curve is a dip in the
    // sky's value. Pixels it covers at all, and its deepest
    let sky = still[0];
    let covered = |row: &[f32]| row.iter().filter(|&&v| (v - sky).abs() > 0.004).count();
    let total = |row: &[f32]| row.iter().map(|v| (v - sky).abs()).sum::<f32>();
    let peak = |row: &[f32]| row.iter().map(|v| (v - sky).abs()).fold(0.0f32, f32::max);
    eprintln!(
        "still: {} px, deepest {:.3}, total {:.3}; moving: {} px, deepest {:.3}, total {:.3}",
        covered(&still),
        peak(&still),
        total(&still),
        covered(&moving),
        peak(&moving),
        total(&moving)
    );
    assert!(covered(&still) > 0 && covered(&still) <= 4, "a thin line still: {still:?}");
    // One unit at 6 units with a 35 mm lens across 80 pixels is about 22:
    // the band covers most of them, each far fainter than the line
    assert!(covered(&moving) >= 15, "smeared sideways: {moving:?}");
    assert!(peak(&moving) < peak(&still) * 0.3, "fainter where smeared: {} vs {}", peak(&moving), peak(&still));
    // Spread, not lost: the curve darkens the row as much in all
    let ratio = total(&moving) / total(&still);
    assert!((0.7..1.3).contains(&ratio), "as much in all: {ratio:.2}");
}
