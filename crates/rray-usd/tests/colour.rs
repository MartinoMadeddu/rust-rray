//! A DomeLight's HDRI read through the OCIO config, as Arnold given Imago's
//! config reads it: Auto, a float file is in the rendering space (ACEScg, not
//! converted); tagged `lin_rec709`, converted to ACEScg.

use rray_render::render::RenderSettings;
use rray_usd::session::{Session, SessionOptions};

const TEXEL: [f32; 3] = [0.8, 0.3, 0.1];

/// The camera sees only the dome: its middle pixel.
fn sky(colour_space: Option<&str>) -> [f32; 3] {
    let dir = std::env::temp_dir().join(format!("rray-colour-{}-{}", std::process::id(), colour_space.unwrap_or("auto").replace(' ', "_")));
    std::fs::create_dir_all(&dir).unwrap();
    let hdr = dir.join("flat.hdr");
    let img = image::Rgb32FImage::from_fn(8, 4, |_, _| image::Rgb(TEXEL));
    image::DynamicImage::ImageRgb32F(img).save(&hdr).unwrap();
    let meta = colour_space.map(|c| format!(" ( colorSpace = \"{c}\" )")).unwrap_or_default();
    let scene = format!(
        r#"#usda 1.0
(upAxis = "Y")
def Camera "cam" {{ }}
def DomeLight "sky" {{ asset inputs:texture:file = @{}@{meta} }}
def RenderSettings "rs" {{ int2 resolution = (8, 8) rel camera = </cam> }}
"#,
        hdr.display()
    );
    let file = dir.join("s.usda");
    std::fs::write(&file, scene).unwrap();
    let s = Session::load_usd(&file, &SessionOptions::default(), &mut |_| {}).expect("loads");
    let mut settings = s.settings_for(RenderSettings::default());
    settings.spp = 1;
    let view = rray_usd::view_from_usd(s.camera(None).expect("a camera"), 8, 8);
    let out = s.render(view, None, 8, 8, &settings, Some(1), &mut |_| {}).expect("renders");
    let k = (4 * 8 + 4) * 4;
    [out.linear[k], out.linear[k + 1], out.linear[k + 2]]
}

fn near(a: [f32; 3], b: [f32; 3]) -> bool {
    // Radiance HDR keeps 8 bits of mantissa: about half a percent
    (0..3).all(|i| (a[i] - b[i]).abs() < 0.02 * b[i].max(0.25))
}

#[test]
fn an_hdri_is_read_as_the_config_says() {
    let auto = sky(None);
    assert!(near(auto, TEXEL), "Auto: as it is (ACEScg), got {auto:?}");
    let tagged = sky(Some("lin_rec709"));
    let m = rray_color::space::to_f32(&rray_color::conversion(rray_color::ColorSpace::LinRec709, rray_color::ColorSpace::AcesCg));
    let want = [0, 1, 2].map(|r| m[r][0] * TEXEL[0] + m[r][1] * TEXEL[1] + m[r][2] * TEXEL[2]);
    assert!(near(tagged, want), "lin_rec709: to ACEScg, got {tagged:?}, want {want:?}");
}
