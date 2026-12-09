//! Light path expressions: each matches the built-in AOV it stands for,
//! light groups split the light, and they add up to the beauty.

use rray_render::film::{Aov, AovImage};
use rray_render::render::RenderSettings;
use rray_usd::session::{Session, SessionOptions};

/// The AOV test's scene, its key light grouped `key` (Arnold's attribute),
/// a fill light grouped `fill` (Rray's), the dome by its name, `sky`.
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
 string primvars:arnold:aov = "key"
 double3 xformOp:translate = (0, 4, 2) uniform token[] xformOpOrder = ["xformOp:translate"] }
def RectLight "fill" { float inputs:intensity = 8 float inputs:width = 1 float inputs:height = 1
 string rray:lightGroup = "fill"
 double3 xformOp:translate = (-3, 2, 2) uniform token[] xformOpOrder = ["xformOp:translate"] }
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

fn render(lpes: &[(&str, &str)], aovs: &[Aov]) -> (Vec<f32>, Vec<AovImage>) {
    let dir = std::env::temp_dir().join(format!("rray-lpe-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("lpe.usda");
    std::fs::write(&file, SCENE).unwrap();
    let s = Session::load_usd(&file, &SessionOptions::default(), &mut |_| {}).expect("loads");
    let mut settings = s.settings_for(RenderSettings::default());
    settings.spp = 4;
    settings.aovs = aovs.to_vec();
    settings.lpes = lpes.iter().map(|(n, e)| (n.to_string(), e.to_string())).collect();
    let view = rray_usd::view_from_usd(s.camera(None).expect("a camera"), W, H);
    let out = s.render(view, None, W, H, &settings, Some(2), &mut |_| {}).expect("renders");
    (out.linear, out.aovs)
}

fn named<'a>(aovs: &'a [AovImage], name: &str) -> &'a [f32] {
    &aovs.iter().find(|i| i.name == name).unwrap_or_else(|| panic!("{name} asked for")).data
}

/// The largest difference between `a` (RGB, or RGBA with `stride` 4) and the
/// sum of `parts`, relative to 1 or the value.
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

#[test]
fn expressions_match_the_aovs_they_stand_for() {
    let lpes = [
        ("all", "C.*"),
        ("diff", "C<RD>.*"),
        ("spec", "C<RS[^'coat''sheen']>.*"),
        ("coat", "C<RS'coat'>.*"),
        ("emit", "C[LO]"),
        ("bg", "CB"),
        ("direct", "C.[LO]"),
        ("indirect", "C..+[LO]"),
    ];
    let builtin = [Aov::Diffuse, Aov::Specular, Aov::Coat, Aov::Emission, Aov::Background, Aov::Direct, Aov::Indirect];
    let (beauty, aovs) = render(&lpes, &builtin);
    assert_eq!(aovs.len(), builtin.len() + lpes.len());
    let d = off(&beauty, 4, &[named(&aovs, "all")]);
    assert!(d < 1e-3, "C.* off the beauty by {d}");
    for (lpe, aov) in ["diff", "spec", "coat", "emit", "bg", "direct", "indirect"].iter().zip(builtin) {
        let want = named(&aovs, aov.name());
        let d = off(want, 3, &[named(&aovs, lpe)]);
        assert!(d < 1e-3, "{lpe} off {} by {d}", aov.name());
        assert!(want.iter().sum::<f32>() > 0.0, "{} is black: nothing tested", aov.name());
    }
}

#[test]
fn light_groups_split_the_light() {
    let lpes = [("key", "C.*<L.'key'>"), ("fill", "C.*<L.'fill'>"), ("rest", "C.*<L.'sky'>"), ("emit", "C.*O"), ("bg", "CB")];
    let (beauty, aovs) = render(&lpes, &[]);
    for g in ["key", "fill", "rest"] {
        assert!(named(&aovs, g).iter().sum::<f32>() > 0.0, "{g} is black");
    }
    let parts: Vec<&[f32]> = lpes.iter().map(|l| named(&aovs, l.0)).collect();
    let d = off(&beauty, 4, &parts);
    assert!(d < 1e-3, "light groups off the beauty by {d}");
}

#[test]
fn the_stage_asks_for_them_by_render_vars() {
    let dir = std::env::temp_dir().join(format!("rray-lpe-vars-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("vars.usda");
    let vars = r#"
def Scope "Render" {
 def RenderSettings "settings" { rel products = </Render/product> rel camera = </cam> }
 def RenderProduct "product" { rel orderedVars = [</Render/vars/keyLight>, </Render/vars/bad>] }
 def Scope "vars" {
  def RenderVar "keyLight" { uniform token sourceType = "lpe" string sourceName = "C.*<L.'key'>" }
  def RenderVar "bad" { uniform token sourceType = "lpe" string sourceName = "C<RD" }
 }
}
"#;
    std::fs::write(&file, format!("{SCENE}{vars}")).unwrap();
    let s = Session::load_usd(&file, &SessionOptions::default(), &mut |_| {}).expect("loads");
    let rs = s.render_settings.as_ref().expect("a RenderSettings prim");
    let mut settings = RenderSettings::default();
    let applied = rray_usd::apply_render_settings(rs, &mut settings, &|_| false);
    assert_eq!(settings.lpes, vec![("keyLight".to_string(), "C.*<L.'key'>".to_string())]);
    assert!(applied.iter().any(|a| a.starts_with("LPE bad left out")), "{applied:?}");
}
