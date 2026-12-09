//! The Light Groups AOV: one AOV per light group, named after the group or,
//! with none, after the light; with emission's, they add up to the beauty.

use rray_render::film::{Aov, AovImage};
use rray_render::render::RenderSettings;
use rray_usd::session::{Session, SessionOptions};

/// The AOV test's scene, with a fill light grouped `softbox`: the key light
/// and the dome (`sky`) have no group.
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
def RectLight "fill" { float inputs:intensity = 8 float inputs:width = 1 float inputs:height = 1
 string rray:lightGroup = "softbox"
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

fn render(aovs: &[Aov]) -> (Vec<f32>, Vec<AovImage>) {
    let dir = std::env::temp_dir().join(format!("rray-light-groups-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("groups.usda");
    std::fs::write(&file, SCENE).unwrap();
    let s = Session::load_usd(&file, &SessionOptions::default(), &mut |_| {}).expect("loads");
    let mut settings = s.settings_for(RenderSettings::default());
    settings.spp = 4;
    settings.aovs = aovs.to_vec();
    let view = rray_usd::view_from_usd(s.camera(None).expect("a camera"), W, H);
    let out = s.render(view, None, W, H, &settings, Some(2), &mut |_| {}).expect("renders");
    (out.linear, out.aovs)
}

#[test]
fn light_groups_are_named_and_add_up_to_the_beauty() {
    let (beauty, aovs) = render(&[Aov::LightGroups]);
    let names: Vec<&str> = aovs.iter().map(|a| a.name.as_str()).collect();
    assert_eq!(names, ["key", "softbox", "sky", "emission"]);
    for a in &aovs {
        assert!(a.data.iter().sum::<f32>() > 0.0, "{} is black", a.name);
    }
    let mut worst = 0.0f32;
    for p in 0..W * H {
        for c in 0..3 {
            let sum: f32 = aovs.iter().map(|a| a.data[p * 3 + c]).sum();
            let want = beauty[p * 4 + c];
            worst = worst.max((sum - want).abs() / want.abs().max(1.0));
        }
    }
    assert!(worst < 1e-3, "light groups off the beauty by {worst}");
}

#[test]
fn a_name_taken_by_another_aov_is_told_apart() {
    let (_, aovs) = render(&[Aov::Emission, Aov::LightGroups]);
    let names: Vec<&str> = aovs.iter().map(|a| a.name.as_str()).collect();
    assert_eq!(names, ["emission", "key", "softbox", "sky", "emission_group"]);
}
