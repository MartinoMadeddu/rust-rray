//! Live edits give the image a load of the edited scene gives.

use rray_render::render::RenderSettings;
use rray_usd::session::{Session, SessionOptions};
use rray_usd::{LiveEdit, LiveValue};

/// A floor, a ball at `ball` (x), a mesh box, a sphere light of `intensity`.
fn scene(ball: f64, intensity: f64, box_visible: bool) -> String {
    scene_with(ball, intensity, box_visible, 0.0)
}

/// The same, the floor at height `floor`.
fn scene_with(ball: f64, intensity: f64, box_visible: bool, floor: f64) -> String {
    format!(
        r#"#usda 1.0
(upAxis = "Y")
def Camera "cam" {{ double3 xformOp:translate = (0, 2, 8)
 uniform token[] xformOpOrder = ["xformOp:translate"] }}
def Xform "set" {{
 def Mesh "floor" {{ int[] faceVertexCounts=[4] int[] faceVertexIndices=[0,1,2,3]
  point3f[] points=[(-6,{floor},6),(6,{floor},6),(6,{floor},-6),(-6,{floor},-6)] }}
 def Sphere "ball" {{ double radius = 0.8
  double3 xformOp:translate = ({ball}, 0.8, 0)
  uniform token[] xformOpOrder = ["xformOp:translate"] }}
 def Mesh "box" {{ int[] faceVertexCounts=[4] int[] faceVertexIndices=[0,1,2,3]
  point3f[] points=[(1,0,-1),(2.5,0,-1),(2.5,1.5,-1),(1,1.5,-1)]
  token visibility = "{vis}" }}
}}
def SphereLight "key" {{
 float inputs:intensity = {intensity}
 float inputs:radius = 0.3
 double3 xformOp:translate = (0, 5, 2)
 uniform token[] xformOpOrder = ["xformOp:translate"]
}}
"#,
        vis = if box_visible { "inherited" } else { "invisible" }
    )
}

fn load(text: &str, name: &str, live: bool) -> Session {
    let dir = std::env::temp_dir().join(format!("rray-live-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join(name);
    std::fs::write(&file, text).unwrap();
    Session::load_usd(&file, &SessionOptions { live, ..Default::default() }, &mut |_| {}).expect("loads")
}

fn render(s: &Session) -> Vec<f32> {
    let (w, h) = (48, 32);
    let mut settings = s.settings_for(RenderSettings::default());
    settings.spp = 4;
    let view = rray_usd::view_from_usd(s.camera(None).expect("a camera"), w, h);
    s.render(view, None, w, h, &settings, Some(2), &mut |_| {}).expect("renders").linear
}

fn differs(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn edits_match_a_load_of_the_edited_scene() {
    let mut live = load(&scene(-1.5, 40.0, true), "before.usda", true);
    assert!(live.is_live());
    let translate = |x: f64| [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [x, 0.8, 0.0, 1.0]];
    let edits = vec![
        LiveEdit::Transform { path: "/set/ball".into(), rows: translate(0.5) },
        LiveEdit::Attributes { path: "/key".into(), values: vec![("inputs:intensity".into(), LiveValue::Float(90.0))] },
        LiveEdit::Visible { path: "/set/box".into(), visible: false },
    ];
    assert_eq!(live.apply(&edits), Ok(true));
    let loaded = load(&scene(0.5, 90.0, false), "after.usda", false);
    let (a, b) = (render(&live), render(&loaded));
    let d = differs(&a, &b);
    assert!(d < 1e-3, "live and loaded differ by {d}");
    // And the edits did something
    let before = render(&load(&scene(-1.5, 40.0, true), "again.usda", false));
    assert!(differs(&before, &a) > 0.05);
}

#[test]
fn what_it_cannot_take_asks_for_a_load() {
    let mut live = load(&scene(0.0, 40.0, true), "cannot.usda", true);
    assert_eq!(live.apply(&[LiveEdit::Attributes { path: "/set/ball".into(), values: vec![] }]), Ok(false));
    assert_eq!(live.apply(&[LiveEdit::Transform { path: "/nowhere".into(), rows: [[0.0; 4]; 4] }]), Ok(false));
    let mut not_live = load(&scene(0.0, 40.0, true), "not.usda", false);
    assert_eq!(not_live.apply(&[LiveEdit::Settings(vec![])]), Ok(false));
}

#[test]
fn a_mesh_s_points_and_primvars_are_built_again() {
    let mut live = load(&scene(0.0, 40.0, true), "points.usda", true);
    let raised = std::sync::Arc::new(vec![[-6.0, 0.4, 6.0], [6.0, 0.4, 6.0], [6.0, 0.4, -6.0], [-6.0, 0.4, -6.0]]);
    assert_eq!(live.apply(&[LiveEdit::Points { path: "/set/floor".into(), points: raised }]), Ok(true));
    let loaded = load(&scene_with(0.0, 40.0, true, 0.4), "points_after.usda", false);
    let d = differs(&render(&live), &render(&loaded));
    assert!(d < 1e-3, "live and loaded differ by {d}");
    // A primvar of the renderer's user data: taken, the mesh built again
    let pv = rray_usd::LivePrimvar {
        name: "weight".into(),
        interpolation: rray_usd::LiveInterp::Vertex,
        values: rray_usd::LiveValues::Float(std::sync::Arc::new(vec![0.0, 0.5, 1.0, 0.5])),
    };
    assert_eq!(live.apply(&[LiveEdit::Primvars { path: "/set/floor".into(), primvars: vec![pv] }]), Ok(true));
    // A sphere is not a mesh it can build again
    let pts = std::sync::Arc::new(vec![[0.0; 3]]);
    assert_eq!(live.apply(&[LiveEdit::Points { path: "/set/ball".into(), points: pts }]), Ok(false));
}

/// A ball bound to a UsdPreviewSurface of `color`.
fn material_scene(color: (f32, f32, f32)) -> String {
    format!(
        r#"#usda 1.0
(upAxis = "Y")
def Camera "cam" {{ double3 xformOp:translate = (0, 1, 6)
 uniform token[] xformOpOrder = ["xformOp:translate"] }}
def Sphere "ball" ( prepend apiSchemas = ["MaterialBindingAPI"] ) {{ double radius = 1
 double3 xformOp:translate = (0, 1, 0)
 uniform token[] xformOpOrder = ["xformOp:translate"]
 rel material:binding = </mtl/red> }}
def Scope "mtl" {{
 def Material "red" {{
  token outputs:surface.connect = </mtl/red/surface.outputs:surface>
  def Shader "surface" {{
   uniform token info:id = "UsdPreviewSurface"
   color3f inputs:diffuseColor = ({r}, {g}, {b})
   float inputs:roughness = 0.5
   token outputs:surface
  }}
 }}
}}
def SphereLight "key" {{ float inputs:intensity = 40
 double3 xformOp:translate = (2, 4, 3)
 uniform token[] xformOpOrder = ["xformOp:translate"] }}
"#,
        r = color.0,
        g = color.1,
        b = color.2
    )
}

#[test]
fn a_shader_input_compiles_its_material_again() {
    let mut live = load(&material_scene((0.8, 0.1, 0.1)), "mat.usda", true);
    let edit = LiveEdit::Attributes { path: "/mtl/red/surface".into(), values: vec![("inputs:diffuseColor".into(), LiveValue::Floats(vec![0.1, 0.2, 0.8]))] };
    assert_eq!(live.apply(&[edit]), Ok(true));
    let loaded = load(&material_scene((0.1, 0.2, 0.8)), "mat_after.usda", false);
    let d = differs(&render(&live), &render(&loaded));
    assert!(d < 1e-3, "live and loaded differ by {d}");
    // An input set for the first time: added, live too (0.3.23)
    let new = LiveEdit::Attributes { path: "/mtl/red/surface".into(), values: vec![("inputs:clearcoat".into(), LiveValue::Float(1.0))] };
    assert_eq!(live.apply(&[new]), Ok(true));
}

/// A material with the universal surface (UsdPreviewSurface, red) and a
/// MaterialX one over it (green), as Imago makes over a file's material at
/// the same path: the MaterialX one is rendered, as a renderer's own context
/// comes before the universal in USD.
#[test]
fn a_material_s_materialx_surface_comes_before_its_universal_one() {
    let text = material_scene((1.0, 0.0, 0.0)).replace(
        "  token outputs:surface.connect = </mtl/red/surface.outputs:surface>",
        r#"  token outputs:surface.connect = </mtl/red/surface.outputs:surface>
  token outputs:mtlx:surface.connect = </mtl/red/green.outputs:out>
  def Shader "green" {
   uniform token info:id = "ND_standard_surface_surfaceshader"
   float inputs:base = 1
   color3f inputs:base_color = (0, 1, 0)
   float inputs:specular = 0
   token outputs:out
  }"#,
    );
    let img = render(&load(&text, "contexts.usda", false));
    let (r, g) = img.chunks_exact(4).fold((0.0, 0.0), |(r, g), p| (r + p[0], g + p[1]));
    assert!(g > 5.0 * r, "rendered the universal surface: red {r}, green {g}");
}
