//! A smooth-shaded low-poly sphere, lit from the side, has the shadow edge of
//! the round sphere it stands for: not stepping face by face (the shadow
//! terminator).

use rray_render::render::RenderSettings;
use rray_usd::session::{Session, SessionOptions};

const W: usize = 160;
const H: usize = 120;

/// A UV sphere of `nu` × `nv` quads, its vertex normals the round sphere's.
fn mesh_sphere(nu: usize, nv: usize) -> String {
    let (mut pts, mut fv) = (vec![], vec![]);
    for j in 0..=nv {
        let th = std::f64::consts::PI * j as f64 / nv as f64;
        for i in 0..nu {
            let ph = std::f64::consts::TAU * i as f64 / nu as f64;
            pts.push(format!("({},{},{})", th.sin() * ph.cos(), th.cos(), th.sin() * ph.sin()));
        }
    }
    for j in 0..nv {
        for i in 0..nu {
            let (a, b) = (j * nu + i, j * nu + (i + 1) % nu);
            let (c, d) = ((j + 1) * nu + (i + 1) % nu, (j + 1) * nu + i);
            fv.extend([a, d, c, b].map(|k| k.to_string()));
        }
    }
    let pts = pts.join(",");
    format!(
        "def Mesh \"ball\" {{ uniform token subdivisionScheme = \"none\"\n int[] faceVertexCounts = [{}]\n int[] faceVertexIndices = [{}]\n point3f[] points = [{pts}]\n normal3f[] normals = [{pts}] ( interpolation = \"vertex\" ) }}\n",
        vec!["4"; nu * nv].join(","),
        fv.join(",")
    )
}

fn render(ball: &str) -> Vec<f32> {
    let scene = format!(
        r#"#usda 1.0
(upAxis = "Y")
def Camera "cam" {{ double3 xformOp:translate = (0, 0, 4) uniform token[] xformOpOrder = ["xformOp:translate"] float focalLength = 35 }}
def DistantLight "sun" {{ float inputs:intensity = 3 float inputs:angle = 0.5 float3 xformOp:rotateXYZ = (30, 100, 0) uniform token[] xformOpOrder = ["xformOp:rotateXYZ"] }}
def RenderSettings "rs" {{ int2 resolution = ({W}, {H}) bool rray:defaultLight = 0 rel camera = </cam> }}
{ball}"#
    );
    let dir = std::env::temp_dir().join(format!("rray-terminator-{}-{}", std::process::id(), ball.len()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("s.usda");
    std::fs::write(&file, scene).unwrap();
    let s = Session::load_usd(&file, &SessionOptions::default(), &mut |_| {}).expect("loads");
    let mut settings = s.settings_for(RenderSettings::default());
    settings.spp = 4;
    let view = rray_usd::view_from_usd(s.camera(None).expect("a camera"), W, H);
    s.render(view, None, W, H, &settings, Some(2), &mut |_| {}).expect("renders").linear
}

#[test]
fn a_smooth_low_poly_sphere_has_a_round_shadow_edge() {
    let exact = render("def Sphere \"ball\" { double radius = 1 }\n");
    let mesh = render(&mesh_sphere(16, 8));
    let lum = |p: &[f32]| (p[0] + p[1] + p[2]) / 3.0;
    let (mut wrong, mut lit) = (0, 0);
    for (e, m) in exact.chunks_exact(4).zip(mesh.chunks_exact(4)) {
        // Inside both outlines (the polygon's differs from the circle's)
        if e[3] < 0.99 || m[3] < 0.99 || lum(e) < 0.05 {
            continue;
        }
        lit += 1;
        wrong += (lum(m) < 0.005) as usize;
    }
    assert!(lit > 1000, "{lit}");
    // Refusing light below the flat faces left 139 pixels black, face by face
    assert!(wrong < 10, "{wrong} of {lit} lit pixels black on the mesh");
}
