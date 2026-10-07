//! Transforms: xformOps, matrix conversions, placing geometry.

use crate::*;

impl<'s> Ctx<'s> {
    // ----- transforms ------------------------------------------------------

    pub(crate) fn local_xform(&self, prim: &Prim) -> (M4, bool) {
        let ops: Vec<String> = match self.attr(prim, "xformOpOrder") {
            Some(Value::TokenVec(v)) => v.iter().map(|t| t.as_str().to_string()).collect(),
            Some(Value::StringVec(v)) => v,
            _ => return (M4::identity(), false),
        };
        let mut m = M4::identity();
        let mut reset = false;
        for op in &ops {
            if op == "!resetXformStack!" {
                reset = true;
                m = M4::identity();
                continue;
            }
            let (inverse, name) = match op.strip_prefix("!invert!") {
                Some(n) => (true, n),
                None => (false, op.as_str()),
            };
            let Some(val) = self.attr(prim, name) else { continue };
            let kind = name.split(':').nth(1).unwrap_or("");
            let Some(mut om) = op_matrix(kind, val) else { continue };
            if inverse {
                om = om.try_inverse().unwrap_or(om);
            }
            // Column-vector convention: the first op in xformOpOrder is outermost
            m *= om;
        }
        (m, reset)
    }
}

/// gf matrices are row-major with row vectors; nalgebra here uses column vectors.
pub(crate) fn gf_to_col(m: gf::Matrix4d) -> M4 {
    M4::from_row_slice(&m.0).transpose()
}

pub(crate) fn quat_matrix(v: Value) -> Option<M4> {
    let v = match v {
        Value::Quatf(_) => v,
        other => other.coerce_to_kind(ValueKind::Quatf).ok()?,
    };
    match v {
        Value::Quatf(q) => Some(gf_to_col(gf::Matrix4d::from_quat(q))),
        _ => None,
    }
}

/// Authored quaternion array components, in the order openusd's `from_quat`
/// takes them (real, i, j, k). The values are `f32` (half-precision `quath`
/// converts exactly), so the `f64` widening is exact too.
pub(crate) fn quat_components(v: Value) -> Option<Vec<[f64; 4]>> {
    let v = match v {
        Value::QuatfVec(_) => v,
        other => other.coerce_to_kind(ValueKind::QuatfVec).ok()?,
    };
    match v {
        Value::QuatfVec(qs) => Some(qs.into_iter().map(<[f64; 4]>::from).collect()),
        _ => None,
    }
}

/// Rotation matrix of a (real, i, j, k) quaternion, by openusd's own conversion.
/// The direct import and the scene layer both use this, so instance rotations
/// come out bit-identical.
pub(crate) fn quat_wxyz_matrix(q: [f64; 4]) -> M4 {
    gf_to_col(gf::Matrix4d::from_quat(q))
}

pub(crate) fn quat_matrices(v: Value) -> Option<Vec<M4>> {
    Some(quat_components(v)?.into_iter().map(quat_wxyz_matrix).collect())
}

pub(crate) fn rot_axis(axis: char, deg: f64) -> M4 {
    let a = match axis {
        'X' => Vector3::x_axis(),
        'Y' => Vector3::y_axis(),
        _ => Vector3::z_axis(),
    };
    Rotation3::from_axis_angle(&a, deg.to_radians()).to_homogeneous()
}

pub(crate) fn op_matrix(kind: &str, v: Value) -> Option<M4> {
    let t = |x: f64, y: f64, z: f64| M4::new_translation(&Vector3::new(x, y, z));
    let s = |x: f64, y: f64, z: f64| M4::new_nonuniform_scaling(&Vector3::new(x, y, z));
    Some(match kind {
        "translate" => {
            let p = vec3_f64(v)?;
            t(p[0], p[1], p[2])
        }
        "translateX" => t(scalar(v)?, 0.0, 0.0),
        "translateY" => t(0.0, scalar(v)?, 0.0),
        "translateZ" => t(0.0, 0.0, scalar(v)?),
        "scale" => {
            let p = vec3_f64(v)?;
            s(p[0], p[1], p[2])
        }
        "scaleX" => s(scalar(v)?, 1.0, 1.0),
        "scaleY" => s(1.0, scalar(v)?, 1.0),
        "scaleZ" => s(1.0, 1.0, scalar(v)?),
        "rotateX" => rot_axis('X', scalar(v)?),
        "rotateY" => rot_axis('Y', scalar(v)?),
        "rotateZ" => rot_axis('Z', scalar(v)?),
        k if k.len() == 9 && k.starts_with("rotate") => {
            // rotateXYZ etc.: first letter is applied first
            let a = vec3_f64(v)?;
            let mut r = M4::identity();
            for ch in k[6..].chars() {
                let ang = match ch {
                    'X' => a[0],
                    'Y' => a[1],
                    _ => a[2],
                };
                r = rot_axis(ch, ang) * r;
            }
            r
        }
        "orient" => quat_matrix(v)?,
        "transform" => match v {
            Value::Matrix4d(m) => gf_to_col(m),
            _ => return None,
        },
        _ => return None,
    })
}

// ---------------------------------------------------------------------------
// Geometry helpers
// ---------------------------------------------------------------------------

/// Column-convention 4×4 → row-major 3×4 (the top three rows).
pub(crate) fn to_rows(m: &M4) -> [f32; 12] {
    std::array::from_fn(|i| m[(i / 4, i % 4)] as f32)
}

pub(crate) fn from_rows(r: &[f32; 12]) -> M4 {
    M4::new(
        r[0] as f64, r[1] as f64, r[2] as f64, r[3] as f64,
        r[4] as f64, r[5] as f64, r[6] as f64, r[7] as f64,
        r[8] as f64, r[9] as f64, r[10] as f64, r[11] as f64,
        0.0, 0.0, 0.0, 1.0,
    )
}

pub(crate) fn xf_point(m: &M4, p: [f32; 3]) -> P3 {
    let v = m * Vector4::new(p[0] as f64, p[1] as f64, p[2] as f64, 1.0);
    let w = if v.w.abs() > 1e-12 { v.w } else { 1.0 };
    P3::new((v.x / w) as f32, (v.y / w) as f32, (v.z / w) as f32)
}

pub(crate) fn normal_matrix(m: &M4) -> Matrix3<f64> {
    let m3: Matrix3<f64> = m.fixed_view::<3, 3>(0, 0).into_owned();
    m3.try_inverse().map(|i| i.transpose()).unwrap_or(m3)
}

pub(crate) fn xf_normal(nm: &Matrix3<f64>, n: V3) -> V3 {
    let v = nm * Vector3::new(n.x as f64, n.y as f64, n.z as f64);
    V3::new(v.x as f32, v.y as f32, v.z as f32)
}

pub(crate) fn transform_geom(g: &Geom, m: &M4, nm: &Matrix3<f64>) -> Option<Geom> {
    match g {
        Geom::Triangle { a, e1, e2, vn, uv, .. } => {
            let b = a + e1;
            let c = a + e2;
            let vn = vn.map(|ns| ns.map(|n| xf_normal(nm, n)));
            Geom::triangle_uv(xf_point(m, [a.x, a.y, a.z]), xf_point(m, [b.x, b.y, b.z]), xf_point(m, [c.x, c.y, c.z]), vn, *uv)
        }
        Geom::Sphere { center, radius } => {
            // Non-uniform scale is approximated by the average (cube-root) scale
            let s = m.fixed_view::<3, 3>(0, 0).determinant().abs().cbrt() as f32;
            Some(Geom::Sphere { center: xf_point(m, [center.x, center.y, center.z]), radius: radius * s })
        }
    }
}
