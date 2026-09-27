//! `sdf::Value` → plain Rust conversions.

use crate::*;

// ---------------------------------------------------------------------------
// Value helpers (sdf::Value -> plain Rust)
// ---------------------------------------------------------------------------

pub(crate) fn tok(v: &Value) -> Option<String> {
    match v {
        Value::Token(t) => Some(t.as_str().to_string()),
        Value::String(s) => Some(s.clone()),
        _ => None,
    }
}

pub(crate) fn scalar(v: Value) -> Option<f64> {
    match v {
        Value::Float(f) => Some(f as f64),
        Value::Double(d) => Some(d),
        Value::Int(i) => Some(i as f64),
        Value::Int64(i) => Some(i as f64),
        Value::Uint(u) => Some(u as f64),
        Value::Bool(b) => Some(if b { 1.0 } else { 0.0 }),
        Value::Vec4f(p) => Some(p.x as f64),
        other => match other.coerce_to_kind(ValueKind::Double) {
            Ok(Value::Double(d)) => Some(d),
            _ => None,
        },
    }
}

pub(crate) fn vec3(v: Value) -> Option<[f32; 3]> {
    match v {
        Value::Vec3f(p) => Some([p.x, p.y, p.z]),
        Value::Vec3d(p) => Some([p.x as f32, p.y as f32, p.z as f32]),
        Value::Vec4f(p) => Some([p.x, p.y, p.z]),
        Value::Float(f) => Some([f; 3]),
        other => match other.coerce_to_kind(ValueKind::Vec3f) {
            Ok(Value::Vec3f(p)) => Some([p.x, p.y, p.z]),
            _ => None,
        },
    }
}

pub(crate) fn vec3_f64(v: Value) -> Option<[f64; 3]> {
    match v {
        Value::Vec3d(p) => Some([p.x, p.y, p.z]),
        other => vec3(other).map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]),
    }
}

pub(crate) fn vec3_array(v: Value) -> Option<Vec<[f32; 3]>> {
    match v {
        Value::Vec3fVec(a) => Some(a.iter().map(|p| [p.x, p.y, p.z]).collect()),
        Value::Vec3dVec(a) => Some(a.iter().map(|p| [p.x as f32, p.y as f32, p.z as f32]).collect()),
        other => match other.coerce_to_kind(ValueKind::Vec3fVec) {
            Ok(Value::Vec3fVec(a)) => Some(a.iter().map(|p| [p.x, p.y, p.z]).collect()),
            _ => None,
        },
    }
}

pub(crate) fn vec2_array(v: Value) -> Option<Vec<[f32; 2]>> {
    match v {
        Value::Vec2fVec(a) => Some(a.iter().map(|p| [p.x, p.y]).collect()),
        other => match other.coerce_to_kind(ValueKind::Vec2fVec) {
            Ok(Value::Vec2fVec(a)) => Some(a.iter().map(|p| [p.x, p.y]).collect()),
            _ => None,
        },
    }
}

pub(crate) fn int_array(v: Value) -> Option<Vec<i64>> {
    match v {
        Value::IntVec(a) => Some(a.into_iter().map(i64::from).collect()),
        Value::Int64Vec(a) => Some(a),
        Value::UintVec(a) => Some(a.into_iter().map(i64::from).collect()),
        Value::Uint64Vec(a) => Some(a.into_iter().map(|x| x as i64).collect()),
        _ => None,
    }
}

pub(crate) fn float_array(v: Value) -> Option<Vec<f32>> {
    match v {
        Value::FloatVec(a) => Some(a),
        Value::DoubleVec(a) => Some(a.into_iter().map(|x| x as f32).collect()),
        other => match other.coerce_to_kind(ValueKind::FloatVec) {
            Ok(Value::FloatVec(a)) => Some(a),
            _ => None,
        },
    }
}

/// Any USD value → [f32; 4] (floats broadcast, vec2 → xy, color3/vec3 → xyz1).
pub(crate) fn to_nv(v: Value) -> Option<Nv> {
    match v {
        Value::Float(f) => Some([f; 4]),
        Value::Double(d) => Some([d as f32; 4]),
        Value::Int(i) => Some([i as f32; 4]),
        Value::Bool(b) => Some([if b { 1.0 } else { 0.0 }; 4]),
        Value::Vec2f(p) => Some([p.x, p.y, 0.0, 0.0]),
        Value::Vec3f(p) => Some([p.x, p.y, p.z, 1.0]),
        Value::Vec3d(p) => Some([p.x as f32, p.y as f32, p.z as f32, 1.0]),
        Value::Vec4f(p) => Some([p.x, p.y, p.z, p.w]),
        other => match other.coerce_to_kind(ValueKind::Vec3f) {
            Ok(Value::Vec3f(p)) => Some([p.x, p.y, p.z, 1.0]),
            Ok(_) => None,
            Err(_) => None,
        },
    }
}

pub(crate) fn type_of(prim: &Prim) -> String {
    prim.type_name().ok().flatten().map(|t| t.as_str().to_string()).unwrap_or_default()
}

pub(crate) fn binding(prim: &Prim) -> Option<String> {
    for rel in ["material:binding", "material:binding:full", "material:binding:preview"] {
        if let Ok(targets) = prim.relationship(rel).targets() {
            if let Some(t) = targets.first() {
                return Some(t.to_string());
            }
        }
    }
    None
}
