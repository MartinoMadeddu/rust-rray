//! The node-graph representation both sources convert into: `.mtlx` documents
//! ([`crate::document`]) and UsdShade graphs (built by `rray-usd`).

use std::collections::{BTreeMap, HashMap};

/// A literal input value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// Numbers (float, integer, boolean, colorN, vectorN, matrixNN), in order
    Floats(Vec<f32>),
    /// string / filename / token values
    String(String),
}

/// MaterialX types whose values are strings.
fn is_string_type(ty: &str) -> bool {
    matches!(ty, "string" | "filename" | "token")
}

impl Value {
    /// Parse a MaterialX value string of type `ty` (`"0.5, 0.2, 0.1"`, `"true"`, …).
    pub fn parse(ty: &str, s: &str) -> Value {
        if is_string_type(ty) {
            return Value::String(s.to_string());
        }
        let floats: Vec<f32> = s
            .split(',')
            .filter_map(|t| {
                let t = t.trim();
                match t {
                    "true" => Some(1.0),
                    "false" => Some(0.0),
                    _ => t.parse::<f32>().ok(),
                }
            })
            .collect();
        if floats.is_empty() && !s.trim().is_empty() {
            Value::String(s.to_string())
        } else {
            Value::Floats(floats)
        }
    }

    /// As a register value: one float is broadcast; 2 → (x, y, 0, 0);
    /// 3 → (x, y, z, 1); 4 → as is.
    pub fn to_v4(&self) -> Option<[f32; 4]> {
        match self {
            Value::Floats(v) => match v.len() {
                0 => None,
                1 => Some([v[0]; 4]),
                2 => Some([v[0], v[1], 0.0, 0.0]),
                3 => Some([v[0], v[1], v[2], 1.0]),
                _ => Some([v[0], v[1], v[2], v[3]]),
            },
            Value::String(_) => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            Value::Floats(_) => None,
        }
    }
}

/// Where an input's value comes from.
#[derive(Clone, Debug, PartialEq)]
pub enum Input {
    Value(Value),
    /// An output of another node in the same graph (`None` = its only output)
    Node { node: String, output: Option<String> },
    /// An interface input of the enclosing nodegraph (library implementations)
    Interface(String),
}

/// One node instance.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Node {
    /// Node category (`image`, `multiply`, `UsdUVTexture`, …)
    pub category: String,
    /// Output type (`color3`, `float`, …; empty if unknown)
    pub ty: String,
    /// Node definition id when known (`ND_image_color3`)
    pub nodedef: Option<String>,
    pub inputs: BTreeMap<String, Input>,
    /// Color space authored on individual inputs (e.g. `file`)
    pub colorspace: BTreeMap<String, String>,
}

/// A flat set of named nodes plus named outputs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Graph {
    pub nodes: HashMap<String, Node>,
    /// Graph outputs: name → source
    pub outputs: BTreeMap<String, Input>,
    /// Interface inputs declared on the graph (library implementations): name → default
    pub interface: BTreeMap<String, Option<Value>>,
}

/// MaterialX value types that can appear in node definition ids.
const TYPES: &[&str] = &[
    "boolean", "integer", "float", "color3", "color4", "vector2", "vector3", "vector4", "matrix33", "matrix44",
    "string", "filename", "surfaceshader", "displacementshader", "volumeshader", "lightshader", "BSDF", "EDF", "VDF",
    "material",
];

/// Leading MaterialX type name of a token (`"color3FA"` → `color3`).
fn type_prefix(tok: &str) -> Option<&'static str> {
    TYPES.iter().copied().filter(|t| tok.starts_with(t)).max_by_key(|t| t.len())
}

/// Split a node definition id into (category, output type):
/// `ND_image_color3` → (`image`, `color3`); `ND_convert_color3_vector3` →
/// (`convert`, `vector3`); `ND_multiply_color3FA` → (`multiply`, `color3`);
/// `UsdUVTexture` → (`UsdUVTexture`, ``); `UsdPrimvarReader_float2` →
/// (`UsdPrimvarReader`, `vector2`).
pub fn split_nodedef(id: &str) -> (String, String) {
    let body = id.strip_prefix("ND_").unwrap_or(id);
    let toks: Vec<&str> = body.split('_').collect();
    // UsdPrimvarReader_float2 / _float3 / _float4 / _float / _int / _string
    if toks.first() == Some(&"UsdPrimvarReader") {
        let ty = match toks.get(1).copied().unwrap_or("") {
            "float2" => "vector2",
            "float3" => "vector3",
            "float4" => "vector4",
            "float" => "float",
            "int" => "integer",
            other => other,
        };
        return ("UsdPrimvarReader".into(), ty.into());
    }
    let first_type = toks.iter().enumerate().skip(1).find(|(_, t)| type_prefix(t).is_some()).map(|(i, _)| i);
    match first_type {
        Some(i) => {
            let category = toks[..i].join("_");
            let ty = toks[i..].iter().rev().find_map(|t| type_prefix(t)).unwrap_or("");
            (category, ty.to_string())
        }
        None => (body.to_string(), String::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nodedef_ids() {
        assert_eq!(split_nodedef("ND_image_color3"), ("image".into(), "color3".into()));
        assert_eq!(split_nodedef("ND_convert_color3_vector3"), ("convert".into(), "vector3".into()));
        assert_eq!(split_nodedef("ND_multiply_color3FA"), ("multiply".into(), "color3".into()));
        assert_eq!(split_nodedef("ND_open_pbr_surface_surfaceshader"), ("open_pbr_surface".into(), "surfaceshader".into()));
        assert_eq!(split_nodedef("UsdUVTexture"), ("UsdUVTexture".into(), "".into()));
        assert_eq!(split_nodedef("UsdPrimvarReader_float2"), ("UsdPrimvarReader".into(), "vector2".into()));
    }

    #[test]
    fn values() {
        assert_eq!(Value::parse("color3", "0.5, 0.25, 1").to_v4(), Some([0.5, 0.25, 1.0, 1.0]));
        assert_eq!(Value::parse("float", "2").to_v4(), Some([2.0; 4]));
        assert_eq!(Value::parse("boolean", "true").to_v4(), Some([1.0; 4]));
        assert_eq!(Value::parse("filename", "a.png").as_str(), Some("a.png"));
    }
}
