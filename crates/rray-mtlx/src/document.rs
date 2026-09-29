//! Reading `.mtlx` documents.
//!
//! A document yields:
//! * **node definitions** (`<nodedef>`): input names, types and defaults;
//! * **implementation graphs** (`<nodegraph nodedef="…">`): nodes defined as
//!   graphs of other nodes (kept separate, with interface inputs, for inlining);
//! * a **root graph**: top-level nodes (materials, shaders, patterns) plus every
//!   ordinary `<nodegraph>` flattened into it under `graph/node` names, with
//!   graph interface inputs and outputs resolved to direct connections.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use crate::graph::{Graph, Input, Node, Value};

/// A node definition: category, output type, and inputs with their defaults.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NodeDef {
    pub name: String,
    pub category: String,
    /// Output type (`multioutput` for nodes with several outputs)
    pub ty: String,
    /// input name → (type, default)
    pub inputs: BTreeMap<String, (String, Option<Value>)>,
}

#[derive(Clone, Debug, Default)]
pub struct Document {
    pub nodedefs: HashMap<String, NodeDef>,
    /// Implementation graphs keyed by the node definition they implement
    pub implementations: HashMap<String, Graph>,
    /// Top-level nodes and flattened ordinary nodegraphs
    pub root: Graph,
    /// Directory the document was read from (resolves relative file names)
    pub dir: Option<PathBuf>,
    /// Document-level `fileprefix`
    pub fileprefix: String,
}

/// A surface shader bound to a material: its category and connected inputs
/// (sources refer to nodes in the document's root graph).
#[derive(Clone, Debug)]
pub struct SurfaceShader {
    pub name: String,
    pub category: String,
    pub nodedef: Option<String>,
    pub inputs: BTreeMap<String, Input>,
}

/// Raw nodegraph before flattening.
struct RawGraph {
    nodedef: Option<String>,
    nodes: Vec<(String, Node)>,
    /// Interface inputs: name → (type, source)
    inputs: BTreeMap<String, (String, Input)>,
    outputs: BTreeMap<String, Input>,
}

/// An input connection that still needs resolving across graphs.
const GRAPH_OUTPUT_PREFIX: &str = "\u{1}graph:";

fn parse_input(e: roxmltree::Node) -> Option<(String, String, Input, Option<String>)> {
    let name = e.attribute("name")?.to_string();
    let ty = e.attribute("type").unwrap_or("").to_string();
    let colorspace = e.attribute("colorspace").map(str::to_string);
    let output = e.attribute("output").map(str::to_string);
    let src = if let Some(n) = e.attribute("nodename") {
        Input::Node { node: n.to_string(), output }
    } else if let Some(g) = e.attribute("nodegraph") {
        // Resolved after all graphs are read
        Input::Node { node: format!("{GRAPH_OUTPUT_PREFIX}{g}"), output }
    } else if let Some(i) = e.attribute("interfacename") {
        Input::Interface(i.to_string())
    } else if let Some(v) = e.attribute("value") {
        Input::Value(Value::parse(&ty, v))
    } else {
        return None;
    };
    Some((name, ty, src, colorspace))
}

fn parse_node(e: roxmltree::Node) -> Option<(String, Node)> {
    let name = e.attribute("name")?.to_string();
    let mut node = Node {
        category: e.tag_name().name().to_string(),
        ty: e.attribute("type").unwrap_or("").to_string(),
        nodedef: e.attribute("nodedef").map(str::to_string),
        ..Node::default()
    };
    for c in e.children().filter(|c| c.is_element() && c.tag_name().name() == "input") {
        if let Some((n, _ty, src, cs)) = parse_input(c) {
            if let Some(cs) = cs {
                node.colorspace.insert(n.clone(), cs);
            }
            node.inputs.insert(n, src);
        }
    }
    Some((name, node))
}

/// Elements that are structure, not nodes.
fn is_structural(tag: &str) -> bool {
    matches!(
        tag,
        "nodedef" | "nodegraph" | "implementation" | "typedef" | "unit" | "unittypedef" | "look" | "lookgroup"
            | "collection" | "geominfo" | "propertyset" | "variantset" | "backdrop" | "targetdef" | "member"
            | "token" | "attributedef" | "input" | "output"
    )
}

impl Document {
    /// Read a `.mtlx` file.
    pub fn load(path: &Path) -> Result<Document, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut doc = Document::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        doc.dir = path.parent().map(Path::to_path_buf);
        Ok(doc)
    }

    /// Parse `.mtlx` XML text.
    pub fn parse(text: &str) -> Result<Document, String> {
        let fixed = lenient_attributes(text);
        let text: &str = &fixed;
        let xml = roxmltree::Document::parse(text).map_err(|e| {
            // Show the offending line: files written by lenient XML writers are the usual cause
            let pos = e.pos();
            let line = text.lines().nth(pos.row.saturating_sub(1) as usize).unwrap_or("").trim();
            let line: String = line.chars().take(160).collect();
            format!("{e} (line {}: `{line}`)", pos.row)
        })?;
        let root = xml.root_element();
        if root.tag_name().name() != "materialx" {
            return Err(format!("not a MaterialX document (root element <{}>)", root.tag_name().name()));
        }
        let mut doc = Document { fileprefix: root.attribute("fileprefix").unwrap_or("").to_string(), ..Document::default() };
        let mut graphs: Vec<(String, RawGraph)> = Vec::new();
        let mut top: Vec<(String, Node)> = Vec::new();

        for e in root.children().filter(|c| c.is_element()) {
            match e.tag_name().name() {
                "nodedef" => {
                    let Some(name) = e.attribute("name") else { continue };
                    let mut def = NodeDef {
                        name: name.to_string(),
                        category: e.attribute("node").unwrap_or("").to_string(),
                        ty: e.attribute("type").unwrap_or("").to_string(),
                        ..NodeDef::default()
                    };
                    for c in e.children().filter(|c| c.is_element()) {
                        match c.tag_name().name() {
                            "input" => {
                                if let Some(n) = c.attribute("name") {
                                    let ty = c.attribute("type").unwrap_or("").to_string();
                                    let v = c.attribute("value").map(|v| Value::parse(&ty, v));
                                    def.inputs.insert(n.to_string(), (ty, v));
                                }
                            }
                            // Single-output nodedefs name their output type on <output>
                            "output" if def.ty.is_empty() => def.ty = c.attribute("type").unwrap_or("").to_string(),
                            _ => {}
                        }
                    }
                    doc.nodedefs.insert(def.name.clone(), def);
                }
                "nodegraph" => {
                    let Some(name) = e.attribute("name") else { continue };
                    let mut g = RawGraph {
                        nodedef: e.attribute("nodedef").map(str::to_string),
                        nodes: Vec::new(),
                        inputs: BTreeMap::new(),
                        outputs: BTreeMap::new(),
                    };
                    for c in e.children().filter(|c| c.is_element()) {
                        match c.tag_name().name() {
                            "input" => {
                                if let Some((n, ty, src, _)) = parse_input(c) {
                                    g.inputs.insert(n, (ty, src));
                                } else if let Some(n) = c.attribute("name") {
                                    // Interface input without a value
                                    let ty = c.attribute("type").unwrap_or("").to_string();
                                    g.inputs.insert(n.to_string(), (ty, Input::Value(Value::Floats(Vec::new()))));
                                }
                            }
                            "output" => {
                                if let Some(n) = c.attribute("name") {
                                    let output = c.attribute("output").map(str::to_string);
                                    let src = if let Some(node) = c.attribute("nodename") {
                                        Input::Node { node: node.to_string(), output }
                                    } else if let Some(i) = c.attribute("interfacename") {
                                        Input::Interface(i.to_string())
                                    } else {
                                        continue;
                                    };
                                    g.outputs.insert(n.to_string(), src);
                                }
                            }
                            tag if !is_structural(tag) => {
                                if let Some(n) = parse_node(c) {
                                    g.nodes.push(n);
                                }
                            }
                            _ => {}
                        }
                    }
                    graphs.push((name.to_string(), g));
                }
                tag if !is_structural(tag) => {
                    if let Some(n) = parse_node(e) {
                        top.push(n);
                    }
                }
                _ => {}
            }
        }

        // Implementation graphs stay separate (inlined per use by the compiler)
        let mut ordinary: HashMap<String, RawGraph> = HashMap::new();
        for (name, g) in graphs {
            match &g.nodedef {
                Some(nd) => {
                    let graph = Graph {
                        nodes: g.nodes.into_iter().collect(),
                        outputs: g.outputs,
                        interface: g
                            .inputs
                            .into_iter()
                            .map(|(n, (_, src))| {
                                let v = match src {
                                    Input::Value(Value::Floats(f)) if f.is_empty() => None,
                                    Input::Value(v) => Some(v),
                                    _ => None,
                                };
                                (n, v)
                            })
                            .collect(),
                    };
                    doc.implementations.insert(nd.clone(), graph);
                }
                None => {
                    ordinary.insert(name, g);
                }
            }
        }

        // Flatten ordinary nodegraphs into the root graph
        let mut root_graph = Graph::default();
        for (name, node) in top {
            root_graph.nodes.insert(name, node);
        }
        for (gname, g) in &ordinary {
            for (nname, node) in &g.nodes {
                let mut node = node.clone();
                for src in node.inputs.values_mut() {
                    *src = rewrite(src, gname, g);
                }
                root_graph.nodes.insert(format!("{gname}/{nname}"), node);
            }
        }
        // Resolve `nodegraph + output` connections (from top-level nodes and graphs)
        let resolve_graph_output = |src: &Input| -> Input {
            if let Input::Node { node, output } = src {
                if let Some(gname) = node.strip_prefix(GRAPH_OUTPUT_PREFIX) {
                    if let Some(g) = ordinary.get(gname) {
                        let out = output.clone().or_else(|| g.outputs.keys().next().cloned()).unwrap_or_default();
                        if let Some(o) = g.outputs.get(&out) {
                            return rewrite(o, gname, g);
                        }
                    }
                    return Input::Value(Value::Floats(Vec::new()));
                }
            }
            src.clone()
        };
        for node in root_graph.nodes.values_mut() {
            for src in node.inputs.values_mut() {
                *src = resolve_graph_output(src);
            }
        }
        doc.root = root_graph;
        Ok(doc)
    }

    /// The surface shader of material `name` (the first `surfacematerial` if `None`).
    pub fn surface_shader(&self, material: Option<&str>) -> Option<SurfaceShader> {
        let (_, mat) = match material {
            Some(m) => self.root.nodes.get_key_value(m).filter(|(_, n)| n.category == "surfacematerial")?,
            None => {
                let mut mats: Vec<_> = self.root.nodes.iter().filter(|(_, n)| n.category == "surfacematerial").collect();
                mats.sort_by(|a, b| a.0.cmp(b.0));
                mats.into_iter().next()?
            }
        };
        let Input::Node { node, .. } = mat.inputs.get("surfaceshader")? else { return None };
        let shader = self.root.nodes.get(node)?;
        Some(SurfaceShader {
            name: node.clone(),
            category: shader.category.clone(),
            nodedef: shader.nodedef.clone(),
            inputs: shader.inputs.clone(),
        })
    }

    /// Names of all materials in the document.
    pub fn materials(&self) -> Vec<String> {
        let mut v: Vec<String> =
            self.root.nodes.iter().filter(|(_, n)| n.category == "surfacematerial").map(|(k, _)| k.clone()).collect();
        v.sort();
        v
    }

    /// Absolute path of a file referenced by the document.
    pub fn resolve_file(&self, file: &str) -> String {
        let f = format!("{}{}", self.fileprefix, file);
        let p = PathBuf::from(&f);
        match (&self.dir, p.is_absolute()) {
            (Some(d), false) => d.join(p).to_string_lossy().into_owned(),
            _ => f,
        }
    }
}

/// Make attribute values strict XML: escape stray `<`, `>` and bare `&` inside
/// quoted attribute values (e.g. `value="tex.<UDIM>.png"`, which MaterialX's own
/// lenient reader accepts). Comments, CDATA, processing instructions and text
/// content are copied as-is. Returns the input unchanged (no copy) when nothing
/// needs escaping.
fn lenient_attributes(text: &str) -> std::borrow::Cow<'_, str> {
    // Quick check: any `<`, `>` or `&` inside a quoted value at all?
    fn is_entity(rest: &str) -> bool {
        let body = &rest[1..];
        let Some(end) = body.find(';') else { return false };
        let name = &body[..end];
        !name.is_empty()
            && end <= 10
            && (name.chars().all(|c| c.is_ascii_alphanumeric())
                || (name.starts_with('#') && name[1..].chars().all(|c| c.is_ascii_hexdigit() || c == 'x')))
    }
    let bytes = text.as_bytes();
    let mut out: Option<String> = None;
    let (mut i, mut in_tag, mut quote) = (0usize, false, 0u8);
    let mut last = 0usize; // start of the not-yet-copied span
    let replace = |out: &mut Option<String>, last: &mut usize, at: usize, with: &str| {
        let o = out.get_or_insert_with(|| String::with_capacity(text.len() + 64));
        o.push_str(&text[*last..at]);
        o.push_str(with);
        *last = at + 1;
    };
    while i < bytes.len() {
        let c = bytes[i];
        if !in_tag {
            if c == b'<' {
                // Skip comments, CDATA, processing instructions and declarations whole
                let rest = &text[i..];
                let skip = if rest.starts_with("<!--") {
                    rest.find("-->").map(|e| e + 3)
                } else if rest.starts_with("<![CDATA[") {
                    rest.find("]]>").map(|e| e + 3)
                } else if rest.starts_with("<?") {
                    rest.find("?>").map(|e| e + 2)
                } else if rest.starts_with("<!") {
                    rest.find('>').map(|e| e + 1)
                } else {
                    None
                };
                match skip {
                    Some(n) => {
                        i += n;
                        continue;
                    }
                    None => in_tag = true,
                }
            }
        } else if quote == 0 {
            match c {
                b'"' | b'\'' => quote = c,
                b'>' => in_tag = false,
                _ => {}
            }
        } else if c == quote {
            quote = 0;
        } else {
            match c {
                b'<' => replace(&mut out, &mut last, i, "&lt;"),
                b'>' => replace(&mut out, &mut last, i, "&gt;"),
                b'&' if !is_entity(&text[i..]) => replace(&mut out, &mut last, i, "&amp;"),
                _ => {}
            }
        }
        i += 1;
    }
    match out {
        Some(mut o) => {
            o.push_str(&text[last..]);
            std::borrow::Cow::Owned(o)
        }
        None => std::borrow::Cow::Borrowed(text),
    }
}

/// Rewrite a connection inside ordinary nodegraph `gname` to root-graph terms:
/// sibling nodes get the `graph/` prefix, interface inputs become the graph
/// input's own source.
fn rewrite(src: &Input, gname: &str, g: &RawGraph) -> Input {
    match src {
        Input::Node { node, output } if !node.starts_with(GRAPH_OUTPUT_PREFIX) => {
            Input::Node { node: format!("{gname}/{node}"), output: output.clone() }
        }
        Input::Interface(i) => match g.inputs.get(i) {
            Some((_, s)) => s.clone(),
            None => Input::Value(Value::Floats(Vec::new())),
        },
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn udim_token_in_attribute() {
        let text = r#"<?xml version="1.0"?>
<materialx version="1.39">
  <!-- a <comment> with & stays as is -->
  <image name="tex_normal" type="vector3" nodedef="ND_image_vector3">
    <input name="file" type="filename" value="../Textures/T_Normal.<UDIM>.png" />
    <input name="note" type="string" value="a & b &amp; c" />
  </image>
</materialx>"#;
        let fixed = super::lenient_attributes(text);
        let xml = roxmltree::Document::parse(&fixed).expect("parses after escaping");
        let file = xml.descendants().find(|n| n.attribute("name") == Some("file")).unwrap();
        assert_eq!(file.attribute("value"), Some("../Textures/T_Normal.<UDIM>.png"));
        let note = xml.descendants().find(|n| n.attribute("name") == Some("note")).unwrap();
        assert_eq!(note.attribute("value"), Some("a & b & c"));
        // Valid XML is returned without copying
        let valid = r#"<materialx version="1.39"><input name="a" value="x" /></materialx>"#;
        assert!(matches!(super::lenient_attributes(valid), std::borrow::Cow::Borrowed(_)));
    }

    use super::*;

    const DOC: &str = r#"<?xml version="1.0"?>
<materialx version="1.39" fileprefix="tex/">
  <nodegraph name="NG_wood">
    <input name="tint" type="color3" value="1, 0.5, 0.25" />
    <image name="img" type="color3">
      <input name="file" type="filename" value="wood.png" colorspace="srgb_texture" />
    </image>
    <multiply name="tinted" type="color3">
      <input name="in1" type="color3" nodename="img" />
      <input name="in2" type="color3" interfacename="tint" />
    </multiply>
    <output name="out" type="color3" nodename="tinted" />
  </nodegraph>
  <open_pbr_surface name="SR_wood" type="surfaceshader">
    <input name="base_color" type="color3" nodegraph="NG_wood" output="out" />
    <input name="specular_roughness" type="float" value="0.4" />
  </open_pbr_surface>
  <surfacematerial name="M_wood" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="SR_wood" />
  </surfacematerial>
</materialx>"#;

    #[test]
    fn flattens_graphs_and_finds_materials() {
        let doc = Document::parse(DOC).unwrap();
        assert_eq!(doc.materials(), vec!["M_wood".to_string()]);
        let s = doc.surface_shader(None).unwrap();
        assert_eq!(s.category, "open_pbr_surface");
        assert_eq!(s.inputs.get("base_color"), Some(&Input::Node { node: "NG_wood/tinted".into(), output: None }));
        let tinted = &doc.root.nodes["NG_wood/tinted"];
        assert_eq!(tinted.inputs["in1"], Input::Node { node: "NG_wood/img".into(), output: None });
        assert_eq!(tinted.inputs["in2"], Input::Value(Value::Floats(vec![1.0, 0.5, 0.25])));
        assert_eq!(doc.root.nodes["NG_wood/img"].colorspace["file"], "srgb_texture");
        assert!(doc.resolve_file("wood.png").ends_with("tex/wood.png"));
    }
}
