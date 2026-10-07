//! UsdShade shader graphs (MaterialX `ND_…` nodes, UsdPreviewSurface nodes) →
//! `rray-mtlx` graphs, compiled into renderer shading programs.
//!
//! Each shader prim becomes a graph node named by its prim path, with every
//! authored `inputs:*` property as an input: a value, or a connection to another
//! shader's output. Connections are followed through NodeGraph boundaries and
//! interface inputs, so the graph is flat. `rray-mtlx` then compiles it, using
//! MaterialX's libraries when available (see [`mtlx_library`]).

use std::collections::HashSet;
use std::sync::OnceLock;

use crate::*;

/// A UsdShade graph being converted.
#[derive(Default)]
pub(crate) struct UsdGraph {
    pub(crate) graph: mtlx::Graph,
    pub(crate) visited: HashSet<String>,
}

/// MaterialX's node libraries, loaded once (from `RRAY_MTLX_LIBRARIES` or the
/// `rray-mtlx/libraries` folder). `None` if no library directory exists.
pub(crate) fn mtlx_library() -> Option<&'static mtlx::Library> {
    static LIB: OnceLock<Option<mtlx::Library>> = OnceLock::new();
    LIB.get_or_init(|| mtlx::Library::locate().map(|dir| mtlx::Library::load_dir(&dir))).as_ref()
}

/// A USD attribute value as a graph value (numbers keep the renderer's
/// 4-component convention; tokens, strings and assets become strings).
fn graph_value(v: Value) -> Option<mtlx::Value> {
    match &v {
        Value::AssetPath(ap) => {
            if ap.is_empty() {
                return None;
            }
            let p = ap.resolved_path().map(str::to_string).unwrap_or_else(|| ap.asset_path().to_string());
            return Some(mtlx::Value::String(p));
        }
        Value::Token(_) | Value::String(_) => return tok(&v).map(mtlx::Value::String),
        _ => {}
    }
    to_nv(v).map(|nv| mtlx::Value::Floats(nv.to_vec()))
}

impl<'s> Ctx<'s> {
    /// The source of a shader input: a connection (followed through NodeGraph
    /// outputs and interface inputs) or its authored value.
    pub(crate) fn graph_input(&mut self, g: &mut UsdGraph, prim: &Prim, name: &str, depth: usize) -> Option<mtlx::Input> {
        if depth > 32 {
            return None;
        }
        if let Some(c) = prim.attribute(name).connections().unwrap_or_default().first() {
            let target = c.to_string();
            let (pp, prop) = target.split_once('.')?;
            let src = self.stage.prim(pp).ok()?;
            let ty = type_of(&src);
            if prop.starts_with("inputs:") || ty == "NodeGraph" || ty == "Material" {
                return self.graph_input(g, &src, prop, depth + 1);
            }
            self.graph_node(g, &src, depth + 1);
            let output = prop.strip_prefix("outputs:").unwrap_or(prop).to_string();
            return Some(mtlx::Input::Node { node: pp.to_string(), output: Some(output) });
        }
        self.attr(prim, name).and_then(graph_value).map(mtlx::Input::Value)
    }

    /// Add a shader prim (and everything it depends on) to the graph.
    pub(crate) fn graph_node(&mut self, g: &mut UsdGraph, src: &Prim, depth: usize) {
        let path = src.path().to_string();
        if !g.visited.insert(path.clone()) {
            return;
        }
        let id = self.attr_tok(src, "info:id").unwrap_or_default();
        let (category, ty) = if id.is_empty() { (type_of(src), String::new()) } else { mtlx::split_nodedef(&id) };
        let mut node = mtlx::Node { category, ty, nodedef: id.starts_with("ND_").then(|| id.clone()), ..mtlx::Node::default() };
        for prop in src.property_names().unwrap_or_default() {
            let prop = prop.as_str();
            let Some(name) = prop.strip_prefix("inputs:") else { continue };
            if let Some(input) = self.graph_input(g, src, prop, depth + 1) {
                node.inputs.insert(name.to_string(), input);
            }
        }
        // Color space authored as metadata on the file input
        if let Some(cs) = src.attribute("inputs:file").get_metadata::<Value>("colorSpace").ok().flatten().and_then(|v| tok(&v)) {
            node.colorspace.insert("file".to_string(), cs);
        }
        g.graph.nodes.insert(path, node);
    }

    /// Compile a converted graph's bindings (OpenPBR parameter name → source).
    pub(crate) fn compile_network(&mut self, g: &UsdGraph, bindings: &[(String, mtlx::Input)]) -> Option<ShadingNetwork> {
        if bindings.is_empty() {
            return None;
        }
        let base = self.base_dir.clone();
        let resolve = move |f: &str| {
            let p = PathBuf::from(f);
            if p.is_absolute() { f.to_string() } else { base.join(p).to_string_lossy().into_owned() }
        };
        let compiled = mtlx::compile(&g.graph, bindings, mtlx_library(), &resolve);
        for (k, n) in compiled.unsupported {
            *self.unsupported_nodes.entry(k).or_default() += n;
        }
        self.textured_inputs += compiled.dropped.len();
        let net = ShadingNetwork::from_program(compiled.program);
        (!net.is_empty()).then_some(net)
    }

    /// Compile a closure surface (`surface` / `surface_unlit` node `shader` in
    /// `graph`) into a network carrying the closure tree.
    pub(crate) fn compile_closures(&mut self, graph: &mtlx::Graph, shader: &str, resolve: &dyn Fn(&str) -> String) -> Option<ShadingNetwork> {
        let compiled = mtlx::compile_surface(graph, shader, mtlx_library(), resolve);
        for (k, n) in compiled.unsupported {
            *self.unsupported_nodes.entry(k).or_default() += n;
        }
        let has_bsdf = compiled.program.surface.as_ref().is_some_and(|s| s.bsdf.is_some() || s.emission.is_some());
        has_bsdf.then(|| ShadingNetwork::from_program(compiled.program))
    }

    /// Absolute path for an asset (relative paths are relative to the root layer).
    pub(crate) fn resolve_asset(&self, f: &str) -> String {
        let p = PathBuf::from(f);
        if p.is_absolute() {
            f.to_string()
        } else {
            self.base_dir.join(p).to_string_lossy().into_owned()
        }
    }

    /// A material prim that references a MaterialX document: read the document
    /// with `rray-mtlx`, map its surface shader onto OpenPBR and compile the
    /// graphs feeding it.
    pub(crate) fn mtlx_material(&mut self, mat_path: &str) -> Option<(Material, Option<ShadingNetwork>)> {
        let (file, target) = self.mtlx_refs.get(mat_path)?.clone();
        let doc = match self.mtlx_docs.get(&file) {
            Some(d) => d.clone(),
            None => {
                let d = match mtlx::Document::load(Path::new(&file)) {
                    Ok(d) => Some(Arc::new(d)),
                    Err(e) => {
                        // `e` already names the file
                        self.warnings.push(format!("{mat_path}: can't read MaterialX document: {e}"));
                        None
                    }
                };
                self.mtlx_docs.insert(file.clone(), d.clone());
                d
            }
        }?;
        // The referenced prim names the material (…/Materials/<name>); else the first one
        let name = target.rsplit('/').next().filter(|n| !n.is_empty());
        let Some(shader) = name.and_then(|n| doc.surface_shader(Some(n))).or_else(|| doc.surface_shader(None)) else {
            self.warnings.push(format!("{mat_path}: no surface material found in {file}"));
            return None;
        };
        // Closure surfaces (pbrlib BSDF graphs): compile the closure tree
        if matches!(shader.category.as_str(), "surface" | "surface_unlit") {
            let doc_ref = doc.clone();
            let resolve = move |f: &str| doc_ref.resolve_file(f);
            let network = self.compile_closures(&doc.root, &shader.name, &resolve);
            return Some((Material::default(), network));
        }
        // Surface shader inputs → OpenPBR parameters
        let table: Vec<(String, Param)> = match shader.category.as_str() {
            "open_pbr_surface" => Param::all().iter().map(|p| (p.name().to_string(), *p)).collect(),
            "standard_surface" => STANDARD_SURFACE_INPUTS.iter().map(|(n, p)| (n.to_string(), *p)).collect(),
            "UsdPreviewSurface" => PREVIEW_SURFACE_INPUTS.iter().map(|(n, p)| (n.to_string(), *p)).collect(),
            other => {
                self.warnings.push(format!("{mat_path}: MaterialX surface shader `{other}` isn't supported yet (default material used)"));
                return Some((Material::default(), None));
            }
        };
        let mut material = Material::default();
        let mut bindings: Vec<(String, mtlx::Input)> = Vec::new();
        for (input, param) in table {
            match shader.inputs.get(&input) {
                Some(mtlx::Input::Value(v)) => {
                    if let Some(v) = v.to_v4() {
                        param.apply(&mut material, v);
                    }
                }
                Some(src) => bindings.push((param.name().to_string(), src.clone())),
                None => {}
            }
        }
        // Normal map: the surface's normal input drives the shading normal
        let normal_input = if shader.category == "open_pbr_surface" { "geometry_normal" } else { "normal" };
        if let Some(src @ mtlx::Input::Node { .. }) = shader.inputs.get(normal_input) {
            bindings.push((NORMAL_OUTPUT.to_string(), src.clone()));
        }
        let doc_ref = doc.clone();
        let resolve = move |f: &str| doc_ref.resolve_file(f);
        let network = if bindings.is_empty() {
            None
        } else {
            let compiled = mtlx::compile(&doc.root, &bindings, mtlx_library(), &resolve);
            for (k, n) in compiled.unsupported {
                *self.unsupported_nodes.entry(k).or_default() += n;
            }
            self.textured_inputs += compiled.dropped.len();
            let net = ShadingNetwork::from_program(compiled.program);
            (!net.is_empty()).then_some(net)
        };
        Some((material, network))
    }
}

/// `.mtlx` references authored in a `.usda` layer, found by reading its text:
/// prim path → (MaterialX file, referenced prim path).
///
/// USD composition can't read `.mtlx` layers (that needs USD's MaterialX file
/// format plugin), so such references are picked up here and the documents are
/// read with `rray-mtlx`. Only text layers are scanned; binary `.usdc` layers
/// return nothing.
pub(crate) fn scan_mtlx_references(layer: &Path) -> HashMap<String, (String, String)> {
    let mut out = HashMap::default();
    let Ok(text) = std::fs::read_to_string(layer) else { return out };
    if !text.trim_start().starts_with("#usda") {
        return out;
    }
    let dir = layer.parent().map(Path::to_path_buf).unwrap_or_default();
    // Prim stack: (name, brace depth of its body)
    let mut stack: Vec<(String, usize)> = Vec::new();
    let mut depth = 0usize;
    // Parenthesis depth: braces inside `( … )` metadata are dictionaries, not bodies
    let mut paren = 0usize;
    // A prim header seen, its body `{` not yet: (name, collected metadata text)
    let mut pending: Option<(String, String)> = None;
    for line in text.lines() {
        let t = line.trim_start();
        let mut rest = t;
        for kw in ["def ", "over ", "class "] {
            if let Some(r) = t.strip_prefix(kw) {
                if let Some(q0) = r.find('"') {
                    if let Some(q1) = r[q0 + 1..].find('"') {
                        pending = Some((r[q0 + 1..q0 + 1 + q1].to_string(), String::new()));
                        rest = &r[q0 + 1 + q1 + 1..];
                    }
                }
                break;
            }
        }
        // Walk the line: collect metadata for a pending prim, track braces
        let mut in_str = false;
        for ch in rest.chars() {
            match ch {
                '"' => in_str = !in_str,
                '(' if !in_str => paren += 1,
                ')' if !in_str => paren = paren.saturating_sub(1),
                '{' if !in_str && paren == 0 => {
                    depth += 1;
                    if let Some((name, meta)) = pending.take() {
                        let mut path: String = stack.iter().map(|(n, _)| format!("/{n}")).collect();
                        path.push('/');
                        path.push_str(&name);
                        if let Some((file, target)) = mtlx_ref(&meta) {
                            let file = if Path::new(&file).is_absolute() { file } else { dir.join(file).to_string_lossy().into_owned() };
                            out.insert(path, (file, target));
                        }
                        stack.push((name, depth));
                    }
                }
                '}' if !in_str && paren == 0 => {
                    while stack.last().is_some_and(|(_, d)| *d >= depth) {
                        stack.pop();
                    }
                    depth = depth.saturating_sub(1);
                }
                _ => {}
            }
            if let Some((_, meta)) = pending.as_mut() {
                meta.push(ch);
            }
        }
        if let Some((_, meta)) = pending.as_mut() {
            meta.push('\n');
        }
    }
    out
}

/// First `@….mtlx@<target>` in a prim's metadata text.
fn mtlx_ref(meta: &str) -> Option<(String, String)> {
    let mut s = meta;
    while let Some(a) = s.find('@') {
        let rest = &s[a + 1..];
        let b = rest.find('@')?;
        let asset = &rest[..b];
        let after = &rest[b + 1..];
        if asset.to_ascii_lowercase().ends_with(".mtlx") {
            let target = after
                .trim_start()
                .strip_prefix('<')
                .and_then(|t| t.find('>').map(|e| t[..e].to_string()))
                .unwrap_or_default();
            return Some((asset.to_string(), target));
        }
        s = after;
    }
    None
}

