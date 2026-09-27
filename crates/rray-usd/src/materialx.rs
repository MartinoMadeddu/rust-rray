//! Shader graphs (MaterialX, UsdPreviewSurface nodes) → renderer shading networks.

use crate::*;

/// Accumulates the nodes and bindings of one material's network.
#[derive(Default)]
pub(crate) struct NetBuilder {
    pub(crate) nodes: Vec<Node>,
    pub(crate) bindings: Vec<(Param, Input)>,
    /// shader prim path -> node index (shared nodes are built once)
    pub(crate) visited: HashMap<String, usize>,
}

impl<'s> Ctx<'s> {
    // ----- shading networks (MaterialX / UsdPreviewSurface graphs) --------

    /// Bind a connected surface input to `param` through a node network.
    pub(crate) fn bind_input(&mut self, b: &mut NetBuilder, shader: &Prim, input: &str, param: Param) {
        if shader.attribute(input).connections().unwrap_or_default().is_empty() {
            return;
        }
        match self.build_input(b, shader, input, 0) {
            Some(i @ Input::Node(..)) => b.bindings.push((param, i)),
            Some(Input::Const(_)) => {} // connected to a constant interface input: already applied
            None => self.textured_inputs += 1,
        }
    }

    /// Follow an input's connection (through NodeGraph outputs and interface
    /// inputs) and build the node it comes from; unconnected inputs become constants.
    pub(crate) fn build_input(&mut self, b: &mut NetBuilder, prim: &Prim, name: &str, depth: usize) -> Option<Input> {
        if depth > 32 {
            return None;
        }
        if let Some(c) = prim.attribute(name).connections().unwrap_or_default().first() {
            let target = c.to_string();
            let (pp, prop) = target.split_once('.')?;
            let src = self.stage.prim(pp).ok()?;
            let ty = type_of(&src);
            if prop.starts_with("inputs:") || ty == "NodeGraph" || ty == "Material" {
                return self.build_input(b, &src, prop, depth + 1);
            }
            let idx = self.build_node(b, &src, depth + 1)?;
            return Some(Input::Node(idx, Channel::from_output(prop)));
        }
        self.attr(prim, name).and_then(to_nv).map(Input::Const)
    }

    pub(crate) fn input_or(&mut self, b: &mut NetBuilder, prim: &Prim, name: &str, depth: usize, default: Nv) -> Input {
        self.build_input(b, prim, name, depth).unwrap_or(Input::Const(default))
    }

    /// Translate one shader prim into a node (by its `info:id`).
    pub(crate) fn build_node(&mut self, b: &mut NetBuilder, src: &Prim, d: usize) -> Option<usize> {
        let path = src.path().to_string();
        if let Some(&i) = b.visited.get(&path) {
            return Some(i);
        }
        let id = self.attr_tok(src, "info:id").unwrap_or_default();
        let v2 = |ctx: &Self, n: &str, def: [f32; 2]| ctx.attr(src, n).and_then(to_nv).map(|v| [v[0], v[1]]).unwrap_or(def);
        let angle = |ctx: &Self, n: &str| ctx.attr(src, n).and_then(scalar).unwrap_or(0.0) as f32;
        let node = if id.starts_with("ND_image_") || id.starts_with("ND_tiledimage_") || id == "UsdUVTexture" {
            self.image_node(b, src, &id, d)
        } else if id.starts_with("ND_texcoord_") || id.starts_with("UsdPrimvarReader_float2") || id.starts_with("ND_geompropvalue_vector2") {
            Node::TexCoord
        } else if id.starts_with("ND_constant_") {
            Node::Constant(self.input_or(b, src, "inputs:value", d, [0.0; 4]))
        } else if id.starts_with("ND_multiply_") {
            Node::Multiply(self.input_or(b, src, "inputs:in1", d, [0.0; 4]), self.input_or(b, src, "inputs:in2", d, [1.0; 4]))
        } else if id.starts_with("ND_add_") {
            Node::Add(self.input_or(b, src, "inputs:in1", d, [0.0; 4]), self.input_or(b, src, "inputs:in2", d, [0.0; 4]))
        } else if id.starts_with("ND_subtract_") {
            Node::Subtract(self.input_or(b, src, "inputs:in1", d, [0.0; 4]), self.input_or(b, src, "inputs:in2", d, [0.0; 4]))
        } else if id.starts_with("ND_mix_") {
            Node::Mix {
                fg: self.input_or(b, src, "inputs:fg", d, [0.0; 4]),
                bg: self.input_or(b, src, "inputs:bg", d, [0.0; 4]),
                mix: self.input_or(b, src, "inputs:mix", d, [0.0; 4]),
            }
        } else if id.starts_with("ND_extract_") {
            let index = self.attr(src, "inputs:index").and_then(scalar).unwrap_or(0.0).max(0.0) as usize;
            Node::Extract { input: self.input_or(b, src, "inputs:in", d, [0.0; 4]), index }
        } else if id.starts_with("ND_dot_") || id.starts_with("ND_convert_") {
            Node::Passthrough(self.input_or(b, src, "inputs:in", d, [0.0; 4]))
        } else if id.starts_with("ND_place2d_") {
            let input = match self.build_input(b, src, "inputs:texcoord", d) {
                Some(i) => i,
                None => {
                    b.nodes.push(Node::TexCoord);
                    Input::Node(b.nodes.len() - 1, Channel::All)
                }
            };
            let s = v2(self, "inputs:scale", [1.0, 1.0]);
            let inv = |x: f32| 1.0 / if x.abs() < 1e-6 { 1e-6f32.copysign(x) } else { x };
            let off = v2(self, "inputs:offset", [0.0, 0.0]);
            // place2d scales/rotates/offsets the *texture*, so coordinates get the inverse
            Node::Transform2d {
                input,
                scale: [inv(s[0]), inv(s[1])],
                rotation_deg: -angle(self, "inputs:rotate"),
                translation: [-off[0], -off[1]],
                pivot: v2(self, "inputs:pivot", [0.0, 0.0]),
            }
        } else if id == "UsdTransform2d" {
            Node::Transform2d {
                input: self.input_or(b, src, "inputs:in", d, [0.0; 4]),
                scale: v2(self, "inputs:scale", [1.0, 1.0]),
                rotation_deg: angle(self, "inputs:rotation"),
                translation: v2(self, "inputs:translation", [0.0, 0.0]),
                pivot: [0.0, 0.0],
            }
        } else {
            let label = if id.is_empty() { type_of(src) } else { id };
            *self.unsupported_nodes.entry(label).or_default() += 1;
            return None;
        };
        b.nodes.push(node);
        let i = b.nodes.len() - 1;
        b.visited.insert(path, i);
        Some(i)
    }

    /// ND_image_* / ND_tiledimage_* / UsdUVTexture → image node + texture request.
    pub(crate) fn image_node(&mut self, b: &mut NetBuilder, src: &Prim, id: &str, d: usize) -> Node {
        let usd = id == "UsdUVTexture";
        let tiled = id.starts_with("ND_tiledimage_");
        let file = match self.attr(src, "inputs:file") {
            Some(Value::AssetPath(ap)) if !ap.is_empty() => {
                Some(ap.resolved_path().map(str::to_string).unwrap_or_else(|| ap.asset_path().to_string()))
            }
            Some(Value::String(s)) if !s.is_empty() => Some(s),
            _ => None,
        };
        // Color space: authored metadata / sourceColorSpace, else by output type
        // (color outputs of 8/16-bit images are sRGB; float/vector outputs are data)
        let cs = src
            .attribute("inputs:file")
            .get_metadata::<Value>("colorSpace")
            .ok()
            .flatten()
            .and_then(|v| tok(&v))
            .or_else(|| if usd { self.attr_tok(src, "inputs:sourceColorSpace") } else { None })
            .unwrap_or_default()
            .to_ascii_lowercase();
        let color_output = usd || id.contains("color");
        let srgb = if ["raw", "lin", "acescg", "scene", "data", "utility"].iter().any(|t| cs.contains(t)) && !cs.contains("srgb") {
            false
        } else if cs.contains("srgb") {
            true
        } else {
            color_output
        };
        let key = file.map(|f| TextureKey { path: self.resolve_asset(&f), srgb });
        let texcoord = self.build_input(b, src, if usd { "inputs:st" } else { "inputs:texcoord" }, d);
        let default = if usd {
            self.input_or(b, src, "inputs:fallback", d, [0.0, 0.0, 0.0, 1.0])
        } else {
            self.input_or(b, src, "inputs:default", d, [0.0; 4])
        };
        let mode = |ctx: &Self, n: &str| ctx.attr_tok(src, n).map(|t| AddressMode::parse(&t)).unwrap_or(AddressMode::Periodic);
        let (uaddress, vaddress) = if usd {
            (mode(self, "inputs:wrapS"), mode(self, "inputs:wrapT"))
        } else {
            (mode(self, "inputs:uaddressmode"), mode(self, "inputs:vaddressmode"))
        };
        let v2 = |ctx: &Self, n: &str, def: [f32; 2]| ctx.attr(src, n).and_then(to_nv).map(|v| [v[0], v[1]]).unwrap_or(def);
        let (tiling, offset) =
            if tiled { (v2(self, "inputs:uvtiling", [1.0, 1.0]), v2(self, "inputs:uvoffset", [0.0, 0.0])) } else { ([1.0, 1.0], [0.0, 0.0]) };
        let v4 = |ctx: &Self, n: &str, def: Nv| ctx.attr(src, n).and_then(to_nv).unwrap_or(def);
        let (scale, bias) = if usd { (v4(self, "inputs:scale", [1.0; 4]), v4(self, "inputs:bias", [0.0; 4])) } else { ([1.0; 4], [0.0; 4]) };
        Node::Image { texture: None, key, texcoord, default, uaddress, vaddress, tiling, offset, scale, bias }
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
}
