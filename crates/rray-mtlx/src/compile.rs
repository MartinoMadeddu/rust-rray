//! Graph → [`rray_shade::Program`] compiler.
//!
//! * Each node output is compiled once per scope and shared by every consumer.
//! * Constant sub-graphs fold into constants at compile time.
//! * Only nodes reachable from the bindings are compiled.
//! * Compound nodes (defined in the library as graphs of other nodes) are
//!   inlined, with their interface inputs bound to the instance's inputs.
//!
//! Natively implemented nodes: `constant`, `texcoord`, `geompropvalue` /
//! `UsdPrimvarReader` (vector2), `image`, `tiledimage`, `UsdUVTexture`, `add`,
//! `subtract`, `multiply`, `divide`, `min`, `max`, `mix`, `extract`, `dot`,
//! `convert`, `place2d`, `UsdTransform2d`; math (`absval`, `floor`, `ceil`,
//! `round`, `sign`, `sqrt`, `exp`, `ln`, `sin`, `cos`, `tan`, `asin`, `acos`,
//! `atan2`, `power`, `safepower`, `modulo`, `invert`, `clamp`, `smoothstep`,
//! `remap`, `range`, `contrast`); vectors (`dotproduct`, `crossproduct`,
//! `normalize`, `magnitude`, `distance`, `combine2/3/4`, `luminance`);
//! conditionals (`ifgreater`, `ifgreatereq`, `ifequal`); geometry (`position`,
//! `normal`, `tangent`, `bitangent` in object or world `space`, `viewdirection`,
//! and `geompropvalue` built-ins `rray:Ng`, `rray:Ns`, `rray:barycentric`, `rray:instance_id`,
//! `rray:geometry_id`, `rray:part_id`, `rray:primitive_id`); `normalmap`, `bump`,
//! `heighttonormal`;
//! `artistic_ior`. Closure nodes are compiled by [`compile_surface`].

use std::collections::{BTreeMap, HashMap};

use rray_shade::{Address, Binary, Closure, Cmp, Geom, Op, Out, Program, Reg, Scatter, Surface, TextureSlot, Unary, V4};

use rray_color::{conversion, space::to_f32, ColorSpace};

use crate::graph::{Graph, Input, Node, Value};
use crate::library::Library;

/// Result of compiling one material's bindings.
#[derive(Clone, Debug, Default)]
pub struct Compiled {
    pub program: Program,
    /// Node categories that couldn't be compiled (with counts)
    pub unsupported: BTreeMap<String, usize>,
    /// Bindings dropped because their source couldn't be compiled
    pub dropped: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Val {
    Const(V4),
    Reg(Reg),
}

struct Scope<'g> {
    id: usize,
    graph: &'g Graph,
    /// Compiled interface inputs (compound node implementations)
    iface: HashMap<String, Val>,
    /// String-valued interface inputs (file names, address modes)
    iface_str: HashMap<String, String>,
}

struct Compiler<'a> {
    lib: Option<&'a Library>,
    resolve_file: &'a dyn Fn(&str) -> String,
    prog: Program,
    consts: HashMap<[u32; 4], Reg>,
    memo: HashMap<(usize, String, String), Option<Val>>,
    slots: HashMap<TextureSlot, u32>,
    unsupported: BTreeMap<String, usize>,
    next_scope: usize,
    depth: usize,
    /// The renderer's working colour space: colour values (constants and colour
    /// texture reads) are converted into it; data (vectors, floats, raw textures) never
    working: ColorSpace,
}

const MAX_DEPTH: usize = 128;

/// The linear colour space a MaterialX / USD colour-space name refers to (its
/// primaries; the transfer function is the texture system's business).
fn primaries_of(cs: &str) -> ColorSpace {
    let cs = cs.to_ascii_lowercase();
    if cs.contains("acescg") || cs.contains("ap1") {
        ColorSpace::AcesCg
    } else if cs.contains("aces2065") || cs.contains("ap0") {
        ColorSpace::Aces2065
    } else {
        ColorSpace::LinRec709
    }
}

/// Compile `bindings` (output name → source in `graph`) into a program.
/// `resolve_file` turns file names found in the graph into absolute paths.
pub fn compile(
    graph: &Graph,
    bindings: &[(String, Input)],
    lib: Option<&Library>,
    resolve_file: &dyn Fn(&str) -> String,
) -> Compiled {
    compile_in(graph, bindings, lib, resolve_file, ColorSpace::LinRec709)
}

/// [`compile`] for a renderer working in `working`: colour constants and colour
/// texture reads are converted into it (linear Rec.709 = no conversion).
pub fn compile_in(
    graph: &Graph,
    bindings: &[(String, Input)],
    lib: Option<&Library>,
    resolve_file: &dyn Fn(&str) -> String,
    working: ColorSpace,
) -> Compiled {
    let mut c = Compiler {
        lib,
        resolve_file,
        prog: Program::default(),
        consts: HashMap::new(),
        memo: HashMap::new(),
        slots: HashMap::new(),
        unsupported: BTreeMap::new(),
        next_scope: 1,
        depth: 0,
        working,
    };
    let root = Scope { id: 0, graph, iface: HashMap::new(), iface_str: HashMap::new() };
    let mut dropped = Vec::new();
    for (name, input) in bindings {
        match c.input(&root, input) {
            Some(v) => {
                let r = c.reg(v);
                c.prog.outputs.push((name.clone(), r));
            }
            None => dropped.push(name.clone()),
        }
    }
    Compiled { program: c.prog, unsupported: c.unsupported, dropped }
}

/// Compile a closure surface: the `surface` / `surface_unlit` node `shader` in
/// `graph` and the BSDF closures feeding it (MaterialX pbrlib). Every closure
/// parameter becomes a program output; the tree is stored in `program.surface`.
pub fn compile_surface(graph: &Graph, shader: &str, lib: Option<&Library>, resolve_file: &dyn Fn(&str) -> String) -> Compiled {
    compile_surface_in(graph, shader, lib, resolve_file, ColorSpace::LinRec709)
}

/// [`compile_surface`] for a renderer working in `working` (see [`compile_in`]).
pub fn compile_surface_in(
    graph: &Graph,
    shader: &str,
    lib: Option<&Library>,
    resolve_file: &dyn Fn(&str) -> String,
    working: ColorSpace,
) -> Compiled {
    let mut c = Compiler {
        lib,
        resolve_file,
        prog: Program::default(),
        consts: HashMap::new(),
        memo: HashMap::new(),
        slots: HashMap::new(),
        unsupported: BTreeMap::new(),
        next_scope: 1,
        depth: 0,
        working,
    };
    let root = Scope { id: 0, graph, iface: HashMap::new(), iface_str: HashMap::new() };
    let surface = match graph.nodes.get(shader) {
        Some(node) => c.surface(&root, shader, node),
        None => Surface::default(),
    };
    c.prog.surface = Some(surface);
    Compiled { program: c.prog, unsupported: c.unsupported, dropped: Vec::new() }
}

/// Component of a named output, for nodes whose outputs are channels
/// (`outputs:r` of UsdUVTexture, `outx` of separate nodes, …).
fn channel(output: Option<&str>) -> Option<u8> {
    match output? {
        "r" | "x" | "outr" | "outx" => Some(0),
        "g" | "y" | "outg" | "outy" => Some(1),
        "b" | "z" | "outb" | "outz" => Some(2),
        "a" | "w" | "outa" | "outw" => Some(3),
        _ => None,
    }
}

/// Renderer-provided geometric properties readable through `geompropvalue`
/// (`geomprop`) or `UsdPrimvarReader` (`varname`).
fn builtin_geomprop(name: &str) -> Option<Geom> {
    Some(match name {
        "rray:Ng" => Geom::GeometricNormal,
        "rray:Ns" => Geom::SmoothNormal,
        "rray:barycentric" => Geom::Barycentric,
        "rray:instance_id" => Geom::InstanceId,
        "rray:geometry_id" => Geom::GeometryId,
        "rray:part_id" => Geom::PartId,
        "rray:primitive_id" => Geom::PrimitiveId,
        "rray:strandV" => Geom::StrandV,
        "rray:strandRandom" => Geom::StrandRandom,
        _ => return None,
    })
}

/// Components a vector node works on, from its type signature (default 3).
fn vec_width(node: &Node) -> u8 {
    let sig = node.nodedef.as_deref().unwrap_or(&node.ty);
    if sig.contains("vector2") {
        2
    } else if sig.contains("vector4") || sig.contains("color4") {
        4
    } else {
        3
    }
}

#[inline]
fn map2(a: V4, b: V4, f: impl Fn(f32, f32) -> f32) -> V4 {
    [f(a[0], b[0]), f(a[1], b[1]), f(a[2], b[2]), f(a[3], b[3])]
}

#[derive(Clone, Copy)]
enum Bin {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
}

impl<'a> Compiler<'a> {
    // ----- registers and emission ----------------------------------------

    fn alloc(&mut self) -> Reg {
        let r = self.prog.registers;
        self.prog.registers = self.prog.registers.saturating_add(1);
        r
    }

    fn const_reg(&mut self, v: V4) -> Reg {
        let key = v.map(f32::to_bits);
        if let Some(&r) = self.consts.get(&key) {
            return r;
        }
        let r = self.alloc();
        self.prog.consts.push((r, v));
        self.consts.insert(key, r);
        r
    }

    fn reg(&mut self, v: Val) -> Reg {
        match v {
            Val::Reg(r) => r,
            Val::Const(c) => self.const_reg(c),
        }
    }

    fn bin(&mut self, op: Bin, a: Val, b: Val) -> Val {
        if let (Val::Const(x), Val::Const(y)) = (a, b) {
            return Val::Const(match op {
                Bin::Add => map2(x, y, |p, q| p + q),
                Bin::Sub => map2(x, y, |p, q| p - q),
                Bin::Mul => map2(x, y, |p, q| p * q),
                Bin::Div => map2(x, y, |p, q| if q != 0.0 { p / q } else { 0.0 }),
                Bin::Min => map2(x, y, f32::min),
                Bin::Max => map2(x, y, f32::max),
            });
        }
        let (a, b) = (self.reg(a), self.reg(b));
        let dst = self.alloc();
        self.prog.ops.push(match op {
            Bin::Add => Op::Add { dst, a, b },
            Bin::Sub => Op::Sub { dst, a, b },
            Bin::Mul => Op::Mul { dst, a, b },
            Bin::Div => Op::Div { dst, a, b },
            Bin::Min => Op::Min { dst, a, b },
            Bin::Max => Op::Max { dst, a, b },
        });
        Val::Reg(dst)
    }

    fn extract(&mut self, v: Val, index: u8) -> Val {
        match v {
            Val::Const(c) => Val::Const([c[(index as usize).min(3)]; 4]),
            Val::Reg(src) => {
                let dst = self.alloc();
                self.prog.ops.push(Op::Extract { dst, src, index });
                Val::Reg(dst)
            }
        }
    }

    fn affine2(&mut self, v: Val, m: [f32; 6]) -> Val {
        if m == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            return v;
        }
        match v {
            Val::Const(c) => Val::Const([m[0] * c[0] + m[1] * c[1] + m[2], m[3] * c[0] + m[4] * c[1] + m[5], c[2], c[3]]),
            Val::Reg(src) => {
                let dst = self.alloc();
                self.prog.ops.push(Op::Affine2 { dst, src, m });
                Val::Reg(dst)
            }
        }
    }

    fn texcoord(&mut self, scope: &Scope) -> Val {
        // One texcoord read per scope is enough
        let key = (scope.id, "\u{1}texcoord".to_string(), String::new());
        if let Some(Some(v)) = self.memo.get(&key) {
            return *v;
        }
        let dst = self.alloc();
        self.prog.ops.push(Op::TexCoord { dst });
        self.memo.insert(key, Some(Val::Reg(dst)));
        Val::Reg(dst)
    }

    // ----- inputs ----------------------------------------------------------

    fn input(&mut self, scope: &Scope, input: &Input) -> Option<Val> {
        match input {
            Input::Value(v) => v.to_v4().map(Val::Const),
            Input::Node { node, output } => self.output(scope, node, output.as_deref()),
            Input::Interface(name) => scope.iface.get(name).copied(),
        }
    }

    /// A node input: its connection or value, else the library default, else `default`.
    /// `None` if it's connected to something that couldn't be compiled.
    fn get(&mut self, scope: &Scope, node: &Node, name: &str, default: V4) -> Option<Val> {
        match node.inputs.get(name) {
            Some(i) => match self.input(scope, i) {
                // Literal values are converted here; connections were converted at their
                // source, interface values where the outer graph supplied them
                Some(v) if matches!(i, Input::Value(_)) => Some(self.color_value(node, name, v)),
                Some(v) => Some(v),
                // A value that isn't numeric, or an unbound interface input: use defaults
                None if !matches!(i, Input::Node { .. }) => {
                    let d = self.default_of(node, name, default);
                    Some(self.color_value(node, name, d))
                }
                None => None,
            },
            None => {
                let d = self.default_of(node, name, default);
                Some(self.color_value(node, name, d))
            }
        }
    }

    /// [`Compiler::get`] without colour conversion (for values converted later as a whole).
    fn get_raw(&mut self, scope: &Scope, node: &Node, name: &str, default: V4) -> Option<Val> {
        match node.inputs.get(name) {
            Some(i) => match self.input(scope, i) {
                Some(v) => Some(v),
                None if !matches!(i, Input::Node { .. }) => Some(self.default_of(node, name, default)),
                None => None,
            },
            None => Some(self.default_of(node, name, default)),
        }
    }

    /// Convert a colour value to the working space: `v` (in the colour space authored
    /// on the input, else linear Rec.709) when the input is colour-typed.
    fn color_value(&mut self, node: &Node, name: &str, v: Val) -> Val {
        if self.working == ColorSpace::LinRec709 && node.colorspace.get(name).is_none() {
            return v; // the common case: nothing to convert
        }
        let ty = self
            .lib
            .and_then(|l| l.nodedef_for(node))
            .and_then(|d| d.inputs.get(name).map(|(t, _)| t.clone()))
            .or_else(|| (node.category == "constant" && name == "value").then(|| node.ty.clone()))
            .unwrap_or_default();
        if !ty.starts_with("color") || is_distance(name) {
            return v;
        }
        let from = node.colorspace.get(name).map_or(ColorSpace::LinRec709, |cs| primaries_of(cs));
        self.to_working(v, from)
    }

    /// `v` (an RGB[A] colour in `from`) in the working space: constants fold at
    /// compile time, registers get three dot products.
    fn to_working(&mut self, v: Val, from: ColorSpace) -> Val {
        if from == self.working {
            return v;
        }
        let m = to_f32(&conversion(from, self.working));
        let row = |r: [f32; 3]| Val::Const([r[0], r[1], r[2], 0.0]);
        let x = self.dot(v, row(m[0]), 3);
        let y = self.dot(v, row(m[1]), 3);
        let z = self.dot(v, row(m[2]), 3);
        let w = self.extract(v, 3);
        self.combine([x, y, z, w])
    }

    fn default_of(&self, node: &Node, name: &str, default: V4) -> Val {
        let lib = self.lib.and_then(|l| l.default_input(node, name)).and_then(Value::to_v4);
        Val::Const(lib.unwrap_or(default))
    }

    /// A constant 2-vector input (placement parameters); connected ones fall back to `default`.
    fn get_v2(&mut self, scope: &Scope, node: &Node, name: &str, default: [f32; 2]) -> [f32; 2] {
        match self.get(scope, node, name, [default[0], default[1], 0.0, 0.0]) {
            Some(Val::Const(v)) => [v[0], v[1]],
            _ => default,
        }
    }

    fn get_f(&mut self, scope: &Scope, node: &Node, name: &str, default: f32) -> f32 {
        match self.get(scope, node, name, [default; 4]) {
            Some(Val::Const(v)) => v[0],
            _ => default,
        }
    }

    fn get_str(&self, scope: &Scope, node: &Node, name: &str) -> Option<String> {
        match node.inputs.get(name)? {
            Input::Value(Value::String(s)) => Some(s.clone()),
            Input::Interface(i) => scope.iface_str.get(i).cloned(),
            _ => None,
        }
    }

    // ----- nodes -------------------------------------------------------------

    fn output(&mut self, scope: &Scope, name: &str, output: Option<&str>) -> Option<Val> {
        let key = (scope.id, name.to_string(), output.unwrap_or("").to_string());
        if let Some(v) = self.memo.get(&key) {
            return *v;
        }
        if self.depth > MAX_DEPTH {
            return None;
        }
        self.depth += 1;
        let v = match scope.graph.nodes.get(name) {
            Some(node) => self.node(scope, node, output),
            None => None,
        };
        self.depth -= 1;
        self.memo.insert(key, v);
        v
    }

    fn node(&mut self, scope: &Scope, node: &Node, output: Option<&str>) -> Option<Val> {
        let native = self.native(scope, node, output);
        match native {
            Some(Some(v)) => match channel(output) {
                Some(ch) => Some(self.extract(v, ch)),
                None => Some(v),
            },
            Some(None) => None,
            None => {
                // Not native: inline its library implementation, if any
                if let Some(v) = self.compound(scope, node, output) {
                    return v;
                }
                let label = if node.ty.is_empty() { node.category.clone() } else { format!("{} ({})", node.category, node.ty) };
                *self.unsupported.entry(label).or_default() += 1;
                None
            }
        }
    }

    // ----- closures (MaterialX pbrlib) ------------------------------------

    /// A closure parameter as a program output. A connection that can't be compiled
    /// falls back to the default (and is reported as unsupported), so one missing
    /// pattern node doesn't drop the whole lobe.
    fn param(&mut self, scope: &Scope, node_name: &str, node: &Node, input: &str, default: V4) -> Out {
        let v = self.get(scope, node, input, default).unwrap_or_else(|| self.default_of(node, input, default));
        let r = self.reg(v);
        self.prog.outputs.push((format!("{node_name}.{input}"), r));
        (self.prog.outputs.len() - 1) as Out
    }

    fn surface(&mut self, scope: &Scope, name: &str, node: &Node) -> Surface {
        match node.category.as_str() {
            "surface" => {
                let bsdf = self.child_closure(scope, node, "bsdf");
                let emission = match node.inputs.get("edf") {
                    Some(Input::Node { node: edf, .. }) => scope.graph.nodes.get(edf).and_then(|e| match e.category.as_str() {
                        "uniform_edf" => Some(self.param(scope, edf, e, "color", [1.0; 4])),
                        // Angle-dependent EDF: its normal-incidence color for now
                        "generalized_schlick_edf" => Some(self.param(scope, edf, e, "color0", [1.0; 4])),
                        other => {
                            *self.unsupported.entry(format!("{other} (EDF)")).or_default() += 1;
                            None
                        }
                    }),
                    _ => None,
                };
                let opacity = Some(self.param(scope, name, node, "opacity", [1.0; 4]));
                Surface { bsdf, emission, opacity }
            }
            "surface_unlit" => {
                // emission × emission_color, no BSDF
                let e = self.get(scope, node, "emission", [1.0; 4]).unwrap_or(Val::Const([1.0; 4]));
                let ec = self.get(scope, node, "emission_color", [1.0; 4]).unwrap_or(Val::Const([1.0; 4]));
                let v = self.bin(Bin::Mul, e, ec);
                let r = self.reg(v);
                self.prog.outputs.push((format!("{name}.emission"), r));
                let emission = Some((self.prog.outputs.len() - 1) as Out);
                let opacity = Some(self.param(scope, name, node, "opacity", [1.0; 4]));
                Surface { bsdf: None, emission, opacity }
            }
            other => {
                // A surface made by a library graph (`rray_hair`): its `surface`
                if let Some(s) = self.compound_surface(scope, node) {
                    return s;
                }
                *self.unsupported.entry(format!("{other} (surface)")).or_default() += 1;
                Surface::default()
            }
        }
    }

    /// A lobe's `normal` input, only when connected (e.g. to a normal map); `None`
    /// means the surface's shading normal.
    fn lobe_normal(&mut self, scope: &Scope, node_name: &str, node: &Node) -> Option<Out> {
        match node.inputs.get("normal") {
            Some(i @ Input::Node { .. }) => {
                let v = self.input(scope, i)?;
                let r = self.reg(v);
                self.prog.outputs.push((format!("{node_name}.normal"), r));
                Some((self.prog.outputs.len() - 1) as Out)
            }
            _ => None,
        }
    }

    fn child_closure(&mut self, scope: &Scope, node: &Node, input: &str) -> Option<Closure> {
        match node.inputs.get(input) {
            Some(Input::Node { node: n, .. }) => self.closure(scope, n),
            _ => None,
        }
    }

    fn closure(&mut self, scope: &Scope, name: &str) -> Option<Closure> {
        if self.depth > MAX_DEPTH {
            return None;
        }
        let node = scope.graph.nodes.get(name)?;
        self.depth += 1;
        let one = [1.0f32; 4];
        let grey = [0.18, 0.18, 0.18, 1.0];
        let alpha = [0.05, 0.05, 0.0, 0.0];
        let scatter = |c: &Self| Scatter::parse(&c.get_str(scope, node, "scatter_mode").unwrap_or_default());
        let c = match node.category.as_str() {
            "oren_nayar_diffuse_bsdf" | "burley_diffuse_bsdf" => Some(Closure::Diffuse {
                weight: self.param(scope, name, node, "weight", one),
                color: self.param(scope, name, node, "color", grey),
                roughness: self.param(scope, name, node, "roughness", [0.0; 4]),
                normal: self.lobe_normal(scope, name, node),
            }),
            "dielectric_bsdf" => Some(Closure::Dielectric {
                weight: self.param(scope, name, node, "weight", one),
                tint: self.param(scope, name, node, "tint", one),
                ior: self.param(scope, name, node, "ior", [1.5; 4]),
                roughness: self.param(scope, name, node, "roughness", alpha),
                scatter: scatter(self),
                film_thickness: self.param(scope, name, node, "thinfilm_thickness", [0.0; 4]),
                film_ior: self.param(scope, name, node, "thinfilm_ior", [1.5; 4]),
                normal: self.lobe_normal(scope, name, node),
            }),
            "conductor_bsdf" => Some(Closure::Conductor {
                weight: self.param(scope, name, node, "weight", one),
                // MaterialX defaults: gold
                ior: self.param(scope, name, node, "ior", [0.18, 0.42, 1.37, 1.0]),
                extinction: self.param(scope, name, node, "extinction", [3.42, 2.35, 1.77, 1.0]),
                roughness: self.param(scope, name, node, "roughness", alpha),
                film_thickness: self.param(scope, name, node, "thinfilm_thickness", [0.0; 4]),
                film_ior: self.param(scope, name, node, "thinfilm_ior", [1.5; 4]),
                normal: self.lobe_normal(scope, name, node),
            }),
            "generalized_schlick_bsdf" => Some(Closure::Schlick {
                weight: self.param(scope, name, node, "weight", one),
                color0: self.param(scope, name, node, "color0", one),
                color90: self.param(scope, name, node, "color90", one),
                exponent: self.param(scope, name, node, "exponent", [5.0; 4]),
                roughness: self.param(scope, name, node, "roughness", alpha),
                scatter: scatter(self),
                normal: self.lobe_normal(scope, name, node),
            }),
            "sheen_bsdf" => Some(Closure::Sheen {
                weight: self.param(scope, name, node, "weight", one),
                color: self.param(scope, name, node, "color", one),
                roughness: self.param(scope, name, node, "roughness", [0.3; 4]),
                normal: self.lobe_normal(scope, name, node),
            }),
            "translucent_bsdf" => Some(Closure::Translucent {
                weight: self.param(scope, name, node, "weight", one),
                color: self.param(scope, name, node, "color", one),
                normal: self.lobe_normal(scope, name, node),
            }),
            "chiang_hair_bsdf" | "rray_hair_bsdf" => Some(Closure::ChiangHair {
                weight: self.param(scope, name, node, "weight", one),
                tint_r: self.param(scope, name, node, "tint_R", one),
                tint_tt: self.param(scope, name, node, "tint_TT", one),
                tint_trt: self.param(scope, name, node, "tint_TRT", one),
                ior: self.param(scope, name, node, "ior", [1.55; 4]),
                roughness_r: self.param(scope, name, node, "roughness_R", [0.1, 0.1, 0.0, 0.0]),
                roughness_tt: self.param(scope, name, node, "roughness_TT", [0.05, 0.05, 0.0, 0.0]),
                roughness_trt: self.param(scope, name, node, "roughness_TRT", [0.2, 0.2, 0.0, 0.0]),
                cuticle_angle: self.param(scope, name, node, "cuticle_angle", [0.5; 4]),
                absorption: self.param(scope, name, node, "absorption_coefficient", [0.0; 4]),
                medulla: self.param(scope, name, node, "medulla", [0.0; 4]),
            }),
            "subsurface_bsdf" => Some(Closure::Subsurface {
                weight: self.param(scope, name, node, "weight", one),
                color: self.param(scope, name, node, "color", grey),
                radius: self.param(scope, name, node, "radius", one),
                anisotropy: self.param(scope, name, node, "anisotropy", [0.0; 4]),
                normal: self.lobe_normal(scope, name, node),
            }),
            "layer" => {
                let top = self.child_closure(scope, node, "top");
                let base = self.child_closure(scope, node, "base");
                match (top, base) {
                    (Some(t), Some(b)) => Some(Closure::Layer { top: Box::new(t), base: Box::new(b) }),
                    (t, b) => t.or(b),
                }
            }
            "mix" => {
                let fg = self.child_closure(scope, node, "fg");
                let bg = self.child_closure(scope, node, "bg");
                let mix = self.param(scope, name, node, "mix", [0.0; 4]);
                match (fg, bg) {
                    (Some(f), Some(b)) => Some(Closure::Mix { fg: Box::new(f), bg: Box::new(b), mix }),
                    // One side missing (unsupported lobe): keep the other with its share
                    (Some(f), None) => Some(Closure::Scale { bsdf: Box::new(f), weight: mix }),
                    (None, Some(b)) => {
                        // bg's share is 1 − mix, computed from the mix output's register
                        let reg = self.prog.outputs[mix as usize].1;
                        let v = self.bin(Bin::Sub, Val::Const(one), Val::Reg(reg));
                        let r = self.reg(v);
                        self.prog.outputs.push((format!("{name}.one_minus_mix"), r));
                        Some(Closure::Scale { bsdf: Box::new(b), weight: (self.prog.outputs.len() - 1) as Out })
                    }
                    (None, None) => None,
                }
            }
            "add" => {
                let a = self.child_closure(scope, node, "in1");
                let b = self.child_closure(scope, node, "in2");
                match (a, b) {
                    (Some(a), Some(b)) => Some(Closure::Add { a: Box::new(a), b: Box::new(b) }),
                    (a, b) => a.or(b),
                }
            }
            "multiply" => {
                let bsdf = self.child_closure(scope, node, "in1");
                let weight = self.param(scope, name, node, "in2", one);
                bsdf.map(|b| Closure::Scale { bsdf: Box::new(b), weight })
            }
            other => {
                *self.unsupported.entry(format!("{other} (BSDF)")).or_default() += 1;
                None
            }
        };
        self.depth -= 1;
        c
    }

    /// `None` = not a native node; `Some(None)` = native but an input failed.
    fn native(&mut self, scope: &Scope, node: &Node, output: Option<&str>) -> Option<Option<Val>> {
        let z = [0.0f32; 4];
        let one = [1.0f32; 4];
        let r = match node.category.as_str() {
            "constant" => self.get(scope, node, "value", z),
            "texcoord" => Some(self.texcoord(scope)),
            // Built-in geometric properties (renderer data, not authored primvars)
            "geompropvalue" | "UsdPrimvarReader" if builtin_geomprop(&self.geomprop_name(scope, node)).is_some() => {
                let what = builtin_geomprop(&self.geomprop_name(scope, node)).unwrap_or(Geom::InstanceId);
                Some(self.geom(scope, what))
            }
            // Authored primvars by name; empty / UV-set names mean the main UVs
            "geompropvalue" | "UsdPrimvarReader" => {
                let name = self.geomprop_name(scope, node);
                let uv_set = name.is_empty() || ["st", "uv", "st0", "st_0", "UVMap", "map1"].contains(&name.as_str());
                if uv_set && (node.ty == "vector2" || node.ty.is_empty()) {
                    Some(self.texcoord(scope))
                } else {
                    let input = if node.category == "UsdPrimvarReader" { "fallback" } else { "default" };
                    if node.ty.starts_with("color") {
                        // Colour primvars (displayColor, …) are Rec.709: read with the raw
                        // default, then convert the whole read once
                        let default = self.get_raw(scope, node, input, z).unwrap_or(Val::Const(z));
                        let read = self.primvar(name, default);
                        Some(self.to_working(read, ColorSpace::LinRec709))
                    } else {
                        let default = self.get(scope, node, input, z).unwrap_or(Val::Const(z));
                        Some(self.primvar(name, default))
                    }
                }
            }
            "image" | "tiledimage" | "UsdUVTexture" => self.image(scope, node),
            "noise2d" | "noise3d" | "fractal3d" | "cellnoise2d" | "cellnoise3d" => self.noise(scope, node),
            "add" | "subtract" | "multiply" | "divide" | "min" | "max" => {
                let (op, d2) = match node.category.as_str() {
                    "add" => (Bin::Add, z),
                    "subtract" => (Bin::Sub, z),
                    "multiply" => (Bin::Mul, one),
                    "divide" => (Bin::Div, one),
                    "min" => (Bin::Min, z),
                    _ => (Bin::Max, z),
                };
                let a = self.get(scope, node, "in1", z);
                let b = self.get(scope, node, "in2", d2);
                match (a, b) {
                    (Some(a), Some(b)) => Some(self.bin(op, a, b)),
                    _ => None,
                }
            }
            "mix" => {
                let (fg, bg, t) = (self.get(scope, node, "fg", z), self.get(scope, node, "bg", z), self.get(scope, node, "mix", z));
                match (fg, bg, t) {
                    (Some(Val::Const(f)), Some(Val::Const(b)), Some(Val::Const(t))) => {
                        Some(Val::Const(map2(f, b, |f, b| b + (f - b) * t[0])))
                    }
                    (Some(fg), Some(bg), Some(t)) => {
                        let (fg, bg, t) = (self.reg(fg), self.reg(bg), self.reg(t));
                        let dst = self.alloc();
                        self.prog.ops.push(Op::Mix { dst, fg, bg, t });
                        Some(Val::Reg(dst))
                    }
                    _ => None,
                }
            }
            "extract" => {
                let index = self.get_f(scope, node, "index", 0.0).max(0.0) as u8;
                self.get(scope, node, "in", z).map(|v| self.extract(v, index))
            }
            "dot" | "convert" => self.get(scope, node, "in", z),
            "place2d" => {
                let uv = match node.inputs.get("texcoord") {
                    Some(i) => match self.input(scope, i) {
                        Some(v) => v,
                        None => return Some(None),
                    },
                    None => self.texcoord(scope),
                };
                let s = self.get_v2(scope, node, "scale", [1.0, 1.0]);
                let pivot = self.get_v2(scope, node, "pivot", [0.0, 0.0]);
                let off = self.get_v2(scope, node, "offset", [0.0, 0.0]);
                let rot = self.get_f(scope, node, "rotate", 0.0);
                // place2d moves the *texture*: coordinates get the inverse transform
                let inv = |x: f32| 1.0 / if x.abs() < 1e-6 { 1e-6f32.copysign(x) } else { x };
                Some(self.affine2(uv, affine(pivot, [inv(s[0]), inv(s[1])], -rot, [-off[0], -off[1]])))
            }
            "UsdTransform2d" => {
                let v = match self.get(scope, node, "in", z) {
                    Some(v) => v,
                    None => return Some(None),
                };
                let s = self.get_v2(scope, node, "scale", [1.0, 1.0]);
                let t = self.get_v2(scope, node, "translation", [0.0, 0.0]);
                let rot = self.get_f(scope, node, "rotation", 0.0);
                Some(self.affine2(v, affine([0.0, 0.0], s, rot, t)))
            }
            // ---- math ----
            cat @ ("absval" | "floor" | "ceil" | "round" | "sign" | "sqrt" | "exp" | "ln" | "sin" | "cos" | "tan" | "asin"
            | "acos") => {
                let f = match cat {
                    "absval" => Unary::Abs,
                    "floor" => Unary::Floor,
                    "ceil" => Unary::Ceil,
                    "round" => Unary::Round,
                    "sign" => Unary::Sign,
                    "sqrt" => Unary::Sqrt,
                    "exp" => Unary::Exp,
                    "ln" => Unary::Ln,
                    "sin" => Unary::Sin,
                    "cos" => Unary::Cos,
                    "tan" => Unary::Tan,
                    "asin" => Unary::Asin,
                    _ => Unary::Acos,
                };
                self.get(scope, node, "in", z).map(|v| self.unary(f, v))
            }
            cat @ ("power" | "safepower" | "modulo" | "atan2") => {
                let (f, d1, d2) = match cat {
                    "power" => (Binary::Pow, z, one),
                    "safepower" => (Binary::SafePow, z, one),
                    "modulo" => (Binary::Mod, z, one),
                    _ => (Binary::Atan2, z, one),
                };
                match (self.get(scope, node, "in1", d1), self.get(scope, node, "in2", d2)) {
                    (Some(a), Some(b)) => Some(self.binary(f, a, b)),
                    _ => None,
                }
            }
            "invert" => match (self.get(scope, node, "amount", one), self.get(scope, node, "in", z)) {
                (Some(a), Some(x)) => Some(self.bin(Bin::Sub, a, x)),
                _ => None,
            },
            "clamp" | "smoothstep" => {
                let smooth = node.category == "smoothstep";
                let x = self.get(scope, node, "in", z);
                let lo = self.get(scope, node, "low", z);
                let hi = self.get(scope, node, "high", one);
                match (x, lo, hi) {
                    (Some(x), Some(lo), Some(hi)) => Some(self.ternary(smooth, x, lo, hi)),
                    _ => None,
                }
            }
            "remap" | "range" => self.remap_node(scope, node),
            "contrast" => self.contrast_node(scope, node),
            // ---- vectors ----
            "dotproduct" => {
                let n = vec_width(node);
                match (self.get(scope, node, "in1", z), self.get(scope, node, "in2", z)) {
                    (Some(a), Some(b)) => Some(self.dot(a, b, n)),
                    _ => None,
                }
            }
            "crossproduct" => match (self.get(scope, node, "in1", z), self.get(scope, node, "in2", z)) {
                (Some(a), Some(b)) => Some(self.cross(a, b)),
                _ => None,
            },
            "normalize" => {
                let n = vec_width(node);
                self.get(scope, node, "in", z).map(|v| self.normalize(v, n))
            }
            "magnitude" => {
                let n = vec_width(node);
                self.get(scope, node, "in", z).map(|v| self.length(v, n))
            }
            "distance" => {
                let n = vec_width(node);
                match (self.get(scope, node, "in1", z), self.get(scope, node, "in2", z)) {
                    (Some(a), Some(b)) => {
                        let d = self.bin(Bin::Sub, a, b);
                        Some(self.length(d, n))
                    }
                    _ => None,
                }
            }
            cat @ ("combine2" | "combine3" | "combine4") => self.combine_node(scope, node, cat),
            "luminance" => self.luminance_node(scope, node),
            // ---- conditionals: value1 ⋄ value2 ? in1 : in2 ----
            cat @ ("ifgreater" | "ifgreatereq" | "ifequal") => self.conditional_node(scope, node, cat),
            // ---- geometry data (world space) ----
            // `space`: MaterialX defaults to "object" for these ("model" is treated the same)
            cat @ ("position" | "normal" | "tangent" | "bitangent") => {
                let world = self.get_str(scope, node, "space").as_deref() == Some("world");
                let what = match (cat, world) {
                    ("position", true) => Geom::Position,
                    ("position", false) => Geom::PositionObject,
                    ("normal", true) => Geom::Normal,
                    ("normal", false) => Geom::NormalObject,
                    ("tangent", true) => Geom::Tangent,
                    ("tangent", false) => Geom::TangentObject,
                    (_, true) => Geom::Bitangent,
                    (_, false) => Geom::BitangentObject,
                };
                Some(self.geom(scope, what))
            }
            "viewdirection" => Some(self.geom(scope, Geom::View)),
            // ---- normal mapping (tangent space) ----
            "normalmap" => self.normalmap_node(scope, node),
            // ---- bump mapping (height → normal) ----
            "bump" => self.bump_node(scope, node, false),
            "heighttonormal" => self.bump_node(scope, node, true),
            // ---- conductor IOR from artist colours (two outputs) ----
            "artistic_ior" => self.artistic_ior_node(scope, node, output),
            // ---- hair (MaterialX pbrlib's Chiang helpers) ----
            "chiang_hair_roughness" => self.hair_roughness_node(scope, node, output),
            "chiang_hair_absorption_from_color" => self.hair_absorption_node(scope, node),
            "deon_hair_absorption_from_melanin" => self.melanin_node(scope, node),
            _ => return None,
        };
        Some(r)
    }

    // ----- node bodies whose inputs may fail (`?` = input failed) ---------

    fn remap_node(&mut self, scope: &Scope, node: &Node) -> Option<Val> {
        let (z, one) = ([0.0f32; 4], [1.0f32; 4]);
        let _ = (z, one);
        let x = self.get(scope, node, "in", z)?;
        let (il, ih) = (self.get(scope, node, "inlow", z)?, self.get(scope, node, "inhigh", one)?);
        let (ol, oh) = (self.get(scope, node, "outlow", z)?, self.get(scope, node, "outhigh", one)?);
        // t = (in − inlow) / (inhigh − inlow)
        let num = self.bin(Bin::Sub, x, il);
        let den = self.bin(Bin::Sub, ih, il);
        let mut t = self.bin(Bin::Div, num, den);
        if node.category == "range" {
            // range: t^(1/gamma), optional clamp to [0, 1]
            let gamma = self.get(scope, node, "gamma", one)?;
            if gamma != Val::Const(one) {
                let inv = self.bin(Bin::Div, Val::Const(one), gamma);
                t = self.binary(Binary::Pow, t, inv);
            }
        }
        let span = self.bin(Bin::Sub, oh, ol);
        let scaled = self.bin(Bin::Mul, t, span);
        let mut out = self.bin(Bin::Add, scaled, ol);
        if node.category == "range" && self.get_f(scope, node, "doclamp", 0.0) != 0.0 {
            out = self.ternary(false, out, ol, oh);
        }
        Some(out)
    }

    fn contrast_node(&mut self, scope: &Scope, node: &Node) -> Option<Val> {
        let (z, one) = ([0.0f32; 4], [1.0f32; 4]);
        let _ = (z, one);
        // (in − pivot) · amount + pivot
        let x = self.get(scope, node, "in", z)?;
        let amount = self.get(scope, node, "amount", one)?;
        let pivot = self.get(scope, node, "pivot", [0.5; 4])?;
        let d = self.bin(Bin::Sub, x, pivot);
        let s = self.bin(Bin::Mul, d, amount);
        Some(self.bin(Bin::Add, s, pivot))
    }

    fn combine_node(&mut self, scope: &Scope, node: &Node, cat: &str) -> Option<Val> {
        let (z, one) = ([0.0f32; 4], [1.0f32; 4]);
        let _ = (z, one);
        let count = match cat {
            "combine2" => 2,
            "combine3" => 3,
            _ => 4,
        };
        let names = ["in1", "in2", "in3", "in4"];
        let mut parts = [Val::Const(z); 4];
        for (i, n) in names.iter().enumerate().take(count) {
            parts[i] = self.get(scope, node, n, z)?;
        }
        if count == 3 {
            parts[3] = Val::Const(one); // color3 / vector3 keep w = 1
        }
        Some(self.combine(parts))
    }

    fn luminance_node(&mut self, scope: &Scope, node: &Node) -> Option<Val> {
        let (z, one) = ([0.0f32; 4], [1.0f32; 4]);
        let _ = (z, one);
        let x = self.get(scope, node, "in", z)?;
        let coeffs = self.get(scope, node, "lumacoeffs", [0.272_228_7, 0.674_081_8, 0.053_689_5, 0.0])?;
        Some(self.dot(x, coeffs, 3))
    }

    fn conditional_node(&mut self, scope: &Scope, node: &Node, cat: &str) -> Option<Val> {
        let (z, one) = ([0.0f32; 4], [1.0f32; 4]);
        let _ = (z, one);
        let cmp = match cat {
            "ifgreater" => Cmp::Greater,
            "ifgreatereq" => Cmp::GreaterEq,
            _ => Cmp::Equal,
        };
        let a = self.get(scope, node, "value1", one)?;
        let b = self.get(scope, node, "value2", z)?;
        let t = self.get(scope, node, "in1", z)?;
        let f = self.get(scope, node, "in2", z)?;
        Some(self.select(cmp, a, b, t, f))
    }

    fn normalmap_node(&mut self, scope: &Scope, node: &Node) -> Option<Val> {
        let (z, one) = ([0.0f32; 4], [1.0f32; 4]);
        let _ = (z, one);
        let texel = self.get(scope, node, "in", [0.5, 0.5, 1.0, 0.0])?;
        let scale = self.get(scope, node, "scale", one)?;
        let normal = match node.inputs.get("normal") {
            Some(i) => self.input(scope, i)?,
            None => self.geom(scope, Geom::Normal),
        };
        let tangent = match node.inputs.get("tangent") {
            Some(i) => self.input(scope, i)?,
            None => self.geom(scope, Geom::Tangent),
        };
        let bitangent = match node.inputs.get("bitangent") {
            Some(i) => self.input(scope, i)?,
            None => self.geom(scope, Geom::Bitangent),
        };
        let (texel, scale, normal, tangent, bitangent) =
            (self.reg(texel), self.reg(scale), self.reg(normal), self.reg(tangent), self.reg(bitangent));
        let dst = self.alloc();
        self.prog.ops.push(Op::NormalMap { dst, texel, scale, normal, tangent, bitangent });
        Some(Val::Reg(dst))
    }

    /// MaterialX `bump` (height, scale, normal → world normal) and
    /// `heighttonormal` (in, scale → tangent-space normal for `normalmap`).
    fn bump_node(&mut self, scope: &Scope, node: &Node, tangent_space: bool) -> Option<Val> {
        let height = self.get(scope, node, if tangent_space { "in" } else { "height" }, [0.0; 4])?;
        let scale = self.get(scope, node, "scale", [1.0; 4])?;
        let normal = match node.inputs.get("normal").filter(|_| !tangent_space) {
            Some(i) => self.input(scope, i)?,
            None => self.geom(scope, Geom::Normal),
        };
        // A constant height has no gradient: the normal as it is
        if matches!(height, Val::Const(_)) {
            return Some(if tangent_space { Val::Const([0.5, 0.5, 1.0, 0.0]) } else { normal });
        }
        let (height, scale, normal) = (self.reg(height), self.reg(scale), self.reg(normal));
        let dst = self.alloc();
        self.prog.ops.push(Op::Bump { dst, height, scale, normal, tangent_space });
        Some(Val::Reg(dst))
    }

    /// `chiang_hair_roughness`: (longitudinal variance, azimuthal scale) for
    /// R, TT, TRT, as `rray_render::shading::hair::roughness`.
    fn hair_roughness_node(&mut self, scope: &Scope, node: &Node, output: Option<&str>) -> Option<Val> {
        let k = |x: f32| Val::Const([x; 4]);
        let lr = self.get(scope, node, "longitudinal", [0.1; 4])?;
        let ar = self.get(scope, node, "azimuthal", [0.2; 4])?;
        let scale = match output.unwrap_or("roughness_R") {
            "roughness_TT" => self.get(scope, node, "scale_TT", [0.5; 4])?,
            "roughness_TRT" => self.get(scope, node, "scale_TRT", [2.0; 4])?,
            _ => k(1.0),
        };
        let lr = self.extract(lr, 0);
        let lr = self.bin(Bin::Max, lr, k(0.001));
        let lr = self.bin(Bin::Min, lr, k(1.0));
        let ar = self.extract(ar, 0);
        let ar = self.bin(Bin::Max, ar, k(0.001));
        let ar = self.bin(Bin::Min, ar, k(1.0));
        // v = (0.726 l + 0.812 l² + 3.7 l²⁰)², × scale²
        let l2 = self.bin(Bin::Mul, lr, lr);
        let l20 = self.binary(Binary::Pow, lr, k(20.0));
        let a = self.bin(Bin::Mul, lr, k(0.726));
        let b = self.bin(Bin::Mul, l2, k(0.812));
        let c = self.bin(Bin::Mul, l20, k(3.7));
        let v = self.bin(Bin::Add, a, b);
        let v = self.bin(Bin::Add, v, c);
        let v = self.bin(Bin::Mul, v, v);
        let scale = self.extract(scale, 0);
        let s2 = self.bin(Bin::Mul, scale, scale);
        let v = self.bin(Bin::Mul, v, s2);
        // s = √(π/8) (0.265 a + 1.194 a² + 5.372 a²²)
        let a2 = self.bin(Bin::Mul, ar, ar);
        let a22 = self.binary(Binary::Pow, ar, k(22.0));
        let a = self.bin(Bin::Mul, ar, k(0.265));
        let b = self.bin(Bin::Mul, a2, k(1.194));
        let c = self.bin(Bin::Mul, a22, k(5.372));
        let s = self.bin(Bin::Add, a, b);
        let s = self.bin(Bin::Add, s, c);
        let s = self.bin(Bin::Mul, s, k(0.626_657));
        Some(self.combine([v, s, k(0.0), k(0.0)]))
    }

    /// `chiang_hair_absorption_from_color`: σa giving roughly `color` after
    /// many bounces (Chiang 2016, eq. 9).
    fn hair_absorption_node(&mut self, scope: &Scope, node: &Node) -> Option<Val> {
        let k = |x: f32| Val::Const([x; 4]);
        let c = self.get(scope, node, "color", [1.0; 4])?;
        let b = self.get(scope, node, "azimuthal_roughness", [0.2; 4])?;
        let b = self.extract(b, 0);
        let mut d = k(0.245);
        for coef in [5.574, -10.73, 2.532, -0.215, 5.969] {
            d = self.bin(Bin::Mul, d, b);
            d = self.bin(Bin::Add, d, k(coef));
        }
        let c = self.bin(Bin::Max, c, k(1e-4));
        let c = self.bin(Bin::Min, c, k(1.0));
        let l = self.unary(Unary::Ln, c);
        let q = self.bin(Bin::Div, l, d);
        let q = self.bin(Bin::Mul, q, q);
        let (x, y, z) = (self.extract(q, 0), self.extract(q, 1), self.extract(q, 2));
        Some(self.combine([x, y, z, k(0.0)]))
    }

    /// `deon_hair_absorption_from_melanin`: σa from melanin's amount and
    /// redness (d'Eon 2011).
    fn melanin_node(&mut self, scope: &Scope, node: &Node) -> Option<Val> {
        let k = |x: f32| Val::Const([x; 4]);
        let conc = self.get(scope, node, "melanin_concentration", [0.25; 4])?;
        let red = self.get(scope, node, "melanin_redness", [0.5; 4])?;
        let eu_c = self.get(scope, node, "eumelanin_color", [0.657704, 0.498077, 0.254107, 1.0])?;
        let ph_c = self.get(scope, node, "pheomelanin_color", [0.829444, 0.67032, 0.349938, 1.0])?;
        let (conc, red) = (self.extract(conc, 0), self.extract(red, 0));
        let one_minus = self.bin(Bin::Sub, k(1.0), conc);
        let one_minus = self.bin(Bin::Max, one_minus, k(1e-4));
        let m = self.unary(Unary::Ln, one_minus);
        let m = self.bin(Bin::Mul, m, k(-1.0));
        let not_red = self.bin(Bin::Sub, k(1.0), red);
        let eu = self.bin(Bin::Mul, m, not_red);
        let ph = self.bin(Bin::Mul, m, red);
        let eu_c = self.bin(Bin::Max, eu_c, k(1e-4));
        let ph_c = self.bin(Bin::Max, ph_c, k(1e-4));
        let le = self.unary(Unary::Ln, eu_c);
        let lp = self.unary(Unary::Ln, ph_c);
        let a = self.bin(Bin::Mul, le, eu);
        let b = self.bin(Bin::Mul, lp, ph);
        let s = self.bin(Bin::Add, a, b);
        let s = self.bin(Bin::Mul, s, k(-1.0));
        let s = self.bin(Bin::Max, s, k(0.0));
        let (x, y, z) = (self.extract(s, 0), self.extract(s, 1), self.extract(s, 2));
        Some(self.combine([x, y, z, k(0.0)]))
    }

    fn artistic_ior_node(&mut self, scope: &Scope, node: &Node, output: Option<&str>) -> Option<Val> {
        let (z, one) = ([0.0f32; 4], [1.0f32; 4]);
        let _ = (z, one);
        let refl = self.get(scope, node, "reflectivity", [0.944, 0.776, 0.373, 0.0])?;
        let edge = self.get(scope, node, "edge_color", [0.998, 0.981, 0.751, 0.0])?;
        let want_ext = output == Some("extinction");
        Some(match (refl, edge) {
            (Val::Const(r), Val::Const(g)) => {
                let mut ior = [0.0f32; 4];
                let mut ext = [0.0f32; 4];
                for i in 0..3 {
                    let (n, k) = rray_shade::artistic_ior(r[i], g[i]);
                    ior[i] = n;
                    ext[i] = k;
                }
                Val::Const(if want_ext { ext } else { ior })
            }
            (r, g) => {
                let (reflectivity, edge) = (self.reg(r), self.reg(g));
                let (dst_ior, dst_ext) = (self.alloc(), self.alloc());
                self.prog.ops.push(Op::ArtisticIor { dst_ior, dst_ext, reflectivity, edge });
                Val::Reg(if want_ext { dst_ext } else { dst_ior })
            }
        })
    }

    /// The property a `geompropvalue` (`geomprop`) or `UsdPrimvarReader` (`varname`) reads.
    /// Named primvar lookup (with the node's default when the geometry lacks it).
    fn primvar(&mut self, name: String, default: Val) -> Val {
        let slot = match self.prog.primvars.iter().position(|n| *n == name) {
            Some(i) => i,
            None => {
                self.prog.primvars.push(name);
                self.prog.primvars.len() - 1
            }
        } as u32;
        let default = self.reg(default);
        let dst = self.alloc();
        self.prog.ops.push(Op::Primvar { dst, slot, default });
        Val::Reg(dst)
    }

    fn geomprop_name(&self, scope: &Scope, node: &Node) -> String {
        self.get_str(scope, node, "geomprop").or_else(|| self.get_str(scope, node, "varname")).unwrap_or_default()
    }

    // ----- fold-aware emitters for the phase-2 instructions ---------------

    fn unary(&mut self, f: Unary, v: Val) -> Val {
        match v {
            Val::Const(c) => Val::Const(c.map(|x| f.apply(x))),
            Val::Reg(src) => {
                let dst = self.alloc();
                self.prog.ops.push(Op::Unary { dst, src, f });
                Val::Reg(dst)
            }
        }
    }

    fn binary(&mut self, f: Binary, a: Val, b: Val) -> Val {
        if let (Val::Const(x), Val::Const(y)) = (a, b) {
            return Val::Const(map2(x, y, |p, q| f.apply(p, q)));
        }
        let (a, b) = (self.reg(a), self.reg(b));
        let dst = self.alloc();
        self.prog.ops.push(Op::Binary { dst, a, b, f });
        Val::Reg(dst)
    }

    /// clamp (smooth = false) or smoothstep (smooth = true) of x between lo and hi.
    fn ternary(&mut self, smooth: bool, x: Val, lo: Val, hi: Val) -> Val {
        if let (Val::Const(x), Val::Const(l), Val::Const(h)) = (x, lo, hi) {
            return Val::Const(std::array::from_fn(|i| {
                if smooth {
                    rray_shade::smoothstep(l[i], h[i], x[i])
                } else {
                    x[i].max(l[i]).min(h[i])
                }
            }));
        }
        let (x, lo, hi) = (self.reg(x), self.reg(lo), self.reg(hi));
        let dst = self.alloc();
        self.prog.ops.push(if smooth { Op::Smoothstep { dst, x, lo, hi } } else { Op::Clamp { dst, x, lo, hi } });
        Val::Reg(dst)
    }

    fn dot(&mut self, a: Val, b: Val, n: u8) -> Val {
        if let (Val::Const(x), Val::Const(y)) = (a, b) {
            let d: f32 = (0..n as usize).map(|i| x[i] * y[i]).sum();
            return Val::Const([d; 4]);
        }
        let (a, b) = (self.reg(a), self.reg(b));
        let dst = self.alloc();
        self.prog.ops.push(Op::Dot { dst, a, b, n });
        Val::Reg(dst)
    }

    fn cross(&mut self, a: Val, b: Val) -> Val {
        if let (Val::Const(x), Val::Const(y)) = (a, b) {
            return Val::Const([x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0], 0.0]);
        }
        let (a, b) = (self.reg(a), self.reg(b));
        let dst = self.alloc();
        self.prog.ops.push(Op::Cross { dst, a, b });
        Val::Reg(dst)
    }

    fn normalize(&mut self, v: Val, n: u8) -> Val {
        match v {
            Val::Const(c) => Val::Const(rray_shade::normalize_n(c, n)),
            Val::Reg(src) => {
                let dst = self.alloc();
                self.prog.ops.push(Op::Normalize { dst, src, n });
                Val::Reg(dst)
            }
        }
    }

    fn length(&mut self, v: Val, n: u8) -> Val {
        match v {
            Val::Const(c) => Val::Const([(0..n as usize).map(|i| c[i] * c[i]).sum::<f32>().sqrt(); 4]),
            Val::Reg(src) => {
                let dst = self.alloc();
                self.prog.ops.push(Op::Length { dst, src, n });
                Val::Reg(dst)
            }
        }
    }

    fn select(&mut self, cmp: Cmp, a: Val, b: Val, t: Val, f: Val) -> Val {
        if let (Val::Const(x), Val::Const(y)) = (a, b) {
            return if cmp.test(x[0], y[0]) { t } else { f };
        }
        let (a, b, t, f) = (self.reg(a), self.reg(b), self.reg(t), self.reg(f));
        let dst = self.alloc();
        self.prog.ops.push(Op::Select { dst, a, b, cmp, t, f });
        Val::Reg(dst)
    }

    fn combine(&mut self, p: [Val; 4]) -> Val {
        if let [Val::Const(x), Val::Const(y), Val::Const(z), Val::Const(w)] = p {
            return Val::Const([x[0], y[0], z[0], w[0]]);
        }
        let [x, y, z, w] = p.map(|v| self.reg(v));
        let dst = self.alloc();
        self.prog.ops.push(Op::Combine { dst, x, y, z, w });
        Val::Reg(dst)
    }

    /// Hit data, read once per scope.
    fn geom(&mut self, scope: &Scope, what: Geom) -> Val {
        let key = (scope.id, format!("\u{1}geom:{what:?}"), String::new());
        if let Some(Some(v)) = self.memo.get(&key) {
            return *v;
        }
        let dst = self.alloc();
        self.prog.ops.push(Op::Geom { dst, what });
        self.memo.insert(key, Some(Val::Reg(dst)));
        Val::Reg(dst)
    }

    /// `noise2d`, `noise3d`, `fractal3d`, `cellnoise2d`, `cellnoise3d`, as
    /// MaterialX's reference has them (`rray_shade::noise`). Unwired, the 2D
    /// ones read the UVs, the 3D ones the object-space position.
    fn noise(&mut self, scope: &Scope, node: &Node) -> Option<Val> {
        use rray_shade::noise::Noise;
        let kind = match node.category.as_str() {
            "noise2d" => Noise::Perlin2,
            "noise3d" => Noise::Perlin3,
            "fractal3d" => Noise::Fractal3,
            "cellnoise2d" => Noise::Cell2,
            _ => Noise::Cell3,
        };
        let flat = matches!(kind, Noise::Perlin2 | Noise::Cell2);
        let at = if flat { "texcoord" } else { "position" };
        let p = match node.inputs.get(at) {
            Some(i) => self.input(scope, i)?,
            None if flat => self.texcoord(scope),
            None => self.geom(scope, Geom::PositionObject),
        };
        let vector = node.ty.starts_with("vector") || node.ty.starts_with("color");
        let octaves = match self.get(scope, node, "octaves", [3.0; 4])? {
            Val::Const(v) => v[0].clamp(1.0, 16.0) as u8,
            _ => 3,
        };
        let lacunarity = self.get(scope, node, "lacunarity", [2.0; 4])?;
        let diminish = self.get(scope, node, "diminish", [0.5; 4])?;
        let (p, lacunarity, diminish) = (self.reg(p), self.reg(lacunarity), self.reg(diminish));
        let dst = self.alloc();
        self.prog.ops.push(Op::Noise { dst, p, kind, vector, octaves, lacunarity, diminish });
        let out = Val::Reg(dst);
        Some(match kind {
            Noise::Cell2 | Noise::Cell3 => out,
            _ => {
                let amplitude = self.get(scope, node, "amplitude", [1.0; 4])?;
                let scaled = self.bin(Bin::Mul, out, amplitude);
                if kind == Noise::Fractal3 {
                    scaled
                } else {
                    let pivot = self.get(scope, node, "pivot", [0.0; 4])?;
                    self.bin(Bin::Add, scaled, pivot)
                }
            }
        })
    }

    /// `image`, `tiledimage` and `UsdUVTexture`.
    fn image(&mut self, scope: &Scope, node: &Node) -> Option<Val> {
        let usd = node.category == "UsdUVTexture";
        let tiled = node.category == "tiledimage";
        let default = if usd { self.get(scope, node, "fallback", [0.0, 0.0, 0.0, 1.0])? } else { self.get(scope, node, "default", [0.0; 4])? };
        let Some(file) = self.get_str(scope, node, "file").filter(|f| !f.is_empty()) else {
            return Some(default);
        };
        // Color space: authored on the file input, or UsdUVTexture sourceColorSpace;
        // otherwise colour outputs of 8/16-bit images are sRGB, float/vector outputs data
        let cs = node
            .colorspace
            .get("file")
            .cloned()
            .or_else(|| if usd { self.get_str(scope, node, "sourceColorSpace") } else { None })
            .unwrap_or_default();
        let color_output = usd || node.ty.starts_with("color");
        // The texture system reads colour textures in their colour space
        // through the OCIO config (empty: Auto); data never converted
        let lower = cs.to_ascii_lowercase();
        let data = !color_output || ["raw", "data", "utility - raw"].iter().any(|t| lower == *t);
        let colour = if data { "raw".to_string() } else if lower == "auto" { String::new() } else { cs };
        let mode = |c: &Self, n: &str| c.get_str(scope, node, n).map(|m| Address::parse(&m)).unwrap_or(Address::Periodic);
        let (uaddress, vaddress) =
            if usd { (mode(self, "wrapS"), mode(self, "wrapT")) } else { (mode(self, "uaddressmode"), mode(self, "vaddressmode")) };
        let slot_key = TextureSlot { file: (self.resolve_file)(&file), colour, uaddress, vaddress };
        let slot = match self.slots.get(&slot_key) {
            Some(&s) => s,
            None => {
                let s = self.prog.textures.len() as u32;
                self.prog.textures.push(slot_key.clone());
                self.slots.insert(slot_key, s);
                s
            }
        };
        // Texture coordinates, with tiledimage tiling / offset
        let tc_name = if usd { "st" } else { "texcoord" };
        let mut uv = match node.inputs.get(tc_name) {
            Some(i) => self.input(scope, i)?,
            None => self.texcoord(scope),
        };
        let mut footprint_scale = 1.0;
        if tiled {
            let t = self.get_v2(scope, node, "uvtiling", [1.0, 1.0]);
            let o = self.get_v2(scope, node, "uvoffset", [0.0, 0.0]);
            uv = self.affine2(uv, [t[0], 0.0, o[0], 0.0, t[1], o[1]]);
            footprint_scale = t[0].abs().max(t[1].abs());
        }
        // UsdUVTexture scale / bias apply to texture values, not to the fallback:
        // store the fallback pre-inverted so the shared multiply-add restores it
        let (scale, bias) = if usd {
            let s = self.get(scope, node, "scale", [1.0; 4])?;
            let b = self.get(scope, node, "bias", [0.0; 4])?;
            (s, b)
        } else {
            (Val::Const([1.0; 4]), Val::Const([0.0; 4]))
        };
        let identity = scale == Val::Const([1.0; 4]) && bias == Val::Const([0.0; 4]);
        let default = match (identity, default, scale, bias) {
            (true, d, _, _) => d,
            (false, Val::Const(d), Val::Const(s), Val::Const(b)) => {
                Val::Const(std::array::from_fn(|i| if s[i] != 0.0 { (d[i] - b[i]) / s[i] } else { d[i] }))
            }
            (false, d, _, _) => d,
        };
        let (uv_r, def_r) = (self.reg(uv), self.reg(default));
        let dst = self.alloc();
        self.prog.ops.push(Op::Image { dst, slot, uv: uv_r, footprint_scale, default: def_r });
        let read = if identity {
            Val::Reg(dst)
        } else {
            let (a, b) = (self.reg(scale), self.reg(bias));
            let out = self.alloc();
            self.prog.ops.push(Op::MulAdd { dst: out, a: dst, b: a, c: b });
            Val::Reg(out)
        };
        // Already in the working space (the texture system converts)
        Some(read)
    }

    /// A surface shader node implemented by a library graph ending in a
    /// `surface` node: that node, its graph's inputs the node's.
    fn compound_surface(&mut self, scope: &Scope, node: &Node) -> Option<Surface> {
        let inner = self.compound_scope(scope, node)?.ok()?;
        let graph = inner.graph;
        let src = graph.outputs.get("out").or_else(|| graph.outputs.values().next())?;
        let Input::Node { node: name, .. } = src else { return None };
        let n = graph.nodes.get(name)?;
        Some(self.surface(&inner, name, n))
    }

    /// Inline a compound node from its library implementation graph.
    /// `None` = no implementation available; `Some(v)` = inlined (v may be `None`).
    fn compound(&mut self, scope: &Scope, node: &Node, output: Option<&str>) -> Option<Option<Val>> {
        let inner = match self.compound_scope(scope, node)? {
            Ok(s) => s,
            Err(()) => return Some(None),
        };
        let graph = inner.graph;
        let out_name = output.filter(|o| graph.outputs.contains_key(*o)).map(str::to_string).or_else(|| {
            if graph.outputs.contains_key("out") { Some("out".to_string()) } else { graph.outputs.keys().next().cloned() }
        })?;
        let src = graph.outputs.get(&out_name)?.clone();
        Some(self.input(&inner, &src))
    }

    /// The scope of a compound node's library graph, its interface the node's
    /// inputs. `None`: no implementation; `Err`: a connected input failed.
    fn compound_scope(&mut self, scope: &Scope, node: &Node) -> Option<Result<Scope<'a>, ()>> {
        let lib = self.lib?;
        let (def, graph) = lib.implementation(node)?;
        let mut iface = HashMap::new();
        let mut iface_str = HashMap::new();
        for (name, (ty, default)) in &def.inputs {
            if matches!(ty.as_str(), "string" | "filename") {
                let s = self
                    .get_str(scope, node, name)
                    .or_else(|| default.as_ref().and_then(|v| v.as_str().map(str::to_string)))
                    .or_else(|| graph.interface.get(name).cloned().flatten().and_then(|v| v.as_str().map(str::to_string)));
                if let Some(s) = s {
                    iface_str.insert(name.clone(), s);
                }
                continue;
            }
            let v = match node.inputs.get(name) {
                Some(i) => match self.input(scope, i) {
                    Some(v) => Some(v),
                    None if matches!(i, Input::Node { .. }) => return Some(Err(())),
                    None => None,
                },
                None => None,
            };
            let v = v
                .or_else(|| default.as_ref().and_then(Value::to_v4).map(Val::Const))
                .or_else(|| graph.interface.get(name).cloned().flatten().and_then(|v| v.to_v4()).map(Val::Const));
            if let Some(v) = v {
                iface.insert(name.clone(), v);
            }
        }
        let inner = Scope { id: self.next_scope, graph, iface, iface_str };
        self.next_scope += 1;
        Some(Ok(inner))
    }
}

/// 2D affine matrix for p' = R(rot) · S · (p − pivot) + pivot + t.
fn affine(pivot: [f32; 2], scale: [f32; 2], rot_deg: f32, t: [f32; 2]) -> [f32; 6] {
    let (s, c) = rot_deg.to_radians().sin_cos();
    let (a, b, d, e) = (c * scale[0], -s * scale[1], s * scale[0], c * scale[1]);
    // R·S·p − R·S·pivot + pivot + t
    let tx = -(a * pivot[0] + b * pivot[1]) + pivot[0] + t[0];
    let ty = -(d * pivot[0] + e * pivot[1]) + pivot[1] + t[1];
    [a, b, tx, d, e, ty]
}

/// Colour-typed inputs that are distances per channel, not colours: the
/// subsurface radius (OpenPBR's `subsurface_radius_scale`, Standard Surface's
/// `subsurface_radius`, Disney's `subsurfaceDistance`, `subsurface_bsdf`'s
/// `radius`). Not converted to the working space: that would shorten red's
/// and lengthen blue's.
fn is_distance(name: &str) -> bool {
    matches!(name, "subsurface_radius_scale" | "subsurface_radius" | "subsurfaceDistance" | "radius")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::Document;

    /// Compile a one-output graph given as `.mtlx` text and run it at uv (0.25, 0.5).
    fn eval_mtlx(xml: &str) -> V4 {
        use rray_shade::{Context, TextureSampler};
        struct NoTex;
        impl TextureSampler for NoTex {
            fn sample(&self, _: u32, _: [f32; 2], _: rray_shade::Footprint) -> Option<V4> {
                None
            }
        }
        let doc = Document::parse(xml).expect("parses");
        let out = Input::Node { node: "out".into(), output: None };
        let c = compile(&doc.root, &[("value".into(), out)], None, &|f: &str| f.to_string());
        let mut v = [0.0; 4];
        let ctx = Context {
            uv: [0.25, 0.5],
            normal: [0.0, 0.0, 1.0],
            tangent: [1.0, 0.0, 0.0],
            bitangent: [0.0, 1.0, 0.0],
            ..Context::default()
        };
        c.program.run(&ctx, &NoTex, |_, x| v = x);
        v
    }

    #[test]
    fn rray_hair_compiles_from_its_library_graph() {
        // As a build run elsewhere has them: bundled
        let lib = crate::Library::bundled();
        assert!(lib.errors.is_empty(), "{:?}", lib.errors);
        let doc = Document::parse(
            r#"<materialx version="1.39">
              <rray_hair name="hair" type="surfaceshader">
                <input name="melanin" type="float" value="0.6" />
                <input name="diffuse_weight" type="float" value="0.3" />
                <input name="white_hair" type="float" value="0.1" />
                <input name="medulla" type="float" value="0.5" />
              </rray_hair>
              <surfacematerial name="M" type="material">
                <input name="surfaceshader" type="surfaceshader" nodename="hair" />
              </surfacematerial>
            </materialx>"#,
        )
        .expect("parses");
        let c = compile_surface(&doc.root, "hair", Some(&lib), &|f: &str| f.to_string());
        assert!(c.unsupported.is_empty(), "{:?}", c.unsupported);
        let s = c.program.surface.expect("a surface");
        match s.bsdf {
            Some(rray_shade::Closure::Mix { .. }) => {}
            other => panic!("strand and matte mixed: {other:?}"),
        }
    }

    #[test]
    fn phase2_math_nodes() {
        // remap(texcoord.x = 0.25 from [0,1] to [2,4]) = 2.5
        let v = eval_mtlx(r#"<materialx version="1.39">
            <texcoord name="tc" type="vector2"/>
            <extract name="u" type="float"><input name="in" type="vector2" nodename="tc"/><input name="index" type="integer" value="0"/></extract>
            <remap name="out" type="float"><input name="in" type="float" nodename="u"/>
              <input name="outlow" type="float" value="2"/><input name="outhigh" type="float" value="4"/></remap>
        </materialx>"#);
        assert!((v[0] - 2.5).abs() < 1e-6, "{v:?}");
        // clamp(contrast(0.25, amount 2, pivot 0.5) = 0, 0.1, 1) = 0.1
        let v = eval_mtlx(r#"<materialx version="1.39">
            <texcoord name="tc" type="vector2"/>
            <extract name="u" type="float"><input name="in" type="vector2" nodename="tc"/><input name="index" type="integer" value="0"/></extract>
            <contrast name="c" type="float"><input name="in" type="float" nodename="u"/><input name="amount" type="float" value="2"/></contrast>
            <clamp name="out" type="float"><input name="in" type="float" nodename="c"/><input name="low" type="float" value="0.1"/></clamp>
        </materialx>"#);
        assert!((v[0] - 0.1).abs() < 1e-6, "{v:?}");
    }

    #[test]
    fn geometry_space_and_needs() {
        let needs = |xml: &str| {
            let doc = Document::parse(xml).expect("parses");
            let out = Input::Node { node: "out".into(), output: None };
            compile(&doc.root, &[("value".into(), out)], None, &|f: &str| f.to_string()).program.needs()
        };
        // MaterialX default space is "object"
        let n = needs(r#"<materialx version="1.39"><normal name="out" type="vector3"/></materialx>"#);
        assert!(n.object_space && !n.ids);
        let n = needs(r#"<materialx version="1.39"><normal name="out" type="vector3"><input name="space" type="string" value="world"/></normal></materialx>"#);
        assert!(!n.object_space);
        let n = needs(r#"<materialx version="1.39"><geompropvalue name="out" type="float"><input name="geomprop" type="string" value="rray:instance_id"/></geompropvalue></materialx>"#);
        assert!(n.ids && !n.object_space);
    }

    #[test]
    fn bump_tilts_the_normal_against_the_slope() {
        use rray_shade::{Context, TextureSampler};
        struct NoTex;
        impl TextureSampler for NoTex {
            fn sample(&self, _: u32, _: [f32; 2], _: rray_shade::Footprint) -> Option<V4> {
                None
            }
        }
        // A height rising along u (h = u · 0.5), on a plane with dP/du = x, dP/dv = y
        let run = |xml: &str| {
            let doc = Document::parse(xml).expect("parses");
            let out = Input::Node { node: "out".into(), output: None };
            let c = compile(&doc.root, &[("value".into(), out)], None, &|f: &str| f.to_string());
            let ctx = Context {
                uv: [0.25, 0.5],
                normal: [0.0, 0.0, 1.0],
                tangent: [1.0, 0.0, 0.0],
                bitangent: [0.0, 1.0, 0.0],
                dpdu: [1.0, 0.0, 0.0],
                dpdv: [0.0, 1.0, 0.0],
                dudx: 0.01,
                dvdy: 0.01,
                ..Context::default()
            };
            let mut v = [0.0; 4];
            c.program.run(&ctx, &NoTex, |_, x| v = x);
            v
        };
        let height = r#"<texcoord name="tc" type="vector2"/>
            <extract name="u" type="float"><input name="in" type="vector2" nodename="tc"/><input name="index" type="integer" value="0"/></extract>"#;
        let want = [-0.5 / 1.25f32.sqrt(), 0.0, 1.0 / 1.25f32.sqrt()];
        let close = |v: V4| (0..3).all(|i| (v[i] - want[i]).abs() < 1e-3);
        let v = run(&format!(
            r#"<materialx version="1.39">{height}
            <bump name="out" type="vector3"><input name="height" type="float" nodename="u"/><input name="scale" type="float" value="0.5"/></bump>
            </materialx>"#
        ));
        assert!(close(v), "bump: {v:?}, want {want:?}");
        // heighttonormal into normalmap: the same normal
        let v = run(&format!(
            r#"<materialx version="1.39">{height}
            <heighttonormal name="h" type="vector3"><input name="in" type="float" nodename="u"/><input name="scale" type="float" value="0.5"/></heighttonormal>
            <normalmap name="out" type="vector3"><input name="in" type="vector3" nodename="h"/></normalmap>
            </materialx>"#
        ));
        assert!(close(v), "heighttonormal + normalmap: {v:?}, want {want:?}");
        // A constant height: the normal as it is, no extra runs
        let v = run(r#"<materialx version="1.39">
            <bump name="out" type="vector3"><input name="height" type="float" value="0.3"/></bump>
            </materialx>"#);
        assert!((v[2] - 1.0).abs() < 1e-6, "{v:?}");
    }

    #[test]
    fn normalmap_neutral_is_surface_normal() {
        let v = eval_mtlx(r#"<materialx version="1.39">
            <constant name="t" type="vector3"><input name="value" type="vector3" value="0.5, 0.5, 1"/></constant>
            <normalmap name="out" type="vector3"><input name="in" type="vector3" nodename="t"/></normalmap>
        </materialx>"#);
        assert!((v[2] - 1.0).abs() < 1e-5 && v[0].abs() < 1e-5 && v[1].abs() < 1e-5, "{v:?}");
    }
    use rray_shade::{Context, TextureSampler};

    struct Flat(V4);
    impl TextureSampler for Flat {
        fn sample(&self, _slot: u32, _uv: [f32; 2], _fp: rray_shade::Footprint) -> Option<V4> {
            Some(self.0)
        }
    }

    fn run(p: &Program, tex: V4) -> Vec<(String, V4)> {
        let mut out = Vec::new();
        p.run(&Context { uv: [0.25, 0.5], footprint: 0.0, ..Context::default() }, &Flat(tex), |i, v| out.push((p.outputs[i].0.clone(), v)));
        out
    }

    #[test]
    fn folds_constants_and_multiplies_texture() {
        let doc = Document::parse(
            r#"<materialx version="1.39">
  <constant name="k" type="color3"><input name="value" type="color3" value="0.5, 0.5, 0.5" /></constant>
  <multiply name="k2" type="color3"><input name="in1" type="color3" nodename="k" /><input name="in2" type="float" value="2" /></multiply>
  <image name="img" type="color3"><input name="file" type="filename" value="a.png" /></image>
  <multiply name="m" type="color3"><input name="in1" type="color3" nodename="img" /><input name="in2" type="color3" nodename="k2" /></multiply>
</materialx>"#,
        )
        .unwrap();
        let bindings = vec![
            ("base_color".to_string(), Input::Node { node: "m".into(), output: None }),
            ("coat_color".to_string(), Input::Node { node: "k2".into(), output: None }),
        ];
        let c = compile(&doc.root, &bindings, None, &|f| f.to_string());
        assert!(c.unsupported.is_empty() && c.dropped.is_empty());
        // k2 folded to a constant: only the image sample and one multiply remain
        assert_eq!(c.program.ops.len(), 3); // texcoord, image, multiply
        let out = run(&c.program, [0.4, 0.2, 0.1, 1.0]);
        assert_eq!(out[0].1, [0.4, 0.2, 0.1, 2.0]); // × the folded constant (1, 1, 1, 2)
        assert_eq!(out[1].1, [1.0, 1.0, 1.0, 2.0]);
        assert_eq!(c.program.textures[0].file, "a.png");
        assert_eq!(c.program.textures[0].colour, "", "Auto: the config decides by the file");
    }

    #[test]
    fn unsupported_nodes_drop_their_bindings() {
        let doc = Document::parse(
            r#"<materialx version="1.39"><worleynoise3d name="n" type="float" /></materialx>"#,
        )
        .unwrap();
        let c = compile(&doc.root, &[("base_weight".into(), Input::Node { node: "n".into(), output: None })], None, &|f| f.into());
        assert_eq!(c.dropped, vec!["base_weight".to_string()]);
        assert_eq!(c.unsupported.get("worleynoise3d (float)"), Some(&1));
    }

    #[test]
    fn inlines_compound_nodes_from_the_library() {
        let lib_doc = Document::parse(
            r#"<materialx version="1.39">
  <nodedef name="ND_double_color3" node="double" type="color3"><input name="in" type="color3" value="1, 1, 1" /></nodedef>
  <nodegraph name="NG_double_color3" nodedef="ND_double_color3">
    <add name="a" type="color3"><input name="in1" type="color3" interfacename="in" /><input name="in2" type="color3" interfacename="in" /></add>
    <output name="out" type="color3" nodename="a" />
  </nodegraph>
</materialx>"#,
        )
        .unwrap();
        let mut lib = Library::default();
        lib.add(lib_doc);
        let doc = Document::parse(
            r#"<materialx version="1.39">
  <image name="img" type="color3"><input name="file" type="filename" value="a.png" /></image>
  <double name="d" type="color3"><input name="in" type="color3" nodename="img" /></double>
</materialx>"#,
        )
        .unwrap();
        let c = compile(&doc.root, &[("base_color".into(), Input::Node { node: "d".into(), output: None })], Some(&lib), &|f| f.into());
        assert!(c.unsupported.is_empty(), "{:?}", c.unsupported);
        let out = run(&c.program, [0.25, 0.5, 0.125, 1.0]);
        assert_eq!(out[0].1, [0.5, 1.0, 0.25, 2.0]);
    }

    #[test]
    fn place2d_matches_previous_semantics() {
        // Scale 2 about the origin: coordinates are halved (texture appears twice as large)
        let m = affine([0.0, 0.0], [0.5, 0.5], 0.0, [0.0, 0.0]);
        assert_eq!(m, [0.5, 0.0, 0.0, 0.0, 0.5, 0.0]);
        // Rotation about a pivot keeps the pivot fixed
        let m = affine([0.5, 0.5], [1.0, 1.0], 90.0, [0.0, 0.0]);
        let p = [m[0] * 0.5 + m[1] * 0.5 + m[2], m[3] * 0.5 + m[4] * 0.5 + m[5]];
        assert!((p[0] - 0.5).abs() < 1e-6 && (p[1] - 0.5).abs() < 1e-6);
    }
}
