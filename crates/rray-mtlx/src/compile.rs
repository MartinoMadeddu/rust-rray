//! Graph → [`rray_shade::Program`] compiler.
//!
//! * Each node output is compiled once per scope and shared by every consumer.
//! * Constant sub-graphs fold into constants at compile time.
//! * Only nodes reachable from the bindings are compiled.
//! * Compound nodes (defined in the library as graphs of other nodes) are
//!   inlined, with their interface inputs bound to the instance's inputs.
//!
//! Natively implemented nodes (phase 1): `constant`, `texcoord`,
//! `geompropvalue` (vector2), `UsdPrimvarReader` (vector2), `image`,
//! `tiledimage`, `UsdUVTexture`, `add`, `subtract`, `multiply`, `divide`,
//! `min`, `max`, `mix`, `extract`, `dot`, `convert`, `place2d`, `UsdTransform2d`.

use std::collections::{BTreeMap, HashMap};

use rray_shade::{Address, Closure, Op, Out, Program, Reg, Scatter, Surface, TextureSlot, V4};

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
}

const MAX_DEPTH: usize = 128;

/// Compile `bindings` (output name → source in `graph`) into a program.
/// `resolve_file` turns file names found in the graph into absolute paths.
pub fn compile(
    graph: &Graph,
    bindings: &[(String, Input)],
    lib: Option<&Library>,
    resolve_file: &dyn Fn(&str) -> String,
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
                Some(v) => Some(v),
                // A value that isn't numeric, or an unbound interface input: use defaults
                None if !matches!(i, Input::Node { .. }) => Some(self.default_of(node, name, default)),
                None => None,
            },
            None => Some(self.default_of(node, name, default)),
        }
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
        let native = self.native(scope, node);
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
                *self.unsupported.entry(format!("{other} (surface)")).or_default() += 1;
                Surface::default()
            }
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
            }),
            "dielectric_bsdf" => Some(Closure::Dielectric {
                weight: self.param(scope, name, node, "weight", one),
                tint: self.param(scope, name, node, "tint", one),
                ior: self.param(scope, name, node, "ior", [1.5; 4]),
                roughness: self.param(scope, name, node, "roughness", alpha),
                scatter: scatter(self),
                film_thickness: self.param(scope, name, node, "thinfilm_thickness", [0.0; 4]),
                film_ior: self.param(scope, name, node, "thinfilm_ior", [1.5; 4]),
            }),
            "conductor_bsdf" => Some(Closure::Conductor {
                weight: self.param(scope, name, node, "weight", one),
                // MaterialX defaults: gold
                ior: self.param(scope, name, node, "ior", [0.18, 0.42, 1.37, 1.0]),
                extinction: self.param(scope, name, node, "extinction", [3.42, 2.35, 1.77, 1.0]),
                roughness: self.param(scope, name, node, "roughness", alpha),
                film_thickness: self.param(scope, name, node, "thinfilm_thickness", [0.0; 4]),
                film_ior: self.param(scope, name, node, "thinfilm_ior", [1.5; 4]),
            }),
            "generalized_schlick_bsdf" => Some(Closure::Schlick {
                weight: self.param(scope, name, node, "weight", one),
                color0: self.param(scope, name, node, "color0", one),
                color90: self.param(scope, name, node, "color90", one),
                exponent: self.param(scope, name, node, "exponent", [5.0; 4]),
                roughness: self.param(scope, name, node, "roughness", alpha),
                scatter: scatter(self),
            }),
            "sheen_bsdf" => Some(Closure::Sheen {
                weight: self.param(scope, name, node, "weight", one),
                color: self.param(scope, name, node, "color", one),
                roughness: self.param(scope, name, node, "roughness", [0.3; 4]),
            }),
            "translucent_bsdf" => Some(Closure::Translucent {
                weight: self.param(scope, name, node, "weight", one),
                color: self.param(scope, name, node, "color", one),
            }),
            "subsurface_bsdf" => Some(Closure::Subsurface {
                weight: self.param(scope, name, node, "weight", one),
                color: self.param(scope, name, node, "color", grey),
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
    fn native(&mut self, scope: &Scope, node: &Node) -> Option<Option<Val>> {
        let z = [0.0f32; 4];
        let one = [1.0f32; 4];
        let r = match node.category.as_str() {
            "constant" => self.get(scope, node, "value", z),
            "texcoord" => Some(self.texcoord(scope)),
            "geompropvalue" | "UsdPrimvarReader" if node.ty == "vector2" || node.ty.is_empty() => Some(self.texcoord(scope)),
            "image" | "tiledimage" | "UsdUVTexture" => self.image(scope, node),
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
            _ => return None,
        };
        Some(r)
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
            .unwrap_or_default()
            .to_ascii_lowercase();
        let color_output = usd || node.ty.starts_with("color");
        let srgb = if ["raw", "lin", "acescg", "scene", "data", "utility"].iter().any(|t| cs.contains(t)) && !cs.contains("srgb") {
            false
        } else if cs.contains("srgb") {
            true
        } else {
            color_output
        };
        let mode = |c: &Self, n: &str| c.get_str(scope, node, n).map(|m| Address::parse(&m)).unwrap_or(Address::Periodic);
        let (uaddress, vaddress) =
            if usd { (mode(self, "wrapS"), mode(self, "wrapT")) } else { (mode(self, "uaddressmode"), mode(self, "vaddressmode")) };
        let slot_key = TextureSlot { file: (self.resolve_file)(&file), srgb, uaddress, vaddress };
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
        if identity {
            return Some(Val::Reg(dst));
        }
        let (a, b) = (self.reg(scale), self.reg(bias));
        let out = self.alloc();
        self.prog.ops.push(Op::MulAdd { dst: out, a: dst, b: a, c: b });
        Some(Val::Reg(out))
    }

    /// Inline a compound node from its library implementation graph.
    /// `None` = no implementation available; `Some(v)` = inlined (v may be `None`).
    fn compound(&mut self, scope: &Scope, node: &Node, output: Option<&str>) -> Option<Option<Val>> {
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
                    None if matches!(i, Input::Node { .. }) => return Some(None),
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
        let out_name = output.filter(|o| graph.outputs.contains_key(*o)).map(str::to_string).or_else(|| {
            if graph.outputs.contains_key("out") { Some("out".to_string()) } else { graph.outputs.keys().next().cloned() }
        })?;
        let src = graph.outputs.get(&out_name)?.clone();
        Some(self.input(&inner, &src))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::document::Document;
    use rray_shade::{Context, TextureSampler};

    struct Flat(V4);
    impl TextureSampler for Flat {
        fn sample(&self, _slot: u32, _uv: [f32; 2], _fp: f32) -> Option<V4> {
            Some(self.0)
        }
    }

    fn run(p: &Program, tex: V4) -> Vec<(String, V4)> {
        let mut out = Vec::new();
        p.run(&Context { uv: [0.25, 0.5], footprint: 0.0 }, &Flat(tex), |i, v| out.push((p.outputs[i].0.clone(), v)));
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
        assert!(c.program.textures[0].srgb);
    }

    #[test]
    fn unsupported_nodes_drop_their_bindings() {
        let doc = Document::parse(
            r#"<materialx version="1.39"><noise3d name="n" type="float" /></materialx>"#,
        )
        .unwrap();
        let c = compile(&doc.root, &[("base_weight".into(), Input::Node { node: "n".into(), output: None })], None, &|f| f.into());
        assert_eq!(c.dropped, vec!["base_weight".to_string()]);
        assert_eq!(c.unsupported.get("noise3d (float)"), Some(&1));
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
