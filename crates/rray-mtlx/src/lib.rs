//! `rray-mtlx`: MaterialX for rray.
//!
//! * [`document`]: reading `.mtlx` files (node definitions, nodegraphs, materials)
//! * [`graph`]: the node-graph representation `.mtlx` documents and UsdShade
//!   graphs (converted by `rray-usd`) both use
//! * [`library`]: MaterialX's standard libraries (node definitions and the graphs
//!   implementing compound nodes)
//! * [`compile`]: graph → [`rray_shade::Program`], run by the renderer at each hit;
//!   closure surfaces (pbrlib BSDF graphs) compile into a closure tree plus the
//!   program computing its parameters
//!
//! Only atomic nodes are implemented natively; compound nodes are inlined from
//! their library graphs, like MaterialX's own code generators do. This crate
//! doesn't depend on the renderer.

pub mod compile;
pub mod document;
pub mod graph;
pub mod library;

pub use compile::{compile, compile_in, compile_surface, compile_surface_in, Compiled};
pub use document::{Document, NodeDef, SurfaceShader};
pub use graph::{split_nodedef, Graph, Input, Node, Value};
pub use library::Library;
pub use rray_color;
pub use rray_shade;
