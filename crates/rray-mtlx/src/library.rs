//! MaterialX node libraries: node definitions (input names, types, defaults)
//! and the graphs implementing compound nodes.
//!
//! MaterialX ships its standard libraries as `.mtlx` files (Apache-2.0):
//! `stdlib`, `pbrlib`, `bxdf`, … Many nodes there are defined as graphs of
//! simpler nodes. Loading them lets the compiler inline those nodes and only
//! implement the atomic ones natively, the same way MaterialX's own code
//! generators work.
//!
//! The library directory is found via `RRAY_MTLX_LIBRARIES`, or a `libraries`
//! folder in this crate (copy MaterialX's `libraries` directory there). Without
//! one, the compiler falls back to its built-in defaults for native nodes.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::document::{Document, NodeDef};
use crate::graph::{split_nodedef, Graph, Node, Value};

#[derive(Clone, Debug, Default)]
pub struct Library {
    pub nodedefs: HashMap<String, NodeDef>,
    /// Implementation graphs keyed by node definition name
    pub implementations: HashMap<String, Graph>,
    /// category → node definitions of that category
    by_category: HashMap<String, Vec<String>>,
    /// Files read and files that failed
    pub files: usize,
    pub errors: Vec<String>,
}

impl Library {
    /// The library directory to use, if any: `RRAY_MTLX_LIBRARIES`, else this
    /// crate's `libraries` folder.
    pub fn locate() -> Option<PathBuf> {
        if let Ok(p) = std::env::var("RRAY_MTLX_LIBRARIES") {
            let p = PathBuf::from(p);
            if p.is_dir() {
                return Some(p);
            }
        }
        let bundled = Path::new(env!("CARGO_MANIFEST_DIR")).join("libraries");
        bundled.is_dir().then_some(bundled)
    }

    /// The libraries bundled into the crate when it was built: the same files
    /// as `libraries/`, there whatever machine runs it.
    pub fn bundled() -> Library {
        let mut lib = Library::default();
        for (name, text) in bundled::BUNDLED {
            match Document::parse(text) {
                Ok(doc) => {
                    lib.files += 1;
                    lib.add(doc);
                }
                Err(e) => lib.errors.push(format!("{name}: {e}")),
            }
        }
        lib
    }

    /// Load every `.mtlx` file under `dir` (recursively).
    pub fn load_dir(dir: &Path) -> Library {
        let mut lib = Library::default();
        let mut stack = vec![dir.to_path_buf()];
        let mut files = Vec::new();
        while let Some(d) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&d) else { continue };
            for e in entries.flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|x| x == "mtlx") {
                    files.push(p);
                }
            }
        }
        files.sort();
        for f in files {
            match Document::load(&f) {
                Ok(doc) => {
                    lib.files += 1;
                    lib.add(doc);
                }
                Err(e) => lib.errors.push(e),
            }
        }
        lib
    }

    /// Merge a document's definitions and implementation graphs.
    pub fn add(&mut self, doc: Document) {
        for (name, def) in doc.nodedefs {
            self.by_category.entry(def.category.clone()).or_default().push(name.clone());
            self.nodedefs.insert(name, def);
        }
        self.implementations.extend(doc.implementations);
    }

    /// The node definition a node instance uses: its explicit `nodedef`, else the
    /// definition with matching category and output type.
    pub fn nodedef_for(&self, node: &Node) -> Option<&NodeDef> {
        if let Some(nd) = &node.nodedef {
            if let Some(d) = self.nodedefs.get(nd) {
                return Some(d);
            }
        }
        let candidates = self.by_category.get(&node.category)?;
        let exact = candidates.iter().filter_map(|n| self.nodedefs.get(n)).find(|d| d.ty == node.ty);
        exact.or_else(|| candidates.iter().filter_map(|n| self.nodedefs.get(n)).next())
    }

    /// Default value of `input` for the node's definition.
    pub fn default_input(&self, node: &Node, input: &str) -> Option<&Value> {
        self.nodedef_for(node)?.inputs.get(input)?.1.as_ref()
    }

    /// Input names of the node's definition (used to read UsdShade prims).
    pub fn input_names(&self, node: &Node) -> Vec<String> {
        self.nodedef_for(node).map(|d| d.inputs.keys().cloned().collect()).unwrap_or_default()
    }

    /// The graph implementing the node, if it's a compound node.
    pub fn implementation(&self, node: &Node) -> Option<(&NodeDef, &Graph)> {
        let def = self.nodedef_for(node)?;
        Some((def, self.implementations.get(&def.name)?))
    }

    pub fn is_empty(&self) -> bool {
        self.nodedefs.is_empty()
    }

    /// Category and type for a node definition id not present in the library.
    pub fn split_id(id: &str) -> (String, String) {
        split_nodedef(id)
    }
}

mod bundled {
    include!(concat!(env!("OUT_DIR"), "/bundled.rs"));
}
