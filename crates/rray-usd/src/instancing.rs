//! Native instancing, PointInstancer and prototypes (stored once, referenced by instances).

use crate::*;

impl<'s> Ctx<'s> {
    pub(crate) fn prototype_data(&mut self, path: &str, include_root: bool) -> Arc<ProtoData> {
        let key = (path.to_string(), include_root);
        if let Some(d) = self.proto_cache.get(&key) {
            return d.clone();
        }
        // Build the prototype in its own local space and its own node arena
        let saved_tree = std::mem::replace(
            &mut self.tree,
            vec![UsdNode {
                name: String::new(),
                path: String::new(),
                type_name: String::new(),
                parent: None,
                children: Vec::new(),
                flags: NodeFlags::default(),
            }],
        );
        let saved_cur = self.cur_node;
        let mut emit = Emit::default();
        if let Ok(p) = self.stage.prim(path) {
            self.proto_depth += 1;
            let id = M4::identity();
            if include_root {
                self.walk(&p, &id, &Inherit::default(), 0, &mut emit);
            } else {
                for c in p.children().unwrap_or_default() {
                    self.walk(&c, &id, &Inherit::default(), 0, &mut emit);
                }
            }
            self.proto_depth -= 1;
        }
        let nodes = std::mem::replace(&mut self.tree, saved_tree);
        self.cur_node = saved_cur;
        // Geometry is stored once per prototype; instances only reference it
        let id = self.proto_geoms.len() as u32;
        let own = Binding {
            keys: emit.batches.iter().map(|b| b.key.clone()).collect::<Vec<_>>().into(),
            nodes: emit.batches.iter().map(|b| b.node).collect(),
        };
        self.proto_geoms.push(emit.batches.into_iter().map(|b| b.part).collect());
        self.proto_names.push(path.to_string());
        let data = Arc::new(ProtoData { id, nodes, own, nested: emit.instances });
        self.proto_cache.insert(key, data.clone());
        data
    }

    /// Copy a prototype's local hierarchy under `under`, rewriting paths into
    /// the instance's namespace. Returns local node index -> tree node index.
    pub(crate) fn graft(&mut self, data: &ProtoData, under: usize, extra: NodeFlags) -> Vec<usize> {
        let mut map = vec![under; data.nodes.len()];
        if self.tree.len() + data.nodes.len() > MAX_NODES {
            self.nodes_capped = true;
            return map;
        }
        for (i, n) in data.nodes.iter().enumerate().skip(1) {
            let parent = map[n.parent.unwrap_or(0)];
            let path = format!("{}/{}", self.tree[parent].path.trim_end_matches('/'), n.name);
            let mut flags = n.flags;
            flags.instance_proxy |= extra.instance_proxy;
            flags.prototype |= extra.prototype;
            map[i] = self.push_node(parent, n.name.clone(), path, n.type_name.clone(), flags);
        }
        map
    }

    /// Resolve a binding into a new context: inherited materials fill `None`
    /// keys, and local nodes map through `map` (or all to `node`).
    pub(crate) fn remap_binding(&mut self, src: &Binding, inh: &Inherit, map: Option<&[usize]>, node: usize) -> u32 {
        // Keys: shared, not copied. A prototype that names all its materials keeps its
        // own list; otherwise the list for (this prototype, this inherited material)
        // is built once and reused by every instance with the same combination
        let keys = if src.keys.iter().all(Option::is_some) {
            src.keys.clone()
        } else {
            let id = Arc::as_ptr(&src.keys) as *const () as usize;
            let mat = inh.material.as_deref();
            let cached = self.remap_cache.get(&id).and_then(|v| v.iter().find(|(m, _)| m.as_deref() == mat)).map(|(_, k)| k.clone());
            match cached {
                Some(k) => k,
                None => {
                    let inherited = inh.material.clone().map(|p| self.material_key(&p));
                    let k: Arc<[Option<String>]> =
                        src.keys.iter().map(|k| k.clone().or_else(|| inherited.clone())).collect::<Vec<_>>().into();
                    self.remap_cache.entry(id).or_default().push((inh.material.clone(), k.clone()));
                    k
                }
            }
        };
        let nodes = src.nodes.iter().map(|&n| map.map_or(node, |mp| mp.get(n).copied().unwrap_or(node))).collect();
        self.bindings.push(Binding { keys, nodes });
        (self.bindings.len() - 1) as u32
    }

    /// Place a prototype with transform `m`: one instance reference for its own
    /// geometry, plus its nested instances with composed transforms (so the
    /// renderer's top level stays a single level). No geometry is copied.
    pub(crate) fn emit_instance(&mut self, data: &ProtoData, m: &M4, inh: &Inherit, map: Option<&[usize]>, node: usize, out: &mut Emit) {
        if !data.own.keys.is_empty() {
            let binding = self.remap_binding(&data.own, inh, map, node);
            out.instances.push(InstRef { proto: data.id, binding, xf: to_rows(m) });
        }
        for ni in &data.nested {
            let src = self.bindings[ni.binding as usize].clone();
            let binding = self.remap_binding(&src, inh, map, node);
            out.instances.push(InstRef { proto: ni.proto, binding, xf: to_rows(&(m * from_rows(&ni.xf))) });
        }
    }

    pub(crate) fn point_instancer(&mut self, prim: &Prim, world: &M4, inh: &Inherit, node: usize, out: &mut Emit) {
        self.stats.point_instancers += 1;
        let protos: Vec<String> = prim
            .relationship("prototypes")
            .targets()
            .unwrap_or_default()
            .iter()
            .map(|p| p.to_string())
            .collect();
        let idx = self.attr(prim, "protoIndices").and_then(int_array).unwrap_or_default();
        let positions = self.attr(prim, "positions").and_then(vec3_array).unwrap_or_default();
        let scales = self.attr(prim, "scales").and_then(vec3_array).unwrap_or_default();
        let orients = self
            .attr(prim, "orientations")
            .or_else(|| self.attr(prim, "orientationsf"))
            .and_then(quat_matrices)
            .unwrap_or_default();
        if !self.attr(prim, "invisibleIds").and_then(int_array).unwrap_or_default().is_empty() {
            self.warnings.push("PointInstancer invisibleIds are ignored".into());
        }

        let proto_data: Vec<Arc<ProtoData>> = protos.iter().map(|p| self.prototype_data(p, true)).collect();
        // Show the prototypes in the hierarchy (their geometry is attributed to the instancer)
        for d in &proto_data {
            self.graft(d, node, NodeFlags { prototype: true, ..NodeFlags::default() });
        }
        // Bindings are the same for every point of a prototype: resolve them once
        let mut plans: Vec<Vec<(u32, u32, Option<[f32; 12]>)>> = Vec::with_capacity(proto_data.len());
        for d in &proto_data {
            let mut plan = Vec::new();
            if !d.own.keys.is_empty() {
                plan.push((d.id, self.remap_binding(&d.own, inh, None, node), None));
            }
            for ni in &d.nested {
                let src = self.bindings[ni.binding as usize].clone();
                plan.push((ni.proto, self.remap_binding(&src, inh, None, node), Some(ni.xf)));
            }
            plans.push(plan);
        }
        for (i, &pi) in idx.iter().enumerate() {
            let Some(plan) = plans.get(pi as usize) else { continue };
            let t = positions.get(i).map_or(M4::identity(), |p| {
                M4::new_translation(&Vector3::new(p[0] as f64, p[1] as f64, p[2] as f64))
            });
            let r = orients.get(i).copied().unwrap_or_else(M4::identity);
            let s = scales.get(i).map_or(M4::identity(), |s| {
                M4::new_nonuniform_scaling(&Vector3::new(s[0] as f64, s[1] as f64, s[2] as f64))
            });
            // USD applies scale, then orientation, then translation
            let m = world * t * r * s;
            for (proto, binding, local) in plan {
                let xf = match local {
                    Some(l) => m * from_rows(l),
                    None => m,
                };
                out.instances.push(InstRef { proto: *proto, binding: *binding, xf: to_rows(&xf) });
            }
        }
    }
}
