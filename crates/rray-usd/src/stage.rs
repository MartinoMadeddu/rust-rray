//! Entry point and traversal: opens the stage, walks prims, builds the hierarchy
//! tree and assembles the import result.

use crate::*;

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

thread_local! {
    /// Stages released with `StageRelease::Background`. openusd's `Stage` is built on
    /// `Rc`, so it can't be freed on another thread: it's parked here and freed when
    /// this thread exits (the GUI loads on a short-lived thread, which ends after
    /// handing the result over).
    static PARKED: std::cell::RefCell<Vec<Stage>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub fn load(path: &Path, opts: UsdOptions) -> Result<UsdImport, String> {
    let t0 = Instant::now();
    let release = opts.release;
    let path_str = path.to_str().ok_or("USD path is not valid UTF-8")?;
    let stage = Stage::open(path_str).map_err(|e| format!("Failed to open stage: {e}"))?;
    let t_open = t0.elapsed();

    let mut warnings: Vec<String> = stage
        .composition_errors()
        .iter()
        .take(20)
        .map(|e| format!("Composition: {e:?}"))
        .collect();

    let up_axis = stage
        .stage_metadata("upAxis")
        .ok()
        .flatten()
        .and_then(|v| tok(&v))
        .unwrap_or_else(|| "Y".to_string());
    let meters_per_unit = stage.stage_metadata("metersPerUnit").ok().flatten().and_then(scalar);
    let time_range = stage
        .has_authored_time_code_range()
        .then(|| (stage.start_time_code(), stage.end_time_code()));
    let time = opts.time.or(time_range.map(|r| r.0));

    // Bring Z-up stages into the renderer's Y-up world
    let root = if up_axis.eq_ignore_ascii_case("Z") { rot_axis('X', -90.0) } else { M4::identity() };

    // Scene layer: translate the open stage first (geometry is then built from it)
    let scene_layer = if opts.scene_layer {
        let so = crate::to_scene::SceneOptions { time, shutter: (0.0, 0.0), import_curves: opts.import_curves };
        Some(crate::to_scene::translate_stage(&stage, path, so)?)
    } else {
        None
    };
    let mut ctx = Ctx {
        stage: &stage,
        scene: scene_layer.as_ref().map(|t| &t.scene),
        t_attr: std::cell::Cell::new(std::time::Duration::ZERO),
        t_mesh: std::time::Duration::ZERO,
        t_mesh_build: std::time::Duration::ZERO,
        t_mesh_build_in_walk: std::time::Duration::ZERO,
        t_curve_read: std::time::Duration::ZERO,
        t_curve_fill: std::time::Duration::ZERO,
        time,
        root,
        base_dir: path.parent().map(Path::to_path_buf).unwrap_or_default(),
        materials: HashMap::default(),
        proto_cache: HashMap::default(),
        proto_geoms: Vec::new(),
        mesh_queue: Vec::new(),
        mesh_queue_bytes: 0,
        next_mesh_job: 0,
        mesh_parts: Vec::new(),
        proto_names: Vec::new(),
        bindings: Vec::new(),
        remap_cache: HashMap::default(),
        tree: vec![UsdNode {
            name: "/".into(),
            path: "/".into(),
            type_name: String::new(),
            parent: None,
            children: Vec::new(),
            flags: NodeFlags::default(),
        }],
        cur_node: 0,
        nodes_capped: false,
        proto_depth: 0,
        missing_protos: 0,
        lights: Vec::new(),
        cameras: Vec::new(),
        dome: None,
        render_settings: None,
        render_settings_path: stage.stage_metadata("renderSettingsPrimPath").ok().flatten().and_then(|v| tok(&v)),
        stats: UsdStats::default(),
        skipped: HashMap::default(),
        textured_inputs: 0,
        networks: HashMap::default(),
        unsupported_nodes: HashMap::default(),
        mtlx_refs: scan_mtlx_references(path),
        mtlx_docs: HashMap::default(),
        skel_warned: false,
        emitted: 0,
        max_triangles: opts.max_triangles,
        subdiv_max: opts.subdiv_max_level.min(6),
        import_curves: opts.import_curves,
        dome_pole: opts.dome_pole,
        aborted: false,
        warnings: Vec::new(),
    };

    let mut emit = Emit::default();
    let t_walk0 = Instant::now();
    if let Some(sc) = ctx.scene {
        // Through the scene layer
        if let Some(t) = &scene_layer {
            ctx.warnings.push(format!("Scene layer: translated in {:.2} s ({} prims)", t.seconds, sc.len()));
            ctx.warnings.extend(t.warnings.iter().cloned());
        }
        // Native-instance prototypes (`/__Prototype_N`) are root prims in the scene
        // layer but not part of the stage's root list: reached only through instances
        let root_path = rray_scene::Path::root();
        for c in sc.children(&root_path).to_vec() {
            if c.name().starts_with("__Prototype") {
                continue;
            }
            ctx.walk_scene(sc, &c, &root, &Inherit::default(), 0, &mut emit);
        }
    } else {
        let roots = stage.root_prims().map_err(|e| format!("Can't list root prims: {e}"))?;
        for name in roots {
            let p = format!("/{}", name.as_str());
            if let Ok(prim) = stage.prim(p.as_str()) {
                ctx.walk(&prim, &root, &Inherit::default(), 0, &mut emit);
            }
        }
    }
    if ctx.missing_protos > 0 {
        let n = ctx.missing_protos;
        ctx.warnings.push(format!("Scene layer: {n} prototype(s) requested but not translated (first ones listed above)"));
    }
    // Build the meshes still queued (in parallel), then swap every placeholder for its
    // finished part, in traversal order
    ctx.flush_meshes(false);
    let batches: Vec<(Option<String>, Part, usize, Option<[f32; 12]>)> =
        std::mem::take(&mut emit.batches).into_iter().map(|b| (b.key, ctx.resolve_part(b.part), b.node, b.xform)).collect();
    let proto_geoms: Vec<Vec<Part>> = std::mem::take(&mut ctx.proto_geoms)
        .into_iter()
        .map(|parts| parts.into_iter().map(|p| ctx.resolve_part(p)).collect())
        .collect();
    ctx.mesh_parts = Vec::new();
    let t_walk = t_walk0.elapsed();

    // Load every texture the networks reference, once each, in parallel
    let mut keys: Vec<TextureKey> = Vec::new();
    let mut seen: HashSet<TextureKey> = HashSet::default();
    for net in ctx.networks.values() {
        for k in net.texture_keys() {
            if seen.insert(k.clone()) {
                keys.push(k);
            }
        }
    }
    let results = if opts.load_textures { texturing::load_all(&keys) } else { Vec::new() };
    let mut loaded: HashMap<TextureKey, Arc<Texture>> = HashMap::default();
    let mut texture_errors = Vec::new();
    for (k, r) in keys.into_iter().zip(results) {
        match r {
            Ok(t) => {
                loaded.insert(k, t);
            }
            Err(e) => texture_errors.push(e),
        }
    }
    for net in ctx.networks.values_mut() {
        net.resolve_textures(|k| loaded.get(k).cloned());
    }
    let texture_bytes: usize = loaded.values().map(|t| t.bytes()).sum();

    // One chunk per (prim, material); materials deduplicated into a table
    let mut stats = ctx.stats.clone();
    stats.textures = seen.len(); // referenced files (loaded or not)
    stats.texture_bytes = texture_bytes;
    let mut networks: Vec<Option<Arc<ShadingNetwork>>> = Vec::new();
    let mut mat_index: HashMap<String, usize> = HashMap::default();
    let mut materials: Vec<(String, Material)> = Vec::new();
    let mut chunk_index: HashMap<(usize, usize), usize> = HashMap::default();
    let Emit { batches: _, instances: inst_refs } = emit;
    // Material key → index in the output table (registers new materials on first use)
    let ctx_materials = &ctx.materials;
    let ctx_networks = &ctx.networks;
    let mut material_of = |key: &str| -> usize {
        if let Some(&i) = mat_index.get(key) {
            return i;
        }
        networks.push(ctx_networks.get(key).filter(|n| !n.is_empty()).cloned().map(Arc::new));
        materials.push(
            ctx_materials.get(key).cloned().unwrap_or_else(|| ("Unbound (default)".to_string(), Material::default())),
        );
        mat_index.insert(key.to_string(), materials.len() - 1);
        materials.len() - 1
    };
    let mut chunk_parts: Vec<(usize, usize, Part, Option<[f32; 12]>)> = Vec::new();
    for (key, part, node, xform) in batches {
        if part.is_empty() {
            continue;
        }
        let key = key.unwrap_or_else(|| DEFAULT_KEY.to_string());
        let mi = material_of(&key);
        let ci = *chunk_index.entry((node, mi)).or_insert_with(|| {
            // All batches of one prim share its placement
            chunk_parts.push((node, mi, Part::default(), xform));
            chunk_parts.len() - 1
        });
        chunk_parts[ci].2.append(part);
    }
    let flat_triangles: usize = chunk_parts.iter().map(|c| c.2.tris.len()).sum();

    // Instances: keep references to non-empty prototypes, compact the bindings they use
    let proto_parts: Vec<usize> = proto_geoms.iter().map(|p| p.iter().map(Part::primitive_count).sum()).collect();
    let mut binding_index: HashMap<u32, u32> = HashMap::default();
    // Material indices per shared key list (resolved once per list, not per instance)
    let mut keys_materials: HashMap<usize, Vec<u32>> = HashMap::default();
    let mut bindings: Vec<UsdBinding> = Vec::new();
    let mut instances: Vec<InstanceDesc> = Vec::with_capacity(inst_refs.len());
    for r in &inst_refs {
        if proto_parts.get(r.proto as usize).copied().unwrap_or(0) == 0 {
            continue;
        }
        let map = *binding_index.entry(r.binding).or_insert_with(|| {
            let b = &ctx.bindings[r.binding as usize];
            let id = Arc::as_ptr(&b.keys) as *const () as usize;
            let materials = keys_materials
                .entry(id)
                .or_insert_with(|| b.keys.iter().map(|k| material_of(k.as_deref().unwrap_or(DEFAULT_KEY)) as u32).collect())
                .clone();
            bindings.push(UsdBinding { materials, nodes: b.nodes.clone() });
            (bindings.len() - 1) as u32
        });
        instances.push(InstanceDesc { blas: r.proto, map, xform: r.xf });
    }
    drop(inst_refs);

    // Every non-instanced prim/material chunk becomes its own BLAS (placed as an identity instance)
    let t_blas0 = Instant::now();
    let chunks: Vec<UsdChunk> = chunk_parts
        .into_par_iter()
        .map(|(node, material, part, xform)| UsdChunk { node, material, blas: Arc::new(Blas::build(vec![part])), xform })
        .collect();

    // Build every prototype's BLAS once, in parallel
    let prototype_names = std::mem::take(&mut ctx.proto_names);
    let prototypes: Vec<Arc<Blas>> = proto_geoms.into_par_iter().map(|parts| Arc::new(Blas::build(parts))).collect();

    let t_blas = t_blas0.elapsed();
    // Load profile: where the time went (also printed to the terminal)
    {
        let all = chunks.iter().map(|c| &c.blas).chain(prototypes.iter());
        let (mut gen_sum, mut bvh_sum, mut big) = (0.0f32, 0.0f32, (0.0f32, 0.0f32, 0usize));
        let mut big_stats = rray_render::accel::BuildStats::default();
        for b in all {
            gen_sum += b.gen_ms;
            bvh_sum += b.bvh_ms;
            let n = b.prims.len();
            if n > big.2 {
                big = (b.gen_ms, b.bvh_ms, n);
                big_stats = b.bvh_stats;
            }
        }
        let s = |d: std::time::Duration| d.as_secs_f64();
        let line = format!(
            "Load timing: open stage {:.2} s · translate {:.2} s (attribute reads {:.2} s, meshes {:.2} s read + {:.2} s \
             built in parallel, curves read {:.2} s + expand {:.2} s) · BLAS builds {:.2} s wall ({} BLASes; summed: \
             primitives {:.2} s, BVH {:.2} s; largest {} prims: primitives {:.2} s, BVH {:.2} s) · import total {:.2} s",
            s(t_open),
            s(t_walk),
            s(ctx.t_attr.get()),
            s(ctx.t_mesh.saturating_sub(ctx.t_mesh_build_in_walk)),
            s(ctx.t_mesh_build),
            s(ctx.t_curve_read),
            s(ctx.t_curve_fill),
            s(t_blas),
            chunks.len() + prototypes.len(),
            gen_sum / 1000.0,
            bvh_sum / 1000.0,
            big.2,
            big.0 / 1000.0,
            big.1 / 1000.0,
            t0.elapsed().as_secs_f64()
        );
        let st = &big_stats;
        let builder = if st.method == "hybrid" {
            format!(
                "BVH builder (largest BLAS, {} prims): hybrid · Morton sort {:.2} s · {} clusters built with SAH {:.2} s · \
                 SAH over clusters {:.2} s · depth {}",
                st.prims,
                st.sort_ms / 1000.0,
                st.clusters,
                st.cluster_ms / 1000.0,
                st.top_ms / 1000.0,
                st.depth
            )
        } else {
            format!("BVH builder (largest BLAS, {} prims): binned SAH · depth {}", st.prims, st.depth)
        };
        eprintln!("rray-usd: {line}");
        eprintln!("rray-usd: {builder}");
        warnings.insert(0, builder);
        warnings.insert(0, line);
    }
    let instanced: usize = instances.iter().map(|i| prototypes[i.blas as usize].triangles).sum();
    stats.triangles = flat_triangles + instanced;
    stats.unique_triangles = flat_triangles + prototypes.iter().map(|b| b.triangles).sum::<usize>();
    stats.render_instances = instances.len();
    stats.materials = materials.len();
    stats.load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if ctx.nodes_capped {
        warnings.push(format!("Hierarchy display capped at {MAX_NODES} prims; deeper instance proxies aren't listed"));
    }

    let mut skipped: Vec<_> = ctx.skipped.iter().collect();
    skipped.sort();
    for (ty, n) in skipped {
        warnings.push(format!("Skipped {n} `{ty}` prim(s) (not supported by the renderer)"));
    }
    if ctx.textured_inputs > 0 {
        warnings.push(format!(
            "{} shader input connection(s) couldn't be translated to nodes; their constant values are used",
            ctx.textured_inputs
        ));
    }
    if ctx.stats.subdivided > 0 {
        let levels: Vec<String> = ctx
            .stats
            .subdiv_levels
            .iter()
            .enumerate()
            .filter(|(_, &n)| n > 0)
            .map(|(l, n)| format!("{n}× level {l}"))
            .collect();
        warnings.push(format!(
            "Subdivision: {} tagged meshes refined ({}), {} faces",
            ctx.stats.subdivided,
            levels.join(", "),
            ctx.stats.subdiv_faces
        ));
    }
    if ctx.stats.curve_segments > 0 {
        warnings.push(format!(
            "Curves: {} segments in {} BasisCurves prims (stored once per prototype). \
             Curves cost more per ray than triangles; disable them with Scene → USD: import curves / -no-curves to compare.",
            ctx.stats.curve_segments, ctx.stats.curve_prims
        ));
    }
    if !ctx.unsupported_nodes.is_empty() && mtlx_library().is_none() {
        warnings.push(
            "MaterialX libraries not found, so compound nodes can't be expanded: copy MaterialX's `libraries` folder \
             into crates/rray-mtlx/libraries, or set RRAY_MTLX_LIBRARIES"
                .to_string(),
        );
    }
    if !ctx.mtlx_refs.is_empty() {
        warnings.push(format!("MaterialX documents referenced by {} material(s) read with rray-mtlx", ctx.mtlx_refs.len()));
    }
    let mut unsupported: Vec<_> = ctx.unsupported_nodes.iter().collect();
    unsupported.sort();
    for (id, n) in unsupported {
        warnings.push(format!("Unsupported shader node `{id}` ({n}×)"));
    }
    let n_err = texture_errors.len();
    for e in texture_errors.into_iter().take(10) {
        warnings.push(format!("Texture: {e}"));
    }
    if n_err > 10 {
        warnings.push(format!("… and {} more texture errors", n_err - 10));
    }
    warnings.extend(ctx.warnings.drain(..));
    if stats.triangles == 0 {
        warnings.push("No renderable geometry found".into());
    }

    let mut result = UsdImport {
        name: path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
        path: path.to_path_buf(),
        nodes: std::mem::take(&mut ctx.tree),
        chunks,
        materials,
        networks,
        prototypes,
        prototype_names,
        instances,
        bindings,
        lights: std::mem::take(&mut ctx.lights),
        cameras: std::mem::take(&mut ctx.cameras),
        dome: ctx.dome.take(),
        render_settings: ctx.render_settings.take(),
        stats,
        warnings,
        up_axis,
        meters_per_unit,
        time_range,
        time,
    };
    // Teardown of the import context and the composed stage, timed: on huge stages
    // freeing millions of small allocations can take a long time
    let t_ctx = Instant::now();
    let how = match release {
        StageRelease::Keep => {
            // Headless: the process exits soon; skip freeing the stage. The scene layer
            // is a different matter: it's several GB on large scenes (raw points,
            // topology, primvars, instancer arrays) and nothing needs it once the render
            // structures are built, so free it now, on another thread, so it doesn't
            // stay resident through the render (keeping it got rray killed for lack of
            // memory on the Moana island)
            std::mem::forget(ctx);
            std::mem::forget(stage);
            if let Some(t) = scene_layer {
                std::thread::spawn(move || drop(t));
            }
            "kept until exit"
        }
        StageRelease::Background => {
            // The context borrows the stage, so it's freed here. The stage (50 s to free
            // on the Moana island) is parked until this thread exits
            drop(ctx);
            PARKED.with(|p| p.borrow_mut().push(stage));
            // The scene layer is plain data: free it on another thread
            if let Some(t) = scene_layer {
                std::thread::spawn(move || drop(t));
            }
            "freed when the loading thread ends"
        }
    };
    let ctx_s = t_ctx.elapsed().as_secs_f64();
    result.warnings.push(format!(
        "Teardown: import context {ctx_s:.2} s · USD stage {how} · import total {:.2} s",
        t0.elapsed().as_secs_f64()
    ));
    Ok(result)
}

impl<'s> Ctx<'s> {
    // ----- attribute access ------------------------------------------------

    /// Resolve an attribute at the import time code (falls back to the default
    /// value, then to the earliest sample).
    pub(crate) fn attr(&self, prim: &Prim, name: &str) -> Option<Value> {
        let t = Instant::now();
        let v = self.attr_untimed(prim, name);
        self.t_attr.set(self.t_attr.get() + t.elapsed());
        v
    }

    fn attr_untimed(&self, prim: &Prim, name: &str) -> Option<Value> {
        let a = prim.attribute(name);
        let v = match self.time {
            Some(t) => a
                .get_at::<Value>(TimeCode::new(t))
                .ok()
                .flatten()
                .or_else(|| a.get::<Value>().ok().flatten()),
            None => a
                .get::<Value>()
                .ok()
                .flatten()
                .or_else(|| a.get_at::<Value>(TimeCode::EARLIEST).ok().flatten()),
        };
        match v {
            Some(Value::ValueBlock) | Some(Value::None) => None,
            other => other,
        }
    }

    pub(crate) fn attr_f(&self, prim: &Prim, names: &[&str], default: f64) -> f64 {
        names.iter().find_map(|n| self.attr(prim, n).and_then(scalar)).unwrap_or(default)
    }

    pub(crate) fn attr_tok(&self, prim: &Prim, name: &str) -> Option<String> {
        self.attr(prim, name).and_then(|v| tok(&v))
    }

    /// How geometry of a prim with transform `world` is stored:
    /// (matrix applied to the geometry, placement transform of the resulting object).
    /// Flat prims keep local-space geometry and are placed by their world transform;
    /// inside prototypes, geometry is combined into the prototype's space (one BLAS).
    pub(crate) fn placement(&self, world: &M4) -> (M4, Option<[f32; 12]>) {
        if self.proto_depth > 0 {
            (*world, None)
        } else if *world == M4::identity() {
            (M4::identity(), None)
        } else {
            (M4::identity(), Some(to_rows(world)))
        }
    }

    /// Track emitted render geometry against the user's triangle limit.
    pub(crate) fn count(&mut self, n: usize) {
        self.emitted += n;
        if self.max_triangles > 0 && self.emitted > self.max_triangles && !self.aborted {
            self.aborted = true;
            self.warnings.push(format!(
                "Primitive limit reached ({} M stored triangles + curve segments, set under Scene → Max triangles); \
                 the rest of the stage's geometry was not imported. Instanced geometry counts once per prototype.",
                self.max_triangles / 1_000_000
            ));
        }
    }

    // ----- hierarchy -------------------------------------------------------

    pub(crate) fn add_node(&mut self, parent: usize, prim: &Prim, type_name: &str) -> usize {
        let path = prim.path().to_string();
        let name = path.rsplit('/').next().unwrap_or(&path).to_string();
        self.push_node(parent, name, path, type_name.to_string(), NodeFlags::default())
    }

    pub(crate) fn push_node(&mut self, parent: usize, name: String, path: String, type_name: String, flags: NodeFlags) -> usize {
        let i = self.tree.len();
        self.tree.push(UsdNode { name, path, type_name, parent: Some(parent), children: Vec::new(), flags });
        self.tree[parent].children.push(i);
        i
    }

    /// List a subtree in the hierarchy without importing anything from it.
    pub(crate) fn display_subtree(&mut self, prim: &Prim, node: usize) {
        for c in prim.children().unwrap_or_default() {
            if self.tree.len() >= MAX_NODES {
                self.nodes_capped = true;
                return;
            }
            let ty = type_of(&c);
            let n = self.add_node(node, &c, &ty);
            self.tree[n].flags = self.tree[node].flags;
            self.tree[n].flags.display_only = true;
            self.display_subtree(&c, n);
        }
    }

    pub(crate) fn walk(&mut self, prim: &Prim, parent: &M4, inh: &Inherit, parent_node: usize, out: &mut Emit) {
        if self.aborted {
            return;
        }
        self.stats.prims += 1;
        let ty = type_of(prim);
        let node = self.add_node(parent_node, prim, &ty);

        if !prim.is_active().unwrap_or(true) {
            self.tree[node].flags.inactive = true;
            return;
        }
        if prim.is_abstract().unwrap_or(false) {
            self.tree[node].flags.display_only = true;
            return;
        }
        if matches!(ty.as_str(), "Material" | "Shader" | "NodeGraph" | "GeomSubset") {
            self.tree[node].flags.display_only = true;
            self.display_subtree(prim, node);
            return;
        }
        if self.attr_tok(prim, "visibility").as_deref() == Some("invisible") {
            self.tree[node].flags.invisible = true;
            self.display_subtree(prim, node);
            return;
        }
        if matches!(self.attr_tok(prim, "purpose").as_deref(), Some("guide" | "proxy")) {
            self.tree[node].flags.non_render_purpose = true;
            self.display_subtree(prim, node);
            return;
        }

        let (local, reset) = self.local_xform(prim);
        let world = if reset { self.root * local } else { parent * local };

        let mut inh = inh.clone();
        if let Some(m) = binding(prim) {
            inh.material = Some(m);
        }
        // Shadow opacity override (rray's own name first; Arnold's as a fallback)
        if let Some(v) = ["primvars:rray:opaque", "rray:opaque", "primvars:arnold:opaque"]
            .iter()
            .find_map(|&n| self.attr(prim, n).and_then(scalar))
        {
            inh.opaque = Some(v != 0.0);
        }

        // Native instancing: geometry lives under a shared /__Prototype_N
        if prim.is_instance().unwrap_or(false) {
            if let Ok(Some(proto)) = prim.prototype() {
                self.stats.instances += 1;
                self.tree[node].flags.instance = true;
                let data = self.prototype_data(&proto.to_string(), false);
                let map = self.graft(&data, node, NodeFlags { instance_proxy: true, ..NodeFlags::default() });
                self.emit_instance(&data, &world, &inh, Some(map.as_slice()), node, out);
                return;
            }
        }

        self.cur_node = node;
        match ty.as_str() {
            "Mesh" => self.mesh(prim, &world, &inh, out),
            "Sphere" | "Cube" | "Cylinder" | "Cylinder_1" | "Cone" | "Capsule" | "Capsule_1" | "Plane" => {
                self.gprim(prim, &ty, &world, &inh, out)
            }
            "Points" => self.points(prim, &world, &inh, out),
            "PointInstancer" => {
                self.point_instancer(prim, &world, &inh, node, out);
                return; // prototypes live below; never draw them directly
            }
            "DistantLight" | "SphereLight" | "RectLight" | "DiskLight" | "CylinderLight" => {
                if self.proto_depth == 0 {
                    self.light(prim, &ty, &world);
                }
            }
            "DomeLight" | "DomeLight_1" => {
                if self.proto_depth == 0 {
                    self.dome(prim, &world);
                }
            }
            "Camera" => {
                if self.proto_depth == 0 {
                    self.camera(prim, &world);
                }
            }
            "RenderSettings" => self.render_settings(prim),
            "Skeleton" | "SkelAnimation" => {
                if !self.skel_warned {
                    self.skel_warned = true;
                    self.warnings.push("UsdSkel skinning isn't applied; skinned meshes render in their authored pose".into());
                }
            }
            "BasisCurves" => {
                if self.import_curves {
                    self.basis_curves(prim, &world, &inh, out)
                } else {
                    *self.skipped.entry("BasisCurves (import disabled)".into()).or_default() += 1;
                }
            }
            "NurbsCurves" | "HermiteCurves" | "NurbsPatch" | "TetMesh" | "Volume" | "PortalLight"
            | "GeometryLight" => {
                *self.skipped.entry(ty.clone()).or_default() += 1;
            }
            _ => {}
        }

        for c in prim.children().unwrap_or_default() {
            self.walk(&c, &world, &inh, node, out);
        }
    }
}
