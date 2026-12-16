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

pub fn load(path: &Path, mut opts: UsdOptions) -> Result<UsdImport, String> {
    let t0 = Instant::now();
    let release = opts.release;
    let opts_keep_scene = opts.keep_scene;
    let path_str = path.to_str().ok_or("USD path is not valid UTF-8")?;
    let stage = Stage::open(path_str).map_err(|e| format!("Failed to open stage: {e}"))?;
    // Settings on the RenderSettings prim that decide what is built, over the
    // options given: the subdivision cap, the curves.
    if let Some(v) = stage_setting(&stage, "rray:subdivMax") {
        opts.subdiv_max_level = v.max(0.0) as u32;
    }
    if let Some(v) = stage_setting(&stage, "rray:curves") {
        opts.import_curves = v != 0.0;
    }
    // Curve attributes: "used" (the standard ones, `user:…` and those
    // shaders read) or "all"
    match stage_token(&stage, "rray:curvePrimvars").as_deref() {
        Some("all") => opts.curve_primvars = None,
        Some("used") if opts.curve_primvars.is_none() => opts.curve_primvars = Some(crate::to_scene::CURVE_PRIMVAR_PREFIX.to_string()),
        _ => {}
    }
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

    // Motion blur: the shutter, given or read from the render camera
    let shutter = opts.shutter.unwrap_or_else(|| shutter_from_stage(&stage, opts.camera.as_deref()));
    // Scene layer: translate the open stage first; everything is then built from it
    let mut scene_layer = {
        let so = crate::to_scene::SceneOptions { time, shutter, import_curves: opts.import_curves, curve_primvars: opts.curve_primvars.clone() };
        Some(crate::to_scene::translate_stage(&stage, path, so)?)
    };
    // Curve data drawn once is moved out of the scene layer, so the walk hands it to the
    // curve builder without copying
    let t_drain = Instant::now();
    let curve_payloads = scene_layer.as_mut().map(|t| crate::from_scene::take_curve_payloads(&mut t.scene)).unwrap_or_default();
    let (moved_curves, drain_s) = (curve_payloads.len(), t_drain.elapsed().as_secs_f64());
    let mut ctx = new_ctx(&stage, scene_layer.as_ref().map(|t| &t.scene), path, &opts, time, root, shutter, curve_payloads);

    let mut emit = Emit::default();
    let t_walk0 = Instant::now();
    if let Some(sc) = ctx.scene {
        // Through the scene layer
        if let Some(t) = &scene_layer {
            ctx.warnings.push(format!(
                "Scene layer: translated in {:.2} s ({} prims) · {moved_curves} curve prims' data moved to the builders ({drain_s:.2} s)",
                t.seconds,
                sc.len()
            ));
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
    }
    if ctx.missing_protos > 0 {
        let n = ctx.missing_protos;
        ctx.warnings.push(format!("Scene layer: {n} prototype(s) requested but not translated (first ones listed above)"));
    }
    // Build the meshes still queued (in parallel), then swap every placeholder for its
    // finished part, in traversal order
    ctx.flush_meshes(false);
    // (Live edits: each batch's mesh job and bucket)
    let mut batch_jobs: Vec<Option<(u32, u32)>> = Vec::new();
    let batches: Vec<(Option<String>, Part, usize, Option<[f32; 12]>, Option<Arc<MotionKeys>>)> = std::mem::take(&mut emit.batches)
        .into_iter()
        .map(|b| {
            if ctx.keep_live {
                batch_jobs.push(match b.part {
                    PartSrc::Pending { job, bucket } => Some((job, bucket)),
                    PartSrc::Ready(_) => None,
                });
            }
            (b.key, ctx.resolve_part(b.part), b.node, b.xform, b.motion)
        })
        .collect();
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
    let mut material_sources: Vec<Option<MaterialSource>> = Vec::new();
    let mut chunk_index: HashMap<(usize, usize), usize> = HashMap::default();
    let Emit { batches: _, instances: inst_refs, inst_motion } = emit;
    let inst_motion: HashMap<usize, Arc<MotionKeys>> = inst_motion.into_iter().collect();
    let mut instance_motion: Vec<(u32, Arc<MotionKeys>)> = Vec::new();
    // Material key → index in the output table (registers new materials on first use)
    let ctx_materials = &ctx.materials;
    let ctx_networks = &ctx.networks;
    let ctx_sources = &ctx.material_sources;
    // Material colours (USD shader inputs, displayColor) are authored in the
    // working space, as every constant colour is: taken as they are
    let mut material_of = |key: &str| -> usize {
        if let Some(&i) = mat_index.get(key) {
            return i;
        }
        material_sources.push(ctx_sources.get(key).cloned());
        networks.push(ctx_networks.get(key).filter(|n| !n.is_empty()).cloned().map(Arc::new));
        let (name, mat) = ctx_materials.get(key).cloned().unwrap_or_else(|| ("Unbound (default)".to_string(), Material::default()));
        materials.push((name, mat));
        mat_index.insert(key.to_string(), materials.len() - 1);
        materials.len() - 1
    };
    let mut chunk_parts: Vec<(usize, usize, Part, Option<[f32; 12]>, Option<Arc<MotionKeys>>)> = Vec::new();
    // Live edits: per mesh job, (bucket, chunk) of each of its batches
    let mut job_chunks: HashMap<u32, Vec<(u32, usize)>> = HashMap::default();
    for (bi, (key, part, node, xform, motion)) in batches.into_iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        let src = batch_jobs.get(bi).copied().flatten();
        let key = key.unwrap_or_else(|| DEFAULT_KEY.to_string());
        let mi = material_of(&key);
        let ci = *chunk_index.entry((node, mi)).or_insert_with(|| {
            // All batches of one prim share its placement
            chunk_parts.push((node, mi, Part::default(), xform, motion));
            chunk_parts.len() - 1
        });
        chunk_parts[ci].2.append(part);
        if let Some((job, bucket)) = src {
            job_chunks.entry(job).or_default().push((bucket, ci));
        }
    }
    // What a live edit needs to build each plain mesh again
    let live_meshes: Vec<LiveMesh> = std::mem::take(&mut ctx.live_meshes)
        .into_iter()
        .filter_map(|(job, node, level, opaque, displace)| {
            let chunks = job_chunks.remove(&job)?;
            Some(LiveMesh { path: ctx.tree.get(node)?.path.clone(), level, opaque, chunks, displace })
        })
        .collect();
    let flat_triangles: usize = chunk_parts.iter().map(|c| c.2.tris.len()).sum();

    // Instances: keep references to non-empty prototypes, compact the bindings they use
    let proto_parts: Vec<usize> = proto_geoms.iter().map(|p| p.iter().map(Part::primitive_count).sum()).collect();
    let mut binding_index: HashMap<u32, u32> = HashMap::default();
    // Material indices per shared key list (resolved once per list, not per instance)
    let mut keys_materials: HashMap<usize, Vec<u32>> = HashMap::default();
    let mut bindings: Vec<UsdBinding> = Vec::new();
    let mut instances: Vec<InstanceDesc> = Vec::with_capacity(inst_refs.len());
    for (ri, r) in inst_refs.iter().enumerate() {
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
        if let Some(k) = inst_motion.get(&ri) {
            instance_motion.push((instances.len() as u32, k.clone()));
        }
        instances.push(InstanceDesc { blas: r.proto, map, xform: r.xf });
    }
    drop(inst_refs);

    // Every non-instanced prim/material chunk becomes its own BLAS (placed as an
    // identity instance); then every prototype's BLAS is built once. Two phases, as
    // before (so build-time memory peaks stay separate, which matters on scenes like
    // the Moana island), each built largest first so a huge BLAS (a groom) starts at
    // once and picks up threads as the smaller ones finish
    let t_blas0 = Instant::now();
    // (original index, BLAS, start and end since t_blas0)
    let mut spans: Vec<(usize, f64, f64)> = Vec::new();
    let mut order: Vec<usize> = (0..chunk_parts.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(chunk_parts[i].2.primitive_count()));
    let mut slots: Vec<Option<(usize, usize, Part, Option<[f32; 12]>, Option<Arc<MotionKeys>>)>> = chunk_parts.into_iter().map(Some).collect();
    let jobs: Vec<(usize, (usize, usize, Part, Option<[f32; 12]>, Option<Arc<MotionKeys>>))> =
        order.into_iter().map(|i| (i, slots[i].take().expect("each chunk once"))).collect();
    let mut built: Vec<(usize, UsdChunk, f64, f64)> = jobs
        .into_par_iter()
        .with_max_len(1)
        .map(|(i, (node, material, part, xform, motion))| {
            let start = t_blas0.elapsed().as_secs_f64();
            let chunk = UsdChunk { node, material, blas: Arc::new(Blas::build(vec![part])), xform, motion };
            (i, chunk, start, t_blas0.elapsed().as_secs_f64())
        })
        .collect();
    built.sort_by_key(|b| b.0);
    spans.extend(built.iter().map(|b| (b.1.blas.prims.len(), b.2, b.3)));
    let chunks: Vec<UsdChunk> = built.into_iter().map(|b| b.1).collect();

    // Build every prototype's BLAS once, in parallel, largest first
    let prototype_names = std::mem::take(&mut ctx.proto_names);
    let mut porder: Vec<(usize, Vec<Part>)> = proto_geoms.into_iter().enumerate().collect();
    porder.sort_by_key(|(_, parts)| std::cmp::Reverse(parts.iter().map(Part::primitive_count).sum::<usize>()));
    let mut pbuilt: Vec<(usize, Arc<Blas>, f64, f64)> = porder
        .into_par_iter()
        .with_max_len(1)
        .map(|(i, parts)| {
            let start = t_blas0.elapsed().as_secs_f64();
            let blas = Arc::new(Blas::build(parts));
            (i, blas, start, t_blas0.elapsed().as_secs_f64())
        })
        .collect();
    pbuilt.sort_by_key(|b| b.0);
    spans.extend(pbuilt.iter().map(|b| (b.1.prims.len(), b.2, b.3)));
    let prototypes: Vec<Arc<Blas>> = pbuilt.into_iter().map(|b| b.1).collect();

    // Timeline of the largest BLAS against the rest
    if let Some(li) = (0..spans.len()).max_by_key(|&i| spans[i].0) {
        let (_, s, e) = spans[li];
        let others = spans.iter().enumerate().filter(|(i, _)| *i != li).map(|(_, x)| x.2).fold(0.0f64, f64::max);
        ctx.warnings.push(format!(
            "BLAS schedule (largest first, chunks then prototypes): largest started at {s:.2} s, finished at {e:.2} s; all others finished at {others:.2} s"
        ));
    }

    let t_blas = t_blas0.elapsed();
    // Load profile: where the time went (also printed to the terminal)
    {
        let all = chunks.iter().map(|c| &c.blas).chain(prototypes.iter());
        let (mut gen_sum, mut bvh_sum, mut big) = (0.0f32, 0.0f32, (0.0f32, 0.0f32, 0usize));
        let (mut obb_sum, mut obb_nodes, mut big_obb) = (0.0f32, 0usize, 0.0f32);
        let mut big_stats = rray_render::accel::BuildStats::default();
        for b in all {
            gen_sum += b.gen_ms;
            bvh_sum += b.bvh_ms;
            obb_sum += b.obb_ms;
            obb_nodes += b.obb_nodes;
            let n = b.prims.len();
            if n > big.2 {
                big = (b.gen_ms, b.bvh_ms, n);
                big_stats = b.bvh_stats;
                big_obb = b.obb_ms;
            }
        }
        let s = |d: std::time::Duration| d.as_secs_f64();
        let line = format!(
            "Load timing: open stage {:.2} s · translate {:.2} s (attribute reads {:.2} s, meshes {:.2} s read + {:.2} s \
             built in parallel, curves read {:.2} s + expand {:.2} s) · BLAS builds {:.2} s wall ({} BLASes; summed: \
             primitives {:.2} s, BVH {:.2} s, oriented boxes {:.2} s ({} nodes); largest {} prims: primitives {:.2} s, \
             BVH {:.2} s, oriented boxes {:.2} s) · import total {:.2} s",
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
            obb_sum / 1000.0,
            obb_nodes,
            big.2,
            big.0 / 1000.0,
            big.1 / 1000.0,
            big_obb / 1000.0,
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

    // Light linking: the lights' collections as bits, each prim's as groups
    let mut links = crate::links::resolve(&mut ctx.lights, &ctx.light_links, &ctx.dome_links, &ctx.tree, &chunks, &bindings, &mut warnings);
    links.dome_group = std::mem::take(&mut ctx.dome_group);
    // Live edits: each material table entry's key (`mat:<path>`, `color:…`)
    let material_keys: Vec<String> = if opts_keep_scene {
        let mut k = vec![String::new(); materials.len()];
        for (key, &i) in &mat_index {
            if let Some(slot) = k.get_mut(i) {
                *slot = key.clone();
            }
        }
        k
    } else {
        Vec::new()
    };
    let mut result = UsdImport {
        links,
        name: path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
        path: path.to_path_buf(),
        nodes: std::mem::take(&mut ctx.tree),
        chunks,
        materials,
        material_sources,
        shutter,
        instance_motion,
        networks,
        prototypes,
        prototype_names,
        instances,
        bindings,
        lights: std::mem::take(&mut ctx.lights),
        volumes: std::mem::take(&mut ctx.volumes),
        cameras: std::mem::take(&mut ctx.cameras),
        dome: ctx.dome.take(),
        render_settings: ctx.render_settings.take(),
        stats,
        warnings,
        up_axis,
        meters_per_unit,
        time_range,
        time,
        kept: None,
        live_meshes,
        material_keys,
    };
    // Teardown of the import context and the composed stage, timed: on huge stages
    // freeing millions of small allocations can take a long time
    let t_ctx = Instant::now();
    let (keep_scene, to_working) = (opts_keep_scene, ctx.to_working);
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
                if keep_scene {
                    result.kept = Some(KeptScene { scene: t.scene, root, to_working });
                } else {
                    std::thread::spawn(move || drop(t));
                }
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
                if keep_scene {
                    result.kept = Some(KeptScene { scene: t.scene, root, to_working });
                } else {
                    std::thread::spawn(move || drop(t));
                }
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

/// An import context over `stage` and its scene layer (the load's, or a live
/// edit's: an empty stage and the kept scene layer).
#[allow(clippy::too_many_arguments)]
pub(crate) fn new_ctx<'s>(
    stage: &'s Stage,
    scene: Option<&'s rray_scene::Scene>,
    path: &Path,
    opts: &UsdOptions,
    time: Option<f64>,
    root: M4,
    shutter: (f64, f64),
    curve_payloads: HashMap<rray_scene::Path, rray_scene::Curves>,
) -> Ctx<'s> {
    Ctx {
        stage,
        scene,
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
        material_sources: HashMap::default(),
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
        cur_motion: None,
        nodes_capped: false,
        proto_depth: 0,
        shutter,
        working: opts.working_space,
        curve_payloads,
        to_working: rray_color::space::to_f32(&rray_color::conversion(rray_color::ColorSpace::LinRec709, opts.working_space)),
        missing_protos: 0,
        lights: Vec::new(),
        volumes: Vec::new(),
        vdb_headers: HashMap::default(),
        keep_live: opts.keep_scene,
        live_meshes: Vec::new(),
        light_links: Vec::new(),
        dome_links: (None, None),
        dome_group: String::new(),
        cameras: Vec::new(),
        dome: None,
        render_settings: None,
        render_settings_path: stage.stage_metadata("renderSettingsPrimPath").ok().flatten().and_then(|v| tok(&v)),
        displacements: HashMap::default(),
        displacement_textures: Default::default(),
        dicing: None,
        dicing_view: opts.dicing_view,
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
    }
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
        } else if self.cur_motion.is_some() {
            // Moving: always placed by a transform (interpolated at ray time)
            (M4::identity(), Some(to_rows(world)))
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
    pub(crate) fn push_node(&mut self, parent: usize, name: String, path: String, type_name: String, flags: NodeFlags) -> usize {
        let i = self.tree.len();
        self.tree.push(UsdNode { name, path, type_name, parent: Some(parent), children: Vec::new(), flags });
        self.tree[parent].children.push(i);
        i
    }
}

/// The render camera's shutter (`shutter:open` / `shutter:close`, offsets from the
/// frame): the camera named by `hint` (a prim path), else the one the stage's
/// RenderSettings point at, else the stage's camera when it has only one. (0, 0)
/// when none is set, or the RenderSettings turn motion blur off
/// (`disableMotionBlur`, or rray's own `rray:motionBlur` = 0).
/// A number on the stage's RenderSettings prim (`renderSettingsPrimPath`).
fn stage_setting(stage: &Stage, name: &str) -> Option<f64> {
    let path = stage.stage_metadata("renderSettingsPrimPath").ok().flatten().and_then(|v| tok(&v))?;
    let prim = stage.prim(path.as_str()).ok()?;
    prim.attribute(name).get::<Value>().ok().flatten().and_then(scalar)
}

/// A token or string on the stage's render settings prim, lower case.
fn stage_token(stage: &Stage, name: &str) -> Option<String> {
    let path = stage.stage_metadata("renderSettingsPrimPath").ok().flatten().and_then(|v| tok(&v))?;
    let prim = stage.prim(path.as_str()).ok()?;
    prim.attribute(name).get::<Value>().ok().flatten().and_then(|v| tok(&v)).map(|s| s.to_ascii_lowercase())
}

fn shutter_from_stage(stage: &Stage, hint: Option<&str>) -> (f64, f64) {
    let settings = stage
        .stage_metadata("renderSettingsPrimPath")
        .ok()
        .flatten()
        .and_then(|v| tok(&v))
        .and_then(|p| stage.prim(p.as_str()).ok());
    if let Some(rs) = &settings {
        let flag = |n: &str| rs.attribute(n).get::<Value>().ok().flatten().and_then(scalar);
        if flag("disableMotionBlur").is_some_and(|v| v != 0.0) || flag("rray:motionBlur").is_some_and(|v| v == 0.0) {
            return (0.0, 0.0);
        }
    }
    let from_settings = || -> Option<String> { settings.as_ref()?.relationship("camera").targets().ok()?.first().map(|p| p.to_string()) };
    let cam_path = hint.map(str::to_string).or_else(from_settings).or_else(|| only_camera(stage));
    let Some(cam_path) = cam_path else { return (0.0, 0.0) };
    let Ok(cam) = stage.prim(cam_path.as_str()) else { return (0.0, 0.0) };
    let read = |n: &str| cam.attribute(n).get::<Value>().ok().flatten().and_then(scalar).unwrap_or(0.0);
    let (open, close) = (read("shutter:open"), read("shutter:close"));
    if close > open { (open, close) } else { (0.0, 0.0) }
}

/// The stage's camera, when it has exactly one (as a renderer picks it without
/// RenderSettings naming one).
fn only_camera(stage: &Stage) -> Option<String> {
    let mut found: Option<String> = None;
    // Root prims come back as names
    let mut stack: Vec<_> = stage.root_prims().ok()?.iter().filter_map(|n| stage.prim(format!("/{}", n.as_str()).as_str()).ok()).collect();
    while let Some(p) = stack.pop() {
        if crate::values::type_of(&p) == "Camera" {
            if found.is_some() {
                return None;
            }
            found = Some(p.path().to_string());
            continue;
        }
        stack.extend(p.children().unwrap_or_default());
    }
    found
}