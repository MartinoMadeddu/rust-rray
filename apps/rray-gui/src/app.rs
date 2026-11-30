//! App behaviour: scene/texture/USD management, render scheduling, worker messages,
//! and the per-frame `update`.

use crate::*;

impl App {
    pub(crate) fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let max_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let (tx, rx) = channel();
        let views = rray_render::film::display::Views::load();
        let mut app = Self {
            objects: Vec::new(),
            next_id: 0,
            scene: Arc::new(Scene::empty()),
            z_up_import: false,
            usd: None,
            usd_lights: Arc::new(LightSet::default()),
            usd_links: Default::default(),
            link_by_object: Default::default(),
            usd_object_ids: HashSet::new(),
            usd_frame: 0.0,
            usd_apply_dome: true,
            usd_max_tris_m: 0,
            usd_subd_max: 2,
            usd_dome_pole: usd::DomePole::Auto,
            usd_import_curves: true,
            load_timer: None,
            demo_ids: Vec::new(),
            env: None,
            env_texture: None,
            env_loading: false,
            camera: Camera::default(),
            settings: RenderSettings::default(),
            res_scale: 1.0,
            view_mode: ViewMode::Viewport,
            res_mode: ResMode::Fixed,
            fixed_res: [1280, 720],
            preview_scale: 0.25,
            threads: max_threads,
            max_threads,
            pool: make_pool(max_threads),
            tx,
            rx,
            generation: Arc::new(AtomicU64::new(0)),
            progress: Arc::new(AtomicUsize::new(0)),
            build_gen: 0,
            texture: None,
            last_final: None,
            viewport_px: [0, 0],
            dirty: true,
            need_final: false,
            interacting: false,
            rendering: false,
            render_is_preview: false,
            render_rows: 1,
            loading: 0,
            building: false,
            frame_on_build: true,
            status: String::new(),
            render_info: String::new(),
            last_counters: None,
            partial: None,
            shown: None,
            view: ViewTransform { view: views.preferred(), working: rray_color::ColorSpace::AcesCg, ..ViewTransform::default() },
            views,
            working_space: rray_color::ColorSpace::AcesCg,
            env_path: None,
            image_bytes: 0,
            texture_cache: HashMap::new(),
            texture_failed: HashSet::new(),
            textures_loading: false,
            process_mem: None,
            process_mem_at: None,
        };
        // Build shared shading data on the main thread before any render/load job exists
        // (doing it on the render pool can deadlock it; see render::warm_up).
        render::warm_up();
        app.add_demo();
        app.request_rebuild(&cc.egui_ctx);
        app
    }

    /// Add a non-USD object (demo scene, OBJ / STL): its material colours are linear
    /// Rec.709 and are converted into the working space.
    pub(crate) fn push_object(&mut self, name: String, blas: Arc<scene::Blas>, material: Material) {
        let mut material = material;
        if self.working_space != rray_color::ColorSpace::LinRec709 {
            material.convert_colors(&rray_color::space::to_f32(&rray_color::conversion(rray_color::ColorSpace::LinRec709, self.working_space)));
        }
        self.push_object_with(name, blas, material, None);
    }

    pub(crate) fn push_object_with(&mut self, name: String, blas: Arc<scene::Blas>, material: Material, network: Option<Arc<ShadingNetwork>>) {
        let id = self.next_id;
        self.next_id += 1;
        let mut obj = SceneObject::new(id, name, blas, material);
        obj.network = network;
        self.objects.push(obj);
    }

    /// Texture files referenced by the scene's networks that aren't loaded yet
    /// (excluding ones that failed before).
    pub(crate) fn pending_texture_keys(&self) -> Vec<TextureKey> {
        let mut seen = HashSet::new();
        let mut keys = Vec::new();
        let usd_nets = self.usd.iter().flat_map(|u| u.networks.iter().flatten());
        for net in self.objects.iter().filter_map(|o| o.network.as_ref()).chain(usd_nets) {
            for k in net.texture_keys() {
                if !self.texture_failed.contains(&k) && seen.insert(k.clone()) {
                    keys.push(k);
                }
            }
        }
        keys
    }

    /// True when every referenced texture is resident (or known to be missing).
    pub(crate) fn textures_ready(&self) -> bool {
        !self.textures_loading && self.pending_texture_keys().is_empty()
    }

    /// Attach loaded textures to the networks. Networks are shared between
    /// objects and the USD material table, so each is rebuilt once and re-shared.
    pub(crate) fn resolve_networks(&mut self) {
        let cache = &self.texture_cache;
        let mut remap: HashMap<*const ShadingNetwork, Arc<ShadingNetwork>> = HashMap::new();
        let mut fix = |net: &Arc<ShadingNetwork>| -> Option<Arc<ShadingNetwork>> {
            let before = net.texture_keys().len();
            if before == 0 {
                return None;
            }
            if let Some(n) = remap.get(&Arc::as_ptr(net)) {
                return Some(n.clone());
            }
            let mut copy = (**net).clone();
            copy.resolve_textures(|k| cache.get(k).cloned());
            if copy.texture_keys().len() == before {
                return None;
            }
            let copy = Arc::new(copy);
            remap.insert(Arc::as_ptr(net), copy.clone());
            Some(copy)
        };
        for o in &mut self.objects {
            let replacement = o.network.as_ref().and_then(&mut fix);
            if let Some(n) = replacement {
                o.network = Some(n);
            }
        }
        if let Some(u) = &mut self.usd {
            for slot in &mut u.networks {
                let replacement = slot.as_ref().and_then(&mut fix);
                if let Some(n) = replacement {
                    *slot = Some(n);
                }
            }
        }
    }

    /// Make sure every texture the scene references is loaded (in the background).
    pub(crate) fn ensure_textures(&mut self, ctx: &egui::Context) {
        self.resolve_networks(); // anything already cached attaches immediately
        if self.textures_loading {
            return;
        }
        let keys: Vec<TextureKey> = self.pending_texture_keys().into_iter().filter(|k| !self.texture_cache.contains_key(k)).collect();
        if keys.is_empty() {
            return;
        }
        self.textures_loading = true;
        self.status = format!("Loading {} textures…", keys.len());
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        self.pool.spawn(move || {
            let results = texturing::load_all(&keys);
            let _ = tx.send(WorkerMsg::TexturesLoaded { results: keys.into_iter().zip(results).collect() });
            ctx.request_repaint();
        });
    }

    /// Load an image in the background and bind it to an object's base color.
    pub(crate) fn load_texture_for(&mut self, ctx: &egui::Context, object: u32) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("Images", &["png", "jpg", "jpeg", "tif", "tiff", "tga", "exr", "hdr", "tx", "PNG", "JPG", "JPEG", "TIF", "TIFF", "EXR"])
            .pick_file()
        else {
            return;
        };
        self.loading += 1;
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        self.pool.spawn(move || {
            let result = texturing::Texture::load(&path.to_string_lossy(), true).map(Arc::new);
            let _ = tx.send(WorkerMsg::TextureLoaded { object, result });
            ctx.request_repaint();
        });
    }

    pub(crate) fn add_demo(&mut self) {
        for (name, geoms, mat) in scene::demo_objects() {
            self.demo_ids.push(self.next_id);
            let blas = Arc::new(scene::Blas::build(vec![scene::Part::from_geoms(&geoms)]));
            self.push_object(name, blas, mat);
        }
    }

    pub(crate) fn load_usd(&mut self, ctx: &egui::Context, path: PathBuf, time: Option<f64>) {
        self.loading += 1;
        self.load_timer = Some(LoadTimer { start: Instant::now(), imported: None, apply: None, scene: None });
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        let apply_dome = self.usd_apply_dome;
        let max_triangles = self.usd_max_tris_m as usize * 1_000_000;
        let subdiv_max_level = self.usd_subd_max;
        let dome_pole = self.usd_dome_pole;
        let import_curves = self.usd_import_curves;
        let working_space = self.working_space;
        let to_working = rray_color::space::to_f32(&rray_color::conversion(rray_color::ColorSpace::LinRec709, working_space));
        // A short-lived thread per load: the openusd Stage is !Send, so it's opened,
        // traversed and finally freed on this thread. The import parks the stage and it's
        // freed when the thread ends, after the result has been handed to the UI (freeing
        // the Moana island's stage takes ~50 s). Parallel import steps use rayon's pool.
        std::thread::spawn(move || {
            // The openusd Stage is !Send: open, traverse and drop it all on this thread
            // Textures are deferred: the viewport doesn't need them, Render loads them on demand
            let result = usd::load(&path, usd::UsdOptions { time, load_textures: false, max_triangles, subdiv_max_level, dome_pole, import_curves, release: usd::StageRelease::Background, shutter: Some((0.0, 0.0)), camera: None, working_space, curve_primvars: Some(usd::CURVE_PRIMVAR_PREFIX.to_string()), keep_scene: false });
            let dome = result.as_ref().ok().and_then(|r| r.dome.clone());
            let _ = tx.send(WorkerMsg::UsdLoaded { path, result });
            ctx.request_repaint();

            // DomeLight -> environment map (texture if present, else its constant color)
            if let (true, Some(d)) = (apply_dome, dome) {
                let result = match &d.texture {
                    Some(tex) => envmap::load_in(tex, d.color, to_working),
                    None => Environment::from_pixels("USD DomeLight (constant)".into(), 16, 8, vec![d.color; 16 * 8]),
                };
                let path = d.texture.clone().unwrap_or_else(|| PathBuf::from("DomeLight"));
                let _ = tx.send(WorkerMsg::EnvLoaded { path, result });
                ctx.request_repaint();
            }
        });
    }

    pub(crate) fn apply_usd(&mut self, ctx: &egui::Context, mut imp: usd::UsdImport) {
        // Reloading the same stage (e.g. at another frame) replaces its objects in place
        // and keeps the user's visibility toggles / selection (matched by prim path)
        let reloading = self.usd.as_ref().is_some_and(|u| u.path == imp.path);
        let mut hidden_paths: HashSet<String> = HashSet::new();
        let mut selected_path: Option<String> = None;
        if let (true, Some(u)) = (reloading, &self.usd) {
            hidden_paths = u.nodes.iter().zip(&u.vis).filter(|(_, v)| !**v).map(|(n, _)| n.path.clone()).collect();
            selected_path = u.selected.map(|i| u.nodes[i].path.clone());
        }
        let old_ids = std::mem::take(&mut self.usd_object_ids);
        self.objects.retain(|o| !old_ids.contains(&o.id));
        // The demo scene would only get in the way
        if !self.demo_ids.is_empty() {
            self.objects.retain(|o| !self.demo_ids.contains(&o.id));
            self.demo_ids.clear();
        }

        // One scene object per (prim, material) chunk
        let mut chunks = Vec::with_capacity(imp.chunks.len());
        let mut node_chunks = vec![Vec::new(); imp.nodes.len()];
        let mut subtree_tris = vec![0usize; imp.nodes.len()];
        let mut subtree_prims = vec![0usize; imp.nodes.len()];
        self.usd_links = std::mem::take(&mut imp.links);
        self.link_by_object.clear();
        for (k, c) in imp.chunks.into_iter().enumerate() {
            let id = self.next_id;
            if let Some(&g) = self.usd_links.objects.get(k) {
                self.link_by_object.insert(id, g);
            }
            subtree_tris[c.node] += c.blas.triangles + c.blas.spheres;
            node_chunks[c.node].push(chunks.len());
            chunks.push(ChunkRef { obj: id, node: c.node, material: c.material });
            let name = imp.nodes[c.node].path.clone();
            self.push_object_with(name, c.blas, imp.materials[c.material].1, imp.networks[c.material].clone());
            if let Some(o) = self.objects.last_mut() {
                o.xform = c.xform; // local-space geometry, placed by the prim's world transform
            }
            self.usd_object_ids.insert(id);
        }
        // Instanced parts count toward the prim they belong to (as the renderer sees them)
        for inst in &imp.instances {
            let (Some(b), Some(blas)) = (imp.bindings.get(inst.map as usize), imp.prototypes.get(inst.blas as usize)) else {
                continue;
            };
            for (part, &node) in b.nodes.iter().enumerate() {
                if let (Some(slot), Some(&n)) = (subtree_tris.get_mut(node), blas.part_counts.get(part)) {
                    *slot += n;
                }
            }
        }
        // Parents precede children in the arena, so a reverse sweep accumulates subtrees
        for i in (1..imp.nodes.len()).rev() {
            if let Some(p) = imp.nodes[i].parent {
                subtree_tris[p] += subtree_tris[i];
                subtree_prims[p] += subtree_prims[i] + 1;
            }
        }
        let vis: Vec<bool> = imp.nodes.iter().map(|n| !hidden_paths.contains(&n.path)).collect();
        let selected = selected_path.and_then(|p| imp.nodes.iter().position(|n| n.path == p));

        let mut lights = LightSet::new(&imp.lights);
        if let Some(l) = Arc::get_mut(&mut lights) {
            l.env_light_link = self.usd_links.dome_light;
            l.env_shadow_link = self.usd_links.dome_shadow;
        }
        self.usd_lights = lights;
        let mut settings_note: Option<String> = None;
        if !reloading {
            if !self.usd_lights.is_empty() || imp.dome.is_some() {
                self.settings.sun_enabled = false; // the stage brings its own lighting
            }
            self.settings.ground = false; // USD scenes usually model their own floor
            if let Some(d) = &imp.dome {
                self.settings.env_intensity = d.intensity.max(0.0);
                self.settings.env_orient = d.orientation;
                self.settings.env_rotation = 0.0;
            }
            self.frame_on_build = true;
            // The stage's RenderSettings: resolution, rray settings and the camera
            if let Some(rs) = &imp.render_settings {
                let mut applied = usd::apply_render_settings(rs, &mut self.settings, &|_| false);
                if let Some(r) = rs.resolution {
                    self.res_mode = ResMode::Fixed;
                    self.fixed_res = [r[0] as usize, r[1] as usize];
                    applied.insert(0, format!("resolution {}×{}", r[0], r[1]));
                }
                if let Some(cam) = rs.camera.as_ref().and_then(|c| imp.cameras.iter().find(|k| &k.name == c)).cloned() {
                    self.frame_on_build = false;
                    self.view_usd_camera(&cam);
                    applied.push(format!("camera {}", cam.name));
                }
                if !applied.is_empty() {
                    settings_note = Some(format!("Render settings from {}: {}", rs.path, applied.join(", ")));
                }
            }
        }
        if let Some(t) = imp.time {
            self.usd_frame = t;
        }
        self.status = format!(
            "Loaded {}: {} prims, {} triangles, {} materials, {} lights, {} cameras ({:.0} ms)",
            imp.name,
            fmt_count(imp.nodes.len().saturating_sub(1)),
            fmt_count(imp.stats.triangles),
            imp.materials.len(),
            imp.lights.len(),
            imp.cameras.len(),
            imp.stats.load_ms
        );
        self.usd = Some(UsdState {
            name: imp.name,
            path: imp.path,
            stats: imp.stats,
            warnings: imp.warnings,
            cameras: imp.cameras,
            n_lights: imp.lights.len(),
            dome: imp.dome,
            up_axis: imp.up_axis,
            meters_per_unit: imp.meters_per_unit,
            time_range: imp.time_range,
            nodes: imp.nodes,
            vis,
            node_chunks,
            subtree_tris,
            subtree_prims,
            chunks,
            materials_imported: imp.materials.iter().map(|(_, m)| *m).collect(),
            materials: imp.materials,
            material_sources: imp.material_sources,
            networks: imp.networks,
            blas: imp.prototypes,
            instances: Arc::new(imp.instances),
            bindings: imp.bindings,
            selected,
        });
        if let (Some(note), Some(u)) = (settings_note, &mut self.usd) {
            u.warnings.insert(0, note);
        }
        self.apply_usd_visibility();
        self.request_rebuild(ctx);
        if self.view_mode == ViewMode::Render || self.settings.textures {
            self.ensure_textures(ctx);
        }
    }

    /// Push the hierarchy's effective visibility onto the scene objects
    /// (instanced parts pick it up in `request_rebuild` via their material maps).
    pub(crate) fn apply_usd_visibility(&mut self) {
        let Some(u) = &self.usd else { return };
        let eff = effective_visibility(u);
        let index: HashMap<u32, usize> = self.objects.iter().enumerate().map(|(i, o)| (o.id, i)).collect();
        for c in &u.chunks {
            if let Some(&oi) = index.get(&c.obj) {
                self.objects[oi].visible = eff[c.node];
            }
        }
    }

    /// Edit a USD material: updates every object that uses it.
    pub(crate) fn set_usd_material(&mut self, mi: usize, mat: Material) {
        let Some(u) = &mut self.usd else { return };
        u.materials[mi].1 = mat;
        let index: HashMap<u32, usize> = self.objects.iter().enumerate().map(|(i, o)| (o.id, i)).collect();
        for c in u.chunks.iter().filter(|c| c.material == mi) {
            if let Some(&oi) = index.get(&c.obj) {
                self.objects[oi].material = mat;
            }
        }
        self.dirty = true;
    }

    pub(crate) fn remove_usd(&mut self, ctx: &egui::Context) {
        let ids = std::mem::take(&mut self.usd_object_ids);
        self.objects.retain(|o| !ids.contains(&o.id));
        self.usd = None;
        self.usd_lights = Arc::new(LightSet::default());
        self.request_rebuild(ctx);
    }

    /// Bounds of everything under a hierarchy node.
    pub(crate) fn usd_subtree_bounds(&self, root: usize) -> Option<(scene::P3, scene::P3)> {
        let u = self.usd.as_ref()?;
        let index: HashMap<u32, usize> = self.objects.iter().enumerate().map(|(i, o)| (o.id, i)).collect();
        let mut bounds: Option<(scene::P3, scene::P3)> = None;
        let mut grow = |mn: scene::P3, mx: scene::P3| {
            bounds = Some(match bounds {
                None => (mn, mx),
                Some((a, b)) => (a.inf(&mn), b.sup(&mx)),
            });
        };
        // Instanced geometry: any instance with a part under `root`
        let mut in_subtree = vec![false; u.nodes.len()];
        let mut stack = vec![root];
        while let Some(n) = stack.pop() {
            in_subtree[n] = true;
            stack.extend(&u.nodes[n].children);
        }
        let binding_hit: Vec<bool> = u.bindings.iter().map(|b| b.nodes.iter().any(|&n| in_subtree.get(n) == Some(&true))).collect();
        for inst in u.instances.iter() {
            if !binding_hit.get(inst.map as usize).copied().unwrap_or(false) {
                continue;
            }
            let Some((mn, mx)) = u.blas.get(inst.blas as usize).and_then(|b| b.bounds) else { continue };
            let xf = scene::Affine::from_rows(&inst.xform);
            for k in 0..8 {
                let c = scene::P3::new(
                    if k & 1 != 0 { mx.x } else { mn.x },
                    if k & 2 != 0 { mx.y } else { mn.y },
                    if k & 4 != 0 { mx.z } else { mn.z },
                );
                let w = xf.point(&c);
                grow(w, w);
            }
        }
        // Flat geometry
        let mut stack = vec![root];
        while let Some(n) = stack.pop() {
            stack.extend(&u.nodes[n].children);
            for &ci in &u.node_chunks[n] {
                let Some(&oi) = index.get(&u.chunks[ci].obj) else { continue };
                let obj = &self.objects[oi];
                if let Some(b) = obj.blas.bounds {
                    let (mn, mx) = match &obj.xform {
                        Some(x) => scene::transform_bounds(b, x),
                        None => b,
                    };
                    grow(mn, mx);
                }
            }
        }
        bounds
    }

    /// Point the orbit camera through a USD camera (roll is not supported).
    pub(crate) fn view_usd_camera(&mut self, cam: &usd::UsdCamera) {
        let fallback = self
            .scene
            .bounds
            .map(|(mn, mx)| {
                let c = nalgebra::center(&mn, &mx);
                (c - cam.eye).dot(&cam.forward).max((mx - mn).norm() * 0.05)
            })
            .unwrap_or(5.0);
        let dist = cam.focus_distance.unwrap_or(fallback).max(1e-3);
        self.camera.target = cam.eye + cam.forward * dist;
        self.camera.distance = dist;
        let back = -cam.forward;
        self.camera.pitch = back.y.clamp(-1.0, 1.0).asin().clamp(-1.55, 1.55);
        self.camera.yaw = back.x.atan2(back.z);
        self.camera.fov_deg = cam.vfov_deg.clamp(5.0, 120.0);
        self.dirty = true;
    }

    /// USD material maps with the hierarchy's current visibility (`HIDDEN` parts).
    fn usd_visibility_maps(&self) -> Option<Vec<Vec<u32>>> {
        let u = self.usd.as_ref().filter(|u| !u.instances.is_empty())?;
        let eff = effective_visibility(u);
        Some(
            u.bindings
                .iter()
                .map(|b| {
                    b.materials
                        .iter()
                        .zip(&b.nodes)
                        .map(|(&m, &n)| if eff.get(n).copied().unwrap_or(true) { m } else { scene::HIDDEN })
                        .collect()
                })
                .collect(),
        )
    }

    /// Apply the current visibility (object checkboxes and the USD hierarchy) without
    /// rebuilding: what's in the scene is masked, which takes milliseconds even with
    /// millions of instances. Showing something that was hidden when the scene was
    /// built (so it isn't in it) also starts a background rebuild that includes it.
    pub(crate) fn apply_visibility_now(&mut self, ctx: &egui::Context) {
        let hidden: HashSet<u32> = self.objects.iter().filter(|o| !o.visible).map(|o| o.id).collect();
        let maps = self.usd_visibility_maps();
        let (scene, instances_missing) = self.scene.with_visibility(&hidden, maps);
        self.scene = Arc::new(scene);
        self.dirty = true;
        let built: HashSet<u32> = self.scene.object_ids.iter().copied().collect();
        let objects_missing = self.objects.iter().any(|o| o.visible && !built.contains(&o.id));
        if (instances_missing || objects_missing) && !self.building {
            self.request_rebuild(ctx);
        }
    }

    /// Rebuild the BVH in the background from the visible objects (hidden ones cost no
    /// memory or build time; showing them later rebuilds again).
    pub(crate) fn request_rebuild(&mut self, ctx: &egui::Context) {
        self.build_gen += 1;
        let build_gen = self.build_gen;
        let parts: Vec<_> = self.objects.iter().filter(|o| o.visible).map(|o| (o.id, o.blas.clone(), o.xform)).collect();
        // Instanced geometry: prototypes are reused; only material maps (which also
        // encode per-prim visibility) and the top-level BVH are rebuilt
        let maps = self.usd_visibility_maps();
        let instancing = self
            .usd
            .as_ref()
            .filter(|u| !u.instances.is_empty())
            .zip(maps)
            .map(|(u, maps)| scene::InstancingInput { blas: u.blas.clone(), instances: u.instances.clone(), maps });
        // Light links: each built object's group (in build order), each binding's
        let links = (!self.usd_links.is_empty()).then(|| {
            let objects: Vec<u16> = parts.iter().map(|(id, _, _)| self.link_by_object.get(id).copied().unwrap_or(0)).collect();
            (objects, self.usd_links.bindings.clone(), self.usd_links.groups.clone())
        });
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        self.building = true;
        self.pool.spawn(move || {
            let mut scene = Scene::build(parts, instancing);
            if let Some((objects, bindings, groups)) = links {
                scene = scene.with_links(objects, bindings, groups);
            }
            let scene = Arc::new(scene);
            let _ = tx.send(WorkerMsg::Built { build_gen, scene });
            ctx.request_repaint();
        });
    }

    pub(crate) fn load_files(&mut self, ctx: &egui::Context, paths: Vec<PathBuf>) {
        for path in paths {
            if usd::is_usd_file(&path) {
                self.load_usd(ctx, path, None);
                continue;
            }
            self.loading += 1;
            let tx = self.tx.clone();
            let ctx = ctx.clone();
            let z_up = self.z_up_import;
            self.pool.spawn(move || {
                let result = scene::load_mesh(&path, z_up);
                let _ = tx.send(WorkerMsg::Loaded { path, result });
                ctx.request_repaint();
            });
        }
    }

    pub(crate) fn load_env(&mut self, ctx: &egui::Context, path: PathBuf) {
        self.env_loading = true;
        // A manually loaded map uses the standard latlong orientation (no dome transform)
        self.settings.env_orient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        self.env_path = Some(path.clone());
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        let to_working = rray_color::space::to_f32(&rray_color::conversion(rray_color::ColorSpace::LinRec709, self.working_space));
        self.pool.spawn(move || {
            let result = envmap::load_in(&path, [1.0; 3], to_working);
            let _ = tx.send(WorkerMsg::EnvLoaded { path, result });
            ctx.request_repaint();
        });
    }

    /// Material and texture network per material slot of the built scene.
    /// Slots: one per flat object (in scene order), then the USD material table
    /// (used by instanced geometry, starting at `scene.usd_slot_base`).
    pub(crate) fn materials_for_scene(&self) -> (Vec<Material>, Vec<Option<Arc<ShadingNetwork>>>) {
        let by_id: HashMap<u32, &SceneObject> = self.objects.iter().map(|o| (o.id, o)).collect();
        let (mut mats, mut nets): (Vec<Material>, Vec<Option<Arc<ShadingNetwork>>>) = self
            .scene
            .object_ids
            .iter()
            .map(|id| match by_id.get(id) {
                Some(o) => (o.material, o.network.clone()),
                None => (Material::default(), None),
            })
            .unzip();
        if let Some(u) = &self.usd {
            mats.extend(u.materials.iter().map(|(_, m)| *m));
            nets.extend(u.networks.iter().cloned());
        }
        (mats, nets)
    }

    pub(crate) fn frame_all(&mut self) {
        if let Some((min, max)) = self.scene.bounds {
            self.camera.frame(min, max);
            self.dirty = true;
        }
    }

    /// Kick off a render on the rayon pool. Bumping `generation` cancels any in-flight render.
    pub(crate) fn start_render(&mut self, ctx: &egui::Context, preview: bool) -> bool {
        // Resolution mode: exactly the chosen size (interaction previews keep its aspect).
        // Free mode: follow the panel size times the resolution scale.
        let (base, scale) = match self.res_mode {
            ResMode::Fixed => (self.fixed_res, if preview { self.preview_scale } else { 1.0 }),
            ResMode::Free => (self.viewport_px, if preview { self.preview_scale } else { self.res_scale }),
        };
        let [vw, vh] = base;
        if vw == 0 || vh == 0 {
            return false;
        }
        let width = ((vw as f32 * scale).round() as usize).max(1);
        let height = ((vh as f32 * scale).round() as usize).max(1);

        // Interaction previews always use the fast integrator; so does everything in Viewport mode
        let fast = preview || self.view_mode == ViewMode::Viewport;
        let mut settings = self.settings.clone();
        if fast {
            settings.spp = if preview { 1 } else { settings.viewport_spp.max(1) };
        }
        // Networks only run when their textures are resident; otherwise image nodes would
        // return their (often black) defaults, so constant material values are used instead.
        // Render mode always wants textures; Viewport follows its toggle.
        let want_textures = if fast { self.settings.textures || self.view_mode == ViewMode::Render } else { true };
        settings.textures = want_textures && self.textures_ready();

        let generation = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
        let (materials, networks) = self.materials_for_scene();
        // Final renders (viewport and render mode) fill in as spiral buckets
        let buckets = (!preview).then(|| {
            let underlay = self.shown.as_ref().map(|(w, h, px, _)| (*w, *h, px.as_slice()));
            let raw = self.settings.mode != RenderMode::Shaded;
            Arc::new(ProgressImage::new(width, height, self.settings.bucket_size as usize, underlay, self.threads, raw))
        });
        self.partial = buckets.clone();
        // Progressive: the final render in passes of more samples, each in buckets
        let progressive_job = !preview && self.settings.progressive;
        let passes = render::pass_targets(settings.spp).len();
        let job = RenderJob {
            progressive: progressive_job,
            generation,
            width,
            height,
            view: self.camera.view(width, height),
            view_close: None,
            settings,
            materials,
            networks,
            scene: self.scene.clone(),
            env: self.env.clone(),
            lights: self.usd_lights.clone(),
            preview,
            fast,
            buckets: buckets.clone(),
        };

        let current = self.generation.clone();
        let progress = self.progress.clone();
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        let pool = self.pool.clone();

        self.progress.store(0, Ordering::Relaxed);
        self.render_rows = match &buckets {
            Some(_) if progressive_job => passes,
            Some(b) => b.order.len(),
            None => height,
        };
        self.rendering = true;
        self.render_is_preview = preview;

        self.pool.spawn(move || {
            // `install` makes the par_iter inside use *this* pool (thread-count slider)
            let out = pool.install(|| render::render(job, &current, &progress));
            if let Some(out) = out {
                let _ = tx.send(WorkerMsg::Rendered(out));
                ctx.request_repaint();
            }
        });
        true
    }

    pub(crate) fn poll_workers(&mut self, ctx: &egui::Context) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                WorkerMsg::Rendered(out) => {
                    if out.generation != self.generation.load(Ordering::SeqCst) {
                        continue; // stale
                    }
                    self.rendering = false;
                    // First image after a USD load: report the time-to-first-pixel profile
                    if let Some(lt) = &self.load_timer {
                        if let (Some(imported), Some(apply), Some(scene)) = (lt.imported, lt.apply, lt.scene) {
                            let total = lt.start.elapsed().as_secs_f64();
                            let line = format!(
                                "First pixel {total:.2} s after Open: import {imported:.2} s → apply on UI thread {apply:.2} s → \
                                 scene build done at {scene:.2} s → first frame {:.2} s",
                                total - scene
                            );
                            eprintln!("rray-gui: {line}");
                            if let Some(u) = &mut self.usd {
                                u.warnings.insert(0, line.clone());
                            }
                            self.status = line;
                            self.load_timer = None;
                        }
                    }
                    self.shown = Some((out.width, out.height, Arc::new(out.linear.clone()), out.raw));
                    self.upload_shown(ctx);
                    let secs = out.elapsed.as_secs_f64().max(1e-9);
                    self.render_info = format!(
                        "{}{}×{} in {:.1} ms\n{:.2} Mrays/s on {} threads",
                        if out.preview { "Preview " } else if out.fast { "Viewport " } else { "Render " },
                        out.width,
                        out.height,
                        secs * 1000.0,
                        out.rays as f64 / secs / 1e6,
                        self.threads,
                    );
                    self.last_counters = Some(out.counters);
                    let shown = out.linear.len() * 4;
                    self.partial = None;
                    if !out.preview {
                        self.last_final = Some(out);
                    }
                    self.image_bytes = shown + self.last_final.as_ref().map_or(0, |f| f.linear.len() * 4);
                }
                WorkerMsg::Loaded { path, result } => {
                    self.loading = self.loading.saturating_sub(1);
                    match result {
                        Ok(mesh) => {
                            let mut mat = Material::default();
                            if let Some(c) = mesh.color {
                                mat.base_color = c;
                            }
                            self.status = format!("Loaded {} ({} tris)", mesh.name, fmt_count(mesh.blas.triangles));
                            self.push_object(mesh.name, mesh.blas, mat);
                            self.frame_on_build = true;
                            self.request_rebuild(ctx);
                        }
                        Err(e) => self.status = format!("{}: {e}", path.display()),
                    }
                }
                WorkerMsg::Built { build_gen, scene } => {
                    if build_gen != self.build_gen {
                        continue; // superseded
                    }
                    self.building = false;
                    if let Some(lt) = &mut self.load_timer {
                        if lt.apply.is_some() && lt.scene.is_none() {
                            lt.scene = Some(lt.start.elapsed().as_secs_f64());
                        }
                    }
                    self.scene = scene;
                    // Visibility may have changed while building: apply the current state
                    // (which rebuilds again only if something shown meanwhile is missing)
                    self.apply_visibility_now(ctx);
                    if self.frame_on_build {
                        self.frame_on_build = false;
                        self.frame_all();
                    }
                    self.dirty = true;
                }
                WorkerMsg::TextureLoaded { object, result } => {
                    self.loading = self.loading.saturating_sub(1);
                    match result {
                        Ok(tex) => {
                            self.status = format!("Texture: {}", tex.describe());
                            if let Some(o) = self.objects.iter_mut().find(|o| o.id == object) {
                                o.network = Some(Arc::new(ShadingNetwork::single_image(Param::base_color, tex)));
                            }
                            self.dirty = true;
                        }
                        Err(e) => self.status = format!("Texture failed: {e}"),
                    }
                }
                WorkerMsg::TexturesLoaded { results } => {
                    self.textures_loading = false;
                    let (mut ok, mut bytes, mut errors) = (0usize, 0usize, Vec::new());
                    for (key, result) in results {
                        match result {
                            Ok(t) => {
                                ok += 1;
                                bytes += t.bytes();
                                self.texture_cache.insert(key, t);
                            }
                            Err(e) => {
                                self.texture_failed.insert(key);
                                errors.push(e);
                            }
                        }
                    }
                    self.resolve_networks();
                    self.status = format!("Loaded {ok} textures ({})", fmt_bytes(bytes));
                    if !errors.is_empty() {
                        self.status.push_str(&format!(" · {} failed (see Import notes)", errors.len()));
                        if let Some(u) = &mut self.usd {
                            let n = errors.len();
                            u.warnings.extend(errors.into_iter().take(10).map(|e| format!("Texture: {e}")));
                            if n > 10 {
                                u.warnings.push(format!("… and {} more texture errors", n - 10));
                            }
                        }
                    }
                    // Maybe a newer stage referenced more textures meanwhile
                    if self.view_mode == ViewMode::Render || self.settings.textures {
                        self.ensure_textures(ctx);
                    }
                    self.dirty = true;
                }
                WorkerMsg::UsdLoaded { path, result } => {
                    self.loading = self.loading.saturating_sub(1);
                    match result {
                        Ok(imp) => {
                            let t = Instant::now();
                            if let Some(lt) = &mut self.load_timer {
                                lt.imported = Some(lt.start.elapsed().as_secs_f64());
                            }
                            self.apply_usd(ctx, imp);
                            if let Some(lt) = &mut self.load_timer {
                                lt.apply = Some(t.elapsed().as_secs_f64());
                            }
                        }
                        Err(e) => {
                            self.status = format!("{}: {e}", path.display());
                            self.load_timer = None;
                        }
                    }
                }
                WorkerMsg::EnvLoaded { path, result } => {
                    self.env_loading = false;
                    match result {
                        Ok(env) => {
                            let (tw, th, px) = &env.thumb;
                            let img = egui::ColorImage::from_rgba_unmultiplied([*tw, *th], px);
                            self.env_texture = Some(ctx.load_texture("env_thumb", img, egui::TextureOptions::LINEAR));
                            self.status = format!("Loaded environment {} ({}×{})", env.name, env.width, env.height);
                            if self.env.is_none() {
                                // The HDRI usually carries its own sun; avoid double lighting
                                self.settings.sun_enabled = false;
                            }
                            self.env = Some(Arc::new(env));
                            self.dirty = true;
                        }
                        Err(e) => self.status = format!("{}: {e}", path.display()),
                    }
                }
            }
        }
    }

    /// Show the current linear image through the viewer transform.
    pub(crate) fn upload_shown(&mut self, ctx: &egui::Context) {
        let Some((w, h, lin, raw)) = &self.shown else { return };
        let px = self.view.image(lin, *raw);
        let img = egui::ColorImage::from_rgba_unmultiplied([*w, *h], &px);
        match &mut self.texture {
            Some(tex) => tex.set(img, egui::TextureOptions::LINEAR),
            None => self.texture = Some(ctx.load_texture("render", img, egui::TextureOptions::LINEAR)),
        }
    }

    /// Viewer transform changed: re-encode what's on screen (never re-renders).
    pub(crate) fn redisplay(&mut self, ctx: &egui::Context) {
        match (&self.partial, self.rendering) {
            (Some(p), true) => p.dirty.store(true, Ordering::Release),
            _ => self.upload_shown(ctx),
        }
    }

    /// Export the session's edits as a USD override layer (`.usda`) over the loaded
    /// stage: prims hidden in the hierarchy, edited materials (changed parameters on
    /// their surface shaders) and the current camera and render settings.
    pub(crate) fn export_usd_layer(&mut self) {
        let Some(u) = &self.usd else { return };
        let stem = u.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "stage".into());
        let Some(out) = rfd::FileDialog::new()
            .add_filter("USD layer", &["usda"])
            .set_file_name(format!("{stem}_rray.usda"))
            .save_file()
        else {
            return;
        };
        let mut layer = usd::export::OverrideLayer::new(&u.path, &u.up_axis, u.meters_per_unit, u.time_range);
        let mut notes: Vec<String> = Vec::new();

        // Visibility: the topmost hidden prims (USD ignores opinions inside instances)
        let (mut hidden, mut in_instances) = (0usize, 0usize);
        for (i, n) in u.nodes.iter().enumerate() {
            if u.vis[i] || i == 0 {
                continue;
            }
            let parent_hidden = n.parent.is_some_and(|p| p != 0 && !u.vis[p]);
            if parent_hidden {
                continue;
            }
            if n.flags.instance_proxy {
                in_instances += 1;
                continue;
            }
            layer.hide(&n.path);
            hidden += 1;
        }
        if in_instances > 0 {
            notes.push(format!("{in_instances} hidden prim(s) inside instances not written (USD doesn't allow edits inside instances; hide the instance itself)"));
        }

        // Materials: changed parameters only
        let mut edited = 0usize;
        for (mi, (_, m)) in u.materials.iter().enumerate() {
            let Some(before) = u.materials_imported.get(mi) else { continue };
            if m == before {
                continue;
            }
            match u.material_sources.get(mi).and_then(|s| s.as_ref()) {
                Some(src) => {
                    // Materials are held in the working space; the USD shader is linear Rec.709
                    let back = rray_color::space::to_f32(&rray_color::conversion(self.working_space, rray_color::ColorSpace::LinRec709));
                    let (mut before, mut m) = (*before, *m);
                    before.convert_colors(&back);
                    m.convert_colors(&back);
                    let (before, m) = (&before, &m);
                    let (inputs, n) = usd::export::material_overrides(src, before, m);
                    if !inputs.is_empty() {
                        edited += 1;
                    }
                    for (input, value) in &inputs {
                        layer.shader_input(&src.shader, input, value);
                    }
                    notes.extend(n);
                }
                None => notes.push(format!("{}: no USD shader to write to (default or display-color material)", u.materials[mi].0)),
            }
        }

        // Camera and render settings, in the stage's own axes
        let to_stage = |v: scene::V3| -> [f64; 3] {
            let v = [v.x as f64, v.y as f64, v.z as f64];
            if u.up_axis.eq_ignore_ascii_case("Z") { [v[0], -v[2], v[1]] } else { v }
        };
        let (fwd, _right, up) = self.camera.basis();
        let eye = self.camera.eye();
        let [w, h] = match self.res_mode {
            ResMode::Fixed => [self.fixed_res[0], self.fixed_res[1]],
            ResMode::Free => [
                ((self.viewport_px[0] as f32 * self.res_scale).round() as usize).max(1),
                ((self.viewport_px[1] as f32 * self.res_scale).round() as usize).max(1),
            ],
        };
        layer.define("/rray", "Scope");
        layer.camera(
            "/rray/camera",
            to_stage(scene::V3::new(eye.x, eye.y, eye.z)),
            to_stage(fwd),
            to_stage(up),
            self.camera.fov_deg as f64,
            w as f64 / h.max(1) as f64,
        );
        layer.render_settings("/rray/settings", "/rray/camera", [w as u32, h as u32], &self.settings);
        for n in &notes {
            layer.note(n);
        }

        self.status = match layer.write(&out) {
            Ok(()) => {
                let mut msg = format!(
                    "Exported {} · {hidden} hidden prim(s), {edited} edited material(s), camera and render settings",
                    out.display()
                );
                if !notes.is_empty() {
                    msg.push_str(&format!(" · {} note(s): {}", notes.len(), notes.join("; ")));
                }
                msg
            }
            Err(e) => format!("Export failed: {e}"),
        };
    }

    /// Save the last final render: .exr keeps linear radiance, .png/.tif/.jpg the display view.
    pub(crate) fn save_png(&mut self) {
        let Some(out) = &self.last_final else { return };
        let Some(path) = rfd::FileDialog::new()
            .add_filter("OpenEXR (linear)", &["exr"])
            .add_filter("PNG (display)", &["png"])
            .add_filter("JPEG (display)", &["jpg", "jpeg"])
            .set_file_name("render.exr")
            .save_file()
        else {
            return;
        };
        // EXR stays linear; 8-bit formats get what the viewer currently shows
        let display = self.view.image(&out.linear, out.raw);
        let result = output::write_image_in(&path, out.width, out.height, &out.linear, &display, self.working_space);
        self.status = match result {
            Ok(()) => format!("Saved {}", path.display()),
            Err(e) => format!("Save failed: {e}"),
        };
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll_workers(ctx);

        // Drag-and-drop mesh files
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().filter_map(|f| f.path.clone()).collect());
        if !dropped.is_empty() {
            let (envs, meshes): (Vec<PathBuf>, Vec<PathBuf>) =
                dropped.into_iter().partition(|p| envmap::is_env_file(p));
            if let Some(path) = envs.into_iter().last() {
                self.load_env(ctx, path);
            }
            if !meshes.is_empty() {
                self.load_files(ctx, meshes);
            }
        }

        // Layout: scene on the left, render view + stats in the middle, settings on the right
        // Show finished buckets of the render in flight
        if let (true, Some(p)) = (self.rendering, self.partial.clone()) {
            if p.dirty.swap(false, Ordering::Acquire) {
                let px = self.view.image(&p.linear.lock().unwrap(), p.raw);
                if px.len() == p.width * p.height * 4 {
                    let img = egui::ColorImage::from_rgba_unmultiplied([p.width, p.height], &px);
                    match &mut self.texture {
                        Some(tex) => tex.set(img, egui::TextureOptions::LINEAR),
                        None => self.texture = Some(ctx.load_texture("render", img, egui::TextureOptions::LINEAR)),
                    }
                }
            }
        }

        egui::SidePanel::left("scene")
            .resizable(true)
            .default_width(380.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().id_salt("scene_scroll").show(ui, |ui| self.scene_ui(ui, ctx));
            });
        egui::SidePanel::right("settings")
            .resizable(true)
            .default_width(320.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().id_salt("settings_scroll").show(ui, |ui| self.settings_ui(ui, ctx));
            });
        // Added after the side panels, so it only spans the middle column
        egui::TopBottomPanel::bottom("stats")
            .resizable(false)
            .exact_height(122.0) // room for 5 rows
            .frame(egui::Frame::default().fill(egui::Color32::BLACK).inner_margin(egui::Margin::symmetric(10, 6)))
            .show(ctx, |ui| {
                self.stats_ui(ui);
            });

        egui::CentralPanel::default()
            .frame(egui::Frame::default().fill(egui::Color32::from_gray(18)))
            .show(ctx, |ui| {
                let avail = ui.available_size();
                let ppp = ctx.pixels_per_point();
                let vp = [(avail.x * ppp) as usize, (avail.y * ppp) as usize];
                if vp != self.viewport_px {
                    self.viewport_px = vp;
                    // In Resolution mode a panel resize only changes the display, not the render
                    if self.res_mode == ResMode::Free {
                        self.dirty = true;
                    }
                }

                let (rect, resp) = ui.allocate_exact_size(avail, egui::Sense::click_and_drag());
                // Where the image goes: whole panel (free) or fitted & centred, never above 1:1 (fixed)
                let img_rect = match self.res_mode {
                    ResMode::Free => rect,
                    ResMode::Fixed => {
                        let size = egui::vec2(self.fixed_res[0] as f32 / ppp, self.fixed_res[1] as f32 / ppp);
                        let fit = (rect.width() / size.x).min(rect.height() / size.y).min(1.0);
                        egui::Rect::from_center_size(rect.center(), size * fit)
                    }
                };
                let painter = ui.painter_at(rect);
                if self.res_mode == ResMode::Fixed {
                    painter.rect_filled(rect, 0.0, egui::Color32::from_gray(38));
                }
                if let Some(tex) = &self.texture {
                    let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
                    painter.image(tex.id(), img_rect, uv, egui::Color32::WHITE);
                    // Outline the buckets being rendered right now
                    if let (true, Some(p)) = (self.rendering, &self.partial) {
                        let (sx, sy) = (img_rect.width() / p.width as f32, img_rect.height() / p.height as f32);
                        let stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(255, 170, 40));
                        for a in &p.active {
                            let k = a.load(Ordering::Relaxed);
                            if k == 0 || k as usize > p.order.len() {
                                continue;
                            }
                            let (x0, y0, x1, y1) = p.rect(k as usize - 1);
                            let r = egui::Rect::from_min_max(
                                img_rect.min + egui::vec2(x0 as f32 * sx, y0 as f32 * sy),
                                img_rect.min + egui::vec2(x1 as f32 * sx, y1 as f32 * sy),
                            );
                            painter.rect_stroke(r, 0.0, stroke, egui::StrokeKind::Inside);
                        }
                    }
                    if self.res_mode == ResMode::Fixed {
                        painter.rect_stroke(img_rect, 0.0, egui::Stroke::new(1.0_f32, egui::Color32::from_gray(70)), egui::StrokeKind::Outside);
                    }
                    // Mode badge
                    let label = match self.view_mode {
                        ViewMode::Viewport => "VIEWPORT".to_string(),
                        ViewMode::Render if self.rendering && !self.render_is_preview => format!(
                            "RENDERING {:.0}%",
                            100.0 * self.progress.load(Ordering::Relaxed) as f32 / self.render_rows.max(1) as f32
                        ),
                        ViewMode::Render if self.textures_loading => "LOADING TEXTURES…".to_string(),
                        ViewMode::Render => "RENDER".to_string(),
                    };
                    let label = match self.res_mode {
                        ResMode::Fixed => format!("{label}  {}×{}", self.fixed_res[0], self.fixed_res[1]),
                        ResMode::Free => label,
                    };
                    let pos = img_rect.left_top() + egui::vec2(10.0, 8.0);
                    painter.text(
                        pos + egui::vec2(1.0, 1.0),
                        egui::Align2::LEFT_TOP,
                        &label,
                        egui::FontId::monospace(12.0),
                        egui::Color32::from_black_alpha(160),
                    );
                    painter.text(pos, egui::Align2::LEFT_TOP, &label, egui::FontId::monospace(12.0), egui::Color32::from_gray(230));

                    // Display menu (top-centre of the image): beauty or a diagnostic view
                    const DISPLAYS: [(RenderMode, &str); 5] = [
                        (RenderMode::Shaded, "Beauty"),
                        (RenderMode::Position, "P"),
                        (RenderMode::Normals, "N"),
                        (RenderMode::Uv, "UV"),
                        (RenderMode::Primvar, "Primvar"),
                    ];
                    let mut mode = self.settings.mode;
                    let primvar = mode == RenderMode::Primvar;
                    // Menu, plus the primvar name field when Primvar is selected
                    let (combo_w, field_w) = (120.0, if primvar { 150.0 } else { 0.0 });
                    let total_w = combo_w + if primvar { field_w + 6.0 } else { 0.0 };
                    let bar = egui::Rect::from_min_size(
                        egui::pos2(img_rect.center().x - total_w * 0.5, img_rect.top() + 4.0),
                        egui::vec2(total_w, 22.0),
                    );
                    let current = DISPLAYS.iter().find(|(m, _)| *m == mode).map_or("Beauty", |(_, l)| *l);
                    let mut apply_name: Option<String> = None;
                    ui.scope_builder(egui::UiBuilder::new().max_rect(bar).layout(egui::Layout::left_to_right(egui::Align::Center)), |ui| {
                        egui::ComboBox::from_id_salt("framebuffer_display")
                            .width(combo_w - 10.0)
                            .selected_text(format!("Display: {current}"))
                            .show_ui(ui, |ui| {
                                for (m, l) in DISPLAYS {
                                    ui.selectable_value(&mut mode, m, l);
                                }
                            })
                            .response
                            .on_hover_text(
                                "P: world position · N: shading normal (before normal maps) · UV: (u, v, 0) ·\n\
                                 Primvar: a named primvar of the geometry (black where it doesn't exist).\n\
                                 Shown raw, without the viewer transform.",
                            );
                        if primvar {
                            // Edit buffer kept by egui; applied on Enter or when focus leaves
                            let id = egui::Id::new("display_primvar_input");
                            let mut buf =
                                ui.data_mut(|d| d.get_temp::<String>(id)).unwrap_or_else(|| self.settings.display_primvar.clone());
                            let resp = ui.add(
                                egui::TextEdit::singleline(&mut buf).desired_width(field_w).hint_text("primvar name, e.g. displayColor"),
                            );
                            if resp.lost_focus() && buf != self.settings.display_primvar {
                                apply_name = Some(buf.clone());
                            }
                            ui.data_mut(|d| d.insert_temp(id, buf));
                        }
                    });
                    if let Some(name) = apply_name {
                        self.settings.display_primvar = name.trim().to_string();
                        self.dirty = true;
                    }
                    if mode != self.settings.mode {
                        self.settings.mode = mode;
                        self.dirty = true;
                    }
                } else {
                    painter.text(
                        rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "Open or drop an OBJ / STL file",
                        egui::FontId::proportional(18.0),
                        egui::Color32::GRAY,
                    );
                }

                // Camera controls
                let cam_before = self.camera;
                if resp.dragged_by(egui::PointerButton::Primary) {
                    let d = resp.drag_delta();
                    self.camera.orbit(d.x, d.y);
                }
                if resp.dragged_by(egui::PointerButton::Secondary) || resp.dragged_by(egui::PointerButton::Middle) {
                    let d = resp.drag_delta();
                    self.camera.pan(d.x, d.y, img_rect.height());
                }
                let mut scrolled = false;
                if resp.hovered() {
                    let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll != 0.0 {
                        self.camera.zoom((-scroll * 0.0025).exp());
                        scrolled = true;
                    }
                }
                if resp.double_clicked() {
                    self.frame_all();
                }
                if self.camera != cam_before {
                    self.dirty = true;
                }
                self.interacting = resp.dragged() || scrolled;
            });

        // Render scheduling:
        //  - any change -> fast low-res preview (never cancel an in-flight preview, just queue)
        //  - once idle  -> full-quality render
        if self.dirty {
            let can_start = !self.rendering || !self.render_is_preview;
            if can_start && self.start_render(ctx, true) {
                self.dirty = false;
                self.need_final = true;
            }
        } else if self.need_final && !self.interacting && !self.rendering {
            // Render mode: the full render waits until every texture is resident
            let waiting = self.view_mode == ViewMode::Render && !self.textures_ready();
            if waiting && !self.textures_loading {
                self.ensure_textures(ctx); // never wait on textures nobody is loading
            }
            if !waiting && self.start_render(ctx, false) {
                self.need_final = false;
            }
        }

        if self.rendering || self.building || self.loading > 0 || self.env_loading || self.textures_loading {
            ctx.request_repaint_after(Duration::from_millis(50));
        }
    }
}
