//! Left panel: loading, the USD stage hierarchy and properties, the object list.

use crate::*;

impl App {
    /// Right panel: scene contents (loading, scene graph / object list).
    pub(crate) fn scene_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading("Scene");
        ui.horizontal_wrapped(|ui| {
            if ui
                .button("Open…")
                .on_hover_text("OBJ, STL or USD (.usd/.usda/.usdc/.usdz). You can also drag files onto the window.")
                .clicked()
            {
                if let Some(paths) = rfd::FileDialog::new()
                    .add_filter(
                        "Meshes & USD",
                        &["obj", "stl", "usd", "usda", "usdc", "usdz", "OBJ", "STL", "USD", "USDA", "USDC", "USDZ"],
                    )
                    .pick_files()
                {
                    self.load_files(ctx, paths);
                }
            }
            if ui.button("Demo scene").clicked() {
                self.objects.clear();
                self.add_demo();
                self.frame_on_build = true;
                self.request_rebuild(ctx);
            }
            if ui.button("Clear").clicked() {
                self.objects.clear();
                self.usd = None;
                self.usd_object_ids.clear();
                self.usd_lights = Arc::new(LightSet::default());
                self.request_rebuild(ctx);
            }
        });
        ui.checkbox(&mut self.z_up_import, "Import OBJ/STL as Z-up (convert to Y-up)");
        ui.checkbox(&mut self.usd_apply_dome, "USD: use DomeLight as environment");
        ui.horizontal(|ui| {
            ui.label("USD: max triangles");
            ui.add(egui::DragValue::new(&mut self.usd_max_tris_m).range(0..=10_000).suffix(" M"))
                .on_hover_text("Memory guard for huge stages: import stops after this many stored triangles (0 = unlimited).\nInstanced geometry is stored once per prototype.");
        });
        ui.horizontal(|ui| {
            ui.label("USD: max subdivision level");
            ui.add(egui::DragValue::new(&mut self.usd_subd_max).range(0..=5))
                .on_hover_text("Cap on per-mesh subdivision (0 = never subdivide).\nOnly meshes that author subdivisionScheme catmullClark / loop are subdivided,\neach at its authored level (primvars:rray:subdivLevel, primvars:arnold:subdiv_iterations)\nor an adaptive one (about 20k faces, levels 1–3). Applies on next load / reload.");
        });
        ui.checkbox(&mut self.usd_import_curves, "USD: import curves")
            .on_hover_text("Import BasisCurves (hair, fur, grass). Off skips them, e.g. to compare load and render cost.\nApplies on next load / reload.");
        ui.horizontal(|ui| {
            ui.label("USD: dome pole");
            for (pole, label) in [(usd::DomePole::Auto, "Auto"), (usd::DomePole::Y, "+Y"), (usd::DomePole::Z, "+Z")] {
                ui.selectable_value(&mut self.usd_dome_pole, pole, label);
            }
        })
        .response
        .on_hover_text("Where the DomeLight latlong map's pole points in dome space.\nAuto follows USD (DomeLight_1 poleAxis / stage up axis). Applies on next load / reload.");
        if self.loading > 0 {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(format!("Loading {} file(s)…", self.loading));
            });
        }
        if self.building {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Building BVH…");
            });
        }

        ui.add_space(4.0);
        let mut rebuild = false;
        let mut vis_toggled = false;
        let mut remove = None;
        let mut materials_changed = false;
        let mut texture_for: Option<u32> = None;
        let mut clear_texture: Option<u32> = None;
        for (i, obj) in self.objects.iter_mut().enumerate() {
            if self.usd_object_ids.contains(&obj.id) {
                continue; // shown in the USD hierarchy instead
            }
            let before = obj.material;
            egui::CollapsingHeader::new(format!("{}  ·  {}", obj.name, obj.summary()))
                .id_salt(obj.id)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        if ui.checkbox(&mut obj.visible, "Visible").changed() {
                            vis_toggled = true; // instant: no rebuild
                        }
                        if ui.button("Remove").clicked() {
                            remove = Some(i);
                        }
                    });
                    ui.horizontal(|ui| {
                        if ui.button("Texture…").on_hover_text("Bind an image to base_color (uses the mesh UVs)").clicked() {
                            texture_for = Some(obj.id);
                        }
                        if obj.network.is_some() && ui.button("Clear texture").clicked() {
                            clear_texture = Some(obj.id);
                        }
                    });
                    material_editor(ui, &mut obj.material, obj.network.as_deref());
                });
            if obj.material != before {
                materials_changed = true;
            }
        }
        if let Some(i) = remove {
            self.objects.remove(i);
            rebuild = true;
        }
        if let Some(id) = texture_for {
            self.load_texture_for(ctx, id);
        }
        if let Some(id) = clear_texture {
            if let Some(o) = self.objects.iter_mut().find(|o| o.id == id) {
                o.network = None;
            }
            self.dirty = true;
        }
        if rebuild {
            self.request_rebuild(ctx);
        } else if vis_toggled {
            self.apply_visibility_now(ctx);
        }
        if materials_changed {
            self.dirty = true; // materials don't need a BVH rebuild
        }

        if self.usd.is_some() {
            self.usd_ui(ui, ctx);
        }
    }

    pub(crate) fn usd_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.separator();
        let mut remove = false;
        let mut export = false;
        ui.horizontal(|ui| {
            ui.heading("USD stage");
            if ui.small_button("Remove").clicked() {
                remove = true;
            }
            if ui
                .small_button("Export layer…")
                .on_hover_text("Save your changes (hidden prims, edited materials, camera and render settings) as a .usda layer over this stage")
                .clicked()
            {
                export = true;
            }
        });
        if remove {
            self.remove_usd(ctx);
            return;
        }
        if export {
            self.export_usd_layer();
        }

        let mut view: Option<usd::UsdCamera> = None;
        let mut reload: Option<PathBuf> = None;
        let mut vis_changed = false;
        let mut frame_node: Option<usize> = None;
        let mut mat_edits: Vec<(usize, Material)> = Vec::new();

        if let Some(u) = &mut self.usd {
            let mpu = u.meters_per_unit.map(|m| format!(", {m} m/unit")).unwrap_or_default();
            ui.label(format!("{}  (upAxis {}{})", u.name, u.up_axis, mpu));
            ui.label(
                egui::RichText::new(format!(
                    "{} prims · {} triangles ({} stored) · {} materials · {} instances of {} prototypes · {} texture files · {:.0} ms",
                    fmt_count(u.nodes.len().saturating_sub(1)),
                    fmt_count(u.stats.triangles),
                    fmt_count(u.stats.unique_triangles),
                    u.materials.len(),
                    fmt_count(u.stats.render_instances),
                    u.blas.len(),
                    u.stats.textures,
                    u.stats.load_ms
                ))
                .small(),
            );
            if let Some((start, end)) = u.time_range {
                ui.horizontal(|ui| {
                    ui.label("Frame");
                    ui.add(egui::DragValue::new(&mut self.usd_frame).range(start..=end).speed(0.25));
                    if ui.button("Reload at frame").clicked() {
                        reload = Some(u.path.clone());
                    }
                });
            }

            // ---------------- hierarchy ----------------
            ui.horizontal(|ui| {
                ui.strong("Hierarchy");
                if ui.small_button("Show all").clicked() {
                    u.vis.iter_mut().for_each(|v| *v = true);
                    vis_changed = true;
                }
            });
            let mut select = None;
            // Static height, independent of the window size
            let tree_height = 380.0;
            egui::Frame::group(ui.style()).show(ui, |ui| {
                egui::ScrollArea::both()
                    .id_salt("usd_tree")
                    // Always occupies the base height, even for short trees
                    .min_scrolled_height(tree_height)
                    .max_height(tree_height)
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for k in 0..u.nodes[0].children.len() {
                            let c = u.nodes[0].children[k];
                            tree_node_ui(ui, u, c, 0, &mut vis_changed, &mut select);
                        }
                    });
            });
            if let Some(sel) = select {
                u.selected = if u.selected == Some(sel) { None } else { Some(sel) };
            }

            // ---------------- selected prim ----------------
            if let Some(sel) = u.selected {
                let n = &u.nodes[sel];
                ui.add_space(4.0);
                ui.strong("Selected prim");
                ui.label(egui::RichText::new(&n.path).monospace().small());
                let ty = if n.type_name.is_empty() { "(untyped)" } else { n.type_name.as_str() };
                let mut tags = Vec::new();
                let f = n.flags;
                for (on, t) in [
                    (f.instance, "instance"),
                    (f.instance_proxy, "instance proxy"),
                    (f.prototype, "prototype"),
                    (f.inactive, "inactive"),
                    (f.invisible, "invisible"),
                    (f.non_render_purpose, "guide/proxy purpose"),
                ] {
                    if on {
                        tags.push(t);
                    }
                }
                let tags = if tags.is_empty() { String::new() } else { format!("  [{}]", tags.join(", ")) };
                ui.label(format!(
                    "{ty}{tags}\n{} descendant prims · {} children · {} triangles",
                    fmt_count(u.subtree_prims[sel]),
                    n.children.len(),
                    fmt_count(u.subtree_tris[sel])
                ));

                let camera = u.cameras.iter().find(|c| c.name == n.path).cloned();
                ui.horizontal(|ui| {
                    if ui.button("Frame").on_hover_text("Frame this prim in the viewport").clicked() {
                        frame_node = Some(sel);
                    }
                    if ui.button("Isolate").on_hover_text("Hide everything else").clicked() {
                        u.vis.iter_mut().for_each(|v| *v = false);
                        // the prim, its ancestors and its descendants stay visible
                        let mut a = Some(sel);
                        while let Some(i) = a {
                            u.vis[i] = true;
                            a = u.nodes[i].parent;
                        }
                        let mut stack = vec![sel];
                        while let Some(i) = stack.pop() {
                            u.vis[i] = true;
                            stack.extend(&u.nodes[i].children);
                        }
                        vis_changed = true;
                    }
                    if let Some(cam) = camera {
                        if ui.button("View through").clicked() {
                            view = Some(cam);
                        }
                    }
                });

                // Materials used in this subtree (editable; edits apply everywhere the material is used)
                let mut used: Vec<usize> = Vec::new();
                let mut stack = vec![sel];
                while let Some(i) = stack.pop() {
                    stack.extend(&u.nodes[i].children);
                    for &ci in &u.node_chunks[i] {
                        let m = u.chunks[ci].material;
                        if !used.contains(&m) {
                            used.push(m);
                        }
                    }
                    if used.len() >= 32 {
                        break;
                    }
                }
                if !used.is_empty() {
                    ui.label(egui::RichText::new(format!("Materials ({}{})", used.len(), if used.len() >= 32 { "+" } else { "" })).weak());
                }
                for mi in used {
                    let (name, mat) = &u.materials[mi];
                    let mut m = *mat;
                    egui::CollapsingHeader::new(name.as_str()).id_salt(("usd_mat", mi)).show(ui, |ui| {
                        material_editor(ui, &mut m, u.networks[mi].as_deref());
                    });
                    if m != *mat {
                        mat_edits.push((mi, m));
                    }
                }
            }

            // ---------------- lights / cameras / notes ----------------
            if !u.cameras.is_empty() {
                egui::CollapsingHeader::new(format!("Cameras ({})", u.cameras.len())).id_salt("usd_cams").show(ui, |ui| {
                    for cam in &u.cameras {
                        ui.horizontal(|ui| {
                            if ui.small_button("View").clicked() {
                                view = Some(cam.clone());
                            }
                            ui.label(&cam.name);
                        });
                    }
                });
            }
            if let Some(d) = &u.dome {
                let tex = d
                    .texture
                    .as_ref()
                    .and_then(|p| p.file_name())
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "constant color".into());
                ui.label(egui::RichText::new(format!("DomeLight: {tex}, intensity {:.2}", d.intensity)).small());
            }
            if !u.warnings.is_empty() {
                egui::CollapsingHeader::new(format!("Import notes ({})", u.warnings.len()))
                    .id_salt("usd_warnings")
                    .show(ui, |ui| {
                        for w in &u.warnings {
                            ui.label(w);
                        }
                    });
            }
        }

        if self.usd.as_ref().is_some_and(|u| u.n_lights > 0) {
            let before = self.settings.clone();
            let n = self.usd_lights.local_count() + self.usd_lights.distant.len();
            ui.checkbox(&mut self.settings.usd_lights, format!("USD lights ({n})"));
            ui.add(egui::Slider::new(&mut self.settings.light_samples, 1..=16).text("Light samples / hit"))
                .on_hover_text("Lights picked per shading point through the light BVH (importance-based)");
            ui.checkbox(&mut self.settings.lights_camera_visible, "Area lights visible to camera")
                .on_hover_text("Lights are always visible in reflections; this also shows them to camera rays");
            ui.add(
                egui::Slider::new(&mut self.settings.usd_light_scale, 0.0001..=100.0)
                    .logarithmic(true)
                    .text("USD light scale"),
            )
            .on_hover_text("USD light units vary between DCCs; scale them to taste (exposure works too).");
            if self.settings != before {
                self.dirty = true;
            }
        }

        for (mi, m) in mat_edits {
            self.set_usd_material(mi, m);
        }
        if vis_changed {
            // Instant: hidden geometry is masked, not removed from the BVHs
            self.apply_usd_visibility();
            self.apply_visibility_now(ctx);
        }
        if let Some(n) = frame_node {
            if let Some((mn, mx)) = self.usd_subtree_bounds(n) {
                self.camera.frame(mn, mx);
                self.dirty = true;
            }
        }
        if let Some(cam) = view {
            self.view_usd_camera(&cam);
        }
        if let Some(path) = reload {
            let t = self.usd_frame;
            self.load_usd(ctx, path, Some(t));
        }
    }
}

/// One row of the stage hierarchy (recursive). Children are only laid out when expanded,
/// so even very large stages stay responsive.
pub(crate) fn tree_node_ui(
    ui: &mut egui::Ui,
    u: &mut UsdState,
    i: usize,
    depth: usize,
    vis_changed: &mut bool,
    select: &mut Option<usize>,
) {
    if u.nodes[i].children.is_empty() {
        ui.horizontal(|ui| {
            ui.add_space(ui.spacing().indent);
            node_row(ui, u, i, vis_changed, select);
        });
        return;
    }
    let id = ui.make_persistent_id(("usd_node", u.nodes[i].path.as_str()));
    egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, depth == 0)
        .show_header(ui, |ui| node_row(ui, u, i, vis_changed, select))
        .body(|ui| {
            for k in 0..u.nodes[i].children.len() {
                let c = u.nodes[i].children[k];
                tree_node_ui(ui, u, c, depth + 1, vis_changed, select);
            }
        });
}

pub(crate) fn node_row(ui: &mut egui::Ui, u: &mut UsdState, i: usize, vis_changed: &mut bool, select: &mut Option<usize>) {
    let n = &u.nodes[i];
    let f = n.flags;
    if ui.checkbox(&mut u.vis[i], "").on_hover_text("Show / hide (includes children)").changed() {
        *vis_changed = true;
    }
    let dim = f.inactive || f.invisible || f.non_render_purpose || f.display_only || f.prototype;
    let mut text = egui::RichText::new(&n.name);
    if dim {
        text = text.weak();
    }
    if f.instance || f.instance_proxy {
        text = text.italics();
    }
    if ui.selectable_label(u.selected == Some(i), text).clicked() {
        *select = Some(i);
    }
    let mut info = n.type_name.clone();
    if f.instance {
        info.push_str(" · instance");
    }
    // Groups show how many prims they contain; anything with geometry shows its triangles
    if u.subtree_prims[i] > 0 {
        info.push_str(&format!(" · {} prims", fmt_count(u.subtree_prims[i])));
    }
    if u.subtree_tris[i] > 0 {
        info.push_str(&format!(" · {} tris", fmt_count(u.subtree_tris[i])));
    }
    if !info.is_empty() {
        ui.label(egui::RichText::new(info).weak().small());
    }
}

/// Effective visibility per hierarchy node: its toggle AND every ancestor's.
pub(crate) fn effective_visibility(u: &UsdState) -> Vec<bool> {
    let mut eff = vec![true; u.nodes.len()];
    for i in 0..u.nodes.len() {
        eff[i] = u.vis[i] && u.nodes[i].parent.map_or(true, |p| eff[p]);
    }
    eff
}
