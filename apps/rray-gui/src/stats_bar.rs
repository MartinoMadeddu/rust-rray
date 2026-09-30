//! Status bar under the render view.

use crate::*;

impl App {
    /// Memory breakdown for the stats bar: (label, bytes) plus process total.
    pub(crate) fn memory_report(&mut self) -> (Option<usize>, Vec<(&'static str, usize)>) {
        // Process memory is a syscall: refresh it at most twice a second
        let stale = self.process_mem_at.map_or(true, |t| t.elapsed() > Duration::from_millis(500));
        if stale {
            self.process_mem = memory_stats::memory_stats().map(|m| m.physical_mem);
            self.process_mem_at = Some(Instant::now());
        }
        // Every resident BLAS once (objects, hidden or not, and USD prototypes)
        let mut blas_seen: HashSet<*const scene::Blas> = HashSet::new();
        let (mut geo, mut bvh) = (0usize, 0usize);
        let usd_blas = self.usd.iter().flat_map(|u| u.blas.iter());
        for b in self.objects.iter().map(|o| &o.blas).chain(usd_blas) {
            if blas_seen.insert(Arc::as_ptr(b)) {
                let (g, n) = b.memory();
                geo += g;
                bvh += n;
            }
        }
        let (tlas_bytes, instance_bytes) = self.scene.top_level_memory();
        // Textures are shared between materials: count each once
        let mut seen: HashSet<*const texturing::Texture> = HashSet::new();
        let mut textures = 0usize;
        let usd_nets = self.usd.iter().flat_map(|u| u.networks.iter().flatten());
        for net in self.objects.iter().filter_map(|o| o.network.as_ref()).chain(usd_nets) {
            for t in net.textures() {
                if seen.insert(Arc::as_ptr(t)) {
                    textures += t.bytes();
                }
            }
        }
        let env = self.env.as_ref().map_or(0, |e| e.bytes());
        (
            self.process_mem,
            vec![
                ("geometry", geo),
                ("BVH", bvh + tlas_bytes),
                ("instances", instance_bytes),
                ("textures", textures + texturing::cache_stats().bytes),
                ("env map", env),
                ("image", self.image_bytes),
            ],
        )
    }

    /// Status bar under the render view (5 rows, white on black):
    /// scene/BVH · memory · last frame · progress/status · controls.
    pub(crate) fn stats_ui(&mut self, ui: &mut egui::Ui) {
        const SIZE: f32 = 13.5;
        let label = |t: &str| egui::RichText::new(t).size(SIZE).color(egui::Color32::from_gray(150));
        let value = |t: String| egui::RichText::new(t).size(SIZE).monospace().color(egui::Color32::WHITE);
        let (process, parts) = self.memory_report();
        let s = &self.scene;
        ui.spacing_mut().item_spacing = egui::vec2(10.0, 4.0);

        // 1: scene + acceleration structure
        ui.horizontal(|ui| {
            ui.label(label("Geometry"));
            let total = s.triangles + s.instanced_triangles;
            let text = if s.usd_instances == 0 {
                format!("{} tris · {} spheres · {} objects", fmt_count(total), fmt_count(s.spheres), self.objects.len())
            } else {
                format!(
                    "{} tris ({} stored) · {} instances of {} prototypes · {} spheres",
                    fmt_count(total),
                    fmt_count(s.unique_triangles),
                    fmt_count(s.usd_instances),
                    s.usd_prototypes,
                    fmt_count(s.spheres)
                )
            };
            let text = if s.curves > 0 { format!("{text} · {} curve segs", fmt_count(s.curves)) } else { text };
            ui.label(value(text));
            ui.label(label("BVH"));
            ui.label(value(format!("{} nodes · {:.1} ms build", fmt_count(s.node_count), s.build_time.as_secs_f64() * 1000.0)));
        });
        // 2: memory
        ui.horizontal(|ui| {
            ui.label(label("Memory"));
            let total = process.map_or("n/a".to_string(), fmt_bytes);
            let breakdown: Vec<String> = parts.iter().map(|(n, b)| format!("{n} {}", fmt_bytes(*b))).collect();
            ui.label(value(format!("{total} process")))
                .on_hover_text("Resident memory of the whole application, as reported by the OS");
            ui.label(value(format!("· {}", breakdown.join(" · "))))
                .on_hover_text("Estimated sizes of the main renderer data structures");
        });
        // 3: last frame
        ui.horizontal(|ui| {
            ui.label(label("Last frame"));
            let info = if self.render_info.is_empty() { "—".to_string() } else { self.render_info.replace('\n', " · ") };
            ui.label(value(info));
        });
        // 4: progress / status message
        ui.horizontal(|ui| {
            if self.rendering && !self.render_is_preview {
                let done = self.progress.load(Ordering::Relaxed) as f32 / self.render_rows.max(1) as f32;
                ui.label(label("Rendering"));
                ui.add(egui::ProgressBar::new(done.min(1.0)).show_percentage().desired_width(220.0));
            } else {
                ui.label(label("Status"));
                let msg = if self.status.is_empty() { "Ready".to_string() } else { self.status.clone() };
                ui.label(value(msg));
            }
            ui.label(label("·  LMB orbit · RMB/MMB pan · wheel zoom · dbl-click frame"));
        });
        // 5: ray / traversal counters of the last render
        ui.horizontal(|ui| {
            ui.label(label("Rays"));
            match &self.last_counters {
                Some(c) => {
                    let per = |x: u64| {
                        let hits = (c.camera + c.bounce + c.shadow).max(1);
                        x as f64 / hits as f64
                    };
                    ui.label(value(format!(
                        "{} camera · {} bounce · {} shadow",
                        fmt_count(c.camera as usize),
                        fmt_count(c.bounce as usize),
                        fmt_count(c.shadow as usize)
                    )));
                    ui.label(label("per ray"));
                    ui.label(value(format!(
                        "{:.1} nodes · {:.1} tri tests · {:.2} instances",
                        per(c.nodes),
                        per(c.tri_tests),
                        per(c.instance_entries)
                    )))
                    .on_hover_text("Averages over every traced ray (camera, bounce and shadow)");
                }
                None => {
                    ui.label(value("—".to_string()));
                }
            }
        });
    }
}

/// Human-readable byte count.
pub(crate) fn fmt_bytes(b: usize) -> String {
    let b = b as f64;
    if b >= 1024.0 * 1024.0 * 1024.0 {
        format!("{:.2} GB", b / (1024.0 * 1024.0 * 1024.0))
    } else if b >= 1024.0 * 1024.0 {
        format!("{:.0} MB", b / (1024.0 * 1024.0))
    } else if b >= 1024.0 {
        format!("{:.0} KB", b / 1024.0)
    } else {
        format!("{b:.0} B")
    }
}
