//! Right panel: Viewport/Render, output size, render settings, lighting, viewer,
//! camera; plus the OpenPBR material editor.

use crate::*;
use rray_render::film::PixelFilter;

impl App {
    /// Left panel: render, lighting and output settings.
    pub(crate) fn settings_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        // ---- mode switch ----
        ui.horizontal(|ui| {
            let big = |t: &str| egui::RichText::new(t).size(16.0).strong();
            if ui
                .selectable_label(self.view_mode == ViewMode::Viewport, big("Viewport"))
                .on_hover_text("Fast interactive shading: direct light + environment lookups, no secondary rays")
                .clicked()
                && self.view_mode != ViewMode::Viewport
            {
                self.view_mode = ViewMode::Viewport;
                self.dirty = true;
            }
            if ui
                .selectable_label(self.view_mode == ViewMode::Render, big("Render"))
                .on_hover_text("Full path tracing with the settings below (click again to restart)")
                .clicked()
            {
                self.view_mode = ViewMode::Render;
                self.ensure_textures(ctx);
                self.dirty = true;
            }
        });
        if self.view_mode == ViewMode::Viewport {
            let before = self.settings.clone();
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.settings.viewport_shadows, "Shadows");
                ui.checkbox(&mut self.settings.textures, "Textures")
                    .on_hover_text("Load and show textures in the viewport (Render mode always uses them)");
                ui.add(egui::Slider::new(&mut self.settings.viewport_spp, 1..=8).text("AA samples"));
            });
            if self.textures_loading {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label(egui::RichText::new("Loading textures…").small());
                });
            } else if !self.settings.textures {
                let pending = self.pending_texture_keys().len();
                if pending > 0 {
                    ui.label(egui::RichText::new(format!("{pending} textures not loaded")).weak().small());
                }
            }
            if self.settings.textures && !before.textures {
                self.ensure_textures(ctx);
            }
            if self.settings != before {
                self.dirty = true;
            }
        }

        // ---- output size ----
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            if ui
                .selectable_label(self.res_mode == ResMode::Fixed, "Resolution")
                .on_hover_text("Render at a fixed pixel size, letterboxed in the view")
                .clicked()
                && self.res_mode != ResMode::Fixed
            {
                self.res_mode = ResMode::Fixed;
                self.dirty = true;
            }
            if ui
                .selectable_label(self.res_mode == ResMode::Free, "Free mode")
                .on_hover_text("Follow the size of the view panel")
                .clicked()
                && self.res_mode != ResMode::Free
            {
                self.res_mode = ResMode::Free;
                self.dirty = true;
            }
        });
        if self.res_mode == ResMode::Fixed {
            let before = self.fixed_res;
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut self.fixed_res[0]).range(16..=16384).speed(4.0));
                ui.label("×");
                ui.add(egui::DragValue::new(&mut self.fixed_res[1]).range(16..=16384).speed(4.0));
                if ui.small_button("⇄").on_hover_text("Swap width and height").clicked() {
                    self.fixed_res.swap(0, 1);
                }
                egui::ComboBox::from_id_salt("res_preset").selected_text("Presets").show_ui(ui, |ui| {
                    for (name, res) in RESOLUTION_PRESETS {
                        let text = format!("{name}  ({}×{})", res[0], res[1]);
                        if ui.selectable_label(self.fixed_res == *res, text).clicked() {
                            self.fixed_res = *res;
                        }
                    }
                });
            });
            if self.fixed_res != before {
                self.dirty = true;
            }
        } else {
            let [w, h] = self.viewport_px;
            let s = self.res_scale;
            ui.label(
                egui::RichText::new(format!("{}×{}", (w as f32 * s).round(), (h as f32 * s).round()))
                    .weak()
                    .small(),
            );
        }

        ui.separator();
        ui.heading("Render settings");
        let before = self.settings.clone();
        ui.horizontal(|ui| {
            // P / N / UV views are chosen in the framebuffer's Display menu
            ui.selectable_value(&mut self.settings.mode, RenderMode::Shaded, "Shaded");
            ui.selectable_value(&mut self.settings.mode, RenderMode::BvhHeatmap, "Tri heatmap")
                .on_hover_text("Triangles tested per camera ray");
            ui.selectable_value(&mut self.settings.mode, RenderMode::NodeHeatmap, "Node heatmap")
                .on_hover_text("BVH nodes visited per camera ray");
        });
        ui.add(egui::Slider::new(&mut self.settings.spp, 1..=256).text("Samples / pixel"));
        ui.add(egui::Slider::new(&mut self.settings.texture_cache_mb, 256..=32768).logarithmic(true).text("Texture cache (MB)"))
            .on_hover_text(
                "Memory budget for tiles of tiled EXRs, read on demand. Beyond it the\n\
                 least-recently-used tiles are evicted. Untiled images are loaded whole.",
            );
        ui.add(egui::Slider::new(&mut self.settings.texture_max_aniso, 1..=16).text("Max anisotropy"))
            .on_hover_text(
                "Texture filtering along stretched footprints (surfaces at grazing angles):\n\
                 up to this many trilinear probes along the footprint's long axis, with the\n\
                 mip level from the short axis. 1 = isotropic trilinear (faster, blurrier).",
            );
        ui.add(egui::Slider::new(&mut self.settings.texture_footprint, 0.125..=2.0).logarithmic(true).text("Texture footprint (px)"))
            .on_hover_text(
                "Width of the texture footprint at camera hits, in pixels (ray differentials).\n\
                 1 = one pixel, like production renderers. Smaller is sharper but reads finer\n\
                 mip levels, which is slower with large or UDIM textures.",
            );
        ui.add(egui::Slider::new(&mut self.settings.max_bounces, 0..=8).text("Max bounces"));
        ui.checkbox(&mut self.settings.shadows, "Shadows");
        ui.checkbox(&mut self.settings.ground, "Ground plane");
        ui.checkbox(&mut self.settings.transmissive_shadows, "Transmissive shadows").on_hover_text(
            "Shadow rays pass through glass, water and cut-outs, tinted by their transmission\n\
             (refraction ignored), like Arnold / Karma with caustics off. Clean, bright light\n\
             behind refractive surfaces (eyes, windows, liquids). Off: shadow rays stop at\n\
             every surface, and refractive caustics come only from path regularization.\n\
             Per object, primvars:rray:opaque (0 / 1) overrides this setting.",
        );
        ui.checkbox(&mut self.settings.regularize, "Path regularization").on_hover_text(
            "On: roughen near-specular lobes after a diffuse or rough bounce (PBRT-v4 §13.4.1)\n\
             for soft, slightly blurred caustics (refractive ones only from objects whose\n\
             shadows aren't transmissive, e.g. primvars:rray:opaque = 1 on solid glass).\n\
             Off (default): caustics off, smooth reflections aren't followed after a diffuse\n\
             bounce, which removes reflective caustic fireflies.",
        );
        // Working colour space: applies to colour inputs at load, so changing it
        // re-imports the stage and reloads the environment
        let ws_before = self.working_space;
        ui.horizontal(|ui| {
            ui.label("Working space");
            for cs in [rray_color::ColorSpace::LinRec709, rray_color::ColorSpace::AcesCg] {
                ui.selectable_value(&mut self.working_space, cs, cs.label());
            }
        })
        .response
        .on_hover_text("The colour space rendering happens in. Textures, material colours, lights and the HDRI are converted into it; EXRs are written in it. Changing it reloads the stage.");
        if self.working_space != ws_before {
            self.view.working = self.working_space;
            self.settings.working_space = self.working_space; // built-in colours (procedural sky)
            // Non-USD objects (demo scene, OBJ / STL) are converted in place; the stage
            // is re-imported below
            let m = rray_color::space::to_f32(&rray_color::conversion(ws_before, self.working_space));
            for o in self.objects.iter_mut().filter(|o| !self.usd_object_ids.contains(&o.id)) {
                o.material.convert_colors(&m);
            }
            self.request_rebuild(ctx);
            if let Some(u) = &self.usd {
                let (path, frame) = (u.path.clone(), self.usd_frame);
                self.load_usd(ctx, path, Some(frame));
            }
            if let Some(p) = self.env_path.clone() {
                self.load_env(ctx, p);
            }
            self.redisplay(ctx);
        }
        ui.horizontal(|ui| {
            ui.label("Sampler");
            for kind in [SamplerKind::ZSobol, SamplerKind::ZSobol4D, SamplerKind::Random] {
                ui.selectable_value(&mut self.settings.sampler, kind, kind.label());
            }
        })
        .response
        .on_hover_text("Z-Sobol: Z-ordered Owen-scrambled Sobol (Ahmed & Wonka 2020, as in pbrt-v4), 2D pairs padded independently.\nZ-Sobol 4D: the same, but each bounce's lobe choice, direction and refraction choice (and each light sample's pick and position) are one jointly stratified 4D point.\nRandom: independent samples (baseline).");
        ui.horizontal(|ui| {
            ui.label("Pixel filter");
            for f in [PixelFilter::Box, PixelFilter::Mitchell] {
                if ui.selectable_value(&mut self.settings.filter, f, f.label()).changed() {
                    self.settings.filter_width = 0.0; // the new filter's default width
                }
            }
            let mut width = if self.settings.filter_width > 0.0 {
                self.settings.filter_width
            } else {
                self.settings.filter.default_width()
            };
            if ui.add(egui::DragValue::new(&mut width).range(0.5..=8.0).speed(0.05).suffix(" px")).changed() {
                self.settings.filter_width = width;
            }
        })
        .response
        .on_hover_text(
            "Pixel reconstruction filter (applied by filter importance sampling).\n\
             Box 1 px: each sample counts for its own pixel (sharpest, most aliasing).\n\
             Mitchell 4 px: smoother edges and fine detail with slight sharpening; tiny ringing\n\
             at very high-contrast edges. Width is the full filter width in pixels.",
        );
        ui.horizontal(|ui| {
            ui.label("Bucket size");
            for b in [16u32, 32, 64, 128] {
                ui.selectable_value(&mut self.settings.bucket_size, b, b.to_string());
            }
        });
        if matches!(self.settings.mode, RenderMode::BvhHeatmap | RenderMode::NodeHeatmap) {
            ui.add(egui::Slider::new(&mut self.settings.heatmap_max, 1..=4096).logarithmic(true).text("Heatmap max"));
        }
        if self.settings != before {
            self.dirty = true;
        }

        self.lighting_ui(ui, ctx);

        ui.separator();
        ui.heading("Camera & output");
        if ui.add(egui::Slider::new(&mut self.camera.fov_deg, 5.0..=120.0).text("FOV°")).changed() {
            self.dirty = true;
        }
        if self.res_mode == ResMode::Free
            && ui.add(egui::Slider::new(&mut self.res_scale, 0.25..=2.0).text("Resolution scale")).changed()
        {
            self.dirty = true;
        }
        if ui.add(egui::Slider::new(&mut self.threads, 1..=self.max_threads).text("Threads")).changed() {
            self.pool = make_pool(self.threads);
            self.dirty = true;
        }

        ui.horizontal(|ui| {
            if ui.button("Frame all").clicked() {
                self.frame_all();
            }
            if ui.add_enabled(self.last_final.is_some(), egui::Button::new("Save image…")).clicked() {
                self.save_png();
            }
        });

    }

    pub(crate) fn lighting_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.separator();
        ui.heading("Lighting");
        ui.horizontal(|ui| {
            if ui
                .button("Load HDRI…")
                .on_hover_text("Equirectangular .exr / .hdr / .hdri (you can also drop it on the window)")
                .clicked()
            {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("HDR environment", &["exr", "hdr", "hdri", "EXR", "HDR", "HDRI"])
                    .pick_file()
                {
                    self.load_env(ctx, path);
                }
            }
            if ui.add_enabled(self.env.is_some(), egui::Button::new("Remove HDRI")).clicked() {
                self.env = None;
                self.env_texture = None;
                self.settings.sun_enabled = true;
                self.settings.env_orient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
                self.dirty = true;
            }
        });
        if self.env_loading {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("Loading environment (building IBL tables)…");
            });
        }

        let before = self.settings.clone();
        if let (Some(env), Some(tex)) = (&self.env, &self.env_texture) {
            ui.label(format!("{}  ({}×{})", env.name, env.width, env.height));
            let w = ui.available_width().min(300.0);
            ui.image((tex.id(), egui::vec2(w, w * 0.5)));
            ui.add(egui::Slider::new(&mut self.settings.env_intensity, 0.01..=20.0).logarithmic(true).text("Intensity"));
            ui.add(egui::Slider::new(&mut self.settings.env_rotation, -180.0..=180.0).text("Rotation°"));
            ui.checkbox(&mut self.settings.env_background, "Show as background");
            ui.add(egui::Slider::new(&mut self.settings.ibl_samples, 1..=16).text("Env light samples / hit"))
                .on_hover_text("Importance-sampled environment shadow rays per shading point (MIS with BSDF sampling)");
        } else {
            ui.label("No HDRI loaded: using procedural sky.");
            ui.add(egui::Slider::new(&mut self.settings.ambient, 0.0..=2.0).text("Sky intensity"));
        }

        ui.checkbox(&mut self.settings.progressive, "Progressive")
            .on_hover_text("Renders in passes of more samples (1, 2, 4, …), each in buckets from the centre");
        ui.checkbox(&mut self.settings.depth_of_field, "Depth of field")
            .on_hover_text("From the camera's fStop and focusDistance. Off: every camera a pinhole");
        ui.checkbox(&mut self.settings.default_light, "Default light").on_hover_text(
            "The sun and sky light a scene with no lights (a USD light, or a loaded HDRI \
             for the sky). Off: never, the scene is black without lights",
        );
        ui.checkbox(&mut self.settings.sun_enabled, "Sun (directional light)");
        if self.settings.sun_enabled {
            ui.add(egui::Slider::new(&mut self.settings.sun_intensity, 0.0..=20.0).text("Sun intensity"));
            ui.add(egui::Slider::new(&mut self.settings.light_azimuth, -180.0..=180.0).text("Sun azimuth°"));
            ui.add(egui::Slider::new(&mut self.settings.light_elevation, 1.0..=89.0).text("Sun elevation°"));
        }

        ui.add_space(4.0);
        ui.add(egui::Slider::new(&mut self.settings.clamp, 0.0..=100.0).text("Indirect clamp (0 = off)"))
            .on_hover_text("Firefly clamp on light arriving after at least one bounce.\nDirect lighting and highlights are never clamped.");

        if self.settings != before {
            self.dirty = true;
        }

        // Viewer: display transform only, applied to the linear image (no re-render)
        ui.separator();
        ui.heading("Viewer");
        let (name_before, exposure_before) = (self.view.view.name.clone(), self.view.exposure);
        egui::ComboBox::from_label("View")
            .selected_text(self.view.view.name.clone())
            .show_ui(ui, |ui| {
                for v in &self.views.views {
                    if ui.selectable_label(v.name == self.view.view.name, v.name.as_str()).clicked() {
                        self.view.view = v.clone();
                    }
                }
            })
            .response
            .on_hover_text("Display view: sRGB (no tone mapping), Raw, or an ACES view baked from OCIO (tools/bake_aces_luts.py)");
        ui.add(egui::Slider::new(&mut self.view.exposure, -6.0..=6.0).text("Exposure (EV)"));
        if self.views.views.len() <= 2 {
            ui.small("No ACES views found: bake them with tools/bake_aces_luts.py");
        }
        if self.view.view.name != name_before || self.view.exposure != exposure_before {
            if let Some(Err(e)) = self.view.view.lut() {
                self.status = format!("View \"{}\": {e} (showing sRGB)", self.view.view.name);
            }
            self.redisplay(ctx);
        }
    }
}

/// OpenPBR parameter editor, grouped like the spec's parameter reference.
pub(crate) fn material_editor(ui: &mut egui::Ui, m: &mut Material, network: Option<&ShadingNetwork>) {
    if let Some(net) = network {
        ui.label(egui::RichText::new("Texture bindings (override the values below):").weak().small());
        for line in net.describe() {
            ui.label(egui::RichText::new(format!("  {line}")).monospace().small());
        }
    }
    let slider = |ui: &mut egui::Ui, v: &mut f32, range: std::ops::RangeInclusive<f32>, label: &str| {
        ui.add(egui::Slider::new(v, range).text(label));
    };
    let color = |ui: &mut egui::Ui, c: &mut [f32; 3], label: &str| {
        ui.horizontal(|ui| {
            ui.color_edit_button_rgb(c);
            ui.label(label);
        });
    };

    egui::ComboBox::from_id_salt("openpbr_preset")
        .selected_text("Preset…")
        .show_ui(ui, |ui| {
            for (name, preset) in shading::material::presets() {
                if ui.selectable_label(false, name).clicked() {
                    *m = preset;
                }
            }
        });

    egui::CollapsingHeader::new("Base").default_open(true).show(ui, |ui| {
        slider(ui, &mut m.base_weight, 0.0..=1.0, "Weight");
        color(ui, &mut m.base_color, "Color");
        slider(ui, &mut m.base_metalness, 0.0..=1.0, "Metalness");
        slider(ui, &mut m.base_diffuse_roughness, 0.0..=1.0, "Diffuse roughness");
    });
    egui::CollapsingHeader::new("Specular").default_open(true).show(ui, |ui| {
        slider(ui, &mut m.specular_weight, 0.0..=2.0, "Weight");
        color(ui, &mut m.specular_color, "Color / metal edge tint");
        slider(ui, &mut m.specular_roughness, 0.0..=1.0, "Roughness");
        slider(ui, &mut m.specular_roughness_anisotropy, 0.0..=1.0, "Anisotropy");
        slider(ui, &mut m.specular_ior, 1.0..=3.0, "IOR");
    });
    egui::CollapsingHeader::new("Transmission").show(ui, |ui| {
        slider(ui, &mut m.transmission_weight, 0.0..=1.0, "Weight");
        color(ui, &mut m.transmission_color, "Color");
        ui.add(egui::Slider::new(&mut m.transmission_depth, 0.0..=10.0).logarithmic(true).text("Depth"));
        slider(ui, &mut m.transmission_dispersion_scale, 0.0..=1.0, "Dispersion scale");
        slider(ui, &mut m.transmission_dispersion_abbe_number, 9.0..=91.0, "Abbe number");
    });
    egui::CollapsingHeader::new("Subsurface").show(ui, |ui| {
        slider(ui, &mut m.subsurface_weight, 0.0..=1.0, "Weight");
        color(ui, &mut m.subsurface_color, "Color");
        ui.label(egui::RichText::new("Rendered as diffuse for now (no volumetric random walk)").weak().small());
    });
    egui::CollapsingHeader::new("Coat").show(ui, |ui| {
        slider(ui, &mut m.coat_weight, 0.0..=1.0, "Weight");
        color(ui, &mut m.coat_color, "Color");
        slider(ui, &mut m.coat_roughness, 0.0..=1.0, "Roughness");
        slider(ui, &mut m.coat_roughness_anisotropy, 0.0..=1.0, "Anisotropy");
        slider(ui, &mut m.coat_ior, 1.0..=3.0, "IOR");
        slider(ui, &mut m.coat_darkening, 0.0..=1.0, "Darkening");
    });
    egui::CollapsingHeader::new("Fuzz").show(ui, |ui| {
        slider(ui, &mut m.fuzz_weight, 0.0..=1.0, "Weight");
        color(ui, &mut m.fuzz_color, "Color");
        slider(ui, &mut m.fuzz_roughness, 0.0..=1.0, "Roughness");
    });
    egui::CollapsingHeader::new("Thin film").show(ui, |ui| {
        slider(ui, &mut m.thin_film_weight, 0.0..=1.0, "Weight");
        slider(ui, &mut m.thin_film_thickness, 0.0..=2.0, "Thickness (µm)");
        slider(ui, &mut m.thin_film_ior, 1.0..=3.0, "IOR");
    });
    egui::CollapsingHeader::new("Emission").show(ui, |ui| {
        ui.add(egui::Slider::new(&mut m.emission_luminance, 0.0..=1000.0).logarithmic(true).text("Luminance"));
        color(ui, &mut m.emission_color, "Color");
    });
    egui::CollapsingHeader::new("Geometry").show(ui, |ui| {
        slider(ui, &mut m.geometry_opacity, 0.0..=1.0, "Opacity");
        ui.checkbox(&mut m.geometry_thin_walled, "Thin walled");
    });
}
