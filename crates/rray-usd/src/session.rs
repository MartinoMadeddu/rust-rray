//! Headless render session: load a USD stage, resolve its textures, build the
//! scene and render frames, with no UI involved. Used by `rray`.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use rray_render::lights::environment::{self as envmap, Environment};
use rray_render::lights::LightSet;
use rray_render::camera::View;
use rray_render::film::ProgressImage;
use rray_render::render::{self, RenderJob, RenderOutput, RenderSettings};
use rray_render::geom::{InstancingInput, Scene};
use rray_render::shading::network::ShadingNetwork;
use rray_render::shading::Material;
use rray_render::texturing::{self, TextureKey};
use crate::{DomeInfo, UsdCamera, UsdOptions, UsdRenderSettings, UsdStats};

#[derive(Clone, Debug)]
pub struct SessionOptions {
    /// USD time code (None = stage start time)
    pub time: Option<f64>,
    /// Import memory guard (0 = unlimited)
    pub max_triangles: usize,
    /// Cap on per-mesh subdivision levels (0 = never subdivide)
    pub subdiv_max_level: u32,
    pub dome_pole: crate::DomePole,
    /// Import BasisCurves
    pub import_curves: bool,
    /// Use a DomeLight as the environment
    pub use_dome: bool,
    /// Releasing the USD stage and import data after loading
    pub release: crate::StageRelease,
    /// Motion-blur shutter (offsets from the frame); `None` = the render camera's
    pub shutter: Option<(f64, f64)>,
    /// The camera that will render (prim path), for reading its shutter
    pub camera: Option<String>,
    /// Working colour space (colour inputs, the HDRI and the output are in it)
    pub working_space: rray_color::ColorSpace,
    /// Curve / points primvars to capture (see `UsdOptions::curve_primvars`)
    pub curve_primvars: Option<String>,
    /// Interactive: keep the scene so edits apply in memory ([`Session::apply`])
    pub live: bool,
    /// The view meshes are diced from when no Dicing Camera is named (see
    /// [`crate::DicingView`]): a viewer's, not a camera in the stage
    pub dicing_view: Option<crate::DicingView>,
}

impl Default for SessionOptions {
    fn default() -> Self {
        Self {
            time: None,
            max_triangles: 0,
            subdiv_max_level: 3,
            dome_pole: crate::DomePole::Auto,
            import_curves: true,
            use_dome: true,
            release: crate::StageRelease::Background,
            shutter: None,
            camera: None,
            working_space: rray_color::ColorSpace::AcesCg,
            live: false,
            dicing_view: None,
            curve_primvars: Some(crate::to_scene::CURVE_PRIMVAR_PREFIX.to_string()),
        }
    }
}

/// Everything needed to render a loaded stage.
pub struct Session {
    pub scene: Arc<Scene>,
    /// Material slots: one per scene object, then the USD material table
    pub materials: Vec<Material>,
    pub networks: Vec<Option<Arc<ShadingNetwork>>>,
    pub env: Option<Arc<Environment>>,
    pub lights: Arc<LightSet>,
    pub cameras: Vec<UsdCamera>,
    pub render_settings: Option<UsdRenderSettings>,
    /// The shutter the scene was translated with (offsets from the frame)
    pub shutter: (f64, f64),
    /// The working colour space the scene was loaded in
    pub working_space: rray_color::ColorSpace,
    pub dome: Option<DomeInfo>,
    pub stats: UsdStats,
    pub warnings: Vec<String>,
    pub time: Option<f64>,
    pub load_time: Duration,
    /// Kept for live edits (`SessionOptions::live`)
    pub(crate) live: Option<crate::live::Live>,
}

impl Session {
    pub fn load_usd(path: &Path, opts: &SessionOptions, log: &mut dyn FnMut(&str)) -> Result<Session, String> {
        let t0 = Instant::now();
        render::warm_up();
        // Textures convert to this session's working space, through the
        // OCIO config (`rray_color::config`)
        rray_color::config::set_working(opts.working_space);
        let mut imp = crate::load(path, UsdOptions { time: opts.time, load_textures: false, max_triangles: opts.max_triangles, subdiv_max_level: opts.subdiv_max_level, dome_pole: opts.dome_pole, import_curves: opts.import_curves, release: opts.release, shutter: opts.shutter, camera: opts.camera.clone(), working_space: opts.working_space, curve_primvars: opts.curve_primvars.clone(), keep_scene: opts.live, dicing_view: opts.dicing_view })?;
        log(&format!(
            "Stage: {} prims · {} triangles ({} stored) · {} materials · {} lights · {} cameras",
            imp.nodes.len().saturating_sub(1),
            imp.stats.triangles,
            imp.stats.unique_triangles,
            imp.materials.len(),
            imp.lights.len(),
            imp.cameras.len()
        ));
        // Volumes: their grids
        for v in &imp.volumes {
            let grids: Vec<String> = v
                .grids
                .iter()
                .map(|g| {
                    let n = if g.grid == g.field { g.field.clone() } else { format!("{} ({})", g.field, g.grid) };
                    format!("{n} {} {:.3}", g.value_type, g.voxel_size[0])
                })
                .collect();
            let size = v.bounds.map_or(String::new(), |(a, b)| format!(" · {:.2} × {:.2} × {:.2}", b[0] - a[0], b[1] - a[1], b[2] - a[2]));
            log(&format!("Volume {}: {}{size}", v.path, grids.join(", ")));
        }
        let t_import = t0.elapsed();
        let mut warnings = std::mem::take(&mut imp.warnings);

        // Textures: everything the networks reference, once each, in parallel
        let t_tex0 = Instant::now();
        let mut textures = HashMap::new();
        let networks = resolve_textures(std::mem::take(&mut imp.networks), &mut textures, &mut warnings, log);
        let t_tex = t_tex0.elapsed();
        let t_setup0 = Instant::now();

        // Objects (local-space prims placed by their transform), then the USD material table
        let mut objects = Vec::with_capacity(imp.chunks.len());
        let mut materials = Vec::with_capacity(imp.chunks.len() + imp.materials.len());
        let mut slot_networks = Vec::with_capacity(materials.capacity());
        // Motion blur: moving objects (by id) and instances (by index)
        let mut motion = rray_render::geom::SceneMotion::default();
        let object_materials: Vec<usize> = if opts.live { imp.chunks.iter().map(|c| c.material).collect() } else { Vec::new() };
        let chunk_paths: Vec<String> = if opts.live { imp.chunks.iter().map(|c| imp.nodes.get(c.node).map_or(String::new(), |n| n.path.clone())).collect() } else { Vec::new() };
        for (i, c) in imp.chunks.into_iter().enumerate() {
            materials.push(imp.materials[c.material].1);
            slot_networks.push(networks[c.material].clone());
            if let Some(k) = &c.motion {
                motion.objects.insert(i as u32, (**k).clone());
            }
            objects.push((i as u32, c.blas, c.xform));
        }
        for (n, k) in &imp.instance_motion {
            motion.instances.insert(*n, (**k).clone());
        }
        materials.extend(imp.materials.iter().map(|(_, m)| *m));
        slot_networks.extend(networks.iter().cloned());

        // Material maps: one per distinct content, not one per instance (headless
        // renders don't need per-instance visibility, which is what bindings carry
        // their own maps for in the GUI)
        // With light links, a map's parts also keep their link groups: maps
        // the same in materials but not in links stay apart
        let links = std::mem::take(&mut imp.links);
        let mut link_maps: Vec<Vec<u16>> = Vec::new();
        let instancing = (!imp.instances.is_empty()).then(|| {
            let mut index: HashMap<(&[u32], &[u16]), u32> = HashMap::new();
            let mut maps: Vec<Vec<u32>> = Vec::new();
            let remap: Vec<u32> = imp
                .bindings
                .iter()
                .enumerate()
                .map(|(bi, b)| {
                    let l = links.bindings.get(bi).map_or(&[][..], |v| v.as_slice());
                    *index.entry((b.materials.as_slice(), l)).or_insert_with(|| {
                        maps.push(b.materials.clone());
                        link_maps.push(l.to_vec());
                        (maps.len() - 1) as u32
                    })
                })
                .collect();
            let mut instances = imp.instances;
            for inst in instances.iter_mut() {
                inst.map = remap.get(inst.map as usize).copied().unwrap_or(inst.map);
            }
            log(&format!("Instancing: {} instances, {} distinct material maps", instances.len(), maps.len()));
            InstancingInput { blas: imp.prototypes, instances: Arc::new(instances), maps }
        });
        let t_setup = t_setup0.elapsed();
        let moving = (motion.objects.len(), motion.instances.len());
        let n_objects = objects.len();
        // Live: what rebuilding the top level needs, kept (the BLASes are shared)
        let kept_build = opts.live.then(|| (objects.clone(), instancing.clone(), motion.clone(), link_maps.clone()));
        let mut scene = if moving == (0, 0) { Scene::build(objects, instancing) } else { Scene::build_motion(objects, instancing, Some(&motion)) };
        if !links.is_empty() {
            let mut objects = links.objects.clone();
            objects.resize(n_objects, 0);
            scene = scene.with_links(objects, link_maps, links.groups.clone());
            log(&format!("Light linking: {} link groups", links.groups.len() - 1));
        }
        // Volumes: each one's density grid read, in parallel
        if !imp.volumes.is_empty() {
            let t_vol = Instant::now();
            let read: Vec<_> = { use rayon::prelude::*; imp.volumes.par_iter().map(crate::volumes::medium).collect() };
            let mut media = vec![];
            for (v, m) in imp.volumes.iter().zip(read) {
                match m {
                    Ok((m, notes)) => {
                        log(&format!("Volume {}: {} blocks of 8³ voxels ({:.1} MB)", v.path, m.grid.block_count(), m.grid.block_count() as f64 * 2048.0 / 1e6));
                        warnings.extend(notes.into_iter().map(|n| format!("volume {}: {n}", v.path)));
                        media.push(Arc::new(m));
                    }
                    Err(e) => warnings.push(format!("volume {}: {e}", v.path)),
                }
            }
            log(&format!("Volumes read in {:.0} ms", t_vol.elapsed().as_secs_f64() * 1000.0));
            scene.media = Arc::new(media);
        }
        let scene = Arc::new(scene);
        if moving != (0, 0) {
            log(&format!("Motion blur: {} moving object(s), {} moving instance(s)", moving.0, moving.1));
        }
        log(&format!("Scene: {} BVH nodes, built in {:.0} ms", scene.node_count, scene.build_time.as_secs_f64() * 1000.0));

        // DomeLight → environment (texture, or its constant color)
        let t_env0 = Instant::now();
        let env = match (&imp.dome, opts.use_dome) {
            (Some(d), true) => match &d.texture {
                Some(tex) => match envmap::load_colour(tex, d.color, d.texture_colour.as_deref().unwrap_or(""), opts.working_space) {
                    Ok((e, note)) => {
                        if let Some(n) = note {
                            warnings.push(format!("DomeLight texture: {n}"));
                        }
                        Some(Arc::new(e))
                    }
                    Err(e) => {
                        warnings.push(format!("DomeLight texture: {e}"));
                        None
                    }
                },
                None => Environment::from_pixels("DomeLight (constant)".into(), 16, 8, vec![d.color; 16 * 8]).ok().map(Arc::new),
            },
            _ => None,
        };

        let live = match (kept_build, imp.kept.take()) {
            (Some((objects, instancing, motion, link_maps)), Some(kept)) => Some(crate::live::Live::new(
                kept,
                imp.time.unwrap_or(0.0),
                objects,
                chunk_paths,
                instancing,
                motion,
                links.clone(),
                link_maps,
                imp.lights.clone(),
                std::mem::take(&mut imp.live_meshes),
                crate::live::Materials {
                    keys: std::mem::take(&mut imp.material_keys),
                    objects: object_materials,
                    textures,
                    layer: path.to_path_buf(),
                    working_space: opts.working_space,
                },
            )),
            _ => None,
        };
        let mut lights = LightSet::new(&imp.lights);
        if let Some(l) = Arc::get_mut(&mut lights) {
            l.env_light_link = links.dome_light;
            l.env_shadow_link = links.dome_shadow;
            l.env_group = l.group(&links.dome_group);
        }
        let t_env = t_env0.elapsed();
        // The import's leftovers (hierarchy tree with paths, per-instance bindings,
        // names): kept or freed in the background, like the stage
        let t_free0 = Instant::now();
        let leftovers = (
            std::mem::take(&mut imp.nodes),
            std::mem::take(&mut imp.bindings),
            std::mem::take(&mut imp.prototype_names),
            std::mem::take(&mut imp.lights),
        );
        match opts.release {
            crate::StageRelease::Keep => std::mem::forget(leftovers),
            crate::StageRelease::Background => {
                std::thread::spawn(move || drop(leftovers));
            }
        }
        let t_free = t_free0.elapsed();
        let s = |d: Duration| d.as_secs_f64();
        log(&format!(
            "Load breakdown: import {:.2} s · textures {:.2} s · objects & material maps {:.2} s · scene build {:.2} s · \
             lights & environment {:.2} s · freeing import data {:.2} s · total {:.2} s",
            s(t_import),
            s(t_tex),
            s(t_setup),
            s(scene.build_time),
            s(t_env),
            s(t_free),
            s(t0.elapsed())
        ));

        Ok(Session {
            scene,
            materials,
            networks: slot_networks,
            env,
            lights,
            cameras: imp.cameras,
            render_settings: imp.render_settings,
            shutter: imp.shutter,
            working_space: opts.working_space,
            dome: imp.dome,
            stats: imp.stats,
            warnings,
            time: imp.time,
            load_time: t0.elapsed(),
            live,
        })
    }

    /// Pick a camera: exact path, else a path ending in `name`, else the
    /// RenderSettings camera, else the first camera on the stage.
    pub fn camera(&self, name: Option<&str>) -> Option<&UsdCamera> {
        if let Some(n) = name {
            return self.cameras.iter().find(|c| c.name == n).or_else(|| self.cameras.iter().find(|c| c.name.ends_with(n)));
        }
        let from_settings = self.render_settings.as_ref().and_then(|s| s.camera.as_deref());
        from_settings.and_then(|p| self.cameras.iter().find(|c| c.name == p)).or_else(|| self.cameras.first())
    }

    /// Render settings adjusted to the stage (its own lights replace the default sun,
    /// the DomeLight drives the environment, no helper ground plane, textures on).
    pub fn settings_for(&self, mut s: RenderSettings) -> RenderSettings {
        if !self.lights.is_empty() || self.dome.is_some() {
            s.sun_enabled = false;
        }
        if let Some(d) = &self.dome {
            s.env_intensity = d.intensity.max(0.0);
            s.env_orient = d.orientation;
            s.env_rotation = 0.0;
        }
        s.ground = false;
        s.textures = true;
        s
    }

    /// Render one frame (full quality, spiral buckets) on `threads` threads
    /// (None = all). `on_progress` gets the completed fraction about twice a second.
    /// Render a frame. `view_close`: the camera at shutter close when it moves (motion
    /// blur, with `settings.motion_blur`); `view` is then at shutter open.
    pub fn render(
        &self,
        view: View,
        view_close: Option<View>,
        width: usize,
        height: usize,
        settings: &RenderSettings,
        threads: Option<usize>,
        on_progress: &mut dyn FnMut(f32),
    ) -> Result<RenderOutput, String> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads.unwrap_or(0)).build().map_err(|e| e.to_string())?;
        let raw = settings.mode != render::RenderMode::Shaded;
        let buckets = Arc::new(ProgressImage::new(width, height, settings.bucket_size as usize, None, pool.current_num_threads(), raw).ordered(settings.bucket_order));
        let total = buckets.order.len().max(1);
        let job = RenderJob {
            generation: 1,
            width,
            height,
            view,
            view_close,
            settings: settings.clone(),
            materials: self.materials.clone(),
            networks: self.networks.clone(),
            scene: self.scene.clone(),
            env: self.env.clone(),
            lights: self.lights.clone(),
            preview: false,
            fast: false,
            buckets: Some(buckets),
            progressive: false,
        };
        let generation = AtomicU64::new(1);
        let progress = AtomicUsize::new(0);
        let (pool, generation, progress) = (&pool, &generation, &progress);
        std::thread::scope(|scope| {
            let worker = scope.spawn(move || pool.install(|| render::render(job, generation, progress)));
            while !worker.is_finished() {
                std::thread::sleep(Duration::from_millis(500));
                on_progress(progress.load(Ordering::Relaxed) as f32 / total as f32);
            }
            worker.join().map_err(|_| "render thread panicked".to_string())?.ok_or_else(|| "render cancelled".to_string())
        })
    }
}

/// Load every texture referenced by the networks and attach them.
/// `networks` with their textures, loaded once each, in parallel; `loaded`
/// holds what is already loaded and gets what is loaded now (live edits keep it).
pub(crate) fn resolve_textures(
    networks: Vec<Option<Arc<ShadingNetwork>>>,
    loaded: &mut HashMap<TextureKey, Arc<rray_render::texturing::Texture>>,
    warnings: &mut Vec<String>,
    log: &mut dyn FnMut(&str),
) -> Vec<Option<Arc<ShadingNetwork>>> {
    let mut seen = HashSet::new();
    let mut keys: Vec<TextureKey> = Vec::new();
    let mut any = false;
    for net in networks.iter().flatten() {
        for k in net.texture_keys() {
            any = true;
            if !loaded.contains_key(&k) && seen.insert(k.clone()) {
                keys.push(k);
            }
        }
    }
    if !any {
        return networks;
    }
    if !keys.is_empty() {
        let t0 = Instant::now();
        let results = texturing::load_all(&keys);
        let mut bytes = 0usize;
        let n = keys.len();
        for (k, r) in keys.into_iter().zip(results) {
            match r {
                Ok(t) => {
                    bytes += t.bytes();
                    loaded.insert(k, t);
                }
                Err(e) => warnings.push(format!("Texture: {e}")),
            }
        }
        log(&format!("Textures: {n} loaded ({:.0} MB) in {:.0} ms", bytes as f64 / 1048576.0, t0.elapsed().as_secs_f64() * 1000.0));
    }
    networks
        .into_iter()
        .map(|n| {
            n.map(|net| {
                if net.texture_keys().is_empty() {
                    net
                } else {
                    let mut copy = (*net).clone();
                    copy.resolve_textures(|k| loaded.get(k).cloned());
                    Arc::new(copy)
                }
            })
        })
        .collect()
}
