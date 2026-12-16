//! Render settings.

use crate::film::PixelFilter;
use crate::sampling::SamplerKind;

// ---------------------------------------------------------------------------
// Settings / job / output
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderMode {
    /// The beauty render
    Shaded,
    /// Diagnostic views of the closest hit (no materials): world position P,
    /// shading normal N (before normal maps) as N·½ + ½, and (u, v, 0)
    Position,
    Normals,
    Uv,
    /// The named primvar [`RenderSettings::display_primvar`] (black where absent)
    Primvar,
    /// Colors each pixel by how many primitives its camera ray tested
    BvhHeatmap,
    /// Colors each pixel by how many BVH nodes its camera ray visited
    NodeHeatmap,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RenderSettings {
    pub mode: RenderMode,
    pub spp: u32,
    pub max_bounces: u32,
    /// Bounces off hair (curves), counted apart from `max_bounces`
    /// (`rray:hairBounces`)
    pub hair_bounces: u32,
    /// Scattering events in volumes a path may have past the first, counted
    /// apart (`rray:volumeDepth`, Arnold's `GI_volume_depth`): 0, volumes
    /// lit directly only (single scattering)
    pub volume_depth: u32,
    /// Hair lobes widened after the first bounce (`rray:softHair`): far
    /// fewer fireflies in grooms, the camera's view of the hair as sharp
    pub soft_hair: bool,
    /// Hair seen averaged across each fibre (`rray:farHair`): for strands
    /// narrower than a pixel, far less noise; off for close-ups of thick
    /// strands, where where a ray lands across one shows
    pub far_hair: bool,
    /// Adaptive sampling (`rray:adaptive`): a pixel stops once the standard
    /// error of its luminance is under `adaptive_threshold` of its
    /// brightness, after `adaptive_min` samples; `spp` is the most
    pub adaptive: bool,
    pub adaptive_threshold: f32,
    pub adaptive_min: u32,
    /// Motion blur: each camera path gets a time within the shutter (camera and,
    /// later, objects move during it). Off = an instant, bit-identical to before
    pub motion_blur: bool,
    /// The user's switch: motion blur off even when the shutter is open
    /// (`rray:motionBlur`; `motion_blur` is whether the scene has it)
    pub allow_motion_blur: bool,
    /// Depth of field from the camera's lens (off: every camera a pinhole)
    pub depth_of_field: bool,
    /// Interactive final renders in passes of more samples (1, 2, 4, …), each
    /// pass in spiral buckets, instead of each bucket at full samples. Read
    /// by interactive callers (the GUI, XMS | Imago); `rray` writes a file
    pub progressive: bool,
    /// The working colour space the scene's colours are in (built-in colours such as
    /// the procedural sky are converted into it)
    pub working_space: rray_color::ColorSpace,
    pub shadows: bool,
    pub ground: bool,

    // Sun (directional light)
    pub sun_enabled: bool,
    pub sun_intensity: f32,
    pub light_azimuth: f32,
    pub light_elevation: f32,
    /// Procedural-sky ambient (only used without an HDRI)
    pub ambient: f32,
    /// Default light: the sun and procedural sky above light a scene with no
    /// lights and no environment map. A scene with any light never gets them,
    /// as default ("headlight") lighting in other renderers. Off = never
    pub default_light: bool,

    // Environment / IBL
    pub env_intensity: f32,
    /// Extra rotation of the environment around +Y (degrees), on top of `env_orient`
    pub env_rotation: f32,
    /// Environment orientation: row-major 3×3 rotation, environment → world
    /// (a DomeLight's transform; identity for manually loaded maps)
    pub env_orient: [f32; 9],
    pub env_background: bool,
    /// Environment light samples per shading point (next-event estimation)
    pub ibl_samples: u32,

    /// Evaluate texture / node networks (off = constant material values only).
    /// The app sets this per job: viewport toggle in Viewport mode, always on in Render.
    pub textures: bool,

    // Viewport (fast integrator)
    /// Cast one shadow ray per light in the viewport
    pub viewport_shadows: bool,
    /// Samples per pixel for the settled viewport image
    pub viewport_spp: u32,

    // USD lights
    pub usd_lights: bool,
    /// Light samples per shading point (each picks a light through the light BVH)
    pub light_samples: u32,
    /// Area lights visible to camera rays (always visible in reflections)
    pub lights_camera_visible: bool,
    pub usd_light_scale: f32,

    // Film (render-side; the display transform lives in `display::ViewTransform`)
    /// Firefly clamp on *indirect* light (0 = off): contributions arriving after at
    /// least one bounce are limited to this value, direct lighting is untouched
    /// Pixel reconstruction filter and its width in pixels (0 = the filter's default)
    pub filter: PixelFilter,
    pub filter_width: f32,
    /// Width of a texture footprint at camera hits, in pixels (ray differentials).
    /// 1 = one pixel, as production renderers use; smaller is sharper but reads
    /// finer mip levels (slower with large textures)
    pub texture_footprint: f32,
    /// Memory budget of the texture tile cache (MB); least-recently-used tiles of
    /// tiled EXRs are evicted beyond it
    pub texture_cache_mb: usize,
    /// Maximum texture anisotropy: trilinear probes along the footprint's long
    /// axis (1 = isotropic trilinear)
    pub texture_max_aniso: u32,
    /// Primvar shown by the Primvar display mode
    pub display_primvar: String,
    /// AOVs to render beside the beauty (Shaded mode, path tracer only); none:
    /// the beauty alone, as fast as before
    pub aovs: Vec<crate::film::Aov>,
    /// Light path expression AOVs: (name, expression), up to
    /// [`crate::film::lpe::MAX`]
    pub lpes: Vec<(String, String)>,
    pub clamp: f32,
    /// Path regularization: roughen near-specular lobes after a non-specular bounce
    /// (soft, slightly blurred caustics from objects whose shadows aren't
    /// transmissive; off by default)
    pub regularize: bool,
    /// Subsurface by random walk (off: a diffuse lobe of its colour, faster)
    pub subsurface_walk: bool,
    /// The walk guided (Dwivedi, as Cycles'): some steps turned towards the
    /// way out, the result the same, visibly cleaner on skin. On; off only to
    /// compare
    pub subsurface_guiding: bool,
    /// Transmissive shadows: shadow rays pass through refractive and cut-out
    /// surfaces, tinted by their transmission × (1 − Fresnel) and opacity, without
    /// bending ("caustics off" in production renderers); light reached by
    /// refracting through them after a diffuse / rough bounce isn't added again.
    /// Off = shadow rays stop at any surface (refractive caustics only via path
    /// regularization).
    pub transmissive_shadows: bool,
    /// The previous Russian roulette (survival = max throughput clamped to
    /// [0.05, 0.95] from depth 3) instead of PBRT-v4's (for comparisons)
    pub legacy_roulette: bool,

    pub heatmap_max: u32,
    /// Sample generator
    pub sampler: SamplerKind,
    /// Bucket size in pixels (final renders)
    pub bucket_size: u32,
    /// Threads to render on (`rray:threads`): 0 every core, N that many (at
    /// most every core), -N every core but N. Applications build their pool
    /// with `thread_count`.
    pub threads: i32,
    /// The order buckets render in
    pub bucket_order: BucketOrder,
}

/// The order buckets render in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BucketOrder {
    /// A square spiral from the centre
    #[default]
    Spiral,
    /// Shuffled: a cut-short pass is spread over the whole frame
    Random,
}

impl RenderSettings {
    /// The threads `threads` asks for on this machine: 0 every core, N that
    /// many (at most every core), -N every core but N (at least one).
    pub fn thread_count(&self) -> usize {
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        match self.threads {
            0 => cores,
            n if n > 0 => (n as usize).min(cores),
            n => cores.saturating_sub(n.unsigned_abs() as usize).max(1),
        }
    }
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            mode: RenderMode::Shaded,
            spp: 16,
            max_bounces: 4,
            hair_bounces: 10,
            volume_depth: 0,
            soft_hair: true,
            far_hair: true,
            adaptive: true,
            adaptive_threshold: 0.02,
            adaptive_min: 12,
            motion_blur: false,
            allow_motion_blur: true,
            depth_of_field: true,
            progressive: true,
            working_space: rray_color::ColorSpace::AcesCg,
            shadows: true,
            ground: true,
            sun_enabled: true,
            sun_intensity: 3.0,
            light_azimuth: 35.0,
            light_elevation: 50.0,
            ambient: 0.35,
            default_light: true,
            env_intensity: 1.0,
            env_rotation: 0.0,
            env_orient: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            env_background: true,
            ibl_samples: 1,
            textures: false,
            viewport_shadows: true,
            viewport_spp: 1,
            usd_lights: true,
            light_samples: 1,
            lights_camera_visible: false,
            usd_light_scale: 1.0,
            filter: PixelFilter::Box,
            filter_width: 0.0,
            texture_footprint: 1.0,
            texture_cache_mb: 2048,
            texture_max_aniso: 8,
            display_primvar: String::new(),
            aovs: Vec::new(),
            lpes: Vec::new(),
            clamp: 20.0,
            regularize: false,
            subsurface_walk: true,
            subsurface_guiding: true,
            legacy_roulette: false,
            transmissive_shadows: true,
            heatmap_max: 64,
            sampler: SamplerKind::ZSobol4D,
            bucket_size: 32,
            threads: 0,
            bucket_order: BucketOrder::Spiral,
        }
    }
}
