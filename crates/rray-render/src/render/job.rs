//! What a render needs (job) and what it produces (output).

use std::sync::Arc;
use std::time::Duration;

use crate::camera::View;
use crate::film::ProgressImage;
use crate::geom::Scene;
use crate::lights::environment::Environment;
use crate::lights::LightSet;
use crate::shading::network::ShadingNetwork;
use crate::shading::Material;

use super::RenderSettings;

pub struct RenderJob {
    pub generation: u64,
    pub width: usize,
    pub height: usize,
    pub view: View,
    /// The camera at shutter close, when it moves (motion blur); `view` is at open
    pub view_close: Option<View>,
    pub settings: RenderSettings,
    pub materials: Vec<Material>,
    /// Per material slot: optional texture/node network
    pub networks: Vec<Option<Arc<ShadingNetwork>>>,
    pub scene: Arc<Scene>,
    pub env: Option<Arc<Environment>>,
    pub lights: Arc<LightSet>,
    /// Low-resolution interaction preview
    pub preview: bool,
    /// Use the fast viewport integrator instead of the path tracer
    pub fast: bool,
    /// Render in spiral buckets into this shared image (None = scanlines)
    pub buckets: Option<Arc<ProgressImage>>,
    /// With `buckets`: render the whole frame in passes of more samples each
    /// instead, the image in `buckets` resolved after each pass
    pub progressive: bool,
}

pub struct RenderOutput {
    pub generation: u64,
    pub width: usize,
    pub height: usize,
    /// Linear, scene-referred RGBA (alpha = camera-ray coverage)
    pub linear: Vec<f32>,
    /// Diagnostic (non-radiance) image: display without the view transform
    pub raw: bool,
    pub elapsed: Duration,
    pub rays: u64,
    pub counters: RayCounters,
    pub preview: bool,
    pub fast: bool,
    /// The AOVs asked for (`RenderSettings::aovs`), in that order
    pub aovs: Vec<crate::film::AovImage>,
}

/// What one render traced (Phase 0 instrumentation).
#[derive(Clone, Copy, Debug, Default)]
pub struct RayCounters {
    pub camera: u64,
    /// Closest-hit rays after the camera ray (bounces, pass-throughs)
    pub bounce: u64,
    pub shadow: u64,
    pub nodes: u64,
    pub tri_tests: u64,
    pub instance_entries: u64,
    /// Subsurface walks that left an open mesh (shaded as diffuse there): a
    /// warning for the log
    pub sss_lost: u64,
}

impl RayCounters {
    pub fn total(&self) -> u64 {
        self.camera + self.bounce + self.shadow
    }
}
