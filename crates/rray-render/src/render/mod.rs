//! Rendering: settings, jobs and the driver that runs them (scanlines for
//! interaction previews, spiral buckets for everything else).

mod driver;
mod job;
mod settings;

pub use driver::{pass_targets, render, warm_up};
pub use job::{RayCounters, RenderJob, RenderOutput};
pub use settings::{BucketOrder, RenderMode, RenderSettings};
