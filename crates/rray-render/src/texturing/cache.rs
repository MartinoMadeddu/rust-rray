//! De-duplicated, parallel texture loading.

use std::sync::Arc;

use rayon::prelude::*;

use super::Texture;

/// A texture request: the same file can be needed both as color (sRGB-decoded)
/// and as data (raw), so the color-space decision is part of the key.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TextureKey {
    pub path: String,
    pub srgb: bool,
}

/// Load every requested texture in parallel. Results are in request order.
pub fn load_all(keys: &[TextureKey]) -> Vec<Result<Arc<Texture>, String>> {
    keys.par_iter().map(|k| Texture::load(&k.path, k.srgb).map(Arc::new)).collect()
}
