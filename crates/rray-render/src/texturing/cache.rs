//! De-duplicated, parallel texture loading.

use std::sync::Arc;

use rayon::prelude::*;

use super::Texture;

/// A texture request: the same file can be needed both as colour (in its
/// colour space) and as data (raw), so the colour space is part of the key.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TextureKey {
    pub path: String,
    /// As `TextureSlot::colour`
    pub colour: String,
}

/// Load every requested texture in parallel. Results are in request order.
pub fn load_all(keys: &[TextureKey]) -> Vec<Result<Arc<Texture>, String>> {
    keys.par_iter().map(|k| Texture::load(&k.path, &k.colour).map(Arc::new)).collect()
}
