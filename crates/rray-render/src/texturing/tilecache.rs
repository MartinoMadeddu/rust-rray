//! Texture tile cache (after OpenImageIO's ImageCache, which Arnold uses).
//!
//! * Tiles of tiled files are read on first use and kept in memory up to a
//!   budget ([`set_budget_mb`]); beyond it, least-recently-used tiles are evicted
//!   with the "clock" (second-chance) approximation, cheap under many threads.
//! * The map is split into shards, each behind its own lock, so threads rarely
//!   contend. A tile several threads miss at once is read only once (the others
//!   wait for it).
//! * Each thread remembers its last few tiles: neighbouring texels of a lookup
//!   usually share a tile, so most fetches never touch a lock.
//! * Tiles in use stay valid after eviction (they're reference-counted).

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::tiled::{Tile, TiledFile};

const SHARDS: usize = 64;
/// Tiles each thread remembers
const RECENT: usize = 4;
const DEFAULT_BUDGET_MB: usize = 2048;

/// Tile key: file id (24 bits), level (5), tile x (17), tile y (17).
#[inline]
fn key(file: u32, level: usize, tx: usize, ty: usize) -> u64 {
    ((file as u64 & 0xff_ffff) << 39) | ((level as u64 & 0x1f) << 34) | ((tx as u64 & 0x1_ffff) << 17) | (ty as u64 & 0x1_ffff)
}

struct Entry {
    /// Filled once by whichever thread reads the tile first
    cell: Arc<OnceLock<Option<Arc<Tile>>>>,
    /// Second-chance bit for the clock
    referenced: AtomicBool,
    /// Bytes accounted for this entry (0 until loaded)
    bytes: usize,
}

#[derive(Default)]
struct Shard {
    map: HashMap<u64, Entry>,
    /// Keys in insertion order; the clock hand sweeps it
    ring: Vec<u64>,
    hand: usize,
    bytes: usize,
}

struct Cache {
    shards: Vec<Mutex<Shard>>,
    budget: AtomicUsize,
    used: AtomicUsize,
    peak: AtomicUsize,
    hits: AtomicU64,
    misses: AtomicU64,
    tiles_read: AtomicU64,
    bytes_read: AtomicU64,
    evictions: AtomicU64,
    errors: AtomicU64,
}

fn cache() -> &'static Cache {
    static CACHE: OnceLock<Cache> = OnceLock::new();
    CACHE.get_or_init(|| Cache {
        shards: (0..SHARDS).map(|_| Mutex::new(Shard::default())).collect(),
        budget: AtomicUsize::new(DEFAULT_BUDGET_MB << 20),
        used: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
        hits: AtomicU64::new(0),
        misses: AtomicU64::new(0),
        tiles_read: AtomicU64::new(0),
        bytes_read: AtomicU64::new(0),
        evictions: AtomicU64::new(0),
        errors: AtomicU64::new(0),
    })
}

/// Set the cache's memory budget (MB). Takes effect as tiles are loaded.
pub fn set_budget_mb(mb: usize) {
    cache().budget.store(mb.max(16) << 20, Ordering::Relaxed);
}

/// Cache statistics (process-wide, since the last [`reset_stats`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct CacheStats {
    /// Bytes of tiles currently in memory, the peak, and the budget
    pub bytes: usize,
    pub peak_bytes: usize,
    pub budget_bytes: usize,
    /// Tile lookups served from memory / needing a read
    pub hits: u64,
    pub misses: u64,
    /// Tiles read from disk and their decoded size
    pub tiles_read: u64,
    pub bytes_read: u64,
    pub evictions: u64,
    pub errors: u64,
}

impl CacheStats {
    pub fn hit_rate(&self) -> f64 {
        let n = self.hits + self.misses;
        if n == 0 {
            1.0
        } else {
            self.hits as f64 / n as f64
        }
    }
}

pub fn stats() -> CacheStats {
    let c = cache();
    CacheStats {
        bytes: c.used.load(Ordering::Relaxed),
        peak_bytes: c.peak.load(Ordering::Relaxed),
        budget_bytes: c.budget.load(Ordering::Relaxed),
        hits: c.hits.load(Ordering::Relaxed),
        misses: c.misses.load(Ordering::Relaxed),
        tiles_read: c.tiles_read.load(Ordering::Relaxed),
        bytes_read: c.bytes_read.load(Ordering::Relaxed),
        evictions: c.evictions.load(Ordering::Relaxed),
        errors: c.errors.load(Ordering::Relaxed),
    }
}

/// Reset the counters (tiles stay cached; the peak restarts from current use).
pub fn reset_stats() {
    let c = cache();
    for a in [&c.hits, &c.misses, &c.tiles_read, &c.bytes_read, &c.evictions, &c.errors] {
        a.store(0, Ordering::Relaxed);
    }
    c.peak.store(c.used.load(Ordering::Relaxed), Ordering::Relaxed);
}

thread_local! {
    /// This thread's most recent tiles: (key, tile), most recent first
    static RECENT_TILES: RefCell<Vec<(u64, Arc<Tile>)>> = const { RefCell::new(Vec::new()) };
}

/// The tile (tx, ty) of `level` of `file`, reading it if needed. `None` if it
/// can't be read (the lookup then uses the node's default value).
pub fn tile(file: &TiledFile, level: usize, tx: usize, ty: usize) -> Option<Arc<Tile>> {
    let k = key(file.id, level, tx, ty);
    // 1. This thread's recent tiles: no lock, no hashing
    let recent = RECENT_TILES.with(|r| {
        let mut r = r.borrow_mut();
        let i = r.iter().position(|(rk, _)| *rk == k)?;
        let t = r[i].1.clone();
        if i != 0 {
            let e = r.remove(i);
            r.insert(0, e);
        }
        Some(t)
    });
    let c = cache();
    if let Some(t) = recent {
        c.hits.fetch_add(1, Ordering::Relaxed);
        return Some(t);
    }
    // 2. The shared cache
    let shard_i = (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize % SHARDS;
    let (cell, fresh) = {
        let mut sh = c.shards[shard_i].lock().unwrap_or_else(|p| p.into_inner());
        match sh.map.get(&k) {
            Some(e) => {
                e.referenced.store(true, Ordering::Relaxed);
                (e.cell.clone(), false)
            }
            None => {
                let cell = Arc::new(OnceLock::new());
                sh.map.insert(k, Entry { cell: cell.clone(), referenced: AtomicBool::new(true), bytes: 0 });
                sh.ring.push(k);
                (cell, true)
            }
        }
    };
    // 3. Read outside the lock; concurrent missers of the same tile wait here
    let mut loaded_now = false;
    let t = cell
        .get_or_init(|| {
            loaded_now = true;
            match file.read_tile(level, tx, ty) {
                Ok(t) => Some(Arc::new(t)),
                Err(e) => {
                    if c.errors.fetch_add(1, Ordering::Relaxed) < 8 {
                        eprintln!("rray: texture tile read failed: {e}");
                    }
                    None
                }
            }
        })
        .clone();
    if fresh || loaded_now {
        c.misses.fetch_add(1, Ordering::Relaxed);
    } else {
        c.hits.fetch_add(1, Ordering::Relaxed);
    }
    if loaded_now {
        let bytes = t.as_ref().map_or(0, |t| t.bytes());
        c.tiles_read.fetch_add(1, Ordering::Relaxed);
        c.bytes_read.fetch_add(bytes as u64, Ordering::Relaxed);
        {
            let mut sh = c.shards[shard_i].lock().unwrap_or_else(|p| p.into_inner());
            if let Some(e) = sh.map.get_mut(&k) {
                e.bytes = bytes;
            }
            sh.bytes += bytes;
        }
        let used = c.used.fetch_add(bytes, Ordering::Relaxed) + bytes;
        c.peak.fetch_max(used, Ordering::Relaxed);
        if used > c.budget.load(Ordering::Relaxed) {
            evict(c, shard_i);
        }
    }
    let t = t?;
    RECENT_TILES.with(|r| {
        let mut r = r.borrow_mut();
        r.insert(0, (k, t.clone()));
        r.truncate(RECENT);
    });
    Some(t)
}

/// Clock eviction in `shard_i` (and neighbours if needed) until the cache is
/// back under ~95 % of its budget. In-flight tiles are never evicted.
fn evict(c: &Cache, shard_i: usize) {
    let target = c.budget.load(Ordering::Relaxed) / 20 * 19;
    for s in 0..SHARDS {
        if c.used.load(Ordering::Relaxed) <= target {
            return;
        }
        let mut guard = c.shards[(shard_i + s) % SHARDS].lock().unwrap_or_else(|p| p.into_inner());
        // Borrow the shard itself (not the guard) so its fields can be used separately
        let sh: &mut Shard = &mut guard;
        // Two sweeps: the first clears reference bits, the second evicts
        let mut steps = sh.ring.len() * 2;
        while steps > 0 && !sh.ring.is_empty() && c.used.load(Ordering::Relaxed) > target {
            steps -= 1;
            if sh.hand >= sh.ring.len() {
                sh.hand = 0;
            }
            let k = sh.ring[sh.hand];
            let evict_it = match sh.map.get(&k) {
                None => {
                    // Stale ring slot
                    sh.ring.swap_remove(sh.hand);
                    continue;
                }
                Some(e) if e.cell.get().is_none() => false, // still loading
                Some(e) => !e.referenced.swap(false, Ordering::Relaxed),
            };
            if evict_it {
                if let Some(e) = sh.map.remove(&k) {
                    sh.bytes -= e.bytes.min(sh.bytes);
                    c.used.fetch_sub(e.bytes.min(c.used.load(Ordering::Relaxed)), Ordering::Relaxed);
                    c.evictions.fetch_add(1, Ordering::Relaxed);
                }
                sh.ring.swap_remove(sh.hand);
            } else {
                sh.hand += 1;
            }
        }
    }
}
