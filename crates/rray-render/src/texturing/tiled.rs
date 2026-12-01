//! Tiled, mipmapped texture files read one tile at a time: OpenEXR, and tiled
//! TIFF (OpenImageIO `.tx` files, see [`super::tiff`]).
//!
//! At open only the header / directories are parsed (tile size, mip levels,
//! channels). Tiles are read and decompressed on request and stored compactly
//! by the tile cache: half floats stay half, 8-bit stays 8-bit (sRGB-decoded
//! when fetched, for colour textures).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use exr::prelude::f16;

use super::image::srgb_to_linear;
use super::tiff::{self, TiffInfo, TileSamples};

/// One decoded tile: `w`×`h` texels of `channels` samples (R, G, B, A order, or
/// Y, A for grey). Edge tiles may be smaller than the file's tile size.
pub struct Tile {
    pub w: usize,
    pub h: usize,
    pub channels: usize,
    data: TileData,
    /// Integer colour samples are sRGB-encoded (decoded to linear on fetch)
    srgb: bool,
}

enum TileData {
    F16(Vec<f16>),
    F32(Vec<f32>),
    U8(Vec<u8>),
    U16(Vec<u16>),
}

/// 8-bit sRGB → linear lookup.
fn srgb_lut() -> &'static [f32; 256] {
    static LUT: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|i| srgb_to_linear(i as f32 / 255.0)))
}

impl Tile {
    pub fn bytes(&self) -> usize {
        let data = match &self.data {
            TileData::F16(d) => d.len() * 2,
            TileData::F32(d) => d.len() * 4,
            TileData::U8(d) => d.len(),
            TileData::U16(d) => d.len() * 2,
        };
        data + std::mem::size_of::<Tile>()
    }

    /// Sample `i`; `color` channels of sRGB integer data are decoded to linear.
    #[inline]
    fn value(&self, i: usize, color: bool) -> f32 {
        match &self.data {
            TileData::F16(d) => d[i].to_f32(),
            TileData::F32(d) => d[i],
            TileData::U8(d) => {
                if color && self.srgb {
                    srgb_lut()[d[i] as usize]
                } else {
                    d[i] as f32 / 255.0
                }
            }
            TileData::U16(d) => {
                let v = d[i] as f32 / 65535.0;
                if color && self.srgb {
                    srgb_to_linear(v)
                } else {
                    v
                }
            }
        }
    }

    /// Linear RGBA of texel (x, y) within the tile.
    #[inline]
    pub fn texel(&self, x: usize, y: usize) -> [f32; 4] {
        let i = (y.min(self.h - 1) * self.w + x.min(self.w - 1)) * self.channels;
        match self.channels {
            1 => {
                let l = self.value(i, true);
                [l, l, l, 1.0]
            }
            2 => {
                let l = self.value(i, true);
                [l, l, l, self.value(i + 1, false)]
            }
            3 => [self.value(i, true), self.value(i + 1, true), self.value(i + 2, true), 1.0],
            _ => [self.value(i, true), self.value(i + 1, true), self.value(i + 2, true), self.value(i + 3, false)],
        }
    }
}

/// Size and tiling of one mip level.
#[derive(Clone, Copy, Debug)]
pub struct Level {
    pub w: usize,
    pub h: usize,
    pub tile_w: usize,
    pub tile_h: usize,
    pub tiles_x: usize,
    pub tiles_y: usize,
}

/// Where tiles come from.
enum Source {
    Exr {
        /// Header (layer / part) holding the colour channels
        layer: usize,
        /// Indices into the header's channel list for R, G, B, (A) or Y, (A)
        picked: Vec<usize>,
        /// Every picked channel is half float
        half: bool,
    },
    Tiff(TiffInfo),
}

/// A tiled texture file ready for on-demand tile reads.
pub struct TiledFile {
    pub path: PathBuf,
    /// Process-unique id (part of tile cache keys)
    pub id: u32,
    /// Level-0 tile size (for reporting; each level has its own)
    pub tile_w: usize,
    pub tile_h: usize,
    pub levels: Vec<Level>,
    source: Source,
    /// Integer colour data is sRGB-encoded
    srgb: bool,
    /// 8/16-bit texels (the colour space's Auto, and its sRGB decode)
    pub integer: bool,
    /// File format, for reporting
    pub format: &'static str,
}

static NEXT_ID: AtomicU32 = AtomicU32::new(1);

fn level_extent(full: usize, level: usize, round_up: bool) -> usize {
    let d = 1usize << level;
    (if round_up { full.div_ceil(d) } else { full / d }).max(1)
}

fn level_count(w: usize, h: usize, round_up: bool) -> usize {
    let m = w.max(h).max(1) as f64;
    let l = m.log2();
    (if round_up { l.ceil() } else { l.floor() }) as usize + 1
}

impl TiledFile {
    /// Open a tiled TIFF (`.tx`); `Ok(None)` if it isn't tiled or uses something
    /// the reader doesn't support (decoded whole instead). Only directories are
    /// read. `srgb` applies to 8/16-bit colour data.
    pub fn open_tiff(path: &Path, srgb: bool) -> Result<Option<TiledFile>, String> {
        let Some(info) = tiff::open(path)? else { return Ok(None) };
        let levels: Vec<Level> = info
            .levels
            .iter()
            .map(|l| Level { w: l.w, h: l.h, tile_w: l.tile_w, tile_h: l.tile_h, tiles_x: l.tiles_x(), tiles_y: l.tiles_y() })
            .collect();
        let integer = matches!(info.samples, tiff::Samples::U8 | tiff::Samples::U16);
        Ok(Some(TiledFile {
            path: path.to_path_buf(),
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            tile_w: levels[0].tile_w,
            tile_h: levels[0].tile_h,
            levels,
            source: Source::Tiff(info),
            srgb: srgb && integer,
            integer,
            format: "TIFF",
        }))
    }

    /// Open `path` if it's a tiled OpenEXR; `Ok(None)` for scanline EXRs (read
    /// whole instead). Only the header is read.
    pub fn open_exr(path: &Path) -> Result<Option<TiledFile>, String> {
        use exr::math::RoundingMode;
        use exr::meta::attribute::{LevelMode, SampleType};
        use exr::meta::BlockDescription;

        let meta = exr::meta::MetaData::read_from_file(path, false).map_err(|e| format!("{}: {e}", path.display()))?;
        let short = |name: &str| name.rsplit('.').next().unwrap_or(name).to_string();
        let find = |h: &exr::meta::header::Header, want: &str| {
            h.channels.list.iter().position(|c| short(&c.name.to_string()).eq_ignore_ascii_case(want))
        };
        // Prefer a layer with colour channels
        let layer = meta
            .headers
            .iter()
            .position(|h| find(h, "R").is_some() && find(h, "G").is_some() && find(h, "B").is_some())
            .unwrap_or(0);
        let Some(header) = meta.headers.get(layer) else { return Err(format!("{}: no layers", path.display())) };
        let BlockDescription::Tiles(tiles) = &header.blocks else { return Ok(None) };
        // Sub-sampled channels (chroma) aren't supported for on-demand reads
        if header.channels.list.iter().any(|c| c.sampling.0 != 1 || c.sampling.1 != 1) {
            return Ok(None);
        }
        let (w, h) = (header.layer_size.0, header.layer_size.1);
        let round_up = matches!(tiles.rounding_mode, RoundingMode::Up);
        let n_levels = match tiles.level_mode {
            LevelMode::Singular => 1,
            LevelMode::MipMap => level_count(w, h, round_up),
            // Rip maps: read whole (only their full-resolution level is used)
            LevelMode::RipMap => return Ok(None),
        };
        let (tw, th) = (tiles.tile_size.0.max(1), tiles.tile_size.1.max(1));
        let levels = (0..n_levels)
            .map(|l| {
                let (lw, lh) = (level_extent(w, l, round_up), level_extent(h, l, round_up));
                Level { w: lw, h: lh, tile_w: tw, tile_h: th, tiles_x: lw.div_ceil(tw), tiles_y: lh.div_ceil(th) }
            })
            .collect();
        let (r, g, b, a) = (find(header, "R"), find(header, "G"), find(header, "B"), find(header, "A"));
        let picked: Vec<usize> = match (r, g, b) {
            (Some(r), Some(g), Some(b)) => [Some(r), Some(g), Some(b), a].into_iter().flatten().collect(),
            _ => [Some(find(header, "Y").or(r).unwrap_or(0)), a].into_iter().flatten().collect(),
        };
        if header.channels.list.is_empty() {
            return Err(format!("{}: no channels", path.display()));
        }
        let half = picked.iter().all(|&c| matches!(header.channels.list[c].sample_type, SampleType::F16));
        Ok(Some(TiledFile {
            path: path.to_path_buf(),
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            tile_w: tw,
            tile_h: th,
            levels,
            source: Source::Exr { layer, picked, half },
            srgb: false,
            integer: false,
            format: "EXR",
        }))
    }

    /// Read and decode tile (tx, ty) of `level`.
    pub fn read_tile(&self, level: usize, tx: usize, ty: usize) -> Result<Tile, String> {
        match &self.source {
            Source::Exr { layer, picked, half } => self.read_exr_tile(*layer, picked, *half, level, tx, ty),
            Source::Tiff(info) => {
                let (w, h, samples) = tiff::read_tile(&self.path, info, level, tx, ty)?;
                let data = match samples {
                    TileSamples::U8(v) => TileData::U8(v),
                    TileSamples::U16(v) => TileData::U16(v),
                    TileSamples::F16(v) => TileData::F16(v.into_iter().map(f16::from_bits).collect()),
                    TileSamples::F32(v) => TileData::F32(v),
                };
                Ok(Tile { w, h, channels: info.channels, data, srgb: self.srgb })
            }
        }
    }

    fn read_exr_tile(&self, layer: usize, picked: &[usize], half: bool, level: usize, tx: usize, ty: usize) -> Result<Tile, String> {
        use exr::block::reader::ChunksReader;
        use exr::meta::attribute::SampleType;

        let err = |e: exr::error::Error| format!("{}: {e}", self.path.display());
        let file = std::fs::File::open(&self.path).map_err(|e| format!("{}: {e}", self.path.display()))?;
        let reader = exr::block::read(std::io::BufReader::new(file), false).map_err(err)?;
        let chunks = reader
            .filter_chunks(false, |_meta, tile, block| {
                block.layer == layer
                    && tile.level_index.0 == level
                    && tile.level_index.1 == level
                    && tile.tile_index.0 == tx
                    && tile.tile_index.1 == ty
            })
            .map_err(err)?;
        let mut out: Option<Result<Tile, String>> = None;
        chunks
            .decompress_sequential(false, |meta, block| {
                let header = &meta.headers[block.index.layer];
                let (bw, bh) = (block.index.pixel_size.0, block.index.pixel_size.1);
                // Native layout: line by line, and within a line channel by channel
                let sizes: Vec<usize> = header
                    .channels
                    .list
                    .iter()
                    .map(|c| match c.sample_type {
                        SampleType::F16 => 2,
                        SampleType::F32 | SampleType::U32 => 4,
                    })
                    .collect();
                let line_bytes: usize = sizes.iter().map(|s| s * bw).sum();
                let chan_offset: Vec<usize> = sizes.iter().scan(0usize, |acc, s| {
                    let o = *acc;
                    *acc += s * bw;
                    Some(o)
                }).collect();
                if block.data.len() < line_bytes * bh {
                    out = Some(Err(format!("{}: short tile data", self.path.display())));
                    return Ok(());
                }
                let d = &block.data;
                let sample = |y: usize, c: usize, x: usize| -> f32 {
                    let at = y * line_bytes + chan_offset[c] + x * sizes[c];
                    match header.channels.list[c].sample_type {
                        SampleType::F16 => f16::from_bits(u16::from_le_bytes([d[at], d[at + 1]])).to_f32(),
                        SampleType::F32 => f32::from_le_bytes([d[at], d[at + 1], d[at + 2], d[at + 3]]),
                        SampleType::U32 => u32::from_le_bytes([d[at], d[at + 1], d[at + 2], d[at + 3]]) as f32,
                    }
                };
                let n = bw * bh * picked.len();
                let data = if half {
                    let mut v = Vec::with_capacity(n);
                    for y in 0..bh {
                        for x in 0..bw {
                            for &c in picked {
                                let at = y * line_bytes + chan_offset[c] + x * 2;
                                v.push(f16::from_bits(u16::from_le_bytes([d[at], d[at + 1]])));
                            }
                        }
                    }
                    TileData::F16(v)
                } else {
                    let mut v = Vec::with_capacity(n);
                    for y in 0..bh {
                        for x in 0..bw {
                            for &c in picked {
                                v.push(sample(y, c, x));
                            }
                        }
                    }
                    TileData::F32(v)
                };
                out = Some(Ok(Tile { w: bw, h: bh, channels: picked.len(), data, srgb: false }));
                Ok(())
            })
            .map_err(err)?;
        out.unwrap_or_else(|| Err(format!("{}: tile {tx},{ty} of level {level} not found", self.path.display())))
    }
}
