//! Minimal tiled-TIFF reader for OpenImageIO `.tx` files (what `maketx` writes),
//! read one tile at a time for the texture cache.
//!
//! Supported: classic TIFF and BigTIFF, either byte order; mip levels as
//! successive directories marked "reduced resolution" (NewSubfileType bit 0),
//! as OIIO writes them; tiles; contiguous or separate planes; 8/16-bit unsigned,
//! 16-bit (half) and 32-bit float samples; no / LZW / deflate / PackBits
//! compression; horizontal (2) and floating-point (3) predictors. Anything else
//! makes [`open`] return `Ok(None)` and the file is decoded whole instead.

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

/// One mip level (one TIFF directory).
#[derive(Clone, Debug)]
pub struct TiffLevel {
    pub w: usize,
    pub h: usize,
    pub tile_w: usize,
    pub tile_h: usize,
    offsets: Vec<u64>,
    counts: Vec<u64>,
}

impl TiffLevel {
    pub fn tiles_x(&self) -> usize {
        self.w.div_ceil(self.tile_w)
    }
    pub fn tiles_y(&self) -> usize {
        self.h.div_ceil(self.tile_h)
    }
}

/// Sample encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Samples {
    U8,
    U16,
    F16,
    F32,
}

#[derive(Clone, Debug)]
pub struct TiffInfo {
    big_endian: bool,
    pub levels: Vec<TiffLevel>,
    /// Samples per pixel in the file, and how many we keep (≤ 4)
    spp: usize,
    pub channels: usize,
    pub samples: Samples,
    compression: u16,
    predictor: u16,
    /// Separate planes (PlanarConfiguration = 2)
    planar: bool,
}

/// A decoded tile's samples (`channels` per texel, cropped to the image).
pub enum TileSamples {
    U8(Vec<u8>),
    U16(Vec<u16>),
    F16(Vec<u16>),
    F32(Vec<f32>),
}

const TAG_SUBFILE: u16 = 254;
const TAG_WIDTH: u16 = 256;
const TAG_HEIGHT: u16 = 257;
const TAG_BITS: u16 = 258;
const TAG_COMPRESSION: u16 = 259;
const TAG_PHOTOMETRIC: u16 = 262;
const TAG_SPP: u16 = 277;
const TAG_PLANAR: u16 = 284;
const TAG_PREDICTOR: u16 = 317;
const TAG_TILE_W: u16 = 322;
const TAG_TILE_H: u16 = 323;
const TAG_TILE_OFFSETS: u16 = 324;
const TAG_TILE_COUNTS: u16 = 325;
const TAG_SAMPLE_FORMAT: u16 = 339;

struct Reader {
    f: BufReader<File>,
    be: bool,
    big: bool,
}

impl Reader {
    fn bytes<const N: usize>(&mut self) -> std::io::Result<[u8; N]> {
        let mut b = [0u8; N];
        self.f.read_exact(&mut b)?;
        Ok(b)
    }
    fn u16(&mut self) -> std::io::Result<u16> {
        let b = self.bytes::<2>()?;
        Ok(if self.be { u16::from_be_bytes(b) } else { u16::from_le_bytes(b) })
    }
    fn u32(&mut self) -> std::io::Result<u32> {
        let b = self.bytes::<4>()?;
        Ok(if self.be { u32::from_be_bytes(b) } else { u32::from_le_bytes(b) })
    }
    fn u64(&mut self) -> std::io::Result<u64> {
        let b = self.bytes::<8>()?;
        Ok(if self.be { u64::from_be_bytes(b) } else { u64::from_le_bytes(b) })
    }
    /// An offset field: 4 bytes in classic TIFF, 8 in BigTIFF.
    fn offset(&mut self) -> std::io::Result<u64> {
        if self.big {
            self.u64()
        } else {
            self.u32().map(u64::from)
        }
    }

    /// Integer values of one directory entry (types BYTE, SHORT, LONG, LONG8 and
    /// their signed variants), reading out-of-line arrays.
    fn entry_values(&mut self, typ: u16, count: u64, field: &[u8]) -> std::io::Result<Vec<u64>> {
        let size = match typ {
            1 | 6 | 7 => 1,
            3 | 8 => 2,
            4 | 9 | 13 => 4,
            16 | 17 | 18 => 8,
            _ => return Ok(Vec::new()),
        };
        let total = size * count as usize;
        let data = if total <= field.len() {
            field[..total].to_vec()
        } else {
            let off = self.read_field_offset(field);
            let here = self.f.stream_position()?;
            self.f.seek(SeekFrom::Start(off))?;
            let mut v = vec![0u8; total];
            self.f.read_exact(&mut v)?;
            self.f.seek(SeekFrom::Start(here))?;
            v
        };
        let be = self.be;
        Ok(data
            .chunks_exact(size)
            .map(|c| match size {
                1 => c[0] as u64,
                2 => (if be { u16::from_be_bytes([c[0], c[1]]) } else { u16::from_le_bytes([c[0], c[1]]) }) as u64,
                4 => (if be { u32::from_be_bytes([c[0], c[1], c[2], c[3]]) } else { u32::from_le_bytes([c[0], c[1], c[2], c[3]]) })
                    as u64,
                _ => {
                    let a: [u8; 8] = c.try_into().unwrap_or([0; 8]);
                    if be {
                        u64::from_be_bytes(a)
                    } else {
                        u64::from_le_bytes(a)
                    }
                }
            })
            .collect())
    }

    fn read_field_offset(&self, field: &[u8]) -> u64 {
        if self.big {
            let a: [u8; 8] = field[..8].try_into().unwrap_or([0; 8]);
            if self.be {
                u64::from_be_bytes(a)
            } else {
                u64::from_le_bytes(a)
            }
        } else {
            let a: [u8; 4] = field[..4].try_into().unwrap_or([0; 4]);
            (if self.be { u32::from_be_bytes(a) } else { u32::from_le_bytes(a) }) as u64
        }
    }

    /// Parse the directory at `off`: (tag → values, next directory offset).
    fn directory(&mut self, off: u64) -> std::io::Result<(std::collections::HashMap<u16, Vec<u64>>, u64)> {
        self.f.seek(SeekFrom::Start(off))?;
        let n = if self.big { self.u64()? } else { self.u16()? as u64 };
        let mut tags = std::collections::HashMap::new();
        for _ in 0..n.min(4096) {
            let tag = self.u16()?;
            let typ = self.u16()?;
            let count = if self.big { self.u64()? } else { self.u32()? as u64 };
            let mut field = [0u8; 8];
            let flen = if self.big { 8 } else { 4 };
            self.f.read_exact(&mut field[..flen])?;
            let vals = self.entry_values(typ, count, &field[..flen])?;
            tags.insert(tag, vals);
        }
        let next = self.offset()?;
        Ok((tags, next))
    }
}

/// Whether the file starts with a TIFF / BigTIFF signature.
pub fn is_tiff(path: &Path) -> bool {
    let mut m = [0u8; 4];
    File::open(path).and_then(|mut f| f.read_exact(&mut m)).is_ok()
        && matches!(m, [b'I', b'I', 42, 0] | [b'M', b'M', 0, 42] | [b'I', b'I', 43, 0] | [b'M', b'M', 0, 43])
}

/// Read the directories of a tiled TIFF. `Ok(None)` if it isn't tiled or uses
/// something this reader doesn't support (the caller decodes it whole instead).
pub fn open(path: &Path) -> Result<Option<TiffInfo>, String> {
    let err = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut f = BufReader::new(File::open(path).map_err(err)?);
    let mut head = [0u8; 4];
    f.read_exact(&mut head).map_err(err)?;
    let be = head[0] == b'M';
    let big = (if be { head[3] } else { head[2] }) == 43;
    let mut r = Reader { f, be, big };
    if big {
        // BigTIFF: offset byte size (8), padding
        let _ = r.u16().map_err(err)?;
        let _ = r.u16().map_err(err)?;
    }
    let mut off = r.offset().map_err(err)?;
    let mut levels: Vec<TiffLevel> = Vec::new();
    let mut first: Option<(usize, u16, u16, u16, u16, bool)> = None; // spp, bits, format, compression, predictor, planar
    let one = |t: &std::collections::HashMap<u16, Vec<u64>>, tag: u16, default: u64| t.get(&tag).and_then(|v| v.first().copied()).unwrap_or(default);
    let mut guard = 0;
    while off != 0 && guard < 64 {
        guard += 1;
        let (tags, next) = r.directory(off).map_err(err)?;
        let reduced = one(&tags, TAG_SUBFILE, 0) & 1 == 1;
        if !levels.is_empty() && !reduced {
            break; // another subimage, not a mip level
        }
        let (Some(tw), Some(th)) = (tags.get(&TAG_TILE_W), tags.get(&TAG_TILE_H)) else { return Ok(None) };
        let spp = one(&tags, TAG_SPP, 1) as usize;
        let bits = one(&tags, TAG_BITS, 1) as u16;
        let format = one(&tags, TAG_SAMPLE_FORMAT, 1) as u16;
        let compression = one(&tags, TAG_COMPRESSION, 1) as u16;
        let predictor = one(&tags, TAG_PREDICTOR, 1) as u16;
        let planar = one(&tags, TAG_PLANAR, 1) == 2;
        let photometric = one(&tags, TAG_PHOTOMETRIC, 1);
        let supported = matches!(compression, 1 | 5 | 8 | 32946 | 32773)
            && matches!(predictor, 1..=3)
            && matches!(photometric, 1 | 2)
            && matches!((format, bits), (1, 8) | (1, 16) | (3, 16) | (3, 32))
            && (1..=16).contains(&spp);
        if !supported {
            return Ok(None);
        }
        let props = (spp, bits, format, compression, predictor, planar);
        match first {
            None => first = Some(props),
            Some(p) if p != props => break, // mip levels must share the encoding
            _ => {}
        }
        let lvl = TiffLevel {
            w: one(&tags, TAG_WIDTH, 0) as usize,
            h: one(&tags, TAG_HEIGHT, 0) as usize,
            tile_w: tw.first().copied().unwrap_or(0) as usize,
            tile_h: th.first().copied().unwrap_or(0) as usize,
            offsets: tags.get(&TAG_TILE_OFFSETS).cloned().unwrap_or_default(),
            counts: tags.get(&TAG_TILE_COUNTS).cloned().unwrap_or_default(),
        };
        let planes = if planar { spp } else { 1 };
        let expected = lvl.tiles_x() * lvl.tiles_y() * planes;
        if lvl.w == 0 || lvl.h == 0 || lvl.tile_w == 0 || lvl.tile_h == 0 || lvl.offsets.len() < expected || lvl.counts.len() < expected {
            return Ok(None);
        }
        levels.push(lvl);
        off = next;
    }
    let Some((spp, bits, format, compression, predictor, planar)) = first else { return Ok(None) };
    let samples = match (format, bits) {
        (1, 8) => Samples::U8,
        (1, 16) => Samples::U16,
        (3, 16) => Samples::F16,
        _ => Samples::F32,
    };
    Ok(Some(TiffInfo { big_endian: be, levels, spp, channels: spp.min(4), samples, compression, predictor, planar }))
}

fn decompress(compression: u16, raw: Vec<u8>, expected: usize) -> Result<Vec<u8>, String> {
    let out = match compression {
        1 => raw,
        5 => weezl::decode::Decoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8).decode(&raw).map_err(|e| format!("LZW: {e:?}"))?,
        8 | 32946 => {
            let mut out = Vec::with_capacity(expected);
            flate2::read::ZlibDecoder::new(&raw[..]).read_to_end(&mut out).map_err(|e| format!("deflate: {e}"))?;
            out
        }
        32773 => {
            // PackBits
            let mut out = Vec::with_capacity(expected);
            let mut i = 0;
            while i < raw.len() && out.len() < expected {
                let n = raw[i] as i8;
                i += 1;
                if n >= 0 {
                    let k = n as usize + 1;
                    out.extend_from_slice(&raw[i..(i + k).min(raw.len())]);
                    i += k;
                } else if n != -128 {
                    if let Some(&b) = raw.get(i) {
                        out.extend(std::iter::repeat(b).take((1 - n as isize) as usize));
                    }
                    i += 1;
                }
            }
            out
        }
        c => return Err(format!("unsupported TIFF compression {c}")),
    };
    if out.len() < expected {
        return Err(format!("tile data too short ({} of {expected} bytes)", out.len()));
    }
    Ok(out)
}

/// Read and decode tile (tx, ty) of `level`.
pub fn read_tile(path: &Path, info: &TiffInfo, level: usize, tx: usize, ty: usize) -> Result<(usize, usize, TileSamples), String> {
    let lv = info.levels.get(level).ok_or_else(|| format!("{}: no mip level {level}", path.display()))?;
    let (tw, th) = (lv.tile_w, lv.tile_h);
    let (vw, vh) = (tw.min(lv.w.saturating_sub(tx * tw)), th.min(lv.h.saturating_sub(ty * th)));
    if vw == 0 || vh == 0 {
        return Err(format!("{}: tile {tx},{ty} outside level {level}", path.display()));
    }
    let bps = match info.samples {
        Samples::U8 => 1,
        Samples::U16 | Samples::F16 => 2,
        Samples::F32 => 4,
    };
    let planes = if info.planar { info.spp } else { 1 };
    let spp_chunk = if info.planar { 1 } else { info.spp };
    let row_bytes = tw * spp_chunk * bps;
    let expected = row_bytes * th;
    let tiles_per_plane = lv.tiles_x() * lv.tiles_y();
    let idx = ty * lv.tiles_x() + tx;
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;

    // Decode each plane into native-endian-independent sample values (as u32 bits / f32)
    let mut planes_data: Vec<Vec<u8>> = Vec::with_capacity(planes);
    for p in 0..planes.min(if info.planar { info.channels } else { 1 }) {
        let k = p * tiles_per_plane + idx;
        let (off, len) = (lv.offsets[k], lv.counts[k] as usize);
        let mut raw = vec![0u8; len];
        file.seek(SeekFrom::Start(off)).and_then(|_| file.read_exact(&mut raw)).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut d = decompress(info.compression, raw, expected).map_err(|e| format!("{}: {e}", path.display()))?;
        d.truncate(expected);
        undo_predictor(&mut d, info, tw, th, spp_chunk, bps);
        planes_data.push(d);
    }

    // Values are file-endian, except after the floating-point predictor (big-endian)
    let be = info.big_endian || info.predictor == 3;
    let rd16 = |d: &[u8], at: usize| if be { u16::from_be_bytes([d[at], d[at + 1]]) } else { u16::from_le_bytes([d[at], d[at + 1]]) };
    let rd32 = |d: &[u8], at: usize| {
        let a = [d[at], d[at + 1], d[at + 2], d[at + 3]];
        if be {
            f32::from_be_bytes(a)
        } else {
            f32::from_le_bytes(a)
        }
    };
    let nc = info.channels;
    // Byte position of (x, y, channel c) in its plane buffer
    let at = |x: usize, y: usize, c: usize| -> (usize, usize) {
        if info.planar {
            (c, (y * tw + x) * bps)
        } else {
            (0, (y * tw + x) * info.spp * bps + c * bps)
        }
    };
    let n = vw * vh * nc;
    let samples = match info.samples {
        Samples::U8 => {
            let mut v = Vec::with_capacity(n);
            for y in 0..vh {
                for x in 0..vw {
                    for c in 0..nc {
                        let (p, o) = at(x, y, c);
                        v.push(planes_data[p][o]);
                    }
                }
            }
            TileSamples::U8(v)
        }
        Samples::U16 | Samples::F16 => {
            let mut v = Vec::with_capacity(n);
            for y in 0..vh {
                for x in 0..vw {
                    for c in 0..nc {
                        let (p, o) = at(x, y, c);
                        v.push(rd16(&planes_data[p], o));
                    }
                }
            }
            if info.samples == Samples::U16 {
                TileSamples::U16(v)
            } else {
                TileSamples::F16(v)
            }
        }
        Samples::F32 => {
            let mut v = Vec::with_capacity(n);
            for y in 0..vh {
                for x in 0..vw {
                    for c in 0..nc {
                        let (p, o) = at(x, y, c);
                        v.push(rd32(&planes_data[p], o));
                    }
                }
            }
            TileSamples::F32(v)
        }
    };
    Ok((vw, vh, samples))
}

/// Undo the TIFF predictor in place, row by row (full tile width).
fn undo_predictor(d: &mut [u8], info: &TiffInfo, tw: usize, th: usize, spp: usize, bps: usize) {
    let row = tw * spp * bps;
    match info.predictor {
        2 => {
            // Horizontal differencing, in sample units of the file's byte order
            for y in 0..th {
                let r = &mut d[y * row..(y + 1) * row];
                match bps {
                    1 => {
                        for i in spp..r.len() {
                            r[i] = r[i].wrapping_add(r[i - spp]);
                        }
                    }
                    2 => {
                        let get = |r: &[u8], i: usize| {
                            if info.big_endian {
                                u16::from_be_bytes([r[2 * i], r[2 * i + 1]])
                            } else {
                                u16::from_le_bytes([r[2 * i], r[2 * i + 1]])
                            }
                        };
                        for i in spp..(r.len() / 2) {
                            let v = get(r, i).wrapping_add(get(r, i - spp));
                            let b = if info.big_endian { v.to_be_bytes() } else { v.to_le_bytes() };
                            r[2 * i] = b[0];
                            r[2 * i + 1] = b[1];
                        }
                    }
                    _ => {
                        let get = |r: &[u8], i: usize| {
                            let a = [r[4 * i], r[4 * i + 1], r[4 * i + 2], r[4 * i + 3]];
                            if info.big_endian {
                                u32::from_be_bytes(a)
                            } else {
                                u32::from_le_bytes(a)
                            }
                        };
                        for i in spp..(r.len() / 4) {
                            let v = get(r, i).wrapping_add(get(r, i - spp));
                            let b = if info.big_endian { v.to_be_bytes() } else { v.to_le_bytes() };
                            r[4 * i..4 * i + 4].copy_from_slice(&b);
                        }
                    }
                }
            }
        }
        3 => {
            // Floating-point predictor (Adobe Photoshop TIFF Technical Note 3):
            // byte-wise accumulation with a stride of one pixel, then the row's
            // byte planes (most significant first) are interleaved back into
            // big-endian values
            let wc = tw * spp;
            let mut tmp = vec![0u8; row];
            for y in 0..th {
                let r = &mut d[y * row..(y + 1) * row];
                for i in spp..row {
                    r[i] = r[i].wrapping_add(r[i - spp]);
                }
                tmp.copy_from_slice(r);
                for k in 0..wc {
                    for b in 0..bps {
                        r[k * bps + b] = tmp[b * wc + k];
                    }
                }
            }
        }
        _ => {}
    }
}
