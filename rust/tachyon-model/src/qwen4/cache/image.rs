//! A host-memory image of a [`Cache`]: every array copied out as raw bytes
//! (`Send`, no MLX handles), with a byte format for the prefix store on disk
//! and the way back. Attention buffers are saved up to their live length only.
//!
//! The restored arrays hold the saved bytes, so a continuation from an image
//! computes with the same inputs as one from the in-memory snapshot it was
//! taken from.
//!
//! Each tensor's data starts at a multiple of [`DATA_ALIGN`] from the start of
//! the image (zero padding after its header), so a file that puts the image
//! itself on such a boundary can hand every tensor to MLX as a no-copy view
//! of its own pages ([`CacheImage::read_mapped`], [`Cache::from_mapped_image`]).

use std::io::{self, Read, Write};

use tachyon_core::DType;
use tachyon_mlx::{MappedFile, MlxArray};

use super::{Cache, GdnState, IndexerCache, KvCache, LAZY_TOKEN, LayerCache, PleState, R};
use crate::qwen4::config::Qwen4Config;

const MAX_DIMS: usize = 8;
const MAX_LAYERS: u64 = 4096;
const MAX_HISTORY: u64 = 1 << 20;

/// Alignment of tensor data, relative to the image start: the 16 KiB page of
/// Apple silicon (a multiple of 4 KiB pages elsewhere).
pub const DATA_ALIGN: u64 = 16384;

/// Zero padding after `pos` bytes up to the next [`DATA_ALIGN`] boundary.
pub fn pad_to_align(pos: u64) -> u64 {
    (DATA_ALIGN - pos % DATA_ALIGN) % DATA_ALIGN
}

pub struct TensorImage {
    dtype: DType,
    shape: Vec<usize>,
    data: TensorData,
}

/// Where a tensor's bytes are: copied to the host, or left in a file mapping
/// at an absolute offset ([`CacheImage::read_mapped`]).
enum TensorData {
    Host(Vec<u8>),
    Mapped(u64),
}

impl TensorImage {
    fn of(a: &MlxArray) -> R<Self> {
        let dtype = match a.dtype().as_str() {
            "float16" => DType::F16,
            "bfloat16" => DType::BF16,
            "float32" => DType::F32,
            "int8" => DType::I8,
            "int32" => DType::I32,
            "uint32" => DType::U32,
            other => {
                return Err(tachyon_core::Error::InvalidConfig(format!(
                    "cache image: unsupported dtype {other}"
                )));
            }
        };
        Ok(Self {
            dtype,
            shape: a.shape(),
            data: TensorData::Host(a.to_bytes()?),
        })
    }

    fn array(self, map: Option<&MappedFile>) -> R<MlxArray> {
        match self.data {
            TensorData::Host(bytes) => MlxArray::from_bytes(&self.shape, self.dtype, &bytes),
            TensorData::Mapped(_) if self.shape.contains(&0) => {
                MlxArray::from_bytes(&self.shape, self.dtype, &[])
            }
            TensorData::Mapped(offset) => {
                let map = map.ok_or_else(|| bad("a mapped tensor without its mapping"))?;
                map.array(offset, &self.shape, self.dtype)
            }
        }
    }

    pub fn nbytes(&self) -> usize {
        match &self.data {
            TensorData::Host(bytes) => bytes.len(),
            TensorData::Mapped(_) => self.shape.iter().product::<usize>() * self.dtype.bytes(),
        }
    }
}

#[derive(Default)]
pub struct IndexerImage {
    tail: Option<TensorImage>,
    blocks: Option<TensorImage>,
    len: usize,
}

pub struct KvImage {
    offset: usize,
    /// Plain bf16 (or int8 raw rows of the full blocks) keys and values.
    keys: Option<TensorImage>,
    values: Option<TensorImage>,
    /// Int8 mode: per-block scales and the plain tail block rows.
    quant: bool,
    k_scales: Option<TensorImage>,
    v_scales: Option<TensorImage>,
    tail_keys: Option<TensorImage>,
    tail_values: Option<TensorImage>,
    indexer: IndexerImage,
}

pub struct GdnImage {
    conv: Option<TensorImage>,
    recurrent: Option<TensorImage>,
}

pub struct PleImage {
    history: Vec<u32>,
    histories: Vec<Vec<u32>>,
    conv: Option<TensorImage>,
}

#[derive(Default)]
pub struct LayerImage {
    kv: Option<KvImage>,
    gdn: Option<GdnImage>,
    ple: Option<PleImage>,
}

/// The whole cache as host bytes.
pub struct CacheImage {
    len: usize,
    layers: Vec<LayerImage>,
}

fn opt(a: Option<&MlxArray>) -> R<Option<TensorImage>> {
    a.map(TensorImage::of).transpose()
}

fn restore(t: Option<TensorImage>, map: Option<&MappedFile>) -> R<Option<MlxArray>> {
    t.map(|t| t.array(map)).transpose()
}

fn bad(msg: impl Into<String>) -> tachyon_core::Error {
    tachyon_core::Error::InvalidConfig(format!("cache image: {}", msg.into()))
}

impl Cache {
    /// Copy every cache array to host memory. Evaluates them; call on the
    /// thread that owns the MLX stream. Fails for a rollback mark or a token
    /// still on the device (a prefill snapshot has neither).
    pub fn to_image(&self) -> R<CacheImage> {
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let kv = match &layer.kv {
                None => None,
                Some(kv) => {
                    if kv.is_mark() {
                        return Err(bad("rollback mark"));
                    }
                    let (quant, keys, values, k_scales, v_scales, tail_keys, tail_values) =
                        if kv.is_quantized() {
                            let (k, v, ks, vs, tk, tv) = kv.quant_image_tensors()?;
                            (
                                true,
                                opt(k.as_ref())?,
                                opt(v.as_ref())?,
                                opt(ks.as_ref())?,
                                opt(vs.as_ref())?,
                                opt(tk.as_ref())?,
                                opt(tv.as_ref())?,
                            )
                        } else {
                            let (k, v) = match kv.views()? {
                                Some((k, v)) => {
                                    (Some(TensorImage::of(&k)?), Some(TensorImage::of(&v)?))
                                }
                                None => (None, None),
                            };
                            (false, k, v, None, None, None, None)
                        };
                    Some(KvImage {
                        offset: kv.offset,
                        keys,
                        values,
                        quant,
                        k_scales,
                        v_scales,
                        tail_keys,
                        tail_values,
                        indexer: IndexerImage {
                            tail: opt(kv.indexer.tail.as_ref())?,
                            blocks: opt(kv.indexer.blocks.as_ref())?,
                            len: kv.indexer.len,
                        },
                    })
                }
            };
            let gdn = match &layer.gdn {
                None => None,
                Some(g) => Some(GdnImage {
                    conv: opt(g.conv.as_ref())?,
                    recurrent: opt(g.recurrent.as_ref())?,
                }),
            };
            let ple = match &layer.ple {
                None => None,
                Some(p) => {
                    if p.history.contains(&LAZY_TOKEN)
                        || p.histories.iter().any(|h| h.contains(&LAZY_TOKEN))
                    {
                        return Err(bad("n-gram history holds a device token"));
                    }
                    Some(PleImage {
                        history: p.history.clone(),
                        histories: p.histories.clone(),
                        conv: opt(p.conv.as_ref())?,
                    })
                }
            };
            layers.push(LayerImage { kv, gdn, ple });
        }
        Ok(CacheImage {
            len: self.len,
            layers,
        })
    }

    /// Rebuild a cache from an image taken from a model with the same `cfg`.
    pub fn from_image(cfg: &Qwen4Config, image: CacheImage) -> R<Self> {
        Self::build(cfg, image, None)
    }

    /// [`Self::from_image`] for an image from [`CacheImage::read_mapped`]
    /// over `map`: non-KV arrays alias the file's pages and keep the mapping
    /// alive; KV is copied into fixed blocks like the read path. Fails,
    /// building nothing, when a tensor cannot be aliased (misaligned, or the
    /// allocator would copy).
    pub fn from_mapped_image(cfg: &Qwen4Config, image: CacheImage, map: &MappedFile) -> R<Self> {
        Self::build(cfg, image, Some(map))
    }

    fn build(cfg: &Qwen4Config, image: CacheImage, map: Option<&MappedFile>) -> R<Self> {
        if image.layers.len() != cfg.n_layers {
            return Err(bad(format!(
                "{} layers, model has {}",
                image.layers.len(),
                cfg.n_layers
            )));
        }
        let mut layers = Vec::with_capacity(image.layers.len());
        for (index, l) in image.layers.into_iter().enumerate() {
            let want = LayerCache::new(cfg, index);
            if want.kv.is_some() != l.kv.is_some()
                || want.gdn.is_some() != l.gdn.is_some()
                || want.ple.is_some() != l.ple.is_some()
            {
                return Err(bad(format!("layer {index} kind differs from the model")));
            }
            let kv = match l.kv {
                None => None,
                Some(k) => {
                    let mut cache = if k.quant {
                        match (k.keys, k.values, k.k_scales, k.v_scales) {
                            (Some(keys), Some(values), Some(k_scales), Some(v_scales)) => {
                                let tail_keys = restore(k.tail_keys, map)?;
                                let tail_values = restore(k.tail_values, map)?;
                                KvCache::from_quant_image(
                                    keys.array(map)?,
                                    values.array(map)?,
                                    k_scales.array(map)?,
                                    v_scales.array(map)?,
                                    tail_keys,
                                    tail_values,
                                    k.offset,
                                )?
                            }
                            (None, None, None, None) => {
                                let tail_keys = restore(k.tail_keys, map)?;
                                let tail_values = restore(k.tail_values, map)?;
                                match (tail_keys, tail_values) {
                                    (Some(tk), Some(tv)) if k.offset > 0 => {
                                        KvCache::from_quant_tail(tk, tv, k.offset)?
                                    }
                                    (None, None) if k.offset == 0 => KvCache::new(true),
                                    _ => {
                                        return Err(bad(format!(
                                            "layer {index} int8 KV tail tensors"
                                        )));
                                    }
                                }
                            }
                            _ => return Err(bad(format!("layer {index} int8 KV tensors"))),
                        }
                    } else {
                        match (k.keys, k.values) {
                            (Some(keys), Some(values)) => {
                                if keys.shape.len() != 4
                                    || keys.shape[2] != k.offset
                                    || values.shape.len() != 4
                                    || values.shape[2] != k.offset
                                {
                                    return Err(bad(format!("layer {index} KV length")));
                                }
                                KvCache::from_arrays_with(keys.array(map)?, values.array(map)?)?
                            }
                            (None, None) if k.offset == 0 => KvCache::default(),
                            _ => return Err(bad(format!("layer {index} KV buffers"))),
                        }
                    };
                    cache.indexer = IndexerCache {
                        tail: restore(k.indexer.tail, map)?,
                        blocks: restore(k.indexer.blocks, map)?,
                        len: k.indexer.len,
                    };
                    Some(cache)
                }
            };
            let gdn = match l.gdn {
                None => None,
                Some(g) => Some(GdnState {
                    conv: restore(g.conv, map)?,
                    recurrent: restore(g.recurrent, map)?,
                }),
            };
            let ple = match l.ple {
                None => None,
                Some(p) => Some(PleState {
                    history: p.history,
                    histories: p.histories,
                    conv: restore(p.conv, map)?,
                }),
            };
            layers.push(LayerCache { kv, gdn, ple });
        }
        Ok(Self {
            layers,
            len: image.len,
        })
    }
}

impl CacheImage {
    /// Tokens the cache covers.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Bytes of array data (the file is this plus a few headers).
    pub fn nbytes(&self) -> usize {
        let t = |x: &Option<TensorImage>| x.as_ref().map_or(0, TensorImage::nbytes);
        self.layers
            .iter()
            .map(|l| {
                let kv = l.kv.as_ref().map_or(0, |k| {
                    t(&k.keys)
                        + t(&k.values)
                        + t(&k.k_scales)
                        + t(&k.v_scales)
                        + t(&k.tail_keys)
                        + t(&k.tail_values)
                        + t(&k.indexer.tail)
                        + t(&k.indexer.blocks)
                });
                let gdn = l.gdn.as_ref().map_or(0, |g| t(&g.conv) + t(&g.recurrent));
                let ple = l.ple.as_ref().map_or(0, |p| t(&p.conv));
                kv + gdn + ple
            })
            .sum()
    }

    /// Serialize (little endian, no checksum: the caller frames the stream).
    /// Tensor data lands at multiples of [`DATA_ALIGN`] from the first byte
    /// written here. A tensor still in a mapping cannot be written.
    pub fn write(&self, w: &mut dyn Write) -> io::Result<()> {
        let w = &mut Counted { w, pos: 0 };
        put_u64(w, self.len as u64)?;
        put_u64(w, self.layers.len() as u64)?;
        for l in &self.layers {
            let flags =
                l.kv.is_some() as u8 | (l.gdn.is_some() as u8) << 1 | (l.ple.is_some() as u8) << 2;
            w.write_all(&[flags])?;
            if let Some(k) = &l.kv {
                put_u64(w, k.offset as u64)?;
                w.write_all(&[u8::from(k.quant)])?;
                put_tensor(w, &k.keys)?;
                put_tensor(w, &k.values)?;
                if k.quant {
                    put_tensor(w, &k.k_scales)?;
                    put_tensor(w, &k.v_scales)?;
                    put_tensor(w, &k.tail_keys)?;
                    put_tensor(w, &k.tail_values)?;
                }
                put_u64(w, k.indexer.len as u64)?;
                put_tensor(w, &k.indexer.tail)?;
                put_tensor(w, &k.indexer.blocks)?;
            }
            if let Some(g) = &l.gdn {
                put_tensor(w, &g.conv)?;
                put_tensor(w, &g.recurrent)?;
            }
            if let Some(p) = &l.ple {
                put_tokens(w, &p.history)?;
                put_u64(w, p.histories.len() as u64)?;
                for h in &p.histories {
                    put_tokens(w, h)?;
                }
                put_tensor(w, &p.conv)?;
            }
        }
        Ok(())
    }

    /// Parse what [`Self::write`] produced, copying tensor data to the host.
    /// `budget` is the number of bytes the stream can still hold: a corrupt
    /// length field fails before it allocates.
    pub fn read(r: &mut dyn Read, budget: u64) -> io::Result<Self> {
        Reader {
            src: Src::Stream(r),
            left: budget,
            pos: 0,
        }
        .image()
    }

    /// Parse the image held in `bytes` (a file mapping, starting at absolute
    /// file offset `base`) without touching its tensor data: each tensor is
    /// recorded by its absolute offset, for [`Cache::from_mapped_image`].
    /// Returns the image and the number of bytes it spans.
    pub fn read_mapped(bytes: &[u8], base: u64) -> io::Result<(Self, usize)> {
        let mut rd = Reader {
            src: Src::Mapped { bytes, base },
            left: bytes.len() as u64,
            pos: 0,
        };
        let image = rd.image()?;
        Ok((image, rd.pos as usize))
    }
}

fn invalid(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("cache image: {what}"))
}

/// A writer that knows how many bytes went through it (for the padding).
struct Counted<'a> {
    w: &'a mut dyn Write,
    pos: u64,
}

impl Write for Counted<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.w.write(buf)?;
        self.pos += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.w.flush()
    }
}

fn put_u64(w: &mut Counted, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn put_tokens(w: &mut Counted, t: &[u32]) -> io::Result<()> {
    put_u64(w, t.len() as u64)?;
    for x in t {
        w.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn dtype_tag(d: DType) -> u8 {
    match d {
        DType::F16 => 1,
        DType::BF16 => 2,
        DType::F32 => 3,
        DType::I32 => 4,
        DType::U32 => 5,
        DType::I8 => 6,
    }
}

fn dtype_from(tag: u8) -> Option<DType> {
    Some(match tag {
        1 => DType::F16,
        2 => DType::BF16,
        3 => DType::F32,
        4 => DType::I32,
        5 => DType::U32,
        6 => DType::I8,
        _ => return None,
    })
}

const ZEROS: [u8; DATA_ALIGN as usize] = [0; DATA_ALIGN as usize];

fn put_tensor(w: &mut Counted, t: &Option<TensorImage>) -> io::Result<()> {
    let Some(t) = t else {
        return w.write_all(&[0]);
    };
    let TensorData::Host(data) = &t.data else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "cache image: a mapped tensor cannot be written",
        ));
    };
    w.write_all(&[1, dtype_tag(t.dtype), t.shape.len() as u8])?;
    for d in &t.shape {
        put_u64(w, *d as u64)?;
    }
    put_u64(w, data.len() as u64)?;
    let pad = pad_to_align(w.pos) as usize;
    w.write_all(&ZEROS[..pad])?;
    w.write_all(data)
}

/// Where [`Reader`] takes bytes from.
enum Src<'a> {
    /// A stream: tensor data is read into host vectors.
    Stream(&'a mut dyn Read),
    /// The image in memory at absolute file offset `base`: tensor data stays
    /// where it is and is recorded by offset.
    Mapped { bytes: &'a [u8], base: u64 },
}

struct Reader<'a> {
    src: Src<'a>,
    left: u64,
    /// Bytes consumed since the image start.
    pos: u64,
}

impl Reader<'_> {
    /// Claim the next `n` bytes; returns where they start in the image.
    fn take(&mut self, n: u64) -> io::Result<u64> {
        if n > self.left {
            return Err(invalid("length past the end of the file"));
        }
        let at = self.pos;
        self.left -= n;
        self.pos += n;
        Ok(at)
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> io::Result<()> {
        let at = self.take(buf.len() as u64)? as usize;
        match &mut self.src {
            Src::Stream(r) => r.read_exact(buf),
            Src::Mapped { bytes, .. } => {
                buf.copy_from_slice(&bytes[at..at + buf.len()]);
                Ok(())
            }
        }
    }

    fn u8(&mut self) -> io::Result<u8> {
        let mut b = [0u8; 1];
        self.read_exact(&mut b)?;
        Ok(b[0])
    }

    fn u64(&mut self) -> io::Result<u64> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn tokens(&mut self) -> io::Result<Vec<u32>> {
        let n = self.u64()?;
        if n > MAX_HISTORY {
            return Err(invalid("history length"));
        }
        let mut raw = vec![0u8; n as usize * 4];
        self.read_exact(&mut raw)?;
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect())
    }

    /// The padding before tensor data: consumed (and so checksummed by a
    /// framing stream) but not checked; the frame's checksum covers it.
    fn pad(&mut self) -> io::Result<()> {
        let n = pad_to_align(self.pos);
        if let Src::Stream(r) = &mut self.src {
            if n > self.left {
                return Err(invalid("length past the end of the file"));
            }
            let mut skip = [0u8; DATA_ALIGN as usize];
            r.read_exact(&mut skip[..n as usize])?;
        }
        self.take(n)?;
        Ok(())
    }

    fn data(&mut self, n: u64) -> io::Result<TensorData> {
        if let Src::Mapped { base, .. } = self.src {
            let at = self.take(n)?;
            return Ok(TensorData::Mapped(base + at));
        }
        if n > self.left {
            return Err(invalid("length past the end of the file"));
        }
        let mut data = vec![0u8; n as usize];
        self.read_exact(&mut data)?;
        Ok(TensorData::Host(data))
    }

    fn tensor(&mut self) -> io::Result<Option<TensorImage>> {
        match self.u8()? {
            0 => return Ok(None),
            1 => {}
            _ => return Err(invalid("tensor tag")),
        }
        let dtype = dtype_from(self.u8()?).ok_or_else(|| invalid("dtype"))?;
        let ndim = self.u8()? as usize;
        if ndim > MAX_DIMS {
            return Err(invalid("rank"));
        }
        let mut shape = Vec::with_capacity(ndim);
        let mut numel: u64 = 1;
        for _ in 0..ndim {
            let d = self.u64()?;
            numel = numel.checked_mul(d).ok_or_else(|| invalid("shape"))?;
            shape.push(d as usize);
        }
        let nbytes = self.u64()?;
        if numel.checked_mul(dtype.bytes() as u64) != Some(nbytes) {
            return Err(invalid("byte count disagrees with the shape"));
        }
        self.pad()?;
        let data = self.data(nbytes)?;
        Ok(Some(TensorImage { dtype, shape, data }))
    }

    fn image(&mut self) -> io::Result<CacheImage> {
        let len = self.u64()? as usize;
        let n = self.u64()?;
        if n > MAX_LAYERS {
            return Err(invalid("layer count"));
        }
        let mut layers = Vec::with_capacity(n as usize);
        for _ in 0..n {
            let flags = self.u8()?;
            if flags > 7 {
                return Err(invalid("layer flags"));
            }
            let mut l = LayerImage::default();
            if flags & 1 != 0 {
                let offset = self.u64()? as usize;
                let quant = match self.u8()? {
                    0 => false,
                    1 => true,
                    _ => return Err(invalid("KV quant tag")),
                };
                let keys = self.tensor()?;
                let values = self.tensor()?;
                let (k_scales, v_scales, tail_keys, tail_values) = if quant {
                    (
                        self.tensor()?,
                        self.tensor()?,
                        self.tensor()?,
                        self.tensor()?,
                    )
                } else {
                    (None, None, None, None)
                };
                let ilen = self.u64()? as usize;
                let tail = self.tensor()?;
                let blocks = self.tensor()?;
                l.kv = Some(KvImage {
                    offset,
                    keys,
                    values,
                    quant,
                    k_scales,
                    v_scales,
                    tail_keys,
                    tail_values,
                    indexer: IndexerImage {
                        tail,
                        blocks,
                        len: ilen,
                    },
                });
            }
            if flags & 2 != 0 {
                l.gdn = Some(GdnImage {
                    conv: self.tensor()?,
                    recurrent: self.tensor()?,
                });
            }
            if flags & 4 != 0 {
                let history = self.tokens()?;
                let count = self.u64()?;
                if count > MAX_HISTORY {
                    return Err(invalid("history rows"));
                }
                let mut histories = Vec::new();
                for _ in 0..count {
                    histories.push(self.tokens()?);
                }
                l.ple = Some(PleImage {
                    history,
                    histories,
                    conv: self.tensor()?,
                });
            }
            layers.push(l);
        }
        Ok(CacheImage { len, layers })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn host(dtype: DType, shape: &[usize], seed: u8) -> Option<TensorImage> {
        let n = shape.iter().product::<usize>() * dtype.bytes();
        Some(TensorImage {
            dtype,
            shape: shape.to_vec(),
            data: TensorData::Host((0..n).map(|i| (i as u8).wrapping_mul(31) ^ seed).collect()),
        })
    }

    /// One layer of each kind, with odd sizes so unpadded data would land at
    /// odd offsets (as format 2 did for every value tensor).
    fn sample() -> CacheImage {
        let kv = LayerImage {
            kv: Some(KvImage {
                offset: 5,
                keys: host(DType::BF16, &[1, 2, 5, 3], 1),
                values: host(DType::BF16, &[1, 2, 5, 3], 2),
                quant: false,
                k_scales: None,
                v_scales: None,
                tail_keys: None,
                tail_values: None,
                indexer: IndexerImage {
                    tail: host(DType::BF16, &[1, 1, 3], 3),
                    blocks: None,
                    len: 5,
                },
            }),
            ..Default::default()
        };
        let gdn = LayerImage {
            gdn: Some(GdnImage {
                conv: host(DType::BF16, &[1, 3, 7], 4),
                recurrent: host(DType::F32, &[1, 2, 3, 3], 5),
            }),
            ple: Some(PleImage {
                history: vec![4, 5],
                histories: vec![vec![1], vec![2, 3]],
                conv: host(DType::BF16, &[1, 0, 4], 6),
            }),
            ..Default::default()
        };
        CacheImage {
            len: 5,
            layers: vec![kv, gdn],
        }
    }

    fn tensors(image: &CacheImage) -> Vec<&TensorImage> {
        let mut out = Vec::new();
        for l in &image.layers {
            if let Some(k) = &l.kv {
                out.extend([&k.keys, &k.values, &k.indexer.tail, &k.indexer.blocks]);
            }
            if let Some(g) = &l.gdn {
                out.extend([&g.conv, &g.recurrent]);
            }
            if let Some(p) = &l.ple {
                out.push(&p.conv);
            }
        }
        out.into_iter().flatten().collect()
    }

    #[test]
    fn tensor_data_is_aligned_and_the_mapped_parse_finds_the_same_bytes() {
        let image = sample();
        let mut bytes = Vec::new();
        image.write(&mut bytes).unwrap();
        let streamed = CacheImage::read(&mut &bytes[..], bytes.len() as u64).unwrap();
        let base = 3 * DATA_ALIGN;
        let (mapped, used) = CacheImage::read_mapped(&bytes, base).unwrap();
        assert_eq!(used, bytes.len());
        assert_eq!(mapped.nbytes(), image.nbytes());
        let (want, got, located) = (tensors(&image), tensors(&streamed), tensors(&mapped));
        assert_eq!(want.len(), 6);
        assert_eq!((got.len(), located.len()), (6, 6));
        for ((w, g), m) in want.iter().zip(&got).zip(&located) {
            let TensorData::Host(data) = &w.data else {
                unreachable!()
            };
            assert_eq!((g.dtype, &g.shape), (w.dtype, &w.shape));
            assert_eq!((m.dtype, &m.shape), (w.dtype, &w.shape));
            assert!(matches!(&g.data, TensorData::Host(d) if d == data));
            let TensorData::Mapped(at) = m.data else {
                panic!("the mapped parse copied a tensor")
            };
            assert_eq!(at % DATA_ALIGN, 0, "tensor data at {at}");
            let at = (at - base) as usize;
            assert_eq!(&bytes[at..at + data.len()], &data[..]);
        }
        let ple = mapped.layers[1].ple.as_ref().unwrap();
        assert_eq!(
            (ple.history.clone(), ple.histories.clone()),
            (vec![4, 5], vec![vec![1], vec![2, 3]])
        );
    }

    #[test]
    fn a_short_image_fails_to_parse_both_ways() {
        let mut bytes = Vec::new();
        sample().write(&mut bytes).unwrap();
        for cut in [0, 9, 17, 100, bytes.len() / 2, bytes.len() - 1] {
            let short = &bytes[..cut];
            assert!(
                CacheImage::read(&mut &short[..], short.len() as u64).is_err(),
                "cut {cut}"
            );
            assert!(CacheImage::read_mapped(short, 0).is_err(), "cut {cut}");
        }
    }

    #[test]
    fn a_mapped_tensor_is_not_written() {
        let mut bytes = Vec::new();
        sample().write(&mut bytes).unwrap();
        let (mapped, _) = CacheImage::read_mapped(&bytes, 0).unwrap();
        assert!(mapped.write(&mut Vec::new()).is_err());
    }
}
