//! Read-only mappings of a safetensors checkpoint. Tensors are borrowed
//! byte ranges of the mapping: nothing is copied at load, and the pages a
//! step does not touch are never read.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;
use tachyon_core::{DType, Error};
use tachyon_formats::{GgmlType, GgufFile, dequantize_tensor};
use tachyon_model::load::{Store, load_dir};
use tachyon_model::qwen4::config::Qwen4Config;
use tachyon_model::tokenizer::Tokenizer;

use crate::kernels::{GgufWeights, Weights};

/// A byte range inside one mapped shard. Not aligned: read it with
/// `from_le_bytes`.
#[derive(Clone)]
pub struct Bytes {
    map: Arc<Mmap>,
    start: usize,
    len: usize,
}

impl Bytes {
    #[cfg(test)]
    pub(crate) fn from_slice(data: &[u8]) -> Self {
        let mut map = memmap2::MmapMut::map_anon(data.len()).unwrap();
        map.copy_from_slice(data);
        Self {
            map: Arc::new(map.make_read_only().unwrap()),
            start: 0,
            len: data.len(),
        }
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.map[self.start..self.start + self.len]
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn slice(&self, offset: usize, len: usize) -> Bytes {
        assert!(offset + len <= self.len, "byte range past the tensor");
        Bytes {
            map: self.map.clone(),
            start: self.start + offset,
            len,
        }
    }

    /// A copy in anonymous process memory. The OS drops a clean page of the
    /// file mapping under memory pressure and reads it back on the next
    /// touch; a copy stays (or goes to swap, as any process memory), so the
    /// weights every step reads are not evicted for experts. Copies of a huge
    /// page or more ask for transparent huge pages.
    pub fn resident(&self) -> std::io::Result<Bytes> {
        if self.len == 0 {
            return Ok(self.clone());
        }
        advise(std::slice::from_ref(self), Access::WillNeed);
        let mut copy = memmap2::MmapMut::map_anon(self.len)?;
        #[cfg(target_os = "linux")]
        if self.len >= HUGE_PAGE {
            let _ = copy.advise(memmap2::Advice::HugePage);
        }
        copy.copy_from_slice(self.as_slice());
        self.page_out();
        Ok(Bytes {
            map: Arc::new(copy.make_read_only()?),
            start: 0,
            len: self.len,
        })
    }

    /// Drops the whole pages of this range from the page cache now. After a
    /// copy the file pages are never read again, but the copy touched them,
    /// so the kernel would keep them ahead of the experts read ahead later
    /// (which it files as not yet used) and evict those first.
    #[cfg(target_os = "linux")]
    fn page_out(&self) {
        // SAFETY: sysconf has no preconditions.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
        let at = self.as_slice().as_ptr() as usize;
        let (start, end) = (at.next_multiple_of(page), (at + self.len) / page * page);
        if end > start {
            // SAFETY: a whole-page range inside a live read-only mapping;
            // MADV_PAGEOUT reclaims clean file pages and changes no contents
            // (a later read faults them back in). Kernels before 5.4 refuse
            // it, which leaves the pages to the usual reclaim.
            unsafe {
                libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_PAGEOUT);
            }
        }
    }

    #[cfg(not(target_os = "linux"))]
    fn page_out(&self) {}
}

#[cfg(target_os = "linux")]
const HUGE_PAGE: usize = 2 << 20;

/// How mapped weights will be read: a hint to the OS, a no-op where it has
/// none (non-Unix).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    /// Read soon: start reading the pages in the background now.
    WillNeed,
    /// Read in scattered pieces: a fault reads its own page, not the pages
    /// around it.
    Random,
}

/// The largest range one `WillNeed` hint covers. Linux reads at most
/// max(read-ahead window, largest device request) for one `MADV_WILLNEED`
/// and drops the rest; 128 KiB is the default window, so longer ranges are
/// hinted in pieces of this size.
const WILLNEED_PIECE: usize = 128 << 10;

/// Hints `access` for every range, merging ranges that touch inside one
/// shard into one span first (expert slices of a bank are adjacent).
pub fn advise(ranges: &[Bytes], access: Access) {
    for (map, start, len) in spans(ranges) {
        match access {
            Access::WillNeed => {
                let mut off = 0;
                while off < len {
                    let n = WILLNEED_PIECE.min(len - off);
                    hint(map, start + off, n, access);
                    off += n;
                }
            }
            Access::Random => hint(map, start, len, access),
        }
    }
}

/// Ranges merged into maximal spans per shard, in shard and offset order.
fn spans(ranges: &[Bytes]) -> Vec<(&Mmap, usize, usize)> {
    let mut sorted: Vec<&Bytes> = ranges.iter().filter(|b| b.len > 0).collect();
    sorted.sort_by_key(|b| (Arc::as_ptr(&b.map) as usize, b.start));
    let mut out: Vec<(&Mmap, usize, usize)> = Vec::new();
    for b in sorted {
        if let Some((map, start, len)) = out.last_mut()
            && std::ptr::eq(*map, &*b.map)
            && b.start <= *start + *len
        {
            *len = (*len).max(b.start + b.len - *start);
            continue;
        }
        out.push((&*b.map, b.start, b.len));
    }
    out
}

#[cfg(unix)]
fn hint(map: &Mmap, start: usize, len: usize, access: Access) {
    let advice = match access {
        Access::WillNeed => memmap2::Advice::WillNeed,
        Access::Random => memmap2::Advice::Random,
    };
    // A hint: a refusal changes how fast pages arrive, not what they hold.
    let _ = map.advise_range(advice, start, len);
}

#[cfg(not(unix))]
fn hint(_map: &Mmap, _start: usize, _len: usize, _access: Access) {}

/// A float array stored as BF16, F16 or F32, widened to f32 on read.
#[derive(Clone)]
pub struct Floats {
    pub dtype: DType,
    pub bytes: Bytes,
}

impl Floats {
    /// [`Bytes::resident`] of the values.
    pub fn resident(&self) -> std::io::Result<Floats> {
        Ok(Floats {
            dtype: self.dtype,
            bytes: self.bytes.resident()?,
        })
    }

    pub fn new(dtype: DType, bytes: Bytes) -> Result<Self, Error> {
        match dtype {
            DType::BF16 | DType::F16 | DType::F32 => Ok(Self { dtype, bytes }),
            other => Err(Error::UnsupportedDType(other)),
        }
    }

    pub fn len(&self) -> usize {
        self.bytes.len() / self.dtype.bytes()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn slice(&self, start: usize, len: usize) -> Floats {
        let w = self.dtype.bytes();
        Floats {
            dtype: self.dtype,
            bytes: self.bytes.slice(start * w, len * w),
        }
    }

    pub fn to_vec(&self) -> Vec<f32> {
        let raw = self.bytes.as_slice();
        (0..self.len())
            .map(|i| load_f32(self.dtype, raw, i))
            .collect()
    }
}

#[inline]
pub fn load_f32(dtype: DType, raw: &[u8], i: usize) -> f32 {
    match dtype {
        DType::BF16 => {
            f32::from_bits((u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]) as u32) << 16)
        }
        DType::F16 => f16_to_f32(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]])),
        DType::F32 => {
            f32::from_le_bytes([raw[4 * i], raw[4 * i + 1], raw[4 * i + 2], raw[4 * i + 3]])
        }
        DType::I32 | DType::U32 => unreachable!("Floats holds only float dtypes"),
    }
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    let bits = match (exp, man) {
        (0, 0) => sign,
        (0, _) => {
            let mut e = 127 - 15 + 1;
            let mut m = man;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x3ff) << 13)
        }
        (0x1f, _) => sign | 0x7f80_0000 | (man << 13),
        _ => sign | ((exp + 127 - 15) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

/// One checkpoint tensor: dtype, shape and its bytes in the mapping.
#[derive(Clone)]
pub struct Tensor {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: Bytes,
}

impl Tensor {
    /// The `i`-th slice along the first axis.
    pub fn select(&self, i: usize) -> Result<Tensor, Error> {
        let (&n, rest) = self
            .shape
            .split_first()
            .ok_or_else(|| Error::InvalidConfig(format!("{}: scalar has no axis", self.name)))?;
        if i >= n {
            return Err(Error::InvalidConfig(format!(
                "{}: index {i} past axis 0 of {n}",
                self.name
            )));
        }
        let len = self.bytes.len() / n;
        Ok(Tensor {
            name: format!("{}[{i}]", self.name),
            dtype: self.dtype,
            shape: rest.to_vec(),
            bytes: self.bytes.slice(i * len, len),
        })
    }

    pub fn floats(&self) -> Result<Floats, Error> {
        Floats::new(self.dtype, self.bytes.clone())
            .map_err(|e| Error::InvalidConfig(format!("{}: {e}", self.name)))
    }

    pub fn to_f32(&self) -> Result<Vec<f32>, Error> {
        Ok(self.floats()?.to_vec())
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// One mapped GGUF tensor: GGML dims `[ne0, ...]` where `ne0` is contiguous.
#[derive(Clone)]
pub struct GgufTensor {
    pub name: String,
    pub ty: GgmlType,
    pub dims: Vec<usize>,
    pub bytes: Bytes,
}

impl GgufTensor {
    pub fn numel(&self) -> usize {
        self.dims.iter().product()
    }

    pub fn to_f32(&self) -> Result<Vec<f32>, Error> {
        let dims: Vec<u64> = self.dims.iter().map(|&d| d as u64).collect();
        dequantize_tensor(self.ty, &dims, self.bytes.as_slice())
            .map_err(|e| Error::InvalidConfig(format!("{}: {e}", self.name)))
    }

    /// Reshape/view 1D `[ne0]` as 2D `[ne0, 1]`, or validate 2D `[ne0, ne1]`.
    pub fn matrix_dims(&self) -> Result<(usize, usize), Error> {
        match self.dims.as_slice() {
            &[cols] => Ok((1, cols)),
            &[cols, rows] => Ok((rows, cols)),
            other => Err(Error::InvalidConfig(format!(
                "{}: expected 1D or 2D tensor, got dims {other:?}",
                self.name
            ))),
        }
    }

    pub(crate) fn stack_rows(&self, other: &Self, force_copy: bool) -> Result<Option<Self>, Error> {
        let (a, cols) = self.matrix_dims()?;
        let (b, other_cols) = other.matrix_dims()?;
        if self.ty != other.ty || cols != other_cols {
            return Ok(None);
        }
        let rows = a
            .checked_add(b)
            .ok_or_else(|| Error::ShapeOverflow(vec![a, b]))?;
        let len = self
            .bytes
            .len()
            .checked_add(other.bytes.len())
            .ok_or_else(|| Error::ShapeOverflow(vec![rows, cols]))?;
        let bytes = if !force_copy
            && Arc::ptr_eq(&self.bytes.map, &other.bytes.map)
            && self.bytes.start + self.bytes.len == other.bytes.start
        {
            Bytes {
                map: self.bytes.map.clone(),
                start: self.bytes.start,
                len,
            }
        } else {
            let mut map = memmap2::MmapMut::map_anon(len).map_err(|e| Error::Io(e.to_string()))?;
            let (first, second) = map.split_at_mut(self.bytes.len());
            first.copy_from_slice(self.bytes.as_slice());
            second.copy_from_slice(other.bytes.as_slice());
            Bytes {
                map: Arc::new(map.make_read_only().map_err(|e| Error::Io(e.to_string()))?),
                start: 0,
                len,
            }
        };
        Ok(Some(Self {
            name: format!("{}+{}", self.name, other.name),
            ty: self.ty,
            dims: vec![cols, rows],
            bytes,
        }))
    }

    pub fn row_slice(&self, row_start: usize, row_count: usize) -> Result<GgufTensor, Error> {
        let (rows, cols) = self.matrix_dims()?;
        if row_start + row_count > rows {
            return Err(Error::InvalidConfig(format!(
                "{}: row slice {row_start}..{} out of {rows}",
                self.name,
                row_start + row_count
            )));
        }
        let bs = self.ty.block_size() as usize;
        let bb = self.ty.block_bytes() as usize;
        if !cols.is_multiple_of(bs) {
            return Err(Error::InvalidConfig(format!(
                "{}: cols {cols} not divisible by {:?} block size {bs}",
                self.name, self.ty
            )));
        }
        let row_bytes = (cols / bs) * bb;
        Ok(GgufTensor {
            name: format!("{}[{row_start}..{}]", self.name, row_start + row_count),
            ty: self.ty,
            dims: vec![cols, row_count],
            bytes: self
                .bytes
                .slice(row_start * row_bytes, row_count * row_bytes),
        })
    }

    /// Select the `i`-th matrix `[ne0, ne1]` along axis 2 of `[ne0, ne1, ne2]`.
    pub fn select_expert(&self, i: usize) -> Result<GgufTensor, Error> {
        let &[cols, rows, count] = self.dims.as_slice() else {
            return Err(Error::InvalidConfig(format!(
                "{}: expected 3D expert tensor, got {:?}",
                self.name, self.dims
            )));
        };
        if i >= count {
            return Err(Error::InvalidConfig(format!(
                "{}: expert index {i} past {count}",
                self.name
            )));
        }
        let bs = self.ty.block_size() as usize;
        let bb = self.ty.block_bytes() as usize;
        if !cols.is_multiple_of(bs) {
            return Err(Error::InvalidConfig(format!(
                "{}: cols {cols} not divisible by {:?} block size {bs}",
                self.name, self.ty
            )));
        }
        let len = rows * (cols / bs) * bb;
        Ok(GgufTensor {
            name: format!("{}[{i}]", self.name),
            ty: self.ty,
            dims: vec![cols, rows],
            bytes: self.bytes.slice(i * len, len),
        })
    }

    /// Convert 1D/2D tensor into `[rows, cols]` `Weights`.
    pub fn into_weights(&self) -> Result<(usize, usize, Weights), Error> {
        let (rows, cols) = self.matrix_dims()?;
        let weights = match self.ty {
            GgmlType::F32 => Weights::Dense(Floats::new(DType::F32, self.bytes.clone())?),
            GgmlType::F16 => Weights::Dense(Floats::new(DType::F16, self.bytes.clone())?),
            GgmlType::Bf16 => Weights::Dense(Floats::new(DType::BF16, self.bytes.clone())?),
            ty => {
                let bs = ty.block_size() as usize;
                let bb = ty.block_bytes() as usize;
                if !cols.is_multiple_of(bs) {
                    return Err(Error::InvalidConfig(format!(
                        "{}: cols {cols} not divisible by {ty:?} block size {bs}",
                        self.name
                    )));
                }
                let expect = rows * (cols / bs) * bb;
                if expect != self.bytes.len() {
                    return Err(Error::InvalidConfig(format!(
                        "{}: expected {expect} bytes, got {}",
                        self.name,
                        self.bytes.len()
                    )));
                }
                Weights::Gguf(GgufWeights {
                    ty,
                    bytes: self.bytes.clone(),
                })
            }
        };
        Ok((rows, cols, weights))
    }
}

struct GgufLoc {
    shard: usize,
    ty: GgmlType,
    dims: Vec<usize>,
    start: usize,
    len: usize,
}

struct GgufCheckpoint {
    maps: Vec<Arc<Mmap>>,
    tensors: HashMap<String, GgufLoc>,
}

enum CheckpointKind {
    Safetensors { store: Store, maps: Vec<Arc<Mmap>> },
    Gguf(GgufCheckpoint),
}

/// Every shard of a checkpoint directory or GGUF file, mapped read-only.
pub struct Checkpoint {
    kind: CheckpointKind,
}

fn discover_gguf_shards(path: &Path) -> Result<Vec<PathBuf>, Error> {
    if path.is_file() {
        if let (Some(parent), Some(stem)) =
            (path.parent(), path.file_stem().and_then(|s| s.to_str()))
            && let Some((prefix, _)) = stem.rsplit_once("-of-")
            && let Some((base, _)) = prefix.rsplit_once('-')
        {
            let mut shards: Vec<PathBuf> = std::fs::read_dir(parent)
                .map_err(|e| Error::Io(format!("{}: {e}", parent.display())))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.is_file()
                        && p.extension().and_then(|e| e.to_str()) == Some("gguf")
                        && p.file_stem()
                            .and_then(|s| s.to_str())
                            .is_some_and(|s| s.starts_with(base) && s.contains("-of-"))
                })
                .collect();
            shards.sort();
            if !shards.is_empty() {
                return Ok(shards);
            }
        }
        return Ok(vec![path.to_path_buf()]);
    }
    let mut shards: Vec<PathBuf> = std::fs::read_dir(path)
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("gguf"))
        .collect();
    shards.sort();
    Ok(shards)
}

pub fn has_gguf(path: &Path) -> bool {
    if path.is_file() {
        return path.extension().and_then(|e| e.to_str()) == Some("gguf");
    }
    if path.join("config.json").is_file() {
        return false;
    }
    std::fs::read_dir(path)
        .ok()
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .any(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("gguf"))
}

impl Checkpoint {
    pub fn open(dir: &Path) -> Result<Self, Error> {
        if has_gguf(dir) {
            let paths = discover_gguf_shards(dir)?;
            if paths.is_empty() {
                return Err(Error::Io(format!(
                    "{}: no .gguf shards found",
                    dir.display()
                )));
            }
            let mut maps = Vec::with_capacity(paths.len());
            let mut tensors = HashMap::new();
            for (shard_idx, shard_path) in paths.iter().enumerate() {
                let file = File::open(shard_path)
                    .map_err(|e| Error::Io(format!("{}: {e}", shard_path.display())))?;
                // SAFETY: read-only checkpoint shard.
                let map = unsafe { Mmap::map(&file) }
                    .map_err(|e| Error::Io(format!("{}: {e}", shard_path.display())))?;
                let gguf = GgufFile::parse(&map)
                    .map_err(|e| Error::InvalidConfig(format!("{}: {e}", shard_path.display())))?;
                let data_off = gguf.data_offset();
                for info in gguf.tensors() {
                    let start = data_off + info.offset() as usize;
                    let len = info.n_bytes() as usize;
                    let dims: Vec<usize> = info.dims().iter().map(|&d| d as usize).collect();
                    tensors.insert(
                        info.name().to_owned(),
                        GgufLoc {
                            shard: shard_idx,
                            ty: info.ggml_type(),
                            dims,
                            start,
                            len,
                        },
                    );
                }
                maps.push(Arc::new(map));
            }
            return Ok(Self {
                kind: CheckpointKind::Gguf(GgufCheckpoint { maps, tensors }),
            });
        }

        let store = load_dir(dir).map_err(|e| Error::Io(e.to_string()))?;
        let mut maps = Vec::with_capacity(store.shards.len());
        for shard in &store.shards {
            let file = File::open(&shard.path)
                .map_err(|e| Error::Io(format!("{}: {e}", shard.path.display())))?;
            // SAFETY: the checkpoint is read-only input; nothing in this
            // process writes it, and a concurrent writer is outside the contract.
            let map = unsafe { Mmap::map(&file) }
                .map_err(|e| Error::Io(format!("{}: {e}", shard.path.display())))?;
            maps.push(Arc::new(map));
        }
        Ok(Self {
            kind: CheckpointKind::Safetensors { store, maps },
        })
    }

    pub fn is_gguf(&self) -> bool {
        matches!(self.kind, CheckpointKind::Gguf(_))
    }

    pub fn qwen4_config(&self) -> Result<Option<Qwen4Config>, Error> {
        let CheckpointKind::Gguf(g) = &self.kind else {
            return Ok(None);
        };
        let gguf = GgufFile::parse(&g.maps[0])
            .map_err(|e| Error::InvalidConfig(format!("gguf header: {e}")))?;
        Ok(Some(Qwen4Config::from_gguf(&gguf)?))
    }

    pub fn gguf_tokenizer(&self) -> Result<Option<Tokenizer>, Error> {
        let CheckpointKind::Gguf(g) = &self.kind else {
            return Ok(None);
        };
        let gguf = GgufFile::parse(&g.maps[0])
            .map_err(|e| Error::InvalidConfig(format!("gguf header: {e}")))?;
        Ok(Some(Tokenizer::from_gguf(&gguf)?))
    }

    pub fn has(&self, name: &str) -> bool {
        match &self.kind {
            CheckpointKind::Safetensors { store, .. } => store.locate(name).is_some(),
            CheckpointKind::Gguf(g) => g.tensors.contains_key(name),
        }
    }

    pub fn get_gguf(&self, name: &str) -> Result<GgufTensor, Error> {
        let CheckpointKind::Gguf(g) = &self.kind else {
            return Err(Error::InvalidConfig("not a GGUF checkpoint".into()));
        };
        let loc = g
            .tensors
            .get(name)
            .ok_or_else(|| Error::InvalidConfig(format!("gguf checkpoint has no tensor {name}")))?;
        let map = &g.maps[loc.shard];
        Ok(GgufTensor {
            name: name.to_string(),
            ty: loc.ty,
            dims: loc.dims.clone(),
            bytes: Bytes {
                map: map.clone(),
                start: loc.start,
                len: loc.len,
            },
        })
    }

    pub fn get(&self, name: &str) -> Result<Tensor, Error> {
        let CheckpointKind::Safetensors { store, maps } = &self.kind else {
            return Err(Error::InvalidConfig(
                "get() called on a GGUF checkpoint; use get_gguf()".into(),
            ));
        };
        let idx = *store
            .raw
            .get(name)
            .ok_or_else(|| Error::InvalidConfig(format!("checkpoint has no tensor {name}")))?;
        let info = store.shards[idx]
            .tensors
            .get(name)
            .ok_or_else(|| Error::InvalidConfig(format!("checkpoint has no tensor {name}")))?;
        let map = &maps[idx];
        let (start, len) = (info.offset as usize, info.len as usize);
        if start + len > map.len() {
            return Err(Error::InvalidConfig(format!(
                "{name}: data past end of shard"
            )));
        }
        let expect = info.shape.iter().product::<usize>() * info.dtype.bytes();
        if expect != len {
            return Err(Error::InvalidConfig(format!(
                "{name}: {len} bytes for shape {:?} {:?}",
                info.shape, info.dtype
            )));
        }
        Ok(Tensor {
            name: name.to_string(),
            dtype: info.dtype,
            shape: info.shape.clone(),
            bytes: Bytes {
                map: map.clone(),
                start,
                len,
            },
        })
    }

    pub fn mapped_bytes(&self) -> u64 {
        match &self.kind {
            CheckpointKind::Safetensors { maps, .. } => maps.iter().map(|m| m.len() as u64).sum(),
            CheckpointKind::Gguf(g) => g.maps.iter().map(|m| m.len() as u64).sum(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mapped(len: usize) -> Arc<Mmap> {
        let path = std::env::temp_dir().join(format!(
            "tachyon-portable-spans-{}-{len}",
            std::process::id()
        ));
        std::fs::write(&path, vec![7u8; len]).unwrap();
        let file = File::open(&path).unwrap();
        // SAFETY: a private temp file nothing else writes.
        let map = Arc::new(unsafe { Mmap::map(&file) }.unwrap());
        std::fs::remove_file(&path).unwrap();
        map
    }

    fn range(map: &Arc<Mmap>, start: usize, len: usize) -> Bytes {
        Bytes {
            map: map.clone(),
            start,
            len,
        }
    }

    #[cfg(feature = "vulkan")]
    fn expert_matrices(count: usize) -> Vec<crate::kernels::Linear> {
        use crate::kernels::Linear;

        let mut map = memmap2::MmapMut::map_anon(count * 34).unwrap();
        for (i, block) in map.as_chunks_mut::<34>().0.iter_mut().enumerate() {
            block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
            block[2..].fill((i + 1) as u8);
        }
        let map = Arc::new(map.make_read_only().unwrap());
        (0..count)
            .map(|id| Linear {
                id,
                rows: 1,
                cols: 32,
                weights: Weights::Gguf(GgufWeights {
                    ty: GgmlType::Q8_0,
                    bytes: range(&map, id * 34, 34),
                }),
            })
            .collect()
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn vulkan_batches_distinct_experts_with_unaligned_weights() {
        use crate::kernels::{LinearJob, create};

        let gpu = create("vulkan").unwrap();
        let matrices = expert_matrices(3);
        let inputs = [[1.; 32], [2.; 32], [-3.; 32]];
        for count in [3, 28, 29, 57] {
            let mut outputs = vec![[0.]; count];
            let mut jobs: Vec<_> = matrices
                .iter()
                .cycle()
                .zip(inputs.iter().cycle())
                .zip(&mut outputs)
                .map(|((w, x), y)| LinearJob { w, x, rows: 1, y })
                .collect();
            gpu.linears(&mut jobs).unwrap();
            for (i, output) in outputs.iter().enumerate() {
                assert_eq!(output[0], [32., 128., -288.][i % 3]);
            }
        }
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn resident_experts_follow_routes_across_banks_and_repeated_ids() {
        use crate::device::ExpertBank;
        use crate::kernels::{LinearJob, create};

        let matrices = expert_matrices(9);
        let mut gpu = create("vulkan-resident").unwrap();
        gpu.prepare_experts(&ExpertBank {
            layer: 0,
            router: vec![0.; 96],
            gate: matrices[..3].to_vec(),
            up: matrices[3..6].to_vec(),
            down: matrices[6..].to_vec(),
            top_k: 2,
        })
        .unwrap();
        let mut single = [0.; 3];
        gpu.linears(&mut [LinearJob {
            w: &matrices[8],
            x: &[1.; 96],
            rows: 3,
            y: &mut single,
        }])
        .unwrap();
        assert_eq!(single, [288.; 3]);
        // Cross the 28-slot boundary with repeated rows and a different
        // output length for each expert.
        let x: Vec<f32> = (1..=35).flat_map(|i| [i as f32; 32]).collect();
        let mut a = [0.; 17];
        let mut b = [0.; 18];
        gpu.linears(&mut [
            LinearJob {
                w: &matrices[2],
                x: &x[..17 * 32],
                rows: 17,
                y: &mut a,
            },
            LinearJob {
                w: &matrices[4],
                x: &x[17 * 32..],
                rows: 18,
                y: &mut b,
            },
        ])
        .unwrap();
        for (i, &v) in a.iter().chain(&b).enumerate() {
            assert_eq!(v, 32. * (i + 1) as f32 * if i < 17 { 3. } else { 5. });
        }
        // Include a mixed-bank call that must fall back to staging.
        for route in [
            [2, 5, 0, 3],
            [7, 6, 8, 7],
            [4, 1, 3, 0],
            [0, 7, 4, 6],
            [3, 0, 5, 2],
        ] {
            let inputs = [[1.; 32], [2.; 32], [-3.; 32], [4.; 32]];
            let mut outputs = [[0.]; 4];
            let mut jobs: Vec<_> = route
                .iter()
                .zip(&inputs)
                .zip(&mut outputs)
                .map(|((&id, x), y)| LinearJob {
                    w: &matrices[id],
                    x,
                    rows: 1,
                    y,
                })
                .collect();
            gpu.linears(&mut jobs).unwrap();
            for (i, id) in route.iter().enumerate() {
                assert_eq!(outputs[i][0], 32. * (id + 1) as f32 * inputs[i][0]);
            }
        }
    }

    #[test]
    fn spans_merge_touching_ranges_per_shard() {
        let a = mapped(1 << 20);
        let b = mapped(1 << 19);
        let ranges = [
            range(&a, 300, 100),
            range(&b, 0, 64),
            range(&a, 0, 100),
            range(&a, 100, 50),
            range(&a, 120, 10),
            range(&a, 500, 0),
            range(&b, 64, 64),
        ];
        let mut got: Vec<(bool, usize, usize)> = spans(&ranges)
            .into_iter()
            .map(|(m, s, l)| (std::ptr::eq(m, &*a), s, l))
            .collect();
        got.sort();
        assert_eq!(got, vec![(false, 0, 128), (true, 0, 150), (true, 300, 100)]);
    }

    #[test]
    fn hints_leave_the_bytes_alone() {
        let a = mapped(3 << 20);
        let all = [range(&a, 0, a.len()), range(&a, 12345, 1 << 20)];
        advise(&all, Access::Random);
        advise(&all, Access::WillNeed);
        assert!(a.iter().all(|&x| x == 7));
    }

    #[test]
    fn gguf_checkpoint_config_and_tokenizer_match_golden() {
        let dir = tachyon_model::default_checkpoint_dir();
        if !has_gguf(&dir) {
            return;
        }
        let ck = Checkpoint::open(&dir).expect("open gguf checkpoint");
        assert!(ck.is_gguf());
        assert!(ck.has("blk.0.ffn_gate_exps.weight"));
        assert!(ck.has("per_layer_token_embd.weight"));

        let cfg = ck.qwen4_config().expect("config").expect("some config");
        assert_eq!(cfg.n_layers, 40);
        assert_eq!(cfg.hidden, 2048);
        assert_eq!(cfg.ple.len(), 1);
        assert_eq!(cfg.ple[0].layer, 1);
        assert_eq!(cfg.ple[0].ngram.head_dim, 128);
        assert_eq!(cfg.ple_dim, 2048);

        let tok = ck.gguf_tokenizer().expect("tok").expect("some tok");
        const GOLDEN: [u32; 34] = [
            248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198, 248045, 846,
            198, 7734, 264, 2716, 12654, 709, 421, 16915, 287, 264, 10278, 1103, 13, 248046, 198,
            248045, 74455, 198, 248068,
        ];
        let ids =
            tok.encode_chat_prompt("Write a short Python function that reverses a linked list.");
        assert_eq!(ids, GOLDEN);

        let check = |name: &str, bs: usize, exp_sum: f32, exp0: f32| {
            let t = ck.get_gguf(name).unwrap();
            let t2 = if t.dims.len() == 3 {
                t.select_expert(0).unwrap()
            } else {
                t
            };
            let row = t2.row_slice(0, 1).unwrap();
            let mut out = vec![0.0f32; row.dims[0]];
            let (_, _, w) = row.into_weights().unwrap();
            let lin = crate::kernels::Linear {
                id: 0,
                rows: 1,
                cols: row.dims[0],
                weights: w,
            };
            crate::reference::dequant_row(&lin, 0, &mut out);
            let s: f32 = out[..bs].iter().sum();
            assert!(
                (s - exp_sum).abs() < 1e-4,
                "{name}: got sum {s} vs {exp_sum}, first={:?}",
                &out[..6]
            );
            assert!(
                (out[0] - exp0).abs() < 1e-5,
                "{name}: got out[0] {} vs {exp0}",
                out[0]
            );
        };
        check("blk.0.hc_attn_down_inject.weight", 32, 0.126559, 0.006472);
        check("blk.0.ffn_gate_exps.weight", 256, -0.122496, 0.022562);
        check("blk.0.ffn_down_exps.weight", 256, 0.037381, 0.017084);
        check("output.weight", 256, -0.298205, 0.043701);
        check("token_embd.weight", 256, -0.029585, 0.000438);
        check("per_layer_token_embd.weight", 32, -1.694913, 0.303497);
    }
}
