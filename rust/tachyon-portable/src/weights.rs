//! Read-only mappings of a safetensors checkpoint. Tensors are borrowed
//! byte ranges of the mapping: nothing is copied at load, and the pages a
//! step does not touch are never read.

use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;
use tachyon_core::{DType, Error};
use tachyon_model::load::{Store, load_dir};

/// A byte range inside one mapped shard. Not aligned: read it with
/// `from_le_bytes`.
#[derive(Clone)]
pub struct Bytes {
    map: Arc<Mmap>,
    start: usize,
    len: usize,
}

impl Bytes {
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

    /// `len` bytes of anonymous process memory, filled by `fill`, for weights
    /// that a loader converted from a file format the mapping cannot serve.
    pub fn owned(len: usize, fill: impl FnOnce(&mut [u8])) -> std::io::Result<Bytes> {
        let mut map = memmap2::MmapMut::map_anon(len.max(1))?;
        fill(&mut map[..len]);
        Ok(Bytes {
            map: Arc::new(map.make_read_only()?),
            start: 0,
            len,
        })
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

    /// `values` as little-endian f32 in process memory.
    pub fn from_f32(values: &[f32]) -> std::io::Result<Self> {
        let bytes = Bytes::owned(values.len() * 4, |out| {
            for (o, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(values) {
                o.copy_from_slice(&v.to_le_bytes());
            }
        })?;
        Ok(Self {
            dtype: DType::F32,
            bytes,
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
        DType::I8 | DType::I32 | DType::U32 => unreachable!("Floats holds only float dtypes"),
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

/// Every shard of a checkpoint directory, mapped read-only.
pub struct Checkpoint {
    store: Store,
    maps: Vec<Arc<Mmap>>,
}

impl Checkpoint {
    pub fn open(dir: &Path) -> Result<Self, Error> {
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
        Ok(Self { store, maps })
    }

    pub fn has(&self, name: &str) -> bool {
        self.store.locate(name).is_some()
    }

    pub fn get(&self, name: &str) -> Result<Tensor, Error> {
        let idx = *self
            .store
            .raw
            .get(name)
            .ok_or_else(|| Error::InvalidConfig(format!("checkpoint has no tensor {name}")))?;
        let info = self.store.shards[idx]
            .tensors
            .get(name)
            .ok_or_else(|| Error::InvalidConfig(format!("checkpoint has no tensor {name}")))?;
        let map = &self.maps[idx];
        let start = usize::try_from(info.offset)
            .map_err(|_| Error::InvalidConfig(format!("{name}: offset past the address space")))?;
        let len = usize::try_from(info.len)
            .map_err(|_| Error::InvalidConfig(format!("{name}: length past the address space")))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| Error::InvalidConfig(format!("{name}: range overflows usize")))?;
        if end > map.len() {
            return Err(Error::InvalidConfig(format!(
                "{name}: data past end of shard"
            )));
        }
        let expect = info
            .shape
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))
            .and_then(|n| n.checked_mul(info.dtype.bytes()))
            .ok_or_else(|| {
                Error::InvalidConfig(format!("{name}: shape {:?} overflows", info.shape))
            })?;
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
        self.maps.iter().map(|m| m.len() as u64).sum()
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
}
