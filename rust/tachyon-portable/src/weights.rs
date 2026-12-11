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
}

/// A float array stored as BF16, F16 or F32, widened to f32 on read.
#[derive(Clone)]
pub struct Floats {
    pub dtype: DType,
    pub bytes: Bytes,
}

impl Floats {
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
        self.maps.iter().map(|m| m.len() as u64).sum()
    }
}
