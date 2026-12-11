//! Page-aligned sidecar for tensors the shards store at awkward addresses.
//!
//! A no-copy MLX view needs the tensor's address to be a multiple of its
//! dtype size (MLX refuses to alias a wider dtype over anything else). The
//! MLX-written shards of the Qwen4 checkpoint do not guarantee that: their
//! headers are not padded, so data starts at `8 + header_len`, and for six of
//! seven shards that is not even a multiple of 4. Those tensors (about 80 % of
//! the bytes) would be copied into anonymous memory.
//!
//! The sidecar is one extra file holding byte-exact copies of exactly those
//! tensors, each at a 16 KiB-aligned offset, plus a JSON index. It is written
//! once by `qwen4_prepare_aligned`, never touches the shards, and is mapped
//! like a shard. Sidecar loading is checked against the shards it was made
//! from: file names and sizes, a hash of every safetensors header, and a hash
//! of three 4 KiB samples of every source tensor.

use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::{LoadError, Store};

/// Offset alignment of every tensor in the sidecar (the macOS page size on
/// Apple silicon, which also keeps neighbouring tensors off shared pages).
pub const ALIGN: u64 = 16384;
pub const INDEX_FILE: &str = "aligned.index.json";
pub const DATA_FILE: &str = "aligned.bin";
const VERSION: u32 = 1;
const SAMPLE: u64 = 4096;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
struct ShardId {
    file: String,
    len: u64,
    header_hash: u64,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
struct Entry {
    file: u32,
    src: u64,
    len: u64,
    dst: u64,
    sample: u64,
}

#[derive(Serialize, Deserialize, Debug)]
struct Index {
    version: u32,
    shards: Vec<ShardId>,
    data_len: u64,
    entries: Vec<Entry>,
}

fn io_err(path: &Path, e: impl std::fmt::Display) -> LoadError {
    LoadError::Io {
        path: path.to_path_buf(),
        message: e.to_string(),
    }
}

fn fnv(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

const FNV_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// The three sampled windows of a `len`-byte tensor: head, middle, tail.
fn windows(len: u64) -> Vec<(u64, u64)> {
    if len <= 3 * SAMPLE {
        return vec![(0, len)];
    }
    vec![
        (0, SAMPLE),
        ((len - SAMPLE) / 2, SAMPLE),
        (len - SAMPLE, SAMPLE),
    ]
}

fn sample_of_buf(buf: &[u8]) -> u64 {
    windows(buf.len() as u64)
        .iter()
        .fold(FNV_BASIS, |h, &(o, n)| {
            fnv(h, &buf[o as usize..(o + n) as usize])
        })
}

fn sample_of_file(file: &File, path: &Path, src: u64, len: u64) -> Result<u64, LoadError> {
    let mut h = FNV_BASIS;
    for (o, n) in windows(len) {
        let mut buf = vec![0u8; n as usize];
        file.read_exact_at(&mut buf, src + o)
            .map_err(|e| io_err(path, e))?;
        h = fnv(h, &buf);
    }
    Ok(h)
}

fn shard_ids(store: &Store) -> Result<Vec<ShardId>, LoadError> {
    store
        .shards
        .iter()
        .map(|s| {
            let f = File::open(&s.path).map_err(|e| io_err(&s.path, e))?;
            let mut header = vec![0u8; s.data_start() as usize];
            f.read_exact_at(&mut header, 0)
                .map_err(|e| io_err(&s.path, e))?;
            Ok(ShardId {
                file: s
                    .path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                len: s.file_len,
                header_hash: fnv(FNV_BASIS, &header),
            })
        })
        .collect()
}

/// Outcome of [`prepare`].
#[derive(Debug, Clone, Copy)]
pub struct PrepareReport {
    pub entries: usize,
    pub bytes: u64,
    pub data_len: u64,
}

/// Write the sidecar for `wanted` `(shard, absolute offset, len)` ranges into
/// `out_dir`, reading every copy back and comparing it with its source.
pub fn prepare(
    store: &Store,
    wanted: &[(usize, u64, u64)],
    out_dir: &Path,
) -> Result<PrepareReport, LoadError> {
    std::fs::create_dir_all(out_dir).map_err(|e| io_err(out_dir, e))?;
    let data_path = out_dir.join(DATA_FILE);
    let out = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&data_path)
        .map_err(|e| io_err(&data_path, e))?;
    let unique: BTreeSet<(usize, u64, u64)> = wanted.iter().copied().collect();
    let mut sources: HashMap<usize, File> = HashMap::new();
    let mut entries = Vec::with_capacity(unique.len());
    let mut cursor = 0u64;
    let mut bytes = 0u64;
    for (file, src, len) in unique {
        let shard = store
            .shards
            .get(file)
            .ok_or_else(|| LoadError::Layout(format!("segment references shard {file}")))?;
        if src + len > shard.file_len {
            return Err(LoadError::Layout(format!(
                "range {src}+{len} past the end of {}",
                shard.path.display()
            )));
        }
        let source = match sources.entry(file) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert(File::open(&shard.path).map_err(|e| io_err(&shard.path, e))?)
            }
        };
        let mut buf = vec![0u8; len as usize];
        source
            .read_exact_at(&mut buf, src)
            .map_err(|e| io_err(&shard.path, e))?;
        let dst = cursor.next_multiple_of(ALIGN);
        out.write_all_at(&buf, dst)
            .map_err(|e| io_err(&data_path, e))?;
        let mut back = vec![0u8; len as usize];
        out.read_exact_at(&mut back, dst)
            .map_err(|e| io_err(&data_path, e))?;
        if back != buf {
            return Err(LoadError::Layout(format!(
                "read-back mismatch at sidecar offset {dst}"
            )));
        }
        entries.push(Entry {
            file: file as u32,
            src,
            len,
            dst,
            sample: sample_of_buf(&buf),
        });
        cursor = dst + len;
        bytes += len;
    }
    let data_len = cursor.next_multiple_of(ALIGN);
    out.set_len(data_len).map_err(|e| io_err(&data_path, e))?;
    out.sync_all().map_err(|e| io_err(&data_path, e))?;
    let index = Index {
        version: VERSION,
        shards: shard_ids(store)?,
        data_len,
        entries,
    };
    let index_path = out_dir.join(INDEX_FILE);
    let tmp = out_dir.join(format!("{INDEX_FILE}.tmp"));
    let mut f = File::create(&tmp).map_err(|e| io_err(&tmp, e))?;
    let text = serde_json::to_vec(&index).map_err(|e| LoadError::Json {
        path: index_path.clone(),
        message: e.to_string(),
    })?;
    f.write_all(&text).map_err(|e| io_err(&tmp, e))?;
    f.sync_all().map_err(|e| io_err(&tmp, e))?;
    std::fs::rename(&tmp, &index_path).map_err(|e| io_err(&index_path, e))?;
    Ok(PrepareReport {
        entries: index.entries.len(),
        bytes,
        data_len,
    })
}

/// An opened, validated sidecar.
pub struct Sidecar {
    data: PathBuf,
    shards: Vec<PathBuf>,
    entries: HashMap<(u32, u64, u64), Entry>,
}

impl Sidecar {
    /// `Ok(None)` when `dir` holds no index; an error when it holds one that
    /// does not describe `store` (stale or damaged), so the caller can say so
    /// and fall back to copying.
    pub fn open(dir: &Path, store: &Store) -> Result<Option<Self>, LoadError> {
        let index_path = dir.join(INDEX_FILE);
        let text = match std::fs::read(&index_path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(io_err(&index_path, e)),
        };
        let index: Index = serde_json::from_slice(&text).map_err(|e| LoadError::Json {
            path: index_path.clone(),
            message: e.to_string(),
        })?;
        if index.version != VERSION {
            return Err(LoadError::Index(format!(
                "sidecar version {} (want {VERSION})",
                index.version
            )));
        }
        if index.shards != shard_ids(store)? {
            return Err(LoadError::Index(
                "sidecar was made from different shards (name, size or header differ)".into(),
            ));
        }
        let data = dir.join(DATA_FILE);
        let on_disk = std::fs::metadata(&data)
            .map_err(|e| io_err(&data, e))?
            .len();
        if on_disk != index.data_len {
            return Err(LoadError::Index(format!(
                "sidecar data is {on_disk} bytes, index says {}",
                index.data_len
            )));
        }
        let entries = index
            .entries
            .iter()
            .map(|e| ((e.file, e.src, e.len), *e))
            .collect();
        Ok(Some(Self {
            data,
            shards: store.shards.iter().map(|s| s.path.clone()).collect(),
            entries,
        }))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Where the aligned copy of shard `file` bytes `src..src+len` lives, after
    /// re-checking its samples against the shard. `Ok(None)` if not covered.
    pub fn locate(
        &self,
        file: usize,
        src: u64,
        len: u64,
    ) -> Result<Option<(&Path, u64)>, LoadError> {
        let Some(e) = self.entries.get(&(file as u32, src, len)) else {
            return Ok(None);
        };
        let path = &self.shards[file];
        let f = File::open(path).map_err(|err| io_err(path, err))?;
        if sample_of_file(&f, path, src, len)? != e.sample {
            return Err(LoadError::Index(format!(
                "sidecar sample mismatch for {}:{src}+{len}",
                path.display()
            )));
        }
        Ok(Some((&self.data, e.dst)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_cover_short_and_long_tensors() {
        assert_eq!(windows(10), vec![(0, 10)]);
        assert_eq!(windows(3 * SAMPLE), vec![(0, 3 * SAMPLE)]);
        let w = windows(1 << 20);
        assert_eq!(w.len(), 3);
        assert_eq!(w[0], (0, SAMPLE));
        assert_eq!(w[2], ((1 << 20) - SAMPLE, SAMPLE));
    }

    #[test]
    fn buffer_and_file_samples_agree() {
        let dir = std::env::temp_dir().join(format!("tachyon-aligned-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("f.bin");
        let bytes: Vec<u8> = (0..100_003u32).map(|i| (i * 31 % 251) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let f = File::open(&path).unwrap();
        for (src, len) in [(0u64, 100_003u64), (7, 50_000), (13, 5)] {
            let want = sample_of_buf(&bytes[src as usize..(src + len) as usize]);
            assert_eq!(sample_of_file(&f, &path, src, len).unwrap(), want);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
