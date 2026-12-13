//! Header-only safetensors reader: validates and maps byte ranges.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde::Deserialize;
use tachyon_core::DType;

use super::LoadError;
use super::sanitize::{Segment, TensorView};

/// No real safetensors header comes close; this only bounds a corrupt length.
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// Absolute byte offset of the tensor data in the shard file.
    pub offset: u64,
    pub len: u64,
}

#[derive(Clone, Debug)]
pub struct Shard {
    pub path: PathBuf,
    pub file_len: u64,
    pub header_len: u64,
    /// Bytes after the header (the tensor data section).
    pub data_len: u64,
    pub tensors: BTreeMap<String, TensorInfo>,
}

impl Shard {
    /// Absolute offset of the first data byte.
    pub fn data_start(&self) -> u64 {
        8 + self.header_len
    }
}

#[derive(Clone, Debug)]
pub struct Store {
    pub dir: PathBuf,
    pub shards: Vec<Shard>,
    /// Raw checkpoint tensor name -> shard index.
    pub raw: BTreeMap<String, usize>,
    pub index_total_bytes: Option<u64>,
    pub index_total_parameters: Option<u64>,
}

impl Store {
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn tensor_count(&self) -> usize {
        self.raw.len()
    }

    /// Sum of all shard data sections as reported by the files themselves.
    pub fn shard_bytes(&self) -> u64 {
        self.shards.iter().map(|s| s.data_len).sum()
    }

    /// Sum of the mapped tensor byte ranges.
    pub fn tensor_bytes(&self) -> u64 {
        self.raw
            .iter()
            .filter_map(|(name, idx)| self.shards[*idx].tensors.get(name))
            .map(|t| t.len)
            .sum()
    }

    /// Name -> `(shard, dtype, shape, absolute byte range)` lookup.
    pub fn locate(&self, name: &str) -> Option<(&Shard, &TensorInfo)> {
        let idx = *self.raw.get(name)?;
        let shard = self.shards.get(idx)?;
        Some((shard, shard.tensors.get(name)?))
    }

    pub fn read_raw(&self, name: &str) -> Result<Vec<u8>, LoadError> {
        let idx = *self
            .raw
            .get(name)
            .ok_or_else(|| LoadError::Index(format!("tensor {name} is not in the store")))?;
        let info = self.shards[idx]
            .tensors
            .get(name)
            .ok_or_else(|| LoadError::MissingTensor {
                name: name.to_string(),
                shard: self.shards[idx].path.clone(),
            })?;
        let mut buf = alloc(info.len)?;
        read_segments(
            self,
            &[Segment {
                file: idx,
                offset: info.offset,
                len: info.len,
            }],
            &mut buf,
        )?;
        Ok(buf)
    }

    /// Read a logical view, concatenating its segments in order. Copies exactly
    /// that tensor, never the checkpoint.
    pub fn read_view(&self, view: &TensorView) -> Result<Vec<u8>, LoadError> {
        let mut buf = alloc(view.nbytes())?;
        read_segments(self, &view.segments, &mut buf)?;
        Ok(buf)
    }
}

fn alloc(len: u64) -> Result<Vec<u8>, LoadError> {
    let len = usize::try_from(len)
        .map_err(|_| LoadError::Layout(format!("tensor of {len} bytes exceeds address space")))?;
    Ok(vec![0u8; len])
}

fn read_segments(store: &Store, segments: &[Segment], out: &mut [u8]) -> Result<(), LoadError> {
    let mut files: BTreeMap<usize, File> = BTreeMap::new();
    let mut pos = 0usize;
    for seg in segments {
        let shard = store
            .shards
            .get(seg.file)
            .ok_or_else(|| LoadError::Layout(format!("segment references shard {}", seg.file)))?;
        let file = match files.entry(seg.file) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(v) => {
                let f = File::open(&shard.path).map_err(|e| LoadError::Io {
                    path: shard.path.clone(),
                    message: e.to_string(),
                })?;
                // The header was validated against `file_len`; a shard that
                // changed since would serve bytes the header never described.
                let now = f.metadata().map_err(|e| LoadError::Io {
                    path: shard.path.clone(),
                    message: e.to_string(),
                })?;
                if now.len() != shard.file_len {
                    return Err(LoadError::Format {
                        path: shard.path.clone(),
                        message: format!(
                            "shard changed size since its header was read ({} -> {})",
                            shard.file_len,
                            now.len()
                        ),
                    });
                }
                v.insert(f)
            }
        };
        let len = usize::try_from(seg.len)
            .map_err(|_| LoadError::Layout(format!("segment of {} bytes", seg.len)))?;
        let end = pos
            .checked_add(len)
            .filter(|e| *e <= out.len())
            .ok_or_else(|| LoadError::Layout(format!("payload {pos}+{len} exceeds buffer")))?;
        file.seek(SeekFrom::Start(seg.offset))
            .map_err(|e| LoadError::Io {
                path: shard.path.clone(),
                message: e.to_string(),
            })?;
        file.read_exact(&mut out[pos..end])
            .map_err(|e| LoadError::Io {
                path: shard.path.clone(),
                message: e.to_string(),
            })?;
        pos = end;
    }
    if pos != out.len() {
        return Err(LoadError::Layout(format!(
            "segments cover {pos} of {} bytes",
            out.len()
        )));
    }
    Ok(())
}

#[derive(Debug, Deserialize)]
struct RawTensor {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

#[derive(Debug, Deserialize)]
struct IndexJson {
    #[serde(default)]
    metadata: Option<IndexMeta>,
    weight_map: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
struct IndexMeta {
    #[serde(default)]
    total_size: Option<u64>,
    #[serde(default)]
    total_parameters: Option<u64>,
}

fn parse_dtype(name: &str) -> Option<DType> {
    Some(match name {
        "F16" => DType::F16,
        "BF16" => DType::BF16,
        "F32" => DType::F32,
        "I32" => DType::I32,
        "U32" => DType::U32,
        _ => return None,
    })
}

fn format_err(path: &Path, message: impl Into<String>) -> LoadError {
    LoadError::Format {
        path: path.to_path_buf(),
        message: message.into(),
    }
}

fn io_err(path: &Path, e: std::io::Error) -> LoadError {
    LoadError::Io {
        path: path.to_path_buf(),
        message: e.to_string(),
    }
}

fn json_err(path: &Path, e: serde_json::Error) -> LoadError {
    LoadError::Json {
        path: path.to_path_buf(),
        message: e.to_string(),
    }
}

/// Refuse pickle/zip containers before interpreting their first 8 bytes as a
/// header length. Reads the magic from the already-open handle and rewinds it,
/// so the length and the header below come from the same file the magic did.
fn reject_pickle(path: &Path, f: &mut File) -> Result<(), LoadError> {
    const PICKLE_EXTS: [&str; 6] = ["bin", "pt", "pth", "ckpt", "pickle", "pkl"];
    if let Some(ext) = path.extension().and_then(|e| e.to_str())
        && PICKLE_EXTS.contains(&ext.to_ascii_lowercase().as_str())
    {
        return Err(LoadError::Pickle {
            path: path.to_path_buf(),
        });
    }
    let mut magic = [0u8; 2];
    let read = f.read_exact(&mut magic).is_ok();
    f.seek(SeekFrom::Start(0)).map_err(|e| io_err(path, e))?;
    if read && (magic[0] == 0x80 || &magic == b"PK") {
        return Err(LoadError::Pickle {
            path: path.to_path_buf(),
        });
    }
    Ok(())
}

/// Parse one shard's header. Reads `8 + header_len` bytes and nothing else.
pub fn read_shard(path: &Path) -> Result<Shard, LoadError> {
    // One open handle for the length, the magic and the header: reopening the
    // path between the checks would let a replacement slip in after the
    // metadata was trusted.
    let mut f = File::open(path).map_err(|e| io_err(path, e))?;
    let file_len = f.metadata().map_err(|e| io_err(path, e))?.len();
    reject_pickle(path, &mut f)?;

    if file_len < 9 {
        return Err(format_err(path, "file is shorter than a header + data"));
    }

    let mut len_bytes = [0u8; 8];
    f.read_exact(&mut len_bytes).map_err(|e| io_err(path, e))?;
    let header_len = u64::from_le_bytes(len_bytes);

    // `file_len - 8` cannot underflow: checked above.
    let data_len = file_len - 8;
    if !(2..=MAX_HEADER_BYTES).contains(&header_len) || header_len > data_len {
        return Err(format_err(
            path,
            format!("header length {header_len} (file {file_len}) is not plausible"),
        ));
    }
    let data_len = data_len - header_len;

    let mut header = vec![0u8; header_len as usize];
    f.read_exact(&mut header).map_err(|e| io_err(path, e))?;
    if header.first() != Some(&b'{') {
        return Err(format_err(path, "header is not a JSON object"));
    }

    let root: BTreeMap<String, serde_json::Value> =
        serde_json::from_slice(&header).map_err(|e| json_err(path, e))?;

    let data_start = 8 + header_len;
    let mut tensors = BTreeMap::new();
    let mut ranges: Vec<(u64, u64, String)> = Vec::new();

    for (name, value) in root {
        if name == "__metadata__" {
            continue;
        }
        let raw: RawTensor = serde_json::from_value(value).map_err(|e| json_err(path, e))?;
        let dtype = parse_dtype(&raw.dtype).ok_or_else(|| LoadError::UnsupportedDType {
            path: path.to_path_buf(),
            dtype: raw.dtype.clone(),
        })?;
        let mut shape = Vec::with_capacity(raw.shape.len());
        for dim in raw.shape {
            shape.push(
                usize::try_from(dim)
                    .map_err(|_| format_err(path, format!("{name}: dim {dim} exceeds usize")))?,
            );
        }
        let numel = shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
            .ok_or_else(|| format_err(path, format!("{name}: shape overflows u64")))?;
        let declared = numel
            .checked_mul(dtype.bytes() as u64)
            .ok_or_else(|| format_err(path, format!("{name}: byte length overflows u64")))?;

        let [start, end] = raw.data_offsets;
        if start > end {
            return Err(format_err(
                path,
                format!("{name}: data_offsets {start}..{end} are reversed"),
            ));
        }
        if end > data_len {
            return Err(format_err(
                path,
                format!("{name}: data_offsets end {end} > data section {data_len}"),
            ));
        }
        if end - start != declared {
            return Err(format_err(
                path,
                format!(
                    "{name}: shape {shape:?} {dtype:?} needs {declared} bytes, range is {}",
                    end - start
                ),
            ));
        }

        tensors.insert(
            name.clone(),
            TensorInfo {
                dtype,
                shape,
                offset: data_start + start,
                len: end - start,
            },
        );
        ranges.push((start, end, name));
    }

    ranges.sort_unstable();
    for pair in ranges.windows(2) {
        if pair[1].0 < pair[0].1 {
            return Err(format_err(
                path,
                format!(
                    "{} and {} overlap in the data section",
                    pair[0].2, pair[1].2
                ),
            ));
        }
    }

    Ok(Shard {
        path: path.to_path_buf(),
        file_len,
        header_len,
        data_len,
        tensors,
    })
}

/// Load a directory with `model.safetensors.index.json` (or a single-file
/// `model.safetensors`).
pub fn load_dir(dir: impl AsRef<Path>) -> Result<Store, LoadError> {
    let dir = dir.as_ref();
    let index_path = dir.join("model.safetensors.index.json");

    if !index_path.is_file() {
        let single = dir.join("model.safetensors");
        if single.is_file() {
            return load_file(&single);
        }
        return Err(LoadError::Io {
            path: dir.to_path_buf(),
            message: "no model.safetensors or model.safetensors.index.json".into(),
        });
    }

    let text = std::fs::read_to_string(&index_path).map_err(|e| io_err(&index_path, e))?;
    let index: IndexJson = serde_json::from_str(&text).map_err(|e| json_err(&index_path, e))?;

    let files: BTreeSet<String> = index.weight_map.values().cloned().collect();
    if files.is_empty() {
        return Err(LoadError::Index("weight_map is empty".into()));
    }
    for file in &files {
        let name = Path::new(file).file_name().and_then(|s| s.to_str());
        if name != Some(file.as_str()) || file.contains('\\') {
            return Err(LoadError::Index(format!(
                "shard {file:?} is not a plain file name in the checkpoint dir"
            )));
        }
    }

    let mut shards = Vec::with_capacity(files.len());
    for file in &files {
        shards.push(read_shard(&dir.join(file))?);
    }
    let positions: BTreeMap<&str, usize> = files
        .iter()
        .enumerate()
        .map(|(i, f)| (f.as_str(), i))
        .collect();

    let mut raw = BTreeMap::new();
    for (name, file) in &index.weight_map {
        let idx = *positions
            .get(file.as_str())
            .ok_or_else(|| LoadError::Index(format!("shard {file} was not read")))?;
        if !shards[idx].tensors.contains_key(name) {
            return Err(LoadError::MissingTensor {
                name: name.clone(),
                shard: shards[idx].path.clone(),
            });
        }
        raw.insert(name.clone(), idx);
    }
    for shard in &shards {
        for name in shard.tensors.keys() {
            if !index.weight_map.contains_key(name) {
                return Err(LoadError::Index(format!(
                    "{name} in {} is not listed in the index",
                    shard.path.display()
                )));
            }
        }
    }

    let total: u64 = shards.iter().map(|s| s.data_len).sum();
    let (total_size, total_parameters) = match &index.metadata {
        Some(m) => (m.total_size, m.total_parameters),
        None => (None, None),
    };
    if let Some(declared) = total_size
        && declared != total
    {
        return Err(LoadError::Index(format!(
            "metadata total_size {declared} != shard data bytes {total}"
        )));
    }

    Ok(Store {
        dir: dir.to_path_buf(),
        shards,
        raw,
        index_total_bytes: total_size,
        index_total_parameters: total_parameters,
    })
}

/// Load a single `model.safetensors` file.
pub fn load_file(path: impl AsRef<Path>) -> Result<Store, LoadError> {
    let path = path.as_ref();
    let shard = read_shard(path)?;
    let raw = shard
        .tensors
        .keys()
        .map(|name| (name.clone(), 0usize))
        .collect::<BTreeMap<_, _>>();
    let total = shard.data_len;
    Ok(Store {
        dir: path.parent().map(Path::to_path_buf).unwrap_or_default(),
        shards: vec![shard],
        raw,
        index_total_bytes: Some(total),
        index_total_parameters: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "tachyon-shard-{tag}-{}-{nanos}",
            std::process::id()
        ))
    }

    #[test]
    fn read_rejects_a_shard_that_changed_after_load() {
        let dir = temp_dir("changed");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.safetensors");
        let header = br#"{"t":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
        let mut f = File::create(&path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(header).unwrap();
        f.write_all(&[0u8; 4]).unwrap();
        f.flush().unwrap();

        let store = load_file(&path).unwrap();
        assert_eq!(store.read_raw("t").unwrap(), vec![0u8; 4]);

        // Truncate behind the store's back: the recorded length no longer
        // describes the file being read.
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(9)
            .unwrap();
        let err = store.read_raw("t").unwrap_err();
        assert!(format!("{err}").contains("changed size"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
