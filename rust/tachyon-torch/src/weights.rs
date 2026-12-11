//! Read-only mappings of a safetensors checkpoint: tensor name -> bytes.
//!
//! The mappings outlive the model: the PLE n-gram tables (~11 GB on the 35B
//! checkpoint) are read from them at every step instead of being copied.

use std::collections::BTreeSet;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use serde_json::Value;
use tachyon_core::Error;

/// One tensor inside a mapped file.
#[derive(Clone, Debug)]
pub struct TensorEntry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<i64>,
    /// Index into [`Checkpoint::maps`].
    pub file: usize,
    pub start: usize,
    pub end: usize,
}

pub struct Checkpoint {
    pub maps: Vec<Mmap>,
    pub files: Vec<PathBuf>,
    pub tensors: Vec<TensorEntry>,
}

impl Checkpoint {
    /// Maps every shard of `dir`: the files named by
    /// `model.safetensors.index.json`, else every `*.safetensors`.
    pub fn open(dir: &Path) -> Result<Self, Error> {
        let files = shard_files(dir)?;
        let mut maps = Vec::with_capacity(files.len());
        let mut tensors = Vec::new();
        for (i, path) in files.iter().enumerate() {
            let file = File::open(path).map_err(|e| Error::Io(format!("{path:?}: {e}")))?;
            // SAFETY: the checkpoint is read-only input; nothing in this process
            // writes it, and a concurrent writer is outside the contract.
            let map =
                unsafe { Mmap::map(&file) }.map_err(|e| Error::Io(format!("{path:?}: {e}")))?;
            tensors.extend(parse_header(&map, i, path)?);
            maps.push(map);
        }
        Ok(Self {
            maps,
            files,
            tensors,
        })
    }

    pub fn bytes(&self, entry: &TensorEntry) -> &[u8] {
        &self.maps[entry.file][entry.start..entry.end]
    }
}

fn shard_files(dir: &Path) -> Result<Vec<PathBuf>, Error> {
    let index = dir.join("model.safetensors.index.json");
    if index.exists() {
        let text =
            std::fs::read_to_string(&index).map_err(|e| Error::Io(format!("{index:?}: {e}")))?;
        let value: Value = serde_json::from_str(&text)
            .map_err(|e| Error::InvalidConfig(format!("{index:?}: {e}")))?;
        let map = value
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or_else(|| Error::InvalidConfig(format!("{index:?}: no weight_map")))?;
        let names: BTreeSet<&str> = map.values().filter_map(Value::as_str).collect();
        return Ok(names.into_iter().map(|n| dir.join(n)).collect());
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| Error::Io(format!("{dir:?}: {e}")))?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(Error::Io(format!("{dir:?}: no .safetensors files")));
    }
    Ok(files)
}

fn parse_header(map: &[u8], file: usize, path: &Path) -> Result<Vec<TensorEntry>, Error> {
    let bad = |what: &str| Error::InvalidConfig(format!("{path:?}: {what}"));
    if map.len() < 8 {
        return Err(bad("shorter than a safetensors header"));
    }
    let len = u64::from_le_bytes(map[..8].try_into().unwrap()) as usize;
    let header = map
        .get(8..8 + len)
        .ok_or_else(|| bad("header past end of file"))?;
    let value: Value =
        serde_json::from_slice(header).map_err(|e| bad(&format!("header json: {e}")))?;
    let object = value
        .as_object()
        .ok_or_else(|| bad("header is not an object"))?;
    let base = 8 + len;
    let mut out = Vec::with_capacity(object.len());
    for (name, info) in object {
        if name == "__metadata__" {
            continue;
        }
        let dtype = info
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| bad(&format!("{name}: no dtype")))?;
        let shape = info
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| bad(&format!("{name}: no shape")))?
            .iter()
            .map(|v| v.as_i64().ok_or_else(|| bad(&format!("{name}: bad shape"))))
            .collect::<Result<Vec<_>, _>>()?;
        let offsets = info
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| bad(&format!("{name}: no data_offsets")))?;
        let (Some(a), Some(b)) = (
            offsets.first().and_then(Value::as_u64),
            offsets.get(1).and_then(Value::as_u64),
        ) else {
            return Err(bad(&format!("{name}: bad data_offsets")));
        };
        let (start, end) = (base + a as usize, base + b as usize);
        if start > end || end > map.len() {
            return Err(bad(&format!("{name}: data past end of file")));
        }
        out.push(TensorEntry {
            name: name.clone(),
            dtype: dtype.to_owned(),
            shape,
            file,
            start,
            end,
        });
    }
    Ok(out)
}

/// Checkpoint tensors the text forward pass does not read: the vision tower,
/// the MTP head and the QSA indexer (sparse attention is not ported).
pub fn skipped(name: &str) -> bool {
    name.starts_with("model.vision_tower.")
        || name.starts_with("vision_tower.")
        || name.starts_with("model.visual.")
        || name.starts_with("mtp.")
        || name.starts_with("model.mtp.")
        || name.contains(".self_attn.indexer.")
}
