//! Content id of a checkpoint, for artifacts measured on it (an ablation
//! sidecar names the checkpoint its directions came from).
//!
//! The id covers every tensor in name order: its name, dtype, shape, byte
//! length and content. A tensor of at most [`WHOLE`] bytes is hashed whole;
//! a larger one contributes [`WINDOW`] bytes at its start, middle and end.
//! Each shard contributes its file name, recorded length and mtime, and
//! `config.json` / `model.safetensors.index.json` contribute their lengths.
//! Moving the checkpoint directory keeps the id (the path is not hashed);
//! replacing a shard, renaming it, re-sharding, a rewrite that moves the
//! mtime, or a config/index edit that changes the file length does change it.
//!
//! This is not a full content hash: only samples of the weights are read and
//! the metadata is length/mtime, so a same-length in-place edit that lands
//! inside the file's mtime granularity can keep an id that should have
//! changed. Reading the samples of the 2604-tensor Qwen4 checkpoint takes
//! well under a second.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::UNIX_EPOCH;

use sha2::{Digest, Sha256};
use tachyon_core::DType;

use super::{LoadError, Store, load_dir};

/// Tensors up to this many bytes are hashed whole.
pub const WHOLE: u64 = 4096;
/// Bytes hashed at the start, middle and end of a larger tensor.
pub const WINDOW: u64 = 64;

/// The id of the checkpoint in `dir`: 16 hex digits.
pub fn checkpoint_id(dir: impl AsRef<Path>) -> Result<String, LoadError> {
    store_id(&load_dir(dir)?)
}

/// [`checkpoint_id`] of a store that is already open.
pub fn store_id(store: &Store) -> Result<String, LoadError> {
    let mut h = Sha256::new();
    let mut files: Vec<File> = Vec::with_capacity(store.shards.len());
    // Shard identity first: the bytes below are only meaningful under the
    // file they were validated against.
    for shard in &store.shards {
        let file = File::open(&shard.path).map_err(|e| io(&shard.path, e))?;
        let meta = file.metadata().map_err(|e| io(&shard.path, e))?;
        field(&mut h, b"shard");
        let name = shard
            .path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        field(&mut h, name.as_bytes());
        h.update(shard.file_len.to_le_bytes());
        if meta.len() != shard.file_len {
            return Err(LoadError::Format {
                path: shard.path.clone(),
                message: format!(
                    "shard changed size since its header was read ({} -> {})",
                    shard.file_len,
                    meta.len()
                ),
            });
        }
        match meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        {
            Some(mtime) => {
                h.update([1u8]);
                h.update(mtime.as_nanos().to_le_bytes());
            }
            None => h.update([0u8]),
        }
        files.push(file);
    }
    // The index and config describe how the shards become a model; their
    // lengths move when the layout or geometry is edited.
    for name in ["config.json", "model.safetensors.index.json"] {
        field(&mut h, name.as_bytes());
        match std::fs::metadata(store.dir.join(name)) {
            Ok(meta) => {
                h.update([1u8]);
                h.update(meta.len().to_le_bytes());
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => h.update([0u8]),
            Err(e) => return Err(io(&store.dir.join(name), e)),
        }
    }

    let mut buf = Vec::new();
    for (name, &index) in &store.raw {
        let shard = &store.shards[index];
        let info = shard
            .tensors
            .get(name)
            .ok_or_else(|| LoadError::MissingTensor {
                name: name.clone(),
                shard: shard.path.clone(),
            })?;
        field(&mut h, name.as_bytes());
        field(&mut h, dtype_name(info.dtype).as_bytes());
        h.update((info.shape.len() as u64).to_le_bytes());
        for dim in &info.shape {
            h.update((*dim as u64).to_le_bytes());
        }
        h.update(info.len.to_le_bytes());

        let file = &mut files[index];
        for (start, len) in windows(info.len) {
            buf.resize(len as usize, 0);
            file.seek(SeekFrom::Start(info.offset + start))
                .and_then(|_| file.read_exact(&mut buf))
                .map_err(|e| io(&shard.path, e))?;
            h.update(&buf);
        }
    }
    Ok(h.finalize().as_slice()[..8]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// The safetensors name of the dtype. Spelled out rather than taken from
/// `Debug`, so the id cannot change when the enum does.
fn dtype_name(dtype: DType) -> &'static str {
    match dtype {
        DType::F16 => "F16",
        DType::BF16 => "BF16",
        DType::F32 => "F32",
        DType::I8 => "I8",
        DType::I32 => "I32",
        DType::U32 => "U32",
    }
}

/// Length-prefixed, so adjacent fields cannot run into each other.
fn field(h: &mut Sha256, bytes: &[u8]) {
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

/// `(offset within the tensor, length)` of the bytes hashed.
fn windows(len: u64) -> Vec<(u64, u64)> {
    if len <= WHOLE {
        return vec![(0, len)];
    }
    vec![
        (0, WINDOW),
        ((len - WINDOW) / 2, WINDOW),
        (len - WINDOW, WINDOW),
    ]
}

fn io(path: &Path, e: std::io::Error) -> LoadError {
    LoadError::Io {
        path: path.to_path_buf(),
        message: e.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!("tachyon-id-{tag}-{}-{nanos}", std::process::id()))
    }

    fn write_shard(path: &Path, payload: &[u8]) {
        let header = format!(
            r#"{{"t":{{"dtype":"BF16","shape":[{}],"data_offsets":[0,{}]}}}}"#,
            payload.len() / 2,
            payload.len()
        );
        let mut f = File::create(path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(header.as_bytes()).unwrap();
        f.write_all(payload).unwrap();
        f.flush().unwrap();
    }

    #[test]
    fn id_changes_when_a_shard_is_replaced() {
        let dir = temp_dir("replace");
        std::fs::create_dir_all(&dir).unwrap();
        let shard = dir.join("model.safetensors");
        write_shard(&shard, &[0, 0, 1, 0]);
        let before = checkpoint_id(&dir).unwrap();
        // Same length, different bytes: the sampled window covers the whole
        // 4-byte tensor.
        write_shard(&shard, &[0, 0, 2, 0]);
        assert_ne!(checkpoint_id(&dir).unwrap(), before);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn id_follows_shard_mtime() {
        let dir = temp_dir("mtime");
        std::fs::create_dir_all(&dir).unwrap();
        let shard = dir.join("model.safetensors");
        write_shard(&shard, &[0, 0, 1, 0]);
        let before = checkpoint_id(&dir).unwrap();
        // Same bytes and length, only the timestamp moves.
        let f = std::fs::OpenOptions::new()
            .write(true)
            .open(&shard)
            .unwrap();
        f.set_times(
            std::fs::FileTimes::new()
                .set_modified(UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000)),
        )
        .unwrap();
        drop(f);
        assert_ne!(checkpoint_id(&dir).unwrap(), before);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn id_covers_shard_name_and_config_length() {
        let dir = temp_dir("name");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"t":"shard-a.safetensors"}}"#,
        )
        .unwrap();
        write_shard(&dir.join("shard-a.safetensors"), &[0, 0, 1, 0]);
        let before = checkpoint_id(&dir).unwrap();
        // Renaming the shard (and the index pointing at it) keeps its bytes
        // but changes the id.
        std::fs::rename(
            dir.join("shard-a.safetensors"),
            dir.join("shard-b.safetensors"),
        )
        .unwrap();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"t":"shard-b.safetensors"}}"#,
        )
        .unwrap();
        let renamed = checkpoint_id(&dir).unwrap();
        assert_ne!(renamed, before);
        // A longer config.json is a different checkpoint even with the same
        // shard bytes and name.
        std::fs::write(dir.join("config.json"), r#"{"pad":true}"#).unwrap();
        assert_ne!(checkpoint_id(&dir).unwrap(), renamed);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
