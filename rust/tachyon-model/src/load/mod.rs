//! safetensors loader.
//!
//! The checkpoint is 32.15 GB of weights in seven `safetensors` shards. Loading
//! parses only the JSON headers (about 250 KB total) and records, for every
//! tensor, the file and absolute byte range. No weight byte is ever copied at
//! load time; `Store::read_view` is the explicit, per-tensor read path.
//!
//! Header parsing is deliberately local rather than delegated to the
//! `safetensors` crate: offsets are validated against the file length, the
//! shape must multiply out to the declared byte range, ranges must not overlap,
//! and pickle containers are refused before a header is trusted.

pub mod aligned;
mod safetensors;
mod sanitize;
#[cfg(test)]
mod tests;

pub use safetensors::{Shard, Store, TensorInfo, load_dir, load_file};
pub use sanitize::{Fold, SanitizeOptions, Segment, TensorView, WeightMap, sanitize};

use std::path::PathBuf;

#[derive(Debug)]
pub enum LoadError {
    Io {
        path: PathBuf,
        message: String,
    },
    Json {
        path: PathBuf,
        message: String,
    },
    Format {
        path: PathBuf,
        message: String,
    },
    Pickle {
        path: PathBuf,
    },
    UnsupportedDType {
        path: PathBuf,
        dtype: String,
    },
    MissingTensor {
        name: String,
        shard: PathBuf,
    },
    /// Index or shard set is internally inconsistent.
    Index(String),
    /// A logical layout cannot be derived (fusion axis, merged part order, ...).
    Layout(String),
    /// Two source tensors map to the same logical name.
    Duplicate(String),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Io { path, message } => write!(f, "io {}: {message}", path.display()),
            LoadError::Json { path, message } => write!(f, "json {}: {message}", path.display()),
            LoadError::Format { path, message } => {
                write!(f, "format {}: {message}", path.display())
            }
            LoadError::Pickle { path } => {
                write!(
                    f,
                    "{} is a pickle container, not safetensors",
                    path.display()
                )
            }
            LoadError::UnsupportedDType { path, dtype } => {
                write!(f, "unsupported dtype {dtype} in {}", path.display())
            }
            LoadError::MissingTensor { name, shard } => {
                write!(f, "tensor {name} missing from {}", shard.display())
            }
            LoadError::Index(m) => write!(f, "index: {m}"),
            LoadError::Layout(m) => write!(f, "layout: {m}"),
            LoadError::Duplicate(m) => write!(f, "duplicate tensor {m}"),
        }
    }
}

impl std::error::Error for LoadError {}
