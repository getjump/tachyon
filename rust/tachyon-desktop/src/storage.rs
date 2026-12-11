//! Disk use: downloaded models, the server's on-disk prefix snapshots and
//! this app's own data, with free space on their volumes.

use crate::config::{self, Config};
use crate::{catalog, hf, settings};
use serde::Serialize;
use std::path::{Path, PathBuf};

/// Below this much free space on the models volume the panel warns.
pub const LOW_FREE: u64 = 20_000_000_000;

#[derive(Serialize)]
pub struct Item {
    pub name: String,
    pub path: String,
    pub bytes: u64,
}

#[derive(Serialize)]
pub struct Storage {
    pub models: Vec<Item>,
    pub models_total: u64,
    pub models_free: Option<u64>,
    pub prefix: Item,
    pub prefix_free: Option<u64>,
    pub app: Item,
    pub low: bool,
}

pub fn prefix_dir(cfg: &Config) -> PathBuf {
    match settings::value(&cfg.profile(), "TACHYON_PREFIX_DISK_DIR") {
        Some(d) => config::expand_home(d),
        None => config::home().join(".cache/tachyon/prefix"),
    }
}

pub fn scan(cfg: &Config, data_dir: &Path) -> Storage {
    let models: Vec<Item> = catalog::all(cfg)
        .into_iter()
        .map(|e| {
            let p = catalog::path(cfg, &e);
            Item {
                name: e.name,
                bytes: catalog::dir_size(&p),
                path: p.display().to_string(),
            }
        })
        .filter(|i| i.bytes > 0)
        .collect();
    let prefix = prefix_dir(cfg);
    let models_free = hf::free_space(&cfg.models_dir());
    Storage {
        models_total: models.iter().map(|m| m.bytes).sum(),
        models,
        low: models_free.is_some_and(|f| f < LOW_FREE),
        models_free,
        prefix_free: hf::free_space(&prefix),
        prefix: Item {
            name: "Prefix snapshots".into(),
            bytes: catalog::dir_size(&prefix),
            path: prefix.display().to_string(),
        },
        app: Item {
            name: "App data".into(),
            bytes: catalog::dir_size(data_dir),
            path: data_dir.display().to_string(),
        },
    }
}

/// Deletes the snapshot files (`*.pfx` and unfinished `.tmp-*` writes) and
/// nothing else in the folder. Returns the bytes freed.
pub fn clear_prefix(dir: &Path) -> Result<u64, String> {
    let rd = match std::fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(format!("cannot read {}: {e}", dir.display())),
    };
    let mut freed = 0;
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let ours = name.ends_with(".pfx") || name.starts_with(".tmp-");
        if ours && e.file_type().is_ok_and(|t| t.is_file()) {
            let len = e.metadata().map(|m| m.len()).unwrap_or(0);
            if std::fs::remove_file(e.path()).is_ok() {
                freed += len;
            }
        }
    }
    Ok(freed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clear_prefix_deletes_only_snapshots() {
        let dir = std::env::temp_dir().join(format!("tachyon-prefix-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("00ab.pfx"), [0u8; 10]).unwrap();
        std::fs::write(dir.join(".tmp-1-00ab"), [0u8; 5]).unwrap();
        std::fs::write(dir.join("notes.txt"), "keep").unwrap();
        assert_eq!(clear_prefix(&dir).unwrap(), 15);
        assert!(dir.join("notes.txt").exists());
        assert!(!dir.join("00ab.pfx").exists());
        assert_eq!(clear_prefix(&dir.join("missing")).unwrap(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
