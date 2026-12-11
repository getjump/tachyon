use crate::config::{Config, expand_home};
use serde::Serialize;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Checkpoint,
    Dflash,
    Other,
}

impl Kind {
    pub fn parse(s: &str) -> Kind {
        match s {
            "checkpoint" => Kind::Checkpoint,
            "dflash" => Kind::Dflash,
            _ => Kind::Other,
        }
    }

    /// The setting that points the server at a model of this kind.
    pub fn setting(self) -> Option<&'static str> {
        match self {
            Kind::Checkpoint => Some("--model"),
            Kind::Dflash => Some("TACHYON_DFLASH"),
            Kind::Other => None,
        }
    }

    pub fn required(self) -> &'static [&'static str] {
        match self {
            Kind::Checkpoint => &[
                "config.json",
                "model.safetensors.index.json",
                "tokenizer.json",
                "chat_template.jinja",
            ],
            Kind::Dflash => &["config.json", "model.safetensors"],
            Kind::Other => &["config.json"],
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Entry {
    pub id: String,
    pub name: String,
    pub repo: String,
    pub revision: String,
    pub dir_name: String,
    pub kind: Kind,
    pub size_gb: f64,
    pub description: String,
    pub builtin: bool,
}

pub const MAIN_ID: &str = "qwen4-35b";

pub fn builtin() -> Vec<Entry> {
    vec![
        Entry {
            id: MAIN_ID.into(),
            name: "Qwen4 35B-A3B, 4-bit MLX".into(),
            repo: "mlx-community/Qwen4-35B-A3B-4bit".into(),
            revision: "main".into(),
            dir_name: "qwen4-35b".into(),
            kind: Kind::Checkpoint,
            size_gb: 32.2,
            description: "The model tachyon serves. Mixture of experts, 3B active parameters, \
                          affine 4-bit, group 64. Needs about 32 GB of memory, or a memory budget."
                .into(),
            builtin: true,
        },
        Entry {
            id: "qwen4-35b-dflash2".into(),
            name: "DFlash draft for Qwen4 35B-A3B".into(),
            repo: "RadixArk/Qwen4-35B-A3B-Dflash2".into(),
            revision: "main".into(),
            dir_name: "qwen4-35b-dflash2".into(),
            kind: Kind::Dflash,
            size_gb: 0.8,
            description: "Small draft model for DFlash speculative decoding. Same output, \
                          more tokens per step."
                .into(),
            builtin: true,
        },
    ]
}

pub fn all(cfg: &Config) -> Vec<Entry> {
    let mut out = builtin();
    for c in &cfg.custom_models {
        let dir_name = c.repo.replace('/', "--");
        out.push(Entry {
            id: c.repo.clone(),
            name: c.repo.rsplit('/').next().unwrap_or(&c.repo).to_string(),
            repo: c.repo.clone(),
            revision: "main".into(),
            dir_name,
            kind: Kind::parse(&c.kind),
            size_gb: 0.0,
            description: String::new(),
            builtin: false,
        });
    }
    out
}

pub fn find(cfg: &Config, id: &str) -> Option<Entry> {
    all(cfg).into_iter().find(|e| e.id == id)
}

/// Where a model lives: an explicit location chosen by the user, then for
/// the main checkpoint `TACHYON_QWEN4_DIR`, then `<models dir>/<dir name>`.
pub fn path(cfg: &Config, e: &Entry) -> PathBuf {
    if let Some(p) = cfg.model_paths.get(&e.id) {
        return expand_home(p);
    }
    if e.id == MAIN_ID && cfg.models_dir.trim().is_empty() {
        if let Some(dir) = std::env::var_os("TACHYON_QWEN4_DIR") {
            return PathBuf::from(dir);
        }
    }
    cfg.models_dir().join(&e.dir_name)
}

#[derive(Clone, Copy, Debug, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Missing,
    Partial,
    Ready,
}

pub const MANIFEST: &str = ".tachyon-download.json";

pub fn status(kind: Kind, dir: &Path) -> Status {
    if !dir.is_dir() {
        return Status::Missing;
    }
    let manifest_incomplete = std::fs::read(dir.join(MANIFEST))
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .is_some_and(|v| v["complete"] != serde_json::Value::Bool(true));
    if !manifest_incomplete && kind.required().iter().all(|f| dir.join(f).is_file()) {
        Status::Ready
    } else {
        Status::Partial
    }
}

/// Architecture names from a checkpoint's `config.json`.
pub fn architectures(dir: &Path) -> Vec<String> {
    std::fs::read(dir.join("config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|v| v["architectures"].as_array().cloned())
        .unwrap_or_default()
        .into_iter()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect()
}

pub fn supported_architecture(archs: &[String]) -> bool {
    archs.iter().any(|a| a.starts_with("Qwen4Moe"))
}

/// Whether a checkpoint of `need` bytes runs on a computer with `mem_total`
/// bytes: `fits` with room for the system and the KV cache, `budget` with a
/// memory budget (cold experts stream from disk), else `too_big`.
pub fn fit(need: u64, mem_total: u64) -> &'static str {
    const HEADROOM: u64 = 8_000_000_000;
    if need + HEADROOM <= mem_total {
        "fits"
    } else if need <= 3 * mem_total.saturating_sub(HEADROOM) {
        "budget"
    } else {
        "too_big"
    }
}

pub fn dir_size(dir: &Path) -> u64 {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return 0;
    };
    rd.flatten()
        .map(|e| {
            let p = e.path();
            match e.file_type() {
                Ok(t) if t.is_dir() => dir_size(&p),
                Ok(t) if t.is_file() => e.metadata().map(|m| m.len()).unwrap_or(0),
                _ => 0,
            }
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_classes() {
        let gb = 1_000_000_000u64;
        assert_eq!(fit(32 * gb, 48 * gb), "fits");
        assert_eq!(fit(32 * gb, 36 * gb), "budget");
        assert_eq!(fit(32 * gb, 16 * gb), "too_big");
    }

    #[test]
    fn status_tracks_required_files_and_manifest() {
        let dir = std::env::temp_dir().join(format!("tachyon-desktop-cat-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(status(Kind::Dflash, &dir), Status::Missing);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        assert_eq!(status(Kind::Dflash, &dir), Status::Partial);
        std::fs::write(dir.join("model.safetensors"), "x").unwrap();
        assert_eq!(status(Kind::Dflash, &dir), Status::Ready);
        std::fs::write(dir.join(MANIFEST), r#"{"complete":false}"#).unwrap();
        assert_eq!(status(Kind::Dflash, &dir), Status::Partial);
        std::fs::write(dir.join(MANIFEST), r#"{"complete":true}"#).unwrap();
        assert_eq!(status(Kind::Dflash, &dir), Status::Ready);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn custom_models_get_flat_dirs() {
        let mut cfg = Config::default();
        cfg.models_dir = "/models".into();
        cfg.custom_models.push(crate::config::CustomModel {
            repo: "org/Some-Model".into(),
            kind: "checkpoint".into(),
        });
        let e = find(&cfg, "org/Some-Model").unwrap();
        assert_eq!(path(&cfg, &e), PathBuf::from("/models/org--Some-Model"));
        assert_eq!(e.kind, Kind::Checkpoint);
    }
}
