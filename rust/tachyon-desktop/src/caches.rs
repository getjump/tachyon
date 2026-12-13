//! Models other apps already downloaded: the Hugging Face hub cache and
//! LM Studio's models folder. A copy found there is used where it lies, never
//! copied or changed; this app's delete refuses folders it did not download.
//!
//! Ollama keeps GGUF blobs, which the MLX engine does not read, so its
//! folder is not searched.

use crate::catalog::architecture::{self, Architecture};
use crate::catalog::{self, Kind, Status};
use serde::Serialize;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Found {
    pub repo: String,
    pub path: PathBuf,
    pub source: &'static str,
    /// Every file the kind needs is there.
    pub complete: bool,
    pub architectures: Vec<String>,
    /// Quantization bits from `config.json`, for MLX checkpoints.
    pub bits: Option<u64>,
    pub bytes: u64,
}

pub const HF: &str = "Hugging Face cache";
pub const LM_STUDIO: &str = "LM Studio";

/// `HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`.
pub fn hf_hub() -> PathBuf {
    if let Some(d) = std::env::var_os("HF_HUB_CACHE").filter(|d| !d.is_empty()) {
        return PathBuf::from(d);
    }
    if let Some(d) = std::env::var_os("HF_HOME").filter(|d| !d.is_empty()) {
        return PathBuf::from(d).join("hub");
    }
    crate::config::home().join(".cache/huggingface/hub")
}

/// LM Studio's models folders: its `downloadsFolder` setting, the current
/// default and the one older versions used.
pub fn lm_studio() -> Vec<PathBuf> {
    let home = crate::config::home();
    let mut out = Vec::new();
    let setting = std::fs::read(home.join(".lmstudio/settings.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|v| {
            v["downloadsFolder"]
                .as_str()
                .map(crate::config::expand_home)
        });
    out.extend(setting);
    out.push(home.join(".lmstudio/models"));
    out.push(home.join(".cache/lm-studio/models"));
    out.dedup();
    out.into_iter().filter(|d| d.is_dir()).collect()
}

/// The snapshot of a hub repo folder (`models--org--name`) that `refs/main`
/// names, else the newest one.
fn hf_snapshot(repo_dir: &Path) -> Option<PathBuf> {
    let snaps = repo_dir.join("snapshots");
    if let Ok(rev) = std::fs::read_to_string(repo_dir.join("refs/main")) {
        let p = snaps.join(rev.trim());
        if p.is_dir() {
            return Some(p);
        }
    }
    std::fs::read_dir(&snaps)
        .ok()?
        .flatten()
        .filter(|e| e.path().is_dir())
        .max_by_key(|e| e.metadata().and_then(|m| m.modified()).ok())
        .map(|e| e.path())
}

fn read_config(dir: &Path) -> (Vec<String>, Option<u64>) {
    let v = catalog::read_config(dir).unwrap_or_default();
    let archs = architecture::names(&v).map(String::from).collect();
    (archs, v["quantization"]["bits"].as_u64())
}

/// Sizes of the weight files, following the hub's symlinks into its blobs.
fn weights_bytes(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.file_name().to_string_lossy().ends_with(".safetensors"))
                .filter_map(|e| std::fs::metadata(e.path()).ok())
                .map(|m| m.len())
                .sum()
        })
        .unwrap_or(0)
}

fn found(repo: String, path: PathBuf, source: &'static str, kind: Kind) -> Found {
    let (architectures, bits) = read_config(&path);
    Found {
        complete: catalog::status(kind, &path) == Status::Ready,
        bytes: weights_bytes(&path),
        repo,
        path,
        source,
        architectures,
        bits,
    }
}

/// Copies of one repo in the caches under `hub` and `studio`.
pub fn find_in(repo: &str, kind: Kind, hub: &Path, studio: &[PathBuf]) -> Vec<Found> {
    let mut out = Vec::new();
    let Some((org, name)) = repo.split_once('/') else {
        return out;
    };
    if let Some(snap) = hf_snapshot(&hub.join(format!("models--{org}--{name}"))) {
        out.push(found(repo.into(), snap, HF, kind));
    }
    for root in studio {
        let dir = root.join(org).join(name);
        if dir.is_dir() {
            out.push(found(repo.into(), dir, LM_STUDIO, kind));
        }
    }
    out
}

pub fn find(repo: &str, kind: Kind) -> Vec<Found> {
    find_in(repo, kind, &hf_hub(), &lm_studio())
}

/// Checkpoints in the caches in a format the active backend serves.
pub fn scan_in(hub: &Path, studio: &[PathBuf], supported: &[Architecture]) -> Vec<Found> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(hub) {
        for e in rd.flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            let Some(rest) = n.strip_prefix("models--") else {
                continue;
            };
            let Some((org, name)) = rest.split_once("--") else {
                continue;
            };
            if let Some(snap) = hf_snapshot(&e.path()) {
                out.push(found(format!("{org}/{name}"), snap, HF, Kind::Checkpoint));
            }
        }
    }
    for root in studio {
        let Ok(orgs) = std::fs::read_dir(root) else {
            continue;
        };
        for org in orgs.flatten().filter(|e| e.path().is_dir()) {
            let Ok(names) = std::fs::read_dir(org.path()) else {
                continue;
            };
            for name in names.flatten().filter(|e| e.path().is_dir()) {
                let repo = format!(
                    "{}/{}",
                    org.file_name().to_string_lossy(),
                    name.file_name().to_string_lossy()
                );
                out.push(found(repo, name.path(), LM_STUDIO, Kind::Checkpoint));
            }
        }
    }
    // A family's `cache_bits` is the quantization its engine loads as is
    // (`None`: MLX quantizes the unquantized weights on load).
    out.retain(|f| {
        catalog::family(&f.architectures, supported)
            .is_some_and(|family| f.bits == family.spec().cache_bits.map(u64::from))
    });
    out.sort_by(|a, b| (!a.complete, &a.repo).cmp(&(!b.complete, &b.repo)));
    out
}

pub fn scan(supported: &[Architecture]) -> Vec<Found> {
    scan_in(&hf_hub(), &lm_studio(), supported)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(p: &Path, text: &str) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }

    #[test]
    fn finds_hub_snapshots_and_lm_studio_folders() {
        let root = std::env::temp_dir().join(format!("tachyon-caches-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let hub = root.join("hub");
        let repo_dir = hub.join("models--mlx-community--Qwen4-35B-A3B-4bit");
        write(&repo_dir.join("refs/main"), "abc\n");
        let snap = repo_dir.join("snapshots/abc");
        let config = r#"{"architectures":["Qwen4MoeForCausalLM"],"quantization":{"bits":4,"group_size":64}}"#;
        for f in [
            "config.json",
            "model.safetensors.index.json",
            "tokenizer.json",
            "chat_template.jinja",
        ] {
            write(
                &snap.join(f),
                if f == "config.json" { config } else { "{}" },
            );
        }
        write(&snap.join("model-00001.safetensors"), "1234");
        // An older snapshot that refs/main does not name.
        write(&repo_dir.join("snapshots/old/config.json"), "{}");
        // A bf16 checkpoint of the same architecture: not servable.
        write(
            &hub.join("models--Qwen--Qwen4-35B-A3B/snapshots/r/config.json"),
            r#"{"architectures":["Qwen4MoeForCausalLM"]}"#,
        );
        let studio = root.join("lms");
        write(
            &studio.join("lmstudio-community/Qwen4-35B-A3B-MLX-4bit/config.json"),
            config,
        );

        let got = find_in(
            "mlx-community/Qwen4-35B-A3B-4bit",
            Kind::Checkpoint,
            &hub,
            std::slice::from_ref(&studio),
        );
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].path, snap);
        assert_eq!(got[0].source, HF);
        assert_eq!(got[0].bytes, 4);
        assert_eq!(got[0].bits, Some(4));

        write(
            &hub.join("models--Zyphra--ZAYA/snapshots/r/config.json"),
            r#"{"architectures":["ZayaForCausalLM"]}"#,
        );
        assert!(
            scan_in(
                &hub,
                &[],
                &architecture::serving(architecture::Backend::Mlx)
            )
            .iter()
            .any(|f| f.repo == "Zyphra/ZAYA")
        );
        let all = scan_in(
            &hub,
            &[studio],
            &architecture::serving(architecture::Backend::Portable),
        );
        let repos: Vec<_> = all.iter().map(|f| (f.repo.as_str(), f.complete)).collect();
        assert_eq!(
            repos,
            [
                ("mlx-community/Qwen4-35B-A3B-4bit", true),
                ("lmstudio-community/Qwen4-35B-A3B-MLX-4bit", false)
            ]
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
