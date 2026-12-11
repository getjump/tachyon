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

/// Expected decode speed of the served checkpoint, from measurements of
/// Qwen4 35B-A3B 4-bit on an Apple Silicon Mac; other chips scale with
/// memory bandwidth.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Speed {
    /// Decode tokens per second, low and high.
    pub low: f64,
    pub high: f64,
    pub note: String,
}

/// Budget GB, decode tok/s low and high: `TACHYON_MEM_BUDGET` at 3, 8 and
/// 16 GB, cold expert cache, 64 tokens over three prompts (8 GB: the range
/// over prefill chunks of 16 and 2048 rows).
const BUDGET_SPEED: [(f64, f64, f64); 3] = [(3.0, 4.6, 5.2), (8.0, 9.3, 13.7), (16.0, 14.4, 17.0)];
/// The cached path at a hit rate of 1.0, the ceiling of any budget.
const BUDGET_CEILING: (f64, f64) = (17.0, 27.0);
/// Fully resident, fused.
const RESIDENT: f64 = 90.0;

/// `budget_gb`: `TACHYON_MEM_BUDGET`, if set. `need`: checkpoint bytes.
pub fn speed(budget_gb: Option<f64>, need: u64, mem_total: u64) -> Speed {
    let gb = |b: u64| b as f64 / 1e9;
    let Some(b) = budget_gb else {
        return if fit(need, mem_total) == "fits" {
            Speed { low: RESIDENT * 0.9, high: RESIDENT, note: "all weights in memory".into() }
        } else {
            Speed {
                low: 0.0,
                high: 0.0,
                note: format!(
                    "{:.0} GB of weights on {:.0} GB of memory without a budget swaps; set a memory budget",
                    gb(need),
                    gb(mem_total)
                ),
            }
        };
    };
    if b < BUDGET_SPEED[0].0 {
        return Speed { low: 0.0, high: 0.0, note: "below about 3 GB the budget plan refuses to start".into() };
    }
    let last = BUDGET_SPEED[BUDGET_SPEED.len() - 1];
    let (low, high) = if b >= last.0 {
        // Past 16 GB the hit rate climbs toward 1.0; the cached path tops out
        // well below the resident one.
        let t = ((b - last.0) / (gb(need).max(last.0 + 1.0) - last.0)).clamp(0.0, 1.0);
        (last.1 + t * (BUDGET_CEILING.0 - last.1), last.2 + t * (BUDGET_CEILING.1 - last.2))
    } else {
        let i = BUDGET_SPEED.iter().position(|p| p.0 > b).unwrap_or(1);
        let (a, c) = (BUDGET_SPEED[i - 1], BUDGET_SPEED[i]);
        let t = (b - a.0) / (c.0 - a.0);
        (a.1 + t * (c.1 - a.1), a.2 + t * (c.2 - a.2))
    };
    let mut note = format!("{b:.0} GB budget: cold experts stream from disk");
    if b > gb(mem_total) {
        note = format!("the budget is larger than this computer's {:.0} GB of memory", gb(mem_total));
    } else if fit(need, mem_total) == "fits" {
        note.push_str(&format!("; without a budget it would run at about {RESIDENT:.0} tok/s"));
    }
    Speed { low, high, note }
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
mod speed_tests {
    use super::*;

    const GB: u64 = 1_000_000_000;

    #[test]
    fn speed_follows_the_measured_budgets() {
        let need = 32 * GB;
        let at = |b: f64| speed(Some(b), need, 24 * GB);
        assert_eq!((at(8.0).low, at(8.0).high), (9.3, 13.7));
        let mid = at(12.0);
        assert!(mid.low > 9.3 && mid.high < 17.0, "{mid:?}");
        assert!(at(20.0).high <= 27.0 && at(20.0).high > 17.0);
        assert_eq!(at(2.0).high, 0.0);
        assert_eq!(speed(None, need, 64 * GB).high, 90.0);
        let swaps = speed(None, need, 24 * GB);
        assert_eq!(swaps.high, 0.0);
        assert!(swaps.note.contains("budget"));
        assert!(speed(Some(48.0), need, 24 * GB).note.contains("larger"));
    }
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
