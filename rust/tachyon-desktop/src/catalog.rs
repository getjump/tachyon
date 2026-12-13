// The desktop is a separate workspace with an older MSRV than tachyon-core.
#[path = "../../tachyon-core/src/architecture.rs"]
pub mod architecture;

use crate::config::{Config, Profile, expand_home};
use crate::settings;
use architecture::Architecture;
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
                          affine 4-bit, group 64. Needs about 32 GB of memory; with less, cold experts are read from disk."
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
    if e.id == MAIN_ID
        && cfg.models_dir.trim().is_empty()
        && let Some(dir) = std::env::var_os("TACHYON_QWEN4_DIR")
    {
        return PathBuf::from(dir);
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
    read_config(dir)
        .map(|v| architecture::names(&v).map(String::from).collect())
        .unwrap_or_default()
}

pub fn read_config(dir: &Path) -> Result<serde_json::Value, String> {
    let path = dir.join("config.json");
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn supported(profile: &Profile) -> Vec<Architecture> {
    use architecture::{Backend, serving};
    match settings::value(profile, "--backend").unwrap_or(settings::DEFAULT_BACKEND) {
        "mlx" if settings::mesh_workers(profile).is_empty() => serving(Backend::Mlx),
        "mlx" => serving(Backend::Mesh),
        "cpu" => serving(Backend::Portable),
        // The desktop offers the Qwen4 graph on torch only; the CLI also
        // serves ZAYA there (`Backend::Torch`), which the desktop does not
        // list yet, so it keeps the portable set.
        "torch" => serving(Backend::Portable),
        _ => Vec::new(),
    }
}

/// The kind and architectures of a repo added by id. The kind is stored, so
/// it follows what this build can serve in any backend, not the active
/// profile: switching the backend later must not turn a model into `Other`.
/// The profile's backend only decides whether the model can be used now.
pub fn classify(
    conf: &serde_json::Value,
    requested: &str,
) -> Result<(Kind, Vec<String>, bool), String> {
    let architectures: Vec<String> = architecture::names(conf).map(String::from).collect();
    let supported = family(
        &architectures,
        &architecture::serving(architecture::Backend::Mlx),
    )
    .is_some();
    if requested == "checkpoint" && !supported {
        architecture::require(conf, &architecture::serving(architecture::Backend::Mlx))?;
    }
    let kind = match requested {
        "auto" if supported => Kind::Checkpoint,
        "auto" => Kind::Other,
        k => Kind::parse(k),
    };
    Ok((kind, architectures, supported))
}

pub fn family(archs: &[String], supported: &[Architecture]) -> Option<Architecture> {
    architecture::identify(archs.iter().map(String::as_str), supported)
}

/// Room left for the system and the KV cache when the weights are resident.
const HEADROOM: u64 = 8_000_000_000;

/// Whether a checkpoint of `need` bytes runs with `backend` on a computer
/// with `mem_total` bytes: `fits` with room for the system and the KV cache;
/// `budget` when part of it streams from disk, with at least about a third
/// of the weights in memory (on mlx under a memory budget, on cpu from the
/// mapped checkpoint); else `too_big`.
pub fn fit(backend: &str, need: u64, mem_total: u64) -> &'static str {
    let streams = if backend == "cpu" {
        mem_total
    } else {
        mem_total.saturating_sub(HEADROOM)
    };
    if need + HEADROOM <= mem_total {
        "fits"
    } else if need <= 3 * streams {
        "budget"
    } else {
        "too_big"
    }
}

/// What decode speed to expect from the served checkpoint, and the settings
/// row that says it.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Speed {
    /// Decode tokens per second, low and high; 0 when there is no number.
    pub low: f64,
    pub high: f64,
    pub note: String,
    /// Where the numbers come from.
    pub source: &'static str,
    /// The settings row it belongs to.
    pub key: &'static str,
}

/// Budget GB, decode tok/s low and high: `TACHYON_MEM_BUDGET` at 3, 8 and
/// 16 GB, cold expert cache, 64 tokens over three prompts (8 GB: the range
/// over prefill chunks of 16 and 2048 rows).
const BUDGET_SPEED: [(f64, f64, f64); 3] = [(3.0, 4.6, 5.2), (8.0, 9.3, 13.7), (16.0, 14.4, 17.0)];
/// The cached path at a hit rate of 1.0, the ceiling of any budget.
const BUDGET_CEILING: (f64, f64) = (17.0, 27.0);
/// Fully resident, fused.
const RESIDENT: f64 = 90.0;
const MLX_SOURCE: &str = "from measurements of Qwen4 35B-A3B on an Apple Silicon Mac";

fn gb(b: u64) -> f64 {
    b as f64 / 1e9
}

/// The expectation for `backend`, if there is one: mlx from measurements of
/// its memory budget, cpu from how much of the checkpoint fits in memory.
pub fn speed(backend: &str, budget_gb: Option<f64>, need: u64, mem_total: u64) -> Option<Speed> {
    match backend {
        "mlx" => Some(mlx_speed(budget_gb, need, mem_total)),
        "cpu" => Some(cpu_speed(need, mem_total)),
        _ => None,
    }
}

/// The cpu backend maps the checkpoint: what fits stays in the page cache,
/// the rest is read again on every token. A memory budget does not apply,
/// and its speed is the CPU's and the disk's, so there is no number to give.
fn cpu_speed(need: u64, mem_total: u64) -> Speed {
    let note = if fit("cpu", need, mem_total) == "fits" {
        format!(
            "The {:.0} GB checkpoint fits in {:.0} GB of memory: after the first requests the cpu backend reads it from memory, and the CPU sets the speed",
            gb(need),
            gb(mem_total)
        )
    } else {
        format!(
            "{:.0} GB of weights on {:.0} GB of memory: the cpu backend reads the experts that do not fit from disk on every token, so the disk sets the speed",
            gb(need),
            gb(mem_total)
        )
    };
    Speed {
        low: 0.0,
        high: 0.0,
        note,
        source: "",
        key: "--backend",
    }
}

fn mlx_speed(budget_gb: Option<f64>, need: u64, mem_total: u64) -> Speed {
    let speed = |low: f64, high: f64, note: String| Speed {
        low,
        high,
        note,
        source: MLX_SOURCE,
        key: "TACHYON_MEM_BUDGET",
    };
    let Some(b) = budget_gb else {
        return if fit("mlx", need, mem_total) == "fits" {
            speed(RESIDENT * 0.9, RESIDENT, "all weights in memory".into())
        } else {
            speed(
                0.0,
                0.0,
                format!(
                    "Expect no useful speed: {:.0} GB of weights on {:.0} GB of memory without a budget swaps; set a memory budget",
                    gb(need),
                    gb(mem_total)
                ),
            )
        };
    };
    if b < BUDGET_SPEED[0].0 {
        return speed(
            0.0,
            0.0,
            "Expect no useful speed: below about 3 GB the budget plan refuses to start".into(),
        );
    }
    let last = BUDGET_SPEED[BUDGET_SPEED.len() - 1];
    let (low, high) = if b >= last.0 {
        // Past 16 GB the hit rate climbs toward 1.0; the cached path tops out
        // well below the resident one.
        let t = ((b - last.0) / (gb(need).max(last.0 + 1.0) - last.0)).clamp(0.0, 1.0);
        (
            last.1 + t * (BUDGET_CEILING.0 - last.1),
            last.2 + t * (BUDGET_CEILING.1 - last.2),
        )
    } else {
        let i = BUDGET_SPEED.iter().position(|p| p.0 > b).unwrap_or(1);
        let (a, c) = (BUDGET_SPEED[i - 1], BUDGET_SPEED[i]);
        let t = (b - a.0) / (c.0 - a.0);
        (a.1 + t * (c.1 - a.1), a.2 + t * (c.2 - a.2))
    };
    let mut note = format!("{b:.0} GB budget: cold experts stream from disk");
    if b > gb(mem_total) {
        note = format!(
            "the budget is larger than this computer's {:.0} GB of memory",
            gb(mem_total)
        );
    } else if fit("mlx", need, mem_total) == "fits" {
        note.push_str(&format!(
            "; without a budget it would run at about {RESIDENT:.0} tok/s"
        ));
    }
    speed(low, high, note)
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
        let at = |b: f64| speed("mlx", Some(b), need, 24 * GB).unwrap();
        assert_eq!((at(8.0).low, at(8.0).high), (9.3, 13.7));
        assert_eq!(at(8.0).key, "TACHYON_MEM_BUDGET");
        let mid = at(12.0);
        assert!(mid.low > 9.3 && mid.high < 17.0, "{mid:?}");
        assert!(at(20.0).high <= 27.0 && at(20.0).high > 17.0);
        assert_eq!(at(2.0).high, 0.0);
        assert_eq!(speed("mlx", None, need, 64 * GB).unwrap().high, 90.0);
        let swaps = speed("mlx", None, need, 24 * GB).unwrap();
        assert_eq!(swaps.high, 0.0);
        assert!(swaps.note.contains("budget"));
        assert!(at(48.0).note.contains("larger"));
    }

    /// The cpu backend gets no Mac numbers and no budget advice: it says how
    /// much of the checkpoint is read from disk, on the backend row.
    #[test]
    fn cpu_speed_names_the_disk_not_a_budget() {
        let deck = speed("cpu", None, 32 * GB, 15 * GB).unwrap();
        assert_eq!((deck.low, deck.high, deck.key), (0.0, 0.0, "--backend"));
        assert!(
            deck.note.contains("from disk on every token"),
            "{}",
            deck.note
        );
        assert!(
            !deck.note.contains("budget") && !deck.note.contains("Mac"),
            "{}",
            deck.note
        );
        assert_eq!(speed("cpu", Some(8.0), 32 * GB, 15 * GB).unwrap(), deck);
        let roomy = speed("cpu", None, 32 * GB, 64 * GB).unwrap();
        assert!(roomy.note.contains("fits in 64 GB"), "{}", roomy.note);
        assert_eq!(speed("mock", None, 32 * GB, 15 * GB), None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_repo_is_classified_by_the_build_not_the_active_backend() {
        for (class, supported) in [
            ("Qwen4MoeForCausalLM", true),
            ("ZayaForCausalLM", true),
            ("LlamaForCausalLM", false),
        ] {
            let conf = serde_json::json!({"architectures": [class]});
            let (kind, archs, ok) = classify(&conf, "auto").unwrap();
            assert_eq!(ok, supported, "{class}");
            assert_eq!(archs, [class]);
            assert_eq!(
                kind,
                if supported {
                    Kind::Checkpoint
                } else {
                    Kind::Other
                }
            );
        }
        let conf = serde_json::json!({"architectures": ["LlamaForCausalLM"]});
        assert!(classify(&conf, "checkpoint").is_err());
        assert_eq!(classify(&conf, "dflash").unwrap().0, Kind::Dflash);
    }

    #[test]
    fn fit_classes() {
        let gb = 1_000_000_000u64;
        assert_eq!(fit("mlx", 32 * gb, 48 * gb), "fits");
        assert_eq!(fit("mlx", 32 * gb, 36 * gb), "budget");
        assert_eq!(fit("mlx", 32 * gb, 16 * gb), "too_big");
        // The cpu backend maps the checkpoint and reads the rest from disk.
        assert_eq!(fit("cpu", 32 * gb, 48 * gb), "fits");
        assert_eq!(fit("cpu", 32 * gb, 16 * gb), "budget");
        assert_eq!(fit("cpu", 32 * gb, 8 * gb), "too_big");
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
        let mut cfg = Config {
            models_dir: "/models".into(),
            ..Config::default()
        };
        cfg.custom_models.push(crate::config::CustomModel {
            repo: "org/Some-Model".into(),
            kind: "checkpoint".into(),
        });
        let e = find(&cfg, "org/Some-Model").unwrap();
        assert_eq!(path(&cfg, &e), PathBuf::from("/models/org--Some-Model"));
        assert_eq!(e.kind, Kind::Checkpoint);
    }
}
