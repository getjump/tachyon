//! The Muse Glimmer entry of the model-family registry ([`crate::family`]).
//!
//! The goldens are the checkpoint's own `config.json`, cases rendered with
//! its Jinja chat template, and a capture of `llama-server` on the same GGUF
//! (see `golden/capture_logits.py`). The entry has no loader here: the
//! graphs live in `tachyon-engine` and `tachyon-portable`.

use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use tachyon_core::Error;
use tachyon_core::architecture::Architecture;

use super::config::GlimmerConfig;
use super::weights::GlimmerFile;
use crate::chat_template::TemplateFamily;
use crate::family::{Family, Geometry, Tolerances};

pub const FAMILY: Family = Family {
    architecture: Architecture::MuseGlimmer,
    run_env: "TACHYON_RUN_GLIMMER",
    default_dir,
    template: TemplateFamily::Glimmer,
    golden_dir: "src/muse_glimmer/golden",
    config: "config.json",
    template_cases: "template_cases.json",
    logits: "logits.json",
    parse_config,
    render: |template, messages, tools| template.render(messages, tools),
    tolerances,
    load: LOAD,
};

#[cfg(feature = "mlx")]
const LOAD: Option<crate::family::LoadFn> = Some(load);
#[cfg(not(feature = "mlx"))]
const LOAD: Option<crate::family::LoadFn> = None;

/// `architectures` entry of the original checkpoint's `config.json`.
pub const CONFIG_ARCHITECTURE: &str = "MuseGlimmerForConditionalGeneration";

/// `TACHYON_GLIMMER_DIR`, else `~/.cache/muse-glimmer-1.5-30b`: a directory
/// with the GGUF, `tokenizer.json` and, optionally, `config.json`.
pub fn default_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("TACHYON_GLIMMER_DIR") {
        return PathBuf::from(dir);
    }
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_default()
        .join(".cache/muse-glimmer-1.5-30b")
}

fn parse_config(text: &str) -> Result<Geometry, Error> {
    let cfg = GlimmerConfig::from_json_str(text)?;
    Ok(Geometry {
        vocab: cfg.vocab,
        hidden: cfg.hidden,
        layers: cfg.layers,
        experts: 1,
        top_k: 1,
        eos: cfg.eos,
    })
}

/// Measured against llama-server on the same Q4_K weights (6 rows, top-5
/// log-probabilities, 8 teacher-forced steps): the same argmax everywhere,
/// largest |dlogprob| 0.015, 8/8 greedy. The gates keep a few times that: a
/// 0.004 logit tie flipped one token of 64 at 4500 tokens on another prompt.
fn tolerances(_bits: Option<u8>) -> Tolerances {
    Tolerances {
        argmax_margin: 0.05,
        expert_agreement: None,
        greedy: 0.875,
        logit: Some(0.05),
    }
}

/// The directory that holds a checkpoint given as a `.gguf` file or a
/// directory: the sibling files (`tokenizer.json`, `config.json`) are read
/// from it.
pub fn checkpoint_dir(path: &Path) -> &Path {
    if path.is_file() {
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
    } else {
        path
    }
}

/// Whether `path` is a `.gguf` file, or a directory without `config.json`
/// that holds a model GGUF.
pub fn is_gguf_checkpoint(path: &Path) -> bool {
    if path.is_file() {
        return path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    }
    path.is_dir() && !path.join("config.json").is_file() && GlimmerFile::resolve(path).is_ok()
}

/// What `config.json` would say about a checkpoint: its own file, or, for a
/// GGUF without one, an `architectures` list built from the GGUF's
/// `general.architecture`. Lets the CLI recognize the family from either.
pub fn read_checkpoint(path: &Path) -> Result<Value, Error> {
    if !path.is_file() && path.join("config.json").is_file() {
        return tachyon_core::config::read_checkpoint(path);
    }
    let arch = GlimmerFile::architecture(path)?;
    let name = if arch == super::config::GGUF_ARCH {
        CONFIG_ARCHITECTURE.to_string()
    } else {
        arch
    };
    Ok(json!({ "architectures": [name] }))
}

#[cfg(feature = "mlx")]
fn load(path: &Path) -> Result<Box<dyn crate::family::ParityModel>, Error> {
    use super::cache::Cache;
    use super::model::Model;

    struct Parity {
        model: Model,
        cache: Cache,
    }

    impl Parity {
        fn rows(&mut self, ids: &[u32]) -> Result<Vec<f32>, Error> {
            let (hidden, _) = self.model.forward(ids, &mut self.cache, &[])?;
            self.model
                .head(&hidden)?
                .astype(tachyon_core::DType::F32)?
                .to_vec_f32()
        }
    }

    impl crate::family::ParityModel for Parity {
        fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>, Error> {
            self.cache = self.model.new_cache();
            self.rows(ids)
        }

        fn step(&mut self, token: u32) -> Result<Vec<f32>, Error> {
            self.rows(&[token])
        }

        fn bits(&self) -> Option<u8> {
            Some(4)
        }
    }

    let model = Model::load(path)?;
    let cache = model.new_cache();
    Ok(Box::new(Parity { model, cache }))
}
