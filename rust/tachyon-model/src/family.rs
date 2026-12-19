//! One registry per model family.
//!
//! A family is the checkpoint architecture it claims, the parser that reads
//! its `config.json`, the loader that materializes it, the renderer that
//! builds its chat prompt, and the golden files that pin it. The names, the
//! backends that serve it and the desktop's cache rule are one entry in
//! `tachyon_core::architecture::SPECS`; the rest is one entry here. The
//! shared test in `tests/family.rs` runs every entry's template cases and
//! golden logits, and fails when a `SPECS` entry has no [`FAMILIES`] entry.
//!
//! See `docs/ADDING-A-MODEL.md` for the capture commands and tolerances.

use std::path::{Path, PathBuf};

use serde_json::Value;
use tachyon_core::Error;
use tachyon_core::architecture::Architecture;

use crate::chat_template::{
    ChatTemplate, Message, ReasoningEffort, TemplateError, TemplateFamily, ToolSpec,
};

/// The common geometry every family config carries; the shared test uses it
/// to check the golden ids against the checkpoint the parser accepts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub vocab: usize,
    pub hidden: usize,
    pub layers: usize,
    pub experts: usize,
    pub top_k: usize,
    pub eos: Vec<u32>,
}

/// What the shared test accepts from a family's logits against the reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tolerances {
    /// The family's argmax must be one of the reference top-k ids within this
    /// many logits of the reference top-1; `0.0` means the same id.
    pub argmax_margin: f32,
    /// Minimum expert agreement, when the golden capture records routing.
    /// The shared test has no routing hook and does not read it; the family's
    /// own parity test does.
    pub expert_agreement: Option<f64>,
    /// Minimum fraction of teacher-forced greedy tokens that match.
    pub greedy: f64,
    /// Maximum `|ours - reference|` on the golden top-k logits; `None` logs
    /// the difference without gating it (the reference has no measured bound).
    pub logit: Option<f32>,
}

/// One prefill row of a golden capture: the reference's top-k logits.
#[derive(Clone, Debug, PartialEq)]
pub struct GoldenRow {
    /// Position in the prefill of [`GoldenLogits::logits_ids`].
    pub pos: usize,
    /// Top-k token ids, best first.
    pub ids: Vec<u32>,
    /// Their reference logits, in the same order.
    pub logits: Vec<f32>,
    /// Reference `logsumexp` of the full row, when the capture recorded it.
    pub logsumexp: Option<f64>,
}

/// The common golden-logits file (`logits.json`) of every family.
#[derive(Clone, Debug, PartialEq)]
pub struct GoldenLogits {
    /// The prompt the greedy tokens were decoded from.
    pub prompt_ids: Vec<u32>,
    /// The prompt the rows were captured on: a prefix of `prompt_ids`, or
    /// `prompt_ids` followed by teacher-forced greedy tokens.
    pub logits_ids: Vec<u32>,
    pub rows: Vec<GoldenRow>,
    /// Reference greedy tokens after `prompt_ids`.
    pub tokens: Vec<u32>,
    /// The rows hold log-probabilities (`"kind": "logprobs"` in the file),
    /// not logits: the reference server cannot return raw logits. The test
    /// shifts its own rows by their logsumexp before comparing.
    pub logprobs: bool,
}

/// A loaded checkpoint reduced to the two calls the shared golden test needs.
pub trait ParityModel {
    /// Logits `[ids.len(), vocab]` for a fresh prefill of `ids`.
    fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>, Error>;

    /// Last-position logits `[vocab]` for the token after
    /// [`prefill`](Self::prefill).
    fn step(&mut self, token: u32) -> Result<Vec<f32>, Error>;

    /// Load precision, for [`Tolerances`].
    fn bits(&self) -> Option<u8>;
}

pub type LoadFn = fn(&Path) -> Result<Box<dyn ParityModel>, Error>;

/// Everything a contributor adds for a model family.
pub struct Family {
    /// Names and the public identifier; see [`Architecture`].
    pub architecture: Architecture,
    /// Environment variable that opts the checkpoint-loading tests in.
    pub run_env: &'static str,
    /// The default checkpoint directory, honoring the family's override
    /// environment variable.
    pub default_dir: fn() -> PathBuf,
    /// The chat shape the renderer produces.
    pub template: TemplateFamily,
    /// Directory of the golden files, relative to the crate root.
    pub golden_dir: &'static str,
    /// `config.json` of the reference checkpoint.
    pub config: &'static str,
    /// Chat-template cases captured from the reference Jinja template.
    pub template_cases: &'static str,
    /// [`GoldenLogits`] captured from the reference implementation.
    pub logits: &'static str,
    /// Parse a checkpoint `config.json` into [`Geometry`].
    pub parse_config: fn(&str) -> Result<Geometry, Error>,
    /// Render this family's chat prompt.
    pub render: fn(&ChatTemplate, &[Message], &[ToolSpec]) -> Result<String, TemplateError>,
    /// Gate values for [`logits`](Self::logits).
    pub tolerances: fn(Option<u8>) -> Tolerances,
    /// The loader, `None` without the MLX feature.
    pub load: Option<LoadFn>,
}

/// Every family the engine registers.
pub const FAMILIES: &[Family] = &[
    crate::qwen4::family::FAMILY,
    crate::zaya::family::FAMILY,
    crate::qwen3_5::family::FAMILY,
    crate::muse_glimmer::family::FAMILY,
];

/// The registry entry of `architecture`.
///
/// # Panics
///
/// When the family has a `SPECS` entry but no [`FAMILIES`] entry; the shared
/// test fails first, so serving never gets that far.
pub fn of(architecture: Architecture) -> &'static Family {
    FAMILIES
        .iter()
        .find(|family| family.architecture == architecture)
        .expect("every SPECS entry has a FAMILIES entry")
}

impl Family {
    /// Stable identifier, [`Architecture::id`].
    pub fn id(&self) -> &'static str {
        self.architecture.id()
    }

    /// The checkpoint directory, or the environment's override.
    pub fn checkpoint_dir(&self) -> PathBuf {
        (self.default_dir)()
    }

    /// One golden file of this family. `root` is the crate directory; the
    /// caller supplies it so no build path is compiled into the library.
    pub fn golden_path(&self, root: &Path, name: &str) -> PathBuf {
        root.join(self.golden_dir).join(name)
    }

    /// Parse `config.json` from the golden checkpoint.
    pub fn golden_config(&self, root: &Path) -> Result<Geometry, String> {
        let path = self.golden_path(root, self.config);
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        (self.parse_config)(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Read the family's [`GoldenLogits`].
    pub fn goldens(&self, root: &Path) -> Result<GoldenLogits, String> {
        let path = self.golden_path(root, self.logits);
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        parse_goldens(&text).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Render one template case from [`template_cases`](Self::template_cases).
    pub fn render_case(&self, case: &Value) -> Result<String, TemplateError> {
        let messages = case["messages"]
            .as_array()
            .into_iter()
            .flatten()
            .map(Message::from_json)
            .collect::<Result<Vec<_>, _>>()?;
        let tools = case["tools"]
            .as_array()
            .into_iter()
            .flatten()
            .map(ToolSpec::from_json)
            .collect::<Result<Vec<_>, _>>()?;
        let kwargs = &case["kwargs"];
        let effort = kwargs
            .get("reasoning_effort")
            .and_then(Value::as_str)
            .map(ReasoningEffort::parse)
            .transpose()?;
        let template = ChatTemplate {
            family: self.template,
            enable_thinking: kwargs.get("enable_thinking").and_then(Value::as_bool),
            reasoning_effort: effort,
            preserve_thinking: kwargs.get("preserve_thinking").and_then(Value::as_bool),
            add_generation_prompt: kwargs
                .get("add_generation_prompt")
                .and_then(Value::as_bool)
                .unwrap_or(true),
            current_date: kwargs
                .get("current_date")
                .and_then(Value::as_str)
                .map(str::to_string),
        };
        (self.render)(&template, &messages, &tools)
    }
}

fn parse_goldens(text: &str) -> Result<GoldenLogits, String> {
    let value: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
    let ids = |name: &str| -> Result<Vec<u32>, String> {
        value[name]
            .as_array()
            .ok_or_else(|| format!("{name} is not an array"))?
            .iter()
            .map(|v| {
                v.as_u64()
                    .filter(|n| *n <= u32::MAX as u64)
                    .map(|n| n as u32)
                    .ok_or_else(|| format!("{name} holds a non-token id"))
            })
            .collect()
    };
    let prompt_ids = ids("prompt_ids")?;
    let logits_ids = ids("logits_ids")?;
    let tokens = ids("tokens")?;
    if prompt_ids.is_empty() || logits_ids.is_empty() {
        return Err("empty prompt".into());
    }
    if !prompt_ids.starts_with(&logits_ids) && !logits_ids.starts_with(&prompt_ids) {
        return Err("logits_ids and prompt_ids are not prefixes of one another".into());
    }
    let mut rows = Vec::new();
    for row in value["rows"]
        .as_array()
        .ok_or("rows is not an array")?
        .iter()
    {
        let pos = row["pos"].as_u64().ok_or("row without pos")? as usize;
        if pos >= logits_ids.len() {
            return Err(format!("row pos {pos} past {} ids", logits_ids.len()));
        }
        let row_ids: Vec<u32> = row["ids"]
            .as_array()
            .ok_or("row without ids")?
            .iter()
            .map(|v| v.as_u64().map(|n| n as u32).ok_or("bad row id"))
            .collect::<Result<_, _>>()?;
        let row_logits: Vec<f32> = row["logits"]
            .as_array()
            .ok_or("row without logits")?
            .iter()
            .map(|v| v.as_f64().map(|n| n as f32).ok_or("bad row logit"))
            .collect::<Result<_, _>>()?;
        if row_ids.len() != row_logits.len() {
            return Err(format!(
                "row {pos}: {} ids, {} logits",
                row_ids.len(),
                row_logits.len()
            ));
        }
        rows.push(GoldenRow {
            pos,
            ids: row_ids,
            logits: row_logits,
            logsumexp: row["logsumexp"].as_f64(),
        });
    }
    if rows.is_empty() {
        return Err("no rows".into());
    }
    Ok(GoldenLogits {
        prompt_ids,
        logits_ids,
        rows,
        tokens,
        logprobs: value["kind"].as_str() == Some("logprobs"),
    })
}
