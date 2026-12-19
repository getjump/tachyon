//! What a model of the board does on this computer: runs in memory, runs
//! with its experts on SSD, needs the mesh, needs the cpu backend, is too
//! big, or is not something tachyon serves at all.
//!
//! The verdict is a pure function of the row (what Hugging Face says about
//! the repo, see [`crate::board::Weights`]) and the machine (memory, free
//! disk, the active profile's backend and mesh workers). Qwen4 goes through
//! the engine's own memory planner, [`memory_plan`], with the numbers its
//! `config.json` gives, so the board and `TACHYON_MEM_BUDGET` agree; the
//! other families use [`catalog::fit`]. Speed is only ever a measured number
//! from [`catalog::speed`], never a guess.

// The planner is compiled from the core crate, as `architecture` is in the
// catalog: this crate is a separate workspace with an older MSRV.
#[path = "../../tachyon-core/src/memory_plan.rs"]
#[allow(dead_code)] // the engine's log lines and tests use more than the board does
mod memory_plan;

use crate::board::{Board, Metric, Model, Source, Weights};
use crate::catalog;
use crate::catalog::architecture::{Architecture, Backend, serving};
use crate::config::Profile;
use crate::settings;
use memory_plan::{BudgetRequest, DEFAULT_MAX_CONTEXT, ModelSizes};
use serde::{Deserialize, Serialize};

/// Bytes in a decimal GB, as `TACHYON_MEM_BUDGET` and the Models page count.
const GB: f64 = 1e9;

/// Memory the engine keeps for the system when `TACHYON_MEM_BUDGET` is unset
/// (`docs/CONFIG.md`, the memory plan).
const SYSTEM_RESERVE: u64 = 2_000_000_000;
/// A mesh head offers this share of its memory by default
/// (`tachyon_mesh::default_mem_offer`); the budget a plan for streaming the
/// experts assumes, leaving the rest to the OS and other apps.
const OFFER_NUM: u64 = 3;
const OFFER_DEN: u64 = 4;
/// Free space the downloader keeps (`hf::FREE_SPACE_MARGIN`).
const DISK_MARGIN: u64 = 1 << 30;
/// Bytes per weight of a 4-bit MLX quant: 4 bits plus a bf16 scale and bias
/// per group of 64.
const Q4_BYTES_PER_PARAM: f64 = 4.5 / 8.0;
/// The checkpoint the speed table was measured with (`catalog::builtin`); its
/// numbers say nothing about a model of a very different size.
const MEASURED_BYTES: u64 = 32_200_000_000;
const MEASURED_TOLERANCE: f64 = 0.15;
/// The phone's rule for a GGUF (`local.rs` `fit`): the file times 1.15 plus
/// 300 MB of context at 8K must stay within 40% of its RAM.
const PHONE_FILE_FACTOR: f64 = 1.15;
const PHONE_CONTEXT_BYTES: f64 = 300e6;
const PHONE_RAM_SHARE: f64 = 0.40;
/// A phone with more RAM than this does not exist, so the hint is left out.
const PHONE_RAM_MAX: f64 = 24.0;

/// Where a model stands on this computer, best first.
#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum State {
    /// Every weight fits in memory.
    Runs,
    /// Routed experts that do not fit are read from the SSD.
    RunsSsd,
    /// Fits across this computer and its mesh workers.
    Mesh,
    /// Mesh workers are set, but how much memory they offer is not known.
    MeshPossible,
    /// Runs on the cpu backend with the checkpoint in memory.
    Cpu,
    /// Runs on the cpu backend reading most of the checkpoint from disk.
    CpuSlow,
    TooBig,
    /// An architecture tachyon does not serve.
    Unsupported,
    /// Served, but not from the weights in this repo (no 4-bit MLX weights,
    /// or a GGUF is needed).
    NoWeights,
    /// Nothing is known to say.
    Unknown,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Verdict {
    pub state: State,
    /// The tachyon family (`qwen4`, `qwen35`, `zaya`), when it serves one.
    pub family: Option<&'static str>,
    /// The numbers behind the state, one sentence each.
    pub tip: String,
    /// Weights at 4-bit in GB, when known.
    pub size_gb: Option<f64>,
    /// The size is the parameters' estimate: the 4-bit builds of a family
    /// tachyon serves were not looked up yet.
    pub quants_pending: bool,
    /// Share of the routed experts kept in memory (`runs_ssd`).
    pub resident_pct: Option<u32>,
    /// Whether the download fits the free disk; none when it is not asked.
    pub disk: Option<bool>,
    pub disk_need_gb: Option<f64>,
    pub disk_free_gb: Option<f64>,
    /// Smallest phone RAM that fits a 4-bit GGUF of it, when a phone could.
    pub phone_min_gb: Option<f64>,
    /// Measured decode speed, only where the repo has measurements.
    pub speed: Option<String>,
}

/// The computer the board is read on.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Machine {
    pub mem_total: u64,
    pub disk_free: Option<u64>,
    pub backend: String,
    /// Mesh workers of the active profile; none when it runs alone.
    #[serde(skip)]
    pub mesh: Option<Mesh>,
    pub workers: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Mesh {
    /// Memory this computer gives its share of the layers.
    pub head_offer: u64,
    /// Each worker's offer, when it announced one.
    pub workers: Vec<Option<u64>>,
}

impl Machine {
    pub fn of(profile: &Profile, mem_total: u64, disk_free: Option<u64>) -> Self {
        let workers = settings::mesh_workers(profile);
        let mesh = (!workers.is_empty()).then(|| Mesh {
            head_offer: settings::value(profile, "--mesh-mem-gb")
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|g| g.is_finite() && *g > 0.0)
                .map_or(mem_total / OFFER_DEN * OFFER_NUM, |g| (g * GB) as u64),
            workers: workers.iter().map(|w| crate::mesh::offer(w)).collect(),
        });
        Self {
            mem_total,
            disk_free,
            backend: settings::backend(profile),
            workers: workers.len(),
            mesh,
        }
    }
}

/// The families some backend of this build serves.
pub fn served_family(archs: &[String]) -> Option<Architecture> {
    let mut supported = serving(Backend::Mlx);
    supported.extend(serving(Backend::Portable));
    catalog::family(archs, &supported)
}

/// Model numbers the planner needs, from a repo's `config.json`; the one
/// thing a board row keeps of it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sizing {
    pub n_layers: u64,
    pub n_experts: u64,
    pub top_k: u64,
    /// One routed expert with its scales and biases at 4-bit, group 64.
    pub record_expert: u64,
    pub kv_bytes_per_token: u64,
    pub state_bytes: u64,
    /// The PLE n-gram tables: read through a file mapping, not device memory.
    pub ple_bytes: u64,
    /// Embedding and LM head: what every mesh stage loads beside its layers.
    pub other_bytes: u64,
}

/// Bytes of a 4-bit MLX weight with a bf16 scale and bias per group of 64:
/// `n * 9 / 16`.
fn q4(n: u64) -> u64 {
    n * 9 / 16
}

/// [`Sizing`] from a Qwen4 `config.json` (the root or its `text_config`),
/// with the formulas of `sizes_from_model` in `tachyon-model`; `None` when a
/// field the planner needs is missing.
pub fn sizing_from_config(conf: &serde_json::Value) -> Option<Sizing> {
    let t = conf
        .get("text_config")
        .filter(|t| t.is_object())
        .unwrap_or(conf);
    let n = |k: &str| t[k].as_u64();
    let hidden = n("hidden_size")?;
    let layers = n("num_hidden_layers")?;
    let heads = n("num_attention_heads")?;
    let kv_heads = n("num_key_value_heads")?;
    let head_dim = n("head_dim")
        .filter(|d| *d > 0)
        .or(hidden.checked_div(heads))?;
    let (experts, top_k, moe_hidden) = (
        n("num_experts")?,
        n("num_experts_per_tok")?,
        n("moe_intermediate_size")?,
    );
    let full = t["layer_types"]
        .as_array()?
        .iter()
        .filter(|l| l.as_str() == Some("full_attention"))
        .count() as u64;
    let linear = layers.checked_sub(full)?;
    let (hk, hv, dk, dv, conv) = (
        n("linear_num_key_heads")?,
        n("linear_num_value_heads")?,
        n("linear_key_head_dim")?,
        n("linear_value_head_dim")?,
        n("linear_conv_kernel_dim")?,
    );
    let conv_dim = 2 * hk * dk + hv * dv;
    let gdn = hv * dv * dk * 4 + conv.saturating_sub(1) * conv_dim * 2;
    let ple_layers = t["ple_layer_ids"].as_array().map_or(0, |a| a.len() as u64);
    let ngram = n("ngram_size").unwrap_or(0);
    let ple_conv = n("ple_conv_kernel_size").unwrap_or(4);
    let ple_state = ple_layers * ple_conv.saturating_sub(1) * ngram * hidden * 4;
    // Each PLE layer's tables hold about `ngram_vocab_size_base` rows per
    // head over all heads: base rows of `ple_embed_dim` values in all.
    let ple_bytes = ple_layers
        * q4(n("ngram_vocab_size_base").unwrap_or(10_000_000) * n("ple_embed_dim").unwrap_or(0));
    let tied = t["tie_word_embeddings"].as_bool().unwrap_or(false);
    let embed = q4(n("vocab_size")? * hidden);
    Some(Sizing {
        n_layers: layers,
        n_experts: experts,
        top_k,
        record_expert: q4(3 * hidden * moe_hidden),
        kv_bytes_per_token: full * 2 * kv_heads * head_dim * 2,
        state_bytes: linear * gdn + ple_state,
        ple_bytes,
        other_bytes: if tied { embed } else { 2 * embed },
    })
}

impl Sizing {
    fn experts_total(&self) -> u64 {
        self.n_layers * self.n_experts * self.record_expert
    }

    /// The planner's inputs for a checkpoint of `weights` bytes: what is
    /// neither a routed expert nor a host-mapped PLE table is dense.
    fn plan_sizes(&self, weights: u64) -> ModelSizes {
        let dense = weights
            .saturating_sub(self.experts_total() + self.ple_bytes)
            .max(self.other_bytes);
        // Scales and biases are 3/16 of an expert's weights' count in bytes:
        // a record of packed weights alone is `record * 8 / 9`.
        let record_layer = self.record_expert / 9 * 8;
        ModelSizes {
            dense: dense as usize,
            record_expert: self.record_expert as usize,
            record_layer: record_layer as usize,
            total_side: (self.n_layers * self.n_experts * (self.record_expert - record_layer))
                as usize,
            n_experts: self.n_experts as usize,
            top_k: self.top_k as usize,
            n_layers: self.n_layers as usize,
            kv_bytes_per_token: self.kv_bytes_per_token as usize,
            state_bytes: self.state_bytes as usize,
            // QSA lifts the model's own cap; the plan reserves the default.
            context_cap: usize::MAX,
            host: 0,
        }
    }
}

fn gb(b: u64) -> f64 {
    b as f64 / GB
}

fn request(budget: u64) -> BudgetRequest {
    BudgetRequest {
        budget: budget as usize,
        max_context: Some(DEFAULT_MAX_CONTEXT),
        ..Default::default()
    }
}

/// The smallest budget `plan` accepts: the floor under any streaming run.
fn plan_floor(sizes: &ModelSizes, ceiling: u64) -> u64 {
    let (mut lo, mut hi) = (0u64, ceiling);
    while hi - lo > 1 << 20 {
        let mid = lo + (hi - lo) / 2;
        match memory_plan::plan(&request(mid), sizes) {
            Ok(_) => hi = mid,
            Err(_) => lo = mid,
        }
    }
    hi
}

fn speed_note(s: &catalog::Speed) -> Option<String> {
    (s.high > 0.0).then(|| format!("about {:.0}-{:.0} tok/s, {}", s.low, s.high, s.source))
}

fn near_measured(bytes: u64) -> bool {
    let d = bytes as f64 / MEASURED_BYTES as f64 - 1.0;
    d.abs() <= MEASURED_TOLERANCE
}

/// Size of the 4-bit quant: the exact MLX repo, else the parameters times
/// 4.5 bits, else a checkpoint that is already 4-bit class as published.
fn quant_bytes(m: &Model, w: Option<&Weights>) -> Option<u64> {
    if let Some(q) = w.and_then(|w| w.mlx4.as_ref()) {
        return Some(q.bytes);
    }
    if let Some(w) = w {
        if let (Some(params), Some(bytes)) = (w.params, w.bytes)
            && bytes as f64 <= params as f64 * Q4_BYTES_PER_PARAM * 1.02
        {
            return Some(bytes);
        }
        if let Some(params) = w.params {
            return Some((params as f64 * Q4_BYTES_PER_PARAM) as u64);
        }
    }
    m.params_b.map(|b| (b * 1e9 * Q4_BYTES_PER_PARAM) as u64)
}

fn phone_min(bytes: u64) -> Option<f64> {
    let min =
        gb(((bytes as f64 * PHONE_FILE_FACTOR + PHONE_CONTEXT_BYTES) / PHONE_RAM_SHARE) as u64);
    (min <= PHONE_RAM_MAX).then_some((min * 10.0).ceil() / 10.0)
}

fn verdict_of(state: State, tip: impl Into<String>) -> Verdict {
    Verdict {
        state,
        family: None,
        tip: tip.into(),
        size_gb: None,
        quants_pending: false,
        resident_pct: None,
        disk: None,
        disk_need_gb: None,
        disk_free_gb: None,
        phone_min_gb: None,
        speed: None,
    }
}

pub fn verdict(m: &Model, mach: &Machine) -> Verdict {
    let w = m.weights.as_ref();
    let size = quant_bytes(m, w);
    let mut v = judge(m, size, mach);
    v.size_gb = size.map(|s| (gb(s) * 10.0).round() / 10.0);
    if v.state != State::Unsupported {
        // The phone hint is for a model small enough to be worth asking about
        // there. A GGUF that was found gives the real file size; otherwise
        // the size at 4-bit stands in, and whether a GGUF exists and the
        // runtime loads it is the phone's to say.
        v.phone_min_gb = w
            .and_then(|w| w.gguf4.as_ref())
            .map(|g| g.bytes)
            .or(size)
            .and_then(phone_min);
    }
    v
}

fn judge(m: &Model, size: Option<u64>, mach: &Machine) -> Verdict {
    let Some(w) = m.weights.as_ref() else {
        if m.hf.is_some() {
            return verdict_of(
                State::Unknown,
                "Hugging Face did not answer for this repo (rate limit or network); the board looks again in a few minutes.",
            );
        }
        return verdict_of(
            State::Unknown,
            match size {
                Some(s) => format!(
                    "No Hugging Face repo to look at, so the architecture is unknown. The name suggests about {:.0} GB at 4-bit.",
                    gb(s)
                ),
                None => "No Hugging Face repo to look at, and no size in the name.".into(),
            },
        );
    };
    if !w.public {
        return verdict_of(
            State::Unknown,
            "The weights are not public: the repo is private, gated or gone.",
        );
    }
    let Some(family) = served_family(&w.archs) else {
        let arch = w.archs.first().map_or("none declared", String::as_str);
        let mut tip = format!("tachyon does not serve this architecture yet ({arch}).");
        if let Some(s) = size {
            tip.push_str(&format!(" About {:.0} GB at 4-bit, for reference.", gb(s)));
        }
        return verdict_of(State::Unsupported, tip);
    };
    let mut v = place(w, family, size, mach);
    v.family = Some(family.id());
    v
}

/// A family tachyon serves, on this computer.
fn place(w: &Weights, family: Architecture, size: Option<u64>, mach: &Machine) -> Verdict {
    let spec = family.spec();
    // Both Qwen families load a 4-bit MLX checkpoint (`Spec::cache_bits`).
    let download = if spec.cache_bits.is_some() {
        match (&w.mlx4, w.quants_checked) {
            (Some(q), _) => Some(q.bytes),
            (None, true) => {
                return verdict_of(
                    State::NoWeights,
                    "No 4-bit MLX weights of this model on Hugging Face: convert it with mlx_lm, or wait for a community quant.",
                );
            }
            // Not looked up yet: judge by the size the parameters suggest,
            // and say so; the page asks for the real one.
            (None, false) => None,
        }
    } else {
        w.bytes.or(w.stored)
    };
    let pending = spec.cache_bits.is_some() && !w.quants_checked && w.mlx4.is_none();
    let Some(weights) = download.or(size) else {
        return verdict_of(State::Unknown, "The repo does not say how big it is.");
    };
    let mut v = match family {
        Architecture::Qwen4 if mach.backend == "mlx" => match &w.sizing {
            Some(s) => qwen4_mlx(s, weights, mach),
            None => verdict_of(
                State::Unknown,
                "The repo's config.json could not be read; refresh the board.",
            ),
        },
        Architecture::Zaya => zaya(weights, mach),
        Architecture::MuseGlimmer => verdict_of(
            State::NoWeights,
            "Muse Glimmer runs from its Q4_K GGUF only: download the GGUF and start it with `tachyon serve --model FILE.gguf`.",
        ),
        // Qwen35 is served by the cpu backend only; Qwen4 runs there too.
        _ => cpu(weights, mach, family),
    };
    if matches!(
        v.state,
        State::Runs
            | State::RunsSsd
            | State::Mesh
            | State::MeshPossible
            | State::Cpu
            | State::CpuSlow
    ) && let Some(free) = mach.disk_free
    {
        let need = weights + DISK_MARGIN;
        v.disk = Some(need <= free);
        v.disk_need_gb = Some(gb(need));
        v.disk_free_gb = Some(gb(free));
    }
    v.quants_pending = pending;
    v
}

fn qwen4_mlx(s: &Sizing, weights: u64, mach: &Machine) -> Verdict {
    let m = mach.mem_total;
    let sizes = s.plan_sizes(weights);
    let budget_all = m.saturating_sub(SYSTEM_RESERVE);
    let measured = near_measured(weights);
    if let Ok(p) = memory_plan::plan(&request(budget_all), &sizes)
        && p.holds_all()
    {
        let mut v = verdict_of(
            State::Runs,
            format!(
                "Everything stays in memory: the plan needs {:.1} GB of this computer's {:.0} GB (weights, KV cache and state for {} tokens, scratch).",
                gb(p.full_budget as u64),
                gb(m),
                DEFAULT_MAX_CONTEXT
            ),
        );
        if measured {
            v.speed = catalog::speed("mlx", None, weights, m)
                .as_ref()
                .and_then(speed_note);
        }
        return v;
    }
    let budget = m / OFFER_DEN * OFFER_NUM;
    if let Ok(p) = memory_plan::plan(&request(budget), &sizes) {
        let pct = ((p.capacity as u64 * 100) / (p.layers * p.layer_experts).max(1) as u64).min(100)
            as u32;
        let mut v = verdict_of(
            State::RunsSsd,
            format!(
                "With a {:.0} GB memory budget (TACHYON_MEM_BUDGET) {pct}% of the routed experts stay in memory and the rest are read from the SSD on demand; {:.1} GB would hold them all.",
                gb(budget),
                gb(p.full_budget as u64)
            ),
        );
        v.resident_pct = Some(pct);
        if measured {
            v.speed = catalog::speed("mlx", Some(gb(budget)), weights, m)
                .as_ref()
                .and_then(speed_note);
        }
        return v;
    }
    let floor = plan_floor(&sizes, weights * 2);
    let all = memory_plan::plan(&request(budget_all.max(floor + 1)), &sizes)
        .map(|p| p.full_budget as u64)
        .unwrap_or(weights);
    let alone = format!(
        "Needs at least {:.1} GB even with the experts on the SSD, {:.1} GB to hold everything; this computer has {:.0} GB.",
        gb(floor),
        gb(all),
        gb(m)
    );
    let Some(mesh) = &mach.mesh else {
        return verdict_of(
            State::TooBig,
            format!("{alone} Mesh workers (Settings, Mesh) add their memory."),
        );
    };
    // A pipeline stage loads whole layers, never streamed experts, and each
    // stage also loads the embedding and LM head (`tachyon-mesh` `plan`).
    let stages = mesh.workers.len() as u64 + 1;
    let need = weights + (stages - 1) * s.other_bytes;
    let known: Option<u64> = mesh.workers.iter().copied().sum();
    match known {
        Some(workers) if mesh.head_offer + workers >= need => verdict_of(
            State::Mesh,
            format!(
                "Fits across this computer ({:.0} GB offered) and {} worker(s) ({:.0} GB offered): needs about {:.0} GB of layers. Each token crosses the network once per stage. {alone}",
                gb(mesh.head_offer),
                mesh.workers.len(),
                gb(workers),
                gb(need)
            ),
        ),
        Some(workers) => verdict_of(
            State::TooBig,
            format!(
                "{alone} Even with the mesh: this computer offers {:.0} GB and the workers {:.0} GB, the layers need about {:.0} GB.",
                gb(mesh.head_offer),
                gb(workers),
                gb(need)
            ),
        ),
        None => verdict_of(
            State::MeshPossible,
            format!(
                "{alone} The mesh workers do not say how much memory they offer; the layers need about {:.0} GB across them, {:.0} GB from the workers.",
                gb(need),
                gb(need.saturating_sub(mesh.head_offer))
            ),
        ),
    }
}

/// The cpu backend maps the checkpoint: what fits stays in the page cache,
/// the rest is read again on every token.
fn cpu(weights: u64, mach: &Machine, family: Architecture) -> Verdict {
    let m = mach.mem_total;
    let on_other = if mach.backend == "cpu" {
        String::new()
    } else {
        format!(
            " Set Backend to cpu in Settings: {} runs on the plain-Rust engine ({} now).",
            family.id(),
            mach.backend
        )
    };
    match catalog::fit("cpu", weights, m) {
        "fits" => verdict_of(
            State::Cpu,
            format!(
                "The {:.0} GB checkpoint fits in this computer's {:.0} GB: the cpu backend reads it from memory and the CPU sets the speed.{on_other}",
                gb(weights),
                gb(m)
            ),
        ),
        "budget" => verdict_of(
            State::CpuSlow,
            format!(
                "{:.0} GB of weights on {:.0} GB of memory: the cpu backend reads what does not fit from disk on every token, so the disk sets the speed.{on_other}",
                gb(weights),
                gb(m)
            ),
        ),
        _ => verdict_of(
            State::TooBig,
            format!(
                "{:.0} GB of weights; this computer has {:.0} GB.{on_other}",
                gb(weights),
                gb(m)
            ),
        ),
    }
}

/// ZAYA loads bf16 and quantizes at load, with no memory plan: the peak is
/// the checkpoint plus the same headroom `catalog::fit` leaves.
fn zaya(weights: u64, mach: &Machine) -> Verdict {
    let m = mach.mem_total;
    if mach.backend != "mlx" {
        return verdict_of(State::Unsupported, "ZAYA needs the mlx backend.");
    }
    if catalog::fit("mlx", weights, m) == "fits" {
        verdict_of(
            State::Runs,
            format!(
                "The {:.0} GB checkpoint loads whole into this computer's {:.0} GB; there is no memory plan to stream experts for it.",
                gb(weights),
                gb(m)
            ),
        )
    } else {
        verdict_of(
            State::TooBig,
            format!(
                "The {:.0} GB checkpoint loads whole and this computer has {:.0} GB.",
                gb(weights),
                gb(m)
            ),
        )
    }
}

/// A board row and where it stands.
#[derive(Serialize)]
pub struct Row {
    #[serde(flatten)]
    pub model: Model,
    pub verdict: Verdict,
}

pub fn row(model: Model, machine: &Machine) -> Row {
    Row {
        verdict: verdict(&model, machine),
        model,
    }
}

/// A model of the roadmap with the score that ranks it.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Ranked {
    pub key: String,
    pub name: String,
    /// The metric the score is of (a key of the board's metrics).
    pub metric: String,
    pub score: f64,
}

/// Models whose architecture tachyon does not serve, grouped by it: what
/// adding the architecture to the engine would unlock.
#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Roadmap {
    /// The `architectures` entry of the repos' `config.json`.
    pub arch: String,
    pub count: usize,
    /// Best first.
    pub models: Vec<Ranked>,
}

/// Metrics that rank a model, most comparable first: every source's rows of
/// the same metric compare; a model with none of the first is ranked by the
/// first of these it has.
const RANKING: &[&str] = &[
    "aa_intelligence",
    "arena_text",
    "gpqa_diamond",
    "swe_bench_verified",
    "aa_coding",
    "aa_agentic",
    "hle",
    "livebench",
];

fn ranked(m: &Model) -> Option<(usize, Ranked)> {
    let at = |i: usize| m.scores.get(RANKING[i]).map(|s| (i, RANKING[i], *s));
    let (i, metric, score) = (0..RANKING.len()).find_map(at).or_else(|| {
        m.scores
            .iter()
            .next()
            .map(|(k, s)| (RANKING.len(), k.as_str(), *s))
    })?;
    Some((
        i,
        Ranked {
            key: m.key.clone(),
            name: m.name.clone(),
            metric: metric.to_string(),
            score,
        },
    ))
}

/// Orders ranks best first: a metric earlier in [`RANKING`], then a higher
/// score.
fn best_first(a: &(usize, Ranked), b: &(usize, Ranked)) -> std::cmp::Ordering {
    a.0.cmp(&b.0).then(b.1.score.total_cmp(&a.1.score))
}

/// The unsupported rows by architecture, the one with most models first,
/// then the one with the best-ranked model.
pub fn roadmap(rows: &[Row]) -> Vec<Roadmap> {
    let mut groups: std::collections::BTreeMap<&str, Vec<(usize, Ranked)>> = Default::default();
    for r in rows
        .iter()
        .filter(|r| r.verdict.state == State::Unsupported)
    {
        let arch = r
            .model
            .weights
            .as_ref()
            .and_then(|w| w.archs.first())
            .map_or("none declared", String::as_str);
        if let Some(x) = ranked(&r.model) {
            groups.entry(arch).or_default().push(x);
        }
    }
    let mut out: Vec<(Roadmap, (usize, Ranked))> = groups
        .into_iter()
        .map(|(arch, mut models)| {
            models.sort_by(best_first);
            let best = models[0].clone();
            let group = Roadmap {
                arch: arch.to_string(),
                count: models.len(),
                models: models.into_iter().map(|(_, r)| r).collect(),
            };
            (group, best)
        })
        .collect();
    out.sort_by(|a, b| {
        b.0.count
            .cmp(&a.0.count)
            .then_with(|| best_first(&a.1, &b.1))
    });
    out.into_iter().map(|(g, _)| g).collect()
}

/// The board with a verdict for every row, as the Models page reads it.
#[derive(Serialize)]
pub struct View {
    pub at: u64,
    pub sources: Vec<Source>,
    pub metrics: Vec<Metric>,
    pub machine: Machine,
    pub models: Vec<Row>,
    pub roadmap: Vec<Roadmap>,
}

pub fn view(board: Board, machine: Machine) -> View {
    let models: Vec<Row> = board
        .models
        .into_iter()
        .map(|model| row(model, &machine))
        .collect();
    View {
        at: board.at,
        sources: board.sources,
        metrics: board.metrics,
        roadmap: roadmap(&models),
        machine,
        models,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf::Mlx4;

    const G: u64 = 1_000_000_000;

    /// Qwen4-35B-A3B's `text_config`, the fields the planner reads.
    fn qwen4_config() -> serde_json::Value {
        let layers: Vec<_> = (0..40)
            .map(|i| {
                if i % 4 == 3 {
                    "full_attention"
                } else {
                    "linear_attention"
                }
            })
            .collect();
        serde_json::json!({
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {
                "hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16,
                "num_key_value_heads": 2, "head_dim": 256, "num_experts": 256,
                "num_experts_per_tok": 8, "moe_intermediate_size": 512,
                "layer_types": layers, "linear_num_key_heads": 16,
                "linear_num_value_heads": 32, "linear_key_head_dim": 128,
                "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
                "ple_layer_ids": [2], "ngram_size": 3, "ple_conv_kernel_size": 4,
                "ple_embed_dim": 2048, "ngram_vocab_size_base": 10_000_000,
                "vocab_size": 248320, "tie_word_embeddings": false
            }
        })
    }

    fn weights(arch: &str) -> Weights {
        Weights {
            public: true,
            archs: vec![arch.into()],
            params: Some(56_823_261_808),
            bytes: Some(113_646_523_616),
            quants_checked: true,
            ..Default::default()
        }
    }

    /// The Qwen4-35B-A3B row as the board holds it, with the 4-bit MLX repo's
    /// exact size.
    fn qwen4_row() -> Model {
        let mut w = weights("Qwen4MoeForConditionalGeneration");
        w.mlx4 = Some(Mlx4 {
            repo: "mlx-community/Qwen4-35B-A3B-4bit".into(),
            bytes: 32_168_263_059,
        });
        w.sizing = sizing_from_config(&qwen4_config());
        Model {
            hf: Some("Qwen/Qwen4-35B-A3B".into()),
            weights: Some(w),
            ..Default::default()
        }
    }

    fn mac(mem: u64, backend: &str) -> Machine {
        Machine {
            mem_total: mem,
            disk_free: Some(500 * G),
            backend: backend.into(),
            mesh: None,
            workers: 0,
        }
    }

    fn state(m: &Model, mach: &Machine) -> State {
        verdict(m, mach).state
    }

    #[test]
    fn the_config_gives_the_planners_numbers() {
        let s = sizing_from_config(&qwen4_config()).unwrap();
        assert_eq!(s.record_expert, 3 * 524_288 + 6 * 32_768);
        assert_eq!(s.kv_bytes_per_token, 20_480);
        assert_eq!(
            s.state_bytes,
            30 * (32 * 128 * 128 * 4 + 3 * 8192 * 2) + 3 * 3 * 2048 * 4
        );
        // The tables the engine keeps out of device memory: about 11.5 GB.
        assert!(
            (11_000_000_000..12_000_000_000).contains(&s.ple_bytes),
            "{}",
            s.ple_bytes
        );
        let sizes = s.plan_sizes(32_168_263_059);
        assert_eq!(sizes.record_layer, 3 * 524_288);
        assert_eq!(sizes.total_side, 40 * 256 * 6 * 32_768);
        // The checkpoint less the experts and the mapped tables.
        assert!(
            (2_000_000_000..3_000_000_000).contains(&sizes.dense),
            "{}",
            sizes.dense
        );
        assert!(sizing_from_config(&serde_json::json!({"hidden_size": 1})).is_none());
    }

    #[test]
    fn qwen4_runs_in_memory_streams_from_ssd_or_is_too_big() {
        let m = qwen4_row();
        let v = verdict(&m, &mac(51_500_000_000, "mlx"));
        assert_eq!(v.state, State::Runs, "{}", v.tip);
        assert_eq!(v.family, Some("qwen4"));
        assert!(
            v.speed.as_deref().is_some_and(|s| s.contains("tok/s")),
            "{:?}",
            v.speed
        );
        // Below the resident plan, above the floor: experts come from the SSD.
        let v = verdict(&m, &mac(16 * G, "mlx"));
        assert_eq!(v.state, State::RunsSsd, "{}", v.tip);
        let pct = v.resident_pct.unwrap();
        assert!((1..100).contains(&pct), "{pct}");
        // Not even one layer's union plus the state fits.
        assert_eq!(state(&m, &mac(6 * G, "mlx")), State::TooBig);
        // The file is 32.2 GB but the plan counts about 25 GB: a 36 GB Mac
        // runs it in memory, where the file size plus 8 GB headroom said no.
        assert_eq!(state(&m, &mac(36 * G, "mlx")), State::Runs);
        assert_eq!(catalog::fit("mlx", 32_168_263_059, 36 * G), "budget");
    }

    #[test]
    fn near_misses_are_not_served() {
        for arch in [
            "DeepseekV41ForCausalLM",
            "Qwen3_5MoeForConditionalGeneration",
            "Qwen4ExpForConditionalGeneration",
        ] {
            let m = Model {
                weights: Some(weights(arch)),
                ..Default::default()
            };
            let v = verdict(&m, &mac(512 * G, "mlx"));
            assert_eq!(v.state, State::Unsupported, "{arch}");
            assert!(v.tip.contains(arch), "{}", v.tip);
            assert_eq!(v.family, None);
        }
    }

    #[test]
    fn qwen35_needs_the_cpu_backend_and_a_4bit_mlx_repo() {
        let mut w = weights("Qwen3_5ForConditionalGeneration");
        w.params = Some(27_000_000_000);
        let none = Model {
            weights: Some(w.clone()),
            ..Default::default()
        };
        assert_eq!(state(&none, &mac(64 * G, "cpu")), State::NoWeights);
        w.mlx4 = Some(Mlx4 {
            repo: "mlx-community/Qwen3.5-27B-4bit".into(),
            bytes: 15_500_000_000,
        });
        let m = Model {
            weights: Some(w),
            ..Default::default()
        };
        let v = verdict(&m, &mac(64 * G, "mlx"));
        assert_eq!(v.state, State::Cpu, "{}", v.tip);
        assert!(v.tip.contains("Set Backend to cpu"), "{}", v.tip);
        assert_eq!(state(&m, &mac(16 * G, "cpu")), State::CpuSlow);
        assert_eq!(state(&m, &mac(4 * G, "cpu")), State::TooBig);
        assert!(verdict(&m, &mac(64 * G, "cpu")).speed.is_none());
    }

    #[test]
    fn a_repo_that_cannot_be_read_is_unknown_not_too_big() {
        let private = Model {
            weights: Some(Weights::default()),
            ..Default::default()
        };
        assert_eq!(state(&private, &mac(64 * G, "mlx")), State::Unknown);
        let nameless = Model::default();
        assert_eq!(state(&nameless, &mac(64 * G, "mlx")), State::Unknown);
        let named = Model {
            params_b: Some(120.0),
            ..Default::default()
        };
        let v = verdict(&named, &mac(64 * G, "mlx"));
        assert_eq!(v.state, State::Unknown);
        assert_eq!(v.size_gb, Some(67.5));
    }

    #[test]
    fn the_download_may_not_fit_the_disk() {
        let m = qwen4_row();
        let mut mach = mac(51_500_000_000, "mlx");
        mach.disk_free = Some(25 * G);
        let v = verdict(&m, &mach);
        assert_eq!(v.state, State::Runs);
        assert_eq!(v.disk, Some(false));
        assert!(v.disk_need_gb.unwrap() > 33.0, "{v:?}");
        mach.disk_free = Some(200 * G);
        assert_eq!(verdict(&m, &mach).disk, Some(true));
        mach.disk_free = None;
        assert_eq!(verdict(&m, &mach).disk, None);
    }

    #[test]
    fn mesh_workers_add_their_offers() {
        let m = qwen4_row();
        let mut mach = mac(6 * G, "mlx");
        mach.mesh = Some(Mesh {
            head_offer: 4_500_000_000,
            workers: vec![Some(20 * G), Some(10 * G)],
        });
        let v = verdict(&m, &mach);
        assert_eq!(v.state, State::Mesh, "{}", v.tip);
        // Not enough between them.
        mach.mesh.as_mut().unwrap().workers = vec![Some(10 * G)];
        assert_eq!(state(&m, &mach), State::TooBig);
        // A worker that does not say how much it offers.
        mach.mesh.as_mut().unwrap().workers = vec![None];
        assert_eq!(state(&m, &mach), State::MeshPossible);
        mach.mesh = None;
        assert_eq!(state(&m, &mach), State::TooBig);
    }

    #[test]
    fn the_phone_hint_is_for_small_models_only() {
        assert_eq!(phone_min(4_500_000_000), Some(13.7));
        assert_eq!(phone_min(32_000_000_000), None);
    }

    #[test]
    fn a_served_row_is_judged_by_its_estimate_until_its_quants_are_looked_up() {
        let mut m = qwen4_row();
        let w = m.weights.as_mut().unwrap();
        w.mlx4 = None;
        w.quants_checked = false;
        let mach = mac(51_500_000_000, "mlx");
        let v = verdict(&m, &mach);
        assert_eq!(v.state, State::Runs, "{}", v.tip);
        assert!(v.quants_pending);
        assert_eq!(v.size_gb, Some(32.0));
        // The lookup's answer: the real size, nothing pending.
        let v = verdict(&qwen4_row(), &mach);
        assert!(!v.quants_pending);
        assert_eq!(v.size_gb, Some(32.2));
        // Looked up, and none exists.
        let mut none = qwen4_row();
        none.weights.as_mut().unwrap().mlx4 = None;
        assert_eq!(state(&none, &mach), State::NoWeights);
    }

    #[test]
    fn the_phone_hint_counts_the_gguf_that_was_found() {
        let mut w = weights("Qwen3_5ForConditionalGeneration");
        w.params = Some(9_000_000_000);
        w.mlx4 = Some(Mlx4 {
            repo: "mlx-community/Qwen3.5-9B-MLX-4bit".into(),
            bytes: 5_400_000_000,
        });
        let mut m = Model {
            weights: Some(w),
            ..Default::default()
        };
        let mach = mac(64 * G, "cpu");
        assert_eq!(verdict(&m, &mach).phone_min_gb, Some(16.3));
        m.weights.as_mut().unwrap().gguf4 = Some(crate::hf::Gguf4 {
            repo: "Qwen/Qwen3.5-9B-GGUF".into(),
            file: "Qwen3.5-9B-Q4_0.gguf".into(),
            quant: "Q4_0".into(),
            bytes: 4_800_000_000,
        });
        assert_eq!(verdict(&m, &mach).phone_min_gb, Some(14.6));
    }

    #[test]
    fn the_roadmap_groups_unsupported_rows_by_architecture() {
        let mach = mac(64 * G, "mlx");
        let of = |name: &str, arch: &str, scores: &[(&str, f64)]| {
            row(
                Model {
                    key: name.into(),
                    name: name.into(),
                    weights: Some(weights(arch)),
                    scores: scores.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
                    ..Default::default()
                },
                &mach,
            )
        };
        let rows = vec![
            of(
                "GLM-5.3",
                "GlmMoeDsaForCausalLM",
                &[("aa_intelligence", 49.0)],
            ),
            of("Kimi-K3", "KimiK3ForCausalLM", &[("aa_intelligence", 57.0)]),
            of(
                "DeepSeek-V4.1",
                "DeepseekV41ForCausalLM",
                &[("aa_intelligence", 55.0)],
            ),
            of(
                "GLM-5.4",
                "GlmMoeDsaForCausalLM",
                &[("aa_intelligence", 52.0)],
            ),
            of(
                "DeepSeek-V4.1-Flash",
                "DeepseekV41ForCausalLM",
                &[("aa_intelligence", 40.0)],
            ),
            // Ranked by Arena alone, which counts after any AA score.
            of(
                "DeepSeek-V4.1-Arena",
                "DeepseekV41ForCausalLM",
                &[("arena_text", 1500.0)],
            ),
            of(
                "MiniMax-M3",
                "MiniMaxM3ForCausalLM",
                &[("aa_intelligence", 30.0)],
            ),
            // Served: not on the roadmap.
            row(qwen4_row(), &mach),
        ];
        let map = roadmap(&rows);
        fn names(g: &Roadmap) -> Vec<&str> {
            g.models.iter().map(|m| m.name.as_str()).collect()
        }
        // Three DeepSeek models, two GLM, then one each by their best score.
        assert_eq!(
            map.iter()
                .map(|g| (g.arch.as_str(), g.count))
                .collect::<Vec<_>>(),
            [
                ("DeepseekV41ForCausalLM", 3),
                ("GlmMoeDsaForCausalLM", 2),
                ("KimiK3ForCausalLM", 1),
                ("MiniMaxM3ForCausalLM", 1),
            ]
        );
        assert_eq!(
            names(&map[0]),
            [
                "DeepSeek-V4.1",
                "DeepSeek-V4.1-Flash",
                "DeepSeek-V4.1-Arena"
            ]
        );
        assert_eq!(names(&map[1]), ["GLM-5.4", "GLM-5.3"]);
        assert_eq!(map[0].models[0].metric, "aa_intelligence");
        assert!(roadmap(&[row(qwen4_row(), &mach)]).is_empty());
    }
}
