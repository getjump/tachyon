//! Speculative-decode policy: proposals, acceptance and auto-disable.
//!
//! This module is a pure decision layer over token ids and counters. It never
//! calls the model, never allocates MLX arrays, and has no clock: the decode
//! loop feeds it history and verification outcomes, and it answers with a
//! draft or an enable/disable decision.
//!
//! The measured policy:
//!
//! - n-gram lookup is free (no extra weights) and the default for agent
//!   traffic: 1.62× on coding, 1.11× on chat.
//! - MTP γ=1 is the dense-model draft head: 1.57× at 88% acceptance, but only
//!   1.04× on MoE. Depth 2 loses (0.89×), so γ is a knob, not a tree.
//! - A separate draft model only pays for large dense targets (≥27B).
//! - Everything auto-disables at batch > 1, on MoE, when acceptance falls
//!   below 55%, or when the baseline is already fast (≥60 tok/s).
//!
//! The pieces are independent: [`NgramProposer`] proposes, [`MtpDraft`]
//! verifies one γ=1 draft, [`SpecStats`] estimates acceptance over a sliding
//! window, and [`SpecPolicy`] selects a mode and gates it at run time.

use std::collections::VecDeque;
use std::fmt;

use tachyon_core::Error;

/// Token ids are `u32` everywhere in the engine (see [`crate::worker`]).
pub type TokenId = u32;

/// Default n-gram key length: 3 tokens is the knee for prompt lookup.
pub const DEFAULT_NGRAM_ORDER: usize = 3;

/// Default number of drafted tokens per step (K=4 in the research).
pub const DEFAULT_MAX_DRAFT: usize = 4;

/// Default sliding-window length in decode steps.
pub const DEFAULT_WINDOW_STEPS: usize = 64;

/// Steps required before acceptance telemetry can disable spec decode. Four
/// steps is the smallest window that sees a warm-up miss and a hit.
pub const DEFAULT_MIN_STEPS: usize = 4;

/// Acceptance floor. Below 55% speculative decode costs more than it saves.
pub const MIN_ACCEPTANCE: f64 = 0.55;

/// Spec decode is a single-stream optimization on Metal; batching already
/// hides the verification cost and the research shows ~0 gain at B>1. The
/// default of [`SpecBackend::Metal`]; see [`SpecBackend::default_max_batch`].
pub const DEFAULT_MAX_BATCH: usize = 1;

/// Above this baseline there is nothing left to win (measured break-even).
pub const DEFAULT_MIN_BASELINE_TOK_PER_S: f64 = 60.0;

/// Draft models only pay for large dense targets (27B + 0.8B measured 1.19×).
pub const DEFAULT_DRAFT_MIN_TARGET_B: f64 = 27.0;

/// MTP depth that wins on Metal: γ=1. Depth 2 measured 0.89×. The default of
/// [`SpecBackend::Metal`]; see [`SpecBackend::default_mtp_gamma`].
pub const DEFAULT_MTP_GAMMA: u8 = 1;

/// The array backend spec decode runs on. Verification cost per drafted row
/// differs by backend, so the depth and batch defaults do too.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecBackend {
    /// MLX on Apple GPUs with the fused decode kernels.
    Metal,
    /// MLX (or another array library) on NVIDIA GPUs.
    Cuda,
    /// Host only.
    Cpu,
}

impl SpecBackend {
    /// `metal`, `cuda` or `cpu`, case-insensitive.
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "metal" | "mps" => Some(Self::Metal),
            "cuda" | "gpu" => Some(Self::Cuda),
            "cpu" => Some(Self::Cpu),
            _ => None,
        }
    }

    /// MTP drafts per round.
    ///
    /// Metal: 1, measured (1.03x at 84% acceptance; a deeper draft is
    /// verified one position at a time on the fused path, 0.40-0.86x).
    /// CUDA: 2, provisional. The chained head's conditional acceptance
    /// measured 0.80 / 0.42 / 0.18 / 0.10 by position (Qwen4-35B-A3B, four
    /// prompts), so a third draft adds 0.06 tokens a round; the second pays
    /// when one more verified row plus one draft step cost under 23% of a
    /// decode step, as on the op path (m(K) = 1 + 0.11 (K - 1), draft 0.09
    /// on Metal). Re-measure with `qwen4_spec_k` on the box. CPU: 1,
    /// unmeasured.
    pub const fn default_mtp_gamma(self) -> u8 {
        match self {
            Self::Metal | Self::Cpu => DEFAULT_MTP_GAMMA,
            Self::Cuda => 2,
        }
    }

    /// Concurrent sequences that may still speculate.
    ///
    /// Metal: 1, measured. CUDA: 4, provisional: at small batch the decode
    /// step stays bandwidth-bound and verification rows are nearly free.
    /// CPU: 1.
    pub const fn default_max_batch(self) -> usize {
        match self {
            Self::Metal | Self::Cpu => DEFAULT_MAX_BATCH,
            Self::Cuda => 4,
        }
    }
}

/// Configuration for every policy in this module.
///
/// Defaults are the measured configuration; callers may override individual
/// fields and then [`SpecConfig::validate`] (or any constructor that takes a
/// config) rejects combinations the engine cannot honor.
#[derive(Clone, Debug, PartialEq)]
pub struct SpecConfig {
    /// Length of the n-gram key, in tokens.
    pub ngram_order: usize,
    /// Hard cap on drafted tokens per step.
    pub max_draft: usize,
    /// Sliding-window length, in decode steps, for the acceptance estimate.
    pub window_steps: usize,
    /// Decode steps before acceptance telemetry may disable spec decode.
    pub min_steps: usize,
    /// Disable when the windowed acceptance rate drops below this.
    pub min_acceptance: f64,
    /// Maximum concurrent sequences that may use spec decode.
    pub max_batch: usize,
    /// Disable spec decode on mixture-of-experts models (1.04× gain).
    pub disable_on_moe: bool,
    /// Disable when the plain baseline already reaches this rate.
    pub min_baseline_tok_per_s: f64,
    /// Minimum dense target size for a separate draft model.
    pub draft_min_target_b: f64,
    /// MTP lookahead depth. γ=1 is the only measured win.
    pub mtp_gamma: u8,
}

impl Default for SpecConfig {
    fn default() -> Self {
        Self {
            ngram_order: DEFAULT_NGRAM_ORDER,
            max_draft: DEFAULT_MAX_DRAFT,
            window_steps: DEFAULT_WINDOW_STEPS,
            min_steps: DEFAULT_MIN_STEPS,
            min_acceptance: MIN_ACCEPTANCE,
            max_batch: DEFAULT_MAX_BATCH,
            disable_on_moe: true,
            min_baseline_tok_per_s: DEFAULT_MIN_BASELINE_TOK_PER_S,
            draft_min_target_b: DEFAULT_DRAFT_MIN_TARGET_B,
            mtp_gamma: DEFAULT_MTP_GAMMA,
        }
    }
}

impl SpecConfig {
    /// The defaults of `backend`, then the environment overrides
    /// (`TACHYON_MTP_GAMMA`, `TACHYON_SPEC_MAX_BATCH`).
    pub fn for_backend(backend: SpecBackend) -> Self {
        Self::for_backend_with(backend, |key| std::env::var(key).ok())
    }

    /// [`Self::for_backend`] with the environment passed in. Unparsable or
    /// zero values are ignored.
    pub fn for_backend_with(backend: SpecBackend, env: impl Fn(&str) -> Option<String>) -> Self {
        let mut config = Self {
            mtp_gamma: backend.default_mtp_gamma(),
            max_batch: backend.default_max_batch(),
            ..Self::default()
        };
        let read = |key: &str| {
            env(key)
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&v| v > 0)
        };
        if let Some(gamma) = read("TACHYON_MTP_GAMMA") {
            config.mtp_gamma = gamma.min(u8::MAX as usize) as u8;
        }
        if let Some(batch) = read("TACHYON_SPEC_MAX_BATCH") {
            config.max_batch = batch;
        }
        config
    }

    /// Reject a configuration the policy cannot interpret.
    ///
    /// Every bound here is structural (zero sizes, out-of-range rates), not a
    /// performance opinion: the measured defaults are legal values.
    pub fn validate(&self) -> Result<(), Error> {
        if self.ngram_order == 0 {
            return Err(Error::InvalidConfig("spec: ngram_order = 0".into()));
        }
        if self.max_draft == 0 {
            return Err(Error::InvalidConfig("spec: max_draft = 0".into()));
        }
        if self.window_steps == 0 {
            return Err(Error::InvalidConfig("spec: window_steps = 0".into()));
        }
        if self.min_steps == 0 || self.min_steps > self.window_steps {
            return Err(Error::InvalidConfig(format!(
                "spec: min_steps = {} outside 1..={}",
                self.min_steps, self.window_steps
            )));
        }
        if !(0.0..=1.0).contains(&self.min_acceptance) {
            return Err(Error::InvalidConfig(format!(
                "spec: min_acceptance = {} outside 0..=1",
                self.min_acceptance
            )));
        }
        if self.max_batch == 0 {
            return Err(Error::InvalidConfig("spec: max_batch = 0".into()));
        }
        if !self.min_baseline_tok_per_s.is_finite() || self.min_baseline_tok_per_s < 0.0 {
            return Err(Error::InvalidConfig(format!(
                "spec: min_baseline_tok_per_s = {} is not a finite rate",
                self.min_baseline_tok_per_s
            )));
        }
        if !self.draft_min_target_b.is_finite() || self.draft_min_target_b <= 0.0 {
            return Err(Error::InvalidConfig(format!(
                "spec: draft_min_target_b = {} is not a positive size",
                self.draft_min_target_b
            )));
        }
        if self.mtp_gamma == 0 {
            return Err(Error::InvalidConfig("spec: mtp_gamma = 0".into()));
        }
        Ok(())
    }

    /// The proposer implied by `ngram_order` / `max_draft`.
    pub fn proposer(&self) -> Result<NgramProposer, Error> {
        NgramProposer::new(self.ngram_order, self.max_draft)
    }
}

/// Which speculative mechanism is selected for a workload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecMode {
    /// No speculation; the baseline decode loop runs unmodified.
    Off,
    /// Prompt/history n-gram lookup. Free RAM, no weights.
    Ngram,
    /// Multi-token-prediction head at depth `gamma`.
    Mtp { gamma: u8 },
    /// A separate draft model verifies against the target.
    DraftModel,
}

impl SpecMode {
    /// `true` when the mode drafts nothing.
    pub const fn is_off(self) -> bool {
        matches!(self, SpecMode::Off)
    }

    /// Short stable name for logs and metrics.
    pub const fn name(self) -> &'static str {
        match self {
            SpecMode::Off => "off",
            SpecMode::Ngram => "ngram",
            SpecMode::Mtp { .. } => "mtp",
            SpecMode::DraftModel => "draft",
        }
    }
}

/// What the traffic looks like. Agent traffic repeats prompts and tool output,
/// which is exactly what n-gram lookup exploits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkloadClass {
    /// Coding agents, tool loops, structured output.
    Agent,
    /// Free-form conversation.
    Chat,
}

/// Per-request shape needed by the policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkloadProfile {
    pub class: WorkloadClass,
    /// Concurrent sequences served in the same batch.
    pub batch: usize,
}

impl Default for WorkloadProfile {
    fn default() -> Self {
        Self {
            class: WorkloadClass::Agent,
            batch: 1,
        }
    }
}

/// What the target model offers. This is metadata, never a model handle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelProfile {
    pub is_moe: bool,
    /// Target size in billions of parameters.
    pub target_params_b: f64,
    pub has_mtp_head: bool,
    pub has_draft_model: bool,
}

impl ModelProfile {
    /// A dense target with no optional heads.
    pub const fn dense(target_params_b: f64) -> Self {
        Self {
            is_moe: false,
            target_params_b,
            has_mtp_head: false,
            has_draft_model: false,
        }
    }

    /// A mixture-of-experts target with no optional heads.
    pub const fn moe(target_params_b: f64) -> Self {
        Self {
            is_moe: true,
            target_params_b,
            has_mtp_head: false,
            has_draft_model: false,
        }
    }
}

/// One verification step's accounting: how many tokens were drafted and how
/// many the target accepted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepOutcome {
    pub proposed: u32,
    pub accepted: u32,
}

impl StepOutcome {
    /// Build an outcome, rejecting `accepted > proposed`.
    pub fn new(proposed: u32, accepted: u32) -> Result<Self, Error> {
        if accepted > proposed {
            return Err(Error::InvalidConfig(format!(
                "spec: accepted {accepted} of {proposed} drafted tokens"
            )));
        }
        Ok(Self { proposed, accepted })
    }

    /// Tokens the target rejected (the first mismatch plus the rest of the
    /// draft the verifier never had to look at).
    pub const fn rejected(self) -> u32 {
        self.proposed - self.accepted
    }
}

/// Acceptance-rate estimator over a sliding window of decode steps.
///
/// α is token-weighted: accepted draft tokens over proposed draft tokens in
/// the window. Steps that drafted nothing contribute to [`SpecStats::steps`]
/// (so the warm-up gate can count them) but not to α.
#[derive(Clone, Debug, PartialEq)]
pub struct SpecStats {
    window: VecDeque<StepOutcome>,
    capacity: usize,
    steps: u64,
    total_proposed: u64,
    total_accepted: u64,
}

impl Default for SpecStats {
    fn default() -> Self {
        Self::new(DEFAULT_WINDOW_STEPS).expect("DEFAULT_WINDOW_STEPS is non-zero")
    }
}

impl SpecStats {
    /// Empty stats with a fixed window length.
    pub fn new(window_steps: usize) -> Result<Self, Error> {
        if window_steps == 0 {
            return Err(Error::InvalidConfig("spec: window_steps = 0".into()));
        }
        Ok(Self {
            window: VecDeque::with_capacity(window_steps),
            capacity: window_steps,
            steps: 0,
            total_proposed: 0,
            total_accepted: 0,
        })
    }

    /// Record one step, evicting the oldest step once the window is full.
    pub fn record(&mut self, outcome: StepOutcome) {
        if self.window.len() == self.capacity {
            self.window.pop_front();
        }
        self.window.push_back(outcome);
        self.steps += 1;
        self.total_proposed += u64::from(outcome.proposed);
        self.total_accepted += u64::from(outcome.accepted);
    }

    /// [`Self::record`] with the invariants checked first.
    pub fn record_step(&mut self, proposed: u32, accepted: u32) -> Result<(), Error> {
        self.record(StepOutcome::new(proposed, accepted)?);
        Ok(())
    }

    /// Total steps seen, including steps with an empty draft.
    pub const fn steps(&self) -> u64 {
        self.steps
    }

    /// Window length actually populated (≤ the configured capacity).
    pub fn window_steps(&self) -> usize {
        self.window.len()
    }

    /// Configured window capacity.
    pub const fn window_capacity(&self) -> usize {
        self.capacity
    }

    /// Drafted tokens across the whole run.
    pub const fn total_proposed(&self) -> u64 {
        self.total_proposed
    }

    /// Accepted tokens across the whole run.
    pub const fn total_accepted(&self) -> u64 {
        self.total_accepted
    }

    /// Rejected tokens across the whole run.
    pub const fn total_rejected(&self) -> u64 {
        self.total_proposed - self.total_accepted
    }

    /// Drafted tokens inside the window.
    pub fn window_proposed(&self) -> u64 {
        self.window.iter().map(|s| u64::from(s.proposed)).sum()
    }

    /// Accepted tokens inside the window.
    pub fn window_accepted(&self) -> u64 {
        self.window.iter().map(|s| u64::from(s.accepted)).sum()
    }

    /// Windowed α, or `None` until at least one token has been drafted.
    pub fn acceptance(&self) -> Option<f64> {
        let proposed = self.window_proposed();
        if proposed == 0 {
            return None;
        }
        Some(self.window_accepted() as f64 / proposed as f64)
    }

    /// Lifetime α, or `None` if nothing has been drafted yet.
    pub fn overall_acceptance(&self) -> Option<f64> {
        if self.total_proposed == 0 {
            return None;
        }
        Some(self.total_accepted as f64 / self.total_proposed as f64)
    }

    /// Steps in the window, oldest first.
    pub fn outcomes(&self) -> impl Iterator<Item = StepOutcome> + '_ {
        self.window.iter().copied()
    }
}

/// Why the policy said stop. Ordered by the precedence [`SpecPolicy::decide`]
/// applies, so a reported reason is stable when several conditions hold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DisableReason {
    /// The selected mode is already `Off` (batch/MoE at selection time).
    Off,
    /// More concurrent sequences than spec decode can serve.
    BatchTooLarge { batch: usize, max_batch: usize },
    /// The baseline is already at or above the break-even rate.
    FastBaseline { tok_per_s: f64, min_tok_per_s: f64 },
    /// Windowed acceptance fell below the floor.
    LowAcceptance { alpha: f64, min_acceptance: f64 },
}

impl fmt::Display for DisableReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DisableReason::Off => write!(f, "spec off"),
            DisableReason::BatchTooLarge { batch, max_batch } => {
                write!(f, "batch {batch} > max {max_batch}")
            }
            DisableReason::FastBaseline {
                tok_per_s,
                min_tok_per_s,
            } => write!(f, "baseline {tok_per_s:.1} >= {min_tok_per_s:.1} tok/s"),
            DisableReason::LowAcceptance {
                alpha,
                min_acceptance,
            } => write!(f, "acceptance {alpha:.3} < {min_acceptance:.3}"),
        }
    }
}

/// Runtime gate result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SpecDecision {
    /// Keep drafting.
    Continue,
    /// Stop drafting, with the first condition that fired.
    Disable(DisableReason),
}

impl SpecDecision {
    /// `true` for [`SpecDecision::Continue`].
    pub const fn is_continue(self) -> bool {
        matches!(self, SpecDecision::Continue)
    }
}

/// Selected mode plus the config that produced it.
#[derive(Clone, Debug, PartialEq)]
pub struct SpecPolicy {
    pub config: SpecConfig,
    pub mode: SpecMode,
}

impl SpecPolicy {
    /// Pick a mode from the workload and model shape.
    ///
    /// Selection is static: batch and MoE are properties of the deployment,
    /// while acceptance is a run-time signal handled by [`Self::decide`].
    /// Order: agent traffic prefers free n-gram lookup; otherwise an MTP head
    /// wins; then a draft model if the target is large enough; n-gram is the
    /// fallback because it needs no weights.
    pub fn select(
        config: SpecConfig,
        workload: &WorkloadProfile,
        model: &ModelProfile,
    ) -> Result<Self, Error> {
        config.validate()?;
        let eligible =
            workload.batch <= config.max_batch && !(model.is_moe && config.disable_on_moe);
        let mode = if !eligible {
            SpecMode::Off
        } else if workload.class == WorkloadClass::Agent {
            SpecMode::Ngram
        } else if model.has_mtp_head {
            SpecMode::Mtp {
                gamma: config.mtp_gamma,
            }
        } else if model.has_draft_model && model.target_params_b >= config.draft_min_target_b {
            SpecMode::DraftModel
        } else {
            SpecMode::Ngram
        };
        Ok(Self { config, mode })
    }

    /// Gate the selected mode against the current batch, baseline and stats.
    ///
    /// Precedence: static off, batch, baseline, then acceptance. Acceptance is
    /// ignored until `min_steps` steps have been recorded, so a cold window
    /// cannot disable spec decode before it has seen a draft.
    pub fn decide(
        &self,
        stats: &SpecStats,
        workload: &WorkloadProfile,
        baseline_tok_per_s: Option<f64>,
    ) -> SpecDecision {
        if self.mode.is_off() {
            return SpecDecision::Disable(DisableReason::Off);
        }
        if workload.batch > self.config.max_batch {
            return SpecDecision::Disable(DisableReason::BatchTooLarge {
                batch: workload.batch,
                max_batch: self.config.max_batch,
            });
        }
        if let Some(tok_per_s) = baseline_tok_per_s {
            if tok_per_s >= self.config.min_baseline_tok_per_s {
                return SpecDecision::Disable(DisableReason::FastBaseline {
                    tok_per_s,
                    min_tok_per_s: self.config.min_baseline_tok_per_s,
                });
            }
        }
        if stats.steps() >= self.config.min_steps as u64 {
            if let Some(alpha) = stats.acceptance() {
                if alpha < self.config.min_acceptance {
                    return SpecDecision::Disable(DisableReason::LowAcceptance {
                        alpha,
                        min_acceptance: self.config.min_acceptance,
                    });
                }
            }
        }
        SpecDecision::Continue
    }

    /// The n-gram proposer for this policy's config.
    pub fn proposer(&self) -> Result<NgramProposer, Error> {
        self.config.proposer()
    }
}

/// Prompt/history n-gram proposer.
///
/// Takes the last `order` tokens as a key, finds the most recent earlier
/// occurrence of that key in the history, and returns the tokens that followed
/// it, capped at `max_draft`. If the key has never occurred earlier the draft
/// is empty, which costs one verification pass at most and never changes
/// output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramProposer {
    order: usize,
    max_draft: usize,
}

impl NgramProposer {
    /// Build a proposer. Both sizes must be non-zero.
    pub fn new(order: usize, max_draft: usize) -> Result<Self, Error> {
        if order == 0 {
            return Err(Error::InvalidConfig("spec: ngram order = 0".into()));
        }
        if max_draft == 0 {
            return Err(Error::InvalidConfig("spec: max_draft = 0".into()));
        }
        Ok(Self { order, max_draft })
    }

    /// Build from a validated policy config.
    pub fn from_config(config: &SpecConfig) -> Result<Self, Error> {
        config.validate()?;
        Self::new(config.ngram_order, config.max_draft)
    }

    /// Key length in tokens.
    pub const fn order(&self) -> usize {
        self.order
    }

    /// Draft cap in tokens.
    pub const fn max_draft(&self) -> usize {
        self.max_draft
    }

    /// Propose into a caller-owned buffer (cleared first), so the decode loop
    /// can reuse one allocation per step.
    pub fn propose_into(&self, history: &[TokenId], out: &mut Vec<TokenId>) {
        out.clear();
        if history.len() < self.order + 1 {
            return;
        }
        let suffix_start = history.len() - self.order;
        let key = &history[suffix_start..];
        for start in (0..suffix_start).rev() {
            if history[start..start + self.order] == *key {
                let from = start + self.order;
                let take = (history.len() - from).min(self.max_draft);
                out.extend_from_slice(&history[from..from + take]);
                return;
            }
        }
    }

    /// Convenience wrapper allocating a fresh draft.
    pub fn propose(&self, history: &[TokenId]) -> Vec<TokenId> {
        let mut out = Vec::new();
        self.propose_into(history, &mut out);
        out
    }
}

/// One γ=1 MTP draft and the target's greedy choice for that position.
///
/// Verification is greedy token equality: no sampling, no RNG, no logits.
/// Sampling-based verification is a later concern; γ=1 needs only this.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpDraft {
    pub draft: TokenId,
    pub target_greedy: TokenId,
}

impl MtpDraft {
    pub const fn new(draft: TokenId, target_greedy: TokenId) -> Self {
        Self {
            draft,
            target_greedy,
        }
    }

    /// The single drafted token is accepted iff it matches the target.
    pub const fn accepted(&self) -> bool {
        self.draft == self.target_greedy
    }

    /// Accounting for one γ=1 step: always one proposed token.
    pub const fn outcome(&self) -> StepOutcome {
        StepOutcome {
            proposed: 1,
            accepted: self.accepted() as u32,
        }
    }
}

/// Accepted drafts under greedy verification: the length of the prefix of
/// `drafts` equal to the target's greedy tokens at the same positions.
pub fn prefix_accept(drafts: &[TokenId], greedy: &[TokenId]) -> usize {
    drafts
        .iter()
        .zip(greedy)
        .take_while(|(draft, target)| draft == target)
        .count()
}

/// Acceptance per draft position, for multi-token rounds.
///
/// Position `j` is reached when drafts `0..j` were all accepted; its rate is
/// conditional on that. Counts decay by `decay` per round so the estimate
/// follows the text the model is producing.
#[derive(Clone, Debug, PartialEq)]
pub struct PositionStats {
    reached: Vec<f64>,
    accepted: Vec<f64>,
    decay: f64,
    rounds: u64,
    emitted: u64,
    drafted: u64,
}

impl Default for PositionStats {
    fn default() -> Self {
        Self::new(1.0)
    }
}

impl PositionStats {
    /// `decay` in `(0, 1]`; 1 keeps the lifetime counts.
    pub fn new(decay: f64) -> Self {
        Self {
            reached: Vec::new(),
            accepted: Vec::new(),
            decay: decay.clamp(f64::MIN_POSITIVE, 1.0),
            rounds: 0,
            emitted: 0,
            drafted: 0,
        }
    }

    /// One round that drafted `gamma` tokens and accepted the first `accepted`.
    pub fn record(&mut self, gamma: usize, accepted: usize) {
        let accepted = accepted.min(gamma);
        if self.reached.len() < gamma {
            self.reached.resize(gamma, 0.0);
            self.accepted.resize(gamma, 0.0);
        }
        if self.decay < 1.0 {
            self.reached.iter_mut().for_each(|v| *v *= self.decay);
            self.accepted.iter_mut().for_each(|v| *v *= self.decay);
        }
        for j in 0..=accepted.min(gamma - 1) {
            self.reached[j] += 1.0;
            if j < accepted {
                self.accepted[j] += 1.0;
            }
        }
        self.rounds += 1;
        self.emitted += accepted as u64 + 1;
        self.drafted += gamma as u64;
    }

    /// Acceptance at position `j` given it was reached, once it was.
    pub fn conditional(&self, j: usize) -> Option<f64> {
        let reached = *self.reached.get(j)?;
        (reached > 0.0).then(|| self.accepted[j] / reached)
    }

    /// The decayed number of rounds that reached position `j`.
    pub fn reached(&self, j: usize) -> f64 {
        self.reached.get(j).copied().unwrap_or(0.0)
    }

    pub const fn rounds(&self) -> u64 {
        self.rounds
    }

    /// Tokens emitted (accepted drafts plus one target token per round).
    pub const fn emitted(&self) -> u64 {
        self.emitted
    }

    /// Accepted drafts over drafted tokens across all rounds.
    pub fn acceptance(&self) -> Option<f64> {
        (self.drafted > 0).then(|| (self.emitted - self.rounds) as f64 / self.drafted as f64)
    }

    /// Drafted tokens across all rounds.
    pub const fn drafted(&self) -> u64 {
        self.drafted
    }

    /// Mean tokens per round.
    pub fn tokens_per_round(&self) -> Option<f64> {
        (self.rounds > 0).then(|| self.emitted as f64 / self.rounds as f64)
    }
}

/// Tokens a round emits on average with conditional acceptances `p`:
/// `1 + p0 + p0 p1 + ...` over the first `gamma` positions.
pub fn expected_tokens(p: &[f64], gamma: usize) -> f64 {
    let mut total = 1.0;
    let mut reach = 1.0;
    for j in 0..gamma {
        reach *= p.get(j).copied().unwrap_or(0.0);
        total += reach;
    }
    total
}

/// The cost of one round relative to one plain decode step.
///
/// `verify[k - 1]` is m(k): a k-row verification over one plain step (m(1) =
/// 1). `draft` is one draft-head step. A round of γ drafts costs
/// m(γ + 1) + γ · draft (the first draft step is the head's re-feed of the
/// accepted rows).
#[derive(Clone, Debug, PartialEq)]
pub struct CostModel {
    pub verify: Vec<f64>,
    pub draft: f64,
}

impl CostModel {
    /// m(k) = 1 + slope · (k - 1): `slope` 1 is k sequential steps, 0 free rows.
    pub fn linear(slope: f64, draft: f64, max_rows: usize) -> Self {
        Self {
            verify: (1..=max_rows.max(1))
                .map(|k| 1.0 + slope * (k - 1) as f64)
                .collect(),
            draft,
        }
    }

    /// A bandwidth-bound MoE step: `dense` of the bytes read per token are
    /// shared by every row (attention, GDN, shared expert, head), the rest are
    /// routed experts, `top_k` of `experts` per row. k rows read the distinct
    /// experts they route to, `experts · (1 - (1 - top_k / experts)^k)` in
    /// expectation for independent rows (an upper bound: neighbouring tokens
    /// share experts more than independent ones).
    pub fn moe_bandwidth(
        dense: f64,
        experts: usize,
        top_k: usize,
        draft: f64,
        max_rows: usize,
    ) -> Self {
        let n = experts.max(1) as f64;
        let k = top_k.clamp(1, experts.max(1)) as f64;
        let routed = |rows: usize| n * (1.0 - (1.0 - k / n).powi(rows as i32)) / k;
        Self {
            verify: (1..=max_rows.max(1))
                .map(|rows| dense + (1.0 - dense) * routed(rows))
                .collect(),
            draft,
        }
    }

    /// `m2,m3,...;draft`, e.g. `0.96,3,4,5;0.15` (m(1) = 1 is implied).
    pub fn parse(text: &str) -> Option<Self> {
        let (rows, draft) = text.split_once(';')?;
        let mut verify = vec![1.0];
        for v in rows.split(',').filter(|v| !v.trim().is_empty()) {
            verify.push(v.trim().parse::<f64>().ok().filter(|v| *v > 0.0)?);
        }
        let draft = draft.trim().parse::<f64>().ok().filter(|v| *v >= 0.0)?;
        Some(Self { verify, draft })
    }

    /// m(k), extrapolated linearly past the measured rows.
    pub fn rows(&self, k: usize) -> f64 {
        let k = k.max(1);
        if let Some(v) = self.verify.get(k - 1) {
            return *v;
        }
        let n = self.verify.len();
        let last = self.verify[n - 1];
        let slope = if n >= 2 {
            last - self.verify[n - 2]
        } else {
            1.0
        };
        last + slope.max(0.0) * (k - n) as f64
    }

    /// Cost of a round with `gamma` drafts.
    pub fn round(&self, gamma: usize) -> f64 {
        self.rows(gamma + 1) + gamma as f64 * self.draft
    }

    /// Speedup of `gamma`-draft rounds over plain decoding.
    pub fn speedup(&self, p: &[f64], gamma: usize) -> f64 {
        expected_tokens(p, gamma) / self.round(gamma)
    }
}

/// The draft depth with the best modelled speedup, and that speedup.
///
/// Positions with fewer than `min_reached` decayed observations take the last
/// observed conditional rate (or `prior` before any), so a depth that was
/// never tried is still costed and gets tried when it looks better.
pub fn choose_gamma(
    stats: &PositionStats,
    cost: &CostModel,
    max_gamma: usize,
    prior: f64,
    min_reached: f64,
) -> (usize, f64) {
    let mut p = Vec::with_capacity(max_gamma);
    let mut last = prior;
    for j in 0..max_gamma {
        if stats.reached(j) >= min_reached {
            if let Some(rate) = stats.conditional(j) {
                last = rate;
            }
        }
        p.push(last);
    }
    (1..=max_gamma.max(1))
        .map(|g| (g, cost.speedup(&p, g)))
        .fold(
            (1, f64::MIN),
            |best, cur| if cur.1 > best.1 { cur } else { best },
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// xorshift64*: deterministic property-test input without a dependency.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed | 1)
        }

        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    fn random_history(rng: &mut Rng, vocab: usize, len: usize) -> Vec<TokenId> {
        (0..len).map(|_| rng.below(vocab) as TokenId).collect()
    }

    fn agent() -> WorkloadProfile {
        WorkloadProfile {
            class: WorkloadClass::Agent,
            batch: 1,
        }
    }

    fn chat() -> WorkloadProfile {
        WorkloadProfile {
            class: WorkloadClass::Chat,
            batch: 1,
        }
    }

    #[test]
    fn default_config_is_the_measured_policy() {
        let config = SpecConfig::default();
        assert_eq!(config.ngram_order, 3);
        assert_eq!(config.max_draft, 4);
        assert_eq!(config.window_steps, 64);
        assert_eq!(config.min_steps, 4);
        assert_eq!(config.min_acceptance, 0.55);
        assert_eq!(config.max_batch, 1);
        assert!(config.disable_on_moe);
        assert_eq!(config.min_baseline_tok_per_s, 60.0);
        assert_eq!(config.draft_min_target_b, 27.0);
        assert_eq!(config.mtp_gamma, 1);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn config_validation_rejects_degenerate_values() {
        let bad = [
            SpecConfig {
                ngram_order: 0,
                ..SpecConfig::default()
            },
            SpecConfig {
                max_draft: 0,
                ..SpecConfig::default()
            },
            SpecConfig {
                window_steps: 0,
                ..SpecConfig::default()
            },
            SpecConfig {
                min_steps: 0,
                ..SpecConfig::default()
            },
            SpecConfig {
                min_steps: 65,
                ..SpecConfig::default()
            },
            SpecConfig {
                min_acceptance: 1.5,
                ..SpecConfig::default()
            },
            SpecConfig {
                min_acceptance: f64::NAN,
                ..SpecConfig::default()
            },
            SpecConfig {
                max_batch: 0,
                ..SpecConfig::default()
            },
            SpecConfig {
                min_baseline_tok_per_s: -1.0,
                ..SpecConfig::default()
            },
            SpecConfig {
                draft_min_target_b: 0.0,
                ..SpecConfig::default()
            },
            SpecConfig {
                mtp_gamma: 0,
                ..SpecConfig::default()
            },
        ];
        for config in bad {
            let err = config.validate().unwrap_err();
            assert!(matches!(err, Error::InvalidConfig(_)), "{err}");
        }
    }

    #[test]
    fn selection_table_matches_the_policy() {
        let config = SpecConfig::default();
        let dense = ModelProfile::dense(8.0);
        let mtp = ModelProfile {
            has_mtp_head: true,
            ..dense
        };
        let big_draft = ModelProfile {
            has_draft_model: true,
            target_params_b: 27.0,
            ..ModelProfile::dense(27.0)
        };
        let small_draft = ModelProfile {
            has_draft_model: true,
            target_params_b: 8.0,
            ..ModelProfile::dense(8.0)
        };
        let moe = ModelProfile::moe(35.0);

        let select = |w: &WorkloadProfile, m: &ModelProfile| {
            SpecPolicy::select(config.clone(), w, m).unwrap().mode
        };

        // Agent traffic always prefers free n-gram lookup.
        assert_eq!(select(&agent(), &dense), SpecMode::Ngram);
        assert_eq!(select(&agent(), &mtp), SpecMode::Ngram);
        assert_eq!(select(&agent(), &big_draft), SpecMode::Ngram);
        // Chat uses the MTP head when present, then a large-enough draft model.
        assert_eq!(
            select(&chat(), &mtp),
            SpecMode::Mtp {
                gamma: DEFAULT_MTP_GAMMA
            }
        );
        assert_eq!(select(&chat(), &big_draft), SpecMode::DraftModel);
        assert_eq!(select(&chat(), &small_draft), SpecMode::Ngram);
        assert_eq!(select(&chat(), &dense), SpecMode::Ngram);
        // MoE is off for every workload class.
        assert_eq!(select(&agent(), &moe), SpecMode::Off);
        assert_eq!(select(&chat(), &moe), SpecMode::Off);
        // Batching is off.
        let batched = WorkloadProfile {
            batch: 2,
            ..agent()
        };
        assert_eq!(select(&batched, &dense), SpecMode::Off);
    }

    #[test]
    fn off_mode_disables_immediately() {
        let policy =
            SpecPolicy::select(SpecConfig::default(), &agent(), &ModelProfile::moe(35.0)).unwrap();
        assert_eq!(policy.mode, SpecMode::Off);
        let stats = SpecStats::default();
        assert_eq!(
            policy.decide(&stats, &agent(), Some(10.0)),
            SpecDecision::Disable(DisableReason::Off)
        );
    }

    #[test]
    fn batch_gate_precedes_every_other_reason() {
        let policy =
            SpecPolicy::select(SpecConfig::default(), &agent(), &ModelProfile::dense(8.0)).unwrap();
        let mut stats = SpecStats::default();
        for _ in 0..10 {
            stats.record(StepOutcome::new(4, 0).unwrap());
        }
        let batched = WorkloadProfile {
            batch: 4,
            ..agent()
        };
        assert_eq!(
            policy.decide(&stats, &batched, Some(120.0)),
            SpecDecision::Disable(DisableReason::BatchTooLarge {
                batch: 4,
                max_batch: 1
            })
        );
    }

    #[test]
    fn fast_baseline_disables() {
        let policy =
            SpecPolicy::select(SpecConfig::default(), &agent(), &ModelProfile::dense(8.0)).unwrap();
        let stats = SpecStats::default();
        assert_eq!(
            policy.decide(&stats, &agent(), Some(60.0)),
            SpecDecision::Disable(DisableReason::FastBaseline {
                tok_per_s: 60.0,
                min_tok_per_s: 60.0
            })
        );
        assert!(policy.decide(&stats, &agent(), Some(59.9)).is_continue());
        // Unknown baseline does not disable.
        assert!(policy.decide(&stats, &agent(), None).is_continue());
    }

    #[test]
    fn acceptance_gate_needs_min_steps_and_then_fires_below_threshold() {
        let policy =
            SpecPolicy::select(SpecConfig::default(), &agent(), &ModelProfile::dense(8.0)).unwrap();
        let mut stats = SpecStats::default();

        // Three bad steps are not enough evidence.
        for _ in 0..3 {
            stats.record(StepOutcome::new(4, 0).unwrap());
        }
        assert!(policy.decide(&stats, &agent(), Some(40.0)).is_continue());

        // The fourth step completes the warm-up: α = 0 < 0.55.
        stats.record(StepOutcome::new(4, 0).unwrap());
        assert_eq!(
            policy.decide(&stats, &agent(), Some(40.0)),
            SpecDecision::Disable(DisableReason::LowAcceptance {
                alpha: 0.0,
                min_acceptance: 0.55
            })
        );

        // Exactly at the floor is allowed (strictly below disables).
        let mut at_floor = SpecStats::new(64).unwrap();
        for _ in 0..4 {
            at_floor.record(StepOutcome::new(20, 11).unwrap()); // α = 0.55
        }
        assert!((at_floor.acceptance().unwrap() - 0.55).abs() < 1e-12);
        assert!(policy.decide(&at_floor, &agent(), Some(40.0)).is_continue());
    }

    #[test]
    fn low_acceptance_threshold_is_monotone() {
        let policy =
            SpecPolicy::select(SpecConfig::default(), &agent(), &ModelProfile::dense(8.0)).unwrap();
        let mut saw_disable = false;
        let mut saw_continue = false;
        for accepted in 0..=20u32 {
            let mut stats = SpecStats::new(64).unwrap();
            for _ in 0..4 {
                stats.record(StepOutcome::new(20, accepted).unwrap());
            }
            let alpha = accepted as f64 / 20.0;
            match policy.decide(&stats, &agent(), Some(40.0)) {
                SpecDecision::Continue => {
                    saw_continue = true;
                    assert!(alpha >= 0.55, "continue at α={alpha}");
                }
                SpecDecision::Disable(DisableReason::LowAcceptance {
                    alpha: reported, ..
                }) => {
                    saw_disable = true;
                    assert!(alpha < 0.55, "disable at α={alpha}");
                    assert!((reported - alpha).abs() < 1e-12);
                }
                other => panic!("unexpected decision {other:?}"),
            }
        }
        assert!(saw_disable && saw_continue);
    }

    #[test]
    fn sliding_window_forgets_old_failures_and_reenables() {
        let policy =
            SpecPolicy::select(SpecConfig::default(), &agent(), &ModelProfile::dense(8.0)).unwrap();
        let mut stats = SpecStats::new(8).unwrap();
        for _ in 0..4 {
            stats.record(StepOutcome::new(4, 0).unwrap());
        }
        assert!(matches!(
            policy.decide(&stats, &agent(), Some(40.0)),
            SpecDecision::Disable(DisableReason::LowAcceptance { .. })
        ));
        for _ in 0..8 {
            stats.record(StepOutcome::new(4, 4).unwrap());
        }
        assert_eq!(stats.window_steps(), 8);
        assert_eq!(stats.acceptance(), Some(1.0));
        assert!(policy.decide(&stats, &agent(), Some(40.0)).is_continue());
        // Lifetime telemetry still remembers the bad steps.
        assert_eq!(stats.total_proposed(), 48);
        assert_eq!(stats.total_accepted(), 32);
    }

    #[test]
    fn step_outcome_rejects_impossible_accounting() {
        assert!(StepOutcome::new(4, 5).is_err());
        assert_eq!(StepOutcome::new(4, 1).unwrap().rejected(), 3);
        let mut stats = SpecStats::default();
        assert!(stats.record_step(2, 3).is_err());
        assert_eq!(stats.steps(), 0);
    }

    #[test]
    fn mtp_gamma_one_acceptance_and_accounting() {
        let hit = MtpDraft::new(42, 42);
        assert!(hit.accepted());
        assert_eq!(hit.outcome(), StepOutcome::new(1, 1).unwrap());

        let miss = MtpDraft::new(42, 7);
        assert!(!miss.accepted());
        assert_eq!(miss.outcome(), StepOutcome::new(1, 0).unwrap());

        let mut stats = SpecStats::default();
        stats.record(hit.outcome());
        stats.record(miss.outcome());
        assert_eq!(stats.steps(), 2);
        assert_eq!(stats.total_proposed(), 2);
        assert_eq!(stats.total_accepted(), 1);
        assert_eq!(stats.acceptance(), Some(0.5));
    }

    #[test]
    fn ngram_finds_the_most_recent_prior_continuation() {
        let proposer = NgramProposer::new(3, 4).unwrap();
        let history = [1, 2, 3, 9, 1, 2, 3, 4, 5, 1, 2, 3];
        // Suffix [1,2,3] at index 9; the most recent earlier match starts at 4,
        // whose continuation is [4,5,1,2] (capped at 4).
        assert_eq!(proposer.propose(&history), vec![4, 5, 1, 2]);
    }

    #[test]
    fn ngram_handles_short_history_and_no_match() {
        let proposer = NgramProposer::new(2, 4).unwrap();
        assert!(proposer.propose(&[]).is_empty());
        assert!(proposer.propose(&[1]).is_empty());
        assert!(proposer.propose(&[1, 2]).is_empty());
        // Key [4,5] never occurred before the suffix.
        assert!(proposer.propose(&[1, 2, 3, 4, 5]).is_empty());
    }

    #[test]
    fn ngram_caps_drafts_and_reuses_the_buffer() {
        let proposer = NgramProposer::new(2, 2).unwrap();
        let history = [7, 8, 9, 10, 7, 8, 9, 10];
        // Suffix [9,10] at 6; the earlier match starts at 2, whose continuation
        // [7,8,9,10] is capped at 2.
        assert_eq!(proposer.propose(&history), vec![7, 8]);

        let mut scratch = vec![99, 98, 97];
        proposer.propose_into(&history, &mut scratch);
        assert_eq!(scratch, vec![7, 8]);
        proposer.propose_into(&[1], &mut scratch);
        assert!(scratch.is_empty());
    }

    #[test]
    fn ngram_rejects_degenerate_configuration() {
        assert!(NgramProposer::new(0, 4).is_err());
        assert!(NgramProposer::new(2, 0).is_err());
        assert!(NgramProposer::from_config(&SpecConfig::default()).is_ok());
    }

    #[test]
    fn deterministic_replay_fixture() {
        // Fixed token stream with a period-4 repeat. The replay is greedy and
        // deterministic: no RNG, no sampling, no model.
        let truth: Vec<TokenId> = vec![1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4, 5];
        let config = SpecConfig {
            ngram_order: 3,
            max_draft: 4,
            ..SpecConfig::default()
        };
        let proposer = NgramProposer::from_config(&config).unwrap();
        let mut history: Vec<TokenId> = truth[..3].to_vec();
        let mut stats = SpecStats::new(config.window_steps).unwrap();
        let mut pos = 3;
        let mut trace: Vec<(Vec<TokenId>, usize)> = Vec::new();

        while pos < truth.len() {
            let draft = proposer.propose(&history);
            let accepted = draft
                .iter()
                .zip(&truth[pos..])
                .take_while(|(drafted, actual)| drafted == actual)
                .count();
            stats.record(StepOutcome::new(draft.len() as u32, accepted as u32).unwrap());
            history.extend_from_slice(&draft[..accepted]);
            pos += accepted;
            if pos < truth.len() {
                history.push(truth[pos]);
                pos += 1;
            }
            trace.push((draft, accepted));
        }

        let expected: Vec<(Vec<TokenId>, usize)> = vec![
            (vec![], 0),
            (vec![], 0),
            (vec![], 0),
            (vec![], 0),
            (vec![4, 1, 2, 3], 4),
            (vec![1, 2, 3, 4], 0),
        ];
        assert_eq!(trace, expected);
        assert_eq!(stats.steps(), 6);
        assert_eq!(stats.total_proposed(), 8);
        assert_eq!(stats.total_accepted(), 4);
        assert_eq!(stats.total_rejected(), 4);
        assert_eq!(stats.acceptance(), Some(0.5));

        let policy = SpecPolicy::select(
            config,
            &WorkloadProfile {
                class: WorkloadClass::Agent,
                batch: 1,
            },
            &ModelProfile::dense(27.0),
        )
        .unwrap();
        assert_eq!(policy.mode, SpecMode::Ngram);
        assert_eq!(
            policy.decide(&stats, &agent(), Some(45.0)),
            SpecDecision::Disable(DisableReason::LowAcceptance {
                alpha: 0.5,
                min_acceptance: 0.55
            })
        );
    }

    #[test]
    fn high_acceptance_replay_stays_enabled() {
        let truth: Vec<TokenId> = (0..40).map(|i| (i % 4) as TokenId + 1).collect();
        let config = SpecConfig {
            ngram_order: 3,
            max_draft: 4,
            ..SpecConfig::default()
        };
        let proposer = NgramProposer::from_config(&config).unwrap();
        let mut history: Vec<TokenId> = truth[..3].to_vec();
        let mut stats = SpecStats::new(config.window_steps).unwrap();
        let mut pos = 3;
        while pos < truth.len() {
            let draft = proposer.propose(&history);
            let accepted = draft
                .iter()
                .zip(&truth[pos..])
                .take_while(|(drafted, actual)| drafted == actual)
                .count();
            stats.record(StepOutcome::new(draft.len() as u32, accepted as u32).unwrap());
            history.extend_from_slice(&draft[..accepted]);
            pos += accepted;
            if pos < truth.len() {
                history.push(truth[pos]);
                pos += 1;
            }
        }
        assert_eq!(pos, truth.len());
        assert!(stats.acceptance().unwrap() > 0.9);
        let policy = SpecPolicy::select(config, &agent(), &ModelProfile::dense(8.0)).unwrap();
        assert!(policy.decide(&stats, &agent(), Some(40.0)).is_continue());
    }

    // --- properties -----------------------------------------------------

    #[test]
    fn property_proposal_never_exceeds_max_draft() {
        let mut rng = Rng::new(0x5EED_1234_ABCD_0001);
        for _ in 0..2_000 {
            let order = 1 + rng.below(4);
            let max_draft = 1 + rng.below(8);
            let vocab = 2 + rng.below(5);
            let len = rng.below(65);
            let history = random_history(&mut rng, vocab, len);
            let proposer = NgramProposer::new(order, max_draft).unwrap();
            let draft = proposer.propose(&history);
            assert!(
                draft.len() <= max_draft,
                "draft {} > max {max_draft} for order {order}, history {history:?}",
                draft.len()
            );
            if history.len() < order + 1 {
                assert!(draft.is_empty());
            }
        }
    }

    #[test]
    fn property_proposal_is_a_prior_continuation() {
        let mut rng = Rng::new(0xC0FF_EE00_1234_5678);
        for _ in 0..2_000 {
            let order = 1 + rng.below(4);
            let max_draft = 1 + rng.below(8);
            let vocab = 2 + rng.below(5);
            let len = rng.below(65);
            let history = random_history(&mut rng, vocab, len);
            let proposer = NgramProposer::new(order, max_draft).unwrap();
            let draft = proposer.propose(&history);
            if draft.is_empty() {
                continue;
            }
            let suffix_start = history.len() - order;
            let suffix = &history[suffix_start..];
            let witness = (0..suffix_start)
                .rev()
                .find(|&start| &history[start..start + order] == suffix)
                .expect("a draft implies an earlier key occurrence");
            assert_eq!(
                &history[witness + order..witness + order + draft.len()],
                &draft[..]
            );
            // It is the *most recent* occurrence: nothing later also matches.
            for start in witness + 1..suffix_start {
                assert_ne!(&history[start..start + order], suffix);
            }
        }
    }

    #[test]
    fn property_exhaustive_small_histories_are_grounded() {
        for order in 1..=2usize {
            for max_draft in 1..=3usize {
                let proposer = NgramProposer::new(order, max_draft).unwrap();
                for len in 0..=8usize {
                    for bits in 0..(1usize << len) {
                        let history: Vec<TokenId> =
                            (0..len).map(|i| ((bits >> i) & 1) as TokenId).collect();
                        let draft = proposer.propose(&history);
                        assert!(draft.len() <= max_draft);
                        if draft.is_empty() {
                            continue;
                        }
                        let suffix_start = history.len() - order;
                        let suffix = &history[suffix_start..];
                        let witness = (0..suffix_start)
                            .rev()
                            .find(|&start| &history[start..start + order] == suffix)
                            .unwrap();
                        assert_eq!(
                            &history[witness + order..witness + order + draft.len()],
                            &draft[..]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn property_acceptance_accounting_is_consistent() {
        let mut rng = Rng::new(0xA11C_E5A1_2345_6789);
        for _ in 0..300 {
            let capacity = 1 + rng.below(16);
            let mut stats = SpecStats::new(capacity).unwrap();
            let mut recorded: Vec<StepOutcome> = Vec::new();
            for _ in 0..(1 + rng.below(50)) {
                let proposed = rng.below(9) as u32;
                let accepted = rng.below(proposed as usize + 1) as u32;
                let outcome = StepOutcome::new(proposed, accepted).unwrap();
                stats.record(outcome);
                recorded.push(outcome);

                assert_eq!(outcome.accepted + outcome.rejected(), outcome.proposed);
                assert_eq!(
                    stats.total_proposed(),
                    recorded.iter().map(|o| u64::from(o.proposed)).sum::<u64>()
                );
                assert_eq!(
                    stats.total_accepted(),
                    recorded.iter().map(|o| u64::from(o.accepted)).sum::<u64>()
                );
                assert_eq!(stats.steps(), recorded.len() as u64);
                assert!(stats.window_steps() <= capacity);

                let tail = recorded.iter().rev().take(capacity);
                assert_eq!(
                    stats.window_proposed(),
                    tail.clone().map(|o| u64::from(o.proposed)).sum::<u64>()
                );
                assert_eq!(
                    stats.window_accepted(),
                    tail.map(|o| u64::from(o.accepted)).sum::<u64>()
                );

                match stats.acceptance() {
                    Some(alpha) => {
                        assert!((0.0..=1.0).contains(&alpha));
                        assert_eq!(
                            alpha,
                            stats.window_accepted() as f64 / stats.window_proposed() as f64
                        );
                    }
                    None => assert_eq!(stats.window_proposed(), 0),
                }
                if stats.total_proposed() > 0 {
                    let overall = stats.overall_acceptance().unwrap();
                    assert!((0.0..=1.0).contains(&overall));
                }
            }
        }
    }

    #[test]
    fn property_gate_only_depends_on_documented_thresholds() {
        let config = SpecConfig::default();
        let policy =
            SpecPolicy::select(config.clone(), &agent(), &ModelProfile::dense(8.0)).unwrap();
        let mut rng = Rng::new(0xBEEF_0000_9876_5432);
        for _ in 0..500 {
            let capacity = 1 + rng.below(16);
            let mut stats = SpecStats::new(capacity).unwrap();
            for _ in 0..(1 + rng.below(20)) {
                let proposed = rng.below(9) as u32;
                let accepted = rng.below(proposed as usize + 1) as u32;
                stats.record(StepOutcome::new(proposed, accepted).unwrap());
            }
            let baseline = 20.0 + rng.below(80) as f64;
            let decision = policy.decide(&stats, &agent(), Some(baseline));
            let alpha = stats.acceptance();
            let expected = if baseline >= config.min_baseline_tok_per_s {
                false
            } else if stats.steps() >= config.min_steps as u64
                && alpha.is_some_and(|a| a < config.min_acceptance)
            {
                false
            } else {
                true
            };
            assert_eq!(decision.is_continue(), expected, "stats {stats:?}");
        }
    }

    #[test]
    fn backend_defaults_keep_metal_and_take_env_overrides() {
        let none = |_: &str| None;
        let metal = SpecConfig::for_backend_with(SpecBackend::Metal, none);
        assert_eq!(metal.mtp_gamma, DEFAULT_MTP_GAMMA);
        assert_eq!(metal.max_batch, DEFAULT_MAX_BATCH);
        assert_eq!(metal, SpecConfig::default());
        let cuda = SpecConfig::for_backend_with(SpecBackend::Cuda, none);
        assert_eq!(cuda.mtp_gamma, 2);
        assert_eq!(cuda.max_batch, 4);
        let env = |key: &str| match key {
            "TACHYON_MTP_GAMMA" => Some("3".to_string()),
            "TACHYON_SPEC_MAX_BATCH" => Some("0".to_string()),
            _ => None,
        };
        let over = SpecConfig::for_backend_with(SpecBackend::Cuda, env);
        assert_eq!(over.mtp_gamma, 3);
        assert_eq!(over.max_batch, 4, "zero is ignored");
        assert!(over.validate().is_ok());
        assert_eq!(SpecBackend::parse(" CUDA"), Some(SpecBackend::Cuda));
        assert_eq!(SpecBackend::parse("tpu"), None);
    }

    #[test]
    fn prefix_accept_stops_at_the_first_mismatch() {
        assert_eq!(prefix_accept(&[], &[5]), 0);
        assert_eq!(prefix_accept(&[1, 2, 3], &[1, 2, 3, 9]), 3);
        assert_eq!(prefix_accept(&[1, 2, 3], &[1, 7, 3, 9]), 1);
        assert_eq!(prefix_accept(&[4, 2], &[1, 2, 3]), 0);
    }

    #[test]
    fn position_stats_are_conditional_on_reaching() {
        let mut stats = PositionStats::default();
        stats.record(3, 3);
        stats.record(3, 1);
        stats.record(3, 0);
        assert_eq!(stats.conditional(0), Some(2.0 / 3.0));
        assert_eq!(stats.conditional(1), Some(1.0 / 2.0));
        assert_eq!(stats.conditional(2), Some(1.0));
        assert_eq!(stats.conditional(3), None);
        assert_eq!(stats.emitted(), 4 + 2 + 1);
        assert_eq!(stats.acceptance(), Some(4.0 / 9.0));
        assert_eq!(stats.tokens_per_round(), Some(7.0 / 3.0));
        let mut decayed = PositionStats::new(0.5);
        decayed.record(1, 0);
        decayed.record(1, 1);
        assert_eq!(decayed.conditional(0), Some(1.0 / 1.5));
    }

    #[test]
    fn cost_model_prefers_depth_only_when_rows_are_cheap() {
        let p = [0.84, 0.75, 0.7, 0.65];
        assert!((expected_tokens(&p, 0) - 1.0).abs() < 1e-12);
        assert!((expected_tokens(&p, 2) - (1.0 + 0.84 + 0.84 * 0.75)).abs() < 1e-12);
        let sequential = CostModel::linear(1.0, 0.1, 5);
        let (gamma, speedup) = choose_gamma(&PositionStats::default(), &sequential, 4, 0.84, 1.0);
        assert_eq!(gamma, 1);
        assert!(speedup < 1.0);
        let batched = CostModel::linear(0.05, 0.1, 5);
        let mut stats = PositionStats::default();
        for _ in 0..50 {
            stats.record(4, 4);
            stats.record(4, 2);
        }
        let (gamma, speedup) = choose_gamma(&stats, &batched, 4, 0.5, 4.0);
        assert_eq!(gamma, 4);
        assert!(speedup > 2.0);
        let moe = CostModel::moe_bandwidth(0.3, 256, 8, 0.15, 5);
        assert!((moe.rows(1) - 1.0).abs() < 1e-12);
        assert!(moe.rows(2) > 1.6 && moe.rows(2) < 1.7, "{}", moe.rows(2));
        let parsed = CostModel::parse("0.96,3,4;0.15").unwrap();
        assert_eq!(parsed.verify, vec![1.0, 0.96, 3.0, 4.0]);
        assert_eq!(parsed.rows(5), 5.0);
        assert!(CostModel::parse("0.9,x;0.1").is_none());
    }
}
