//! Adapter from the Qwen4 model to the single-thread decode worker.
//!
//! `tachyon_model::qwen4::Model::forward_cached` runs the reference's cached
//! path: the prefill pass fills the per-layer KV / GDN / PLE state and each
//! decode step appends one token to it. [`ModelGraph`] owns that cache, so a
//! decode step is O(1) in the sequence length rather than a full recompute.
//!
//! `MlxArray` is `!Send + !Sync`, so a [`ModelGraph`] must be created, used and
//! dropped on the inference-owner thread; [`crate::worker::generate_on_thread`]
//! is that thread for callers that have not one already.

use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use tachyon_core::DType;
use tachyon_core::Error;
use tachyon_mlx::MlxArray;
use tachyon_model::qwen4::{Ablation, Cache, DflashCache, Model, Mtp, MtpCache, Verified};
use tachyon_model::tokenizer::Tokenizer;

use crate::dflash_rounds::{DflashRounds, Drafter};
use crate::mtp_rounds::{MtpRounds, RoundTiming, cost_model, detect_backend};
use crate::prefill::ChunkPlan;
use crate::prefix_obs::{Cand, Cause, HitKind, PrefixReport, SnapKind, Tombs, classify};
use crate::prefix_store::{DiskStats, Poll, PrefixDisk};
use crate::sample::{DeviceSampler, SampleParams};
use crate::spec::{PositionStats, SpecConfig};
use crate::worker::{DecodeGraph, Feed, PrefixUse, SplitPrefill};

/// Prefill chunk without `TACHYON_PREFILL_CHUNK`. Every chunk reads nearly
/// all 256 experts, so fewer, larger chunks read the expert weights fewer
/// times; chat prompts keep exact warm hits through split points whatever
/// the size (see [`ChunkPlan`]).
pub const DEFAULT_PREFILL_CHUNK: usize = 1024;
/// Largest accepted `TACHYON_PREFILL_CHUNK`. A chunk's activations grow
/// linearly with it (the QSA indexer scores at most 4096 key blocks per step,
/// so nothing is `[heads, chunk, kv_len]`). Larger values are clamped.
pub const MAX_PREFILL_CHUNK: usize = 8192;

/// `TACHYON_PREFILL_CHUNK`: any whole number of tokens in
/// `1..=MAX_PREFILL_CHUNK` (no alignment is required: segments end at split
/// points anyway); unset or empty gives the default, an invalid value warns
/// and gives the default, a larger one is clamped.
fn prefill_chunk_from(value: Option<&str>) -> usize {
    let Some(v) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return DEFAULT_PREFILL_CHUNK;
    };
    match v.parse::<usize>() {
        Ok(n) if (1..=MAX_PREFILL_CHUNK).contains(&n) => n,
        Ok(n) if n > MAX_PREFILL_CHUNK => {
            eprintln!("tachyon: TACHYON_PREFILL_CHUNK={n} clamped to {MAX_PREFILL_CHUNK}");
            MAX_PREFILL_CHUNK
        }
        _ => {
            eprintln!(
                "tachyon: TACHYON_PREFILL_CHUNK={v:?} is not a token count in 1..={MAX_PREFILL_CHUNK}; using {DEFAULT_PREFILL_CHUNK}"
            );
            DEFAULT_PREFILL_CHUNK
        }
    }
}

/// The prefill chunk in effect: an explicit `TACHYON_PREFILL_CHUNK` wins
/// ([`prefill_chunk_from`]), then the chunk a fat-free plan picked for its
/// budget, then [`DEFAULT_PREFILL_CHUNK`].
fn prefill_chunk_for(value: Option<&str>, plan_chunk: Option<usize>) -> usize {
    match (value.map(str::trim).filter(|v| !v.is_empty()), plan_chunk) {
        (None, Some(chunk)) => chunk.clamp(1, MAX_PREFILL_CHUNK),
        (value, _) => prefill_chunk_from(value),
    }
}

/// `TACHYON_PREFIX_EVERY` (default 4096) rounded up to a multiple of `chunk`.
fn prefix_every_for(chunk: usize) -> usize {
    std::env::var("TACHYON_PREFIX_EVERY")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(4096)
        .max(1)
        .div_ceil(chunk)
        * chunk
}

/// Chat-render `user_content` and tokenize it into ids a [`ModelGraph`] accepts.
///
/// The tokenizer's public API already yields the rendered prompt ids, so this
/// only names the pairing; no tokenizer internals are touched.
pub fn prompt_ids(tokenizer: &Tokenizer, user_content: &str) -> Vec<u32> {
    tokenizer.encode_chat_prompt(user_content)
}

/// The DFlash rounds a capturing prefill feeds (`None` without `capture`
/// or with another drafter).
fn dflash_of(rounds: &mut Option<Rounds>, capture: bool) -> Option<&mut DflashRounds> {
    match &mut rounds.as_mut()?.inner {
        Drafter::Dflash(d) if capture => Some(d),
        _ => None,
    }
}

/// One prefill piece's last-row logits; through the draft's capture when
/// `draft` is set. With `hidden`, the piece's streams before the final mixer
/// go to the MTP head instead, so the piece runs through
/// [`Model::forward_cached_hidden`] (a draft never coexists with that head),
/// whose head runs on every row: the model has no head-last entry point that
/// also returns the streams, and the MTP rounds prefill pays the same.
fn prefill_forward(
    model: &Model,
    cache: &mut Cache,
    tokens: &[u32],
    draft: Option<&mut DflashRounds>,
    hidden: &mut Option<&mut Vec<MlxArray>>,
) -> Result<MlxArray, Error> {
    if let Some(store) = hidden.as_mut() {
        let (logits, streams) = model.forward_cached_hidden(cache, tokens)?;
        store.push(streams);
        return last_row_array(&logits, tokens.len());
    }
    match draft {
        Some(d) => d.prefill_piece(model, cache, tokens),
        None => model.forward_cached_last(cache, tokens),
    }
}

/// The last position's logits from a `[1, rows, vocab]` forward result.
fn last_row_array(logits: &MlxArray, rows: usize) -> Result<MlxArray, Error> {
    if rows == 0 {
        return Err(Error::InvalidConfig("empty sequence".into()));
    }
    let shape = logits.shape();
    if shape.len() != 3 || shape[0] != 1 || shape[1] != rows {
        return Err(Error::Mlx(format!(
            "expected logits [1, {rows}, vocab], got {shape:?}"
        )));
    }
    let vocab = shape[2] as i32;
    logits.slice(
        &[0, rows as i32 - 1, 0],
        &[1, rows as i32, vocab],
        &[1, 1, 1],
    )
}

fn last_row(logits: &MlxArray, rows: usize) -> Result<Vec<f32>, Error> {
    last_row_array(logits, rows)?.to_vec_f32()
}

/// A greedy step submitted to the device before its input token was read
/// back, so the device never waits for the host between tokens.
struct Ahead {
    /// A [`Cache::mark`] before the step; rolled back to if the caller asks
    /// for another token.
    before: Cache,
    /// The token the step consumed.
    input: u32,
    /// The step's greedy token, on the device.
    output: MlxArray,
}

/// A request decoding outside the live cache (exact batching): the state
/// [`ModelGraph::step_token`] keeps for the live request, moved aside as is,
/// so the parked request draws and steps exactly as it would alone.
struct Parked {
    cache: Cache,
    tokens: Vec<u32>,
    sampler: Option<DeviceSampler>,
    ahead: Option<Ahead>,
}

/// Greedy decoding with MTP drafts: every step verifies the next token and
/// one draft after it in a single pass ([`Model::verify`]), which gives both
/// positions the bits of plain decode steps, so the emitted tokens are those
/// of plain greedy decoding.
struct Spec {
    mtp: Mtp,
    cache: MtpCache,
    phase: Phase,
    proposed: u64,
    accepted: u64,
}

/// Speculative rounds ([`MtpRounds`] or [`DflashRounds`]) and the emitted
/// tokens of the last round the caller has not passed back yet.
struct Rounds {
    inner: Drafter,
    /// Emitted tokens still to hand out, oldest first.
    queue: VecDeque<u32>,
    /// The token the caller should pass next; `None` once drafting stopped.
    expect: Option<u32>,
    /// Positions of the last round the cache holds.
    held: usize,
    /// Of those, the ones the caller has not passed yet.
    ahead: usize,
}

impl Rounds {
    fn clear(&mut self) {
        self.queue.clear();
        self.expect = None;
        self.held = 0;
        self.ahead = 0;
    }
}

/// A verification submitted before the caller passed its first token.
struct Flight {
    /// The token the verification starts with; the caller holds it.
    next: u32,
    /// The head's draft after `next`, a one-element u32 array on the device.
    draft: MlxArray,
    verified: Verified,
    /// A [`Cache::mark`] without the verification.
    before: Cache,
    /// The head's cache length without `next`.
    mtp_len: usize,
}

enum Phase {
    Idle,
    /// The caller holds `flight.next`; its verification is on the device.
    Ready(Flight),
    /// An accepted draft: the cache already holds `fed`, the token the caller
    /// is about to pass; `then` verifies the token after it. `back` and
    /// `back_mtp` are the caches without `fed`.
    Queued {
        fed: u32,
        back: Cache,
        back_mtp: usize,
        then: Flight,
    },
}

/// Draft after `ids` with the head, then submit the verification of
/// `[next, draft]` without reading the draft back.
fn launch(
    model: &Model,
    cache: &mut Cache,
    spec: &mut Spec,
    next: u32,
    hidden: &MlxArray,
    ids: &[u32],
) -> Result<Flight, Error> {
    let t0 = std::time::Instant::now();
    let (logits, _) = spec.mtp.forward(model, &mut spec.cache, hidden, ids)?;
    let draft = logits.argmax()?.reshape(&[1])?;
    if std::env::var_os("TACHYON_SPEC_MTP_SYNC").is_some() {
        draft.eval()?;
        SPEC_SUM.with(|s| {
            s.borrow_mut()[2 + (ids.len() > 1) as usize] += t0.elapsed().as_secs_f64() * 1e3
        });
    }
    let mtp_len = spec.cache.len - 1;
    let before = cache.mark()?;
    let verified = if model.device_step_supported() {
        model.verify_draft(cache, next, &draft)?
    } else {
        let guess = draft.item_i32()? as u32;
        model.verify(cache, &[next, guess])?
    };
    tachyon_mlx::async_eval(&[&verified.logits, &verified.hidden, &draft])?;
    Ok(Flight {
        next,
        draft,
        verified,
        before,
        mtp_len,
    })
}

/// The greedy tokens of both verified positions and the draft, in one read.
fn read_flight(flight: &Flight) -> Result<[u32; 3], Error> {
    let logits = &flight.verified.logits;
    let vocab = logits.shape()[2] as i32;
    let mut parts = Vec::with_capacity(3);
    for row in 0..2 {
        parts.push(
            logits
                .slice(&[0, row, 0], &[1, row + 1, vocab], &[1, 1, 1])?
                .argmax()?
                .reshape(&[1])?,
        );
    }
    parts.push(flight.draft.try_clone()?);
    let refs: Vec<&MlxArray> = parts.iter().collect();
    let all = tachyon_mlx::concatenate(&refs, 0)?
        .astype(DType::I32)?
        .to_vec_i32()?;
    Ok([all[0] as u32, all[1] as u32, all[2] as u32])
}

/// What [`ModelGraph::persist_prefix`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixPersist {
    /// No disk store, or the runtime state forbids it.
    Off,
    NoSnapshot,
    OnDisk,
    /// Not idle long enough yet.
    Waiting,
    /// The writer thread is still on the previous snapshot.
    Busy,
    /// The snapshot is over the disk budget, or the volume would keep less
    /// free space than the reserve once it is written: refused before the
    /// export.
    NoRoom,
    /// Exported and handed to the writer (tokens).
    Queued(usize),
    Failed,
}

/// A precomputed prefix: the cache after the first `tokens.len()` prompt
/// tokens. Cloning shares the arrays; the live cache never mutates them in
/// place, so the snapshot stays valid.
struct PrefixSnapshot<C = Cache> {
    tokens: Vec<u32>,
    /// The split points below the end of `tokens` in the plan that computed
    /// the cache: a prompt continues from it only with the same ones.
    splits: Vec<usize>,
    /// The prefill chunk size the cache was computed in: a prompt continues
    /// from it only under a plan with the same chunk, because a row's bits
    /// depend on its chunk's extent. Recorded so a chunk shrunk for a
    /// command-buffer timeout retry cannot silently reuse snapshots of the
    /// old grid (and vice versa once the configured chunk is restored).
    chunk: usize,
    /// Taken at a plan's first split point (a chat prompt's system prefix,
    /// shared by every session that uses it): evicted after the middles.
    anchor: bool,
    /// Taken at a plan's last split or tail grid, where the next turn of the
    /// session continues: evicted after the sparse crossings.
    tip: bool,
    /// Whether the abliteration sidecar was applied when the cache was
    /// computed: a prompt continues only from a snapshot of its own mode.
    ablated: bool,
    cache: C,
    /// The DFlash draft's context when the snapshot was taken during a
    /// DFlash prefill: a request that continues from the snapshot drafts
    /// with the window before it, as the request that stored it did, instead
    /// of from an empty context. Acceptance only, never output. Sharing the
    /// arrays, it holds at most the draft's window (2048 positions).
    draft: Option<DflashCache>,
}

impl<C> PrefixSnapshot<C> {
    fn meta(&self) -> SnapMeta<'_> {
        SnapMeta {
            tokens: &self.tokens,
            splits: &self.splits,
            chunk: self.chunk,
            anchor: self.anchor,
            tip: self.tip,
            ablated: self.ablated,
        }
    }

    fn kind(&self) -> SnapKind {
        if self.anchor {
            SnapKind::Anchor
        } else if self.tip {
            SnapKind::Tip
        } else {
            SnapKind::Crossing
        }
    }
}

/// What the hit and eviction rules read of a [`PrefixSnapshot`].
#[derive(Clone, Copy, Debug)]
struct SnapMeta<'a> {
    tokens: &'a [u32],
    splits: &'a [usize],
    chunk: usize,
    anchor: bool,
    tip: bool,
    ablated: bool,
}

/// A `DecodeGraph` over one Qwen4 checkpoint, with the decode cache held on the
/// inference thread.
pub struct ModelGraph {
    model: Model,
    cache: Cache,
    /// Whether a request whose KV reservation is charged currently owns
    /// `cache`. Cleared when the request finishes, parks or is dropped; an
    /// idle cache left after a request served alone is not live for snapshot
    /// accounting.
    live_owned: bool,
    tokens: Vec<u32>,
    ahead: Option<Ahead>,
    /// Device sampling state of the current request; `None` decodes greedily.
    sampler: Option<DeviceSampler>,
    /// Polled between prefill chunks; see [`DecodeGraph::set_cancel`].
    cancel: Option<Arc<AtomicBool>>,
    lookahead: bool,
    spec: Option<Spec>,
    rounds: Option<Rounds>,
    /// Draft sampled requests with the DFlash rounds (`TACHYON_DFLASH_SAMPLED=1`).
    sampled_rounds: bool,
    /// Prefix snapshots, most recently used last (LRU at the front). Several
    /// are kept because an agent session interleaves main turns with
    /// compaction/title requests that share the system prompt but not the
    /// whole history; one slot let those evict the main turn. Snapshots of
    /// both ablation modes share the slots and the token budget; lookups match
    /// only the current mode.
    prefix: Vec<PrefixSnapshot>,
    /// Recently dropped snapshots per ablation mode (index `ablated as usize`),
    /// for the miss reasons of [`PrefixReport`].
    tombs: [Tombs; 2],
    /// What the last prefill found in the store.
    report: Option<PrefixReport>,
    prefix_enabled: bool,
    /// `TACHYON_PREFIX_LIVE`: a prompt that extends the whole sequence the
    /// graph still holds goes on from the live cache ([`Self::live_prefix`]).
    prefix_live: bool,
    prefix_slots: usize,
    /// Prefill chunk size (`TACHYON_PREFILL_CHUNK`). The prompt's
    /// [`ChunkPlan`] chunks each segment between split points by it;
    /// snapshots sit on plan boundaries, so a later hit continues with the
    /// chunks a cold run takes and every row keeps the bits it was computed
    /// with.
    prefill_chunk: usize,
    /// The chunk from load, the env or the memory plan, restored after a
    /// command-buffer timeout retry shrinks `prefill_chunk` for one
    /// request: the smaller chunk never becomes the standing setting.
    prefill_chunk_configured: usize,
    /// Inside one prefill a snapshot is taken at the first boundary past
    /// every `prefix_every` tokens (rounded up to a multiple of the chunk),
    /// at the first and last split point and at the plan's tail grid.
    /// Snapshots share their prefix blocks with the live cache; appending
    /// past one copies only the shared tail block, not the whole prefix.
    prefix_every: usize,
    /// Upper bound on the summed token length of the stored snapshots (a
    /// proxy for their bytes); the newest snapshot is always kept.
    prefix_budget: usize,

    /// Prompt tokens the last prefill took from a prefix snapshot.
    prefix_hit: usize,
    /// SSD copy of the longest snapshot (`TACHYON_PREFIX_DISK=0` turns it off);
    /// only a graph loaded from a checkpoint directory has one.
    prefix_disk: Option<PrefixDisk>,
    /// The abliteration sidecar loaded at startup, kept so it can be switched
    /// on and off per request; `None` when the process started without one.
    ablation: Option<Ablation>,
    /// Whether [`Self::ablation`] is applied to the model right now.
    ablation_on: bool,
    /// Split points for the next prefill and the prompt length they were
    /// computed for ([`Self::set_prefill_splits`]).
    prefill_splits: Option<(usize, Vec<usize>)>,
    /// How the next prefill uses the snapshot store ([`Self::set_prefix_use`]).
    prefix_use: PrefixUse,
    /// `TACHYON_PREFILL_TRACE`: one JSON line per prefill chunk.
    trace: Option<PrefillTrace>,
    /// Requests moved aside by [`DecodeGraph::park`], by id.
    parked: HashMap<u64, Parked>,
    next_parked: u64,
    /// A prefill in progress between scheduling steps
    /// ([`DecodeGraph::start_split_prefill`]).
    split_prefill: Option<SplitPrefillJob>,
    /// Resume replay in progress, if any.
    resume_job: Option<ResumeJob>,
}

/// A prefill in progress between chunks: setup done, `at` prompt tokens
/// consumed.
struct PrefillRun {
    tokens: Vec<u32>,
    capture: bool,
    plan: ChunkPlan,
    head: usize,
    at: usize,
    usage: PrefixUse,
    traced: bool,
}

/// How a split prefill turns its last-row logits into the first token.
enum SplitFinish {
    /// Greedy argmax, as [`DecodeGraph::prefill_token`].
    Greedy,
    /// Device sampling with the sampler created at start, as
    /// [`DecodeGraph::prefill_token_sampled`].
    Sampled(DeviceSampler),
    /// DFlash rounds: finish the draft's prefill context, greedy (`None`) or
    /// sampled (`Some`), as [`ModelGraph::prefill_dflash`].
    Dflash(Option<SampleParams>),
}

struct SplitPrefillJob {
    run: PrefillRun,
    finish: SplitFinish,
}

/// A preempted request's replay in progress: prompt prefill chunks first,
/// then the accepted tokens one forward at a time, with no sampling draw.
struct ResumeJob {
    run: PrefillRun,
    generated: Vec<u32>,
    at: usize,
    prompt_done: bool,
    params: Option<SampleParams>,
    drawn: Vec<u32>,
}

impl ModelGraph {
    /// Wrap an already loaded model. Greedy decoding runs one step ahead when
    /// the model supports it.
    pub fn new(model: Model) -> Self {
        let cache = model.new_cache();
        let lookahead = model.device_step_supported();
        let prefix_enabled = std::env::var("TACHYON_PREFIX").map_or(true, |v| v != "0");
        // A fat-free plan picked these to fit its budget (an explicit env
        // value was already part of it).
        let plan = model.fat_free_plan();
        let prefix_slots = std::env::var("TACHYON_PREFIX_SLOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .or(plan.map(|p| p.prefix_slots))
            .unwrap_or(8)
            .max(1);
        let prefill_chunk = prefill_chunk_for(
            std::env::var("TACHYON_PREFILL_CHUNK").ok().as_deref(),
            plan.map(|p| p.prefill_chunk),
        );
        let prefix_every = prefix_every_for(prefill_chunk);
        let prefix_budget = std::env::var("TACHYON_PREFIX_BUDGET")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(131_072);

        Self {
            model,
            cache,
            live_owned: false,
            tokens: Vec::new(),
            ahead: None,
            sampler: None,
            cancel: None,
            lookahead,
            spec: None,
            rounds: None,
            sampled_rounds: std::env::var("TACHYON_DFLASH_SAMPLED").is_ok_and(|v| v.trim() == "1"),
            prefix: Vec::new(),
            tombs: Default::default(),
            report: None,
            prefix_enabled,
            prefix_live: prefix_enabled
                && std::env::var("TACHYON_PREFIX_LIVE").is_ok_and(|v| v.trim() == "1"),
            prefix_slots,
            prefill_chunk,
            prefill_chunk_configured: prefill_chunk,
            prefix_every,
            prefix_budget,

            prefix_hit: 0,
            prefix_disk: None,
            ablation: None,
            ablation_on: false,
            prefill_splits: None,
            prefix_use: PrefixUse::Auto,
            trace: PrefillTrace::from_value(std::env::var_os("TACHYON_PREFILL_TRACE")),
            parked: HashMap::new(),
            next_parked: 1,
            split_prefill: None,
            resume_job: None,
        }
    }

    /// Draft with the MTP head converted into `dir`, at the backend's depth
    /// ([`SpecConfig::for_backend`], `TACHYON_MTP_GAMMA`). Replaces lookahead.
    pub fn enable_mtp(&mut self, dir: impl AsRef<Path>) -> Result<(), Error> {
        let gamma = SpecConfig::for_backend(detect_backend()).mtp_gamma as usize;
        let mtp = Mtp::load(dir, &self.model.cfg)?;
        self.set_mtp(mtp, gamma);
        Ok(())
    }

    /// Draft with `mtp`, `gamma` tokens per step. On the fused path γ = 1
    /// keeps the pipelined pair verification; everything else runs
    /// [`MtpRounds`], adaptive in depth with
    /// `TACHYON_MTP_ADAPTIVE=1` up to `TACHYON_MTP_MAX_GAMMA` (default 4).
    /// Takes effect at the next prefill.
    pub fn set_mtp(&mut self, mtp: Mtp, gamma: usize) {
        self.settle();
        self.spec = None;
        self.rounds = None;
        let gamma = gamma.max(1);
        if self.model.verify_supported() && gamma == 1 {
            let cache = mtp.new_cache();
            self.spec = Some(Spec {
                mtp,
                cache,
                phase: Phase::Idle,
                proposed: 0,
                accepted: 0,
            });
        } else {
            let adaptive = std::env::var("TACHYON_MTP_ADAPTIVE").is_ok_and(|v| v == "1");
            let max_gamma = std::env::var("TACHYON_MTP_MAX_GAMMA")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(4);
            let cost = cost_model(detect_backend(), self.model.verify_supported());
            self.rounds = Some(Rounds {
                inner: Drafter::Mtp(MtpRounds::new(mtp, gamma, max_gamma, adaptive, cost)),
                queue: VecDeque::new(),
                expect: None,
                held: 0,
                ahead: 0,
            });
        }
        self.lookahead = false;
    }

    /// Turn the device-side lookahead on or off (on only where the model's
    /// fused path supports it); benches that switch `Model::set_fused` use it.
    pub fn set_lookahead(&mut self, on: bool) {
        self.settle();
        self.lookahead = on && self.model.device_step_supported();
    }

    /// Draft with the DFlash 2 block draft in `dir` (`TACHYON_DFLASH=dir` at
    /// [`Self::load`]). The draft's context comes from captures of the target's
    /// mixer inputs, recorded by the fused kernels as well as the op-by-op
    /// layers, so a fused model stays fused (with `TACHYON_ROWS_PAD > 0` the
    /// fused decode step and verification both take the batch-invariant
    /// products). Replaces MTP and lookahead; takes effect at the next
    /// prefill.
    pub fn enable_dflash(&mut self, dir: impl AsRef<Path>) -> Result<(), Error> {
        let rounds = DflashRounds::load(dir, &self.model)?;
        self.set_dflash(rounds);
        Ok(())
    }

    /// Draft sampled requests with DFlash rounds too (speculative sampling,
    /// `crate::spec_sample`), from the next prefill on.
    pub fn set_sampled_rounds(&mut self, on: bool) {
        self.sampled_rounds = on;
    }

    /// Draft with `rounds` from the next prefill on.
    pub fn set_dflash(&mut self, rounds: DflashRounds) {
        self.settle();
        self.spec = None;
        self.drop_prefixes(Cause::Cleared);
        self.rounds = Some(Rounds {
            inner: Drafter::Dflash(Box::new(rounds)),
            queue: VecDeque::new(),
            expect: None,
            held: 0,
            ahead: 0,
        });
        self.lookahead = false;
    }

    /// Stop DFlash drafting and hand the draft back. The model keeps the path
    /// it has.
    pub fn take_dflash(&mut self) -> Option<tachyon_model::qwen4::Dflash> {
        self.settle();
        match self.rounds.take() {
            Some(Rounds {
                inner: inner @ Drafter::Dflash(_),
                ..
            }) => inner.into_dflash(),
            other => {
                self.rounds = other;
                None
            }
        }
    }

    /// Reset the per-position acceptance and timing of the active rounds.
    pub fn reset_draft_stats(&mut self) {
        if let Some(r) = &mut self.rounds {
            r.inner.reset_stats();
        }
    }

    /// Stop drafting and hand the head back; greedy steps return to plain
    /// decoding (with lookahead where the model supports it).
    pub fn take_mtp(&mut self) -> Option<Mtp> {
        self.settle();
        let mtp = match (self.spec.take(), self.rounds.take()) {
            (Some(spec), _) => Some(spec.mtp),
            (None, Some(rounds)) => rounds.inner.into_mtp(),
            (None, None) => None,
        };
        self.lookahead = self.model.device_step_supported();
        mtp
    }

    /// `(drafts verified, drafts accepted)` since MTP drafting was enabled.
    pub fn draft_stats(&self) -> Option<(u64, u64)> {
        if let Some(r) = &self.rounds {
            let stats = r.inner.stats();
            return Some((stats.drafted(), stats.emitted() - stats.rounds()));
        }
        self.spec.as_ref().map(|s| (s.proposed, s.accepted))
    }

    /// Per-position acceptance, phase timing and the current depth of
    /// [`MtpRounds`], when they draft.
    pub fn rounds_report(&self) -> Option<(PositionStats, RoundTiming, usize)> {
        self.rounds
            .as_ref()
            .map(|r| (r.inner.stats().clone(), r.inner.timing(), r.inner.gamma()))
    }

    /// What the DFlash round policy did since the last prefill.
    pub fn policy_counters(&self) -> Option<crate::dflash_rounds::PolicyCounters> {
        self.rounds
            .as_ref()
            .and_then(|r| r.inner.counters().cloned())
    }

    /// Load the checkpoint. Call this on the thread that will decode; the
    /// model never leaves it.
    ///
    /// Also caps the MLX cache of freed buffers at `TACHYON_CACHE_LIMIT_MB`
    /// (default 1024): without a cap it keeps the peak of the longest prompt
    /// seen for the life of the process.
    pub fn load(dir: impl AsRef<Path>) -> Result<Self, Error> {
        Self::load_impl(dir.as_ref(), None)
    }

    /// [`Self::load`] with an explicit abliteration sidecar; `None` keeps the
    /// `TACHYON_ABLATION` env fallback. The sidecar is applied after load and
    /// kept, so [`Self::set_ablation_enabled`] can switch it off and on again.
    pub fn load_with_ablation(
        dir: impl AsRef<Path>,
        ablation: Option<&Path>,
    ) -> Result<Self, Error> {
        Self::load_impl(dir.as_ref(), ablation)
    }

    fn load_impl(dir: &Path, ablation: Option<&Path>) -> Result<Self, Error> {
        let mb = std::env::var("TACHYON_CACHE_LIMIT_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1024);
        tachyon_mlx::memory_set_cache_limit(mb << 20);
        tachyon_mlx::wired_limit_from_env();
        let sidecar = ablation.map(Path::to_path_buf).or_else(|| {
            std::env::var_os("TACHYON_ABLATION")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        });
        // A sidecar measured on another checkpoint fails before the weights load.
        if let Some(path) = &sidecar {
            Ablation::check_file(path, dir)?;
        }
        // Load clean (an explicit `None` ignores the env sidecar), then attach
        // the sidecar here so the graph owns a copy it can switch.
        let model = Model::load_dir_with_ablation(dir, None)?;
        let locked = tachyon_mlx::memory_locked_bytes();
        if locked > 0 {
            eprintln!(
                "tachyon: {:.1} GB of weights locked in RAM (TACHYON_MLOCK_WEIGHTS)",
                locked as f64 / 1e9
            );
        }
        let mut graph = Self::new(model);
        graph.prefix_disk = PrefixDisk::from_env(dir, &graph.model.cfg, sidecar.as_deref());
        if let Some(path) = sidecar {
            let dtype = graph.model.compute_dtype()?;
            graph.ablation = Some(Ablation::load(&path, dtype)?);
            graph.set_ablation_enabled(true)?;
        }
        let env = |name| std::env::var_os(name).filter(|v| !v.is_empty());
        let drafter = if let Some(dir) = env("TACHYON_DFLASH") {
            graph.enable_dflash(dir)?;
            true
        } else if let Some(mtp) = env("TACHYON_MTP") {
            graph.enable_mtp(mtp)?;
            true
        } else {
            false
        };
        // A draft model or MTP head is more dense weight under the same budget.
        if drafter && let Some(plan) = graph.model.refit_budget()? {
            if std::env::var_os("TACHYON_PREFIX_SLOTS").is_none() {
                graph.prefix_slots = plan.prefix_slots;
            }
            graph.prefill_chunk = prefill_chunk_for(
                std::env::var("TACHYON_PREFILL_CHUNK").ok().as_deref(),
                Some(plan.prefill_chunk),
            );
            graph.prefix_every = prefix_every_for(graph.prefill_chunk);
            graph.prefill_chunk_configured = graph.prefill_chunk;
        }
        // The model load skipped its expert warm-up for the drafter's refit.
        if drafter {
            graph.model.warm_experts()?;
        }
        Ok(graph)
    }

    /// The sequence consumed so far.
    pub fn sequence(&self) -> &[u32] {
        &self.tokens
    }

    /// Enable/disable prefix reuse for the next prefill; used by the exactness
    /// harness to compare a cached prefix against a full prefill in one graph.
    pub fn set_prefix_enabled(&mut self, enabled: bool) {
        self.prefix_enabled = enabled;
        if !enabled {
            self.drop_prefixes(Cause::Cleared);
        }
    }

    /// Split points of the next prompt, a `prompt_len`-token one, as token
    /// positions (see [`ChunkPlan`]): where its structure lets a later prompt
    /// continue, e.g. right after each assistant header of a chat prompt.
    /// The next prefill takes them; a prompt of another length ignores them
    /// and runs on the plain grid. They change how that prompt is chunked,
    /// so callers must derive them from the prompt alone: the same prompt
    /// always needs the same split points for warm and cold runs to agree.
    pub fn set_prefill_splits(&mut self, prompt_len: usize, splits: Vec<usize>) {
        self.prefill_splits = Some((prompt_len, splits));
    }

    /// How the next prefill uses the prefix snapshot store (see
    /// [`PrefixUse`]); taken by that prefill, the one after is `Auto` again.
    pub fn set_prefix_use(&mut self, prefix_use: PrefixUse) {
        self.prefix_use = prefix_use;
    }

    /// The prefill chunk size in effect.
    pub fn prefill_chunk(&self) -> usize {
        self.prefill_chunk
    }

    /// The split points set for a `len`-token prompt, consumed.
    fn take_prefill_splits(&mut self, len: usize) -> Vec<usize> {
        match self.prefill_splits.take() {
            Some((n, splits)) if n == len => splits,
            _ => Vec::new(),
        }
    }
}

impl ModelGraph {
    /// Forget a step submitted ahead that the caller did not ask for, and stop
    /// drafting until the next prefill.
    fn settle(&mut self) {
        if let Some(ahead) = self.ahead.take() {
            self.cache.rollback(ahead.before);
        }
        if let Some(spec) = &mut self.spec {
            match std::mem::replace(&mut spec.phase, Phase::Idle) {
                Phase::Ready(flight) => {
                    self.cache.rollback(flight.before);
                    let _ = spec.cache.truncate(flight.mtp_len);
                }
                Phase::Queued { back, back_mtp, .. } => {
                    self.cache.rollback(back);
                    let _ = spec.cache.truncate(back_mtp);
                }
                Phase::Idle => {}
            }
        }
        if let Some(r) = &mut self.rounds {
            let keep = (r.held - r.ahead).max(1);
            let _ = r.inner.settle(&self.model, &mut self.cache, keep);
            r.clear();
        }
    }

    fn drafts_dflash(&self) -> bool {
        matches!(
            self.rounds.as_ref().map(|r| &r.inner),
            Some(Drafter::Dflash(_))
        )
    }

    /// Prefill for DFlash rounds: the plain prefill, prefix snapshots and
    /// their reuse included, with the draft's context captured on the way
    /// (from the restored prefix on); then the first token, greedy or drawn
    /// with `params`.
    fn prefill_dflash(
        &mut self,
        tokens: &[u32],
        params: Option<&SampleParams>,
    ) -> Result<u32, Error> {
        let logits = self.prefill_logits_with(tokens, true, &mut None)?;
        let rounds = self.rounds.as_mut().expect("rounds enabled");
        let Drafter::Dflash(d) = &mut rounds.inner else {
            unreachable!("drafts_dflash checked the drafter");
        };
        let first = d.finish_prefill(&logits, params)?;
        rounds.expect = Some(first);
        Ok(first)
    }

    /// Prefill with [`MtpRounds`]: the plain prefill's chunk grid, then the
    /// head over every position, with the caller's cancel flag polled between
    /// chunks. The head needs its own streams of every position, which a
    /// restored prefix snapshot does not carry, so prefix reuse stays off on
    /// this path and the report says so; the plain and DFlash turns still
    /// reuse the snapshots it takes.
    fn prefill_rounds(&mut self, tokens: &[u32]) -> Result<u32, Error> {
        if self.drafts_dflash() {
            return self.prefill_dflash(tokens, None);
        }
        self.ahead = None;
        self.prefix_hit = 0;
        self.live_owned = false;
        self.report = Some(PrefixReport::disabled(tokens.len()));
        let chunk = self.prefill_chunk;
        let cancel = self.cancel.clone();
        let rounds = self.rounds.as_mut().expect("rounds enabled");
        rounds.clear();
        let Drafter::Mtp(mtp) = &mut rounds.inner else {
            unreachable!("prefill_dflash handled the DFlash drafter");
        };
        let first = match mtp.prefill_with(&self.model, &mut self.cache, tokens, chunk, || {
            cancel.as_ref().is_some_and(|f| f.load(Ordering::SeqCst))
        }) {
            Ok(first) => first,
            Err(e) => {
                // The rounds stopped themselves; drop the half prompt like
                // `abort_prefill` does, so nothing decodes from it.
                self.cache = self.model.new_cache();
                self.live_owned = false;
                self.tokens.clear();
                return Err(e);
            }
        };
        rounds.expect = Some(first);
        self.tokens.clear();
        self.tokens.extend_from_slice(tokens);
        self.live_owned = true;
        Ok(first)
    }

    /// [`Self::prefill_rounds`] for a sampled request.
    fn prefill_rounds_sampled(
        &mut self,
        tokens: &[u32],
        params: &SampleParams,
    ) -> Result<u32, Error> {
        if self.drafts_dflash() {
            return self.prefill_dflash(tokens, Some(params));
        }
        self.ahead = None;
        self.prefix_hit = 0;
        self.live_owned = false;
        self.report = Some(PrefixReport::disabled(tokens.len()));
        let chunk = self.prefill_chunk;
        let rounds = self.rounds.as_mut().expect("rounds enabled");
        rounds.clear();
        let first =
            rounds
                .inner
                .prefill_sampled(&self.model, &mut self.cache, tokens, chunk, params)?;
        rounds.expect = Some(first);
        self.tokens.clear();
        self.tokens.extend_from_slice(tokens);
        self.live_owned = true;
        Ok(first)
    }

    /// One greedy step from [`MtpRounds`] for `token`, the caller's next
    /// input: a queued token of the last round, or a new round. `None` when
    /// rounds are off or the caller left the drafted text (drafting then stops
    /// until the next prefill).
    fn step_rounds(&mut self, token: u32) -> Result<Option<u32>, Error> {
        let Some(rounds) = &mut self.rounds else {
            return Ok(None);
        };
        let Some(expect) = rounds.expect else {
            return Ok(None);
        };
        if expect != token {
            // A sampled request goes on with the device sampler.
            let sampler = rounds.inner.take_sampler();
            self.settle();
            if let Some(s) = sampler {
                self.sampler = Some(s.into_device()?);
            }
            return Ok(None);
        }
        self.tokens.push(token);
        if let Some(out) = rounds.queue.pop_front() {
            rounds.ahead -= 1;
            rounds.expect = Some(out);
            return Ok(Some(out));
        }
        let emitted = rounds.inner.round(&self.model, &mut self.cache, token)?;
        rounds.held = emitted.len();
        rounds.ahead = emitted.len() - 1;
        rounds.queue = emitted[1..].iter().copied().collect();
        rounds.expect = Some(emitted[0]);
        Ok(Some(emitted[0]))
    }

    /// Prefill with the MTP head: the main cache and the head's cache both
    /// cover `tokens`, and the head drafts the position after the first
    /// generated token.
    ///
    /// Runs the plain chunked prefill, so its chunk plan, cancel polls and
    /// snapshot capture apply, and collects every piece's streams before the
    /// final mixer for the head. Prefix reuse stays off on this path: a
    /// restored snapshot carries no streams to feed the head, so only a cold
    /// grid can do it; the snapshots this prefill takes remain valid for
    /// plain and DFlash turns, which share the same grid.
    fn prefill_spec(&mut self, tokens: &[u32]) -> Result<u32, Error> {
        if tokens.is_empty() {
            return Err(Error::InvalidConfig("empty prompt".into()));
        }
        self.prefill_splits = None;
        self.prefix_use = PrefixUse::Auto;
        let mut streams = Vec::new();
        let logits = self.prefill_logits_with(tokens, false, &mut Some(&mut streams))?;
        let first = logits.argmax()?.item_i32()? as u32;
        let hidden = match streams.len() {
            1 => streams.remove(0),
            _ => {
                let refs: Vec<&MlxArray> = streams.iter().collect();
                tachyon_mlx::concatenate(&refs, 1)?
            }
        };
        self.report = Some(PrefixReport::disabled(tokens.len()));
        let spec = self.spec.as_mut().expect("spec enabled");
        spec.cache = spec.mtp.new_cache();
        let mut ids = tokens[1..].to_vec();
        ids.push(first);
        let flight = launch(&self.model, &mut self.cache, spec, first, &hidden, &ids)?;
        spec.phase = Phase::Ready(flight);
        Ok(first)
    }

    /// One drafted step for `token`, the caller's next input; `None` when the
    /// drafting state does not expect it.
    fn step_spec(&mut self, token: u32) -> Result<Option<u32>, Error> {
        let outside = SPEC_LAST.with(|c| c.take()).map(|t| t.elapsed());
        if let Some(d) = outside {
            SPEC_SUM.with(|s| s.borrow_mut()[4] += d.as_secs_f64() * 1e3);
        }
        let out = self.step_spec_inner(token);
        SPEC_LAST.with(|c| c.set(Some(std::time::Instant::now())));
        out
    }

    fn step_spec_inner(&mut self, token: u32) -> Result<Option<u32>, Error> {
        let Some(spec) = &mut self.spec else {
            return Ok(None);
        };
        match std::mem::replace(&mut spec.phase, Phase::Idle) {
            Phase::Queued { fed, then, .. } if fed == token => {
                self.tokens.push(token);
                let next = then.next;
                spec.phase = Phase::Ready(then);
                Ok(Some(next))
            }
            Phase::Ready(mut flight) if flight.next == token => {
                let t0 = std::time::Instant::now();
                let [first, second, draft] = read_flight(&flight)?;
                let t1 = std::time::Instant::now();
                self.tokens.push(token);
                spec.proposed += 1;
                if first == draft {
                    spec.accepted += 1;
                    self.cache.resolve_lazy(draft);
                    let back = flight.verified.partial.remove(0);
                    let back_mtp = spec.cache.len;
                    let then = launch(
                        &self.model,
                        &mut self.cache,
                        spec,
                        second,
                        &flight.verified.hidden,
                        &[draft, second],
                    )?;
                    spec.phase = Phase::Queued {
                        fed: draft,
                        back,
                        back_mtp,
                        then,
                    };
                } else {
                    self.cache.rollback(flight.verified.partial.remove(0));
                    let hidden = &flight.verified.hidden;
                    let row =
                        hidden.slice(&[0, 0, 0], &[1, 1, hidden.shape()[2] as i32], &[1, 1, 1])?;
                    let then = launch(&self.model, &mut self.cache, spec, first, &row, &[first])?;
                    spec.phase = Phase::Ready(then);
                }
                spec_profile([t0, t1, std::time::Instant::now()]);
                Ok(Some(first))
            }
            phase => {
                spec.phase = phase;
                self.settle();
                Ok(None)
            }
        }
    }

    /// The value of the greedy token `idx`. With lookahead and `more`, the
    /// step that consumes it is submitted first, so the read waits for `idx`
    /// alone.
    fn greedy_token(&mut self, idx: MlxArray, more: bool) -> Result<u32, Error> {
        let token = self.read_token(idx, more)?;
        if let Some(s) = &mut self.sampler {
            s.record(token);
        }
        Ok(token)
    }

    /// [`Self::greedy_token`] before the sampler hears of the value.
    fn read_token(&mut self, idx: MlxArray, more: bool) -> Result<u32, Error> {
        if !self.lookahead {
            return idx
                .to_vec_i32()?
                .first()
                .map(|v| *v as u32)
                .ok_or_else(|| Error::Mlx("empty argmax".into()));
        }
        if !more {
            return Ok(idx.item_i32()? as u32);
        }
        tachyon_mlx::async_eval(&[&idx])?;
        let before = self.cache.mark()?;
        let submitted = self
            .model
            .step_device(&mut self.cache, &idx)
            .and_then(|logits| select(&mut self.sampler, &logits))
            .and_then(|output| {
                tachyon_mlx::async_eval(&[&output])?;
                Ok(output)
            });
        let token = idx.item_i32()? as u32;
        match submitted {
            Ok(output) => {
                self.cache.resolve_lazy(token);
                self.ahead = Some(Ahead {
                    before,
                    input: token,
                    output,
                });
            }
            Err(_) => self.cache.rollback(before),
        }
        Ok(token)
    }

    /// Snapshot the live cache covering `tokens`, computed under the split
    /// points `splits` (those below its end), as the most recently used
    /// prefix; victims go when the slots or the token budget overflow. A
    /// read-only request stores nothing.
    fn remember_prefix(
        &mut self,
        tokens: &[u32],
        splits: &[usize],
        kind: SnapKind,
        usage: PrefixUse,
        draft: Option<DflashCache>,
    ) {
        if !self.prefix_enabled || tokens.is_empty() || usage == PrefixUse::ReadOnly {
            return;
        }
        let Ok(cache) = self.cache.try_clone() else {
            return;
        };
        let draft = draft.filter(|d| d.len == tokens.len());
        store_for_request(
            &mut self.prefix,
            &mut self.tombs,
            PrefixSnapshot {
                tokens: tokens.to_vec(),
                splits: splits.to_vec(),
                chunk: self.prefill_chunk,
                anchor: kind == SnapKind::Anchor,
                tip: kind == SnapKind::Tip,
                ablated: self.ablation_on,
                cache,
                draft,
            },
            self.prefix_budget,
            self.prefix_slots,
            usage,
        );
    }

    /// `TACHYON_PREFIX_LIVE`: when `tokens` extends the whole sequence the
    /// graph still holds (the previous request's prompt and every token it
    /// fed back), settle that request's speculative state and keep the live
    /// cache as the prefix, with the draft's context if `capture`: an agent's
    /// next turn then prefills only what follows the reply, not the reply
    /// again. Returns the reused length and the draft context.
    ///
    /// Not exact against a cold run: the reply's rows keep the bits of the
    /// steps that decoded them, not a prefill's. Off without the switch, with
    /// the abliteration sidecar on and under probe edits.
    fn live_prefix(
        &mut self,
        tokens: &[u32],
        capture: bool,
    ) -> Result<Option<(usize, Option<DflashCache>)>, Error> {
        let held = self.tokens.len();
        if !self.prefix_live
            || held == 0
            || tokens.len() <= held
            || self.ablation_on
            || !tachyon_model::probe::edits().is_empty()
            || !tokens.starts_with(&self.tokens)
        {
            return Ok(None);
        }
        self.settle();
        if self.cache.len != held {
            return Ok(None);
        }
        let draft = match dflash_of(&mut self.rounds, capture) {
            Some(d) => d.live_context(held)?,
            None => None,
        };
        Ok(Some((held, draft)))
    }

    /// Make snapshot `i` the most recently used.
    fn touch_prefix(&mut self, i: usize) {
        let snap = self.prefix.remove(i);
        self.prefix.push(snap);
    }

    fn cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|f| f.load(Ordering::SeqCst))
    }

    /// Leave a cancelled prefill: wait for the chunk still in flight, then
    /// drop the partial live cache and the sequence record, so nothing
    /// decodes from half a prompt. Snapshots already stored are untouched.
    fn abort_prefill(&mut self, pending: Option<MlxArray>) -> Result<MlxArray, Error> {
        if let Some(prev) = pending {
            // A timeout of the in-flight chunk clears the store and
            // surfaces (see settle_aborted_prefill); other eval errors
            // are swallowed into the cancel below.
            if let Err(e) = settle_aborted_prefill(&mut self.prefix, &mut self.tombs, prev.eval()) {
                self.discard_prefill_state();
                return Err(e);
            }
        }
        self.cache = self.model.new_cache();
        self.live_owned = false;
        self.tokens.clear();
        Err(Error::Cancelled)
    }

    /// The checkpoint identity under the current runtime state, or `None`
    /// when snapshots must not touch the disk (no store, interventions on).
    fn disk_identity(&self, chunk: usize) -> Option<u64> {
        let disk = self.prefix_disk.as_ref()?;
        if !tachyon_model::probe::edits().is_empty() {
            return None;
        }
        Some(disk.identity(
            self.ablation_on,
            self.model.fused(),
            self.model.cfg.top_k,
            chunk,
        ))
    }

    /// Replace the live cache with the longest stored snapshot that `plan`
    /// continues from (a prefix of `tokens` on a plan boundary with the same
    /// split points below it) and longer than `longer_than`; returns its
    /// token count.
    fn restore_from_disk(
        &mut self,
        tokens: &[u32],
        plan: &ChunkPlan,
        longer_than: usize,
    ) -> Option<usize> {
        let ident = self.disk_identity(plan.chunk())?;
        let disk = self.prefix_disk.as_mut()?;
        let (len, key) = disk.best(ident, tokens, plan, longer_than)?;
        let below = plan.splits_below(len);
        let restored = disk.load(&self.model.cfg, ident, tokens, below, len, key)?;
        self.cache = restored.cache;
        Some(restored.tokens)
    }

    fn prefill_logits(&mut self, tokens: &[u32]) -> Result<MlxArray, Error> {
        self.prefill_logits_with(tokens, false, &mut None)
    }

    /// The plain prefill (chunk plan, prefix snapshots and their reuse);
    /// with `capture`, every piece also feeds the DFlash draft's context,
    /// which starts at the restored prefix ([`DflashRounds::start_prefill`]).
    /// With `hidden`, every piece's streams before the final mixer are
    /// appended to it instead (the MTP head's input), which turns prefix
    /// reuse off: a restored snapshot carries no streams to feed the head
    /// ([`Self::prefill_spec`]).
    fn prefill_logits_with(
        &mut self,
        tokens: &[u32],
        capture: bool,
        hidden: &mut Option<&mut Vec<MlxArray>>,
    ) -> Result<MlxArray, Error> {
        let mut run = self.prefill_begin(tokens, capture, hidden.is_none())?;
        self.prefill_advance(&mut run, usize::MAX, hidden)?
            .ok_or_else(|| Error::Mlx("unbounded prefill stopped between chunks".into()))
    }

    /// Prefix lookup, cache reservation and the trace header for a prefill of
    /// `tokens`; returns the chunk grid and where to start it.
    fn prefill_begin(
        &mut self,
        tokens: &[u32],
        capture: bool,
        reuse: bool,
    ) -> Result<PrefillRun, Error> {
        if tokens.is_empty() {
            return Err(Error::InvalidConfig("empty prompt".into()));
        }
        self.live_owned = false;
        let live = match reuse {
            true => self.live_prefix(tokens, capture)?,
            false => None,
        };
        self.ahead = None;
        let usage = std::mem::take(&mut self.prefix_use);
        if let Some(spec) = &mut self.spec {
            spec.phase = Phase::Idle;
        }
        if let Some(rounds) = &mut self.rounds {
            rounds.inner.stop();
            rounds.clear();
        }
        let split = tokens.len() - 1;
        let traced = self.trace.is_some();
        let started = traced.then(PrefillTrace::start);
        let plan = ChunkPlan::new(
            split,
            self.prefill_chunk,
            &self.take_prefill_splits(tokens.len()),
        );
        // Longest reusable prefix snapshot: its cache covers `prefix_len`
        // tokens, so only the suffix is prefilled. A chat prompt continues
        // from the previous prompt's generation header (a split point), the
        // same prompt again from its last split or tail-grid boundary.
        //
        // Only a snapshot on a boundary of this prompt's plan, computed under
        // the same split points below it, continues with the chunks a cold
        // run takes. A row computed in a chunk of another extent has other
        // bits: MoE switches between `gather_qmv` and `gather_qmm_rhs` at 128
        // rows and the QSA top-k order follows the chunk end.
        let mut prefix_len = 0usize;
        let mut done = false;
        let mut source = "none";
        let mut hit_draft: Option<DflashCache> = None;
        let mut hit_kind = HitKind::None;
        let (store_snapshots, store_tokens) = (
            self.prefix.len(),
            self.prefix.iter().map(|s| s.tokens.len()).sum::<usize>(),
        );
        if let Some((len, draft)) = live {
            prefix_len = len;
            self.prefix_hit = len;
            hit_kind = HitKind::Live;
            hit_draft = draft;
            done = true;
            source = "live";
        } else if reuse && self.prefix_enabled && split > 0 {
            if let Some(i) = self.prefix.iter().position(|s| {
                s.anchor
                    && s.ablated == self.ablation_on
                    && s.tokens.len() < tokens.len()
                    && tokens.starts_with(&s.tokens)
            }) {
                self.touch_prefix(i);
            }
            let snaps: Vec<SnapMeta> = self.prefix.iter().map(PrefixSnapshot::meta).collect();
            if let Some(i) = prefix_hit_in_mode(&snaps, self.ablation_on, tokens, &plan) {
                self.touch_prefix(i);
                let snap = self.prefix.last().expect("touched");
                self.cache = snap.cache.try_clone()?;
                hit_draft = snap.draft.clone();
                prefix_len = snap.tokens.len();
                hit_kind = snap.kind().hit_kind();
                self.prefix_hit = prefix_len;
                done = true;
                source = "ram";
            }
            if let Some(len) = self.restore_from_disk(tokens, &plan, prefix_len) {
                prefix_len = len;
                self.prefix_hit = len;
                let kind = if len == plan.first_split() {
                    SnapKind::Anchor
                } else {
                    SnapKind::at(&plan, len)
                };
                // The disk keeps no draft context.
                hit_draft = None;
                self.remember_prefix(&tokens[..len], plan.splits_below(len), kind, usage, None);
                hit_kind = HitKind::Disk;
                done = true;
                source = "disk";
            }
        }
        {
            // Judged against the store as it was before this prefill took
            // its own snapshots (a restored snapshot is in it now: it counts
            // as a candidate and as the hit).
            let cands: Vec<Cand> = self
                .prefix
                .iter()
                .filter(|s| s.ablated == self.ablation_on)
                .map(|s| Cand {
                    tokens: &s.tokens,
                    splits: &s.splits,
                    chunk: s.chunk,
                })
                .collect();
            let verdict = classify(
                self.prefix_enabled,
                &cands,
                &self.tombs[self.ablation_on as usize],
                tokens,
                &plan,
                prefix_len,
            );
            self.report = Some(PrefixReport {
                prompt_tokens: tokens.len(),
                hit_tokens: prefix_len,
                hit_kind,
                verdict,
                store_snapshots,
                store_tokens,
            });
        }
        if !done {
            self.cache = self.model.new_cache();
            self.prefix_hit = 0;
        }
        if let Some(d) = dflash_of(&mut self.rounds, capture) {
            d.start_prefill_from(tokens, if done { prefix_len } else { 0 }, hit_draft);
        }
        // Reserve full-attention KV for the whole prompt plus decode headroom
        // once: prefill chunks then write in place instead of growing (and
        // copying) the buffers every chunk. A restored snapshot shares its
        // prefix blocks; appending past its end copies only a shared tail
        // block (copy-on-write), never aliases the live buffer.
        self.cache
            .reserve(tokens.len() + tachyon_model::qwen4::cache::KV_DECODE_HEADROOM);
        self.live_owned = true;
        // `mlx_lm.generate.generate_step` prefills every prompt token but the
        // last in one chunk, then runs the last token through the 1-token step
        // (`while total - processed > 1`). The cache state is the same, but
        // that last row's attention uses a 1-row query, and its logits pick the
        // first generated token; the parity run must split at the same place.
        // Folding it into the chunk changes the token hash (measured), so the
        // split stays.
        let head = tokens.len() - 1;
        // Snapshots sit on plan boundaries, and a warm run takes the plan's
        // chunks from there, the ones a cold run takes. A reused row
        // therefore keeps the exact bits a cold run would give it (a suffix
        // prefill in different-sized chunks does not).
        if let (Some(trace), Some(t0)) = (self.trace.as_mut(), started) {
            trace.begin(tokens.len(), &plan, prefix_len, source, t0);
        }
        Ok(PrefillRun {
            tokens: tokens.to_vec(),
            capture,
            plan,
            head,
            at: if done { prefix_len } else { 0 },
            usage,
            traced,
        })
    }

    /// Advance `run` by at most `budget` prompt tokens (at least one chunk):
    /// `None` while chunks remain (the graph is settled between chunks), the
    /// last-row logits once the last token's step is done.
    fn prefill_advance(
        &mut self,
        run: &mut PrefillRun,
        budget: usize,
        hidden: &mut Option<&mut Vec<MlxArray>>,
    ) -> Result<Option<MlxArray>, Error> {
        let logits = if run.head == 0 {
            // A one-token prompt: the token is the step.
            prefill_forward(
                &self.model,
                &mut self.cache,
                &run.tokens,
                dflash_of(&mut self.rounds, run.capture),
                hidden,
            )?
        } else {
            // The previous chunk's last-row logits: computed after every layer
            // of that chunk, so waiting on them waits for the whole chunk
            // without holding a handle on any cache buffer.
            let mut pending: Option<MlxArray> = None;
            let mut submitted: Option<Instant> = None;
            let mut spent = 0usize;
            while let Some(chunk) = run.plan.next_chunk(run.at) {
                // The budget counts prompt tokens: a chunk is never split
                // (its extent decides the bits), so the first chunk always
                // runs and later ones only while they fit.
                if spent > 0 && spent + chunk.len() > budget {
                    break;
                }
                if self.cancelled() {
                    return self.abort_prefill(pending).map(|_| None);
                }
                let t0 = run.traced.then(Instant::now);
                let at = run.at;
                let end = chunk.end;
                let row = prefill_forward(
                    &self.model,
                    &mut self.cache,
                    &run.tokens[at..end],
                    dflash_of(&mut self.rounds, run.capture),
                    hidden,
                )?;
                // This chunk's PLE rows were read while its graph was built.
                // Start reading the next chunk's (or the last token's) now,
                // so they arrive while the GPU runs this one. Issued after
                // the build, not before: a read of the next chunk racing this
                // chunk's own misses would only slow the critical path.
                let next = run.plan.next_chunk(end).map_or(run.head + 1, |c| c.end);
                if let Err(e) = self.model.prefetch_ple(&run.tokens, end, next) {
                    // Only a warm-up: the chunk's own gather reads any row
                    // the prefetch missed, and reports a real error.
                    eprintln!("tachyon: PLE prefetch failed: {e}");
                }
                // This chunk's graph was built while the previous one ran.
                // Wait for that one before submitting: an in-flight chunk
                // still holds the attention buffers, and the update would
                // copy them instead of writing in place. Per-chunk evaluation
                // also bounds the peak: at 50k tokens (interleaved A/B) a
                // whole-prompt graph peaks at 30.0 GB against 24.7 GB, at the
                // same prefill time within run-to-run drift.
                if let Some(prev) = pending.take() {
                    prev.eval()?;
                    if let Some(t) = submitted {
                        crate::nice::prefill_chunk(t.elapsed());
                    }
                }
                let arrays = self.cache.arrays();
                let mut refs: Vec<&MlxArray> = arrays.iter().collect();
                refs.push(&row);
                tachyon_mlx::async_eval(&refs)?;
                submitted = Some(Instant::now());
                drop(refs);
                drop(arrays);
                // A traced prefill times each chunk to its end.
                if t0.is_some() {
                    row.eval()?;
                }
                pending = Some(row);
                run.at = end;
                // The last split point (a chat prompt's generation header) is
                // where the next turn continues, the tail-grid boundary where
                // a raw prompt's next turn (and the same prompt again) does;
                // the first split is a system prefix other sessions share, and
                // sparse crossings of `prefix_every` serve requests that share
                // only the start of a session. Other split points get no
                // snapshot: each would spend the store's token budget and slots
                // on another prefix (its blocks are already shared in the pool).
                // A hit stores too, so later turns of the same session reuse
                // what this turn prefilled.
                let snapshot = if run.plan.snapshot_after(&chunk, self.prefix_every) {
                    let s0 = t0.map(|_| Instant::now());
                    let kind = SnapKind::at(&run.plan, end);
                    let draft =
                        dflash_of(&mut self.rounds, run.capture).map(|d| d.context().clone());
                    self.remember_prefix(
                        &run.tokens[..end],
                        run.plan.splits_below(end),
                        kind,
                        run.usage,
                        draft,
                    );
                    s0.map(|s0| (end, self.snapshot_bytes(end), ms_since(s0)))
                } else {
                    None
                };
                if let (Some(trace), Some(t0)) = (self.trace.as_mut(), t0) {
                    trace.chunk("chunk", chunk.start, chunk.len(), t0, snapshot);
                }
                spent += chunk.len();
            }
            if run.plan.next_chunk(run.at).is_some() {
                // More chunks: settle the one in flight before handing the
                // graph back, so a parked decode step runs between chunks.
                if let Some(prev) = pending.take() {
                    prev.eval()?;
                    if let Some(t) = submitted {
                        crate::nice::prefill_chunk(t.elapsed());
                    }
                }
                return Ok(None);
            }
            if self.cancelled() {
                return self.abort_prefill(pending).map(|_| None);
            }
            drop(pending);
            let t0 = run.traced.then(Instant::now);
            let logits = prefill_forward(
                &self.model,
                &mut self.cache,
                &run.tokens[run.head..],
                dflash_of(&mut self.rounds, run.capture),
                hidden,
            )?;
            if let (Some(trace), Some(t0)) = (self.trace.as_mut(), t0) {
                logits.eval()?;
                trace.chunk("step", run.head, 1, t0, None);
            }
            logits
        };
        let last = last_row_array(&logits, 1)?;
        self.tokens.clear();
        self.tokens.extend_from_slice(&run.tokens);
        Ok(Some(last))
    }

    /// Turn a split prefill's last-row logits into its first token, as the
    /// matching [`DecodeGraph`] prefill call does.
    fn finish_split_prefill(
        &mut self,
        finish: SplitFinish,
        logits: MlxArray,
    ) -> Result<u32, Error> {
        match finish {
            SplitFinish::Greedy => {
                let idx = logits.argmax()?;
                self.greedy_token(idx, true)
            }
            SplitFinish::Sampled(sampler) => {
                self.sampler = Some(sampler);
                let idx = select(&mut self.sampler, &logits)?;
                self.greedy_token(idx, true)
            }
            SplitFinish::Dflash(params) => {
                let rounds = self.rounds.as_mut().expect("rounds enabled");
                let Drafter::Dflash(d) = &mut rounds.inner else {
                    unreachable!("split prefill checked the drafter");
                };
                let first = d.finish_prefill(&logits, params.as_ref())?;
                rounds.expect = Some(first);
                Ok(first)
            }
        }
    }
}

/// Drop the tips of mode `ablated` that `tokens` extends: the main turn that
/// stores its new tip continues from the old one no more, and a stream holds
/// one tip, not two ~90K ones.
fn drop_extended_tips<C>(store: &mut Vec<PrefixSnapshot<C>>, ablated: bool, tokens: &[u32]) {
    store.retain(|s| {
        !(s.tip
            && s.ablated == ablated
            && s.tokens.len() < tokens.len()
            && tokens.starts_with(&s.tokens))
    });
}

/// Drop every stored snapshot and tombstone each one. A command-buffer
/// timeout retry starts from an empty store, not from the store as the
/// failed attempt found it: that attempt stored snapshots while its
/// chunks were still running (`remember_prefix` follows `async_eval`),
/// and a length slice cannot tell them apart from older ones, because a
/// `Main` turn replaces the tip it extends and a full store evicts to
/// make room, so the length need not grow. A surviving snapshot could
/// hold buffers of the command buffer that timed out and sit on a
/// boundary of the retry's halved plan. The cost is every session's RAM
/// reuse: later requests miss until the store repopulates (the tombstones
/// say why); the retry re-stores what it recomputes, in its own chunk.
fn clear_prefix_store<C>(store: &mut Vec<PrefixSnapshot<C>>, tombs: &mut [Tombs; 2]) {
    for s in store.drain(..) {
        tombs[s.ablated as usize].push(&s.tokens, &s.splits, Cause::Cleared);
    }
}

/// The disk identity a snapshot persists under, or `None` when it must not
/// persist: only snapshots computed in the configured chunk persist. A
/// shrunk retry's rows are readable only by another retry at that size,
/// and their files would spend the disk budget evicting usable ones.
fn snapshot_disk_identity(
    disk: &PrefixDisk,
    ablated: bool,
    fused: bool,
    top_k: usize,
    configured: usize,
    snap_chunk: usize,
) -> Option<u64> {
    if snap_chunk != configured {
        return None;
    }
    Some(disk.identity(ablated, fused, top_k, snap_chunk))
}

/// The persist candidate: the longest snapshot of mode `ablated` computed
/// in the configured chunk (the anchor head when `anchor_only`), skipping
/// index `skip`.
fn persist_candidate(
    snaps: &[SnapMeta],
    ablated: bool,
    configured: usize,
    anchor_only: bool,
    skip: Option<usize>,
) -> Option<usize> {
    snaps
        .iter()
        .enumerate()
        .filter(|(i, s)| {
            s.ablated == ablated
                && s.chunk == configured
                && (!anchor_only || s.anchor)
                && Some(*i) != skip
        })
        .max_by_key(|(_, s)| s.tokens.len())
        .map(|(i, _)| i)
}

/// Settle a cancelled prefill's in-flight chunk: a command-buffer timeout
/// clears the store (its snapshots may hold the dead buffer's rows) and
/// surfaces; any other outcome is swallowed into the cancel.
fn settle_aborted_prefill<C>(
    store: &mut Vec<PrefixSnapshot<C>>,
    tombs: &mut [Tombs; 2],
    eval: Result<(), Error>,
) -> Result<(), Error> {
    match eval {
        Err(e) if e.is_command_buffer_timeout() => {
            eprintln!(
                "tachyon: GPU command-buffer timeout in a cancelled prefill; clearing the prefix store"
            );
            clear_prefix_store(store, tombs);
            Err(e)
        }
        _ => Ok(()),
    }
}

/// The persist choice: where `persist_prefix` writes and under what
/// identity — the candidate of [`persist_candidate`] keyed by
/// [`snapshot_disk_identity`], so selection and identity cannot drift.
fn persist_choice(
    snaps: &[SnapMeta],
    disk: &PrefixDisk,
    fused: bool,
    top_k: usize,
    configured: usize,
    ablated: bool,
    anchor_only: bool,
    skip: Option<usize>,
) -> Option<(usize, u64)> {
    let i = persist_candidate(snaps, ablated, configured, anchor_only, skip)?;
    let ident = snapshot_disk_identity(disk, ablated, fused, top_k, configured, snaps[i].chunk)?;
    Some((i, ident))
}

/// Whether `snap`'s file is on disk. Only snapshots computed in the
/// configured chunk are ever written there, so only they can be on disk;
/// `shed` drops a RAM snapshot only when this holds.
fn snapshot_on_disk(
    disk: &PrefixDisk,
    fused: bool,
    top_k: usize,
    configured: usize,
    snap: &SnapMeta,
) -> bool {
    snapshot_disk_identity(disk, snap.ablated, fused, top_k, configured, snap.chunk)
        .is_some_and(|id| disk.contains(id, snap.tokens, snap.splits))
}

/// The store and sequence reset of a discarded prefill: clear
/// (tombstoning) every snapshot and forget the held sequence. The retry
/// path's safety rests on this running on every discard.
fn discard_prefill_scoped<C>(
    store: &mut Vec<PrefixSnapshot<C>>,
    tombs: &mut [Tombs; 2],
    tokens: &mut Vec<u32>,
    prefix_hit: &mut usize,
) {
    clear_prefix_store(store, tombs);
    tokens.clear();
    *prefix_hit = 0;
}
/// [`store_snapshot`] as `usage` allows: a read-only request stores nothing, a
/// main turn's tip replaces the tip it extended.
fn store_for_request<C>(
    store: &mut Vec<PrefixSnapshot<C>>,
    tombs: &mut [Tombs; 2],
    snap: PrefixSnapshot<C>,
    budget: usize,
    slots: usize,
    usage: PrefixUse,
) {
    match usage {
        PrefixUse::ReadOnly => return,
        PrefixUse::Main if snap.tip => drop_extended_tips(store, snap.ablated, &snap.tokens),
        PrefixUse::Main => {}
        PrefixUse::Auto => {
            let rules: (fn(&[SnapMeta]) -> usize, fn(&[SnapMeta]) -> usize) =
                (prefix_budget_victim_undeclared, prefix_victim_undeclared);
            return store_snapshot_with(store, tombs, snap, budget, slots, rules);
        }
    }
    store_snapshot(store, tombs, snap, budget, slots);
}

/// Put `snap` in `store` as the most recently used snapshot (replacing one
/// for the same mode, tokens and split points), then drop victims while the token
/// `budget` or the `slots` overflow. Dropped snapshots go to `tombs`.
fn store_snapshot<C>(
    store: &mut Vec<PrefixSnapshot<C>>,
    tombs: &mut [Tombs; 2],
    snap: PrefixSnapshot<C>,
    budget: usize,
    slots: usize,
) {
    store_snapshot_with(
        store,
        tombs,
        snap,
        budget,
        slots,
        (prefix_budget_victim, prefix_victim),
    );
}

/// [`store_snapshot`] with the victim rules given (`(over budget, over slots)`),
/// so a test can replay a sequence under the rules of an earlier build.
fn store_snapshot_with<C>(
    store: &mut Vec<PrefixSnapshot<C>>,
    tombs: &mut [Tombs; 2],
    snap: PrefixSnapshot<C>,
    budget: usize,
    slots: usize,
    victims: (fn(&[SnapMeta]) -> usize, fn(&[SnapMeta]) -> usize),
) {
    tombs[snap.ablated as usize].forget(&snap.tokens, &snap.splits);
    if let Some(i) = store.iter().position(|s| {
        s.ablated == snap.ablated && s.tokens == snap.tokens && s.splits == snap.splits
    }) {
        store.remove(i);
    }
    store.push(snap);
    while store.len() > 1 {
        let snaps: Vec<SnapMeta> = store.iter().map(PrefixSnapshot::meta).collect();
        let total: usize = snaps.iter().map(|s| s.tokens.len()).sum();
        let victim = if total > budget {
            victims.0(&snaps)
        } else if snaps.len() > slots {
            victims.1(&snaps)
        } else {
            break;
        };
        let gone = store.remove(victim);
        tombs[gone.ablated as usize].push(&gone.tokens, &gone.splits, Cause::Budget);
    }
}

/// The snapshot a prompt continues from: the longest strict prefix of
/// `tokens` that `plan` continues bit-exactly, i.e. that ends on a boundary of
/// `plan` and was computed under the same split points below its end
/// ([`ChunkPlan::continues`]). Any other state computed some rows in a chunk
/// of another extent than a cold run gives them: MoE switches between
/// `gather_qmv` and `gather_qmm_rhs` at 128 rows and the QSA top-k order
/// follows the chunk end, so a hit from there changes the bits.
fn prefix_hit(snaps: &[SnapMeta], tokens: &[u32], plan: &ChunkPlan) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, snap) in snaps.iter().enumerate() {
        let len = snap.tokens.len();
        if len < tokens.len()
            && plan.continues(len, snap.splits, snap.chunk)
            && tokens.starts_with(snap.tokens)
            && best.is_none_or(|b| len > snaps[b].tokens.len())
        {
            best = Some(i);
        }
    }
    best
}

/// [`prefix_hit`] over the snapshots of one ablation mode; the index is into
/// `snaps`.
fn prefix_hit_in_mode(
    snaps: &[SnapMeta],
    ablated: bool,
    tokens: &[u32],
    plan: &ChunkPlan,
) -> Option<usize> {
    let idx: Vec<usize> = (0..snaps.len())
        .filter(|&i| snaps[i].ablated == ablated)
        .collect();
    let same: Vec<SnapMeta> = idx.iter().map(|&i| snaps[i]).collect();
    prefix_hit(&same, tokens, plan).map(|i| idx[i])
}

/// Whether a longer snapshot extends `snaps[i]` (it is a middle of a session).
fn extended(snaps: &[SnapMeta], i: usize) -> bool {
    let tokens = snaps[i].tokens;
    snaps.iter().enumerate().any(|(j, s)| {
        j != i
            && s.ablated == snaps[i].ablated
            && s.tokens.len() > tokens.len()
            && s.tokens.starts_with(tokens)
    })
}

/// Eviction order of the older snapshots (the newest is always kept):
/// 1. sparse crossings that a longer snapshot extends (middles of a session),
/// 2. any other crossing,
/// 2. tips, least recently used first,
/// 3. anchors, least recently used first.
///
/// A tip is not a middle merely because a longer snapshot extends it. An agent
/// client sends side requests on the conversation (title, composer prediction)
/// whose prompt is the main prompt plus the assistant answer and a different
/// tail; their tip extends the main tip, yet the next main turn continues from
/// the main tip, never from the side request's. Dropping the main tip as an
/// "extended middle" made a recorded turn fall back to the
/// system-prefix anchor (32 076 of 42 216 tokens). A tip is judged by use,
/// not by what extends it: a request that declares itself a side request
/// ([`PrefixUse::ReadOnly`]) stores no tip at all, and a declared main turn
/// replaces the tip it extended ([`drop_extended_tips`]). The anchor outranks
/// the tips: it is the one snapshot every session shares, and losing it (it
/// was the least recently used of three above ~83K context) re-prefills the
/// system prefix and the whole tail.
fn eviction_rank(snaps: &[SnapMeta], i: usize) -> u8 {
    rank_with(snaps, i, 3)
}

/// [`eviction_rank`] for a request that did not declare its role
/// ([`PrefixUse::Auto`]): the anchor ranks with the tips. An undeclared side
/// request stores its own tip; with the anchor above the tips the main tip
/// would be the victim at the next overflow, so such a client keeps the
/// ranking that predates the declaration.
fn eviction_rank_undeclared(snaps: &[SnapMeta], i: usize) -> u8 {
    rank_with(snaps, i, 2)
}

fn rank_with(snaps: &[SnapMeta], i: usize, anchor: u8) -> u8 {
    let s = &snaps[i];
    if s.anchor {
        anchor
    } else if s.tip {
        2
    } else if extended(snaps, i) {
        0
    } else {
        1
    }
}

/// The snapshot to evict when the slots overflow, `snaps` in LRU order (oldest
/// first, the newest is kept): the lowest [`eviction_rank`], the oldest among
/// equals.
fn prefix_victim(snaps: &[SnapMeta]) -> usize {
    victim_by(snaps, eviction_rank)
}

/// [`prefix_victim`] under [`eviction_rank_undeclared`].
fn prefix_victim_undeclared(snaps: &[SnapMeta]) -> usize {
    victim_by(snaps, eviction_rank_undeclared)
}

fn victim_by(snaps: &[SnapMeta], rank: fn(&[SnapMeta], usize) -> u8) -> usize {
    let older = snaps.len().saturating_sub(1);
    (0..older).min_by_key(|&i| (rank(snaps, i), i)).unwrap_or(0)
}

/// The snapshot to evict when the stored snapshots exceed the token budget
/// (the newest is kept): by [`eviction_rank`]; among crossings the longest (the
/// costliest; the short early ones are cheap and are boundaries other requests
/// share), among tips, then among anchors, the least recently used.
fn prefix_budget_victim(snaps: &[SnapMeta]) -> usize {
    budget_victim_by(snaps, eviction_rank)
}

/// [`prefix_budget_victim`] under [`eviction_rank_undeclared`].
fn prefix_budget_victim_undeclared(snaps: &[SnapMeta]) -> usize {
    budget_victim_by(snaps, eviction_rank_undeclared)
}

fn budget_victim_by(snaps: &[SnapMeta], rank_of: fn(&[SnapMeta], usize) -> u8) -> usize {
    let older = snaps.len().saturating_sub(1);
    (0..older)
        .min_by_key(|&i| {
            let rank = rank_of(snaps, i);
            let order = if rank <= 1 {
                usize::MAX - snaps[i].tokens.len()
            } else {
                i
            };
            (rank, order, i)
        })
        .unwrap_or(0)
}

impl DecodeGraph for ModelGraph {
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Error> {
        self.prefill_logits(tokens)?.to_vec_f32()
    }

    fn prefill_token(&mut self, tokens: &[u32]) -> Result<u32, Error> {
        self.sampler = None;
        if self.spec.is_some() {
            return self.prefill_spec(tokens);
        }
        if self.rounds.is_some() {
            return self.prefill_rounds(tokens);
        }
        let idx = self.prefill_logits(tokens)?.argmax()?;
        self.greedy_token(idx, true)
    }

    fn set_cancel(&mut self, flag: Option<Arc<AtomicBool>>) {
        self.cancel = flag;
    }

    fn split_prefill_supported(&self) -> bool {
        self.spec.is_none()
            && !matches!(
                self.rounds.as_ref().map(|r| &r.inner),
                Some(Drafter::Mtp(_))
            )
    }

    fn start_split_prefill(
        &mut self,
        tokens: &[u32],
        params: Option<&SampleParams>,
    ) -> Result<bool, Error> {
        if !self.split_prefill_supported() {
            return Ok(false);
        }
        self.sampler = None;
        let dflash = self.drafts_dflash();
        let (capture, finish) = match params {
            None => {
                if dflash {
                    (true, SplitFinish::Dflash(None))
                } else {
                    (false, SplitFinish::Greedy)
                }
            }
            Some(p) => {
                if self.sampled_rounds
                    && dflash
                    && self.rounds.as_ref().is_some_and(|r| r.inner.samples(p))
                {
                    (true, SplitFinish::Dflash(Some(*p)))
                } else {
                    // As `prefill_token_sampled`: the sampler is created before
                    // the prefill and fails early on bad parameters.
                    (false, SplitFinish::Sampled(DeviceSampler::new(*p)?))
                }
            }
        };
        let run = self.prefill_begin(tokens, capture, true)?;
        self.split_prefill = Some(SplitPrefillJob { run, finish });
        Ok(true)
    }

    fn step_split_prefill(&mut self, budget: usize) -> Result<SplitPrefill, Error> {
        let mut job = self
            .split_prefill
            .take()
            .ok_or_else(|| Error::InvalidConfig("no split prefill in progress".into()))?;
        let mut hidden: Option<&mut Vec<MlxArray>> = None;
        match self.prefill_advance(&mut job.run, budget, &mut hidden)? {
            None => {
                self.split_prefill = Some(job);
                Ok(SplitPrefill::Pending)
            }
            Some(logits) => Ok(SplitPrefill::Done(
                self.finish_split_prefill(job.finish, logits)?,
            )),
        }
    }

    fn set_prefill_splits(&mut self, prompt_len: usize, splits: Vec<usize>) {
        self.prefill_splits = Some((prompt_len, splits));
    }

    fn set_prefix_use(&mut self, prefix_use: PrefixUse) {
        ModelGraph::set_prefix_use(self, prefix_use);
    }

    fn shrink_prefill_chunk(&mut self) -> bool {
        if self.prefill_chunk > 1 {
            self.prefill_chunk = self.prefill_chunk.div_ceil(2);
            true
        } else {
            false
        }
    }

    fn discard_prefill_state(&mut self) {
        self.split_prefill = None;
        self.resume_job = None;
        self.ahead = None;
        self.sampler = None;
        if let Some(spec) = &mut self.spec {
            spec.phase = Phase::Idle;
        }
        if let Some(rounds) = &mut self.rounds {
            rounds.inner.stop();
            rounds.clear();
        }
        discard_prefill_scoped(
            &mut self.prefix,
            &mut self.tombs,
            &mut self.tokens,
            &mut self.prefix_hit,
        );
        self.cache = self.model.new_cache();
        self.live_owned = false;
    }

    fn prefill_chunk(&self) -> usize {
        self.prefill_chunk
    }

    fn restore_prefill_chunk(&mut self) {
        self.prefill_chunk = self.prefill_chunk_configured;
    }

    fn device_sampling_supported(&self) -> bool {
        self.spec.is_none()
    }

    fn prefill_token_sampled(
        &mut self,
        tokens: &[u32],
        params: &SampleParams,
    ) -> Result<u32, Error> {
        if self.spec.is_some() {
            return Err(Error::InvalidConfig(
                "device sampling does not combine with MTP drafting".into(),
            ));
        }
        self.sampler = None;
        if self.sampled_rounds
            && self
                .rounds
                .as_ref()
                .is_some_and(|r| r.inner.samples(params))
        {
            return self.prefill_rounds_sampled(tokens, params);
        }
        let sampler = DeviceSampler::new(*params)?;
        let logits = self.prefill_logits(tokens)?;
        self.sampler = Some(sampler);
        let idx = select(&mut self.sampler, &logits)?;
        self.greedy_token(idx, true)
    }

    fn set_sampling_penalties(&mut self, presence: f32, frequency: f32) -> Result<(), Error> {
        // The step submitted ahead drew a token the caller has not read yet.
        let in_flight = self.ahead.as_ref().map(|a| &a.output);
        match self.sampler.as_mut() {
            Some(s) => s.set_penalties(presence, frequency, in_flight),
            // Sampled DFlash rounds keep their counts on the host.
            None if self
                .rounds
                .as_mut()
                .is_some_and(|r| r.inner.set_penalties(presence, frequency)) =>
            {
                Ok(())
            }
            None => Err(Error::InvalidConfig("no device sampler is active".into())),
        }
    }

    fn decode(&mut self, token: u32) -> Result<Vec<f32>, Error> {
        if self.tokens.is_empty() {
            return Err(Error::InvalidConfig("decode before prefill".into()));
        }
        self.settle();
        let logits = self.model.forward_cached(&mut self.cache, &[token])?;
        self.tokens.push(token);
        last_row(&logits, 1)
    }

    fn preview_supported(&self) -> bool {
        true
    }

    fn preview(
        &mut self,
        first: u32,
        next: &mut dyn FnMut(&[f32]) -> Option<u32>,
    ) -> Result<(), Error> {
        self.settle();
        let before = self.cache.mark()?;
        let len = self.tokens.len();
        let result = crate::worker::preview_steps(self, first, next);
        self.cache.rollback(before);
        self.tokens.truncate(len);
        result
    }

    fn decode_token(&mut self, token: u32) -> Result<u32, Error> {
        self.step_token(token, true)
    }

    fn decode_token_last(&mut self, token: u32) -> Result<u32, Error> {
        self.step_token(token, false)
    }

    fn batch_supported(&self) -> bool {
        self.spec.is_none()
            && self.model.batch_supported()
            && (!self.lookahead || self.model.batch_device_supported())
    }

    fn drafts(&self) -> bool {
        self.rounds.is_some()
    }

    fn park(&mut self) -> Result<u64, Error> {
        if !self.batch_supported() {
            return Err(Error::InvalidConfig(
                "batched decode needs the rows kernels and no drafter".into(),
            ));
        }
        if self.tokens.is_empty() {
            return Err(Error::InvalidConfig("park before prefill".into()));
        }
        if let Some(r) = &mut self.rounds {
            // Drafting stops: the cache drops the last round's positions the
            // caller has not passed back, and a sampled request's sampler
            // goes to the device, as when the caller leaves the drafted path.
            let sampler = r.inner.take_sampler();
            self.settle();
            if let Some(s) = sampler {
                self.sampler = Some(s.into_device()?);
            }
        }
        let id = self.next_parked;
        self.next_parked += 1;
        let parked = Parked {
            cache: std::mem::replace(&mut self.cache, self.model.new_cache()),
            tokens: std::mem::take(&mut self.tokens),
            sampler: self.sampler.take(),
            ahead: self.ahead.take(),
        };
        self.live_owned = false;
        self.parked.insert(id, parked);
        Ok(id)
    }

    fn decode_parked(&mut self, feeds: &[Feed]) -> Result<Vec<u32>, Error> {
        let mut sessions = Vec::with_capacity(feeds.len());
        for feed in feeds {
            match self.parked.remove(&feed.id) {
                Some(p) => sessions.push(p),
                None => {
                    return Err(Error::InvalidConfig(format!(
                        "no parked request {}",
                        feed.id
                    )));
                }
            }
        }
        let tokens = self.step_parked(&mut sessions, feeds)?;
        for (feed, p) in feeds.iter().zip(sessions) {
            self.parked.insert(feed.id, p);
        }
        Ok(tokens)
    }

    fn check_parked(&self, feed: &Feed) -> Result<(), Error> {
        let p = self
            .parked
            .get(&feed.id)
            .ok_or_else(|| Error::InvalidConfig(format!("no parked request {}", feed.id)))?;
        // The position the step's forward appends, as in [`Self::step_parked`]:
        // none when the step submitted ahead consumed this token.
        let len = match &p.ahead {
            Some(ahead) if ahead.input == feed.token => return Ok(()),
            Some(ahead) => ahead.before.len,
            None => p.cache.len,
        };
        self.model.check_length(len + 1)
    }

    fn set_parked_penalties(
        &mut self,
        id: u64,
        presence: f32,
        frequency: f32,
    ) -> Result<(), Error> {
        let p = self
            .parked
            .get_mut(&id)
            .ok_or_else(|| Error::InvalidConfig(format!("no parked request {id}")))?;
        let in_flight = p.ahead.as_ref().map(|a| &a.output);
        match p.sampler.as_mut() {
            Some(s) => s.set_penalties(presence, frequency, in_flight),
            None => Err(Error::InvalidConfig("no device sampler is active".into())),
        }
    }

    fn release(&mut self, id: u64) {
        self.parked.remove(&id);
    }

    fn memory_budget(&self) -> crate::worker::MemoryBudget {
        let Some(plan) = self.model.fat_free_plan() else {
            return crate::worker::MemoryBudget::default();
        };
        let snapshots = prefix_snapshots_bytes(
            &self.prefix,
            live_caches(
                &self.cache,
                self.live_owned,
                self.parked.values().map(|p| &p.cache),
            ),
        );
        let (kv_bytes_per_token, state_bytes) =
            tachyon_model::qwen4::budget::per_request_bytes_with(
                &self.model.cfg,
                self.model.kv_bits(),
            );
        crate::worker::MemoryBudget {
            limit: Some(plan.budget),
            committed: plan.committed_bytes(snapshots),
            kv_bytes_per_token,
            state_bytes,
            state_copies: 2,
            kv_headroom: tachyon_model::qwen4::cache::KV_DECODE_HEADROOM,
            kv_step: tachyon_model::qwen4::cache::KV_STEP,
            kv_grow_max: tachyon_model::qwen4::cache::KV_GROW_MAX,
        }
    }

    fn evict_snapshots_above_plan(&mut self) -> bool {
        let Some(plan) = self.model.fat_free_plan() else {
            return false;
        };
        let share = plan.snapshots;
        let mut dropped = false;
        loop {
            let total = prefix_snapshots_bytes(
                &self.prefix,
                live_caches(
                    &self.cache,
                    self.live_owned,
                    self.parked.values().map(|p| &p.cache),
                ),
            );
            if total <= share {
                break;
            }
            if self.prefix.is_empty() {
                break;
            }
            let ablated = self.prefix[0].ablated as usize;
            let s = self.prefix.remove(0);
            self.tombs[ablated].push(&s.tokens, &s.splits, Cause::Budget);
            dropped = true;
        }
        dropped
    }

    fn start_resume(
        &mut self,
        prompt: &[u32],
        generated: &[u32],
        params: Option<&SampleParams>,
        drawn: &[u32],
    ) -> Result<bool, Error> {
        if !self.split_prefill_supported() {
            return Ok(false);
        }
        self.resume_job = None;
        self.split_prefill = None;
        self.sampler = None;
        self.ahead = None;
        self.tokens.clear();
        self.prefix_hit = 0;
        let run = self.prefill_begin(prompt, false, true)?;
        self.resume_job = Some(ResumeJob {
            run,
            generated: generated.to_vec(),
            at: 0,
            prompt_done: false,
            params: params.copied(),
            drawn: drawn.to_vec(),
        });
        Ok(true)
    }

    fn step_resume(&mut self, budget: usize) -> Result<crate::worker::ResumeStep, Error> {
        use crate::worker::ResumeStep;
        if self.cancelled() {
            self.cancel_resume();
            return Err(Error::Cancelled);
        }
        let mut job = self
            .resume_job
            .take()
            .ok_or_else(|| Error::InvalidConfig("no resume in progress".into()))?;
        if !job.prompt_done {
            let mut hidden: Option<&mut Vec<MlxArray>> = None;
            match self.prefill_advance(&mut job.run, budget, &mut hidden)? {
                None => {
                    self.resume_job = Some(job);
                    return Ok(ResumeStep::Pending);
                }
                Some(logits) => {
                    logits.eval()?;
                    job.prompt_done = true;
                    self.ahead = None;
                }
            }
        }
        if job.at < job.generated.len() {
            let token = job.generated[job.at];
            self.settle();
            let logits = self.model.forward_cached(&mut self.cache, &[token])?;
            logits.eval()?;
            self.tokens.push(token);
            job.at += 1;
            if job.at < job.generated.len() {
                self.resume_job = Some(job);
                return Ok(ResumeStep::Pending);
            }
        }
        self.sampler = match job.params {
            Some(params) => Some(DeviceSampler::resumed(params, &job.drawn)?),
            None => None,
        };
        self.ahead = None;
        Ok(ResumeStep::Done)
    }

    fn drop_in_progress(&mut self) {
        self.split_prefill = None;
        self.resume_job = None;
        self.ahead = None;
        self.sampler = None;
        if let Some(spec) = &mut self.spec {
            spec.phase = Phase::Idle;
        }
        if let Some(rounds) = &mut self.rounds {
            rounds.inner.stop();
            rounds.clear();
        }
        self.tokens.clear();
        self.prefix_hit = 0;
        self.cache = self.model.new_cache();
        self.live_owned = false;
    }

    fn cancel_resume(&mut self) {
        self.resume_job = None;
        self.ahead = None;
        self.sampler = None;
        self.tokens.clear();
        self.cache = self.model.new_cache();
        self.live_owned = false;
    }

    fn release_live(&mut self) {
        self.live_owned = false;
    }
}

impl ModelGraph {
    /// [`DecodeGraph::decode_parked`] on the sessions taken out of the map:
    /// per session the steps of [`Self::step_token`], with the forwards of
    /// all sessions run as one batch.
    fn step_parked(&self, s: &mut [Parked], feeds: &[Feed]) -> Result<Vec<u32>, Error> {
        let n = s.len();
        // A step submitted ahead for the fed token already holds the next one;
        // any other session (none ahead, or a token the caller replaced)
        // computes its step now, after rolling a stale one back.
        let mut idx: Vec<Option<MlxArray>> = (0..n).map(|_| None).collect();
        let mut fresh = Vec::new();
        for (i, p) in s.iter_mut().enumerate() {
            if p.tokens.is_empty() {
                return Err(Error::InvalidConfig("decode before prefill".into()));
            }
            let token = feeds[i].token;
            match p.ahead.take() {
                Some(ahead) if ahead.input == token => {
                    p.tokens.push(token);
                    idx[i] = Some(ahead.output);
                }
                Some(ahead) => {
                    p.cache.rollback(ahead.before);
                    fresh.push(i);
                }
                None => fresh.push(i),
            }
        }
        if fresh.len() == 1 {
            let i = fresh[0];
            let p = &mut s[i];
            let logits = self.model.forward_cached(&mut p.cache, &[feeds[i].token])?;
            p.tokens.push(feeds[i].token);
            idx[i] = Some(select(&mut p.sampler, &logits)?);
        } else if fresh.len() > 1 {
            let ids: Vec<u32> = fresh.iter().map(|&i| feeds[i].token).collect();
            let logits = {
                let mut caches: Vec<&mut Cache> = s
                    .iter_mut()
                    .enumerate()
                    .filter(|(i, _)| fresh.contains(i))
                    .map(|(_, p)| &mut p.cache)
                    .collect();
                self.model.decode_batch(&mut caches, &ids)?
            };
            for (row, &i) in fresh.iter().enumerate() {
                let p = &mut s[i];
                p.tokens.push(feeds[i].token);
                idx[i] = Some(select(&mut p.sampler, &row_logits(&logits, row)?)?);
            }
        }
        let idx: Vec<MlxArray> = idx
            .into_iter()
            .map(|x| x.expect("every session stepped"))
            .collect();
        // Each next token is read from its own scheduled array, as
        // [`Self::read_token`] does: the read waits on this step only. A read
        // that builds ops (a concatenation, `to_vec_i32`) queues them behind
        // the steps ahead and waits for those too, losing the overlap.
        let read = |idx: &[MlxArray]| -> Result<Vec<u32>, Error> {
            idx.iter().map(|x| Ok(x.item_i32()? as u32)).collect()
        };
        // A session whose step ahead would pass the length the model serves
        // goes without, as its own failed submit leaves it in
        // [`Self::read_token`]; the others keep theirs.
        let ahead: Vec<usize> = (0..n)
            .filter(|&i| {
                self.lookahead
                    && feeds[i].more
                    && self.model.check_length(s[i].cache.len + 1).is_ok()
            })
            .collect();
        let tokens = if ahead.is_empty() {
            read(&idx)?
        } else {
            let refs: Vec<&MlxArray> = idx.iter().collect();
            tachyon_mlx::async_eval(&refs)?;
            let marks = ahead
                .iter()
                .map(|&i| s[i].cache.mark())
                .collect::<Result<Vec<_>, _>>()?;
            let submitted = self.submit_parked(s, &idx, &ahead);
            let tokens = read(&idx)?;
            match submitted {
                Ok(outputs) => {
                    for ((&i, before), output) in ahead.iter().zip(marks).zip(outputs) {
                        let input = tokens[i];
                        s[i].cache.resolve_lazy(input);
                        s[i].ahead = Some(Ahead {
                            before,
                            input,
                            output,
                        });
                    }
                }
                Err(_) => {
                    for (&i, before) in ahead.iter().zip(marks) {
                        s[i].cache.rollback(before);
                    }
                }
            }
            tokens
        };
        for (p, &token) in s.iter_mut().zip(&tokens) {
            if let Some(sampler) = &mut p.sampler {
                sampler.record(token);
            }
        }
        Ok(tokens)
    }

    /// Submit the step consuming `idx[i]` (still on the device) for every
    /// session in `ahead`, as one batch, and its next token per session.
    fn submit_parked(
        &self,
        s: &mut [Parked],
        idx: &[MlxArray],
        ahead: &[usize],
    ) -> Result<Vec<MlxArray>, Error> {
        let outputs = if let [i] = *ahead {
            let p = &mut s[i];
            let logits = self.model.step_device(&mut p.cache, &idx[i])?;
            vec![select(&mut p.sampler, &logits)?]
        } else {
            let tokens: Vec<&MlxArray> = ahead.iter().map(|&i| &idx[i]).collect();
            let logits = {
                let mut caches: Vec<&mut Cache> = s
                    .iter_mut()
                    .enumerate()
                    .filter(|(i, _)| ahead.contains(i))
                    .map(|(_, p)| &mut p.cache)
                    .collect();
                self.model.decode_batch_device(&mut caches, &tokens)?
            };
            let mut outputs = Vec::with_capacity(ahead.len());
            for (row, &i) in ahead.iter().enumerate() {
                outputs.push(select(&mut s[i].sampler, &row_logits(&logits, row)?)?);
            }
            outputs
        };
        let refs: Vec<&MlxArray> = outputs.iter().collect();
        tachyon_mlx::async_eval(&refs)?;
        Ok(outputs)
    }
}

/// Row `r` of `[1, B, vocab]` logits as its own `[1, 1, vocab]` array, laid
/// out like a one-position step's logits.
fn row_logits(logits: &MlxArray, r: usize) -> Result<MlxArray, Error> {
    let vocab = logits.shape()[2] as i32;
    let r = r as i32;
    logits
        .slice(&[0, r, 0], &[1, r + 1, vocab], &[1, 1, 1])?
        .contiguous()
}

impl ModelGraph {
    fn step_token(&mut self, token: u32, more: bool) -> Result<u32, Error> {
        if self.tokens.is_empty() {
            return Err(Error::InvalidConfig("decode before prefill".into()));
        }
        if let Some(next) = self.step_spec(token)? {
            return Ok(next);
        }
        if let Some(next) = self.step_rounds(token)? {
            return Ok(next);
        }
        if let Some(ahead) = self.ahead.take_if(|ahead| ahead.input == token) {
            self.tokens.push(token);
            return self.greedy_token(ahead.output, more);
        }
        self.settle();
        let logits = self.model.forward_cached(&mut self.cache, &[token])?;
        self.tokens.push(token);
        let idx = select(&mut self.sampler, &logits)?;
        self.greedy_token(idx, more)
    }
}

/// Milliseconds since `t0`.
fn ms_since(t0: Instant) -> f64 {
    t0.elapsed().as_secs_f64() * 1e3
}

/// The caches whose KV reservations are charged: the live cache only while a
/// request owns it, plus parked requests. An idle live cache left after a
/// request served alone has no reservation, so snapshot blocks it shares are
/// not excluded from the snapshot charge.
fn live_caches<'a>(
    live: &'a Cache,
    live_owned: bool,
    parked: impl IntoIterator<Item = &'a Cache>,
) -> impl Iterator<Item = &'a Cache> {
    live_owned.then_some(live).into_iter().chain(parked)
}

/// Bytes the stored prefix snapshots hold beyond the live and parked caches:
/// blocks only snapshots reference plus free slab rows once per pool, each
/// snapshot's other cache arrays, and draft contexts. Blocks shared with a
/// live or parked cache are already charged to that request's KV reservation.
fn prefix_snapshots_bytes<'a>(
    prefix: &[PrefixSnapshot],
    live: impl IntoIterator<Item = &'a Cache>,
) -> usize {
    let caches =
        tachyon_model::qwen4::cache::bytes_for_snapshots(prefix.iter().map(|s| &s.cache), live);
    let drafts: usize = prefix
        .iter()
        .map(|s| {
            s.draft
                .as_ref()
                .map_or(0, |d| d.arrays().into_iter().map(array_bytes).sum())
        })
        .sum();
    caches + drafts
}

/// Bytes of `a`'s elements (its full shape, e.g. a KV buffer's capacity).
fn array_bytes(a: &MlxArray) -> usize {
    let item = match a.dtype().as_str() {
        "bool" | "int8" | "uint8" => 1,
        "bfloat16" | "float16" | "int16" | "uint16" => 2,
        "int64" | "uint64" | "float64" | "complex64" => 8,
        _ => 4,
    };
    a.shape().iter().product::<usize>() * item
}

impl ModelGraph {
    /// Bytes the newest snapshot, of `len` tokens, references (0 without it).
    fn snapshot_bytes(&self, len: usize) -> usize {
        self.prefix
            .last()
            .filter(|s| s.tokens.len() == len)
            .map_or(0, |s| s.cache.bytes())
    }
}

/// `TACHYON_PREFILL_TRACE=<path>`: one JSON line appended per prefill (the
/// restore) and per chunk, for profiling. Off, nothing is timed or waited for.
///
/// On, every chunk is waited for before the next one is built (the async
/// overlap of graph building with the previous chunk is lost) and the MLX
/// peak counter is reset per chunk, so `peak` is that chunk's high-water mark.
/// The numbers do not change.
///
/// ```text
/// {"event":"prefill","id":1,"prompt":50123,"chunk":1024,"splits":[9876,50122],"hit":0,"source":"none","restore_ms":0.012}
/// {"event":"chunk","id":1,"start":0,"len":1024,"ms":512.3,"active":..,"cache":..,"peak":..,"ple_ms":1.2,"ple_rows":8192,"snapshot":null}
/// {"event":"step","id":1,"start":50122,"len":1,..}
/// ```
///
/// `snapshot` is `{"tokens":p,"bytes":b,"ms":m}` when a prefix snapshot was
/// kept after the chunk: the bytes it references and the time to take it.
/// `ple_*` count the host PLE n-gram row gathers since the previous line.
struct PrefillTrace {
    file: std::fs::File,
    id: u64,
}

impl PrefillTrace {
    /// The trace for a `TACHYON_PREFILL_TRACE` value; `None` when unset or
    /// empty, or when the file cannot be opened (with a warning).
    fn from_value(value: Option<std::ffi::OsString>) -> Option<Self> {
        let path = PathBuf::from(value.filter(|v| !v.is_empty())?);
        match std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
        {
            Ok(file) => {
                tachyon_model::qwen4::layers::set_ple_gather_counting(true);
                Some(Self { file, id: 0 })
            }
            Err(e) => {
                eprintln!("tachyon: prefill trace {} off: {e}", path.display());
                None
            }
        }
    }

    fn start() -> Instant {
        Instant::now()
    }

    fn line(&mut self, line: &str) {
        let _ = writeln!(self.file, "{line}");
    }

    /// The prefill's first line, once the restore is done.
    fn begin(&mut self, prompt: usize, plan: &ChunkPlan, hit: usize, source: &str, t0: Instant) {
        self.id += 1;
        tachyon_mlx::memory_reset_peak();
        let _ = tachyon_model::qwen4::layers::take_ple_gather_counts();
        let line = begin_line(self.id, prompt, plan, hit, source, ms_since(t0));
        self.line(&line);
    }

    /// One chunk (`kind` "chunk") or the last-token step ("step"), evaluated.
    fn chunk(
        &mut self,
        kind: &str,
        start: usize,
        len: usize,
        t0: Instant,
        snapshot: Option<(usize, usize, f64)>,
    ) {
        let ms = ms_since(t0);
        let mem = tachyon_mlx::memory();
        tachyon_mlx::memory_reset_peak();
        let (ple_ns, ple_rows) = tachyon_model::qwen4::layers::take_ple_gather_counts();
        let line = chunk_line(
            kind,
            self.id,
            [start, len],
            ms,
            [mem.active, mem.cache, mem.peak],
            (ple_ns as f64 / 1e6, ple_rows),
            snapshot,
        );
        self.line(&line);
    }
}

fn begin_line(
    id: u64,
    prompt: usize,
    plan: &ChunkPlan,
    hit: usize,
    source: &str,
    ms: f64,
) -> String {
    let splits: Vec<String> = plan.splits().iter().map(usize::to_string).collect();
    format!(
        "{{\"event\":\"prefill\",\"id\":{id},\"prompt\":{prompt},\"chunk\":{},\"splits\":[{}],\"hit\":{hit},\"source\":\"{source}\",\"restore_ms\":{ms:.3}}}",
        plan.chunk(),
        splits.join(",")
    )
}

fn chunk_line(
    kind: &str,
    id: u64,
    [start, len]: [usize; 2],
    ms: f64,
    [active, cache, peak]: [usize; 3],
    (ple_ms, ple_rows): (f64, u64),
    snapshot: Option<(usize, usize, f64)>,
) -> String {
    let snapshot = match snapshot {
        Some((tokens, bytes, ms)) => {
            format!("{{\"tokens\":{tokens},\"bytes\":{bytes},\"ms\":{ms:.3}}}")
        }
        None => "null".to_string(),
    };
    format!(
        "{{\"event\":\"{kind}\",\"id\":{id},\"start\":{start},\"len\":{len},\"ms\":{ms:.3},\"active\":{active},\"cache\":{cache},\"peak\":{peak},\"ple_ms\":{ple_ms:.3},\"ple_rows\":{ple_rows},\"snapshot\":{snapshot}}}"
    )
}

/// The next token on the device: a draw when a request samples, else argmax.
fn select(sampler: &mut Option<DeviceSampler>, logits: &MlxArray) -> Result<MlxArray, Error> {
    match sampler {
        Some(s) => s.draw(logits),
        None => Ok(logits.argmax()?),
    }
}

/// Introspection accessors (the serve MCP surface).
impl ModelGraph {
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Mutable model access; callers that change how it computes (fused
    /// path, routing) should also drop the prefix snapshots.
    pub fn model_mut(&mut self) -> &mut Model {
        &mut self.model
    }

    /// Prompt tokens the last prefill reused from a prefix snapshot.
    pub fn prefix_hit(&self) -> usize {
        self.prefix_hit
    }

    /// What the last prefill found in the snapshot store (`None` before any).
    pub fn prefix_report(&self) -> Option<PrefixReport> {
        self.report.clone()
    }

    /// Token lengths of the stored prefix snapshots, least recent first.
    pub fn prefix_snapshots(&self) -> Vec<usize> {
        self.prefix.iter().map(|p| p.tokens.len()).collect()
    }

    pub fn prefix_enabled(&self) -> bool {
        self.prefix_enabled
    }

    /// Write the longest prefix snapshot to the disk store, then the system
    /// head (the anchor at a chat prompt's first split) when it is another
    /// snapshot: a new session after a restart shares the head, not the last
    /// session's tail. With `now` false each waits until it has stayed the
    /// candidate for the idle delay (`TACHYON_PREFIX_DISK_IDLE_S`), the head
    /// only once the longest is on disk, and a busy writer is skipped; `now`
    /// (shutdown) exports both at once and waits for the files. Returns what
    /// happened to the longest, or to the head once the longest is on disk.
    /// Call between requests, on the inference thread.
    pub fn persist_prefix(&mut self, now: bool) -> PrefixPersist {
        if self.disk_identity(self.prefill_chunk_configured).is_none() {
            return PrefixPersist::Off;
        }
        let mode = self.ablation_on;
        let snaps: Vec<SnapMeta> = self.prefix.iter().map(PrefixSnapshot::meta).collect();
        let configured = self.prefill_chunk_configured;
        let Some(disk) = self.prefix_disk.as_ref() else {
            return PrefixPersist::Off;
        };
        let choice = |anchor_only: bool, skip: Option<usize>| {
            persist_choice(
                &snaps,
                disk,
                self.model.fused(),
                self.model.cfg.top_k,
                configured,
                mode,
                anchor_only,
                skip,
            )
        };
        let Some((longest, longest_ident)) = choice(false, None) else {
            return PrefixPersist::NoSnapshot;
        };
        let head = choice(true, Some(longest));
        let mut out = self.persist_one(longest, longest_ident, now);
        if let Some((head, head_ident)) = head {
            if out == PrefixPersist::OnDisk {
                out = self.persist_one(head, head_ident, now);
            } else if now {
                let _ = self.persist_one(head, head_ident, now);
            }
        }
        if now && let Some(disk) = self.prefix_disk.as_ref() {
            disk.flush();
        }
        out
    }

    fn persist_one(&mut self, i: usize, ident: u64, now: bool) -> PrefixPersist {
        let Some(disk) = self.prefix_disk.as_mut() else {
            return PrefixPersist::Off;
        };
        let snap = &self.prefix[i];
        // The image size the poll gate needs, without exporting: the cache's
        // live array bytes are what the image carries (plus a few headers).
        let need: u64 = snap.cache.image_bytes() as u64;
        let (key, poll) = disk.poll(ident, &snap.tokens, &snap.splits, need, now);
        match poll {
            Poll::OnDisk => PrefixPersist::OnDisk,
            Poll::Waiting => PrefixPersist::Waiting,
            Poll::Busy => PrefixPersist::Busy,
            Poll::NoRoom => PrefixPersist::NoRoom,
            Poll::Write if !now && crate::nice::level() >= crate::nice::Level::Shed => {
                PrefixPersist::Waiting
            }
            Poll::Write => match snap.cache.to_image() {
                Err(e) => {
                    eprintln!("tachyon: prefix snapshot not exported: {e}");
                    PrefixPersist::Failed
                }
                Ok(image) => {
                    match disk.submit(key, ident, &snap.tokens, &snap.splits, image, now) {
                        Ok(()) => PrefixPersist::Queued(snap.tokens.len()),
                        Err(Poll::NoRoom) => PrefixPersist::NoRoom,
                        Err(_) => PrefixPersist::Busy,
                    }
                }
            },
        }
    }

    /// Disk store counters; `None` when the store is off.
    pub fn prefix_disk_stats(&self) -> Option<(DiskStats, PathBuf, u64)> {
        self.prefix_disk
            .as_ref()
            .map(|d| (d.stats(), d.dir().to_path_buf(), d.budget()))
    }

    pub fn shed(&mut self, deep: bool) -> (i64, usize, usize) {
        let before = crate::nice::footprint();
        tachyon_mlx::memory_clear_cache();
        let snaps = std::mem::take(&mut self.prefix);
        let newest = snaps.len().saturating_sub(1);
        let mut dropped = 0;
        for (i, s) in snaps.into_iter().enumerate() {
            // On disk only when its chunk is the configured one and its
            // file is there (see snapshot_on_disk).
            let on_disk = if tachyon_model::probe::edits().is_empty() {
                let configured = self.prefill_chunk_configured;
                self.prefix_disk.as_ref().is_some_and(|disk| {
                    snapshot_on_disk(
                        disk,
                        self.model.fused(),
                        self.model.cfg.top_k,
                        configured,
                        &s.meta(),
                    )
                })
            } else {
                false
            };
            if on_disk || (deep && i != newest) {
                self.tombs[s.ablated as usize].push(&s.tokens, &s.splits, Cause::Budget);
                dropped += 1;
            } else {
                self.prefix.push(s);
            }
        }
        crate::nice::malloc_relief();
        let freed = match (before, crate::nice::footprint()) {
            (Some(b), Some(a)) => b as i64 - a as i64,
            _ => 0,
        };
        (freed, dropped, self.prefix.len())
    }

    /// Drop every prefix snapshot, keeping reuse enabled or not as it was.
    pub fn clear_prefix(&mut self) {
        self.drop_prefixes(Cause::Cleared);
    }

    /// Drop every snapshot, remembering them for the miss reasons.
    fn drop_prefixes(&mut self, cause: Cause) {
        for s in self.prefix.drain(..) {
            self.tombs[s.ablated as usize].push(&s.tokens, &s.splits, cause);
        }
    }

    /// Whether an abliteration sidecar was loaded at startup.
    pub fn ablation_available(&self) -> bool {
        self.ablation.is_some()
    }

    /// Whether the sidecar is applied right now.
    pub fn ablation_enabled(&self) -> bool {
        self.ablation_on
    }

    /// Apply or remove the loaded sidecar; returns whether the mode changed.
    /// Prefix snapshots are tagged with the mode they were computed under and
    /// kept across a change; a prefill continues only from its own mode's
    /// (else it restarts from an empty cache).
    pub fn set_ablation_enabled(&mut self, on: bool) -> Result<bool, Error> {
        if on == self.ablation_on {
            return Ok(false);
        }
        let edit = match (on, &self.ablation) {
            (false, _) => None,
            (true, Some(ablation)) => Some(ablation.clone()),
            (true, None) => {
                return Err(Error::InvalidConfig(
                    "no abliteration sidecar loaded (start with --ablation FILE)".into(),
                ));
            }
        };
        self.settle();
        self.model.set_ablation(edit)?;
        self.ablation_on = on;
        Ok(true)
    }

    /// Tokens in the live decode cache.
    pub fn cached_len(&self) -> usize {
        self.cache.len
    }

    /// `(tokens, bytes)` of the live decode cache.
    pub fn cache_bytes(&self) -> (usize, usize) {
        (self.cache.len, self.cache.bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_obs::MissReason;
    use crate::worker::Worker;
    use std::path::PathBuf;

    fn checkpoint_dir() -> PathBuf {
        tachyon_model::default_checkpoint_dir()
    }

    fn golden_dir() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../tachyon-bench/golden")
    }

    fn read_golden_ids(name: &str) -> Vec<u32> {
        let text = std::fs::read_to_string(golden_dir().join(name)).expect("golden file");
        serde_json::from_str(&text).expect("golden ids")
    }

    #[test]
    fn prompt_ids_match_the_golden_chat_prompt() {
        let path = checkpoint_dir().join("tokenizer.json");
        if !path.is_file() {
            eprintln!("qwen4 tokenizer absent, skipped");
            return;
        }
        let tokenizer = Tokenizer::from_file(&path).expect("tokenizer");
        let ids = prompt_ids(
            &tokenizer,
            "Write a short Python function that reverses a linked list.",
        );
        assert_eq!(ids, read_golden_ids("prompt_ids.json"));
    }

    /// An idle live cache left after an alone request has no reservation, so
    /// snapshot accounting charges its shared blocks again; while a request
    /// owns the live cache those blocks are already charged.
    #[test]
    fn idle_live_cache_does_not_exempt_snapshot_blocks() {
        use tachyon_model::qwen4::cache::{KvCache, LayerCache};
        let k = MlxArray::zeros(&[1, 2, 600, 8], DType::BF16).unwrap();
        let v = MlxArray::zeros(&[1, 2, 600, 8], DType::BF16).unwrap();
        let mut live = Cache {
            layers: vec![LayerCache {
                kv: Some(KvCache::from_arrays(k, v)),
                ..LayerCache::default()
            }],
            len: 600,
        };
        live.reserve(600 + tachyon_model::qwen4::cache::KV_DECODE_HEADROOM);
        let snap = live.try_clone().unwrap();
        let slab = live.bytes();
        let prefix = vec![PrefixSnapshot {
            tokens: vec![0; 600],
            splits: Vec::new(),
            chunk: 256,
            anchor: false,
            tip: false,
            ablated: false,
            cache: snap,
            draft: None,
        }];
        assert_eq!(
            prefix_snapshots_bytes(
                &prefix,
                live_caches(&live, false, std::iter::empty::<&Cache>())
            ),
            slab,
            "idle live cache must not exempt shared snapshot blocks"
        );
        assert_eq!(
            prefix_snapshots_bytes(
                &prefix,
                live_caches(&live, true, std::iter::empty::<&Cache>())
            ),
            0,
            "owned live cache blocks are charged to its request"
        );
    }

    /// Graph that follows the same full-recompute contract and records the
    /// sequence length it was handed at every step.
    struct Recompute {
        seen: Vec<u32>,
        history: Vec<usize>,
    }

    impl Recompute {
        fn logits(&self) -> Vec<f32> {
            let mut v = vec![0.0f32; 5];
            let last = *self.seen.last().unwrap() as usize;
            v[(last + 1) % 5] = 1.0;
            v
        }
    }

    impl DecodeGraph for Recompute {
        fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Error> {
            self.seen = tokens.to_vec();
            self.history.push(self.seen.len());
            Ok(self.logits())
        }

        fn decode(&mut self, token: u32) -> Result<Vec<f32>, Error> {
            self.seen.push(token);
            self.history.push(self.seen.len());
            Ok(self.logits())
        }
    }

    #[test]
    fn fake_graph_recomputes_the_whole_sequence() {
        let mut worker = Worker::new(Recompute {
            seen: Vec::new(),
            history: Vec::new(),
        });
        let out = worker.generate_greedy(&[1, 2], 4).unwrap();
        assert_eq!(out, vec![3, 4, 0, 1]);
        // prefill saw 2 ids; each decode saw one more, full sequence included.
        assert_eq!(worker.graph().history, vec![2, 3, 4, 5]);
        assert_eq!(worker.graph().seen, vec![1, 2, 3, 4, 0]);
    }

    fn meta<'a>(tokens: &'a [u32], splits: &'a [usize], chunk: usize) -> SnapMeta<'a> {
        SnapMeta {
            tokens,
            splits,
            chunk,
            anchor: false,
            tip: false,
            ablated: false,
        }
    }

    fn tip<'a>(tokens: &'a [u32], splits: &'a [usize], chunk: usize) -> SnapMeta<'a> {
        SnapMeta {
            tokens,
            splits,
            chunk,
            anchor: false,
            tip: true,
            ablated: false,
        }
    }

    fn anchor<'a>(tokens: &'a [u32], chunk: usize) -> SnapMeta<'a> {
        SnapMeta {
            tokens,
            splits: &[],
            chunk,
            anchor: true,
            tip: false,
            ablated: false,
        }
    }

    #[test]
    fn prefix_hit_continues_only_on_a_plan_boundary() {
        let prompt: Vec<u32> = (0..10).collect();
        let plan = ChunkPlan::new(9, 4, &[]);
        let grid = meta(&prompt[..8], &[], 4);
        let tail = meta(&prompt[..7], &[], 4);
        // The tail is longer, but a hit from it changes the chunk grid.
        assert_eq!(prefix_hit(&[grid, tail], &prompt, &plan), Some(0));
        // The same prompt again: its head (the split before the last token)
        // is a boundary of its own plan.
        let again: Vec<u32> = (0..8).collect();
        let again_plan = ChunkPlan::new(7, 4, &[]);
        assert_eq!(
            prefix_hit(&[meta(&prompt[..4], &[], 4), tail], &again, &again_plan),
            Some(1)
        );
        // A snapshot of a different prompt never matches.
        let other: Vec<u32> = (100..110).collect();
        assert_eq!(
            prefix_hit(&[meta(&other[..8], &[], 4)], &prompt, &plan),
            None
        );
        assert_eq!(
            prefix_hit(&[grid], &prompt[..8], &ChunkPlan::new(7, 4, &[])),
            None
        );
    }

    #[test]
    fn prefix_hit_needs_the_same_split_points_below_the_snapshot() {
        let prompt: Vec<u32> = (0..40).collect();
        // The new prompt splits at 6 and 21; 21 is a boundary.
        let plan = ChunkPlan::new(39, 8, &[6, 21]);
        // Computed under split 6 only (the previous turn ended at 21).
        assert_eq!(
            prefix_hit(&[meta(&prompt[..21], &[6], 8)], &prompt, &plan),
            Some(0)
        );
        // Computed on the plain grid: rows 0..21 were chunked differently.
        assert_eq!(
            prefix_hit(&[meta(&prompt[..21], &[], 8)], &prompt, &plan),
            None
        );
        // On the segment grid of 6: 14 is a boundary (6 + 8).
        assert_eq!(
            prefix_hit(&[meta(&prompt[..14], &[6], 8)], &prompt, &plan),
            Some(0)
        );
        assert_eq!(
            prefix_hit(&[meta(&prompt[..16], &[6], 8)], &prompt, &plan),
            None
        );
        // Below the first split the plan is the plain grid.
        assert_eq!(
            prefix_hit(&[meta(&prompt[..6], &[], 8)], &prompt, &plan),
            Some(0)
        );
    }

    /// Prompt n+1 of a chat session extends prompt n through its generation
    /// header; with a split point right after every assistant header, the
    /// snapshot at the end of prompt n's chunked part is an exact hit for
    /// prompt n+1 at any chunk size: only the new tokens are prefilled.
    #[test]
    fn every_turn_continues_from_the_previous_prompt_end() {
        // Turn layout: system prefix 0..300, then per turn a user/tool block
        // and an assistant header of 3 tokens, the generation prompt adding
        // one more token (the open think tag) after the header.
        let mut session: Vec<u32> = (1000..1300).collect();
        let mut splits = vec![300];
        let mut prompts: Vec<(Vec<u32>, Vec<usize>)> = Vec::new();
        for turn in 0..12u32 {
            let body = 37 + (turn as usize * 211) % 1500;
            session.extend((0..body as u32).map(|i| 5000 + turn * 10_000 + i));
            session.extend([7, 8, 9]); // <|im_start|> assistant \n
            splits.push(session.len());
            let mut prompt = session.clone();
            prompt.push(42); // <think>, the last token: the step
            prompts.push((prompt, splits.clone()));
            // The model's turn, rendered after the header in the history.
            session.push(42);
            session.extend((0..50).map(|i| 9000 + turn * 100 + i));
        }
        for chunk in [256, 1024, 2048] {
            let mut stored: Vec<(Vec<u32>, Vec<usize>)> = Vec::new();
            for (n, (prompt, splits)) in prompts.iter().enumerate() {
                let plan = ChunkPlan::new(prompt.len() - 1, chunk, splits);
                let snaps: Vec<SnapMeta> = stored.iter().map(|(t, s)| meta(t, s, chunk)).collect();
                let hit = prefix_hit(&snaps, prompt, &plan).map_or(0, |i| snaps[i].tokens.len());
                if n > 0 {
                    let previous = prompts[n - 1].0.len() - 1;
                    assert_eq!(hit, previous, "turn {n} at chunk {chunk}");
                }
                // The plan restricted to the previous prompt is that prompt's.
                if n > 0 {
                    let (p0, s0) = &prompts[n - 1];
                    let old = ChunkPlan::new(p0.len() - 1, chunk, s0);
                    let new_chunks = plan.chunks_from(0);
                    let old_chunks = old.chunks_from(0);
                    assert_eq!(&new_chunks[..old_chunks.len()], &old_chunks[..]);
                }
                for p in plan.snapshot_points(hit, 4096) {
                    stored.push((prompt[..p].to_vec(), plan.splits_below(p).to_vec()));
                }
                assert!(
                    stored.iter().any(|(t, _)| t.len() == prompt.len() - 1),
                    "a snapshot at the generation header"
                );
            }
        }
    }

    #[test]
    fn prefix_budget_victim_drops_the_longest_middle_first() {
        let a: Vec<u32> = (0..20).collect();
        // Middles at 4, 8, 12 extended by the tail at 16, then 19.
        let snaps = [
            meta(&a[..4], &[], 4),
            meta(&a[..8], &[], 4),
            meta(&a[..12], &[], 4),
            meta(&a[..16], &[], 4),
            meta(&a[..19], &[], 4),
        ];
        assert_eq!(prefix_budget_victim(&snaps), 3);
        // The newest is kept: with only it and one middle, the middle goes.
        assert_eq!(
            prefix_budget_victim(&[meta(&a[..16], &[], 4), meta(&a[..19], &[], 4)]),
            0
        );
        // Two sessions' tails, nothing extended: the oldest.
        let b: Vec<u32> = (100..120).collect();
        assert_eq!(
            prefix_budget_victim(&[meta(&a[..16], &[], 4), meta(&b[..16], &[], 4)]),
            0
        );
        // An anchor is not a middle: the session's own middle goes first.
        let snaps = [
            anchor(&a[..4], 4),
            meta(&a[..12], &[4], 4),
            meta(&a[..19], &[4], 4),
        ];
        assert_eq!(prefix_budget_victim(&snaps), 1);
        assert_eq!(
            prefix_budget_victim(&[anchor(&a[..4], 4), meta(&a[..19], &[4], 4)]),
            0
        );
    }

    fn snap(tokens: &[u32], splits: &[usize], ablated: bool) -> PrefixSnapshot<()> {
        PrefixSnapshot {
            tokens: tokens.to_vec(),
            splits: splits.to_vec(),
            chunk: 4,
            anchor: false,
            tip: true,
            ablated,
            cache: (),
            draft: None,
        }
    }

    #[test]
    fn snapshots_of_both_ablation_modes_share_the_store_without_replacing_each_other() {
        let a: Vec<u32> = (0..20).collect();
        let mut store = Vec::new();
        let mut tombs: [Tombs; 2] = Default::default();
        store_snapshot(&mut store, &mut tombs, snap(&a[..8], &[], false), 1000, 8);
        store_snapshot(&mut store, &mut tombs, snap(&a[..8], &[], true), 1000, 8);
        assert_eq!(store.len(), 2);
        store_snapshot(&mut store, &mut tombs, snap(&a[..8], &[], true), 1000, 8);
        assert_eq!(store.len(), 2);
        assert_eq!(store.iter().filter(|s| s.ablated).count(), 1);
    }

    #[test]
    fn prefix_lookups_never_cross_ablation_modes() {
        let a: Vec<u32> = (0..20).collect();
        let plan = ChunkPlan::new(19, 4, &[]);
        let mut store = Vec::new();
        let mut tombs: [Tombs; 2] = Default::default();
        store_snapshot(&mut store, &mut tombs, snap(&a[..12], &[], false), 1000, 8);
        store_snapshot(&mut store, &mut tombs, snap(&a[..8], &[], true), 1000, 8);
        let snaps: Vec<SnapMeta> = store.iter().map(PrefixSnapshot::meta).collect();
        assert_eq!(prefix_hit_in_mode(&snaps, false, &a, &plan), Some(0));
        assert_eq!(prefix_hit_in_mode(&snaps, true, &a, &plan), Some(1));
        assert_eq!(prefix_hit_in_mode(&snaps[..1], true, &a, &plan), None);
        assert_eq!(prefix_hit_in_mode(&snaps[1..], false, &a, &plan), None);
    }

    /// The review repro for the timeout discard: a Main turn replaces the
    /// tip it extends and a full store evicts instead of growing, so a
    /// length-based undo keeps the failed attempt's snapshot. Clearing the
    /// store (what `discard_prefill_state` now does) leaves nothing for the
    /// retry to continue from, in the chunk it actually runs.
    #[test]
    fn clearing_the_store_drops_a_timed_out_attempts_snapshots() {
        let a: Vec<u32> = (0..3000).collect();
        let mut tombs: [Tombs; 2] = Default::default();
        let mut store = Vec::new();
        store_for_request(
            &mut store,
            &mut tombs,
            snap(&a[..1024], &[], false),
            100_000,
            8,
            PrefixUse::Main,
        );
        assert_eq!(store.len(), 1);
        // The failed Main attempt stores its tip: the 1024 tip it extends
        // is dropped and replaced, so the length never grows past 1.
        store_for_request(
            &mut store,
            &mut tombs,
            snap(&a[..2048], &[], false),
            100_000,
            8,
            PrefixUse::Main,
        );
        assert_eq!(store.len(), 1);
        assert_eq!(
            store[0].tokens.len(),
            2048,
            "the timed-out attempt's snapshot"
        );
        clear_prefix_store(&mut store, &mut tombs);
        assert!(store.is_empty());
        assert!(
            tombs[0]
                .iter()
                .any(|t| t.len == 2048 && t.cause == Cause::Cleared),
            "the cleared attempt is tombstoned, not silently gone"
        );
        // A full store evicts rather than grows; clearing still empties it.
        for len in [8, 16, 24, 32, 40, 48, 56, 64] {
            store_for_request(
                &mut store,
                &mut tombs,
                snap(&a[..len], &[], false),
                100_000,
                8,
                PrefixUse::Auto,
            );
        }
        assert_eq!(store.len(), 8);
        store_for_request(
            &mut store,
            &mut tombs,
            snap(&a[..72], &[], false),
            100_000,
            8,
            PrefixUse::Auto,
        );
        assert_eq!(store.len(), 8, "eviction kept the length at the slot limit");
        clear_prefix_store(&mut store, &mut tombs);
        assert!(store.is_empty());
        let snaps: Vec<SnapMeta> = store.iter().map(PrefixSnapshot::meta).collect();
        assert_eq!(
            prefix_hit(&snaps, &a, &ChunkPlan::new(2999, 512, &[])),
            None
        );
    }

    #[test]
    fn a_snapshot_from_another_chunk_size_never_hits() {
        let prompt: Vec<u32> = (0..3000).collect();
        let plan = ChunkPlan::new(2999, 512, &[]);
        // 2048 is a boundary of the 512 grid, but computed in 1024 chunks:
        // its rows keep that extent's bits, so it must not continue.
        assert_eq!(
            prefix_hit(&[meta(&prompt[..2048], &[], 1024)], &prompt, &plan),
            None
        );
        assert_eq!(
            prefix_hit(&[meta(&prompt[..2048], &[], 512)], &prompt, &plan),
            Some(0)
        );
    }

    #[test]
    fn persist_candidate_skips_shrunk_chunk_snapshots() {
        let a: Vec<u32> = (0..3000).collect();
        let snaps = [
            meta(&a[..2048], &[], 512),
            meta(&a[..1024], &[], 1024),
            anchor(&a[..512], 1024),
        ];
        assert_eq!(
            persist_candidate(&snaps, false, 1024, false, None),
            Some(1),
            "the configured chunk's snapshot, not the longer shrunk one"
        );
        assert_eq!(persist_candidate(&snaps, false, 512, false, None), Some(0));
        assert_eq!(
            persist_candidate(&snaps, false, 1024, true, Some(1)),
            Some(2),
            "the anchor head of the configured chunk"
        );
    }

    #[test]
    fn snapshot_disk_identity_only_for_the_configured_chunk() {
        let dir =
            std::env::temp_dir().join(format!("tachyon-persist-ident-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let disk =
            PrefixDisk::open(dir, 1073741824, 42, std::time::Duration::from_secs(0)).unwrap();
        assert_eq!(
            snapshot_disk_identity(&disk, false, true, 8, 16, 8),
            None,
            "a shrunk snapshot does not persist under any identity"
        );
        assert_eq!(
            snapshot_disk_identity(&disk, false, true, 8, 16, 16),
            Some(disk.identity(false, true, 8, 16))
        );
    }

    fn disk_in(name: &str) -> PrefixDisk {
        let dir = std::env::temp_dir().join(format!("tachyon-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        PrefixDisk::open(dir, 1073741824, 42, std::time::Duration::from_secs(0)).unwrap()
    }

    #[test]
    fn persist_choice_skips_shrunk_and_keys_by_its_chunk() {
        let a: Vec<u32> = (0..3000).collect();
        let snaps = [
            meta(&a[..2048], &[], 512),
            meta(&a[..1024], &[], 1024),
            anchor(&a[..512], 1024),
        ];
        let disk = disk_in("persist-choice");
        assert_eq!(
            persist_choice(&snaps, &disk, true, 8, 1024, false, false, None),
            Some((1, disk.identity(false, true, 8, 1024))),
            "the configured chunk's snapshot under its identity, not the shrunk longest"
        );
        assert_eq!(
            persist_choice(&snaps, &disk, true, 8, 1024, false, true, Some(1)),
            Some((2, disk.identity(false, true, 8, 1024)))
        );
        assert_eq!(
            persist_choice(&snaps, &disk, true, 8, 512, false, false, None),
            Some((0, disk.identity(false, true, 8, 512)))
        );
    }

    #[test]
    fn snapshot_on_disk_only_for_the_configured_chunk() {
        let disk = disk_in("snap-on-disk");
        let a: Vec<u32> = (0..300).collect();
        // A file exists under the configured chunk's identity (the store's
        // contains check is presence only).
        let ident = disk.identity(false, true, 8, 16);
        let key = crate::prefix_store::key_of(ident, &a[..128], &[]);
        std::fs::write(disk.dir().join(format!("{key:016x}.pfx")), b"").unwrap();
        assert!(snapshot_on_disk(
            &disk,
            true,
            8,
            16,
            &meta(&a[..128], &[], 16)
        ));
        assert!(
            !snapshot_on_disk(&disk, true, 8, 16, &meta(&a[..128], &[], 8)),
            "a shrunk snapshot is never on disk, file or not"
        );
        assert!(
            !snapshot_on_disk(&disk, true, 8, 16, &meta(&a[..64], &[], 16)),
            "no file for this snapshot"
        );
    }

    #[test]
    fn discard_prefill_scoped_clears_store_tokens_and_hit() {
        let a: Vec<u32> = (0..300).collect();
        let mut tombs: [Tombs; 2] = Default::default();
        let mut store = vec![snap(&a[..128], &[], false)];
        let mut tokens = a.clone();
        let mut hit = 128usize;
        discard_prefill_scoped(&mut store, &mut tombs, &mut tokens, &mut hit);
        assert!(store.is_empty());
        assert!(tokens.is_empty());
        assert_eq!(hit, 0);
        assert!(tombs[0].iter().any(|t| t.cause == Cause::Cleared));
    }

    #[test]
    fn a_timeout_in_a_cancelled_prefill_clears_the_store() {
        let a: Vec<u32> = (0..300).collect();
        let mut tombs: [Tombs; 2] = Default::default();
        let mut store = vec![snap(&a[..128], &[], false)];
        let err = settle_aborted_prefill(
            &mut store,
            &mut tombs,
            Err(Error::CommandBufferTimeout(
                "kIOGPUCommandBufferCallbackErrorTimeout".into(),
            )),
        )
        .unwrap_err();
        assert!(err.is_command_buffer_timeout(), "{err}");
        assert!(store.is_empty(), "the timed-out chunk's snapshot goes");
        assert!(tombs[0].iter().any(|t| t.cause == Cause::Cleared));
        // A non-timeout eval error is swallowed into the cancel, store kept.
        store.push(snap(&a[..128], &[], false));
        assert!(
            settle_aborted_prefill(&mut store, &mut tombs, Err(Error::Mlx("oom".into()))).is_ok()
        );
        assert_eq!(store.len(), 1);
        assert!(settle_aborted_prefill(&mut store, &mut tombs, Ok(())).is_ok());
    }

    #[test]
    fn a_longer_snapshot_of_the_other_mode_does_not_make_a_middle() {
        let a: Vec<u32> = (0..20).collect();
        let mut short = meta(&a[..8], &[], 4);
        let mut long = meta(&a[..16], &[], 4);
        assert!(extended(&[short, long], 0));
        long.ablated = true;
        assert!(!extended(&[short, long], 0));
        short.ablated = true;
        assert!(extended(&[short, long], 0));
    }

    #[test]
    fn eviction_drops_victims_into_their_own_mode_tombs() {
        let a: Vec<u32> = (0..20).collect();
        let mut store = Vec::new();
        let mut tombs: [Tombs; 2] = Default::default();
        store_snapshot(&mut store, &mut tombs, snap(&a[..8], &[], true), 10, 8);
        store_snapshot(&mut store, &mut tombs, snap(&a[..12], &[], false), 10, 8);
        assert_eq!((tombs[1].len(), tombs[0].len()), (1, 0));
    }

    #[test]
    fn prefix_victim_keeps_each_sessions_last_snapshot_and_the_anchor() {
        let a: Vec<u32> = (0..12).collect();
        let b: Vec<u32> = (100..112).collect();
        // LRU order: session a's 4, 8 and tail 10, then b's 8.
        let snaps = [
            meta(&a[..4], &[], 4),
            meta(&a[..8], &[], 4),
            meta(&a[..10], &[], 4),
            meta(&b[..8], &[], 4),
        ];
        // a[..4] is a middle (a[..8] extends it).
        assert_eq!(prefix_victim(&snaps), 0);
        assert_eq!(prefix_victim(&snaps[1..]), 0);
        // Only tails left: the oldest goes.
        assert_eq!(prefix_victim(&snaps[2..]), 0);
        // The system-prefix anchor outlives the middles after it.
        let snaps = [
            anchor(&a[..4], 4),
            meta(&a[..8], &[4], 4),
            meta(&a[..10], &[4], 4),
        ];
        assert_eq!(prefix_victim(&snaps), 1);
    }

    // ---- replay of a recorded omp session ---------------------------------

    /// Rules of the build that served that session: a
    /// snapshot that a longer one extends is a middle, tips included.
    fn legacy_budget_victim(snaps: &[SnapMeta]) -> usize {
        let older = snaps.len().saturating_sub(1);
        let mut best: Option<usize> = None;
        for i in 0..older {
            if !snaps[i].anchor
                && extended(snaps, i)
                && best.is_none_or(|b| snaps[i].tokens.len() > snaps[b].tokens.len())
            {
                best = Some(i);
            }
        }
        best.unwrap_or(0)
    }

    fn legacy_victim(snaps: &[SnapMeta]) -> usize {
        let older = snaps.len().saturating_sub(1);
        (0..older)
            .find(|&i| !snaps[i].anchor && extended(snaps, i))
            .unwrap_or(0)
    }

    /// Unique ids: `n` tokens of stream `tag`.
    fn stream(tag: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| tag * 1_000_000 + i).collect()
    }

    struct Sim {
        store: Vec<PrefixSnapshot<()>>,
        tombs: [Tombs; 2],
        budget: usize,
        slots: usize,
        legacy: bool,
    }

    /// What one replayed request found: the tokens it reused and the verdict.
    struct Seen {
        hit: usize,
        report: PrefixReport,
    }

    impl Sim {
        fn new(legacy: bool) -> Self {
            Self {
                store: Vec::new(),
                tombs: Default::default(),
                budget: 131_072,
                slots: 8,
                legacy,
            }
        }

        /// One request the way `prefill_logits` runs it: take the longest
        /// snapshot the plan continues, prefill the rest in plan chunks and
        /// store the snapshots `snapshot_after` selects. `stop_after` chunks
        /// model a request the client aborted.
        fn request(&mut self, tokens: &[u32], splits: &[usize], stop_after: usize) -> Seen {
            self.request_as(tokens, splits, stop_after, PrefixUse::Auto)
        }

        fn request_as(
            &mut self,
            tokens: &[u32],
            splits: &[usize],
            stop_after: usize,
            usage: PrefixUse,
        ) -> Seen {
            let plan = ChunkPlan::new(tokens.len() - 1, 1024, splits);
            let (n, t) = (
                self.store.len(),
                self.store.iter().map(|s| s.tokens.len()).sum::<usize>(),
            );
            let snaps: Vec<SnapMeta> = self.store.iter().map(PrefixSnapshot::meta).collect();
            let found = prefix_hit(&snaps, tokens, &plan);
            let (hit, kind) = match found {
                Some(i) => {
                    let s = self.store.remove(i);
                    let out = (s.tokens.len(), s.kind().hit_kind());
                    self.store.push(s);
                    out
                }
                None => (0, HitKind::None),
            };
            let cands: Vec<Cand> = self
                .store
                .iter()
                .map(|s| Cand {
                    tokens: &s.tokens,
                    splits: &s.splits,
                    chunk: s.chunk,
                })
                .collect();
            let verdict = classify(true, &cands, &self.tombs[0], tokens, &plan, hit);
            let report = PrefixReport {
                prompt_tokens: tokens.len(),
                hit_tokens: hit,
                hit_kind: kind,
                verdict,
                store_snapshots: n,
                store_tokens: t,
            };
            for (k, chunk) in plan.chunks_from(hit).into_iter().enumerate() {
                if k == stop_after {
                    break;
                }
                if plan.snapshot_after(&chunk, 4096) {
                    let kind = SnapKind::at(&plan, chunk.end);
                    let snap = PrefixSnapshot {
                        tokens: tokens[..chunk.end].to_vec(),
                        splits: plan.splits_below(chunk.end).to_vec(),
                        chunk: plan.chunk(),
                        anchor: kind == SnapKind::Anchor,
                        tip: kind == SnapKind::Tip,
                        ablated: false,
                        cache: (),
                        draft: None,
                    };
                    if self.legacy {
                        store_snapshot_with(
                            &mut self.store,
                            &mut self.tombs,
                            snap,
                            self.budget,
                            self.slots,
                            (legacy_budget_victim, legacy_victim),
                        );
                    } else {
                        store_for_request(
                            &mut self.store,
                            &mut self.tombs,
                            snap,
                            self.budget,
                            self.slots,
                            usage,
                        );
                    }
                }
            }
            Seen { hit, report }
        }
    }

    /// The requests of that session, token counts from omp's usage records
    /// (`contextSnapshot.promptTokens`) and the SSD snapshot sizes; the system
    /// prefix (first split) is the 32 076 tokens every turn reused. Each main
    /// turn is followed by side requests on the same conversation (omp
    /// `title-fork`, `composer-prediction`): the main prompt up to its
    /// generation header, plus the assistant answer re-rendered and a
    /// different tail. Returns the hits of the three main turns after the
    /// first and the verdict of the second.
    fn replay_omp_session(legacy: bool) -> (Vec<usize>, Seen) {
        let sys = stream(1, 32_076);
        let mut sim = Sim::new(legacy);

        // main turn 1: cold, 40 965 tokens, generation header at 40 963.
        let p1: Vec<u32> = [sys.clone(), stream(2, 40_963 - 32_076), stream(3, 2)].concat();
        let s1 = [32_076, 40_963];
        assert_eq!(p1.len(), 40_965);
        let seen1 = sim.request(&p1, &s1, usize::MAX);
        assert_eq!(seen1.hit, 0);

        // title-fork: main prompt to its header, the answer (reasoning
        // dropped: new tokens), the user's next message and the title ask.
        let p2: Vec<u32> = [p1[..40_963].to_vec(), stream(4, 1_391), stream(5, 2)].concat();
        let s2 = [32_076, 40_963, p2.len() - 2];
        sim.request(&p2, &s2, usize::MAX);

        // main turn 2: 42 216 tokens, header at 42 214.
        let p3: Vec<u32> = [p1[..40_963].to_vec(), stream(6, 1_251), stream(7, 2)].concat();
        let s3 = [32_076, 40_963, 42_214];
        assert_eq!(p3.len(), 42_216);
        let seen3 = sim.request(&p3, &s3, usize::MAX);

        // title-fork and composer-prediction on turn 2.
        for (tag, extra) in [(8, 1_640), (9, 1_580)] {
            let p: Vec<u32> = [
                p3[..42_214].to_vec(),
                stream(tag, extra),
                stream(tag + 10, 2),
            ]
            .concat();
            let s = [32_076, 40_963, 42_214, p.len() - 2];
            sim.request(&p, &s, usize::MAX);
        }

        // main turn 3: 43 803 tokens, header at 43 801.
        let p6: Vec<u32> = [p3[..42_214].to_vec(), stream(30, 1_587), stream(31, 2)].concat();
        let s6 = [32_076, 40_963, 42_214, 43_801];
        assert_eq!(p6.len(), 43_803);
        let seen6 = sim.request(&p6, &s6, usize::MAX);
        (vec![seen3.hit, seen6.hit], seen3)
    }

    /// The reproduction: under the old victim rules the side requests' tips
    /// made the main turn's tip an "extended middle" and dropped it, so turn 2
    /// and 3 continued from the system-prefix anchor (32 076) as in the log
    /// (cacheRead 32 076 twice), and the verdict says so.
    #[test]
    fn legacy_rules_drop_the_main_tip_to_the_anchor() {
        let (hits, seen) = replay_omp_session(true);
        assert_eq!(hits[0], 32_076, "turn 2 fell back to the anchor");
        assert_eq!(seen.report.hit_kind, HitKind::Anchor);
        assert_eq!(seen.report.verdict.reason, MissReason::Evicted);
        assert_eq!(seen.report.verdict.lost, 40_963);
        assert!(hits[1] < 42_214, "turn 3 lost its tip too: {hits:?}");
    }

    /// The fix: crossings go before any tip, so both turns continue from the
    /// previous turn's generation header, with nothing lost.
    #[test]
    fn tips_outlive_crossings_so_agent_turns_continue_from_the_last_header() {
        let (hits, seen) = replay_omp_session(false);
        assert_eq!(hits, vec![40_963, 42_214]);
        assert_eq!(seen.report.hit_kind, HitKind::Tip);
        assert_eq!(seen.report.verdict.reason, MissReason::None);
    }

    #[test]
    fn eviction_drops_crossings_before_tips_and_tips_by_recency() {
        let a: Vec<u32> = (0..40).collect();
        let b: Vec<u32> = (100..140).collect();
        // LRU order: anchor 4, a's crossing 8, a's tip 20, side tip b 30 (b
        // extends a[..20]'s tokens only up to 20), newest a's tip 36.
        let side: Vec<u32> = a[..20].iter().chain(&b[..10]).copied().collect();
        let snaps = [
            anchor(&a[..4], 4),
            meta(&a[..8], &[4], 4),
            tip(&a[..20], &[4], 4),
            tip(&side, &[4, 20], 4),
            tip(&a[..36], &[4, 20], 4),
        ];
        // The crossing first, whatever else a longer snapshot extends.
        assert_eq!(prefix_victim(&snaps), 1);
        assert_eq!(prefix_budget_victim(&snaps), 1);
        // Without crossings the tips and the anchor go least recently used
        // first: the anchor was touched longest ago here, then a's tip 20
        // (extended by a[..36] and the side tip, but not judged by that).
        assert_eq!(prefix_victim(&snaps[2..]), 0);
        assert_eq!(prefix_budget_victim(&snaps[2..]), 0);
        // The newest is never the victim.
        assert_eq!(prefix_victim(&snaps[3..]), 0);
    }

    /// Five agent turns of 41k-46k tokens, each followed by a title-fork and a
    /// composer-prediction request on the same conversation, under the default
    /// budget: every main turn continues from the previous turn's header.
    #[test]
    fn five_agent_turns_with_side_requests_each_continue_from_the_previous_header() {
        let mut sim = Sim::new(false);
        let sys = stream(1, 32_076);
        let mut history: Vec<u32> = [sys.clone(), stream(2, 8_887)].concat();
        let mut splits = vec![32_076];
        let mut last_header = 0usize;
        for turn in 0..5u32 {
            let mut prompt = history.clone();
            prompt.extend(stream(100 + turn, 2)); // header + think tag
            let mut s = splits.clone();
            s.push(prompt.len() - 2);
            let seen = sim.request(&prompt, &s, usize::MAX);
            if turn > 0 {
                assert_eq!(seen.hit, last_header, "turn {turn}: {:?}", seen.report);
                assert_eq!(seen.report.verdict.reason, MissReason::None);
            }
            last_header = prompt.len() - 2;
            // The two side requests: this prompt to its header, then another tail.
            for side in 0..2u32 {
                let mut p = prompt[..last_header].to_vec();
                p.extend(stream(200 + turn * 4 + side, 1_400 + 60 * side as usize));
                p.extend(stream(300 + turn * 4 + side, 2));
                let mut s2 = s.clone();
                s2.push(p.len() - 2);
                sim.request(&p, &s2, usize::MAX);
            }
            // The next main turn: the header, then the answer and a tool result.
            history = prompt[..last_header].to_vec();
            history.extend(stream(400 + turn, 1_250));
            splits = s.clone();
        }
    }

    /// One omp-like stream: a system prefix of `sys` tokens, then turns that
    /// each add `step` tokens to the history. Returns the prompt and its
    /// split points (system end and every generation header) for turn `turn`.
    fn agent_turn(sys: usize, first: usize, step: usize, turn: usize) -> (Vec<u32>, Vec<usize>) {
        let mut prompt = [stream(1, sys), stream(2, first)].concat();
        let mut splits = vec![sys];
        for k in 0..=turn {
            splits.push(prompt.len());
            prompt.extend(stream(100 + k as u32, 2));
            if k < turn {
                prompt.extend(stream(500 + k as u32, step));
            }
        }
        (prompt, splits)
    }

    fn budget_sim() -> Sim {
        let mut sim = Sim::new(false);
        sim.budget = 196_608;
        sim
    }

    /// A measured agent session: a 30K anchor and tips of 54K to 98K under the
    /// 196 608 budget. The tips and the anchor were all rank 2, and the anchor
    /// (touched before the tip, so the oldest) went instead of the dead old tip:
    /// 6 of 9 post-compaction requests became full misses. A declared main turn
    /// keeps the anchor; an undeclared one keeps the old rule (each turn still
    /// hits the previous tip).
    #[test]
    fn the_anchor_survives_growing_tips_and_each_turn_hits_the_previous_tip() {
        for usage in [PrefixUse::Auto, PrefixUse::Main] {
            let mut sim = budget_sim();
            let mut last_header = 0;
            for turn in 0..12 {
                let (prompt, splits) = agent_turn(30_000, 24_000, 4_000, turn);
                let seen = sim.request_as(&prompt, &splits, usize::MAX, usage);
                if turn > 0 {
                    assert_eq!(
                        seen.hit, last_header,
                        "{usage:?} turn {turn}: {:?}",
                        seen.report
                    );
                    assert_eq!(seen.report.hit_kind, HitKind::Tip);
                }
                last_header = prompt.len() - 2;
                if usage == PrefixUse::Main {
                    assert!(sim.store.iter().any(|s| s.anchor), "turn {turn}");
                }
            }
            assert!(last_header > 90_000);
        }
    }

    /// A declared main turn replaces the tip it extended: one stream, one tip.
    #[test]
    fn a_main_turn_replaces_the_tip_it_extended() {
        let mut sim = budget_sim();
        for turn in 0..6 {
            let (prompt, splits) = agent_turn(30_000, 24_000, 4_000, turn);
            sim.request_as(&prompt, &splits, usize::MAX, PrefixUse::Main);
            let tips = sim.store.iter().filter(|s| s.tip).count();
            assert_eq!(tips, 1, "turn {turn}");
        }
    }

    /// With the signal: a side request on the main conversation extends
    /// the main tip, yet writes nothing, so the next main turn still hits the
    /// main tip at a context where two tips and the anchor overflow the
    /// budget (anchor 30K + 2 x 98K).
    #[test]
    fn a_read_only_side_request_leaves_the_store_and_the_main_tip_alone() {
        let mut sim = budget_sim();
        let (p1, s1) = agent_turn(30_000, 40_000, 4_000, 0);
        sim.request_as(&p1, &s1, usize::MAX, PrefixUse::Main);
        let (p2, s2) = agent_turn(30_000, 40_000, 4_000, 1);
        let seen2 = sim.request_as(&p2, &s2, usize::MAX, PrefixUse::Main);
        assert_eq!(seen2.hit, p1.len() - 2);
        let header = p2.len() - 2;
        let before = sim.store.iter().map(|s| s.tokens.len()).collect::<Vec<_>>();
        let longest_before = before.iter().copied().max().unwrap();
        assert_eq!(longest_before, header);

        for side in 0..2u32 {
            let mut p = p2[..header].to_vec();
            p.extend(stream(200 + side, 1_500));
            p.extend(stream(300 + side, 2));
            let mut s = s2.clone();
            s.push(p.len() - 2);
            let seen = sim.request_as(&p, &s, usize::MAX, PrefixUse::ReadOnly);
            assert_eq!(seen.hit, header, "the side request reads the main tip");
            let after = sim.store.iter().map(|s| s.tokens.len()).collect::<Vec<_>>();
            assert_eq!(after.len(), before.len());
            assert_eq!(
                after.iter().copied().max().unwrap(),
                longest_before,
                "no side snapshot becomes the longest, the one the disk store takes"
            );
        }

        let mut p3 = p2[..header].to_vec();
        p3.extend(stream(400, 4_000));
        p3.extend(stream(401, 2));
        let mut s3 = s2.clone();
        s3.push(p3.len() - 2);
        let seen3 = sim.request_as(&p3, &s3, usize::MAX, PrefixUse::Main);
        assert_eq!(seen3.hit, header);
        assert_eq!(seen3.report.hit_kind, HitKind::Tip);
        assert!(sim.store.iter().any(|s| s.anchor));
    }

    /// Without any declaration the old reproduction stays fixed: the main
    /// tip is not erased by the side request that extends it.
    #[test]
    fn an_undeclared_side_request_does_not_erase_the_main_tip() {
        let (hits, seen) = replay_omp_session(false);
        assert_eq!(hits, vec![40_963, 42_214]);
        assert_eq!(seen.report.verdict.reason, MissReason::None);
    }

    #[test]
    fn a_main_tip_replaces_only_tips_of_its_own_ablation_mode() {
        let a: Vec<u32> = (0..40).collect();
        let mut store = Vec::new();
        let mut tombs: [Tombs; 2] = Default::default();
        store_snapshot(&mut store, &mut tombs, snap(&a[..20], &[4], false), 1000, 8);
        store_snapshot(&mut store, &mut tombs, snap(&a[..20], &[4], true), 1000, 8);
        store_for_request(
            &mut store,
            &mut tombs,
            snap(&a[..36], &[4, 20], true),
            1000,
            8,
            PrefixUse::Main,
        );
        let kept: Vec<(usize, bool)> = store.iter().map(|s| (s.tokens.len(), s.ablated)).collect();
        assert_eq!(kept, vec![(20, false), (36, true)]);
        store_for_request(
            &mut store,
            &mut tombs,
            snap(&a[..38], &[4, 20], false),
            1000,
            8,
            PrefixUse::ReadOnly,
        );
        assert_eq!(store.len(), 2);
    }

    #[test]
    fn the_anchor_outranks_the_tips() {
        let a: Vec<u32> = (0..40).collect();
        let b: Vec<u32> = (100..140).collect();
        let snaps = [
            anchor(&a[..4], 4),
            tip(&a[..20], &[4], 4),
            tip(&b[..30], &[4], 4),
            tip(&a[..36], &[4, 20], 4),
        ];
        assert_eq!(prefix_victim(&snaps), 1);
        assert_eq!(prefix_budget_victim(&snaps), 1);
        let snaps = [anchor(&a[..4], 4), tip(&a[..36], &[4], 4)];
        assert_eq!(prefix_budget_victim(&snaps), 0, "only the newest is spared");
    }

    #[test]
    fn the_chunk_size_comes_from_the_env_validated() {
        assert_eq!(prefill_chunk_from(None), DEFAULT_PREFILL_CHUNK);
        assert_eq!(DEFAULT_PREFILL_CHUNK, 1024);
        assert_eq!(prefill_chunk_from(Some("")), DEFAULT_PREFILL_CHUNK);
        assert_eq!(prefill_chunk_from(Some(" 2048 ")), 2048);
        assert_eq!(prefill_chunk_from(Some("256")), 256);
        assert_eq!(
            prefill_chunk_from(Some("1000")),
            1000,
            "no alignment required"
        );
        assert_eq!(prefill_chunk_from(Some("1")), 1);
        assert_eq!(prefill_chunk_from(Some("0")), DEFAULT_PREFILL_CHUNK);
        assert_eq!(prefill_chunk_from(Some("-5")), DEFAULT_PREFILL_CHUNK);
        assert_eq!(prefill_chunk_from(Some("2k")), DEFAULT_PREFILL_CHUNK);
        assert_eq!(prefill_chunk_from(Some("100000")), MAX_PREFILL_CHUNK);
    }

    #[test]
    fn an_explicit_prefill_chunk_beats_the_budget_plan_which_beats_the_default() {
        assert_eq!(prefill_chunk_for(None, None), DEFAULT_PREFILL_CHUNK);
        assert_eq!(prefill_chunk_for(Some(""), None), DEFAULT_PREFILL_CHUNK);
        assert_eq!(prefill_chunk_for(Some("256"), None), 256);
        assert_eq!(prefill_chunk_for(None, Some(2048)), 2048);
        assert_eq!(prefill_chunk_for(Some(" "), Some(16)), 16);
        assert_eq!(prefill_chunk_for(Some("512"), Some(2048)), 512);
        assert_eq!(prefill_chunk_for(None, Some(0)), 1);
        assert_eq!(prefill_chunk_for(None, Some(100_000)), MAX_PREFILL_CHUNK);
    }

    #[test]
    fn the_prefill_trace_is_off_without_a_path_and_writes_json_lines() {
        let dir = std::env::temp_dir().join(format!("tachyon-trace-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(PrefillTrace::from_value(None).is_none());
        assert!(PrefillTrace::from_value(Some("".into())).is_none());
        assert!(
            std::fs::read_dir(&dir).unwrap().next().is_none(),
            "no file when off"
        );
        assert!(PrefillTrace::from_value(Some(dir.join("missing/x.jsonl").into())).is_none());

        let path = dir.join("trace.jsonl");
        let mut trace = PrefillTrace::from_value(Some(path.clone().into())).expect("on");
        let plan = ChunkPlan::new(2500, 1024, &[300, 2500]);
        let t0 = Instant::now();
        trace.begin(2501, &plan, 0, "none", t0);
        trace.chunk("chunk", 0, 300, t0, Some((300, 123_456, 0.25)));
        trace.chunk("chunk", 300, 1024, t0, None);
        trace.chunk("step", 2500, 1, t0, None);
        drop(trace);
        tachyon_model::qwen4::layers::set_ple_gather_counting(false);
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<serde_json::Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).expect("valid JSON line"))
            .collect();
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[0]["event"], "prefill");
        assert_eq!(lines[0]["splits"], serde_json::json!([300, 2500]));
        assert_eq!(lines[0]["chunk"], 1024);
        assert_eq!(lines[1]["event"], "chunk");
        assert_eq!(lines[1]["snapshot"]["bytes"], 123_456);
        assert_eq!(
            (lines[2]["start"].as_u64(), lines[2]["len"].as_u64()),
            (Some(300), Some(1024))
        );
        assert!(lines[2]["snapshot"].is_null());
        assert_eq!(lines[3]["event"], "step");
        for l in &lines[1..] {
            for k in ["ms", "active", "cache", "peak", "ple_ms", "ple_rows"] {
                assert!(l[k].is_number(), "{k} in {l}");
            }
            assert_eq!(l["id"], 1);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn last_row_takes_only_the_final_position() {
        let values = [1.0f32, 2.0, 3.0, 10.0, 20.0, 30.0, 100.0, 200.0, 300.0];
        let logits = MlxArray::from_f32(&[1, 3, 3], &values).unwrap();
        assert_eq!(last_row(&logits, 3).unwrap(), vec![100.0, 200.0, 300.0]);
        assert!(last_row(&logits, 2).is_err(), "rows must match the logits");
        assert!(last_row(&logits, 0).is_err());
        let single = MlxArray::from_f32(&[1, 1, 3], &[10.0f32, 20.0, 30.0]).unwrap();
        assert_eq!(last_row(&single, 1).unwrap(), vec![10.0, 20.0, 30.0]);
    }

    /// Split prefill advances the same chunk plan and returns the same
    /// last-row logits (bit for bit) as one unbounded prefill.
    #[test]
    fn split_prefill_matches_unsplit_prefill_exactly() {
        use tachyon_model::sampling::argmax;

        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tachyon-torch/fixtures/tiny");
        if !dir.join("model.safetensors").is_file() {
            eprintln!("tiny qwen4 fixture absent, skipped");
            return;
        }
        let tokens: Vec<u32> = (0..300u32).map(|i| (i * 7 + 3) % 512).collect();

        let mut plain = ModelGraph::load(&dir).expect("load tiny checkpoint");
        plain.set_prefix_enabled(false);
        plain.prefix_disk = None;
        let want = plain.prefill(&tokens).expect("unsplit prefill");
        let want_token = plain.prefill_token(&tokens).expect("unsplit token");

        let mut split = ModelGraph::load(&dir).expect("load tiny checkpoint");
        split.set_prefix_enabled(false);
        split.prefix_disk = None;
        split.prefill_chunk = 64;
        split.prefill_chunk_configured = 64;
        let mut run = split
            .prefill_begin(&tokens, false, false)
            .expect("split prefill begin");
        let mut pending = 0usize;
        let got = loop {
            let mut hidden: Option<&mut Vec<MlxArray>> = None;
            match split
                .prefill_advance(&mut run, 64, &mut hidden)
                .expect("split prefill advance")
            {
                None => pending += 1,
                Some(logits) => break logits.to_vec_f32().expect("split logits"),
            }
        };
        assert!(pending >= 2, "the split prefill yielded between chunks");
        assert_eq!(got, want, "split prefill logits differ from unsplit");
        assert_eq!(argmax(&got), want_token);

        let mut api = ModelGraph::load(&dir).expect("load tiny checkpoint");
        api.set_prefix_enabled(false);
        api.prefix_disk = None;
        api.prefill_chunk = 64;
        api.prefill_chunk_configured = 64;
        assert!(api.start_split_prefill(&tokens, None).expect("start"));
        let mut steps = 0usize;
        let token = loop {
            match api.step_split_prefill(64).expect("step") {
                SplitPrefill::Pending => steps += 1,
                SplitPrefill::Done(token) => break token,
            }
        };
        assert!(steps >= 2, "step_split_prefill yielded between chunks");
        assert_eq!(token, want_token);
    }

    /// The real graph marks its live cache owned only while a request is
    /// using it, and clears ownership on every drop/cancel/abort path.
    #[test]
    fn live_ownership_follows_prefill_and_resume_lifecycle() {
        use crate::worker::ResumeStep;

        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tachyon-torch/fixtures/tiny");
        if !dir.join("model.safetensors").is_file() {
            eprintln!("tiny qwen4 fixture absent, skipped");
            return;
        }
        let tokens: Vec<u32> = (0..300u32).map(|i| (i * 7 + 3) % 512).collect();
        let mut graph = ModelGraph::load(&dir).expect("load tiny checkpoint");
        graph.set_prefix_enabled(false);
        graph.prefix_disk = None;
        graph.prefill_chunk = 64;
        graph.prefill_chunk_configured = 64;

        assert!(!graph.live_owned, "loaded graph owns no live cache");
        let _ = graph.prefill_token(&tokens).expect("prefill");
        assert!(graph.live_owned, "prefill marks the live cache owned");
        graph.release_live();
        assert!(!graph.live_owned, "release_live idles the live cache");

        assert!(graph.start_split_prefill(&tokens, None).expect("start"));
        assert!(graph.live_owned, "split prefill start owns the live cache");
        while matches!(
            graph.step_split_prefill(64).expect("split step"),
            SplitPrefill::Pending
        ) {}
        assert!(
            graph.live_owned,
            "completed split prefill remains owned until released"
        );
        graph.release_live();
        assert!(!graph.live_owned);

        let prompt = &tokens[..128];
        let generated = &tokens[..4];
        assert!(
            graph
                .start_resume(prompt, generated, None, &[])
                .expect("start resume")
        );
        assert!(graph.live_owned, "resume start owns the live cache");
        let mut steps = 0usize;
        while matches!(
            graph.step_resume(64).expect("resume step"),
            ResumeStep::Pending
        ) {
            steps += 1;
        }
        assert!(steps >= 1, "resume yielded between chunks");
        assert!(
            graph.live_owned,
            "completed resume remains owned until parked"
        );
        graph.cancel_resume();
        assert!(!graph.live_owned, "cancel_resume idles the live cache");

        assert!(graph.start_split_prefill(&tokens, None).expect("start"));
        assert!(graph.live_owned);
        graph.drop_in_progress();
        assert!(!graph.live_owned, "drop_in_progress idles the live cache");

        assert!(graph.start_split_prefill(&tokens, None).expect("start"));
        assert!(graph.live_owned);
        graph.discard_prefill_state();
        assert!(
            !graph.live_owned,
            "discard_prefill_state idles the live cache"
        );

        assert!(graph.start_split_prefill(&tokens, None).expect("start"));
        assert!(graph.live_owned);
        graph.set_cancel(Some(Arc::new(AtomicBool::new(true))));
        assert!(
            matches!(graph.step_split_prefill(64), Err(Error::Cancelled)),
            "cancelled prefill returns Cancelled"
        );
        assert!(!graph.live_owned, "aborted prefill idles the live cache");
        graph.set_cancel(None);
    }

    /// Differential on the dense prefill path at the first cached-decode
    /// divergence point. Python full prefill of `prompt + tokens[..19]` picks
    /// 7873; Python cached decode picks 11. Rust must match the prefill path.
    #[test]
    #[ignore = "loads the 32 GB Qwen4 checkpoint; set TACHYON_RUN_QWEN4=1 and run alone"]
    fn qwen4_prefill53_matches_python() {
        if std::env::var_os("TACHYON_RUN_QWEN4").is_none() {
            eprintln!("qwen4 prefill: set TACHYON_RUN_QWEN4=1");
            return;
        }
        let dir = checkpoint_dir();
        if !dir.join("model.safetensors.index.json").is_file() {
            eprintln!("qwen4 prefill: checkpoint absent, skipped");
            return;
        }
        let prompt = read_golden_ids("prompt_ids.json");
        let want = read_golden_ids("tokens128.json");
        let mut ids = prompt;
        ids.extend_from_slice(&want[..19]);
        let model = Model::load_dir(&dir).expect("load Qwen4 checkpoint");
        let logits = model.forward(&ids).expect("forward");
        let all = logits.to_vec_f32().expect("logits");
        let vocab = model.cfg.vocab;
        let row = &all[(ids.len() - 1) * vocab..ids.len() * vocab];
        let got = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        // Matches the Python full-prefill reference; the cached reference is 11.
        assert_eq!(got, 7873, "dense prefill token at length {}", ids.len());
    }
    /// Golden end-to-end run: `prompt_ids.json` -> 128 greedy tokens, compared
    /// with `tokens128.json`. Loads the 32 GB checkpoint, so it is ignored and
    /// additionally gated on `TACHYON_RUN_QWEN4=1`; run it alone, one process
    /// at a time:
    /// `cargo test -p tachyon-engine --lib --ignored qwen4_tokens128_golden`.
    #[test]
    #[ignore = "loads the 32 GB Qwen4 checkpoint; set TACHYON_RUN_QWEN4=1 and run alone"]
    fn qwen4_tokens128_golden() {
        if std::env::var_os("TACHYON_RUN_QWEN4").is_none() {
            eprintln!("qwen4 golden: set TACHYON_RUN_QWEN4=1 to load the 32 GB checkpoint");
            return;
        }
        let dir = checkpoint_dir();
        if !dir.join("model.safetensors.index.json").is_file() {
            eprintln!("qwen4 golden: checkpoint absent, skipped");
            return;
        }
        let prompt = read_golden_ids("prompt_ids.json");
        let want = read_golden_ids("tokens128.json");

        let model = Model::load_dir(&dir).expect("load Qwen4 checkpoint");
        let mut worker = Worker::new(ModelGraph::new(model));
        let got = worker
            .generate_greedy(&prompt, want.len())
            .expect("generate");
        assert_eq!(got.len(), want.len());
        assert_eq!(got, want, "greedy tokens diverge from tokens128.json");
    }

    fn rollback_run(graph: &mut ModelGraph, prompt: &[u32]) -> (Vec<u32>, Vec<u32>) {
        let mut out = vec![graph.prefill_token(prompt).expect("prefill")];
        for i in 0..9 {
            let last = *out.last().unwrap();
            let feed = match (i % 3, last) {
                (2, 13) => 14,
                (2, _) => 13,
                _ => last,
            };
            out.push(graph.decode_token(feed).expect("decode"));
        }
        let logits = graph.decode(*out.last().unwrap()).expect("logits");
        let next = tachyon_model::sampling::argmax(&logits) as u32;
        out.push(graph.decode_token_last(next).expect("last token"));
        let tail = graph.decode(*out.last().unwrap()).expect("tail logits");
        (out, tail.iter().map(|v| v.to_bits()).collect())
    }

    /// A prefill cancelled mid-way returns `Cancelled`, leaves no resident
    /// prompt, and the same prompt prefilled afterwards gives the token a
    /// clean run gives.
    #[test]
    #[ignore = "loads the 32 GB Qwen4 checkpoint; set TACHYON_RUN_QWEN4=1 and run alone"]
    fn qwen4_cancelled_prefill_leaves_a_consistent_graph() {
        if std::env::var_os("TACHYON_RUN_QWEN4").is_none() {
            eprintln!("qwen4 cancel: set TACHYON_RUN_QWEN4=1");
            return;
        }
        let dir = checkpoint_dir();
        if !dir.join("model.safetensors.index.json").is_file() {
            eprintln!("qwen4 cancel: checkpoint absent, skipped");
            return;
        }
        let prompt: Vec<u32> = (0..6000u32).map(|i| 100 + i * 7 % 5000).collect();
        let mut graph = ModelGraph::load(&dir).expect("load");
        let want = graph.prefill_token(&prompt).expect("clean prefill");
        graph.clear_prefix();

        let flag = Arc::new(AtomicBool::new(false));
        graph.set_cancel(Some(Arc::clone(&flag)));
        let trigger = Arc::clone(&flag);
        let t = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(400));
            trigger.store(true, Ordering::SeqCst);
        });
        let started = std::time::Instant::now();
        let out = graph.prefill_token(&prompt);
        t.join().unwrap();
        assert!(matches!(out, Err(Error::Cancelled)), "{out:?}");
        eprintln!("cancelled after {:?}", started.elapsed());
        assert!(graph.sequence().is_empty());
        assert!(matches!(
            graph.decode_token(1),
            Err(Error::InvalidConfig(_))
        ));

        graph.set_cancel(None);
        let got = graph.prefill_token(&prompt).expect("prefill after cancel");
        assert_eq!(got, want);
    }

    /// [`qwen4_cancelled_prefill_leaves_a_consistent_graph`] with the MTP head:
    /// the chunked MTP prefill polls the flag (before its first chunk too),
    /// drops the half prompt, and the next clean prefill gives the same token.
    /// The MTP path reuses no prefix (the head needs streams a snapshot does
    /// not carry).
    #[test]
    #[ignore = "loads the 32 GB Qwen4 checkpoint and the MTP head"]
    fn qwen4_mtp_cancelled_prefill_leaves_a_consistent_graph() {
        if std::env::var_os("TACHYON_RUN_QWEN4").is_none() {
            eprintln!("qwen4 mtp cancel: set TACHYON_RUN_QWEN4=1");
            return;
        }
        let dir = checkpoint_dir();
        if !dir.join("model.safetensors.index.json").is_file() {
            eprintln!("qwen4 mtp cancel: checkpoint absent, skipped");
            return;
        }
        let mtp_dir = std::env::var_os("TACHYON_MTP")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(".cache/qwen4-35b-mtp/q4"));
        if !mtp_dir.join("MTP.json").is_file() {
            eprintln!("qwen4 mtp cancel: no MTP head at {}", mtp_dir.display());
            return;
        }
        let prompt: Vec<u32> = (0..6000u32).map(|i| 100 + i * 7 % 5000).collect();
        let mut graph = ModelGraph::load(&dir).expect("load");
        graph.enable_mtp(&mtp_dir).expect("load MTP head");
        let want = graph.prefill_token(&prompt).expect("clean prefill");
        assert_eq!(graph.prefix_hit(), 0, "MTP prefill reused a prefix");
        graph.clear_prefix();

        // Set before the prompt: the chunk loop checks it before every chunk.
        let flag = Arc::new(AtomicBool::new(true));
        graph.set_cancel(Some(Arc::clone(&flag)));
        let out = graph.prefill_token(&prompt);
        assert!(matches!(out, Err(Error::Cancelled)), "{out:?}");
        assert!(graph.sequence().is_empty());
        assert!(matches!(
            graph.decode_token(1),
            Err(Error::InvalidConfig(_))
        ));

        graph.set_cancel(None);
        let got = graph.prefill_token(&prompt).expect("prefill after cancel");
        assert_eq!(got, want);
    }

    /// A step submitted ahead and then not taken must leave no trace: the same
    /// schedule, with tokens the lookahead did not predict, gives bit-identical
    /// tokens and logits with lookahead on and off.
    #[test]
    #[ignore = "loads the 32 GB Qwen4 checkpoint; set TACHYON_RUN_QWEN4=1 and run alone"]
    fn qwen4_lookahead_rollback_matches_plain_decode() {
        if std::env::var_os("TACHYON_RUN_QWEN4").is_none() {
            eprintln!("qwen4 rollback: set TACHYON_RUN_QWEN4=1");
            return;
        }
        let dir = checkpoint_dir();
        if !dir.join("model.safetensors.index.json").is_file() {
            eprintln!("qwen4 rollback: checkpoint absent, skipped");
            return;
        }
        let prompt = read_golden_ids("prompt_ids.json");
        let mut graph = ModelGraph::load(&dir).expect("load Qwen4 checkpoint");
        assert!(graph.lookahead, "the fused checkpoint supports lookahead");
        let ahead = rollback_run(&mut graph, &prompt);
        graph.lookahead = false;
        let plain = rollback_run(&mut graph, &prompt);
        assert_eq!(ahead.0, plain.0, "tokens");
        assert!(ahead.1 == plain.1, "logits after the schedule differ");
        eprintln!(
            "qwen4 rollback: {} tokens and the final logits match",
            ahead.0.len()
        );
    }

    /// A request of the parking test: its prompt, how it draws, and the host
    /// overrides the engine makes (a token replaced, a penalty escalation).
    struct Plan {
        prompt: Vec<u32>,
        params: Option<SampleParams>,
        /// Feed this token instead of the model's at this step (a forced
        /// think close).
        replace_at: Option<(usize, u32)>,
        /// Raise the penalties after taking this step's token.
        penalize_at: Option<usize>,
        steps: usize,
    }

    fn first_token(graph: &mut ModelGraph, plan: &Plan) -> u32 {
        match &plan.params {
            Some(p) => graph.prefill_token_sampled(&plan.prompt, p),
            None => graph.prefill_token(&plan.prompt),
        }
        .expect("prefill")
    }

    fn feed_of(plan: &Plan, step: usize, next: u32) -> u32 {
        match plan.replace_at {
            Some((k, t)) if k == step => t,
            _ => next,
        }
    }

    /// Every token the request takes alone, in the engine's order: take the
    /// token, maybe escalate, then decode it.
    fn alone(graph: &mut ModelGraph, plan: &Plan) -> Vec<u32> {
        let mut next = first_token(graph, plan);
        let mut out = Vec::new();
        for step in 0..plan.steps {
            let token = feed_of(plan, step, next);
            out.push(token);
            if plan.penalize_at == Some(step) {
                graph.set_sampling_penalties(1.5, 0.5).expect("penalties");
            }
            next = if step + 1 < plan.steps {
                graph.decode_token(token)
            } else {
                graph.decode_token_last(token)
            }
            .expect("decode");
        }
        out.push(next);
        out
    }

    /// The same requests parked and decoded together: the first `join`
    /// start, the rest join after `delay` steps.
    fn together(
        graph: &mut ModelGraph,
        plans: &[Plan],
        join: usize,
        delay: usize,
    ) -> (Vec<Vec<u32>>, Vec<usize>) {
        struct Run {
            plan: usize,
            id: u64,
            next: u32,
            step: usize,
        }
        let mut outs: Vec<Vec<u32>> = vec![Vec::new(); plans.len()];
        let mut runs: Vec<Run> = Vec::new();
        let mut rows = Vec::new();
        let admit = |graph: &mut ModelGraph, runs: &mut Vec<Run>, i: usize| {
            let next = first_token(graph, &plans[i]);
            let id = graph.park().expect("park");
            runs.push(Run {
                plan: i,
                id,
                next,
                step: 0,
            });
        };
        for i in 0..join {
            admit(graph, &mut runs, i);
        }
        let mut steps = 0;
        while !runs.is_empty() {
            if steps == delay {
                for i in join..plans.len() {
                    admit(graph, &mut runs, i);
                }
            }
            let mut feeds = Vec::new();
            for r in &runs {
                let plan = &plans[r.plan];
                let token = feed_of(plan, r.step, r.next);
                outs[r.plan].push(token);
                if plan.penalize_at == Some(r.step) {
                    graph
                        .set_parked_penalties(r.id, 1.5, 0.5)
                        .expect("penalties");
                }
                feeds.push(Feed {
                    id: r.id,
                    token,
                    more: r.step + 1 < plan.steps,
                });
            }
            rows.push(feeds.len());
            let tokens = graph.decode_parked(&feeds).expect("decode_parked");
            for (r, t) in runs.iter_mut().zip(tokens) {
                r.next = t;
                r.step += 1;
            }
            runs.retain(|r| {
                if r.step < plans[r.plan].steps {
                    return true;
                }
                outs[r.plan].push(r.next);
                graph.release(r.id);
                false
            });
            steps += 1;
        }
        (outs, rows)
    }

    /// `(pages swapped out, pages swapped in)` from `vm_stat`.
    #[cfg(target_os = "macos")]
    fn swap_pages() -> (u64, u64) {
        let vm = std::process::Command::new("vm_stat")
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default();
        let get = |key: &str| -> u64 {
            vm.lines()
                .find(|l| l.starts_with(key))
                .and_then(|l| l.split(':').nth(1))
                .and_then(|v| v.trim().trim_end_matches('.').parse().ok())
                .unwrap_or(0)
        };
        (get("Swapouts"), get("Swapins"))
    }

    /// Opt-in on a budgeted MLX run: `TACHYON_RUN_QWEN4=1 TACHYON_MEM_BUDGET=...`.
    /// Checks the graph's real memory report, that replaying a preempted
    /// request produces the same greedy tokens, and that the run does not
    /// swap.
    #[cfg(all(feature = "mlx", target_os = "macos"))]
    #[test]
    #[ignore = "loads the 32 GB Qwen4 checkpoint; set TACHYON_RUN_QWEN4=1 and TACHYON_MEM_BUDGET=..."]
    fn qwen4_memory_budget_replay_matches_solo_without_swap() {
        if std::env::var_os("TACHYON_RUN_QWEN4").is_none()
            || std::env::var_os("TACHYON_MEM_BUDGET").is_none()
        {
            eprintln!(
                "qwen4 memory budget: set TACHYON_RUN_QWEN4=1 and TACHYON_MEM_BUDGET=... to run"
            );
            return;
        }
        let dir = checkpoint_dir();
        if !dir.join("model.safetensors.index.json").is_file() {
            eprintln!("qwen4 memory budget: checkpoint absent, skipped");
            return;
        }
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).expect("tokenizer");
        let swap_before = swap_pages();
        let footprint_before = tachyon_model::qwen4::budget::process_footprint().unwrap_or(0);
        let mut graph = ModelGraph::load(&dir).expect("load Qwen4 checkpoint");
        graph.set_prefix_enabled(false);
        let report = graph.memory_budget();
        let limit = report.limit.expect("TACHYON_MEM_BUDGET sets a limit");
        assert_eq!(report.state_copies, 2);
        assert_eq!(
            report.kv_headroom,
            tachyon_model::qwen4::cache::KV_DECODE_HEADROOM
        );
        assert!(report.committed > 0 && report.kv_bytes_per_token > 0);
        let prompt = tokenizer.encode_chat_prompt("Write a haiku about autumn rain.");
        let n = 8usize;
        let solo: Vec<u32> = {
            let mut tokens = Vec::new();
            let mut next = graph.prefill_token(&prompt).expect("prefill");
            for _ in 0..n {
                tokens.push(next);
                next = graph.decode_token(next).expect("decode");
            }
            graph.drop_in_progress();
            tokens
        };
        // Prefill, decode two tokens, drop the cache (preemption), then replay
        // prompt + generated tokens without drawing and continue.
        let t0 = graph.prefill_token(&prompt).expect("prefill");
        let t1 = graph.decode_token(t0).expect("decode t0");
        let t2 = graph.decode_token(t1).expect("decode t1");
        graph.drop_in_progress();
        assert!(
            graph
                .start_resume(&prompt, &[t0, t1], None, &[])
                .expect("start resume")
        );
        let mut steps = 0usize;
        while let crate::worker::ResumeStep::Pending = graph.step_resume(64).expect("step resume") {
            steps += 1;
            assert!(steps < 10_000, "resume did not finish");
        }
        let mut got = vec![t0, t1];
        let mut next = t2;
        for _ in 2..n {
            got.push(next);
            next = graph.decode_token(next).expect("decode after resume");
        }
        assert_eq!(got, solo, "resumed greedy tokens differ from solo");
        let swap_after = swap_pages();
        assert_eq!(
            swap_after.0, swap_before.0,
            "the budgeted run swapped pages: {} -> {}",
            swap_before.0, swap_after.0
        );
        let footprint_after = tachyon_model::qwen4::budget::process_footprint().unwrap_or(0);
        assert!(
            footprint_after <= limit + (256 << 20),
            "process footprint {} bytes over budget {} bytes (+256 MiB slack); before {}",
            footprint_after,
            limit,
            footprint_before
        );
    }

    #[test]
    #[ignore = "loads the 32 GB Qwen4 checkpoint; set TACHYON_RUN_QWEN4=1 and run alone"]
    fn qwen4_parked_requests_decode_what_they_decode_alone() {
        if std::env::var_os("TACHYON_RUN_QWEN4").is_none() {
            eprintln!("qwen4 parked: set TACHYON_RUN_QWEN4=1");
            return;
        }
        let dir = checkpoint_dir();
        if !dir.join("model.safetensors.index.json").is_file() {
            eprintln!("qwen4 parked: checkpoint absent, skipped");
            return;
        }
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).expect("tokenizer");
        let mut graph = ModelGraph::load(&dir).expect("load Qwen4 checkpoint");
        graph.set_prefix_enabled(false);
        assert!(graph.batch_supported(), "the fused checkpoint batches");
        let vocab = tokenizer.vocab_size();
        let sampled = |seed: u64, history: bool| SampleParams {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            seed: Some(seed),
            vocab,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            history,
        };
        let the = tokenizer.encode(" the")[0];
        let long = |topic: &str| {
            let mut text = String::new();
            for i in 0..220 {
                text.push_str(&format!(
                    "Note {i} on {topic}: the {i}th observation differs from note {} by {} units. ",
                    i / 2,
                    (i * 37) % 101
                ));
            }
            text.push_str("Summarize the notes above in two sentences.");
            tokenizer.encode_chat_prompt(&text)
        };
        let chat = |text: &str| tokenizer.encode_chat_prompt(text);
        let plans = vec![
            Plan {
                prompt: chat("Write a haiku about autumn rain."),
                params: None,
                replace_at: None,
                penalize_at: None,
                steps: 40,
            },
            Plan {
                prompt: chat("Explain TCP versus UDP briefly."),
                params: None,
                replace_at: Some((14, the)),
                penalize_at: None,
                steps: 48,
            },
            Plan {
                prompt: chat("List five prime numbers and a fact about each."),
                params: Some(sampled(7, false)),
                replace_at: Some((14, the)),
                penalize_at: None,
                steps: 48,
            },
            Plan {
                prompt: chat("Describe a B-tree insertion that splits a node."),
                params: Some(sampled(11, true)),
                replace_at: None,
                penalize_at: Some(12),
                steps: 40,
            },
            Plan {
                prompt: long("river levels"),
                params: None,
                replace_at: None,
                penalize_at: None,
                steps: 32,
            },
            Plan {
                prompt: long("star brightness"),
                params: Some(sampled(5, false)),
                replace_at: None,
                penalize_at: None,
                steps: 24,
            },
        ];
        assert!(plans[4].prompt.len() > 2048 && plans[5].prompt.len() > 2048);
        // Parked sessions mirror the solo schedule, which steps ahead where
        // the model supports it: check both schedules.
        for lookahead in [true, false] {
            graph.set_lookahead(lookahead);
            let want: Vec<Vec<u32>> = plans.iter().map(|p| alone(&mut graph, p)).collect();
            let (got, rows) = together(&mut graph, &plans, 3, 5);
            assert!(graph.parked.is_empty());
            assert!(rows.contains(&plans.len()), "{rows:?}");
            for (i, (w, g)) in want.iter().zip(&got).enumerate() {
                let first = w.iter().zip(g).position(|(a, b)| a != b);
                assert_eq!(
                    w,
                    g,
                    "request {i} (prompt {} tokens) differs from step {first:?}",
                    plans[i].prompt.len()
                );
            }
            eprintln!(
                "qwen4 parked, lookahead {lookahead}: {} requests, {} tokens, batch rows {:?}..{:?}, all equal to decoding alone",
                plans.len(),
                want.iter().map(Vec::len).sum::<usize>(),
                rows.iter().min(),
                rows.iter().max()
            );
        }
    }
}

thread_local! {
    static SPEC_LAST: std::cell::Cell<Option<std::time::Instant>> = const { std::cell::Cell::new(None) };
    static SPEC_SUM: std::cell::RefCell<[f64; 6]> = const { std::cell::RefCell::new([0.0; 6]) };
}

/// `TACHYON_SPEC_PROFILE=1`: every 32 verifications, the mean milliseconds of
/// waiting for a verification and its draft, of drafting and submitting the
/// next one, and of the time between calls.
fn spec_profile(t: [std::time::Instant; 3]) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("TACHYON_SPEC_PROFILE").is_some()) {
        return;
    }
    SPEC_SUM.with(|s| {
        let mut s = s.borrow_mut();
        for i in 0..2 {
            s[i] += (t[i + 1] - t[i]).as_secs_f64() * 1e3;
        }
        s[5] += 1.0;
        if (s[5] as u64).is_multiple_of(32) {
            let n = s[5];
            eprintln!(
                "SPEC_PROFILE n={n} read={:.2} launch={:.2} between={:.2} mtp1_total={:.1} mtp2_total={:.1}",
                s[0] / n,
                s[1] / n,
                s[4] / n,
                s[2],
                s[3]
            );
        }
    });
}
