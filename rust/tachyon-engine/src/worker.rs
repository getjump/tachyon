//! Single-stream decode worker. The graph owns all MLX handles and must stay
//! on one thread; this module never moves it. [`generate_on_thread`] is the
//! supported way to get a graph onto a fresh thread: the graph is built there
//! and only the generated ids cross back.

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::sample::SampleParams;
use tachyon_core::Error;
use tachyon_model::sampling::argmax;

/// How a request uses the prefix snapshot store, declared by the client.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrefixUse {
    /// Nothing declared: hit and store like any request.
    #[default]
    Auto,
    /// A side request on a conversation (title, composer prediction): it may
    /// hit, but takes no snapshot and leaves nothing for the disk store.
    ReadOnly,
    /// A main turn of a conversation: its new tip replaces the tip it
    /// extended, so one stream never holds two.
    Main,
}

pub trait DecodeGraph {
    /// Prefill the prompt and return the logits for the next token.
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Error>;

    /// Prefill and return the first greedy token without copying logits.
    fn prefill_token(&mut self, tokens: &[u32]) -> Result<u32, Error> {
        Ok(argmax(&self.prefill(tokens)?))
    }
    /// A flag the graph polls between prefill chunks; once it is set the
    /// prefill stops at the next chunk boundary and returns
    /// [`Error::Cancelled`], leaving the cache consistent (the prompt is not
    /// resident; prefix snapshots taken so far stay usable). `None` clears it.
    fn set_cancel(&mut self, _flag: Option<Arc<AtomicBool>>) {}

    /// Whether [`Self::start_split_prefill`] works: a prefill the caller can
    /// advance one budgeted slice at a time, decoding parked requests between
    /// slices. The graph's chunk boundaries stay as they are, so splitting
    /// changes no row's bits.
    fn split_prefill_supported(&self) -> bool {
        false
    }

    /// Start a split prefill for a batchable request: greedy when `params` is
    /// `None`, drawn on the device when `Some`. Returns `false` when the graph
    /// cannot split this prefill; the caller then uses [`Self::prefill_token`]
    /// or [`Self::prefill_token_sampled`]. Per-request prefill state (splits,
    /// prefix use, cancel flag) is set before this call, as for those.
    fn start_split_prefill(
        &mut self,
        _tokens: &[u32],
        _params: Option<&SampleParams>,
    ) -> Result<bool, Error> {
        Ok(false)
    }

    /// Advance the active split prefill by at most `budget` prompt tokens.
    /// A chunk is never split (its extent decides the bits), so one chunk
    /// always runs even when it is larger than `budget`.
    fn step_split_prefill(&mut self, _budget: usize) -> Result<SplitPrefill, Error> {
        Err(Error::InvalidConfig(
            "split prefill is not supported by this graph".into(),
        ))
    }

    /// Structural split points for the next prefill of a `prompt_len`-token
    /// prompt (chat turn boundaries), used once. Graphs without a chunk plan
    /// ignore them.
    fn set_prefill_splits(&mut self, _prompt_len: usize, _splits: Vec<usize>) {}

    /// How the next prefill uses the prefix snapshot store, used once. Graphs
    /// without a store ignore it.
    fn set_prefix_use(&mut self, _use: PrefixUse) {}

    /// Halve the prefill chunk after a GPU command-buffer timeout, so the
    /// caller can retry the prefill with a smaller chunk. Returns `false`
    /// when the chunk is already one token, or the graph has no chunk to
    /// shrink: the timeout then fails the request as before.
    fn shrink_prefill_chunk(&mut self) -> bool {
        false
    }

    /// The current prefill chunk in tokens, for logging; 0 when the graph
    /// has no chunk to shrink.
    fn prefill_chunk(&self) -> usize {
        0
    }

    /// Put the chunk back to its configured value after a prefill that
    /// shrank it for a timeout retry: the smaller chunk lasts one request,
    /// it does not become the process-wide setting.
    fn restore_prefill_chunk(&mut self) {}

    /// Drop the state a failed prefill left behind, so the same prompt can
    /// be prefilled again from scratch. Called before every retry, and
    /// once more when a timeout is propagated (chunk already one token,
    /// or nothing to shrink): snapshots the failed attempt stored may
    /// hold buffers of the command buffer that timed out, so they must
    /// not survive either way. The caller re-sets its per-request prefill
    /// state (splits, prefix use, cancel flag) before every attempt.
    fn discard_prefill_state(&mut self) {}

    /// Whether [`Self::prefill_token_sampled`] works: the graph can draw a
    /// sampled token on the device and keep decoding one step ahead.
    fn device_sampling_supported(&self) -> bool {
        false
    }

    /// [`Self::prefill_token`] with a token drawn on the device from the
    /// request's sampling parameters. The following [`Self::decode_token`]
    /// calls keep drawing from the same state until the next prefill.
    fn prefill_token_sampled(
        &mut self,
        _tokens: &[u32],
        _params: &SampleParams,
    ) -> Result<u32, Error> {
        Err(Error::InvalidConfig(
            "device sampling is not supported by this graph".into(),
        ))
    }

    /// Change the presence and frequency penalties of the request being drawn
    /// with [`Self::prefill_token_sampled`], for the draws not yet submitted
    /// (decoding runs one step ahead). Fails when no device sampler is active.
    fn set_sampling_penalties(&mut self, _presence: f32, _frequency: f32) -> Result<(), Error> {
        Err(Error::InvalidConfig(
            "device sampling is not supported by this graph".into(),
        ))
    }

    /// Consume one token and return the next-token logits.
    fn decode(&mut self, token: u32) -> Result<Vec<f32>, Error>;

    fn preview_supported(&self) -> bool {
        false
    }

    fn preview(
        &mut self,
        _first: u32,
        _next: &mut dyn FnMut(&[f32]) -> Option<u32>,
    ) -> Result<(), Error> {
        Err(Error::InvalidConfig(
            "token preview is not supported".into(),
        ))
    }

    /// Consume one token and return its greedy token without copying logits.
    fn decode_token(&mut self, token: u32) -> Result<u32, Error> {
        Ok(argmax(&self.decode(token)?))
    }

    /// [`Self::decode_token`] for the last token the caller wants: no work is
    /// prepared for a step that will not come.
    fn decode_token_last(&mut self, token: u32) -> Result<u32, Error> {
        self.decode_token(token)
    }

    /// Whether the request just prefilled with [`Self::prefill_token`] or
    /// [`Self::prefill_token_sampled`] can be [parked](Self::park) and decoded
    /// together with other parked requests.
    fn batch_supported(&self) -> bool {
        false
    }

    /// Whether a request prefilled now decodes with speculative rounds, which
    /// a batch does not run: a parked request decodes one token a step.
    fn drafts(&self) -> bool {
        false
    }

    /// Move the request just prefilled, or one decoding alone, aside (its
    /// cache, sequence, device sampler and any step submitted ahead), leaving
    /// the graph free for the next prefill. Returns the parked request's id.
    /// A drafting request stops drafting: it goes on one token a step.
    fn park(&mut self) -> Result<u64, Error> {
        Err(Error::InvalidConfig(
            "batching is not supported by this graph".into(),
        ))
    }

    /// Whether parked request `feed.id` can take the step consuming
    /// `feed.token`: `Err` with the error [`Self::decode_token`] would give it
    /// alone (its context past what the model serves). The caller fails that
    /// request by itself and leaves it out of [`Self::decode_parked`], which
    /// would otherwise fail for every request in the batch.
    fn check_parked(&self, _feed: &Feed) -> Result<(), Error> {
        Ok(())
    }

    /// One step of every parked request in `feeds`, all computed together:
    /// `result[i]` is the token [`Self::decode_token`] (or
    /// [`Self::decode_token_last`] without `more`) gives `feeds[i].token`
    /// when that request decodes alone. On error the requests in `feeds` are
    /// dropped.
    fn decode_parked(&mut self, _feeds: &[Feed]) -> Result<Vec<u32>, Error> {
        Err(Error::InvalidConfig(
            "batching is not supported by this graph".into(),
        ))
    }

    /// [`Self::set_sampling_penalties`] for parked request `id`.
    fn set_parked_penalties(
        &mut self,
        _id: u64,
        _presence: f32,
        _frequency: f32,
    ) -> Result<(), Error> {
        Err(Error::InvalidConfig(
            "batching is not supported by this graph".into(),
        ))
    }

    /// Drop parked request `id` and its cache.
    fn release(&mut self, _id: u64) {}

    /// Memory accounting for admission and preemption; `limit: None` disables
    /// memory-based admission on this graph.
    fn memory_budget(&self) -> MemoryBudget {
        MemoryBudget::default()
    }

    /// Drop prefix snapshots above the plan's snapshot share, freeing
    /// committed memory before live requests are preempted. Returns whether
    /// anything was dropped.
    fn evict_snapshots_above_plan(&mut self) -> bool {
        false
    }

    /// Rebuild the graph state for a preempted request: prefill `prompt` and
    /// feed every token of `generated`, returning the token that follows them.
    /// The default runs the plain prefill and decode path; graphs with
    /// drafters override it to bypass them.
    fn resume_prefill(
        &mut self,
        prompt: &[u32],
        generated: &[u32],
        params: Option<&SampleParams>,
    ) -> Result<u32, Error> {
        let mut next = match params {
            Some(p) => self.prefill_token_sampled(prompt, p)?,
            None => self.prefill_token(prompt)?,
        };
        for &t in generated {
            next = self.decode_token(t)?;
        }
        Ok(next)
    }

    /// Start a resumable replay of a preempted request: prefill `prompt` and
    /// feed `generated` without drawing tokens, leaving the next token's state
    /// ready. `params` carries the sampling parameters and penalties in force;
    /// `drawn` are the device draws so far, for sampler continuation. Returns
    /// `false` when the graph needs the synchronous [`Self::resume_prefill`]
    /// fallback.
    fn start_resume(
        &mut self,
        _prompt: &[u32],
        _generated: &[u32],
        _params: Option<&SampleParams>,
        _drawn: &[u32],
    ) -> Result<bool, Error> {
        Ok(false)
    }

    /// Advance a resume started by [`Self::start_resume`] by at most `budget`
    /// prompt tokens (or one generated token): `Pending` keeps other requests
    /// decoding between steps, `Done` leaves the graph ready for the next
    /// parked step.
    fn step_resume(&mut self, _budget: usize) -> Result<ResumeStep, Error> {
        Err(Error::InvalidConfig(
            "resume replay is not supported by this graph".into(),
        ))
    }

    /// Drop a prefill or resume in progress and its live cache, keeping
    /// stored prefix snapshots (memory-pressure suspension).
    fn drop_in_progress(&mut self) {
        self.discard_prefill_state();
    }

    /// The live cache's request finished: the cache stays until the next
    /// prefill or park replaces it, but no request whose KV reservation is
    /// charged owns it anymore, so snapshot accounting must count it again.
    fn release_live(&mut self) {}

    /// Drop a resume in progress without touching stored prefixes.
    fn cancel_resume(&mut self) {}
}

#[cfg(feature = "mlx")]
pub(crate) fn preview_steps(
    graph: &mut impl DecodeGraph,
    mut token: u32,
    next: &mut dyn FnMut(&[f32]) -> Option<u32>,
) -> Result<(), Error> {
    while let Some(t) = next(&graph.decode(token)?) {
        token = t;
    }
    Ok(())
}

/// What a run of [`prefill_with_timeout_retry`] cost: every command-buffer
/// timeout seen, and how many of them were retried with a smaller chunk.
/// A timeout at the smallest chunk counts in `timeouts` only, so the
/// failures that reach the caller stay visible in the metric.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefillTimeoutCounts {
    pub timeouts: u64,
    pub retries: u64,
}

/// Run one prefill attempt, retrying it with a smaller chunk when it dies
/// on a GPU command-buffer timeout (#58).
///
/// A timeout fails only the current attempt: the graph's chunk is halved
/// ([`DecodeGraph::shrink_prefill_chunk`]), its half-prefilled state is
/// dropped ([`DecodeGraph::discard_prefill_state`]), and `run` starts the
/// same prefill over. The chunk reaches one token after finitely many
/// halvings; `shrink` returning `false` (already one, or nothing to
/// shrink) discards the failed attempt's state and propagates the timeout
/// unchanged. The attempt cap only guards a graph whose `shrink` lies.
/// Whatever the outcome, the configured chunk is restored
/// ([`DecodeGraph::restore_prefill_chunk`]) before returning, so a smaller
/// chunk lasts one request. `run` must re-set the graph's per-request
/// prefill state on every call, because a retry may have discarded the
/// first attempt's.
pub fn prefill_with_timeout_retry<G, T>(
    graph: &mut G,
    counts: &mut PrefillTimeoutCounts,
    mut run: impl FnMut(&mut G) -> Result<T, Error>,
) -> Result<T, Error>
where
    G: DecodeGraph,
{
    // 8192 tokens halved to 1 is 13 retries; 32 leaves room for a larger
    // configured chunk without looping on a shrink that never lands.
    let mut result = Err(Error::CommandBufferTimeout(
        "prefill still timing out at the smallest chunk".into(),
    ));
    for _ in 0..32 {
        match run(graph) {
            Err(e) if e.is_command_buffer_timeout() => {
                if retry_prefill_after_timeout(graph, counts) {
                    continue;
                }
                result = Err(e);
                break;
            }
            other => {
                result = other;
                break;
            }
        }
    }
    graph.restore_prefill_chunk();
    result
}

/// Account for a prefill attempt that died on a GPU command-buffer timeout:
/// count it, halve the graph's chunk, drop the failed state and report
/// whether the caller should run the same prefill again. At the smallest
/// chunk the state is dropped and `false` says to propagate the timeout.
pub fn retry_prefill_after_timeout<G: DecodeGraph>(
    graph: &mut G,
    counts: &mut PrefillTimeoutCounts,
) -> bool {
    counts.timeouts += 1;
    if graph.shrink_prefill_chunk() {
        counts.retries += 1;
        eprintln!(
            "tachyon: GPU command-buffer timeout in prefill; retrying with a {}-token chunk",
            graph.prefill_chunk()
        );
        graph.discard_prefill_state();
        true
    } else {
        graph.discard_prefill_state();
        false
    }
}

/// What one [`DecodeGraph::step_split_prefill`] call did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitPrefill {
    /// The budget ran out between chunks; call again to continue.
    Pending,
    /// The prompt is prefilled; the first token is ready.
    Done(u32),
}

/// What a graph reports for memory-aware admission and preemption.
///
/// The engine charges each live request `state_bytes + kv_bytes_per_token *
/// max_length` against `limit - committed`. `committed` includes resident
/// weights, the expert cache budget, prefix snapshots and runtime scratch, so
/// admission never overcommits them. A graph without a memory limit leaves
/// `limit` as `None` and keeps the token-budget behavior.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryBudget {
    /// Hard limit in bytes, or `None` when this graph has no memory limit.
    pub limit: Option<usize>,
    /// Bytes already committed outside live request state: resident weights,
    /// the expert cache, prefix snapshots, scratch and runtime overhead.
    pub committed: usize,
    /// KV bytes one request holds per token of allocated capacity.
    pub kv_bytes_per_token: usize,
    /// Recurrent state bytes one request holds per state copy.
    pub state_bytes: usize,
    /// State copies one request holds (the decode step ahead keeps the
    /// previous state, so MLX Qwen4 is 2); `0` is treated as 1.
    pub state_copies: usize,
    /// KV capacity headroom reserved with the prompt, in tokens.
    pub kv_headroom: usize,
    /// KV capacity rounding step, in tokens (`1` disables rounding).
    pub kv_step: usize,
    /// Largest growth slack beyond an over-reserved length (`0` disables).
    pub kv_grow_max: usize,
}

/// What one [`DecodeGraph::step_resume`] call did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResumeStep {
    /// More replay steps remain.
    Pending,
    /// The cache holds prompt plus generated tokens and the sampler is ready.
    Done,
}

fn round_up(value: usize, step: usize) -> usize {
    if step <= 1 {
        return value;
    }
    value.div_ceil(step).saturating_mul(step)
}

impl MemoryBudget {
    /// Bytes one request reserves at `prompt_len + max_tokens`, counting the
    /// KV capacity the graph allocates (prompt headroom, rounding and growth
    /// slack) and every recurrent state copy the request can hold.
    pub fn request_bytes(&self, prompt_len: usize, max_tokens: usize) -> usize {
        let max_len = prompt_len.saturating_add(max_tokens);
        let step = self.kv_step.max(1);
        let reserved = round_up(prompt_len.saturating_add(self.kv_headroom), step);
        let growth = if max_len > reserved {
            let slack = (max_len / 16).min(self.kv_grow_max);
            round_up(max_len.saturating_add(slack), step)
        } else {
            reserved
        };
        let capacity = reserved.max(growth);
        let kv = capacity.saturating_mul(self.kv_bytes_per_token);
        let state = self.state_bytes.saturating_mul(self.state_copies.max(1));
        state.saturating_add(kv)
    }
}

/// The token a parked request consumes in [`DecodeGraph::decode_parked`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Feed {
    /// The id [`DecodeGraph::park`] returned.
    pub id: u64,
    pub token: u32,
    /// Another token will be asked for after this one.
    pub more: bool,
}

pub struct Worker<G> {
    graph: G,
    /// Command-buffer timeouts seen in prefill, and the retries they took.
    timeout_counts: PrefillTimeoutCounts,
}

impl<G: DecodeGraph> Worker<G> {
    pub fn new(graph: G) -> Self {
        Self {
            graph,
            timeout_counts: PrefillTimeoutCounts::default(),
        }
    }

    /// Command-buffer timeouts seen in prefill (retried or not).
    pub fn gpu_timeouts(&self) -> u64 {
        self.timeout_counts.timeouts
    }

    /// Prefill retries taken after a GPU command-buffer timeout.
    pub fn gpu_timeout_retries(&self) -> u64 {
        self.timeout_counts.retries
    }

    pub fn graph(&self) -> &G {
        &self.graph
    }

    pub fn graph_mut(&mut self) -> &mut G {
        &mut self.graph
    }

    /// Greedy sampling: [`argmax`] over the logits, ties resolved to the lowest
    /// index, NaN ignored.
    pub fn generate_greedy(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
    ) -> Result<Vec<u32>, Error> {
        self.generate(prompt, max_tokens, argmax)
    }

    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_tokens: usize,
        mut sample: impl FnMut(&[f32]) -> u32,
    ) -> Result<Vec<u32>, Error> {
        if prompt.is_empty() {
            return Err(Error::InvalidConfig("empty prompt".into()));
        }
        if max_tokens == 0 {
            return Ok(Vec::new());
        }
        let mut logits =
            prefill_with_timeout_retry(&mut self.graph, &mut self.timeout_counts, |graph| {
                graph.prefill(prompt)
            })?;
        let mut out = Vec::with_capacity(max_tokens);
        for i in 0..max_tokens {
            let token = sample(&logits);
            out.push(token);
            if i + 1 < max_tokens {
                logits = self.graph.decode(token)?;
            }
        }
        Ok(out)
    }
}

/// Build the graph on a fresh thread, generate greedily there, and return only
/// the ids.
///
/// This is the thread that owns the model: `tachyon_mlx::MlxArray` is
/// `!Send + !Sync`, so a loaded checkpoint cannot be handed to another thread
/// and must be created (and dropped) here. The caller moves in the loader and
/// gets back plain token ids.
pub fn generate_on_thread<G, F>(
    make_graph: F,
    prompt: Vec<u32>,
    max_tokens: usize,
) -> Result<Vec<u32>, Error>
where
    F: FnOnce() -> Result<G, Error> + Send + 'static,
    G: DecodeGraph,
{
    let thread = std::thread::Builder::new()
        .name("tachyon-decode".into())
        .spawn(move || {
            let mut worker = Worker::new(make_graph()?);
            worker.generate_greedy(&prompt, max_tokens)
        })
        .map_err(|e| Error::Io(format!("decode thread: {e}")))?;
    thread
        .join()
        .map_err(|_| Error::Io("decode thread panicked".into()))?
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake {
        prefill_calls: usize,
        decode_calls: usize,
    }

    impl DecodeGraph for Fake {
        fn prefill(&mut self, _tokens: &[u32]) -> Result<Vec<f32>, Error> {
            self.prefill_calls += 1;
            Ok(vec![1.0, 0.0, 0.0])
        }

        fn decode(&mut self, token: u32) -> Result<Vec<f32>, Error> {
            self.decode_calls += 1;
            let mut v = vec![0.0; 3];
            v[(token as usize + 1) % 3] = 1.0;
            Ok(v)
        }
    }

    #[test]
    fn generates_exactly_max_tokens() {
        let mut w = Worker::new(Fake {
            prefill_calls: 0,
            decode_calls: 0,
        });
        let out = w
            .generate(&[1, 2, 3], 5, |logits| {
                logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32
            })
            .unwrap();
        assert_eq!(out.len(), 5);
        assert_eq!(out, vec![0, 1, 2, 0, 1]);
    }

    #[test]
    fn rejects_empty_prompt_and_zero_tokens() {
        let mut w = Worker::new(Fake {
            prefill_calls: 0,
            decode_calls: 0,
        });
        assert!(w.generate(&[], 1, |_| 0).is_err());
        assert_eq!(w.generate(&[1], 0, |_| 0).unwrap(), Vec::<u32>::new());
    }

    #[test]
    fn greedy_path_matches_argmax_sampling() {
        let mut greedy = Worker::new(Fake {
            prefill_calls: 0,
            decode_calls: 0,
        });
        let mut explicit = Worker::new(Fake {
            prefill_calls: 0,
            decode_calls: 0,
        });
        let a = greedy.generate_greedy(&[1, 2, 3], 5).unwrap();
        let b = explicit
            .generate(&[1, 2, 3], 5, tachyon_model::sampling::argmax)
            .unwrap();
        assert_eq!(a, b);
        assert_eq!(a, vec![0, 1, 2, 0, 1]);
    }

    #[test]
    fn generate_on_thread_builds_graph_on_the_decode_thread() {
        use std::sync::{Arc, Mutex};

        let caller = std::thread::current().id();
        let built_on = Arc::new(Mutex::new(Vec::new()));
        let record = Arc::clone(&built_on);
        let out = generate_on_thread(
            move || {
                record.lock().unwrap().push(std::thread::current().id());
                Ok(Fake {
                    prefill_calls: 0,
                    decode_calls: 0,
                })
            },
            vec![1, 2, 3],
            4,
        )
        .unwrap();
        assert_eq!(out, vec![0, 1, 2, 0]);
        let ids = built_on.lock().unwrap();
        assert_eq!(ids.len(), 1);
        assert_ne!(ids[0], caller, "graph must be built on the decode thread");
    }

    #[test]
    fn generate_on_thread_propagates_loader_errors() {
        let result = generate_on_thread::<Fake, _>(
            || Err(Error::InvalidConfig("no checkpoint".into())),
            vec![1],
            2,
        );
        assert!(result.is_err());
    }

    /// Prefill times out while its chunk is above `fails_above`, leaving
    /// partial state behind; shrink halves the chunk, discard drops it.
    struct TimeoutFake {
        chunk: usize,
        configured: usize,
        fails_above: usize,
        resident: bool,
        discarded: usize,
        prefill_calls: usize,
        events: Vec<&'static str>,
    }

    impl TimeoutFake {
        fn new(chunk: usize, fails_above: usize) -> Self {
            Self {
                chunk,
                configured: chunk,
                fails_above,
                resident: false,
                discarded: 0,
                prefill_calls: 0,
                events: Vec::new(),
            }
        }
    }

    impl DecodeGraph for TimeoutFake {
        fn prefill(&mut self, _tokens: &[u32]) -> Result<Vec<f32>, Error> {
            self.prefill_calls += 1;
            self.events.push("prefill");
            self.resident = true;
            if self.chunk > self.fails_above {
                return Err(Error::CommandBufferTimeout(
                    "kIOGPUCommandBufferCallbackErrorTimeout".into(),
                ));
            }
            Ok(vec![1.0, 0.0, 0.0])
        }

        fn decode(&mut self, token: u32) -> Result<Vec<f32>, Error> {
            let mut v = vec![0.0; 3];
            v[(token as usize + 1) % 3] = 1.0;
            Ok(v)
        }

        fn shrink_prefill_chunk(&mut self) -> bool {
            self.events.push("shrink");
            if self.chunk > 1 {
                self.chunk = self.chunk.div_ceil(2);
                true
            } else {
                false
            }
        }

        fn discard_prefill_state(&mut self) {
            self.events.push("discard");
            self.resident = false;
            self.discarded += 1;
        }

        fn prefill_chunk(&self) -> usize {
            self.chunk
        }

        fn restore_prefill_chunk(&mut self) {
            self.events.push("restore");
            self.chunk = self.configured;
        }
    }

    #[test]
    fn a_timeout_retries_the_prefill_with_a_smaller_chunk() {
        let mut w = Worker::new(TimeoutFake::new(4, 1));
        let out = w.generate_greedy(&[1, 2, 3], 2).unwrap();
        assert_eq!(out, vec![0, 1]);
        assert_eq!(w.gpu_timeouts(), 2);
        assert_eq!(w.gpu_timeout_retries(), 2, "4 -> 2 -> 1 tokens");
        assert_eq!(w.graph().chunk, 4, "the configured chunk is restored");
        assert_eq!(w.graph().prefill_calls, 3);
        assert_eq!(w.graph().discarded, 2);
        assert!(w.graph().resident, "the successful attempt stays resident");
    }

    #[test]
    fn a_retried_prefill_shrinks_discards_and_restores_in_order() {
        let mut fake = TimeoutFake::new(4, 1);
        let mut counts = PrefillTimeoutCounts::default();
        let out = prefill_with_timeout_retry(&mut fake, &mut counts, |g| g.prefill(&[1, 2, 3]));
        assert!(out.is_ok());
        assert_eq!(
            fake.events,
            [
                "prefill", "shrink", "discard", "prefill", "shrink", "discard", "prefill",
                "restore"
            ]
        );
        assert_eq!((counts.timeouts, counts.retries), (2, 2));
        assert_eq!(fake.chunk, 4, "restored after the request");
    }

    #[test]
    fn a_timeout_at_the_smallest_chunk_fails_the_request() {
        let mut w = Worker::new(TimeoutFake::new(1, 0));
        let err = w.generate_greedy(&[1], 1).unwrap_err();
        assert!(err.is_command_buffer_timeout(), "{err}");
        assert_eq!(w.gpu_timeout_retries(), 0);
        assert_eq!(w.gpu_timeouts(), 1, "the unretried timeout still counts");
        assert_eq!(
            w.graph().discarded,
            1,
            "its state is dropped before propagating"
        );
        assert!(!w.graph().resident);
        assert_eq!(w.graph().prefill_calls, 1);
    }

    #[test]
    fn a_non_timeout_error_is_not_retried() {
        struct Boom;
        impl DecodeGraph for Boom {
            fn prefill(&mut self, _tokens: &[u32]) -> Result<Vec<f32>, Error> {
                Err(Error::Mlx("out of memory".into()))
            }
            fn decode(&mut self, _token: u32) -> Result<Vec<f32>, Error> {
                unreachable!()
            }
            fn shrink_prefill_chunk(&mut self) -> bool {
                panic!("non-timeout errors never reach shrink")
            }
        }
        let mut w = Worker::new(Boom);
        assert!(w.generate_greedy(&[1], 1).is_err());
        assert_eq!(w.gpu_timeout_retries(), 0);
    }
}
