//! Exact batching in the engine, on a scripted graph: every request gets the
//! output it gets alone, joins and leaves between steps, and the scheduler
//! keeps controls and unbatchable requests in order.

use std::collections::HashMap;

use super::*;
use crate::backend::{CancelToken, Sampling};
use tachyon_engine::worker::{ResumeStep, SplitPrefill};

/// The words the tests' prompts and scripts use, one token each, with a
/// leading space where they follow another word.
const WORDS: &[&str] = &[
    "Once",
    " upon",
    " a",
    " time",
    "The",
    " quick",
    " brown",
    " fox",
    "In",
    " distant",
    " galaxy",
    " far",
    " away",
    ",",
    " long",
    " ago",
    " there",
    " lived",
    "With",
    " logprobs",
    "a",
    " enough",
    " prompt",
    " for",
    " the",
    " budget",
    "another",
    " alpha",
    " beta",
    " gamma",
    " delta",
    " river",
    " stone",
    " cloud",
];

/// A word-level tokenizer over [`WORDS`] (byte-level pieces, so a leading
/// space is part of its token, as in the Qwen vocabulary) plus the chat
/// specials. Built here so the tests run without a checkpoint.
fn tokenizer() -> Tokenizer {
    let piece = |w: &str| w.replace(' ', "\u{120}");
    let mut vocab = serde_json::Map::new();
    vocab.insert("<unk>".into(), json!(0));
    for (i, w) in WORDS.iter().enumerate() {
        vocab.insert(piece(w), json!(i + 1));
    }
    let added: Vec<Value> = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
        .iter()
        .enumerate()
        .map(|(i, content)| {
            json!({"id": WORDS.len() + 1 + i, "content": content, "single_word": false,
                   "lstrip": false, "rstrip": false, "normalized": false, "special": true})
        })
        .collect();
    let doc = json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true},
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"}
    });
    let dir = std::env::temp_dir().join(format!("tachyon-batch-tests-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path = dir.join(format!(
        "tokenizer-{}.json",
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, doc.to_string()).unwrap();
    Tokenizer::from_file(&path).expect("synthetic tokenizer")
}

/// A graph whose next token is a function of the whole sequence, so a
/// request's tokens depend only on its own history: alone or parked, the
/// same sequence gives the same token.
struct Script {
    words: Vec<u32>,
    live: Vec<u32>,
    parked: HashMap<u64, Vec<u32>>,
    next_id: u64,
    /// Rows of every `decode_parked` call.
    batches: Vec<usize>,
    /// Longest sequence a step may produce; a batch with a row past it fails
    /// whole, as the model's length check does.
    limit: usize,
    /// Report speculative rounds ([`DecodeGraph::drafts`]).
    drafts: bool,
    /// Split prefill chunk in tokens (0 turns split prefill off).
    chunk: usize,
    /// The chunk configured before a timeout retry shrank it.
    chunk_configured: usize,
    /// Prompt of the split prefill in progress and how many tokens it has
    /// consumed.
    split: Option<Vec<u32>>,
    split_at: usize,
    split_chunks: usize,
    /// Split prefill attempts that fail with a GPU timeout before running.
    split_timeouts: usize,
    /// Return `Cancelled` after this many chunks of the active split prefill.
    split_cancel_after: Option<usize>,
    /// Interleaved prefill chunks and parked decode steps, in order.
    events: Vec<String>,
    /// Memory limit reported to the engine (`None` disables accounting).
    mem_limit: Option<usize>,
    /// Bytes committed outside live request state (weights, expert cache,
    /// snapshots).
    committed: usize,
    kv_bytes_per_token: usize,
    state_bytes: usize,
    /// Highest `committed + live bytes` seen at a graph operation.
    max_used: usize,
    /// Graph operations that would have run over the limit (swap-outs).
    swap_outs: usize,
    /// Times a preempted request was rebuilt.
    resumes: usize,
    /// Resume replay in progress.
    resume: Option<ScriptResume>,
    /// Parameters and drawn tokens passed to each `start_resume`.
    resume_calls: Vec<(Option<SampleParams>, Vec<u32>)>,
    /// Resume attempts that fail with a GPU timeout before running.
    resume_timeouts: usize,
    /// Bytes that `evict_snapshots_above_plan` can free once.
    evictable: usize,
    evict_calls: usize,
    /// Set `committed` after this many split-prefill chunks.
    commit_after_chunk: Option<(usize, usize)>,
    /// Set `committed` after this many `decode_parked` calls.
    commit_after_decode: Option<(usize, usize)>,
    decode_calls: usize,
    /// Penalties set on parked requests by the loop guard.
    parked_penalties: Vec<(u64, f32, f32)>,
    /// Bytes that `shed_memory` can free once.
    shedable: usize,
    shed_calls: usize,
    /// KV capacity headroom/step/growth and state copies reported in the
    /// memory budget.
    kv_headroom: usize,
    kv_step: usize,
    kv_grow_max: usize,
    state_copies: usize,
    /// Whether a request currently owns the live cache.
    live_owned: bool,
    /// Calls to [`DecodeGraph::release_live`].
    release_calls: usize,
    /// Fail the next decode step.
    fail_decode: bool,
}

struct ScriptResume {
    prompt: Vec<u32>,
    generated: Vec<u32>,
    prompt_at: usize,
    gen_at: usize,
}

impl Script {
    fn new(words: Vec<u32>) -> Self {
        Self {
            words,
            live: Vec::new(),
            parked: HashMap::new(),
            next_id: 1,
            batches: Vec::new(),
            limit: usize::MAX,
            drafts: false,
            chunk: 4,
            chunk_configured: 4,
            split: None,
            split_at: 0,
            split_chunks: 0,
            split_timeouts: 0,
            split_cancel_after: None,
            events: Vec::new(),
            mem_limit: None,
            committed: 0,
            kv_bytes_per_token: 0,
            state_bytes: 0,
            max_used: 0,
            swap_outs: 0,
            resumes: 0,
            resume: None,
            resume_calls: Vec::new(),
            resume_timeouts: 0,
            evictable: 0,
            evict_calls: 0,
            commit_after_chunk: None,
            commit_after_decode: None,
            decode_calls: 0,
            parked_penalties: Vec::new(),
            shedable: 0,
            shed_calls: 0,
            kv_headroom: 0,
            kv_step: 1,
            kv_grow_max: 0,
            state_copies: 1,
            live_owned: false,
            release_calls: 0,
            fail_decode: false,
        }
    }

    fn live_bytes(&self) -> usize {
        let mut states = self.parked.len();
        let mut tokens: usize = self.parked.values().map(Vec::len).sum();
        if let Some(r) = &self.resume {
            states += 1;
            tokens += r.prompt_at + r.gen_at;
        } else if !self.live.is_empty() {
            states += 1;
            tokens += self.live.len();
        }
        if self.split.is_some() {
            states += 1;
            tokens += self.split_at;
        }
        states * self.state_bytes + tokens * self.kv_bytes_per_token
    }

    fn note_memory(&mut self) {
        if let Some(limit) = self.mem_limit {
            let used = self.committed + self.live_bytes();
            self.max_used = self.max_used.max(used);
            if used > limit {
                self.swap_outs += 1;
            }
        }
    }

    fn next(&self, seq: &[u32]) -> u32 {
        let h = seq.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &t| {
            (h ^ t as u64).wrapping_mul(0x100_0000_01b3)
        });
        self.words[(h % self.words.len() as u64) as usize]
    }
}

impl DecodeGraph for Script {
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, tachyon_core::Error> {
        self.live = tokens.to_vec();
        self.live_owned = true;
        self.note_memory();
        Ok(vec![0.0; 4])
    }
    fn prefill_token(&mut self, tokens: &[u32]) -> Result<u32, tachyon_core::Error> {
        self.live = tokens.to_vec();
        self.live_owned = true;
        self.note_memory();
        Ok(self.next(&self.live))
    }
    fn decode(&mut self, _token: u32) -> Result<Vec<f32>, tachyon_core::Error> {
        Ok(vec![0.0; 4])
    }
    fn decode_token(&mut self, token: u32) -> Result<u32, tachyon_core::Error> {
        if self.fail_decode {
            self.fail_decode = false;
            return Err(tachyon_core::Error::Mlx("scripted decode failure".into()));
        }
        self.live.push(token);
        self.note_memory();
        Ok(self.next(&self.live))
    }
    fn device_sampling_supported(&self) -> bool {
        true
    }
    fn prefill_token_sampled(
        &mut self,
        tokens: &[u32],
        _params: &SampleParams,
    ) -> Result<u32, tachyon_core::Error> {
        self.prefill_token(tokens)
    }
    fn batch_supported(&self) -> bool {
        true
    }
    fn split_prefill_supported(&self) -> bool {
        self.chunk > 0
    }
    fn prefill_chunk(&self) -> usize {
        self.chunk
    }
    fn start_split_prefill(
        &mut self,
        tokens: &[u32],
        _params: Option<&SampleParams>,
    ) -> Result<bool, tachyon_core::Error> {
        if self.chunk == 0 {
            return Ok(false);
        }
        self.split = Some(tokens.to_vec());
        self.split_at = 0;
        self.split_chunks = 0;
        self.live_owned = true;
        self.events.push(format!("prefill-start {}", tokens.len()));
        self.note_memory();
        Ok(true)
    }
    fn step_split_prefill(&mut self, budget: usize) -> Result<SplitPrefill, tachyon_core::Error> {
        if self.split_timeouts > 0 {
            // Run one chunk at the current size, then fail as if its command
            // buffer timed out: the retry must drop the partial progress and
            // shrink the chunk.
            let tokens = self.split.as_ref().expect("split prefill in progress");
            let head = tokens.len() - 1;
            let end = (self.split_at + self.chunk).min(head);
            let len = end - self.split_at;
            if len > 0 {
                self.events.push(format!("chunk {len}"));
                self.split_at = end;
                self.split_chunks += 1;
            }
            self.split_timeouts -= 1;
            self.split = None;
            self.split_at = 0;
            self.split_chunks = 0;
            self.note_memory();
            return Err(tachyon_core::Error::CommandBufferTimeout(
                "scripted timeout".into(),
            ));
        }
        let tokens = self.split.as_ref().expect("split prefill in progress");
        let head = tokens.len() - 1;
        let mut spent = 0usize;
        while self.split_at < head {
            let end = (self.split_at + self.chunk).min(head);
            let len = end - self.split_at;
            if spent > 0 && spent + len > budget {
                break;
            }
            self.events.push(format!("chunk {len}"));
            self.split_at = end;
            self.split_chunks += 1;
            spent += len;
        }
        if let Some((n, committed)) = self.commit_after_chunk
            && self.split_chunks >= n
        {
            self.committed = committed;
            self.commit_after_chunk = None;
        }
        self.note_memory();
        if self
            .split_cancel_after
            .is_some_and(|n| self.split_chunks >= n)
            && self.split_at < head
        {
            self.split = None;
            self.split_at = 0;
            self.split_chunks = 0;
            self.note_memory();
            return Err(tachyon_core::Error::Cancelled);
        }
        if self.split_at < head {
            return Ok(SplitPrefill::Pending);
        }
        let tokens = self.split.take().expect("split prefill in progress");
        self.split_at = 0;
        self.split_chunks = 0;
        self.live = tokens;
        self.note_memory();
        self.events.push("prefill-done".into());
        Ok(SplitPrefill::Done(self.next(&self.live)))
    }
    fn shrink_prefill_chunk(&mut self) -> bool {
        if self.chunk > 1 {
            self.chunk = self.chunk.div_ceil(2);
            true
        } else {
            false
        }
    }
    fn restore_prefill_chunk(&mut self) {
        self.chunk = self.chunk_configured;
    }
    fn discard_prefill_state(&mut self) {
        self.split = None;
        self.split_at = 0;
        self.split_chunks = 0;
        self.resume = None;
        self.live_owned = false;
        self.events.push("discard".into());
    }
    fn drop_in_progress(&mut self) {
        self.split = None;
        self.split_at = 0;
        self.split_chunks = 0;
        self.resume = None;
        self.live_owned = false;
        self.events.push("drop".into());
        self.note_memory();
    }
    fn cancel_resume(&mut self) {
        self.resume = None;
        self.live_owned = false;
        self.events.push("cancel-resume".into());
    }
    fn release_live(&mut self) {
        self.live_owned = false;
        self.release_calls += 1;
    }
    fn memory_budget(&self) -> MemoryBudget {
        MemoryBudget {
            limit: self.mem_limit,
            committed: self.committed,
            kv_bytes_per_token: self.kv_bytes_per_token,
            state_bytes: self.state_bytes,
            state_copies: self.state_copies,
            kv_headroom: self.kv_headroom,
            kv_step: self.kv_step,
            kv_grow_max: self.kv_grow_max,
        }
    }
    fn evict_snapshots_above_plan(&mut self) -> bool {
        if self.evictable == 0 {
            return false;
        }
        self.committed = self.committed.saturating_sub(self.evictable);
        self.evictable = 0;
        self.evict_calls += 1;
        self.events.push("evict".into());
        true
    }
    fn start_resume(
        &mut self,
        prompt: &[u32],
        generated: &[u32],
        params: Option<&SampleParams>,
        drawn: &[u32],
    ) -> Result<bool, tachyon_core::Error> {
        if self.chunk == 0 {
            return Ok(false);
        }
        self.resume_calls.push((params.copied(), drawn.to_vec()));
        self.resume = Some(ScriptResume {
            prompt: prompt.to_vec(),
            generated: generated.to_vec(),
            prompt_at: 0,
            gen_at: 0,
        });
        self.live_owned = true;
        self.events
            .push(format!("resume-start {} {}", prompt.len(), generated.len()));
        self.note_memory();
        Ok(true)
    }
    fn step_resume(&mut self, budget: usize) -> Result<ResumeStep, tachyon_core::Error> {
        if self.resume_timeouts > 0 {
            self.resume_timeouts -= 1;
            self.resume = None;
            self.events.push("resume-timeout".into());
            return Err(tachyon_core::Error::CommandBufferTimeout(
                "scripted resume timeout".into(),
            ));
        }
        let mut r = self
            .resume
            .take()
            .ok_or_else(|| tachyon_core::Error::InvalidConfig("no resume in progress".into()))?;
        if r.prompt_at < r.prompt.len() {
            let mut spent = 0usize;
            while r.prompt_at < r.prompt.len() {
                let len = (r.prompt.len() - r.prompt_at).min(self.chunk);
                if spent > 0 && spent + len > budget {
                    break;
                }
                self.events.push(format!("resume-chunk {len}"));
                r.prompt_at += len;
                spent += len;
            }
            self.live = r.prompt[..r.prompt_at].to_vec();
            self.note_memory();
            if r.prompt_at < r.prompt.len() {
                self.resume = Some(r);
                return Ok(ResumeStep::Pending);
            }
        }
        if r.gen_at < r.generated.len() {
            let token = r.generated[r.gen_at];
            self.live.push(token);
            r.gen_at += 1;
            self.events.push("resume-token".into());
            self.note_memory();
            if r.gen_at < r.generated.len() {
                self.resume = Some(r);
                return Ok(ResumeStep::Pending);
            }
        }
        self.resumes += 1;
        self.events.push("resume-done".into());
        self.note_memory();
        Ok(ResumeStep::Done)
    }
    fn resume_prefill(
        &mut self,
        prompt: &[u32],
        generated: &[u32],
        params: Option<&SampleParams>,
    ) -> Result<u32, tachyon_core::Error> {
        self.resumes += 1;
        let mut next = match params {
            Some(p) => self.prefill_token_sampled(prompt, p)?,
            None => self.prefill_token(prompt)?,
        };
        for &t in generated {
            next = self.decode_token(t)?;
        }
        Ok(next)
    }
    fn drafts(&self) -> bool {
        self.drafts
    }
    fn park(&mut self) -> Result<u64, tachyon_core::Error> {
        let id = self.next_id;
        self.next_id += 1;
        self.parked.insert(id, std::mem::take(&mut self.live));
        self.live_owned = false;
        self.note_memory();
        Ok(id)
    }
    fn check_parked(&self, feed: &Feed) -> Result<(), tachyon_core::Error> {
        if self.parked[&feed.id].len() + 1 > self.limit {
            return Err(tachyon_core::Error::Mlx("past the length limit".into()));
        }
        Ok(())
    }
    fn decode_parked(&mut self, feeds: &[Feed]) -> Result<Vec<u32>, tachyon_core::Error> {
        if feeds
            .iter()
            .any(|f| self.parked[&f.id].len() + 1 > self.limit)
        {
            for f in feeds {
                self.parked.remove(&f.id);
            }
            return Err(tachyon_core::Error::Mlx("past the length limit".into()));
        }
        self.batches.push(feeds.len());
        self.decode_calls += 1;
        self.events.push(format!("decode {}", feeds.len()));
        let mut out = Vec::new();
        for f in feeds {
            let mut seq = self.parked.remove(&f.id).expect("parked");
            seq.push(f.token);
            out.push(self.next(&seq));
            self.parked.insert(f.id, seq);
        }
        if let Some((n, committed)) = self.commit_after_decode
            && self.decode_calls >= n
        {
            self.committed = committed;
            self.commit_after_decode = None;
        }
        self.note_memory();
        Ok(out)
    }
    fn set_parked_penalties(
        &mut self,
        id: u64,
        presence: f32,
        frequency: f32,
    ) -> Result<(), tachyon_core::Error> {
        self.parked_penalties.push((id, presence, frequency));
        Ok(())
    }
    fn release(&mut self, id: u64) {
        self.parked.remove(&id);
    }
}

impl Introspect for Script {
    fn shed_memory(&mut self, _deep: bool) {
        self.shed_calls += 1;
        if self.shedable > 0 {
            self.committed = self.committed.saturating_sub(self.shedable);
            self.shedable = 0;
            self.events.push("shed".into());
        }
    }
}

fn engine(batch: Option<BatchConfig>) -> GraphEngine<Script> {
    let tokenizer = tokenizer();
    let words: Vec<u32> = [
        " alpha", " beta", " gamma", " delta", " river", " stone", " cloud",
    ]
    .iter()
    .filter_map(|w| {
        let ids = tokenizer.encode(w);
        (ids.len() == 1).then(|| ids[0])
    })
    .collect();
    assert_eq!(words.len(), 7, "single-token words");
    GraphEngine::new(Script::new(words), tokenizer)
        .with_batching(batch)
        .with_loop_guard(LoopGuardConfig {
            enabled: false,
            ..LoopGuardConfig::from_env()
        })
}

fn request(prompt: &str, max_tokens: usize, stop: &[&str]) -> GenerateRequest {
    GenerateRequest {
        prompt: Some(prompt.into()),
        max_tokens,
        stop: stop.iter().map(|s| s.to_string()).collect(),
        request_id: prompt.into(),
        ..Default::default()
    }
}

/// What a client sees: the text and how it ended.
#[derive(Debug, PartialEq)]
struct Seen {
    text: String,
    finish: Option<FinishReason>,
    output_tokens: u32,
    error: bool,
}

fn drain(rx: &mut Stream) -> Seen {
    let mut seen = Seen {
        text: String::new(),
        finish: None,
        output_tokens: 0,
        error: false,
    };
    while let Ok(item) = rx.try_recv() {
        match item {
            Ok(Delta::Text(t)) => seen.text.push_str(&t),
            Ok(Delta::Done {
                finish_reason,
                usage,
            }) => {
                seen.finish = Some(finish_reason);
                seen.output_tokens = usage.output_tokens;
            }
            Ok(_) => {}
            Err(_) => seen.error = true,
        }
    }
    seen
}

/// Drain what the stream has so far, then everything else until it closes.
fn join_seen(mut seen: Seen, rx: &mut Stream) -> Seen {
    let rest = drain(rx);
    seen.text.push_str(&rest.text);
    seen.finish = seen.finish.or(rest.finish);
    seen.output_tokens = seen.output_tokens.max(rest.output_tokens);
    seen.error |= rest.error;
    seen
}

fn alone(e: &mut GraphEngine<Script>, req: GenerateRequest) -> Seen {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mut sink = Sink::new(tx, req.cancel.clone());
    e.generate(req, &mut |d| sink.emit(d)).unwrap();
    drain(&mut rx)
}

fn admit(e: &mut GraphEngine<Script>, req: GenerateRequest) -> (Stream, bool) {
    let (tx, rx) = mpsc::unbounded_channel();
    let sink = Sink::new(tx, req.cancel.clone());
    let taken = matches!(e.admit(req, sink), Admission::Taken);
    (rx, taken)
}

fn requests() -> Vec<GenerateRequest> {
    vec![
        request("Once upon a time", 12, &[]),
        request("The quick brown fox", 7, &[]),
        request("In a distant galaxy", 20, &[" gamma"]),
    ]
}

#[test]
fn batched_requests_see_what_they_see_alone() {
    let mut solo = engine(None);
    let want: Vec<Seen> = requests()
        .into_iter()
        .map(|r| alone(&mut solo, r))
        .collect();
    assert!(
        want.iter()
            .all(|s| s.finish.is_some() && !s.text.is_empty())
    );

    let mut e = engine(Some(BatchConfig::DEFAULT));
    let mut reqs = requests().into_iter();
    // The first decodes alone for a few steps, the others join mid-decode.
    let (mut rx0, taken) = admit(&mut e, reqs.next().unwrap());
    assert!(taken);
    e.step();
    e.step();
    let mut rxs = vec![];
    for r in reqs {
        let (rx, taken) = admit(&mut e, r);
        assert!(taken);
        rxs.push(rx);
    }
    assert_eq!(e.held(), 3);
    let mut steps = 0;
    while e.held() > 0 {
        e.step();
        steps += 1;
        assert!(steps < 100);
    }
    let mut got = vec![drain(&mut rx0)];
    got.extend(rxs.iter_mut().map(drain));
    assert_eq!(got, want);
    assert!(e.graph.batches.contains(&3), "{:?}", e.graph.batches);
    assert_eq!(e.graph.batches[..2], [1, 1]);
    assert!(e.graph.parked.is_empty(), "finished requests released");
    let t = e.traces.back().unwrap();
    assert_eq!(t.path, "greedy-fast");
}

#[test]
fn a_long_prefill_decodes_running_requests_between_chunks() {
    let mut solo = engine(None);
    let a = request("The quick brown fox", 12, &[]);
    let long_prompt = ["Once upon a time"; 6].join(" ");
    let b = request(&long_prompt, 8, &[]);
    let want_a = alone(&mut solo, a.clone());
    let want_b = alone(&mut solo, b.clone());
    assert!(want_a.finish.is_some() && want_b.finish.is_some());

    let mut e = engine(Some(BatchConfig::DEFAULT));
    let (mut rx_a, taken) = admit(&mut e, a);
    assert!(taken);
    let (mut rx_b, taken) = admit(&mut e, b);
    assert!(taken);
    let mut seen_a = drain(&mut rx_a);
    assert!(
        !seen_a.text.is_empty(),
        "the running request streams while the long prompt prefills"
    );
    let mid = {
        let ev = &e.graph.events;
        let start = ev
            .iter()
            .position(|s| s == "prefill-start 24")
            .expect("split prefill started");
        let end = ev
            .iter()
            .position(|s| s == "prefill-done")
            .expect("split prefill finished");
        ev[start + 1..end].to_vec()
    };
    assert!(
        mid.iter().filter(|s| s.starts_with("chunk ")).count() > 1,
        "{mid:?}"
    );
    assert!(
        mid.iter().filter(|s| s.starts_with("decode ")).count() > 0,
        "{mid:?}"
    );
    for pair in mid.windows(2) {
        assert!(
            !(pair[0].starts_with("chunk ") && pair[1].starts_with("chunk ")),
            "a decode step runs between chunks: {mid:?}"
        );
    }
    assert!(
        mid.iter()
            .filter_map(|s| s.strip_prefix("chunk "))
            .all(|n| n.parse::<usize>().unwrap() <= 4),
        "each step stays within the prefill token budget: {mid:?}"
    );

    let mut steps = 0;
    while e.held() > 0 {
        e.step();
        steps += 1;
        assert!(steps < 100);
    }
    let rest = drain(&mut rx_a);
    seen_a.text.push_str(&rest.text);
    seen_a.finish = seen_a.finish.or(rest.finish);
    seen_a.output_tokens = seen_a.output_tokens.max(rest.output_tokens);
    seen_a.error |= rest.error;
    assert_eq!(seen_a, want_a);
    assert_eq!(drain(&mut rx_b), want_b);
}

#[test]
fn an_interleaved_prefill_retries_a_timeout_with_a_smaller_chunk() {
    let mut solo = engine(None);
    let a = request("The quick brown fox", 12, &[]);
    let long_prompt = ["Once upon a time"; 3].join(" ");
    let b = request(&long_prompt, 8, &[]);
    let want_a = alone(&mut solo, a.clone());
    let want_b = alone(&mut solo, b.clone());

    let mut e = engine(Some(BatchConfig::DEFAULT));
    e.graph.chunk = 8;
    e.graph.chunk_configured = 8;
    e.graph.split_timeouts = 2;
    let (mut rx_a, taken) = admit(&mut e, a);
    assert!(taken);
    let (mut rx_b, taken) = admit(&mut e, b);
    assert!(taken);
    assert_eq!(e.counters.gpu_timeouts, 2);
    assert_eq!(e.counters.gpu_timeout_retries, 2);
    assert_eq!(e.graph.chunk, 8, "the configured chunk comes back");
    let ev = &e.graph.events;
    assert_eq!(
        ev.iter().filter(|s| s.starts_with("prefill-start")).count(),
        3,
        "{ev:?}"
    );
    assert_eq!(ev.iter().filter(|s| *s == "discard").count(), 2, "{ev:?}");
    let first_discard = ev.iter().position(|s| s == "discard").expect("discard");
    let second_discard = ev
        .iter()
        .rposition(|s| s == "discard")
        .expect("second discard");
    assert!(
        ev[..first_discard].contains(&"chunk 8".to_string()),
        "the first attempt ran a chunk before the timeout: {ev:?}"
    );
    assert!(
        ev[first_discard..second_discard].contains(&"chunk 4".to_string()),
        "the retry ran a halved chunk before the second timeout: {ev:?}"
    );
    let last_start = ev
        .iter()
        .rposition(|s| s.starts_with("prefill-start"))
        .expect("retry start");
    let done = ev
        .iter()
        .position(|s| s == "prefill-done")
        .expect("prefill done");
    let retried = &ev[last_start..done];
    assert!(
        retried.iter().all(|s| {
            s.strip_prefix("chunk ")
                .is_none_or(|n| n.parse::<usize>().unwrap() <= 2)
        }),
        "the retried chunks use the halved chunk: {retried:?}"
    );
    assert!(
        retried.iter().any(|s| s.starts_with("decode ")),
        "running requests decode between the retried chunks: {retried:?}"
    );

    let mut steps = 0;
    while e.held() > 0 {
        e.step();
        steps += 1;
        assert!(steps < 100);
    }
    let mut seen_a = drain(&mut rx_a);
    seen_a = join_seen(seen_a, &mut rx_a);
    assert_eq!(seen_a, want_a);
    assert_eq!(drain(&mut rx_b), want_b);
}

#[test]
fn a_cancelled_interleaved_prefill_leaves_running_requests_going() {
    let mut solo = engine(None);
    let a = request("The quick brown fox", 12, &[]);
    let long_prompt = ["Once upon a time"; 6].join(" ");
    let want_a = alone(&mut solo, a.clone());

    let mut e = engine(Some(BatchConfig::DEFAULT));
    e.graph.split_cancel_after = Some(2);
    let (mut rx_a, taken) = admit(&mut e, a);
    assert!(taken);
    let (mut rx_b, taken) = admit(&mut e, request(&long_prompt, 8, &[]));
    assert!(taken);
    assert_eq!(e.held(), 1, "the cancelled prefill is not held");
    assert_eq!(e.counters.cancelled, 1);
    let ev = &e.graph.events;
    assert_eq!(
        ev.iter().filter(|s| s.starts_with("chunk ")).count(),
        2,
        "{ev:?}"
    );
    assert!(
        ev.iter().any(|s| s.starts_with("decode ")),
        "the running request decoded before the cancellation: {ev:?}"
    );
    assert!(
        !ev.iter().any(|s| *s == "prefill-done"),
        "the cancelled prefill never finished: {ev:?}"
    );
    assert_eq!(e.traces.back().unwrap().finish, "cancelled");
    let empty = Seen {
        text: String::new(),
        finish: None,
        output_tokens: 0,
        error: false,
    };
    assert_eq!(drain(&mut rx_b), empty);

    let mut steps = 0;
    while e.held() > 0 {
        e.step();
        steps += 1;
        assert!(steps < 100);
    }
    let mut seen_a = drain(&mut rx_a);
    seen_a = join_seen(seen_a, &mut rx_a);
    assert_eq!(seen_a, want_a);
}

#[test]
fn a_failed_alone_request_releases_the_live_cache() {
    let mut e = engine(Some(BatchConfig::DEFAULT));
    let req = request("The quick brown fox", 8, &[]);
    e.graph.fail_decode = true;
    let err = e.generate(req.clone(), &mut |_| true).unwrap_err();
    assert!(matches!(err, BackendError::Internal(_)));
    assert_eq!(e.graph.release_calls, 1);
    assert!(!e.graph.live_owned, "failed request leaves the cache idle");
    let seen = alone(&mut e, req);
    assert!(seen.finish.is_some());
    assert_eq!(e.graph.release_calls, 2);
    assert!(!e.graph.live_owned);
}

#[test]
fn finishing_a_held_request_mid_prefill_keeps_live_owned() {
    let mut e = engine(Some(BatchConfig::DEFAULT));
    let mut a = request("The quick brown fox", 12, &[]);
    let cancel = CancelToken::new();
    a.cancel = cancel.clone();
    let (mut rx_a, taken) = admit(&mut e, a);
    assert!(taken);
    cancel.cancel();
    let long_prompt = ["Once upon a time"; 6].join(" ");
    let (mut rx_b, taken) = admit(&mut e, request(&long_prompt, 8, &[]));
    assert!(taken);
    let ev = &e.graph.events;
    assert!(
        ev.iter().any(|s| s == "prefill-start 24"),
        "split prefill started: {ev:?}"
    );
    assert!(
        ev.iter().any(|s| s == "prefill-done"),
        "split prefill finished: {ev:?}"
    );
    assert_eq!(
        e.held(),
        1,
        "the held request finished during the interleaved prefill"
    );
    assert_eq!(
        e.graph.release_calls, 0,
        "finishing a held request must not release the incoming prefill's live cache"
    );
    drive(&mut e);
    assert_eq!(e.graph.release_calls, 0);
    assert_eq!(drain(&mut rx_a).finish, None);
    assert_eq!(drain(&mut rx_b).finish, Some(FinishReason::Length));
}

#[test]
fn finishing_a_held_request_mid_resume_keeps_live_owned() {
    let reqs = memory_requests(2);
    let mut e = memory_engine(34, 10);
    e.graph.chunk = 2;
    e.graph.chunk_configured = 2;
    let mut a = reqs[0].clone();
    let cancel = CancelToken::new();
    a.cancel = cancel.clone();
    let (mut rx_a, taken) = admit(&mut e, a);
    let (mut rx_b, taken_b) = admit(&mut e, reqs[1].clone());
    assert!(taken && taken_b);
    e.step();
    e.graph.committed = 22;
    e.step();
    assert_eq!(e.counters.preemptions, 1);
    e.graph.committed = 10;
    e.step();
    assert!(e.resuming.is_some(), "resume started");
    assert!(e.graph.live_owned, "resume owns the live cache");
    cancel.cancel();
    e.step();
    assert_eq!(
        e.graph.release_calls, 0,
        "finishing a held request must not release the resuming live cache"
    );
    drive(&mut e);
    assert_eq!(e.graph.release_calls, 0);
    assert_eq!(drain(&mut rx_a).finish, None);
    assert_eq!(drain(&mut rx_b).finish, Some(FinishReason::Length));
}

#[test]
fn a_drafting_request_runs_alone_until_another_queues() {
    let mut solo = engine(None);
    let want: Vec<Seen> = requests()
        .into_iter()
        .map(|r| alone(&mut solo, r))
        .collect();

    let mut e = engine(Some(BatchConfig::DEFAULT));
    e.graph.drafts = true;
    let pending = Arc::new(AtomicUsize::new(1));
    e.watch_queue(Arc::clone(&pending));
    let mut reqs = requests().into_iter();
    let first = reqs.next().unwrap();
    let (tx, mut rx0) = mpsc::unbounded_channel();
    let sink = Sink::new(tx, first.cancel.clone());
    // Nobody else queued (the count still holds this one): it runs alone.
    let Admission::Alone(first, sink) = e.admit(first, sink) else {
        panic!("a lone request on a drafting graph runs alone");
    };
    // Another generation queues before it runs: it parks after one step
    // and is held, and the next ones join it.
    let mut slot = Some(sink);
    e.run_alone(first, &mut slot).unwrap();
    assert!(slot.is_none(), "the engine took the sink");
    assert_eq!(e.held(), 1);
    pending.store(2, Ordering::SeqCst);
    let mut rxs = vec![];
    for r in reqs {
        let (rx, taken) = admit(&mut e, r);
        assert!(taken, "a request beside held ones joins the batch");
        rxs.push(rx);
    }
    pending.store(0, Ordering::SeqCst);
    let mut steps = 0;
    while e.held() > 0 {
        e.step();
        steps += 1;
        assert!(steps < 100);
    }
    let mut got = vec![drain(&mut rx0)];
    got.extend(rxs.iter_mut().map(drain));
    assert_eq!(got, want);
    assert!(e.graph.batches.contains(&3), "{:?}", e.graph.batches);
    assert!(e.graph.parked.is_empty(), "finished requests released");

    // With nobody queued it finishes alone and nothing is held.
    let last = request("Once upon a time", 12, &[]);
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mut slot = Some(Sink::new(tx, last.cancel.clone()));
    e.run_alone(last, &mut slot).unwrap();
    assert!(slot.is_some());
    assert_eq!(e.held(), 0);
    assert_eq!(drain(&mut rx), want[0]);

    // Two queued at once: the first joins a batch instead of drafting.
    pending.store(2, Ordering::SeqCst);
    let (_rx, taken) = admit(&mut e, request("The quick brown fox", 7, &[]));
    assert!(taken);
    assert_eq!(e.held(), 1);
}

#[test]
fn a_cancelled_request_leaves_the_batch_at_the_next_step() {
    let mut e = engine(Some(BatchConfig::DEFAULT));
    let a = request("Once upon a time", 40, &[]);
    let mut b = request("The quick brown fox", 40, &[]);
    let cancel = CancelToken::new();
    b.cancel = cancel.clone();
    let (mut rxa, _) = admit(&mut e, a);
    let (mut rxb, _) = admit(&mut e, b);
    e.step();
    cancel.cancel();
    e.step();
    assert_eq!(e.held(), 1);
    assert_eq!(
        e.graph.parked.len(),
        1,
        "the cancelled request's state is gone"
    );
    while e.held() > 0 {
        e.step();
    }
    let seen_b = drain(&mut rxb);
    assert_eq!(seen_b.finish, None);
    assert_eq!(drain(&mut rxa).finish, Some(FinishReason::Length));
    assert_eq!(e.counters.cancelled, 1);
}

#[test]
fn a_request_past_the_length_limit_fails_alone() {
    let mut solo = engine(None);
    let short = || request("Once upon a time", 30, &[]);
    let want = alone(&mut solo, short());
    let mut e = engine(Some(BatchConfig::DEFAULT));
    let (mut rx_long, _) = admit(
        &mut e,
        request(
            "In a distant galaxy far away, long ago, there lived",
            30,
            &[],
        ),
    );
    let (mut rx_short, _) = admit(&mut e, short());
    let mut lens: Vec<usize> = e.graph.parked.values().map(Vec::len).collect();
    lens.sort();
    // 30 tokens feed 29 steps: the short request ends at its prompt + 29,
    // the long one passes the limit on the way.
    assert!(lens[1] > lens[0] + 1, "{lens:?}");
    e.graph.limit = lens[0] + 29;
    while e.held() > 0 {
        e.step();
    }
    let seen_long = drain(&mut rx_long);
    assert!(
        seen_long.error && seen_long.finish.is_none(),
        "{seen_long:?}"
    );
    assert_eq!(drain(&mut rx_short), want);
    assert!(e.graph.parked.is_empty());
}

#[test]
fn requests_wait_for_room_and_unbatchable_ones_run_alone() {
    let mut e = engine(Some(BatchConfig {
        max: 2,
        tokens: 1 << 20,
    }));
    let (_ra, a) = admit(&mut e, request("Once upon a time", 30, &[]));
    let (_rb, b) = admit(&mut e, request("The quick brown fox", 30, &[]));
    assert!(a && b);
    let (tx, _rx) = mpsc::unbounded_channel();
    let c = request("In a distant galaxy", 30, &[]);
    let sink = Sink::new(tx, c.cancel.clone());
    assert!(matches!(e.admit(c, sink), Admission::Wait(..)));

    let (tx, _rx) = mpsc::unbounded_channel();
    let mut d = request("With logprobs", 5, &[]);
    d.logprobs = Some(2);
    let sink = Sink::new(tx, d.cancel.clone());
    assert!(matches!(e.admit(d, sink), Admission::Alone(..)));

    // A batch over its token budget takes nothing more, but a request alone
    // is admitted whatever its size.
    let mut small = engine(Some(BatchConfig { max: 4, tokens: 8 }));
    let (_r1, first) = admit(
        &mut small,
        request("a long enough prompt for the budget", 5, &[]),
    );
    assert!(first);
    let (tx, _rx) = mpsc::unbounded_channel();
    let next = request("another prompt", 5, &[]);
    let sink = Sink::new(tx, next.cancel.clone());
    assert!(matches!(small.admit(next, sink), Admission::Wait(..)));
}

#[test]
fn batching_off_hands_every_request_back() {
    let mut e = engine(None);
    let (tx, _rx) = mpsc::unbounded_channel();
    let r = request("Once upon a time", 5, &[]);
    let sink = Sink::new(tx, r.cancel.clone());
    assert!(matches!(e.admit(r, sink), Admission::Alone(..)));
}

#[test]
fn sampled_requests_batch_with_greedy_ones() {
    let mut e = engine(Some(BatchConfig::DEFAULT));
    let mut s = request("Once upon a time", 6, &[]);
    s.sampling = Sampling {
        temperature: Some(0.7),
        seed: Some(3),
        ..Default::default()
    };
    let (_r1, a) = admit(&mut e, s);
    let (_r2, b) = admit(&mut e, request("The quick brown fox", 6, &[]));
    assert!(a && b);
    while e.held() > 0 {
        e.step();
    }
    assert!(e.graph.batches.contains(&2));
    let paths: Vec<&str> = e.traces.iter().map(|t| t.path).collect();
    assert!(
        paths.contains(&"sampled-fast") && paths.contains(&"greedy-fast"),
        "{paths:?}"
    );
}

#[test]
fn a_client_that_stops_reading_does_not_stall_the_batch() {
    // More deltas than a client would usually buffer: the stalled client's
    // stream keeps them while its neighbour decodes to the end. Run on a
    // thread so a regression fails the test instead of hanging it.
    let n = 600;
    let (done, finished) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut e = engine(Some(BatchConfig::DEFAULT));
        let (stalled, a) = admit(&mut e, request("Once upon a time", n, &[]));
        let (mut reading, b) = admit(&mut e, request("The quick brown fox", n, &[]));
        assert!(a && b);
        let mut seen = drain(&mut reading);
        while e.held() > 0 {
            e.step();
            let more = drain(&mut reading);
            seen.text.push_str(&more.text);
            seen.finish = seen.finish.or(more.finish);
            seen.output_tokens = seen.output_tokens.max(more.output_tokens);
        }
        let _ = done.send((seen, stalled.len()));
    });
    let (seen, waiting) = finished
        .recv_timeout(std::time::Duration::from_secs(60))
        .expect("the batch stalled behind a client that stopped reading");
    assert_eq!(seen.finish, Some(FinishReason::Length), "{seen:?}");
    assert_eq!(seen.output_tokens, n as u32);
    assert!(
        waiting > 256,
        "the stalled stream holds its deltas: {waiting}"
    );
}

fn memory_requests(n: usize) -> Vec<GenerateRequest> {
    let prompts = [
        "Once upon a time",
        "The quick brown fox",
        "In a distant galaxy",
    ];
    (0..n)
        .map(|i| {
            let mut r = request(prompts[i % prompts.len()], 8, &[]);
            r.request_id = format!("m{i}");
            r
        })
        .collect()
}

fn memory_engine(limit: usize, committed: usize) -> GraphEngine<Script> {
    let mut e = engine(Some(BatchConfig::DEFAULT));
    e.graph.mem_limit = Some(limit);
    e.graph.committed = committed;
    e.graph.kv_bytes_per_token = 1;
    e.graph.state_bytes = 0;
    e
}

/// Drive the scheduler like `serve_commands`: offer waiting requests in
/// order, step held ones, and return every stream in request order.
fn run_pending(e: &mut GraphEngine<Script>, reqs: Vec<GenerateRequest>) -> Vec<Seen> {
    let n = reqs.len();
    let mut out: Vec<Option<Stream>> = (0..n).map(|_| None).collect();
    let mut pending: VecDeque<(usize, GenerateRequest, Sink, Stream)> = reqs
        .into_iter()
        .enumerate()
        .map(|(i, req)| {
            let (tx, rx) = mpsc::unbounded_channel();
            let sink = Sink::new(tx, req.cancel.clone());
            (i, req, sink, rx)
        })
        .collect();
    let mut steps = 0;
    loop {
        while let Some((i, req, sink, rx)) = pending.pop_front() {
            match e.admit(req, sink) {
                Admission::Taken => out[i] = Some(rx),
                Admission::Wait(req, sink) => {
                    pending.push_front((i, req, sink, rx));
                    break;
                }
                Admission::Alone(req, sink) => {
                    let mut slot = Some(sink);
                    e.run_alone(req, &mut slot).unwrap();
                    out[i] = Some(rx);
                }
            }
        }
        if pending.is_empty() && e.held() == 0 && e.preempted.is_empty() {
            break;
        }
        e.step();
        steps += 1;
        assert!(steps < 1000, "scheduler did not finish");
    }
    out.into_iter()
        .map(|mut rx| drain(rx.as_mut().unwrap()))
        .collect()
}

#[test]
fn a_hard_memory_limit_serves_more_requests_than_fit_with_zero_swap_outs() {
    let reqs = memory_requests(5);
    let mut solo = engine(None);
    let want: Vec<Seen> = reqs
        .clone()
        .into_iter()
        .map(|r| alone(&mut solo, r))
        .collect();
    // Each request needs 4 prompt + 8 max_tokens = 12 bytes; 10 committed
    // leaves room for only one (ignoring committed would fit two).
    let mut e = memory_engine(30, 10);
    let got = run_pending(&mut e, reqs);
    assert_eq!(got, want);
    assert_eq!(e.graph.swap_outs, 0);
    assert!(e.graph.max_used <= 30, "used {} > 30", e.graph.max_used);
    assert_eq!(e.counters.preemptions, 0);
    assert_eq!(e.held_reserved, 0);
    assert!(e.graph.parked.is_empty());
    assert!(
        e.graph.batches.iter().all(|&n| n == 1),
        "the second request must wait for the first: {:?}",
        e.graph.batches
    );
}

#[test]
fn memory_pressure_preempts_newest_and_resumes_with_exact_tokens() {
    let reqs = memory_requests(3);
    let mut solo = engine(None);
    let want: Vec<Seen> = reqs
        .clone()
        .into_iter()
        .map(|r| alone(&mut solo, r))
        .collect();
    let mut e = memory_engine(34, 10);
    let (mut rx0, taken0) = admit(&mut e, reqs[0].clone());
    let (mut rx1, taken1) = admit(&mut e, reqs[1].clone());
    assert!(taken0 && taken1);
    e.step();
    assert_eq!(e.counters.preemptions, 0);
    // Snapshots/expert cache grow: memory runs short mid-decode.
    e.graph.committed = 22;
    e.step();
    assert_eq!(e.counters.preemptions, 1);
    assert_eq!(e.preempted.len(), 1);
    assert_eq!(e.graph.parked.len(), 1);
    assert_eq!(
        e.preempted.front().unwrap().live.req.request_id,
        reqs[1].request_id,
        "the newest request is preempted"
    );
    let rest = run_pending(&mut e, vec![reqs[2].clone()]);
    let mut got = vec![drain(&mut rx0), drain(&mut rx1)];
    got.extend(rest);
    assert_eq!(got, want);
    assert!(e.graph.resumes >= 1, "the preempted request resumed");
    assert_eq!(e.graph.swap_outs, 0);
    assert!(e.graph.max_used <= 34, "used {} > 34", e.graph.max_used);
    assert_eq!(e.held_reserved, 0);
    assert!(e.preempted.is_empty());
}

#[test]
fn a_request_that_cannot_fit_alone_is_rejected_with_the_memory_numbers() {
    let req = memory_requests(1).remove(0);
    let mut e = memory_engine(20, 10);
    let (tx, mut rx) = mpsc::unbounded_channel();
    let sink = Sink::new(tx, req.cancel.clone());
    assert!(matches!(e.admit(req.clone(), sink), Admission::Taken));
    let err = last_error(&mut rx).expect("the request is rejected");
    match &err {
        BackendError::InvalidRequest { message, code } => {
            assert_eq!(code, "memory_limit_exceeded");
            assert!(message.contains("needs 12 bytes"), "{message}");
            assert!(message.contains("only 10 bytes"), "{message}");
            assert!(message.contains("TACHYON_MEM_BUDGET"), "{message}");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    assert_eq!(e.held(), 0);
    assert!(e.graph.parked.is_empty());

    let mut solo = memory_engine(20, 10).with_batching(None);
    let err = solo.generate(req, &mut |_| true).unwrap_err();
    match err {
        BackendError::InvalidRequest { message, code } => {
            assert_eq!(code, "memory_limit_exceeded");
            assert!(message.contains("needs 12 bytes"), "{message}");
            assert!(message.contains("only 10 bytes"), "{message}");
        }
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn a_cancelled_request_frees_its_memory_within_the_step() {
    let reqs = memory_requests(3);
    let mut e = memory_engine(34, 10);
    let mut b = reqs[1].clone();
    let cancel = CancelToken::new();
    b.cancel = cancel.clone();
    let (mut rxa, taken_a) = admit(&mut e, reqs[0].clone());
    let (mut rxb, taken_b) = admit(&mut e, b);
    assert!(taken_a && taken_b);
    assert_eq!(e.held_reserved, 24);
    cancel.cancel();
    e.step();
    assert_eq!(e.held(), 1);
    assert_eq!(e.held_reserved, 12, "the cancelled reservation is freed");
    assert_eq!(e.graph.parked.len(), 1, "the cancelled KV is dropped");
    // The memory freed in the step admits the next request at once.
    let (mut rxc, taken_c) = admit(&mut e, reqs[2].clone());
    assert!(taken_c, "room freed by cancellation is usable at once");
    assert_eq!(e.held(), 2);
    while e.held() > 0 {
        e.step();
    }
    assert_eq!(drain(&mut rxb).finish, None);
    assert_eq!(drain(&mut rxa).finish, Some(FinishReason::Length));
    assert_eq!(drain(&mut rxc).finish, Some(FinishReason::Length));
    assert_eq!(e.held_reserved, 0);
    assert!(e.graph.parked.is_empty());
}

fn drive(e: &mut GraphEngine<Script>) {
    let mut steps = 0;
    while e.held() > 0 {
        e.step();
        steps += 1;
        assert!(steps < 1000, "scheduler did not finish");
    }
}

#[test]
fn memory_charge_counts_capacity_rounding_growth_and_state_copies() {
    let b = MemoryBudget {
        limit: None,
        committed: 0,
        kv_bytes_per_token: 100,
        state_bytes: 10,
        state_copies: 2,
        kv_headroom: 2048,
        kv_step: 256,
        kv_grow_max: 4096,
    };
    // 100 + 2048 = 2148 -> 2304 reserved; 100 + 256 = 356 stays under it.
    assert_eq!(b.request_bytes(100, 256), 2304 * 100 + 20);
    // 100 + 10000 = 10100 > 2304: growth adds 10100/16 = 631, rounded to
    // 10752.
    assert_eq!(b.request_bytes(100, 10000), 10752 * 100 + 20);
    // The old charge (one state copy, no capacity) would be 10 + 35600.
    assert!(b.request_bytes(100, 256) > 10 + 356 * 100);
}

#[test]
fn several_preemptions_resume_in_order_with_exact_tokens() {
    let reqs = memory_requests(3);
    let mut solo = engine(None);
    let want: Vec<Seen> = reqs
        .clone()
        .into_iter()
        .map(|r| alone(&mut solo, r))
        .collect();
    let mut e = memory_engine(46, 10);
    let mut streams = Vec::new();
    for r in reqs {
        let (rx, taken) = admit(&mut e, r);
        assert!(taken);
        streams.push(rx);
    }
    e.step();
    e.graph.committed = 30;
    e.step();
    assert_eq!(e.counters.preemptions, 2);
    assert_eq!(e.preempted.len(), 2);
    assert_eq!(
        e.preempted.front().unwrap().live.req.request_id,
        "m1",
        "oldest preempted first"
    );
    assert_eq!(e.preempted.back().unwrap().live.req.request_id, "m2");
    drive(&mut e);
    let got: Vec<Seen> = streams.iter_mut().map(drain).collect();
    assert_eq!(got, want);
    assert_eq!(e.graph.swap_outs, 0);
    assert_eq!(e.held_reserved, 0);
}

#[test]
fn pressure_during_interleaved_prefill_suspends_the_newer_request() {
    let reqs = memory_requests(2);
    let mut solo = engine(None);
    let want: Vec<Seen> = reqs
        .clone()
        .into_iter()
        .map(|r| alone(&mut solo, r))
        .collect();
    let mut e = memory_engine(34, 10);
    e.graph.chunk = 2;
    e.graph.chunk_configured = 2;
    e.graph.commit_after_chunk = Some((1, 22));
    let got = run_pending(&mut e, reqs);
    assert_eq!(got, want);
    assert_eq!(e.counters.preemptions, 0);
    assert_eq!(e.graph.swap_outs, 0);
    assert!(
        e.graph.events.iter().any(|ev| ev == "drop"),
        "the incoming prefill was suspended: {:?}",
        e.graph.events
    );
    assert!(
        e.graph.events.iter().any(|ev| ev == "prefill-start 4"),
        "{:?}",
        e.graph.events
    );
}

#[test]
fn preempted_requests_do_not_hang_serve_commands() {
    let mut solo = engine(None);
    let a = request("Once upon a time", 6, &[]);
    let b = request("The quick brown fox", 6, &[]);
    let want_b = alone(&mut solo, b.clone());
    let mut e = memory_engine(34, 10);
    let cancel_a = a.cancel.clone();
    let (mut rxa, taken_a) = admit(&mut e, a);
    let (mut rxb, taken_b) = admit(&mut e, b);
    assert!(taken_a && taken_b);
    e.step();
    // Memory pressure preempts the newest request (b), leaving a held.
    e.graph.committed = 22;
    e.step();
    assert_eq!(e.preempted.len(), 1);
    cancel_a.cancel();
    // A closed command channel must not return while the preempted request
    // is still outstanding; serve_commands resumes it and finishes.
    let (tx, mut rx) = mpsc::unbounded_channel::<Command>();
    drop(tx);
    let pending = Arc::new(AtomicUsize::new(0));
    let log = crate::crash::EngineLog::default();
    assert!(
        serve_commands(&mut e, &mut rx, &pending, &log).is_ok(),
        "serve_commands finishes"
    );
    assert_eq!(e.held(), 0);
    assert_eq!(e.preempted.len(), 0);
    assert!(e.resuming.is_none());
    assert_eq!(drain(&mut rxb), want_b);
    let seen_a = drain(&mut rxa);
    assert_eq!(seen_a.finish, None, "a was cancelled");
}

#[test]
fn snapshots_above_the_plan_share_are_evicted_before_preemption() {
    let reqs = memory_requests(2);
    let mut solo = engine(None);
    let want: Vec<Seen> = reqs
        .clone()
        .into_iter()
        .map(|r| alone(&mut solo, r))
        .collect();
    let mut e = memory_engine(34, 10);
    let mut streams = Vec::new();
    for r in reqs {
        let (rx, taken) = admit(&mut e, r);
        assert!(taken);
        streams.push(rx);
    }
    e.graph.committed = 22;
    e.graph.evictable = 12;
    e.step();
    assert_eq!(e.graph.evict_calls, 1);
    assert_eq!(e.counters.preemptions, 0);
    drive(&mut e);
    let got: Vec<Seen> = streams.iter_mut().map(drain).collect();
    assert_eq!(got, want);
    assert_eq!(e.graph.swap_outs, 0);
}

#[test]
fn resume_interleaves_with_held_decode_and_retries_timeouts() {
    let reqs = memory_requests(2);
    let mut solo = engine(None);
    let want: Vec<Seen> = reqs
        .clone()
        .into_iter()
        .map(|r| alone(&mut solo, r))
        .collect();
    let mut e = memory_engine(34, 10);
    e.graph.chunk = 2;
    e.graph.chunk_configured = 2;
    let mut streams = Vec::new();
    for r in reqs {
        let (rx, taken) = admit(&mut e, r);
        assert!(taken);
        streams.push(rx);
    }
    e.step();
    e.graph.committed = 22;
    e.step();
    assert_eq!(e.counters.preemptions, 1);
    e.graph.committed = 10;
    e.graph.resume_timeouts = 1;
    drive(&mut e);
    let got: Vec<Seen> = streams.iter_mut().map(drain).collect();
    assert_eq!(got, want);
    assert!(e.counters.gpu_timeouts >= 1);
    assert!(e.counters.gpu_timeout_retries >= 1);
    let events = &e.graph.events;
    let start = events
        .iter()
        .position(|ev| ev == "resume-start 4 1")
        .expect("resume started");
    let done = events
        .iter()
        .rposition(|ev| ev == "resume-done")
        .expect("resume finished");
    assert!(
        events[start..done]
            .iter()
            .any(|ev| ev.starts_with("decode ")),
        "held decode interleaved with resume: {:?}",
        &events[start..=done]
    );
    assert_eq!(e.graph.swap_outs, 0);
}

#[test]
fn a_resumed_sampled_request_keeps_params_penalties_and_drawn_tokens() {
    let mut solo = engine(None);
    let mut s = request("Once upon a time", 5, &[]);
    s.request_id = "sampled".into();
    s.sampling = Sampling {
        temperature: Some(0.7),
        seed: Some(7),
        presence_penalty: Some(0.5),
        frequency_penalty: Some(0.25),
        ..Default::default()
    };
    let g = request("The quick brown fox", 5, &[]);
    let want_s = alone(&mut solo, s.clone());
    let mut e = memory_engine(34, 10);
    let (mut rxg, taken_g) = admit(&mut e, g);
    let (mut rxs, taken_s) = admit(&mut e, s);
    assert!(taken_s && taken_g);
    e.step();
    e.graph.committed = 22;
    e.step();
    assert_eq!(e.preempted.len(), 1);
    assert_eq!(e.preempted.front().unwrap().live.req.request_id, "sampled");
    e.graph.committed = 10;
    drive(&mut e);
    assert_eq!(drain(&mut rxs), want_s);
    let _ = drain(&mut rxg);
    assert!(!e.graph.resume_calls.is_empty());
    let (params, drawn) = &e.graph.resume_calls[0];
    let params = params.expect("sampling parameters restored");
    assert_eq!(params.seed, Some(7));
    assert_eq!(params.presence_penalty, 0.5);
    assert_eq!(params.frequency_penalty, 0.25);
    assert_eq!(drawn.len(), 2, "initial token plus one step: {drawn:?}");
    assert_eq!(e.graph.swap_outs, 0);
}

#[test]
fn a_resumed_sampled_request_restores_loop_guard_penalties() {
    let chat = |text: &str| {
        let mut r = request("", 5, &[]);
        r.prompt = None;
        r.messages = vec![Message::new(Role::User, text)];
        r.thinking = Some(Thinking {
            enabled: true,
            effort: None,
            budget_tokens: None,
        });
        r.sampling = Sampling {
            temperature: Some(0.7),
            seed: Some(5),
            ..Default::default()
        };
        r.request_id = text.into();
        r
    };
    let mut e = memory_engine(0, 10);
    // One possible token: every reasoning token repeats, so the loop guard
    // escalates after two tokens.
    let word = e.graph.words[0];
    e.graph.words = vec![word];
    e.loop_guard = LoopGuardConfig {
        enabled: true,
        ngram: 1,
        window: 2,
        min_tokens: 1,
        threshold: 0.5,
        repeats: 1,
        escalate: Some(crate::loop_guard::Escalation {
            presence_penalty: 2.0,
            frequency_penalty: 1.0,
        }),
    };
    e.think_close = Some(9999);
    e.graph.chunk = 64;
    e.graph.chunk_configured = 64;
    let f = chat("Once upon a time");
    let g = request("The quick brown fox", 8, &[]);
    let need_f = {
        let prompt_len = e.prepare(&f).unwrap().prompt.len();
        memory_need(&e.graph.memory_budget(), prompt_len, f.max_tokens)
    };
    let need_g = memory_need(&e.graph.memory_budget(), 4, g.max_tokens);
    e.graph.mem_limit = Some(10 + need_f + need_g);
    let (mut rxg, taken_g) = admit(&mut e, g);
    let (mut rxf, taken_f) = admit(&mut e, f);
    assert!(taken_f && taken_g);
    e.step();
    e.step();
    assert_eq!(e.counters.loop_escalated, 1);
    assert!(
        e.graph
            .parked_penalties
            .iter()
            .any(|&(_, p, f)| p == 2.0 && f == 1.0),
        "{:?}",
        e.graph.parked_penalties
    );
    e.graph.committed = 10 + need_g;
    e.step();
    assert_eq!(e.counters.preemptions, 1);
    assert_eq!(e.preempted.len(), 1);
    assert_eq!(
        e.preempted.front().unwrap().live.req.request_id,
        "Once upon a time"
    );
    e.graph.committed = 10;
    drive(&mut e);
    let _ = drain(&mut rxg);
    let seen = drain(&mut rxf);
    assert_eq!(seen.finish, Some(FinishReason::Length));
    let (params, drawn) = &e.graph.resume_calls[0];
    let params = params.expect("sampling parameters restored");
    assert_eq!(params.presence_penalty, 2.0);
    assert_eq!(params.frequency_penalty, 1.0);
    assert!(params.history, "history keeps penalty counts");
    assert_eq!(drawn.len(), 3, "initial token plus two steps: {drawn:?}");
    assert_eq!(e.graph.swap_outs, 0);
}

#[test]
fn admission_evicts_snapshots_above_share_before_rejecting() {
    // admit: 12 needed, 11 available until the excess snapshot is evicted.
    let mut e = memory_engine(34, 23);
    e.graph.evictable = 10;
    let req = memory_requests(1).remove(0);
    let (mut rx, taken) = admit(&mut e, req);
    assert!(taken, "admission succeeds after eviction");
    assert_eq!(e.graph.evict_calls, 1);
    drive(&mut e);
    assert_eq!(drain(&mut rx).finish, Some(FinishReason::Length));
    assert_eq!(e.graph.swap_outs, 0);

    // admit before returning Wait for memory: two fit only after eviction.
    let mut e = memory_engine(34, 10);
    let (mut rxa, taken_a) = admit(&mut e, memory_requests(1).remove(0));
    assert!(taken_a);
    e.graph.committed = 11;
    e.graph.evictable = 1;
    let (mut rxb, taken_b) = admit(&mut e, memory_requests(1).remove(0));
    assert!(taken_b, "the second request is admitted, not waiting");
    assert_eq!(e.graph.evict_calls, 1);
    drive(&mut e);
    assert_eq!(drain(&mut rxa).finish, Some(FinishReason::Length));
    assert_eq!(drain(&mut rxb).finish, Some(FinishReason::Length));

    // run_alone: begin evicts before rejecting the request.
    let mut e = engine(None);
    e.graph.mem_limit = Some(34);
    e.graph.committed = 23;
    e.graph.evictable = 10;
    e.graph.kv_bytes_per_token = 1;
    let seen = alone(&mut e, memory_requests(1).remove(0));
    assert_eq!(seen.finish, Some(FinishReason::Length));
    assert_eq!(e.graph.evict_calls, 1);
    assert_eq!(e.graph.swap_outs, 0);
}

#[test]
fn pressure_while_resuming_drops_the_resuming_request_first() {
    let reqs = memory_requests(2);
    let mut solo = engine(None);
    let want: Vec<Seen> = reqs
        .clone()
        .into_iter()
        .map(|r| alone(&mut solo, r))
        .collect();
    let mut e = memory_engine(34, 10);
    let mut streams = Vec::new();
    for r in reqs {
        let (rx, taken) = admit(&mut e, r);
        assert!(taken);
        streams.push(rx);
    }
    e.step();
    e.graph.committed = 22;
    e.step();
    assert_eq!(e.counters.preemptions, 1);
    assert_eq!(e.preempted.front().unwrap().live.req.request_id, "m1");
    // Free memory so m1 starts resuming while m0 is still held.
    e.graph.committed = 10;
    e.step();
    assert!(e.resuming.is_some());
    assert_eq!(e.held.len(), 1);
    assert_eq!(e.held[0].live.req.request_id, "m0");
    // Pressure now drops the newer resuming m1 before touching held m0.
    e.graph.committed = 22;
    e.step();
    assert!(e.resuming.is_none());
    assert_eq!(e.preempted.len(), 1);
    assert_eq!(e.preempted.front().unwrap().live.req.request_id, "m1");
    assert_eq!(e.held.len(), 1);
    assert_eq!(e.held[0].live.req.request_id, "m0");
    assert_eq!(e.counters.preemptions, 1, "m0 was not preempted");
    e.graph.committed = 10;
    drive(&mut e);
    let got: Vec<Seen> = streams.iter_mut().map(drain).collect();
    assert_eq!(got, want);
    assert_eq!(e.graph.swap_outs, 0);
}

#[test]
fn pressure_during_prefill_suspends_newer_then_preempts_older() {
    let reqs = memory_requests(2);
    let mut solo = engine(None);
    let want: Vec<Seen> = reqs
        .clone()
        .into_iter()
        .map(|r| alone(&mut solo, r))
        .collect();
    let mut e = memory_engine(34, 10);
    e.graph.chunk = 2;
    e.graph.chunk_configured = 2;
    e.graph.commit_after_chunk = Some((1, 28));
    e.graph.shedable = 6;
    let got = run_pending(&mut e, reqs);
    assert_eq!(got, want);
    assert_eq!(e.counters.preemptions, 1);
    assert_eq!(e.graph.swap_outs, 0);
    let events = &e.graph.events;
    let drop_at = events
        .iter()
        .position(|ev| ev == "drop")
        .expect("incoming prefill suspended");
    let shed_at = events
        .iter()
        .position(|ev| ev == "shed")
        .expect("memory shed for the preempted older request");
    assert!(drop_at < shed_at, "{events:?}");
}

#[test]
fn a_preempted_request_sheds_memory_before_failing() {
    let reqs = memory_requests(2);
    let mut solo = engine(None);
    let want: Vec<Seen> = reqs
        .clone()
        .into_iter()
        .map(|r| alone(&mut solo, r))
        .collect();
    let mut e = memory_engine(34, 10);
    let mut streams = Vec::new();
    for r in reqs {
        let (rx, taken) = admit(&mut e, r);
        assert!(taken);
        streams.push(rx);
    }
    e.step();
    e.graph.committed = 22;
    e.step();
    assert_eq!(e.counters.preemptions, 1);
    // More committed memory makes the preempted request not fit alone; only
    // shedding memory can let it resume.
    e.graph.committed = 25;
    e.graph.shedable = 15;
    drive(&mut e);
    let got: Vec<Seen> = streams.iter_mut().map(drain).collect();
    assert_eq!(got, want);
    assert!(e.graph.shed_calls >= 1);
    assert!(e.graph.events.iter().any(|ev| ev == "shed"));
    assert_eq!(e.graph.swap_outs, 0);
}

#[test]
fn a_forced_think_close_survives_preemption_and_resume() {
    let chat = |text: &str| {
        let mut r = request("", 5, &[]);
        r.prompt = None;
        r.messages = vec![Message::new(Role::User, text)];
        r.thinking = Some(Thinking {
            enabled: true,
            effort: None,
            budget_tokens: Some(1),
        });
        r.request_id = text.into();
        r
    };
    let mut e = memory_engine(0, 10);
    let f = chat("Once upon a time");
    let g = request("The quick brown fox", 5, &[]);
    let need_f = {
        let prompt_len = e.prepare(&f).unwrap().prompt.len();
        memory_need(&e.graph.memory_budget(), prompt_len, f.max_tokens)
    };
    let need_g = memory_need(&e.graph.memory_budget(), 4, g.max_tokens);
    e.graph.mem_limit = Some(10 + need_f + need_g);
    e.graph.chunk = 64;
    e.graph.chunk_configured = 64;
    let close = e.tokenizer.encode(" upon")[0];
    e.think_close = Some(close);
    // Solo reference with the same forced close token.
    let mut solo = memory_engine(10 + need_f, 10);
    solo.think_close = Some(close);
    let want_f = alone(&mut solo, f.clone());
    assert!(
        want_f.text.contains("upon"),
        "the forced close token is in the output: {want_f:?}"
    );
    let (mut rxg, taken_g) = admit(&mut e, g);
    let (mut rxf, taken_f) = admit(&mut e, f);
    assert!(taken_f && taken_g);
    e.step();
    assert!(
        e.held
            .iter()
            .find(|h| h.live.req.request_id == "Once upon a time")
            .unwrap()
            .live
            .force_close,
        "the first token hit the thinking budget"
    );
    e.graph.committed = 10 + need_g;
    e.step();
    assert_eq!(e.counters.preemptions, 1);
    assert_eq!(e.preempted.len(), 1);
    assert_eq!(
        e.preempted.front().unwrap().live.req.request_id,
        "Once upon a time"
    );
    e.graph.committed = 10;
    drive(&mut e);
    assert_eq!(drain(&mut rxf), want_f);
    let _ = drain(&mut rxg);
    assert_eq!(e.graph.swap_outs, 0);
}

/// An engine double that holds every request for a fixed number of steps
/// and logs what ran when.
#[derive(Default)]
struct Order {
    held: Vec<(String, usize, Sink)>,
    log: Vec<String>,
    /// Panic in the first step, after taking out the first held request.
    panic_in_step: bool,
}

impl Engine for Order {
    fn run(
        &mut self,
        request: EngineRequest,
        _emit: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(), BackendError> {
        self.log.push(format!("run {}", request.request_id));
        Ok(())
    }
    fn control(&mut self, request: ControlRequest) -> Result<Value, BackendError> {
        self.log.push(format!("control {}", request.op));
        Ok(json!({}))
    }
    fn admit(&mut self, request: EngineRequest, sink: Sink) -> Admission {
        if request.logprobs.is_some() {
            return Admission::Alone(request, sink);
        }
        self.log.push(format!("admit {}", request.request_id));
        self.held.push((request.request_id.clone(), 3, sink));
        Admission::Taken
    }
    fn step(&mut self) {
        if self.panic_in_step {
            let _first = self.held.remove(0);
            panic!("step failed");
        }
        for h in &mut self.held {
            h.1 -= 1;
        }
        let log = &mut self.log;
        self.held.retain(|h| {
            if h.1 == 0 {
                log.push(format!("done {}", h.0));
            }
            h.1 > 0
        });
    }
    fn held(&self) -> usize {
        self.held.len()
    }
    fn abandon(&mut self, err: &BackendError) {
        for (_, _, mut sink) in self.held.drain(..) {
            sink.fail(err.clone());
        }
    }
    fn control_between_steps(
        &mut self,
        request: &ControlRequest,
    ) -> Option<Result<Value, BackendError>> {
        (request.op == "traces").then(|| {
            self.log.push("control traces (between steps)".into());
            Ok(json!({}))
        })
    }
}

#[test]
fn the_scheduler_keeps_controls_and_lone_requests_in_order() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let generate = |id: &str, logprobs: bool| {
        let (out, _rx) = mpsc::unbounded_channel();
        std::mem::forget(_rx);
        Command::Generate {
            request: GenerateRequest {
                request_id: id.into(),
                logprobs: logprobs.then_some(1),
                ..Default::default()
            },
            out,
            queued: None,
        }
    };
    let control = |op: &str| {
        let (out, _rx) = oneshot::channel();
        std::mem::forget(_rx);
        Command::Control {
            request: ControlRequest {
                op: op.into(),
                args: json!({}),
            },
            out,
        }
    };
    tx.send(generate("a", false)).unwrap();
    tx.send(generate("b", false)).unwrap();
    tx.send(control("traces")).unwrap();
    tx.send(control("toggle")).unwrap();
    tx.send(generate("c", false)).unwrap();
    tx.send(generate("lone", true)).unwrap();
    tx.send(generate("d", false)).unwrap();
    drop(tx);
    let mut engine = Order::default();
    let pending = AtomicUsize::new(7);
    assert!(
        serve_commands(
            &mut engine,
            &mut rx,
            &pending,
            &crate::crash::EngineLog::default()
        )
        .is_ok()
    );
    assert_eq!(
        engine.log,
        [
            "admit a",
            "admit b",
            "control traces (between steps)",
            "done a",
            "done b",
            "control toggle",
            "admit c",
            "done c",
            "run lone",
            "admit d",
            "done d",
        ]
    );
    assert_eq!(pending.load(Ordering::SeqCst), 0);
}

type Stream = mpsc::UnboundedReceiver<Result<Delta, BackendError>>;

fn generate(id: &str, logprobs: bool, cancel: CancelToken) -> (Command, Stream) {
    let (out, rx) = mpsc::unbounded_channel();
    let request = GenerateRequest {
        request_id: id.into(),
        logprobs: logprobs.then_some(1),
        cancel,
        ..Default::default()
    };
    (
        Command::Generate {
            request,
            out,
            queued: None,
        },
        rx,
    )
}

fn last_error(rx: &mut Stream) -> Option<BackendError> {
    let mut last = None;
    while let Ok(item) = rx.try_recv() {
        last = item.err();
    }
    last
}

#[test]
fn a_request_cancelled_while_queued_never_starts() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let cancel = CancelToken::new();
    cancel.cancel();
    let (gone, _gone_rx) = generate("gone", false, cancel);
    let (kept, _kept_rx) = generate("kept", false, CancelToken::new());
    tx.send(gone).unwrap();
    tx.send(kept).unwrap();
    drop(tx);
    let mut engine = Order::default();
    let pending = AtomicUsize::new(2);
    assert!(
        serve_commands(
            &mut engine,
            &mut rx,
            &pending,
            &crate::crash::EngineLog::default()
        )
        .is_ok()
    );
    assert_eq!(engine.log, ["admit kept", "done kept"]);
    assert_eq!(pending.load(Ordering::SeqCst), 0);
}

#[test]
fn a_panic_in_a_step_fails_every_request_and_kills_the_engine() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let (a, mut a_rx) = generate("a", false, CancelToken::new());
    let (b, mut b_rx) = generate("b", false, CancelToken::new());
    let (lone, mut lone_rx) = generate("lone", true, CancelToken::new());
    tx.send(a).unwrap();
    tx.send(b).unwrap();
    tx.send(lone).unwrap();
    drop(tx);
    let mut engine = Order {
        panic_in_step: true,
        ..Default::default()
    };
    let pending = AtomicUsize::new(3);
    let Err((err, queue)) = serve_commands(
        &mut engine,
        &mut rx,
        &pending,
        &crate::crash::EngineLog::default(),
    ) else {
        panic!("the panic must stop the loop");
    };
    for command in queue {
        refuse(command, &pending, &err);
    }
    refuse_all(&mut rx, &pending, &err);
    assert_eq!(pending.load(Ordering::SeqCst), 0);
    assert_eq!(engine.log, ["admit a", "admit b"]);
    // `a` was in the step (its sink dropped while unwinding), `b` was held,
    // `lone` was waiting: each stream ends with the error.
    for rx in [&mut a_rx, &mut b_rx, &mut lone_rx] {
        let err = last_error(rx).expect("an error");
        assert!(
            matches!(&err, BackendError::Unavailable(m) if m.starts_with("engine_dead")),
            "{err:?}"
        );
    }
}

#[test]
fn the_checkpoint_family_picks_the_chat_shape() {
    use tachyon_core::architecture::Architecture;
    use tachyon_model::family;
    assert_eq!(
        family::of(Architecture::Qwen4).template,
        TemplateFamily::Qwen
    );
    assert_eq!(
        family::of(Architecture::Zaya).template,
        TemplateFamily::Zaya
    );
    let template = family::of(Architecture::Qwen35).template;
    assert_eq!(template, TemplateFamily::Qwen35);

    let chat = GenerateRequest {
        messages: vec![Message::new(Role::User, "Hi")],
        ..Default::default()
    };
    // The default shape is Qwen4's: a reasoning-effort line, an open block.
    let default = engine(None).render(&chat).unwrap();
    assert!(default.contains("Reasoning effort is set to"), "{default}");
    assert!(TemplateFamily::Qwen.thinks_by_default() && !template.thinks_by_default());

    // Qwen3.5 closes the reasoning block unless the request opens it.
    let qwen35 = engine(None).with_chat_family(template, Vec::new());
    assert_eq!(
        qwen35.render(&chat).unwrap(),
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    let thinking = GenerateRequest {
        thinking: Some(Thinking {
            enabled: true,
            effort: None,
            budget_tokens: None,
        }),
        ..chat
    };
    assert!(
        qwen35
            .render(&thinking)
            .unwrap()
            .ends_with("<|im_start|>assistant\n<think>\n")
    );
}
