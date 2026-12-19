//! [`DecodeGraph`] over the Muse Glimmer model (`tachyon_model::muse_glimmer`).
//!
//! Plain autoregressive decoding with host logits, or with the token picked
//! on the device (argmax or a [`DeviceSampler`] draw) one step ahead: the
//! step that consumes a token is submitted before the token is read, so the
//! CPU builds step t+1 while the GPU runs step t.
//!
//! Prefix reuse keeps the longest common prefix of the cached tokens and the
//! new prompt and truncates the cache to it. The sliding layers keep only a
//! bounded ring, so a truncation deeper than the ring allows restarts the
//! cache instead.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tachyon_core::{DType, Error};
use tachyon_mlx::MlxArray;
use tachyon_model::muse_glimmer::cache::{Cache, PREFILL_ROWS};
use tachyon_model::muse_glimmer::config::GlimmerConfig;
use tachyon_model::muse_glimmer::model::{Model, Precision};

use tachyon_model::qwen4::{Dflash, DflashLoad};

use crate::glimmer_dflash::GlimmerRounds;
use crate::sample::{DeviceSampler, SampleParams};
use crate::spec_sample::drafting_supported;
use crate::worker::DecodeGraph;

/// A step submitted ahead of the caller asking for it.
struct Ahead {
    /// The token the step consumed.
    input: u32,
    /// The step's next token on the device.
    output: MlxArray,
}

/// Speculative rounds and the emitted tokens of the last round the caller
/// has not passed back yet.
struct Rounds {
    spec: GlimmerRounds,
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
    fn new(spec: GlimmerRounds) -> Self {
        Self {
            spec,
            queue: VecDeque::new(),
            expect: None,
            held: 0,
            ahead: 0,
        }
    }

    fn clear(&mut self) {
        self.queue.clear();
        self.expect = None;
        self.held = 0;
        self.ahead = 0;
    }
}

pub struct GlimmerGraph {
    model: Model,
    cache: Cache,
    /// Tokens the cache holds, in order.
    tokens: Vec<u32>,
    cancel: Option<Arc<AtomicBool>>,
    /// Prefix tokens reused by the last prefill (for logs and tests).
    pub last_reused: usize,
    /// The cache holds one more position than `tokens` while set.
    ahead: Option<Ahead>,
    lookahead: bool,
    /// Prefill chunk in tokens; halved after a command-buffer timeout.
    chunk: usize,
    /// The request's device sampler; `None` picks by argmax.
    sampler: Option<DeviceSampler>,
    rounds: Option<Rounds>,
}

impl GlimmerGraph {
    /// Loads the model; `TACHYON_DFLASH` names a DFlash 2 drafter directory to
    /// draft with (else `TACHYON_DFLASH_COPY` alone drafts by the copy
    /// lookup), and nothing set decodes plainly.
    pub fn load(path: &Path) -> Result<Self, Error> {
        Self::load_with(path, Precision::default())
    }

    pub fn load_with(path: &Path, precision: Precision) -> Result<Self, Error> {
        let mut graph = Self::with_model(Model::load_with(path, precision)?)?;
        let dir = std::env::var_os("TACHYON_DFLASH").filter(|v| !v.is_empty());
        match dir {
            Some(dir) => graph.enable_dflash(Path::new(&dir))?,
            None => {
                graph.enable_copy();
            }
        }
        Ok(graph)
    }

    /// Draft with the DFlash 2 drafter in `dir` from the next prefill on.
    pub fn enable_dflash(&mut self, dir: &Path) -> Result<(), Error> {
        let draft = Dflash::load_with(dir, self.model.config(), &DflashLoad::from_env())?;
        let spec = GlimmerRounds::from_env(Some(draft))
            .ok_or_else(|| Error::InvalidConfig("no drafter rounds".into()))?;
        self.set_rounds(Some(spec));
        Ok(())
    }

    /// Draft by the copy lookup alone (`TACHYON_DFLASH_COPY`, no drafter).
    /// `false` when the variable is not set.
    pub fn enable_copy(&mut self) -> bool {
        match GlimmerRounds::from_env(None) {
            Some(spec) => {
                self.set_rounds(Some(spec));
                true
            }
            None => false,
        }
    }

    /// Draft with `spec` (or stop drafting) from the next prefill on.
    pub fn set_rounds(&mut self, spec: Option<GlimmerRounds>) {
        let _ = self.settle();
        self.rounds = spec.map(Rounds::new);
        self.lookahead = self.rounds.is_none();
    }

    /// Stop drafting and hand the drafter back.
    pub fn take_rounds(&mut self) -> Option<GlimmerRounds> {
        let _ = self.settle();
        self.lookahead = true;
        self.rounds.take().map(|r| r.spec)
    }

    pub fn drafting(&self) -> bool {
        self.rounds.is_some()
    }

    /// Acceptance statistics of the active rounds.
    pub fn rounds(&self) -> Option<&GlimmerRounds> {
        self.rounds.as_ref().map(|r| &r.spec)
    }

    pub fn with_model(model: Model) -> Result<Self, Error> {
        // MLX keeps freed buffers up to this cap; a long prefill otherwise
        // leaves several GB of them behind (documented default: 1024 MB).
        let cache_mb = std::env::var("TACHYON_CACHE_LIMIT_MB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(1024);
        tachyon_mlx::memory_set_cache_limit(cache_mb << 20);
        let cache = model.new_cache();
        let mut graph = Self {
            model,
            cache,
            tokens: Vec::new(),
            cancel: None,
            last_reused: 0,
            ahead: None,
            lookahead: true,
            chunk: PREFILL_ROWS,
            sampler: None,
            rounds: None,
        };
        // Pay the Metal JIT at load, not on the first request.
        let bos = graph.model.config().bos;
        graph.prefill_token(&[bos, 1, 2, 3])?;
        graph.reset();
        Ok(graph)
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    pub fn config(&self) -> &GlimmerConfig {
        self.model.config()
    }

    pub fn cache(&self) -> &Cache {
        &self.cache
    }

    pub fn cache_mut(&mut self) -> &mut Cache {
        &mut self.cache
    }

    pub fn reset(&mut self) {
        self.ahead = None;
        if let Some(r) = &mut self.rounds {
            r.spec.stop();
            r.clear();
        }
        self.cache = self.model.new_cache();
        self.tokens.clear();
    }

    /// Tokens the cache holds.
    pub fn cached_len(&self) -> usize {
        self.tokens.len()
    }

    pub fn eos_token_ids(&self) -> &[u32] {
        &self.model.config().eos
    }

    /// Prefill `tokens` (reusing a cached prefix when possible) and return the
    /// last row's logits `[1, vocab]` on the device.
    fn prefill_logits(&mut self, tokens: &[u32], draft: bool) -> Result<MlxArray, Error> {
        if tokens.is_empty() {
            return Err(Error::InvalidConfig("glimmer prefill: empty prompt".into()));
        }
        self.settle()?;
        // At least the last token runs, to produce its logits.
        let common = self
            .tokens
            .iter()
            .zip(&tokens[..tokens.len() - 1])
            .take_while(|(a, b)| a == b)
            .count();
        if common == 0 || (common < self.tokens.len() && !self.cache.can_truncate(common)) {
            self.reset();
        } else if common < self.tokens.len() {
            self.cache.truncate(common)?;
            self.tokens.truncate(common);
        }
        self.last_reused = self.tokens.len();
        let draft = draft && self.rounds.is_some();
        if draft && let Some(r) = &mut self.rounds {
            r.spec.start_prefill(tokens, self.tokens.len());
        }
        let rest = &tokens[self.tokens.len()..];
        self.cache.reserve(tokens.len() + 4096);
        let count = rest.chunks(self.chunk).count();
        let mut logits = None;
        for (i, chunk) in rest.chunks(self.chunk).enumerate() {
            let cancelled = i > 0
                && self
                    .cancel
                    .as_ref()
                    .is_some_and(|f| f.load(Ordering::Relaxed));
            if cancelled {
                // Half a prompt is not a state to decode from.
                self.reset();
                return Err(Error::Cancelled);
            }
            let mut live = Vec::new();
            if draft && let Some(r) = &mut self.rounds {
                let last = i + 1 == count;
                let row = r
                    .spec
                    .prefill_piece(&self.model, &mut self.cache, chunk, last)?;
                live.extend(r.spec.context_arrays());
                if let Some(row) = row {
                    let vocab = self.model.config().vocab as i64;
                    let row = row.reshape(&[1, vocab])?;
                    live.push(row.try_clone()?);
                    logits = Some(row);
                }
            } else if i + 1 == count {
                let last = self.model.forward_last(chunk, &mut self.cache)?;
                live.push(last.try_clone()?);
                logits = Some(last);
            } else {
                self.model.extend(chunk, &mut self.cache)?;
            }
            live.extend(self.cache.arrays());
            let evaluated = tachyon_mlx::eval(&live);
            if let Err(e) = evaluated {
                self.reset();
                return Err(e);
            }
            self.tokens.extend_from_slice(chunk);
        }
        logits.ok_or_else(|| Error::InvalidConfig("glimmer prefill: nothing to run".into()))
    }

    /// Drop a step submitted ahead: the cache goes back to `tokens`.
    fn settle(&mut self) -> Result<(), Error> {
        if self.ahead.take().is_some() {
            self.cache.truncate(self.tokens.len())?;
        }
        if let Some(r) = &mut self.rounds {
            let keep = (r.held - r.ahead).max(1);
            let settled = r.spec.settle(&mut self.cache, keep);
            r.clear();
            settled?;
        }
        Ok(())
    }

    /// The device sampler of a drafted sampled request that leaves its rounds.
    fn leave_rounds(&mut self) -> Result<(), Error> {
        let sampler = self.rounds.as_mut().and_then(|r| r.spec.take_sampler());
        self.settle()?;
        if let Some(s) = sampler {
            self.sampler = Some(s.into_device()?);
        }
        Ok(())
    }

    /// One token from the rounds for `token`, the caller's next input: a
    /// queued token of the last round, or a new round. `None` when drafting is
    /// off or the caller left the drafted text (drafting then stops until the
    /// next prefill).
    fn step_rounds(&mut self, token: u32) -> Result<Option<u32>, Error> {
        let Some(rounds) = &mut self.rounds else {
            return Ok(None);
        };
        let Some(expect) = rounds.expect else {
            return Ok(None);
        };
        if expect != token {
            self.leave_rounds()?;
            return Ok(None);
        }
        self.tokens.push(token);
        if let Some(out) = rounds.queue.pop_front() {
            rounds.ahead -= 1;
            rounds.expect = Some(out);
            return Ok(Some(out));
        }
        let emitted = rounds.spec.round(&self.model, &mut self.cache, token)?;
        rounds.held = emitted.len();
        rounds.ahead = emitted.len() - 1;
        rounds.queue = emitted[1..].iter().copied().collect();
        rounds.expect = Some(emitted[0]);
        Ok(Some(emitted[0]))
    }

    /// Prefill with the rounds armed, for a greedy request or one sampled
    /// with `params`; the first token.
    fn prefill_drafted(
        &mut self,
        tokens: &[u32],
        params: Option<&SampleParams>,
    ) -> Result<u32, Error> {
        let logits = self.prefill_logits(tokens, true)?;
        let vocab = self.model.config().vocab as i64;
        let logits = logits.reshape(&[1, 1, vocab])?;
        let rounds = self.rounds.as_mut().expect("rounds enabled");
        let first = rounds.spec.finish_prefill(&logits, params)?;
        rounds.expect = Some(first);
        Ok(first)
    }

    /// Consume `token`, pick the next one on the device and read it. With
    /// `more`, the step consuming the pick is submitted before the read.
    fn step_token(&mut self, token: u32, more: bool) -> Result<u32, Error> {
        if self.tokens.is_empty() {
            return Err(Error::InvalidConfig("glimmer decode before prefill".into()));
        }
        if let Some(out) = self.step_rounds(token)? {
            return Ok(out);
        }
        if let Some(ahead) = self.ahead.take_if(|a| a.input == token) {
            self.tokens.push(token);
            return self.read_token(ahead.output, more);
        }
        let logits = self.step_logits(token)?;
        let idx = self.select(&logits)?;
        self.read_token(idx, more)
    }

    fn select(&mut self, logits: &MlxArray) -> Result<MlxArray, Error> {
        match &mut self.sampler {
            Some(s) => s.draw(logits),
            None => logits.argmax(),
        }
    }

    /// The value of the device token `idx`; with lookahead and `more`, the
    /// step consuming it goes to the GPU first.
    fn read_token(&mut self, idx: MlxArray, more: bool) -> Result<u32, Error> {
        if self.lookahead && more {
            tachyon_mlx::async_eval(&[&idx])?;
            let before = self.cache.len();
            let ids = idx.astype(DType::I32)?.reshape(&[1])?;
            let submitted = self
                .model
                .forward_last_ids(&ids, &mut self.cache)
                .and_then(|logits| self.select(&logits))
                .and_then(|out| {
                    tachyon_mlx::async_eval(&[&out])?;
                    Ok(out)
                });
            let token = idx.astype(DType::I32)?.item_i32()? as u32;
            match submitted {
                Ok(output) => {
                    self.ahead = Some(Ahead {
                        input: token,
                        output,
                    })
                }
                Err(_) => {
                    let _ = self.cache.truncate(before);
                }
            }
            return Ok(self.record(token));
        }
        let token = idx.astype(DType::I32)?.item_i32()? as u32;
        Ok(self.record(token))
    }

    fn record(&mut self, token: u32) -> u32 {
        if let Some(s) = &mut self.sampler {
            s.record(token);
        }
        token
    }

    fn step_logits(&mut self, token: u32) -> Result<MlxArray, Error> {
        if self.tokens.is_empty() {
            return Err(Error::InvalidConfig("glimmer decode before prefill".into()));
        }
        self.settle()?;
        let logits = self.model.forward_last(&[token], &mut self.cache)?;
        self.tokens.push(token);
        Ok(logits)
    }

    fn host(logits: &MlxArray) -> Result<Vec<f32>, Error> {
        logits.astype(DType::F32)?.to_vec_f32()
    }
}

impl DecodeGraph for GlimmerGraph {
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Error> {
        let logits = self.prefill_logits(tokens, false)?;
        Self::host(&logits)
    }

    fn prefill_token(&mut self, tokens: &[u32]) -> Result<u32, Error> {
        self.sampler = None;
        if self.rounds.is_some() {
            return self.prefill_drafted(tokens, None);
        }
        let logits = self.prefill_logits(tokens, false)?;
        let idx = self.select(&logits)?;
        self.read_token(idx, true)
    }

    fn drafts(&self) -> bool {
        self.rounds.is_some()
    }

    fn device_sampling_supported(&self) -> bool {
        true
    }

    fn prefill_token_sampled(
        &mut self,
        tokens: &[u32],
        params: &SampleParams,
    ) -> Result<u32, Error> {
        self.sampler = None;
        if self.rounds.is_some() && drafting_supported(params) {
            return self.prefill_drafted(tokens, Some(params));
        }
        let sampler = DeviceSampler::new(*params)?;
        let logits = self.prefill_logits(tokens, false)?;
        self.sampler = Some(sampler);
        let idx = self.select(&logits)?;
        self.read_token(idx, true)
    }

    fn set_sampling_penalties(&mut self, presence: f32, frequency: f32) -> Result<(), Error> {
        if let Some(r) = &mut self.rounds
            && r.spec.set_penalties(presence, frequency)
        {
            return Ok(());
        }
        let in_flight = self.ahead.as_ref().map(|a| &a.output);
        match self.sampler.as_mut() {
            Some(s) => s.set_penalties(presence, frequency, in_flight),
            None => Err(Error::InvalidConfig("no device sampler is active".into())),
        }
    }

    fn set_cancel(&mut self, flag: Option<Arc<AtomicBool>>) {
        self.cancel = flag;
    }

    fn shrink_prefill_chunk(&mut self) -> bool {
        if self.chunk > 1 {
            self.chunk = self.chunk.div_ceil(2);
            true
        } else {
            false
        }
    }

    fn discard_prefill_state(&mut self) {
        self.reset();
    }

    fn prefill_chunk(&self) -> usize {
        self.chunk
    }

    fn restore_prefill_chunk(&mut self) {
        self.chunk = PREFILL_ROWS;
    }

    fn decode(&mut self, token: u32) -> Result<Vec<f32>, Error> {
        let logits = self.step_logits(token)?;
        Self::host(&logits)
    }

    fn preview_supported(&self) -> bool {
        true
    }

    fn preview(
        &mut self,
        first: u32,
        next: &mut dyn FnMut(&[f32]) -> Option<u32>,
    ) -> Result<(), Error> {
        self.settle()?;
        let len = self.tokens.len();
        let result = crate::worker::preview_steps(self, first, next);
        self.ahead = None;
        if self.cache.can_truncate(len) {
            self.cache.truncate(len)?;
            self.tokens.truncate(len);
        } else {
            self.reset();
        }
        result
    }

    fn decode_token(&mut self, token: u32) -> Result<u32, Error> {
        self.step_token(token, true)
    }

    fn decode_token_last(&mut self, token: u32) -> Result<u32, Error> {
        self.step_token(token, false)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use tachyon_model::muse_glimmer::model::WeightSource;
    use tachyon_model::muse_glimmer::weights::Q4Affine;

    use super::*;

    struct Tiny {
        cfg: GlimmerConfig,
        mats: HashMap<String, Q4Affine>,
        vecs: HashMap<String, Vec<f32>>,
    }

    impl WeightSource for Tiny {
        fn config(&self) -> &GlimmerConfig {
            &self.cfg
        }
        fn matrix(&self, name: &str) -> Result<Q4Affine, Error> {
            Ok(self.mats[name].clone())
        }
        fn vector(&self, name: &str) -> Result<Vec<f32>, Error> {
            Ok(self.vecs[name].clone())
        }
    }

    fn tiny() -> Tiny {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let cfg = GlimmerConfig {
            vocab: 96,
            hidden: 128,
            intermediate: 256,
            layers: 4,
            heads: 4,
            kv_heads: 2,
            head_dim: 64,
            rms_eps: 1e-5,
            post_norm_eps: 1e-8,
            rope_theta: 10000.0,
            sliding_window: 8,
            full_attention: vec![false, false, false, true],
            logit_scale: 0.25,
            logit_softcap: 20.0,
            max_positions: 4096,
            bos: 1,
            eos: vec![2],
        };
        let mut matrix = |rows: usize, cols: usize| {
            let groups = rows * cols / 32;
            let scales: Vec<f32> = (0..groups)
                .map(|_| (0.5 + (next() >> 40) as f32 / (1u64 << 24) as f32) / 16.0)
                .collect();
            Q4Affine {
                rows,
                cols,
                codes: (0..rows * cols / 8).map(|_| next() as u32).collect(),
                biases: scales.iter().map(|s| -7.5 * s).collect(),
                scales,
            }
        };
        let (d, f, hd) = (cfg.hidden, cfg.intermediate, cfg.head_dim);
        let mut mats = HashMap::new();
        let mut vecs = HashMap::new();
        mats.insert("token_embd.weight".to_string(), matrix(cfg.vocab, d));
        mats.insert("output.weight".to_string(), matrix(cfg.vocab, d));
        vecs.insert("output_norm.weight".to_string(), vec![1.0; d]);
        for i in 0..cfg.layers {
            for (n, r, c) in [
                ("attn_q", cfg.heads * hd, d),
                ("attn_k", cfg.kv_heads * hd, d),
                ("attn_v", cfg.kv_heads * hd, d),
                ("attn_gate", cfg.heads * hd, d),
                ("attn_output", d, cfg.heads * hd),
                ("ffn_gate", f, d),
                ("ffn_up", f, d),
                ("ffn_down", d, f),
            ] {
                mats.insert(format!("blk.{i}.{n}.weight"), matrix(r, c));
            }
            for n in [
                "attn_norm",
                "post_attention_norm",
                "ffn_norm",
                "post_ffw_norm",
            ] {
                vecs.insert(format!("blk.{i}.{n}.weight"), vec![1.0; d]);
            }
            vecs.insert(format!("blk.{i}.attn_q_norm.weight"), vec![3.87; hd]);
            vecs.insert(format!("blk.{i}.attn_k_norm.weight"), vec![1.0; hd]);
        }
        Tiny { cfg, mats, vecs }
    }

    fn graph() -> GlimmerGraph {
        let model = Model::from_source(&tiny(), Precision::uniform(DType::F32)).unwrap();
        GlimmerGraph::with_model(model).unwrap()
    }

    fn prompt(n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| 3 + (i * 7) % 90).collect()
    }

    fn greedy(g: &mut GlimmerGraph, prompt: &[u32], n: usize, last_plain: bool) -> Vec<u32> {
        let mut out = vec![g.prefill_token(prompt).unwrap()];
        for i in 0..n {
            let t = *out.last().unwrap();
            out.push(
                if last_plain && i + 1 == n {
                    g.decode_token_last(t)
                } else {
                    g.decode_token(t)
                }
                .unwrap(),
            );
        }
        out
    }

    #[test]
    fn lookahead_matches_step_by_step() {
        let mut g = graph();
        let p = prompt(40);
        g.lookahead = false;
        g.reset();
        let plain = greedy(&mut g, &p, 30, true);
        g.lookahead = true;
        g.reset();
        let ahead = greedy(&mut g, &p, 30, true);
        assert_eq!(plain, ahead);
        // A new turn after the ahead step: same logits as a cold prefill.
        let mut next = p.clone();
        next.extend(&ahead[..5]);
        next.extend([9, 8, 7]);
        let warm = g.prefill(&next).unwrap();
        assert_eq!(g.last_reused, p.len() + 5);
        g.reset();
        let cold = g.prefill(&next).unwrap();
        let d = warm
            .iter()
            .zip(&cold)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(d < 1e-3, "{d}");
    }

    #[test]
    fn prefill_chunk_size_does_not_change_tokens() {
        let mut g = graph();
        let p = prompt(300);
        let whole = greedy(&mut g, &p, 20, true);
        for chunk in [1usize, 7, 64, 299] {
            g.reset();
            while g.prefill_chunk() > chunk {
                g.shrink_prefill_chunk();
            }
            g.chunk = chunk;
            assert_eq!(greedy(&mut g, &p, 20, true), whole, "chunk {chunk}");
        }
        g.restore_prefill_chunk();
        assert_eq!(g.prefill_chunk(), PREFILL_ROWS);
    }

    #[test]
    fn prefix_reuse_after_divergence_is_exact() {
        let mut g = graph();
        let a = prompt(60);
        greedy(&mut g, &a, 12, false);
        let mut b = a.clone();
        b.extend([5, 6, 7, 8]);
        let warm = g.prefill(&b).unwrap();
        assert_eq!(g.last_reused, a.len());
        g.reset();
        let cold = g.prefill(&b).unwrap();
        let d = warm
            .iter()
            .zip(&cold)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max);
        assert!(d < 1e-3, "{d}");
    }

    #[test]
    fn cancelled_prefill_leaves_a_consistent_graph() {
        let mut g = graph();
        let p = prompt(40);
        let want = g.prefill_token(&p).unwrap();
        g.reset();
        g.chunk = 8;
        let flag = Arc::new(AtomicBool::new(true));
        g.set_cancel(Some(Arc::clone(&flag)));
        let out = g.prefill_token(&p);
        assert!(matches!(out, Err(Error::Cancelled)), "{out:?}");
        assert_eq!(g.cached_len(), 0);
        assert!(matches!(g.decode_token(1), Err(Error::InvalidConfig(_))));
        g.set_cancel(None);
        assert_eq!(g.prefill_token(&p).unwrap(), want);
    }

    #[test]
    fn preview_leaves_the_cache_where_it_was() {
        let mut g = graph();
        let p = prompt(30);
        g.prefill(&p).unwrap();
        let mut rows = Vec::new();
        g.preview(11, &mut |row| {
            rows.push(row.to_vec());
            (rows.len() < 3).then_some(12)
        })
        .unwrap();
        assert_eq!(g.cached_len(), p.len());
        assert_eq!(g.decode(11).unwrap(), rows[0]);
    }

    /// Opt-in checks on the real checkpoint: `TACHYON_RUN_GLIMMER=1`,
    /// `TACHYON_GLIMMER_DIR` (the GGUF or its directory, with `tokenizer.json`
    /// beside it) and optionally `TACHYON_GLIMMER_REF` (a directory with the
    /// `ref_short.json` and `ref_long.json` that llama.cpp produced).
    /// One model process at a time:
    /// `cargo test -p tachyon-engine --release --lib real_ -- --ignored
    /// --test-threads=1 --nocapture`
    #[test]
    #[ignore]
    fn real_greedy_text_and_speed() {
        if std::env::var_os("TACHYON_RUN_GLIMMER").is_none() {
            eprintln!("skipped: TACHYON_RUN_GLIMMER is not set");
            return;
        }
        let path = std::path::PathBuf::from(std::env::var_os("TACHYON_GLIMMER_DIR").unwrap());
        let dir = if path.is_dir() {
            path.clone()
        } else {
            path.parent().unwrap().to_path_buf()
        };
        let tok =
            tachyon_model::tokenizer::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        let t = std::time::Instant::now();
        let mut g = GlimmerGraph::load(&path).unwrap();
        let mem = tachyon_mlx::memory();
        eprintln!(
            "loaded in {:.1}s, active {:.2} GB, peak {:.2} GB",
            t.elapsed().as_secs_f64(),
            mem.active as f64 / 1e9,
            mem.peak as f64 / 1e9
        );
        let mut prompt = tok.encode("The three largest cities in France are Paris, Marseille and");
        prompt.insert(0, g.config().bos);
        let mut out = vec![g.prefill_token(&prompt).unwrap()];
        for i in 0..47 {
            let last = *out.last().unwrap();
            out.push(
                if i == 46 {
                    g.decode_token_last(last)
                } else {
                    g.decode_token(last)
                }
                .unwrap(),
            );
        }
        eprintln!(
            "text: The three largest cities in France are Paris, Marseille and{}",
            tok.decode(&out)
        );

        let Some(refs) = std::env::var_os("TACHYON_GLIMMER_REF").map(std::path::PathBuf::from)
        else {
            return;
        };
        for name in ["short", "long"] {
            let v: serde_json::Value = serde_json::from_slice(
                &std::fs::read(refs.join(format!("ref_{name}.json"))).unwrap(),
            )
            .unwrap();
            let ids = |x: &serde_json::Value| -> Vec<u32> {
                x.as_array()
                    .unwrap()
                    .iter()
                    .map(|t| t.as_u64().unwrap() as u32)
                    .collect()
            };
            let (prompt, want) = (ids(&v["prompt"]), ids(&v["tokens"]));
            g.reset();
            let t = std::time::Instant::now();
            let mut got = vec![g.prefill_token(&prompt).unwrap()];
            let prefill = t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            for i in 0..want.len() - 1 {
                let last = *got.last().unwrap();
                got.push(
                    if i + 2 == want.len() {
                        g.decode_token_last(last)
                    } else {
                        g.decode_token(last)
                    }
                    .unwrap(),
                );
            }
            let decode = t.elapsed().as_secs_f64();
            let same = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
            eprintln!(
                "[{name}] prompt {} tokens: prefill {:.1} tok/s, decode {:.1} tok/s; first {same}/{} greedy tokens equal llama.cpp",
                prompt.len(),
                prompt.len() as f64 / prefill,
                (want.len() - 1) as f64 / decode,
                want.len()
            );
            if same < want.len() {
                eprintln!(
                    "  ours {:?}\n  theirs {:?}",
                    &got[same..(same + 5).min(got.len())],
                    &want[same..(same + 5).min(want.len())]
                );
            }
            eprintln!("  peak {:.2} GB", tachyon_mlx::memory().peak as f64 / 1e9);
        }
    }
}
