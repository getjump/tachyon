//! [`DecodeGraph`] over the ZAYA model (`tachyon_model::zaya`).
//!
//! Plain autoregressive decoding with host logits, or with the token picked
//! on the device (argmax or a [`DeviceSampler`] draw) one step ahead: the
//! step that consumes a token is submitted before the token is read, so the
//! CPU builds step t+1 while the GPU runs step t.
//!
//! Prefix reuse keeps two points: the whole cache (prompt + generated
//! tokens) and the end of the last prompt (a [`CacheMark`]). A prompt that
//! extends the first prefills only its tail; one that extends only the last
//! prompt (a chat turn whose re-rendered assistant reply differs from the
//! sampled tokens) rolls back to the mark first. Anything else restarts the
//! cache: the CCA conv state of an arbitrary earlier position is not kept.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tachyon_core::{DType, Error};
use tachyon_mlx::MlxArray;
use tachyon_model::zaya::{Cache, CacheMark, Model, ZayaLoad};

use crate::sample::{DeviceSampler, SampleParams};
use crate::worker::DecodeGraph;

/// A step submitted ahead of the caller asking for it.
struct Ahead {
    /// The cache before the step; rolled back to if the caller asks for
    /// anything else.
    before: CacheMark,
    /// The token the step consumed.
    input: u32,
    /// The step's next token on the device.
    output: MlxArray,
}

/// Prefill chunk: bounds the attention scores and the graph size.
const PREFILL_CHUNK: usize = 1024;

pub struct ZayaGraph {
    model: Model,
    cache: Cache,
    /// Tokens the cache holds, in order.
    tokens: Vec<u32>,
    /// The cache right after the last prefill (`len` = that prompt's length).
    prompt_mark: Option<CacheMark>,
    cancel: Option<Arc<AtomicBool>>,
    /// Prefix tokens reused by the last prefill (for logs and tests).
    pub last_reused: usize,
    ahead: Option<Ahead>,
    lookahead: bool,
    /// Prefill chunk in tokens; halved after a command-buffer timeout.
    chunk: usize,
    /// The request's device sampler; `None` picks by argmax.
    sampler: Option<DeviceSampler>,
}

impl ZayaGraph {
    pub fn load(dir: impl AsRef<Path>, opts: &ZayaLoad) -> Result<Self, Error> {
        let model = Model::load(dir.as_ref(), opts)?;
        let cache = model.new_cache();
        let mut graph = Self {
            model,
            cache,
            tokens: Vec::new(),
            prompt_mark: None,
            cancel: None,
            last_reused: 0,
            ahead: None,
            lookahead: true,
            chunk: PREFILL_CHUNK,
            sampler: None,
        };
        // Pay the Metal JIT at load, not on the first request.
        graph.prefill_token(&[graph.model.cfg.bos_token_id, 1, 2, 3])?;
        graph.reset();
        Ok(graph)
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    pub fn reset(&mut self) {
        self.ahead = None;
        self.cache = self.model.new_cache();
        self.tokens.clear();
        self.prompt_mark = None;
    }

    /// Tokens the cache holds.
    pub fn cached_len(&self) -> usize {
        self.tokens.len()
    }

    pub fn eos_token_ids(&self) -> &[u32] {
        &self.model.cfg.eos_token_ids
    }

    /// Prefill `tokens` (reusing a cached prefix when possible) and return the
    /// last row's logits `[1, vocab]` on the device.
    fn prefill_logits(&mut self, tokens: &[u32]) -> Result<MlxArray, Error> {
        if tokens.is_empty() {
            return Err(Error::InvalidConfig("zaya prefill: empty prompt".into()));
        }
        let extends = |held: &[u32]| {
            !held.is_empty() && held.len() < tokens.len() && tokens.starts_with(held)
        };
        self.settle();
        let mark = self.prompt_mark.take();
        if !extends(&self.tokens) {
            match mark.filter(|m| m.len <= self.tokens.len() && extends(&self.tokens[..m.len])) {
                Some(mark) => {
                    self.tokens.truncate(mark.len);
                    self.cache.rollback(mark);
                }
                None => self.reset(),
            }
        }
        self.last_reused = self.tokens.len();
        let rest = &tokens[self.tokens.len()..];
        self.cache.reserve(tokens.len() + 4096);
        let mut logits = None;
        for (i, chunk) in rest.chunks(self.chunk).enumerate() {
            let cancelled = i > 0
                && self
                    .cancel
                    .as_ref()
                    .is_some_and(|f| f.load(Ordering::Relaxed));
            if cancelled {
                // Half a prompt is not a state to decode from: drop it with
                // everything else, as `ModelGraph::abort_prefill` does for a
                // cancelled chunked prefill.
                self.reset();
                return Err(Error::Cancelled);
            }
            let last = self.model.forward_last(&mut self.cache, chunk)?;
            let mut live = self.cache.arrays();
            live.push(&last);
            let live: Vec<MlxArray> = live
                .into_iter()
                .map(MlxArray::try_clone)
                .collect::<Result<_, _>>()?;
            tachyon_mlx::eval(&live)?;
            self.tokens.extend_from_slice(chunk);
            logits = Some(last);
        }
        let logits =
            logits.ok_or_else(|| Error::InvalidConfig("zaya prefill: nothing to run".into()))?;
        self.prompt_mark = Some(self.cache.mark()?);
        Ok(logits)
    }

    /// Drop a step submitted ahead: the cache goes back to `tokens`.
    fn settle(&mut self) {
        if let Some(ahead) = self.ahead.take() {
            self.cache.rollback(ahead.before);
        }
    }

    /// Consume `token`, pick the next one on the device and read it. With
    /// `more`, the step consuming the pick is submitted before the read.
    fn step_token(&mut self, token: u32, more: bool) -> Result<u32, Error> {
        if self.tokens.is_empty() {
            return Err(Error::InvalidConfig("zaya decode before prefill".into()));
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
            let before = self.cache.mark()?;
            let submitted = self
                .model
                .forward_last_ids(&mut self.cache, &idx)
                .and_then(|logits| self.select(&logits))
                .and_then(|out| {
                    tachyon_mlx::async_eval(&[&out])?;
                    Ok(out)
                });
            let token = idx.item_i32()? as u32;
            match submitted {
                Ok(output) => {
                    self.ahead = Some(Ahead {
                        before,
                        input: token,
                        output,
                    })
                }
                Err(_) => self.cache.rollback(before),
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
            return Err(Error::InvalidConfig("zaya decode before prefill".into()));
        }
        self.settle();
        let logits = self.model.forward_last(&mut self.cache, &[token])?;
        self.tokens.push(token);
        Ok(logits)
    }

    fn host(logits: &MlxArray) -> Result<Vec<f32>, Error> {
        logits.astype(DType::F32)?.to_vec_f32()
    }
}

impl DecodeGraph for ZayaGraph {
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Error> {
        let logits = self.prefill_logits(tokens)?;
        Self::host(&logits)
    }

    fn prefill_token(&mut self, tokens: &[u32]) -> Result<u32, Error> {
        self.sampler = None;
        let logits = self.prefill_logits(tokens)?;
        let idx = self.select(&logits)?;
        self.read_token(idx, true)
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
        let sampler = DeviceSampler::new(*params)?;
        let logits = self.prefill_logits(tokens)?;
        self.sampler = Some(sampler);
        let idx = self.select(&logits)?;
        self.read_token(idx, true)
    }

    fn set_sampling_penalties(&mut self, presence: f32, frequency: f32) -> Result<(), Error> {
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
        self.chunk = PREFILL_CHUNK;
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
}

/// Load options from the environment (`TACHYON_ZAYA_BITS`, ...).
pub fn load_options() -> Result<ZayaLoad, Error> {
    ZayaLoad::from_env()
}

/// Opt-in (`TACHYON_RUN_ZAYA=1`; one model process at a time): cache reuse
/// through the extend and rollback paths gives the logits of a cold prefill.
#[cfg(test)]
mod tests {
    use super::*;

    fn dir() -> std::path::PathBuf {
        tachyon_model::zaya::default_dir()
    }

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn rollback_restores_the_prompt_state_exactly() {
        if std::env::var("TACHYON_RUN_ZAYA").map_or(true, |v| v != "1") {
            eprintln!("skipped: set TACHYON_RUN_ZAYA=1");
            return;
        }
        let opts = ZayaLoad::from_env().unwrap();
        let mut g = ZayaGraph::load(dir(), &opts).unwrap();
        // Real text ids keep routing realistic.
        let prompt: Vec<u32> = vec![
            2, 105, 2364, 107, 6974, 496, 9869, 1292, 600, 9928, 106, 107, 105, 4368, 107,
        ];
        let mut alt = prompt.clone();
        alt.extend_from_slice(&[818, 5279, 529, 106, 107, 105, 2364, 107]);

        // A: prompt, then the tail (extend path, no detour).
        g.reset();
        g.prefill(&prompt).unwrap();
        let mut preview = Vec::new();
        g.preview(818, &mut |row| {
            preview.push(row.to_vec());
            (preview.len() < 3).then_some(5279)
        })
        .unwrap();
        assert_eq!(g.cached_len(), prompt.len());
        assert_eq!(preview.len(), 3);
        g.preview(529, &mut |_| None).unwrap();
        assert_eq!(g.decode(818).unwrap(), preview[0]);
        g.reset();
        g.prefill(&prompt).unwrap();
        let a = g.prefill(&alt).unwrap();
        assert_eq!(g.last_reused, prompt.len(), "extend path not taken");

        // B: prompt, six decode steps the next prompt does not contain, then
        // the same tail: rollback to the prompt mark, same chunks as A.
        g.reset();
        let mut next = g.prefill_token(&prompt).unwrap();
        for _ in 0..6 {
            next = g.decode_token(next).unwrap();
        }
        let b = g.prefill(&alt).unwrap();
        assert_eq!(g.last_reused, prompt.len(), "rollback path not taken");

        // C: cold, one pass (different chunking: rounding only).
        g.reset();
        let c = g.prefill(&alt).unwrap();
        let d_rollback = max_diff(&a, &b);
        let d_chunks = max_diff(&a, &c);
        eprintln!(
            "max |dlogit| rollback vs same chunks {d_rollback}, chunked vs one pass {d_chunks:.4}"
        );
        assert_eq!(d_rollback, 0.0, "rollback did not restore the cache state");
        assert_eq!(argmax(&a), argmax(&c), "chunking changed the pick");
    }

    /// Greedy with the step submitted ahead gives the tokens of plain
    /// step-by-step decoding, and a prefill after it (rolling the ahead step
    /// back) gives the same logits. Prints both decode rates.
    #[test]
    fn lookahead_matches_step_by_step() {
        if std::env::var("TACHYON_RUN_ZAYA").map_or(true, |v| v != "1") {
            eprintln!("skipped: set TACHYON_RUN_ZAYA=1");
            return;
        }
        let opts = ZayaLoad::from_env().unwrap();
        let mut g = ZayaGraph::load(dir(), &opts).unwrap();
        let prompt: Vec<u32> = vec![
            2, 105, 2364, 107, 6974, 496, 9869, 1292, 600, 9928, 106, 107, 105, 4368, 107,
        ];
        let n = 96;
        let run = |g: &mut ZayaGraph, lookahead: bool| {
            g.lookahead = lookahead;
            g.reset();
            let mut out = vec![g.prefill_token(&prompt).unwrap()];
            let t = std::time::Instant::now();
            for i in 0..n {
                let tok = *out.last().unwrap();
                out.push(
                    if i + 1 == n {
                        g.decode_token_last(tok)
                    } else {
                        g.decode_token(tok)
                    }
                    .unwrap(),
                );
            }
            let rate = n as f64 / t.elapsed().as_secs_f64();
            // Continue the conversation from a point the ahead step passed.
            let mut next = prompt.clone();
            next.extend_from_slice(&out[..8]);
            next.extend_from_slice(&[106, 107, 105, 2364, 107]);
            let logits = g.prefill(&next).unwrap();
            (out, rate, logits)
        };
        let (plain, plain_rate, plain_logits) = run(&mut g, false);
        let (ahead, ahead_rate, ahead_logits) = run(&mut g, true);
        eprintln!("decode tok/s: step by step {plain_rate:.1}, lookahead {ahead_rate:.1}");
        assert_eq!(plain, ahead, "lookahead changed the greedy tokens");
        assert_eq!(
            max_diff(&plain_logits, &ahead_logits),
            0.0,
            "ahead step leaked into the cache"
        );
    }

    fn argmax(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .unwrap()
            .0
    }

    /// A cancelled prefill leaves no half prompt to decode from: the cache and
    /// the token list are reset as `ModelGraph::abort_prefill` resets them,
    /// and the same prompt prefilled afterwards gives a clean run's token.
    #[test]
    fn cancelled_prefill_leaves_a_consistent_graph() {
        use std::sync::Arc;
        use std::sync::atomic::AtomicBool;

        if std::env::var("TACHYON_RUN_ZAYA").map_or(true, |v| v != "1") {
            eprintln!("skipped: set TACHYON_RUN_ZAYA=1");
            return;
        }
        let opts = ZayaLoad::from_env().unwrap();
        let mut g = ZayaGraph::load(dir(), &opts).unwrap();
        // More than one prefill chunk, so the poll runs mid-way.
        let prompt: Vec<u32> = (0..PREFILL_CHUNK as u32 * 2 + 64)
            .map(|i| 100 + i * 7 % 30_000)
            .collect();
        let want = g.prefill_token(&prompt).unwrap();
        g.reset();
        let flag = Arc::new(AtomicBool::new(true));
        g.set_cancel(Some(Arc::clone(&flag)));
        let out = g.prefill_token(&prompt);
        assert!(matches!(out, Err(Error::Cancelled)), "{out:?}");
        assert_eq!(g.cached_len(), 0, "half a prompt left in the cache");
        assert!(matches!(g.decode_token(1), Err(Error::InvalidConfig(_))));
        g.set_cancel(None);
        assert_eq!(g.prefill_token(&prompt).unwrap(), want);
    }
}
