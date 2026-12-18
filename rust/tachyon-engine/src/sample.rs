//! Device-side token sampling: the next token is drawn on the GPU from the
//! last-row logits, so its id never has to reach the host before the next
//! decode step is submitted (the same lookahead greedy decoding uses).
//!
//! Semantics follow the host sampler in `tachyon-serve` (`sampler.rs`): scale
//! by temperature, keep the `top_k` highest, then drop tokens whose
//! probability is below `min_p` times the best one, then cut at cumulative
//! probability `top_p` (probabilities normalised over the top-k set, not
//! renormalised after min-p), then draw from what is left.
//!
//! Presence and frequency penalties follow the host sampler too: the logits
//! of the tokens this request has drawn so far are lowered by
//! `presence * (count > 0) + frequency * count` before temperature. The counts
//! cover drawn tokens only (not the prompt) and live in a per-request device
//! vector that every penalised draw updates with a scatter, so no token id
//! reaches the host for it.
//!
//! A request that may get penalties later (`history`, the loop guard's
//! escalation) keeps no device counts while both penalties are 0: nothing
//! would evaluate them, so the scatters would pile up into one lazy graph that
//! runs all at once when a penalty arrives. Instead the caller hands over the
//! value of every draw it reads ([`DeviceSampler::record`]) and the counts are
//! built once from those ids when a penalty is set. A sampler that continues
//! a request drawn elsewhere ([`DeviceSampler::continued`]) adds the counts of
//! those earlier tokens to every such build.

#[cfg(feature = "mlx")]
use tachyon_core::{DType, Error};
#[cfg(feature = "mlx")]
use tachyon_mlx::{MlxArray, random_categorical, random_key, random_split, where_scalar};

/// Parameters of a sampled request. `temperature` must be positive; zero
/// temperature is greedy decoding and does not come through here.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SampleParams {
    pub temperature: f32,
    /// 0 disables the cut.
    pub top_k: usize,
    /// 1 (or more) disables the cut.
    pub top_p: f32,
    /// 0 disables the cut.
    pub min_p: f32,
    /// Seed of the request's PRNG key; `None` draws a fresh one.
    pub seed: Option<u64>,
    /// Only logit ids below this are candidates (the tokenizer's vocabulary;
    /// the head may be wider).
    pub vocab: usize,
    /// OpenAI presence penalty: subtracted from the logit of every token
    /// drawn at least once. 0 disables it.
    pub presence_penalty: f32,
    /// OpenAI frequency penalty: subtracted once per earlier draw of the
    /// token. 0 disables it.
    pub frequency_penalty: f32,
    /// Count drawn tokens even while both penalties are 0, so that
    /// [`DeviceSampler::set_penalties`] later applies to the whole history.
    pub history: bool,
}

/// A request's sampling state: parameters plus the PRNG key and the token
/// counts, which advance lazily on the device with every penalised draw.
#[cfg(feature = "mlx")]
pub struct DeviceSampler {
    params: SampleParams,
    key: MlxArray,
    /// Device counts; with `history` they exist only while a penalty is set.
    counts: Option<MlxArray>,
    /// With `history`: the values of the draws the caller has read, in order.
    drawn: Vec<u32>,
    /// Candidate ids per draw (`min(row width, vocab)`), once a draw saw it.
    width: Option<usize>,
    /// Counts of tokens drawn before this sampler took over: `(token, count)`
    /// ([`Self::continued`]). Every build of the device counts starts from
    /// them, so with `history` they survive a rebuild after a penalty-free
    /// stretch.
    seed_counts: Vec<(u32, f32)>,
}

#[cfg(feature = "mlx")]
impl DeviceSampler {
    pub fn new(params: SampleParams) -> Result<Self, Error> {
        if !(params.temperature > 0.0) {
            return Err(Error::InvalidConfig(
                "device sampling needs a positive temperature".into(),
            ));
        }
        let seed = params.seed.unwrap_or_else(fresh_seed);
        Ok(Self {
            params,
            key: random_key(seed)?,
            counts: None,
            drawn: Vec::new(),
            width: None,
            seed_counts: Vec::new(),
        })
    }

    /// A sampler for a request whose earlier tokens were drawn elsewhere
    /// (drafted rounds): `counts` are their `(token, count)`.
    pub fn continued(params: SampleParams, counts: Vec<(u32, f32)>) -> Result<Self, Error> {
        let mut s = Self::new(params)?;
        s.seed_counts = counts;
        Ok(s)
    }

    /// A sampler continuing a preempted request: `drawn` are the device draws
    /// made so far, in order (including a drawn token the caller replaced
    /// with a forced close). The seeded key advances past those draws and the
    /// penalty/history counts start from them; unseeded requests continue
    /// with a fresh key.
    pub fn resumed(params: SampleParams, drawn: &[u32]) -> Result<Self, Error> {
        if !(params.temperature > 0.0) {
            return Err(Error::InvalidConfig(
                "device sampling needs a positive temperature".into(),
            ));
        }
        let seed = params.seed.unwrap_or_else(fresh_seed);
        let mut key = random_key(seed)?;
        for (i, _) in drawn.iter().enumerate() {
            let (next, _sub) = random_split(&key)?;
            key = next;
            if i % 64 == 63 {
                key.eval()?;
            }
        }
        let mut counts: Vec<(u32, f32)> = Vec::new();
        for &t in drawn {
            match counts.iter_mut().find(|(id, _)| *id == t) {
                Some((_, c)) => *c += 1.0,
                None => counts.push((t, 1.0)),
            }
        }
        Ok(Self {
            params,
            key,
            counts: None,
            drawn: Vec::new(),
            width: None,
            seed_counts: counts,
        })
    }

    pub fn params(&self) -> &SampleParams {
        &self.params
    }

    /// Change the penalties for the draws from now on. The counts of the
    /// tokens drawn earlier apply when they were kept (a penalty was set or
    /// `history` asked for); otherwise counting starts with the next draw. A
    /// draw already submitted ahead of this call keeps the old penalties.
    ///
    /// With `history` and no device counts yet, they are built here from the
    /// seed counts and the recorded ids plus `in_flight`: the draw submitted ahead whose value the
    /// caller has not read (and so not recorded) yet. Built once, uploaded
    /// once: no chain of earlier scatters is left to evaluate.
    pub fn set_penalties(
        &mut self,
        presence: f32,
        frequency: f32,
        in_flight: Option<&MlxArray>,
    ) -> Result<(), Error> {
        self.params.presence_penalty = presence;
        self.params.frequency_penalty = frequency;
        if self.params.history
            && self.penalized()
            && self.counts.is_none()
            && let Some(width) = self.width
        {
            self.counts = Some(self.host_counts(width, in_flight)?);
        }
        Ok(())
    }

    /// The value of a draw the caller read, in draw order. Draws submitted but
    /// never read (a step ahead the caller did not take) are not recorded and
    /// so not counted. Only kept with `history`.
    pub fn record(&mut self, token: u32) {
        if self.params.history {
            self.drawn.push(token);
        }
    }

    fn penalized(&self) -> bool {
        self.params.presence_penalty != 0.0 || self.params.frequency_penalty != 0.0
    }

    /// The seed counts plus the recorded draws (none without `history`) plus
    /// the `in_flight` draw, as a fresh device vector of `width`.
    fn host_counts(&self, width: usize, in_flight: Option<&MlxArray>) -> Result<MlxArray, Error> {
        if !self.params.history && self.seed_counts.is_empty() {
            return MlxArray::zeros(&[width], DType::F32);
        }
        let mut host = vec![0f32; width];
        for &(t, c) in &self.seed_counts {
            if let Some(h) = host.get_mut(t as usize) {
                *h += c;
            }
        }
        for &t in &self.drawn {
            if let Some(c) = host.get_mut(t as usize) {
                *c += 1.0;
            }
        }
        let counts = MlxArray::from_f32(&[width], &host)?;
        match in_flight {
            Some(token) => bump(counts, token),
            None => Ok(counts),
        }
    }

    /// Device counts of the draws so far (tests and benches).
    pub fn counts(&self) -> Option<&MlxArray> {
        self.counts.as_ref()
    }

    /// Draw the next token from `logits` (any shape holding one row of
    /// vocabulary logits) as an `i32` scalar on the device. Nothing is
    /// evaluated here.
    pub fn draw(&mut self, logits: &MlxArray) -> Result<MlxArray, Error> {
        let (next, sub) = random_split(&self.key)?;
        let total: usize = logits.shape().iter().product();
        let width = total.min(self.params.vocab.max(1));
        self.width = Some(width);
        if !self.penalized() {
            if self.params.history {
                // The recorded ids rebuild them when a penalty returns.
                self.counts = None;
            }
            let token = sample_row(logits, &self.params, &sub)?;
            self.key = next;
            return Ok(token);
        }
        let counts = match self.counts.take() {
            Some(c) => c,
            None => self.host_counts(width, None)?,
        };
        let token = sample_row_penalized(logits, &self.params, &sub, Some(&counts))?;
        self.counts = Some(bump(counts, &token)?);
        self.key = next;
        Ok(token)
    }
}

/// `counts` with one more draw of the `i32` scalar `token` (lazy scatter).
#[cfg(feature = "mlx")]
fn bump(counts: MlxArray, token: &MlxArray) -> Result<MlxArray, Error> {
    let at = token.reshape(&[1])?;
    let bumped = counts.take(&at, 0)?.add_scalar(1.0)?;
    counts.put_along_axis(&at, &bumped, 0)
}

#[cfg(feature = "mlx")]
pub(crate) fn fresh_seed() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    t ^ COUNTER
        .fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed)
        .rotate_left(17)
}

/// One draw from a row of logits with `key` and no penalties; see the module
/// docs.
#[cfg(feature = "mlx")]
pub fn sample_row(logits: &MlxArray, p: &SampleParams, key: &MlxArray) -> Result<MlxArray, Error> {
    sample_row_penalized(logits, p, key, None)
}

/// [`sample_row`] with the penalties of `p` applied from `counts` (an `f32`
/// vector of per-token draw counts, one entry per candidate id).
#[cfg(feature = "mlx")]
pub fn sample_row_penalized(
    logits: &MlxArray,
    p: &SampleParams,
    key: &MlxArray,
    counts: Option<&MlxArray>,
) -> Result<MlxArray, Error> {
    let total: usize = logits.shape().iter().product();
    let width = total.min(p.vocab.max(1)) as i32;
    let flat = logits.reshape(&[total as i64])?;
    let mut x = flat.slice(&[0], &[width], &[1])?.astype(DType::F32)?;
    if let Some(c) = counts {
        if p.presence_penalty != 0.0 {
            let seen = c.greater_scalar(0.0)?.astype(DType::F32)?;
            x = x.subtract(&seen.multiply_scalar(p.presence_penalty)?)?;
        }
        if p.frequency_penalty != 0.0 {
            x = x.subtract(&c.multiply_scalar(p.frequency_penalty)?)?;
        }
    }
    let x = x.multiply_scalar(1.0 / p.temperature.max(1e-6))?;
    let n = width as usize;
    let top_p = p.top_p.max(f32::MIN_POSITIVE);
    let min_p = p.min_p.min(1.0);
    let use_top_p = top_p < 1.0;
    let use_min_p = min_p > 0.0;
    let use_top_k = p.top_k > 0 && p.top_k < n;
    if !use_top_k && !use_top_p && !use_min_p {
        return random_categorical(&x, 0, key)?.astype(DType::I32);
    }
    // Candidates in descending order: `ids` into the row, `vals` their scaled
    // logits.
    let (ids, vals) = if use_top_k {
        let k = p.top_k as i32;
        let part = x.negative()?.argpartition(k - 1, 0)?;
        let head = part.slice(&[0], &[k], &[1])?;
        let head_vals = x.take(&head, 0)?;
        let order = head_vals.negative()?.argsort(0)?;
        (head.take(&order, 0)?, head_vals.take(&order, 0)?)
    } else {
        let order = x.negative()?.argsort(0)?;
        let vals = x.take(&order, 0)?;
        (order, vals)
    };
    let masked = if use_top_p || use_min_p {
        let top = vals.slice(&[0], &[1], &[1])?;
        let probs = vals.subtract(&top)?.softmax(0)?;
        let mut keep: Option<MlxArray> = None;
        if use_min_p {
            let first = probs.slice(&[0], &[1], &[1])?;
            keep = Some(probs.greater_equal(&first.multiply_scalar(min_p)?)?);
        }
        if use_top_p {
            let before = probs.cumsum(0, false, false)?;
            let inside = before.less_scalar(top_p)?;
            keep = Some(match keep {
                Some(k) => k.logical_and(&inside)?,
                None => inside,
            });
        }
        where_scalar(&keep.expect("a cut is set"), &vals, f32::NEG_INFINITY)?
    } else {
        vals
    };
    let pick = random_categorical(&masked, 0, key)?;
    ids.take(&pick, 0)?.astype(DType::I32)
}

#[cfg(all(test, feature = "mlx"))]
mod tests {
    use super::*;

    fn params(temperature: f32) -> SampleParams {
        SampleParams {
            temperature,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: Some(1),
            vocab: usize::MAX,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            history: false,
        }
    }

    fn row(logits: &[f32]) -> MlxArray {
        MlxArray::from_f32(&[1, 1, logits.len()], logits).unwrap()
    }

    fn draws(logits: &[f32], p: SampleParams, n: usize) -> Vec<u32> {
        let row = row(logits);
        let mut s = DeviceSampler::new(p).unwrap();
        (0..n)
            .map(|_| s.draw(&row).unwrap().item_i32().unwrap() as u32)
            .collect()
    }

    fn counts(ids: &[u32], vocab: usize) -> Vec<usize> {
        let mut c = vec![0; vocab];
        for &i in ids {
            c[i as usize] += 1;
        }
        c
    }

    /// Logits whose softmax is exactly `probs`.
    fn from_probs(probs: &[f32]) -> Vec<f32> {
        probs.iter().map(|p| p.ln()).collect()
    }

    #[test]
    fn top_k_one_is_argmax() {
        let logits = [0.1, 2.0, -1.0, 1.9, 0.0];
        let p = SampleParams {
            top_k: 1,
            ..params(1.5)
        };
        assert!(draws(&logits, p, 50).iter().all(|&t| t == 1));
    }

    #[test]
    fn fixed_seed_is_deterministic_and_seeds_differ() {
        let logits: Vec<f32> = (0..64).map(|i| ((i * 37 + 11) % 23) as f32 / 8.0).collect();
        let p = SampleParams {
            top_k: 20,
            top_p: 0.95,
            ..params(1.0)
        };
        let a = draws(&logits, p, 40);
        assert_eq!(a, draws(&logits, p, 40));
        let b = draws(&logits, SampleParams { seed: Some(2), ..p }, 40);
        assert_ne!(a, b);
        assert!(a.windows(2).any(|w| w[0] != w[1]), "draws must vary");
    }

    #[test]
    fn ids_past_the_vocab_are_never_drawn() {
        // The two strongest logits sit in the padding past `vocab`.
        let mut logits = vec![0.0f32; 12];
        logits[10] = 9.0;
        logits[11] = 9.0;
        for p in [
            SampleParams {
                vocab: 8,
                ..params(1.0)
            },
            SampleParams {
                vocab: 8,
                top_k: 4,
                ..params(1.0)
            },
            SampleParams {
                vocab: 8,
                top_p: 0.9,
                ..params(1.0)
            },
        ] {
            assert!(draws(&logits, p, 300).iter().all(|&t| t < 8), "{p:?}");
        }
    }

    #[test]
    fn top_k_top_p_min_p_masks_are_exact() {
        // probs .5 .3 .15 .05 (descending positions scrambled).
        let logits = from_probs(&[0.15, 0.5, 0.05, 0.3]);
        let support = |p: SampleParams| -> Vec<usize> {
            let c = counts(&draws(&logits, p, 1500), 4);
            (0..4).filter(|&i| c[i] > 0).collect()
        };
        let base = params(1.0);
        assert_eq!(support(base), vec![0, 1, 2, 3]);
        // top-k 2 keeps the two highest.
        assert_eq!(support(SampleParams { top_k: 2, ..base }), vec![1, 3]);
        // top-p .7: cumulative .5, .8 -> two tokens; the boundary token stays.
        assert_eq!(support(SampleParams { top_p: 0.7, ..base }), vec![1, 3]);
        // top-p .9: .5 .8 .95 -> three.
        assert_eq!(support(SampleParams { top_p: 0.9, ..base }), vec![0, 1, 3]);
        // min-p .25: ratios 1, .6, .3, .1 -> drops the last.
        assert_eq!(
            support(SampleParams {
                min_p: 0.25,
                ..base
            }),
            vec![0, 1, 3]
        );
        // min-p .5 and top-p .6 together: min-p keeps 2, top-p keeps 2.
        assert_eq!(
            support(SampleParams {
                min_p: 0.5,
                top_p: 0.6,
                ..base
            }),
            vec![1, 3]
        );
        // top-p ~0 and min-p above 1 still keep the best token.
        assert_eq!(
            support(SampleParams {
                top_p: 0.0,
                min_p: 2.0,
                ..base
            }),
            vec![1]
        );
    }

    #[test]
    fn temperature_reshapes_the_distribution() {
        let logits = from_probs(&[0.6, 0.4]);
        let n = 4000;
        let sharp = counts(&draws(&logits, params(0.25), n), 2);
        let flat = counts(&draws(&logits, params(4.0), n), 2);
        // t=.25: p0 = .6^4/(.6^4+.4^4) = .835; t=4: ~.5.
        let f = |c: &[usize]| c[0] as f64 / n as f64;
        assert!((f(&sharp) - 0.835).abs() < 0.03, "{}", f(&sharp));
        assert!((f(&flat) - 0.52).abs() < 0.03, "{}", f(&flat));
    }

    fn greedy_run(logits: &[f32], p: SampleParams, n: usize) -> Vec<u32> {
        draws(logits, SampleParams { top_k: 1, ..p }, n)
    }

    #[test]
    fn penalties_follow_the_counts_exactly() {
        let logits = [1.0, 0.5];
        let freq = SampleParams {
            frequency_penalty: 0.4,
            ..params(1.0)
        };
        // 1.0 vs .5; then .6 vs .5; then .2 vs .5.
        assert_eq!(greedy_run(&logits, freq, 3), vec![0, 0, 1]);
        let pres = SampleParams {
            presence_penalty: 0.6,
            ..params(1.0)
        };
        // Presence is flat in the count: 0, then .4 < .5 picks 1, then both
        // are penalised by .6 and 0 wins from there on.
        assert_eq!(greedy_run(&logits, pres, 4), vec![0, 1, 0, 0]);
        assert_eq!(greedy_run(&logits, params(1.0), 4), vec![0, 0, 0, 0]);
    }

    #[test]
    fn penalty_changes_the_distribution_as_expected() {
        // Two equal logits: after the first draw its token carries presence 2,
        // so the other one is drawn with probability sigmoid(2) = .881.
        let logits = [0.0, 0.0];
        let trials = 1500;
        let mut other = 0;
        for seed in 0..trials {
            let p = SampleParams {
                presence_penalty: 2.0,
                seed: Some(seed),
                ..params(1.0)
            };
            let d = draws(&logits, p, 2);
            other += usize::from(d[0] != d[1]);
        }
        let f = other as f64 / trials as f64;
        assert!((f - 0.881).abs() < 0.03, "{f}");
        let mut other = 0;
        for seed in 0..trials {
            let p = SampleParams {
                seed: Some(seed),
                ..params(1.0)
            };
            let d = draws(&logits, p, 2);
            other += usize::from(d[0] != d[1]);
        }
        let f = other as f64 / trials as f64;
        assert!((f - 0.5).abs() < 0.04, "{f}");
    }

    #[test]
    fn penalties_stay_inside_the_vocab_and_count_only_drawn_tokens() {
        let mut logits = vec![0.0f32; 12];
        logits[10] = 9.0;
        let p = SampleParams {
            vocab: 8,
            presence_penalty: 5.0,
            frequency_penalty: 1.0,
            ..params(1.0)
        };
        assert!(draws(&logits, p, 60).iter().all(|&t| t < 8));
    }

    #[test]
    fn set_penalties_applies_to_the_history_when_it_was_kept() {
        let logits = [1.0, 0.5];
        let run = |history: bool| {
            let row = row(&logits);
            let mut s = DeviceSampler::new(SampleParams {
                top_k: 1,
                history,
                ..params(1.0)
            })
            .unwrap();
            let mut out = Vec::new();
            for i in 0..4 {
                if i == 2 {
                    s.set_penalties(0.8, 0.0, None).unwrap();
                }
                let t = s.draw(&row).unwrap().item_i32().unwrap();
                s.record(t as u32);
                out.push(t);
            }
            out
        };
        // With history token 0 was drawn twice, so .2 < .5 flips at once;
        // without it counting starts at the third draw: 0, then token 1.
        assert_eq!(run(true), vec![0, 0, 1, 0]);
        assert_eq!(run(false), vec![0, 0, 0, 1]);
    }

    #[test]
    fn a_continued_sampler_starts_from_its_counts() {
        let logits = [1.0, 0.5];
        let run = |history: bool, seed: Vec<(u32, f32)>| {
            let row = row(&logits);
            let p = SampleParams {
                top_k: 1,
                history,
                ..params(1.0)
            };
            let mut s = DeviceSampler::continued(p, seed).unwrap();
            let mut out = Vec::new();
            for i in 0..4 {
                if i == 1 {
                    s.set_penalties(0.0, 0.2, None).unwrap();
                }
                let t = s.draw(&row).unwrap().item_i32().unwrap();
                s.record(t as u32);
                out.push(t);
            }
            out
        };
        // Token 0 loses .2 per count against a .5 margin, so it yields at
        // count 3. With history the penalty-free first draw counts too.
        assert_eq!(run(true, vec![]), vec![0, 0, 0, 1]);
        assert_eq!(run(true, vec![(0, 1.0)]), vec![0, 0, 1, 0]);
        // Without history counting starts with the penalty, from the seed.
        assert_eq!(run(false, vec![]), vec![0, 0, 0, 0]);
        assert_eq!(run(false, vec![(0, 1.0)]), vec![0, 0, 0, 1]);
        // Seed ids past the candidates are dropped.
        assert_eq!(run(true, vec![(0, 1.0), (7, 3.0)]), vec![0, 0, 1, 0]);
    }

    #[test]
    fn zero_penalties_keep_the_draws_of_the_plain_sampler() {
        let logits: Vec<f32> = (0..64).map(|i| ((i * 37 + 11) % 23) as f32 / 8.0).collect();
        let p = SampleParams {
            top_k: 20,
            top_p: 0.95,
            ..params(1.0)
        };
        let plain = draws(&logits, p, 40);
        assert_eq!(
            plain,
            draws(&logits, SampleParams { history: true, ..p }, 40)
        );
    }

    #[test]
    fn rejects_zero_temperature() {
        assert!(DeviceSampler::new(params(0.0)).is_err());
    }

    /// The sampler before lazy counts: with `history` or a penalty it
    /// scatters every draw into device counts, read or not.
    struct OldSampler {
        params: SampleParams,
        key: MlxArray,
        counts: Option<MlxArray>,
    }

    /// What a decode loop asks of a sampler, so the old and the new one run
    /// under the same driver.
    trait Draws {
        fn draw(&mut self, logits: &MlxArray) -> MlxArray;
        fn record(&mut self, token: u32);
        fn escalate(&mut self, presence: f32, frequency: f32, in_flight: Option<&MlxArray>);
    }

    impl Draws for OldSampler {
        fn draw(&mut self, logits: &MlxArray) -> MlxArray {
            let (next, sub) = random_split(&self.key).unwrap();
            let p = &self.params;
            if !(p.history || p.presence_penalty != 0.0 || p.frequency_penalty != 0.0) {
                self.key = next;
                return sample_row(logits, p, &sub).unwrap();
            }
            let total: usize = logits.shape().iter().product();
            let width = total.min(p.vocab.max(1));
            let counts = match self.counts.take() {
                Some(c) => c,
                None => MlxArray::zeros(&[width], DType::F32).unwrap(),
            };
            let token = sample_row_penalized(logits, p, &sub, Some(&counts)).unwrap();
            self.counts = Some(bump(counts, &token).unwrap());
            self.key = next;
            token
        }
        fn record(&mut self, _token: u32) {}
        fn escalate(&mut self, presence: f32, frequency: f32, _in_flight: Option<&MlxArray>) {
            self.params.presence_penalty = presence;
            self.params.frequency_penalty = frequency;
        }
    }

    impl Draws for DeviceSampler {
        fn draw(&mut self, logits: &MlxArray) -> MlxArray {
            DeviceSampler::draw(self, logits).unwrap()
        }
        fn record(&mut self, token: u32) {
            DeviceSampler::record(self, token);
        }
        fn escalate(&mut self, presence: f32, frequency: f32, in_flight: Option<&MlxArray>) {
            self.set_penalties(presence, frequency, in_flight).unwrap();
        }
    }

    fn old_sampler(p: SampleParams) -> OldSampler {
        OldSampler {
            params: p,
            key: random_key(p.seed.unwrap()).unwrap(),
            counts: None,
        }
    }

    /// Distinct rows of `vocab` logits, cycled through by the driver.
    fn rows(vocab: usize, n: usize) -> Vec<MlxArray> {
        (0..n)
            .map(|r| {
                let v: Vec<f32> = (0..vocab)
                    .map(|i| ((i * 37 + r * 101 + 11) % 97) as f32 / 24.0)
                    .collect();
                let a = row(&v);
                a.eval().unwrap();
                a
            })
            .collect()
    }

    /// Per step of a decode loop with lookahead, as `ModelGraph` runs it: the
    /// next draw is submitted before the current one is read; after reading
    /// step `at` the penalties switch while the next draw is in flight.
    /// Returns the tokens read and each step's wall time.
    fn drive(
        s: &mut impl Draws,
        rows: &[MlxArray],
        steps: usize,
        at: usize,
        penalties: (f32, f32),
    ) -> (Vec<u32>, Vec<f64>) {
        let mut out = Vec::with_capacity(steps);
        let mut times = Vec::with_capacity(steps);
        let mut current = s.draw(&rows[0]);
        tachyon_mlx::async_eval(&[&current]).unwrap();
        for i in 0..steps {
            let t0 = std::time::Instant::now();
            let next = (i + 1 < steps).then(|| {
                let n = s.draw(&rows[(i + 1) % rows.len()]);
                tachyon_mlx::async_eval(&[&n]).unwrap();
                n
            });
            let token = current.item_i32().unwrap() as u32;
            s.record(token);
            out.push(token);
            if i == at {
                s.escalate(penalties.0, penalties.1, next.as_ref());
            }
            times.push(t0.elapsed().as_secs_f64() * 1e3);
            match next {
                Some(n) => current = n,
                None => break,
            }
        }
        (out, times)
    }

    #[test]
    fn escalation_builds_the_counts_of_the_read_and_in_flight_draws() {
        let vocab = 40;
        let rows = rows(vocab, 5);
        let p = SampleParams {
            history: true,
            ..params(1.0)
        };
        let mut s = DeviceSampler::new(p).unwrap();
        let mut ids = Vec::new();
        let mut current = s.draw(&rows[0]).unwrap();
        for i in 0..300 {
            let next = s.draw(&rows[(i + 1) % rows.len()]).unwrap();
            let t = current.item_i32().unwrap() as u32;
            s.record(t);
            ids.push(t);
            // Zero penalties: no device counts, so no lazy chain.
            assert!(s.counts().is_none(), "step {i}");
            current = next;
        }
        // `current` is in flight: drawn, not read.
        s.set_penalties(1.5, 0.0, Some(&current)).unwrap();
        ids.push(current.item_i32().unwrap() as u32);
        let want: Vec<f32> = counts(&ids, vocab).iter().map(|&c| c as f32).collect();
        assert_eq!(s.counts().unwrap().to_vec_f32().unwrap(), want);
        assert!(ids.iter().collect::<std::collections::HashSet<_>>().len() > 10);
        // From here every draw scatters on the device as before.
        let t = s.draw(&rows[0]).unwrap().item_i32().unwrap() as u32;
        ids.push(t);
        let want: Vec<f32> = counts(&ids, vocab).iter().map(|&c| c as f32).collect();
        assert_eq!(s.counts().unwrap().to_vec_f32().unwrap(), want);
    }

    #[test]
    fn penalized_draws_match_the_old_path() {
        let vocab = 64;
        let rows = rows(vocab, 7);
        let base = SampleParams {
            top_k: 20,
            top_p: 0.95,
            seed: Some(77),
            history: true,
            ..params(0.8)
        };
        for (label, p, pen) in [
            ("escalation", base, (1.5, 0.0)),
            ("escalation with frequency", base, (1.0, 0.25)),
            (
                "penalised from the start",
                SampleParams {
                    presence_penalty: 0.5,
                    ..base
                },
                (1.5, 0.0),
            ),
            (
                "no history",
                SampleParams {
                    history: false,
                    ..base
                },
                (1.5, 0.0),
            ),
        ] {
            let (old, _) = drive(&mut old_sampler(p), &rows, 600, 300, pen);
            let (new, _) = drive(&mut DeviceSampler::new(p).unwrap(), &rows, 600, 300, pen);
            assert_eq!(old, new, "{label}");
        }
        // The penalty does bite: the run differs from an unpenalised one.
        let (plain, _) = drive(
            &mut DeviceSampler::new(base).unwrap(),
            &rows,
            600,
            600,
            (0.0, 0.0),
        );
        let (pen, _) = drive(
            &mut DeviceSampler::new(base).unwrap(),
            &rows,
            600,
            300,
            (1.5, 0.0),
        );
        assert_eq!(plain[..302], pen[..302]);
        assert_ne!(plain, pen);
    }

    /// Step times around the escalation of a 4k-token decode, old counts vs
    /// lazy ones. `cargo test --release -p tachyon-engine escalation_spike --
    /// --ignored --nocapture`; `TACHYON_BENCH_VOCAB` sets the row width.
    #[test]
    #[ignore]
    fn escalation_spike_bench() {
        let vocab: usize = std::env::var("TACHYON_BENCH_VOCAB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(151_936);
        let (steps, at) = (4200, 4000);
        let rows = rows(vocab, 8);
        let p = SampleParams {
            top_k: 20,
            top_p: 0.95,
            seed: Some(5),
            history: true,
            ..params(0.6)
        };
        let report = |label: &str, times: &[f64]| {
            let mut before = times[100..at].to_vec();
            before.sort_by(f64::total_cmp);
            let med = before[before.len() / 2];
            let p99 = before[before.len() * 99 / 100];
            let after = &times[at + 1..at + 4];
            let worst = after.iter().cloned().fold(0.0, f64::max);
            println!(
                "{label}: vocab {vocab}, median step {med:.3} ms, p99 {p99:.3} ms before; steps after escalation {after:.3?} ms (worst {worst:.3}, {:.1}x median)",
                worst / med
            );
            worst / med
        };
        for round in 0..2 {
            let (a, old_t) = drive(&mut old_sampler(p), &rows, steps, at, (1.5, 0.0));
            let (b, new_t) = drive(
                &mut DeviceSampler::new(p).unwrap(),
                &rows,
                steps,
                at,
                (1.5, 0.0),
            );
            assert_eq!(a, b);
            println!("round {round}");
            report("old ", &old_t);
            let ratio = report("lazy", &new_t);
            assert!(ratio < 5.0, "lazy counts spiked {ratio:.1}x at escalation");
        }
    }
    #[test]
    fn resumed_continues_seeded_key_and_penalty_counts() {
        let logits: Vec<f32> = (0..64).map(|i| ((i * 29 + 7) % 31) as f32 / 9.0).collect();
        let row = row(&logits);
        let p = SampleParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            seed: Some(42),
            vocab: usize::MAX,
            presence_penalty: 0.5,
            frequency_penalty: 0.25,
            history: true,
        };
        let mut a = DeviceSampler::new(p).unwrap();
        let t0 = a.draw(&row).unwrap().item_i32().unwrap() as u32;
        let t1 = a.draw(&row).unwrap().item_i32().unwrap() as u32;
        let t2 = a.draw(&row).unwrap().item_i32().unwrap() as u32;
        let mut b = DeviceSampler::resumed(p, &[t0, t1]).unwrap();
        let got = b.draw(&row).unwrap().item_i32().unwrap() as u32;
        assert_eq!(
            got, t2,
            "resumed sampler continues the seeded draws and counts"
        );
    }
}
