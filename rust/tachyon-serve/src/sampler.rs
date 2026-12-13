//! Backend-neutral token sampling over host logits: penalties, logit bias,
//! temperature, top-k, top-p, min-p, seeded RNG, logprobs and an `allow`
//! mask (structured output) applied by rejection.

use std::collections::HashMap;

use crate::backend::Sampling;

/// Resolved sampling parameters for one generation.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplerConfig {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
    pub logit_bias: Vec<(u32, f32)>,
    pub seed: Option<u64>,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            logit_bias: Vec::new(),
            seed: None,
        }
    }
}

impl SamplerConfig {
    /// Request values over `defaults`.
    pub fn resolve(request: &Sampling, defaults: &SamplerConfig) -> Self {
        Self {
            temperature: request.temperature.unwrap_or(defaults.temperature),
            top_p: request.top_p.unwrap_or(defaults.top_p),
            top_k: request.top_k.map_or(defaults.top_k, |k| k as usize),
            min_p: request.min_p.unwrap_or(defaults.min_p),
            presence_penalty: request
                .presence_penalty
                .unwrap_or(defaults.presence_penalty),
            frequency_penalty: request
                .frequency_penalty
                .unwrap_or(defaults.frequency_penalty),
            repetition_penalty: request
                .repetition_penalty
                .unwrap_or(defaults.repetition_penalty),
            logit_bias: if request.logit_bias.is_empty() {
                defaults.logit_bias.clone()
            } else {
                request.logit_bias.clone()
            },
            seed: request.seed.or(defaults.seed),
        }
    }

    /// Temperature sampling with nothing the device sampler lacks (no
    /// repetition penalty, no logit bias): the engine may draw on the device.
    /// Presence and frequency penalties are on the device.
    pub fn is_plain_sampled(&self) -> bool {
        self.temperature > 0.0 && self.repetition_penalty == 1.0 && self.logit_bias.is_empty()
    }

    /// Plain argmax: the engine may use its fused greedy path.
    pub fn is_plain_greedy(&self) -> bool {
        self.temperature <= 0.0
            && self.presence_penalty == 0.0
            && self.frequency_penalty == 0.0
            && self.repetition_penalty == 1.0
            && self.logit_bias.is_empty()
    }
}

/// One sampled token with its raw-model log-probabilities.
#[derive(Clone, Debug, PartialEq)]
pub struct Sampled {
    pub token: u32,
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

/// splitmix64: small, seedable, good enough for sampling.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: Option<u64>) -> Self {
        let seed = seed.unwrap_or_else(|| {
            use std::time::{SystemTime, UNIX_EPOCH};
            static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let t = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0);
            t ^ COUNTER
                .fetch_add(0x9E37_79B9_7F4A_7C15, std::sync::atomic::Ordering::Relaxed)
                .rotate_left(17)
        });
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Per-generation sampler state.
pub struct Sampler {
    cfg: SamplerConfig,
    rng: Rng,
    /// Output-token counts (presence/frequency penalties).
    counts: HashMap<u32, u32>,
    /// Prompt and output tokens (repetition penalty).
    seen: HashMap<u32, ()>,
}

const REJECTIONS: usize = 16;

impl Sampler {
    pub fn new(cfg: SamplerConfig, prompt: &[u32]) -> Self {
        let rng = Rng::new(cfg.seed);
        let mut seen = HashMap::new();
        if cfg.repetition_penalty != 1.0 {
            for &t in prompt {
                seen.insert(t, ());
            }
        }
        Self {
            cfg,
            rng,
            counts: HashMap::new(),
            seen,
        }
    }

    pub fn config(&self) -> &SamplerConfig {
        &self.cfg
    }

    /// Change the presence and frequency penalties for the tokens still to
    /// be picked; the counts of the tokens observed so far apply.
    pub fn set_penalties(&mut self, presence: f32, frequency: f32) {
        self.cfg.presence_penalty = presence;
        self.cfg.frequency_penalty = frequency;
    }

    /// Record a generated token for the penalties.
    pub fn observe(&mut self, token: u32) {
        *self.counts.entry(token).or_insert(0) += 1;
        if self.cfg.repetition_penalty != 1.0 {
            self.seen.insert(token, ());
        }
    }

    /// Pick the next token. `allow` vetoes candidates (structured output, ids
    /// past the tokenizer). `top_logprobs` asks for that many alternatives;
    /// logprobs come from the raw model distribution.
    pub fn sample(
        &mut self,
        logits: &mut [f32],
        allow: &mut dyn FnMut(u32) -> bool,
        top_logprobs: Option<usize>,
    ) -> Option<Sampled> {
        let raw = top_logprobs.map(|k| RawLogprobs::new(logits, k));
        self.process(logits);
        let token = if self.cfg.temperature <= 0.0 {
            greedy(logits, allow)?
        } else {
            self.stochastic(logits, allow)?
        };
        let (logprob, top) = match raw {
            Some(raw) => (raw.logprob(token), raw.top),
            None => (0.0, Vec::new()),
        };
        Some(Sampled {
            token,
            logprob,
            top,
        })
    }

    fn process(&self, logits: &mut [f32]) {
        for &(id, bias) in &self.cfg.logit_bias {
            if let Some(l) = logits.get_mut(id as usize) {
                *l += bias;
            }
        }
        let r = self.cfg.repetition_penalty;
        if r != 1.0 {
            for &id in self.seen.keys() {
                if let Some(l) = logits.get_mut(id as usize) {
                    *l = if *l > 0.0 { *l / r } else { *l * r };
                }
            }
        }
        let (p, f) = (self.cfg.presence_penalty, self.cfg.frequency_penalty);
        if p != 0.0 || f != 0.0 {
            for (&id, &n) in &self.counts {
                if let Some(l) = logits.get_mut(id as usize) {
                    *l -= p + f * n as f32;
                }
            }
        }
    }

    fn stochastic(
        &mut self,
        logits: &mut [f32],
        allow: &mut dyn FnMut(u32) -> bool,
    ) -> Option<u32> {
        let inv_t = 1.0 / self.cfg.temperature.max(1e-6);
        let max = logits
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        if !max.is_finite() {
            return None;
        }
        // Tokens below max - 40/inv_t carry < e^-40 of the mass; dropping them
        // first keeps sorting cheap on a 250k vocabulary.
        let floor = max - 40.0 / inv_t;
        let mut cand: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_finite() && **v >= floor)
            .map(|(i, v)| (i as u32, (*v - max) * inv_t))
            .collect();
        cand.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        if self.cfg.top_k > 0 && cand.len() > self.cfg.top_k {
            cand.truncate(self.cfg.top_k);
        }
        let mut probs: Vec<f64> = cand.iter().map(|(_, l)| (*l as f64).exp()).collect();
        let total: f64 = probs.iter().sum();
        for p in &mut probs {
            *p /= total;
        }
        if self.cfg.min_p > 0.0 {
            let cut = probs[0] * self.cfg.min_p as f64;
            let keep = probs.iter().take_while(|p| **p >= cut).count().max(1);
            cand.truncate(keep);
            probs.truncate(keep);
        }
        if self.cfg.top_p < 1.0 {
            let mut acc = 0.0;
            let mut keep = probs.len();
            for (i, p) in probs.iter().enumerate() {
                acc += p;
                if acc >= self.cfg.top_p as f64 {
                    keep = i + 1;
                    break;
                }
            }
            cand.truncate(keep);
            probs.truncate(keep);
        }
        for _ in 0..REJECTIONS {
            let total: f64 = probs.iter().sum();
            if total <= 0.0 {
                break;
            }
            let mut r = self.rng.next_f64() * total;
            let mut pick = probs.len() - 1;
            for (i, p) in probs.iter().enumerate() {
                if r < *p {
                    pick = i;
                    break;
                }
                r -= p;
            }
            if probs[pick] <= 0.0 {
                continue;
            }
            let token = cand[pick].0;
            if allow(token) {
                return Some(token);
            }
            probs[pick] = 0.0;
        }
        let allowed: Vec<usize> = (0..cand.len())
            .filter(|&i| probs[i] > 0.0 && allow(cand[i].0))
            .collect();
        if !allowed.is_empty() {
            let total: f64 = allowed.iter().map(|&i| probs[i]).sum();
            let mut r = self.rng.next_f64() * total;
            for &i in &allowed {
                if r < probs[i] {
                    return Some(cand[i].0);
                }
                r -= probs[i];
            }
            return Some(cand[*allowed.last().unwrap()].0);
        }
        greedy(logits, allow)
    }
}

/// Highest-logit token `allow` accepts: a few argmax rejections, then a scan
/// in logit order.
fn greedy(logits: &mut [f32], allow: &mut dyn FnMut(u32) -> bool) -> Option<u32> {
    for _ in 0..REJECTIONS {
        let (idx, best) = argmax(logits)?;
        if !best.is_finite() {
            return None;
        }
        if allow(idx as u32) {
            return Some(idx as u32);
        }
        logits[idx] = f32::NEG_INFINITY;
    }
    let mut order: Vec<u32> = (0..logits.len() as u32)
        .filter(|&i| logits[i as usize].is_finite())
        .collect();
    order.sort_unstable_by(|a, b| {
        logits[*b as usize]
            .total_cmp(&logits[*a as usize])
            .then(a.cmp(b))
    });
    order.into_iter().find(|&t| allow(t))
}

fn argmax(logits: &[f32]) -> Option<(usize, f32)> {
    let mut best: Option<(usize, f32)> = None;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        if best.is_none_or(|(_, b)| v > b) {
            best = Some((i, v));
        }
    }
    best
}

struct RawLogprobs {
    lse: f32,
    values: Vec<f32>,
    top: Vec<(u32, f32)>,
}

impl RawLogprobs {
    fn new(logits: &[f32], k: usize) -> Self {
        let max = logits
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        let sum: f64 = logits
            .iter()
            .filter(|v| v.is_finite())
            .map(|v| ((*v - max) as f64).exp())
            .sum();
        let lse = max + sum.ln() as f32;
        let mut top = Vec::new();
        if k > 0 {
            let mut idx: Vec<u32> = (0..logits.len() as u32)
                .filter(|&i| logits[i as usize].is_finite())
                .collect();
            let k = k.min(idx.len());
            if k > 0 {
                idx.select_nth_unstable_by(k - 1, |a, b| {
                    logits[*b as usize]
                        .total_cmp(&logits[*a as usize])
                        .then(a.cmp(b))
                });
                idx.truncate(k);
                idx.sort_unstable_by(|a, b| {
                    logits[*b as usize]
                        .total_cmp(&logits[*a as usize])
                        .then(a.cmp(b))
                });
                top = idx
                    .into_iter()
                    .map(|i| (i, logits[i as usize] - lse))
                    .collect();
            }
        }
        Self {
            lse,
            values: logits.to_vec(),
            top,
        }
    }

    fn logprob(&self, token: u32) -> f32 {
        self.values
            .get(token as usize)
            .map_or(f32::NEG_INFINITY, |v| v - self.lse)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(t: f32) -> SamplerConfig {
        SamplerConfig {
            temperature: t,
            seed: Some(7),
            ..SamplerConfig::default()
        }
    }

    /// The device sampler draws from the same distribution as the host one:
    /// same support (masks from top-k, min-p, top-p in that order) and
    /// matching frequencies.
    #[cfg(feature = "mlx")]
    #[test]
    fn device_sampler_matches_the_host_sampler() {
        use tachyon_engine::sample::{DeviceSampler, SampleParams};
        use tachyon_mlx::MlxArray;

        let vocab = 48usize;
        let logits: Vec<f32> = (0..vocab)
            .map(|i| (((i * 37 + 11) % 23) as f32 - 11.0) / 3.0)
            .collect();
        let row = MlxArray::from_f32(&[1, 1, vocab], &logits).unwrap();
        let cases = [
            (1.0, 0usize, 1.0f32, 0.0f32),
            (0.7, 20, 0.95, 0.0),
            (1.0, 0, 0.8, 0.0),
            (1.3, 12, 1.0, 0.1),
            (0.8, 30, 0.9, 0.05),
            (1.0, 0, 1.0, 0.2),
        ];
        let (n_host, n_dev) = (15_000usize, 6_000usize);
        for (t, k, p, m) in cases {
            let mut host = vec![0usize; vocab];
            let mut s = Sampler::new(
                SamplerConfig {
                    temperature: t,
                    top_k: k,
                    top_p: p,
                    min_p: m,
                    seed: Some(3),
                    ..SamplerConfig::default()
                },
                &[],
            );
            for _ in 0..n_host {
                let mut l = logits.clone();
                let tok = s.sample(&mut l, &mut |_| true, None).unwrap().token;
                host[tok as usize] += 1;
            }
            let mut dev = vec![0usize; vocab];
            let mut d = DeviceSampler::new(SampleParams {
                temperature: t,
                top_k: k,
                top_p: p,
                min_p: m,
                seed: Some(3),
                vocab,
                presence_penalty: 0.0,
                frequency_penalty: 0.0,
                history: false,
            })
            .unwrap();
            for _ in 0..n_dev {
                dev[d.draw(&row).unwrap().item_i32().unwrap() as usize] += 1;
            }
            let mut tv = 0.0;
            for i in 0..vocab {
                let (h, v) = (host[i] as f64 / n_host as f64, dev[i] as f64 / n_dev as f64);
                tv += (h - v).abs() / 2.0;
                if host[i] == 0 {
                    assert!(
                        v < 0.003,
                        "case {t} {k} {p} {m}: token {i} is masked on the host"
                    );
                }
                if h >= 0.01 {
                    assert!(
                        dev[i] > 0,
                        "case {t} {k} {p} {m}: token {i} missing on device"
                    );
                }
            }
            assert!(tv < 0.04, "case {t} {k} {p} {m}: total variation {tv}");
        }
    }

    /// With `top_k = 1` both samplers are deterministic, so the penalised
    /// token sequences must agree step for step.
    #[cfg(feature = "mlx")]
    #[test]
    fn device_penalties_pick_the_host_tokens() {
        use tachyon_engine::sample::{DeviceSampler, SampleParams};
        use tachyon_mlx::MlxArray;

        let vocab = 40usize;
        let logits: Vec<f32> = (0..vocab).map(|i| (i as f32 * 0.7).sin() * 1.3).collect();
        let row = MlxArray::from_f32(&[1, 1, vocab], &logits).unwrap();
        for (t, presence, frequency) in [
            (1.0f32, 0.0f32, 0.0f32),
            (1.0, 1.5, 0.0),
            (0.6, 0.0, 0.7),
            (0.6, 1.5, 0.4),
            (1.3, -0.5, 0.0),
        ] {
            let mut host = Sampler::new(
                SamplerConfig {
                    temperature: t,
                    top_k: 1,
                    presence_penalty: presence,
                    frequency_penalty: frequency,
                    seed: Some(3),
                    ..SamplerConfig::default()
                },
                &[],
            );
            let mut dev = DeviceSampler::new(SampleParams {
                temperature: t,
                top_k: 1,
                top_p: 1.0,
                min_p: 0.0,
                seed: Some(3),
                vocab,
                presence_penalty: presence,
                frequency_penalty: frequency,
                history: false,
            })
            .unwrap();
            let mut seq = (Vec::new(), Vec::new());
            for _ in 0..60 {
                let mut l = logits.clone();
                let tok = host.sample(&mut l, &mut |_| true, None).unwrap().token;
                host.observe(tok);
                seq.0.push(tok);
                seq.1
                    .push(dev.draw(&row).unwrap().item_i32().unwrap() as u32);
            }
            assert_eq!(
                seq.0, seq.1,
                "t={t} presence={presence} frequency={frequency}"
            );
            if presence > 0.0 || frequency > 0.0 {
                let distinct: std::collections::HashSet<_> = seq.0.iter().collect();
                assert!(distinct.len() > 5, "penalty must spread the draws: {seq:?}");
            }
        }
    }

    /// Two-step penalised sampling: the second draw's marginal and the
    /// repeat rate agree between the host and the device sampler.
    #[cfg(feature = "mlx")]
    #[test]
    fn device_penalised_second_draw_matches_the_host() {
        use tachyon_engine::sample::{DeviceSampler, SampleParams};
        use tachyon_mlx::MlxArray;

        let vocab = 12usize;
        let logits: Vec<f32> = (0..vocab).map(|i| ((i * 5 + 3) % 7) as f32 * 0.4).collect();
        let row = MlxArray::from_f32(&[1, 1, vocab], &logits).unwrap();
        let (presence, frequency) = (1.2f32, 0.3f32);
        let n = 4000u64;
        let mut host = (vec![0usize; vocab], 0usize);
        let mut dev = (vec![0usize; vocab], 0usize);
        for seed in 0..n {
            let mut s = Sampler::new(
                SamplerConfig {
                    temperature: 1.0,
                    presence_penalty: presence,
                    frequency_penalty: frequency,
                    seed: Some(seed),
                    ..SamplerConfig::default()
                },
                &[],
            );
            let mut pick = || {
                let mut l = logits.clone();
                let t = s.sample(&mut l, &mut |_| true, None).unwrap().token;
                s.observe(t);
                t as usize
            };
            let (a, b) = (pick(), pick());
            host.0[b] += 1;
            host.1 += usize::from(a == b);

            let mut d = DeviceSampler::new(SampleParams {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                seed: Some(seed),
                vocab,
                presence_penalty: presence,
                frequency_penalty: frequency,
                history: false,
            })
            .unwrap();
            let a = d.draw(&row).unwrap().item_i32().unwrap() as usize;
            let b = d.draw(&row).unwrap().item_i32().unwrap() as usize;
            dev.0[b] += 1;
            dev.1 += usize::from(a == b);
        }
        let tv: f64 = (0..vocab)
            .map(|i| (host.0[i] as f64 - dev.0[i] as f64).abs() / n as f64 / 2.0)
            .sum();
        assert!(tv < 0.04, "second-draw total variation {tv}");
        let (rh, rd) = (host.1 as f64 / n as f64, dev.1 as f64 / n as f64);
        assert!((rh - rd).abs() < 0.03, "repeat rate host {rh} device {rd}");
    }

    #[test]
    fn greedy_respects_allow_and_bias() {
        let mut s = Sampler::new(cfg(0.0), &[]);
        let mut logits = vec![0.0, 3.0, 2.0, 1.0];
        let got = s.sample(&mut logits, &mut |t| t != 1, Some(2)).unwrap();
        assert_eq!(got.token, 2);
        assert_eq!(got.top.len(), 2);
        assert_eq!(got.top[0].0, 1);
        assert!(got.logprob < 0.0);

        let mut s = Sampler::new(
            SamplerConfig {
                logit_bias: vec![(0, 100.0)],
                ..cfg(0.0)
            },
            &[],
        );
        let mut logits = vec![0.0, 3.0];
        assert_eq!(s.sample(&mut logits, &mut |_| true, None).unwrap().token, 0);
    }

    #[test]
    fn seeded_sampling_is_deterministic() {
        let draw = || {
            let mut s = Sampler::new(cfg(1.0), &[]);
            (0..32)
                .map(|_| {
                    let mut logits = vec![1.0, 1.1, 0.9, 1.05];
                    s.sample(&mut logits, &mut |_| true, None).unwrap().token
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(draw(), draw());
        assert!(draw().iter().any(|&t| t != draw()[0]));
    }

    #[test]
    fn top_k_one_is_greedy_and_penalties_apply() {
        let mut s = Sampler::new(
            SamplerConfig {
                top_k: 1,
                ..cfg(1.0)
            },
            &[],
        );
        for _ in 0..8 {
            let mut logits = vec![0.0, 5.0, 4.9];
            assert_eq!(s.sample(&mut logits, &mut |_| true, None).unwrap().token, 1);
        }
        let mut s = Sampler::new(
            SamplerConfig {
                frequency_penalty: 2.0,
                ..cfg(0.0)
            },
            &[],
        );
        s.observe(1);
        let mut logits = vec![0.0, 5.0, 4.0];
        assert_eq!(s.sample(&mut logits, &mut |_| true, None).unwrap().token, 2);
    }

    #[test]
    fn stochastic_rejection_falls_back_to_allowed() {
        let mut s = Sampler::new(
            SamplerConfig {
                top_p: 0.5,
                ..cfg(1.0)
            },
            &[],
        );
        let mut logits = vec![10.0, 0.0, -5.0];
        assert_eq!(
            s.sample(&mut logits, &mut |t| t == 2, None).unwrap().token,
            2
        );
    }
}
