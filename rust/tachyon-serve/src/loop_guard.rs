//! Reasoning loop guard: closes a reasoning block that keeps repeating itself.
//!
//! A sampled model can fall into an attractor inside the reasoning block and
//! repeat the same paragraphs until the token limit. The guard sees reasoning
//! token ids only, never answer or tool-call text (code and tables repeat
//! legitimately). For each
//! position it asks whether the n-gram ending there already occurred at least
//! `repeats` times earlier in this reasoning, and counts such positions over
//! the last `window` positions. Once the reasoning is `min_tokens` long and the
//! seen share of the window reaches `threshold`, the engine closes the
//! reasoning through the same path as a thinking budget.
//!
//! With an escalation configured (`TACHYON_LOOP_ESCALATE`) the first detection
//! does not close the reasoning: the engine raises the request's presence and
//! frequency penalties and keeps going. The reasoning is closed only when the
//! loop is still detected after `window` further tokens, so the verdict
//! rests on a window written entirely under the stronger sampler. One
//! escalation per request.
//!
//! `repeats = 2` (a third occurrence) rather than one earlier occurrence: a
//! model that rewrites a long draft once inside its reasoning repeats every
//! n-gram once, which a looping model does dozens of times.

use std::collections::{HashMap, VecDeque};

use serde_json::{Value, json};

/// Tokens per n-gram.
pub const NGRAM: usize = 16;
/// Positions in the sliding window.
pub const WINDOW: usize = 1024;
/// Reasoning tokens before the guard may fire.
pub const MIN_TOKENS: u32 = 2048;
/// Share of the window whose n-gram was already seen `REPEATS` times.
pub const THRESHOLD: f64 = 0.9;
/// Earlier occurrences that make an n-gram count as seen.
pub const REPEATS: u8 = 2;

/// `TACHYON_LOOP_GUARD=0` turns the guard off (default on).
pub const ENV: &str = "TACHYON_LOOP_GUARD";
/// Override of [`THRESHOLD`], in (0, 1].
pub const THRESHOLD_ENV: &str = "TACHYON_LOOP_GUARD_THRESHOLD";
/// Override of [`WINDOW`], in [`NGRAM`]..=[`MAX_WINDOW`].
pub const WINDOW_ENV: &str = "TACHYON_LOOP_GUARD_WINDOW";
/// Largest accepted window override.
pub const MAX_WINDOW: usize = 1 << 16;
/// Override of [`MIN_TOKENS`], in 1..=[`MAX_MIN_TOKENS`].
pub const MIN_TOKENS_ENV: &str = "TACHYON_LOOP_GUARD_MIN_TOKENS";
/// Largest accepted minimum override.
pub const MAX_MIN_TOKENS: u32 = 1 << 20;
/// `TACHYON_LOOP_ESCALATE='{"presence_penalty":1.5}'`: the penalties a
/// detected loop switches the request to before reasoning is closed. Keys
/// `presence_penalty` and `frequency_penalty`, each in [-2, 2], one nonzero.
/// Unset: a detected loop closes the reasoning at once.
pub const ESCALATE_ENV: &str = "TACHYON_LOOP_ESCALATE";

/// Penalties a request switches to when a loop is detected.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Escalation {
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
}

impl Escalation {
    /// Parse the [`ESCALATE_ENV`] value.
    pub fn parse(raw: &str) -> Result<Self, String> {
        let v: Value = serde_json::from_str(raw).map_err(|e| e.to_string())?;
        let obj = v.as_object().ok_or("not a JSON object")?;
        let mut out = Self {
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        };
        for (k, v) in obj {
            let x = v.as_f64().ok_or_else(|| format!("{k} is not a number"))?;
            if !(-2.0..=2.0).contains(&x) {
                return Err(format!("{k} is outside [-2, 2]"));
            }
            match k.as_str() {
                "presence_penalty" => out.presence_penalty = x as f32,
                "frequency_penalty" => out.frequency_penalty = x as f32,
                other => return Err(format!("unknown key {other}")),
            }
        }
        if out.presence_penalty == 0.0 && out.frequency_penalty == 0.0 {
            return Err("both penalties are zero".into());
        }
        Ok(out)
    }
}

/// What the engine does after a reasoning token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LoopAction {
    Continue,
    /// A loop was detected: switch the request to these penalties.
    Escalate(Escalation),
    /// The loop persists (or no escalation is configured): close reasoning.
    Close,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoopGuardConfig {
    pub enabled: bool,
    pub ngram: usize,
    pub window: usize,
    pub min_tokens: u32,
    pub threshold: f64,
    pub repeats: u8,
    pub escalate: Option<Escalation>,
}

impl Default for LoopGuardConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            ngram: NGRAM,
            window: WINDOW,
            min_tokens: MIN_TOKENS,
            threshold: THRESHOLD,
            repeats: REPEATS,
            escalate: None,
        }
    }
}

impl LoopGuardConfig {
    /// The defaults with the process environment applied.
    pub fn from_env() -> Self {
        Self::from_vars(|k| std::env::var(k).ok())
    }

    /// The defaults with `get` (an environment lookup) applied. A malformed
    /// override is reported on stderr and ignored.
    pub fn from_vars(get: impl Fn(&str) -> Option<String>) -> Self {
        let mut cfg = Self::default();
        if get(ENV).is_some_and(|v| v.trim() == "0") {
            cfg.enabled = false;
        }
        if let Some(raw) = get(THRESHOLD_ENV) {
            match raw.trim().parse::<f64>() {
                Ok(t) if t > 0.0 && t <= 1.0 => cfg.threshold = t,
                _ => eprintln!(
                    "tachyon: {THRESHOLD_ENV}={raw:?} is not in (0, 1], keeping {}",
                    cfg.threshold
                ),
            }
        }
        if let Some(raw) = get(WINDOW_ENV) {
            match raw.trim().parse::<usize>() {
                Ok(w) if (cfg.ngram..=MAX_WINDOW).contains(&w) => cfg.window = w,
                _ => eprintln!(
                    "tachyon: {WINDOW_ENV}={raw:?} is not in {}..={MAX_WINDOW}, keeping {}",
                    cfg.ngram, cfg.window
                ),
            }
        }
        if let Some(raw) = get(MIN_TOKENS_ENV) {
            match raw.trim().parse::<u32>() {
                Ok(m) if (1..=MAX_MIN_TOKENS).contains(&m) => cfg.min_tokens = m,
                _ => eprintln!(
                    "tachyon: {MIN_TOKENS_ENV}={raw:?} is not in 1..={MAX_MIN_TOKENS}, keeping {}",
                    cfg.min_tokens
                ),
            }
        }
        if let Some(raw) = get(ESCALATE_ENV).filter(|v| !v.trim().is_empty()) {
            match Escalation::parse(&raw) {
                Ok(e) => cfg.escalate = Some(e),
                Err(why) => eprintln!("tachyon: {ESCALATE_ENV}={raw:?} ignored: {why}"),
            }
        }
        cfg
    }

    pub fn json(&self) -> Value {
        json!({
            "enabled": self.enabled,
            "ngram": self.ngram,
            "window": self.window,
            "min_tokens": self.min_tokens,
            "threshold": self.threshold,
            "repeats": self.repeats,
            "escalate": self.escalate.map(|e| json!({
                "presence_penalty": e.presence_penalty,
                "frequency_penalty": e.frequency_penalty,
            })),
        })
    }
}

/// Per-request detector state. Memory grows by at most one map entry per
/// reasoning token, so it is bounded by the request's `max_tokens`.
pub struct LoopGuard {
    cfg: LoopGuardConfig,
    /// Seen positions the window needs: `ceil(threshold * window)`.
    need: usize,
    /// The last `ngram` tokens.
    recent: VecDeque<u32>,
    /// N-gram hash -> earlier occurrences, saturated at `repeats`.
    counts: HashMap<u64, u8>,
    /// Per window position: its n-gram had `repeats` earlier occurrences.
    flags: VecDeque<bool>,
    seen: usize,
    tokens: u32,
    /// Token count at which the request was escalated.
    escalated_at: Option<u32>,
}

impl LoopGuard {
    pub fn new(cfg: LoopGuardConfig) -> Self {
        Self {
            cfg,
            need: (cfg.threshold * cfg.window as f64).ceil() as usize,
            recent: VecDeque::with_capacity(cfg.ngram),
            counts: HashMap::new(),
            flags: VecDeque::with_capacity(cfg.window),
            seen: 0,
            tokens: 0,
            escalated_at: None,
        }
    }

    /// [`Self::push`] plus the escalation policy: the first detection
    /// escalates when configured; after that the loop must be detected again
    /// once a whole window has been written before reasoning is closed.
    pub fn step(&mut self, token: u32) -> LoopAction {
        if !self.push(token) {
            return LoopAction::Continue;
        }
        match (self.cfg.escalate, self.escalated_at) {
            (Some(e), None) => {
                self.escalated_at = Some(self.tokens);
                LoopAction::Escalate(e)
            }
            (_, Some(at)) if (self.tokens - at) < self.cfg.window as u32 => LoopAction::Continue,
            _ => LoopAction::Close,
        }
    }

    /// Observe the next reasoning token; true once the reasoning loops.
    pub fn push(&mut self, token: u32) -> bool {
        self.tokens += 1;
        if self.recent.len() == self.cfg.ngram {
            self.recent.pop_front();
        }
        self.recent.push_back(token);
        let hit = self.recent.len() == self.cfg.ngram && {
            let count = self.counts.entry(ngram_hash(&self.recent)).or_insert(0);
            let hit = *count >= self.cfg.repeats;
            *count = count.saturating_add(1).min(self.cfg.repeats);
            hit
        };
        let evicted = self.flags.len() == self.cfg.window && self.flags.pop_front() == Some(true);
        self.seen -= usize::from(evicted);
        self.flags.push_back(hit);
        self.seen += usize::from(hit);
        self.looping()
    }

    pub fn looping(&self) -> bool {
        self.tokens >= self.cfg.min_tokens
            && self.flags.len() == self.cfg.window
            && self.seen >= self.need
    }

    /// Seen share of the current window.
    pub fn fraction(&self) -> f64 {
        if self.flags.is_empty() {
            0.0
        } else {
            self.seen as f64 / self.flags.len() as f64
        }
    }

    pub fn window(&self) -> usize {
        self.cfg.window
    }

    pub fn tokens(&self) -> u32 {
        self.tokens
    }
}

/// 64-bit hash of an n-gram (splitmix64 steps). A collision only marks one
/// position as seen.
fn ngram_hash(tokens: &VecDeque<u32>) -> u64 {
    tokens
        .iter()
        .fold(0x9E37_79B9_7F4A_7C15, |h, &t| mix(h ^ u64::from(t)))
}

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// xorshift64*: deterministic test streams without a dependency.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// Token count at which the guard fires on `stream`, if it does.
    fn fires_at(cfg: LoopGuardConfig, stream: &[u32]) -> Option<usize> {
        let mut guard = LoopGuard::new(cfg);
        stream.iter().position(|&t| guard.push(t)).map(|i| i + 1)
    }

    fn random_tokens(rng: &mut Rng, len: usize) -> Vec<u32> {
        (0..len).map(|_| 1000 + rng.below(150_000) as u32).collect()
    }

    /// `prefix` fresh tokens, then `cycles` copies of a `period`-token cycle.
    fn cyclic(rng: &mut Rng, prefix: usize, period: usize, cycles: usize) -> Vec<u32> {
        let mut out = random_tokens(rng, prefix);
        let cycle = random_tokens(rng, period);
        for _ in 0..cycles {
            out.extend_from_slice(&cycle);
        }
        out
    }

    /// Text-like stream: phrases from a Zipf-weighted bank of 400 phrases of
    /// 2..12 tokens, joined by single random tokens. Short phrases recur all
    /// the time; long exact runs do not.
    fn prose(rng: &mut Rng, len: usize) -> Vec<u32> {
        let bank: Vec<Vec<u32>> = (0..400)
            .map(|_| {
                let n = 2 + rng.below(11) as usize;
                (0..n).map(|_| rng.below(6000) as u32).collect()
            })
            .collect();
        let weights: Vec<f64> = (1..=bank.len()).map(|r| 1.0 / r as f64).collect();
        let total: f64 = weights.iter().sum();
        let mut out = Vec::with_capacity(len + 16);
        while out.len() < len {
            let mut x = rng.below(1 << 30) as f64 / (1u64 << 30) as f64 * total;
            let pick = weights
                .iter()
                .position(|w| {
                    x -= w;
                    x <= 0.0
                })
                .unwrap_or(bank.len() - 1);
            out.extend_from_slice(&bank[pick]);
            out.push(rng.below(150_000) as u32);
        }
        out.truncate(len);
        out
    }

    #[test]
    fn exact_cycles_of_several_periods_fire() {
        let cfg = LoopGuardConfig::default();
        let mut rng = Rng(0x5EED);
        for period in [1, 7, 64, 300, 900] {
            let stream = cyclic(&mut rng, 1500, period, 12_000 / period);
            let at = fires_at(cfg, &stream).unwrap_or_else(|| panic!("period {period}"));
            // Third copy of the cycle, then 90% of a window of hits.
            let bound = (1500 + 2 * period + NGRAM + WINDOW).max(MIN_TOKENS as usize);
            assert!(at <= bound, "period {period}: fired at {at}, bound {bound}");
            assert!(at >= MIN_TOKENS as usize, "period {period}: fired at {at}");
        }
    }

    #[test]
    fn near_exact_cycles_fire() {
        let cfg = LoopGuardConfig::default();
        let mut rng = Rng(0xC0FFEE);
        for (period, edits) in [(200, 1), (500, 2), (900, 3)] {
            let mut stream = random_tokens(&mut rng, 1000);
            let cycle = random_tokens(&mut rng, period);
            for _ in 0..40 {
                let mut c = cycle.clone();
                for _ in 0..edits {
                    let i = rng.below(period as u64) as usize;
                    c[i] = rng.below(150_000) as u32;
                }
                stream.extend_from_slice(&c);
            }
            let at = fires_at(cfg, &stream);
            assert!(
                at.is_some_and(|a| a <= 1000 + 8 * period + WINDOW),
                "period {period}, {edits} edits per cycle: {at:?}"
            );
        }
    }

    #[test]
    fn non_repetitive_streams_do_not_fire() {
        let cfg = LoopGuardConfig::default();
        let mut rng = Rng(42);
        let stream = random_tokens(&mut rng, 30_000);
        assert_eq!(fires_at(cfg, &stream), None);

        let text = prose(&mut rng, 30_000);
        let mut guard = LoopGuard::new(cfg);
        let mut max = 0.0f64;
        for &t in &text {
            assert!(!guard.push(t));
            max = max.max(guard.fraction());
        }
        assert!(max < 0.5, "prose-like stream reached {max}");
    }

    #[test]
    fn one_rewrite_of_a_long_draft_does_not_fire() {
        let mut rng = Rng(7);
        let mut stream = prose(&mut rng, 3000);
        let draft = stream[500..2500].to_vec();
        stream.extend_from_slice(&draft);
        stream.extend(prose(&mut rng, 2000));
        assert_eq!(fires_at(LoopGuardConfig::default(), &stream), None);
        // The same draft written a third time is a loop.
        stream.extend_from_slice(&draft);
        assert!(fires_at(LoopGuardConfig::default(), &stream).is_some());
    }

    #[test]
    fn short_reasoning_never_fires() {
        let mut rng = Rng(9);
        let stream = cyclic(&mut rng, 0, 50, (MIN_TOKENS as usize - 1) / 50);
        assert!(stream.len() < MIN_TOKENS as usize);
        let mut guard = LoopGuard::new(LoopGuardConfig::default());
        for &t in &stream {
            assert!(!guard.push(t));
        }
        assert!(guard.fraction() > 0.9);
        // The next cycle token reaches the minimum and fires.
        let mut more = stream.clone();
        more.extend_from_slice(&stream[..60]);
        assert_eq!(
            fires_at(LoopGuardConfig::default(), &more),
            Some(MIN_TOKENS as usize)
        );
    }

    #[test]
    fn environment_switches_and_overrides() {
        let vars = |pairs: &'static [(&'static str, &'static str)]| {
            move |k: &str| {
                pairs
                    .iter()
                    .find(|(n, _)| *n == k)
                    .map(|(_, v)| v.to_string())
            }
        };
        assert_eq!(
            LoopGuardConfig::from_vars(vars(&[])),
            LoopGuardConfig::default()
        );
        assert!(LoopGuardConfig::from_vars(vars(&[])).enabled);
        assert!(!LoopGuardConfig::from_vars(vars(&[(ENV, "0")])).enabled);
        assert!(LoopGuardConfig::from_vars(vars(&[(ENV, "1")])).enabled);
        let cfg = LoopGuardConfig::from_vars(vars(&[(THRESHOLD_ENV, "0.75"), (WINDOW_ENV, "512")]));
        assert_eq!((cfg.threshold, cfg.window), (0.75, 512));
        let cfg = LoopGuardConfig::from_vars(vars(&[(THRESHOLD_ENV, "1.5"), (WINDOW_ENV, "4")]));
        assert_eq!((cfg.threshold, cfg.window), (THRESHOLD, WINDOW));
        let cfg = LoopGuardConfig::from_vars(vars(&[(MIN_TOKENS_ENV, " 1024 ")]));
        assert_eq!(cfg.min_tokens, 1024);
        assert_eq!(cfg.json()["min_tokens"], 1024);
        for bad in ["0", "-5", "1.5", "lots", "", "1048577"] {
            let get = move |k: &str| (k == MIN_TOKENS_ENV).then(|| bad.to_string());
            let cfg = LoopGuardConfig::from_vars(get);
            assert_eq!(cfg.min_tokens, MIN_TOKENS, "{bad:?}");
        }
    }

    /// Offline check over real reasoning: `TACHYON_LOOP_GUARD_SCAN=FILE`
    /// holds one stream per line as `label<TAB>id id id ...`; prints where the
    /// default guard fires and the largest fraction once past the minimum.
    #[test]
    #[ignore]
    fn offline_scan() {
        let path = std::env::var("TACHYON_LOOP_GUARD_SCAN").expect("TACHYON_LOOP_GUARD_SCAN");
        for line in std::fs::read_to_string(path).unwrap().lines() {
            let (label, ids) = line.split_once('\t').unwrap();
            let ids: Vec<u32> = ids.split(' ').map(|t| t.parse().unwrap()).collect();
            let mut guard = LoopGuard::new(LoopGuardConfig::default());
            let (mut fired, mut max) = (None, 0.0f64);
            for &t in &ids {
                if guard.push(t) && fired.is_none() {
                    fired = Some(guard.tokens());
                }
                if guard.tokens() >= MIN_TOKENS {
                    max = max.max(guard.fraction());
                }
            }
            println!("{label}\t{}\t{fired:?}\t{max:.4}", ids.len());
        }
    }

    fn escalating() -> LoopGuardConfig {
        LoopGuardConfig {
            escalate: Some(Escalation {
                presence_penalty: 1.5,
                frequency_penalty: 0.0,
            }),
            ..LoopGuardConfig::default()
        }
    }

    /// Every non-`Continue` result of `step` over `stream`, with the token
    /// count it came at.
    fn actions(cfg: LoopGuardConfig, stream: &[u32]) -> Vec<(u32, LoopAction)> {
        let mut guard = LoopGuard::new(cfg);
        stream
            .iter()
            .filter_map(|&t| match guard.step(t) {
                LoopAction::Continue => None,
                a => Some((guard.tokens(), a)),
            })
            .collect()
    }

    #[test]
    fn without_escalation_a_loop_closes_at_once() {
        let mut rng = Rng(21);
        let stream = cyclic(&mut rng, 1500, 100, 40);
        let plain = actions(LoopGuardConfig::default(), &stream);
        assert_eq!(plain[0].1, LoopAction::Close);
        assert_eq!(
            plain[0].0 as usize,
            fires_at(LoopGuardConfig::default(), &stream).unwrap()
        );
    }

    #[test]
    fn a_persistent_loop_escalates_once_then_closes_a_window_later() {
        let mut rng = Rng(22);
        let stream = cyclic(&mut rng, 1500, 100, 80);
        let got = actions(escalating(), &stream);
        let e = escalating().escalate.unwrap();
        let first = fires_at(LoopGuardConfig::default(), &stream).unwrap() as u32;
        assert_eq!(got[0], (first, LoopAction::Escalate(e)));
        assert_eq!(got[1], (first + WINDOW as u32, LoopAction::Close));
        assert!(got[2..].iter().all(|a| a.1 == LoopAction::Close), "{got:?}");
        let escalations = got.iter().filter(|a| matches!(a.1, LoopAction::Escalate(_)));
        assert_eq!(escalations.count(), 1);
    }

    #[test]
    fn a_loop_that_breaks_after_escalation_is_not_closed() {
        let mut rng = Rng(23);
        let mut stream = cyclic(&mut rng, 1500, 100, 40);
        let first = fires_at(LoopGuardConfig::default(), &stream).unwrap();
        stream.truncate(first + 20);
        stream.extend(random_tokens(&mut rng, 3 * WINDOW));
        let got = actions(escalating(), &stream);
        assert_eq!(got.len(), 1, "{got:?}");
        assert!(matches!(got[0].1, LoopAction::Escalate(_)));
    }

    #[test]
    fn a_second_loop_closes_without_a_second_escalation() {
        let mut rng = Rng(24);
        let mut stream = cyclic(&mut rng, 1500, 100, 40);
        let first = fires_at(LoopGuardConfig::default(), &stream).unwrap();
        stream.truncate(first + 20);
        stream.extend(random_tokens(&mut rng, 2 * WINDOW));
        stream.extend(cyclic(&mut rng, 0, 120, 40));
        let got = actions(escalating(), &stream);
        assert!(matches!(got[0].1, LoopAction::Escalate(_)));
        assert_eq!(got[1].1, LoopAction::Close);
        assert!(got[1].0 as usize > first + 2 * WINDOW);
    }

    #[test]
    fn escalate_environment_value() {
        let get = |v: &'static str| move |k: &str| (k == ESCALATE_ENV).then(|| v.to_string());
        let ok = LoopGuardConfig::from_vars(get(r#"{"presence_penalty":1.5}"#));
        assert_eq!(
            ok.escalate,
            Some(Escalation {
                presence_penalty: 1.5,
                frequency_penalty: 0.0
            })
        );
        let both = LoopGuardConfig::from_vars(get(
            r#"{"presence_penalty":1,"frequency_penalty":0.5}"#,
        ));
        assert_eq!(both.escalate.map(|e| e.frequency_penalty), Some(0.5));
        for bad in [
            "",
            "1.5",
            "{}",
            r#"{"presence_penalty":0}"#,
            r#"{"presence_penalty":3}"#,
            r#"{"presence":1}"#,
            "{",
        ] {
            assert_eq!(LoopGuardConfig::from_vars(get(bad)).escalate, None, "{bad}");
        }
        assert_eq!(ok.json()["escalate"]["presence_penalty"], 1.5);
        assert!(LoopGuardConfig::default().json()["escalate"].is_null());
    }

    #[test]
    fn a_lower_minimum_fires_sooner() {
        let mut rng = Rng(12);
        let stream = cyclic(&mut rng, 0, 50, 80);
        assert_eq!(
            fires_at(LoopGuardConfig::default(), &stream),
            Some(MIN_TOKENS as usize)
        );
        let cfg = LoopGuardConfig {
            min_tokens: 1200,
            ..LoopGuardConfig::default()
        };
        assert_eq!(fires_at(cfg, &stream), Some(1200));
    }

    #[test]
    fn a_smaller_window_fires_sooner() {
        let mut rng = Rng(11);
        let stream = cyclic(&mut rng, 3000, 100, 60);
        let full = fires_at(LoopGuardConfig::default(), &stream).unwrap();
        let cfg = LoopGuardConfig {
            window: 256,
            ..LoopGuardConfig::default()
        };
        let small = fires_at(cfg, &stream).unwrap();
        assert!(small < full, "{small} vs {full}");
    }
}
