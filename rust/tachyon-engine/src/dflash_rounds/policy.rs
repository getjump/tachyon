//! The round policy of DFlash 2: how wide a round verifies, which proposals
//! it keeps, when it copies instead of drafting and when it gives up.
//!
//! Every part is behind its own switch and off by default; with none set a
//! round is the fixed-width round. The policy only chooses what the target
//! verifies, so it never changes the output (the exactness gate holds for
//! every combination).
//!
//! | switch | part | idea from |
//! |---|---|---|
//! | `TACHYON_DFLASH_WIDTH` | verification width (`next` plus proposals) | oMLX `speculative/dflash/__init__.py` |
//! | `TACHYON_DFLASH_ADAPTIVE=1`, `TACHYON_DFLASH_COST` | width per round from m(W) and the running per-position acceptance | oMLX `depth.py` |
//! | `TACHYON_DFLASH_CONF_CUM=<p>` | cut the block before the first proposal whose cumulative pick probability is below `p` | this project: the path probability of a drafted chain |
//! | `TACHYON_DFLASH_CONF=<p>` | cut the block at the first proposal the draft holds below `p` | Strata `--draft-conf` |
//! | `TACHYON_DFLASH_GIVEUP=<n>` | plain steps after `n` zero-accept rounds or a per-token cost above plain's, with re-probes | dmlx `engine_loop.zig` give-up |
//! | `TACHYON_DFLASH_NGRAM=<order>` | verify a copied continuation instead of drafting | dmlx copy chain, Splash LookupIndex |
//!
//! Written from the projects' public descriptions, not from their code.

use std::collections::VecDeque;

use crate::spec::{CostModel, NgramProposer, PositionStats, choose_gamma};

/// m(W) in plain op-path steps for W = 2..8 and the draft's cost per round
/// (`TACHYON_DFLASH_COST` overrides; `qwen4_dflash --cost` prints a measured
/// line for it).
pub const DEFAULT_COST: &str = "1.15,1.31,1.46,1.55,1.64,1.73,1.82;0.39";

/// The give-up guard's parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct GiveUp {
    /// Consecutive zero-accept rounds that end speculation for a while.
    pub zero_rounds: usize,
    /// Per-token cost over plain's that ends it; 0 disables the cost test
    /// (and the calibration steps it needs).
    pub loss_ratio: f64,
    /// Rounds before the cost test may fire.
    pub min_rounds: usize,
    /// Plain tokens after the first give-up; doubles per failed probe.
    pub hold: usize,
    pub max_hold: usize,
    /// Plain steps at the start of a request that measure plain's cost.
    pub calibrate: usize,
}

impl GiveUp {
    pub fn new(zero_rounds: usize) -> Self {
        Self {
            zero_rounds: zero_rounds.max(1),
            loss_ratio: 1.15,
            min_rounds: 16,
            hold: 64,
            max_hold: 1024,
            calibrate: 4,
        }
    }
}

/// Copy-chain parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct CopyConfig {
    /// Key length in tokens.
    pub order: usize,
    /// Shortest copied continuation worth verifying instead of drafting.
    pub min_len: usize,
    /// Rounds without copying after a copy whose first token missed.
    pub cooldown: usize,
}

/// What the policy does.
#[derive(Clone, Debug, PartialEq)]
pub struct PolicyConfig {
    /// Most rows a round verifies (`next` plus proposals).
    pub width: usize,
    /// Choose the width per round from `cost` and the acceptance seen so far.
    pub adaptive: bool,
    /// m(W) and the draft's cost per round, for the adaptive width.
    pub cost: CostModel,
    /// Cut the block before the first proposal the draft holds below this.
    pub conf: Option<f32>,
    /// Cut the block before the first proposal whose cumulative pick
    /// probability (the product up to it) falls below this.
    pub conf_cum: Option<f32>,
    pub giveup: Option<GiveUp>,
    pub copy: Option<CopyConfig>,
}

impl PolicyConfig {
    /// Fixed-width rounds, no other part.
    pub fn fixed(width: usize) -> Self {
        Self {
            width: width.max(2),
            adaptive: false,
            cost: CostModel::parse(DEFAULT_COST).expect("default cost parses"),
            conf: None,
            conf_cum: None,
            giveup: None,
            copy: None,
        }
    }

    /// The switches above over `get`, with `width` the default width.
    pub fn from_lookup(get: &dyn Fn(&str) -> Option<String>, width: usize) -> Self {
        let num = |k: &str| get(k).and_then(|v| v.trim().parse::<f64>().ok());
        let mut cfg = Self::fixed(width);
        cfg.adaptive = get("TACHYON_DFLASH_ADAPTIVE").is_some_and(|v| v.trim() == "1");
        if let Some(cost) = get("TACHYON_DFLASH_COST").and_then(|v| CostModel::parse(&v)) {
            cfg.cost = cost;
        }
        cfg.conf = num("TACHYON_DFLASH_CONF")
            .filter(|p| *p > 0.0)
            .map(|p| p as f32);
        cfg.conf_cum = num("TACHYON_DFLASH_CONF_CUM")
            .filter(|p| *p > 0.0)
            .map(|p| p as f32);
        if let Some(n) = num("TACHYON_DFLASH_GIVEUP").filter(|n| *n >= 1.0) {
            let mut g = GiveUp::new(n as usize);
            if let Some(r) = num("TACHYON_DFLASH_GIVEUP_RATIO").filter(|r| *r >= 0.0) {
                g.loss_ratio = r;
            }
            if let Some(h) = num("TACHYON_DFLASH_GIVEUP_HOLD").filter(|h| *h >= 1.0) {
                g.hold = h as usize;
                g.max_hold = g.max_hold.max(g.hold);
            }
            if g.loss_ratio == 0.0 {
                g.calibrate = 0;
            }
            cfg.giveup = Some(g);
        }
        if let Some(order) = num("TACHYON_DFLASH_NGRAM").filter(|n| *n >= 1.0) {
            cfg.copy = Some(CopyConfig {
                order: order as usize,
                min_len: num("TACHYON_DFLASH_NGRAM_MIN").map_or(3, |v| v.max(1.0) as usize),
                cooldown: num("TACHYON_DFLASH_NGRAM_COOLDOWN").map_or(8, |v| v as usize),
            });
        }
        cfg
    }

    pub fn from_env(width: usize) -> Self {
        Self::from_lookup(&|k| std::env::var(k).ok(), width)
    }
}

/// What a round does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Plan {
    /// One plain target step, no draft.
    Plain,
    /// Verify `width` rows: with `copy`, those proposals instead of the draft's.
    Round { width: usize, copy: Option<Vec<u32>> },
}

/// What the policy did, for a bench.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PolicyCounters {
    pub plain_steps: u64,
    pub drafted_rounds: u64,
    pub copy_rounds: u64,
    pub copy_proposed: u64,
    pub copy_accepted: u64,
    pub cut_rounds: u64,
    pub holds: u64,
    /// Rounds per verification width, index = width.
    pub widths: Vec<u64>,
}

#[derive(Debug)]
struct Guard {
    cfg: GiveUp,
    zero_streak: usize,
    calibrate_left: usize,
    /// Plain tokens still to take before the next probe.
    hold_left: usize,
    hold_now: usize,
    plain_secs: VecDeque<f64>,
    win_secs: f64,
    win_tokens: usize,
    win_rounds: usize,
}

impl Guard {
    fn new(cfg: GiveUp) -> Self {
        Self {
            zero_streak: 0,
            calibrate_left: cfg.calibrate,
            hold_left: 0,
            hold_now: cfg.hold,
            plain_secs: VecDeque::new(),
            win_secs: 0.0,
            win_tokens: 0,
            win_rounds: 0,
            cfg,
        }
    }

    /// The median of the last plain steps, seconds.
    fn plain(&self) -> Option<f64> {
        if self.plain_secs.is_empty() {
            return None;
        }
        let mut v: Vec<f64> = self.plain_secs.iter().copied().collect();
        v.sort_by(f64::total_cmp);
        Some(v[v.len() / 2])
    }

    fn give_up(&mut self) {
        self.hold_left = self.hold_now;
        self.hold_now = (self.hold_now * 2).min(self.cfg.max_hold);
        self.zero_streak = self.cfg.zero_rounds - 1;
        self.win_secs = 0.0;
        self.win_tokens = 0;
        self.win_rounds = 0;
    }
}

/// The round policy: [`PolicyConfig`] and what it learns from the rounds.
pub struct RoundPolicy {
    cfg: PolicyConfig,
    /// Acceptance per position of the drafter's rounds, decayed.
    rates: PositionStats,
    adaptive_cost: CostModel,
    proposer: Option<NgramProposer>,
    /// Committed tokens, then `next` while a round runs (copy chains only).
    history: Vec<u32>,
    scratch: Vec<u32>,
    park: usize,
    guard: Option<Guard>,
    counters: PolicyCounters,
}

impl RoundPolicy {
    pub fn new(cfg: PolicyConfig) -> Self {
        let adaptive_cost = CostModel {
            verify: cfg.cost.verify.iter().map(|m| m + cfg.cost.draft).collect(),
            draft: 0.0,
        };
        let proposer = cfg
            .copy
            .as_ref()
            .and_then(|c| NgramProposer::new(c.order, cfg.width - 1).ok());
        let guard = cfg.giveup.clone().map(Guard::new);
        Self {
            rates: PositionStats::new(0.97),
            adaptive_cost,
            proposer,
            history: Vec::new(),
            scratch: Vec::new(),
            park: 0,
            guard,
            counters: PolicyCounters::default(),
            cfg,
        }
    }

    pub fn fixed(width: usize) -> Self {
        Self::new(PolicyConfig::fixed(width))
    }

    pub fn config(&self) -> &PolicyConfig {
        &self.cfg
    }

    pub fn counters(&self) -> &PolicyCounters {
        &self.counters
    }

    pub fn set_width(&mut self, width: usize, block: usize) {
        self.cfg.width = width.clamp(2, block.max(2));
        if let Some(c) = &self.cfg.copy {
            self.proposer = NgramProposer::new(c.order, self.cfg.width - 1).ok();
        }
    }

    /// A new request: its prompt is the copy history, nothing is learned yet.
    pub fn reset(&mut self, prompt: &[u32]) {
        self.history.clear();
        if self.proposer.is_some() {
            self.history.extend_from_slice(prompt);
        }
        self.rates = PositionStats::new(0.97);
        self.park = 0;
        self.counters = PolicyCounters::default();
        if let Some(g) = &mut self.guard {
            *g = Guard::new(g.cfg.clone());
        }
    }

    /// The cut of `proposals` by the draft's confidence in each.
    pub fn cut(&mut self, proposals: &mut Vec<u32>, confidence: &[f32]) {
        let mut cut = proposals.len();
        if let Some(min) = self.cfg.conf {
            if let Some(j) = confidence.iter().position(|&p| p < min) {
                cut = cut.min(j.max(1));
            }
        }
        if let Some(min) = self.cfg.conf_cum {
            let mut cum = 1.0f32;
            if let Some(j) = confidence.iter().position(|&p| {
                cum *= p;
                cum < min
            }) {
                cut = cut.min(j.max(1));
            }
        }
        if cut < proposals.len() {
            proposals.truncate(cut);
            self.counters.cut_rounds += 1;
        }
    }

    fn width(&self) -> usize {
        if !self.cfg.adaptive {
            return self.cfg.width;
        }
        let (gamma, _) = choose_gamma(
            &self.rates,
            &self.adaptive_cost,
            self.cfg.width - 1,
            0.7,
            3.0,
        );
        gamma + 1
    }

    /// Plan the round that starts with `next` (the token the caller passed).
    pub fn begin(&mut self, next: u32) -> Plan {
        if self.proposer.is_some() {
            self.history.push(next);
        }
        if let Some(g) = &mut self.guard {
            if g.calibrate_left > 0 {
                g.calibrate_left -= 1;
                return Plan::Plain;
            }
            if g.hold_left > 0 {
                g.hold_left -= 1;
                return Plan::Plain;
            }
        }
        let mut width = self.width();
        let mut copy = None;
        if let (Some(p), Some(c)) = (&self.proposer, &self.cfg.copy) {
            if self.park > 0 {
                self.park -= 1;
            } else {
                p.propose_into(&self.history, &mut self.scratch);
                if self.scratch.len() >= c.min_len {
                    self.scratch.truncate(self.cfg.width - 1);
                    width = self.scratch.len() + 1;
                    copy = Some(self.scratch.clone());
                }
            }
        }
        Plan::Round { width, copy }
    }

    /// A plain step took `secs`.
    pub fn after_plain(&mut self, secs: f64) {
        self.counters.plain_steps += 1;
        if let Some(g) = &mut self.guard {
            g.plain_secs.push_back(secs);
            if g.plain_secs.len() > 8 {
                g.plain_secs.pop_front();
            }
        }
    }

    /// A round verified `proposals`, accepted the first `accepted` and emitted
    /// `accepted + 1` tokens in `secs`; `copied` when the proposals were a copy.
    pub fn after_round(&mut self, proposals: &[u32], accepted: usize, copied: bool, secs: f64) {
        let gamma = proposals.len();
        if self.counters.widths.len() <= gamma + 1 {
            self.counters.widths.resize(gamma + 2, 0);
        }
        self.counters.widths[gamma + 1] += 1;
        if self.proposer.is_some() {
            self.history.extend_from_slice(&proposals[..accepted]);
        }
        if copied {
            self.counters.copy_rounds += 1;
            self.counters.copy_proposed += gamma as u64;
            self.counters.copy_accepted += accepted as u64;
            if accepted == 0 {
                self.park = self.cfg.copy.as_ref().map_or(0, |c| c.cooldown);
            }
        } else {
            self.counters.drafted_rounds += 1;
            if gamma > 0 {
                self.rates.record(gamma, accepted);
            }
        }
        if let Some(g) = &mut self.guard {
            if accepted == 0 {
                g.zero_streak += 1;
            } else {
                g.zero_streak = 0;
                g.hold_now = g.cfg.hold;
            }
            g.win_secs += secs;
            g.win_tokens += accepted + 1;
            g.win_rounds += 1;
            let slow = g.cfg.loss_ratio > 0.0
                && g.win_rounds >= g.cfg.min_rounds
                && g.plain().is_some_and(|p| {
                    g.win_secs / g.win_tokens as f64 > g.cfg.loss_ratio * p
                });
            if g.zero_streak >= g.cfg.zero_rounds || slow {
                g.give_up();
                self.counters.holds += 1;
            }
        }
    }
}
