//! Round logic against a toy target: a deterministic next-token function of
//! the history, a scripted draft, and a driver that consumes tokens the way
//! `ModelGraph` hands them out.

use std::collections::VecDeque;

use super::*;
use crate::spec::CostModel;

const VOCAB: u32 = 61;

/// The toy "model": the greedy token after `history`.
fn next_token(history: &[u32]) -> u32 {
    let n = history.len();
    let a = history[n - 1] as u64;
    let b = if n > 1 { history[n - 2] as u64 } else { 3 };
    ((a * 31 + b * 17 + n as u64 * 5 + 7) % VOCAB as u64) as u32
}

type NextFn = fn(&[u32]) -> u32;

/// A target whose next token depends on the last one only: its text repeats
/// within a few tokens, which copy chains exploit.
fn cyclic_token(history: &[u32]) -> u32 {
    (history[history.len() - 1] * 3 + 1) % 13
}

fn plain(prompt: &[u32], eos: Option<u32>, max: usize) -> Vec<u32> {
    plain_with(next_token, prompt, eos, max)
}

fn plain_with(f: NextFn, prompt: &[u32], eos: Option<u32>, max: usize) -> Vec<u32> {
    let mut h = prompt.to_vec();
    let mut out = Vec::new();
    while out.len() < max {
        let t = f(&h);
        out.push(t);
        if Some(t) == eos {
            break;
        }
        h.push(t);
    }
    out
}

/// Committed positions, one `(position, token)` row each as the "capture".
struct Toy {
    committed: Vec<u32>,
    /// Committed positions before the last verification.
    base: usize,
    verifies: usize,
    plains: usize,
    f: NextFn,
}

impl RoundTarget for Toy {
    type Aux = Vec<(usize, u32)>;

    fn plain(&mut self, token: u32) -> R<(u32, Self::Aux)> {
        self.plains += 1;
        let at = self.committed.len();
        self.base = at;
        self.committed.push(token);
        Ok(((self.f)(&self.committed), vec![(at, token)]))
    }

    fn verify(&mut self, ids: &[u32]) -> R<(Vec<u32>, Self::Aux)> {
        self.base = self.committed.len();
        self.verifies += 1;
        self.committed.extend_from_slice(ids);
        let greedy = (0..ids.len())
            .map(|i| (self.f)(&self.committed[..self.base + i + 1]))
            .collect();
        let aux = ids
            .iter()
            .enumerate()
            .map(|(i, &t)| (self.base + i, t))
            .collect();
        Ok((greedy, aux))
    }

    fn keep(&mut self, keep: usize) -> R<()> {
        self.committed.truncate(self.base + keep);
        Ok(())
    }

    fn trim(&self, aux: &Self::Aux, keep: usize) -> R<Self::Aux> {
        Ok(aux[..keep].to_vec())
    }
}

/// A draft that knows the toy model and the tokens it was given, and gets
/// proposal `j` right when `script(round, j)` says so.
struct ToyDraft {
    history: Vec<u32>,
    round: usize,
    block: usize,
    script: Box<dyn Fn(usize, usize) -> bool>,
    f: NextFn,
    /// The confidence the draft reports for proposal `j`.
    conf: Box<dyn Fn(usize) -> f32>,
    last_conf: Vec<f32>,
    proposes: usize,
}

impl RoundDraft<Vec<(usize, u32)>> for ToyDraft {
    fn context_len(&self) -> usize {
        self.history.len()
    }

    fn propose(&mut self, anchor: u32) -> R<Vec<u32>> {
        let mut h = self.history.clone();
        h.push(anchor);
        let mut out = Vec::new();
        for j in 0..self.block - 1 {
            let right = (self.f)(&h);
            let t = if (self.script)(self.round, j) {
                right
            } else {
                (right + 1) % VOCAB
            };
            out.push(t);
            h.push(t);
        }
        self.last_conf = (0..out.len()).map(|j| (self.conf)(j)).collect();
        self.round += 1;
        self.proposes += 1;
        Ok(out)
    }

    fn confidence(&self) -> &[f32] {
        &self.last_conf
    }

    fn append(&mut self, aux: &Vec<(usize, u32)>) -> R<()> {
        for &(pos, token) in aux {
            if pos != self.history.len() {
                return Err(Error::Mlx(format!(
                    "context row at {pos}, expected {}",
                    self.history.len()
                )));
            }
            self.history.push(token);
        }
        Ok(())
    }
}

struct Run {
    out: Vec<u32>,
    target: Toy,
    draft_proposes: usize,
    rounds: usize,
    emitted: Vec<usize>,
    stats: PositionStats,
    policy: RoundPolicy,
}

/// `ModelGraph`'s consumption of rounds: the caller receives a token, stops
/// at `eos` or `max`, else passes it back; a stop leaves the unpassed rest of
/// the last round, which settles the target to the passed positions.
fn generate(
    prompt: &[u32],
    eos: Option<u32>,
    max: usize,
    width: usize,
    script: impl Fn(usize, usize) -> bool + 'static,
) -> Run {
    generate_with(
        next_token,
        RoundPolicy::fixed(width),
        prompt,
        eos,
        max,
        |_| 1.0,
        script,
    )
}

fn generate_with(
    f: NextFn,
    mut policy: RoundPolicy,
    prompt: &[u32],
    eos: Option<u32>,
    max: usize,
    conf: impl Fn(usize) -> f32 + 'static,
    script: impl Fn(usize, usize) -> bool + 'static,
) -> Run {
    let mut target = Toy {
        committed: prompt.to_vec(),
        base: 0,
        verifies: 0,
        plains: 0,
        f,
    };
    let mut draft = ToyDraft {
        history: prompt.to_vec(),
        round: 0,
        block: 8,
        script: Box::new(script),
        f,
        conf: Box::new(conf),
        last_conf: Vec::new(),
        proposes: 0,
    };
    policy.reset(prompt);
    let mut stats = PositionStats::new(1.0);
    let mut timing = RoundTiming::default();
    let mut tok = f(prompt);
    let (mut queue, mut held, mut ahead) = (VecDeque::new(), 0usize, 0usize);
    let (mut out, mut rounds, mut emitted_lens) = (Vec::new(), 0, Vec::new());
    loop {
        out.push(tok);
        if Some(tok) == eos || out.len() >= max {
            break;
        }
        if let Some(q) = queue.pop_front() {
            ahead -= 1;
            tok = q;
            continue;
        }
        let emitted = run_round_with(
            &mut policy,
            &mut target,
            &mut draft,
            tok,
            &mut stats,
            &mut timing,
        )
        .unwrap();
        // The invariant between rounds: the draft's context is the target's.
        assert_eq!(draft.context_len(), target.committed.len());
        assert_eq!(draft.history, target.committed);
        rounds += 1;
        emitted_lens.push(emitted.len());
        held = emitted.len();
        ahead = held - 1;
        queue = emitted[1..].iter().copied().collect();
        tok = emitted[0];
    }
    if held > 0 {
        let keep = (held - ahead).max(1);
        target.keep(keep.min(held)).unwrap();
    }
    Run {
        out,
        target,
        draft_proposes: draft.proposes,
        rounds,
        emitted: emitted_lens,
        stats,
        policy,
    }
}

const PROMPT: [u32; 5] = [3, 9, 27, 4, 11];

fn assert_matches_plain(run: &Run, eos: Option<u32>, max: usize) {
    assert_matches_plain_with(next_token, run, eos, max);
}

fn assert_matches_plain_with(f: NextFn, run: &Run, eos: Option<u32>, max: usize) {
    let want = plain_with(f, &PROMPT, eos, max);
    assert_eq!(
        run.out, want,
        "speculative output differs from plain greedy"
    );
    // The cache holds the prompt and every token the caller passed.
    let mut cache = PROMPT.to_vec();
    cache.extend_from_slice(&want[..want.len() - 1]);
    assert_eq!(run.target.committed, cache, "target cache after settle");
}

#[test]
fn every_accuracy_pattern_equals_plain_greedy() {
    let scripts: Vec<(&str, Box<dyn Fn(usize, usize) -> bool>)> = vec![
        ("all right", Box::new(|_, _| true)),
        ("all wrong", Box::new(|_, _| false)),
        ("first only", Box::new(|_, j| j == 0)),
        ("alternate", Box::new(|r, j| (r + j) % 2 == 0)),
        ("cut at r mod 8", Box::new(|r, j| j < r % 8)),
        ("hash", Box::new(|r, j| (r * 7 + j * 13 + r * j) % 5 < 3)),
    ];
    for (name, script) in scripts {
        let script = std::rc::Rc::new(script);
        for max in [1, 2, 7, 8, 9, 40, 200] {
            for width in [2, 5, 8] {
                let s = script.clone();
                let run = generate(&PROMPT, None, max, width, move |r, j| s(r, j));
                assert_eq!(run.out.len(), max, "{name}");
                assert_matches_plain(&run, None, max);
            }
        }
    }
}

#[test]
fn all_rejected_emits_one_token_a_round_and_all_accepted_a_full_block() {
    let run = generate(&PROMPT, None, 30, 8, |_, _| false);
    assert!(run.emitted.iter().all(|&n| n == 1), "{:?}", run.emitted);
    assert_eq!(run.rounds, 29);
    assert_eq!(run.stats.tokens_per_round(), Some(1.0));
    let run = generate(&PROMPT, None, 30, 8, |_, _| true);
    assert!(run.emitted.iter().all(|&n| n == 8), "{:?}", run.emitted);
    assert_eq!(run.stats.tokens_per_round(), Some(8.0));
    assert_matches_plain(&run, None, 30);
}

#[test]
fn eos_inside_a_block_stops_and_settles() {
    let want = plain(&PROMPT, None, 60);
    // Every token that occurs mid-stream is an EOS somewhere inside a block.
    for stop in 1..40 {
        let eos = want[stop];
        let first = want.iter().position(|&t| t == eos).unwrap();
        let run = generate(&PROMPT, Some(eos), 100, 8, |r, j| (r + j) % 3 != 0);
        assert_eq!(run.out.len(), first + 1);
        assert_matches_plain(&run, Some(eos), 100);
        let run = generate(&PROMPT, Some(eos), 100, 8, |_, _| true);
        assert_matches_plain(&run, Some(eos), 100);
    }
}

#[test]
fn max_tokens_inside_a_block_settles_to_the_passed_tokens() {
    for max in 1..30 {
        let run = generate(&PROMPT, None, max, 8, |_, _| true);
        assert_eq!(run.out.len(), max);
        assert_matches_plain(&run, None, max);
    }
}

#[test]
fn a_draft_row_out_of_place_is_refused() {
    let mut d = ToyDraft {
        history: vec![1, 2],
        round: 0,
        block: 8,
        script: Box::new(|_, _| true),
        f: next_token,
        conf: Box::new(|_| 1.0),
        last_conf: Vec::new(),
        proposes: 0,
    };
    assert!(d.append(&vec![(3, 9)]).is_err());
    assert!(d.append(&vec![(2, 9)]).is_ok());
}

fn policy(f: impl FnOnce(&mut PolicyConfig)) -> RoundPolicy {
    let mut cfg = PolicyConfig::fixed(8);
    f(&mut cfg);
    RoundPolicy::new(cfg)
}

fn run_with(
    f: NextFn,
    policy: RoundPolicy,
    max: usize,
    conf: impl Fn(usize) -> f32 + 'static,
    script: impl Fn(usize, usize) -> bool + 'static,
) -> Run {
    generate_with(f, policy, &PROMPT, None, max, conf, script)
}

#[test]
fn every_policy_part_keeps_the_output_plain_greedy() {
    let scripts: Vec<Box<dyn Fn(usize, usize) -> bool>> = vec![
        Box::new(|_, _| true),
        Box::new(|_, _| false),
        Box::new(|r, j| (r + j) % 2 == 0),
        Box::new(|r, j| (r * 7 + j * 13 + r * j) % 5 < 3),
    ];
    for script in scripts {
        let script = std::rc::Rc::new(script);
        for f in [next_token as NextFn, cyclic_token as NextFn] {
            for max in [1, 9, 40, 120] {
                let parts: Vec<RoundPolicy> = vec![
                    policy(|c| c.adaptive = true),
                    policy(|c| c.conf = Some(0.5)),
                    policy(|c| {
                        let mut g = GiveUp::new(3);
                        g.calibrate = 2;
                        g.hold = 5;
                        c.giveup = Some(g);
                    }),
                    policy(|c| {
                        c.copy = Some(CopyConfig {
                            order: 2,
                            min_len: 2,
                            cooldown: 3,
                        })
                    }),
                    policy(|c| {
                        c.adaptive = true;
                        c.conf = Some(0.5);
                        c.giveup = Some(GiveUp::new(2));
                        c.copy = Some(CopyConfig {
                            order: 3,
                            min_len: 3,
                            cooldown: 8,
                        });
                    }),
                ];
                for p in parts {
                    let s = script.clone();
                    let run = run_with(f, p, max, |j| 1.0 - j as f32 * 0.15, move |r, j| s(r, j));
                    assert_eq!(run.out.len(), max);
                    assert_matches_plain_with(f, &run, None, max);
                }
            }
        }
    }
}

#[test]
fn the_default_policy_is_the_fixed_width_round() {
    let cfg = PolicyConfig::from_lookup(&|_| None, 8);
    assert_eq!(cfg, PolicyConfig::fixed(8));
    assert!(cfg.giveup.is_none() && cfg.copy.is_none() && cfg.conf.is_none() && !cfg.adaptive);
    let run = run_with(next_token, RoundPolicy::new(cfg), 30, |_| 0.0, |_, _| true);
    assert!(run.emitted.iter().all(|&n| n == 8), "{:?}", run.emitted);
    assert_eq!(run.target.plains, 0);
}

#[test]
fn switches_parse_from_a_lookup() {
    let env = |k: &str| {
        Some(
            match k {
                "TACHYON_DFLASH_ADAPTIVE" => "1",
                "TACHYON_DFLASH_CONF_CUM" => "0.35",
                "TACHYON_DFLASH_GIVEUP" => "12",
                "TACHYON_DFLASH_GIVEUP_RATIO" => "1.3",
                "TACHYON_DFLASH_COST" => "1.2,1.4;0.5",
                _ => return None,
            }
            .to_string(),
        )
    };
    let cfg = PolicyConfig::from_lookup(&env, 6);
    assert_eq!(cfg.width, 6);
    assert!(cfg.adaptive);
    assert_eq!(cfg.conf_cum, Some(0.35));
    let g = cfg.giveup.unwrap();
    assert_eq!((g.zero_rounds, g.loss_ratio), (12, 1.3));
    assert_eq!(cfg.cost.draft, 0.5);
    let off = PolicyConfig::from_lookup(
        &|k| (k == "TACHYON_DFLASH_GIVEUP_RATIO").then(|| "0".to_string()),
        8,
    );
    assert!(off.giveup.is_none());
    let zero = PolicyConfig::from_lookup(
        &|k| match k {
            "TACHYON_DFLASH_GIVEUP" => Some("5".into()),
            "TACHYON_DFLASH_GIVEUP_RATIO" => Some("0".into()),
            _ => None,
        },
        8,
    );
    assert_eq!(zero.giveup.unwrap().calibrate, 0);
}

fn feed(p: &mut RoundPolicy, rounds: &[(usize, usize)]) {
    let ids: Vec<u32> = (0..8).collect();
    for &(gamma, accepted) in rounds {
        let Plan::Round { .. } = p.begin(1) else {
            panic!("plain step planned");
        };
        p.after_round(&ids[..gamma], accepted, false, 0.05);
    }
}

fn width_of(p: &mut RoundPolicy) -> usize {
    match p.begin(1) {
        Plan::Round { width, .. } => width,
        Plan::Plain => 0,
    }
}

#[test]
fn adaptive_width_follows_acceptance_and_the_cost_table() {
    let cost = |text: &str| CostModel::parse(text).unwrap();
    // Flat m(W): the deepest block always pays when positions keep accepting.
    let mut p = policy(|c| {
        c.adaptive = true;
        c.cost = cost("1.05,1.1,1.15,1.2,1.25,1.3;0.2");
    });
    feed(&mut p, &[(7, 7); 6]);
    assert_eq!(width_of(&mut p), 8);
    // Nothing is accepted past the first position: a short block wins.
    let mut p = policy(|c| {
        c.adaptive = true;
        c.cost = cost("1.2,1.5,1.8,2.1,2.4,2.7;0.2");
    });
    feed(&mut p, &[(7, 1); 30]);
    let narrow = width_of(&mut p);
    assert!(narrow <= 3, "{narrow}");
    // Free rows: the block ends where acceptance does.
    let mut p = policy(|c| {
        c.adaptive = true;
        c.cost = cost("1,1,1,1,1,1;0.2");
    });
    feed(&mut p, &[(7, 4); 30]);
    assert_eq!(width_of(&mut p), 5);
    // Steep cost, middling acceptance: in between, never above the width cap.
    let mut p = policy(|c| {
        c.adaptive = true;
        c.width = 5;
        c.cost = cost("1.3,1.6,1.9,2.2,2.5,2.8;0.2");
    });
    feed(&mut p, &[(4, 4); 6]);
    assert!(width_of(&mut p) <= 5);
}

#[test]
fn adaptive_width_verifies_fewer_rows_on_steep_costs_than_fixed() {
    let steep = CostModel::parse("1.6,2.2,2.8,3.4,4.0,4.6;0.2").unwrap();
    let adaptive = policy(|c| {
        c.adaptive = true;
        c.cost = steep;
    });
    let rows = |run: &Run| {
        run.policy
            .counters()
            .widths
            .iter()
            .enumerate()
            .map(|(w, n)| w as u64 * n)
            .sum::<u64>()
    };
    let a = run_with(next_token, adaptive, 120, |_| 1.0, |_, j| j == 0);
    let f = run_with(
        next_token,
        RoundPolicy::fixed(8),
        120,
        |_| 1.0,
        |_, j| j == 0,
    );
    assert_matches_plain(&a, None, 120);
    assert!(rows(&a) < rows(&f), "{} vs {}", rows(&a), rows(&f));
}

#[test]
fn the_confidence_cut_stops_the_block_at_the_first_weak_proposal() {
    let mut p = policy(|c| c.conf = Some(0.5));
    let mut v: Vec<u32> = (10..17).collect();
    p.cut(&mut v, &[0.9, 0.8, 0.4, 0.9, 0.9, 0.9, 0.9]);
    assert_eq!(v, vec![10, 11]);
    let mut v: Vec<u32> = (10..17).collect();
    p.cut(&mut v, &[0.1, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]);
    assert_eq!(v.len(), 1, "a block keeps its first proposal");
    let mut v: Vec<u32> = (10..17).collect();
    p.cut(&mut v, &[0.9; 7]);
    assert_eq!(v.len(), 7);
    p.cut(&mut v, &[]);
    assert_eq!(v.len(), 7);
    let mut off = policy(|_| {});
    let mut v: Vec<u32> = (10..17).collect();
    off.cut(&mut v, &[0.0; 7]);
    assert_eq!(v.len(), 7);
    // Through a round: rows verified follow the cut.
    let run = run_with(
        next_token,
        policy(|c| c.conf = Some(0.5)),
        40,
        |j| if j < 3 { 0.9 } else { 0.1 },
        |_, _| true,
    );
    assert!(run.emitted.iter().all(|&n| n == 4), "{:?}", run.emitted);
    assert_matches_plain(&run, None, 40);
}

#[test]
fn the_cumulative_cut_stops_where_the_product_falls_below() {
    let mut p = policy(|c| c.conf_cum = Some(0.5));
    let mut v: Vec<u32> = (10..17).collect();
    p.cut(&mut v, &[0.9, 0.8, 0.6, 0.9, 0.9, 0.9, 0.9]);
    assert_eq!(v, vec![10, 11]);
    let mut v: Vec<u32> = (10..17).collect();
    p.cut(&mut v, &[0.3, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]);
    assert_eq!(v.len(), 1);
    let mut v: Vec<u32> = (10..17).collect();
    p.cut(&mut v, &[0.99; 7]);
    assert_eq!(v.len(), 7);
    let run = run_with(
        next_token,
        policy(|c| c.conf_cum = Some(0.5)),
        40,
        |_| 0.8,
        |_, _| true,
    );
    assert!(run.emitted.iter().all(|&n| n == 4), "{:?}", run.emitted);
    assert_matches_plain(&run, None, 40);
}

#[test]
fn zero_accept_rounds_give_way_to_plain_steps_and_probe_again() {
    let mut g = GiveUp::new(4);
    g.calibrate = 0;
    g.hold = 6;
    g.max_hold = 24;
    let run = run_with(
        next_token,
        policy(|c| c.giveup = Some(g)),
        200,
        |_| 1.0,
        |_, _| false,
    );
    assert_matches_plain(&run, None, 200);
    let c = run.policy.counters();
    assert!(c.holds >= 3, "{c:?}");
    assert!(c.plain_steps > 100, "{c:?}");
    assert_eq!(run.target.plains as u64, c.plain_steps);
    // Four rounds, then 6 plain, one probe, 12 plain, one probe, 24 plain ...
    assert!(run.draft_proposes < 60, "{}", run.draft_proposes);
    assert!(run.draft_proposes >= 4 + 2);
    // Without the guard every token pays a draft.
    let no = run_with(
        next_token,
        RoundPolicy::fixed(8),
        200,
        |_| 1.0,
        |_, _| false,
    );
    assert_eq!(no.draft_proposes, 199);
}

#[test]
fn a_good_stretch_resets_the_guard() {
    let mut g = GiveUp::new(3);
    g.calibrate = 0;
    g.hold = 4;
    let run = run_with(
        next_token,
        policy(|c| c.giveup = Some(g)),
        200,
        |_| 1.0,
        |r, _| r % 3 == 0,
    );
    assert_matches_plain(&run, None, 200);
    assert_eq!(run.policy.counters().holds, 0);
    assert_eq!(run.target.plains, 0);
}

#[test]
fn a_per_token_cost_above_plain_gives_up_and_a_cheap_one_does_not() {
    let mut g = GiveUp::new(100);
    g.min_rounds = 8;
    g.hold = 10;
    g.calibrate = 3;
    let mk = |g: GiveUp| policy(|c| c.giveup = Some(g));
    let ids: Vec<u32> = (0..7).collect();

    let mut p = mk(g.clone());
    for _ in 0..3 {
        assert_eq!(p.begin(1), Plan::Plain);
        p.after_plain(0.020);
    }
    // 2 tokens per 0.060 s round is 30 ms a token against 20 ms plain.
    for i in 0..8 {
        assert!(matches!(p.begin(1), Plan::Round { .. }), "round {i}");
        p.after_round(&ids, 1, false, 0.060);
    }
    assert_eq!(p.counters().holds, 1);
    for _ in 0..10 {
        assert_eq!(p.begin(1), Plan::Plain);
        p.after_plain(0.020);
    }
    assert!(matches!(p.begin(1), Plan::Round { .. }));

    let mut p = mk(g);
    for _ in 0..3 {
        assert_eq!(p.begin(1), Plan::Plain);
        p.after_plain(0.020);
    }
    // 3 tokens per 0.060 s round is 20 ms a token: not slower than plain.
    for _ in 0..40 {
        assert!(matches!(p.begin(1), Plan::Round { .. }));
        p.after_round(&ids, 2, false, 0.060);
    }
    assert_eq!(p.counters().holds, 0);
}

#[test]
fn a_probe_that_accepts_nothing_returns_to_plain_at_once_with_a_longer_hold() {
    let mut g = GiveUp::new(3);
    g.calibrate = 0;
    g.hold = 4;
    g.max_hold = 8;
    let mut p = policy(|c| c.giveup = Some(g));
    let ids: Vec<u32> = (0..7).collect();
    for _ in 0..3 {
        assert!(matches!(p.begin(1), Plan::Round { .. }));
        p.after_round(&ids, 0, false, 0.05);
    }
    for _ in 0..4 {
        assert_eq!(p.begin(1), Plan::Plain);
    }
    assert!(matches!(p.begin(1), Plan::Round { .. }));
    p.after_round(&ids, 0, false, 0.05);
    for _ in 0..8 {
        assert_eq!(p.begin(1), Plan::Plain);
    }
    assert!(matches!(p.begin(1), Plan::Round { .. }));
    p.after_round(&ids, 0, false, 0.05);
    for _ in 0..8 {
        assert_eq!(p.begin(1), Plan::Plain, "hold is capped");
    }
    assert!(matches!(p.begin(1), Plan::Round { .. }));
    p.after_round(&ids, 2, false, 0.05);
    assert!(
        matches!(p.begin(1), Plan::Round { .. }),
        "an accepting probe resumes"
    );
}

#[test]
fn copy_chains_skip_the_draft_when_the_text_repeats() {
    let want = plain_with(cyclic_token, &PROMPT, None, 90);
    assert!(want.windows(3).any(|w| w == &want[..3]), "{want:?}");
    let copy = policy(|c| {
        c.copy = Some(CopyConfig {
            order: 3,
            min_len: 3,
            cooldown: 4,
        })
    });
    let run = run_with(cyclic_token, copy, 90, |_| 1.0, |_, _| false);
    assert_matches_plain_with(cyclic_token, &run, None, 90);
    let c = run.policy.counters();
    assert!(c.copy_rounds > 0, "{c:?}");
    assert_eq!(
        c.copy_accepted, c.copy_proposed,
        "a periodic text is copied exactly"
    );
    assert_eq!(run.draft_proposes as u64, c.drafted_rounds);
    let plain_draft = run_with(
        cyclic_token,
        RoundPolicy::fixed(8),
        90,
        |_| 1.0,
        |_, _| false,
    );
    assert!(run.draft_proposes < plain_draft.draft_proposes);
    assert!(run.rounds < plain_draft.rounds);
}

#[test]
fn a_missed_copy_parks_copying_for_the_cooldown() {
    let mut p = policy(|c| {
        c.copy = Some(CopyConfig {
            order: 2,
            min_len: 2,
            cooldown: 3,
        })
    });
    p.reset(&[5, 6, 7, 9, 5, 6]);
    let Plan::Round { copy, .. } = p.begin(7) else {
        panic!()
    };
    let chain = copy.expect("5 6 7 occurred before, 9 5 6 7 follows");
    assert_eq!(&chain[..2], &[9, 5]);
    p.after_round(&chain, 0, true, 0.05);
    for t in [9, 5, 6] {
        let Plan::Round { copy, .. } = p.begin(t) else {
            panic!()
        };
        assert!(copy.is_none(), "parked");
        p.after_round(&[1], 0, false, 0.05);
    }
    let Plan::Round { copy, .. } = p.begin(7) else {
        panic!()
    };
    assert!(copy.is_some());
    let c = p.counters();
    assert_eq!((c.copy_rounds, c.copy_accepted), (1, 0));
}

#[test]
fn short_copies_are_not_worth_a_verification() {
    let mut p = policy(|c| {
        c.copy = Some(CopyConfig {
            order: 2,
            min_len: 4,
            cooldown: 3,
        })
    });
    p.reset(&[5, 6, 7, 5]);
    let Plan::Round { copy, .. } = p.begin(6) else {
        panic!()
    };
    assert!(copy.is_none(), "one token follows the earlier 5 6");
}
