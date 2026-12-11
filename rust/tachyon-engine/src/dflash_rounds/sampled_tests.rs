//! Sampled rounds ([`run_sampled_round`]) against a toy target: the emitted
//! text follows the sampler's autoregressive distribution under every round
//! policy (fixed, confidence cut, copies, plain steps), and the draft's
//! context stays the target's.

use std::collections::HashMap;

use super::*;
use crate::spec_sample::tests::{
    L, V, chi_square, critical, draft_logits, exact, params, softmax, target_dist, target_logits,
};
use crate::spec_sample::{Dist, host_topk};

type Aux = Vec<(usize, u32)>;

/// Committed positions; rows are the toy logits of each prefix.
struct Target {
    committed: Vec<u32>,
    base: usize,
}

impl RoundTarget for Target {
    type Aux = Aux;

    fn verify(&mut self, _ids: &[u32]) -> R<(Vec<u32>, Aux)> {
        Err(Error::InvalidConfig(
            "greedy verification in a sampled test".into(),
        ))
    }

    fn keep(&mut self, keep: usize) -> R<()> {
        self.committed.truncate(self.base + keep);
        Ok(())
    }

    fn trim(&self, aux: &Aux, keep: usize) -> R<Aux> {
        Ok(aux[..keep].to_vec())
    }

    fn verify_topk(
        &mut self,
        ids: &[u32],
        p: &SampleParams,
        penalty: Option<&RowPenalty>,
    ) -> R<(Vec<TopK>, Aux)> {
        self.base = self.committed.len();
        self.committed.extend_from_slice(ids);
        let rows = (0..ids.len())
            .map(|i| {
                host_topk(
                    &target_logits(&self.committed[..self.base + i + 1]),
                    p,
                    penalty.map(|r| (r.ids.as_slice(), r.rows[i].as_slice())),
                )
            })
            .collect();
        let aux = ids
            .iter()
            .enumerate()
            .map(|(i, &t)| (self.base + i, t))
            .collect();
        Ok((rows, aux))
    }
}

/// Proposes from the toy draft logits: a drawn walk, or their argmax.
struct Draft {
    history: Vec<u32>,
    block: usize,
    walk: bool,
    conf: Vec<f32>,
}

impl RoundDraft<Aux> for Draft {
    fn context_len(&self) -> usize {
        self.history.len()
    }

    fn propose(&mut self, anchor: u32) -> R<Vec<u32>> {
        let mut h = self.history.clone();
        h.push(anchor);
        let mut out = Vec::new();
        for _ in 1..self.block {
            let x = draft_logits(&h);
            let t = (0..V).max_by(|&a, &b| x[a].total_cmp(&x[b])).unwrap() as u32;
            out.push(t);
            h.push(t);
        }
        self.conf = vec![0.9; out.len()];
        Ok(out)
    }

    fn propose_sampled(
        &mut self,
        anchor: u32,
        _t: f32,
        rng: &mut Rng,
    ) -> R<(Vec<u32>, Vec<DraftDist>)> {
        if !self.walk {
            let out = self.propose(anchor)?;
            let n = out.len();
            return Ok((out, vec![DraftDist::Point; n]));
        }
        let mut h = self.history.clone();
        h.push(anchor);
        let (mut out, mut q) = (Vec::new(), Vec::new());
        self.conf.clear();
        for _ in 1..self.block {
            let d = Dist {
                ids: (0..V as u32).collect(),
                probs: softmax(&draft_logits(&h), 1.3),
            };
            let t = d.sample(rng.uniform());
            self.conf.push(d.prob(t) as f32);
            out.push(t);
            h.push(t);
            q.push(DraftDist::Dist(d));
        }
        Ok((out, q))
    }

    fn confidence(&self) -> &[f32] {
        &self.conf
    }

    fn append(&mut self, aux: &Aux) -> R<()> {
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

/// The first `L` tokens a caller receives from sampled rounds.
fn sampled_run(
    cfg: &PolicyConfig,
    walk: bool,
    verify: Verify,
    p: SampleParams,
    seed: u64,
) -> (Vec<u32>, PolicyCounters) {
    let prompt = vec![1u32, 3];
    let mut sampler = HostSampler::new(SampleParams {
        seed: Some(seed),
        ..p
    })
    .unwrap();
    // The prefill's draw (`DflashRounds::prefill_sampled`).
    let first = target_dist(&prompt, &HashMap::new(), &p).sample(sampler.rng().uniform());
    sampler.record(&[first]);
    let mut target = Target {
        committed: prompt.clone(),
        base: 0,
    };
    let mut draft = Draft {
        history: prompt.clone(),
        block: 4,
        walk,
        conf: Vec::new(),
    };
    let mut policy = RoundPolicy::new(cfg.clone());
    policy.reset(&prompt);
    let mut stats = PositionStats::new(1.0);
    let mut timing = RoundTiming::default();
    let mut out = vec![first];
    while out.len() < L {
        let next = *out.last().unwrap();
        let mut want = target.committed.clone();
        let emitted = run_sampled_round(
            &mut policy,
            &mut target,
            &mut draft,
            &mut sampler,
            verify,
            next,
            &mut stats,
            &mut timing,
        )
        .unwrap();
        // The target holds `next` and every emitted token but the last.
        want.push(next);
        want.extend_from_slice(&emitted[..emitted.len() - 1]);
        assert_eq!(target.committed, want);
        assert_eq!(draft.history, target.committed);
        out.extend_from_slice(&emitted);
    }
    out.truncate(L);
    (out, policy.counters().clone())
}

fn check(cfg: PolicyConfig, walk: bool, p: SampleParams) -> PolicyCounters {
    let expect = exact(&p);
    let mut total = PolicyCounters::default();
    for verify in [Verify::Token, Verify::Block] {
        let mut samples = Vec::new();
        for seed in 0..30_000u64 {
            let (s, c) = sampled_run(&cfg, walk, verify, p, seed * 104_729 + 7);
            samples.push(s);
            total.plain_steps += c.plain_steps;
            total.drafted_rounds += c.drafted_rounds;
            total.copy_rounds += c.copy_rounds;
            total.cut_rounds += c.cut_rounds;
        }
        let (chi, df) = chi_square(&samples, &expect);
        assert!(
            chi < critical(df),
            "{verify:?}: chi-square {chi:.1} >= {:.1} ({df} df)",
            critical(df)
        );
    }
    total
}

#[test]
fn fixed_rounds_keep_the_distribution() {
    for walk in [false, true] {
        let c = check(PolicyConfig::fixed(4), walk, params());
        assert!(c.drafted_rounds > 0);
    }
}

#[test]
fn penalized_rounds_keep_the_distribution() {
    let p = SampleParams {
        presence_penalty: 0.9,
        frequency_penalty: 0.3,
        ..params()
    };
    check(PolicyConfig::fixed(4), true, p);
}

#[test]
fn confidence_cuts_copies_and_plain_steps_keep_the_distribution() {
    let mut cut = PolicyConfig::fixed(4);
    cut.conf = Some(0.35);
    let c = check(cut, true, params());
    assert!(c.cut_rounds > 0, "no round was cut");

    let mut cum = PolicyConfig::fixed(4);
    cum.conf_cum = Some(0.35);
    let c = check(cum, true, params());
    assert!(c.cut_rounds > 0, "no round was cut by the cumulative bound");

    let mut copy = PolicyConfig::fixed(4);
    copy.copy = Some(CopyConfig {
        order: 1,
        min_len: 1,
        cooldown: 0,
    });
    let c = check(copy, true, params());
    assert!(c.copy_rounds > 0, "no round copied");

    let mut plain = PolicyConfig::fixed(4);
    plain.giveup = Some(GiveUp {
        zero_rounds: 1,
        loss_ratio: 0.0,
        min_rounds: 1,
        hold: 1,
        max_hold: 1,
        calibrate: 1,
    });
    let c = check(plain, false, params());
    assert!(c.plain_steps > 0, "no plain step");
}

#[test]
fn a_greedy_target_through_sampled_rounds_is_greedy_decoding() {
    // top-k 1: every draw is the target's argmax, whatever the draft.
    let p = SampleParams {
        top_k: 1,
        ..params()
    };
    let mut h = vec![1u32, 3];
    let mut want = Vec::new();
    for _ in 0..L {
        let x = target_logits(&h);
        let t = (0..V).max_by(|&a, &b| x[a].total_cmp(&x[b])).unwrap() as u32;
        want.push(t);
        h.push(t);
    }
    for seed in 0..50 {
        for verify in [Verify::Token, Verify::Block] {
            assert_eq!(
                sampled_run(&PolicyConfig::fixed(4), true, verify, p, seed).0,
                want
            );
        }
    }
}
