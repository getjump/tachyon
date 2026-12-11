//! Decode-step profiler: where one token's time goes.
//!
//! Each row is one sub-graph built over every layer that has it, timed as
//! graph construction (host), `async_eval` (host-side Metal encoding) and the
//! remaining wait for the device. Inputs are pre-evaluated, so a row only pays
//! for its own ops. Rows are measured in isolation and do not add up exactly
//! to the full step, where encoding and device work overlap.

use std::time::Instant;

use tachyon_core::{DType, Error};
use tachyon_mlx::MlxArray;

use super::cache::{Cache, GdnState, IndexerCache, KvCache, LayerCache, PleState};
use super::fused::Fused;
use super::layers::{Mixer, inject_hyper};
use super::model::Model;
use super::ops::reshape;

pub type R<T> = Result<T, Error>;

/// One evaluated stage of a prefill chunk: layer, stage name, ms since the
/// previous stage ended.
pub type Stage = (usize, &'static str, f64);

struct StageClock {
    mark: Instant,
    layer: usize,
    stages: Vec<Stage>,
}

thread_local! {
    static STAGES: std::cell::RefCell<Option<StageClock>> = const { std::cell::RefCell::new(None) };
}

/// Start recording [`stage`] calls on this thread; each one then evaluates
/// its arrays, so the stages serialize and their times add up to the chunk.
pub fn stages_begin() {
    STAGES.with(|s| {
        *s.borrow_mut() = Some(StageClock {
            mark: Instant::now(),
            layer: 0,
            stages: Vec::new(),
        })
    });
}

/// Stop recording and return the stages since [`stages_begin`].
pub fn stages_end() -> Vec<Stage> {
    STAGES.with(|s| s.borrow_mut().take().map(|c| c.stages).unwrap_or_default())
}

pub(crate) fn stage_layer(layer: usize) {
    STAGES.with(|s| {
        if let Some(c) = s.borrow_mut().as_mut() {
            c.layer = layer;
        }
    });
}

/// A stage boundary: a no-op unless [`stages_begin`] is active.
pub(crate) fn stage(name: &'static str, arrays: &[&MlxArray]) -> R<()> {
    if STAGES.with(|s| s.borrow().is_none()) {
        return Ok(());
    }
    tachyon_mlx::async_eval(arrays)?;
    for a in arrays {
        a.eval()?;
    }
    STAGES.with(|s| {
        if let Some(c) = s.borrow_mut().as_mut() {
            let now = Instant::now();
            let layer = c.layer;
            c.stages.push((layer, name, ms(c.mark, now)));
            c.mark = now;
        }
    });
    Ok(())
}

#[derive(Clone, Debug)]
pub struct Row {
    pub name: String,
    pub build_ms: f64,
    pub encode_ms: f64,
    pub wait_ms: f64,
    pub total_ms: f64,
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn ms(a: Instant, b: Instant) -> f64 {
    (b - a).as_secs_f64() * 1e3
}

fn random(shape: &[usize], seed: u32, dtype: DType) -> R<MlxArray> {
    let n: usize = shape.iter().product();
    let mut x = seed;
    let vals: Vec<f32> = (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            ((x >> 8) as f32 / (1u32 << 24) as f32) - 0.5
        })
        .collect();
    let a = MlxArray::from_f32(shape, &vals)?.astype(dtype)?;
    a.eval()?;
    Ok(a)
}

fn zeros(shape: &[usize], dtype: DType) -> R<MlxArray> {
    let a = MlxArray::zeros(shape, dtype)?;
    a.eval()?;
    Ok(a)
}

fn measure(name: &str, reps: usize, mut build: impl FnMut() -> R<Vec<MlxArray>>) -> R<Row> {
    let (mut b, mut e, mut w, mut t) = (vec![], vec![], vec![], vec![]);
    for rep in 0..reps + 3 {
        let t0 = Instant::now();
        let outs = build()?;
        let t1 = Instant::now();
        let refs: Vec<&MlxArray> = outs.iter().collect();
        tachyon_mlx::async_eval(&refs)?;
        let t2 = Instant::now();
        tachyon_mlx::eval(&outs)?;
        let t3 = Instant::now();
        if rep >= 3 {
            b.push(ms(t0, t1));
            e.push(ms(t1, t2));
            w.push(ms(t2, t3));
            t.push(ms(t0, t3));
        }
    }
    Ok(Row {
        name: name.to_string(),
        build_ms: median(b),
        encode_ms: median(e),
        wait_ms: median(w),
        total_ms: median(t),
    })
}

/// Cost of advancing a warm cache by `k` positions in one pass, for each `k`
/// in `sizes`: `tokens` is the greedy continuation of `prompt`, fed in chunks.
pub fn chunk_cost(model: &Model, prompt: &[u32], tokens: &[u32], sizes: &[usize]) -> R<Vec<Row>> {
    let mut rows = Vec::new();
    for &k in sizes {
        let mut cache = model.new_cache();
        model.forward_cached(&mut cache, prompt)?.argmax()?.eval()?;
        let (mut b, mut e, mut w, mut t) = (vec![], vec![], vec![], vec![]);
        for (at, chunk) in tokens.chunks_exact(k).take(25).enumerate() {
            let t0 = Instant::now();
            let idx = model.forward_cached(&mut cache, chunk)?.argmax()?;
            let t1 = Instant::now();
            tachyon_mlx::async_eval(&[&idx])?;
            let t2 = Instant::now();
            idx.eval()?;
            let t3 = Instant::now();
            if at >= 1 {
                b.push(ms(t0, t1));
                e.push(ms(t1, t2));
                w.push(ms(t2, t3));
                t.push(ms(t0, t3));
            }
        }
        if t.is_empty() {
            continue;
        }
        rows.push(Row {
            name: format!("chunk of {k} positions ({} samples)", t.len()),
            build_ms: median(b),
            encode_ms: median(e),
            wait_ms: median(w),
            total_ms: median(t),
        });
    }
    Ok(rows)
}

/// Mean step time over the known greedy continuation `tokens`, read back
/// after every step (`lookahead` false) or one step late, with the next step
/// already submitted (`lookahead` true).
pub fn forced_step_ms(
    model: &Model,
    prompt: &[u32],
    tokens: &[u32],
    lookahead: bool,
    device: bool,
) -> R<f64> {
    let mut cache = model.new_cache();
    let split = prompt.len() - 1;
    model.forward_cached(&mut cache, &prompt[..split])?;
    let first = model
        .forward_cached(&mut cache, &prompt[split..])?
        .argmax()?;
    if first.to_vec_i32()?[0] as u32 != tokens[0] {
        return Err(Error::Mlx(
            "forced decode: prompt does not lead to tokens[0]".into(),
        ));
    }
    let warm = 8usize;
    let mut pending: Option<(usize, MlxArray)> = None;
    let mut start = Instant::now();
    let check = |at: usize, idx: &MlxArray| -> R<u32> {
        let got = idx.item_i32()? as u32;
        if got != tokens[at + 1] {
            return Err(Error::Mlx(format!("forced decode: step {at} gave {got}")));
        }
        Ok(got)
    };
    let steps = tokens.len() - 1;
    let mut last = first;
    for at in 0..steps {
        if at == warm && !device {
            if let Some((prev, idx)) = pending.take() {
                check(prev, &idx)?;
            }
            start = Instant::now();
        }
        if at == warm && device {
            start = Instant::now();
        }
        let idx = if device {
            model.step_device(&mut cache, &last)?.argmax()?
        } else {
            model
                .forward_cached(&mut cache, &tokens[at..at + 1])?
                .argmax()?
        };
        if device {
            tachyon_mlx::async_eval(&[&idx])?;
            let token = last.item_i32()? as u32;
            if token != tokens[at] {
                return Err(Error::Mlx(format!("device decode: step {at} fed {token}")));
            }
            cache.resolve_lazy(token);
            last = idx;
        } else if lookahead {
            tachyon_mlx::async_eval(&[&idx])?;
            if let Some((prev, done)) = pending.replace((at, idx)) {
                check(prev, &done)?;
            }
        } else {
            check(at, &idx)?;
        }
    }
    if let Some((prev, idx)) = pending.take() {
        check(prev, &idx)?;
    }
    if device {
        last.item_i32()?;
    }
    Ok(ms(start, Instant::now()) / (steps - warm) as f64)
}

/// Full decode steps: `(build, encode, wait, total)` medians over `steps`.
pub fn full_step(model: &Model, prompt: &[u32], steps: usize) -> R<(Row, Vec<u32>)> {
    let mut cache = model.new_cache();
    let split = prompt.len() - 1;
    model.forward_cached(&mut cache, &prompt[..split])?;
    let logits = model.forward_cached(&mut cache, &prompt[split..])?;
    let mut tok = logits.argmax()?.to_vec_i32()?[0] as u32;
    let mut out = vec![tok];
    let (mut b, mut e, mut w, mut t) = (vec![], vec![], vec![], vec![]);
    for step in 0..steps + 8 {
        let t0 = Instant::now();
        let logits = model.forward_cached(&mut cache, &[tok])?;
        let idx = logits.argmax()?;
        let t1 = Instant::now();
        tachyon_mlx::async_eval(&[&idx])?;
        let t2 = Instant::now();
        tok = idx.to_vec_i32()?[0] as u32;
        let t3 = Instant::now();
        out.push(tok);
        if step >= 8 {
            b.push(ms(t0, t1));
            e.push(ms(t1, t2));
            w.push(ms(t2, t3));
            t.push(ms(t0, t3));
        }
    }
    Ok((
        Row {
            name: "FULL decode step".into(),
            build_ms: median(b),
            encode_ms: median(e),
            wait_ms: median(w),
            total_ms: median(t),
        },
        out,
    ))
}

pub fn components(model: &Model, reps: usize) -> R<Vec<Row>> {
    let cfg = &model.cfg;
    let (b, s) = (1usize, 1usize);
    let d = cfg.hidden;
    let hc = cfg.hc;
    let x = random(&[b, s, d], 11, DType::BF16)?;
    let h = random(&[b, s, d * hc], 12, DType::BF16)?;
    let inj = random(&[b, s, hc], 13, DType::BF16)?;
    let mut rows = Vec::new();

    rows.push(measure("noop (1 add)", reps, || Ok(vec![x.add(&x)?]))?);

    rows.push(measure("embed+tile x1", reps, || {
        Ok(vec![model.embed_input(&[1234])?])
    })?);

    rows.push(measure("attn_hyper mixer x40", reps, || {
        let mut outs = Vec::new();
        for l in &model.layers {
            let (m, i) = l.attn_hyper.forward(&h, b, s)?;
            outs.push(m);
            outs.push(i.expect("inject"));
        }
        Ok(outs)
    })?);
    rows.push(measure("mlp_hyper mixer x40", reps, || {
        let mut outs = Vec::new();
        for l in &model.layers {
            let (m, i) = l.mlp_hyper.forward(&h, b, s)?;
            outs.push(m);
            outs.push(i.expect("inject"));
        }
        Ok(outs)
    })?);
    rows.push(measure("  hyper: norm only x40", reps, || {
        let mut outs = Vec::new();
        for l in &model.layers {
            outs.push(l.attn_hyper.norm.forward(&h)?);
        }
        Ok(outs)
    })?);
    {
        let normed = model.layers[0].attn_hyper.norm.forward(&h)?;
        normed.eval()?;
        rows.push(measure("  hyper: down qmm x40", reps, || {
            let mut outs = Vec::new();
            for l in &model.layers {
                outs.push(l.attn_hyper.down.forward(&normed)?);
            }
            Ok(outs)
        })?);
        let w = random(&[b, s, cfg.lowrank], 14, DType::BF16)?;
        rows.push(measure("  hyper: up qmm x40", reps, || {
            let mut outs = Vec::new();
            for l in &model.layers {
                outs.push(l.attn_hyper.up.forward(&w)?);
            }
            Ok(outs)
        })?);
    }
    rows.push(measure("inject_hyper x80", reps, || {
        let mut outs = Vec::new();
        for _ in 0..model.layers.len() * 2 {
            outs.push(inject_hyper(&h, &x, &inj, b, s)?);
        }
        Ok(outs)
    })?);

    // GDN
    let gdns: Vec<_> = model
        .layers
        .iter()
        .filter_map(|l| match &l.mixer {
            Mixer::Linear(g) => Some(g),
            Mixer::Full(_) => None,
        })
        .collect();
    if let Some(g0) = gdns.first() {
        let conv0 = zeros(&[b, g0.conv_kernel - 1, g0.conv_dim], DType::BF16)?;
        let rec0 = random(&[b, g0.n_v, g0.dv, g0.dk], 15, DType::F32)?;
        rows.push(measure(&format!("gdn full x{}", gdns.len()), reps, || {
            let mut outs = Vec::new();
            for g in &gdns {
                let mut st = GdnState {
                    conv: Some(conv0.try_clone()?),
                    recurrent: Some(rec0.try_clone()?),
                };
                outs.push(g.forward_cached(&x, b, s, &mut st)?);
                outs.push(st.conv.take().expect("conv"));
                outs.push(st.recurrent.take().expect("rec"));
            }
            Ok(outs)
        })?);
        rows.push(measure(
            &format!("  gdn: 4 in_proj qmm x{}", gdns.len()),
            reps,
            || {
                let mut outs = Vec::new();
                for g in &gdns {
                    outs.push(g.in_proj_qkv.forward(&x)?);
                    outs.push(g.in_proj_z.forward(&x)?);
                    outs.push(g.in_proj_b.forward(&x)?);
                    outs.push(g.in_proj_a.forward(&x)?);
                }
                Ok(outs)
            },
        )?);
        rows.push(measure(
            &format!("  gdn: qkv qmm only x{}", gdns.len()),
            reps,
            || {
                let mut outs = Vec::new();
                for g in &gdns {
                    outs.push(g.in_proj_qkv.forward(&x)?);
                }
                Ok(outs)
            },
        )?);
        let mixed = random(&[b, s, g0.conv_dim], 16, DType::BF16)?;
        rows.push(measure(
            &format!("  gdn: conv+silu x{}", gdns.len()),
            reps,
            || {
                let mut outs = Vec::new();
                for g in &gdns {
                    let conv_input = tachyon_mlx::concatenate(&[&conv0, &mixed], 1)?;
                    outs.push(
                        conv_input
                            .conv1d(&g.conv, 1, 0, 1, g.conv_dim as i32)?
                            .silu()?,
                    );
                }
                Ok(outs)
            },
        )?);
        let q = random(&[b, s, g0.n_k, g0.dk], 17, DType::BF16)?;
        let k = random(&[b, s, g0.n_k, g0.dk], 18, DType::BF16)?;
        let v = random(&[b, s, g0.n_v, g0.dv], 19, DType::BF16)?;
        let gg = random(&[b, s, g0.n_v], 20, DType::F32)?;
        let beta = random(&[b, s, g0.n_v], 21, DType::BF16)?;
        rows.push(measure(
            &format!("  gdn: kernel x{}", gdns.len()),
            reps,
            || {
                let mut outs = Vec::new();
                for g in &gdns {
                    let (y, st) = super::gdn::with_shared(|kernel| {
                        kernel.forward(
                            &q, &k, &v, &gg, &beta, &rec0, b, s, g.n_k, g.n_v, g.dk, g.dv,
                        )
                    })?;
                    outs.push(y);
                    outs.push(st);
                }
                Ok(outs)
            },
        )?);
        let z = random(&[b, s, g0.n_v, g0.dv], 22, DType::BF16)?;
        rows.push(measure(
            &format!("  gdn: norm+out_proj x{}", gdns.len()),
            reps,
            || {
                let mut outs = Vec::new();
                for g in &gdns {
                    let gated = g.norm.forward(&v, &z)?;
                    let flat = reshape(&gated, &[b, s, g.value_dim])?;
                    outs.push(g.out_proj.forward(&flat)?);
                }
                Ok(outs)
            },
        )?);
        let flat = random(&[b, s, g0.value_dim], 23, DType::BF16)?;
        rows.push(measure(
            &format!("  gdn: out_proj qmm only x{}", gdns.len()),
            reps,
            || {
                let mut outs = Vec::new();
                for g in &gdns {
                    outs.push(g.out_proj.forward(&flat)?);
                }
                Ok(outs)
            },
        )?);
    }

    // Attention
    let attns: Vec<_> = model
        .layers
        .iter()
        .filter_map(|l| match &l.mixer {
            Mixer::Full(a) => Some(a),
            Mixer::Linear(_) => None,
        })
        .collect();
    if let Some(a0) = attns.first() {
        for len in [64usize, 512] {
            let keys = random(&[b, a0.n_kv_heads, len, a0.head_dim], 24, DType::BF16)?;
            let values = random(&[b, a0.n_kv_heads, len, a0.head_dim], 25, DType::BF16)?;
            // A QSA layer's indexer cache must hold as many tokens as the keys.
            let indexer = match &a0.indexer {
                Some(ix) => IndexerCache {
                    tail: Some(random(
                        &[b, (ix.ratio - 1).min(len), ix.head_dim],
                        26,
                        DType::BF16,
                    )?),
                    blocks: Some(random(&[b, len / ix.ratio, ix.head_dim], 27, DType::BF16)?),
                    len,
                },
                None => IndexerCache::default(),
            };
            rows.push(measure(
                &format!("attention full x{} (kv {len})", attns.len()),
                reps,
                || {
                    let mut outs = Vec::new();
                    for a in &attns {
                        let mut kv = KvCache::from_arrays(keys.try_clone()?, values.try_clone()?)
                            .with_indexer(indexer.try_clone()?);
                        outs.push(a.forward_cached(&x, b, s, &mut kv, len)?);
                        let (k, v) = kv.take_views()?.expect("kv");
                        outs.push(k);
                        outs.push(v);
                        for arr in kv.indexer.arrays() {
                            outs.push(arr.try_clone()?);
                        }
                    }
                    Ok(outs)
                },
            )?);
        }
    }

    // MoE
    let n = model.layers.len();
    rows.push(measure(&format!("moe full x{n}"), reps, || {
        let mut outs = Vec::new();
        for l in &model.layers {
            outs.push(l.mlp.forward(&x, b, s)?);
        }
        Ok(outs)
    })?);
    let top_k = cfg.top_k;
    let route = |l: &super::layers::DecoderLayer| -> R<(MlxArray, MlxArray)> {
        let router = x.astype(DType::F32)?;
        let logits = router.matmul(&l.mlp.gate_t)?;
        let neg = logits.multiply_scalar(-1.0)?;
        let idx = neg.argpartition(top_k as i32 - 1, 2)?;
        let idx = idx.slice(&[0, 0, 0], &[1, 1, top_k as i32], &[1, 1, 1])?;
        let scores = logits.take_along_axis(&idx, 2)?;
        let w = scores.softmax(2)?;
        Ok((idx, w))
    };
    rows.push(measure(
        &format!("  moe: router+topk+softmax x{n}"),
        reps,
        || {
            let mut outs = Vec::new();
            for l in &model.layers {
                let (idx, w) = route(l)?;
                outs.push(idx);
                outs.push(w);
            }
            Ok(outs)
        },
    )?);
    rows.push(measure(
        &format!("  moe: router matmul only x{n}"),
        reps,
        || {
            let mut outs = Vec::new();
            for l in &model.layers {
                outs.push(x.astype(DType::F32)?.matmul(&l.mlp.gate_t)?);
            }
            Ok(outs)
        },
    )?);
    let mut idxs = Vec::new();
    for l in &model.layers {
        let (idx, _) = route(l)?;
        idx.eval()?;
        idxs.push(idx);
    }
    rows.push(measure(&format!("  moe: switch glu x{n}"), reps, || {
        let mut outs = Vec::new();
        for (l, idx) in model.layers.iter().zip(&idxs) {
            let policy = l.mlp.cfg.policy(b * s * top_k);
            outs.push(l.mlp.switch.forward(&x, idx, b, s, top_k, &policy)?);
        }
        Ok(outs)
    })?);
    let x5 = reshape(&x, &[b, s, 1, 1, d])?;
    rows.push(measure(
        &format!("  moe: gate+up gather_qmm only x{n}"),
        reps,
        || {
            let mut outs = Vec::new();
            for (l, idx) in model.layers.iter().zip(&idxs) {
                outs.push(l.mlp.switch.up.forward(&x5, idx, false)?);
                outs.push(l.mlp.switch.gate.forward(&x5, idx, false)?);
            }
            Ok(outs)
        },
    )?);
    let act = random(&[b, s, top_k, 1, cfg.moe_hidden], 26, DType::BF16)?;
    rows.push(measure(
        &format!("  moe: down gather_qmm only x{n}"),
        reps,
        || {
            let mut outs = Vec::new();
            for (l, idx) in model.layers.iter().zip(&idxs) {
                outs.push(l.mlp.switch.down.forward(&act, idx, false)?);
            }
            Ok(outs)
        },
    )?);
    rows.push(measure(
        &format!("  moe: shared expert+gate x{n}"),
        reps,
        || {
            let mut outs = Vec::new();
            for l in &model.layers {
                outs.push(l.mlp.shared.forward(&x)?);
                outs.push(l.mlp.shared_gate.forward(&x)?.sigmoid()?);
            }
            Ok(outs)
        },
    )?);

    // PLE
    for l in &model.layers {
        if let Some(ple) = &l.ple {
            let conv = zeros(&[b, ple.state_len, d * hc], DType::BF16)?;
            let prev = ple.ngram.cfg.size - 1;
            rows.push(measure("ple x1", reps, || {
                let mut st = PleState {
                    history: vec![1234; prev],
                    histories: Vec::new(),
                    conv: Some(conv.try_clone()?),
                };
                let out = ple.forward_cached(&h, &[4321], b, s, &mut st)?;
                Ok(vec![out, st.conv.take().expect("conv")])
            })?);
        }
    }

    // Head
    rows.push(measure("final mixer+lm_head+argmax x1", reps, || {
        let (mixed, _) = model.mixer.forward(&h, b, s)?;
        let logits = match &model.lm_head {
            Some(head) => head.forward(&mixed)?,
            None => model.embed.as_linear(&mixed)?,
        };
        Ok(vec![logits.argmax()?])
    })?);
    rows.push(measure("  lm_head qmm only x1", reps, || {
        let logits = match &model.lm_head {
            Some(head) => head.forward(&x)?,
            None => model.embed.as_linear(&x)?,
        };
        Ok(vec![logits])
    })?);
    Ok(rows)
}

/// GPU cost of each fused kernel in isolation, one row per kernel family.
pub fn fused_components(model: &Model, reps: usize) -> R<Vec<Row>> {
    let cfg = &model.cfg;
    let d = cfg.hidden;
    let hc = cfg.hc;
    let x = random(&[1, 1, d], 11, DType::BF16)?;
    let h = random(&[1, 1, d * hc], 12, DType::BF16)?;
    let inj = random(&[1, 1, hc], 13, DType::BF16)?;
    let mut rows = Vec::new();
    rows.push(measure("noop (1 add)", reps, || Ok(vec![x.add(&x)?]))?);
    super::fused::with_shared(|fused| {
        rows.push(measure("F norm x40", reps, || {
            let mut outs = Vec::new();
            for l in &model.layers {
                outs.push(fused.norm(&l.attn_hyper, &h)?);
            }
            Ok(outs)
        })?);
        rows.push(measure("F inject_norm x40", reps, || {
            let mut outs = Vec::new();
            for l in &model.layers {
                let (a, n) = fused.inject_norm(&l.attn_hyper, &h, &x, &inj)?;
                outs.push(a);
                outs.push(n);
            }
            Ok(outs)
        })?);
        let normed = fused.norm(&model.layers[0].attn_hyper, &h)?;
        normed.eval()?;
        rows.push(measure("F mix (down+up) x40", reps, || {
            let mut outs = Vec::new();
            for l in &model.layers {
                let (m, i) = fused.mix(&l.attn_hyper, &normed)?;
                outs.push(m);
                outs.push(i);
            }
            Ok(outs)
        })?);
        let gdns: Vec<_> = model
            .layers
            .iter()
            .filter_map(|l| match &l.mixer {
                Mixer::Linear(g) => Some(g),
                Mixer::Full(_) => None,
            })
            .collect();
        let Some(g0) = gdns.first() else {
            return Ok(());
        };
        let conv0 = zeros(&[1, g0.conv_kernel - 1, g0.conv_dim], DType::BF16)?;
        let rec0 = random(&[1, g0.n_v, g0.dv, g0.dk], 15, DType::F32)?;
        rows.push(measure(
            &format!("F gdn full x{}", gdns.len()),
            reps,
            || {
                let mut outs = Vec::new();
                for g in &gdns {
                    let mut st = GdnState {
                        conv: Some(conv0.try_clone()?),
                        recurrent: Some(rec0.try_clone()?),
                    };
                    outs.push(g.forward_fused(fused, &x, &mut st)?);
                    outs.push(st.conv.take().expect("conv"));
                    outs.push(st.recurrent.take().expect("rec"));
                }
                Ok(outs)
            },
        )?);
        rows.push(measure(
            &format!("F gdn_proj x{}", gdns.len()),
            reps,
            || {
                let mut outs = Vec::new();
                for g in &gdns {
                    let p = fused.gdn_proj(g, &x)?;
                    outs.extend([p.qkv, p.z, p.b, p.a]);
                }
                Ok(outs)
            },
        )?);
        let proj = fused.gdn_proj(g0, &x)?;
        tachyon_mlx::eval(&[
            proj.qkv.try_clone()?,
            proj.z.try_clone()?,
            proj.b.try_clone()?,
            proj.a.try_clone()?,
        ])?;
        rows.push(measure(
            &format!("F gdn_pre x{}", gdns.len()),
            reps,
            || {
                let mut outs = Vec::new();
                for g in &gdns {
                    let p = fused.gdn_pre(g, &proj, &conv0)?;
                    outs.extend([p.q, p.k, p.v, p.conv, p.beta, p.g]);
                }
                Ok(outs)
            },
        )?);
        let y = random(&[1, 1, g0.n_v, g0.dv], 16, DType::BF16)?;
        rows.push(measure(
            &format!("F gdn_out x{}", gdns.len()),
            reps,
            || {
                let mut outs = Vec::new();
                for g in &gdns {
                    outs.push(fused.gdn_out(g, &y, &proj.z)?);
                }
                Ok(outs)
            },
        )?);
        let flat = random(&[1, 1, g0.value_dim], 17, DType::BF16)?;
        rows.push(measure(
            &format!("  out_proj qmm x{}", gdns.len()),
            reps,
            || {
                let mut outs = Vec::new();
                for g in &gdns {
                    outs.push(g.out_proj.forward(&flat)?);
                }
                Ok(outs)
            },
        )?);
        rows.push(measure(
            &format!("  4 in_proj qmm x{}", gdns.len()),
            reps,
            || {
                let mut outs = Vec::new();
                for g in &gdns {
                    outs.push(g.in_proj_qkv.forward(&x)?);
                    outs.push(g.in_proj_z.forward(&x)?);
                    outs.push(g.in_proj_b.forward(&x)?);
                    outs.push(g.in_proj_a.forward(&x)?);
                }
                Ok(outs)
            },
        )?);
        Ok(())
    })?;
    Ok(rows)
}

#[derive(Clone, Copy, Default)]
struct Skip {
    moe: bool,
    gdn: bool,
    attn: bool,
    mix: bool,
    head: bool,
}

fn dup(a: &Option<MlxArray>) -> R<Option<MlxArray>> {
    a.as_ref().map(MlxArray::try_clone).transpose()
}

fn clone_cache(cache: &Cache) -> R<Cache> {
    let mut layers = Vec::with_capacity(cache.layers.len());
    for l in &cache.layers {
        layers.push(LayerCache {
            kv: match &l.kv {
                Some(kv) => Some(kv.try_clone()?),
                None => None,
            },
            gdn: match &l.gdn {
                Some(g) => Some(GdnState {
                    conv: dup(&g.conv)?,
                    recurrent: dup(&g.recurrent)?,
                }),
                None => None,
            },
            ple: match &l.ple {
                Some(p) => Some(PleState {
                    history: p.history.clone(),
                    histories: p.histories.clone(),
                    conv: dup(&p.conv)?,
                }),
                None => None,
            },
        });
    }
    Ok(Cache {
        layers,
        len: cache.len,
    })
}

fn cache_arrays(cache: &Cache) -> R<Vec<MlxArray>> {
    let mut out = Vec::new();
    for l in &cache.layers {
        if let Some((k, v)) = l.kv.as_ref().map(KvCache::views).transpose()?.flatten() {
            out.push(k);
            out.push(v);
        }
        let slots = [
            l.gdn.as_ref().and_then(|g| g.conv.as_ref()),
            l.gdn.as_ref().and_then(|g| g.recurrent.as_ref()),
            l.ple.as_ref().and_then(|p| p.conv.as_ref()),
        ];
        for a in slots.into_iter().flatten() {
            out.push(a.try_clone()?);
        }
        if let Some(kv) = &l.kv {
            for a in kv.indexer.arrays() {
                out.push(a.try_clone()?);
            }
        }
    }
    Ok(out)
}

fn ablated_step(
    model: &Model,
    fused: &Fused,
    cache: &mut Cache,
    tok: u32,
    skip: Skip,
) -> R<MlxArray> {
    let ids = [tok];
    let d = model.cfg.hidden as i32;
    let hc = model.cfg.hc as i32;
    let offset = cache.len;
    let stub = |normed: &MlxArray| -> R<(MlxArray, MlxArray)> {
        let x = normed
            .slice(&[0, 0, 0], &[1, 1, d], &[1, 1, 1])?
            .contiguous()?;
        let inject = normed
            .slice(&[0, 0, 0], &[1, 1, hc], &[1, 1, 1])?
            .contiguous()?;
        Ok((x, inject))
    };
    let mut hyper = model.embed_input(&ids)?;
    let mut pending: Option<(MlxArray, MlxArray)> = None;
    for (index, layer) in model.layers.iter().enumerate() {
        let lc = &mut cache.layers[index];
        let (h, normed) = match (&layer.ple, pending.take()) {
            (None, Some((x, inject))) => {
                fused.inject_norm(&layer.attn_hyper, &hyper, &x, &inject)?
            }
            (None, None) => {
                let normed = fused.norm(&layer.attn_hyper, &hyper)?;
                (hyper, normed)
            }
            (Some(ple), p) => {
                let h = match p {
                    Some((x, inject)) => inject_hyper(&hyper, &x, &inject, 1, 1)?,
                    None => hyper,
                };
                let extra = ple.forward_cached(&h, &ids, 1, 1, lc.ple.as_mut().expect("ple"))?;
                let h = h.add(&extra)?;
                let normed = fused.norm(&layer.attn_hyper, &h)?;
                (h, normed)
            }
        };
        let (x, inject) = if skip.mix {
            stub(&normed)?
        } else {
            fused.mix(&layer.attn_hyper, &normed)?
        };
        let x = match &layer.mixer {
            Mixer::Linear(_) if skip.gdn => x,
            Mixer::Full(_) if skip.attn => x,
            Mixer::Linear(gdn) => gdn.forward_fused(fused, &x, lc.gdn.as_mut().expect("gdn"))?,
            Mixer::Full(attn) => {
                attn.forward_cached(&x, 1, 1, lc.kv.as_mut().expect("kv"), offset)?
            }
        };
        let (after, normed) = fused.inject_norm(&layer.mlp_hyper, &h, &x, &inject)?;
        let (x, inject) = if skip.mix {
            stub(&normed)?
        } else {
            fused.mix(&layer.mlp_hyper, &normed)?
        };
        let x = if skip.moe {
            x
        } else if layer.mlp_fused {
            fused.moe(&layer.mlp, &x)?
        } else {
            layer.mlp.forward(&x, 1, 1)?
        };
        hyper = after;
        pending = Some((x, inject));
    }
    let normed = match &pending {
        Some((x, inject)) => fused.inject_norm(&model.mixer, &hyper, x, inject)?.1,
        None => fused.norm(&model.mixer, &hyper)?,
    };
    let mixed = if skip.mix {
        stub(&normed)?.0
    } else {
        fused.mix(&model.mixer, &normed)?.0
    };
    if skip.head {
        return Ok(mixed);
    }
    let logits = match &model.lm_head {
        Some(head) => head.forward(&mixed)?,
        None => model.embed.as_linear(&mixed)?,
    };
    logits.argmax()
}

/// One decode step with a block family left out; the drop against the first
/// row is that family's cost inside the real step.
pub fn ablation(model: &Model, prompt: &[u32], reps: usize) -> R<Vec<Row>> {
    let mut cache = model.new_cache();
    let split = prompt.len() - 1;
    model.forward_cached(&mut cache, &prompt[..split])?;
    let logits = model.forward_cached(&mut cache, &prompt[split..])?;
    let mut tok = logits.argmax()?.to_vec_i32()?[0] as u32;
    for _ in 0..8 {
        let logits = model.forward_cached(&mut cache, &[tok])?;
        tok = logits.argmax()?.to_vec_i32()?[0] as u32;
    }
    tachyon_mlx::eval(&cache_arrays(&cache)?)?;
    let on = Skip::default();
    let off = Skip {
        moe: true,
        gdn: true,
        attn: true,
        mix: true,
        head: true,
    };
    let variants = [
        ("A all blocks", on),
        ("A without MoE", Skip { moe: true, ..on }),
        ("A without GDN", Skip { gdn: true, ..on }),
        ("A without attention", Skip { attn: true, ..on }),
        ("A without hyper mixers", Skip { mix: true, ..on }),
        ("A without lm_head+argmax", Skip { head: true, ..on }),
        ("A skeleton (norms, PLE, embed)", off),
        ("A all blocks (again)", on),
        ("A only hyper mixers", Skip { mix: false, ..off }),
        ("A only GDN", Skip { gdn: false, ..off }),
        ("A only MoE", Skip { moe: false, ..off }),
        ("A only attention", Skip { attn: false, ..off }),
        ("A only lm_head+argmax", Skip { head: false, ..off }),
    ];
    let mut rows = Vec::new();
    super::fused::with_shared(|fused| {
        for (name, skip) in variants {
            rows.push(measure(name, reps, || {
                let mut step = clone_cache(&cache)?;
                Ok(vec![ablated_step(model, fused, &mut step, tok, skip)?])
            })?);
        }
        Ok(())
    })?;
    Ok(rows)
}

fn ablated_prefill(model: &Model, ids: &[u32], skip: Skip) -> R<Vec<MlxArray>> {
    let s = ids.len();
    let d = model.cfg.hidden as i32;
    let hc = model.cfg.hc as i32;
    let mut cache = model.new_cache();
    let stub = |hyper: &MlxArray| -> R<(MlxArray, Option<MlxArray>)> {
        let x = hyper
            .slice(&[0, 0, 0], &[1, s as i32, d], &[1, 1, 1])?
            .contiguous()?;
        let inject = hyper
            .slice(&[0, 0, 0], &[1, s as i32, hc], &[1, 1, 1])?
            .contiguous()?;
        Ok((x, Some(inject)))
    };
    let mut h = model.embed_input(ids)?;
    for (index, layer) in model.layers.iter().enumerate() {
        let lc = &mut cache.layers[index];
        let h_in = match &layer.ple {
            Some(ple) => {
                h.add(&ple.forward_cached(&h, ids, 1, s, lc.ple.as_mut().expect("ple"))?)?
            }
            None => h,
        };
        let (x, inject) = if skip.mix {
            stub(&h_in)?
        } else {
            layer.attn_hyper.forward(&h_in, 1, s)?
        };
        let x = match &layer.mixer {
            Mixer::Linear(_) if skip.gdn => x,
            Mixer::Full(_) if skip.attn => x,
            Mixer::Linear(gdn) => gdn.forward_cached(&x, 1, s, lc.gdn.as_mut().expect("gdn"))?,
            Mixer::Full(attn) => attn.forward_cached(&x, 1, s, lc.kv.as_mut().expect("kv"), 0)?,
        };
        let after = inject_hyper(&h_in, &x, &inject.expect("inject"), 1, s)?;
        let (x, inject) = if skip.mix {
            stub(&after)?
        } else {
            layer.mlp_hyper.forward(&after, 1, s)?
        };
        let x = if skip.moe {
            x
        } else {
            layer.mlp.forward(&x, 1, s)?
        };
        h = inject_hyper(&after, &x, &inject.expect("inject"), 1, s)?;
    }
    cache.len = s;
    let mut out = cache_arrays(&cache)?;
    out.push(h);
    Ok(out)
}

/// One prefill chunk of `ids.len()` positions from an empty cache, with a
/// block family left out (`P` rows), plus the real chunk for reference.
pub fn prefill_ablation(model: &Model, ids: &[u32], reps: usize) -> R<Vec<Row>> {
    let on = Skip::default();
    let off = Skip {
        moe: true,
        gdn: true,
        attn: true,
        mix: true,
        head: true,
    };
    let s = ids.len();
    let variants = [
        ("all blocks", on),
        ("without MoE", Skip { moe: true, ..on }),
        ("without GDN", Skip { gdn: true, ..on }),
        ("without attention", Skip { attn: true, ..on }),
        ("without hyper mixers", Skip { mix: true, ..on }),
        ("skeleton (embed, PLE)", off),
        ("only hyper mixers", Skip { mix: false, ..off }),
        ("only GDN", Skip { gdn: false, ..off }),
        ("only MoE", Skip { moe: false, ..off }),
        ("only attention", Skip { attn: false, ..off }),
    ];
    let mut rows = vec![measure(&format!("P{s} real chunk"), reps, || {
        let mut cache = model.new_cache();
        model.forward_cached(&mut cache, ids)?;
        cache_arrays(&cache)
    })?];
    for (name, skip) in variants {
        rows.push(measure(&format!("P{s} {name}"), reps, || {
            ablated_prefill(model, ids, skip)
        })?);
    }
    Ok(rows)
}

/// Time to the first token for prompts of each length in `lengths`, built by
/// cycling `ids`: the reference split (all but the last position in one
/// chunk, then the last one) and its argmax.
pub fn prefill_lengths(model: &Model, ids: &[u32], lengths: &[usize], reps: usize) -> R<Vec<Row>> {
    let mut rows = Vec::new();
    for &n in lengths {
        let prompt: Vec<u32> = ids.iter().copied().cycle().take(n).collect();
        rows.push(measure(&format!("TTFT {n} tokens"), reps, || {
            let mut cache = model.new_cache();
            model.forward_cached(&mut cache, &prompt[..n - 1])?;
            Ok(vec![
                model
                    .forward_cached(&mut cache, &prompt[n - 1..])?
                    .argmax()?,
            ])
        })?);
    }
    Ok(rows)
}

/// The GDN half of a prefill chunk of `s` positions, part by part, over every
/// linear-attention layer; each part starts from evaluated inputs.
pub fn gdn_prefill_parts(model: &Model, s: usize, reps: usize) -> R<Vec<Row>> {
    let gdns: Vec<_> = model
        .layers
        .iter()
        .filter_map(|l| match &l.mixer {
            Mixer::Linear(g) => Some(g),
            Mixer::Full(_) => None,
        })
        .collect();
    let g0 = gdns[0];
    let n = gdns.len();
    let x = random(&[1, s, model.cfg.hidden], 21, DType::BF16)?;
    let mixed = random(&[1, s, g0.conv_dim], 22, DType::BF16)?;
    let conv0 = zeros(&[1, g0.conv_kernel - 1, g0.conv_dim], DType::BF16)?;
    let qk = random(&[1, s, g0.n_k, g0.dk], 23, DType::BF16)?;
    let v = random(&[1, s, g0.n_v, g0.dv], 24, DType::BF16)?;
    let gate = random(&[1, s, g0.n_v], 25, DType::F32)?;
    let beta = random(&[1, s, g0.n_v], 26, DType::BF16)?;
    let rec0 = zeros(&[1, g0.n_v, g0.dv, g0.dk], DType::F32)?;
    let out = random(&[1, s, g0.n_v, g0.dv], 27, DType::BF16)?;
    let z = random(&[1, s, g0.n_v, g0.dv], 28, DType::BF16)?;
    let flat = random(&[1, s, g0.value_dim], 29, DType::BF16)?;
    let mut rows = Vec::new();
    rows.push(measure(&format!("G{s} full x{n}"), reps, || {
        let mut outs = Vec::new();
        for g in &gdns {
            let mut st = GdnState {
                conv: None,
                recurrent: None,
            };
            outs.push(g.forward_cached(&x, 1, s, &mut st)?);
            outs.extend(st.conv.take());
            outs.extend(st.recurrent.take());
        }
        Ok(outs)
    })?);
    rows.push(measure(&format!("G{s} in_proj qkv x{n}"), reps, || {
        gdns.iter().map(|g| g.in_proj_qkv.forward(&x)).collect()
    })?);
    rows.push(measure(&format!("G{s} in_proj z x{n}"), reps, || {
        gdns.iter().map(|g| g.in_proj_z.forward(&x)).collect()
    })?);
    rows.push(measure(&format!("G{s} in_proj b+a x{n}"), reps, || {
        let mut outs = Vec::new();
        for g in &gdns {
            outs.push(g.in_proj_b.forward(&x)?);
            outs.push(g.in_proj_a.forward(&x)?);
        }
        Ok(outs)
    })?);
    rows.push(measure(&format!("G{s} conv+silu x{n}"), reps, || {
        let mut outs = Vec::new();
        for g in &gdns {
            let input = tachyon_mlx::concatenate(&[&conv0, &mixed], 1)?;
            outs.push(input.conv1d(&g.conv, 1, 0, 1, g.conv_dim as i32)?.silu()?);
        }
        Ok(outs)
    })?);
    rows.push(measure(&format!("G{s} qk norm x{n}"), reps, || {
        let mut outs = Vec::new();
        for _ in &gdns {
            outs.push(qk.rms_norm(None, 1e-6)?.multiply_scalar(0.5)?);
            outs.push(qk.rms_norm(None, 1e-6)?.multiply_scalar(0.5)?);
        }
        Ok(outs)
    })?);
    rows.push(measure(
        &format!("G{s} recurrence kernel x{n}"),
        reps,
        || {
            let mut outs = Vec::new();
            for g in &gdns {
                let (y, st) = super::gdn::with_shared(|kernel| {
                    kernel.forward(
                        &qk, &qk, &v, &gate, &beta, &rec0, 1, s, g.n_k, g.n_v, g.dk, g.dv,
                    )
                })?;
                outs.push(y);
                outs.push(st);
            }
            Ok(outs)
        },
    )?);
    rows.push(measure(&format!("G{s} gated norm x{n}"), reps, || {
        gdns.iter().map(|g| g.norm.forward(&out, &z)).collect()
    })?);
    rows.push(measure(&format!("G{s} out_proj x{n}"), reps, || {
        gdns.iter().map(|g| g.out_proj.forward(&flat)).collect()
    })?);
    Ok(rows)
}

/// One quantized projection of the GDN qkv shape at `m` rows, for each `m`:
/// shows where MLX switches kernels and what a partly filled tile costs.
pub fn qmm_rows(model: &Model, ms: &[usize], reps: usize) -> R<Vec<Row>> {
    let g0 = model
        .layers
        .iter()
        .find_map(|l| match &l.mixer {
            Mixer::Linear(g) => Some(g),
            Mixer::Full(_) => None,
        })
        .expect("a GDN layer");
    let mut rows = Vec::new();
    for &m in ms {
        let x = random(&[1, m, model.cfg.hidden], 31, DType::BF16)?;
        rows.push(measure(
            &format!("qmm 8192x2048 at M={m} x30"),
            reps,
            || (0..30).map(|_| g0.in_proj_qkv.forward(&x)).collect(),
        )?);
    }
    Ok(rows)
}

/// The MoE half of a prefill chunk of `s` positions, part by part, over every
/// layer; each part starts from evaluated inputs.
pub fn moe_prefill_parts(model: &Model, s: usize, reps: usize) -> R<Vec<Row>> {
    let moes: Vec<_> = model.layers.iter().map(|l| &l.mlp).collect();
    let n = moes.len();
    let m0 = moes[0];
    let k = m0.top_k;
    let d = model.cfg.hidden;
    let rows_n = s * k;
    let policy = m0.cfg.policy(rows_n);
    let x = random(&[1, s, d], 41, DType::BF16)?;
    let logits = x.astype(policy.router_dtype)?.matmul(&m0.gate_t)?;
    let idx = logits
        .multiply_scalar(-1.0)?
        .argpartition(k as i32 - 1, 2)?
        .slice(&[0, 0, 0], &[1, s as i32, k as i32], &[1, 1, 1])?;
    let sorted = super::moe::sort_routed_rows(&idx, 1, s, k)?;
    let x5 = reshape(&x, &[1, s, 1, 1, d])?;
    let repeat = zeros(&[1, s, k, 1, d], DType::BF16)?;
    let x_in = reshape(
        &reshape(&x5.add(&repeat)?, &[rows_n, 1, d])?.take(&sorted.order, 0)?,
        &[1, s, k, 1, d],
    )?;
    let gather_idx = if policy.sort_rows {
        &sorted.indices
    } else {
        &idx
    };
    let x_g = if policy.sort_rows {
        x_in.try_clone()?
    } else {
        x5.try_clone()?
    };
    let sorted_qmm =
        policy.sort_rows && std::env::var("TACHYON_SORTED_QMM").map_or(true, |v| v != "0");
    let hidden = m0.switch.gate.w.weight.shape()[1];
    let act = random(&[1, s, k, 1, hidden], 42, DType::BF16)?;
    let down = random(&[1, s, k, d], 43, DType::BF16)?;
    let w = random(&[1, s, k, 1], 44, DType::F32)?;
    tachyon_mlx::eval(&[
        idx.try_clone()?,
        sorted.indices.try_clone()?,
        sorted.order.try_clone()?,
        sorted.inverse.try_clone()?,
        x_in.try_clone()?,
        logits.try_clone()?,
    ])?;
    println!(
        "M{s}: policy sort_rows={} fuse_gate_up={} sorted_qmm={sorted_qmm} router {:?}",
        policy.sort_rows, policy.fuse_gate_up, policy.router_dtype
    );
    let mut rows = Vec::new();
    rows.push(measure(&format!("M{s} full x{n}"), reps, || {
        moes.iter().map(|m| m.forward(&x, 1, s)).collect()
    })?);
    rows.push(measure(
        &format!("M{s} router+topk+softmax x{n}"),
        reps,
        || {
            let mut outs = Vec::new();
            for m in &moes {
                let logits = x.astype(policy.router_dtype)?.matmul(&m.gate_t)?;
                let idx = logits
                    .multiply_scalar(-1.0)?
                    .argpartition(k as i32 - 1, 2)?
                    .slice(&[0, 0, 0], &[1, s as i32, k as i32], &[1, 1, 1])?;
                let scores = logits.take_along_axis(&idx, 2)?;
                outs.push(scores.astype(policy.score_dtype)?.softmax(2)?);
                outs.push(idx);
            }
            Ok(outs)
        },
    )?);
    rows.push(measure(&format!("M{s} sort rows x{n}"), reps, || {
        let mut outs = Vec::new();
        for _ in &moes {
            let s2 = super::moe::sort_routed_rows(&idx, 1, s, k)?;
            outs.extend([s2.indices, s2.order, s2.inverse]);
        }
        Ok(outs)
    })?);
    rows.push(measure(
        &format!("M{s} repeat+permute x x{n}"),
        reps,
        || {
            let mut outs = Vec::new();
            for _ in &moes {
                let all = reshape(&x5.add(&repeat)?, &[rows_n, 1, d])?;
                outs.push(all.take(&sorted.order, 0)?);
            }
            Ok(outs)
        },
    )?);
    rows.push(measure(&format!("M{s} gather gate+up x{n}"), reps, || {
        let mut outs = Vec::new();
        for m in &moes {
            if policy.fuse_gate_up {
                let (g, u) = m
                    .switch
                    .fused_gate_up()?
                    .gate_up(&x_g, gather_idx, sorted_qmm)?;
                outs.extend([g, u]);
            } else {
                outs.push(m.switch.up.forward(&x_g, gather_idx, sorted_qmm)?);
                outs.push(m.switch.gate.forward(&x_g, gather_idx, sorted_qmm)?);
            }
        }
        Ok(outs)
    })?);
    rows.push(measure(&format!("M{s} silu*up x{n}"), reps, || {
        let mut outs = Vec::new();
        for _ in &moes {
            outs.push(act.silu()?.multiply(&act)?);
        }
        Ok(outs)
    })?);
    rows.push(measure(&format!("M{s} gather down x{n}"), reps, || {
        moes.iter()
            .map(|m| m.switch.down.forward(&act, gather_idx, sorted_qmm))
            .collect()
    })?);
    rows.push(measure(
        &format!("M{s} unpermute+weighted sum x{n}"),
        reps,
        || {
            let mut outs = Vec::new();
            for _ in &moes {
                let back = reshape(
                    &reshape(&down, &[rows_n, d])?.take(&sorted.inverse, 0)?,
                    &[1, s, k, d],
                )?;
                outs.push(back.multiply(&w)?.sum(&[2], false)?.astype(DType::BF16)?);
            }
            Ok(outs)
        },
    )?);
    rows.push(measure(
        &format!("M{s} shared expert+gate x{n}"),
        reps,
        || {
            let mut outs = Vec::new();
            for m in &moes {
                let shared = m.shared.forward(&x)?;
                let gate = m.shared_gate.forward(&x)?.sigmoid()?;
                outs.push(gate.multiply(&shared)?);
            }
            Ok(outs)
        },
    )?);
    Ok(rows)
}

/// The fused prefill path at `s` positions split by block type, each row
/// built over every layer that has the block, on real weights.
pub fn prefill_parts(model: &Model, ids: &[u32], s: usize, reps: usize) -> R<Vec<Row>> {
    let d = model.cfg.hidden;
    let hc = model.cfg.hc;
    let hyper = random(&[1, s, hc * d], 51, DType::BF16)?;
    let x = random(&[1, s, d], 52, DType::BF16)?;
    let n = model.layers.len();
    let mut rows = Vec::new();
    let chunk: Vec<u32> = ids.iter().copied().cycle().take(s).collect();
    rows.push(measure(&format!("S{s} forward_cached"), reps, || {
        let mut cache = model.new_cache();
        let logits = model.forward_cached(&mut cache, &chunk)?;
        let mut outs = vec![logits];
        outs.extend(cache_arrays(&cache)?);
        Ok(outs)
    })?);
    super::fused::with_shared(|fused| {
        let (inject, normed) = {
            let m = &model.layers[0].attn_hyper;
            let normed = fused.norm(m, &hyper)?;
            let (_, inject) = fused.mix_rows(m, &normed)?;
            tachyon_mlx::eval(&[inject.try_clone()?, normed.try_clone()?])?;
            (inject, normed)
        };
        rows.push(measure(
            &format!("S{s} mixer norm x{}", 2 * n),
            reps,
            || {
                let mut outs = Vec::new();
                for l in &model.layers {
                    outs.push(fused.norm(&l.attn_hyper, &hyper)?);
                    outs.push(fused.norm(&l.mlp_hyper, &hyper)?);
                }
                Ok(outs)
            },
        )?);
        rows.push(measure(
            &format!("S{s} mixer inject_norm x{}", 2 * n),
            reps,
            || {
                let mut outs = Vec::new();
                for l in &model.layers {
                    let (h, nd) = fused.inject_norm(&l.attn_hyper, &hyper, &x, &inject)?;
                    outs.extend([h, nd]);
                    let (h, nd) = fused.inject_norm(&l.mlp_hyper, &hyper, &x, &inject)?;
                    outs.extend([h, nd]);
                }
                Ok(outs)
            },
        )?);
        rows.push(measure(&format!("S{s} mix_rows x{}", 2 * n), reps, || {
            let mut outs = Vec::new();
            for l in &model.layers {
                let (m, i) = fused.mix_rows(&l.attn_hyper, &normed)?;
                outs.extend([m, i]);
                let (m, i) = fused.mix_rows(&l.mlp_hyper, &normed)?;
                outs.extend([m, i]);
            }
            Ok(outs)
        })?);
        rows.push(measure(
            &format!("S{s} mixer qmm down+up x{}", 2 * n),
            reps,
            || {
                let mut outs = Vec::new();
                for l in &model.layers {
                    for m in [&l.attn_hyper, &l.mlp_hyper] {
                        let down = m.down.forward(&normed)?;
                        let low =
                            down.slice(&[0, 0, 0], &[1, s as i32, m.lowrank as i32], &[1, 1, 1])?;
                        outs.push(m.up.forward(&low)?);
                    }
                }
                Ok(outs)
            },
        )?);
        let gdns: Vec<_> = model
            .layers
            .iter()
            .filter_map(|l| match &l.mixer {
                Mixer::Linear(g) => Some(g),
                Mixer::Full(_) => None,
            })
            .collect();
        rows.push(measure(
            &format!("S{s} GDN rows x{}", gdns.len()),
            reps,
            || {
                let mut outs = Vec::new();
                for g in &gdns {
                    let mut st = GdnState {
                        conv: None,
                        recurrent: None,
                    };
                    outs.push(g.forward_rows(fused, &x, 1, s, &mut st)?);
                    outs.extend(st.conv.take());
                    outs.extend(st.recurrent.take());
                }
                Ok(outs)
            },
        )?);
        rows.push(measure(
            &format!("S{s} GDN 4 proj + out_proj x{}", gdns.len()),
            reps,
            || {
                let mut outs = Vec::new();
                let flat = random(&[1, s, gdns[0].value_dim], 53, DType::BF16)?;
                for g in &gdns {
                    outs.push(g.in_proj_qkv.forward(&x)?);
                    outs.push(g.in_proj_z.forward(&x)?);
                    outs.push(g.in_proj_b.forward(&x)?);
                    outs.push(g.in_proj_a.forward(&x)?);
                    outs.push(g.out_proj.forward(&flat)?);
                }
                Ok(outs)
            },
        )?);
        let attns: Vec<_> = model
            .layers
            .iter()
            .filter_map(|l| match &l.mixer {
                Mixer::Full(a) => Some(a),
                Mixer::Linear(_) => None,
            })
            .collect();
        rows.push(measure(
            &format!("S{s} attention x{}", attns.len()),
            reps,
            || {
                let mut outs = Vec::new();
                for a in &attns {
                    let mut kv = KvCache::default();
                    outs.push(a.forward_cached(&x, 1, s, &mut kv, 0)?);
                    if let Some((k, v)) = kv.take_views()? {
                        outs.push(k);
                        outs.push(v);
                    }
                    for arr in kv.indexer.arrays() {
                        outs.push(arr.try_clone()?);
                    }
                }
                Ok(outs)
            },
        )?);
        rows.push(measure(&format!("S{s} MoE x{n}"), reps, || {
            model
                .layers
                .iter()
                .map(|l| l.mlp.forward(&x, 1, s))
                .collect()
        })?);
        let ples: Vec<_> = model.layers.iter().filter_map(|l| l.ple.as_ref()).collect();
        rows.push(measure(&format!("S{s} PLE x{}", ples.len()), reps, || {
            let mut outs = Vec::new();
            for p in &ples {
                let mut st = PleState::default();
                outs.push(p.forward_cached(&hyper, &chunk, 1, s, &mut st)?);
            }
            Ok(outs)
        })?);
        Ok(())
    })?;
    Ok(rows)
}

/// Cost of one `chunk`-row prefill chunk after `offset` cached positions, for
/// each offset in `offsets` (ascending): the real chunk, then the same chunk
/// with a sync after every stage of every layer, summed by layer family and
/// stage. `ids` must hold at least `max(offsets) + chunk` tokens; the cache is
/// built in `build`-row chunks between offsets.
pub fn offset_stages(
    model: &Model,
    ids: &[u32],
    offsets: &[usize],
    chunk: usize,
    build: usize,
    reps: usize,
) -> R<Vec<Row>> {
    let mut rows = Vec::new();
    let mut base = model.new_cache();
    for &offset in offsets {
        while base.len < offset {
            let (start, end) = (base.len, (base.len + build).min(offset));
            let t = Instant::now();
            let logits = model.forward_cached_last(&mut base, &ids[start..end])?;
            let mut outs = cache_arrays(&base)?;
            outs.push(logits);
            tachyon_mlx::eval(&outs)?;
            if std::env::var_os("TACHYON_PROFILE_BUILD_LOG").is_some() {
                let m = tachyon_mlx::memory();
                eprintln!(
                    "build {start}..{end} {:.1} ms active {} MB cache {} MB peak {} MB",
                    t.elapsed().as_secs_f64() * 1e3,
                    m.active >> 20,
                    m.cache >> 20,
                    m.peak >> 20
                );
            }
        }
        if chunk == 1 {
            // Consecutive decode steps on one cache: only the first one pays
            // for sharing `base` (copy on write with the KV slab).
            let mut cache = clone_cache(&base)?;
            let mut times = Vec::new();
            for i in 0..reps + 3 {
                let t = Instant::now();
                let mut outs =
                    vec![model.forward_cached_last(&mut cache, &ids[offset + i..offset + i + 1])?];
                outs.extend(cache_arrays(&cache)?);
                tachyon_mlx::eval(&outs)?;
                if i >= 3 {
                    times.push(ms(t, Instant::now()));
                }
            }
            rows.push(Row {
                name: format!("O{offset} decode step (consecutive)"),
                build_ms: 0.0,
                encode_ms: 0.0,
                wait_ms: 0.0,
                total_ms: median(times),
            });
            continue;
        }
        let part = &ids[offset..offset + chunk];
        rows.push(measure(
            &format!("O{offset} S{chunk} real chunk"),
            reps,
            || {
                let mut cache = clone_cache(&base)?;
                let mut outs = vec![model.forward_cached_last(&mut cache, part)?];
                outs.extend(cache_arrays(&cache)?);
                Ok(outs)
            },
        )?);
        let mut sums: std::collections::BTreeMap<String, Vec<f64>> = Default::default();
        for rep in 0..reps + 1 {
            let mut cache = clone_cache(&base)?;
            stages_begin();
            let logits = model.forward_cached_last(&mut cache, part);
            let t = Instant::now();
            let logits = logits.and_then(|l| {
                let mut outs = vec![l];
                outs.extend(cache_arrays(&cache)?);
                tachyon_mlx::eval(&outs)
            });
            let tail = t.elapsed().as_secs_f64() * 1e3;
            let stages = stages_end();
            logits?;
            if rep == 0 {
                continue;
            }
            let mut acc: std::collections::BTreeMap<String, f64> = Default::default();
            for (layer, name, ms) in stages {
                let family = match &model.layers[layer].mixer {
                    Mixer::Full(_) => "attn-layer",
                    Mixer::Linear(_) => "gdn-layer",
                };
                *acc.entry(format!("{family} {name}")).or_default() += ms;
                *acc.entry("sum of stages".into()).or_default() += ms;
            }
            *acc.entry("head + tail".into()).or_default() += tail;
            for (k, v) in acc {
                sums.entry(k).or_default().push(v);
            }
        }
        for (k, v) in sums {
            let m = median(v);
            rows.push(Row {
                name: format!("O{offset} S{chunk} {k}"),
                build_ms: 0.0,
                encode_ms: 0.0,
                wait_ms: 0.0,
                total_ms: m,
            });
        }
    }
    Ok(rows)
}
