//! `Model::verify` over 3..=16 rows against one-row verifies on a synthetic
//! stack at the real layer shapes.

use tachyon_mlx::MlxArray;

use crate::qwen4::cache::{Cache, KV_BLOCK};
use crate::qwen4::config::{OutputGate, Qwen4Config};
use crate::qwen4::fused::tests::{Rng, gdn_layer, linear, mismatches, mixer, moe_layer, rand_bf16};
use crate::qwen4::layers::{
    Attention, DecoderLayer, GatedDeltaNet, GatedResidual, Mixer, Mlp, Moe, NGramEmbedding,
    NGramTable, PleLayer, RmsNorm, RmsNormGated, SwitchGlu, SwitchLinear,
};
use crate::qwen4::model::Model;
use crate::qwen4::qsa::Indexer;
use crate::qwen4::spec::Verified;
use crate::qwen4::weights::{QuantEmbedding, QuantLinear};

const COUNTS: [usize; 8] = [3, 4, 5, 7, 8, 9, 12, 16];
const VOCAB: usize = 4096;

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Kind {
    Gdn,
    Full,
}

fn config(kinds: &[Kind], ple_layer: usize, budget: usize) -> Qwen4Config {
    let types: Vec<&str> = kinds
        .iter()
        .map(|k| match k {
            Kind::Gdn => "linear_attention",
            Kind::Full => "full_attention",
        })
        .collect();
    let json = serde_json::json!({
        "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
        "tie_word_embeddings": false,
        "text_config": {
            "hidden_size": 2048,
            "num_hidden_layers": kinds.len(),
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": VOCAB,
            "rms_norm_eps": 1e-6,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "hc_count": 4,
            "hc_lowrank": 256,
            "ple_embed_dim": 2048,
            "ple_layer_ids": [ple_layer],
            "layer_types": types,
            "max_position_embeddings": 1048576,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25},
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "output_gate_type": "sigmoid",
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ngram_vocab_size_base": 500,
            "ple_conv_kernel_size": 4,
            "indexer_budget": budget,
            "indexer_n_heads": 4,
            "indexer_head_dim": 128,
            "indexer_kv_heads": 1,
            "indexer_compress_ratio": 4,
            "eos_token_id": 1,
        }
    });
    Qwen4Config::from_json_str(&json.to_string()).unwrap()
}

fn norm(rng: &mut Rng, dim: usize, group: Option<usize>) -> RmsNorm {
    RmsNorm {
        weight: rand_bf16(&[dim], rng, 0.4, 1.6),
        eps: 1e-6,
        group,
    }
}

fn attention(rng: &mut Rng, budget: usize) -> Attention {
    let indexer = Indexer {
        n_heads: 4,
        head_dim: 128,
        budget,
        ratio: 4,
        block_topk: budget / 4,
        rope_dim: 64,
        rope_theta: 1e7,
        proj: linear(rng, 5 * 128, 2048),
        q_norm: norm(rng, 128, None),
        k_norm: norm(rng, 128, None),
    };
    Attention {
        n_heads: 16,
        n_kv_heads: 2,
        head_dim: 256,
        scale: 256f64.powf(-0.5) as f32,
        q_proj: linear(rng, 16 * 256 * 2, 2048),
        k_proj: linear(rng, 512, 2048),
        v_proj: linear(rng, 512, 2048),
        o_proj: linear(rng, 2048, 16 * 256),
        q_norm: norm(rng, 256, None),
        k_norm: norm(rng, 256, None),
        rope_dim: 64,
        rope_theta: 1e7,
        indexer: Some(indexer),
        ane: None,
    }
}

fn embedding(rng: &mut Rng, rows: usize, width: usize) -> QuantEmbedding {
    let l = linear(rng, rows, width);
    QuantEmbedding {
        weight: l.weight,
        scales: l.scales,
        biases: l.biases,
        group_size: 64,
        bits: 4,
        mode: "affine".into(),
    }
}

fn ple(rng: &mut Rng, cfg: &Qwen4Config) -> PleLayer {
    let site = &cfg.ple[0];
    let width = 4 * 2048;
    PleLayer {
        ngram: NGramEmbedding {
            table: NGramTable::Device(embedding(rng, site.ngram.rows(), site.ngram.head_dim)),
            cfg: site.ngram.clone(),
        },
        key_proj: linear(rng, width, 2048),
        value_proj: linear(rng, 2048, 2048),
        norm_key: norm(rng, width, Some(2048)),
        norm_query: norm(rng, width, Some(2048)),
        norm_conv: norm(rng, width, Some(2048)),
        conv: rand_bf16(&[width, 4, 1], rng, -0.5, 0.5),
        dilation: site.ngram.size,
        state_len: site.state_len,
        hc: 4,
        d: 2048,
    }
}

pub(crate) fn synthetic_model(
    kinds: &[Kind],
    ple_layer: usize,
    budget: usize,
    tied: bool,
) -> Model {
    let cfg = config(kinds, ple_layer, budget);
    let mut rng = Rng(0x5EED);
    let layers = kinds
        .iter()
        .enumerate()
        .map(|(i, kind)| {
            let mixer_part = match kind {
                Kind::Gdn => Mixer::Linear(gdn_layer(&mut rng, OutputGate::Sigmoid)),
                Kind::Full => Mixer::Full(attention(&mut rng, budget)),
            };
            let mlp = moe_layer(&mut rng, 256, true);
            DecoderLayer {
                index: i,
                ple: (i + 1 == ple_layer).then(|| ple(&mut rng, &cfg)),
                attn_hyper: mixer(&mut rng, true),
                mixer: mixer_part,
                mlp_hyper: mixer(&mut rng, true),
                mlp_fused: crate::qwen4::fused::moe_supported(&mlp),
                mlp,
                ablation: None,
            }
        })
        .collect();
    let embed = embedding(&mut rng, VOCAB, 2048);
    let lm_head = (!tied).then(|| linear(&mut rng, VOCAB, 2048));
    Model {
        embed,
        layers,
        mixer: mixer(&mut rng, false),
        lm_head,
        fused: true,
        moe_cache: None,
        fat_free: None,
        kv_bits: 16,
        cfg,
    }
}

fn image(cache: &Cache) -> Vec<u8> {
    let mut out = Vec::new();
    cache.to_image().unwrap().write(&mut out).unwrap();
    out
}

fn row(a: &MlxArray, r: usize) -> MlxArray {
    let shape = a.shape();
    let mut start = vec![0i32; shape.len()];
    let mut stop: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
    start[1] = r as i32;
    stop[1] = r as i32 + 1;
    a.slice(&start, &stop, &vec![1; shape.len()])
        .unwrap()
        .contiguous()
        .unwrap()
}

fn tokens(rng: &mut Rng, n: usize) -> Vec<u32> {
    (0..n)
        .map(|_| 2 + rng.next() % (VOCAB as u32 - 2))
        .collect()
}

fn check_model(model: &Model, label: &str, prefix: usize, counts: &[usize]) {
    let mut rng = Rng(99);
    let mut base = model.new_cache();
    for id in tokens(&mut rng, prefix) {
        model.verify(&mut base, &[id]).unwrap();
    }
    for &rows in counts {
        let ids = tokens(&mut rng, rows);
        let mut want = base.try_clone().unwrap();
        let mut want_logits = Vec::new();
        let mut want_hidden = Vec::new();
        let mut want_images = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            let one = model.verify(&mut want, &[id]).unwrap();
            want_logits.push(one.logits);
            want_hidden.push(one.hidden);
            if i + 1 < rows {
                want_images.push(image(&want));
            }
        }
        let mut got = base.try_clone().unwrap();
        let out = model.verify(&mut got, &ids).unwrap();
        let at = format!("{label} prefix {prefix} rows {rows}");
        assert_eq!(out.partial.len(), rows - 1, "{at}");
        for i in 0..rows {
            assert_eq!(
                mismatches(&row(&out.logits, i), &want_logits[i]),
                0,
                "logits {at} row {i}"
            );
            assert_eq!(
                mismatches(&row(&out.hidden, i), &want_hidden[i]),
                0,
                "hidden {at} row {i}"
            );
        }
        assert_eq!(got.len, want.len, "{at}");
        assert_eq!(image(&got), image(&want), "cache {at}");
        for (i, partial) in out.partial.into_iter().enumerate().rev() {
            assert_eq!(partial.len, prefix + i + 1, "{at} partial {i}");
            got.rollback(partial);
            assert_eq!(image(&got), want_images[i], "partial {i} {at}");
        }
    }
}

fn run(kinds: &[Kind], ple_layer: usize, budget: usize, tied: bool, prefixes: &[usize]) {
    if crate::qwen4::skip_without_metal() {
        return;
    }
    let model = synthetic_model(kinds, ple_layer, budget, tied);
    assert!(model.fused_rows_supported());
    let before = super::ROWS_PASSES.load(std::sync::atomic::Ordering::Relaxed);
    let label = format!("tied {tied} budget {budget}");
    for &prefix in prefixes {
        check_model(&model, &label, prefix, &COUNTS);
    }
    let passes = super::ROWS_PASSES.load(std::sync::atomic::Ordering::Relaxed) - before;
    assert!(
        passes >= COUNTS.len() * prefixes.len(),
        "rows path ran {passes} times"
    );
}

const STACK: [Kind; 4] = [Kind::Gdn, Kind::Gdn, Kind::Full, Kind::Gdn];

#[test]
fn verify_rows_model_below_budget() {
    run(&STACK, 2, 2048, false, &[0, 1, 6]);
}

#[test]
fn verify_rows_model_tied_head() {
    run(&STACK, 2, 2048, true, &[5]);
}

#[test]
fn verify_rows_model_past_budget() {
    run(&STACK, 2, 16, false, &[4, 20]);
}

/// Int8 KV: verification rows that cross a 256-token block boundary must see
/// the same prefixes as single-token decode, and partial rollbacks must
/// restore the exact bf16 rows of the block that filled.
#[test]
fn verify_rows_model_int8_across_block_boundary() {
    if crate::qwen4::skip_without_metal() {
        return;
    }
    for budget in [2048usize, 16] {
        let mut model = synthetic_model(&STACK, 2, budget, false);
        model.set_kv_bits(8);
        for prefix in [254usize, 255] {
            check_model(&model, &format!("int8 budget {budget}"), prefix, &[2, 4, 8]);
        }
    }
}

/// Int8 KV on the op-by-op `verify_rows` + `rollback` path: a rollback into a
/// block that filled during verification restores the exact bf16 rows of that
/// block, so the partial tail rows match the bf16-KV cache bit for bit.
#[test]
fn verify_rows_op_path_int8_rollback_restores_bf16() {
    if crate::qwen4::skip_without_metal() {
        return;
    }
    let mut int8 = synthetic_model(&STACK, 2, 2048, false);
    int8.set_kv_bits(8);
    let bf16 = synthetic_model(&STACK, 2, 2048, false);
    let mut rng = Rng(99);
    let prefix = tokens(&mut rng, 254);
    let ids = tokens(&mut rng, 8);
    let mut base8 = int8.new_cache();
    let mut base16 = bf16.new_cache();
    for &id in &prefix {
        int8.forward_cached(&mut base8, &[id]).unwrap();
        bf16.forward_cached(&mut base16, &[id]).unwrap();
    }
    for keep in [1usize, 2, 3, 7] {
        let mut got8 = base8.try_clone().unwrap();
        let mut got16 = base16.try_clone().unwrap();
        let v8 = int8.verify_rows(&mut got8, &ids).unwrap();
        let v16 = bf16.verify_rows(&mut got16, &ids).unwrap();
        int8.rollback(&mut got8, &v8, keep).unwrap();
        bf16.rollback(&mut got16, &v16, keep).unwrap();
        let len = got8.len;
        if len.is_multiple_of(KV_BLOCK) {
            continue;
        }
        let from = (len / KV_BLOCK) * KV_BLOCK;
        for (l8, l16) in got8.layers.iter().zip(&got16.layers) {
            if let (Some(a), Some(b)) = (&l8.kv, &l16.kv) {
                let (ak, av) = a.views().unwrap().unwrap();
                let (bk, bv) = b.views().unwrap().unwrap();
                let tail = |x: &MlxArray| {
                    let shape = x.shape();
                    let mut start = vec![0i32; shape.len()];
                    let mut stop: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
                    start[2] = from as i32;
                    stop[2] = len as i32;
                    x.slice(&start, &stop, &vec![1; shape.len()])
                        .unwrap()
                        .contiguous()
                        .unwrap()
                };
                assert_eq!(mismatches(&tail(&ak), &tail(&bk)), 0, "keys keep {keep}");
                assert_eq!(mismatches(&tail(&av), &tail(&bv)), 0, "values keep {keep}");
            }
        }
    }
}

/// Two sessions that share a prefix block table decode together through the
/// paged attention path and keep the serial decode's logits bit for bit.
#[test]
fn decode_batch_reads_shared_block_tables_and_matches_serial() {
    if crate::qwen4::skip_without_metal() {
        return;
    }
    use crate::qwen4::argmax_rows;
    let model = synthetic_model(&STACK, 2, 2048, false);
    assert!(model.batch_supported());
    let mut rng = Rng(77);
    let prefix = tokens(&mut rng, KV_BLOCK * 2 + 37);
    let mut base = model.new_cache();
    base.reserve(prefix.len() + 64);
    let head = prefix.len() - 1;
    model
        .forward_cached_last(&mut base, &prefix[..head])
        .unwrap();
    model
        .forward_cached_last(&mut base, &prefix[head..])
        .unwrap();
    // Both sessions continue the same snapshot; their first one-token write
    // copies only the shared partial tail block.
    let mut c0 = base.try_clone().unwrap();
    let mut c1 = base.try_clone().unwrap();
    let (t0, t1) = {
        let t = tokens(&mut rng, 2);
        (t[0], t[1])
    };
    let l0 = model.forward_cached(&mut c0, &[t0]).unwrap();
    let l1 = model.forward_cached(&mut c1, &[t1]).unwrap();
    let layer = c0
        .layers
        .iter()
        .position(|l| l.kv.is_some())
        .expect("a full-attention layer");
    let kv0 = c0.layers[layer].kv.as_ref().unwrap();
    let kv1 = c1.layers[layer].kv.as_ref().unwrap();
    assert_eq!(kv0.block_table()[0], kv1.block_table()[0]);
    assert_eq!(kv0.block_table()[1], kv1.block_table()[1]);
    assert_ne!(
        kv0.block_table()[2],
        kv1.block_table()[2],
        "the shared tail block was not copied"
    );
    assert!(kv0.block_refcounts()[0] >= 2);
    assert!(kv1.block_refcounts()[0] >= 2);

    let mut want0 = c0.try_clone().unwrap();
    let mut want1 = c1.try_clone().unwrap();
    let mut got0 = c0.try_clone().unwrap();
    let mut got1 = c1.try_clone().unwrap();
    let (mut a, mut b) = (argmax_rows(&l0).unwrap()[0], argmax_rows(&l1).unwrap()[0]);
    for step in 0..6 {
        let s0 = model.forward_cached(&mut want0, &[a]).unwrap();
        let s1 = model.forward_cached(&mut want1, &[b]).unwrap();
        let logits = {
            let mut refs = [&mut got0, &mut got1];
            model.decode_batch(&mut refs, &[a, b]).unwrap()
        };
        assert_eq!(
            mismatches(&row(&logits, 0), &s0),
            0,
            "batch row 0 step {step}"
        );
        assert_eq!(
            mismatches(&row(&logits, 1), &s1),
            0,
            "batch row 1 step {step}"
        );
        let next = argmax_rows(&logits).unwrap();
        a = next[0];
        b = next[1];
    }
}

/// Batched decode over int8 KV caches matches serial int8 decode bit for bit,
/// including the block-table and tail paths.
#[test]
fn decode_batch_int8_matches_serial() {
    if crate::qwen4::skip_without_metal() {
        return;
    }
    use crate::qwen4::argmax_rows;
    let model = synthetic_model(&STACK, 2, 16, false);
    let mut rng = Rng(78);
    // Start just before a block boundary so the 6 batched steps fill block 2;
    // the 16-token QSA budget also makes every step take the sparse path.
    let prefix = tokens(&mut rng, KV_BLOCK * 3 - 4);
    let mut base = Cache::new_span_bits(&model.cfg, model.span(), true);
    let head = prefix.len() - 1;
    model
        .forward_cached_last(&mut base, &prefix[..head])
        .unwrap();
    model
        .forward_cached_last(&mut base, &prefix[head..])
        .unwrap();
    assert!(
        base.layers
            .iter()
            .filter_map(|l| l.kv.as_ref())
            .all(|kv| kv.is_quantized())
    );
    let mut c0 = base.try_clone().unwrap();
    let mut c1 = base.try_clone().unwrap();
    let (t0, t1) = {
        let t = tokens(&mut rng, 2);
        (t[0], t[1])
    };
    let l0 = model.forward_cached(&mut c0, &[t0]).unwrap();
    let l1 = model.forward_cached(&mut c1, &[t1]).unwrap();
    let mut want0 = c0.try_clone().unwrap();
    let mut want1 = c1.try_clone().unwrap();
    let mut got0 = c0.try_clone().unwrap();
    let mut got1 = c1.try_clone().unwrap();
    let (mut a, mut b) = (argmax_rows(&l0).unwrap()[0], argmax_rows(&l1).unwrap()[0]);
    for step in 0..6 {
        let s0 = model.forward_cached(&mut want0, &[a]).unwrap();
        let s1 = model.forward_cached(&mut want1, &[b]).unwrap();
        let logits = {
            let mut refs = [&mut got0, &mut got1];
            model.decode_batch(&mut refs, &[a, b]).unwrap()
        };
        assert_eq!(
            mismatches(&row(&logits, 0), &s0),
            0,
            "int8 batch row 0 step {step}"
        );
        assert_eq!(
            mismatches(&row(&logits, 1), &s1),
            0,
            "int8 batch row 1 step {step}"
        );
        let next = argmax_rows(&logits).unwrap();
        a = next[0];
        b = next[1];
    }
}

fn dup_linear(l: &QuantLinear) -> QuantLinear {
    QuantLinear {
        weight: l.weight.clone(),
        scales: l.scales.clone(),
        biases: l.biases.clone(),
        group_size: l.group_size,
        bits: l.bits,
        mode: l.mode.clone(),
    }
}

fn dup_norm(n: &RmsNorm) -> RmsNorm {
    RmsNorm {
        weight: n.weight.clone(),
        eps: n.eps,
        group: n.group,
    }
}

fn dup_hyper(m: &GatedResidual) -> GatedResidual {
    GatedResidual {
        norm: dup_norm(&m.norm),
        down: dup_linear(&m.down),
        up: dup_linear(&m.up),
        hc: m.hc,
        d: m.d,
        lowrank: m.lowrank,
        combine: m.combine,
    }
}

fn dup_embedding(e: &QuantEmbedding) -> QuantEmbedding {
    QuantEmbedding {
        weight: e.weight.clone(),
        scales: e.scales.clone(),
        biases: e.biases.clone(),
        group_size: e.group_size,
        bits: e.bits,
        mode: e.mode.clone(),
    }
}

fn dup_switch(s: &SwitchLinear) -> SwitchLinear {
    SwitchLinear {
        w: dup_linear(&s.w),
        hidden: s.hidden,
    }
}

fn dup_moe(m: &Moe) -> Moe {
    Moe {
        top_k: m.top_k,
        gate: m.gate.clone(),
        gate_t: m.gate_t.clone(),
        switch: SwitchGlu::new(
            dup_switch(&m.switch.gate),
            dup_switch(&m.switch.up),
            dup_switch(&m.switch.down),
        ),
        shared: Mlp {
            gate: dup_linear(&m.shared.gate),
            up: dup_linear(&m.shared.up),
            down: dup_linear(&m.shared.down),
        },
        shared_gate: dup_linear(&m.shared_gate),
        cfg: m.cfg,
    }
}

fn dup_gdn(g: &GatedDeltaNet) -> GatedDeltaNet {
    GatedDeltaNet {
        n_k: g.n_k,
        n_v: g.n_v,
        dk: g.dk,
        dv: g.dv,
        key_dim: g.key_dim,
        value_dim: g.value_dim,
        conv_dim: g.conv_dim,
        conv_kernel: g.conv_kernel,
        conv: g.conv.clone(),
        in_proj_qkv: dup_linear(&g.in_proj_qkv),
        in_proj_z: dup_linear(&g.in_proj_z),
        in_proj_b: dup_linear(&g.in_proj_b),
        in_proj_a: dup_linear(&g.in_proj_a),
        dt_bias: g.dt_bias.clone(),
        exp_a: g.exp_a.clone(),
        a_log: g.a_log.clone(),
        norm: RmsNormGated {
            weight: g.norm.weight.clone(),
            eps: g.norm.eps,
            gate: g.norm.gate,
        },
        out_proj: dup_linear(&g.out_proj),
        fused: g.fused,
        ane: None,
    }
}

fn dup_attention(a: &Attention) -> Attention {
    Attention {
        n_heads: a.n_heads,
        n_kv_heads: a.n_kv_heads,
        head_dim: a.head_dim,
        scale: a.scale,
        q_proj: dup_linear(&a.q_proj),
        k_proj: dup_linear(&a.k_proj),
        v_proj: dup_linear(&a.v_proj),
        o_proj: dup_linear(&a.o_proj),
        q_norm: dup_norm(&a.q_norm),
        k_norm: dup_norm(&a.k_norm),
        rope_dim: a.rope_dim,
        rope_theta: a.rope_theta,
        indexer: a.indexer.as_ref().map(|i| Indexer {
            n_heads: i.n_heads,
            head_dim: i.head_dim,
            budget: i.budget,
            ratio: i.ratio,
            block_topk: i.block_topk,
            rope_dim: i.rope_dim,
            rope_theta: i.rope_theta,
            proj: dup_linear(&i.proj),
            q_norm: dup_norm(&i.q_norm),
            k_norm: dup_norm(&i.k_norm),
        }),
        ane: None,
    }
}

fn dup_ple(p: &PleLayer) -> PleLayer {
    let NGramTable::Device(table) = &p.ngram.table else {
        panic!("synthetic PLE tables live on the device");
    };
    PleLayer {
        ngram: NGramEmbedding {
            table: NGramTable::Device(dup_embedding(table)),
            cfg: p.ngram.cfg.clone(),
        },
        key_proj: dup_linear(&p.key_proj),
        value_proj: dup_linear(&p.value_proj),
        norm_key: dup_norm(&p.norm_key),
        norm_query: dup_norm(&p.norm_query),
        norm_conv: dup_norm(&p.norm_conv),
        conv: p.conv.clone(),
        dilation: p.dilation,
        state_len: p.state_len,
        hc: p.hc,
        d: p.d,
    }
}

fn dup_layer(l: &DecoderLayer, ple: bool) -> DecoderLayer {
    DecoderLayer {
        index: l.index,
        ple: l.ple.as_ref().filter(|_| ple).map(dup_ple),
        attn_hyper: dup_hyper(&l.attn_hyper),
        mixer: match &l.mixer {
            Mixer::Linear(g) => Mixer::Linear(dup_gdn(g)),
            Mixer::Full(a) => Mixer::Full(dup_attention(a)),
        },
        mlp_hyper: dup_hyper(&l.mlp_hyper),
        mlp: dup_moe(&l.mlp),
        mlp_fused: l.mlp_fused,
        ablation: None,
    }
}

/// `kinds.len()` layers over the weights of one GDN and one attention layer
/// (the real model repeats three GDN layers and an attention layer); only
/// layer 1 carries the PLE site, when it is a GDN layer.
fn stack_of(kinds: &[Kind]) -> Model {
    let seed = synthetic_model(&[Kind::Gdn, Kind::Gdn, Kind::Full], 2, 2048, false);
    let cfg = config(kinds, 2, 2048);
    let layers = kinds
        .iter()
        .enumerate()
        .map(|(i, kind)| {
            let from = match kind {
                Kind::Gdn if i == 1 => 1,
                Kind::Gdn => 0,
                Kind::Full => 2,
            };
            let mut layer = dup_layer(&seed.layers[from], i == 1);
            layer.index = i;
            if std::env::var_os("TQ_NO_INDEXER").is_some()
                && let Mixer::Full(a) = &mut layer.mixer
            {
                a.indexer = None;
            }
            layer
        })
        .collect();
    Model {
        embed: dup_embedding(&seed.embed),
        layers,
        mixer: dup_hyper(&seed.mixer),
        lm_head: seed.lm_head.as_ref().map(dup_linear),
        fused: true,
        moe_cache: None,
        fat_free: None,
        kv_bits: 16,
        cfg,
    }
}

fn stack_kinds(name: &str) -> Vec<Kind> {
    (0..40)
        .map(|i| match name {
            "gdn" => Kind::Gdn,
            "full" if i != 1 => Kind::Full,
            "full" => Kind::Gdn,
            _ if i % 4 == 3 => Kind::Full,
            _ => Kind::Gdn,
        })
        .collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Device and wall time of `Model::verify` over K rows on a synthetic
/// 40-layer stack: `MLX_MAX_MB_PER_BUFFER=2048 MLX_MAX_OPS_PER_BUFFER=60
/// cargo test --release -p tachyon-model verify_rows_latency -- --ignored
/// --nocapture`. Device time is what the rows add behind a queue of spin
/// kernels, so host graph building overlaps it; the wall time starts idle.
#[test]
#[ignore]
fn verify_rows_latency() {
    if crate::qwen4::skip_without_metal() {
        return;
    }
    use crate::qwen4::fused::tests::Hot;
    use std::time::Instant;
    let name = std::env::var("TQ_STACK").unwrap_or_else(|_| "real".into());
    let mut model = stack_of(&stack_kinds(&name));
    let embed_weight = model.embed.weight.clone();
    println!("stack {name}");
    let hot = Hot::new();
    let mut rng = Rng(7);
    let mut base = model.new_cache();
    for _ in 0..8 {
        model.verify(&mut base, &tokens(&mut rng, 16)).unwrap();
    }
    let mut all = vec![];
    for a in base.arrays() {
        all.push(a);
    }
    tachyon_mlx::eval(&all).unwrap();
    let reps: usize = std::env::var("TQ_REPEATS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(9);
    let spin: usize = std::env::var("TQ_SPIN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60);
    let outputs = |cache: &Cache, v: &Verified| -> Vec<MlxArray> {
        let mut out = vec![v.logits.clone(), v.hidden.clone()];
        out.extend(cache.arrays());
        out
    };
    let counts: Vec<usize> = std::env::var("TQ_COUNTS")
        .map(|v| v.split(',').map(|k| k.parse().unwrap()).collect())
        .unwrap_or_else(|_| vec![1usize, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16]);
    let mut builds = vec![vec![]; counts.len()];
    let mut walls = vec![vec![]; counts.len()];
    let mut devs = vec![vec![]; counts.len()];
    let mut loops = vec![vec![]; counts.len()];
    for rep in 0..reps + 2 {
        for (c, &k) in counts.iter().enumerate() {
            let ids = tokens(&mut rng, k);
            let t = Instant::now();
            let iters = 8;
            for _ in 0..iters {
                let mut cache = base.try_clone().unwrap();
                let v = model.verify(&mut cache, &ids).unwrap();
                tachyon_mlx::eval(&outputs(&cache, &v)).unwrap();
            }
            let per = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
            if rep >= 2 {
                loops[c].push(per);
            }
            let mut cache = base.try_clone().unwrap();
            let t = Instant::now();
            let v = model.verify(&mut cache, &ids).unwrap();
            let build = t.elapsed().as_secs_f64() * 1e3;
            let outs = outputs(&cache, &v);
            let refs: Vec<&MlxArray> = outs.iter().collect();
            tachyon_mlx::async_eval(&refs).unwrap();
            let submit = t.elapsed().as_secs_f64() * 1e3 - build;
            tachyon_mlx::eval(&outs).unwrap();
            let wall = t.elapsed().as_secs_f64() * 1e3;
            let mut cache = base.try_clone().unwrap();
            let queue = hot.busy(spin);
            tachyon_mlx::async_eval(&[&queue]).unwrap();
            model.embed.weight = tachyon_mlx::depends(&[&embed_weight], &[&queue])
                .unwrap()
                .remove(0);
            let v = model.verify(&mut cache, &ids).unwrap();
            let outs = outputs(&cache, &v);
            let refs: Vec<&MlxArray> = outs.iter().collect();
            tachyon_mlx::async_eval(&refs).unwrap();
            queue.eval().unwrap();
            let t1 = Instant::now();
            tachyon_mlx::eval(&outs).unwrap();
            let dev = t1.elapsed().as_secs_f64() * 1e3;
            if rep >= 2 {
                builds[c].push(submit);
                walls[c].push(wall);
                devs[c].push(dev);
            }
        }
    }
    let low = |v: &[f64]| v.iter().cloned().fold(f64::MAX, f64::min);
    println!(
        "{:>3} {:>8} {:>9} {:>9} {:>9} {:>9} {:>9} {:>7} {:>7} {:>7}",
        "K",
        "submit min",
        "loop min",
        "loop med",
        "dev min",
        "dev med",
        "wall min",
        "m loop",
        "m dev",
        "m devmed"
    );
    let (loop1, dev1, devmed1) = (low(&loops[0]), low(&devs[0]), median(devs[0].clone()));
    for (c, &k) in counts.iter().enumerate() {
        let (b, _wm, w, dm, d) = (
            low(&builds[c]),
            median(walls[c].clone()),
            low(&walls[c]),
            median(devs[c].clone()),
            low(&devs[c]),
        );
        println!(
            "{k:>3} {b:>8.2} {:>9.2} {:>9.2} {d:>9.2} {dm:>9.2} {w:>9.2} {:>7.2} {:>7.2} {:>7.2}",
            low(&loops[c]),
            median(loops[c].clone()),
            low(&loops[c]) / loop1,
            d / dev1,
            dm / devmed1
        );
    }
}

/// Host cost of `layers * rows` one-row attentions over slices of one cache
/// buffer, in the shapes of the verify path. `--ignored`.
#[test]
#[ignore]
fn sdpa_rows_submit_cost() {
    if crate::qwen4::skip_without_metal() {
        return;
    }
    use std::time::Instant;
    let mut rng = Rng(3);
    let (layers, rows, n0) = (39usize, 16usize, 500usize);
    let cap = 1024usize;
    let keys: Vec<MlxArray> = (0..layers)
        .map(|_| rand_bf16(&[1, 2, cap, 256], &mut rng, -1.0, 1.0))
        .collect();
    let values: Vec<MlxArray> = (0..layers)
        .map(|_| rand_bf16(&[1, 2, cap, 256], &mut rng, -1.0, 1.0))
        .collect();
    let q = rand_bf16(&[1, 16, rows, 256], &mut rng, -1.0, 1.0);
    let mut all = keys.clone();
    all.extend(values.iter().cloned());
    all.push(q.clone());
    tachyon_mlx::eval(&all).unwrap();
    for variant in 0..3 {
        let mut samples = vec![];
        for rep in 0..9 {
            let t = Instant::now();
            let mut outs = Vec::new();
            for l in 0..layers {
                for i in 0..rows {
                    let n = (n0 + i) as i32;
                    let kr = keys[l]
                        .slice(&[0, 0, 0, 0], &[1, 2, n, 256], &[1, 1, 1, 1])
                        .unwrap();
                    let vr = values[l]
                        .slice(&[0, 0, 0, 0], &[1, 2, n, 256], &[1, 1, 1, 1])
                        .unwrap();
                    let qr = match variant {
                        0 => q
                            .slice(
                                &[0, 0, i as i32, 0],
                                &[1, 16, i as i32 + 1, 256],
                                &[1, 1, 1, 1],
                            )
                            .unwrap(),
                        _ => row(&q.transpose(&[0, 2, 1, 3]).unwrap(), i)
                            .transpose(&[0, 2, 1, 3])
                            .unwrap(),
                    };
                    outs.push(
                        qr.scaled_dot_product_attention(&kr, &vr, 0.0625, None, "")
                            .unwrap(),
                    );
                }
            }
            let build = t.elapsed().as_secs_f64() * 1e3;
            let refs: Vec<&MlxArray> = outs.iter().collect();
            if variant == 2 {
                tachyon_mlx::eval(&outs).unwrap();
            } else {
                tachyon_mlx::async_eval(&refs).unwrap();
            }
            let submit = t.elapsed().as_secs_f64() * 1e3 - build;
            tachyon_mlx::eval(&outs).unwrap();
            let wall = t.elapsed().as_secs_f64() * 1e3;
            if rep >= 2 {
                samples.push((build, submit, wall));
            }
        }
        samples.sort_by(|a, b| a.2.total_cmp(&b.2));
        let (b, s, w) = samples[0];
        println!(
            "variant {variant}: build {b:.2} submit {s:.2} wall {w:.2} ms for {} attentions",
            layers * rows
        );
    }
}

/// Wall time per call of each rows op of a GDN layer chained 30 deep, warm,
/// against the one-row op. `--ignored`.
#[test]
#[ignore]
fn rows_parts_latency() {
    if crate::qwen4::skip_without_metal() {
        return;
    }
    use crate::qwen4::fused::tests::{eval_linear, eval_moe};
    use std::time::Instant;
    let mut rng = Rng(21);
    let layers: Vec<GatedDeltaNet> = (0..4)
        .map(|_| gdn_layer(&mut rng, OutputGate::Sigmoid))
        .collect();
    let moes: Vec<Moe> = (0..4).map(|_| moe_layer(&mut rng, 256, true)).collect();
    for m in &moes {
        eval_moe(m);
    }
    for l in &layers {
        for q in [
            &l.in_proj_qkv,
            &l.in_proj_z,
            &l.in_proj_b,
            &l.in_proj_a,
            &l.out_proj,
        ] {
            eval_linear(q);
        }
    }
    let head = linear(&mut rng, 248320, 2048);
    crate::qwen4::fused::tests::eval_linear(&head);
    let n = 40usize;
    let time = |f: &dyn Fn() -> Vec<MlxArray>| -> f64 {
        let mut best = f64::MAX;
        for rep in 0..7 {
            let t = Instant::now();
            let outs = f();
            tachyon_mlx::eval(&outs).unwrap();
            if rep >= 2 {
                best = best.min(t.elapsed().as_secs_f64() * 1e3 / n as f64);
            }
        }
        best
    };
    for rows in [1usize, 4, 8, 16] {
        let x = rand_bf16(&[1, rows, 2048], &mut rng, -1.0, 1.0);
        let conv = rand_bf16(&[1, 3, 8192], &mut rng, -1.0, 1.0);
        let state = rand_bf16(&[1, 32, 128, 128], &mut rng, -0.5, 0.5)
            .astype(tachyon_core::DType::F32)
            .unwrap();
        tachyon_mlx::eval(&[x.clone(), conv.clone(), state.clone()]).unwrap();
        let mut line = format!("rows {rows:>2}:");
        let run = |fused: &crate::qwen4::fused::Fused, rk: Option<&super::RowKernels>| {
            let moe_ms = time(&|| {
                let mut cur = x.clone();
                for i in 0..n {
                    cur = match rk {
                        Some(rk) => rk.moe(fused, &moes[i % 4], &cur).unwrap(),
                        None => fused.moe(&moes[i % 4], &cur).unwrap(),
                    };
                }
                vec![cur]
            });
            let proj_ms = time(&|| {
                let mut outs = vec![];
                for i in 0..n {
                    let p = match rk {
                        Some(rk) => rk.gdn_proj(fused, &layers[i % 4], &x).unwrap(),
                        None => fused.gdn_proj(&layers[i % 4], &x).unwrap(),
                    };
                    outs.push(p.qkv);
                }
                outs
            });
            let proj = match rk {
                Some(rk) => rk.gdn_proj(fused, &layers[0], &x).unwrap(),
                None => fused.gdn_proj(&layers[0], &x).unwrap(),
            };
            let pre = fused
                .gdn_pre_rows(&layers[0], &proj.qkv, &proj.b, &proj.a, &conv, 1, rows)
                .unwrap();
            tachyon_mlx::eval(&[
                pre.q.clone(),
                pre.k.clone(),
                pre.v.clone(),
                pre.g.clone(),
                pre.beta.clone(),
            ])
            .unwrap();
            let pre_ms = time(&|| {
                (0..n)
                    .map(|i| {
                        fused
                            .gdn_pre_rows(
                                &layers[i % 4],
                                &proj.qkv,
                                &proj.b,
                                &proj.a,
                                &conv,
                                1,
                                rows,
                            )
                            .unwrap()
                            .q
                    })
                    .collect()
            });
            let rec_ms = time(&|| {
                (0..n)
                    .map(|_| {
                        crate::qwen4::gdn::with_shared(|k| {
                            k.forward(
                                &pre.q, &pre.k, &pre.v, &pre.g, &pre.beta, &state, 1, rows, 16, 32,
                                128, 128,
                            )
                        })
                        .unwrap()
                        .0
                    })
                    .collect()
            });
            let head_ms = time(&|| {
                (0..n / 4)
                    .map(|_| match rk {
                        Some(rk) => rk.qmv(&head, &x).unwrap(),
                        None => head.forward(&x).unwrap(),
                    })
                    .collect()
            }) * 4.0;
            println!("   head {head_ms:.3} ms");
            (moe_ms, proj_ms, pre_ms, rec_ms)
        };
        let (a, b, c, d) = if rows == 1 {
            crate::qwen4::fused::with_shared(|fused| Ok(run(fused, None))).unwrap()
        } else {
            super::with_rows(rows, |fused, rk| Ok(run(fused, Some(rk)))).unwrap()
        };
        line += &format!(" moe {a:.3} proj {b:.3} pre {c:.3} recurrence {d:.3} ms per layer");
        println!("{line}");
    }
}

const CAPTURE: [usize; 2] = [1, 3];

fn captured<T>(f: impl FnOnce() -> Result<T, tachyon_core::Error>) -> (T, MlxArray) {
    crate::qwen4::dflash::capture_aux(&CAPTURE, f).unwrap()
}

fn cat_rows(parts: &[MlxArray]) -> MlxArray {
    let refs: Vec<&MlxArray> = parts.iter().collect();
    tachyon_mlx::concatenate(&refs, 1).unwrap()
}

fn max_abs_diff(a: &MlxArray, b: &MlxArray) -> f32 {
    assert_eq!(a.shape(), b.shape());
    let a = a
        .astype(tachyon_core::DType::F32)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    let b = b
        .astype(tachyon_core::DType::F32)
        .unwrap()
        .to_vec_f32()
        .unwrap();
    a.iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// Every fused path a verification takes (K = 1, 2 pairs, 3..=16 rows, and
/// more than 16 positions one by one) records each position of each captured
/// layer exactly once, in order, with the bits of one-row steps.
#[test]
fn fused_verify_captures_every_position_once() {
    if crate::qwen4::skip_without_metal() {
        return;
    }
    let model = synthetic_model(&STACK, 2, 2048, false);
    let mut rng = Rng(7);
    let mut base = model.new_cache();
    for id in tokens(&mut rng, 3) {
        model.verify(&mut base, &[id]).unwrap();
    }
    for rows in [1usize, 2, 3, 4, 5, 8, 9, 16, 17, 20] {
        let ids = tokens(&mut rng, rows);
        let mut want_cache = base.try_clone().unwrap();
        let want: Vec<MlxArray> = ids
            .iter()
            .map(|&id| captured(|| model.verify(&mut want_cache, &[id])).1)
            .collect();
        let want = cat_rows(&want);
        let mut got_cache = base.try_clone().unwrap();
        let (out, got) = captured(|| model.verify(&mut got_cache, &ids));
        assert_eq!(out.logits.shape()[1], rows);
        assert_eq!(
            got.shape(),
            vec![1, rows, CAPTURE.len() * 2048],
            "rows {rows}"
        );
        assert_eq!(mismatches(&got, &want), 0, "rows {rows}");
    }
}

/// A capture of a fused model equals the op path's up to the op path's own
/// K-row differences; the largest absolute difference is printed.
#[test]
fn fused_captures_match_op_path() {
    if crate::qwen4::skip_without_metal() {
        return;
    }
    let fused = synthetic_model(&STACK, 2, 2048, false);
    let mut op = synthetic_model(&STACK, 2, 2048, false);
    op.fused = false;
    let mut rng = Rng(21);
    let prompt = tokens(&mut rng, 37);
    let (mut fc, mut oc) = (fused.new_cache(), op.new_cache());
    let (_, fa) = captured(|| fused.forward_cached_last(&mut fc, &prompt[..36]));
    let (_, oa) = captured(|| op.forward_cached_last(&mut oc, &prompt[..36]));
    let (_, fb) = captured(|| fused.forward_cached(&mut fc, &prompt[36..]));
    let (_, ob) = captured(|| op.forward_cached(&mut oc, &prompt[36..]));
    assert_eq!(fa.shape(), oa.shape());
    let (d_chunk, d_last) = (max_abs_diff(&fa, &oa), max_abs_diff(&fb, &ob));
    println!("capture diff fused vs op: prefill chunk {d_chunk:e}, last token {d_last:e}");
    assert!(d_chunk <= 0.5 && d_last <= 0.5);
    for rows in [2usize, 4, 8] {
        let ids = tokens(&mut rng, rows);
        let mut f2 = fc.try_clone().unwrap();
        let mut o2 = oc.try_clone().unwrap();
        let (_, fa) = captured(|| fused.verify(&mut f2, &ids));
        let (_, oa) = captured(|| op.verify_rows(&mut o2, &ids));
        let d = max_abs_diff(&fa, &oa);
        println!("capture diff fused vs op: verify rows {rows}: {d:e}");
        assert!(d <= 0.5);
    }
}

/// DFlash-style rounds on the fused path: verify `[next, proposals]` inside a
/// capture, keep through `partial`, commit the matching prefix. The tokens are
/// plain greedy decoding's, and the kept captures are the plain run's rows.
#[test]
fn fused_rounds_equal_plain_greedy_with_captures() {
    if crate::qwen4::skip_without_metal() {
        return;
    }
    use crate::qwen4::argmax_rows;
    let model = synthetic_model(&STACK, 2, 2048, false);
    let mut rng = Rng(33);
    let prompt = tokens(&mut rng, 5);
    let steps = 40;

    let mut plain_cache = model.new_cache();
    let mut plain: Vec<u32> = Vec::new();
    let mut plain_aux = Vec::new();
    for i in 0..prompt.len() + steps {
        let id = if i < prompt.len() {
            prompt[i]
        } else {
            plain[i - prompt.len()]
        };
        let (v, aux) = captured(|| model.verify(&mut plain_cache, &[id]));
        plain_aux.push(aux);
        if i + 1 >= prompt.len() {
            plain.push(argmax_rows(&v.logits).unwrap()[0]);
        }
    }

    let mut cache = model.new_cache();
    let mut got_aux = Vec::new();
    for &id in &prompt {
        got_aux.push(captured(|| model.verify(&mut cache, &[id])).1);
    }
    let mut out = vec![plain[0]];
    let mut round = 0usize;
    while out.len() < steps {
        let width = [2usize, 3, 5, 8, 16, 1][round % 6];
        let good = [0usize, 1, 2, 7, 15, 3][(round * 5 + 1) % 6];
        let mut ids = vec![*out.last().unwrap()];
        for j in 0..width - 1 {
            let want = plain.get(out.len() + j).copied().unwrap_or(0);
            ids.push(if j < good { want } else { want ^ 1 });
        }
        let (v, aux) = captured(|| model.verify(&mut cache, &ids));
        let greedy = argmax_rows(&v.logits).unwrap();
        let accepted = ids[1..]
            .iter()
            .zip(&greedy)
            .take_while(|(p, g)| p == g)
            .count();
        let keep = accepted + 1;
        if keep < ids.len() {
            cache.rollback(v.partial[keep - 1].try_clone().unwrap());
        }
        let d = aux.shape()[2] as i32;
        got_aux.push(
            aux.slice(&[0, 0, 0], &[1, keep as i32, d], &[1, 1, 1])
                .unwrap(),
        );
        out.extend_from_slice(&greedy[..keep]);
        round += 1;
        assert_eq!(cache.len, prompt.len() + out.len() - 1, "round {round}");
    }
    assert_eq!(out[..steps], plain[..steps]);
    let all = cat_rows(&got_aux);
    let want = cat_rows(&plain_aux[..all.shape()[1]]);
    assert_eq!(mismatches(&all, &want), 0);
}
