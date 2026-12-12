//! QSA against the reference on synthetic tensors: the inputs are rebuilt from
//! the seeds in `golden/qsa_reference.json` (written by
//! `bench/qsa/qsa_reference.py golden`), and every output must hash to the
//! reference's bits. `TACHYON_QSA_DUMP=<dir>` also writes the outputs for
//! `qsa_reference.py compare` (max-abs diff and first differing entry).

use serde_json::Value;
use tachyon_core::DType;
use tachyon_mlx::MlxArray;

use super::{
    FUSED_SELECT, Indexer, Selection, decode_select_supports, decode_selection, finish_selection,
    gather_rows, indexed_attention, sparse_decode, sparse_decode_with, top_step,
};
use crate::qwen4::cache::{IndexerCache, KvCache};
use crate::qwen4::layers::{Attention, RmsNorm};
use crate::qwen4::weights::QuantLinear;

const GOLDEN: &str = include_str!("golden/qsa_reference.json");

fn golden() -> Value {
    serde_json::from_str(GOLDEN).expect("golden json")
}

fn splitmix(seed: u64, i: u64) -> u64 {
    let mut z = (seed << 32)
        .wrapping_add(i)
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn rnd(seed: u64, n: usize, scale: f32) -> Vec<f32> {
    (0..n as u64)
        .map(|i| {
            let top = (splitmix(seed, i) >> 40) as i64 - (1 << 23);
            top as f32 / (1u32 << 23) as f32 * scale
        })
        .collect()
}

pub(crate) fn bf16(seed: u64, shape: &[usize], scale: f32) -> MlxArray {
    let n = shape.iter().product();
    MlxArray::from_f32(shape, &rnd(seed, n, scale))
        .unwrap()
        .astype(DType::BF16)
        .unwrap()
}

fn fnv(bytes: &[u8]) -> String {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in bytes {
        h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01B3);
    }
    format!("{h:016x}")
}

fn raw(a: &MlxArray) -> Vec<u8> {
    match a.dtype().as_str() {
        "bfloat16" => a
            .to_vec_f32()
            .unwrap()
            .into_iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
        "int32" => a
            .to_vec_i32()
            .unwrap()
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect(),
        "bool" => a
            .astype(DType::I32)
            .unwrap()
            .to_vec_i32()
            .unwrap()
            .into_iter()
            .map(|v| v as u8)
            .collect(),
        other => panic!("no hash for {other}"),
    }
}

/// `None` when `a` has the recorded shape, dtype and bits; else a note.
fn check(want: &Value, tag: &str, a: &MlxArray) -> Option<String> {
    let bytes = raw(a);
    if let Some(dir) = std::env::var_os("TACHYON_QSA_DUMP") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(format!("{tag}.bin")), &bytes).unwrap();
    }
    let shape: Vec<usize> = want["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect();
    if a.shape() != shape {
        return Some(format!("{tag}: shape {:?}, reference {shape:?}", a.shape()));
    }
    let dtype = want["dtype"].as_str().unwrap();
    if a.dtype() != dtype {
        return Some(format!("{tag}: dtype {}, reference {dtype}", a.dtype()));
    }
    let got = fnv(&bytes);
    let want = want["fnv"].as_str().unwrap();
    (got != want).then(|| format!("{tag}: fnv {got}, reference {want}"))
}

fn usize_of(v: &Value, key: &str) -> usize {
    v[key].as_u64().unwrap_or_else(|| panic!("{key}")) as usize
}

fn quant(seed: u64, rows: usize, cols: usize) -> QuantLinear {
    let w = bf16(seed, &[rows, cols], 0.125);
    let (weight, scales, biases) = tachyon_mlx::quantize(&w, 64, 4, "affine").unwrap();
    QuantLinear {
        weight,
        scales,
        biases,
        group_size: 64,
        bits: 4,
        mode: "affine".into(),
    }
}

fn norm(seed: u64, dim: usize, eps: f32) -> RmsNorm {
    RmsNorm {
        weight: bf16(seed, &[dim], 2.0),
        eps,
        group: None,
    }
}

/// `set_indexer` of the script plus `nn.quantize`; `budget` overrides the
/// shared config's, as a case's `budget` does.
fn indexer(g: &Value, seed: u64, budget: Option<usize>) -> Indexer {
    let ix = &g["indexer"];
    let (hidden, heads, dim) = (
        usize_of(ix, "hidden"),
        usize_of(ix, "n_heads"),
        usize_of(ix, "head_dim"),
    );
    let budget = budget.unwrap_or_else(|| usize_of(ix, "budget"));
    let ratio = usize_of(ix, "ratio");
    let eps = ix["eps"].as_f64().unwrap() as f32;
    Indexer {
        n_heads: heads,
        head_dim: dim,
        budget,
        ratio,
        block_topk: budget / ratio,
        rope_dim: usize_of(ix, "rope_dim"),
        rope_theta: ix["theta"].as_f64().unwrap() as f32,
        proj: quant(seed * 100 + 1, (heads + 1) * dim, hidden),
        q_norm: norm(seed * 100 + 2, dim, eps),
        k_norm: norm(seed * 100 + 3, dim, eps),
    }
}

fn case_budget(case: &Value) -> Option<usize> {
    case["budget"].as_u64().map(|v| v as usize)
}

fn schedule(case: &Value) -> Vec<usize> {
    case["schedule"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as usize)
        .collect()
}

#[test]
fn qsa_kernel_matches_reference() {
    let g = golden();
    if !tachyon_mlx::metal_available() {
        eprintln!("qsa kernel: no Metal device, skipped");
        return;
    }
    let variant = super::default_variant().map(|v| v.name);
    assert_eq!(
        variant,
        g["variant"].as_str(),
        "the golden file was recorded with another kernel variant"
    );
    let mut bad = Vec::new();
    for case in g["kernel_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (h, kvh, d) = (
            usize_of(case, "heads"),
            usize_of(case, "kv_heads"),
            usize_of(case, "dim"),
        );
        let (l, n, k) = (
            usize_of(case, "L"),
            usize_of(case, "N"),
            usize_of(case, "topk"),
        );
        let s = case["seed"].as_u64().unwrap();
        let q = bf16(s * 10 + 1, &[h, l, d], 2.0);
        let keys = bf16(s * 10 + 2, &[kvh, n, d], 2.0);
        let values = bf16(s * 10 + 3, &[kvh, n, d], 2.0);
        let mut idx: Vec<i32> = (0..(l * k) as u64)
            .map(|i| ((splitmix(s * 10 + 4, i) >> 33) % (n as u64 + 64)) as i32 - 32)
            .collect();
        idx[..k].fill(-1);
        let idx = crate::qwen4::weights::i32_array(&[l, k], &idx).unwrap();
        let scale = case["scale"].as_f64().unwrap() as f32;
        let out = indexed_attention(&q, &keys, &values, &idx, scale)
            .unwrap()
            .expect("kernel supports the case");
        bad.extend(check(&case["out"], name, &out));
    }
    assert!(
        bad.is_empty(),
        "kernel differs from the reference: {bad:#?}"
    );
}

#[test]
fn qsa_indexer_matches_reference() {
    if crate::qwen4::skip_without_metal() {
        return;
    }
    let g = golden();
    let hidden = usize_of(&g["indexer"], "hidden");
    let mut bad = Vec::new();
    for case in g["indexer_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let seed = case["seed"].as_u64().unwrap();
        let b = usize_of(case, "batch");
        let ix = indexer(&g, seed, case_budget(case));
        let mut cache = IndexerCache::default();
        let mut offset = 0;
        for (j, (s, want)) in schedule(case)
            .into_iter()
            .zip(case["steps"].as_array().unwrap())
            .enumerate()
        {
            let x = bf16(seed * 100 + 10 + j as u64, &[b, s, hidden], 4.0);
            let sel = ix.select(&x, b, s, &mut cache, offset).unwrap();
            offset += s;
            let tag = format!("{name}.{j}");
            match (sel, want["selected"].as_bool().unwrap()) {
                (None, false) => {
                    tachyon_mlx::eval(
                        &cache
                            .arrays()
                            .into_iter()
                            .map(|a| a.try_clone().unwrap())
                            .collect::<Vec<_>>(),
                    )
                    .unwrap();
                }
                (Some(sel), true) => {
                    bad.extend(check(&want["tok"], &format!("{tag}.tok"), &sel.tok));
                    bad.extend(check(&want["valid"], &format!("{tag}.valid"), &sel.valid));
                }
                (got, _) => bad.push(format!(
                    "{tag}: selected {}, reference {}",
                    got.is_some(),
                    want["selected"]
                )),
            }
        }
    }
    assert!(
        bad.is_empty(),
        "selection differs from the reference: {bad:#?}"
    );
}

/// `attention_case` of the script: the synthetic full-attention layer of
/// `seed` with its indexer (`(layer, hidden)`).
pub(crate) fn synthetic_attention(seed: u64, budget: Option<usize>) -> (Attention, usize) {
    let g = golden();
    let hidden = usize_of(&g["indexer"], "hidden");
    let eps = g["indexer"]["eps"].as_f64().unwrap() as f32;
    let at = &g["attention"];
    let (heads, kv_heads, hd) = (
        usize_of(at, "heads"),
        usize_of(at, "kv_heads"),
        usize_of(at, "head_dim"),
    );
    let ix = indexer(&g, seed, budget);
    let attn = Attention {
        n_heads: heads,
        n_kv_heads: kv_heads,
        head_dim: hd,
        scale: (hd as f64).powf(-0.5) as f32,
        q_proj: quant(seed * 100 + 4, heads * hd * 2, hidden),
        k_proj: quant(seed * 100 + 5, kv_heads * hd, hidden),
        v_proj: quant(seed * 100 + 6, kv_heads * hd, hidden),
        o_proj: quant(seed * 100 + 7, hidden, heads * hd),
        q_norm: norm(seed * 100 + 8, hd, eps),
        k_norm: norm(seed * 100 + 9, hd, eps),
        rope_dim: ix.rope_dim,
        rope_theta: ix.rope_theta,
        indexer: Some(ix),
        ane: None,
    };
    (attn, hidden)
}

/// Every `attention_cases` step of the golden file through `attn` of the
/// case's seed; the notes of the steps that differ.
fn attention_mismatches(dense: bool) -> Vec<String> {
    let g = golden();
    let mut bad = Vec::new();
    for case in g["attention_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let seed = case["seed"].as_u64().unwrap();
        let b = usize_of(case, "batch");
        let (mut attn, hidden) = synthetic_attention(seed, case_budget(case));
        if dense {
            attn.indexer = None;
        }
        let mut kv = KvCache::default();
        let mut offset = 0;
        for (j, (s, want)) in schedule(case)
            .into_iter()
            .zip(case["steps"].as_array().unwrap())
            .enumerate()
        {
            let x = bf16(seed * 100 + 10 + j as u64, &[b, s, hidden], 4.0);
            let out = attn.forward_cached(&x, b, s, &mut kv, offset).unwrap();
            offset += s;
            let tag = if dense {
                format!("dense.{name}.{j}")
            } else {
                format!("{name}.{j}")
            };
            bad.extend(check(&want["out"], &tag, &out));
        }
    }
    bad
}

#[test]
fn qsa_attention_matches_reference() {
    if crate::qwen4::skip_without_metal() {
        return;
    }
    let bad = attention_mismatches(false);
    assert!(
        bad.is_empty(),
        "attention differs from the reference: {bad:#?}"
    );
}

/// The golden steps past the budget are sparse: dense attention misses
/// them, and only them.
#[test]
fn qsa_dense_attention_misses_past_budget() {
    if crate::qwen4::skip_without_metal() {
        return;
    }
    let g = golden();
    let mut want = Vec::new();
    for case in g["attention_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let budget = case_budget(case).unwrap_or_else(|| usize_of(&g["indexer"], "budget"));
        let mut total = 0;
        for (j, s) in schedule(case).into_iter().enumerate() {
            total += s;
            if total > budget {
                want.push(format!("dense.{name}.{j}"));
            }
        }
    }
    let got: Vec<String> = attention_mismatches(true)
        .into_iter()
        .map(|note| note.split(':').next().unwrap().to_string())
        .collect();
    assert_eq!(
        got, want,
        "dense attention should differ exactly past the budget"
    );
}

// ---------------------------------------------------------------------------
// Decode-step selection kernel against the argpartition chain
// ---------------------------------------------------------------------------

/// The bits of a selection: shapes, dtypes, `tok`, `valid` as 0/1.
fn sel_bits(sel: &Selection) -> (Vec<usize>, String, Vec<i32>, Vec<usize>, String, Vec<i32>) {
    (
        sel.tok.shape(),
        sel.tok.dtype(),
        sel.tok.to_vec_i32().unwrap(),
        sel.valid.shape(),
        sel.valid.dtype(),
        sel.valid.astype(DType::I32).unwrap().to_vec_i32().unwrap(),
    )
}

/// The chain `Indexer::select` runs for one decode position, from its block
/// scores `[B, 1, n]` on.
fn chain_selection(scores: &MlxArray, b: usize, k: usize, r: usize, kv_len: usize) -> Selection {
    let n = scores.shape()[2];
    let cols = MlxArray::arange(0.0, n as f64, 1.0, DType::I32).unwrap();
    let (best, ids) = top_step(scores, &cols, None, None, k).unwrap();
    let n_complete = MlxArray::arange(kv_len as f64, (kv_len + 1) as f64, 1.0, DType::I32)
        .unwrap()
        .floor_divide_scalar(r as f32)
        .unwrap()
        .broadcast_to(&[b, 1])
        .unwrap()
        .reshape(&[b as i64, 1, 1])
        .unwrap();
    finish_selection(&ids, &best, &n_complete, b, 1, k, r, kv_len).unwrap()
}

/// Adversarial score rows: `kind` picks the distribution.
fn scores_of(kind: &str, seed: u64, len: usize) -> Vec<f32> {
    let u = |i: usize| splitmix(seed, i as u64);
    (0..len)
        .map(|i| {
            let x = u(i);
            let unit = (x >> 40) as f32 / (1u64 << 24) as f32;
            match kind {
                // Distinct-ish relu sums with exact zeros, as the indexer makes.
                "relu" => (unit * 2.0 - 0.6).max(0.0) * 7.0,
                // A handful of levels: long runs of equal scores.
                "levels" => (x % 5) as f32 * 0.25,
                "equal" => 1.5,
                // Two levels near the top: the threshold falls inside a tie.
                "two" => {
                    if x % 3 == 0 {
                        2.0
                    } else {
                        1.0
                    }
                }
                // -0 and +0 compare equal.
                "zeros" => match x % 4 {
                    0 => -0.0,
                    1 => 0.0,
                    2 => unit,
                    _ => -unit,
                },
                // Masked blocks: past n - k of them the picks hold -inf.
                "neginf" => {
                    if x % 4 != 0 {
                        f32::NEG_INFINITY
                    } else {
                        unit
                    }
                }
                // NaN after every number, equal among themselves.
                "nan" => match x % 5 {
                    0..=2 => f32::NAN,
                    3 => f32::NEG_INFINITY,
                    _ => unit,
                },
                "inf" => match x % 7 {
                    0 => f32::INFINITY,
                    1 => -unit,
                    2 => f32::NAN,
                    _ => unit,
                },
                // Subnormals and the extremes of the range.
                "tiny" => match x % 6 {
                    0 => f32::from_bits(1),
                    1 => -f32::from_bits(1),
                    2 => f32::MAX,
                    3 => f32::MIN,
                    4 => f32::from_bits((x >> 41) as u32),
                    _ => f32::MIN_POSITIVE,
                },
                // Ascending scores: every row of the merge sort crosses blocks.
                "ascending" => i as f32,
                "descending" => -(i as f32),
                other => panic!("no score kind {other}"),
            }
        })
        .collect()
}

const KINDS: [&str; 12] = [
    "relu",
    "levels",
    "equal",
    "two",
    "zeros",
    "neginf",
    "nan",
    "inf",
    "tiny",
    "ascending",
    "descending",
    "relu",
];

/// Every case: the kernel's `tok` and `valid` equal the chain's, bit for bit.
#[test]
fn qsa_decode_select_matches_chain_on_scores() {
    if crate::qwen4::skip_without_metal() {
        return;
    }
    let r = 4;
    let block_topk = 512;
    let mut cases = Vec::new();
    // (n, k) of the real budget around the kernel's boundaries.
    for n in [
        511usize, 512, 513, 1023, 1024, 1025, 2048, 4095, 4096, 4097, 8192, 12000, 32767, 32768,
        32769, 65535, 65536,
    ] {
        cases.push((n, block_topk.min(n)));
    }
    // Small and large k: one pick, the golden budget, the sort maximum.
    for (n, k) in [
        (1usize, 1usize),
        (2, 1),
        (37, 16),
        (16, 16),
        (3000, 1),
        (3000, 2),
        (5000, 1024),
        (2048, 1024),
        (1024, 1024),
        (700, 513),
    ] {
        cases.push((n, k));
    }
    let mut bad = Vec::new();
    let mut checked = 0;
    for (ci, &(n, k)) in cases.iter().enumerate() {
        assert!(decode_select_supports(n, k), "n {n} k {k}");
        for (ki, kind) in KINDS.iter().enumerate() {
            // Two rows for a few cases; the remainder of the last block varies.
            let b = if (ci + ki) % 5 == 0 { 2 } else { 1 };
            let kv_len = n * r + (ci + ki) % r;
            let seed = (ci * 100 + ki) as u64;
            let host = scores_of(kind, seed, b * n);
            let scores = MlxArray::from_f32(&[b, 1, n], &host).unwrap();
            let want = sel_bits(&chain_selection(&scores, b, k, r, kv_len));
            let got = sel_bits(&decode_selection(&scores, b, n, k, r, kv_len).unwrap());
            checked += 1;
            if got != want {
                let first = got
                    .2
                    .iter()
                    .zip(&want.2)
                    .position(|(a, b)| a != b)
                    .map(|i| (i, got.2[i], want.2[i]));
                let first_valid = got.5.iter().zip(&want.5).position(|(a, b)| a != b);
                bad.push(format!(
                    "n {n} k {k} b {b} kv {kv_len} {kind}: shapes {:?}/{:?} dtypes {}/{} \
                     first tok diff {first:?} first valid diff {first_valid:?}",
                    got.0, want.0, got.4, want.4
                ));
            }
        }
    }
    assert!(
        bad.is_empty(),
        "{} of {checked} differ: {bad:#?}",
        bad.len()
    );
}

/// A decode-step indexer over `n_blocks` random block keys (the real
/// indexer's shapes; the hidden size is the golden one).
fn decode_indexer(seed: u64, b: usize, kv_len: usize) -> (Indexer, IndexerCache, MlxArray) {
    let g = golden();
    let ix = indexer(&g, seed, Some(2048));
    let (r, d) = (ix.ratio, ix.head_dim);
    let offset = kv_len - 1;
    let cache = IndexerCache {
        tail: Some(bf16(seed * 10 + 1, &[b, r - 1, d], 2.0)),
        blocks: Some(bf16(seed * 10 + 2, &[b, offset / r, d], 2.0)),
        len: offset,
    };
    let x = bf16(
        seed * 10 + 3,
        &[b, 1, usize_of(&g["indexer"], "hidden")],
        4.0,
    );
    (ix, cache, x)
}

/// `Indexer::select` on one position, kernel against chain: the same
/// selection, the same caches, and the same sparse attention over it.
#[test]
fn qsa_decode_select_matches_chain_in_select() {
    if crate::qwen4::skip_without_metal() {
        return;
    }
    let mut bad = Vec::new();
    // Contexts around block and budget edges; the remainder r - 1 and 0.
    for (i, &(kv_len, b)) in [
        (2049usize, 1usize),
        (2052, 1),
        (2053, 2),
        (4099, 1),
        (16388, 1),
        (18000, 1),
        (18003, 2),
        (48001, 1),
        (131072, 1),
    ]
    .iter()
    .enumerate()
    {
        let (ix, cache, x) = decode_indexer(40 + i as u64, b, kv_len);
        let offset = kv_len - 1;
        let mut c_old = cache.try_clone().unwrap();
        let mut c_new = cache.try_clone().unwrap();
        let old = ix
            .select_with(&x, b, 1, &mut c_old, offset, false)
            .unwrap()
            .expect("past the budget");
        let new = ix
            .select_with(&x, b, 1, &mut c_new, offset, true)
            .unwrap()
            .expect("past the budget");
        if sel_bits(&old) != sel_bits(&new) {
            bad.push(format!("kv {kv_len} b {b}: selection"));
        }
        let blocks = |c: &IndexerCache| c.blocks.as_ref().unwrap().to_vec_f32().unwrap();
        let tail = |c: &IndexerCache| c.tail.as_ref().unwrap().to_vec_f32().unwrap();
        if c_old.len != c_new.len
            || blocks(&c_old) != blocks(&c_new)
            || tail(&c_old) != tail(&c_new)
        {
            bad.push(format!("kv {kv_len} b {b}: cache"));
        }
        // The attention over both selections (bf16, 2 kv heads of 256).
        let (heads, kvh, hd) = (16usize, 2usize, 256usize);
        let q = bf16(i as u64 * 7 + 1, &[b, heads, 1, hd], 2.0);
        let keys = bf16(i as u64 * 7 + 2, &[b, kvh, kv_len, hd], 2.0);
        let values = bf16(i as u64 * 7 + 3, &[b, kvh, kv_len, hd], 2.0);
        let scale = (hd as f32).powf(-0.5);
        let a_old = sparse_decode(&q, &keys, &values, &old, scale).unwrap();
        let a_new = sparse_decode(&q, &keys, &values, &new, scale).unwrap();
        if raw(&a_old) != raw(&a_new) {
            bad.push(format!("kv {kv_len} b {b}: attention"));
        }
    }
    assert!(bad.is_empty(), "kernel differs from the chain: {bad:#?}");
}

/// The decode row gather copies the rows `take_along_axis` reads: from the
/// cache's views (buffers with capacity past `kv_len`), from views with a
/// non-unit row stride and from strided picks, for batch 1 and 2 and every
/// float dtype; the sparse attention over them has the same bits.
#[test]
fn qsa_row_gather_matches_take_along_axis() {
    if crate::qwen4::skip_without_metal() {
        return;
    }
    let bits = |a: &MlxArray| -> (Vec<usize>, String, Vec<u32>) {
        let v = a.to_vec_f32().unwrap();
        (
            a.shape(),
            a.dtype(),
            v.into_iter().map(f32::to_bits).collect(),
        )
    };
    let (heads, kvh, hd) = (16usize, 2usize, 256usize);
    let scale = (hd as f32).powf(-0.5);
    let mut bad = Vec::new();
    let mut slack = 0;
    for (i, &(kv_len, b, dtype, picks)) in [
        (1usize, 1usize, DType::BF16, 1usize),
        (255, 1, DType::BF16, 7),
        (256, 1, DType::F16, 64),
        (257, 2, DType::BF16, 300),
        (2050, 1, DType::BF16, 2052),
        (6001, 2, DType::F32, 2052),
        (18003, 1, DType::BF16, 2052),
    ]
    .iter()
    .enumerate()
    {
        let seed = 500 + 10 * i as u64;
        let data = |s: u64, len: usize| bf16(s, &[b, kvh, len, hd], 2.0).astype(dtype).unwrap();
        // A prefill, then one decode step, as the model fills the cache.
        let mut kv = KvCache::default();
        if kv_len > 1 {
            drop(
                kv.append(&data(seed, kv_len - 1), &data(seed + 1, kv_len - 1))
                    .unwrap(),
            );
        }
        let (keys, values) = kv.append(&data(seed + 2, 1), &data(seed + 3, 1)).unwrap();
        if kv.capacity() > kv_len {
            slack += 1;
        }
        // Picks with repeats, both ends of the cache and a strided layout.
        let tok: Vec<f32> = (0..b * picks)
            .map(|j| match j % picks {
                0 => 0.0,
                1 => (kv_len - 1) as f32,
                _ => (splitmix(seed + 4, j as u64) % kv_len as u64) as f32,
            })
            .collect();
        let tok = MlxArray::from_f32(&[picks, 1, b], &tok)
            .unwrap()
            .astype(DType::I32)
            .unwrap()
            .transpose(&[2, 1, 0])
            .unwrap();
        let valid: Vec<f32> = (0..b * picks)
            .map(|j| {
                (j % picks == 0 || !splitmix(seed + 5, j as u64).is_multiple_of(5)) as u8 as f32
            })
            .collect();
        let valid = MlxArray::from_f32(&[b, 1, picks], &valid)
            .unwrap()
            .not_equal_scalar(0.0)
            .unwrap();
        let sel = Selection { tok, valid };
        // The same rows behind a non-unit last stride.
        let t_keys = keys.transpose(&[0, 1, 3, 2]).unwrap().contiguous().unwrap();
        let t_keys = t_keys.transpose(&[0, 1, 3, 2]).unwrap();
        for (name, keys) in [("cache", &keys), ("strided", &t_keys)] {
            let tag = format!("kv {kv_len} b {b} {dtype:?} {name}");
            let (k, v) = gather_rows(keys, &values, &sel.tok)
                .unwrap()
                .expect("the gather takes the inputs");
            let own = sel.tok.reshape(&[b as i64, 1, picks as i64, 1]).unwrap();
            if bits(&k) != bits(&keys.take_along_axis(&own, 2).unwrap())
                || bits(&v) != bits(&values.take_along_axis(&own, 2).unwrap())
            {
                bad.push(format!("{tag}: rows"));
            }
            let q = data(seed + 6, 1)
                .reshape(&[b as i64, kvh as i64, 1, hd as i64])
                .unwrap();
            let q = tachyon_mlx::concatenate(&vec![&q; heads / kvh], 1).unwrap();
            let new = sparse_decode_with(&q, keys, &values, &sel, scale, true).unwrap();
            let old = sparse_decode_with(&q, keys, &values, &sel, scale, false).unwrap();
            if bits(&new) != bits(&old) {
                bad.push(format!("{tag}: attention"));
            }
        }
    }
    assert!(
        slack >= 3,
        "too few caches with capacity past their length: {slack}"
    );
    assert!(bad.is_empty(), "the row gather differs: {bad:#?}");
}

/// A synthetic attention layer decodes past the budget with the same bits
/// under both paths, step after step.
#[test]
fn qsa_decode_attention_same_bits_both_paths() {
    if crate::qwen4::skip_without_metal() {
        return;
    }
    let mut bad = Vec::new();
    for (i, &prefix) in [2050usize, 6001, 20003].iter().enumerate() {
        let seed = 70 + i as u64;
        let (attn, hidden) = synthetic_attention(seed, Some(2048));
        let ix = attn.indexer.as_ref().unwrap();
        let (r, d) = (ix.ratio, ix.head_dim);
        let (kvh, hd) = (attn.n_kv_heads, attn.head_dim);
        let fresh = || {
            KvCache::from_arrays(
                bf16(seed * 10 + 1, &[1, kvh, prefix, hd], 2.0),
                bf16(seed * 10 + 2, &[1, kvh, prefix, hd], 2.0),
            )
            .with_indexer(IndexerCache {
                tail: Some(bf16(seed * 10 + 3, &[1, r - 1, d], 2.0)),
                blocks: Some(bf16(seed * 10 + 4, &[1, prefix / r, d], 2.0)),
                len: prefix,
            })
        };
        let run = |fused: bool| {
            FUSED_SELECT.with(|c| c.set(Some(fused)));
            let mut kv = fresh();
            let mut outs = Vec::new();
            for j in 0..6 {
                let x = bf16(seed * 10 + 5 + j as u64, &[1, 1, hidden], 4.0);
                let y = attn.forward_cached(&x, 1, 1, &mut kv, prefix + j).unwrap();
                outs.push(raw(&y));
            }
            FUSED_SELECT.with(|c| c.set(None));
            outs
        };
        let (old, new) = (run(false), run(true));
        for (j, (a, b)) in old.iter().zip(&new).enumerate() {
            if a != b {
                bad.push(format!("prefix {prefix} step {j}"));
            }
        }
    }
    assert!(bad.is_empty(), "decode differs between paths: {bad:?}");
}

/// The golden decode steps (budgets 64 and 2048, batch 2) also hold on the
/// chain path; the default run covers the kernel.
#[test]
fn qsa_golden_with_chain_select() {
    if crate::qwen4::skip_without_metal() {
        return;
    }
    FUSED_SELECT.with(|c| c.set(Some(false)));
    let bad = attention_mismatches(false);
    FUSED_SELECT.with(|c| c.set(None));
    assert!(
        bad.is_empty(),
        "chain path differs from the reference: {bad:#?}"
    );
}

/// `x` with a data dependency on `tok` and the same values: the next layer
/// waits for this one, as in a decode step.
fn after(x: &MlxArray, tok: &MlxArray) -> MlxArray {
    let dtype = match x.dtype().as_str() {
        "bfloat16" => DType::BF16,
        _ => DType::F32,
    };
    let zero = tok
        .slice(&[0, 0, 0], &[1, 1, 1], &[1, 1, 1])
        .unwrap()
        .astype(dtype)
        .unwrap()
        .multiply_scalar(0.0)
        .unwrap();
    x.add(&zero).unwrap()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// Median microseconds per layer of `layers` steps run back to back (each
/// waits for the previous one) in one eval.
fn time_chain(
    reps: usize,
    layers: usize,
    mut step: impl FnMut(usize, Option<&MlxArray>) -> Selection,
) -> f64 {
    let mut times = Vec::new();
    for rep in 0..reps + 3 {
        let t = std::time::Instant::now();
        let mut prev: Option<MlxArray> = None;
        let mut outs = Vec::new();
        for l in 0..layers {
            let sel = step(l, prev.as_ref());
            prev = Some(sel.tok.try_clone().unwrap());
            outs.push(sel.tok);
            outs.push(sel.valid);
        }
        tachyon_mlx::eval(&outs).unwrap();
        if rep >= 3 {
            times.push(t.elapsed().as_secs_f64() * 1e6 / layers as f64);
        }
    }
    median(times)
}

/// Synthetic timing (no weights): one decode-position `select` per layer,
/// chain against kernel, ten layers back to back per eval, at long contexts.
/// Run with `cargo test --release -p tachyon-model qsa_decode_select_bench
/// -- --ignored --nocapture`.
#[test]
#[ignore]
fn qsa_decode_select_bench() {
    if crate::qwen4::skip_without_metal() {
        return;
    }
    const LAYERS: usize = 10;
    const REPS: usize = 30;
    println!("ten layers back to back per eval, median of {REPS}, us per layer");
    println!(
        "| context | blocks | select chain | select kernel | saved | pick chain | pick kernel | saved |"
    );
    println!("|---|---|---|---|---|---|---|---|");
    for kv_len in [18 * 1024usize, 47 * 1024, 64 * 1024, 128 * 1024] {
        let layers: Vec<(Indexer, IndexerCache, MlxArray)> = (0..LAYERS)
            .map(|l| decode_indexer(200 + l as u64, 1, kv_len))
            .collect();
        for (_, c, x) in &layers {
            let mut arrays: Vec<MlxArray> = c
                .arrays()
                .into_iter()
                .map(|a| a.try_clone().unwrap())
                .collect();
            arrays.push(x.try_clone().unwrap());
            tachyon_mlx::eval(&arrays).unwrap();
        }
        // Full select: projection, cache update, scores, pick.
        let full = |fused: bool| {
            time_chain(REPS, LAYERS, |l, prev| {
                let (ix, c, x) = &layers[l];
                let x = prev.map_or_else(|| x.try_clone().unwrap(), |t| after(x, t));
                let mut c = c.try_clone().unwrap();
                ix.select_with(&x, 1, 1, &mut c, kv_len - 1, fused)
                    .unwrap()
                    .unwrap()
            })
        };
        let (full_chain, full_kernel) = (full(false), full(true));
        // Pick only: from the block scores to the selection.
        let n = kv_len / 4;
        let scores: Vec<MlxArray> = (0..LAYERS)
            .map(|l| MlxArray::from_f32(&[1, 1, n], &scores_of("relu", 900 + l as u64, n)).unwrap())
            .collect();
        tachyon_mlx::eval(
            &scores
                .iter()
                .map(|s| s.try_clone().unwrap())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let pick = |fused: bool| {
            time_chain(REPS, LAYERS, |l, prev| {
                let s =
                    prev.map_or_else(|| scores[l].try_clone().unwrap(), |t| after(&scores[l], t));
                if fused {
                    decode_selection(&s, 1, n, 512, 4, kv_len).unwrap()
                } else {
                    chain_selection(&s, 1, 512, 4, kv_len)
                }
            })
        };
        let (pick_chain, pick_kernel) = (pick(false), pick(true));
        println!(
            "| {}k | {n} | {full_chain:.1} | {full_kernel:.1} | {:.1} | {pick_chain:.1} | {pick_kernel:.1} | {:.1} |",
            kv_len / 1024,
            full_chain - full_kernel,
            pick_chain - pick_kernel
        );
    }
}

/// `qsa_select_row` repeated `reps` times in one dispatch: the kernel's own
/// latency without launch and sync costs.
const SELECT_BENCH: &str = r#"
struct QsaBenchParams {
  QsaSelectParams p;
  uint reps;
};

template <int KPT, bool STREAM>
[[kernel, max_total_threads_per_threadgroup(QSA_THREADS)]] void
tachyon_qsa_select_bench(
    const device float* scores [[buffer(0)]],
    device int* tok [[buffer(1)]],
    device int* valid [[buffer(2)]],
    constant QsaBenchParams& bp [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  QSA_SHARED_DECL
  for (uint i = 0; i < bp.reps; i++) {
    qsa_select_row<KPT, STREAM>(
        scores, tok, valid, bp.p, sh, tgid.y, lid, simd_gid, simd_lid);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  }
}

#define QSA_BENCH(KPT, STREAM)                                       \
  template [[host_name("tachyon_qsa_select_bench_" #KPT)]] [[kernel]] \
  decltype(tachyon_qsa_select_bench<KPT, STREAM>)                    \
      tachyon_qsa_select_bench<KPT, STREAM>;
QSA_BENCH(8, false)
QSA_BENCH(16, false)
QSA_BENCH(32, false)
QSA_BENCH(64, true)
"#;

/// The kernel's latency for one row (`k = 512`, `r = 4`), microseconds:
/// `(t(201 reps) - t(1 rep)) / 200`, median of 9. Run with
/// `cargo test --release -p tachyon-model qsa_decode_select_kernel_latency
/// -- --ignored --nocapture`.
#[test]
#[ignore]
fn qsa_decode_select_kernel_latency() {
    if crate::qwen4::skip_without_metal() {
        return;
    }
    let source = format!("{}\n{SELECT_BENCH}", super::SELECT_SOURCE);
    println!("| blocks | per thread | kernel us |");
    println!("|---|---|---|");
    for n in [4608usize, 12032, 16384, 32768, 65536] {
        let per_thread = n.div_ceil(1024).next_power_of_two();
        let kernel = tachyon_mlx::fused_kernel(
            "tachyon_qsa_select_bench",
            &source,
            &format!("tachyon_qsa_select_bench_{per_thread}"),
            tachyon_mlx::MathMode::Safe,
        )
        .unwrap();
        let scores = MlxArray::from_f32(&[1, 1, n], &scores_of("relu", 5, n)).unwrap();
        scores.eval().unwrap();
        let (k, r, kv_len) = (512usize, 4usize, n * 4 + 1);
        let picks = (k + 1) * r;
        let run = |reps: u32| {
            let params: Vec<u8> = [n as u32, k as u32, r as u32, kv_len as u32, reps]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            let t = std::time::Instant::now();
            let out = kernel
                .launch(
                    &[&scores],
                    &[
                        tachyon_mlx::MetalOutput {
                            shape: vec![1, 1, picks],
                            dtype: DType::I32,
                        },
                        tachyon_mlx::MetalOutput {
                            shape: vec![1, 1, picks],
                            dtype: DType::I32,
                        },
                    ],
                    &params,
                    [1024, 1, 1],
                    [1024, 1, 1],
                )
                .unwrap();
            tachyon_mlx::eval(&out).unwrap();
            t.elapsed().as_secs_f64() * 1e6
        };
        let mut per = Vec::new();
        for _ in 0..9 {
            let one = run(1);
            let many = run(201);
            per.push((many - one) / 200.0);
        }
        println!("| {n} | {per_thread} | {:.2} |", median(per));
    }
}

/// Synthetic timing (no weights) of the decode sparse attention, gather plus
/// SDPA, at real shapes (16 heads, 2 kv heads of 256, 2052 picks, a cache
/// buffer with capacity past `kv_len`), ten layers back to back per eval:
/// `take_along_axis` on the cache view (the old path), `take` along the token
/// axis of the view, mlx-lm's flat-row `take` on the whole buffer (needs the
/// buffer, which attention does not get) and the row gather kernel on the
/// view (the new path). Every way must give the same bits. Run with `cargo
/// test --release -p tachyon-model qsa_sparse_decode_gather_bench -- --ignored
/// --nocapture`.
#[test]
#[ignore]
fn qsa_sparse_decode_gather_bench() {
    if crate::qwen4::skip_without_metal() {
        return;
    }
    const LAYERS: usize = 10;
    const REPS: usize = 30;
    const WAYS: usize = 4;
    let (heads, kvh, hd, picks) = (16usize, 2usize, 256usize, 2052usize);
    let scale = (hd as f32).powf(-0.5);
    println!("gather + sdpa, ten layers back to back per eval, median of {REPS}, us per layer");
    println!(
        "| context | take_along_axis (old) | take on view | flat rows on buffer | row gather \
         kernel (new) | saved | same bits |"
    );
    println!("|---|---|---|---|---|---|---|");
    for kv_len in [18 * 1024usize, 47 * 1024, 64 * 1024] {
        let cap = kv_len.div_ceil(256) * 256 + 256;
        let layers: Vec<(MlxArray, MlxArray, MlxArray, Selection)> = (0..LAYERS)
            .map(|l| {
                let s = 300 + l as u64 * 10;
                let kb = bf16(s, &[1, kvh, cap, hd], 2.0);
                let vb = bf16(s + 1, &[1, kvh, cap, hd], 2.0);
                let q = bf16(s + 2, &[1, heads, 1, hd], 2.0);
                let n = kv_len / 4;
                let scores = MlxArray::from_f32(&[1, 1, n], &scores_of("relu", s + 3, n)).unwrap();
                let sel = decode_selection(&scores, 1, n, 512, 4, kv_len).unwrap();
                tachyon_mlx::eval(&[
                    kb.try_clone().unwrap(),
                    vb.try_clone().unwrap(),
                    q.try_clone().unwrap(),
                    sel.tok.try_clone().unwrap(),
                    sel.valid.try_clone().unwrap(),
                ])
                .unwrap();
                (kb, vb, q, sel)
            })
            .collect();
        let view = |buf: &MlxArray| {
            buf.slice(
                &[0, 0, 0, 0],
                &[1, kvh as i32, kv_len as i32, hd as i32],
                &[1, 1, 1, 1],
            )
            .unwrap()
        };
        let attend = |way: usize, l: usize, q: &MlxArray| {
            let (kb, vb, _, sel) = &layers[l];
            let (k, v) = match way {
                0 => {
                    let own = sel.tok.reshape(&[1, 1, picks as i64, 1]).unwrap();
                    (
                        view(kb).take_along_axis(&own, 2).unwrap(),
                        view(vb).take_along_axis(&own, 2).unwrap(),
                    )
                }
                1 => {
                    let own = sel.tok.reshape(&[picks as i64]).unwrap();
                    (
                        view(kb).take(&own, 2).unwrap(),
                        view(vb).take(&own, 2).unwrap(),
                    )
                }
                2 => {
                    let first = MlxArray::arange(0.0, (kvh * cap) as f64, cap as f64, DType::I32)
                        .unwrap()
                        .reshape(&[1, kvh as i64, 1])
                        .unwrap();
                    let rows = first.add(&sel.tok).unwrap();
                    let flat = |b: &MlxArray| b.reshape(&[-1, hd as i64]).unwrap();
                    (
                        flat(kb).take(&rows, 0).unwrap(),
                        flat(vb).take(&rows, 0).unwrap(),
                    )
                }
                _ => gather_rows(&view(kb), &view(vb), &sel.tok)
                    .unwrap()
                    .expect("the gather takes the inputs"),
            };
            let mask = sel.valid.reshape(&[1, 1, 1, picks as i64]).unwrap();
            q.scaled_dot_product_attention(&k, &v, scale, Some(&mask), "")
                .unwrap()
        };
        let mut outs: Vec<Vec<u8>> = Vec::new();
        let mut times = Vec::new();
        for way in 0..WAYS {
            let mut t = Vec::new();
            for rep in 0..REPS + 3 {
                let start = std::time::Instant::now();
                let mut prev: Option<MlxArray> = None;
                let mut all = Vec::new();
                for (l, layer) in layers.iter().enumerate() {
                    // Each layer waits for the previous one, as in the model.
                    let q = match &prev {
                        None => layer.2.try_clone().unwrap(),
                        Some(p) => layer
                            .2
                            .add(
                                &p.slice(&[0, 0, 0, 0], &[1, 1, 1, 1], &[1, 1, 1, 1])
                                    .unwrap()
                                    .multiply_scalar(0.0)
                                    .unwrap(),
                            )
                            .unwrap(),
                    };
                    let o = attend(way, l, &q);
                    prev = Some(o.try_clone().unwrap());
                    all.push(o);
                }
                tachyon_mlx::eval(&all).unwrap();
                if rep >= 3 {
                    t.push(start.elapsed().as_secs_f64() * 1e6 / LAYERS as f64);
                }
                if rep == 0 {
                    outs.push(all.iter().flat_map(raw).collect());
                }
            }
            times.push(median(t));
        }
        println!(
            "| {}k | {:.1} | {:.1} | {:.1} | {:.1} | {:.1} | {} |",
            kv_len / 1024,
            times[0],
            times[1],
            times[2],
            times[3],
            times[0] - times[3],
            outs.iter().all(|o| *o == outs[0])
        );
    }
}
