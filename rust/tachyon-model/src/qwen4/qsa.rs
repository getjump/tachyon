//! QSA: picked-key sparse attention past the indexer's key budget, op for op
//! with `QSAIndexer`, `_key_mask` and `Attention._sparse_attention` of
//! `mlx_lm/models/qwen4_exp/layers.py`, and the `indexed_attention` Metal
//! kernel of `mlx_lm/kernels/sparse_attention.py`, whose sources are copied
//! verbatim into `sparse_attention/` (same text, same template arguments;
//! mlx-lm is MIT, `third_party/LICENSE.mlx-lm`).
//!
//! `TACHYON_QSA=0` turns it off: the indexer weights are not loaded and the
//! model keeps the dense path (refusing to cross the budget unless
//! `TACHYON_DENSE_LONG` allows it).
//!
//! A decode step (`S == 1`) picks its blocks with one Metal kernel
//! (`qsa_select.metal`) after the scores instead of the reference's
//! `argpartition` chain; the picks keep the chain's bits and order.
//! `TACHYON_QSA_FUSED_SELECT=0` keeps the chain. Its sparse attention copies
//! the picked key and value rows out of the cache views with one more kernel
//! instead of two `take_along_axis` (same elements, same bits);
//! `TACHYON_QSA_ROW_GATHER=0` keeps the latter.
//!
//! The one structural difference from the reference is the indexer cache
//! layout (see [`IndexerCache`]): it keeps only the rows the reference reads
//! back. Every array that feeds the selection is computed by the reference's
//! ops on the reference's shapes, so the selection has the same bits.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use tachyon_core::{DType, Error};
use tachyon_mlx::{
    FusedKernel, MathMode, MetalKernel, MetalKernelOptions, MetalOutput, MlxArray, TemplateArg,
};

use super::cache::{IndexerCache, keep_last};
use super::config::Qwen4Config;
use super::layers::RmsNorm;
use super::ops::{dtype_of, reshape};
use super::weights::{Loader, QuantLinear};

type R<T> = Result<T, Error>;

/// `_TOPK_KEY_BLOCK`: the prefill top k scores this many key blocks at a time.
const TOPK_KEY_BLOCK: usize = 4096;
/// `sparse_prefill_min_context`: without the kernel, prefill reads only the
/// picked keys from this cache length on (the gather path, not ported).
const SPARSE_PREFILL_MIN_CONTEXT: usize = 32768;

/// Bench-only probe bits (`qwen4_longctx`): repeat one decode component
/// serially after itself (the repeat reads the first's output through
/// `depends`, so the bits are unchanged) to measure what it costs in place.
pub static PROBE: AtomicU32 = AtomicU32::new(0);
pub const PROBE_DUP_SCORES: u32 = 1;
pub const PROBE_DUP_SELECT: u32 = 2;
pub const PROBE_DUP_GATHER: u32 = 4;
pub const PROBE_DUP_SDPA: u32 = 8;
pub const PROBE_DUP_PROJ: u32 = 16;
/// Dense attention over the whole cache instead of QSA (not exact; timing only).
pub const PROBE_DENSE: u32 = 32;
/// Repeat the indexer's query prep (q_norm, rope, fp32 cast).
pub const PROBE_DUP_QPREP: u32 = 64;
/// Use the reference score chain instead of the fused scores kernel.
pub const PROBE_NO_FUSED_SCORES: u32 = 128;
/// Compute both score paths and count bitwise differences.
pub const PROBE_CHECK_SCORES: u32 = 256;
pub static CHECKED: AtomicU32 = AtomicU32::new(0);
pub static MISMATCH: AtomicU32 = AtomicU32::new(0);
/// Copies a `PROBE_DUP_*` bit adds (amplifies the signal; default 1).
pub static PROBE_REPEAT: AtomicU32 = AtomicU32::new(1);
fn dups() -> usize {
    PROBE_REPEAT.load(Ordering::Relaxed).max(1) as usize
}
pub fn probe(bit: u32) -> bool {
    PROBE.load(Ordering::Relaxed) & bit != 0
}

/// `TACHYON_QSA` (default on): load the indexers and run QSA past the budget.
/// The selection kernel is Metal; without it QSA is off and prompts past the
/// budget need `TACHYON_DENSE_LONG`.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("TACHYON_QSA").map_or(true, |v| v != "0") && tachyon_mlx::metal_available()
    })
}

/// The indexer's output: per query, the key positions `[B, S, (k + 1) * r]`
/// (the picked blocks, then the query's own partial block) and their mask.
pub struct Selection {
    pub tok: MlxArray,
    pub valid: MlxArray,
}

/// `QSAIndexer`: picks, per query, a budget of compressed key blocks.
pub struct Indexer {
    pub n_heads: usize,
    pub head_dim: usize,
    pub budget: usize,
    pub ratio: usize,
    pub block_topk: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub proj: QuantLinear,
    pub q_norm: RmsNorm,
    pub k_norm: RmsNorm,
}

impl Indexer {
    /// `{name}.index_qk_proj` plus the two norms; `None` when the checkpoint
    /// has no indexer at `name`.
    pub fn load(l: &Loader, name: &str, cfg: &Qwen4Config) -> R<Option<Self>> {
        if !l.has(&format!("{name}.index_qk_proj.weight")) {
            return Ok(None);
        }
        let proj = l.linear(&format!("{name}.index_qk_proj"), &cfg.quant)?;
        let q_norm = RmsNorm::load(l, &format!("{name}.q_layernorm"), cfg.eps, None)?;
        let k_norm = RmsNorm::load(l, &format!("{name}.k_layernorm"), cfg.eps, None)?;
        Self::new(cfg, proj, q_norm, k_norm).map(Some)
    }

    pub fn new(cfg: &Qwen4Config, proj: QuantLinear, q_norm: RmsNorm, k_norm: RmsNorm) -> R<Self> {
        if cfg.indexer_kv_heads != 1 {
            return Err(Error::InvalidConfig(format!(
                "QSA indexer has {} key heads; the reference reads one",
                cfg.indexer_kv_heads
            )));
        }
        Ok(Self {
            n_heads: cfg.indexer_n_heads,
            head_dim: cfg.indexer_head_dim,
            budget: cfg.indexer_budget,
            ratio: cfg.indexer_compress_ratio,
            block_topk: cfg.indexer_budget / cfg.indexer_compress_ratio,
            // `int(head_dim * partial_rotary_factor)` of the attention heads.
            rope_dim: cfg.rope_dim,
            rope_theta: cfg.rope_theta,
            proj,
            q_norm,
            k_norm,
        })
    }

    /// `QSAIndexer.__call__(x, cache)` without left padding: updates `cache`
    /// with the `S` new tokens, then returns `None` while every key fits in
    /// the budget, else the selection. `offset` is the attention cache length
    /// before these tokens.
    pub fn select(
        &self,
        x: &MlxArray,
        b: usize,
        s: usize,
        cache: &mut IndexerCache,
        offset: usize,
    ) -> R<Option<Selection>> {
        self.select_with(x, b, s, cache, offset, fused_select_enabled())
    }

    /// [`Indexer::select`] with the decode-step kernel on or off (`fused`);
    /// both give the same bits.
    pub(crate) fn select_with(
        &self,
        x: &MlxArray,
        b: usize,
        s: usize,
        cache: &mut IndexerCache,
        offset: usize,
        fused: bool,
    ) -> R<Option<Selection>> {
        if cache.len != offset {
            return Err(Error::Mlx(format!(
                "indexer cache holds {} tokens, the attention cache {offset}",
                cache.len
            )));
        }
        let (h, d, r) = (self.n_heads, self.head_dim, self.ratio);
        let (bi, si) = (b as i32, s as i32);
        let mut qk = self.proj.forward(x)?;
        if probe(PROBE_DUP_PROJ) {
            for _ in 0..dups() {
                let x2 = tachyon_mlx::depends(&[x], &[&qk])?.remove(0);
                qk = self.proj.forward(&x2)?;
            }
        }
        let split = (h * d) as i32;
        let q = qk.slice(&[0, 0, 0], &[bi, si, split], &[1, 1, 1])?;
        let q = reshape(&q, &[b, s, h, d])?;
        // One key head (`indexer_kv_heads` is 1).
        let raw_k = qk.slice(&[0, 0, split], &[bi, si, split + d as i32], &[1, 1, 1])?;
        let raw_k = reshape(&raw_k, &[b, s, d])?;
        self.update_cache(&raw_k, b, s, cache)?;
        let kv_len = offset + s;

        // Every visible token fits in the budget: the causal mask is enough.
        if kv_len <= self.budget {
            return Ok(None);
        }

        let n_blocks = kv_len / r;
        let block_keys = cache
            .blocks
            .as_ref()
            .ok_or_else(|| Error::Mlx("indexer cache has no block keys".into()))?;

        let q_in = q;
        let prep = |q: &MlxArray| -> R<MlxArray> {
            self.q_norm
                .forward(q)?
                .transpose(&[0, 2, 1, 3])?
                .rope(
                    self.rope_dim as i32,
                    false,
                    Some(self.rope_theta),
                    1.0,
                    offset as i32,
                )?
                .astype(DType::F32)
        };
        let mut q = prep(&q_in)?;
        if probe(PROBE_DUP_QPREP) {
            for _ in 0..dups() {
                let q2 = tachyon_mlx::depends(&[&q_in], &[&q])?.remove(0);
                q = prep(&q2)?;
            }
        }
        let all_visible = offset + 1 >= n_blocks * r;
        let k = self.block_topk.min(n_blocks);
        let denom = (d as f64).sqrt() as f32;

        // One position sees every complete block and scores them in one step
        // (`step == n_blocks`): the kernel replaces the top k and the token
        // arithmetic after the scores.
        if fused && s == 1 && all_visible && decode_select_supports(n_blocks, k) {
            let use_fused = fused_scores_enabled();
            let score = |q: &MlxArray| -> R<MlxArray> {
                if use_fused {
                    if let Some(s) = fused_scores(q, block_keys, b, n_blocks, d, denom)? {
                        return Ok(s);
                    }
                }
                block_scores(q, block_keys, None, b, 0, n_blocks, d, denom)
            };
            let mut scores = score(&q)?;
            if probe(PROBE_CHECK_SCORES) {
                let a = block_scores(&q, block_keys, None, b, 0, n_blocks, d, denom)?.to_vec_f32()?;
                let c = match fused_scores(&q, block_keys, b, n_blocks, d, denom)? {
                    Some(f) => f.to_vec_f32()?,
                    None => vec![f32::NAN; a.len()],
                };
                CHECKED.fetch_add(a.len() as u32, Ordering::Relaxed);
                let bad = a.iter().zip(&c).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
                MISMATCH.fetch_add(bad as u32, Ordering::Relaxed);
            }
            if probe(PROBE_DUP_SCORES) {
                for _ in 0..dups() {
                    let q2 = tachyon_mlx::depends(&[&q], &[&scores])?.remove(0);
                    scores = score(&q2)?;
                }
            }
            let mut sel = decode_selection(&scores, b, n_blocks, k, r, kv_len)?;
            if probe(PROBE_DUP_SELECT) {
                for _ in 0..dups() {
                    let s2 = tachyon_mlx::depends(&[&scores], &[&sel.tok, &sel.valid])?.remove(0);
                    sel = decode_selection(&s2, b, n_blocks, k, r, kv_len)?;
                }
            }
            return Ok(Some(sel));
        }

        // Only blocks fully in the query's past.
        let n_complete = MlxArray::arange(
            (offset + 1) as f64,
            (offset + 1 + s) as f64,
            1.0,
            DType::I32,
        )?
        .floor_divide_scalar(r as f32)?;
        let n_complete = n_complete.broadcast_to(&[b, s])?;
        let n_complete_col = reshape(&n_complete, &[b, s, 1])?;

        // Top k of the sum over heads of relu(q.k). Few queries score all key
        // blocks at once.
        let step = if s <= 16 {
            n_blocks
        } else {
            TOPK_KEY_BLOCK.max(k)
        };
        let mut best: Option<MlxArray> = None;
        let mut ids: Option<MlxArray> = None;
        let mut s0 = 0usize;
        while s0 < n_blocks {
            let s1 = (s0 + step).min(n_blocks);
            let scores = block_scores(&q, block_keys, best.as_ref(), b, s0, s1, d, denom)?;
            let cols = MlxArray::arange(s0 as f64, s1 as f64, 1.0, DType::I32)?;
            let scores = if all_visible {
                scores
            } else {
                tachyon_mlx::where_scalar(&cols.less(&n_complete_col)?, &scores, f32::NEG_INFINITY)?
            };
            let (b_next, i_next) = top_step(&scores, &cols, best.as_ref(), ids.as_ref(), k)?;
            best = Some(b_next);
            ids = Some(i_next);
            s0 += step;
        }
        let (Some(best), Some(ids)) = (best, ids) else {
            return Err(Error::Mlx("indexer selected no blocks".into()));
        };
        finish_selection(&ids, &best, &n_complete_col, b, s, k, r, kv_len).map(Some)
    }

    /// `QSAIndexer._update_cache` for `raw_k` `[B, S, D]`: each new row gets
    /// the RoPE'd `k_layernorm` of the mean of the `r` rows ending at it; the
    /// rows that end a block are kept.
    fn update_cache(
        &self,
        raw_k: &MlxArray,
        b: usize,
        s: usize,
        cache: &mut IndexerCache,
    ) -> R<()> {
        let (d, r) = (self.head_dim, self.ratio);
        let n_prev = cache.len;
        let dtype = dtype_of(raw_k)?;
        // The last `min(n_prev, r - 1) + S` raw keys of the reference's buffer.
        let keys = match cache.tail.take() {
            Some(tail) => tachyon_mlx::concatenate(&[&tail, raw_k], 1)?,
            None => raw_k.try_clone()?,
        };
        // Rows before row 0 are zeros: they are in no block.
        let start = n_prev as i64 - (r as i64 - 1);
        let rows = if start < 0 {
            let pad = MlxArray::zeros(&[b, (-start) as usize, d], dtype)?;
            tachyon_mlx::concatenate(&[&pad, &keys], 1)?
        } else {
            keys.try_clone()?
        };
        // Window i is rows i to i + r - 1 of `rows`, as a strided view.
        let m = s + r - 1;
        let windows =
            rows.as_strided(&[b, s, r, d], &[(m * d) as i64, d as i64, d as i64, 1], 0)?;
        let pooled = windows
            .astype(DType::F32)?
            .mean(&[2], false)?
            .astype(dtype)?;
        // Row t gets RoPE at t - (r - 1): the first token of a block ending at t.
        let block_keys = self.k_norm.forward(&pooled)?.rope(
            self.rope_dim as i32,
            false,
            Some(self.rope_theta),
            1.0,
            start as i32,
        )?;
        let first = (r - 1 - n_prev % r) % r;
        if first < s {
            let fresh = block_keys.slice(
                &[0, first as i32, 0],
                &[b as i32, s as i32, d as i32],
                &[1, r as i32, 1],
            )?;
            cache.blocks = Some(match cache.blocks.take() {
                Some(prev) => tachyon_mlx::concatenate(&[&prev, &fresh], 1)?,
                None => fresh.contiguous()?,
            });
        }
        cache.tail = if r > 1 {
            Some(keep_last(&keys, r - 1)?)
        } else {
            None
        };
        cache.len = n_prev + s;
        Ok(())
    }
}

/// The scores of key blocks `[s0, s1)` for `q` `[B, H, S, D]` (fp32, RoPE'd):
/// the sum over heads of relu(q.k), over sqrt(D), `[B, S, s1 - s0]`. `after`
/// orders the read of the keys after the previous step's picks.
#[allow(clippy::too_many_arguments)]
fn block_scores(
    q: &MlxArray,
    block_keys: &MlxArray,
    after: Option<&MlxArray>,
    b: usize,
    s0: usize,
    s1: usize,
    d: usize,
    denom: f32,
) -> R<MlxArray> {
    let width = s1 - s0;
    let mut kb = block_keys.slice(
        &[0, s0 as i32, 0],
        &[b as i32, s1 as i32, d as i32],
        &[1, 1, 1],
    )?;
    if let Some(best) = after {
        kb = tachyon_mlx::depends(&[&kb], &[best])?.remove(0);
    }
    let kt = reshape(&kb, &[b, 1, width, d])?
        .astype(DType::F32)?
        .transpose(&[0, 1, 3, 2])?;
    q.matmul(&kt)?
        .maximum_scalar(0.0)?
        .sum(&[1], false)?
        .divide_scalar(denom)
}

/// One step of the chunked top k: the `k` best of the previous picks
/// (`best`, `ids`) followed by `scores` `[B, S, W]` of blocks `cols`, as
/// `argpartition(-scores)[..k]` orders them.
fn top_step(
    scores: &MlxArray,
    cols: &MlxArray,
    best: Option<&MlxArray>,
    ids: Option<&MlxArray>,
    k: usize,
) -> R<(MlxArray, MlxArray)> {
    let cols = cols.broadcast_to(&scores.shape())?;
    let (scores, cols) = match (best, ids) {
        (Some(best), Some(ids)) => (
            tachyon_mlx::concatenate(&[best, scores], -1)?,
            tachyon_mlx::concatenate(&[ids, &cols], -1)?,
        ),
        _ => (scores.try_clone()?, cols),
    };
    let shape = scores.shape();
    let top = scores.negative()?.argpartition(k as i32 - 1, -1)?.slice(
        &[0, 0, 0],
        &[shape[0] as i32, shape[1] as i32, k as i32],
        &[1, 1, 1],
    )?;
    Ok((
        scores.take_along_axis(&top, -1)?,
        cols.take_along_axis(&top, -1)?,
    ))
}

/// The picked blocks `ids` (scores `best`), then each query's own partial
/// block `n_complete_col` `[B, S, 1]`: its positions up to the query.
#[allow(clippy::too_many_arguments)]
fn finish_selection(
    ids: &MlxArray,
    best: &MlxArray,
    n_complete_col: &MlxArray,
    b: usize,
    s: usize,
    k: usize,
    r: usize,
    kv_len: usize,
) -> R<Selection> {
    let ids = tachyon_mlx::concatenate(&[ids, n_complete_col], -1)?;
    let tok = reshape(&ids, &[b, s, k + 1, 1])?
        .multiply_scalar(r as f32)?
        .add(&MlxArray::arange(0.0, r as f64, 1.0, DType::I32)?)?;
    let tok = reshape(&tok, &[b, s, (k + 1) * r])?;
    let picked = tachyon_mlx::concatenate(
        &[
            &best.greater_scalar(f32::NEG_INFINITY)?,
            &MlxArray::full_bool(&[b, s, 1], true)?,
        ],
        -1,
    )?;
    let last = MlxArray::arange((kv_len - s) as f64, kv_len as f64, 1.0, DType::I32)?
        .reshape(&[s as i64, 1])?;
    let valid = picked
        .repeat(r as i32, -1)?
        .logical_and(&tok.less_equal(&last)?)?;
    // The own block can run past the buffer: those positions are masked.
    let tok = tok.minimum_scalar((kv_len - 1) as f32)?;
    Ok(Selection { tok, valid })
}

// ---------------------------------------------------------------------------
// Decode-step selection kernel (qsa_select.metal)
// ---------------------------------------------------------------------------

const SELECT_SOURCE: &str = include_str!("qsa_select.metal");
const SELECT_LIBRARY: &str = "tachyon_qsa_select";
/// Threads of the kernel's one threadgroup per batch row.
const SELECT_THREADS: usize = 1024;
/// Scores one thread holds; the kernel exists for the powers of two up to it.
const SELECT_MAX_PER_THREAD: usize = 64;
/// `QSA_CAP`: the most picks the kernel takes.
const SELECT_MAX_PICKS: usize = 1024;

#[cfg(test)]
thread_local! {
    /// Tests run both paths in one process.
    pub(crate) static FUSED_SELECT: std::cell::Cell<Option<bool>> =
        const { std::cell::Cell::new(None) };
}

/// `TACHYON_QSA_FUSED_SELECT` (default on): the decode step picks its
/// blocks with `tachyon_qsa_decode_select` instead of the argpartition
/// chain; `0` keeps the chain for A/B. Both give the same bits.
pub(crate) fn fused_select_enabled() -> bool {
    #[cfg(test)]
    if let Some(on) = FUSED_SELECT.with(|c| c.get()) {
        return on && tachyon_mlx::metal_available();
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("TACHYON_QSA_FUSED_SELECT").map_or(true, |v| v != "0")
            && tachyon_mlx::metal_available()
    })
}

/// Whether the kernel takes `n` block scores and `k` picks; past that the
/// decode step keeps the chain.
pub(crate) fn decode_select_supports(n: usize, k: usize) -> bool {
    tachyon_mlx::metal_available()
        && (1..=SELECT_MAX_PICKS).contains(&k)
        && k <= n
        && n <= SELECT_THREADS * SELECT_MAX_PER_THREAD
}

thread_local! {
    static SELECT_KERNELS: RefCell<HashMap<usize, FusedKernel>> = RefCell::new(HashMap::new());
}

fn with_select_kernel<T>(per_thread: usize, f: impl FnOnce(&FusedKernel) -> R<T>) -> R<T> {
    SELECT_KERNELS.with(|cell| {
        let mut map = cell.borrow_mut();
        if !map.contains_key(&per_thread) {
            let kernel = tachyon_mlx::fused_kernel(
                SELECT_LIBRARY,
                SELECT_SOURCE,
                &format!("tachyon_qsa_decode_select_{per_thread}"),
                MathMode::Safe,
            )?;
            map.insert(per_thread, kernel);
        }
        f(map.get(&per_thread).expect("kernel inserted"))
    })
}

const SCORES_SOURCE: &str = include_str!("qsa_scores.metal");
const SCORES_LIBRARY: &str = "tachyon_qsa_scores";
const SCORES_SGS: usize = 4;

thread_local! {
    static SCORES_KERNEL: RefCell<Option<FusedKernel>> = const { RefCell::new(None) };
}

/// `TACHYON_QSA_FUSED_SCORES` (default on): the decode step scores the block
/// keys with one kernel (`qsa_scores.metal`) instead of the cast, matmul and
/// three elementwise ops; `0` keeps the chain. Both give the same bits.
pub(crate) fn fused_scores_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("TACHYON_QSA_FUSED_SCORES").map_or(true, |v| v != "0")
            && tachyon_mlx::metal_available()
    }) && !probe(PROBE_NO_FUSED_SCORES)
}

/// [`block_scores`] for a one-position fp32 `q` `[B, 4, 1, 128]` over all of
/// bf16 `block_keys` `[B, n, 128]`: `[B, 1, n]`. `None` for other shapes.
fn fused_scores(
    q: &MlxArray,
    block_keys: &MlxArray,
    b: usize,
    n: usize,
    d: usize,
    denom: f32,
) -> R<Option<MlxArray>> {
    let qs = q.shape();
    if d != 128
        || qs != [b, 4, 1, d]
        || block_keys.shape() != [b, n, d]
        || dtype_of(block_keys)? != DType::BF16
        || dtype_of(q)? != DType::F32
        || n == 0
    {
        return Ok(None);
    }
    let q = q.contiguous()?;
    let keys = block_keys.contiguous()?;
    let params: Vec<u8> = n
        .to_le_bytes()
        .iter()
        .take(4)
        .copied()
        .chain(denom.to_le_bytes())
        .collect();
    let groups = n.div_ceil(SCORES_SGS * 8);
    let out = SCORES_KERNEL.with(|cell| -> R<Vec<MlxArray>> {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            *slot = Some(tachyon_mlx::fused_kernel(
                SCORES_LIBRARY,
                SCORES_SOURCE,
                "tachyon_qsa_scores",
                MathMode::Safe,
            )?);
        }
        slot.as_ref().expect("compiled").launch_stack(
            [&q, &keys],
            [MetalOutput {
                shape: vec![b, 1, n],
                dtype: DType::F32,
            }],
            &params,
            [(groups * SCORES_SGS * 32) as u32, b as u32, 1],
            [(SCORES_SGS * 32) as u32, 1, 1],
        )
    })?;
    Ok(out.into_iter().next())
}

/// The selection of one decode position from its block `scores` `[B, 1, n]`
/// (as [`block_scores`] gives them, every block complete): the bits of
/// [`top_step`] plus [`finish_selection`] in one dispatch, and one more for
/// the bool mask. `kv_len` is the cache length with the query.
pub(crate) fn decode_selection(
    scores: &MlxArray,
    b: usize,
    n: usize,
    k: usize,
    r: usize,
    kv_len: usize,
) -> R<Selection> {
    if !decode_select_supports(n, k) || scores.shape() != [b, 1, n] || kv_len / r != n {
        return Err(Error::Mlx(format!(
            "QSA decode select: no kernel for scores {:?}, k {k}, r {r}, kv_len {kv_len}",
            scores.shape()
        )));
    }
    let per_thread = n.div_ceil(SELECT_THREADS).next_power_of_two();
    let picks = (k + 1) * r;
    let params: Vec<u8> = [n, k, r, kv_len]
        .iter()
        .flat_map(|&v| (v as u32).to_le_bytes())
        .collect();
    let out = with_select_kernel(per_thread, |kernel| {
        kernel.launch_stack(
            [scores],
            [
                MetalOutput {
                    shape: vec![b, 1, picks],
                    dtype: DType::I32,
                },
                MetalOutput {
                    shape: vec![b, 1, picks],
                    dtype: DType::I32,
                },
            ],
            &params,
            [SELECT_THREADS as u32, b as u32, 1],
            [SELECT_THREADS as u32, 1, 1],
        )
    })?;
    let [tok, valid]: [MlxArray; 2] = out
        .try_into()
        .map_err(|_| Error::Mlx("QSA decode select: expected two outputs".into()))?;
    // Fused kernels write no bool arrays.
    let valid = valid.not_equal_scalar(0.0)?;
    Ok(Selection { tok, valid })
}

/// `_key_mask`: the selection as a dense bool mask `[B, 1, S, kv_len]`.
pub(crate) fn key_mask(sel: &Selection, kv_len: usize) -> R<MlxArray> {
    let shape = sel.tok.shape();
    let (b, s) = (shape[0], shape[1]);
    // The other positions go to a dropped column.
    let tok = tachyon_mlx::where_scalar(&sel.valid, &sel.tok, kv_len as f32)?;
    let keep = MlxArray::zeros_bool(&[b, s, kv_len + 1])?;
    let keep = keep.put_along_axis(&tok, &MlxArray::full_bool(&[], true)?, -1)?;
    reshape(&keep, &[b, 1, s, kv_len + 1])?.slice(
        &[0, 0, 0, 0],
        &[b as i32, 1, s as i32, kv_len as i32],
        &[1, 1, 1, 1],
    )
}

/// `_sparse_attention` for one decode position (`S == 1`): gather the picked
/// rows of every kv head, then SDPA over the picks.
pub(crate) fn sparse_decode(
    q: &MlxArray,
    keys: &MlxArray,
    values: &MlxArray,
    sel: &Selection,
    scale: f32,
) -> R<MlxArray> {
    sparse_decode_with(q, keys, values, sel, scale, row_gather_enabled())
}

/// [`sparse_decode`] with the row gather kernel on or off.
pub(crate) fn sparse_decode_with(
    q: &MlxArray,
    keys: &MlxArray,
    values: &MlxArray,
    sel: &Selection,
    scale: f32,
    row_gather: bool,
) -> R<MlxArray> {
    let ks = keys.shape();
    let b = ks[0];
    let picks = sel.tok.shape()[2];
    let own = sel
        .tok
        .slice(&[0, 0, 0], &[b as i32, 1, picks as i32], &[1, 1, 1])?;
    let mut gathered = if row_gather {
        gather_rows(keys, values, &own)?
    } else {
        None
    };
    if probe(PROBE_DUP_GATHER) {
        for _ in 0..dups() {
            if let Some((k1, v1)) = &gathered {
                let own2 = tachyon_mlx::depends(&[&own], &[k1, v1])?.remove(0);
                gathered = gather_rows(keys, values, &own2)?;
            }
        }
    }
    let (k, v) = match gathered {
        Some(kv) => kv,
        None => {
            // `keys`/`values` are views into the cache's preallocated buffers;
            // a gather along the token axis reads them in place, where
            // flattening the view to rows would copy all of it every step.
            // `tok` is clamped to `< kv_len`.
            let own = own.reshape(&[b as i64, 1, picks as i64, 1])?;
            (
                keys.take_along_axis(&own, 2)?,
                values.take_along_axis(&own, 2)?,
            )
        }
    };
    let mask = reshape(&sel.valid, &[b, 1, 1, picks])?;
    let mut out = q.scaled_dot_product_attention(&k, &v, scale, Some(&mask), "")?;
    if probe(PROBE_DUP_SDPA) {
        for _ in 0..dups() {
            let q2 = tachyon_mlx::depends(&[q], &[&out])?.remove(0);
            out = q2.scaled_dot_product_attention(&k, &v, scale, Some(&mask), "")?;
        }
    }
    Ok(out)
}

/// Body of the row gather: the `GATHER_LANES` threads `(lane, pick, b * H + h)`
/// copy row `tok[b, 0, pick]` of head `h` from `keys` and `values`
/// (`[B, H, T, D]`) into `[B, H, picks, D]`, lane `i` taking elements
/// `i, i + lanes, ..`. The inputs are read through their strides: the cache
/// hands attention views of buffers with capacity past `T`, and making them
/// row contiguous would copy the whole cache every step. A pick outside
/// `[0, T)` (the selection clamps them) is clamped instead of read out of
/// bounds.
const GATHER_SOURCE: &str = r#"
    uint lane = thread_position_in_grid.x;
    uint p = thread_position_in_grid.y;
    uint bh = thread_position_in_grid.z;
    uint heads = keys_shape[1];
    int len = keys_shape[2];
    uint picks = tok_shape[2];
    uint b = bh / heads;
    uint h = bh - b * heads;
    int64_t t = clamp(int(tok[b * tok_strides[0] + p * tok_strides[2]]), 0, len - 1);
    const device T* kr = keys + b * keys_strides[0] + h * keys_strides[1] + t * keys_strides[2];
    const device T* vr = values + b * values_strides[0] + h * values_strides[1]
        + t * values_strides[2];
    int64_t kd = keys_strides[3];
    int64_t vd = values_strides[3];
    size_t o = (size_t(bh) * picks + p) * DIM;
    device T* ko = k_out + o;
    device T* vo = v_out + o;
    if (kd == 1 && vd == 1) {
        #pragma clang loop unroll(full)
        for (uint d = lane; d < DIM; d += LANES) {
            ko[d] = kr[d];
            vo[d] = vr[d];
        }
    } else {
        for (uint d = lane; d < DIM; d += LANES) {
            ko[d] = kr[d * kd];
            vo[d] = vr[d * vd];
        }
    }
"#;

/// Threads per row of the row gather and rows per threadgroup. 64 lanes
/// (4 elements each of a 256-wide row) measured about 5 us per layer faster
/// than 32 and level with 128 (`qsa_sparse_decode_gather_bench`).
const GATHER_LANES: usize = 64;
const GATHER_ROWS: usize = 4;
/// Metal's limit on threadgroups along the y and z axes of a grid.
const GRID_MAX_GROUPS: usize = 65_535;

thread_local! {
    static GATHER_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
}

/// `TACHYON_QSA_ROW_GATHER` (default on): the decode step gathers the picked
/// key and value rows with one kernel over the cache views instead of two
/// `take_along_axis`; `0` keeps the latter. Both give the same bits.
pub(crate) fn row_gather_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("TACHYON_QSA_ROW_GATHER").map_or(true, |v| v != "0")
            && tachyon_mlx::metal_available()
    })
}

/// The picked rows `tok` (`[B, 1, picks]`, int32) of `keys` and `values`
/// (`[B, H, T, D]`, any strides) as two row-contiguous `[B, H, picks, D]`
/// arrays: a copy of the same elements `take_along_axis` reads. `None` when
/// the kernel does not take the inputs.
pub(crate) fn gather_rows(
    keys: &MlxArray,
    values: &MlxArray,
    tok: &MlxArray,
) -> R<Option<(MlxArray, MlxArray)>> {
    let (ks, ts) = (keys.shape(), tok.shape());
    let dtype = dtype_of(keys)?;
    if !tachyon_mlx::metal_available()
        || ks.len() != 4
        || values.shape() != ks
        || dtype_of(values)? != dtype
        || !matches!(dtype, DType::BF16 | DType::F16 | DType::F32)
        || ts.len() != 3
        || ts[0] != ks[0]
        || ts[1] != 1
        || tok.dtype() != "int32"
        || ks.iter().chain(&ts).any(|&n| n == 0)
        || ts[2].div_ceil(GATHER_ROWS) > GRID_MAX_GROUPS
        || ks[0] * ks[1] > GRID_MAX_GROUPS
    {
        return Ok(None);
    }
    let (b, heads, dim, picks) = (ks[0], ks[1], ks[3], ts[2]);
    let out = GATHER_KERNEL.with(|cell| -> R<Vec<MlxArray>> {
        let mut slot = cell.borrow_mut();
        if slot.is_none() {
            let options = MetalKernelOptions {
                ensure_row_contiguous: false,
                ..MetalKernelOptions::default()
            };
            *slot = Some(tachyon_mlx::metal_kernel(
                "tachyon_qsa_gather_rows",
                &["keys", "values", "tok"],
                &["k_out", "v_out"],
                GATHER_SOURCE,
                &options,
            )?);
        }
        let shape = vec![b, heads, picks, dim];
        let out = |_| MetalOutput {
            shape: shape.clone(),
            dtype,
        };
        Ok(slot.as_ref().expect("kernel compiled").apply(
            &[keys, values, tok],
            &[out(0), out(1)],
            [GATHER_LANES as i32, picks as i32, (b * heads) as i32],
            [GATHER_LANES as i32, GATHER_ROWS.min(picks) as i32, 1],
            &[
                ("T", TemplateArg::DType(dtype)),
                ("DIM", TemplateArg::Int(dim as i32)),
                ("LANES", TemplateArg::Int(GATHER_LANES as i32)),
            ],
            None,
            false,
        )?)
    })?;
    let mut out = out.into_iter();
    match (out.next(), out.next()) {
        (Some(k), Some(v)) => Ok(Some((k, v))),
        _ => Err(Error::Mlx("QSA: the row gather returned no outputs".into())),
    }
}

/// `Attention._sparse_attention` plus the masked fallback of
/// `Attention.__call__` once the indexer selects: `q` `[B, H, S, D]`, `keys`
/// and `values` `[B, kv_heads, kv_len, D]`. Returns `[B, H, S, D]`.
pub(crate) fn attend(
    q: &MlxArray,
    keys: &MlxArray,
    values: &MlxArray,
    sel: &Selection,
    scale: f32,
) -> R<MlxArray> {
    let qs = q.shape();
    let (b, heads, s, dim) = (qs[0], qs[1], qs[2], qs[3]);
    let ks = keys.shape();
    let (kv_heads, kv_len) = (ks[1], ks[2]);
    if s == 1 {
        return sparse_decode(q, keys, values, sel, scale);
    }
    if b == 1 {
        let dt = [dtype_of(q)?, dtype_of(keys)?, dtype_of(values)?];
        if supports(heads, dim, &dt, kv_heads) {
            // The kernel skips -1.
            let idx = tachyon_mlx::where_scalar(&sel.valid, &sel.tok, -1.0)?;
            let picks = idx.shape()[2];
            let idx = reshape(&idx, &[s, picks])?;
            let out = indexed_attention(
                &reshape(q, &[heads, s, dim])?,
                &reshape(keys, &[kv_heads, kv_len, dim])?,
                &reshape(values, &[kv_heads, kv_len, ks[3]])?,
                &idx,
                scale,
            )?;
            if let Some(out) = out {
                return reshape(&out, &[1, heads, s, dim]);
            }
            return Err(Error::Mlx(
                "QSA: the sparse prefill kernel refused supported inputs; the gather \
                 fallback is not ported"
                    .into(),
            ));
        }
        if kv_len >= SPARSE_PREFILL_MIN_CONTEXT {
            return Err(Error::Mlx(format!(
                "QSA: no sparse prefill kernel for these inputs at {kv_len} keys; the \
                 gather fallback is not ported"
            )));
        }
    }
    // The selection is causal and has no padding: it replaces the mask.
    let mask = key_mask(sel, kv_len)?;
    q.scaled_dot_product_attention(keys, values, scale, Some(&mask), "")
}

// ---------------------------------------------------------------------------
// indexed_attention (mlx_lm/kernels/sparse_attention.py)
// ---------------------------------------------------------------------------

const HEADER: &str = include_str!("sparse_attention/header.metal");
const TENSOR_OPS_HEADER: &str = include_str!("sparse_attention/tensor_ops.metal");
const SIMDGROUP_MATRIX_HEADER: &str = include_str!("sparse_attention/simdgroup_matrix.metal");
const SOURCE: &str = include_str!("sparse_attention/source.metal");

/// `Variant`: the matrix fragments and the tuned unroll counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variant {
    pub name: &'static str,
    header: &'static str,
    /// Q.K^T dims per step; the rope width must be a multiple.
    step: usize,
    qk_unroll: u32,
    pv_unroll: u32,
}

pub const TENSOR_OPS: Variant = Variant {
    name: "tensor_ops",
    header: TENSOR_OPS_HEADER,
    step: 16,
    qk_unroll: 4,
    pv_unroll: 2,
};

pub const SIMDGROUP_MATRIX: Variant = Variant {
    name: "simdgroup_matrix",
    header: SIMDGROUP_MATRIX_HEADER,
    step: 8,
    qk_unroll: 2,
    pv_unroll: 1,
};

/// `_gpu_generation`: 17 for `applegpu_g17d`, 0 without a Metal GPU.
fn gpu_generation(arch: &str) -> u32 {
    let Some(rest) = arch
        .find("applegpu_g")
        .map(|i| &arch[i + "applegpu_g".len()..])
    else {
        return 0;
    };
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().unwrap_or(0)
}

/// `_macos_version`: `platform.mac_ver()[0]` as numbers, `[0]` elsewhere.
fn macos_version() -> &'static [u32] {
    static VERSION: OnceLock<Vec<u32>> = OnceLock::new();
    VERSION.get_or_init(|| {
        let plist = std::fs::read_to_string("/System/Library/CoreServices/SystemVersion.plist")
            .unwrap_or_default();
        let version = plist
            .split("<key>ProductVersion</key>")
            .nth(1)
            .and_then(|rest| rest.split("<string>").nth(1))
            .and_then(|rest| rest.split("</string>").next())
            .unwrap_or("");
        let parts: Vec<u32> = version
            .split('.')
            .map_while(|p| p.trim().parse().ok())
            .collect();
        if parts.is_empty() { vec![0] } else { parts }
    })
}

/// `is_available(variant)`.
fn is_available(variant: &Variant) -> bool {
    if !tachyon_mlx::metal_available() {
        return false;
    }
    if variant.name == TENSOR_OPS.name {
        let arch = tachyon_mlx::gpu_architecture();
        let min_gen = if arch.ends_with('p') { 18 } else { 17 };
        return gpu_generation(&arch) >= min_gen && macos_version() >= &[26, 2][..];
    }
    true
}

/// `default_variant()`: the variant `indexed_attention` uses on this device.
pub fn default_variant() -> Option<Variant> {
    static VARIANT: OnceLock<Option<Variant>> = OnceLock::new();
    *VARIANT.get_or_init(|| {
        [TENSOR_OPS, SIMDGROUP_MATRIX]
            .into_iter()
            .find(is_available)
    })
}

/// `_simdgroups(dim)`.
fn simdgroups(dim: usize) -> Option<usize> {
    [8usize, 4, 2].into_iter().find(|wn| dim % (32 * wn) == 0)
}

/// `_group(heads, kv_heads)` for `k` `[kv_heads, N, d]`.
fn group(heads: usize, kv_heads: usize) -> Option<usize> {
    if kv_heads == 0 || heads % kv_heads != 0 {
        return None;
    }
    let group = (heads / kv_heads).min(16);
    (heads > 0 && heads % (kv_heads * group) == 0).then_some(group)
}

/// `supports(heads, dim, *dtypes, kv_heads=kv_heads)` (no rope part).
pub fn supports(heads: usize, dim: usize, dtypes: &[DType], kv_heads: usize) -> bool {
    let Some(_) = default_variant() else {
        return false;
    };
    let same = |d: DType| dtypes.iter().all(|&x| x == d);
    (same(DType::BF16) || same(DType::F16))
        && group(heads, kv_heads).is_some()
        && simdgroups(dim).is_some()
}

thread_local! {
    static KERNELS: RefCell<HashMap<&'static str, MetalKernel>> = RefCell::new(HashMap::new());
}

/// `_kernel(variant, separate_values=True)`.
fn with_kernel<T>(variant: &Variant, f: impl FnOnce(&MetalKernel) -> R<T>) -> R<T> {
    KERNELS.with(|cell| {
        let mut map = cell.borrow_mut();
        if !map.contains_key(variant.name) {
            let pragma = |n: u32| format!("_Pragma(\"clang loop unroll_count({n})\")");
            let source = SOURCE
                .replace("QK_UNROLL", &pragma(variant.qk_unroll))
                .replace("PV_UNROLL", &pragma(variant.pv_unroll));
            let options = MetalKernelOptions {
                header: format!("{HEADER}{}", variant.header),
                ..MetalKernelOptions::default()
            };
            let name = format!(
                "sparse_gqa_{}_u{}_{}",
                variant.name, variant.qk_unroll, variant.pv_unroll
            );
            let kernel = tachyon_mlx::metal_kernel(
                &name,
                &["q", "q_pe", "kv", "k_pe", "v", "idx", "scale"],
                &["out"],
                &source,
                &options,
            )?;
            map.insert(variant.name, kernel);
        }
        f(map.get(variant.name).expect("kernel inserted"))
    })
}

/// `indexed_attention(q, k, v, indices, scale)` for the GQA layout: `q`
/// `[heads, L, d]`, `k` and `v` `[kv_heads, N, d]`, `indices` `[L, topk]`
/// (entries outside `[0, N)` are skipped). `None` when unsupported.
pub fn indexed_attention(
    q: &MlxArray,
    k: &MlxArray,
    v: &MlxArray,
    indices: &MlxArray,
    scale: f32,
) -> R<Option<MlxArray>> {
    let Some(variant) = default_variant() else {
        return Ok(None);
    };
    let (qs, ks, is) = (q.shape(), k.shape(), indices.shape());
    if qs.len() != 3 || ks.len() != 3 {
        return Ok(None);
    }
    let (heads, l, dim) = (qs[0], qs[1], qs[2]);
    let kv_heads = ks[0];
    let dtype = dtype_of(q)?;
    let dtypes = [dtype, dtype_of(k)?, dtype_of(v)?];
    if !supports(heads, dim, &dtypes, kv_heads) {
        return Ok(None);
    }
    if qs.iter().chain(&ks).any(|&n| n == 0)
        || ks[2] != dim
        || v.shape() != ks
        || is.len() != 2
        || is[0] != l
        || is[1] == 0
    {
        return Ok(None);
    }
    let group = group(heads, kv_heads).expect("supported");
    let wn = simdgroups(dim).expect("supported");
    // The kernel does not read the unused inputs. A one-element input becomes
    // a scalar in the kernel: use 64.
    let unused = MlxArray::zeros(&[64], dtype)?;
    let k = k.reshape(&[-1, dim as i64])?;
    let v = v.reshape(&[-1, dim as i64])?;
    let mut indices = indices.astype(DType::I32)?;
    let block = 32 * wn;
    if is[1] % block != 0 {
        let pad = block - is[1] % block;
        indices = tachyon_mlx::concatenate(
            &[&indices, &MlxArray::full(&[l, pad], -1.0, DType::I32)?],
            -1,
        )?;
    }
    let topk = indices.shape()[1];
    let scale = MlxArray::from_f32(&[1], &[scale])?;
    let out = with_kernel(&variant, |kernel| {
        kernel.apply(
            &[q, &unused, &k, &unused, &v, &indices, &scale],
            &[MetalOutput {
                shape: vec![heads, l, dim],
                dtype,
            }],
            [(32 * wn) as i32, (l * (heads / group)) as i32, 1],
            [(32 * wn) as i32, 1, 1],
            &[
                ("T", TemplateArg::DType(dtype)),
                ("R", TemplateArg::Int(dim as i32)),
                ("RP", TemplateArg::Int(0)),
                ("TOPK", TemplateArg::Int(topk as i32)),
                ("WN", TemplateArg::Int(wn as i32)),
                ("G", TemplateArg::Int(group as i32)),
                ("KVH", TemplateArg::Int(kv_heads as i32)),
                ("SEPV", TemplateArg::Bool(true)),
            ],
            None,
            false,
        )
    })?;
    Ok(out.into_iter().next())
}

#[cfg(test)]
#[path = "qsa_tests.rs"]
pub(crate) mod tests;
