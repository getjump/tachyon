//! K-position verification on the op-by-op path, for backends without the
//! fused Metal kernels (MLX on CUDA or CPU), with an exact rollback.
//!
//! [`Model::verify_rows`] runs the K positions as one `[1, K]` forward and
//! records, per layer, what the recurrent states need to be rebuilt after any
//! accepted prefix: the GDN recurrence inputs `(q, k, v, g, beta)` and the
//! state before the block, the concatenated conv inputs, and the PLE n-gram
//! history. [`Model::rollback`] then restores the cache after the first `keep`
//! positions: attention keys/values are truncated, conv states are a slice of
//! the recorded conv input, and the GDN state is the recurrence replayed over
//! the accepted rows from the recorded state (the same kernel the forward
//! used, so the bits are those of the K-row forward). Nothing is snapshotted
//! per position; a replay costs one recurrence launch per linear layer, and
//! runs only when a draft was rejected.
//!
//! `TACHYON_VERIFY_EXACT` (default on) makes the K-row forward compute the
//! per-position pieces whose batched kernel differs from the one-row decode
//! step one row at a time: attention as a one-row query over its own key
//! prefix (the decode step's kernel, not the causal-mask kernel) and the MoE
//! router as K one-row products. Every other op keeps its batched kernel; the
//! exactness of the whole step against plain decode is measured, not assumed.

use std::cell::{Cell, RefCell};

use tachyon_core::Error;
use tachyon_mlx::MlxArray;

use super::cache::{Cache, IndexerCache, KV_BLOCK, KvCache};
use super::layers::Mixer;
use super::model::Model;
use super::ops::tile_last;
use super::weights::i32_array;

type R<T> = Result<T, Error>;

/// What one GDN layer's K-row forward needs for a rollback.
pub(crate) struct GdnTape {
    /// `concat(conv_state, mixed)`, `[1, taps - 1 + K, conv_dim]`.
    pub conv_input: MlxArray,
    pub taps: usize,
    pub q: MlxArray,
    pub k: MlxArray,
    pub v: MlxArray,
    pub g: MlxArray,
    pub beta: MlxArray,
    /// The recurrent state before the block.
    pub state: MlxArray,
    pub n_k: usize,
    pub n_v: usize,
    pub dk: usize,
    pub dv: usize,
    /// Whether the forward used the recurrence kernel (else the eager ops).
    pub kernel: bool,
    /// Whether the forward used the WY substitute (no rollback then).
    pub wy: bool,
}

/// What one PLE layer's K-row forward needs for a rollback.
#[derive(Default)]
pub(crate) struct PleTape {
    /// The n-gram history the block started from (EOS-filled when empty).
    pub history: Option<Vec<u32>>,
    /// `concat(conv_state, conv_in)`, `[1, state_len + K, hc * d]`.
    pub full: Option<MlxArray>,
    pub state_len: usize,
    pub keep: usize,
}

/// What one full-attention layer's K-row forward needs to rebuild its QSA
/// indexer cache (keys and values only need a truncation).
pub(crate) struct AttnTape {
    /// The indexer cache before the block.
    pub before: IndexerCache,
    /// The layer input, `[1, K, hidden]`.
    pub x: MlxArray,
}

struct LayerTape {
    attn: Option<AttnTape>,
    gdn: Option<GdnTape>,
    ple: Option<PleTape>,
}

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static EXACT: Cell<bool> = const { Cell::new(false) };
    static GDN: RefCell<Option<GdnTape>> = const { RefCell::new(None) };
    static ATTN: RefCell<Option<AttnTape>> = const { RefCell::new(None) };
    static PLE: RefCell<Option<PleTape>> = const { RefCell::new(None) };
}

/// Whether a K-row verification is recording on this thread.
pub(crate) fn recording() -> bool {
    ACTIVE.with(Cell::get)
}

/// Whether the per-row exact pieces are on for the forward being recorded.
pub(crate) fn exact_rows() -> bool {
    recording() && EXACT.with(Cell::get)
}

pub(crate) fn put_attn(tape: AttnTape) {
    ATTN.with(|t| *t.borrow_mut() = Some(tape));
}

pub(crate) fn put_gdn(tape: GdnTape) {
    GDN.with(|t| *t.borrow_mut() = Some(tape));
}

/// Fill the PLE tape in two steps: the history first, the conv input later.
pub(crate) fn with_ple(f: impl FnOnce(&mut PleTape)) {
    PLE.with(|t| f(t.borrow_mut().get_or_insert_with(PleTape::default)));
}

/// `TACHYON_ROWS_PAD=P` (0 = off): batch-invariant rows. Quantized products
/// of up to 16 rows run padded to at least `P` rows and the hyper-connection
/// mix on per-position matrix tiles, in decode and verification alike
/// ([`super::invariant`]).
pub fn rows_pad() -> usize {
    static PAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *PAD.get_or_init(|| {
        std::env::var("TACHYON_ROWS_PAD")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    })
}

/// `TACHYON_VERIFY_EXACT=0` keeps every batched kernel in the K-row forward.
pub fn verify_exact() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TACHYON_VERIFY_EXACT").map_or(true, |v| v != "0"))
}

/// Ends the recording on every exit path.
struct Recording;

impl Recording {
    fn start(exact: bool) -> Self {
        GDN.with(|t| t.borrow_mut().take());
        PLE.with(|t| t.borrow_mut().take());
        ATTN.with(|t| t.borrow_mut().take());
        EXACT.with(|e| e.set(exact));
        ACTIVE.with(|a| a.set(true));
        Recording
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        ACTIVE.with(|a| a.set(false));
        EXACT.with(|e| e.set(false));
        GDN.with(|t| t.borrow_mut().take());
        PLE.with(|t| t.borrow_mut().take());
        ATTN.with(|t| t.borrow_mut().take());
    }
}

/// The K-row verification: logits and streams of every position, and the
/// record [`Model::rollback`] needs.
pub struct RowsVerified {
    /// `[1, K, vocab]`.
    pub logits: MlxArray,
    /// The streams before the final mixer, `[1, K, hc * d]`.
    pub hidden: MlxArray,
    offset: usize,
    ids: Vec<u32>,
    layers: Vec<LayerTape>,
    /// Marks registered on each layer's KV cache at the intermediate verified
    /// positions, so an int8 block that fills during the forward keeps its
    /// plain bf16 rows while a rollback can return into it.
    _marks: Vec<Vec<KvCache>>,
}

impl RowsVerified {
    /// Number of verified positions.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// The cache length before the verification.
    pub fn offset(&self) -> usize {
        self.offset
    }
}

fn rows(a: &MlxArray, n: usize) -> R<MlxArray> {
    let shape = a.shape();
    let start = vec![0i32; shape.len()];
    let mut stop: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
    stop[1] = n as i32;
    a.slice(&start, &stop, &vec![1; shape.len()])
}

fn window(a: &MlxArray, from: usize, len: usize) -> R<MlxArray> {
    let shape = a.shape();
    let mut start = vec![0i32; shape.len()];
    let mut stop: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
    start[1] = from as i32;
    stop[1] = (from + len) as i32;
    a.slice(&start, &stop, &vec![1; shape.len()])?.contiguous()
}

impl Model {
    /// Run `ids` as consecutive positions after `cache` in one `[1, K]`
    /// forward on the op-by-op path. The cache ends after all K positions;
    /// [`Self::rollback`] shortens it to any accepted prefix.
    pub fn verify_rows(&self, cache: &mut Cache, ids: &[u32]) -> R<RowsVerified> {
        let s = ids.len();
        if s == 0 {
            return Err(Error::InvalidConfig("nothing to verify".into()));
        }
        if cache.layers.len() != self.layers.len() {
            return Err(Error::InvalidConfig(
                "cache does not match the model".into(),
            ));
        }
        let offset = cache.len;
        let total = offset + s;
        self.check_length(total)?;
        let host: Vec<i32> = ids.iter().map(|&v| v as i32).collect();
        let h = self.embed.forward(&i32_array(&[1, s], &host)?)?;
        let mut h = tile_last(&h, 1, s, self.cfg.hidden, self.cfg.hc)?;
        let mut layers = Vec::with_capacity(self.layers.len());
        let mut marks: Vec<Vec<KvCache>> = Vec::with_capacity(self.layers.len());
        {
            let _recording = Recording::start(verify_exact());
            for (index, layer) in self.layers.iter().enumerate() {
                let mut layer_marks = Vec::new();
                if let Some(kv) = &cache.layers[index].kv {
                    for keep in 1..s {
                        let pos = offset + keep;
                        if pos > 0 && !pos.is_multiple_of(KV_BLOCK) {
                            layer_marks.push(kv.mark_at_live(pos, IndexerCache::default()));
                        }
                    }
                }
                marks.push(layer_marks);
                h = layer.forward_cached(&h, ids, 1, s, &mut cache.layers[index], offset)?;
                let gdn = GDN.with(|t| t.borrow_mut().take());
                let ple = PLE.with(|t| t.borrow_mut().take());
                let attn = ATTN.with(|t| t.borrow_mut().take());
                if let Some(g) = &gdn
                    && g.wy
                {
                    return Err(Error::InvalidConfig(
                        "K-row verification cannot roll back the WY substitute (wy_probe::set_wy)"
                            .into(),
                    ));
                }
                layers.push(LayerTape { attn, gdn, ple });
            }
        }
        cache.len = total;
        let mixed = self.mixer.forward(&h, 1, s)?.0;
        let logits = self.head(&mixed)?;
        Ok(RowsVerified {
            logits,
            hidden: h,
            offset,
            ids: ids.to_vec(),
            layers,
            _marks: marks,
        })
    }

    /// Shorten the cache [`Self::verify_rows`] left (or an earlier rollback
    /// of it) to the first `keep` verified positions.
    pub fn rollback(&self, cache: &mut Cache, verified: &RowsVerified, keep: usize) -> R<()> {
        let k = verified.ids.len();
        if keep == 0 || keep > k {
            return Err(Error::InvalidConfig(format!(
                "rollback keeps {keep} of {k} verified positions"
            )));
        }
        let held = cache.len.saturating_sub(verified.offset);
        if cache.len < verified.offset || held < keep || held > k {
            return Err(Error::InvalidConfig(format!(
                "rollback to {keep} needs a cache of this verification, it holds {held} of {k}"
            )));
        }
        if held == keep {
            return Ok(());
        }
        let len = verified.offset + keep;
        for ((lc, tape), layer) in cache
            .layers
            .iter_mut()
            .zip(&verified.layers)
            .zip(&self.layers)
        {
            if let Some(kv) = &mut lc.kv {
                kv.truncate(len)?;
                if let (Some(t), Mixer::Full(attn)) = (&tape.attn, &layer.mixer)
                    && let Some(indexer) = &attn.indexer
                {
                    let width = t.x.shape()[2] as i32;
                    let x =
                        t.x.slice(&[0, 0, 0], &[1, keep as i32, width], &[1, 1, 1])?;
                    let mut cache = t.before.try_clone()?;
                    indexer.select(&x, 1, keep, &mut cache, verified.offset)?;
                    kv.indexer = cache;
                }
            }
            if let Some(t) = &tape.gdn {
                let st = lc
                    .gdn
                    .as_mut()
                    .ok_or_else(|| Error::InvalidConfig("GDN tape on a non-GDN layer".into()))?;
                st.conv = Some(window(&t.conv_input, keep, t.taps - 1)?);
                let (q, kk, v, g, beta) = (
                    rows(&t.q, keep)?,
                    rows(&t.k, keep)?,
                    rows(&t.v, keep)?,
                    rows(&t.g, keep)?,
                    rows(&t.beta, keep)?,
                );
                let state = if t.kernel {
                    super::gdn::with_shared(|kernel| {
                        kernel.forward(
                            &q, &kk, &v, &g, &beta, &t.state, 1, keep, t.n_k, t.n_v, t.dk, t.dv,
                        )
                    })?
                    .1
                } else {
                    super::layers::gated_delta_ops(
                        &q,
                        &kk,
                        &v,
                        &g,
                        &beta,
                        1,
                        keep,
                        t.n_v,
                        t.dk,
                        t.dv,
                        t.state.try_clone()?,
                    )?
                    .1
                };
                st.recurrent = Some(state);
            }
            if let Some(t) = &tape.ple {
                let st = lc
                    .ple
                    .as_mut()
                    .ok_or_else(|| Error::InvalidConfig("PLE tape on a non-PLE layer".into()))?;
                if let Some(history) = &t.history {
                    let mut h = history.clone();
                    h.extend_from_slice(&verified.ids[..keep]);
                    h.drain(..h.len().saturating_sub(t.keep));
                    st.history = h;
                }
                if let Some(full) = &t.full {
                    st.conv = Some(window(full, keep, t.state_len)?);
                }
            }
        }
        cache.len = len;
        Ok(())
    }
}

fn max_abs(a: &MlxArray, b: &MlxArray) -> R<f32> {
    let d = a
        .astype(tachyon_core::DType::F32)?
        .subtract(&b.astype(tachyon_core::DType::F32)?)?
        .abs()?;
    Ok(d.to_vec_f32()?.into_iter().fold(0f32, f32::max))
}

impl Model {
    /// Debugging aid for the op path: per layer, the max |difference| of each
    /// row's streams between the K-row forward of `ids` (as
    /// [`Self::verify_rows`] runs it) and K one-row forwards, `[layer][row]`.
    /// Neither `cache` nor any state is changed.
    pub fn rows_divergence(&self, cache: &Cache, ids: &[u32]) -> R<Vec<Vec<f32>>> {
        let s = ids.len();
        let offset = cache.len;
        let embed = |ids: &[u32]| -> R<MlxArray> {
            let host: Vec<i32> = ids.iter().map(|&v| v as i32).collect();
            let h = self.embed.forward(&i32_array(&[1, ids.len()], &host)?)?;
            tile_last(&h, 1, ids.len(), self.cfg.hidden, self.cfg.hc)
        };
        let mut batched = Vec::with_capacity(self.layers.len());
        {
            let mut a = cache.try_clone()?;
            let mut h = embed(ids)?;
            let _recording = Recording::start(verify_exact());
            for (index, layer) in self.layers.iter().enumerate() {
                h = layer.forward_cached(&h, ids, 1, s, &mut a.layers[index], offset)?;
                batched.push(h.try_clone()?);
            }
        }
        let mut b = cache.try_clone()?;
        let mut out = vec![vec![0f32; s]; self.layers.len()];
        for (r, id) in ids.iter().enumerate() {
            let mut h = embed(std::slice::from_ref(id))?;
            for (index, layer) in self.layers.iter().enumerate() {
                h = layer.forward_cached(
                    &h,
                    std::slice::from_ref(id),
                    1,
                    1,
                    &mut b.layers[index],
                    offset + r,
                )?;
                out[index][r] = max_abs(&window(&batched[index], r, 1)?, &h)?;
            }
            b.len += 1;
        }
        Ok(out)
    }
}
