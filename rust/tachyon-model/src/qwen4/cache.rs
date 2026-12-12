//! Decode state for the Qwen4 graph, mirroring `mlx_lm.model.make_cache`.
//!
//! The reference allocates one entry per layer: a `CacheList(KVCache, KVCache)`
//! for full attention (the second element is the indexer's KV cache, unused
//! below the key budget) and an `ArraysCache` for the linear-attention layers
//! (conv state + recurrent state), with two more slots on a PLE layer (short
//! conv state + n-gram history).
//!
//! The indexer's cache ([`IndexerCache`]) rides in [`KvCache`]; while QSA is
//! on (`TACHYON_QSA`, see `super::qsa`) it is updated on every step, below the
//! key budget too, as the reference does.

use tachyon_core::config::LayerType;
use tachyon_core::{DType, Error};
use tachyon_mlx::MlxArray;

use super::config::Qwen4Config;

mod image;
pub use image::{CacheImage, DATA_ALIGN, pad_to_align};

pub type R<T> = Result<T, Error>;

/// Stands in an n-gram history for a token that is still on the device.
pub const LAZY_TOKEN: u32 = u32::MAX;

fn share(a: &Option<MlxArray>) -> R<Option<MlxArray>> {
    a.as_ref().map(MlxArray::try_clone).transpose()
}

/// Positions added to a [`KvCache`] buffer per growth, as `mlx_lm`'s
/// `KVCache.step`.
pub const KV_STEP: usize = 256;

/// Largest slack, in positions, a growth past the reserved capacity adds on
/// top of the new length (`len / 16`, capped here): ~20 KB per position over
/// all full-attention layers, so at most ~80 MB, against a whole-buffer copy
/// plus a transient 2x peak for every [`KV_STEP`] decode tokens.
pub const KV_GROW_MAX: usize = 4096;

/// Positions [`Cache::reserve`] callers add to the prompt length for decode
/// (~41 MB over all layers).
pub const KV_DECODE_HEADROOM: usize = 2048;

/// Capacity for a buffer that must hold `new_len` positions when `want` were
/// reserved: exactly `want` rounded to [`KV_STEP`] while it covers `new_len`,
/// else `new_len` plus bounded geometric slack.
fn grown_cap(new_len: usize, want: usize) -> usize {
    let reserved = want.div_ceil(KV_STEP) * KV_STEP;
    if new_len <= reserved {
        return reserved;
    }
    (new_len + (new_len / 16).min(KV_GROW_MAX)).div_ceil(KV_STEP) * KV_STEP
}

fn dtype_of(a: &MlxArray) -> Option<DType> {
    match a.dtype().as_str() {
        "bfloat16" => Some(DType::BF16),
        "float16" => Some(DType::F16),
        "float32" => Some(DType::F32),
        _ => None,
    }
}

/// `[.., ..offset, ..]` of a `[B, H, cap, D]` buffer; the buffer itself when
/// it is exactly full.
fn head(buf: &MlxArray, offset: usize) -> R<MlxArray> {
    let shape = buf.shape();
    if shape[2] == offset {
        return buf.try_clone();
    }
    buf.slice(
        &[0, 0, 0, 0],
        &[
            shape[0] as i32,
            shape[1] as i32,
            offset as i32,
            shape[3] as i32,
        ],
        &[1, 1, 1, 1],
    )
}

/// One tensor of the cache: `mlx_lm.KVCache`'s preallocated buffer. The buffer
/// is `[B, H, cap, D]` with `cap >= len`, grown in [`KV_STEP`]s and written by
/// `slice_update`. MLX donates the buffer to the update (an in-place write)
/// only when nothing else references it, so the buffer lives in the cache
/// alone: attention gets a view that must be dropped before the next append.
/// A snapshot of a buffer with slack is an exact-size copy ([`Self::snapshot`]),
/// so it neither pins the reserved capacity nor makes the next append copy.
/// The second field is the capacity reserved for the next growth
/// ([`KvCache::reserve`]); the first growth allocates it at once.
#[derive(Default)]
struct KvBuf(Option<MlxArray>, usize);

impl KvBuf {
    /// Append `x` (`[B, H, s, D]`) after `offset` valid positions and return
    /// the view over all `offset + s`.
    fn append(&mut self, x: &MlxArray, offset: usize) -> R<MlxArray> {
        if self.0.is_none() && offset > 0 {
            return Err(Error::InvalidConfig(
                "KV append to a rollback mark: roll a live cache back to it instead".into(),
            ));
        }
        let s = x.shape()[2];
        let new_len = offset + s;
        let cap = self.0.as_ref().map_or(0, |b| b.shape()[2]);
        if new_len <= cap {
            let buf = self.0.take().expect("capacity implies a buffer");
            let updated = buf.slice_update(x, 2, offset as i32)?;
            drop(buf);
            let view = head(&updated, new_len)?;
            self.0 = Some(updated);
            return Ok(view);
        }
        // Grow: one copy of the valid prefix, to the reserved capacity when
        // there is one, else with bounded geometric slack.
        let new_cap = grown_cap(new_len, self.1);
        let prev = match self.0.take() {
            Some(buf) => Some(head(&buf, offset)?),
            None => None,
        };
        let shape = x.shape();
        let slack = new_cap - new_len;
        let zeros = match dtype_of(x) {
            Some(dt) if slack > 0 => {
                Some(MlxArray::zeros(&[shape[0], shape[1], slack, shape[3]], dt)?)
            }
            _ => None,
        };
        let mut parts: Vec<&MlxArray> = Vec::with_capacity(3);
        parts.extend(prev.as_ref());
        parts.push(x);
        parts.extend(zeros.as_ref());
        let buf = if parts.len() == 1 {
            x.try_clone()?
        } else {
            tachyon_mlx::concatenate(&parts, 2)?
        };
        drop(prev);
        let view = head(&buf, new_len)?;
        self.0 = Some(buf);
        Ok(view)
    }

    fn view(&self, offset: usize) -> R<Option<MlxArray>> {
        self.0.as_ref().map(|b| head(b, offset)).transpose()
    }

    /// A second handle on the same buffer.
    fn try_clone(&self) -> R<Self> {
        Ok(Self(share(&self.0)?, 0))
    }

    /// `[:offset]` as an array of its own, and whether it is a lazy copy that
    /// still reads the buffer. A buffer without slack is shared as is.
    fn snapshot(&self, offset: usize) -> R<(Self, bool)> {
        match &self.0 {
            Some(buf) if buf.shape()[2] != offset => {
                Ok((Self(Some(head(buf, offset)?.contiguous()?), 0), true))
            }
            _ => Ok((self.try_clone()?, false)),
        }
    }
}

/// `KVCache`: the appended keys/values, `[B, n_kv_heads, len, head_dim]`,
/// held in preallocated buffers (see [`KvBuf`]), plus the indexer's cache of
/// the same layer (`CacheList` slot 1).
#[derive(Default)]
pub struct KvCache {
    keys: KvBuf,
    values: KvBuf,
    offset: usize,
    pub indexer: IndexerCache,
}

impl KvCache {
    /// A cache that already holds `keys`/`values` (`[B, H, len, D]`).
    pub fn from_arrays(keys: MlxArray, values: MlxArray) -> Self {
        let offset = keys.shape()[2];
        Self {
            keys: KvBuf(Some(keys), 0),
            values: KvBuf(Some(values), 0),
            offset,
            indexer: IndexerCache::default(),
        }
    }

    /// `self` with `indexer` as its indexer cache.
    pub fn with_indexer(mut self, indexer: IndexerCache) -> Self {
        self.indexer = indexer;
        self
    }

    /// Cached positions.
    pub fn len(&self) -> usize {
        self.offset
    }

    pub fn is_empty(&self) -> bool {
        self.offset == 0
    }

    /// Allocated positions per tensor (`>= len`).
    pub fn capacity(&self) -> usize {
        self.keys.0.as_ref().map_or(0, |b| b.shape()[2])
    }

    /// Reserve room for `total` positions (rounded up to [`KV_STEP`]): the
    /// next growth allocates that capacity in one copy of the valid prefix
    /// (a restored exact-size snapshot is copied, never aliased), and appends
    /// up to it write in place. Never shrinks; nothing is allocated here.
    pub fn reserve(&mut self, total: usize) {
        self.keys.1 = self.keys.1.max(total);
        self.values.1 = self.values.1.max(total);
    }

    /// `update_and_fetch`: store `k`/`v` after the cached positions and return
    /// views over all of them. Drop the views before the next call.
    pub fn append(&mut self, k: &MlxArray, v: &MlxArray) -> R<(MlxArray, MlxArray)> {
        let keys = self.keys.append(k, self.offset)?;
        let values = self.values.append(v, self.offset)?;
        self.offset += k.shape()[2];
        Ok((keys, values))
    }

    /// Views over the cached keys and values.
    pub fn views(&self) -> R<Option<(MlxArray, MlxArray)>> {
        Ok(
            match (self.keys.view(self.offset)?, self.values.view(self.offset)?) {
                (Some(k), Some(v)) => Some((k, v)),
                _ => None,
            },
        )
    }

    /// Empty the keys and values and return views over what they held; the
    /// indexer cache stays.
    pub fn take_views(&mut self) -> R<Option<(MlxArray, MlxArray)>> {
        let views = self.views()?;
        self.keys = KvBuf::default();
        self.values = KvBuf::default();
        self.offset = 0;
        Ok(views)
    }

    /// Drop every position from `len` on; the buffers are kept.
    pub fn truncate(&mut self, len: usize) {
        self.offset = self.offset.min(len);
    }

    /// A rollback mark: the length and the indexer cache, without the
    /// buffers. Holding a mark does not keep the buffers shared, so the live
    /// cache keeps appending in place; [`Self::rollback`] restores it. A mark
    /// is not a cache: appending to one is an error.
    pub fn mark(&self) -> R<Self> {
        Ok(Self::mark_at(self.offset, self.indexer.try_clone()?))
    }

    /// The mark of this cache's lineage at `offset` positions.
    pub fn mark_at(offset: usize, indexer: IndexerCache) -> Self {
        Self {
            keys: KvBuf::default(),
            values: KvBuf::default(),
            offset,
            indexer,
        }
    }

    /// The live arrays (key and value buffers, indexer cache), for an eval.
    pub fn arrays(&self) -> Vec<&MlxArray> {
        let mut out: Vec<&MlxArray> = [self.keys.0.as_ref(), self.values.0.as_ref()]
            .into_iter()
            .flatten()
            .collect();
        out.extend(self.indexer.arrays());
        out
    }

    /// Whether this is a [`Self::mark`] (positions but no buffers).
    pub fn is_mark(&self) -> bool {
        self.keys.0.is_none() && self.offset > 0
    }

    /// Restore `to`: a mark taken from this cache earlier (the buffers only
    /// grew by appends since, so the rows below the mark are untouched), or
    /// any full cache, which replaces this one.
    pub fn rollback(&mut self, to: Self) {
        if !to.is_mark() {
            *self = to;
            return;
        }
        assert!(
            to.offset <= self.offset,
            "KV rollback mark at {} is past the live cache at {}",
            to.offset,
            self.offset
        );
        self.offset = to.offset;
        self.indexer = to.indexer;
    }

    /// A second handle on the same state. Buffers with slack are copied to
    /// exact size and the copy is evaluated before returning: a snapshot that
    /// shared them would pin the whole reserved capacity, and an unevaluated
    /// copy would keep the live buffer from being written in place. Buffers
    /// without slack (restored snapshots) are shared.
    pub(crate) fn try_clone(&self) -> R<Self> {
        let (keys, kc) = self.keys.snapshot(self.offset)?;
        let (values, vc) = self.values.snapshot(self.offset)?;
        if kc || vc {
            let pending: Vec<MlxArray> = [&keys, &values]
                .into_iter()
                .filter_map(|b| b.0.as_ref().map(MlxArray::try_clone))
                .collect::<R<_>>()?;
            tachyon_mlx::eval(&pending)?;
        }
        Ok(Self {
            keys,
            values,
            offset: self.offset,
            indexer: self.indexer.try_clone()?,
        })
    }
}

/// `QSAIndexer`'s `KVCache`, holding only the rows the reference reads back.
///
/// The reference appends every raw indexer key to `keys` and writes, at each
/// row, the RoPE'd `k_layernorm` of the mean of the `r` rows ending there to
/// `values`; later steps read only the last `r - 1` keys (the next windows)
/// and the `values` rows `r - 1, 2r - 1, ...` (complete blocks). Those are
/// what is kept here, so every array the selection reads has the reference's
/// bits. Arrays stay `None` until QSA first runs on this layer.
#[derive(Default)]
pub struct IndexerCache {
    /// The last `min(len, r - 1)` raw keys, `[B, rows, indexer_head_dim]`.
    pub tail: Option<MlxArray>,
    /// One key per complete block, `[B, len / r, indexer_head_dim]`.
    pub blocks: Option<MlxArray>,
    /// Tokens seen (the reference's `cache.offset`).
    pub len: usize,
}

impl IndexerCache {
    pub(crate) fn try_clone(&self) -> R<Self> {
        Ok(Self {
            tail: share(&self.tail)?,
            blocks: share(&self.blocks)?,
            len: self.len,
        })
    }

    /// The live arrays, for an eval or a `depends`.
    pub fn arrays(&self) -> Vec<&MlxArray> {
        [self.tail.as_ref(), self.blocks.as_ref()]
            .into_iter()
            .flatten()
            .collect()
    }
}

/// `GatedDeltaNet`'s two `ArraysCache` slots.
#[derive(Default)]
pub struct GdnState {
    /// The last `conv_kernel - 1` rows of the convolution input.
    pub conv: Option<MlxArray>,
    /// The recurring `[B, Hv, Dv, Dk]` f32 state.
    pub recurrent: Option<MlxArray>,
}

impl GdnState {
    pub(crate) fn try_clone(&self) -> R<Self> {
        Ok(Self {
            conv: share(&self.conv)?,
            recurrent: share(&self.recurrent)?,
        })
    }
}

/// `PLELayer`'s two `ArraysCache` slots.
#[derive(Default)]
pub struct PleState {
    /// The `ngram_size - 1` tokens before the next ones; a new sequence starts
    /// at EOS, `NGramEmbedding` supplies that history when this is empty.
    /// Used by the `b = 1` path.
    pub history: Vec<u32>,
    /// One n-gram history per batch row for `b > 1`; empty until the first
    /// batched forward, which seeds every row from `history` (EOS when empty).
    pub histories: Vec<Vec<u32>>,
    /// The last `(k - 1) * dilation` rows of the dilated short-conv input.
    pub conv: Option<MlxArray>,
}

impl PleState {
    pub(crate) fn try_clone(&self) -> R<Self> {
        Ok(Self {
            history: self.history.clone(),
            histories: self.histories.clone(),
            conv: share(&self.conv)?,
        })
    }
}

/// One layer's cache entries; unused ones are `None`.
#[derive(Default)]
pub struct LayerCache {
    pub kv: Option<KvCache>,
    pub gdn: Option<GdnState>,
    pub ple: Option<PleState>,
}

impl LayerCache {
    pub(crate) fn new(cfg: &Qwen4Config, index: usize) -> Self {
        let layer_type = cfg.layer_types.get(index).copied();
        Self {
            kv: (layer_type == Some(LayerType::FullAttention)).then(KvCache::default),
            gdn: (layer_type == Some(LayerType::LinearAttention)).then(GdnState::default),
            ple: cfg.ple_at(index).map(|_| PleState::default()),
        }
    }

    pub(crate) fn try_clone(&self) -> R<Self> {
        Ok(Self {
            kv: self.kv.as_ref().map(KvCache::try_clone).transpose()?,
            gdn: self.gdn.as_ref().map(GdnState::try_clone).transpose()?,
            ple: self.ple.as_ref().map(PleState::try_clone).transpose()?,
        })
    }

    /// [`Self::try_clone`] with the attention cache as a [`KvCache::mark`]:
    /// the other states are replaced, never written in place, so sharing them
    /// is enough.
    pub(crate) fn mark(&self) -> R<Self> {
        Ok(Self {
            kv: self.kv.as_ref().map(KvCache::mark).transpose()?,
            gdn: self.gdn.as_ref().map(GdnState::try_clone).transpose()?,
            ple: self.ple.as_ref().map(PleState::try_clone).transpose()?,
        })
    }

    /// Restore a [`Self::mark`] of this layer (or replace it with a full one).
    pub(crate) fn rollback(&mut self, to: Self) {
        match (&mut self.kv, to.kv) {
            (Some(live), Some(mark)) => live.rollback(mark),
            (slot, kv) => *slot = kv,
        }
        self.gdn = to.gdn;
        self.ple = to.ple;
    }
}

/// The whole model's cache plus the number of tokens already consumed.
pub struct Cache {
    pub layers: Vec<LayerCache>,
    pub len: usize,
}

impl Cache {
    /// An empty cache for `cfg`, matching `Model.make_cache`.
    pub fn new(cfg: &Qwen4Config) -> Self {
        Self::new_span(cfg, 0..cfg.n_layers)
    }

    /// An empty cache for the decoder layers `span` (global indices) of a
    /// model loaded as one pipeline stage.
    pub fn new_span(cfg: &Qwen4Config, span: std::ops::Range<usize>) -> Self {
        Self {
            layers: span.map(|i| LayerCache::new(cfg, i)).collect(),
            len: 0,
        }
    }

    /// Reserve KV capacity for `total` positions in every full-attention
    /// layer ([`KvCache::reserve`]); call once before a prefill with the
    /// prompt length plus [`KV_DECODE_HEADROOM`].
    pub fn reserve(&mut self, total: usize) {
        for layer in &mut self.layers {
            if let Some(kv) = &mut layer.kv {
                kv.reserve(total);
            }
        }
    }

    /// A second handle on the same state: the linear-attention and indexer
    /// arrays are shared; attention buffers with slack are copied to exact
    /// size ([`KvCache::try_clone`]).
    pub fn try_clone(&self) -> R<Self> {
        Ok(Self {
            layers: self
                .layers
                .iter()
                .map(LayerCache::try_clone)
                .collect::<R<Vec<_>>>()?,
            len: self.len,
        })
    }

    /// A rollback point for this cache: [`LayerCache::mark`] per layer. Unlike
    /// [`Self::try_clone`] it does not share the attention buffers, so the
    /// live cache keeps appending in place while the mark is held.
    pub fn mark(&self) -> R<Self> {
        Ok(Self {
            layers: self
                .layers
                .iter()
                .map(LayerCache::mark)
                .collect::<R<Vec<_>>>()?,
            len: self.len,
        })
    }

    /// Return to `to`, a [`Self::mark`] of this cache taken earlier or a
    /// full cache (which replaces it). Marks are restored newest first or
    /// dropped: a mark is invalid once the live cache was rolled back below it
    /// and appended again.
    pub fn rollback(&mut self, to: Cache) {
        assert_eq!(self.layers.len(), to.layers.len(), "rollback across models");
        for (live, layer) in self.layers.iter_mut().zip(to.layers) {
            live.rollback(layer);
        }
        self.len = to.len;
    }

    /// Every live array of the cache (attention buffers, indexer, GDN and
    /// PLE states). Evaluating them materializes the state after the last
    /// forward without holding any extra handle once the eval returns.
    pub fn arrays(&self) -> Vec<&MlxArray> {
        let mut out = Vec::new();
        for layer in &self.layers {
            if let Some(kv) = &layer.kv {
                out.extend(kv.arrays());
            }
            if let Some(gdn) = &layer.gdn {
                out.extend(gdn.conv.iter().chain(gdn.recurrent.iter()));
            }
            if let Some(ple) = &layer.ple {
                out.extend(ple.conv.iter());
            }
        }
        out
    }

    /// Name the token a device step left as [`LAZY_TOKEN`] in the n-gram
    /// histories.
    pub fn resolve_lazy(&mut self, token: u32) {
        for layer in &mut self.layers {
            if let Some(ple) = &mut layer.ple {
                for slot in &mut ple.history {
                    if *slot == LAZY_TOKEN {
                        *slot = token;
                    }
                }
            }
        }
    }
}

/// `mx.contiguous(x[:, -n:])` for a `[B, L, D]` array.
pub fn keep_last(x: &MlxArray, n: usize) -> R<MlxArray> {
    let shape = x.shape();
    if shape.len() != 3 {
        return Err(Error::InvalidConfig(format!(
            "keep_last expects [B, L, D], got {shape:?}"
        )));
    }
    let start = shape[1].saturating_sub(n);
    let part = x.slice(
        &[0, start as i32, 0],
        &[shape[0] as i32, shape[1] as i32, shape[2] as i32],
        &[1, 1, 1],
    )?;
    part.contiguous()
}

#[cfg(test)]
pub(crate) mod tests {
    /// Tests that read MLX buffer ids (in-place appends) or run heavy
    /// allocations hold this, so the allocator's reuse is not disturbed by
    /// another test thread.
    pub(crate) fn alloc_guard() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|p| p.into_inner())
    }

    use super::*;

    const H: usize = 2;
    const D: usize = 8;

    /// `[1, H, s, D]` bf16 values that identify their position `start..start+s`.
    fn rows(start: usize, s: usize, salt: f32) -> MlxArray {
        let mut v = Vec::with_capacity(H * s * D);
        for h in 0..H {
            for t in 0..s {
                for d in 0..D {
                    v.push(((start + t) * 16 + h * 8 + d) as f32 * 0.25 + salt);
                }
            }
        }
        MlxArray::from_f32(&[1, H, s, D], &v)
            .unwrap()
            .astype(DType::F32)
            .unwrap()
    }

    fn host(a: &MlxArray) -> Vec<f32> {
        a.contiguous().unwrap().to_vec_f32().unwrap()
    }

    fn concat_ref(chunks: &[(usize, usize)], salt: f32) -> MlxArray {
        let parts: Vec<MlxArray> = chunks.iter().map(|&(a, s)| rows(a, s, salt)).collect();
        let refs: Vec<&MlxArray> = parts.iter().collect();
        tachyon_mlx::concatenate(&refs, 2).unwrap()
    }

    fn feed(kv: &mut KvCache, chunks: &[(usize, usize)]) -> (MlxArray, MlxArray) {
        let mut last = None;
        for &(a, s) in chunks {
            last = Some(kv.append(&rows(a, s, 0.0), &rows(a, s, 1.0)).unwrap());
        }
        last.unwrap()
    }

    #[test]
    fn append_matches_concat_and_slack_is_bounded() {
        // Prefill-like chunks, then single-token decode across a growth edge.
        let mut chunks = vec![(0usize, 300usize), (300, 212)];
        chunks.extend((512..530).map(|p| (p, 1usize)));
        let mut kv = KvCache::default();
        let mut at = 0;
        for &(a, s) in &chunks {
            let (k, v) = kv.append(&rows(a, s, 0.0), &rows(a, s, 1.0)).unwrap();
            at += s;
            assert_eq!(kv.len(), at);
            assert!(kv.capacity() >= at && kv.capacity() - at <= KV_STEP + at / 16);
            assert_eq!(kv.capacity() % KV_STEP, 0);
            let seen: Vec<(usize, usize)> =
                chunks.iter().copied().take_while(|c| c.0 <= a).collect();
            assert_eq!(host(&k), host(&concat_ref(&seen, 0.0)));
            assert_eq!(host(&v), host(&concat_ref(&seen, 1.0)));
        }
    }

    #[test]
    fn snapshot_restore_matches_fresh_run() {
        let head = [(0usize, 300usize), (300, 1), (301, 1)];
        let mut live = KvCache::default();
        feed(&mut live, &head);
        let snap = live.try_clone().unwrap();
        // The live cache moves on and overwrites slots the snapshot ignores.
        let tail: Vec<(usize, usize)> = (302..420).map(|p| (p, 1usize)).collect();
        feed(&mut live, &tail);
        // Restore (as the engine does: a second handle on the snapshot) and
        // replay a different continuation; compare with a fresh run.
        let mut restored = snap.try_clone().unwrap();
        let alt: Vec<(usize, usize)> = (302..340).map(|p| (p + 1000, 1usize)).collect();
        let (k, v) = feed(&mut restored, &alt);
        let mut fresh = KvCache::default();
        feed(&mut fresh, &head);
        let (fk, fv) = feed(&mut fresh, &alt);
        assert_eq!(host(&k), host(&fk));
        assert_eq!(host(&v), host(&fv));
        // The snapshot itself is untouched by both continuations.
        let (sk, _) = snap.views().unwrap().unwrap();
        assert_eq!(sk.shape()[2], 302);
        assert_eq!(host(&sk), host(&concat_ref(&head, 0.0)));
    }

    #[test]
    fn truncate_then_append_overwrites_rolled_back_rows() {
        let mut kv = KvCache::default();
        feed(&mut kv, &[(0, 40)]);
        feed(&mut kv, &[(40, 1), (41, 1), (42, 1)]);
        kv.truncate(41);
        assert_eq!(kv.len(), 41);
        let (k, _) = feed(&mut kv, &[(900, 1)]);
        assert_eq!(
            host(&k),
            host(&concat_ref(&[(0, 40), (40, 1), (900, 1)], 0.0))
        );
    }

    #[test]
    fn decode_appends_write_in_place_until_a_snapshot_shares_the_buffer() {
        let _alloc = alloc_guard();
        let mut kv = KvCache::default();
        feed(&mut kv, &[(0, 300)]);
        let (k, v) = kv.views().unwrap().unwrap();
        tachyon_mlx::eval(&[k, v]).unwrap();
        let id = |kv: &KvCache| kv.keys.0.as_ref().unwrap().buffer_id().unwrap();
        let first = id(&kv);
        let mut same = 0;
        for p in 300..340 {
            sole_owner(&kv);
            let (k, v) = kv.append(&rows(p, 1, 0.0), &rows(p, 1, 1.0)).unwrap();
            tachyon_mlx::eval(&[k, v]).unwrap(); // views dropped by the end of the iteration
            same += usize::from(id(&kv) == first);
        }
        // 300..512 fits the first growth step: every append wrote in place.
        assert_eq!(same, 40, "decode appends copied the buffer");
        // A snapshot is an exact-size copy: the live buffer stays in place and
        // the snapshot keeps its 340 rows whatever the live cache does next.
        let snap = kv.try_clone().unwrap();
        assert_eq!(snap.len(), 340);
        sole_owner(&kv);
        let (k, v) = kv.append(&rows(340, 1, 0.0), &rows(340, 1, 1.0)).unwrap();
        tachyon_mlx::eval(&[k, v]).unwrap();
        assert_eq!(id(&kv), first, "a snapshot made the live append copy");
        let (sk, _) = snap.views().unwrap().unwrap();
        assert_eq!(host(&sk).len(), 340 * H * D);
    }

    fn kid(kv: &KvCache) -> u64 {
        kv.keys.0.as_ref().unwrap().buffer_id().unwrap()
    }

    /// Wait until the cache owns its buffers alone (`is_donatable`, what MLX
    /// checks before it writes an append in place), as it must once the
    /// caller has dropped its views. `eval` returns when the GPU signals;
    /// Metal's completion handler drops its handles on the buffer after that,
    /// later still under load, and an append racing it is (correctly) copied.
    /// A buffer still shared after 5 s is a handle the cache or test kept.
    #[track_caller]
    fn sole_owner(kv: &KvCache) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        for buf in [&kv.keys.0, &kv.values.0].into_iter().flatten() {
            while !buf.is_donatable().unwrap() {
                assert!(
                    std::time::Instant::now() < deadline,
                    "the KV buffer is still shared 5 s after its last eval"
                );
                std::thread::sleep(std::time::Duration::from_micros(100));
            }
        }
    }

    /// Append `chunks`, evaluating each step and dropping its views; an append
    /// that fits the capacity first waits for [`sole_owner`]. Returns the
    /// buffer id after every append.
    fn feed_eval(kv: &mut KvCache, chunks: &[(usize, usize)]) -> Vec<u64> {
        let mut ids = Vec::new();
        for &(a, s) in chunks {
            if kv.len() + s <= kv.capacity() {
                sole_owner(kv);
            }
            let (k, v) = kv.append(&rows(a, s, 0.0), &rows(a, s, 1.0)).unwrap();
            tachyon_mlx::eval(&[k, v]).unwrap();
            ids.push(kid(kv));
        }
        ids
    }

    fn chunked(total: usize, chunk: usize) -> Vec<(usize, usize)> {
        (0..total.div_ceil(chunk))
            .map(|i| (i * chunk, chunk.min(total - i * chunk)))
            .collect()
    }

    #[test]
    fn grown_cap_policy_at_64k_and_128k() {
        // Reserved: exactly the rounded reservation while it covers the length.
        assert_eq!(grown_cap(1, 300), 512);
        assert_eq!(grown_cap(512, 300), 512);
        // Past it: len + len/16 (<= KV_GROW_MAX), rounded to KV_STEP.
        assert_eq!(grown_cap(513, 300), 768);
        for len in [65_537usize, 131_073] {
            let cap = grown_cap(len, 0);
            assert!(cap >= len && cap.is_multiple_of(KV_STEP));
            assert!(
                cap - len <= KV_GROW_MAX + KV_STEP,
                "slack {} at {len}",
                cap - len
            );
        }
        // Decoding 4096 tokens past 64k: one growth instead of sixteen.
        let growths = |from: usize, n: usize| {
            let mut cap = grown_cap(from, 0);
            let mut g = 1;
            for len in from..from + n {
                if len > cap {
                    cap = grown_cap(len, 0);
                    g += 1;
                }
            }
            g
        };
        assert_eq!(growths(65_537, 4096), 1);
        assert_eq!(grown_cap(65_537, 0), 69_888);
        assert_eq!(grown_cap(131_073, 0), 135_424);
    }

    #[test]
    fn reserved_prefill_is_bit_equal_to_concat_in_place_across_chunk_sizes() {
        let prompt = 2600;
        let decode: Vec<(usize, usize)> = (prompt..prompt + 40).map(|p| (p, 1usize)).collect();
        for chunk in [256usize, 1024, 2048] {
            let mut kv = KvCache::default();
            kv.reserve(prompt + 64);
            let prefill = chunked(prompt, chunk);
            let ids = feed_eval(&mut kv, &prefill);
            let cap = (prompt + 64).div_ceil(KV_STEP) * KV_STEP;
            assert_eq!(kv.capacity(), cap, "chunk {chunk}");
            // One growth at the first append, then every chunk writes in place.
            assert!(
                ids.iter().all(|&i| i == ids[0]),
                "chunk {chunk}: prefill copied {ids:?}"
            );
            let (k, v) = kv.views().unwrap().unwrap();
            assert_eq!(host(&k), host(&concat_ref(&prefill, 0.0)), "chunk {chunk}");
            assert_eq!(host(&v), host(&concat_ref(&prefill, 1.0)), "chunk {chunk}");
            drop((k, v));
            // Decode steps inside the headroom stay in the same buffer too.
            let prefill_id = ids[0];
            let ids = feed_eval(&mut kv, &decode);
            assert!(ids.iter().all(|&i| i == prefill_id) && kv.capacity() == cap);
            let (k, v) = kv.views().unwrap().unwrap();
            let all: Vec<(usize, usize)> = prefill.iter().chain(&decode).copied().collect();
            assert_eq!(host(&k), host(&concat_ref(&all, 0.0)), "chunk {chunk}");
            assert_eq!(host(&v), host(&concat_ref(&all, 1.0)), "chunk {chunk}");
        }
    }

    #[test]
    fn a_snapshot_is_an_exact_size_copy_and_the_live_buffer_stays_in_place() {
        let _alloc = alloc_guard();
        let mut kv = KvCache::default();
        kv.reserve(1000);
        let ids = feed_eval(&mut kv, &[(0, 300)]);
        assert_eq!(kv.capacity(), 1024);
        let snap = kv.try_clone().unwrap();
        // The snapshot's buffer holds exactly 300 rows and is not the live one.
        let (sk, sv) = (
            snap.keys.0.as_ref().unwrap(),
            snap.values.0.as_ref().unwrap(),
        );
        assert_eq!(snap.capacity(), 300);
        assert_eq!(sk.shape()[2], 300);
        // Logical bytes (f32 rows): a contiguous copy owns exactly these.
        let nbytes = |a: &MlxArray| a.shape().iter().product::<usize>() * 4;
        assert_eq!(nbytes(sk), 300 * H * D * 4);
        assert_eq!(nbytes(sv), 300 * H * D * 4);
        assert_ne!(sk.buffer_id().unwrap(), ids[0]);
        // Live appends neither copy nor touch the snapshot.
        let more = feed_eval(&mut kv, &[(300, 1), (301, 1), (302, 200)]);
        assert!(
            more.iter().all(|&i| i == ids[0]),
            "live append copied after a snapshot"
        );
        let (k, _) = snap.views().unwrap().unwrap();
        assert_eq!(host(&k), host(&concat_ref(&[(0, 300)], 0.0)));
        // A snapshot of an exact-size cache shares its buffer (nothing to pin).
        let again = snap.try_clone().unwrap();
        assert_eq!(kid(&again), kid(&snap));
    }

    #[test]
    fn rollback_and_truncate_with_a_reservation() {
        let _alloc = alloc_guard();
        let mut kv = KvCache::default();
        kv.reserve(700);
        let ids = feed_eval(&mut kv, &[(0, 300)]);
        let mark = kv.mark().unwrap();
        let more = feed_eval(
            &mut kv,
            &(300..310).map(|p| (p, 1usize)).collect::<Vec<_>>(),
        );
        assert!(
            more.iter().all(|&i| i == ids[0]),
            "a mark made appends copy"
        );
        kv.rollback(mark);
        assert_eq!(kv.len(), 300);
        let (k, _) = feed(&mut kv, &[(900, 1)]);
        assert_eq!(host(&k), host(&concat_ref(&[(0, 300), (900, 1)], 0.0)));
        kv.truncate(250);
        let (k, v) = feed(&mut kv, &[(901, 2)]);
        assert_eq!(host(&k), host(&concat_ref(&[(0, 250), (901, 2)], 0.0)));
        assert_eq!(host(&v), host(&concat_ref(&[(0, 250), (901, 2)], 1.0)));
        assert_eq!(kv.capacity(), 768);
    }

    #[test]
    fn restore_then_reserve_copies_the_snapshot_once_and_never_aliases_it() {
        let _alloc = alloc_guard();
        let mut live = KvCache::default();
        live.reserve(1000);
        feed_eval(&mut live, &[(0, 512)]);
        let snap = live.try_clone().unwrap();
        // The engine restores a second handle on the snapshot, then reserves.
        let mut restored = snap.try_clone().unwrap();
        assert_eq!(restored.capacity(), 512);
        restored.reserve(1500);
        let tail = [(512usize, 256usize), (768, 256), (1024, 1), (1025, 1)];
        let ids = feed_eval(&mut restored, &tail);
        assert_eq!(restored.capacity(), 1536);
        assert_ne!(ids[0], kid(&snap), "restored cache aliased the snapshot");
        assert!(
            ids.iter().all(|&i| i == ids[0]),
            "restored prefill copied again"
        );
        // Snapshot untouched, restored equals a fresh run.
        let (sk, _) = snap.views().unwrap().unwrap();
        assert_eq!(host(&sk), host(&concat_ref(&[(0, 512)], 0.0)));
        let all = [
            (0usize, 512usize),
            (512, 256),
            (768, 256),
            (1024, 1),
            (1025, 1),
        ];
        let (k, v) = restored.views().unwrap().unwrap();
        assert_eq!(host(&k), host(&concat_ref(&all, 0.0)));
        assert_eq!(host(&v), host(&concat_ref(&all, 1.0)));
    }

    #[test]
    fn growth_past_the_reservation_is_bounded_geometric_and_bit_equal() {
        let _alloc = alloc_guard();
        let mut kv = KvCache::default();
        kv.reserve(300);
        let mut chunks = vec![(0usize, 256usize), (256, 256)];
        chunks.extend((512..1600).map(|p| (p, 1usize)));
        let mut caps = vec![];
        for &(a, s) in &chunks {
            kv.append(&rows(a, s, 0.0), &rows(a, s, 1.0)).unwrap();
            let at = a + s;
            assert!(kv.capacity() >= at && kv.capacity() % KV_STEP == 0);
            assert!(kv.capacity() - at <= KV_GROW_MAX + KV_STEP);
            if caps.last() != Some(&kv.capacity()) {
                caps.push(kv.capacity());
            }
        }
        // 300 reserved -> 512, then len + len/16 rounded up to KV_STEP: below
        // 4096 positions that is the old one-step growth (len/16 < KV_STEP).
        assert_eq!(caps, vec![512, 768, 1024, 1280, 1536, 1792]);
        let (k, v) = kv.views().unwrap().unwrap();
        assert_eq!(host(&k), host(&concat_ref(&chunks, 0.0)));
        assert_eq!(host(&v), host(&concat_ref(&chunks, 1.0)));
    }

    #[test]
    fn a_mark_keeps_appends_in_place_and_rolls_back() {
        let _alloc = alloc_guard();
        let mut kv = KvCache::default();
        feed(&mut kv, &[(0, 300)]);
        let (k, v) = kv.views().unwrap().unwrap();
        tachyon_mlx::eval(&[k, v]).unwrap();
        let id = |kv: &KvCache| kv.keys.0.as_ref().unwrap().buffer_id().unwrap();
        let first = id(&kv);
        let mark = kv.mark().unwrap();
        assert!(mark.is_mark());
        let mut same = 0;
        for p in 300..310 {
            sole_owner(&kv);
            let (k, v) = kv.append(&rows(p, 1, 0.0), &rows(p, 1, 1.0)).unwrap();
            tachyon_mlx::eval(&[k, v]).unwrap();
            same += usize::from(id(&kv) == first);
        }
        assert_eq!(same, 10, "appends copied the buffer while a mark was held");
        kv.rollback(mark);
        assert_eq!(kv.len(), 300);
        let (k, v) = feed(&mut kv, &[(900, 1)]);
        assert_eq!(host(&k), host(&concat_ref(&[(0, 300), (900, 1)], 0.0)));
        assert_eq!(host(&v), host(&concat_ref(&[(0, 300), (900, 1)], 1.0)));
        let mut mark = kv.mark().unwrap();
        assert!(mark.append(&rows(0, 1, 0.0), &rows(0, 1, 1.0)).is_err());
    }
}
