//! Attention KV state of the Muse Glimmer graph.
//!
//! Full-attention layers keep every position in a buffer that grows with the
//! sequence. Sliding layers keep a ring of `window + RING_SLACK` positions:
//! position `p` lives in slot `p % ring`, keys are stored after RoPE, and
//! attention reads the ring in slot order under a mask built from the
//! positions the slots hold (softmax does not care about key order).
//!
//! The ring is large enough that a pass of up to [`Cache::max_rows`] rows can
//! write before it attends, and that [`Cache::truncate`] is exact for up to
//! [`Cache::truncate_depth`] positions back, also after the ring has wrapped.

use tachyon_core::{DType, Error};
use tachyon_mlx::MlxArray;

use super::config::GlimmerConfig;

type R<T> = Result<T, Error>;

/// Rows of a speculative verify that can be rolled back.
pub const VERIFY_ROWS: usize = 16;
/// Rows of one prefill chunk.
pub const PREFILL_ROWS: usize = 1024;
const RING_SLACK: usize = VERIFY_ROWS + PREFILL_ROWS;
/// Positions added to a full-attention buffer per growth.
const FULL_STEP: usize = 256;

struct LayerKv {
    keys: Option<MlxArray>,
    values: Option<MlxArray>,
    /// Slots allocated.
    slots: usize,
}

pub struct Cache {
    layers: Vec<LayerKv>,
    full: Vec<bool>,
    len: usize,
    window: usize,
    ring: usize,
    kv_heads: usize,
    head_dim: usize,
    dtype: DType,
    reserved: usize,
    /// Oldest position the ring still holds. Truncation does not bring
    /// overwritten positions back, so this does not follow `len` down.
    oldest: usize,
}

fn shared(a: &Option<MlxArray>) -> R<Option<MlxArray>> {
    a.as_ref().map(MlxArray::try_clone).transpose()
}

impl Cache {
    pub fn new(cfg: &GlimmerConfig, dtype: DType) -> Self {
        Self {
            layers: (0..cfg.layers)
                .map(|_| LayerKv {
                    keys: None,
                    values: None,
                    slots: 0,
                })
                .collect(),
            full: cfg.full_attention.clone(),
            len: 0,
            window: cfg.sliding_window,
            ring: cfg.sliding_window + RING_SLACK,
            kv_heads: cfg.kv_heads,
            head_dim: cfg.head_dim,
            dtype,
            reserved: 0,
            oldest: 0,
        }
    }

    /// Positions held.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Most rows one forward pass may add: its writes must not overwrite a
    /// key the first row still attends to.
    pub fn max_rows(&self) -> usize {
        self.ring - self.window + 1
    }

    /// How far back [`Self::truncate`] is exact once the ring has wrapped.
    pub fn truncate_depth(&self) -> usize {
        self.ring - self.window + 1
    }

    /// Whether `truncate(len)` would be exact.
    pub fn can_truncate(&self, len: usize) -> bool {
        if len > self.len {
            return false;
        }
        len == 0 || len.saturating_sub(self.window - 1) >= self.oldest
    }

    /// Drop positions past `len`. Exact up to [`Self::truncate_depth`]
    /// positions back (always, before the ring wraps); beyond that the
    /// sliding layers no longer hold the keys and it is an error.
    pub fn truncate(&mut self, len: usize) -> R<()> {
        if !self.can_truncate(len) {
            return Err(Error::InvalidConfig(format!(
                "glimmer cache: cannot truncate from {} to {len}: the sliding window has moved past",
                self.len
            )));
        }
        self.len = len;
        if len == 0 {
            self.oldest = 0;
        }
        Ok(())
    }

    /// Room for `total` positions in the full-attention layers, so decoding
    /// does not regrow them.
    pub fn reserve(&mut self, total: usize) {
        self.reserved = self.reserved.max(total);
    }

    /// Every buffer, for a graph-boundary `eval`.
    pub fn arrays(&self) -> Vec<MlxArray> {
        let mut out = Vec::new();
        for l in &self.layers {
            out.extend(shared(&l.keys).ok().flatten());
            out.extend(shared(&l.values).ok().flatten());
        }
        out
    }

    /// Bytes of the allocated buffers.
    pub fn bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| 2 * l.slots * self.kv_heads * self.head_dim * self.dtype.bytes())
            .sum()
    }

    fn fresh(&self, slots: usize) -> R<MlxArray> {
        MlxArray::zeros(&[1, self.kv_heads, slots, self.head_dim], self.dtype)
    }

    fn write(&self, buf: &MlxArray, rows: &MlxArray, at: usize, n: usize) -> R<MlxArray> {
        let h = self.kv_heads as i32;
        let d = self.head_dim as i32;
        buf.slice_update_region(
            rows,
            &[0, 0, at as i32, 0],
            &[1, h, (at + n) as i32, d],
            &[1, 1, 1, 1],
        )
    }

    fn rows(&self, x: &MlxArray, from: usize, to: usize) -> R<MlxArray> {
        let h = self.kv_heads as i32;
        let d = self.head_dim as i32;
        x.slice(
            &[0, 0, from as i32, 0],
            &[1, h, to as i32, d],
            &[1, 1, 1, 1],
        )
    }

    /// Store `k`, `v` (`[1, kv_heads, n, head_dim]`, already rotated) for the
    /// `n` positions after [`Self::len`] and return the keys and values the
    /// rows attend over. [`Self::advance`] moves `len` once every layer has
    /// appended.
    pub(crate) fn append(
        &mut self,
        layer: usize,
        k: &MlxArray,
        v: &MlxArray,
    ) -> R<(MlxArray, MlxArray)> {
        let n = k.shape()[2];
        let s = self.len;
        let e = s + n;
        if n > self.max_rows() {
            return Err(Error::InvalidConfig(format!(
                "glimmer cache: {n} rows in one pass, at most {}",
                self.max_rows()
            )));
        }
        let ring = !self.full[layer];
        let (mut keys, mut values, mut slots) = {
            let l = &mut self.layers[layer];
            (l.keys.take(), l.values.take(), l.slots)
        };
        let result = (|| -> R<()> {
            if ring {
                if keys.is_none() {
                    keys = Some(self.fresh(self.ring)?);
                    values = Some(self.fresh(self.ring)?);
                    slots = self.ring;
                }
                let at = s % self.ring;
                let first = n.min(self.ring - at);
                for (rows, buf) in [(k, &mut keys), (v, &mut values)] {
                    let b = buf.take().expect("ring allocated");
                    let mut b = self.write(&b, &self.rows(rows, 0, first)?, at, first)?;
                    if first < n {
                        b = self.write(&b, &self.rows(rows, first, n)?, 0, n - first)?;
                    }
                    *buf = Some(b);
                }
            } else {
                if keys.is_none() || e > slots {
                    let want = (e + FULL_STEP).max(self.reserved).div_ceil(FULL_STEP) * FULL_STEP;
                    for buf in [&mut keys, &mut values] {
                        let grown = match buf.take() {
                            None => self.fresh(want)?,
                            Some(old) => {
                                let pad = MlxArray::zeros(
                                    &[1, self.kv_heads, want - slots, self.head_dim],
                                    self.dtype,
                                )?;
                                tachyon_mlx::concatenate(&[&self.rows(&old, 0, slots)?, &pad], 2)?
                            }
                        };
                        *buf = Some(grown);
                    }
                    slots = want;
                }
                for (rows, buf) in [(k, &mut keys), (v, &mut values)] {
                    let b = buf.take().expect("buffer allocated");
                    *buf = Some(self.write(&b, rows, s, n)?);
                }
            }
            Ok(())
        })();
        {
            let l = &mut self.layers[layer];
            l.keys = keys;
            l.values = values;
            l.slots = slots;
        }
        result?;
        let l = &self.layers[layer];
        let (kb, vb) = (
            l.keys.as_ref().expect("written"),
            l.values.as_ref().expect("written"),
        );
        let visible = if ring { e.min(self.ring) } else { e };
        if visible == slots {
            Ok((kb.try_clone()?, vb.try_clone()?))
        } else {
            Ok((self.rows(kb, 0, visible)?, self.rows(vb, 0, visible)?))
        }
    }

    /// The mask of the sliding layers for a pass of `n` rows (`None` when
    /// every visible key is allowed): `[n, keys]`, key `j` of the ring slice
    /// that [`Self::append`] returns against row `i`.
    pub(crate) fn ring_mask(&self, n: usize) -> R<Option<MlxArray>> {
        let s = self.len;
        let e = s + n;
        if n == 1 && e <= self.window {
            return Ok(None);
        }
        let kc = e.min(self.ring);
        let mut allowed = Vec::with_capacity(n * kc);
        for i in 0..n {
            let q = s + i;
            for j in 0..kc {
                let pos = if e <= self.ring {
                    j
                } else {
                    j + self.ring * ((e - 1 - j) / self.ring)
                };
                allowed.push(pos <= q && q - pos < self.window);
            }
        }
        Ok(Some(MlxArray::from_bool(&[n, kc], &allowed)?))
    }

    pub(crate) fn advance(&mut self, n: usize) {
        self.len += n;
        self.oldest = self.oldest.max(self.len.saturating_sub(self.ring));
    }
}
