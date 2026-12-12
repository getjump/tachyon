//! Exact batched decode: one step of each of B independent sessions on the
//! row kernels.
//!
//! The rows of the kernels are independent, so B sessions' tokens share every
//! weight read (projections, mixers, routed experts, LM head) and each row has
//! the bits of the one-position decode step. Only the sequence mixers keep
//! per-session state: the GDN conv/recurrent state and the attention KV
//! cache are processed per session with the one-position kernels.

use super::*;

impl Model {
    /// Whether [`Self::decode_batch`] can run this model.
    pub fn batch_supported(&self) -> bool {
        self.fused_rows_supported()
    }

    /// One greedy decode step of every session: `caches[i]` advances by the
    /// token `ids[i]` and row `i` of the `[1, B, vocab]` logits has the bits of
    /// `forward_cached(&mut caches[i], &ids[i..=i])`. `2 <= B <= 16`.
    pub fn decode_batch(&self, caches: &mut [&mut Cache], ids: &[u32]) -> R<MlxArray> {
        let b = ids.len();
        if caches.len() != b {
            return Err(Error::InvalidConfig("one cache per session".into()));
        }
        if !self.batch_supported() {
            return Err(Error::InvalidConfig(
                "batched decode needs the rows kernels".into(),
            ));
        }
        let offsets: Vec<usize> = caches.iter().map(|c| c.len).collect();
        let host: Vec<i32> = ids.iter().map(|&v| v as i32).collect();
        let h = self.embed.forward(&i32_array(&[1, b], &host)?)?;
        let mut state = HyperState {
            hyper: tile_last(&h, 1, b, self.cfg.hidden, self.cfg.hc)?,
            pending: None,
        };
        let logits = with_rows(b, |fused, rk| {
            for (index, layer) in self.layers.iter().enumerate() {
                let mut lcs: Vec<&mut LayerCache> =
                    caches.iter_mut().map(|c| &mut c.layers[index]).collect();
                state = layer.forward_batch(fused, rk, state, ids, &mut lcs, &offsets)?;
            }
            let (_, normed) = match state.pending.take() {
                Some((x, inject)) => fused.inject_norm(&self.mixer, &state.hyper, &x, &inject)?,
                None => {
                    let normed = fused.norm(&self.mixer, &state.hyper)?;
                    (
                        std::mem::replace(&mut state.hyper, MlxArray::zeros(&[1], DType::BF16)?),
                        normed,
                    )
                }
            };
            let mixed = rk.mix(&self.mixer, &normed)?.0;
            self.head_rows(rk, &mixed)
        })?;
        for c in caches.iter_mut() {
            c.len += 1;
        }
        Ok(logits)
    }
}

impl DecoderLayer {
    fn forward_batch(
        &self,
        fused: &Fused,
        rk: &RowKernels,
        state: HyperState,
        ids: &[u32],
        lcs: &mut [&mut LayerCache],
        offsets: &[usize],
    ) -> R<HyperState> {
        let rows = ids.len();
        let (h, normed) = match (&self.ple, state.pending) {
            (None, Some((x, inject))) => {
                fused.inject_norm(&self.attn_hyper, &state.hyper, &x, &inject)?
            }
            (None, None) => {
                let normed = fused.norm(&self.attn_hyper, &state.hyper)?;
                (state.hyper, normed)
            }
            (Some(ple), pending) => {
                let h = match pending {
                    Some((x, inject)) => inject_hyper(&state.hyper, &x, &inject, 1, rows)?,
                    None => state.hyper,
                };
                let mut added = Vec::with_capacity(rows);
                for i in 0..rows {
                    let st = lcs[i].ple.as_mut().expect("PLE layer has a PLE cache");
                    added.push(ple.forward_cached(&row_of(&h, i)?, &ids[i..i + 1], 1, 1, st)?);
                }
                let h = h.add(&concat_rows(&added)?)?;
                let normed = fused.norm(&self.attn_hyper, &h)?;
                (h, normed)
            }
        };
        let (x, inject) = rk.mix(&self.attn_hyper, &normed)?;
        let x = match &self.mixer {
            Mixer::Linear(gdn) => {
                let mut sts: Vec<&mut GdnState> = lcs
                    .iter_mut()
                    .map(|l| l.gdn.as_mut().expect("linear layer has a GDN cache"))
                    .collect();
                gdn.forward_batch(fused, rk, &x, &mut sts)?
            }
            Mixer::Full(attn) => {
                let mut kvs: Vec<&mut KvCache> = lcs
                    .iter_mut()
                    .map(|l| l.kv.as_mut().expect("full layer has a KV cache"))
                    .collect();
                attn.forward_batch(rk, &x, &mut kvs, offsets)?
            }
        };
        let (after, normed) = fused.inject_norm(&self.mlp_hyper, &h, &x, &inject)?;
        let (xm, im) = rk.mix(&self.mlp_hyper, &normed)?;
        let y = if self.mlp_fused {
            rk.moe(fused, &self.mlp, &xm)?
        } else {
            let outs = (0..rows)
                .map(|i| self.mlp.forward(&row_of(&xm, i)?, 1, 1))
                .collect::<R<Vec<_>>>()?;
            concat_rows(&outs)?
        };
        Ok(HyperState {
            hyper: after,
            pending: Some((y, im)),
        })
    }
}

impl GatedDeltaNet {
    /// [`Self::forward_fused`] for one position of each session, `x`
    /// `[1, B, hidden]`: the projections and the out-projection run once for
    /// all rows; the conv and the recurrence run per session on its own state.
    fn forward_batch(
        &self,
        fused: &Fused,
        rk: &RowKernels,
        x: &MlxArray,
        sts: &mut [&mut GdnState],
    ) -> R<MlxArray> {
        let rows = rk.rows;
        let recurrent_f32 = sts.iter().all(|st| {
            st.recurrent
                .as_ref()
                .is_none_or(|state| state.dtype() == "float32")
        });
        if !(self.fused && recurrent_f32 && crate::qwen4::gdn::metal_recurrence()) {
            let mut ys = Vec::with_capacity(rows);
            for (i, st) in sts.iter_mut().enumerate() {
                let xi = row_of(x, i)?.contiguous()?;
                ys.push(if self.fused && recurrent_f32 {
                    self.forward_fused(fused, &xi, st)?
                } else {
                    self.forward_cached(&xi, 1, 1, st)?
                });
            }
            return concat_rows(&ys);
        }
        let proj = rk.gdn_proj(fused, self, x)?;
        let mut ys = Vec::with_capacity(rows);
        for (i, st) in sts.iter_mut().enumerate() {
            let conv = match st.conv.take() {
                Some(state) => state,
                None => MlxArray::zeros(&[1, self.conv_kernel - 1, self.conv_dim], DType::BF16)?,
            };
            let state = match st.recurrent.take() {
                Some(state) => state,
                None => MlxArray::zeros(&[1, self.n_v, self.dv, self.dk], DType::F32)?,
            };
            let qkv = row_of(&proj.qkv, i)?.contiguous()?;
            let b = row_of(&proj.b, i)?.contiguous()?;
            let a = row_of(&proj.a, i)?.contiguous()?;
            let pre = fused.gdn_pre_rows(self, &qkv, &b, &a, &conv, 1, 1)?;
            let (y, next) = crate::qwen4::gdn::with_shared(|kernel| {
                kernel.forward(
                    &pre.q, &pre.k, &pre.v, &pre.g, &pre.beta, &state, 1, 1, self.n_k, self.n_v,
                    self.dk, self.dv,
                )
            })?;
            st.conv = Some(pre.conv);
            st.recurrent = Some(next);
            ys.push(y);
        }
        let y = concat_rows(&ys)?;
        let flat = fused.gdn_out(self, &y, &proj.z)?;
        linear_rows(rk, &self.out_proj, &flat)
    }
}

impl Attention {
    /// [`Self::forward_cached`] with `s == 1` for one position of each
    /// session, `x` `[1, B, hidden]`: the projections and the output
    /// projection run once for all rows; rope, the cache append and the
    /// attention run per session at its own offset.
    fn forward_batch(
        &self,
        rk: &RowKernels,
        x: &MlxArray,
        kvs: &mut [&mut KvCache],
        offsets: &[usize],
    ) -> R<MlxArray> {
        let rows = rk.rows;
        let mut sels: Vec<Option<crate::qwen4::qsa::Selection>> = Vec::new();
        if let Some(indexer) = &self.indexer {
            for i in 0..rows {
                let xi = row_of(x, i)?.contiguous()?;
                sels.push(indexer.select(&xi, 1, 1, &mut kvs[i].indexer, offsets[i])?);
            }
        }
        let qg = linear_rows(rk, &self.q_proj, x)?;
        let kp = linear_rows(rk, &self.k_proj, x)?;
        let vp = linear_rows(rk, &self.v_proj, x)?;
        let qg = reshape(&qg, &[1, rows, self.n_heads, self.head_dim * 2])?;
        let parts = qg.split(2, 3)?;
        let gate = reshape(&parts[1], &[1, rows, self.n_heads * self.head_dim])?;
        let q = self.q_norm.forward(&parts[0])?.transpose(&[0, 2, 1, 3])?;
        let k = self
            .k_norm
            .forward(&reshape(&kp, &[1, rows, self.n_kv_heads, self.head_dim])?)?
            .transpose(&[0, 2, 1, 3])?;
        let v =
            reshape(&vp, &[1, rows, self.n_kv_heads, self.head_dim])?.transpose(&[0, 2, 1, 3])?;
        let (hq, hkv, hd) = (
            self.n_heads as i32,
            self.n_kv_heads as i32,
            self.head_dim as i32,
        );
        let mut outs = Vec::with_capacity(rows);
        for i in 0..rows {
            let at = i as i32;
            let qi = q
                .slice(&[0, 0, at, 0], &[1, hq, at + 1, hd], &[1, 1, 1, 1])?
                .rope(
                    self.rope_dim as i32,
                    false,
                    Some(self.rope_theta),
                    1.0,
                    offsets[i] as i32,
                )?;
            let ki = k
                .slice(&[0, 0, at, 0], &[1, hkv, at + 1, hd], &[1, 1, 1, 1])?
                .rope(
                    self.rope_dim as i32,
                    false,
                    Some(self.rope_theta),
                    1.0,
                    offsets[i] as i32,
                )?;
            let vi = v.slice(&[0, 0, at, 0], &[1, hkv, at + 1, hd], &[1, 1, 1, 1])?;
            let kv = &mut *kvs[i];
            let (keys, values) = kv.append(&ki, &vi)?;
            let deps = kv.indexer.arrays();
            let keys = if self.indexer.is_some() && !deps.is_empty() && sels[i].is_none() {
                tachyon_mlx::depends(&[&keys], &deps)?.remove(0)
            } else {
                keys
            };
            outs.push(match sels.get(i).and_then(Option::as_ref) {
                Some(sel) => crate::qwen4::qsa::attend(&qi, &keys, &values, sel, self.scale)?,
                None => qi.scaled_dot_product_attention(&keys, &values, self.scale, None, "")?,
            });
        }
        let refs: Vec<&MlxArray> = outs.iter().collect();
        let out = tachyon_mlx::concatenate(&refs, 2)?;
        let out = reshape(
            &out.transpose(&[0, 2, 1, 3])?,
            &[1, rows, self.n_heads * self.head_dim],
        )?;
        let gated = out.multiply(&gate.sigmoid()?)?;
        linear_rows(rk, &self.o_proj, &gated)
    }
}
