//! The K-row verification kernels (`verify_rows.metal`) and their launchers.
//!
//! One library per row count (3..=16) is compiled the first time that count
//! is verified; every kernel gives each row the bits of the one-position
//! decode kernel it generalizes. See [`super::Model::verify`].

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use tachyon_core::{DType, Error};
use tachyon_mlx::{FusedKernel, METAL_PREAMBLE, METAL_QUANTIZED, MathMode, MetalOutput, MlxArray};

use super::{Verified, concat_rows, row_of, rows_ablation};
use crate::qwen4::cache::{Cache, GdnState, IndexerCache, KvCache, LayerCache};
use crate::qwen4::fused::{
    DOWN_ROWS, Fused, GATE_UP_ROWS, GdnProj, MOE_COLS, MOE_EXPERTS, MOE_TOP_K, ROUTE_ROWS, UP_COLS,
    bf16, biases, pack,
};
use crate::qwen4::fused::{mixer_pair_supported, qmv_rows_supported};
use crate::qwen4::layers::{Attention, DecoderLayer, HyperState, Mixer, StepToken, inject_hyper};
use crate::qwen4::layers::{GatedDeltaNet, GatedResidual, Moe};
use crate::qwen4::model::Model;
use crate::qwen4::ops::{reshape, tile_last};
use crate::qwen4::weights::QuantLinear;
use crate::qwen4::weights::i32_array;

type R<T> = Result<T, Error>;

/// The fewest and most rows the rows path covers.
pub(crate) const MIN_ROWS: usize = 3;
pub(crate) const MAX_ROWS: usize = 16;

const FUSED_SOURCE: &str = include_str!("../fused.metal");
const ROWS_SOURCE: &str = include_str!("../verify_rows.metal");

/// Input vectors one threadgroup of the projection kernels holds in registers.
const CHUNK: usize = 2;

/// Positions of one threadgroup of `tachyon_v_mix_up`.
const UP_CHUNK: usize = 4;

/// The compiled kernels for `rows` positions.
pub(crate) struct RowKernels {
    pub rows: usize,
    chunk: usize,
    qmv: FusedKernel,
    gdn_proj: FusedKernel,
    mix_down: FusedKernel,
    mix_up: FusedKernel,
    moe_route: FusedKernel,
    moe_group: FusedKernel,
    moe_gate_up: FusedKernel,
    moe_down: FusedKernel,
    moe_combine: FusedKernel,
}

thread_local! {
    static KERNELS: RefCell<HashMap<usize, Rc<RowKernels>>> = RefCell::new(HashMap::new());
}

/// Rows per chunk of `rows` positions: the fewest equal chunks of at most
/// [`CHUNK`].
fn chunk_of(rows: usize) -> usize {
    let max = std::env::var("TQ_VCHUNK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(CHUNK);
    rows.div_ceil(rows.div_ceil(max))
}

/// The kernels for `rows` positions, compiled on first use, with the shared
/// one-position kernels.
pub(crate) fn with_rows<T>(rows: usize, f: impl FnOnce(&Fused, &RowKernels) -> R<T>) -> R<T> {
    if !(2..=MAX_ROWS).contains(&rows) {
        return Err(Error::InvalidConfig(format!(
            "the rows kernels cover 2 to {MAX_ROWS} rows, not {rows}"
        )));
    }
    let kernels = KERNELS.with(|cell| -> R<Rc<RowKernels>> {
        if let Some(k) = cell.borrow().get(&rows) {
            return Ok(k.clone());
        }
        let k = Rc::new(RowKernels::new(rows)?);
        cell.borrow_mut().insert(rows, k.clone());
        Ok(k)
    })?;
    crate::qwen4::fused::with_shared(|fused| f(fused, &kernels))
}

impl RowKernels {
    fn new(rows: usize) -> R<Self> {
        let chunk = chunk_of(rows);
        let memb: usize = std::env::var("TQ_VMEMB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        let source = format!(
            "{METAL_PREAMBLE}\n{METAL_QUANTIZED}\n{FUSED_SOURCE}\n#define TQ_ROWS {rows}\n#define TQ_KC {chunk}\n#define TQ_MEMB {memb}\n{ROWS_SOURCE}"
        );
        let library = format!("tachyon_qwen4_verify_{rows}");
        let kernel =
            |name: &str| tachyon_mlx::fused_kernel(&library, &source, name, MathMode::Safe);
        Ok(Self {
            rows,
            chunk,
            qmv: kernel("tachyon_v_qmv")?,
            gdn_proj: kernel("tachyon_v_gdn_proj")?,
            mix_down: kernel("tachyon_v_mix_down")?,
            mix_up: kernel("tachyon_v_mix_up")?,
            moe_route: kernel("tachyon_v_moe_route")?,
            moe_group: kernel("tachyon_v_moe_group")?,
            moe_gate_up: kernel("tachyon_v_moe_gate_up")?,
            moe_down: kernel("tachyon_v_moe_down")?,
            moe_combine: kernel("tachyon_v_moe_combine")?,
        })
    }

    fn chunks(&self) -> u32 {
        self.rows.div_ceil(self.chunk) as u32
    }

    /// `l.forward(x)` for `x` `[1, rows, in]`: each row has the bits of
    /// MLX's one-row `qmv_fast`; the weights are read once for every row.
    pub fn qmv(&self, l: &QuantLinear, x: &MlxArray) -> R<MlxArray> {
        self.qmv_arrays(&l.weight, &l.scales, biases(l)?, x)
    }

    pub fn qmv_arrays(
        &self,
        weight: &MlxArray,
        scales: &MlxArray,
        biases: &MlxArray,
        x: &MlxArray,
    ) -> R<MlxArray> {
        self.qmv_chunked(&self.qmv, self.chunk, weight, scales, biases, x)
    }

    fn qmv_chunked(
        &self,
        kernel: &FusedKernel,
        chunk: usize,
        weight: &MlxArray,
        scales: &MlxArray,
        biases: &MlxArray,
        x: &MlxArray,
    ) -> R<MlxArray> {
        let n = weight.shape()[0];
        let k = weight.shape()[1] * 8;
        let int = |v: usize| (v as i32).to_le_bytes();
        let mut out = kernel.launch(
            &[weight, scales, biases, x],
            &[bf16(vec![1, self.rows, n])],
            &pack(&[int(k), int(n), int(self.rows)]),
            [
                32 * self.rows.div_ceil(chunk) as u32,
                2 * n.div_ceil(8) as u32,
                1,
            ],
            [32, 2, 1],
        )?;
        Ok(out.remove(0))
    }

    /// [`Fused::gdn_proj`] for `x` `[1, rows, hidden]`.
    pub fn gdn_proj(&self, fused: &Fused, g: &GatedDeltaNet, x: &MlxArray) -> R<GdnProj> {
        let rows = g.conv_dim + g.value_dim + 2 * g.n_v;
        let tiles = rows.div_ceil(8) as u32;
        let (qkv, z, b, a) = (&g.in_proj_qkv, &g.in_proj_z, &g.in_proj_b, &g.in_proj_a);
        let hidden = qkv.weight.shape()[1] * 8;
        let int = |v: usize| (v as i32).to_le_bytes();
        let mut out = self.gdn_proj.launch(
            &[
                &qkv.weight,
                &qkv.scales,
                biases(qkv)?,
                &z.weight,
                &z.scales,
                biases(z)?,
                &b.weight,
                &b.scales,
                biases(b)?,
                &a.weight,
                &a.scales,
                biases(a)?,
                x,
            ],
            &[
                bf16(vec![1, self.rows, g.conv_dim]),
                bf16(vec![1, self.rows, g.n_v, g.dv]),
                bf16(vec![1, self.rows, g.n_v]),
                bf16(vec![1, self.rows, g.n_v]),
            ],
            &pack(&[
                int(hidden),
                int(g.conv_dim),
                int(g.value_dim),
                int(g.n_v),
                int(self.rows),
            ]),
            [32 * self.chunks(), 2 * tiles, 1],
            [32, 2, 1],
        )?;
        let _ = fused;
        let a = out.remove(3);
        let b = out.remove(2);
        let z = out.remove(1);
        Ok(GdnProj {
            qkv: out.remove(0),
            z,
            b,
            a,
        })
    }

    fn mix_params(&self, m: &GatedResidual) -> [u8; 24] {
        let int = |v: usize| (v as i32).to_le_bytes();
        let mut out = [0u8; 24];
        out[0..4].copy_from_slice(&int(m.d));
        out[4..8].copy_from_slice(&int(m.hc));
        out[8..12].copy_from_slice(&int(m.lowrank));
        out[12..16].copy_from_slice(&int(m.down.weight.shape()[0]));
        out[16..20].copy_from_slice(&m.norm.eps.to_le_bytes());
        out[20..24].copy_from_slice(&int(self.rows));
        out
    }

    /// [`Fused::mix`] for `normed` `[1, rows, hc * d]`: `(mixed, inject)`.
    pub fn mix(&self, m: &GatedResidual, normed: &MlxArray) -> R<(MlxArray, MlxArray)> {
        let rows = m.down.weight.shape()[0];
        let threads = (m.hc * m.d / 16) as u32;
        let params = self.mix_params(m);
        let mut down = self.mix_down.launch(
            &[&m.down.weight, &m.down.scales, biases(&m.down)?, normed],
            &[
                bf16(vec![1, self.rows, m.lowrank]),
                bf16(vec![1, self.rows, m.hc]),
            ],
            &params,
            [
                threads * self.rows.div_ceil(2) as u32,
                rows.div_ceil(DOWN_ROWS) as u32,
                1,
            ],
            [threads, 1, 1],
        )?;
        let inject = down.remove(1);
        let low = down.remove(0);
        let mut up = self.mix_up.launch(
            &[&m.up.weight, &m.up.scales, biases(&m.up)?, &low, normed],
            &[bf16(vec![1, self.rows, m.d])],
            &params,
            [
                32 * self.rows.div_ceil(UP_CHUNK) as u32,
                2 * m.d.div_ceil(2 * UP_COLS) as u32,
                1,
            ],
            [32, 2, 1],
        )?;
        Ok((up.remove(0), inject))
    }

    /// Grid rows for the active experts: at most one per pick.
    fn expert_cap(&self, m: &Moe) -> usize {
        let experts = m.gate.shape()[0];
        if rows_ablation() & (1 << 12) != 0 {
            return experts;
        }
        experts.min(self.rows * m.top_k)
    }

    fn moe_params(&self, m: &Moe) -> Vec<u8> {
        let int = |v: usize| (v as i32).to_le_bytes();
        pack(&[
            int(m.gate.shape()[1]),
            int(m.switch.gate.hidden),
            int(m.gate.shape()[0]),
            int(m.top_k),
            int(self.rows),
            int(self.expert_cap(m)),
        ])
    }

    /// [`Fused::moe`] for `x` `[1, rows, hidden]`, each row with the
    /// one-position bits: the routed experts are grouped, so an expert
    /// matrix is read once for every row that picked it.
    pub fn moe(&self, fused: &Fused, m: &Moe, x: &MlxArray) -> R<MlxArray> {
        let hidden = m.gate.shape()[1];
        let inner = m.switch.gate.hidden;
        let experts = m.gate.shape()[0];
        let rows = self.rows;
        let params = self.moe_params(m);
        let logits = self
            .moe_route
            .launch(
                &[&m.gate, x],
                &[MetalOutput {
                    shape: vec![rows, experts],
                    dtype: DType::F32,
                }],
                &params,
                [32 * (experts / ROUTE_ROWS) as u32, self.chunks(), 1],
                [32, 1, 1],
            )?
            .remove(0);
        let (idx, weight) = fused.moe_topk_many(m, &logits, rows)?;
        let level = (rows_ablation() >> 4) & 7;
        let stub = |a: &MlxArray| -> R<MlxArray> {
            // Timing-only: keep `a` in the graph, return zeros.
            let z = MlxArray::zeros(&[1, rows, hidden], DType::BF16)?;
            Ok(tachyon_mlx::depends(&[&z], &[a])?.remove(0))
        };
        if level == 1 {
            return stub(&weight);
        }
        let slots = m.top_k + 1;
        let mut grouped = self.moe_group.launch(
            &[&idx],
            &[
                MetalOutput {
                    shape: vec![experts + 2],
                    dtype: DType::U32,
                },
                MetalOutput {
                    shape: vec![rows * slots],
                    dtype: DType::U32,
                },
                MetalOutput {
                    shape: vec![experts + 1],
                    dtype: DType::U32,
                },
            ],
            &params,
            [1024, 1, 1],
            [1024, 1, 1],
        )?;
        let active = grouped.remove(2);
        let members = grouped.remove(1);
        let offsets = grouped.remove(0);
        let cap = self.expert_cap(m);
        if level == 2 {
            return stub(&members);
        }
        let (gate, up, down) = (&m.switch.gate.w, &m.switch.up.w, &m.switch.down.w);
        let shared = &m.shared;
        let mut mid = self.moe_gate_up.launch(
            &[
                &gate.weight,
                &gate.scales,
                biases(gate)?,
                &up.weight,
                &up.scales,
                biases(up)?,
                &shared.gate.weight,
                &shared.gate.scales,
                biases(&shared.gate)?,
                &shared.up.weight,
                &shared.up.scales,
                biases(&shared.up)?,
                &m.shared_gate.weight,
                &m.shared_gate.scales,
                biases(&m.shared_gate)?,
                &offsets,
                &members,
                &active,
                x,
            ],
            &[bf16(vec![rows * slots, inner]), bf16(vec![rows])],
            &params,
            [
                32 * (inner / (2 * GATE_UP_ROWS)) as u32,
                2 * (cap + 2) as u32,
                1,
            ],
            [32, 2, 1],
        )?;
        let share = mid.remove(1);
        let act = mid.remove(0);
        if level == 3 {
            return stub(&act);
        }
        let routed = self
            .moe_down
            .launch(
                &[
                    &down.weight,
                    &down.scales,
                    biases(down)?,
                    &shared.down.weight,
                    &shared.down.scales,
                    biases(&shared.down)?,
                    &offsets,
                    &members,
                    &active,
                    &act,
                ],
                &[bf16(vec![rows * slots, hidden])],
                &params,
                [
                    32 * (hidden / (2 * MOE_COLS)) as u32,
                    2 * (cap + 1) as u32,
                    1,
                ],
                [32, 2, 1],
            )?
            .remove(0);
        if level == 4 {
            return stub(&routed);
        }
        let mut out = self.moe_combine.launch(
            &[&routed, &weight, &share],
            &[bf16(vec![1, rows, hidden])],
            &params,
            [hidden as u32, rows as u32, 1],
            [256.min(hidden) as u32, 1, 1],
        )?;
        let _ = (MOE_EXPERTS, MOE_TOP_K);
        Ok(out.remove(0))
    }
}

/// Whether [`RowKernels::qmv`] reproduces `l.forward` row by row: MLX takes
/// `qmv_fast` for one row when the input is a multiple of 512 and the output
/// of 8.
pub(crate) fn rows_qmv_supported(l: &QuantLinear) -> bool {
    qmv_rows_supported(l) && l.weight.shape()[0].is_multiple_of(8)
}

/// `l.forward(x)` for `x` `[1, rows, in]`, each row with the one-row bits.
fn linear_rows(rk: &RowKernels, l: &QuantLinear, x: &MlxArray) -> R<MlxArray> {
    if rows_qmv_supported(l) {
        return rk.qmv(l, x);
    }
    let rows = rk.rows;
    let outs = (0..rows)
        .map(|i| l.forward(&row_of(x, i)?.contiguous()?))
        .collect::<R<Vec<_>>>()?;
    concat_rows(&outs)
}

#[cfg(test)]
pub(crate) static ROWS_PASSES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

impl Model {
    /// Whether [`Self::verify_fused_rows`] covers this model: the fused decode
    /// step's kernels, hyper-connection mixers within the row kernels' reach
    /// and no ablation projection.
    pub(super) fn fused_rows_supported(&self) -> bool {
        self.fused
            && mixer_pair_supported(&self.mixer)
            && self.layers.iter().all(|l| {
                l.ablation.is_none()
                    && mixer_pair_supported(&l.attn_hyper)
                    && mixer_pair_supported(&l.mlp_hyper)
            })
    }

    /// [`Self::verify`] for 3 to 16 positions: every layer runs the rows
    /// kernels over all positions at once, so a weight matrix is read once
    /// per layer rather than once per position.
    pub(super) fn verify_fused_rows(&self, cache: &mut Cache, ids: &[u32]) -> R<Verified> {
        #[cfg(test)]
        ROWS_PASSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let rows = ids.len();
        let offset = cache.len;
        let host: Vec<i32> = ids.iter().map(|&v| v as i32).collect();
        let h = self.embed.forward(&i32_array(&[1, rows], &host)?)?;
        let mut state = HyperState {
            hyper: tile_last(&h, 1, rows, self.cfg.hidden, self.cfg.hc)?,
            pending: None,
        };
        let mut partial: Vec<Vec<LayerCache>> = (1..rows)
            .map(|_| Vec::with_capacity(self.layers.len()))
            .collect();
        let (logits, hidden) = with_rows(rows, |fused, rk| {
            for (index, layer) in self.layers.iter().enumerate() {
                let (next, before) = layer.forward_verify(
                    fused,
                    rk,
                    state,
                    ids,
                    &mut cache.layers[index],
                    offset,
                )?;
                state = next;
                for (i, b) in before.into_iter().enumerate() {
                    partial[i].push(b);
                }
            }
            let (hidden, normed) = match state.pending.take() {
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
            let logits = if rows_ablation() & 8 != 0 {
                let z = MlxArray::zeros(&[1, rows, self.embed.weight.shape()[0]], DType::BF16)?;
                tachyon_mlx::depends(&[&z], &[&mixed])?.remove(0)
            } else {
                self.head_rows(rk, &mixed)?
            };
            Ok((logits, hidden))
        })?;
        cache.len = offset + rows;
        let partial = partial
            .into_iter()
            .enumerate()
            .map(|(i, layers)| Cache {
                layers,
                len: offset + i + 1,
            })
            .collect();
        Ok(Verified {
            logits,
            hidden,
            partial,
        })
    }

    /// The LM head on `mixed` `[1, rows, d]`.
    fn head_rows(&self, rk: &RowKernels, mixed: &MlxArray) -> R<MlxArray> {
        match &self.lm_head {
            Some(head) => linear_rows(rk, head, mixed),
            None => {
                let e = &self.embed;
                let k = e.weight.shape()[1] * 8;
                let n = e.weight.shape()[0];
                let ok = e.bits == 4
                    && e.group_size == 64
                    && e.mode == "affine"
                    && e.scales.dtype() == "bfloat16"
                    && e.biases.as_ref().is_some_and(|b| b.dtype() == "bfloat16")
                    && k.is_multiple_of(512)
                    && n.is_multiple_of(8);
                if let (true, Some(b)) = (ok, e.biases.as_ref()) {
                    return rk.qmv_arrays(&e.weight, &e.scales, b, mixed);
                }
                let outs = (0..rk.rows)
                    .map(|i| self.head(&row_of(mixed, i)?.contiguous()?))
                    .collect::<R<Vec<_>>>()?;
                concat_rows(&outs)
            }
        }
    }
}

impl DecoderLayer {
    /// [`Self::forward_fused`] for `ids.len()` consecutive positions carried
    /// as one `[1, rows, ...]` state: the new state and, for every position
    /// but the last, the layer cache after it.
    pub(super) fn forward_verify(
        &self,
        fused: &Fused,
        rk: &RowKernels,
        state: HyperState,
        ids: &[u32],
        cache: &mut LayerCache,
        offset: usize,
    ) -> R<(HyperState, Vec<LayerCache>)> {
        let rows = ids.len();
        let mut before: Vec<LayerCache> = (0..rows - 1).map(|_| LayerCache::default()).collect();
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
                let st = cache.ple.as_mut().expect("PLE layer has a PLE cache");
                let mut added = Vec::with_capacity(rows);
                for i in 0..rows {
                    added.push(ple.forward_cached(&row_of(&h, i)?, &ids[i..i + 1], 1, 1, st)?);
                    if i + 1 < rows {
                        before[i].ple = Some(st.try_clone()?);
                    }
                }
                let h = h.add(&concat_rows(&added)?)?;
                let normed = fused.norm(&self.attn_hyper, &h)?;
                (h, normed)
            }
        };
        let (x, inject) = rk.mix(&self.attn_hyper, &normed)?;
        crate::qwen4::dflash::put_aux(self.index, &x);
        let abl = rows_ablation();
        let x = match &self.mixer {
            Mixer::Linear(_) if abl & 2 != 0 => x,
            Mixer::Full(_) if abl & 4 != 0 => x,
            Mixer::Linear(gdn) => {
                let st = cache.gdn.as_mut().expect("linear layer has a GDN cache");
                gdn.forward_verify(fused, rk, &x, st, &mut before)?
            }
            Mixer::Full(attn) => {
                let kv = cache.kv.as_mut().expect("full layer has a KV cache");
                attn.forward_verify(rk, &x, kv, offset, &mut before)?
            }
        };
        let (after, normed) = fused.inject_norm(&self.mlp_hyper, &h, &x, &inject)?;
        let (xm, im) = rk.mix(&self.mlp_hyper, &normed)?;
        let y = if abl & 1 != 0 {
            xm.try_clone()?
        } else if self.mlp_fused {
            rk.moe(fused, &self.mlp, &xm)?
        } else {
            let outs = (0..rows)
                .map(|i| self.mlp.forward(&row_of(&xm, i)?, 1, 1))
                .collect::<R<Vec<_>>>()?;
            concat_rows(&outs)?
        };
        Ok((
            HyperState {
                hyper: after,
                pending: Some((y, im)),
            },
            before,
        ))
    }
}

impl GatedDeltaNet {
    /// [`Self::forward_fused`] for `x` `[1, rows, hidden]`: the projections,
    /// the conv over the rows, the recurrence over all rows in one dispatch
    /// (its per-step arithmetic is the one-row step's) and the out-norm. The
    /// state after each row but the last goes to `before` as lazy graph nodes
    /// that run only if a rejected draft reads them.
    fn forward_verify(
        &self,
        fused: &Fused,
        rk: &RowKernels,
        x: &MlxArray,
        st: &mut GdnState,
        before: &mut [LayerCache],
    ) -> R<MlxArray> {
        let rows = rk.rows;
        let recurrent_f32 = st
            .recurrent
            .as_ref()
            .is_none_or(|state| state.dtype() == "float32");
        if !(self.fused && recurrent_f32 && crate::qwen4::gdn::metal_recurrence()) {
            let mut ys = Vec::with_capacity(rows);
            for i in 0..rows {
                let xi = row_of(x, i)?.contiguous()?;
                ys.push(if self.fused && recurrent_f32 {
                    self.forward_fused(fused, &xi, st)?
                } else {
                    self.forward_cached(&xi, 1, 1, st)?
                });
                if i + 1 < rows {
                    before[i].gdn = Some(st.try_clone()?);
                }
            }
            return concat_rows(&ys);
        }
        let conv = match st.conv.take() {
            Some(state) => state,
            None => MlxArray::zeros(&[1, self.conv_kernel - 1, self.conv_dim], DType::BF16)?,
        };
        let state = match st.recurrent.take() {
            Some(state) => state,
            None => MlxArray::zeros(&[1, self.n_v, self.dv, self.dk], DType::F32)?,
        };
        let lvl = (rows_ablation() >> 8) & 7;
        let stub = |a: &MlxArray| -> R<MlxArray> {
            let z = MlxArray::zeros(&[1, rows, x.shape()[2]], DType::BF16)?;
            Ok(tachyon_mlx::depends(&[&z], &[a])?.remove(0))
        };
        let proj = rk.gdn_proj(fused, self, x)?;
        if lvl == 1 {
            return stub(&proj.qkv);
        }
        let pre = fused.gdn_pre_rows(self, &proj.qkv, &proj.b, &proj.a, &conv, 1, rows)?;
        if lvl == 2 {
            return stub(&pre.q);
        }
        let gdn = |s: usize| {
            crate::qwen4::gdn::with_shared(|kernel| {
                kernel.forward(
                    &pre.q, &pre.k, &pre.v, &pre.g, &pre.beta, &state, 1, s, self.n_k, self.n_v,
                    self.dk, self.dv,
                )
            })
        };
        let (y, next) = gdn(rows)?;
        if lvl == 3 {
            return stub(&y);
        }
        let taps = self.conv_kernel;
        let full = tachyon_mlx::concatenate(&[&conv, &proj.qkv], 1)?;
        for (i, b) in before.iter_mut().enumerate() {
            // The conv input rows `i + 1 .. i + taps` are the state after
            // position `i`; the recurrence after it is the first `i + 1`
            // steps of the same kernel.
            let kept = full
                .slice(
                    &[0, i as i32 + 1, 0],
                    &[1, (i + taps) as i32, self.conv_dim as i32],
                    &[1, 1, 1],
                )?
                .contiguous()?;
            b.gdn = Some(GdnState {
                conv: Some(kept),
                recurrent: Some(gdn(i + 1)?.1),
            });
        }
        st.conv = Some(pre.conv);
        st.recurrent = Some(next);
        let flat = fused.gdn_out(self, &y, &proj.z)?;
        linear_rows(rk, &self.out_proj, &flat)
    }
}

impl Attention {
    /// [`Self::forward_cached`] with `s == 1` for `x` `[1, rows, hidden]`:
    /// the projections, norms, rope and cache append run once for every row,
    /// and each row attends as a one-row query over its own key prefix, the
    /// configuration of the decode step (a causal mask over the rows changes
    /// the first rows' bits where MLX switches kernels). The attention cache
    /// after each row but the last goes to `before` as a mark.
    ///
    /// With the QSA indexer every row selects over the indexer cache as of
    /// that row and past the key budget attends over its picked keys.
    fn forward_verify(
        &self,
        rk: &RowKernels,
        x: &MlxArray,
        kv: &mut KvCache,
        offset: usize,
        before: &mut [LayerCache],
    ) -> R<MlxArray> {
        let rows = rk.rows;
        let mut index_before: Vec<IndexerCache> = Vec::new();
        let mut sels: Vec<Option<crate::qwen4::qsa::Selection>> = Vec::new();
        if let Some(indexer) = &self.indexer {
            for i in 0..rows {
                let xi = row_of(x, i)?.contiguous()?;
                sels.push(indexer.select(&xi, 1, 1, &mut kv.indexer, offset + i)?);
                if i + 1 < rows {
                    index_before.push(kv.indexer.try_clone()?);
                }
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
        let pos = offset as i32;
        let q = q.rope(self.rope_dim as i32, false, Some(self.rope_theta), 1.0, pos)?;
        let k = k.rope(self.rope_dim as i32, false, Some(self.rope_theta), 1.0, pos)?;
        let (keys, values) = kv.append(&k, &v)?;
        // Nothing reads the indexer cache below the budget: keep its graph
        // from growing, as `forward_cached` does, by evaluating it with this
        // attention.
        let deps = kv.indexer.arrays();
        let keys = if self.indexer.is_some() && !deps.is_empty() && sels.iter().all(Option::is_none)
        {
            tachyon_mlx::depends(&[&keys], &deps)?.remove(0)
        } else {
            keys
        };
        let (hq, hkv, hd) = (
            self.n_heads as i32,
            self.n_kv_heads as i32,
            self.head_dim as i32,
        );
        let mut outs = Vec::with_capacity(rows);
        for i in 0..rows {
            let n = (offset + i + 1) as i32;
            let kr = keys.slice(&[0, 0, 0, 0], &[1, hkv, n, hd], &[1, 1, 1, 1])?;
            let vr = values.slice(&[0, 0, 0, 0], &[1, hkv, n, hd], &[1, 1, 1, 1])?;
            let qr = q.slice(
                &[0, 0, i as i32, 0],
                &[1, hq, i as i32 + 1, hd],
                &[1, 1, 1, 1],
            )?;
            outs.push(match sels.get(i).and_then(Option::as_ref) {
                Some(sel) => crate::qwen4::qsa::attend(&qr, &kr, &vr, sel, self.scale)?,
                None => qr.scaled_dot_product_attention(&kr, &vr, self.scale, None, "")?,
            });
        }
        for (i, b) in before.iter_mut().enumerate() {
            b.kv = Some(KvCache::mark_at(
                offset + i + 1,
                index_before
                    .get(i)
                    .map(IndexerCache::try_clone)
                    .transpose()?
                    .unwrap_or_default(),
            ));
        }
        drop((keys, values));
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

mod batch;

#[cfg(test)]
mod model_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::config::OutputGate;
    use crate::qwen4::fused::moe_supported;
    use crate::qwen4::fused::tests::{
        Rng, gdn_layer, linear, mismatches, mixer, moe_layer, rand_bf16,
    };

    const COUNTS: [usize; 8] = [3, 4, 5, 7, 8, 9, 12, 16];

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

    /// Each row of `qmv` is MLX's one-row product, for the projection shapes
    /// of the model.
    #[test]
    fn rows_qmv_matches_one_row_products() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(5);
        for (n, k) in [
            (640usize, 2048usize),
            (512, 2048),
            (8192, 2048),
            (2048, 4096),
            (4096, 2048),
        ] {
            let l = linear(&mut rng, n, k);
            for &rows in &COUNTS {
                let x = rand_bf16(&[1, rows, k], &mut rng, -3.0, 3.0);
                let got = with_rows(rows, |_, rk| rk.qmv(&l, &x)).unwrap();
                for r in 0..rows {
                    let want = l.forward(&row(&x, r)).unwrap();
                    assert_eq!(
                        mismatches(&row(&got, r), &want),
                        0,
                        "n {n} rows {rows} row {r}"
                    );
                }
            }
        }
    }

    #[test]
    fn rows_gdn_proj_matches_one_position() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(7);
        let layer = gdn_layer(&mut rng, OutputGate::Silu);
        for &rows in &COUNTS {
            let x = rand_bf16(&[1, rows, 2048], &mut rng, -2.0, 2.0);
            with_rows(rows, |fused, rk| {
                let got = rk.gdn_proj(fused, &layer, &x)?;
                for r in 0..rows {
                    let one = fused.gdn_proj(&layer, &row(&x, r))?;
                    assert_eq!(mismatches(&row(&got.qkv, r), &one.qkv), 0, "qkv {rows}/{r}");
                    assert_eq!(mismatches(&row(&got.z, r), &one.z), 0, "z {rows}/{r}");
                    assert_eq!(mismatches(&row(&got.b, r), &one.b), 0, "b {rows}/{r}");
                    assert_eq!(mismatches(&row(&got.a, r), &one.a), 0, "a {rows}/{r}");
                }
                Ok(())
            })
            .unwrap();
        }
    }

    #[test]
    fn rows_mix_matches_one_position() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(11);
        for combine in [true, false] {
            let m = mixer(&mut rng, combine);
            for &rows in &COUNTS {
                let spread = [0.05f32, 1.0, 12.0][rows % 3];
                let normed = rand_bf16(&[1, rows, 4 * 2048], &mut rng, -spread, spread);
                with_rows(rows, |fused, rk| {
                    let (mixed, inject) = rk.mix(&m, &normed)?;
                    for r in 0..rows {
                        let (wm, wi) = fused.mix(&m, &row(&normed, r))?;
                        assert_eq!(
                            mismatches(&row(&mixed, r), &wm),
                            0,
                            "mixed combine {combine} {rows}/{r}"
                        );
                        if combine {
                            assert_eq!(mismatches(&row(&inject, r), &wi), 0, "inject {rows}/{r}");
                        }
                    }
                    Ok(())
                })
                .unwrap();
            }
        }
    }

    /// Rows that share experts, rows that share none and identical rows give
    /// each row the one-position bits.
    #[test]
    fn rows_moe_matches_one_position() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let mut rng = Rng(13);
        let moe = moe_layer(&mut rng, 256, true);
        assert!(moe_supported(&moe));
        for &rows in &COUNTS {
            for (trial, spread) in [0.05f32, 1.0, 4.0].into_iter().enumerate() {
                let mut x = rand_bf16(&[1, rows, 2048], &mut rng, -spread, spread);
                if trial == 2 {
                    let a = row(&x, 0);
                    let copies: Vec<&MlxArray> = (0..rows).map(|_| &a).collect();
                    x = tachyon_mlx::concatenate(&copies, 1).unwrap();
                }
                with_rows(rows, |fused, rk| {
                    let got = rk.moe(fused, &moe, &x)?;
                    for r in 0..rows {
                        let want = fused.moe(&moe, &row(&x, r))?;
                        assert_eq!(
                            mismatches(&row(&got, r), &want),
                            0,
                            "moe rows {rows} trial {trial} row {r}"
                        );
                    }
                    Ok(())
                })
                .unwrap();
            }
        }
    }
}
