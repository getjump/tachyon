//! Exact speculative decoding: the MTP draft head and the verification of
//! drafted tokens.
//!
//! [`Model::verify`] runs K positions layer by layer and gives every position
//! the bits of the one-position decode step ([`Model::forward_cached`] with
//! one id), so accepting a draft never changes the output: greedy decoding with
//! drafts emits the tokens of plain greedy decoding.
//!
//! [`Mtp`] is the checkpoint's multi-token-prediction layer (vLLM's
//! `Qwen4ExpMTP`): `fc_hidden(norm(H))` per stream plus
//! `fc_embedding(norm(embed(token)))`, one full-attention decoder layer with
//! its own KV cache, the final mixer of the head and the model's LM head. `H`
//! are the main model's streams before its final mixer at the previous
//! position, `token` the token at this one. Its weights are converted offline
//! to 4-bit; drafts need no exactness.

use std::path::Path;

use tachyon_core::Error;
use tachyon_mlx::MlxArray;

use crate::load::{SanitizeOptions, load_dir, sanitize};

use super::cache::{Cache, GdnState, KvCache, LayerCache};
use super::config::Qwen4Config;
use super::fused::{Fused, mixer_pair_supported, qmv_rows_supported};
use super::layers::{
    Attention, DecoderLayer, GatedDeltaNet, GatedResidual, HyperState, Mixer, RmsNorm, StepToken,
    inject_hyper,
};
use super::model::Model;
use super::ops::{reshape, tile_last};
use super::weights::{Loader, QuantLinear, i32_array};

mod verify_rows;

type R<T> = Result<T, Error>;

/// Which verification path [`Model::verify_via`] takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VerifyPath {
    /// The default choice of [`Model::verify`].
    Auto,
    /// K one-position steps layer by layer.
    Serial,
    /// The two-row pair path (K = 2).
    Pair,
    /// The fused K-row kernels (K = 3..=16).
    Rows,
}

/// What [`Model::verify`] produces for K positions.
pub struct Verified {
    /// `[1, K, vocab]`.
    pub logits: MlxArray,
    /// The streams before the final mixer, `[1, K, hc * d]`.
    pub hidden: MlxArray,
    /// `partial[i]` is the cache after positions `0..=i`, for `i < K - 1`, as a
    /// [`Cache::mark`] of the cache passed in (which ends after all K): restore
    /// one with [`Cache::rollback`].
    pub partial: Vec<Cache>,
}

impl Model {
    /// Whether [`Self::verify`] can run this model.
    pub fn verify_supported(&self) -> bool {
        self.fused
    }

    /// Run `ids` as consecutive positions after `cache`, each with the bits of
    /// the one-position decode step.
    pub fn verify(&self, cache: &mut Cache, ids: &[u32]) -> R<Verified> {
        self.verify_via(VerifyPath::Auto, cache, ids)
    }

    /// [`Self::verify`] on a chosen path (benchmarks and A/B tests).
    pub fn verify_via(&self, path: VerifyPath, cache: &mut Cache, ids: &[u32]) -> R<Verified> {
        let k = ids.len();
        if k == 0 {
            return Err(Error::InvalidConfig("nothing to verify".into()));
        }
        if !self.fused {
            return Err(Error::InvalidConfig(
                "verification needs the fused decode path".into(),
            ));
        }
        let auto = path == VerifyPath::Auto && verify_rows();
        if k == 2 && (auto || path == VerifyPath::Pair) {
            return self.verify_pair(cache, ids[0], StepToken::Host(&ids[1..]));
        }
        let min = if path == VerifyPath::Rows { 2 } else { verify_rows::MIN_ROWS };
        if (min..=verify_rows::MAX_ROWS).contains(&k)
            && (auto || path == VerifyPath::Rows)
            && self.fused_rows_supported()
        {
            return self.verify_fused_rows(cache, ids);
        }
        let offset = cache.len;
        let mut states = Vec::with_capacity(k);
        for &id in ids {
            let h = self.embed.forward(&i32_array(&[1, 1], &[id as i32])?)?;
            states.push(HyperState {
                hyper: tile_last(&h, 1, 1, self.cfg.hidden, self.cfg.hc)?,
                pending: None,
            });
        }
        let mut partial: Vec<Vec<LayerCache>> = (1..k).map(|_| Vec::new()).collect();
        let (mixed, hidden) = super::fused::with_shared(|fused| {
            for (index, layer) in self.layers.iter().enumerate() {
                let lc = &mut cache.layers[index];
                let mut next = Vec::with_capacity(k);
                for (i, state) in states.drain(..).enumerate() {
                    next.push(layer.forward_fused(
                        fused,
                        state,
                        StepToken::Host(&ids[i..i + 1]),
                        lc,
                        offset + i,
                    )?);
                    if i + 1 < k {
                        partial[i].push(lc.mark()?);
                    }
                }
                states = next;
            }
            let mut mixed = Vec::with_capacity(k);
            let mut hidden = Vec::with_capacity(k);
            for state in states.drain(..) {
                let (h, normed) = match state.pending {
                    Some((x, inject)) => {
                        fused.inject_norm(&self.mixer, &state.hyper, &x, &inject)?
                    }
                    None => {
                        let normed = fused.norm(&self.mixer, &state.hyper)?;
                        (state.hyper, normed)
                    }
                };
                mixed.push(fused.mix(&self.mixer, &normed)?.0);
                hidden.push(h);
            }
            Ok((mixed, hidden))
        })?;
        let logits = mixed
            .iter()
            .map(|row| self.head(row))
            .collect::<R<Vec<_>>>()?;
        cache.len = offset + k;
        let partial = partial
            .into_iter()
            .enumerate()
            .map(|(i, layers)| Cache {
                layers,
                len: offset + i + 1,
            })
            .collect();
        Ok(Verified {
            logits: concat_rows(&logits)?,
            hidden: concat_rows(&hidden)?,
            partial,
        })
    }

    /// [`Self::verify`] of `[next, draft]` where `draft` is a one-element u32
    /// array that may still be on the device: the verification is submitted
    /// before the draft is read. The cache's n-gram history holds the draft as
    /// a lazy token until [`Cache::resolve_lazy`].
    pub fn verify_draft(&self, cache: &mut Cache, next: u32, draft: &MlxArray) -> R<Verified> {
        if !self.device_step_supported() {
            return Err(Error::InvalidConfig(
                "a device draft needs the device decode step".into(),
            ));
        }
        self.verify_pair(cache, next, StepToken::Device(draft))
    }

    /// [`Self::verify`] of two positions carried as one `[1, 2, ...]` state:
    /// every kernel that reads weights reads them once for both rows.
    fn verify_pair(&self, cache: &mut Cache, first: u32, second: StepToken<'_>) -> R<Verified> {
        let offset = cache.len;
        let ids = match second {
            StepToken::Host(rest) => i32_array(&[1, 2], &[first as i32, rest[0] as i32])?,
            StepToken::Device(token) => tachyon_mlx::concatenate(
                &[
                    &i32_array(&[1, 1], &[first as i32])?.astype(tachyon_core::DType::U32)?,
                    &reshape(token, &[1, 1])?,
                ],
                1,
            )?,
        };
        let h = self.embed.forward(&ids)?;
        let mut state = HyperState {
            hyper: tile_last(&h, 1, 2, self.cfg.hidden, self.cfg.hc)?,
            pending: None,
        };
        let mut before = Vec::with_capacity(self.layers.len());
        let (logits, hidden) = super::fused::with_shared(|fused| {
            for (index, layer) in self.layers.iter().enumerate() {
                let (next, layer_before) = layer.forward_pair(
                    fused,
                    state,
                    first,
                    second,
                    &mut cache.layers[index],
                    offset,
                )?;
                state = next;
                before.push(layer_before);
            }
            let (hidden, normed) = match state.pending {
                Some((x, inject)) => fused.inject_norm(&self.mixer, &state.hyper, &x, &inject)?,
                None => {
                    let normed = fused.norm(&self.mixer, &state.hyper)?;
                    (state.hyper, normed)
                }
            };
            let mixed = mix_pair(fused, &self.mixer, &normed)?.0;
            let logits = match &self.lm_head {
                Some(head) if ablation() & 8 != 0 => {
                    let l0 = head.forward(&row_of(&mixed, 0)?.contiguous()?)?;
                    pair_of(&l0, &l0)?
                }
                Some(head) => linear_pair(fused, head, &mixed)?,
                None => concat_rows(&[
                    self.head(&row_of(&mixed, 0)?)?,
                    self.head(&row_of(&mixed, 1)?)?,
                ])?,
            };
            Ok((logits, hidden))
        })?;
        cache.len = offset + 2;
        Ok(Verified {
            logits,
            hidden,
            partial: vec![Cache {
                layers: before,
                len: offset + 1,
            }],
        })
    }
}

/// The greedy token of every row of `[1, S, vocab]` logits, read in one sync.
pub fn argmax_rows(logits: &MlxArray) -> R<Vec<u32>> {
    let shape = logits.shape();
    if shape.len() != 3 || shape[0] != 1 {
        return Err(Error::Mlx(format!("expected [1, S, vocab], got {shape:?}")));
    }
    let (s, vocab) = (shape[1] as i32, shape[2] as i32);
    let mut picks = Vec::with_capacity(s as usize);
    for row in 0..s {
        let r = logits.slice(&[0, row, 0], &[1, row + 1, vocab], &[1, 1, 1])?;
        picks.push(r.argmax()?.reshape(&[1])?);
    }
    let refs: Vec<&MlxArray> = picks.iter().collect();
    let all = if refs.len() == 1 {
        picks.remove(0)
    } else {
        tachyon_mlx::concatenate(&refs, 0)?
    };
    Ok(all.to_vec_i32()?.into_iter().map(|v| v as u32).collect())
}

fn concat_rows(rows: &[MlxArray]) -> R<MlxArray> {
    if rows.len() == 1 {
        return rows[0].try_clone();
    }
    let refs: Vec<&MlxArray> = rows.iter().collect();
    tachyon_mlx::concatenate(&refs, 1)
}

/// The MTP head's own state: the KV cache of its layer.
pub struct MtpCache {
    layer: LayerCache,
    pub len: usize,
}

impl MtpCache {
    pub fn try_clone(&self) -> R<Self> {
        Ok(Self {
            layer: self.layer.try_clone()?,
            len: self.len,
        })
    }

    /// Drop every position from `len` on.
    pub fn truncate(&mut self, len: usize) -> R<()> {
        if len >= self.len {
            return Ok(());
        }
        if let Some(kv) = &mut self.layer.kv {
            kv.truncate(len);
        }
        self.len = len;
        Ok(())
    }
}

pub struct Mtp {
    norm_embedding: RmsNorm,
    norm_hidden: RmsNorm,
    fc_embedding: QuantLinear,
    fc_hidden: QuantLinear,
    layer: DecoderLayer,
    mixer: GatedResidual,
    hc: usize,
    d: usize,
}

impl Mtp {
    /// Load the converted head from `dir` (`model.safetensors` plus
    /// `MTP.json` naming the main-model layer index its layer is stored as).
    pub fn load(dir: impl AsRef<Path>, cfg: &Qwen4Config) -> R<Self> {
        let dir = dir.as_ref();
        let meta = std::fs::read_to_string(dir.join("MTP.json"))
            .map_err(|e| Error::Io(format!("MTP.json: {e}")))?;
        let index = meta
            .split("\"layer\":")
            .nth(1)
            .and_then(|rest| {
                rest.trim_start()
                    .split(|c: char| !c.is_ascii_digit())
                    .next()
                    .and_then(|v| v.parse::<usize>().ok())
            })
            .ok_or_else(|| Error::InvalidConfig("MTP.json has no layer index".into()))?;
        if cfg.ple_at(index).is_some() {
            return Err(Error::InvalidConfig(format!(
                "MTP layer slot {index} has a PLE in this config"
            )));
        }
        let store = load_dir(dir).map_err(|e| Error::Io(format!("mtp: {e}")))?;
        let map = sanitize(&store, &SanitizeOptions::default())
            .map_err(|e| Error::Io(format!("mtp sanitize: {e}")))?;
        let l = Loader::new(&store, &map);
        let mut layer = DecoderLayer::load(&l, index, cfg)?;
        let super::layers::Mixer::Full(attn) = &mut layer.mixer else {
            return Err(Error::InvalidConfig(format!(
                "MTP layer slot {index} is not full attention"
            )));
        };
        // Drafts need no exactness, and `MtpCache::truncate` cuts only the
        // attention keys: the head stays dense at every length.
        attn.indexer = None;
        Ok(Self {
            norm_embedding: RmsNorm::load(&l, "mtp.pre_fc_norm_embedding", cfg.eps, None)?,
            norm_hidden: RmsNorm::load(
                &l,
                "mtp.pre_fc_norm_hidden",
                cfg.eps,
                mtp_norm_group(cfg.hidden),
            )?,
            fc_embedding: l.linear("mtp.fc_embedding", &cfg.quant)?,
            fc_hidden: l.linear("mtp.fc_hidden", &cfg.quant)?,
            layer,
            mixer: GatedResidual::load(&l, "mtp.hyper_connection_mixer", cfg, false)?,
            hc: cfg.hc,
            d: cfg.hidden,
        })
    }

    pub fn new_cache(&self) -> MtpCache {
        MtpCache {
            layer: LayerCache {
                kv: Some(KvCache::default()),
                gdn: None,
                ple: None,
            },
            len: 0,
        }
    }

    /// Draft logits of the last of S consecutive positions, `[1, 1, vocab]`,
    /// and the head's output streams `[1, S, hc * d]`: `hidden` holds the
    /// main model's streams of the position before each, `ids` the token at
    /// each. Every position enters the head's KV cache.
    pub fn forward(
        &self,
        model: &Model,
        cache: &mut MtpCache,
        hidden: &MlxArray,
        ids: &[u32],
    ) -> R<(MlxArray, MlxArray)> {
        let s = ids.len();
        if s == 0 {
            return Err(Error::InvalidConfig("empty MTP input".into()));
        }
        let host: Vec<i32> = ids.iter().map(|&v| v as i32).collect();
        let emb = model.embed.forward(&i32_array(&[1, s], &host)?)?;
        let e = self
            .fc_embedding
            .forward(&self.norm_embedding.forward(&emb)?)?;
        let h = self.norm_hidden.forward(hidden)?;
        let h = self
            .fc_hidden
            .forward(&reshape(&h, &[1, s, self.hc, self.d])?)?;
        let h = h.add(&reshape(&e, &[1, s, 1, self.d])?)?;
        let h = reshape(&h, &[1, s, self.hc * self.d])?;
        let offset = cache.len;
        let (mixed, streams) = if s == 1 && model.fused {
            super::fused::with_shared(|fused| {
                let state = self.layer.forward_fused(
                    fused,
                    HyperState {
                        hyper: h,
                        pending: None,
                    },
                    StepToken::Host(ids),
                    &mut cache.layer,
                    offset,
                )?;
                let (x, inject) = state
                    .pending
                    .ok_or_else(|| Error::Mlx("MTP layer left no injection".into()))?;
                let (streams, normed) =
                    fused.inject_norm(&self.mixer, &state.hyper, &x, &inject)?;
                Ok((fused.mix(&self.mixer, &normed)?.0, streams))
            })?
        } else if s == 2 && model.fused {
            super::fused::with_shared(|fused| {
                let (state, _) = self.layer.forward_pair(
                    fused,
                    HyperState {
                        hyper: h,
                        pending: None,
                    },
                    ids[0],
                    StepToken::Host(&ids[1..]),
                    &mut cache.layer,
                    offset,
                )?;
                let (x, inject) = state
                    .pending
                    .ok_or_else(|| Error::Mlx("MTP layer left no injection".into()))?;
                let (streams, normed) =
                    fused.inject_norm(&self.mixer, &state.hyper, &x, &inject)?;
                Ok((mix_pair(fused, &self.mixer, &normed)?.0, streams))
            })?
        } else {
            let streams = self
                .layer
                .forward_cached(&h, ids, 1, s, &mut cache.layer, offset)?;
            (self.mixer.forward(&streams, 1, s)?.0, streams)
        };
        cache.len = offset + s;
        let last = if s == 1 {
            mixed
        } else {
            mixed.slice(
                &[0, s as i32 - 1, 0],
                &[1, s as i32, self.d as i32],
                &[1, 1, 1],
            )?
        };
        Ok((model.head(&last)?, streams))
    }
}

/// The hidden norm runs per stream (`TACHYON_MTP_NORM=full` for one norm over
/// all streams): on the golden prompt per-stream drafts are accepted more
/// often with the bf16 head, 0.890 against 0.858.
fn mtp_norm_group(hidden: usize) -> Option<usize> {
    match std::env::var("TACHYON_MTP_NORM").as_deref() {
        Ok("full") => None,
        _ => Some(hidden),
    }
}

/// `TACHYON_VERIFY_ROWS=0` verifies one position at a time through the decode
/// step (the reference for the pairwise kernels).
fn verify_rows() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TACHYON_VERIFY_ROWS").map_or(true, |v| v != "0"))
}

/// Timing-only ablation of the pair path: bit 1 MoE, 2 mixer, 4 PLE, 8 head,
/// 16 GDN, 32 attention compute the first row only and repeat it; 64 runs MoE
/// as two one-row calls. Results are wrong while set.
pub static PAIR_ABLATION: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Timing-only ablation of the fused rows path: bit 1 skips the MoE, 2 the
/// GDN mixers, 4 the attention mixers, 8 the LM head (zeros), bits 4..6 stop
/// the MoE after a stage, bits 8..10 stop the GDN mixer after a stage. Results
/// are wrong while set. Bit 12 (4096) is not an ablation: it disables the
/// active-expert grid compaction (A/B arm, results stay exact).
pub static ROWS_ABLATION: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub(crate) fn rows_ablation() -> u32 {
    ROWS_ABLATION.load(std::sync::atomic::Ordering::Relaxed)
}

fn ablation() -> u32 {
    PAIR_ABLATION.load(std::sync::atomic::Ordering::Relaxed)
}

fn row_of(a: &MlxArray, r: usize) -> R<MlxArray> {
    let shape = a.shape();
    let mut start = vec![0i32; shape.len()];
    let mut stop: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
    start[1] = r as i32;
    stop[1] = r as i32 + 1;
    a.slice(&start, &stop, &vec![1; shape.len()])
}

fn pair_of(a: &MlxArray, b: &MlxArray) -> R<MlxArray> {
    tachyon_mlx::concatenate(&[a, b], 1)
}

/// `l.forward` of a `[1, 2, in]` pair, each row with the one-row bits; the
/// weights are read once when the pairwise kernel covers `l`.
fn linear_pair(fused: &Fused, l: &QuantLinear, x: &MlxArray) -> R<MlxArray> {
    if qmv_rows_supported(l) {
        return fused.qmv_rows2(l, x);
    }
    pair_of(&l.forward(&row_of(x, 0)?)?, &l.forward(&row_of(x, 1)?)?)
}

/// `fused.mix` of a `[1, 2, hc * d]` pair: `(mixed, inject)`, both pairs.
fn mix_pair(fused: &Fused, m: &GatedResidual, normed: &MlxArray) -> R<(MlxArray, MlxArray)> {
    if mixer_pair_supported(m) {
        return fused.mix_pair(m, normed);
    }
    let (x0, i0) = fused.mix(m, &row_of(normed, 0)?)?;
    let (x1, i1) = fused.mix(m, &row_of(normed, 1)?)?;
    Ok((pair_of(&x0, &x1)?, pair_of(&i0, &i1)?))
}

impl DecoderLayer {
    /// [`Self::forward_fused`] for two consecutive positions carried as one
    /// `[1, 2, ...]` state: the new state and the layer cache after the first
    /// position.
    fn forward_pair(
        &self,
        fused: &Fused,
        state: HyperState,
        first: u32,
        second: StepToken<'_>,
        cache: &mut LayerCache,
        offset: usize,
    ) -> R<(HyperState, LayerCache)> {
        let mut before = LayerCache {
            kv: None,
            gdn: None,
            ple: None,
        };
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
                    Some((x, inject)) => inject_hyper(&state.hyper, &x, &inject, 1, 2)?,
                    None => state.hyper,
                };
                let st = cache.ple.as_mut().expect("PLE layer has a PLE cache");
                let a0 = ple.forward_cached(&row_of(&h, 0)?, &[first], 1, 1, st)?;
                before.ple = Some(st.try_clone()?);
                let a1 = match second {
                    _ if ablation() & 4 != 0 => a0.try_clone()?,
                    StepToken::Host(rest) => {
                        ple.forward_cached(&row_of(&h, 1)?, &rest[..1], 1, 1, st)?
                    }
                    StepToken::Device(token) => {
                        ple.forward_device(fused, &row_of(&h, 1)?, token, st)?
                    }
                };
                let h = h.add(&pair_of(&a0, &a1)?)?;
                let normed = fused.norm(&self.attn_hyper, &h)?;
                (h, normed)
            }
        };
        let (x, inject) = mix_pair(fused, &self.attn_hyper, &normed)?;
        super::dflash::put_aux(self.index, &x);
        let x = match &self.mixer {
            m if ablation() & 2 != 0
                || (ablation() & 16 != 0 && matches!(m, Mixer::Linear(_)))
                || (ablation() & 32 != 0 && matches!(m, Mixer::Full(_))) =>
            {
                let x0 = row_of(&x, 0)?.contiguous()?;
                let y0 = match &self.mixer {
                    Mixer::Linear(gdn) => {
                        gdn.forward_fused(fused, &x0, cache.gdn.as_mut().expect("gdn"))?
                    }
                    Mixer::Full(attn) => {
                        attn.forward_cached(&x0, 1, 1, cache.kv.as_mut().expect("kv"), offset)?
                    }
                };
                pair_of(&y0, &y0)?
            }
            Mixer::Linear(gdn) => {
                let st = cache.gdn.as_mut().expect("linear layer has a GDN cache");
                gdn.forward_pair(fused, &x, st, &mut before)?
            }
            Mixer::Full(attn) => {
                let kv = cache.kv.as_mut().expect("full layer has a KV cache");
                attn.forward_pair(fused, &x, kv, offset, &mut before)?
            }
        };
        let (after, normed) = fused.inject_norm(&self.mlp_hyper, &h, &x, &inject)?;
        let (xm, im) = mix_pair(fused, &self.mlp_hyper, &normed)?;
        let y = if self.mlp_fused && ablation() & 1 != 0 {
            let y0 = fused.moe(&self.mlp, &row_of(&xm, 0)?.contiguous()?)?;
            pair_of(&y0, &y0)?
        } else if self.mlp_fused && ablation() & 64 != 0 {
            let y0 = fused.moe(&self.mlp, &row_of(&xm, 0)?.contiguous()?)?;
            let y1 = fused.moe(&self.mlp, &row_of(&xm, 1)?.contiguous()?)?;
            pair_of(&y0, &y1)?
        } else if self.mlp_fused {
            fused.moe_pair(&self.mlp, &xm)?
        } else {
            pair_of(
                &self.mlp.forward(&row_of(&xm, 0)?, 1, 1)?,
                &self.mlp.forward(&row_of(&xm, 1)?, 1, 1)?,
            )?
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
    /// [`Self::forward_fused`] for a `[1, 2, hidden]` pair of consecutive
    /// positions in the five launches of one position. The state after the
    /// first goes to `before` as graph nodes that run only if it is read: a
    /// rejected draft.
    fn forward_pair(
        &self,
        fused: &Fused,
        x: &MlxArray,
        st: &mut GdnState,
        before: &mut LayerCache,
    ) -> R<MlxArray> {
        let recurrent_f32 = st
            .recurrent
            .as_ref()
            .is_none_or(|state| state.dtype() == "float32");
        if !(self.fused && recurrent_f32) {
            let y0 = self.forward_cached(&row_of(x, 0)?, 1, 1, st)?;
            before.gdn = Some(st.try_clone()?);
            let y1 = self.forward_cached(&row_of(x, 1)?, 1, 1, st)?;
            return pair_of(&y0, &y1);
        }
        let conv = match st.conv.take() {
            Some(state) => state,
            None => MlxArray::zeros(
                &[1, self.conv_kernel - 1, self.conv_dim],
                tachyon_core::DType::BF16,
            )?,
        };
        let state = match st.recurrent.take() {
            Some(state) => state,
            None => MlxArray::zeros(&[1, self.n_v, self.dv, self.dk], tachyon_core::DType::F32)?,
        };
        let both = if ablation() & 128 != 0 {
            super::fused::GdnProj {
                qkv: linear_pair(fused, &self.in_proj_qkv, x)?,
                z: reshape(
                    &linear_pair(fused, &self.in_proj_z, x)?,
                    &[1, 2, self.n_v, self.dv],
                )?,
                b: linear_pair(fused, &self.in_proj_b, x)?,
                a: linear_pair(fused, &self.in_proj_a, x)?,
            }
        } else if ablation() & 256 != 0 {
            let p0 = fused.gdn_proj(self, &row_of(x, 0)?.contiguous()?)?;
            let p1 = fused.gdn_proj(self, &row_of(x, 1)?.contiguous()?)?;
            super::fused::GdnProj {
                qkv: pair_of(&p0.qkv, &p1.qkv)?,
                z: pair_of(&p0.z, &p1.z)?,
                b: pair_of(&p0.b, &p1.b)?,
                a: pair_of(&p0.a, &p1.a)?,
            }
        } else {
            fused.gdn_proj_rows(self, x, 2)?
        };
        let pre = fused.gdn_pre_rows(self, &both.qkv, &both.b, &both.a, &conv, 1, 2)?;
        let gdn_from = |q: &MlxArray,
                        k: &MlxArray,
                        v: &MlxArray,
                        g: &MlxArray,
                        beta: &MlxArray,
                        s,
                        from: &MlxArray| {
            super::gdn::with_shared(|kernel| {
                kernel.forward(
                    q, k, v, g, beta, from, 1, s, self.n_k, self.n_v, self.dk, self.dv,
                )
            })
        };
        let gdn = |q: &MlxArray, k: &MlxArray, v: &MlxArray, g: &MlxArray, beta: &MlxArray, s| {
            gdn_from(q, k, v, g, beta, s, &state)
        };
        let (y, next) = if ablation() & 1024 != 0 {
            let r = |a: &MlxArray, i| row_of(a, i);
            let (y0, s1) = gdn(
                &r(&pre.q, 0)?,
                &r(&pre.k, 0)?,
                &r(&pre.v, 0)?,
                &r(&pre.g, 0)?,
                &r(&pre.beta, 0)?,
                1,
            )?;
            let (y1, s2) = gdn_from(
                &r(&pre.q, 1)?,
                &r(&pre.k, 1)?,
                &r(&pre.v, 1)?,
                &r(&pre.g, 1)?,
                &r(&pre.beta, 1)?,
                1,
                &s1,
            )?;
            (pair_of(&y0, &y1)?, s2)
        } else {
            gdn(&pre.q, &pre.k, &pre.v, &pre.g, &pre.beta, 2)?
        };
        let taps = self.conv_kernel as i32;
        let kept = conv.slice(&[0, 1, 0], &[1, taps - 1, self.conv_dim as i32], &[1, 1, 1])?;
        let (_, mid) = gdn(
            &row_of(&pre.q, 0)?,
            &row_of(&pre.k, 0)?,
            &row_of(&pre.v, 0)?,
            &row_of(&pre.g, 0)?,
            &row_of(&pre.beta, 0)?,
            1,
        )?;
        before.gdn = Some(GdnState {
            conv: Some(pair_of(&kept, &row_of(&both.qkv, 0)?)?),
            recurrent: Some(mid),
        });
        st.conv = Some(pre.conv);
        st.recurrent = Some(next);
        let flat = if ablation() & 512 != 0 {
            pair_of(
                &fused.gdn_out(self, &row_of(&y, 0)?, &row_of(&both.z, 0)?)?,
                &fused.gdn_out(self, &row_of(&y, 1)?, &row_of(&both.z, 1)?)?,
            )?
        } else {
            fused.gdn_out(self, &y, &both.z)?
        };
        if ablation() & 2048 != 0 {
            return pair_of(
                &self.out_proj.forward(&row_of(&flat, 0)?.contiguous()?)?,
                &self.out_proj.forward(&row_of(&flat, 1)?.contiguous()?)?,
            );
        }
        linear_pair(fused, &self.out_proj, &flat)
    }
}

impl Attention {
    /// [`Self::forward_cached`] with `s == 1` for a `[1, 2, hidden]` pair of
    /// consecutive positions: the norms, rope and cache append run once for
    /// both rows, and each row attends as a one-row query over its own key
    /// prefix, the configuration of the decode step (a causal mask over both
    /// rows changes the first row's bits where MLX switches kernels). The keys
    /// and values after the first row go to `before` as prefix views.
    ///
    /// With the QSA indexer, each row updates the indexer cache as its own
    /// decode step; once a row crosses the key budget, both rows run the
    /// one-position step itself.
    fn forward_pair(
        &self,
        fused: &Fused,
        x: &MlxArray,
        kv: &mut KvCache,
        offset: usize,
        before: &mut LayerCache,
    ) -> R<MlxArray> {
        let index_before = match &self.indexer {
            Some(indexer) if offset + 2 > indexer.budget => {
                let y0 = self.forward_cached(&row_of(x, 0)?.contiguous()?, 1, 1, kv, offset)?;
                before.kv = Some(kv.mark()?);
                let y1 = self.forward_cached(&row_of(x, 1)?.contiguous()?, 1, 1, kv, offset + 1)?;
                return pair_of(&y0, &y1);
            }
            Some(indexer) => {
                let x0 = row_of(x, 0)?.contiguous()?;
                indexer.select(&x0, 1, 1, &mut kv.indexer, offset)?;
                let after_first = kv.indexer.try_clone()?;
                let x1 = row_of(x, 1)?.contiguous()?;
                indexer.select(&x1, 1, 1, &mut kv.indexer, offset + 1)?;
                after_first
            }
            None => Default::default(),
        };
        let qg = linear_pair(fused, &self.q_proj, x)?;
        let kp = linear_pair(fused, &self.k_proj, x)?;
        let vp = linear_pair(fused, &self.v_proj, x)?;
        let qg = reshape(&qg, &[1, 2, self.n_heads, self.head_dim * 2])?;
        let parts = qg.split(2, 3)?;
        let gate = reshape(&parts[1], &[1, 2, self.n_heads * self.head_dim])?;
        let q = self.q_norm.forward(&parts[0])?.transpose(&[0, 2, 1, 3])?;
        let k = self
            .k_norm
            .forward(&reshape(&kp, &[1, 2, self.n_kv_heads, self.head_dim])?)?
            .transpose(&[0, 2, 1, 3])?;
        let v = reshape(&vp, &[1, 2, self.n_kv_heads, self.head_dim])?.transpose(&[0, 2, 1, 3])?;
        let offset = offset as i32;
        let q = q.rope(
            self.rope_dim as i32,
            false,
            Some(self.rope_theta),
            1.0,
            offset,
        )?;
        let k = k.rope(
            self.rope_dim as i32,
            false,
            Some(self.rope_theta),
            1.0,
            offset,
        )?;
        let (keys, values) = kv.append(&k, &v)?;
        // Nothing reads the indexer cache below the budget: keep its graph
        // from growing, as `forward_cached` does, by evaluating it with this
        // pair's attention.
        let deps = kv.indexer.arrays();
        let keys = if self.indexer.is_some() && !deps.is_empty() {
            tachyon_mlx::depends(&[&keys], &deps)?.remove(0)
        } else {
            keys
        };
        let (hq, hkv, hd) = (
            self.n_heads as i32,
            self.n_kv_heads as i32,
            self.head_dim as i32,
        );
        let n = keys.shape()[2] as i32;
        let prefix = |a: &MlxArray| a.slice(&[0, 0, 0, 0], &[1, hkv, n - 1, hd], &[1, 1, 1, 1]);
        let (k0, v0) = (prefix(&keys)?, prefix(&values)?);
        let q0 = q.slice(&[0, 0, 0, 0], &[1, hq, 1, hd], &[1, 1, 1, 1])?;
        let q1 = q.slice(&[0, 0, 1, 0], &[1, hq, 2, hd], &[1, 1, 1, 1])?;
        let o0 = q0.scaled_dot_product_attention(&k0, &v0, self.scale, None, "")?;
        let o1 = q1.scaled_dot_product_attention(&keys, &values, self.scale, None, "")?;
        before.kv = Some(KvCache::mark_at(n as usize - 1, index_before));
        drop((keys, values));
        let out = tachyon_mlx::concatenate(&[&o0, &o1], 2)?;
        let out = reshape(
            &out.transpose(&[0, 2, 1, 3])?,
            &[1, 2, self.n_heads * self.head_dim],
        )?;
        let gated = out.multiply(&gate.sigmoid()?)?;
        linear_pair(fused, &self.o_proj, &gated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tachyon_core::DType;

    fn rand(shape: &[usize], seed: u32, spread: f32) -> MlxArray {
        let n: usize = shape.iter().product();
        let mut x = seed;
        let vals: Vec<f32> = (0..n)
            .map(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                (((x >> 8) as f32 / (1u32 << 24) as f32) - 0.5) * spread
            })
            .collect();
        MlxArray::from_f32(shape, &vals)
            .unwrap()
            .astype(DType::BF16)
            .unwrap()
    }

    fn bits(a: &MlxArray) -> Vec<u32> {
        a.astype(DType::F32)
            .unwrap()
            .to_vec_f32()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    fn same(a: &MlxArray, b: &MlxArray) -> bool {
        bits(a) == bits(b)
    }

    fn same_opt(a: &Option<MlxArray>, b: &Option<MlxArray>) -> bool {
        match (a, b) {
            (Some(a), Some(b)) => a.shape() == b.shape() && same(a, b),
            (None, None) => true,
            _ => false,
        }
    }

    fn same_kv(a: &KvCache, b: &KvCache) -> bool {
        let (av, bv) = (a.views().unwrap(), b.views().unwrap());
        let (ak, avv) = av.map_or((None, None), |(k, v)| (Some(k), Some(v)));
        let (bk, bvv) = bv.map_or((None, None), |(k, v)| (Some(k), Some(v)));
        a.len() == b.len()
            && same_opt(&ak, &bk)
            && same_opt(&avv, &bvv)
            && a.indexer.len == b.indexer.len
            && same_opt(&a.indexer.tail, &b.indexer.tail)
            && same_opt(&a.indexer.blocks, &b.indexer.blocks)
    }

    /// The verify pair of a QSA layer leaves the caches, the `before` cache and
    /// the rows of two one-position decode steps: below the budget (dense
    /// pair, indexer per row) and across it (each row the decode step).
    #[test]
    fn qsa_pair_matches_two_decode_steps() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        use crate::qwen4::qsa::tests::{bf16, synthetic_attention};
        let (attn, hidden) = synthetic_attention(31, None);
        let budget = attn.indexer.as_ref().unwrap().budget;
        let mut bad = Vec::new();
        for prefix in [budget - 24, budget - 1, budget + 9] {
            let mut kv = KvCache::default();
            let x = bf16(7, &[1, prefix, hidden], 4.0);
            attn.forward_cached(&x, 1, prefix, &mut kv, 0).unwrap();
            let mut serial = kv.try_clone().unwrap();
            let pair = bf16(8 + prefix as u64, &[1, 2, hidden], 4.0);
            let mut before = LayerCache::default();
            let y = super::super::fused::with_shared(|fused| {
                attn.forward_pair(fused, &pair, &mut kv, prefix, &mut before)
            })
            .unwrap();
            let x0 = row_of(&pair, 0).unwrap().contiguous().unwrap();
            let y0 = attn.forward_cached(&x0, 1, 1, &mut serial, prefix).unwrap();
            let after_first = serial.try_clone().unwrap();
            let x1 = row_of(&pair, 1).unwrap().contiguous().unwrap();
            let y1 = attn
                .forward_cached(&x1, 1, 1, &mut serial, prefix + 1)
                .unwrap();
            if !same(&row_of(&y, 0).unwrap(), &y0) || !same(&row_of(&y, 1).unwrap(), &y1) {
                bad.push(format!("{prefix}: rows"));
            }
            if !same_kv(&kv, &serial) {
                bad.push(format!("{prefix}: cache"));
            }
            let mut rolled = kv.try_clone().unwrap();
            rolled.rollback(before.kv.take().unwrap());
            if !same_kv(&rolled, &after_first) {
                bad.push(format!("{prefix}: before"));
            }
        }
        assert!(
            bad.is_empty(),
            "pair differs from two decode steps: {bad:?}"
        );
    }

    /// The batched attention of two positions (norms, rope from `offset`, one
    /// key/value append and a causal `sdpa`) gives each row the bits of the
    /// one-position path, across the lengths where MLX switches kernels.
    #[test]
    fn attention_rows_match_one_position() {
        let (h, hkv, hd, rope_dim, theta) = (16usize, 2usize, 256usize, 64i32, 1.0e7f32);
        let scale = 1.0 / (hd as f32).sqrt();
        let qw = rand(&[hd], 1, 2.0)
            .add(&MlxArray::full(&[1], 1.0, DType::BF16).unwrap())
            .unwrap();
        let kw = rand(&[hd], 2, 2.0)
            .add(&MlxArray::full(&[1], 1.0, DType::BF16).unwrap())
            .unwrap();
        let mut bad = Vec::new();
        for (i, &prev_len) in [
            1usize, 2, 7, 30, 31, 32, 33, 63, 100, 255, 256, 257, 511, 512, 1000, 1022, 1023, 1024,
            1025, 2047, 2048, 3000, 4095, 4096, 4097, 8191, 8192, 16384,
        ]
        .iter()
        .enumerate()
        {
            let seed = 10 + i as u32 * 7;
            let pk = rand(&[1, hkv, prev_len, hd], seed, 4.0);
            let pv = rand(&[1, hkv, prev_len, hd], seed + 1, 4.0);
            let q_raw = rand(&[1, 2, h, hd], seed + 2, 4.0);
            let k_raw = rand(&[1, 2, hkv, hd], seed + 3, 4.0);
            let v_raw = rand(&[1, 2, hkv, hd], seed + 4, 4.0);
            let offset = prev_len as i32;
            let row = |a: &MlxArray, r: i32| {
                let s = a.shape();
                a.slice(
                    &[0, r, 0, 0],
                    &[1, r + 1, s[2] as i32, s[3] as i32],
                    &[1, 1, 1, 1],
                )
                .unwrap()
            };
            let mut single = Vec::new();
            let (mut keys, mut values) = (pk.try_clone().unwrap(), pv.try_clone().unwrap());
            for r in 0..2 {
                let q = row(&q_raw, r)
                    .rms_norm(Some(&qw), 1e-6)
                    .unwrap()
                    .transpose(&[0, 2, 1, 3])
                    .unwrap()
                    .rope(rope_dim, false, Some(theta), 1.0, offset + r)
                    .unwrap();
                let k = row(&k_raw, r)
                    .rms_norm(Some(&kw), 1e-6)
                    .unwrap()
                    .transpose(&[0, 2, 1, 3])
                    .unwrap()
                    .rope(rope_dim, false, Some(theta), 1.0, offset + r)
                    .unwrap();
                let v = row(&v_raw, r).transpose(&[0, 2, 1, 3]).unwrap();
                keys = tachyon_mlx::concatenate(&[&keys, &k], 2).unwrap();
                values = tachyon_mlx::concatenate(&[&values, &v], 2).unwrap();
                single.push(
                    q.scaled_dot_product_attention(&keys, &values, scale, None, "")
                        .unwrap(),
                );
            }
            let q = q_raw
                .rms_norm(Some(&qw), 1e-6)
                .unwrap()
                .transpose(&[0, 2, 1, 3])
                .unwrap()
                .rope(rope_dim, false, Some(theta), 1.0, offset)
                .unwrap();
            let k = k_raw
                .rms_norm(Some(&kw), 1e-6)
                .unwrap()
                .transpose(&[0, 2, 1, 3])
                .unwrap()
                .rope(rope_dim, false, Some(theta), 1.0, offset)
                .unwrap();
            let v = v_raw.transpose(&[0, 2, 1, 3]).unwrap();
            let keys = tachyon_mlx::concatenate(&[&pk, &k], 2).unwrap();
            let values = tachyon_mlx::concatenate(&[&pv, &v], 2).unwrap();
            for r in 0..2i32 {
                let n = (prev_len as i32) + r + 1;
                let qr = q
                    .slice(
                        &[0, 0, r, 0],
                        &[1, h as i32, r + 1, hd as i32],
                        &[1, 1, 1, 1],
                    )
                    .unwrap();
                let kr = keys
                    .slice(&[0, 0, 0, 0], &[1, hkv as i32, n, hd as i32], &[1, 1, 1, 1])
                    .unwrap();
                let vr = values
                    .slice(&[0, 0, 0, 0], &[1, hkv as i32, n, hd as i32], &[1, 1, 1, 1])
                    .unwrap();
                let got = qr
                    .scaled_dot_product_attention(&kr, &vr, scale, None, "")
                    .unwrap();
                if !same(&got, &single[r as usize]) {
                    bad.push((prev_len, r));
                }
            }
        }
        assert!(bad.is_empty(), "rows differ at (prefix, row): {bad:?}");
    }
}
