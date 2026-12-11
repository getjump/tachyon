//! The model cut into pipeline stages. A stage runs a contiguous range of
//! decoder layers on the activations the previous stage produced; the first
//! stage also embeds the tokens and the last one also runs the final mixer
//! and the LM head.
//!
//! Each function calls the same layer methods, in the same order and on the
//! same paths, as [`Model::forward_cached`] does for one row, so a prompt run
//! stage by stage produces the bits of the whole-model run when the
//! activations cross a stage boundary unchanged ([`StageIo::to_parts`] and
//! [`StageIo::from_parts`] copy raw bytes).

use std::ops::Range;

use tachyon_core::{DType, Error};
use tachyon_mlx::MlxArray;

use super::cache::Cache;
use super::layers::{HyperState, StepToken, inject_hyper};
use super::model::Model;
use super::ops::tile_last;
use super::weights::i32_array;

/// The activations between two stages: the hyper-connection streams, plus an
/// injection `(x, inject)` the next layer has not added yet (fused paths).
pub struct StageIo {
    pub hyper: MlxArray,
    pub pending: Option<(MlxArray, MlxArray)>,
}

/// One array of a [`StageIo`] as host bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagePart {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

impl StageIo {
    /// Evaluate and copy every array out: `[hyper]` or `[hyper, x, inject]`.
    pub fn to_parts(&self) -> Result<Vec<StagePart>, Error> {
        let mut arrays = vec![&self.hyper];
        if let Some((x, inject)) = &self.pending {
            arrays.push(x);
            arrays.push(inject);
        }
        let owned: Vec<MlxArray> = arrays
            .iter()
            .map(|a| a.try_clone())
            .collect::<Result<_, _>>()?;
        tachyon_mlx::eval(&owned)?;
        arrays
            .into_iter()
            .map(|a| {
                Ok(StagePart {
                    dtype: dtype_of(a)?,
                    shape: a.shape(),
                    bytes: a.to_bytes()?,
                })
            })
            .collect()
    }

    /// The inverse of [`Self::to_parts`].
    pub fn from_parts(parts: &[StagePart]) -> Result<Self, Error> {
        let array = |p: &StagePart| MlxArray::from_bytes(&p.shape, p.dtype, &p.bytes);
        match parts {
            [hyper] => Ok(Self {
                hyper: array(hyper)?,
                pending: None,
            }),
            [hyper, x, inject] => Ok(Self {
                hyper: array(hyper)?,
                pending: Some((array(x)?, array(inject)?)),
            }),
            _ => Err(Error::InvalidConfig(format!(
                "stage input has {} arrays, expected 1 or 3",
                parts.len()
            ))),
        }
    }

    fn into_state(self) -> HyperState {
        HyperState {
            hyper: self.hyper,
            pending: self.pending,
        }
    }

    fn from_state(state: HyperState) -> Self {
        Self {
            hyper: state.hyper,
            pending: state.pending,
        }
    }
}

fn dtype_of(a: &MlxArray) -> Result<DType, Error> {
    match a.dtype().as_str() {
        "float32" => Ok(DType::F32),
        "bfloat16" => Ok(DType::BF16),
        "float16" => Ok(DType::F16),
        other => Err(Error::InvalidConfig(format!(
            "stage activations of dtype {other} cannot cross a boundary"
        ))),
    }
}

impl Model {
    /// Token ids from another machine must index the vocabulary.
    pub fn check_stage_ids(&self, ids: &[u32]) -> Result<(), Error> {
        match ids.iter().find(|&&id| id as usize >= self.cfg.vocab) {
            Some(bad) => Err(Error::InvalidConfig(format!(
                "token id {bad} outside the vocabulary of {}",
                self.cfg.vocab
            ))),
            None => Ok(()),
        }
    }

    /// Check activations from another machine before they reach the graph:
    /// one row of `s` positions, `[hyper]` of the hyper-stream width or
    /// `[hyper, x, inject]` no wider, in a float dtype.
    pub fn check_stage_parts(&self, parts: &[StagePart], s: usize) -> Result<(), Error> {
        if parts.len() != 1 && parts.len() != 3 {
            return Err(Error::InvalidConfig(format!(
                "stage input has {} arrays, expected 1 or 3",
                parts.len()
            )));
        }
        let width = self.cfg.hidden * self.cfg.hc;
        for (i, p) in parts.iter().enumerate() {
            let row = p.shape.get(2..).map_or(0, |d| d.iter().product::<usize>());
            let ok = matches!(p.dtype, DType::F32 | DType::BF16 | DType::F16)
                && p.shape.len() >= 2
                && p.shape[0] == 1
                && p.shape[1] == s
                && if i == 0 {
                    p.shape == [1, s, width]
                } else {
                    row <= width
                };
            if !ok {
                return Err(Error::InvalidConfig(format!(
                    "stage input array {i} is {:?} {:?}, expected one row of {s} positions",
                    p.dtype, p.shape
                )));
            }
        }
        Ok(())
    }

    /// The embedding and the hyper-connection tiling of one row: the input
    /// of the first stage.
    pub fn stage_embed(&self, ids: &[u32]) -> Result<StageIo, Error> {
        if ids.is_empty() {
            return Err(Error::InvalidConfig("empty prompt".into()));
        }
        let host: Vec<i32> = ids.iter().map(|&v| v as i32).collect();
        let ids_arr = i32_array(&[1, ids.len()], &host)?;
        let h = self.embed.forward(&ids_arr)?;
        Ok(StageIo {
            hyper: tile_last(&h, 1, ids.len(), self.cfg.hidden, self.cfg.hc)?,
            pending: None,
        })
    }

    /// Run the layers at positions `local` of this model's stack on the
    /// `ids.len()` positions that start at `offset`. Leaves `cache.len` to
    /// the caller, which advances it once the last stage of the step ran.
    pub fn stage_layers(
        &self,
        cache: &mut Cache,
        local: Range<usize>,
        io: StageIo,
        ids: &[u32],
        offset: usize,
    ) -> Result<StageIo, Error> {
        let s = ids.len();
        if s == 0 {
            return Err(Error::InvalidConfig("empty step".into()));
        }
        if local.end > self.layers.len() || cache.layers.len() != self.layers.len() {
            return Err(Error::InvalidConfig(format!(
                "layers {}..{} of a {}-layer stack with a {}-layer cache",
                local.start,
                local.end,
                self.layers.len(),
                cache.layers.len()
            )));
        }
        self.check_length(offset + s)?;
        if !self.fused {
            let mut h = match io.pending {
                Some((x, inject)) => inject_hyper(&io.hyper, &x, &inject, 1, s)?,
                None => io.hyper,
            };
            for index in local {
                let layer = &self.layers[index];
                crate::probe::set_layer(layer.index);
                h = layer.forward_cached(&h, ids, 1, s, &mut cache.layers[index], offset)?;
            }
            return Ok(StageIo {
                hyper: h,
                pending: None,
            });
        }
        super::fused::with_shared(|fused| {
            let mut state = io.into_state();
            for index in local {
                let layer = &self.layers[index];
                state = if s == 1 {
                    layer.forward_fused(
                        fused,
                        state,
                        StepToken::Host(ids),
                        &mut cache.layers[index],
                        offset,
                    )?
                } else {
                    super::profile::stage_layer(layer.index);
                    layer.forward_rows(fused, state, ids, 1, s, &mut cache.layers[index], offset)?
                };
            }
            Ok(StageIo::from_state(state))
        })
    }

    /// The final mixer and the LM head over the last stage's output for `s`
    /// positions: logits `[1, s, vocab]`, or `[1, 1, vocab]` for the last
    /// position only when `last_only`.
    pub fn stage_head(&self, io: StageIo, s: usize, last_only: bool) -> Result<MlxArray, Error> {
        let mixed = if self.fused {
            super::fused::with_shared(|fused| {
                let normed_input = match io.pending {
                    Some((x, inject)) => fused.inject_norm(&self.mixer, &io.hyper, &x, &inject)?.1,
                    None => fused.norm(&self.mixer, &io.hyper)?,
                };
                Ok(if s == 1 {
                    fused.mix(&self.mixer, &normed_input)?.0
                } else {
                    fused.mix_rows(&self.mixer, &normed_input)?.0
                })
            })?
        } else {
            let h = match io.pending {
                Some((x, inject)) => inject_hyper(&io.hyper, &x, &inject, 1, s)?,
                None => io.hyper,
            };
            self.mixer.forward(&h, 1, s)?.0
        };
        let mixed = if last_only && s > 1 {
            let rows = mixed.shape()[0] as i32;
            let d = mixed.shape()[2] as i32;
            mixed.slice(&[0, (s - 1) as i32, 0], &[rows, s as i32, d], &[1, 1, 1])?
        } else {
            mixed
        };
        self.head(&mixed)
    }
}
