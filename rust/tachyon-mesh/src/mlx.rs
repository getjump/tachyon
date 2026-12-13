//! The MLX stage: a [`Model`] loaded for a layer span, its [`Cache`], and
//! the conversion of [`StageIo`] to wire tensors and back (raw bytes, so an
//! MLX-to-MLX boundary keeps every bit).

use std::collections::VecDeque;
use std::ops::Range;
use std::path::Path;

use tachyon_core::{DType, Error};
use tachyon_mlx::MlxArray;
use tachyon_model::qwen4::cache::KV_DECODE_HEADROOM;
use tachyon_model::qwen4::{Cache, Model, StageIo, StagePart};

use crate::stage::{MAX_SNAPSHOTS, Stage, check_step};
use crate::wire::{StepIn, StepOut, Tensor, Want, WireDType};

pub struct MlxStage {
    model: Model,
    cache: Cache,
    snapshots: VecDeque<(u64, Cache)>,
    span: Range<usize>,
    n_layers: usize,
}

impl MlxStage {
    pub fn load(dir: &Path, span: Range<usize>) -> Result<Self, Error> {
        // The same handles the engine's `ModelGraph::load` takes: cap the MLX
        // cache of freed buffers (default 1024 MB, else it keeps the peak of
        // the longest prompt for the life of the worker) and honour
        // `TACHYON_WIRED_MB`.
        let mb = std::env::var("TACHYON_CACHE_LIMIT_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1024);
        tachyon_mlx::memory_set_cache_limit(mb << 20);
        tachyon_mlx::wired_limit_from_env();
        let model = Model::load_dir_span(dir, span.clone())?;
        let cache = model.new_cache();
        let n_layers = model.cfg.n_layers;
        Ok(Self {
            model,
            cache,
            snapshots: VecDeque::new(),
            span,
            n_layers,
        })
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Evaluate the step's outputs together with the whole cache, so no
    /// lazy state carries into the next step.
    fn commit(&self, outputs: &[&MlxArray]) -> Result<(), Error> {
        let owned = outputs
            .iter()
            .copied()
            .chain(self.cache.arrays())
            .map(MlxArray::try_clone)
            .collect::<Result<Vec<_>, _>>()?;
        tachyon_mlx::eval(&owned)
    }
}

fn to_wire(p: StagePart) -> Result<Tensor, Error> {
    let dtype = match p.dtype {
        DType::F32 => WireDType::F32,
        DType::BF16 => WireDType::BF16,
        DType::F16 => WireDType::F16,
        other => return Err(Error::UnsupportedDType(other)),
    };
    Ok(Tensor {
        dtype,
        shape: p.shape,
        bytes: p.bytes,
    })
}

fn from_wire(t: Tensor) -> StagePart {
    StagePart {
        dtype: match t.dtype {
            WireDType::F32 => DType::F32,
            WireDType::BF16 => DType::BF16,
            WireDType::F16 => DType::F16,
        },
        shape: t.shape,
        bytes: t.bytes,
    }
}

impl Stage for MlxStage {
    fn span(&self) -> Range<usize> {
        self.span.clone()
    }

    fn n_layers(&self) -> usize {
        self.n_layers
    }

    fn position(&self) -> usize {
        self.cache.len
    }

    fn backend(&self) -> &'static str {
        "mlx"
    }

    fn step(&mut self, input: StepIn) -> Result<StepOut, Error> {
        check_step(self, &input)?;
        let offset = self.cache.len;
        let s = input.ids.len();
        if input.reserve > 0 {
            self.cache
                .reserve(input.reserve as usize + KV_DECODE_HEADROOM);
        }
        let io = if self.is_first() {
            self.model.check_stage_ids(&input.ids)?;
            self.model.stage_embed(&input.ids)?
        } else {
            let parts: Vec<StagePart> = input.act.into_iter().map(from_wire).collect();
            self.model.check_stage_ids(&input.ids)?;
            self.model.check_stage_parts(&parts, s)?;
            StageIo::from_parts(&parts)?
        };
        let local = 0..self.span.len();
        let out = self
            .model
            .stage_layers(&mut self.cache, local, io, &input.ids, offset)?;
        self.cache.len = offset + s;
        if !self.is_last() {
            let mut outputs = vec![&out.hyper];
            if let Some((x, inject)) = &out.pending {
                outputs.push(x);
                outputs.push(inject);
            }
            self.commit(&outputs)?;
            let parts = out.to_parts()?;
            return Ok(StepOut::Act(
                parts.into_iter().map(to_wire).collect::<Result<_, _>>()?,
            ));
        }
        match input.want {
            Want::Nothing => {
                let mut outputs = vec![&out.hyper];
                if let Some((x, inject)) = &out.pending {
                    outputs.push(x);
                    outputs.push(inject);
                }
                self.commit(&outputs)?;
                Ok(StepOut::Done)
            }
            Want::Greedy => {
                let logits = self.model.stage_head(out, s, true)?;
                let id = logits.argmax()?;
                self.commit(&[&id])?;
                let id = id.to_vec_i32()?[0];
                Ok(StepOut::Greedy(id as u32))
            }
            Want::Logits => {
                let logits = self.model.stage_head(out, s, true)?;
                self.commit(&[&logits])?;
                Ok(StepOut::Logits(logits.to_vec_f32()?))
            }
        }
    }

    fn reset(&mut self) -> Result<(), Error> {
        self.cache = self.model.new_cache();
        self.snapshots.clear();
        Ok(())
    }

    fn snapshot(&mut self, id: u64) -> Result<(), Error> {
        self.snapshots.retain(|(i, _)| *i != id);
        self.snapshots.push_back((id, self.cache.try_clone()?));
        while self.snapshots.len() > MAX_SNAPSHOTS {
            self.snapshots.pop_front();
        }
        Ok(())
    }

    fn restore(&mut self, id: u64) -> Result<(), Error> {
        if id == 0 {
            self.cache = self.model.new_cache();
            return Ok(());
        }
        let (_, snap) = self
            .snapshots
            .iter()
            .find(|(i, _)| *i == id)
            .ok_or_else(|| Error::InvalidConfig(format!("no snapshot {id}")))?;
        self.cache = snap.try_clone()?;
        Ok(())
    }
}
