//! A mesh stage on the portable backend: a span of decoder layers on any
//! CPU, so a machine without MLX (a phone, a Linux or Windows box) can hold
//! layers for a `serve --mesh` head (`tachyon_mesh::worker::serve`).
//!
//! It computes in f32 and sends bf16 hyper streams, the dtype of an MLX
//! stage. Its rows are close to an MLX stage's, not equal: a mesh with a
//! portable stage can pick other tokens than one machine.

use std::collections::VecDeque;
use std::ops::Range;
use std::path::Path;

use tachyon_core::Error;
use tachyon_mesh::stage::{MAX_SNAPSHOTS, Stage, check_step};
use tachyon_mesh::wire::{StepIn, StepOut, Tensor, Want, WireDType};
use tachyon_model::qwen4::config::Qwen4Config;

use crate::device::Host;
use crate::kernels::{available, create};
use crate::model::{Model, State};
use crate::reference::hc_inject;
use crate::weights::Checkpoint;

pub struct PortableStage {
    name: &'static str,
    dev: Host,
    model: Model<Host>,
    state: State<Vec<f32>>,
    snapshots: VecDeque<(u64, State<Vec<f32>>)>,
    _checkpoint: Checkpoint,
}

impl PortableStage {
    /// Load layers `span` of the checkpoint in `dir` with the kernel set
    /// `kernels` (see [`crate::available`]).
    pub fn load(dir: &Path, span: Range<usize>, kernels: &str) -> Result<Self, Error> {
        let mut dev = Host::new(create(kernels)?);
        let name = available()
            .into_iter()
            .find(|n| *n == kernels)
            .unwrap_or("cpu");
        let cfg = Qwen4Config::from_dir(dir)?;
        let checkpoint = Checkpoint::open(dir)?;
        let model = Model::load_span(&checkpoint, cfg, &mut dev, span)?;
        let state = model.new_state(&dev)?;
        Ok(Self {
            name,
            dev,
            model,
            state,
            snapshots: VecDeque::new(),
            _checkpoint: checkpoint,
        })
    }

    /// The hyper streams `[s, hc * d]` from the previous stage: `[hyper]`, or
    /// `[hyper, x, inject]` with the residual it deferred still to add.
    fn hyper_in(&self, act: &[Tensor], s: usize) -> Result<Vec<f32>, Error> {
        let c = &self.model.cfg;
        let (d, hc) = (c.hidden, c.hc);
        let sizes = match act.len() {
            1 => vec![s * hc * d],
            3 => vec![s * hc * d, s * d, s * hc],
            n => {
                return Err(Error::InvalidConfig(format!(
                    "stage input has {n} arrays, expected 1 or 3"
                )));
            }
        };
        if act[0].shape != [1, s, hc * d] {
            return Err(Error::InvalidConfig(format!(
                "stage input is {:?}, expected [1, {s}, {}]",
                act[0].shape,
                hc * d
            )));
        }
        let mut parts = Vec::with_capacity(3);
        for (t, n) in act.iter().zip(sizes) {
            let v = floats(t)?;
            if v.len() != n || t.shape.get(..2) != Some(&[1, s][..]) {
                return Err(Error::InvalidConfig(format!(
                    "stage input array {:?} {:?} does not fit {s} positions",
                    t.dtype, t.shape
                )));
            }
            parts.push(v);
        }
        let mut parts = parts.into_iter();
        let mut h = parts.next().expect("one array at least");
        if let (Some(x), Some(inject)) = (parts.next(), parts.next()) {
            hc_inject(&mut h, &x, &inject, s, hc, d);
        }
        Ok(h)
    }
}

fn floats(t: &Tensor) -> Result<Vec<f32>, Error> {
    match t.dtype {
        WireDType::F32 => Ok(t
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()),
        WireDType::BF16 => Ok(t
            .bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16))
            .collect()),
        WireDType::F16 => Err(Error::InvalidConfig(
            "the portable stage takes f32 or bf16 activations, got f16".into(),
        )),
    }
}

/// Round to nearest even, as MLX casts f32 to bf16.
fn bf16(v: f32) -> u16 {
    let b = v.to_bits();
    if v.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

impl Stage for PortableStage {
    fn span(&self) -> Range<usize> {
        self.model.span.clone()
    }

    fn n_layers(&self) -> usize {
        self.model.cfg.n_layers
    }

    fn position(&self) -> usize {
        self.state.len
    }

    fn step(&mut self, input: StepIn) -> Result<StepOut, Error> {
        check_step(self, &input)?;
        let c = &self.model.cfg;
        let (s, width) = (input.ids.len(), c.hc * c.hidden);
        if let Some(&id) = input.ids.iter().find(|&&id| id as usize >= c.vocab) {
            return Err(Error::InvalidConfig(format!(
                "token id {id} is outside the vocabulary of {}",
                c.vocab
            )));
        }
        let mut h = if self.is_first() {
            self.model.embed_rows(&input.ids)?
        } else {
            self.hyper_in(&input.act, s)?
        };
        let head = self.is_last() && input.want != Want::Nothing;
        self.model
            .run_layers(&self.dev, &mut self.state, &mut h, &input.ids, head)?;
        if !self.is_last() {
            return Ok(StepOut::Act(vec![Tensor {
                dtype: WireDType::BF16,
                shape: vec![1, s, width],
                bytes: h.iter().flat_map(|&v| bf16(v).to_le_bytes()).collect(),
            }]));
        }
        if input.want == Want::Nothing {
            return Ok(StepOut::Done);
        }
        let logits = self.model.head(&self.dev, &h[(s - 1) * width..].to_vec())?;
        Ok(match input.want {
            Want::Greedy => StepOut::Greedy(tachyon_model::sampling::argmax(&logits)),
            _ => StepOut::Logits(logits),
        })
    }

    fn reset(&mut self) -> Result<(), Error> {
        self.state = self.model.new_state(&self.dev)?;
        self.snapshots.clear();
        Ok(())
    }

    fn snapshot(&mut self, id: u64) -> Result<(), Error> {
        self.snapshots.retain(|(i, _)| *i != id);
        self.snapshots.push_back((id, self.state.clone()));
        while self.snapshots.len() > MAX_SNAPSHOTS {
            self.snapshots.pop_front();
        }
        Ok(())
    }

    fn restore(&mut self, id: u64) -> Result<(), Error> {
        if id == 0 {
            self.state = self.model.new_state(&self.dev)?;
            return Ok(());
        }
        let (_, snap) = self
            .snapshots
            .iter()
            .find(|(i, _)| *i == id)
            .ok_or_else(|| Error::InvalidConfig(format!("no snapshot {id}")))?;
        self.state = snap.clone();
        Ok(())
    }

    fn backend(&self) -> &'static str {
        self.name
    }
}

#[cfg(test)]
mod tests {
    use super::bf16;

    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(bf16(1.0), 0x3f80);
        assert_eq!(bf16(f32::from_bits(0x3f80_8000)), 0x3f80, "tie to even");
        assert_eq!(bf16(f32::from_bits(0x3f81_8000)), 0x3f82, "tie to even");
        assert_eq!(bf16(f32::from_bits(0x3f80_8001)), 0x3f81);
        assert_eq!(bf16(f32::MAX), 0x7f80, "overflows to infinity");
        assert!(f32::from_bits((bf16(f32::NAN) as u32) << 16).is_nan());
    }
}
