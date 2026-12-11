//! A stage: a contiguous range of decoder layers and their sequence state,
//! on one backend. The head runs the first stage in process; workers run the
//! others behind [`crate::worker::serve`].

use std::ops::Range;

use tachyon_core::Error;

use crate::wire::{StepIn, StepOut};

pub trait Stage {
    /// Global indices of the layers this stage holds.
    fn span(&self) -> Range<usize>;

    /// Layers in the whole model.
    fn n_layers(&self) -> usize;

    /// Positions resident in this stage's sequence state.
    fn position(&self) -> usize;

    /// Run the step. The first stage embeds `input.ids`; the others take
    /// `input.act`. A stage that is not the last returns
    /// [`StepOut::Act`]; the last answers `input.want`.
    fn step(&mut self, input: StepIn) -> Result<StepOut, Error>;

    /// Drop the sequence state and the snapshots.
    fn reset(&mut self) -> Result<(), Error>;

    /// Keep a copy of the state at the current position under `id`. A stage
    /// keeps the newest [`MAX_SNAPSHOTS`], dropping the oldest.
    fn snapshot(&mut self, id: u64) -> Result<(), Error>;

    /// Continue from the snapshot `id`; 0 starts an empty sequence. The
    /// snapshots stay.
    fn restore(&mut self, id: u64) -> Result<(), Error>;

    fn backend(&self) -> &'static str;

    fn is_first(&self) -> bool {
        self.span().start == 0
    }

    fn is_last(&self) -> bool {
        self.span().end == self.n_layers()
    }
}

/// Snapshots a stage keeps: a prompt's shared prefix and the points where
/// its next turn continues (the first and last split points and the end of
/// the chunk grid), see `tachyon_engine::prefill::ChunkPlan::snapshot_after`.
pub const MAX_SNAPSHOTS: usize = 3;

/// The most positions a step may ask a stage to reserve room for.
pub const MAX_RESERVE: u64 = 1 << 22;

/// Check, run, and keep the snapshot the step asks for.
pub fn run_step(stage: &mut dyn Stage, input: StepIn) -> Result<StepOut, Error> {
    check_step(stage, &input)?;
    let snapshot = input.snapshot;
    let out = stage.step(input)?;
    if snapshot != 0 {
        stage.snapshot(snapshot)?;
    }
    Ok(out)
}

/// The longest step a stage accepts: the engine's largest prefill chunk.
pub const MAX_STEP: usize = 8192;

#[cfg(feature = "mlx")]
const _: () = assert!(MAX_STEP == tachyon_engine::decode::MAX_PREFILL_CHUNK);

/// Check a step against the stage's position and role before running it.
pub fn check_step(stage: &dyn Stage, input: &StepIn) -> Result<(), Error> {
    if input.ids.is_empty() {
        return Err(Error::InvalidConfig("empty step".into()));
    }
    if input.ids.len() > MAX_STEP {
        return Err(Error::InvalidConfig(format!(
            "a step of {} positions, at most {MAX_STEP}",
            input.ids.len()
        )));
    }
    if input.offset as usize != stage.position() {
        return Err(Error::InvalidConfig(format!(
            "stage {}..{} holds {} positions, step starts at {}",
            stage.span().start,
            stage.span().end,
            stage.position(),
            input.offset
        )));
    }
    if input.reserve > MAX_RESERVE {
        return Err(Error::InvalidConfig(format!(
            "room for {} positions asked, at most {MAX_RESERVE}",
            input.reserve
        )));
    }
    if stage.is_first() != input.act.is_empty() {
        return Err(Error::InvalidConfig(format!(
            "stage {}..{} got {} activation arrays",
            stage.span().start,
            stage.span().end,
            input.act.len()
        )));
    }
    Ok(())
}
