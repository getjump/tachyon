//! The end-to-end gate and the kill criterion.
//!
//! A kernel is a latency claim, so it is judged end-to-end, not by its own
//! micro-benchmark. The gate and the kill are both executable constants so a
//! report cannot drift from the decision.

/// Minimum end-to-end decode improvement, in percent, to keep a kernel on.
pub const E2E_GATE_PCT: f64 = 3.0;

/// Dedicated-machine noise band, in percent. A delta inside it is not evidence.
pub const NOISE_PCT: f64 = 5.0;

/// Interleaved A/B reps required before a verdict is trusted.
pub const MIN_REPS: u32 = 5;

/// The +3% gate verdict attached to a dispatch path.
///
/// [`Gate::Reject`] is the default and the only honest verdict until an
/// interleaved end-to-end measurement exists: parity alone says nothing about
/// decode throughput.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    /// The kernel cleared the noise band and the gate; it may be wired in.
    Accept,
    /// Keep the kernel out of the graph: unmeasured, or below the gate.
    Reject,
}

/// Verdict for the source-based (`metal_kernel`) dispatch path.
///
/// `PerfGate` owns the only model run that may evidence +3%; until it records a
/// measured delta here, every source kernel stays [`Gate::Reject`].
pub const SOURCE_GATE: Gate = Gate::Reject;

/// Why a kernel was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reject {
    /// Numeric parity failed, so the speed is meaningless.
    Parity,
    /// Fewer than [`MIN_REPS`] interleaved reps.
    TooFewReps,
    /// Delta is at or below [`E2E_GATE_PCT`].
    BelowGate,
    /// Delta clears the gate number but sits inside the measurement noise.
    WithinNoise,
}

/// Keep or reject a kernel from its measured end-to-end delta.
///
/// `delta_pct` is `(kernel_tok_s / baseline_tok_s - 1) * 100` over interleaved
/// runs. A kernel that cannot clear the noise band cannot evidence the gate,
/// which is the kill criterion: the feature stays behind a flag.
pub fn decide(delta_pct: f64, reps: u32, parity_ok: bool) -> Result<(), Reject> {
    if !parity_ok {
        return Err(Reject::Parity);
    }
    if reps < MIN_REPS {
        return Err(Reject::TooFewReps);
    }
    if delta_pct <= E2E_GATE_PCT {
        return Err(Reject::BelowGate);
    }
    if delta_pct <= NOISE_PCT {
        return Err(Reject::WithinNoise);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_only_a_delta_above_the_noise_band() {
        assert_eq!(decide(6.0, 5, true), Ok(()));
        assert_eq!(decide(10.7, 5, true), Ok(()));
        assert_eq!(decide(3.0, 5, true), Err(Reject::BelowGate));
        assert_eq!(decide(2.0, 5, true), Err(Reject::BelowGate));
        assert_eq!(decide(4.9, 5, true), Err(Reject::WithinNoise));
        assert_eq!(decide(5.0, 5, true), Err(Reject::WithinNoise));
    }

    #[test]
    fn kills_on_parity_and_insufficient_reps() {
        assert_eq!(decide(20.0, 5, false), Err(Reject::Parity));
        assert_eq!(decide(20.0, 4, true), Err(Reject::TooFewReps));
    }

    #[test]
    fn gate_is_three_percent_above_five_percent_noise() {
        assert!(E2E_GATE_PCT < NOISE_PCT);
        assert_eq!(MIN_REPS, 5);
    }

    #[test]
    fn source_dispatch_stays_rejected_until_measured() {
        // No interleaved end-to-end run exists for the `metal_kernel` path, so
        // `decide` has no honest input and the static verdict is a reject.
        assert_eq!(SOURCE_GATE, Gate::Reject);
        assert_eq!(decide(E2E_GATE_PCT, MIN_REPS, true), Err(Reject::BelowGate));
    }
}
