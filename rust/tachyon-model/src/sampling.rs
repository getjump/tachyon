//! Greedy token pick. The full sampler (temperature, top-k, top-p, min-p,
//! penalties) is `tachyon-serve`'s `sampler`.

/// Greedy pick: index of the largest logit.
///
/// NaN logits are ignored; among equal maxima the lowest index wins, so the
/// result is deterministic. Returns 0 for an empty slice.
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_value = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_value {
            best_value = v;
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_is_deterministic_and_first_on_ties() {
        let logits = [-1.0f32, 0.5, 3.25, -0.0, 3.25, 2.0];
        assert_eq!(argmax(&logits), 2);
        for _ in 0..8 {
            assert_eq!(argmax(&logits), 2);
        }
    }

    #[test]
    fn argmax_handles_empty_and_nan() {
        assert_eq!(argmax(&[]), 0);
        assert_eq!(argmax(&[f32::NAN, f32::NAN]), 0);
        assert_eq!(argmax(&[f32::NAN, -2.0, 1.0, f32::NAN]), 2);
    }

    #[test]
    fn argmax_picks_single_peak() {
        let logits = [-5.0f32, -1.0, 7.0, 6.999];
        assert_eq!(argmax(&logits), 2);
    }
}
