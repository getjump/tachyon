//! Property tests: sampler determinism.

use proptest::prelude::*;
use tachyon_model::sampling::argmax;

fn naive_argmax(logits: &[f32]) -> u32 {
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

proptest! {
    #[test]
    fn sampler_determinism(logits in prop::collection::vec(any::<f32>(), 0..128)) {
        let expected = naive_argmax(&logits);
        for _ in 0..8 {
            prop_assert_eq!(argmax(&logits), expected);
        }
    }
}
