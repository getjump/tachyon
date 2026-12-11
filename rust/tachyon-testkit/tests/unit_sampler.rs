//! Unit: greedy sampler contract (`tachyon_model::sampling::argmax`).

use tachyon_model::sampling::argmax;

#[test]
fn empty_logits_yield_zero() {
    assert_eq!(argmax(&[]), 0);
}

#[test]
fn picks_the_single_peak() {
    let logits = [-5.0f32, -1.0, 7.0, 6.999];
    assert_eq!(argmax(&logits), 2);
}

#[test]
fn ties_pick_the_lowest_index() {
    let logits = [-1.0f32, 0.5, 3.25, -0.0, 3.25, 2.0];
    assert_eq!(argmax(&logits), 2);
}

#[test]
fn nan_logits_are_ignored_and_deterministic() {
    assert_eq!(argmax(&[f32::NAN, f32::NAN]), 0);
    assert_eq!(argmax(&[f32::NAN, -2.0, 1.0, f32::NAN]), 2);
    assert_eq!(argmax(&[f32::NAN, f32::INFINITY, f32::INFINITY]), 1);
    assert_eq!(argmax(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), 0);
}

#[test]
fn repeated_calls_are_identical() {
    let logits = [-1.0f32, 0.5, 3.25, -0.0, 3.25, 2.0];
    let first = argmax(&logits);
    for _ in 0..64 {
        assert_eq!(argmax(&logits), first);
    }
}

#[test]
fn large_vocabulary_peak() {
    let mut logits = vec![-10.0f32; 100_000];
    logits[99_999] = 42.0;
    assert_eq!(argmax(&logits), 99_999);
}
