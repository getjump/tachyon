//! Contract: one-thread MLX ownership and `Result` boundaries.
//!
//! The graph type is deliberately `!Send` (`Rc`), proving that
//! `generate_on_thread` builds it on the decode thread and only plain token ids
//! cross back. Every forced throw — loader, prefill, decode, panic — must come
//! back as `Result`, never as an abort or a swallowed error.
//!
//! No model load: the graphs are fakes.

use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use tachyon_core::Error;
use tachyon_engine::worker::{DecodeGraph, generate_on_thread};

/// A graph holding `Rc`, i.e. `!Send`, as the real model graph is. The decode
/// counter is an `Arc` so the test thread can read it; the `Rc` keeps the graph
/// pinned to the thread that built it.
struct RcGraph {
    logits: Vec<f32>,
    decodes: Arc<AtomicUsize>,
    _not_send: Rc<()>,
}

impl DecodeGraph for RcGraph {
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Error> {
        assert!(!tokens.is_empty(), "worker rejects empty prompts first");
        Ok(self.logits.clone())
    }

    fn decode(&mut self, _token: u32) -> Result<Vec<f32>, Error> {
        self.decodes.fetch_add(1, Ordering::SeqCst);
        Ok(self.logits.clone())
    }
}

#[test]
fn graph_is_built_on_the_decode_thread_and_only_ids_cross() {
    let decodes = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&decodes);
    let ids = generate_on_thread(
        move || {
            Ok::<_, Error>(RcGraph {
                logits: vec![1.0, 0.0, 0.0],
                decodes: seen,
                _not_send: Rc::new(()),
            })
        },
        vec![1, 2, 3],
        4,
    )
    .expect("generation succeeds");
    assert_eq!(ids.len(), 4);
    assert_eq!(
        decodes.load(Ordering::SeqCst),
        3,
        "graph ran on the spawned thread"
    );
}

#[test]
fn loader_error_crosses_the_thread_unchanged() {
    let error = generate_on_thread(
        || Err::<RcGraph, Error>(Error::Mlx("forced load throw".into())),
        vec![1],
        2,
    )
    .expect_err("loader error must propagate");
    match error {
        Error::Mlx(message) => assert_eq!(message, "forced load throw"),
        other => panic!("wrong error: {other}"),
    }
}

#[test]
fn prefill_error_propagates_from_the_decode_thread() {
    struct FailingPrefill;
    impl DecodeGraph for FailingPrefill {
        fn prefill(&mut self, _: &[u32]) -> Result<Vec<f32>, Error> {
            Err(Error::Mlx("forced prefill throw".into()))
        }
        fn decode(&mut self, _: u32) -> Result<Vec<f32>, Error> {
            panic!("decode must not run after a failed prefill")
        }
    }
    let error = generate_on_thread(|| Ok::<_, Error>(FailingPrefill), vec![1], 3)
        .expect_err("prefill error must propagate");
    assert!(matches!(error, Error::Mlx(message) if message == "forced prefill throw"));
}

#[test]
fn decode_error_aborts_without_partial_ids() {
    struct FailsAtSecondDecode {
        decodes: Arc<AtomicUsize>,
    }
    impl DecodeGraph for FailsAtSecondDecode {
        fn prefill(&mut self, _: &[u32]) -> Result<Vec<f32>, Error> {
            Ok(vec![1.0])
        }
        fn decode(&mut self, _: u32) -> Result<Vec<f32>, Error> {
            let count = self.decodes.fetch_add(1, Ordering::SeqCst) + 1;
            if count > 1 {
                Err(Error::Mlx("forced decode throw".into()))
            } else {
                Ok(vec![1.0])
            }
        }
    }
    let decodes = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&decodes);
    let error = generate_on_thread(
        move || Ok::<_, Error>(FailsAtSecondDecode { decodes: seen }),
        vec![1],
        5,
    )
    .expect_err("decode error must abort generation");
    assert!(matches!(error, Error::Mlx(message) if message == "forced decode throw"));
    assert_eq!(decodes.load(Ordering::SeqCst), 2, "no further decode calls");
}

#[test]
fn panicking_graph_is_a_result_not_an_abort() {
    struct PanickingGraph;
    impl DecodeGraph for PanickingGraph {
        fn prefill(&mut self, _: &[u32]) -> Result<Vec<f32>, Error> {
            panic!("forced graph panic")
        }
        fn decode(&mut self, _: u32) -> Result<Vec<f32>, Error> {
            panic!("unreachable")
        }
    }
    let error = generate_on_thread(|| Ok::<_, Error>(PanickingGraph), vec![1], 2)
        .expect_err("a panicking graph must surface as Error");
    assert!(
        matches!(&error, Error::Io(message) if message.contains("decode thread panicked")),
        "unexpected error: {error}"
    );
}
