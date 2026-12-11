//! Integration: decode worker loop, sampling callback, error propagation.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use tachyon_core::Error;
use tachyon_engine::worker::{DecodeGraph, Worker};

#[derive(Default)]
struct Calls {
    prefill: Cell<usize>,
    decode: RefCell<Vec<u32>>,
}

struct FakeGraph {
    logits: Vec<f32>,
    calls: Rc<Calls>,
}

impl FakeGraph {
    fn new(logits: Vec<f32>) -> (Self, Rc<Calls>) {
        let calls = Rc::new(Calls::default());
        (
            Self {
                logits,
                calls: Rc::clone(&calls),
            },
            calls,
        )
    }
}

impl DecodeGraph for FakeGraph {
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Error> {
        assert!(
            !tokens.is_empty(),
            "worker must reject empty prompts before prefill"
        );
        self.calls.prefill.set(self.calls.prefill.get() + 1);
        Ok(self.logits.clone())
    }

    fn decode(&mut self, token: u32) -> Result<Vec<f32>, Error> {
        self.calls.decode.borrow_mut().push(token);
        let vocab = self.logits.len();
        let mut logits = vec![0.0; vocab];
        logits[(token as usize + 1) % vocab] = 1.0;
        Ok(logits)
    }
}

fn greedy(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32
}

#[test]
fn generates_exactly_max_tokens_and_prefills_once() {
    let (graph, calls) = FakeGraph::new(vec![1.0, 0.0, 0.0]);
    let mut worker = Worker::new(graph);
    let out = worker.generate(&[1, 2, 3], 5, greedy).unwrap();
    assert_eq!(out, vec![0, 1, 2, 0, 1]);
    assert_eq!(calls.prefill.get(), 1);
    assert_eq!(*calls.decode.borrow(), vec![0, 1, 2, 0]);
}

#[test]
fn zero_tokens_is_empty_without_prefill() {
    let (graph, calls) = FakeGraph::new(vec![1.0]);
    let mut worker = Worker::new(graph);
    assert!(
        worker
            .generate(&[1], 0, |_| panic!("sampler must not run"))
            .unwrap()
            .is_empty()
    );
    assert_eq!(calls.prefill.get(), 0);
    assert!(calls.decode.borrow().is_empty());
}

#[test]
fn empty_prompt_is_rejected_before_prefill() {
    let (graph, calls) = FakeGraph::new(vec![1.0]);
    let mut worker = Worker::new(graph);
    let err = worker.generate(&[], 3, |_| 0).unwrap_err();
    assert!(matches!(err, Error::InvalidConfig(_)));
    assert_eq!(calls.prefill.get(), 0);
}

#[test]
fn prefill_error_propagates() {
    struct Failing;
    impl DecodeGraph for Failing {
        fn prefill(&mut self, _: &[u32]) -> Result<Vec<f32>, Error> {
            Err(Error::Mlx("prefill failed".into()))
        }
        fn decode(&mut self, _: u32) -> Result<Vec<f32>, Error> {
            panic!("decode must not run after a failed prefill")
        }
    }
    let mut worker = Worker::new(Failing);
    assert!(matches!(
        worker.generate(&[1], 3, |_| 0).unwrap_err(),
        Error::Mlx(_)
    ));
}

#[test]
fn decode_error_after_some_tokens_aborts_generation() {
    struct FailsAtSecondDecode {
        decodes: usize,
    }
    impl DecodeGraph for FailsAtSecondDecode {
        fn prefill(&mut self, _: &[u32]) -> Result<Vec<f32>, Error> {
            Ok(vec![1.0])
        }
        fn decode(&mut self, _: u32) -> Result<Vec<f32>, Error> {
            self.decodes += 1;
            if self.decodes > 1 {
                Err(Error::Mlx("cancelled".into()))
            } else {
                Ok(vec![1.0])
            }
        }
    }
    let mut worker = Worker::new(FailsAtSecondDecode { decodes: 0 });
    let err = worker
        .generate(&[1], 4, |_| 0)
        .expect_err("decode error must abort generation");
    assert!(matches!(err, Error::Mlx(_)));
}

#[test]
fn sampler_is_invoked_once_per_output_token() {
    let (graph, _calls) = FakeGraph::new(vec![1.0, 0.0]);
    let mut calls = 0usize;
    let mut worker = Worker::new(graph);
    let out = worker
        .generate(&[1], 7, |logits| {
            calls += 1;
            assert_eq!(logits.len(), 2);
            0
        })
        .unwrap();
    assert_eq!(out.len(), 7);
    assert_eq!(calls, 7);
}

#[test]
fn single_token_generation_needs_no_decode() {
    let (graph, calls) = FakeGraph::new(vec![1.0, 0.0]);
    let mut worker = Worker::new(graph);
    let out = worker.generate(&[9], 1, greedy).unwrap();
    assert_eq!(out, vec![0]);
    assert!(calls.decode.borrow().is_empty());
}
