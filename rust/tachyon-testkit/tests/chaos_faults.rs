//! Chaos: injected faults at the graph and generation boundaries.
//!
//! Nothing here loads weights or calls `Model::load_dir`; every fault is local.

use std::cell::RefCell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;

use tachyon_core::Error;
use tachyon_engine::worker::{DecodeGraph, Worker};

#[test]
fn failing_graph_prefill_never_decodes() {
    struct Graph {
        decoded: Rc<RefCell<Vec<u32>>>,
    }
    impl DecodeGraph for Graph {
        fn prefill(&mut self, _: &[u32]) -> Result<Vec<f32>, Error> {
            Err(Error::Mlx("injected prefill failure".into()))
        }
        fn decode(&mut self, token: u32) -> Result<Vec<f32>, Error> {
            self.decoded.borrow_mut().push(token);
            Ok(vec![0.0])
        }
    }
    let decoded = Rc::new(RefCell::new(Vec::new()));
    let mut worker = Worker::new(Graph {
        decoded: Rc::clone(&decoded),
    });
    assert!(worker.generate(&[1, 2], 4, |_| 0).is_err());
    assert!(decoded.borrow().is_empty());
}

#[test]
fn failing_graph_decode_cancels_generation() {
    struct Graph {
        calls: usize,
    }
    impl DecodeGraph for Graph {
        fn prefill(&mut self, _: &[u32]) -> Result<Vec<f32>, Error> {
            Ok(vec![1.0, 0.0])
        }
        fn decode(&mut self, _: u32) -> Result<Vec<f32>, Error> {
            self.calls += 1;
            Err(Error::Mlx(format!(
                "injected decode failure #{}",
                self.calls
            )))
        }
    }
    let mut worker = Worker::new(Graph { calls: 0 });
    let err = worker.generate(&[1], 16, |_| 0).unwrap_err();
    assert!(err.to_string().contains("injected decode failure"));
}

#[test]
fn panicking_sampler_cancels_one_generation_and_worker_survives() {
    struct Graph;
    impl DecodeGraph for Graph {
        fn prefill(&mut self, _: &[u32]) -> Result<Vec<f32>, Error> {
            Ok(vec![1.0, 0.0])
        }
        fn decode(&mut self, _: u32) -> Result<Vec<f32>, Error> {
            Ok(vec![1.0, 0.0])
        }
    }
    let mut worker = Worker::new(Graph);
    let mut calls = 0usize;
    let result = catch_unwind(AssertUnwindSafe(|| {
        worker.generate(&[1], 8, |_| {
            calls += 1;
            if calls == 3 {
                panic!("injected sampler cancellation");
            }
            0
        })
    }));
    assert!(result.is_err());
    assert_eq!(calls, 3);

    // The worker is still usable after the unwound generation.
    let out = worker.generate(&[1], 2, |_| 1).unwrap();
    assert_eq!(out, vec![1, 1]);
}
