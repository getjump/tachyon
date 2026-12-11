//! Chaos: injected faults at the graph, cache, lock, and generation boundaries.
//!
//! Nothing here loads weights or calls `Model::load_dir`; every fault is local.

use std::cell::RefCell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;
use std::sync::Mutex;

use tachyon_core::Error;
use tachyon_engine::cache::{BlockPool, BlockTable, CacheError, CoW, KvLayout};
use tachyon_engine::commit::{CommitPolicy, Committer, Eval};
use tachyon_engine::worker::{DecodeGraph, Worker};

fn layout() -> KvLayout {
    KvLayout::new(1, 1, 8, 2, 4).unwrap()
}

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

#[test]
fn cache_exhaustion_does_not_corrupt_sequence_metadata() {
    let pool = Rc::new(RefCell::new(BlockPool::new(&layout(), 2).unwrap()));
    let mut table = BlockTable::from_pool(Rc::clone(&pool), 32).unwrap();
    table.append(8).unwrap();
    let blocks = table.blocks().to_vec();

    assert!(matches!(
        table.append(1).unwrap_err(),
        CacheError::OutOfBlocks { free: 0, needed: 1 }
    ));
    assert_eq!(table.len(), 8);
    assert_eq!(table.blocks(), blocks.as_slice());
    assert_eq!(pool.borrow().in_use_blocks(), 2);
    assert_eq!(pool.borrow().free_blocks(), 0);

    // A rollback still frees exactly the blocks past the new length.
    assert_eq!(table.rollback(8).unwrap(), 2);
    assert_eq!(table.len(), 0);
    assert_eq!(pool.borrow().free_blocks(), 2);
}

#[test]
fn cache_capacity_exhaustion_is_recoverable() {
    let mut table = BlockTable::new(&layout(), 8).unwrap();
    table.append(8).unwrap();
    assert!(matches!(
        table.append(1).unwrap_err(),
        CacheError::CapacityExceeded {
            requested: 9,
            limit: 8
        }
    ));
    table.rollback(4).unwrap();
    table.append(4).unwrap();
    assert_eq!(table.len(), 8);
}

#[test]
fn copy_on_write_failure_leaves_refcounts_consistent() {
    let pool = Rc::new(RefCell::new(BlockPool::new(&layout(), 1).unwrap()));
    let mut parent = BlockTable::from_pool(Rc::clone(&pool), 8).unwrap();
    parent.append(4).unwrap();
    let mut child = parent.fork().unwrap();
    let shared = child.blocks()[0];
    assert_eq!(pool.borrow().free_blocks(), 0);

    assert!(matches!(
        child.ensure_writable(0).unwrap_err(),
        CacheError::OutOfBlocks { free: 0, needed: 1 }
    ));
    assert_eq!(child.blocks()[0], shared);
    assert_eq!(pool.borrow().ref_count(shared).unwrap(), 2);
    assert_eq!(parent.blocks()[0], shared);

    drop(parent);
    assert_eq!(pool.borrow().ref_count(shared).unwrap(), 1);
    assert_eq!(child.ensure_writable(0).unwrap(), CoW::Exclusive);
}

#[test]
fn poisoned_lock_is_reported_and_recoverable() {
    let mut table = BlockTable::new(&layout(), 16).unwrap();
    table.append(4).unwrap();
    let mutex = Mutex::new(Some(table));

    let poisoned = catch_unwind(AssertUnwindSafe(|| {
        let mut guard = mutex.lock().unwrap();
        guard.as_mut().unwrap().append(4).unwrap();
        panic!("injected fault while holding the cache lock");
    }));
    assert!(poisoned.is_err());

    let mut guard = match mutex.lock() {
        Ok(_) => panic!("lock must be poisoned after the unwound fault"),
        Err(poisoned) => poisoned.into_inner(),
    };
    let table = guard.as_mut().expect("table survives the poisoned lock");
    assert_eq!(table.len(), 8);
    table.append(4).unwrap();
    assert_eq!(table.len(), 12);
}

#[test]
fn commit_step_failure_evaluates_nothing() {
    let evals = Rc::new(RefCell::new(Vec::new()));
    struct EvalCounter(Rc<RefCell<Vec<&'static str>>>);
    impl Eval for EvalCounter {
        fn eval(&mut self) -> Result<(), Error> {
            self.0.borrow_mut().push("eval");
            Ok(())
        }
        fn async_eval(&mut self) -> Result<(), Error> {
            self.0.borrow_mut().push("async_eval");
            Ok(())
        }
    }
    let mut committer = Committer::new(CommitPolicy::default(), EvalCounter(Rc::clone(&evals)));
    assert!(
        committer
            .commit(|| Err(Error::Mlx("injected graph failure".into())))
            .is_err()
    );
    assert!(evals.borrow().is_empty());
}

#[test]
fn commit_eval_failure_is_propagated_once() {
    struct FailingEval {
        calls: Rc<RefCell<usize>>,
    }
    impl Eval for FailingEval {
        fn eval(&mut self) -> Result<(), Error> {
            *self.calls.borrow_mut() += 1;
            Err(Error::Mlx("injected eval failure".into()))
        }
        fn async_eval(&mut self) -> Result<(), Error> {
            self.eval()
        }
    }
    let calls = Rc::new(RefCell::new(0));
    let mut committer = Committer::new(
        CommitPolicy::default(),
        FailingEval {
            calls: Rc::clone(&calls),
        },
    );
    assert!(committer.commit(|| Ok(())).is_err());
    assert_eq!(*calls.borrow(), 1);
}
