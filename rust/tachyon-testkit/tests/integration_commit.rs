//! Integration: commit policy, one-eval-per-step boundary, buffer-cap apply.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Mutex;

use tachyon_core::Error;
use tachyon_engine::commit::{
    ApplyError, BufferCap, CommitPolicy, Committer, ENV_MAX_MB_PER_BUFFER, Eval, MAX_MB_PER_BUFFER,
    apply, apply_env,
};

/// Serialises the two tests that mutate `MLX_MAX_MB_PER_BUFFER`.
static ENV_LOCK: Mutex<()> = Mutex::new(());

struct CountingEval {
    direct: Rc<Cell<usize>>,
    asyncs: Rc<Cell<usize>>,
    fail: bool,
}

impl Eval for CountingEval {
    fn eval(&mut self) -> Result<(), Error> {
        self.direct.set(self.direct.get() + 1);
        if self.fail {
            Err(Error::Mlx("eval failed".into()))
        } else {
            Ok(())
        }
    }

    fn async_eval(&mut self) -> Result<(), Error> {
        self.asyncs.set(self.asyncs.get() + 1);
        if self.fail {
            Err(Error::Mlx("async eval failed".into()))
        } else {
            Ok(())
        }
    }
}

fn policy() -> CommitPolicy {
    CommitPolicy::default()
}

#[test]
fn defaults_are_the_measured_configuration() {
    let p = policy();
    assert_eq!(p.max_mb_per_buffer, 2048);
    assert!(p.one_eval_per_step);
    assert!(p.async_eval);
    p.validate().unwrap();
}

#[test]
fn validate_rejects_zero_and_unit_confusion() {
    let zero = CommitPolicy {
        max_mb_per_buffer: 0,
        ..policy()
    };
    assert!(matches!(
        zero.validate().unwrap_err(),
        Error::InvalidConfig(_)
    ));

    let too_large = CommitPolicy {
        max_mb_per_buffer: MAX_MB_PER_BUFFER + 1,
        ..policy()
    };
    assert!(matches!(
        too_large.validate().unwrap_err(),
        Error::InvalidConfig(_)
    ));
}

#[test]
fn apply_uses_the_supplied_cap_and_records_the_value() {
    struct Recording {
        seen: Rc<Cell<Option<usize>>>,
    }
    impl BufferCap for Recording {
        fn set_max_mb_per_buffer(&self, mb: usize) -> Result<(), ApplyError> {
            self.seen.set(Some(mb));
            Ok(())
        }
    }
    let seen = Rc::new(Cell::new(None));
    let p = CommitPolicy {
        max_mb_per_buffer: 4096,
        ..policy()
    };
    apply(
        &p,
        &Recording {
            seen: Rc::clone(&seen),
        },
    )
    .unwrap();
    assert_eq!(seen.get(), Some(4096));

    let zero = CommitPolicy {
        max_mb_per_buffer: 0,
        ..policy()
    };
    assert!(matches!(
        apply(
            &zero,
            &Recording {
                seen: Rc::clone(&seen)
            }
        )
        .unwrap_err(),
        ApplyError::Invalid(_)
    ));
    assert_eq!(seen.get(), Some(4096), "invalid policy must not touch MLX");
}

#[test]
fn exactly_one_eval_per_commit_in_order() {
    struct Order(Rc<RefCell<Vec<&'static str>>>);
    impl Eval for Order {
        fn eval(&mut self) -> Result<(), Error> {
            self.0.borrow_mut().push("eval");
            Ok(())
        }
        fn async_eval(&mut self) -> Result<(), Error> {
            self.0.borrow_mut().push("async_eval");
            Ok(())
        }
    }

    let trace = Rc::new(RefCell::new(Vec::new()));
    let mut committer = Committer::new(policy(), Order(Rc::clone(&trace)));
    committer
        .commit(|| {
            trace.borrow_mut().push("step");
            Ok(())
        })
        .unwrap();
    committer
        .commit(|| {
            trace.borrow_mut().push("step");
            Ok(())
        })
        .unwrap();
    assert_eq!(
        trace.borrow().as_slice(),
        &["step", "async_eval", "step", "async_eval"]
    );
    assert_eq!(committer.policy(), &policy());
}

#[test]
fn synchronous_policy_uses_eval_not_async_eval() {
    let direct = Rc::new(Cell::new(0));
    let asyncs = Rc::new(Cell::new(0));
    let p = CommitPolicy {
        async_eval: false,
        ..policy()
    };
    let mut committer = Committer::new(
        p,
        CountingEval {
            direct: Rc::clone(&direct),
            asyncs: Rc::clone(&asyncs),
            fail: false,
        },
    );
    committer.commit(|| Ok(())).unwrap();
    assert_eq!(direct.get(), 1);
    assert_eq!(asyncs.get(), 0);
}

#[test]
fn one_eval_per_step_can_be_disabled() {
    let direct = Rc::new(Cell::new(0));
    let asyncs = Rc::new(Cell::new(0));
    let p = CommitPolicy {
        one_eval_per_step: false,
        ..policy()
    };
    let mut committer = Committer::new(
        p,
        CountingEval {
            direct: Rc::clone(&direct),
            asyncs: Rc::clone(&asyncs),
            fail: false,
        },
    );
    committer.commit(|| Ok(())).unwrap();
    assert_eq!(direct.get() + asyncs.get(), 0);
}

#[test]
fn failing_step_propagates_and_evaluates_nothing() {
    let direct = Rc::new(Cell::new(0));
    let asyncs = Rc::new(Cell::new(0));
    let mut committer = Committer::new(
        policy(),
        CountingEval {
            direct: Rc::clone(&direct),
            asyncs: Rc::clone(&asyncs),
            fail: false,
        },
    );
    let err = committer
        .commit(|| Err(Error::InvalidConfig("bad graph".into())))
        .unwrap_err();
    assert!(matches!(err, Error::InvalidConfig(_)));
    assert_eq!(direct.get() + asyncs.get(), 0);
}

#[test]
fn eval_failure_after_a_good_step_is_visible() {
    let direct = Rc::new(Cell::new(0));
    let asyncs = Rc::new(Cell::new(0));
    let mut committer = Committer::new(
        policy(),
        CountingEval {
            direct: Rc::clone(&direct),
            asyncs: Rc::clone(&asyncs),
            fail: true,
        },
    );
    assert!(committer.commit(|| Ok(())).is_err());
    assert_eq!((direct.get(), asyncs.get()), (0, 1));
}

#[test]
fn closure_implements_eval() {
    let calls = Rc::new(Cell::new(0));
    let counter = Rc::clone(&calls);
    let mut committer = Committer::new(policy(), move || {
        counter.set(counter.get() + 1);
        Ok(())
    });
    committer.commit(|| Ok(())).unwrap();
    assert_eq!(calls.get(), 1);
}

#[test]
fn env_policy_parses_and_rejects_bad_values() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let previous = std::env::var_os(ENV_MAX_MB_PER_BUFFER);

    // SAFETY: this test serialises access with ENV and no MLX runtime is
    // initialised in the test process; the value is restored before returning.
    unsafe { std::env::set_var(ENV_MAX_MB_PER_BUFFER, "4096") };
    assert_eq!(CommitPolicy::from_env().unwrap().max_mb_per_buffer, 4096);

    unsafe { std::env::set_var(ENV_MAX_MB_PER_BUFFER, " 2048 ") };
    assert_eq!(CommitPolicy::from_env().unwrap().max_mb_per_buffer, 2048);

    unsafe { std::env::set_var(ENV_MAX_MB_PER_BUFFER, "0") };
    assert!(CommitPolicy::from_env().is_err());
    unsafe { std::env::set_var(ENV_MAX_MB_PER_BUFFER, "abc") };
    assert!(CommitPolicy::from_env().is_err());
    unsafe { std::env::set_var(ENV_MAX_MB_PER_BUFFER, "999999999999999") };
    assert!(CommitPolicy::from_env().is_err());

    match previous {
        Some(value) => unsafe { std::env::set_var(ENV_MAX_MB_PER_BUFFER, value) },
        None => unsafe { std::env::remove_var(ENV_MAX_MB_PER_BUFFER) },
    }
}

#[test]
fn apply_env_installs_the_default_cap() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let previous = std::env::var_os(ENV_MAX_MB_PER_BUFFER);
    let p = policy();
    apply_env(&p).unwrap();
    assert_eq!(
        std::env::var(ENV_MAX_MB_PER_BUFFER).unwrap(),
        p.max_mb_per_buffer.to_string()
    );
    match previous {
        Some(value) => unsafe { std::env::set_var(ENV_MAX_MB_PER_BUFFER, value) },
        None => unsafe { std::env::remove_var(ENV_MAX_MB_PER_BUFFER) },
    }
}
