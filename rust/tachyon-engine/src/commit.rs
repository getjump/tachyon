//! Commit policy: exactly one graph boundary per decode step.
//!
//! MLX evaluates lazily: a decode step builds a graph of arrays, and nothing
//! touches the device until `mx::eval` / `mx::async_eval` runs. Every eval is a
//! synchronisation point; committing more often than once per step (per op,
//! per tensor) stalls the GPU, committing less often loses the overlap between
//! CPU graph construction and GPU work. This module owns that boundary.
//!
//! - [`CommitPolicy`] is the configuration: the per-command-buffer cap
//!   (`MLX_MAX_MB_PER_BUFFER`, default 2048 MiB), one eval per step, and
//!   async eval. `MLX_MAX_MB_PER_BUFFER=2048` is worth +11.9–13.7% on MoE
//!   decode and +12–14% at 32k context versus the MLX default.
//! - [`Committer`] runs one step and performs exactly one eval, never before
//!   the step has finished and never at all when the step fails.
//! - [`apply_env`] installs the buffer cap into the process before MLX
//!   initialises its Metal device.

use std::env::{self, VarError};
use std::ffi::OsStr;

use tachyon_core::Error;

/// Environment variable MLX reads for the per-command-buffer cap, in MiB.
pub const ENV_MAX_MB_PER_BUFFER: &str = "MLX_MAX_MB_PER_BUFFER";

/// Default cap in MiB. The research knee: 1024 does nothing, 4096 is slightly
/// worse than the 2048 default.
pub const DEFAULT_MAX_MB_PER_BUFFER: usize = 2048;

/// Largest cap [`CommitPolicy::validate`] accepts, in MiB (1 TiB). Anything
/// larger is a unit mistake, not a buffer size.
pub const MAX_MB_PER_BUFFER: usize = 1024 * 1024;

/// How the decode loop commits a step.
///
/// The three settings are independent: the buffer cap is an MLX allocator
/// setting, the eval count is a scheduling decision, and async eval is an
/// overlap decision. Defaults are the measured configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommitPolicy {
    /// Per-command-buffer cap handed to MLX, in MiB.
    pub max_mb_per_buffer: usize,
    /// Exactly one `eval` at the end of every step. `false` leaves the graph
    /// staged for a later boundary; this committer then never evaluates.
    pub one_eval_per_step: bool,
    /// Use `mx::async_eval` instead of a blocking `mx::eval`. The step is
    /// still committed once; only the wait moves.
    pub async_eval: bool,
}

impl Default for CommitPolicy {
    fn default() -> Self {
        Self {
            max_mb_per_buffer: DEFAULT_MAX_MB_PER_BUFFER,
            one_eval_per_step: true,
            async_eval: true,
        }
    }
}

impl CommitPolicy {
    /// Read the policy from the process environment.
    ///
    /// `MLX_MAX_MB_PER_BUFFER` is read as MiB; unset means
    /// [`DEFAULT_MAX_MB_PER_BUFFER`]. A non-numeric, zero, or absurdly large
    /// value is [`Error::InvalidConfig`] rather than a silently clamped cap.
    /// `one_eval_per_step` and `async_eval` default to on; the decode loop
    /// overrides them in code, not through the environment.
    pub fn from_env() -> Result<Self, Error> {
        Self::from_lookup(|key| env::var(key))
    }

    /// [`Self::from_env`] with the environment lookup supplied, so tests and
    /// callers can parse a value without mutating the process environment.
    fn from_lookup(lookup: impl Fn(&str) -> Result<String, VarError>) -> Result<Self, Error> {
        let policy = match lookup(ENV_MAX_MB_PER_BUFFER) {
            Ok(raw) => Self {
                max_mb_per_buffer: parse_mb(&raw)?,
                ..Self::default()
            },
            Err(VarError::NotPresent) => Self::default(),
            Err(VarError::NotUnicode(value)) => {
                return Err(Error::InvalidConfig(format!(
                    "{ENV_MAX_MB_PER_BUFFER}={value:?}: must be UTF-8 digits"
                )));
            }
        };
        policy.validate()?;
        Ok(policy)
    }

    /// Reject caps MLX cannot mean anything useful with: zero (no buffer) and
    /// anything above 1 TiB (almost certainly bytes passed as MiB).
    pub fn validate(&self) -> Result<(), Error> {
        let mb = self.max_mb_per_buffer;
        if mb == 0 {
            return Err(Error::InvalidConfig(format!(
                "{ENV_MAX_MB_PER_BUFFER}={mb}: must be at least 1 MiB"
            )));
        }
        if mb > MAX_MB_PER_BUFFER {
            return Err(Error::InvalidConfig(format!(
                "{ENV_MAX_MB_PER_BUFFER}={mb}: must be at most {MAX_MB_PER_BUFFER} MiB"
            )));
        }
        Ok(())
    }
}

fn parse_mb(raw: &str) -> Result<usize, Error> {
    raw.trim().parse::<usize>().map_err(|_| {
        Error::InvalidConfig(format!(
            "{ENV_MAX_MB_PER_BUFFER}={raw:?}: expected whole MiB, e.g. 2048"
        ))
    })
}

/// The graph boundary the decode loop commits through.
///
/// Implemented for any `FnMut() -> Result<(), Error>` closure, so the MLX
/// layer supplies it at wiring time (the closure owns or shares the arrays the
/// step staged and calls `tachyon_mlx::eval` once).
pub trait Eval {
    /// Materialise everything the step staged. Exactly one call per commit.
    fn eval(&mut self) -> Result<(), Error>;

    /// Non-blocking boundary. The bridge has no `async_eval` yet, so the
    /// default is the synchronous boundary; that is still one eval per step.
    fn async_eval(&mut self) -> Result<(), Error> {
        self.eval()
    }
}

impl<F> Eval for F
where
    F: FnMut() -> Result<(), Error>,
{
    fn eval(&mut self) -> Result<(), Error> {
        self()
    }
}

/// Runs a step and commits it with exactly one eval.
///
/// The step's closure builds the graph (and stages its output arrays wherever
/// the eval sink expects them); the return value carries the error only, so
/// nothing can be evaluated before the step returns.
pub struct Committer<E: Eval> {
    policy: CommitPolicy,
    eval: E,
}

impl<E: Eval> Committer<E> {
    pub fn new(policy: CommitPolicy, eval: E) -> Self {
        Self { policy, eval }
    }

    pub fn policy(&self) -> &CommitPolicy {
        &self.policy
    }

    /// Run `step`, then evaluate once.
    ///
    /// Ordering is strict: the step runs to completion, then a single eval
    /// happens. A failing step propagates its error and evaluates nothing, so
    /// a half-built graph never reaches the device.
    pub fn commit(&mut self, step: impl FnOnce() -> Result<(), Error>) -> Result<(), Error> {
        step()?;
        if !self.policy.one_eval_per_step {
            return Ok(());
        }
        if self.policy.async_eval {
            self.eval.async_eval()
        } else {
            self.eval.eval()
        }
    }
}

/// Failure applying the buffer cap.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApplyError {
    /// The policy itself is unusable; MLX was not touched.
    Invalid(String),
    /// The MLX bridge exposes no runtime buffer-cap setter, so the cap could
    /// only be delivered through the environment before Metal initialises.
    Unsupported(&'static str),
}

impl std::fmt::Display for ApplyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(message) => write!(f, "invalid commit policy: {message}"),
            Self::Unsupported(what) => write!(f, "unsupported: {what}"),
        }
    }
}

impl std::error::Error for ApplyError {}

/// Transport that installs the per-command-buffer cap into MLX.
///
/// MLX 0.32 has no runtime setter: `max_mb_per_buffer()` reads
/// `MLX_MAX_MB_PER_BUFFER` once into a function-local static, and the Metal
/// device captures it at construction. So the environment is the only working
/// transport today; `tachyon-mlx` will add a bridge transport once it exposes
/// the setter, and [`apply_env`] switches to it without changing the policy.
pub trait BufferCap {
    fn set_max_mb_per_buffer(&self, mb: usize) -> Result<(), ApplyError>;
}

/// Environment transport: writes `MLX_MAX_MB_PER_BUFFER` for MLX's lazy read.
pub struct EnvVarCap;

impl BufferCap for EnvVarCap {
    fn set_max_mb_per_buffer(&self, mb: usize) -> Result<(), ApplyError> {
        let value = mb.to_string();
        let current = env::var_os(ENV_MAX_MB_PER_BUFFER);
        if current.as_deref() == Some(OsStr::new(&value)) {
            return Ok(());
        }
        // SAFETY: MLX reads the variable once, before any graph is evaluated,
        // and the caller of `apply_env` guarantees startup: no MLX work and no
        // thread reading the environment is running yet.
        unsafe { env::set_var(ENV_MAX_MB_PER_BUFFER, &value) };
        Ok(())
    }
}

/// Apply the policy's buffer cap through `cap`, after validating it.
pub fn apply(policy: &CommitPolicy, cap: &dyn BufferCap) -> Result<(), ApplyError> {
    policy
        .validate()
        .map_err(|err| ApplyError::Invalid(err.to_string()))?;
    cap.set_max_mb_per_buffer(policy.max_mb_per_buffer)
}

/// Install the policy's buffer cap into the process.
///
/// Must run before the first MLX array operation: MLX reads the variable once,
/// lazily, and a later write is never observed. Run it on the startup thread
/// with no MLX worker alive.
///
/// `tachyon-mlx` does not expose a setter yet (R1b), so the environment is the
/// only transport; once it does, this becomes a direct bridge call and the
/// alternative is [`ApplyError::Unsupported`] when that call is unavailable.
pub fn apply_env(policy: &CommitPolicy) -> Result<(), ApplyError> {
    apply(policy, &EnvVarCap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};

    fn lookup(value: Option<String>) -> impl Fn(&str) -> Result<String, VarError> {
        move |_| value.clone().ok_or(VarError::NotPresent)
    }

    #[test]
    fn default_policy_is_the_measured_configuration() {
        let policy = CommitPolicy::default();
        assert_eq!(policy.max_mb_per_buffer, 2048);
        assert!(policy.one_eval_per_step);
        assert!(policy.async_eval);
        assert!(policy.validate().is_ok());
    }

    #[test]
    fn from_env_defaults_to_2048_when_unset() {
        let policy = CommitPolicy::from_lookup(lookup(None)).unwrap();
        assert_eq!(policy, CommitPolicy::default());
    }

    #[test]
    fn from_env_parses_the_override() {
        let policy = CommitPolicy::from_lookup(lookup(Some("1024".into()))).unwrap();
        assert_eq!(policy.max_mb_per_buffer, 1024);
        assert!(policy.one_eval_per_step);
        assert!(policy.async_eval);
    }

    #[test]
    fn from_env_rejects_zero() {
        let err = CommitPolicy::from_lookup(lookup(Some("0".into()))).unwrap_err();
        assert!(matches!(err, Error::InvalidConfig(_)), "{err}");
    }

    #[test]
    fn from_env_rejects_non_numeric() {
        let err = CommitPolicy::from_lookup(lookup(Some("2g".into()))).unwrap_err();
        assert!(matches!(err, Error::InvalidConfig(_)), "{err}");
    }

    #[test]
    fn from_env_rejects_absurd_cap() {
        let raw = (MAX_MB_PER_BUFFER + 1).to_string();
        let err = CommitPolicy::from_lookup(lookup(Some(raw))).unwrap_err();
        assert!(matches!(err, Error::InvalidConfig(_)), "{err}");
    }

    #[test]
    fn from_env_rejects_non_unicode() {
        let err =
            CommitPolicy::from_lookup(|_| Err(VarError::NotUnicode(OsStr::new("2048").to_owned())))
                .unwrap_err();
        assert!(matches!(err, Error::InvalidConfig(_)), "{err}");
    }

    #[test]
    fn commit_runs_the_step_before_its_one_eval() {
        let log = RefCell::new(Vec::new());
        let mut committer = Committer::new(CommitPolicy::default(), || {
            log.borrow_mut().push("eval");
            Ok(())
        });
        committer
            .commit(|| {
                log.borrow_mut().push("step");
                Ok(())
            })
            .unwrap();
        assert_eq!(*log.borrow(), ["step", "eval"]);
    }

    #[test]
    fn commit_evaluates_once_per_step() {
        let evals = Cell::new(0);
        let mut committer = Committer::new(CommitPolicy::default(), || {
            evals.set(evals.get() + 1);
            Ok(())
        });
        committer.commit(|| Ok(())).unwrap();
        assert_eq!(evals.get(), 1);
        committer.commit(|| Ok(())).unwrap();
        assert_eq!(evals.get(), 2);
    }

    #[test]
    fn commit_does_not_eval_a_failing_step() {
        let evals = Cell::new(0);
        let mut committer = Committer::new(CommitPolicy::default(), || {
            evals.set(evals.get() + 1);
            Ok(())
        });
        let err = committer
            .commit(|| Err(Error::InvalidConfig("half a graph".into())))
            .unwrap_err();
        assert!(matches!(err, Error::InvalidConfig(_)), "{err}");
        assert_eq!(evals.get(), 0);
    }

    #[test]
    fn commit_selects_the_async_boundary() {
        struct Sink {
            sync: Cell<usize>,
            async_: Cell<usize>,
        }
        impl Eval for Sink {
            fn eval(&mut self) -> Result<(), Error> {
                self.sync.set(self.sync.get() + 1);
                Ok(())
            }
            fn async_eval(&mut self) -> Result<(), Error> {
                self.async_.set(self.async_.get() + 1);
                Ok(())
            }
        }

        let sink = Sink {
            sync: Cell::new(0),
            async_: Cell::new(0),
        };
        let mut committer = Committer::new(CommitPolicy::default(), sink);
        committer.commit(|| Ok(())).unwrap();
        assert_eq!(committer.eval.async_.get(), 1);
        assert_eq!(committer.eval.sync.get(), 0);

        let sink = Sink {
            sync: Cell::new(0),
            async_: Cell::new(0),
        };
        let mut committer = Committer::new(
            CommitPolicy {
                async_eval: false,
                ..CommitPolicy::default()
            },
            sink,
        );
        committer.commit(|| Ok(())).unwrap();
        assert_eq!(committer.eval.sync.get(), 1);
        assert_eq!(committer.eval.async_.get(), 0);
    }

    #[test]
    fn commit_without_one_eval_policy_stages_the_graph() {
        let evals = Cell::new(0);
        let mut committer = Committer::new(
            CommitPolicy {
                one_eval_per_step: false,
                ..CommitPolicy::default()
            },
            || {
                evals.set(evals.get() + 1);
                Ok(())
            },
        );
        committer.commit(|| Ok(())).unwrap();
        assert_eq!(evals.get(), 0);
    }

    #[test]
    fn apply_forwards_the_validated_cap() {
        struct Sink(Cell<Option<usize>>);
        impl BufferCap for Sink {
            fn set_max_mb_per_buffer(&self, mb: usize) -> Result<(), ApplyError> {
                self.0.set(Some(mb));
                Ok(())
            }
        }

        let sink = Sink(Cell::new(None));
        apply(
            &CommitPolicy {
                max_mb_per_buffer: 1024,
                ..CommitPolicy::default()
            },
            &sink,
        )
        .unwrap();
        assert_eq!(sink.0.get(), Some(1024));

        let sink = Sink(Cell::new(None));
        let err = apply(
            &CommitPolicy {
                max_mb_per_buffer: 0,
                ..CommitPolicy::default()
            },
            &sink,
        )
        .unwrap_err();
        assert!(matches!(err, ApplyError::Invalid(_)), "{err}");
        assert_eq!(sink.0.get(), None);
    }
}
