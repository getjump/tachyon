//! Deterministic response id generation.

use std::sync::atomic::{AtomicU64, Ordering};

/// Monotonic id source. Tests fix the clock, so ids alone make goldens stable.
#[derive(Debug, Default)]
pub struct Ids {
    next: AtomicU64,
}

impl Ids {
    pub fn next(&self, prefix: &str) -> String {
        format!("{prefix}{}", self.next.fetch_add(1, Ordering::SeqCst))
    }
}
