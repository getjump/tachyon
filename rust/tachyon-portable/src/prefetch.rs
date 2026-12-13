//! Read-ahead of mapped weights for a device that reads them in place.
//!
//! When the weights do not fit in RAM, the pages a step needs come back from
//! disk as page faults: small reads, one at a time per thread, a fraction of
//! what the disk can do. [`Prefetcher`] instead hints the ranges a step will
//! read next (`MADV_WILLNEED`) from a background thread, so the kernel reads
//! them with large requests while the current layer computes. It changes when
//! pages arrive, never what they hold.
//!
//! Requests come at two priorities: the experts a step routed to, which it
//! waits for, are read before the next layers' weights, which are read ahead.
//! Requests are queued in slices, so a thread busy with a large weight turns
//! to an urgent request soon.
//!
//! `TACHYON_PORTABLE_PREFETCH=N` sets its threads (default 2); `0` turns it
//! off together with the random-access hints on the expert banks and host
//! tables. `TACHYON_PORTABLE_RESIDENT` is read here too; see [`resident`].

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

use crate::weights::{Access, Bytes, advise};

/// Default reader threads. Under a memory cap the thread that reads a page
/// also reclaims one for it, so a single thread lags the disk: in 1 GB, two
/// threads decode about 20% faster than one; more add nothing.
const DEFAULT_THREADS: usize = 2;

/// Most reader threads `TACHYON_PORTABLE_PREFETCH` may start: past this the
/// threads only contend for the disk.
const MAX_THREADS: usize = 64;

/// Requests are queued in slices of at most this many bytes, so a thread
/// busy with a large weight picks up an urgent request soon.
const SLICE: usize = 1 << 20;

/// Most slices one priority queue holds. Requests are hints: when a slow disk
/// falls behind, the backlog is dropped (the pages then fault in) instead of
/// growing without bound.
const MAX_QUEUED: usize = 256;

/// Read-ahead threads from `TACHYON_PORTABLE_PREFETCH`: `0` turns read-ahead
/// and the access hints off, `N` runs N threads (at most [`MAX_THREADS`]).
/// Always 0 without `madvise`.
pub(crate) fn threads() -> usize {
    if !cfg!(unix) {
        return 0;
    }
    match std::env::var("TACHYON_PORTABLE_PREFETCH") {
        Ok(v) => match v.trim().parse::<usize>() {
            Ok(0) => 0,
            Ok(n) => n.min(MAX_THREADS),
            Err(_) => DEFAULT_THREADS,
        },
        Err(_) => DEFAULT_THREADS,
    }
}

/// Whether read-ahead and access hints are on.
pub(crate) fn enabled() -> bool {
    threads() > 0
}

/// `TACHYON_PORTABLE_RESIDENT=1`: copy the weights every step reads into
/// process memory at load (see [`crate::weights::Bytes::resident`]).
pub(crate) fn resident() -> bool {
    std::env::var("TACHYON_PORTABLE_RESIDENT").is_ok_and(|v| v.trim() == "1")
}

/// How soon a request is needed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Priority {
    /// The step waits for it now.
    Now,
    /// Ahead of use: taken when nothing is due now.
    Ahead,
}

#[derive(Default)]
struct Queue {
    now: VecDeque<Bytes>,
    ahead: VecDeque<Bytes>,
    closed: bool,
}

/// Background threads that hint ranges as `WillNeed`, urgent requests
/// first, each priority in order.
pub(crate) struct Prefetcher {
    shared: Arc<(Mutex<Queue>, Condvar)>,
    workers: Vec<JoinHandle<()>>,
}

impl Prefetcher {
    /// `None` when no thread starts: the model then runs on faults.
    pub(crate) fn start(threads: usize) -> Option<Self> {
        let shared = Arc::new((Mutex::new(Queue::default()), Condvar::new()));
        let workers: Vec<JoinHandle<()>> = (0..threads)
            .filter_map(|i| {
                let shared = shared.clone();
                std::thread::Builder::new()
                    .name(format!("tachyon-prefetch-{i}"))
                    .spawn(move || work(&shared))
                    .ok()
            })
            .collect();
        if workers.is_empty() {
            return None;
        }
        Some(Self { shared, workers })
    }

    /// Queues `ranges` at `priority`; returns at once.
    pub(crate) fn request(&self, ranges: Vec<Bytes>, priority: Priority) {
        if ranges.is_empty() {
            return;
        }
        let (lock, wake) = &*self.shared;
        let Ok(mut q) = lock.lock() else { return };
        match priority {
            Priority::Now => {
                // The step blocks on these: read-ahead queued before them is
                // stale, and on a slow disk it would sit in front of the pages
                // the step waits for while the queue grows.
                q.ahead.clear();
                push(&mut q.now, ranges);
            }
            Priority::Ahead => push(&mut q.ahead, ranges),
        }
        drop(q);
        wake.notify_all();
    }
}

/// Queues `ranges` in slices, up to the queue's cap.
fn push(queue: &mut VecDeque<Bytes>, ranges: Vec<Bytes>) {
    for r in ranges {
        let mut at = 0;
        while at < r.len() && queue.len() < MAX_QUEUED {
            let n = SLICE.min(r.len() - at);
            queue.push_back(r.slice(at, n));
            at += n;
        }
    }
}

fn work(shared: &(Mutex<Queue>, Condvar)) {
    let (lock, wake) = shared;
    loop {
        let next = {
            let Ok(mut q) = lock.lock() else { return };
            loop {
                if let Some(r) = q.now.pop_front().or_else(|| q.ahead.pop_front()) {
                    break r;
                }
                if q.closed {
                    return;
                }
                q = match wake.wait(q) {
                    Ok(q) => q,
                    Err(_) => return,
                };
            }
        };
        advise(std::slice::from_ref(&next), Access::WillNeed);
    }
}

impl Drop for Prefetcher {
    fn drop(&mut self) {
        let (lock, wake) = &*self.shared;
        if let Ok(mut q) = lock.lock() {
            q.closed = true;
            q.now.clear();
            q.ahead.clear();
        }
        wake.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}
