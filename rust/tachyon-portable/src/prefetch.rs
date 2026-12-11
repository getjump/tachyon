//! Read-ahead of mapped weights for a device that reads them in place.
//!
//! When the weights do not fit in RAM, the pages a step needs come back from
//! disk as page faults: small reads, one at a time per thread, a fraction of
//! what the disk can do. [`Prefetcher`] instead hints the ranges a step will
//! read next (`MADV_WILLNEED`) from a background thread, so the kernel reads
//! them with large requests while the current layer computes. It changes when
//! pages arrive, never what they hold.
//!
//! `TACHYON_PORTABLE_PREFETCH=N` sets its threads (default 2); `0` turns it
//! off together with the random-access hints on the expert banks and host
//! tables.

use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crate::weights::{Access, Bytes, advise};

/// Default reader threads. Under a memory cap the thread that reads a page
/// also reclaims one for it, so a single thread lags the disk: in 1 GB, two
/// threads decode about 20% faster than one; more add nothing.
const DEFAULT_THREADS: usize = 2;

/// Read-ahead threads from `TACHYON_PORTABLE_PREFETCH`: `0` turns read-ahead
/// and the access hints off, `N` runs N threads. Always 0 without `madvise`.
pub(crate) fn threads() -> usize {
    if !cfg!(unix) {
        return 0;
    }
    match std::env::var("TACHYON_PORTABLE_PREFETCH") {
        Ok(v) => v.trim().parse().unwrap_or(DEFAULT_THREADS),
        Err(_) => DEFAULT_THREADS,
    }
}

/// Whether read-ahead and access hints are on.
pub(crate) fn enabled() -> bool {
    threads() > 0
}

/// Background threads that hint ranges as `WillNeed`, each request whole,
/// requests taken in order.
pub(crate) struct Prefetcher {
    tx: Option<Sender<Vec<Bytes>>>,
    workers: Vec<JoinHandle<()>>,
}

impl Prefetcher {
    /// `None` when no thread starts: the model then runs on faults.
    pub(crate) fn start(threads: usize) -> Option<Self> {
        let (tx, rx) = channel::<Vec<Bytes>>();
        let rx: Arc<Mutex<Receiver<Vec<Bytes>>>> = Arc::new(Mutex::new(rx));
        let workers: Vec<JoinHandle<()>> = (0..threads)
            .filter_map(|i| {
                let rx = rx.clone();
                std::thread::Builder::new()
                    .name(format!("tachyon-prefetch-{i}"))
                    .spawn(move || {
                        loop {
                            let next = rx.lock().map(|r| r.recv());
                            match next {
                                Ok(Ok(ranges)) => advise(&ranges, Access::WillNeed),
                                _ => break,
                            }
                        }
                    })
                    .ok()
            })
            .collect();
        if workers.is_empty() {
            return None;
        }
        Some(Self {
            tx: Some(tx),
            workers,
        })
    }

    /// Queues `ranges`; returns at once.
    pub(crate) fn request(&self, ranges: Vec<Bytes>) {
        if let (false, Some(tx)) = (ranges.is_empty(), &self.tx) {
            let _ = tx.send(ranges);
        }
    }
}

impl Drop for Prefetcher {
    fn drop(&mut self) {
        self.tx.take();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}
