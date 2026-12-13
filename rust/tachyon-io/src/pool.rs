use std::collections::VecDeque;
use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use crate::buf::Chunk;
use crate::file::ReadFile;

/// A byte range in one of the pool's files.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Segment {
    pub file: usize,
    pub offset: u64,
    pub len: usize,
}

/// High runs before any queued low task: a decode step waiting on a miss is
/// never stuck behind speculative prefetch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Priority {
    High,
    Low,
}

/// One physical read and the requested ranges it serves:
/// `(input index, offset inside the merged read, len)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Merged {
    pub seg: Segment,
    pub parts: Vec<(usize, usize, usize)>,
}

/// Merge ranges of the same file that touch or sit at most `max_gap` bytes
/// apart, up to `max_len` bytes per read. Overlapping and duplicate ranges are
/// served by one read. Every input index appears in exactly one part.
pub fn coalesce(segs: &[Segment], max_gap: u64, max_len: usize) -> Vec<Merged> {
    let mut order: Vec<usize> = (0..segs.len()).collect();
    order.sort_by_key(|&i| (segs[i].file, segs[i].offset, segs[i].len));
    let mut out: Vec<Merged> = Vec::new();
    for i in order {
        let s = segs[i];
        if let Some(cur) = out.last_mut() {
            let cur_end = cur.seg.offset + cur.seg.len as u64;
            let end = s.offset + s.len as u64;
            let new_len = end.max(cur_end) - cur.seg.offset;
            if cur.seg.file == s.file
                && s.offset <= cur_end + max_gap
                && (new_len as usize <= max_len || s.offset + s.len as u64 <= cur_end)
            {
                cur.seg.len = new_len as usize;
                cur.parts
                    .push((i, (s.offset - cur.seg.offset) as usize, s.len));
                continue;
            }
        }
        out.push(Merged {
            seg: s,
            parts: vec![(i, 0, s.len)],
        });
    }
    out
}

struct TicketState {
    remaining: usize,
    parts: Vec<Option<Chunk>>,
    error: Option<io::Error>,
    taken: bool,
}

/// Completion handle of one submitted batch.
pub struct Ticket {
    state: Mutex<TicketState>,
    cv: Condvar,
}

impl Ticket {
    fn new(parts: usize, reads: usize) -> Self {
        Self {
            state: Mutex::new(TicketState {
                remaining: reads,
                parts: (0..parts).map(|_| None).collect(),
                error: None,
                taken: false,
            }),
            cv: Condvar::new(),
        }
    }

    fn failed(parts: usize, error: io::Error) -> Self {
        let t = Self::new(parts, 0);
        t.state.lock().unwrap().error = Some(error);
        t
    }

    pub fn is_done(&self) -> bool {
        self.state.lock().unwrap().remaining == 0
    }

    /// Block until every read of the batch finished; the chunks come back in
    /// submission order. A ticket yields its chunks once.
    pub fn wait(&self) -> io::Result<Vec<Chunk>> {
        let mut st = self.state.lock().unwrap();
        while st.remaining > 0 {
            st = self.cv.wait(st).unwrap();
        }
        if let Some(e) = st.error.take() {
            return Err(e);
        }
        if st.taken {
            return Err(io::Error::other("ticket already consumed"));
        }
        st.taken = true;
        st.parts
            .drain(..)
            .map(|c| c.ok_or_else(|| io::Error::other("read part missing")))
            .collect()
    }

    fn complete(&self, result: io::Result<Vec<(usize, Chunk)>>) {
        let mut st = self.state.lock().unwrap();
        match result {
            Ok(parts) => {
                for (i, c) in parts {
                    st.parts[i] = Some(c);
                }
            }
            Err(e) => {
                st.error.get_or_insert(e);
            }
        }
        st.remaining -= 1;
        if st.remaining == 0 {
            self.cv.notify_all();
        }
    }
}

struct Task {
    merged: Merged,
    ticket: Arc<Ticket>,
}

struct Queue {
    high: VecDeque<Task>,
    low: VecDeque<Task>,
    stop: bool,
}

#[derive(Default)]
struct Counters {
    reads: AtomicU64,
    bytes: AtomicU64,
    requested: AtomicU64,
    busy_ns: AtomicU64,
}

/// Counters since the pool was built: physical reads and bytes, requested
/// bytes (smaller than `bytes` when gaps were read through), and summed
/// worker busy time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IoStats {
    pub reads: u64,
    pub bytes: u64,
    pub requested: u64,
    pub busy_ns: u64,
}

struct Shared {
    files: Vec<ReadFile>,
    queue: Mutex<Queue>,
    cv: Condvar,
    counters: Counters,
    max_gap: u64,
    max_len: usize,
}

/// Reader threads over a fixed set of files.
pub struct IoPool {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
}

/// Default reader threads: enough queue depth for an NVMe drive.
pub const DEFAULT_THREADS: usize = 8;
/// Most reader threads a pool starts: beyond this they only contend for the
/// device queue.
pub const MAX_THREADS: usize = 64;
/// Default largest coalesced read.
pub const DEFAULT_MAX_LEN: usize = 16 << 20;
/// Default gap read through when merging (bytes).
pub const DEFAULT_MAX_GAP: u64 = 64 << 10;

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok().and_then(|v| v.parse().ok())
}

impl IoPool {
    /// `threads` workers; `TACHYON_IO_GAP` / `TACHYON_IO_MAX_READ` override
    /// the coalescing gap and the largest merged read.
    pub fn new(files: Vec<ReadFile>, threads: usize) -> Self {
        let max_gap = env_usize("TACHYON_IO_GAP").map_or(DEFAULT_MAX_GAP, |v| v as u64);
        let max_len = env_usize("TACHYON_IO_MAX_READ").unwrap_or(DEFAULT_MAX_LEN);
        Self::with_coalescing(files, threads, max_gap, max_len)
    }

    pub fn with_coalescing(
        files: Vec<ReadFile>,
        threads: usize,
        max_gap: u64,
        max_len: usize,
    ) -> Self {
        let shared = Arc::new(Shared {
            files,
            queue: Mutex::new(Queue {
                high: VecDeque::new(),
                low: VecDeque::new(),
                stop: false,
            }),
            cv: Condvar::new(),
            counters: Counters::default(),
            max_gap,
            max_len: max_len.max(1),
        });
        // A thread that fails to start only leaves the pool with fewer: with
        // none, `submit` runs the reads on the calling thread.
        let threads = threads.clamp(1, MAX_THREADS);
        let handles: Vec<JoinHandle<()>> = (0..threads)
            .filter_map(|_| {
                let shared = Arc::clone(&shared);
                std::thread::Builder::new()
                    .name("tachyon-io".into())
                    .spawn(move || worker(&shared))
                    .ok()
            })
            .collect();
        Self { shared, handles }
    }

    /// Thread count from `TACHYON_IO_THREADS`, else [`DEFAULT_THREADS`].
    pub fn threads_from_env() -> usize {
        env_usize("TACHYON_IO_THREADS")
            .filter(|&n| n > 0)
            .unwrap_or(DEFAULT_THREADS)
            .min(MAX_THREADS)
    }

    pub fn files(&self) -> &[ReadFile] {
        &self.shared.files
    }

    pub fn threads(&self) -> usize {
        self.handles.len()
    }

    /// Queue a batch; the ticket completes when every range is read.
    pub fn submit(&self, segs: &[Segment], priority: Priority) -> Arc<Ticket> {
        if let Some(bad) = segs.iter().find(|s| s.file >= self.shared.files.len()) {
            return Arc::new(Ticket::failed(
                segs.len(),
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "segment names file {} of {}",
                        bad.file,
                        self.shared.files.len()
                    ),
                ),
            ));
        }
        let merged = coalesce(segs, self.shared.max_gap, self.shared.max_len);
        let ticket = Arc::new(Ticket::new(segs.len(), merged.len()));
        if merged.is_empty() {
            return ticket;
        }
        let requested: u64 = segs.iter().map(|s| s.len as u64).sum();
        self.shared
            .counters
            .requested
            .fetch_add(requested, Ordering::Relaxed);
        {
            let mut q = self.shared.queue.lock().unwrap();
            for m in merged {
                let task = Task {
                    merged: m,
                    ticket: Arc::clone(&ticket),
                };
                match priority {
                    Priority::High => q.high.push_back(task),
                    Priority::Low => q.low.push_back(task),
                }
            }
        }
        self.shared.cv.notify_all();
        if self.handles.is_empty() {
            // No reader thread could start (out of threads): serve the queue
            // here rather than leave every ticket waiting forever.
            drain(&self.shared);
        }
        ticket
    }

    /// Submit and wait.
    pub fn read(&self, segs: &[Segment], priority: Priority) -> io::Result<Vec<Chunk>> {
        self.submit(segs, priority).wait()
    }

    /// Drop low-priority reads that have not started; their tickets fail with
    /// `Interrupted`. Returns how many reads were dropped.
    pub fn cancel_low(&self) -> usize {
        let dropped: Vec<Task> = {
            let mut q = self.shared.queue.lock().unwrap();
            q.low.drain(..).collect()
        };
        let n = dropped.len();
        for t in dropped {
            t.ticket.complete(Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "prefetch cancelled",
            )));
        }
        n
    }

    /// Move the not-yet-started low-priority reads of `ticket` to the front
    /// of the high queue: someone is now blocked on them.
    pub fn promote(&self, ticket: &Arc<Ticket>) -> usize {
        let mut q = self.shared.queue.lock().unwrap();
        let mut moved = Vec::new();
        let mut rest = VecDeque::with_capacity(q.low.len());
        for t in q.low.drain(..) {
            if Arc::ptr_eq(&t.ticket, ticket) {
                moved.push(t);
            } else {
                rest.push_back(t);
            }
        }
        q.low = rest;
        let n = moved.len();
        for t in moved.into_iter().rev() {
            q.high.push_front(t);
        }
        n
    }

    /// Drop the not-yet-started low-priority reads of `ticket`; the ticket
    /// then fails with `Interrupted` once its started reads finish.
    pub fn cancel(&self, ticket: &Arc<Ticket>) -> usize {
        let dropped: Vec<Task> = {
            let mut q = self.shared.queue.lock().unwrap();
            let mut keep = VecDeque::with_capacity(q.low.len());
            let mut dropped = Vec::new();
            for t in q.low.drain(..) {
                if Arc::ptr_eq(&t.ticket, ticket) {
                    dropped.push(t);
                } else {
                    keep.push_back(t);
                }
            }
            q.low = keep;
            dropped
        };
        let n = dropped.len();
        for t in dropped {
            t.ticket.complete(Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "prefetch cancelled",
            )));
        }
        n
    }

    pub fn stats(&self) -> IoStats {
        let c = &self.shared.counters;
        IoStats {
            reads: c.reads.load(Ordering::Relaxed),
            bytes: c.bytes.load(Ordering::Relaxed),
            requested: c.requested.load(Ordering::Relaxed),
            busy_ns: c.busy_ns.load(Ordering::Relaxed),
        }
    }
}

impl Drop for IoPool {
    fn drop(&mut self) {
        self.cancel_low();
        self.shared.queue.lock().unwrap().stop = true;
        self.shared.cv.notify_all();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn worker(shared: &Shared) {
    loop {
        let task = {
            let mut q = shared.queue.lock().unwrap();
            loop {
                if let Some(t) = q.high.pop_front() {
                    break Some(t);
                }
                if let Some(t) = q.low.pop_front() {
                    break Some(t);
                }
                if q.stop {
                    break None;
                }
                q = shared.cv.wait(q).unwrap();
            }
        };
        let Some(task) = task else { return };
        perform(shared, task);
    }
}

/// Serves every queued read on this thread, for a pool without workers.
fn drain(shared: &Shared) {
    loop {
        let task = {
            let mut q = shared.queue.lock().unwrap();
            q.high.pop_front().or_else(|| q.low.pop_front())
        };
        let Some(task) = task else { return };
        perform(shared, task);
    }
}

/// One physical read of `task`'s merged range, then its ticket completes.
fn perform(shared: &Shared, task: Task) {
    let t0 = Instant::now();
    let seg = task.merged.seg;
    let result = shared.files[seg.file]
        .read_at(seg.offset, seg.len)
        .map(|chunk| {
            task.merged
                .parts
                .iter()
                .map(|&(i, off, len)| (i, chunk.sub(off, len)))
                .collect::<Vec<_>>()
        });
    let c = &shared.counters;
    c.busy_ns
        .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    if result.is_ok() {
        c.reads.fetch_add(1, Ordering::Relaxed);
        c.bytes.fetch_add(seg.len as u64, Ordering::Relaxed);
    }
    task.ticket.complete(result);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::file::{ALIGN, CacheMode};
    use std::io::Write;

    fn seg(file: usize, offset: u64, len: usize) -> Segment {
        Segment { file, offset, len }
    }

    #[test]
    fn coalesce_merges_adjacent_and_keeps_order_map() {
        let segs = [
            seg(0, 100, 10),
            seg(0, 0, 50),
            seg(0, 50, 50),
            seg(1, 0, 10),
            seg(0, 300, 10),
        ];
        let m = coalesce(&segs, 0, 1 << 20);
        assert_eq!(m.len(), 3);
        assert_eq!(m[0].seg, seg(0, 0, 110));
        assert_eq!(m[0].parts, vec![(1, 0, 50), (2, 50, 50), (0, 100, 10)]);
        assert_eq!(m[1].seg, seg(0, 300, 10));
        assert_eq!(m[2].seg, seg(1, 0, 10));
        let gap = coalesce(&segs, 200, 1 << 20);
        assert_eq!(gap.len(), 2);
        assert_eq!(gap[0].seg, seg(0, 0, 310));
        let capped = coalesce(&segs, 0, 60);
        assert_eq!(capped.len(), 4);
    }

    #[test]
    fn coalesce_handles_overlap_and_duplicates() {
        let segs = [seg(0, 0, 100), seg(0, 50, 20), seg(0, 0, 100)];
        let m = coalesce(&segs, 0, 1 << 20);
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].seg, seg(0, 0, 100));
        assert_eq!(m[0].parts.len(), 3);
    }

    fn file_with(name: &str, len: usize) -> (std::path::PathBuf, Vec<u8>) {
        let dir = std::env::temp_dir().join(format!("tachyon-io-pool-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        let data: Vec<u8> = (0..len).map(|i| (i * 7 % 253) as u8).collect();
        std::fs::File::create(&path)
            .unwrap()
            .write_all(&data)
            .unwrap();
        (path, data)
    }

    #[test]
    fn promote_and_cancel_low_reads() {
        let (pa, da) = file_with("c.bin", 64 * ALIGN);
        let files = vec![ReadFile::open(&pa, CacheMode::Buffered).unwrap()];
        // No coalescing: one task per segment.
        let pool = IoPool::with_coalescing(files, 1, 0, ALIGN);
        // Keep the single worker busy so the low tasks stay queued.
        let busy: Vec<Segment> = (0..32).map(|i| seg(0, (i * ALIGN) as u64, ALIGN)).collect();
        let hold = pool.submit(&busy, Priority::High);
        let low_a = pool.submit(
            &[seg(0, 0, 10), seg(0, 2 * ALIGN as u64, 10)],
            Priority::Low,
        );
        let low_b = pool.submit(&[seg(0, 5, 10)], Priority::Low);
        pool.promote(&low_a);
        // The worker is normally still on the high batch; if it already got
        // to `low_b`, the read simply completes.
        match pool.cancel(&low_b) {
            1 => assert!(low_b.wait().is_err()),
            _ => assert_eq!(low_b.wait().unwrap()[0].as_slice(), &da[5..15]),
        }
        let a = low_a.wait().unwrap();
        assert_eq!(a[0].as_slice(), &da[0..10]);
        assert_eq!(a[1].as_slice(), &da[2 * ALIGN..2 * ALIGN + 10]);
        assert_eq!(hold.wait().unwrap().len(), 32);
    }

    #[test]
    fn pool_reads_batches_in_order_both_modes() {
        let (pa, da) = file_with("a.bin", 8 * ALIGN + 17);
        let (pb, db) = file_with("b.bin", 3 * ALIGN);
        for mode in [CacheMode::Buffered, CacheMode::Direct] {
            let files = vec![
                ReadFile::open(&pa, mode).unwrap(),
                ReadFile::open(&pb, mode).unwrap(),
            ];
            let pool = IoPool::with_coalescing(files, 3, 4096, 3 * ALIGN);
            let segs = vec![
                seg(0, 8 * ALIGN as u64, 17),
                seg(1, 5, 1000),
                seg(0, 0, ALIGN),
                seg(0, ALIGN as u64, ALIGN),
                seg(0, 1, 2),
                seg(1, 2 * ALIGN as u64, ALIGN),
            ];
            for prio in [Priority::High, Priority::Low] {
                let chunks = pool.read(&segs, prio).unwrap();
                assert_eq!(chunks.len(), segs.len());
                for (s, c) in segs.iter().zip(&chunks) {
                    let src = if s.file == 0 { &da } else { &db };
                    assert_eq!(
                        c.as_slice(),
                        &src[s.offset as usize..s.offset as usize + s.len]
                    );
                }
            }
            let st = pool.stats();
            assert!(st.reads > 0 && st.bytes >= st.requested / 2);
            assert!(pool.read(&[], Priority::High).unwrap().is_empty());
            assert!(pool.read(&[seg(5, 0, 1)], Priority::High).is_err());
            assert!(
                pool.read(&[seg(1, 3 * ALIGN as u64, 1)], Priority::High)
                    .is_err()
            );
        }
    }
}
