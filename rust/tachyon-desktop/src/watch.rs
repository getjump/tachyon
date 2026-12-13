//! Background watches over a running server: swap growth (the memory
//! guard), idle time (idle stop) and an hour of samples for the charts.

use serde::Serialize;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

const GB: u64 = 1_000_000_000;
const WINDOW: Duration = Duration::from_secs(60);
pub const WARN_GROWTH: u64 = GB;
pub const CRITICAL_GROWTH: u64 = 3 * GB;
const CLEAR_GROWTH: u64 = GB / 4;

#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Level {
    Ok,
    Warn,
    Critical,
}

/// Swap growth over the last minute. macOS grows swap files on demand, so a
/// fast climb, not the total, is what precedes a stalled machine.
pub struct Guard {
    samples: VecDeque<(Instant, u64)>,
    pub level: Level,
}

impl Guard {
    pub fn new() -> Self {
        Self {
            samples: VecDeque::new(),
            level: Level::Ok,
        }
    }

    /// Bytes swap grew by within the window.
    pub fn growth(&self) -> u64 {
        let Some(&(_, now)) = self.samples.back() else {
            return 0;
        };
        let low = self.samples.iter().map(|s| s.1).min().unwrap_or(now);
        now.saturating_sub(low)
    }

    /// Takes a sample; returns the new level when it rose.
    pub fn observe(
        &mut self,
        now: Instant,
        swap_used: u64,
        mem_available: u64,
        mem_total: u64,
    ) -> Option<Level> {
        self.samples.push_back((now, swap_used));
        while self
            .samples
            .front()
            .is_some_and(|s| now.duration_since(s.0) > WINDOW)
        {
            self.samples.pop_front();
        }
        let g = self.growth();
        let starving = mem_total > 0 && mem_available < mem_total / 50;
        let level = if g >= CRITICAL_GROWTH || (starving && g >= GB / 2) {
            Level::Critical
        } else if g >= WARN_GROWTH {
            Level::Warn
        } else if g < CLEAR_GROWTH || self.level == Level::Ok {
            // Between the clear and warn marks the level holds: no flapping.
            Level::Ok
        } else {
            Level::Warn
        };
        let rose = level > self.level;
        self.level = level;
        rose.then_some(level)
    }

    pub fn reset(&mut self) {
        self.samples.clear();
        self.level = Level::Ok;
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Sample {
    /// Seconds since the Unix epoch.
    pub t: u64,
    pub tps: Option<f64>,
    pub rss: Option<u64>,
    pub swap: u64,
    pub used: u64,
}

pub struct History {
    samples: VecDeque<Sample>,
    cap: usize,
}

impl History {
    pub fn new(cap: usize) -> Self {
        Self {
            samples: VecDeque::new(),
            cap,
        }
    }
    pub fn push(&mut self, s: Sample) {
        self.samples.push_back(s);
        while self.samples.len() > self.cap {
            self.samples.pop_front();
        }
    }
    pub fn all(&self) -> Vec<Sample> {
        self.samples.iter().cloned().collect()
    }
}

/// Decides whether the server did anything since the last look: a request in
/// the queue, new latency figures, a generation that finished (the counter
/// of finished requests went up) or CPU time in the server process. The
/// counter is what catches a backend whose requests are over between two
/// looks, such as the mock one.
pub struct Activity {
    sig: String,
    finished: Option<f64>,
    sys: sysinfo::System,
}

impl Activity {
    pub fn new() -> Self {
        Self {
            sig: String::new(),
            finished: None,
            sys: sysinfo::System::new(),
        }
    }

    /// `finished` is the generations the server has finished or failed since
    /// it started, summed over its clients ([`finished_requests`]).
    pub fn busy(
        &mut self,
        pid: Option<u32>,
        metrics: &std::collections::BTreeMap<String, f64>,
        finished: f64,
    ) -> bool {
        let get = |k: &str| metrics.get(k).copied().unwrap_or(0.0);
        let sig = format!("{}|{}", get("tachyon_ttft_ms"), get("tachyon_itl_ms"));
        let changed = !self.sig.is_empty() && sig != self.sig;
        self.sig = sig;
        // A lower figure is a restarted server: a new baseline, not work.
        let counted = self.finished.is_some_and(|before| finished > before);
        self.finished = Some(finished);
        let cpu = pid.is_some_and(|pid| {
            let pid = sysinfo::Pid::from_u32(pid);
            self.sys.refresh_processes_specifics(
                sysinfo::ProcessesToUpdate::Some(&[pid]),
                true,
                sysinfo::ProcessRefreshKind::nothing().with_cpu(),
            );
            self.sys.process(pid).is_some_and(|p| p.cpu_usage() > 15.0)
        });
        changed || counted || cpu || get("tachyon_queue_depth") > 0.0
    }
}

/// Generations a server has finished or failed since it started, from its
/// per-client series.
pub fn finished_requests(
    clients: &std::collections::BTreeMap<String, crate::server::ClientStats>,
) -> f64 {
    clients.values().map(|c| c.requests + c.failed).sum()
}

/// Decides whether to stop an idle server. A busy server renews the timer;
/// `minutes == 0` disables the stop.
pub fn idle_stop_due(last_activity: &mut Instant, now: Instant, busy: bool, minutes: u32) -> bool {
    if busy {
        *last_activity = now;
        return false;
    }
    minutes > 0
        && now.saturating_duration_since(*last_activity)
            >= Duration::from_secs(u64::from(minutes) * 60)
}

pub fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_rises_on_fast_growth_and_clears_when_it_stops() {
        let mut g = Guard::new();
        let t = Instant::now();
        let total = 48 * GB;
        assert_eq!(g.observe(t, 2 * GB, 10 * GB, total), None);
        assert_eq!(
            g.observe(t + Duration::from_secs(10), 2 * GB + GB / 2, 10 * GB, total),
            None
        );
        assert_eq!(
            g.observe(t + Duration::from_secs(20), 3 * GB + GB / 5, 10 * GB, total),
            Some(Level::Warn)
        );
        assert_eq!(
            g.observe(t + Duration::from_secs(30), 3 * GB + GB / 2, 10 * GB, total),
            None
        );
        assert_eq!(
            g.observe(t + Duration::from_secs(40), 5 * GB + GB / 2, 10 * GB, total),
            Some(Level::Critical)
        );
        for i in 0..8 {
            g.observe(
                t + Duration::from_secs(110 + i * 10),
                5 * GB + GB / 2,
                10 * GB,
                total,
            );
        }
        assert_eq!(g.level, Level::Ok);
    }

    #[test]
    fn starving_memory_is_critical_sooner() {
        let mut g = Guard::new();
        let t = Instant::now();
        g.observe(t, 0, GB / 2, 48 * GB);
        assert_eq!(
            g.observe(t + Duration::from_secs(5), GB * 6 / 10, GB / 2, 48 * GB),
            Some(Level::Critical)
        );
    }

    /// A `/metrics` body in the format the server writes, once the last
    /// generation drained; written by hand, so the format is also pinned by
    /// the serve tests.
    const IDLE_METRICS: &str = "\
# HELP tachyon_ttft_ms Mean time to first token, milliseconds.
# TYPE tachyon_ttft_ms gauge
tachyon_ttft_ms 41.5
# HELP tachyon_itl_ms Mean inter-token latency, milliseconds.
# TYPE tachyon_itl_ms gauge
tachyon_itl_ms 12.25
# HELP tachyon_queue_depth Requests waiting for admission.
# TYPE tachyon_queue_depth gauge
tachyon_queue_depth 0
# HELP tachyon_kv_occupancy_ratio KV cache occupancy, 0 to 1.
# TYPE tachyon_kv_occupancy_ratio gauge
tachyon_kv_occupancy_ratio 0.125
# HELP tachyon_prefix_hit_ratio Prefix cache hit rate, 0 to 1.
# TYPE tachyon_prefix_hit_ratio gauge
tachyon_prefix_hit_ratio 0.5
# HELP tachyon_swap_bytes Bytes swapped out of the KV cache.
# TYPE tachyon_swap_bytes gauge
tachyon_swap_bytes 0
# HELP tachyon_client_requests_total Generations finished, per client.
# TYPE tachyon_client_requests_total counter
tachyon_client_requests_total{client=\"omp\"} 3
";

    #[test]
    fn idle_stop_renews_while_busy_and_fires_once_the_queue_is_empty() {
        let idle = crate::server::parse_metrics(IDLE_METRICS);
        assert_eq!(idle["tachyon_queue_depth"], 0.0);
        let finished = finished_requests(&crate::server::parse_clients(IDLE_METRICS));
        assert_eq!(finished, 3.0);

        let start = Instant::now();
        let mut last = start;
        let mut activity = Activity::new();
        assert!(
            !activity.busy(None, &idle, finished),
            "an idle server is not busy"
        );
        assert!(!idle_stop_due(
            &mut last,
            start + Duration::from_secs(59),
            false,
            1
        ));
        assert!(idle_stop_due(
            &mut last,
            start + Duration::from_secs(60),
            false,
            1
        ));

        let mut queued = idle.clone();
        queued.insert("tachyon_queue_depth".to_string(), 1.0);
        let busy = activity.busy(None, &queued, finished);
        assert!(busy, "a queued request is work");
        assert!(!idle_stop_due(
            &mut last,
            start + Duration::from_secs(600),
            busy,
            1
        ));
        assert!(!idle_stop_due(
            &mut last,
            start + Duration::from_secs(659),
            false,
            1
        ));
        assert!(idle_stop_due(
            &mut last,
            start + Duration::from_secs(660),
            false,
            1
        ));

        let mut slower = idle.clone();
        slower.insert("tachyon_ttft_ms".to_string(), 55.0);
        assert!(
            activity.busy(None, &slower, finished),
            "new latency figures are work"
        );

        assert!(!idle_stop_due(
            &mut last,
            start + Duration::from_secs(90_000),
            false,
            0
        ));
    }

    /// A request that is over between two looks leaves no queue and, on the
    /// mock backend, no new latency figures: only the counter shows it.
    #[test]
    fn a_finished_request_between_two_looks_is_activity() {
        let idle = crate::server::parse_metrics(IDLE_METRICS);
        let clients = crate::server::parse_clients(IDLE_METRICS);
        let mut activity = Activity::new();
        let first = finished_requests(&clients);
        assert!(
            !activity.busy(None, &idle, first),
            "the first look is a baseline"
        );
        assert!(
            !activity.busy(None, &idle, first),
            "no new request, no work"
        );

        // The same text with one more finished generation for the client, and
        // a second client that appeared.
        let more = IDLE_METRICS.replace("{client=\"omp\"} 3", "{client=\"omp\"} 4");
        let after = finished_requests(&crate::server::parse_clients(&more));
        assert_eq!(after, 4.0);
        assert!(
            activity.busy(None, &idle, after),
            "a finished request is work"
        );
        assert!(!activity.busy(None, &idle, after));

        // A failed generation counts too.
        let mut with_failed = clients.clone();
        with_failed.get_mut("omp").unwrap().failed = 2.0;
        assert!(activity.busy(None, &idle, finished_requests(&with_failed)));

        // A restarted server starts its counters again: a baseline, not work.
        assert!(!activity.busy(None, &idle, 0.0));
        assert!(activity.busy(None, &idle, 1.0));
    }

    #[test]
    fn history_keeps_the_newest() {
        let mut h = History::new(3);
        for t in 0..5 {
            h.push(Sample {
                t,
                tps: None,
                rss: None,
                swap: 0,
                used: 0,
            });
        }
        assert_eq!(h.all().iter().map(|s| s.t).collect::<Vec<_>>(), [2, 3, 4]);
    }
}
