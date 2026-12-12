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
        } else if g < CLEAR_GROWTH {
            Level::Ok
        } else if self.level == Level::Ok {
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
/// the queue, new latency figures, or CPU time in the server process.
pub struct Activity {
    sig: String,
    sys: sysinfo::System,
}

impl Activity {
    pub fn new() -> Self {
        Self {
            sig: String::new(),
            sys: sysinfo::System::new(),
        }
    }

    pub fn busy(
        &mut self,
        pid: Option<u32>,
        metrics: &std::collections::BTreeMap<String, f64>,
    ) -> bool {
        let get = |k: &str| metrics.get(k).copied().unwrap_or(0.0);
        let sig = format!("{}|{}", get("tachyon_ttft_ms"), get("tachyon_itl_ms"));
        let changed = !self.sig.is_empty() && sig != self.sig;
        self.sig = sig;
        let cpu = pid.is_some_and(|pid| {
            let pid = sysinfo::Pid::from_u32(pid);
            self.sys.refresh_processes_specifics(
                sysinfo::ProcessesToUpdate::Some(&[pid]),
                true,
                sysinfo::ProcessRefreshKind::nothing().with_cpu(),
            );
            self.sys.process(pid).is_some_and(|p| p.cpu_usage() > 15.0)
        });
        changed || cpu || get("tachyon_queue_depth") > 0.0
    }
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
