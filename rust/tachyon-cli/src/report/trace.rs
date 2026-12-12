//! Chrome trace events (the JSON object format that ui.perfetto.dev and
//! chrome://tracing open): spans for the load and every request, a counter
//! for every gap between streamed chunks, and the sampler's readings as
//! counters. Times are microseconds since the report started.

use serde_json::{Value, json};

use super::sampler::Sample;

pub const PID: u32 = 1;
pub const TID_REQUESTS: u32 = 1;
pub const TID_SYSTEM: u32 = 2;

#[derive(Default)]
pub struct Trace {
    events: Vec<Value>,
}

impl Trace {
    pub fn new() -> Self {
        let mut t = Self::default();
        t.meta("process_name", None, json!({"name": "tachyon report"}));
        t.meta(
            "thread_name",
            Some(TID_REQUESTS),
            json!({"name": "requests"}),
        );
        t.meta("thread_name", Some(TID_SYSTEM), json!({"name": "system"}));
        t
    }

    fn meta(&mut self, name: &str, tid: Option<u32>, args: Value) {
        self.events.push(json!({
            "ph": "M", "pid": PID, "tid": tid.unwrap_or(0), "name": name, "args": args,
        }));
    }

    /// A complete span (`ph: X`).
    pub fn span(&mut self, tid: u32, name: &str, start_s: f64, dur_s: f64, args: Value) {
        let start = us(start_s);
        let end = us(start_s + dur_s.max(0.0));
        self.span_us(tid, name, start, end, args);
    }

    /// A complete span between two times already in microseconds, so that
    /// spans sharing a boundary nest instead of overlapping by a rounding.
    pub fn span_us(&mut self, tid: u32, name: &str, start: u64, end: u64, args: Value) {
        self.events.push(json!({
            "ph": "X", "pid": PID, "tid": tid, "name": name, "cat": "report",
            "ts": start, "dur": end.saturating_sub(start), "args": args,
        }));
    }

    /// A counter track (`ph: C`); each key of `values` is one series.
    pub fn counter(&mut self, name: &str, t_s: f64, values: Value) {
        self.events.push(json!({
            "ph": "C", "pid": PID, "tid": TID_SYSTEM, "name": name, "ts": us(t_s), "args": values,
        }));
    }

    /// The sampler's readings as counter tracks, one per quantity it has.
    pub fn samples(&mut self, samples: &[Sample]) {
        for s in samples {
            let mb = |b: u64| (b as f64 / 1048576.0 * 10.0).round() / 10.0;
            if let Some(f) = s.footprint.or(s.rss) {
                self.counter("memory_mb", s.t, json!({"process": mb(f)}));
            }
            if let Some(v) = s.cpu_pct {
                self.counter("cpu_pct", s.t, json!({"process": v.round()}));
            }
            if let Some(v) = s.gpu_pct {
                self.counter("gpu_pct", s.t, json!({"device": v}));
            }
            if let Some(v) = s.gpu_mem {
                self.counter("gpu_mem_mb", s.t, json!({"in_use": mb(v)}));
            }
            if let Some(v) = s.thermal {
                self.counter("thermal_level", s.t, json!({"level": v}));
            }
            if let Some(v) = s.temp_c {
                self.counter("temp_c", s.t, json!({"max": v}));
            }
            if let Some(v) = s.cpu_mhz {
                self.counter("cpu_mhz", s.t, json!({"mean": v.round()}));
            }
            if let Some(v) = s.swapouts {
                self.counter("swapouts", s.t, json!({"pages": v}));
            }
            if let Some(v) = s.swap_used {
                self.counter("swap_used_mb", s.t, json!({"used": mb(v)}));
            }
        }
    }

    pub fn into_events(self) -> Vec<Value> {
        self.events
    }
}

pub fn us(s: f64) -> u64 {
    (s * 1e6).round().max(0.0) as u64
}

/// The `p`-th percentile (0..=100) of sorted values, nearest rank.
pub fn percentile(sorted: &[f64], p: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let rank = ((p / 100.0) * sorted.len() as f64).ceil() as usize;
    Some(sorted[rank.clamp(1, sorted.len()) - 1])
}

pub fn median(values: &[f64]) -> Option<f64> {
    let mut v: Vec<f64> = values.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    Some(if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    })
}

/// FNV-1a 64 of `bytes`, as hex: a regression identifier, not a digest.
pub fn fnv1a(bytes: &[u8]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{h:016x}")
}

pub fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentiles_use_nearest_rank() {
        let v = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        assert_eq!(percentile(&v, 50.0), Some(5.0));
        assert_eq!(percentile(&v, 90.0), Some(9.0));
        assert_eq!(percentile(&v, 99.0), Some(10.0));
        assert_eq!(percentile(&v, 0.0), Some(1.0));
        assert_eq!(percentile(&[], 50.0), None);
        assert_eq!(median(&[3.0, 1.0, 2.0, 10.0]), Some(2.5));
    }

    #[test]
    fn fnv_matches_the_reference_vectors() {
        assert_eq!(fnv1a(b""), "cbf29ce484222325");
        assert_eq!(fnv1a(b"a"), "af63dc4c8601ec8c");
    }

    #[test]
    fn events_carry_the_fields_viewers_need() {
        let mut t = Trace::new();
        t.span(TID_REQUESTS, "prefill", 1.5, 0.25, json!({"tokens": 128}));
        t.samples(&[Sample {
            t: 2.0,
            footprint: Some(2 * 1048576),
            thermal: Some(1),
            ..Sample::default()
        }]);
        let ev = t.into_events();
        let span = ev.iter().find(|e| e["ph"] == "X").unwrap();
        assert_eq!(span["ts"], 1_500_000);
        assert_eq!(span["dur"], 250_000);
        let mem = ev.iter().find(|e| e["name"] == "memory_mb").unwrap();
        assert_eq!(mem["args"]["process"], 2.0);
        assert!(ev.iter().any(|e| e["name"] == "thermal_level"));
        assert!(ev.iter().all(|e| e["pid"] == PID));
    }
}
