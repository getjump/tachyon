//! Background sampling of the process and the machine while the workload
//! runs: memory, CPU time, thermal state, swap, GPU utilization and (Linux)
//! temperatures and CPU clocks. One thread, one reading per interval; each
//! reading costs well under a millisecond, so it does not disturb the run.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sample {
    /// Seconds since the report started.
    pub t: f64,
    /// Physical footprint (macOS; includes GPU buffers on unified memory).
    pub footprint: Option<u64>,
    /// Resident set, mapped weight pages included.
    pub rss: Option<u64>,
    /// CPU time of this process over the last interval, in percent of one core.
    pub cpu_pct: Option<f64>,
    /// macOS thermal pressure: 0 nominal, 1 moderate, 2 heavy, 3 trapping, 4 sleeping.
    pub thermal: Option<u32>,
    /// macOS memory pressure: 1 normal, 2 warning, 4 critical.
    pub pressure: Option<u32>,
    /// Pages swapped out since boot (macOS).
    pub swapouts: Option<u64>,
    /// Swap in use, bytes.
    pub swap_used: Option<u64>,
    pub load1: Option<f64>,
    pub gpu_pct: Option<f64>,
    pub gpu_mem: Option<u64>,
    /// Hottest thermal zone, Celsius (Linux).
    pub temp_c: Option<f64>,
    /// Mean current CPU clock over all cores, MHz (Linux).
    pub cpu_mhz: Option<f64>,
}

impl Sample {
    pub fn json(&self) -> Value {
        json!({
            "t": (self.t * 1000.0).round() / 1000.0,
            "footprint": self.footprint,
            "rss": self.rss,
            "cpu_pct": self.cpu_pct.map(|v| v.round()),
            "thermal": self.thermal,
            "pressure": self.pressure,
            "swapouts": self.swapouts,
            "swap_used": self.swap_used,
            "load1": self.load1,
            "gpu_pct": self.gpu_pct,
            "gpu_mem": self.gpu_mem,
            "temp_c": self.temp_c,
            "cpu_mhz": self.cpu_mhz.map(f64::round),
        })
    }
}

pub struct Sampler {
    stop: Arc<AtomicBool>,
    handle: JoinHandle<Vec<Sample>>,
}

impl Sampler {
    pub fn start(t0: Instant, every: Duration) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let handle = std::thread::Builder::new()
            .name("report-sampler".into())
            .spawn(move || {
                let mut reader = Reader::new();
                let mut out = Vec::new();
                loop {
                    out.push(reader.read(t0.elapsed().as_secs_f64()));
                    let next = Instant::now() + every;
                    while Instant::now() < next {
                        if flag.load(Ordering::Relaxed) {
                            out.push(reader.read(t0.elapsed().as_secs_f64()));
                            return out;
                        }
                        std::thread::sleep(Duration::from_millis(10).min(every));
                    }
                }
            })
            .expect("sampler thread");
        Self { stop, handle }
    }

    pub fn finish(self) -> Vec<Sample> {
        self.stop.store(true, Ordering::Relaxed);
        self.handle.join().unwrap_or_default()
    }
}

/// One reading now, outside the sampler (start and end of the report).
pub fn snapshot(t: f64) -> Sample {
    Reader::new().read(t)
}

struct Reader {
    last_cpu: Option<(f64, f64)>,
    #[cfg(target_os = "macos")]
    probe: tachyon_engine::nice::host::Probe,
}

impl Reader {
    fn new() -> Self {
        Self {
            last_cpu: None,
            #[cfg(target_os = "macos")]
            probe: tachyon_engine::nice::host::Probe::new(),
        }
    }

    fn read(&mut self, t: f64) -> Sample {
        let mut s = Sample {
            t,
            ..Sample::default()
        };
        if let Some(cpu_s) = cpu_seconds() {
            if let Some((t_prev, cpu_prev)) = self.last_cpu
                && t > t_prev
            {
                s.cpu_pct = Some((cpu_s - cpu_prev) / (t - t_prev) * 100.0);
            }
            self.last_cpu = Some((t, cpu_s));
        }
        self.platform(&mut s);
        s
    }

    #[cfg(target_os = "macos")]
    fn platform(&mut self, s: &mut Sample) {
        let r = self.probe.read(s.t, 0.0, None);
        s.footprint = r.footprint;
        s.rss = resident_macos();
        s.thermal = Some(r.thermal);
        s.pressure = Some(r.pressure);
        s.swapouts = Some(r.counters.swapouts);
        s.swap_used = super::device::swap_used();
        s.load1 = Some(r.load1);
        if let Some(g) = tachyon_engine::nice::host::gpu_stats() {
            s.gpu_pct = g.device_pct.map(|v| v as f64);
            s.gpu_mem = g.in_use_bytes.map(|v| v.max(0) as u64);
        }
    }

    #[cfg(any(target_os = "linux", target_os = "android"))]
    fn platform(&mut self, s: &mut Sample) {
        linux::fill(s);
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "android")))]
    fn platform(&mut self, _s: &mut Sample) {}
}

/// Resident set of this process (`proc_pidinfo` task info).
#[cfg(target_os = "macos")]
fn resident_macos() -> Option<u64> {
    let mut info: libc::proc_taskinfo = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<libc::proc_taskinfo>() as libc::c_int;
    let n = unsafe {
        libc::proc_pidinfo(
            std::process::id() as libc::c_int,
            libc::PROC_PIDTASKINFO,
            0,
            (&raw mut info).cast(),
            size,
        )
    };
    (n == size).then_some(info.pti_resident_size)
}

/// User plus system CPU seconds of this process.
fn cpu_seconds() -> Option<f64> {
    #[cfg(unix)]
    {
        let mut u: libc::rusage = unsafe { std::mem::zeroed() };
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) } != 0 {
            return None;
        }
        let tv = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 * 1e-6;
        Some(tv(u.ru_utime) + tv(u.ru_stime))
    }
    #[cfg(not(unix))]
    {
        None
    }
}

/// Peak resident set of this process, bytes.
pub fn peak_rss() -> Option<u64> {
    #[cfg(unix)]
    {
        let mut u: libc::rusage = unsafe { std::mem::zeroed() };
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) } != 0 {
            return None;
        }
        let max = u.ru_maxrss.max(0) as u64;
        Some(if cfg!(target_os = "macos") {
            max
        } else {
            max * 1024
        })
    }
    #[cfg(not(unix))]
    {
        None
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod linux {
    use super::Sample;
    use std::fs;

    fn status_kb(key: &str) -> Option<u64> {
        let text = fs::read_to_string("/proc/self/status").ok()?;
        text.lines().find_map(|l| {
            let rest = l.strip_prefix(key)?.strip_prefix(':')?;
            rest.split_whitespace().next()?.parse::<u64>().ok()
        })
    }

    fn meminfo_kb(text: &str, key: &str) -> Option<u64> {
        text.lines().find_map(|l| {
            let rest = l.strip_prefix(key)?.strip_prefix(':')?;
            rest.split_whitespace().next()?.parse::<u64>().ok()
        })
    }

    fn entries(dir: &str, prefix: &str) -> Vec<String> {
        fs::read_dir(dir)
            .map(|d| {
                d.filter_map(Result::ok)
                    .map(|e| e.file_name().to_string_lossy().into_owned())
                    .filter(|n| n.starts_with(prefix))
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn fill(s: &mut Sample) {
        s.rss = status_kb("VmRSS").map(|kb| kb * 1024);
        if let Ok(text) = fs::read_to_string("/proc/meminfo") {
            if let (Some(t), Some(f)) = (
                meminfo_kb(&text, "SwapTotal"),
                meminfo_kb(&text, "SwapFree"),
            ) {
                s.swap_used = Some(t.saturating_sub(f) * 1024);
            }
        }
        s.load1 = fs::read_to_string("/proc/loadavg")
            .ok()
            .and_then(|l| l.split_whitespace().next()?.parse().ok());
        let temps: Vec<f64> = entries("/sys/class/thermal", "thermal_zone")
            .iter()
            .filter_map(|z| {
                fs::read_to_string(format!("/sys/class/thermal/{z}/temp"))
                    .ok()?
                    .trim()
                    .parse::<f64>()
                    .ok()
            })
            .map(|m| m / 1000.0)
            .filter(|c| (-40.0..150.0).contains(c))
            .collect();
        s.temp_c = temps.into_iter().reduce(f64::max);
        let clocks: Vec<f64> = entries("/sys/devices/system/cpu", "cpu")
            .iter()
            .filter_map(|c| {
                fs::read_to_string(format!(
                    "/sys/devices/system/cpu/{c}/cpufreq/scaling_cur_freq"
                ))
                .ok()?
                .trim()
                .parse::<f64>()
                .ok()
            })
            .collect();
        if !clocks.is_empty() {
            s.cpu_mhz = Some(clocks.iter().sum::<f64>() / clocks.len() as f64 / 1000.0);
        }
        for card in entries("/sys/class/drm", "card") {
            if let Some(pct) =
                fs::read_to_string(format!("/sys/class/drm/{card}/device/gpu_busy_percent"))
                    .ok()
                    .and_then(|v| v.trim().parse::<f64>().ok())
            {
                s.gpu_pct = Some(pct);
                break;
            }
        }
    }
}

/// Summary of the samples between `from` and `to` seconds.
pub fn summarize(samples: &[Sample], from: f64, to: f64) -> Value {
    let window: Vec<&Sample> = samples
        .iter()
        .filter(|s| s.t >= from && s.t <= to)
        .collect();
    let max_u = |f: fn(&Sample) -> Option<u64>| window.iter().filter_map(|s| f(s)).max();
    let max_f = |f: fn(&Sample) -> Option<f64>| window.iter().filter_map(|s| f(s)).reduce(f64::max);
    let mean_f = |f: fn(&Sample) -> Option<f64>| {
        let v: Vec<f64> = window.iter().filter_map(|s| f(s)).collect();
        (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
    };
    let swapouts = {
        let v: Vec<u64> = window.iter().filter_map(|s| s.swapouts).collect();
        v.first().zip(v.last()).map(|(a, b)| b.saturating_sub(*a))
    };
    let round = |v: Option<f64>| v.map(|x| (x * 10.0).round() / 10.0);
    json!({
        "samples": window.len(),
        "peak_footprint_bytes": max_u(|s| s.footprint),
        "peak_rss_bytes": max_u(|s| s.rss),
        "max_thermal": window.iter().filter_map(|s| s.thermal).max(),
        "max_pressure": window.iter().filter_map(|s| s.pressure).max(),
        "swapouts": swapouts,
        "max_swap_used_bytes": max_u(|s| s.swap_used),
        "mean_cpu_pct": round(mean_f(|s| s.cpu_pct)),
        "mean_gpu_pct": round(mean_f(|s| s.gpu_pct)),
        "max_gpu_mem_bytes": max_u(|s| s.gpu_mem),
        "max_temp_c": round(max_f(|s| s.temp_c)),
        "min_cpu_mhz": round(window.iter().filter_map(|s| s.cpu_mhz).reduce(f64::min)),
        "max_cpu_mhz": round(max_f(|s| s.cpu_mhz)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sampler_reads_this_machine_and_stops() {
        let t0 = Instant::now();
        let sampler = Sampler::start(t0, Duration::from_millis(20));
        let mut x = 0u64;
        for i in 0..2_000_000u64 {
            x = x.wrapping_mul(31).wrapping_add(i);
        }
        std::hint::black_box(x);
        std::thread::sleep(Duration::from_millis(80));
        let samples = sampler.finish();
        assert!(samples.len() >= 3, "{}", samples.len());
        assert!(samples.windows(2).all(|w| w[0].t <= w[1].t));
        if cfg!(unix) {
            assert!(samples.iter().any(|s| s.cpu_pct.is_some()));
        }
        if cfg!(target_os = "macos") {
            assert!(samples[0].footprint.is_some_and(|f| f > 0));
            assert!(samples[0].rss.is_some_and(|r| r > 0));
        }
        let summary = summarize(&samples, 0.0, f64::MAX);
        assert_eq!(summary["samples"], samples.len());
    }

    #[test]
    fn summary_takes_the_window_and_swap_delta() {
        let s = |t: f64, swapouts: u64, gpu: f64| Sample {
            t,
            swapouts: Some(swapouts),
            gpu_pct: Some(gpu),
            thermal: Some(if t > 2.0 { 2 } else { 0 }),
            ..Sample::default()
        };
        let samples = [
            s(0.0, 10, 0.0),
            s(1.0, 10, 50.0),
            s(2.0, 14, 100.0),
            s(3.0, 20, 0.0),
        ];
        let v = summarize(&samples, 1.0, 2.0);
        assert_eq!(v["samples"], 2);
        assert_eq!(v["swapouts"], 4);
        assert_eq!(v["mean_gpu_pct"], 75.0);
        assert_eq!(v["max_thermal"], 0);
    }
}
