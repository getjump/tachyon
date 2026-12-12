use std::cell::RefCell;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

const MB: f64 = 1e6;
const GB: f64 = 1e9;
const WINDOW: usize = 5;
const RESHED_S: f64 = 10.0;

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    #[default]
    Normal = 0,
    Ease = 1,
    Shed = 2,
    Hold = 3,
}

impl Level {
    pub const ALL: [Level; 4] = [Level::Normal, Level::Ease, Level::Shed, Level::Hold];

    pub const fn name(self) -> &'static str {
        match self {
            Level::Normal => "normal",
            Level::Ease => "ease",
            Level::Shed => "shed",
            Level::Hold => "hold",
        }
    }

    const fn from_u8(v: u8) -> Self {
        match v {
            1 => Level::Ease,
            2 => Level::Shed,
            3 => Level::Hold,
            _ => Level::Normal,
        }
    }

    const fn below(self) -> Self {
        Self::from_u8((self as u8).saturating_sub(1))
    }
}

pub mod reason {
    pub const PRESSURE: u32 = 1 << 0;
    pub const CRITICAL: u32 = 1 << 1;
    pub const SWAPOUT: u32 = 1 << 2;
    pub const SWAPOUT_HEAVY: u32 = 1 << 3;
    pub const FOOTPRINT: u32 = 1 << 4;
    pub const THRASH: u32 = 1 << 5;
    pub const THERMAL: u32 = 1 << 6;
    pub const HICCUP: u32 = 1 << 7;
    pub const GPU: u32 = 1 << 8;
    pub const DISK: u32 = 1 << 9;
    pub const LOAD: u32 = 1 << 10;

    pub const NAMES: [(u32, &str); 11] = [
        (PRESSURE, "pressure"),
        (CRITICAL, "critical"),
        (SWAPOUT, "swapout"),
        (SWAPOUT_HEAVY, "swapout-heavy"),
        (FOOTPRINT, "footprint"),
        (THRASH, "thrash"),
        (THERMAL, "thermal"),
        (HICCUP, "hiccup"),
        (GPU, "gpu"),
        (DISK, "disk"),
        (LOAD, "load"),
    ];

    pub fn describe(bits: u32) -> String {
        let names: Vec<&str> = NAMES
            .iter()
            .filter(|(b, _)| bits & b != 0)
            .map(|(_, n)| *n)
            .collect();
        if names.is_empty() {
            "-".into()
        } else {
            names.join("+")
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Limits {
    pub swapout_shed_mb_s: f64,
    pub swapout_hold_mb_s: f64,
    pub thrash_mb_s: f64,
    pub hiccup_ms: f64,
    pub gpu_ms: f64,
    pub disk_qd: f64,
    pub load_per_core: f64,
    pub thermal: u32,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            swapout_shed_mb_s: 4.0,
            swapout_hold_mb_s: 64.0,
            thrash_mb_s: 256.0,
            hiccup_ms: 25.0,
            gpu_ms: 20.0,
            disk_qd: 16.0,
            load_per_core: 2.0,
            thermal: 1,
        }
    }
}

impl Limits {
    pub fn parse(spec: &str) -> Result<Self, String> {
        let mut l = Self::default();
        for part in spec.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (k, v) = part
                .split_once('=')
                .ok_or_else(|| format!("TACHYON_NICE_LIMITS: {part:?} is not key=value"))?;
            let x: f64 = v
                .trim()
                .parse()
                .ok()
                .filter(|x: &f64| x.is_finite() && *x >= 0.0)
                .ok_or_else(|| {
                    format!("TACHYON_NICE_LIMITS: {k}={v} is not a non-negative number")
                })?;
            match k.trim() {
                "swapout_shed" => l.swapout_shed_mb_s = x,
                "swapout_hold" => l.swapout_hold_mb_s = x,
                "thrash" => l.thrash_mb_s = x,
                "hiccup_ms" => l.hiccup_ms = x,
                "gpu_ms" => l.gpu_ms = x,
                "disk_qd" => l.disk_qd = x,
                "load" => l.load_per_core = x,
                "thermal" => l.thermal = x as u32,
                other => return Err(format!("TACHYON_NICE_LIMITS: unknown key {other:?}")),
            }
        }
        Ok(l)
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub share: f64,
    pub total_ram: u64,
    pub tick: Duration,
    pub calm: Duration,
    pub hold_max: Duration,
    pub duty: [f64; 4],
    pub limits: Limits,
    pub gpu_priority: Option<u64>,
    pub signals: Option<PathBuf>,
    pub exit_after: Option<Duration>,
}

fn env_f64(name: &str) -> Result<Option<f64>, String> {
    match std::env::var(name) {
        Ok(v) if !v.is_empty() => v
            .parse::<f64>()
            .ok()
            .filter(|x| x.is_finite() && *x >= 0.0)
            .map(Some)
            .ok_or_else(|| format!("{name}={v} is not a non-negative number")),
        _ => Ok(None),
    }
}

pub fn requested() -> bool {
    std::env::var("TACHYON_NICE").is_ok_and(|v| !v.is_empty() && v != "0")
}

impl Config {
    pub fn from_env(force: bool) -> Result<Option<Self>, String> {
        if !force && !requested() {
            return Ok(None);
        }
        let share = env_f64("TACHYON_NICE_SHARE")?.unwrap_or(0.5);
        if !(share > 0.0 && share <= 1.0) {
            return Err(format!("TACHYON_NICE_SHARE={share} must be in (0, 1]"));
        }
        let gpu_priority =
            match std::env::var("TACHYON_NICE_GPU_PRIORITY").as_deref() {
                Err(_) | Ok("") => Some(2),
                Ok("off") => None,
                Ok(v) => Some(v.parse::<u64>().map_err(|_| {
                    format!("TACHYON_NICE_GPU_PRIORITY={v} is not a priority or off")
                })?),
            };
        let secs = |name, default| -> Result<Duration, String> {
            Ok(Duration::from_secs_f64(env_f64(name)?.unwrap_or(default)))
        };
        let exit_after = match std::env::var("TACHYON_NICE_EXIT_S").as_deref() {
            Ok("off") => None,
            _ => Some(secs("TACHYON_NICE_EXIT_S", 5.0)?),
        };
        Ok(Some(Self {
            share,
            total_ram: sys::total_ram(),
            tick: Duration::from_millis(500),
            calm: secs("TACHYON_NICE_CALM_S", 5.0)?,
            hold_max: secs("TACHYON_NICE_HOLD_S", 60.0)?,
            duty: [1.0, 0.6, 0.4, 0.25],
            limits: Limits::parse(&std::env::var("TACHYON_NICE_LIMITS").unwrap_or_default())?,
            gpu_priority,
            signals: std::env::var_os("TACHYON_NICE_SIGNALS")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from),
            exit_after,
        }))
    }

    pub fn share_bytes(&self) -> u64 {
        (self.total_ram as f64 * self.share) as u64
    }

    pub fn exit_floor_bytes(&self) -> u64 {
        self.total_ram / 10
    }

    pub fn summary(&self) -> String {
        format!(
            "share {:.0}% of {:.1} GB = {:.1} GB, calm {:.0} s, hold up to {:.0} s, duty ease/shed/hold {:.2}/{:.2}/{:.2}, GPU priority {}, {}{}",
            self.share * 100.0,
            self.total_ram as f64 / GB,
            self.share_bytes() as f64 / GB,
            self.calm.as_secs_f64(),
            self.hold_max.as_secs_f64(),
            self.duty[1],
            self.duty[2],
            self.duty[3],
            self.gpu_priority.map_or("off".into(), |p| p.to_string()),
            self.exit_after.map_or("no exit".into(), |d| format!(
                "exit after {:.0} s of critical memory with {:.1} GB or more",
                d.as_secs_f64(),
                self.exit_floor_bytes() as f64 / GB
            )),
            self.signals.as_ref().map_or(String::new(), |_| {
                ", signals overridden by TACHYON_NICE_SIGNALS".into()
            }),
        )
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Counters {
    pub swapouts: u64,
    pub swapins: u64,
    pub decompressions: u64,
    pub pageins: u64,
    pub disk_bytes: u64,
    pub disk_ns: u64,
    pub own_disk_bytes: u64,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reading {
    pub t: f64,
    pub pressure: u32,
    pub counters: Counters,
    pub page_size: u64,
    pub thermal: u32,
    pub footprint: Option<u64>,
    pub load1: f64,
    pub ncpu: u32,
    pub hiccup_ms: f64,
    pub gpu_ms: Option<f64>,
    pub user_idle_s: Option<f64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Metrics {
    pub pressure: u32,
    pub swapout_mb_s: f64,
    pub swapin_mb_s: f64,
    pub decomp_mb_s: f64,
    pub pagein_mb_s: f64,
    pub disk_mb_s: f64,
    pub disk_qd: f64,
    pub own_disk_mb_s: f64,
    pub footprint_gb: f64,
    pub share_gb: f64,
    pub thermal: u32,
    pub load_per_core: f64,
    pub hiccup_ms: f64,
    pub gpu_ms: Option<f64>,
    pub user_idle_s: Option<f64>,
}

impl Metrics {
    pub fn brief(&self) -> String {
        format!(
            "pressure {}, swapout {:.1} MB/s, swapin {:.1}, decomp {:.1}, footprint {:.1}/{:.1} GB, thermal {}, load {:.2}/core, hiccup {:.0} ms, gpu {}, disk {:.0} MB/s qd {:.1} (own {:.0} MB/s), user idle {}",
            self.pressure,
            self.swapout_mb_s,
            self.swapin_mb_s,
            self.decomp_mb_s,
            self.footprint_gb,
            self.share_gb,
            self.thermal,
            self.load_per_core,
            self.hiccup_ms,
            self.gpu_ms.map_or("-".into(), |g| format!("{g:.1} ms")),
            self.disk_mb_s,
            self.disk_qd,
            self.own_disk_mb_s,
            self.user_idle_s.map_or("-".into(), |s| format!("{s:.0} s")),
        )
    }
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    Some(v[v.len() / 2])
}

pub fn metrics(window: &[Reading], share: u64) -> Metrics {
    let (Some(first), Some(last)) = (window.first(), window.last()) else {
        return Metrics::default();
    };
    let dt = (last.t - first.t).max(1e-3);
    let pages = |a: u64, b: u64| b.saturating_sub(a) as f64 * last.page_size as f64 / MB / dt;
    let bytes = |a: u64, b: u64| b.saturating_sub(a) as f64 / MB / dt;
    let (a, b) = (first.counters, last.counters);
    let span = window.len() > 1;
    Metrics {
        pressure: last.pressure,
        swapout_mb_s: if span {
            pages(a.swapouts, b.swapouts)
        } else {
            0.0
        },
        swapin_mb_s: if span {
            pages(a.swapins, b.swapins)
        } else {
            0.0
        },
        decomp_mb_s: if span {
            pages(a.decompressions, b.decompressions)
        } else {
            0.0
        },
        pagein_mb_s: if span {
            pages(a.pageins, b.pageins)
        } else {
            0.0
        },
        disk_mb_s: if span {
            bytes(a.disk_bytes, b.disk_bytes)
        } else {
            0.0
        },
        disk_qd: if span {
            b.disk_ns.saturating_sub(a.disk_ns) as f64 / 1e9 / dt
        } else {
            0.0
        },
        own_disk_mb_s: if span {
            bytes(a.own_disk_bytes, b.own_disk_bytes)
        } else {
            0.0
        },
        footprint_gb: last.footprint.map_or(0.0, |f| f as f64 / GB),
        share_gb: share as f64 / GB,
        thermal: last.thermal,
        load_per_core: last.load1 / last.ncpu.max(1) as f64,
        hiccup_ms: median(window.iter().map(|r| r.hiccup_ms).collect()).unwrap_or(0.0),
        gpu_ms: median(window.iter().filter_map(|r| r.gpu_ms).collect()),
        user_idle_s: last.user_idle_s,
    }
}

pub struct ExitGuard {
    since: Option<f64>,
}

impl ExitGuard {
    pub fn new() -> Self {
        Self { since: None }
    }

    pub fn step(
        &mut self,
        bits: u32,
        footprint_gb: f64,
        floor_gb: f64,
        t: f64,
        after: f64,
    ) -> bool {
        let critical = bits & (reason::CRITICAL | reason::SWAPOUT_HEAVY) != 0;
        if !critical || footprint_gb < floor_gb {
            self.since = None;
            return false;
        }
        let since = *self.since.get_or_insert(t);
        t - since >= after
    }
}

impl Default for ExitGuard {
    fn default() -> Self {
        Self::new()
    }
}

pub fn assess(m: &Metrics, l: &Limits) -> (Level, u32) {
    let mut level = Level::Normal;
    let mut bits = 0u32;
    let mut raise = |to: Level, bit: u32| {
        level = level.max(to);
        bits |= bit;
    };
    if m.pressure >= 4 {
        raise(Level::Hold, reason::CRITICAL);
    } else if m.pressure >= 2 {
        raise(Level::Shed, reason::PRESSURE);
    }
    if m.swapout_mb_s >= l.swapout_hold_mb_s {
        raise(Level::Hold, reason::SWAPOUT_HEAVY);
    } else if m.swapout_mb_s >= l.swapout_shed_mb_s {
        raise(Level::Shed, reason::SWAPOUT);
    }
    if m.share_gb > 0.0 && m.footprint_gb > m.share_gb {
        raise(Level::Shed, reason::FOOTPRINT);
    }
    if m.swapin_mb_s + m.decomp_mb_s >= l.thrash_mb_s {
        raise(Level::Ease, reason::THRASH);
    }
    if l.thermal > 0 && m.thermal >= l.thermal {
        raise(Level::Ease, reason::THERMAL);
    }
    if m.hiccup_ms >= l.hiccup_ms {
        raise(Level::Ease, reason::HICCUP);
    }
    if m.gpu_ms.is_some_and(|g| g >= l.gpu_ms) {
        raise(Level::Ease, reason::GPU);
    }
    if m.disk_qd >= l.disk_qd {
        raise(Level::Ease, reason::DISK);
    }
    if m.load_per_core >= l.load_per_core {
        raise(Level::Ease, reason::LOAD);
    }
    (level, bits)
}

pub fn apply_overrides(m: &mut Metrics, text: &str) {
    for item in text.lines().flat_map(|l| l.split(',')) {
        let Some((k, v)) = item.split_once('=') else {
            continue;
        };
        let Ok(x) = v.trim().parse::<f64>() else {
            continue;
        };
        match k.trim() {
            "pressure" => m.pressure = x as u32,
            "swapout" => m.swapout_mb_s = x,
            "swapin" => m.swapin_mb_s = x,
            "decomp" => m.decomp_mb_s = x,
            "footprint_gb" => m.footprint_gb = x,
            "thermal" => m.thermal = x as u32,
            "hiccup_ms" => m.hiccup_ms = x,
            "gpu_ms" => m.gpu_ms = Some(x),
            "disk_qd" => m.disk_qd = x,
            "load" => m.load_per_core = x,
            _ => {}
        }
    }
}

#[derive(Clone, Debug)]
pub struct Controller {
    level: Level,
    calm_since: Option<f64>,
    calm: f64,
}

impl Controller {
    pub fn new(calm: Duration) -> Self {
        Self {
            level: Level::Normal,
            calm_since: None,
            calm: calm.as_secs_f64(),
        }
    }

    pub fn level(&self) -> Level {
        self.level
    }

    pub fn step(&mut self, target: Level, t: f64) -> Level {
        if target >= self.level {
            self.level = target;
            self.calm_since = None;
            return self.level;
        }
        match self.calm_since {
            None => self.calm_since = Some(t),
            Some(since) if t - since >= self.calm => {
                self.level = self.level.below();
                self.calm_since = (target < self.level).then_some(t);
            }
            Some(_) => {}
        }
        self.level
    }
}

pub fn decode_pause(level: Level, duty: &[f64; 4], est: f64) -> f64 {
    let d = duty[level as usize];
    if d >= 1.0 || d <= 0.0 { 0.0 } else { est / d }
}

pub fn chunk_pause(level: Level, duty: &[f64; 4], busy: f64) -> f64 {
    let d = duty[level as usize];
    if d >= 1.0 || d <= 0.0 {
        0.0
    } else {
        busy * (1.0 - d) / d
    }
}

#[derive(Clone, Debug)]
pub struct Status {
    pub level: Level,
    pub reasons: String,
    pub metrics: Metrics,
    pub slept_s: f64,
    pub held_s: f64,
    pub sheds: u64,
    pub freed_gb: f64,
    pub transitions: u64,
    pub level_s: [f64; 4],
    pub gpu_priority: Option<String>,
    pub config: String,
}

pub const EXIT_CODE: i32 = 75;

fn exit_now(code: i32) -> ! {
    use std::io::Write;
    let _ = std::io::stderr().flush();
    #[cfg(unix)]
    unsafe {
        libc::_exit(code)
    }
    #[cfg(not(unix))]
    std::process::exit(code)
}

#[cfg(feature = "mlx")]
fn gpu_probe() -> Option<f64> {
    tachyon_mlx::gpu_probe_ms()
}

#[cfg(not(feature = "mlx"))]
fn gpu_probe() -> Option<f64> {
    None
}

#[cfg(feature = "mlx")]
fn gpu_queue_priority(prio: i64) -> i64 {
    tachyon_mlx::gpu_queue_priority(prio)
}

#[cfg(not(feature = "mlx"))]
fn gpu_queue_priority(_prio: i64) -> i64 {
    -1
}

/// Requests generating right now. Batched requests overlap, so the end of
/// one must not mark the engine idle while another still runs. Only
/// [`request_start`] enters and only its [`Request`] leaves, once, on drop.
#[derive(Default)]
struct Active(AtomicUsize);

impl Active {
    fn enter(&self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }

    fn leave(&self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }

    fn any(&self) -> bool {
        self.0.load(Ordering::Relaxed) > 0
    }
}

struct Shared {
    cfg: Config,
    level: AtomicU8,
    reasons: AtomicU32,
    epoch: AtomicU64,
    active: Active,
    metrics: Mutex<Metrics>,
    slept_us: AtomicU64,
    held_us: AtomicU64,
    sheds: AtomicU64,
    freed: AtomicU64,
    transitions: AtomicU64,
    level_ticks: [AtomicU64; 4],
    gpu_priority: Mutex<Option<String>>,
}

impl Shared {
    fn level(&self) -> Level {
        Level::from_u8(self.level.load(Ordering::Relaxed))
    }
}

static NICE: OnceLock<Arc<Shared>> = OnceLock::new();

fn shared() -> Option<&'static Arc<Shared>> {
    NICE.get()
}

pub fn enabled() -> bool {
    NICE.get().is_some()
}

pub fn level() -> Level {
    shared().map_or(Level::Normal, |s| s.level())
}

pub fn start(cfg: Config) -> Result<String, String> {
    let summary = cfg.summary();
    let s = Arc::new(Shared {
        cfg,
        level: AtomicU8::new(0),
        reasons: AtomicU32::new(0),
        epoch: AtomicU64::new(0),
        active: Active::default(),
        metrics: Mutex::new(Metrics::default()),
        slept_us: AtomicU64::new(0),
        held_us: AtomicU64::new(0),
        sheds: AtomicU64::new(0),
        freed: AtomicU64::new(0),
        transitions: AtomicU64::new(0),
        level_ticks: Default::default(),
        gpu_priority: Mutex::new(None),
    });
    NICE.set(Arc::clone(&s))
        .map_err(|_| "nice mode is already running".to_string())?;
    std::thread::Builder::new()
        .name("tachyon-nice".into())
        .spawn(move || sample_loop(&s))
        .map_err(|e| format!("nice sampler thread: {e}"))?;
    Ok(summary)
}

pub fn start_from_env(force: bool) -> Result<Option<String>, String> {
    match Config::from_env(force)? {
        None => Ok(None),
        Some(cfg) => start(cfg).map(Some),
    }
}

pub fn status() -> Option<Status> {
    let s = shared()?;
    let tick = s.cfg.tick.as_secs_f64();
    Some(Status {
        level: s.level(),
        reasons: reason::describe(s.reasons.load(Ordering::Relaxed)),
        metrics: s.metrics.lock().map(|m| m.clone()).unwrap_or_default(),
        slept_s: s.slept_us.load(Ordering::Relaxed) as f64 / 1e6,
        held_s: s.held_us.load(Ordering::Relaxed) as f64 / 1e6,
        sheds: s.sheds.load(Ordering::Relaxed),
        freed_gb: s.freed.load(Ordering::Relaxed) as f64 / GB,
        transitions: s.transitions.load(Ordering::Relaxed),
        level_s: std::array::from_fn(|i| s.level_ticks[i].load(Ordering::Relaxed) as f64 * tick),
        gpu_priority: s.gpu_priority.lock().ok().and_then(|g| g.clone()),
        config: s.cfg.summary(),
    })
}

fn sleep_tick(tick: Duration) -> f64 {
    let slice = Duration::from_millis(20);
    let end = Instant::now() + tick;
    let mut worst = 0.0f64;
    while Instant::now() < end {
        let t0 = Instant::now();
        std::thread::sleep(slice);
        worst = worst.max(t0.elapsed().saturating_sub(slice).as_secs_f64() * 1e3);
    }
    worst
}

fn sample_loop(s: &Shared) {
    let cfg = &s.cfg;
    let share = cfg.share_bytes();
    let start = Instant::now();
    let mut probe = sys::Probe::new();
    let mut window: VecDeque<Reading> = VecDeque::with_capacity(WINDOW + 1);
    let mut ctl = Controller::new(cfg.calm);
    let mut prev = Level::Normal;
    let mut last_shed = f64::NEG_INFINITY;
    let mut guard = ExitGuard::new();
    let floor_gb = cfg.exit_floor_bytes() as f64 / GB;
    loop {
        let hiccup = sleep_tick(cfg.tick);
        let gpu = if s.active.any() { gpu_probe() } else { None };
        window.push_back(probe.read(start.elapsed().as_secs_f64(), hiccup, gpu));
        while window.len() > WINDOW {
            window.pop_front();
        }
        let readings: Vec<Reading> = window.iter().cloned().collect();
        let mut m = metrics(&readings, share);
        if let Some(path) = &cfg.signals
            && let Ok(text) = std::fs::read_to_string(path)
        {
            apply_overrides(&mut m, &text);
        }
        let (target, bits) = assess(&m, &cfg.limits);
        let t = readings.last().map_or(0.0, |r| r.t);
        let level = ctl.step(target, t);
        s.level_ticks[level as usize].fetch_add(1, Ordering::Relaxed);
        if level != prev {
            s.transitions.fetch_add(1, Ordering::Relaxed);
            eprintln!(
                "tachyon nice: {} -> {} ({}; {})",
                prev.name(),
                level.name(),
                reason::describe(bits),
                m.brief()
            );
        }
        if let Some(after) = cfg.exit_after
            && guard.step(bits, m.footprint_gb, floor_gb, t, after.as_secs_f64())
        {
            eprintln!(
                "tachyon nice: critical memory for {:.0} s while this process holds {:.1} GB; exiting to give it back ({}; {})",
                after.as_secs_f64(),
                m.footprint_gb,
                reason::describe(bits),
                m.brief()
            );
            exit_now(EXIT_CODE);
        }
        if level >= Level::Shed && (level > prev || t - last_shed >= RESHED_S) {
            s.epoch.fetch_add(1, Ordering::Relaxed);
            last_shed = t;
        }
        prev = level;
        s.level.store(level as u8, Ordering::Relaxed);
        s.reasons.store(bits, Ordering::Relaxed);
        if let Ok(mut slot) = s.metrics.lock() {
            *slot = m;
        }
    }
}

#[derive(Default)]
struct Worker {
    est: Option<f64>,
    steps: u64,
    paused: bool,
    held: Duration,
    epoch: u64,
    priority_set: bool,
}

thread_local! {
    static WORKER: RefCell<Worker> = RefCell::new(Worker::default());
}

pub struct Request(());

impl Drop for Request {
    fn drop(&mut self) {
        if let Some(s) = shared() {
            s.active.leave();
        }
    }
}

fn ensure_priority(s: &Shared) {
    let Some(p) = s.cfg.gpu_priority else {
        return;
    };
    if WORKER.with(|w| std::mem::replace(&mut w.borrow_mut().priority_set, true)) {
        return;
    }
    let before = gpu_queue_priority(p as i64);
    let msg = match before {
        b if b >= 0 => format!("{b} -> {p}"),
        -2 => "not supported by this GPU queue".to_string(),
        _ => "unavailable".to_string(),
    };
    eprintln!("tachyon nice: GPU queue priority {msg}");
    if let Ok(mut slot) = s.gpu_priority.lock() {
        *slot = Some(msg);
    }
}

pub fn request_start() -> Option<Request> {
    let s = shared()?;
    s.active.enter();
    WORKER.with(|w| {
        let mut w = w.borrow_mut();
        w.held = Duration::ZERO;
        w.paused = false;
        w.steps = 0;
    });
    ensure_priority(s);
    hold(s);
    Some(Request(()))
}

fn hold(s: &Shared) -> Level {
    let mut level = s.level();
    if level < Level::Hold {
        return level;
    }
    let t0 = Instant::now();
    let before = WORKER.with(|w| w.borrow().held);
    while before + t0.elapsed() < s.cfg.hold_max {
        std::thread::sleep(Duration::from_millis(100));
        level = s.level();
        if level < Level::Hold {
            break;
        }
    }
    let waited = t0.elapsed();
    WORKER.with(|w| w.borrow_mut().held += waited);
    s.held_us
        .fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
    level
}

fn pause(s: &Shared, secs: f64) {
    if secs <= 0.0 {
        return;
    }
    let d = Duration::from_secs_f64(secs.min(5.0));
    std::thread::sleep(d);
    s.slept_us
        .fetch_add(d.as_micros() as u64, Ordering::Relaxed);
}

pub fn decode_step(elapsed: Duration) {
    let Some(s) = shared() else {
        return;
    };
    let level = hold(s);
    let secs = WORKER.with(|w| {
        let mut w = w.borrow_mut();
        w.steps += 1;
        let e = elapsed.as_secs_f64();
        if !w.paused || w.est.is_none() {
            w.est = Some(w.est.map_or(e, |x| 0.8 * x + 0.2 * e));
        }
        let secs = if w.steps % 32 == 0 {
            0.0
        } else {
            decode_pause(level, &s.cfg.duty, w.est.unwrap_or(e))
        };
        w.paused = secs > 0.0;
        secs
    });
    pause(s, secs);
}

pub fn prefill_chunk(busy: Duration) {
    let Some(s) = shared() else {
        return;
    };
    let level = hold(s);
    pause(s, chunk_pause(level, &s.cfg.duty, busy.as_secs_f64()));
}

pub fn shed_due() -> Option<bool> {
    let s = shared()?;
    let epoch = s.epoch.load(Ordering::Relaxed);
    let due = WORKER.with(|w| {
        let mut w = w.borrow_mut();
        let due = w.epoch != epoch;
        w.epoch = epoch;
        due
    });
    let level = s.level();
    (due && level >= Level::Shed).then_some(level == Level::Hold)
}

pub fn record_shed(freed_bytes: i64, dropped: usize, kept: usize, deep: bool) {
    let Some(s) = shared() else {
        return;
    };
    s.sheds.fetch_add(1, Ordering::Relaxed);
    s.freed
        .fetch_add(freed_bytes.max(0) as u64, Ordering::Relaxed);
    eprintln!(
        "tachyon nice: shed{} freed {:.2} GB (prefix snapshots dropped {dropped}, kept {kept})",
        if deep { " (deep)" } else { "" },
        freed_bytes as f64 / GB
    );
}

pub fn malloc_relief() -> usize {
    sys::malloc_relief()
}

pub fn footprint() -> Option<u64> {
    sys::footprint()
}

/// GPU counters the driver publishes without privileges (macOS: the
/// `AGXAccelerator` registry entry). Fields the driver leaves out are `None`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuStats {
    pub device_pct: Option<i64>,
    pub renderer_pct: Option<i64>,
    pub tiler_pct: Option<i64>,
    pub in_use_bytes: Option<i64>,
    pub cores: Option<i64>,
}

/// The host probe nice mode samples, for other readers (`tachyon-cli report`).
pub mod host {
    pub use super::sys::{Probe, gpu_stats};
}

#[cfg(target_os = "macos")]
mod sys {
    use super::{Counters, GpuStats, Reading};
    use std::ffi::{CString, c_char, c_int, c_void};
    use std::ptr;

    unsafe extern "C" {
        fn notify_register_check(name: *const c_char, token: *mut c_int) -> u32;
        fn notify_get_state(token: c_int, state: *mut u64) -> u32;
        fn malloc_zone_pressure_relief(zone: *mut c_void, goal: usize) -> usize;
        fn proc_pid_rusage(pid: c_int, flavor: c_int, buffer: *mut u64) -> c_int;
        fn mach_host_self() -> libc::mach_port_t;
    }

    #[link(name = "IOKit", kind = "framework")]
    unsafe extern "C" {
        fn IOServiceMatching(name: *const c_char) -> *mut c_void;
        fn IOServiceGetMatchingServices(
            main: u32,
            matching: *const c_void,
            existing: *mut u32,
        ) -> c_int;
        fn IOServiceGetMatchingService(main: u32, matching: *const c_void) -> u32;
        fn IOIteratorNext(iterator: u32) -> u32;
        fn IOObjectRelease(object: u32) -> c_int;
        fn IORegistryEntryCreateCFProperty(
            entry: u32,
            key: *const c_void,
            allocator: *const c_void,
            options: u32,
        ) -> *const c_void;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFStringCreateWithCString(
            alloc: *const c_void,
            s: *const c_char,
            encoding: u32,
        ) -> *const c_void;
        fn CFDictionaryGetValue(dict: *const c_void, key: *const c_void) -> *const c_void;
        fn CFNumberGetValue(number: *const c_void, kind: isize, out: *mut c_void) -> u8;
        fn CFGetTypeID(cf: *const c_void) -> usize;
        fn CFNumberGetTypeID() -> usize;
        fn CFDictionaryGetTypeID() -> usize;
        fn CFRelease(cf: *const c_void);
    }

    const UTF8: u32 = 0x0800_0100;
    const SINT64: isize = 4;

    fn sysctl_u64(name: &str) -> Option<u64> {
        let c = CString::new(name).ok()?;
        let mut v: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let rc = unsafe {
            libc::sysctlbyname(
                c.as_ptr(),
                (&raw mut v).cast(),
                &mut len,
                ptr::null_mut(),
                0,
            )
        };
        (rc == 0).then_some(if len == 4 { v & 0xffff_ffff } else { v })
    }

    pub fn total_ram() -> u64 {
        sysctl_u64("hw.memsize").unwrap_or(0)
    }

    fn rusage() -> Option<[u64; 64]> {
        let mut buf = [0u64; 64];
        let rc = unsafe { proc_pid_rusage(std::process::id() as c_int, 2, buf.as_mut_ptr()) };
        (rc == 0).then_some(buf)
    }

    pub fn footprint() -> Option<u64> {
        rusage().map(|b| b[2 + 7])
    }

    pub fn malloc_relief() -> usize {
        unsafe { malloc_zone_pressure_relief(ptr::null_mut(), 0) }
    }

    struct CfKey(*const c_void);

    impl CfKey {
        fn new(s: &str) -> Self {
            let c = CString::new(s).expect("static key");
            Self(unsafe { CFStringCreateWithCString(ptr::null(), c.as_ptr(), UTF8) })
        }
    }

    impl Drop for CfKey {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CFRelease(self.0) };
            }
        }
    }

    /// Utilization and memory of the Apple GPU, read from its registry entry.
    pub fn gpu_stats() -> Option<GpuStats> {
        let name = CString::new("AGXAccelerator").ok()?;
        let entry = unsafe { IOServiceGetMatchingService(0, IOServiceMatching(name.as_ptr())) };
        if entry == 0 {
            return None;
        }
        let property = |key: &str| {
            let key = CfKey::new(key);
            unsafe { IORegistryEntryCreateCFProperty(entry, key.0, ptr::null(), 0) }
        };
        let mut out = GpuStats::default();
        let cores = property("gpu-core-count");
        if !cores.is_null() {
            out.cores = cf_i64(cores);
            unsafe { CFRelease(cores) };
        }
        let stats = property("PerformanceStatistics");
        if !stats.is_null() {
            if unsafe { CFGetTypeID(stats) == CFDictionaryGetTypeID() } {
                let get = |k: &str| {
                    let key = CfKey::new(k);
                    cf_i64(unsafe { CFDictionaryGetValue(stats, key.0) })
                };
                out.device_pct = get("Device Utilization %");
                out.renderer_pct = get("Renderer Utilization %");
                out.tiler_pct = get("Tiler Utilization %");
                out.in_use_bytes = get("In use system memory");
            }
            unsafe { CFRelease(stats) };
        }
        unsafe { IOObjectRelease(entry) };
        Some(out)
    }

    fn cf_i64(value: *const c_void) -> Option<i64> {
        if value.is_null() || unsafe { CFGetTypeID(value) != CFNumberGetTypeID() } {
            return None;
        }
        let mut out: i64 = 0;
        let ok = unsafe { CFNumberGetValue(value, SINT64, (&raw mut out).cast()) };
        (ok != 0).then_some(out)
    }

    struct Keys {
        statistics: CfKey,
        bytes_read: CfKey,
        bytes_write: CfKey,
        time_read: CfKey,
        time_write: CfKey,
        idle: CfKey,
    }

    pub struct Probe {
        host: libc::mach_port_t,
        thermal: Option<c_int>,
        ncpu: u32,
        page_size: u64,
        keys: Keys,
        hid: u32,
    }

    impl Default for Probe {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Probe {
        pub fn new() -> Self {
            let name = CString::new("com.apple.system.thermalpressurelevel").expect("static name");
            let mut token: c_int = 0;
            let thermal =
                (unsafe { notify_register_check(name.as_ptr(), &mut token) } == 0).then_some(token);
            let hid_name = CString::new("IOHIDSystem").expect("static name");
            let hid =
                unsafe { IOServiceGetMatchingService(0, IOServiceMatching(hid_name.as_ptr())) };
            Self {
                host: unsafe { mach_host_self() },
                thermal,
                ncpu: sysctl_u64("hw.ncpu").unwrap_or(1) as u32,
                page_size: sysctl_u64("hw.pagesize").unwrap_or(16384),
                keys: Keys {
                    statistics: CfKey::new("Statistics"),
                    bytes_read: CfKey::new("Bytes (Read)"),
                    bytes_write: CfKey::new("Bytes (Write)"),
                    time_read: CfKey::new("Total Time (Read)"),
                    time_write: CfKey::new("Total Time (Write)"),
                    idle: CfKey::new("HIDIdleTime"),
                },
                hid,
            }
        }

        fn vm(&self) -> Option<libc::vm_statistics64> {
            let mut stats: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
            let mut count = libc::HOST_VM_INFO64_COUNT;
            let rc = unsafe {
                libc::host_statistics64(
                    self.host,
                    libc::HOST_VM_INFO64,
                    (&raw mut stats).cast(),
                    &mut count,
                )
            };
            (rc == 0).then_some(stats)
        }

        fn thermal(&self) -> u32 {
            let Some(token) = self.thermal else {
                return 0;
            };
            let mut state: u64 = 0;
            if unsafe { notify_get_state(token, &mut state) } == 0 {
                state as u32
            } else {
                0
            }
        }

        fn disk(&self) -> (u64, u64) {
            let name = CString::new("IOBlockStorageDriver").expect("static name");
            let mut iter: u32 = 0;
            let rc = unsafe {
                IOServiceGetMatchingServices(0, IOServiceMatching(name.as_ptr()), &mut iter)
            };
            if rc != 0 {
                return (0, 0);
            }
            let (mut bytes, mut ns) = (0u64, 0u64);
            loop {
                let entry = unsafe { IOIteratorNext(iter) };
                if entry == 0 {
                    break;
                }
                let stats = unsafe {
                    IORegistryEntryCreateCFProperty(entry, self.keys.statistics.0, ptr::null(), 0)
                };
                if !stats.is_null() {
                    if unsafe { CFGetTypeID(stats) == CFDictionaryGetTypeID() } {
                        let get = |k: &CfKey| {
                            cf_i64(unsafe { CFDictionaryGetValue(stats, k.0) })
                                .unwrap_or(0)
                                .max(0) as u64
                        };
                        bytes += get(&self.keys.bytes_read) + get(&self.keys.bytes_write);
                        ns += get(&self.keys.time_read) + get(&self.keys.time_write);
                    }
                    unsafe { CFRelease(stats) };
                }
                unsafe { IOObjectRelease(entry) };
            }
            unsafe { IOObjectRelease(iter) };
            (bytes, ns)
        }

        fn user_idle_s(&self) -> Option<f64> {
            if self.hid == 0 {
                return None;
            }
            let v = unsafe {
                IORegistryEntryCreateCFProperty(self.hid, self.keys.idle.0, ptr::null(), 0)
            };
            if v.is_null() {
                return None;
            }
            let ns = cf_i64(v);
            unsafe { CFRelease(v) };
            ns.map(|n| n as f64 / 1e9)
        }

        pub fn read(&mut self, t: f64, hiccup_ms: f64, gpu_ms: Option<f64>) -> Reading {
            let vm = self.vm();
            let (disk_bytes, disk_ns) = self.disk();
            let usage = rusage();
            let mut load = [0f64; 3];
            let load1 = if unsafe { libc::getloadavg(load.as_mut_ptr(), 3) } >= 1 {
                load[0]
            } else {
                0.0
            };
            Reading {
                t,
                pressure: sysctl_u64("kern.memorystatus_vm_pressure_level").unwrap_or(1) as u32,
                counters: Counters {
                    swapouts: vm.map_or(0, |v| v.swapouts),
                    swapins: vm.map_or(0, |v| v.swapins),
                    decompressions: vm.map_or(0, |v| v.decompressions),
                    pageins: vm.map_or(0, |v| v.pageins),
                    disk_bytes,
                    disk_ns,
                    own_disk_bytes: usage.map_or(0, |b| b[2 + 16] + b[2 + 17]),
                },
                page_size: self.page_size,
                thermal: self.thermal(),
                footprint: usage.map(|b| b[2 + 7]),
                load1,
                ncpu: self.ncpu,
                hiccup_ms,
                gpu_ms,
                user_idle_s: self.user_idle_s(),
            }
        }
    }

    impl Drop for Probe {
        fn drop(&mut self) {
            if self.hid != 0 {
                unsafe { IOObjectRelease(self.hid) };
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod sys {
    use super::{GpuStats, Reading};

    pub fn gpu_stats() -> Option<GpuStats> {
        None
    }

    #[cfg(unix)]
    pub fn total_ram() -> u64 {
        let pages = unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) };
        let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if pages > 0 && size > 0 {
            pages as u64 * size as u64
        } else {
            0
        }
    }

    #[cfg(not(unix))]
    pub fn total_ram() -> u64 {
        0
    }

    #[cfg(target_os = "android")]
    fn load1() -> f64 {
        std::fs::read_to_string("/proc/loadavg")
            .ok()
            .and_then(|s| s.split_whitespace().next()?.parse().ok())
            .unwrap_or(0.0)
    }

    #[cfg(all(unix, not(target_os = "android")))]
    fn load1() -> f64 {
        let mut load = [0f64; 3];
        if unsafe { libc::getloadavg(load.as_mut_ptr(), 3) } >= 1 {
            load[0]
        } else {
            0.0
        }
    }

    #[cfg(not(unix))]
    fn load1() -> f64 {
        0.0
    }

    pub fn footprint() -> Option<u64> {
        None
    }

    pub fn malloc_relief() -> usize {
        0
    }

    pub struct Probe;

    impl Default for Probe {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Probe {
        pub fn new() -> Self {
            Probe
        }

        pub fn read(&mut self, t: f64, hiccup_ms: f64, gpu_ms: Option<f64>) -> Reading {
            Reading {
                t,
                pressure: 1,
                page_size: 4096,
                load1: load1(),
                ncpu: std::thread::available_parallelism().map_or(1, |n| n.get() as u32),
                hiccup_ms,
                gpu_ms,
                ..Reading::default()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_engine_stays_active_until_its_last_request_ends() {
        let a = Active::default();
        assert!(!a.any());
        a.enter();
        a.enter();
        a.leave();
        assert!(a.any(), "a batched request still runs");
        a.leave();
        assert!(!a.any());
    }

    #[test]
    fn the_exit_guard_needs_sustained_critical_memory_and_a_large_footprint() {
        let crit = reason::CRITICAL | reason::PRESSURE;
        let mut g = ExitGuard::new();
        assert!(!g.step(crit, 20.0, 5.0, 0.0, 5.0));
        assert!(!g.step(crit, 20.0, 5.0, 4.5, 5.0));
        assert!(g.step(crit, 20.0, 5.0, 5.0, 5.0));

        let mut g = ExitGuard::new();
        assert!(!g.step(reason::SWAPOUT_HEAVY, 20.0, 5.0, 0.0, 5.0));
        assert!(!g.step(reason::PRESSURE | reason::SWAPOUT, 20.0, 5.0, 3.0, 5.0));
        assert!(!g.step(reason::SWAPOUT_HEAVY, 20.0, 5.0, 6.0, 5.0));
        assert!(g.step(reason::SWAPOUT_HEAVY, 20.0, 5.0, 11.0, 5.0));

        let mut g = ExitGuard::new();
        assert!(!g.step(crit, 1.0, 5.0, 0.0, 5.0));
        assert!(!g.step(crit, 1.0, 5.0, 60.0, 5.0));
    }

    fn reading(t: f64, swapouts: u64) -> Reading {
        Reading {
            t,
            pressure: 1,
            counters: Counters {
                swapouts,
                ..Counters::default()
            },
            page_size: 16384,
            ncpu: 14,
            ..Reading::default()
        }
    }

    fn calm() -> Metrics {
        Metrics {
            pressure: 1,
            share_gb: 24.0,
            footprint_gb: 20.0,
            ..Metrics::default()
        }
    }

    #[test]
    fn swapout_rate_comes_from_the_window_ends() {
        let w = [reading(0.0, 0), reading(1.0, 100), reading(2.0, 1000)];
        let m = metrics(&w, 0);
        assert!((m.swapout_mb_s - 1000.0 * 16384.0 / 1e6 / 2.0).abs() < 1e-9);
        assert_eq!(metrics(&w[..1], 0).swapout_mb_s, 0.0);
    }

    #[test]
    fn a_quiet_machine_is_normal() {
        assert_eq!(assess(&calm(), &Limits::default()), (Level::Normal, 0));
    }

    #[test]
    fn memory_signals_shed_and_hold() {
        let l = Limits::default();
        let mut m = calm();
        m.pressure = 2;
        assert_eq!(assess(&m, &l), (Level::Shed, reason::PRESSURE));
        m.pressure = 4;
        assert_eq!(assess(&m, &l).0, Level::Hold);
        let mut m = calm();
        m.swapout_mb_s = 5.0;
        assert_eq!(assess(&m, &l), (Level::Shed, reason::SWAPOUT));
        m.swapout_mb_s = 100.0;
        assert_eq!(assess(&m, &l), (Level::Hold, reason::SWAPOUT_HEAVY));
        let mut m = calm();
        m.footprint_gb = 25.0;
        assert_eq!(assess(&m, &l), (Level::Shed, reason::FOOTPRINT));
    }

    #[test]
    fn responsiveness_signals_only_ease() {
        let l = Limits::default();
        let sets: [fn(&mut Metrics); 6] = [
            |m: &mut Metrics| m.gpu_ms = Some(40.0),
            |m: &mut Metrics| m.hiccup_ms = 50.0,
            |m: &mut Metrics| m.thermal = 2,
            |m: &mut Metrics| m.disk_qd = 30.0,
            |m: &mut Metrics| m.load_per_core = 3.0,
            |m: &mut Metrics| m.decomp_mb_s = 300.0,
        ];
        for set in sets {
            let mut m = calm();
            set(&mut m);
            let (level, bits) = assess(&m, &l);
            assert_eq!(level, Level::Ease, "{m:?}");
            assert_ne!(bits, 0);
        }
        let mut m = calm();
        m.gpu_ms = Some(40.0);
        m.pressure = 2;
        assert_eq!(
            assess(&m, &l),
            (Level::Shed, reason::PRESSURE | reason::GPU)
        );
    }

    #[test]
    fn the_level_rises_at_once_and_falls_one_step_per_calm_period() {
        let mut c = Controller::new(Duration::from_secs(5));
        assert_eq!(c.step(Level::Hold, 0.0), Level::Hold);
        assert_eq!(c.step(Level::Normal, 1.0), Level::Hold);
        assert_eq!(c.step(Level::Normal, 5.9), Level::Hold);
        assert_eq!(c.step(Level::Normal, 6.0), Level::Shed);
        assert_eq!(c.step(Level::Normal, 10.0), Level::Shed);
        assert_eq!(c.step(Level::Normal, 11.0), Level::Ease);
        assert_eq!(c.step(Level::Shed, 12.0), Level::Shed);
        assert_eq!(c.step(Level::Ease, 13.0), Level::Shed);
        assert_eq!(c.step(Level::Shed, 14.0), Level::Shed);
        assert_eq!(c.step(Level::Ease, 15.0), Level::Shed);
        assert_eq!(c.step(Level::Ease, 20.0), Level::Ease);
        assert_eq!(c.step(Level::Ease, 30.0), Level::Ease);
    }

    #[test]
    fn pauses_follow_the_duty_cycle() {
        let duty = [1.0, 0.6, 0.4, 0.25];
        assert_eq!(decode_pause(Level::Normal, &duty, 0.011), 0.0);
        assert!((decode_pause(Level::Shed, &duty, 0.010) - 0.025).abs() < 1e-12);
        assert_eq!(chunk_pause(Level::Normal, &duty, 1.0), 0.0);
        assert!((chunk_pause(Level::Ease, &duty, 0.6) - 0.4).abs() < 1e-12);
        assert!((chunk_pause(Level::Hold, &duty, 1.0) - 3.0).abs() < 1e-12);
    }

    #[test]
    fn limits_parse_and_reject() {
        let l = Limits::parse("swapout_shed=8, gpu_ms=12,thermal=2").unwrap();
        assert_eq!(l.swapout_shed_mb_s, 8.0);
        assert_eq!(l.gpu_ms, 12.0);
        assert_eq!(l.thermal, 2);
        assert_eq!(Limits::parse("").unwrap(), Limits::default());
        assert!(Limits::parse("gpu=1").is_err());
        assert!(Limits::parse("gpu_ms").is_err());
        assert!(Limits::parse("gpu_ms=-1").is_err());
    }

    #[test]
    fn overrides_replace_measured_values() {
        let mut m = calm();
        apply_overrides(
            &mut m,
            "pressure=4\nswapout=12.5, gpu_ms=30\nbogus\nfootprint_gb=x",
        );
        assert_eq!(m.pressure, 4);
        assert_eq!(m.swapout_mb_s, 12.5);
        assert_eq!(m.gpu_ms, Some(30.0));
        assert_eq!(m.footprint_gb, 20.0);
    }

    #[test]
    fn reasons_read_as_words() {
        assert_eq!(reason::describe(0), "-");
        assert_eq!(
            reason::describe(reason::SWAPOUT | reason::GPU),
            "swapout+gpu"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn the_probe_reads_this_machine() {
        let mut p = sys::Probe::new();
        let a = p.read(0.0, 0.0, None);
        let b = p.read(0.5, 0.0, None);
        assert!(matches!(a.pressure, 1 | 2 | 4), "{}", a.pressure);
        assert!(a.ncpu >= 1);
        assert!(a.footprint.is_some_and(|f| f > 0));
        assert!(b.counters.disk_bytes >= a.counters.disk_bytes);
        assert!(sys::total_ram() > 0);
    }
}
