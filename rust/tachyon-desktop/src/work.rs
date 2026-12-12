//! While the phone app answers, Android shows an ongoing notification (a
//! foreground service, `WorkService.kt`) with the answer's speed and, for a
//! model on the phone, the app's memory, the phone's free memory and the CPU
//! load; its Stop action stops the answer. The service also keeps the app
//! running when it is in the background. Elsewhere this module does nothing.

#![cfg_attr(not(target_os = "android"), allow(dead_code))]

use serde::Serialize;
use std::sync::mpsc;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

#[derive(Serialize, Clone)]
struct Note {
    title: String,
    text: String,
    lines: Vec<String>,
}

enum Cmd {
    Begin(Note),
    Update(Note),
    End,
}

static TX: OnceLock<mpsc::Sender<Cmd>> = OnceLock::new();
static STOP: OnceLock<Box<dyn Fn() + Send + Sync>> = OnceLock::new();

fn send(cmd: Cmd) {
    if let Some(tx) = TX.get() {
        let _ = tx.send(cmd);
    }
}

/// What the notification's Stop does.
pub fn on_stop(f: impl Fn() + Send + Sync + 'static) {
    let _ = STOP.set(Box::new(f));
}

#[cfg(target_os = "android")]
#[unsafe(no_mangle)]
pub extern "system" fn Java_dev_tachyon_mobile_WorkService_nativeStop(
    _env: *mut std::ffi::c_void,
    _class: *mut std::ffi::c_void,
) {
    if let Some(f) = STOP.get() {
        f();
    }
}

#[cfg(target_os = "android")]
pub fn init() -> tauri::plugin::TauriPlugin<tauri::Wry> {
    tauri::plugin::Builder::new("work")
        .setup(|_app, api| {
            let handle = api.register_android_plugin("dev.tachyon.mobile", "WorkPlugin")?;
            let (tx, rx) = mpsc::channel();
            let _ = TX.set(tx);
            std::thread::Builder::new()
                .name("work-notify".into())
                .spawn(move || notify(handle, rx))?;
            Ok(())
        })
        .build()
}

/// Passes notes on in order, skipping an update that a newer one replaces, so
/// a slow main thread never holds up the answer.
#[cfg(target_os = "android")]
fn notify(handle: tauri::plugin::PluginHandle<tauri::Wry>, rx: mpsc::Receiver<Cmd>) {
    while let Ok(first) = rx.recv() {
        let mut batch: Vec<Cmd> = vec![first];
        batch.extend(rx.try_iter());
        for (i, cmd) in batch.iter().enumerate() {
            let (name, note) = match cmd {
                Cmd::Begin(n) => ("begin", Some(n)),
                Cmd::Update(n) if !matches!(batch.get(i + 1), Some(Cmd::Update(_))) => {
                    ("update", Some(n))
                }
                Cmd::Update(_) => continue,
                Cmd::End => ("end", None),
            };
            let _ = handle.run_mobile_plugin::<serde_json::Value>(name, note);
        }
    }
}

struct State {
    place: String,
    status: Option<String>,
    t0: Instant,
    first: Option<Instant>,
    tokens: u64,
    pushed: Instant,
    cpu: Option<(f64, Instant)>,
}

/// One answer's notification: shown on creation, updated about once a second
/// as tokens arrive, removed on drop.
pub struct Progress {
    title: String,
    on_phone: bool,
    state: Mutex<State>,
}

impl Progress {
    pub fn begin(title: impl Into<String>, on_phone: bool) -> Self {
        let now = Instant::now();
        let p = Self {
            title: title.into(),
            on_phone,
            state: Mutex::new(State {
                place: String::new(),
                status: None,
                t0: now,
                first: None,
                tokens: 0,
                pushed: now,
                cpu: None,
            }),
        };
        if TX.get().is_some() {
            let mut s = p.state.lock().unwrap();
            let note = p.note(&mut s);
            drop(s);
            send(Cmd::Begin(note));
        }
        p
    }

    #[cfg_attr(not(feature = "ondevice"), allow(dead_code))]
    pub fn status(&self, text: &str) {
        let mut s = self.state.lock().unwrap();
        s.status = Some(text.to_string());
        self.push(&mut s);
    }

    #[cfg_attr(not(feature = "ondevice"), allow(dead_code))]
    pub fn place(&self, text: &str) {
        self.state.lock().unwrap().place = text.to_string();
    }

    pub fn token(&self) {
        let mut s = self.state.lock().unwrap();
        s.tokens += 1;
        if s.first.is_none() {
            s.first = Some(Instant::now());
            s.status = None;
            self.push(&mut s);
        } else if s.pushed.elapsed() >= Duration::from_secs(1) {
            self.push(&mut s);
        }
    }

    fn push(&self, s: &mut State) {
        if TX.get().is_none() {
            return;
        }
        s.pushed = Instant::now();
        let note = self.note(s);
        send(Cmd::Update(note));
    }

    fn note(&self, s: &mut State) -> Note {
        let speed = s.first.filter(|_| s.tokens > 1).and_then(|f| {
            let secs = f.elapsed().as_secs_f64();
            (secs > 0.0).then(|| (s.tokens - 1) as f64 / secs)
        });
        let text = match (&s.status, s.tokens, speed) {
            (Some(status), _, _) => status.clone(),
            (None, 0, _) => "Reading the prompt...".into(),
            (None, n, Some(v)) => format!("{n} tokens, {v:.1} tokens/s"),
            (None, 1, None) => "1 token".into(),
            (None, n, None) => format!("{n} tokens"),
        };
        let mut lines = vec![text.clone()];
        if let Some(f) = s.first {
            lines.push(format!(
                "First token after {:.1} s",
                (f - s.t0).as_secs_f64()
            ));
        }
        if !s.place.is_empty() {
            lines.push(format!("Runs on: {}", s.place));
        }
        if self.on_phone {
            if let Some((rss, swap)) = own_memory() {
                lines.push(format!(
                    "App memory: {} in RAM, {} in swap",
                    size(rss),
                    size(swap)
                ));
            }
            if let Some((free, total)) = phone_memory() {
                lines.push(format!(
                    "Phone memory: {} free of {}",
                    size(free),
                    size(total)
                ));
            }
            if let Some(load) = cpu_load(&mut s.cpu) {
                let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
                lines.push(format!("CPU: {load:.0}% of {cores} cores"));
            }
        }
        Note {
            title: self.title.clone(),
            text,
            lines,
        }
    }
}

impl Drop for Progress {
    fn drop(&mut self) {
        send(Cmd::End);
    }
}

fn size(bytes: u64) -> String {
    if bytes >= 1 << 30 {
        format!("{:.1} GB", bytes as f64 / (1u64 << 30) as f64)
    } else {
        format!("{} MB", bytes >> 20)
    }
}

fn kb_field(text: &str, key: &str) -> Option<u64> {
    let line = text.lines().find(|l| l.starts_with(key))?;
    line[key.len()..]
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()
        .map(|kb| kb << 10)
}

/// Resident and swapped-out bytes of this process.
fn own_memory() -> Option<(u64, u64)> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    Some((
        kb_field(&s, "VmRSS:")?,
        kb_field(&s, "VmSwap:").unwrap_or(0),
    ))
}

/// Available and total bytes of the phone.
fn phone_memory() -> Option<(u64, u64)> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    Some((kb_field(&s, "MemAvailable:")?, kb_field(&s, "MemTotal:")?))
}

/// CPU seconds this process has used (user and system), from `/proc/self/stat`
/// in clock ticks of 1/100 s.
fn cpu_seconds(stat: &str) -> Option<f64> {
    let rest = &stat[stat.rfind(')')? + 1..];
    let f: Vec<&str> = rest.split_whitespace().collect();
    let ticks = f.get(11)?.parse::<u64>().ok()? + f.get(12)?.parse::<u64>().ok()?;
    Some(ticks as f64 / 100.0)
}

/// This process's share of all cores since the last call, in percent.
fn cpu_load(last: &mut Option<(f64, Instant)>) -> Option<f64> {
    let now = (
        cpu_seconds(&std::fs::read_to_string("/proc/self/stat").ok()?)?,
        Instant::now(),
    );
    let prev = last.replace(now)?;
    let wall = (now.1 - prev.1).as_secs_f64();
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get()) as f64;
    (wall > 0.2).then(|| ((now.0 - prev.0) / wall / cores * 100.0).clamp(0.0, 100.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proc_fields_parse() {
        let status = "Name:\tapp\nVmRSS:\t  1024 kB\nVmSwap:\t     2 kB\n";
        assert_eq!(kb_field(status, "VmRSS:"), Some(1 << 20));
        assert_eq!(kb_field(status, "VmSwap:"), Some(2048));
        assert_eq!(kb_field(status, "VmHWM:"), None);
        let stat = "123 (app (x) 1) S 1 2 3 4 5 6 7 8 9 10 250 50 0 0";
        assert_eq!(cpu_seconds(stat), Some(3.0));
        assert_eq!(size(3 << 29), "1.5 GB");
        assert_eq!(size(300 << 20), "300 MB");
    }

    #[test]
    fn notes_say_where_the_answer_is() {
        let p = Progress::begin("Answering on this phone", false);
        let mut s = p.state.lock().unwrap();
        assert_eq!(p.note(&mut s).text, "Reading the prompt...");
        s.status = Some("Loading...".into());
        assert_eq!(p.note(&mut s).text, "Loading...");
        s.status = None;
        s.tokens = 1;
        s.first = Some(Instant::now());
        s.place = "CPU".into();
        let n = p.note(&mut s);
        assert_eq!(n.text, "1 token");
        assert!(n.lines.iter().any(|l| l == "Runs on: CPU"));
    }
}
