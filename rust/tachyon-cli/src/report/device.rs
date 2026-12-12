//! What the report says about the machine: OS, CPU, memory, GPU, power and
//! the build. Every reader is best effort: a fact the platform does not offer
//! is left out, never guessed. Nothing that names the person or the machine
//! (user, host name, serial numbers, addresses) is read, and
//! [`redact`] removes the home directory, user and host names from whatever
//! the engine reported.

use serde_json::{Map, Value, json};

/// Static facts, read once before the run.
pub fn facts() -> Value {
    let mut out = Map::new();
    out.insert("os".into(), os());
    out.insert("cpu".into(), cpu());
    out.insert("memory".into(), memory());
    out.insert("gpu".into(), gpu());
    out.insert("power".into(), power());
    if let Some(model) = host_model() {
        out.insert("host_model".into(), json!(model));
    }
    Value::Object(out)
}

/// The binary that ran: version, commit, target, profile, features.
pub fn build(backends: &[&str]) -> Value {
    let mut features = Vec::new();
    if cfg!(feature = "mlx") {
        features.push("mlx");
    }
    if cfg!(feature = "portable") {
        features.push("portable");
    }
    if cfg!(feature = "mesh") {
        features.push("mesh");
    }
    if cfg!(feature = "torch") {
        features.push("torch");
    }
    json!({
        "version": env!("CARGO_PKG_VERSION"),
        "git_rev": option_env!("BUILD_GIT_REV"),
        "rustc": option_env!("BUILD_RUSTC"),
        "target": option_env!("BUILD_TARGET")
            .map(str::to_string)
            .unwrap_or_else(|| format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS)),
        "profile": if cfg!(debug_assertions) { "debug" } else { "release" },
        "features": features,
        "backends": backends,
    })
}

/// Strings that identify the person or the machine, each with its stand-in.
pub fn private_strings() -> Vec<(String, &'static str)> {
    let mut out = Vec::new();
    if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
        let home = home
            .to_string_lossy()
            .trim_end_matches(['/', '\\'])
            .to_string();
        if home.len() > 1 {
            out.push((home, "~"));
        }
    }
    for var in ["USER", "USERNAME", "LOGNAME"] {
        if let Ok(user) = std::env::var(var)
            && user.len() >= 3
            && !out.iter().any(|(s, _)| *s == user)
        {
            out.push((user, "<user>"));
        }
    }
    if let Some(host) = hostname() {
        let short = host.split('.').next().unwrap_or(&host).to_string();
        if short.len() >= 3 {
            out.push((host.clone(), "<host>"));
            if short != host {
                out.push((short, "<host>"));
            }
        }
    }
    out.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
    out
}

/// Replace every private string in every string of `value`, keys included.
pub fn redact(value: &mut Value, private: &[(String, &'static str)]) {
    match value {
        Value::String(s) => *s = redact_str(s, private),
        Value::Array(items) => items.iter_mut().for_each(|v| redact(v, private)),
        Value::Object(map) => {
            let old = std::mem::take(map);
            for (k, mut v) in old {
                redact(&mut v, private);
                map.insert(redact_str(&k, private), v);
            }
        }
        _ => {}
    }
}

pub fn redact_str(s: &str, private: &[(String, &'static str)]) -> String {
    let mut out = s.to_string();
    for (needle, stand_in) in private {
        if out.contains(needle.as_str()) {
            out = out.replace(needle.as_str(), stand_in);
        }
    }
    out
}

/// The `TACHYON_*` variables set in this process, secrets as `"set"` (the
/// `knobs --json` registry; unregistered names are listed with their value).
pub fn knobs_set() -> Value {
    let vars: Vec<(String, String)> = std::env::vars()
        .filter(|(k, _)| k.starts_with("TACHYON_"))
        .collect();
    let registry = tachyon_core::knobs::report(vars.clone());
    let mut out = Map::new();
    if let Some(knobs) = registry["knobs"].as_array() {
        for k in knobs {
            if let (Some(name), Some(value)) = (k["name"].as_str(), k.get("value")) {
                out.insert(name.to_string(), value.clone());
            }
        }
    }
    for (name, value) in vars {
        if !out.contains_key(&name) {
            let secret = ["TOKEN", "KEY", "SECRET", "PASSWORD"]
                .iter()
                .any(|w| name.contains(w));
            out.insert(name, json!(if secret { "set" } else { value.as_str() }));
        }
    }
    Value::Object(out)
}

/// Swap in use now, bytes. Linux reads it from /proc/meminfo in the sampler.
#[cfg(target_os = "macos")]
pub fn swap_used() -> Option<u64> {
    platform::swap().map(|s| s.1)
}

/// CPU features the kernels dispatch on, as the running CPU reports them.
#[allow(unused_mut)]
fn cpu_features() -> Vec<&'static str> {
    let mut f: Vec<&'static str> = Vec::new();
    #[cfg(target_arch = "aarch64")]
    {
        macro_rules! arm {
            ($($name:tt),*) => {$(
                if std::arch::is_aarch64_feature_detected!($name) {
                    f.push($name);
                }
            )*};
        }
        arm!(
            "neon", "fp16", "fhm", "dotprod", "i8mm", "bf16", "sve", "sve2"
        );
    }
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! x86 {
            ($($name:tt),*) => {$(
                if std::arch::is_x86_feature_detected!($name) {
                    f.push($name);
                }
            )*};
        }
        x86!(
            "sse4.2",
            "avx",
            "avx2",
            "fma",
            "f16c",
            "avxvnni",
            "avx512f",
            "avx512bw",
            "avx512vl",
            "avx512vnni",
            "avx512bf16",
            "avx512fp16"
        );
        // AMX is not listed: no kernel dispatches on it, and std detects
        // it only behind the unstable `x86_amx_intrinsics` feature
        // (rust-lang/rust#126622), which stable rejects.
    }
    f
}

#[cfg_attr(target_os = "macos", allow(dead_code))]
fn logical_cpus() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

fn run(cmd: &str, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new(cmd)
        .args(args)
        .stderr(std::process::Stdio::null())
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

fn hostname() -> Option<String> {
    #[cfg(unix)]
    {
        let mut buf = [0u8; 256];
        let rc = unsafe { libc::gethostname(buf.as_mut_ptr().cast(), buf.len()) };
        if rc == 0 {
            let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            let name = String::from_utf8_lossy(&buf[..end]).trim().to_string();
            return (!name.is_empty()).then_some(name);
        }
        None
    }
    #[cfg(not(unix))]
    {
        std::env::var("COMPUTERNAME").ok()
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use serde_json::{Value, json};
    use std::ffi::CString;

    pub fn sysctl_str(name: &str) -> Option<String> {
        let c = CString::new(name).ok()?;
        let mut len = 0usize;
        let rc = unsafe {
            libc::sysctlbyname(
                c.as_ptr(),
                std::ptr::null_mut(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc != 0 || len == 0 {
            return None;
        }
        let mut buf = vec![0u8; len];
        let rc = unsafe {
            libc::sysctlbyname(
                c.as_ptr(),
                buf.as_mut_ptr().cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc != 0 {
            return None;
        }
        let end = buf.iter().position(|&b| b == 0).unwrap_or(len);
        let s = String::from_utf8_lossy(&buf[..end]).trim().to_string();
        (!s.is_empty()).then_some(s)
    }

    pub fn sysctl_u64(name: &str) -> Option<u64> {
        let c = CString::new(name).ok()?;
        let mut v: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let rc = unsafe {
            libc::sysctlbyname(
                c.as_ptr(),
                (&raw mut v).cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (rc == 0).then_some(if len == 4 { v & 0xffff_ffff } else { v })
    }

    /// `vm.swapusage`: total, available, used bytes.
    pub fn swap() -> Option<(u64, u64)> {
        let c = CString::new("vm.swapusage").ok()?;
        let mut buf = [0u64; 4];
        let mut len = std::mem::size_of_val(&buf);
        let rc = unsafe {
            libc::sysctlbyname(
                c.as_ptr(),
                buf.as_mut_ptr().cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        (rc == 0).then_some((buf[0], buf[2]))
    }

    pub fn os() -> Value {
        json!({
            "name": "macOS",
            "version": sysctl_str("kern.osproductversion"),
            "build": sysctl_str("kern.osversion"),
            "kernel": sysctl_str("kern.osrelease"),
        })
    }

    pub fn cpu() -> Value {
        let levels = sysctl_u64("hw.nperflevels").unwrap_or(0);
        let clusters: Vec<Value> = (0..levels)
            .map(|i| {
                let k = |f: &str| format!("hw.perflevel{i}.{f}");
                json!({
                    "name": sysctl_str(&k("name")),
                    "cores": sysctl_u64(&k("physicalcpu")),
                    "l1d_bytes": sysctl_u64(&k("l1dcachesize")),
                    "l2_bytes": sysctl_u64(&k("l2cachesize")),
                })
            })
            .collect();
        json!({
            "brand": sysctl_str("machdep.cpu.brand_string"),
            "logical": sysctl_u64("hw.logicalcpu"),
            "physical": sysctl_u64("hw.physicalcpu"),
            "clusters": clusters,
            "cacheline_bytes": sysctl_u64("hw.cachelinesize"),
            "page_bytes": sysctl_u64("hw.pagesize"),
        })
    }

    pub fn memory() -> Value {
        let swap = swap();
        json!({
            "total_bytes": sysctl_u64("hw.memsize"),
            "swap_total_bytes": swap.map(|s| s.0),
            "swap_used_bytes": swap.map(|s| s.1),
        })
    }

    pub fn gpu() -> Value {
        let stats = tachyon_engine::nice::host::gpu_stats();
        json!({
            "name": sysctl_str("machdep.cpu.brand_string"),
            "cores": stats.and_then(|s| s.cores),
            "unified_memory": true,
        })
    }

    pub fn power() -> Value {
        let batt = super::run("pmset", &["-g", "batt"]).unwrap_or_default();
        let source = if batt.contains("'AC Power'") {
            Some("ac")
        } else if batt.contains("'Battery Power'") {
            Some("battery")
        } else {
            None
        };
        let percent = batt.split_whitespace().find_map(|w| {
            w.trim_end_matches(';')
                .strip_suffix('%')
                .and_then(|p| p.parse::<u32>().ok())
        });
        let settings = super::run("pmset", &["-g"]).unwrap_or_default();
        let mode = settings.lines().find_map(|l| {
            let mut it = l.split_whitespace();
            match (it.next()?, it.next()?) {
                ("powermode", "0") | ("lowpowermode", "0") => Some("automatic"),
                ("powermode", "1") | ("lowpowermode", "1") => Some("low"),
                ("powermode", "2") => Some("high"),
                _ => None,
            }
        });
        json!({"source": source, "battery_pct": percent, "power_mode": mode})
    }

    pub fn host_model() -> Option<String> {
        sysctl_str("hw.model")
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod platform {
    use serde_json::{Value, json};
    use std::collections::{BTreeMap, BTreeSet};
    use std::fs;

    fn read(path: &str) -> Option<String> {
        fs::read_to_string(path)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    }

    fn meminfo(key: &str) -> Option<u64> {
        let text = fs::read_to_string("/proc/meminfo").ok()?;
        text.lines().find_map(|l| {
            let rest = l.strip_prefix(key)?.strip_prefix(':')?;
            Some(rest.split_whitespace().next()?.parse::<u64>().ok()? * 1024)
        })
    }

    fn getprop(name: &str) -> Option<String> {
        if cfg!(target_os = "android") {
            super::run("getprop", &[name])
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        } else {
            None
        }
    }

    pub fn os() -> Value {
        let pretty = read("/etc/os-release").and_then(|t| {
            t.lines()
                .find_map(|l| l.strip_prefix("PRETTY_NAME="))
                .map(|v| v.trim_matches('"').to_string())
        });
        let mut uts: libc::utsname = unsafe { std::mem::zeroed() };
        let (kernel, machine) = if unsafe { libc::uname(&mut uts) } == 0 {
            let s = |b: &[libc::c_char]| {
                let bytes: Vec<u8> = b
                    .iter()
                    .take_while(|&&c| c != 0)
                    .map(|&c| c as u8)
                    .collect();
                String::from_utf8_lossy(&bytes).into_owned()
            };
            (Some(s(&uts.release)), Some(s(&uts.machine)))
        } else {
            (None, None)
        };
        json!({
            "name": if cfg!(target_os = "android") { "Android" } else { "Linux" },
            "version": getprop("ro.build.version.release").or(pretty),
            "kernel": kernel,
            "machine": machine,
        })
    }

    pub fn cpu() -> Value {
        let info = fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
        let field = |key: &str| {
            info.lines().find_map(|l| {
                let (k, v) = l.split_once(':')?;
                (k.trim() == key).then(|| v.trim().to_string())
            })
        };
        let mut parts = BTreeSet::new();
        let mut cores = BTreeSet::new();
        let mut phys = String::new();
        for l in info.lines() {
            let Some((k, v)) = l.split_once(':') else {
                continue;
            };
            match k.trim() {
                "CPU part" => {
                    parts.insert(v.trim().to_string());
                }
                "physical id" => phys = v.trim().to_string(),
                "core id" => {
                    cores.insert((phys.clone(), v.trim().to_string()));
                }
                _ => {}
            }
        }
        let mut clusters: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for cpu in 0..super::logical_cpus().max(1) {
            if let Some(khz) = read(&format!(
                "/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq"
            ))
            .and_then(|v| v.parse::<u64>().ok())
            {
                clusters.entry(khz / 1000).or_default().push(cpu);
            }
        }
        let mut caches = Vec::new();
        for i in 0..8 {
            let base = format!("/sys/devices/system/cpu/cpu0/cache/index{i}");
            let (Some(level), Some(kind), Some(size)) = (
                read(&format!("{base}/level")),
                read(&format!("{base}/type")),
                read(&format!("{base}/size")),
            ) else {
                continue;
            };
            caches.push(json!({"level": level, "type": kind, "size": size}));
        }
        json!({
            "brand": field("model name")
                .or_else(|| field("Hardware"))
                .or_else(|| getprop("ro.soc.model")),
            "soc": getprop("ro.soc.model").or_else(|| getprop("ro.board.platform")),
            "implementer": field("CPU implementer"),
            "parts": parts.into_iter().collect::<Vec<_>>(),
            "logical": super::logical_cpus(),
            "physical": (!cores.is_empty()).then_some(cores.len()),
            "clusters": clusters
                .into_iter()
                .rev()
                .map(|(mhz, cpus)| json!({"max_mhz": mhz, "cpus": cpus}))
                .collect::<Vec<_>>(),
            "caches_cpu0": caches,
        })
    }

    pub fn memory() -> Value {
        let swap_total = meminfo("SwapTotal");
        let swap_free = meminfo("SwapFree");
        json!({
            "total_bytes": meminfo("MemTotal"),
            "available_bytes": meminfo("MemAvailable"),
            "swap_total_bytes": swap_total,
            "swap_used_bytes": swap_total.zip(swap_free).map(|(t, f)| t.saturating_sub(f)),
        })
    }

    pub fn gpu() -> Value {
        let mut cards = Vec::new();
        if let Ok(dir) = fs::read_dir("/sys/class/drm") {
            let mut names: Vec<String> = dir
                .filter_map(Result::ok)
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| n.starts_with("card") && !n.contains('-'))
                .collect();
            names.sort();
            for name in names {
                let base = format!("/sys/class/drm/{name}/device");
                let driver = fs::read_link(format!("{base}/driver"))
                    .ok()
                    .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()));
                cards.push(json!({
                    "vendor": read(&format!("{base}/vendor")),
                    "device": read(&format!("{base}/device")),
                    "driver": driver,
                    "vram_bytes": read(&format!("{base}/mem_info_vram_total"))
                        .and_then(|v| v.parse::<u64>().ok()),
                }));
            }
        }
        let nvidia = super::run(
            "nvidia-smi",
            &[
                "--query-gpu=name,driver_version,memory.total,compute_cap",
                "--format=csv,noheader",
            ],
        )
        .map(|s| {
            s.lines()
                .map(str::trim)
                .map(String::from)
                .collect::<Vec<_>>()
        });
        json!({
            "cards": cards,
            "nvidia": nvidia,
            "android_gpu": getprop("ro.hardware.egl").or_else(|| getprop("ro.hardware.vulkan")),
        })
    }

    pub fn power() -> Value {
        let mut source = None;
        let mut battery = None;
        if let Ok(dir) = fs::read_dir("/sys/class/power_supply") {
            for e in dir.filter_map(Result::ok) {
                let base = e.path();
                let get = |f: &str| {
                    fs::read_to_string(base.join(f))
                        .ok()
                        .map(|s| s.trim().to_string())
                };
                match get("type").as_deref() {
                    Some("Mains") | Some("USB") if get("online").as_deref() == Some("1") => {
                        source = Some("ac");
                    }
                    Some("Battery") => {
                        battery = get("capacity").and_then(|c| c.parse::<u32>().ok());
                        if get("status").as_deref() == Some("Discharging") {
                            source = Some("battery");
                        }
                    }
                    _ => {}
                }
            }
        }
        json!({
            "source": source,
            "battery_pct": battery,
            "governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        })
    }

    pub fn host_model() -> Option<String> {
        if let (Some(m), Some(model)) = (
            getprop("ro.product.manufacturer"),
            getprop("ro.product.model"),
        ) {
            return Some(format!("{m} {model}"));
        }
        let vendor = read("/sys/class/dmi/id/sys_vendor");
        let product = read("/sys/class/dmi/id/product_name");
        match (vendor, product) {
            (Some(v), Some(p)) => Some(format!("{v} {p}")),
            (None, Some(p)) => Some(p),
            _ => read("/proc/device-tree/model").map(|m| m.trim_end_matches('\0').to_string()),
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "android")))]
mod platform {
    use serde_json::{Value, json};

    pub fn os() -> Value {
        json!({"name": std::env::consts::OS})
    }
    pub fn cpu() -> Value {
        json!({
            "brand": std::env::var("PROCESSOR_IDENTIFIER").ok(),
            "logical": super::logical_cpus(),
        })
    }
    pub fn memory() -> Value {
        json!({})
    }
    pub fn gpu() -> Value {
        json!({})
    }
    pub fn power() -> Value {
        json!({})
    }
    pub fn host_model() -> Option<String> {
        None
    }
}

fn os() -> Value {
    let mut v = platform::os();
    v["arch"] = json!(std::env::consts::ARCH);
    v
}

fn cpu() -> Value {
    let mut v = platform::cpu();
    v["features"] = json!(cpu_features());
    v
}

fn memory() -> Value {
    platform::memory()
}

fn gpu() -> Value {
    platform::gpu()
}

fn power() -> Value {
    platform::power()
}

fn host_model() -> Option<String> {
    platform::host_model()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redaction_reaches_keys_values_and_nested_strings() {
        let private = vec![
            ("/data/alice".to_string(), "~"),
            ("alice-mbp".to_string(), "<host>"),
        ];
        let mut v = json!({
            "dir": "/data/alice/.cache/qwen4-35b",
            "nested": [{"/data/alice/x": "seen on alice-mbp"}],
            "n": 3,
        });
        redact(&mut v, &private);
        assert_eq!(v["dir"], "~/.cache/qwen4-35b");
        assert_eq!(v["nested"][0]["~/x"], "seen on <host>");
        assert_eq!(v["n"], 3);
    }

    #[test]
    fn facts_never_carry_the_host_name() {
        let private = private_strings();
        let mut f = facts();
        let raw = f.to_string();
        redact(&mut f, &private);
        for (needle, _) in private.iter().filter(|(_, s)| *s == "<host>") {
            assert!(
                !f.to_string().contains(needle.as_str()),
                "{needle} in {raw}"
            );
        }
        assert!(f["cpu"]["features"].is_array());
        assert!(f["os"]["arch"].is_string());
    }

    #[test]
    fn build_names_the_profile_and_features() {
        let b = build(&["mock"]);
        assert_eq!(b["version"], env!("CARGO_PKG_VERSION"));
        assert!(matches!(b["profile"].as_str(), Some("debug" | "release")));
        assert_eq!(b["backends"][0], "mock");
    }
}
