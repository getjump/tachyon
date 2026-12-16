//! `tachyon-cli doctor`: the machine checks that decide whether `serve` can
//! run here, one line each with a fix. It reads the probe `report` uses
//! (`device::facts`) and loads no model, so it costs about a second.

use std::path::Path;

use serde_json::{Map, Value, json};

use crate::report::device;

/// Version of the `--json` object.
const SCHEMA: u32 = 1;
/// Free memory below this is a warning; it is advisory, because a running
/// `serve` holds its weights and lowers the figure itself.
const MEMORY_WARN: u64 = 8_000_000_000;
/// Resident bytes of the Qwen4-35B-A3B 4-bit checkpoint, the figure `plan`
/// computes for it (28.48 GB). Used only when the checkpoint cannot be planned
/// (not downloaded, or a build without MLX); it must not exceed what `plan`
/// reports, or doctor warns on a machine where `serve` fits.
const FALLBACK_RESIDENT: u64 = 28_500_000_000;
/// Default of `TACHYON_PREFIX_DISK_RESERVE_GB`: snapshots stop while less than
/// this many GB would remain free on their volume.
const PREFIX_RESERVE_GB: f64 = 8.0;
/// A volume with less than this cannot hold a snapshot or a report.
const DISK_FAIL: u64 = 1_000_000_000;
/// Swap use above this is a warning: decode reads pages back from disk.
const SWAP_WARN: u64 = 1_000_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Level {
    Ok,
    /// Not checked on this OS: no probe exists, so no fix can either.
    Skip,
    Warn,
    Fail,
}

impl Level {
    fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Skip => "skip",
            Self::Warn => "warn",
            Self::Fail => "fail",
        }
    }

    fn rank(self) -> u8 {
        match self {
            Self::Ok | Self::Skip => 0,
            Self::Warn => 1,
            Self::Fail => 2,
        }
    }
}

#[derive(Debug)]
struct Check {
    name: &'static str,
    level: Level,
    detail: String,
    /// What to change; absent when the check passes.
    fix: Option<&'static str>,
}

impl Check {
    fn new(
        name: &'static str,
        level: Level,
        detail: impl Into<String>,
        fix: Option<&'static str>,
    ) -> Self {
        Self {
            name,
            level,
            detail: detail.into(),
            fix,
        }
    }

    /// One terminal line: level, name, detail, and the fix when there is one.
    fn line(&self) -> String {
        let mut line = format!(
            "{:<4} {:<8} {}",
            self.level.as_str(),
            self.name,
            self.detail
        );
        if let Some(fix) = self.fix {
            line.push_str(&format!(" (fix: {fix})"));
        }
        line
    }

    fn json(&self) -> Value {
        let mut out = Map::new();
        out.insert("name".into(), json!(self.name));
        out.insert("status".into(), json!(self.level.as_str()));
        out.insert("detail".into(), json!(self.detail));
        if let Some(fix) = self.fix {
            out.insert("fix".into(), json!(fix));
        }
        Value::Object(out)
    }
}

/// The worst level of `checks`.
fn status(checks: &[Check]) -> Level {
    checks
        .iter()
        .map(|c| c.level)
        .filter(|l| *l != Level::Skip)
        .max_by_key(|l| l.rank())
        .unwrap_or(Level::Ok)
}

fn report(checks: &[Check]) -> Value {
    json!({
        "schema": SCHEMA,
        "status": status(checks).as_str(),
        "checks": checks.iter().map(Check::json).collect::<Vec<_>>(),
    })
}

const USAGE: &str = "usage: tachyon-cli doctor [--json] [--model DIR]";

pub fn run() {
    let mut json_out = false;
    // Same default as `serve --model`, so the disk check reads the volume
    // `serve` would load from.
    let mut model_dir = crate::model_dir();
    let mut args = std::env::args().skip(2);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--json" => json_out = true,
            "--model" => match args.next() {
                Some(dir) => model_dir = dir.into(),
                None => {
                    eprintln!("tachyon doctor: --model needs a directory");
                    eprintln!("{USAGE}");
                    std::process::exit(2);
                }
            },
            "--help" | "-h" => {
                println!("{USAGE}");
                return;
            }
            other => {
                eprintln!("tachyon doctor: unknown argument {other:?}");
                eprintln!("{USAGE}");
                std::process::exit(2);
            }
        }
    }
    let checks = checks(&model_dir);
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report(&checks)).expect("doctor report serializes")
        );
    } else {
        for check in &checks {
            println!("{}", check.line());
        }
        let count = |level| checks.iter().filter(|c| c.level == level).count();
        println!(
            "tachyon doctor: {} ok, {} warn, {} fail, {} not checked",
            count(Level::Ok),
            count(Level::Warn),
            count(Level::Fail),
            count(Level::Skip)
        );
    }
    if status(&checks) == Level::Fail {
        std::process::exit(1);
    }
}

fn checks(model_dir: &Path) -> Vec<Check> {
    let facts = device::facts();
    let arch = facts["os"]["arch"]
        .as_str()
        .unwrap_or(std::env::consts::ARCH);
    let features: Vec<String> = facts["cpu"]["features"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let mut out = vec![
        os_check(&facts),
        chip_check(&facts),
        memory_check(
            facts["memory"]["total_bytes"].as_u64(),
            facts["memory"]["available_bytes"].as_u64(),
            checkpoint_resident(model_dir),
        ),
        swap_check(
            facts["memory"]["swap_total_bytes"].as_u64(),
            facts["memory"]["swap_used_bytes"].as_u64(),
        ),
        disk_check(model_dir, &device::private_strings()),
        prefix_check(&device::private_strings()),
        portable_check(arch, &features, &portable_sets()),
    ];
    out.extend(mlx_checks());
    out
}

fn os_check(facts: &Value) -> Check {
    let field = |key: &str| facts["os"][key].as_str().unwrap_or_default();
    let (name, version, arch) = (field("name"), field("version"), field("arch"));
    let parts: Vec<&str> = [name, version, arch]
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect();
    if name.is_empty() {
        Check::new(
            "os",
            Level::Warn,
            "the OS name is not reported by this platform",
            Some("attach `tachyon-cli doctor --json` to a bug report"),
        )
    } else {
        Check::new("os", Level::Ok, parts.join(" "), None)
    }
}

fn chip_check(facts: &Value) -> Check {
    let brand = facts["cpu"]["brand"].as_str().filter(|b| !b.is_empty());
    let logical = facts["cpu"]["logical"].as_u64();
    let detail = match (brand, logical) {
        (Some(brand), Some(n)) => format!("{brand}, {n} logical cores"),
        (Some(brand), None) => brand.to_string(),
        (None, Some(n)) => format!("{n} logical cores"),
        (None, None) => "the CPU is not reported on this platform".to_string(),
    };
    Check::new("chip", Level::Ok, detail, None)
}

/// What a missing reading means: a warning where the platform has a probe
/// that failed, "not checked" where it has none.
fn unreported(has_probe: bool, name: &'static str, detail: &str, fix: &'static str) -> Check {
    if has_probe {
        Check::new(name, Level::Warn, detail, Some(fix))
    } else {
        Check::new(name, Level::Skip, format!("not checked: {detail}"), None)
    }
}

const MEMORY_PROBE: bool = cfg!(any(
    target_os = "macos",
    target_os = "linux",
    target_os = "android"
));

/// What `serve` would keep resident for the checkpoint in `dir`, from the same
/// plan `tachyon-cli plan` prints; the named fallback when it cannot be made.
fn checkpoint_resident(dir: &Path) -> (u64, bool) {
    match crate::plan::resolve(dir) {
        Ok(plan) => (plan.total as u64, true),
        Err(_) => (FALLBACK_RESIDENT, false),
    }
}

fn memory_check(total: Option<u64>, free: Option<u64>, resident: (u64, bool)) -> Check {
    let (Some(total), Some(free)) = (total, free) else {
        return unreported(
            MEMORY_PROBE,
            "memory",
            "total and free memory are not reported on this OS",
            "check free memory with the system tools before loading a model",
        );
    };
    let detail = format!("{} free of {}", gb(free), gb(total));
    let (resident, planned) = resident;
    if total < resident + crate::plan::SYSTEM_RESERVE as u64 {
        let source = if planned { "plan" } else { "35B checkpoint" };
        Check::new(
            "memory",
            Level::Warn,
            format!("{detail}; the {source} needs {} resident", gb(resident)),
            Some(
                "set TACHYON_MEM_BUDGET to keep cold experts on disk (`tachyon-cli plan` shows the numbers); portable runs read the checkpoint from disk",
            ),
        )
    } else if free < MEMORY_WARN {
        // Advisory only: `free` is a point reading, and a running `serve` holds
        // its weights, so it is low by design while one is up.
        Check::new(
            "memory",
            Level::Warn,
            format!("{detail} (advisory: a running serve holds its weights)"),
            Some("close other apps before loading; ignore this while serve is running"),
        )
    } else {
        Check::new("memory", Level::Ok, detail, None)
    }
}

fn swap_check(total: Option<u64>, used: Option<u64>) -> Check {
    let (Some(total), Some(used)) = (total, used) else {
        return unreported(
            MEMORY_PROBE,
            "swap",
            "swap use is not reported on this OS",
            "check the system's swap before loading a model",
        );
    };
    let detail = format!("{} used of {}", gb(used), gb(total));
    if used > SWAP_WARN {
        Check::new(
            "swap",
            Level::Warn,
            detail,
            Some("stop other memory-heavy apps; swapped pages slow every decode step"),
        )
    } else {
        Check::new("swap", Level::Ok, detail, None)
    }
}

fn disk_check(dir: &Path, private: &[(String, &'static str)]) -> Check {
    let shown = device::redact_str(&dir.display().to_string(), private);
    let free = device::disk_free(dir);
    disk_check_bytes(
        free.map(|(free, _)| free),
        free.map(|(_, total)| total),
        &shown,
    )
}

/// Disk space the checkpoint directory's volume reports; its own check so the
/// thresholds can be read without a real volume. The prefix-snapshot reserve
/// belongs to another volume and is checked by [`prefix_check`].
fn disk_check_bytes(free: Option<u64>, total: Option<u64>, shown: &str) -> Check {
    let (Some(free), Some(total)) = (free, total) else {
        return unreported(
            cfg!(unix),
            "disk",
            &format!("free space of {shown} is not reported on this OS"),
            "keep the checkpoint's volume free by hand",
        );
    };
    let detail = format!("{} free of {} in {shown}", gb(free), gb(total));
    if free < DISK_FAIL {
        Check::new(
            "disk",
            Level::Fail,
            detail,
            Some("free space before the checkpoint, prefix snapshots or a report is written"),
        )
    } else {
        Check::new("disk", Level::Ok, detail, None)
    }
}

/// Where the engine writes prefix snapshots: the same resolution as
/// `prefix_store` (`TACHYON_PREFIX_DISK_DIR`, else `~/.cache/tachyon/prefix`).
fn prefix_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("TACHYON_PREFIX_DISK_DIR")
        .filter(|v| !v.is_empty())
        .map(Into::into)
        .or_else(|| {
            std::env::var_os("HOME")
                .map(|h| std::path::PathBuf::from(h).join(".cache/tachyon/prefix"))
        })
}

/// `TACHYON_PREFIX_DISK_RESERVE_GB` in bytes, parsed like the engine does.
fn prefix_reserve() -> u64 {
    let gb = std::env::var("TACHYON_PREFIX_DISK_RESERVE_GB")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(PREFIX_RESERVE_GB)
        .max(0.0);
    (gb * 1e9) as u64
}

fn prefix_check(private: &[(String, &'static str)]) -> Check {
    if std::env::var("TACHYON_PREFIX_DISK").is_ok_and(|v| v == "0") {
        return Check::new(
            "prefix",
            Level::Ok,
            "on-disk prefix snapshots are off (TACHYON_PREFIX_DISK=0)",
            None,
        );
    }
    let Some(dir) = prefix_dir() else {
        return Check::new(
            "prefix",
            Level::Skip,
            "not checked: no snapshot directory (HOME is unset)",
            None,
        );
    };
    let shown = device::redact_str(&dir.display().to_string(), private);
    prefix_check_bytes(
        device::disk_free(&dir).map(|(free, _)| free),
        prefix_reserve(),
        &shown,
    )
}

/// The snapshot volume against the reserve below which the engine stops
/// writing snapshots; its own function so the threshold is testable.
fn prefix_check_bytes(free: Option<u64>, reserve: u64, shown: &str) -> Check {
    let Some(free) = free else {
        return unreported(
            cfg!(unix),
            "prefix",
            &format!("free space of {shown} is not reported on this OS"),
            "keep the snapshot volume free by hand",
        );
    };
    let detail = format!("{} free in {shown}", gb(free));
    if free < reserve {
        Check::new(
            "prefix",
            Level::Warn,
            detail,
            Some(
                "snapshots pause below TACHYON_PREFIX_DISK_RESERVE_GB (default 8) free; free space, point TACHYON_PREFIX_DISK_DIR at a roomier volume or set TACHYON_PREFIX_DISK=0",
            ),
        )
    } else {
        Check::new("prefix", Level::Ok, detail, None)
    }
}

fn portable_sets() -> Vec<&'static str> {
    #[cfg(feature = "portable")]
    {
        tachyon_portable::available()
    }
    #[cfg(not(feature = "portable"))]
    {
        Vec::new()
    }
}

fn portable_check(arch: &str, features: &[String], sets: &[&str]) -> Check {
    if sets.is_empty() {
        return Check::new(
            "portable",
            Level::Warn,
            "the portable backend is not in this build",
            Some("rebuild with --features portable, or use the MLX build on Apple Silicon"),
        );
    }
    let has = |name: &str| features.iter().any(|f| f.as_str() == name);
    if arch == "aarch64" {
        if sets.contains(&"neon-i8") {
            let detail = if has("i8mm") {
                "neon-i8 (dotprod, i8mm)"
            } else {
                "neon-i8 (dotprod)"
            };
            Check::new("portable", Level::Ok, detail, None)
        } else {
            Check::new(
                "portable",
                Level::Warn,
                "no dotprod: the portable backend runs its reference kernels",
                Some("none: it still runs, slower; an Apple Silicon MLX build is the fast path"),
            )
        }
    } else if arch == "x86_64" {
        Check::new(
            "portable",
            Level::Ok,
            "x86_64: the portable backend runs its reference kernels",
            None,
        )
    } else {
        Check::new(
            "portable",
            Level::Ok,
            format!("{arch}: the portable backend runs its reference kernels"),
            None,
        )
    }
}

#[cfg(feature = "mlx")]
fn mlx_checks() -> [Check; 2] {
    // No quantized matmul here: `report`'s probe measures one, doctor only
    // needs the linked version and the device.
    let version = tachyon_mlx::mlx_version();
    let backend = tachyon_mlx::compute_backend();
    let arch = tachyon_mlx::gpu_architecture();
    let mlx = if version.is_empty() {
        Check::new(
            "mlx",
            Level::Fail,
            "MLX is linked but reports no version",
            Some("reinstall the release bundle, or rebuild with --features mlx"),
        )
    } else if backend == "metal" {
        let detail = if arch.is_empty() {
            format!("MLX {version} on Metal")
        } else {
            format!("MLX {version} on Metal ({arch})")
        };
        Check::new("mlx", Level::Ok, detail, None)
    } else {
        Check::new(
            "mlx",
            Level::Warn,
            format!("MLX {version} runs on the CPU backend"),
            Some("Metal needs an Apple Silicon Mac and the release bundle's lib/"),
        )
    };
    let metal = if tachyon_mlx::metal_available() {
        let detail = if arch.is_empty() {
            "Metal device available".to_string()
        } else {
            format!("Metal device available ({arch})")
        };
        Check::new("metal", Level::Ok, detail, None)
    } else {
        Check::new(
            "metal",
            Level::Fail,
            "no Metal device, so MLX runs on the CPU",
            Some(
                "an Apple Silicon Mac; install the release bundle with lib/ or rebuild with --features mlx",
            ),
        )
    };
    [mlx, metal]
}

#[cfg(not(feature = "mlx"))]
fn mlx_checks() -> [Check; 2] {
    if std::env::consts::OS == "macos" {
        [
            Check::new(
                "mlx",
                Level::Warn,
                "MLX is not in this build",
                Some("rebuild with --features mlx (the default on Apple Silicon)"),
            ),
            Check::new(
                "metal",
                Level::Warn,
                "not checked: this build has no MLX",
                Some("rebuild with --features mlx"),
            ),
        ]
    } else {
        [
            Check::new(
                "mlx",
                Level::Ok,
                "not available on this OS; the portable backend runs",
                None,
            ),
            Check::new("metal", Level::Ok, "not available on this OS", None),
        ]
    }
}

/// Decimal GB, the unit `plan` and the memory knobs use.
fn gb(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    /// The fallback figure, as `memory_check` receives it without a plan.
    const FALLBACK: (u64, bool) = (FALLBACK_RESIDENT, false);

    #[test]
    fn memory_is_advisory_and_a_32_gb_mac_fits_the_planned_checkpoint() {
        let check = |total, free| memory_check(total, free, FALLBACK);
        assert_eq!(check(Some(48 * GIB), Some(20 * GIB)).level, Level::Ok);
        // 32 GiB total, as `plan` accepts (28.48 GB resident): no warning.
        assert_eq!(check(Some(32 * GIB), Some(20 * GIB)).level, Level::Ok);
        // Low free memory never fails: a running serve causes it.
        let low = check(Some(48 * GIB), Some(GIB / 2));
        assert_eq!(low.level, Level::Warn);
        assert!(low.detail.contains("advisory"));
        assert_eq!(check(Some(48 * GIB), Some(4 * GIB)).level, Level::Warn);
        // 12 GiB free on a 16 GiB machine: enough now, but the checkpoint reads from disk.
        assert_eq!(check(Some(16 * GIB), Some(12 * GIB)).level, Level::Warn);
        // Without a memory probe the check is skipped, not warned; Windows has none.
        assert_eq!(
            check(None, None).level,
            if MEMORY_PROBE {
                Level::Warn
            } else {
                Level::Skip
            }
        );
    }

    #[test]
    fn the_planned_figure_replaces_the_fallback() {
        // A 20 GB plan fits a 24 GiB Mac that the 28.5 GB fallback would warn on.
        let planned = (20_000_000_000, true);
        let fits = memory_check(Some(24 * GIB), Some(20 * GIB), planned);
        assert_eq!(fits.level, Level::Ok);
        let over = memory_check(Some(16 * GIB), Some(12 * GIB), planned);
        assert_eq!(over.level, Level::Warn);
        assert!(
            over.detail.contains("plan needs 20.0 GB"),
            "{}",
            over.detail
        );
    }

    #[test]
    fn a_missing_reading_is_a_warning_only_where_a_probe_exists() {
        let probed = unreported(true, "swap", "no reading", "look");
        assert_eq!(probed.level, Level::Warn);
        assert_eq!(probed.fix, Some("look"));
        let none = unreported(false, "swap", "no reading", "look");
        assert_eq!(none.level, Level::Skip);
        assert!(none.fix.is_none());
        assert!(none.detail.starts_with("not checked"));
        // A skipped check never raises the overall status.
        assert_eq!(status(&[none]), Level::Ok);
    }

    #[test]
    fn swap_over_one_gib_is_a_warning() {
        assert_eq!(swap_check(Some(4 * GIB), Some(GIB / 2)).level, Level::Ok);
        assert_eq!(swap_check(Some(4 * GIB), Some(2 * GIB)).level, Level::Warn);
        assert!(swap_check(Some(4 * GIB), Some(2 * GIB)).fix.is_some());
    }

    #[test]
    fn disk_fails_under_one_gib_and_has_no_snapshot_warning() {
        let dir = "~/.cache/qwen4-35b";
        let fail = disk_check_bytes(Some(GIB / 2), Some(1000 * GIB), dir);
        assert_eq!(fail.level, Level::Fail);
        assert!(fail.detail.contains(dir));
        assert!(fail.fix.is_some());
        // The snapshot reserve is the prefix volume's, not the checkpoint's.
        assert_eq!(
            disk_check_bytes(Some(3 * GIB), Some(1000 * GIB), dir).level,
            Level::Ok
        );
        assert_eq!(
            disk_check_bytes(Some(50 * GIB), Some(1000 * GIB), dir).level,
            Level::Ok
        );
        assert_eq!(
            disk_check_bytes(None, None, dir).level,
            if cfg!(unix) { Level::Warn } else { Level::Skip }
        );
    }

    #[test]
    fn prefix_warns_below_the_reserve_it_is_given() {
        let dir = "~/.cache/tachyon/prefix";
        let eight = 8_000_000_000;
        let low = prefix_check_bytes(Some(5 * GIB), eight, dir);
        assert_eq!(low.level, Level::Warn);
        assert!(low.fix.is_some_and(|f| f.contains("RESERVE_GB")));
        assert_eq!(
            prefix_check_bytes(Some(5 * GIB), 1_000_000_000, dir).level,
            Level::Ok
        );
        assert_eq!(
            prefix_check_bytes(Some(50 * GIB), eight, dir).level,
            Level::Ok
        );
    }

    #[test]
    fn portable_marks_dotprod_kernels_ok_and_their_absence_a_warning() {
        let neon = vec!["neon".to_string()];
        let dotprod = vec!["neon".to_string(), "dotprod".to_string()];
        assert_eq!(
            portable_check("aarch64", &neon, &["cpu"]).level,
            Level::Warn
        );
        assert_eq!(
            portable_check("aarch64", &dotprod, &["cpu", "neon-i8"]).level,
            Level::Ok
        );
        assert_eq!(portable_check("x86_64", &[], &["cpu"]).level, Level::Ok);
        assert_eq!(portable_check("aarch64", &dotprod, &[]).level, Level::Warn);
    }

    #[test]
    fn a_line_carries_the_level_name_detail_and_fix() {
        let warn = Check::new("swap", Level::Warn, "2.0 GiB used", Some("close apps"));
        assert_eq!(warn.line(), "warn swap     2.0 GiB used (fix: close apps)");
        let ok = Check::new("os", Level::Ok, "macOS 26.1 (aarch64)", None);
        assert_eq!(ok.line(), "ok   os       macOS 26.1 (aarch64)");
    }

    #[test]
    fn json_status_is_the_worst_check_and_only_keeps_a_fix() {
        let ok = Check::new("os", Level::Ok, "macOS", None);
        let warn = Check::new("swap", Level::Warn, "2.0 GiB used", Some("close apps"));
        let fail = Check::new("disk", Level::Fail, "0.5 GiB free", Some("free space"));
        let v = report(&[ok, warn, fail]);
        assert_eq!(v["schema"].as_u64(), Some(u64::from(SCHEMA)));
        assert_eq!(v["status"], "fail");
        assert_eq!(v["checks"][1]["status"], "warn");
        assert_eq!(v["checks"][2]["fix"], "free space");
        assert!(v["checks"][0].get("fix").is_none());
    }
}
