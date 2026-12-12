//! The human side of a report: a Markdown summary to paste into the issue,
//! and a link that opens the device-report issue form with the short fields
//! filled in.

use serde_json::Value;

/// New-issue page of the public repository; `device-report.yml` is the form.
pub const ISSUES_NEW: &str = "https://github.com/getjump/tachyon/issues/new";
const TEMPLATE: &str = "device-report.yml";
/// Links longer than this are refused by GitHub (414); the summary is left
/// out of the link above it and pasted by hand.
const MAX_URL: usize = 7000;

const THERMAL: [&str; 5] = ["nominal", "moderate", "heavy", "trapping", "sleeping"];

fn s(v: &Value) -> Option<&str> {
    v.as_str().filter(|s| !s.is_empty())
}

fn gb(bytes: &Value) -> Option<String> {
    bytes
        .as_f64()
        .map(|b| format!("{:.1} GB", b / 1_073_741_824.0))
}

fn num(v: &Value, digits: usize) -> String {
    v.as_f64()
        .map_or_else(|| "-".to_string(), |x| format!("{x:.digits$}"))
}

/// One line naming the machine: chip, model, cores, GPU, memory.
pub fn device_line(r: &Value) -> String {
    let d = &r["device"];
    let mut parts: Vec<String> = Vec::new();
    match (
        s(&d["cpu"]["brand"]).or_else(|| s(&d["cpu"]["soc"])),
        s(&d["host_model"]),
    ) {
        (Some(brand), Some(model)) => parts.push(format!("{brand} ({model})")),
        (Some(one), None) | (None, Some(one)) => parts.push(one.to_string()),
        (None, None) => {}
    }
    let clusters: Vec<String> = d["cpu"]["clusters"]
        .as_array()
        .map(|c| {
            c.iter()
                .filter_map(|c| {
                    let n = c["cores"]
                        .as_u64()
                        .or_else(|| c["cpus"].as_array().map(|a| a.len() as u64))?;
                    let name = s(&c["name"])
                        .map(|n| n.chars().next().unwrap_or('?').to_string())
                        .or_else(|| c["max_mhz"].as_u64().map(|m| format!("@{m}MHz")))
                        .unwrap_or_default();
                    Some(format!("{n}{name}"))
                })
                .collect()
        })
        .unwrap_or_default();
    let logical = d["cpu"]["logical"].as_u64();
    match (clusters.len() > 1, logical) {
        (true, _) => parts.push(format!("CPU {}", clusters.join("+"))),
        (false, Some(n)) => parts.push(format!("{n} threads")),
        _ => {}
    }
    if let Some(cores) = d["gpu"]["cores"].as_u64() {
        parts.push(format!("{cores}-core GPU"));
    }
    if let Some(nv) = d["gpu"]["nvidia"]
        .as_array()
        .and_then(|a| a.first())
        .and_then(Value::as_str)
    {
        parts.push(nv.split(',').next().unwrap_or(nv).trim().to_string());
    }
    if let Some(mem) = gb(&d["memory"]["total_bytes"]) {
        parts.push(mem);
    }
    if parts.is_empty() {
        "unknown device".into()
    } else {
        parts.join(", ")
    }
}

fn os_line(r: &Value) -> String {
    let os = &r["device"]["os"];
    let mut out = s(&os["name"]).unwrap_or("unknown OS").to_string();
    if let Some(v) = s(&os["version"]) {
        out.push(' ');
        out.push_str(v);
    }
    if let Some(a) = s(&os["arch"]) {
        out.push_str(&format!(" ({a})"));
    }
    out
}

fn backend_line(r: &Value) -> String {
    let rep = r;
    let mut out = s(&rep["settings"]["backend"]).unwrap_or("?").to_string();
    let rt = &rep["runtime"]["after"]["graph"];
    if let Some(p) = s(&rt["portable_backend"]).filter(|p| *p != out) {
        out = format!("{out} ({p})");
    }
    if let Some(fused) = rt["fused"].as_bool() {
        out.push_str(if fused { ", fused" } else { ", op-by-op" });
    }
    if let Some(dev) = s(&rep["device"]["mlx"]["device"]) {
        out.push_str(&format!(", {dev}"));
    }
    out
}

fn model_line(r: &Value) -> String {
    let m = &r["model"];
    let mut out = s(&m["dir_name"])
        .or_else(|| s(&m["id"]))
        .unwrap_or("?")
        .to_string();
    if let Some(q) = s(&m["quant"]) {
        out.push_str(&format!(", {q}"));
    }
    if let Some(b) = gb(&m["weight_bytes"]) {
        out.push_str(&format!(", {b} weights"));
    }
    out
}

/// The Markdown body for the issue.
pub fn markdown(r: &Value) -> String {
    let mut md = String::new();
    let b = &r["build"];
    md.push_str("### tachyon device report\n\n");
    md.push_str("| | |\n|---|---|\n");
    md.push_str(&format!("| device | {} |\n", device_line(r)));
    md.push_str(&format!("| os | {} |\n", os_line(r)));
    md.push_str(&format!("| backend | {} |\n", backend_line(r)));
    md.push_str(&format!("| model | {} |\n", model_line(r)));
    md.push_str(&format!(
        "| build | tachyon {} {} ({}), {} |\n",
        s(&b["version"]).unwrap_or("?"),
        s(&b["git_rev"]).unwrap_or(""),
        s(&b["target"]).unwrap_or("?"),
        s(&b["profile"]).unwrap_or("?"),
    ));
    let p = &r["device"]["power"];
    let sys = &r["system"]["measured"];
    let thermal = sys["max_thermal"]
        .as_u64()
        .map(|t| THERMAL.get(t as usize).copied().unwrap_or("?").to_string());
    md.push_str(&format!(
        "| conditions | power {}{}, thermal max {}, model load {} s, preset {} |\n",
        s(&p["source"]).unwrap_or("?"),
        match s(&p["power_mode"]) {
            Some(mode) if mode != "automatic" => format!(" ({mode} power mode)"),
            _ => String::new(),
        },
        thermal.as_deref().unwrap_or("n/a"),
        num(&r["load"]["seconds"], 1),
        s(&r["settings"]["preset"]).unwrap_or("?"),
    ));
    md.push('\n');
    md.push_str(
        "| scenario | prompt tok | TTFT ms | prefill tok/s | decode tok/s | spread | same text |\n\
         |---|---|---|---|---|---|---|\n",
    );
    for a in r["aggregates"].as_array().into_iter().flatten() {
        md.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} |\n",
            s(&a["scenario"]).unwrap_or("?"),
            num(&a["prompt_tokens"], 0),
            num(&a["ttft_ms"], 0),
            num(&a["prefill_tok_s"], 1),
            num(&a["decode_tok_s"], 2),
            a["decode_spread_pct"]
                .as_f64()
                .map_or("-".into(), |v| format!("{v:.1}%")),
            match a["deterministic"].as_bool() {
                Some(true) => "yes",
                Some(false) => "NO",
                None => "-",
            },
        ));
    }
    md.push('\n');
    let mut tail = Vec::new();
    if let Some(f) = gb(&sys["peak_footprint_bytes"]) {
        tail.push(format!("peak footprint {f}"));
    }
    if let Some(f) = gb(&sys["peak_rss_bytes"]) {
        tail.push(format!("peak resident {f}"));
    }
    if let Some(g) = sys["mean_gpu_pct"].as_f64() {
        tail.push(format!("GPU busy {g:.0}%"));
    }
    if let Some(c) = sys["mean_cpu_pct"].as_f64() {
        tail.push(format!("CPU {c:.0}% of a core"));
    }
    if let Some(t) = sys["max_temp_c"].as_f64() {
        tail.push(format!("max {t:.0} C"));
    }
    if let (Some(lo), Some(hi)) = (sys["min_cpu_mhz"].as_f64(), sys["max_cpu_mhz"].as_f64()) {
        tail.push(format!("CPU clock {lo:.0}-{hi:.0} MHz"));
    }
    if let Some(sw) = sys["swapouts"].as_u64() {
        tail.push(format!("swapouts {sw}"));
    }
    if let Some(prof) = r["profile"]["decode_parts"].as_array() {
        tail.push(format!("op profile: {} rows", prof.len()));
    }
    if !tail.is_empty() {
        md.push_str(&tail.join(", "));
        md.push_str("\n\n");
    }
    if let Some(w) = r["warnings"].as_array().filter(|w| !w.is_empty()) {
        md.push_str("Warnings:\n");
        for w in w.iter().filter_map(Value::as_str) {
            md.push_str(&format!("- {w}\n"));
        }
        md.push('\n');
    }
    md.push_str(&format!(
        "schema {}, workload {}. The attached JSON opens in ui.perfetto.dev.\n",
        r["schema"],
        s(&r["workload"]).unwrap_or("?")
    ));
    md
}

/// Percent-encoding for a query value.
pub fn urlencode(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 3);
    for b in text.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// The issue-form link with title, device and backend filled in, and the
/// summary too when the link stays under GitHub's limit.
pub fn issue_url(r: &Value, summary: &str) -> String {
    let device = device_line(r);
    let backend = backend_line(r);
    let title = format!(
        "Device report: {} / {}",
        s(&r["device"]["cpu"]["brand"])
            .or_else(|| s(&r["device"]["host_model"]))
            .unwrap_or("unknown"),
        s(&r["settings"]["backend"]).unwrap_or("?")
    );
    let base = format!(
        "{ISSUES_NEW}?template={TEMPLATE}&title={}&device={}&backend={}&os={}&model={}",
        urlencode(&title),
        urlencode(&device),
        urlencode(&backend),
        urlencode(&os_line(r)),
        urlencode(&model_line(r)),
    );
    let with_summary = format!("{base}&summary={}", urlencode(summary));
    if with_summary.len() <= MAX_URL {
        with_summary
    } else {
        base
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample() -> Value {
        json!({
            "schema": 1,
            "workload": "v1",
            "settings": {"backend": "mlx", "preset": "standard"},
            "build": {"version": "0.0.1", "git_rev": "abc", "target": "aarch64-apple-darwin", "profile": "release"},
            "device": {
                "cpu": {"brand": "Apple M4 Max", "logical": 16, "clusters": [
                    {"name": "Performance", "cores": 12}, {"name": "Efficiency", "cores": 4}]},
                "gpu": {"cores": 40},
                "memory": {"total_bytes": 137438953472u64},
                "os": {"name": "macOS", "version": "26.1", "arch": "aarch64"},
                "host_model": "Mac16,6",
                "power": {"source": "ac", "power_mode": "automatic"},
                "mlx": {"device": "applegpu_g16s"},
            },
            "model": {"dir_name": "qwen4-35b", "quant": "4-bit g64", "weight_bytes": 34521726976u64},
            "load": {"seconds": 9.6},
            "runtime": {"after": {"graph": {"fused": true}}},
            "aggregates": [{"scenario": "prefill 512", "prompt_tokens": 515, "ttft_ms": 600.4,
                "prefill_tok_s": 857.7, "decode_tok_s": 95.123, "decode_spread_pct": 1.24, "deterministic": true}],
            "system": {"measured": {"peak_footprint_bytes": 33285996544u64, "mean_gpu_pct": 87.2, "max_thermal": 0, "swapouts": 0}},
            "warnings": ["debug build: timings are not representative"],
        })
    }

    #[test]
    fn the_summary_names_the_machine_and_the_numbers() {
        let md = markdown(&sample());
        assert!(
            md.contains("Apple M4 Max (Mac16,6), CPU 12P+4E, 40-core GPU, 128.0 GB"),
            "{md}"
        );
        assert!(
            md.contains("| prefill 512 | 515 | 600 | 857.7 | 95.12 | 1.2% | yes |"),
            "{md}"
        );
        assert!(md.contains("mlx, fused, applegpu_g16s"), "{md}");
        assert!(md.contains("thermal max nominal"), "{md}");
        assert!(md.contains("- debug build"), "{md}");
    }

    #[test]
    fn the_link_fills_the_form_and_stays_short() {
        let r = sample();
        let url = issue_url(&r, &markdown(&r));
        assert!(url.starts_with(ISSUES_NEW));
        assert!(url.contains("template=device-report.yml"));
        assert!(url.contains("&summary="));
        assert!(!url.contains(' '));
        let long = "x".repeat(MAX_URL);
        let url = issue_url(&r, &long);
        assert!(!url.contains("&summary="));
        assert!(url.len() <= MAX_URL);
    }

    #[test]
    fn urlencode_escapes_reserved_bytes() {
        assert_eq!(urlencode("a b&c=d/\u{e9}"), "a%20b%26c%3Dd%2F%C3%A9");
    }
}
