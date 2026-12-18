//! `tachyon-cli run` end to end on the mock backend: a local directory
//! loads, the chat streams answers to piped lines and `/exit` leaves; a
//! missing local directory is refused before any load.

use std::io::Write;
use std::process::{Command, Stdio};

fn run_chat(args: &[&str], input: &str) -> std::process::Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_tachyon-cli"))
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn tachyon-cli");
    child
        .stdin
        .as_mut()
        .expect("stdin")
        .write_all(input.as_bytes())
        .expect("write stdin");
    child.wait_with_output().expect("tachyon-cli run")
}

#[test]
fn run_mock_chat_echoes_and_exits() {
    let dir = std::env::temp_dir().join(format!("tachyon-run-it-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let out = run_chat(
        &["run", dir.to_str().unwrap(), "--backend", "mock"],
        "hello tachyon\n/exit\n",
    );
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("> "), "{stdout}");
    assert!(stdout.contains("hello tachyon"), "{stdout}");
}

#[test]
fn run_missing_local_dir_is_refused() {
    let out = run_chat(
        &[
            "run",
            "/definitely/not/a/checkpoint-dir",
            "--backend",
            "mock",
        ],
        "",
    );
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("no such directory"), "{stderr}");
}

#[test]
fn run_help_prints_usage() {
    let out = run_chat(&["run", "--help"], "");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("tachyon-cli run"), "{stdout}");
}

#[test]
fn run_bogus_backend_is_refused_before_any_pull() {
    let out = run_chat(&["run", "owner/repo", "--backend", "bogus"], "");
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("unknown backend"), "{stderr}");
}

#[test]
fn run_server_only_flag_is_refused_before_any_pull() {
    let out = run_chat(&["run", "owner/repo", "--addr", "127.0.0.1:9000"], "");
    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("pass --serve"), "{stderr}");
}

#[test]
fn run_serve_flag_errors_are_refused_before_any_pull() {
    for (args, needle) in [
        (
            vec!["run", "owner/repo", "--serve", "--reasoning", "bogus"],
            "--reasoning must be inline, field or hidden",
        ),
        (
            vec!["run", "owner/repo", "--serve", "--max-queue", "0"],
            "--max-queue needs a positive integer",
        ),
        (
            vec!["run", "owner/repo", "--serve", "--addr", "0.0.0.0:19555"],
            "pass --api-token (or set TACHYON_API_TOKEN)",
        ),
    ] {
        let out = run_chat(&args, "");
        assert_eq!(out.status.code(), Some(2), "args {args:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(needle), "args {args:?}: {stderr}");
    }
}
