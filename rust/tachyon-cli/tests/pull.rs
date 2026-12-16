#![cfg(feature = "portable")]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const MODEL: &[u8] = b"tachyon resume test payload\n";
const MODEL_SHA: &str = "f3024cc8529794c3b45ded6af4ae7e7ab960581731d3aa9e57aa88155583218c";
const CONFIG: &[u8] = br#"{"architectures":["Qwen4MoeForConditionalGeneration"]}"#;
const CONFIG_OID: &str = "87a8733347687806f67fa28ac635eaa36213af3b";

type Response = (u16, Vec<(String, String)>, Vec<u8>);
type Handler = dyn Fn(&str, &[(String, String)]) -> Response + Send + Sync;

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn temp_dir(tag: &str) -> TempDir {
    let dir = std::env::temp_dir().join(format!(
        "tachyon-pull-{tag}-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    TempDir(dir)
}

struct Server {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    log: Arc<Mutex<Vec<String>>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        let _ = TcpStream::connect(self.addr);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Server {
    fn start(
        handler: impl Fn(&str, &[(String, String)]) -> Response + Send + Sync + 'static,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let log = Arc::new(Mutex::new(Vec::new()));
        let handler: Arc<Handler> = Arc::new(handler);
        let handle = {
            let stop = stop.clone();
            let log = log.clone();
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let Ok(mut stream) = stream else { continue };
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let Some((target, headers)) = read_request(&mut stream) else {
                        continue;
                    };
                    log.lock().unwrap().push(target.clone());
                    let (status, extra, body) = handler(&target, &headers);
                    let reason = match status {
                        200 => "OK",
                        206 => "Partial Content",
                        401 => "Unauthorized",
                        404 => "Not Found",
                        _ => "Status",
                    };
                    let mut head = format!(
                        "HTTP/1.1 {status} {reason}\r\nContent-Length: {}\r\nConnection: close\r\n",
                        body.len()
                    );
                    for (k, v) in extra {
                        head.push_str(&format!("{k}: {v}\r\n"));
                    }
                    head.push_str("\r\n");
                    let _ = stream.write_all(head.as_bytes());
                    let _ = stream.write_all(&body);
                    let _ = stream.flush();
                }
            })
        };
        Self {
            addr,
            stop,
            log,
            handle: Some(handle),
        }
    }

    fn url(&self) -> String {
        format!("http://{}", self.addr)
    }
}

fn read_request(stream: &mut TcpStream) -> Option<(String, Vec<(String, String)>)> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 1024];
    loop {
        let n = stream.read(&mut chunk).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
    }
    let text = String::from_utf8_lossy(&buf);
    let mut lines = text.split("\r\n");
    let mut parts = lines.next()?.split_whitespace();
    let method = parts.next()?;
    let path = parts.next()?;
    let headers = lines
        .take_while(|l| !l.is_empty())
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    Some((format!("{method} {path}"), headers))
}

#[cfg(unix)]
fn symlink_file(src: &std::path::Path, dst: &std::path::Path) -> std::io::Result<()> {
    std::os::unix::fs::symlink(src, dst)
}

#[cfg(windows)]
fn symlink_file(src: &std::path::Path, dst: &std::path::Path) -> std::io::Result<()> {
    std::os::windows::fs::symlink_file(src, dst)
}

#[cfg(unix)]
fn symlink_dir(src: &std::path::Path, dst: &std::path::Path) -> std::io::Result<()> {
    std::os::unix::fs::symlink(src, dst)
}

#[cfg(windows)]
fn symlink_dir(src: &std::path::Path, dst: &std::path::Path) -> std::io::Result<()> {
    std::os::windows::fs::symlink_dir(src, dst)
}

fn header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v.as_str())
}

fn authorized(headers: &[(String, String)], token: &str) -> bool {
    header(headers, "authorization") == Some(&format!("Bearer {token}"))
}

fn pull(
    dir: &std::path::Path,
    endpoint: &str,
    args: &[&str],
    token: Option<&str>,
) -> std::process::Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_tachyon-cli"));
    cmd.args(args)
        .env("TACHYON_QWEN4_DIR", dir)
        .env("HF_ENDPOINT", endpoint)
        .env_remove("HF_TOKEN");
    if let Some(token) = token {
        cmd.env("HF_TOKEN", token);
    }
    cmd.output().unwrap()
}

#[test]
fn pull_refuses_unsupported_architecture_before_weights() {
    let dir = temp_dir("unsupported");
    let config = br#"{"architectures":["LlamaForCausalLM"]}"#;
    let config = config.to_vec();
    let server = Server::start(move |target, _| {
        if target.ends_with("/resolve/main/config.json") {
            (200, Vec::new(), config.clone())
        } else {
            (404, Vec::new(), b"not found".to_vec())
        }
    });
    let out = pull(&dir.0, &server.url(), &["pull", "org/bad"], None);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{stderr}");
    assert!(stderr.contains("LlamaForCausalLM"), "{stderr}");
    let log = server.log.lock().unwrap().clone();
    assert_eq!(log.len(), 1, "{log:?}");
    assert!(log[0].ends_with("/resolve/main/config.json"), "{log:?}");
    assert!(!dir.0.join(".tachyon-download.json").exists());
    assert!(!dir.0.join("config.json").exists());
}

#[test]
fn pull_resumes_verifies_and_sends_hf_token() {
    let dir = temp_dir("resume");
    let token = "hf_secret_token_value";
    let config = br#"{"architectures":["Qwen4MoeForConditionalGeneration"]}"#.to_vec();
    let model = MODEL.to_vec();
    let tree = serde_json::json!([
        {"type": "file", "path": "config.json", "size": config.len(), "oid": CONFIG_OID},
        {"type": "file", "path": "model.safetensors", "size": model.len(),
         "lfs": {"oid": MODEL_SHA, "size": model.len()}},
    ]);
    let tree_body = serde_json::to_vec(&tree).unwrap();
    let ranges = Arc::new(Mutex::new(Vec::new()));
    let ranges_for_server = ranges.clone();
    let config_for_server = config.clone();
    let model_for_server = model.clone();
    let server = Server::start(move |target, headers| {
        if !authorized(headers, token) {
            return (401, Vec::new(), b"unauthorized".to_vec());
        }
        if target.ends_with("/resolve/main/config.json") {
            return (200, Vec::new(), config_for_server.clone());
        }
        if target.contains("/api/models/org/good/tree/main") {
            return (200, Vec::new(), tree_body.clone());
        }
        if target.ends_with("/resolve/main/model.safetensors") {
            if let Some(range) = header(headers, "range") {
                let start: usize = range
                    .trim_start_matches("bytes=")
                    .trim_end_matches('-')
                    .parse()
                    .unwrap();
                ranges_for_server.lock().unwrap().push(start);
                let body = model_for_server[start..].to_vec();
                return (
                    206,
                    vec![(
                        "Content-Range".into(),
                        format!("bytes {start}-{len}/{len}", len = model_for_server.len()),
                    )],
                    body,
                );
            }
            return (200, Vec::new(), model_for_server.clone());
        }
        (404, Vec::new(), b"not found".to_vec())
    });
    // A previous pull stopped after the first 10 bytes; its manifest marks
    // the directory as managed and incomplete.
    let manifest = serde_json::json!({
        "repo": "org/good",
        "revision": "main",
        "complete": false,
        "files": {},
    });
    std::fs::write(
        dir.0.join(".tachyon-download.json"),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    std::fs::write(dir.0.join("model.safetensors.part"), &MODEL[..10]).unwrap();
    let out = pull(
        &dir.0,
        &server.url(),
        &["pull", "org/good:main"],
        Some(token),
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stdout: {stdout}\nstderr: {stderr}");
    assert!(stdout.contains("pulled org/good"), "{stdout}");
    assert!(
        !stdout.contains(token) && !stderr.contains(token),
        "{stdout}\n{stderr}"
    );
    assert_eq!(
        std::fs::read(dir.0.join("model.safetensors")).unwrap(),
        MODEL
    );
    assert_eq!(std::fs::read(dir.0.join("config.json")).unwrap(), config);
    assert!(!dir.0.join("model.safetensors.part").exists());
    assert_eq!(*ranges.lock().unwrap(), [10]);
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.0.join(".tachyon-download.json")).unwrap())
            .unwrap();
    assert_eq!(manifest["complete"], true);
    assert!(manifest["files"]["model.safetensors"].is_object());
    assert!(manifest["files"]["config.json"].is_object());
}

#[test]
fn pull_rejects_a_checksum_mismatch() {
    let dir = temp_dir("checksum");
    let config = br#"{"architectures":["Qwen4MoeForConditionalGeneration"]}"#.to_vec();
    let tree = serde_json::json!([
        {"type": "file", "path": "model.safetensors", "size": MODEL.len(),
         "lfs": {"oid": MODEL_SHA, "size": MODEL.len()}},
    ]);
    let tree_body = serde_json::to_vec(&tree).unwrap();
    let config_for_server = config.clone();
    let server = Server::start(move |target, _| {
        if target.ends_with("/resolve/main/config.json") {
            return (200, Vec::new(), config_for_server.clone());
        }
        if target.contains("/api/models/org/good/tree/main") {
            return (200, Vec::new(), tree_body.clone());
        }
        if target.ends_with("/resolve/main/model.safetensors") {
            return (200, Vec::new(), vec![b'x'; MODEL.len()]);
        }
        (404, Vec::new(), b"not found".to_vec())
    });
    let out = pull(&dir.0, &server.url(), &["pull", "org/good"], None);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(stderr.contains("checksum mismatch"), "{stderr}");
    assert!(!dir.0.join("model.safetensors").exists());
}

#[test]
fn pull_refuses_an_unmanaged_directory() {
    let dir = temp_dir("unmanaged");
    let old_model = b"old model bytes";
    std::fs::write(dir.0.join("config.json"), CONFIG).unwrap();
    std::fs::write(dir.0.join("model.safetensors"), old_model).unwrap();
    let tree = serde_json::to_vec(&serde_json::json!([
        {"type": "file", "path": "config.json", "size": CONFIG.len(), "oid": CONFIG_OID},
        {"type": "file", "path": "model.safetensors", "size": old_model.len(),
         "lfs": {"oid": MODEL_SHA, "size": old_model.len()}},
    ]))
    .unwrap();
    let config = CONFIG.to_vec();
    let server = Server::start(move |target, _| {
        if target.ends_with("/resolve/main/config.json") {
            return (200, Vec::new(), config.clone());
        }
        if target.contains("/api/models/org/one/tree/main") {
            return (200, Vec::new(), tree.clone());
        }
        (404, Vec::new(), b"not found".to_vec())
    });
    let out = pull(&dir.0, &server.url(), &["pull", "org/one"], None);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(
        stderr.contains("not empty") && stderr.contains("manifest"),
        "{stderr}"
    );
    assert_eq!(std::fs::read(dir.0.join("config.json")).unwrap(), CONFIG);
    assert_eq!(
        std::fs::read(dir.0.join("model.safetensors")).unwrap(),
        old_model
    );
    assert!(!dir.0.join(".tachyon-download.json").exists());
    let log = server.log.lock().unwrap().clone();
    assert!(
        !log.iter()
            .any(|l| l.contains("/resolve/main/model.safetensors")),
        "{log:?}"
    );
}

#[test]
fn pull_updates_changed_files_and_removes_stale_ones_on_revision_change() {
    let dir = temp_dir("revision");
    let v1 = br#"{"architectures":["Qwen4MoeForConditionalGeneration"],"v":1}"#.to_vec();
    let v2 = br#"{"architectures":["Qwen4MoeForConditionalGeneration"],"v":2}"#.to_vec();
    let old = b"old!".to_vec();
    let tree_v1 = serde_json::to_vec(&serde_json::json!([
        {"type": "file", "path": "config.json", "size": v1.len(),
         "oid": "66bdd401dd080cdb9bd5f3b776ea14e36604b05e"},
        {"type": "file", "path": "model.safetensors", "size": MODEL.len(),
         "lfs": {"oid": MODEL_SHA, "size": MODEL.len()}},
        {"type": "file", "path": "old.safetensors", "size": old.len(),
         "oid": "cd24905630f816d4e508e02afcc54b39f6b38386"},
    ]))
    .unwrap();
    let tree_v2 = serde_json::to_vec(&serde_json::json!([
        {"type": "file", "path": "config.json", "size": v2.len(),
         "oid": "6b9b107e34cd35ad13e94e3ad68bac101d995caf"},
        {"type": "file", "path": "model.safetensors", "size": MODEL.len(),
         "lfs": {"oid": MODEL_SHA, "size": MODEL.len()}},
    ]))
    .unwrap();
    let v1_for_server = v1.clone();
    let v2_for_server = v2.clone();
    let old_for_server = old.clone();
    let server = Server::start(move |target, _| {
        if target.ends_with("/resolve/main/config.json") {
            return (200, Vec::new(), v1_for_server.clone());
        }
        if target.ends_with("/resolve/v2/config.json") {
            return (200, Vec::new(), v2_for_server.clone());
        }
        if target.contains("/api/models/org/one/tree/main") {
            return (200, Vec::new(), tree_v1.clone());
        }
        if target.contains("/api/models/org/one/tree/v2") {
            return (200, Vec::new(), tree_v2.clone());
        }
        if target.ends_with("/resolve/main/model.safetensors")
            || target.ends_with("/resolve/v2/model.safetensors")
        {
            return (200, Vec::new(), MODEL.to_vec());
        }
        if target.ends_with("/resolve/main/old.safetensors") {
            return (200, Vec::new(), old_for_server.clone());
        }
        (404, Vec::new(), b"not found".to_vec())
    });
    let first = pull(&dir.0, &server.url(), &["pull", "org/one"], None);
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    assert_eq!(std::fs::read(dir.0.join("config.json")).unwrap(), v1);
    assert!(dir.0.join("old.safetensors").is_file());
    let second = pull(&dir.0, &server.url(), &["pull", "org/one:v2"], None);
    assert!(
        second.status.success(),
        "{}",
        String::from_utf8_lossy(&second.stderr)
    );
    assert_eq!(std::fs::read(dir.0.join("config.json")).unwrap(), v2);
    assert!(!dir.0.join("old.safetensors").exists());
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.0.join(".tachyon-download.json")).unwrap())
            .unwrap();
    assert_eq!(manifest["revision"], "v2");
    assert!(manifest["files"]["old.safetensors"].is_null());
    assert!(manifest["files"]["config.json"].is_object());
}

#[test]
fn pull_allows_harmless_files_and_adopts_matching_model_files() {
    let dir = temp_dir("adopt");
    std::fs::write(dir.0.join(".DS_Store"), b"finder").unwrap();
    std::fs::write(dir.0.join("config.json"), CONFIG).unwrap();
    std::fs::write(dir.0.join("model.safetensors"), MODEL).unwrap();
    let tree = serde_json::to_vec(&serde_json::json!([
        {"type": "file", "path": "config.json", "size": CONFIG.len(), "oid": CONFIG_OID},
        {"type": "file", "path": "model.safetensors", "size": MODEL.len(),
         "lfs": {"oid": MODEL_SHA, "size": MODEL.len()}},
    ]))
    .unwrap();
    let config = CONFIG.to_vec();
    let server = Server::start(move |target, _| {
        if target.ends_with("/resolve/main/config.json") {
            return (200, Vec::new(), config.clone());
        }
        if target.contains("/api/models/org/one/tree/main") {
            return (200, Vec::new(), tree.clone());
        }
        (404, Vec::new(), b"not found".to_vec())
    });
    let out = pull(&dir.0, &server.url(), &["pull", "org/one"], None);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(std::fs::read(dir.0.join("config.json")).unwrap(), CONFIG);
    assert_eq!(
        std::fs::read(dir.0.join("model.safetensors")).unwrap(),
        MODEL
    );
    assert_eq!(std::fs::read(dir.0.join(".DS_Store")).unwrap(), b"finder");
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.0.join(".tachyon-download.json")).unwrap())
            .unwrap();
    assert_eq!(manifest["complete"], true);
    assert!(manifest["files"]["config.json"].is_object());
    assert!(manifest["files"]["model.safetensors"].is_object());
    let log = server.log.lock().unwrap().clone();
    assert!(
        !log.iter()
            .any(|l| l.contains("/resolve/main/model.safetensors")),
        "{log:?}"
    );
}

#[test]
fn pull_refuses_for_space_without_touching_the_installed_model() {
    let dir = temp_dir("space");
    let v1 = br#"{"architectures":["Qwen4MoeForConditionalGeneration"],"v":1}"#.to_vec();
    let v2 = br#"{"architectures":["Qwen4MoeForConditionalGeneration"],"v":2}"#.to_vec();
    let old = b"old!".to_vec();
    let huge = 1u64 << 60;
    let tree_v1 = serde_json::to_vec(&serde_json::json!([
        {"type": "file", "path": "config.json", "size": v1.len(),
         "oid": "66bdd401dd080cdb9bd5f3b776ea14e36604b05e"},
        {"type": "file", "path": "model.safetensors", "size": MODEL.len(),
         "lfs": {"oid": MODEL_SHA, "size": MODEL.len()}},
        {"type": "file", "path": "old.safetensors", "size": old.len(),
         "oid": "cd24905630f816d4e508e02afcc54b39f6b38386"},
    ]))
    .unwrap();
    let tree_v2 = serde_json::to_vec(&serde_json::json!([
        {"type": "file", "path": "config.json", "size": v2.len(),
         "oid": "6b9b107e34cd35ad13e94e3ad68bac101d995caf"},
        {"type": "file", "path": "model.safetensors", "size": MODEL.len(),
         "lfs": {"oid": MODEL_SHA, "size": MODEL.len()}},
        {"type": "file", "path": "huge.bin", "size": huge},
    ]))
    .unwrap();
    let v1_for_server = v1.clone();
    let v2_for_server = v2.clone();
    let old_for_server = old.clone();
    let server = Server::start(move |target, _| {
        if target.ends_with("/resolve/main/config.json") {
            return (200, Vec::new(), v1_for_server.clone());
        }
        if target.ends_with("/resolve/v2/config.json") {
            return (200, Vec::new(), v2_for_server.clone());
        }
        if target.contains("/api/models/org/one/tree/main") {
            return (200, Vec::new(), tree_v1.clone());
        }
        if target.contains("/api/models/org/one/tree/v2") {
            return (200, Vec::new(), tree_v2.clone());
        }
        if target.ends_with("/resolve/main/model.safetensors")
            || target.ends_with("/resolve/v2/model.safetensors")
        {
            return (200, Vec::new(), MODEL.to_vec());
        }
        if target.ends_with("/resolve/main/old.safetensors") {
            return (200, Vec::new(), old_for_server.clone());
        }
        (404, Vec::new(), b"not found".to_vec())
    });
    let first = pull(&dir.0, &server.url(), &["pull", "org/one"], None);
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let manifest_path = dir.0.join(".tachyon-download.json");
    let manifest_before = std::fs::read(&manifest_path).unwrap();
    let second = pull(&dir.0, &server.url(), &["pull", "org/one:v2"], None);
    let stderr = String::from_utf8_lossy(&second.stderr);
    assert!(!second.status.success());
    assert!(
        stderr.contains("needs") && stderr.contains("free"),
        "{stderr}"
    );
    assert_eq!(std::fs::read(dir.0.join("config.json")).unwrap(), v1);
    assert_eq!(std::fs::read(dir.0.join("old.safetensors")).unwrap(), old);
    assert_eq!(
        std::fs::read(dir.0.join("model.safetensors")).unwrap(),
        MODEL
    );
    assert_eq!(std::fs::read(&manifest_path).unwrap(), manifest_before);
    assert!(!dir.0.join("huge.bin").exists());
    assert!(!dir.0.join("huge.bin.part").exists());
    let log = server.log.lock().unwrap().clone();
    assert!(
        !log.iter().any(|l| l.contains("/resolve/v2/huge.bin")),
        "{log:?}"
    );
}

#[test]
fn pull_adopts_matching_symlinked_model_files() {
    let base = temp_dir("symlink");
    let dest = base.0.join("snapshot");
    let blobs = base.0.join("blobs");
    std::fs::create_dir_all(&dest).unwrap();
    std::fs::create_dir_all(&blobs).unwrap();
    std::fs::write(blobs.join("config"), CONFIG).unwrap();
    std::fs::write(blobs.join("model"), MODEL).unwrap();
    symlink_file(&blobs.join("config"), &dest.join("config.json")).unwrap();
    symlink_file(&blobs.join("model"), &dest.join("model.safetensors")).unwrap();
    symlink_dir(&dest, &dest.join("loop")).unwrap();
    let tree = serde_json::to_vec(&serde_json::json!([
        {"type": "file", "path": "config.json", "size": CONFIG.len(), "oid": CONFIG_OID},
        {"type": "file", "path": "model.safetensors", "size": MODEL.len(),
         "lfs": {"oid": MODEL_SHA, "size": MODEL.len()}},
    ]))
    .unwrap();
    let config = CONFIG.to_vec();
    let server = Server::start(move |target, _| {
        if target.ends_with("/resolve/main/config.json") {
            return (200, Vec::new(), config.clone());
        }
        if target.contains("/api/models/org/one/tree/main") {
            return (200, Vec::new(), tree.clone());
        }
        (404, Vec::new(), b"not found".to_vec())
    });
    let out = pull(&dest, &server.url(), &["pull", "org/one"], None);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dest.join(".tachyon-download.json")).unwrap())
            .unwrap();
    assert_eq!(manifest["complete"], true);
    assert!(manifest["files"]["config.json"].is_object());
    assert!(manifest["files"]["model.safetensors"].is_object());
    assert!(
        std::fs::symlink_metadata(dest.join("model.safetensors"))
            .unwrap()
            .file_type()
            .is_symlink()
    );
    let log = server.log.lock().unwrap().clone();
    assert!(
        !log.iter()
            .any(|l| l.contains("/resolve/main/model.safetensors")),
        "{log:?}"
    );
}

#[test]
fn pull_removes_a_stale_symlink_to_the_same_blob() {
    let base = temp_dir("symlink-stale");
    let dest = base.0.join("snapshot");
    let blobs = base.0.join("blobs");
    std::fs::create_dir_all(&dest).unwrap();
    std::fs::create_dir_all(&blobs).unwrap();
    std::fs::write(blobs.join("config"), CONFIG).unwrap();
    std::fs::write(blobs.join("model"), MODEL).unwrap();
    symlink_file(&blobs.join("config"), &dest.join("config.json")).unwrap();
    symlink_file(&blobs.join("model"), &dest.join("model.safetensors")).unwrap();
    symlink_file(&blobs.join("model"), &dest.join("old.safetensors")).unwrap();
    let tree_v1 = serde_json::to_vec(&serde_json::json!([
        {"type": "file", "path": "config.json", "size": CONFIG.len(), "oid": CONFIG_OID},
        {"type": "file", "path": "model.safetensors", "size": MODEL.len(),
         "lfs": {"oid": MODEL_SHA, "size": MODEL.len()}},
        {"type": "file", "path": "old.safetensors", "size": MODEL.len(),
         "lfs": {"oid": MODEL_SHA, "size": MODEL.len()}},
    ]))
    .unwrap();
    let tree_v2 = serde_json::to_vec(&serde_json::json!([
        {"type": "file", "path": "config.json", "size": CONFIG.len(), "oid": CONFIG_OID},
        {"type": "file", "path": "model.safetensors", "size": MODEL.len(),
         "lfs": {"oid": MODEL_SHA, "size": MODEL.len()}},
    ]))
    .unwrap();
    let config = CONFIG.to_vec();
    let server = Server::start(move |target, _| {
        if target.ends_with("/resolve/main/config.json")
            || target.ends_with("/resolve/v2/config.json")
        {
            return (200, Vec::new(), config.clone());
        }
        if target.contains("/api/models/org/one/tree/main") {
            return (200, Vec::new(), tree_v1.clone());
        }
        if target.contains("/api/models/org/one/tree/v2") {
            return (200, Vec::new(), tree_v2.clone());
        }
        (404, Vec::new(), b"not found".to_vec())
    });
    let first = pull(&dest, &server.url(), &["pull", "org/one"], None);
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    assert!(dest.join("old.safetensors").exists());
    let second = pull(&dest, &server.url(), &["pull", "org/one:v2"], None);
    assert!(
        second.status.success(),
        "{}",
        String::from_utf8_lossy(&second.stderr)
    );
    assert!(!dest.join("old.safetensors").exists());
    assert!(dest.join("model.safetensors").exists());
    assert!(blobs.join("model").is_file());
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dest.join(".tachyon-download.json")).unwrap())
            .unwrap();
    assert!(manifest["files"]["model.safetensors"].is_object());
    assert!(manifest["files"]["old.safetensors"].is_null());
}

#[test]
fn pull_refuses_mismatched_symlinked_model_files() {
    let base = temp_dir("symlink-bad");
    let dest = base.0.join("snapshot");
    let blobs = base.0.join("blobs");
    std::fs::create_dir_all(&dest).unwrap();
    std::fs::create_dir_all(&blobs).unwrap();
    std::fs::write(blobs.join("config"), CONFIG).unwrap();
    let wrong = vec![b'x'; MODEL.len()];
    std::fs::write(blobs.join("model"), &wrong).unwrap();
    symlink_file(&blobs.join("config"), &dest.join("config.json")).unwrap();
    symlink_file(&blobs.join("model"), &dest.join("model.safetensors")).unwrap();
    let tree = serde_json::to_vec(&serde_json::json!([
        {"type": "file", "path": "config.json", "size": CONFIG.len(), "oid": CONFIG_OID},
        {"type": "file", "path": "model.safetensors", "size": MODEL.len(),
         "lfs": {"oid": MODEL_SHA, "size": MODEL.len()}},
    ]))
    .unwrap();
    let config = CONFIG.to_vec();
    let server = Server::start(move |target, _| {
        if target.ends_with("/resolve/main/config.json") {
            return (200, Vec::new(), config.clone());
        }
        if target.contains("/api/models/org/one/tree/main") {
            return (200, Vec::new(), tree.clone());
        }
        (404, Vec::new(), b"not found".to_vec())
    });
    let out = pull(&dest, &server.url(), &["pull", "org/one"], None);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(
        stderr.contains("not empty") && stderr.contains("manifest"),
        "{stderr}"
    );
    assert_eq!(std::fs::read(blobs.join("model")).unwrap(), wrong);
    assert!(!dest.join(".tachyon-download.json").exists());
}

#[test]
fn pull_keeps_case_renamed_file_on_case_insensitive_filesystems() {
    let dir = temp_dir("case");
    let v1 = br#"{"architectures":["Qwen4MoeForConditionalGeneration"],"v":1}"#.to_vec();
    let v2 = br#"{"architectures":["Qwen4MoeForConditionalGeneration"],"v":2}"#.to_vec();
    let tree_v1 = serde_json::to_vec(&serde_json::json!([
        {"type": "file", "path": "Config.json", "size": v1.len(),
         "oid": "66bdd401dd080cdb9bd5f3b776ea14e36604b05e"},
    ]))
    .unwrap();
    let tree_v2 = serde_json::to_vec(&serde_json::json!([
        {"type": "file", "path": "config.json", "size": v2.len(),
         "oid": "6b9b107e34cd35ad13e94e3ad68bac101d995caf"},
    ]))
    .unwrap();
    let v1_for_server = v1.clone();
    let v2_for_server = v2.clone();
    let server = Server::start(move |target, _| {
        if target.ends_with("/resolve/main/config.json")
            || target.ends_with("/resolve/main/Config.json")
        {
            return (200, Vec::new(), v1_for_server.clone());
        }
        if target.ends_with("/resolve/v2/config.json") {
            return (200, Vec::new(), v2_for_server.clone());
        }
        if target.contains("/api/models/org/one/tree/main") {
            return (200, Vec::new(), tree_v1.clone());
        }
        if target.contains("/api/models/org/one/tree/v2") {
            return (200, Vec::new(), tree_v2.clone());
        }
        (404, Vec::new(), b"not found".to_vec())
    });
    let first = pull(&dir.0, &server.url(), &["pull", "org/one"], None);
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    assert_eq!(std::fs::read(dir.0.join("Config.json")).unwrap(), v1);
    let second = pull(&dir.0, &server.url(), &["pull", "org/one:v2"], None);
    assert!(
        second.status.success(),
        "{}",
        String::from_utf8_lossy(&second.stderr)
    );
    assert_eq!(std::fs::read(dir.0.join("config.json")).unwrap(), v2);
    // On a case-insensitive filesystem the old name is the same directory
    // entry; on a case-sensitive one it must have been removed.
    if dir.0.join("Config.json").exists() {
        assert_eq!(std::fs::read(dir.0.join("Config.json")).unwrap(), v2);
    }
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.0.join(".tachyon-download.json")).unwrap())
            .unwrap();
    assert!(manifest["files"]["config.json"].is_object());
    assert!(manifest["files"]["Config.json"].is_null());
}
