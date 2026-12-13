//! MCP endpoint: transport, auth, tool visibility, engine control relay and
//! checkpoint introspection on a synthetic safetensors file.

use std::path::PathBuf;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tachyon_serve::weights::Weights;
use tachyon_serve::{AppState, McpConfig, MockBackend, ServerConfig};
use tower::ServiceExt;

fn app(mcp: McpConfig) -> Router {
    AppState::new(MockBackend::new())
        .with_config(ServerConfig {
            mcp,
            ..ServerConfig::default()
        })
        .router()
}

struct Reply {
    status: StatusCode,
    session: Option<String>,
    messages: Vec<Value>,
}

async fn rpc(app: &Router, session: Option<&str>, token: Option<&str>, body: Value) -> Reply {
    let mut req = Request::builder()
        .method("POST")
        .uri("/mcp")
        .header("host", "127.0.0.1:9000")
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream");
    if let Some(s) = session {
        req = req
            .header("mcp-session-id", s)
            .header("mcp-protocol-version", "2025-06-18");
    }
    if let Some(t) = token {
        req = req.header("authorization", format!("Bearer {t}"));
    }
    let resp = app
        .clone()
        .oneshot(req.body(Body::from(body.to_string())).unwrap())
        .await
        .unwrap();
    let status = resp.status();
    let session = resp
        .headers()
        .get("mcp-session-id")
        .and_then(|v| v.to_str().ok())
        .map(String::from);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let text = String::from_utf8_lossy(&bytes).to_string();
    let messages = if text.trim_start().starts_with('{') {
        vec![serde_json::from_str(&text).unwrap()]
    } else {
        text.split("\n\n")
            .filter_map(|event| {
                let data: Vec<&str> = event
                    .lines()
                    .filter_map(|l| l.strip_prefix("data:"))
                    .map(str::trim_start)
                    .collect();
                let data = data.join("\n");
                (!data.trim().is_empty()).then(|| serde_json::from_str(&data).unwrap())
            })
            .collect()
    };
    Reply {
        status,
        session,
        messages,
    }
}

/// initialize + initialized; returns the session id.
async fn open(app: &Router, token: Option<&str>) -> String {
    let init = rpc(
        app,
        None,
        token,
        json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "test", "version": "0"}}}),
    )
    .await;
    assert_eq!(init.status, StatusCode::OK);
    let result = &init.messages[0]["result"];
    assert_eq!(result["serverInfo"]["name"], "tachyon");
    assert!(result["capabilities"]["tools"].is_object());
    let session = init.session.expect("session id");
    let ack = rpc(
        app,
        Some(&session),
        token,
        json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
    )
    .await;
    assert_eq!(ack.status, StatusCode::ACCEPTED);
    session
}

async fn tool_names(app: &Router, session: &str) -> Vec<String> {
    let list = rpc(
        app,
        Some(session),
        None,
        json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
    )
    .await;
    list.messages[0]["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap().to_string())
        .collect()
}

async fn call(app: &Router, session: &str, name: &str, args: Value) -> Value {
    let reply = rpc(
        app,
        Some(session),
        None,
        json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": name, "arguments": args}}),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK);
    reply.messages[0]["result"].clone()
}

#[tokio::test]
async fn mcp_is_off_unless_enabled() {
    let reply = rpc(&app(McpConfig::default()), None, None, json!({})).await;
    assert_eq!(reply.status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn bearer_token_guards_the_endpoint() {
    let app = app(McpConfig {
        enabled: true,
        token: Some("s3cret".into()),
        ..McpConfig::default()
    });
    let init = json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}});
    assert_eq!(
        rpc(&app, None, None, init.clone()).await.status,
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        rpc(&app, None, Some("wrong"), init).await.status,
        StatusCode::UNAUTHORIZED
    );
    open(&app, Some("s3cret")).await;
}

#[tokio::test]
async fn the_api_token_guards_the_endpoint_without_its_own() {
    let app = AppState::new(MockBackend::new())
        .with_config(ServerConfig {
            mcp: McpConfig {
                enabled: true,
                ..McpConfig::default()
            },
            api_token: Some("api-s3cret".into()),
            ..ServerConfig::default()
        })
        .router();
    let init = json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}});
    assert_eq!(
        rpc(&app, None, None, init).await.status,
        StatusCode::UNAUTHORIZED
    );
    open(&app, Some("api-s3cret")).await;
}

#[tokio::test]
async fn its_own_token_wins_over_the_api_token() {
    let app = AppState::new(MockBackend::new())
        .with_config(ServerConfig {
            mcp: McpConfig {
                enabled: true,
                token: Some("mcp-s3cret".into()),
                ..McpConfig::default()
            },
            api_token: Some("api-s3cret".into()),
            ..ServerConfig::default()
        })
        .router();
    let init = json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}});
    assert_eq!(
        rpc(&app, None, Some("api-s3cret"), init).await.status,
        StatusCode::UNAUTHORIZED
    );
    open(&app, Some("mcp-s3cret")).await;
}

#[tokio::test]
async fn read_only_mode_hides_and_refuses_control_tools() {
    let app = app(McpConfig {
        enabled: true,
        ..McpConfig::default()
    });
    let session = open(&app, None).await;
    let names = tool_names(&app, &session).await;
    for read in [
        "runtime_stats",
        "probe",
        "traces",
        "tokenize",
        "generate",
        "list_weights",
        "tensor_stats",
        "tensor_slice",
    ] {
        assert!(
            names.iter().any(|n| n == read),
            "{read} missing from {names:?}"
        );
    }
    assert!(!names.iter().any(|n| n == "add_intervention"));

    let result = call(
        &app,
        &session,
        "add_intervention",
        json!({"point": "resid_post", "kind": "add", "vector": [1.0]}),
    )
    .await;
    assert_eq!(result["isError"], true);
    assert!(
        result["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("--mcp-control")
    );

    let stats = call(&app, &session, "runtime_stats", json!({})).await;
    assert_eq!(stats["isError"], false);
    assert_eq!(stats["structuredContent"]["backend"], "mock");
    assert_eq!(stats["structuredContent"]["op"], "runtime_stats");

    let generated = call(
        &app,
        &session,
        "generate",
        json!({"prompt": "Hello world", "top_logprobs": 2}),
    )
    .await;
    assert_eq!(generated["structuredContent"]["text"], "Hello world");
    assert_eq!(
        generated["structuredContent"]["tokens"]
            .as_array()
            .unwrap()
            .len(),
        2
    );

    let weights = call(&app, &session, "list_weights", json!({})).await;
    assert_eq!(weights["isError"], true);
    assert!(
        weights["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("no checkpoint")
    );
}

#[tokio::test]
async fn control_mode_relays_ops_to_the_engine() {
    let app = app(McpConfig {
        enabled: true,
        allow_control: true,
        ..McpConfig::default()
    });
    let session = open(&app, None).await;
    let names = tool_names(&app, &session).await;
    for control in [
        "set_sampling_defaults",
        "clear_prefix_cache",
        "toggle",
        "add_intervention",
        "clear_interventions",
    ] {
        assert!(names.iter().any(|n| n == control), "{control} missing");
    }
    let result = call(
        &app,
        &session,
        "toggle",
        json!({"name": "prefix_cache", "value": false}),
    )
    .await;
    assert_eq!(result["structuredContent"]["op"], "toggle");
    assert_eq!(result["structuredContent"]["args"]["value"], false);
}

fn safetensors(path: &PathBuf, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            name.to_string(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
        );
    }
    let header = Value::Object(header).to_string();
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}

fn checkpoint() -> PathBuf {
    // One directory per call: the tests run on parallel threads of one process,
    // and a shared file could be read while another test rewrites it.
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "tachyon-mcp-ckpt-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let pack = |q: [u32; 8]| {
        q.iter()
            .enumerate()
            .fold(0u32, |w, (i, v)| w | (v << (4 * i)))
    };
    let words: Vec<u8> = [
        pack([0, 1, 2, 3, 4, 5, 6, 7]),
        pack([15, 14, 13, 12, 11, 10, 9, 8]),
    ]
    .iter()
    .flat_map(|w| w.to_le_bytes())
    .collect();
    let f16 = |v: &[u16]| v.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<u8>>();
    safetensors(
        &dir.join("model.safetensors"),
        &[
            ("layer.proj.weight", "U32", vec![2, 1], words),
            (
                "layer.proj.scales",
                "F16",
                vec![2, 2],
                f16(&[0x3C00, 0x4000, 0x3800, 0x3800]),
            ),
            (
                "layer.proj.biases",
                "F16",
                vec![2, 2],
                f16(&[0x0000, 0xBC00, 0x0000, 0x0000]),
            ),
            (
                "norm.weight",
                "BF16",
                vec![3],
                f16(&[0x3F80, 0xC000, 0x3F00]),
            ),
        ],
    );
    std::fs::write(
        dir.join("config.json"),
        r#"{"quantization": {"group_size": 4, "bits": 4, "mode": "affine"}}"#,
    )
    .unwrap();
    dir
}

#[test]
fn weights_dequantize_affine_4bit_rows() {
    let w = Weights::open(checkpoint()).unwrap();
    let list = w.list(None, 0, 10, false);
    assert_eq!(list["matched"], 2, "{list}");
    let proj = &list["tensors"][0];
    assert_eq!(proj["name"], "layer.proj.weight");
    assert_eq!(proj["logical_shape"], json!([2, 8]));
    assert_eq!(proj["quant"]["bits"], 4);
    assert_eq!(w.list(None, 0, 10, true)["matched"], 4);

    let slice = w.slice("layer.proj.weight", 0, 2, 0, 8).unwrap();
    assert_eq!(
        slice["values"],
        json!([
            [0.0, 1.0, 2.0, 3.0, 7.0, 9.0, 11.0, 13.0],
            [7.5, 7.0, 6.5, 6.0, 5.5, 5.0, 4.5, 4.0]
        ])
    );
    let stats = w.stats("layer.proj.weight", 4, 1 << 20).unwrap();
    assert_eq!(stats["stats"]["count"], 16);
    assert_eq!(stats["stats"]["max"], 13.0);
    assert_eq!(stats["sampled"], false);
    assert_eq!(
        stats["histogram"]["bins"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .sum::<u64>(),
        16
    );

    let sampled = w.stats("layer.proj.weight", 4, 8).unwrap();
    assert_eq!(sampled["sampled"], true);
    assert_eq!(sampled["rows_read"], 1);

    let norm = w.slice("norm.weight", 0, 1, 0, 3).unwrap();
    assert_eq!(norm["values"], json!([[1.0, -2.0, 0.5]]));
    assert!(w.slice("norm.weight", 0, 1, 5, 1).is_err());
    assert!(
        w.stats("missing", 4, 16)
            .unwrap_err()
            .contains("list_weights")
    );
}

#[tokio::test]
async fn weight_tools_answer_over_mcp() {
    let app = app(McpConfig {
        enabled: true,
        model_dir: Some(checkpoint()),
        ..McpConfig::default()
    });
    let session = open(&app, None).await;
    let list = call(&app, &session, "list_weights", json!({"filter": "PROJ"})).await;
    assert_eq!(list["structuredContent"]["matched"], 1);
    let slice = call(
        &app,
        &session,
        "tensor_slice",
        json!({"name": "layer.proj.weight", "row": 1, "cols": 2}),
    )
    .await;
    assert_eq!(slice["structuredContent"]["values"], json!([[7.5, 7.0]]));
    let too_big = call(
        &app,
        &session,
        "tensor_slice",
        json!({"name": "layer.proj.weight", "rows": 2, "cols": 4096}),
    )
    .await;
    assert_eq!(too_big["isError"], false);
}

#[tokio::test]
async fn an_oversized_body_is_refused_before_the_mcp_service() {
    let app = AppState::new(MockBackend::new())
        .with_config(ServerConfig {
            max_body_bytes: 1024,
            mcp: McpConfig {
                enabled: true,
                ..McpConfig::default()
            },
            ..ServerConfig::default()
        })
        .router();
    let body = json!({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "t", "version": "0"},
            "pad": "x".repeat(4096),
        },
    })
    .to_string();
    let req = Request::builder()
        .method("POST")
        .uri("/mcp")
        .header("host", "127.0.0.1:9000")
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream")
        .header("content-length", body.len())
        .body(Body::from(body))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    let envelope: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(envelope["error"]["code"], "request_too_large");
}

#[tokio::test]
async fn mcp_hosts_are_accepted_through_the_api_guard() {
    let app = app(McpConfig {
        enabled: true,
        allowed_hosts: vec!["studio.example.net".into()],
        ..McpConfig::default()
    });
    let init = json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "0"}}});
    let mut req = Request::builder()
        .method("POST")
        .uri("/mcp")
        .header("host", "studio.example.net:9000")
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream")
        .body(Body::from(init.to_string()))
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    req = Request::builder()
        .method("POST")
        .uri("/mcp")
        .header("host", "other.example.net:9000")
        .header("content-type", "application/json")
        .body(Body::empty())
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);
}
