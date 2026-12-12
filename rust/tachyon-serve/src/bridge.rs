//! `tachyon-cli mcp`: an MCP stdio transport that forwards to the running
//! server's streamable HTTP endpoint, so stdio-only clients reach the same
//! engine without loading a second model.
//!
//! Each JSON-RPC line from stdin becomes one POST; JSON or SSE answers are
//! written back as lines. Session id and negotiated protocol version are
//! carried as the HTTP transport requires.

use std::sync::Arc;

use axum::http::{HeaderValue, Method, Uri};
use http_body_util::{BodyExt, Full};
use hyper::Request;
use hyper_util::rt::TokioIo;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpStream;
use tokio::sync::{RwLock, mpsc};

#[derive(Default)]
struct Session {
    id: Option<String>,
    protocol: Option<String>,
}

struct Target {
    host: String,
    port: u16,
    authority: String,
    path: String,
    token: Option<String>,
}

/// Run until stdin closes.
pub async fn stdio_bridge(url: &str, token: Option<String>) -> std::io::Result<()> {
    let uri: Uri = url
        .parse()
        .map_err(|e| std::io::Error::other(format!("invalid url {url}: {e}")))?;
    if uri.scheme_str() != Some("http") {
        return Err(std::io::Error::other(
            "the bridge speaks plain http to a local server",
        ));
    }
    let authority = uri
        .authority()
        .ok_or_else(|| std::io::Error::other("url lacks a host"))?;
    let target = Arc::new(Target {
        host: authority.host().trim_matches(['[', ']']).to_string(),
        port: authority.port_u16().unwrap_or(80),
        authority: authority.to_string(),
        path: uri
            .path_and_query()
            .map_or("/mcp", |p| p.as_str())
            .to_string(),
        token,
    });
    let session = Arc::new(RwLock::new(Session::default()));
    let (tx, mut rx) = mpsc::channel::<String>(64);

    let writer = tokio::spawn(async move {
        let mut out = tokio::io::stdout();
        while let Some(line) = rx.recv().await {
            if out.write_all(line.as_bytes()).await.is_err()
                || out.write_all(b"\n").await.is_err()
                || out.flush().await.is_err()
            {
                break;
            }
        }
    });

    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let mut tasks = Vec::new();
    while let Some(line) = lines.next_line().await? {
        if line.trim().is_empty() {
            continue;
        }
        let message: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                let _ = tx
                    .send(json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": format!("parse error: {e}")}}).to_string())
                    .await;
                continue;
            }
        };
        let initialize = message.get("method").and_then(Value::as_str) == Some("initialize");
        let task = {
            let (target, session, tx) = (target.clone(), session.clone(), tx.clone());
            async move {
                if let Err(e) = forward(&target, &session, &tx, &line, initialize).await
                    && let Some(id) = message
                        .get("id")
                        .filter(|_| message.get("method").is_some())
                {
                    let _ = tx
                        .send(json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32000, "message": e}}).to_string())
                        .await;
                }
            }
        };
        // The handshake must settle the session before anything else is sent.
        if initialize {
            task.await;
        } else {
            tasks.push(tokio::spawn(task));
        }
    }
    for task in tasks {
        let _ = task.await;
    }
    drop(tx);
    let _ = writer.await;
    Ok(())
}

async fn forward(
    target: &Target,
    session: &RwLock<Session>,
    tx: &mpsc::Sender<String>,
    body: &str,
    initialize: bool,
) -> Result<(), String> {
    let mut req = Request::builder()
        .method(Method::POST)
        .uri(&target.path)
        .header("host", &target.authority)
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream");
    {
        let s = session.read().await;
        if let Some(id) = &s.id {
            req = req.header("mcp-session-id", id);
        }
        if let Some(v) = &s.protocol {
            req = req.header("mcp-protocol-version", v);
        }
    }
    if let Some(token) = &target.token {
        req = req.header(
            "authorization",
            HeaderValue::from_str(&format!("Bearer {token}")).map_err(|e| e.to_string())?,
        );
    }
    let req = req
        .body(Full::new(axum::body::Bytes::from(body.to_string())))
        .map_err(|e| e.to_string())?;

    let stream = TcpStream::connect((target.host.as_str(), target.port))
        .await
        .map_err(|e| format!("connect {}: {e}", target.authority))?;
    let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
        .await
        .map_err(|e| e.to_string())?;
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let response = sender.send_request(req).await.map_err(|e| e.to_string())?;
    let status = response.status();
    if let Some(id) = response
        .headers()
        .get("mcp-session-id")
        .and_then(|v| v.to_str().ok())
    {
        session.write().await.id = Some(id.to_string());
    }
    let sse = response
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("text/event-stream"));
    let mut body = response.into_body();

    if !status.is_success() {
        let bytes = body.collect().await.map_err(|e| e.to_string())?.to_bytes();
        return Err(format!(
            "HTTP {status}: {}",
            String::from_utf8_lossy(&bytes).trim()
        ));
    }
    if status.as_u16() == 202 {
        return Ok(());
    }

    let emit = async |payload: &str| {
        if initialize
            && let Ok(v) = serde_json::from_str::<Value>(payload)
            && let Some(p) = v.pointer("/result/protocolVersion").and_then(Value::as_str)
        {
            session.write().await.protocol = Some(p.to_string());
        }
        let _ = tx.send(payload.to_string()).await;
    };

    if !sse {
        let bytes = body.collect().await.map_err(|e| e.to_string())?.to_bytes();
        let text = String::from_utf8_lossy(&bytes);
        if !text.trim().is_empty() {
            emit(text.trim()).await;
        }
        return Ok(());
    }

    let mut buf = String::new();
    while let Some(frame) = body.frame().await {
        let frame = frame.map_err(|e| e.to_string())?;
        let Ok(data) = frame.into_data() else {
            continue;
        };
        buf.push_str(&String::from_utf8_lossy(&data).replace("\r\n", "\n"));
        while let Some(end) = buf.find("\n\n") {
            let event: String = buf.drain(..end + 2).collect();
            let payload: Vec<&str> = event
                .lines()
                .filter_map(|l| l.strip_prefix("data:"))
                .map(|l| l.strip_prefix(' ').unwrap_or(l))
                .collect();
            let payload = payload.join("\n");
            if !payload.trim().is_empty() {
                emit(&payload).await;
            }
        }
    }
    Ok(())
}
