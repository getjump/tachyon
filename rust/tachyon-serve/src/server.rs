//! Axum wiring: state, routes, health/readiness, listener.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::Router;
use axum::body::Bytes;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::access::AccessConfig;
use crate::anthropic;
use crate::backend::{Backend, Health, Metrics};
use crate::chat;
use crate::completions;
use crate::error::ApiError;
use crate::ids::Ids;
use crate::responses;

/// One upstream provider for proxy fallback.
///
/// `base_url` is the origin (scheme + host + port). Incoming paths and query
/// strings are appended verbatim, so an OpenAI upstream is
/// `http://127.0.0.1:9000` and requests keep `/v1/chat/completions`.
#[derive(Clone, Debug)]
pub struct UpstreamConfig {
    pub name: String,
    pub base_url: String,
    /// Replaces inbound `authorization` / `x-api-key` when set.
    pub api_key: Option<String>,
    /// Model ids this provider advertises in `GET /v1/models`.
    pub models: Vec<String>,
}

impl UpstreamConfig {
    pub fn new(name: impl Into<String>, base_url: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            base_url: base_url.into(),
            api_key: None,
            models: Vec::new(),
        }
    }

    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    pub fn with_models(mut self, models: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.models = models.into_iter().map(Into::into).collect();
        self
    }
}

/// Where Chat Completions put the model's reasoning block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ReasoningOutput {
    /// In `content`, wrapped in the think tags (what in-band clients such as
    /// OMP's Qwen dialect parse).
    #[default]
    Inline,
    /// In `reasoning_content` (vLLM / DeepSeek convention); `content` holds
    /// only the answer.
    Field,
    /// Dropped; `content` holds only the answer.
    Hidden,
}

impl ReasoningOutput {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "inline" => Some(Self::Inline),
            "field" => Some(Self::Field),
            "hidden" => Some(Self::Hidden),
            _ => None,
        }
    }
}

/// MCP endpoint settings (`/mcp` on the same listener).
#[derive(Clone, Debug, Default)]
pub struct McpConfig {
    pub enabled: bool,
    /// Token `/mcp` requires, when set; unset, `/mcp` requires
    /// [`ServerConfig::api_token`] if that is set.
    pub token: Option<String>,
    /// Expose the mutating tools (sampling defaults, cache, steering).
    pub allow_control: bool,
    /// Checkpoint directory for weight introspection.
    pub model_dir: Option<std::path::PathBuf>,
    /// Extra `Host` values for `/mcp`, merged into
    /// [`AccessConfig::allowed_hosts`] so the API guard enforces one list.
    pub allowed_hosts: Vec<String>,
}

/// Adapter tuning. `created_at` is fixed in tests so goldens stay stable.
#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub created_at: Option<u64>,
    pub max_body_bytes: usize,
    pub default_max_tokens: usize,
    /// Upstream providers. Empty means unknown model ids stay 404s.
    pub upstreams: Vec<UpstreamConfig>,
    pub reasoning: ReasoningOutput,
    pub mcp: McpConfig,
    /// Token every request must carry, as `Authorization: Bearer` or
    /// `x-api-key`, when set. `/health` and `/ready` stay open.
    pub api_token: Option<String>,
    /// Largest `max_tokens` (or its per-protocol name) a request may ask for.
    pub max_tokens_limit: usize,
    /// `Host` / `Origin` guard ([`crate::access`]).
    pub access: AccessConfig,
}

/// Default ceiling on a request's `max_tokens`.
pub const DEFAULT_MAX_TOKENS_LIMIT: usize = 131_072;
/// Default request body limit.
pub const DEFAULT_MAX_BODY_BYTES: usize = 8 * 1024 * 1024;

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            created_at: None,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            default_max_tokens: 256,
            upstreams: Vec::new(),
            reasoning: ReasoningOutput::default(),
            mcp: McpConfig::default(),
            api_token: None,
            max_tokens_limit: DEFAULT_MAX_TOKENS_LIMIT,
            access: AccessConfig::default(),
        }
    }
}

/// Shared handler state. The backend is always a trait object, so the engine
/// can be swapped without touching the adapters.
#[derive(Clone)]
pub struct AppState {
    pub backend: Arc<dyn Backend>,
    pub ids: Arc<Ids>,
    pub config: ServerConfig,
    /// Timing and usage per client ([`crate::meter`]).
    pub meter: crate::meter::Meter,
}

impl AppState {
    /// Every generation `backend` starts is timed and counted per client.
    pub fn new(backend: impl Backend) -> Self {
        Self::from_arc(Arc::new(backend))
    }

    /// [`AppState::new`] for a backend already behind an `Arc`.
    pub fn from_arc(backend: Arc<dyn Backend>) -> Self {
        let meter = crate::meter::Meter::default();
        Self {
            backend: Arc::new(crate::meter::Metered::new(backend, meter.clone())),
            ids: Arc::new(Ids::default()),
            config: ServerConfig::default(),
            meter,
        }
    }

    pub fn with_config(mut self, config: ServerConfig) -> Self {
        self.config = config;
        self
    }

    pub fn created_at(&self) -> u64 {
        self.config.created_at.unwrap_or_else(now_secs)
    }

    /// Local models take precedence; an unknown id is served by the first
    /// upstream that advertises it, else by the first configured upstream.
    pub fn upstream_for(&self, model: &str) -> Option<&UpstreamConfig> {
        if model.is_empty() || self.backend.models().iter().any(|m| m == model) {
            return None;
        }
        self.config
            .upstreams
            .iter()
            .find(|u| u.models.iter().any(|m| m == model))
            .or_else(|| self.config.upstreams.first())
    }

    /// Merged local + configured upstream model ids, in stable order.
    pub fn model_ids(&self) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = self
            .backend
            .models()
            .into_iter()
            .map(|id| (id, "tachyon".to_string()))
            .collect();
        for upstream in &self.config.upstreams {
            for id in &upstream.models {
                if !out.iter().any(|(known, _)| known == id) {
                    out.push((id.clone(), upstream.name.clone()));
                }
            }
        }
        out
    }

    pub fn router(self) -> Router {
        app(self)
    }
}

pub fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Build the router. `/health` is process liveness; `/ready` reports whether
/// the engine can serve a model right now.
pub fn app(state: AppState) -> Router {
    let mcp = state.config.mcp.enabled.then(|| mcp_router(&state));
    let token: Option<Arc<str>> = state.config.api_token.as_deref().map(Arc::from);
    // `--mcp-host` must reach the same guard that protects every other route,
    // so `/mcp` is not the way around a listed `Host`.
    let mut access_config = state.config.access.clone();
    access_config
        .allowed_hosts
        .extend(state.config.mcp.allowed_hosts.iter().cloned());
    let access = (access_config, token.clone());
    let body_limit = state.config.max_body_bytes;
    let api = Router::new()
        .route("/v1/chat/completions", post(chat::chat_completions))
        .route("/v1/completions", post(completions::create_completion))
        .route("/v1/responses", post(responses::create_response))
        .route("/v1/messages", post(anthropic::create_message))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/models", get(models))
        .route("/v1/models/{id}", get(model_detail))
        .route("/metrics", get(metrics))
        .route("/nice", get(nice))
        .merge(crate::ollama::routes())
        .fallback(not_found)
        .with_state(state.clone());
    let api = match token {
        Some(token) => api.layer(axum::middleware::from_fn(
            move |req: axum::extract::Request, next: axum::middleware::Next| {
                require_token(token.clone(), req, next)
            },
        )),
        None => api,
    };
    let router = Router::new()
        .route("/health", get(health))
        .route("/ready", get(ready))
        .with_state(state)
        .merge(api);
    let router = match mcp {
        Some(mcp) => router.merge(mcp),
        None => router,
    };
    router
        .layer(axum::middleware::from_fn(crate::meter::client_layer))
        .layer(axum::middleware::map_response(
            move |response: Response| async move { body_limit_envelope(response, body_limit) },
        ))
        .layer(axum::extract::DefaultBodyLimit::max(body_limit))
        .layer(axum::middleware::from_fn_with_state(
            access,
            crate::access::guard,
        ))
}

/// A body over the limit is refused by the extractor with a plain-text 413
/// before a handler runs; give it the same JSON envelope as other errors.
fn body_limit_envelope(response: Response, limit: usize) -> Response {
    let json = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.starts_with("application/json"));
    if response.status() == StatusCode::PAYLOAD_TOO_LARGE && !json {
        return ApiError::payload_too_large(limit).into_response();
    }
    response
}

/// API requests without the token get the error envelope of their protocol.
async fn require_token(
    expected: Arc<str>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    if token_ok(req.headers(), &expected) {
        return next.run(req).await;
    }
    let err = ApiError::unauthorized();
    let path = req.uri().path();
    let mut response = if path.starts_with("/v1/messages") {
        err.anthropic_response()
    } else if path.starts_with("/api/") {
        crate::ollama::error(err)
    } else {
        err.into_response()
    };
    response
        .headers_mut()
        .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    response
}

/// Whether `headers` carry `expected` as `Authorization: Bearer` or
/// `x-api-key`. Both are compared, so the time does not tell which matched;
/// an empty `expected` matches nothing.
pub(crate) fn token_ok(headers: &HeaderMap, expected: &str) -> bool {
    if expected.is_empty() {
        return false;
    }
    let bearer = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| {
            v.get(..7)
                .filter(|scheme| scheme.eq_ignore_ascii_case("bearer "))
                .map(|_| v[7..].trim())
        });
    let key = headers
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(str::trim);
    let hit = |given: Option<&str>| {
        given.is_some_and(|g| constant_time_eq(g.as_bytes(), expected.as_bytes()))
    };
    hit(bearer) | hit(key)
}

/// `/mcp`, behind its token, else the API token, when either is configured.
fn mcp_router(state: &AppState) -> Router {
    let config = &state.config;
    let token: Option<Arc<str>> = config
        .mcp
        .token
        .as_deref()
        .or(config.api_token.as_deref())
        .map(Arc::from);
    Router::new()
        .route_service("/mcp", crate::mcp::service(state))
        // `route_service` never sees `DefaultBodyLimit` (that layer only
        // reaches axum extractors), so bound the MCP body on the service.
        .layer(tower_http::limit::RequestBodyLimitLayer::new(
            state.config.max_body_bytes,
        ))
        .layer(axum::middleware::from_fn(
            move |req: axum::extract::Request, next: axum::middleware::Next| {
                let token = token.clone();
                async move {
                    if let Some(expected) = token
                        && !token_ok(req.headers(), &expected)
                    {
                        return (
                            StatusCode::UNAUTHORIZED,
                            [(header::WWW_AUTHENTICATE, "Bearer")],
                            "missing or invalid bearer token",
                        )
                            .into_response();
                    }
                    next.run(req).await
                }
            },
        ))
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Serve until the listener fails.
pub async fn serve(addr: SocketAddr, state: AppState) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app(state)).await
}

/// Parse a JSON body, enforcing the configured limit. Parse failures become
/// OpenAI `invalid_json` errors rather than axum's plain-text rejection.
pub fn parse_body<T: DeserializeOwned>(body: &Bytes, max: usize) -> Result<T, ApiError> {
    if body.len() > max {
        return Err(ApiError::payload_too_large(max));
    }
    serde_json::from_slice(body).map_err(|e| ApiError::invalid_json(&e.to_string()))
}

/// `max_tokens` as a request gave it, checked against the server ceiling.
/// `param` names the field in the protocol's own spelling.
pub fn check_max_tokens(
    state: &AppState,
    requested: usize,
    param: &str,
) -> Result<usize, ApiError> {
    let limit = state.config.max_tokens_limit;
    if requested > limit {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "{param} is {requested}; this server allows at most {limit} (--max-tokens-limit)"
            ),
            Some(param),
            Some("invalid_max_tokens"),
        ));
    }
    Ok(requested)
}

/// Reject model ids the backend does not advertise.
pub fn check_model(state: &AppState, model: &str) -> Result<(), ApiError> {
    if model.is_empty() || !state.backend.models().iter().any(|m| m == model) {
        return Err(ApiError::model_not_found(model));
    }
    Ok(())
}

/// Read the routing model id without validating the rest of the body.
///
/// The body limit is enforced before parsing, so oversized proxied requests
/// still fail with the standard envelope. Missing or non-string models yield
/// `None` and the adapter's own validation reports `missing_model`.
pub fn peek_model(body: &Bytes, max: usize) -> Result<Option<String>, ApiError> {
    if body.len() > max {
        return Err(ApiError::payload_too_large(max));
    }
    let value: serde_json::Value =
        serde_json::from_slice(body).map_err(|e| ApiError::invalid_json(&e.to_string()))?;
    Ok(value
        .get("model")
        .and_then(|v| v.as_str())
        .filter(|m| !m.is_empty())
        .map(str::to_string))
}

/// Standard generation defaults shared by all adapters.
pub fn default_max_tokens(state: &AppState) -> usize {
    state.config.default_max_tokens.max(1)
}

#[derive(Serialize)]
struct HealthBody {
    status: &'static str,
}

#[derive(Serialize)]
struct ModelList {
    object: &'static str,
    data: Vec<ModelEntry>,
}

#[derive(Serialize)]
struct ModelEntry {
    id: String,
    object: &'static str,
    created: u64,
    owned_by: String,
}

/// `GET /v1/models` — local ids followed by configured upstream ids.
async fn models(State(state): State<AppState>) -> Json<ModelList> {
    let created = state.created_at();
    Json(ModelList {
        object: "list",
        data: state
            .model_ids()
            .into_iter()
            .map(|(id, owned_by)| ModelEntry {
                id,
                object: "model",
                created,
                owned_by,
            })
            .collect(),
    })
}

/// `GET /v1/models/{id}`: one entry, or the OpenAI 404 envelope.
async fn model_detail(State(state): State<AppState>, Path(id): Path<String>) -> Response {
    match state.model_ids().into_iter().find(|(m, _)| *m == id) {
        Some((id, owned_by)) => Json(ModelEntry {
            id,
            object: "model",
            created: state.created_at(),
            owned_by,
        })
        .into_response(),
        None => ApiError::model_not_found(&id).into_response(),
    }
}

/// `POST /v1/embeddings`: proxied when the model belongs to an upstream;
/// the local decoder-only chat model has no embedding head, so it refuses
/// rather than returning pooled hidden states nobody trained for retrieval.
async fn embeddings(
    State(state): State<AppState>,
    headers: axum::http::HeaderMap,
    uri: axum::http::Uri,
    body: Bytes,
) -> Response {
    let model = match peek_model(&body, state.config.max_body_bytes) {
        Ok(model) => model,
        Err(err) => return err.into_response(),
    };
    if let Some(upstream) = model.as_deref().and_then(|m| state.upstream_for(m)) {
        return match crate::proxy::forward(upstream, &uri, &headers, body).await {
            Ok(response) => response,
            Err(err) => err.into_response(),
        };
    }
    ApiError::new(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        "Embeddings are not supported: the local model is a decoder-only chat model without an \
         embedding head. Configure an upstream embedding model instead.",
        Some("model"),
        Some("unsupported_endpoint"),
    )
    .into_response()
}

/// `GET /metrics` — Prometheus text exposition backed by the backend trait.
async fn metrics(State(state): State<AppState>) -> Response {
    let mut body = metrics_text(&state.backend.metrics());
    crate::meter::render_clients(&mut body, &state.meter.clients());
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        body,
    )
        .into_response()
}

fn metrics_text(metrics: &Metrics) -> String {
    let mut out = String::with_capacity(640);
    // No latency is ever zero: zero means nothing was measured yet (no
    // generation finished, or only one-token ones for the gap between
    // tokens), so the series is left out rather than reported as 0 ms.
    if metrics.ttft_ms > 0.0 {
        gauge(
            &mut out,
            "tachyon_ttft_ms",
            "Mean time to first token, milliseconds.",
            metrics.ttft_ms,
        );
    }
    if metrics.itl_ms > 0.0 {
        gauge(
            &mut out,
            "tachyon_itl_ms",
            "Mean inter-token latency, milliseconds.",
            metrics.itl_ms,
        );
    }
    gauge(
        &mut out,
        "tachyon_queue_depth",
        "Requests waiting for admission.",
        metrics.queue_depth as f64,
    );
    gauge(
        &mut out,
        "tachyon_kv_occupancy_ratio",
        "KV cache occupancy, 0 to 1.",
        metrics.kv_occupancy,
    );
    gauge(
        &mut out,
        "tachyon_prefix_hit_ratio",
        "Prefix cache hit rate, 0 to 1.",
        metrics.prefix_hit_rate,
    );
    gauge(
        &mut out,
        "tachyon_swap_bytes",
        "Bytes swapped out of the KV cache.",
        metrics.swap_bytes as f64,
    );
    counter(
        &mut out,
        "tachyon_gpu_command_buffer_timeouts_total",
        "GPU command-buffer timeouts seen in prefill, retried or not.",
        metrics.gpu_timeouts as f64,
    );
    counter(
        &mut out,
        "tachyon_gpu_timeout_retries_total",
        "Prefill retries after a GPU command-buffer timeout.",
        metrics.gpu_timeout_retries as f64,
    );
    if let Some(n) = tachyon_engine::nice::status() {
        let m = &n.metrics;
        for (name, help, value) in [
            (
                "tachyon_nice_level",
                "Nice level: 0 normal, 1 ease, 2 shed, 3 hold.",
                n.level as u8 as f64,
            ),
            (
                "tachyon_nice_paused_seconds_total",
                "Time the worker paused to leave the GPU idle.",
                n.slept_s,
            ),
            (
                "tachyon_nice_held_seconds_total",
                "Time the worker waited in hold.",
                n.held_s,
            ),
            ("tachyon_nice_sheds_total", "Memory sheds.", n.sheds as f64),
            (
                "tachyon_nice_freed_bytes_total",
                "Footprint returned by sheds.",
                n.freed_gb * 1e9,
            ),
            (
                "tachyon_nice_pressure_level",
                "kern.memorystatus_vm_pressure_level (1, 2, 4).",
                m.pressure as f64,
            ),
            (
                "tachyon_nice_swapout_mb_per_second",
                "System swap-out rate.",
                m.swapout_mb_s,
            ),
            (
                "tachyon_nice_footprint_bytes",
                "Process physical footprint.",
                m.footprint_gb * 1e9,
            ),
            (
                "tachyon_nice_gpu_probe_ms",
                "Latency of a tiny job on another GPU queue.",
                m.gpu_ms.unwrap_or(0.0),
            ),
            (
                "tachyon_nice_hiccup_ms",
                "Scheduler wake-up lateness.",
                m.hiccup_ms,
            ),
            (
                "tachyon_nice_disk_queue_depth",
                "Mean outstanding disk I/O.",
                m.disk_qd,
            ),
            (
                "tachyon_nice_thermal_level",
                "Thermal pressure level.",
                m.thermal as f64,
            ),
        ] {
            gauge(&mut out, name, help, value);
        }
    }
    out
}

async fn nice() -> Response {
    let Some(n) = tachyon_engine::nice::status() else {
        return (StatusCode::OK, Json(serde_json::json!({"enabled": false}))).into_response();
    };
    let m = &n.metrics;
    let levels = tachyon_engine::nice::Level::ALL;
    Json(serde_json::json!({
        "enabled": true,
        "level": n.level.name(),
        "reasons": n.reasons,
        "config": n.config,
        "gpu_priority": n.gpu_priority,
        "paused_s": n.slept_s,
        "held_s": n.held_s,
        "sheds": n.sheds,
        "freed_gb": n.freed_gb,
        "transitions": n.transitions,
        "level_s": levels
            .iter()
            .map(|l| (l.name().to_string(), serde_json::json!(n.level_s[*l as usize])))
            .collect::<serde_json::Map<_, _>>(),
        "signals": {
            "pressure": m.pressure,
            "swapout_mb_s": m.swapout_mb_s,
            "swapin_mb_s": m.swapin_mb_s,
            "decomp_mb_s": m.decomp_mb_s,
            "pagein_mb_s": m.pagein_mb_s,
            "footprint_gb": m.footprint_gb,
            "share_gb": m.share_gb,
            "thermal": m.thermal,
            "load_per_core": m.load_per_core,
            "hiccup_ms": m.hiccup_ms,
            "gpu_ms": m.gpu_ms,
            "disk_mb_s": m.disk_mb_s,
            "disk_qd": m.disk_qd,
            "own_disk_mb_s": m.own_disk_mb_s,
        },
    }))
    .into_response()
}

fn gauge(out: &mut String, name: &str, help: &str, value: f64) {
    out.push_str(&format!(
        "# HELP {name} {help}\n# TYPE {name} gauge\n{name} {value}\n"
    ));
}

fn counter(out: &mut String, name: &str, help: &str, value: f64) {
    out.push_str(&format!(
        "# HELP {name} {help}\n# TYPE {name} counter\n{name} {value}\n"
    ));
}

#[derive(Serialize)]
struct ReadyBody {
    status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<&'static str>,
    /// Why the engine is restarting or stayed down; absent when ready.
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<String>,
}

async fn health() -> impl IntoResponse {
    (StatusCode::OK, Json(HealthBody { status: "ok" }))
}

async fn ready(State(state): State<AppState>) -> Response {
    let (status, reason, code) = match state.backend.health() {
        Health::Ready => ("ready", None, StatusCode::OK),
        Health::ModelUnloaded => (
            "not_ready",
            Some("model_unloaded"),
            StatusCode::SERVICE_UNAVAILABLE,
        ),
        Health::EngineDead => (
            "not_ready",
            Some("engine_dead"),
            StatusCode::SERVICE_UNAVAILABLE,
        ),
    };
    (
        code,
        Json(ReadyBody {
            status,
            reason,
            detail: state.backend.health_detail(),
        }),
    )
        .into_response()
}

async fn not_found() -> ApiError {
    ApiError::not_found()
}

#[cfg(test)]
mod metrics_tests {
    use super::metrics_text;
    use crate::backend::Metrics;

    #[test]
    fn metrics_text_carries_the_timeout_retry_counter() {
        let body = metrics_text(&Metrics {
            gpu_timeouts: 4,
            gpu_timeout_retries: 3,
            ..Metrics::default()
        });
        assert!(
            body.contains("# TYPE tachyon_gpu_command_buffer_timeouts_total counter"),
            "{body}"
        );
        assert!(
            body.contains("tachyon_gpu_command_buffer_timeouts_total 4"),
            "{body}"
        );
        assert!(
            body.contains("# TYPE tachyon_gpu_timeout_retries_total counter"),
            "{body}"
        );
        assert!(
            body.contains("tachyon_gpu_timeout_retries_total 3"),
            "{body}"
        );
        let body = metrics_text(&Metrics::default());
        assert!(
            body.contains("tachyon_gpu_command_buffer_timeouts_total 0"),
            "{body}"
        );
        assert!(
            body.contains("tachyon_gpu_timeout_retries_total 0"),
            "{body}"
        );
    }
}
