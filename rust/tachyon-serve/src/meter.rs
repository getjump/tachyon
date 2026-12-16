//! Request accounting at the HTTP layer, for every protocol.
//!
//! [`Metered`] wraps the backend: each generation it starts is timed (time to
//! first token, inter-token latency) and its usage (prompt, cached and output
//! tokens) is added to the totals of the client that sent it. The client is
//! the `x-tachyon-client` request header, read by [`client_layer`] into a
//! task-local for the handler; a front proxy that authenticates clients sets
//! it. Requests without it count under `default`.
//!
//! Backends without their own instrumentation report [`Metrics::default`];
//! for them `GET /metrics` shows the measured TTFT, ITL and prefix hit rate
//! of the recent requests instead of zeros.

use std::collections::{BTreeMap, VecDeque};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Instant;

use futures_util::Stream;

use crate::backend::{
    Backend, BackendError, BoxStream, ControlFuture, ControlRequest, Delta, GenerateRequest,
    Health, Message, Metrics,
};

/// Header naming the client a request counts under.
pub const CLIENT_HEADER: &str = "x-tachyon-client";
/// Client name for requests without the header.
pub const DEFAULT_CLIENT: &str = "default";
/// Distinct client names kept; later names count under `other`.
const MAX_CLIENTS: usize = 64;
const MAX_NAME: usize = 64;
/// Requests the recent means cover.
const RECENT: usize = 64;

tokio::task_local! {
    static CLIENT: Arc<str>;
}

/// The client name of the request being handled, or `default`.
pub fn current_client() -> Arc<str> {
    CLIENT
        .try_with(Arc::clone)
        .unwrap_or_else(|_| Arc::from(DEFAULT_CLIENT))
}

/// A client name from a header value: printable ASCII, at most 64 bytes.
pub fn client_name(value: &str) -> Option<String> {
    let name: String = value
        .trim()
        .chars()
        .filter(|c| c.is_ascii_graphic() || *c == ' ')
        .take(MAX_NAME)
        .collect();
    (!name.trim().is_empty()).then(|| name.trim().to_string())
}

/// Axum middleware: runs the handler with the request's client name.
pub async fn client_layer(
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let name = req
        .headers()
        .get(CLIENT_HEADER)
        .and_then(|v| v.to_str().ok())
        .and_then(client_name)
        .unwrap_or_else(|| DEFAULT_CLIENT.to_string());
    CLIENT.scope(Arc::from(name), next.run(req)).await
}

/// Totals of one client since the server started.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClientTotals {
    pub requests: u64,
    pub failed: u64,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
    /// Sum over finished requests, for the mean.
    pub ttft_ms_sum: f64,
}

#[derive(Clone, Copy, Debug)]
struct Sample {
    ttft_ms: f64,
    itl_ms: Option<f64>,
    prompt: u64,
    cached: u64,
}

#[derive(Default)]
struct Inner {
    clients: BTreeMap<String, ClientTotals>,
    recent: VecDeque<Sample>,
}

/// Shared accounting; cheap to clone.
#[derive(Clone, Default)]
pub struct Meter {
    inner: Arc<Mutex<Inner>>,
}

impl Meter {
    fn entry<'a>(inner: &'a mut Inner, client: &str) -> &'a mut ClientTotals {
        let key = if inner.clients.contains_key(client) || inner.clients.len() < MAX_CLIENTS {
            client
        } else {
            "other"
        };
        inner.clients.entry(key.to_string()).or_default()
    }

    fn finish(&self, client: &str, sample: Sample, output: u64) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let t = Self::entry(&mut inner, client);
        t.requests += 1;
        t.prompt_tokens += sample.prompt;
        t.cached_tokens += sample.cached;
        t.output_tokens += output;
        t.ttft_ms_sum += sample.ttft_ms;
        if inner.recent.len() == RECENT {
            inner.recent.pop_front();
        }
        inner.recent.push_back(sample);
    }

    fn fail(&self, client: &str) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::entry(&mut inner, client).failed += 1;
    }

    /// Per-client totals, by name.
    pub fn clients(&self) -> BTreeMap<String, ClientTotals> {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clients
            .clone()
    }

    /// Mean TTFT and ITL and the prefix hit rate (cached over prompt tokens)
    /// of the recent requests.
    pub fn recent(&self) -> Metrics {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let n = inner.recent.len();
        if n == 0 {
            return Metrics::default();
        }
        let itl: Vec<f64> = inner.recent.iter().filter_map(|s| s.itl_ms).collect();
        let prompt: u64 = inner.recent.iter().map(|s| s.prompt).sum();
        let cached: u64 = inner.recent.iter().map(|s| s.cached).sum();
        Metrics {
            ttft_ms: inner.recent.iter().map(|s| s.ttft_ms).sum::<f64>() / n as f64,
            itl_ms: if itl.is_empty() {
                0.0
            } else {
                itl.iter().sum::<f64>() / itl.len() as f64
            },
            prefix_hit_rate: if prompt == 0 {
                0.0
            } else {
                cached as f64 / prompt as f64
            },
            ..Metrics::default()
        }
    }
}

/// A backend whose generations are timed and counted by a [`Meter`].
pub struct Metered {
    inner: Arc<dyn Backend>,
    meter: Meter,
}

impl Metered {
    pub fn new(inner: Arc<dyn Backend>, meter: Meter) -> Self {
        Self { inner, meter }
    }
}

impl Backend for Metered {
    fn models(&self) -> Vec<String> {
        self.inner.models()
    }

    fn health(&self) -> Health {
        self.inner.health()
    }

    fn health_detail(&self) -> Option<String> {
        self.inner.health_detail()
    }

    /// The backend's own figures, with the latencies measured here filling
    /// the ones it leaves at zero (the engine reports only its queue).
    fn metrics(&self) -> Metrics {
        let own = self.inner.metrics();
        let recent = self.meter.recent();
        let or = |a: f64, b: f64| if a == 0.0 { b } else { a };
        Metrics {
            ttft_ms: or(own.ttft_ms, recent.ttft_ms),
            itl_ms: or(own.itl_ms, recent.itl_ms),
            queue_depth: own.queue_depth.max(recent.queue_depth),
            kv_occupancy: or(own.kv_occupancy, recent.kv_occupancy),
            prefix_hit_rate: or(own.prefix_hit_rate, recent.prefix_hit_rate),
            swap_bytes: own.swap_bytes.max(recent.swap_bytes),
            gpu_timeout_retries: own.gpu_timeout_retries,
            gpu_timeouts: own.gpu_timeouts,
        }
    }

    fn count_tokens(&self, messages: &[Message]) -> u32 {
        self.inner.count_tokens(messages)
    }

    fn context_len(&self) -> Option<usize> {
        self.inner.context_len()
    }

    fn stream(&self, req: GenerateRequest) -> Result<BoxStream, BackendError> {
        let client = current_client();
        let started = Instant::now();
        match self.inner.stream(req) {
            Ok(stream) => Ok(Box::pin(Timed {
                inner: stream,
                meter: self.meter.clone(),
                client,
                started,
                first: None,
                last: None,
                done: false,
            })),
            Err(e) => {
                self.meter.fail(&client);
                Err(e)
            }
        }
    }

    fn control(&self, req: ControlRequest) -> ControlFuture {
        self.inner.control(req)
    }
}

struct Timed {
    inner: BoxStream,
    meter: Meter,
    client: Arc<str>,
    started: Instant,
    first: Option<Instant>,
    last: Option<Instant>,
    done: bool,
}

impl Stream for Timed {
    type Item = Result<Delta, BackendError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let item = this.inner.as_mut().poll_next(cx);
        if this.done {
            return item;
        }
        match &item {
            Poll::Ready(Some(Ok(Delta::Text(_)))) => {
                let now = Instant::now();
                this.first.get_or_insert(now);
                this.last = Some(now);
            }
            Poll::Ready(Some(Ok(Delta::Done { usage, .. }))) => {
                this.done = true;
                let now = Instant::now();
                let first = this.first.unwrap_or(now);
                let output = u64::from(usage.output_tokens);
                let itl_ms = match this.last {
                    Some(last) if output > 1 => {
                        Some(last.duration_since(first).as_secs_f64() * 1e3 / (output - 1) as f64)
                    }
                    _ => None,
                };
                let sample = Sample {
                    ttft_ms: first.duration_since(this.started).as_secs_f64() * 1e3,
                    itl_ms,
                    prompt: u64::from(usage.input_tokens),
                    cached: u64::from(usage.cached_tokens),
                };
                this.meter.finish(&this.client, sample, output);
            }
            Poll::Ready(Some(Err(_))) | Poll::Ready(None) => {
                this.done = true;
                this.meter.fail(&this.client);
            }
            _ => {}
        }
        item
    }
}

impl Drop for Timed {
    /// A generation dropped before its end (the client went away) counts as
    /// cut off.
    fn drop(&mut self) {
        if !self.done {
            self.meter.fail(&self.client);
        }
    }
}

/// Prometheus lines for the per-client totals; empty before the first
/// request.
pub fn render_clients(out: &mut String, clients: &BTreeMap<String, ClientTotals>) {
    if clients.is_empty() {
        return;
    }
    let label = |name: &str| {
        name.replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', "\\n")
    };
    type Field = fn(&ClientTotals) -> f64;
    let series: [(&str, &str, &str, Field); 6] = [
        (
            "tachyon_client_requests_total",
            "counter",
            "Generations finished, per client.",
            |t| t.requests as f64,
        ),
        (
            "tachyon_client_failed_total",
            "counter",
            "Generations that failed or were cut off, per client.",
            |t| t.failed as f64,
        ),
        (
            "tachyon_client_prompt_tokens_total",
            "counter",
            "Prompt tokens, per client.",
            |t| t.prompt_tokens as f64,
        ),
        (
            "tachyon_client_cached_tokens_total",
            "counter",
            "Prompt tokens served from the prefix cache, per client.",
            |t| t.cached_tokens as f64,
        ),
        (
            "tachyon_client_output_tokens_total",
            "counter",
            "Generated tokens, per client.",
            |t| t.output_tokens as f64,
        ),
        (
            "tachyon_client_ttft_ms",
            "gauge",
            "Mean time to first token, milliseconds, per client.",
            |t| {
                if t.requests == 0 {
                    0.0
                } else {
                    t.ttft_ms_sum / t.requests as f64
                }
            },
        ),
    ];
    for (name, kind, help, field) in series {
        out.push_str(&format!("# HELP {name} {help}\n# TYPE {name} {kind}\n"));
        for (client, t) in clients {
            out.push_str(&format!(
                "{name}{{client=\"{}\"}} {}\n",
                label(client),
                field(t)
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{MockBackend, Usage};
    use futures_util::StreamExt;

    #[test]
    fn client_names_are_bounded_and_printable() {
        assert_eq!(client_name("  omp \n"), Some("omp".into()));
        assert_eq!(client_name("\u{7}"), None);
        assert_eq!(client_name(&"x".repeat(100)).unwrap().len(), MAX_NAME);
    }

    #[tokio::test]
    async fn counts_usage_per_client() {
        let meter = Meter::default();
        let backend = Metered::new(Arc::new(MockBackend::new()), meter.clone());
        let req = GenerateRequest {
            model: "tachyon-mock".into(),
            messages: vec![Message::new(crate::backend::Role::User, "hello there")],
            max_tokens: 8,
            ..GenerateRequest::default()
        };
        let mut s = CLIENT
            .scope(Arc::from("omp"), async {
                backend.stream(req.clone()).unwrap()
            })
            .await;
        let mut usage = Usage::default();
        while let Some(Ok(d)) = s.next().await {
            if let Delta::Done { usage: u, .. } = d {
                usage = u;
            }
        }
        let clients = meter.clients();
        let t = &clients["omp"];
        assert_eq!(t.requests, 1);
        assert_eq!(t.prompt_tokens, u64::from(usage.input_tokens));
        assert_eq!(t.output_tokens, u64::from(usage.output_tokens));
        assert!(backend.metrics().ttft_ms >= 0.0);
        let mut out = String::new();
        render_clients(&mut out, &clients);
        assert!(out.contains("tachyon_client_requests_total{client=\"omp\"} 1\n"));
    }
}
