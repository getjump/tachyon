//! HTTP/SSE adapters for the tachyon engine.
//!
//! Protocols:
//! - `POST /v1/chat/completions` — OpenAI Chat Completions
//! - `POST /v1/completions` — OpenAI legacy Completions
//! - `POST /v1/responses` — OpenAI Responses
//! - `POST /v1/messages` — Anthropic Messages
//! - `GET /v1/models`, `GET /v1/models/{id}` — local + upstream model ids
//! - `POST /v1/embeddings` — upstream only (no local embedding head)
//! - `/mcp` — MCP streamable HTTP (engine introspection), when enabled
//! - `GET /metrics` — Prometheus counters from the backend trait
//! - `GET /health` — process liveness
//! - `GET /ready` — engine/model readiness
//!
//! Unknown model ids are forwarded to a configured upstream when one exists;
//! local ids always stay in-process. The engine is behind [`Backend`];
//! adapters never load a model. [`MockBackend`] is a deterministic echo
//! backend used by the tests.

pub mod anthropic;
pub mod backend;
pub mod bridge;
pub mod chat;
pub mod completions;
pub mod constraint;
pub mod engine;
pub mod error;
pub mod ids;
pub mod introspect;
pub mod loop_guard;
pub mod mcp;
pub mod output;
#[cfg(feature = "portable")]
mod portable;
mod proxy;
pub mod responses;
pub mod sampler;
pub mod server;
pub mod sse;
#[cfg(feature = "torch")]
mod torch;
pub mod types;
mod vectors;
pub mod weights;

pub use backend::{
    Backend, BackendError, CancelToken, ControlRequest, Delta, FinishReason, GenerateRequest,
    Health, Message, Metrics, MockBackend, ReasoningEffort, Role, Sampling, Script, Stats,
    Thinking, TokenLogprob, ToolCall, ToolSpec, TopLogprob, Usage,
};
#[cfg(feature = "mlx")]
pub use engine::Qwen4Engine;
pub use engine::{Engine, EngineBackend, EngineRequest, GraphEngine};
pub use introspect::Introspect;
pub use error::ApiError;
pub use server::{
    AppState, McpConfig, ReasoningOutput, ServerConfig, UpstreamConfig, app, serve,
};
