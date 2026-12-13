//! MCP server (streamable HTTP at `/mcp`): read the engine's runtime state,
//! weights and activations, and, when `allow_control` is set, change sampling
//! defaults, caches, runtime switches and steering interventions.
//!
//! Engine tools go through [`Backend::control`], so they run on the engine
//! thread between generations. Weight tools read the safetensors files
//! directly on a blocking thread. Every tool bounds its output.

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use futures_util::StreamExt;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, Implementation,
    InitializeResult, JsonObject, ListToolsResult, PaginatedRequestParams, ServerCapabilities,
    Tool, ToolAnnotations,
};
use rmcp::service::RequestContext;
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};
use rmcp::{ErrorData, RoleServer, ServerHandler};
use serde_json::{Value, json};

use crate::backend::{
    Backend, CancelToken, ControlRequest, Delta, GenerateRequest, Message, Role, Sampling, Thinking,
};
use crate::server::AppState;
use crate::weights::{self, Weights};

/// Largest serialized tool result; larger answers ask for a narrower request.
pub const MAX_RESULT_BYTES: usize = 1 << 20;
const CONTROL_TIMEOUT: Duration = Duration::from_secs(300);
const MAX_GENERATE_TOKENS: usize = 512;

struct Inner {
    backend: Arc<dyn Backend>,
    allow_control: bool,
    model_dir: Option<std::path::PathBuf>,
    weights: OnceLock<Result<Arc<Weights>, String>>,
}

#[derive(Clone)]
pub struct TachyonMcp {
    inner: Arc<Inner>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Read,
    Control,
}

struct Spec {
    name: &'static str,
    kind: Kind,
    description: &'static str,
    schema: fn() -> Value,
}

fn obj(properties: Value, required: &[&str]) -> Value {
    json!({"type": "object", "properties": properties, "required": required, "additionalProperties": false})
}

const POINTS: &str = "Hook points: resid_mid (after the mixer residual add), resid_post (layer output), \
    gdn_out / attn_out (mixer output), moe_out (MoE output), gdn_state (GDN recurrent state), \
    router (MoE router logits and chosen experts). Residual points carry all hyper-connection \
    streams; per-stream norms are reported.";

fn specs() -> Vec<Spec> {
    vec![
        Spec {
            name: "runtime_stats",
            kind: Kind::Read,
            description: "Engine, model and memory state: backend, config (layers, hidden, hyper streams, \
                experts), fused path, prefix-cache snapshots and last hit, decode-cache tokens, MoE \
                expert-cache stats, MTP draft acceptance, MLX active/cache/peak bytes, request counters, \
                reasoning loop guard (config, closed count), sampling defaults, active interventions.",
            schema: || obj(json!({}), &[]),
        },
        Spec {
            name: "traces",
            kind: Kind::Read,
            description: "Recent finished requests (newest first): prompt/cached/output/reasoning tokens, \
                reasoning tokens when the loop guard closed the reasoning (or null), TTFT, decode \
                tok/s, finish reason, decode path (greedy-fast or logits), sampling, constrained, \
                logprobs, tool count.",
            schema: || {
                obj(
                    json!({"limit": {"type": "integer", "minimum": 1, "maximum": 64}}),
                    &[],
                )
            },
        },
        Spec {
            name: "tokenize",
            kind: Kind::Read,
            description: "Token ids and pieces of a text (first 512 shown).",
            schema: || obj(json!({"text": {"type": "string"}}), &["text"]),
        },
        Spec {
            name: "probe",
            kind: Kind::Read,
            description: "Run a prompt through the tapped forward and return per-layer activation \
                statistics (min/max/mean/std/l2/abs_max/nan/inf over all positions and the last \
                position), optional raw values of the last position, MoE routing (top experts per \
                position, expert hit counts) and the final-position top-k next tokens. The prompt is \
                chat-templated as one user turn unless raw=true. Does not touch the prefix cache.",
            schema: || {
                obj(
                    json!({
                        "prompt": {"type": "string"},
                        "token_ids": {"type": "array", "items": {"type": "integer", "minimum": 0}, "maxItems": 1024},
                        "raw": {"type": "boolean", "description": "Use the prompt text verbatim, without the chat template."},
                        "points": {"type": "array", "items": {"type": "string", "enum": ["resid_mid", "resid_post", "gdn_out", "attn_out", "moe_out", "gdn_state", "router"]}, "description": POINTS},
                        "layers": {"type": "array", "items": {"type": "integer", "minimum": 0}},
                        "values": {"type": "integer", "minimum": 0, "maximum": 64, "description": "Raw values of the last position to include per record."},
                        "top_k": {"type": "integer", "minimum": 1, "maximum": 50},
                        "top_experts": {"type": "integer", "minimum": 1, "maximum": 32},
                        "router_positions": {"type": "integer", "minimum": 1, "maximum": 16},
                        "max_records": {"type": "integer", "minimum": 1, "maximum": 2000}
                    }),
                    &[],
                )
            },
        },
        Spec {
            name: "generate",
            kind: Kind::Read,
            description: "Generate a short completion with the current defaults and interventions, \
                returning text, finish reason, usage and per-token logprobs. Useful to see the effect \
                of a steering vector. Chat-templated with thinking off unless raw=true.",
            schema: || {
                obj(
                    json!({
                        "prompt": {"type": "string"},
                        "raw": {"type": "boolean"},
                        "max_tokens": {"type": "integer", "minimum": 1, "maximum": MAX_GENERATE_TOKENS},
                        "temperature": {"type": "number", "minimum": 0, "maximum": 2},
                        "seed": {"type": "integer", "minimum": 0},
                        "top_logprobs": {"type": "integer", "minimum": 0, "maximum": 5}
                    }),
                    &["prompt"],
                )
            },
        },
        Spec {
            name: "get_sampling_defaults",
            kind: Kind::Read,
            description: "Sampling defaults applied when a request leaves a field unset.",
            schema: || obj(json!({}), &[]),
        },
        Spec {
            name: "list_interventions",
            kind: Kind::Read,
            description: "Active steering / ablation interventions.",
            schema: || obj(json!({}), &[]),
        },
        Spec {
            name: "list_weights",
            kind: Kind::Read,
            description: "Checkpoint tensors: name, stored dtype and shape, bytes, and for affine-quantized \
                weights the bits, group size and logical (dequantized) shape. Filter is a \
                case-insensitive substring. Quantization scales/biases are hidden unless companions=true.",
            schema: || {
                obj(
                    json!({
                        "filter": {"type": "string"},
                        "offset": {"type": "integer", "minimum": 0},
                        "limit": {"type": "integer", "minimum": 1, "maximum": weights::MAX_LIST},
                        "companions": {"type": "boolean"}
                    }),
                    &[],
                )
            },
        },
        Spec {
            name: "tensor_stats",
            kind: Kind::Read,
            description: "Statistics and histogram of a checkpoint tensor's dequantized values. Tensors larger \
                than max_elements are measured on evenly spaced rows (sampled=true).",
            schema: || {
                obj(
                    json!({
                        "name": {"type": "string"},
                        "bins": {"type": "integer", "minimum": 1, "maximum": weights::MAX_BINS},
                        "max_elements": {"type": "integer", "minimum": 1, "maximum": weights::MAX_STAT_ELEMENTS}
                    }),
                    &["name"],
                )
            },
        },
        Spec {
            name: "tensor_slice",
            kind: Kind::Read,
            description: "Dequantized values of a checkpoint tensor seen as rows of its last logical axis \
                (all leading axes flattened). At most 4096 values per call.",
            schema: || {
                obj(
                    json!({
                        "name": {"type": "string"},
                        "row": {"type": "integer", "minimum": 0},
                        "rows": {"type": "integer", "minimum": 1, "maximum": 64},
                        "col": {"type": "integer", "minimum": 0},
                        "cols": {"type": "integer", "minimum": 1, "maximum": weights::MAX_SLICE_VALUES}
                    }),
                    &["name"],
                )
            },
        },
        Spec {
            name: "set_sampling_defaults",
            kind: Kind::Control,
            description: "Change the defaults used when a request leaves a sampling field unset. reset=true \
                restores greedy decoding. Values are clamped to valid ranges.",
            schema: || {
                obj(
                    json!({
                        "temperature": {"type": "number"},
                        "top_p": {"type": "number"},
                        "top_k": {"type": "integer"},
                        "min_p": {"type": "number"},
                        "presence_penalty": {"type": "number"},
                        "frequency_penalty": {"type": "number"},
                        "repetition_penalty": {"type": "number"},
                        "seed": {"type": ["integer", "null"]},
                        "logit_bias": {"type": "object", "additionalProperties": {"type": "number"}},
                        "reset": {"type": "boolean"}
                    }),
                    &[],
                )
            },
        },
        Spec {
            name: "clear_prefix_cache",
            kind: Kind::Control,
            description: "Drop the prompt-prefix snapshots and MLX's buffer cache.",
            schema: || obj(json!({}), &[]),
        },
        Spec {
            name: "toggle",
            kind: Kind::Control,
            description: "Runtime switches: prefix_cache (bool), fused (bool, only if the model came up \
                fused and no intervention is active), moe_top_k (int, experts per token), \
                clear_moe_cache (any), ablation (bool: abliteration for the base model id and \
                generate; needs serve --ablation, the -abliterated model id is always ablated), \
                loop_guard (bool: close reasoning that repeats itself). Changing the model clears \
                the prefix cache.",
            schema: || {
                obj(
                    json!({
                        "name": {"type": "string", "enum": ["prefix_cache", "fused", "moe_top_k", "clear_moe_cache", "ablation", "loop_guard"]},
                        "value": {}
                    }),
                    &["name"],
                )
            },
        },
        Spec {
            name: "add_intervention",
            kind: Kind::Control,
            description: "Add a residual-stream intervention applied in every forward until cleared. \
                kind=add (or steer) adds alpha * vector; kind=ablate removes the component along the \
                vector (a vector shorter than the residual is applied to each hyper-connection stream \
                separately). Pass the vector inline; 'path' (a .npy f4/f2 or .json file name inside the \
                server's TACHYON_MCP_DATA_DIR) is refused unless that directory is configured. \
                Generation switches to the unfused logits path while any intervention is active.",
            schema: || {
                obj(
                    json!({
                        "point": {"type": "string", "enum": ["resid_post", "resid_mid"]},
                        "layer": {"type": "integer", "minimum": 0, "description": "Omit for every layer."},
                        "kind": {"type": "string", "enum": ["add", "steer", "ablate"]},
                        "vector": {"type": "array", "items": {"type": "number"}},
                        "path": {"type": "string", "description": "File name inside TACHYON_MCP_DATA_DIR (.npy or .json)."},
                        "alpha": {"type": "number"}
                    }),
                    &["point", "kind"],
                )
            },
        },
        Spec {
            name: "clear_interventions",
            kind: Kind::Control,
            description: "Remove every intervention and restore the default decode path.",
            schema: || obj(json!({}), &[]),
        },
    ]
}

fn to_object(v: Value) -> JsonObject {
    match v {
        Value::Object(map) => map,
        _ => JsonObject::new(),
    }
}

fn tool(spec: &Spec) -> Tool {
    let read_only = spec.kind == Kind::Read;
    Tool::new(spec.name, spec.description, to_object((spec.schema)())).with_annotations(
        ToolAnnotations::new()
            .read_only(read_only)
            .destructive(false)
            .idempotent(read_only)
            .open_world(false),
    )
}

fn arg_u64(args: &Value, key: &str) -> Option<u64> {
    args.get(key).and_then(Value::as_u64)
}

impl TachyonMcp {
    pub fn new(state: &AppState) -> Self {
        Self {
            inner: Arc::new(Inner {
                backend: state.backend.clone(),
                allow_control: state.config.mcp.allow_control,
                model_dir: state.config.mcp.model_dir.clone(),
                weights: OnceLock::new(),
            }),
        }
    }

    fn visible(&self) -> impl Iterator<Item = Spec> + '_ {
        specs()
            .into_iter()
            .filter(|s| s.kind == Kind::Read || self.inner.allow_control)
    }

    fn weights(&self) -> Result<Arc<Weights>, String> {
        self.inner
            .weights
            .get_or_init(|| match &self.inner.model_dir {
                None => Err("no checkpoint directory configured (serve --model DIR)".into()),
                Some(dir) => Weights::open(dir).map(Arc::new),
            })
            .clone()
    }

    async fn control(&self, op: &str, args: Value) -> Result<Value, String> {
        let fut = self.inner.backend.control(ControlRequest {
            op: op.to_string(),
            args,
        });
        match tokio::time::timeout(CONTROL_TIMEOUT, fut).await {
            Ok(result) => result.map_err(|e| e.to_string()),
            Err(_) => Err(format!(
                "{op} timed out after {}s",
                CONTROL_TIMEOUT.as_secs()
            )),
        }
    }

    async fn weight_call(
        &self,
        f: impl FnOnce(&Weights) -> Result<Value, String> + Send + 'static,
    ) -> Result<Value, String> {
        let weights = self.weights()?;
        tokio::task::spawn_blocking(move || f(&weights))
            .await
            .map_err(|e| format!("weight reader failed: {e}"))?
    }

    async fn generate(&self, args: Value) -> Result<Value, String> {
        let prompt = args
            .get("prompt")
            .and_then(Value::as_str)
            .ok_or("generate needs 'prompt'")?
            .to_string();
        let raw = args.get("raw").and_then(Value::as_bool).unwrap_or(false);
        let model = self
            .inner
            .backend
            .models()
            .into_iter()
            .next()
            .ok_or("backend serves no model")?;
        let top = arg_u64(&args, "top_logprobs").map(|k| k.min(5) as u8);
        let req = GenerateRequest {
            model,
            messages: if raw {
                Vec::new()
            } else {
                vec![Message::new(Role::User, prompt.clone())]
            },
            prompt: raw.then_some(prompt),
            max_tokens: arg_u64(&args, "max_tokens")
                .unwrap_or(64)
                .clamp(1, MAX_GENERATE_TOKENS as u64) as usize,
            sampling: Sampling {
                temperature: args
                    .get("temperature")
                    .and_then(Value::as_f64)
                    .map(|t| t.clamp(0.0, 2.0) as f32),
                seed: arg_u64(&args, "seed"),
                ..Sampling::default()
            },
            thinking: Some(Thinking::disabled()),
            logprobs: top,
            cancel: CancelToken::new(),
            ..GenerateRequest::default()
        };
        let cancel = req.cancel.clone();
        let mut stream = self.inner.backend.stream(req).map_err(|e| e.to_string())?;
        let mut text = String::new();
        let mut tokens = Vec::new();
        let collect = async {
            while let Some(delta) = stream.next().await {
                match delta.map_err(|e| e.to_string())? {
                    Delta::Text(t) => text.push_str(&t),
                    Delta::Logprobs(items) => tokens.extend(items.into_iter().map(|l| {
                        json!({
                            "token": l.token,
                            "logprob": l.logprob,
                            "top": l.top.iter().map(|t| json!({"token": t.token, "logprob": t.logprob})).collect::<Vec<_>>(),
                        })
                    })),
                    Delta::Done {
                        finish_reason,
                        usage,
                    } => {
                        return Ok::<_, String>((finish_reason, usage));
                    }
                }
            }
            Err("stream ended without a finish".to_string())
        };
        let (finish, usage) = match tokio::time::timeout(CONTROL_TIMEOUT, collect).await {
            Ok(r) => r?,
            Err(_) => {
                cancel.cancel();
                return Err("generate timed out".into());
            }
        };
        let mut out = json!({
            "text": text,
            "finish_reason": finish.as_str(),
            "usage": {"prompt_tokens": usage.input_tokens, "completion_tokens": usage.output_tokens},
        });
        if top.is_some() {
            out["tokens"] = json!(tokens);
        }
        Ok(out)
    }

    async fn dispatch(&self, name: &str, args: Value) -> Result<Value, String> {
        match name {
            "runtime_stats"
            | "traces"
            | "tokenize"
            | "probe"
            | "get_sampling_defaults"
            | "list_interventions"
            | "set_sampling_defaults"
            | "clear_prefix_cache"
            | "toggle"
            | "add_intervention"
            | "clear_interventions" => self.control(name, args).await,
            "generate" => self.generate(args).await,
            "list_weights" => {
                let filter = args.get("filter").and_then(Value::as_str).map(String::from);
                let offset = arg_u64(&args, "offset").unwrap_or(0) as usize;
                let limit = arg_u64(&args, "limit").unwrap_or(100) as usize;
                let companions = args
                    .get("companions")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                self.weight_call(move |w| Ok(w.list(filter.as_deref(), offset, limit, companions)))
                    .await
            }
            "tensor_stats" => {
                let name = args
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or("tensor_stats needs 'name'")?
                    .to_string();
                let bins = arg_u64(&args, "bins").unwrap_or(32) as usize;
                let max = arg_u64(&args, "max_elements")
                    .map_or(weights::DEFAULT_STAT_ELEMENTS, |v| v as usize);
                self.weight_call(move |w| w.stats(&name, bins, max)).await
            }
            "tensor_slice" => {
                let name = args
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or("tensor_slice needs 'name'")?
                    .to_string();
                let row = arg_u64(&args, "row").unwrap_or(0) as usize;
                let rows = arg_u64(&args, "rows").unwrap_or(1).min(64) as usize;
                let col = arg_u64(&args, "col").unwrap_or(0) as usize;
                let cols = arg_u64(&args, "cols").unwrap_or(64) as usize;
                self.weight_call(move |w| w.slice(&name, row, rows, col, cols))
                    .await
            }
            other => Err(format!("unknown tool '{other}'")),
        }
    }
}

impl ServerHandler for TachyonMcp {
    fn get_info(&self) -> InitializeResult {
        let mode = if self.inner.allow_control {
            "Control tools are enabled."
        } else {
            "Read-only: start the server with --mcp-control to enable control tools."
        };
        InitializeResult::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("tachyon", env!("CARGO_PKG_VERSION")))
            .with_instructions(format!(
                "Introspection of the running tachyon engine: runtime_stats, traces, probe \
                 (activations, MoE routing, next-token logits), list_weights / tensor_stats / \
                 tensor_slice (checkpoint tensors), generate. {mode}"
            ))
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        Ok(ListToolsResult::with_all_items(
            self.visible().map(|s| tool(&s)).collect(),
        ))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        let name = request.name.to_string();
        let Some(spec) = specs().into_iter().find(|s| s.name == name) else {
            return Err(ErrorData::invalid_params(
                format!("unknown tool '{name}'"),
                None,
            ));
        };
        if spec.kind == Kind::Control && !self.inner.allow_control {
            return Ok(error_result(format!(
                "'{name}' changes engine state; start the server with --mcp-control to allow it"
            ))
            .into());
        }
        let args = Value::Object(request.arguments.unwrap_or_default());
        let result = match self.dispatch(&name, args).await {
            Ok(value) => {
                let size = value.to_string().len();
                if size > MAX_RESULT_BYTES {
                    error_result(format!(
                        "result of {size} bytes exceeds the {MAX_RESULT_BYTES}-byte limit; narrow the request"
                    ))
                } else if value.is_object() {
                    CallToolResult::structured(value)
                } else {
                    CallToolResult::structured(json!({"result": value}))
                }
            }
            Err(message) => error_result(message),
        };
        Ok(result.into())
    }
}

fn error_result(message: String) -> CallToolResult {
    CallToolResult::error(vec![ContentBlock::text(message)])
}

/// The tower service mounted at `/mcp`.
pub fn service(state: &AppState) -> StreamableHttpService<TachyonMcp, LocalSessionManager> {
    let handler = TachyonMcp::new(state);
    // The API guard ([`crate::access::guard`]) already checked `Host` against
    // the access lists and `--mcp-host`; rmcp's own loopback list would reject
    // names the guard accepts and answer 403 with a different envelope.
    let config = StreamableHttpServerConfig::default()
        .disable_allowed_hosts()
        // rmcp defaults to 4 MiB; honour --max-body-mb on this route too.
        .with_max_request_body_bytes(state.config.max_body_bytes);
    StreamableHttpService::new(
        move || Ok(handler.clone()),
        Arc::new(LocalSessionManager::default()),
        config,
    )
}
