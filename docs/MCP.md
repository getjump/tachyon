# MCP server

`tachyon-cli serve --mcp` exposes a Model Context Protocol endpoint at `/mcp` on the same listener as the HTTP API. An agent can read engine state, probe activations, read weights and, with `--mcp-control`, change sampling defaults, toggle runtime switches and steer the residual stream.

## Running

```bash
tachyon-cli serve --mcp                          # read-only tools at http://127.0.0.1:9000/mcp
tachyon-cli serve --mcp-control                  # adds the control tools (implies --mcp)
tachyon-cli serve --mcp --mcp-token "$TOKEN"     # bearer auth; or TACHYON_MCP_TOKEN
tachyon-cli serve --backend mock --mcp-control   # no model, echo backend, for clients and tests
```

| Flag / variable | Meaning |
|---|---|
| `--mcp` | enable `/mcp` with the read tools (off by default; without it `/mcp` is a 404) |
| `--mcp-control` | enable `/mcp` and add the control tools |
| `--mcp-token TOKEN`, `TACHYON_MCP_TOKEN` | bearer token for `/mcp`; the flag wins over the variable; unset, `/mcp` takes the API token (`--api-token`, `TACHYON_API_TOKEN`) when there is one. The `mcp` bridge reads `TACHYON_MCP_TOKEN`, else `TACHYON_API_TOKEN` |
| `--mcp-host HOST` | extra accepted `Host` value, repeatable; merged into the same `Host` guard as `--allow-host` |
| `--addr HOST:PORT` | listen address, default `127.0.0.1:9000` |
| `--backend mlx\|mock`, `TACHYON_BACKEND` | `mock` needs no model; weight tools then report that no checkpoint is configured |
| `--model-id ID` | model id the server reports (also for `mock`) |
| `TACHYON_MCP_DATA_DIR` | directory for intervention vector files, see below |

- Transport: Streamable HTTP (rmcp 3.12), stateful sessions with `Mcp-Session-Id`.
- Host check: `/mcp` uses the server-wide guard (`docs/API.md`, "Browser guard"): IP literals, `localhost` and `*.localhost` are accepted, any other name needs `--allow-host` or `--mcp-host` (the two lists merge), and a request carrying the API token is served under any name. An authority containing `@` is refused.
- Body limit: `/mcp` honours `--max-body-mb` (8 MiB by default) like every other route.
- Auth: with a token, every `/mcp` request needs `Authorization: Bearer TOKEN` or `x-api-key: TOKEN` (constant-time compare; otherwise 401 with `WWW-Authenticate: Bearer`). The other HTTP routes need the API token (`docs/API.md`, "Authentication"). Binding a non-loopback `--addr` without an API token is refused at startup, so `/mcp` off loopback always has a token.
- stdio: `tachyon-cli mcp [--url http://127.0.0.1:9000/mcp] [--token T]` bridges newline-delimited JSON-RPC on stdin/stdout to a running server, for clients that only launch stdio servers. It speaks plain `http` only and does not load a model.

Claude Code:

```bash
claude mcp add --transport http tachyon http://127.0.0.1:9000/mcp --header "Authorization: Bearer $TOKEN"
```

```bash
claude mcp add tachyon -- tachyon-cli mcp --url http://127.0.0.1:9000/mcp
```

## Tools

All tools are annotated `destructiveHint: false, openWorldHint: false`; read tools add `readOnlyHint` and `idempotentHint`. Without `--mcp-control` the control tools are not listed, and calling one returns `isError` naming `--mcp-control`. Successful calls return `structuredContent` (a non-object result is wrapped as `{"result": ...}`) plus the same JSON as text. Argument objects reject unknown properties in the schema.

| Tool | Kind | What it does |
|---|---|---|
| `runtime_stats` | read | backend, model config (layers, hidden size, hyper-connection streams, experts), fused path, prefix-cache snapshots and last hit, decode-cache tokens, MoE expert-cache stats, MTP draft acceptance, MLX active/cache/peak bytes, request counters, reasoning loop guard (config, closed count), sampling defaults, active interventions |
| `traces` | read | newest-first finished requests; `limit` 1..64, default 16: prompt/cached/output/reasoning tokens, TTFT, decode tok/s, finish reason, decode path (`greedy-fast`, `sampled-fast` or `logits`), sampling, constrained, logprobs, tool count, prefix hit kind and miss reason |
| `tokenize` | read | token count, ids and pieces (first 512 shown, `truncated` flag) |
| `probe` | read | tapped forward of `prompt` (chat-templated as one user turn unless `raw`) or `token_ids`, 1..1024 tokens: per-layer stats (min/max/mean/std/l2/abs_max/nan/inf over all positions and the last), `values` raw last-position values (<= 64), MoE routing (`top_experts` <= 32 per position, `router_positions` <= 16, expert hit counts), final-position `top_k` (<= 50, default 10) next tokens; `layers` filter; `max_records` (<= 2000, default 400). Points: `resid_mid`, `resid_post`, `gdn_out`, `attn_out`, `moe_out`, `gdn_state`, `router`. Does not touch the prefix cache |
| `generate` | read | short completion of `prompt` with current defaults and interventions: `max_tokens` 1..512 (default 64), `temperature` 0..2, `seed`, `top_logprobs` 0..5, `raw`. Chat-templated with thinking off unless `raw`. Returns text, finish reason, usage, and per-token logprobs when `top_logprobs` is set |
| `get_sampling_defaults` | read | defaults applied to unset request fields |
| `list_interventions` | read | active residual edits (point, layer, kind, vector length, alpha) |
| `list_weights` | read | tensor names, stored dtype and shape, bytes, and for affine-quantized weights bits, group size and logical (dequantized) shape; `filter` (case-insensitive substring), `offset`, `limit` <= 500 (default 100); quantization scales and biases hidden unless `companions` |
| `tensor_stats` | read | streaming moments and a histogram (`bins` <= 64, default 32) of a weight; quantized weights are dequantized; above `max_elements` (default 4M, cap 64M) evenly spaced rows are sampled and `sampled: true` is set |
| `tensor_slice` | read | a dequantized window of a weight seen as rows of its last logical axis: `row`, `rows` <= 64, `col`, `cols`; at most 4096 values per call |
| `set_sampling_defaults` | control | temperature, top_p, top_k, min_p, presence/frequency/repetition penalties, seed, logit_bias (token id -> bias, clamped to +-100); `reset` restores greedy; unknown fields are an error |
| `clear_prefix_cache` | control | drops prefix snapshots and MLX's buffer cache |
| `toggle` | control | `name` is one of `prefix_cache` (bool), `fused` (bool; enabling is refused if the process came up unfused or an intervention is active), `moe_top_k` (integer, 1..n_experts), `clear_moe_cache`, `ablation` (bool; switches the abliteration sidecar for the base model id and `generate`, needs `serve --ablation FILE`; the `-abliterated` model id is always ablated), `loop_guard` (bool; close reasoning that repeats itself) |
| `add_intervention` | control | `kind` `add` or `steer` (adds `alpha` * vector, alpha default 1) or `ablate` (removes the component along the vector) at `point` `resid_mid` or `resid_post` (default `resid_post`), at one `layer` or at every layer when omitted |
| `clear_interventions` | control | removes all edits and restores the default decode path |

Weights are read from the safetensors files with positional reads, not through the running graph: they work while generation runs and do not allocate MLX memory. MLX affine 2/4/8-bit layouts are decoded with the per-module group size and bits from `config.json` (`quantization` or `quantization_config`; 4 bits, group 64 if the file names none). Weight tools need a checkpoint directory, which `serve --model DIR` provides on the MLX backend.

## Limits and costs

- Any tool result above 1 MiB (1048576 bytes) becomes an error asking for a narrower request.
- Engine-side tools (`runtime_stats`, `traces`, `tokenize`, `probe`, sampling and control tools) go through the same queue as HTTP requests, on the engine thread: a long `probe` delays generation. Engine ops and `generate` time out after 300 s (a timed-out `generate` is cancelled).
- `probe` and any active intervention run the op-by-op (unfused) path. Decode is slower until `clear_interventions`, which restores the fused path if the model came up fused. Adding or clearing an intervention, and the `fused` and `moe_top_k` toggles, clear the prefix cache, since cached states were computed under the old settings.
- Probing allocates activations for the whole prompt; keep prompts short on a large model.

## Intervention vectors

Pass the vector inline (`vector: [...]`, at most 1M = 1048576 numbers). Its length must be the hidden size or a divisor of it. An `add` vector shorter than the residual is tiled across it; an `ablate` vector is normalized (a zero vector is a no-op) and removed from each chunk of that length separately, so a per-stream vector edits every hyper-connection stream on its own. A length that does not divide the hidden size is an error when the edit is applied.

The `path` form loads a file only from `TACHYON_MCP_DATA_DIR`:

- without the variable the path form is refused and the error asks for an inline vector;
- the name is joined to the canonicalized directory, canonicalized again and must stay inside it (no `..`, absolute paths or symlinks leaving the directory);
- the extension must be lowercase `.npy` or `.json`, checked both before and after resolving symlinks;
- `.npy`: little-endian `<f4` or `<f2`, format versions 1 to 3, C order (Fortran order is refused). The shape field is not checked: the data is read as a flat vector;
- `.json`: an array of numbers;
- regular files only, at most 4 MiB + 4 KiB, read with a hard cap, at most 1M values;
- callers get one of two generic errors (refused, or not a readable vector file); the reason is logged on the server.

Anyone who can write into the data directory can swap a file between the check and the read. Keep it owned by the server user.

## Backend neutrality

All engine tools go through `Backend::control`, and graph-based engines expose their extras through the `Introspect` trait. Every `Introspect` method defaults to a refusal ("this backend has no ..."), so a graph that implements only `DecodeGraph` still gets `tokenize`, `traces`, sampling defaults, `generate` and `runtime_stats` at engine level, while `probe`, interventions, toggles, prefix-cache control and ablation work only where the graph implements them. The weight tools do not use the backend at all: they read the checkpoint directory the server was started with. The mock backend echoes every engine op (`{"backend": "mock", "op": ..., "args": ...}`) and streams the prompt back for `generate`, so clients can be tested without a model.

## Verification

- `cargo test -p tachyon-serve --test mcp`: `/mcp` is a 404 unless enabled, bearer 401 for a missing or wrong token, tool list per mode with the read-only refusal naming `--mcp-control`, structured results, control ops relayed to the engine, 4-bit affine dequantization and the weight tools against a synthetic safetensors file.
- `cargo test -p tachyon-serve --lib vectors`: path traversal and absolute paths, symlink escapes, extension rules, truncated or malformed `.npy`.
- `cargo test -p tachyon-serve --test graph_engine`: the control surface over a fake graph (tokenize, sampling defaults, `runtime_stats`, `traces`, probe refusal on a graph without probes), and the `ablation` and `loop_guard` toggles.
- Manual check without a model: `tachyon-cli serve --backend mock --model-id mock --addr 127.0.0.1:9123 --mcp-control`, then point a client (or `tachyon-cli mcp --url http://127.0.0.1:9123/mcp`) at it.
