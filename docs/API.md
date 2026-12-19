# HTTP API

`tachyon-cli serve` speaks the OpenAI, Anthropic and Ollama wire formats on
one listener (default `http://127.0.0.1:9000`).

## Endpoints

| endpoint | protocol |
|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions, streaming over SSE with `[DONE]` |
| `POST /v1/completions` | OpenAI legacy completions |
| `POST /v1/responses` | OpenAI Responses, streaming as named SSE events |
| `POST /v1/messages` | Anthropic Messages, streaming as `event:` + `data:` SSE |
| `GET /v1/models`, `GET /v1/models/{id}` | model list and detail |
| `POST /api/chat`, `POST /api/generate` | Ollama chat and generate, streaming as newline-delimited JSON (see [Ollama](#ollama)) |
| `GET /api/tags`, `POST /api/show`, `GET /api/ps`, `GET /api/version` | Ollama model list, model info, loaded models, version |
| `GET /health`, `GET /ready`, `GET /metrics` | liveness, model readiness, metrics (`tachyon_nice_*` series in nice mode, `tachyon_client_*` per client) |
| `GET /nice` | nice mode state: level, reasons, signals, time per level, pauses, sheds; `{"enabled": false}` without nice mode |
| `/mcp` | MCP over streamable HTTP, only with `--mcp` |

A panic on the engine thread, or an engine error that ends it, makes the
server drop the engine (the panic left its caches in an unknown state), write
a crash bundle and reload it with an exponential backoff (1 s doubling, capped
at 30 s). The third crash within five minutes is the last: with the defaults
the engine reloads twice, after 1 s and after 2 s, then stays down. `/ready`
returns 503 with `reason` and a `detail` that says how many crashes, when the
next retry is and the bundle's file name; the panic text and the folder stay
in the server log and the bundle, because `/ready` needs no API key. A model
that fails to load before it ever served (a wrong checkpoint path, a corrupt
shard) is not retried and writes no bundle. `tachyon-cli serve` exits with
status 70 once the engine stays down.

The supervisor does not see a C++ abort (a Metal error raised in a completion
handler, for example) or a kill by the system: the process ends with no
bundle and no reload. Run the server under an outer supervisor (the desktop
app, or launchd with `KeepAlive`) to restart it.

`POST /v1/embeddings` exists for API completeness; the local chat model has no
embedding head, so without an upstream embedding model it answers 400
`invalid_request_error` (`unsupported_endpoint`) instead of returning pooled
hidden states.

## Authentication

On loopback the API is open by default. With `--api-token TOKEN` (or
`TACHYON_API_TOKEN`) every request needs the token, as
`Authorization: Bearer TOKEN` (the API key of OpenAI and Ollama clients) or
`x-api-key: TOKEN` (Anthropic clients); `/health` and `/ready` stay open for
probes. A request without it gets 401 with `WWW-Authenticate: Bearer` and the
error envelope of its protocol: OpenAI `code: "invalid_api_key"`, Anthropic
`authentication_error`, Ollama `{"error": ...}`. `/mcp` takes its own
`--mcp-token`, else this token.

`serve` refuses to listen on any address but loopback without a token. The
listener speaks plain `http`, so the token crosses the network in clear text:
on a network you do not trust, put a tunnel or a TLS proxy in front.

## Models

The server lists the id given by `--model-id` (`qwen4-35b` by default) and
requests must use it. With an ablation sidecar (`--ablation FILE`) it also
lists `<id>-abliterated`, which always applies the sidecar; the plain id
follows `--ablation-default`.

## Requests

- **Sampling.** `temperature`, `top_p`, `top_k`, `min_p`, `seed`,
  `presence_penalty`, `frequency_penalty`, `logit_bias`, `logprobs`. A request
  that sets none of them decodes greedily unless `TACHYON_SAMPLING_DEFAULTS`
  supplies defaults (`docs/CONFIG.md`). An omitted `presence_penalty` or
  `frequency_penalty` takes the engine default (0 without
  `TACHYON_SAMPLING_DEFAULTS`); an explicit `0.0` overrides a configured
  default. Filters apply in this order: `logit_bias`, repetition penalty,
  presence and frequency penalties, temperature, top-k, softmax over the
  top-k, min-p, top-p, then rejection sampling (16 draws, then a weighted
  draw among the allowed candidates, else the best allowed token). Ties in
  ranking break to the lower token id.
- **Token trajectory search (experimental).** On a local MLX Qwen4 or ZAYA
  model, add `"trajectory_width": 4` to `POST /v1/chat/completions` (2 to 8,
  omitted by default). One request, one answer, streaming or not. The
  response header `x-tachyon-trajectory-width` acknowledges the option. Requires
  `n=1`, no tools, structured output, logit bias or penalties, and temperature
  zero or omitted. Search uses greedy scoring instead of sampling defaults.
  If the two leading tokens are within a factor of two in probability, the
  engine tries up to that many distinct next tokens, each with up to three
  greedy continuations. It ranks paths by mean log probability and takes the
  winning first token. The window is at most four tokens, never past the
  output budget, with at most four non-overlapping searches per generation.
  Preview steps use cache marks and rollback, one branch at a time; they do
  not stream, count toward output usage or enter the conversation. The
  `traces` sampling description records width, forks and preview steps.
  This uses host logits, not batching or speculative decoding. It can change
  greedy output and increase latency; likelihood does not verify correctness.
  See [Desktop search](../rust/tachyon-desktop/README.md#search-for-the-next-reply)
  for a client-side alternative that works with cloud providers.
- **Reasoning.** `reasoning_effort` (Chat), `reasoning` (Responses) and
  `thinking` (Messages) switch the template's thinking mode. Where the reasoning
  appears in a Chat Completions response is set by `--reasoning`.
- **Tools.** Tool definitions are rendered into the chat template; tool-call
  markup in the model output comes back as OpenAI `tool_calls` or Anthropic
  `tool_use` blocks. The chat shape follows the checkpoint's architecture:
  Qwen3.5 gets its own template (thinking only when `enable_thinking` is
  set, no developer role) and tool format, and its calls are read back from
  the same `<tool_call><function=...><parameter=...>` XML as Qwen4's; the
  Python-style `True`, `False` and `None` its template prints are typed by
  the tool's schema. Muse Glimmer writes messages (`to=RECIPIENT<|message|>`
  ... `<|eom|>`): a message to `self` is reasoning, to `user` or `commentary`
  the answer, and to any other recipient a call in
  `<atem:function_calls><atem:invoke name="..."><atem:parameter name="...">`
  form, whose values are typed by the tool's schema and keep their exact
  text. Its template has `low`, `medium`, `high` and `xhigh` efforts (the
  other families round `medium` up to `high`), takes a tool result's function
  name from the call its `tool_call_id` answers, and prints today's date (UTC)
  in the system message. Tool results are ordinary messages: `role: "tool"` on
  Chat Completions, `tool_result` blocks (with `is_error`) on Messages.
  Messages takes `tool_choice` `auto`, `any`, `tool` (forces that tool; the
  thinking block is then skipped) and `none`, and
  `disable_parallel_tool_use`; a streamed `tool_use` block opens when its name
  arrives and streams its argument JSON as `input_json_delta` events while
  the model writes it. A call cut by `max_tokens` before its JSON completes
  is left out of a non-streaming message; streamed, it closes with the
  message's `stop_reason: "max_tokens"`. Server tools (a `type` other than
  `custom`) are ignored, and image blocks are refused with 400.
- **Structured output.** `response_format` with a JSON Schema masks sampling
  so the output stays a valid prefix of a conforming document. Supported
  keywords: `type`, `properties`, `required`, `additionalProperties`,
  `items`, `minItems`, `maxItems`, `enum`, `const`, `anyOf`/`oneOf`, `allOf`
  with one member, `nullable` and `$ref` into `#/$defs`, `#/definitions` or
  `#`. `oneOf`
  accepts a document only when exactly one alternative matches. Without
  `strict`, `pattern`, numeric bounds, string lengths, `prefixItems`,
  `uniqueItems`, `not` and `dependentRequired` are ignored; with
  `"strict": true` a schema that uses one of them is rejected with 400
  `invalid_response_format` rather than silently accepting an output that
  may violate it. A schema whose worst case exceeds 16 simultaneous
  alternatives is rejected at compile time. An object with
  `additionalProperties` stops after 256 keys (or the schema's property
  count, if larger) and an array without `maxItems` after 1024 items; a
  request that would go past the cap fails closed with `no token satisfies
  response_format` instead of emitting more.
- **Responses.** `text.format` parses and checks a JSON Schema as Chat does.
  `presence_penalty` and `frequency_penalty` are honoured and must be between
  -2 and 2 (otherwise 400 `invalid_presence_penalty` or
  `invalid_frequency_penalty`). `output_text` and the
  `response.output_text.delta` events carry the answer with the reasoning
  block removed, so think tags never reach the text.
- **Stop and cancel.** Stop sequences end a generation; closing the
  connection cancels it. Messages takes any number of `stop_sequences` and,
  when one ends the message, reports it in `stop_sequence` with
  `stop_reason: "stop_sequence"`.

The engine runs one generation at a time on its owner thread; concurrent
requests wait for it, at most `--max-queue` of them (64 by default). With
`TACHYON_BATCH=1` (docs/CONFIG.md) it decodes several together; requests
waiting for room in the batch count toward `--max-queue`.

## Limits and errors

| status | code | when |
|---|---|---|
| 400 | `invalid_max_tokens` | `max_tokens` (`max_output_tokens` on Responses) above `--max-tokens-limit` (131072 by default) |
| 400 | `context_length_exceeded` | prompt plus `max_tokens` cannot fit the model context; Chat, Messages, Responses and Ollama reject it during validation, before streaming headers. Legacy completions returns the engine's 400 when not streaming (an error event mid-stream otherwise), and the engine checks the rendered prompt again at prefill |
| 400 | `memory_limit_exceeded` | the request's KV at its maximum length (allocated capacity, including prompt headroom and state copies) does not fit the memory limit even alone (with weights, expert cache and prefix snapshots counted); the message names the bytes needed and available. Admission rejects it before prefill; a preempted request can also receive it mid-stream after streaming output if memory cannot fit it even after snapshots above the plan's share are evicted and `shed_memory` runs. See `docs/CONFIG.md`, "Concurrent requests" |
| 400 | `invalid_trajectory_width` | width outside 2 to 8 or incompatible Chat options |
| 400 | `invalid_response_format` | a JSON Schema the structured-output mask cannot follow, or a `strict: true` schema using a keyword it does not enforce |
| 400 | `invalid_presence_penalty`, `invalid_frequency_penalty` | a Responses penalty outside -2 to 2 |
| 400 | `unsupported_endpoint` | `POST /v1/embeddings` without an upstream embedding model |
| 403 | `host_not_allowed`, `origin_not_allowed` | the browser guard refused the request (below) |
| 413 | `request_too_large` | a body larger than `--max-body-mb` (8 MiB by default) |
| 429 | `engine_overloaded` | the queue is full; `Retry-After: 1` |
| 503 | `model_unavailable` | the model is loading, or the engine died; `Retry-After: 1` |

Each error uses the envelope of its protocol: OpenAI `{"error": {...}}`,
Anthropic `{"type": "error", "error": {...}}` (`rate_limit_error` for 429,
`overloaded_error` for 503), Ollama `{"error": "..."}`.
A request cancelled while it waits in the queue never reaches the engine.

If the engine thread panics, the server reports it on stderr, answers every
waiting and later request with 503 `model_unavailable`, and `serve` exits
with status 70, so a supervisor can restart it.

### Browser guard

Without `--api-token` the API has no authentication, so any web page the
user opens could otherwise reach it through the browser. Every route checks
two headers:

- **`Origin`.** A request that carries one is served only when it is a
  loopback page (`http://localhost:*`, `http://127.0.0.1:*`), a local app
  scheme (`app:`, `tauri:`, `vscode-webview:`, `vscode-file:`), the
  server's own origin, or listed with `--allow-origin`. `Origin: null` is
  refused; `file:` is not an app scheme, since a page loaded from disk has
  origin `null`. SDKs, `curl` and agents send no `Origin` and are not
  affected.
- **`Host`** (DNS rebinding). Served: IP literals, `localhost` and
  `*.localhost`, and names given with `--allow-host`. Every other name needs
  listing, this computer's own included: others on the network can answer
  lookups of it (DHCP, mDNS, LLMNR). A request that carries the
  `--api-token` is served under any name, since a page cannot know the token
  and browsers never attach it on their own. A request without a `Host`
  header is refused unless it carries the API token, so nothing reaches the
  API without an authority to check. An authority that contains `@`
  (`127.0.0.1@evil.example`) is never treated as a host. A reverse proxy
  that passes its public name through needs that name in `--allow-host` or
  the token. The desktop app's network share sends requests with a client
  token on under the server's own address, and passes every other request's
  `Host` through for this check.

`*` in either list turns that check off.

Browsers also need CORS to read a cross-origin response. The guard answers a
preflight itself: `OPTIONS` with an allowed `Origin` gets `204` with
`Access-Control-Allow-Origin` echoing that origin, `Access-Control-Allow-Headers`
(`authorization, x-api-key, content-type, x-tachyon-client, x-tachyon-session,
x-tachyon-prefix, mcp-session-id`), `Access-Control-Allow-Methods`
(`GET, POST, DELETE, OPTIONS`), `Access-Control-Max-Age: 600` and
`Vary: Origin`. An allowed response carries the same `Access-Control-Allow-Origin`
and `Vary: Origin`. An `OPTIONS` request without an `Origin` is not a
preflight and goes to the router.

## Clients and metrics

A request may name its client in the `x-tachyon-client` header (printable
ASCII, at most 64 bytes); requests without it count as `default`, and past 64
distinct names further ones count as `other`. A front proxy that
authenticates clients sets it. `GET /metrics` then carries, per client:

| series | kind |
|---|---|
| `tachyon_client_requests_total{client}` | generations finished |
| `tachyon_client_failed_total{client}` | generations that failed or were cut off by the client |
| `tachyon_client_prompt_tokens_total{client}` | prompt tokens |
| `tachyon_client_cached_tokens_total{client}` | prompt tokens served from the prefix cache |
| `tachyon_client_output_tokens_total{client}` | generated tokens |
| `tachyon_client_ttft_ms{client}` | mean time to first token, ms |

The prefix hit rate of a client is cached over prompt tokens. For a backend
without its own instrumentation, `tachyon_ttft_ms`, `tachyon_itl_ms` and
`tachyon_prefix_hit_ratio` are the means over the last 64 generations as the
server measured them. `tachyon_ttft_ms` is absent until a generation finishes
and `tachyon_itl_ms` until one produces two tokens, instead of reading 0.

Two further series are global (no `client` label).
`tachyon_gpu_command_buffer_timeouts_total` counts every GPU
command-buffer timeout seen in prefill
(`kIOGPUCommandBufferCallbackErrorTimeout`, reached when other applications
hold the GPU), including the ones that fail the request.
`tachyon_gpu_timeout_retries_total` counts how many of them were retried:
the failed attempt ends (its half-prefilled state is dropped and the
whole RAM prefix store is cleared, every session's snapshots included:
later requests miss until the store repopulates, and the tombstones say
why; on-disk snapshots are untouched), the same prompt is prefilled again
from scratch with half the chunk, halving again on each further timeout
until the chunk is one token, where the timeout fails the request. Each
retry logs the new chunk size. The configured chunk
(`TACHYON_PREFILL_CHUNK` or the memory plan) is restored after the
request, so a burst of contention does not slow later prefills; snapshots
record the chunk they were computed in and are reused only under a plan
with the same chunk. Only snapshots computed in the configured chunk are
written to disk (a shrunk retry's are not), under that chunk's identity.

## Ollama

Clients that speak only the Ollama API (`OLLAMA_HOST=http://127.0.0.1:9000`)
work against the same model:

- `/api/chat` takes `messages` (with `tool_calls` and `thinking`), `tools`,
  `format` (`"json"` or a JSON Schema), `think` (boolean or a level),
  `stream` (default true) and `options`: `temperature`, `top_p`, `top_k`,
  `min_p`, `seed`, `num_predict` (`-1`/`-2` keep the server default),
  `stop`, `repeat_penalty`, `presence_penalty`, `frequency_penalty`. Other
  options are ignored. Reasoning comes back in `message.thinking`, tool calls
  whole in `message.tool_calls` with object arguments.
- `/api/generate` takes `prompt` and `system` with the same options and
  answers in `response` and `thinking`. `raw`, `suffix` and `images` are
  refused; use `/v1/completions` for raw prompts.
- A model name with the `:latest` tag matches the id without it.
- The model is loaded for the life of the server: `keep_alive` is ignored,
  a request without messages (or with an empty prompt) answers
  `done_reason: "load"` at once, and `/api/ps` lists the model while the
  engine is ready. Sizes and digests are reported as 0 and empty.
- Final objects carry `prompt_eval_count`, `eval_count` and the durations in
  nanoseconds; `load_duration` is 0.

## MCP

`serve --mcp` exposes read-only tools: engine state, caches, weights and
activations, all with bounded output. `--mcp-control` adds tools that change
sampling defaults, caches, runtime switches and steering. Protect the
endpoint with `--mcp-token` (or the API token) when it is reachable by
anything but you.
`tachyon-cli mcp --url http://127.0.0.1:9000/mcp` bridges it to stdio for
clients that only speak MCP over stdio. Tool reference, limits and the
intervention vector rules: `docs/MCP.md`.

## Desktop app

The desktop app (`rust/tachyon-desktop`) adds what other programs need to find
the server and start agents on it. Fields may be added within a version;
removing one or changing what it means raises the version.

**Share.** With Share on the network on, the app listens on all interfaces
(default port 9001) and passes requests to the server, which stays on
loopback. Every API request needs a token, as `Authorization: Bearer <token>` or
`x-api-key: <token>`: the share token from Settings, a client token from
`tachyon-desktop clients add NAME`, or, while coding agents are on, the
separate agent token that may also use `/agent/...`. The proxy sets
`x-tachyon-client` to the client's name (see [Clients and metrics](#clients-and-metrics)) and
serves one request per connection: no keep-alive, no WebSocket. The address
is plain `http`, so share only on a network you trust.

**Discovery.** The app announces `_tachyon._tcp` over mDNS under its own
host name, `tachyon-<host>.local`, with these TXT records:

| key | value |
|---|---|
| `v` | `1`, the version of the share; absent on older apps |
| `path` | API prefix, `/v1` |
| `model` | model id |
| `auth` | `bearer`: requests need a token |

**Phone page.** `GET` and `HEAD` of exactly `/`, `/mobile.css`, `/mobile.js`,
`/tokens.css`, `/chat.css`, `/chat-core.js`, `/agent-core.js`, `/composer.js`, `/toast.js`, `/voice.js`, `/voice.css`, `/cloud-ui.js`, `/realtime.js`, `/agent.css`, `/icon.png`
and `/favicon.ico` are answered
without a token, on the share listener only. They are fixed files built into
the app: no secrets, no per-installation data, nothing read from disk, no
other path. The page sends the API requests above with the token it keeps in
`localStorage`. The QR link and the phone page carry the share token only;
the agent token is shown in Settings and never reaches the link, so scanning
the QR code grants chat, not the right to start agents on the computer. It is
answered with a `Content-Security-Policy` that allows
only its own files and this origin, and `Referrer-Policy: no-referrer`.
Connections that have not shown a token yet are limited (128 at once, 16
from one address) and must send their request head within 10 seconds.

**Token in the link.** The QR code in Settings encodes
`http://<address>:<port>/#token=<token>`. The token travels in the fragment,
which a browser does not send, and never in the query string: the page reads
it once, stores it and removes it from the address bar, and a query string is
ignored. A pasted token works as well; the token is also shown next to the
code.

**Agents.** `tachyon-desktop agents --json` prints the ACP agents that run on
this server, for an ACP host to start: an editor, [Tern](https://stencil.so/tern)
(Stencil's native terminal with agent chats over ACP, in closed beta) or a
gateway that serves a phone. The app must be running.

```json
{
  "version": 1,
  "server": { "url": "http://127.0.0.1:9000/v1", "model": "qwen4-35b" },
  "agents": [
    {
      "id": "tachyon-omp",
      "name": "omp (tachyon)",
      "protocol": "acp",
      "command": "/usr/local/bin/omp",
      "args": ["--mode", "acp", "--model", "tachyon/qwen4-35b"],
      "env": { "PI_CODING_AGENT_DIR": "<app data>/agents/omp" },
      "mcpServers": [
        { "type": "http", "name": "tachyon", "url": "http://127.0.0.1:9000/mcp", "headers": [] }
      ],
      "launcher": "<app data>/agents/acp/tachyon-omp"
    }
  ],
  "missing": ["Claude Code: no ACP adapter. ..."]
}
```

| field | meaning |
|---|---|
| `version` | `1` |
| `server.url`, `server.model` | the API address and model the agents use |
| `agents[].id` | stable id: `tachyon-omp`, `tachyon-claude` |
| `agents[].name` | display name |
| `agents[].protocol` | `acp`: the program speaks ACP over stdio |
| `agents[].command`, `args` | the program to start and its arguments |
| `agents[].env` | variables to add to the environment, all strings |
| `agents[].mcpServers` | MCP servers to pass in ACP's `session/new`, in ACP's shape: the server's own `/mcp` when it runs with `--mcp` or `--mcp-control` (with an `Authorization` header when it has `--mcp-token`), else empty. An `http` server goes only to an agent whose `initialize` answer has `mcpCapabilities.http`; the app's own Agent page does that |
| `agents[].launcher` | macOS and Linux: a script that sets `env` and starts `command` with `args`, then the arguments the host adds; for hosts that cannot set variables per agent |
| `missing` | a note, for people, on each agent that cannot run here |

- omp runs in ACP mode with a profile the app writes to its data folder when
  it prints the list.
- Claude Code runs through its ACP adapter: `claude-agent-acp` on `PATH`
  (`npm i -g @agentclientprotocol/claude-agent-acp`), else the copy Tern
  installs, started with `node`.
- `env` holds the API key the server expects: `local` for this computer, a
  share or client token for a remote server. Keep the output private. The
  launchers hold it too, so they are readable and runnable only by their
  owner; the command rewrites them on every run and removes the launchers of
  agents it no longer lists.
- For a server the app did not start, the command refuses unless given
  `--trust-foreign`, as opening an agent asks first.
- Without `--json` the command prints each agent as a shell command line.
- Per-agent setup and snippets for Claude Code, Codex, OpenCode, omp, Aider
  and editors: [Coding agents](CODING-AGENTS.md).

**Coding agents over the share.** With Coding agents on under Share on the
network, the share listener also answers `/agent/...`: the window's Agent
page, for the phone app and the phone page. These requests run omp or Claude
Code on this computer, inside the Agents page's working folder (a client may
name a subfolder); a folder outside it is refused rather than replaced. The
agent reads, writes and runs commands there. The Tachyon agent
(`tachyon-builtin`) runs inside the app instead, with the server's model or a
cloud model picked on this computer, whose key stays in the app; it works on files in the folder,
asks before it changes one, and gets no screen tools through the share. Its
keys are above 1048576, and it also writes `status` and `note` events, as the
phone's own agent below does. So only the agent token is let in: not the
share token the QR link carries, not a client token, not loopback without a
token, and nothing while coding agents are off; anything else gets `403`.
The requests never reach the server. Bodies are JSON, at most 256 KiB; errors
are `{"error": {"message", "type"}}` with status `400`, `403`, `404` or
`413`.

| request | body or query | answer |
|---|---|---|
| `GET /agent/agents` | | `{agents: [{id, name}], missing: [string], cwd}`: the agents that can run, notes on the others, the default folder |
| `GET /agent/sessions` | | `[{key, agent, name, cwd, title, started, busy, ended}]`, newest first: every open session, whoever opened it |
| `POST /agent/open` | `{agent, cwd?}` | `{key, confirm, info, cwd}`. Starts a stopped server first and waits for the model. `cwd` is resolved inside the Agents working folder. `confirm` set, nothing started: the server was not started by the app, and a remote launch never passes trust, so it does not proceed |
| `GET /agent/events` | `?key=K&after=N` | `{events, next, gap, busy, ended}`: events numbered `N` and up, waiting up to 25 s for one. Ask again with `after=next`. `gap`: older events were dropped (50,000 are kept) |
| `POST /agent/prompt` | `{key, text}` | `{}`; one message at a time |
| `POST /agent/answer` | `{key, id, option}` | `{}`; `option` is an `optionId` of the question, null declines |
| `POST /agent/cancel` | `{key}` | `{}`; declines open questions and stops the turn |
| `POST /agent/option` | `{key, option, value}` | the session's config options after the change |
| `POST /agent/close` | `{key}` | `{}`; stops the agent and its commands |

Events, by `kind`: `opened` (first: `info.agent` and `info.session` with its
`configOptions`), `prompt` (`text`), `update` (an ACP `session/update` as
`update`, less tool calls' `rawOutput`), `permission` (`id`, `toolCall`,
`options`), `answered` (`id`, `option`), `turn` (`stopReason` and `usage`,
or `error`; `ms`, how long the turn took, and `at`, Unix seconds when it
ended) and `exit` (`code`, `stderr`: the agent stopped). A session ends
with the app, and with `close`.

The Android app's own agent, on the phone's model, answers the same calls and
writes the same events inside the app (no HTTP), and two more: `status`
(`text`: what it does now, such as loading the model; empty when done) and
`note` (`level`, `text`: such as an MCP server that did not answer). After
each model call it sends a `usage_update` (`used`: tokens the call held,
`size`: the context), and its `turn` `usage` counts `inputTokens` (prompt
tokens read, those from the cache left out) and `outputTokens` over the
turn. Its `run_js` tool calls have kind `execute`. Its
`open` also takes `mcp` (MCP server lines, `URL [token]`), `now` (the
phone's local time, for the system prompt) and `thinking` (the level the
session starts at; `off` when left out), and `pet: true` opens a session of
Tachy, the bubble over other apps, with the screen tools; its entry in
`sessions` has `pet: true`. Its config options are `model` (category `model`:
the models downloaded on the phone, by id; setting it switches the phone's
model for every session, which each hear as a `config_option_update`, and
fails while an answer runs) and `thinking` (category `thought_level`: `off`,
`low`, `medium` or `high`). See the desktop app's README, "Phone agent" and
"Tachy".

## Example

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"qwen4-35b","stream":true,
       "messages":[{"role":"user","content":"Name three prime numbers."}],
       "max_tokens":64}'
```
