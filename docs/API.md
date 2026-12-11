# HTTP API

`tachyon-cli serve` speaks the OpenAI and Anthropic wire formats on one
listener (default `http://127.0.0.1:9000`).

## Endpoints

| endpoint | protocol |
|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions, streaming over SSE with `[DONE]` |
| `POST /v1/completions` | OpenAI legacy completions |
| `POST /v1/responses` | OpenAI Responses, streaming as named SSE events |
| `POST /v1/messages` | Anthropic Messages, streaming as `event:` + `data:` SSE |
| `GET /v1/models`, `GET /v1/models/{id}` | model list and detail |
| `GET /health`, `GET /ready`, `GET /metrics` | liveness, model readiness, metrics (`tachyon_nice_*` series in nice mode) |
| `GET /nice` | nice mode state: level, reasons, signals, time per level, pauses, sheds; `{"enabled": false}` without nice mode |
| `/mcp` | MCP over streamable HTTP, only with `--mcp` |

`POST /v1/embeddings` exists for API completeness; the local chat model has no
embedding head and answers with an error.

## Models

The server lists the id given by `--model-id` (`qwen4-35b` by default) and
requests must use it. With an ablation sidecar (`--ablation FILE`) it also
lists `<id>-abliterated`, which always applies the sidecar; the plain id
follows `--ablation-default`.

## Requests

- **Sampling.** `temperature`, `top_p`, `top_k`, `min_p`, `seed`,
  `presence_penalty`, `frequency_penalty`, `logit_bias`, `logprobs`. A request
  that sets none of them decodes greedily unless `TACHYON_SAMPLING_DEFAULTS`
  supplies defaults (`docs/CONFIG.md`).
- **Reasoning.** `reasoning_effort` (Chat), `reasoning` (Responses) and
  `thinking` (Messages) switch the template's thinking mode. Where the reasoning
  appears in a Chat Completions response is set by `--reasoning`.
- **Tools.** Tool definitions are rendered into the chat template; tool-call
  markup in the model output comes back as OpenAI `tool_calls` or Anthropic
  `tool_use` blocks. Tool results are ordinary messages.
- **Structured output.** `response_format` with a JSON Schema masks sampling
  so the output stays a valid prefix of a conforming document. Supported
  keywords: `type`, `properties`, `required`, `additionalProperties`,
  `items`, `minItems`, `maxItems`, `enum`, `const`, `anyOf`/`oneOf`, `allOf`
  with one member. `pattern`, numeric bounds and string lengths are not
  enforced.
- **Stop and cancel.** Stop sequences end a generation; closing the
  connection cancels it.

The engine runs one generation at a time on its owner thread; concurrent
requests wait for it.

## MCP

`serve --mcp` exposes read-only tools: engine state, caches, weights and
activations, all with bounded output. `--mcp-control` adds tools that change
sampling defaults, caches, runtime switches and steering. Protect the
endpoint with `--mcp-token` when it is reachable by anything but you.
`tachyon-cli mcp --url http://127.0.0.1:9000/mcp` bridges it to stdio for
clients that only speak MCP over stdio. Tool reference, limits and the
intervention vector rules: `docs/MCP.md`.

## Example

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"qwen4-35b","stream":true,
       "messages":[{"role":"user","content":"Name three prime numbers."}],
       "max_tokens":64}'
```
