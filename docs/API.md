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
| `GET /health`, `GET /ready`, `GET /metrics` | liveness, model readiness, metrics |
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

## Shared on the network

The desktop app (`rust/tachyon-desktop/README.md`) can share a server on the
local network. The listener it opens is not the server: it checks a share
token and passes requests on to the server, which stays on loopback.

- **Token.** `Authorization: Bearer <token>` or `x-api-key: <token>`. A request
  without it gets `401` with a JSON error body. The token is checked on every
  request: the proxy asks the server to close the connection after one
  answer, so a connection never carries a later request past the check.
- **Announcement.** `_tachyon._tcp` over mDNS, with the TXT records `path`
  (`/v1`), `model` and `auth` (`bearer`). The token is not announced.
- **Phone page.** `GET` and `HEAD` of exactly `/`, `/mobile.css`, `/mobile.js`,
  `/tokens.css`, `/chat-core.js`, `/icon.png` and `/favicon.ico` are answered
  without a token. They are fixed files built into the app: no secrets, no
  per-installation data, nothing read from disk, no other path. The page
  sends the API requests above with the token it keeps in `localStorage`.
  It is answered with a `Content-Security-Policy` that allows only its own
  files and this origin, and `Referrer-Policy: no-referrer`.
- **Token in the link.** The address that the desktop app shows as a QR code
  is `http://<host>:<port>/#token=<token>`. The token travels in the
  fragment, which a browser does not send, and never in the query string:
  the page reads it once, stores it and removes it from the address bar, and
  a query string is ignored. A pasted token works as well.

## Example

```bash
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"qwen4-35b","stream":true,
       "messages":[{"role":"user","content":"Name three prime numbers."}],
       "max_tokens":64}'
```
