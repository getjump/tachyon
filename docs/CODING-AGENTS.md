# Coding agents

tachyon speaks the OpenAI, Anthropic and Ollama wire formats from one
listener, so a coding agent talks to it through the provider settings it
already has; tachyon installs nothing into the agent. The desktop app
(`rust/tachyon-desktop`) writes those settings, opens agents in a terminal
with the environment set for one session, and lists the ACP agents it can
hand to an editor.

This page covers the agents that are wired up today, the snippets to copy
when the app is not used, and the checks that show an integration works.
The app's Integrations page generates the same snippets with the server's current
address, model and key; the code behind it is
`rust/tachyon-desktop/src/agents.rs`. Endpoints and request fields are in
[HTTP API](API.md).

## Endpoints

| client speaks | base URL | model |
|---|---|---|
| OpenAI Chat Completions | `http://127.0.0.1:9000/v1` | the id from `--model-id`, `qwen4-35b` by default |
| OpenAI Responses | `http://127.0.0.1:9000/v1` | same |
| Anthropic Messages | `http://127.0.0.1:9000` | same |
| Ollama | `OLLAMA_HOST=http://127.0.0.1:9000` | same |

On loopback the API needs no token. With `--api-token` (or
`TACHYON_API_TOKEN`), OpenAI clients send it as the API key
(`Authorization: Bearer`), Anthropic clients as `x-api-key`, and the Ollama
routes read it from the same header. The snippets below use `local`, the
placeholder the app writes for a server without a token; replace it with the
token for a server that needs one.

Every generation runs on one engine thread. Requests wait in a queue
(`--max-queue`, 64 by default), and past that they get 429 with
`Retry-After`. With `TACHYON_BATCH=1` the engine decodes concurrent requests
together, each getting the tokens it would get alone; `TACHYON_BATCH_MAX`
(4 by default) caps how many. A request whose `max_tokens` (`max_output_tokens`
on Responses) is above `--max-tokens-limit` (131072 by default) is refused.

Tool definitions and tool calls work on the Chat Completions, Messages and
Ollama routes. The Responses route does not take tools yet: a request with
`tools` gets 400 with code `tools_not_supported` (see Codex CLI below).
Prompt-prefix reuse is on by default, so an agent's repeated system prompt is
prefilled once. Two headers on the Chat Completions and Ollama routes tell the
server whether a request is a main turn or a side request (a title or a
composer prediction): `x-tachyon-prefix: main` or `read` says it directly, and
an `x-tachyon-session` id containing `:side:` marks a side request (omp sends
its session id this way). A side request may hit the prefix cache but stores
no snapshot, and a main turn's new tip replaces the one it extended. Without
either header the request declares nothing.

## Agents the app sets up

| agent | wire | what the app points at the server |
|---|---|---|
| Claude Code | Anthropic Messages | `ANTHROPIC_*` variables, unset `ANTHROPIC_API_KEY`, passed with `--settings` |
| Codex CLI | OpenAI Responses | `-c` provider flags for one session, or a `config.toml` snippet; agent turns with tools are refused until the Responses route takes tools |
| OpenCode | OpenAI Chat | `OPENCODE_CONFIG_CONTENT` for one session, or `opencode.json` |
| [omp](https://omp.sh) (a terminal coding agent from Stencil Labs) | OpenAI Chat | a profile folder in `PI_CODING_AGENT_DIR`, or the user's own `models.yml` |
| Aider | OpenAI Chat | `OPENAI_API_BASE`, `OPENAI_API_KEY` |
| Continue, Zed, Cline, Roo, other OpenAI-compatible clients | OpenAI Chat | base URL, key and model pasted into their settings |

Agents are opened from a terminal window (Settings, `terminal`). The
launcher exports the variables and starts the program, and the app starts a
stopped local server first. It does not edit the agent's config for that
session.

**ACP.** `tachyon-desktop agents --json` prints the ACP agents that run on
this server for any ACP host: omp in `--mode acp` with the app's profile, and
Claude Code through `claude-agent-acp` on `PATH` (or the adapter that [Tern](https://stencil.so/tern), Stencil's native terminal
with agent chats over ACP, installs from its Agents page, run with `node`; Tern
is in closed beta, so this applies only if you have it; `npm i -g @agentclientprotocol/claude-agent-acp`
installs the adapter). The app must be running; the JSON document and
each field are described in [HTTP API](API.md#desktop-app), under "Agents".
Without `--json` the command prints each entry as a shell command line. For
a server the app did not start, a launch asks first and `agents` refuses
unless given `--trust-foreign`. The same entries are added to Tern by Add to
Tern.

The launchers the command writes to the app data folder hold the API key, so
they are readable and runnable only by their owner and are rewritten on every
run. The command removes the launchers of agents it no longer lists.

## Claude Code

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:9000
export ANTHROPIC_AUTH_TOKEN=local
export ANTHROPIC_MODEL=qwen4-35b
export ANTHROPIC_DEFAULT_OPUS_MODEL=qwen4-35b
export ANTHROPIC_DEFAULT_SONNET_MODEL=qwen4-35b
export ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4-35b
export CLAUDE_CODE_SUBAGENT_MODEL=qwen4-35b
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
unset ANTHROPIC_API_KEY
claude
```

The base URL has no `/v1`: the Anthropic client appends `/v1/messages`. Every
model tier, the subagent model included, points at the local model, and
`ANTHROPIC_API_KEY` is unset so a key from the shell cannot take over.
`CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC` keeps Claude Code from calling
Anthropic for telemetry. The app exports the same block and also passes it as
`--settings`, so an `env` block in the user's own settings cannot send the
session elsewhere.

## Codex CLI

`~/.codex/config.toml` (or `$CODEX_HOME/config.toml`):

```toml
model_provider = "tachyon"
model = "qwen4-35b"

[model_providers.tachyon]
name = "tachyon"
base_url = "http://127.0.0.1:9000/v1"
wire_api = "responses"
env_key = "TACHYON_API_KEY"
```

With `env_key`, export `TACHYON_API_KEY=local` before starting `codex`. For a
one-off session the provider can be passed instead, leaving `config.toml`
untouched:

```bash
TACHYON_API_KEY=local codex \
  -c 'model_provider="tachyon"' \
  -c 'model="qwen4-35b"' \
  -c 'model_providers.tachyon.name="tachyon"' \
  -c 'model_providers.tachyon.base_url="http://127.0.0.1:9000/v1"' \
  -c 'model_providers.tachyon.wire_api="responses"' \
  -c 'model_providers.tachyon.env_key="TACHYON_API_KEY"'
```

The provider uses the Responses API (`wire_api = "responses"`), which the
server serves at `/v1/responses`. That route does not take tool definitions
yet and answers a request with `tools` with 400 `tools_not_supported`. Codex
sends tool definitions with its agent requests, so those fail with this
provider until the route gains tool support; use Claude Code, OpenCode, omp or
Aider for agent work meanwhile.

## OpenCode

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "tachyon": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "tachyon",
      "options": {
        "baseURL": "http://127.0.0.1:9000/v1",
        "apiKey": "local"
      },
      "models": {
        "qwen4-35b": { "name": "qwen4-35b" }
      }
    }
  },
  "model": "tachyon/qwen4-35b"
}
```

For one session the app passes the same document in
`OPENCODE_CONFIG_CONTENT`, so `opencode.json` is untouched. Update that file
instead to make the choice permanent. To give OpenCode the MCP tools, add a
remote entry for `http://127.0.0.1:9000/mcp`:

```json
"mcp": {
  "tachyon": {
    "type": "remote",
    "url": "http://127.0.0.1:9000/mcp",
    "enabled": true
  }
}
```

Add `"headers": { "Authorization": "Bearer <mcp-token>" }` when the endpoint
uses a token.

## omp

omp reads a provider map from `models.yml` in its profile folder:

```yaml
providers:
  tachyon:
    baseUrl: http://127.0.0.1:9000/v1
    api: openai-completions
    auth: none
    models:
      - id: qwen4-35b
        name: qwen4-35b (tachyon)
        api: openai-completions
        reasoning: true
        input: [text]
        supportsTools: true
        cost:
          input: 0
          output: 0
          cacheRead: 0
          cacheWrite: 0
        contextWindow: 32768
        maxTokens: 8192
        compat:
          sessionHeader: x-tachyon-session
```

Save it in a profile folder and start omp with that folder:

```bash
PI_CODING_AGENT_DIR="$HOME/.omp/tachyon" omp --model tachyon/qwen4-35b
```

The app keeps its own profile in its data folder (`agents/omp`) until
Make default adds the provider to the user's profile; the repository carries
a sample profile in `harness/omp/`, pointed at the on-demand proxy on port
9010 for a server started by `harness/ondemand/install.sh`, and at port 9000
for a server started by hand (change `baseUrl` in `harness/omp/models.yml`).
For a server that needs a token, the app writes `apiKey: <token>` in place of
`auth: none`. `compat.sessionHeader` sends omp's session id as
`x-tachyon-session`, which marks side requests as described under
[Endpoints](#endpoints).

## Aider

```bash
export OPENAI_API_BASE=http://127.0.0.1:9000/v1
export OPENAI_API_KEY=local
aider --model openai/qwen4-35b
```

Aider speaks the OpenAI Chat Completions API; `openai/` in the model name
selects that provider.

## Editors and other clients

Continue (`config.yaml`):

```yaml
models:
  - name: tachyon
    provider: openai
    model: qwen4-35b
    apiBase: http://127.0.0.1:9000/v1
    apiKey: local
```

Zed (`settings.json`):

```json
"language_models": {
  "openai_compatible": {
    "tachyon": {
      "api_url": "http://127.0.0.1:9000/v1",
      "available_models": [{ "name": "qwen4-35b", "max_tokens": 32768 }]
    }
  }
}
```

Cline, Roo and any other OpenAI-compatible client:

```text
Provider: OpenAI Compatible
Base URL: http://127.0.0.1:9000/v1
API key: local
Model: qwen4-35b
```

## MCP tools

`serve --mcp` exposes the introspection tools at `/mcp` over streamable HTTP;
`--mcp-control` adds the tools that change runtime state. Without `--mcp`,
`/mcp` is a 404. Tool reference, auth and limits: [MCP](MCP.md).

Claude Code:

```bash
claude mcp add --transport http tachyon http://127.0.0.1:9000/mcp
```

Codex:

```bash
codex mcp add tachyon --url http://127.0.0.1:9000/mcp
```

Both take `--header "Authorization: Bearer <token>"` and
`--bearer-token-env-var TACHYON_MCP_TOKEN` respectively when the endpoint
uses a token. Clients that only start stdio servers use the bridge:

```json
{
  "mcpServers": {
    "tachyon": {
      "command": "tachyon-cli",
      "args": ["mcp", "--url", "http://127.0.0.1:9000/mcp"]
    }
  }
}
```

Add `"--token", "<token>"` to `args` for a token-protected endpoint. The
desktop app writes this block for Claude Desktop and Cursor with the resolved
`tachyon-cli` path.

## Making it the default, and undoing it

Make default in the app writes the server into the agent's own config after a
confirmation:

| agent | file |
|---|---|
| Claude Code | `~/.claude/settings.json`, its `env` block |
| Codex CLI | `$CODEX_HOME/config.toml`, else `~/.codex/config.toml`; top-level `model_provider` and `model`, plus a `[model_providers.tachyon]` table between marker comments |
| OpenCode | `opencode.json` in its config folder (`$XDG_CONFIG_HOME/opencode`, else `~/.config/opencode`); a file with comments is left alone and the snippet is shown instead |
| omp | `models.yml` in `$PI_CODING_AGENT_DIR`, else `~/.omp/agent`, between marker comments |

Each change keeps the original file as `<file>.before-tachyon` (written once),
leaves the file readable only by its owner, and records the values it
replaced. Disconnect puts them back and leaves edits made afterwards alone.
Codex lines it replaces are commented out and return on disconnect; its
`[model_providers.tachyon]` table carries an `http_headers` line with the
token when the server needs one. For omp, a `tachyon` provider of the user's
own is commented out until disconnect, and disconnect restores the `default`
role only while it still names tachyon.
Until omp is connected, its entry runs with the app's separate profile.

Make default is refused for a server the app did not start. A launch asks
before pointing an agent at such a server.

The app's Coding agents profile sets
`TACHYON_SAMPLING_DEFAULTS='{"temperature":1.0,"top_p":0.95,"top_k":20}'`;
on Apple Silicon it also sets `TACHYON_PREFIX_BUDGET=196608`,
`TACHYON_IDLE_CLEAR_CACHE=1` and `TACHYON_CACHE_LIMIT_MB=256`.

## Verification

Start the server (`tachyon-cli serve`, or Start in the app), then check each
wire format the agent will use.

```bash
# the model the server lists
curl -s http://127.0.0.1:9000/v1/models

# OpenAI Chat Completions
curl -s http://127.0.0.1:9000/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"qwen4-35b","messages":[{"role":"user","content":"Say hi in one word."}],"max_tokens":16}'

# Anthropic Messages
curl -s http://127.0.0.1:9000/v1/messages \
  -H 'content-type: application/json' \
  -H 'x-api-key: local' \
  -H 'anthropic-version: 2023-06-01' \
  -d '{"model":"qwen4-35b","max_tokens":16,"messages":[{"role":"user","content":"Say hi in one word."}]}'

# OpenAI Responses
curl -s http://127.0.0.1:9000/v1/responses \
  -H 'content-type: application/json' \
  -d '{"model":"qwen4-35b","input":"Say hi in one word.","max_output_tokens":16}'
```

Each answer carries the model's text; a 400 naming the model means the
request's `model` does not match `--model-id`, and 401 means the request is
missing the API token.

Then start the agent with the snippet for its wire format and ask one
question. A request the agent sends without an `x-tachyon-client` header
counts as `default`, so the counter moves once the agent talks to the server:

```bash
curl -s http://127.0.0.1:9000/metrics | grep 'tachyon_client_requests_total{client="default"}'
```

For ACP hosts, check the listing while the app is running:

```bash
tachyon-desktop agents --json
```

It must name the server the app points at and list omp and Claude Code (or
explain in `missing` why one cannot run here). On macOS and Linux, each
`launcher` path it names must exist and be executable.

For MCP, `curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:9000/mcp`
prints `404` unless the server was started with `--mcp`; with `--mcp` on,
use `tachyon-cli mcp --url http://127.0.0.1:9000/mcp` and the endpoint's tool
list.
