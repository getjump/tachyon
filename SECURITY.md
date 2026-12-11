# Security

tachyon is a local inference server. Its defaults assume one trusted user on
one machine:

- `serve` listens on `127.0.0.1:9000`. The OpenAI and Anthropic endpoints have
  no authentication; any process that can reach the port can use the model.
  Put an authenticating proxy in front before exposing it to a network.
- `/mcp` is off unless `--mcp` is given. On a non-loopback address the server
  refuses to start it without `--mcp-token`. It checks the `Host` header as a
  DNS-rebinding guard; `--mcp-host` adds accepted names.
- `--mcp-control` lets MCP clients change sampling defaults, caches, runtime
  switches and steering vectors of the running model. Give it only to clients
  you trust as much as yourself.
- Steering tools read vector files only from `TACHYON_MCP_DATA_DIR`.

Report vulnerabilities privately through the repository's security advisory
form rather than in a public issue.
