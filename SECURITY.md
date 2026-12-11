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

## Releases and CI

- Release archives are built by the release workflow from a `v*` tag, never
  on a developer machine. Each release lists `SHA256SUMS` and carries a
  build-provenance attestation:
  `gh attestation verify <archive> --repo getjump/tachyon`.
- Workflows get a read-only token unless a job needs more, pin every action
  to a commit, and give pull requests from forks no secrets; their runs wait
  for a maintainer's approval. Release jobs restore no caches. The only
  secret, the coding agent's token, is readable only by jobs that run on
  main.

## Reporting

Report vulnerabilities privately through the repository's security advisory
form (Security, then "Report a vulnerability") rather than in a public issue.
