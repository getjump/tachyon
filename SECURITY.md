# Security

tachyon is a local inference server. Its defaults assume one trusted user on
one machine:

- `serve` listens on `127.0.0.1:9000`. Without `--api-token` the API has no
  authentication: any process that can reach the port can use the model.
  `serve` refuses an address other than loopback without a token; the token
  crosses the network in clear text, so on a network you do not trust put a
  tunnel or a TLS proxy in front (`docs/API.md`, "Authentication").
- Web pages the user opens are kept out by a browser guard on every route: a
  request with an `Origin` header is served only from loopback pages, local
  app schemes, the server's own origin or `--allow-origin`, and only `Host`
  names that are IP literals, loopback or listed with `--allow-host` are
  answered (DNS rebinding). Others on the network can answer lookups of any
  other name, this computer's own included (DHCP, mDNS, LLMNR). A request
  that carries the `--api-token` is answered under any name, since a page
  cannot know the token. `*` turns a check off; do that only behind
  authentication (`docs/API.md`, "Browser guard").
- Request size is bounded: body size (`--max-body-mb`), `max_tokens`
  (`--max-tokens-limit`) and waiting requests (`--max-queue`, then 429).
- `/mcp` is off unless `--mcp` is given. On a non-loopback address the server
  refuses to start it without `--mcp-token`. It checks the `Host` header as a
  DNS-rebinding guard; `--mcp-host` adds accepted names.
- `--mcp-control` lets MCP clients change sampling defaults, caches, runtime
  switches and steering vectors of the running model. Give it only to clients
  you trust as much as yourself.
- Steering tools read vector files only from `TACHYON_MCP_DATA_DIR`.
- `tachyon-cli worker` listens on `127.0.0.1:9101` by default. Head and workers
  open every connection with a Noise handshake keyed by `TACHYON_MESH_TOKEN`
  (the token is never sent) and encrypt and authenticate all traffic after it
  with AES-256-GCM; the head, every worker and `mesh-ping` refuse to start
  without a token, loopback included. Use a long random token: a recorded handshake allows offline guessing
  (`docs/MESH.md`).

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
