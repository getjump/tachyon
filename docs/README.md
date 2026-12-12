# tachyon documentation

tachyon is a latency-first LLM inference engine and server in Rust. On Apple
Silicon the math runs in MLX (C++/Metal), the fast path; on Linux, Windows,
Intel Macs and Android a portable backend in plain Rust serves the same model
on the CPU, slower.

It serves OpenAI and Anthropic compatible APIs on `127.0.0.1:9000`, reuses
prompt prefixes across requests, decodes speculatively with exact greedy
output, and keeps to a hard memory budget instead of swapping.

Status: research-grade. One model family is supported end to end,
Qwen4-35B-A3B in the MLX 4-bit format. APIs, flags and on-disk formats can
change between releases.

## Start here

- [Install](INSTALL.md): the engine (CLI), the desktop app, or both, per
  platform.
- [Running](RUN.md): get the model, build or download a release, serve, point a
  client at it.
- [Configuration](CONFIG.md): every flag and environment variable.
- [HTTP API](API.md): endpoints and request fields.
- [Device reports](REPORT.md): measure tachyon on your machine and send us
  the report, so we can tune for that hardware.

## Going deeper

- [Architecture](ARCHITECTURE.md): request path, threading, prefix reuse,
  memory.
- [Backends](BACKENDS.md): the build matrix and how an accelerator backend
  plugs in.
- [Decision records](adr/README.md).

## Project

- [Roadmap](ROADMAP.md)
- Source, issues and releases: <https://github.com/getjump/tachyon>
- Contributing, exactness and benchmark rules: `CONTRIBUTING.md` in the
  repository root.
