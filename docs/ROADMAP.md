# Roadmap

This is the direction, not a schedule. Work is tracked as GitHub issues
grouped into milestones; an item moves when it has a number behind it, not
when it is merged. Proposals are welcome as issues.

## 0.1: first public release

- Prebuilt archives for Apple Silicon (MLX and CPU backends) and for Linux,
  Windows and Intel Macs (CPU backend), with checksums and build provenance.
- Documentation site, contribution guide, issue and pull request templates.
- One model family end to end: Qwen4-35B-A3B, MLX 4-bit.

## Next

- **Getting started in one command.** Fetch a model by name, print the memory
  plan before loading, and check the machine (`pull`, `run`, `doctor`).
- **More model families.** A chat template and golden logits per family; an
  unknown family fails to load instead of producing wrong output.
- **Serving several requests at once.** Paged KV cache with copy-on-write
  prefix sharing, small-batch decode for 2 to 16 sequences, quantized KV that
  still batches, and admission that never swaps.
- **Determinism.** An opt-in mode where batch size, chunking and prefix reuse
  do not change the tokens.
- **Hardening.** A sandboxed chat-template renderer and fuzzed model-file
  parsers.
- **Published benchmarks.** A reproducible table at concurrency 1, 2, 4 and 8
  with p50 and p99 latency, energy per token and sustained (thermal) numbers,
  measured by the rules in `CONTRIBUTING.md`.

## Later

- **Accelerator backends** on the portable kernel interface: CUDA, ROCm,
  Vulkan (`docs/BACKENDS.md` lists what such a backend has to show).
- **Desktop app**: signed and notarized builds with updates.
- **Formats**: GGUF K-quants and 4-bit floating-point formats served natively.
- **Several machines**: tensor parallelism, with measured scaling only.

## Not planned

Training, fine-tuning, mobile, a model hub, and Python at runtime.
