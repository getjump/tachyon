# Architecture

## Request path

```text
HTTP client
  -> tachyon-serve   axum router, protocol adapters (Chat, Completions,
                     Responses, Messages, Embeddings), SSE, MCP
  -> Backend trait   protocol-neutral GenerateRequest -> stream of Deltas
  -> engine thread   GraphEngine: owns the model, sampling, structured
                     output, stop sequences, cancellation, loop guard
  -> ModelGraph      tachyon-engine: decode loop, prefill chunks, prefix
                     snapshots, speculative rounds
  -> Model           tachyon-model: Qwen4 graph, loader, tokenizer
  -> tachyon-mlx     cxx bridge into MLX C++ and custom Metal kernels
```

Adapters only translate wire formats; everything below the `Backend` trait is
protocol-neutral. The diagram shows the MLX backend; the portable backend
(`tachyon-portable`) and the mesh head (`tachyon-mesh`) run behind the same
engine thread, and `--backend mock` implements the trait without a model. Model output goes through one streaming parser that splits
the reasoning block from the answer and turns Qwen tool-call markup into
protocol tool calls.

## One owner thread

MLX handles are `!Send`, so the model is built, used and dropped on one
dedicated thread. HTTP handlers exchange plain data with it over channels:
generations stream deltas back, control operations (the MCP tools) queue
behind running generations and return JSON. Token ids are the only thing that
crosses back from the graph. The delta channel is unbounded so the engine
never waits for a client, but the receiving stream counts deltas it has not
polled yet: at 4096 queued deltas the request is cancelled with an error
instead of buffering a stalled client's whole generation. Control operations
count against the same `--max-queue` admission as generations, so an MCP call
cannot jump ahead of waiting requests. The reasoning and the measured costs
behind this choice are in `docs/adr/0002-execution-model.md`.

## Decode step

- One commit per decode step, with `async_eval` so the wait overlaps the next
  step's graph construction.
- Sampling runs in the graph; only the chosen token id is read back.
- MLX command-buffer caps are set before MLX initializes (`docs/CONFIG.md`);
  set later they would be ignored.
- Prefill commits per chunk; the chunk is the scheduling unit. In a batch, a
  scheduler step advances one chunk and decodes the running requests between
  chunks.

## Prefix reuse

After a prefill the engine keeps snapshots of the model state at chunk
boundaries. A new prompt that extends a stored prefix restores the snapshot
and prefills only the tail. Attention KV lives in fixed 256-token blocks in a
per-layer slab; each sequence holds a block table and each physical block a
reference count. Cloning a cache or restoring a snapshot takes references on
the existing blocks, so sessions that share a prompt prefix share its blocks,
and the first write to a shared block copies it (copy-on-write). A snapshot
therefore stores only the blocks its prefix holds and shares them with the
live cache and other snapshots. Freed blocks return to the pool; a pool whose
slab is much larger than its live blocks plus reservations compacts its live
rows and shrinks the slab, so a short snapshot does not keep a long sibling's
capacity allocated. Reservations are summed across the caches sharing a pool.
Snapshots live in RAM (a few slots, bounded by a token budget) and optionally
on disk, keyed by the checkpoint, the ablation sidecar and every switch that
changes numerics. A mapped disk restore copies KV into fixed blocks and
evaluates the copy before dropping the mapping; the other mapped arrays keep
the mapping themselves.

Decode attention reads the sequence's block table directly in the attention
kernel, for both dense and sparse attention; batched decode runs that path for
each session. Exact verification rows and ZAYA single-token decode also read
the block table per row; prefill chunks, the `TACHYON_VERIFY_EXACT=0` batched
verification path and ZAYA multi-row or canvas paths still gather once per
call.

With `TACHYON_KV_BITS=8` (opt-in, Qwen4) completed 256-token blocks are stored
as symmetric int8 keys and values with one f32 scale per block and KV head;
the partial tail block stays bf16. The block table, reference counts,
copy-on-write, snapshots and image format carry both kinds. Dense and sparse
(QSA picked-key) decode use fused split-KV int8 attention kernels: a
threadgroup owns one kv head and key split, and each simdgroup computes
several query heads of that kv head from one dequantized key/value row, so
the slab is read once per few heads instead of once per query head. Per-split
partials combine through the two-pass reduction; invalid sparse picks are
skipped. The int8 kernels are not bit-identical to MLX SDPA over dequantized
rows (or to the earlier per-head int8 kernels). Exact
verification (fused and op-by-op) keeps the plain bf16 row of a block that
fills while a live partial mark can still roll back into it, and a rollback
restores those rows; a shared int8 block truncated to a partial block is
copied before it is dequantized. A quant pool holds at most one partial tail
row and one backup row per cache, and plain-slab compaction waits until no
backup row is live. Prefix snapshots, COW and batched decode work the same
way; a snapshot image stores the int8 rows and scales of the full blocks plus
the plain tail, including images shorter than one block (tail only, or
empty). The int8 mode changes output bits, so it is part of the prefix
snapshot identity; admission accounting and the memory plan charge the int8
bytes per token plus one bf16 tail block per full-attention layer (the two
state copies charge the partial tail and a possible backup row).

## Memory

The default path reads all weights into memory (~32 GB for Qwen4-35B-A3B
4-bit). With `TACHYON_MEM_BUDGET` the loader plans for a smaller machine: it
sizes the prefill chunk, prefix slots and MLX cache to the budget, keeps a
cache of hot routed experts and reads the rest from disk on demand.

The graph reports its memory accounting to the engine: the hard limit, the
bytes committed outside live request state (resident weights, expert cache
budget, prefix snapshots, scratch, MLX cache and overhead), and the KV and
recurrent state bytes one request holds, including the graph's KV capacity
headroom, rounding, growth slack and the decode-ahead state copy. Prefix
snapshot accounting charges only the physical KV blocks no live or parked
cache owns plus each pool's free slab rows once across all snapshots sharing
it, plus each snapshot's per-sequence state. The live cache counts as owned
only while a request with a KV reservation is using it; an idle live cache
left after an alone request does not exempt shared blocks. Unallocated
reservation rows of live or parked requests are already charged to those
requests and are not charged again as free rows. Batched
admission charges each request at `prompt + max_tokens`, evicting prefix
snapshots above the plan's share and re-reading the budget before rejecting a
request that cannot fit alone (with `memory_limit_exceeded` naming the bytes it
needs and the bytes available) or making one wait, and no partial admit or
swap. When memory runs short, prefix snapshots above the plan's share are
evicted first; during an interleaved prefill the incoming newest request is
suspended and requeued, a resuming request is dropped back to preempted, and
only then is an older held request preempted (its KV released). When memory
frees it resumes by replaying its prompt and accepted tokens in chunks between
other requests' decode steps, retrying GPU timeouts with a smaller chunk and
restoring device sampler penalties and draw counts without drawing during
replay (MTP and sampled DFlash keep their documented exceptions in
`docs/CONFIG.md`). Greedy tokens stay identical to a solo run and the other
requests' tokens are unchanged. Cancellation releases a request's KV
in the same step.

## Speculative decoding

An MTP draft head or a DFlash draft model proposes several tokens; the target
model verifies them in one batched pass and keeps the longest agreeing prefix.
Verification is exact, so greedy output matches plain decoding token for
token.

## Crates

| crate | role |
|---|---|
| `tachyon-core` | shared types: dtypes, configs, quant specs, errors |
| `tachyon-mlx` | MLX bridge (cxx), direct Metal kernels, device probe |
| `tachyon-model` | Qwen4 loader, graph, tokenizer, chat template, sampler |
| `tachyon-engine` | decode loop, prefill chunks, prefix store, speculative rounds, nice mode |
| `tachyon-serve` | HTTP/SSE server, adapters, output parser, MCP |
| `tachyon-cli` | `probe`, `serve`, `pull`, `worker`, `mesh-ping`, `mcp`, ablation sidecar tools |
| `tachyon-mesh` | layer split across machines: wire protocol, authenticated links, worker, pipeline graph, memory planner |
| `tachyon-bench` | benchmark harness and probes |
| `tachyon-testkit` | unit, property, differential and chaos tests |
| `tachyon-formats` | GGUF parser and reference dequantizers |
| `tachyon-torch` | libtorch backend (experimental) |
| `tachyon-io` | file and SSD read helpers |
| `tachyon-hf` | Hugging Face client and resumable, verified model downloader shared by the CLI and the desktop app |
| `tachyon-portable` | pure-Rust backend for any OS and CPU (`cpu`, `neon-i8`), with a kernel seam for accelerators (`docs/BACKENDS.md`) |
| `tachyon-desktop` | Tauri tray app, a workspace of its own: downloads models, starts and stops `serve`, wires agents (macOS is the tested platform) |
