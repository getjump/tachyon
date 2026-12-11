# ADR 0001: engine language - Rust

Date: 2026-12-04
Status: accepted (revisit only under the triggers below)

## Context

The engine's hot path is a thin, precise driver over C++ runtimes: MLX
(C++/Metal) and, experimentally, libtorch. The host owns scheduling, cache
lifetime, sampling, tokenization and serving. Go was considered as an
alternative to Rust; the question was whether a Go engine could match it
without capping performance or correctness.

## Decision drivers

1. The performance features (custom Metal kernels, `mx.compile`
   specialization, SIMD in quant packing and logits) are C++/Metal-first. The
   host must reach them without a growing shim layer.
2. Buffer ownership and stream affinity must be encoded in types. MLX's
   default stream is per-thread; a goroutine or async task that migrates
   threads silently changes the stream.
3. Serving needs cheap concurrency, but that is the control plane, not the hot
   path.
4. The engine must be fast in absolute terms, not fast for its language.

## Options

| Option | Core | Serving | Notes |
|---|---|---|---|
| A | Rust | Rust | `cxx` over MLX C++, `tokenizers`, `axum` |
| B | Go | Go | cgo over mlx-c; every kernel or Metal step needs a C shim |
| C | Rust/C++ | Go | Go gateway, engine behind a C ABI or a subprocess; two runtimes |
| D | C++ | C++ | shortest path to MLX, highest maintenance and safety cost |

## Analysis

**FFI cost is not the disqualifier.** A cgo call costs tens of nanoseconds; a
decode step should cross the boundary once, not per op.

**GC is not the disqualifier either.** Go's GC is non-moving and device
buffers can live in C memory. The decode loop can be allocation-free with
pooled structs.

**The disqualifier is the authoring surface.** Every performance step lands in
C++ or Metal:

- MLX's fast path is the C++ API; `mlx-c` is a wrapper whose coverage lags,
  and custom kernels are the first things to be missing.
- Custom Metal source is compiled and called through C++/Objective-C++. In Go
  each of these is a hand-written shim, and the shim set converges to the
  engine.
- CPU SIMD (quant packing, logits) has no Go intrinsics; assembly is
  per-architecture.
- Stream and ownership discipline is type-level in Rust (`!Send` handles,
  explicit streams) and absent in Go, where goroutine migration makes stream
  bugs silent.

**Ecosystem.** Rust has the pieces (`cxx`, `tokenizers`, `axum`, and MLX
bindings over `mlx-c`), and `cxx` is used over C++ inference runtimes in
production. The established Go route is a Go control plane over a C/C++
engine, not a Go engine.

## Decision

Rust for the engine core and serving, with `cxx` bridging MLX's C++ API
directly (no `mlx-c` layer). Go is not used in the hot path.

## Consequences

- No GC, real SIMD, in-tree `.metal` kernels, type-level stream and ownership
  rules.
- One build system for host and bridge; `cxx` keeps the C++ boundary small and
  auditable. C++ exceptions are caught at the bridge and returned as errors.
- More `unsafe` and FFI work up front than in Go.

## Alternative kept open

A Go control plane over the Rust core, behind a C ABI or as a subprocess, is
a legitimate architecture and can be fast, because the hot path is not Go.
It would not be a Go inference engine, and the docs would have to say so.

## Revisit triggers

- The `cxx` bridge over MLX C++ becomes more expensive to maintain than a
  C-ABI binding.
- The product becomes a gateway or orchestrator where the engine is a black
  box.
