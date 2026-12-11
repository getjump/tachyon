#include <metal_stdlib>

using namespace metal;

// Small-M tile matmul (M = 8 and M = 16), metallib wrappers.
//
// Computes `y = x @ w^T` with x [rows, kdim], w [cols, kdim], y [rows, cols] in
// fp32, which is the shape contract of `mx.quantized_matmul(..., transpose=True)`
// with the dequantized weight. One threadgroup owns a TILE_M x TILE_N output
// tile; TILE_N threads (one per output column) stage the x tile in threadgroup
// memory and sweep K in TILE_K chunks.
//
// Scaffold status: the weight path is *dequantized* fp32. Reading MLX packed
// 4-bit words (`code = w >> 4 * (j & 7)`, `scale`/`bias` per 64-value group)
// in place of `w[...]` is the next step; until it lands, dispatch reports the
// packed path as unsupported and this tile layout is only exercised by parity
// tests against the fp32 reference.
//
// The body lives in `qmm_tile_body.inc`; `TM` is the only name it does not
// declare, so each wrapper binds it before including the shared text. MLX binds
// the same `TM` as an integer template argument.
//
// Dispatch contract (see `dispatch::TilePlan`):
//   threads_per_threadgroup = (TILE_N, 1, 1) = (32, 1, 1)
//   threadgroups_per_grid   = (ceil(cols / TILE_N), ceil(rows / TILE_M), 1)

kernel void qmm_tile_m8(device const float* x [[buffer(0)]],
                        device const float* w [[buffer(1)]],
                        device float* y [[buffer(2)]],
                        constant uint* rows [[buffer(3)]],
                        constant uint* cols [[buffer(4)]],
                        constant uint* kdim [[buffer(5)]],
                        uint3 thread_position_in_threadgroup
                            [[thread_position_in_threadgroup]],
                        uint3 threadgroup_position_in_grid
                            [[threadgroup_position_in_grid]]) {
    constexpr uint TM = 8;
#include "qmm_tile_body.inc"
}

kernel void qmm_tile_m16(device const float* x [[buffer(0)]],
                         device const float* w [[buffer(1)]],
                         device float* y [[buffer(2)]],
                         constant uint* rows [[buffer(3)]],
                         constant uint* cols [[buffer(4)]],
                         constant uint* kdim [[buffer(5)]],
                         uint3 thread_position_in_threadgroup
                             [[thread_position_in_threadgroup]],
                         uint3 threadgroup_position_in_grid
                             [[threadgroup_position_in_grid]]) {
    constexpr uint TM = 16;
#include "qmm_tile_body.inc"
}
