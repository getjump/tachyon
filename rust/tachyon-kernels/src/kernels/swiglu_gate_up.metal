#include <metal_stdlib>

using namespace metal;

// Fused gate/up + SwiGLU (metallib wrapper).
//
// The caller concatenates the gate and up projection weights on the output axis,
// so one quantized matmul produces `gate_up` of shape [rows, 2 * hidden], with
// the gate half first and the up half second. This kernel consumes that
// intermediate and writes `silu(gate) * up` of shape [rows, hidden] in one pass:
// it removes both the split and the elementwise launch, and never materializes
// the 2 * hidden activation.
//
// Layout:
//   gate_up[r, c]        = gate[r, c]
//   gate_up[r, hidden+c] = up[r, c]
//
// `silu(x) = x * sigmoid(x) = x / (1 + exp(-x))`, matching `mx.sigmoid` + multiply
// (MLX's `silu` primitive) in fp32.
//
// The body lives in `swiglu_body.inc` and is compiled by both this wrapper (into
// `tachyon.metallib`) and `tachyon_mlx::metal_kernel` (JIT source). Scalars are
// one-element `uint` arrays and the position variable keeps MLX's injected name,
// so the shared text is valid in both signatures.
//
// Dispatch contract (see `dispatch::swiglu_plan`):
//   grid = ceil(rows * hidden / 256) threadgroups of 256 threads.
kernel void swiglu_gate_up(device const float* gate_up [[buffer(0)]],
                           device float* out [[buffer(1)]],
                           constant uint* rows [[buffer(2)]],
                           constant uint* hidden [[buffer(3)]],
                           uint3 thread_position_in_grid [[thread_position_in_grid]]) {
#include "swiglu_body.inc"
}
