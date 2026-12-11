#include <metal_stdlib>

using namespace metal;

// KV dequant (metallib wrapper): MLX affine 8-bit -> fp32, one thread per
// output element.
//
// This fuses the int8 dequant into the attention vector kernel's read: the
// KV cache is stored as `mx.quantize` output for an 8-bit, group-64 affine
// quant, so a block is
//
//   packed [rows, dim / 4] uint32   four unsigned codes per word, LSB first
//   scales [rows, dim / 64] f32     one (scale, bias) pair per 64 values
//   biases [rows, dim / 64] f32
//
// and a value is `code * scale + bias`, exactly `mx.dequantize`. The code for
// packed element `c` is `(word >> (8 * (c & 3))) & 0xff`; the group is `c / 64`.
//
// Scaffold status: fp32 scales/biases. MLX stores KV scales in bf16, so a bf16
// scale decode (`__bf16`/`bfloat16_t` load + convert) is required before this
// replaces the graph; half/bf16 scale inputs are reported as unsupported by
// `dispatch::unsupported_paths`.
//
// The body lives in `kv_dequant_body.inc` and is compiled by both this wrapper
// (into `tachyon.metallib`) and `tachyon_mlx::metal_kernel` (JIT source).
//
// Layout: `dim` is a multiple of 4; the kernel writes [rows, dim] f32.
kernel void kv_dequant_8bit(device const uint* packed [[buffer(0)]],
                            device const float* scales [[buffer(1)]],
                            device const float* biases [[buffer(2)]],
                            device float* out [[buffer(3)]],
                            constant uint* rows [[buffer(4)]],
                            constant uint* dim [[buffer(5)]],
                            constant uint* group_size [[buffer(6)]],
                            uint3 thread_position_in_grid [[thread_position_in_grid]]) {
#include "kv_dequant_body.inc"
}
