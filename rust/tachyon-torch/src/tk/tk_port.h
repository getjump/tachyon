// One kernel source for CUDA (nvcc), HIP (hipcc) and a header-free check
// build (clang device-only, `-DTK_CHECK`, for NVPTX and AMDGPU): the kernels
// use only what this header defines.
#pragma once

#include <stddef.h>
#include <stdint.h>

#if defined(TK_CHECK)
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __host__ __attribute__((host))
#define __forceinline__ inline __attribute__((always_inline))
#define __launch_bounds__(n) __attribute__((launch_bounds(n)))
#if defined(__HIP__)
#define TK_AMD 1
#endif
#elif defined(__HIPCC__) || defined(__HIP__)
#include <hip/hip_runtime.h>
#define TK_AMD 1
#else
#include <cuda_runtime.h>
#endif

// Lanes that run in lockstep and exchange registers: a warp on NVIDIA, a
// wavefront on AMD (64 on CDNA; build RDNA targets with -DTK_WARP=32).
#ifndef TK_WARP
#if defined(TK_AMD)
#define TK_WARP 64
#else
#define TK_WARP 32
#endif
#endif

namespace tk {

constexpr int kBlock = 256;
constexpr int kWarps = kBlock / TK_WARP;

struct alignas(16) U4 {
  uint32_t x, y, z, w;
};

__device__ __forceinline__ U4 ld4(const void* p) {
  return *reinterpret_cast<const U4*>(p);
}

#if defined(TK_CHECK) && defined(TK_AMD)
__device__ __forceinline__ int tid() { return (int)__builtin_amdgcn_workitem_id_x(); }
__device__ __forceinline__ int bidx() { return (int)__builtin_amdgcn_workgroup_id_x(); }
__device__ __forceinline__ int bidy() { return (int)__builtin_amdgcn_workgroup_id_y(); }
__device__ __forceinline__ int bidz() { return (int)__builtin_amdgcn_workgroup_id_z(); }
__device__ __forceinline__ void sync() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}
__device__ __forceinline__ float shfl_xor(float v, int m) {
  const int lane = (int)__builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u));
  return __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((lane ^ m) << 2, __builtin_bit_cast(int, v)));
}
__device__ __forceinline__ int shfl_xor_i(int v, int m) {
  const int lane = (int)__builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u));
  return __builtin_amdgcn_ds_bpermute((lane ^ m) << 2, v);
}
#elif defined(TK_CHECK)
__device__ __forceinline__ int tid() { return (int)__nvvm_read_ptx_sreg_tid_x(); }
__device__ __forceinline__ int bidx() { return (int)__nvvm_read_ptx_sreg_ctaid_x(); }
__device__ __forceinline__ int bidy() { return (int)__nvvm_read_ptx_sreg_ctaid_y(); }
__device__ __forceinline__ int bidz() { return (int)__nvvm_read_ptx_sreg_ctaid_z(); }
__device__ __forceinline__ void sync() { __nvvm_barrier_sync(0); }
__device__ __forceinline__ float shfl_xor(float v, int m) {
  return __nvvm_shfl_sync_bfly_f32(0xffffffffu, v, m, 0x1f);
}
__device__ __forceinline__ int shfl_xor_i(int v, int m) {
  return __nvvm_shfl_sync_bfly_i32(0xffffffffu, v, m, 0x1f);
}
#else
__device__ __forceinline__ int tid() { return (int)threadIdx.x; }
__device__ __forceinline__ int bidx() { return (int)blockIdx.x; }
__device__ __forceinline__ int bidy() { return (int)blockIdx.y; }
__device__ __forceinline__ int bidz() { return (int)blockIdx.z; }
__device__ __forceinline__ void sync() { __syncthreads(); }
#if defined(TK_AMD)
__device__ __forceinline__ float shfl_xor(float v, int m) { return __shfl_xor(v, m); }
__device__ __forceinline__ int shfl_xor_i(int v, int m) { return __shfl_xor(v, m); }
#else
__device__ __forceinline__ float shfl_xor(float v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
__device__ __forceinline__ int shfl_xor_i(int v, int m) { return __shfl_xor_sync(0xffffffffu, v, m); }
#endif
#endif

// f32 arithmetic with one rounding per operation (no fused multiply-add), for
// the places that mirror the reference's separate tensor ops.
#if defined(TK_CHECK)
__device__ __forceinline__ float mul_rn(float a, float b) {
#pragma clang fp contract(off)
  return a * b;
}
__device__ __forceinline__ float add_rn(float a, float b) {
#pragma clang fp contract(off)
  return a + b;
}
__device__ __forceinline__ float sub_rn(float a, float b) {
#pragma clang fp contract(off)
  return a - b;
}
__device__ __forceinline__ float ex(float x) { return __builtin_expf(x); }
__device__ __forceinline__ float lg1p(float x) { return __builtin_log1pf(x); }
__device__ __forceinline__ float rsq(float x) { return 1.0f / __builtin_sqrtf(x); }
__device__ __forceinline__ float cs(float x) { return __builtin_cosf(x); }
__device__ __forceinline__ float sn(float x) { return __builtin_sinf(x); }
__device__ __forceinline__ unsigned long long atomic_max_u64(unsigned long long* p, unsigned long long v) {
  return __atomic_fetch_max(p, v, __ATOMIC_RELAXED);
}
#else
__device__ __forceinline__ float mul_rn(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float add_rn(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float sub_rn(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ float ex(float x) { return expf(x); }
__device__ __forceinline__ float lg1p(float x) { return log1pf(x); }
__device__ __forceinline__ float rsq(float x) { return rsqrtf(x); }
__device__ __forceinline__ float cs(float x) { return cosf(x); }
__device__ __forceinline__ float sn(float x) { return sinf(x); }
__device__ __forceinline__ unsigned long long atomic_max_u64(unsigned long long* p, unsigned long long v) {
  return atomicMax(p, v);
}
#endif

// bf16 as raw bits. Rounding is round-to-nearest-even, as c10::BFloat16.
__device__ __forceinline__ uint32_t fbits(float f) {
  union {
    float f;
    uint32_t u;
  } c;
  c.f = f;
  return c.u;
}
__device__ __forceinline__ float bitsf(uint32_t u) {
  union {
    float f;
    uint32_t u;
  } c;
  c.u = u;
  return c.f;
}
__device__ __forceinline__ float bf(uint16_t b) { return bitsf((uint32_t)b << 16); }
__device__ __forceinline__ uint16_t tobf(float f) {
  uint32_t u = fbits(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return 0x7fc0;
  }
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
// Rounds through bf16 and back: the value a bf16 tensor would hold.
__device__ __forceinline__ float rbf(float f) { return bf(tobf(f)); }

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + ex(-x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + ex(-x)); }
// torch.nn.functional.softplus with beta 1, threshold 20.
__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : lg1p(ex(x)); }

template <int LG>
__device__ __forceinline__ float group_sum(float v) {
#pragma unroll
  for (int o = LG / 2; o > 0; o >>= 1) {
    v += shfl_xor(v, o);
  }
  return v;
}

// Sum over the block; every thread gets it. `red` holds kWarps floats.
__device__ __forceinline__ float block_sum(float v, float* red) {
  v = group_sum<TK_WARP>(v);
  const int t = tid();
  if (t % TK_WARP == 0) {
    red[t / TK_WARP] = v;
  }
  sync();
  float s = 0.0f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    s += red[w];
  }
  sync();
  return s;
}

__device__ __forceinline__ float block_max(float v, float* red) {
#pragma unroll
  for (int o = TK_WARP / 2; o > 0; o >>= 1) {
    const float u = shfl_xor(v, o);
    v = u > v ? u : v;
  }
  const int t = tid();
  if (t % TK_WARP == 0) {
    red[t / TK_WARP] = v;
  }
  sync();
  float s = red[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w) {
    s = red[w] > s ? red[w] : s;
  }
  sync();
  return s;
}

} // namespace tk
