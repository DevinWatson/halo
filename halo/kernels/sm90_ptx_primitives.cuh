#pragma once
#ifndef HALO_SM90_PTX_PRIMITIVES_CUH
#define HALO_SM90_PTX_PRIMITIVES_CUH

/*
 * Lean Hopper (GH100 / sm_90a) Raw CUDA C++ & Inline PTX Primitives.
 * Zero external dependencies (no CUTLASS, no CuTe, no CUB, no Triton); zero atomics.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace halo_sm90 {

static constexpr float PTX_LOG2E = 1.44269504088896340736f;
static constexpr float PTX_LN2 = 0.69314718055994530942f;
static constexpr float PTX_NEG_TWO_LOG2E = -2.88539008177792681472f;
static constexpr float PTX_SQRT_2_OVER_PI = 0.79788456080286535588f;
static constexpr float PTX_GELU_K = 0.044715f;
static constexpr int HOPPER_NUM_SMS = 132;
static constexpr uint32_t HOPPER_MAX_DYNAMIC_SMEM_BYTES = 232448u;

// ============================================================================
// 1. Hopper SFU (MUFU) Inline PTX Math Wrappers
// ============================================================================

__device__ __forceinline__ float ptx_ex2_f32(float x) {
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_lg2_f32(float x) {
    float y;
    asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_rcp_f32(float x) {
    float y;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_rsqrt_f32(float x) {
    float y;
    asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_sqrt_approx_f32(float x) {
    float y;
    asm volatile("sqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_fast_tanh_f32(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    float y;
    asm volatile("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    float ax = fabsf(x);
    float e = ptx_ex2_f32(PTX_NEG_TWO_LOG2E * ax);
    float t = (1.0f - e) * ptx_rcp_f32(1.0f + e);
    return (x < 0.0f) ? -t : t;
#endif
}

__device__ __forceinline__ float ptx_fast_sigmoid_f32(float x) {
    float xc = fminf(fmaxf(x, -88.0f), 88.0f);
    float e = ptx_ex2_f32(-PTX_LOG2E * xc);
    return ptx_rcp_f32(1.0f + e);
}

// ============================================================================
// 2. 128-bit Vectorized Global Memory Ops (LDG.E.128 / STG.E.128 + Streaming)
// ============================================================================

__device__ __forceinline__ uint4 ptx_ldg128(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
        : "memory"
    );
    return v;
}

__device__ __forceinline__ uint4 ptx_ldg128_cs(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.cs.v4.b32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
        : "memory"
    );
    return v;
}

__device__ __forceinline__ void ptx_stg128(void* ptr, uint4 v) {
    asm volatile(
        "st.global.v4.b32 [%0], {%1, %2, %3, %4};"
        :
        : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory"
    );
}

__device__ __forceinline__ void ptx_stg128_cs(void* ptr, uint4 v) {
    asm volatile(
        "st.global.cs.v4.b32 [%0], {%1, %2, %3, %4};"
        :
        : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory"
    );
}

// ============================================================================
// 3. Deterministic Warp-Butterfly & Block Reductions (0 Atomics)
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ void warp_reduce_argmax_f32(float& val, int64_t& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, val, offset);
        int64_t oi = __shfl_xor_sync(0xffffffffu, idx, offset);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

template <int NumWarps>
__device__ __forceinline__ float block_reduce_sum_f32(float v, float smem_warp[NumWarps]) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_reduce_sum_f32(v);
    if (lane == 0) smem_warp[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < NumWarps; ++w) acc += smem_warp[w];
        smem_warp[0] = acc;
    }
    __syncthreads();
    float res = smem_warp[0];
    __syncthreads();
    return res;
}

template <int NumWarps>
__device__ __forceinline__ float block_reduce_argmax_f32(
    float val,
    int64_t& idx,
    float smem_val[NumWarps],
    int64_t smem_idx[NumWarps]
) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    warp_reduce_argmax_f32(val, idx);
    if (lane == 0) {
        smem_val[warp] = val;
        smem_idx[warp] = idx;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = smem_val[0];
        int64_t bi = smem_idx[0];
        #pragma unroll
        for (int w = 1; w < NumWarps; ++w) {
            float cv = smem_val[w];
            int64_t ci = smem_idx[w];
            if (cv > bv || (cv == bv && ci < bi)) {
                bv = cv;
                bi = ci;
            }
        }
        smem_val[0] = bv;
        smem_idx[0] = bi;
    }
    __syncthreads();
    float res_v = smem_val[0];
    idx = smem_idx[0];
    __syncthreads();
    return res_v;
}

// ============================================================================
// 4. 128-bit Vector Pack/Unpack Traits (BF16 / FP16 / FP32)
// ============================================================================

__device__ __forceinline__ float2 bf16x2_u32_to_f32x2(uint32_t packed) {
    __nv_bfloat162 b2(
        __ushort_as_bfloat16(static_cast<unsigned short>(packed & 0xFFFFu)),
        __ushort_as_bfloat16(static_cast<unsigned short>(packed >> 16))
    );
    return __bfloat1622float2(b2);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float a, float b) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(a, b);
    uint32_t lo = static_cast<uint32_t>(__bfloat16_as_ushort(b2.x));
    uint32_t hi = static_cast<uint32_t>(__bfloat16_as_ushort(b2.y));
    return lo | (hi << 16);
}

__device__ __forceinline__ float2 fp16x2_u32_to_f32x2(uint32_t packed) {
    __half2 h2(
        __ushort_as_half(static_cast<unsigned short>(packed & 0xFFFFu)),
        __ushort_as_half(static_cast<unsigned short>(packed >> 16))
    );
    return __half22float2(h2);
}

__device__ __forceinline__ uint32_t f32x2_to_fp16x2_u32(float a, float b) {
    __half2 h2 = __floats2half2_rn(a, b);
    uint32_t lo = static_cast<uint32_t>(__half_as_ushort(h2.x));
    uint32_t hi = static_cast<uint32_t>(__half_as_ushort(h2.y));
    return lo | (hi << 16);
}

template <typename T>
struct PtxVecTraits;

template <>
struct PtxVecTraits<float> {
    static constexpr int VEC = 4;
    __device__ __forceinline__ static float to_f32(float v) { return v; }
    __device__ __forceinline__ static float from_f32(float v) { return v; }
    __device__ __forceinline__ static float round_t(float v) { return v; }
    __device__ __forceinline__ static void load128(const float* ptr, float out[4]) {
        uint4 raw = ptx_ldg128(ptr);
        out[0] = __uint_as_float(raw.x); out[1] = __uint_as_float(raw.y);
        out[2] = __uint_as_float(raw.z); out[3] = __uint_as_float(raw.w);
    }
    __device__ __forceinline__ static void store128(float* ptr, const float in[4]) {
        uint4 raw = {__float_as_uint(in[0]), __float_as_uint(in[1]), __float_as_uint(in[2]), __float_as_uint(in[3])};
        ptx_stg128(ptr, raw);
    }
};

template <>
struct PtxVecTraits<__nv_bfloat16> {
    static constexpr int VEC = 8;
    __device__ __forceinline__ static float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
    __device__ __forceinline__ static __nv_bfloat16 from_f32(float v) { return __float2bfloat16_rn(v); }
    __device__ __forceinline__ static float round_t(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
    __device__ __forceinline__ static void load128(const __nv_bfloat16* ptr, float out[8]) {
        uint4 raw = ptx_ldg128(ptr);
        float2 f0 = bf16x2_u32_to_f32x2(raw.x), f1 = bf16x2_u32_to_f32x2(raw.y);
        float2 f2 = bf16x2_u32_to_f32x2(raw.z), f3 = bf16x2_u32_to_f32x2(raw.w);
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
    }
    __device__ __forceinline__ static void store128(__nv_bfloat16* ptr, const float in[8]) {
        uint4 raw = {
            f32x2_to_bf16x2_u32(in[0], in[1]), f32x2_to_bf16x2_u32(in[2], in[3]),
            f32x2_to_bf16x2_u32(in[4], in[5]), f32x2_to_bf16x2_u32(in[6], in[7])
        };
        ptx_stg128(ptr, raw);
    }
};

template <>
struct PtxVecTraits<__half> {
    static constexpr int VEC = 8;
    __device__ __forceinline__ static float to_f32(__half v) { return __half2float(v); }
    __device__ __forceinline__ static __half from_f32(float v) { return __float2half_rn(v); }
    __device__ __forceinline__ static float round_t(float v) { return __half2float(__float2half_rn(v)); }
    __device__ __forceinline__ static void load128(const __half* ptr, float out[8]) {
        uint4 raw = ptx_ldg128(ptr);
        float2 f0 = fp16x2_u32_to_f32x2(raw.x), f1 = fp16x2_u32_to_f32x2(raw.y);
        float2 f2 = fp16x2_u32_to_f32x2(raw.z), f3 = fp16x2_u32_to_f32x2(raw.w);
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
    }
    __device__ __forceinline__ static void store128(__half* ptr, const float in[8]) {
        uint4 raw = {
            f32x2_to_fp16x2_u32(in[0], in[1]), f32x2_to_fp16x2_u32(in[2], in[3]),
            f32x2_to_fp16x2_u32(in[4], in[5]), f32x2_to_fp16x2_u32(in[6], in[7])
        };
        ptx_stg128(ptr, raw);
    }
};

template <typename KernelFn>
inline cudaError_t configure_hopper_dynamic_smem(KernelFn kernel, uint32_t smem_bytes) {
    if (smem_bytes > HOPPER_MAX_DYNAMIC_SMEM_BYTES) return cudaErrorInvalidValue;
    if (smem_bytes > 49152u) {
        return cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes)
        );
    }
    return cudaSuccess;
}

} // namespace halo_sm90

#endif // HALO_SM90_PTX_PRIMITIVES_CUH
