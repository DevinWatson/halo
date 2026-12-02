#pragma once
#ifndef HALO_SM90_PTX_PRIMITIVES_CUH
#define HALO_SM90_PTX_PRIMITIVES_CUH

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace halo_sm90 {

static constexpr float PTX_LOG2E = 1.44269504088896340736f;
static constexpr float PTX_LN2 = 0.69314718055994530942f;
static constexpr float PTX_NEG_TWO_LOG2E = -2.88539008177792681472f;
static constexpr int HOPPER_NUM_SMS = 132;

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
    float ax = fabsf(x), e = ptx_ex2_f32(PTX_NEG_TWO_LOG2E * ax);
    float t = (1.0f - e) * ptx_rcp_f32(1.0f + e);
    return (x < 0.0f) ? -t : t;
#endif
}
__device__ __forceinline__ float ptx_fast_sigmoid_f32(float x) {
    float xc = fminf(fmaxf(x, -88.0f), 88.0f);
    return ptx_rcp_f32(1.0f + ptx_ex2_f32(-PTX_LOG2E * xc));
}

__device__ __forceinline__ uint4 ptx_ldg128(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr) : "memory");
    return v;
}
__device__ __forceinline__ uint4 ptx_ldg128_cs(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr) : "memory");
    return v;
}
__device__ __forceinline__ void ptx_stg128(void* ptr, uint4 v) {
    asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void ptx_stg128_cs(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.b32 [%0], {%1, %2, %3, %4};" :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ void warp_reduce_argmax_f32(float& val, int64_t& idx) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, val, off);
        int64_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
        if (ov > val || (ov == val && oi < idx)) { val = ov; idx = oi; }
    }
}
template <int NumWarps>
__device__ __forceinline__ float block_reduce_sum_f32(float v, float smem_warp[NumWarps]) {
    v = warp_reduce_sum_f32(v);
    if ((threadIdx.x & 31) == 0) smem_warp[threadIdx.x >> 5] = v;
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
__device__ __forceinline__ float block_reduce_argmax_f32(float val, int64_t& idx, float smem_val[NumWarps], int64_t smem_idx[NumWarps]) {
    warp_reduce_argmax_f32(val, idx);
    if ((threadIdx.x & 31) == 0) { smem_val[threadIdx.x >> 5] = val; smem_idx[threadIdx.x >> 5] = idx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = smem_val[0]; int64_t bi = smem_idx[0];
        #pragma unroll
        for (int w = 1; w < NumWarps; ++w) {
            if (smem_val[w] > bv || (smem_val[w] == bv && smem_idx[w] < bi)) { bv = smem_val[w]; bi = smem_idx[w]; }
        }
        smem_val[0] = bv; smem_idx[0] = bi;
    }
    __syncthreads();
    float res = smem_val[0]; idx = smem_idx[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float2 bf16x2_u32_to_f32x2(uint32_t p) {
    return __bfloat1622float2(__nv_bfloat162(__ushort_as_bfloat16(static_cast<unsigned short>(p & 0xFFFFu)), __ushort_as_bfloat16(static_cast<unsigned short>(p >> 16))));
}
__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float a, float b) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(a, b);
    return static_cast<uint32_t>(__bfloat16_as_ushort(b2.x)) | (static_cast<uint32_t>(__bfloat16_as_ushort(b2.y)) << 16);
}
__device__ __forceinline__ float2 fp16x2_u32_to_f32x2(uint32_t p) {
    return __half22float2(__half2(__ushort_as_half(static_cast<unsigned short>(p & 0xFFFFu)), __ushort_as_half(static_cast<unsigned short>(p >> 16))));
}
__device__ __forceinline__ uint32_t f32x2_to_fp16x2_u32(float a, float b) {
    __half2 h2 = __floats2half2_rn(a, b);
    return static_cast<uint32_t>(__half_as_ushort(h2.x)) | (static_cast<uint32_t>(__half_as_ushort(h2.y)) << 16);
}

template <typename T> struct PtxVecTraits;
template <> struct PtxVecTraits<float> {
    static constexpr int VEC = 4;
    __device__ __forceinline__ static float to_f32(float v) { return v; }
    __device__ __forceinline__ static float from_f32(float v) { return v; }
    __device__ __forceinline__ static float round_t(float v) { return v; }
    __device__ __forceinline__ static void load128(const float* p, float o[4]) {
        uint4 r = ptx_ldg128(p); o[0] = __uint_as_float(r.x); o[1] = __uint_as_float(r.y); o[2] = __uint_as_float(r.z); o[3] = __uint_as_float(r.w);
    }
    __device__ __forceinline__ static void store128(float* p, const float i[4]) {
        ptx_stg128(p, {__float_as_uint(i[0]), __float_as_uint(i[1]), __float_as_uint(i[2]), __float_as_uint(i[3])});
    }
};
template <> struct PtxVecTraits<__nv_bfloat16> {
    static constexpr int VEC = 8;
    __device__ __forceinline__ static float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
    __device__ __forceinline__ static __nv_bfloat16 from_f32(float v) { return __float2bfloat16_rn(v); }
    __device__ __forceinline__ static float round_t(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
    __device__ __forceinline__ static void load128(const __nv_bfloat16* p, float o[8]) {
        uint4 r = ptx_ldg128(p);
        float2 f0 = bf16x2_u32_to_f32x2(r.x), f1 = bf16x2_u32_to_f32x2(r.y), f2 = bf16x2_u32_to_f32x2(r.z), f3 = bf16x2_u32_to_f32x2(r.w);
        o[0] = f0.x; o[1] = f0.y; o[2] = f1.x; o[3] = f1.y; o[4] = f2.x; o[5] = f2.y; o[6] = f3.x; o[7] = f3.y;
    }
    __device__ __forceinline__ static void store128(__nv_bfloat16* p, const float i[8]) {
        ptx_stg128(p, {f32x2_to_bf16x2_u32(i[0], i[1]), f32x2_to_bf16x2_u32(i[2], i[3]), f32x2_to_bf16x2_u32(i[4], i[5]), f32x2_to_bf16x2_u32(i[6], i[7])});
    }
};
template <> struct PtxVecTraits<__half> {
    static constexpr int VEC = 8;
    __device__ __forceinline__ static float to_f32(__half v) { return __half2float(v); }
    __device__ __forceinline__ static __half from_f32(float v) { return __float2half_rn(v); }
    __device__ __forceinline__ static float round_t(float v) { return __half2float(__float2half_rn(v)); }
    __device__ __forceinline__ static void load128(const __half* p, float o[8]) {
        uint4 r = ptx_ldg128(p);
        float2 f0 = fp16x2_u32_to_f32x2(r.x), f1 = fp16x2_u32_to_f32x2(r.y), f2 = fp16x2_u32_to_f32x2(r.z), f3 = fp16x2_u32_to_f32x2(r.w);
        o[0] = f0.x; o[1] = f0.y; o[2] = f1.x; o[3] = f1.y; o[4] = f2.x; o[5] = f2.y; o[6] = f3.x; o[7] = f3.y;
    }
    __device__ __forceinline__ static void store128(__half* p, const float i[8]) {
        ptx_stg128(p, {f32x2_to_fp16x2_u32(i[0], i[1]), f32x2_to_fp16x2_u32(i[2], i[3]), f32x2_to_fp16x2_u32(i[4], i[5]), f32x2_to_fp16x2_u32(i[6], i[7])});
    }
};

} // namespace halo_sm90

#endif
