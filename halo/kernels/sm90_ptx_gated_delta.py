"""Pure Hopper sm_90a WGMMA + cp.async inline-PTX backward kernel for GatedDeltaNet ``chunk_bwd_dqkwg``.

Replaces the eager PyTorch fallback ``chunk_bwd_dqkwg_torch`` on Hopper (SM90) under Triton [3.4.0, 3.7.1)
across all 30/40 GatedDeltaNet layers of Qwen3.5-35B-A3B without Triton, CUTLASS, or Liger.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import tempfile
import threading
from pathlib import Path

import torch
from torch.utils.cpp_extension import load_inline

_gdn_lock = threading.Lock()
_gdn_ext = None
_gdn_failed = False

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <type_traits>

namespace {

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint64_t make_wgmma_desc_128b(const void* smem_ptr) {
    const uint32_t addr = smem_u32(smem_ptr);
    uint64_t d = (static_cast<uint64_t>(addr) & 0x3FFFFULL) >> 4;
    d |= (1ULL << 16);   // LBO = 16B >> 4
    d |= (64ULL << 32);  // SBO = 1024B >> 4 (8 rows x 128B)
    d |= (1ULL << 62);   // 128B swizzle
    return d;
}

__device__ __forceinline__ void cp_async_16(void* dst_smem, const void* src_gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32(dst_smem)), "l"(src_gmem));
}

__device__ __forceinline__ void cp_async_commit_wait() {
    asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit_wait() {
    asm volatile("wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}

template <int SCALE_D, int TRANS_A, int TRANS_B>
__device__ __forceinline__ void wgmma_m64n64k16_bf16_ss(
    float d[32], uint64_t desc_a, uint64_t desc_b
) {
    asm volatile(
        "{\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7, "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31}, "
        "%32, %33, %34, 1, 1, %35, %36;\n"
        "}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D), "n"(TRANS_A), "n"(TRANS_B)
    );
}

// Compute C[64, 64] = A[64, 128] @ B[64, 128]^T where A=(a0,a1) and B=(b0,b1) are each two 64x64 128B-swizzled tiles.
__device__ __forceinline__ void gemm_64x64x128_nt(
    float acc[32],
    const __nv_bfloat16* a0,
    const __nv_bfloat16* a1,
    const __nv_bfloat16* b0,
    const __nv_bfloat16* b1
) {
    wgmma_fence();
    const uint64_t da0 = make_wgmma_desc_128b(a0);
    const uint64_t db0 = make_wgmma_desc_128b(b0);
    wgmma_m64n64k16_bf16_ss<0, 0, 0>(acc, da0 + 0, db0 + 0);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc, da0 + 2, db0 + 2);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc, da0 + 4, db0 + 4);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc, da0 + 6, db0 + 6);
    const uint64_t da1 = make_wgmma_desc_128b(a1);
    const uint64_t db1 = make_wgmma_desc_128b(b1);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc, da1 + 0, db1 + 0);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc, da1 + 2, db1 + 2);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc, da1 + 4, db1 + 4);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc, da1 + 6, db1 + 6);
    wgmma_commit_wait();
}

// Accumulate C[64, 64] += A[64, 64] @ B[64, 64] (A is K-major trans_a=0, B is MN-major [K=64, N=64] trans_b=1).
__device__ __forceinline__ void gemm_64x64x64_acc_mn(
    float acc[32], const __nv_bfloat16* a, const __nv_bfloat16* b
) {
    wgmma_fence();
    const uint64_t da = make_wgmma_desc_128b(a);
    const uint64_t db = make_wgmma_desc_128b(b);
    wgmma_m64n64k16_bf16_ss<1, 0, 1>(acc, da + 0, db + 0ULL);
    wgmma_m64n64k16_bf16_ss<1, 0, 1>(acc, da + 2, db + 128ULL);
    wgmma_m64n64k16_bf16_ss<1, 0, 1>(acc, da + 4, db + 256ULL);
    wgmma_m64n64k16_bf16_ss<1, 0, 1>(acc, da + 6, db + 384ULL);
    wgmma_commit_wait();
}

// Async load [64, 64] BF16 tile from global [rows, stride] into 128B-swizzled SMEM (zero-fills r >= valid_len).
__device__ __forceinline__ void load_tile_64x64_cpasync(
    __nv_bfloat16* dst_smem,
    const __nv_bfloat16* src_base,
    int64_t row_stride,
    int col_off,
    int valid_len,
    int tid
) {
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 128;
        const int r = idx >> 3;
        const int c8 = idx & 7;
        const int sw = c8 ^ (r & 7);
        __nv_bfloat16* dst = dst_smem + r * 64 + sw * 8;
        if (r < valid_len) {
            cp_async_16(dst, src_base + static_cast<int64_t>(r) * row_stride + col_off + c8 * 8);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__device__ __forceinline__ float dot_bf16x2_u32(uint32_t a, uint32_t b, float acc) {
    const float a0 = __uint_as_float((a & 0xFFFFu) << 16);
    const float a1 = __uint_as_float(a & 0xFFFF0000u);
    const float b0 = __uint_as_float((b & 0xFFFFu) << 16);
    const float b1 = __uint_as_float(b & 0xFFFF0000u);
    return fmaf(a0, b0, fmaf(a1, b1, acc));
}

__device__ __forceinline__ uint32_t pack_bf16x2_f32(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

template <typename TState>
__device__ __forceinline__ float state_to_f32(TState x);

template <>
__device__ __forceinline__ float state_to_f32<__nv_bfloat16>(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

template <>
__device__ __forceinline__ float state_to_f32<float>(float x) {
    return x;
}

// Load [K_64=64, V=128] state half (kh=0 or 1) into two 64x64 128B-swizzled BF16 tiles (dst0, dst1),
// optionally accumulating sum(h_f32 * dh_f32) when partner_ptr != nullptr.
template <typename TState, bool STATE_V_FIRST>
__device__ __forceinline__ float load_state_half_64x128(
    __nv_bfloat16* dst0,
    __nv_bfloat16* dst1,
    const TState* state_ptr,
    const TState* partner_ptr,
    int kh,
    int tid
) {
    float dot = 0.0f;
    const int k_base = kh * 64;
    if constexpr (!STATE_V_FIRST) {
        // state layout: [K=128, V=128], row=k, col=v. 64 * 128 / 128 threads = 64 elems/thread = 8 chunks of 8.
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * 128;  // 0..1023
            const int r = idx >> 4;          // 0..63 (local k)
            const int v8 = idx & 15;         // 0..15 (8-elem chunk along V)
            const int vh = v8 >> 3;          // 0 or 1 (V half)
            const int c8 = v8 & 7;
            const int sw = c8 ^ (r & 7);
            __nv_bfloat16* dst = (vh == 0 ? dst0 : dst1) + r * 64 + sw * 8;
            const int64_t off = static_cast<int64_t>(k_base + r) * 128 + v8 * 8;
            if constexpr (std::is_same<TState, __nv_bfloat16>::value) {
                const uint4 s_u4 = *reinterpret_cast<const uint4*>(state_ptr + off);
                *reinterpret_cast<uint4*>(dst) = s_u4;
                if (partner_ptr != nullptr) {
                    const uint4 p_u4 = *reinterpret_cast<const uint4*>(partner_ptr + off);
                    dot = dot_bf16x2_u32(s_u4.x, p_u4.x, dot);
                    dot = dot_bf16x2_u32(s_u4.y, p_u4.y, dot);
                    dot = dot_bf16x2_u32(s_u4.z, p_u4.z, dot);
                    dot = dot_bf16x2_u32(s_u4.w, p_u4.w, dot);
                }
            } else {
                const float4 s0 = *reinterpret_cast<const float4*>(state_ptr + off);
                const float4 s1 = *reinterpret_cast<const float4*>(state_ptr + off + 4);
                *reinterpret_cast<uint4*>(dst) = make_uint4(
                    pack_bf16x2_f32(s0.x, s0.y),
                    pack_bf16x2_f32(s0.z, s0.w),
                    pack_bf16x2_f32(s1.x, s1.y),
                    pack_bf16x2_f32(s1.z, s1.w)
                );
                if (partner_ptr != nullptr) {
                    const float4 p0 = *reinterpret_cast<const float4*>(partner_ptr + off);
                    const float4 p1 = *reinterpret_cast<const float4*>(partner_ptr + off + 4);
                    dot = fmaf(s0.x, p0.x, fmaf(s0.y, p0.y, fmaf(s0.z, p0.z, fmaf(s0.w, p0.w, dot))));
                    dot = fmaf(s1.x, p1.x, fmaf(s1.y, p1.y, fmaf(s1.z, p1.z, fmaf(s1.w, p1.w, dot))));
                }
            }
        }
    } else {
        // state layout: [V=128, K=128], row=v, col=k -> transpose into [K_64=64, V=128] (dst0/dst1).
        #pragma unroll
        for (int it = 0; it < 64; ++it) {
            const int elem = tid + it * 128;  // 0..8191
            const int v_idx = elem >> 6;      // 0..127
            const int r = elem & 63;          // 0..63 (local k)
            const int64_t off = static_cast<int64_t>(v_idx) * 128 + (k_base + r);
            const float sv = state_to_f32(state_ptr[off]);
            if (partner_ptr != nullptr) {
                dot = fmaf(sv, state_to_f32(partner_ptr[off]), dot);
            }
            const int vh = v_idx >> 6;
            const int vc = v_idx & 63;
            const int sw = (vc >> 3) ^ (r & 7);
            (vh == 0 ? dst0 : dst1)[r * 64 + sw * 8 + (vc & 7)] = __float2bfloat16_rn(sv);
        }
    }
    return dot;
}

template <typename TState, bool STATE_V_FIRST, bool HAS_DW>
__global__ __launch_bounds__(128, 2) void sm90_chunk_bwd_dqkwg_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ v_ptr,
    const __nv_bfloat16* __restrict__ do_ptr,
    const __nv_bfloat16* __restrict__ dv_ptr,
    const float* __restrict__ g_ptr,
    const TState* __restrict__ h_ptr,
    const TState* __restrict__ dh_ptr,
    const int32_t* __restrict__ chunk_starts,
    const int32_t* __restrict__ chunk_lens,
    __nv_bfloat16* __restrict__ dq_out,
    __nv_bfloat16* __restrict__ dk_out,
    __nv_bfloat16* __restrict__ dw_out,
    float* __restrict__ dg_out,
    int64_t H,
    int64_t HV,
    int64_t group,
    float scale
) {
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __nv_bfloat16* s_do0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 0);
    __nv_bfloat16* s_do1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 8192);
    __nv_bfloat16* s_v0  = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
    __nv_bfloat16* s_v1  = reinterpret_cast<__nv_bfloat16*>(smem_raw + 24576);
    __nv_bfloat16* s_dv0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 32768);
    __nv_bfloat16* s_dv1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 40960);
    __nv_bfloat16* s_S   = reinterpret_cast<__nv_bfloat16*>(smem_raw + 49152);
    __nv_bfloat16* s_St  = reinterpret_cast<__nv_bfloat16*>(smem_raw + 57344);
    __nv_bfloat16* s_q   = reinterpret_cast<__nv_bfloat16*>(smem_raw + 65536);
    __nv_bfloat16* s_k   = reinterpret_cast<__nv_bfloat16*>(smem_raw + 73728);
    __nv_bfloat16* s_h0  = reinterpret_cast<__nv_bfloat16*>(smem_raw + 81920);
    __nv_bfloat16* s_h1  = reinterpret_cast<__nv_bfloat16*>(smem_raw + 90112);
    float* s_g           = reinterpret_cast<float*>(smem_raw + 98304);
    float* s_red         = reinterpret_cast<float*>(smem_raw + 98560);

    const int tid = static_cast<int>(threadIdx.x);
    const int64_t c = static_cast<int64_t>(blockIdx.x);
    const int64_t hv = static_cast<int64_t>(blockIdx.y);
    const int64_t kh_idx = hv / group;
    const int64_t start = static_cast<int64_t>(chunk_starts[c]);
    const int valid_len = static_cast<int>(chunk_lens[c]);
    if (valid_len <= 0) return;
    const int last = valid_len - 1;

    const int64_t stride_h = H * 128;
    const int64_t stride_hv = HV * 128;
    const __nv_bfloat16* q_chunk  = q_ptr  + start * stride_h  + kh_idx * 128;
    const __nv_bfloat16* k_chunk  = k_ptr  + start * stride_h  + kh_idx * 128;
    const __nv_bfloat16* v_chunk  = v_ptr  + start * stride_hv + hv * 128;
    const __nv_bfloat16* do_chunk = do_ptr + start * stride_hv + hv * 128;
    const __nv_bfloat16* dv_chunk = HAS_DW ? (dv_ptr + start * stride_hv + hv * 128) : nullptr;
    __nv_bfloat16* dq_chunk = dq_out + start * stride_hv + hv * 128;
    __nv_bfloat16* dk_chunk = dk_out + start * stride_hv + hv * 128;
    __nv_bfloat16* dw_chunk = HAS_DW ? (dw_out + start * stride_hv + hv * 128) : nullptr;
    const int64_t state_off = (c * HV + hv) * (128 * 128);
    const TState* h_ch = h_ptr + state_off;
    const TState* dh_ch = dh_ptr + state_off;

    // Stage 1: Load g[64], do[64,128], v[64,128] (+ dv[64,128] if HAS_DW) via cp.async
    if (tid < 64) {
        s_g[tid] = (tid < valid_len) ? g_ptr[(start + tid) * HV + hv] : 0.0f;
    }
    load_tile_64x64_cpasync(s_do0, do_chunk, stride_hv, 0,  valid_len, tid);
    load_tile_64x64_cpasync(s_do1, do_chunk, stride_hv, 64, valid_len, tid);
    load_tile_64x64_cpasync(s_v0,  v_chunk,  stride_hv, 0,  valid_len, tid);
    load_tile_64x64_cpasync(s_v1,  v_chunk,  stride_hv, 64, valid_len, tid);
    if constexpr (HAS_DW) {
        load_tile_64x64_cpasync(s_dv0, dv_chunk, stride_hv, 0,  valid_len, tid);
        load_tile_64x64_cpasync(s_dv1, dv_chunk, stride_hv, 64, valid_len, tid);
    }
    cp_async_commit_wait();
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid_in_g = lane & 3;
    const int r0 = warp_id * 16 + gid;
    const int r1 = r0 + 8;
    const float g_last = s_g[last];
    const float g_r0 = (r0 < valid_len) ? s_g[r0] : 0.0f;
    const float g_r1 = (r1 < valid_len) ? s_g[r1] : 0.0f;
    const float exp_q_r0 = (r0 < valid_len) ? (exp2f(g_r0) * scale) : 0.0f;
    const float exp_q_r1 = (r1 < valid_len) ? (exp2f(g_r1) * scale) : 0.0f;
    const float exp_k_r0 = (r0 < valid_len) ? exp2f(g_last - g_r0) : 0.0f;
    const float exp_k_r1 = (r1 < valid_len) ? exp2f(g_last - g_r1) : 0.0f;

    // Stage 1b: scores[64, 64] = causal(do @ v^T * exp2(g_i - g_j) * scale) -> BF16 s_S
    float acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.0f;
    gemm_64x64x128_nt(acc, s_do0, s_do1, s_v0, s_v1);
    #pragma unroll
    for (int ng = 0; ng < 8; ++ng) {
        const int c0 = ng * 8 + tid_in_g * 2;
        const int c1 = c0 + 1;
        const float gc0 = s_g[c0];
        const float gc1 = s_g[c1];
        const float v00 = (r0 < valid_len && c0 <= r0) ? (acc[4 * ng + 0] * exp2f(g_r0 - gc0) * scale) : 0.0f;
        const float v01 = (r0 < valid_len && c1 <= r0) ? (acc[4 * ng + 1] * exp2f(g_r0 - gc1) * scale) : 0.0f;
        const float v10 = (r1 < valid_len && c0 <= r1) ? (acc[4 * ng + 2] * exp2f(g_r1 - gc0) * scale) : 0.0f;
        const float v11 = (r1 < valid_len && c1 <= r1) ? (acc[4 * ng + 3] * exp2f(g_r1 - gc1) * scale) : 0.0f;
        const int sw0 = (c0 >> 3) ^ (r0 & 7);
        const int sw1 = (c0 >> 3) ^ (r1 & 7);
        const int ci = c0 & 7;
        const __nv_bfloat16 b00 = __float2bfloat16_rn(v00);
        const __nv_bfloat16 b01 = __float2bfloat16_rn(v01);
        const __nv_bfloat16 b10 = __float2bfloat16_rn(v10);
        const __nv_bfloat16 b11 = __float2bfloat16_rn(v11);
        *reinterpret_cast<__nv_bfloat162*>(s_S + r0 * 64 + sw0 * 8 + ci) = __halves2bfloat162(b00, b01);
        *reinterpret_cast<__nv_bfloat162*>(s_S + r1 * 64 + sw1 * 8 + ci) = __halves2bfloat162(b10, b11);
        s_St[c0 * 64 + ((r0 >> 3) ^ (c0 & 7)) * 8 + (r0 & 7)] = b00;
        s_St[c1 * 64 + ((r0 >> 3) ^ (c1 & 7)) * 8 + (r0 & 7)] = b01;
        s_St[c0 * 64 + ((r1 >> 3) ^ (c0 & 7)) * 8 + (r1 & 7)] = b10;
        s_St[c1 * 64 + ((r1 >> 3) ^ (c1 & 7)) * 8 + (r1 & 7)] = b11;
    }

    float dg_q_r0 = 0.0f, dg_q_r1 = 0.0f;
    float dg_k_r0 = 0.0f, dg_k_r1 = 0.0f;
    float dg_last_state = 0.0f;
    float dg_last_dk = 0.0f;

    // Stage 2: Loop over K halves (kh = 0 -> K[0:64], kh = 1 -> K[64:128])
    #pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        const int k_off = kh * 64;
        load_tile_64x64_cpasync(s_q, q_chunk, stride_h, k_off, valid_len, tid);
        load_tile_64x64_cpasync(s_k, k_chunk, stride_h, k_off, valid_len, tid);
        dg_last_state += load_state_half_64x128<TState, STATE_V_FIRST>(s_h0, s_h1, h_ch, dh_ch, kh, tid);
        cp_async_commit_wait();
        __syncthreads();

        // 2a. dq_half = (do @ h_half^T) * exp2(g) * scale + S @ k_half
        gemm_64x64x128_nt(acc, s_do0, s_do1, s_h0, s_h1);
        #pragma unroll
        for (int ng = 0; ng < 8; ++ng) {
            acc[4 * ng + 0] *= exp_q_r0;
            acc[4 * ng + 1] *= exp_q_r0;
            acc[4 * ng + 2] *= exp_q_r1;
            acc[4 * ng + 3] *= exp_q_r1;
        }
        gemm_64x64x64_acc_mn(acc, s_S, s_k);
        #pragma unroll
        for (int ng = 0; ng < 8; ++ng) {
            const int c0 = ng * 8 + tid_in_g * 2;
            const int sw0 = (c0 >> 3) ^ (r0 & 7);
            const int sw1 = (c0 >> 3) ^ (r1 & 7);
            const int ci = c0 & 7;
            if (r0 < valid_len) {
                const float2 q0f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_q + r0 * 64 + sw0 * 8 + ci));
                dg_q_r0 = fmaf(acc[4 * ng + 0], q0f.x, fmaf(acc[4 * ng + 1], q0f.y, dg_q_r0));
                *reinterpret_cast<__nv_bfloat162*>(dq_chunk + static_cast<int64_t>(r0) * stride_hv + k_off + c0) =
                    __floats2bfloat162_rn(acc[4 * ng + 0], acc[4 * ng + 1]);
            }
            if (r1 < valid_len) {
                const float2 q1f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_q + r1 * 64 + sw1 * 8 + ci));
                dg_q_r1 = fmaf(acc[4 * ng + 2], q1f.x, fmaf(acc[4 * ng + 3], q1f.y, dg_q_r1));
                *reinterpret_cast<__nv_bfloat162*>(dq_chunk + static_cast<int64_t>(r1) * stride_hv + k_off + c0) =
                    __floats2bfloat162_rn(acc[4 * ng + 2], acc[4 * ng + 3]);
            }
        }

        // 2b. Optional dw_half = -(dv @ h_half^T) (reuses s_h0/s_h1 already in SMEM!)
        if constexpr (HAS_DW) {
            gemm_64x64x128_nt(acc, s_dv0, s_dv1, s_h0, s_h1);
            #pragma unroll
            for (int ng = 0; ng < 8; ++ng) {
                const int c0 = ng * 8 + tid_in_g * 2;
                if (r0 < valid_len) {
                    *reinterpret_cast<__nv_bfloat162*>(dw_chunk + static_cast<int64_t>(r0) * stride_hv + k_off + c0) =
                        __floats2bfloat162_rn(-acc[4 * ng + 0], -acc[4 * ng + 1]);
                }
                if (r1 < valid_len) {
                    *reinterpret_cast<__nv_bfloat162*>(dw_chunk + static_cast<int64_t>(r1) * stride_hv + k_off + c0) =
                        __floats2bfloat162_rn(-acc[4 * ng + 2], -acc[4 * ng + 3]);
                }
            }
        }

        // 2c. Load dh_half into s_h0/s_h1 (reusing SMEM), compute dk_half = (v @ dh_half^T)*exp2(g_last-g) + S^T @ q_half
        __syncthreads();
        load_state_half_64x128<TState, STATE_V_FIRST>(s_h0, s_h1, dh_ch, nullptr, kh, tid);
        __syncthreads();

        gemm_64x64x128_nt(acc, s_v0, s_v1, s_h0, s_h1);
        #pragma unroll
        for (int ng = 0; ng < 8; ++ng) {
            const int c0 = ng * 8 + tid_in_g * 2;
            const int sw0 = (c0 >> 3) ^ (r0 & 7);
            const int sw1 = (c0 >> 3) ^ (r1 & 7);
            const int ci = c0 & 7;
            acc[4 * ng + 0] *= exp_k_r0;
            acc[4 * ng + 1] *= exp_k_r0;
            acc[4 * ng + 2] *= exp_k_r1;
            acc[4 * ng + 3] *= exp_k_r1;
            if (r0 < valid_len) {
                const float2 k0f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_k + r0 * 64 + sw0 * 8 + ci));
                dg_last_dk = fmaf(acc[4 * ng + 0], k0f.x, fmaf(acc[4 * ng + 1], k0f.y, dg_last_dk));
            }
            if (r1 < valid_len) {
                const float2 k1f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_k + r1 * 64 + sw1 * 8 + ci));
                dg_last_dk = fmaf(acc[4 * ng + 2], k1f.x, fmaf(acc[4 * ng + 3], k1f.y, dg_last_dk));
            }
        }
        gemm_64x64x64_acc_mn(acc, s_St, s_q);
        #pragma unroll
        for (int ng = 0; ng < 8; ++ng) {
            const int c0 = ng * 8 + tid_in_g * 2;
            const int sw0 = (c0 >> 3) ^ (r0 & 7);
            const int sw1 = (c0 >> 3) ^ (r1 & 7);
            const int ci = c0 & 7;
            if (r0 < valid_len) {
                const float2 k0f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_k + r0 * 64 + sw0 * 8 + ci));
                dg_k_r0 = fmaf(acc[4 * ng + 0], k0f.x, fmaf(acc[4 * ng + 1], k0f.y, dg_k_r0));
                *reinterpret_cast<__nv_bfloat162*>(dk_chunk + static_cast<int64_t>(r0) * stride_hv + k_off + c0) =
                    __floats2bfloat162_rn(acc[4 * ng + 0], acc[4 * ng + 1]);
            }
            if (r1 < valid_len) {
                const float2 k1f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_k + r1 * 64 + sw1 * 8 + ci));
                dg_k_r1 = fmaf(acc[4 * ng + 2], k1f.x, fmaf(acc[4 * ng + 3], k1f.y, dg_k_r1));
                *reinterpret_cast<__nv_bfloat162*>(dk_chunk + static_cast<int64_t>(r1) * stride_hv + k_off + c0) =
                    __floats2bfloat162_rn(acc[4 * ng + 2], acc[4 * ng + 3]);
            }
        }
        __syncthreads();
    }

    // Stage 3: Reduce dg_last_state & dg_last_dk across all 128 threads, and row dg across 4 threads/group
    float dg_last_local = dg_last_state * exp2f(g_last) + dg_last_dk;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        dg_last_local += __shfl_xor_sync(0xffffffffu, dg_last_local, off);
    }
    if (lane == 0) s_red[warp_id] = dg_last_local;
    __syncthreads();
    const float dg_last_total = s_red[0] + s_red[1] + s_red[2] + s_red[3];

    float dg_r0 = dg_q_r0 - dg_k_r0;
    float dg_r1 = dg_q_r1 - dg_k_r1;
    dg_r0 += __shfl_xor_sync(0xffffffffu, dg_r0, 1);
    dg_r0 += __shfl_xor_sync(0xffffffffu, dg_r0, 2);
    dg_r1 += __shfl_xor_sync(0xffffffffu, dg_r1, 1);
    dg_r1 += __shfl_xor_sync(0xffffffffu, dg_r1, 2);

    if (tid_in_g == 0) {
        if (r0 < valid_len) dg_out[(start + r0) * HV + hv] = dg_r0 + (r0 == last ? dg_last_total : 0.0f);
        if (r1 < valid_len) dg_out[(start + r1) * HV + hv] = dg_r1 + (r1 == last ? dg_last_total : 0.0f);
    }
}

template <typename TState, bool STATE_V_FIRST, bool HAS_DW>
void launch_gdn_bwd_impl(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor d_o,
    c10::optional<torch::Tensor> dv_opt, torch::Tensor g, torch::Tensor h, torch::Tensor dh,
    torch::Tensor c_starts, torch::Tensor c_lens,
    torch::Tensor dq, torch::Tensor dk, c10::optional<torch::Tensor> dw_opt, torch::Tensor dg,
    int64_t H, int64_t HV, int64_t group, float scale
) {
    constexpr int SMEM_BYTES = 99328;
    static bool attr_set = false;
    auto* fn = sm90_chunk_bwd_dqkwg_kernel<TState, STATE_V_FIRST, HAS_DW>;
    if (!attr_set) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        attr_set = true;
    }
    const dim3 grid(static_cast<unsigned int>(c_starts.size(0)), static_cast<unsigned int>(HV), 1);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(q.device().index());
    fn<<<grid, 128, SMEM_BYTES, st>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(d_o.data_ptr<at::BFloat16>()),
        HAS_DW ? reinterpret_cast<const __nv_bfloat16*>(dv_opt->data_ptr<at::BFloat16>()) : nullptr,
        g.data_ptr<float>(),
        reinterpret_cast<const TState*>(h.data_ptr()),
        reinterpret_cast<const TState*>(dh.data_ptr()),
        c_starts.data_ptr<int32_t>(),
        c_lens.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(dq.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(dk.data_ptr<at::BFloat16>()),
        HAS_DW ? reinterpret_cast<__nv_bfloat16*>(dw_opt->data_ptr<at::BFloat16>()) : nullptr,
        dg.data_ptr<float>(),
        H, HV, group, scale
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

std::vector<torch::Tensor> sm90_chunk_bwd_dqkwg_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor d_o,
    c10::optional<torch::Tensor> dv_opt, torch::Tensor g, torch::Tensor h, torch::Tensor dh,
    torch::Tensor c_starts, torch::Tensor c_lens,
    int64_t H, int64_t HV, float scale, bool state_v_first, bool zero_out
) {
    const at::cuda::CUDAGuard guard(q.device());
    const int64_t N = q.size(0);
    const int64_t group = HV / H;
    const bool has_dw = dv_opt.has_value() && dv_opt->defined();
    auto dq = zero_out ? torch::zeros({N, HV, 128}, q.options()) : torch::empty({N, HV, 128}, q.options());
    auto dk = zero_out ? torch::zeros({N, HV, 128}, k.options()) : torch::empty({N, HV, 128}, k.options());
    auto dw = has_dw ? (zero_out ? torch::zeros({N, HV, 128}, q.options()) : torch::empty({N, HV, 128}, q.options())) : torch::Tensor();
    auto dg = zero_out ? torch::zeros({N, HV}, g.options().dtype(torch::kFloat32)) : torch::empty({N, HV}, g.options().dtype(torch::kFloat32));
    if (c_starts.size(0) == 0 || N == 0) {
        return {dq, dk, dw, dg};
    }
    const bool state_bf16 = (h.scalar_type() == at::kBFloat16);
    TORCH_CHECK(h.scalar_type() == dh.scalar_type(), "h and dh dtype mismatch");
    TORCH_CHECK(state_bf16 || h.scalar_type() == at::kFloat, "h/dh must be bf16 or fp32");
    if (state_bf16) {
        if (state_v_first) {
            if (has_dw) launch_gdn_bwd_impl<__nv_bfloat16, true, true>(q, k, v, d_o, dv_opt, g, h, dh, c_starts, c_lens, dq, dk, dw, dg, H, HV, group, scale);
            else        launch_gdn_bwd_impl<__nv_bfloat16, true, false>(q, k, v, d_o, dv_opt, g, h, dh, c_starts, c_lens, dq, dk, dw, dg, H, HV, group, scale);
        } else {
            if (has_dw) launch_gdn_bwd_impl<__nv_bfloat16, false, true>(q, k, v, d_o, dv_opt, g, h, dh, c_starts, c_lens, dq, dk, dw, dg, H, HV, group, scale);
            else        launch_gdn_bwd_impl<__nv_bfloat16, false, false>(q, k, v, d_o, dv_opt, g, h, dh, c_starts, c_lens, dq, dk, dw, dg, H, HV, group, scale);
        }
    } else {
        if (state_v_first) {
            if (has_dw) launch_gdn_bwd_impl<float, true, true>(q, k, v, d_o, dv_opt, g, h, dh, c_starts, c_lens, dq, dk, dw, dg, H, HV, group, scale);
            else        launch_gdn_bwd_impl<float, true, false>(q, k, v, d_o, dv_opt, g, h, dh, c_starts, c_lens, dq, dk, dw, dg, H, HV, group, scale);
        } else {
            if (has_dw) launch_gdn_bwd_impl<float, false, true>(q, k, v, d_o, dv_opt, g, h, dh, c_starts, c_lens, dq, dk, dw, dg, H, HV, group, scale);
            else        launch_gdn_bwd_impl<float, false, false>(q, k, v, d_o, dv_opt, g, h, dh, c_starts, c_lens, dq, dk, dw, dg, H, HV, group, scale);
        }
    }
    return {dq, dk, dw, dg};
}
"""

_CPP_SRC = """
#include <torch/extension.h>
std::vector<torch::Tensor> sm90_chunk_bwd_dqkwg_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor d_o,
    c10::optional<torch::Tensor> dv_opt, torch::Tensor g, torch::Tensor h, torch::Tensor dh,
    torch::Tensor c_starts, torch::Tensor c_lens,
    int64_t H, int64_t HV, float scale, bool state_v_first, bool zero_out);
"""


def _is_hopper_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability()
    return major == 9 and minor >= 0


def get_gated_delta_ptx_ext():
    """Compile/load the pure SM90A WGMMA GatedDeltaNet backward extension (fcntl.flock + content-hashed)."""
    global _gdn_ext, _gdn_failed
    if _gdn_ext is not None:
        return _gdn_ext
    if _gdn_failed or not _is_hopper_cuda():
        return None
    with _gdn_lock:
        if _gdn_ext is not None:
            return _gdn_ext
        if _gdn_failed:
            return None
        digest = hashlib.sha256((_CPP_SRC + _CUDA_SRC).encode()).hexdigest()[:12]
        name = f"halo_gdn_sm90_ptx_ext_{digest}"
        root = Path(os.environ.get("TORCH_EXTENSIONS_DIR") or (Path(tempfile.gettempdir()) / "halo_ptx_ext"))
        bdir = root / name
        bdir.mkdir(parents=True, exist_ok=True)
        lock_file = root / f"{name}.lock"
        try:
            with open(lock_file, "w") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                try:
                    _gdn_ext = load_inline(
                        name=name,
                        cpp_sources=[_CPP_SRC],
                        cuda_sources=[_CUDA_SRC],
                        functions=["sm90_chunk_bwd_dqkwg_cuda"],
                        build_directory=str(bdir),
                        extra_cuda_cflags=[
                            "-O3",
                            "-std=c++17",
                            "--expt-relaxed-constexpr",
                            "-gencode=arch=compute_90a,code=sm_90a",
                            "-Xptxas=-v",
                        ],
                        with_cuda=True,
                        verbose=False,
                    )
                finally:
                    fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        except Exception:
            _gdn_failed = True
            return None
        return _gdn_ext


def _chunk_starts_and_lens(
    batch: int,
    length: int,
    chunk_size: int,
    cu_seqlens: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cu_seqlens is None:
        n_c = (length + chunk_size - 1) // chunk_size
        base = torch.arange(0, n_c * chunk_size, chunk_size, device=device, dtype=torch.int32)
        b_off = torch.arange(batch, device=device, dtype=torch.int32)[:, None] * length
        starts = (b_off + base[None, :]).reshape(-1)
        lens = (length - base).clamp(max=chunk_size).expand(batch, n_c).reshape(-1).contiguous()
        return starts.contiguous(), lens
    if chunk_indices is None:
        lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        counts = (lengths + chunk_size - 1) // chunk_size
        segments = torch.repeat_interleave(torch.arange(len(counts), device=device), counts)
        first = torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
        chunk_indices = torch.stack((segments, torch.arange(len(segments), device=device) - first), dim=1)
    seg = chunk_indices[:, 0].long()
    chk = chunk_indices[:, 1].long()
    starts = (cu_seqlens[seg].long() + chk * chunk_size).to(torch.int32).contiguous()
    ends = cu_seqlens[seg + 1].long()
    lens = (
        (ends - (cu_seqlens[seg].long() + chk * chunk_size)).clamp(min=0, max=chunk_size).to(torch.int32).contiguous()
    )
    return starts, lens


def try_sm90_ptx_chunk_bwd_dqkwg(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    w: torch.Tensor | None,
    g: torch.Tensor,
    dv: torch.Tensor | None,
    scale: float,
    state_v_first: bool,
    cu_seqlens: torch.LongTensor | None,
    chunk_size: int,
    chunk_indices: torch.LongTensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor] | None:
    """Fast SM90A WGMMA path for BT=64, K=128, V=128 BF16 GatedDeltaNet backward; returns None to fall back."""
    if chunk_size != 64 or not q.is_cuda or q.dtype != torch.bfloat16:
        return None
    if k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16 or do.dtype != torch.bfloat16:
        return None
    if k.shape[-1] != 128 or v.shape[-1] != 128:
        return None
    if h.dtype not in (torch.bfloat16, torch.float32) or dh.dtype not in (torch.bfloat16, torch.float32):
        return None
    if w is not None and (dv is None or w.dtype != torch.bfloat16):
        return None
    ext = get_gated_delta_ptx_ext()
    if ext is None:
        return None
    batch, length, heads, key_dim = k.shape
    value_heads = v.shape[2]
    if value_heads % heads != 0:
        return None
    group = value_heads // heads
    n_tok = batch * length
    starts, lens = _chunk_starts_and_lens(batch, length, chunk_size, cu_seqlens, chunk_indices, q.device)
    qf = q.reshape(n_tok, heads, key_dim).contiguous()
    kf = k.reshape(n_tok, heads, key_dim).contiguous()
    vf = v.reshape(n_tok, value_heads, 128).contiguous()
    dof = do.reshape(n_tok, value_heads, 128).contiguous()
    dvf = (
        dv.reshape(n_tok, value_heads, 128).to(torch.bfloat16).contiguous()
        if (w is not None and dv is not None)
        else None
    )
    gf = g.reshape(n_tok, value_heads).to(torch.float32).contiguous()
    st_dt = h.dtype if h.dtype == dh.dtype else torch.float32
    hf = h.reshape(-1, value_heads, 128, 128).to(st_dt).contiguous()
    dhf = dh.reshape(-1, value_heads, 128, 128).to(st_dt).contiguous()
    dq_hv, dk_hv, dw_hv, dg_f = ext.sm90_chunk_bwd_dqkwg_cuda(
        qf,
        kf,
        vf,
        dof,
        dvf,
        gf,
        hf,
        dhf,
        starts,
        lens,
        heads,
        value_heads,
        float(scale),
        bool(state_v_first),
        bool(cu_seqlens is not None),
    )
    dq = dq_hv.view(batch, length, value_heads, key_dim)
    dk = dk_hv.view(batch, length, value_heads, key_dim)
    if group != 1:
        dq = dq.view(batch, length, heads, group, key_dim).sum(3)
        dk = dk.view(batch, length, heads, group, key_dim).sum(3)
    dw_out = None if w is None else dw_hv.view_as(w)
    dg_out = dg_f.to(torch.promote_types(g.dtype, torch.float32)).view_as(g)
    return dq, dk, dw_out, dg_out
