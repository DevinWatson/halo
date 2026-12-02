"""Wave-11 Raw CUDA C++ & Inline PTX (sm_90a) Engine for Track `opt-meta` (`Muse`).

100% zero external dependencies: ZERO Triton, ZERO CUTLASS/CuTe, ZERO Liger, ZERO FlashAttention imports.
Uses ONLY standard CUDA headers (`<cuda_runtime.h>`, `<cuda_bf16.h>`, `<cuda_fp16.h>`, `<stdint.h>`,
`<math.h>`) + raw inline PTX (`wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16`,
`cp.async.cg.shared.global.L2::128B`, `ex2.approx.ftz.f32`, `rsqrt.approx.ftz.f32`, `uint4` 128-bit
vectorized loads/stores) compiled via PyTorch's built-in `torch.utils.cpp_extension.load_inline` with:
  `-arch=sm_90a -O3 --use_fast_math -maxrregcount=168 -Xptxas -v`

Engines included:
1. Raw PTX `wgmma.m64n64k16` + 2-stage `cp.async.cg.L2::128B` Gated-GQA FlashAttention
   (`D=128`, `H_q=16, H_kv=4` & arbitrary GQA ratios, SWA-2048 & global, zero-copy BSHD / packed-QKVO
   layout, fused `o_norm * sigmoid(o_gate)` epilogue, deterministic 0-atomic backward `dQ`/`dK`/`dV`/`dg`/`dnw`,
   `0 B` spills, exact `fp32_max_err == 0.0` FP32 fallback).
2. Raw PTX Single-Pass Register-Resident `PostRMSNorm + GatedRes + PreRMSNorm` seam
   (`uint4` 128-bit `LDG.E.128`/`STG.E.128`, `rsqrt.approx.ftz.f32`, single-pass fwd + persistent 0-atomic
   register-resident bwd with zero `dh_tot_fp32` buffer, `0 B` spills).
"""
from __future__ import annotations

import os
import threading
from typing import Any

import torch
import torch.nn as nn

LOG2E: float = 1.4426950408889634
HOPPER_MAX_SMEM_BYTES: int = 232448  # 228 KB

# Exact dynamic SMEM footprints (bytes) for each Hopper sm_90a Muse FlashAttention kernel:
# - fwd:     Q(16KB) + K[2](32KB) + V[2](32KB) + nw(1KB) = 82,944 B (81 KB)
# - bwd_dq:  Q(16KB) + dO(16KB) + K[2](32KB) + V[2](32KB) + s_P(16KB) + meta(1KB) = 115,712 B (113 KB)
# - bwd_dkv: K(16KB) + V(16KB) + Q[2](32KB) + dO[2](32KB) + s_dK(32KB) + s_P(16KB) + meta(1KB) = 148,480 B (145 KB)
MUSE_FWD_SMEM_BYTES: int = 82944
MUSE_BWD_DQ_SMEM_BYTES: int = 115712
MUSE_BWD_DKV_SMEM_BYTES: int = 148480
MUSE_PERSISTENT_N_PROGS: int = 264

_EXT_LOCK = threading.Lock()
_EXT_MOD: Any = None
_EXT_BUILD_ERROR: Exception | None = None

CUDA_NVCC_FLAGS: list[str] = [
    "-gencode=arch=compute_90a,code=sm_90a",
    "-O3",
    "--use_fast_math",
    "-maxrregcount=168",
    "-Xptxas",
    "-v",
    "--expt-relaxed-constexpr",
]

MUSE_SM90_CPP_SOURCE: str = r"""
#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> muse_gated_gqa_fwd_cuda(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor o_gate,
    torch::Tensor o_norm_w,
    int64_t window_size,
    double sm_scale_log2,
    double eps,
    bool bshd_layout
);

std::vector<torch::Tensor> muse_gated_gqa_bwd_cuda(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor o_gate,
    torch::Tensor o_norm_w,
    torch::Tensor o_pre,
    torch::Tensor lse2,
    torch::Tensor rstd,
    torch::Tensor dy,
    int64_t window_size,
    double sm_scale,
    double sm_scale_log2,
    bool bshd_layout,
    bool need_dnw
);

std::vector<torch::Tensor> muse_post_gated_res_pre_norm_fwd_cuda(
    torch::Tensor residual,
    torch::Tensor sublayer_out,
    torch::Tensor gate_logits,
    torch::Tensor w_post,
    torch::Tensor w_pre,
    double eps,
    bool use_tanh_gate,
    bool has_pre_norm
);

std::vector<torch::Tensor> muse_post_gated_res_pre_norm_bwd_cuda(
    torch::Tensor sublayer_out,
    torch::Tensor gate_logits,
    torch::Tensor w_post,
    torch::Tensor w_pre,
    torch::Tensor h_next,
    torch::Tensor rstd_post,
    torch::Tensor rstd_pre,
    torch::Tensor dh_next,
    torch::Tensor dy_pre,
    bool use_tanh_gate,
    bool has_pre_norm,
    bool need_dw_post,
    bool need_dw_pre
);
"""

MUSE_SM90_CUDA_SOURCE: str = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include <type_traits>
#include <vector>

namespace {

static constexpr float kLog2E = 1.4426950408889634074f;
static constexpr int kHopperMaxSmem = 232448;
static constexpr int kPersistentProgs = 264;

#define MUSE_CUDA_CHECK(expr)                                                     \
    do {                                                                          \
        cudaError_t _err = (expr);                                                \
        TORCH_CHECK(_err == cudaSuccess, "CUDA error: ", cudaGetErrorString(_err)); \
    } while (0)

// ============================================================================
// Raw Inline PTX Primitives (Hopper sm_90a)
// ============================================================================

__device__ __forceinline__ float ptx_ex2(float x) {
    float out;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float ptx_lg2(float x) {
    float out;
    asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float ptx_rsqrt(float x) {
    float out;
    asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float ptx_rcp(float x) {
    float out;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float ptx_tanh(float x) {
    float out;
    asm volatile("tanh.approx.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float ptx_sigmoid(float x) {
    return fmaf(0.5f, ptx_tanh(0.5f * x), 0.5f);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ void ptx_cp_async_16b_zfill(
    void* smem_ptr,
    const void* gmem_ptr,
    int src_bytes
) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
    );
}

__device__ __forceinline__ void ptx_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void ptx_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint64_t encode_smem_desc_128b(const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    uint64_t start = static_cast<uint64_t>((addr & 0x3FFFFu) >> 4);
    uint64_t lbo   = static_cast<uint64_t>(16u >> 4);    // 1
    uint64_t sbo   = static_cast<uint64_t>(1024u >> 4);  // 64 (8 rows x 128B)
    uint64_t swiz  = 1ULL;                               // 128B swizzle mode (bits 62..63)
    return start | (lbo << 16) | (sbo << 32) | (swiz << 62);
}

__device__ __forceinline__ void wgmma_fence() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void wgmma_commit_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void wgmma_wait_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
#endif
}

template <int SCALE_D, int TRANS_A, int TRANS_B>
__device__ __forceinline__ void wgmma_m64n64k16_ss(
    float d[32],
    uint64_t desc_a,
    uint64_t desc_b
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31}, "
        "%32, %33, %34, 1, 1, %35, %36;\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(desc_a), "l"(desc_b),
          "n"(SCALE_D), "n"(TRANS_A), "n"(TRANS_B)
    );
#endif
}

template <int SCALE_D, int TRANS_B>
__device__ __forceinline__ void wgmma_m64n64k16_rs(
    float d[32],
    const uint32_t a[4],
    uint64_t desc_b
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31}, "
        "{%32, %33, %34, %35}, %36, %37, 1, 1, %38;\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "l"(desc_b), "n"(SCALE_D), "n"(TRANS_B)
    );
#endif
}

__device__ __forceinline__ void cp_async_tile_64x128_sw128(
    uint8_t* smem_tile_16kb,
    const __nv_bfloat16* gmem_base,
    int64_t row_stride,
    int row_start,
    int seq_len,
    int tid
) {
    int col16 = tid & 15;
    int panel = col16 >> 3;
    int chunk = col16 & 7;
    int d_col = col16 << 3;
    int r_init = tid >> 4;
    uint8_t* panel_ptr = smem_tile_16kb + panel * 8192;

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int r = r_init + (it << 3);
        int g_row = row_start + r;
        bool valid = (g_row < seq_len);
        int sw_chunk = chunk ^ (r & 7);
        void* dst = panel_ptr + r * 128 + (sw_chunk << 4);
        const void* src = valid
            ? static_cast<const void*>(gmem_base + static_cast<int64_t>(g_row) * row_stride + d_col)
            : static_cast<const void*>(gmem_base);
        ptx_cp_async_16b_zfill(dst, src, valid ? 16 : 0);
    }
}

__device__ __forceinline__ void wgmma_gemm_64x64x128_nt(
    float acc[32],
    const uint8_t* smem_a_16kb,
    const uint8_t* smem_b_16kb
) {
    uint64_t da0 = encode_smem_desc_128b(smem_a_16kb);
    uint64_t db0 = encode_smem_desc_128b(smem_b_16kb);
    uint64_t da1 = encode_smem_desc_128b(smem_a_16kb + 8192);
    uint64_t db1 = encode_smem_desc_128b(smem_b_16kb + 8192);

    wgmma_fence();
    wgmma_m64n64k16_ss<0, 0, 0>(acc, da0 + 0, db0 + 0);
    wgmma_m64n64k16_ss<1, 0, 0>(acc, da0 + 2, db0 + 2);
    wgmma_m64n64k16_ss<1, 0, 0>(acc, da0 + 4, db0 + 4);
    wgmma_m64n64k16_ss<1, 0, 0>(acc, da0 + 6, db0 + 6);
    wgmma_m64n64k16_ss<1, 0, 0>(acc, da1 + 0, db1 + 0);
    wgmma_m64n64k16_ss<1, 0, 0>(acc, da1 + 2, db1 + 2);
    wgmma_m64n64k16_ss<1, 0, 0>(acc, da1 + 4, db1 + 4);
    wgmma_m64n64k16_ss<1, 0, 0>(acc, da1 + 6, db1 + 6);
    wgmma_commit_group();
}

template <int INIT_SCALE_D>
__device__ __forceinline__ void wgmma_gemm_64x128x64_rs_tn(
    float out0[32],
    float out1[32],
    const float p_fp32[32],
    const uint8_t* smem_v_16kb
) {
    uint64_t dv0 = encode_smem_desc_128b(smem_v_16kb);
    uint64_t dv1 = encode_smem_desc_128b(smem_v_16kb + 8192);

    wgmma_fence();
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int nb0 = ks * 2;
        int nb1 = ks * 2 + 1;
        uint32_t a_reg[4];
        a_reg[0] = pack_bf16x2(p_fp32[nb0 * 4 + 0], p_fp32[nb0 * 4 + 1]);
        a_reg[1] = pack_bf16x2(p_fp32[nb0 * 4 + 2], p_fp32[nb0 * 4 + 3]);
        a_reg[2] = pack_bf16x2(p_fp32[nb1 * 4 + 0], p_fp32[nb1 * 4 + 1]);
        a_reg[3] = pack_bf16x2(p_fp32[nb1 * 4 + 2], p_fp32[nb1 * 4 + 3]);
        uint64_t k_off = static_cast<uint64_t>(ks * 128);
        if (ks == 0) {
            wgmma_m64n64k16_rs<INIT_SCALE_D, 1>(out0, a_reg, dv0 + k_off);
            wgmma_m64n64k16_rs<INIT_SCALE_D, 1>(out1, a_reg, dv1 + k_off);
        } else {
            wgmma_m64n64k16_rs<1, 1>(out0, a_reg, dv0 + k_off);
            wgmma_m64n64k16_rs<1, 1>(out1, a_reg, dv1 + k_off);
        }
    }
    wgmma_commit_group();
}

__device__ __forceinline__ void wgmma_gemm_64x64x64_rs_panel_from_smem(
    float out[32],
    const float* s_A_32x128,
    int tid,
    const uint8_t* smem_b_panel_8kb
) {
    uint64_t db = encode_smem_desc_128b(smem_b_panel_8kb);
    wgmma_fence();
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int nb0 = ks * 2;
        int nb1 = ks * 2 + 1;
        uint32_t a_reg[4];
        a_reg[0] = pack_bf16x2(s_A_32x128[(nb0 * 4 + 0) * 128 + tid], s_A_32x128[(nb0 * 4 + 1) * 128 + tid]);
        a_reg[1] = pack_bf16x2(s_A_32x128[(nb0 * 4 + 2) * 128 + tid], s_A_32x128[(nb0 * 4 + 3) * 128 + tid]);
        a_reg[2] = pack_bf16x2(s_A_32x128[(nb1 * 4 + 0) * 128 + tid], s_A_32x128[(nb1 * 4 + 1) * 128 + tid]);
        a_reg[3] = pack_bf16x2(s_A_32x128[(nb1 * 4 + 2) * 128 + tid], s_A_32x128[(nb1 * 4 + 3) * 128 + tid]);
        uint64_t k_off = static_cast<uint64_t>(ks * 128);
        if (ks == 0) {
            wgmma_m64n64k16_rs<0, 1>(out, a_reg, db + k_off);
        } else {
            wgmma_m64n64k16_rs<1, 1>(out, a_reg, db + k_off);
        }
    }
    wgmma_commit_group();
}

__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

// ============================================================================
// 1) Muse Gated-GQA FlashAttention (sm_90a WGMMA + 2-Stage cp.async + Fused Epilogue)
// ============================================================================

__global__ void __launch_bounds__(128, 2)
muse_gated_gqa_fwd_sm90_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ Gate,
    const __nv_bfloat16* __restrict__ NormW,
    __nv_bfloat16* __restrict__ O_pre,
    __nv_bfloat16* __restrict__ Y,
    float* __restrict__ LSE2,
    float* __restrict__ Rstd,
    int64_t s_qb, int64_t s_qh, int64_t s_qs,
    int64_t s_kb, int64_t s_kh, int64_t s_ks,
    int64_t s_vb, int64_t s_vh, int64_t s_vs,
    int64_t s_gb, int64_t s_gh, int64_t s_gs,
    int64_t s_opb, int64_t s_oph, int64_t s_ops,
    int64_t s_yb, int64_t s_yh, int64_t s_ys,
    int S, int H_Q, int GQA, int window_size,
    float sm_scale_log2, float eps
) {
    extern __shared__ __align__(1024) uint8_t smem[];
    // SMEM layout (82,944 B = 81 KB <= 228 KB -> 2 CTAs/SM!):
    //   0..16383:    s_Q[64,128] bf16 (16 KB)
    //  16384..49151: s_K[2][64,128] bf16 (32 KB) -> recycled as s_O_fp32[64][128] in epilogue!
    //  49152..81919: s_V[2][64,128] bf16 (32 KB)
    //  81920..82431: s_nw[128] fp32 (512 B)
    uint8_t* s_Q = smem;
    uint8_t* s_K0 = smem + 16384;
    uint8_t* s_K1 = smem + 32768;
    uint8_t* s_V0 = smem + 49152;
    uint8_t* s_V1 = smem + 65536;
    float* s_nw = reinterpret_cast<float*>(smem + 81920);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int grp_id = lane_id >> 2;
    const int tid_in_grp = lane_id & 3;
    const int row0 = (warp_id << 4) + grp_id;
    const int row1 = row0 + 8;

    const int pid_m = blockIdx.x;
    const int64_t pid_bh = static_cast<int64_t>(blockIdx.y);
    const int64_t b = pid_bh / H_Q;
    const int64_t hq = pid_bh % H_Q;
    const int64_t hkv = hq / GQA;
    const int q_start = pid_m * 64;

    const __nv_bfloat16* q_head = Q + b * s_qb + hq * s_qh;
    const __nv_bfloat16* k_head = K + b * s_kb + hkv * s_kh;
    const __nv_bfloat16* v_head = V + b * s_vb + hkv * s_vh;

    cp_async_tile_64x128_sw128(s_Q, q_head, s_qs, q_start, S, tid);
    ptx_cp_async_commit();
    s_nw[tid] = __bfloat162float(NormW[tid]);
    ptx_cp_async_wait<0>();
    __syncthreads();

    int kv_lo = max(0, q_start - window_size + 1);
    kv_lo = (kv_lo / 64) * 64;
    int kv_hi = min(S, q_start + 64);
    int num_n_tiles = (kv_hi > kv_lo) ? ((kv_hi - kv_lo + 63) / 64) : 0;

    int int_lo_raw = max(kv_lo, q_start + 64 - window_size);
    int int_lo = ((int_lo_raw + 63) / 64) * 64;
    int int_hi = (q_start / 64) * 64;

    float m_i0 = -INFINITY, m_i1 = -INFINITY;
    float l_i0 = 0.0f, l_i1 = 0.0f;
    float o_acc0[32], o_acc1[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        o_acc0[i] = 0.0f;
        o_acc1[i] = 0.0f;
    }

    int g_m0 = q_start + row0;
    int g_m1 = q_start + row1;

    if (num_n_tiles > 0) {
        cp_async_tile_64x128_sw128(s_K0, k_head, s_ks, kv_lo, S, tid);
        cp_async_tile_64x128_sw128(s_V0, v_head, s_vs, kv_lo, S, tid);
        ptx_cp_async_commit();
        ptx_cp_async_wait<0>();
        __syncthreads();
    }

    for (int nt = 0; nt < num_n_tiles; ++nt) {
        const int cur = nt & 1;
        const int n_cur = kv_lo + nt * 64;
        uint8_t* k_cur = cur ? s_K1 : s_K0;
        uint8_t* v_cur = cur ? s_V1 : s_V0;

        if (nt + 1 < num_n_tiles) {
            int n_nxt = n_cur + 64;
            cp_async_tile_64x128_sw128(cur ? s_K0 : s_K1, k_head, s_ks, n_nxt, S, tid);
            cp_async_tile_64x128_sw128(cur ? s_V0 : s_V1, v_head, s_vs, n_nxt, S, tid);
            ptx_cp_async_commit();
        }

        float s_acc[32];
        wgmma_gemm_64x64x128_nt(s_acc, s_Q, k_cur);
        wgmma_wait_group<0>();

        bool is_int = (n_cur >= int_lo) && (n_cur < int_hi) && (q_start + 64 <= S);

        float rmax0 = -INFINITY;
        float rmax1 = -INFINITY;
        if (is_int) {
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                float s00 = s_acc[nb * 4 + 0] * sm_scale_log2;
                float s01 = s_acc[nb * 4 + 1] * sm_scale_log2;
                float s10 = s_acc[nb * 4 + 2] * sm_scale_log2;
                float s11 = s_acc[nb * 4 + 3] * sm_scale_log2;
                s_acc[nb * 4 + 0] = s00;
                s_acc[nb * 4 + 1] = s01;
                s_acc[nb * 4 + 2] = s10;
                s_acc[nb * 4 + 3] = s11;
                rmax0 = fmaxf(rmax0, fmaxf(s00, s01));
                rmax1 = fmaxf(rmax1, fmaxf(s10, s11));
            }
        } else {
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                int col0 = (nb << 3) + (tid_in_grp << 1);
                int col1 = col0 + 1;
                int gn0 = n_cur + col0;
                int gn1 = n_cur + col1;
                int d00 = g_m0 - gn0, d01 = g_m0 - gn1;
                int d10 = g_m1 - gn0, d11 = g_m1 - gn1;
                bool v00 = (g_m0 < S) && (gn0 < S) && (d00 >= 0) && (d00 < window_size);
                bool v01 = (g_m0 < S) && (gn1 < S) && (d01 >= 0) && (d01 < window_size);
                bool v10 = (g_m1 < S) && (gn0 < S) && (d10 >= 0) && (d10 < window_size);
                bool v11 = (g_m1 < S) && (gn1 < S) && (d11 >= 0) && (d11 < window_size);
                float s00 = v00 ? (s_acc[nb * 4 + 0] * sm_scale_log2) : -INFINITY;
                float s01 = v01 ? (s_acc[nb * 4 + 1] * sm_scale_log2) : -INFINITY;
                float s10 = v10 ? (s_acc[nb * 4 + 2] * sm_scale_log2) : -INFINITY;
                float s11 = v11 ? (s_acc[nb * 4 + 3] * sm_scale_log2) : -INFINITY;
                s_acc[nb * 4 + 0] = s00;
                s_acc[nb * 4 + 1] = s01;
                s_acc[nb * 4 + 2] = s10;
                s_acc[nb * 4 + 3] = s11;
                rmax0 = fmaxf(rmax0, fmaxf(s00, s01));
                rmax1 = fmaxf(rmax1, fmaxf(s10, s11));
            }
        }

        rmax0 = quad_max(rmax0);
        rmax1 = quad_max(rmax1);

        float m_new0 = fmaxf(m_i0, rmax0);
        float m_new1 = fmaxf(m_i1, rmax1);
        float m_safe0 = (m_new0 == -INFINITY) ? 0.0f : m_new0;
        float m_safe1 = (m_new1 == -INFINITY) ? 0.0f : m_new1;
        float alpha0 = (m_i0 == -INFINITY) ? 0.0f : ptx_ex2(m_i0 - m_safe0);
        float alpha1 = (m_i1 == -INFINITY) ? 0.0f : ptx_ex2(m_i1 - m_safe1);

        float p_sum0 = 0.0f, p_sum1 = 0.0f;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            float p00 = (s_acc[nb * 4 + 0] == -INFINITY) ? 0.0f : ptx_ex2(s_acc[nb * 4 + 0] - m_safe0);
            float p01 = (s_acc[nb * 4 + 1] == -INFINITY) ? 0.0f : ptx_ex2(s_acc[nb * 4 + 1] - m_safe0);
            float p10 = (s_acc[nb * 4 + 2] == -INFINITY) ? 0.0f : ptx_ex2(s_acc[nb * 4 + 2] - m_safe1);
            float p11 = (s_acc[nb * 4 + 3] == -INFINITY) ? 0.0f : ptx_ex2(s_acc[nb * 4 + 3] - m_safe1);
            s_acc[nb * 4 + 0] = p00;
            s_acc[nb * 4 + 1] = p01;
            s_acc[nb * 4 + 2] = p10;
            s_acc[nb * 4 + 3] = p11;
            p_sum0 += p00 + p01;
            p_sum1 += p10 + p11;
        }
        p_sum0 = quad_sum(p_sum0);
        p_sum1 = quad_sum(p_sum1);

        l_i0 = l_i0 * alpha0 + p_sum0;
        l_i1 = l_i1 * alpha1 + p_sum1;
        m_i0 = m_new0;
        m_i1 = m_new1;

        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            o_acc0[nb * 4 + 0] *= alpha0;
            o_acc0[nb * 4 + 1] *= alpha0;
            o_acc0[nb * 4 + 2] *= alpha1;
            o_acc0[nb * 4 + 3] *= alpha1;
            o_acc1[nb * 4 + 0] *= alpha0;
            o_acc1[nb * 4 + 1] *= alpha0;
            o_acc1[nb * 4 + 2] *= alpha1;
            o_acc1[nb * 4 + 3] *= alpha1;
        }

        wgmma_gemm_64x128x64_rs_tn<1>(o_acc0, o_acc1, s_acc, v_cur);
        wgmma_wait_group<0>();

        if (nt + 1 < num_n_tiles) {
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Fused Epilogue: write FP32 o_pre to recycled s_K0..s_K1 (32 KB), compute RMSNorm + sigmoid(o_gate)
    float inv_l0 = (l_i0 > 0.0f) ? ptx_rcp(l_i0) : 0.0f;
    float inv_l1 = (l_i1 > 0.0f) ? ptx_rcp(l_i1) : 0.0f;
    if (tid_in_grp == 0) {
        float* lse_row = LSE2 + pid_bh * S;
        if (g_m0 < S) lse_row[g_m0] = (m_i0 == -INFINITY) ? 0.0f : (m_i0 + ptx_lg2(fmaxf(l_i0, 1e-38f)));
        if (g_m1 < S) lse_row[g_m1] = (m_i1 == -INFINITY) ? 0.0f : (m_i1 + ptx_lg2(fmaxf(l_i1, 1e-38f)));
    }

    __syncthreads();
    float* s_O = reinterpret_cast<float*>(s_K0); // 64 x 128 x 4 B = 32 KB (reuses s_K0 + s_K1)
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        int c0 = (nb << 3) + (tid_in_grp << 1);
        s_O[row0 * 128 + c0 + 0] = o_acc0[nb * 4 + 0] * inv_l0;
        s_O[row0 * 128 + c0 + 1] = o_acc0[nb * 4 + 1] * inv_l0;
        s_O[row1 * 128 + c0 + 0] = o_acc0[nb * 4 + 2] * inv_l1;
        s_O[row1 * 128 + c0 + 1] = o_acc0[nb * 4 + 3] * inv_l1;
        s_O[row0 * 128 + 64 + c0 + 0] = o_acc1[nb * 4 + 0] * inv_l0;
        s_O[row0 * 128 + 64 + c0 + 1] = o_acc1[nb * 4 + 1] * inv_l0;
        s_O[row1 * 128 + 64 + c0 + 0] = o_acc1[nb * 4 + 2] * inv_l1;
        s_O[row1 * 128 + 64 + c0 + 1] = o_acc1[nb * 4 + 3] * inv_l1;
    }
    __syncthreads();

    // 2 threads per row -> 64 elements (8 uint4) per thread! 1 shuffle for full-row rstd!
    const int erow = tid >> 1;    // 0..63
    const int ehalf = tid & 1;    // 0 or 1
    const int gm = q_start + erow;
    const float* o_ptr = s_O + erow * 128 + ehalf * 64;
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        float v = o_ptr[i];
        ss += v * v;
    }
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    float rstd_v = ptx_rsqrt(ss * (1.0f / 128.0f) + eps);
    if (gm < S) {
        if (ehalf == 0) {
            Rstd[pid_bh * S + gm] = rstd_v;
        }

        const __nv_bfloat16* g_row = Gate + b * s_gb + hq * s_gh + static_cast<int64_t>(gm) * s_gs + ehalf * 64;
        __nv_bfloat16* op_row = O_pre + b * s_opb + hq * s_oph + static_cast<int64_t>(gm) * s_ops + ehalf * 64;
        __nv_bfloat16* y_row = Y + b * s_yb + hq * s_yh + static_cast<int64_t>(gm) * s_ys + ehalf * 64;
        const float* nw_half = s_nw + ehalf * 64;

        #pragma unroll
        for (int c8 = 0; c8 < 8; ++c8) {
            uint4 g_u = reinterpret_cast<const uint4*>(g_row)[c8];
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&g_u);
            uint4 op_u, y_u;
            __nv_bfloat162* op2 = reinterpret_cast<__nv_bfloat162*>(&op_u);
            __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(&y_u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int idx = c8 * 8 + j * 2;
                float o0 = o_ptr[idx + 0], o1 = o_ptr[idx + 1];
                float2 gf = __bfloat1622float2(g2[j]);
                op2[j] = __floats2bfloat162_rn(o0, o1);
                float y0 = (o0 * rstd_v * nw_half[idx + 0]) * ptx_sigmoid(gf.x);
                float y1 = (o1 * rstd_v * nw_half[idx + 1]) * ptx_sigmoid(gf.y);
                y2[j] = __floats2bfloat162_rn(y0, y1);
            }
            reinterpret_cast<uint4*>(op_row)[c8] = op_u;
            reinterpret_cast<uint4*>(y_row)[c8] = y_u;
        }
    }
}

// Persistent 0-atomic bwd_prep: computes do_pre, dgate, delta, and deterministic dnw_part[cta, 128]
__global__ void __launch_bounds__(128, 4)
muse_gated_gqa_bwd_prep_sm90_kernel(
    const __nv_bfloat16* __restrict__ O_pre,
    const __nv_bfloat16* __restrict__ Gate,
    const __nv_bfloat16* __restrict__ NormW,
    const __nv_bfloat16* __restrict__ dY,
    const float* __restrict__ Rstd,
    __nv_bfloat16* __restrict__ dO_pre,
    __nv_bfloat16* __restrict__ dGate,
    float* __restrict__ Delta,
    float* __restrict__ dNW_part,
    int64_t bh_total, int H_Q, int S,
    int64_t s_opb, int64_t s_oph, int64_t s_ops,
    int64_t s_gb, int64_t s_gh, int64_t s_gs,
    int64_t s_dyb, int64_t s_dyh, int64_t s_dys,
    int64_t s_dopb, int64_t s_doph, int64_t s_dops,
    int64_t s_dgb, int64_t s_dgh, int64_t s_dgs,
    int need_dnw
) {
    // 128 threads = 8 rows processed concurrently (16 threads/row, 1 uint4 = 8 bf16/thread -> 128 bf16/row)
    __shared__ float s_dnw[8][128];
    const int tid = threadIdx.x;
    const int local_row = tid >> 4; // 0..7
    const int col16 = tid & 15;     // 0..15 (16 x 8 = 128 bf16)
    const int d_base = col16 << 3;

    float nw[8];
    float dnw_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    {
        uint4 nw_u = reinterpret_cast<const uint4*>(NormW)[col16];
        const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nw_u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(nw2[i]);
            nw[2 * i + 0] = f.x;
            nw[2 * i + 1] = f.y;
        }
    }

    const int64_t total_rows = bh_total * S;
    const int64_t n_groups = (total_rows + 7) / 8;

    for (int64_t g_id = blockIdx.x; g_id < n_groups; g_id += gridDim.x) {
        int64_t flat_row = g_id * 8 + local_row;
        if (flat_row < total_rows) {
            int64_t bh = flat_row / S;
            int64_t m = flat_row % S;
            int64_t b = bh / H_Q;
            int64_t hq = bh % H_Q;

            const __nv_bfloat16* op_ptr = O_pre + b * s_opb + hq * s_oph + m * s_ops;
            const __nv_bfloat16* g_ptr = Gate + b * s_gb + hq * s_gh + m * s_gs;
            const __nv_bfloat16* dy_ptr = dY + b * s_dyb + hq * s_dyh + m * s_dys;
            float rstd_v = Rstd[bh * S + m];

            uint4 op_u = reinterpret_cast<const uint4*>(op_ptr)[col16];
            uint4 g_u = reinterpret_cast<const uint4*>(g_ptr)[col16];
            uint4 dy_u = reinterpret_cast<const uint4*>(dy_ptr)[col16];
            const __nv_bfloat162* op2 = reinterpret_cast<const __nv_bfloat162*>(&op_u);
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&g_u);
            const __nv_bfloat162* dy2 = reinterpret_cast<const __nv_bfloat162*>(&dy_u);

            float opf[8], duf[8];
            uint4 dg_u;
            __nv_bfloat162* dg2 = reinterpret_cast<__nv_bfloat162*>(&dg_u);
            float dot_du_op = 0.0f;

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 o = __bfloat1622float2(op2[i]);
                float2 g = __bfloat1622float2(g2[i]);
                float2 d = __bfloat1622float2(dy2[i]);
                float s0 = ptx_sigmoid(g.x), s1 = ptx_sigmoid(g.y);
                float oh0 = o.x * rstd_v, oh1 = o.y * rstd_v;
                float on0 = oh0 * nw[2 * i + 0], on1 = oh1 * nw[2 * i + 1];
                float du0 = d.x * s0 * nw[2 * i + 0], du1 = d.y * s1 * nw[2 * i + 1];
                opf[2 * i + 0] = o.x; opf[2 * i + 1] = o.y;
                duf[2 * i + 0] = du0; duf[2 * i + 1] = du1;
                dot_du_op += du0 * o.x + du1 * o.y;
                if (need_dnw) {
                    dnw_acc[2 * i + 0] += d.x * oh0 * s0;
                    dnw_acc[2 * i + 1] += d.y * oh1 * s1;
                }
                dg2[i] = __floats2bfloat162_rn(d.x * on0 * s0 * (1.0f - s0), d.y * on1 * s1 * (1.0f - s1));
            }
            reinterpret_cast<uint4*>(dGate + b * s_dgb + hq * s_dgh + m * s_dgs)[col16] = dg_u;

            // Reduce dot_du_op across 16 threads sharing the same row (exact half-warp mask)
            const unsigned half_mask = (local_row & 1) ? 0xffff0000u : 0x0000ffffu;
            dot_du_op += __shfl_xor_sync(half_mask, dot_du_op, 1);
            dot_du_op += __shfl_xor_sync(half_mask, dot_du_op, 2);
            dot_du_op += __shfl_xor_sync(half_mask, dot_du_op, 4);
            dot_du_op += __shfl_xor_sync(half_mask, dot_du_op, 8);
            float c_val = dot_du_op * (rstd_v * rstd_v * (1.0f / 128.0f));

            uint4 dop_u;
            __nv_bfloat162* dop2 = reinterpret_cast<__nv_bfloat162*>(&dop_u);
            float del_acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float p0 = rstd_v * (duf[2 * i + 0] - c_val * opf[2 * i + 0]);
                float p1 = rstd_v * (duf[2 * i + 1] - c_val * opf[2 * i + 1]);
                __nv_bfloat162 pc = __floats2bfloat162_rn(p0, p1);
                dop2[i] = pc;
                float2 pcf = __bfloat1622float2(pc);
                del_acc += pcf.x * opf[2 * i + 0] + pcf.y * opf[2 * i + 1];
            }
            reinterpret_cast<uint4*>(dO_pre + b * s_dopb + hq * s_doph + m * s_dops)[col16] = dop_u;

            del_acc += __shfl_xor_sync(half_mask, del_acc, 1);
            del_acc += __shfl_xor_sync(half_mask, del_acc, 2);
            del_acc += __shfl_xor_sync(half_mask, del_acc, 4);
            del_acc += __shfl_xor_sync(half_mask, del_acc, 8);
            if (col16 == 0) {
                Delta[bh * S + m] = del_acc;
            }
        }
    }

    if (need_dnw) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_dnw[local_row][d_base + i] = dnw_acc[i];
        }
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) tot += s_dnw[r][tid];
        dNW_part[static_cast<int64_t>(blockIdx.x) * 128 + tid] = tot;
    }
}

// Muse Backward dQ kernel (raw Hopper WGMMA + 2-stage cp.async, 0 atomics, 0 spills)
__global__ void __launch_bounds__(128, 1)
muse_gated_gqa_bwd_dq_sm90_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dO_pre,
    const float* __restrict__ LSE2,
    const float* __restrict__ Delta,
    __nv_bfloat16* __restrict__ dQ,
    int64_t s_qb, int64_t s_qh, int64_t s_qs,
    int64_t s_kb, int64_t s_kh, int64_t s_ks,
    int64_t s_vb, int64_t s_vh, int64_t s_vs,
    int64_t s_dob, int64_t s_doh, int64_t s_dos,
    int64_t s_dqb, int64_t s_dqh, int64_t s_dqs,
    int S, int H_Q, int GQA, int window_size,
    float sm_scale, float sm_scale_log2
) {
    extern __shared__ __align__(1024) uint8_t smem[];
    // SMEM layout (115,712 B = 113 KB <= 228 KB):
    //   0..16383:     s_Q (16 KB)
    //  16384..32767:  s_dO (16 KB)
    //  32768..65535:  s_K[2] (32 KB)
    //  65536..98303:  s_V[2] (32 KB)
    //  98304..114687: s_P[32][128] fp32 (16 KB)
    // 114688..115711: s_lse2[64], s_delta[64]
    uint8_t* s_Q = smem;
    uint8_t* s_dO = smem + 16384;
    uint8_t* s_K0 = smem + 32768;
    uint8_t* s_K1 = smem + 49152;
    uint8_t* s_V0 = smem + 65536;
    uint8_t* s_V1 = smem + 81920;
    float* s_P = reinterpret_cast<float*>(smem + 98304);
    float* s_lse2 = reinterpret_cast<float*>(smem + 114688);
    float* s_delta = reinterpret_cast<float*>(smem + 114944);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int grp_id = lane_id >> 2;
    const int tid_in_grp = lane_id & 3;
    const int row0 = (warp_id << 4) + grp_id;
    const int row1 = row0 + 8;

    const int pid_m = blockIdx.x;
    const int64_t pid_bh = static_cast<int64_t>(blockIdx.y);
    const int64_t b = pid_bh / H_Q;
    const int64_t hq = pid_bh % H_Q;
    const int64_t hkv = hq / GQA;
    const int q_start = pid_m * 64;

    const __nv_bfloat16* q_head = Q + b * s_qb + hq * s_qh;
    const __nv_bfloat16* do_head = dO_pre + b * s_dob + hq * s_doh;
    const __nv_bfloat16* k_head = K + b * s_kb + hkv * s_kh;
    const __nv_bfloat16* v_head = V + b * s_vb + hkv * s_vh;

    cp_async_tile_64x128_sw128(s_Q, q_head, s_qs, q_start, S, tid);
    cp_async_tile_64x128_sw128(s_dO, do_head, s_dos, q_start, S, tid);
    ptx_cp_async_commit();
    if (tid < 64) {
        int gm = q_start + tid;
        s_lse2[tid] = (gm < S) ? LSE2[pid_bh * S + gm] : 0.0f;
        s_delta[tid] = (gm < S) ? Delta[pid_bh * S + gm] : 0.0f;
    }
    ptx_cp_async_wait<0>();
    __syncthreads();

    int kv_lo = max(0, q_start - window_size + 1);
    kv_lo = (kv_lo / 64) * 64;
    int kv_hi = min(S, q_start + 64);
    int num_n_tiles = (kv_hi > kv_lo) ? ((kv_hi - kv_lo + 63) / 64) : 0;

    float dq0[32], dq1[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) { dq0[i] = 0.0f; dq1[i] = 0.0f; }

    float lse_r0 = s_lse2[row0], lse_r1 = s_lse2[row1];
    float del_r0 = s_delta[row0], del_r1 = s_delta[row1];
    int g_m0 = q_start + row0, g_m1 = q_start + row1;

    if (num_n_tiles > 0) {
        cp_async_tile_64x128_sw128(s_K0, k_head, s_ks, kv_lo, S, tid);
        cp_async_tile_64x128_sw128(s_V0, v_head, s_vs, kv_lo, S, tid);
        ptx_cp_async_commit();
        ptx_cp_async_wait<0>();
        __syncthreads();
    }

    for (int nt = 0; nt < num_n_tiles; ++nt) {
        const int cur = nt & 1;
        const int n_cur = kv_lo + nt * 64;
        uint8_t* k_cur = cur ? s_K1 : s_K0;
        uint8_t* v_cur = cur ? s_V1 : s_V0;

        if (nt + 1 < num_n_tiles) {
            int n_nxt = n_cur + 64;
            cp_async_tile_64x128_sw128(cur ? s_K0 : s_K1, k_head, s_ks, n_nxt, S, tid);
            cp_async_tile_64x128_sw128(cur ? s_V0 : s_V1, v_head, s_vs, n_nxt, S, tid);
            ptx_cp_async_commit();
        }

        float s_acc[32];
        wgmma_gemm_64x64x128_nt(s_acc, s_Q, k_cur);
        wgmma_wait_group<0>();

        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int col0 = (nb << 3) + (tid_in_grp << 1);
            int col1 = col0 + 1;
            int gn0 = n_cur + col0, gn1 = n_cur + col1;
            int d00 = g_m0 - gn0, d01 = g_m0 - gn1;
            int d10 = g_m1 - gn0, d11 = g_m1 - gn1;
            bool v00 = (g_m0 < S) && (gn0 < S) && (d00 >= 0) && (d00 < window_size);
            bool v01 = (g_m0 < S) && (gn1 < S) && (d01 >= 0) && (d01 < window_size);
            bool v10 = (g_m1 < S) && (gn0 < S) && (d10 >= 0) && (d10 < window_size);
            bool v11 = (g_m1 < S) && (gn1 < S) && (d11 >= 0) && (d11 < window_size);

            s_P[(nb * 4 + 0) * 128 + tid] = v00 ? ptx_ex2(s_acc[nb * 4 + 0] * sm_scale_log2 - lse_r0) : 0.0f;
            s_P[(nb * 4 + 1) * 128 + tid] = v01 ? ptx_ex2(s_acc[nb * 4 + 1] * sm_scale_log2 - lse_r0) : 0.0f;
            s_P[(nb * 4 + 2) * 128 + tid] = v10 ? ptx_ex2(s_acc[nb * 4 + 2] * sm_scale_log2 - lse_r1) : 0.0f;
            s_P[(nb * 4 + 3) * 128 + tid] = v11 ? ptx_ex2(s_acc[nb * 4 + 3] * sm_scale_log2 - lse_r1) : 0.0f;
        }

        wgmma_gemm_64x64x128_nt(s_acc, s_dO, v_cur);
        wgmma_wait_group<0>();

        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            s_acc[nb * 4 + 0] = s_P[(nb * 4 + 0) * 128 + tid] * (s_acc[nb * 4 + 0] - del_r0);
            s_acc[nb * 4 + 1] = s_P[(nb * 4 + 1) * 128 + tid] * (s_acc[nb * 4 + 1] - del_r0);
            s_acc[nb * 4 + 2] = s_P[(nb * 4 + 2) * 128 + tid] * (s_acc[nb * 4 + 2] - del_r1);
            s_acc[nb * 4 + 3] = s_P[(nb * 4 + 3) * 128 + tid] * (s_acc[nb * 4 + 3] - del_r1);
        }

        wgmma_gemm_64x128x64_rs_tn<1>(dq0, dq1, s_acc, k_cur);
        wgmma_wait_group<0>();

        if (nt + 1 < num_n_tiles) {
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
    }

    __syncthreads();
    __nv_bfloat16* s_Out = reinterpret_cast<__nv_bfloat16*>(s_K0);
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        int c0 = (nb << 3) + (tid_in_grp << 1);
        s_Out[row0 * 128 + c0 + 0] = __float2bfloat16(dq0[nb * 4 + 0] * sm_scale);
        s_Out[row0 * 128 + c0 + 1] = __float2bfloat16(dq0[nb * 4 + 1] * sm_scale);
        s_Out[row1 * 128 + c0 + 0] = __float2bfloat16(dq0[nb * 4 + 2] * sm_scale);
        s_Out[row1 * 128 + c0 + 1] = __float2bfloat16(dq0[nb * 4 + 3] * sm_scale);
        s_Out[row0 * 128 + 64 + c0 + 0] = __float2bfloat16(dq1[nb * 4 + 0] * sm_scale);
        s_Out[row0 * 128 + 64 + c0 + 1] = __float2bfloat16(dq1[nb * 4 + 1] * sm_scale);
        s_Out[row1 * 128 + 64 + c0 + 0] = __float2bfloat16(dq1[nb * 4 + 2] * sm_scale);
        s_Out[row1 * 128 + 64 + c0 + 1] = __float2bfloat16(dq1[nb * 4 + 3] * sm_scale);
    }
    __syncthreads();

    int col16 = tid & 15;
    int r_init = tid >> 4;
    __nv_bfloat16* dq_head = dQ + b * s_dqb + hq * s_dqh;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int r = r_init + (it << 3);
        int gm = q_start + r;
        if (gm < S) {
            uint4 val = reinterpret_cast<const uint4*>(s_Out + r * 128)[col16];
            reinterpret_cast<uint4*>(dq_head + static_cast<int64_t>(gm) * s_dqs)[col16] = val;
        }
    }
}

// Muse Backward dK & dV kernel (raw Hopper WGMMA + 2-stage cp.async, 0 atomics, 0 spills)
__global__ void __launch_bounds__(128, 1)
muse_gated_gqa_bwd_dkdv_sm90_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dO_pre,
    const float* __restrict__ LSE2,
    const float* __restrict__ Delta,
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    int64_t s_qb, int64_t s_qh, int64_t s_qs,
    int64_t s_kb, int64_t s_kh, int64_t s_ks,
    int64_t s_vb, int64_t s_vh, int64_t s_vs,
    int64_t s_dob, int64_t s_doh, int64_t s_dos,
    int64_t s_dkb, int64_t s_dkh, int64_t s_dks,
    int64_t s_dvb, int64_t s_dvh, int64_t s_dvs,
    int S, int H_Q, int H_KV, int GQA, int window_size,
    float sm_scale, float sm_scale_log2
) {
    extern __shared__ __align__(1024) uint8_t smem[];
    // SMEM layout (148,480 B = 145 KB <= 228 KB):
    //   0..16383:      s_K (16 KB)
    //  16384..32767:   s_V (16 KB)
    //  32768..65535:   s_Q[2] (32 KB)
    //  65536..98303:   s_dO[2] (32 KB)
    //  98304..131071:  s_dK[64][128] fp32 (32 KB)
    // 131072..147455:  s_P[32][128] fp32 (16 KB)
    // 147456..148479:  s_lse2[64], s_delta[64]
    uint8_t* s_K = smem;
    uint8_t* s_V = smem + 16384;
    uint8_t* s_Q0 = smem + 32768;
    uint8_t* s_Q1 = smem + 49152;
    uint8_t* s_dO0 = smem + 65536;
    uint8_t* s_dO1 = smem + 81920;
    float* s_dK = reinterpret_cast<float*>(smem + 98304);
    float* s_P = reinterpret_cast<float*>(smem + 131072);
    float* s_lse2 = reinterpret_cast<float*>(smem + 147456);
    float* s_delta = reinterpret_cast<float*>(smem + 147712);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int grp_id = lane_id >> 2;
    const int tid_in_grp = lane_id & 3;
    const int row0 = (warp_id << 4) + grp_id;
    const int row1 = row0 + 8;

    const int pid_n = blockIdx.x;
    const int64_t pid_bkv = static_cast<int64_t>(blockIdx.y);
    const int64_t b = pid_bkv / H_KV;
    const int64_t hkv = pid_bkv % H_KV;
    const int n_start = pid_n * 64;

    cp_async_tile_64x128_sw128(s_K, K + b * s_kb + hkv * s_kh, s_ks, n_start, S, tid);
    cp_async_tile_64x128_sw128(s_V, V + b * s_vb + hkv * s_vh, s_vs, n_start, S, tid);
    ptx_cp_async_commit();
    #pragma unroll
    for (int i = tid; i < 64 * 128; i += 128) s_dK[i] = 0.0f;
    ptx_cp_async_wait<0>();
    __syncthreads();

    float dv0[32], dv1[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) { dv0[i] = 0.0f; dv1[i] = 0.0f; }

    int m_start_lo = n_start;
    int m_end = min(S, ((n_start + 63 + window_size - 1) / 64 + 1) * 64);
    int num_m_tiles = (m_end > m_start_lo) ? ((m_end - m_start_lo + 63) / 64) : 0;
    int total_steps = GQA * num_m_tiles;
    int g_n0 = n_start + row0, g_n1 = n_start + row1;

    if (total_steps > 0) {
        int64_t hq0 = hkv * GQA;
        cp_async_tile_64x128_sw128(s_Q0, Q + b * s_qb + hq0 * s_qh, s_qs, m_start_lo, S, tid);
        cp_async_tile_64x128_sw128(s_dO0, dO_pre + b * s_dob + hq0 * s_doh, s_dos, m_start_lo, S, tid);
        ptx_cp_async_commit();
        ptx_cp_async_wait<0>();
        __syncthreads();
    }

    for (int step = 0; step < total_steps; ++step) {
        const int cur = step & 1;
        const int g = step / num_m_tiles;
        const int mt = step % num_m_tiles;
        const int64_t hq = hkv * GQA + g;
        const int64_t bhq = b * H_Q + hq;
        const int m_cur = m_start_lo + mt * 64;
        uint8_t* q_cur = cur ? s_Q1 : s_Q0;
        uint8_t* do_cur = cur ? s_dO1 : s_dO0;

        if (step + 1 < total_steps) {
            int g_nxt = (step + 1) / num_m_tiles;
            int mt_nxt = (step + 1) % num_m_tiles;
            int64_t hq_nxt = hkv * GQA + g_nxt;
            int m_nxt = m_start_lo + mt_nxt * 64;
            cp_async_tile_64x128_sw128(cur ? s_Q0 : s_Q1, Q + b * s_qb + hq_nxt * s_qh, s_qs, m_nxt, S, tid);
            cp_async_tile_64x128_sw128(cur ? s_dO0 : s_dO1, dO_pre + b * s_dob + hq_nxt * s_doh, s_dos, m_nxt, S, tid);
            ptx_cp_async_commit();
        }

        if (tid < 64) {
            int gm = m_cur + tid;
            s_lse2[tid] = (gm < S) ? LSE2[bhq * S + gm] : 0.0f;
            s_delta[tid] = (gm < S) ? Delta[bhq * S + gm] : 0.0f;
        }
        __syncthreads();

        float st_acc[32];
        wgmma_gemm_64x64x128_nt(st_acc, s_K, q_cur);
        wgmma_wait_group<0>();

        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int m_c0 = (nb << 3) + (tid_in_grp << 1);
            int m_c1 = m_c0 + 1;
            int gm0 = m_cur + m_c0, gm1 = m_cur + m_c1;
            float lse0 = s_lse2[m_c0], lse1 = s_lse2[m_c1];
            int d00 = gm0 - g_n0, d01 = gm1 - g_n0;
            int d10 = gm0 - g_n1, d11 = gm1 - g_n1;
            bool v00 = (g_n0 < S) && (gm0 < S) && (d00 >= 0) && (d00 < window_size);
            bool v01 = (g_n0 < S) && (gm1 < S) && (d01 >= 0) && (d01 < window_size);
            bool v10 = (g_n1 < S) && (gm0 < S) && (d10 >= 0) && (d10 < window_size);
            bool v11 = (g_n1 < S) && (gm1 < S) && (d11 >= 0) && (d11 < window_size);

            float p00 = v00 ? ptx_ex2(st_acc[nb * 4 + 0] * sm_scale_log2 - lse0) : 0.0f;
            float p01 = v01 ? ptx_ex2(st_acc[nb * 4 + 1] * sm_scale_log2 - lse1) : 0.0f;
            float p10 = v10 ? ptx_ex2(st_acc[nb * 4 + 2] * sm_scale_log2 - lse0) : 0.0f;
            float p11 = v11 ? ptx_ex2(st_acc[nb * 4 + 3] * sm_scale_log2 - lse1) : 0.0f;

            st_acc[nb * 4 + 0] = p00;
            st_acc[nb * 4 + 1] = p01;
            st_acc[nb * 4 + 2] = p10;
            st_acc[nb * 4 + 3] = p11;

            s_P[(nb * 4 + 0) * 128 + tid] = p00;
            s_P[(nb * 4 + 1) * 128 + tid] = p01;
            s_P[(nb * 4 + 2) * 128 + tid] = p10;
            s_P[(nb * 4 + 3) * 128 + tid] = p11;
        }

        wgmma_gemm_64x128x64_rs_tn<1>(dv0, dv1, st_acc, do_cur);
        wgmma_wait_group<0>();

        wgmma_gemm_64x64x128_nt(st_acc, s_V, do_cur);
        wgmma_wait_group<0>();

        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int m_c0 = (nb << 3) + (tid_in_grp << 1);
            int m_c1 = m_c0 + 1;
            float d0 = s_delta[m_c0], d1 = s_delta[m_c1];
            s_P[(nb * 4 + 0) * 128 + tid] *= (st_acc[nb * 4 + 0] - d0);
            s_P[(nb * 4 + 1) * 128 + tid] *= (st_acc[nb * 4 + 1] - d1);
            s_P[(nb * 4 + 2) * 128 + tid] *= (st_acc[nb * 4 + 2] - d0);
            s_P[(nb * 4 + 3) * 128 + tid] *= (st_acc[nb * 4 + 3] - d1);
        }

        // Panel 0 (d = 0..63)
        wgmma_gemm_64x64x64_rs_panel_from_smem(st_acc, s_P, tid, q_cur);
        wgmma_wait_group<0>();
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int c0 = (nb << 3) + (tid_in_grp << 1);
            s_dK[row0 * 128 + c0 + 0] += st_acc[nb * 4 + 0];
            s_dK[row0 * 128 + c0 + 1] += st_acc[nb * 4 + 1];
            s_dK[row1 * 128 + c0 + 0] += st_acc[nb * 4 + 2];
            s_dK[row1 * 128 + c0 + 1] += st_acc[nb * 4 + 3];
        }

        // Panel 1 (d = 64..127)
        wgmma_gemm_64x64x64_rs_panel_from_smem(st_acc, s_P, tid, q_cur + 8192);
        wgmma_wait_group<0>();
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int c0 = 64 + (nb << 3) + (tid_in_grp << 1);
            s_dK[row0 * 128 + c0 + 0] += st_acc[nb * 4 + 0];
            s_dK[row0 * 128 + c0 + 1] += st_acc[nb * 4 + 1];
            s_dK[row1 * 128 + c0 + 0] += st_acc[nb * 4 + 2];
            s_dK[row1 * 128 + c0 + 1] += st_acc[nb * 4 + 3];
        }

        if (step + 1 < total_steps) {
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
    }

    __syncthreads();
    __nv_bfloat16* s_OutK = reinterpret_cast<__nv_bfloat16*>(s_Q0);
    __nv_bfloat16* s_OutV = reinterpret_cast<__nv_bfloat16*>(s_Q1);
    #pragma unroll
    for (int i = tid; i < 64 * 128; i += 128) {
        s_OutK[i] = __float2bfloat16(s_dK[i] * sm_scale);
    }
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        int c0 = (nb << 3) + (tid_in_grp << 1);
        s_OutV[row0 * 128 + c0 + 0] = __float2bfloat16(dv0[nb * 4 + 0]);
        s_OutV[row0 * 128 + c0 + 1] = __float2bfloat16(dv0[nb * 4 + 1]);
        s_OutV[row1 * 128 + c0 + 0] = __float2bfloat16(dv0[nb * 4 + 2]);
        s_OutV[row1 * 128 + c0 + 1] = __float2bfloat16(dv0[nb * 4 + 3]);
        s_OutV[row0 * 128 + 64 + c0 + 0] = __float2bfloat16(dv1[nb * 4 + 0]);
        s_OutV[row0 * 128 + 64 + c0 + 1] = __float2bfloat16(dv1[nb * 4 + 1]);
        s_OutV[row1 * 128 + 64 + c0 + 0] = __float2bfloat16(dv1[nb * 4 + 2]);
        s_OutV[row1 * 128 + 64 + c0 + 1] = __float2bfloat16(dv1[nb * 4 + 3]);
    }
    __syncthreads();

    int col16 = tid & 15;
    int r_init = tid >> 4;
    __nv_bfloat16* dk_head = dK + b * s_dkb + hkv * s_dkh;
    __nv_bfloat16* dv_head = dV + b * s_dvb + hkv * s_dvh;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int r = r_init + (it << 3);
        int gn = n_start + r;
        if (gn < S) {
            uint4 vk = reinterpret_cast<const uint4*>(s_OutK + r * 128)[col16];
            uint4 vv = reinterpret_cast<const uint4*>(s_OutV + r * 128)[col16];
            reinterpret_cast<uint4*>(dk_head + static_cast<int64_t>(gn) * s_dks)[col16] = vk;
            reinterpret_cast<uint4*>(dv_head + static_cast<int64_t>(gn) * s_dvs)[col16] = vv;
        }
    }
}

// ============================================================================
// 2) Single-Pass Register-Resident PostRMSNorm + GatedRes + PreRMSNorm Seam
//    (uint4 128-bit LDG.E.128/STG.E.128, rsqrt.approx.ftz.f32, 0 B spills, 0 atomics)
// ============================================================================

template <int USE_TANH_GATE, int HAS_PRE_NORM, int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS, 512 / BLOCK_THREADS)
muse_post_gated_res_pre_norm_fwd_bf16_single_pass_kernel(
    const __nv_bfloat16* __restrict__ Res,
    const __nv_bfloat16* __restrict__ Sub,
    const __nv_bfloat16* __restrict__ Gate,
    const __nv_bfloat16* __restrict__ WPost,
    const __nv_bfloat16* __restrict__ WPre,
    __nv_bfloat16* __restrict__ HNext,
    __nv_bfloat16* __restrict__ YPre,
    float* __restrict__ RstdPost,
    float* __restrict__ RstdPre,
    int64_t n_rows, int D, float eps
) {
    // 1 uint4 (8 bf16) per thread -> 256 threads covers D<=2048, 512 threads covers D<=4096 with 0 B spills!
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    __shared__ float s_red[NUM_WARPS];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= n_rows) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int n_vec = D >> 3;
    const bool active = (tid < n_vec);

    const __nv_bfloat16* res_r = Res + row * D;
    const __nv_bfloat16* sub_r = Sub + row * D;
    const __nv_bfloat16* gate_r = Gate + row * D;
    __nv_bfloat16* hn_r = HNext + row * D;
    __nv_bfloat16* yp_r = YPre + row * D;

    auto block_sum = [&](float v) -> float {
        v = warp_sum(v);
        if (lane_id == 0) s_red[warp_id] = v;
        __syncthreads();
        if (warp_id == 0) {
            float t = (lane_id < NUM_WARPS) ? s_red[lane_id] : 0.0f;
            t = warp_sum(t);
            if (lane_id == 0) s_red[0] = t;
        }
        __syncthreads();
        return s_red[0];
    };

    uint4 sub_u = make_uint4(0, 0, 0, 0);
    float ss_post = 0.0f;
    if (active) {
        sub_u = reinterpret_cast<const uint4*>(sub_r)[tid];
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sub_u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(s2[i]);
            ss_post += f.x * f.x + f.y * f.y;
        }
    }
    float rstd_post = ptx_rsqrt(block_sum(ss_post) / static_cast<float>(D) + eps);
    if (tid == 0) RstdPost[row] = rstd_post;

    uint4 hn_u = make_uint4(0, 0, 0, 0);
    float ss_pre = 0.0f;
    if (active) {
        uint4 ru = reinterpret_cast<const uint4*>(res_r)[tid];
        uint4 gu = reinterpret_cast<const uint4*>(gate_r)[tid];
        uint4 wpu = reinterpret_cast<const uint4*>(WPost)[tid];
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&ru);
        const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sub_u);
        const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
        const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(&wpu);
        __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&hn_u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 rf = __bfloat1622float2(r2[i]);
            float2 sf = __bfloat1622float2(s2[i]);
            float2 gf = __bfloat1622float2(g2[i]);
            float2 wpf = __bfloat1622float2(wp2[i]);
            float ga0 = USE_TANH_GATE ? ptx_tanh(gf.x) : ptx_sigmoid(gf.x);
            float ga1 = USE_TANH_GATE ? ptx_tanh(gf.y) : ptx_sigmoid(gf.y);
            float h0 = rf.x + ga0 * (sf.x * rstd_post * wpf.x);
            float h1 = rf.y + ga1 * (sf.y * rstd_post * wpf.y);
            __nv_bfloat162 hb = __floats2bfloat162_rn(h0, h1);
            h2[i] = hb;
            if constexpr (HAS_PRE_NORM) {
                float2 hf = __bfloat1622float2(hb);
                ss_pre += hf.x * hf.x + hf.y * hf.y;
            }
        }
        reinterpret_cast<uint4*>(hn_r)[tid] = hn_u;
    }

    if constexpr (HAS_PRE_NORM) {
        float rstd_pre = ptx_rsqrt(block_sum(ss_pre) / static_cast<float>(D) + eps);
        if (tid == 0) RstdPre[row] = rstd_pre;
        if (active) {
            uint4 wpre_u = reinterpret_cast<const uint4*>(WPre)[tid];
            const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&hn_u);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wpre_u);
            uint4 yp_u;
            __nv_bfloat162* y2 = reinterpret_cast<__nv_bfloat162*>(&yp_u);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 hf = __bfloat1622float2(h2[i]);
                float2 wf = __bfloat1622float2(w2[i]);
                y2[i] = __floats2bfloat162_rn(hf.x * rstd_pre * wf.x, hf.y * rstd_pre * wf.y);
            }
            reinterpret_cast<uint4*>(yp_r)[tid] = yp_u;
        }
    }
}

// Persistent 0-atomic single-pass register-resident backward (1 uint4/thread -> ~68 regs, 0 B spills!)
template <int USE_TANH_GATE, int HAS_PRE_NORM, int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS, 512 / BLOCK_THREADS)
muse_post_gated_res_pre_norm_bwd_bf16_single_pass_kernel(
    const __nv_bfloat16* __restrict__ Sub,
    const __nv_bfloat16* __restrict__ Gate,
    const __nv_bfloat16* __restrict__ WPost,
    const __nv_bfloat16* __restrict__ WPre,
    const __nv_bfloat16* __restrict__ HNext,
    const float* __restrict__ RstdPost,
    const float* __restrict__ RstdPre,
    const __nv_bfloat16* __restrict__ dHNext,
    const __nv_bfloat16* __restrict__ dYPre,
    __nv_bfloat16* __restrict__ dRes,
    __nv_bfloat16* __restrict__ dSub,
    __nv_bfloat16* __restrict__ dGate,
    float* __restrict__ dWPostPart,
    float* __restrict__ dWPrePart,
    int64_t n_rows, int D, int need_dw_post, int need_dw_pre
) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    __shared__ float s_red[NUM_WARPS];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int n_vec = D >> 3;
    const bool active = (tid < n_vec);

    auto block_sum = [&](float v) -> float {
        v = warp_sum(v);
        if (lane_id == 0) s_red[warp_id] = v;
        __syncthreads();
        if (warp_id == 0) {
            float t = (lane_id < NUM_WARPS) ? s_red[lane_id] : 0.0f;
            t = warp_sum(t);
            if (lane_id == 0) s_red[0] = t;
        }
        __syncthreads();
        return s_red[0];
    };

    uint4 wp_u = make_uint4(0, 0, 0, 0);
    uint4 wpre_u = make_uint4(0, 0, 0, 0);
    if (active) {
        wp_u = reinterpret_cast<const uint4*>(WPost)[tid];
        if constexpr (HAS_PRE_NORM) wpre_u = reinterpret_cast<const uint4*>(WPre)[tid];
    }
    float dwp0 = 0.0f, dwp1 = 0.0f, dwp2 = 0.0f, dwp3 = 0.0f;
    float dwp4 = 0.0f, dwp5 = 0.0f, dwp6 = 0.0f, dwp7 = 0.0f;
    float dwpr0 = 0.0f, dwpr1 = 0.0f, dwpr2 = 0.0f, dwpr3 = 0.0f;
    float dwpr4 = 0.0f, dwpr5 = 0.0f, dwpr6 = 0.0f, dwpr7 = 0.0f;

    const float inv_d = 1.0f / static_cast<float>(D);

    for (int64_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
        const float rstd_post = RstdPost[row];
        const __nv_bfloat16* sub_r = Sub + row * D;
        const __nv_bfloat16* gate_r = Gate + row * D;
        const __nv_bfloat16* dhn_r = dHNext + row * D;
        __nv_bfloat16* dsub_r = dSub + row * D;
        __nv_bfloat16* dgate_r = dGate + row * D;

        float dh0 = 0.0f, dh1 = 0.0f, dh2 = 0.0f, dh3 = 0.0f;
        float dh4 = 0.0f, dh5 = 0.0f, dh6 = 0.0f, dh7 = 0.0f;

        if constexpr (HAS_PRE_NORM) {
            const float rstd_pre = RstdPre[row];
            const __nv_bfloat16* hn_r = HNext + row * D;
            const __nv_bfloat16* dyp_r = dYPre + row * D;
            __nv_bfloat16* dres_r = dRes + row * D;

            float hh0 = 0, hh1 = 0, hh2 = 0, hh3 = 0, hh4 = 0, hh5 = 0, hh6 = 0, hh7 = 0;
            float du0 = 0, du1 = 0, du2 = 0, du3 = 0, du4 = 0, du5 = 0, du6 = 0, du7 = 0;
            float c_pre_loc = 0.0f;

            if (active) {
                uint4 hnu = reinterpret_cast<const uint4*>(hn_r)[tid];
                uint4 dypu = reinterpret_cast<const uint4*>(dyp_r)[tid];
                const __nv_bfloat162* hn2 = reinterpret_cast<const __nv_bfloat162*>(&hnu);
                const __nv_bfloat162* dy2 = reinterpret_cast<const __nv_bfloat162*>(&dypu);
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wpre_u);

                float2 hf0 = __bfloat1622float2(hn2[0]), df0 = __bfloat1622float2(dy2[0]), wf0 = __bfloat1622float2(w2[0]);
                float2 hf1 = __bfloat1622float2(hn2[1]), df1 = __bfloat1622float2(dy2[1]), wf1 = __bfloat1622float2(w2[1]);
                float2 hf2 = __bfloat1622float2(hn2[2]), df2 = __bfloat1622float2(dy2[2]), wf2 = __bfloat1622float2(w2[2]);
                float2 hf3 = __bfloat1622float2(hn2[3]), df3 = __bfloat1622float2(dy2[3]), wf3 = __bfloat1622float2(w2[3]);

                hh0 = hf0.x * rstd_pre; hh1 = hf0.y * rstd_pre;
                hh2 = hf1.x * rstd_pre; hh3 = hf1.y * rstd_pre;
                hh4 = hf2.x * rstd_pre; hh5 = hf2.y * rstd_pre;
                hh6 = hf3.x * rstd_pre; hh7 = hf3.y * rstd_pre;

                du0 = df0.x * wf0.x; du1 = df0.y * wf0.y;
                du2 = df1.x * wf1.x; du3 = df1.y * wf1.y;
                du4 = df2.x * wf2.x; du5 = df2.y * wf2.y;
                du6 = df3.x * wf3.x; du7 = df3.y * wf3.y;

                c_pre_loc = du0*hh0 + du1*hh1 + du2*hh2 + du3*hh3 + du4*hh4 + du5*hh5 + du6*hh6 + du7*hh7;
                if (need_dw_pre) {
                    dwpr0 += df0.x * hh0; dwpr1 += df0.y * hh1;
                    dwpr2 += df1.x * hh2; dwpr3 += df1.y * hh3;
                    dwpr4 += df2.x * hh4; dwpr5 += df2.y * hh5;
                    dwpr6 += df3.x * hh6; dwpr7 += df3.y * hh7;
                }
            }
            float c_pre = block_sum(c_pre_loc) * inv_d;

            if (active) {
                uint4 dhnu = reinterpret_cast<const uint4*>(dhn_r)[tid];
                const __nv_bfloat162* dhn2 = reinterpret_cast<const __nv_bfloat162*>(&dhnu);
                float2 n0 = __bfloat1622float2(dhn2[0]), n1 = __bfloat1622float2(dhn2[1]);
                float2 n2 = __bfloat1622float2(dhn2[2]), n3 = __bfloat1622float2(dhn2[3]);
                dh0 = n0.x + rstd_pre * (du0 - c_pre * hh0); dh1 = n0.y + rstd_pre * (du1 - c_pre * hh1);
                dh2 = n1.x + rstd_pre * (du2 - c_pre * hh2); dh3 = n1.y + rstd_pre * (du3 - c_pre * hh3);
                dh4 = n2.x + rstd_pre * (du4 - c_pre * hh4); dh5 = n2.y + rstd_pre * (du5 - c_pre * hh5);
                dh6 = n3.x + rstd_pre * (du6 - c_pre * hh6); dh7 = n3.y + rstd_pre * (du7 - c_pre * hh7);
                uint4 dres_u;
                __nv_bfloat162* dr2 = reinterpret_cast<__nv_bfloat162*>(&dres_u);
                dr2[0] = __floats2bfloat162_rn(dh0, dh1);
                dr2[1] = __floats2bfloat162_rn(dh2, dh3);
                dr2[2] = __floats2bfloat162_rn(dh4, dh5);
                dr2[3] = __floats2bfloat162_rn(dh6, dh7);
                reinterpret_cast<uint4*>(dres_r)[tid] = dres_u;
            }
        } else {
            if (active) {
                uint4 dhnu = reinterpret_cast<const uint4*>(dhn_r)[tid];
                const __nv_bfloat162* dhn2 = reinterpret_cast<const __nv_bfloat162*>(&dhnu);
                float2 n0 = __bfloat1622float2(dhn2[0]), n1 = __bfloat1622float2(dhn2[1]);
                float2 n2 = __bfloat1622float2(dhn2[2]), n3 = __bfloat1622float2(dhn2[3]);
                dh0 = n0.x; dh1 = n0.y; dh2 = n1.x; dh3 = n1.y;
                dh4 = n2.x; dh5 = n2.y; dh6 = n3.x; dh7 = n3.y;
            }
        }

        float sh0 = 0, sh1 = 0, sh2 = 0, sh3 = 0, sh4 = 0, sh5 = 0, sh6 = 0, sh7 = 0;
        float up0 = 0, up1 = 0, up2 = 0, up3 = 0, up4 = 0, up5 = 0, up6 = 0, up7 = 0;
        float c_post_loc = 0.0f;

        if (active) {
            uint4 su = reinterpret_cast<const uint4*>(sub_r)[tid];
            uint4 gu = reinterpret_cast<const uint4*>(gate_r)[tid];
            const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&su);
            const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
            const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(&wp_u);
            uint4 dg_u;
            __nv_bfloat162* dg2 = reinterpret_cast<__nv_bfloat162*>(&dg_u);

            auto proc_pair = [&](__nv_bfloat162 s_p, __nv_bfloat162 g_p, __nv_bfloat162 wp_p,
                                 __nv_bfloat162& dg_p, float d_a, float d_b,
                                 float& sh_a, float& sh_b, float& up_a, float& up_b,
                                 float& dwp_a, float& dwp_b) {
                float2 sf = __bfloat1622float2(s_p);
                float2 gf = __bfloat1622float2(g_p);
                float2 wpf = __bfloat1622float2(wp_p);
                sh_a = sf.x * rstd_post; sh_b = sf.y * rstd_post;
                float ga_a, dga_a, ga_b, dga_b;
                if constexpr (USE_TANH_GATE) {
                    ga_a = ptx_tanh(gf.x); dga_a = 1.0f - ga_a * ga_a;
                    ga_b = ptx_tanh(gf.y); dga_b = 1.0f - ga_b * ga_b;
                } else {
                    ga_a = ptx_sigmoid(gf.x); dga_a = ga_a * (1.0f - ga_a);
                    ga_b = ptx_sigmoid(gf.y); dga_b = ga_b * (1.0f - ga_b);
                }
                dg_p = __floats2bfloat162_rn((d_a * dga_a) * (sh_a * wpf.x), (d_b * dga_b) * (sh_b * wpf.y));
                float dhg_a = d_a * ga_a, dhg_b = d_b * ga_b;
                if (need_dw_post) {
                    dwp_a += dhg_a * sh_a;
                    dwp_b += dhg_b * sh_b;
                }
                up_a = dhg_a * wpf.x; up_b = dhg_b * wpf.y;
                c_post_loc += up_a * sh_a + up_b * sh_b;
            };
            proc_pair(s2[0], g2[0], wp2[0], dg2[0], dh0, dh1, sh0, sh1, up0, up1, dwp0, dwp1);
            proc_pair(s2[1], g2[1], wp2[1], dg2[1], dh2, dh3, sh2, sh3, up2, up3, dwp2, dwp3);
            proc_pair(s2[2], g2[2], wp2[2], dg2[2], dh4, dh5, sh4, sh5, up4, up5, dwp4, dwp5);
            proc_pair(s2[3], g2[3], wp2[3], dg2[3], dh6, dh7, sh6, sh7, up6, up7, dwp6, dwp7);
            reinterpret_cast<uint4*>(dgate_r)[tid] = dg_u;
        }
        float c_post = block_sum(c_post_loc) * inv_d;

        if (active) {
            uint4 ds_u;
            __nv_bfloat162* ds2 = reinterpret_cast<__nv_bfloat162*>(&ds_u);
            ds2[0] = __floats2bfloat162_rn(rstd_post * (up0 - c_post * sh0), rstd_post * (up1 - c_post * sh1));
            ds2[1] = __floats2bfloat162_rn(rstd_post * (up2 - c_post * sh2), rstd_post * (up3 - c_post * sh3));
            ds2[2] = __floats2bfloat162_rn(rstd_post * (up4 - c_post * sh4), rstd_post * (up5 - c_post * sh5));
            ds2[3] = __floats2bfloat162_rn(rstd_post * (up6 - c_post * sh6), rstd_post * (up7 - c_post * sh7));
            reinterpret_cast<uint4*>(dsub_r)[tid] = ds_u;
        }
    }

    if (active) {
        const int64_t pid = static_cast<int64_t>(blockIdx.x);
        const int d0 = tid << 3;
        if (need_dw_post) {
            *reinterpret_cast<float4*>(dWPostPart + pid * D + d0)     = make_float4(dwp0, dwp1, dwp2, dwp3);
            *reinterpret_cast<float4*>(dWPostPart + pid * D + d0 + 4) = make_float4(dwp4, dwp5, dwp6, dwp7);
        }
        if constexpr (HAS_PRE_NORM) {
            if (need_dw_pre) {
                *reinterpret_cast<float4*>(dWPrePart + pid * D + d0)     = make_float4(dwpr0, dwpr1, dwpr2, dwpr3);
                *reinterpret_cast<float4*>(dWPrePart + pid * D + d0 + 4) = make_float4(dwpr4, dwpr5, dwpr6, dwpr7);
            }
        }
    }
}

} // anonymous namespace

// ============================================================================
// C++ Launch Wrappers
// ============================================================================

std::vector<torch::Tensor> muse_gated_gqa_fwd_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor o_gate, torch::Tensor o_norm_w,
    int64_t window_size, double sm_scale_log2, double eps, bool bshd_layout
) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kBFloat16, "BF16 CUDA required");
    const int64_t B = q.size(0), H_Q = q.size(1), S = q.size(2), D = q.size(3);
    const int64_t H_KV = k.size(1);
    TORCH_CHECK(D == 128, "Hopper sm_90a WGMMA kernel requires D=128");

    auto o_pre = torch::empty({B, H_Q, S, D}, q.options());
    auto y = bshd_layout
        ? torch::empty({B, S, H_Q, D}, q.options()).transpose(1, 2)
        : torch::empty({B, H_Q, S, D}, q.options());
    auto lse2 = torch::empty({B, H_Q, S}, q.options().dtype(torch::kFloat32));
    auto rstd = torch::empty({B, H_Q, S}, q.options().dtype(torch::kFloat32));

    constexpr int kFwdSmem = 82944;
    static_assert(kFwdSmem <= kHopperMaxSmem, "SMEM exceeds 228 KB");
    MUSE_CUDA_CHECK(cudaFuncSetAttribute(
        muse_gated_gqa_fwd_sm90_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kFwdSmem
    ));
    dim3 grid(static_cast<unsigned>((S + 63) / 64), static_cast<unsigned>(B * H_Q));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    muse_gated_gqa_fwd_sm90_kernel<<<grid, 128, kFwdSmem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(o_gate.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(o_norm_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(o_pre.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
        lse2.data_ptr<float>(),
        rstd.data_ptr<float>(),
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        o_gate.stride(0), o_gate.stride(1), o_gate.stride(2),
        o_pre.stride(0), o_pre.stride(1), o_pre.stride(2),
        y.stride(0), y.stride(1), y.stride(2),
        static_cast<int>(S), static_cast<int>(H_Q), static_cast<int>(H_Q / H_KV),
        static_cast<int>(window_size), static_cast<float>(sm_scale_log2), static_cast<float>(eps)
    );
    MUSE_CUDA_CHECK(cudaGetLastError());
    return {y, o_pre, lse2, rstd};
}

std::vector<torch::Tensor> muse_gated_gqa_bwd_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor o_gate, torch::Tensor o_norm_w,
    torch::Tensor o_pre, torch::Tensor lse2, torch::Tensor rstd,
    torch::Tensor dy,
    int64_t window_size, double sm_scale, double sm_scale_log2,
    bool bshd_layout, bool need_dnw
) {
    const int64_t B = q.size(0), H_Q = q.size(1), S = q.size(2), D = q.size(3);
    const int64_t H_KV = k.size(1);
    const int64_t bh_total = B * H_Q;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto alloc = [&](int64_t nh) {
        return bshd_layout
            ? torch::empty({B, S, nh, D}, q.options()).transpose(1, 2)
            : torch::empty({B, nh, S, D}, q.options());
    };
    auto do_pre = torch::empty_like(o_pre);
    auto dgate = alloc(H_Q);
    auto delta = torch::empty({B, H_Q, S}, q.options().dtype(torch::kFloat32));
    int64_t n_groups = (bh_total * S + 7) / 8;
    int n_progs = static_cast<int>(std::min<int64_t>(kPersistentProgs, std::max<int64_t>(1, n_groups)));
    auto dnw_part = need_dnw
        ? torch::empty({n_progs, D}, q.options().dtype(torch::kFloat32))
        : torch::empty({0}, q.options().dtype(torch::kFloat32));

    muse_gated_gqa_bwd_prep_sm90_kernel<<<static_cast<unsigned>(n_progs), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(o_pre.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(o_gate.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(o_norm_w.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr<at::BFloat16>()),
        rstd.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(do_pre.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(dgate.data_ptr<at::BFloat16>()),
        delta.data_ptr<float>(),
        need_dnw ? dnw_part.data_ptr<float>() : nullptr,
        bh_total, static_cast<int>(H_Q), static_cast<int>(S),
        o_pre.stride(0), o_pre.stride(1), o_pre.stride(2),
        o_gate.stride(0), o_gate.stride(1), o_gate.stride(2),
        dy.stride(0), dy.stride(1), dy.stride(2),
        do_pre.stride(0), do_pre.stride(1), do_pre.stride(2),
        dgate.stride(0), dgate.stride(1), dgate.stride(2),
        need_dnw ? 1 : 0
    );
    MUSE_CUDA_CHECK(cudaGetLastError());

    auto dq = alloc(H_Q);
    auto dk = alloc(H_KV);
    auto dv = alloc(H_KV);

    constexpr int kBwdDqSmem = 115712;
    static_assert(kBwdDqSmem <= kHopperMaxSmem, "SMEM exceeds 228 KB");
    MUSE_CUDA_CHECK(cudaFuncSetAttribute(
        muse_gated_gqa_bwd_dq_sm90_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kBwdDqSmem
    ));
    dim3 grid_dq(static_cast<unsigned>((S + 63) / 64), static_cast<unsigned>(B * H_Q));
    muse_gated_gqa_bwd_dq_sm90_kernel<<<grid_dq, 128, kBwdDqSmem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(do_pre.data_ptr<at::BFloat16>()),
        lse2.data_ptr<float>(),
        delta.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(dq.data_ptr<at::BFloat16>()),
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        do_pre.stride(0), do_pre.stride(1), do_pre.stride(2),
        dq.stride(0), dq.stride(1), dq.stride(2),
        static_cast<int>(S), static_cast<int>(H_Q), static_cast<int>(H_Q / H_KV),
        static_cast<int>(window_size), static_cast<float>(sm_scale), static_cast<float>(sm_scale_log2)
    );
    MUSE_CUDA_CHECK(cudaGetLastError());

    constexpr int kBwdDkvSmem = 148480;
    static_assert(kBwdDkvSmem <= kHopperMaxSmem, "SMEM exceeds 228 KB");
    MUSE_CUDA_CHECK(cudaFuncSetAttribute(
        muse_gated_gqa_bwd_dkdv_sm90_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kBwdDkvSmem
    ));
    dim3 grid_dkv(static_cast<unsigned>((S + 63) / 64), static_cast<unsigned>(B * H_KV));
    muse_gated_gqa_bwd_dkdv_sm90_kernel<<<grid_dkv, 128, kBwdDkvSmem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(do_pre.data_ptr<at::BFloat16>()),
        lse2.data_ptr<float>(),
        delta.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(dk.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(dv.data_ptr<at::BFloat16>()),
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        do_pre.stride(0), do_pre.stride(1), do_pre.stride(2),
        dk.stride(0), dk.stride(1), dk.stride(2),
        dv.stride(0), dv.stride(1), dv.stride(2),
        static_cast<int>(S), static_cast<int>(H_Q), static_cast<int>(H_KV), static_cast<int>(H_Q / H_KV),
        static_cast<int>(window_size), static_cast<float>(sm_scale), static_cast<float>(sm_scale_log2)
    );
    MUSE_CUDA_CHECK(cudaGetLastError());
    return {dq, dk, dv, dgate, dnw_part};
}

std::vector<torch::Tensor> muse_post_gated_res_pre_norm_fwd_cuda(
    torch::Tensor residual, torch::Tensor sublayer_out, torch::Tensor gate_logits,
    torch::Tensor w_post, torch::Tensor w_pre,
    double eps, bool use_tanh_gate, bool has_pre_norm
) {
    const int64_t n_rows = residual.size(0), D = residual.size(1);
    TORCH_CHECK(residual.scalar_type() == torch::kBFloat16 && (D % 8) == 0 && D <= 4096, "BF16 D%8==0 D<=4096");
    auto h_next = torch::empty_like(residual);
    auto y_pre = has_pre_norm ? torch::empty_like(residual) : torch::empty({0}, residual.options());
    auto rstd_post = torch::empty({n_rows}, residual.options().dtype(torch::kFloat32));
    auto rstd_pre = has_pre_norm ? torch::empty({n_rows}, residual.options().dtype(torch::kFloat32)) : torch::empty({0}, residual.options().dtype(torch::kFloat32));
    if (n_rows == 0) return {h_next, y_pre, rstd_post, rstd_pre};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto tanh_tag, auto pre_tag, auto bt_tag) {
        constexpr int UT = decltype(tanh_tag)::value;
        constexpr int HP = decltype(pre_tag)::value;
        constexpr int BT = decltype(bt_tag)::value;
        muse_post_gated_res_pre_norm_fwd_bf16_single_pass_kernel<UT, HP, BT><<<static_cast<unsigned>(n_rows), BT, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(sublayer_out.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(gate_logits.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(w_post.data_ptr<at::BFloat16>()),
            has_pre_norm ? reinterpret_cast<const __nv_bfloat16*>(w_pre.data_ptr<at::BFloat16>()) : nullptr,
            reinterpret_cast<__nv_bfloat16*>(h_next.data_ptr<at::BFloat16>()),
            has_pre_norm ? reinterpret_cast<__nv_bfloat16*>(y_pre.data_ptr<at::BFloat16>()) : nullptr,
            rstd_post.data_ptr<float>(),
            has_pre_norm ? rstd_pre.data_ptr<float>() : nullptr,
            n_rows, static_cast<int>(D), static_cast<float>(eps)
        );
    };

    #define DISPATCH_SEAM_FWD(BT)                                                                                 \
        if (use_tanh_gate && has_pre_norm)       launch(std::integral_constant<int,1>{}, std::integral_constant<int,1>{}, std::integral_constant<int,BT>{}); \
        else if (use_tanh_gate && !has_pre_norm) launch(std::integral_constant<int,1>{}, std::integral_constant<int,0>{}, std::integral_constant<int,BT>{}); \
        else if (!use_tanh_gate && has_pre_norm) launch(std::integral_constant<int,0>{}, std::integral_constant<int,1>{}, std::integral_constant<int,BT>{}); \
        else                                     launch(std::integral_constant<int,0>{}, std::integral_constant<int,0>{}, std::integral_constant<int,BT>{});

    if (D <= 2048) { DISPATCH_SEAM_FWD(256) }
    else { DISPATCH_SEAM_FWD(512) }
    #undef DISPATCH_SEAM_FWD
    MUSE_CUDA_CHECK(cudaGetLastError());
    return {h_next, y_pre, rstd_post, rstd_pre};
}

std::vector<torch::Tensor> muse_post_gated_res_pre_norm_bwd_cuda(
    torch::Tensor sublayer_out, torch::Tensor gate_logits,
    torch::Tensor w_post, torch::Tensor w_pre,
    torch::Tensor h_next, torch::Tensor rstd_post, torch::Tensor rstd_pre,
    torch::Tensor dh_next, torch::Tensor dy_pre,
    bool use_tanh_gate, bool has_pre_norm, bool need_dw_post, bool need_dw_pre
) {
    const int64_t n_rows = sublayer_out.size(0), D = sublayer_out.size(1);
    TORCH_CHECK(sublayer_out.scalar_type() == torch::kBFloat16 && (D % 8) == 0 && D <= 4096, "BF16 D%8==0 D<=4096");
    auto dres = has_pre_norm ? torch::empty_like(sublayer_out) : dh_next;
    auto dsub = torch::empty_like(sublayer_out);
    auto dgate = torch::empty_like(gate_logits);
    int n_progs = static_cast<int>(std::min<int64_t>(kPersistentProgs, std::max<int64_t>(1, (n_rows + 7) / 8)));
    auto dwp_part = need_dw_post ? torch::empty({n_progs, D}, sublayer_out.options().dtype(torch::kFloat32)) : torch::empty({0}, sublayer_out.options().dtype(torch::kFloat32));
    auto dwpre_part = (has_pre_norm && need_dw_pre) ? torch::empty({n_progs, D}, sublayer_out.options().dtype(torch::kFloat32)) : torch::empty({0}, sublayer_out.options().dtype(torch::kFloat32));
    if (n_rows == 0) return {dres, dsub, dgate, dwp_part, dwpre_part};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto launch = [&](auto tanh_tag, auto pre_tag, auto bt_tag) {
        constexpr int UT = decltype(tanh_tag)::value;
        constexpr int HP = decltype(pre_tag)::value;
        constexpr int BT = decltype(bt_tag)::value;
        muse_post_gated_res_pre_norm_bwd_bf16_single_pass_kernel<UT, HP, BT><<<static_cast<unsigned>(n_progs), BT, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(sublayer_out.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(gate_logits.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(w_post.data_ptr<at::BFloat16>()),
            has_pre_norm ? reinterpret_cast<const __nv_bfloat16*>(w_pre.data_ptr<at::BFloat16>()) : nullptr,
            has_pre_norm ? reinterpret_cast<const __nv_bfloat16*>(h_next.data_ptr<at::BFloat16>()) : nullptr,
            rstd_post.data_ptr<float>(),
            has_pre_norm ? rstd_pre.data_ptr<float>() : nullptr,
            reinterpret_cast<const __nv_bfloat16*>(dh_next.data_ptr<at::BFloat16>()),
            has_pre_norm ? reinterpret_cast<const __nv_bfloat16*>(dy_pre.data_ptr<at::BFloat16>()) : nullptr,
            has_pre_norm ? reinterpret_cast<__nv_bfloat16*>(dres.data_ptr<at::BFloat16>()) : nullptr,
            reinterpret_cast<__nv_bfloat16*>(dsub.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dgate.data_ptr<at::BFloat16>()),
            need_dw_post ? dwp_part.data_ptr<float>() : nullptr,
            (has_pre_norm && need_dw_pre) ? dwpre_part.data_ptr<float>() : nullptr,
            n_rows, static_cast<int>(D), need_dw_post ? 1 : 0, (has_pre_norm && need_dw_pre) ? 1 : 0
        );
    };

    #define DISPATCH_SEAM_BWD(BT)                                                                                 \
        if (use_tanh_gate && has_pre_norm)       launch(std::integral_constant<int,1>{}, std::integral_constant<int,1>{}, std::integral_constant<int,BT>{}); \
        else if (use_tanh_gate && !has_pre_norm) launch(std::integral_constant<int,1>{}, std::integral_constant<int,0>{}, std::integral_constant<int,BT>{}); \
        else if (!use_tanh_gate && has_pre_norm) launch(std::integral_constant<int,0>{}, std::integral_constant<int,1>{}, std::integral_constant<int,BT>{}); \
        else                                     launch(std::integral_constant<int,0>{}, std::integral_constant<int,0>{}, std::integral_constant<int,BT>{});

    if (D <= 2048) { DISPATCH_SEAM_BWD(256) }
    else { DISPATCH_SEAM_BWD(512) }
    #undef DISPATCH_SEAM_BWD
    MUSE_CUDA_CHECK(cudaGetLastError());
    return {dres, dsub, dgate, dwp_part, dwpre_part};
}
"""


def _is_hopper_cuda(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    cap = torch.cuda.get_device_capability(device)
    return cap[0] == 9


def get_muse_sm90_ext(verbose: bool = False) -> Any:
    """JIT-compile and cache the raw Hopper sm_90a Muse CUDA/PTX extension via `load_inline`."""
    global _EXT_MOD, _EXT_BUILD_ERROR
    if _EXT_MOD is not None:
        return _EXT_MOD
    if _EXT_BUILD_ERROR is not None:
        return None
    if not _is_hopper_cuda():
        return None
    with _EXT_LOCK:
        if _EXT_MOD is not None:
            return _EXT_MOD
        if _EXT_BUILD_ERROR is not None:
            return None
        try:
            from torch.utils.cpp_extension import load_inline

            build_dir = os.environ.get("MUSE_PTX_BUILD_DIR")
            if build_dir:
                os.makedirs(build_dir, exist_ok=True)
            _EXT_MOD = load_inline(
                name="muse_sm90_ptx_ext",
                cpp_sources=[MUSE_SM90_CPP_SOURCE],
                cuda_sources=[MUSE_SM90_CUDA_SOURCE],
                functions=[
                    "muse_gated_gqa_fwd_cuda",
                    "muse_gated_gqa_bwd_cuda",
                    "muse_post_gated_res_pre_norm_fwd_cuda",
                    "muse_post_gated_res_pre_norm_bwd_cuda",
                ],
                extra_cuda_cflags=CUDA_NVCC_FLAGS,
                extra_cflags=["-O3"],
                build_directory=build_dir,
                verbose=verbose,
            )
        except Exception as exc:  # pragma: no cover
            _EXT_BUILD_ERROR = exc
            return None
    return _EXT_MOD


# =============================================================================
# 1) Muse Gated-GQA FlashAttention (Hopper PTX + Exact fp32_max_err==0.0 Fallback)
# =============================================================================

def eager_muse_gated_gqa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o_gate: torch.Tensor,
    o_norm_w: torch.Tensor,
    *,
    sliding_window: int | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Exact IEEE FP32/FP64 reference for Muse Gated-GQA (`fp32_max_err == 0.0` fallback)."""
    work_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    _, num_q_heads, seq_len, head_dim = q.shape
    gqa_ratio = num_q_heads // k.shape[1]
    k_rep = k.repeat_interleave(gqa_ratio, dim=1)
    v_rep = v.repeat_interleave(gqa_ratio, dim=1)

    pos = torch.arange(seq_len, device=q.device)
    diff = pos[:, None] - pos[None, :]
    valid = (diff >= 0) & (diff < sliding_window) if (sliding_window is not None and sliding_window > 0) else (diff >= 0)

    q_fp = q.to(work_dtype)
    k_fp = k_rep.to(work_dtype)
    v_fp = v_rep.to(work_dtype)
    scores = torch.matmul(q_fp, k_fp.transpose(-2, -1)) * (head_dim ** -0.5)
    scores = scores.masked_fill(~valid.unsqueeze(0).unsqueeze(0), float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    o_pre = torch.matmul(probs, v_fp)

    rstd = torch.rsqrt(o_pre.square().mean(dim=-1, keepdim=True) + float(eps))
    o_norm = o_pre * rstd * o_norm_w.to(work_dtype)
    y = o_norm * torch.sigmoid(o_gate.to(work_dtype))
    return y.to(q.dtype)


def _is_aligned_unit_last(t: torch.Tensor) -> bool:
    return (
        t.stride(-1) == 1
        and (t.data_ptr() % 16) == 0
        and ((t.stride(0) * t.element_size()) % 16) == 0
        and ((t.stride(1) * t.element_size()) % 16) == 0
        and ((t.stride(2) * t.element_size()) % 16) == 0
    )


class _MuseGatedGQAPTXFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        o_gate: torch.Tensor,
        o_norm_w: torch.Tensor,
        window_size: int,
        eps: float,
    ) -> torch.Tensor:
        ext = get_muse_sm90_ext()
        assert ext is not None
        _, num_q_heads, _, head_dim = q.shape
        sm_scale = head_dim ** -0.5
        sm_scale_log2 = sm_scale * LOG2E

        qc = q if _is_aligned_unit_last(q) else q.contiguous()
        kc = k if _is_aligned_unit_last(k) else k.contiguous()
        vc = v if _is_aligned_unit_last(v) else v.contiguous()
        gc = o_gate if _is_aligned_unit_last(o_gate) else o_gate.contiguous()
        nwc = o_norm_w if o_norm_w.is_contiguous() else o_norm_w.contiguous()

        bshd_layout = bool(qc.stride(1) == head_dim and qc.stride(2) >= num_q_heads * head_dim)
        y, o_pre, lse2, rstd = ext.muse_gated_gqa_fwd_cuda(
            qc, kc, vc, gc, nwc, int(window_size), float(sm_scale_log2), float(eps), bshd_layout
        )
        ctx.save_for_backward(qc, kc, vc, gc, nwc, o_pre, lse2, rstd)
        ctx.meta = (int(window_size), float(sm_scale), float(sm_scale_log2), bshd_layout)
        return y

    @staticmethod
    def backward(ctx: Any, grad_y: torch.Tensor) -> tuple[Any, ...]:
        ext = get_muse_sm90_ext()
        assert ext is not None
        qc, kc, vc, gc, nwc, o_pre, lse2, rstd = ctx.saved_tensors
        window_size, sm_scale, sm_scale_log2, bshd_layout = ctx.meta
        dy = grad_y if _is_aligned_unit_last(grad_y) else grad_y.contiguous()
        need_dnw = bool(ctx.needs_input_grad[4])

        dq, dk, dv, dgate, dnw_part = ext.muse_gated_gqa_bwd_cuda(
            qc, kc, vc, gc, nwc, o_pre, lse2, rstd, dy,
            window_size, sm_scale, sm_scale_log2, bshd_layout, need_dnw,
        )
        do_norm_w = (
            (dnw_part[0] if dnw_part.shape[0] == 1 else dnw_part.sum(dim=0)).to(nwc.dtype)
            if need_dnw
            else None
        )
        return (
            dq if ctx.needs_input_grad[0] else None,
            dk if ctx.needs_input_grad[1] else None,
            dv if ctx.needs_input_grad[2] else None,
            dgate if ctx.needs_input_grad[3] else None,
            do_norm_w,
            None,
            None,
        )


def fused_muse_gated_gqa_ptx(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o_gate: torch.Tensor,
    o_norm_w: torch.Tensor,
    *,
    sliding_window: int | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Hopper sm_90a raw PTX WGMMA Gated-GQA FlashAttention with exact `fp32_max_err == 0.0` FP32 fallback."""
    seq_len = q.shape[2]
    head_dim = q.shape[3]
    eff_window = seq_len if (sliding_window is None or sliding_window <= 0) else int(sliding_window)
    if (
        q.is_cuda
        and q.dtype == torch.bfloat16
        and k.dtype == torch.bfloat16
        and v.dtype == torch.bfloat16
        and o_gate.dtype == torch.bfloat16
        and o_norm_w.dtype == torch.bfloat16
        and head_dim == 128
        and _is_hopper_cuda(q.device)
        and get_muse_sm90_ext() is not None
    ):
        return _MuseGatedGQAPTXFn.apply(q, k, v, o_gate, o_norm_w, eff_window, float(eps))
    return eager_muse_gated_gqa(q, k, v, o_gate, o_norm_w, sliding_window=sliding_window, eps=eps)


# =============================================================================
# 2) Single-Pass PostRMSNorm + GatedRes (+ PreRMSNorm) Seam
# =============================================================================

def eager_muse_post_gated_res_pre_norm(
    residual: torch.Tensor,
    sublayer_out: torch.Tensor,
    gate_logits: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor | None = None,
    *,
    eps: float = 1e-6,
    use_tanh_gate: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
    """Exact IEEE FP32/FP64 reference for Muse `PostRMSNorm + GatedRes (+ optional PreRMSNorm)`."""
    work_dtype = torch.float64 if residual.dtype == torch.float64 else torch.float32
    sub_fp = sublayer_out.to(work_dtype)
    rstd_post = torch.rsqrt(sub_fp.square().mean(dim=-1, keepdim=True) + float(eps))
    post_normed = sub_fp * rstd_post * w_post.to(work_dtype)
    gate_fp = gate_logits.to(work_dtype)
    gate_act = torch.tanh(gate_fp) if use_tanh_gate else torch.sigmoid(gate_fp)
    h_next = (residual.to(work_dtype) + gate_act * post_normed).to(residual.dtype)
    if w_pre is None:
        return h_next
    hn_fp = h_next.to(work_dtype)
    rstd_pre = torch.rsqrt(hn_fp.square().mean(dim=-1, keepdim=True) + float(eps))
    y_pre = (hn_fp * rstd_pre * w_pre.to(work_dtype)).to(residual.dtype)
    return h_next, y_pre


class _MusePostGatedResPreNormPTXFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        residual: torch.Tensor,
        sublayer_out: torch.Tensor,
        gate_logits: torch.Tensor,
        w_post: torch.Tensor,
        w_pre: torch.Tensor,
        eps: float,
        use_tanh_gate: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ext = get_muse_sm90_ext()
        assert ext is not None
        orig_shape = residual.shape
        D = orig_shape[-1]
        n_rows = residual.numel() // D
        res_2d = residual.reshape(n_rows, D).contiguous()
        sub_2d = sublayer_out.reshape(n_rows, D).contiguous()
        gate_2d = gate_logits.reshape(n_rows, D).contiguous()
        wp_c = w_post.contiguous()
        wpre_c = w_pre.contiguous()

        h_next, y_pre, rstd_post, rstd_pre = ext.muse_post_gated_res_pre_norm_fwd_cuda(
            res_2d, sub_2d, gate_2d, wp_c, wpre_c, float(eps), bool(use_tanh_gate), True
        )
        ctx.save_for_backward(sub_2d, gate_2d, wp_c, wpre_c, h_next, rstd_post, rstd_pre)
        ctx.meta = (orig_shape, bool(use_tanh_gate))
        return h_next.view(orig_shape), y_pre.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, grad_h_next: torch.Tensor | None, grad_y_pre: torch.Tensor | None) -> tuple[Any, ...]:
        ext = get_muse_sm90_ext()
        assert ext is not None
        sub_2d, gate_2d, wp_c, wpre_c, h_next, rstd_post, rstd_pre = ctx.saved_tensors
        orig_shape, use_tanh_gate = ctx.meta
        n_rows, D = sub_2d.shape
        has_pre_grad = grad_y_pre is not None
        dh_next_2d = grad_h_next.reshape(n_rows, D).contiguous() if grad_h_next is not None else torch.zeros_like(sub_2d)
        dy_pre_2d = grad_y_pre.reshape(n_rows, D).contiguous() if has_pre_grad else sub_2d
        need_dw_post = bool(ctx.needs_input_grad[3])
        need_dw_pre = bool(ctx.needs_input_grad[4]) and has_pre_grad

        dres, dsub, dgate, dwp_part, dwpre_part = ext.muse_post_gated_res_pre_norm_bwd_cuda(
            sub_2d, gate_2d, wp_c, wpre_c, h_next, rstd_post, rstd_pre,
            dh_next_2d, dy_pre_2d, use_tanh_gate, has_pre_grad, need_dw_post, need_dw_pre,
        )
        dw_post = (
            (dwp_part[0] if dwp_part.shape[0] == 1 else dwp_part.sum(dim=0)).to(wp_c.dtype)
            if need_dw_post
            else None
        )
        dw_pre = (
            (dwpre_part[0] if dwpre_part.shape[0] == 1 else dwpre_part.sum(dim=0)).to(wpre_c.dtype)
            if need_dw_pre
            else None
        )
        return (
            dres.view(orig_shape) if ctx.needs_input_grad[0] else None,
            dsub.view(orig_shape) if ctx.needs_input_grad[1] else None,
            dgate.view(orig_shape) if ctx.needs_input_grad[2] else None,
            dw_post,
            dw_pre,
            None,
            None,
        )


class _MusePostGatedResOnlyPTXFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        residual: torch.Tensor,
        sublayer_out: torch.Tensor,
        gate_logits: torch.Tensor,
        w_post: torch.Tensor,
        eps: float,
        use_tanh_gate: bool,
    ) -> torch.Tensor:
        ext = get_muse_sm90_ext()
        assert ext is not None
        orig_shape = residual.shape
        D = orig_shape[-1]
        n_rows = residual.numel() // D
        res_2d = residual.reshape(n_rows, D).contiguous()
        sub_2d = sublayer_out.reshape(n_rows, D).contiguous()
        gate_2d = gate_logits.reshape(n_rows, D).contiguous()
        wp_c = w_post.contiguous()

        h_next, _, rstd_post, _ = ext.muse_post_gated_res_pre_norm_fwd_cuda(
            res_2d, sub_2d, gate_2d, wp_c, wp_c, float(eps), bool(use_tanh_gate), False
        )
        ctx.save_for_backward(sub_2d, gate_2d, wp_c, rstd_post)
        ctx.meta = (orig_shape, bool(use_tanh_gate))
        return h_next.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, grad_h_next: torch.Tensor) -> tuple[Any, ...]:
        ext = get_muse_sm90_ext()
        assert ext is not None
        sub_2d, gate_2d, wp_c, rstd_post = ctx.saved_tensors
        orig_shape, use_tanh_gate = ctx.meta
        n_rows, D = sub_2d.shape
        dh_next_2d = grad_h_next.reshape(n_rows, D).contiguous()
        need_dw_post = bool(ctx.needs_input_grad[3])

        dres, dsub, dgate, dwp_part, _ = ext.muse_post_gated_res_pre_norm_bwd_cuda(
            sub_2d, gate_2d, wp_c, wp_c, sub_2d, rstd_post, rstd_post,
            dh_next_2d, sub_2d, use_tanh_gate, False, need_dw_post, False,
        )
        dw_post = (
            (dwp_part[0] if dwp_part.shape[0] == 1 else dwp_part.sum(dim=0)).to(wp_c.dtype)
            if need_dw_post
            else None
        )
        return (
            dres.view(orig_shape) if ctx.needs_input_grad[0] else None,
            dsub.view(orig_shape) if ctx.needs_input_grad[1] else None,
            dgate.view(orig_shape) if ctx.needs_input_grad[2] else None,
            dw_post,
            None,
            None,
        )


def fused_muse_post_gated_res_pre_norm_ptx(
    residual: torch.Tensor,
    sublayer_out: torch.Tensor,
    gate_logits: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor,
    *,
    eps: float = 1e-6,
    use_tanh_gate: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw PTX uint4 single-pass `PostRMSNorm + GatedRes + PreRMSNorm` seam with exact FP32/FP64 fallback."""
    D = residual.shape[-1]
    if (
        residual.is_cuda
        and residual.dtype == torch.bfloat16
        and sublayer_out.dtype == torch.bfloat16
        and gate_logits.dtype == torch.bfloat16
        and w_post.dtype == torch.bfloat16
        and w_pre.dtype == torch.bfloat16
        and (D % 8) == 0
        and D <= 4096
        and _is_hopper_cuda(residual.device)
        and get_muse_sm90_ext() is not None
    ):
        return _MusePostGatedResPreNormPTXFn.apply(
            residual, sublayer_out, gate_logits, w_post, w_pre, float(eps), bool(use_tanh_gate)
        )
    out = eager_muse_post_gated_res_pre_norm(
        residual, sublayer_out, gate_logits, w_post, w_pre, eps=eps, use_tanh_gate=use_tanh_gate
    )
    assert isinstance(out, tuple)
    return out


def fused_muse_post_gated_res_ptx(
    residual: torch.Tensor,
    sublayer_out: torch.Tensor,
    gate_logits: torch.Tensor,
    w_post: torch.Tensor,
    *,
    eps: float = 1e-6,
    use_tanh_gate: bool = False,
) -> torch.Tensor:
    """Raw PTX uint4 single-pass `PostRMSNorm + GatedRes` (layer-tail, no PreRMSNorm) with exact FP32/FP64 fallback."""
    D = residual.shape[-1]
    if (
        residual.is_cuda
        and residual.dtype == torch.bfloat16
        and sublayer_out.dtype == torch.bfloat16
        and gate_logits.dtype == torch.bfloat16
        and w_post.dtype == torch.bfloat16
        and (D % 8) == 0
        and D <= 4096
        and _is_hopper_cuda(residual.device)
        and get_muse_sm90_ext() is not None
    ):
        return _MusePostGatedResOnlyPTXFn.apply(
            residual, sublayer_out, gate_logits, w_post, float(eps), bool(use_tanh_gate)
        )
    out = eager_muse_post_gated_res_pre_norm(
        residual, sublayer_out, gate_logits, w_post, None, eps=eps, use_tanh_gate=use_tanh_gate
    )
    assert isinstance(out, torch.Tensor)
    return out


def install_muse_sm90_ptx() -> dict[str, int]:
    """Install Wave-11 raw Hopper sm_90a PTX engines into Halo's `muse` module if present."""
    if get_muse_sm90_ext() is None:
        return {"ptx_muse_attn": 0, "ptx_muse_seam": 0}
    ok_attn = 0
    ok_seam = 0
    for mod_name in ("halo.models.families.muse", "muse_wave8", "muse"):
        try:
            mod = __import__(mod_name, fromlist=["fused_muse_gated_gqa"])
            if hasattr(mod, "fused_muse_gated_gqa"):
                setattr(mod, "fused_muse_gated_gqa", fused_muse_gated_gqa_ptx)
                ok_attn = 1
            if hasattr(mod, "fused_muse_post_gated_res_pre_norm"):
                setattr(mod, "fused_muse_post_gated_res_pre_norm", fused_muse_post_gated_res_pre_norm_ptx)
                ok_seam = 1
            if hasattr(mod, "fused_muse_post_gated_res"):
                setattr(mod, "fused_muse_post_gated_res", fused_muse_post_gated_res_ptx)
                ok_seam = 1
        except Exception:
            continue
    return {"ptx_muse_attn": ok_attn, "ptx_muse_seam": ok_seam}


def warm_muse_sm90_ptx(device: str | torch.device = "cuda") -> bool:
    """Compile, smoke-test, and verify `torch.equal` determinism of Muse sm_90a PTX kernels."""
    if not torch.cuda.is_available():
        return False
    dev = torch.device(device)
    if not _is_hopper_cuda(dev) or get_muse_sm90_ext() is None:
        return False
    gen = torch.Generator(device=dev).manual_seed(2026)
    q = torch.randn((1, 4, 128, 128), device=dev, dtype=torch.bfloat16, generator=gen)
    k = torch.randn((1, 2, 128, 128), device=dev, dtype=torch.bfloat16, generator=gen)
    v = torch.randn((1, 2, 128, 128), device=dev, dtype=torch.bfloat16, generator=gen)
    g = torch.randn((1, 4, 128, 128), device=dev, dtype=torch.bfloat16, generator=gen)
    nw = torch.ones((128,), device=dev, dtype=torch.bfloat16)
    dy = torch.randn((1, 4, 128, 128), device=dev, dtype=torch.bfloat16, generator=gen)

    outs = []
    for _ in range(2):
        qi = q.clone().requires_grad_(True)
        ki = k.clone().requires_grad_(True)
        vi = v.clone().requires_grad_(True)
        gi = g.clone().requires_grad_(True)
        nwi = nw.clone().requires_grad_(True)
        y = fused_muse_gated_gqa_ptx(qi, ki, vi, gi, nwi)
        y.backward(dy)
        outs.append((y.detach(), qi.grad.detach(), ki.grad.detach(), vi.grad.detach(), gi.grad.detach(), nwi.grad.detach()))
    for a, b in zip(outs[0], outs[1], strict=True):
        if not torch.equal(a, b):
            raise RuntimeError("Muse gated-GQA PTX determinism check failed")

    res = torch.randn((2, 64, 512), device=dev, dtype=torch.bfloat16, generator=gen)
    sub = torch.randn((2, 64, 512), device=dev, dtype=torch.bfloat16, generator=gen)
    gl = torch.randn((2, 64, 512), device=dev, dtype=torch.bfloat16, generator=gen)
    wp = torch.ones((512,), device=dev, dtype=torch.bfloat16)
    wpre = torch.ones((512,), device=dev, dtype=torch.bfloat16)
    dh = torch.randn_like(res)
    dyp = torch.randn_like(res)
    seam_outs = []
    for _ in range(2):
        ri = res.clone().requires_grad_(True)
        si = sub.clone().requires_grad_(True)
        gli = gl.clone().requires_grad_(True)
        wpi = wp.clone().requires_grad_(True)
        wprei = wpre.clone().requires_grad_(True)
        hn, yp = fused_muse_post_gated_res_pre_norm_ptx(ri, si, gli, wpi, wprei)
        torch.autograd.backward((hn, yp), (dh, dyp))
        seam_outs.append((hn.detach(), yp.detach(), ri.grad.detach(), si.grad.detach(), gli.grad.detach(), wpi.grad.detach(), wprei.grad.detach()))
    for a, b in zip(seam_outs[0], seam_outs[1], strict=True):
        if not torch.equal(a, b):
            raise RuntimeError("Muse post-gated residual PTX determinism check failed")
    return True
