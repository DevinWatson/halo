"""Hopper (sm_90a) raw CUDA C++ and inline PTX kernels for Inkling 2 and Inkling-2-Mini."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import math
import tempfile
import threading
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

try:
    from peft.tuners.lora.layer import Linear as PeftLoraLinear
except Exception:
    PeftLoraLinear = None  # type: ignore[assignment,misc]

LOG2E: float = 1.4426950408889634
LN2: float = 0.6931471805599453
HOPPER_MAX_SMEM_BYTES: int = 232448  # 228 KB (227 * 1024)

INKLING2_FWD_SMEM_BYTES: int = 93184
INKLING2_BWD_DQ_SMEM_BYTES: int = 109568
INKLING2_BWD_DKV_SMEM_BYTES: int = 109568

_MAX_RES_BLOCKS: int = 16
_MAX_RES_QUERIES: int = 8

_ext_lock = threading.Lock()
_ext_mod: Any = None

CUDA_NVCC_FLAGS: list[str] = [
    "-gencode=arch=compute_90a,code=sm_90a",
    "-O3",
    "-maxrregcount=168",
    "-Xptxas",
    "-v",
    "--expt-relaxed-constexpr",
]

INKLING2_SM90_CPP_SOURCE: str = r"""
#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> inkling2_rel_flash_fwd_cuda(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor bias,
    torch::Tensor sinks_3d,
    torch::Tensor first_i32,
    torch::Tensor valid_kv_i32,
    bool has_pad_mask,
    double sm_scale_log2
);

std::vector<torch::Tensor> inkling2_rel_flash_bwd_cuda(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor bias,
    torch::Tensor sinks_3d,
    torch::Tensor first_i32,
    torch::Tensor valid_kv_i32,
    torch::Tensor out_bshd,
    torch::Tensor lse_tot_2,
    torch::Tensor dout_bshd,
    bool has_pad_mask,
    bool has_window,
    int64_t window_span,
    bool need_dbias,
    bool no_restart_full_doc,
    double sm_scale,
    double sm_scale_log2
);

torch::Tensor inkling2_sconv_fwd_cuda(
    torch::Tensor x,
    torch::Tensor w_dk,
    torch::Tensor bias,
    torch::Tensor pos_ids,
    bool has_bias,
    bool has_pos,
    double inv_scale
);

std::vector<torch::Tensor> inkling2_sconv_bwd_cuda(
    torch::Tensor dy,
    torch::Tensor x,
    torch::Tensor w_dk,
    torch::Tensor pos_ids,
    bool has_bias,
    bool has_pos,
    double inv_scale
);

std::vector<torch::Tensor> inkling2_block_attn_res_fwd_cuda(
    torch::Tensor block_states,
    torch::Tensor partial_states,
    torch::Tensor queries,
    torch::Tensor norm_weight,
    bool has_norm_w,
    double eps
);

std::vector<torch::Tensor> inkling2_block_attn_res_bwd_cuda(
    torch::Tensor block_states,
    torch::Tensor partial_states,
    torch::Tensor queries,
    torch::Tensor norm_weight,
    torch::Tensor dout,
    torch::Tensor rstd,
    torch::Tensor lse2,
    torch::Tensor scores,
    bool has_norm_w,
    bool need_dblock,
    bool need_dpartial,
    bool need_dq,
    bool need_dnw
);

torch::Tensor inkling2_moe_gather_permute_cuda(
    torch::Tensor tokens,
    torch::Tensor sorted_token_idx
);

torch::Tensor inkling2_moe_gather_reduce_cuda(
    torch::Tensor src,
    torch::Tensor weights,
    torch::Tensor inv_map,
    int64_t top_k,
    bool has_weight
);

std::vector<torch::Tensor> inkling2_moe_unpermute_bwd_cuda(
    torch::Tensor grad_out,
    torch::Tensor exp_out,
    torch::Tensor sorted_w,
    torch::Tensor tok_idx,
    bool need_gw
);

torch::Tensor inkling2_softcap_swiglu_fwd_cuda(
    torch::Tensor gu,
    double gate_cap,
    double up_cap
);

torch::Tensor inkling2_softcap_swiglu_bwd_cuda(
    torch::Tensor dout,
    torch::Tensor gu,
    double gate_cap,
    double up_cap
);

std::vector<torch::Tensor> inkling2_dual_rmsnorm_concat_fwd_cuda(
    torch::Tensor h,
    torch::Tensor m,
    torch::Tensor w,
    bool has_w,
    double eps,
    bool out_bf16
);

std::vector<torch::Tensor> inkling2_dual_rmsnorm_concat_bwd_cuda(
    torch::Tensor dout,
    torch::Tensor h,
    torch::Tensor m,
    torch::Tensor w,
    torch::Tensor rstd_h,
    torch::Tensor rstd_m,
    bool has_w,
    bool need_dh,
    bool need_dm,
    bool need_dw
);

torch::Tensor inkling2_message_gate_combine_fwd_cuda(
    torch::Tensor h,
    torch::Tensor m,
    torch::Tensor fg,
    torch::Tensor mg
);

std::vector<torch::Tensor> inkling2_message_gate_combine_bwd_cuda(
    torch::Tensor dout,
    torch::Tensor h,
    torch::Tensor m,
    torch::Tensor fg,
    torch::Tensor mg,
    bool need_dh,
    bool need_dm,
    bool need_dfg,
    bool need_dmg
);

torch::Tensor inkling2_dyn_sconv_fwd_cuda(
    torch::Tensor x,
    torch::Tensor static_w,
    torch::Tensor dyn_w,
    torch::Tensor pos_ids,
    int64_t num_heads,
    bool has_pos,
    double inv_scale
);

std::vector<torch::Tensor> inkling2_dyn_sconv_bwd_cuda(
    torch::Tensor dy,
    torch::Tensor x,
    torch::Tensor static_w,
    torch::Tensor dyn_w,
    torch::Tensor pos_ids,
    int64_t num_heads,
    bool has_pos,
    double inv_scale,
    bool need_dx,
    bool need_ddyn,
    bool need_dstat
);

std::vector<torch::Tensor> inkling2_router_topk128_fwd_cuda(
    torch::Tensor logits,
    torch::Tensor bias,
    bool has_bias,
    double route_scale,
    double norm_eps
);

torch::Tensor inkling2_router_topk128_bwd_cuda(
    torch::Tensor grad_w,
    torch::Tensor topk_idx,
    torch::Tensor topk_scores,
    torch::Tensor topk_weights,
    int64_t num_experts,
    double route_scale,
    double norm_eps
);

std::vector<torch::Tensor> inkling2_route_sort_fwd_cuda(
    torch::Tensor experts,
    torch::Tensor weights,
    int64_t num_local_experts,
    int64_t n_valid
);

torch::Tensor inkling2_route_sort_bwd_cuda(
    torch::Tensor grad_sorted_w,
    torch::Tensor dest,
    int64_t n_valid
);

torch::Tensor inkling2_bf16_fp32_router_linear_fwd_cuda(
    torch::Tensor x_bf16,
    torch::Tensor w_fp32
);

torch::Tensor inkling2_bf16_fp32_router_linear_bwd_dx_cuda(
    torch::Tensor dy_fp32,
    torch::Tensor w_fp32
);
"""

INKLING2_SM90_CUDA_SOURCE: str = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include <algorithm>
#include <type_traits>
#include <vector>

namespace {

static constexpr float kLog2E = 1.4426950408889634074f;
static constexpr float kLn2   = 0.6931471805599453094f;
static constexpr int kHopperMaxSmem = 232448;

#define INK2_CUDA_CHECK(expr)                                                     \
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

__device__ __forceinline__ float ptx_rsqrt(float x) {
    float out;
    asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float ptx_rsqrt_precise(float x) {
    float y = ptx_rsqrt(x);
    return y * (1.5f - 0.5f * x * y * y);
}

__device__ __forceinline__ float ptx_sigmoid(float x) {
    float xc = fminf(fmaxf(x, -88.0f), 88.0f);
    float e = ptx_ex2(-xc * kLog2E);
    return __fdividef(1.0f, 1.0f + e);
}

__device__ __forceinline__ float ptx_tanh(float x) {
    float out;
    asm volatile("tanh.approx.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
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

__device__ __forceinline__ uint64_t encode_smem_desc_128b_n128(const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    uint64_t start = static_cast<uint64_t>((addr & 0x3FFFFu) >> 4);
    uint64_t lbo   = static_cast<uint64_t>(8192u >> 4);  // 512 (stride between N=0..63 and N=64..127 8KB panels)
    uint64_t sbo   = static_cast<uint64_t>(1024u >> 4);  // 64 (8 rows x 128B along K)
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
__device__ __forceinline__ void wgmma_m64n128k16_rs(
    float d0[32],
    float d1[32],
    const uint32_t a[4],
    uint64_t desc_b
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47, "
        " %48, %49, %50, %51, %52, %53, %54, %55, "
        " %56, %57, %58, %59, %60, %61, %62, %63}, "
        "{%64, %65, %66, %67}, %68, %69, 1, 1, %70;\n"
        : "+f"(d0[0]),  "+f"(d0[1]),  "+f"(d0[2]),  "+f"(d0[3]),
          "+f"(d0[4]),  "+f"(d0[5]),  "+f"(d0[6]),  "+f"(d0[7]),
          "+f"(d0[8]),  "+f"(d0[9]),  "+f"(d0[10]), "+f"(d0[11]),
          "+f"(d0[12]), "+f"(d0[13]), "+f"(d0[14]), "+f"(d0[15]),
          "+f"(d0[16]), "+f"(d0[17]), "+f"(d0[18]), "+f"(d0[19]),
          "+f"(d0[20]), "+f"(d0[21]), "+f"(d0[22]), "+f"(d0[23]),
          "+f"(d0[24]), "+f"(d0[25]), "+f"(d0[26]), "+f"(d0[27]),
          "+f"(d0[28]), "+f"(d0[29]), "+f"(d0[30]), "+f"(d0[31]),
          "+f"(d1[0]),  "+f"(d1[1]),  "+f"(d1[2]),  "+f"(d1[3]),
          "+f"(d1[4]),  "+f"(d1[5]),  "+f"(d1[6]),  "+f"(d1[7]),
          "+f"(d1[8]),  "+f"(d1[9]),  "+f"(d1[10]), "+f"(d1[11]),
          "+f"(d1[12]), "+f"(d1[13]), "+f"(d1[14]), "+f"(d1[15]),
          "+f"(d1[16]), "+f"(d1[17]), "+f"(d1[18]), "+f"(d1[19]),
          "+f"(d1[20]), "+f"(d1[21]), "+f"(d1[22]), "+f"(d1[23]),
          "+f"(d1[24]), "+f"(d1[25]), "+f"(d1[26]), "+f"(d1[27]),
          "+f"(d1[28]), "+f"(d1[29]), "+f"(d1[30]), "+f"(d1[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "l"(desc_b), "n"(SCALE_D), "n"(TRANS_B)
    );
#endif
}

// Cooperatively async-load a 64x128 BF16 tile into two 64x64 128B-swizzled SMEM panels (16 KB total).
// 128 threads x 8 iterations = 1024 16-byte cp.async.cg.L2::128B transfers.
__device__ __forceinline__ void cp_async_tile_64x128_sw128(
    uint8_t* smem_tile_16kb,
    const __nv_bfloat16* gmem_base,
    int64_t row_stride,
    int row_start,
    int seq_len,
    int tid
) {
    int col16 = tid & 15;             // 0..15 (16 chunks of 8 bf16 = 128 bf16)
    int panel = col16 >> 3;           // 0 or 1
    int chunk = col16 & 7;            // 0..7
    int d_col = col16 << 3;           // 0, 8, ..., 120
    int r_init = tid >> 4;            // 0..7
    uint8_t* panel_ptr = smem_tile_16kb + panel * 8192;

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int r = r_init + (it << 3);   // 0..63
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

// Compute C[64,64] = A[64,128] @ B[64,128]^T where A and B are two 64x64 128B-swizzled K-major panels.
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

// Accumulate O[64,128] += P_reg[64,64] @ V_smem[64,128] via wide Hopper m64n128k16 RS wgmma (trans_b=1).
// Halves WGMMA instruction issue & operand-A reads vs 2 x m64n64k16 with zero extra registers!
template <int INIT_SCALE_D>
__device__ __forceinline__ void wgmma_gemm_64x128x64_rs_tn(
    float out0[32],
    float out1[32],
    const float p_fp32[32],
    const uint8_t* smem_v_16kb
) {
    uint64_t dv = encode_smem_desc_128b_n128(smem_v_16kb);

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
        uint64_t k_off = static_cast<uint64_t>(ks * 128); // ks * 2048 B >> 4
        if (ks == 0) {
            wgmma_m64n128k16_rs<INIT_SCALE_D, 1>(out0, out1, a_reg, dv + k_off);
        } else {
            wgmma_m64n128k16_rs<1, 1>(out0, out1, a_reg, dv + k_off);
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
// 1) Inkling2 Relative-Bias + Dynamic-Sink FlashAttention (sm_90a WGMMA)
// ============================================================================

__global__ void __launch_bounds__(128, 2)
inkling2_rel_flash_fwd_sm90_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ Bias,
    const __nv_bfloat16* __restrict__ Sink,
    const int32_t* __restrict__ First,
    const int32_t* __restrict__ ValidKV,
    __nv_bfloat16* __restrict__ Out_bshd,
    float* __restrict__ LSE_tot_2,
    int64_t s_qb, int64_t s_qh, int64_t s_qs,
    int64_t s_kb, int64_t s_kh, int64_t s_ks,
    int64_t s_vb, int64_t s_vh, int64_t s_vs,
    int64_t s_bb, int64_t s_bh, int64_t s_bs,
    int64_t s_sb, int64_t s_sh, int64_t s_ss,
    int64_t s_fb, int64_t s_vkb,
    int64_t s_ob, int64_t s_os, int64_t s_oh,
    int64_t s_lb, int64_t s_lh,
    int S, int H_Q, int GQA, int E,
    float sm_scale_log2,
    int has_pad_mask
) {
    extern __shared__ __align__(1024) uint8_t smem[];
    // SMEM layout (all 1024B-aligned, padded s_Bias[64][72] for 0-way bank conflicts):
    //   0 .. 16383:  s_Q[64,128] bf16 (16 KB)
    //  16384..49151: s_K[2][64,128] bf16 (32 KB)
    //  49152..81919: s_V[2][64,128] bf16 (32 KB)
    //  81920..91135: s_Bias[64][72] bf16 (9 KB, stride 144B -> 0-way bank conflicts!)
    //  91136..93183: meta: first_m[64], sink_m[64], valid_kv[2][64]
    uint8_t* s_Q = smem;
    uint8_t* s_K0 = smem + 16384;
    uint8_t* s_K1 = smem + 32768;
    uint8_t* s_V0 = smem + 49152;
    uint8_t* s_V1 = smem + 65536;
    __nv_bfloat16* s_Bias = reinterpret_cast<__nv_bfloat16*>(smem + 81920);
    int32_t* s_first = reinterpret_cast<int32_t*>(smem + 91136);
    float*   s_sink  = reinterpret_cast<float*>(smem + 91392);
    int32_t* s_vkv0  = reinterpret_cast<int32_t*>(smem + 91648);
    int32_t* s_vkv1  = reinterpret_cast<int32_t*>(smem + 91904);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int grp_id = lane_id >> 2;
    const int tid_in_grp = lane_id & 3;
    const int row0 = (warp_id << 4) + grp_id;
    const int row1 = row0 + 8;

    // Longest-first (LPT) causal Q-tile scheduling eliminates tail-wave stragglers
    const int pid_m = static_cast<int>(gridDim.x - 1) - static_cast<int>(blockIdx.x);
    const int64_t pid_bh = static_cast<int64_t>(blockIdx.y);
    const int64_t b = pid_bh / H_Q;
    const int64_t hq = pid_bh % H_Q;
    const int64_t hkv = hq / GQA;
    const int m_start = pid_m * 64;

    const __nv_bfloat16* q_head = Q + b * s_qb + hq * s_qh;
    const __nv_bfloat16* k_head = K + b * s_kb + hkv * s_kh;
    const __nv_bfloat16* v_head = V + b * s_vb + hkv * s_vh;
    const __nv_bfloat16* bias_head = Bias + b * s_bb + hq * s_bh;
    const __nv_bfloat16* sink_head = Sink + b * s_sb + hq * s_sh;
    const int32_t* first_b = First + b * s_fb;
    const int32_t* vkv_b = ValidKV + b * s_vkb;

    // Load Q into 128B-swizzled SMEM + first_m & sink_m
    cp_async_tile_64x128_sw128(s_Q, q_head, s_qs, m_start, S, tid);
    ptx_cp_async_commit();
    if (tid < 64) {
        int m = m_start + tid;
        if (m < S) {
            s_first[tid] = first_b[m];
            s_sink[tid] = __bfloat162float(sink_head[static_cast<int64_t>(m) * s_ss]);
        } else {
            s_first[tid] = S;
            s_sink[tid] = 0.0f;
        }
    }
    ptx_cp_async_wait<0>();
    __syncthreads();

    // Compute exact KV tile bounds [n_start, n_end)
    int n_min_raw = S;
    int n_first_max = 0;
    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        int fi = s_first[i];
        n_min_raw = min(n_min_raw, fi);
        if (m_start + i < S) {
            n_first_max = max(n_first_max, fi);
        }
    }
    int n_start_0 = max(0, (n_min_raw / 64) * 64);
    int n_end = min(S, m_start + 64);
    int num_n_tiles = (n_end > n_start_0) ? ((n_end - n_start_0 + 63) / 64) : 0;

    // Initialize online softmax with dynamic sink logit
    float m_i0 = s_sink[row0] * kLog2E;
    float m_i1 = s_sink[row1] * kLog2E;
    float l_i0 = 1.0f;
    float l_i1 = 1.0f;
    float o_acc0[32];
    float o_acc1[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        o_acc0[i] = 0.0f;
        o_acc1[i] = 0.0f;
    }

    int first_r0 = s_first[row0];
    int first_r1 = s_first[row1];
    int g_m0 = m_start + row0;
    int g_m1 = m_start + row1;

    // Prologue: prefetch tile 0 K & V into stage 0
    if (num_n_tiles > 0) {
        int n0 = n_start_0;
        cp_async_tile_64x128_sw128(s_K0, k_head, s_ks, n0, S, tid);
        cp_async_tile_64x128_sw128(s_V0, v_head, s_vs, n0, S, tid);
        ptx_cp_async_commit();
        if (has_pad_mask && tid < 64) {
            s_vkv0[tid] = (n0 + tid < S) ? vkv_b[n0 + tid] : 0;
        }
        ptx_cp_async_wait<0>();
        __syncthreads();
    }

    for (int nt = 0; nt < num_n_tiles; ++nt) {
        const int cur = nt & 1;
        const int n_cur = n_start_0 + nt * 64;
        uint8_t* k_cur = cur ? s_K1 : s_K0;
        uint8_t* v_cur = cur ? s_V1 : s_V0;
        int32_t* vkv_cur = cur ? s_vkv1 : s_vkv0;

        // Prefetch next KV tile asynchronously into opposite buffer
        if (nt + 1 < num_n_tiles) {
            int n_nxt = n_cur + 64;
            uint8_t* k_nxt = cur ? s_K0 : s_K1;
            uint8_t* v_nxt = cur ? s_V0 : s_V1;
            int32_t* vkv_nxt = cur ? s_vkv0 : s_vkv1;
            cp_async_tile_64x128_sw128(k_nxt, k_head, s_ks, n_nxt, S, tid);
            cp_async_tile_64x128_sw128(v_nxt, v_head, s_vs, n_nxt, S, tid);
            ptx_cp_async_commit();
            if (has_pad_mask && tid < 64) {
                vkv_nxt[tid] = (n_nxt + tid < S) ? vkv_b[n_nxt + tid] : 0;
            }
        }

        // Issue S[64,64] = Q[64,128] @ K[64,128]^T async on Hopper WGMMA Tensor Cores,
        // and overlap coalesced warp-per-row relative position_bias load into s_Bias[64][64]!
        float s_acc[32];
        wgmma_gemm_64x64x128_nt(s_acc, s_Q, k_cur);

        bool has_rel = (m_start - (n_cur + 63) < E) && (m_start + 63 >= n_cur);
        if (has_rel) {
            // 4 warps x 16 rows = 64 rows; all 32 lanes of a warp read 32 contiguous bf16 elements of one row!
            #pragma unroll 4
            for (int ri = 0; ri < 16; ++ri) {
                int r_base = warp_id + (ri << 2);
                int gm = m_start + r_base;
                int col0 = lane_id;
                int col1 = lane_id + 32;
                __nv_bfloat16 v0 = __float2bfloat16(0.0f);
                __nv_bfloat16 v1 = __float2bfloat16(0.0f);
                if (gm < S) {
                    const __nv_bfloat16* brow = bias_head + static_cast<int64_t>(gm) * s_bs;
                    int gn0 = n_cur + col0;
                    int gn1 = n_cur + col1;
                    int d0 = gm - gn0;
                    int d1 = gm - gn1;
                    if (gn0 < S && d0 >= 0 && d0 < E) v0 = brow[d0];
                    if (gn1 < S && d1 >= 0 && d1 < E) v1 = brow[d1];
                }
                s_Bias[r_base * 72 + col0] = v0;
                s_Bias[r_base * 72 + col1] = v1;
            }
        }
        wgmma_wait_group<0>();
        if (has_rel) {
            __syncthreads();
        }

        bool need_mask = has_pad_mask || (n_cur < n_first_max) || (n_cur + 64 > m_start) || (n_cur + 64 > S);

        // Scale + add relative bias + mask + row-max in registers
        float rmax0 = -INFINITY;
        float rmax1 = -INFINITY;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int col0 = (nb << 3) + (tid_in_grp << 1);
            int col1 = col0 + 1;
            int gn0 = n_cur + col0;
            int gn1 = n_cur + col1;

            float s00 = s_acc[nb * 4 + 0] * sm_scale_log2;
            float s01 = s_acc[nb * 4 + 1] * sm_scale_log2;
            float s10 = s_acc[nb * 4 + 2] * sm_scale_log2;
            float s11 = s_acc[nb * 4 + 3] * sm_scale_log2;

            if (has_rel) {
                float2 bf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_Bias + row0 * 72 + col0));
                float2 bf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_Bias + row1 * 72 + col0));
                s00 += bf0.x * kLog2E;
                s01 += bf0.y * kLog2E;
                s10 += bf1.x * kLog2E;
                s11 += bf1.y * kLog2E;
            }

            if (need_mask) {
                bool kv0 = (gn0 < S) && (!has_pad_mask || vkv_cur[col0] > 0);
                bool kv1 = (gn1 < S) && (!has_pad_mask || vkv_cur[col1] > 0);
                bool v00 = kv0 && (g_m0 < S) && (gn0 <= g_m0) && (gn0 >= first_r0);
                bool v01 = kv1 && (g_m0 < S) && (gn1 <= g_m0) && (gn1 >= first_r0);
                bool v10 = kv0 && (g_m1 < S) && (gn0 <= g_m1) && (gn0 >= first_r1);
                bool v11 = kv1 && (g_m1 < S) && (gn1 <= g_m1) && (gn1 >= first_r1);
                if (!v00) s00 = -INFINITY;
                if (!v01) s01 = -INFINITY;
                if (!v10) s10 = -INFINITY;
                if (!v11) s11 = -INFINITY;
            }

            s_acc[nb * 4 + 0] = s00;
            s_acc[nb * 4 + 1] = s01;
            s_acc[nb * 4 + 2] = s10;
            s_acc[nb * 4 + 3] = s11;

            rmax0 = fmaxf(rmax0, fmaxf(s00, s01));
            rmax1 = fmaxf(rmax1, fmaxf(s10, s11));
        }

        rmax0 = quad_max(rmax0);
        rmax1 = quad_max(rmax1);

        float m_new0 = fmaxf(m_i0, rmax0);
        float m_new1 = fmaxf(m_i1, rmax1);
        float alpha0 = ptx_ex2(m_i0 - m_new0);
        float alpha1 = ptx_ex2(m_i1 - m_new1);

        float p_sum0 = 0.0f;
        float p_sum1 = 0.0f;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            float p00 = ptx_ex2(s_acc[nb * 4 + 0] - m_new0);
            float p01 = ptx_ex2(s_acc[nb * 4 + 1] - m_new0);
            float p10 = ptx_ex2(s_acc[nb * 4 + 2] - m_new1);
            float p11 = ptx_ex2(s_acc[nb * 4 + 3] - m_new1);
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

        // O[64,128] += P_reg[64,64] @ V_smem[64,128] via raw Hopper RS WGMMA
        wgmma_gemm_64x128x64_rs_tn<1>(o_acc0, o_acc1, s_acc, v_cur);
        wgmma_wait_group<0>();

        if (nt + 1 < num_n_tiles) {
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Epilogue: finalize O and LSE_tot_2, write BSHD output
    float inv_l0 = __fdividef(1.0f, l_i0);
    float inv_l1 = __fdividef(1.0f, l_i1);

    if (tid_in_grp == 0) {
        float* lse_head = LSE_tot_2 + b * s_lb + hq * s_lh;
        if (g_m0 < S) lse_head[g_m0] = m_i0 + __logf(l_i0) * kLog2E;
        if (g_m1 < S) lse_head[g_m1] = m_i1 + __logf(l_i1) * kLog2E;
    }

    // Stage finalized BF16 output through recycled s_K0+s_K1 (32 KB) with stride 136 (0-way bank conflicts!)
    __syncthreads();
    __nv_bfloat16* s_Out = reinterpret_cast<__nv_bfloat16*>(s_K0);
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        int c0 = (nb << 3) + (tid_in_grp << 1);
        *reinterpret_cast<__nv_bfloat162*>(s_Out + row0 * 136 + c0) =
            __floats2bfloat162_rn(o_acc0[nb * 4 + 0] * inv_l0, o_acc0[nb * 4 + 1] * inv_l0);
        *reinterpret_cast<__nv_bfloat162*>(s_Out + row1 * 136 + c0) =
            __floats2bfloat162_rn(o_acc0[nb * 4 + 2] * inv_l1, o_acc0[nb * 4 + 3] * inv_l1);
        *reinterpret_cast<__nv_bfloat162*>(s_Out + row0 * 136 + 64 + c0) =
            __floats2bfloat162_rn(o_acc1[nb * 4 + 0] * inv_l0, o_acc1[nb * 4 + 1] * inv_l0);
        *reinterpret_cast<__nv_bfloat162*>(s_Out + row1 * 136 + 64 + c0) =
            __floats2bfloat162_rn(o_acc1[nb * 4 + 2] * inv_l1, o_acc1[nb * 4 + 3] * inv_l1);
    }
    __syncthreads();

    // 128 threads x 8 uint4 = 64 rows x 128 bf16 (128-bit coalesced stores, 136*2=272B is 16B-aligned!)
    int col16 = tid & 15;
    int r_init = tid >> 4;
    __nv_bfloat16* out_base = Out_bshd + b * s_ob + hq * s_oh;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int r = r_init + (it << 3);
        int gm = m_start + r;
        if (gm < S) {
            uint4 val = reinterpret_cast<const uint4*>(s_Out + r * 136)[col16];
            reinterpret_cast<uint4*>(out_base + static_cast<int64_t>(gm) * s_os)[col16] = val;
        }
    }
}

// Fused delta = sum(O * dO) + dSink = -exp2(sink * LOG2E - lse_tot_2) * delta (uint4 128-bit loads)
__global__ void __launch_bounds__(128, 4)
inkling2_rel_bwd_prep_dsink_sm90_kernel(
    const __nv_bfloat16* __restrict__ Out_bshd,
    const __nv_bfloat16* __restrict__ dOut_bshd,
    const __nv_bfloat16* __restrict__ Sink,
    const float* __restrict__ LSE_tot_2,
    float* __restrict__ Delta,
    __nv_bfloat16* __restrict__ dSink,
    int64_t s_ob, int64_t s_os, int64_t s_oh,
    int64_t s_dob, int64_t s_dos, int64_t s_doh,
    int64_t s_sb, int64_t s_sh, int64_t s_ss,
    int64_t s_lb, int64_t s_lh,
    int64_t s_dsb, int64_t s_dsh, int64_t s_dss,
    int S, int H_Q
) {
    // 128 threads = 4 warps; each warp processes 16 rows (1 thread = 4 elems? Better: 16 threads/row -> 8 bf16 = 1 uint4/thread -> 8 rows/CTA? Or 16 rows/CTA with 8 threads/row -> 2 uint4/thread!)
    // Use 16 threads per row (1 uint4 = 8 bf16 per thread, 16 * 8 = 128) -> 8 rows per CTA, 0 shared memory!
    const int tid = threadIdx.x;
    const int local_row = tid >> 4;   // 0..7
    const int col16 = tid & 15;       // 0..15 (16 x 8 = 128 bf16)
    const int m = blockIdx.x * 8 + local_row;
    if (m >= S) return;

    const int64_t pid_bh = static_cast<int64_t>(blockIdx.y);
    const int64_t b = pid_bh / H_Q;
    const int64_t hq = pid_bh % H_Q;

    const uint4 o_u4 = reinterpret_cast<const uint4*>(
        Out_bshd + b * s_ob + static_cast<int64_t>(m) * s_os + hq * s_oh)[col16];
    const uint4 do_u4 = reinterpret_cast<const uint4*>(
        dOut_bshd + b * s_dob + static_cast<int64_t>(m) * s_dos + hq * s_doh)[col16];

    const __nv_bfloat162* o2 = reinterpret_cast<const __nv_bfloat162*>(&o_u4);
    const __nv_bfloat162* do2 = reinterpret_cast<const __nv_bfloat162*>(&do_u4);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 of = __bfloat1622float2(o2[i]);
        float2 dof = __bfloat1622float2(do2[i]);
        acc += of.x * dof.x + of.y * dof.y;
    }
    // Reduce across 16 threads sharing the same row (exact half-warp mask for odd S)
    const unsigned half_mask = (local_row & 1) ? 0xffff0000u : 0x0000ffffu;
    acc += __shfl_xor_sync(half_mask, acc, 1);
    acc += __shfl_xor_sync(half_mask, acc, 2);
    acc += __shfl_xor_sync(half_mask, acc, 4);
    acc += __shfl_xor_sync(half_mask, acc, 8);

    if (col16 == 0) {
        Delta[b * s_lb + hq * s_lh + m] = acc;
        float sink_v = __bfloat162float(Sink[b * s_sb + hq * s_sh + static_cast<int64_t>(m) * s_ss]);
        float lse2_v = LSE_tot_2[b * s_lb + hq * s_lh + m];
        float p_sink = ptx_ex2(sink_v * kLog2E - lse2_v);
        dSink[b * s_dsb + hq * s_dsh + static_cast<int64_t>(m) * s_dss] = __float2bfloat16(-p_sink * acc);
    }
}

// Backward dQ & dBias kernel (0 atomics, 0 spills, 2 CTAs/SM via 107 KB SMEM, raw Hopper WGMMA + 2-stage cp.async)
__global__ void __launch_bounds__(128, 2)
inkling2_rel_bwd_dq_dbias_sm90_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ Bias,
    const __nv_bfloat16* __restrict__ dOut_bshd,
    const int32_t* __restrict__ First,
    const int32_t* __restrict__ ValidKV,
    const float* __restrict__ LSE_tot_2,
    const float* __restrict__ Delta,
    __nv_bfloat16* __restrict__ dQ,
    __nv_bfloat16* __restrict__ dBias,
    int64_t s_qb, int64_t s_qh, int64_t s_qs,
    int64_t s_kb, int64_t s_kh, int64_t s_ks,
    int64_t s_vb, int64_t s_vh, int64_t s_vs,
    int64_t s_bb, int64_t s_bh, int64_t s_bs,
    int64_t s_dob, int64_t s_dos, int64_t s_doh,
    int64_t s_fb, int64_t s_vkb,
    int64_t s_lb, int64_t s_lh,
    int64_t s_dqb, int64_t s_dqh, int64_t s_dqs,
    int64_t s_dbb, int64_t s_dbh, int64_t s_dbs,
    int S, int H_Q, int GQA, int E,
    float sm_scale, float sm_scale_log2,
    int has_pad_mask, int need_dbias
) {
    extern __shared__ __align__(1024) uint8_t smem[];
    // SMEM layout (109,568 B = 107 KB <= 113 KB -> 2 CTAs/SM on H100! P stays in registers!):
    //   0..16383:     s_Q[64,128] bf16 (16 KB)
    //  16384..32767:  s_dO[64,128] bf16 (16 KB)
    //  32768..65535:  s_K[2][64,128] bf16 (32 KB)
    //  65536..98303:  s_V[2][64,128] bf16 (32 KB)
    //  98304..107519: s_Bias[64][72] bf16 (9 KB, stride 144B -> 0-way bank conflicts!)
    // 107520..109567: meta: first[64], lse2[64], delta[64], vkv0[64], vkv1[64]
    uint8_t* s_Q = smem;
    uint8_t* s_dO = smem + 16384;
    uint8_t* s_K0 = smem + 32768;
    uint8_t* s_K1 = smem + 49152;
    uint8_t* s_V0 = smem + 65536;
    uint8_t* s_V1 = smem + 81920;
    __nv_bfloat16* s_Bias = reinterpret_cast<__nv_bfloat16*>(smem + 98304);
    int32_t* s_first = reinterpret_cast<int32_t*>(smem + 107520);
    float*   s_lse2  = reinterpret_cast<float*>(smem + 107776);
    float*   s_delta = reinterpret_cast<float*>(smem + 108032);
    int32_t* s_vkv0  = reinterpret_cast<int32_t*>(smem + 108288);
    int32_t* s_vkv1  = reinterpret_cast<int32_t*>(smem + 108544);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int grp_id = lane_id >> 2;
    const int tid_in_grp = lane_id & 3;
    const int row0 = (warp_id << 4) + grp_id;
    const int row1 = row0 + 8;

    // Longest-first (LPT) causal Q-tile scheduling eliminates tail-wave stragglers
    const int pid_m = static_cast<int>(gridDim.x - 1) - static_cast<int>(blockIdx.x);
    const int64_t pid_bh = static_cast<int64_t>(blockIdx.y);
    const int64_t b = pid_bh / H_Q;
    const int64_t hq = pid_bh % H_Q;
    const int64_t hkv = hq / GQA;
    const int m_start = pid_m * 64;

    const __nv_bfloat16* q_head = Q + b * s_qb + hq * s_qh;
    const __nv_bfloat16* do_head = dOut_bshd + b * s_dob + hq * s_doh;
    const __nv_bfloat16* k_head = K + b * s_kb + hkv * s_kh;
    const __nv_bfloat16* v_head = V + b * s_vb + hkv * s_vh;
    const __nv_bfloat16* bias_head = Bias + b * s_bb + hq * s_bh;
    __nv_bfloat16* dbias_head = dBias + b * s_dbb + hq * s_dbh;
    const int32_t* first_b = First + b * s_fb;
    const int32_t* vkv_b = ValidKV + b * s_vkb;
    const float* lse_head = LSE_tot_2 + b * s_lb + hq * s_lh;
    const float* delta_head = Delta + b * s_lb + hq * s_lh;

    cp_async_tile_64x128_sw128(s_Q, q_head, s_qs, m_start, S, tid);
    cp_async_tile_64x128_sw128(s_dO, do_head, s_dos, m_start, S, tid);
    ptx_cp_async_commit();
    if (tid < 64) {
        int m = m_start + tid;
        if (m < S) {
            s_first[tid] = first_b[m];
            s_lse2[tid] = lse_head[m];
            s_delta[tid] = delta_head[m];
        } else {
            s_first[tid] = S;
            s_lse2[tid] = 0.0f;
            s_delta[tid] = 0.0f;
        }
    }
    ptx_cp_async_wait<0>();
    __syncthreads();

    int n_min_raw = S;
    int n_first_max = 0;
    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        int fi = s_first[i];
        n_min_raw = min(n_min_raw, fi);
        if (m_start + i < S) {
            n_first_max = max(n_first_max, fi);
        }
    }
    int n_start_0 = max(0, (n_min_raw / 64) * 64);
    int n_end = min(S, m_start + 64);
    int num_n_tiles = (n_end > n_start_0) ? ((n_end - n_start_0 + 63) / 64) : 0;

    float dq0[32];
    float dq1[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        dq0[i] = 0.0f;
        dq1[i] = 0.0f;
    }

    int first_r0 = s_first[row0];
    int first_r1 = s_first[row1];
    float lse_r0 = s_lse2[row0];
    float lse_r1 = s_lse2[row1];
    float del_r0 = s_delta[row0];
    float del_r1 = s_delta[row1];
    int g_m0 = m_start + row0;
    int g_m1 = m_start + row1;

    if (num_n_tiles > 0) {
        cp_async_tile_64x128_sw128(s_K0, k_head, s_ks, n_start_0, S, tid);
        cp_async_tile_64x128_sw128(s_V0, v_head, s_vs, n_start_0, S, tid);
        ptx_cp_async_commit();
        if (has_pad_mask && tid < 64) {
            s_vkv0[tid] = (n_start_0 + tid < S) ? vkv_b[n_start_0 + tid] : 0;
        }
        ptx_cp_async_wait<0>();
        __syncthreads();
    }

    for (int nt = 0; nt < num_n_tiles; ++nt) {
        const int cur = nt & 1;
        const int n_cur = n_start_0 + nt * 64;
        uint8_t* k_cur = cur ? s_K1 : s_K0;
        uint8_t* v_cur = cur ? s_V1 : s_V0;
        int32_t* vkv_cur = cur ? s_vkv1 : s_vkv0;

        if (nt + 1 < num_n_tiles) {
            int n_nxt = n_cur + 64;
            uint8_t* k_nxt = cur ? s_K0 : s_K1;
            uint8_t* v_nxt = cur ? s_V0 : s_V1;
            int32_t* vkv_nxt = cur ? s_vkv0 : s_vkv1;
            cp_async_tile_64x128_sw128(k_nxt, k_head, s_ks, n_nxt, S, tid);
            cp_async_tile_64x128_sw128(v_nxt, v_head, s_vs, n_nxt, S, tid);
            ptx_cp_async_commit();
            if (has_pad_mask && tid < 64) {
                vkv_nxt[tid] = (n_nxt + tid < S) ? vkv_b[n_nxt + tid] : 0;
            }
        }

        // 1) Issue S = Q @ K^T async on Hopper WGMMA and overlap coalesced warp-per-row Bias load!
        float p_acc[32];
        wgmma_gemm_64x64x128_nt(p_acc, s_Q, k_cur);

        bool has_rel = (m_start - (n_cur + 63) < E) && (m_start + 63 >= n_cur);
        if (has_rel) {
            #pragma unroll 4
            for (int ri = 0; ri < 16; ++ri) {
                int r_base = warp_id + (ri << 2);
                int gm = m_start + r_base;
                int col0 = lane_id;
                int col1 = lane_id + 32;
                __nv_bfloat16 v0 = __float2bfloat16(0.0f);
                __nv_bfloat16 v1 = __float2bfloat16(0.0f);
                if (gm < S) {
                    const __nv_bfloat16* brow = bias_head + static_cast<int64_t>(gm) * s_bs;
                    int gn0 = n_cur + col0;
                    int gn1 = n_cur + col1;
                    int d0 = gm - gn0;
                    int d1 = gm - gn1;
                    if (gn0 < S && d0 >= 0 && d0 < E) v0 = brow[d0];
                    if (gn1 < S && d1 >= 0 && d1 < E) v1 = brow[d1];
                }
                s_Bias[r_base * 72 + col0] = v0;
                s_Bias[r_base * 72 + col1] = v1;
            }
        }
        wgmma_wait_group<0>();
        if (has_rel) {
            __syncthreads();
        }

        bool need_mask = has_pad_mask || (n_cur < n_first_max) || (n_cur + 64 > m_start) || (n_cur + 64 > S) || (m_start + 64 > S);

        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int col0 = (nb << 3) + (tid_in_grp << 1);
            int col1 = col0 + 1;

            float s00 = p_acc[nb * 4 + 0] * sm_scale_log2;
            float s01 = p_acc[nb * 4 + 1] * sm_scale_log2;
            float s10 = p_acc[nb * 4 + 2] * sm_scale_log2;
            float s11 = p_acc[nb * 4 + 3] * sm_scale_log2;
            if (has_rel) {
                float2 bf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_Bias + row0 * 72 + col0));
                float2 bf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_Bias + row1 * 72 + col0));
                s00 += bf0.x * kLog2E;
                s01 += bf0.y * kLog2E;
                s10 += bf1.x * kLog2E;
                s11 += bf1.y * kLog2E;
            }
            if (need_mask) {
                int gn0 = n_cur + col0;
                int gn1 = n_cur + col1;
                bool kv0 = (gn0 < S) && (!has_pad_mask || vkv_cur[col0] > 0);
                bool kv1 = (gn1 < S) && (!has_pad_mask || vkv_cur[col1] > 0);
                bool v00 = kv0 && (g_m0 < S) && (gn0 <= g_m0) && (gn0 >= first_r0);
                bool v01 = kv1 && (g_m0 < S) && (gn1 <= g_m0) && (gn1 >= first_r0);
                bool v10 = kv0 && (g_m1 < S) && (gn0 <= g_m1) && (gn0 >= first_r1);
                bool v11 = kv1 && (g_m1 < S) && (gn1 <= g_m1) && (gn1 >= first_r1);
                p_acc[nb * 4 + 0] = v00 ? ptx_ex2(s00 - lse_r0) : 0.0f;
                p_acc[nb * 4 + 1] = v01 ? ptx_ex2(s01 - lse_r0) : 0.0f;
                p_acc[nb * 4 + 2] = v10 ? ptx_ex2(s10 - lse_r1) : 0.0f;
                p_acc[nb * 4 + 3] = v11 ? ptx_ex2(s11 - lse_r1) : 0.0f;
            } else {
                p_acc[nb * 4 + 0] = ptx_ex2(s00 - lse_r0);
                p_acc[nb * 4 + 1] = ptx_ex2(s01 - lse_r0);
                p_acc[nb * 4 + 2] = ptx_ex2(s10 - lse_r1);
                p_acc[nb * 4 + 3] = ptx_ex2(s11 - lse_r1);
            }
        }

        // 2) dP = dO @ V^T in registers
        float dp_acc[32];
        wgmma_gemm_64x64x128_nt(dp_acc, s_dO, v_cur);
        wgmma_wait_group<0>();

        // 3) dS = P * (dP - delta); stage dBias into free s_Bias[64][72] for coalesced WGMMA-overlapped flush
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            float ds00 = p_acc[nb * 4 + 0] * (dp_acc[nb * 4 + 0] - del_r0);
            float ds01 = p_acc[nb * 4 + 1] * (dp_acc[nb * 4 + 1] - del_r0);
            float ds10 = p_acc[nb * 4 + 2] * (dp_acc[nb * 4 + 2] - del_r1);
            float ds11 = p_acc[nb * 4 + 3] * (dp_acc[nb * 4 + 3] - del_r1);
            dp_acc[nb * 4 + 0] = ds00;
            dp_acc[nb * 4 + 1] = ds01;
            dp_acc[nb * 4 + 2] = ds10;
            dp_acc[nb * 4 + 3] = ds11;

            if (need_dbias && has_rel) {
                int col0 = (nb << 3) + (tid_in_grp << 1);
                *reinterpret_cast<__nv_bfloat162*>(s_Bias + row0 * 72 + col0) = __floats2bfloat162_rn(ds00, ds01);
                *reinterpret_cast<__nv_bfloat162*>(s_Bias + row1 * 72 + col0) = __floats2bfloat162_rn(ds10, ds11);
            }
        }
        if (need_dbias && has_rel) {
            __syncthreads();
        }

        // 4) dQ += dS @ K (wide m64n128k16 RS WGMMA), overlapping coalesced warp-per-row dBias global stores!
        wgmma_gemm_64x128x64_rs_tn<1>(dq0, dq1, dp_acc, k_cur);
        if (need_dbias && has_rel) {
            #pragma unroll 4
            for (int ri = 0; ri < 16; ++ri) {
                int r_base = warp_id + (ri << 2);
                int gm = m_start + r_base;
                if (gm < S) {
                    __nv_bfloat16* db_row = dbias_head + static_cast<int64_t>(gm) * s_dbs;
                    int col0 = lane_id;
                    int col1 = lane_id + 32;
                    int gn0 = n_cur + col0;
                    int gn1 = n_cur + col1;
                    int d0 = gm - gn0;
                    int d1 = gm - gn1;
                    if (gn0 < S && d0 >= 0 && d0 < E) db_row[d0] = s_Bias[r_base * 72 + col0];
                    if (gn1 < S && d1 >= 0 && d1 < E) db_row[d1] = s_Bias[r_base * 72 + col1];
                }
            }
        }
        wgmma_wait_group<0>();

        if (nt + 1 < num_n_tiles) {
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Write dQ * sm_scale via recycled s_K0+s_K1 (32 KB) with stride 136 (0-way bank conflicts!)
    __syncthreads();
    __nv_bfloat16* s_Out = reinterpret_cast<__nv_bfloat16*>(s_K0);
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        int c0 = (nb << 3) + (tid_in_grp << 1);
        *reinterpret_cast<__nv_bfloat162*>(s_Out + row0 * 136 + c0) =
            __floats2bfloat162_rn(dq0[nb * 4 + 0] * sm_scale, dq0[nb * 4 + 1] * sm_scale);
        *reinterpret_cast<__nv_bfloat162*>(s_Out + row1 * 136 + c0) =
            __floats2bfloat162_rn(dq0[nb * 4 + 2] * sm_scale, dq0[nb * 4 + 3] * sm_scale);
        *reinterpret_cast<__nv_bfloat162*>(s_Out + row0 * 136 + 64 + c0) =
            __floats2bfloat162_rn(dq1[nb * 4 + 0] * sm_scale, dq1[nb * 4 + 1] * sm_scale);
        *reinterpret_cast<__nv_bfloat162*>(s_Out + row1 * 136 + 64 + c0) =
            __floats2bfloat162_rn(dq1[nb * 4 + 2] * sm_scale, dq1[nb * 4 + 3] * sm_scale);
    }
    __syncthreads();

    int col16 = tid & 15;
    int r_init = tid >> 4;
    __nv_bfloat16* dq_head = dQ + b * s_dqb + hq * s_dqh;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int r = r_init + (it << 3);
        int gm = m_start + r;
        if (gm < S) {
            uint4 val = reinterpret_cast<const uint4*>(s_Out + r * 136)[col16];
            reinterpret_cast<uint4*>(dq_head + static_cast<int64_t>(gm) * s_dqs)[col16] = val;
        }
    }
}

// Backward dK & dV kernel (0 atomics, 0 spills, 2 CTAs/SM via 107 KB SMEM, both dK & dV in registers, wide m64n128k16)
__global__ void __launch_bounds__(128, 2)
inkling2_rel_bwd_dkdv_sm90_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ Bias,
    const __nv_bfloat16* __restrict__ dOut_bshd,
    const int32_t* __restrict__ First,
    const int32_t* __restrict__ ValidKV,
    const float* __restrict__ LSE_tot_2,
    const float* __restrict__ Delta,
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    int64_t s_qb, int64_t s_qh, int64_t s_qs,
    int64_t s_kb, int64_t s_kh, int64_t s_ks,
    int64_t s_vb, int64_t s_vh, int64_t s_vs,
    int64_t s_bb, int64_t s_bh, int64_t s_bs,
    int64_t s_dob, int64_t s_dos, int64_t s_doh,
    int64_t s_fb, int64_t s_vkb,
    int64_t s_lb, int64_t s_lh,
    int64_t s_dkb, int64_t s_dkh, int64_t s_dks,
    int64_t s_dvb, int64_t s_dvh, int64_t s_dvs,
    int S, int H_KV, int GQA, int E,
    int has_window, int window_span,
    float sm_scale, float sm_scale_log2,
    int has_pad_mask
) {
    extern __shared__ __align__(1024) uint8_t smem[];
    // SMEM layout (109,568 B = 107 KB <= 113 KB -> 2 CTAs/SM on H100! Both dK & dV + P in registers!):
    //   0..16383:     s_K[64,128] bf16 (16 KB)
    //  16384..32767:  s_V[64,128] bf16 (16 KB)
    //  32768..65535:  s_Q[2][64,128] bf16 (32 KB)
    //  65536..98303:  s_dO[2][64,128] bf16 (32 KB)
    //  98304..107519: s_BiasT[64][72] bf16 (9 KB, stride 144B + sw_m -> 0-way bank conflicts!)
    // 107520..109567: meta: vkv[64], first[64], lse2[64], delta[64]
    uint8_t* s_K = smem;
    uint8_t* s_V = smem + 16384;
    uint8_t* s_Q0 = smem + 32768;
    uint8_t* s_Q1 = smem + 49152;
    uint8_t* s_dO0 = smem + 65536;
    uint8_t* s_dO1 = smem + 81920;
    __nv_bfloat16* s_BiasT = reinterpret_cast<__nv_bfloat16*>(smem + 98304);
    int32_t* s_vkv = reinterpret_cast<int32_t*>(smem + 107520);
    int32_t* s_first = reinterpret_cast<int32_t*>(smem + 107776);
    float*   s_lse2 = reinterpret_cast<float*>(smem + 108032);
    float*   s_delta = reinterpret_cast<float*>(smem + 108288);

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int grp_id = lane_id >> 2;
    const int tid_in_grp = lane_id & 3;
    const int row0 = (warp_id << 4) + grp_id; // n_local row 0
    const int row1 = row0 + 8;                // n_local row 1

    const int pid_n = blockIdx.x;
    const int64_t pid_bkv = static_cast<int64_t>(blockIdx.y);
    const int64_t b = pid_bkv / H_KV;
    const int64_t hkv = pid_bkv % H_KV;
    const int n_start = pid_n * 64;

    const __nv_bfloat16* k_head = K + b * s_kb + hkv * s_kh;
    const __nv_bfloat16* v_head = V + b * s_vb + hkv * s_vh;
    const int32_t* first_b = First + b * s_fb;
    const int32_t* vkv_b = ValidKV + b * s_vkb;

    // Load resident K & V tiles
    cp_async_tile_64x128_sw128(s_K, k_head, s_ks, n_start, S, tid);
    cp_async_tile_64x128_sw128(s_V, v_head, s_vs, n_start, S, tid);
    ptx_cp_async_commit();
    if (tid < 64) {
        int gn = n_start + tid;
        s_vkv[tid] = (gn < S) ? (has_pad_mask ? (vkv_b[gn] > 0 ? 1 : 0) : 1) : 0;
    }
    ptx_cp_async_wait<0>();
    __syncthreads();

    float dv0[32];
    float dv1[32];
    float dk0[32];
    float dk1[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        dv0[i] = 0.0f;
        dv1[i] = 0.0f;
        dk0[i] = 0.0f;
        dk1[i] = 0.0f;
    }

    int m_start_lo = n_start; // causal: m >= n
    int m_end = has_window ? min(S, ((n_start + 63 + window_span) / 64 + 1) * 64) : S;
    int num_m_tiles = (m_end > m_start_lo) ? ((m_end - m_start_lo + 63) / 64) : 0;
    int total_steps = GQA * num_m_tiles;

    int g_n0 = n_start + row0;
    int g_n1 = n_start + row1;
    bool kv_ok0 = (s_vkv[row0] != 0);
    bool kv_ok1 = (s_vkv[row1] != 0);

    // Prefetch step 0 into stage 0
    if (total_steps > 0) {
        int64_t hq0 = hkv * GQA;
        cp_async_tile_64x128_sw128(s_Q0, Q + b * s_qb + hq0 * s_qh, s_qs, m_start_lo, S, tid);
        cp_async_tile_64x128_sw128(s_dO0, dOut_bshd + b * s_dob + hq0 * s_doh, s_dos, m_start_lo, S, tid);
        ptx_cp_async_commit();
        ptx_cp_async_wait<0>();
        __syncthreads();
    }

    for (int step = 0; step < total_steps; ++step) {
        const int cur = step & 1;
        const int g = step / num_m_tiles;
        const int mt = step % num_m_tiles;
        const int64_t hq = hkv * GQA + g;
        const int m_cur = m_start_lo + mt * 64;

        uint8_t* q_cur = cur ? s_Q1 : s_Q0;
        uint8_t* do_cur = cur ? s_dO1 : s_dO0;

        // Prefetch next step (g_nxt, m_nxt) into opposite stage
        if (step + 1 < total_steps) {
            int g_nxt = (step + 1) / num_m_tiles;
            int mt_nxt = (step + 1) % num_m_tiles;
            int64_t hq_nxt = hkv * GQA + g_nxt;
            int m_nxt = m_start_lo + mt_nxt * 64;
            uint8_t* q_nxt = cur ? s_Q0 : s_Q1;
            uint8_t* do_nxt = cur ? s_dO0 : s_dO1;
            cp_async_tile_64x128_sw128(q_nxt, Q + b * s_qb + hq_nxt * s_qh, s_qs, m_nxt, S, tid);
            cp_async_tile_64x128_sw128(do_nxt, dOut_bshd + b * s_dob + hq_nxt * s_doh, s_dos, m_nxt, S, tid);
            ptx_cp_async_commit();
        }

        // Load metadata for current m_cur tile
        if (tid < 64) {
            int gm = m_cur + tid;
            if (gm < S) {
                s_first[tid] = first_b[gm];
                s_lse2[tid] = LSE_tot_2[b * s_lb + hq * s_lh + gm];
                s_delta[tid] = Delta[b * s_lb + hq * s_lh + gm];
            } else {
                s_first[tid] = S;
                s_lse2[tid] = 0.0f;
                s_delta[tid] = 0.0f;
            }
        }

        __syncthreads();

        // 1) Issue S^T[n, m] = K[64,128] @ Q[64,128]^T async on Hopper WGMMA,
        // overlapping coalesced warp-per-row Bias load into padded bank-conflict-free s_BiasT[64][72]!
        float p_acc[32];
        wgmma_gemm_64x64x128_nt(p_acc, s_K, q_cur);

        bool has_rel = (m_cur - (n_start + 63) < E) && (m_cur + 63 >= n_start);
        if (has_rel) {
            const __nv_bfloat16* bias_head = Bias + b * s_bb + hq * s_bh;
            #pragma unroll 4
            for (int ri = 0; ri < 16; ++ri) {
                int m_loc = warp_id + (ri << 2);
                int gm = m_cur + m_loc;
                int n_loc0 = lane_id;
                int n_loc1 = lane_id + 32;
                __nv_bfloat16 v0 = __float2bfloat16(0.0f);
                __nv_bfloat16 v1 = __float2bfloat16(0.0f);
                if (gm < S) {
                    const __nv_bfloat16* brow = bias_head + static_cast<int64_t>(gm) * s_bs;
                    int gn0 = n_start + n_loc0;
                    int gn1 = n_start + n_loc1;
                    int d0 = gm - gn0;
                    int d1 = gm - gn1;
                    if (gn0 < S && d0 >= 0 && d0 < E) v0 = brow[d0];
                    if (gn1 < S && d1 >= 0 && d1 < E) v1 = brow[d1];
                }
                s_BiasT[n_loc0 * 72 + (m_loc ^ (((n_loc0 >> 3) & 3) << 1))] = v0;
                s_BiasT[n_loc1 * 72 + (m_loc ^ (((n_loc1 >> 3) & 3) << 1))] = v1;
            }
        }
        wgmma_wait_group<0>();
        if (has_rel) {
            __syncthreads();
        }

        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int m_c0 = (nb << 3) + (tid_in_grp << 1);
            int m_c1 = m_c0 + 1;
            int gm0 = m_cur + m_c0;
            int gm1 = m_cur + m_c1;
            int f0 = s_first[m_c0];
            int f1 = s_first[m_c1];
            float lse0 = s_lse2[m_c0];
            float lse1 = s_lse2[m_c1];

            float s00 = p_acc[nb * 4 + 0] * sm_scale_log2;
            float s01 = p_acc[nb * 4 + 1] * sm_scale_log2;
            float s10 = p_acc[nb * 4 + 2] * sm_scale_log2;
            float s11 = p_acc[nb * 4 + 3] * sm_scale_log2;
            if (has_rel) {
                int sw_m0 = m_c0 ^ (((row0 >> 3) & 3) << 1);
                int sw_m1 = m_c0 ^ (((row1 >> 3) & 3) << 1);
                float2 bf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_BiasT + row0 * 72 + sw_m0));
                float2 bf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_BiasT + row1 * 72 + sw_m1));
                s00 += bf0.x * kLog2E;
                s01 += bf0.y * kLog2E;
                s10 += bf1.x * kLog2E;
                s11 += bf1.y * kLog2E;
            }
            bool v00 = kv_ok0 && (gm0 < S) && (g_n0 <= gm0) && (g_n0 >= f0);
            bool v01 = kv_ok0 && (gm1 < S) && (g_n0 <= gm1) && (g_n0 >= f1);
            bool v10 = kv_ok1 && (gm0 < S) && (g_n1 <= gm0) && (g_n1 >= f0);
            bool v11 = kv_ok1 && (gm1 < S) && (g_n1 <= gm1) && (g_n1 >= f1);

            p_acc[nb * 4 + 0] = v00 ? ptx_ex2(s00 - lse0) : 0.0f;
            p_acc[nb * 4 + 1] = v01 ? ptx_ex2(s01 - lse1) : 0.0f;
            p_acc[nb * 4 + 2] = v10 ? ptx_ex2(s10 - lse0) : 0.0f;
            p_acc[nb * 4 + 3] = v11 ? ptx_ex2(s11 - lse1) : 0.0f;
        }

        // 2+3) Back-to-back pipelined WGMMA: dV += P^T @ dO (wide m64n128k16 RS) overlapped with dP^T = V @ dO^T (SS)!
        wgmma_gemm_64x128x64_rs_tn<1>(dv0, dv1, p_acc, do_cur);
        float dp_acc[32];
        wgmma_gemm_64x64x128_nt(dp_acc, s_V, do_cur);
        wgmma_wait_group<0>();

        // 4) dS^T = P^T * (dP^T - delta[m]) in registers
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            int m_c0 = (nb << 3) + (tid_in_grp << 1);
            int m_c1 = m_c0 + 1;
            float d0 = s_delta[m_c0];
            float d1 = s_delta[m_c1];
            p_acc[nb * 4 + 0] = p_acc[nb * 4 + 0] * (dp_acc[nb * 4 + 0] - d0);
            p_acc[nb * 4 + 1] = p_acc[nb * 4 + 1] * (dp_acc[nb * 4 + 1] - d1);
            p_acc[nb * 4 + 2] = p_acc[nb * 4 + 2] * (dp_acc[nb * 4 + 2] - d0);
            p_acc[nb * 4 + 3] = p_acc[nb * 4 + 3] * (dp_acc[nb * 4 + 3] - d1);
        }

        // 5) dK[64,128] += dS^T @ Q (wide m64n128k16 RS WGMMA directly into resident dk0/dk1 registers!)
        wgmma_gemm_64x128x64_rs_tn<1>(dk0, dk1, p_acc, q_cur);
        wgmma_wait_group<0>();

        if (step + 1 < total_steps) {
            ptx_cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Epilogue: store dK * sm_scale and dV via 128-bit STG.E.128 (both stride 136 -> 0-way bank conflicts!)
    __syncthreads();
    __nv_bfloat16* s_OutK = reinterpret_cast<__nv_bfloat16*>(s_Q0);  // s_Q0+s_Q1 = 32 KB >= 17,408 B
    __nv_bfloat16* s_OutV = reinterpret_cast<__nv_bfloat16*>(s_dO0); // s_dO0+s_dO1 = 32 KB >= 17,408 B
    #pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
        int c0 = (nb << 3) + (tid_in_grp << 1);
        *reinterpret_cast<__nv_bfloat162*>(s_OutK + row0 * 136 + c0) =
            __floats2bfloat162_rn(dk0[nb * 4 + 0] * sm_scale, dk0[nb * 4 + 1] * sm_scale);
        *reinterpret_cast<__nv_bfloat162*>(s_OutK + row1 * 136 + c0) =
            __floats2bfloat162_rn(dk0[nb * 4 + 2] * sm_scale, dk0[nb * 4 + 3] * sm_scale);
        *reinterpret_cast<__nv_bfloat162*>(s_OutK + row0 * 136 + 64 + c0) =
            __floats2bfloat162_rn(dk1[nb * 4 + 0] * sm_scale, dk1[nb * 4 + 1] * sm_scale);
        *reinterpret_cast<__nv_bfloat162*>(s_OutK + row1 * 136 + 64 + c0) =
            __floats2bfloat162_rn(dk1[nb * 4 + 2] * sm_scale, dk1[nb * 4 + 3] * sm_scale);

        *reinterpret_cast<__nv_bfloat162*>(s_OutV + row0 * 136 + c0) =
            __floats2bfloat162_rn(dv0[nb * 4 + 0], dv0[nb * 4 + 1]);
        *reinterpret_cast<__nv_bfloat162*>(s_OutV + row1 * 136 + c0) =
            __floats2bfloat162_rn(dv0[nb * 4 + 2], dv0[nb * 4 + 3]);
        *reinterpret_cast<__nv_bfloat162*>(s_OutV + row0 * 136 + 64 + c0) =
            __floats2bfloat162_rn(dv1[nb * 4 + 0], dv1[nb * 4 + 1]);
        *reinterpret_cast<__nv_bfloat162*>(s_OutV + row1 * 136 + 64 + c0) =
            __floats2bfloat162_rn(dv1[nb * 4 + 2], dv1[nb * 4 + 3]);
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
            uint4 vk = reinterpret_cast<const uint4*>(s_OutK + r * 136)[col16];
            uint4 vv = reinterpret_cast<const uint4*>(s_OutV + r * 136)[col16];
            reinterpret_cast<uint4*>(dk_head + static_cast<int64_t>(gn) * s_dks)[col16] = vk;
            reinterpret_cast<uint4*>(dv_head + static_cast<int64_t>(gn) * s_dvs)[col16] = vv;
        }
    }
}

// ============================================================================
// 2) Raw PTX Shift-Register ShortConv (k=1..4) Fwd + 1-Pass Atomic-Free Bwd
//    (uint4 128-bit LDG.E.128 / STG.E.128 on BF16, exact scalar tail fallback)
// ============================================================================

template <int K, int HAS_BIAS, int HAS_POS>
__global__ void __launch_bounds__(128, 4)
inkling2_sconv_bf16_fwd_vec8_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ B,
    const int64_t* __restrict__ Pos,
    __nv_bfloat16* __restrict__ Out,
    int64_t stride_xb, int64_t stride_xl, int64_t stride_pb,
    int L, int D, int num_t_tiles, float inv_scale
) {
    // Each thread owns 8 contiguous channels (1 uint4 = 16 bytes = LDG.E.128 / STG.E.128!)
    constexpr int TILE_T = 64;
    const int d8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int d_base = d8 << 3;
    if (d_base >= D) return;

    const int64_t pid_bt = static_cast<int64_t>(blockIdx.y);
    const int64_t b = pid_bt / num_t_tiles;
    const int t_start = static_cast<int>(pid_bt % num_t_tiles) * TILE_T;

    float w0[8], w1[8], w2[8], w3[8], bias[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const __nv_bfloat16* wr = W + static_cast<int64_t>(d_base + i) * K;
        w0[i] = (K >= 1) ? __bfloat162float(wr[K - 1]) : 0.0f;
        w1[i] = (K >= 2) ? __bfloat162float(wr[K - 2]) : 0.0f;
        w2[i] = (K >= 3) ? __bfloat162float(wr[K - 3]) : 0.0f;
        w3[i] = (K >= 4) ? __bfloat162float(wr[K - 4]) : 0.0f;
        bias[i] = HAS_BIAS ? __bfloat162float(B[d_base + i]) : 0.0f;
    }

    const __nv_bfloat16* x_base = X + b * stride_xb + d_base;
    __nv_bfloat16* o_base = Out + b * stride_xb + d_base;
    const int64_t* p_base = Pos + b * stride_pb;

    auto load8 = [&](int t, float dst[8]) {
        if (t >= 0 && t < L) {
            uint4 u = *reinterpret_cast<const uint4*>(x_base + static_cast<int64_t>(t) * stride_xl);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&u);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(v2[i]);
                dst[2 * i + 0] = f.x;
                dst[2 * i + 1] = f.y;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = 0.0f;
        }
    };

    float xm3[8], xm2[8], xm1[8], x0[8];
    if constexpr (K >= 4) load8(t_start - 3, xm3);
    if constexpr (K >= 3) load8(t_start - 2, xm2);
    if constexpr (K >= 2) load8(t_start - 1, xm1);

    for (int dt = 0; dt < TILE_T; ++dt) {
        int t = t_start + dt;
        if (t >= L) break;
        load8(t, x0);
        int pos = HAS_POS ? static_cast<int>(p_base[t]) : t;

        uint4 out_u;
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float a0 = x0[2 * i + 0] + bias[2 * i + 0];
            float a1 = x0[2 * i + 1] + bias[2 * i + 1];
            if constexpr (K >= 1) {
                a0 += w0[2 * i + 0] * x0[2 * i + 0];
                a1 += w0[2 * i + 1] * x0[2 * i + 1];
            }
            if constexpr (K >= 2) {
                if (t >= 1 && pos >= 1) {
                    a0 += w1[2 * i + 0] * xm1[2 * i + 0];
                    a1 += w1[2 * i + 1] * xm1[2 * i + 1];
                }
            }
            if constexpr (K >= 3) {
                if (t >= 2 && pos >= 2) {
                    a0 += w2[2 * i + 0] * xm2[2 * i + 0];
                    a1 += w2[2 * i + 1] * xm2[2 * i + 1];
                }
            }
            if constexpr (K >= 4) {
                if (t >= 3 && pos >= 3) {
                    a0 += w3[2 * i + 0] * xm3[2 * i + 0];
                    a1 += w3[2 * i + 1] * xm3[2 * i + 1];
                }
            }
            o2[i] = __floats2bfloat162_rn(a0 * inv_scale, a1 * inv_scale);
        }
        *reinterpret_cast<uint4*>(o_base + static_cast<int64_t>(t) * stride_xl) = out_u;

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if constexpr (K >= 4) xm3[i] = xm2[i];
            if constexpr (K >= 3) xm2[i] = xm1[i];
            if constexpr (K >= 2) xm1[i] = x0[i];
        }
    }
}

// Single-pass atomic-free backward for ShortConv (k=1..4) computing dX, dW_part, dB_part simultaneously
template <int K, int HAS_BIAS, int HAS_POS>
__global__ void __launch_bounds__(128, 2)
inkling2_sconv_bf16_bwd_vec8_kernel(
    const __nv_bfloat16* __restrict__ dY,
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const int64_t* __restrict__ Pos,
    __nv_bfloat16* __restrict__ dX,
    float* __restrict__ dW_part,
    float* __restrict__ dB_part,
    int64_t stride_xb, int64_t stride_xl, int64_t stride_pb,
    int L, int D, int num_t_tiles, float inv_scale
) {
    constexpr int TILE_T = 64;
    const int d8 = blockIdx.x * blockDim.x + threadIdx.x;
    const int d_base = d8 << 3;
    if (d_base >= D) return;

    const int64_t pid_bt = static_cast<int64_t>(blockIdx.y);
    const int64_t b = pid_bt / num_t_tiles;
    const int t_start = static_cast<int>(pid_bt % num_t_tiles) * TILE_T;

    float w0[8], w1[8], w2[8], w3[8];
    float dw0[8], dw1[8], dw2[8], dw3[8], db[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const __nv_bfloat16* wr = W + static_cast<int64_t>(d_base + i) * K;
        w0[i] = (K >= 1) ? __bfloat162float(wr[K - 1]) : 0.0f;
        w1[i] = (K >= 2) ? __bfloat162float(wr[K - 2]) : 0.0f;
        w2[i] = (K >= 3) ? __bfloat162float(wr[K - 3]) : 0.0f;
        w3[i] = (K >= 4) ? __bfloat162float(wr[K - 4]) : 0.0f;
        dw0[i] = dw1[i] = dw2[i] = dw3[i] = db[i] = 0.0f;
    }

    const __nv_bfloat16* x_base = X + b * stride_xb + d_base;
    const __nv_bfloat16* dy_base = dY + b * stride_xb + d_base;
    __nv_bfloat16* dx_base = dX + b * stride_xb + d_base;
    const int64_t* p_base = Pos + b * stride_pb;

    auto load8_scaled = [&](const __nv_bfloat16* ptr, int t, float sc, float dst[8]) {
        if (t >= 0 && t < L) {
            uint4 u = *reinterpret_cast<const uint4*>(ptr + static_cast<int64_t>(t) * stride_xl);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&u);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(v2[i]);
                dst[2 * i + 0] = f.x * sc;
                dst[2 * i + 1] = f.y * sc;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = 0.0f;
        }
    };

    float xm3[8], xm2[8], xm1[8], x0[8];
    float g0[8], g1[8], g2[8], g3[8];
    if constexpr (K >= 4) load8_scaled(x_base, t_start - 3, 1.0f, xm3);
    if constexpr (K >= 3) load8_scaled(x_base, t_start - 2, 1.0f, xm2);
    if constexpr (K >= 2) load8_scaled(x_base, t_start - 1, 1.0f, xm1);

    load8_scaled(dy_base, t_start, inv_scale, g0);
    if constexpr (K >= 2) load8_scaled(dy_base, t_start + 1, inv_scale, g1);
    if constexpr (K >= 3) load8_scaled(dy_base, t_start + 2, inv_scale, g2);

    int pos0 = (t_start < L) ? (HAS_POS ? static_cast<int>(p_base[t_start]) : t_start) : 0;
    int pos1 = (K >= 2 && t_start + 1 < L) ? (HAS_POS ? static_cast<int>(p_base[t_start + 1]) : (t_start + 1)) : 0;
    int pos2 = (K >= 3 && t_start + 2 < L) ? (HAS_POS ? static_cast<int>(p_base[t_start + 2]) : (t_start + 2)) : 0;

    for (int dt = 0; dt < TILE_T; ++dt) {
        int t = t_start + dt;
        if (t >= L) break;
        load8_scaled(x_base, t, 1.0f, x0);
        int pos3 = 0;
        if constexpr (K >= 4) {
            load8_scaled(dy_base, t + 3, inv_scale, g3);
            pos3 = (t + 3 < L) ? (HAS_POS ? static_cast<int>(p_base[t + 3]) : (t + 3)) : 0;
        }

        uint4 dx_u;
        __nv_bfloat162* dx2 = reinterpret_cast<__nv_bfloat162*>(&dx_u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float dxf[2];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int c = 2 * i + j;
                if constexpr (HAS_BIAS) db[c] += g0[c];
                if constexpr (K >= 1) dw0[c] += g0[c] * x0[c];
                if constexpr (K >= 2) { if (t >= 1 && pos0 >= 1) dw1[c] += g0[c] * xm1[c]; }
                if constexpr (K >= 3) { if (t >= 2 && pos0 >= 2) dw2[c] += g0[c] * xm2[c]; }
                if constexpr (K >= 4) { if (t >= 3 && pos0 >= 3) dw3[c] += g0[c] * xm3[c]; }

                float v = g0[c];
                if constexpr (K >= 1) v += w0[c] * g0[c];
                if constexpr (K >= 2) { if (t + 1 < L && pos1 >= 1) v += w1[c] * g1[c]; }
                if constexpr (K >= 3) { if (t + 2 < L && pos2 >= 2) v += w2[c] * g2[c]; }
                if constexpr (K >= 4) { if (t + 3 < L && pos3 >= 3) v += w3[c] * g3[c]; }
                dxf[j] = v;
            }
            dx2[i] = __floats2bfloat162_rn(dxf[0], dxf[1]);
        }
        *reinterpret_cast<uint4*>(dx_base + static_cast<int64_t>(t) * stride_xl) = dx_u;

        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if constexpr (K >= 4) xm3[c] = xm2[c];
            if constexpr (K >= 3) xm2[c] = xm1[c];
            if constexpr (K >= 2) xm1[c] = x0[c];
        }
        if constexpr (K == 4) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) { g0[c] = g1[c]; g1[c] = g2[c]; g2[c] = g3[c]; }
            pos0 = pos1; pos1 = pos2; pos2 = pos3;
        } else if constexpr (K == 3) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) { g0[c] = g1[c]; g1[c] = g2[c]; }
            load8_scaled(dy_base, t + 3, inv_scale, g2);
            pos0 = pos1; pos1 = pos2;
            pos2 = (t + 3 < L) ? (HAS_POS ? static_cast<int>(p_base[t + 3]) : (t + 3)) : 0;
        } else if constexpr (K == 2) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) { g0[c] = g1[c]; }
            load8_scaled(dy_base, t + 2, inv_scale, g1);
            pos0 = pos1;
            pos1 = (t + 2 < L) ? (HAS_POS ? static_cast<int>(p_base[t + 2]) : (t + 2)) : 0;
        } else {
            load8_scaled(dy_base, t + 1, inv_scale, g0);
            pos0 = (t + 1 < L) ? (HAS_POS ? static_cast<int>(p_base[t + 1]) : (t + 1)) : 0;
        }
    }

    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        float* dwp = dW_part + (pid_bt * D + d_base + c) * K;
        if constexpr (K >= 1) dwp[K - 1] = dw0[c];
        if constexpr (K >= 2) dwp[K - 2] = dw1[c];
        if constexpr (K >= 3) dwp[K - 3] = dw2[c];
        if constexpr (K >= 4) dwp[K - 4] = dw3[c];
        if constexpr (HAS_BIAS) dB_part[pid_bt * D + d_base + c] = db[c];
    }
}

// ============================================================================
// 3) Raw PTX Single-Pass Online-ex2 BlockAttnResidual (uint4 128-bit, 0 spills)
// ============================================================================

template <typename T>
__device__ __forceinline__ float to_f32(T v) { return static_cast<float>(v); }
template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <>
__device__ __forceinline__ float to_f32<__half>(__half v) { return __half2float(v); }

template <typename T>
__device__ __forceinline__ T from_f32(float v) { return static_cast<T>(v); }
template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) { return __float2bfloat16(v); }
template <>
__device__ __forceinline__ __half from_f32<__half>(float v) { return __float2half(v); }

template <typename T>
__device__ __forceinline__ void load8_as_f32(const T* __restrict__ ptr, int d8, float out[8]) {
    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        uint4 u = reinterpret_cast<const uint4*>(ptr)[d8];
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(v2[i]);
            out[i * 2 + 0] = f.x;
            out[i * 2 + 1] = f.y;
        }
    } else {
        float4 a = reinterpret_cast<const float4*>(ptr)[d8 * 2 + 0];
        float4 b = reinterpret_cast<const float4*>(ptr)[d8 * 2 + 1];
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
        out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    }
}

template <typename T>
__device__ __forceinline__ void store8_from_f32(T* __restrict__ ptr, int d8, const float in[8]) {
    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        uint4 u;
        __nv_bfloat162* v2 = reinterpret_cast<__nv_bfloat162*>(&u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v2[i] = __floats2bfloat162_rn(in[i * 2 + 0], in[i * 2 + 1]);
        }
        reinterpret_cast<uint4*>(ptr)[d8] = u;
    } else {
        reinterpret_cast<float4*>(ptr)[d8 * 2 + 0] = make_float4(in[0], in[1], in[2], in[3]);
        reinterpret_cast<float4*>(ptr)[d8 * 2 + 1] = make_float4(in[4], in[5], in[6], in[7]);
    }
}

template <int NV>
__device__ __forceinline__ void block_reduce_sum_multi(
    float vals[NV],
    float s_red[NV][8],
    int warp_id,
    int lane_id
) {
    #pragma unroll
    for (int k = 0; k < NV; ++k) {
        float v = warp_sum(vals[k]);
        if (lane_id == 0) s_red[k][warp_id] = v;
    }
    __syncthreads();
    if (warp_id == 0) {
        #pragma unroll
        for (int k = 0; k < NV; ++k) {
            float t = (lane_id < 8) ? s_red[k][lane_id] : 0.0f;
            t = warp_sum(t);
            if (lane_id == 0) s_red[k][0] = t;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < NV; ++k) {
        vals[k] = s_red[k][0];
    }
}

// Fast 128-bit vectorized register-Q BlockAttnResidual forward (Q=1,2,4, 0 spills, ~2 KB SMEM -> high occupancy!)
template <typename BS_T, typename PS_T, int Q_STATIC>
__global__ void __launch_bounds__(256, 2)
inkling2_block_attn_res_fwd_q_sm90_kernel(
    const BS_T* __restrict__ BlockStates,
    const PS_T* __restrict__ PartialStates,
    const float* __restrict__ Queries,
    const float* __restrict__ NormW,
    float* __restrict__ Rstd,
    float* __restrict__ LSE2,
    float* __restrict__ Scores,
    float* __restrict__ Out,
    int64_t M, int N_FIN, int N_TOTAL, int D,
    int64_t stride_bm, int64_t stride_bn, int64_t stride_pm,
    float eps, float scale, int has_norm_w
) {
    __shared__ float s_red[2][Q_STATIC + 1][8];
    __shared__ float s_rstd[16];
    __shared__ float s_scores[16][Q_STATIC];
    __shared__ float s_w[16][Q_STATIC];
    __shared__ float s_m_max2[Q_STATIC];
    __shared__ float s_l_sum[Q_STATIC];

    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int n_vec8 = D >> 3;

    if (tid < Q_STATIC) {
        s_m_max2[tid] = -INFINITY;
        s_l_sum[tid] = 0.0f;
    }
    __syncthreads();

    const PS_T* p_row = PartialStates + m * stride_pm;
    const BS_T* b_base = BlockStates + m * stride_bm;

    // Pass 1: 128-bit load8 + register-resident dots + 1 fused reduction per block b
    for (int b = 0; b < N_TOTAL; ++b) {
        bool is_partial = (b == N_FIN);
        const BS_T* b_row = is_partial ? nullptr : (b_base + static_cast<int64_t>(b) * stride_bn);

        float red_vals[Q_STATIC + 1];
        #pragma unroll
        for (int k = 0; k < Q_STATIC + 1; ++k) red_vals[k] = 0.0f;

        for (int d8 = tid; d8 < n_vec8; d8 += 256) {
            float xv[8];
            if (is_partial) {
                load8_as_f32<PS_T>(p_row, d8, xv);
            } else {
                load8_as_f32<BS_T>(b_row, d8, xv);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) red_vals[0] = fmaf(xv[i], xv[i], red_vals[0]);
            if (has_norm_w) {
                float wv[8];
                load8_as_f32<float>(NormW, d8, wv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) xv[i] *= wv[i];
            }
            #pragma unroll
            for (int q = 0; q < Q_STATIC; ++q) {
                float qv[8];
                load8_as_f32<float>(Queries + static_cast<int64_t>(q) * D, d8, qv);
                float dq = red_vals[q + 1];
                #pragma unroll
                for (int i = 0; i < 8; ++i) dq = fmaf(xv[i], qv[i], dq);
                red_vals[q + 1] = dq;
            }
        }

        block_reduce_sum_multi<Q_STATIC + 1>(red_vals, s_red[b & 1], warp_id, lane_id);

        if (tid == 0) {
            float rstd_b = ptx_rsqrt(red_vals[0] / static_cast<float>(D) + eps);
            s_rstd[b] = rstd_b;
            Rstd[m * N_TOTAL + b] = rstd_b;
            float rs_scale = rstd_b * scale;
            #pragma unroll
            for (int q = 0; q < Q_STATIC; ++q) {
                float sc = red_vals[q + 1] * rs_scale;
                s_scores[b][q] = sc;
                Scores[(m * N_TOTAL + b) * Q_STATIC + q] = sc;
                float sc2 = sc * kLog2E;
                float prev_m = s_m_max2[q];
                float nm = fmaxf(prev_m, sc2);
                s_l_sum[q] = s_l_sum[q] * ptx_ex2(prev_m - nm) + ptx_ex2(sc2 - nm);
                s_m_max2[q] = nm;
            }
        }
    }

    if (tid == 0) {
        #pragma unroll
        for (int q = 0; q < Q_STATIC; ++q) {
            float lse2_q = s_m_max2[q] + __logf(s_l_sum[q]) * kLog2E;
            LSE2[m * Q_STATIC + q] = lse2_q;
            for (int b = 0; b < N_TOTAL; ++b) {
                s_w[b][q] = ptx_ex2(s_scores[b][q] * kLog2E - lse2_q) * s_rstd[b];
            }
        }
    }
    __syncthreads();

    // Pass 2: L1/L2-hot combine in registers (zero SMEM scratch!) + 128-bit float4 stores
    float* out_m = Out + m * Q_STATIC * D;
    for (int d8 = tid; d8 < n_vec8; d8 += 256) {
        float acc[Q_STATIC][8];
        #pragma unroll
        for (int q = 0; q < Q_STATIC; ++q) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[q][i] = 0.0f;
        }
        for (int b = 0; b < N_TOTAL; ++b) {
            float xv[8];
            if (b == N_FIN) {
                load8_as_f32<PS_T>(p_row, d8, xv);
            } else {
                load8_as_f32<BS_T>(b_base + static_cast<int64_t>(b) * stride_bn, d8, xv);
            }
            #pragma unroll
            for (int q = 0; q < Q_STATIC; ++q) {
                float w = s_w[b][q];
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[q][i] = fmaf(w, xv[i], acc[q][i]);
            }
        }
        if (has_norm_w) {
            float gw[8];
            load8_as_f32<float>(NormW, d8, gw);
            #pragma unroll
            for (int q = 0; q < Q_STATIC; ++q) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[q][i] *= gw[i];
                store8_from_f32<float>(out_m + static_cast<int64_t>(q) * D, d8, acc[q]);
            }
        } else {
            #pragma unroll
            for (int q = 0; q < Q_STATIC; ++q) {
                store8_from_f32<float>(out_m + static_cast<int64_t>(q) * D, d8, acc[q]);
            }
        }
    }
}

// Single-pass fused BlockAttnResidual backward for frozen query/norm (need_dq==0 && need_dnw==0):
// 1 CTA per token m, 0 global dS/MeanDyY buffers, 0 per-d ptx_ex2, 128-bit load8/store8, L1/L2-hot Pass 2!
template <typename BS_T, typename PS_T, int Q_STATIC>
__global__ void __launch_bounds__(256, 2)
inkling2_block_attn_res_bwd_dx_fused_sm90_kernel(
    const BS_T* __restrict__ BlockStates,
    const PS_T* __restrict__ PartialStates,
    const float* __restrict__ Queries,
    const float* __restrict__ NormW,
    const float* __restrict__ dOut,
    const float* __restrict__ Rstd,
    const float* __restrict__ LSE2,
    const float* __restrict__ Scores,
    BS_T* __restrict__ dBlock,
    PS_T* __restrict__ dPartial,
    int64_t M, int N_FIN, int N_TOTAL, int D,
    int64_t stride_bm, int64_t stride_bn, int64_t stride_pm,
    float scale, int has_norm_w, int need_dblock, int need_dpartial
) {
    __shared__ float s_red[2][Q_STATIC][8];
    __shared__ float s_rstd[16];
    __shared__ float s_raw[16][Q_STATIC];
    __shared__ float s_sc[16][Q_STATIC];
    __shared__ float s_w[16][Q_STATIC];
    __shared__ float s_ds_scaled[16][Q_STATIC];
    __shared__ float s_myy[16];

    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int n_vec8 = D >> 3;

    const PS_T* p_row = PartialStates + m * stride_pm;
    const BS_T* b_base = BlockStates + m * stride_bm;
    const float* do_m = dOut + m * Q_STATIC * D;

    // Pass 1: dot(dOut[q], y[b]) across N_TOTAL blocks (128-bit vectorized + 1 fused reduction per block)
    for (int b = 0; b < N_TOTAL; ++b) {
        bool is_partial = (b == N_FIN);
        const BS_T* b_row = is_partial ? nullptr : (b_base + static_cast<int64_t>(b) * stride_bn);
        float rstd_b = Rstd[m * N_TOTAL + b];
        if (tid == 0) s_rstd[b] = rstd_b;

        float raw_acc[Q_STATIC];
        #pragma unroll
        for (int q = 0; q < Q_STATIC; ++q) raw_acc[q] = 0.0f;

        for (int d8 = tid; d8 < n_vec8; d8 += 256) {
            float xv[8];
            if (is_partial) {
                load8_as_f32<PS_T>(p_row, d8, xv);
            } else {
                load8_as_f32<BS_T>(b_row, d8, xv);
            }
            if (has_norm_w) {
                float wv[8];
                load8_as_f32<float>(NormW, d8, wv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) xv[i] *= (rstd_b * wv[i]);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) xv[i] *= rstd_b;
            }
            #pragma unroll
            for (int q = 0; q < Q_STATIC; ++q) {
                float dov[8];
                load8_as_f32<float>(do_m + static_cast<int64_t>(q) * D, d8, dov);
                float rq = raw_acc[q];
                #pragma unroll
                for (int i = 0; i < 8; ++i) rq = fmaf(dov[i], xv[i], rq);
                raw_acc[q] = rq;
            }
        }

        block_reduce_sum_multi<Q_STATIC>(raw_acc, s_red[b & 1], warp_id, lane_id);

        if (tid == 0) {
            #pragma unroll
            for (int q = 0; q < Q_STATIC; ++q) {
                float sc = Scores[(m * N_TOTAL + b) * Q_STATIC + q];
                s_raw[b][q] = raw_acc[q];
                s_sc[b][q] = sc;
                s_w[b][q] = ptx_ex2(sc * kLog2E - LSE2[m * Q_STATIC + q]);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        float dot_w[Q_STATIC];
        #pragma unroll
        for (int q = 0; q < Q_STATIC; ++q) {
            float s = 0.0f;
            for (int b = 0; b < N_TOTAL; ++b) s = fmaf(s_w[b][q], s_raw[b][q], s);
            dot_w[q] = s;
        }
        float inv_d = 1.0f / static_cast<float>(D);
        for (int b = 0; b < N_TOTAL; ++b) {
            float myy = 0.0f;
            #pragma unroll
            for (int q = 0; q < Q_STATIC; ++q) {
                float ds_bq = s_w[b][q] * (s_raw[b][q] - dot_w[q]);
                s_ds_scaled[b][q] = ds_bq * scale;
                myy = fmaf(s_w[b][q], s_raw[b][q], myy);
                myy = fmaf(ds_bq, s_sc[b][q], myy);
            }
            s_myy[b] = myy * inv_d;
        }
    }
    __syncthreads();

    // Pass 2: L1/L2-hot fused dBlock & dPartial write (zero redundant dOut loads, zero ptx_ex2!)
    PS_T* dp_row = need_dpartial ? (dPartial + m * stride_pm) : nullptr;
    BS_T* db_base = need_dblock ? (dBlock + m * stride_bm) : nullptr;

    for (int d8 = tid; d8 < n_vec8; d8 += 256) {
        float do_reg[Q_STATIC][8];
        #pragma unroll
        for (int q = 0; q < Q_STATIC; ++q) {
            load8_as_f32<float>(do_m + static_cast<int64_t>(q) * D, d8, do_reg[q]);
        }
        float gw[8];
        if (has_norm_w) {
            load8_as_f32<float>(NormW, d8, gw);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) gw[i] = 1.0f;
        }

        for (int b = 0; b < N_TOTAL; ++b) {
            bool is_partial = (b == N_FIN);
            if (is_partial ? !need_dpartial : !need_dblock) continue;

            float dy[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) dy[i] = 0.0f;

            #pragma unroll
            for (int q = 0; q < Q_STATIC; ++q) {
                float w = s_w[b][q];
                float dss = s_ds_scaled[b][q];
                float qv[8];
                load8_as_f32<float>(Queries + static_cast<int64_t>(q) * D, d8, qv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dy[i] = fmaf(w, do_reg[q][i], dy[i]);
                    dy[i] = fmaf(dss, qv[i], dy[i]);
                }
            }

            float xv[8];
            if (is_partial) {
                load8_as_f32<PS_T>(p_row, d8, xv);
            } else {
                load8_as_f32<BS_T>(b_base + static_cast<int64_t>(b) * stride_bn, d8, xv);
            }
            float rstd_b = s_rstd[b];
            float myy_b = s_myy[b];
            float dx[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float u = xv[i] * rstd_b;
                dx[i] = rstd_b * (dy[i] * gw[i] - myy_b * u);
            }
            if (is_partial) {
                store8_from_f32<PS_T>(dp_row, d8, dx);
            } else {
                store8_from_f32<BS_T>(db_base + static_cast<int64_t>(b) * stride_bn, d8, dx);
            }
        }
    }
}

template <typename BS_T, typename PS_T>
__global__ void __launch_bounds__(256, 2)
inkling2_block_attn_res_fwd_sm90_kernel(
    const BS_T* __restrict__ BlockStates,
    const PS_T* __restrict__ PartialStates,
    const float* __restrict__ Queries,
    const float* __restrict__ NormW,
    float* __restrict__ Rstd,
    float* __restrict__ LSE2,
    float* __restrict__ Scores,
    float* __restrict__ Out,
    int64_t M, int N_FIN, int N_TOTAL, int Q, int D,
    int64_t stride_bm, int64_t stride_bn, int64_t stride_pm,
    float eps, float scale, int has_norm_w
) {
    // 256 threads (8 warps) per token row m; online ex2 softmax across N_TOTAL blocks!
    // All runtime-Q-indexed buffers live in bank-conflict-free __shared__ memory -> 0 B local spills!
    __shared__ float s_red[8];
    __shared__ float s_rstd[16];
    __shared__ float s_scores[16 * 8];
    __shared__ float s_lse2[8];
    __shared__ float s_w[16 * 8];
    __shared__ float s_m_max2[8];
    __shared__ float s_l_sum[8];
    __shared__ float s_scratch[32][256]; // 32 KB: Pass1 uses [0..7][tid], Pass2 uses [0..31][tid]

    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    if (tid < 8) {
        s_m_max2[tid] = -INFINITY;
        s_l_sum[tid] = 0.0f;
    }
    __syncthreads();

    auto block_reduce_sum = [&](float val) -> float {
        val = warp_sum(val);
        if (lane_id == 0) s_red[warp_id] = val;
        __syncthreads();
        float total = 0.0f;
        if (warp_id == 0) {
            total = (lane_id < 8) ? s_red[lane_id] : 0.0f;
            total = warp_sum(total);
            if (lane_id == 0) s_red[0] = total;
        }
        __syncthreads();
        return s_red[0];
    };

    const bool vec4_ok = ((D & 3) == 0);
    const PS_T* p_row = PartialStates + m * stride_pm;

    // Pass 1: rstd + dot(q, normed_b) + online ex2.approx.ftz.f32 LSE
    for (int b = 0; b < N_TOTAL; ++b) {
        bool is_partial = (b == N_FIN);
        const BS_T* b_row = is_partial ? nullptr : (BlockStates + m * stride_bm + static_cast<int64_t>(b) * stride_bn);

        float ss = 0.0f;
        for (int q = 0; q < Q; ++q) s_scratch[q][tid] = 0.0f;

        if (vec4_ok) {
            for (int d4 = tid; d4 < (D >> 2); d4 += 256) {
                int d = d4 << 2;
                float xv0, xv1, xv2, xv3;
                if (is_partial) {
                    if constexpr (std::is_same<PS_T, float>::value) {
                        float4 u = reinterpret_cast<const float4*>(p_row)[d4];
                        xv0 = u.x; xv1 = u.y; xv2 = u.z; xv3 = u.w;
                    } else {
                        xv0 = to_f32(p_row[d + 0]); xv1 = to_f32(p_row[d + 1]);
                        xv2 = to_f32(p_row[d + 2]); xv3 = to_f32(p_row[d + 3]);
                    }
                } else {
                    if constexpr (std::is_same<BS_T, __nv_bfloat16>::value) {
                        uint2 u = reinterpret_cast<const uint2*>(b_row)[d4];
                        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&u);
                        float2 f0 = __bfloat1622float2(v2[0]);
                        float2 f1 = __bfloat1622float2(v2[1]);
                        xv0 = f0.x; xv1 = f0.y; xv2 = f1.x; xv3 = f1.y;
                    } else {
                        xv0 = to_f32(b_row[d + 0]); xv1 = to_f32(b_row[d + 1]);
                        xv2 = to_f32(b_row[d + 2]); xv3 = to_f32(b_row[d + 3]);
                    }
                }
                ss += xv0 * xv0 + xv1 * xv1 + xv2 * xv2 + xv3 * xv3;
                if (has_norm_w) {
                    float4 wn = reinterpret_cast<const float4*>(NormW)[d4];
                    xv0 *= wn.x; xv1 *= wn.y; xv2 *= wn.z; xv3 *= wn.w;
                }
                for (int q = 0; q < Q; ++q) {
                    float4 qv = reinterpret_cast<const float4*>(Queries + static_cast<int64_t>(q) * D)[d4];
                    s_scratch[q][tid] += xv0 * qv.x + xv1 * qv.y + xv2 * qv.z + xv3 * qv.w;
                }
            }
        } else {
            for (int d = tid; d < D; d += 256) {
                float x = is_partial ? to_f32(p_row[d]) : to_f32(b_row[d]);
                ss += x * x;
                float xg = has_norm_w ? (x * NormW[d]) : x;
                for (int q = 0; q < Q; ++q) {
                    s_scratch[q][tid] += xg * Queries[static_cast<int64_t>(q) * D + d];
                }
            }
        }

        float tot_ss = block_reduce_sum(ss);
        float rstd_b = ptx_rsqrt(tot_ss / static_cast<float>(D) + eps);
        if (tid == 0) {
            s_rstd[b] = rstd_b;
            Rstd[m * N_TOTAL + b] = rstd_b;
        }
        for (int q = 0; q < Q; ++q) {
            float dot_q = block_reduce_sum(s_scratch[q][tid]);
            if (tid == 0) {
                float sc = dot_q * (rstd_b * scale);
                s_scores[b * 8 + q] = sc;
                Scores[(m * N_TOTAL + b) * Q + q] = sc;
                float sc2 = sc * kLog2E;
                float prev_m = s_m_max2[q];
                float nm = fmaxf(prev_m, sc2);
                s_l_sum[q] = s_l_sum[q] * ptx_ex2(prev_m - nm) + ptx_ex2(sc2 - nm);
                s_m_max2[q] = nm;
            }
        }
    }

    if (tid == 0) {
        for (int q = 0; q < Q; ++q) {
            float lse2_q = s_m_max2[q] + __logf(s_l_sum[q]) * kLog2E;
            s_lse2[q] = lse2_q;
            LSE2[m * Q + q] = lse2_q;
            for (int b = 0; b < N_TOTAL; ++b) {
                s_w[b * 8 + q] = ptx_ex2(s_scores[b * 8 + q] * kLog2E - lse2_q) * s_rstd[b];
            }
        }
    }
    __syncthreads();

    // Pass 2: combine L2-hot blocks using pre-scaled weights w * rstd (0 B local spills, 128-bit float4 stores)
    float* out_m = Out + m * Q * D;
    if (vec4_ok) {
        for (int d4 = tid; d4 < (D >> 2); d4 += 256) {
            int d = d4 << 2;
            for (int q = 0; q < Q; ++q) {
                s_scratch[q * 4 + 0][tid] = 0.0f;
                s_scratch[q * 4 + 1][tid] = 0.0f;
                s_scratch[q * 4 + 2][tid] = 0.0f;
                s_scratch[q * 4 + 3][tid] = 0.0f;
            }
            for (int b = 0; b < N_TOTAL; ++b) {
                float xv0, xv1, xv2, xv3;
                if (b == N_FIN) {
                    if constexpr (std::is_same<PS_T, float>::value) {
                        float4 u = reinterpret_cast<const float4*>(p_row)[d4];
                        xv0 = u.x; xv1 = u.y; xv2 = u.z; xv3 = u.w;
                    } else {
                        xv0 = to_f32(p_row[d + 0]); xv1 = to_f32(p_row[d + 1]);
                        xv2 = to_f32(p_row[d + 2]); xv3 = to_f32(p_row[d + 3]);
                    }
                } else {
                    const BS_T* b_row = BlockStates + m * stride_bm + static_cast<int64_t>(b) * stride_bn;
                    if constexpr (std::is_same<BS_T, __nv_bfloat16>::value) {
                        uint2 u = reinterpret_cast<const uint2*>(b_row)[d4];
                        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&u);
                        float2 f0 = __bfloat1622float2(v2[0]);
                        float2 f1 = __bfloat1622float2(v2[1]);
                        xv0 = f0.x; xv1 = f0.y; xv2 = f1.x; xv3 = f1.y;
                    } else {
                        xv0 = to_f32(b_row[d + 0]); xv1 = to_f32(b_row[d + 1]);
                        xv2 = to_f32(b_row[d + 2]); xv3 = to_f32(b_row[d + 3]);
                    }
                }
                for (int q = 0; q < Q; ++q) {
                    float w = s_w[b * 8 + q];
                    s_scratch[q * 4 + 0][tid] += w * xv0;
                    s_scratch[q * 4 + 1][tid] += w * xv1;
                    s_scratch[q * 4 + 2][tid] += w * xv2;
                    s_scratch[q * 4 + 3][tid] += w * xv3;
                }
            }
            float4 gw = has_norm_w ? reinterpret_cast<const float4*>(NormW)[d4] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            for (int q = 0; q < Q; ++q) {
                float4 ov = make_float4(
                    s_scratch[q * 4 + 0][tid] * gw.x,
                    s_scratch[q * 4 + 1][tid] * gw.y,
                    s_scratch[q * 4 + 2][tid] * gw.z,
                    s_scratch[q * 4 + 3][tid] * gw.w
                );
                reinterpret_cast<float4*>(out_m + static_cast<int64_t>(q) * D)[d4] = ov;
            }
        }
    } else {
        for (int d = tid; d < D; d += 256) {
            for (int q = 0; q < Q; ++q) s_scratch[q][tid] = 0.0f;
            for (int b = 0; b < N_TOTAL; ++b) {
                float x = (b == N_FIN) ? to_f32(p_row[d]) : to_f32(BlockStates[m * stride_bm + static_cast<int64_t>(b) * stride_bn + d]);
                for (int q = 0; q < Q; ++q) {
                    s_scratch[q][tid] += s_w[b * 8 + q] * x;
                }
            }
            float gw = has_norm_w ? NormW[d] : 1.0f;
            for (int q = 0; q < Q; ++q) {
                out_m[static_cast<int64_t>(q) * D + d] = s_scratch[q][tid] * gw;
            }
        }
    }
}

template <typename BS_T, typename PS_T>
__global__ void __launch_bounds__(256, 2)
inkling2_block_attn_res_bwd_stage1_sm90_kernel(
    const BS_T* __restrict__ BlockStates,
    const PS_T* __restrict__ PartialStates,
    const float* __restrict__ NormW,
    const float* __restrict__ dOut,
    const float* __restrict__ Rstd,
    const float* __restrict__ LSE2,
    const float* __restrict__ Scores,
    float* __restrict__ dS,
    float* __restrict__ MeanDyY,
    int64_t M, int N_FIN, int N_TOTAL, int Q, int D,
    int64_t stride_bm, int64_t stride_bn, int64_t stride_pm,
    int has_norm_w
) {
    // All runtime-Q-indexed buffers in bank-conflict-free __shared__ memory -> 0 B local spills!
    __shared__ float s_red[8];
    __shared__ float s_raw[16 * 8];
    __shared__ float s_w[16 * 8];
    __shared__ float s_sc[16 * 8];
    __shared__ float s_dot_w[8];
    __shared__ float s_raw_thr[8][256]; // 8 KB, bank-conflict-free [q][tid]

    const int64_t m = static_cast<int64_t>(blockIdx.x);
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    auto block_reduce_sum = [&](float val) -> float {
        val = warp_sum(val);
        if (lane_id == 0) s_red[warp_id] = val;
        __syncthreads();
        float total = 0.0f;
        if (warp_id == 0) {
            total = (lane_id < 8) ? s_red[lane_id] : 0.0f;
            total = warp_sum(total);
            if (lane_id == 0) s_red[0] = total;
        }
        __syncthreads();
        return s_red[0];
    };

    const PS_T* p_row = PartialStates + m * stride_pm;
    const float* do_m = dOut + m * Q * D;

    const bool base_vec4_ok = ((D & 3) == 0)
        && ((reinterpret_cast<uintptr_t>(p_row) & (std::is_same<PS_T, float>::value ? 15u : 7u)) == 0)
        && ((reinterpret_cast<uintptr_t>(do_m) & 15u) == 0)
        && (!has_norm_w || ((reinterpret_cast<uintptr_t>(NormW) & 15u) == 0));
    for (int b = 0; b < N_TOTAL; ++b) {
        bool is_partial = (b == N_FIN);
        const BS_T* b_row = is_partial ? nullptr : (BlockStates + m * stride_bm + static_cast<int64_t>(b) * stride_bn);
        float rstd_b = Rstd[m * N_TOTAL + b];
        for (int q = 0; q < Q; ++q) s_raw_thr[q][tid] = 0.0f;

        const bool vec4_ok = base_vec4_ok
            && (is_partial || ((reinterpret_cast<uintptr_t>(b_row) & (std::is_same<BS_T, float>::value ? 15u : 7u)) == 0));
        if (vec4_ok) {
            for (int d4 = tid; d4 < (D >> 2); d4 += 256) {
                int d = d4 << 2;
                float xv0, xv1, xv2, xv3;
                if (is_partial) {
                    if constexpr (std::is_same<PS_T, float>::value) {
                        float4 u = reinterpret_cast<const float4*>(p_row)[d4];
                        xv0 = u.x; xv1 = u.y; xv2 = u.z; xv3 = u.w;
                    } else {
                        uint2 u = reinterpret_cast<const uint2*>(p_row)[d4];
                        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&u);
                        float2 f0 = __bfloat1622float2(v2[0]);
                        float2 f1 = __bfloat1622float2(v2[1]);
                        xv0 = f0.x; xv1 = f0.y; xv2 = f1.x; xv3 = f1.y;
                    }
                } else {
                    if constexpr (std::is_same<BS_T, __nv_bfloat16>::value) {
                        uint2 u = reinterpret_cast<const uint2*>(b_row)[d4];
                        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&u);
                        float2 f0 = __bfloat1622float2(v2[0]);
                        float2 f1 = __bfloat1622float2(v2[1]);
                        xv0 = f0.x; xv1 = f0.y; xv2 = f1.x; xv3 = f1.y;
                    } else {
                        float4 u = reinterpret_cast<const float4*>(b_row)[d4];
                        xv0 = u.x; xv1 = u.y; xv2 = u.z; xv3 = u.w;
                    }
                }
                float y0 = xv0 * rstd_b, y1 = xv1 * rstd_b, y2 = xv2 * rstd_b, y3 = xv3 * rstd_b;
                if (has_norm_w) {
                    float4 wn = reinterpret_cast<const float4*>(NormW)[d4];
                    y0 *= wn.x; y1 *= wn.y; y2 *= wn.z; y3 *= wn.w;
                }
                for (int q = 0; q < Q; ++q) {
                    float4 dov = reinterpret_cast<const float4*>(do_m + static_cast<int64_t>(q) * D)[d4];
                    s_raw_thr[q][tid] += dov.x * y0 + dov.y * y1 + dov.z * y2 + dov.w * y3;
                }
            }
        } else {
            for (int d = tid; d < D; d += 256) {
                float x = is_partial ? to_f32(p_row[d]) : to_f32(b_row[d]);
                float y = x * rstd_b * (has_norm_w ? NormW[d] : 1.0f);
                for (int q = 0; q < Q; ++q) {
                    s_raw_thr[q][tid] += do_m[static_cast<int64_t>(q) * D + d] * y;
                }
            }
        }
        for (int q = 0; q < Q; ++q) {
            float tot = block_reduce_sum(s_raw_thr[q][tid]);
            if (tid == 0) {
                float sc = Scores[(m * N_TOTAL + b) * Q + q];
                s_raw[b * 8 + q] = tot;
                s_sc[b * 8 + q] = sc;
                s_w[b * 8 + q] = ptx_ex2(sc * kLog2E - LSE2[m * Q + q]);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        for (int q = 0; q < Q; ++q) {
            float s = 0.0f;
            for (int b = 0; b < N_TOTAL; ++b) s += s_w[b * 8 + q] * s_raw[b * 8 + q];
            s_dot_w[q] = s;
        }
        float inv_d = 1.0f / static_cast<float>(D);
        for (int b = 0; b < N_TOTAL; ++b) {
            float myy = 0.0f;
            for (int q = 0; q < Q; ++q) {
                float ds_bq = s_w[b * 8 + q] * (s_raw[b * 8 + q] - s_dot_w[q]);
                dS[(m * N_TOTAL + b) * Q + q] = ds_bq;
                myy += s_w[b * 8 + q] * s_raw[b * 8 + q] + ds_bq * s_sc[b * 8 + q];
            }
            MeanDyY[m * N_TOTAL + b] = myy * inv_d;
        }
    }
}

template <typename BS_T, typename PS_T>
__global__ void __launch_bounds__(256, 2)
inkling2_block_attn_res_bwd_dx_dq_sm90_kernel(
    const BS_T* __restrict__ BlockStates,
    const PS_T* __restrict__ PartialStates,
    const float* __restrict__ Queries,
    const float* __restrict__ NormW,
    const float* __restrict__ dOut,
    const float* __restrict__ Rstd,
    const float* __restrict__ LSE2,
    const float* __restrict__ Scores,
    const float* __restrict__ dS,
    const float* __restrict__ MeanDyY,
    BS_T* __restrict__ dBlock,
    PS_T* __restrict__ dPartial,
    float* __restrict__ dQ_part,
    float* __restrict__ dNW_part,
    int64_t M, int N_FIN, int N_TOTAL, int Q, int D, int num_splits,
    int64_t stride_bm, int64_t stride_bn, int64_t stride_pm,
    float scale,
    int has_norm_w, int need_dblock, int need_dpartial, int need_dq, int need_dnw
) {
    // Persistent split-M x D-tile: 0 atomics, 0 B local spills (bank-conflict-free SMEM [q][tid])!
    __shared__ float s_q_col[8][256];
    __shared__ float s_dq_acc[8][256];
    __shared__ float s_do_col[8][256];

    const int tid = threadIdx.x;
    const int split_id = blockIdx.x;
    const int d = blockIdx.y * blockDim.x + tid;
    if (d >= D) return;

    for (int q = 0; q < Q; ++q) {
        s_q_col[q][tid] = Queries[static_cast<int64_t>(q) * D + d];
        s_dq_acc[q][tid] = 0.0f;
    }
    float gw = has_norm_w ? NormW[d] : 1.0f;
    float dnw_acc = 0.0f;

    for (int64_t m = split_id; m < M; m += num_splits) {
        for (int q = 0; q < Q; ++q) s_do_col[q][tid] = dOut[(m * Q + q) * D + d];

        for (int b = 0; b < N_TOTAL; ++b) {
            bool is_partial = (b == N_FIN);
            float x = is_partial
                ? to_f32(PartialStates[m * stride_pm + d])
                : to_f32(BlockStates[m * stride_bm + static_cast<int64_t>(b) * stride_bn + d]);
            float rstd_b = Rstd[m * N_TOTAL + b];
            float u = x * rstd_b;
            float y = u * gw;

            float dy = 0.0f;
            for (int q = 0; q < Q; ++q) {
                float sc = Scores[(m * N_TOTAL + b) * Q + q];
                float w = ptx_ex2(sc * kLog2E - LSE2[m * Q + q]);
                float ds_bq = dS[(m * N_TOTAL + b) * Q + q];
                dy += w * s_do_col[q][tid] + ds_bq * scale * s_q_col[q][tid];
                if (need_dq) s_dq_acc[q][tid] += ds_bq * scale * y;
            }
            if (need_dnw) dnw_acc += dy * u;

            float du = dy * gw;
            float dx = rstd_b * (du - MeanDyY[m * N_TOTAL + b] * u);
            if (is_partial) {
                if (need_dpartial) dPartial[m * stride_pm + d] = from_f32<PS_T>(dx);
            } else {
                if (need_dblock) dBlock[m * stride_bm + static_cast<int64_t>(b) * stride_bn + d] = from_f32<BS_T>(dx);
            }
        }
    }

    if (need_dq) {
        for (int q = 0; q < Q; ++q) {
            dQ_part[(static_cast<int64_t>(split_id) * Q + q) * D + d] = s_dq_acc[q][tid];
        }
    }
    if (need_dnw) {
        dNW_part[static_cast<int64_t>(split_id) * D + d] = dnw_acc;
    }
}

// ============================================================================
// 4) Raw PTX MoE uint4 Gather-Reduce, Unpermute-Bwd & Softcap SwiGLU
// ============================================================================

__global__ void __launch_bounds__(256, 4)
inkling2_moe_gather_permute_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ Tokens,
    const int64_t* __restrict__ TokIdx,
    __nv_bfloat16* __restrict__ Out,
    int64_t n_sorted,
    int64_t H
) {
    const int64_t h8_total = H >> 3;
    const int64_t total = n_sorted * h8_total;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t out_row = idx / h8_total;
    const int64_t h8 = idx - out_row * h8_total;
    const int64_t src_row = TokIdx[out_row];
    reinterpret_cast<uint4*>(Out + out_row * H)[h8] =
        reinterpret_cast<const uint4*>(Tokens + src_row * H)[h8];
}

template <typename W_T>
__global__ void __launch_bounds__(256, 4)
inkling2_moe_gather_reduce_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ Src,
    const W_T* __restrict__ Weight,
    const int64_t* __restrict__ InvMap,
    __nv_bfloat16* __restrict__ Out,
    int64_t n_tokens, int64_t n_src, int64_t H, int top_k, int has_weight
) {
    const int64_t h8_total = H >> 3;
    const int64_t total = n_tokens * h8_total;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t tok = idx / h8_total;
    const int64_t h8 = idx - tok * h8_total;
    const int64_t h = h8 << 3;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int64_t src_row = InvMap[tok * top_k + k];
        if (src_row < n_src) {
            uint4 u = *reinterpret_cast<const uint4*>(Src + src_row * H + h);
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&u);
            float w = has_weight ? to_f32(Weight[src_row]) : 1.0f;
            float2 f0 = __bfloat1622float2(v2[0]);
            float2 f1 = __bfloat1622float2(v2[1]);
            float2 f2 = __bfloat1622float2(v2[2]);
            float2 f3 = __bfloat1622float2(v2[3]);
            acc0 += f0.x * w; acc1 += f0.y * w;
            acc2 += f1.x * w; acc3 += f1.y * w;
            acc4 += f2.x * w; acc5 += f2.y * w;
            acc6 += f3.x * w; acc7 += f3.y * w;
        }
    }
    uint4 out_u;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&out_u);
    o2[0] = __floats2bfloat162_rn(acc0, acc1);
    o2[1] = __floats2bfloat162_rn(acc2, acc3);
    o2[2] = __floats2bfloat162_rn(acc4, acc5);
    o2[3] = __floats2bfloat162_rn(acc6, acc7);
    *reinterpret_cast<uint4*>(Out + tok * H + h) = out_u;
}

template <typename T, typename W_T>
__global__ void __launch_bounds__(256, 4)
inkling2_moe_gather_reduce_generic_kernel(
    const T* __restrict__ Src,
    const W_T* __restrict__ Weight,
    const int64_t* __restrict__ InvMap,
    T* __restrict__ Out,
    int64_t n_tokens, int64_t n_src, int64_t H, int top_k, int has_weight
) {
    const int64_t tok = static_cast<int64_t>(blockIdx.x);
    const int64_t h = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (tok >= n_tokens || h >= H) return;
    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int64_t src_row = InvMap[tok * top_k + k];
        if (src_row < n_src) {
            float v = to_f32(Src[src_row * H + h]);
            acc += has_weight ? (v * to_f32(Weight[src_row])) : v;
        }
    }
    Out[tok * H + h] = from_f32<T>(acc);
}

template <typename W_T>
__global__ void __launch_bounds__(256, 2)
inkling2_moe_unpermute_bwd_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ GradOut,
    const __nv_bfloat16* __restrict__ ExpOut,
    const W_T* __restrict__ SortedW,
    const int64_t* __restrict__ TokIdx,
    __nv_bfloat16* __restrict__ GradExp,
    float* __restrict__ GradW,
    int64_t n_sorted, int64_t H, int64_t go_stride0, int need_gw
) {
    __shared__ float s_red[8];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= n_sorted) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int64_t tok = TokIdx[row];
    const float w = to_f32(SortedW[row]);
    const __nv_bfloat16* go_row = GradOut + tok * go_stride0;
    const __nv_bfloat16* eo_row = ExpOut + row * H;
    __nv_bfloat16* ge_row = GradExp + row * H;

    float gw_acc = 0.0f;
    for (int h8 = tid; h8 < (H >> 3); h8 += 256) {
        uint4 go_u = reinterpret_cast<const uint4*>(go_row)[h8];
        const __nv_bfloat162* go2 = reinterpret_cast<const __nv_bfloat162*>(&go_u);
        uint4 ge_u;
        __nv_bfloat162* ge2 = reinterpret_cast<__nv_bfloat162*>(&ge_u);
        if (need_gw) {
            uint4 eo_u = reinterpret_cast<const uint4*>(eo_row)[h8];
            const __nv_bfloat162* eo2 = reinterpret_cast<const __nv_bfloat162*>(&eo_u);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 gof = __bfloat1622float2(go2[i]);
                float2 eof = __bfloat1622float2(eo2[i]);
                ge2[i] = __floats2bfloat162_rn(gof.x * w, gof.y * w);
                gw_acc += gof.x * eof.x + gof.y * eof.y;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 gof = __bfloat1622float2(go2[i]);
                ge2[i] = __floats2bfloat162_rn(gof.x * w, gof.y * w);
            }
        }
        reinterpret_cast<uint4*>(ge_row)[h8] = ge_u;
    }

    if (need_gw) {
        gw_acc = warp_sum(gw_acc);
        if (lane_id == 0) s_red[warp_id] = gw_acc;
        __syncthreads();
        if (warp_id == 0) {
            float tot = (lane_id < 8) ? s_red[lane_id] : 0.0f;
            tot = warp_sum(tot);
            if (lane_id == 0) GradW[row] = tot;
        }
    }
}

__global__ void __launch_bounds__(256, 4)
inkling2_softcap_swiglu_fwd_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ GU,
    __nv_bfloat16* __restrict__ Out,
    int64_t M, int64_t W,
    float gate_cap, float inv_gate_cap,
    float up_cap, float inv_up_cap
) {
    const int64_t w8_total = W >> 3;
    const int64_t total = M * w8_total;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t m = idx / w8_total;
    const int64_t w = (idx - m * w8_total) << 3;

    const bool has_gcap = (gate_cap > 0.0f);
    const bool has_ucap = (up_cap > 0.0f);
    const __nv_bfloat16* row_gu = GU + m * (2 * W);
    uint4 gu = *reinterpret_cast<const uint4*>(row_gu + w);
    uint4 uu = *reinterpret_cast<const uint4*>(row_gu + W + w);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uu);
    uint4 ou;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&ou);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 gf = __bfloat1622float2(g2[i]);
        float2 uf = __bfloat1622float2(u2[i]);
        // Exact Inkling2SoftcappedSwiGLU: softcap(gate) * sigmoid(gate) * softcap(up) (sigmoid sees raw gate!)
        float gc0 = has_gcap ? (gate_cap * ptx_tanh(gf.x * inv_gate_cap)) : gf.x;
        float uc0 = has_ucap ? (up_cap * ptx_tanh(uf.x * inv_up_cap)) : uf.x;
        float gc1 = has_gcap ? (gate_cap * ptx_tanh(gf.y * inv_gate_cap)) : gf.y;
        float uc1 = has_ucap ? (up_cap * ptx_tanh(uf.y * inv_up_cap)) : uf.y;
        o2[i] = __floats2bfloat162_rn((gc0 * ptx_sigmoid(gf.x)) * uc0, (gc1 * ptx_sigmoid(gf.y)) * uc1);
    }
    *reinterpret_cast<uint4*>(Out + m * W + w) = ou;
}

__global__ void __launch_bounds__(256, 4)
inkling2_softcap_swiglu_bwd_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ dO,
    const __nv_bfloat16* __restrict__ GU,
    __nv_bfloat16* __restrict__ dGU,
    int64_t M, int64_t W,
    float gate_cap, float inv_gate_cap,
    float up_cap, float inv_up_cap
) {
    const int64_t w8_total = W >> 3;
    const int64_t total = M * w8_total;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t m = idx / w8_total;
    const int64_t w = (idx - m * w8_total) << 3;

    const bool has_gcap = (gate_cap > 0.0f);
    const bool has_ucap = (up_cap > 0.0f);
    const __nv_bfloat16* row_gu = GU + m * (2 * W);
    uint4 dou = *reinterpret_cast<const uint4*>(dO + m * W + w);
    uint4 gu = *reinterpret_cast<const uint4*>(row_gu + w);
    uint4 uu = *reinterpret_cast<const uint4*>(row_gu + W + w);
    const __nv_bfloat162* do2 = reinterpret_cast<const __nv_bfloat162*>(&dou);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&uu);
    uint4 dgu_u, duu_u;
    __nv_bfloat162* dg2 = reinterpret_cast<__nv_bfloat162*>(&dgu_u);
    __nv_bfloat162* du2 = reinterpret_cast<__nv_bfloat162*>(&duu_u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 dof = __bfloat1622float2(do2[i]);
        float2 gf = __bfloat1622float2(g2[i]);
        float2 uf = __bfloat1622float2(u2[i]);

        float tg0 = has_gcap ? ptx_tanh(gf.x * inv_gate_cap) : 0.0f;
        float gc0 = has_gcap ? (gate_cap * tg0) : gf.x;
        float dgc0 = has_gcap ? (1.0f - tg0 * tg0) : 1.0f;
        float tu0 = has_ucap ? ptx_tanh(uf.x * inv_up_cap) : 0.0f;
        float uc0 = has_ucap ? (up_cap * tu0) : uf.x;
        float duc0 = has_ucap ? (1.0f - tu0 * tu0) : 1.0f;
        float s0 = ptx_sigmoid(gf.x);
        float dg0 = dof.x * uc0 * (s0 * (dgc0 + gc0 * (1.0f - s0)));
        float du0 = dof.x * (gc0 * s0) * duc0;

        float tg1 = has_gcap ? ptx_tanh(gf.y * inv_gate_cap) : 0.0f;
        float gc1 = has_gcap ? (gate_cap * tg1) : gf.y;
        float dgc1 = has_gcap ? (1.0f - tg1 * tg1) : 1.0f;
        float tu1 = has_ucap ? ptx_tanh(uf.y * inv_up_cap) : 0.0f;
        float uc1 = has_ucap ? (up_cap * tu1) : uf.y;
        float duc1 = has_ucap ? (1.0f - tu1 * tu1) : 1.0f;
        float s1 = ptx_sigmoid(gf.y);
        float dg1 = dof.y * uc1 * (s1 * (dgc1 + gc1 * (1.0f - s1)));
        float du1 = dof.y * (gc1 * s1) * duc1;

        dg2[i] = __floats2bfloat162_rn(dg0, dg1);
        du2[i] = __floats2bfloat162_rn(du0, du1);
    }
    __nv_bfloat16* row_dgu = dGU + m * (2 * W);
    *reinterpret_cast<uint4*>(row_dgu + w) = dgu_u;
    *reinterpret_cast<uint4*>(row_dgu + W + w) = duu_u;
}

// ============================================================================
// 5) Raw PTX Inkling2LoopMessageGate: Dual-RMSNorm+Concat & Tanh-Gate Combine
// ============================================================================

template <typename T>
__device__ __forceinline__ void load_vec4(const T* ptr, int64_t idx4, float& v0, float& v1, float& v2, float& v3) {
    if constexpr (std::is_same<T, float>::value) {
        float4 u = reinterpret_cast<const float4*>(ptr)[idx4];
        v0 = u.x; v1 = u.y; v2 = u.z; v3 = u.w;
    } else {
        uint2 u = reinterpret_cast<const uint2*>(ptr)[idx4];
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&u);
        float2 f0 = __bfloat1622float2(p2[0]);
        float2 f1 = __bfloat1622float2(p2[1]);
        v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
    }
}

template <typename T>
__device__ __forceinline__ void store_vec4(T* ptr, int64_t idx4, float v0, float v1, float v2, float v3) {
    if constexpr (std::is_same<T, float>::value) {
        reinterpret_cast<float4*>(ptr)[idx4] = make_float4(v0, v1, v2, v3);
    } else {
        uint2 u;
        __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&u);
        p2[0] = __floats2bfloat162_rn(v0, v1);
        p2[1] = __floats2bfloat162_rn(v2, v3);
        reinterpret_cast<uint2*>(ptr)[idx4] = u;
    }
}

template <typename H_T, typename M_T, typename OUT_T>
__global__ void __launch_bounds__(256, 4)
inkling2_dual_rmsnorm_concat_fwd_sm90_kernel(
    const H_T* __restrict__ H_in,
    const M_T* __restrict__ M_in,
    const float* __restrict__ Weight,
    OUT_T* __restrict__ Out,
    float* __restrict__ RstdH,
    float* __restrict__ RstdM,
    int64_t N_rows, int64_t D,
    float eps, int has_w
) {
    __shared__ float s_red_h[8];
    __shared__ float s_red_m[8];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= N_rows) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const H_T* h_row = H_in + row * D;
    const M_T* m_row = M_in + row * D;
    OUT_T* o_row = Out + row * (2 * D);
    const bool vec4_ok = ((D & 3) == 0);

    float ss_h = 0.0f;
    float ss_m = 0.0f;
    if (vec4_ok) {
        for (int64_t d4 = tid; d4 < (D >> 2); d4 += 256) {
            float h0, h1, h2, h3, m0, m1, m2, m3;
            load_vec4(h_row, d4, h0, h1, h2, h3);
            load_vec4(m_row, d4, m0, m1, m2, m3);
            ss_h += h0 * h0 + h1 * h1 + h2 * h2 + h3 * h3;
            ss_m += m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3;
        }
    } else {
        for (int64_t d = tid; d < D; d += 256) {
            float hv = to_f32(h_row[d]);
            float mv = to_f32(m_row[d]);
            ss_h += hv * hv;
            ss_m += mv * mv;
        }
    }

    ss_h = warp_sum(ss_h);
    ss_m = warp_sum(ss_m);
    if (lane_id == 0) {
        s_red_h[warp_id] = ss_h;
        s_red_m[warp_id] = ss_m;
    }
    __syncthreads();
    if (warp_id == 0) {
        float th = (lane_id < 8) ? s_red_h[lane_id] : 0.0f;
        float tm = (lane_id < 8) ? s_red_m[lane_id] : 0.0f;
        th = warp_sum(th);
        tm = warp_sum(tm);
        if (lane_id == 0) {
            float inv_d = __fdividef(1.0f, static_cast<float>(D));
            float rh = ptx_rsqrt_precise(th * inv_d + eps);
            float rm = ptx_rsqrt_precise(tm * inv_d + eps);
            s_red_h[0] = rh;
            s_red_m[0] = rm;
            RstdH[row] = rh;
            RstdM[row] = rm;
        }
    }
    __syncthreads();

    const float rstd_h = s_red_h[0];
    const float rstd_m = s_red_m[0];
    if (vec4_ok) {
        const int64_t d4_n = D >> 2;
        for (int64_t d4 = tid; d4 < d4_n; d4 += 256) {
            float h0, h1, h2, h3, m0, m1, m2, m3;
            load_vec4(h_row, d4, h0, h1, h2, h3);
            load_vec4(m_row, d4, m0, m1, m2, m3);
            float4 gw = has_w ? reinterpret_cast<const float4*>(Weight)[d4] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            store_vec4(o_row, d4, h0 * rstd_h * gw.x, h1 * rstd_h * gw.y, h2 * rstd_h * gw.z, h3 * rstd_h * gw.w);
            store_vec4(o_row + D, d4, m0 * rstd_m * gw.x, m1 * rstd_m * gw.y, m2 * rstd_m * gw.z, m3 * rstd_m * gw.w);
        }
    } else {
        for (int64_t d = tid; d < D; d += 256) {
            float gw = has_w ? Weight[d] : 1.0f;
            o_row[d] = from_f32<OUT_T>(to_f32(h_row[d]) * rstd_h * gw);
            o_row[D + d] = from_f32<OUT_T>(to_f32(m_row[d]) * rstd_m * gw);
        }
    }
}

template <typename DO_T, typename H_T, typename M_T>
__global__ void __launch_bounds__(256, 4)
inkling2_dual_rmsnorm_concat_bwd_dx_sm90_kernel(
    const DO_T* __restrict__ dOut,
    const H_T* __restrict__ H_in,
    const M_T* __restrict__ M_in,
    const float* __restrict__ Weight,
    const float* __restrict__ RstdH,
    const float* __restrict__ RstdM,
    H_T* __restrict__ dH,
    M_T* __restrict__ dM,
    int64_t N_rows, int64_t D,
    int has_w, int need_dh, int need_dm
) {
    __shared__ float s_red_h[8];
    __shared__ float s_red_m[8];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= N_rows) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const DO_T* do_row = dOut + row * (2 * D);
    const H_T* h_row = H_in + row * D;
    const M_T* m_row = M_in + row * D;
    const float rstd_h = RstdH[row];
    const float rstd_m = RstdM[row];
    const bool vec4_ok = ((D & 3) == 0);

    float dot_h = 0.0f;
    float dot_m = 0.0f;
    if (vec4_ok) {
        const int64_t d4_n = D >> 2;
        for (int64_t d4 = tid; d4 < d4_n; d4 += 256) {
            float4 gw = has_w ? reinterpret_cast<const float4*>(Weight)[d4] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            if (need_dh) {
                float doh0, doh1, doh2, doh3, h0, h1, h2, h3;
                load_vec4(do_row, d4, doh0, doh1, doh2, doh3);
                load_vec4(h_row, d4, h0, h1, h2, h3);
                dot_h += (doh0 * gw.x) * h0 + (doh1 * gw.y) * h1 + (doh2 * gw.z) * h2 + (doh3 * gw.w) * h3;
            }
            if (need_dm) {
                float dom0, dom1, dom2, dom3, m0, m1, m2, m3;
                load_vec4(do_row + D, d4, dom0, dom1, dom2, dom3);
                load_vec4(m_row, d4, m0, m1, m2, m3);
                dot_m += (dom0 * gw.x) * m0 + (dom1 * gw.y) * m1 + (dom2 * gw.z) * m2 + (dom3 * gw.w) * m3;
            }
        }
    } else {
        for (int64_t d = tid; d < D; d += 256) {
            float gw = has_w ? Weight[d] : 1.0f;
            if (need_dh) dot_h += (to_f32(do_row[d]) * gw) * to_f32(h_row[d]);
            if (need_dm) dot_m += (to_f32(do_row[D + d]) * gw) * to_f32(m_row[d]);
        }
    }

    dot_h = warp_sum(dot_h);
    dot_m = warp_sum(dot_m);
    if (lane_id == 0) {
        s_red_h[warp_id] = dot_h;
        s_red_m[warp_id] = dot_m;
    }
    __syncthreads();
    if (warp_id == 0) {
        float th = (lane_id < 8) ? s_red_h[lane_id] : 0.0f;
        float tm = (lane_id < 8) ? s_red_m[lane_id] : 0.0f;
        th = warp_sum(th);
        tm = warp_sum(tm);
        if (lane_id == 0) {
            float inv_d = __fdividef(1.0f, static_cast<float>(D));
            s_red_h[0] = th * (rstd_h * rstd_h * inv_d);
            s_red_m[0] = tm * (rstd_m * rstd_m * inv_d);
        }
    }
    __syncthreads();

    const float ch = s_red_h[0];
    const float cm = s_red_m[0];
    H_T* dh_row = need_dh ? (dH + row * D) : nullptr;
    M_T* dm_row = need_dm ? (dM + row * D) : nullptr;
    if (vec4_ok) {
        const int64_t d4_n = D >> 2;
        for (int64_t d4 = tid; d4 < d4_n; d4 += 256) {
            float4 gw = has_w ? reinterpret_cast<const float4*>(Weight)[d4] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            if (need_dh) {
                float doh0, doh1, doh2, doh3, h0, h1, h2, h3;
                load_vec4(do_row, d4, doh0, doh1, doh2, doh3);
                load_vec4(h_row, d4, h0, h1, h2, h3);
                store_vec4(
                    dh_row, d4,
                    rstd_h * (doh0 * gw.x - ch * h0),
                    rstd_h * (doh1 * gw.y - ch * h1),
                    rstd_h * (doh2 * gw.z - ch * h2),
                    rstd_h * (doh3 * gw.w - ch * h3)
                );
            }
            if (need_dm) {
                float dom0, dom1, dom2, dom3, m0, m1, m2, m3;
                load_vec4(do_row + D, d4, dom0, dom1, dom2, dom3);
                load_vec4(m_row, d4, m0, m1, m2, m3);
                store_vec4(
                    dm_row, d4,
                    rstd_m * (dom0 * gw.x - cm * m0),
                    rstd_m * (dom1 * gw.y - cm * m1),
                    rstd_m * (dom2 * gw.z - cm * m2),
                    rstd_m * (dom3 * gw.w - cm * m3)
                );
            }
        }
    } else {
        for (int64_t d = tid; d < D; d += 256) {
            float gw = has_w ? Weight[d] : 1.0f;
            if (need_dh) dh_row[d] = from_f32<H_T>(rstd_h * (to_f32(do_row[d]) * gw - ch * to_f32(h_row[d])));
            if (need_dm) dm_row[d] = from_f32<M_T>(rstd_m * (to_f32(do_row[D + d]) * gw - cm * to_f32(m_row[d])));
        }
    }
}

template <typename DO_T, typename H_T, typename M_T>
__global__ void __launch_bounds__(256, 4)
inkling2_dual_rmsnorm_concat_bwd_dw_sm90_kernel(
    const DO_T* __restrict__ dOut,
    const H_T* __restrict__ H_in,
    const M_T* __restrict__ M_in,
    const float* __restrict__ RstdH,
    const float* __restrict__ RstdM,
    float* __restrict__ dW_part,
    int64_t N_rows, int64_t D, int num_splits
) {
    const int split_id = blockIdx.x;
    const int64_t d = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float acc = 0.0f;
    for (int64_t r = split_id; r < N_rows; r += num_splits) {
        const DO_T* do_row = dOut + r * (2 * D);
        acc += to_f32(do_row[d]) * (to_f32(H_in[r * D + d]) * RstdH[r]);
        acc += to_f32(do_row[D + d]) * (to_f32(M_in[r * D + d]) * RstdM[r]);
    }
    dW_part[static_cast<int64_t>(split_id) * D + d] = acc;
}

template <typename H_T, typename M_T, typename G_T>
__global__ void __launch_bounds__(256, 4)
inkling2_message_gate_combine_fwd_sm90_kernel(
    const H_T* __restrict__ H_in,
    const M_T* __restrict__ M_in,
    const G_T* __restrict__ FG,
    const G_T* __restrict__ MG,
    float* __restrict__ Out,
    int64_t N
) {
    const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n4 = N >> 2;
    if (idx4 < n4) {
        float h0, h1, h2, h3, m0, m1, m2, m3, f0, f1, f2, f3, g0, g1, g2, g3;
        load_vec4(H_in, idx4, h0, h1, h2, h3);
        load_vec4(M_in, idx4, m0, m1, m2, m3);
        load_vec4(FG, idx4, f0, f1, f2, f3);
        load_vec4(MG, idx4, g0, g1, g2, g3);
        reinterpret_cast<float4*>(Out)[idx4] = make_float4(
            (1.0f - ptx_tanh(f0)) * h0 + ptx_tanh(g0) * m0,
            (1.0f - ptx_tanh(f1)) * h1 + ptx_tanh(g1) * m1,
            (1.0f - ptx_tanh(f2)) * h2 + ptx_tanh(g2) * m2,
            (1.0f - ptx_tanh(f3)) * h3 + ptx_tanh(g3) * m3
        );
    } else {
        const int64_t base = n4 << 2;
        const int64_t rem = idx4 - n4;
        if (base + rem < N) {
            const int64_t i = base + rem;
            Out[i] = (1.0f - ptx_tanh(to_f32(FG[i]))) * to_f32(H_in[i]) + ptx_tanh(to_f32(MG[i])) * to_f32(M_in[i]);
        }
    }
}

template <typename H_T, typename M_T, typename G_T>
__global__ void __launch_bounds__(256, 4)
inkling2_message_gate_combine_bwd_sm90_kernel(
    const float* __restrict__ dOut,
    const H_T* __restrict__ H_in,
    const M_T* __restrict__ M_in,
    const G_T* __restrict__ FG,
    const G_T* __restrict__ MG,
    H_T* __restrict__ dH,
    M_T* __restrict__ dM,
    G_T* __restrict__ dFG,
    G_T* __restrict__ dMG,
    int64_t N,
    int need_dh, int need_dm, int need_dfg, int need_dmg
) {
    const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n4 = N >> 2;
    if (idx4 < n4) {
        float4 dov = reinterpret_cast<const float4*>(dOut)[idx4];
        float f0, f1, f2, f3, g0, g1, g2, g3;
        load_vec4(FG, idx4, f0, f1, f2, f3);
        load_vec4(MG, idx4, g0, g1, g2, g3);
        float tf0 = ptx_tanh(f0), tf1 = ptx_tanh(f1), tf2 = ptx_tanh(f2), tf3 = ptx_tanh(f3);
        float tm0 = ptx_tanh(g0), tm1 = ptx_tanh(g1), tm2 = ptx_tanh(g2), tm3 = ptx_tanh(g3);
        if (need_dh) {
            store_vec4(dH, idx4, dov.x * (1.0f - tf0), dov.y * (1.0f - tf1), dov.z * (1.0f - tf2), dov.w * (1.0f - tf3));
        }
        if (need_dm) {
            store_vec4(dM, idx4, dov.x * tm0, dov.y * tm1, dov.z * tm2, dov.w * tm3);
        }
        if (need_dfg) {
            float h0, h1, h2, h3;
            load_vec4(H_in, idx4, h0, h1, h2, h3);
            store_vec4(
                dFG, idx4,
                -dov.x * h0 * (1.0f - tf0 * tf0),
                -dov.y * h1 * (1.0f - tf1 * tf1),
                -dov.z * h2 * (1.0f - tf2 * tf2),
                -dov.w * h3 * (1.0f - tf3 * tf3)
            );
        }
        if (need_dmg) {
            float m0, m1, m2, m3;
            load_vec4(M_in, idx4, m0, m1, m2, m3);
            store_vec4(
                dMG, idx4,
                dov.x * m0 * (1.0f - tm0 * tm0),
                dov.y * m1 * (1.0f - tm1 * tm1),
                dov.z * m2 * (1.0f - tm2 * tm2),
                dov.w * m3 * (1.0f - tm3 * tm3)
            );
        }
    } else {
        const int64_t base = n4 << 2;
        const int64_t rem = idx4 - n4;
        if (base + rem < N) {
            const int64_t i = base + rem;
            float dout = dOut[i];
            float tf = ptx_tanh(to_f32(FG[i]));
            float tm = ptx_tanh(to_f32(MG[i]));
            if (need_dh) dH[i] = from_f32<H_T>(dout * (1.0f - tf));
            if (need_dm) dM[i] = from_f32<M_T>(dout * tm);
            if (need_dfg) dFG[i] = from_f32<G_T>(-dout * to_f32(H_in[i]) * (1.0f - tf * tf));
            if (need_dmg) dMG[i] = from_f32<G_T>(dout * to_f32(M_in[i]) * (1.0f - tm * tm));
        }
    }
}

// ============================================================================
// 6) Raw PTX Inkling2LoopDynamicShortConvolution (k=1..4) Fwd + Atomic-Free Bwd
// ============================================================================

template <int K, int HAS_POS, typename DW_T>
__global__ void __launch_bounds__(128, 4)
inkling2_dyn_sconv_bf16_fwd_kernel(
    const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ StaticW, // [K, D]
    const DW_T* __restrict__ DynW,     // [B, L, num_heads, K]
    const int64_t* __restrict__ Pos,
    __nv_bfloat16* __restrict__ Out,
    int64_t stride_xb, int64_t stride_xl, int64_t stride_pb,
    int L, int D, int num_heads, int head_dim, int num_t_tiles, float inv_scale
) {
    constexpr int TILE_T = 64;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const int head = d / head_dim;

    const int64_t pid_bt = static_cast<int64_t>(blockIdx.y);
    const int64_t b = pid_bt / num_t_tiles;
    const int t_start = static_cast<int>(pid_bt % num_t_tiles) * TILE_T;

    const float sw0 = (K >= 1) ? StaticW[0 * D + d] : 0.0f;
    const float sw1 = (K >= 2) ? StaticW[1 * D + d] : 0.0f;
    const float sw2 = (K >= 3) ? StaticW[2 * D + d] : 0.0f;
    const float sw3 = (K >= 4) ? StaticW[3 * D + d] : 0.0f;

    const __nv_bfloat16* x_base = X + b * stride_xb + d;
    __nv_bfloat16* o_base = Out + b * stride_xb + d;
    const int64_t* p_base = Pos + b * stride_pb;
    const DW_T* dw_b = DynW + b * static_cast<int64_t>(L) * num_heads * K + static_cast<int64_t>(head) * K;
    const int64_t dw_t_stride = static_cast<int64_t>(num_heads) * K;

    auto load1 = [&](int t) -> float {
        return (t >= 0 && t < L) ? __bfloat162float(x_base[static_cast<int64_t>(t) * stride_xl]) : 0.0f;
    };

    float xm3 = (K >= 4) ? load1(t_start - 3) : 0.0f;
    float xm2 = (K >= 3) ? load1(t_start - 2) : 0.0f;
    float xm1 = (K >= 2) ? load1(t_start - 1) : 0.0f;

    for (int dt = 0; dt < TILE_T; ++dt) {
        int t = t_start + dt;
        if (t >= L) break;
        float x0 = load1(t);
        int pos = HAS_POS ? static_cast<int>(p_base[t]) : t;
        const DW_T* dw_t = dw_b + static_cast<int64_t>(t) * dw_t_stride;

        float acc = x0;
        if constexpr (K >= 1) {
            acc += (sw0 + to_f32(dw_t[0])) * x0;
        }
        if constexpr (K >= 2) {
            if (t >= 1 && pos >= 1) acc += (sw1 + to_f32(dw_t[1])) * xm1;
        }
        if constexpr (K >= 3) {
            if (t >= 2 && pos >= 2) acc += (sw2 + to_f32(dw_t[2])) * xm2;
        }
        if constexpr (K >= 4) {
            if (t >= 3 && pos >= 3) acc += (sw3 + to_f32(dw_t[3])) * xm3;
        }
        o_base[static_cast<int64_t>(t) * stride_xl] = __float2bfloat16(acc * inv_scale);

        if constexpr (K >= 4) xm3 = xm2;
        if constexpr (K >= 3) xm2 = xm1;
        if constexpr (K >= 2) xm1 = x0;
    }
}

template <int K, int HAS_POS, typename DW_T>
__global__ void __launch_bounds__(128, 4)
inkling2_dyn_sconv_bf16_bwd_dx_kernel(
    const __nv_bfloat16* __restrict__ dY,
    const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ StaticW,
    const DW_T* __restrict__ DynW,
    const int64_t* __restrict__ Pos,
    __nv_bfloat16* __restrict__ dX,
    float* __restrict__ dStatPart, // [num_bt, K, D]
    int64_t stride_xb, int64_t stride_xl, int64_t stride_pb,
    int L, int D, int num_heads, int head_dim, int num_t_tiles, float inv_scale,
    int need_dx, int need_dstat
) {
    constexpr int TILE_T = 64;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const int head = d / head_dim;

    const int64_t pid_bt = static_cast<int64_t>(blockIdx.y);
    const int64_t b = pid_bt / num_t_tiles;
    const int t_start = static_cast<int>(pid_bt % num_t_tiles) * TILE_T;

    const float sw0 = (K >= 1) ? StaticW[0 * D + d] : 0.0f;
    const float sw1 = (K >= 2) ? StaticW[1 * D + d] : 0.0f;
    const float sw2 = (K >= 3) ? StaticW[2 * D + d] : 0.0f;
    const float sw3 = (K >= 4) ? StaticW[3 * D + d] : 0.0f;

    const __nv_bfloat16* dy_base = dY + b * stride_xb + d;
    const __nv_bfloat16* x_base = X + b * stride_xb + d;
    __nv_bfloat16* dx_base = need_dx ? (dX + b * stride_xb + d) : nullptr;
    const int64_t* p_base = Pos + b * stride_pb;
    const DW_T* dw_b = DynW + b * static_cast<int64_t>(L) * num_heads * K + static_cast<int64_t>(head) * K;
    const int64_t dw_t_stride = static_cast<int64_t>(num_heads) * K;

    auto load_dy = [&](int t) -> float {
        return (t >= 0 && t < L) ? (__bfloat162float(dy_base[static_cast<int64_t>(t) * stride_xl]) * inv_scale) : 0.0f;
    };
    auto load_x = [&](int t) -> float {
        return (t >= 0 && t < L) ? __bfloat162float(x_base[static_cast<int64_t>(t) * stride_xl]) : 0.0f;
    };

    float ds0 = 0.0f, ds1 = 0.0f, ds2 = 0.0f, ds3 = 0.0f;
    for (int dt = 0; dt < TILE_T; ++dt) {
        int t = t_start + dt;
        if (t >= L) break;
        float dy0 = load_dy(t);

        if (need_dx) {
            float acc = dy0;
            if constexpr (K >= 1) {
                acc += dy0 * (sw0 + to_f32(dw_b[static_cast<int64_t>(t) * dw_t_stride + 0]));
            }
            if constexpr (K >= 2) {
                int tf = t + 1;
                if (tf < L) {
                    int pf = HAS_POS ? static_cast<int>(p_base[tf]) : tf;
                    if (pf >= 1) acc += load_dy(tf) * (sw1 + to_f32(dw_b[static_cast<int64_t>(tf) * dw_t_stride + 1]));
                }
            }
            if constexpr (K >= 3) {
                int tf = t + 2;
                if (tf < L) {
                    int pf = HAS_POS ? static_cast<int>(p_base[tf]) : tf;
                    if (pf >= 2) acc += load_dy(tf) * (sw2 + to_f32(dw_b[static_cast<int64_t>(tf) * dw_t_stride + 2]));
                }
            }
            if constexpr (K >= 4) {
                int tf = t + 3;
                if (tf < L) {
                    int pf = HAS_POS ? static_cast<int>(p_base[tf]) : tf;
                    if (pf >= 3) acc += load_dy(tf) * (sw3 + to_f32(dw_b[static_cast<int64_t>(tf) * dw_t_stride + 3]));
                }
            }
            dx_base[static_cast<int64_t>(t) * stride_xl] = __float2bfloat16(acc);
        }

        if (need_dstat) {
            int pos = HAS_POS ? static_cast<int>(p_base[t]) : t;
            if constexpr (K >= 1) ds0 += dy0 * load_x(t);
            if constexpr (K >= 2) if (t >= 1 && pos >= 1) ds1 += dy0 * load_x(t - 1);
            if constexpr (K >= 3) if (t >= 2 && pos >= 2) ds2 += dy0 * load_x(t - 2);
            if constexpr (K >= 4) if (t >= 3 && pos >= 3) ds3 += dy0 * load_x(t - 3);
        }
    }

    if (need_dstat) {
        float* dsp = dStatPart + pid_bt * (static_cast<int64_t>(K) * D) + d;
        if constexpr (K >= 1) dsp[0 * D] = ds0;
        if constexpr (K >= 2) dsp[1 * D] = ds1;
        if constexpr (K >= 3) dsp[2 * D] = ds2;
        if constexpr (K >= 4) dsp[3 * D] = ds3;
    }
}

template <int K, int HAS_POS, typename DW_T>
__global__ void __launch_bounds__(256, 4)
inkling2_dyn_sconv_bf16_bwd_ddyn_kernel(
    const __nv_bfloat16* __restrict__ dY,
    const __nv_bfloat16* __restrict__ X,
    const int64_t* __restrict__ Pos,
    DW_T* __restrict__ dDynW, // [B, L, num_heads, K]
    int64_t stride_xb, int64_t stride_xl, int64_t stride_pb,
    int B, int L, int num_heads, int head_dim, float inv_scale
) {
    // 1 warp (32 lanes) per (b, t, head) -> 8 warps per CTA, 0 atomics, 0 spills!
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int64_t bth = static_cast<int64_t>(blockIdx.x) * 8 + warp_id;
    const int64_t total_bth = static_cast<int64_t>(B) * L * num_heads;
    if (bth >= total_bth) return;

    const int head = static_cast<int>(bth % num_heads);
    const int64_t bt = bth / num_heads;
    const int t = static_cast<int>(bt % L);
    const int64_t b = bt / L;

    const int pos = HAS_POS ? static_cast<int>(Pos[b * stride_pb + t]) : t;
    const int d_off = head * head_dim;
    const __nv_bfloat16* dy_row = dY + b * stride_xb + static_cast<int64_t>(t) * stride_xl + d_off;
    const __nv_bfloat16* x_b = X + b * stride_xb + d_off;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int hd = lane_id; hd < head_dim; hd += 32) {
        float dyv = __bfloat162float(dy_row[hd]) * inv_scale;
        if constexpr (K >= 1) a0 += dyv * __bfloat162float(x_b[static_cast<int64_t>(t) * stride_xl + hd]);
        if constexpr (K >= 2) if (t >= 1 && pos >= 1) a1 += dyv * __bfloat162float(x_b[static_cast<int64_t>(t - 1) * stride_xl + hd]);
        if constexpr (K >= 3) if (t >= 2 && pos >= 2) a2 += dyv * __bfloat162float(x_b[static_cast<int64_t>(t - 2) * stride_xl + hd]);
        if constexpr (K >= 4) if (t >= 3 && pos >= 3) a3 += dyv * __bfloat162float(x_b[static_cast<int64_t>(t - 3) * stride_xl + hd]);
    }

    if constexpr (K >= 1) a0 = warp_sum(a0);
    if constexpr (K >= 2) a1 = warp_sum(a1);
    if constexpr (K >= 3) a2 = warp_sum(a2);
    if constexpr (K >= 4) a3 = warp_sum(a3);

    if (lane_id == 0) {
        DW_T* out_p = dDynW + bth * K;
        if constexpr (K >= 1) out_p[0] = from_f32<DW_T>(a0);
        if constexpr (K >= 2) out_p[1] = from_f32<DW_T>(a1);
        if constexpr (K >= 3) out_p[2] = from_f32<DW_T>(a2);
        if constexpr (K >= 4) out_p[3] = from_f32<DW_T>(a3);
    }
}

// ============================================================================
// 7) Raw PTX Warp-Register Inkling2 TopKRouter (E=128, top_k=8, 0 spills, 0 atomics)
// ============================================================================

__global__ void __launch_bounds__(256, 4)
inkling2_router_topk128_fwd_sm90_kernel(
    const float* __restrict__ Logits, // [T, 128]
    const float* __restrict__ Bias,   // [128] or nullptr
    int64_t* __restrict__ TopkIdx,    // [T, 8]
    float* __restrict__ TopkScores,   // [T, 8]
    float* __restrict__ TopkWeights,  // [T, 8]
    int64_t T,
    int has_bias,
    float route_scale,
    float norm_eps
) {
    // 1 warp (32 lanes) per token -> 4 experts per lane in registers, 8 tokens per CTA!
    __shared__ int s_idx[8][8];
    __shared__ float s_sc[8][8];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t tok = static_cast<int64_t>(blockIdx.x) * 8 + warp_id;
    if (tok >= T) return;

    const float* row = Logits + tok * 128;
    float s0 = ptx_sigmoid(row[lane + 0]);
    float s1 = ptx_sigmoid(row[lane + 32]);
    float s2 = ptx_sigmoid(row[lane + 64]);
    float s3 = ptx_sigmoid(row[lane + 96]);

    float sel0 = has_bias ? (s0 + Bias[lane + 0]) : s0;
    float sel1 = has_bias ? (s1 + Bias[lane + 32]) : s1;
    float sel2 = has_bias ? (s2 + Bias[lane + 64]) : s2;
    float sel3 = has_bias ? (s3 + Bias[lane + 96]) : s3;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        // Local best among 4 register slots (deterministic tie-break: smaller expert index wins)
        float b_sel = sel0;
        int b_idx = lane;
        float b_sc = s0;

        if (sel1 > b_sel) { b_sel = sel1; b_idx = lane + 32; b_sc = s1; }
        if (sel2 > b_sel) { b_sel = sel2; b_idx = lane + 64; b_sc = s2; }
        if (sel3 > b_sel) { b_sel = sel3; b_idx = lane + 96; b_sc = s3; }

        // Warp-wide deterministic argmax across 32 lanes
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float o_sel = __shfl_xor_sync(0xffffffffu, b_sel, off);
            int o_idx = __shfl_xor_sync(0xffffffffu, b_idx, off);
            float o_sc = __shfl_xor_sync(0xffffffffu, b_sc, off);
            if ((o_sel > b_sel) || (o_sel == b_sel && o_idx < b_idx)) {
                b_sel = o_sel;
                b_idx = o_idx;
                b_sc = o_sc;
            }
        }

        if (lane == 0) {
            s_idx[warp_id][k] = b_idx;
            s_sc[warp_id][k] = b_sc;
        }
        // Mask out winning slot in owning lane
        if (b_idx == lane) sel0 = -INFINITY;
        else if (b_idx == lane + 32) sel1 = -INFINITY;
        else if (b_idx == lane + 64) sel2 = -INFINITY;
        else if (b_idx == lane + 96) sel3 = -INFINITY;
    }

    __syncwarp();
    if (lane < 8) {
        float sum_s = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum_s += s_sc[warp_id][k];
        float inv_z = __fdividef(route_scale, sum_s + norm_eps);
        float sc = s_sc[warp_id][lane];
        TopkIdx[tok * 8 + lane] = static_cast<int64_t>(s_idx[warp_id][lane]);
        TopkScores[tok * 8 + lane] = sc;
        TopkWeights[tok * 8 + lane] = sc * inv_z;
    }
}

__global__ void __launch_bounds__(256, 4)
inkling2_router_topk128_bwd_sm90_kernel(
    const float* __restrict__ GradW,       // [T, 8]
    const int64_t* __restrict__ TopkIdx,   // [T, 8]
    const float* __restrict__ TopkScores,  // [T, 8]
    const float* __restrict__ TopkWeights, // [T, 8]
    float* __restrict__ GradLogits,        // [T, E] (pre-zeroed)
    int64_t T, int64_t E,
    float route_scale, float norm_eps
) {
    const int64_t tok = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tok >= T) return;

    float sum_s = 0.0f;
    float dot = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        sum_s += TopkScores[tok * 8 + k];
        dot += GradW[tok * 8 + k] * TopkWeights[tok * 8 + k];
    }
    const float inv_z = __fdividef(1.0f, sum_s + norm_eps);
    float* gl_row = GradLogits + tok * E;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int64_t idx = TopkIdx[tok * 8 + k];
        float s = TopkScores[tok * 8 + k];
        float gs = (route_scale * GradW[tok * 8 + k] - dot) * inv_z;
        gl_row[idx] = gs * s * (1.0f - s);
    }
}

// ============================================================================
// 8) Raw PTX Zero-Triton MoE Counting Route Sort (E <= 512, top_k <= 16, 0 spills)
// ============================================================================

__global__ void __launch_bounds__(256, 4)
inkling2_route_hist_sm90_kernel(
    const int64_t* __restrict__ Experts,
    int32_t* __restrict__ Hist,
    int64_t n_rows, int top_k, int E
) {
    __shared__ int32_t s_hist[512];
    const int tid = threadIdx.x;
    for (int e = tid; e < E; e += 256) s_hist[e] = 0;
    __syncthreads();

    const int64_t row_start = static_cast<int64_t>(blockIdx.x) * 64;
    const int64_t rem_rows = n_rows - row_start;
    const int rows_here = (rem_rows < 64) ? static_cast<int>(rem_rows) : 64;
    const int num_slots = rows_here * top_k;
    const int64_t base_slot = row_start * top_k;
    for (int s = tid; s < num_slots; s += 256) {
        int64_t e = Experts[base_slot + s];
        if (e >= 0 && e < E) {
            atomicAdd(&s_hist[static_cast<int>(e)], 1);
        }
    }
    __syncthreads();
    int32_t* out_h = Hist + static_cast<int64_t>(blockIdx.x) * E;
    for (int e = tid; e < E; e += 256) out_h[e] = s_hist[e];
}

__global__ void __launch_bounds__(512, 1)
inkling2_route_scan_sm90_kernel(
    const int32_t* __restrict__ Hist,
    int32_t* __restrict__ Offs,
    int32_t* __restrict__ BlockOffs,
    int32_t* __restrict__ Ok,
    int n_blocks, int E, int64_t n_valid
) {
    __shared__ int32_t s_tot[512];
    const int tid = threadIdx.x;
    int32_t total = 0;
    if (tid < E) {
        for (int b = 0; b < n_blocks; ++b) {
            total += Hist[static_cast<int64_t>(b) * E + tid];
        }
    }
    s_tot[tid] = total;
    __syncthreads();

    // Deterministic 512-wide Hillis-Steele inclusive prefix sum in SMEM
    for (int stride = 1; stride < 512; stride <<= 1) {
        int32_t v = (tid >= stride) ? s_tot[tid - stride] : 0;
        __syncthreads();
        s_tot[tid] += v;
        __syncthreads();
    }

    if (tid < E) {
        int32_t end_e = s_tot[tid];
        Offs[tid] = end_e;
        int32_t run = end_e - total;
        for (int b = 0; b < n_blocks; ++b) {
            BlockOffs[static_cast<int64_t>(b) * E + tid] = run;
            run += Hist[static_cast<int64_t>(b) * E + tid];
        }
    }
    if (tid == 0) {
        int32_t grand = (E > 0) ? s_tot[E - 1] : 0;
        Ok[0] = (static_cast<int64_t>(grand) == n_valid) ? 1 : 0;
    }
}

template <typename W_T>
__global__ void __launch_bounds__(256, 2)
inkling2_route_place_sm90_kernel(
    const int64_t* __restrict__ Experts,
    const W_T* __restrict__ Weights,
    const int32_t* __restrict__ BlockOffs,
    int32_t* __restrict__ Dest,
    int64_t* __restrict__ SortedTok,
    W_T* __restrict__ SortedW,
    int64_t* __restrict__ SortedExp,
    int64_t* __restrict__ InvMap,
    int64_t n_rows, int top_k, int E, int32_t n_valid
) {
    __shared__ int32_t s_exp[1024];
    __shared__ int32_t s_dest[1024];

    const int tid = threadIdx.x;
    const int64_t row_start = static_cast<int64_t>(blockIdx.x) * 64;
    const int64_t rem_rows = n_rows - row_start;
    const int rows_here = (rem_rows < 64) ? static_cast<int>(rem_rows) : 64;
    const int num_slots = rows_here * top_k;
    const int64_t base_slot = row_start * top_k;

    for (int s = tid; s < num_slots; s += 256) {
        int64_t e = Experts[base_slot + s];
        s_exp[s] = (e >= 0 && e < E) ? static_cast<int32_t>(e) : -1;
        s_dest[s] = n_valid;
    }
    __syncthreads();

    // Zero-atomic, 100% slot-order stable placement: thread e owns expert e exclusively
    const int32_t* bo = BlockOffs + static_cast<int64_t>(blockIdx.x) * E;
    for (int e = tid; e < E; e += 256) {
        int32_t pos = bo[e];
        for (int s = 0; s < num_slots; ++s) {
            if (s_exp[s] == e) {
                int64_t r = row_start + (s / top_k);
                int64_t g_slot = base_slot + s;
                if (pos < n_valid) {
                    s_dest[s] = pos;
                    SortedTok[pos] = r;
                    SortedW[pos] = Weights[g_slot];
                    SortedExp[pos] = static_cast<int64_t>(e);
                }
                ++pos;
            }
        }
    }
    __syncthreads();

    // Store raw slot -> sorted_pos map for backward
    for (int s = tid; s < num_slots; s += 256) {
        Dest[base_slot + s] = s_dest[s];
    }
    __syncthreads();

    // Sort each row's top_k destinations ascending in-place in SMEM -> 0 B register spills!
    if (tid < rows_here) {
        int32_t* row_d = s_dest + tid * top_k;
        for (int i = 1; i < top_k; ++i) {
            int32_t key = row_d[i];
            int j = i - 1;
            while (j >= 0 && row_d[j] > key) {
                row_d[j + 1] = row_d[j];
                --j;
            }
            row_d[j + 1] = key;
        }
        int64_t* im_row = InvMap + (row_start + tid) * top_k;
        for (int k = 0; k < top_k; ++k) {
            im_row[k] = static_cast<int64_t>(row_d[k]);
        }
    }
}

template <typename W_T>
__global__ void __launch_bounds__(256, 4)
inkling2_route_sort_bwd_sm90_kernel(
    const W_T* __restrict__ GradSortedW,
    const int32_t* __restrict__ Dest,
    W_T* __restrict__ GradW,
    int64_t n_slots, int32_t n_valid
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_slots) return;
    int32_t d = Dest[idx];
    GradW[idx] = (d < n_valid) ? GradSortedW[d] : from_f32<W_T>(0.0f);
}

} // anonymous namespace

// ============================================================================
// C++ Launch Wrappers
// ============================================================================

std::vector<torch::Tensor> inkling2_rel_flash_fwd_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor bias, torch::Tensor sinks_3d,
    torch::Tensor first_i32, torch::Tensor valid_kv_i32,
    bool has_pad_mask, double sm_scale_log2
) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == torch::kBFloat16, "BF16 CUDA required");
    const int64_t B = q.size(0), H_Q = q.size(1), S = q.size(2), D = q.size(3);
    const int64_t H_KV = k.size(1), E = bias.size(3);
    TORCH_CHECK(D == 128, "Hopper sm_90a WGMMA kernel requires D=128");

    auto out_bshd = torch::empty({B, S, H_Q, D}, q.options());
    auto lse_tot_2 = torch::empty({B, H_Q, S}, q.options().dtype(torch::kFloat32));

    constexpr int kFwdSmem = 93184;
    static_assert(kFwdSmem <= kHopperMaxSmem, "SMEM exceeds 228 KB");
    INK2_CUDA_CHECK(cudaFuncSetAttribute(
        inkling2_rel_flash_fwd_sm90_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kFwdSmem
    ));

    dim3 grid(static_cast<unsigned>((S + 63) / 64), static_cast<unsigned>(B * H_Q));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    inkling2_rel_flash_fwd_sm90_kernel<<<grid, 128, kFwdSmem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(sinks_3d.data_ptr<at::BFloat16>()),
        first_i32.data_ptr<int32_t>(),
        valid_kv_i32.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out_bshd.data_ptr<at::BFloat16>()),
        lse_tot_2.data_ptr<float>(),
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        bias.stride(0), bias.stride(1), bias.stride(2),
        sinks_3d.stride(0), sinks_3d.stride(1), sinks_3d.stride(2),
        first_i32.stride(0), valid_kv_i32.stride(0),
        out_bshd.stride(0), out_bshd.stride(1), out_bshd.stride(2),
        lse_tot_2.stride(0), lse_tot_2.stride(1),
        static_cast<int>(S), static_cast<int>(H_Q), static_cast<int>(H_Q / H_KV), static_cast<int>(E),
        static_cast<float>(sm_scale_log2),
        has_pad_mask ? 1 : 0
    );
    INK2_CUDA_CHECK(cudaGetLastError());
    return {out_bshd, lse_tot_2};
}

std::vector<torch::Tensor> inkling2_rel_flash_bwd_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor bias, torch::Tensor sinks_3d,
    torch::Tensor first_i32, torch::Tensor valid_kv_i32,
    torch::Tensor out_bshd, torch::Tensor lse_tot_2, torch::Tensor dout_bshd,
    bool has_pad_mask, bool has_window, int64_t window_span,
    bool need_dbias, bool no_restart_full_doc,
    double sm_scale, double sm_scale_log2
) {
    const int64_t B = q.size(0), H_Q = q.size(1), S = q.size(2), D = q.size(3);
    const int64_t H_KV = k.size(1), E = bias.size(3);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto delta = torch::empty_like(lse_tot_2);
    auto dsink = torch::empty_like(sinks_3d);

    // 1) Prep delta & dSink
    dim3 grid_prep(static_cast<unsigned>((S + 7) / 8), static_cast<unsigned>(B * H_Q));
    inkling2_rel_bwd_prep_dsink_sm90_kernel<<<grid_prep, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(out_bshd.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(dout_bshd.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(sinks_3d.data_ptr<at::BFloat16>()),
        lse_tot_2.data_ptr<float>(),
        delta.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(dsink.data_ptr<at::BFloat16>()),
        out_bshd.stride(0), out_bshd.stride(1), out_bshd.stride(2),
        dout_bshd.stride(0), dout_bshd.stride(1), dout_bshd.stride(2),
        sinks_3d.stride(0), sinks_3d.stride(1), sinks_3d.stride(2),
        lse_tot_2.stride(0), lse_tot_2.stride(1),
        dsink.stride(0), dsink.stride(1), dsink.stride(2),
        static_cast<int>(S), static_cast<int>(H_Q)
    );
    INK2_CUDA_CHECK(cudaGetLastError());

    // Allocate dQ, dK, dV, dBias matching caller layouts
    auto alloc_like = [](const torch::Tensor& t) {
        if (t.stride(1) == t.size(3) && t.stride(2) >= t.size(1) * t.size(3)) {
            return torch::empty({t.size(0), t.size(2), t.size(1), t.size(3)}, t.options()).transpose(1, 2);
        }
        return torch::empty({t.size(0), t.size(1), t.size(2), t.size(3)}, t.options());
    };
    auto dq = alloc_like(q);
    auto dk = alloc_like(k);
    auto dv = alloc_like(v);
    torch::Tensor dbias;
    if (need_dbias) {
        dbias = alloc_like(bias);
        bool can_partial_zero = no_restart_full_doc && !has_pad_mask && (!has_window || window_span >= E - 1);
        if (can_partial_zero) {
            int64_t head_rows = std::min(S, E - 1);
            if (head_rows > 0) dbias.slice(2, 0, head_rows).zero_();
        } else {
            dbias.zero_();
        }
    } else {
        dbias = bias;
    }

    // 2) dQ & dBias (107 KB <= 113 KB -> 2 CTAs/SM!)
    constexpr int kBwdDqSmem = 109568;
    static_assert(kBwdDqSmem <= kHopperMaxSmem, "SMEM exceeds 228 KB");
    INK2_CUDA_CHECK(cudaFuncSetAttribute(
        inkling2_rel_bwd_dq_dbias_sm90_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kBwdDqSmem
    ));
    dim3 grid_dq(static_cast<unsigned>((S + 63) / 64), static_cast<unsigned>(B * H_Q));
    inkling2_rel_bwd_dq_dbias_sm90_kernel<<<grid_dq, 128, kBwdDqSmem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(dout_bshd.data_ptr<at::BFloat16>()),
        first_i32.data_ptr<int32_t>(),
        valid_kv_i32.data_ptr<int32_t>(),
        lse_tot_2.data_ptr<float>(),
        delta.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(dq.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(dbias.data_ptr<at::BFloat16>()),
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        bias.stride(0), bias.stride(1), bias.stride(2),
        dout_bshd.stride(0), dout_bshd.stride(1), dout_bshd.stride(2),
        first_i32.stride(0), valid_kv_i32.stride(0),
        lse_tot_2.stride(0), lse_tot_2.stride(1),
        dq.stride(0), dq.stride(1), dq.stride(2),
        dbias.stride(0), dbias.stride(1), dbias.stride(2),
        static_cast<int>(S), static_cast<int>(H_Q), static_cast<int>(H_Q / H_KV), static_cast<int>(E),
        static_cast<float>(sm_scale), static_cast<float>(sm_scale_log2),
        has_pad_mask ? 1 : 0, need_dbias ? 1 : 0
    );
    INK2_CUDA_CHECK(cudaGetLastError());

    // 3) dK & dV (107 KB <= 113 KB -> 2 CTAs/SM!)
    constexpr int kBwdDkvSmem = 109568;
    static_assert(kBwdDkvSmem <= kHopperMaxSmem, "SMEM exceeds 228 KB");
    INK2_CUDA_CHECK(cudaFuncSetAttribute(
        inkling2_rel_bwd_dkdv_sm90_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kBwdDkvSmem
    ));
    dim3 grid_dkv(static_cast<unsigned>((S + 63) / 64), static_cast<unsigned>(B * H_KV));
    inkling2_rel_bwd_dkdv_sm90_kernel<<<grid_dkv, 128, kBwdDkvSmem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(dout_bshd.data_ptr<at::BFloat16>()),
        first_i32.data_ptr<int32_t>(),
        valid_kv_i32.data_ptr<int32_t>(),
        lse_tot_2.data_ptr<float>(),
        delta.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(dk.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(dv.data_ptr<at::BFloat16>()),
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        bias.stride(0), bias.stride(1), bias.stride(2),
        dout_bshd.stride(0), dout_bshd.stride(1), dout_bshd.stride(2),
        first_i32.stride(0), valid_kv_i32.stride(0),
        lse_tot_2.stride(0), lse_tot_2.stride(1),
        dk.stride(0), dk.stride(1), dk.stride(2),
        dv.stride(0), dv.stride(1), dv.stride(2),
        static_cast<int>(S), static_cast<int>(H_KV), static_cast<int>(H_Q / H_KV), static_cast<int>(E),
        has_window ? 1 : 0, static_cast<int>(window_span),
        static_cast<float>(sm_scale), static_cast<float>(sm_scale_log2),
        has_pad_mask ? 1 : 0
    );
    INK2_CUDA_CHECK(cudaGetLastError());
    return {dq, dk, dv, dbias, dsink};
}

torch::Tensor inkling2_sconv_fwd_cuda(
    torch::Tensor x, torch::Tensor w_dk, torch::Tensor bias, torch::Tensor pos_ids,
    bool has_bias, bool has_pos, double inv_scale
) {
    const int64_t B = x.size(0), L = x.size(1), D = x.size(2), K = w_dk.size(1);
    TORCH_CHECK(K >= 1 && K <= 4 && (D % 8) == 0 && x.scalar_type() == torch::kBFloat16, "BF16 D%8==0 K in 1..4");
    auto out = torch::empty_like(x);
    const int num_t_tiles = static_cast<int>((L + 63) / 64);
    const int64_t stride_pb = (has_pos && pos_ids.size(0) > 1) ? pos_ids.stride(0) : 0;
    dim3 grid(static_cast<unsigned>(((D / 8) + 127) / 128), static_cast<unsigned>(B * num_t_tiles));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto launch = [&](auto k_tag, auto b_tag, auto p_tag) {
        constexpr int KC = decltype(k_tag)::value;
        constexpr int HB = decltype(b_tag)::value;
        constexpr int HP = decltype(p_tag)::value;
        inkling2_sconv_bf16_fwd_vec8_kernel<KC, HB, HP><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(w_dk.data_ptr<at::BFloat16>()),
            has_bias ? reinterpret_cast<const __nv_bfloat16*>(bias.data_ptr<at::BFloat16>()) : nullptr,
            has_pos ? pos_ids.data_ptr<int64_t>() : nullptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            x.stride(0), x.stride(1), stride_pb,
            static_cast<int>(L), static_cast<int>(D), num_t_tiles, static_cast<float>(inv_scale)
        );
    };

    #define DISPATCH_SCONV_FWD(KV)                                                          \
        if (has_bias && has_pos)       launch(std::integral_constant<int, KV>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}); \
        else if (has_bias && !has_pos) launch(std::integral_constant<int, KV>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{}); \
        else if (!has_bias && has_pos) launch(std::integral_constant<int, KV>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}); \
        else                           launch(std::integral_constant<int, KV>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});

    if (K == 4) { DISPATCH_SCONV_FWD(4) }
    else if (K == 3) { DISPATCH_SCONV_FWD(3) }
    else if (K == 2) { DISPATCH_SCONV_FWD(2) }
    else { DISPATCH_SCONV_FWD(1) }
    #undef DISPATCH_SCONV_FWD
    INK2_CUDA_CHECK(cudaGetLastError());
    return out;
}

std::vector<torch::Tensor> inkling2_sconv_bwd_cuda(
    torch::Tensor dy, torch::Tensor x, torch::Tensor w_dk, torch::Tensor pos_ids,
    bool has_bias, bool has_pos, double inv_scale
) {
    const int64_t B = x.size(0), L = x.size(1), D = x.size(2), K = w_dk.size(1);
    const int num_t_tiles = static_cast<int>((L + 63) / 64);
    const int64_t num_bt = B * num_t_tiles;
    const int64_t stride_pb = (has_pos && pos_ids.size(0) > 1) ? pos_ids.stride(0) : 0;
    auto dx = torch::empty_like(x);
    auto dw_part = torch::empty({num_bt, D, K}, x.options().dtype(torch::kFloat32));
    auto db_part = has_bias ? torch::empty({num_bt, D}, x.options().dtype(torch::kFloat32)) : dw_part;

    dim3 grid(static_cast<unsigned>(((D / 8) + 127) / 128), static_cast<unsigned>(num_bt));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto launch = [&](auto k_tag, auto b_tag, auto p_tag) {
        constexpr int KC = decltype(k_tag)::value;
        constexpr int HB = decltype(b_tag)::value;
        constexpr int HP = decltype(p_tag)::value;
        inkling2_sconv_bf16_bwd_vec8_kernel<KC, HB, HP><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(w_dk.data_ptr<at::BFloat16>()),
            has_pos ? pos_ids.data_ptr<int64_t>() : nullptr,
            reinterpret_cast<__nv_bfloat16*>(dx.data_ptr<at::BFloat16>()),
            dw_part.data_ptr<float>(),
            db_part.data_ptr<float>(),
            x.stride(0), x.stride(1), stride_pb,
            static_cast<int>(L), static_cast<int>(D), num_t_tiles, static_cast<float>(inv_scale)
        );
    };

    #define DISPATCH_SCONV_BWD(KV)                                                          \
        if (has_bias && has_pos)       launch(std::integral_constant<int, KV>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{}); \
        else if (has_bias && !has_pos) launch(std::integral_constant<int, KV>{}, std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{}); \
        else if (!has_bias && has_pos) launch(std::integral_constant<int, KV>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}); \
        else                           launch(std::integral_constant<int, KV>{}, std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});

    if (K == 4) { DISPATCH_SCONV_BWD(4) }
    else if (K == 3) { DISPATCH_SCONV_BWD(3) }
    else if (K == 2) { DISPATCH_SCONV_BWD(2) }
    else { DISPATCH_SCONV_BWD(1) }
    #undef DISPATCH_SCONV_BWD
    INK2_CUDA_CHECK(cudaGetLastError());
    return {dx, dw_part, db_part};
}

std::vector<torch::Tensor> inkling2_block_attn_res_fwd_cuda(
    torch::Tensor block_states, torch::Tensor partial_states,
    torch::Tensor queries, torch::Tensor norm_weight,
    bool has_norm_w, double eps
) {
    const int64_t M = partial_states.size(0), D = partial_states.size(1);
    const int N_FIN = static_cast<int>(block_states.size(1));
    const int N_TOTAL = N_FIN + 1;
    const int Q = static_cast<int>(queries.size(0));
    auto rstd = torch::empty({M, N_TOTAL}, partial_states.options().dtype(torch::kFloat32));
    auto lse2 = torch::empty({M, Q}, partial_states.options().dtype(torch::kFloat32));
    auto scores = torch::empty({M, N_TOTAL, Q}, partial_states.options().dtype(torch::kFloat32));
    auto out = torch::empty({M, Q, D}, partial_states.options().dtype(torch::kFloat32));
    const int64_t stride_bm = block_states.numel() > 0 ? block_states.stride(0) : 0;
    const int64_t stride_bn = block_states.numel() > 0 ? block_states.stride(1) : 0;
    const float scale = 1.0f / sqrtf(static_cast<float>(D));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    bool bs_bf16 = (block_states.scalar_type() == torch::kBFloat16);
    bool ps_bf16 = (partial_states.scalar_type() == torch::kBFloat16);
    const float* nw_ptr = has_norm_w ? norm_weight.data_ptr<float>() : nullptr;
    const bool fast_q_ok = ((D & 7) == 0)
        && ((stride_bm & 7) == 0) && ((stride_bn & 7) == 0) && ((partial_states.stride(0) & 7) == 0)
        && (Q == 1 || Q == 2 || Q == 4)
        && (block_states.numel() == 0 || (reinterpret_cast<uintptr_t>(block_states.data_ptr()) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(partial_states.data_ptr()) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(queries.data_ptr()) & 15u) == 0u)
        && (!has_norm_w || (reinterpret_cast<uintptr_t>(nw_ptr) & 15u) == 0u);

    auto launch_fwd_fast = [&](auto bs_tag, auto ps_tag, const auto* bs_p, const auto* ps_p, int64_t sbm, int64_t sbn, int64_t spm) {
        using BT = decltype(bs_tag);
        using PT = decltype(ps_tag);
        if (Q == 1) {
            inkling2_block_attn_res_fwd_q_sm90_kernel<BT, PT, 1><<<static_cast<unsigned>(M), 256, 0, stream>>>(
                bs_p, ps_p, queries.data_ptr<float>(), nw_ptr,
                rstd.data_ptr<float>(), lse2.data_ptr<float>(), scores.data_ptr<float>(), out.data_ptr<float>(),
                M, N_FIN, N_TOTAL, static_cast<int>(D), sbm, sbn, spm, static_cast<float>(eps), scale, has_norm_w ? 1 : 0);
        } else if (Q == 2) {
            inkling2_block_attn_res_fwd_q_sm90_kernel<BT, PT, 2><<<static_cast<unsigned>(M), 256, 0, stream>>>(
                bs_p, ps_p, queries.data_ptr<float>(), nw_ptr,
                rstd.data_ptr<float>(), lse2.data_ptr<float>(), scores.data_ptr<float>(), out.data_ptr<float>(),
                M, N_FIN, N_TOTAL, static_cast<int>(D), sbm, sbn, spm, static_cast<float>(eps), scale, has_norm_w ? 1 : 0);
        } else {
            inkling2_block_attn_res_fwd_q_sm90_kernel<BT, PT, 4><<<static_cast<unsigned>(M), 256, 0, stream>>>(
                bs_p, ps_p, queries.data_ptr<float>(), nw_ptr,
                rstd.data_ptr<float>(), lse2.data_ptr<float>(), scores.data_ptr<float>(), out.data_ptr<float>(),
                M, N_FIN, N_TOTAL, static_cast<int>(D), sbm, sbn, spm, static_cast<float>(eps), scale, has_norm_w ? 1 : 0);
        }
    };

    if (bs_bf16 && !ps_bf16) {
        const auto* bs_p = reinterpret_cast<const __nv_bfloat16*>(block_states.data_ptr<at::BFloat16>());
        const float* ps_p = partial_states.data_ptr<float>();
        if (fast_q_ok) {
            launch_fwd_fast(__nv_bfloat16{}, float{}, bs_p, ps_p, stride_bm, stride_bn, partial_states.stride(0));
        } else {
            inkling2_block_attn_res_fwd_sm90_kernel<__nv_bfloat16, float><<<static_cast<unsigned>(M), 256, 0, stream>>>(
                bs_p, ps_p, queries.data_ptr<float>(), nw_ptr,
                rstd.data_ptr<float>(), lse2.data_ptr<float>(), scores.data_ptr<float>(), out.data_ptr<float>(),
                M, N_FIN, N_TOTAL, Q, static_cast<int>(D), stride_bm, stride_bn, partial_states.stride(0),
                static_cast<float>(eps), scale, has_norm_w ? 1 : 0
            );
        }
    } else if (bs_bf16 && ps_bf16) {
        const auto* bs_p = reinterpret_cast<const __nv_bfloat16*>(block_states.data_ptr<at::BFloat16>());
        const auto* ps_p = reinterpret_cast<const __nv_bfloat16*>(partial_states.data_ptr<at::BFloat16>());
        if (fast_q_ok) {
            launch_fwd_fast(__nv_bfloat16{}, __nv_bfloat16{}, bs_p, ps_p, stride_bm, stride_bn, partial_states.stride(0));
        } else {
            inkling2_block_attn_res_fwd_sm90_kernel<__nv_bfloat16, __nv_bfloat16><<<static_cast<unsigned>(M), 256, 0, stream>>>(
                bs_p, ps_p, queries.data_ptr<float>(), nw_ptr,
                rstd.data_ptr<float>(), lse2.data_ptr<float>(), scores.data_ptr<float>(), out.data_ptr<float>(),
                M, N_FIN, N_TOTAL, Q, static_cast<int>(D), stride_bm, stride_bn, partial_states.stride(0),
                static_cast<float>(eps), scale, has_norm_w ? 1 : 0
            );
        }
    } else {
        auto bs_f = block_states.to(torch::kFloat32).contiguous();
        auto ps_f = partial_states.to(torch::kFloat32).contiguous();
        int64_t sbm = bs_f.numel() > 0 ? bs_f.stride(0) : 0;
        int64_t sbn = bs_f.numel() > 0 ? bs_f.stride(1) : 0;
        if (fast_q_ok) {
            launch_fwd_fast(float{}, float{}, bs_f.data_ptr<float>(), ps_f.data_ptr<float>(), sbm, sbn, ps_f.stride(0));
        } else {
            inkling2_block_attn_res_fwd_sm90_kernel<float, float><<<static_cast<unsigned>(M), 256, 0, stream>>>(
                bs_f.data_ptr<float>(), ps_f.data_ptr<float>(),
                queries.data_ptr<float>(), nw_ptr,
                rstd.data_ptr<float>(), lse2.data_ptr<float>(), scores.data_ptr<float>(), out.data_ptr<float>(),
                M, N_FIN, N_TOTAL, Q, static_cast<int>(D), sbm, sbn, ps_f.stride(0),
                static_cast<float>(eps), scale, has_norm_w ? 1 : 0
            );
        }
    }
    INK2_CUDA_CHECK(cudaGetLastError());
    return {out, rstd, lse2, scores};
}

std::vector<torch::Tensor> inkling2_block_attn_res_bwd_cuda(
    torch::Tensor block_states, torch::Tensor partial_states,
    torch::Tensor queries, torch::Tensor norm_weight,
    torch::Tensor dout, torch::Tensor rstd, torch::Tensor lse2, torch::Tensor scores,
    bool has_norm_w, bool need_dblock, bool need_dpartial, bool need_dq, bool need_dnw
) {
    const int64_t M = partial_states.size(0), D = partial_states.size(1);
    const int N_FIN = static_cast<int>(block_states.size(1));
    const int N_TOTAL = N_FIN + 1;
    const int Q = static_cast<int>(queries.size(0));
    const float scale = 1.0f / sqrtf(static_cast<float>(D));
    const int64_t stride_bm = block_states.numel() > 0 ? block_states.stride(0) : 0;
    const int64_t stride_bn = block_states.numel() > 0 ? block_states.stride(1) : 0;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    auto d_bs = need_dblock ? torch::empty_like(block_states) : torch::empty({0}, block_states.options());
    auto d_ps = need_dpartial ? torch::empty_like(partial_states) : torch::empty({0}, partial_states.options());
    const float* nw_ptr = has_norm_w ? norm_weight.data_ptr<float>() : nullptr;
    bool bs_bf16 = (block_states.scalar_type() == torch::kBFloat16);
    bool ps_bf16 = (partial_states.scalar_type() == torch::kBFloat16);

    // Single-pass fused backward for frozen queries/norm (100% of LoRA path: 0 global dS/MeanDyY, 128-bit load8/store8!)
    const bool fused_dx_ok = (!need_dq && !need_dnw)
        && ((D & 7) == 0)
        && ((stride_bm & 7) == 0) && ((stride_bn & 7) == 0) && ((partial_states.stride(0) & 7) == 0)
        && (Q == 1 || Q == 2 || Q == 4)
        && (block_states.numel() == 0 || (reinterpret_cast<uintptr_t>(block_states.data_ptr()) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(partial_states.data_ptr()) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(queries.data_ptr()) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(dout.data_ptr()) & 15u) == 0u)
        && (!has_norm_w || (reinterpret_cast<uintptr_t>(nw_ptr) & 15u) == 0u)
        && (!need_dblock || (reinterpret_cast<uintptr_t>(d_bs.data_ptr()) & 15u) == 0u)
        && (!need_dpartial || (reinterpret_cast<uintptr_t>(d_ps.data_ptr()) & 15u) == 0u);

    if (fused_dx_ok) {
        auto launch_bwd_fused = [&](auto bs_tag, auto ps_tag, const auto* bs_p, const auto* ps_p, auto* dbs_p, auto* dps_p, int64_t sbm, int64_t sbn, int64_t spm) {
            using BT = decltype(bs_tag);
            using PT = decltype(ps_tag);
            if (Q == 1) {
                inkling2_block_attn_res_bwd_dx_fused_sm90_kernel<BT, PT, 1><<<static_cast<unsigned>(M), 256, 0, stream>>>(
                    bs_p, ps_p, queries.data_ptr<float>(), nw_ptr, dout.data_ptr<float>(),
                    rstd.data_ptr<float>(), lse2.data_ptr<float>(), scores.data_ptr<float>(),
                    dbs_p, dps_p, M, N_FIN, N_TOTAL, static_cast<int>(D), sbm, sbn, spm,
                    scale, has_norm_w ? 1 : 0, need_dblock ? 1 : 0, need_dpartial ? 1 : 0);
            } else if (Q == 2) {
                inkling2_block_attn_res_bwd_dx_fused_sm90_kernel<BT, PT, 2><<<static_cast<unsigned>(M), 256, 0, stream>>>(
                    bs_p, ps_p, queries.data_ptr<float>(), nw_ptr, dout.data_ptr<float>(),
                    rstd.data_ptr<float>(), lse2.data_ptr<float>(), scores.data_ptr<float>(),
                    dbs_p, dps_p, M, N_FIN, N_TOTAL, static_cast<int>(D), sbm, sbn, spm,
                    scale, has_norm_w ? 1 : 0, need_dblock ? 1 : 0, need_dpartial ? 1 : 0);
            } else {
                inkling2_block_attn_res_bwd_dx_fused_sm90_kernel<BT, PT, 4><<<static_cast<unsigned>(M), 256, 0, stream>>>(
                    bs_p, ps_p, queries.data_ptr<float>(), nw_ptr, dout.data_ptr<float>(),
                    rstd.data_ptr<float>(), lse2.data_ptr<float>(), scores.data_ptr<float>(),
                    dbs_p, dps_p, M, N_FIN, N_TOTAL, static_cast<int>(D), sbm, sbn, spm,
                    scale, has_norm_w ? 1 : 0, need_dblock ? 1 : 0, need_dpartial ? 1 : 0);
            }
        };
        if (bs_bf16 && !ps_bf16) {
            launch_bwd_fused(
                __nv_bfloat16{}, float{},
                reinterpret_cast<const __nv_bfloat16*>(block_states.data_ptr<at::BFloat16>()),
                partial_states.data_ptr<float>(),
                need_dblock ? reinterpret_cast<__nv_bfloat16*>(d_bs.data_ptr<at::BFloat16>()) : nullptr,
                need_dpartial ? d_ps.data_ptr<float>() : nullptr,
                stride_bm, stride_bn, partial_states.stride(0)
            );
        } else if (bs_bf16 && ps_bf16) {
            launch_bwd_fused(
                __nv_bfloat16{}, __nv_bfloat16{},
                reinterpret_cast<const __nv_bfloat16*>(block_states.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(partial_states.data_ptr<at::BFloat16>()),
                need_dblock ? reinterpret_cast<__nv_bfloat16*>(d_bs.data_ptr<at::BFloat16>()) : nullptr,
                need_dpartial ? reinterpret_cast<__nv_bfloat16*>(d_ps.data_ptr<at::BFloat16>()) : nullptr,
                stride_bm, stride_bn, partial_states.stride(0)
            );
        } else {
            auto bs_f = block_states.to(torch::kFloat32).contiguous();
            auto ps_f = partial_states.to(torch::kFloat32).contiguous();
            auto dbs_f = need_dblock ? torch::empty_like(bs_f) : torch::empty({0}, bs_f.options());
            auto dps_f = need_dpartial ? torch::empty_like(ps_f) : torch::empty({0}, ps_f.options());
            int64_t sbm = bs_f.numel() > 0 ? bs_f.stride(0) : 0;
            int64_t sbn = bs_f.numel() > 0 ? bs_f.stride(1) : 0;
            launch_bwd_fused(
                float{}, float{}, bs_f.data_ptr<float>(), ps_f.data_ptr<float>(),
                need_dblock ? dbs_f.data_ptr<float>() : nullptr,
                need_dpartial ? dps_f.data_ptr<float>() : nullptr,
                sbm, sbn, ps_f.stride(0)
            );
            if (need_dblock) d_bs = dbs_f.to(block_states.scalar_type());
            if (need_dpartial) d_ps = dps_f.to(partial_states.scalar_type());
        }
        INK2_CUDA_CHECK(cudaGetLastError());
        auto empty_f = torch::empty({0}, dout.options());
        return {d_bs, d_ps, empty_f, empty_f};
    }

    auto ds = torch::empty({M, N_TOTAL, Q}, dout.options().dtype(torch::kFloat32));
    auto mean_dy_y = torch::empty({M, N_TOTAL}, dout.options().dtype(torch::kFloat32));

    const int num_d_tiles = static_cast<int>((D + 255) / 256);
    const int max_splits = (need_dq || need_dnw) ? std::max(16, 256 / std::max(1, num_d_tiles)) : 512;
    const int num_splits = static_cast<int>(std::min<int64_t>(M, max_splits));
    auto dq_part = need_dq ? torch::empty({num_splits, Q, D}, dout.options().dtype(torch::kFloat32)) : torch::empty({0}, dout.options());
    auto dnw_part = need_dnw ? torch::empty({num_splits, D}, dout.options().dtype(torch::kFloat32)) : torch::empty({0}, dout.options());
    dim3 grid2(static_cast<unsigned>(num_splits), static_cast<unsigned>(num_d_tiles));

    if (bs_bf16 && !ps_bf16) {
        inkling2_block_attn_res_bwd_stage1_sm90_kernel<__nv_bfloat16, float><<<static_cast<unsigned>(M), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(block_states.data_ptr<at::BFloat16>()),
            partial_states.data_ptr<float>(), nw_ptr, dout.data_ptr<float>(),
            rstd.data_ptr<float>(), lse2.data_ptr<float>(), scores.data_ptr<float>(),
            ds.data_ptr<float>(), mean_dy_y.data_ptr<float>(),
            M, N_FIN, N_TOTAL, Q, static_cast<int>(D), stride_bm, stride_bn, partial_states.stride(0), has_norm_w ? 1 : 0
        );
        inkling2_block_attn_res_bwd_dx_dq_sm90_kernel<__nv_bfloat16, float><<<grid2, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(block_states.data_ptr<at::BFloat16>()),
            partial_states.data_ptr<float>(), queries.data_ptr<float>(), nw_ptr, dout.data_ptr<float>(),
            rstd.data_ptr<float>(), lse2.data_ptr<float>(), scores.data_ptr<float>(),
            ds.data_ptr<float>(), mean_dy_y.data_ptr<float>(),
            need_dblock ? reinterpret_cast<__nv_bfloat16*>(d_bs.data_ptr<at::BFloat16>()) : nullptr,
            need_dpartial ? d_ps.data_ptr<float>() : nullptr,
            need_dq ? dq_part.data_ptr<float>() : nullptr,
            need_dnw ? dnw_part.data_ptr<float>() : nullptr,
            M, N_FIN, N_TOTAL, Q, static_cast<int>(D), num_splits, stride_bm, stride_bn, partial_states.stride(0),
            scale, has_norm_w ? 1 : 0, need_dblock ? 1 : 0, need_dpartial ? 1 : 0, need_dq ? 1 : 0, need_dnw ? 1 : 0
        );
    } else if (bs_bf16 && ps_bf16) {
        inkling2_block_attn_res_bwd_stage1_sm90_kernel<__nv_bfloat16, __nv_bfloat16><<<static_cast<unsigned>(M), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(block_states.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(partial_states.data_ptr<at::BFloat16>()), nw_ptr, dout.data_ptr<float>(),
            rstd.data_ptr<float>(), lse2.data_ptr<float>(), scores.data_ptr<float>(),
            ds.data_ptr<float>(), mean_dy_y.data_ptr<float>(),
            M, N_FIN, N_TOTAL, Q, static_cast<int>(D), stride_bm, stride_bn, partial_states.stride(0), has_norm_w ? 1 : 0
        );
        inkling2_block_attn_res_bwd_dx_dq_sm90_kernel<__nv_bfloat16, __nv_bfloat16><<<grid2, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(block_states.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(partial_states.data_ptr<at::BFloat16>()), queries.data_ptr<float>(), nw_ptr, dout.data_ptr<float>(),
            rstd.data_ptr<float>(), lse2.data_ptr<float>(), scores.data_ptr<float>(),
            ds.data_ptr<float>(), mean_dy_y.data_ptr<float>(),
            need_dblock ? reinterpret_cast<__nv_bfloat16*>(d_bs.data_ptr<at::BFloat16>()) : nullptr,
            need_dpartial ? reinterpret_cast<__nv_bfloat16*>(d_ps.data_ptr<at::BFloat16>()) : nullptr,
            need_dq ? dq_part.data_ptr<float>() : nullptr,
            need_dnw ? dnw_part.data_ptr<float>() : nullptr,
            M, N_FIN, N_TOTAL, Q, static_cast<int>(D), num_splits, stride_bm, stride_bn, partial_states.stride(0),
            scale, has_norm_w ? 1 : 0, need_dblock ? 1 : 0, need_dpartial ? 1 : 0, need_dq ? 1 : 0, need_dnw ? 1 : 0
        );
    } else {
        auto bs_f = block_states.to(torch::kFloat32).contiguous();
        auto ps_f = partial_states.to(torch::kFloat32).contiguous();
        auto dbs_f = need_dblock ? torch::empty_like(bs_f) : torch::empty({0}, bs_f.options());
        auto dps_f = need_dpartial ? torch::empty_like(ps_f) : torch::empty({0}, ps_f.options());
        inkling2_block_attn_res_bwd_stage1_sm90_kernel<float, float><<<static_cast<unsigned>(M), 256, 0, stream>>>(
            bs_f.data_ptr<float>(), ps_f.data_ptr<float>(), nw_ptr, dout.data_ptr<float>(),
            rstd.data_ptr<float>(), lse2.data_ptr<float>(), scores.data_ptr<float>(),
            ds.data_ptr<float>(), mean_dy_y.data_ptr<float>(),
            M, N_FIN, N_TOTAL, Q, static_cast<int>(D),
            bs_f.numel() > 0 ? bs_f.stride(0) : 0, bs_f.numel() > 0 ? bs_f.stride(1) : 0, ps_f.stride(0), has_norm_w ? 1 : 0
        );
        inkling2_block_attn_res_bwd_dx_dq_sm90_kernel<float, float><<<grid2, 256, 0, stream>>>(
            bs_f.data_ptr<float>(), ps_f.data_ptr<float>(), queries.data_ptr<float>(), nw_ptr, dout.data_ptr<float>(),
            rstd.data_ptr<float>(), lse2.data_ptr<float>(), scores.data_ptr<float>(),
            ds.data_ptr<float>(), mean_dy_y.data_ptr<float>(),
            need_dblock ? dbs_f.data_ptr<float>() : nullptr,
            need_dpartial ? dps_f.data_ptr<float>() : nullptr,
            need_dq ? dq_part.data_ptr<float>() : nullptr,
            need_dnw ? dnw_part.data_ptr<float>() : nullptr,
            M, N_FIN, N_TOTAL, Q, static_cast<int>(D), num_splits,
            bs_f.numel() > 0 ? bs_f.stride(0) : 0, bs_f.numel() > 0 ? bs_f.stride(1) : 0, ps_f.stride(0),
            scale, has_norm_w ? 1 : 0, need_dblock ? 1 : 0, need_dpartial ? 1 : 0, need_dq ? 1 : 0, need_dnw ? 1 : 0
        );
        if (need_dblock) d_bs = dbs_f.to(block_states.scalar_type());
        if (need_dpartial) d_ps = dps_f.to(partial_states.scalar_type());
    }
    INK2_CUDA_CHECK(cudaGetLastError());
    return {d_bs, d_ps, dq_part, dnw_part};
}

torch::Tensor inkling2_moe_gather_permute_cuda(
    torch::Tensor tokens, torch::Tensor sorted_token_idx
) {
    const int64_t n_sorted = sorted_token_idx.size(0);
    const int64_t H = tokens.size(1);
    auto out = torch::empty({n_sorted, H}, tokens.options());
    if (n_sorted == 0) return out;
    TORCH_CHECK(tokens.scalar_type() == torch::kBFloat16 && (H % 8) == 0, "BF16 H%8==0 required");
    const int64_t total = n_sorted * (H >> 3);
    unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    inkling2_moe_gather_permute_bf16_vec8_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(tokens.data_ptr<at::BFloat16>()),
        sorted_token_idx.data_ptr<int64_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        n_sorted, H
    );
    INK2_CUDA_CHECK(cudaGetLastError());
    return out;
}

torch::Tensor inkling2_moe_gather_reduce_cuda(
    torch::Tensor src, torch::Tensor weights, torch::Tensor inv_map,
    int64_t top_k, bool has_weight
) {
    const int64_t n_tokens = inv_map.size(0);
    const int64_t n_src = src.size(0);
    const int64_t H = src.size(1);
    auto out = torch::empty({n_tokens, H}, src.options());
    if (n_tokens == 0) return out;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool w_is_bf16 = has_weight && (weights.scalar_type() == torch::kBFloat16);

    if (src.scalar_type() == torch::kBFloat16 && (H % 8) == 0) {
        const int64_t total = n_tokens * (H >> 3);
        unsigned blocks = static_cast<unsigned>((total + 255) / 256);
        if (w_is_bf16) {
            inkling2_moe_gather_reduce_bf16_vec8_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(src.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(weights.data_ptr<at::BFloat16>()),
                inv_map.data_ptr<int64_t>(),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
                n_tokens, n_src, H, static_cast<int>(top_k), 1
            );
        } else {
            auto w_f = has_weight ? weights.to(torch::kFloat32).contiguous() : torch::empty({0}, src.options().dtype(torch::kFloat32));
            inkling2_moe_gather_reduce_bf16_vec8_kernel<float><<<blocks, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(src.data_ptr<at::BFloat16>()),
                has_weight ? w_f.data_ptr<float>() : nullptr,
                inv_map.data_ptr<int64_t>(),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
                n_tokens, n_src, H, static_cast<int>(top_k), has_weight ? 1 : 0
            );
        }
    } else if (src.scalar_type() == torch::kBFloat16) {
        dim3 grid(static_cast<unsigned>(n_tokens), static_cast<unsigned>((H + 255) / 256));
        if (w_is_bf16) {
            inkling2_moe_gather_reduce_generic_kernel<__nv_bfloat16, __nv_bfloat16><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(src.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(weights.data_ptr<at::BFloat16>()),
                inv_map.data_ptr<int64_t>(),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
                n_tokens, n_src, H, static_cast<int>(top_k), 1
            );
        } else {
            auto w_f = has_weight ? weights.to(torch::kFloat32).contiguous() : torch::empty({0}, src.options().dtype(torch::kFloat32));
            inkling2_moe_gather_reduce_generic_kernel<__nv_bfloat16, float><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(src.data_ptr<at::BFloat16>()),
                has_weight ? w_f.data_ptr<float>() : nullptr,
                inv_map.data_ptr<int64_t>(),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
                n_tokens, n_src, H, static_cast<int>(top_k), has_weight ? 1 : 0
            );
        }
    } else {
        dim3 grid(static_cast<unsigned>(n_tokens), static_cast<unsigned>((H + 255) / 256));
        auto w_f = has_weight ? weights.to(torch::kFloat32).contiguous() : torch::empty({0}, src.options().dtype(torch::kFloat32));
        inkling2_moe_gather_reduce_generic_kernel<float, float><<<grid, 256, 0, stream>>>(
            src.data_ptr<float>(), has_weight ? w_f.data_ptr<float>() : nullptr,
            inv_map.data_ptr<int64_t>(), out.data_ptr<float>(),
            n_tokens, n_src, H, static_cast<int>(top_k), has_weight ? 1 : 0
        );
    }
    INK2_CUDA_CHECK(cudaGetLastError());
    return out;
}

std::vector<torch::Tensor> inkling2_moe_unpermute_bwd_cuda(
    torch::Tensor grad_out, torch::Tensor exp_out, torch::Tensor sorted_w,
    torch::Tensor tok_idx, bool need_gw
) {
    const int64_t n_sorted = tok_idx.size(0);
    const int64_t H = grad_out.size(1);
    const int64_t go_stride0 = grad_out.stride(0);
    auto grad_exp = torch::empty({n_sorted, H}, grad_out.options());
    auto grad_w = need_gw ? torch::empty({n_sorted}, sorted_w.options().dtype(torch::kFloat32))
                          : torch::empty({0}, sorted_w.options().dtype(torch::kFloat32));
    if (n_sorted == 0) return {grad_exp, grad_w};
    TORCH_CHECK(grad_out.scalar_type() == torch::kBFloat16 && (H % 8) == 0 && (go_stride0 % 8) == 0,
                "BF16 H%8==0 and stride0%8==0 required");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (sorted_w.scalar_type() == torch::kBFloat16) {
        inkling2_moe_unpermute_bwd_bf16_vec8_kernel<__nv_bfloat16><<<static_cast<unsigned>(n_sorted), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(grad_out.data_ptr<at::BFloat16>()),
            need_gw ? reinterpret_cast<const __nv_bfloat16*>(exp_out.data_ptr<at::BFloat16>()) : nullptr,
            reinterpret_cast<const __nv_bfloat16*>(sorted_w.data_ptr<at::BFloat16>()),
            tok_idx.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(grad_exp.data_ptr<at::BFloat16>()),
            need_gw ? grad_w.data_ptr<float>() : nullptr,
            n_sorted, H, go_stride0, need_gw ? 1 : 0
        );
    } else {
        auto sw_f = sorted_w.to(torch::kFloat32).contiguous();
        inkling2_moe_unpermute_bwd_bf16_vec8_kernel<float><<<static_cast<unsigned>(n_sorted), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(grad_out.data_ptr<at::BFloat16>()),
            need_gw ? reinterpret_cast<const __nv_bfloat16*>(exp_out.data_ptr<at::BFloat16>()) : nullptr,
            sw_f.data_ptr<float>(),
            tok_idx.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(grad_exp.data_ptr<at::BFloat16>()),
            need_gw ? grad_w.data_ptr<float>() : nullptr,
            n_sorted, H, go_stride0, need_gw ? 1 : 0
        );
    }
    INK2_CUDA_CHECK(cudaGetLastError());
    return {grad_exp, grad_w};
}

torch::Tensor inkling2_softcap_swiglu_fwd_cuda(torch::Tensor gu, double gate_cap, double up_cap) {
    const int64_t M = gu.size(0), W = gu.size(1) / 2;
    auto out = torch::empty({M, W}, gu.options());
    if (M == 0) return out;
    TORCH_CHECK(gu.scalar_type() == torch::kBFloat16 && (W % 8) == 0, "BF16 W%8==0 required");
    const int64_t total = M * (W >> 3);
    unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    const float gcap = static_cast<float>(gate_cap);
    const float ucap = static_cast<float>(up_cap);
    const float inv_gcap = (gcap > 0.0f) ? (1.0f / gcap) : 0.0f;
    const float inv_ucap = (ucap > 0.0f) ? (1.0f / ucap) : 0.0f;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    inkling2_softcap_swiglu_fwd_bf16_vec8_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        M, W, gcap, inv_gcap, ucap, inv_ucap
    );
    INK2_CUDA_CHECK(cudaGetLastError());
    return out;
}

torch::Tensor inkling2_softcap_swiglu_bwd_cuda(torch::Tensor dout, torch::Tensor gu, double gate_cap, double up_cap) {
    const int64_t M = gu.size(0), W = gu.size(1) / 2;
    auto dgu = torch::empty_like(gu);
    if (M == 0) return dgu;
    TORCH_CHECK(gu.scalar_type() == torch::kBFloat16 && (W % 8) == 0, "BF16 W%8==0 required");
    const int64_t total = M * (W >> 3);
    unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    const float gcap = static_cast<float>(gate_cap);
    const float ucap = static_cast<float>(up_cap);
    const float inv_gcap = (gcap > 0.0f) ? (1.0f / gcap) : 0.0f;
    const float inv_ucap = (ucap > 0.0f) ? (1.0f / ucap) : 0.0f;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    inkling2_softcap_swiglu_bwd_bf16_vec8_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(dout.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(dgu.data_ptr<at::BFloat16>()),
        M, W, gcap, inv_gcap, ucap, inv_ucap
    );
    INK2_CUDA_CHECK(cudaGetLastError());
    return dgu;
}

std::vector<torch::Tensor> inkling2_dual_rmsnorm_concat_fwd_cuda(
    torch::Tensor h, torch::Tensor m, torch::Tensor w,
    bool has_w, double eps, bool out_bf16
) {
    const int64_t N_rows = h.size(0), D = h.size(1);
    auto out_dt = out_bf16 ? torch::kBFloat16 : torch::kFloat32;
    auto out = torch::empty({N_rows, 2 * D}, h.options().dtype(out_dt));
    auto rstd_h = torch::empty({N_rows}, h.options().dtype(torch::kFloat32));
    auto rstd_m = torch::empty({N_rows}, h.options().dtype(torch::kFloat32));
    if (N_rows == 0) return {out, rstd_h, rstd_m};

    const float* w_ptr = has_w ? w.data_ptr<float>() : nullptr;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool h_bf16 = (h.scalar_type() == torch::kBFloat16);
    const bool m_bf16 = (m.scalar_type() == torch::kBFloat16);

    auto launch = [&](auto h_tag, auto m_tag, auto o_tag) {
        using HT = decltype(h_tag);
        using MT = decltype(m_tag);
        using OT = decltype(o_tag);
        const HT* hp = std::is_same<HT, __nv_bfloat16>::value
            ? reinterpret_cast<const HT*>(h.data_ptr<at::BFloat16>())
            : reinterpret_cast<const HT*>(h.data_ptr<float>());
        const MT* mp = std::is_same<MT, __nv_bfloat16>::value
            ? reinterpret_cast<const MT*>(m.data_ptr<at::BFloat16>())
            : reinterpret_cast<const MT*>(m.data_ptr<float>());
        OT* op = std::is_same<OT, __nv_bfloat16>::value
            ? reinterpret_cast<OT*>(out.data_ptr<at::BFloat16>())
            : reinterpret_cast<OT*>(out.data_ptr<float>());
        inkling2_dual_rmsnorm_concat_fwd_sm90_kernel<HT, MT, OT><<<static_cast<unsigned>(N_rows), 256, 0, stream>>>(
            hp, mp, w_ptr, op, rstd_h.data_ptr<float>(), rstd_m.data_ptr<float>(),
            N_rows, D, static_cast<float>(eps), has_w ? 1 : 0
        );
    };

    if (out_bf16) {
        if (h_bf16 && m_bf16)       launch(__nv_bfloat16{}, __nv_bfloat16{}, __nv_bfloat16{});
        else if (h_bf16 && !m_bf16) launch(__nv_bfloat16{}, float{}, __nv_bfloat16{});
        else if (!h_bf16 && m_bf16) launch(float{}, __nv_bfloat16{}, __nv_bfloat16{});
        else                        launch(float{}, float{}, __nv_bfloat16{});
    } else {
        if (h_bf16 && m_bf16)       launch(__nv_bfloat16{}, __nv_bfloat16{}, float{});
        else if (h_bf16 && !m_bf16) launch(__nv_bfloat16{}, float{}, float{});
        else if (!h_bf16 && m_bf16) launch(float{}, __nv_bfloat16{}, float{});
        else                        launch(float{}, float{}, float{});
    }
    INK2_CUDA_CHECK(cudaGetLastError());
    return {out, rstd_h, rstd_m};
}

std::vector<torch::Tensor> inkling2_dual_rmsnorm_concat_bwd_cuda(
    torch::Tensor dout, torch::Tensor h, torch::Tensor m, torch::Tensor w,
    torch::Tensor rstd_h, torch::Tensor rstd_m,
    bool has_w, bool need_dh, bool need_dm, bool need_dw
) {
    const int64_t N_rows = h.size(0), D = h.size(1);
    auto dh = need_dh ? torch::empty_like(h) : torch::empty({0}, h.options());
    auto dm = need_dm ? torch::empty_like(m) : torch::empty({0}, m.options());
    const int num_d_tiles = static_cast<int>((D + 255) / 256);
    const int num_splits = static_cast<int>(std::min<int64_t>(std::max<int64_t>(1, N_rows), std::max(16, 256 / std::max(1, num_d_tiles))));
    auto dw_part = (need_dw && has_w) ? torch::empty({num_splits, D}, h.options().dtype(torch::kFloat32))
                                      : torch::empty({0}, h.options().dtype(torch::kFloat32));
    if (N_rows == 0) return {dh, dm, dw_part};

    const float* w_ptr = has_w ? w.data_ptr<float>() : nullptr;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool do_bf16 = (dout.scalar_type() == torch::kBFloat16);
    const bool h_bf16 = (h.scalar_type() == torch::kBFloat16);
    const bool m_bf16 = (m.scalar_type() == torch::kBFloat16);

    auto launch = [&](auto do_tag, auto h_tag, auto m_tag) {
        using DOT = decltype(do_tag);
        using HT = decltype(h_tag);
        using MT = decltype(m_tag);
        const DOT* dop = std::is_same<DOT, __nv_bfloat16>::value
            ? reinterpret_cast<const DOT*>(dout.data_ptr<at::BFloat16>())
            : reinterpret_cast<const DOT*>(dout.data_ptr<float>());
        const HT* hp = std::is_same<HT, __nv_bfloat16>::value
            ? reinterpret_cast<const HT*>(h.data_ptr<at::BFloat16>())
            : reinterpret_cast<const HT*>(h.data_ptr<float>());
        const MT* mp = std::is_same<MT, __nv_bfloat16>::value
            ? reinterpret_cast<const MT*>(m.data_ptr<at::BFloat16>())
            : reinterpret_cast<const MT*>(m.data_ptr<float>());
        HT* dhp = need_dh
            ? (std::is_same<HT, __nv_bfloat16>::value ? reinterpret_cast<HT*>(dh.data_ptr<at::BFloat16>())
                                                      : reinterpret_cast<HT*>(dh.data_ptr<float>()))
            : nullptr;
        MT* dmp = need_dm
            ? (std::is_same<MT, __nv_bfloat16>::value ? reinterpret_cast<MT*>(dm.data_ptr<at::BFloat16>())
                                                      : reinterpret_cast<MT*>(dm.data_ptr<float>()))
            : nullptr;
        if (need_dh || need_dm) {
            inkling2_dual_rmsnorm_concat_bwd_dx_sm90_kernel<DOT, HT, MT><<<static_cast<unsigned>(N_rows), 256, 0, stream>>>(
                dop, hp, mp, w_ptr, rstd_h.data_ptr<float>(), rstd_m.data_ptr<float>(),
                dhp, dmp, N_rows, D, has_w ? 1 : 0, need_dh ? 1 : 0, need_dm ? 1 : 0
            );
        }
        if (need_dw && has_w) {
            dim3 grid_dw(static_cast<unsigned>(num_splits), static_cast<unsigned>(num_d_tiles));
            inkling2_dual_rmsnorm_concat_bwd_dw_sm90_kernel<DOT, HT, MT><<<grid_dw, 256, 0, stream>>>(
                dop, hp, mp, rstd_h.data_ptr<float>(), rstd_m.data_ptr<float>(),
                dw_part.data_ptr<float>(), N_rows, D, num_splits
            );
        }
    };

    if (do_bf16) {
        if (h_bf16 && m_bf16)       launch(__nv_bfloat16{}, __nv_bfloat16{}, __nv_bfloat16{});
        else if (h_bf16 && !m_bf16) launch(__nv_bfloat16{}, __nv_bfloat16{}, float{});
        else if (!h_bf16 && m_bf16) launch(__nv_bfloat16{}, float{}, __nv_bfloat16{});
        else                        launch(__nv_bfloat16{}, float{}, float{});
    } else {
        if (h_bf16 && m_bf16)       launch(float{}, __nv_bfloat16{}, __nv_bfloat16{});
        else if (h_bf16 && !m_bf16) launch(float{}, __nv_bfloat16{}, float{});
        else if (!h_bf16 && m_bf16) launch(float{}, float{}, __nv_bfloat16{});
        else                        launch(float{}, float{}, float{});
    }
    INK2_CUDA_CHECK(cudaGetLastError());
    return {dh, dm, dw_part};
}

torch::Tensor inkling2_message_gate_combine_fwd_cuda(
    torch::Tensor h, torch::Tensor m, torch::Tensor fg, torch::Tensor mg
) {
    const int64_t N = h.numel();
    auto out = torch::empty(h.sizes(), h.options().dtype(torch::kFloat32));
    if (N == 0) return out;
    TORCH_CHECK(fg.scalar_type() == mg.scalar_type(), "fg and mg must share scalar_type");
    const int64_t n_threads = (N >> 2) + (N & 3);
    unsigned blocks = static_cast<unsigned>((n_threads + 255) / 256);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool h_bf16 = (h.scalar_type() == torch::kBFloat16);
    const bool m_bf16 = (m.scalar_type() == torch::kBFloat16);
    const bool g_bf16 = (fg.scalar_type() == torch::kBFloat16);

    auto launch = [&](auto h_tag, auto m_tag, auto g_tag) {
        using HT = decltype(h_tag);
        using MT = decltype(m_tag);
        using GT = decltype(g_tag);
        const HT* hp = std::is_same<HT, __nv_bfloat16>::value
            ? reinterpret_cast<const HT*>(h.data_ptr<at::BFloat16>())
            : reinterpret_cast<const HT*>(h.data_ptr<float>());
        const MT* mp = std::is_same<MT, __nv_bfloat16>::value
            ? reinterpret_cast<const MT*>(m.data_ptr<at::BFloat16>())
            : reinterpret_cast<const MT*>(m.data_ptr<float>());
        const GT* fgp = std::is_same<GT, __nv_bfloat16>::value
            ? reinterpret_cast<const GT*>(fg.data_ptr<at::BFloat16>())
            : reinterpret_cast<const GT*>(fg.data_ptr<float>());
        const GT* mgp = std::is_same<GT, __nv_bfloat16>::value
            ? reinterpret_cast<const GT*>(mg.data_ptr<at::BFloat16>())
            : reinterpret_cast<const GT*>(mg.data_ptr<float>());
        inkling2_message_gate_combine_fwd_sm90_kernel<HT, MT, GT><<<blocks, 256, 0, stream>>>(
            hp, mp, fgp, mgp, out.data_ptr<float>(), N
        );
    };

    if (g_bf16) {
        if (h_bf16 && m_bf16)       launch(__nv_bfloat16{}, __nv_bfloat16{}, __nv_bfloat16{});
        else if (h_bf16 && !m_bf16) launch(__nv_bfloat16{}, float{}, __nv_bfloat16{});
        else if (!h_bf16 && m_bf16) launch(float{}, __nv_bfloat16{}, __nv_bfloat16{});
        else                        launch(float{}, float{}, __nv_bfloat16{});
    } else {
        if (h_bf16 && m_bf16)       launch(__nv_bfloat16{}, __nv_bfloat16{}, float{});
        else if (h_bf16 && !m_bf16) launch(__nv_bfloat16{}, float{}, float{});
        else if (!h_bf16 && m_bf16) launch(float{}, __nv_bfloat16{}, float{});
        else                        launch(float{}, float{}, float{});
    }
    INK2_CUDA_CHECK(cudaGetLastError());
    return out;
}

std::vector<torch::Tensor> inkling2_message_gate_combine_bwd_cuda(
    torch::Tensor dout, torch::Tensor h, torch::Tensor m, torch::Tensor fg, torch::Tensor mg,
    bool need_dh, bool need_dm, bool need_dfg, bool need_dmg
) {
    const int64_t N = h.numel();
    auto dh = need_dh ? torch::empty_like(h) : torch::empty({0}, h.options());
    auto dm = need_dm ? torch::empty_like(m) : torch::empty({0}, m.options());
    auto dfg = need_dfg ? torch::empty_like(fg) : torch::empty({0}, fg.options());
    auto dmg = need_dmg ? torch::empty_like(mg) : torch::empty({0}, mg.options());
    if (N == 0) return {dh, dm, dfg, dmg};
    TORCH_CHECK(fg.scalar_type() == mg.scalar_type(), "fg and mg must share scalar_type");
    const int64_t n_threads = (N >> 2) + (N & 3);
    unsigned blocks = static_cast<unsigned>((n_threads + 255) / 256);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool h_bf16 = (h.scalar_type() == torch::kBFloat16);
    const bool m_bf16 = (m.scalar_type() == torch::kBFloat16);
    const bool g_bf16 = (fg.scalar_type() == torch::kBFloat16);

    auto launch = [&](auto h_tag, auto m_tag, auto g_tag) {
        using HT = decltype(h_tag);
        using MT = decltype(m_tag);
        using GT = decltype(g_tag);
        const HT* hp = std::is_same<HT, __nv_bfloat16>::value
            ? reinterpret_cast<const HT*>(h.data_ptr<at::BFloat16>())
            : reinterpret_cast<const HT*>(h.data_ptr<float>());
        const MT* mp = std::is_same<MT, __nv_bfloat16>::value
            ? reinterpret_cast<const MT*>(m.data_ptr<at::BFloat16>())
            : reinterpret_cast<const MT*>(m.data_ptr<float>());
        const GT* fgp = std::is_same<GT, __nv_bfloat16>::value
            ? reinterpret_cast<const GT*>(fg.data_ptr<at::BFloat16>())
            : reinterpret_cast<const GT*>(fg.data_ptr<float>());
        const GT* mgp = std::is_same<GT, __nv_bfloat16>::value
            ? reinterpret_cast<const GT*>(mg.data_ptr<at::BFloat16>())
            : reinterpret_cast<const GT*>(mg.data_ptr<float>());
        HT* dhp = need_dh
            ? (std::is_same<HT, __nv_bfloat16>::value ? reinterpret_cast<HT*>(dh.data_ptr<at::BFloat16>())
                                                      : reinterpret_cast<HT*>(dh.data_ptr<float>()))
            : nullptr;
        MT* dmp = need_dm
            ? (std::is_same<MT, __nv_bfloat16>::value ? reinterpret_cast<MT*>(dm.data_ptr<at::BFloat16>())
                                                      : reinterpret_cast<MT*>(dm.data_ptr<float>()))
            : nullptr;
        GT* dfgp = need_dfg
            ? (std::is_same<GT, __nv_bfloat16>::value ? reinterpret_cast<GT*>(dfg.data_ptr<at::BFloat16>())
                                                      : reinterpret_cast<GT*>(dfg.data_ptr<float>()))
            : nullptr;
        GT* dmgp = need_dmg
            ? (std::is_same<GT, __nv_bfloat16>::value ? reinterpret_cast<GT*>(dmg.data_ptr<at::BFloat16>())
                                                      : reinterpret_cast<GT*>(dmg.data_ptr<float>()))
            : nullptr;
        inkling2_message_gate_combine_bwd_sm90_kernel<HT, MT, GT><<<blocks, 256, 0, stream>>>(
            dout.data_ptr<float>(), hp, mp, fgp, mgp, dhp, dmp, dfgp, dmgp, N,
            need_dh ? 1 : 0, need_dm ? 1 : 0, need_dfg ? 1 : 0, need_dmg ? 1 : 0
        );
    };

    if (g_bf16) {
        if (h_bf16 && m_bf16)       launch(__nv_bfloat16{}, __nv_bfloat16{}, __nv_bfloat16{});
        else if (h_bf16 && !m_bf16) launch(__nv_bfloat16{}, float{}, __nv_bfloat16{});
        else if (!h_bf16 && m_bf16) launch(float{}, __nv_bfloat16{}, __nv_bfloat16{});
        else                        launch(float{}, float{}, __nv_bfloat16{});
    } else {
        if (h_bf16 && m_bf16)       launch(__nv_bfloat16{}, __nv_bfloat16{}, float{});
        else if (h_bf16 && !m_bf16) launch(__nv_bfloat16{}, float{}, float{});
        else if (!h_bf16 && m_bf16) launch(float{}, __nv_bfloat16{}, float{});
        else                        launch(float{}, float{}, float{});
    }
    INK2_CUDA_CHECK(cudaGetLastError());
    return {dh, dm, dfg, dmg};
}

torch::Tensor inkling2_dyn_sconv_fwd_cuda(
    torch::Tensor x, torch::Tensor static_w, torch::Tensor dyn_w, torch::Tensor pos_ids,
    int64_t num_heads, bool has_pos, double inv_scale
) {
    const int64_t B = x.size(0), L = x.size(1), D = x.size(2), K = static_w.size(0);
    TORCH_CHECK(K >= 1 && K <= 4 && x.scalar_type() == torch::kBFloat16 && (D % num_heads) == 0, "DynSConv BF16 K in 1..4");
    auto sw_f = static_w.to(torch::kFloat32).contiguous();
    auto out = torch::empty_like(x);
    const int head_dim = static_cast<int>(D / num_heads);
    const int num_t_tiles = static_cast<int>((L + 63) / 64);
    const int64_t stride_pb = (has_pos && pos_ids.size(0) > 1) ? pos_ids.stride(0) : 0;
    dim3 grid(static_cast<unsigned>((D + 127) / 128), static_cast<unsigned>(B * num_t_tiles));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool dw_bf16 = (dyn_w.scalar_type() == torch::kBFloat16);

    auto launch = [&](auto k_tag, auto p_tag) {
        constexpr int KC = decltype(k_tag)::value;
        constexpr int HP = decltype(p_tag)::value;
        if (dw_bf16) {
            inkling2_dyn_sconv_bf16_fwd_kernel<KC, HP, __nv_bfloat16><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
                sw_f.data_ptr<float>(),
                reinterpret_cast<const __nv_bfloat16*>(dyn_w.data_ptr<at::BFloat16>()),
                has_pos ? pos_ids.data_ptr<int64_t>() : nullptr,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
                x.stride(0), x.stride(1), stride_pb,
                static_cast<int>(L), static_cast<int>(D), static_cast<int>(num_heads), head_dim, num_t_tiles,
                static_cast<float>(inv_scale)
            );
        } else {
            auto dw_f = dyn_w.to(torch::kFloat32).contiguous();
            inkling2_dyn_sconv_bf16_fwd_kernel<KC, HP, float><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
                sw_f.data_ptr<float>(),
                dw_f.data_ptr<float>(),
                has_pos ? pos_ids.data_ptr<int64_t>() : nullptr,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
                x.stride(0), x.stride(1), stride_pb,
                static_cast<int>(L), static_cast<int>(D), static_cast<int>(num_heads), head_dim, num_t_tiles,
                static_cast<float>(inv_scale)
            );
        }
    };

    #define DISPATCH_DYN_FWD(KV) \
        if (has_pos) launch(std::integral_constant<int, KV>{}, std::integral_constant<int, 1>{}); \
        else         launch(std::integral_constant<int, KV>{}, std::integral_constant<int, 0>{});

    if (K == 4) { DISPATCH_DYN_FWD(4) }
    else if (K == 3) { DISPATCH_DYN_FWD(3) }
    else if (K == 2) { DISPATCH_DYN_FWD(2) }
    else { DISPATCH_DYN_FWD(1) }
    #undef DISPATCH_DYN_FWD
    INK2_CUDA_CHECK(cudaGetLastError());
    return out;
}

std::vector<torch::Tensor> inkling2_dyn_sconv_bwd_cuda(
    torch::Tensor dy, torch::Tensor x, torch::Tensor static_w, torch::Tensor dyn_w, torch::Tensor pos_ids,
    int64_t num_heads, bool has_pos, double inv_scale,
    bool need_dx, bool need_ddyn, bool need_dstat
) {
    const int64_t B = x.size(0), L = x.size(1), D = x.size(2), K = static_w.size(0);
    auto sw_f = static_w.to(torch::kFloat32).contiguous();
    const int head_dim = static_cast<int>(D / num_heads);
    const int num_t_tiles = static_cast<int>((L + 63) / 64);
    const int64_t num_bt = B * num_t_tiles;
    const int64_t stride_pb = (has_pos && pos_ids.size(0) > 1) ? pos_ids.stride(0) : 0;

    auto dx = need_dx ? torch::empty_like(x) : torch::empty({0}, x.options());
    auto ddyn = need_ddyn ? torch::empty_like(dyn_w) : torch::empty({0}, dyn_w.options());
    auto dstat_part = need_dstat ? torch::empty({num_bt, K, D}, x.options().dtype(torch::kFloat32))
                                 : torch::empty({0}, x.options().dtype(torch::kFloat32));
    dim3 grid_dx(static_cast<unsigned>((D + 127) / 128), static_cast<unsigned>(num_bt));
    const int64_t total_bth = B * L * num_heads;
    unsigned blocks_ddyn = static_cast<unsigned>((total_bth + 7) / 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool dw_bf16 = (dyn_w.scalar_type() == torch::kBFloat16);

    auto launch = [&](auto k_tag, auto p_tag) {
        constexpr int KC = decltype(k_tag)::value;
        constexpr int HP = decltype(p_tag)::value;
        if (need_dx || need_dstat) {
            if (dw_bf16) {
                inkling2_dyn_sconv_bf16_bwd_dx_kernel<KC, HP, __nv_bfloat16><<<grid_dx, 128, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
                    sw_f.data_ptr<float>(),
                    reinterpret_cast<const __nv_bfloat16*>(dyn_w.data_ptr<at::BFloat16>()),
                    has_pos ? pos_ids.data_ptr<int64_t>() : nullptr,
                    need_dx ? reinterpret_cast<__nv_bfloat16*>(dx.data_ptr<at::BFloat16>()) : nullptr,
                    need_dstat ? dstat_part.data_ptr<float>() : nullptr,
                    x.stride(0), x.stride(1), stride_pb,
                    static_cast<int>(L), static_cast<int>(D), static_cast<int>(num_heads), head_dim, num_t_tiles,
                    static_cast<float>(inv_scale), need_dx ? 1 : 0, need_dstat ? 1 : 0
                );
            } else {
                auto dw_f = dyn_w.to(torch::kFloat32).contiguous();
                inkling2_dyn_sconv_bf16_bwd_dx_kernel<KC, HP, float><<<grid_dx, 128, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
                    sw_f.data_ptr<float>(),
                    dw_f.data_ptr<float>(),
                    has_pos ? pos_ids.data_ptr<int64_t>() : nullptr,
                    need_dx ? reinterpret_cast<__nv_bfloat16*>(dx.data_ptr<at::BFloat16>()) : nullptr,
                    need_dstat ? dstat_part.data_ptr<float>() : nullptr,
                    x.stride(0), x.stride(1), stride_pb,
                    static_cast<int>(L), static_cast<int>(D), static_cast<int>(num_heads), head_dim, num_t_tiles,
                    static_cast<float>(inv_scale), need_dx ? 1 : 0, need_dstat ? 1 : 0
                );
            }
        }
        if (need_ddyn) {
            if (dw_bf16) {
                inkling2_dyn_sconv_bf16_bwd_ddyn_kernel<KC, HP, __nv_bfloat16><<<blocks_ddyn, 256, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
                    has_pos ? pos_ids.data_ptr<int64_t>() : nullptr,
                    reinterpret_cast<__nv_bfloat16*>(ddyn.data_ptr<at::BFloat16>()),
                    x.stride(0), x.stride(1), stride_pb,
                    static_cast<int>(B), static_cast<int>(L), static_cast<int>(num_heads), head_dim,
                    static_cast<float>(inv_scale)
                );
            } else {
                auto ddyn_f = torch::empty(dyn_w.sizes(), dyn_w.options().dtype(torch::kFloat32));
                inkling2_dyn_sconv_bf16_bwd_ddyn_kernel<KC, HP, float><<<blocks_ddyn, 256, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
                    has_pos ? pos_ids.data_ptr<int64_t>() : nullptr,
                    ddyn_f.data_ptr<float>(),
                    x.stride(0), x.stride(1), stride_pb,
                    static_cast<int>(B), static_cast<int>(L), static_cast<int>(num_heads), head_dim,
                    static_cast<float>(inv_scale)
                );
                ddyn = ddyn_f.to(dyn_w.scalar_type());
            }
        }
    };

    #define DISPATCH_DYN_BWD(KV) \
        if (has_pos) launch(std::integral_constant<int, KV>{}, std::integral_constant<int, 1>{}); \
        else         launch(std::integral_constant<int, KV>{}, std::integral_constant<int, 0>{});

    if (K == 4) { DISPATCH_DYN_BWD(4) }
    else if (K == 3) { DISPATCH_DYN_BWD(3) }
    else if (K == 2) { DISPATCH_DYN_BWD(2) }
    else { DISPATCH_DYN_BWD(1) }
    #undef DISPATCH_DYN_BWD
    INK2_CUDA_CHECK(cudaGetLastError());
    return {dx, ddyn, dstat_part};
}

std::vector<torch::Tensor> inkling2_router_topk128_fwd_cuda(
    torch::Tensor logits, torch::Tensor bias, bool has_bias,
    double route_scale, double norm_eps
) {
    const int64_t T = logits.size(0), E = logits.size(1);
    TORCH_CHECK(E == 128 && logits.scalar_type() == torch::kFloat32, "Router TopK128 requires fp32 [T, 128]");
    auto topk_idx = torch::empty({T, 8}, logits.options().dtype(torch::kInt64));
    auto topk_scores = torch::empty({T, 8}, logits.options().dtype(torch::kFloat32));
    auto topk_weights = torch::empty({T, 8}, logits.options().dtype(torch::kFloat32));
    if (T == 0) return {topk_idx, topk_scores, topk_weights};
    auto bias_f = has_bias ? bias.to(torch::kFloat32).contiguous() : torch::empty({0}, logits.options());
    unsigned blocks = static_cast<unsigned>((T + 7) / 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    inkling2_router_topk128_fwd_sm90_kernel<<<blocks, 256, 0, stream>>>(
        logits.data_ptr<float>(),
        has_bias ? bias_f.data_ptr<float>() : nullptr,
        topk_idx.data_ptr<int64_t>(),
        topk_scores.data_ptr<float>(),
        topk_weights.data_ptr<float>(),
        T, has_bias ? 1 : 0, static_cast<float>(route_scale), static_cast<float>(norm_eps)
    );
    INK2_CUDA_CHECK(cudaGetLastError());
    return {topk_idx, topk_scores, topk_weights};
}

torch::Tensor inkling2_router_topk128_bwd_cuda(
    torch::Tensor grad_w, torch::Tensor topk_idx, torch::Tensor topk_scores, torch::Tensor topk_weights,
    int64_t num_experts, double route_scale, double norm_eps
) {
    const int64_t T = grad_w.size(0);
    auto grad_logits = torch::zeros({T, num_experts}, grad_w.options().dtype(torch::kFloat32));
    if (T == 0) return grad_logits;
    unsigned blocks = static_cast<unsigned>((T + 255) / 256);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    inkling2_router_topk128_bwd_sm90_kernel<<<blocks, 256, 0, stream>>>(
        grad_w.data_ptr<float>(),
        topk_idx.data_ptr<int64_t>(),
        topk_scores.data_ptr<float>(),
        topk_weights.data_ptr<float>(),
        grad_logits.data_ptr<float>(),
        T, num_experts, static_cast<float>(route_scale), static_cast<float>(norm_eps)
    );
    INK2_CUDA_CHECK(cudaGetLastError());
    return grad_logits;
}

std::vector<torch::Tensor> inkling2_route_sort_fwd_cuda(
    torch::Tensor experts, torch::Tensor weights, int64_t num_local_experts, int64_t n_valid
) {
    const int64_t n_rows = experts.size(0);
    const int64_t top_k = experts.size(1);
    TORCH_CHECK(num_local_experts <= 512 && top_k <= 16 && experts.scalar_type() == torch::kInt64,
                "PTX route sort requires E <= 512, top_k <= 16, int64 experts");
    auto opts_i32 = experts.options().dtype(torch::kInt32);
    auto opts_i64 = experts.options().dtype(torch::kInt64);
    const int n_blocks = static_cast<int>((n_rows + 63) / 64);

    auto offs = torch::empty({num_local_experts}, opts_i32);
    auto ok = torch::empty({1}, opts_i32);
    auto dest = torch::empty({n_rows * top_k}, opts_i32);
    auto sorted_tok = torch::empty({n_valid}, opts_i64);
    auto sorted_w = torch::empty({n_valid}, weights.options());
    auto sorted_exp = torch::empty({n_valid}, opts_i64);
    auto inv_map = torch::empty({n_rows, top_k}, opts_i64);

    if (n_rows == 0) {
        offs.zero_();
        ok.fill_(n_valid == 0 ? 1 : 0);
        return {sorted_tok, sorted_w, sorted_exp, offs, inv_map, dest, ok};
    }

    auto hist = torch::empty({n_blocks, num_local_experts}, opts_i32);
    auto block_offs = torch::empty_like(hist);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    inkling2_route_hist_sm90_kernel<<<static_cast<unsigned>(n_blocks), 256, 0, stream>>>(
        experts.data_ptr<int64_t>(), hist.data_ptr<int32_t>(),
        n_rows, static_cast<int>(top_k), static_cast<int>(num_local_experts)
    );
    inkling2_route_scan_sm90_kernel<<<1, 512, 0, stream>>>(
        hist.data_ptr<int32_t>(), offs.data_ptr<int32_t>(), block_offs.data_ptr<int32_t>(),
        ok.data_ptr<int32_t>(), n_blocks, static_cast<int>(num_local_experts), n_valid
    );
    if (weights.scalar_type() == torch::kBFloat16) {
        inkling2_route_place_sm90_kernel<__nv_bfloat16><<<static_cast<unsigned>(n_blocks), 256, 0, stream>>>(
            experts.data_ptr<int64_t>(),
            reinterpret_cast<const __nv_bfloat16*>(weights.data_ptr<at::BFloat16>()),
            block_offs.data_ptr<int32_t>(),
            dest.data_ptr<int32_t>(),
            sorted_tok.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(sorted_w.data_ptr<at::BFloat16>()),
            sorted_exp.data_ptr<int64_t>(),
            inv_map.data_ptr<int64_t>(),
            n_rows, static_cast<int>(top_k), static_cast<int>(num_local_experts), static_cast<int32_t>(n_valid)
        );
    } else {
        auto w_f = weights.to(torch::kFloat32).contiguous();
        auto sw_f = (weights.scalar_type() == torch::kFloat32) ? sorted_w : torch::empty({n_valid}, weights.options().dtype(torch::kFloat32));
        inkling2_route_place_sm90_kernel<float><<<static_cast<unsigned>(n_blocks), 256, 0, stream>>>(
            experts.data_ptr<int64_t>(),
            w_f.data_ptr<float>(),
            block_offs.data_ptr<int32_t>(),
            dest.data_ptr<int32_t>(),
            sorted_tok.data_ptr<int64_t>(),
            sw_f.data_ptr<float>(),
            sorted_exp.data_ptr<int64_t>(),
            inv_map.data_ptr<int64_t>(),
            n_rows, static_cast<int>(top_k), static_cast<int>(num_local_experts), static_cast<int32_t>(n_valid)
        );
        if (weights.scalar_type() != torch::kFloat32) sorted_w = sw_f.to(weights.scalar_type());
    }
    INK2_CUDA_CHECK(cudaGetLastError());
    return {sorted_tok, sorted_w, sorted_exp, offs, inv_map, dest, ok};
}

torch::Tensor inkling2_route_sort_bwd_cuda(
    torch::Tensor grad_sorted_w, torch::Tensor dest, int64_t n_valid
) {
    const int64_t n_slots = dest.numel();
    auto grad_w = torch::empty({n_slots}, grad_sorted_w.options());
    if (n_slots == 0) return grad_w;
    unsigned blocks = static_cast<unsigned>((n_slots + 255) / 256);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (grad_sorted_w.scalar_type() == torch::kBFloat16) {
        inkling2_route_sort_bwd_sm90_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(grad_sorted_w.data_ptr<at::BFloat16>()),
            dest.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(grad_w.data_ptr<at::BFloat16>()),
            n_slots, static_cast<int32_t>(n_valid)
        );
    } else {
        auto g_f = grad_sorted_w.to(torch::kFloat32).contiguous();
        auto out_f = (grad_sorted_w.scalar_type() == torch::kFloat32) ? grad_w : torch::empty({n_slots}, grad_sorted_w.options().dtype(torch::kFloat32));
        inkling2_route_sort_bwd_sm90_kernel<float><<<blocks, 256, 0, stream>>>(
            g_f.data_ptr<float>(),
            dest.data_ptr<int32_t>(),
            out_f.data_ptr<float>(),
            n_slots, static_cast<int32_t>(n_valid)
        );
        if (grad_sorted_w.scalar_type() != torch::kFloat32) grad_w = out_f.to(grad_sorted_w.scalar_type());
    }
    INK2_CUDA_CHECK(cudaGetLastError());
    return grad_w;
}
// 8) Zero-Upcast BF16->FP32 Register MoE Router Linear (0 spills, 0 atomics, 0 [T,H] FP32 alloc)
__global__ void __launch_bounds__(128, 4)
inkling2_bf16_fp32_router_linear_fwd_sm90_kernel(
    const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ Y,
    int64_t T, int64_t E, int64_t H
) {
    __shared__ float s_X[16][68];
    __shared__ float s_W[16][68];

    const int tid = threadIdx.x;
    const int64_t t0 = static_cast<int64_t>(blockIdx.x) * 16;
    const int64_t e0 = static_cast<int64_t>(blockIdx.y) * 16;
    const int row = tid >> 3;         // 0..15
    const int col8 = (tid & 7) << 3;  // 0, 8, ..., 56
    const int tm = row;
    const int te0 = tid & 7;
    const int te1 = te0 + 8;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int64_t k_start = 0; k_start < H; k_start += 64) {
        if (t0 + row < T) {
            uint4 u = reinterpret_cast<const uint4*>(X + (t0 + row) * H + k_start + col8)[0];
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&u);
            float2 f0 = __bfloat1622float2(p2[0]);
            float2 f1 = __bfloat1622float2(p2[1]);
            float2 f2 = __bfloat1622float2(p2[2]);
            float2 f3 = __bfloat1622float2(p2[3]);
            *reinterpret_cast<float4*>(&s_X[row][col8]) = make_float4(f0.x, f0.y, f1.x, f1.y);
            *reinterpret_cast<float4*>(&s_X[row][col8 + 4]) = make_float4(f2.x, f2.y, f3.x, f3.y);
        } else {
            *reinterpret_cast<float4*>(&s_X[row][col8]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4*>(&s_X[row][col8 + 4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (e0 + row < E) {
            const float* w_ptr = W + (e0 + row) * H + k_start + col8;
            *reinterpret_cast<float4*>(&s_W[row][col8]) = *reinterpret_cast<const float4*>(w_ptr);
            *reinterpret_cast<float4*>(&s_W[row][col8 + 4]) = *reinterpret_cast<const float4*>(w_ptr + 4);
        } else {
            *reinterpret_cast<float4*>(&s_W[row][col8]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4*>(&s_W[row][col8 + 4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        __syncthreads();

        #pragma unroll 4
        for (int k = 0; k < 64; k += 4) {
            float4 xv = *reinterpret_cast<const float4*>(&s_X[tm][k]);
            float4 w0 = *reinterpret_cast<const float4*>(&s_W[te0][k]);
            float4 w1 = *reinterpret_cast<const float4*>(&s_W[te1][k]);
            acc0 = fmaf(xv.x, w0.x, fmaf(xv.y, w0.y, fmaf(xv.z, w0.z, fmaf(xv.w, w0.w, acc0))));
            acc1 = fmaf(xv.x, w1.x, fmaf(xv.y, w1.y, fmaf(xv.z, w1.z, fmaf(xv.w, w1.w, acc1))));
        }
        __syncthreads();
    }

    if (t0 + tm < T) {
        if (e0 + te0 < E) Y[(t0 + tm) * E + (e0 + te0)] = acc0;
        if (e0 + te1 < E) Y[(t0 + tm) * E + (e0 + te1)] = acc1;
    }
}

__global__ void __launch_bounds__(128, 4)
inkling2_bf16_fp32_router_linear_bwd_dx_sm90_kernel(
    const float* __restrict__ dY,
    const float* __restrict__ W,
    __nv_bfloat16* __restrict__ dX,
    int64_t T, int64_t E, int64_t H
) {
    __shared__ float s_dY[16][16];
    __shared__ float s_W[16][68];

    const int tid = threadIdx.x;
    const int64_t t0 = static_cast<int64_t>(blockIdx.x) * 16;
    const int64_t h0 = static_cast<int64_t>(blockIdx.y) * 64;
    const int row = tid >> 3;         // 0..15
    const int col8 = (tid & 7) << 3;  // 0, 8, ..., 56

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    for (int64_t e_start = 0; e_start < E; e_start += 16) {
        if (tid < 64) {
            int r = tid >> 2;
            int c4 = (tid & 3) << 2;
            if (t0 + r < T && e_start + c4 + 3 < E && (E & 3) == 0) {
                *reinterpret_cast<float4*>(&s_dY[r][c4]) =
                    *reinterpret_cast<const float4*>(dY + (t0 + r) * E + e_start + c4);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s_dY[r][c4 + j] = (t0 + r < T && e_start + c4 + j < E)
                        ? dY[(t0 + r) * E + e_start + c4 + j]
                        : 0.0f;
                }
            }
        }
        if (e_start + row < E) {
            const float* w_ptr = W + (e_start + row) * H + h0 + col8;
            *reinterpret_cast<float4*>(&s_W[row][col8]) = *reinterpret_cast<const float4*>(w_ptr);
            *reinterpret_cast<float4*>(&s_W[row][col8 + 4]) = *reinterpret_cast<const float4*>(w_ptr + 4);
        } else {
            *reinterpret_cast<float4*>(&s_W[row][col8]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4*>(&s_W[row][col8 + 4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        __syncthreads();

        #pragma unroll
        for (int e = 0; e < 16; ++e) {
            float dy = s_dY[row][e];
            float4 w0 = *reinterpret_cast<const float4*>(&s_W[e][col8]);
            float4 w1 = *reinterpret_cast<const float4*>(&s_W[e][col8 + 4]);
            a0 = fmaf(dy, w0.x, a0);
            a1 = fmaf(dy, w0.y, a1);
            a2 = fmaf(dy, w0.z, a2);
            a3 = fmaf(dy, w0.w, a3);
            a4 = fmaf(dy, w1.x, a4);
            a5 = fmaf(dy, w1.y, a5);
            a6 = fmaf(dy, w1.z, a6);
            a7 = fmaf(dy, w1.w, a7);
        }
        __syncthreads();
    }

    if (t0 + row < T) {
        uint4 out_u;
        __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&out_u);
        p2[0] = __floats2bfloat162_rn(a0, a1);
        p2[1] = __floats2bfloat162_rn(a2, a3);
        p2[2] = __floats2bfloat162_rn(a4, a5);
        p2[3] = __floats2bfloat162_rn(a6, a7);
        reinterpret_cast<uint4*>(dX + (t0 + row) * H + h0 + col8)[0] = out_u;
    }
}

torch::Tensor inkling2_bf16_fp32_router_linear_fwd_cuda(
    torch::Tensor x_bf16, torch::Tensor w_fp32
) {
    const int64_t T = x_bf16.size(0);
    const int64_t H = x_bf16.size(1);
    const int64_t E = w_fp32.size(0);
    auto out = torch::empty({T, E}, w_fp32.options().dtype(torch::kFloat32));
    if (T == 0 || E == 0) return out;
    TORCH_CHECK((H % 64) == 0, "Router hidden size must be a multiple of 64");
    dim3 grid(static_cast<unsigned>((T + 15) / 16), static_cast<unsigned>((E + 15) / 16));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    inkling2_bf16_fp32_router_linear_fwd_sm90_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr<at::BFloat16>()),
        w_fp32.data_ptr<float>(),
        out.data_ptr<float>(),
        T, E, H
    );
    INK2_CUDA_CHECK(cudaGetLastError());
    return out;
}

torch::Tensor inkling2_bf16_fp32_router_linear_bwd_dx_cuda(
    torch::Tensor dy_fp32, torch::Tensor w_fp32
) {
    const int64_t T = dy_fp32.size(0);
    const int64_t E = dy_fp32.size(1);
    const int64_t H = w_fp32.size(1);
    auto dx = torch::empty({T, H}, dy_fp32.options().dtype(torch::kBFloat16));
    if (T == 0 || H == 0) return dx;
    TORCH_CHECK((H % 64) == 0, "Router hidden size must be a multiple of 64");
    dim3 grid(static_cast<unsigned>((T + 15) / 16), static_cast<unsigned>(H / 64));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    inkling2_bf16_fp32_router_linear_bwd_dx_sm90_kernel<<<grid, 128, 0, stream>>>(
        dy_fp32.data_ptr<float>(),
        w_fp32.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(dx.data_ptr<at::BFloat16>()),
        T, E, H
    );
    INK2_CUDA_CHECK(cudaGetLastError());
    return dx;
}
"""


def _is_hopper_cuda(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    cap = torch.cuda.get_device_capability(device)
    return cap[0] == 9


def get_inkling2_sm90_ext(verbose: bool = False) -> Any:
    """JIT-compile and cache the raw Hopper sm_90a CUDA/PTX extension via ``load_inline``.
    Cleanly returns ``None`` on non-Hopper hosts; raises loudly on Hopper compile failure."""
    global _ext_mod
    if not _is_hopper_cuda():
        return None
    if _ext_mod is not None:
        return _ext_mod
    with _ext_lock:
        if _ext_mod is not None:
            return _ext_mod
        sig = hashlib.sha256((INKLING2_SM90_CPP_SOURCE + INKLING2_SM90_CUDA_SOURCE).encode("utf-8")).hexdigest()[:12]
        mod_name = f"inkling2_sm90_ptx_ext_{sig}"
        lock_path = Path(tempfile.gettempdir()) / f"{mod_name}.lock"
        with lock_path.open("a+") as lock_fd:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
            try:
                _ext_mod = load_inline(
                    name=mod_name,
                    cpp_sources=[INKLING2_SM90_CPP_SOURCE],
                    cuda_sources=[INKLING2_SM90_CUDA_SOURCE],
                    functions=[
                        "inkling2_rel_flash_fwd_cuda",
                        "inkling2_rel_flash_bwd_cuda",
                        "inkling2_sconv_fwd_cuda",
                        "inkling2_sconv_bwd_cuda",
                        "inkling2_block_attn_res_fwd_cuda",
                        "inkling2_block_attn_res_bwd_cuda",
                        "inkling2_moe_gather_permute_cuda",
                        "inkling2_moe_gather_reduce_cuda",
                        "inkling2_moe_unpermute_bwd_cuda",
                        "inkling2_softcap_swiglu_fwd_cuda",
                        "inkling2_softcap_swiglu_bwd_cuda",
                        "inkling2_dual_rmsnorm_concat_fwd_cuda",
                        "inkling2_dual_rmsnorm_concat_bwd_cuda",
                        "inkling2_message_gate_combine_fwd_cuda",
                        "inkling2_message_gate_combine_bwd_cuda",
                        "inkling2_dyn_sconv_fwd_cuda",
                        "inkling2_dyn_sconv_bwd_cuda",
                        "inkling2_router_topk128_fwd_cuda",
                        "inkling2_router_topk128_bwd_cuda",
                        "inkling2_route_sort_fwd_cuda",
                        "inkling2_route_sort_bwd_cuda",
                        "inkling2_bf16_fp32_router_linear_fwd_cuda",
                        "inkling2_bf16_fp32_router_linear_bwd_dx_cuda",
                    ],
                    extra_cuda_cflags=CUDA_NVCC_FLAGS,
                    extra_cflags=["-O3"],
                    verbose=verbose,
                )
            finally:
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
    return _ext_mod


# =============================================================================
# 1) Relative-Bias + Dynamic-Sink FlashAttention (Hopper PTX + Exact FP32 Fallback)
# =============================================================================


def _get_first_keys_cached(
    position_ids: torch.Tensor | None,
    window_span: int | None,
    batch: int,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, bool]:
    if position_ids is None:
        idx = torch.arange(seq_len, device=device, dtype=torch.int32)
        first_1d = torch.clamp(idx - window_span, min=0) if window_span is not None else torch.zeros_like(idx)
        return first_1d.unsqueeze(0).expand(batch, seq_len), True

    cache = getattr(position_ids, "_ink2_ptx_first_cache", None)
    if cache is None:
        cache = {}
        try:
            position_ids._ink2_ptx_first_cache = cache  # type: ignore[attr-defined]
        except Exception:
            cache = None
    key = (window_span, batch, seq_len)
    if cache is not None and key in cache:
        return cache[key], False

    idx = torch.arange(seq_len, device=device, dtype=torch.int32)
    if position_ids.shape[0] == 1:
        first_1 = torch.where(position_ids == 0, idx.unsqueeze(0), 0).cummax(dim=-1).values
        if window_span is not None:
            first_1 = torch.maximum(first_1, idx.unsqueeze(0) - window_span)
        first = first_1.expand(batch, seq_len)
    else:
        pos_b = position_ids.expand(batch, -1)
        first = torch.where(pos_b == 0, idx.unsqueeze(0), 0).cummax(dim=-1).values
        if window_span is not None:
            first = torch.maximum(first, idx.unsqueeze(0) - window_span)
    if cache is not None:
        cache[key] = first
    return first, False


def _get_valid_kv_cached(attention_mask: torch.Tensor | None) -> torch.Tensor | None:
    if attention_mask is None:
        return None
    cached = getattr(attention_mask, "_ink2_ptx_valid_kv", None)
    if cached is not None:
        return cached
    valid_kv = (attention_mask > 0).to(torch.int32).contiguous()
    with contextlib.suppress(Exception):
        attention_mask._ink2_ptx_valid_kv = valid_kv  # type: ignore[attr-defined]
    return valid_kv


def eager_rel_sink_attn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float,
    *,
    sliding_window: int | None = None,
    position_ids: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact IEEE FP32/FP64 reference for Inkling2 Relative-Bias + Dynamic-Sink Attention."""
    B, H_Q, S, _ = query.shape
    H_KV = key.shape[1]
    E = position_bias.shape[-1]
    gqa = H_Q // H_KV
    work_dtype = torch.float64 if query.dtype == torch.float64 else torch.float32

    qf = query.to(work_dtype)
    kf = key.to(work_dtype)
    vf = value.to(work_dtype)
    if gqa > 1:
        kf = kf.repeat_interleave(gqa, dim=1)
        vf = vf.repeat_interleave(gqa, dim=1)

    scores = torch.matmul(qf, kf.transpose(-2, -1)) * float(scaling)

    idx = torch.arange(S, device=query.device)
    dist = idx[:, None] - idx[None, :]
    in_ext = (dist >= 0) & (dist < E)
    gather_idx = dist.clamp(0, E - 1)[None, None].expand(B, H_Q, S, S)
    rel = position_bias.to(work_dtype).gather(-1, gather_idx)
    scores = torch.where(in_ext[None, None], scores + rel, scores)

    if position_ids is None:
        doc_ids = torch.zeros((B, S), device=query.device, dtype=torch.long)
    else:
        doc_ids = (position_ids.expand(B, S) == 0).cumsum(dim=-1)
    valid = (dist >= 0)[None, :, :] & (doc_ids[:, :, None] == doc_ids[:, None, :])
    if sliding_window is not None and sliding_window > 0:
        valid = valid & (dist < sliding_window)[None, :, :]
    if attention_mask is not None:
        valid = valid & (attention_mask > 0)[:, None, :]

    scores = scores.masked_fill(~valid[:, None, :, :], float("-inf"))
    scores_with_sink = torch.cat([scores, sinks.to(work_dtype)], dim=-1)
    probs = torch.softmax(scores_with_sink, dim=-1)[..., :-1]
    out_bhsd = torch.matmul(probs, vf)
    return out_bhsd.transpose(1, 2).contiguous().to(query.dtype)


class _Inkling2RelSinkPTXFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        position_bias: torch.Tensor,
        sinks: torch.Tensor,
        first_i32: torch.Tensor,
        valid_kv_i32: torch.Tensor | None,
        sm_scale: float,
        window_span: int | None,
        no_restart_full_doc: bool,
    ) -> torch.Tensor:
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        q_c = (
            query
            if (query.stride(-1) == 1 and query.data_ptr() % 16 == 0 and (query.stride(2) * 2) % 16 == 0)
            else query.contiguous()
        )
        k_c = (
            key
            if (key.stride(-1) == 1 and key.data_ptr() % 16 == 0 and (key.stride(2) * 2) % 16 == 0)
            else key.contiguous()
        )
        v_c = (
            value
            if (value.stride(-1) == 1 and value.data_ptr() % 16 == 0 and (value.stride(2) * 2) % 16 == 0)
            else value.contiguous()
        )
        b_c = position_bias if position_bias.stride(-1) == 1 else position_bias.contiguous()
        s_3d = sinks.squeeze(-1)
        f_c = first_i32 if first_i32.stride(-1) == 1 else first_i32.contiguous()
        has_pad = valid_kv_i32 is not None
        vkv_c = (valid_kv_i32 if valid_kv_i32.stride(-1) == 1 else valid_kv_i32.contiguous()) if has_pad else f_c

        sm_scale_f = float(sm_scale)
        sm_scale_log2 = sm_scale_f * LOG2E
        out_bshd, lse_tot_2 = ext.inkling2_rel_flash_fwd_cuda(
            q_c, k_c, v_c, b_c, s_3d, f_c, vkv_c, has_pad, sm_scale_log2
        )
        compact = getattr(position_bias, "_ink2_rel_compact", None)
        if compact is not None and isinstance(compact, tuple) and len(compact) == 2:
            delattr(position_bias, "_ink2_rel_compact")
            rel_states, rel_proj = compact
            ctx.save_for_backward(q_c, k_c, v_c, s_3d, f_c, vkv_c, out_bshd, lse_tot_2, rel_states, rel_proj)
            ctx.has_compact_bias = True
        else:
            ctx.save_for_backward(q_c, k_c, v_c, b_c, s_3d, f_c, vkv_c, out_bshd, lse_tot_2)
            ctx.has_compact_bias = False
        ctx.meta = (has_pad, sm_scale_f, sm_scale_log2, window_span, bool(no_restart_full_doc), sinks.shape)
        return out_bshd

    @staticmethod
    def backward(ctx: Any, dout_bshd: torch.Tensor) -> tuple[Any, ...]:
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        if ctx.has_compact_bias:
            q_c, k_c, v_c, s_3d, f_c, vkv_c, out_bshd, lse_tot_2, rel_states, rel_proj = ctx.saved_tensors
            with torch.no_grad():
                pb_re = torch.matmul(rel_states, rel_proj).transpose(1, 2)
                b_c = pb_re if pb_re.dtype == torch.bfloat16 else pb_re.to(torch.bfloat16)
                if b_c.stride(-1) != 1:
                    b_c = b_c.contiguous()
        else:
            q_c, k_c, v_c, b_c, s_3d, f_c, vkv_c, out_bshd, lse_tot_2 = ctx.saved_tensors
        has_pad, sm_scale_f, sm_scale_log2, window_span, no_restart_full_doc, sink_shape = ctx.meta
        do_c = dout_bshd if (dout_bshd.is_contiguous() and dout_bshd.data_ptr() % 16 == 0) else dout_bshd.contiguous()
        has_win = window_span is not None and window_span >= 0
        win_val = int(window_span) if has_win else int(q_c.shape[2])
        need_dbias = bool(ctx.needs_input_grad[3])

        dq, dk, dv, dbias, dsink_3d = ext.inkling2_rel_flash_bwd_cuda(
            q_c,
            k_c,
            v_c,
            b_c,
            s_3d,
            f_c,
            vkv_c,
            out_bshd,
            lse_tot_2,
            do_c,
            has_pad,
            has_win,
            win_val,
            need_dbias,
            no_restart_full_doc,
            sm_scale_f,
            sm_scale_log2,
        )
        return (
            dq if ctx.needs_input_grad[0] else None,
            dk if ctx.needs_input_grad[1] else None,
            dv if ctx.needs_input_grad[2] else None,
            dbias if need_dbias else None,
            dsink_3d.view(sink_shape) if ctx.needs_input_grad[4] else None,
            None,
            None,
            None,
            None,
            None,
        )


def inkling2_rel_sink_flash_attn_ptx(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    scaling: float | None = None,
    *,
    attention_mask: torch.Tensor | None = None,
    sliding_window: int | None = None,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Hopper sm_90a raw PTX WGMMA Relative-Bias + Dynamic-Sink FlashAttention with exact FP32 fallback."""
    B, _, S, D = query.shape
    scale = (D**-0.5) if scaling is None else float(scaling)
    if (
        query.is_cuda
        and query.dtype == torch.bfloat16
        and key.dtype == torch.bfloat16
        and value.dtype == torch.bfloat16
        and position_bias.dtype == torch.bfloat16
        and sinks.dtype == torch.bfloat16
        and D == 128
        and _is_hopper_cuda(query.device)
        and get_inkling2_sm90_ext() is not None
    ):
        win_span: int | None = (
            int(sliding_window) - 1 if (sliding_window is not None and int(sliding_window) > 0) else None
        )
        first, no_restart = _get_first_keys_cached(position_ids, win_span, B, S, query.device)
        valid_kv = _get_valid_kv_cached(attention_mask)
        return _Inkling2RelSinkPTXFn.apply(
            query, key, value, position_bias, sinks, first, valid_kv, scale, win_span, no_restart
        )
    return eager_rel_sink_attn(
        query,
        key,
        value,
        position_bias,
        sinks,
        scale,
        sliding_window=sliding_window,
        position_ids=position_ids,
        attention_mask=attention_mask,
    )


# 2) Shift-Register ShortConv (k=1..4) Fwd + 1-Pass Bwd + @takes_legacy_cache_names-Safe Patcher
# =============================================================================


def eager_short_conv(
    hidden_states: torch.Tensor,
    weight_dk: torch.Tensor,
    bias: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact IEEE FP32/FP64 reference for `(causal_conv1d(x, activation=None) + x) / sqrt(K + 1)`."""
    work_dtype = torch.float64 if hidden_states.dtype == torch.float64 else torch.float32
    B, L, D = hidden_states.shape
    w_dk = weight_dk.squeeze(1) if weight_dk.ndim == 3 else weight_dk
    K = w_dk.shape[-1]
    inv_scale = 1.0 / math.sqrt(K + 1)
    xf = hidden_states.to(work_dtype)
    wf = w_dk.to(work_dtype)

    acc = xf.clone()
    if bias is not None:
        acc = acc + bias.to(work_dtype).view(1, 1, D)

    if position_ids is None:
        pos = torch.arange(L, device=hidden_states.device, dtype=torch.long).unsqueeze(0).expand(B, L)
    else:
        pos = position_ids.to(torch.long).expand(B, L)

    for lag in range(K):
        w_lag = wf[:, K - 1 - lag].view(1, 1, D)
        if lag == 0:
            acc = acc + w_lag * xf
        else:
            x_shift = F.pad(xf[:, :-lag, :], (0, 0, lag, 0))
            valid = (pos >= lag).to(work_dtype).unsqueeze(-1)
            acc = acc + (w_lag * x_shift) * valid
    return (acc * inv_scale).to(hidden_states.dtype)


class _Ink2ShortConvPTXFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w_dk: torch.Tensor,
        bias: torch.Tensor | None,
        pos_ids: torch.Tensor | None,
        inv_scale: float,
    ) -> torch.Tensor:
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        x_c = x.contiguous()
        w_c = w_dk.contiguous()
        has_bias = bias is not None
        b_c = bias.contiguous() if has_bias else x_c
        has_pos = pos_ids is not None
        p_c = pos_ids.to(torch.int64).contiguous() if has_pos else x_c.new_empty(0, dtype=torch.int64)
        out = ext.inkling2_sconv_fwd_cuda(x_c, w_c, b_c, p_c, has_bias, has_pos, float(inv_scale))
        ctx.save_for_backward(x_c, w_c, p_c)
        ctx.meta = (has_bias, has_pos, float(inv_scale), bias.dtype if has_bias else None)
        return out

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor) -> tuple[Any, ...]:
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        x_c, w_c, p_c = ctx.saved_tensors
        has_bias, has_pos, inv_scale, b_dtype = ctx.meta
        dy_c = dout.contiguous()
        dx, dw_part, db_part = ext.inkling2_sconv_bwd_cuda(dy_c, x_c, w_c, p_c, has_bias, has_pos, inv_scale)
        dw = dw_part.sum(dim=0).to(w_c.dtype)
        db = db_part.sum(dim=0).to(b_dtype) if has_bias else None
        return dx, dw, db, None, None


def ink2_fused_short_conv_ptx(
    hidden_states: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv1d_bias: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Raw PTX uint4 Shift-Register ShortConv (k=1..4) with exact IEEE FP32/CPU fallback."""
    w_dk = conv1d_weight.squeeze(1) if conv1d_weight.ndim == 3 else conv1d_weight
    K = w_dk.shape[-1]
    D = hidden_states.shape[-1]
    if (
        hidden_states.is_cuda
        and hidden_states.dtype == torch.bfloat16
        and w_dk.dtype == torch.bfloat16
        and (conv1d_bias is None or conv1d_bias.dtype == torch.bfloat16)
        and 1 <= K <= 4
        and (D % 8) == 0
        and _is_hopper_cuda(hidden_states.device)
        and get_inkling2_sm90_ext() is not None
    ):
        inv_scale = 1.0 / math.sqrt(K + 1)
        return _Ink2ShortConvPTXFn.apply(hidden_states, w_dk, conv1d_bias, position_ids, inv_scale)
    return eager_short_conv(hidden_states, w_dk, conv1d_bias, position_ids)


# 3) Single-Pass Online-ex2 BlockAttnResidual (Hopper PTX + Exact FP32/FP64 Fallback)
# =============================================================================


def eager_block_attn_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    eps: float = 1e-6,
    norm_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    work_dtype = torch.float64 if partial_block_states.dtype == torch.float64 else torch.float32
    D = partial_block_states.shape[-1]
    q_2d = queries.reshape(-1, D).to(work_dtype)
    stacked = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).to(work_dtype)
    rstd = torch.rsqrt(stacked.square().mean(dim=-1, keepdim=True) + float(eps))
    normed = stacked * rstd
    if norm_weight is not None:
        normed = normed * norm_weight.to(work_dtype)
    weights = (normed @ q_2d.T * (D**-0.5)).softmax(dim=-2)
    return weights.transpose(-1, -2) @ normed


class _BlockAttnResPTXFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        queries: torch.Tensor,
        norm_weight: torch.Tensor | None,
        eps: float,
    ) -> torch.Tensor:
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        orig_lead = partial_block_states.shape[:-1]
        D = partial_block_states.shape[-1]
        n_fin = block_states.shape[-2]
        Q = queries.shape[0]
        M = partial_block_states.numel() // D if D > 0 else 0
        if M == 0:
            out = torch.empty(*orig_lead, Q, D, device=partial_block_states.device, dtype=torch.float32)
            ctx.save_for_backward(block_states, partial_block_states, queries, norm_weight)
            ctx.meta = (True,)
            return out

        bs_flat = block_states.reshape(M, n_fin, D).contiguous()
        ps_flat = partial_block_states.reshape(M, D).contiguous()
        q_f32 = queries.float().contiguous()
        has_nw = norm_weight is not None
        nw_f32 = norm_weight.float().contiguous() if has_nw else ps_flat.new_empty(0, dtype=torch.float32)
        out, rstd, lse2, scores = ext.inkling2_block_attn_res_fwd_cuda(
            bs_flat, ps_flat, q_f32, nw_f32, has_nw, float(eps)
        )
        ctx.save_for_backward(bs_flat, ps_flat, q_f32, nw_f32, rstd, lse2, scores)
        ctx.meta = (
            False,
            has_nw,
            block_states.shape,
            partial_block_states.shape,
            queries.dtype,
            norm_weight.dtype if has_nw else None,
        )
        return out.view(*orig_lead, Q, D)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
        if ctx.meta[0]:
            bs, ps, q, nw = ctx.saved_tensors
            return (
                torch.zeros_like(bs) if ctx.needs_input_grad[0] else None,
                torch.zeros_like(ps) if ctx.needs_input_grad[1] else None,
                torch.zeros_like(q) if ctx.needs_input_grad[2] else None,
                torch.zeros_like(nw) if (nw is not None and ctx.needs_input_grad[3]) else None,
                None,
            )
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        _, has_nw, orig_bs_shape, orig_ps_shape, q_dtype, nw_dtype = ctx.meta
        bs_flat, ps_flat, q_f32, nw_f32, rstd, lse2, scores = ctx.saved_tensors
        M, n_fin, D = bs_flat.shape
        Q = q_f32.shape[0]
        dout_flat = grad_out.reshape(M, Q, D).float().contiguous()

        need_dblock = bool(ctx.needs_input_grad[0]) and n_fin > 0
        need_dpartial = bool(ctx.needs_input_grad[1])
        need_dq = bool(ctx.needs_input_grad[2])
        need_dnw = bool(ctx.needs_input_grad[3]) and has_nw

        d_bs, d_ps, dq_part, dnw_part = ext.inkling2_block_attn_res_bwd_cuda(
            bs_flat,
            ps_flat,
            q_f32,
            nw_f32,
            dout_flat,
            rstd,
            lse2,
            scores,
            has_nw,
            need_dblock,
            need_dpartial,
            need_dq,
            need_dnw,
        )
        out_dbs = (
            d_bs.view(orig_bs_shape)
            if need_dblock
            else (
                torch.zeros(orig_bs_shape, device=bs_flat.device, dtype=bs_flat.dtype)
                if ctx.needs_input_grad[0]
                else None
            )
        )
        return (
            out_dbs,
            d_ps.view(orig_ps_shape) if need_dpartial else None,
            dq_part.sum(dim=0).to(q_dtype) if need_dq else None,
            dnw_part.sum(dim=0).to(nw_dtype) if need_dnw else None,
            None,
        )


def block_attn_residual_ptx(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    eps: float = 1e-6,
    norm_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Raw PTX single-pass online-ex2 BlockAttnResidual with exact FP32/FP64 fallback."""
    D = partial_block_states.shape[-1]
    q_2d = queries.reshape(-1, D)
    n_total = block_states.shape[-2] + 1
    Q = q_2d.shape[0]
    if (
        block_states.is_cuda
        and partial_block_states.is_cuda
        and q_2d.is_cuda
        and block_states.dtype != torch.float64
        and partial_block_states.dtype != torch.float64
        and q_2d.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and 1 <= n_total <= _MAX_RES_BLOCKS
        and 1 <= Q <= _MAX_RES_QUERIES
        and _is_hopper_cuda(partial_block_states.device)
        and get_inkling2_sm90_ext() is not None
    ):
        return _BlockAttnResPTXFn.apply(block_states, partial_block_states, q_2d, norm_weight, float(eps))
    return eager_block_attn_residual(block_states, partial_block_states, q_2d, eps=eps, norm_weight=norm_weight)


class _SoftcapSwiGLUPTXFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gu: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
        orig_shape = gu.shape
        two_w = orig_shape[-1]
        w = two_w // 2
        gu_2d = gu.contiguous().view(-1, two_w)
        gcap = float(gate_cap) if (gate_cap is not None and float(gate_cap) > 0.0) else 0.0
        ucap = float(up_cap) if (up_cap is not None and float(up_cap) > 0.0) else 0.0
        ext = get_inkling2_sm90_ext() if (gu_2d.is_cuda and _is_hopper_cuda(gu_2d.device)) else None
        ctx.save_for_backward(gu_2d)
        ctx.meta = (gcap, ucap, orig_shape)
        if ext is not None and gu_2d.dtype == torch.bfloat16 and (w % 8) == 0:
            out_2d = ext.inkling2_softcap_swiglu_fwd_cuda(gu_2d, gcap, ucap)
            return out_2d.view(*orig_shape[:-1], w)
        work = torch.float64 if gu_2d.dtype == torch.float64 else torch.float32
        g = gu_2d[:, :w].to(work)
        u = gu_2d[:, w:].to(work)
        gc = (gcap * torch.tanh(g / gcap)) if gcap > 0.0 else g
        uc = (ucap * torch.tanh(u / ucap)) if ucap > 0.0 else u
        # Exact Inkling2SoftcappedSwiGLU: sigmoid sees raw gate!
        return (gc * torch.sigmoid(g) * uc).to(gu_2d.dtype).view(*orig_shape[:-1], w)

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor) -> tuple[Any, ...]:
        (gu_2d,) = ctx.saved_tensors
        gcap, ucap, orig_shape = ctx.meta
        w = orig_shape[-1] // 2
        do_2d = dout.contiguous().view(-1, w)
        ext = get_inkling2_sm90_ext() if (gu_2d.is_cuda and _is_hopper_cuda(gu_2d.device)) else None
        if ext is not None and gu_2d.dtype == torch.bfloat16 and do_2d.dtype == torch.bfloat16 and (w % 8) == 0:
            dgu_2d = ext.inkling2_softcap_swiglu_bwd_cuda(do_2d, gu_2d, gcap, ucap)
            return dgu_2d.view(orig_shape), None, None
        work = torch.float64 if gu_2d.dtype == torch.float64 else torch.float32
        do_f = do_2d.to(work)
        g = gu_2d[:, :w].to(work)
        u = gu_2d[:, w:].to(work)
        if gcap > 0.0:
            tg = torch.tanh(g / gcap)
            gc = gcap * tg
            dgc = 1.0 - tg * tg
        else:
            gc = g
            dgc = 1.0
        if ucap > 0.0:
            tu = torch.tanh(u / ucap)
            uc = ucap * tu
            duc = 1.0 - tu * tu
        else:
            uc = u
            duc = 1.0
        sig = torch.sigmoid(g)
        dg = do_f * uc * (sig * (dgc + gc * (1.0 - sig)))
        du = do_f * (gc * sig) * duc
        return torch.cat([dg, du], dim=-1).to(gu_2d.dtype).view(orig_shape), None, None


def ink2_moe_gather_permute_ptx(
    tokens: torch.Tensor,
    sorted_token_idx: torch.Tensor,
) -> torch.Tensor | None:
    """Raw PTX uint4 128-bit gather permute (`tokens[sorted_token_idx]`), or None if ineligible."""
    if not (
        tokens.is_cuda
        and tokens.dtype == torch.bfloat16
        and tokens.ndim == 2
        and (tokens.shape[1] % 8) == 0
        and sorted_token_idx.dtype == torch.int64
        and _is_hopper_cuda(tokens.device)
    ):
        return None
    ext = get_inkling2_sm90_ext()
    if ext is None:
        return None
    return ext.inkling2_moe_gather_permute_cuda(tokens.contiguous(), sorted_token_idx.contiguous())


def ink2_moe_gather_reduce_rows_ptx(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Raw PTX uint4 0-atomic gather-reduce (`out[r] = sum_k w[j] * src[j]`), or None if ineligible."""
    if not (
        src.is_cuda
        and src.dtype in (torch.bfloat16, torch.float32)
        and src.ndim == 2
        and inv_map.dtype == torch.int64
        and _is_hopper_cuda(src.device)
    ):
        return None
    ext = get_inkling2_sm90_ext()
    if ext is None:
        return None
    has_w = weight is not None
    w_c = weight.contiguous() if has_w else src
    return ext.inkling2_moe_gather_reduce_cuda(
        src.contiguous(), w_c, inv_map.contiguous(), int(inv_map.shape[1]), has_w
    )


def ink2_moe_unpermute_bwd_ptx(
    grad_out: torch.Tensor,
    exp_out: torch.Tensor | None,
    sorted_weights: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    need_gw: bool,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Raw PTX uint4 0-atomic unpermute backward (row-strided `grad_out` supported), or None if ineligible."""
    if not (
        grad_out.is_cuda
        and grad_out.dtype == torch.bfloat16
        and (grad_out.shape[-1] % 8) == 0
        and (grad_out.stride(0) % 8) == 0
        and grad_out.stride(-1) == 1
        and sorted_weights.dtype in (torch.bfloat16, torch.float32)
        and sorted_token_idx.dtype == torch.int64
        and (not need_gw or (exp_out is not None and exp_out.dtype == torch.bfloat16))
        and _is_hopper_cuda(grad_out.device)
    ):
        return None
    ext = get_inkling2_sm90_ext()
    if ext is None:
        return None
    eo_c = exp_out.contiguous() if (need_gw and exp_out is not None) else grad_out
    ge, gw = ext.inkling2_moe_unpermute_bwd_cuda(
        grad_out, eo_c, sorted_weights.contiguous(), sorted_token_idx.contiguous(), bool(need_gw)
    )
    return ge, gw


def ink2_packed_softcap_swiglu_ptx(
    gu: torch.Tensor, gate_cap: float | None = 4.0, up_cap: float | None = 25.0
) -> torch.Tensor:
    gcap = float(gate_cap) if (gate_cap is not None and float(gate_cap) > 0.0) else 0.0
    ucap = float(up_cap) if (up_cap is not None and float(up_cap) > 0.0) else 0.0
    return _SoftcapSwiGLUPTXFn.apply(gu, gcap, ucap)


# =============================================================================
# 5) Raw PTX Inkling2LoopMessageGate: Dual-RMSNorm+Concat & Tanh-Gate Combine
# =============================================================================


class _DualRMSNormConcatPTXFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        h: torch.Tensor,
        m: torch.Tensor,
        weight: torch.Tensor | None,
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        orig_shape = h.shape
        D = orig_shape[-1]
        h_2d = h.contiguous().view(-1, D)
        m_2d = m.contiguous().view(-1, D)
        has_w = weight is not None
        w_f32 = weight.float().contiguous() if has_w else h_2d.new_empty(0, dtype=torch.float32)
        out_bf16 = out_dtype == torch.bfloat16
        out_2d, rstd_h, rstd_m = ext.inkling2_dual_rmsnorm_concat_fwd_cuda(
            h_2d, m_2d, w_f32, has_w, float(eps), out_bf16
        )
        ctx.save_for_backward(h_2d, m_2d, w_f32, rstd_h, rstd_m)
        ctx.meta = (has_w, orig_shape, weight.dtype if has_w else None)
        return out_2d.view(*orig_shape[:-1], 2 * D)

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor) -> tuple[Any, ...]:
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        h_2d, m_2d, w_f32, rstd_h, rstd_m = ctx.saved_tensors
        has_w, orig_shape, w_dtype = ctx.meta
        D = orig_shape[-1]
        do_2d = dout.contiguous().view(-1, 2 * D)
        if do_2d.dtype not in (torch.bfloat16, torch.float32):
            do_2d = do_2d.float()
        need_dh = bool(ctx.needs_input_grad[0])
        need_dm = bool(ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2]) and has_w
        dh_2d, dm_2d, dw_part = ext.inkling2_dual_rmsnorm_concat_bwd_cuda(
            do_2d, h_2d, m_2d, w_f32, rstd_h, rstd_m, has_w, need_dh, need_dm, need_dw
        )
        return (
            dh_2d.view(orig_shape) if need_dh else None,
            dm_2d.view(orig_shape) if need_dm else None,
            dw_part.sum(dim=0).to(w_dtype) if need_dw else None,
            None,
            None,
        )


def ink2_dual_rmsnorm_concat_ptx(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    norm_weight: torch.Tensor | None,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor | None:
    """Fused `[RMSNorm(h.float()) | RMSNorm(m.float())].to(out_dtype)` in 1 PTX pass, or None if ineligible."""
    if not (
        hidden_states.is_cuda
        and message.is_cuda
        and hidden_states.shape == message.shape
        and hidden_states.dtype in (torch.bfloat16, torch.float32)
        and message.dtype in (torch.bfloat16, torch.float32)
        and out_dtype in (torch.bfloat16, torch.float32)
        and (norm_weight is None or not hasattr(norm_weight, "to_local"))
        and _is_hopper_cuda(hidden_states.device)
        and get_inkling2_sm90_ext() is not None
    ):
        return None
    return _DualRMSNormConcatPTXFn.apply(hidden_states, message, norm_weight, float(eps), out_dtype)


class _MessageGateCombinePTXFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        h: torch.Tensor,
        m: torch.Tensor,
        fg: torch.Tensor,
        mg: torch.Tensor,
    ) -> torch.Tensor:
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        h_c = h.contiguous()
        m_c = m.contiguous()
        fg_c = fg.contiguous()
        mg_c = mg.contiguous()
        out = ext.inkling2_message_gate_combine_fwd_cuda(h_c, m_c, fg_c, mg_c)
        ctx.save_for_backward(h_c, m_c, fg_c, mg_c)
        return out

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor) -> tuple[Any, ...]:
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        h_c, m_c, fg_c, mg_c = ctx.saved_tensors
        do_c = dout.float().contiguous()
        need_dh = bool(ctx.needs_input_grad[0])
        need_dm = bool(ctx.needs_input_grad[1])
        need_dfg = bool(ctx.needs_input_grad[2])
        need_dmg = bool(ctx.needs_input_grad[3])
        dh, dm, dfg, dmg = ext.inkling2_message_gate_combine_bwd_cuda(
            do_c, h_c, m_c, fg_c, mg_c, need_dh, need_dm, need_dfg, need_dmg
        )
        return (
            dh if need_dh else None,
            dm if need_dm else None,
            dfg if need_dfg else None,
            dmg if need_dmg else None,
        )


def ink2_message_gate_combine_ptx(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    forget_logits: torch.Tensor,
    message_logits: torch.Tensor,
) -> torch.Tensor | None:
    """Fused `(1 - tanh(fg)) * h + tanh(mg) * m` in 1 PTX pass (fp32 out), or None if ineligible."""
    if not (
        hidden_states.is_cuda
        and message.is_cuda
        and forget_logits.is_cuda
        and message_logits.is_cuda
        and hidden_states.shape == message.shape == forget_logits.shape == message_logits.shape
        and hidden_states.dtype in (torch.bfloat16, torch.float32)
        and message.dtype in (torch.bfloat16, torch.float32)
        and forget_logits.dtype == message_logits.dtype
        and forget_logits.dtype in (torch.bfloat16, torch.float32)
        and _is_hopper_cuda(hidden_states.device)
        and get_inkling2_sm90_ext() is not None
    ):
        return None
    return _MessageGateCombinePTXFn.apply(hidden_states, message, forget_logits, message_logits)


# =============================================================================
# 6) Raw PTX Inkling2LoopDynamicShortConvolution & Warp-Register TopKRouter
# =============================================================================


class _DynShortConvPTXFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        static_w: torch.Tensor,
        dyn_w: torch.Tensor,
        pos_ids: torch.Tensor | None,
        num_heads: int,
        inv_scale: float,
    ) -> torch.Tensor:
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        x_c = x.contiguous()
        sw_c = static_w.contiguous()
        dw_c = dyn_w.contiguous()
        has_pos = pos_ids is not None
        p_c = pos_ids.to(torch.int64).contiguous() if has_pos else x_c.new_empty(0, dtype=torch.int64)
        out = ext.inkling2_dyn_sconv_fwd_cuda(x_c, sw_c, dw_c, p_c, int(num_heads), has_pos, float(inv_scale))
        ctx.save_for_backward(x_c, sw_c, dw_c, p_c)
        ctx.meta = (int(num_heads), has_pos, float(inv_scale), static_w.dtype)
        return out

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor) -> tuple[Any, ...]:
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        x_c, sw_c, dw_c, p_c = ctx.saved_tensors
        num_heads, has_pos, inv_scale, sw_dtype = ctx.meta
        dy_c = dout.contiguous()
        need_dx = bool(ctx.needs_input_grad[0])
        need_dstat = bool(ctx.needs_input_grad[1])
        need_ddyn = bool(ctx.needs_input_grad[2])
        dx, ddyn, dstat_part = ext.inkling2_dyn_sconv_bwd_cuda(
            dy_c,
            x_c,
            sw_c,
            dw_c,
            p_c,
            num_heads,
            has_pos,
            inv_scale,
            need_dx,
            need_ddyn,
            need_dstat,
        )
        return (
            dx if need_dx else None,
            dstat_part.sum(dim=0).to(sw_dtype) if need_dstat else None,
            ddyn if need_ddyn else None,
            None,
            None,
            None,
        )


def ink2_dynamic_short_conv_ptx(
    hidden_states: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weights: torch.Tensor,
    num_heads: int,
    position_ids: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Fused shift-register DynamicShortConv (k=1..4, BF16) without `[B, S, D, K]` unfold/flip copies."""
    if static_weight.ndim != 2:
        return None
    K, D = static_weight.shape
    if not (
        hidden_states.is_cuda
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.ndim == 3
        and hidden_states.shape[-1] == D
        and 1 <= K <= 4
        and num_heads > 0
        and (D % num_heads) == 0
        and dynamic_weights.dtype in (torch.bfloat16, torch.float32)
        and _is_hopper_cuda(hidden_states.device)
        and get_inkling2_sm90_ext() is not None
    ):
        return None
    inv_scale = 1.0 / math.sqrt(2 * K + 1)
    dw_4d = dynamic_weights.reshape(hidden_states.shape[0], hidden_states.shape[1], num_heads, K)
    return _DynShortConvPTXFn.apply(hidden_states, static_weight, dw_4d, position_ids, int(num_heads), inv_scale)


class _RouterTopK128PTXFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        logits: torch.Tensor,
        bias: torch.Tensor | None,
        route_scale: float,
        norm_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        logits_f = logits.float().contiguous()
        has_bias = bias is not None
        bias_c = bias.contiguous() if has_bias else logits_f.new_empty(0)
        topk_idx, topk_scores, topk_weights = ext.inkling2_router_topk128_fwd_cuda(
            logits_f, bias_c, has_bias, float(route_scale), float(norm_eps)
        )
        ctx.save_for_backward(topk_idx, topk_scores, topk_weights)
        ctx.meta = (logits_f.shape[1], float(route_scale), float(norm_eps), logits.dtype)
        ctx.mark_non_differentiable(topk_idx)
        return topk_idx, topk_weights

    @staticmethod
    def backward(ctx: Any, _g_idx: Any, grad_w: torch.Tensor) -> tuple[Any, ...]:
        if grad_w is None or not ctx.needs_input_grad[0]:
            return None, None, None, None
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        topk_idx, topk_scores, topk_weights = ctx.saved_tensors
        num_experts, route_scale, norm_eps, in_dtype = ctx.meta
        gl = ext.inkling2_router_topk128_bwd_cuda(
            grad_w.float().contiguous(),
            topk_idx,
            topk_scores,
            topk_weights,
            int(num_experts),
            route_scale,
            norm_eps,
        )
        return gl.to(in_dtype), None, None, None


def ink2_router_topk128_ptx(
    router_logits: torch.Tensor,
    bias: torch.Tensor | None,
    route_scale: float,
    norm_eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Single-warp register Top-8 sigmoid router for E=128 (0 spills, 0 atomics), or None if ineligible."""
    if not (
        router_logits.is_cuda
        and router_logits.ndim == 2
        and router_logits.shape[1] == 128
        and router_logits.dtype in (torch.float32, torch.bfloat16)
        and _is_hopper_cuda(router_logits.device)
        and get_inkling2_sm90_ext() is not None
    ):
        return None
    return _RouterTopK128PTXFn.apply(router_logits, bias, float(route_scale), float(norm_eps))


class _RouteSortPTXFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        weights: torch.Tensor,
        experts: torch.Tensor,
        num_local_experts: int,
        n_valid: int,
        err_msg: str,
    ):
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        sorted_tok, sorted_w, sorted_exp, offs, inv_map, dest, ok = ext.inkling2_route_sort_fwd_cuda(
            experts.contiguous(), weights.contiguous(), int(num_local_experts), int(n_valid)
        )
        torch._assert_async(ok, err_msg)
        ctx.save_for_backward(dest)
        ctx.meta = (weights.shape, int(n_valid))
        ctx.mark_non_differentiable(sorted_tok, sorted_exp, offs, inv_map)
        ctx.set_materialize_grads(False)
        return sorted_tok, sorted_w, sorted_exp, offs, inv_map

    @staticmethod
    def backward(ctx: Any, _tok_g: Any, sorted_w_grad: torch.Tensor | None, _e_g: Any, _o_g: Any, _im_g: Any):
        if sorted_w_grad is None:
            return None, None, None, None, None
        (dest,) = ctx.saved_tensors
        w_shape, n_valid = ctx.meta
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        grad = ext.inkling2_route_sort_bwd_cuda(sorted_w_grad.contiguous(), dest, n_valid)
        return grad.view(w_shape), None, None, None, None


def ink2_route_sort_ptx(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None,
    err_msg: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Zero-Triton Hopper PTX counting sort for MoE routing (E <= 512, top_k <= 16), or None if ineligible."""
    if not (
        experts.is_cuda
        and experts.dtype == torch.int64
        and experts.ndim == 2
        and 1 <= experts.shape[1] <= 16
        and 1 <= num_local_experts <= 512
        and weights.dtype in (torch.float32, torch.bfloat16)
        and _is_hopper_cuda(experts.device)
        and get_inkling2_sm90_ext() is not None
    ):
        return None
    n_valid = experts.shape[0] * experts.shape[1] if counts is None else sum(counts)
    return _RouteSortPTXFn.apply(weights, experts, int(num_local_experts), int(n_valid), err_msg)


class _Ink2FusedMessageGateProjCombineFn(torch.autograd.Function):
    """Memory-optimal Inkling2LoopMessageGate: fuses frozen forget/message projections with PTX combine so only
    compact ``gate_hidden`` (~0.5 MiB) is saved instead of ``fg_logits + mg_logits`` (36 MiB per gate)."""

    @staticmethod
    def forward(
        ctx: Any,
        h: torch.Tensor,
        m: torch.Tensor,
        gate_hidden: torch.Tensor,
        w_fg: torch.Tensor,
        b_fg: torch.Tensor | None,
        w_mg: torch.Tensor,
        b_mg: torch.Tensor | None,
    ) -> torch.Tensor:
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        h_c = h.contiguous()
        m_c = m.contiguous()
        gh_c = gate_hidden.contiguous()
        gh_in = gh_c if gh_c.dtype == w_fg.dtype else gh_c.to(w_fg.dtype)
        fg = F.linear(gh_in, w_fg, b_fg).contiguous()
        mg = F.linear(gh_in, w_mg, b_mg).contiguous()
        out = ext.inkling2_message_gate_combine_fwd_cuda(h_c, m_c, fg, mg)
        ctx.save_for_backward(h_c, m_c, gh_c, w_fg, b_fg, w_mg, b_mg)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        h_c, m_c, gh_c, w_fg, b_fg, w_mg, b_mg = ctx.saved_tensors
        need_dh = bool(ctx.needs_input_grad[0])
        need_dm = bool(ctx.needs_input_grad[1])
        need_dgh = bool(ctx.needs_input_grad[2])
        with torch.no_grad():
            gh_in = gh_c if gh_c.dtype == w_fg.dtype else gh_c.to(w_fg.dtype)
            fg = F.linear(gh_in, w_fg, b_fg).contiguous()
            mg = F.linear(gh_in, w_mg, b_mg).contiguous()
        go_c = grad_out.contiguous() if grad_out.dtype == torch.float32 else grad_out.contiguous().float()
        dh, dm, dfg, dmg = ext.inkling2_message_gate_combine_bwd_cuda(
            go_c, h_c, m_c, fg, mg, need_dh, need_dm, need_dgh, need_dgh
        )
        dgh = None
        if need_dgh:
            dfg_2d = dfg.reshape(-1, dfg.shape[-1])
            dmg_2d = dmg.reshape(-1, dmg.shape[-1])
            dgh_2d = torch.mm(dfg_2d, w_fg)
            dgh_2d.addmm_(dmg_2d, w_mg)
            dgh = dgh_2d.view(gh_c.shape)
            if dgh.dtype != gh_c.dtype:
                dgh = dgh.to(gh_c.dtype)
        return (
            dh if need_dh else None,
            dm if need_dm else None,
            dgh,
            None,
            None,
            None,
            None,
        )


def ink2_fused_message_gate_proj_combine_ptx(
    h: torch.Tensor,
    m: torch.Tensor,
    gate_hidden: torch.Tensor,
    forget_proj: nn.Module,
    message_proj: nn.Module,
) -> torch.Tensor | None:
    """Fast memory-optimal frozen projection + raw PTX tanh-gate combine for Inkling2LoopMessageGate."""
    if (
        type(forget_proj) is not nn.Linear
        or type(message_proj) is not nn.Linear
        or forget_proj._forward_hooks
        or forget_proj._forward_pre_hooks
        or message_proj._forward_hooks
        or message_proj._forward_pre_hooks
    ):
        return None
    w_fg, b_fg = forget_proj.weight, forget_proj.bias
    w_mg, b_mg = message_proj.weight, message_proj.bias
    if (
        w_fg.requires_grad
        or w_mg.requires_grad
        or (b_fg is not None and b_fg.requires_grad)
        or (b_mg is not None and b_mg.requires_grad)
        or w_fg.dtype != w_mg.dtype
        or w_fg.dtype not in (torch.bfloat16, torch.float32)
        or h.dtype not in (torch.bfloat16, torch.float32)
        or m.dtype not in (torch.bfloat16, torch.float32)
        or not (h.is_cuda and m.is_cuda and gate_hidden.is_cuda and w_fg.is_cuda and w_mg.is_cuda)
        or not _is_hopper_cuda(h.device)
        or get_inkling2_sm90_ext() is None
    ):
        return None
    return _Ink2FusedMessageGateProjCombineFn.apply(h, m, gate_hidden, w_fg, b_fg, w_mg, b_mg)


class _FusedFrozenBaseLoRALinearFn(torch.autograd.Function):
    """Zero-extra-output-buffer fused frozen-base LoRA linear (cuBLAS in-place epilogue ``addmm_``).
    Eliminates 3 intermediate ``[M, out]`` allocations and 2 elementwise kernels per LoRA linear call."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        base_weight: torch.Tensor,
        base_bias: torch.Tensor | None,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        dt = x_2d.dtype
        w_base = base_weight if base_weight.dtype == dt else base_weight.to(dt)
        a_w = lora_a if lora_a.dtype == dt else lora_a.to(dt)
        b_w = lora_b if lora_b.dtype == dt else lora_b.to(dt)
        h = torch.mm(x_2d, a_w.t())
        if base_bias is not None:
            bb = base_bias if base_bias.dtype == dt else base_bias.to(dt)
            out = torch.addmm(bb, x_2d, w_base.t())
        else:
            out = torch.mm(x_2d, w_base.t())
        out.addmm_(h, b_w.t(), beta=1.0, alpha=scaling)
        ctx.save_for_backward(x_2d, h, base_weight, lora_a, lora_b)
        ctx.orig_shape = orig_shape
        ctx.scaling = float(scaling)
        return out.view(*orig_shape[:-1], base_weight.shape[0])

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        x_2d, h, base_weight, lora_a, lora_b = ctx.saved_tensors
        scaling = ctx.scaling
        dt = x_2d.dtype
        dy_2d = grad_output.contiguous().view(-1, grad_output.shape[-1])
        dy_c = dy_2d if dy_2d.dtype == dt else dy_2d.to(dt)
        w_base = base_weight if base_weight.dtype == dt else base_weight.to(dt)
        a_w = lora_a if lora_a.dtype == dt else lora_a.to(dt)
        b_w = lora_b if lora_b.dtype == dt else lora_b.to(dt)

        dh = torch.mm(dy_c, b_w)
        dx = None
        if ctx.needs_input_grad[0]:
            dx = torch.mm(dy_c, w_base)
            dx.addmm_(dh, a_w, beta=1.0, alpha=scaling)
            dx = dx.view(ctx.orig_shape)
        da = None
        if ctx.needs_input_grad[3]:
            if x_2d.shape[0] == 0:
                da = torch.zeros_like(lora_a)
            elif lora_a.dtype == torch.float32 and dt in (torch.bfloat16, torch.float16):
                da = torch.mm(dh.t(), x_2d, out_dtype=torch.float32).mul_(scaling)
            else:
                da = torch.mm(dh.t(), x_2d).mul_(scaling)
                if da.dtype != lora_a.dtype:
                    da = da.to(lora_a.dtype)
        db = None
        if ctx.needs_input_grad[4]:
            if x_2d.shape[0] == 0:
                db = torch.zeros_like(lora_b)
            elif lora_b.dtype == torch.float32 and dt in (torch.bfloat16, torch.float16):
                db = torch.mm(dy_c.t(), h, out_dtype=torch.float32).mul_(scaling)
            else:
                db = torch.mm(dy_c.t(), h).mul_(scaling)
                if db.dtype != lora_b.dtype:
                    db = db.to(lora_b.dtype)
        return dx, None, None, da, db, None


def patch_inkling2_peft_lora_fast(model: nn.Module) -> int:
    """Patch Inkling2/Inkling2Loop frozen-base zero-dropout PEFT ``lora.Linear`` layers with fused ``addmm_``."""
    model_cls = type(model).__name__
    base_mod = getattr(model, "base_model", None)
    inner_mod = getattr(base_mod, "model", None) if base_mod is not None else None
    inner_cls = type(inner_mod).__name__ if inner_mod is not None else model_cls
    if PeftLoraLinear is None or ("Inkling2" not in model_cls and "Inkling2" not in inner_cls):
        return 0

    patched = 0
    for mod in model.modules():
        if not isinstance(mod, PeftLoraLinear) or getattr(mod, "_ink2_fast_lora_patched", False):
            continue
        orig_forward = mod.forward

        def _make_fast_forward(m: PeftLoraLinear, fallback):
            def _fast_forward(x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
                if (
                    not args
                    and not kwargs
                    and x.is_cuda
                    and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
                    and not m.disable_adapters
                    and not m.merged
                    and len(m.active_adapters) == 1
                ):
                    adapter = m.active_adapters[0]
                    base_layer = m.base_layer
                    if (
                        type(base_layer) is nn.Linear
                        and adapter in m.lora_A
                        and adapter in m.lora_B
                        and not getattr(m, "use_dora", {}).get(adapter, False)
                        and not getattr(m, "lora_variant", {}).get(adapter, None)
                        and not base_layer._forward_hooks
                        and not base_layer._forward_pre_hooks
                    ):
                        drop = m.lora_dropout[adapter]
                        la = m.lora_A[adapter]
                        lb = m.lora_B[adapter]
                        w_base = base_layer.weight
                        b_base = base_layer.bias
                        if (
                            (isinstance(drop, nn.Identity) or (isinstance(drop, nn.Dropout) and drop.p == 0.0))
                            and type(la) is nn.Linear
                            and type(lb) is nn.Linear
                            and la.bias is None
                            and lb.bias is None
                            and not la._forward_hooks
                            and not lb._forward_hooks
                            and not w_base.requires_grad
                            and (b_base is None or not b_base.requires_grad)
                            and type(w_base) is nn.Parameter
                            and w_base.is_cuda
                            and la.weight.is_cuda
                            and lb.weight.is_cuda
                            and w_base.device == x.device
                        ):
                            return _FusedFrozenBaseLoRALinearFn.apply(
                                x, w_base, b_base, la.weight, lb.weight, float(m.scaling[adapter])
                            )
                return fallback(x, *args, **kwargs)

            return _fast_forward

        mod.forward = _make_fast_forward(mod, orig_forward)  # type: ignore[method-assign]
        mod._ink2_fast_lora_patched = True  # type: ignore[attr-defined]
        patched += 1
    return patched


class _Ink2BF16FP32RouterLinearFn(torch.autograd.Function):
    """Zero-upcast BF16->FP32 register MoE router linear (eliminates [T, H] FP32 HBM3 copies)."""

    @staticmethod
    def forward(ctx: Any, x_bf16: torch.Tensor, w_fp32: torch.Tensor) -> torch.Tensor:
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        x_c = x_bf16.contiguous()
        w_c = w_fp32.contiguous()
        out = ext.inkling2_bf16_fp32_router_linear_fwd_cuda(x_c, w_c)
        ctx.save_for_backward(
            x_c if ctx.needs_input_grad[1] else None,
            w_c if ctx.needs_input_grad[0] else None,
        )
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        ext = get_inkling2_sm90_ext()
        assert ext is not None
        x_c, w_c = ctx.saved_tensors
        go_c = grad_out.contiguous() if grad_out.dtype == torch.float32 else grad_out.contiguous().float()
        dx = (
            ext.inkling2_bf16_fp32_router_linear_bwd_dx_cuda(go_c, w_c)
            if (ctx.needs_input_grad[0] and w_c is not None)
            else None
        )
        dw = torch.mm(go_c.t(), x_c.float()) if (ctx.needs_input_grad[1] and x_c is not None) else None
        return dx, dw


def ink2_bf16_fp32_router_linear_ptx(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """Zero-upcast BF16 input x FP32 router weight -> FP32 logits without allocating [T, H] FP32."""
    if (
        x.is_cuda
        and weight.is_cuda
        and x.ndim == 2
        and weight.ndim == 2
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.float32
        and (x.shape[1] % 64) == 0
        and _is_hopper_cuda(x.device)
        and get_inkling2_sm90_ext() is not None
    ):
        return _Ink2BF16FP32RouterLinearFn.apply(x, weight)
    return None
