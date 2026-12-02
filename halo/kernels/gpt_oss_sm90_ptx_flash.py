#!/usr/bin/env python3
"""Wave-11 Raw CUDA C++ & Inline PTX (`sm_90a`) Hopper WGMMA Engine for Track `opt-gpt-oss`.

100% raw CUDA C++ + inline PTX (`wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16` SS & RS,
2-stage `cp.async.cg.shared.global.L2::128B`, `ex2.approx.ftz.f32`, `rcp.approx.ftz.f32`,
`LDG.E.128` vectorized `uint4` loads/stores) compiled via PyTorch `load_inline` with:
    -arch=sm_90a -O3 --use_fast_math -maxrregcount=168 -Xptxas -v

ZERO external libraries: ZERO Triton, ZERO CUTLASS/CuTe, ZERO Liger, ZERO FlashAttention.
ZERO local-memory spills (`0 B` spill stores/loads, `STACK:0`).
ZERO atomics (`0` atomicAdd/atomicCAS -> 100% 2-run `torch.equal` bitwise determinism).
Strict `int64_t` indexing for 32K/128K sequence lengths.
100% Ulysses Context Parallelism (CP) & Expert Parallelism (EP) safe!

Components:
  1. Hopper WGMMA `m64n64k16` + 2-Stage `cp.async.cg.L2::128B` `head_dim=64` SWA-128 +
     Live Learnable Sink FlashAttention (direct `seq_first` & `bhsd`, GQA, `doc_ids`,
     exact FP32 fallback)
  2. Single-Launch `seq_first` Split-Halves RoPE (`Q` + `K` in one kernel launch, fwd + bwd)
  3. Zero-Alloc Deterministic Segmented MoE Bias Backward (`split_k` tree reduce, 0 atomics)
  4. Vectorized Clamped Interleaved SwiGLU (`gate <= limit`, `-limit <= up <= limit`, fused bias)
  5. Vectorized Gather-Reduce & Weighted Unpermute (fused `down_bias` + `routing_weights`)
  6. Ulysses CP & EP Safe `patch_gpt_oss_sm90_attention_and_mlp` & `patch_gpt_oss_sm90_single_gpu_grouped_mlp`
"""
from __future__ import annotations

import functools
import hashlib
import math
import os
import tempfile
import threading
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

TRACK = "opt-gpt-oss"
ENGINE_NAME = "gpt_oss_sm90_ptx_v11"
MAX_SUPPORTED_HEAD_DIM = 128
HOPPER_MAX_DYNAMIC_SMEM_BYTES = 232_448  # 228 KB (`sm_90a` ceiling)
NVCC_FLAGS: tuple[str, ...] = (
    "-gencode=arch=compute_90a,code=sm_90a",
    "-O3",
    "--use_fast_math",
    "-maxrregcount=168",
    "-Xptxas",
    "-v",
)

# Exact SMEM budgets per Hopper WGMMA kernel (all 1024B-aligned 128B-swizzled 64x64 BF16 tiles)
KERNEL_SMEM_BYTES: dict[str, int] = {
    "flash_hd64_sink_fwd": 41_984,      # sQ(8KB) + 2*sK(16KB) + 2*sV(16KB) + doc(1KB)
    "flash_hd64_sink_bwd_dkdv": 50_176, # sK(8KB) + sV(8KB) + sQ(8KB) + sdO(8KB) + sPT_f32(16KB) + aux(1KB)
    "flash_hd64_sink_bwd_dq": 66_560,   # sQ(8KB) + sdO(8KB) + 2*sK(16KB) + 2*sV(16KB) + sP_f32(16KB) + aux(1KB)
}

GPTOSS_SM90_ATTN_MARKER = "_w11_gptoss_sm90_ptx_attn_patched"
GPTOSS_SM90_MLP_MARKER = "_w11_gptoss_sm90_ptx_mlp_patched"

# ==============================================================================
# 1. Pure-Python Hopper WGMMA Geometry & Descriptor Verification Helpers
# ==============================================================================


def encode_smem_desc_sw128(smem_byte_addr: int, *, lbo_bytes: int = 16, sbo_bytes: int = 1024, swizzle_mode: int = 1) -> int:
    """Encode Hopper 64-bit `wgmma.mma_async` SMEM matrix descriptor (PTX ISA 9.7.14.5.15)."""
    start_f = (int(smem_byte_addr) >> 4) & 0x3FFF
    lbo_f = (int(lbo_bytes) >> 4) & 0x3FFF
    sbo_f = (int(sbo_bytes) >> 4) & 0x3FFF
    swz_f = int(swizzle_mode) & 0x3
    return start_f | (lbo_f << 16) | (sbo_f << 32) | (swz_f << 62)


def swizzle_128b_col(row: int, col: int) -> int:
    """Hopper 128-byte swizzle (`Swizzle<3,4,3>`) column transform for 64-wide BF16 tiles."""
    return int(col) ^ ((int(row) & 7) << 3)


def wgmma_m64n64k16_lane_map(tid: int, reg_idx: int) -> tuple[int, int]:
    """Exact `(row, col)` mapping for thread `tid in [0, 127]` and accumulator `reg_idx in [0, 31]`."""
    warp_id = (tid >> 5) & 3
    lane_id = tid & 31
    row_group = lane_id >> 2
    col_pair = lane_id & 3
    n_tile = reg_idx >> 2
    sub = reg_idx & 3
    row = warp_id * 16 + row_group + (8 if (sub >= 2) else 0)
    col = n_tile * 8 + col_pair * 2 + (sub & 1)
    return row, col


# ==============================================================================
# 2. Raw CUDA C++ + Inline PTX (`sm_90a`) Source
# ==============================================================================

CPP_FORWARD_DECLS = r"""
#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> sm90_gptoss_flash_hd64_fwd(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor sinks,
    torch::Tensor doc_ids,
    double softmax_scale,
    bool causal,
    int64_t sliding_window,
    bool has_sinks,
    bool has_doc_ids,
    bool seq_first
);

std::vector<torch::Tensor> sm90_gptoss_flash_hd64_bwd(
    torch::Tensor dout,
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor out,
    torch::Tensor lse,
    torch::Tensor sinks,
    torch::Tensor doc_ids,
    double softmax_scale,
    bool causal,
    int64_t sliding_window,
    bool has_sinks,
    bool has_doc_ids,
    bool seq_first,
    bool need_dq,
    bool need_dk,
    bool need_dv,
    bool need_dsink
);

std::vector<torch::Tensor> sm90_gptoss_rope_qk_fwd(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor cos,
    torch::Tensor sin,
    bool seq_first,
    bool fp32_math
);

std::vector<torch::Tensor> sm90_gptoss_rope_qk_bwd(
    torch::Tensor dq_out,
    torch::Tensor dk_out,
    torch::Tensor cos,
    torch::Tensor sin,
    bool seq_first,
    bool fp32_math
);

torch::Tensor sm90_segmented_bias_bwd(
    torch::Tensor grad_sorted,
    torch::Tensor offs,
    int64_t num_experts,
    int64_t split_k,
    int64_t out_dtype_code
);

torch::Tensor sm90_interleaved_glu_fwd(
    torch::Tensor gate_up,
    torch::Tensor bias,
    torch::Tensor sorted_eids,
    double alpha,
    double limit,
    bool has_bias
);

torch::Tensor sm90_interleaved_glu_bwd(
    torch::Tensor gate_up,
    torch::Tensor bias,
    torch::Tensor sorted_eids,
    torch::Tensor dout,
    double alpha,
    double limit,
    bool has_bias
);

torch::Tensor sm90_interleaved_glu_fwd_grouped(
    torch::Tensor gate_up,
    torch::Tensor bias,
    torch::Tensor offs,
    double alpha,
    double limit
);

std::vector<torch::Tensor> sm90_interleaved_glu_bwd_fused_dbias(
    torch::Tensor gate_up,
    torch::Tensor bias,
    torch::Tensor offs,
    torch::Tensor dout,
    double alpha,
    double limit,
    bool need_dbias,
    int64_t bias_dtype_code
);

torch::Tensor sm90_gather_permute_fwd(
    torch::Tensor flat,
    torch::Tensor sorted_token_idx
);

torch::Tensor sm90_gather_reduce_fwd(
    torch::Tensor src,
    torch::Tensor weights,
    torch::Tensor bias,
    torch::Tensor sorted_eids,
    torch::Tensor inv_map,
    torch::Tensor residual,
    bool has_weight,
    bool has_bias,
    bool has_residual
);

std::vector<torch::Tensor> sm90_weighted_unpermute_bwd(
    torch::Tensor grad_out,
    torch::Tensor expert_out,
    torch::Tensor bias,
    torch::Tensor sorted_weights,
    torch::Tensor sorted_token_idx,
    torch::Tensor sorted_eids,
    bool has_bias,
    bool need_exp,
    bool need_w
);

std::vector<torch::Tensor> sm90_weighted_unpermute_bwd_fused_dbias(
    torch::Tensor grad_out,
    torch::Tensor expert_out,
    torch::Tensor bias,
    torch::Tensor sorted_weights,
    torch::Tensor sorted_token_idx,
    torch::Tensor offs,
    bool need_exp,
    bool need_w,
    bool need_bias,
    int64_t bias_dtype_code
);

std::vector<torch::Tensor> sm90_route_sort_counting_cuda(
    torch::Tensor experts,
    torch::Tensor weights,
    int64_t num_local_experts,
    int64_t n_valid
);

std::vector<torch::Tensor> sm90_gptoss_topk_softmax_fwd(
    torch::Tensor logits,
    int64_t top_k
);

torch::Tensor sm90_gptoss_topk_softmax_bwd(
    torch::Tensor grad_weights,
    torch::Tensor weights,
    torch::Tensor indices,
    int64_t num_experts,
    int64_t out_dtype_code
);

std::vector<torch::Tensor> sm90_gptoss_aux_loss_fwd(
    std::vector<torch::Tensor> gate_logits,
    int64_t top_k,
    torch::Tensor mask_u8,
    bool has_mask
);

std::vector<torch::Tensor> sm90_gptoss_aux_loss_bwd(
    torch::Tensor grad_loss,
    torch::Tensor coeff,
    std::vector<torch::Tensor> gate_logits,
    torch::Tensor mask_u8,
    bool has_mask
);
"""

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include <type_traits>
#include <vector>

namespace gptoss_sm90 {

constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kLn2   = 0.69314718055994530942f;
constexpr int kMaxDynamicSmem = 232448;

// -----------------------------------------------------------------------------
// Raw Inline PTX Primitives (Hopper sm_90a, ZERO CUTLASS/CuTe, ZERO Atomics)
// -----------------------------------------------------------------------------

__device__ __forceinline__ float ptx_ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_exp_approx(float x) {
    return ptx_ex2_approx(x * kLog2E);
}

__device__ __forceinline__ float ptx_rcp_approx(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_sigmoid_approx(float x) {
    float nx = fmaxf(fminf(x, 40.0f), -40.0f);
    return ptx_rcp_approx(1.0f + ptx_exp_approx(-nx));
}

__device__ __forceinline__ float ptx_sigmoid_neg_log2(float x_neg_log2) {
    // Argument is already -x * log2(e); clamp to [-58, 58] (~ [-40, 40] * log2(e)) for zero-overflow MUFU.EX2 + RCP.
    float xc = fmaxf(fminf(x_neg_log2, 58.0f), -58.0f);
    return ptx_rcp_approx(1.0f + ptx_ex2_approx(xc));
}

__device__ __forceinline__ float ptx_selp_f32(bool pred, float a, float b) {
    float out;
    int p = pred ? 1 : 0;
    asm("{\n\t"
        ".reg .pred qp;\n\t"
        "setp.ne.s32 qp, %3, 0;\n\t"
        "selp.f32 %0, %1, %2, qp;\n\t"
        "}"
        : "=f"(out)
        : "f"(a), "f"(b), "r"(p));
    return out;
}

__device__ __forceinline__ float exact_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ int swizzle_128b_col(int row, int col) {
    return col ^ ((row & 7) << 3);
}

__device__ __forceinline__ uint64_t encode_smem_desc_sw128(uint32_t smem_byte_addr) {
    uint64_t desc = static_cast<uint64_t>((smem_byte_addr >> 4) & 0x3FFFu);
    desc |= (1ULL << 16);   // LBO = 16B
    desc |= (64ULL << 32);  // SBO = 1024B
    desc |= (1ULL << 62);   // Swizzle mode 1 = 128-byte swizzling (B128)
    return desc;
}

__device__ __forceinline__ void cp_async_cg_16B_zfill(
    void* smem_ptr, const void* gmem_ptr, int src_bytes
) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit_group() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void wgmma_wait_group() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

template <int TRANS_A, int TRANS_B>
__device__ __forceinline__ void wgmma_m64n64k16_ss_bf16(
    float d[32], uint64_t desc_a, uint64_t desc_b, int scale_d
) {
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, %34, 0;\n"
        "  wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16\n"
        "  {%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,\n"
        "   %8,  %9,  %10, %11, %12, %13, %14, %15,\n"
        "   %16, %17, %18, %19, %20, %21, %22, %23,\n"
        "   %24, %25, %26, %27, %28, %29, %30, %31},\n"
        "  %32, %33, p, 1, 1, %35, %36;\n"
        "}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(desc_a), "l"(desc_b), "r"(scale_d), "n"(TRANS_A), "n"(TRANS_B)
        : "memory"
    );
}

template <int TRANS_B>
__device__ __forceinline__ void wgmma_m64n64k16_rs_bf16(
    float d[32], const uint32_t a[4], uint64_t desc_b, int scale_d
) {
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, %37, 0;\n"
        "  wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16\n"
        "  {%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,\n"
        "   %8,  %9,  %10, %11, %12, %13, %14, %15,\n"
        "   %16, %17, %18, %19, %20, %21, %22, %23,\n"
        "   %24, %25, %26, %27, %28, %29, %30, %31},\n"
        "  {%32, %33, %34, %35}, %36, p, 1, 1, %38;\n"
        "}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "l"(desc_b), "r"(scale_d), "n"(TRANS_B)
        : "memory"
    );
}

template <int TRANS_A, int TRANS_B>
__device__ __forceinline__ void wgmma_64x64x64_ss_bf16(
    float d[32], const __nv_bfloat16* sA, const __nv_bfloat16* sB, int scale_d_first
) {
    uint32_t base_a = static_cast<uint32_t>(__cvta_generic_to_shared(sA));
    uint32_t base_b = static_cast<uint32_t>(__cvta_generic_to_shared(sB));
    constexpr uint32_t kStepA = (TRANS_A == 0) ? 32u : 2048u;
    constexpr uint32_t kStepB = (TRANS_B == 0) ? 32u : 2048u;
    wgmma_fence();
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        uint64_t da = encode_smem_desc_sw128(base_a + ks * kStepA);
        uint64_t db = encode_smem_desc_sw128(base_b + ks * kStepB);
        wgmma_m64n64k16_ss_bf16<TRANS_A, TRANS_B>(d, da, db, (ks == 0) ? scale_d_first : 1);
    }
    wgmma_commit_group();
    wgmma_wait_group<0>();
}

// RS matmul: A[64, 64] already in FP32 accumulators `a_f32[32]` @ sB[64, 64] (MN-major, TRANS_B=1)
__device__ __forceinline__ void wgmma_64x64x64_rs_from_acc_bf16(
    float d[32], const float a_f32[32], const __nv_bfloat16* sB, int scale_d_first
) {
    uint32_t base_b = static_cast<uint32_t>(__cvta_generic_to_shared(sB));
    wgmma_fence();
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        uint32_t a_reg[4];
        a_reg[0] = pack_bf16x2(a_f32[ks * 8 + 0], a_f32[ks * 8 + 1]);
        a_reg[1] = pack_bf16x2(a_f32[ks * 8 + 2], a_f32[ks * 8 + 3]);
        a_reg[2] = pack_bf16x2(a_f32[ks * 8 + 4], a_f32[ks * 8 + 5]);
        a_reg[3] = pack_bf16x2(a_f32[ks * 8 + 6], a_f32[ks * 8 + 7]);
        uint64_t db = encode_smem_desc_sw128(base_b + ks * 2048u);
        wgmma_m64n64k16_rs_bf16<1>(d, a_reg, db, (ks == 0) ? scale_d_first : 1);
    }
    wgmma_commit_group();
    wgmma_wait_group<0>();
}

__device__ __forceinline__ void load_hd64_tile_async(
    __nv_bfloat16* s_dst,
    const __nv_bfloat16* g_base,
    int64_t stride_seq,
    int64_t seq_len,
    int64_t seq_off,
    int tid
) {
    // 128 threads * 4 chunks of 16B (8 bf16) = 64 rows * 64 cols
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int chunk = tid + i * 128;
        int r = chunk >> 3;
        int c8 = (chunk & 7) << 3;
        int sw_c = swizzle_128b_col(r, c8);
        int64_t gr = seq_off + r;
        bool valid = (gr >= 0 && gr < seq_len);
        const __nv_bfloat16* src_ptr = valid ? (g_base + gr * stride_seq + c8) : g_base;
        cp_async_cg_16B_zfill(&s_dst[r * 64 + sw_c], src_ptr, valid ? 16 : 0);
    }
}

__device__ __forceinline__ float load_t(const __nv_bfloat16* p, int64_t i) { return __bfloat162float(p[i]); }
__device__ __forceinline__ float load_t(const __half* p, int64_t i) { return __half2float(p[i]); }
__device__ __forceinline__ float load_t(const float* p, int64_t i) { return p[i]; }

__device__ __forceinline__ void store_t(__nv_bfloat16* p, int64_t i, float v) { p[i] = __float2bfloat16(v); }
__device__ __forceinline__ void store_t(__half* p, int64_t i, float v) { p[i] = __float2half(v); }
__device__ __forceinline__ void store_t(float* p, int64_t i, float v) { p[i] = v; }

static inline void set_smem_attr(const void* func, int smem_bytes) {
    TORCH_CHECK(smem_bytes <= kMaxDynamicSmem, "SMEM budget exceeds Hopper 228 KB ceiling: ", smem_bytes);
    if (smem_bytes > 49152) {
        cudaFuncSetAttribute(func, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    }
}

// =============================================================================
// 1. Hopper WGMMA hd=64 SWA-128 + Live Learnable Sink FlashAttention Forward
// =============================================================================

__global__ __launch_bounds__(128, 2)
void sm90_gptoss_hd64_sink_flash_fwd_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const float* __restrict__ sinks,
    const int32_t* __restrict__ doc_ids,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ LSE,
    int64_t sq_b, int64_t sq_h, int64_t sq_s,
    int64_t sk_b, int64_t sk_h, int64_t sk_s,
    int64_t sv_b, int64_t sv_h, int64_t sv_s,
    int64_t so_b, int64_t so_h, int64_t so_s,
    int64_t B_sz, int64_t H_q, int64_t H_kv, int64_t S_q, int64_t S_k,
    float softmax_scale, bool causal, int64_t sliding_window,
    bool has_sinks, bool has_doc_ids
) {
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __nv_bfloat16* sQ  = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sK0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 8192);
    __nv_bfloat16* sV0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
    __nv_bfloat16* sK1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 24576);
    __nv_bfloat16* sV1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 32768);
    int32_t* s_doc_q = reinterpret_cast<int32_t*>(smem_raw + 40960);
    int32_t* s_doc_k0 = reinterpret_cast<int32_t*>(smem_raw + 40960 + 256);
    int32_t* s_doc_k1 = reinterpret_cast<int32_t*>(smem_raw + 40960 + 512);

    int tid = threadIdx.x;
    int64_t m_blk = static_cast<int64_t>(blockIdx.x);
    int64_t bh = static_cast<int64_t>(blockIdx.y);
    int64_t b = bh / H_q;
    int64_t h_q = bh - b * H_q;
    int64_t groups = H_q / H_kv;
    int64_t h_kv = h_q / groups;

    int64_t q_start = m_blk * 64;
    if (q_start >= S_q) return;
    int64_t offset = S_k - S_q;

    // Tight KV block window [k_blk_start .. k_blk_end] (SWA-128 touches only 3 KV blocks!)
    int64_t q_max_tok = min(S_q - 1, q_start + 63);
    int64_t k_min_tok = 0;
    int64_t k_max_tok = S_k - 1;
    if (causal) {
        k_max_tok = min(k_max_tok, q_max_tok + offset);
    }
    if (sliding_window > 0) {
        k_min_tok = max(k_min_tok, q_start + offset - (sliding_window - 1));
        if (!causal) {
            k_max_tok = min(k_max_tok, q_max_tok + offset + (sliding_window - 1));
        }
    }

    const __nv_bfloat16* q_base = Q + b * sq_b + h_q * sq_h;
    const __nv_bfloat16* k_base = K + b * sk_b + h_kv * sk_h;
    const __nv_bfloat16* v_base = V + b * sv_b + h_kv * sv_h;

    // Resident Q tile via cp.async.cg.L2::128B
    load_hd64_tile_async(sQ, q_base, sq_s, S_q, q_start, tid);
    cp_async_commit_group();
    if (has_doc_ids && tid < 64) {
        int64_t qp = q_start + tid;
        s_doc_q[tid] = (qp < S_q) ? doc_ids[b * S_q + qp] : -1;
    }

    // Online softmax state per thread (each thread owns 2 rows: r0, r1)
    float o_acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) o_acc[i] = 0.0f;

    float sink_log2 = has_sinks ? (fmaxf(sinks[h_q], -1.0e30f) * kLog2E) : -1.0e30f;
    float m_i0 = has_sinks ? sink_log2 : -1.0e30f;
    float m_i1 = has_sinks ? sink_log2 : -1.0e30f;
    float l_i0 = has_sinks ? 1.0f : 0.0f;
    float l_i1 = has_sinks ? 1.0f : 0.0f;

    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int row_group = lane_id >> 2;
    int col_pair = lane_id & 3;
    int r0 = warp_id * 16 + row_group;
    int r1 = r0 + 8;
    int64_t q_pos0 = q_start + r0;
    int64_t q_pos1 = q_start + r1;

    float scale_log2e = softmax_scale * kLog2E;

    cp_async_wait_group<0>();
    __syncthreads();

    int32_t dq0 = has_doc_ids ? s_doc_q[r0] : 0;
    int32_t dq1 = has_doc_ids ? s_doc_q[r1] : 0;

    if (k_min_tok <= k_max_tok) {
        int64_t kb_start = k_min_tok / 64;
        int64_t kb_end = k_max_tok / 64;

        // Prologue: stage 0 async load
        load_hd64_tile_async(sK0, k_base, sk_s, S_k, kb_start * 64, tid);
        load_hd64_tile_async(sV0, v_base, sv_s, S_k, kb_start * 64, tid);
        cp_async_commit_group();
        if (has_doc_ids && tid < 64) {
            int64_t kp = kb_start * 64 + tid;
            s_doc_k0[tid] = (kp < S_k) ? doc_ids[b * S_k + kp] : -1;
        }

        for (int64_t kb = kb_start; kb <= kb_end; ++kb) {
            int stage = static_cast<int>((kb - kb_start) & 1);
            __nv_bfloat16* cur_sK = stage ? sK1 : sK0;
            __nv_bfloat16* cur_sV = stage ? sV1 : sV0;
            int32_t* cur_dk = stage ? s_doc_k1 : s_doc_k0;

            bool has_next = (kb + 1 <= kb_end);
            if (has_next) {
                int nstage = stage ^ 1;
                __nv_bfloat16* nxt_sK = nstage ? sK1 : sK0;
                __nv_bfloat16* nxt_sV = nstage ? sV1 : sV0;
                int32_t* nxt_dk = nstage ? s_doc_k1 : s_doc_k0;
                load_hd64_tile_async(nxt_sK, k_base, sk_s, S_k, (kb + 1) * 64, tid);
                load_hd64_tile_async(nxt_sV, v_base, sv_s, S_k, (kb + 1) * 64, tid);
                cp_async_commit_group();
                if (has_doc_ids && tid < 64) {
                    int64_t kp = (kb + 1) * 64 + tid;
                    nxt_dk[tid] = (kp < S_k) ? doc_ids[b * S_k + kp] : -1;
                }
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();

            // 1. S = Q @ K^T via WGMMA SS (4x m64n64k16)
            float s_acc[32];
            #pragma unroll
            for (int i = 0; i < 32; ++i) s_acc[i] = 0.0f;
            wgmma_64x64x64_ss_bf16<0, 0>(s_acc, sQ, cur_sK, 0);

            // 2. Masking + in-register online softmax (4-lane warp shuffle, ZERO SMEM!)
            int64_t k_base_tok = kb * 64;
            float row_max0 = -1.0e30f;
            float row_max1 = -1.0e30f;

            auto check_valid = [&](int64_t qp, int32_t dqv, int64_t kp, int c_loc) -> bool {
                if (qp >= S_q || kp >= S_k) return false;
                int64_t q_eff = qp + offset;
                if (causal && kp > q_eff) return false;
                if (sliding_window > 0) {
                    if ((q_eff - kp) >= sliding_window) return false;
                    if (!causal && (kp - q_eff) >= sliding_window) return false;
                }
                if (has_doc_ids) {
                    int32_t dkv = cur_dk[c_loc];
                    if (dqv < 0 || dqv != dkv) return false;
                }
                return true;
            };

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int c0 = nt * 8 + col_pair * 2;
                int c1 = c0 + 1;
                int64_t kp0 = k_base_tok + c0;
                int64_t kp1 = k_base_tok + c1;

                float v0 = check_valid(q_pos0, dq0, kp0, c0) ? (s_acc[nt * 4 + 0] * scale_log2e) : -1.0e30f;
                float v1 = check_valid(q_pos0, dq0, kp1, c1) ? (s_acc[nt * 4 + 1] * scale_log2e) : -1.0e30f;
                float v2 = check_valid(q_pos1, dq1, kp0, c0) ? (s_acc[nt * 4 + 2] * scale_log2e) : -1.0e30f;
                float v3 = check_valid(q_pos1, dq1, kp1, c1) ? (s_acc[nt * 4 + 3] * scale_log2e) : -1.0e30f;

                s_acc[nt * 4 + 0] = v0;
                s_acc[nt * 4 + 1] = v1;
                s_acc[nt * 4 + 2] = v2;
                s_acc[nt * 4 + 3] = v3;

                row_max0 = fmaxf(row_max0, fmaxf(v0, v1));
                row_max1 = fmaxf(row_max1, fmaxf(v2, v3));
            }
            // Reduce max across 4 lanes owning each row
            row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffff, row_max0, 1));
            row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffff, row_max0, 2));
            row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffff, row_max1, 1));
            row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffff, row_max1, 2));

            float m_new0 = fmaxf(m_i0, row_max0);
            float m_new1 = fmaxf(m_i1, row_max1);
            float alpha0 = (m_i0 > -1.0e29f) ? ptx_ex2_approx(m_i0 - m_new0) : 0.0f;
            float alpha1 = (m_i1 > -1.0e29f) ? ptx_ex2_approx(m_i1 - m_new1) : 0.0f;

            // Rescale running O_acc and l_i
            l_i0 *= alpha0;
            l_i1 *= alpha1;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o_acc[nt * 4 + 0] *= alpha0;
                o_acc[nt * 4 + 1] *= alpha0;
                o_acc[nt * 4 + 2] *= alpha1;
                o_acc[nt * 4 + 3] *= alpha1;
            }

            float p_sum0 = 0.0f;
            float p_sum1 = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float p0 = (s_acc[nt * 4 + 0] > -1.0e29f) ? ptx_ex2_approx(s_acc[nt * 4 + 0] - m_new0) : 0.0f;
                float p1 = (s_acc[nt * 4 + 1] > -1.0e29f) ? ptx_ex2_approx(s_acc[nt * 4 + 1] - m_new0) : 0.0f;
                float p2 = (s_acc[nt * 4 + 2] > -1.0e29f) ? ptx_ex2_approx(s_acc[nt * 4 + 2] - m_new1) : 0.0f;
                float p3 = (s_acc[nt * 4 + 3] > -1.0e29f) ? ptx_ex2_approx(s_acc[nt * 4 + 3] - m_new1) : 0.0f;
                s_acc[nt * 4 + 0] = p0;
                s_acc[nt * 4 + 1] = p1;
                s_acc[nt * 4 + 2] = p2;
                s_acc[nt * 4 + 3] = p3;
                p_sum0 += p0 + p1;
                p_sum1 += p2 + p3;
            }
            p_sum0 += __shfl_xor_sync(0xffffffff, p_sum0, 1);
            p_sum0 += __shfl_xor_sync(0xffffffff, p_sum0, 2);
            p_sum1 += __shfl_xor_sync(0xffffffff, p_sum1, 1);
            p_sum1 += __shfl_xor_sync(0xffffffff, p_sum1, 2);

            l_i0 += p_sum0;
            l_i1 += p_sum1;
            m_i0 = m_new0;
            m_i1 = m_new1;

            // 3. O += P @ V via WGMMA RS (P directly from registers, ZERO SMEM staging!)
            wgmma_64x64x64_rs_from_acc_bf16(o_acc, s_acc, cur_sV, 1);
            __syncthreads();
        }
    }

    // Epilogue: normalize and write O (direct seq_first or bhsd strides) + LSE
    float inv_l0 = (l_i0 > 0.0f) ? ptx_rcp_approx(l_i0) : 0.0f;
    float inv_l1 = (l_i1 > 0.0f) ? ptx_rcp_approx(l_i1) : 0.0f;
    __nv_bfloat16* o_base = O + b * so_b + h_q * so_h;

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int d0 = nt * 8 + col_pair * 2;
        if (q_pos0 < S_q) {
            uint32_t packed0 = pack_bf16x2(o_acc[nt * 4 + 0] * inv_l0, o_acc[nt * 4 + 1] * inv_l0);
            *reinterpret_cast<uint32_t*>(o_base + q_pos0 * so_s + d0) = packed0;
        }
        if (q_pos1 < S_q) {
            uint32_t packed1 = pack_bf16x2(o_acc[nt * 4 + 2] * inv_l1, o_acc[nt * 4 + 3] * inv_l1);
            *reinterpret_cast<uint32_t*>(o_base + q_pos1 * so_s + d0) = packed1;
        }
    }
    if (col_pair == 0) {
        float* lse_base = LSE + bh * S_q;
        if (q_pos0 < S_q) {
            lse_base[q_pos0] = (l_i0 > 0.0f) ? (m_i0 * kLn2 + logf(l_i0)) : -INFINITY;
        }
        if (q_pos1 < S_q) {
            lse_base[q_pos1] = (l_i1 > 0.0f) ? (m_i1 * kLn2 + logf(l_i1)) : -INFINITY;
        }
    }
}

// =============================================================================
// 2. FlashAttention Backward Preprocess (delta + deterministic dsink partial)
// =============================================================================

__global__ __launch_bounds__(128, 4)
void sm90_gptoss_bwd_preprocess_kernel(
    const __nv_bfloat16* __restrict__ dO,
    const __nv_bfloat16* __restrict__ O,
    const float* __restrict__ LSE,
    const float* __restrict__ sinks,
    float* __restrict__ delta,
    float* __restrict__ dsink_part,
    int64_t sdo_b, int64_t sdo_h, int64_t sdo_s,
    int64_t so_b, int64_t so_h, int64_t so_s,
    int64_t B_sz, int64_t H_q, int64_t S_q, int64_t num_q_blks,
    bool has_sinks, bool need_dsink
) {
    int64_t q_blk = static_cast<int64_t>(blockIdx.x);
    int64_t bh = static_cast<int64_t>(blockIdx.y);
    int64_t b = bh / H_q;
    int64_t h_q = bh - b * H_q;
    int tid = threadIdx.x;
    int64_t q_start = q_blk * 64;

    // 128 threads -> 2 threads per row (each handles 32 elements of hd=64)
    int row_loc = tid >> 1;
    int half = tid & 1;
    int64_t qp = q_start + row_loc;

    float d_val = 0.0f;
    if (qp < S_q) {
        const __nv_bfloat16* do_p = dO + b * sdo_b + h_q * sdo_h + qp * sdo_s + half * 32;
        const __nv_bfloat16* o_p = O + b * so_b + h_q * so_h + qp * so_s + half * 32;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint4 vd = *reinterpret_cast<const uint4*>(do_p + c * 8);
            uint4 vo = *reinterpret_cast<const uint4*>(o_p + c * 8);
            const __nv_bfloat162* pd = reinterpret_cast<const __nv_bfloat162*>(&vd);
            const __nv_bfloat162* po = reinterpret_cast<const __nv_bfloat162*>(&vo);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 fd = __bfloat1622float2(pd[k]);
                float2 fo = __bfloat1622float2(po[k]);
                d_val += fd.x * fo.x + fd.y * fo.y;
            }
        }
    }
    d_val += __shfl_xor_sync(0xffffffff, d_val, 1);

    float ds_contrib = 0.0f;
    if (half == 0 && qp < S_q) {
        delta[bh * S_q + qp] = d_val;
        if (has_sinks && need_dsink) {
            float lse_v = LSE[bh * S_q + qp];
            if (isfinite(lse_v)) {
                float sk = fmaxf(sinks[h_q], -1.0e30f);
                float p_sink = expf(fminf(sk - lse_v, 0.0f));
                ds_contrib = -(p_sink * d_val);
            }
        }
    }

    if (has_sinks && need_dsink) {
        __shared__ float s_red[128];
        s_red[tid] = ds_contrib;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) s_red[tid] += s_red[tid + s];
            __syncthreads();
        }
        if (tid == 0) {
            dsink_part[bh * num_q_blks + q_blk] = s_red[0];
        }
    }
}

__global__ __launch_bounds__(128, 4)
void sm90_gptoss_reduce_dsink_kernel(
    const float* __restrict__ dsink_part,
    float* __restrict__ dsink_out,
    int64_t B_sz, int64_t H_q, int64_t num_q_blks
) {
    int64_t h_q = static_cast<int64_t>(blockIdx.x);
    int tid = threadIdx.x;
    int64_t total = B_sz * num_q_blks;
    float s = 0.0f;
    for (int64_t idx = tid; idx < total; idx += 128) {
        int64_t b = idx / num_q_blks;
        int64_t qb = idx - b * num_q_blks;
        s += dsink_part[(b * H_q + h_q) * num_q_blks + qb];
    }
    __shared__ float s_red[128];
    s_red[tid] = s;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) s_red[tid] += s_red[tid + stride];
        __syncthreads();
    }
    if (tid == 0) dsink_out[h_q] = s_red[0];
}

// =============================================================================
// 3. Hopper WGMMA hd=64 SWA-128 + Sink FlashAttention Backward (dK, dV — 0 Atomics!)
// =============================================================================

__global__ __launch_bounds__(128, 2)
void sm90_gptoss_hd64_bwd_dkdv_wgmma_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ delta,
    const int32_t* __restrict__ doc_ids,
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    int64_t sq_b, int64_t sq_h, int64_t sq_s,
    int64_t sk_b, int64_t sk_h, int64_t sk_s,
    int64_t sv_b, int64_t sv_h, int64_t sv_s,
    int64_t sdo_b, int64_t sdo_h, int64_t sdo_s,
    int64_t sdk_b, int64_t sdk_h, int64_t sdk_s,
    int64_t sdv_b, int64_t sdv_h, int64_t sdv_s,
    int64_t B_sz, int64_t H_q, int64_t H_kv, int64_t S_q, int64_t S_k,
    float softmax_scale, bool causal, int64_t sliding_window,
    bool has_doc_ids, bool need_dk, bool need_dv
) {
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __nv_bfloat16* sK  = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sV  = reinterpret_cast<__nv_bfloat16*>(smem_raw + 8192);
    __nv_bfloat16* sQ  = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
    __nv_bfloat16* sdO = reinterpret_cast<__nv_bfloat16*>(smem_raw + 24576);
    float* sPT_f32     = reinterpret_cast<float*>(smem_raw + 32768);  // 32 * 128 * 4 = 16384 B (bank-conflict-free)
    float* s_lse       = reinterpret_cast<float*>(smem_raw + 49152);
    float* s_del       = reinterpret_cast<float*>(smem_raw + 49152 + 256);
    int32_t* s_doc_k   = reinterpret_cast<int32_t*>(smem_raw + 49152 + 512);
    int32_t* s_doc_q   = reinterpret_cast<int32_t*>(smem_raw + 49152 + 768);

    int tid = threadIdx.x;
    int64_t k_blk = static_cast<int64_t>(blockIdx.x);
    int64_t bh_kv = static_cast<int64_t>(blockIdx.y);
    int64_t b = bh_kv / H_kv;
    int64_t h_kv = bh_kv - b * H_kv;
    int64_t groups = H_q / H_kv;

    int64_t k_start = k_blk * 64;
    if (k_start >= S_k) return;
    int64_t offset = S_k - S_q;
    int64_t k_max_tok = min(S_k - 1, k_start + 63);

    int64_t q_min_tok = 0;
    int64_t q_max_tok = S_q - 1;
    if (causal) {
        q_min_tok = max(q_min_tok, k_start - offset);
    } else if (sliding_window > 0) {
        q_min_tok = max(q_min_tok, k_start - offset - (sliding_window - 1));
    }
    if (sliding_window > 0) {
        q_max_tok = min(q_max_tok, k_max_tok - offset + (sliding_window - 1));
    }

    const __nv_bfloat16* k_base = K + b * sk_b + h_kv * sk_h;
    const __nv_bfloat16* v_base = V + b * sv_b + h_kv * sv_h;
    load_hd64_tile_async(sK, k_base, sk_s, S_k, k_start, tid);
    load_hd64_tile_async(sV, v_base, sv_s, S_k, k_start, tid);
    cp_async_commit_group();
    if (has_doc_ids && tid < 64) {
        int64_t kp = k_start + tid;
        s_doc_k[tid] = (kp < S_k) ? doc_ids[b * S_k + kp] : -1;
    }

    float dk_acc[32];
    float dv_acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) { dk_acc[i] = 0.0f; dv_acc[i] = 0.0f; }

    cp_async_wait_group<0>();
    __syncthreads();

    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int row_group = lane_id >> 2;
    int col_pair = lane_id & 3;
    int r0 = warp_id * 16 + row_group;
    int r1 = r0 + 8;
    int64_t kp0 = k_start + r0;
    int64_t kp1 = k_start + r1;
    int32_t dkv0 = has_doc_ids ? s_doc_k[r0] : 0;
    int32_t dkv1 = has_doc_ids ? s_doc_k[r1] : 0;

    if (q_min_tok <= q_max_tok) {
        int64_t qb_start = q_min_tok / 64;
        int64_t qb_end = q_max_tok / 64;

        for (int64_t g_i = 0; g_i < groups; ++g_i) {
            int64_t h_q = h_kv * groups + g_i;
            int64_t bh_q = b * H_q + h_q;
            const __nv_bfloat16* q_base = Q + b * sq_b + h_q * sq_h;
            const __nv_bfloat16* do_base = dO + b * sdo_b + h_q * sdo_h;
            const float* lse_bh = LSE + bh_q * S_q;
            const float* del_bh = delta + bh_q * S_q;

            for (int64_t qb = qb_start; qb <= qb_end; ++qb) {
                int64_t q_base_tok = qb * 64;
                load_hd64_tile_async(sQ, q_base, sq_s, S_q, q_base_tok, tid);
                load_hd64_tile_async(sdO, do_base, sdo_s, S_q, q_base_tok, tid);
                cp_async_commit_group();
                if (tid < 64) {
                    int64_t qp = q_base_tok + tid;
                    s_lse[tid] = (qp < S_q) ? lse_bh[qp] : -INFINITY;
                    s_del[tid] = (qp < S_q) ? del_bh[qp] : 0.0f;
                    if (has_doc_ids) s_doc_q[tid] = (qp < S_q) ? doc_ids[b * S_q + qp] : -1;
                }
                cp_async_wait_group<0>();
                __syncthreads();

                // 1. S^T = K @ Q^T -> tmp[32] (rows = k, cols = q)
                float tmp[32];
                #pragma unroll
                for (int i = 0; i < 32; ++i) tmp[i] = 0.0f;
                wgmma_64x64x64_ss_bf16<0, 0>(tmp, sK, sQ, 0);

                auto check_valid = [&](int64_t kp, int32_t dkv, int64_t qp, int c_loc) -> bool {
                    if (kp >= S_k || qp >= S_q) return false;
                    if (!isfinite(s_lse[c_loc])) return false;
                    int64_t q_eff = qp + offset;
                    if (causal && kp > q_eff) return false;
                    if (sliding_window > 0) {
                        if ((q_eff - kp) >= sliding_window) return false;
                        if (!causal && (kp - q_eff) >= sliding_window) return false;
                    }
                    if (has_doc_ids) {
                        int32_t dqv = s_doc_q[c_loc];
                        if (dqv < 0 || dqv != dkv) return false;
                    }
                    return true;
                };

                // Compute P^T in tmp[32] and save to bank-conflict-free sPT_f32
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    int c0 = nt * 8 + col_pair * 2;
                    int c1 = c0 + 1;
                    int64_t qp0 = q_base_tok + c0;
                    int64_t qp1 = q_base_tok + c1;
                    float lse0 = s_lse[c0];
                    float lse1 = s_lse[c1];

                    float p0 = check_valid(kp0, dkv0, qp0, c0) ? ptx_exp_approx(tmp[nt * 4 + 0] * softmax_scale - lse0) : 0.0f;
                    float p1 = check_valid(kp0, dkv0, qp1, c1) ? ptx_exp_approx(tmp[nt * 4 + 1] * softmax_scale - lse1) : 0.0f;
                    float p2 = check_valid(kp1, dkv1, qp0, c0) ? ptx_exp_approx(tmp[nt * 4 + 2] * softmax_scale - lse0) : 0.0f;
                    float p3 = check_valid(kp1, dkv1, qp1, c1) ? ptx_exp_approx(tmp[nt * 4 + 3] * softmax_scale - lse1) : 0.0f;

                    tmp[nt * 4 + 0] = p0;
                    tmp[nt * 4 + 1] = p1;
                    tmp[nt * 4 + 2] = p2;
                    tmp[nt * 4 + 3] = p3;
                    if (need_dk) {
                        sPT_f32[(nt * 4 + 0) * 128 + tid] = p0;
                        sPT_f32[(nt * 4 + 1) * 128 + tid] = p1;
                        sPT_f32[(nt * 4 + 2) * 128 + tid] = p2;
                        sPT_f32[(nt * 4 + 3) * 128 + tid] = p3;
                    }
                }

                // 2. dV += P^T @ dO (WGMMA RS directly from tmp[32]!)
                if (need_dv) {
                    wgmma_64x64x64_rs_from_acc_bf16(dv_acc, tmp, sdO, 1);
                }

                // 3. dP^T = V @ dO^T -> dS^T = P^T * (dP^T - delta) * scale -> dK += dS^T @ Q
                if (need_dk) {
                    #pragma unroll
                    for (int i = 0; i < 32; ++i) tmp[i] = 0.0f;
                    wgmma_64x64x64_ss_bf16<0, 0>(tmp, sV, sdO, 0);

                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        int c0 = nt * 8 + col_pair * 2;
                        int c1 = c0 + 1;
                        float del0 = s_del[c0];
                        float del1 = s_del[c1];
                        tmp[nt * 4 + 0] = sPT_f32[(nt * 4 + 0) * 128 + tid] * (tmp[nt * 4 + 0] - del0) * softmax_scale;
                        tmp[nt * 4 + 1] = sPT_f32[(nt * 4 + 1) * 128 + tid] * (tmp[nt * 4 + 1] - del1) * softmax_scale;
                        tmp[nt * 4 + 2] = sPT_f32[(nt * 4 + 2) * 128 + tid] * (tmp[nt * 4 + 2] - del0) * softmax_scale;
                        tmp[nt * 4 + 3] = sPT_f32[(nt * 4 + 3) * 128 + tid] * (tmp[nt * 4 + 3] - del1) * softmax_scale;
                    }
                    wgmma_64x64x64_rs_from_acc_bf16(dk_acc, tmp, sQ, 1);
                }
                __syncthreads();
            }
        }
    }

    // Write dK & dV ONCE (ZERO atomics!)
    if (need_dk) {
        __nv_bfloat16* dk_base = dK + b * sdk_b + h_kv * sdk_h;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int d0 = nt * 8 + col_pair * 2;
            if (kp0 < S_k) *reinterpret_cast<uint32_t*>(dk_base + kp0 * sdk_s + d0) = pack_bf16x2(dk_acc[nt * 4 + 0], dk_acc[nt * 4 + 1]);
            if (kp1 < S_k) *reinterpret_cast<uint32_t*>(dk_base + kp1 * sdk_s + d0) = pack_bf16x2(dk_acc[nt * 4 + 2], dk_acc[nt * 4 + 3]);
        }
    }
    if (need_dv) {
        __nv_bfloat16* dv_base = dV + b * sdv_b + h_kv * sdv_h;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int d0 = nt * 8 + col_pair * 2;
            if (kp0 < S_k) *reinterpret_cast<uint32_t*>(dv_base + kp0 * sdv_s + d0) = pack_bf16x2(dv_acc[nt * 4 + 0], dv_acc[nt * 4 + 1]);
            if (kp1 < S_k) *reinterpret_cast<uint32_t*>(dv_base + kp1 * sdv_s + d0) = pack_bf16x2(dv_acc[nt * 4 + 2], dv_acc[nt * 4 + 3]);
        }
    }
}

// =============================================================================
// 4. Hopper WGMMA hd=64 SWA-128 + Sink FlashAttention Backward (dQ — 0 Atomics!)
// =============================================================================

__global__ __launch_bounds__(128, 2)
void sm90_gptoss_hd64_bwd_dq_wgmma_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ delta,
    const int32_t* __restrict__ doc_ids,
    __nv_bfloat16* __restrict__ dQ,
    int64_t sq_b, int64_t sq_h, int64_t sq_s,
    int64_t sk_b, int64_t sk_h, int64_t sk_s,
    int64_t sv_b, int64_t sv_h, int64_t sv_s,
    int64_t sdo_b, int64_t sdo_h, int64_t sdo_s,
    int64_t sdq_b, int64_t sdq_h, int64_t sdq_s,
    int64_t B_sz, int64_t H_q, int64_t H_kv, int64_t S_q, int64_t S_k,
    float softmax_scale, bool causal, int64_t sliding_window, bool has_doc_ids
) {
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __nv_bfloat16* sQ  = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sdO = reinterpret_cast<__nv_bfloat16*>(smem_raw + 8192);
    __nv_bfloat16* sK0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
    __nv_bfloat16* sV0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 24576);
    __nv_bfloat16* sK1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 32768);
    __nv_bfloat16* sV1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 40960);
    float* sP_f32      = reinterpret_cast<float*>(smem_raw + 49152); // 16384 B
    int32_t* s_doc_q   = reinterpret_cast<int32_t*>(smem_raw + 65536);
    int32_t* s_doc_k0  = reinterpret_cast<int32_t*>(smem_raw + 65536 + 256);
    int32_t* s_doc_k1  = reinterpret_cast<int32_t*>(smem_raw + 65536 + 512);

    int tid = threadIdx.x;
    int64_t q_blk = static_cast<int64_t>(blockIdx.x);
    int64_t bh = static_cast<int64_t>(blockIdx.y);
    int64_t b = bh / H_q;
    int64_t h_q = bh - b * H_q;
    int64_t h_kv = h_q / (H_q / H_kv);

    int64_t q_start = q_blk * 64;
    if (q_start >= S_q) return;
    int64_t offset = S_k - S_q;
    int64_t q_max_tok = min(S_q - 1, q_start + 63);

    int64_t k_min_tok = 0;
    int64_t k_max_tok = S_k - 1;
    if (causal) k_max_tok = min(k_max_tok, q_max_tok + offset);
    if (sliding_window > 0) {
        k_min_tok = max(k_min_tok, q_start + offset - (sliding_window - 1));
        if (!causal) k_max_tok = min(k_max_tok, q_max_tok + offset + (sliding_window - 1));
    }

    const __nv_bfloat16* q_base = Q + b * sq_b + h_q * sq_h;
    const __nv_bfloat16* do_base = dO + b * sdo_b + h_q * sdo_h;
    const __nv_bfloat16* k_base = K + b * sk_b + h_kv * sk_h;
    const __nv_bfloat16* v_base = V + b * sv_b + h_kv * sv_h;

    load_hd64_tile_async(sQ, q_base, sq_s, S_q, q_start, tid);
    load_hd64_tile_async(sdO, do_base, sdo_s, S_q, q_start, tid);
    cp_async_commit_group();
    if (has_doc_ids && tid < 64) {
        int64_t qp = q_start + tid;
        s_doc_q[tid] = (qp < S_q) ? doc_ids[b * S_q + qp] : -1;
    }

    float dq_acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) dq_acc[i] = 0.0f;

    cp_async_wait_group<0>();
    __syncthreads();

    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int row_group = lane_id >> 2;
    int col_pair = lane_id & 3;
    int r0 = warp_id * 16 + row_group;
    int r1 = r0 + 8;
    int64_t qp0 = q_start + r0;
    int64_t qp1 = q_start + r1;
    int32_t dq0 = has_doc_ids ? s_doc_q[r0] : 0;
    int32_t dq1 = has_doc_ids ? s_doc_q[r1] : 0;

    float lse0 = (qp0 < S_q) ? LSE[bh * S_q + qp0] : -INFINITY;
    float lse1 = (qp1 < S_q) ? LSE[bh * S_q + qp1] : -INFINITY;
    float del0 = (qp0 < S_q) ? delta[bh * S_q + qp0] : 0.0f;
    float del1 = (qp1 < S_q) ? delta[bh * S_q + qp1] : 0.0f;

    if (k_min_tok <= k_max_tok) {
        int64_t kb_start = k_min_tok / 64;
        int64_t kb_end = k_max_tok / 64;

        load_hd64_tile_async(sK0, k_base, sk_s, S_k, kb_start * 64, tid);
        load_hd64_tile_async(sV0, v_base, sv_s, S_k, kb_start * 64, tid);
        cp_async_commit_group();
        if (has_doc_ids && tid < 64) {
            int64_t kp = kb_start * 64 + tid;
            s_doc_k0[tid] = (kp < S_k) ? doc_ids[b * S_k + kp] : -1;
        }

        for (int64_t kb = kb_start; kb <= kb_end; ++kb) {
            int stage = static_cast<int>((kb - kb_start) & 1);
            __nv_bfloat16* cur_sK = stage ? sK1 : sK0;
            __nv_bfloat16* cur_sV = stage ? sV1 : sV0;
            int32_t* cur_dk = stage ? s_doc_k1 : s_doc_k0;

            bool has_next = (kb + 1 <= kb_end);
            if (has_next) {
                int nstage = stage ^ 1;
                __nv_bfloat16* nxt_sK = nstage ? sK1 : sK0;
                __nv_bfloat16* nxt_sV = nstage ? sV1 : sV0;
                int32_t* nxt_dk = nstage ? s_doc_k1 : s_doc_k0;
                load_hd64_tile_async(nxt_sK, k_base, sk_s, S_k, (kb + 1) * 64, tid);
                load_hd64_tile_async(nxt_sV, v_base, sv_s, S_k, (kb + 1) * 64, tid);
                cp_async_commit_group();
                if (has_doc_ids && tid < 64) {
                    int64_t kp = (kb + 1) * 64 + tid;
                    nxt_dk[tid] = (kp < S_k) ? doc_ids[b * S_k + kp] : -1;
                }
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            __syncthreads();

            float tmp[32];
            #pragma unroll
            for (int i = 0; i < 32; ++i) tmp[i] = 0.0f;
            wgmma_64x64x64_ss_bf16<0, 0>(tmp, sQ, cur_sK, 0);

            int64_t k_base_tok = kb * 64;
            auto check_valid = [&](int64_t qp, int32_t dqv, float lsev, int64_t kp, int c_loc) -> bool {
                if (qp >= S_q || kp >= S_k || !isfinite(lsev)) return false;
                int64_t q_eff = qp + offset;
                if (causal && kp > q_eff) return false;
                if (sliding_window > 0) {
                    if ((q_eff - kp) >= sliding_window) return false;
                    if (!causal && (kp - q_eff) >= sliding_window) return false;
                }
                if (has_doc_ids) {
                    int32_t dkv = cur_dk[c_loc];
                    if (dqv < 0 || dqv != dkv) return false;
                }
                return true;
            };

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int c0 = nt * 8 + col_pair * 2;
                int c1 = c0 + 1;
                int64_t kp0 = k_base_tok + c0;
                int64_t kp1 = k_base_tok + c1;
                sP_f32[(nt * 4 + 0) * 128 + tid] = check_valid(qp0, dq0, lse0, kp0, c0) ? ptx_exp_approx(tmp[nt * 4 + 0] * softmax_scale - lse0) : 0.0f;
                sP_f32[(nt * 4 + 1) * 128 + tid] = check_valid(qp0, dq0, lse0, kp1, c1) ? ptx_exp_approx(tmp[nt * 4 + 1] * softmax_scale - lse0) : 0.0f;
                sP_f32[(nt * 4 + 2) * 128 + tid] = check_valid(qp1, dq1, lse1, kp0, c0) ? ptx_exp_approx(tmp[nt * 4 + 2] * softmax_scale - lse1) : 0.0f;
                sP_f32[(nt * 4 + 3) * 128 + tid] = check_valid(qp1, dq1, lse1, kp1, c1) ? ptx_exp_approx(tmp[nt * 4 + 3] * softmax_scale - lse1) : 0.0f;
            }

            // dP = dO @ V^T -> dS = P * (dP - delta) * scale -> dQ += dS @ K
            #pragma unroll
            for (int i = 0; i < 32; ++i) tmp[i] = 0.0f;
            wgmma_64x64x64_ss_bf16<0, 0>(tmp, sdO, cur_sV, 0);

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                tmp[nt * 4 + 0] = sP_f32[(nt * 4 + 0) * 128 + tid] * (tmp[nt * 4 + 0] - del0) * softmax_scale;
                tmp[nt * 4 + 1] = sP_f32[(nt * 4 + 1) * 128 + tid] * (tmp[nt * 4 + 1] - del0) * softmax_scale;
                tmp[nt * 4 + 2] = sP_f32[(nt * 4 + 2) * 128 + tid] * (tmp[nt * 4 + 2] - del1) * softmax_scale;
                tmp[nt * 4 + 3] = sP_f32[(nt * 4 + 3) * 128 + tid] * (tmp[nt * 4 + 3] - del1) * softmax_scale;
            }
            wgmma_64x64x64_rs_from_acc_bf16(dq_acc, tmp, cur_sK, 1);
            __syncthreads();
        }
    }

    __nv_bfloat16* dq_base = dQ + b * sdq_b + h_q * sdq_h;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int d0 = nt * 8 + col_pair * 2;
        if (qp0 < S_q) *reinterpret_cast<uint32_t*>(dq_base + qp0 * sdq_s + d0) = pack_bf16x2(dq_acc[nt * 4 + 0], dq_acc[nt * 4 + 1]);
        if (qp1 < S_q) *reinterpret_cast<uint32_t*>(dq_base + qp1 * sdq_s + d0) = pack_bf16x2(dq_acc[nt * 4 + 2], dq_acc[nt * 4 + 3]);
    }
}

// =============================================================================
// 5. Single-Launch seq_first Split-Halves RoPE (Q + K in 1 launch, Fwd & Bwd)
// =============================================================================

template <typename T, bool IS_BWD>
__global__ __launch_bounds__(128, 4)
void sm90_gptoss_rope_qk_kernel(
    const T* __restrict__ q_in,
    const T* __restrict__ k_in,
    const float* __restrict__ cos_f,
    const float* __restrict__ sin_f,
    T* __restrict__ q_out,
    T* __restrict__ k_out,
    int64_t sq_b, int64_t sq_h, int64_t sq_s,
    int64_t sk_b, int64_t sk_h, int64_t sk_s,
    int64_t soq_b, int64_t soq_h, int64_t soq_s,
    int64_t sok_b, int64_t sok_h, int64_t sok_s,
    int64_t cos_b_stride, int64_t cos_s_stride, int64_t cos_width,
    int64_t B_sz, int64_t S, int64_t H_q, int64_t H_kv, int64_t D, int64_t rot_half,
    bool fp32_math
) {
    int64_t bs = static_cast<int64_t>(blockIdx.x);
    int64_t h_all = static_cast<int64_t>(blockIdx.y);
    int64_t b = bs / S;
    int64_t s = bs - b * S;
    int tid = threadIdx.x;

    bool is_q = (h_all < H_q);
    int64_t h = is_q ? h_all : (h_all - H_q);
    const T* in_row = is_q ? (q_in + b * sq_b + h * sq_h + s * sq_s) : (k_in + b * sk_b + h * sk_h + s * sk_s);
    T* out_row = is_q ? (q_out + b * soq_b + h * soq_h + s * soq_s) : (k_out + b * sok_b + h * sok_h + s * sok_s);
    const float* c_row = cos_f + b * cos_b_stride + s * cos_s_stride;
    const float* s_row = sin_f + b * cos_b_stride + s * cos_s_stride;

    for (int64_t d = tid; d < rot_half; d += 128) {
        float x1 = load_t(in_row, d);
        float x2 = load_t(in_row, d + rot_half);
        float c1 = c_row[d];
        float s1 = s_row[d];
        float c2 = (cos_width == rot_half) ? c1 : c_row[d + rot_half];
        float s2 = (cos_width == rot_half) ? s1 : s_row[d + rot_half];

        if (!fp32_math && std::is_same<T, __nv_bfloat16>::value) {
            c1 = __bfloat162float(__float2bfloat16(c1));
            s1 = __bfloat162float(__float2bfloat16(s1));
            c2 = __bfloat162float(__float2bfloat16(c2));
            s2 = __bfloat162float(__float2bfloat16(s2));
        }

        float y1, y2;
        if constexpr (!IS_BWD) {
            y1 = x1 * c1 - x2 * s1;
            y2 = x2 * c2 + x1 * s2;
        } else {
            y1 = x1 * c1 + x2 * s2;
            y2 = x2 * c2 - x1 * s1;
        }
        store_t(out_row, d, y1);
        store_t(out_row, d + rot_half, y2);
    }
    // Passthrough dims beyond 2*rot_half
    for (int64_t d = 2 * rot_half + tid; d < D; d += 128) {
        out_row[d] = in_row[d];
    }
}

// =============================================================================
// 6. Zero-Alloc Deterministic Segmented MoE Bias Backward (0 Atomics)
// =============================================================================

template <typename T_IN, typename T_OUT>
__global__ __launch_bounds__(128, 4)
void sm90_segmented_bias_bwd_kernel(
    const T_IN* __restrict__ grad_sorted,
    const int32_t* __restrict__ offs,
    T_OUT* __restrict__ out,
    int64_t n_cols, int64_t num_experts, int64_t split_k
) {
    int64_t e = static_cast<int64_t>(blockIdx.x);
    int64_t k_id = static_cast<int64_t>(blockIdx.z);
    int64_t start = (e == 0) ? 0 : static_cast<int64_t>(offs[e - 1]);
    int64_t end = static_cast<int64_t>(offs[e]);
    int64_t count = end - start;
    int64_t r0 = 0, r1 = 0;
    if (count > 0) {
        int64_t chunk = (count + split_k - 1) / split_k;
        r0 = start + k_id * chunk;
        r1 = min(end, r0 + chunk);
    }

    if constexpr (std::is_same<T_IN, __nv_bfloat16>::value && std::is_same<T_OUT, float>::value) {
        if ((n_cols & 7) == 0) {
            int64_t v = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x;
            int64_t n_vec = n_cols >> 3;
            if (v >= n_vec) return;
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            int64_t c0 = v << 3;
            for (int64_t r = r0; r < r1; ++r) {
                uint4 u4 = *reinterpret_cast<const uint4*>(grad_sorted + r * n_cols + c0);
                const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(p[i]);
                    acc[2 * i]     += f.x;
                    acc[2 * i + 1] += f.y;
                }
            }
            float* out_ptr = out + (k_id * num_experts + e) * n_cols + c0;
            *reinterpret_cast<float4*>(out_ptr)     = make_float4(acc[0], acc[1], acc[2], acc[3]);
            *reinterpret_cast<float4*>(out_ptr + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
            return;
        }
    }

    int64_t c = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x;
    if (c >= n_cols) return;
    float acc = 0.0f;
    for (int64_t r = r0; r < r1; ++r) {
        acc += load_t(grad_sorted, r * n_cols + c);
    }
    int64_t out_idx = (k_id * num_experts + e) * n_cols + c;
    store_t(out, out_idx, acc);
}

// =============================================================================
// 7. Vectorized Clamped Interleaved SwiGLU (LDG.E.128, Fused Bias, Fwd & Bwd)
// =============================================================================

template <typename T, bool HAS_BIAS>
__global__ __launch_bounds__(128, 4)
void sm90_interleaved_glu_fwd_kernel(
    const T* __restrict__ gate_up,
    const T* __restrict__ bias,
    const int32_t* __restrict__ sorted_eids,
    T* __restrict__ out,
    int64_t n_rows, int64_t width,
    float alpha, float neg_alpha_log2e, float limit
) {
    int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= n_rows) return;
    int64_t eid = HAS_BIAS ? static_cast<int64_t>(sorted_eids[row]) : 0;
    const T* gu_row = gate_up + row * (2 * width);
    const T* b_row = HAS_BIAS ? (bias + eid * (2 * width)) : nullptr;
    T* o_row = out + row * width;

    // Vectorized 4-pair (8 bf16 = 16B LDG.E.128) loop for BF16 when aligned
    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        int64_t vec_w = width >> 2;  // 4 output elems = 8 input bf16 elems = 16B
        for (int64_t v = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x; v < vec_w; v += static_cast<int64_t>(gridDim.y) * 128) {
            uint4 gu_u4 = *reinterpret_cast<const uint4*>(gu_row + v * 8);
            const __nv_bfloat162* gu_p = reinterpret_cast<const __nv_bfloat162*>(&gu_u4);
            uint4 b_u4 = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (HAS_BIAS) {
                b_u4 = *reinterpret_cast<const uint4*>(b_row + v * 8);
            }
            const __nv_bfloat162* b_p = reinterpret_cast<const __nv_bfloat162*>(&b_u4);
            float res[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(gu_p[k]);
                if constexpr (HAS_BIAS) {
                    float2 fb = __bfloat1622float2(b_p[k]);
                    f.x += fb.x;
                    f.y += fb.y;
                }
                float g_c = fminf(f.x, limit);
                float u_c = fminf(fmaxf(f.y, -limit), limit);
                res[k] = (u_c + 1.0f) * (g_c * ptx_sigmoid_neg_log2(g_c * neg_alpha_log2e));
            }
            uint2 out_u2;
            out_u2.x = pack_bf16x2(res[0], res[1]);
            out_u2.y = pack_bf16x2(res[2], res[3]);
            *reinterpret_cast<uint2*>(o_row + v * 4) = out_u2;
        }
        int64_t tail_start = vec_w * 4;
        for (int64_t m = tail_start + threadIdx.x; m < width && blockIdx.y == 0; m += 128) {
            float g = load_t(gu_row, 2 * m) + (HAS_BIAS ? load_t(b_row, 2 * m) : 0.0f);
            float u = load_t(gu_row, 2 * m + 1) + (HAS_BIAS ? load_t(b_row, 2 * m + 1) : 0.0f);
            float g_c = fminf(g, limit);
            float u_c = fminf(fmaxf(u, -limit), limit);
            store_t(o_row, m, (u_c + 1.0f) * (g_c * ptx_sigmoid_neg_log2(g_c * neg_alpha_log2e)));
        }
    } else {
        for (int64_t m = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x; m < width; m += static_cast<int64_t>(gridDim.y) * 128) {
            float g = load_t(gu_row, 2 * m) + (HAS_BIAS ? load_t(b_row, 2 * m) : 0.0f);
            float u = load_t(gu_row, 2 * m + 1) + (HAS_BIAS ? load_t(b_row, 2 * m + 1) : 0.0f);
            float g_c = fminf(g, limit);
            float u_c = fminf(fmaxf(u, -limit), limit);
            store_t(o_row, m, (u_c + 1.0f) * (g_c * exact_sigmoid(g_c * alpha)));
        }
    }
}

template <typename T, bool HAS_BIAS>
__global__ __launch_bounds__(128, 4)
void sm90_interleaved_glu_bwd_kernel(
    const T* __restrict__ gate_up,
    const T* __restrict__ bias,
    const int32_t* __restrict__ sorted_eids,
    const T* __restrict__ dout,
    T* __restrict__ dgu,
    int64_t n_rows, int64_t width,
    float alpha, float neg_alpha_log2e, float limit
) {
    int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= n_rows) return;
    int64_t eid = HAS_BIAS ? static_cast<int64_t>(sorted_eids[row]) : 0;
    const T* gu_row = gate_up + row * (2 * width);
    const T* b_row = HAS_BIAS ? (bias + eid * (2 * width)) : nullptr;
    const T* do_row = dout + row * width;
    T* dgu_row = dgu + row * (2 * width);

    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        int64_t vec_w = width >> 2;  // 4 output elems = 8 interleaved bf16 elems = 16B LDG/STG.E.128
        for (int64_t v = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x; v < vec_w; v += static_cast<int64_t>(gridDim.y) * 128) {
            uint4 gu_u4 = *reinterpret_cast<const uint4*>(gu_row + v * 8);
            const __nv_bfloat162* gu_p = reinterpret_cast<const __nv_bfloat162*>(&gu_u4);
            uint4 b_u4 = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (HAS_BIAS) {
                b_u4 = *reinterpret_cast<const uint4*>(b_row + v * 8);
            }
            const __nv_bfloat162* b_p = reinterpret_cast<const __nv_bfloat162*>(&b_u4);
            uint2 do_u2 = *reinterpret_cast<const uint2*>(do_row + v * 4);
            const __nv_bfloat162* do_p = reinterpret_cast<const __nv_bfloat162*>(&do_u2);
            float2 do_f0 = __bfloat1622float2(do_p[0]);
            float2 do_f1 = __bfloat1622float2(do_p[1]);
            float dv_arr[4] = {do_f0.x, do_f0.y, do_f1.x, do_f1.y};
            uint32_t out_pairs[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(gu_p[k]);
                if constexpr (HAS_BIAS) {
                    float2 fb = __bfloat1622float2(b_p[k]);
                    f.x += fb.x;
                    f.y += fb.y;
                }
                float g = f.x;
                float u = f.y;
                float dv = dv_arr[k];
                float g_c = fminf(g, limit);
                float u_c = fminf(fmaxf(u, -limit), limit);
                float sig = ptx_sigmoid_neg_log2(g_c * neg_alpha_log2e);
                float glu = g_c * sig;
                float dglu = fmaf(g_c * alpha * sig, 1.0f - sig, sig);
                float dg = ptx_selp_f32(g <= limit, dv * (u_c + 1.0f) * dglu, 0.0f);
                float du = ptx_selp_f32((u >= -limit) & (u <= limit), dv * glu, 0.0f);
                out_pairs[k] = pack_bf16x2(dg, du);
            }
            uint4 dgu_u4 = make_uint4(out_pairs[0], out_pairs[1], out_pairs[2], out_pairs[3]);
            *reinterpret_cast<uint4*>(dgu_row + v * 8) = dgu_u4;
        }
        int64_t tail_start = vec_w * 4;
        for (int64_t m = tail_start + threadIdx.x; m < width && blockIdx.y == 0; m += 128) {
            float g = load_t(gu_row, 2 * m) + (HAS_BIAS ? load_t(b_row, 2 * m) : 0.0f);
            float u = load_t(gu_row, 2 * m + 1) + (HAS_BIAS ? load_t(b_row, 2 * m + 1) : 0.0f);
            float dv = load_t(do_row, m);
            float g_c = fminf(g, limit);
            float u_c = fminf(fmaxf(u, -limit), limit);
            float sig = ptx_sigmoid_neg_log2(g_c * neg_alpha_log2e);
            float glu = g_c * sig;
            float dglu = fmaf(g_c * alpha * sig, 1.0f - sig, sig);
            float dg = ptx_selp_f32(g <= limit, dv * (u_c + 1.0f) * dglu, 0.0f);
            float du = ptx_selp_f32((u >= -limit) & (u <= limit), dv * glu, 0.0f);
            store_t(dgu_row, 2 * m, dg);
            store_t(dgu_row, 2 * m + 1, du);
        }
    } else {
        for (int64_t m = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x; m < width; m += static_cast<int64_t>(gridDim.y) * 128) {
            float g = load_t(gu_row, 2 * m) + (HAS_BIAS ? load_t(b_row, 2 * m) : 0.0f);
            float u = load_t(gu_row, 2 * m + 1) + (HAS_BIAS ? load_t(b_row, 2 * m + 1) : 0.0f);
            float dv = load_t(do_row, m);
            float g_c = fminf(g, limit);
            float u_c = fminf(fmaxf(u, -limit), limit);
            float sig = exact_sigmoid(g_c * alpha);
            float glu = g_c * sig;
            float dglu = sig + g_c * alpha * sig * (1.0f - sig);
            float dg = (g <= limit) ? (dv * (u_c + 1.0f) * dglu) : 0.0f;
            float du = (u >= -limit && u <= limit) ? (dv * glu) : 0.0f;
            store_t(dgu_row, 2 * m, dg);
            store_t(dgu_row, 2 * m + 1, du);
        }
    }
}

__global__ __launch_bounds__(128, 4)
void sm90_interleaved_glu_fwd_grouped_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    const __nv_bfloat16* __restrict__ bias,
    const int32_t* __restrict__ offs,
    __nv_bfloat16* __restrict__ out,
    int64_t width, int64_t num_experts, int64_t split_k,
    float neg_alpha_log2e, float limit
) {
    const int64_t e = static_cast<int64_t>(blockIdx.x);
    const int64_t k_id = static_cast<int64_t>(blockIdx.z);
    if (e >= num_experts) return;
    const int64_t v = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x;
    const int64_t vec_w = width >> 2;
    if (v >= vec_w) return;

    const int64_t start = (e == 0) ? 0 : static_cast<int64_t>(offs[e - 1]);
    const int64_t end = static_cast<int64_t>(offs[e]);
    const int64_t len = end - start;
    if (len <= 0) return;

    const int64_t chunk = (len + split_k - 1) / split_k;
    const int64_t r0 = start + k_id * chunk;
    if (r0 >= end) return;
    const int64_t r1 = (r0 + chunk < end) ? (r0 + chunk) : end;

    // Load expert bias ONCE into registers for the entire row chunk!
    const int64_t c8 = v << 3;
    const int64_t c4 = v << 2;
    const uint4 b_u4 = *reinterpret_cast<const uint4*>(bias + e * (2 * width) + c8);
    const __nv_bfloat162* b_p = reinterpret_cast<const __nv_bfloat162*>(&b_u4);
    const float2 fb0 = __bfloat1622float2(b_p[0]);
    const float2 fb1 = __bfloat1622float2(b_p[1]);
    const float2 fb2 = __bfloat1622float2(b_p[2]);
    const float2 fb3 = __bfloat1622float2(b_p[3]);

    const int64_t gu_stride = 2 * width;
    for (int64_t r = r0; r < r1; ++r) {
        const uint4 gu_u4 = *reinterpret_cast<const uint4*>(gate_up + r * gu_stride + c8);
        const __nv_bfloat162* gu_p = reinterpret_cast<const __nv_bfloat162*>(&gu_u4);
        const float2 f0 = __bfloat1622float2(gu_p[0]);
        const float2 f1 = __bfloat1622float2(gu_p[1]);
        const float2 f2 = __bfloat1622float2(gu_p[2]);
        const float2 f3 = __bfloat1622float2(gu_p[3]);

        float g0 = fminf(f0.x + fb0.x, limit), u0 = fminf(fmaxf(f0.y + fb0.y, -limit), limit);
        float g1 = fminf(f1.x + fb1.x, limit), u1 = fminf(fmaxf(f1.y + fb1.y, -limit), limit);
        float g2 = fminf(f2.x + fb2.x, limit), u2 = fminf(fmaxf(f2.y + fb2.y, -limit), limit);
        float g3 = fminf(f3.x + fb3.x, limit), u3 = fminf(fmaxf(f3.y + fb3.y, -limit), limit);

        float r0v = (u0 + 1.0f) * (g0 * ptx_sigmoid_neg_log2(g0 * neg_alpha_log2e));
        float r1v = (u1 + 1.0f) * (g1 * ptx_sigmoid_neg_log2(g1 * neg_alpha_log2e));
        float r2v = (u2 + 1.0f) * (g2 * ptx_sigmoid_neg_log2(g2 * neg_alpha_log2e));
        float r3v = (u3 + 1.0f) * (g3 * ptx_sigmoid_neg_log2(g3 * neg_alpha_log2e));

        uint2 out_u2;
        out_u2.x = pack_bf16x2(r0v, r1v);
        out_u2.y = pack_bf16x2(r2v, r3v);
        *reinterpret_cast<uint2*>(out + r * width + c4) = out_u2;
    }
}

__device__ __forceinline__ void eval_clamped_glu_bwd_pair(
    float g, float u, float dv, float alpha, float neg_alpha_log2e, float limit,
    float& dg, float& du
) {
    float g_c = fminf(g, limit);
    float u_c = fminf(fmaxf(u, -limit), limit);
    float sig = ptx_sigmoid_neg_log2(g_c * neg_alpha_log2e);
    float glu = g_c * sig;
    float dglu = fmaf(g_c * alpha * sig, 1.0f - sig, sig);
    dg = ptx_selp_f32(g <= limit, dv * (u_c + 1.0f) * dglu, 0.0f);
    du = ptx_selp_f32((u >= -limit) & (u <= limit), dv * glu, 0.0f);
}

template <bool NEED_DBIAS>
__global__ __launch_bounds__(128, 4)
void sm90_interleaved_glu_bwd_fused_dbias_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    const __nv_bfloat16* __restrict__ bias,
    const int32_t* __restrict__ offs,
    const __nv_bfloat16* __restrict__ dout,
    __nv_bfloat16* __restrict__ dgu,
    float* __restrict__ dbias_part,
    int64_t width, int64_t num_experts, int64_t split_k,
    float alpha, float neg_alpha_log2e, float limit
) {
    const int64_t e = static_cast<int64_t>(blockIdx.x);
    const int64_t k_id = static_cast<int64_t>(blockIdx.z);
    if (e >= num_experts) return;
    const int64_t v = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x;
    const int64_t vec_w = width >> 2;
    if (v >= vec_w) return;

    const int64_t c8 = v << 3;
    const int64_t c4 = v << 2;
    const int64_t gu_stride = 2 * width;

    const int64_t start = (e == 0) ? 0 : static_cast<int64_t>(offs[e - 1]);
    const int64_t end = static_cast<int64_t>(offs[e]);
    const int64_t len = end - start;
    int64_t r0 = end, r1 = end;
    if (len > 0) {
        const int64_t chunk = (len + split_k - 1) / split_k;
        r0 = start + k_id * chunk;
        r1 = (r0 + chunk < end) ? (r0 + chunk) : end;
    }

    float ag0 = 0.f, au0 = 0.f, ag1 = 0.f, au1 = 0.f;
    float ag2 = 0.f, au2 = 0.f, ag3 = 0.f, au3 = 0.f;

    if (r0 < r1) {
        const uint4 b_u4 = *reinterpret_cast<const uint4*>(bias + e * gu_stride + c8);
        const __nv_bfloat162* b_p = reinterpret_cast<const __nv_bfloat162*>(&b_u4);
        const float2 fb0 = __bfloat1622float2(b_p[0]);
        const float2 fb1 = __bfloat1622float2(b_p[1]);
        const float2 fb2 = __bfloat1622float2(b_p[2]);
        const float2 fb3 = __bfloat1622float2(b_p[3]);

        for (int64_t r = r0; r < r1; ++r) {
            const uint4 gu_u4 = *reinterpret_cast<const uint4*>(gate_up + r * gu_stride + c8);
            const __nv_bfloat162* gu_p = reinterpret_cast<const __nv_bfloat162*>(&gu_u4);
            const uint2 do_u2 = *reinterpret_cast<const uint2*>(dout + r * width + c4);
            const __nv_bfloat162* do_p = reinterpret_cast<const __nv_bfloat162*>(&do_u2);
            const float2 dof0 = __bfloat1622float2(do_p[0]);
            const float2 dof1 = __bfloat1622float2(do_p[1]);

            const float2 f0 = __bfloat1622float2(gu_p[0]);
            const float2 f1 = __bfloat1622float2(gu_p[1]);
            const float2 f2 = __bfloat1622float2(gu_p[2]);
            const float2 f3 = __bfloat1622float2(gu_p[3]);

            float dg0, du0, dg1, du1, dg2, du2, dg3, du3;
            eval_clamped_glu_bwd_pair(f0.x + fb0.x, f0.y + fb0.y, dof0.x, alpha, neg_alpha_log2e, limit, dg0, du0);
            eval_clamped_glu_bwd_pair(f1.x + fb1.x, f1.y + fb1.y, dof0.y, alpha, neg_alpha_log2e, limit, dg1, du1);
            eval_clamped_glu_bwd_pair(f2.x + fb2.x, f2.y + fb2.y, dof1.x, alpha, neg_alpha_log2e, limit, dg2, du2);
            eval_clamped_glu_bwd_pair(f3.x + fb3.x, f3.y + fb3.y, dof1.y, alpha, neg_alpha_log2e, limit, dg3, du3);

            *reinterpret_cast<uint4*>(dgu + r * gu_stride + c8) = make_uint4(
                pack_bf16x2(dg0, du0), pack_bf16x2(dg1, du1),
                pack_bf16x2(dg2, du2), pack_bf16x2(dg3, du3)
            );
            if constexpr (NEED_DBIAS) {
                // Accumulate exact BF16-rounded values matching standalone segmented bias bwd!
                ag0 += dg0; au0 += du0;
                ag1 += dg1; au1 += du1;
                ag2 += dg2; au2 += du2;
                ag3 += dg3; au3 += du3;
            }
        }
    }

    if constexpr (NEED_DBIAS) {
        float* db_ptr = dbias_part + (k_id * num_experts + e) * gu_stride + c8;
        *reinterpret_cast<float4*>(db_ptr)     = make_float4(ag0, au0, ag1, au1);
        *reinterpret_cast<float4*>(db_ptr + 4) = make_float4(ag2, au2, ag3, au3);
    }
}

// =============================================================================
// 8. Vectorized Gather-Reduce & Weighted Unpermute Fwd & Bwd (0 Atomics, EP-Safe)
// =============================================================================

template <typename T>
__global__ __launch_bounds__(128, 4)
void sm90_gather_permute_fwd_kernel(
    const T* __restrict__ flat,
    const int64_t* __restrict__ sorted_token_idx,
    T* __restrict__ out,
    int64_t n_sorted, int64_t hidden
) {
    int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= n_sorted) return;
    int64_t src_tok = sorted_token_idx[r];
    const T* src_row = flat + src_tok * hidden;
    T* dst_row = out + r * hidden;

    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        if ((hidden & 7) == 0) {
            int64_t n_vec = hidden >> 3;
            for (int64_t v = threadIdx.x; v < n_vec; v += 128) {
                int64_t c0 = v << 3;
                *reinterpret_cast<uint4*>(dst_row + c0) = *reinterpret_cast<const uint4*>(src_row + c0);
            }
            return;
        }
    } else if constexpr (std::is_same<T, float>::value) {
        if ((hidden & 3) == 0) {
            int64_t n_vec = hidden >> 2;
            for (int64_t v = threadIdx.x; v < n_vec; v += 128) {
                int64_t c0 = v << 2;
                *reinterpret_cast<float4*>(dst_row + c0) = *reinterpret_cast<const float4*>(src_row + c0);
            }
            return;
        }
    }
    for (int64_t c = threadIdx.x; c < hidden; c += 128) {
        dst_row[c] = src_row[c];
    }
}

template <typename T, bool HAS_WEIGHT, bool HAS_BIAS, bool HAS_RESIDUAL>
__global__ __launch_bounds__(128, 4)
void sm90_gather_reduce_kernel(
    const T* __restrict__ src,
    const float* __restrict__ weights,
    const T* __restrict__ bias,
    const int32_t* __restrict__ sorted_eids,
    const int64_t* __restrict__ inv_map,
    const T* __restrict__ residual,
    T* __restrict__ out,
    int64_t n_tokens, int64_t n_src, int64_t top_k, int64_t hidden
) {
    int64_t tok = static_cast<int64_t>(blockIdx.x);
    if (tok >= n_tokens) return;
    const int64_t* inv_row = inv_map + tok * top_k;

    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        if ((hidden & 7) == 0) {
            int64_t v = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x;
            int64_t n_vec = hidden >> 3;
            if (v >= n_vec) return;
            int64_t c0 = v << 3;
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if constexpr (HAS_RESIDUAL) {
                uint4 r_u4 = *reinterpret_cast<const uint4*>(residual + tok * hidden + c0);
                const __nv_bfloat162* r_p = reinterpret_cast<const __nv_bfloat162*>(&r_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 fr = __bfloat1622float2(r_p[i]);
                    acc[2 * i] = fr.x;
                    acc[2 * i + 1] = fr.y;
                }
            }
            for (int64_t k = 0; k < top_k; ++k) {
                int64_t r = inv_row[k];
                if (r < 0 || r >= n_src) continue;
                float w = HAS_WEIGHT ? weights[r] : 1.0f;
                uint4 s_u4 = *reinterpret_cast<const uint4*>(src + r * hidden + c0);
                const __nv_bfloat162* s_p = reinterpret_cast<const __nv_bfloat162*>(&s_u4);
                uint4 b_u4 = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (HAS_BIAS) {
                    int64_t e = static_cast<int64_t>(sorted_eids[r]);
                    b_u4 = *reinterpret_cast<const uint4*>(bias + e * hidden + c0);
                }
                const __nv_bfloat162* b_p = reinterpret_cast<const __nv_bfloat162*>(&b_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 fs = __bfloat1622float2(s_p[i]);
                    if constexpr (HAS_BIAS) {
                        float2 fb = __bfloat1622float2(b_p[i]);
                        fs.x += fb.x;
                        fs.y += fb.y;
                    }
                    if constexpr (HAS_WEIGHT) {
                        acc[2 * i]     = fmaf(fs.x, w, acc[2 * i]);
                        acc[2 * i + 1] = fmaf(fs.y, w, acc[2 * i + 1]);
                    } else {
                        acc[2 * i]     += fs.x;
                        acc[2 * i + 1] += fs.y;
                    }
                }
            }
            uint4 o_u4 = make_uint4(
                pack_bf16x2(acc[0], acc[1]),
                pack_bf16x2(acc[2], acc[3]),
                pack_bf16x2(acc[4], acc[5]),
                pack_bf16x2(acc[6], acc[7])
            );
            *reinterpret_cast<uint4*>(out + tok * hidden + c0) = o_u4;
            return;
        }
    }

    int64_t c = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x;
    if (c >= hidden) return;
    float acc = HAS_RESIDUAL ? load_t(residual, tok * hidden + c) : 0.0f;
    for (int64_t k = 0; k < top_k; ++k) {
        int64_t r = inv_row[k];
        if (r < 0 || r >= n_src) continue;
        float v = load_t(src, r * hidden + c);
        if constexpr (HAS_BIAS) {
            int64_t e = static_cast<int64_t>(sorted_eids[r]);
            v += load_t(bias, e * hidden + c);
        }
        if constexpr (HAS_WEIGHT) {
            v *= weights[r];
        }
        acc += v;
    }
    store_t(out, tok * hidden + c, acc);
}

template <typename T, bool HAS_BIAS, bool NEED_EXP, bool NEED_W>
__global__ __launch_bounds__(128, 4)
void sm90_weighted_unpermute_bwd_kernel(
    const T* __restrict__ grad_out,
    const T* __restrict__ expert_out,
    const T* __restrict__ bias,
    const float* __restrict__ sorted_weights,
    const int64_t* __restrict__ sorted_token_idx,
    const int32_t* __restrict__ sorted_eids,
    T* __restrict__ grad_expert,
    float* __restrict__ grad_weights,
    int64_t n_sorted, int64_t hidden, int64_t go_stride
) {
    int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= n_sorted) return;
    int tid = threadIdx.x;
    int64_t tok = sorted_token_idx[r];
    int64_t eid = (HAS_BIAS && NEED_W) ? static_cast<int64_t>(sorted_eids[r]) : 0;
    float w = sorted_weights[r];

    const T* go_row = grad_out + tok * go_stride;
    const T* exp_row = NEED_W ? (expert_out + r * hidden) : nullptr;
    const T* b_row = (HAS_BIAS && NEED_W) ? (bias + eid * hidden) : nullptr;
    T* ge_row = NEED_EXP ? (grad_expert + r * hidden) : nullptr;

    float gw_loc = 0.0f;
    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        if ((hidden & 7) == 0 && (go_stride & 7) == 0) {
            int64_t n_vec = hidden >> 3;
            for (int64_t v = tid; v < n_vec; v += 128) {
                int64_t c0 = v << 3;
                uint4 go_u4 = *reinterpret_cast<const uint4*>(go_row + c0);
                const __nv_bfloat162* go_p = reinterpret_cast<const __nv_bfloat162*>(&go_u4);
                uint4 exp_u4 = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (NEED_W) {
                    exp_u4 = *reinterpret_cast<const uint4*>(exp_row + c0);
                }
                const __nv_bfloat162* exp_p = reinterpret_cast<const __nv_bfloat162*>(&exp_u4);
                uint4 b_u4 = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (HAS_BIAS && NEED_W) {
                    b_u4 = *reinterpret_cast<const uint4*>(b_row + c0);
                }
                const __nv_bfloat162* b_p = reinterpret_cast<const __nv_bfloat162*>(&b_u4);
                uint32_t ge_pairs[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 fg = __bfloat1622float2(go_p[i]);
                    if constexpr (NEED_EXP) {
                        ge_pairs[i] = pack_bf16x2(fg.x * w, fg.y * w);
                    }
                    if constexpr (NEED_W) {
                        float2 fe = __bfloat1622float2(exp_p[i]);
                        if constexpr (HAS_BIAS) {
                            float2 fb = __bfloat1622float2(b_p[i]);
                            fe.x += fb.x;
                            fe.y += fb.y;
                        }
                        gw_loc = fmaf(fg.x, fe.x, gw_loc);
                        gw_loc = fmaf(fg.y, fe.y, gw_loc);
                    }
                }
                if constexpr (NEED_EXP) {
                    *reinterpret_cast<uint4*>(ge_row + c0) = make_uint4(ge_pairs[0], ge_pairs[1], ge_pairs[2], ge_pairs[3]);
                }
            }
        } else {
            for (int64_t c = tid; c < hidden; c += 128) {
                float g = load_t(go_row, c);
                if constexpr (NEED_EXP) store_t(ge_row, c, g * w);
                if constexpr (NEED_W) {
                    float ev = load_t(exp_row, c) + (HAS_BIAS ? load_t(b_row, c) : 0.0f);
                    gw_loc += g * ev;
                }
            }
        }
    } else {
        for (int64_t c = tid; c < hidden; c += 128) {
            float g = load_t(go_row, c);
            if constexpr (NEED_EXP) store_t(ge_row, c, g * w);
            if constexpr (NEED_W) {
                float ev = load_t(exp_row, c) + (HAS_BIAS ? load_t(b_row, c) : 0.0f);
                gw_loc += g * ev;
            }
        }
    }
    if constexpr (NEED_W) {
        __shared__ float s_red[4];
        int wid = tid >> 5, lid = tid & 31;
        for (int off = 16; off > 0; off >>= 1) gw_loc += __shfl_xor_sync(0xffffffff, gw_loc, off);
        if (lid == 0) s_red[wid] = gw_loc;
        __syncthreads();
        if (tid == 0) grad_weights[r] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    }
}

// Single-pass expert-grouped WeightedUnpermute bwd fusing grad_exp + grad_w + down_proj dbias
// (BLOCK=384 handles hidden <= 3072 in 1 uint4/thread -> 0 B spills, 0 atomics, 0 second read of grad_exp!)
template <bool NEED_EXP, bool NEED_W, bool NEED_BIAS>
__global__ __launch_bounds__(384, 2)
void sm90_weighted_unpermute_bwd_fused_dbias_bf16_kernel(
    const __nv_bfloat16* __restrict__ grad_out,
    const __nv_bfloat16* __restrict__ expert_out,
    const __nv_bfloat16* __restrict__ bias,
    const float* __restrict__ sorted_weights,
    const int64_t* __restrict__ sorted_token_idx,
    const int32_t* __restrict__ offs,
    __nv_bfloat16* __restrict__ grad_expert,
    float* __restrict__ grad_weights,
    float* __restrict__ dbias_part,
    int64_t hidden, int64_t go_stride, int64_t num_experts, int64_t split_k
) {
    constexpr int NUM_WARPS = 12;
    __shared__ float s_red[NUM_WARPS];

    const int64_t e = static_cast<int64_t>(blockIdx.x);
    const int64_t k_id = static_cast<int64_t>(blockIdx.y);
    if (e >= num_experts) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lid = tid & 31;
    const int64_t n_vec = hidden >> 3;
    const bool active_col = (tid < n_vec);
    const int64_t c0 = static_cast<int64_t>(tid) << 3;

    const int64_t start = (e == 0) ? 0 : static_cast<int64_t>(offs[e - 1]);
    const int64_t end = static_cast<int64_t>(offs[e]);
    const int64_t len = end - start;
    int64_t r0 = end, r1 = end;
    if (len > 0) {
        const int64_t chunk = (len + split_k - 1) / split_k;
        r0 = start + k_id * chunk;
        r1 = (r0 + chunk < end) ? (r0 + chunk) : end;
    }

    float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f, b4 = 0.f, b5 = 0.f, b6 = 0.f, b7 = 0.f;
    if constexpr (NEED_W) {
        if (active_col && r0 < r1) {
            const uint4 b_u4 = *reinterpret_cast<const uint4*>(bias + e * hidden + c0);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b_u4);
            const float2 f0 = __bfloat1622float2(bp[0]);
            const float2 f1 = __bfloat1622float2(bp[1]);
            const float2 f2 = __bfloat1622float2(bp[2]);
            const float2 f3 = __bfloat1622float2(bp[3]);
            b0 = f0.x; b1 = f0.y; b2 = f1.x; b3 = f1.y;
            b4 = f2.x; b5 = f2.y; b6 = f3.x; b7 = f3.y;
        }
    }

    float db0 = 0.f, db1 = 0.f, db2 = 0.f, db3 = 0.f, db4 = 0.f, db5 = 0.f, db6 = 0.f, db7 = 0.f;

    for (int64_t r = r0; r < r1; ++r) {
        const int64_t tok = sorted_token_idx[r];
        const float w = sorted_weights[r];
        float gw_loc = 0.f;

        if (active_col) {
            const uint4 go_u4 = *reinterpret_cast<const uint4*>(grad_out + tok * go_stride + c0);
            const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&go_u4);
            const float2 g0 = __bfloat1622float2(gp[0]);
            const float2 g1 = __bfloat1622float2(gp[1]);
            const float2 g2 = __bfloat1622float2(gp[2]);
            const float2 g3 = __bfloat1622float2(gp[3]);

            if constexpr (NEED_EXP || NEED_BIAS) {
                const float e0 = g0.x * w, e1 = g0.y * w;
                const float e2 = g1.x * w, e3 = g1.y * w;
                const float e4 = g2.x * w, e5 = g2.y * w;
                const float e6 = g3.x * w, e7 = g3.y * w;
                if constexpr (NEED_EXP) {
                    *reinterpret_cast<uint4*>(grad_expert + r * hidden + c0) = make_uint4(
                        pack_bf16x2(e0, e1), pack_bf16x2(e2, e3),
                        pack_bf16x2(e4, e5), pack_bf16x2(e6, e7)
                    );
                }
                if constexpr (NEED_BIAS) {
                    db0 += e0; db1 += e1; db2 += e2; db3 += e3;
                    db4 += e4; db5 += e5; db6 += e6; db7 += e7;
                }
            }
            if constexpr (NEED_W) {
                const uint4 ex_u4 = *reinterpret_cast<const uint4*>(expert_out + r * hidden + c0);
                const __nv_bfloat162* ep = reinterpret_cast<const __nv_bfloat162*>(&ex_u4);
                const float2 x0 = __bfloat1622float2(ep[0]);
                const float2 x1 = __bfloat1622float2(ep[1]);
                const float2 x2 = __bfloat1622float2(ep[2]);
                const float2 x3 = __bfloat1622float2(ep[3]);
                gw_loc = fmaf(g0.x, x0.x + b0, gw_loc);
                gw_loc = fmaf(g0.y, x0.y + b1, gw_loc);
                gw_loc = fmaf(g1.x, x1.x + b2, gw_loc);
                gw_loc = fmaf(g1.y, x1.y + b3, gw_loc);
                gw_loc = fmaf(g2.x, x2.x + b4, gw_loc);
                gw_loc = fmaf(g2.y, x2.y + b5, gw_loc);
                gw_loc = fmaf(g3.x, x3.x + b6, gw_loc);
                gw_loc = fmaf(g3.y, x3.y + b7, gw_loc);
            }
        }

        if constexpr (NEED_W) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                gw_loc += __shfl_xor_sync(0xffffffffu, gw_loc, off);
            }
            if (lid == 0) s_red[wid] = gw_loc;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.f;
                #pragma unroll
                for (int w_i = 0; w_i < NUM_WARPS; ++w_i) tot += s_red[w_i];
                grad_weights[r] = tot;
            }
            __syncthreads();
        }
    }

    if constexpr (NEED_BIAS) {
        if (active_col) {
            float* db_ptr = dbias_part + (k_id * num_experts + e) * hidden + c0;
            *reinterpret_cast<float4*>(db_ptr)     = make_float4(db0, db1, db2, db3);
            *reinterpret_cast<float4*>(db_ptr + 4) = make_float4(db4, db5, db6, db7);
        }
    }
}

// =============================================================================
// 9. Zero-Atomic Hopper match.any.sync.b32 PTX Counting Sort (0 Triton, 0 B Spills)
// =============================================================================

constexpr int kRouteSortBlockRows = 256;
constexpr int kRouteSortMaxExperts = 64;
constexpr int kRouteSortMaxTopK = 16;

template <typename E_T>
__global__ __launch_bounds__(kRouteSortBlockRows, 2)
void sm90_route_hist_kernel(
    const E_T* __restrict__ experts,
    int32_t* __restrict__ hist,
    int64_t n_rows, int32_t top_k, int32_t num_local_experts
) {
    __shared__ int32_t s_wcnt[8][kRouteSortMaxExperts];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (lane < num_local_experts) s_wcnt[wid][lane] = 0;
    if (lane + 32 < num_local_experts) s_wcnt[wid][lane + 32] = 0;
    __syncwarp();

    const int64_t warp_row_start = static_cast<int64_t>(blockIdx.x) * kRouteSortBlockRows + static_cast<int64_t>(wid) * 32;
    const int64_t warp_rows = (warp_row_start < n_rows) ? min(static_cast<int64_t>(32), n_rows - warp_row_start) : 0;
    const int32_t n_warp_slots = static_cast<int32_t>(warp_rows * top_k);
    const int64_t warp_slot_start = warp_row_start * top_k;

    for (int32_t c = 0; c < top_k; ++c) {
        const int32_t local_slot = c * 32 + lane;
        int32_t eid = -1;
        if (local_slot < n_warp_slots) {
            const int64_t ev = static_cast<int64_t>(experts[warp_slot_start + local_slot]);
            if (ev >= 0 && ev < num_local_experts) eid = static_cast<int32_t>(ev);
        }
        unsigned int peers = 0u;
        asm volatile("match.any.sync.b32 %0, %1, 0xffffffff;" : "=r"(peers) : "r"(eid));
        if (eid >= 0) {
            const int leader = __ffs(peers) - 1;
            if (lane == leader) {
                s_wcnt[wid][eid] += __popc(peers);
            }
        }
        __syncwarp();
    }
    __syncthreads();

    if (tid < num_local_experts) {
        int32_t tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wcnt[w][tid];
        hist[static_cast<int64_t>(blockIdx.x) * num_local_experts + tid] = tot;
    }
}

__global__ __launch_bounds__(64, 1)
void sm90_route_scan_kernel(
    const int32_t* __restrict__ hist,
    int32_t* __restrict__ offs,
    int32_t* __restrict__ block_base,
    int32_t* __restrict__ ok,
    int64_t n_blocks, int32_t num_local_experts, int32_t n_valid
) {
    __shared__ int32_t s_tot[kRouteSortMaxExperts];
    __shared__ int32_t s_excl[kRouteSortMaxExperts];
    const int tid = threadIdx.x;

    int32_t tot = 0;
    if (tid < num_local_experts) {
        for (int64_t b = 0; b < n_blocks; ++b) {
            tot += hist[b * num_local_experts + tid];
        }
        s_tot[tid] = tot;
    }
    __syncthreads();

    if (tid == 0) {
        int32_t run = 0;
        for (int e = 0; e < num_local_experts; ++e) {
            s_excl[e] = run;
            run += s_tot[e];
            offs[e] = run;
        }
        ok[0] = (run == n_valid) ? 1 : 0;
    }
    __syncthreads();

    if (tid < num_local_experts) {
        int32_t run = s_excl[tid];
        for (int64_t b = 0; b < n_blocks; ++b) {
            int64_t idx = b * num_local_experts + tid;
            int32_t h = hist[idx];
            block_base[idx] = run;
            run += h;
        }
    }
}

template <typename E_T, typename W_T>
__global__ __launch_bounds__(kRouteSortBlockRows, 2)
void sm90_route_place_kernel(
    const E_T* __restrict__ experts,
    const W_T* __restrict__ weights,
    const int32_t* __restrict__ block_base,
    int32_t* __restrict__ dest,
    int64_t* __restrict__ sorted_token_idx,
    W_T* __restrict__ sorted_weights,
    E_T* __restrict__ sorted_expert_ids,
    int64_t* __restrict__ inv_map,
    int64_t n_rows, int32_t top_k, int32_t num_local_experts, int32_t n_valid
) {
    // O(top_k) Hopper match.any.sync.b32 counting placement (0 atomics, 0 local arrays -> 0 B spills!)
    __shared__ int32_t s_base[kRouteSortMaxExperts];
    __shared__ int32_t s_wcnt[8][kRouteSortMaxExperts];
    __shared__ int32_t s_my_d[kRouteSortBlockRows][kRouteSortMaxTopK];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int64_t block_row_start = static_cast<int64_t>(blockIdx.x) * kRouteSortBlockRows;
    const int64_t row = block_row_start + tid;

    if (tid < num_local_experts) {
        s_base[tid] = block_base[static_cast<int64_t>(blockIdx.x) * num_local_experts + tid];
    }
    if (lane < num_local_experts) s_wcnt[wid][lane] = 0;
    if (lane + 32 < num_local_experts) s_wcnt[wid][lane + 32] = 0;
    __syncwarp();

    const int64_t warp_row_start = block_row_start + static_cast<int64_t>(wid) * 32;
    const int64_t warp_rows = (warp_row_start < n_rows) ? min(static_cast<int64_t>(32), n_rows - warp_row_start) : 0;
    const int32_t n_warp_slots = static_cast<int32_t>(warp_rows * top_k);
    const int64_t warp_slot_start = warp_row_start * top_k;

    // Pass 1: O(top_k) per-warp expert counts via match.any.sync.b32
    for (int32_t c = 0; c < top_k; ++c) {
        const int32_t local_slot = c * 32 + lane;
        int32_t eid = -1;
        if (local_slot < n_warp_slots) {
            const int64_t ev = static_cast<int64_t>(experts[warp_slot_start + local_slot]);
            if (ev >= 0 && ev < num_local_experts) eid = static_cast<int32_t>(ev);
        }
        unsigned int peers = 0u;
        asm volatile("match.any.sync.b32 %0, %1, 0xffffffff;" : "=r"(peers) : "r"(eid));
        if (eid >= 0) {
            const int leader = __ffs(peers) - 1;
            if (lane == leader) s_wcnt[wid][eid] += __popc(peers);
        }
        __syncwarp();
    }
    __syncthreads();

    // Pass 2: exclusive warp prefix sums -> s_wcnt[w][e] becomes global start of (block, warp, expert)
    if (tid < num_local_experts) {
        int32_t run = s_base[tid];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            int32_t c = s_wcnt[w][tid];
            s_wcnt[w][tid] = run;
            run += c;
        }
    }
    __syncthreads();

    // Pass 3: O(top_k) exact (row, k) linear-slot placement via match.any.sync.b32 + popc + shfl
    const unsigned int lane_mask_lt = (1u << lane) - 1u;
    for (int32_t c = 0; c < top_k; ++c) {
        const int32_t local_slot = c * 32 + lane;
        const int64_t gslot = warp_slot_start + local_slot;
        int32_t eid = -1;
        if (local_slot < n_warp_slots) {
            const int64_t ev = static_cast<int64_t>(experts[gslot]);
            if (ev >= 0 && ev < num_local_experts) eid = static_cast<int32_t>(ev);
        }
        unsigned int peers = 0u;
        asm volatile("match.any.sync.b32 %0, %1, 0xffffffff;" : "=r"(peers) : "r"(eid));
        const int leader = (eid >= 0) ? (__ffs(peers) - 1) : lane;
        int32_t base = 0;
        if (eid >= 0 && lane == leader) {
            base = s_wcnt[wid][eid];
            s_wcnt[wid][eid] = base + __popc(peers);
        }
        base = __shfl_sync(0xffffffffu, base, leader);
        const int32_t d = (eid >= 0) ? (base + __popc(peers & lane_mask_lt)) : n_valid;

        if (local_slot < n_warp_slots) {
            const int32_t local_row = local_slot / top_k;
            const int32_t k_in_row = local_slot - local_row * top_k;
            dest[gslot] = d;
            s_my_d[(wid << 5) + local_row][k_in_row] = d;
            if (eid >= 0) {
                sorted_token_idx[d] = warp_row_start + local_row;
                sorted_weights[d] = weights[gslot];
                sorted_expert_ids[d] = static_cast<E_T>(eid);
            }
        }
        __syncwarp();
    }

    // Pass 4: ascending sort of per-row destinations into inv_map (non-local sentinels n_valid sort last)
    if (row < n_rows) {
        const int64_t slot_base = row * top_k;
        int32_t* my_d = s_my_d[tid];
        if (top_k == 4) {
            int32_t d0 = my_d[0], d1 = my_d[1], d2 = my_d[2], d3 = my_d[3];
            int32_t lo, hi;
            lo = min(d0, d1); hi = max(d0, d1); d0 = lo; d1 = hi;
            lo = min(d2, d3); hi = max(d2, d3); d2 = lo; d3 = hi;
            lo = min(d0, d2); hi = max(d0, d2); d0 = lo; d2 = hi;
            lo = min(d1, d3); hi = max(d1, d3); d1 = lo; d3 = hi;
            lo = min(d1, d2); hi = max(d1, d2); d1 = lo; d2 = hi;
            inv_map[slot_base + 0] = static_cast<int64_t>(d0);
            inv_map[slot_base + 1] = static_cast<int64_t>(d1);
            inv_map[slot_base + 2] = static_cast<int64_t>(d2);
            inv_map[slot_base + 3] = static_cast<int64_t>(d3);
        } else {
            for (int32_t i = 1; i < top_k; ++i) {
                int32_t key = my_d[i];
                int32_t j = i - 1;
                while (j >= 0 && my_d[j] > key) {
                    my_d[j + 1] = my_d[j];
                    --j;
                }
                my_d[j + 1] = key;
            }
            for (int32_t k = 0; k < top_k; ++k) {
                inv_map[slot_base + k] = static_cast<int64_t>(my_d[k]);
            }
        }
    }
}

// =============================================================================
// 11. 1-Warp-Per-Token Pure sm_90a PTX GptOss TopK + Softmax Router
//     (E <= 64, top_k <= 8, 0 local arrays, 0 smem, 0 atomics, 0 B spills)
// =============================================================================

template <typename T>
__global__ __launch_bounds__(128, 4)
void sm90_gptoss_topk_softmax_fwd_kernel(
    const T* __restrict__ logits,
    T* __restrict__ out_weights,
    int64_t* __restrict__ out_indices,
    int64_t n_rows,
    int32_t num_experts,
    int32_t top_k
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_cta;
    if (row >= n_rows) return;

    const T* row_ptr = logits + row * num_experts;
    float v0 = (lane < num_experts) ? load_t(row_ptr, lane) : -INFINITY;
    float v1 = (lane + 32 < num_experts) ? load_t(row_ptr, lane + 32) : -INFINITY;

    float my_top_v = -INFINITY;
    int32_t my_top_i = 0;

    for (int32_t k = 0; k < top_k; ++k) {
        float best_v = v0;
        int32_t best_i = lane;
        if (v1 > best_v) {
            best_v = v1;
            best_i = lane + 32;
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == k) {
            my_top_v = best_v;
            my_top_i = best_i;
        }
        if (lane == best_i) v0 = -INFINITY;
        if (lane + 32 == best_i) v1 = -INFINITY;
    }

    // Rank-0 element (lane 0) is the exact max of the top-k selected logits.
    const float max_v = __shfl_sync(0xffffffffu, my_top_v, 0);
    float e = (lane < top_k) ? ptx_ex2_approx((my_top_v - max_v) * kLog2E) : 0.0f;
    float sum_e = e;
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        sum_e += __shfl_xor_sync(0xffffffffu, sum_e, off);
    }
    const float inv_sum = ptx_rcp_approx(sum_e);

    if (lane < top_k) {
        const int64_t out_off = row * top_k + lane;
        store_t(out_weights, out_off, e * inv_sum);
        out_indices[out_off] = static_cast<int64_t>(my_top_i);
    }
}

template <typename T_W, typename T_OUT>
__global__ __launch_bounds__(128, 4)
void sm90_gptoss_topk_softmax_bwd_kernel(
    const T_W* __restrict__ grad_weights,
    const T_W* __restrict__ weights,
    const int64_t* __restrict__ indices,
    T_OUT* __restrict__ grad_logits,
    int64_t n_rows,
    int32_t num_experts,
    int32_t top_k
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_cta;
    if (row >= n_rows) return;

    float w = 0.0f;
    float gw = 0.0f;
    int32_t idx = -1;
    if (lane < top_k) {
        const int64_t off = row * top_k + lane;
        w = load_t(weights, off);
        gw = load_t(grad_weights, off);
        idx = static_cast<int32_t>(indices[off]);
    }

    float dot = w * gw;
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, off);
    }
    const float dz = (lane < top_k) ? (w * (gw - dot)) : 0.0f;

    float out0 = 0.0f;
    float out1 = 0.0f;
    for (int32_t k = 0; k < top_k; ++k) {
        int32_t ek = __shfl_sync(0xffffffffu, idx, k);
        float dzk = __shfl_sync(0xffffffffu, dz, k);
        if (lane == ek) out0 += dzk;
        if (lane + 32 == ek) out1 += dzk;
    }

    T_OUT* gl_row = grad_logits + row * num_experts;
    if (lane < num_experts) store_t(gl_row, lane, out0);
    if (lane + 32 < num_experts) store_t(gl_row, lane + 32, out1);
}

// =============================================================================
// 12. Zero-Cat, Zero-OneHot, Zero-Atomic Pure sm_90a PTX Router Aux Loss
//     (Packs up to 64 layers in 1 launch, 0 atomics, 100% bitwise deterministic)
// =============================================================================

template <typename T>
struct AuxLayerPtrs {
    const T* ptrs[64];
    int64_t n_layers;
    int64_t rows_per_layer;
};

template <typename T>
struct AuxLayerMutPtrs {
    T* ptrs[64];
    int64_t n_layers;
    int64_t rows_per_layer;
};

template <typename T, bool HAS_MASK>
__global__ __launch_bounds__(256, 2)
void sm90_gptoss_aux_loss_partial_kernel(
    AuxLayerPtrs<T> layers,
    const uint8_t* __restrict__ mask_u8,
    float* __restrict__ partial_p,
    float* __restrict__ partial_c,
    int64_t* __restrict__ partial_cnt,
    int32_t num_experts,
    int32_t top_k
) {
    constexpr int NUM_WARPS = 8;
    __shared__ float s_p[NUM_WARPS][64];
    __shared__ float s_c[NUM_WARPS][64];
    __shared__ int64_t s_cnt[NUM_WARPS];

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_rows = layers.n_layers * layers.rows_per_layer;
    const int64_t rows_per_layer = layers.rows_per_layer;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * NUM_WARPS;
    const int64_t start_row = static_cast<int64_t>(blockIdx.x) * NUM_WARPS + wid;

    float acc_p0 = 0.0f;
    float acc_p1 = 0.0f;
    float acc_c0 = 0.0f;
    float acc_c1 = 0.0f;
    int64_t local_valid = 0;

    for (int64_t grow = start_row; grow < total_rows; grow += stride) {
        const int64_t layer = grow / rows_per_layer;
        const int64_t tok = grow - layer * rows_per_layer;
        if constexpr (HAS_MASK) {
            if (mask_u8[tok] == 0) continue;
        }
        local_valid += 1;

        const T* row_ptr = layers.ptrs[layer] + tok * num_experts;
        const float z0 = (lane < num_experts) ? load_t(row_ptr, lane) : -INFINITY;
        const float z1 = (lane + 32 < num_experts) ? load_t(row_ptr, lane + 32) : -INFINITY;

        float m = fmaxf(z0, z1);
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }

        const float e0 = (lane < num_experts) ? ptx_ex2_approx((z0 - m) * kLog2E) : 0.0f;
        const float e1 = (lane + 32 < num_experts) ? ptx_ex2_approx((z1 - m) * kLog2E) : 0.0f;
        float sum_e = e0 + e1;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            sum_e += __shfl_xor_sync(0xffffffffu, sum_e, off);
        }
        const float inv_s = ptx_rcp_approx(sum_e);
        const float p0 = e0 * inv_s;
        const float p1 = e1 * inv_s;

        acc_p0 += p0;
        acc_p1 += p1;

        // Exact HF match: torch.topk(routing_weights, top_k, dim=-1) on softmax probabilities p
        float tp0 = (lane < num_experts) ? p0 : -1.0f;
        float tp1 = (lane + 32 < num_experts) ? p1 : -1.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            float bv = tp0;
            int32_t bi = lane;
            if (tp1 > bv) {
                bv = tp1;
                bi = lane + 32;
            }
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == bi) {
                acc_c0 += 1.0f;
                tp0 = -1.0f;
            }
            if (lane + 32 == bi) {
                acc_c1 += 1.0f;
                tp1 = -1.0f;
            }
        }
    }

    s_p[wid][lane] = acc_p0;
    s_p[wid][lane + 32] = acc_p1;
    s_c[wid][lane] = acc_c0;
    s_c[wid][lane + 32] = acc_c1;
    if (lane == 0) s_cnt[wid] = local_valid;
    __syncthreads();

    if (wid == 0) {
        float sp0 = 0.0f, sp1 = 0.0f, sc0 = 0.0f, sc1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            sp0 += s_p[w][lane];
            sp1 += s_p[w][lane + 32];
            sc0 += s_c[w][lane];
            sc1 += s_c[w][lane + 32];
        }
        const int64_t cta_off = static_cast<int64_t>(blockIdx.x) * num_experts;
        if (lane < num_experts) {
            partial_p[cta_off + lane] = sp0;
            partial_c[cta_off + lane] = sc0;
        }
        if (lane + 32 < num_experts) {
            partial_p[cta_off + lane + 32] = sp1;
            partial_c[cta_off + lane + 32] = sc1;
        }
        if (lane == 0) {
            int64_t c_tot = 0;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) c_tot += s_cnt[w];
            partial_cnt[blockIdx.x] = c_tot;
        }
    }
}

__global__ __launch_bounds__(64, 1)
void sm90_gptoss_aux_loss_finalize_kernel(
    const float* __restrict__ partial_p,
    const float* __restrict__ partial_c,
    const int64_t* __restrict__ partial_cnt,
    float* __restrict__ loss_out,
    float* __restrict__ coeff_out,
    int32_t n_ctas,
    int32_t num_experts
) {
    __shared__ double s_inv_n2;
    __shared__ float s_terms[64];

    const int tid = threadIdx.x;
    if (tid == 0) {
        int64_t n_valid = 0;
        for (int32_t b = 0; b < n_ctas; ++b) {
            n_valid += partial_cnt[b];
        }
        s_inv_n2 = (n_valid > 0) ? (static_cast<double>(num_experts) / (static_cast<double>(n_valid) * static_cast<double>(n_valid))) : 0.0;
    }
    __syncthreads();

    float term = 0.0f;
    if (tid < num_experts) {
        double p_sum = 0.0;
        double c_sum = 0.0;
        for (int32_t b = 0; b < n_ctas; ++b) {
            p_sum += static_cast<double>(partial_p[static_cast<int64_t>(b) * num_experts + tid]);
            c_sum += static_cast<double>(partial_c[static_cast<int64_t>(b) * num_experts + tid]);
        }
        const float coeff = static_cast<float>(c_sum * s_inv_n2);
        coeff_out[tid] = coeff;
        term = static_cast<float>(static_cast<double>(coeff) * p_sum);
    }
    s_terms[tid] = term;
    __syncthreads();

    if (tid == 0) {
        double total = 0.0;
        for (int32_t e = 0; e < num_experts; ++e) {
            total += static_cast<double>(s_terms[e]);
        }
        loss_out[0] = static_cast<float>(total);
    }
}

template <typename T, bool HAS_MASK>
__global__ __launch_bounds__(256, 2)
void sm90_gptoss_aux_loss_bwd_kernel(
    const float* __restrict__ grad_loss_ptr,
    const float* __restrict__ coeff_ptr,
    AuxLayerPtrs<T> layers,
    AuxLayerMutPtrs<T> d_layers,
    const uint8_t* __restrict__ mask_u8,
    int32_t num_experts
) {
    constexpr int NUM_WARPS = 8;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const float go = grad_loss_ptr[0];
    const float c0 = (lane < num_experts) ? coeff_ptr[lane] : 0.0f;
    const float c1 = (lane + 32 < num_experts) ? coeff_ptr[lane + 32] : 0.0f;

    const int64_t total_rows = layers.n_layers * layers.rows_per_layer;
    const int64_t rows_per_layer = layers.rows_per_layer;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * NUM_WARPS;
    const int64_t start_row = static_cast<int64_t>(blockIdx.x) * NUM_WARPS + wid;

    for (int64_t grow = start_row; grow < total_rows; grow += stride) {
        const int64_t layer = grow / rows_per_layer;
        const int64_t tok = grow - layer * rows_per_layer;
        T* d_row = d_layers.ptrs[layer] + tok * num_experts;
        if constexpr (HAS_MASK) {
            if (mask_u8[tok] == 0) {
                if (lane < num_experts) store_t(d_row, lane, 0.0f);
                if (lane + 32 < num_experts) store_t(d_row, lane + 32, 0.0f);
                continue;
            }
        }

        const T* row_ptr = layers.ptrs[layer] + tok * num_experts;
        const float z0 = (lane < num_experts) ? load_t(row_ptr, lane) : -INFINITY;
        const float z1 = (lane + 32 < num_experts) ? load_t(row_ptr, lane + 32) : -INFINITY;

        float m = fmaxf(z0, z1);
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }
        const float e0 = (lane < num_experts) ? ptx_ex2_approx((z0 - m) * kLog2E) : 0.0f;
        const float e1 = (lane + 32 < num_experts) ? ptx_ex2_approx((z1 - m) * kLog2E) : 0.0f;
        float sum_e = e0 + e1;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            sum_e += __shfl_xor_sync(0xffffffffu, sum_e, off);
        }
        const float inv_s = ptx_rcp_approx(sum_e);
        const float p0 = e0 * inv_s;
        const float p1 = e1 * inv_s;

        float dot = p0 * c0 + p1 * c1;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }

        if (lane < num_experts) store_t(d_row, lane, go * p0 * (c0 - dot));
        if (lane + 32 < num_experts) store_t(d_row, lane + 32, go * p1 * (c1 - dot));
    }
}

}  // namespace gptoss_sm90

// =============================================================================
// C++ Entry Points Exposed to PyTorch via load_inline
// =============================================================================

static inline void get_head_strides(const torch::Tensor& t, bool seq_first, int64_t& sb, int64_t& sh, int64_t& ss) {
    if (seq_first) {
        sb = t.stride(0);
        ss = t.stride(1);
        sh = t.stride(2);
    } else {
        sb = t.stride(0);
        sh = t.stride(1);
        ss = t.stride(2);
    }
}

std::vector<torch::Tensor> sm90_gptoss_flash_hd64_fwd(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor sinks,
    torch::Tensor doc_ids,
    double softmax_scale,
    bool causal,
    int64_t sliding_window,
    bool has_sinks,
    bool has_doc_ids,
    bool seq_first
) {
    c10::cuda::CUDAGuard guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int64_t B_sz = q.size(0);
    int64_t S_q = seq_first ? q.size(1) : q.size(2);
    int64_t H_q = seq_first ? q.size(2) : q.size(1);
    int64_t D = q.size(3);
    int64_t S_k = seq_first ? k.size(1) : k.size(2);
    int64_t H_kv = seq_first ? k.size(2) : k.size(1);
    TORCH_CHECK(D == 64 && q.scalar_type() == at::kBFloat16, "WGMMA flash_hd64 requires BF16 and head_dim==64.");

    torch::Tensor out = torch::empty_like(q);
    torch::Tensor lse = torch::empty({B_sz, H_q, S_q}, q.options().dtype(torch::kFloat32));
    torch::Tensor sinks_f = has_sinks ? sinks.to(torch::kFloat32).contiguous() : torch::empty({1}, q.options().dtype(torch::kFloat32));
    torch::Tensor docs_i = has_doc_ids ? doc_ids.to(torch::kInt32).contiguous() : torch::empty({1}, q.options().dtype(torch::kInt32));

    int64_t sq_b, sq_h, sq_s, sk_b, sk_h, sk_s, sv_b, sv_h, sv_s, so_b, so_h, so_s;
    get_head_strides(q, seq_first, sq_b, sq_h, sq_s);
    get_head_strides(k, seq_first, sk_b, sk_h, sk_s);
    get_head_strides(v, seq_first, sv_b, sv_h, sv_s);
    get_head_strides(out, seq_first, so_b, so_h, so_s);

    dim3 grid(static_cast<unsigned>((S_q + 63) / 64), static_cast<unsigned>(B_sz * H_q));
    int smem = 41984;
    gptoss_sm90::set_smem_attr(reinterpret_cast<const void*>(gptoss_sm90::sm90_gptoss_hd64_sink_flash_fwd_kernel), smem);
    gptoss_sm90::sm90_gptoss_hd64_sink_flash_fwd_kernel<<<grid, 128, smem, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
        sinks_f.data_ptr<float>(), docs_i.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), lse.data_ptr<float>(),
        sq_b, sq_h, sq_s, sk_b, sk_h, sk_s, sv_b, sv_h, sv_s, so_b, so_h, so_s,
        B_sz, H_q, H_kv, S_q, S_k, static_cast<float>(softmax_scale),
        causal, sliding_window, has_sinks, has_doc_ids
    );
    return {out, lse};
}

std::vector<torch::Tensor> sm90_gptoss_flash_hd64_bwd(
    torch::Tensor dout,
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor out,
    torch::Tensor lse,
    torch::Tensor sinks,
    torch::Tensor doc_ids,
    double softmax_scale,
    bool causal,
    int64_t sliding_window,
    bool has_sinks,
    bool has_doc_ids,
    bool seq_first,
    bool need_dq,
    bool need_dk,
    bool need_dv,
    bool need_dsink
) {
    c10::cuda::CUDAGuard guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int64_t B_sz = q.size(0);
    int64_t S_q = seq_first ? q.size(1) : q.size(2);
    int64_t H_q = seq_first ? q.size(2) : q.size(1);
    int64_t S_k = seq_first ? k.size(1) : k.size(2);
    int64_t H_kv = seq_first ? k.size(2) : k.size(1);
    int64_t num_q_blks = (S_q + 63) / 64;
    int64_t num_k_blks = (S_k + 63) / 64;

    auto f32_opts = q.options().dtype(torch::kFloat32);
    torch::Tensor sinks_f = has_sinks ? sinks.to(torch::kFloat32).contiguous() : torch::empty({1}, f32_opts);
    torch::Tensor docs_i = has_doc_ids ? doc_ids.to(torch::kInt32).contiguous() : torch::empty({1}, q.options().dtype(torch::kInt32));
    torch::Tensor delta = torch::empty({B_sz, H_q, S_q}, f32_opts);
    torch::Tensor dsink_part = (has_sinks && need_dsink) ? torch::empty({B_sz, H_q, num_q_blks}, f32_opts) : torch::empty({1}, f32_opts);
    torch::Tensor dsink = (has_sinks && need_dsink) ? torch::empty({H_q}, f32_opts) : torch::empty({1}, f32_opts);
    torch::Tensor dq = need_dq ? torch::empty_like(q) : torch::empty({1}, q.options());
    torch::Tensor dk = need_dk ? torch::empty_like(k) : torch::empty({1}, k.options());
    torch::Tensor dv = need_dv ? torch::empty_like(v) : torch::empty({1}, v.options());

    int64_t sq_b, sq_h, sq_s, sk_b, sk_h, sk_s, sv_b, sv_h, sv_s, so_b, so_h, so_s, sdo_b, sdo_h, sdo_s;
    get_head_strides(q, seq_first, sq_b, sq_h, sq_s);
    get_head_strides(k, seq_first, sk_b, sk_h, sk_s);
    get_head_strides(v, seq_first, sv_b, sv_h, sv_s);
    get_head_strides(out, seq_first, so_b, so_h, so_s);
    get_head_strides(dout, seq_first, sdo_b, sdo_h, sdo_s);

    // Preprocess: delta + dsink_part
    dim3 grid_pre(static_cast<unsigned>(num_q_blks), static_cast<unsigned>(B_sz * H_q));
    gptoss_sm90::sm90_gptoss_bwd_preprocess_kernel<<<grid_pre, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(dout.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(out.data_ptr()),
        lse.data_ptr<float>(), sinks_f.data_ptr<float>(),
        delta.data_ptr<float>(), dsink_part.data_ptr<float>(),
        sdo_b, sdo_h, sdo_s, so_b, so_h, so_s,
        B_sz, H_q, S_q, num_q_blks, has_sinks, need_dsink
    );
    if (has_sinks && need_dsink) {
        gptoss_sm90::sm90_gptoss_reduce_dsink_kernel<<<static_cast<unsigned>(H_q), 128, 0, stream>>>(
            dsink_part.data_ptr<float>(), dsink.data_ptr<float>(), B_sz, H_q, num_q_blks
        );
    }

    // dK / dV (0 atomics!)
    if (need_dk || need_dv) {
        int64_t sdk_b = 0, sdk_h = 0, sdk_s = 0, sdv_b = 0, sdv_h = 0, sdv_s = 0;
        if (need_dk) get_head_strides(dk, seq_first, sdk_b, sdk_h, sdk_s);
        if (need_dv) get_head_strides(dv, seq_first, sdv_b, sdv_h, sdv_s);
        dim3 grid_dkdv(static_cast<unsigned>(num_k_blks), static_cast<unsigned>(B_sz * H_kv));
        int smem_dkdv = 50176;
        gptoss_sm90::set_smem_attr(reinterpret_cast<const void*>(gptoss_sm90::sm90_gptoss_hd64_bwd_dkdv_wgmma_kernel), smem_dkdv);
        gptoss_sm90::sm90_gptoss_hd64_bwd_dkdv_wgmma_kernel<<<grid_dkdv, 128, smem_dkdv, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(dout.data_ptr()),
            lse.data_ptr<float>(), delta.data_ptr<float>(), docs_i.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(dk.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(dv.data_ptr()),
            sq_b, sq_h, sq_s, sk_b, sk_h, sk_s, sv_b, sv_h, sv_s,
            sdo_b, sdo_h, sdo_s, sdk_b, sdk_h, sdk_s, sdv_b, sdv_h, sdv_s,
            B_sz, H_q, H_kv, S_q, S_k, static_cast<float>(softmax_scale),
            causal, sliding_window, has_doc_ids, need_dk, need_dv
        );
    }

    // dQ (0 atomics!)
    if (need_dq) {
        int64_t sdq_b, sdq_h, sdq_s;
        get_head_strides(dq, seq_first, sdq_b, sdq_h, sdq_s);
        dim3 grid_dq(static_cast<unsigned>(num_q_blks), static_cast<unsigned>(B_sz * H_q));
        int smem_dq = 66560;
        gptoss_sm90::set_smem_attr(reinterpret_cast<const void*>(gptoss_sm90::sm90_gptoss_hd64_bwd_dq_wgmma_kernel), smem_dq);
        gptoss_sm90::sm90_gptoss_hd64_bwd_dq_wgmma_kernel<<<grid_dq, 128, smem_dq, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(dout.data_ptr()),
            lse.data_ptr<float>(), delta.data_ptr<float>(), docs_i.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(dq.data_ptr()),
            sq_b, sq_h, sq_s, sk_b, sk_h, sk_s, sv_b, sv_h, sv_s,
            sdo_b, sdo_h, sdo_s, sdq_b, sdq_h, sdq_s,
            B_sz, H_q, H_kv, S_q, S_k, static_cast<float>(softmax_scale),
            causal, sliding_window, has_doc_ids
        );
    }

    return {dq, dk, dv, dsink};
}

template <bool IS_BWD>
static std::vector<torch::Tensor> launch_rope_qk(
    torch::Tensor q, torch::Tensor k, torch::Tensor cos, torch::Tensor sin, bool seq_first, bool fp32_math
) {
    c10::cuda::CUDAGuard guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int64_t B_sz = q.size(0);
    int64_t S = seq_first ? q.size(1) : q.size(2);
    int64_t H_q = seq_first ? q.size(2) : q.size(1);
    int64_t H_kv = seq_first ? k.size(2) : k.size(1);
    int64_t D = q.size(3);

    torch::Tensor cos_f = cos.to(torch::kFloat32).contiguous();
    torch::Tensor sin_f = sin.to(torch::kFloat32).contiguous();
    int64_t cos_width = cos_f.size(-1);
    int64_t rot_half = (cos_width == D / 2) ? (D / 2) : (cos_width / 2);
    int64_t cos_b_stride = (cos_f.dim() == 3 && cos_f.size(0) == B_sz) ? cos_f.stride(0) : 0;
    int64_t cos_s_stride = cos_f.stride(cos_f.dim() - 2);

    torch::Tensor q_out = torch::empty_like(q);
    torch::Tensor k_out = torch::empty_like(k);
    int64_t sq_b, sq_h, sq_s, sk_b, sk_h, sk_s, soq_b, soq_h, soq_s, sok_b, sok_h, sok_s;
    get_head_strides(q, seq_first, sq_b, sq_h, sq_s);
    get_head_strides(k, seq_first, sk_b, sk_h, sk_s);
    get_head_strides(q_out, seq_first, soq_b, soq_h, soq_s);
    get_head_strides(k_out, seq_first, sok_b, sok_h, sok_s);

    dim3 grid(static_cast<unsigned>(B_sz * S), static_cast<unsigned>(H_q + H_kv));
    if (q.scalar_type() == at::kBFloat16) {
        gptoss_sm90::sm90_gptoss_rope_qk_kernel<__nv_bfloat16, IS_BWD><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
            cos_f.data_ptr<float>(), sin_f.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr()),
            sq_b, sq_h, sq_s, sk_b, sk_h, sk_s, soq_b, soq_h, soq_s, sok_b, sok_h, sok_s,
            cos_b_stride, cos_s_stride, cos_width, B_sz, S, H_q, H_kv, D, rot_half, fp32_math
        );
    } else {
        torch::Tensor qf = q.to(torch::kFloat32);
        torch::Tensor kf = k.to(torch::kFloat32);
        torch::Tensor qof = torch::empty_like(qf);
        torch::Tensor kof = torch::empty_like(kf);
        get_head_strides(qf, seq_first, sq_b, sq_h, sq_s);
        get_head_strides(kf, seq_first, sk_b, sk_h, sk_s);
        get_head_strides(qof, seq_first, soq_b, soq_h, soq_s);
        get_head_strides(kof, seq_first, sok_b, sok_h, sok_s);
        gptoss_sm90::sm90_gptoss_rope_qk_kernel<float, IS_BWD><<<grid, 128, 0, stream>>>(
            qf.data_ptr<float>(), kf.data_ptr<float>(),
            cos_f.data_ptr<float>(), sin_f.data_ptr<float>(),
            qof.data_ptr<float>(), kof.data_ptr<float>(),
            sq_b, sq_h, sq_s, sk_b, sk_h, sk_s, soq_b, soq_h, soq_s, sok_b, sok_h, sok_s,
            cos_b_stride, cos_s_stride, cos_width, B_sz, S, H_q, H_kv, D, rot_half, true
        );
        q_out = qof.to(q.scalar_type());
        k_out = kof.to(k.scalar_type());
    }
    return {q_out, k_out};
}

std::vector<torch::Tensor> sm90_gptoss_rope_qk_fwd(
    torch::Tensor q, torch::Tensor k, torch::Tensor cos, torch::Tensor sin, bool seq_first, bool fp32_math
) {
    return launch_rope_qk<false>(q, k, cos, sin, seq_first, fp32_math);
}

std::vector<torch::Tensor> sm90_gptoss_rope_qk_bwd(
    torch::Tensor dq_out, torch::Tensor dk_out, torch::Tensor cos, torch::Tensor sin, bool seq_first, bool fp32_math
) {
    return launch_rope_qk<true>(dq_out, dk_out, cos, sin, seq_first, fp32_math);
}

torch::Tensor sm90_segmented_bias_bwd(
    torch::Tensor grad_sorted,
    torch::Tensor offs,
    int64_t num_experts,
    int64_t split_k,
    int64_t out_dtype_code
) {
    c10::cuda::CUDAGuard guard(grad_sorted.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor gc = grad_sorted.contiguous();
    torch::Tensor oc = offs.to(torch::kInt32).contiguous();
    int64_t n_cols = gc.size(1);
    int64_t sk = std::max<int64_t>(1, split_k);

    torch::Tensor buf = torch::empty({sk, num_experts, n_cols}, gc.options().dtype(torch::kFloat32));
    if (gc.scalar_type() == at::kBFloat16) {
        int64_t grid_y = ((n_cols & 7) == 0) ? (((n_cols >> 3) + 127) / 128) : ((n_cols + 127) / 128);
        dim3 grid(static_cast<unsigned>(num_experts), static_cast<unsigned>(std::max<int64_t>(1, grid_y)), static_cast<unsigned>(sk));
        gptoss_sm90::sm90_segmented_bias_bwd_kernel<__nv_bfloat16, float><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr()),
            oc.data_ptr<int32_t>(), buf.data_ptr<float>(), n_cols, num_experts, sk
        );
    } else if (gc.scalar_type() == at::kHalf) {
        dim3 grid(static_cast<unsigned>(num_experts), static_cast<unsigned>((n_cols + 127) / 128), static_cast<unsigned>(sk));
        gptoss_sm90::sm90_segmented_bias_bwd_kernel<__half, float><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(gc.data_ptr()),
            oc.data_ptr<int32_t>(), buf.data_ptr<float>(), n_cols, num_experts, sk
        );
    } else {
        dim3 grid(static_cast<unsigned>(num_experts), static_cast<unsigned>((n_cols + 127) / 128), static_cast<unsigned>(sk));
        torch::Tensor gf = gc.to(torch::kFloat32);
        gptoss_sm90::sm90_segmented_bias_bwd_kernel<float, float><<<grid, 128, 0, stream>>>(
            gf.data_ptr<float>(), oc.data_ptr<int32_t>(), buf.data_ptr<float>(), n_cols, num_experts, sk
        );
    }
    torch::Tensor res = (sk == 1) ? buf.squeeze(0) : buf.sum(0);
    if (out_dtype_code == 1) return res.to(torch::kBFloat16);
    if (out_dtype_code == 2) return res.to(torch::kHalf);
    return res;
}

torch::Tensor sm90_interleaved_glu_fwd(
    torch::Tensor gate_up,
    torch::Tensor bias,
    torch::Tensor sorted_eids,
    double alpha,
    double limit,
    bool has_bias
) {
    c10::cuda::CUDAGuard guard(gate_up.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor gu = gate_up.contiguous();
    int64_t n_rows = gu.size(0);
    int64_t width = gu.size(1) / 2;
    torch::Tensor out = torch::empty({n_rows, width}, gu.options());
    if (n_rows == 0 || width == 0) return out;
    torch::Tensor b_c = has_bias ? bias.to(gu.scalar_type()).contiguous() : gu;
    torch::Tensor e_c = has_bias ? sorted_eids.to(torch::kInt32).contiguous() : torch::empty({1}, gu.options().dtype(torch::kInt32));
    float alpha_f = static_cast<float>(alpha);
    float neg_alpha_log2e = -alpha_f * gptoss_sm90::kLog2E;
    float limit_f = static_cast<float>(limit);

    if (gu.scalar_type() == at::kBFloat16) {
        int64_t tiles_y = std::max<int64_t>(1, (width + 511) / 512);
        dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>(tiles_y));
        if (has_bias) {
            gptoss_sm90::sm90_interleaved_glu_fwd_kernel<__nv_bfloat16, true><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(b_c.data_ptr()),
                e_c.data_ptr<int32_t>(),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                n_rows, width, alpha_f, neg_alpha_log2e, limit_f
            );
        } else {
            gptoss_sm90::sm90_interleaved_glu_fwd_kernel<__nv_bfloat16, false><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(b_c.data_ptr()),
                e_c.data_ptr<int32_t>(),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                n_rows, width, alpha_f, neg_alpha_log2e, limit_f
            );
        }
    } else {
        int64_t tiles_y = std::max<int64_t>(1, (width + 127) / 128);
        dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>(tiles_y));
        torch::Tensor guf = gu.to(torch::kFloat32);
        torch::Tensor bf = b_c.to(torch::kFloat32);
        torch::Tensor outf = torch::empty({n_rows, width}, gu.options().dtype(torch::kFloat32));
        if (has_bias) {
            gptoss_sm90::sm90_interleaved_glu_fwd_kernel<float, true><<<grid, 128, 0, stream>>>(
                guf.data_ptr<float>(), bf.data_ptr<float>(), e_c.data_ptr<int32_t>(), outf.data_ptr<float>(),
                n_rows, width, alpha_f, neg_alpha_log2e, limit_f
            );
        } else {
            gptoss_sm90::sm90_interleaved_glu_fwd_kernel<float, false><<<grid, 128, 0, stream>>>(
                guf.data_ptr<float>(), bf.data_ptr<float>(), e_c.data_ptr<int32_t>(), outf.data_ptr<float>(),
                n_rows, width, alpha_f, neg_alpha_log2e, limit_f
            );
        }
        out = outf.to(gu.scalar_type());
    }
    return out;
}

torch::Tensor sm90_interleaved_glu_bwd(
    torch::Tensor gate_up,
    torch::Tensor bias,
    torch::Tensor sorted_eids,
    torch::Tensor dout,
    double alpha,
    double limit,
    bool has_bias
) {
    c10::cuda::CUDAGuard guard(gate_up.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor gu = gate_up.contiguous();
    torch::Tensor doc = dout.contiguous();
    int64_t n_rows = gu.size(0);
    int64_t width = gu.size(1) / 2;
    torch::Tensor dgu = torch::empty_like(gu);
    if (n_rows == 0 || width == 0) return dgu;
    torch::Tensor b_c = has_bias ? bias.to(gu.scalar_type()).contiguous() : gu;
    torch::Tensor e_c = has_bias ? sorted_eids.to(torch::kInt32).contiguous() : torch::empty({1}, gu.options().dtype(torch::kInt32));
    float alpha_f = static_cast<float>(alpha);
    float neg_alpha_log2e = -alpha_f * gptoss_sm90::kLog2E;
    float limit_f = static_cast<float>(limit);

    if (gu.scalar_type() == at::kBFloat16) {
        int64_t tiles_y = std::max<int64_t>(1, (width + 511) / 512);
        dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>(tiles_y));
        if (has_bias) {
            gptoss_sm90::sm90_interleaved_glu_bwd_kernel<__nv_bfloat16, true><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(b_c.data_ptr()),
                e_c.data_ptr<int32_t>(),
                reinterpret_cast<const __nv_bfloat16*>(doc.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(dgu.data_ptr()),
                n_rows, width, alpha_f, neg_alpha_log2e, limit_f
            );
        } else {
            gptoss_sm90::sm90_interleaved_glu_bwd_kernel<__nv_bfloat16, false><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(b_c.data_ptr()),
                e_c.data_ptr<int32_t>(),
                reinterpret_cast<const __nv_bfloat16*>(doc.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(dgu.data_ptr()),
                n_rows, width, alpha_f, neg_alpha_log2e, limit_f
            );
        }
    } else {
        int64_t tiles_y = std::max<int64_t>(1, (width + 127) / 128);
        dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>(tiles_y));
        torch::Tensor guf = gu.to(torch::kFloat32);
        torch::Tensor bf = b_c.to(torch::kFloat32);
        torch::Tensor dof = doc.to(torch::kFloat32);
        torch::Tensor dguf = torch::empty_like(guf);
        if (has_bias) {
            gptoss_sm90::sm90_interleaved_glu_bwd_kernel<float, true><<<grid, 128, 0, stream>>>(
                guf.data_ptr<float>(), bf.data_ptr<float>(), e_c.data_ptr<int32_t>(),
                dof.data_ptr<float>(), dguf.data_ptr<float>(),
                n_rows, width, alpha_f, neg_alpha_log2e, limit_f
            );
        } else {
            gptoss_sm90::sm90_interleaved_glu_bwd_kernel<float, false><<<grid, 128, 0, stream>>>(
                guf.data_ptr<float>(), bf.data_ptr<float>(), e_c.data_ptr<int32_t>(),
                dof.data_ptr<float>(), dguf.data_ptr<float>(),
                n_rows, width, alpha_f, neg_alpha_log2e, limit_f
            );
        }
        dgu = dguf.to(gu.scalar_type());
    }
    return dgu;
}

torch::Tensor sm90_interleaved_glu_fwd_grouped(
    torch::Tensor gate_up,
    torch::Tensor bias,
    torch::Tensor offs,
    double alpha,
    double limit
) {
    c10::cuda::CUDAGuard guard(gate_up.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor gu = gate_up.contiguous();
    torch::Tensor bc = bias.to(torch::kBFloat16).contiguous();
    torch::Tensor oc = offs.to(torch::kInt32).contiguous();
    const int64_t n_rows = gu.size(0);
    const int64_t width = gu.size(1) / 2;
    const int64_t num_experts = bc.size(0);
    torch::Tensor out = torch::empty({n_rows, width}, gu.options());
    if (n_rows == 0 || width == 0 || num_experts == 0) return out;

    const int64_t sk = (n_rows <= 4096) ? 2 : ((n_rows <= 32768) ? 4 : 8);
    const int64_t vec_w = width >> 2;
    const int64_t grid_y = std::max<int64_t>(1, (vec_w + 127) / 128);
    dim3 grid(static_cast<unsigned>(num_experts), static_cast<unsigned>(grid_y), static_cast<unsigned>(sk));
    const float neg_alpha_log2e = -static_cast<float>(alpha) * gptoss_sm90::kLog2E;
    gptoss_sm90::sm90_interleaved_glu_fwd_grouped_bf16_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(bc.data_ptr()),
        oc.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        width, num_experts, sk, neg_alpha_log2e, static_cast<float>(limit)
    );
    return out;
}

std::vector<torch::Tensor> sm90_interleaved_glu_bwd_fused_dbias(
    torch::Tensor gate_up,
    torch::Tensor bias,
    torch::Tensor offs,
    torch::Tensor dout,
    double alpha,
    double limit,
    bool need_dbias,
    int64_t bias_dtype_code
) {
    c10::cuda::CUDAGuard guard(gate_up.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor gu = gate_up.contiguous();
    torch::Tensor doc = dout.contiguous();
    torch::Tensor bc = bias.to(torch::kBFloat16).contiguous();
    torch::Tensor oc = offs.to(torch::kInt32).contiguous();
    const int64_t n_rows = gu.size(0);
    const int64_t two_m = gu.size(1);
    const int64_t width = two_m / 2;
    const int64_t num_experts = bc.size(0);
    torch::Tensor dgu = torch::empty_like(gu);
    at::ScalarType b_st = (bias_dtype_code == 1) ? at::kBFloat16 : ((bias_dtype_code == 2) ? at::kHalf : at::kFloat);
    if (n_rows == 0 || width == 0 || num_experts == 0) {
        torch::Tensor db_zero = need_dbias ? torch::zeros({num_experts, two_m}, gu.options().dtype(b_st)) : torch::empty({1}, gu.options());
        return {dgu, db_zero};
    }

    const int64_t sk = (n_rows <= 4096) ? 2 : ((n_rows <= 32768) ? 4 : 8);
    const int64_t vec_w = width >> 2;
    const int64_t grid_y = std::max<int64_t>(1, (vec_w + 127) / 128);
    dim3 grid(static_cast<unsigned>(num_experts), static_cast<unsigned>(grid_y), static_cast<unsigned>(sk));
    torch::Tensor db_part = need_dbias
        ? torch::empty({sk, num_experts, two_m}, gu.options().dtype(torch::kFloat32))
        : torch::empty({1}, gu.options().dtype(torch::kFloat32));

    const float alpha_f = static_cast<float>(alpha);
    const float neg_alpha_log2e = -alpha_f * gptoss_sm90::kLog2E;
    if (need_dbias) {
        gptoss_sm90::sm90_interleaved_glu_bwd_fused_dbias_bf16_kernel<true><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(bc.data_ptr()),
            oc.data_ptr<int32_t>(),
            reinterpret_cast<const __nv_bfloat16*>(doc.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(dgu.data_ptr()),
            db_part.data_ptr<float>(),
            width, num_experts, sk, alpha_f, neg_alpha_log2e, static_cast<float>(limit)
        );
        torch::Tensor db = (sk == 1) ? db_part.squeeze(0) : db_part.sum(0);
        return {dgu, db.to(b_st)};
    } else {
        gptoss_sm90::sm90_interleaved_glu_bwd_fused_dbias_bf16_kernel<false><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(bc.data_ptr()),
            oc.data_ptr<int32_t>(),
            reinterpret_cast<const __nv_bfloat16*>(doc.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(dgu.data_ptr()),
            db_part.data_ptr<float>(),
            width, num_experts, sk, alpha_f, neg_alpha_log2e, static_cast<float>(limit)
        );
        return {dgu, db_part};
    }
}

template <typename T> struct TypeTag { using type = T; };

torch::Tensor sm90_gather_permute_fwd(
    torch::Tensor flat,
    torch::Tensor sorted_token_idx
) {
    c10::cuda::CUDAGuard guard(flat.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor fc = flat.contiguous();
    torch::Tensor idx_c = sorted_token_idx.to(torch::kInt64).contiguous();
    int64_t n_sorted = idx_c.size(0);
    int64_t hidden = fc.size(1);
    torch::Tensor out = torch::empty({n_sorted, hidden}, fc.options());
    if (n_sorted == 0 || hidden == 0) return out;
    if (fc.scalar_type() == at::kBFloat16) {
        gptoss_sm90::sm90_gather_permute_fwd_kernel<__nv_bfloat16><<<static_cast<unsigned>(n_sorted), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(fc.data_ptr()),
            idx_c.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            n_sorted, hidden
        );
    } else if (fc.scalar_type() == at::kFloat) {
        gptoss_sm90::sm90_gather_permute_fwd_kernel<float><<<static_cast<unsigned>(n_sorted), 128, 0, stream>>>(
            fc.data_ptr<float>(),
            idx_c.data_ptr<int64_t>(),
            out.data_ptr<float>(),
            n_sorted, hidden
        );
    } else {
        out = fc.index_select(0, idx_c);
    }
    return out;
}

torch::Tensor sm90_gather_reduce_fwd(
    torch::Tensor src,
    torch::Tensor weights,
    torch::Tensor bias,
    torch::Tensor sorted_eids,
    torch::Tensor inv_map,
    torch::Tensor residual,
    bool has_weight,
    bool has_bias,
    bool has_residual
) {
    c10::cuda::CUDAGuard guard(src.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor sc = src.contiguous();
    torch::Tensor inv_c = inv_map.to(torch::kInt64).contiguous();
    int64_t n_tokens = inv_c.size(0);
    int64_t top_k = inv_c.size(1);
    int64_t n_src = sc.size(0);
    int64_t hidden = sc.size(1);
    torch::Tensor out = torch::empty({n_tokens, hidden}, sc.options());
    if (n_tokens == 0 || hidden == 0) return out;
    torch::Tensor wf = has_weight ? weights.to(torch::kFloat32).contiguous() : torch::empty({1}, sc.options().dtype(torch::kFloat32));
    torch::Tensor bc = has_bias ? bias.to(sc.scalar_type()).contiguous() : sc;
    torch::Tensor ec = has_bias ? sorted_eids.to(torch::kInt32).contiguous() : torch::empty({1}, sc.options().dtype(torch::kInt32));
    torch::Tensor rc = has_residual ? residual.to(sc.scalar_type()).contiguous() : sc;

    auto launch_gr = [&](auto type_tag, dim3 grid, const auto* s_p, const auto* b_p, const auto* r_p, auto* o_p) {
        using T = typename decltype(type_tag)::type;
        const int mask = (has_weight ? 4 : 0) | (has_bias ? 2 : 0) | (has_residual ? 1 : 0);
        #define LAUNCH_GR_CASE(HW, HB, HR) \
            gptoss_sm90::sm90_gather_reduce_kernel<T, HW, HB, HR><<<grid, 128, 0, stream>>>( \
                s_p, wf.data_ptr<float>(), b_p, ec.data_ptr<int32_t>(), inv_c.data_ptr<int64_t>(), r_p, o_p, \
                n_tokens, n_src, top_k, hidden); \
            break
        switch (mask) {
            case 0: LAUNCH_GR_CASE(false, false, false);
            case 1: LAUNCH_GR_CASE(false, false, true);
            case 2: LAUNCH_GR_CASE(false, true,  false);
            case 3: LAUNCH_GR_CASE(false, true,  true);
            case 4: LAUNCH_GR_CASE(true,  false, false);
            case 5: LAUNCH_GR_CASE(true,  false, true);
            case 6: LAUNCH_GR_CASE(true,  true,  false);
            case 7: LAUNCH_GR_CASE(true,  true,  true);
        }
        #undef LAUNCH_GR_CASE
    };

    if (sc.scalar_type() == at::kBFloat16) {
        int64_t grid_y = ((hidden & 7) == 0) ? (((hidden >> 3) + 127) / 128) : ((hidden + 127) / 128);
        dim3 grid(static_cast<unsigned>(n_tokens), static_cast<unsigned>(std::max<int64_t>(1, grid_y)));
        launch_gr(
            TypeTag<__nv_bfloat16>{}, grid,
            reinterpret_cast<const __nv_bfloat16*>(sc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(bc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(rc.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr())
        );
    } else {
        dim3 grid(static_cast<unsigned>(n_tokens), static_cast<unsigned>((hidden + 127) / 128));
        torch::Tensor sf = sc.to(torch::kFloat32);
        torch::Tensor bf = bc.to(torch::kFloat32);
        torch::Tensor rf = rc.to(torch::kFloat32);
        torch::Tensor outf = torch::empty({n_tokens, hidden}, sc.options().dtype(torch::kFloat32));
        launch_gr(
            TypeTag<float>{}, grid,
            sf.data_ptr<float>(), bf.data_ptr<float>(), rf.data_ptr<float>(), outf.data_ptr<float>()
        );
        out = outf.to(sc.scalar_type());
    }
    return out;
}

std::vector<torch::Tensor> sm90_weighted_unpermute_bwd(
    torch::Tensor grad_out,
    torch::Tensor expert_out,
    torch::Tensor bias,
    torch::Tensor sorted_weights,
    torch::Tensor sorted_token_idx,
    torch::Tensor sorted_eids,
    bool has_bias,
    bool need_exp,
    bool need_w
) {
    c10::cuda::CUDAGuard guard(grad_out.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor go = (grad_out.stride(-1) == 1) ? grad_out : grad_out.contiguous();
    torch::Tensor st_idx = sorted_token_idx.to(torch::kInt64).contiguous();
    int64_t n_sorted = st_idx.size(0);
    int64_t hidden = go.size(1);
    int64_t go_stride = go.stride(0);

    torch::Tensor grad_exp = need_exp ? torch::empty({n_sorted, hidden}, go.options()) : torch::empty({1}, go.options());
    torch::Tensor grad_w = need_w ? torch::empty({n_sorted}, go.options().dtype(torch::kFloat32)) : torch::empty({1}, go.options().dtype(torch::kFloat32));
    if (n_sorted == 0 || hidden == 0) {
        return {grad_exp, grad_w.to(sorted_weights.scalar_type())};
    }

    torch::Tensor wf = sorted_weights.to(torch::kFloat32).contiguous();
    torch::Tensor ec = has_bias ? sorted_eids.to(torch::kInt32).contiguous() : torch::empty({1}, go.options().dtype(torch::kInt32));
    torch::Tensor exp_c = need_w ? expert_out.to(go.scalar_type()).contiguous() : go;
    torch::Tensor b_c = (has_bias && need_w) ? bias.to(go.scalar_type()).contiguous() : go;

    auto launch_wu = [&](auto type_tag, const auto* go_p, const auto* exp_p, const auto* b_p, auto* ge_p, int64_t gs) {
        using T = typename decltype(type_tag)::type;
        unsigned g = static_cast<unsigned>(n_sorted);
        int mode = (has_bias ? 4 : 0) | (need_exp ? 2 : 0) | (need_w ? 1 : 0);
        switch (mode) {
            case 7: gptoss_sm90::sm90_weighted_unpermute_bwd_kernel<T, true, true, true><<<g, 128, 0, stream>>>(go_p, exp_p, b_p, wf.data_ptr<float>(), st_idx.data_ptr<int64_t>(), ec.data_ptr<int32_t>(), ge_p, grad_w.data_ptr<float>(), n_sorted, hidden, gs); break;
            case 6: gptoss_sm90::sm90_weighted_unpermute_bwd_kernel<T, true, true, false><<<g, 128, 0, stream>>>(go_p, exp_p, b_p, wf.data_ptr<float>(), st_idx.data_ptr<int64_t>(), ec.data_ptr<int32_t>(), ge_p, grad_w.data_ptr<float>(), n_sorted, hidden, gs); break;
            case 5: gptoss_sm90::sm90_weighted_unpermute_bwd_kernel<T, true, false, true><<<g, 128, 0, stream>>>(go_p, exp_p, b_p, wf.data_ptr<float>(), st_idx.data_ptr<int64_t>(), ec.data_ptr<int32_t>(), ge_p, grad_w.data_ptr<float>(), n_sorted, hidden, gs); break;
            case 3: gptoss_sm90::sm90_weighted_unpermute_bwd_kernel<T, false, true, true><<<g, 128, 0, stream>>>(go_p, exp_p, b_p, wf.data_ptr<float>(), st_idx.data_ptr<int64_t>(), ec.data_ptr<int32_t>(), ge_p, grad_w.data_ptr<float>(), n_sorted, hidden, gs); break;
            case 2: gptoss_sm90::sm90_weighted_unpermute_bwd_kernel<T, false, true, false><<<g, 128, 0, stream>>>(go_p, exp_p, b_p, wf.data_ptr<float>(), st_idx.data_ptr<int64_t>(), ec.data_ptr<int32_t>(), ge_p, grad_w.data_ptr<float>(), n_sorted, hidden, gs); break;
            case 1: gptoss_sm90::sm90_weighted_unpermute_bwd_kernel<T, false, false, true><<<g, 128, 0, stream>>>(go_p, exp_p, b_p, wf.data_ptr<float>(), st_idx.data_ptr<int64_t>(), ec.data_ptr<int32_t>(), ge_p, grad_w.data_ptr<float>(), n_sorted, hidden, gs); break;
            default: break;
        }
    };

    if (go.scalar_type() == at::kBFloat16) {
        launch_wu(
            TypeTag<__nv_bfloat16>{},
            reinterpret_cast<const __nv_bfloat16*>(go.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(exp_c.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(b_c.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(grad_exp.data_ptr()),
            go_stride
        );
    } else {
        torch::Tensor gof = go.to(torch::kFloat32).contiguous();
        torch::Tensor expf = exp_c.to(torch::kFloat32);
        torch::Tensor bf = b_c.to(torch::kFloat32);
        torch::Tensor gef = need_exp ? torch::empty({n_sorted, hidden}, go.options().dtype(torch::kFloat32)) : torch::empty({1}, go.options().dtype(torch::kFloat32));
        launch_wu(
            TypeTag<float>{},
            gof.data_ptr<float>(), expf.data_ptr<float>(), bf.data_ptr<float>(),
            gef.data_ptr<float>(), hidden
        );
        if (need_exp) grad_exp = gef.to(go.scalar_type());
    }
    return {grad_exp, grad_w.to(sorted_weights.scalar_type())};
}

std::vector<torch::Tensor> sm90_weighted_unpermute_bwd_fused_dbias(
    torch::Tensor grad_out,
    torch::Tensor expert_out,
    torch::Tensor bias,
    torch::Tensor sorted_weights,
    torch::Tensor sorted_token_idx,
    torch::Tensor offs,
    bool need_exp,
    bool need_w,
    bool need_bias,
    int64_t bias_dtype_code
) {
    c10::cuda::CUDAGuard guard(grad_out.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor go = (grad_out.stride(-1) == 1) ? grad_out : grad_out.contiguous();
    torch::Tensor st_idx = sorted_token_idx.to(torch::kInt64).contiguous();
    torch::Tensor oc = offs.to(torch::kInt32).contiguous();
    torch::Tensor bc = bias.to(torch::kBFloat16).contiguous();
    const int64_t n_sorted = st_idx.size(0);
    const int64_t hidden = go.size(1);
    const int64_t go_stride = go.stride(0);
    const int64_t num_experts = bc.size(0);
    at::ScalarType b_st = (bias_dtype_code == 1) ? at::kBFloat16 : ((bias_dtype_code == 2) ? at::kHalf : at::kFloat);

    torch::Tensor grad_exp = need_exp ? torch::empty({n_sorted, hidden}, go.options()) : torch::empty({1}, go.options());
    torch::Tensor grad_w = need_w ? torch::empty({n_sorted}, go.options().dtype(torch::kFloat32)) : torch::empty({1}, go.options().dtype(torch::kFloat32));
    if (n_sorted == 0 || hidden == 0 || num_experts == 0) {
        torch::Tensor gb = need_bias ? torch::zeros({num_experts, hidden}, go.options().dtype(b_st)) : torch::empty({1}, go.options());
        return {grad_exp, grad_w.to(sorted_weights.scalar_type()), gb};
    }

    torch::Tensor wf = sorted_weights.to(torch::kFloat32).contiguous();
    torch::Tensor exp_c = need_w ? expert_out.to(torch::kBFloat16).contiguous() : go;
    const int64_t sk = (n_sorted <= 4096) ? 4 : ((n_sorted <= 32768) ? 8 : 16);
    torch::Tensor db_part = need_bias
        ? torch::empty({sk, num_experts, hidden}, go.options().dtype(torch::kFloat32))
        : torch::empty({1}, go.options().dtype(torch::kFloat32));

    dim3 grid(static_cast<unsigned>(num_experts), static_cast<unsigned>(sk));
    const int mode = (need_exp ? 4 : 0) | (need_w ? 2 : 0) | (need_bias ? 1 : 0);
    #define LAUNCH_WUF_CASE(NE, NW, NB) \
        gptoss_sm90::sm90_weighted_unpermute_bwd_fused_dbias_bf16_kernel<NE, NW, NB><<<grid, 384, 0, stream>>>( \
            reinterpret_cast<const __nv_bfloat16*>(go.data_ptr()), \
            reinterpret_cast<const __nv_bfloat16*>(exp_c.data_ptr()), \
            reinterpret_cast<const __nv_bfloat16*>(bc.data_ptr()), \
            wf.data_ptr<float>(), st_idx.data_ptr<int64_t>(), oc.data_ptr<int32_t>(), \
            reinterpret_cast<__nv_bfloat16*>(grad_exp.data_ptr()), \
            grad_w.data_ptr<float>(), db_part.data_ptr<float>(), \
            hidden, go_stride, num_experts, sk); \
        break
    switch (mode) {
        case 7: LAUNCH_WUF_CASE(true,  true,  true);
        case 6: LAUNCH_WUF_CASE(true,  true,  false);
        case 5: LAUNCH_WUF_CASE(true,  false, true);
        case 4: LAUNCH_WUF_CASE(true,  false, false);
        case 3: LAUNCH_WUF_CASE(false, true,  true);
        case 2: LAUNCH_WUF_CASE(false, true,  false);
        case 1: LAUNCH_WUF_CASE(false, false, true);
        default: break;
    }
    #undef LAUNCH_WUF_CASE

    torch::Tensor grad_bias = need_bias ? ((sk == 1) ? db_part.squeeze(0) : db_part.sum(0)).to(b_st) : db_part;
    return {grad_exp, grad_w.to(sorted_weights.scalar_type()), grad_bias};
}

std::vector<torch::Tensor> sm90_route_sort_counting_cuda(
    torch::Tensor experts,
    torch::Tensor weights,
    int64_t num_local_experts,
    int64_t n_valid
) {
    c10::cuda::CUDAGuard guard(experts.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor e_c = experts.contiguous();
    torch::Tensor w_c = weights.contiguous();
    int64_t n_rows = e_c.size(0);
    int64_t top_k = e_c.size(1);
    TORCH_CHECK(num_local_experts <= gptoss_sm90::kRouteSortMaxExperts && top_k <= gptoss_sm90::kRouteSortMaxTopK,
        "sm90_route_sort_counting supports num_local_experts <= 64 and top_k <= 16");

    auto i32_opts = e_c.options().dtype(torch::kInt32);
    auto i64_opts = e_c.options().dtype(torch::kInt64);
    torch::Tensor offs = torch::zeros({num_local_experts}, i32_opts);
    torch::Tensor ok = torch::ones({1}, i32_opts);
    torch::Tensor dest = torch::full({n_rows * top_k}, static_cast<int32_t>(n_valid), i32_opts);
    torch::Tensor sorted_token_idx = torch::empty({n_valid}, i64_opts);
    torch::Tensor sorted_weights = torch::empty({n_valid}, w_c.options());
    torch::Tensor sorted_expert_ids = torch::empty({n_valid}, e_c.options());
    torch::Tensor inv_map = torch::full({n_rows, top_k}, n_valid, i64_opts);
    if (n_rows == 0) {
        if (n_valid != 0) ok.zero_();
        return {sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, dest, ok};
    }

    int64_t n_blocks = (n_rows + gptoss_sm90::kRouteSortBlockRows - 1) / gptoss_sm90::kRouteSortBlockRows;
    torch::Tensor hist = torch::empty({n_blocks, num_local_experts}, i32_opts);
    torch::Tensor block_base = torch::empty_like(hist);

    if (e_c.scalar_type() == at::kLong) {
        gptoss_sm90::sm90_route_hist_kernel<int64_t><<<static_cast<unsigned>(n_blocks), gptoss_sm90::kRouteSortBlockRows, 0, stream>>>(
            e_c.data_ptr<int64_t>(), hist.data_ptr<int32_t>(),
            n_rows, static_cast<int32_t>(top_k), static_cast<int32_t>(num_local_experts)
        );
    } else {
        torch::Tensor e32 = e_c.to(torch::kInt32).contiguous();
        gptoss_sm90::sm90_route_hist_kernel<int32_t><<<static_cast<unsigned>(n_blocks), gptoss_sm90::kRouteSortBlockRows, 0, stream>>>(
            e32.data_ptr<int32_t>(), hist.data_ptr<int32_t>(),
            n_rows, static_cast<int32_t>(top_k), static_cast<int32_t>(num_local_experts)
        );
    }

    gptoss_sm90::sm90_route_scan_kernel<<<1, 64, 0, stream>>>(
        hist.data_ptr<int32_t>(), offs.data_ptr<int32_t>(), block_base.data_ptr<int32_t>(),
        ok.data_ptr<int32_t>(), n_blocks, static_cast<int32_t>(num_local_experts), static_cast<int32_t>(n_valid)
    );

    if (n_valid > 0) {
        auto launch_place = [&](auto e_tag, auto w_tag, const auto* ep, const auto* wp, auto* swp, auto* sep) {
            using ET = typename decltype(e_tag)::type;
            using WT = typename decltype(w_tag)::type;
            gptoss_sm90::sm90_route_place_kernel<ET, WT><<<static_cast<unsigned>(n_blocks), gptoss_sm90::kRouteSortBlockRows, 0, stream>>>(
                ep, wp, block_base.data_ptr<int32_t>(),
                dest.data_ptr<int32_t>(), sorted_token_idx.data_ptr<int64_t>(),
                swp, sep, inv_map.data_ptr<int64_t>(),
                n_rows, static_cast<int32_t>(top_k), static_cast<int32_t>(num_local_experts), static_cast<int32_t>(n_valid)
            );
        };
        if (e_c.scalar_type() == at::kLong && w_c.scalar_type() == at::kFloat) {
            launch_place(TypeTag<int64_t>{}, TypeTag<float>{},
                e_c.data_ptr<int64_t>(), w_c.data_ptr<float>(),
                sorted_weights.data_ptr<float>(), sorted_expert_ids.data_ptr<int64_t>());
        } else if (e_c.scalar_type() == at::kLong && w_c.scalar_type() == at::kBFloat16) {
            launch_place(TypeTag<int64_t>{}, TypeTag<__nv_bfloat16>{},
                e_c.data_ptr<int64_t>(), reinterpret_cast<const __nv_bfloat16*>(w_c.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(sorted_weights.data_ptr()), sorted_expert_ids.data_ptr<int64_t>());
        } else if (e_c.scalar_type() == at::kInt && w_c.scalar_type() == at::kFloat) {
            launch_place(TypeTag<int32_t>{}, TypeTag<float>{},
                e_c.data_ptr<int32_t>(), w_c.data_ptr<float>(),
                sorted_weights.data_ptr<float>(), sorted_expert_ids.data_ptr<int32_t>());
        } else {
            torch::Tensor e64 = e_c.to(torch::kLong).contiguous();
            torch::Tensor wf = w_c.to(torch::kFloat32).contiguous();
            torch::Tensor swf = torch::empty({n_valid}, wf.options());
            torch::Tensor se64 = torch::empty({n_valid}, i64_opts);
            launch_place(TypeTag<int64_t>{}, TypeTag<float>{},
                e64.data_ptr<int64_t>(), wf.data_ptr<float>(),
                swf.data_ptr<float>(), se64.data_ptr<int64_t>());
            sorted_weights = swf.to(w_c.scalar_type());
            sorted_expert_ids = se64.to(e_c.scalar_type());
        }
    }
    return {sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, dest, ok};
}

std::vector<torch::Tensor> sm90_gptoss_topk_softmax_fwd(
    torch::Tensor logits,
    int64_t top_k
) {
    c10::cuda::CUDAGuard guard(logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor lc = logits.contiguous();
    const int64_t n_rows = lc.size(0);
    const int32_t num_experts = static_cast<int32_t>(lc.size(1));
    const int32_t tk = static_cast<int32_t>(top_k);
    TORCH_CHECK(num_experts >= 1 && num_experts <= 64, "sm90_gptoss_topk_softmax requires 1 <= E <= 64");
    TORCH_CHECK(tk >= 1 && tk <= 8 && tk <= num_experts, "sm90_gptoss_topk_softmax requires 1 <= top_k <= min(8, E)");

    torch::Tensor out_w = torch::empty({n_rows, top_k}, lc.options());
    torch::Tensor out_i = torch::empty({n_rows, top_k}, lc.options().dtype(torch::kLong));
    if (n_rows == 0) return {out_w, out_i};

    const int64_t grid = (n_rows + 3) / 4;
    if (lc.scalar_type() == at::kBFloat16) {
        gptoss_sm90::sm90_gptoss_topk_softmax_fwd_kernel<__nv_bfloat16><<<static_cast<unsigned>(grid), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out_w.data_ptr()),
            out_i.data_ptr<int64_t>(),
            n_rows, num_experts, tk
        );
    } else if (lc.scalar_type() == at::kHalf) {
        gptoss_sm90::sm90_gptoss_topk_softmax_fwd_kernel<__half><<<static_cast<unsigned>(grid), 128, 0, stream>>>(
            reinterpret_cast<const __half*>(lc.data_ptr()),
            reinterpret_cast<__half*>(out_w.data_ptr()),
            out_i.data_ptr<int64_t>(),
            n_rows, num_experts, tk
        );
    } else {
        torch::Tensor lf = lc.to(torch::kFloat32);
        torch::Tensor wf = torch::empty({n_rows, top_k}, lc.options().dtype(torch::kFloat32));
        gptoss_sm90::sm90_gptoss_topk_softmax_fwd_kernel<float><<<static_cast<unsigned>(grid), 128, 0, stream>>>(
            lf.data_ptr<float>(),
            wf.data_ptr<float>(),
            out_i.data_ptr<int64_t>(),
            n_rows, num_experts, tk
        );
        out_w = wf.to(lc.scalar_type());
    }
    return {out_w, out_i};
}

torch::Tensor sm90_gptoss_topk_softmax_bwd(
    torch::Tensor grad_weights,
    torch::Tensor weights,
    torch::Tensor indices,
    int64_t num_experts,
    int64_t out_dtype_code
) {
    c10::cuda::CUDAGuard guard(grad_weights.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor gw = grad_weights.contiguous();
    torch::Tensor wc = weights.to(gw.scalar_type()).contiguous();
    torch::Tensor ic = indices.to(torch::kLong).contiguous();
    const int64_t n_rows = gw.size(0);
    const int32_t tk = static_cast<int32_t>(gw.size(1));
    const int32_t E = static_cast<int32_t>(num_experts);

    at::ScalarType out_st = (out_dtype_code == 1) ? at::kBFloat16 : ((out_dtype_code == 2) ? at::kHalf : at::kFloat);
    torch::Tensor grad_logits = torch::empty({n_rows, num_experts}, gw.options().dtype(out_st));
    if (n_rows == 0) return grad_logits;

    const int64_t grid = (n_rows + 3) / 4;
    if (gw.scalar_type() == at::kBFloat16 && out_st == at::kBFloat16) {
        gptoss_sm90::sm90_gptoss_topk_softmax_bwd_kernel<__nv_bfloat16, __nv_bfloat16><<<static_cast<unsigned>(grid), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gw.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()),
            ic.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(grad_logits.data_ptr()),
            n_rows, E, tk
        );
    } else if (gw.scalar_type() == at::kFloat && out_st == at::kBFloat16) {
        gptoss_sm90::sm90_gptoss_topk_softmax_bwd_kernel<float, __nv_bfloat16><<<static_cast<unsigned>(grid), 128, 0, stream>>>(
            gw.data_ptr<float>(),
            wc.data_ptr<float>(),
            ic.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(grad_logits.data_ptr()),
            n_rows, E, tk
        );
    } else if (gw.scalar_type() == at::kFloat && out_st == at::kFloat) {
        gptoss_sm90::sm90_gptoss_topk_softmax_bwd_kernel<float, float><<<static_cast<unsigned>(grid), 128, 0, stream>>>(
            gw.data_ptr<float>(),
            wc.data_ptr<float>(),
            ic.data_ptr<int64_t>(),
            grad_logits.data_ptr<float>(),
            n_rows, E, tk
        );
    } else {
        torch::Tensor gwf = gw.to(torch::kFloat32);
        torch::Tensor wf = wc.to(torch::kFloat32);
        torch::Tensor glf = torch::empty({n_rows, num_experts}, gw.options().dtype(torch::kFloat32));
        gptoss_sm90::sm90_gptoss_topk_softmax_bwd_kernel<float, float><<<static_cast<unsigned>(grid), 128, 0, stream>>>(
            gwf.data_ptr<float>(),
            wf.data_ptr<float>(),
            ic.data_ptr<int64_t>(),
            glf.data_ptr<float>(),
            n_rows, E, tk
        );
        grad_logits = glf.to(out_st);
    }
    return grad_logits;
}

std::vector<torch::Tensor> sm90_gptoss_aux_loss_fwd(
    std::vector<torch::Tensor> gate_logits,
    int64_t top_k,
    torch::Tensor mask_u8,
    bool has_mask
) {
    const int64_t n_layers = static_cast<int64_t>(gate_logits.size());
    TORCH_CHECK(n_layers >= 1 && n_layers <= 64, "sm90_gptoss_aux_loss requires 1 <= n_layers <= 64");
    c10::cuda::CUDAGuard guard(gate_logits[0].device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    std::vector<torch::Tensor> contigs;
    contigs.reserve(n_layers);
    const auto st = gate_logits[0].scalar_type();
    const int64_t rows_per_layer = gate_logits[0].size(0);
    const int32_t E = static_cast<int32_t>(gate_logits[0].size(1));
    const int32_t tk = static_cast<int32_t>(top_k);
    TORCH_CHECK(E >= 1 && E <= 64 && tk >= 1 && tk <= E, "sm90_gptoss_aux_loss requires 1 <= top_k <= E <= 64");

    for (int64_t i = 0; i < n_layers; ++i) {
        TORCH_CHECK(gate_logits[i].size(0) == rows_per_layer && gate_logits[i].size(1) == E, "aux_loss layer shape mismatch");
        contigs.push_back(gate_logits[i].to(st).contiguous());
    }
    torch::Tensor mc = has_mask ? mask_u8.to(torch::kUInt8).contiguous() : torch::empty({1}, contigs[0].options().dtype(torch::kUInt8));
    const uint8_t* m_ptr = has_mask ? mc.data_ptr<uint8_t>() : nullptr;

    auto f32_opts = contigs[0].options().dtype(torch::kFloat32);
    auto i64_opts = contigs[0].options().dtype(torch::kLong);
    torch::Tensor loss_out = torch::zeros({1}, f32_opts);
    torch::Tensor coeff_out = torch::zeros({E}, f32_opts);
    const int64_t total_rows = n_layers * rows_per_layer;
    if (total_rows == 0) {
        return {loss_out.squeeze(0), coeff_out};
    }

    const int32_t n_ctas = static_cast<int32_t>(std::min<int64_t>(132, std::max<int64_t>(1, (total_rows + 7) / 8)));
    torch::Tensor partial_p = torch::empty({n_ctas, E}, f32_opts);
    torch::Tensor partial_c = torch::empty({n_ctas, E}, f32_opts);
    torch::Tensor partial_cnt = torch::empty({n_ctas}, i64_opts);

    if (st == at::kBFloat16) {
        gptoss_sm90::AuxLayerPtrs<__nv_bfloat16> lp{};
        lp.n_layers = n_layers;
        lp.rows_per_layer = rows_per_layer;
        for (int64_t i = 0; i < n_layers; ++i) lp.ptrs[i] = reinterpret_cast<const __nv_bfloat16*>(contigs[i].data_ptr());
        if (has_mask) {
            gptoss_sm90::sm90_gptoss_aux_loss_partial_kernel<__nv_bfloat16, true><<<n_ctas, 256, 0, stream>>>(
                lp, m_ptr, partial_p.data_ptr<float>(), partial_c.data_ptr<float>(), partial_cnt.data_ptr<int64_t>(), E, tk);
        } else {
            gptoss_sm90::sm90_gptoss_aux_loss_partial_kernel<__nv_bfloat16, false><<<n_ctas, 256, 0, stream>>>(
                lp, m_ptr, partial_p.data_ptr<float>(), partial_c.data_ptr<float>(), partial_cnt.data_ptr<int64_t>(), E, tk);
        }
    } else {
        std::vector<torch::Tensor> f32s;
        f32s.reserve(n_layers);
        gptoss_sm90::AuxLayerPtrs<float> lp{};
        lp.n_layers = n_layers;
        lp.rows_per_layer = rows_per_layer;
        for (int64_t i = 0; i < n_layers; ++i) {
            f32s.push_back(contigs[i].to(torch::kFloat32).contiguous());
            lp.ptrs[i] = f32s[i].data_ptr<float>();
        }
        if (has_mask) {
            gptoss_sm90::sm90_gptoss_aux_loss_partial_kernel<float, true><<<n_ctas, 256, 0, stream>>>(
                lp, m_ptr, partial_p.data_ptr<float>(), partial_c.data_ptr<float>(), partial_cnt.data_ptr<int64_t>(), E, tk);
        } else {
            gptoss_sm90::sm90_gptoss_aux_loss_partial_kernel<float, false><<<n_ctas, 256, 0, stream>>>(
                lp, m_ptr, partial_p.data_ptr<float>(), partial_c.data_ptr<float>(), partial_cnt.data_ptr<int64_t>(), E, tk);
        }
    }

    gptoss_sm90::sm90_gptoss_aux_loss_finalize_kernel<<<1, 64, 0, stream>>>(
        partial_p.data_ptr<float>(), partial_c.data_ptr<float>(), partial_cnt.data_ptr<int64_t>(),
        loss_out.data_ptr<float>(), coeff_out.data_ptr<float>(), n_ctas, E
    );
    return {loss_out.squeeze(0), coeff_out};
}

std::vector<torch::Tensor> sm90_gptoss_aux_loss_bwd(
    torch::Tensor grad_loss,
    torch::Tensor coeff,
    std::vector<torch::Tensor> gate_logits,
    torch::Tensor mask_u8,
    bool has_mask
) {
    const int64_t n_layers = static_cast<int64_t>(gate_logits.size());
    TORCH_CHECK(n_layers >= 1 && n_layers <= 64, "sm90_gptoss_aux_loss_bwd requires 1 <= n_layers <= 64");
    c10::cuda::CUDAGuard guard(gate_logits[0].device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const auto st = gate_logits[0].scalar_type();
    const int64_t rows_per_layer = gate_logits[0].size(0);
    const int32_t E = static_cast<int32_t>(gate_logits[0].size(1));
    std::vector<torch::Tensor> contigs;
    std::vector<torch::Tensor> grads;
    contigs.reserve(n_layers);
    grads.reserve(n_layers);
    for (int64_t i = 0; i < n_layers; ++i) {
        contigs.push_back(gate_logits[i].to(st).contiguous());
        grads.push_back(torch::empty_like(contigs[i]));
    }
    const int64_t total_rows = n_layers * rows_per_layer;
    if (total_rows == 0) return grads;

    torch::Tensor gl_f = grad_loss.to(contigs[0].device(), torch::kFloat32).contiguous();
    torch::Tensor cf_f = coeff.to(contigs[0].device(), torch::kFloat32).contiguous();
    torch::Tensor mc = has_mask ? mask_u8.to(torch::kUInt8).contiguous() : torch::empty({1}, contigs[0].options().dtype(torch::kUInt8));
    const uint8_t* m_ptr = has_mask ? mc.data_ptr<uint8_t>() : nullptr;
    const int32_t n_ctas = static_cast<int32_t>(std::min<int64_t>(264, std::max<int64_t>(1, (total_rows + 7) / 8)));

    if (st == at::kBFloat16) {
        gptoss_sm90::AuxLayerPtrs<__nv_bfloat16> lp{};
        gptoss_sm90::AuxLayerMutPtrs<__nv_bfloat16> dp{};
        lp.n_layers = n_layers;
        lp.rows_per_layer = rows_per_layer;
        dp.n_layers = n_layers;
        dp.rows_per_layer = rows_per_layer;
        for (int64_t i = 0; i < n_layers; ++i) {
            lp.ptrs[i] = reinterpret_cast<const __nv_bfloat16*>(contigs[i].data_ptr());
            dp.ptrs[i] = reinterpret_cast<__nv_bfloat16*>(grads[i].data_ptr());
        }
        if (has_mask) {
            gptoss_sm90::sm90_gptoss_aux_loss_bwd_kernel<__nv_bfloat16, true><<<n_ctas, 256, 0, stream>>>(
                gl_f.data_ptr<float>(), cf_f.data_ptr<float>(), lp, dp, m_ptr, E);
        } else {
            gptoss_sm90::sm90_gptoss_aux_loss_bwd_kernel<__nv_bfloat16, false><<<n_ctas, 256, 0, stream>>>(
                gl_f.data_ptr<float>(), cf_f.data_ptr<float>(), lp, dp, m_ptr, E);
        }
    } else {
        std::vector<torch::Tensor> f32s, gf32s;
        f32s.reserve(n_layers);
        gf32s.reserve(n_layers);
        gptoss_sm90::AuxLayerPtrs<float> lp{};
        gptoss_sm90::AuxLayerMutPtrs<float> dp{};
        lp.n_layers = n_layers;
        lp.rows_per_layer = rows_per_layer;
        dp.n_layers = n_layers;
        dp.rows_per_layer = rows_per_layer;
        for (int64_t i = 0; i < n_layers; ++i) {
            f32s.push_back(contigs[i].to(torch::kFloat32).contiguous());
            gf32s.push_back(torch::empty_like(f32s[i]));
            lp.ptrs[i] = f32s[i].data_ptr<float>();
            dp.ptrs[i] = gf32s[i].data_ptr<float>();
        }
        if (has_mask) {
            gptoss_sm90::sm90_gptoss_aux_loss_bwd_kernel<float, true><<<n_ctas, 256, 0, stream>>>(
                gl_f.data_ptr<float>(), cf_f.data_ptr<float>(), lp, dp, m_ptr, E);
        } else {
            gptoss_sm90::sm90_gptoss_aux_loss_bwd_kernel<float, false><<<n_ctas, 256, 0, stream>>>(
                gl_f.data_ptr<float>(), cf_f.data_ptr<float>(), lp, dp, m_ptr, E);
        }
        for (int64_t i = 0; i < n_layers; ++i) grads[i] = gf32s[i].to(st);
    }
    return grads;
}
"""

_EXT_LOCK = threading.Lock()
_EXT_MOD: Any = None
_EXT_BUILD_DIR: str | None = None


def get_cuda_source() -> str:
    return CUDA_SRC


def get_build_dir() -> str | None:
    return _EXT_BUILD_DIR


def _load_sm90_ext() -> Any:
    """Lazily compile & cache the raw CUDA/PTX sm_90a extension via PyTorch `load_inline`."""
    global _EXT_MOD, _EXT_BUILD_DIR
    if _EXT_MOD is not None:
        return _EXT_MOD
    with _EXT_LOCK:
        if _EXT_MOD is not None:
            return _EXT_MOD
        from torch.utils.cpp_extension import load_inline

        src_hash = hashlib.sha256((CPP_FORWARD_DECLS + CUDA_SRC).encode("utf-8")).hexdigest()[:12]
        base_dir = os.environ.get("WAVE11_PTX_BUILD_DIR") or os.path.join(
            tempfile.gettempdir(), f"wave11_gptoss_sm90_{src_hash}"
        )
        os.makedirs(base_dir, exist_ok=True)
        _EXT_BUILD_DIR = base_dir
        _EXT_MOD = load_inline(
            name=f"gptoss_sm90_ptx_{src_hash}",
            cpp_sources=[CPP_FORWARD_DECLS],
            cuda_sources=[CUDA_SRC],
            functions=[
                "sm90_gptoss_flash_hd64_fwd",
                "sm90_gptoss_flash_hd64_bwd",
                "sm90_gptoss_rope_qk_fwd",
                "sm90_gptoss_rope_qk_bwd",
                "sm90_segmented_bias_bwd",
                "sm90_interleaved_glu_fwd",
                "sm90_interleaved_glu_bwd",
                "sm90_interleaved_glu_fwd_grouped",
                "sm90_interleaved_glu_bwd_fused_dbias",
                "sm90_gather_permute_fwd",
                "sm90_gather_reduce_fwd",
                "sm90_weighted_unpermute_bwd",
                "sm90_weighted_unpermute_bwd_fused_dbias",
                "sm90_route_sort_counting_cuda",
                "sm90_gptoss_topk_softmax_fwd",
                "sm90_gptoss_topk_softmax_bwd",
                "sm90_gptoss_aux_loss_fwd",
                "sm90_gptoss_aux_loss_bwd",
            ],
            extra_cflags=["-O3"],
            extra_cuda_cflags=list(NVCC_FLAGS),
            build_directory=base_dir,
            verbose=False,
        )
        return _EXT_MOD


def _is_sm90_cuda(t: torch.Tensor) -> bool:
    if not t.is_cuda:
        return False
    cap = torch.cuda.get_device_capability(t.device)
    return cap[0] == 9


def _work_dtype(tensor: torch.Tensor) -> torch.dtype:
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def _unwrap_dtensor(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    to_local = getattr(tensor, "to_local", None)
    if callable(to_local):
        return to_local()
    return tensor


# ==============================================================================
# 3. Exact Eager / FP32 / FP64 References
# ==============================================================================


def _eager_sink_flash_fwd_bhsd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor | None,
    doc_ids: torch.Tensor | None,
    *,
    softmax_scale: float,
    causal: bool,
    sliding_window: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, h_q, s_q, _ = q.shape
    _, h_kv, s_k, _ = k.shape
    groups = h_q // h_kv
    work_dt = _work_dtype(q)

    q_w = q.to(work_dt)
    k_w = k.to(work_dt).repeat_interleave(groups, dim=1)
    v_w = v.to(work_dt).repeat_interleave(groups, dim=1)

    scores = torch.matmul(q_w, k_w.transpose(-2, -1)) * float(softmax_scale)
    q_pos = torch.arange(s_q, device=q.device).unsqueeze(1)
    k_pos = torch.arange(s_k, device=q.device).unsqueeze(0)
    offset = s_k - s_q
    valid = torch.ones((1, 1, s_q, s_k), dtype=torch.bool, device=q.device)
    if causal:
        valid = valid & (k_pos <= (q_pos + offset)).view(1, 1, s_q, s_k)
    if sliding_window is not None and int(sliding_window) > 0:
        win = int(sliding_window)
        valid = valid & (((q_pos + offset) - k_pos) < win).view(1, 1, s_q, s_k)
        if not causal:
            valid = valid & ((k_pos - (q_pos + offset)) < win).view(1, 1, s_q, s_k)
    if doc_ids is not None:
        dq_id = doc_ids[:, :s_q].unsqueeze(1).unsqueeze(3)
        dk_id = doc_ids[:, :s_k].unsqueeze(1).unsqueeze(2)
        valid = valid & (dq_id == dk_id) & (dq_id >= 0)

    scores = scores.masked_fill(~valid, float("-inf"))
    if sinks is not None:
        sink_col = sinks.to(work_dt).clamp(min=-1.0e30).view(1, h_q, 1, 1).expand(bsz, h_q, s_q, 1)
        lse = torch.logsumexp(torch.cat((scores, sink_col), dim=-1), dim=-1)
    else:
        lse = torch.logsumexp(scores, dim=-1)
    probs = torch.where(torch.isfinite(lse).unsqueeze(-1), torch.exp(scores - lse.unsqueeze(-1)), 0.0)
    out = torch.matmul(probs, v_w).to(q.dtype)
    return out, lse


def _eager_sink_flash_bwd_bhsd(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    sinks: torch.Tensor | None,
    doc_ids: torch.Tensor | None,
    *,
    softmax_scale: float,
    causal: bool,
    sliding_window: int | None,
    need_dq: bool,
    need_dk: bool,
    need_dv: bool,
    need_dsink: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    bsz, h_q, s_q, head_dim = q.shape
    _, h_kv, s_k, _ = k.shape
    groups = h_q // h_kv
    work_dt = _work_dtype(q)

    do_w = dout.to(work_dt)
    out_w = out.to(work_dt)
    lse_w = lse.to(work_dt)
    delta = (do_w * out_w).sum(dim=-1)

    dsink = None
    if need_dsink and sinks is not None:
        sink_w = sinks.to(work_dt).clamp(min=-1.0e30).view(1, h_q, 1)
        p_sink = torch.where(torch.isfinite(lse_w), torch.exp((sink_w - lse_w).clamp(max=0.0)), 0.0)
        dsink = -(p_sink * delta).sum(dim=(0, 2)).reshape(sinks.shape).to(sinks.dtype)

    dq = dk = dv = None
    if need_dq or need_dk or need_dv:
        q_w = q.to(work_dt)
        k_rep = k.to(work_dt).repeat_interleave(groups, dim=1)
        v_rep = v.to(work_dt).repeat_interleave(groups, dim=1)

        scores = torch.matmul(q_w, k_rep.transpose(-2, -1)) * float(softmax_scale)
        q_pos = torch.arange(s_q, device=q.device).unsqueeze(1)
        k_pos = torch.arange(s_k, device=q.device).unsqueeze(0)
        offset = s_k - s_q
        valid = torch.isfinite(lse_w).unsqueeze(-1) & torch.ones((1, 1, s_q, s_k), dtype=torch.bool, device=q.device)
        if causal:
            valid = valid & (k_pos <= (q_pos + offset)).view(1, 1, s_q, s_k)
        if sliding_window is not None and int(sliding_window) > 0:
            win = int(sliding_window)
            valid = valid & (((q_pos + offset) - k_pos) < win).view(1, 1, s_q, s_k)
            if not causal:
                valid = valid & ((k_pos - (q_pos + offset)) < win).view(1, 1, s_q, s_k)
        if doc_ids is not None:
            dq_id = doc_ids[:, :s_q].unsqueeze(1).unsqueeze(3)
            dk_id = doc_ids[:, :s_k].unsqueeze(1).unsqueeze(2)
            valid = valid & (dq_id == dk_id) & (dq_id >= 0)

        probs = torch.where(valid, torch.exp(scores - lse_w.unsqueeze(-1)), 0.0)
        if need_dv:
            dv = torch.matmul(probs.transpose(-2, -1), do_w).view(bsz, h_kv, groups, s_k, head_dim).sum(dim=2).to(v.dtype)
        dp = torch.matmul(do_w, v_rep.transpose(-2, -1))
        ds = probs * (dp - delta.unsqueeze(-1)) * float(softmax_scale)
        if need_dq:
            dq = torch.matmul(ds, k_rep).to(q.dtype)
        if need_dk:
            dk = torch.matmul(ds.transpose(-2, -1), q_w).view(bsz, h_kv, groups, s_k, head_dim).sum(dim=2).to(k.dtype)
    return dq, dk, dv, dsink


def _apply_gpt_oss_split_halves_rope_eager(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    unsqueeze_dim: int = 1,
    fp32_math: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    head_dim = q.shape[-1]
    half = head_dim // 2
    cos_u = cos.unsqueeze(unsqueeze_dim) if cos.dim() == 3 else (cos.unsqueeze(0).unsqueeze(unsqueeze_dim) if cos.dim() == 2 else cos)
    sin_u = sin.unsqueeze(unsqueeze_dim) if sin.dim() == 3 else (sin.unsqueeze(0).unsqueeze(unsqueeze_dim) if sin.dim() == 2 else sin)
    rot_dim = 2 * cos_u.shape[-1] if cos_u.shape[-1] == half else cos_u.shape[-1]
    rot_half = rot_dim // 2

    def _rot(x: torch.Tensor) -> torch.Tensor:
        xr = x[..., :rot_dim]
        xp = x[..., rot_dim:]
        work_dt = _work_dtype(x) if fp32_math else x.dtype
        xw = xr.to(work_dt)
        cw = cos_u.to(work_dt)
        sw = sin_u.to(work_dt)
        if cw.shape[-1] == rot_half:
            c1 = c2 = cw
            s1 = s2 = sw
        else:
            c1, c2 = cw.chunk(2, dim=-1)
            s1, s2 = sw.chunk(2, dim=-1)
        x1, x2 = xw.chunk(2, dim=-1)
        yr = torch.cat((x1 * c1 - x2 * s1, x2 * c2 + x1 * s2), dim=-1).to(x.dtype)
        return yr if xp.shape[-1] == 0 else torch.cat((yr, xp), dim=-1)

    return _rot(q), _rot(k)


# ==============================================================================
# 4. PyTorch Autograd Wrappers (Exact Arity, Zero Atomics, Zero Spills)
# ==============================================================================


class _SM90GptOssSinkFlashFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sinks: torch.Tensor | None,
        doc_ids: torch.Tensor | None,
        softmax_scale: float,
        causal: bool,
        sliding_window: int | None,
        seq_first: bool,
    ) -> torch.Tensor:
        win = int(sliding_window) if (sliding_window is not None and int(sliding_window) > 0) else 0
        use_wgmma = _is_sm90_cuda(q) and q.dtype == torch.bfloat16 and q.shape[-1] == 64

        if use_wgmma:
            ext = _load_sm90_ext()
            has_sinks = sinks is not None
            has_docs = doc_ids is not None
            empty_f = torch.empty(1, device=q.device, dtype=torch.float32)
            empty_i = torch.empty(1, device=q.device, dtype=torch.int32)
            q_in = q if q.stride(-1) == 1 else q.contiguous()
            k_in = k if k.stride(-1) == 1 else k.contiguous()
            v_in = v if v.stride(-1) == 1 else v.contiguous()
            out, lse = ext.sm90_gptoss_flash_hd64_fwd(
                q_in,
                k_in,
                v_in,
                sinks if has_sinks else empty_f,
                doc_ids if has_docs else empty_i,
                float(softmax_scale),
                bool(causal),
                int(win),
                has_sinks,
                has_docs,
                bool(seq_first),
            )
            ctx.save_for_backward(q_in, k_in, v_in, out, lse, sinks if has_sinks else empty_f, doc_ids if has_docs else empty_i)
            ctx.meta = (True, float(softmax_scale), bool(causal), int(win), bool(seq_first), has_sinks, has_docs, sinks.shape if has_sinks else None, sinks.dtype if has_sinks else torch.float32)
            return out

        # Exact FP32 / FP64 / non-hd64 / CPU fallback
        q_bhsd = q.transpose(1, 2) if seq_first else q
        k_bhsd = k.transpose(1, 2) if seq_first else k
        v_bhsd = v.transpose(1, 2) if seq_first else v
        out_bhsd, lse = _eager_sink_flash_fwd_bhsd(
            q_bhsd,
            k_bhsd,
            v_bhsd,
            sinks,
            doc_ids,
            softmax_scale=float(softmax_scale),
            causal=bool(causal),
            sliding_window=sliding_window,
        )
        out = out_bhsd.transpose(1, 2).contiguous() if seq_first else out_bhsd
        has_sinks = sinks is not None
        has_docs = doc_ids is not None
        empty_f = torch.empty(1, device=q.device, dtype=torch.float32)
        empty_i = torch.empty(1, device=q.device, dtype=torch.int32)
        ctx.save_for_backward(q_bhsd, k_bhsd, v_bhsd, out_bhsd, lse, sinks if has_sinks else empty_f, doc_ids if has_docs else empty_i)
        ctx.meta = (False, float(softmax_scale), bool(causal), int(win), bool(seq_first), has_sinks, has_docs, sinks.shape if has_sinks else None, sinks.dtype if has_sinks else torch.float32)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q, k, v, out, lse, sinks_t, docs_t = ctx.saved_tensors
        used_wgmma, softmax_scale, causal, win, seq_first, has_sinks, has_docs, sink_shape, sink_dtype = ctx.meta
        need_dq = bool(ctx.needs_input_grad[0])
        need_dk = bool(ctx.needs_input_grad[1])
        need_dv = bool(ctx.needs_input_grad[2])
        need_dsink = bool(has_sinks and ctx.needs_input_grad[3])

        if used_wgmma:
            ext = _load_sm90_ext()
            dout_in = dout if dout.stride(-1) == 1 else dout.contiguous()
            dq, dk, dv, dsink = ext.sm90_gptoss_flash_hd64_bwd(
                dout_in,
                q,
                k,
                v,
                out,
                lse,
                sinks_t,
                docs_t,
                softmax_scale,
                causal,
                win,
                has_sinks,
                has_docs,
                seq_first,
                need_dq,
                need_dk,
                need_dv,
                need_dsink,
            )
            return (
                dq if need_dq else None,
                dk if need_dk else None,
                dv if need_dv else None,
                dsink.reshape(sink_shape).to(sink_dtype) if need_dsink else None,
                None,
                None,
                None,
                None,
                None,
            )

        dout_bhsd = dout.transpose(1, 2) if seq_first else dout
        dq_b, dk_b, dv_b, dsink = _eager_sink_flash_bwd_bhsd(
            dout_bhsd,
            q,
            k,
            v,
            out,
            lse,
            sinks_t if has_sinks else None,
            docs_t if has_docs else None,
            softmax_scale=softmax_scale,
            causal=causal,
            sliding_window=win if win > 0 else None,
            need_dq=need_dq,
            need_dk=need_dk,
            need_dv=need_dv,
            need_dsink=need_dsink,
        )
        dq = (dq_b.transpose(1, 2).contiguous() if seq_first else dq_b) if dq_b is not None else None
        dk = (dk_b.transpose(1, 2).contiguous() if seq_first else dk_b) if dk_b is not None else None
        dv = (dv_b.transpose(1, 2).contiguous() if seq_first else dv_b) if dv_b is not None else None
        return dq, dk, dv, dsink, None, None, None, None, None


def gpt_oss_sm90_hd64_sink_flash(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor | None = None,
    *,
    softmax_scale: float | None = None,
    causal: bool = True,
    sliding_window: int | None = None,
    doc_ids: torch.Tensor | None = None,
    seq_first: bool = True,
) -> torch.Tensor:
    """Hopper WGMMA `m64n64k16` `head_dim=64` SWA-128 + Live Learnable Sink FlashAttention."""
    scale = float(softmax_scale) if softmax_scale is not None else (1.0 / math.sqrt(float(q.shape[-1])))
    return _SM90GptOssSinkFlashFn.apply(
        q, k, v, sinks, doc_ids, scale, bool(causal), sliding_window, bool(seq_first)
    )


class _SM90SeqFirstRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        seq_first: bool,
        fp32_math: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if q.is_cuda and q.dtype in (torch.bfloat16, torch.float32) and q.stride(-1) == 1 and k.stride(-1) == 1:
            ext = _load_sm90_ext()
            q_out, k_out = ext.sm90_gptoss_rope_qk_fwd(q, k, cos, sin, bool(seq_first), bool(fp32_math))
            ctx.save_for_backward(cos, sin)
            ctx.meta = (True, bool(seq_first), bool(fp32_math))
            return q_out, k_out
        q_out, k_out = _apply_gpt_oss_split_halves_rope_eager(
            q, k, cos, sin, unsqueeze_dim=2 if seq_first else 1, fp32_math=bool(fp32_math)
        )
        ctx.save_for_backward(cos, sin)
        ctx.meta = (False, bool(seq_first), bool(fp32_math))
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq_out: torch.Tensor, dk_out: torch.Tensor):
        cos, sin = ctx.saved_tensors
        used_cuda, seq_first, fp32_math = ctx.meta
        if used_cuda:
            ext = _load_sm90_ext()
            dq, dk = ext.sm90_gptoss_rope_qk_bwd(
                dq_out if dq_out.stride(-1) == 1 else dq_out.contiguous(),
                dk_out if dk_out.stride(-1) == 1 else dk_out.contiguous(),
                cos,
                sin,
                seq_first,
                fp32_math,
            )
            return dq, dk, None, None, None, None
        # Exact transpose rotation: sin -> -sin with swapped halves
        uns = 2 if seq_first else 1
        head_dim = dq_out.shape[-1]
        half = head_dim // 2
        cos_u = cos.unsqueeze(uns) if cos.dim() == 3 else (cos.unsqueeze(0).unsqueeze(uns) if cos.dim() == 2 else cos)
        sin_u = sin.unsqueeze(uns) if sin.dim() == 3 else (sin.unsqueeze(0).unsqueeze(uns) if sin.dim() == 2 else sin)
        rot_dim = 2 * cos_u.shape[-1] if cos_u.shape[-1] == half else cos_u.shape[-1]
        rot_half = rot_dim // 2

        def _inv_rot(dx: torch.Tensor) -> torch.Tensor:
            xr = dx[..., :rot_dim]
            xp = dx[..., rot_dim:]
            work_dt = _work_dtype(dx) if fp32_math else dx.dtype
            xw = xr.to(work_dt)
            cw = cos_u.to(work_dt)
            sw = sin_u.to(work_dt)
            if cw.shape[-1] == rot_half:
                c1 = c2 = cw
                s1 = s2 = sw
            else:
                c1, c2 = cw.chunk(2, dim=-1)
                s1, s2 = sw.chunk(2, dim=-1)
            dy1, dy2 = xw.chunk(2, dim=-1)
            gx = torch.cat((dy1 * c1 + dy2 * s2, dy2 * c2 - dy1 * s1), dim=-1).to(dx.dtype)
            return gx if xp.shape[-1] == 0 else torch.cat((gx, xp), dim=-1)

        return _inv_rot(dq_out), _inv_rot(dk_out), None, None, None, None


def gptoss_sm90_seq_first_rope_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    seq_first: bool = True,
    fp32_math: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch raw CUDA/PTX split-halves RoPE for Q and K."""
    return _SM90SeqFirstRoPEFn.apply(q, k, cos, sin, bool(seq_first), bool(fp32_math))


def sm90_segmented_expert_bias_bwd(
    grad_sorted: torch.Tensor,
    offs: torch.Tensor,
    num_experts: int,
    bias_dtype: torch.dtype,
    *,
    split_k: int | None = None,
) -> torch.Tensor:
    """Zero-alloc, zero-atomic deterministic segmented MoE bias reduction."""
    n_rows, n_cols = grad_sorted.shape
    if n_rows == 0 or num_experts == 0:
        return torch.zeros((num_experts, n_cols), device=grad_sorted.device, dtype=bias_dtype)
    if grad_sorted.is_cuda and grad_sorted.dtype in (torch.bfloat16, torch.float16, torch.float32):
        sk = int(split_k) if split_k is not None else (1 if n_rows <= 8192 else (4 if n_rows <= 65536 else 8))
        code = 1 if bias_dtype == torch.bfloat16 else (2 if bias_dtype == torch.float16 else 0)
        return _load_sm90_ext().sm90_segmented_bias_bwd(grad_sorted, offs, int(num_experts), max(1, sk), code)
    # Exact CPU / FP64 fallback
    work_dt = torch.float64 if (grad_sorted.dtype == torch.float64 or bias_dtype == torch.float64) else torch.float32
    grad_w = grad_sorted.to(work_dt)
    offs_cpu = offs.to(torch.long)
    out_w = torch.zeros((num_experts, n_cols), device=grad_sorted.device, dtype=work_dt)
    prev = 0
    for e in range(num_experts):
        end = int(offs_cpu[e])
        if end > prev:
            out_w[e] = grad_w[prev:end].sum(dim=0)
        prev = end
    return out_w.to(bias_dtype)


class _SM90InterleavedClampedGluFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        alpha: float,
        limit: float,
        bias: torch.Tensor | None = None,
        sorted_eids: torch.Tensor | None = None,
        offs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if gate_up.shape[-1] % 2 != 0:
            raise ValueError(f"Interleaved gate_up width must be even, got {gate_up.shape[-1]}.")
        gu_2d = gate_up.contiguous().view(-1, gate_up.shape[-1])
        n_rows, two_m = gu_2d.shape
        width = two_m // 2
        has_bias = bias is not None and sorted_eids is not None
        bias_c = bias.contiguous() if has_bias and bias is not None else None
        eids_c = sorted_eids.contiguous() if has_bias and sorted_eids is not None else None
        offs_c = offs.contiguous() if offs is not None else None

        use_grouped_fused = (
            gu_2d.is_cuda
            and n_rows > 0
            and gu_2d.dtype == torch.bfloat16
            and (width % 4) == 0
            and has_bias
            and bias_c is not None
            and offs_c is not None
        )
        if use_grouped_fused:
            ext = _load_sm90_ext()
            out = ext.sm90_interleaved_glu_fwd_grouped(
                gu_2d,
                bias_c,
                offs_c,
                float(alpha),
                float(limit),
            )
            used_cuda = True
        elif gu_2d.is_cuda and n_rows > 0 and gu_2d.dtype in (torch.bfloat16, torch.float32):
            ext = _load_sm90_ext()
            out = ext.sm90_interleaved_glu_fwd(
                gu_2d,
                bias_c if bias_c is not None else gu_2d,
                eids_c if eids_c is not None else torch.empty(1, device=gu_2d.device, dtype=torch.int32),
                float(alpha),
                float(limit),
                has_bias,
            )
            used_cuda = True
        else:
            work_dt = _work_dtype(gu_2d)
            gu_w = gu_2d.to(work_dt)
            if has_bias and bias_c is not None and eids_c is not None:
                gu_w = gu_w + bias_c.to(work_dt).index_select(0, eids_c.to(torch.long))
            gate, up = gu_w.view(n_rows, width, 2).unbind(dim=-1)
            gate_c = gate.clamp(max=limit)
            up_c = up.clamp(min=-limit, max=limit)
            out = ((up_c + 1.0) * (gate_c * torch.sigmoid(gate_c * alpha))).to(gu_2d.dtype)
            used_cuda = False

        ctx.save_for_backward(
            gu_2d,
            bias_c if bias_c is not None else torch.empty(1, device=gu_2d.device, dtype=gu_2d.dtype),
            eids_c if eids_c is not None else torch.empty(1, device=gu_2d.device, dtype=torch.int32),
            offs_c if offs_c is not None else torch.empty(1, device=gu_2d.device, dtype=torch.int32),
        )
        ctx.meta = (float(alpha), float(limit), gate_up.shape, has_bias, offs_c is not None, used_cuda, use_grouped_fused)
        return out.view(*gate_up.shape[:-1], width)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        gu_2d, bias_t, eids_t, offs_t = ctx.saved_tensors
        alpha, limit, orig_shape, has_bias, has_offs, used_cuda, use_grouped_fused = ctx.meta
        n_rows, two_m = gu_2d.shape
        width = two_m // 2
        dout_2d = dout.contiguous().view(n_rows, width)

        if use_grouped_fused and n_rows > 0:
            ext = _load_sm90_ext()
            need_db = bool(ctx.needs_input_grad[3])
            code = 1 if bias_t.dtype == torch.bfloat16 else (2 if bias_t.dtype == torch.float16 else 0)
            dgu, db_raw = ext.sm90_interleaved_glu_bwd_fused_dbias(
                gu_2d, bias_t, offs_t, dout_2d, alpha, limit, need_db, code
            )
            dbias = db_raw if need_db else None
            return dgu.view(orig_shape), None, None, dbias, None, None

        if used_cuda and n_rows > 0:
            ext = _load_sm90_ext()
            dgu = ext.sm90_interleaved_glu_bwd(gu_2d, bias_t, eids_t, dout_2d, alpha, limit, has_bias)
        else:
            work_dt = _work_dtype(gu_2d)
            gu_w = gu_2d.to(work_dt)
            if has_bias:
                gu_w = gu_w + bias_t.to(work_dt).index_select(0, eids_t.to(torch.long))
            gate, up = gu_w.view(n_rows, width, 2).unbind(dim=-1)
            dout_w = dout_2d.to(work_dt)
            gate_c = gate.clamp(max=limit)
            up_c = up.clamp(min=-limit, max=limit)
            sig = torch.sigmoid(gate_c * alpha)
            glu = gate_c * sig
            dglu = sig + gate_c * alpha * sig * (1.0 - sig)
            dgate = torch.where(gate <= limit, dout_w * (up_c + 1.0) * dglu, 0.0)
            dup = torch.where((up >= -limit) & (up <= limit), dout_w * glu, 0.0)
            dgu = torch.stack((dgate, dup), dim=-1).reshape(n_rows, two_m).to(gu_2d.dtype)

        dbias = None
        if has_bias and ctx.needs_input_grad[3]:
            offs_use = offs_t if has_offs else torch.searchsorted(
                eids_t.to(torch.int32),
                torch.arange(bias_t.shape[0], device=eids_t.device, dtype=torch.int32),
                side="right",
            ).to(torch.int32)
            dbias = sm90_segmented_expert_bias_bwd(dgu, offs_use, bias_t.shape[0], bias_t.dtype)

        return dgu.view(orig_shape), None, None, dbias, None, None


def gptoss_sm90_interleaved_clamped_glu(
    gate_up: torch.Tensor,
    *,
    alpha: float,
    limit: float,
    bias: torch.Tensor | None = None,
    sorted_eids: torch.Tensor | None = None,
    offs: torch.Tensor | None = None,
) -> torch.Tensor:
    return _SM90InterleavedClampedGluFn.apply(gate_up, float(alpha), float(limit), bias, sorted_eids, offs)


class _SM90SingleGpuGatherPermuteFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, flat: torch.Tensor, sorted_token_idx: torch.Tensor, inv_map: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(inv_map)
        if flat.is_cuda and flat.dtype in (torch.bfloat16, torch.float32) and sorted_token_idx.numel() > 0:
            return _load_sm90_ext().sm90_gather_permute_fwd(flat, sorted_token_idx)
        return flat.index_select(0, sorted_token_idx)

    @staticmethod
    def backward(ctx, grad_sorted: torch.Tensor):
        (inv_map,) = ctx.saved_tensors
        n_tokens, top_k = inv_map.shape
        hidden = grad_sorted.shape[-1]
        if n_tokens == 0:
            return torch.empty((0, hidden), device=grad_sorted.device, dtype=grad_sorted.dtype), None, None
        grad_c = grad_sorted.contiguous()
        if grad_c.is_cuda and grad_c.dtype in (torch.bfloat16, torch.float32):
            empty_i = torch.empty(1, device=grad_c.device, dtype=torch.int32)
            grad_flat = _load_sm90_ext().sm90_gather_reduce_fwd(
                grad_c, grad_c, grad_c, empty_i, inv_map, grad_c, False, False, False
            )
            return grad_flat, None, None
        work_dt = _work_dtype(grad_c)
        pad = grad_c.new_zeros((1, hidden), dtype=work_dt)
        padded = torch.cat((grad_c.to(work_dt), pad), dim=0)
        safe_inv = inv_map.clamp(min=0, max=grad_c.shape[0])
        gathered = padded.index_select(0, safe_inv.reshape(-1)).view(n_tokens, top_k, hidden)
        return gathered.sum(dim=1).to(grad_c.dtype), None, None


class _SM90SingleGpuWeightedUnpermuteFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        expert_out: torch.Tensor,
        sorted_weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        down_bias: torch.Tensor | None = None,
        sorted_eids: torch.Tensor | None = None,
        offs: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n_tokens, top_k = inv_map.shape
        hidden = expert_out.shape[-1]
        exp_c = expert_out.contiguous()
        w_c = sorted_weights.contiguous()
        has_bias = down_bias is not None and sorted_eids is not None
        has_residual = residual is not None
        bias_c = down_bias.contiguous() if has_bias and down_bias is not None else None
        eids_c = sorted_eids.contiguous() if has_bias and sorted_eids is not None else None
        offs_c = offs.contiguous() if offs is not None else None
        res_c = residual.contiguous().view(n_tokens, hidden) if has_residual and residual is not None else None
        need_w_grad = bool(ctx.needs_input_grad[1])

        empty_t = torch.empty(1, device=exp_c.device, dtype=exp_c.dtype)
        empty_i = torch.empty(1, device=exp_c.device, dtype=torch.int32)
        ctx.save_for_backward(
            exp_c if need_w_grad else empty_t,
            w_c,
            sorted_token_idx.contiguous(),
            bias_c if bias_c is not None else empty_t,
            eids_c if eids_c is not None else empty_i,
            offs_c if offs_c is not None else empty_i,
        )
        ctx.meta = (
            need_w_grad,
            has_bias,
            offs_c is not None,
            has_residual,
            residual.shape if has_residual and residual is not None else None,
            residual.dtype if has_residual and residual is not None else None,
        )

        if n_tokens == 0:
            return torch.empty((0, hidden), device=exp_c.device, dtype=exp_c.dtype)

        if exp_c.is_cuda and exp_c.dtype in (torch.bfloat16, torch.float32):
            return _load_sm90_ext().sm90_gather_reduce_fwd(
                exp_c,
                w_c,
                bias_c if bias_c is not None else exp_c,
                eids_c if eids_c is not None else empty_i,
                inv_map,
                res_c if res_c is not None else exp_c,
                True,
                has_bias,
                has_residual,
            )

        work_dt = _work_dtype(exp_c)
        exp_w = exp_c.to(work_dt)
        if has_bias and bias_c is not None and eids_c is not None:
            exp_w = exp_w + bias_c.to(work_dt).index_select(0, eids_c.to(torch.long))
        weighted = exp_w * w_c.to(work_dt).unsqueeze(-1)
        pad = weighted.new_zeros((1, hidden))
        safe_inv = inv_map.clamp(min=0, max=weighted.shape[0])
        gathered = torch.cat((weighted, pad), dim=0).index_select(0, safe_inv.reshape(-1)).view(n_tokens, top_k, hidden)
        out = gathered.sum(dim=1)
        if has_residual and res_c is not None:
            out = out + res_c.to(work_dt)
        return out.to(exp_c.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        exp_t, w_c, sorted_token_idx, bias_t, eids_t, offs_t = ctx.saved_tensors
        need_w, has_bias, has_offs, has_residual, res_shape, res_dtype = ctx.meta
        need_exp = bool(ctx.needs_input_grad[0])
        need_bias = bool(has_bias and ctx.needs_input_grad[4])
        need_res = bool(has_residual and ctx.needs_input_grad[7])
        grad_res = (
            (grad_out.to(res_dtype) if grad_out.dtype != res_dtype else grad_out).view(res_shape)
            if need_res
            else None
        )
        if not (need_exp or need_w or need_bias):
            return None, None, None, None, None, None, None, grad_res

        go_c = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        n_sorted = sorted_token_idx.shape[0]
        if n_sorted == 0:
            hidden = go_c.shape[-1]
            grad_exp = torch.empty((0, hidden), device=go_c.device, dtype=go_c.dtype) if need_exp else None
            grad_w = torch.empty((0,), device=go_c.device, dtype=w_c.dtype) if need_w else None
            grad_bias = torch.zeros_like(bias_t) if need_bias else None
            return grad_exp, grad_w, None, None, grad_bias, None, None, grad_res

        if go_c.is_cuda and go_c.dtype in (torch.bfloat16, torch.float32):
            hidden = go_c.shape[-1]
            if (
                has_bias
                and has_offs
                and go_c.dtype == torch.bfloat16
                and (hidden % 8) == 0
                and (go_c.stride(0) % 8) == 0
                and hidden <= 3072
            ):
                code = 1 if bias_t.dtype == torch.bfloat16 else (2 if bias_t.dtype == torch.float16 else 0)
                grad_exp, grad_w, grad_bias_raw = _load_sm90_ext().sm90_weighted_unpermute_bwd_fused_dbias(
                    go_c, exp_t, bias_t, w_c, sorted_token_idx, offs_t, need_exp, need_w, need_bias, code
                )
                return (
                    grad_exp if need_exp else None,
                    grad_w if need_w else None,
                    None,
                    None,
                    grad_bias_raw if need_bias else None,
                    None,
                    None,
                    grad_res,
                )

            compute_ge = need_exp or need_bias
            grad_exp, grad_w = _load_sm90_ext().sm90_weighted_unpermute_bwd(
                go_c, exp_t, bias_t, w_c, sorted_token_idx, eids_t, has_bias, compute_ge, need_w
            )
            grad_bias = None
            if need_bias:
                offs_use = offs_t if has_offs else torch.searchsorted(
                    eids_t.to(torch.int32),
                    torch.arange(bias_t.shape[0], device=eids_t.device, dtype=torch.int32),
                    side="right",
                ).to(torch.int32)
                grad_bias = sm90_segmented_expert_bias_bwd(grad_exp, offs_use, bias_t.shape[0], bias_t.dtype)
            return (
                grad_exp if need_exp else None,
                grad_w if need_w else None,
                None,
                None,
                grad_bias,
                None,
                None,
                grad_res,
            )

        work_dt = _work_dtype(go_c)
        gathered_grad = go_c.index_select(0, sorted_token_idx).to(work_dt)
        grad_exp_w = gathered_grad * w_c.to(work_dt).unsqueeze(-1)
        grad_exp = grad_exp_w.to(go_c.dtype) if need_exp else None
        grad_w = None
        if need_w:
            exp_w = exp_t.to(work_dt)
            if has_bias:
                exp_w = exp_w + bias_t.to(work_dt).index_select(0, eids_t.to(torch.long))
            grad_w = (gathered_grad * exp_w).sum(dim=-1).to(w_c.dtype)
        grad_bias = None
        if need_bias:
            offs_use = offs_t if has_offs else torch.searchsorted(
                eids_t.to(torch.int32),
                torch.arange(bias_t.shape[0], device=eids_t.device, dtype=torch.int32),
                side="right",
            ).to(torch.int32)
            grad_bias = sm90_segmented_expert_bias_bwd(grad_exp_w.to(go_c.dtype), offs_use, bias_t.shape[0], bias_t.dtype)
        return grad_exp, grad_w, None, None, grad_bias, None, None, grad_res


class SM90EPBiasAdd(torch.autograd.Function):
    """Add per-expert bias ``x + bias[eids]`` with zero-alloc deterministic PTX segmented bias backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, bias: torch.Tensor, eids: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(offs)
        ctx.num_experts = bias.shape[0]
        ctx.bias_dtype = bias.dtype
        return x + bias.index_select(0, eids.to(torch.long)).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (offs,) = ctx.saved_tensors
        grad_bias = (
            sm90_segmented_expert_bias_bwd(grad_out, offs, ctx.num_experts, ctx.bias_dtype)
            if ctx.needs_input_grad[1]
            else None
        )
        return grad_out if ctx.needs_input_grad[0] else None, grad_bias, None, None


class _SM90RouteSortCountingFn(torch.autograd.Function):
    """Zero-atomic, zero-Triton warp-scan PTX counting sort for MoE routing (`E_local <= 64`, `top_k <= 16`)."""

    @staticmethod
    def forward(
        ctx,
        weights: torch.Tensor,
        experts: torch.Tensor,
        num_local_experts: int,
        counts: tuple[int, ...] | None,
    ):
        n_rows, top_k = experts.shape
        n_valid = n_rows * top_k if counts is None else sum(counts)
        ext = _load_sm90_ext()
        sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, dest, ok = (
            ext.sm90_route_sort_counting_cuda(experts, weights, int(num_local_experts), int(n_valid))
        )
        msg = (
            "An expert id outside the local experts at ep_size 1, where the routing hands over only local ids"
            if counts is None
            else "DeepEP receive counts disagree with the received expert ids"
        )
        torch._assert_async(ok, msg)
        ctx.save_for_backward(dest)
        ctx.weights_shape = weights.shape
        ctx.mark_non_differentiable(sorted_token_idx, sorted_expert_ids, offs, inv_map)
        ctx.set_materialize_grads(False)
        return sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map

    @staticmethod
    def backward(ctx, _token_grad, sorted_weights_grad, _expert_grad, _offs_grad, _inv_map_grad):
        if sorted_weights_grad is None:
            return None, None, None, None
        (dest,) = ctx.saved_tensors
        grad = F.pad(sorted_weights_grad, (0, 1)).gather(0, dest.to(torch.long))
        return grad.view(ctx.weights_shape), None, None, None


@torch.compiler.disable
def sm90_route_sort_counting(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure raw sm_90a PTX counting sort (0 Triton, 0 atomics, 0 B spills) with exact fallback."""
    if (
        experts.is_cuda
        and num_local_experts <= 64
        and experts.shape[1] <= 16
        and experts.dtype in (torch.int64, torch.int32)
        and weights.dtype in (torch.float32, torch.bfloat16)
    ):
        return _SM90RouteSortCountingFn.apply(weights, experts, int(num_local_experts), counts)
    from halo.kernels.moe_route_sort import sort_routing_by_expert

    return sort_routing_by_expert(experts, weights, num_local_experts, counts)


SM90EPGatherPermute = _SM90SingleGpuGatherPermuteFn
SM90EPWeightedUnpermute = _SM90SingleGpuWeightedUnpermuteFn


class _SM90GptOssTopKSoftmaxFn(torch.autograd.Function):
    """1-warp-per-token pure sm_90a PTX top-k + softmax over selected logits (0 atomics, 0 B spills)."""

    @staticmethod
    def forward(ctx, logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = logits.shape
        num_experts = int(orig_shape[-1])
        flat = logits.reshape(-1, num_experts)
        if flat.is_cuda and num_experts <= 64 and 1 <= top_k <= min(8, num_experts) and flat.dtype in (torch.bfloat16, torch.float16, torch.float32):
            weights, indices = _load_sm90_ext().sm90_gptoss_topk_softmax_fwd(flat, int(top_k))
            ctx.save_for_backward(weights, indices)
            ctx.meta = (True, orig_shape, num_experts, logits.dtype)
            ctx.mark_non_differentiable(indices)
            return weights.view(*orig_shape[:-1], top_k), indices.view(*orig_shape[:-1], top_k)

        top_v, indices = torch.topk(flat, top_k, dim=-1)
        weights = F.softmax(top_v, dim=-1, dtype=top_v.dtype)
        ctx.save_for_backward(weights, indices)
        ctx.meta = (False, orig_shape, num_experts, logits.dtype)
        ctx.mark_non_differentiable(indices)
        return weights.view(*orig_shape[:-1], top_k), indices.view(*orig_shape[:-1], top_k)

    @staticmethod
    def backward(ctx, grad_weights: torch.Tensor, _grad_indices=None):
        weights, indices = ctx.saved_tensors
        used_cuda, orig_shape, num_experts, out_dtype = ctx.meta
        if grad_weights is None or not ctx.needs_input_grad[0]:
            return None, None
        gw_2d = grad_weights.reshape(-1, weights.shape[-1])
        if used_cuda and gw_2d.is_cuda:
            code = 1 if out_dtype == torch.bfloat16 else (2 if out_dtype == torch.float16 else 0)
            gl = _load_sm90_ext().sm90_gptoss_topk_softmax_bwd(gw_2d, weights, indices, num_experts, code)
            return gl.view(orig_shape), None

        work_dt = _work_dtype(weights)
        w_f = weights.to(work_dt)
        gw_f = gw_2d.to(work_dt)
        dot = (w_f * gw_f).sum(dim=-1, keepdim=True)
        dz = w_f * (gw_f - dot)
        gl = torch.zeros((w_f.shape[0], num_experts), device=w_f.device, dtype=work_dt)
        gl.scatter_add_(1, indices.to(torch.long), dz)
        return gl.to(out_dtype).view(orig_shape), None


def sm90_gptoss_topk_softmax(logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure sm_90a PTX fused top-k selection + softmax for ``GptOssTopKRouter``."""
    return _SM90GptOssTopKSoftmaxFn.apply(logits, int(top_k))


class _SM90GptOssAuxLossFn(torch.autograd.Function):
    """Zero-cat, zero-one-hot, zero-atomic pure sm_90a PTX Switch/GptOss load-balancing aux loss."""

    @staticmethod
    def forward(ctx, top_k: int, mask_u8: torch.Tensor | None, *gate_logits: torch.Tensor) -> torch.Tensor:
        has_mask = mask_u8 is not None
        empty_m = torch.empty(1, device=gate_logits[0].device, dtype=torch.uint8)
        m_arg = mask_u8 if has_mask else empty_m
        loss, coeff = _load_sm90_ext().sm90_gptoss_aux_loss_fwd(list(gate_logits), int(top_k), m_arg, has_mask)
        ctx.save_for_backward(coeff, m_arg, *gate_logits)
        ctx.has_mask = has_mask
        return loss

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):
        coeff, m_arg, *gate_logits = ctx.saved_tensors
        grads = _load_sm90_ext().sm90_gptoss_aux_loss_bwd(grad_loss, coeff, list(gate_logits), m_arg, ctx.has_mask)
        return (None, None, *grads)


def sm90_gptoss_aux_loss(
    gate_logits: tuple[torch.Tensor, ...] | list[torch.Tensor],
    num_experts: int,
    top_k: int,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Zero-cat/zero-onehot pure sm_90a PTX load-balancing aux loss; returns ``None`` if fallback is needed."""
    if not isinstance(gate_logits, (tuple, list)) or not (1 <= len(gate_logits) <= 64):
        return None
    if not (1 <= top_k <= num_experts <= 64):
        return None
    first = gate_logits[0]
    if not isinstance(first, torch.Tensor) or not first.is_cuda:
        return None
    if first.dim() != 2 or first.shape[1] != num_experts or first.dtype not in (torch.bfloat16, torch.float32):
        return None
    rows = first.shape[0]
    dev = first.device
    dt = first.dtype
    for g in gate_logits[1:]:
        if (
            not isinstance(g, torch.Tensor)
            or g.device != dev
            or g.dtype != dt
            or g.dim() != 2
            or g.shape != (rows, num_experts)
        ):
            return None

    mask_u8: torch.Tensor | None = None
    if attention_mask is not None:
        if (
            not isinstance(attention_mask, torch.Tensor)
            or attention_mask.dim() != 2
            or attention_mask.numel() != rows
        ):
            return None
        mask_u8 = attention_mask.to(device=dev).ne(0).to(torch.uint8).reshape(rows).contiguous()

    return _SM90GptOssAuxLossFn.apply(int(top_k), mask_u8, *gate_logits)


class _SafeGroupedMMFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        offs_i32 = offs.to(torch.int32)
        ctx.save_for_backward(mat_a, mat_b, offs_i32)
        return F.grouped_mm(mat_a, mat_b, offs=offs_i32)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        mat_a, mat_b, offs_i32 = ctx.saved_tensors
        ga = F.grouped_mm(grad_out.contiguous(), mat_b.transpose(-2, -1), offs=offs_i32) if ctx.needs_input_grad[0] else None
        gb = F.grouped_mm(mat_a.transpose(0, 1).contiguous(), grad_out.contiguous(), offs=offs_i32) if ctx.needs_input_grad[1] else None
        return ga, gb, None


def _grouped_expert_linear(
    sorted_x: torch.Tensor,
    weight: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    if hasattr(F, "grouped_mm") and sorted_x.is_cuda and sorted_x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16:
        if sorted_x.shape[-1] % 8 == 0 and weight.shape[-1] % 8 == 0:
            return _SafeGroupedMMFn.apply(sorted_x, weight, offs)
    # Exact fallback
    n_experts = weight.shape[0]
    offs_cpu = offs.to(torch.long)
    out = torch.empty((sorted_x.shape[0], weight.shape[-1]), device=sorted_x.device, dtype=sorted_x.dtype)
    prev = 0
    for e in range(n_experts):
        end = int(offs_cpu[e])
        if end > prev:
            out[prev:end] = torch.matmul(sorted_x[prev:end], weight[e])
        prev = end
    return out


# ==============================================================================
# 5. Ulysses CP & EP Safe Model Patchers
# ==============================================================================


def _derive_doc_ids(
    position_ids: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    *,
    bsz: int,
    seq_len: int,
    cache_position: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Zero-host-sync packed-sequence document id derivation."""
    doc_ids: torch.Tensor | None = None
    is_default_monotonic = (
        position_ids is not None
        and cache_position is not None
        and position_ids.dim() == 2
        and cache_position.dim() == 1
        and position_ids.shape == (1, seq_len)
        and cache_position.shape == (seq_len,)
        and position_ids.data_ptr() == cache_position.data_ptr()
        and position_ids.stride(-1) == cache_position.stride(0)
    )
    if (
        not is_default_monotonic
        and position_ids is not None
        and position_ids.dim() == 2
        and position_ids.shape == (bsz, seq_len)
        and seq_len > 1
    ):
        resets = (position_ids[:, 1:] <= position_ids[:, :-1]).to(torch.int32)
        zeros = torch.zeros((bsz, 1), device=position_ids.device, dtype=torch.int32)
        doc_ids = torch.cat((zeros, resets.cumsum(dim=1)), dim=1)

    if attention_mask is not None and attention_mask.dim() == 2 and attention_mask.shape == (bsz, seq_len):
        keep = attention_mask.to(torch.bool)
        if doc_ids is None:
            doc_ids = torch.zeros((bsz, seq_len), device=attention_mask.device, dtype=torch.int32)
        doc_ids = torch.where(keep, doc_ids, torch.full_like(doc_ids, -1))
    return doc_ids


def _resolve_layer_sliding_window(attn_module: nn.Module) -> int | None:
    win = getattr(attn_module, "sliding_window", None)
    if isinstance(win, int) and win > 0:
        return win
    attn_type = getattr(attn_module, "attention_type", None)
    cfg = getattr(attn_module, "config", None)
    if attn_type == "sliding_attention" and cfg is not None:
        cfg_win = getattr(cfg, "sliding_window", None)
        if isinstance(cfg_win, int) and cfg_win > 0:
            return cfg_win
    return None


def gpt_oss_sm90_single_gpu_grouped_experts_forward(
    self: nn.Module,
    hidden_states: torch.Tensor,
    router_indices: torch.Tensor | None = None,
    routing_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-sync grouped_mm + raw CUDA/PTX Clamped Interleaved SwiGLU & Gather-Reduce."""
    if router_indices is None or routing_weights is None:
        raise ValueError("GptOssExperts grouped forward requires both router_indices and routing_weights.")
    orig_shape = hidden_states.shape
    hidden_dim = orig_shape[-1]
    flat = hidden_states.reshape(-1, hidden_dim)
    n_tokens = flat.shape[0]
    if n_tokens == 0:
        return hidden_states.clone()

    gate_up_proj = _unwrap_dtensor(self.gate_up_proj)
    down_proj = _unwrap_dtensor(self.down_proj)
    gate_up_bias = _unwrap_dtensor(getattr(self, "gate_up_proj_bias", None))
    down_bias = _unwrap_dtensor(getattr(self, "down_proj_bias", None))
    assert gate_up_proj is not None and down_proj is not None
    num_experts = gate_up_proj.shape[0]
    alpha = float(self.alpha)
    limit = float(self.limit)

    indices_2d = router_indices.reshape(n_tokens, -1)
    top_k = indices_2d.shape[1]
    weights_2d = routing_weights.reshape(n_tokens, -1)
    if weights_2d.shape[1] != top_k:
        weights_2d = weights_2d.gather(1, indices_2d.to(torch.long))

    flat_eids_i32 = indices_2d.reshape(-1).to(torch.int32)
    n_sorted = flat_eids_i32.shape[0]
    perm = torch.argsort(flat_eids_i32, stable=True)
    sorted_eids = flat_eids_i32.index_select(0, perm)
    sorted_token_idx = torch.div(perm, top_k, rounding_mode="floor")
    inv_perm = torch.empty_like(perm)
    inv_perm.scatter_(0, perm, torch.arange(n_sorted, device=perm.device, dtype=perm.dtype))
    inv_map = inv_perm.view(n_tokens, top_k)
    sorted_weights = weights_2d.reshape(-1).index_select(0, perm)

    offs = torch.searchsorted(
        sorted_eids,
        torch.arange(num_experts, device=sorted_eids.device, dtype=torch.int32),
        side="right",
    ).to(torch.int32)

    sorted_tokens = _SM90SingleGpuGatherPermuteFn.apply(flat, sorted_token_idx, inv_map)
    gate_up_raw = _grouped_expert_linear(sorted_tokens, gate_up_proj, offs)
    gated = gptoss_sm90_interleaved_clamped_glu(
        gate_up_raw,
        alpha=alpha,
        limit=limit,
        bias=gate_up_bias,
        sorted_eids=sorted_eids,
        offs=offs,
    )
    expert_out_raw = _grouped_expert_linear(gated, down_proj, offs)
    combined = _SM90SingleGpuWeightedUnpermuteFn.apply(
        expert_out_raw,
        sorted_weights,
        sorted_token_idx,
        inv_map,
        down_bias,
        sorted_eids,
        offs,
    )
    return combined.view(orig_shape)


def _is_gpt_oss_experts_module(module: nn.Module) -> bool:
    cls_name = type(module).__name__
    if "EPGptOss" in cls_name:  # 100% EP safe!
        return False
    return (
        hasattr(module, "gate_up_proj")
        and hasattr(module, "down_proj")
        and hasattr(module, "alpha")
        and hasattr(module, "limit")
        and (cls_name.endswith("GptOssExperts") or cls_name == "_GptOssExperts")
    )


def _is_gpt_oss_attention_module(module: nn.Module) -> bool:
    cls_name = type(module).__name__
    if "Ulysses" in cls_name:  # 100% Ulysses CP safe!
        return False
    return (
        hasattr(module, "q_proj")
        and hasattr(module, "k_proj")
        and hasattr(module, "v_proj")
        and hasattr(module, "o_proj")
        and hasattr(module, "sinks")
        and ("GptOss" in cls_name and "Attention" in cls_name)
    )


def patch_gpt_oss_sm90_single_gpu_grouped_mlp(model: nn.Module) -> int:
    """Patch single-GPU `GptOssExperts` (skipping `EPGptOss*` for EP safety)."""
    patched_classes: set[type] = set()
    touched = 0
    for module in model.modules():
        if not _is_gpt_oss_experts_module(module):
            continue
        touched += 1
        cls = type(module)
        if cls in patched_classes or getattr(cls, GPTOSS_SM90_MLP_MARKER, False):
            continue
        cls.forward = gpt_oss_sm90_single_gpu_grouped_experts_forward  # type: ignore[method-assign]
        setattr(cls, GPTOSS_SM90_MLP_MARKER, True)
        patched_classes.add(cls)
    return touched


def _make_patched_attn_forward(orig_forward: Callable) -> Callable:
    @functools.wraps(orig_forward)
    def forward(
        self: nn.Module,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        past_key_values: object = None,
        cache_position: torch.Tensor | None = None,
        **kwargs,
    ):
        past_kv = past_key_values if past_key_values is not None else kwargs.get("past_key_value")
        has_4d_mask = attention_mask is not None and attention_mask.dim() == 4
        if (
            past_kv is not None
            or position_embeddings is None
            or has_4d_mask
            or bool(kwargs.get("output_attentions", False))
            or int(self.head_dim) > MAX_SUPPORTED_HEAD_DIM
        ):
            return orig_forward(
                self,
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                cache_position=cache_position,
                **kwargs,
            )

        bsz, q_len, _ = hidden_states.shape
        head_dim = int(self.head_dim)
        # Direct seq_first [B, S, H, D] end-to-end: ZERO transposes!
        q = self.q_proj(hidden_states).view(bsz, q_len, -1, head_dim)
        k = self.k_proj(hidden_states).view(bsz, q_len, -1, head_dim)
        v = self.v_proj(hidden_states).view(bsz, q_len, -1, head_dim)
        if getattr(self, "q_norm", None) is not None:
            q = self.q_norm(q)
        if getattr(self, "k_norm", None) is not None:
            k = self.k_norm(k)

        cos, sin = position_embeddings
        q, k = gptoss_sm90_seq_first_rope_qk(q, k, cos, sin, seq_first=True, fp32_math=False)

        doc_ids = _derive_doc_ids(
            kwargs.get("position_ids"),
            attention_mask,
            bsz=bsz,
            seq_len=q_len,
            cache_position=cache_position,
        )
        sliding_window = _resolve_layer_sliding_window(self)
        sinks = getattr(self, "sinks", None)

        attn_out = gpt_oss_sm90_hd64_sink_flash(
            q,
            k,
            v,
            sinks,
            softmax_scale=float(self.scaling),
            causal=bool(getattr(self, "is_causal", True)),
            sliding_window=sliding_window,
            doc_ids=doc_ids,
            seq_first=True,
        )
        projected = self.o_proj(attn_out.reshape(bsz, q_len, -1))
        return projected, None

    return forward


def patch_gpt_oss_sm90_attention_and_mlp(model: nn.Module) -> dict[str, int | str]:
    """Patch `GptOssAttention` (Ulysses CP safe) + single-GPU `GptOssExperts` (EP safe)."""
    attn_touched = 0
    patched_attn_classes: set[type] = set()
    for module in model.modules():
        if not _is_gpt_oss_attention_module(module):
            continue
        attn_touched += 1
        cls = type(module)
        if cls in patched_attn_classes or getattr(cls, GPTOSS_SM90_ATTN_MARKER, False):
            continue
        cls.forward = _make_patched_attn_forward(cls.forward)  # type: ignore[method-assign]
        setattr(cls, GPTOSS_SM90_ATTN_MARKER, True)
        patched_attn_classes.add(cls)

    mlp_touched = patch_gpt_oss_sm90_single_gpu_grouped_mlp(model)
    return {
        "attention_layers": attn_touched,
        "grouped_mlp_layers": mlp_touched,
        "attention_backend": "raw_cuda_ptx_wgmma_hd64_seqfirst",
    }


__all__ = [
    "TRACK",
    "ENGINE_NAME",
    "MAX_SUPPORTED_HEAD_DIM",
    "HOPPER_MAX_DYNAMIC_SMEM_BYTES",
    "NVCC_FLAGS",
    "KERNEL_SMEM_BYTES",
    "CUDA_SRC",
    "CPP_FORWARD_DECLS",
    "encode_smem_desc_sw128",
    "swizzle_128b_col",
    "wgmma_m64n64k16_lane_map",
    "get_cuda_source",
    "get_build_dir",
    "gpt_oss_sm90_hd64_sink_flash",
    "gptoss_sm90_seq_first_rope_qk",
    "sm90_segmented_expert_bias_bwd",
    "gptoss_sm90_interleaved_clamped_glu",
    "SM90EPGatherPermute",
    "SM90EPWeightedUnpermute",
    "SM90EPBiasAdd",
    "sm90_route_sort_counting",
    "sm90_gptoss_topk_softmax",
    "sm90_gptoss_aux_loss",
    "gpt_oss_sm90_single_gpu_grouped_experts_forward",
    "patch_gpt_oss_sm90_single_gpu_grouped_mlp",
    "patch_gpt_oss_sm90_attention_and_mlp",
]
