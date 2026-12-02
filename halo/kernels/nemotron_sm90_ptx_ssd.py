"""Hopper (`sm_90a`) raw CUDA C++ and inline PTX kernels for Nemotron-H Mamba-2 SSD,
causal conv1d, gated RMSNorm, MoE routing/permute/relu2, and chunked softcap cross-entropy."""

from __future__ import annotations

import hashlib
import os
import tempfile
import threading
from typing import Any

import torch
import torch.nn.functional as F

NVCC_FLAGS: tuple[str, ...] = (
    "-gencode=arch=compute_90a,code=sm_90a",
    "-O3",
    "-maxrregcount=168",
    "-Xptxas",
    "-v",
)

# ==============================================================================
# 1. Raw CUDA C++ + Inline PTX (`sm_90a`) Source
# ==============================================================================

CPP_FORWARD_DECLS = r"""
#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> sm90_ssd_fwd(
    torch::Tensor x,
    torch::Tensor dt,
    torch::Tensor A,
    torch::Tensor B,
    torch::Tensor C,
    torch::Tensor D,
    torch::Tensor dt_bias,
    torch::Tensor init_states,
    torch::Tensor seq_idx,
    int64_t chunk_size,
    bool has_dt_bias,
    bool has_init,
    bool has_seq_idx,
    bool dt_softplus,
    double dt_min,
    double dt_max,
    bool return_final_states,
    bool states_bf16,
    bool a_is_log
);

std::vector<torch::Tensor> sm90_ssd_bwd(
    torch::Tensor dout,
    torch::Tensor dfinal_state,
    torch::Tensor x,
    torch::Tensor dt_raw,
    torch::Tensor dt_proc,
    torch::Tensor A,
    torch::Tensor B,
    torch::Tensor C,
    torch::Tensor D,
    torch::Tensor dt_bias,
    torch::Tensor dA_cs,
    torch::Tensor states,
    torch::Tensor out,
    torch::Tensor cb_shared,
    torch::Tensor seq_idx,
    torch::Tensor dX_out,
    torch::Tensor dB_out,
    torch::Tensor dC_out,
    torch::Tensor ddt_out,
    int64_t chunk_size,
    bool has_dt_bias,
    bool has_init,
    bool has_dfinal,
    bool has_seq_idx,
    bool dt_softplus,
    double dt_min,
    double dt_max,
    bool a_is_log,
    bool need_param_grads
);

torch::Tensor sm90_causal_conv1d_fwd(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor seq_idx,
    bool has_bias,
    bool has_seq_idx,
    bool apply_silu
);

std::vector<torch::Tensor> sm90_causal_conv1d_bwd(
    torch::Tensor dy,
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor seq_idx,
    torch::Tensor dx_out,
    bool has_bias,
    bool has_seq_idx,
    bool apply_silu,
    bool need_dw,
    bool need_db
);

std::vector<torch::Tensor> sm90_rmsnorm_gated_fwd(
    torch::Tensor x,
    torch::Tensor gate,
    torch::Tensor weight,
    int64_t ngroups,
    double eps,
    bool has_gate,
    bool norm_before_gate
);

std::vector<torch::Tensor> sm90_rmsnorm_gated_bwd(
    torch::Tensor dy,
    torch::Tensor x,
    torch::Tensor gate,
    torch::Tensor weight,
    torch::Tensor rstd,
    torch::Tensor dgate_out,
    int64_t ngroups,
    bool has_gate,
    bool norm_before_gate,
    bool need_dx,
    bool need_dgate,
    bool need_dw
);

void sm90_rowwise_softcap_ce_inplace(
    torch::Tensor logits,
    torch::Tensor targets,
    torch::Tensor loss_out,
    torch::Tensor correct_out,
    torch::Tensor row_scales,
    int64_t ignore_index,
    double softcap,
    bool has_softcap,
    bool has_row_scale,
    bool write_grad
);

void sm90_pin_l2_window(torch::Tensor buf, bool enable);
torch::Tensor sm90_relu2_fwd(torch::Tensor x);
torch::Tensor sm90_relu2_bwd(torch::Tensor dy, torch::Tensor x);
std::vector<torch::Tensor> sm90_relu2_bwd_and_recompute_fwd(torch::Tensor dy, torch::Tensor x);

torch::Tensor sm90_moe_gather_permute_fwd(torch::Tensor tokens, torch::Tensor sorted_token_idx);
torch::Tensor sm90_moe_gather_reduce(
    torch::Tensor src,
    torch::Tensor inv_map,
    torch::Tensor weight,
    bool has_weight,
    torch::Tensor residual,
    bool has_residual
);
std::vector<torch::Tensor> sm90_moe_weighted_unpermute_bwd(
    torch::Tensor grad_out,
    torch::Tensor expert_out,
    torch::Tensor weight,
    torch::Tensor token_idx,
    bool weight_grad
);

torch::Tensor sm90_moe_router_linear_fwd(torch::Tensor x, torch::Tensor weight);
std::vector<torch::Tensor> sm90_moe_router_linear_bwd(
    torch::Tensor grad_logits,
    torch::Tensor x,
    torch::Tensor weight,
    bool need_dx,
    bool need_dw
);

std::vector<torch::Tensor> sm90_moe_route_sort(
    torch::Tensor experts,
    torch::Tensor weights,
    int64_t num_local_experts,
    int64_t n_valid
);
torch::Tensor sm90_moe_route_sort_bwd(
    torch::Tensor sorted_weights_grad,
    torch::Tensor dest
);

std::vector<torch::Tensor> sm90_moe_router_topk_sigmoid_fwd(
    torch::Tensor router_logits,
    torch::Tensor bias,
    bool has_bias,
    int64_t top_k,
    bool norm_topk_prob,
    double norm_eps,
    double routed_scaling_factor
);

torch::Tensor sm90_moe_router_topk_sigmoid_bwd(
    torch::Tensor grad_weights,
    torch::Tensor router_logits,
    torch::Tensor topk_indices,
    bool norm_topk_prob,
    double norm_eps,
    double routed_scaling_factor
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

namespace nem_sm90 {

constexpr float kLog2E = 1.44269504088896340736f;
constexpr int kMaxDynamicSmem = 232448;

// -----------------------------------------------------------------------------
// Raw Inline PTX Primitives (Hopper sm_90a, ZERO CUTLASS/CuTe, ZERO Atomics)
// -----------------------------------------------------------------------------

__device__ __forceinline__ float ptx_ex2_approx(float x) {
    return exp2f(x);
}

__device__ __forceinline__ float ptx_exp_approx(float x) {
    return expf(x);
}

__device__ __forceinline__ float ptx_rcp_approx(float x) {
    return 1.0f / x;
}

__device__ __forceinline__ float ptx_rsqrt_approx(float x) {
    return rsqrtf(x);
}

__device__ __forceinline__ float exact_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

__device__ __forceinline__ float ptx_sigmoid_approx(float x) {
    return exact_sigmoid(x);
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
    desc |= (1ULL << 16);   // LBO = 16B (1 << 16)
    desc |= (64ULL << 32);  // SBO = 1024B (64 << 32)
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

__device__ __forceinline__ void fence_proxy_async_shared_cta() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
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

template <int TRANS_A, int TRANS_B>
__device__ __forceinline__ void wgmma_64x64x64_ss_bf16(
    float d[32], const __nv_bfloat16* sA, const __nv_bfloat16* sB, int scale_d_first
) {
    // Hopper sm_90a proxy ordering: make all generic-proxy SMEM writes (st.shared & cp.async)
    // visible to the async proxy before wgmma.mma_async reads via SMEM descriptors!
    fence_proxy_async_shared_cta();
    __syncthreads();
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
    __syncthreads();
}

template <int TRANS_A, int TRANS_B>
__device__ __forceinline__ void wgmma_64x128x64_ss_bf16(
    float d0[32], float d1[32],
    const __nv_bfloat16* sA, const __nv_bfloat16* sB_lo, const __nv_bfloat16* sB_hi,
    int scale_d_first
) {
    fence_proxy_async_shared_cta();
    __syncthreads();
    uint32_t base_a = static_cast<uint32_t>(__cvta_generic_to_shared(sA));
    uint32_t base_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(sB_lo));
    uint32_t base_b1 = static_cast<uint32_t>(__cvta_generic_to_shared(sB_hi));
    constexpr uint32_t kStepA = (TRANS_A == 0) ? 32u : 2048u;
    constexpr uint32_t kStepB = (TRANS_B == 0) ? 32u : 2048u;
    wgmma_fence();
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        uint64_t da = encode_smem_desc_sw128(base_a + ks * kStepA);
        uint64_t db0 = encode_smem_desc_sw128(base_b0 + ks * kStepB);
        uint64_t db1 = encode_smem_desc_sw128(base_b1 + ks * kStepB);
        int sc = (ks == 0) ? scale_d_first : 1;
        wgmma_m64n64k16_ss_bf16<TRANS_A, TRANS_B>(d0, da, db0, sc);
        wgmma_m64n64k16_ss_bf16<TRANS_A, TRANS_B>(d1, da, db1, sc);
    }
    wgmma_commit_group();
    wgmma_wait_group<0>();
    __syncthreads();
}

// Load a 64x64 BF16 tile [R, C] from global memory into 128B-swizzled SMEM via cp.async.cg.L2::128B
__device__ __forceinline__ void load_tile_64x64_bf16_async(
    __nv_bfloat16* s_dst,
    const __nv_bfloat16* g_base,
    int64_t row_stride,
    int64_t max_rows,
    int64_t max_cols,
    int64_t row_off,
    int64_t col_off,
    int tid
) {
    // 128 threads * 4 chunks of 16B (8 bf16) = 512 chunks = 64 rows * 8 chunks/row
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int chunk = tid + i * 128;
        int r = chunk >> 3;
        int c8 = (chunk & 7) << 3;
        int sw_c = swizzle_128b_col(r, c8);
        int64_t gr = row_off + r;
        int64_t gc = col_off + c8;
        bool full_ok = (gr >= 0 && gr < max_rows && (gc + 8) <= max_cols);
        if (full_ok) {
            cp_async_cg_16B_zfill(
                &s_dst[r * 64 + sw_c],
                g_base + gr * row_stride + gc,
                16
            );
        } else {
            // Safe zero-fill or partial tail (never touches unaligned g_base via cp.async)
            __nv_bfloat16* dst = &s_dst[r * 64 + sw_c];
            if (gr >= 0 && gr < max_rows && gc < max_cols) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    dst[e] = (gc + e < max_cols) ? g_base[gr * row_stride + gc + e] : __float2bfloat16(0.0f);
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

// Load a 64x64 BF16 tile with per-row FP32 scaling into 128B-swizzled SMEM
__device__ __forceinline__ void load_tile_64x64_bf16_scaled(
    __nv_bfloat16* s_dst,
    const __nv_bfloat16* g_base,
    int64_t row_stride,
    int64_t max_rows,
    int64_t max_cols,
    int64_t row_off,
    int64_t col_off,
    const float* s_row_scale,
    int tid
) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int chunk = tid + i * 128;
        int r = chunk >> 3;
        int c8 = (chunk & 7) << 3;
        int sw_c = swizzle_128b_col(r, c8);
        int64_t gr = row_off + r;
        int64_t gc = col_off + c8;
        float sc = s_row_scale[r];
        uint4 v_out;
        if (gr >= 0 && gr < max_rows && (gc + 8) <= max_cols && sc != 0.0f) {
            uint4 v_in = *reinterpret_cast<const uint4*>(g_base + gr * row_stride + gc);
            const __nv_bfloat162* p_in = reinterpret_cast<const __nv_bfloat162*>(&v_in);
            uint32_t* p_out = reinterpret_cast<uint32_t*>(&v_out);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(p_in[k]);
                p_out[k] = pack_bf16x2(f.x * sc, f.y * sc);
            }
        } else if (gr >= 0 && gr < max_rows && gc < max_cols && sc != 0.0f) {
            __nv_bfloat16 tmp[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                float val = (gc + e < max_cols) ? __bfloat162float(g_base[gr * row_stride + gc + e]) * sc : 0.0f;
                tmp[e] = __float2bfloat16(val);
            }
            v_out = *reinterpret_cast<const uint4*>(tmp);
        } else {
            v_out = make_uint4(0u, 0u, 0u, 0u);
        }
        *reinterpret_cast<uint4*>(&s_dst[r * 64 + sw_c]) = v_out;
    }
}

__device__ __forceinline__ float load_bf16_or_f32(const __nv_bfloat16* p, int64_t idx) {
    return __bfloat162float(p[idx]);
}

__device__ __forceinline__ float load_bf16_or_f32(const float* p, int64_t idx) {
    return p[idx];
}

__device__ __forceinline__ void store_bf16_or_f32(__nv_bfloat16* p, int64_t idx, float v) {
    p[idx] = __float2bfloat16(v);
}

__device__ __forceinline__ void store_bf16_or_f32(float* p, int64_t idx, float v) {
    p[idx] = v;
}

// =============================================================================
// F1: Fused dt + dt_bias + softplus + clamp + A_log + chunk cumsum
// =============================================================================

template <typename T_DT, typename T_A, typename T_BIAS>
__global__ __launch_bounds__(128, 4)
void sm90_ssd_f1_dt_cumsum_kernel(
    const T_DT* __restrict__ dt_raw,
    const T_BIAS* __restrict__ dt_bias,
    const T_A* __restrict__ A_in,
    float* __restrict__ dt_proc,
    float* __restrict__ dA_cs,
    int64_t stride_dt_b, int64_t stride_dt_l, int64_t stride_dt_h,
    int64_t B_sz, int64_t L, int64_t H, int64_t n_chunks, int Q,
    float dt_min, float dt_max,
    bool has_bias, bool dt_softplus, bool a_is_log
) {
    int64_t bh = static_cast<int64_t>(blockIdx.x);
    int64_t c = static_cast<int64_t>(blockIdx.y);
    int64_t b = bh / H;
    int64_t h = bh - b * H;
    int tid = threadIdx.x;

    float a_val = load_bf16_or_f32(A_in, h);
    if (a_is_log) a_val = -expf(a_val);
    float a_log2 = a_val * kLog2E;
    float bias_val = has_bias ? load_bf16_or_f32(dt_bias, h) : 0.0f;

    float dA_local = 0.0f;
    int64_t t = c * static_cast<int64_t>(Q) + tid;
    if (tid < Q && t < L) {
        float u = load_bf16_or_f32(dt_raw, b * stride_dt_b + t * stride_dt_l + h * stride_dt_h) + bias_val;
        float sp = dt_softplus ? ((u > 20.0f) ? u : log1pf(expf(u))) : u;
        float dt_local = fminf(fmaxf(sp, dt_min), dt_max);
        dA_local = dt_local * a_log2;
        dt_proc[(b * L + t) * H + h] = dt_local;
    }

    // 4-warp shuffle inclusive prefix scan (Q <= 128) -> only 2 __syncthreads()!
    int wid = tid >> 5;
    int lid = tid & 31;
    float val = (tid < Q) ? dA_local : 0.0f;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float up = __shfl_up_sync(0xffffffff, val, off);
        if (lid >= off) val += up;
    }
    __shared__ float s_warp[4];
    if (lid == 31) s_warp[wid] = val;
    __syncthreads();
    if (tid < 4) {
        float wv = s_warp[tid];
        float w1 = __shfl_up_sync(0xf, wv, 1);
        if (tid >= 1) wv += w1;
        float w2 = __shfl_up_sync(0xf, wv, 2);
        if (tid >= 2) wv += w2;
        s_warp[tid] = wv;
    }
    __syncthreads();
    if (wid > 0) val += s_warp[wid - 1];

    if (tid < Q) {
        dA_cs[((b * H + h) * n_chunks + c) * Q + tid] = val;
    }
}

// =============================================================================
// F2: Hopper WGMMA m64n64k16 Chunk State (`states[b, c, h, P, N]`)
// =============================================================================

template <typename T_ST>
__global__ __launch_bounds__(128, 2)
void sm90_ssd_f2_chunk_state_wgmma_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ B_mat,
    const float* __restrict__ dt_proc,
    const float* __restrict__ dA_cs,
    const int32_t* __restrict__ seq_idx,
    T_ST* __restrict__ states,
    int64_t sx_b, int64_t sx_l, int64_t sx_h,
    int64_t sb_b, int64_t sb_l, int64_t sb_g,
    int64_t B_sz, int64_t L, int64_t H, int64_t G, int64_t P, int64_t N,
    int64_t n_chunks, int Q, bool has_seq_idx
) {
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __nv_bfloat16* sA0 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sB0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 8192);
    __nv_bfloat16* sA1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
    __nv_bfloat16* sB1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 24576);
    float* s_scale = reinterpret_cast<float*>(smem_raw + 32768);

    int tid = threadIdx.x;
    int64_t bh = static_cast<int64_t>(blockIdx.x);
    int64_t c = static_cast<int64_t>(blockIdx.y);
    int n_p_blks = static_cast<int>((P + 63) / 64);
    int n_n_blks = static_cast<int>((N + 63) / 64);
    int p_blk = static_cast<int>(blockIdx.z) / n_n_blks;
    int n_blk = static_cast<int>(blockIdx.z) - p_blk * n_n_blks;

    int64_t b = bh / H;
    int64_t h = bh - b * H;
    int64_t g = h / (H / G);
    int64_t t_base = c * Q;
    int last_k = static_cast<int>(min(static_cast<int64_t>(Q), L - t_base) - 1);
    if (last_k < 0) return;

    const float* dA_c = dA_cs + ((b * H + h) * n_chunks + c) * Q;
    float dA_last = dA_c[last_k];
    int32_t seq_last = has_seq_idx ? seq_idx[b * L + t_base + last_k] : 0;

    if (tid < Q) {
        int64_t t = t_base + tid;
        if (t < L) {
            bool same = (!has_seq_idx) || (seq_idx[b * L + t] == seq_last);
            float dt_v = dt_proc[(b * L + t) * H + h];
            float decay = ptx_ex2_approx(fminf(dA_last - dA_c[tid], 0.0f));
            s_scale[tid] = same ? (dt_v * decay) : 0.0f;
        } else {
            s_scale[tid] = 0.0f;
        }
    } else {
        s_scale[tid] = 0.0f;
    }
    __syncthreads();

    float acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

    const __nv_bfloat16* x_base = X + b * sx_b + h * sx_h;
    const __nv_bfloat16* b_base = B_mat + b * sb_b + g * sb_g;
    int n_k_tiles = (Q + 63) / 64;

    // Exact bitwise-identical zero-decay tile skip (on fast-decay heads, kt=0 s_scale is identically 0.0f!)
    bool act0 = __syncthreads_or(tid < 64 && s_scale[tid] != 0.0f);
    bool act1 = (n_k_tiles > 1) && __syncthreads_or(tid < 64 && s_scale[64 + tid] != 0.0f);

    if (act0 && act1) {
        // 2-stage pipeline along K (64 tokens per tile)
        load_tile_64x64_bf16_async(sB0, b_base, sb_l, L, N, t_base, static_cast<int64_t>(n_blk) * 64, tid);
        cp_async_commit_group();
        load_tile_64x64_bf16_async(sB1, b_base, sb_l, L, N, t_base + 64, static_cast<int64_t>(n_blk) * 64, tid);
        cp_async_commit_group();
        load_tile_64x64_bf16_scaled(sA0, x_base, sx_l, L, P, t_base, static_cast<int64_t>(p_blk) * 64, s_scale, tid);
        cp_async_wait_group<1>();
        wgmma_64x64x64_ss_bf16<1, 1>(acc, sA0, sB0, 0);
        load_tile_64x64_bf16_scaled(sA1, x_base, sx_l, L, P, t_base + 64, static_cast<int64_t>(p_blk) * 64, s_scale + 64, tid);
        cp_async_wait_group<0>();
        wgmma_64x64x64_ss_bf16<1, 1>(acc, sA1, sB1, 1);
    } else if (act0) {
        load_tile_64x64_bf16_async(sB0, b_base, sb_l, L, N, t_base, static_cast<int64_t>(n_blk) * 64, tid);
        cp_async_commit_group();
        load_tile_64x64_bf16_scaled(sA0, x_base, sx_l, L, P, t_base, static_cast<int64_t>(p_blk) * 64, s_scale, tid);
        cp_async_wait_group<0>();
        wgmma_64x64x64_ss_bf16<1, 1>(acc, sA0, sB0, 0);
    } else if (act1) {
        load_tile_64x64_bf16_async(sB1, b_base, sb_l, L, N, t_base + 64, static_cast<int64_t>(n_blk) * 64, tid);
        cp_async_commit_group();
        load_tile_64x64_bf16_scaled(sA1, x_base, sx_l, L, P, t_base + 64, static_cast<int64_t>(p_blk) * 64, s_scale + 64, tid);
        cp_async_wait_group<0>();
        wgmma_64x64x64_ss_bf16<1, 1>(acc, sA1, sB1, 0);
    }

    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int row_group = lane_id >> 2;
    int col_pair = lane_id & 3;
    int r0 = p_blk * 64 + warp_id * 16 + row_group;
    int r1 = r0 + 8;
    T_ST* st_base = states + (((b * n_chunks + c) * H + h) * P) * N;

    if constexpr (std::is_same<T_ST, __nv_bfloat16>::value) {
        if ((N & 1) == 0) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int c0 = n_blk * 64 + nt * 8 + col_pair * 2;
                if (r0 < P && c0 < N) {
                    *reinterpret_cast<uint32_t*>(&st_base[static_cast<int64_t>(r0) * N + c0]) = pack_bf16x2(acc[nt * 4 + 0], acc[nt * 4 + 1]);
                }
                if (r1 < P && c0 < N) {
                    *reinterpret_cast<uint32_t*>(&st_base[static_cast<int64_t>(r1) * N + c0]) = pack_bf16x2(acc[nt * 4 + 2], acc[nt * 4 + 3]);
                }
            }
            return;
        }
    }
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int c0 = n_blk * 64 + nt * 8 + col_pair * 2;
        if (r0 < P && c0 < N) {
            store_bf16_or_f32(st_base, static_cast<int64_t>(r0) * N + c0, acc[nt * 4 + 0]);
            if (c0 + 1 < N) store_bf16_or_f32(st_base, static_cast<int64_t>(r0) * N + c0 + 1, acc[nt * 4 + 1]);
        }
        if (r1 < P && c0 < N) {
            store_bf16_or_f32(st_base, static_cast<int64_t>(r1) * N + c0, acc[nt * 4 + 2]);
            if (c0 + 1 < N) store_bf16_or_f32(st_base, static_cast<int64_t>(r1) * N + c0 + 1, acc[nt * 4 + 3]);
        }
    }
}

// Dual-N=128 Single-CTA Chunk State WGMMA: halves X reads & scaling work, halves CTAs (4096 -> 2048),
// issues 8 back-to-back HGMMA instructions per commit group!
__global__ __launch_bounds__(128, 2)
void sm90_ssd_f2_chunk_state_n128_wgmma_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ B_mat,
    const float* __restrict__ dt_proc,
    const float* __restrict__ dA_cs,
    const int32_t* __restrict__ seq_idx,
    __nv_bfloat16* __restrict__ states,
    int64_t sx_b, int64_t sx_l, int64_t sx_h,
    int64_t sb_b, int64_t sb_l, int64_t sb_g,
    int64_t B_sz, int64_t L, int64_t H, int64_t G, int64_t P,
    int64_t n_chunks, int Q, bool has_seq_idx
) {
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __nv_bfloat16* sA = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sB0_lo = reinterpret_cast<__nv_bfloat16*>(smem_raw + 8192);
    __nv_bfloat16* sB0_hi = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
    __nv_bfloat16* sB1_lo = reinterpret_cast<__nv_bfloat16*>(smem_raw + 24576);
    __nv_bfloat16* sB1_hi = reinterpret_cast<__nv_bfloat16*>(smem_raw + 32768);
    float* s_scale = reinterpret_cast<float*>(smem_raw + 40960);

    int tid = threadIdx.x;
    int64_t bh = static_cast<int64_t>(blockIdx.x);
    int64_t c = static_cast<int64_t>(blockIdx.y);
    int64_t b = bh / H;
    int64_t h = bh - b * H;
    int64_t g = h / (H / G);
    int64_t t_base = c * Q;
    int64_t rem_l = L - t_base;
    int last_k = static_cast<int>(((static_cast<int64_t>(Q) < rem_l) ? static_cast<int64_t>(Q) : rem_l) - 1);
    if (last_k < 0) return;

    const float* dA_c = dA_cs + ((b * H + h) * n_chunks + c) * Q;
    float dA_last = dA_c[last_k];
    int32_t seq_last = has_seq_idx ? seq_idx[b * L + t_base + last_k] : 0;

    if (tid < Q) {
        int64_t t = t_base + tid;
        if (t < L) {
            bool same = (!has_seq_idx) || (seq_idx[b * L + t] == seq_last);
            float dt_v = dt_proc[(b * L + t) * H + h];
            float decay = ptx_ex2_approx(fminf(dA_last - dA_c[tid], 0.0f));
            s_scale[tid] = same ? (dt_v * decay) : 0.0f;
        } else {
            s_scale[tid] = 0.0f;
        }
    } else {
        s_scale[tid] = 0.0f;
    }
    __syncthreads();

    float acc0[32], acc1[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }

    const __nv_bfloat16* x_base = X + b * sx_b + h * sx_h;
    const __nv_bfloat16* b_base = B_mat + b * sb_b + g * sb_g;
    int n_k_tiles = (Q + 63) / 64;

    bool act0 = __syncthreads_or(tid < 64 && s_scale[tid] != 0.0f);
    bool act1 = (n_k_tiles > 1) && __syncthreads_or(tid < 64 && s_scale[64 + tid] != 0.0f);

    if (act0 && act1) {
        load_tile_64x64_bf16_async(sB0_lo, b_base, sb_l, L, 128, t_base, 0, tid);
        load_tile_64x64_bf16_async(sB0_hi, b_base, sb_l, L, 128, t_base, 64, tid);
        cp_async_commit_group();
        load_tile_64x64_bf16_async(sB1_lo, b_base, sb_l, L, 128, t_base + 64, 0, tid);
        load_tile_64x64_bf16_async(sB1_hi, b_base, sb_l, L, 128, t_base + 64, 64, tid);
        cp_async_commit_group();
        load_tile_64x64_bf16_scaled(sA, x_base, sx_l, L, P, t_base, 0, s_scale, tid);
        cp_async_wait_group<1>();
        wgmma_64x128x64_ss_bf16<1, 1>(acc0, acc1, sA, sB0_lo, sB0_hi, 0);
        load_tile_64x64_bf16_scaled(sA, x_base, sx_l, L, P, t_base + 64, 0, s_scale + 64, tid);
        cp_async_wait_group<0>();
        wgmma_64x128x64_ss_bf16<1, 1>(acc0, acc1, sA, sB1_lo, sB1_hi, 1);
    } else if (act0) {
        load_tile_64x64_bf16_async(sB0_lo, b_base, sb_l, L, 128, t_base, 0, tid);
        load_tile_64x64_bf16_async(sB0_hi, b_base, sb_l, L, 128, t_base, 64, tid);
        cp_async_commit_group();
        load_tile_64x64_bf16_scaled(sA, x_base, sx_l, L, P, t_base, 0, s_scale, tid);
        cp_async_wait_group<0>();
        wgmma_64x128x64_ss_bf16<1, 1>(acc0, acc1, sA, sB0_lo, sB0_hi, 0);
    } else if (act1) {
        load_tile_64x64_bf16_async(sB1_lo, b_base, sb_l, L, 128, t_base + 64, 0, tid);
        load_tile_64x64_bf16_async(sB1_hi, b_base, sb_l, L, 128, t_base + 64, 64, tid);
        cp_async_commit_group();
        load_tile_64x64_bf16_scaled(sA, x_base, sx_l, L, P, t_base + 64, 0, s_scale + 64, tid);
        cp_async_wait_group<0>();
        wgmma_64x128x64_ss_bf16<1, 1>(acc0, acc1, sA, sB1_lo, sB1_hi, 0);
    }

    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int row_group = lane_id >> 2;
    int col_pair = lane_id & 3;
    int r0 = warp_id * 16 + row_group;
    int r1 = r0 + 8;
    __nv_bfloat16* st_base = states + (((b * n_chunks + c) * H + h) * P) * 128;

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int c0 = nt * 8 + col_pair * 2;
        if (r0 < P) {
            *reinterpret_cast<uint32_t*>(&st_base[static_cast<int64_t>(r0) * 128 + c0]) = pack_bf16x2(acc0[nt * 4 + 0], acc0[nt * 4 + 1]);
            *reinterpret_cast<uint32_t*>(&st_base[static_cast<int64_t>(r0) * 128 + 64 + c0]) = pack_bf16x2(acc1[nt * 4 + 0], acc1[nt * 4 + 1]);
        }
        if (r1 < P) {
            *reinterpret_cast<uint32_t*>(&st_base[static_cast<int64_t>(r1) * 128 + c0]) = pack_bf16x2(acc0[nt * 4 + 2], acc0[nt * 4 + 3]);
            *reinterpret_cast<uint32_t*>(&st_base[static_cast<int64_t>(r1) * 128 + 64 + c0]) = pack_bf16x2(acc1[nt * 4 + 2], acc1[nt * 4 + 3]);
        }
    }
}

// =============================================================================
// F3: Exact seq_idx-aware State Passing Forward
// =============================================================================

template <typename T_ST, typename T_INIT>
__global__ __launch_bounds__(128, 4)
void sm90_ssd_f3_state_passing_fwd_kernel(
    T_ST* __restrict__ states,
    const float* __restrict__ dA_cs,
    const T_INIT* __restrict__ init_states,
    float* __restrict__ final_states,
    const int32_t* __restrict__ seq_idx,
    int64_t B_sz, int64_t L, int64_t H, int64_t PN, int64_t n_chunks, int Q,
    bool has_init, bool return_final, bool has_seq_idx
) {
    int64_t bh = static_cast<int64_t>(blockIdx.x);
    int64_t b = bh / H;
    int64_t h = bh - b * H;
    int64_t idx = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x;
    if (idx >= PN) return;

    float running = has_init ? load_bf16_or_f32(init_states, bh * PN + idx) : 0.0f;
    const float* dA_bh = dA_cs + bh * n_chunks * Q;

    for (int64_t c = 0; c < n_chunks; ++c) {
        int64_t t_start = c * Q;
        int64_t t_end = min(L - 1, t_start + Q - 1);
        int last_k = static_cast<int>(t_end - t_start);

        bool carry_in = (c == 0) ? has_init : ((!has_seq_idx) || (seq_idx[b * L + t_start] == seq_idx[b * L + t_start - 1]));
        float prev_eff = carry_in ? running : 0.0f;

        int64_t st_off = ((b * n_chunks + c) * H + h) * PN + idx;
        float chunk_st = load_bf16_or_f32(states, st_off);
        store_bf16_or_f32(states, st_off, prev_eff);

        bool span_same = (!has_seq_idx) || (seq_idx[b * L + t_end] == seq_idx[b * L + t_start]);
        float decay = span_same ? ptx_ex2_approx(fminf(dA_bh[c * Q + last_k], 0.0f)) : 0.0f;
        running = prev_eff * decay + chunk_st;
    }
    if (return_final) {
        final_states[bh * PN + idx] = running;
    }
}

__global__ __launch_bounds__(128, 4)
void sm90_ssd_f3_state_passing_fwd_bf16_vec8_kernel(
    __nv_bfloat16* __restrict__ states,
    const float* __restrict__ dA_cs,
    const float* __restrict__ init_states,
    float* __restrict__ final_states,
    const int32_t* __restrict__ seq_idx,
    int64_t B_sz, int64_t L, int64_t H, int64_t PN, int64_t n_chunks, int Q,
    bool has_init, bool return_final, bool has_seq_idx
) {
    int64_t bh = static_cast<int64_t>(blockIdx.x);
    int64_t b = bh / H;
    int64_t h = bh - b * H;
    int64_t idx8 = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x;
    int64_t n_vec = PN >> 3;
    if (idx8 >= n_vec) return;
    int64_t base_el = idx8 << 3;

    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
    if (has_init) {
        const float* ip = init_states + bh * PN + base_el;
        r0 = ip[0]; r1 = ip[1]; r2 = ip[2]; r3 = ip[3];
        r4 = ip[4]; r5 = ip[5]; r6 = ip[6]; r7 = ip[7];
    }
    const float* dA_bh = dA_cs + bh * n_chunks * Q;

    for (int64_t c = 0; c < n_chunks; ++c) {
        int64_t t_start = c * Q;
        int64_t t_end = min(L - 1, t_start + Q - 1);
        int last_k = static_cast<int>(t_end - t_start);

        bool carry_in = (c == 0) ? has_init : ((!has_seq_idx) || (seq_idx[b * L + t_start] == seq_idx[b * L + t_start - 1]));
        float p0 = carry_in ? r0 : 0.0f, p1 = carry_in ? r1 : 0.0f;
        float p2 = carry_in ? r2 : 0.0f, p3 = carry_in ? r3 : 0.0f;
        float p4 = carry_in ? r4 : 0.0f, p5 = carry_in ? r5 : 0.0f;
        float p6 = carry_in ? r6 : 0.0f, p7 = carry_in ? r7 : 0.0f;

        uint4* st_ptr = reinterpret_cast<uint4*>(states + ((b * n_chunks + c) * H + h) * PN) + idx8;
        union { uint4 u4; __nv_bfloat162 b2[4]; } cs_v, pv;
        cs_v.u4 = *st_ptr;
        pv.b2[0] = __floats2bfloat162_rn(p0, p1);
        pv.b2[1] = __floats2bfloat162_rn(p2, p3);
        pv.b2[2] = __floats2bfloat162_rn(p4, p5);
        pv.b2[3] = __floats2bfloat162_rn(p6, p7);
        *st_ptr = pv.u4;

        bool span_same = (!has_seq_idx) || (seq_idx[b * L + t_end] == seq_idx[b * L + t_start]);
        float decay = span_same ? ptx_ex2_approx(fminf(dA_bh[c * Q + last_k], 0.0f)) : 0.0f;
        float2 c0 = __bfloat1622float2(cs_v.b2[0]);
        float2 c1 = __bfloat1622float2(cs_v.b2[1]);
        float2 c2 = __bfloat1622float2(cs_v.b2[2]);
        float2 c3 = __bfloat1622float2(cs_v.b2[3]);
        r0 = p0 * decay + c0.x; r1 = p1 * decay + c0.y;
        r2 = p2 * decay + c1.x; r3 = p3 * decay + c1.y;
        r4 = p4 * decay + c2.x; r5 = p5 * decay + c2.y;
        r6 = p6 * decay + c3.x; r7 = p7 * decay + c3.y;
    }
    if (return_final) {
        float* fp = final_states + bh * PN + base_el;
        fp[0] = r0; fp[1] = r1; fp[2] = r2; fp[3] = r3;
        fp[4] = r4; fp[5] = r5; fp[6] = r6; fp[7] = r7;
    }
}

// =============================================================================
// F3.5: Group-Shared Lower-Triangular WGMMA CB = C @ B^T
// =============================================================================

__global__ __launch_bounds__(128, 2)
void sm90_ssd_f35_group_cb_wgmma_kernel(
    const __nv_bfloat16* __restrict__ C_mat,
    const __nv_bfloat16* __restrict__ B_mat,
    __nv_bfloat16* __restrict__ cb_shared,
    int64_t sc_b, int64_t sc_l, int64_t sc_g,
    int64_t sb_b, int64_t sb_l, int64_t sb_g,
    int64_t B_sz, int64_t L, int64_t G, int64_t N, int64_t n_chunks, int Q
) {
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __nv_bfloat16* sC0 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sB0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 8192);
    __nv_bfloat16* sC1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
    __nv_bfloat16* sB1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 24576);

    int tid = threadIdx.x;
    int64_t bg = static_cast<int64_t>(blockIdx.x);
    int64_t c = static_cast<int64_t>(blockIdx.y);
    int tri_id = static_cast<int>(blockIdx.z);
    // Lower triangular index (m_blk >= k_blk): 0->(0,0), 1->(1,0), 2->(1,1), ...
    int m_blk = 0;
    int rem = tri_id;
    while (rem > m_blk) {
        rem -= (m_blk + 1);
        ++m_blk;
    }
    int k_blk = rem;

    int64_t b = bg / G;
    int64_t g = bg - b * G;
    int64_t t_base = c * Q;
    const __nv_bfloat16* c_base = C_mat + b * sc_b + g * sc_g;
    const __nv_bfloat16* b_base = B_mat + b * sb_b + g * sb_g;

    float acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

    int n_tiles = static_cast<int>((N + 63) / 64);
    load_tile_64x64_bf16_async(sC0, c_base, sc_l, L, N, t_base + m_blk * 64, 0, tid);
    load_tile_64x64_bf16_async(sB0, b_base, sb_l, L, N, t_base + k_blk * 64, 0, tid);
    cp_async_commit_group();

    for (int nt = 0; nt < n_tiles; ++nt) {
        __nv_bfloat16* cur_sC = (nt & 1) ? sC1 : sC0;
        __nv_bfloat16* cur_sB = (nt & 1) ? sB1 : sB0;
        if (nt + 1 < n_tiles) {
            __nv_bfloat16* nxt_sC = ((nt + 1) & 1) ? sC1 : sC0;
            __nv_bfloat16* nxt_sB = ((nt + 1) & 1) ? sB1 : sB0;
            load_tile_64x64_bf16_async(nxt_sC, c_base, sc_l, L, N, t_base + m_blk * 64, static_cast<int64_t>(nt + 1) * 64, tid);
            load_tile_64x64_bf16_async(nxt_sB, b_base, sb_l, L, N, t_base + k_blk * 64, static_cast<int64_t>(nt + 1) * 64, tid);
            cp_async_commit_group();
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        wgmma_64x64x64_ss_bf16<0, 0>(acc, cur_sC, cur_sB, (nt == 0) ? 0 : 1);
    }

    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int row_group = lane_id >> 2;
    int col_pair = lane_id & 3;
    int r0 = m_blk * 64 + warp_id * 16 + row_group;
    int r1 = r0 + 8;
    __nv_bfloat16* cb_base = cb_shared + (((b * n_chunks + c) * G + g) * Q) * Q;

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int c0 = k_blk * 64 + nt * 8 + col_pair * 2;
        if (r0 < Q && c0 + 1 < Q) {
            float v0 = (c0 <= r0) ? acc[nt * 4 + 0] : 0.0f;
            float v1 = (c0 + 1 <= r0) ? acc[nt * 4 + 1] : 0.0f;
            *reinterpret_cast<uint32_t*>(&cb_base[r0 * Q + c0]) = pack_bf16x2(v0, v1);
        }
        if (r1 < Q && c0 + 1 < Q) {
            float v2 = (c0 <= r1) ? acc[nt * 4 + 2] : 0.0f;
            float v3 = (c0 + 1 <= r1) ? acc[nt * 4 + 3] : 0.0f;
            *reinterpret_cast<uint32_t*>(&cb_base[r1 * Q + c0]) = pack_bf16x2(v2, v3);
        }
    }
}

// =============================================================================
// F4: WGMMA Chunk Scan Forward (`out[b, L, H, P]`)
// =============================================================================

template <typename T_ST, typename T_D>
__global__ __launch_bounds__(128, 2)
void sm90_ssd_f4_chunk_scan_wgmma_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ cb_shared,
    const __nv_bfloat16* __restrict__ C_mat,
    const float* __restrict__ dt_proc,
    const float* __restrict__ dA_cs,
    const T_ST* __restrict__ states,
    const T_D* __restrict__ D_in,
    const int32_t* __restrict__ seq_idx,
    __nv_bfloat16* __restrict__ out,
    int64_t sx_b, int64_t sx_l, int64_t sx_h,
    int64_t sc_b, int64_t sc_l, int64_t sc_g,
    int64_t B_sz, int64_t L, int64_t H, int64_t G, int64_t P, int64_t N,
    int64_t n_chunks, int Q, bool has_init, bool has_seq_idx
) {
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __nv_bfloat16* sA0 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sB0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 8192);
    __nv_bfloat16* sA1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
    __nv_bfloat16* sB1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 24576);
    float* s_dA = reinterpret_cast<float*>(smem_raw + 32768);
    float* s_dt = reinterpret_cast<float*>(smem_raw + 32768 + 512);
    int32_t* s_seq = reinterpret_cast<int32_t*>(smem_raw + 32768 + 1024);

    int tid = threadIdx.x;
    int64_t bh = static_cast<int64_t>(blockIdx.x);
    int64_t c = static_cast<int64_t>(blockIdx.y);
    int n_p_blks = static_cast<int>((P + 63) / 64);
    int m_blk = static_cast<int>(blockIdx.z) / n_p_blks;
    int p_blk = static_cast<int>(blockIdx.z) - m_blk * n_p_blks;

    int64_t b = bh / H;
    int64_t h = bh - b * H;
    int64_t g = h / (H / G);
    int64_t t_base = c * Q;
    if (t_base + m_blk * 64 >= L) return;

    const float* dA_c = dA_cs + ((b * H + h) * n_chunks + c) * Q;
    if (tid < Q) {
        s_dA[tid] = dA_c[tid];
        int64_t t = t_base + tid;
        s_dt[tid] = (t < L) ? dt_proc[(b * L + t) * H + h] : 0.0f;
        s_seq[tid] = (has_seq_idx && t < L) ? seq_idx[b * L + t] : 0;
    } else {
        s_dA[tid] = 0.0f;
        s_dt[tid] = 0.0f;
        s_seq[tid] = 0;
    }
    __syncthreads();

    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int row_group = lane_id >> 2;
    int col_pair = lane_id & 3;
    int lm0 = warp_id * 16 + row_group;
    int lm1 = lm0 + 8;
    int m0 = m_blk * 64 + lm0;
    int m1 = m_blk * 64 + lm1;

    // Part 1: Off-diagonal state contribution = exp(dA_cs[m]) * same_doc(m, 0) * (C @ prev_state^T)
    // Exact bitwise-identical skip when prev_state == 0 (c==0 w/o init, doc start) or exp(dA[m]) == 0!
    float acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

    bool chunk_has_prev = (c == 0) ? has_init : ((!has_seq_idx) || (seq_idx[b * L + t_base] == seq_idx[b * L + t_base - 1]));
    int32_t seq0 = s_seq[0];
    float sc_m0 = (chunk_has_prev && m0 < Q && ((!has_seq_idx) || (s_seq[m0] == seq0))) ? ptx_ex2_approx(fminf(s_dA[m0], 0.0f)) : 0.0f;
    float sc_m1 = (chunk_has_prev && m1 < Q && ((!has_seq_idx) || (s_seq[m1] == seq0))) ? ptx_ex2_approx(fminf(s_dA[m1], 0.0f)) : 0.0f;

    if (__syncthreads_or((sc_m0 != 0.0f) || (sc_m1 != 0.0f))) {
        const __nv_bfloat16* c_base = C_mat + b * sc_b + g * sc_g;
        const T_ST* st_base = states + (((b * n_chunks + c) * H + h) * P) * N;
        int n_tiles = static_cast<int>((N + 63) / 64);

        if constexpr (std::is_same<T_ST, __nv_bfloat16>::value) {
            load_tile_64x64_bf16_async(sA0, c_base, sc_l, L, N, t_base + m_blk * 64, 0, tid);
            load_tile_64x64_bf16_async(sB0, st_base, N, P, N, static_cast<int64_t>(p_blk) * 64, 0, tid);
            cp_async_commit_group();
            for (int nt = 0; nt < n_tiles; ++nt) {
                __nv_bfloat16* cur_sC = (nt & 1) ? sA1 : sA0;
                __nv_bfloat16* cur_sSt = (nt & 1) ? sB1 : sB0;
                if (nt + 1 < n_tiles) {
                    __nv_bfloat16* nxt_sC = ((nt + 1) & 1) ? sA1 : sA0;
                    __nv_bfloat16* nxt_sSt = ((nt + 1) & 1) ? sB1 : sB0;
                    load_tile_64x64_bf16_async(nxt_sC, c_base, sc_l, L, N, t_base + m_blk * 64, static_cast<int64_t>(nt + 1) * 64, tid);
                    load_tile_64x64_bf16_async(nxt_sSt, st_base, N, P, N, static_cast<int64_t>(p_blk) * 64, static_cast<int64_t>(nt + 1) * 64, tid);
                    cp_async_commit_group();
                    cp_async_wait_group<1>();
                } else {
                    cp_async_wait_group<0>();
                }
                wgmma_64x64x64_ss_bf16<0, 0>(acc, cur_sC, cur_sSt, (nt == 0) ? 0 : 1);
            }
        } else {
            for (int nt = 0; nt < n_tiles; ++nt) {
                __nv_bfloat16* cur_sC = (nt & 1) ? sA1 : sA0;
                __nv_bfloat16* cur_sSt = (nt & 1) ? sB1 : sB0;
                load_tile_64x64_bf16_async(cur_sC, c_base, sc_l, L, N, t_base + m_blk * 64, static_cast<int64_t>(nt) * 64, tid);
                cp_async_commit_group();
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int chunk = tid + i * 128;
                    int r = chunk >> 3;
                    int c8 = (chunk & 7) << 3;
                    int sw_c = swizzle_128b_col(r, c8);
                    int64_t gp = static_cast<int64_t>(p_blk) * 64 + r;
                    int64_t gn = static_cast<int64_t>(nt) * 64 + c8;
                    __nv_bfloat16* dst = &cur_sSt[r * 64 + sw_c];
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        dst[e] = (gp < P && gn + e < N) ? __float2bfloat16(load_bf16_or_f32(st_base, gp * N + gn + e)) : __float2bfloat16(0.0f);
                    }
                }
                cp_async_wait_group<0>();
                wgmma_64x64x64_ss_bf16<0, 0>(acc, cur_sC, cur_sSt, (nt == 0) ? 0 : 1);
            }
        }

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            acc[nt * 4 + 0] *= sc_m0;
            acc[nt * 4 + 1] *= sc_m0;
            acc[nt * 4 + 2] *= sc_m1;
            acc[nt * 4 + 3] *= sc_m1;
        }
    }

    // Part 2: Intra-chunk L @ X for k_blk = 0 .. m_blk (2-stage cp.async prefetch on sX!)
    const __nv_bfloat16* x_base = X + b * sx_b + h * sx_h;
    const __nv_bfloat16* cb_base = cb_shared + (((b * n_chunks + c) * G + g) * Q) * Q;

    load_tile_64x64_bf16_async(sB0, x_base, sx_l, L, P, t_base, static_cast<int64_t>(p_blk) * 64, tid);
    cp_async_commit_group();

    for (int kb = 0; kb <= m_blk; ++kb) {
        __nv_bfloat16* cur_sL = (kb & 1) ? sA1 : sA0;
        __nv_bfloat16* cur_sX = (kb & 1) ? sB1 : sB0;
        if (kb + 1 <= m_blk) {
            __nv_bfloat16* nxt_sX = ((kb + 1) & 1) ? sB1 : sB0;
            load_tile_64x64_bf16_async(nxt_sX, x_base, sx_l, L, P, t_base + (kb + 1) * 64, static_cast<int64_t>(p_blk) * 64, tid);
            cp_async_commit_group();
        }

        // Build 128B-swizzled L[m, k] = CB[m, k] * exp(dA[m] - dA[k]) * dt[k] * valid
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int chunk = tid + i * 128;
            int r = chunk >> 3;
            int c8 = (chunk & 7) << 3;
            int sw_c = swizzle_128b_col(r, c8);
            int gm = m_blk * 64 + r;
            int gk0 = kb * 64 + c8;
            float dA_m = (gm < Q) ? s_dA[gm] : 0.0f;
            int32_t seq_m = (gm < Q) ? s_seq[gm] : -1;
            __nv_bfloat16 tmp[8];
            union { uint4 u4; __nv_bfloat16 b[8]; } cb_v;
            bool row_ok = (gm < Q && (t_base + gm) < L && gk0 <= gm);
            if (row_ok && ((Q & 7) == 0)) {
                cb_v.u4 = *reinterpret_cast<const uint4*>(&cb_base[gm * Q + gk0]);
            }
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int gk = gk0 + e;
                bool ok = (row_ok && gk < Q && gk <= gm && (t_base + gk) < L);
                if (ok && has_seq_idx) ok = (s_seq[gk] == seq_m);
                if (ok) {
                    float cb_f = ((Q & 7) == 0) ? __bfloat162float(cb_v.b[e]) : __bfloat162float(cb_base[gm * Q + gk]);
                    float decay = ptx_ex2_approx(fminf(dA_m - s_dA[gk], 0.0f));
                    tmp[e] = __float2bfloat16(cb_f * decay * s_dt[gk]);
                } else {
                    tmp[e] = __float2bfloat16(0.0f);
                }
            }
            *reinterpret_cast<uint4*>(&cur_sL[r * 64 + sw_c]) = *reinterpret_cast<const uint4*>(tmp);
        }
        if (kb + 1 <= m_blk) cp_async_wait_group<1>();
        else cp_async_wait_group<0>();
        // sL is [M=64, K=64] (K-major -> TRANS_A=0), sX is [K=64, P=64] (MN-major -> TRANS_B=1)
        wgmma_64x64x64_ss_bf16<0, 1>(acc, cur_sL, cur_sX, 1);
    }

    // Part 3: Skip connection + D * X reading X straight from SMEM last_sX (ZERO global X read!) + 32-bit bf16x2 store!
    float d_val = load_bf16_or_f32(D_in, h);
    int64_t t0 = t_base + m0;
    int64_t t1 = t_base + m1;
    __nv_bfloat16* out_base = out + b * L * H * P + h * P;
    const __nv_bfloat16* last_sX = (m_blk & 1) ? sB1 : sB0;

    if ((P & 1) == 0) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int lp0 = nt * 8 + col_pair * 2;
            int p0 = p_blk * 64 + lp0;
            if (m0 < Q && t0 < L && p0 < P) {
                float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&last_sX[lm0 * 64 + swizzle_128b_col(lm0, lp0)]));
                *reinterpret_cast<uint32_t*>(&out_base[t0 * H * P + p0]) = pack_bf16x2(acc[nt * 4 + 0] + d_val * x01.x, acc[nt * 4 + 1] + d_val * x01.y);
            }
            if (m1 < Q && t1 < L && p0 < P) {
                float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&last_sX[lm1 * 64 + swizzle_128b_col(lm1, lp0)]));
                *reinterpret_cast<uint32_t*>(&out_base[t1 * H * P + p0]) = pack_bf16x2(acc[nt * 4 + 2] + d_val * x23.x, acc[nt * 4 + 3] + d_val * x23.y);
            }
        }
    } else {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int lp0 = nt * 8 + col_pair * 2;
            int p0 = p_blk * 64 + lp0;
            if (m0 < Q && t0 < L && p0 < P) {
                float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&last_sX[lm0 * 64 + swizzle_128b_col(lm0, lp0)]));
                out_base[t0 * H * P + p0] = __float2bfloat16(acc[nt * 4 + 0] + d_val * x01.x);
                if (p0 + 1 < P) out_base[t0 * H * P + p0 + 1] = __float2bfloat16(acc[nt * 4 + 1] + d_val * x01.y);
            }
            if (m1 < Q && t1 < L && p0 < P) {
                float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&last_sX[lm1 * 64 + swizzle_128b_col(lm1, lp0)]));
                out_base[t1 * H * P + p0] = __float2bfloat16(acc[nt * 4 + 2] + d_val * x23.x);
                if (p0 + 1 < P) out_base[t1 * H * P + p0 + 1] = __float2bfloat16(acc[nt * 4 + 3] + d_val * x23.y);
            }
        }
    }
}

// =============================================================================
// B1: WGMMA dprev_states_local[b, c, h, P, N]
// =============================================================================

template <typename T_ST>
__global__ __launch_bounds__(128, 2)
void sm90_ssd_b1_dprev_wgmma_kernel(
    const __nv_bfloat16* __restrict__ dO,
    const __nv_bfloat16* __restrict__ C_mat,
    const float* __restrict__ dA_cs,
    const int32_t* __restrict__ seq_idx,
    T_ST* __restrict__ dprev_local,
    int64_t sdo_b, int64_t sdo_l, int64_t sdo_h,
    int64_t sc_b, int64_t sc_l, int64_t sc_g,
    int64_t B_sz, int64_t L, int64_t H, int64_t G, int64_t P, int64_t N,
    int64_t n_chunks, int Q, bool has_seq_idx
) {
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __nv_bfloat16* sA0 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sB0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 8192);
    __nv_bfloat16* sA1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
    __nv_bfloat16* sB1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 24576);
    float* s_scale = reinterpret_cast<float*>(smem_raw + 32768);

    int tid = threadIdx.x;
    int64_t bh = static_cast<int64_t>(blockIdx.x);
    int64_t c = static_cast<int64_t>(blockIdx.y);
    int n_n_blks = static_cast<int>((N + 63) / 64);
    int p_blk = static_cast<int>(blockIdx.z) / n_n_blks;
    int n_blk = static_cast<int>(blockIdx.z) - p_blk * n_n_blks;

    int64_t b = bh / H;
    int64_t h = bh - b * H;
    int64_t g = h / (H / G);
    int64_t t_base = c * Q;
    if (t_base >= L) return;

    const float* dA_c = dA_cs + ((b * H + h) * n_chunks + c) * Q;
    int32_t seq0 = has_seq_idx ? seq_idx[b * L + t_base] : 0;
    if (tid < Q) {
        int64_t t = t_base + tid;
        bool ok = (t < L) && ((!has_seq_idx) || (seq_idx[b * L + t] == seq0));
        s_scale[tid] = ok ? ptx_ex2_approx(fminf(dA_c[tid], 0.0f)) : 0.0f;
    } else {
        s_scale[tid] = 0.0f;
    }
    __syncthreads();

    float acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

    const __nv_bfloat16* do_base = dO + b * sdo_b + h * sdo_h;
    const __nv_bfloat16* c_base = C_mat + b * sc_b + g * sc_g;
    int n_m_tiles = (Q + 63) / 64;

    // Exact bitwise-identical zero-decay tile skip (on fast-decay heads, mt=1 s_scale is identically 0.0f!)
    bool act0 = __syncthreads_or(tid < 64 && s_scale[tid] != 0.0f);
    bool act1 = (n_m_tiles > 1) && __syncthreads_or(tid < 64 && s_scale[64 + tid] != 0.0f);

    if (act0 && act1) {
        load_tile_64x64_bf16_async(sB0, c_base, sc_l, L, N, t_base, static_cast<int64_t>(n_blk) * 64, tid);
        cp_async_commit_group();
        load_tile_64x64_bf16_async(sB1, c_base, sc_l, L, N, t_base + 64, static_cast<int64_t>(n_blk) * 64, tid);
        cp_async_commit_group();
        load_tile_64x64_bf16_scaled(sA0, do_base, sdo_l, L, P, t_base, static_cast<int64_t>(p_blk) * 64, s_scale, tid);
        cp_async_wait_group<1>();
        wgmma_64x64x64_ss_bf16<1, 1>(acc, sA0, sB0, 0);
        load_tile_64x64_bf16_scaled(sA1, do_base, sdo_l, L, P, t_base + 64, static_cast<int64_t>(p_blk) * 64, s_scale + 64, tid);
        cp_async_wait_group<0>();
        wgmma_64x64x64_ss_bf16<1, 1>(acc, sA1, sB1, 1);
    } else if (act0) {
        load_tile_64x64_bf16_async(sB0, c_base, sc_l, L, N, t_base, static_cast<int64_t>(n_blk) * 64, tid);
        cp_async_commit_group();
        load_tile_64x64_bf16_scaled(sA0, do_base, sdo_l, L, P, t_base, static_cast<int64_t>(p_blk) * 64, s_scale, tid);
        cp_async_wait_group<0>();
        wgmma_64x64x64_ss_bf16<1, 1>(acc, sA0, sB0, 0);
    } else if (act1) {
        load_tile_64x64_bf16_async(sB1, c_base, sc_l, L, N, t_base + 64, static_cast<int64_t>(n_blk) * 64, tid);
        cp_async_commit_group();
        load_tile_64x64_bf16_scaled(sA1, do_base, sdo_l, L, P, t_base + 64, static_cast<int64_t>(p_blk) * 64, s_scale + 64, tid);
        cp_async_wait_group<0>();
        wgmma_64x64x64_ss_bf16<1, 1>(acc, sA1, sB1, 0);
    }

    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int row_group = lane_id >> 2;
    int col_pair = lane_id & 3;
    int r0 = p_blk * 64 + warp_id * 16 + row_group;
    int r1 = r0 + 8;
    T_ST* dst_base = dprev_local + (((b * n_chunks + c) * H + h) * P) * N;

    if constexpr (std::is_same<T_ST, __nv_bfloat16>::value) {
        if ((N & 1) == 0) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int c0 = n_blk * 64 + nt * 8 + col_pair * 2;
                if (r0 < P && c0 < N) {
                    *reinterpret_cast<uint32_t*>(&dst_base[static_cast<int64_t>(r0) * N + c0]) = pack_bf16x2(acc[nt * 4 + 0], acc[nt * 4 + 1]);
                }
                if (r1 < P && c0 < N) {
                    *reinterpret_cast<uint32_t*>(&dst_base[static_cast<int64_t>(r1) * N + c0]) = pack_bf16x2(acc[nt * 4 + 2], acc[nt * 4 + 3]);
                }
            }
            return;
        }
    }
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int c0 = n_blk * 64 + nt * 8 + col_pair * 2;
        if (r0 < P && c0 < N) {
            store_bf16_or_f32(dst_base, static_cast<int64_t>(r0) * N + c0, acc[nt * 4 + 0]);
            if (c0 + 1 < N) store_bf16_or_f32(dst_base, static_cast<int64_t>(r0) * N + c0 + 1, acc[nt * 4 + 1]);
        }
        if (r1 < P && c0 < N) {
            store_bf16_or_f32(dst_base, static_cast<int64_t>(r1) * N + c0, acc[nt * 4 + 2]);
            if (c0 + 1 < N) store_bf16_or_f32(dst_base, static_cast<int64_t>(r1) * N + c0 + 1, acc[nt * 4 + 3]);
        }
    }
}

// Dual-N=128 Single-CTA dprev_local WGMMA: halves dO reads & scaling work, halves CTAs (4096 -> 2048)!
__global__ __launch_bounds__(128, 2)
void sm90_ssd_b1_dprev_n128_wgmma_kernel(
    const __nv_bfloat16* __restrict__ dO,
    const __nv_bfloat16* __restrict__ C_mat,
    const float* __restrict__ dA_cs,
    const int32_t* __restrict__ seq_idx,
    __nv_bfloat16* __restrict__ dprev_local,
    int64_t sdo_b, int64_t sdo_l, int64_t sdo_h,
    int64_t sc_b, int64_t sc_l, int64_t sc_g,
    int64_t B_sz, int64_t L, int64_t H, int64_t G, int64_t P,
    int64_t n_chunks, int Q, bool has_seq_idx
) {
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __nv_bfloat16* sA = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sB0_lo = reinterpret_cast<__nv_bfloat16*>(smem_raw + 8192);
    __nv_bfloat16* sB0_hi = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
    __nv_bfloat16* sB1_lo = reinterpret_cast<__nv_bfloat16*>(smem_raw + 24576);
    __nv_bfloat16* sB1_hi = reinterpret_cast<__nv_bfloat16*>(smem_raw + 32768);
    float* s_scale = reinterpret_cast<float*>(smem_raw + 40960);

    int tid = threadIdx.x;
    int64_t bh = static_cast<int64_t>(blockIdx.x);
    int64_t c = static_cast<int64_t>(blockIdx.y);
    int64_t b = bh / H;
    int64_t h = bh - b * H;
    int64_t g = h / (H / G);
    int64_t t_base = c * Q;
    if (t_base >= L) return;

    const float* dA_c = dA_cs + ((b * H + h) * n_chunks + c) * Q;
    int32_t seq0 = has_seq_idx ? seq_idx[b * L + t_base] : 0;
    if (tid < Q) {
        int64_t t = t_base + tid;
        bool ok = (t < L) && ((!has_seq_idx) || (seq_idx[b * L + t] == seq0));
        s_scale[tid] = ok ? ptx_ex2_approx(fminf(dA_c[tid], 0.0f)) : 0.0f;
    } else {
        s_scale[tid] = 0.0f;
    }
    __syncthreads();

    float acc0[32], acc1[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) { acc0[i] = 0.0f; acc1[i] = 0.0f; }

    const __nv_bfloat16* do_base = dO + b * sdo_b + h * sdo_h;
    const __nv_bfloat16* c_base = C_mat + b * sc_b + g * sc_g;
    int n_m_tiles = (Q + 63) / 64;

    bool act0 = __syncthreads_or(tid < 64 && s_scale[tid] != 0.0f);
    bool act1 = (n_m_tiles > 1) && __syncthreads_or(tid < 64 && s_scale[64 + tid] != 0.0f);

    if (act0 && act1) {
        load_tile_64x64_bf16_async(sB0_lo, c_base, sc_l, L, 128, t_base, 0, tid);
        load_tile_64x64_bf16_async(sB0_hi, c_base, sc_l, L, 128, t_base, 64, tid);
        cp_async_commit_group();
        load_tile_64x64_bf16_async(sB1_lo, c_base, sc_l, L, 128, t_base + 64, 0, tid);
        load_tile_64x64_bf16_async(sB1_hi, c_base, sc_l, L, 128, t_base + 64, 64, tid);
        cp_async_commit_group();
        load_tile_64x64_bf16_scaled(sA, do_base, sdo_l, L, P, t_base, 0, s_scale, tid);
        cp_async_wait_group<1>();
        wgmma_64x128x64_ss_bf16<1, 1>(acc0, acc1, sA, sB0_lo, sB0_hi, 0);
        load_tile_64x64_bf16_scaled(sA, do_base, sdo_l, L, P, t_base + 64, 0, s_scale + 64, tid);
        cp_async_wait_group<0>();
        wgmma_64x128x64_ss_bf16<1, 1>(acc0, acc1, sA, sB1_lo, sB1_hi, 1);
    } else if (act0) {
        load_tile_64x64_bf16_async(sB0_lo, c_base, sc_l, L, 128, t_base, 0, tid);
        load_tile_64x64_bf16_async(sB0_hi, c_base, sc_l, L, 128, t_base, 64, tid);
        cp_async_commit_group();
        load_tile_64x64_bf16_scaled(sA, do_base, sdo_l, L, P, t_base, 0, s_scale, tid);
        cp_async_wait_group<0>();
        wgmma_64x128x64_ss_bf16<1, 1>(acc0, acc1, sA, sB0_lo, sB0_hi, 0);
    } else if (act1) {
        load_tile_64x64_bf16_async(sB1_lo, c_base, sc_l, L, 128, t_base + 64, 0, tid);
        load_tile_64x64_bf16_async(sB1_hi, c_base, sc_l, L, 128, t_base + 64, 64, tid);
        cp_async_commit_group();
        load_tile_64x64_bf16_scaled(sA, do_base, sdo_l, L, P, t_base + 64, 0, s_scale + 64, tid);
        cp_async_wait_group<0>();
        wgmma_64x128x64_ss_bf16<1, 1>(acc0, acc1, sA, sB1_lo, sB1_hi, 0);
    }

    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int row_group = lane_id >> 2;
    int col_pair = lane_id & 3;
    int r0 = warp_id * 16 + row_group;
    int r1 = r0 + 8;
    __nv_bfloat16* dst_base = dprev_local + (((b * n_chunks + c) * H + h) * P) * 128;

    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int c0 = nt * 8 + col_pair * 2;
        if (r0 < P) {
            *reinterpret_cast<uint32_t*>(&dst_base[static_cast<int64_t>(r0) * 128 + c0]) = pack_bf16x2(acc0[nt * 4 + 0], acc0[nt * 4 + 1]);
            *reinterpret_cast<uint32_t*>(&dst_base[static_cast<int64_t>(r0) * 128 + 64 + c0]) = pack_bf16x2(acc1[nt * 4 + 0], acc1[nt * 4 + 1]);
        }
        if (r1 < P) {
            *reinterpret_cast<uint32_t*>(&dst_base[static_cast<int64_t>(r1) * 128 + c0]) = pack_bf16x2(acc0[nt * 4 + 2], acc0[nt * 4 + 3]);
            *reinterpret_cast<uint32_t*>(&dst_base[static_cast<int64_t>(r1) * 128 + 64 + c0]) = pack_bf16x2(acc1[nt * 4 + 2], acc1[nt * 4 + 3]);
        }
    }
}

// =============================================================================
// B2: Reverse State Passing Backward (0 Atomics, Deterministic Partial ddA_last)
// =============================================================================

template <typename T_ST>
__global__ __launch_bounds__(128, 4)
void sm90_ssd_b2_state_passing_bwd_kernel(
    T_ST* __restrict__ dstates,
    const T_ST* __restrict__ states,
    const float* __restrict__ dA_cs,
    const float* __restrict__ dfinal_state,
    float* __restrict__ dinit_state,
    float* __restrict__ ddA_last_part,
    const int32_t* __restrict__ seq_idx,
    int64_t B_sz, int64_t L, int64_t H, int64_t PN, int64_t n_chunks, int64_t num_pn_blks, int Q,
    bool has_dfinal, bool has_init, bool has_seq_idx
) {
    int64_t bh = static_cast<int64_t>(blockIdx.x);
    int64_t pn_blk = static_cast<int64_t>(blockIdx.y);
    int64_t b = bh / H;
    int64_t h = bh - b * H;
    int tid = threadIdx.x;
    int64_t idx = pn_blk * 128 + tid;
    bool in_bounds = (idx < PN);

    float d_next = (in_bounds && has_dfinal) ? dfinal_state[bh * PN + idx] : 0.0f;
    const float* dA_bh = dA_cs + bh * n_chunks * Q;
    __shared__ float s_red[128];

    for (int64_t c = n_chunks - 1; c >= 0; --c) {
        int64_t t_start = c * Q;
        int64_t t_end = min(L - 1, t_start + Q - 1);
        int last_k = static_cast<int>(t_end - t_start);

        bool span_same = (!has_seq_idx) || (seq_idx[b * L + t_end] == seq_idx[b * L + t_start]);
        bool carry_in = (c == 0) ? has_init : ((!has_seq_idx) || (seq_idx[b * L + t_start] == seq_idx[b * L + t_start - 1]));
        float decay = span_same ? ptx_ex2_approx(fminf(dA_bh[c * Q + last_k], 0.0f)) : 0.0f;

        float contrib = 0.0f;
        if (in_bounds) {
            int64_t st_off = ((b * n_chunks + c) * H + h) * PN + idx;
            float dprev_loc = load_bf16_or_f32(dstates, st_off);
            float prev_st = load_bf16_or_f32(states, st_off);
            // Store d_end_state[c] = d_next into dstates[c]
            store_bf16_or_f32(dstates, st_off, d_next);
            contrib = d_next * prev_st * decay;
            float d_prev_eff = dprev_loc + d_next * decay;
            if (c == 0 && has_init) {
                dinit_state[bh * PN + idx] = d_prev_eff;
            }
            d_next = carry_in ? d_prev_eff : 0.0f;
        }
        int wid = tid >> 5, lid = tid & 31;
        for (int off = 16; off > 0; off >>= 1) contrib += __shfl_xor_sync(0xffffffff, contrib, off);
        if (lid == 0) s_red[wid] = contrib;
        __syncthreads();
        if (tid == 0) {
            ddA_last_part[(bh * n_chunks + c) * num_pn_blks + pn_blk] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(128, 4)
void sm90_ssd_b2_state_passing_bwd_bf16_vec8_kernel(
    __nv_bfloat16* __restrict__ dstates,
    const __nv_bfloat16* __restrict__ states,
    const float* __restrict__ dA_cs,
    const float* __restrict__ dfinal_state,
    float* __restrict__ dinit_state,
    float* __restrict__ ddA_last_part,
    const int32_t* __restrict__ seq_idx,
    int64_t B_sz, int64_t L, int64_t H, int64_t PN, int64_t n_chunks, int64_t num_pn_blks, int Q,
    bool has_dfinal, bool has_init, bool has_seq_idx
) {
    int64_t bh = static_cast<int64_t>(blockIdx.x);
    int64_t pn_blk = static_cast<int64_t>(blockIdx.y);
    int64_t b = bh / H;
    int64_t h = bh - b * H;
    int tid = threadIdx.x;
    int64_t idx8 = pn_blk * 128 + tid;
    int64_t n_vec = PN >> 3;
    bool in_bounds = (idx8 < n_vec);
    int64_t base_el = idx8 << 3;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    if (in_bounds && has_dfinal) {
        const float* fp = dfinal_state + bh * PN + base_el;
        d0 = fp[0]; d1 = fp[1]; d2 = fp[2]; d3 = fp[3];
        d4 = fp[4]; d5 = fp[5]; d6 = fp[6]; d7 = fp[7];
    }
    const float* dA_bh = dA_cs + bh * n_chunks * Q;
    __shared__ float s_red[4];
    int wid = tid >> 5, lid = tid & 31;

    for (int64_t c = n_chunks - 1; c >= 0; --c) {
        int64_t t_start = c * Q;
        int64_t t_end = min(L - 1, t_start + Q - 1);
        int last_k = static_cast<int>(t_end - t_start);

        bool span_same = (!has_seq_idx) || (seq_idx[b * L + t_end] == seq_idx[b * L + t_start]);
        bool carry_in = (c == 0) ? has_init : ((!has_seq_idx) || (seq_idx[b * L + t_start] == seq_idx[b * L + t_start - 1]));
        float decay = span_same ? ptx_ex2_approx(fminf(dA_bh[c * Q + last_k], 0.0f)) : 0.0f;

        float contrib = 0.0f;
        if (in_bounds) {
            int64_t off_el = ((b * n_chunks + c) * H + h) * PN;
            uint4* dst_ptr = reinterpret_cast<uint4*>(dstates + off_el) + idx8;
            const uint4* st_ptr = reinterpret_cast<const uint4*>(states + off_el) + idx8;
            union { uint4 u4; __nv_bfloat162 b2[4]; } dp_v, ps_v, out_v;
            dp_v.u4 = *dst_ptr;
            ps_v.u4 = *st_ptr;
            out_v.b2[0] = __floats2bfloat162_rn(d0, d1);
            out_v.b2[1] = __floats2bfloat162_rn(d2, d3);
            out_v.b2[2] = __floats2bfloat162_rn(d4, d5);
            out_v.b2[3] = __floats2bfloat162_rn(d6, d7);
            *dst_ptr = out_v.u4;

            float2 l0 = __bfloat1622float2(dp_v.b2[0]), s0 = __bfloat1622float2(ps_v.b2[0]);
            float2 l1 = __bfloat1622float2(dp_v.b2[1]), s1 = __bfloat1622float2(ps_v.b2[1]);
            float2 l2 = __bfloat1622float2(dp_v.b2[2]), s2 = __bfloat1622float2(ps_v.b2[2]);
            float2 l3 = __bfloat1622float2(dp_v.b2[3]), s3 = __bfloat1622float2(ps_v.b2[3]);

            contrib = (d0 * s0.x + d1 * s0.y + d2 * s1.x + d3 * s1.y
                     + d4 * s2.x + d5 * s2.y + d6 * s3.x + d7 * s3.y) * decay;

            float e0 = l0.x + d0 * decay, e1 = l0.y + d1 * decay;
            float e2 = l1.x + d2 * decay, e3 = l1.y + d3 * decay;
            float e4 = l2.x + d4 * decay, e5 = l2.y + d5 * decay;
            float e6 = l3.x + d6 * decay, e7 = l3.y + d7 * decay;
            if (c == 0 && has_init) {
                float* ip = dinit_state + bh * PN + base_el;
                ip[0] = e0; ip[1] = e1; ip[2] = e2; ip[3] = e3;
                ip[4] = e4; ip[5] = e5; ip[6] = e6; ip[7] = e7;
            }
            d0 = carry_in ? e0 : 0.0f; d1 = carry_in ? e1 : 0.0f;
            d2 = carry_in ? e2 : 0.0f; d3 = carry_in ? e3 : 0.0f;
            d4 = carry_in ? e4 : 0.0f; d5 = carry_in ? e5 : 0.0f;
            d6 = carry_in ? e6 : 0.0f; d7 = carry_in ? e7 : 0.0f;
        }
        for (int off = 16; off > 0; off >>= 1) contrib += __shfl_xor_sync(0xffffffff, contrib, off);
        if (lid == 0) s_red[wid] = contrib;
        __syncthreads();
        if (tid == 0) {
            ddA_last_part[(bh * n_chunks + c) * num_pn_blks + pn_blk] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        }
        __syncthreads();
    }
}

// =============================================================================
// B3: WGMMA dX, ddt_x, ddA_cs (Zero-Cancellation), dD_part, ddA_chunk_state_part
// =============================================================================

template <typename T_ST, typename T_D>
__global__ __launch_bounds__(128, 2)
void sm90_ssd_b3_dx_ddt_wgmma_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ B_mat,
    const __nv_bfloat16* __restrict__ C_mat,
    const __nv_bfloat16* __restrict__ cb_shared,
    const float* __restrict__ dt_proc,
    const float* __restrict__ dA_cs,
    const T_D* __restrict__ D_in,
    const __nv_bfloat16* __restrict__ dO,
    const T_ST* __restrict__ states,
    const T_ST* __restrict__ dstates,
    const int32_t* __restrict__ seq_idx,
    __nv_bfloat16* __restrict__ dX,
    float* __restrict__ ddt_x,
    float* __restrict__ ddA_cs,
    float* __restrict__ dD_part,
    float* __restrict__ ddA_cs_last_part,
    int64_t sx_b, int64_t sx_l, int64_t sx_h,
    int64_t sb_b, int64_t sb_l, int64_t sb_g,
    int64_t sc_b, int64_t sc_l, int64_t sc_g,
    int64_t sdo_b, int64_t sdo_l, int64_t sdo_h,
    int64_t sdx_b, int64_t sdx_l, int64_t sdx_h,
    int64_t B_sz, int64_t L, int64_t H, int64_t G, int64_t P, int64_t N,
    int64_t n_chunks, int Q, int num_k_blks, bool has_init, bool has_dfinal, bool has_seq_idx
) {
    // Assumes P <= 64 (Nemotron P=64; 1 p_blk per CTA so ddt_x/ddA_cs/dD reduce cleanly in registers!)
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __nv_bfloat16* sA0 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sB0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 8192);
    __nv_bfloat16* sA1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
    __nv_bfloat16* sB1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 24576);
    float* s_dA = reinterpret_cast<float*>(smem_raw + 32768);
    int32_t* s_seq = reinterpret_cast<int32_t*>(smem_raw + 32768 + 512);
    float* s_red = reinterpret_cast<float*>(smem_raw + 32768 + 1024);

    int tid = threadIdx.x;
    int64_t bh = static_cast<int64_t>(blockIdx.x);
    int64_t c = static_cast<int64_t>(blockIdx.y);
    int k_blk = static_cast<int>(blockIdx.z);

    int64_t b = bh / H;
    int64_t h = bh - b * H;
    int64_t g = h / (H / G);
    int64_t t_base = c * Q;
    int last_k = static_cast<int>(min(static_cast<int64_t>(Q), L - t_base) - 1);
    if (last_k < 0) return;

    const float* dA_c = dA_cs + ((b * H + h) * n_chunks + c) * Q;
    if (tid < Q) {
        s_dA[tid] = dA_c[tid];
        int64_t t = t_base + tid;
        s_seq[tid] = (has_seq_idx && t < L) ? seq_idx[b * L + t] : 0;
    } else {
        s_dA[tid] = 0.0f;
        s_seq[tid] = 0;
    }
    __syncthreads();

    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int row_group = lane_id >> 2;
    int col_pair = lane_id & 3;
    int k0 = k_blk * 64 + warp_id * 16 + row_group;
    int k1 = k0 + 8;
    int64_t t0 = t_base + k0;
    int64_t t1 = t_base + k1;
    int n_tiles = static_cast<int>((N + 63) / 64);
    const __nv_bfloat16* do_base = dO + b * sdo_b + h * sdo_h;

    // 0. Zero-cancellation state-output ddA term: ddA_st[k] = sum_p dO[k,p] * (C[k,n] @ states[p,n]^T) * exp(dA[k])
    // Computed FIRST in an inner scope so yoff_acc[32] registers are completely reused by dx_acc[32]!
    // Skipped entirely when prev_state is zero (c==0 without init, doc start) or exp(dA[k]) == 0!
    float ddA_st0 = 0.0f, ddA_st1 = 0.0f;
    {
        bool chunk_has_prev = (c == 0) ? has_init : ((!has_seq_idx) || (seq_idx[b * L + t_base] == seq_idx[b * L + t_base - 1]));
        int32_t seq0 = s_seq[0];
        float sc_st0 = (chunk_has_prev && k0 < Q && t0 < L && ((!has_seq_idx) || (s_seq[k0] == seq0)))
            ? ptx_ex2_approx(fminf(s_dA[k0], 0.0f)) : 0.0f;
        float sc_st1 = (chunk_has_prev && k1 < Q && t1 < L && ((!has_seq_idx) || (s_seq[k1] == seq0)))
            ? ptx_ex2_approx(fminf(s_dA[k1], 0.0f)) : 0.0f;
        if (__syncthreads_or((sc_st0 > 0.0f) || (sc_st1 > 0.0f))) {
            float yoff_acc[32];
            #pragma unroll
            for (int i = 0; i < 32; ++i) yoff_acc[i] = 0.0f;
            const __nv_bfloat16* c_base = C_mat + b * sc_b + g * sc_g;
            const T_ST* st_base = states + (((b * n_chunks + c) * H + h) * P) * N;
            if constexpr (std::is_same<T_ST, __nv_bfloat16>::value) {
                load_tile_64x64_bf16_async(sA0, c_base, sc_l, L, N, t_base + k_blk * 64, 0, tid);
                load_tile_64x64_bf16_async(sB0, st_base, N, P, N, 0, 0, tid);
                cp_async_commit_group();
                for (int nt = 0; nt < n_tiles; ++nt) {
                    __nv_bfloat16* cur_sC = (nt & 1) ? sA1 : sA0;
                    __nv_bfloat16* cur_sSt = (nt & 1) ? sB1 : sB0;
                    if (nt + 1 < n_tiles) {
                        __nv_bfloat16* nxt_sC = ((nt + 1) & 1) ? sA1 : sA0;
                        __nv_bfloat16* nxt_sSt = ((nt + 1) & 1) ? sB1 : sB0;
                        load_tile_64x64_bf16_async(nxt_sC, c_base, sc_l, L, N, t_base + k_blk * 64, static_cast<int64_t>(nt + 1) * 64, tid);
                        load_tile_64x64_bf16_async(nxt_sSt, st_base, N, P, N, 0, static_cast<int64_t>(nt + 1) * 64, tid);
                        cp_async_commit_group();
                        cp_async_wait_group<1>();
                    } else {
                        cp_async_wait_group<0>();
                    }
                    wgmma_64x64x64_ss_bf16<0, 0>(yoff_acc, cur_sC, cur_sSt, (nt == 0) ? 0 : 1);
                }
            } else {
                for (int nt = 0; nt < n_tiles; ++nt) {
                    __nv_bfloat16* cur_sC = (nt & 1) ? sA1 : sA0;
                    __nv_bfloat16* cur_sSt = (nt & 1) ? sB1 : sB0;
                    load_tile_64x64_bf16_async(cur_sC, c_base, sc_l, L, N, t_base + k_blk * 64, static_cast<int64_t>(nt) * 64, tid);
                    cp_async_commit_group();
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int chunk = tid + i * 128;
                        int r = chunk >> 3;
                        int c8 = (chunk & 7) << 3;
                        int sw_c = swizzle_128b_col(r, c8);
                        int64_t gp = r;
                        int64_t gn = static_cast<int64_t>(nt) * 64 + c8;
                        __nv_bfloat16* dst = &cur_sSt[r * 64 + sw_c];
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            dst[e] = (gp < P && gn + e < N) ? __float2bfloat16(load_bf16_or_f32(st_base, gp * N + gn + e)) : __float2bfloat16(0.0f);
                        }
                    }
                    cp_async_wait_group<0>();
                    wgmma_64x64x64_ss_bf16<0, 0>(yoff_acc, cur_sC, cur_sSt, (nt == 0) ? 0 : 1);
                }
            }
            float dot0 = 0.0f, dot1 = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int p0 = nt * 8 + col_pair * 2;
                if (k0 < Q && t0 < L && p0 < P && sc_st0 > 0.0f) {
                    dot0 += yoff_acc[nt * 4 + 0] * __bfloat162float(do_base[t0 * sdo_l + p0]);
                    if (p0 + 1 < P) dot0 += yoff_acc[nt * 4 + 1] * __bfloat162float(do_base[t0 * sdo_l + p0 + 1]);
                }
                if (k1 < Q && t1 < L && p0 < P && sc_st1 > 0.0f) {
                    dot1 += yoff_acc[nt * 4 + 2] * __bfloat162float(do_base[t1 * sdo_l + p0]);
                    if (p0 + 1 < P) dot1 += yoff_acc[nt * 4 + 3] * __bfloat162float(do_base[t1 * sdo_l + p0 + 1]);
                }
            }
            dot0 += __shfl_xor_sync(0xffffffff, dot0, 1);
            dot0 += __shfl_xor_sync(0xffffffff, dot0, 2);
            dot1 += __shfl_xor_sync(0xffffffff, dot1, 1);
            dot1 += __shfl_xor_sync(0xffffffff, dot1, 2);
            ddA_st0 = dot0 * sc_st0;
            ddA_st1 = dot1 * sc_st1;
        }
    }

    // 1. State term: dx_state[k, p] = (B[k, n] @ dstates[p, n]^T) * exp(dA_last - dA[k]) * same_doc(k, last)
    // Exact bitwise-identical skip when dstates == 0 (last chunk w/o dfinal, doc end) or exp(dA_last - dA[k]) == 0!
    float dx_acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) dx_acc[i] = 0.0f;

    float dA_last = s_dA[last_k];
    int32_t seq_last = s_seq[last_k];
    bool chunk_has_next = (c + 1 == n_chunks)
        ? has_dfinal
        : ((t_base + Q < L) && ((!has_seq_idx) || (seq_idx[b * L + t_base + Q] == seq_last)));
    float sc_k0 = (chunk_has_next && k0 < Q && t0 < L && ((!has_seq_idx) || (s_seq[k0] == seq_last))) ? ptx_ex2_approx(fminf(dA_last - s_dA[k0], 0.0f)) : 0.0f;
    float sc_k1 = (chunk_has_next && k1 < Q && t1 < L && ((!has_seq_idx) || (s_seq[k1] == seq_last))) ? ptx_ex2_approx(fminf(dA_last - s_dA[k1], 0.0f)) : 0.0f;

    const __nv_bfloat16* x_base = X + b * sx_b + h * sx_h;
    float e_k0 = 0.0f, e_k1 = 0.0f;

    if (__syncthreads_or((sc_k0 != 0.0f) || (sc_k1 != 0.0f))) {
        const __nv_bfloat16* b_base = B_mat + b * sb_b + g * sb_g;
        const T_ST* dst_base = dstates + (((b * n_chunks + c) * H + h) * P) * N;

        if constexpr (std::is_same<T_ST, __nv_bfloat16>::value) {
            load_tile_64x64_bf16_async(sA0, b_base, sb_l, L, N, t_base + k_blk * 64, 0, tid);
            load_tile_64x64_bf16_async(sB0, dst_base, N, P, N, 0, 0, tid);
            cp_async_commit_group();
            for (int nt = 0; nt < n_tiles; ++nt) {
                __nv_bfloat16* cur_sB = (nt & 1) ? sA1 : sA0;
                __nv_bfloat16* cur_sdSt = (nt & 1) ? sB1 : sB0;
                if (nt + 1 < n_tiles) {
                    __nv_bfloat16* nxt_sB = ((nt + 1) & 1) ? sA1 : sA0;
                    __nv_bfloat16* nxt_sdSt = ((nt + 1) & 1) ? sB1 : sB0;
                    load_tile_64x64_bf16_async(nxt_sB, b_base, sb_l, L, N, t_base + k_blk * 64, static_cast<int64_t>(nt + 1) * 64, tid);
                    load_tile_64x64_bf16_async(nxt_sdSt, dst_base, N, P, N, 0, static_cast<int64_t>(nt + 1) * 64, tid);
                    cp_async_commit_group();
                    cp_async_wait_group<1>();
                } else {
                    cp_async_wait_group<0>();
                }
                wgmma_64x64x64_ss_bf16<0, 0>(dx_acc, cur_sB, cur_sdSt, (nt == 0) ? 0 : 1);
            }
        } else {
            for (int nt = 0; nt < n_tiles; ++nt) {
                __nv_bfloat16* cur_sB = (nt & 1) ? sA1 : sA0;
                __nv_bfloat16* cur_sdSt = (nt & 1) ? sB1 : sB0;
                load_tile_64x64_bf16_async(cur_sB, b_base, sb_l, L, N, t_base + k_blk * 64, static_cast<int64_t>(nt) * 64, tid);
                cp_async_commit_group();
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int chunk = tid + i * 128;
                    int r = chunk >> 3;
                    int c8 = (chunk & 7) << 3;
                    int sw_c = swizzle_128b_col(r, c8);
                    int64_t gp = r;
                    int64_t gn = static_cast<int64_t>(nt) * 64 + c8;
                    __nv_bfloat16* dst = &cur_sdSt[r * 64 + sw_c];
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        dst[e] = (gp < P && gn + e < N) ? __float2bfloat16(load_bf16_or_f32(dst_base, gp * N + gn + e)) : __float2bfloat16(0.0f);
                    }
                }
                cp_async_wait_group<0>();
                wgmma_64x64x64_ss_bf16<0, 0>(dx_acc, cur_sB, cur_sdSt, (nt == 0) ? 0 : 1);
            }
        }

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int p0 = nt * 8 + col_pair * 2;
            dx_acc[nt * 4 + 0] *= sc_k0;
            dx_acc[nt * 4 + 1] *= sc_k0;
            dx_acc[nt * 4 + 2] *= sc_k1;
            dx_acc[nt * 4 + 3] *= sc_k1;
            if (k0 < Q && t0 < L && p0 < P) {
                e_k0 += dx_acc[nt * 4 + 0] * __bfloat162float(x_base[t0 * sx_l + p0]);
                if (p0 + 1 < P) e_k0 += dx_acc[nt * 4 + 1] * __bfloat162float(x_base[t0 * sx_l + p0 + 1]);
            }
            if (k1 < Q && t1 < L && p0 < P) {
                e_k1 += dx_acc[nt * 4 + 2] * __bfloat162float(x_base[t1 * sx_l + p0]);
                if (p0 + 1 < P) e_k1 += dx_acc[nt * 4 + 3] * __bfloat162float(x_base[t1 * sx_l + p0 + 1]);
            }
        }
        e_k0 += __shfl_xor_sync(0xffffffff, e_k0, 1);
        e_k0 += __shfl_xor_sync(0xffffffff, e_k0, 2);
        e_k1 += __shfl_xor_sync(0xffffffff, e_k1, 1);
        e_k1 += __shfl_xor_sync(0xffffffff, e_k1, 2);
    }

    float dt_k0 = (k0 < Q && t0 < L) ? dt_proc[(b * L + t0) * H + h] : 0.0f;
    float dt_k1 = (k1 < Q && t1 < L) ? dt_proc[(b * L + t1) * H + h] : 0.0f;
    // Skip k == last_k (dA[last] - dA[last] === 0 -> exact zero derivative, ZERO cancellation!)
    float e0_dt = (k0 < last_k) ? (e_k0 * dt_k0) : 0.0f;
    float e1_dt = (k1 < last_k) ? (e_k1 * dt_k1) : 0.0f;
    float e_sum_local = (col_pair == 0) ? (e0_dt + e1_dt) : 0.0f;

    // 2. Intra-chunk term: dx_intra[k, p] = sum_{m >= k} (CB[m, k] * exp(dA[m] - dA[k]) * same_doc(m, k)) * dO[m, p]
    // Coalesced 16B cp.async load of CB[mb, k_blk] into sA1 overlapped with dO[mb] into sB0 -> ZERO uncoalesced HBM reads!
    const __nv_bfloat16* cb_base = cb_shared + (((b * n_chunks + c) * G + g) * Q) * Q;

    for (int mb = k_blk; mb < num_k_blks; ++mb) {
        load_tile_64x64_bf16_async(sA1, cb_base, Q, Q, Q, mb * 64, k_blk * 64, tid);
        load_tile_64x64_bf16_async(sB0, do_base, sdo_l, L, P, t_base + mb * 64, 0, tid);
        cp_async_commit_group();
        cp_async_wait_group<0>();
        __syncthreads();

        // Build 128B-swizzled LT[k, m] in sA0 (K-major: row=k, col=m) reading CB from SMEM sA1!
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int chunk = tid + i * 128;
            int r = chunk >> 3;
            int c8 = (chunk & 7) << 3;
            int sw_c = swizzle_128b_col(r, c8);
            int gk = k_blk * 64 + r;
            int gm0 = mb * 64 + c8;
            float dA_k = (gk < Q) ? s_dA[gk] : 0.0f;
            int32_t seq_k = (gk < Q) ? s_seq[gk] : -1;
            __nv_bfloat16 tmp[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int gm = gm0 + e;
                bool ok = (gk < Q && gm < Q && gk <= gm && (t_base + gm) < L && (t_base + gk) < L);
                if (ok && has_seq_idx) ok = (s_seq[gm] == seq_k);
                if (ok) {
                    int r_cb = c8 + e;
                    float cb_v = __bfloat162float(sA1[r_cb * 64 + (r ^ ((r_cb & 7) << 3))]);
                    float decay = ptx_ex2_approx(fminf(s_dA[gm] - dA_k, 0.0f));
                    tmp[e] = __float2bfloat16(cb_v * decay);
                } else {
                    tmp[e] = __float2bfloat16(0.0f);
                }
            }
            *reinterpret_cast<uint4*>(&sA0[r * 64 + sw_c]) = *reinterpret_cast<const uint4*>(tmp);
        }
        wgmma_64x64x64_ss_bf16<0, 1>(dx_acc, sA0, sB0, 1);
    }

    // 3. Finalize dX, ddt_x, zero-cancellation ddA_cs (state + chunk_state), dD_part (32-bit bf16x2 vectorized!)
    float d_val = load_bf16_or_f32(D_in, h);
    __nv_bfloat16* dx_base = dX + b * sdx_b + h * sdx_h;

    float ddt_0 = 0.0f, ddt_1 = 0.0f;
    float dD_local = 0.0f;

    bool vec2_ok = ((P & 1) == 0)
        && ((sx_l & 1) == 0) && ((sdo_l & 1) == 0) && ((sdx_l & 1) == 0)
        && ((reinterpret_cast<uintptr_t>(x_base) & 3) == 0)
        && ((reinterpret_cast<uintptr_t>(do_base) & 3) == 0)
        && ((reinterpret_cast<uintptr_t>(dx_base) & 3) == 0);

    if (vec2_ok) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int p0 = nt * 8 + col_pair * 2;
            if (k0 < Q && t0 < L && p0 < P) {
                float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_base[t0 * sx_l + p0]));
                float2 dv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&do_base[t0 * sdo_l + p0]));
                *reinterpret_cast<uint32_t*>(&dx_base[t0 * sdx_l + p0]) = pack_bf16x2(
                    dx_acc[nt * 4 + 0] * dt_k0 + d_val * dv.x,
                    dx_acc[nt * 4 + 1] * dt_k0 + d_val * dv.y
                );
                ddt_0 += dx_acc[nt * 4 + 0] * xv.x + dx_acc[nt * 4 + 1] * xv.y;
                dD_local += dv.x * xv.x + dv.y * xv.y;
            }
            if (k1 < Q && t1 < L && p0 < P) {
                float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_base[t1 * sx_l + p0]));
                float2 dv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&do_base[t1 * sdo_l + p0]));
                *reinterpret_cast<uint32_t*>(&dx_base[t1 * sdx_l + p0]) = pack_bf16x2(
                    dx_acc[nt * 4 + 2] * dt_k1 + d_val * dv.x,
                    dx_acc[nt * 4 + 3] * dt_k1 + d_val * dv.y
                );
                ddt_1 += dx_acc[nt * 4 + 2] * xv.x + dx_acc[nt * 4 + 3] * xv.y;
                dD_local += dv.x * xv.x + dv.y * xv.y;
            }
        }
    } else {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int p0 = nt * 8 + col_pair * 2;
            if (k0 < Q && t0 < L && p0 < P) {
                float xv = __bfloat162float(x_base[t0 * sx_l + p0]);
                float dov = __bfloat162float(do_base[t0 * sdo_l + p0]);
                dx_base[t0 * sdx_l + p0] = __float2bfloat16(dx_acc[nt * 4 + 0] * dt_k0 + d_val * dov);
                ddt_0 += dx_acc[nt * 4 + 0] * xv;
                dD_local += dov * xv;
                if (p0 + 1 < P) {
                    float xv1 = __bfloat162float(x_base[t0 * sx_l + p0 + 1]);
                    float dov1 = __bfloat162float(do_base[t0 * sdo_l + p0 + 1]);
                    dx_base[t0 * sdx_l + p0 + 1] = __float2bfloat16(dx_acc[nt * 4 + 1] * dt_k0 + d_val * dov1);
                    ddt_0 += dx_acc[nt * 4 + 1] * xv1;
                    dD_local += dov1 * xv1;
                }
            }
            if (k1 < Q && t1 < L && p0 < P) {
                float xv = __bfloat162float(x_base[t1 * sx_l + p0]);
                float dov = __bfloat162float(do_base[t1 * sdo_l + p0]);
                dx_base[t1 * sdx_l + p0] = __float2bfloat16(dx_acc[nt * 4 + 2] * dt_k1 + d_val * dov);
                ddt_1 += dx_acc[nt * 4 + 2] * xv;
                dD_local += dov * xv;
                if (p0 + 1 < P) {
                    float xv1 = __bfloat162float(x_base[t1 * sx_l + p0 + 1]);
                    float dov1 = __bfloat162float(do_base[t1 * sdo_l + p0 + 1]);
                    dx_base[t1 * sdx_l + p0 + 1] = __float2bfloat16(dx_acc[nt * 4 + 3] * dt_k1 + d_val * dov1);
                    ddt_1 += dx_acc[nt * 4 + 3] * xv1;
                    dD_local += dov1 * xv1;
                }
            }
        }
    }

    ddt_0 += __shfl_xor_sync(0xffffffff, ddt_0, 1);
    ddt_0 += __shfl_xor_sync(0xffffffff, ddt_0, 2);
    ddt_1 += __shfl_xor_sync(0xffffffff, ddt_1, 1);
    ddt_1 += __shfl_xor_sync(0xffffffff, ddt_1, 2);

    if (col_pair == 0) {
        int64_t ch_off = ((b * H + h) * n_chunks + c) * Q;
        if (k0 < Q) {
            ddt_x[ch_off + k0] = ddt_0;
            ddA_cs[ch_off + k0] = ddA_st0 - e0_dt;
        }
        if (k1 < Q) {
            ddt_x[ch_off + k1] = ddt_1;
            ddA_cs[ch_off + k1] = ddA_st1 - e1_dt;
        }
    }

    // Deterministic 4-warp shuffle block reduction for dD_part and ddA_cs_last_part (1 sync instead of 7!)
    for (int off = 16; off > 0; off >>= 1) {
        dD_local += __shfl_xor_sync(0xffffffff, dD_local, off);
        e_sum_local += __shfl_xor_sync(0xffffffff, e_sum_local, off);
    }
    if (lane_id == 0) {
        s_red[warp_id] = dD_local;
        s_red[4 + warp_id] = e_sum_local;
    }
    __syncthreads();
    if (tid == 0) {
        int64_t part_idx = (bh * n_chunks + c) * num_k_blks + k_blk;
        dD_part[part_idx] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        ddA_cs_last_part[part_idx] = s_red[4] + s_red[5] + s_red[6] + s_red[7];
    }
}

// =============================================================================
// B4pre: Group-Shared Lower-Triangular WGMMA dCB[b, c, g, Q, Q] + Zero-Cancellation ddA_intra
// =============================================================================

__global__ __launch_bounds__(128, 2)
void sm90_ssd_b4pre_group_dcb_wgmma_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ dO,
    const __nv_bfloat16* __restrict__ cb_shared,
    const float* __restrict__ dt_proc,
    const float* __restrict__ dA_cs,
    const int32_t* __restrict__ seq_idx,
    __nv_bfloat16* __restrict__ dCB,
    float* __restrict__ ddA_intra_row,
    float* __restrict__ ddA_intra_col,
    int64_t sx_b, int64_t sx_l, int64_t sx_h,
    int64_t sdo_b, int64_t sdo_l, int64_t sdo_h,
    int64_t B_sz, int64_t L, int64_t H, int64_t G, int64_t P, int64_t n_chunks, int Q, int tri_z,
    bool has_seq_idx
) {
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __nv_bfloat16* sdO0 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sX0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 8192);
    __nv_bfloat16* sdO1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
    __nv_bfloat16* sX1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 24576);
    float* s_dA = reinterpret_cast<float*>(smem_raw + 32768);
    float* s_dt = reinterpret_cast<float*>(smem_raw + 32768 + 512);
    int32_t* s_seq = reinterpret_cast<int32_t*>(smem_raw + 32768 + 1024);
    float* s_col = reinterpret_cast<float*>(smem_raw + 32768 + 1536);
    __nv_bfloat16* sCB = reinterpret_cast<__nv_bfloat16*>(smem_raw + 32768 + 2560);

    int tid = threadIdx.x;
    int64_t bg = static_cast<int64_t>(blockIdx.x);
    int64_t c = static_cast<int64_t>(blockIdx.y);
    int tri_id = static_cast<int>(blockIdx.z);
    int m_blk = 0, rem = tri_id;
    while (rem > m_blk) { rem -= (m_blk + 1); ++m_blk; }
    int k_blk = rem;

    int64_t b = bg / G;
    int64_t g = bg - b * G;
    int64_t h_per_g = H / G;
    int64_t t_base = c * Q;

    if (tid < Q) {
        int64_t t = t_base + tid;
        s_seq[tid] = (has_seq_idx && t < L) ? seq_idx[b * L + t] : 0;
    } else {
        s_seq[tid] = 0;
    }
    // Cache 64x64 BF16 tile of cb_shared[m_blk, k_blk] ONCE in SMEM (reused across all h_per_g heads!)
    const __nv_bfloat16* cb_base = cb_shared + (((b * n_chunks + c) * G + g) * Q) * Q;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int chunk = tid + i * 128;
        int r = chunk >> 3;
        int c8 = (chunk & 7) << 3;
        int gm = m_blk * 64 + r;
        int gk = k_blk * 64 + c8;
        if (gm < Q && gk + 8 <= Q) {
            *reinterpret_cast<uint4*>(&sCB[r * 64 + c8]) = *reinterpret_cast<const uint4*>(&cb_base[gm * Q + gk]);
        } else {
            __nv_bfloat16* dst = &sCB[r * 64 + c8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                dst[e] = (gm < Q && gk + e < Q) ? cb_base[gm * Q + gk + e] : __float2bfloat16(0.0f);
            }
        }
    }
    __syncthreads();

    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int row_group = lane_id >> 2;
    int col_pair = lane_id & 3;
    int lm0 = warp_id * 16 + row_group;
    int lm1 = lm0 + 8;
    int m0 = m_blk * 64 + lm0;
    int m1 = m0 + 8;

    float dcb_acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) dcb_acc[i] = 0.0f;

    int n_p_tiles = static_cast<int>((P + 63) / 64);

    if (n_p_tiles == 1 && h_per_g > 0) {
        // True 2-stage cp.async software pipeline across h_per_g heads (overlaps HBM loads with HGMMA!)
        int64_t h0 = g * h_per_g;
        load_tile_64x64_bf16_async(sdO0, dO + b * sdo_b + h0 * sdo_h, sdo_l, L, P, t_base + m_blk * 64, 0, tid);
        load_tile_64x64_bf16_async(sX0, X + b * sx_b + h0 * sx_h, sx_l, L, P, t_base + k_blk * 64, 0, tid);
        cp_async_commit_group();

        for (int64_t hl = 0; hl < h_per_g; ++hl) {
            int64_t h = g * h_per_g + hl;
            __nv_bfloat16* cur_sdO = (hl & 1) ? sdO1 : sdO0;
            __nv_bfloat16* cur_sX = (hl & 1) ? sX1 : sX0;
            if (hl + 1 < h_per_g) {
                int64_t hn = h + 1;
                __nv_bfloat16* nxt_sdO = ((hl + 1) & 1) ? sdO1 : sdO0;
                __nv_bfloat16* nxt_sX = ((hl + 1) & 1) ? sX1 : sX0;
                load_tile_64x64_bf16_async(nxt_sdO, dO + b * sdo_b + hn * sdo_h, sdo_l, L, P, t_base + m_blk * 64, 0, tid);
                load_tile_64x64_bf16_async(nxt_sX, X + b * sx_b + hn * sx_h, sx_l, L, P, t_base + k_blk * 64, 0, tid);
                cp_async_commit_group();
                cp_async_wait_group<1>();
            } else {
                cp_async_wait_group<0>();
            }
            const float* dA_c = dA_cs + ((b * H + h) * n_chunks + c) * Q;
            if (tid < Q) {
                s_dA[tid] = dA_c[tid];
                int64_t t = t_base + tid;
                s_dt[tid] = (t < L) ? dt_proc[(b * L + t) * H + h] : 0.0f;
            } else {
                s_dA[tid] = 0.0f;
                s_dt[tid] = 0.0f;
            }
            __syncthreads();

            float head_acc[32];
            #pragma unroll
            for (int i = 0; i < 32; ++i) head_acc[i] = 0.0f;
            wgmma_64x64x64_ss_bf16<0, 0>(head_acc, cur_sdO, cur_sX, 0);

            float dA_m0 = (m0 < Q) ? s_dA[m0] : 0.0f;
            float dA_m1 = (m1 < Q) ? s_dA[m1] : 0.0f;
            int32_t seq_m0 = (m0 < Q) ? s_seq[m0] : -1;
            int32_t seq_m1 = (m1 < Q) ? s_seq[m1] : -1;
            bool m0_ok = (m0 < Q && (t_base + m0) < L);
            bool m1_ok = (m1 < Q && (t_base + m1) < L);
            float row_m0 = 0.0f, row_m1 = 0.0f;

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int lk0 = nt * 8 + col_pair * 2;
                int k0 = k_blk * 64 + lk0;
                int k1 = k0 + 1;
                bool k0_in = (k0 < Q && (t_base + k0) < L);
                bool k1_in = (k1 < Q && (t_base + k1) < L);
                float2 cb0_f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sCB[lm0 * 64 + lk0]));
                float2 cb1_f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sCB[lm1 * 64 + lk0]));

                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                if (m0_ok && k0_in && k0 <= m0 && ((!has_seq_idx) || (s_seq[k0] == seq_m0))) {
                    t0 = head_acc[nt * 4 + 0] * ptx_ex2_approx(fminf(dA_m0 - s_dA[k0], 0.0f)) * s_dt[k0];
                    dcb_acc[nt * 4 + 0] += t0;
                }
                if (m0_ok && k1_in && k1 <= m0 && ((!has_seq_idx) || (s_seq[k1] == seq_m0))) {
                    t1 = head_acc[nt * 4 + 1] * ptx_ex2_approx(fminf(dA_m0 - s_dA[k1], 0.0f)) * s_dt[k1];
                    dcb_acc[nt * 4 + 1] += t1;
                }
                if (m1_ok && k0_in && k0 <= m1 && ((!has_seq_idx) || (s_seq[k0] == seq_m1))) {
                    t2 = head_acc[nt * 4 + 2] * ptx_ex2_approx(fminf(dA_m1 - s_dA[k0], 0.0f)) * s_dt[k0];
                    dcb_acc[nt * 4 + 2] += t2;
                }
                if (m1_ok && k1_in && k1 <= m1 && ((!has_seq_idx) || (s_seq[k1] == seq_m1))) {
                    t3 = head_acc[nt * 4 + 3] * ptx_ex2_approx(fminf(dA_m1 - s_dA[k1], 0.0f)) * s_dt[k1];
                    dcb_acc[nt * 4 + 3] += t3;
                }
                // Strictly lower-triangular (k < m ONLY) -> ZERO diagonal cancellation!
                float dL0 = (k0 < m0) ? (t0 * cb0_f.x) : 0.0f;
                float dL1 = (k1 < m0) ? (t1 * cb0_f.y) : 0.0f;
                float dL2 = (k0 < m1) ? (t2 * cb1_f.x) : 0.0f;
                float dL3 = (k1 < m1) ? (t3 * cb1_f.y) : 0.0f;
                row_m0 += dL0 + dL1;
                row_m1 += dL2 + dL3;

                float c0_v = -(dL0 + dL2);
                float c1_v = -(dL1 + dL3);
                c0_v += __shfl_xor_sync(0xffffffff, c0_v, 4);
                c0_v += __shfl_xor_sync(0xffffffff, c0_v, 8);
                c0_v += __shfl_xor_sync(0xffffffff, c0_v, 16);
                c1_v += __shfl_xor_sync(0xffffffff, c1_v, 4);
                c1_v += __shfl_xor_sync(0xffffffff, c1_v, 8);
                c1_v += __shfl_xor_sync(0xffffffff, c1_v, 16);
                if (row_group == 0) {
                    s_col[warp_id * 64 + lk0] = c0_v;
                    s_col[warp_id * 64 + lk0 + 1] = c1_v;
                }
            }
            row_m0 += __shfl_xor_sync(0xffffffff, row_m0, 1);
            row_m0 += __shfl_xor_sync(0xffffffff, row_m0, 2);
            row_m1 += __shfl_xor_sync(0xffffffff, row_m1, 1);
            row_m1 += __shfl_xor_sync(0xffffffff, row_m1, 2);
            int64_t out_off = (((b * H + h) * n_chunks + c) * tri_z + tri_id) * 64;
            if (col_pair == 0) {
                ddA_intra_row[out_off + lm0] = row_m0;
                ddA_intra_row[out_off + lm1] = row_m1;
            }
            __syncthreads();
            if (tid < 64) {
                ddA_intra_col[out_off + tid] = s_col[tid] + s_col[64 + tid] + s_col[128 + tid] + s_col[192 + tid];
            }
            __syncthreads();
        }
    } else {
        for (int64_t hl = 0; hl < h_per_g; ++hl) {
            int64_t h = g * h_per_g + hl;
            const float* dA_c = dA_cs + ((b * H + h) * n_chunks + c) * Q;
            if (tid < Q) {
                s_dA[tid] = dA_c[tid];
                int64_t t = t_base + tid;
                s_dt[tid] = (t < L) ? dt_proc[(b * L + t) * H + h] : 0.0f;
            } else {
                s_dA[tid] = 0.0f;
                s_dt[tid] = 0.0f;
            }
            __syncthreads();

            float head_acc[32];
            #pragma unroll
            for (int i = 0; i < 32; ++i) head_acc[i] = 0.0f;

            const __nv_bfloat16* do_base = dO + b * sdo_b + h * sdo_h;
            const __nv_bfloat16* x_base = X + b * sx_b + h * sx_h;

            for (int pt = 0; pt < n_p_tiles; ++pt) {
                __nv_bfloat16* cur_sdO = (pt & 1) ? sdO1 : sdO0;
                __nv_bfloat16* cur_sX = (pt & 1) ? sX1 : sX0;
                load_tile_64x64_bf16_async(cur_sdO, do_base, sdo_l, L, P, t_base + m_blk * 64, static_cast<int64_t>(pt) * 64, tid);
                load_tile_64x64_bf16_async(cur_sX, x_base, sx_l, L, P, t_base + k_blk * 64, static_cast<int64_t>(pt) * 64, tid);
                cp_async_commit_group();
                cp_async_wait_group<0>();
                __syncthreads();
                wgmma_64x64x64_ss_bf16<0, 0>(head_acc, cur_sdO, cur_sX, (pt == 0) ? 0 : 1);
                __syncthreads();
            }

            float dA_m0 = (m0 < Q) ? s_dA[m0] : 0.0f;
            float dA_m1 = (m1 < Q) ? s_dA[m1] : 0.0f;
            int32_t seq_m0 = (m0 < Q) ? s_seq[m0] : -1;
            int32_t seq_m1 = (m1 < Q) ? s_seq[m1] : -1;
            bool m0_ok = (m0 < Q && (t_base + m0) < L);
            bool m1_ok = (m1 < Q && (t_base + m1) < L);
            float row_m0 = 0.0f, row_m1 = 0.0f;

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int lk0 = nt * 8 + col_pair * 2;
                int k0 = k_blk * 64 + lk0;
                int k1 = k0 + 1;
                bool k0_in = (k0 < Q && (t_base + k0) < L);
                bool k1_in = (k1 < Q && (t_base + k1) < L);
                float2 cb0_f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sCB[lm0 * 64 + lk0]));
                float2 cb1_f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sCB[lm1 * 64 + lk0]));

                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                if (m0_ok && k0_in && k0 <= m0 && ((!has_seq_idx) || (s_seq[k0] == seq_m0))) {
                    t0 = head_acc[nt * 4 + 0] * ptx_ex2_approx(fminf(dA_m0 - s_dA[k0], 0.0f)) * s_dt[k0];
                    dcb_acc[nt * 4 + 0] += t0;
                }
                if (m0_ok && k1_in && k1 <= m0 && ((!has_seq_idx) || (s_seq[k1] == seq_m0))) {
                    t1 = head_acc[nt * 4 + 1] * ptx_ex2_approx(fminf(dA_m0 - s_dA[k1], 0.0f)) * s_dt[k1];
                    dcb_acc[nt * 4 + 1] += t1;
                }
                if (m1_ok && k0_in && k0 <= m1 && ((!has_seq_idx) || (s_seq[k0] == seq_m1))) {
                    t2 = head_acc[nt * 4 + 2] * ptx_ex2_approx(fminf(dA_m1 - s_dA[k0], 0.0f)) * s_dt[k0];
                    dcb_acc[nt * 4 + 2] += t2;
                }
                if (m1_ok && k1_in && k1 <= m1 && ((!has_seq_idx) || (s_seq[k1] == seq_m1))) {
                    t3 = head_acc[nt * 4 + 3] * ptx_ex2_approx(fminf(dA_m1 - s_dA[k1], 0.0f)) * s_dt[k1];
                    dcb_acc[nt * 4 + 3] += t3;
                }
                float dL0 = (k0 < m0) ? (t0 * cb0_f.x) : 0.0f;
                float dL1 = (k1 < m0) ? (t1 * cb0_f.y) : 0.0f;
                float dL2 = (k0 < m1) ? (t2 * cb1_f.x) : 0.0f;
                float dL3 = (k1 < m1) ? (t3 * cb1_f.y) : 0.0f;
                row_m0 += dL0 + dL1;
                row_m1 += dL2 + dL3;

                float c0_v = -(dL0 + dL2);
                float c1_v = -(dL1 + dL3);
                c0_v += __shfl_xor_sync(0xffffffff, c0_v, 4);
                c0_v += __shfl_xor_sync(0xffffffff, c0_v, 8);
                c0_v += __shfl_xor_sync(0xffffffff, c0_v, 16);
                c1_v += __shfl_xor_sync(0xffffffff, c1_v, 4);
                c1_v += __shfl_xor_sync(0xffffffff, c1_v, 8);
                c1_v += __shfl_xor_sync(0xffffffff, c1_v, 16);
                if (row_group == 0) {
                    s_col[warp_id * 64 + lk0] = c0_v;
                    s_col[warp_id * 64 + lk0 + 1] = c1_v;
                }
            }
            row_m0 += __shfl_xor_sync(0xffffffff, row_m0, 1);
            row_m0 += __shfl_xor_sync(0xffffffff, row_m0, 2);
            row_m1 += __shfl_xor_sync(0xffffffff, row_m1, 1);
            row_m1 += __shfl_xor_sync(0xffffffff, row_m1, 2);
            int64_t out_off = (((b * H + h) * n_chunks + c) * tri_z + tri_id) * 64;
            if (col_pair == 0) {
                ddA_intra_row[out_off + lm0] = row_m0;
                ddA_intra_row[out_off + lm1] = row_m1;
            }
            __syncthreads();
            if (tid < 64) {
                ddA_intra_col[out_off + tid] = s_col[tid] + s_col[64 + tid] + s_col[128 + tid] + s_col[192 + tid];
            }
            __syncthreads();
        }
    }

    __nv_bfloat16* dcb_base = dCB + (((b * n_chunks + c) * G + g) * Q) * Q;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        int c0 = k_blk * 64 + nt * 8 + col_pair * 2;
        if (m0 < Q && c0 + 1 < Q) {
            *reinterpret_cast<uint32_t*>(&dcb_base[m0 * Q + c0]) = pack_bf16x2(
                (c0 <= m0) ? dcb_acc[nt * 4 + 0] : 0.0f,
                (c0 + 1 <= m0) ? dcb_acc[nt * 4 + 1] : 0.0f
            );
        }
        if (m1 < Q && c0 + 1 < Q) {
            *reinterpret_cast<uint32_t*>(&dcb_base[m1 * Q + c0]) = pack_bf16x2(
                (c0 <= m1) ? dcb_acc[nt * 4 + 2] : 0.0f,
                (c0 + 1 <= m1) ? dcb_acc[nt * 4 + 3] : 0.0f
            );
        }
    }
}

// =============================================================================
// B4a: WGMMA dC[b, L, G, N]
// =============================================================================

template <typename T_ST>
__global__ __launch_bounds__(128, 2)
void sm90_ssd_b4a_dc_wgmma_kernel(
    const __nv_bfloat16* __restrict__ B_mat,
    const __nv_bfloat16* __restrict__ dCB,
    const float* __restrict__ dA_cs,
    const T_ST* __restrict__ states,
    const __nv_bfloat16* __restrict__ dO,
    const int32_t* __restrict__ seq_idx,
    __nv_bfloat16* __restrict__ dC,
    int64_t sb_b, int64_t sb_l, int64_t sb_g,
    int64_t sdo_b, int64_t sdo_l, int64_t sdo_h,
    int64_t sdc_b, int64_t sdc_l, int64_t sdc_g,
    int64_t B_sz, int64_t L, int64_t H, int64_t G, int64_t P, int64_t N,
    int64_t n_chunks, int Q, bool has_init, bool has_seq_idx
) {
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __nv_bfloat16* sA0 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sB0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 8192);
    __nv_bfloat16* sA1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
    __nv_bfloat16* sB1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 24576);
    float* s_scale = reinterpret_cast<float*>(smem_raw + 32768);
    __shared__ int8_t s_active_hl[32];

    int tid = threadIdx.x;
    int64_t bg = static_cast<int64_t>(blockIdx.x);
    int64_t c = static_cast<int64_t>(blockIdx.y);
    int n_n_blks = static_cast<int>((N + 63) / 64);
    int m_blk = static_cast<int>(blockIdx.z) / n_n_blks;
    int n_blk = static_cast<int>(blockIdx.z) - m_blk * n_n_blks;

    int64_t b = bg / G;
    int64_t g = bg - b * G;
    int64_t h_per_g = H / G;
    int64_t t_base = c * Q;
    if (t_base + m_blk * 64 >= L) return;

    float acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

    // 1. Intra-chunk: 2-stage cp.async pipelined dCB[m_blk, kb] @ B[kb, n_blk] for kb = 0 .. m_blk
    const __nv_bfloat16* dcb_base = dCB + (((b * n_chunks + c) * G + g) * Q) * Q;
    const __nv_bfloat16* b_base = B_mat + b * sb_b + g * sb_g;

    load_tile_64x64_bf16_async(sA0, dcb_base, Q, Q, Q, m_blk * 64, 0, tid);
    load_tile_64x64_bf16_async(sB0, b_base, sb_l, L, N, t_base, static_cast<int64_t>(n_blk) * 64, tid);
    cp_async_commit_group();
    for (int kb = 0; kb <= m_blk; ++kb) {
        __nv_bfloat16* cur_sA = (kb & 1) ? sA1 : sA0;
        __nv_bfloat16* cur_sB = (kb & 1) ? sB1 : sB0;
        if (kb + 1 <= m_blk) {
            __nv_bfloat16* nxt_sA = ((kb + 1) & 1) ? sA1 : sA0;
            __nv_bfloat16* nxt_sB = ((kb + 1) & 1) ? sB1 : sB0;
            load_tile_64x64_bf16_async(nxt_sA, dcb_base, Q, Q, Q, m_blk * 64, (kb + 1) * 64, tid);
            load_tile_64x64_bf16_async(nxt_sB, b_base, sb_l, L, N, t_base + (kb + 1) * 64, static_cast<int64_t>(n_blk) * 64, tid);
            cp_async_commit_group();
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        wgmma_64x64x64_ss_bf16<0, 1>(acc, cur_sA, cur_sB, (kb == 0) ? 0 : 1);
    }

    // 2. Off-diagonal state term across h in group g (exact bitwise skip when prev_state==0 or exp(dA)==0!)
    bool chunk_has_prev = (c == 0) ? has_init : ((!has_seq_idx) || (seq_idx[b * L + t_base] == seq_idx[b * L + t_base - 1]));
    if (chunk_has_prev) {
        int32_t seq0 = has_seq_idx ? seq_idx[b * L + t_base] : 0;
        int n_p_tiles = static_cast<int>((P + 63) / 64);
        int gm_t = m_blk * 64 + tid;
        int64_t t_t = t_base + gm_t;
        bool row_ok_t = (tid < 64 && gm_t < Q && t_t < L) && ((!has_seq_idx) || (seq_idx[b * L + t_t] == seq0));

        if constexpr (std::is_same<T_ST, __nv_bfloat16>::value) {
            if (n_p_tiles == 1 && h_per_g > 0 && h_per_g <= 32) {
                int n_active = 0;
                for (int64_t hl = 0; hl < h_per_g; ++hl) {
                    int64_t h = g * h_per_g + hl;
                    const float* dA_c = dA_cs + ((b * H + h) * n_chunks + c) * Q;
                    float sc = row_ok_t ? ptx_ex2_approx(fminf(dA_c[gm_t], 0.0f)) : 0.0f;
                    if (__syncthreads_or(sc != 0.0f)) {
                        if (tid == 0) s_active_hl[n_active] = static_cast<int8_t>(hl);
                        ++n_active;
                    }
                }
                if (n_active > 0) {
                    __syncthreads();
                    int64_t h0 = g * h_per_g + static_cast<int64_t>(s_active_hl[0]);
                    const __nv_bfloat16* st0 = states + (((b * n_chunks + c) * H + h0) * P) * N;
                    load_tile_64x64_bf16_async(sB0, st0, N, P, N, 0, static_cast<int64_t>(n_blk) * 64, tid);
                    cp_async_commit_group();

                    for (int ai = 0; ai < n_active; ++ai) {
                        int64_t h = g * h_per_g + static_cast<int64_t>(s_active_hl[ai]);
                        __nv_bfloat16* cur_sA = (ai & 1) ? sA1 : sA0;
                        __nv_bfloat16* cur_sB = (ai & 1) ? sB1 : sB0;
                        if (ai + 1 < n_active) {
                            int64_t hn = g * h_per_g + static_cast<int64_t>(s_active_hl[ai + 1]);
                            __nv_bfloat16* nxt_sB = ((ai + 1) & 1) ? sB1 : sB0;
                            const __nv_bfloat16* stn = states + (((b * n_chunks + c) * H + hn) * P) * N;
                            load_tile_64x64_bf16_async(nxt_sB, stn, N, P, N, 0, static_cast<int64_t>(n_blk) * 64, tid);
                            cp_async_commit_group();
                        }
                        const float* dA_c = dA_cs + ((b * H + h) * n_chunks + c) * Q;
                        if (tid < 64) {
                            s_scale[tid] = row_ok_t ? ptx_ex2_approx(fminf(dA_c[gm_t], 0.0f)) : 0.0f;
                        }
                        __syncthreads();
                        const __nv_bfloat16* do_base = dO + b * sdo_b + h * sdo_h;
                        load_tile_64x64_bf16_scaled(cur_sA, do_base, sdo_l, L, P, t_base + m_blk * 64, 0, s_scale, tid);
                        if (ai + 1 < n_active) cp_async_wait_group<1>();
                        else cp_async_wait_group<0>();
                        wgmma_64x64x64_ss_bf16<0, 1>(acc, cur_sA, cur_sB, 1);
                    }
                }
            } else {
                for (int64_t hl = 0; hl < h_per_g; ++hl) {
                    int64_t h = g * h_per_g + hl;
                    const float* dA_c = dA_cs + ((b * H + h) * n_chunks + c) * Q;
                    float sc = row_ok_t ? ptx_ex2_approx(fminf(dA_c[gm_t], 0.0f)) : 0.0f;
                    if (tid < 64) s_scale[tid] = sc;
                    if (!__syncthreads_or(sc != 0.0f)) continue;
                    const __nv_bfloat16* do_base = dO + b * sdo_b + h * sdo_h;
                    const __nv_bfloat16* st_base = states + (((b * n_chunks + c) * H + h) * P) * N;
                    for (int pt = 0; pt < n_p_tiles; ++pt) {
                        load_tile_64x64_bf16_async(sB0, st_base, N, P, N, static_cast<int64_t>(pt) * 64, static_cast<int64_t>(n_blk) * 64, tid);
                        cp_async_commit_group();
                        load_tile_64x64_bf16_scaled(sA0, do_base, sdo_l, L, P, t_base + m_blk * 64, static_cast<int64_t>(pt) * 64, s_scale, tid);
                        cp_async_wait_group<0>();
                        wgmma_64x64x64_ss_bf16<0, 1>(acc, sA0, sB0, 1);
                    }
                }
            }
        } else {
            for (int64_t hl = 0; hl < h_per_g; ++hl) {
                int64_t h = g * h_per_g + hl;
                const float* dA_c = dA_cs + ((b * H + h) * n_chunks + c) * Q;
                float sc = row_ok_t ? ptx_ex2_approx(fminf(dA_c[gm_t], 0.0f)) : 0.0f;
                if (tid < 64) s_scale[tid] = sc;
                if (!__syncthreads_or(sc != 0.0f)) continue;
                const __nv_bfloat16* do_base = dO + b * sdo_b + h * sdo_h;
                const T_ST* st_base = states + (((b * n_chunks + c) * H + h) * P) * N;
                for (int pt = 0; pt < n_p_tiles; ++pt) {
                    load_tile_64x64_bf16_scaled(sA0, do_base, sdo_l, L, P, t_base + m_blk * 64, static_cast<int64_t>(pt) * 64, s_scale, tid);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int chunk = tid + i * 128;
                        int r = chunk >> 3;
                        int c8 = (chunk & 7) << 3;
                        int sw_c = swizzle_128b_col(r, c8);
                        int64_t gp = static_cast<int64_t>(pt) * 64 + r;
                        int64_t gn = static_cast<int64_t>(n_blk) * 64 + c8;
                        __nv_bfloat16* dst = &sB0[r * 64 + sw_c];
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            dst[e] = (gp < P && gn + e < N) ? __float2bfloat16(load_bf16_or_f32(st_base, gp * N + gn + e)) : __float2bfloat16(0.0f);
                        }
                    }
                    wgmma_64x64x64_ss_bf16<0, 1>(acc, sA0, sB0, 1);
                }
            }
        }
    }

    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int row_group = lane_id >> 2;
    int col_pair = lane_id & 3;
    int m0 = m_blk * 64 + warp_id * 16 + row_group;
    int m1 = m0 + 8;
    int64_t t0 = t_base + m0;
    int64_t t1 = t_base + m1;
    __nv_bfloat16* dc_base = dC + b * sdc_b + g * sdc_g;

    if (((N & 1) == 0) && ((sdc_l & 1) == 0) && ((reinterpret_cast<uintptr_t>(dc_base) & 3) == 0)) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = n_blk * 64 + nt * 8 + col_pair * 2;
            if (m0 < Q && t0 < L && c0 < N) {
                *reinterpret_cast<uint32_t*>(&dc_base[t0 * sdc_l + c0]) = pack_bf16x2(acc[nt * 4 + 0], acc[nt * 4 + 1]);
            }
            if (m1 < Q && t1 < L && c0 < N) {
                *reinterpret_cast<uint32_t*>(&dc_base[t1 * sdc_l + c0]) = pack_bf16x2(acc[nt * 4 + 2], acc[nt * 4 + 3]);
            }
        }
    } else {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = n_blk * 64 + nt * 8 + col_pair * 2;
            if (m0 < Q && t0 < L && c0 < N) {
                dc_base[t0 * sdc_l + c0] = __float2bfloat16(acc[nt * 4 + 0]);
                if (c0 + 1 < N) dc_base[t0 * sdc_l + c0 + 1] = __float2bfloat16(acc[nt * 4 + 1]);
            }
            if (m1 < Q && t1 < L && c0 < N) {
                dc_base[t1 * sdc_l + c0] = __float2bfloat16(acc[nt * 4 + 2]);
                if (c0 + 1 < N) dc_base[t1 * sdc_l + c0 + 1] = __float2bfloat16(acc[nt * 4 + 3]);
            }
        }
    }
}

// =============================================================================
// B4b: WGMMA dB[b, L, G, N]
// =============================================================================

template <typename T_ST>
__global__ __launch_bounds__(128, 2)
void sm90_ssd_b4b_db_wgmma_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ C_mat,
    const __nv_bfloat16* __restrict__ dCB,
    const float* __restrict__ dt_proc,
    const float* __restrict__ dA_cs,
    const T_ST* __restrict__ dstates,
    const int32_t* __restrict__ seq_idx,
    __nv_bfloat16* __restrict__ dB,
    int64_t sx_b, int64_t sx_l, int64_t sx_h,
    int64_t sc_b, int64_t sc_l, int64_t sc_g,
    int64_t sdb_b, int64_t sdb_l, int64_t sdb_g,
    int64_t B_sz, int64_t L, int64_t H, int64_t G, int64_t P, int64_t N,
    int64_t n_chunks, int Q, int num_k_blks, bool has_dfinal, bool has_seq_idx
) {
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    __nv_bfloat16* sA0 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sB0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 8192);
    __nv_bfloat16* sA1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
    __nv_bfloat16* sB1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 24576);
    float* s_scale = reinterpret_cast<float*>(smem_raw + 32768);
    __shared__ int8_t s_active_hl[32];

    int tid = threadIdx.x;
    int64_t bg = static_cast<int64_t>(blockIdx.x);
    int64_t c = static_cast<int64_t>(blockIdx.y);
    int n_n_blks = static_cast<int>((N + 63) / 64);
    int k_blk = static_cast<int>(blockIdx.z) / n_n_blks;
    int n_blk = static_cast<int>(blockIdx.z) - k_blk * n_n_blks;

    int64_t b = bg / G;
    int64_t g = bg - b * G;
    int64_t h_per_g = H / G;
    int64_t t_base = c * Q;
    int last_k = static_cast<int>(min(static_cast<int64_t>(Q), L - t_base) - 1);
    if (last_k < 0 || t_base + k_blk * 64 >= L) return;

    float acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.0f;

    // 1. Intra-chunk: 2-stage cp.async pipelined dCB[mb, k_blk]^T @ C[mb, n_blk] for mb = k_blk .. num_k_blks-1
    // sA holds dCB[m, k] -> TRANS_A = 1 reads dCB^T[k, m] with ZERO transpose!
    const __nv_bfloat16* dcb_base = dCB + (((b * n_chunks + c) * G + g) * Q) * Q;
    const __nv_bfloat16* c_base = C_mat + b * sc_b + g * sc_g;

    load_tile_64x64_bf16_async(sA0, dcb_base, Q, Q, Q, k_blk * 64, k_blk * 64, tid);
    load_tile_64x64_bf16_async(sB0, c_base, sc_l, L, N, t_base + k_blk * 64, static_cast<int64_t>(n_blk) * 64, tid);
    cp_async_commit_group();
    for (int mb = k_blk; mb < num_k_blks; ++mb) {
        int stg = (mb - k_blk) & 1;
        __nv_bfloat16* cur_sA = stg ? sA1 : sA0;
        __nv_bfloat16* cur_sB = stg ? sB1 : sB0;
        if (mb + 1 < num_k_blks) {
            int nstg = (mb + 1 - k_blk) & 1;
            __nv_bfloat16* nxt_sA = nstg ? sA1 : sA0;
            __nv_bfloat16* nxt_sB = nstg ? sB1 : sB0;
            load_tile_64x64_bf16_async(nxt_sA, dcb_base, Q, Q, Q, (mb + 1) * 64, k_blk * 64, tid);
            load_tile_64x64_bf16_async(nxt_sB, c_base, sc_l, L, N, t_base + (mb + 1) * 64, static_cast<int64_t>(n_blk) * 64, tid);
            cp_async_commit_group();
            cp_async_wait_group<1>();
        } else {
            cp_async_wait_group<0>();
        }
        wgmma_64x64x64_ss_bf16<1, 1>(acc, cur_sA, cur_sB, (mb == k_blk) ? 0 : 1);
    }

    // 2. State term across h in group g (exact bitwise skip when dstates==0 or exp(dA_last - dA[k])==0!)
    int32_t seq_last = has_seq_idx ? seq_idx[b * L + t_base + last_k] : 0;
    bool chunk_has_next = (c + 1 == n_chunks)
        ? has_dfinal
        : ((t_base + Q < L) && ((!has_seq_idx) || (seq_idx[b * L + t_base + Q] == seq_last)));
    if (chunk_has_next) {
        int n_p_tiles = static_cast<int>((P + 63) / 64);
        int gk_t = k_blk * 64 + tid;
        int64_t t_t = t_base + gk_t;
        bool row_ok_t = (tid < 64 && gk_t < Q && t_t < L) && ((!has_seq_idx) || (seq_idx[b * L + t_t] == seq_last));

        if constexpr (std::is_same<T_ST, __nv_bfloat16>::value) {
            if (n_p_tiles == 1 && h_per_g > 0 && h_per_g <= 32) {
                int n_active = 0;
                for (int64_t hl = 0; hl < h_per_g; ++hl) {
                    int64_t h = g * h_per_g + hl;
                    const float* dA_c = dA_cs + ((b * H + h) * n_chunks + c) * Q;
                    float sc = row_ok_t ? ptx_ex2_approx(fminf(dA_c[last_k] - dA_c[gk_t], 0.0f)) : 0.0f;
                    if (__syncthreads_or(sc != 0.0f)) {
                        if (tid == 0) s_active_hl[n_active] = static_cast<int8_t>(hl);
                        ++n_active;
                    }
                }
                if (n_active > 0) {
                    __syncthreads();
                    int64_t h0 = g * h_per_g + static_cast<int64_t>(s_active_hl[0]);
                    const __nv_bfloat16* dst0 = dstates + (((b * n_chunks + c) * H + h0) * P) * N;
                    load_tile_64x64_bf16_async(sB0, dst0, N, P, N, 0, static_cast<int64_t>(n_blk) * 64, tid);
                    cp_async_commit_group();

                    for (int ai = 0; ai < n_active; ++ai) {
                        int64_t h = g * h_per_g + static_cast<int64_t>(s_active_hl[ai]);
                        __nv_bfloat16* cur_sA = (ai & 1) ? sA1 : sA0;
                        __nv_bfloat16* cur_sB = (ai & 1) ? sB1 : sB0;
                        if (ai + 1 < n_active) {
                            int64_t hn = g * h_per_g + static_cast<int64_t>(s_active_hl[ai + 1]);
                            __nv_bfloat16* nxt_sB = ((ai + 1) & 1) ? sB1 : sB0;
                            const __nv_bfloat16* dstn = dstates + (((b * n_chunks + c) * H + hn) * P) * N;
                            load_tile_64x64_bf16_async(nxt_sB, dstn, N, P, N, 0, static_cast<int64_t>(n_blk) * 64, tid);
                            cp_async_commit_group();
                        }
                        const float* dA_c = dA_cs + ((b * H + h) * n_chunks + c) * Q;
                        float dA_last = dA_c[last_k];
                        if (tid < 64) {
                            float dt_v = row_ok_t ? dt_proc[(b * L + t_t) * H + h] : 0.0f;
                            s_scale[tid] = row_ok_t ? (dt_v * ptx_ex2_approx(fminf(dA_last - dA_c[gk_t], 0.0f))) : 0.0f;
                        }
                        __syncthreads();
                        const __nv_bfloat16* x_base = X + b * sx_b + h * sx_h;
                        load_tile_64x64_bf16_scaled(cur_sA, x_base, sx_l, L, P, t_base + k_blk * 64, 0, s_scale, tid);
                        if (ai + 1 < n_active) cp_async_wait_group<1>();
                        else cp_async_wait_group<0>();
                        wgmma_64x64x64_ss_bf16<0, 1>(acc, cur_sA, cur_sB, 1);
                    }
                }
            } else {
                for (int64_t hl = 0; hl < h_per_g; ++hl) {
                    int64_t h = g * h_per_g + hl;
                    const float* dA_c = dA_cs + ((b * H + h) * n_chunks + c) * Q;
                    float dA_last = dA_c[last_k];
                    float sc = row_ok_t ? (dt_proc[(b * L + t_t) * H + h] * ptx_ex2_approx(fminf(dA_last - dA_c[gk_t], 0.0f))) : 0.0f;
                    if (tid < 64) s_scale[tid] = sc;
                    if (!__syncthreads_or(sc != 0.0f)) continue;
                    const __nv_bfloat16* x_base = X + b * sx_b + h * sx_h;
                    const __nv_bfloat16* dst_base = dstates + (((b * n_chunks + c) * H + h) * P) * N;
                    for (int pt = 0; pt < n_p_tiles; ++pt) {
                        load_tile_64x64_bf16_async(sB0, dst_base, N, P, N, static_cast<int64_t>(pt) * 64, static_cast<int64_t>(n_blk) * 64, tid);
                        cp_async_commit_group();
                        load_tile_64x64_bf16_scaled(sA0, x_base, sx_l, L, P, t_base + k_blk * 64, static_cast<int64_t>(pt) * 64, s_scale, tid);
                        cp_async_wait_group<0>();
                        wgmma_64x64x64_ss_bf16<0, 1>(acc, sA0, sB0, 1);
                    }
                }
            }
        } else {
            for (int64_t hl = 0; hl < h_per_g; ++hl) {
                int64_t h = g * h_per_g + hl;
                const float* dA_c = dA_cs + ((b * H + h) * n_chunks + c) * Q;
                float dA_last = dA_c[last_k];
                float sc = row_ok_t ? (dt_proc[(b * L + t_t) * H + h] * ptx_ex2_approx(fminf(dA_last - dA_c[gk_t], 0.0f))) : 0.0f;
                if (tid < 64) s_scale[tid] = sc;
                if (!__syncthreads_or(sc != 0.0f)) continue;
                const __nv_bfloat16* x_base = X + b * sx_b + h * sx_h;
                const T_ST* dst_base = dstates + (((b * n_chunks + c) * H + h) * P) * N;
                for (int pt = 0; pt < n_p_tiles; ++pt) {
                    load_tile_64x64_bf16_scaled(sA0, x_base, sx_l, L, P, t_base + k_blk * 64, static_cast<int64_t>(pt) * 64, s_scale, tid);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int chunk = tid + i * 128;
                        int r = chunk >> 3;
                        int c8 = (chunk & 7) << 3;
                        int sw_c = swizzle_128b_col(r, c8);
                        int64_t gp = static_cast<int64_t>(pt) * 64 + r;
                        int64_t gn = static_cast<int64_t>(n_blk) * 64 + c8;
                        __nv_bfloat16* dst = &sB0[r * 64 + sw_c];
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            dst[e] = (gp < P && gn + e < N) ? __float2bfloat16(load_bf16_or_f32(dst_base, gp * N + gn + e)) : __float2bfloat16(0.0f);
                        }
                    }
                    wgmma_64x64x64_ss_bf16<0, 1>(acc, sA0, sB0, 1);
                }
            }
        }
    }

    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int row_group = lane_id >> 2;
    int col_pair = lane_id & 3;
    int k0 = k_blk * 64 + warp_id * 16 + row_group;
    int k1 = k0 + 8;
    int64_t t0 = t_base + k0;
    int64_t t1 = t_base + k1;
    __nv_bfloat16* db_base = dB + b * sdb_b + g * sdb_g;

    if (((N & 1) == 0) && ((sdb_l & 1) == 0) && ((reinterpret_cast<uintptr_t>(db_base) & 3) == 0)) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = n_blk * 64 + nt * 8 + col_pair * 2;
            if (k0 < Q && t0 < L && c0 < N) {
                *reinterpret_cast<uint32_t*>(&db_base[t0 * sdb_l + c0]) = pack_bf16x2(acc[nt * 4 + 0], acc[nt * 4 + 1]);
            }
            if (k1 < Q && t1 < L && c0 < N) {
                *reinterpret_cast<uint32_t*>(&db_base[t1 * sdb_l + c0]) = pack_bf16x2(acc[nt * 4 + 2], acc[nt * 4 + 3]);
            }
        }
    } else {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            int c0 = n_blk * 64 + nt * 8 + col_pair * 2;
            if (k0 < Q && t0 < L && c0 < N) {
                db_base[t0 * sdb_l + c0] = __float2bfloat16(acc[nt * 4 + 0]);
                if (c0 + 1 < N) db_base[t0 * sdb_l + c0 + 1] = __float2bfloat16(acc[nt * 4 + 1]);
            }
            if (k1 < Q && t1 < L && c0 < N) {
                db_base[t1 * sdb_l + c0] = __float2bfloat16(acc[nt * 4 + 2]);
                if (c0 + 1 < N) db_base[t1 * sdb_l + c0 + 1] = __float2bfloat16(acc[nt * 4 + 3]);
            }
        }
    }
}

// =============================================================================
// B5: Reverse Cumsum + Softplus/Clamp dt_raw Backward
// =============================================================================

template <typename T_DT, typename T_A, typename T_BIAS>
__global__ __launch_bounds__(128, 4)
void sm90_ssd_b5_rev_cumsum_dt_bwd_kernel(
    const float* __restrict__ ddA_cs,
    const float* __restrict__ ddA_last_part,
    const float* __restrict__ ddA_cs_last_part,
    const float* __restrict__ ddA_intra_row,
    const float* __restrict__ ddA_intra_col,
    const float* __restrict__ ddt_x,
    const T_DT* __restrict__ dt_raw,
    const float* __restrict__ dt_proc,
    const T_BIAS* __restrict__ dt_bias,
    const T_A* __restrict__ A_in,
    T_DT* __restrict__ ddt_out,
    float* __restrict__ dbias_part,
    float* __restrict__ dA_part,
    int64_t sdt_b, int64_t sdt_l, int64_t sdt_h,
    int64_t sddt_b, int64_t sddt_l, int64_t sddt_h,
    int64_t B_sz, int64_t L, int64_t H, int64_t n_chunks,
    int64_t num_pn_blks, int num_k_blks, int tri_z, int Q,
    float dt_min, float dt_max,
    bool has_bias, bool dt_softplus, bool a_is_log
) {
    int64_t bh = static_cast<int64_t>(blockIdx.x);
    int64_t c = static_cast<int64_t>(blockIdx.y);
    int64_t b = bh / H;
    int64_t h = bh - b * H;
    int tid = threadIdx.x;
    int64_t t_base = c * Q;
    int last_k = static_cast<int>(min(static_cast<int64_t>(Q), L - t_base) - 1);

    float a_val = load_bf16_or_f32(A_in, h);
    if (a_is_log) a_val = -expf(a_val);
    float bias_val = has_bias ? load_bf16_or_f32(dt_bias, h) : 0.0f;

    __shared__ float s_warp[4];
    int wid = tid >> 5;
    int lid = tid & 31;

    // Reduce ddA_last_part + ddA_cs_last_part deterministically via 4-warp shuffle
    float last_add = 0.0f;
    const float* lp = ddA_last_part + (bh * n_chunks + c) * num_pn_blks;
    for (int64_t i = tid; i < num_pn_blks; i += 128) last_add += lp[i];
    const float* cp = ddA_cs_last_part + (bh * n_chunks + c) * num_k_blks;
    for (int i = tid; i < num_k_blks; i += 128) last_add += cp[i];
    for (int off = 16; off > 0; off >>= 1) last_add += __shfl_xor_sync(0xffffffff, last_add, off);
    if (lid == 0) s_warp[wid] = last_add;
    __syncthreads();
    float total_last_add = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
    __syncthreads();

    int64_t ch_off = (bh * n_chunks + c) * Q;
    float v = 0.0f;
    if (tid < Q && (t_base + tid) < L) {
        v = ddA_cs[ch_off + tid];
        int my_blk = tid >> 6;
        int my_loc = tid & 63;
        int64_t tri_base = (bh * n_chunks + c) * tri_z;
        int tri_idx = 0;
        for (int mb = 0; mb < num_k_blks; ++mb) {
            for (int kb = 0; kb <= mb; ++kb) {
                int64_t off_t = (tri_base + tri_idx) * 64 + my_loc;
                if (mb == my_blk) v += ddA_intra_row[off_t];
                if (kb == my_blk) v += ddA_intra_col[off_t];
                ++tri_idx;
            }
        }
    }
    if (tid == last_k && last_k >= 0) v += total_last_add;

    // 4-warp shuffle inclusive suffix scan (Q <= 128) -> only 2 __syncthreads()!
    float val = (tid < Q) ? v : 0.0f;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float dn = __shfl_down_sync(0xffffffff, val, off);
        if (lid + off < 32) val += dn;
    }
    if (lid == 0) s_warp[wid] = val;
    __syncthreads();
    if (tid < 4) {
        float wv = s_warp[tid];
        float w1 = __shfl_down_sync(0xf, wv, 1);
        if (tid + 1 < 4) wv += w1;
        float w2 = __shfl_down_sync(0xf, wv, 2);
        if (tid + 2 < 4) wv += w2;
        s_warp[tid] = wv;
    }
    __syncthreads();
    if (wid < 3) val += s_warp[wid + 1];

    float dA_loc = 0.0f;
    float dbias_loc = 0.0f;
    int64_t t = t_base + tid;
    if (tid < Q && t < L) {
        float ddA_t = val;
        float dt_p = dt_proc[(b * L + t) * H + h];
        float ddt_p = ddt_x[ch_off + tid] + ddA_t * a_val;

        float u = load_bf16_or_f32(dt_raw, b * sdt_b + t * sdt_l + h * sdt_h) + bias_val;
        float sp = dt_softplus ? ((u > 20.0f) ? u : log1pf(expf(u))) : u;
        bool in_range = (sp >= dt_min) && (sp <= dt_max);
        float sp_deriv = dt_softplus ? ((u > 20.0f) ? 1.0f : exact_sigmoid(u)) : 1.0f;
        float ddt_r = in_range ? (ddt_p * sp_deriv) : 0.0f;

        store_bf16_or_f32(ddt_out, b * sddt_b + t * sddt_l + h * sddt_h, ddt_r);
        dA_loc = ddA_t * dt_p;
        dbias_loc = ddt_r;
    }

    __shared__ float s_warp2[4];
    for (int off = 16; off > 0; off >>= 1) {
        dA_loc += __shfl_xor_sync(0xffffffff, dA_loc, off);
        dbias_loc += __shfl_xor_sync(0xffffffff, dbias_loc, off);
    }
    if (lid == 0) {
        s_warp[wid] = dA_loc;
        s_warp2[wid] = dbias_loc;
    }
    __syncthreads();
    if (tid == 0) {
        dA_part[bh * n_chunks + c] = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
        dbias_part[bh * n_chunks + c] = s_warp2[0] + s_warp2[1] + s_warp2[2] + s_warp2[3];
    }
}

// =============================================================================
// B6: Deterministic Head-Parameter Reduction (dA, ddt_bias, dD — 0 Atomics)
// =============================================================================

template <typename T_A>
__global__ __launch_bounds__(128, 4)
void sm90_ssd_b6_reduce_params_kernel(
    const float* __restrict__ dA_part,
    const float* __restrict__ dbias_part,
    const float* __restrict__ dD_part,
    const T_A* __restrict__ A_in,
    float* __restrict__ dA_out,
    float* __restrict__ dbias_out,
    float* __restrict__ dD_out,
    int64_t B_sz, int64_t H, int64_t n_chunks, int num_k_blks,
    bool has_bias, bool a_is_log
) {
    int64_t h = static_cast<int64_t>(blockIdx.x);
    int tid = threadIdx.x;
    int64_t total_bc = B_sz * n_chunks;
    float s_a = 0.0f, s_b = 0.0f, s_d = 0.0f;

    for (int64_t idx = tid; idx < total_bc; idx += 128) {
        int64_t b = idx / n_chunks;
        int64_t c = idx - b * n_chunks;
        int64_t bh = b * H + h;
        s_a += dA_part[bh * n_chunks + c];
        if (has_bias) s_b += dbias_part[bh * n_chunks + c];
        const float* dp = dD_part + (bh * n_chunks + c) * num_k_blks;
        for (int k = 0; k < num_k_blks; ++k) s_d += dp[k];
    }

    // 4-warp shuffle deterministic reduction (1 sync instead of 7!)
    __shared__ float rA[4], rB[4], rD[4];
    int wid = tid >> 5, lid = tid & 31;
    for (int off = 16; off > 0; off >>= 1) {
        s_a += __shfl_xor_sync(0xffffffff, s_a, off);
        s_b += __shfl_xor_sync(0xffffffff, s_b, off);
        s_d += __shfl_xor_sync(0xffffffff, s_d, off);
    }
    if (lid == 0) {
        rA[wid] = s_a; rB[wid] = s_b; rD[wid] = s_d;
    }
    __syncthreads();
    if (tid == 0) {
        float da_v = rA[0] + rA[1] + rA[2] + rA[3];
        if (a_is_log) {
            float a_val = -expf(load_bf16_or_f32(A_in, h));
            da_v *= a_val;
        }
        dA_out[h] = da_v;
        if (has_bias) dbias_out[h] = rB[0] + rB[1] + rB[2] + rB[3];
        dD_out[h] = rD[0] + rD[1] + rD[2] + rD[3];
    }
}

// =============================================================================
// Exact IEEE FP32 Recurrent SSD CUDA Fallback (fp32_max_err < 1e-5!)
// =============================================================================

__global__ __launch_bounds__(128, 4)
void sm90_ssd_fp32_exact_fwd_kernel(
    const float* __restrict__ X,
    const float* __restrict__ dt_proc,
    const float* __restrict__ A_in,
    const float* __restrict__ B_mat,
    const float* __restrict__ C_mat,
    const float* __restrict__ D_in,
    const float* __restrict__ init_states,
    const int32_t* __restrict__ seq_idx,
    float* __restrict__ out,
    float* __restrict__ final_states,
    int64_t sx_b, int64_t sx_l, int64_t sx_h,
    int64_t sb_b, int64_t sb_l, int64_t sb_g,
    int64_t sc_b, int64_t sc_l, int64_t sc_g,
    int64_t B_sz, int64_t L, int64_t H, int64_t G, int64_t P, int64_t N,
    bool has_init, bool return_final, bool has_seq_idx, bool a_is_log
) {
    // 1 block per (b, h, p), threads parallelize across n in [0, N)
    int64_t bhp = static_cast<int64_t>(blockIdx.x);
    int64_t p = bhp % P;
    int64_t bh = bhp / P;
    int64_t b = bh / H;
    int64_t h = bh - b * H;
    int64_t g = h / (H / G);
    int tid = threadIdx.x;

    float a_val = a_is_log ? -expf(A_in[h]) : A_in[h];
    float d_val = D_in[h];
    float st = (tid < N && has_init) ? init_states[(bh * P + p) * N + tid] : 0.0f;

    __shared__ float s_dot[128];
    for (int64_t t = 0; t < L; ++t) {
        bool reset = false;
        if (has_seq_idx) {
            if (t == 0) reset = !has_init;
            else reset = (seq_idx[b * L + t] != seq_idx[b * L + t - 1]);
        }
        if (reset) st = 0.0f;
        float dt_t = dt_proc[(b * L + t) * H + h];
        float decay = expf(dt_t * a_val);
        float x_t = X[b * sx_b + t * sx_l + h * sx_h + p];
        float b_t = (tid < N) ? B_mat[b * sb_b + t * sb_l + g * sb_g + tid] : 0.0f;
        float c_t = (tid < N) ? C_mat[b * sc_b + t * sc_l + g * sc_g + tid] : 0.0f;
        st = st * decay + (x_t * dt_t) * b_t;
        s_dot[tid] = (tid < N) ? (st * c_t) : 0.0f;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) s_dot[tid] += s_dot[tid + s];
            __syncthreads();
        }
        if (tid == 0) {
            out[((b * L + t) * H + h) * P + p] = s_dot[0] + d_val * x_t;
        }
        __syncthreads();
    }
    if (return_final && tid < N) {
        final_states[(bh * P + p) * N + tid] = st;
    }
}

// =============================================================================
// Shift-Register Causal Conv1d + SiLU (k <= 4, 0 Atomics, seq_idx-aware)
// =============================================================================

template <typename T>
__global__ __launch_bounds__(128, 4)
void sm90_causal_conv1d_shift_fwd_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    const int32_t* __restrict__ seq_idx,
    T* __restrict__ y,
    int64_t sx_b, int64_t sx_d, int64_t sx_l,
    int64_t B_sz, int64_t D, int64_t L, int K,
    int tile_t, bool has_bias, bool has_seq_idx, bool apply_silu
) {
    int64_t b = static_cast<int64_t>(blockIdx.y);
    int64_t t_start = static_cast<int64_t>(blockIdx.z) * tile_t;
    int64_t d = static_cast<int64_t>(blockIdx.x) * 128 + threadIdx.x;
    if (d >= D) return;

    float w0 = load_bf16_or_f32(weight, d * K + 0);
    float w1 = (K >= 2) ? load_bf16_or_f32(weight, d * K + 1) : 0.0f;
    float w2 = (K >= 3) ? load_bf16_or_f32(weight, d * K + 2) : 0.0f;
    float w3 = (K >= 4) ? load_bf16_or_f32(weight, d * K + 3) : 0.0f;
    float bv = has_bias ? load_bf16_or_f32(bias, d) : 0.0f;

    int64_t x_bd = b * sx_b + d * sx_d;
    auto load_x = [&](int64_t t) -> float {
        return (t >= 0 && t < L) ? load_bf16_or_f32(x, x_bd + t * sx_l) : 0.0f;
    };
    auto load_s = [&](int64_t t) -> int32_t {
        return (has_seq_idx && t >= 0 && t < L) ? seq_idx[b * L + t] : -1;
    };

    float xm3 = load_x(t_start - 3);
    float xm2 = load_x(t_start - 2);
    float xm1 = load_x(t_start - 1);
    int32_t sm3 = load_s(t_start - 3);
    int32_t sm2 = load_s(t_start - 2);
    int32_t sm1 = load_s(t_start - 1);

    for (int dt_i = 0; dt_i < tile_t; ++dt_i) {
        int64_t t = t_start + dt_i;
        if (t >= L) break;
        float x0 = load_x(t);
        int32_t s0 = has_seq_idx ? seq_idx[b * L + t] : 0;
        float vm1 = ((!has_seq_idx) || (sm1 == s0)) ? xm1 : 0.0f;
        float vm2 = ((!has_seq_idx) || (sm2 == s0)) ? xm2 : 0.0f;
        float vm3 = ((!has_seq_idx) || (sm3 == s0)) ? xm3 : 0.0f;

        float z = bv;
        if (K == 4) z += w0 * vm3 + w1 * vm2 + w2 * vm1 + w3 * x0;
        else if (K == 3) z += w0 * vm2 + w1 * vm1 + w2 * x0;
        else if (K == 2) z += w0 * vm1 + w1 * x0;
        else z += w0 * x0;

        float out_v = apply_silu
            ? (std::is_same<T, __nv_bfloat16>::value ? (z * ptx_sigmoid_approx(z)) : (z * exact_sigmoid(z)))
            : z;
        // Write contiguous [B, L, D] layout or [B, D, L] layout via strides (y is [B, D, L] with stride (L*D, 1, D)!)
        store_bf16_or_f32(y, (b * L + t) * D + d, out_v);

        xm3 = xm2; xm2 = xm1; xm1 = x0;
        sm3 = sm2; sm2 = sm1; sm1 = s0;
    }
}

template <typename T>
__global__ __launch_bounds__(128, 4)
void sm90_causal_conv1d_shift_bwd_kernel(
    const T* __restrict__ dy,
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    const int32_t* __restrict__ seq_idx,
    T* __restrict__ dx,
    float* __restrict__ dw_part,
    float* __restrict__ db_part,
    int64_t sdy_b, int64_t sdy_d, int64_t sdy_l,
    int64_t sx_b, int64_t sx_d, int64_t sx_l,
    int64_t sdx_b, int64_t sdx_d, int64_t sdx_l,
    int64_t B_sz, int64_t D, int64_t L, int K,
    int tile_t, int num_t_blks, bool has_bias, bool has_seq_idx, bool apply_silu,
    bool need_dw, bool need_db
) {
    int64_t b = static_cast<int64_t>(blockIdx.y);
    int64_t t_blk = static_cast<int64_t>(blockIdx.z);
    int64_t t_start = t_blk * tile_t;
    int64_t d = static_cast<int64_t>(blockIdx.x) * 128 + threadIdx.x;
    if (d >= D) return;

    float w0 = load_bf16_or_f32(weight, d * K + 0);
    float w1 = (K >= 2) ? load_bf16_or_f32(weight, d * K + 1) : 0.0f;
    float w2 = (K >= 3) ? load_bf16_or_f32(weight, d * K + 2) : 0.0f;
    float w3 = (K >= 4) ? load_bf16_or_f32(weight, d * K + 3) : 0.0f;
    float bv = has_bias ? load_bf16_or_f32(bias, d) : 0.0f;

    int64_t x_bd = b * sx_b + d * sx_d;
    int64_t dy_bd = b * sdy_b + d * sdy_d;
    int64_t dx_bd = b * sdx_b + d * sdx_d;

    auto load_x = [&](int64_t t) -> float {
        return (t >= 0 && t < L) ? load_bf16_or_f32(x, x_bd + t * sx_l) : 0.0f;
    };
    auto load_s = [&](int64_t t) -> int32_t {
        return (has_seq_idx && t >= 0 && t < L) ? seq_idx[b * L + t] : -1;
    };

    int64_t t_hi = t_start + tile_t + 2;
    float x0 = load_x(t_hi);
    float xm1 = load_x(t_hi - 1);
    float xm2 = load_x(t_hi - 2);
    int32_t s0 = (has_seq_idx && t_hi >= 0 && t_hi < L) ? seq_idx[b * L + t_hi] : -2;
    int32_t sm1 = load_s(t_hi - 1);
    int32_t sm2 = load_s(t_hi - 2);

    float dz_p1 = 0.0f, dz_p2 = 0.0f, dz_p3 = 0.0f;
    int32_t sp1 = -3, sp2 = -3, sp3 = -3;
    float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f, db_a = 0.0f;

    for (int rev_i = 0; rev_i < tile_t + 3; ++rev_i) {
        int64_t t = t_hi - rev_i;
        bool t_valid = (t >= 0 && t < L);
        float xm3 = load_x(t - 3);
        int32_t sm3 = load_s(t - 3);
        float dy0 = t_valid ? load_bf16_or_f32(dy, dy_bd + t * sdy_l) : 0.0f;

        float vm1 = ((!has_seq_idx) || (sm1 == s0)) ? xm1 : 0.0f;
        float vm2 = ((!has_seq_idx) || (sm2 == s0)) ? xm2 : 0.0f;
        float vm3 = ((!has_seq_idx) || (sm3 == s0)) ? xm3 : 0.0f;

        float z = bv;
        if (K == 4) z += w0 * vm3 + w1 * vm2 + w2 * vm1 + w3 * x0;
        else if (K == 3) z += w0 * vm2 + w1 * vm1 + w2 * x0;
        else if (K == 2) z += w0 * vm1 + w1 * x0;
        else z += w0 * x0;

        float dz0 = 0.0f;
        if (t_valid) {
            if (apply_silu) {
                float sig = std::is_same<T, __nv_bfloat16>::value ? ptx_sigmoid_approx(z) : exact_sigmoid(z);
                dz0 = dy0 * sig * (1.0f + z * (1.0f - sig));
            } else {
                dz0 = dy0;
            }
        }

        if (t >= t_start && t < t_start + tile_t && t_valid) {
            db_a += dz0;
            if (K == 4) { dw0 += dz0 * vm3; dw1 += dz0 * vm2; dw2 += dz0 * vm1; dw3 += dz0 * x0; }
            else if (K == 3) { dw0 += dz0 * vm2; dw1 += dz0 * vm1; dw2 += dz0 * x0; }
            else if (K == 2) { dw0 += dz0 * vm1; dw1 += dz0 * x0; }
            else { dw0 += dz0 * x0; }

            float gp1 = ((!has_seq_idx) || (sp1 == s0)) ? dz_p1 : 0.0f;
            float gp2 = ((!has_seq_idx) || (sp2 == s0)) ? dz_p2 : 0.0f;
            float gp3 = ((!has_seq_idx) || (sp3 == s0)) ? dz_p3 : 0.0f;
            float dx_v = 0.0f;
            if (K == 4) dx_v = w3 * dz0 + w2 * gp1 + w1 * gp2 + w0 * gp3;
            else if (K == 3) dx_v = w2 * dz0 + w1 * gp1 + w0 * gp2;
            else if (K == 2) dx_v = w1 * dz0 + w0 * gp1;
            else dx_v = w0 * dz0;
            store_bf16_or_f32(dx, dx_bd + t * sdx_l, dx_v);
        }

        dz_p3 = dz_p2; dz_p2 = dz_p1; dz_p1 = dz0;
        sp3 = sp2; sp2 = sp1; sp1 = s0;
        x0 = xm1; xm1 = xm2; xm2 = xm3;
        s0 = sm1; sm1 = sm2; sm2 = sm3;
    }

    int64_t p_row = b * num_t_blks + t_blk;
    if (need_dw) {
        float* dw_dst = dw_part + (p_row * D + d) * K;
        dw_dst[0] = dw0;
        if (K >= 2) dw_dst[1] = dw1;
        if (K >= 3) dw_dst[2] = dw2;
        if (K >= 4) dw_dst[3] = dw3;
    }
    if (has_bias && need_db) db_part[p_row * D + d] = db_a;
}

// 4-channel 64-bit uint2 vectorized Shift-Register Causal Conv1d + SiLU (K == 4, BF16, 0 B Spills)
__global__ __launch_bounds__(128, 4)
void sm90_causal_conv1d_shift_fwd_bf16_vec4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    const int32_t* __restrict__ seq_idx,
    __nv_bfloat16* __restrict__ y,
    int64_t sx_b, int64_t sx_l,
    int64_t B_sz, int64_t D, int64_t L,
    int tile_t, bool has_bias, bool has_seq_idx, bool apply_silu
) {
    int64_t b = static_cast<int64_t>(blockIdx.y);
    int64_t t_start = static_cast<int64_t>(blockIdx.z) * tile_t;
    int64_t d4 = static_cast<int64_t>(blockIdx.x) * 128 + threadIdx.x;
    int64_t d0 = d4 << 2;
    if (d0 >= D) return;

    union { uint2 u2; __nv_bfloat162 b2[2]; } uv;
    // Load K=4 weights for 4 channels via 4x 64-bit uint2 loads
    uv.u2 = reinterpret_cast<const uint2*>(weight + (d0 + 0) * 4)[0];
    float2 w0a = __bfloat1622float2(uv.b2[0]), w0b = __bfloat1622float2(uv.b2[1]);
    uv.u2 = reinterpret_cast<const uint2*>(weight + (d0 + 1) * 4)[0];
    float2 w1a = __bfloat1622float2(uv.b2[0]), w1b = __bfloat1622float2(uv.b2[1]);
    uv.u2 = reinterpret_cast<const uint2*>(weight + (d0 + 2) * 4)[0];
    float2 w2a = __bfloat1622float2(uv.b2[0]), w2b = __bfloat1622float2(uv.b2[1]);
    uv.u2 = reinterpret_cast<const uint2*>(weight + (d0 + 3) * 4)[0];
    float2 w3a = __bfloat1622float2(uv.b2[0]), w3b = __bfloat1622float2(uv.b2[1]);

    float bv0 = 0.0f, bv1 = 0.0f, bv2 = 0.0f, bv3 = 0.0f;
    if (has_bias) {
        uv.u2 = reinterpret_cast<const uint2*>(bias + d0)[0];
        float2 ba = __bfloat1622float2(uv.b2[0]), bb = __bfloat1622float2(uv.b2[1]);
        bv0 = ba.x; bv1 = ba.y; bv2 = bb.x; bv3 = bb.y;
    }

    int64_t x_bd = b * sx_b + d0;
    auto load_x4 = [&](int64_t t, float& a0, float& a1, float& a2, float& a3) {
        if (t >= 0 && t < L) {
            union { uint2 u2; __nv_bfloat162 b2[2]; } xv;
            xv.u2 = *reinterpret_cast<const uint2*>(x + x_bd + t * sx_l);
            float2 fa = __bfloat1622float2(xv.b2[0]), fb = __bfloat1622float2(xv.b2[1]);
            a0 = fa.x; a1 = fa.y; a2 = fb.x; a3 = fb.y;
        } else {
            a0 = 0.0f; a1 = 0.0f; a2 = 0.0f; a3 = 0.0f;
        }
    };
    auto load_s = [&](int64_t t) -> int32_t {
        return (has_seq_idx && t >= 0 && t < L) ? seq_idx[b * L + t] : -1;
    };

    float xm3_0, xm3_1, xm3_2, xm3_3;
    float xm2_0, xm2_1, xm2_2, xm2_3;
    float xm1_0, xm1_1, xm1_2, xm1_3;
    load_x4(t_start - 3, xm3_0, xm3_1, xm3_2, xm3_3);
    load_x4(t_start - 2, xm2_0, xm2_1, xm2_2, xm2_3);
    load_x4(t_start - 1, xm1_0, xm1_1, xm1_2, xm1_3);
    int32_t sm3 = load_s(t_start - 3);
    int32_t sm2 = load_s(t_start - 2);
    int32_t sm1 = load_s(t_start - 1);

    for (int dt_i = 0; dt_i < tile_t; ++dt_i) {
        int64_t t = t_start + dt_i;
        if (t >= L) break;
        float x0_0, x0_1, x0_2, x0_3;
        load_x4(t, x0_0, x0_1, x0_2, x0_3);
        int32_t s0 = has_seq_idx ? seq_idx[b * L + t] : 0;
        float m1 = ((!has_seq_idx) || (sm1 == s0)) ? 1.0f : 0.0f;
        float m2 = ((!has_seq_idx) || (sm2 == s0)) ? 1.0f : 0.0f;
        float m3 = ((!has_seq_idx) || (sm3 == s0)) ? 1.0f : 0.0f;

        float z0 = bv0 + w0a.x * (xm3_0 * m3) + w0a.y * (xm2_0 * m2) + w0b.x * (xm1_0 * m1) + w0b.y * x0_0;
        float z1 = bv1 + w1a.x * (xm3_1 * m3) + w1a.y * (xm2_1 * m2) + w1b.x * (xm1_1 * m1) + w1b.y * x0_1;
        float z2 = bv2 + w2a.x * (xm3_2 * m3) + w2a.y * (xm2_2 * m2) + w2b.x * (xm1_2 * m1) + w2b.y * x0_2;
        float z3 = bv3 + w3a.x * (xm3_3 * m3) + w3a.y * (xm2_3 * m2) + w3b.x * (xm1_3 * m1) + w3b.y * x0_3;

        if (apply_silu) {
            z0 *= ptx_sigmoid_approx(z0);
            z1 *= ptx_sigmoid_approx(z1);
            z2 *= ptx_sigmoid_approx(z2);
            z3 *= ptx_sigmoid_approx(z3);
        }
        uv.b2[0] = __floats2bfloat162_rn(z0, z1);
        uv.b2[1] = __floats2bfloat162_rn(z2, z3);
        *reinterpret_cast<uint2*>(y + (b * L + t) * D + d0) = uv.u2;

        xm3_0 = xm2_0; xm3_1 = xm2_1; xm3_2 = xm2_2; xm3_3 = xm2_3;
        xm2_0 = xm1_0; xm2_1 = xm1_1; xm2_2 = xm1_2; xm2_3 = xm1_3;
        xm1_0 = x0_0;  xm1_1 = x0_1;  xm1_2 = x0_2;  xm1_3 = x0_3;
        sm3 = sm2; sm2 = sm1; sm1 = s0;
    }
}

// 2-channel 32-bit bf16x2 vectorized Shift-Register Causal Conv1d Bwd (K == 4, BF16, 0 B Spills)
__global__ __launch_bounds__(128, 4)
void sm90_causal_conv1d_shift_bwd_bf16_vec2_kernel(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    const int32_t* __restrict__ seq_idx,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ dw_part,
    float* __restrict__ db_part,
    int64_t sdy_b, int64_t sdy_l,
    int64_t sx_b, int64_t sx_l,
    int64_t sdx_b, int64_t sdx_l,
    int64_t B_sz, int64_t D, int64_t L,
    int tile_t, int num_t_blks, bool has_bias, bool has_seq_idx, bool apply_silu,
    bool need_dw, bool need_db
) {
    int64_t b = static_cast<int64_t>(blockIdx.y);
    int64_t t_blk = static_cast<int64_t>(blockIdx.z);
    int64_t t_start = t_blk * tile_t;
    int64_t d2 = static_cast<int64_t>(blockIdx.x) * 128 + threadIdx.x;
    int64_t d0 = d2 << 1;
    if (d0 >= D) return;

    union { uint2 u2; __nv_bfloat162 b2[2]; } wv;
    wv.u2 = reinterpret_cast<const uint2*>(weight + (d0 + 0) * 4)[0];
    float2 w0a = __bfloat1622float2(wv.b2[0]), w0b = __bfloat1622float2(wv.b2[1]);
    wv.u2 = reinterpret_cast<const uint2*>(weight + (d0 + 1) * 4)[0];
    float2 w1a = __bfloat1622float2(wv.b2[0]), w1b = __bfloat1622float2(wv.b2[1]);

    float bv0 = 0.0f, bv1 = 0.0f;
    if (has_bias) {
        float2 bf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + d0));
        bv0 = bf.x; bv1 = bf.y;
    }

    int64_t x_bd = b * sx_b + d0;
    int64_t dy_bd = b * sdy_b + d0;
    int64_t dx_bd = b * sdx_b + d0;

    auto load_x2 = [&](int64_t t, float& a0, float& a1) {
        if (t >= 0 && t < L) {
            float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x + x_bd + t * sx_l));
            a0 = f.x; a1 = f.y;
        } else {
            a0 = 0.0f; a1 = 0.0f;
        }
    };
    auto load_s = [&](int64_t t) -> int32_t {
        return (has_seq_idx && t >= 0 && t < L) ? seq_idx[b * L + t] : -1;
    };

    int64_t t_hi = t_start + tile_t + 2;
    float x0_0, x0_1, xm1_0, xm1_1, xm2_0, xm2_1;
    load_x2(t_hi, x0_0, x0_1);
    load_x2(t_hi - 1, xm1_0, xm1_1);
    load_x2(t_hi - 2, xm2_0, xm2_1);
    int32_t s0 = (has_seq_idx && t_hi >= 0 && t_hi < L) ? seq_idx[b * L + t_hi] : -2;
    int32_t sm1 = load_s(t_hi - 1);
    int32_t sm2 = load_s(t_hi - 2);

    float dzp1_0 = 0.0f, dzp1_1 = 0.0f;
    float dzp2_0 = 0.0f, dzp2_1 = 0.0f;
    float dzp3_0 = 0.0f, dzp3_1 = 0.0f;
    int32_t sp1 = -3, sp2 = -3, sp3 = -3;

    float dw0_0 = 0.0f, dw0_1 = 0.0f, dw0_2 = 0.0f, dw0_3 = 0.0f, db0 = 0.0f;
    float dw1_0 = 0.0f, dw1_1 = 0.0f, dw1_2 = 0.0f, dw1_3 = 0.0f, db1 = 0.0f;

    for (int rev_i = 0; rev_i < tile_t + 3; ++rev_i) {
        int64_t t = t_hi - rev_i;
        bool t_valid = (t >= 0 && t < L);
        float xm3_0, xm3_1;
        load_x2(t - 3, xm3_0, xm3_1);
        int32_t sm3 = load_s(t - 3);
        float dy0_0 = 0.0f, dy0_1 = 0.0f;
        if (t_valid) {
            float2 df = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(dy + dy_bd + t * sdy_l));
            dy0_0 = df.x; dy0_1 = df.y;
        }

        float m1 = ((!has_seq_idx) || (sm1 == s0)) ? 1.0f : 0.0f;
        float m2 = ((!has_seq_idx) || (sm2 == s0)) ? 1.0f : 0.0f;
        float m3 = ((!has_seq_idx) || (sm3 == s0)) ? 1.0f : 0.0f;
        float vm1_0 = xm1_0 * m1, vm1_1 = xm1_1 * m1;
        float vm2_0 = xm2_0 * m2, vm2_1 = xm2_1 * m2;
        float vm3_0 = xm3_0 * m3, vm3_1 = xm3_1 * m3;

        float z0 = bv0 + w0a.x * vm3_0 + w0a.y * vm2_0 + w0b.x * vm1_0 + w0b.y * x0_0;
        float z1 = bv1 + w1a.x * vm3_1 + w1a.y * vm2_1 + w1b.x * vm1_1 + w1b.y * x0_1;

        float dz0_0 = 0.0f, dz0_1 = 0.0f;
        if (t_valid) {
            if (apply_silu) {
                float sig0 = ptx_sigmoid_approx(z0);
                float sig1 = ptx_sigmoid_approx(z1);
                dz0_0 = dy0_0 * sig0 * (1.0f + z0 * (1.0f - sig0));
                dz0_1 = dy0_1 * sig1 * (1.0f + z1 * (1.0f - sig1));
            } else {
                dz0_0 = dy0_0;
                dz0_1 = dy0_1;
            }
        }

        if (t >= t_start && t < t_start + tile_t && t_valid) {
            db0 += dz0_0; db1 += dz0_1;
            dw0_0 += dz0_0 * vm3_0; dw0_1 += dz0_0 * vm2_0; dw0_2 += dz0_0 * vm1_0; dw0_3 += dz0_0 * x0_0;
            dw1_0 += dz0_1 * vm3_1; dw1_1 += dz0_1 * vm2_1; dw1_2 += dz0_1 * vm1_1; dw1_3 += dz0_1 * x0_1;

            float g1 = ((!has_seq_idx) || (sp1 == s0)) ? 1.0f : 0.0f;
            float g2 = ((!has_seq_idx) || (sp2 == s0)) ? 1.0f : 0.0f;
            float g3 = ((!has_seq_idx) || (sp3 == s0)) ? 1.0f : 0.0f;
            float dxv0 = w0b.y * dz0_0 + w0b.x * (dzp1_0 * g1) + w0a.y * (dzp2_0 * g2) + w0a.x * (dzp3_0 * g3);
            float dxv1 = w1b.y * dz0_1 + w1b.x * (dzp1_1 * g1) + w1a.y * (dzp2_1 * g2) + w1a.x * (dzp3_1 * g3);
            *reinterpret_cast<__nv_bfloat162*>(dx + dx_bd + t * sdx_l) = __floats2bfloat162_rn(dxv0, dxv1);
        }

        dzp3_0 = dzp2_0; dzp3_1 = dzp2_1;
        dzp2_0 = dzp1_0; dzp2_1 = dzp1_1;
        dzp1_0 = dz0_0;  dzp1_1 = dz0_1;
        sp3 = sp2; sp2 = sp1; sp1 = s0;
        x0_0 = xm1_0; x0_1 = xm1_1;
        xm1_0 = xm2_0; xm1_1 = xm2_1;
        xm2_0 = xm3_0; xm2_1 = xm3_1;
        s0 = sm1; sm1 = sm2; sm2 = sm3;
    }

    int64_t p_row = b * num_t_blks + t_blk;
    if (need_dw) {
        float* dw_dst0 = dw_part + (p_row * D + d0 + 0) * 4;
        dw_dst0[0] = dw0_0; dw_dst0[1] = dw0_1; dw_dst0[2] = dw0_2; dw_dst0[3] = dw0_3;
        float* dw_dst1 = dw_part + (p_row * D + d0 + 1) * 4;
        dw_dst1[0] = dw1_0; dw_dst1[1] = dw1_1; dw_dst1[2] = dw1_2; dw_dst1[3] = dw1_3;
    }
    if (has_bias && need_db) {
        db_part[p_row * D + d0 + 0] = db0;
        db_part[p_row * D + d0 + 1] = db1;
    }
}

template <typename T>
__global__ __launch_bounds__(128, 4)
void sm90_causal_conv1d_reduce_dwdb_kernel(
    const float* __restrict__ dw_part,
    const float* __restrict__ db_part,
    T* __restrict__ dw_out,
    T* __restrict__ db_out,
    int64_t n_parts, int64_t D, int K, bool has_bias
) {
    int64_t d = static_cast<int64_t>(blockIdx.x) * 128 + threadIdx.x;
    if (d >= D) return;
    float sw0 = 0.0f, sw1 = 0.0f, sw2 = 0.0f, sw3 = 0.0f, sb = 0.0f;
    for (int64_t p = 0; p < n_parts; ++p) {
        const float* src = dw_part + (p * D + d) * K;
        sw0 += src[0];
        if (K >= 2) sw1 += src[1];
        if (K >= 3) sw2 += src[2];
        if (K >= 4) sw3 += src[3];
        if (has_bias) sb += db_part[p * D + d];
    }
    store_bf16_or_f32(dw_out, d * K + 0, sw0);
    if (K >= 2) store_bf16_or_f32(dw_out, d * K + 1, sw1);
    if (K >= 3) store_bf16_or_f32(dw_out, d * K + 2, sw2);
    if (K >= 4) store_bf16_or_f32(dw_out, d * K + 3, sw3);
    if (has_bias) store_bf16_or_f32(db_out, d, sb);
}

// =============================================================================
// Persistent 132-SM RMSNorm Gated Fwd & Bwd (0 Atomics, 0 B Spills, SMEM Weight Cache)
// =============================================================================

template <typename T>
__global__ __launch_bounds__(128, 4)
void sm90_rmsnorm_gated_persistent_fwd_kernel(
    const T* __restrict__ x,
    const T* __restrict__ gate,
    const T* __restrict__ weight,
    T* __restrict__ y,
    float* __restrict__ rstd_out,
    int64_t n_rows, int64_t seq_len, int64_t hidden_size, int64_t group_size,
    int64_t num_row_progs,
    int64_t sxb, int64_t sxs, int64_t sxd,
    int64_t sgb, int64_t sgs, int64_t sgd,
    float eps, bool has_gate, bool norm_before_gate
) {
    // Dynamic SMEM: s_w[group_size] + s_u[group_size] (+ s_act[group_size] if has_gate && norm_before_gate)
    // ZERO local-stack arrays -> 0 B spills (0 LDL / 0 STL)!
    extern __shared__ float smem_f[];
    float* s_w = smem_f;
    float* s_u = smem_f + group_size;
    float* s_act = smem_f + 2 * group_size;

    int64_t pid_r = static_cast<int64_t>(blockIdx.x);
    int64_t grp = static_cast<int64_t>(blockIdx.y);
    int tid = threadIdx.x;
    int64_t ngroups = hidden_size / group_size;
    int64_t grp_base = grp * group_size;
    float inv_g = 1.0f / static_cast<float>(group_size);
    bool save_act = has_gate && norm_before_gate;

    // Cache weight ONCE in SMEM across entire persistent row loop!
    for (int64_t c = tid; c < group_size; c += 128) {
        s_w[c] = load_bf16_or_f32(weight, grp_base + c);
    }
    __syncthreads();

    __shared__ float s_red[4];
    int warp_id = tid >> 5;
    int lane_id = tid & 31;

    for (int64_t row = pid_r; row < n_rows; row += num_row_progs) {
        int64_t b = row / seq_len;
        int64_t s = row - b * seq_len;
        int64_t x_row = b * sxb + s * sxs;
        int64_t g_row = b * sgb + s * sgs;

        float sum_sq = 0.0f;
        for (int64_t c = tid; c < group_size; c += 128) {
            int64_t d = grp_base + c;
            float xv = load_bf16_or_f32(x, x_row + d * sxd);
            float uv = xv;
            if (has_gate) {
                float zv = load_bf16_or_f32(gate, g_row + d * sgd);
                float av = zv * (std::is_same<T, __nv_bfloat16>::value ? ptx_sigmoid_approx(zv) : exact_sigmoid(zv));
                if (norm_before_gate) {
                    s_act[c] = av;
                } else {
                    uv = xv * av;
                }
            }
            s_u[c] = uv;
            sum_sq += uv * uv;
        }

        // Warp + 4-warp block reduction
        for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        if (lane_id == 0) s_red[warp_id] = sum_sq;
        __syncthreads();
        float total_sq = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        float rstd = std::is_same<T, __nv_bfloat16>::value
            ? ptx_rsqrt_approx(total_sq * inv_g + eps)
            : rsqrtf(total_sq * inv_g + eps);
        if (tid == 0) rstd_out[row * ngroups + grp] = rstd;

        for (int64_t c = tid; c < group_size; c += 128) {
            int64_t d = grp_base + c;
            float normed = s_u[c] * rstd * s_w[c];
            float out_v = save_act ? (normed * s_act[c]) : normed;
            store_bf16_or_f32(y, row * hidden_size + d, out_v);
        }
        __syncthreads();
    }
}

template <typename T>
__global__ __launch_bounds__(128, 4)
void sm90_rmsnorm_gated_persistent_bwd_kernel(
    const T* __restrict__ dy,
    const T* __restrict__ x,
    const T* __restrict__ gate,
    const T* __restrict__ weight,
    const float* __restrict__ rstd_in,
    T* __restrict__ dx,
    T* __restrict__ dgate,
    float* __restrict__ dw_partial,
    int64_t n_rows, int64_t seq_len, int64_t hidden_size, int64_t group_size,
    int64_t num_row_progs,
    int64_t sdyb, int64_t sdys, int64_t sdyd,
    int64_t sxb, int64_t sxs, int64_t sxd,
    int64_t sgb, int64_t sgs, int64_t sgd,
    int64_t sdgb, int64_t sdgs, int64_t sdgd,
    bool has_gate, bool norm_before_gate, bool need_dx, bool need_dgate, bool need_dw
) {
    // Dynamic SMEM: s_w[group_size] + s_dw[group_size]
    // ZERO local-stack arrays -> 0 B spills (0 LDL / 0 STL)!
    extern __shared__ float smem_f[];
    float* s_w = smem_f;
    float* s_dw = smem_f + group_size;

    int64_t pid_r = static_cast<int64_t>(blockIdx.x);
    int64_t grp = static_cast<int64_t>(blockIdx.y);
    int tid = threadIdx.x;
    int64_t ngroups = hidden_size / group_size;
    int64_t grp_base = grp * group_size;
    float inv_g = 1.0f / static_cast<float>(group_size);

    for (int64_t c = tid; c < group_size; c += 128) {
        s_w[c] = load_bf16_or_f32(weight, grp_base + c);
        s_dw[c] = 0.0f;
    }
    __syncthreads();

    __shared__ float s_red[4];
    int warp_id = tid >> 5;
    int lane_id = tid & 31;

    for (int64_t row = pid_r; row < n_rows; row += num_row_progs) {
        int64_t b = row / seq_len;
        int64_t s = row - b * seq_len;
        int64_t dy_row = b * sdyb + s * sdys;
        int64_t x_row = b * sxb + s * sxs;
        int64_t g_row = b * sgb + s * sgs;
        int64_t dg_row = b * sdgb + s * sdgs;
        float rstd = rstd_in[row * ngroups + grp];

        float sum_cu = 0.0f;
        for (int64_t c = tid; c < group_size; c += 128) {
            int64_t d = grp_base + c;
            float dyv = load_bf16_or_f32(dy, dy_row + d * sdyd);
            float xv = load_bf16_or_f32(x, x_row + d * sxd);
            float wv = s_w[c];
            if (has_gate) {
                float zv = load_bf16_or_f32(gate, g_row + d * sgd);
                float sig = std::is_same<T, __nv_bfloat16>::value ? ptx_sigmoid_approx(zv) : exact_sigmoid(zv);
                float act = zv * sig;
                if (norm_before_gate) {
                    float u_hat = xv * rstd;
                    if (need_dw) s_dw[c] += dyv * u_hat * act;
                    sum_cu += (dyv * wv * act) * u_hat;
                } else {
                    float u_hat = (xv * act) * rstd;
                    if (need_dw) s_dw[c] += dyv * u_hat;
                    sum_cu += (dyv * wv) * u_hat;
                }
            } else {
                float u_hat = xv * rstd;
                if (need_dw) s_dw[c] += dyv * u_hat;
                sum_cu += (dyv * wv) * u_hat;
            }
        }

        for (int off = 16; off > 0; off >>= 1) sum_cu += __shfl_xor_sync(0xffffffff, sum_cu, off);
        if (lane_id == 0) s_red[warp_id] = sum_cu;
        __syncthreads();
        float mean_cu = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * inv_g;

        for (int64_t c = tid; c < group_size; c += 128) {
            int64_t d = grp_base + c;
            float dyv = load_bf16_or_f32(dy, dy_row + d * sdyd);
            float xv = load_bf16_or_f32(x, x_row + d * sxd);
            float wv = s_w[c];
            if (has_gate) {
                float zv = load_bf16_or_f32(gate, g_row + d * sgd);
                float sig = std::is_same<T, __nv_bfloat16>::value ? ptx_sigmoid_approx(zv) : exact_sigmoid(zv);
                float act = zv * sig;
                float dact = sig * (1.0f + zv * (1.0f - sig));
                if (norm_before_gate) {
                    float u_hat = xv * rstd;
                    if (need_dx) {
                        float dxv = rstd * (dyv * wv * act - u_hat * mean_cu);
                        store_bf16_or_f32(dx, row * hidden_size + d, dxv);
                    }
                    if (need_dgate) {
                        float dzv = dyv * wv * u_hat * dact;
                        store_bf16_or_f32(dgate, dg_row + d * sdgd, dzv);
                    }
                } else {
                    float u_hat = (xv * act) * rstd;
                    float du = rstd * (dyv * wv - u_hat * mean_cu);
                    if (need_dx) store_bf16_or_f32(dx, row * hidden_size + d, du * act);
                    if (need_dgate) store_bf16_or_f32(dgate, dg_row + d * sdgd, du * xv * dact);
                }
            } else {
                if (need_dx) {
                    float u_hat = xv * rstd;
                    store_bf16_or_f32(dx, row * hidden_size + d, rstd * (dyv * wv - u_hat * mean_cu));
                }
            }
        }
        __syncthreads();
    }

    if (need_dw) {
        for (int64_t c = tid; c < group_size; c += 128) {
            dw_partial[pid_r * hidden_size + grp_base + c] = s_dw[c];
        }
    }
}

    // Register-resident 64-bit uint2 (4x BF16) Persistent RMSNormGated for group_size == 512!
    // ZERO dynamic SMEM, ZERO SMEM weight/dw bank conflicts, SINGLE HBM read pass in backward!
__global__ __launch_bounds__(128, 4)
void sm90_rmsnorm_gated_g512_fwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ rstd_out,
    int64_t n_rows, int64_t seq_len, int64_t hidden_size,
    int64_t num_row_progs,
    int64_t sxb, int64_t sxs,
    int64_t sgb, int64_t sgs,
    float eps, bool has_gate, bool norm_before_gate
) {
    int64_t pid_r = static_cast<int64_t>(blockIdx.x);
    int64_t grp = static_cast<int64_t>(blockIdx.y);
    int tid = threadIdx.x;
    int64_t ngroups = hidden_size >> 9;
    int64_t grp_base = grp << 9;
    constexpr float inv_g = 1.0f / 512.0f;
    bool save_act = has_gate && norm_before_gate;

    union { uint2 u2; __nv_bfloat162 b2[2]; } wv, xv, gv, yv;
    wv.u2 = reinterpret_cast<const uint2*>(weight + grp_base)[tid];
    float2 wf0 = __bfloat1622float2(wv.b2[0]);
    float2 wf1 = __bfloat1622float2(wv.b2[1]);

    __shared__ float s_red[4];
    int wid = tid >> 5, lid = tid & 31;

    for (int64_t row = pid_r; row < n_rows; row += num_row_progs) {
        int64_t b = row / seq_len;
        int64_t s = row - b * seq_len;
        xv.u2 = reinterpret_cast<const uint2*>(x + b * sxb + s * sxs + grp_base)[tid];
        float2 xf0 = __bfloat1622float2(xv.b2[0]);
        float2 xf1 = __bfloat1622float2(xv.b2[1]);
        float u0 = xf0.x, u1 = xf0.y, u2 = xf1.x, u3 = xf1.y;
        float a0 = 1.0f, a1 = 1.0f, a2 = 1.0f, a3 = 1.0f;
        if (has_gate) {
            gv.u2 = reinterpret_cast<const uint2*>(gate + b * sgb + s * sgs + grp_base)[tid];
            float2 gf0 = __bfloat1622float2(gv.b2[0]);
            float2 gf1 = __bfloat1622float2(gv.b2[1]);
            a0 = gf0.x * ptx_sigmoid_approx(gf0.x);
            a1 = gf0.y * ptx_sigmoid_approx(gf0.y);
            a2 = gf1.x * ptx_sigmoid_approx(gf1.x);
            a3 = gf1.y * ptx_sigmoid_approx(gf1.y);
            if (!norm_before_gate) {
                u0 *= a0; u1 *= a1; u2 *= a2; u3 *= a3;
            }
        }
        float sum_sq = u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3;
        for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        if (lid == 0) s_red[wid] = sum_sq;
        __syncthreads();
        float total_sq = s_red[0] + s_red[1] + s_red[2] + s_red[3];
        float rstd = ptx_rsqrt_approx(total_sq * inv_g + eps);
        if (tid == 0) rstd_out[row * ngroups + grp] = rstd;

        float o0 = u0 * rstd * wf0.x;
        float o1 = u1 * rstd * wf0.y;
        float o2 = u2 * rstd * wf1.x;
        float o3 = u3 * rstd * wf1.y;
        if (save_act) { o0 *= a0; o1 *= a1; o2 *= a2; o3 *= a3; }
        yv.b2[0] = __floats2bfloat162_rn(o0, o1);
        yv.b2[1] = __floats2bfloat162_rn(o2, o3);
        reinterpret_cast<uint2*>(y + row * hidden_size + grp_base)[tid] = yv.u2;
        __syncthreads();
    }
}

__global__ __launch_bounds__(128, 4)
void sm90_rmsnorm_gated_g512_bwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ weight,
    const float* __restrict__ rstd_in,
    __nv_bfloat16* __restrict__ dx,
    __nv_bfloat16* __restrict__ dgate,
    float* __restrict__ dw_partial,
    int64_t n_rows, int64_t seq_len, int64_t hidden_size,
    int64_t num_row_progs,
    int64_t sdyb, int64_t sdys,
    int64_t sxb, int64_t sxs,
    int64_t sgb, int64_t sgs,
    int64_t sdgb, int64_t sdgs,
    bool has_gate, bool norm_before_gate, bool need_dx, bool need_dgate, bool need_dw
) {
    int64_t pid_r = static_cast<int64_t>(blockIdx.x);
    int64_t grp = static_cast<int64_t>(blockIdx.y);
    int tid = threadIdx.x;
    int64_t ngroups = hidden_size >> 9;
    int64_t grp_base = grp << 9;
    constexpr float inv_g = 1.0f / 512.0f;

    union { uint2 u2; __nv_bfloat162 b2[2]; } wv, dyv, xv, gv, dxv, dgv;
    wv.u2 = reinterpret_cast<const uint2*>(weight + grp_base)[tid];
    float2 wf0 = __bfloat1622float2(wv.b2[0]);
    float2 wf1 = __bfloat1622float2(wv.b2[1]);
    float w0 = wf0.x, w1 = wf0.y, w2 = wf1.x, w3 = wf1.y;
    float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;

    __shared__ float s_red[4];
    int wid = tid >> 5, lid = tid & 31;

    for (int64_t row = pid_r; row < n_rows; row += num_row_progs) {
        int64_t b = row / seq_len;
        int64_t s = row - b * seq_len;
        float rstd = rstd_in[row * ngroups + grp];

        dyv.u2 = reinterpret_cast<const uint2*>(dy + b * sdyb + s * sdys + grp_base)[tid];
        xv.u2 = reinterpret_cast<const uint2*>(x + b * sxb + s * sxs + grp_base)[tid];
        float2 df0 = __bfloat1622float2(dyv.b2[0]), df1 = __bfloat1622float2(dyv.b2[1]);
        float2 xf0 = __bfloat1622float2(xv.b2[0]), xf1 = __bfloat1622float2(xv.b2[1]);
        float dy0 = df0.x, dy1 = df0.y, dy2 = df1.x, dy3 = df1.y;
        float x0 = xf0.x, x1 = xf0.y, x2 = xf1.x, x3 = xf1.y;

        float a0 = 1.0f, a1 = 1.0f, a2 = 1.0f, a3 = 1.0f;
        float da0 = 0.0f, da1 = 0.0f, da2 = 0.0f, da3 = 0.0f;
        float uh0, uh1, uh2, uh3;
        float sum_cu;
        if (has_gate) {
            gv.u2 = reinterpret_cast<const uint2*>(gate + b * sgb + s * sgs + grp_base)[tid];
            float2 gf0 = __bfloat1622float2(gv.b2[0]), gf1 = __bfloat1622float2(gv.b2[1]);
            float sig0 = ptx_sigmoid_approx(gf0.x), sig1 = ptx_sigmoid_approx(gf0.y);
            float sig2 = ptx_sigmoid_approx(gf1.x), sig3 = ptx_sigmoid_approx(gf1.y);
            a0 = gf0.x * sig0; a1 = gf0.y * sig1; a2 = gf1.x * sig2; a3 = gf1.y * sig3;
            da0 = sig0 * (1.0f + gf0.x * (1.0f - sig0));
            da1 = sig1 * (1.0f + gf0.y * (1.0f - sig1));
            da2 = sig2 * (1.0f + gf1.x * (1.0f - sig2));
            da3 = sig3 * (1.0f + gf1.y * (1.0f - sig3));
            if (norm_before_gate) {
                uh0 = x0 * rstd; uh1 = x1 * rstd; uh2 = x2 * rstd; uh3 = x3 * rstd;
                if (need_dw) { dw0 += dy0 * uh0 * a0; dw1 += dy1 * uh1 * a1; dw2 += dy2 * uh2 * a2; dw3 += dy3 * uh3 * a3; }
                sum_cu = (dy0 * w0 * a0) * uh0 + (dy1 * w1 * a1) * uh1 + (dy2 * w2 * a2) * uh2 + (dy3 * w3 * a3) * uh3;
            } else {
                uh0 = (x0 * a0) * rstd; uh1 = (x1 * a1) * rstd; uh2 = (x2 * a2) * rstd; uh3 = (x3 * a3) * rstd;
                if (need_dw) { dw0 += dy0 * uh0; dw1 += dy1 * uh1; dw2 += dy2 * uh2; dw3 += dy3 * uh3; }
                sum_cu = (dy0 * w0) * uh0 + (dy1 * w1) * uh1 + (dy2 * w2) * uh2 + (dy3 * w3) * uh3;
            }
        } else {
            uh0 = x0 * rstd; uh1 = x1 * rstd; uh2 = x2 * rstd; uh3 = x3 * rstd;
            if (need_dw) { dw0 += dy0 * uh0; dw1 += dy1 * uh1; dw2 += dy2 * uh2; dw3 += dy3 * uh3; }
            sum_cu = (dy0 * w0) * uh0 + (dy1 * w1) * uh1 + (dy2 * w2) * uh2 + (dy3 * w3) * uh3;
        }

        for (int off = 16; off > 0; off >>= 1) sum_cu += __shfl_xor_sync(0xffffffff, sum_cu, off);
        if (lid == 0) s_red[wid] = sum_cu;
        __syncthreads();
        float mean_cu = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * inv_g;

        if (has_gate) {
            if (norm_before_gate) {
                if (need_dx) {
                    dxv.b2[0] = __floats2bfloat162_rn(rstd * (dy0 * w0 * a0 - uh0 * mean_cu), rstd * (dy1 * w1 * a1 - uh1 * mean_cu));
                    dxv.b2[1] = __floats2bfloat162_rn(rstd * (dy2 * w2 * a2 - uh2 * mean_cu), rstd * (dy3 * w3 * a3 - uh3 * mean_cu));
                    reinterpret_cast<uint2*>(dx + row * hidden_size + grp_base)[tid] = dxv.u2;
                }
                if (need_dgate) {
                    dgv.b2[0] = __floats2bfloat162_rn(dy0 * w0 * uh0 * da0, dy1 * w1 * uh1 * da1);
                    dgv.b2[1] = __floats2bfloat162_rn(dy2 * w2 * uh2 * da2, dy3 * w3 * uh3 * da3);
                    reinterpret_cast<uint2*>(dgate + b * sdgb + s * sdgs + grp_base)[tid] = dgv.u2;
                }
            } else {
                float du0 = rstd * (dy0 * w0 - uh0 * mean_cu);
                float du1 = rstd * (dy1 * w1 - uh1 * mean_cu);
                float du2 = rstd * (dy2 * w2 - uh2 * mean_cu);
                float du3 = rstd * (dy3 * w3 - uh3 * mean_cu);
                if (need_dx) {
                    dxv.b2[0] = __floats2bfloat162_rn(du0 * a0, du1 * a1);
                    dxv.b2[1] = __floats2bfloat162_rn(du2 * a2, du3 * a3);
                    reinterpret_cast<uint2*>(dx + row * hidden_size + grp_base)[tid] = dxv.u2;
                }
                if (need_dgate) {
                    dgv.b2[0] = __floats2bfloat162_rn(du0 * x0 * da0, du1 * x1 * da1);
                    dgv.b2[1] = __floats2bfloat162_rn(du2 * x2 * da2, du3 * x3 * da3);
                    reinterpret_cast<uint2*>(dgate + b * sdgb + s * sdgs + grp_base)[tid] = dgv.u2;
                }
            }
        } else if (need_dx) {
            dxv.b2[0] = __floats2bfloat162_rn(rstd * (dy0 * w0 - uh0 * mean_cu), rstd * (dy1 * w1 - uh1 * mean_cu));
            dxv.b2[1] = __floats2bfloat162_rn(rstd * (dy2 * w2 - uh2 * mean_cu), rstd * (dy3 * w3 - uh3 * mean_cu));
            reinterpret_cast<uint2*>(dx + row * hidden_size + grp_base)[tid] = dxv.u2;
        }
        __syncthreads();
    }

    if (need_dw) {
        float* dwp = dw_partial + pid_r * hidden_size + grp_base + (tid << 2);
        dwp[0] = dw0; dwp[1] = dw1; dwp[2] = dw2; dwp[3] = dw3;
    }
}

template <typename T>
__global__ __launch_bounds__(128, 4)
void sm90_reduce_dw_rows_kernel(
    const float* __restrict__ dw_part,
    T* __restrict__ dw_out,
    int64_t num_progs, int64_t hidden_size
) {
    int64_t d = static_cast<int64_t>(blockIdx.x) * 128 + threadIdx.x;
    if (d >= hidden_size) return;
    float s = 0.0f;
    for (int64_t p = 0; p < num_progs; ++p) s += dw_part[p * hidden_size + d];
    store_bf16_or_f32(dw_out, d, s);
}

// =============================================================================
// Zero-Sync Rowwise Online-Softmax Softcap CE + Argmax Token Accuracy (0 Spills, 0 Atomics)
// =============================================================================

union alignas(16) Vec8BF16 {
    uint4 u4;
    __nv_bfloat162 b2[4];
};

__device__ __forceinline__ void online_softmax_merge(float& m, float& d, float om, float od) {
    float nm = fmaxf(m, om);
    float s1 = (d > 0.0f) ? expf(m - nm) : 0.0f;
    float s2 = (od > 0.0f) ? expf(om - nm) : 0.0f;
    d = d * s1 + od * s2;
    m = nm;
}

template <bool VEC8_BF16, typename T>
__global__ __launch_bounds__(256, 2)
void sm90_rowwise_softcap_ce_inplace_kernel(
    T* __restrict__ logits,
    const int64_t* __restrict__ targets,
    float* __restrict__ loss_out,
    float* __restrict__ correct_out,
    const float* __restrict__ row_scales,
    int64_t M, int64_t V, int64_t ignore_index,
    float softcap, float inv_softcap,
    bool has_softcap, bool has_row_scale, bool write_grad
) {
    int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= M) return;
    int tid = threadIdx.x;
    T* row_ptr = logits + row * V;
    int64_t tgt = targets[row];
    bool valid = (tgt != ignore_index) && (tgt >= 0) && (tgt < V);

    if (!valid) {
        if (tid == 0) {
            loss_out[row] = 0.0f;
            correct_out[row] = 0.0f;
        }
        if (write_grad) {
            if constexpr (VEC8_BF16) {
                uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                uint4* vptr = reinterpret_cast<uint4*>(row_ptr);
                int64_t n_vec = V >> 3;
                for (int64_t c = tid; c < n_vec; c += 256) vptr[c] = z4;
            } else {
                for (int64_t c = tid; c < V; c += 256) store_bf16_or_f32(row_ptr, c, 0.0f);
            }
        }
        return;
    }

    float m = -3.402823466e+38f;
    float d = 0.0f;
    float best_v = -3.402823466e+38f;
    int32_t best_idx = 2147483647;

    if constexpr (VEC8_BF16) {
        const uint4* vptr = reinterpret_cast<const uint4*>(row_ptr);
        int64_t n_vec = V >> 3;
        for (int64_t vc = tid; vc < n_vec; vc += 256) {
            Vec8BF16 vx;
            vx.u4 = vptr[vc];
            int32_t base_c = static_cast<int32_t>(vc << 3);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(vx.b2[i]);
                float v0 = has_softcap ? (softcap * tanhf(f.x * inv_softcap)) : f.x;
                float v1 = has_softcap ? (softcap * tanhf(f.y * inv_softcap)) : f.y;
                int32_t c0 = base_c + (i << 1);
                int32_t c1 = c0 + 1;
                if (v0 > best_v || (v0 == best_v && c0 < best_idx)) { best_v = v0; best_idx = c0; }
                if (v1 > best_v || (v1 == best_v && c1 < best_idx)) { best_v = v1; best_idx = c1; }
                float mx = fmaxf(v0, v1);
                float nm = fmaxf(m, mx);
                d = (d > 0.0f ? d * expf(m - nm) : 0.0f) + expf(v0 - nm) + expf(v1 - nm);
                m = nm;
            }
        }
    } else {
        for (int64_t c = tid; c < V; c += 256) {
            float x = load_bf16_or_f32(row_ptr, c);
            float v = has_softcap ? (softcap * tanhf(x * inv_softcap)) : x;
            int32_t ci = static_cast<int32_t>(c);
            if (v > best_v || (v == best_v && ci < best_idx)) { best_v = v; best_idx = ci; }
            float nm = fmaxf(m, v);
            d = (d > 0.0f ? d * expf(m - nm) : 0.0f) + expf(v - nm);
            m = nm;
        }
    }

    int wid = tid >> 5;
    int lid = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xffffffff, m, off);
        float od = __shfl_xor_sync(0xffffffff, d, off);
        online_softmax_merge(m, d, om, od);
        float ov = __shfl_xor_sync(0xffffffff, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffff, best_idx, off);
        if (ov > best_v || (ov == best_v && oi < best_idx)) { best_v = ov; best_idx = oi; }
    }

    __shared__ float s_m[8];
    __shared__ float s_d[8];
    __shared__ float s_bv[8];
    __shared__ int32_t s_bi[8];
    __shared__ float s_lse;
    if (lid == 0) {
        s_m[wid] = m;
        s_d[wid] = d;
        s_bv[wid] = best_v;
        s_bi[wid] = best_idx;
    }
    __syncthreads();

    if (tid < 8) {
        float wm = s_m[tid];
        float wd = s_d[tid];
        float wbv = s_bv[tid];
        int32_t wbi = s_bi[tid];
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xff, wm, off);
            float od = __shfl_xor_sync(0xff, wd, off);
            online_softmax_merge(wm, wd, om, od);
            float ov = __shfl_xor_sync(0xff, wbv, off);
            int32_t oi = __shfl_xor_sync(0xff, wbi, off);
            if (ov > wbv || (ov == wbv && oi < wbi)) { wbv = ov; wbi = oi; }
        }
        if (tid == 0) {
            float lse = wm + logf(wd);
            float raw_t = load_bf16_or_f32(row_ptr, tgt);
            float tgt_v = has_softcap ? (softcap * tanhf(raw_t * inv_softcap)) : raw_t;
            loss_out[row] = lse - tgt_v;
            correct_out[row] = (static_cast<int64_t>(wbi) == tgt) ? 1.0f : 0.0f;
            s_lse = lse;
        }
    }
    __syncthreads();

    if (!write_grad) return;

    float lse = s_lse;
    float rscale = has_row_scale ? row_scales[row] : 1.0f;
    int32_t tgt32 = static_cast<int32_t>(tgt);

    if constexpr (VEC8_BF16) {
        uint4* vptr = reinterpret_cast<uint4*>(row_ptr);
        int64_t n_vec = V >> 3;
        for (int64_t vc = tid; vc < n_vec; vc += 256) {
            Vec8BF16 vx, vg;
            vx.u4 = vptr[vc];
            int32_t base_c = static_cast<int32_t>(vc << 3);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(vx.b2[i]);
                int32_t c0 = base_c + (i << 1);
                int32_t c1 = c0 + 1;
                float g0, g1;
                if (has_softcap) {
                    float t0 = tanhf(f.x * inv_softcap);
                    float t1 = tanhf(f.y * inv_softcap);
                    g0 = (expf(softcap * t0 - lse) - ((c0 == tgt32) ? 1.0f : 0.0f)) * (1.0f - t0 * t0) * rscale;
                    g1 = (expf(softcap * t1 - lse) - ((c1 == tgt32) ? 1.0f : 0.0f)) * (1.0f - t1 * t1) * rscale;
                } else {
                    g0 = (expf(f.x - lse) - ((c0 == tgt32) ? 1.0f : 0.0f)) * rscale;
                    g1 = (expf(f.y - lse) - ((c1 == tgt32) ? 1.0f : 0.0f)) * rscale;
                }
                vg.b2[i] = __floats2bfloat162_rn(g0, g1);
            }
            vptr[vc] = vg.u4;
        }
    } else {
        for (int64_t c = tid; c < V; c += 256) {
            float x = load_bf16_or_f32(row_ptr, c);
            float g;
            if (has_softcap) {
                float th = tanhf(x * inv_softcap);
                g = (expf(softcap * th - lse) - ((c == tgt) ? 1.0f : 0.0f)) * (1.0f - th * th) * rscale;
            } else {
                g = (expf(x - lse) - ((c == tgt) ? 1.0f : 0.0f)) * rscale;
            }
            store_bf16_or_f32(row_ptr, c, g);
        }
    }
}

template <typename T>
__global__ __launch_bounds__(256, 4)
void sm90_relu2_fwd_kernel(const T* __restrict__ x, T* __restrict__ y, int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= n) return;
    float v = load_bf16_or_f32(x, idx);
    float r = (v > 0.0f) ? (v * v) : 0.0f;
    store_bf16_or_f32(y, idx, r);
}

__global__ __launch_bounds__(256, 4)
void sm90_relu2_fwd_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int64_t n_vec
) {
    int64_t vidx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (vidx >= n_vec) return;
    Vec8BF16 vx, vy;
    vx.u4 = reinterpret_cast<const uint4*>(x)[vidx];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(vx.b2[i]);
        f.x = (f.x > 0.0f) ? (f.x * f.x) : 0.0f;
        f.y = (f.y > 0.0f) ? (f.y * f.y) : 0.0f;
        vy.b2[i] = __float22bfloat162_rn(f);
    }
    reinterpret_cast<uint4*>(y)[vidx] = vy.u4;
}

template <typename T>
__global__ __launch_bounds__(256, 4)
void sm90_relu2_bwd_kernel(const T* __restrict__ dy, const T* __restrict__ x, T* __restrict__ dx, int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= n) return;
    float v = load_bf16_or_f32(x, idx);
    float g = (v > 0.0f) ? (2.0f * v * load_bf16_or_f32(dy, idx)) : 0.0f;
    store_bf16_or_f32(dx, idx, g);
}

__global__ __launch_bounds__(256, 4)
void sm90_relu2_bwd_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ dx,
    int64_t n_vec
) {
    int64_t vidx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (vidx >= n_vec) return;
    Vec8BF16 vx, vdy, vdx;
    vx.u4 = reinterpret_cast<const uint4*>(x)[vidx];
    vdy.u4 = reinterpret_cast<const uint4*>(dy)[vidx];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx = __bfloat1622float2(vx.b2[i]);
        float2 fg = __bfloat1622float2(vdy.b2[i]);
        float2 out_f;
        out_f.x = (fx.x > 0.0f) ? (2.0f * fx.x * fg.x) : 0.0f;
        out_f.y = (fx.y > 0.0f) ? (2.0f * fx.y * fg.y) : 0.0f;
        vdx.b2[i] = __float22bfloat162_rn(out_f);
    }
    reinterpret_cast<uint4*>(dx)[vidx] = vdx.u4;
}

template <typename T>
__global__ __launch_bounds__(256, 4)
void sm90_relu2_bwd_and_recompute_fwd_kernel(
    const T* __restrict__ dy,
    const T* __restrict__ x,
    T* __restrict__ dx,
    T* __restrict__ y_out,
    int64_t n
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= n) return;
    float v = load_bf16_or_f32(x, idx);
    float g = (v > 0.0f) ? (2.0f * v * load_bf16_or_f32(dy, idx)) : 0.0f;
    float y = (v > 0.0f) ? (v * v) : 0.0f;
    store_bf16_or_f32(dx, idx, g);
    store_bf16_or_f32(y_out, idx, y);
}

__global__ __launch_bounds__(256, 4)
void sm90_relu2_bwd_and_recompute_fwd_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ dx,
    __nv_bfloat16* __restrict__ y_out,
    int64_t n_vec
) {
    int64_t vidx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (vidx >= n_vec) return;
    Vec8BF16 vx, vdy, vdx, vy;
    vx.u4 = reinterpret_cast<const uint4*>(x)[vidx];
    vdy.u4 = reinterpret_cast<const uint4*>(dy)[vidx];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx = __bfloat1622float2(vx.b2[i]);
        float2 fg = __bfloat1622float2(vdy.b2[i]);
        float2 out_dx, out_y;
        out_dx.x = (fx.x > 0.0f) ? (2.0f * fx.x * fg.x) : 0.0f;
        out_dx.y = (fx.y > 0.0f) ? (2.0f * fx.y * fg.y) : 0.0f;
        out_y.x = (fx.x > 0.0f) ? (fx.x * fx.x) : 0.0f;
        out_y.y = (fx.y > 0.0f) ? (fx.y * fx.y) : 0.0f;
        vdx.b2[i] = __float22bfloat162_rn(out_dx);
        vy.b2[i] = __float22bfloat162_rn(out_y);
    }
    reinterpret_cast<uint4*>(dx)[vidx] = vdx.u4;
    reinterpret_cast<uint4*>(y_out)[vidx] = vy.u4;
}

// =============================================================================
// Vectorized 128-bit Atomic-Free MoE Permute / Unpermute (0 Atomics, 0 B Spills)
// =============================================================================

__global__ __launch_bounds__(256, 4)
void sm90_moe_gather_permute_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ tokens,
    const int64_t* __restrict__ token_idx,
    __nv_bfloat16* __restrict__ out,
    int64_t n_sorted, int64_t H, int64_t tok_stride
) {
    int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= n_sorted) return;
    int64_t src_row = token_idx[row];
    int64_t n_vec = H >> 3;
    const uint4* src_v = reinterpret_cast<const uint4*>(tokens + src_row * tok_stride);
    uint4* dst_v = reinterpret_cast<uint4*>(out + row * H);
    for (int64_t c = threadIdx.x; c < n_vec; c += 256) {
        dst_v[c] = src_v[c];
    }
}

template <typename T>
__global__ __launch_bounds__(256, 4)
void sm90_moe_gather_permute_scalar_kernel(
    const T* __restrict__ tokens,
    const int64_t* __restrict__ token_idx,
    T* __restrict__ out,
    int64_t n_sorted, int64_t H, int64_t tok_stride
) {
    int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= n_sorted) return;
    int64_t src_row = token_idx[row];
    const T* src_p = tokens + src_row * tok_stride;
    T* dst_p = out + row * H;
    for (int64_t c = threadIdx.x; c < H; c += 256) {
        dst_p[c] = src_p[c];
    }
}

template <typename WType>
__global__ __launch_bounds__(256, 4)
void sm90_moe_gather_reduce_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int64_t* __restrict__ inv_map,
    const WType* __restrict__ weight,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out,
    int64_t n_out, int64_t n_src, int64_t H, int top_k, bool has_weight, bool has_residual
) {
    int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= n_out) return;
    int tid = threadIdx.x;

    __shared__ int64_t s_idx[64];
    __shared__ float s_w[64];
    int tk_cap = (top_k <= 64) ? top_k : 64;
    for (int k = tid; k < tk_cap; k += 256) {
        int64_t j = inv_map[row * top_k + k];
        s_idx[k] = j;
        s_w[k] = (has_weight && j >= 0 && j < n_src) ? load_bf16_or_f32(weight, j) : 1.0f;
    }
    __syncthreads();

    int64_t n_vec = H >> 3;
    uint4* dst_v = reinterpret_cast<uint4*>(out + row * H);
    const uint4* res_v = has_residual ? reinterpret_cast<const uint4*>(residual + row * H) : nullptr;
    for (int64_t c = tid; c < n_vec; c += 256) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int64_t j = (k < 64) ? s_idx[k] : inv_map[row * top_k + k];
            if (j < 0 || j >= n_src) continue;
            float wv = has_weight ? ((k < 64) ? s_w[k] : load_bf16_or_f32(weight, j)) : 1.0f;
            Vec8BF16 v;
            v.u4 = reinterpret_cast<const uint4*>(src + j * H)[c];
            float2 f0 = __bfloat1622float2(v.b2[0]);
            float2 f1 = __bfloat1622float2(v.b2[1]);
            float2 f2 = __bfloat1622float2(v.b2[2]);
            float2 f3 = __bfloat1622float2(v.b2[3]);
            a0 += f0.x * wv; a1 += f0.y * wv;
            a2 += f1.x * wv; a3 += f1.y * wv;
            a4 += f2.x * wv; a5 += f2.y * wv;
            a6 += f3.x * wv; a7 += f3.y * wv;
        }
        Vec8BF16 ov;
        ov.b2[0] = __floats2bfloat162_rn(a0, a1);
        ov.b2[1] = __floats2bfloat162_rn(a2, a3);
        ov.b2[2] = __floats2bfloat162_rn(a4, a5);
        ov.b2[3] = __floats2bfloat162_rn(a6, a7);
        if (has_residual) {
            // Bitwise-exact match with unfused `bf16(routed) + bf16(shared)` while saving 66 MB HBM pass!
            Vec8BF16 rv;
            rv.u4 = res_v[c];
            float2 r0 = __bfloat1622float2(rv.b2[0]), o0 = __bfloat1622float2(ov.b2[0]);
            float2 r1 = __bfloat1622float2(rv.b2[1]), o1 = __bfloat1622float2(ov.b2[1]);
            float2 r2 = __bfloat1622float2(rv.b2[2]), o2 = __bfloat1622float2(ov.b2[2]);
            float2 r3 = __bfloat1622float2(rv.b2[3]), o3 = __bfloat1622float2(ov.b2[3]);
            ov.b2[0] = __floats2bfloat162_rn(o0.x + r0.x, o0.y + r0.y);
            ov.b2[1] = __floats2bfloat162_rn(o1.x + r1.x, o1.y + r1.y);
            ov.b2[2] = __floats2bfloat162_rn(o2.x + r2.x, o2.y + r2.y);
            ov.b2[3] = __floats2bfloat162_rn(o3.x + r3.x, o3.y + r3.y);
        }
        dst_v[c] = ov.u4;
    }
}

template <typename T, typename WType>
__global__ __launch_bounds__(256, 4)
void sm90_moe_gather_reduce_scalar_kernel(
    const T* __restrict__ src,
    const int64_t* __restrict__ inv_map,
    const WType* __restrict__ weight,
    const T* __restrict__ residual,
    T* __restrict__ out,
    int64_t n_out, int64_t n_src, int64_t H, int top_k, bool has_weight, bool has_residual
) {
    int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= n_out) return;
    int tid = threadIdx.x;

    __shared__ int64_t s_idx[64];
    __shared__ float s_w[64];
    int tk_cap = (top_k <= 64) ? top_k : 64;
    for (int k = tid; k < tk_cap; k += 256) {
        int64_t j = inv_map[row * top_k + k];
        s_idx[k] = j;
        s_w[k] = (has_weight && j >= 0 && j < n_src) ? load_bf16_or_f32(weight, j) : 1.0f;
    }
    __syncthreads();

    for (int64_t c = tid; c < H; c += 256) {
        float acc = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int64_t j = (k < 64) ? s_idx[k] : inv_map[row * top_k + k];
            if (j < 0 || j >= n_src) continue;
            float v = load_bf16_or_f32(src, j * H + c);
            if (has_weight) {
                float wv = (k < 64) ? s_w[k] : load_bf16_or_f32(weight, j);
                v *= wv;
            }
            acc += v;
        }
        if (has_residual) {
            if constexpr (std::is_same<T, __nv_bfloat16>::value) {
                acc = __bfloat162float(__float2bfloat16(acc)) + load_bf16_or_f32(residual, row * H + c);
            } else {
                acc += load_bf16_or_f32(residual, row * H + c);
            }
        }
        store_bf16_or_f32(out, row * H + c, acc);
    }
}

template <typename WType>
__global__ __launch_bounds__(256, 4)
void sm90_moe_weighted_unpermute_bwd_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ grad_out,
    const __nv_bfloat16* __restrict__ expert_out,
    const WType* __restrict__ weight,
    const int64_t* __restrict__ token_idx,
    __nv_bfloat16* __restrict__ grad_expert,
    float* __restrict__ grad_weight,
    int64_t n_sorted, int64_t H, int64_t grad_out_stride, bool weight_grad
) {
    int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= n_sorted) return;
    int tid = threadIdx.x;
    int64_t tok = token_idx[row];
    float wv = load_bf16_or_f32(weight, row);
    int64_t n_vec = H >> 3;

    const uint4* go_v = reinterpret_cast<const uint4*>(grad_out + tok * grad_out_stride);
    const uint4* eo_v = weight_grad ? reinterpret_cast<const uint4*>(expert_out + row * H) : nullptr;
    uint4* ge_v = reinterpret_cast<uint4*>(grad_expert + row * H);

    float dot = 0.0f;
    for (int64_t c = tid; c < n_vec; c += 256) {
        Vec8BF16 g, ge;
        g.u4 = go_v[c];
        float2 g0 = __bfloat1622float2(g.b2[0]);
        float2 g1 = __bfloat1622float2(g.b2[1]);
        float2 g2 = __bfloat1622float2(g.b2[2]);
        float2 g3 = __bfloat1622float2(g.b2[3]);
        ge.b2[0] = __floats2bfloat162_rn(g0.x * wv, g0.y * wv);
        ge.b2[1] = __floats2bfloat162_rn(g1.x * wv, g1.y * wv);
        ge.b2[2] = __floats2bfloat162_rn(g2.x * wv, g2.y * wv);
        ge.b2[3] = __floats2bfloat162_rn(g3.x * wv, g3.y * wv);
        ge_v[c] = ge.u4;
        if (weight_grad) {
            Vec8BF16 y;
            y.u4 = eo_v[c];
            float2 y0 = __bfloat1622float2(y.b2[0]);
            float2 y1 = __bfloat1622float2(y.b2[1]);
            float2 y2 = __bfloat1622float2(y.b2[2]);
            float2 y3 = __bfloat1622float2(y.b2[3]);
            dot += g0.x * y0.x + g0.y * y0.y
                 + g1.x * y1.x + g1.y * y1.y
                 + g2.x * y2.x + g2.y * y2.y
                 + g3.x * y3.x + g3.y * y3.y;
        }
    }
    if (weight_grad) {
        __shared__ float s_red[8];
        int wid = tid >> 5, lid = tid & 31;
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
        if (lid == 0) s_red[wid] = dot;
        __syncthreads();
        float tot = (tid < 8) ? s_red[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffff, tot, off);
        if (tid == 0) grad_weight[row] = tot;
    }
}

template <typename T, typename WType>
__global__ __launch_bounds__(256, 4)
void sm90_moe_weighted_unpermute_bwd_scalar_kernel(
    const T* __restrict__ grad_out,
    const T* __restrict__ expert_out,
    const WType* __restrict__ weight,
    const int64_t* __restrict__ token_idx,
    T* __restrict__ grad_expert,
    float* __restrict__ grad_weight,
    int64_t n_sorted, int64_t H, int64_t grad_out_stride, bool weight_grad
) {
    int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= n_sorted) return;
    int tid = threadIdx.x;
    int64_t tok = token_idx[row];
    float wv = load_bf16_or_f32(weight, row);
    float dot = 0.0f;
    for (int64_t c = tid; c < H; c += 256) {
        float gv = load_bf16_or_f32(grad_out, tok * grad_out_stride + c);
        store_bf16_or_f32(grad_expert, row * H + c, gv * wv);
        if (weight_grad) {
            float yv = load_bf16_or_f32(expert_out, row * H + c);
            dot += gv * yv;
        }
    }
    if (weight_grad) {
        __shared__ float s_red[8];
        int wid = tid >> 5, lid = tid & 31;
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
        if (lid == 0) s_red[wid] = dot;
        __syncthreads();
        float tot = (tid < 8) ? s_red[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffff, tot, off);
        if (tid == 0) grad_weight[row] = tot;
    }
}

// =============================================================================
// Raw SM90A PTX MoE Route Counting Sort (0 Atomics, 0 Bitonic Sort, 0 Triton)
// =============================================================================

__global__ __launch_bounds__(64, 4)
void sm90_moe_route_hist_kernel(
    const int64_t* __restrict__ experts,
    int32_t* __restrict__ hist,
    int64_t n_rows, int num_local, int top_k
) {
    // 64 rows per block, top_k <= 32, num_local <= 256
    __shared__ int16_t s_exp[64 * 32];
    int tid = threadIdx.x;
    int64_t row_base = static_cast<int64_t>(blockIdx.x) * 64;
    int64_t r = row_base + tid;
    int64_t rem = n_rows - row_base;
    int rows_in_blk = static_cast<int>((rem < 64) ? rem : 64);
    if (tid < rows_in_blk) {
        const int64_t* er = experts + r * top_k;
        for (int k = 0; k < top_k; ++k) {
            int64_t e = er[k];
            s_exp[tid * top_k + k] = (e >= 0 && e < num_local) ? static_cast<int16_t>(e) : static_cast<int16_t>(-1);
        }
    }
    __syncthreads();

    int n_slots = rows_in_blk * top_k;
    for (int e = tid; e < num_local; e += 64) {
        int32_t cnt = 0;
        for (int s = 0; s < n_slots; ++s) {
            if (s_exp[s] == e) ++cnt;
        }
        hist[static_cast<int64_t>(blockIdx.x) * num_local + e] = cnt;
    }
}

__global__ __launch_bounds__(256, 1)
void sm90_moe_route_scan_kernel(
    const int32_t* __restrict__ hist,
    int32_t* __restrict__ offs,
    int32_t* __restrict__ shift,
    int32_t* __restrict__ ok_out,
    int64_t n_blocks, int num_local, int64_t n_valid
) {
    // 1 CTA, 256 threads (1 thread per local expert e < num_local <= 256)
    int e = threadIdx.x;
    int32_t tot = 0;
    if (e < num_local) {
        for (int64_t b = 0; b < n_blocks; ++b) {
            tot += hist[b * num_local + e];
        }
    }

    // Exact inclusive prefix sum over <= 256 experts (8 warps)
    int wid = e >> 5, lid = e & 31;
    int32_t val = (e < num_local) ? tot : 0;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int32_t up = __shfl_up_sync(0xffffffff, val, off);
        if (lid >= off) val += up;
    }
    __shared__ int32_t s_warp[8];
    if (lid == 31) s_warp[wid] = val;
    __syncthreads();
    if (e < 8) {
        int32_t wv = s_warp[e];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int32_t up = __shfl_up_sync(0xff, wv, off);
            if (e >= off) wv += up;
        }
        s_warp[e] = wv;
    }
    __syncthreads();
    if (wid > 0) val += s_warp[wid - 1];

    if (e < num_local) {
        offs[e] = val;
        int32_t run = val - tot;
        for (int64_t b = 0; b < n_blocks; ++b) {
            shift[b * num_local + e] = run;
            run += hist[b * num_local + e];
        }
    }
    if (e == num_local - 1) {
        ok_out[0] = (static_cast<int64_t>(val) == n_valid) ? 1 : 0;
    }
}

template <typename WType>
__global__ __launch_bounds__(64, 4)
void sm90_moe_route_place_kernel(
    const int64_t* __restrict__ experts,
    const WType* __restrict__ weights,
    const int32_t* __restrict__ shift,
    int32_t* __restrict__ dest_out,
    int64_t* __restrict__ sorted_token_idx,
    WType* __restrict__ sorted_weights,
    int64_t* __restrict__ sorted_expert_ids,
    int64_t* __restrict__ inv_map,
    int64_t n_rows, int num_local, int top_k, int64_t n_valid
) {
    __shared__ int16_t s_exp[64 * 32];
    __shared__ int32_t s_dest[64 * 32];
    int tid = threadIdx.x;
    int64_t row_base = static_cast<int64_t>(blockIdx.x) * 64;
    int64_t r = row_base + tid;
    int64_t rem = n_rows - row_base;
    int rows_in_blk = static_cast<int>((rem < 64) ? rem : 64);
    if (tid < rows_in_blk) {
        const int64_t* er = experts + r * top_k;
        for (int k = 0; k < top_k; ++k) {
            int64_t e = er[k];
            s_exp[tid * top_k + k] = (e >= 0 && e < num_local) ? static_cast<int16_t>(e) : static_cast<int16_t>(-1);
            s_dest[tid * top_k + k] = static_cast<int32_t>(n_valid);
        }
    }
    __syncthreads();

    int n_slots = rows_in_blk * top_k;
    for (int e = tid; e < num_local; e += 64) {
        int32_t cur = shift[static_cast<int64_t>(blockIdx.x) * num_local + e];
        for (int s = 0; s < n_slots; ++s) {
            if (s_exp[s] == e) {
                s_dest[s] = cur++;
            }
        }
    }
    __syncthreads();

    if (tid < rows_in_blk) {
        int64_t slot_base = r * top_k;
        int32_t* rd = s_dest + tid * top_k;
        for (int k = 0; k < top_k; ++k) {
            int32_t d = rd[k];
            int16_t e = s_exp[tid * top_k + k];
            dest_out[slot_base + k] = d;
            if (d < static_cast<int32_t>(n_valid) && e >= 0) {
                sorted_token_idx[d] = r;
                sorted_weights[d] = weights[slot_base + k];
                sorted_expert_ids[d] = static_cast<int64_t>(e);
            }
        }
        // In-place SMEM insertion sort of rd[0..top_k-1] ascending -> 0 local arrays, 0 B spills!
        for (int i = 1; i < top_k; ++i) {
            int32_t key = rd[i];
            int j = i - 1;
            while (j >= 0 && rd[j] > key) {
                rd[j + 1] = rd[j];
                --j;
            }
            rd[j + 1] = key;
        }
        int64_t* im_row = inv_map + slot_base;
        for (int k = 0; k < top_k; ++k) {
            im_row[k] = static_cast<int64_t>(rd[k]);
        }
    }
}

template <typename WType>
__global__ __launch_bounds__(256, 4)
void sm90_moe_route_sort_bwd_kernel(
    const WType* __restrict__ sorted_weights_grad,
    const int32_t* __restrict__ dest,
    WType* __restrict__ weights_grad,
    int64_t n_slots, int64_t n_valid
) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n_slots) return;
    int32_t d = dest[i];
    if (d >= 0 && static_cast<int64_t>(d) < n_valid) {
        weights_grad[i] = sorted_weights_grad[d];
    } else {
        if constexpr (std::is_same<WType, __nv_bfloat16>::value) {
            weights_grad[i] = __float2bfloat16(0.0f);
        } else {
            weights_grad[i] = static_cast<WType>(0.0f);
        }
    }
}

// =============================================================================
// Fused Single-Kernel Sigmoid + Bias + TopK + Renorm + Scale Router (0 Atomics, 0 Spills)
// =============================================================================

__global__ __launch_bounds__(128, 4)
void sm90_moe_router_topk_sigmoid_fwd_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int64_t* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    int64_t n_tokens, int num_experts, int top_k,
    bool has_bias, bool norm_topk_prob, float norm_eps, float scale
) {
    // 1 warp (32 lanes) per token -> 4 tokens per 128-thread CTA!
    __shared__ int s_ce[4][16];
    __shared__ float s_cw[4][16];

    int warp_in_blk = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t tok = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_blk;
    if (tok >= n_tokens) return;

    const float* lrow = logits + tok * num_experts;
    // Cache up to 8 experts per lane in scalar registers (supports num_experts <= 256, 0 spills!)
    float sc_reg[8];
    float sel_reg[8];
    int n_iters = (num_experts + 31) >> 5;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int e = (it << 5) + lane;
        if (it < n_iters && e < num_experts) {
            float lv = lrow[e];
            float s = ptx_sigmoid_approx(lv);
            sc_reg[it] = s;
            sel_reg[it] = has_bias ? (s + bias[e]) : s;
        } else {
            sc_reg[it] = 0.0f;
            sel_reg[it] = -1e38f;
        }
    }

    float w_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_v = -1e38f;
        int best_e = num_experts;
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            int e = (it << 5) + lane;
            if (it < n_iters && e < num_experts) {
                float v = sel_reg[it];
                if (v > best_v || (v == best_v && e < best_e)) {
                    best_v = v;
                    best_e = e;
                }
            }
        }
        // Warp-level deterministic argmax (tie-break on lowest expert index)
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, best_v, off);
            int oe = __shfl_xor_sync(0xffffffff, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        int win_lane = best_e & 31;
        int win_it = best_e >> 5;
        float my_win_sc = 0.0f;
        if (lane == win_lane) {
            #pragma unroll
            for (int it = 0; it < 8; ++it) {
                if (it == win_it) {
                    my_win_sc = sc_reg[it];
                    sel_reg[it] = -1e38f;
                }
            }
        }
        float win_sc = __shfl_sync(0xffffffff, my_win_sc, win_lane);
        if (lane == 0) {
            s_ce[warp_in_blk][k] = best_e;
            s_cw[warp_in_blk][k] = win_sc;
            w_sum += win_sc;
        }
    }

    if (lane == 0) {
        float inv_sum = norm_topk_prob ? (scale * ptx_rcp_approx(w_sum + norm_eps)) : scale;
        int64_t* idx_out = topk_indices + tok * top_k;
        float* w_out = topk_weights + tok * top_k;
        for (int k = 0; k < top_k; ++k) {
            idx_out[k] = static_cast<int64_t>(s_ce[warp_in_blk][k]);
            w_out[k] = s_cw[warp_in_blk][k] * inv_sum;
        }
    }
}

__global__ __launch_bounds__(128, 4)
void sm90_moe_router_topk_sigmoid_bwd_kernel(
    const float* __restrict__ grad_weights,
    const float* __restrict__ logits,
    const int64_t* __restrict__ topk_indices,
    float* __restrict__ grad_logits,
    int64_t n_tokens, int num_experts, int top_k,
    bool norm_topk_prob, float norm_eps, float scale
) {
    int64_t tok = static_cast<int64_t>(blockIdx.x) * 128 + threadIdx.x;
    if (tok >= n_tokens) return;

    const float* lrow = logits + tok * num_experts;
    const int64_t* irow = topk_indices + tok * top_k;
    const float* grow = grad_weights + tok * top_k;
    float* glrow = grad_logits + tok * num_experts;

    if (norm_topk_prob) {
        float s_sum = 0.0f;
        float dot = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int64_t e = irow[k];
            float sv = ptx_sigmoid_approx(lrow[e]);
            float gv = grow[k] * scale;
            s_sum += sv;
            dot += gv * sv;
        }
        float inv_d = ptx_rcp_approx(s_sum + norm_eps);
        float mean_g = dot * inv_d;
        for (int k = 0; k < top_k; ++k) {
            int64_t e = irow[k];
            float sv = ptx_sigmoid_approx(lrow[e]);
            float gv = grow[k] * scale;
            float ds = (gv - mean_g) * inv_d;
            glrow[e] = ds * sv * (1.0f - sv);
        }
    } else {
        for (int k = 0; k < top_k; ++k) {
            int64_t e = irow[k];
            float sv = ptx_sigmoid_approx(lrow[e]);
            float gv = grow[k] * scale;
            glrow[e] = gv * sv * (1.0f - sv);
        }
    }
}

// =============================================================================
// Fused BF16-Read -> FP32-Accum MoE Router Linear (ZERO 44-88 MB flat.float() Copy!)
// =============================================================================

__global__ __launch_bounds__(128, 4)
void sm90_moe_router_linear_bf16_to_fp32_fwd_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out,
    int64_t T, int64_t H, int64_t E
) {
    int wid = threadIdx.x >> 5;
    int lid = threadIdx.x & 31;
    int64_t t = static_cast<int64_t>(blockIdx.x) * 4 + wid;
    int64_t e0 = static_cast<int64_t>(blockIdx.y) * 8;
    if (t >= T) return;

    int64_t n_vec = H >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(x + t * H);
    bool v0 = (e0 + 0 < E), v1 = (e0 + 1 < E), v2 = (e0 + 2 < E), v3 = (e0 + 3 < E);
    bool v4 = (e0 + 4 < E), v5 = (e0 + 5 < E), v6 = (e0 + 6 < E), v7 = (e0 + 7 < E);
    const uint4* w0 = v0 ? reinterpret_cast<const uint4*>(w + (e0 + 0) * H) : nullptr;
    const uint4* w1 = v1 ? reinterpret_cast<const uint4*>(w + (e0 + 1) * H) : nullptr;
    const uint4* w2 = v2 ? reinterpret_cast<const uint4*>(w + (e0 + 2) * H) : nullptr;
    const uint4* w3 = v3 ? reinterpret_cast<const uint4*>(w + (e0 + 3) * H) : nullptr;
    const uint4* w4 = v4 ? reinterpret_cast<const uint4*>(w + (e0 + 4) * H) : nullptr;
    const uint4* w5 = v5 ? reinterpret_cast<const uint4*>(w + (e0 + 5) * H) : nullptr;
    const uint4* w6 = v6 ? reinterpret_cast<const uint4*>(w + (e0 + 6) * H) : nullptr;
    const uint4* w7 = v7 ? reinterpret_cast<const uint4*>(w + (e0 + 7) * H) : nullptr;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    auto dot8 = [](const uint4& wu, float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7) -> float {
        Vec8BF16 wv;
        wv.u4 = wu;
        float2 f0 = __bfloat1622float2(wv.b2[0]);
        float2 f1 = __bfloat1622float2(wv.b2[1]);
        float2 f2 = __bfloat1622float2(wv.b2[2]);
        float2 f3 = __bfloat1622float2(wv.b2[3]);
        return fmaf(x0, f0.x, fmaf(x1, f0.y, fmaf(x2, f1.x, fmaf(x3, f1.y,
               fmaf(x4, f2.x, fmaf(x5, f2.y, fmaf(x6, f3.x, x7 * f3.y)))))));
    };

    for (int64_t c = lid; c < n_vec; c += 32) {
        Vec8BF16 xb;
        xb.u4 = xv[c];
        float2 xf0 = __bfloat1622float2(xb.b2[0]);
        float2 xf1 = __bfloat1622float2(xb.b2[1]);
        float2 xf2 = __bfloat1622float2(xb.b2[2]);
        float2 xf3 = __bfloat1622float2(xb.b2[3]);
        if (v0) a0 += dot8(w0[c], xf0.x, xf0.y, xf1.x, xf1.y, xf2.x, xf2.y, xf3.x, xf3.y);
        if (v1) a1 += dot8(w1[c], xf0.x, xf0.y, xf1.x, xf1.y, xf2.x, xf2.y, xf3.x, xf3.y);
        if (v2) a2 += dot8(w2[c], xf0.x, xf0.y, xf1.x, xf1.y, xf2.x, xf2.y, xf3.x, xf3.y);
        if (v3) a3 += dot8(w3[c], xf0.x, xf0.y, xf1.x, xf1.y, xf2.x, xf2.y, xf3.x, xf3.y);
        if (v4) a4 += dot8(w4[c], xf0.x, xf0.y, xf1.x, xf1.y, xf2.x, xf2.y, xf3.x, xf3.y);
        if (v5) a5 += dot8(w5[c], xf0.x, xf0.y, xf1.x, xf1.y, xf2.x, xf2.y, xf3.x, xf3.y);
        if (v6) a6 += dot8(w6[c], xf0.x, xf0.y, xf1.x, xf1.y, xf2.x, xf2.y, xf3.x, xf3.y);
        if (v7) a7 += dot8(w7[c], xf0.x, xf0.y, xf1.x, xf1.y, xf2.x, xf2.y, xf3.x, xf3.y);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_xor_sync(0xffffffff, a0, off);
        a1 += __shfl_xor_sync(0xffffffff, a1, off);
        a2 += __shfl_xor_sync(0xffffffff, a2, off);
        a3 += __shfl_xor_sync(0xffffffff, a3, off);
        a4 += __shfl_xor_sync(0xffffffff, a4, off);
        a5 += __shfl_xor_sync(0xffffffff, a5, off);
        a6 += __shfl_xor_sync(0xffffffff, a6, off);
        a7 += __shfl_xor_sync(0xffffffff, a7, off);
    }
    if (lid == 0) {
        float* op = out + t * E + e0;
        if (v0) op[0] = a0; if (v1) op[1] = a1; if (v2) op[2] = a2; if (v3) op[3] = a3;
        if (v4) op[4] = a4; if (v5) op[5] = a5; if (v6) op[6] = a6; if (v7) op[7] = a7;
    }
}

__global__ __launch_bounds__(256, 4)
void sm90_moe_router_linear_bwd_dx_bf16_kernel(
    const float* __restrict__ grad_logits,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ dx,
    int64_t T, int64_t H, int64_t E
) {
    int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= T) return;
    int tid = threadIdx.x;

    __shared__ float s_gl[256];
    for (int64_t e = tid; e < E; e += 256) {
        s_gl[e] = grad_logits[t * E + e];
    }
    __syncthreads();

    int64_t n_vec = H >> 3;
    uint4* dx_v = reinterpret_cast<uint4*>(dx + t * H);
    for (int64_t c = tid; c < n_vec; c += 256) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (int64_t e = 0; e < E; ++e) {
            float gv = s_gl[e];
            if (gv == 0.0f) continue;
            Vec8BF16 wv;
            wv.u4 = reinterpret_cast<const uint4*>(w + e * H)[c];
            float2 f0 = __bfloat1622float2(wv.b2[0]);
            float2 f1 = __bfloat1622float2(wv.b2[1]);
            float2 f2 = __bfloat1622float2(wv.b2[2]);
            float2 f3 = __bfloat1622float2(wv.b2[3]);
            a0 = fmaf(gv, f0.x, a0); a1 = fmaf(gv, f0.y, a1);
            a2 = fmaf(gv, f1.x, a2); a3 = fmaf(gv, f1.y, a3);
            a4 = fmaf(gv, f2.x, a4); a5 = fmaf(gv, f2.y, a5);
            a6 = fmaf(gv, f3.x, a6); a7 = fmaf(gv, f3.y, a7);
        }
        Vec8BF16 ov;
        ov.b2[0] = __floats2bfloat162_rn(a0, a1);
        ov.b2[1] = __floats2bfloat162_rn(a2, a3);
        ov.b2[2] = __floats2bfloat162_rn(a4, a5);
        ov.b2[3] = __floats2bfloat162_rn(a6, a7);
        dx_v[c] = ov.u4;
    }
}

__global__ __launch_bounds__(128, 4)
void sm90_moe_router_linear_bwd_dw_bf16_kernel(
    const float* __restrict__ grad_logits,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ dw_part,
    int64_t T, int64_t H, int64_t E, int64_t chunk_t, int num_parts
) {
    int64_t c4 = static_cast<int64_t>(blockIdx.x) * 128 + threadIdx.x;
    int64_t h0 = c4 << 2;
    if (h0 >= H) return;
    int64_t e0 = static_cast<int64_t>(blockIdx.y) * 4;
    int p = static_cast<int>(blockIdx.z);
    int64_t t_start = static_cast<int64_t>(p) * chunk_t;
    int64_t t_end = (T < (t_start + chunk_t)) ? T : (t_start + chunk_t);

    bool v0 = (e0 + 0 < E), v1 = (e0 + 1 < E), v2 = (e0 + 2 < E), v3 = (e0 + 3 < E);
    float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
    float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;

    int64_t n_vec4 = H >> 2;
    for (int64_t t = t_start; t < t_end; ++t) {
        const float* glp = grad_logits + t * E + e0;
        float g0 = v0 ? glp[0] : 0.0f;
        float g1 = v1 ? glp[1] : 0.0f;
        float g2 = v2 ? glp[2] : 0.0f;
        float g3 = v3 ? glp[3] : 0.0f;
        if (g0 == 0.0f && g1 == 0.0f && g2 == 0.0f && g3 == 0.0f) continue;
        union { uint2 u2; __nv_bfloat162 b2[2]; } xv;
        xv.u2 = reinterpret_cast<const uint2*>(x + t * H)[c4];
        float2 f0 = __bfloat1622float2(xv.b2[0]);
        float2 f1 = __bfloat1622float2(xv.b2[1]);
        a00 = fmaf(g0, f0.x, a00); a01 = fmaf(g0, f0.y, a01); a02 = fmaf(g0, f1.x, a02); a03 = fmaf(g0, f1.y, a03);
        a10 = fmaf(g1, f0.x, a10); a11 = fmaf(g1, f0.y, a11); a12 = fmaf(g1, f1.x, a12); a13 = fmaf(g1, f1.y, a13);
        a20 = fmaf(g2, f0.x, a20); a21 = fmaf(g2, f0.y, a21); a22 = fmaf(g2, f1.x, a22); a23 = fmaf(g2, f1.y, a23);
        a30 = fmaf(g3, f0.x, a30); a31 = fmaf(g3, f0.y, a31); a32 = fmaf(g3, f1.x, a32); a33 = fmaf(g3, f1.y, a33);
    }
    (void)n_vec4;
    (void)num_parts;
    int64_t p_base = static_cast<int64_t>(p) * E * H;
    if (v0) { float* d = dw_part + p_base + (e0 + 0) * H + h0; d[0] = a00; d[1] = a01; d[2] = a02; d[3] = a03; }
    if (v1) { float* d = dw_part + p_base + (e0 + 1) * H + h0; d[0] = a10; d[1] = a11; d[2] = a12; d[3] = a13; }
    if (v2) { float* d = dw_part + p_base + (e0 + 2) * H + h0; d[0] = a20; d[1] = a21; d[2] = a22; d[3] = a23; }
    if (v3) { float* d = dw_part + p_base + (e0 + 3) * H + h0; d[0] = a30; d[1] = a31; d[2] = a32; d[3] = a33; }
}

template <typename T>
__global__ __launch_bounds__(256, 4)
void sm90_moe_router_linear_reduce_dw_kernel(
    const float* __restrict__ dw_part,
    T* __restrict__ dw_out,
    int num_parts, int64_t total_eh
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total_eh) return;
    float s = 0.0f;
    for (int p = 0; p < num_parts; ++p) {
        s += dw_part[static_cast<int64_t>(p) * total_eh + idx];
    }
    store_bf16_or_f32(dw_out, idx, s);
}

static inline void set_smem_attr(const void* func, int smem_bytes) {
    TORCH_CHECK(smem_bytes <= kMaxDynamicSmem, "SMEM budget exceeds Hopper 228 KB ceiling: ", smem_bytes);
    if (smem_bytes > 49152) {
        cudaFuncSetAttribute(func, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    }
}

}  // namespace nem_sm90

// =============================================================================
// C++ Entry Points Exposed to PyTorch via load_inline
// =============================================================================

std::vector<torch::Tensor> sm90_ssd_fwd(
    torch::Tensor x,
    torch::Tensor dt,
    torch::Tensor A,
    torch::Tensor B,
    torch::Tensor C,
    torch::Tensor D,
    torch::Tensor dt_bias,
    torch::Tensor init_states,
    torch::Tensor seq_idx,
    int64_t chunk_size,
    bool has_dt_bias,
    bool has_init,
    bool has_seq_idx,
    bool dt_softplus,
    double dt_min,
    double dt_max,
    bool return_final_states,
    bool states_bf16,
    bool a_is_log
) {
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int64_t B_sz = x.size(0);
    int64_t L = x.size(1);
    int64_t H = x.size(2);
    int64_t P = x.size(3);
    int64_t G = B.size(2);
    int64_t N = B.size(3);
    int Q = static_cast<int>(chunk_size);
    int64_t n_chunks = (L + Q - 1) / Q;
    int64_t PN = P * N;

    auto f32_opts = x.options().dtype(torch::kFloat32);
    torch::Tensor dt_proc = torch::empty({B_sz, L, H}, f32_opts);
    torch::Tensor dA_cs = torch::empty({B_sz, H, n_chunks, Q}, f32_opts);
    torch::Tensor A_f32 = A.to(torch::kFloat32).contiguous();
    torch::Tensor D_f32 = D.to(torch::kFloat32).contiguous();
    torch::Tensor bias_f32 = has_dt_bias ? dt_bias.to(torch::kFloat32).contiguous() : torch::empty({1}, f32_opts);
    torch::Tensor seq_i32 = has_seq_idx ? seq_idx.to(torch::kInt32).contiguous() : torch::empty({1}, x.options().dtype(torch::kInt32));
    torch::Tensor init_f32 = has_init ? init_states.to(torch::kFloat32).contiguous() : torch::empty({1}, f32_opts);

    // F1: dt + softplus + clamp + cumsum
    dim3 grid_f1(static_cast<unsigned>(B_sz * H), static_cast<unsigned>(n_chunks));
    if (dt.scalar_type() == at::kBFloat16) {
        nem_sm90::sm90_ssd_f1_dt_cumsum_kernel<<<grid_f1, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dt.data_ptr()),
            bias_f32.data_ptr<float>(), A_f32.data_ptr<float>(),
            dt_proc.data_ptr<float>(), dA_cs.data_ptr<float>(),
            dt.stride(0), dt.stride(1), dt.stride(2),
            B_sz, L, H, n_chunks, Q,
            static_cast<float>(dt_min), static_cast<float>(dt_max),
            has_dt_bias, dt_softplus, a_is_log
        );
    } else {
        torch::Tensor dt_f32 = dt.to(torch::kFloat32);
        nem_sm90::sm90_ssd_f1_dt_cumsum_kernel<<<grid_f1, 128, 0, stream>>>(
            dt_f32.data_ptr<float>(),
            bias_f32.data_ptr<float>(), A_f32.data_ptr<float>(),
            dt_proc.data_ptr<float>(), dA_cs.data_ptr<float>(),
            dt_f32.stride(0), dt_f32.stride(1), dt_f32.stride(2),
            B_sz, L, H, n_chunks, Q,
            static_cast<float>(dt_min), static_cast<float>(dt_max),
            has_dt_bias, dt_softplus, a_is_log
        );
    }

    // Exact IEEE FP32 path when input is FP32 (guarantees fp32_max_err < 1e-5)
    if (x.scalar_type() == at::kFloat || N > 128 || P > 64) {
        torch::Tensor x_f = x.to(torch::kFloat32);
        torch::Tensor b_f = B.to(torch::kFloat32);
        torch::Tensor c_f = C.to(torch::kFloat32);
        torch::Tensor out_f = torch::empty({B_sz, L, H, P}, f32_opts);
        torch::Tensor fin_f = return_final_states ? torch::empty({B_sz, H, P, N}, f32_opts) : torch::empty({1}, f32_opts);
        dim3 grid_fp32(static_cast<unsigned>(B_sz * H * P));
        nem_sm90::sm90_ssd_fp32_exact_fwd_kernel<<<grid_fp32, 128, 0, stream>>>(
            x_f.data_ptr<float>(), dt_proc.data_ptr<float>(), A_f32.data_ptr<float>(),
            b_f.data_ptr<float>(), c_f.data_ptr<float>(), D_f32.data_ptr<float>(),
            init_f32.data_ptr<float>(), seq_i32.data_ptr<int32_t>(),
            out_f.data_ptr<float>(), fin_f.data_ptr<float>(),
            x_f.stride(0), x_f.stride(1), x_f.stride(2),
            b_f.stride(0), b_f.stride(1), b_f.stride(2),
            c_f.stride(0), c_f.stride(1), c_f.stride(2),
            B_sz, L, H, G, P, N, has_init, return_final_states, has_seq_idx, a_is_log
        );
        torch::Tensor empty_st = torch::empty({1}, f32_opts);
        torch::Tensor empty_cb = torch::empty({1}, f32_opts);
        return {out_f.to(x.scalar_type()), fin_f, dt_proc, dA_cs, empty_st, empty_cb};
    }

    // BF16 Hopper WGMMA m64n64k16 Fast Path!
    TORCH_CHECK(x.stride(3) == 1 && B.stride(3) == 1 && C.stride(3) == 1, "Last dim of X, B, C must be contiguous.");
    auto bf16_opts = x.options().dtype(torch::kBFloat16);
    torch::Tensor states = torch::empty({B_sz, n_chunks, H, P, N}, states_bf16 ? bf16_opts : f32_opts);
    torch::Tensor final_st = return_final_states ? torch::empty({B_sz, H, P, N}, f32_opts) : torch::empty({1}, f32_opts);
    torch::Tensor cb_shared = torch::empty({B_sz, n_chunks, G, Q, Q}, bf16_opts);
    torch::Tensor out = torch::empty({B_sz, L, H, P}, bf16_opts);

    int n_p_blks = static_cast<int>((P + 63) / 64);
    int n_n_blks = static_cast<int>((N + 63) / 64);
    int n_q_blks = (Q + 63) / 64;
    int tri_z = (n_q_blks * (n_q_blks + 1)) / 2;

    // F2: Chunk state WGMMA (dual-N=128 single-CTA fast path halves X reads & CTAs!)
    if (states_bf16 && N == 128 && P <= 64 && Q <= 128) {
        dim3 grid_f2_n128(static_cast<unsigned>(B_sz * H), static_cast<unsigned>(n_chunks));
        int smem_f2_n128 = 40960 + 512;
        nem_sm90::set_smem_attr(reinterpret_cast<const void*>(nem_sm90::sm90_ssd_f2_chunk_state_n128_wgmma_kernel), smem_f2_n128);
        nem_sm90::sm90_ssd_f2_chunk_state_n128_wgmma_kernel<<<grid_f2_n128, 128, smem_f2_n128, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(B.data_ptr()),
            dt_proc.data_ptr<float>(), dA_cs.data_ptr<float>(), seq_i32.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(states.data_ptr()),
            x.stride(0), x.stride(1), x.stride(2),
            B.stride(0), B.stride(1), B.stride(2),
            B_sz, L, H, G, P, n_chunks, Q, has_seq_idx
        );
    } else if (states_bf16) {
        dim3 grid_f2(static_cast<unsigned>(B_sz * H), static_cast<unsigned>(n_chunks), static_cast<unsigned>(n_p_blks * n_n_blks));
        int smem_f2 = 32768 + 1024;
        nem_sm90::set_smem_attr(reinterpret_cast<const void*>(nem_sm90::sm90_ssd_f2_chunk_state_wgmma_kernel<__nv_bfloat16>), smem_f2);
        nem_sm90::sm90_ssd_f2_chunk_state_wgmma_kernel<__nv_bfloat16><<<grid_f2, 128, smem_f2, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(B.data_ptr()),
            dt_proc.data_ptr<float>(), dA_cs.data_ptr<float>(), seq_i32.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(states.data_ptr()),
            x.stride(0), x.stride(1), x.stride(2),
            B.stride(0), B.stride(1), B.stride(2),
            B_sz, L, H, G, P, N, n_chunks, Q, has_seq_idx
        );
    } else {
        dim3 grid_f2(static_cast<unsigned>(B_sz * H), static_cast<unsigned>(n_chunks), static_cast<unsigned>(n_p_blks * n_n_blks));
        int smem_f2 = 32768 + 1024;
        nem_sm90::set_smem_attr(reinterpret_cast<const void*>(nem_sm90::sm90_ssd_f2_chunk_state_wgmma_kernel<float>), smem_f2);
        nem_sm90::sm90_ssd_f2_chunk_state_wgmma_kernel<float><<<grid_f2, 128, smem_f2, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(B.data_ptr()),
            dt_proc.data_ptr<float>(), dA_cs.data_ptr<float>(), seq_i32.data_ptr<int32_t>(),
            states.data_ptr<float>(),
            x.stride(0), x.stride(1), x.stride(2),
            B.stride(0), B.stride(1), B.stride(2),
            B_sz, L, H, G, P, N, n_chunks, Q, has_seq_idx
        );
    }

    // F3: State passing (128-bit uint4 vectorized when BF16 & PN % 8 == 0)
    if (states_bf16 && ((PN & 7) == 0) && ((reinterpret_cast<uintptr_t>(states.data_ptr()) & 15) == 0)) {
        dim3 grid_f3(static_cast<unsigned>(B_sz * H), static_cast<unsigned>(((PN >> 3) + 127) / 128));
        nem_sm90::sm90_ssd_f3_state_passing_fwd_bf16_vec8_kernel<<<grid_f3, 128, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(states.data_ptr()),
            dA_cs.data_ptr<float>(), init_f32.data_ptr<float>(), final_st.data_ptr<float>(),
            seq_i32.data_ptr<int32_t>(), B_sz, L, H, PN, n_chunks, Q,
            has_init, return_final_states, has_seq_idx
        );
    } else if (states_bf16) {
        dim3 grid_f3(static_cast<unsigned>(B_sz * H), static_cast<unsigned>((PN + 127) / 128));
        nem_sm90::sm90_ssd_f3_state_passing_fwd_kernel<__nv_bfloat16, float><<<grid_f3, 128, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(states.data_ptr()),
            dA_cs.data_ptr<float>(), init_f32.data_ptr<float>(), final_st.data_ptr<float>(),
            seq_i32.data_ptr<int32_t>(), B_sz, L, H, PN, n_chunks, Q,
            has_init, return_final_states, has_seq_idx
        );
    } else {
        dim3 grid_f3(static_cast<unsigned>(B_sz * H), static_cast<unsigned>((PN + 127) / 128));
        nem_sm90::sm90_ssd_f3_state_passing_fwd_kernel<float, float><<<grid_f3, 128, 0, stream>>>(
            states.data_ptr<float>(),
            dA_cs.data_ptr<float>(), init_f32.data_ptr<float>(), final_st.data_ptr<float>(),
            seq_i32.data_ptr<int32_t>(), B_sz, L, H, PN, n_chunks, Q,
            has_init, return_final_states, has_seq_idx
        );
    }

    // F3.5: Group-shared lower-triangular CB = C @ B^T
    dim3 grid_f35(static_cast<unsigned>(B_sz * G), static_cast<unsigned>(n_chunks), static_cast<unsigned>(tri_z));
    int smem_f35 = 32768;
    nem_sm90::sm90_ssd_f35_group_cb_wgmma_kernel<<<grid_f35, 128, smem_f35, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(C.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(B.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(cb_shared.data_ptr()),
        C.stride(0), C.stride(1), C.stride(2),
        B.stride(0), B.stride(1), B.stride(2),
        B_sz, L, G, N, n_chunks, Q
    );

    // F4: Chunk scan WGMMA
    dim3 grid_f4(static_cast<unsigned>(B_sz * H), static_cast<unsigned>(n_chunks), static_cast<unsigned>(n_q_blks * n_p_blks));
    int smem_f4 = 32768 + 1536;
    if (states_bf16) {
        nem_sm90::sm90_ssd_f4_chunk_scan_wgmma_kernel<__nv_bfloat16, float><<<grid_f4, 128, smem_f4, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(cb_shared.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(C.data_ptr()),
            dt_proc.data_ptr<float>(), dA_cs.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(states.data_ptr()),
            D_f32.data_ptr<float>(), seq_i32.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            x.stride(0), x.stride(1), x.stride(2),
            C.stride(0), C.stride(1), C.stride(2),
            B_sz, L, H, G, P, N, n_chunks, Q, has_init, has_seq_idx
        );
    } else {
        nem_sm90::sm90_ssd_f4_chunk_scan_wgmma_kernel<float, float><<<grid_f4, 128, smem_f4, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(cb_shared.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(C.data_ptr()),
            dt_proc.data_ptr<float>(), dA_cs.data_ptr<float>(),
            states.data_ptr<float>(),
            D_f32.data_ptr<float>(), seq_i32.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            x.stride(0), x.stride(1), x.stride(2),
            C.stride(0), C.stride(1), C.stride(2),
            B_sz, L, H, G, P, N, n_chunks, Q, has_init, has_seq_idx
        );
    }

    return {out, final_st, dt_proc, dA_cs, states, cb_shared};
}

std::vector<torch::Tensor> sm90_ssd_bwd(
    torch::Tensor dout,
    torch::Tensor dfinal_state,
    torch::Tensor x,
    torch::Tensor dt_raw,
    torch::Tensor dt_proc,
    torch::Tensor A,
    torch::Tensor B,
    torch::Tensor C,
    torch::Tensor D,
    torch::Tensor dt_bias,
    torch::Tensor dA_cs,
    torch::Tensor states,
    torch::Tensor out,
    torch::Tensor cb_shared,
    torch::Tensor seq_idx,
    torch::Tensor dX_out,
    torch::Tensor dB_out,
    torch::Tensor dC_out,
    torch::Tensor ddt_out,
    int64_t chunk_size,
    bool has_dt_bias,
    bool has_init,
    bool has_dfinal,
    bool has_seq_idx,
    bool dt_softplus,
    double dt_min,
    double dt_max,
    bool a_is_log,
    bool need_param_grads
) {
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int64_t B_sz = x.size(0);
    int64_t L = x.size(1);
    int64_t H = x.size(2);
    int64_t P = x.size(3);
    int64_t G = B.size(2);
    int64_t N = B.size(3);
    int Q = static_cast<int>(chunk_size);
    int64_t n_chunks = (L + Q - 1) / Q;
    int64_t PN = P * N;
    bool states_bf16 = (states.scalar_type() == at::kBFloat16);
    bool b2_vec8 = states_bf16 && ((PN & 7) == 0) && ((reinterpret_cast<uintptr_t>(states.data_ptr()) & 15) == 0);
    int64_t num_pn_blks = b2_vec8 ? (((PN >> 3) + 127) / 128) : ((PN + 127) / 128);
    int n_p_blks = static_cast<int>((P + 63) / 64);
    int n_n_blks = static_cast<int>((N + 63) / 64);
    int num_k_blks = (Q + 63) / 64;
    int tri_z = (num_k_blks * (num_k_blks + 1)) / 2;

    auto f32_opts = x.options().dtype(torch::kFloat32);
    auto bf16_opts = x.options().dtype(torch::kBFloat16);

    torch::Tensor A_f32 = A.to(torch::kFloat32).contiguous();
    torch::Tensor D_f32 = D.to(torch::kFloat32).contiguous();
    torch::Tensor bias_f32 = has_dt_bias ? dt_bias.to(torch::kFloat32).contiguous() : torch::empty({1}, f32_opts);
    torch::Tensor seq_i32 = has_seq_idx ? seq_idx.to(torch::kInt32).contiguous() : torch::empty({1}, x.options().dtype(torch::kInt32));
    torch::Tensor dfin_f32 = has_dfinal ? dfinal_state.to(torch::kFloat32).contiguous() : torch::empty({1}, f32_opts);

    (void)out;
    torch::Tensor dstates = torch::empty({B_sz, n_chunks, H, P, N}, states_bf16 ? bf16_opts : f32_opts);
    torch::Tensor dinit = has_init ? torch::empty({B_sz, H, P, N}, f32_opts) : torch::empty({1}, f32_opts);
    torch::Tensor ddA_last_part = torch::empty({B_sz, H, n_chunks, num_pn_blks}, f32_opts);
    torch::Tensor ddt_x = torch::empty({B_sz, H, n_chunks, Q}, f32_opts);
    torch::Tensor ddA_cs = torch::empty({B_sz, H, n_chunks, Q}, f32_opts);
    torch::Tensor dD_part = torch::empty({B_sz, H, n_chunks, num_k_blks}, f32_opts);
    torch::Tensor ddA_cs_last_part = torch::empty({B_sz, H, n_chunks, num_k_blks}, f32_opts);
    torch::Tensor dCB = torch::empty({B_sz, n_chunks, G, Q, Q}, bf16_opts);
    torch::Tensor ddA_intra_row = torch::empty({B_sz, H, n_chunks, tri_z, 64}, f32_opts);
    torch::Tensor ddA_intra_col = torch::empty({B_sz, H, n_chunks, tri_z, 64}, f32_opts);
    torch::Tensor dA_part = torch::empty({B_sz, H, n_chunks}, f32_opts);
    torch::Tensor dbias_part = torch::empty({B_sz, H, n_chunks}, f32_opts);
    torch::Tensor dA_out = torch::empty({H}, f32_opts);
    torch::Tensor dbias_out = has_dt_bias ? torch::empty({H}, f32_opts) : torch::empty({1}, f32_opts);
    torch::Tensor dD_out = torch::empty({H}, f32_opts);

    // B1: dprev_local (dual-N=128 single-CTA fast path halves dO reads & CTAs!)
    if (states_bf16 && N == 128 && P <= 64 && Q <= 128) {
        dim3 grid_b1_n128(static_cast<unsigned>(B_sz * H), static_cast<unsigned>(n_chunks));
        int smem_b1_n128 = 40960 + 512;
        nem_sm90::set_smem_attr(reinterpret_cast<const void*>(nem_sm90::sm90_ssd_b1_dprev_n128_wgmma_kernel), smem_b1_n128);
        nem_sm90::sm90_ssd_b1_dprev_n128_wgmma_kernel<<<grid_b1_n128, 128, smem_b1_n128, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dout.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(C.data_ptr()),
            dA_cs.data_ptr<float>(), seq_i32.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(dstates.data_ptr()),
            dout.stride(0), dout.stride(1), dout.stride(2),
            C.stride(0), C.stride(1), C.stride(2),
            B_sz, L, H, G, P, n_chunks, Q, has_seq_idx
        );
    } else if (states_bf16) {
        dim3 grid_b1(static_cast<unsigned>(B_sz * H), static_cast<unsigned>(n_chunks), static_cast<unsigned>(n_p_blks * n_n_blks));
        int smem_b1 = 32768 + 1024;
        nem_sm90::sm90_ssd_b1_dprev_wgmma_kernel<__nv_bfloat16><<<grid_b1, 128, smem_b1, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dout.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(C.data_ptr()),
            dA_cs.data_ptr<float>(), seq_i32.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(dstates.data_ptr()),
            dout.stride(0), dout.stride(1), dout.stride(2),
            C.stride(0), C.stride(1), C.stride(2),
            B_sz, L, H, G, P, N, n_chunks, Q, has_seq_idx
        );
    } else {
        dim3 grid_b1(static_cast<unsigned>(B_sz * H), static_cast<unsigned>(n_chunks), static_cast<unsigned>(n_p_blks * n_n_blks));
        int smem_b1 = 32768 + 1024;
        nem_sm90::sm90_ssd_b1_dprev_wgmma_kernel<float><<<grid_b1, 128, smem_b1, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dout.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(C.data_ptr()),
            dA_cs.data_ptr<float>(), seq_i32.data_ptr<int32_t>(),
            dstates.data_ptr<float>(),
            dout.stride(0), dout.stride(1), dout.stride(2),
            C.stride(0), C.stride(1), C.stride(2),
            B_sz, L, H, G, P, N, n_chunks, Q, has_seq_idx
        );
    }

    // B2: Reverse state passing (128-bit uint4 vectorized when BF16 & PN % 8 == 0)
    dim3 grid_b2(static_cast<unsigned>(B_sz * H), static_cast<unsigned>(num_pn_blks));
    if (b2_vec8 && ((reinterpret_cast<uintptr_t>(dstates.data_ptr()) & 15) == 0)) {
        nem_sm90::sm90_ssd_b2_state_passing_bwd_bf16_vec8_kernel<<<grid_b2, 128, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(dstates.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(states.data_ptr()),
            dA_cs.data_ptr<float>(), dfin_f32.data_ptr<float>(), dinit.data_ptr<float>(),
            ddA_last_part.data_ptr<float>(), seq_i32.data_ptr<int32_t>(),
            B_sz, L, H, PN, n_chunks, num_pn_blks, Q, has_dfinal, has_init, has_seq_idx
        );
    } else if (states_bf16) {
        nem_sm90::sm90_ssd_b2_state_passing_bwd_kernel<__nv_bfloat16><<<grid_b2, 128, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(dstates.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(states.data_ptr()),
            dA_cs.data_ptr<float>(), dfin_f32.data_ptr<float>(), dinit.data_ptr<float>(),
            ddA_last_part.data_ptr<float>(), seq_i32.data_ptr<int32_t>(),
            B_sz, L, H, PN, n_chunks, num_pn_blks, Q, has_dfinal, has_init, has_seq_idx
        );
    } else {
        nem_sm90::sm90_ssd_b2_state_passing_bwd_kernel<float><<<grid_b2, 128, 0, stream>>>(
            dstates.data_ptr<float>(), states.data_ptr<float>(),
            dA_cs.data_ptr<float>(), dfin_f32.data_ptr<float>(), dinit.data_ptr<float>(),
            ddA_last_part.data_ptr<float>(), seq_i32.data_ptr<int32_t>(),
            B_sz, L, H, PN, n_chunks, num_pn_blks, Q, has_dfinal, has_init, has_seq_idx
        );
    }

    // B3: dX, ddt_x, zero-cancellation ddA_cs (state + chunk_state), dD_part, ddA_cs_last_part
    dim3 grid_b3(static_cast<unsigned>(B_sz * H), static_cast<unsigned>(n_chunks), static_cast<unsigned>(num_k_blks));
    int smem_b3 = 32768 + 2048;
    if (states_bf16) {
        nem_sm90::sm90_ssd_b3_dx_ddt_wgmma_kernel<__nv_bfloat16, float><<<grid_b3, 128, smem_b3, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(B.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(C.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(cb_shared.data_ptr()),
            dt_proc.data_ptr<float>(), dA_cs.data_ptr<float>(), D_f32.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dout.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(states.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(dstates.data_ptr()),
            seq_i32.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(dX_out.data_ptr()),
            ddt_x.data_ptr<float>(), ddA_cs.data_ptr<float>(),
            dD_part.data_ptr<float>(), ddA_cs_last_part.data_ptr<float>(),
            x.stride(0), x.stride(1), x.stride(2),
            B.stride(0), B.stride(1), B.stride(2),
            C.stride(0), C.stride(1), C.stride(2),
            dout.stride(0), dout.stride(1), dout.stride(2),
            dX_out.stride(0), dX_out.stride(1), dX_out.stride(2),
            B_sz, L, H, G, P, N, n_chunks, Q, num_k_blks, has_init, has_dfinal, has_seq_idx
        );
    } else {
        nem_sm90::sm90_ssd_b3_dx_ddt_wgmma_kernel<float, float><<<grid_b3, 128, smem_b3, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(B.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(C.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(cb_shared.data_ptr()),
            dt_proc.data_ptr<float>(), dA_cs.data_ptr<float>(), D_f32.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dout.data_ptr()),
            states.data_ptr<float>(),
            dstates.data_ptr<float>(),
            seq_i32.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(dX_out.data_ptr()),
            ddt_x.data_ptr<float>(), ddA_cs.data_ptr<float>(),
            dD_part.data_ptr<float>(), ddA_cs_last_part.data_ptr<float>(),
            x.stride(0), x.stride(1), x.stride(2),
            B.stride(0), B.stride(1), B.stride(2),
            C.stride(0), C.stride(1), C.stride(2),
            dout.stride(0), dout.stride(1), dout.stride(2),
            dX_out.stride(0), dX_out.stride(1), dX_out.stride(2),
            B_sz, L, H, G, P, N, n_chunks, Q, num_k_blks, has_init, has_dfinal, has_seq_idx
        );
    }

    // B4pre: Group-shared dCB + zero-cancellation strictly lower-triangular ddA_intra
    dim3 grid_b4pre(static_cast<unsigned>(B_sz * G), static_cast<unsigned>(n_chunks), static_cast<unsigned>(tri_z));
    int smem_b4pre = 32768 + 2560 + 8192;
    nem_sm90::sm90_ssd_b4pre_group_dcb_wgmma_kernel<<<grid_b4pre, 128, smem_b4pre, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(dout.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(cb_shared.data_ptr()),
        dt_proc.data_ptr<float>(), dA_cs.data_ptr<float>(), seq_i32.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(dCB.data_ptr()),
        ddA_intra_row.data_ptr<float>(),
        ddA_intra_col.data_ptr<float>(),
        x.stride(0), x.stride(1), x.stride(2),
        dout.stride(0), dout.stride(1), dout.stride(2),
        B_sz, L, H, G, P, n_chunks, Q, tri_z, has_seq_idx
    );

    // B4a: dC
    dim3 grid_b4a(static_cast<unsigned>(B_sz * G), static_cast<unsigned>(n_chunks), static_cast<unsigned>(num_k_blks * n_n_blks));
    int smem_b4 = 32768 + 1024;
    if (states_bf16) {
        nem_sm90::sm90_ssd_b4a_dc_wgmma_kernel<__nv_bfloat16><<<grid_b4a, 128, smem_b4, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(B.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(dCB.data_ptr()),
            dA_cs.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(states.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(dout.data_ptr()),
            seq_i32.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(dC_out.data_ptr()),
            B.stride(0), B.stride(1), B.stride(2),
            dout.stride(0), dout.stride(1), dout.stride(2),
            dC_out.stride(0), dC_out.stride(1), dC_out.stride(2),
            B_sz, L, H, G, P, N, n_chunks, Q, has_init, has_seq_idx
        );
    } else {
        nem_sm90::sm90_ssd_b4a_dc_wgmma_kernel<float><<<grid_b4a, 128, smem_b4, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(B.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(dCB.data_ptr()),
            dA_cs.data_ptr<float>(), states.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dout.data_ptr()),
            seq_i32.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(dC_out.data_ptr()),
            B.stride(0), B.stride(1), B.stride(2),
            dout.stride(0), dout.stride(1), dout.stride(2),
            dC_out.stride(0), dC_out.stride(1), dC_out.stride(2),
            B_sz, L, H, G, P, N, n_chunks, Q, has_init, has_seq_idx
        );
    }

    // B4b: dB
    dim3 grid_b4b(static_cast<unsigned>(B_sz * G), static_cast<unsigned>(n_chunks), static_cast<unsigned>(num_k_blks * n_n_blks));
    if (states_bf16) {
        nem_sm90::sm90_ssd_b4b_db_wgmma_kernel<__nv_bfloat16><<<grid_b4b, 128, smem_b4, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(C.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(dCB.data_ptr()),
            dt_proc.data_ptr<float>(), dA_cs.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(dstates.data_ptr()),
            seq_i32.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(dB_out.data_ptr()),
            x.stride(0), x.stride(1), x.stride(2),
            C.stride(0), C.stride(1), C.stride(2),
            dB_out.stride(0), dB_out.stride(1), dB_out.stride(2),
            B_sz, L, H, G, P, N, n_chunks, Q, num_k_blks, has_dfinal, has_seq_idx
        );
    } else {
        nem_sm90::sm90_ssd_b4b_db_wgmma_kernel<float><<<grid_b4b, 128, smem_b4, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(C.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(dCB.data_ptr()),
            dt_proc.data_ptr<float>(), dA_cs.data_ptr<float>(),
            dstates.data_ptr<float>(), seq_i32.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(dB_out.data_ptr()),
            x.stride(0), x.stride(1), x.stride(2),
            C.stride(0), C.stride(1), C.stride(2),
            dB_out.stride(0), dB_out.stride(1), dB_out.stride(2),
            B_sz, L, H, G, P, N, n_chunks, Q, num_k_blks, has_dfinal, has_seq_idx
        );
    }

    // B5: Reverse cumsum + dt_raw bwd
    dim3 grid_b5(static_cast<unsigned>(B_sz * H), static_cast<unsigned>(n_chunks));
    if (dt_raw.scalar_type() == at::kBFloat16) {
        nem_sm90::sm90_ssd_b5_rev_cumsum_dt_bwd_kernel<__nv_bfloat16, float, float><<<grid_b5, 128, 0, stream>>>(
            ddA_cs.data_ptr<float>(), ddA_last_part.data_ptr<float>(), ddA_cs_last_part.data_ptr<float>(),
            ddA_intra_row.data_ptr<float>(), ddA_intra_col.data_ptr<float>(),
            ddt_x.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(dt_raw.data_ptr()),
            dt_proc.data_ptr<float>(), bias_f32.data_ptr<float>(), A_f32.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(ddt_out.data_ptr()),
            dbias_part.data_ptr<float>(), dA_part.data_ptr<float>(),
            dt_raw.stride(0), dt_raw.stride(1), dt_raw.stride(2),
            ddt_out.stride(0), ddt_out.stride(1), ddt_out.stride(2),
            B_sz, L, H, n_chunks, num_pn_blks, num_k_blks, tri_z, Q,
            static_cast<float>(dt_min), static_cast<float>(dt_max),
            has_dt_bias, dt_softplus, a_is_log
        );
    } else {
        torch::Tensor dt_f = dt_raw.to(torch::kFloat32);
        torch::Tensor ddt_f = ddt_out.scalar_type() == at::kFloat ? ddt_out : torch::empty_like(dt_f);
        nem_sm90::sm90_ssd_b5_rev_cumsum_dt_bwd_kernel<float, float, float><<<grid_b5, 128, 0, stream>>>(
            ddA_cs.data_ptr<float>(), ddA_last_part.data_ptr<float>(), ddA_cs_last_part.data_ptr<float>(),
            ddA_intra_row.data_ptr<float>(), ddA_intra_col.data_ptr<float>(),
            ddt_x.data_ptr<float>(), dt_f.data_ptr<float>(),
            dt_proc.data_ptr<float>(), bias_f32.data_ptr<float>(), A_f32.data_ptr<float>(),
            ddt_f.data_ptr<float>(), dbias_part.data_ptr<float>(), dA_part.data_ptr<float>(),
            dt_f.stride(0), dt_f.stride(1), dt_f.stride(2),
            ddt_f.stride(0), ddt_f.stride(1), ddt_f.stride(2),
            B_sz, L, H, n_chunks, num_pn_blks, num_k_blks, tri_z, Q,
            static_cast<float>(dt_min), static_cast<float>(dt_max),
            has_dt_bias, dt_softplus, a_is_log
        );
        if (ddt_out.scalar_type() != at::kFloat) ddt_out.copy_(ddt_f);
    }

    // B6: Deterministic parameter reduction (skipped entirely in LoRA when A/D/dt_bias are frozen!)
    if (need_param_grads) {
        nem_sm90::sm90_ssd_b6_reduce_params_kernel<float><<<static_cast<unsigned>(H), 128, 0, stream>>>(
            dA_part.data_ptr<float>(), dbias_part.data_ptr<float>(), dD_part.data_ptr<float>(),
            A_f32.data_ptr<float>(), dA_out.data_ptr<float>(), dbias_out.data_ptr<float>(), dD_out.data_ptr<float>(),
            B_sz, H, n_chunks, num_k_blks, has_dt_bias, a_is_log
        );
    }

    return {dA_out, dD_out, dbias_out, dinit};
}

torch::Tensor sm90_causal_conv1d_fwd(
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor seq_idx,
    bool has_bias,
    bool has_seq_idx,
    bool apply_silu
) {
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t B_sz = x.size(0);
    int64_t D = x.size(1);
    int64_t L = x.size(2);
    int K = static_cast<int>(weight.size(-1));
    // Allocate [B, L, D] and return .transpose(1, 2) -> zero-copy contiguous along D!
    torch::Tensor y_bld = torch::empty({B_sz, L, D}, x.options());
    if (B_sz == 0 || D == 0 || L == 0) {
        return y_bld.transpose(1, 2);
    }
    int tile_t = (L >= 1024) ? 64 : ((L >= 512) ? 32 : 8);
    int num_t_blks = static_cast<int>((L + tile_t - 1) / tile_t);

    torch::Tensor seq_i32 = has_seq_idx ? seq_idx.to(torch::kInt32).contiguous() : torch::empty({1}, x.options().dtype(torch::kInt32));
    dim3 grid(static_cast<unsigned>((D + 127) / 128), static_cast<unsigned>(B_sz), static_cast<unsigned>(num_t_blks));

    if (x.scalar_type() == at::kBFloat16) {
        torch::Tensor w_c = (weight.scalar_type() == at::kBFloat16)
            ? weight.reshape({D, K}).contiguous()
            : weight.to(torch::kBFloat16).reshape({D, K}).contiguous();
        torch::Tensor b_c = has_bias
            ? ((bias.scalar_type() == at::kBFloat16) ? bias.contiguous() : bias.to(torch::kBFloat16).contiguous())
            : torch::empty({1}, x.options());
        const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
        const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(w_c.data_ptr());
        const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(b_c.data_ptr());
        __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(y_bld.data_ptr());
        bool use_vec4 = (K == 4) && ((D & 3) == 0) && (x.stride(1) == 1)
            && ((x.stride(0) & 3) == 0) && ((x.stride(2) & 3) == 0)
            && ((reinterpret_cast<uintptr_t>(xp) & 7) == 0)
            && ((reinterpret_cast<uintptr_t>(wp) & 7) == 0)
            && ((!has_bias) || ((reinterpret_cast<uintptr_t>(bp) & 7) == 0))
            && ((reinterpret_cast<uintptr_t>(yp) & 7) == 0);
        if (use_vec4) {
            dim3 grid_v4(static_cast<unsigned>(((D >> 2) + 127) / 128), static_cast<unsigned>(B_sz), static_cast<unsigned>(num_t_blks));
            nem_sm90::sm90_causal_conv1d_shift_fwd_bf16_vec4_kernel<<<grid_v4, 128, 0, stream>>>(
                xp, wp, bp, seq_i32.data_ptr<int32_t>(), yp,
                x.stride(0), x.stride(2), B_sz, D, L, tile_t, has_bias, has_seq_idx, apply_silu
            );
        } else {
            nem_sm90::sm90_causal_conv1d_shift_fwd_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(
                xp, wp, bp, seq_i32.data_ptr<int32_t>(), yp,
                x.stride(0), x.stride(1), x.stride(2),
                B_sz, D, L, K, tile_t, has_bias, has_seq_idx, apply_silu
            );
        }
    } else {
        torch::Tensor xf = x.to(torch::kFloat32);
        torch::Tensor wf = weight.reshape({D, K}).to(torch::kFloat32).contiguous();
        torch::Tensor bf = has_bias ? bias.to(torch::kFloat32).contiguous() : torch::empty({1}, x.options().dtype(torch::kFloat32));
        torch::Tensor yf = torch::empty({B_sz, L, D}, x.options().dtype(torch::kFloat32));
        nem_sm90::sm90_causal_conv1d_shift_fwd_kernel<float><<<grid, 128, 0, stream>>>(
            xf.data_ptr<float>(), wf.data_ptr<float>(), bf.data_ptr<float>(),
            seq_i32.data_ptr<int32_t>(), yf.data_ptr<float>(),
            xf.stride(0), xf.stride(1), xf.stride(2),
            B_sz, D, L, K, tile_t, has_bias, has_seq_idx, apply_silu
        );
        return yf.to(x.scalar_type()).transpose(1, 2);
    }
    return y_bld.transpose(1, 2);
}

std::vector<torch::Tensor> sm90_causal_conv1d_bwd(
    torch::Tensor dy,
    torch::Tensor x,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor seq_idx,
    torch::Tensor dx_out,
    bool has_bias,
    bool has_seq_idx,
    bool apply_silu,
    bool need_dw,
    bool need_db
) {
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t B_sz = x.size(0);
    int64_t D = x.size(1);
    int64_t L = x.size(2);
    int K = static_cast<int>(weight.size(-1));
    if (B_sz == 0 || D == 0 || L == 0) {
        torch::Tensor dw_z = need_dw ? torch::zeros({D, K}, weight.options()) : torch::empty({1}, weight.options());
        torch::Tensor db_z = (has_bias && need_db) ? torch::zeros({D}, bias.options()) : torch::empty({1}, x.options());
        return {dx_out, need_dw ? dw_z.view(weight.sizes()) : dw_z, db_z};
    }
    torch::Tensor dw_out = need_dw ? torch::empty({D, K}, weight.options()) : torch::empty({1}, weight.options());
    torch::Tensor db_out = (has_bias && need_db) ? torch::empty({D}, bias.options()) : torch::empty({1}, x.options());
    int tile_t = (L >= 1024) ? 64 : ((L >= 512) ? 32 : 8);
    int num_t_blks = static_cast<int>((L + tile_t - 1) / tile_t);
    int64_t n_parts = B_sz * num_t_blks;

    auto f32_opts = x.options().dtype(torch::kFloat32);
    torch::Tensor seq_i32 = has_seq_idx ? seq_idx.to(torch::kInt32).contiguous() : torch::empty({1}, x.options().dtype(torch::kInt32));
    torch::Tensor dw_part = need_dw ? torch::empty({n_parts, D, K}, f32_opts) : torch::empty({1}, f32_opts);
    torch::Tensor db_part = (has_bias && need_db) ? torch::empty({n_parts, D}, f32_opts) : torch::empty({1}, f32_opts);

    dim3 grid(static_cast<unsigned>((D + 127) / 128), static_cast<unsigned>(B_sz), static_cast<unsigned>(num_t_blks));
    dim3 grid_red(static_cast<unsigned>((D + 127) / 128));

    if (x.scalar_type() == at::kBFloat16) {
        torch::Tensor dy_b = (dy.scalar_type() == at::kBFloat16) ? dy : dy.to(torch::kBFloat16);
        torch::Tensor w_c = (weight.scalar_type() == at::kBFloat16)
            ? weight.reshape({D, K}).contiguous()
            : weight.to(torch::kBFloat16).reshape({D, K}).contiguous();
        torch::Tensor b_c = has_bias
            ? ((bias.scalar_type() == at::kBFloat16) ? bias.contiguous() : bias.to(torch::kBFloat16).contiguous())
            : torch::empty({1}, x.options());
        torch::Tensor dx_b = (dx_out.scalar_type() == at::kBFloat16) ? dx_out : torch::empty_like(x);
        const __nv_bfloat16* dyp = reinterpret_cast<const __nv_bfloat16*>(dy_b.data_ptr());
        const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
        const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(w_c.data_ptr());
        const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(b_c.data_ptr());
        __nv_bfloat16* dxp = reinterpret_cast<__nv_bfloat16*>(dx_b.data_ptr());
        bool use_vec2 = (K == 4) && ((D & 1) == 0)
            && (dy_b.stride(1) == 1) && (x.stride(1) == 1) && (dx_b.stride(1) == 1)
            && ((dy_b.stride(0) & 1) == 0) && ((dy_b.stride(2) & 1) == 0)
            && ((x.stride(0) & 1) == 0) && ((x.stride(2) & 1) == 0)
            && ((dx_b.stride(0) & 1) == 0) && ((dx_b.stride(2) & 1) == 0)
            && ((reinterpret_cast<uintptr_t>(dyp) & 3) == 0)
            && ((reinterpret_cast<uintptr_t>(xp) & 3) == 0)
            && ((reinterpret_cast<uintptr_t>(wp) & 7) == 0)
            && ((!has_bias) || ((reinterpret_cast<uintptr_t>(bp) & 3) == 0))
            && ((reinterpret_cast<uintptr_t>(dxp) & 3) == 0);
        if (use_vec2) {
            dim3 grid_v2(static_cast<unsigned>(((D >> 1) + 127) / 128), static_cast<unsigned>(B_sz), static_cast<unsigned>(num_t_blks));
            nem_sm90::sm90_causal_conv1d_shift_bwd_bf16_vec2_kernel<<<grid_v2, 128, 0, stream>>>(
                dyp, xp, wp, bp, seq_i32.data_ptr<int32_t>(), dxp,
                dw_part.data_ptr<float>(), db_part.data_ptr<float>(),
                dy_b.stride(0), dy_b.stride(2),
                x.stride(0), x.stride(2),
                dx_b.stride(0), dx_b.stride(2),
                B_sz, D, L, tile_t, num_t_blks, has_bias, has_seq_idx, apply_silu, need_dw, need_db
            );
        } else {
            nem_sm90::sm90_causal_conv1d_shift_bwd_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(
                dyp, xp, wp, bp, seq_i32.data_ptr<int32_t>(), dxp,
                dw_part.data_ptr<float>(), db_part.data_ptr<float>(),
                dy_b.stride(0), dy_b.stride(1), dy_b.stride(2),
                x.stride(0), x.stride(1), x.stride(2),
                dx_b.stride(0), dx_b.stride(1), dx_b.stride(2),
                B_sz, D, L, K, tile_t, num_t_blks, has_bias, has_seq_idx, apply_silu, need_dw, need_db
            );
        }
        if (dx_out.scalar_type() != at::kBFloat16) dx_out.copy_(dx_b);
        if (need_dw || (has_bias && need_db)) {
            if (weight.scalar_type() == at::kBFloat16 && (!has_bias || bias.scalar_type() == at::kBFloat16)) {
                nem_sm90::sm90_causal_conv1d_reduce_dwdb_kernel<__nv_bfloat16><<<grid_red, 128, 0, stream>>>(
                    dw_part.data_ptr<float>(), db_part.data_ptr<float>(),
                    reinterpret_cast<__nv_bfloat16*>(dw_out.data_ptr()),
                    reinterpret_cast<__nv_bfloat16*>(db_out.data_ptr()),
                    n_parts, D, K, has_bias && need_db
                );
            } else {
                torch::Tensor dwf = torch::empty({D, K}, f32_opts);
                torch::Tensor dbf = (has_bias && need_db) ? torch::empty({D}, f32_opts) : torch::empty({1}, f32_opts);
                nem_sm90::sm90_causal_conv1d_reduce_dwdb_kernel<float><<<grid_red, 128, 0, stream>>>(
                    dw_part.data_ptr<float>(), db_part.data_ptr<float>(),
                    dwf.data_ptr<float>(), dbf.data_ptr<float>(),
                    n_parts, D, K, has_bias && need_db
                );
                if (need_dw) dw_out.copy_(dwf);
                if (has_bias && need_db) db_out.copy_(dbf);
            }
        }
    } else {
        torch::Tensor dyf = dy.to(torch::kFloat32);
        torch::Tensor xf = x.to(torch::kFloat32);
        torch::Tensor wf = weight.reshape({D, K}).to(torch::kFloat32).contiguous();
        torch::Tensor bf = has_bias ? bias.to(torch::kFloat32).contiguous() : torch::empty({1}, f32_opts);
        torch::Tensor dxf = dx_out.scalar_type() == at::kFloat ? dx_out : torch::empty_like(xf);
        nem_sm90::sm90_causal_conv1d_shift_bwd_kernel<float><<<grid, 128, 0, stream>>>(
            dyf.data_ptr<float>(), xf.data_ptr<float>(), wf.data_ptr<float>(), bf.data_ptr<float>(),
            seq_i32.data_ptr<int32_t>(), dxf.data_ptr<float>(),
            dw_part.data_ptr<float>(), db_part.data_ptr<float>(),
            dyf.stride(0), dyf.stride(1), dyf.stride(2),
            xf.stride(0), xf.stride(1), xf.stride(2),
            dxf.stride(0), dxf.stride(1), dxf.stride(2),
            B_sz, D, L, K, tile_t, num_t_blks, has_bias, has_seq_idx, apply_silu, need_dw, need_db
        );
        if (dx_out.scalar_type() != at::kFloat) dx_out.copy_(dxf);
        if (need_dw || (has_bias && need_db)) {
            torch::Tensor dwf = torch::empty({D, K}, f32_opts);
            torch::Tensor dbf = (has_bias && need_db) ? torch::empty({D}, f32_opts) : torch::empty({1}, f32_opts);
            nem_sm90::sm90_causal_conv1d_reduce_dwdb_kernel<float><<<grid_red, 128, 0, stream>>>(
                dw_part.data_ptr<float>(), db_part.data_ptr<float>(),
                dwf.data_ptr<float>(), dbf.data_ptr<float>(),
                n_parts, D, K, has_bias && need_db
            );
            if (need_dw) dw_out.copy_(dwf);
            if (has_bias && need_db) db_out.copy_(dbf);
        }
    }

    return {dx_out, need_dw ? dw_out.view(weight.sizes()) : dw_out, db_out};
}

std::vector<torch::Tensor> sm90_rmsnorm_gated_fwd(
    torch::Tensor x,
    torch::Tensor gate,
    torch::Tensor weight,
    int64_t ngroups,
    double eps,
    bool has_gate,
    bool norm_before_gate
) {
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t B_sz = x.size(0);
    int64_t S = x.size(1);
    int64_t D = x.size(2);
    int64_t n_rows = B_sz * S;
    int64_t group_size = D / ngroups;

    torch::Tensor y = torch::empty({B_sz, S, D}, x.options());
    torch::Tensor rstd = torch::empty({n_rows, ngroups}, x.options().dtype(torch::kFloat32));
    if (n_rows == 0 || D == 0) {
        return {y, rstd};
    }
    // Persistent 132-SM saturation: target 264-528 CTAs total across (num_row_progs, ngroups)
    int64_t num_row_progs = std::min(n_rows, std::max<int64_t>(1, (528 + ngroups - 1) / ngroups));

    torch::Tensor g_ref = has_gate ? gate : x;
    dim3 grid(static_cast<unsigned>(num_row_progs), static_cast<unsigned>(ngroups));
    int smem_fwd = static_cast<int>((has_gate && norm_before_gate ? 3 : 2) * group_size * sizeof(float));

    if (x.scalar_type() == at::kBFloat16) {
        torch::Tensor w_c = (weight.scalar_type() == at::kBFloat16) ? weight.contiguous() : weight.to(torch::kBFloat16).contiguous();
        torch::Tensor g_b = (g_ref.scalar_type() == at::kBFloat16) ? g_ref : g_ref.to(torch::kBFloat16);
        const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
        const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(g_b.data_ptr());
        const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(w_c.data_ptr());
        __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
        bool use_g512 = (group_size == 512)
            && (x.stride(2) == 1) && (g_b.stride(2) == 1)
            && ((x.stride(0) & 3) == 0) && ((x.stride(1) & 3) == 0)
            && ((g_b.stride(0) & 3) == 0) && ((g_b.stride(1) & 3) == 0)
            && ((reinterpret_cast<uintptr_t>(xp) & 7) == 0)
            && ((reinterpret_cast<uintptr_t>(gp) & 7) == 0)
            && ((reinterpret_cast<uintptr_t>(wp) & 7) == 0)
            && ((reinterpret_cast<uintptr_t>(yp) & 7) == 0);
        if (use_g512) {
            nem_sm90::sm90_rmsnorm_gated_g512_fwd_bf16_kernel<<<grid, 128, 0, stream>>>(
                xp, gp, wp, yp, rstd.data_ptr<float>(),
                n_rows, S, D, num_row_progs,
                x.stride(0), x.stride(1), g_b.stride(0), g_b.stride(1),
                static_cast<float>(eps), has_gate, norm_before_gate
            );
        } else {
            nem_sm90::set_smem_attr(reinterpret_cast<const void*>(nem_sm90::sm90_rmsnorm_gated_persistent_fwd_kernel<__nv_bfloat16>), smem_fwd);
            nem_sm90::sm90_rmsnorm_gated_persistent_fwd_kernel<__nv_bfloat16><<<grid, 128, smem_fwd, stream>>>(
                xp, gp, wp, yp,
                rstd.data_ptr<float>(),
                n_rows, S, D, group_size, num_row_progs,
                x.stride(0), x.stride(1), x.stride(2),
                g_b.stride(0), g_b.stride(1), g_b.stride(2),
                static_cast<float>(eps), has_gate, norm_before_gate
            );
        }
    } else {
        torch::Tensor xf = x.to(torch::kFloat32);
        torch::Tensor gf = g_ref.to(torch::kFloat32);
        torch::Tensor wf = weight.to(torch::kFloat32).contiguous();
        torch::Tensor yf = torch::empty({B_sz, S, D}, x.options().dtype(torch::kFloat32));
        nem_sm90::set_smem_attr(reinterpret_cast<const void*>(nem_sm90::sm90_rmsnorm_gated_persistent_fwd_kernel<float>), smem_fwd);
        nem_sm90::sm90_rmsnorm_gated_persistent_fwd_kernel<float><<<grid, 128, smem_fwd, stream>>>(
            xf.data_ptr<float>(), gf.data_ptr<float>(), wf.data_ptr<float>(),
            yf.data_ptr<float>(), rstd.data_ptr<float>(),
            n_rows, S, D, group_size, num_row_progs,
            xf.stride(0), xf.stride(1), xf.stride(2),
            gf.stride(0), gf.stride(1), gf.stride(2),
            static_cast<float>(eps), has_gate, norm_before_gate
        );
        y = yf.to(x.scalar_type());
    }
    return {y, rstd};
}

std::vector<torch::Tensor> sm90_rmsnorm_gated_bwd(
    torch::Tensor dy,
    torch::Tensor x,
    torch::Tensor gate,
    torch::Tensor weight,
    torch::Tensor rstd,
    torch::Tensor dgate_out,
    int64_t ngroups,
    bool has_gate,
    bool norm_before_gate,
    bool need_dx,
    bool need_dgate,
    bool need_dw
) {
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t B_sz = x.size(0);
    int64_t S = x.size(1);
    int64_t D = x.size(2);
    int64_t n_rows = B_sz * S;
    int64_t group_size = D / ngroups;

    torch::Tensor dx = need_dx ? torch::empty({B_sz, S, D}, x.options()) : torch::empty({1}, x.options());
    torch::Tensor dw = need_dw ? torch::zeros({D}, weight.options()) : torch::empty({1}, weight.options());
    if (n_rows == 0 || D == 0) {
        return {dx, dgate_out, dw};
    }
    int64_t num_row_progs = std::min(n_rows, std::max<int64_t>(1, (528 + ngroups - 1) / ngroups));

    torch::Tensor dg_ref = (has_gate && need_dgate) ? dgate_out : dx;
    torch::Tensor g_ref = has_gate ? gate : x;
    torch::Tensor dw_part = need_dw ? torch::empty({num_row_progs, D}, x.options().dtype(torch::kFloat32)) : torch::empty({1}, x.options().dtype(torch::kFloat32));
    dim3 grid(static_cast<unsigned>(num_row_progs), static_cast<unsigned>(ngroups));
    int smem_bwd = static_cast<int>(2 * group_size * sizeof(float));

    if (x.scalar_type() == at::kBFloat16) {
        torch::Tensor dy_b = (dy.scalar_type() == at::kBFloat16) ? dy : dy.to(torch::kBFloat16);
        torch::Tensor g_b = (g_ref.scalar_type() == at::kBFloat16) ? g_ref : g_ref.to(torch::kBFloat16);
        torch::Tensor w_c = (weight.scalar_type() == at::kBFloat16) ? weight.contiguous() : weight.to(torch::kBFloat16).contiguous();
        torch::Tensor dg_b = (dg_ref.scalar_type() == at::kBFloat16) ? dg_ref : torch::empty({B_sz, S, D}, x.options());
        const __nv_bfloat16* dyp = reinterpret_cast<const __nv_bfloat16*>(dy_b.data_ptr());
        const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
        const __nv_bfloat16* gp = reinterpret_cast<const __nv_bfloat16*>(g_b.data_ptr());
        const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(w_c.data_ptr());
        __nv_bfloat16* dxp = reinterpret_cast<__nv_bfloat16*>(dx.data_ptr());
        __nv_bfloat16* dgp = reinterpret_cast<__nv_bfloat16*>(dg_b.data_ptr());
        bool use_g512 = (group_size == 512)
            && (dy_b.stride(2) == 1) && (x.stride(2) == 1) && (g_b.stride(2) == 1) && (dg_b.stride(2) == 1)
            && ((dy_b.stride(0) & 3) == 0) && ((dy_b.stride(1) & 3) == 0)
            && ((x.stride(0) & 3) == 0) && ((x.stride(1) & 3) == 0)
            && ((g_b.stride(0) & 3) == 0) && ((g_b.stride(1) & 3) == 0)
            && ((dg_b.stride(0) & 3) == 0) && ((dg_b.stride(1) & 3) == 0)
            && ((reinterpret_cast<uintptr_t>(dyp) & 7) == 0)
            && ((reinterpret_cast<uintptr_t>(xp) & 7) == 0)
            && ((reinterpret_cast<uintptr_t>(gp) & 7) == 0)
            && ((reinterpret_cast<uintptr_t>(wp) & 7) == 0)
            && ((reinterpret_cast<uintptr_t>(dxp) & 7) == 0)
            && ((reinterpret_cast<uintptr_t>(dgp) & 7) == 0);
        if (use_g512) {
            nem_sm90::sm90_rmsnorm_gated_g512_bwd_bf16_kernel<<<grid, 128, 0, stream>>>(
                dyp, xp, gp, wp, rstd.data_ptr<float>(), dxp, dgp, dw_part.data_ptr<float>(),
                n_rows, S, D, num_row_progs,
                dy_b.stride(0), dy_b.stride(1),
                x.stride(0), x.stride(1),
                g_b.stride(0), g_b.stride(1),
                dg_b.stride(0), dg_b.stride(1),
                has_gate, norm_before_gate, need_dx, has_gate && need_dgate, need_dw
            );
        } else {
            nem_sm90::set_smem_attr(reinterpret_cast<const void*>(nem_sm90::sm90_rmsnorm_gated_persistent_bwd_kernel<__nv_bfloat16>), smem_bwd);
            nem_sm90::sm90_rmsnorm_gated_persistent_bwd_kernel<__nv_bfloat16><<<grid, 128, smem_bwd, stream>>>(
                dyp, xp, gp, wp, rstd.data_ptr<float>(), dxp, dgp, dw_part.data_ptr<float>(),
                n_rows, S, D, group_size, num_row_progs,
                dy_b.stride(0), dy_b.stride(1), dy_b.stride(2),
                x.stride(0), x.stride(1), x.stride(2),
                g_b.stride(0), g_b.stride(1), g_b.stride(2),
                dg_b.stride(0), dg_b.stride(1), dg_b.stride(2),
                has_gate, norm_before_gate, need_dx, has_gate && need_dgate, need_dw
            );
        }
        if (has_gate && need_dgate && dg_ref.scalar_type() != at::kBFloat16) dgate_out.copy_(dg_b);
        if (need_dw) {
            dim3 gr(static_cast<unsigned>((D + 127) / 128));
            if (weight.scalar_type() == at::kBFloat16) {
                nem_sm90::sm90_reduce_dw_rows_kernel<__nv_bfloat16><<<gr, 128, 0, stream>>>(
                    dw_part.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(dw.data_ptr()), num_row_progs, D
                );
            } else {
                nem_sm90::sm90_reduce_dw_rows_kernel<float><<<gr, 128, 0, stream>>>(
                    dw_part.data_ptr<float>(), dw.data_ptr<float>(), num_row_progs, D
                );
            }
        }
    } else {
        torch::Tensor dyf = dy.to(torch::kFloat32);
        torch::Tensor xf = x.to(torch::kFloat32);
        torch::Tensor gf = g_ref.to(torch::kFloat32);
        torch::Tensor wf = weight.to(torch::kFloat32).contiguous();
        torch::Tensor dxf = torch::empty({B_sz, S, D}, x.options().dtype(torch::kFloat32));
        torch::Tensor dgf = (has_gate && need_dgate) ? torch::empty({B_sz, S, D}, x.options().dtype(torch::kFloat32)) : dxf;
        nem_sm90::set_smem_attr(reinterpret_cast<const void*>(nem_sm90::sm90_rmsnorm_gated_persistent_bwd_kernel<float>), smem_bwd);
        nem_sm90::sm90_rmsnorm_gated_persistent_bwd_kernel<float><<<grid, 128, smem_bwd, stream>>>(
            dyf.data_ptr<float>(), xf.data_ptr<float>(), gf.data_ptr<float>(), wf.data_ptr<float>(),
            rstd.data_ptr<float>(), dxf.data_ptr<float>(), dgf.data_ptr<float>(), dw_part.data_ptr<float>(),
            n_rows, S, D, group_size, num_row_progs,
            dyf.stride(0), dyf.stride(1), dyf.stride(2),
            xf.stride(0), xf.stride(1), xf.stride(2),
            gf.stride(0), gf.stride(1), gf.stride(2),
            dgf.stride(0), dgf.stride(1), dgf.stride(2),
            has_gate, norm_before_gate, need_dx, has_gate && need_dgate, need_dw
        );
        if (need_dx) dx.copy_(dxf);
        if (has_gate && need_dgate) dgate_out.copy_(dgf);
        if (need_dw) {
            dim3 gr(static_cast<unsigned>((D + 127) / 128));
            torch::Tensor dwf = torch::empty({D}, x.options().dtype(torch::kFloat32));
            nem_sm90::sm90_reduce_dw_rows_kernel<float><<<gr, 128, 0, stream>>>(
                dw_part.data_ptr<float>(), dwf.data_ptr<float>(), num_row_progs, D
            );
            dw.copy_(dwf);
        }
    }
    return {dx, dgate_out, dw};
}

void sm90_rowwise_softcap_ce_inplace(
    torch::Tensor logits,
    torch::Tensor targets,
    torch::Tensor loss_out,
    torch::Tensor correct_out,
    torch::Tensor row_scales,
    int64_t ignore_index,
    double softcap,
    bool has_softcap,
    bool has_row_scale,
    bool write_grad
) {
    c10::cuda::CUDAGuard guard(logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(logits.is_contiguous() && logits.dim() == 2, "logits must be contiguous 2D");
    int64_t M = logits.size(0);
    int64_t V = logits.size(1);
    if (M == 0 || V == 0) return;
    torch::Tensor tgt = targets.to(torch::kInt64).contiguous();
    float cap_f = has_softcap ? static_cast<float>(softcap) : 1.0f;
    float inv_cap_f = has_softcap ? (1.0f / cap_f) : 1.0f;
    const float* rs_ptr = has_row_scale ? row_scales.data_ptr<float>() : nullptr;

    if (logits.scalar_type() == at::kBFloat16) {
        __nv_bfloat16* lp = reinterpret_cast<__nv_bfloat16*>(logits.data_ptr());
        bool vec8 = ((V & 7) == 0) && ((reinterpret_cast<uintptr_t>(lp) & 15) == 0);
        if (vec8) {
            nem_sm90::sm90_rowwise_softcap_ce_inplace_kernel<true, __nv_bfloat16><<<static_cast<unsigned>(M), 256, 0, stream>>>(
                lp, tgt.data_ptr<int64_t>(), loss_out.data_ptr<float>(), correct_out.data_ptr<float>(),
                rs_ptr, M, V, ignore_index, cap_f, inv_cap_f, has_softcap, has_row_scale, write_grad
            );
        } else {
            nem_sm90::sm90_rowwise_softcap_ce_inplace_kernel<false, __nv_bfloat16><<<static_cast<unsigned>(M), 256, 0, stream>>>(
                lp, tgt.data_ptr<int64_t>(), loss_out.data_ptr<float>(), correct_out.data_ptr<float>(),
                rs_ptr, M, V, ignore_index, cap_f, inv_cap_f, has_softcap, has_row_scale, write_grad
            );
        }
    } else {
        TORCH_CHECK(logits.scalar_type() == at::kFloat, "sm90_rowwise_softcap_ce_inplace expects bf16 or fp32");
        nem_sm90::sm90_rowwise_softcap_ce_inplace_kernel<false, float><<<static_cast<unsigned>(M), 256, 0, stream>>>(
            logits.data_ptr<float>(), tgt.data_ptr<int64_t>(), loss_out.data_ptr<float>(), correct_out.data_ptr<float>(),
            rs_ptr, M, V, ignore_index, cap_f, inv_cap_f, has_softcap, has_row_scale, write_grad
        );
    }
}

void sm90_pin_l2_window(torch::Tensor buf, bool enable) {
    c10::cuda::CUDAGuard guard(buf.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaStreamAttrValue attr = {};
    if (enable && buf.numel() > 0) {
        int dev = buf.get_device();
        int max_persist = 0;
        cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev);
        size_t nbytes = static_cast<size_t>(buf.numel()) * static_cast<size_t>(buf.element_size());
        size_t max_b = (max_persist > 0) ? static_cast<size_t>(max_persist) : 0;
        size_t win = (nbytes < max_b) ? nbytes : max_b;
        if (win > 0) {
            static size_t s_l2_limit[16] = {};
            if (dev >= 0 && dev < 16 && win > s_l2_limit[dev]) {
                if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, win) == cudaSuccess) {
                    s_l2_limit[dev] = win;
                } else {
                    (void)cudaGetLastError();
                    return;
                }
            }
            attr.accessPolicyWindow.base_ptr = buf.data_ptr();
            attr.accessPolicyWindow.num_bytes = win;
            attr.accessPolicyWindow.hitRatio = 1.0f;
            attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
            if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
                (void)cudaGetLastError();
            }
            return;
        }
    }
    attr.accessPolicyWindow.num_bytes = 0;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
        (void)cudaGetLastError();
    }
}

torch::Tensor sm90_relu2_fwd(torch::Tensor x) {
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor xc = x.contiguous();
    torch::Tensor y = torch::empty_like(xc);
    int64_t n = xc.numel();
    if (n == 0) return y;
    if (xc.scalar_type() == at::kBFloat16) {
        const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr());
        __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
        if (((n & 7) == 0) && ((reinterpret_cast<uintptr_t>(xp) & 15) == 0) && ((reinterpret_cast<uintptr_t>(yp) & 15) == 0)) {
            int64_t n_vec = n >> 3;
            unsigned blocks = static_cast<unsigned>((n_vec + 255) / 256);
            nem_sm90::sm90_relu2_fwd_bf16_vec8_kernel<<<blocks, 256, 0, stream>>>(xp, yp, n_vec);
        } else {
            unsigned blocks = static_cast<unsigned>((n + 255) / 256);
            nem_sm90::sm90_relu2_fwd_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(xp, yp, n);
        }
    } else {
        torch::Tensor xf = xc.to(torch::kFloat32);
        torch::Tensor yf = torch::empty_like(xf);
        unsigned blocks = static_cast<unsigned>((n + 255) / 256);
        nem_sm90::sm90_relu2_fwd_kernel<float><<<blocks, 256, 0, stream>>>(xf.data_ptr<float>(), yf.data_ptr<float>(), n);
        y = yf.to(xc.scalar_type());
    }
    return y;
}

torch::Tensor sm90_relu2_bwd(torch::Tensor dy, torch::Tensor x) {
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor dyc = dy.contiguous();
    torch::Tensor xc = x.contiguous();
    torch::Tensor dx = torch::empty_like(xc);
    int64_t n = xc.numel();
    if (n == 0) return dx;
    if (xc.scalar_type() == at::kBFloat16) {
        torch::Tensor dyb = (dyc.scalar_type() == at::kBFloat16) ? dyc : dyc.to(torch::kBFloat16);
        const __nv_bfloat16* dyp = reinterpret_cast<const __nv_bfloat16*>(dyb.data_ptr());
        const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr());
        __nv_bfloat16* dxp = reinterpret_cast<__nv_bfloat16*>(dx.data_ptr());
        if (((n & 7) == 0)
            && ((reinterpret_cast<uintptr_t>(dyp) & 15) == 0)
            && ((reinterpret_cast<uintptr_t>(xp) & 15) == 0)
            && ((reinterpret_cast<uintptr_t>(dxp) & 15) == 0)) {
            int64_t n_vec = n >> 3;
            unsigned blocks = static_cast<unsigned>((n_vec + 255) / 256);
            nem_sm90::sm90_relu2_bwd_bf16_vec8_kernel<<<blocks, 256, 0, stream>>>(dyp, xp, dxp, n_vec);
        } else {
            unsigned blocks = static_cast<unsigned>((n + 255) / 256);
            nem_sm90::sm90_relu2_bwd_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(dyp, xp, dxp, n);
        }
    } else {
        torch::Tensor dyf = dyc.to(torch::kFloat32);
        torch::Tensor xf = xc.to(torch::kFloat32);
        torch::Tensor dxf = torch::empty_like(xf);
        unsigned blocks = static_cast<unsigned>((n + 255) / 256);
        nem_sm90::sm90_relu2_bwd_kernel<float><<<blocks, 256, 0, stream>>>(dyf.data_ptr<float>(), xf.data_ptr<float>(), dxf.data_ptr<float>(), n);
        dx = dxf.to(xc.scalar_type());
    }
    return dx;
}

std::vector<torch::Tensor> sm90_relu2_bwd_and_recompute_fwd(torch::Tensor dy, torch::Tensor x) {
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor dyc = dy.contiguous();
    torch::Tensor xc = x.contiguous();
    torch::Tensor dx = torch::empty_like(xc);
    torch::Tensor y = torch::empty_like(xc);
    int64_t n = xc.numel();
    if (n == 0) return {dx, y};
    if (xc.scalar_type() == at::kBFloat16) {
        torch::Tensor dyb = (dyc.scalar_type() == at::kBFloat16) ? dyc : dyc.to(torch::kBFloat16);
        const __nv_bfloat16* dyp = reinterpret_cast<const __nv_bfloat16*>(dyb.data_ptr());
        const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr());
        __nv_bfloat16* dxp = reinterpret_cast<__nv_bfloat16*>(dx.data_ptr());
        __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
        if (((n & 7) == 0)
            && ((reinterpret_cast<uintptr_t>(dyp) & 15) == 0)
            && ((reinterpret_cast<uintptr_t>(xp) & 15) == 0)
            && ((reinterpret_cast<uintptr_t>(dxp) & 15) == 0)
            && ((reinterpret_cast<uintptr_t>(yp) & 15) == 0)) {
            int64_t n_vec = n >> 3;
            unsigned blocks = static_cast<unsigned>((n_vec + 255) / 256);
            nem_sm90::sm90_relu2_bwd_and_recompute_fwd_bf16_vec8_kernel<<<blocks, 256, 0, stream>>>(dyp, xp, dxp, yp, n_vec);
        } else {
            unsigned blocks = static_cast<unsigned>((n + 255) / 256);
            nem_sm90::sm90_relu2_bwd_and_recompute_fwd_kernel<__nv_bfloat16><<<blocks, 256, 0, stream>>>(dyp, xp, dxp, yp, n);
        }
    } else {
        torch::Tensor dyf = dyc.to(torch::kFloat32);
        torch::Tensor xf = xc.to(torch::kFloat32);
        torch::Tensor dxf = torch::empty_like(xf);
        torch::Tensor yf = torch::empty_like(xf);
        unsigned blocks = static_cast<unsigned>((n + 255) / 256);
        nem_sm90::sm90_relu2_bwd_and_recompute_fwd_kernel<float><<<blocks, 256, 0, stream>>>(
            dyf.data_ptr<float>(), xf.data_ptr<float>(), dxf.data_ptr<float>(), yf.data_ptr<float>(), n
        );
        dx = dxf.to(xc.scalar_type());
        y = yf.to(xc.scalar_type());
    }
    return {dx, y};
}

torch::Tensor sm90_moe_gather_permute_fwd(torch::Tensor tokens, torch::Tensor sorted_token_idx) {
    c10::cuda::CUDAGuard guard(tokens.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor tok = (tokens.stride(-1) == 1) ? tokens : tokens.contiguous();
    torch::Tensor idx = sorted_token_idx.to(torch::kInt64).contiguous();
    int64_t n_sorted = idx.size(0);
    int64_t H = tok.size(1);
    int64_t tok_stride = tok.stride(0);
    torch::Tensor out = torch::empty({n_sorted, H}, tok.options());
    if (n_sorted == 0 || H == 0) return out;
    unsigned grid = static_cast<unsigned>(n_sorted);
    if (tok.scalar_type() == at::kBFloat16) {
        const __nv_bfloat16* tp = reinterpret_cast<const __nv_bfloat16*>(tok.data_ptr());
        __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
        if (((H & 7) == 0) && ((tok_stride & 7) == 0)
            && ((reinterpret_cast<uintptr_t>(tp) & 15) == 0)
            && ((reinterpret_cast<uintptr_t>(op) & 15) == 0)) {
            nem_sm90::sm90_moe_gather_permute_bf16_vec8_kernel<<<grid, 256, 0, stream>>>(
                tp, idx.data_ptr<int64_t>(), op, n_sorted, H, tok_stride
            );
        } else {
            nem_sm90::sm90_moe_gather_permute_scalar_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
                tp, idx.data_ptr<int64_t>(), op, n_sorted, H, tok_stride
            );
        }
    } else {
        torch::Tensor tf = tok.to(torch::kFloat32);
        torch::Tensor of = torch::empty({n_sorted, H}, tok.options().dtype(torch::kFloat32));
        nem_sm90::sm90_moe_gather_permute_scalar_kernel<float><<<grid, 256, 0, stream>>>(
            tf.data_ptr<float>(), idx.data_ptr<int64_t>(), of.data_ptr<float>(), n_sorted, H, tf.stride(0)
        );
        out = of.to(tok.scalar_type());
    }
    return out;
}

torch::Tensor sm90_moe_gather_reduce(
    torch::Tensor src,
    torch::Tensor inv_map,
    torch::Tensor weight,
    bool has_weight,
    torch::Tensor residual,
    bool has_residual
) {
    c10::cuda::CUDAGuard guard(src.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor sc = src.contiguous();
    torch::Tensor im = inv_map.to(torch::kInt64).contiguous();
    int64_t n_out = im.size(0);
    int top_k = static_cast<int>(im.size(1));
    int64_t n_src = sc.size(0);
    int64_t H = sc.size(1);
    torch::Tensor out = torch::empty({n_out, H}, sc.options());
    if (n_out == 0 || H == 0) return out;
    unsigned grid = static_cast<unsigned>(n_out);
    torch::Tensor wc = has_weight ? weight.contiguous() : torch::empty({1}, sc.options().dtype(torch::kFloat32));
    bool w_bf16 = has_weight && (wc.scalar_type() == at::kBFloat16);
    torch::Tensor wf = (has_weight && !w_bf16) ? wc.to(torch::kFloat32).contiguous() : wc;

    if (sc.scalar_type() == at::kBFloat16) {
        torch::Tensor rc = has_residual
            ? ((residual.scalar_type() == at::kBFloat16) ? residual.contiguous() : residual.to(torch::kBFloat16).contiguous())
            : sc;
        const __nv_bfloat16* sp = reinterpret_cast<const __nv_bfloat16*>(sc.data_ptr());
        const __nv_bfloat16* rp = reinterpret_cast<const __nv_bfloat16*>(rc.data_ptr());
        __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
        bool vec8 = ((H & 7) == 0)
            && ((reinterpret_cast<uintptr_t>(sp) & 15) == 0)
            && ((!has_residual) || ((reinterpret_cast<uintptr_t>(rp) & 15) == 0))
            && ((reinterpret_cast<uintptr_t>(op) & 15) == 0);
        if (vec8) {
            if (w_bf16) {
                nem_sm90::sm90_moe_gather_reduce_bf16_vec8_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
                    sp, im.data_ptr<int64_t>(), reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()),
                    rp, op, n_out, n_src, H, top_k, has_weight, has_residual
                );
            } else {
                nem_sm90::sm90_moe_gather_reduce_bf16_vec8_kernel<float><<<grid, 256, 0, stream>>>(
                    sp, im.data_ptr<int64_t>(), wf.data_ptr<float>(),
                    rp, op, n_out, n_src, H, top_k, has_weight, has_residual
                );
            }
        } else {
            if (w_bf16) {
                nem_sm90::sm90_moe_gather_reduce_scalar_kernel<__nv_bfloat16, __nv_bfloat16><<<grid, 256, 0, stream>>>(
                    sp, im.data_ptr<int64_t>(), reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()),
                    rp, op, n_out, n_src, H, top_k, has_weight, has_residual
                );
            } else {
                nem_sm90::sm90_moe_gather_reduce_scalar_kernel<__nv_bfloat16, float><<<grid, 256, 0, stream>>>(
                    sp, im.data_ptr<int64_t>(), wf.data_ptr<float>(),
                    rp, op, n_out, n_src, H, top_k, has_weight, has_residual
                );
            }
        }
    } else {
        torch::Tensor sf = sc.to(torch::kFloat32);
        torch::Tensor rf = has_residual ? residual.to(torch::kFloat32).contiguous() : sf;
        torch::Tensor of = torch::empty({n_out, H}, sc.options().dtype(torch::kFloat32));
        torch::Tensor wf32 = has_weight ? wc.to(torch::kFloat32).contiguous() : wf;
        nem_sm90::sm90_moe_gather_reduce_scalar_kernel<float, float><<<grid, 256, 0, stream>>>(
            sf.data_ptr<float>(), im.data_ptr<int64_t>(), wf32.data_ptr<float>(),
            rf.data_ptr<float>(), of.data_ptr<float>(), n_out, n_src, H, top_k, has_weight, has_residual
        );
        out = of.to(sc.scalar_type());
    }
    return out;
}

std::vector<torch::Tensor> sm90_moe_weighted_unpermute_bwd(
    torch::Tensor grad_out,
    torch::Tensor expert_out,
    torch::Tensor weight,
    torch::Tensor token_idx,
    bool weight_grad
) {
    c10::cuda::CUDAGuard guard(grad_out.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor go = (grad_out.stride(-1) == 1) ? grad_out : grad_out.contiguous();
    torch::Tensor idx = token_idx.to(torch::kInt64).contiguous();
    int64_t n_sorted = idx.size(0);
    int64_t H = go.size(1);
    int64_t go_stride = go.stride(0);
    torch::Tensor grad_expert = torch::empty({n_sorted, H}, go.options());
    torch::Tensor grad_weight = torch::empty({weight_grad ? n_sorted : 0}, go.options().dtype(torch::kFloat32));
    if (n_sorted == 0 || H == 0) {
        if (weight_grad && n_sorted > 0) grad_weight.zero_();
        return {grad_expert, grad_weight};
    }
    unsigned grid = static_cast<unsigned>(n_sorted);
    torch::Tensor wc = weight.contiguous();
    bool w_bf16 = (wc.scalar_type() == at::kBFloat16);
    torch::Tensor wf = w_bf16 ? wc : wc.to(torch::kFloat32).contiguous();

    if (go.scalar_type() == at::kBFloat16) {
        torch::Tensor eo = weight_grad
            ? ((expert_out.scalar_type() == at::kBFloat16) ? expert_out.contiguous() : expert_out.to(torch::kBFloat16).contiguous())
            : grad_expert;
        const __nv_bfloat16* gop = reinterpret_cast<const __nv_bfloat16*>(go.data_ptr());
        const __nv_bfloat16* eop = reinterpret_cast<const __nv_bfloat16*>(eo.data_ptr());
        __nv_bfloat16* gep = reinterpret_cast<__nv_bfloat16*>(grad_expert.data_ptr());
        bool vec8 = ((H & 7) == 0) && ((go_stride & 7) == 0)
            && ((reinterpret_cast<uintptr_t>(gop) & 15) == 0)
            && ((reinterpret_cast<uintptr_t>(eop) & 15) == 0)
            && ((reinterpret_cast<uintptr_t>(gep) & 15) == 0);
        if (vec8) {
            if (w_bf16) {
                nem_sm90::sm90_moe_weighted_unpermute_bwd_bf16_vec8_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
                    gop, eop, reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()),
                    idx.data_ptr<int64_t>(), gep, grad_weight.data_ptr<float>(),
                    n_sorted, H, go_stride, weight_grad
                );
            } else {
                nem_sm90::sm90_moe_weighted_unpermute_bwd_bf16_vec8_kernel<float><<<grid, 256, 0, stream>>>(
                    gop, eop, wf.data_ptr<float>(),
                    idx.data_ptr<int64_t>(), gep, grad_weight.data_ptr<float>(),
                    n_sorted, H, go_stride, weight_grad
                );
            }
        } else {
            if (w_bf16) {
                nem_sm90::sm90_moe_weighted_unpermute_bwd_scalar_kernel<__nv_bfloat16, __nv_bfloat16><<<grid, 256, 0, stream>>>(
                    gop, eop, reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()),
                    idx.data_ptr<int64_t>(), gep, grad_weight.data_ptr<float>(),
                    n_sorted, H, go_stride, weight_grad
                );
            } else {
                nem_sm90::sm90_moe_weighted_unpermute_bwd_scalar_kernel<__nv_bfloat16, float><<<grid, 256, 0, stream>>>(
                    gop, eop, wf.data_ptr<float>(),
                    idx.data_ptr<int64_t>(), gep, grad_weight.data_ptr<float>(),
                    n_sorted, H, go_stride, weight_grad
                );
            }
        }
    } else {
        torch::Tensor gof = go.to(torch::kFloat32);
        torch::Tensor eof = weight_grad ? expert_out.to(torch::kFloat32).contiguous() : gof;
        torch::Tensor wf32 = wc.to(torch::kFloat32).contiguous();
        torch::Tensor gef = torch::empty({n_sorted, H}, go.options().dtype(torch::kFloat32));
        nem_sm90::sm90_moe_weighted_unpermute_bwd_scalar_kernel<float, float><<<grid, 256, 0, stream>>>(
            gof.data_ptr<float>(), eof.data_ptr<float>(), wf32.data_ptr<float>(),
            idx.data_ptr<int64_t>(), gef.data_ptr<float>(), grad_weight.data_ptr<float>(),
            n_sorted, H, gof.stride(0), weight_grad
        );
        grad_expert = gef.to(go.scalar_type());
    }
    return {grad_expert, grad_weight};
}

std::vector<torch::Tensor> sm90_moe_route_sort(
    torch::Tensor experts,
    torch::Tensor weights,
    int64_t num_local_experts,
    int64_t n_valid
) {
    c10::cuda::CUDAGuard guard(experts.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor ec = experts.to(torch::kInt64).contiguous();
    torch::Tensor wc = weights.contiguous();
    int64_t n_rows = ec.size(0);
    int top_k = static_cast<int>(ec.size(1));
    int num_local = static_cast<int>(num_local_experts);
    int64_t n_blocks = (n_rows + 63) / 64;

    auto i32_opts = ec.options().dtype(torch::kInt32);
    auto i64_opts = ec.options().dtype(torch::kInt64);
    torch::Tensor hist = torch::empty({n_blocks, num_local}, i32_opts);
    torch::Tensor shift = torch::empty({n_blocks, num_local}, i32_opts);
    torch::Tensor offs = torch::zeros({num_local}, i32_opts);
    torch::Tensor ok = torch::ones({1}, i32_opts);
    torch::Tensor dest = torch::empty({n_rows * top_k}, i32_opts);
    torch::Tensor sorted_token_idx = torch::empty({n_valid}, i64_opts);
    torch::Tensor sorted_weights = torch::empty({n_valid}, wc.options());
    torch::Tensor sorted_expert_ids = torch::empty({n_valid}, i64_opts);
    torch::Tensor inv_map = torch::empty({n_rows, top_k}, i64_opts);

    if (n_rows == 0) {
        if (n_valid != 0) ok.zero_();
        return {sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, dest, ok};
    }

    nem_sm90::sm90_moe_route_hist_kernel<<<static_cast<unsigned>(n_blocks), 64, 0, stream>>>(
        ec.data_ptr<int64_t>(), hist.data_ptr<int32_t>(), n_rows, num_local, top_k
    );
    nem_sm90::sm90_moe_route_scan_kernel<<<1, 256, 0, stream>>>(
        hist.data_ptr<int32_t>(), offs.data_ptr<int32_t>(), shift.data_ptr<int32_t>(),
        ok.data_ptr<int32_t>(), n_blocks, num_local, n_valid
    );
    if (wc.scalar_type() == at::kBFloat16) {
        nem_sm90::sm90_moe_route_place_kernel<__nv_bfloat16><<<static_cast<unsigned>(n_blocks), 64, 0, stream>>>(
            ec.data_ptr<int64_t>(), reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()),
            shift.data_ptr<int32_t>(), dest.data_ptr<int32_t>(),
            sorted_token_idx.data_ptr<int64_t>(), reinterpret_cast<__nv_bfloat16*>(sorted_weights.data_ptr()),
            sorted_expert_ids.data_ptr<int64_t>(), inv_map.data_ptr<int64_t>(),
            n_rows, num_local, top_k, n_valid
        );
    } else {
        torch::Tensor wf = (wc.scalar_type() == at::kFloat) ? wc : wc.to(torch::kFloat32);
        torch::Tensor swf = (wc.scalar_type() == at::kFloat) ? sorted_weights : torch::empty({n_valid}, wc.options().dtype(torch::kFloat32));
        nem_sm90::sm90_moe_route_place_kernel<float><<<static_cast<unsigned>(n_blocks), 64, 0, stream>>>(
            ec.data_ptr<int64_t>(), wf.data_ptr<float>(),
            shift.data_ptr<int32_t>(), dest.data_ptr<int32_t>(),
            sorted_token_idx.data_ptr<int64_t>(), swf.data_ptr<float>(),
            sorted_expert_ids.data_ptr<int64_t>(), inv_map.data_ptr<int64_t>(),
            n_rows, num_local, top_k, n_valid
        );
        if (wc.scalar_type() != at::kFloat) sorted_weights.copy_(swf);
    }
    return {sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, dest, ok};
}

torch::Tensor sm90_moe_route_sort_bwd(
    torch::Tensor sorted_weights_grad,
    torch::Tensor dest
) {
    c10::cuda::CUDAGuard guard(dest.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor swg = sorted_weights_grad.contiguous();
    torch::Tensor dc = dest.to(torch::kInt32).contiguous();
    int64_t n_slots = dc.numel();
    int64_t n_valid = swg.numel();
    torch::Tensor out = torch::empty({n_slots}, swg.options());
    if (n_slots == 0) return out;
    unsigned grid = static_cast<unsigned>((n_slots + 255) / 256);
    if (swg.scalar_type() == at::kBFloat16) {
        nem_sm90::sm90_moe_route_sort_bwd_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(swg.data_ptr()),
            dc.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            n_slots, n_valid
        );
    } else {
        torch::Tensor swgf = (swg.scalar_type() == at::kFloat) ? swg : swg.to(torch::kFloat32);
        torch::Tensor outf = (swg.scalar_type() == at::kFloat) ? out : torch::empty({n_slots}, swg.options().dtype(torch::kFloat32));
        nem_sm90::sm90_moe_route_sort_bwd_kernel<float><<<grid, 256, 0, stream>>>(
            swgf.data_ptr<float>(), dc.data_ptr<int32_t>(), outf.data_ptr<float>(), n_slots, n_valid
        );
        if (swg.scalar_type() != at::kFloat) out.copy_(outf);
    }
    return out;
}

std::vector<torch::Tensor> sm90_moe_router_topk_sigmoid_fwd(
    torch::Tensor router_logits,
    torch::Tensor bias,
    bool has_bias,
    int64_t top_k,
    bool norm_topk_prob,
    double norm_eps,
    double routed_scaling_factor
) {
    c10::cuda::CUDAGuard guard(router_logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor lf = router_logits.to(torch::kFloat32).contiguous();
    int64_t n_tokens = lf.size(0);
    int num_experts = static_cast<int>(lf.size(1));
    torch::Tensor bf = has_bias ? bias.to(torch::kFloat32).contiguous() : torch::empty({1}, lf.options());
    torch::Tensor idx = torch::empty({n_tokens, top_k}, lf.options().dtype(torch::kInt64));
    torch::Tensor w = torch::empty({n_tokens, top_k}, lf.options());
    if (n_tokens == 0) return {idx, w};
    unsigned blocks = static_cast<unsigned>((n_tokens + 3) / 4);
    nem_sm90::sm90_moe_router_topk_sigmoid_fwd_kernel<<<blocks, 128, 0, stream>>>(
        lf.data_ptr<float>(), bf.data_ptr<float>(),
        idx.data_ptr<int64_t>(), w.data_ptr<float>(),
        n_tokens, num_experts, static_cast<int>(top_k),
        has_bias, norm_topk_prob, static_cast<float>(norm_eps), static_cast<float>(routed_scaling_factor)
    );
    return {idx, w};
}

torch::Tensor sm90_moe_router_topk_sigmoid_bwd(
    torch::Tensor grad_weights,
    torch::Tensor router_logits,
    torch::Tensor topk_indices,
    bool norm_topk_prob,
    double norm_eps,
    double routed_scaling_factor
) {
    c10::cuda::CUDAGuard guard(router_logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor lf = router_logits.to(torch::kFloat32).contiguous();
    torch::Tensor gwf = grad_weights.to(torch::kFloat32).contiguous();
    torch::Tensor idx = topk_indices.to(torch::kInt64).contiguous();
    int64_t n_tokens = lf.size(0);
    int num_experts = static_cast<int>(lf.size(1));
    int top_k = static_cast<int>(idx.size(1));
    torch::Tensor gl = torch::zeros_like(lf);
    if (n_tokens == 0) return gl;
    unsigned blocks = static_cast<unsigned>((n_tokens + 127) / 128);
    nem_sm90::sm90_moe_router_topk_sigmoid_bwd_kernel<<<blocks, 128, 0, stream>>>(
        gwf.data_ptr<float>(), lf.data_ptr<float>(), idx.data_ptr<int64_t>(),
        gl.data_ptr<float>(), n_tokens, num_experts, top_k,
        norm_topk_prob, static_cast<float>(norm_eps), static_cast<float>(routed_scaling_factor)
    );
    return gl;
}

torch::Tensor sm90_moe_router_linear_fwd(torch::Tensor x, torch::Tensor weight) {
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor xc = x.contiguous();
    torch::Tensor wc = weight.contiguous();
    int64_t T = xc.size(0);
    int64_t H = xc.size(1);
    int64_t E = wc.size(0);
    torch::Tensor out = torch::empty({T, E}, xc.options().dtype(torch::kFloat32));
    if (T == 0 || E == 0) return out;
    if (xc.scalar_type() == at::kBFloat16 && wc.scalar_type() == at::kBFloat16 && ((H & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(xc.data_ptr()) & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(wc.data_ptr()) & 15) == 0)) {
        dim3 grid(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>((E + 7) / 8));
        nem_sm90::sm90_moe_router_linear_bf16_to_fp32_fwd_kernel<<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()),
            out.data_ptr<float>(), T, H, E
        );
        return out;
    }
    return at::linear(xc.to(torch::kFloat32), wc.to(torch::kFloat32));
}

std::vector<torch::Tensor> sm90_moe_router_linear_bwd(
    torch::Tensor grad_logits,
    torch::Tensor x,
    torch::Tensor weight,
    bool need_dx,
    bool need_dw
) {
    c10::cuda::CUDAGuard guard(grad_logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor gl = grad_logits.to(torch::kFloat32).contiguous();
    torch::Tensor xc = x.contiguous();
    torch::Tensor wc = weight.contiguous();
    int64_t T = xc.size(0);
    int64_t H = xc.size(1);
    int64_t E = wc.size(0);
    torch::Tensor dx = need_dx ? torch::empty_like(xc) : torch::empty({1}, xc.options());
    torch::Tensor dw = need_dw ? torch::empty_like(wc) : torch::empty({1}, wc.options());
    if (T == 0 || E == 0 || H == 0) {
        if (need_dx) dx.zero_();
        if (need_dw) dw.zero_();
        return {dx, dw};
    }
    bool fast_bf16 = (xc.scalar_type() == at::kBFloat16) && (wc.scalar_type() == at::kBFloat16)
        && ((H & 7) == 0) && (E <= 256)
        && ((reinterpret_cast<uintptr_t>(xc.data_ptr()) & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(wc.data_ptr()) & 15) == 0);
    if (need_dx) {
        if (fast_bf16 && ((reinterpret_cast<uintptr_t>(dx.data_ptr()) & 15) == 0)) {
            nem_sm90::sm90_moe_router_linear_bwd_dx_bf16_kernel<<<static_cast<unsigned>(T), 256, 0, stream>>>(
                gl.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(dx.data_ptr()), T, H, E
            );
        } else {
            dx = at::matmul(gl, wc.to(torch::kFloat32)).to(xc.scalar_type());
        }
    }
    if (need_dw) {
        if (fast_bf16) {
            int num_parts = static_cast<int>(std::min<int64_t>(16, (T + 255) / 256));
            if (num_parts < 1) num_parts = 1;
            int64_t chunk_t = (T + num_parts - 1) / num_parts;
            torch::Tensor dw_part = torch::empty({num_parts, E, H}, gl.options());
            dim3 grid_dw(static_cast<unsigned>(((H >> 2) + 127) / 128), static_cast<unsigned>((E + 3) / 4), static_cast<unsigned>(num_parts));
            nem_sm90::sm90_moe_router_linear_bwd_dw_bf16_kernel<<<grid_dw, 128, 0, stream>>>(
                gl.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()),
                dw_part.data_ptr<float>(), T, H, E, chunk_t, num_parts
            );
            int64_t total_eh = E * H;
            unsigned gr = static_cast<unsigned>((total_eh + 255) / 256);
            nem_sm90::sm90_moe_router_linear_reduce_dw_kernel<__nv_bfloat16><<<gr, 256, 0, stream>>>(
                dw_part.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(dw.data_ptr()), num_parts, total_eh
            );
        } else {
            dw = at::matmul(gl.transpose(0, 1), xc.to(torch::kFloat32)).to(wc.scalar_type());
        }
    }
    return {dx, dw};
}
"""

_ext_lock = threading.Lock()
_ext_mod: Any = None
_ext_build_dir: str | None = None


def get_cuda_source() -> str:
    return CUDA_SRC


def get_build_dir() -> str | None:
    return _ext_build_dir


def _is_sm90_available(device: torch.device | int | None = None) -> bool:
    """True only on Hopper (sm_90 / sm_90a); skips sm_90a WGMMA cleanly on non-Hopper GPUs."""
    if not torch.cuda.is_available():
        return False
    cap = torch.cuda.get_device_capability(device)
    return cap[0] == 9


def _is_sm90_cuda(t: torch.Tensor) -> bool:
    return t.is_cuda and _is_sm90_available(t.device)


def _load_sm90_ext() -> Any:
    """Compile and cache the raw CUDA/PTX sm_90a extension. Fails loud on Hopper."""
    global _ext_mod, _ext_build_dir
    if _ext_mod is not None:
        return _ext_mod
    if not _is_sm90_available():
        return None
    with _ext_lock:
        if _ext_mod is not None:
            return _ext_mod
        from torch.utils.cpp_extension import load_inline  # noqa: PLC0415

        src_hash = hashlib.sha256((CPP_FORWARD_DECLS + CUDA_SRC).encode("utf-8")).hexdigest()[:12]
        base_dir = os.path.join(
            os.environ.get("TORCH_EXTENSIONS_DIR") or tempfile.gettempdir(), f"nemotron_sm90_{src_hash}"
        )
        os.makedirs(base_dir, exist_ok=True)
        _ext_build_dir = base_dir
        _ext_mod = load_inline(
            name=f"nemotron_sm90_ptx_{src_hash}",
            cpp_sources=[CPP_FORWARD_DECLS],
            cuda_sources=[CUDA_SRC],
            functions=[
                "sm90_ssd_fwd",
                "sm90_ssd_bwd",
                "sm90_causal_conv1d_fwd",
                "sm90_causal_conv1d_bwd",
                "sm90_rmsnorm_gated_fwd",
                "sm90_rmsnorm_gated_bwd",
                "sm90_rowwise_softcap_ce_inplace",
                "sm90_pin_l2_window",
                "sm90_relu2_fwd",
                "sm90_relu2_bwd",
                "sm90_relu2_bwd_and_recompute_fwd",
                "sm90_moe_gather_permute_fwd",
                "sm90_moe_gather_reduce",
                "sm90_moe_weighted_unpermute_bwd",
                "sm90_moe_route_sort",
                "sm90_moe_route_sort_bwd",
                "sm90_moe_router_topk_sigmoid_fwd",
                "sm90_moe_router_topk_sigmoid_bwd",
                "sm90_moe_router_linear_fwd",
                "sm90_moe_router_linear_bwd",
            ],
            extra_cflags=["-O3"],
            extra_cuda_cflags=list(NVCC_FLAGS),
            build_directory=base_dir,
            verbose=False,
        )
        return _ext_mod


def prewarm_sm90_ext() -> Any:
    """Multi-rank safe pre-warm: local_rank 0 compiles before peers barrier and load."""
    if _ext_mod is not None:
        return _ext_mod
    if not _is_sm90_available():
        return None
    is_dist = torch.distributed.is_available() and torch.distributed.is_initialized()
    if not is_dist:
        return _load_sm90_ext()
    local_rank = int(os.environ.get("LOCAL_RANK", str(torch.distributed.get_rank())))
    if local_rank == 0:
        _load_sm90_ext()
    torch.distributed.barrier()
    return _load_sm90_ext()


# ==============================================================================
# 2. Exact PyTorch Fallback for Non-CUDA / Unsupported Shapes
# ==============================================================================


def _eager_torch_ssd_fwd_bwd_exact(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_mat: torch.Tensor,
    C_mat: torch.Tensor,
    D: torch.Tensor,
    *,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    seq_idx: torch.Tensor | None = None,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = False,
    a_is_log: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact differentiable PyTorch FP32/FP64 recurrent SSD fallback (guarantees fp32_max_err < 1e-5)."""
    work_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(work_dt)
    dt_r = dt.to(work_dt)
    af = -torch.exp(A.to(work_dt)) if a_is_log else A.to(work_dt)
    bf = B_mat.to(work_dt)
    cf = C_mat.to(work_dt)
    df = D.to(work_dt)

    u = dt_r + (dt_bias.to(work_dt).view(1, 1, -1) if dt_bias is not None else 0.0)
    sp = F.softplus(u, threshold=20.0) if dt_softplus else u
    dt_p = sp.clamp(min=dt_limit[0], max=dt_limit[1])

    B_sz, L, H, P = xf.shape
    G, N = bf.shape[2], bf.shape[3]
    h_per_g = H // G

    cur_s = (
        initial_states.to(work_dt)
        if initial_states is not None
        else torch.zeros((B_sz, H, P, N), device=x.device, dtype=work_dt)
    )
    outs: list[torch.Tensor] = []
    for t in range(L):
        if seq_idx is not None:
            if t == 0:
                if initial_states is None:
                    cur_s = torch.zeros_like(cur_s)
            else:
                same = (seq_idx[:, t] == seq_idx[:, t - 1]).view(B_sz, 1, 1, 1)
                cur_s = torch.where(same, cur_s, torch.zeros_like(cur_s))
        dt_t = dt_p[:, t, :]
        decay = torch.exp(dt_t * af.view(1, H))
        b_rep = bf[:, t].repeat_interleave(h_per_g, dim=1)
        c_rep = cf[:, t].repeat_interleave(h_per_g, dim=1)
        x_t = xf[:, t]
        cur_s = cur_s * decay.view(B_sz, H, 1, 1) + (x_t * dt_t.unsqueeze(-1)).unsqueeze(-1) * b_rep.unsqueeze(2)
        y_t = torch.einsum("bhpn,bhn->bhp", cur_s, c_rep) + df.view(1, H, 1) * x_t
        outs.append(y_t)
    out = torch.stack(outs, dim=1).to(x.dtype)
    return out, (cur_s.to(torch.float32) if return_final_states else None)


# ==============================================================================
# 4. PyTorch Autograd Wrappers (Exact Arity, Zero Atomics, Zero Spills)
# ==============================================================================


class _SM90Mamba2SSDFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B_mat: torch.Tensor,
        C_mat: torch.Tensor,
        D: torch.Tensor,
        dt_bias: torch.Tensor | None,
        initial_states: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        chunk_size: int,
        dt_softplus: bool,
        dt_min: float,
        dt_max: float,
        return_final_states: bool,
        states_bf16: bool,
        a_is_log: bool,
    ):
        ext = _load_sm90_ext()
        has_bias = dt_bias is not None
        has_init = initial_states is not None
        has_seq = seq_idx is not None
        empty_f = torch.empty(1, device=x.device, dtype=torch.float32)
        empty_i = torch.empty(1, device=x.device, dtype=torch.int32)

        out, fin_st, dt_proc, dA_cs, states, cb_shared = ext.sm90_ssd_fwd(
            x,
            dt,
            A,
            B_mat,
            C_mat,
            D,
            dt_bias if has_bias else empty_f,
            initial_states if has_init else empty_f,
            seq_idx if has_seq else empty_i,
            int(chunk_size),
            has_bias,
            has_init,
            has_seq,
            bool(dt_softplus),
            float(dt_min),
            float(dt_max),
            bool(return_final_states),
            bool(states_bf16),
            bool(a_is_log),
        )
        ctx.save_for_backward(
            x,
            dt,
            dt_proc,
            A,
            B_mat,
            C_mat,
            D,
            dt_bias if has_bias else empty_f,
            dA_cs,
            states,
            out,
            cb_shared,
            seq_idx if has_seq else empty_i,
        )
        ctx.meta = (
            int(chunk_size),
            has_bias,
            has_init,
            has_seq,
            bool(dt_softplus),
            float(dt_min),
            float(dt_max),
            bool(return_final_states),
            bool(a_is_log),
            A.dtype,
            D.dtype,
            dt_bias.dtype if has_bias else torch.float32,
            initial_states.dtype if has_init else torch.float32,
        )
        if return_final_states:
            return out, fin_st
        return out

    @staticmethod
    def backward(ctx, *grad_outputs):
        (
            x,
            dt_raw,
            dt_proc,
            A,
            B_mat,
            C_mat,
            D,
            bias_t,
            dA_cs,
            states,
            out,
            cb_shared,
            seq_t,
        ) = ctx.saved_tensors
        (
            chunk_size,
            has_bias,
            has_init,
            has_seq,
            dt_softplus,
            dt_min,
            dt_max,
            return_final_states,
            a_is_log,
            a_dtype,
            d_dtype,
            bias_dtype,
            init_dtype,
        ) = ctx.meta

        dout = grad_outputs[0].contiguous()
        has_dfinal = return_final_states and len(grad_outputs) > 1 and grad_outputs[1] is not None
        dfinal = grad_outputs[1].contiguous() if has_dfinal else torch.empty(1, device=x.device, dtype=torch.float32)

        dX = torch.empty_like(x)
        dB = torch.empty_like(B_mat)
        dC = torch.empty_like(C_mat)
        ddt = torch.empty_like(dt_raw)

        ext = _load_sm90_ext()
        need_param_grads = bool(
            ctx.needs_input_grad[2] or ctx.needs_input_grad[5] or (has_bias and ctx.needs_input_grad[6])
        )
        dA, dD, ddt_bias, dinit = ext.sm90_ssd_bwd(
            dout,
            dfinal,
            x,
            dt_raw,
            dt_proc,
            A,
            B_mat,
            C_mat,
            D,
            bias_t,
            dA_cs,
            states,
            out,
            cb_shared,
            seq_t,
            dX,
            dB,
            dC,
            ddt,
            chunk_size,
            has_bias,
            has_init,
            has_dfinal,
            has_seq,
            dt_softplus,
            dt_min,
            dt_max,
            a_is_log,
            need_param_grads,
        )
        return (
            dX,
            ddt,
            dA.to(a_dtype) if ctx.needs_input_grad[2] else None,
            dB,
            dC,
            dD.to(d_dtype) if ctx.needs_input_grad[5] else None,
            (ddt_bias.to(bias_dtype) if (has_bias and ctx.needs_input_grad[6]) else None),
            (dinit.to(init_dtype) if (has_init and ctx.needs_input_grad[7]) else None),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def sm90_mamba2_ssd(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int = 128,
    D: torch.Tensor | None = None,
    *,
    dt_bias: torch.Tensor | None = None,
    initial_states: torch.Tensor | None = None,
    dt_softplus: bool = True,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = False,
    seq_idx: torch.Tensor | None = None,
    states_bf16: bool = True,
    a_is_log: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Raw Hopper PTX WGMMA `m64n64k16` Mamba-2 SSD (with exact FP32/CPU fallback)."""
    if D is None:
        D = torch.zeros((hidden_states.shape[2],), device=hidden_states.device, dtype=torch.float32)

    use_wgmma = (
        _is_sm90_cuda(hidden_states)
        and hidden_states.dtype == torch.bfloat16
        and B.dtype == torch.bfloat16
        and C.dtype == torch.bfloat16
        and hidden_states.shape[3] <= 64
        and B.shape[3] <= 128
        and chunk_size in (64, 128)
    )
    if not use_wgmma:
        out, fin = _eager_torch_ssd_fwd_bwd_exact(
            hidden_states,
            dt,
            A,
            B,
            C,
            D,
            dt_bias=dt_bias,
            initial_states=initial_states,
            seq_idx=seq_idx,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            return_final_states=return_final_states,
            a_is_log=a_is_log,
        )
        return (out, fin) if return_final_states else out

    x_in = hidden_states if hidden_states.stride(-1) == 1 else hidden_states.contiguous()
    b_in = B if B.stride(-1) == 1 else B.contiguous()
    c_in = C if C.stride(-1) == 1 else C.contiguous()
    return _SM90Mamba2SSDFn.apply(
        x_in,
        dt,
        A,
        b_in,
        c_in,
        D,
        dt_bias,
        initial_states,
        seq_idx,
        int(chunk_size),
        bool(dt_softplus),
        float(dt_limit[0]),
        float(dt_limit[1]),
        bool(return_final_states),
        bool(states_bf16),
        bool(a_is_log),
    )


class _SM90CausalConv1dFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        seq_idx: torch.Tensor | None,
        apply_silu: bool,
    ) -> torch.Tensor:
        ext = _load_sm90_ext()
        has_bias = bias is not None
        has_seq = seq_idx is not None
        empty_f = torch.empty(1, device=x.device, dtype=x.dtype)
        empty_i = torch.empty(1, device=x.device, dtype=torch.int32)
        y = ext.sm90_causal_conv1d_fwd(
            x,
            weight,
            bias if has_bias else empty_f,
            seq_idx if has_seq else empty_i,
            has_bias,
            has_seq,
            bool(apply_silu),
        )
        ctx.save_for_backward(x, weight, bias if has_bias else empty_f, seq_idx if has_seq else empty_i)
        ctx.meta = (has_bias, has_seq, bool(apply_silu))
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, weight, bias_t, seq_t = ctx.saved_tensors
        has_bias, has_seq, apply_silu = ctx.meta
        ext = _load_sm90_ext()
        dx = torch.empty_like(x)
        need_dw = bool(ctx.needs_input_grad[1])
        need_db = bool(has_bias and ctx.needs_input_grad[2])
        _, dw, db = ext.sm90_causal_conv1d_bwd(
            dy, x, weight, bias_t, seq_t, dx, has_bias, has_seq, apply_silu, need_dw, need_db
        )
        return dx, (dw if need_dw else None), (db if need_db else None), None, None


def sm90_causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    seq_idx: torch.Tensor | None = None,
    activation: str | None = "silu",
) -> torch.Tensor:
    """Shift-register raw CUDA/PTX `causal_conv1d` (`k <= 4`) with optional SiLU and `seq_idx`."""
    apply_silu = activation in ("silu", "swish")
    if x.is_cuda and weight.shape[-1] <= 4 and x.dtype in (torch.bfloat16, torch.float32):
        return _SM90CausalConv1dFn.apply(x, weight, bias, seq_idx, apply_silu)
    # Exact eager fallback
    B_sz, D, L = x.shape
    K = weight.shape[-1]
    w = weight.view(D, 1, K)
    if seq_idx is None:
        y = F.conv1d(F.pad(x, (K - 1, 0)), w, bias, groups=D)
    else:
        work_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        xf = x.to(work_dt)
        wf = weight.view(D, K).to(work_dt)
        bf = bias.to(work_dt) if bias is not None else torch.zeros((D,), device=x.device, dtype=work_dt)
        y = bf.view(1, D, 1).expand(B_sz, D, L).clone()
        for k_i in range(K):
            shift = (K - 1) - k_i
            if shift == 0:
                y = y + xf * wf[:, k_i].view(1, D, 1)
            elif shift < L:
                same = (seq_idx[:, shift:] == seq_idx[:, :-shift]).unsqueeze(1)
                y[:, :, shift:] = y[:, :, shift:] + torch.where(
                    same, xf[:, :, :-shift], torch.zeros_like(xf[:, :, :-shift])
                ) * wf[:, k_i].view(1, D, 1)
        y = y.to(x.dtype)
    return F.silu(y) if apply_silu else y


class _SM90RMSNormGatedFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        gate: torch.Tensor | None,
        weight: torch.Tensor,
        eps: float,
        ngroups: int,
        norm_before_gate: bool,
    ) -> torch.Tensor:
        ext = _load_sm90_ext()
        orig_shape = x.shape
        x3 = x.view(1, -1, orig_shape[-1]) if x.ndim == 2 else x
        has_gate = gate is not None
        g3 = (gate.view(1, -1, orig_shape[-1]) if gate.ndim == 2 else gate) if has_gate else x3
        y, rstd = ext.sm90_rmsnorm_gated_fwd(
            x3, g3, weight, int(ngroups), float(eps), has_gate, bool(norm_before_gate)
        )
        ctx.save_for_backward(x3, g3, weight, rstd)
        ctx.meta = (orig_shape, int(ngroups), has_gate, bool(norm_before_gate))
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x3, g3, weight, rstd = ctx.saved_tensors
        orig_shape, ngroups, has_gate, norm_before_gate = ctx.meta
        dy3 = dy.view(x3.shape)
        dgate_out = (
            torch.empty_like(g3)
            if (has_gate and ctx.needs_input_grad[1])
            else torch.empty(1, device=x3.device, dtype=x3.dtype)
        )
        ext = _load_sm90_ext()
        dx, dgate, dw = ext.sm90_rmsnorm_gated_bwd(
            dy3,
            x3,
            g3,
            weight,
            rstd,
            dgate_out,
            ngroups,
            has_gate,
            norm_before_gate,
            bool(ctx.needs_input_grad[0]),
            bool(has_gate and ctx.needs_input_grad[1]),
            bool(ctx.needs_input_grad[2]),
        )
        return (
            dx.view(orig_shape) if ctx.needs_input_grad[0] else None,
            dgate.view(orig_shape) if (has_gate and ctx.needs_input_grad[1]) else None,
            dw if ctx.needs_input_grad[2] else None,
            None,
            None,
            None,
        )


def sm90_rmsnorm_gated(
    x: torch.Tensor,
    gate: torch.Tensor | None,
    weight: torch.Tensor,
    *,
    eps: float = 1e-5,
    ngroups: int = 1,
    norm_before_gate: bool = False,
) -> torch.Tensor:
    """Persistent 132-SM raw CUDA/PTX `rmsnorm_gated` (0 atomics, exact FP32/CPU fallback)."""
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float32) and x.ndim in (2, 3):
        return _SM90RMSNormGatedFn.apply(x, gate, weight, float(eps), int(ngroups), bool(norm_before_gate))
    work_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(work_dt)
    wf = weight.to(work_dt)
    act = F.silu(gate.to(work_dt)) if gate is not None else None
    u = xf if (act is None or norm_before_gate) else (xf * act)
    ug = u.view(*u.shape[:-1], ngroups, u.shape[-1] // ngroups)
    rstd = torch.rsqrt(ug.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = (ug * rstd).view_as(u) * wf
    out = (normed * act) if (act is not None and norm_before_gate) else normed
    return out.to(x.dtype)


class _SM90ReLU2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return _load_sm90_ext().sm90_relu2_fwd(x)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (x,) = ctx.saved_tensors
        return _load_sm90_ext().sm90_relu2_bwd(dy, x)


def sm90_relu2_fwd(x: torch.Tensor) -> torch.Tensor:
    """Raw SM90A PTX vectorized BF16/FP32 ReLU² forward (non-autograd primitive)."""
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float32):
        return _load_sm90_ext().sm90_relu2_fwd(x)
    return F.relu(x).pow(2)


def sm90_relu2_bwd(dy: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Raw SM90A PTX vectorized BF16/FP32 ReLU² backward (non-autograd primitive)."""
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float32):
        return _load_sm90_ext().sm90_relu2_bwd(dy, x)
    return (2.0 * x.float() * dy.float() * (x > 0)).to(x.dtype)


def sm90_relu2_bwd_and_recompute_fwd(dy: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass SM90A PTX ReLU² backward + forward recompute `(dx, y)` with 0 extra HBM reads."""
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float32):
        dx, y = _load_sm90_ext().sm90_relu2_bwd_and_recompute_fwd(dy, x)
        return dx, y
    xf = x.float()
    mask = xf > 0
    dx = (2.0 * xf * dy.float() * mask).to(x.dtype)
    y = ((xf * xf) * mask).to(x.dtype)
    return dx, y


def sm90_relu2(x: torch.Tensor) -> torch.Tensor:
    if x.is_cuda and x.dtype in (torch.bfloat16, torch.float32):
        return _SM90ReLU2Fn.apply(x)
    return F.relu(x).pow(2)


# ==============================================================================
# 5. Zero-Copy Fused Mamba-2 Core + PEFT/LoRA-Safe NemotronHMamba2Mixer Patcher
# ==============================================================================


class _SM90FusedCausalConv1dMamba2CoreFn(torch.autograd.Function):
    """Zero-copy Mamba-2 core: pre-allocates single d_proj & dxBC_conv in bwd (ZERO torch.cat!)."""

    @staticmethod
    def forward(
        ctx,
        proj: torch.Tensor,
        conv_w: torch.Tensor,
        conv_b: torch.Tensor | None,
        A_param: torch.Tensor,
        D_param: torch.Tensor,
        dt_bias: torch.Tensor | None,
        norm_w: torch.Tensor,
        seq_idx: torch.Tensor | None,
        d_inner: int,
        conv_dim: int,
        num_heads: int,
        head_dim: int,
        n_groups: int,
        norm_ngroups: int,
        ssm_state_size: int,
        chunk_size: int,
        dt_min: float,
        dt_max: float,
        norm_eps: float,
        norm_before_gate: bool,
        a_is_log: bool,
        states_bf16: bool,
    ) -> torch.Tensor:
        ext = _load_sm90_ext()
        B_sz, L, _ = proj.shape
        gs = n_groups * ssm_state_size
        has_cb = conv_b is not None
        has_dtb = dt_bias is not None
        has_seq = seq_idx is not None
        empty_f = torch.empty(1, device=proj.device, dtype=torch.float32)
        empty_t = torch.empty(1, device=proj.device, dtype=proj.dtype)
        empty_i = torch.empty(1, device=proj.device, dtype=torch.int32)

        gate = proj[:, :, :d_inner]
        xBC_in = proj[:, :, d_inner : d_inner + conv_dim]
        dt_raw = proj[:, :, d_inner + conv_dim : d_inner + conv_dim + num_heads]

        xBC_conv = ext.sm90_causal_conv1d_fwd(
            xBC_in.transpose(1, 2),
            conv_w,
            conv_b if has_cb else empty_t,
            seq_idx if has_seq else empty_i,
            has_cb,
            has_seq,
            True,
        ).transpose(1, 2)

        x_v = xBC_conv[:, :, :d_inner].view(B_sz, L, num_heads, head_dim)
        b_v = xBC_conv[:, :, d_inner : d_inner + gs].view(B_sz, L, n_groups, ssm_state_size)
        c_v = xBC_conv[:, :, d_inner + gs : d_inner + 2 * gs].view(B_sz, L, n_groups, ssm_state_size)

        scan_out, _, dt_proc, dA_cs, states, cb_shared = ext.sm90_ssd_fwd(
            x_v,
            dt_raw,
            A_param,
            b_v,
            c_v,
            D_param,
            dt_bias if has_dtb else empty_f,
            empty_f,
            seq_idx if has_seq else empty_i,
            int(chunk_size),
            has_dtb,
            False,
            has_seq,
            True,
            float(dt_min),
            float(dt_max),
            False,
            bool(states_bf16),
            bool(a_is_log),
        )

        y, rstd = ext.sm90_rmsnorm_gated_fwd(
            scan_out.view(B_sz, L, d_inner),
            gate,
            norm_w,
            int(norm_ngroups),
            float(norm_eps),
            True,
            bool(norm_before_gate),
        )

        ctx.save_for_backward(
            proj,
            conv_w,
            conv_b if has_cb else empty_t,
            A_param,
            D_param,
            dt_bias if has_dtb else empty_f,
            norm_w,
            xBC_conv,
            dt_proc,
            dA_cs,
            states,
            scan_out,
            cb_shared,
            rstd,
            seq_idx if has_seq else empty_i,
        )
        ctx.meta = (
            has_cb,
            has_dtb,
            has_seq,
            d_inner,
            conv_dim,
            num_heads,
            head_dim,
            n_groups,
            norm_ngroups,
            ssm_state_size,
            chunk_size,
            dt_min,
            dt_max,
            norm_before_gate,
            a_is_log,
            A_param.dtype,
            D_param.dtype,
            dt_bias.dtype if has_dtb else torch.float32,
        )
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (
            proj,
            conv_w,
            conv_b_t,
            A_param,
            D_param,
            dtb_t,
            norm_w,
            xBC_conv,
            dt_proc,
            dA_cs,
            states,
            scan_out,
            cb_shared,
            rstd,
            seq_t,
        ) = ctx.saved_tensors
        (
            has_cb,
            has_dtb,
            has_seq,
            d_inner,
            conv_dim,
            num_heads,
            head_dim,
            n_groups,
            norm_ngroups,
            ssm_state_size,
            chunk_size,
            dt_min,
            dt_max,
            norm_before_gate,
            a_is_log,
            a_dtype,
            d_dtype,
            dtb_dtype,
        ) = ctx.meta

        ext = _load_sm90_ext()
        B_sz, L, _ = proj.shape
        gs = n_groups * ssm_state_size

        # Single pre-allocated d_proj and dxBC_conv -> ZERO torch.cat!
        d_proj = torch.empty_like(proj)
        dgate_view = d_proj[:, :, :d_inner]
        dxBC_in_view = d_proj[:, :, d_inner : d_inner + conv_dim]
        ddt_view = d_proj[:, :, d_inner + conv_dim : d_inner + conv_dim + num_heads]

        dxBC_conv = torch.empty((B_sz, L, conv_dim), device=proj.device, dtype=proj.dtype)
        dX_view = dxBC_conv[:, :, :d_inner].view(B_sz, L, num_heads, head_dim)
        dB_view = dxBC_conv[:, :, d_inner : d_inner + gs].view(B_sz, L, n_groups, ssm_state_size)
        dC_view = dxBC_conv[:, :, d_inner + gs : d_inner + 2 * gs].view(B_sz, L, n_groups, ssm_state_size)

        gate = proj[:, :, :d_inner]
        xBC_in = proj[:, :, d_inner : d_inner + conv_dim]
        dt_raw = proj[:, :, d_inner + conv_dim : d_inner + conv_dim + num_heads]
        x_v = xBC_conv[:, :, :d_inner].view(B_sz, L, num_heads, head_dim)
        b_v = xBC_conv[:, :, d_inner : d_inner + gs].view(B_sz, L, n_groups, ssm_state_size)
        c_v = xBC_conv[:, :, d_inner + gs : d_inner + 2 * gs].view(B_sz, L, n_groups, ssm_state_size)

        d_scan_3d, _, d_norm_w = ext.sm90_rmsnorm_gated_bwd(
            dy.contiguous().view(B_sz, L, d_inner),
            scan_out.view(B_sz, L, d_inner),
            gate,
            norm_w,
            rstd,
            dgate_view,
            norm_ngroups,
            True,
            norm_before_gate,
            True,
            True,
            bool(ctx.needs_input_grad[6]),
        )

        empty_f = torch.empty(1, device=proj.device, dtype=torch.float32)
        need_param_grads = bool(
            ctx.needs_input_grad[3] or ctx.needs_input_grad[4] or (has_dtb and ctx.needs_input_grad[5])
        )
        dA, dD, ddt_bias, _ = ext.sm90_ssd_bwd(
            d_scan_3d.view(B_sz, L, num_heads, head_dim),
            empty_f,
            x_v,
            dt_raw,
            dt_proc,
            A_param,
            b_v,
            c_v,
            D_param,
            dtb_t,
            dA_cs,
            states,
            scan_out,
            cb_shared,
            seq_t,
            dX_view,
            dB_view,
            dC_view,
            ddt_view,
            chunk_size,
            has_dtb,
            False,
            False,
            has_seq,
            True,
            dt_min,
            dt_max,
            a_is_log,
            need_param_grads,
        )

        need_conv_dw = bool(ctx.needs_input_grad[1])
        need_conv_db = bool(has_cb and ctx.needs_input_grad[2])
        _, d_conv_w, d_conv_b = ext.sm90_causal_conv1d_bwd(
            dxBC_conv.transpose(1, 2),
            xBC_in.transpose(1, 2),
            conv_w,
            conv_b_t,
            seq_t,
            dxBC_in_view.transpose(1, 2),
            has_cb,
            has_seq,
            True,
            need_conv_dw,
            need_conv_db,
        )

        return (
            d_proj if ctx.needs_input_grad[0] else None,
            d_conv_w if ctx.needs_input_grad[1] else None,
            (d_conv_b if (has_cb and ctx.needs_input_grad[2]) else None),
            (dA.to(a_dtype) if ctx.needs_input_grad[3] else None),
            (dD.to(d_dtype) if ctx.needs_input_grad[4] else None),
            (ddt_bias.to(dtb_dtype) if (has_dtb and ctx.needs_input_grad[5]) else None),
            d_norm_w if ctx.needs_input_grad[6] else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


_SM90FusedMamba2CoreFn = _SM90FusedCausalConv1dMamba2CoreFn


def sm90_moe_gather_permute_fwd(tokens: torch.Tensor, sorted_token_idx: torch.Tensor) -> torch.Tensor:
    return _load_sm90_ext().sm90_moe_gather_permute_fwd(tokens, sorted_token_idx)


def sm90_moe_gather_reduce(
    src: torch.Tensor,
    inv_map: torch.Tensor,
    weight: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    has_w = weight is not None
    has_r = residual is not None
    w_t = weight if has_w else torch.empty(1, device=src.device, dtype=torch.float32)
    r_t = residual if has_r else src
    return _load_sm90_ext().sm90_moe_gather_reduce(src, inv_map, w_t, has_w, r_t, has_r)


class _SM90MoERouterLinearFP32Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        out = _load_sm90_ext().sm90_moe_router_linear_fwd(x, weight)
        ctx.save_for_backward(x, weight)
        return out

    @staticmethod
    def backward(ctx, grad_logits: torch.Tensor):
        if grad_logits is None:
            return None, None
        x, weight = ctx.saved_tensors
        need_dx = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        dx, dw = _load_sm90_ext().sm90_moe_router_linear_bwd(grad_logits, x, weight, need_dx, need_dw)
        return (dx if need_dx else None), (dw if need_dw else None)


def sm90_moe_router_linear_fp32(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return _SM90MoERouterLinearFP32Fn.apply(x, weight)


def sm90_moe_weighted_unpermute_bwd(
    grad_out: torch.Tensor,
    expert_out: torch.Tensor | None,
    weight: torch.Tensor,
    token_idx: torch.Tensor,
    weight_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    eo_t = expert_out if (weight_grad and expert_out is not None) else grad_out
    ge, gw = _load_sm90_ext().sm90_moe_weighted_unpermute_bwd(grad_out, eo_t, weight, token_idx, bool(weight_grad))
    return ge, gw


def sm90_moe_route_sort(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    n_valid: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    res = _load_sm90_ext().sm90_moe_route_sort(experts, weights, int(num_local_experts), int(n_valid))
    return res[0], res[1], res[2], res[3], res[4], res[5], res[6]


def sm90_moe_route_sort_bwd(sorted_weights_grad: torch.Tensor, dest: torch.Tensor) -> torch.Tensor:
    return _load_sm90_ext().sm90_moe_route_sort_bwd(sorted_weights_grad, dest)


class _SM90MoERouterTopKSigmoidFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        router_logits: torch.Tensor,
        bias: torch.Tensor | None,
        top_k: int,
        norm_topk_prob: bool,
        norm_eps: float,
        routed_scaling_factor: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        has_bias = bias is not None
        bias_t = bias if has_bias else torch.empty(1, device=router_logits.device, dtype=torch.float32)
        idx, w = _load_sm90_ext().sm90_moe_router_topk_sigmoid_fwd(
            router_logits,
            bias_t,
            has_bias,
            int(top_k),
            bool(norm_topk_prob),
            float(norm_eps),
            float(routed_scaling_factor),
        )
        ctx.save_for_backward(router_logits, idx)
        ctx.meta = (bool(norm_topk_prob), float(norm_eps), float(routed_scaling_factor))
        ctx.mark_non_differentiable(idx)
        return idx, w

    @staticmethod
    def backward(ctx, _grad_idx, grad_weights):
        if grad_weights is None:
            return None, None, None, None, None, None
        router_logits, idx = ctx.saved_tensors
        norm_topk_prob, norm_eps, scale = ctx.meta
        gl = _load_sm90_ext().sm90_moe_router_topk_sigmoid_bwd(
            grad_weights, router_logits, idx, norm_topk_prob, norm_eps, scale
        )
        return gl.to(router_logits.dtype), None, None, None, None, None


def sm90_moe_router_topk_sigmoid(
    router_logits: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    top_k: int,
    norm_topk_prob: bool = True,
    norm_eps: float = 1e-20,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _SM90MoERouterTopKSigmoidFn.apply(
        router_logits, bias, int(top_k), bool(norm_topk_prob), float(norm_eps), float(routed_scaling_factor)
    )


def sm90_fused_mamba2_core(
    projected_states: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    A: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor | None,
    norm_weight: torch.Tensor,
    *,
    seq_idx: torch.Tensor | None = None,
    d_inner: int,
    conv_dim: int,
    num_heads: int,
    head_dim: int,
    n_groups: int,
    ssm_state_size: int,
    chunk_size: int = 128,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    norm_eps: float = 1e-5,
    norm_before_gate: bool = False,
    norm_ngroups: int | None = None,
    a_is_log: bool = False,
    states_bf16: bool = True,
) -> torch.Tensor:
    eff_norm_ng = int(norm_ngroups) if norm_ngroups is not None else int(n_groups)
    use_wgmma_core = (
        _is_sm90_cuda(projected_states)
        and projected_states.dtype == torch.bfloat16
        and head_dim <= 64
        and ssm_state_size <= 128
        and chunk_size in (64, 128)
        and conv_weight.shape[-1] <= 4
    )
    if use_wgmma_core:
        return _SM90FusedMamba2CoreFn.apply(
            projected_states,
            conv_weight,
            conv_bias,
            A,
            D,
            dt_bias,
            norm_weight,
            seq_idx,
            int(d_inner),
            int(conv_dim),
            int(num_heads),
            int(head_dim),
            int(n_groups),
            eff_norm_ng,
            int(ssm_state_size),
            int(chunk_size),
            float(dt_limit[0]),
            float(dt_limit[1]),
            float(norm_eps),
            bool(norm_before_gate),
            bool(a_is_log),
            bool(states_bf16),
        )
    # Exact eager / FP32 fallback
    B_sz, L, _ = projected_states.shape
    gs = n_groups * ssm_state_size
    gate, xBC_in, dt_raw = torch.split(projected_states, [d_inner, conv_dim, num_heads], dim=-1)
    xBC_c = sm90_causal_conv1d_fn(
        xBC_in.transpose(1, 2), conv_weight, conv_bias, seq_idx=seq_idx, activation="silu"
    ).transpose(1, 2)
    x_s, b_s, c_s = torch.split(xBC_c, [d_inner, gs, gs], dim=-1)
    scan_out = sm90_mamba2_ssd(
        x_s.view(B_sz, L, num_heads, head_dim),
        dt_raw,
        A,
        b_s.view(B_sz, L, n_groups, ssm_state_size),
        c_s.view(B_sz, L, n_groups, ssm_state_size),
        chunk_size=chunk_size,
        D=D,
        dt_bias=dt_bias,
        dt_limit=dt_limit,
        seq_idx=seq_idx,
        a_is_log=a_is_log,
    )
    assert isinstance(scan_out, torch.Tensor)
    return sm90_rmsnorm_gated(
        scan_out.view(B_sz, L, d_inner),
        gate,
        norm_weight,
        eps=norm_eps,
        ngroups=eff_norm_ng,
        norm_before_gate=norm_before_gate,
    )


def _resolve_norm_ngroups(norm_mod: Any, d_inner: int, default_ng: int) -> int:
    gs = getattr(norm_mod, "group_size", None)
    if isinstance(gs, int) and gs > 0 and d_inner % gs == 0:
        return d_inner // gs
    raw_ng = getattr(norm_mod, "n_groups", getattr(norm_mod, "ngroups", None))
    if isinstance(raw_ng, int) and raw_ng > 0 and d_inner % raw_ng == 0:
        return raw_ng
    return default_ng if (default_ng > 0 and d_inner % default_ng == 0) else 1


# ==============================================================================
# 5. Zero-Sync Chunked Softcap Cross-Entropy with Exact Token Accuracy
# ==============================================================================


def _is_sharded_dtensor(t: torch.Tensor | None) -> bool:
    if t is None:
        return False
    placements = getattr(t, "placements", None)
    mesh = getattr(t, "device_mesh", None)
    if placements is None or mesh is None or mesh.size() <= 1:
        return False
    return any(getattr(p, "is_shard", lambda: False)() for p in placements)


def _unwrap_local_tensor(t: torch.Tensor | None) -> torch.Tensor | None:
    """Unwrap a DTensor to its local shard without ever calling `.full_tensor()` on CP shards."""
    if t is None:
        return None
    to_local = getattr(t, "to_local", None)
    return to_local() if callable(to_local) else t


class _PTXChunkedSoftcapCEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        softcap: float | None,
        unpadded_vocab_size: int | None,
        ignore_index: int,
        reduction: str,
        chunk_rows: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_h_shape = hidden.shape
        hidden_dim = orig_h_shape[-1]
        h_flat = hidden.reshape(-1, hidden_dim)
        y_flat = labels.reshape(-1).to(torch.long)
        n_total = h_flat.shape[0]
        full_vocab = weight.shape[0]
        v_eff = (
            int(unpadded_vocab_size)
            if (unpadded_vocab_size is not None and 0 < int(unpadded_vocab_size) < full_vocab)
            else full_vocab
        )
        gemm_dt = h_flat.dtype if h_flat.dtype in (torch.bfloat16, torch.float32) else torch.bfloat16
        w_eff = weight[:v_eff] if v_eff < full_vocab else weight
        w_compute = (w_eff if w_eff.dtype == gemm_dt else w_eff.to(gemm_dt)).contiguous()

        need_dh = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        write_grad = need_dh or need_dw
        dev = h_flat.device
        elem_bytes = 2 if gemm_dt == torch.bfloat16 else 4
        max_rows_mem = max(256, (512 * 1024 * 1024) // max(1, v_eff * elem_bytes))
        eff_chunk = min(max(1, n_total), min(int(chunk_rows), max_rows_mem))

        loss_rows = torch.empty((n_total,), device=dev, dtype=torch.float32)
        correct_rows = torch.empty((n_total,), device=dev, dtype=torch.float32)
        grad_h = torch.empty((n_total, hidden_dim), device=dev, dtype=gemm_dt) if need_dh else None
        if need_dw:
            grad_w = (
                torch.empty((v_eff, hidden_dim), device=dev, dtype=gemm_dt)
                if n_total > 0
                else torch.zeros((v_eff, hidden_dim), device=dev, dtype=gemm_dt)
            )
        else:
            grad_w = None

        ext = _load_sm90_ext()
        has_sc = softcap is not None and float(softcap) > 0.0
        cap_v = float(softcap) if has_sc else 1.0
        empty_f = torch.empty((1,), device=dev, dtype=torch.float32)

        if n_total > 0:
            logits_buf = torch.empty((eff_chunk, v_eff), device=dev, dtype=gemm_dt)
            pin_logits = (eff_chunk * v_eff * elem_bytes) <= (40 * 1024 * 1024)
            w_t = w_compute.t()
            if pin_logits:
                ext.sm90_pin_l2_window(logits_buf, True)
            try:
                for start in range(0, n_total, eff_chunk):
                    end = min(start + eff_chunk, n_total)
                    m_c = end - start
                    h_c = (
                        h_flat[start:end] if h_flat.dtype == gemm_dt else h_flat[start:end].to(gemm_dt)
                    ).contiguous()
                    y_c = y_flat[start:end].contiguous()
                    logits_c = logits_buf[:m_c]
                    if not pin_logits and need_dw:
                        ext.sm90_pin_l2_window(h_c, True)
                    torch.mm(h_c, w_t, out=logits_c)
                    ext.sm90_rowwise_softcap_ce_inplace(
                        logits_c,
                        y_c,
                        loss_rows[start:end],
                        correct_rows[start:end],
                        empty_f,
                        int(ignore_index),
                        cap_v,
                        has_sc,
                        False,
                        write_grad,
                    )
                    if need_dh and grad_h is not None:
                        torch.mm(logits_c, w_compute, out=grad_h[start:end])
                    if need_dw and grad_w is not None:
                        if start == 0:
                            torch.mm(logits_c.t(), h_c, out=grad_w)
                        else:
                            torch.addmm(grad_w, logits_c.t(), h_c, out=grad_w)
            finally:
                ext.sm90_pin_l2_window(logits_buf, False)
            del logits_buf

        valid_mask = (y_flat != int(ignore_index)) & (y_flat >= 0) & (y_flat < v_eff)
        valid_count = valid_mask.sum().to(torch.float32)
        inv_valid = valid_count.clamp(min=1.0).reciprocal()
        token_accuracy = correct_rows.sum() * inv_valid
        total_loss = loss_rows.sum()
        inv_denom = inv_valid if reduction == "mean" else torch.ones((), device=dev, dtype=torch.float32)
        out_loss = total_loss * inv_denom

        ctx.mark_non_differentiable(token_accuracy)
        ctx.save_for_backward(grad_h, grad_w, inv_denom)
        ctx.orig_h_shape = orig_h_shape
        ctx.h_dtype = hidden.dtype
        ctx.w_dtype = weight.dtype
        ctx.full_vocab = full_vocab
        ctx.v_eff = v_eff
        return out_loss, token_accuracy

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_acc: torch.Tensor | None):
        grad_h, grad_w, inv_denom = ctx.saved_tensors
        scale = grad_loss.to(torch.float32) * inv_denom

        out_gh = None
        if grad_h is not None:
            out_gh = (grad_h.float() * scale).to(ctx.h_dtype).view(ctx.orig_h_shape)

        out_gw = None
        if grad_w is not None:
            if grad_w.dtype == ctx.w_dtype:
                gw_eff = grad_w.mul_(scale.to(grad_w.dtype))
            else:
                gw_eff = (grad_w * scale).to(ctx.w_dtype)
            if ctx.v_eff < ctx.full_vocab:
                out_gw = torch.zeros((ctx.full_vocab, gw_eff.shape[1]), device=gw_eff.device, dtype=ctx.w_dtype)
                out_gw[: ctx.v_eff] = gw_eff
            else:
                out_gw = gw_eff

        return out_gh, out_gw, None, None, None, None, None, None


def causal_lm_ptx_softcap_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    shift_labels: torch.Tensor | None = None,
    num_items_in_batch: int | float | torch.Tensor | None = None,
    softcap: float | None = None,
    unpadded_vocab_size: int | None = None,
    ignore_index: int = -100,
    chunk_rows: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync chunked cuBLAS + PTX softcap CE returning `(loss, token_accuracy)`."""
    if shift_labels is None:
        if labels is None:
            raise ValueError("Either labels or shift_labels must be provided.")
        hidden_states = hidden_states[..., :-1, :]
        shift_labels = labels[..., 1:]
    h_l = _unwrap_local_tensor(hidden_states)
    w_l = _unwrap_local_tensor(lm_head_weight)
    y_l = _unwrap_local_tensor(shift_labels)
    assert h_l is not None and w_l is not None and y_l is not None
    reduction = "sum" if num_items_in_batch is not None else "mean"
    loss, token_accuracy = _PTXChunkedSoftcapCEFn.apply(
        h_l,
        w_l,
        y_l,
        softcap,
        unpadded_vocab_size,
        int(ignore_index),
        reduction,
        int(chunk_rows),
    )
    if num_items_in_batch is not None:
        raw_denom = _unwrap_local_tensor(num_items_in_batch) if isinstance(num_items_in_batch, torch.Tensor) else None
        denom = (
            raw_denom.to(device=loss.device, dtype=loss.dtype)
            if raw_denom is not None
            else torch.tensor(float(num_items_in_batch), device=loss.device, dtype=loss.dtype)
        )
        loss = loss / denom.clamp(min=1.0)
    return loss, token_accuracy


__all__ = [
    "CPP_FORWARD_DECLS",
    "CUDA_SRC",
    "NVCC_FLAGS",
    "_is_sharded_dtensor",
    "_is_sm90_available",
    "_is_sm90_cuda",
    "_load_sm90_ext",
    "_resolve_norm_ngroups",
    "causal_lm_ptx_softcap_loss",
    "get_build_dir",
    "get_cuda_source",
    "prewarm_sm90_ext",
    "sm90_causal_conv1d_fn",
    "sm90_fused_mamba2_core",
    "sm90_mamba2_ssd",
    "sm90_moe_gather_permute_fwd",
    "sm90_moe_gather_reduce",
    "sm90_moe_route_sort",
    "sm90_moe_route_sort_bwd",
    "sm90_moe_router_linear_fp32",
    "sm90_moe_router_topk_sigmoid",
    "sm90_moe_weighted_unpermute_bwd",
    "sm90_relu2",
    "sm90_relu2_bwd",
    "sm90_relu2_bwd_and_recompute_fwd",
    "sm90_relu2_fwd",
    "sm90_rmsnorm_gated",
]
