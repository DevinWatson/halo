"""Hopper (`sm_90a`) raw CUDA C++ and inline PTX kernels for Nemotron-H Mamba-2 SSD,
causal conv1d, gated RMSNorm, MoE routing/permute/relu2, and chunked softcap cross-entropy."""

from __future__ import annotations

import fcntl
import hashlib
import logging
import os
import threading
from typing import Any

import torch
import torch.nn.functional as F

NVCC_FLAGS: tuple[str, ...] = (
    "-gencode=arch=compute_90a,code=sm_90a",
    "-O3",
    "--threads=8",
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
std::vector<torch::Tensor> sm90_ssd_fwd(torch::Tensor x, torch::Tensor dt, torch::Tensor A, torch::Tensor B,
        torch::Tensor C, torch::Tensor D, torch::Tensor dt_bias, torch::Tensor init_states, torch::Tensor seq_idx,
        int64_t chunk_size, bool has_dt_bias, bool has_init, bool has_seq_idx, bool dt_softplus, double dt_min, double
        dt_max, bool return_final_states, bool states_bf16, bool a_is_log);
std::vector<torch::Tensor> sm90_ssd_bwd(torch::Tensor dout, torch::Tensor dfinal_state, torch::Tensor x, torch::Tensor
        dt_raw, torch::Tensor dt_proc, torch::Tensor A, torch::Tensor B, torch::Tensor C, torch::Tensor D,
        torch::Tensor dt_bias, torch::Tensor dA_cs, torch::Tensor states, torch::Tensor out, torch::Tensor cb_shared,
        torch::Tensor seq_idx, torch::Tensor dX_out, torch::Tensor dB_out, torch::Tensor dC_out, torch::Tensor ddt_out,
        int64_t chunk_size, bool has_dt_bias, bool has_init, bool has_dfinal, bool has_seq_idx, bool dt_softplus,
        double dt_min, double dt_max, bool a_is_log, bool need_param_grads);
torch::Tensor sm90_causal_conv1d_fwd(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, torch::Tensor seq_idx,
        torch::Tensor out_mask, bool has_bias, bool has_seq_idx, bool has_mask, bool apply_silu);
std::vector<torch::Tensor> sm90_causal_conv1d_bwd(torch::Tensor dy, torch::Tensor x, torch::Tensor weight,
        torch::Tensor bias, torch::Tensor seq_idx, torch::Tensor out_mask, torch::Tensor dx_out, bool has_bias, bool
        has_seq_idx, bool has_mask, bool apply_silu, bool need_dw, bool need_db);
std::vector<torch::Tensor> sm90_rmsnorm_gated_fwd(torch::Tensor x, torch::Tensor gate, torch::Tensor weight, int64_t
        ngroups, double eps, bool has_gate, bool norm_before_gate);
std::vector<torch::Tensor> sm90_rmsnorm_gated_bwd(torch::Tensor dy, torch::Tensor x, torch::Tensor gate, torch::Tensor
        weight, torch::Tensor rstd, torch::Tensor dgate_out, int64_t ngroups, bool has_gate, bool norm_before_gate,
        bool need_dx, bool need_dgate, bool need_dw);
void sm90_rowwise_softcap_ce_inplace(torch::Tensor logits, torch::Tensor targets, torch::Tensor loss_out, torch::Tensor
        correct_out, torch::Tensor row_scales, int64_t ignore_index, double softcap, bool has_softcap, bool
        has_row_scale, bool write_grad);
std::vector<torch::Tensor> sm90_compact_active_labels(torch::Tensor labels, int64_t ignore_index, int64_t vocab_size);
void sm90_scale_inplace_bf16(torch::Tensor data, torch::Tensor scale);
torch::Tensor sm90_scatter_scale_bf16(torch::Tensor src, torch::Tensor idx, torch::Tensor scale, int64_t n_total);
torch::Tensor sm90_relu2_fwd(torch::Tensor x);
torch::Tensor sm90_relu2_bwd(torch::Tensor dy, torch::Tensor x);
std::vector<torch::Tensor> sm90_relu2_bwd_and_recompute_fwd(torch::Tensor dy, torch::Tensor x);
torch::Tensor sm90_moe_gather_permute_fwd(torch::Tensor tokens, torch::Tensor sorted_token_idx);
torch::Tensor sm90_moe_gather_reduce(torch::Tensor src, torch::Tensor inv_map, torch::Tensor weight, bool has_weight,
        torch::Tensor residual, bool has_residual);
std::vector<torch::Tensor> sm90_moe_weighted_unpermute_bwd(torch::Tensor grad_out, torch::Tensor expert_out,
        torch::Tensor weight, torch::Tensor token_idx, bool weight_grad);
torch::Tensor sm90_moe_router_linear_fwd(torch::Tensor x, torch::Tensor weight);
std::vector<torch::Tensor> sm90_moe_router_linear_bwd(torch::Tensor grad_logits, torch::Tensor x, torch::Tensor weight,
        bool need_dx, bool need_dw);
std::vector<torch::Tensor> sm90_moe_route_sort(torch::Tensor experts, torch::Tensor weights, int64_t num_local_experts,
        int64_t n_valid);
torch::Tensor sm90_moe_route_sort_bwd(torch::Tensor sorted_weights_grad, torch::Tensor dest);
std::vector<torch::Tensor> sm90_moe_router_topk_sigmoid_fwd(torch::Tensor router_logits, torch::Tensor bias, bool
        has_bias, int64_t top_k, bool norm_topk_prob, double norm_eps, double routed_scaling_factor);
torch::Tensor sm90_moe_router_topk_sigmoid_bwd(torch::Tensor grad_weights, torch::Tensor router_logits, torch::Tensor
        topk_indices, bool norm_topk_prob, double norm_eps, double routed_scaling_factor);
void sm90_adamw_bf16_multi_step(std::vector<torch::Tensor> p_list, std::vector<torch::Tensor> g_list,
        std::vector<torch::Tensor> ea_list, std::vector<torch::Tensor> easq_list, torch::Tensor seeds, torch::Tensor
        hparams, torch::Tensor grad_scale, bool has_grad_scale, torch::Tensor skip, bool has_skip);
torch::Tensor sm90_grad_norm_sq(std::vector<torch::Tensor> shards);
std::vector<torch::Tensor> sm90_rmsnorm_bf16_fwd(torch::Tensor x, torch::Tensor w, double eps);
std::vector<torch::Tensor> sm90_rmsnorm_bf16_bwd(torch::Tensor dy, torch::Tensor x, torch::Tensor w, torch::Tensor
        rstd);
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
    __device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
        uint4 v;
        asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(
                p));
        return v;
    }
    __device__ __forceinline__ void st_cs_u2(void* p, uint2 v) {
        asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(p), "r"(v.x), "r"(v.y) : "memory");
    }
    __device__ __forceinline__ void st_cs_u4(void* p, uint4 v) {
        asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) :
                "memory");
    }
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
    __device__ __forceinline__ float ptx_rsqrt_approx(float x) {
        float y;
        asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    }
    __device__ __forceinline__ float exact_sigmoid(float x) {
        return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
    }
    __device__ __forceinline__ float ptx_sigmoid_approx(float x) {
        float xc = fminf(fmaxf(x, -80.0f), 80.0f);
        return ptx_rcp_approx(1.0f + ptx_ex2_approx(-xc * kLog2E));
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
        desc |= (1ULL << 16);
        desc |= (64ULL << 32);
        desc |= (1ULL << 62);
        return desc;
    }
    __device__ __forceinline__ void cp_async_cg_16B_zfill( void* smem_ptr, const void* gmem_ptr, int src_bytes ) {
        uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
        asm volatile( "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(gmem_ptr),
                "r"(src_bytes) : "memory" );
    }
    __device__ __forceinline__ void cp_async_commit_group() {
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    template <int N> __device__ __forceinline__ void cp_async_wait_group() {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
    }
    __device__ __forceinline__ void wgmma_fence() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
    }
    __device__ __forceinline__ void fence_proxy_async_shared_cta() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
    }
    __device__ __forceinline__ void wgmma_commit_group() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
    }
    template <int N> __device__ __forceinline__ void wgmma_wait_group() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
#endif
    }
    template <int TRANS_A, int TRANS_B> __device__ __forceinline__ void wgmma_m64n64k16_ss_bf16( float d[32], uint64_t
            desc_a, uint64_t desc_b, int scale_d ) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
        asm volatile( "{\n" "  .reg .pred p;\n" "  setp.ne.b32 p, %34, 0;\n"
                "  wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16\n"
                "  {%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,\n" "   %8,  %9,  %10, %11, %12, %13, %14, %15,\n"
                "   %16, %17, %18, %19, %20, %21, %22, %23,\n" "   %24, %25, %26, %27, %28, %29, %30, %31},\n"
                "  %32, %33, p, 1, 1, %35, %36;\n" "}\n" : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]), "+f"(
                d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]), "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
                "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
                "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
                "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(desc_a), "l"(desc_b), "r"(scale_d), "n"(
                TRANS_A), "n"(TRANS_B) : "memory" );
#else
        (void)desc_a;
        (void)desc_b;
        if (scale_d == 0) {
#pragma unroll
            for (int i = 0; i < 32; ++i) d[i] = 0.0f;
        }
#endif
    }
    template <int TRANS_A, int TRANS_B> __device__ __forceinline__ void wgmma_64x64x64_ss_bf16( float d[32], const
            __nv_bfloat16* sA, const __nv_bfloat16* sB, int scale_d_first ) {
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
template <int TRANS_A, int TRANS_B> __device__ __forceinline__ void wgmma_64x128x64_ss_bf16( float d0[32], float
        d1[32], const __nv_bfloat16* sA, const __nv_bfloat16* sB_lo, const __nv_bfloat16* sB_hi, int scale_d_first ) {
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
__device__ __forceinline__ void load_tile_64x64_bf16_async( __nv_bfloat16* s_dst, const __nv_bfloat16* g_base, int64_t
        row_stride, int64_t max_rows, int64_t max_cols, int64_t row_off, int64_t col_off, int tid ) {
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
        cp_async_cg_16B_zfill( &s_dst[r * 64 + sw_c], g_base + gr * row_stride + gc, 16 );
    }
    else {
        __nv_bfloat16* dst = &s_dst[r * 64 + sw_c];
        if (gr >= 0 && gr < max_rows && gc < max_cols) {
#pragma unroll
for (int e = 0; e < 8; ++e) {
    dst[e] = (gc + e < max_cols) ? g_base[gr * row_stride + gc + e] : __float2bfloat16(0.0f);
}
}
else {
*reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
}
}
}
}
__device__ __forceinline__ void load_tile_64x64_bf16_scaled( __nv_bfloat16* s_dst, const __nv_bfloat16* g_base, int64_t
        row_stride, int64_t max_rows, int64_t max_cols, int64_t row_off, int64_t col_off, const float* s_row_scale, int
        tid ) {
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
}
else if (gr >= 0 && gr < max_rows && gc < max_cols && sc != 0.0f) {
__nv_bfloat16 tmp[8];
#pragma unroll
for (int e = 0; e < 8; ++e) {
    float val = (gc + e < max_cols) ? __bfloat162float(g_base[gr * row_stride + gc + e]) * sc : 0.0f;
    tmp[e] = __float2bfloat16(val);
}
v_out = *reinterpret_cast<const uint4*>(tmp);
}
else {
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
template <typename T_DT, typename T_A, typename T_BIAS> __global__ __launch_bounds__(128, 4) void
        sm90_ssd_f1_dt_cumsum_kernel( const T_DT* __restrict__ dt_raw, const T_BIAS* __restrict__ dt_bias, const T_A*
        __restrict__ A_in, float* __restrict__ dt_proc, float* __restrict__ dA_cs, int64_t stride_dt_b, int64_t
        stride_dt_l, int64_t stride_dt_h, int64_t B_sz, int64_t L, int64_t H, int64_t n_chunks, int Q, float dt_min,
        float dt_max, bool has_bias, bool dt_softplus, bool a_is_log ) {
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
__global__ __launch_bounds__(128, 2) void sm90_ssd_f2_chunk_state_n128_wgmma_kernel( const __nv_bfloat16* __restrict__
        X, const __nv_bfloat16* __restrict__ B_mat, const float* __restrict__ dt_proc, const float* __restrict__ dA_cs,
        const int32_t* __restrict__ seq_idx, __nv_bfloat16* __restrict__ states, int64_t sx_b, int64_t sx_l, int64_t
        sx_h, int64_t sb_b, int64_t sb_l, int64_t sb_g, int64_t B_sz, int64_t L, int64_t H, int64_t G, int64_t P,
        int64_t n_chunks, int Q, bool has_seq_idx ) {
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
    }
    else {
        s_scale[tid] = 0.0f;
    }
}
else {
    s_scale[tid] = 0.0f;
}
__syncthreads();
float acc0[32], acc1[32];
#pragma unroll
for (int i = 0; i < 32; ++i) {
    acc0[i] = 0.0f;
    acc1[i] = 0.0f;
}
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
}
else if (act0) {
    load_tile_64x64_bf16_async(sB0_lo, b_base, sb_l, L, 128, t_base, 0, tid);
    load_tile_64x64_bf16_async(sB0_hi, b_base, sb_l, L, 128, t_base, 64, tid);
    cp_async_commit_group();
    load_tile_64x64_bf16_scaled(sA, x_base, sx_l, L, P, t_base, 0, s_scale, tid);
    cp_async_wait_group<0>();
    wgmma_64x128x64_ss_bf16<1, 1>(acc0, acc1, sA, sB0_lo, sB0_hi, 0);
}
else if (act1) {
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
        *reinterpret_cast<uint32_t*>(&st_base[static_cast<int64_t>(r0) * 128 + c0]) = pack_bf16x2(acc0[nt * 4 + 0],
                acc0[nt * 4 + 1]);
        *reinterpret_cast<uint32_t*>(&st_base[static_cast<int64_t>(r0) * 128 + 64 + c0]) = pack_bf16x2(acc1[nt * 4 +
                0], acc1[nt * 4 + 1]);
    }
    if (r1 < P) {
        *reinterpret_cast<uint32_t*>(&st_base[static_cast<int64_t>(r1) * 128 + c0]) = pack_bf16x2(acc0[nt * 4 + 2],
                acc0[nt * 4 + 3]);
        *reinterpret_cast<uint32_t*>(&st_base[static_cast<int64_t>(r1) * 128 + 64 + c0]) = pack_bf16x2(acc1[nt * 4 +
                2], acc1[nt * 4 + 3]);
    }
}
}
__global__ __launch_bounds__(128, 4) void sm90_ssd_f3_state_passing_fwd_bf16_vec8_kernel( __nv_bfloat16* __restrict__
        states, const float* __restrict__ dA_cs, const float* __restrict__ init_states, float* __restrict__
        final_states, const int32_t* __restrict__ seq_idx, int64_t B_sz, int64_t L, int64_t H, int64_t PN, int64_t
        n_chunks, int Q, bool has_init, bool return_final, bool has_seq_idx ) {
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
    r0 = ip[0];
    r1 = ip[1];
    r2 = ip[2];
    r3 = ip[3];
    r4 = ip[4];
    r5 = ip[5];
    r6 = ip[6];
    r7 = ip[7];
}
const float* dA_bh = dA_cs + bh * n_chunks * Q;
for (int64_t c = 0; c < n_chunks; ++c) {
    int64_t t_start = c * Q;
    int64_t t_end = min(L - 1, t_start + Q - 1);
    int last_k = static_cast<int>(t_end - t_start);
    bool carry_in = (c == 0) ? has_init : ((!has_seq_idx) || (seq_idx[b * L + t_start] == seq_idx[b * L + t_start -
            1]));
    float p0 = carry_in ? r0 : 0.0f, p1 = carry_in ? r1 : 0.0f;
    float p2 = carry_in ? r2 : 0.0f, p3 = carry_in ? r3 : 0.0f;
    float p4 = carry_in ? r4 : 0.0f, p5 = carry_in ? r5 : 0.0f;
    float p6 = carry_in ? r6 : 0.0f, p7 = carry_in ? r7 : 0.0f;
    uint4* st_ptr = reinterpret_cast<uint4*>(states + ((b * n_chunks + c) * H + h) * PN) + idx8;
    union {
        uint4 u4;
        __nv_bfloat162 b2[4];
    }
    cs_v, pv;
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
    r0 = p0 * decay + c0.x;
    r1 = p1 * decay + c0.y;
    r2 = p2 * decay + c1.x;
    r3 = p3 * decay + c1.y;
    r4 = p4 * decay + c2.x;
    r5 = p5 * decay + c2.y;
    r6 = p6 * decay + c3.x;
    r7 = p7 * decay + c3.y;
}
if (return_final) {
    float* fp = final_states + bh * PN + base_el;
    fp[0] = r0;
    fp[1] = r1;
    fp[2] = r2;
    fp[3] = r3;
    fp[4] = r4;
    fp[5] = r5;
    fp[6] = r6;
    fp[7] = r7;
}
}
__global__ __launch_bounds__(128, 2) void sm90_ssd_f35_group_cb_wgmma_kernel( const __nv_bfloat16* __restrict__ C_mat,
        const __nv_bfloat16* __restrict__ B_mat, __nv_bfloat16* __restrict__ cb_shared, int64_t sc_b, int64_t sc_l,
        int64_t sc_g, int64_t sb_b, int64_t sb_l, int64_t sb_g, int64_t B_sz, int64_t L, int64_t G, int64_t N, int64_t
        n_chunks, int Q ) {
extern __shared__ __align__(1024) uint8_t smem_raw[];
__nv_bfloat16* sC0 = reinterpret_cast<__nv_bfloat16*>(smem_raw);
__nv_bfloat16* sB0 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 8192);
__nv_bfloat16* sC1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 16384);
__nv_bfloat16* sB1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + 24576);
int tid = threadIdx.x;
int64_t bg = static_cast<int64_t>(blockIdx.x);
int64_t c = static_cast<int64_t>(blockIdx.y);
int tri_id = static_cast<int>(blockIdx.z);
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
        load_tile_64x64_bf16_async(nxt_sC, c_base, sc_l, L, N, t_base + m_blk * 64, static_cast<int64_t>(nt + 1) * 64,
                tid);
        load_tile_64x64_bf16_async(nxt_sB, b_base, sb_l, L, N, t_base + k_blk * 64, static_cast<int64_t>(nt + 1) * 64,
                tid);
        cp_async_commit_group();
        cp_async_wait_group<1>();
    }
    else {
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
template <typename T_ST, typename T_D> __global__ __launch_bounds__(128, 2) void sm90_ssd_f4_chunk_scan_wgmma_kernel(
        const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ cb_shared, const __nv_bfloat16*
        __restrict__ C_mat, const float* __restrict__ dt_proc, const float* __restrict__ dA_cs, const T_ST*
        __restrict__ states, const T_D* __restrict__ D_in, const int32_t* __restrict__ seq_idx, __nv_bfloat16*
        __restrict__ out, int64_t sx_b, int64_t sx_l, int64_t sx_h, int64_t sc_b, int64_t sc_l, int64_t sc_g, int64_t
        B_sz, int64_t L, int64_t H, int64_t G, int64_t P, int64_t N, int64_t n_chunks, int Q, bool has_init, bool
        has_seq_idx ) {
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
}
else {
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
float acc[32];
#pragma unroll
for (int i = 0; i < 32; ++i) acc[i] = 0.0f;
bool chunk_has_prev = (c == 0) ? has_init : ((!has_seq_idx) || (seq_idx[b * L + t_base] == seq_idx[b * L + t_base -
        1]));
int32_t seq0 = s_seq[0];
float sc_m0 = (chunk_has_prev && m0 < Q && ((!has_seq_idx) || (s_seq[m0] == seq0))) ? ptx_ex2_approx(fminf(s_dA[m0],
        0.0f)) : 0.0f;
float sc_m1 = (chunk_has_prev && m1 < Q && ((!has_seq_idx) || (s_seq[m1] == seq0))) ? ptx_ex2_approx(fminf(s_dA[m1],
        0.0f)) : 0.0f;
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
                load_tile_64x64_bf16_async(nxt_sC, c_base, sc_l, L, N, t_base + m_blk * 64, static_cast<int64_t>(nt +
                        1) * 64, tid);
                load_tile_64x64_bf16_async(nxt_sSt, st_base, N, P, N, static_cast<int64_t>(p_blk) * 64,
                        static_cast<int64_t>(nt + 1) * 64, tid);
                cp_async_commit_group();
                cp_async_wait_group<1>();
            }
            else {
                cp_async_wait_group<0>();
            }
            wgmma_64x64x64_ss_bf16<0, 0>(acc, cur_sC, cur_sSt, (nt == 0) ? 0 : 1);
        }
    }
    else {
        for (int nt = 0; nt < n_tiles; ++nt) {
            __nv_bfloat16* cur_sC = (nt & 1) ? sA1 : sA0;
            __nv_bfloat16* cur_sSt = (nt & 1) ? sB1 : sB0;
            load_tile_64x64_bf16_async(cur_sC, c_base, sc_l, L, N, t_base + m_blk * 64, static_cast<int64_t>(nt) * 64,
                    tid);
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
    dst[e] = (gp < P && gn + e < N) ? __float2bfloat16(load_bf16_or_f32(st_base, gp * N + gn + e)) : __float2bfloat16(
            0.0f);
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
const __nv_bfloat16* x_base = X + b * sx_b + h * sx_h;
const __nv_bfloat16* cb_base = cb_shared + (((b * n_chunks + c) * G + g) * Q) * Q;
load_tile_64x64_bf16_async(sB0, x_base, sx_l, L, P, t_base, static_cast<int64_t>(p_blk) * 64, tid);
cp_async_commit_group();
for (int kb = 0; kb <= m_blk; ++kb) {
__nv_bfloat16* cur_sL = (kb & 1) ? sA1 : sA0;
__nv_bfloat16* cur_sX = (kb & 1) ? sB1 : sB0;
if (kb + 1 <= m_blk) {
    __nv_bfloat16* nxt_sX = ((kb + 1) & 1) ? sB1 : sB0;
    load_tile_64x64_bf16_async(nxt_sX, x_base, sx_l, L, P, t_base + (kb + 1) * 64, static_cast<int64_t>(p_blk) * 64,
            tid);
    cp_async_commit_group();
}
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
    union {
        uint4 u4;
        __nv_bfloat16 b[8];
    }
    cb_v;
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
    }
    else {
        tmp[e] = __float2bfloat16(0.0f);
    }
}
*reinterpret_cast<uint4*>(&cur_sL[r * 64 + sw_c]) = *reinterpret_cast<const uint4*>(tmp);
}
if (kb + 1 <= m_blk) cp_async_wait_group<1>();
else cp_async_wait_group<0>();
wgmma_64x64x64_ss_bf16<0, 1>(acc, cur_sL, cur_sX, 1);
}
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
        float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&last_sX[lm0 * 64 + swizzle_128b_col(
                lm0, lp0)]));
        *reinterpret_cast<uint32_t*>(&out_base[t0 * H * P + p0]) = pack_bf16x2(acc[nt * 4 + 0] + d_val * x01.x, acc[nt
                * 4 + 1] + d_val * x01.y);
    }
    if (m1 < Q && t1 < L && p0 < P) {
        float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&last_sX[lm1 * 64 + swizzle_128b_col(
                lm1, lp0)]));
        *reinterpret_cast<uint32_t*>(&out_base[t1 * H * P + p0]) = pack_bf16x2(acc[nt * 4 + 2] + d_val * x23.x, acc[nt
                * 4 + 3] + d_val * x23.y);
    }
}
}
else {
#pragma unroll
for (int nt = 0; nt < 8; ++nt) {
    int lp0 = nt * 8 + col_pair * 2;
    int p0 = p_blk * 64 + lp0;
    if (m0 < Q && t0 < L && p0 < P) {
        float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&last_sX[lm0 * 64 + swizzle_128b_col(
                lm0, lp0)]));
        out_base[t0 * H * P + p0] = __float2bfloat16(acc[nt * 4 + 0] + d_val * x01.x);
        if (p0 + 1 < P) out_base[t0 * H * P + p0 + 1] = __float2bfloat16(acc[nt * 4 + 1] + d_val * x01.y);
    }
    if (m1 < Q && t1 < L && p0 < P) {
        float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&last_sX[lm1 * 64 + swizzle_128b_col(
                lm1, lp0)]));
        out_base[t1 * H * P + p0] = __float2bfloat16(acc[nt * 4 + 2] + d_val * x23.x);
        if (p0 + 1 < P) out_base[t1 * H * P + p0 + 1] = __float2bfloat16(acc[nt * 4 + 3] + d_val * x23.y);
    }
}
}
}
__global__ __launch_bounds__(128, 2) void sm90_ssd_b1_dprev_n128_wgmma_kernel( const __nv_bfloat16* __restrict__ dO,
        const __nv_bfloat16* __restrict__ C_mat, const float* __restrict__ dA_cs, const int32_t* __restrict__ seq_idx,
        __nv_bfloat16* __restrict__ dprev_local, int64_t sdo_b, int64_t sdo_l, int64_t sdo_h, int64_t sc_b, int64_t
        sc_l, int64_t sc_g, int64_t B_sz, int64_t L, int64_t H, int64_t G, int64_t P, int64_t n_chunks, int Q, bool
        has_seq_idx ) {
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
}
else {
s_scale[tid] = 0.0f;
}
__syncthreads();
float acc0[32], acc1[32];
#pragma unroll
for (int i = 0; i < 32; ++i) {
    acc0[i] = 0.0f;
    acc1[i] = 0.0f;
}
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
}
else if (act0) {
    load_tile_64x64_bf16_async(sB0_lo, c_base, sc_l, L, 128, t_base, 0, tid);
    load_tile_64x64_bf16_async(sB0_hi, c_base, sc_l, L, 128, t_base, 64, tid);
    cp_async_commit_group();
    load_tile_64x64_bf16_scaled(sA, do_base, sdo_l, L, P, t_base, 0, s_scale, tid);
    cp_async_wait_group<0>();
    wgmma_64x128x64_ss_bf16<1, 1>(acc0, acc1, sA, sB0_lo, sB0_hi, 0);
}
else if (act1) {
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
        *reinterpret_cast<uint32_t*>(&dst_base[static_cast<int64_t>(r0) * 128 + c0]) = pack_bf16x2(acc0[nt * 4 + 0],
                acc0[nt * 4 + 1]);
        *reinterpret_cast<uint32_t*>(&dst_base[static_cast<int64_t>(r0) * 128 + 64 + c0]) = pack_bf16x2(acc1[nt * 4 +
                0], acc1[nt * 4 + 1]);
    }
    if (r1 < P) {
        *reinterpret_cast<uint32_t*>(&dst_base[static_cast<int64_t>(r1) * 128 + c0]) = pack_bf16x2(acc0[nt * 4 + 2],
                acc0[nt * 4 + 3]);
        *reinterpret_cast<uint32_t*>(&dst_base[static_cast<int64_t>(r1) * 128 + 64 + c0]) = pack_bf16x2(acc1[nt * 4 +
                2], acc1[nt * 4 + 3]);
    }
}
}
__global__ __launch_bounds__(128, 4) void sm90_ssd_b2_state_passing_bwd_bf16_vec8_kernel( __nv_bfloat16* __restrict__
        dstates, const __nv_bfloat16* __restrict__ states, const float* __restrict__ dA_cs, const float* __restrict__
        dfinal_state, float* __restrict__ dinit_state, float* __restrict__ ddA_last_part, const int32_t* __restrict__
        seq_idx, int64_t B_sz, int64_t L, int64_t H, int64_t PN, int64_t n_chunks, int64_t num_pn_blks, int Q, bool
        has_dfinal, bool has_init, bool has_seq_idx ) {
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
    d0 = fp[0];
    d1 = fp[1];
    d2 = fp[2];
    d3 = fp[3];
    d4 = fp[4];
    d5 = fp[5];
    d6 = fp[6];
    d7 = fp[7];
}
const float* dA_bh = dA_cs + bh * n_chunks * Q;
__shared__ float s_red[4];
int wid = tid >> 5, lid = tid & 31;
for (int64_t c = n_chunks - 1; c >= 0; --c) {
    int64_t t_start = c * Q;
    int64_t t_end = min(L - 1, t_start + Q - 1);
    int last_k = static_cast<int>(t_end - t_start);
    bool span_same = (!has_seq_idx) || (seq_idx[b * L + t_end] == seq_idx[b * L + t_start]);
    bool carry_in = (c == 0) ? has_init : ((!has_seq_idx) || (seq_idx[b * L + t_start] == seq_idx[b * L + t_start -
            1]));
    float decay = span_same ? ptx_ex2_approx(fminf(dA_bh[c * Q + last_k], 0.0f)) : 0.0f;
    float contrib = 0.0f;
    if (in_bounds) {
        int64_t off_el = ((b * n_chunks + c) * H + h) * PN;
        uint4* dst_ptr = reinterpret_cast<uint4*>(dstates + off_el) + idx8;
        const uint4* st_ptr = reinterpret_cast<const uint4*>(states + off_el) + idx8;
        union {
            uint4 u4;
            __nv_bfloat162 b2[4];
        }
        dp_v, ps_v, out_v;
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
        contrib = (d0 * s0.x + d1 * s0.y + d2 * s1.x + d3 * s1.y + d4 * s2.x + d5 * s2.y + d6 * s3.x + d7 * s3.y) *
                decay;
        float e0 = l0.x + d0 * decay, e1 = l0.y + d1 * decay;
        float e2 = l1.x + d2 * decay, e3 = l1.y + d3 * decay;
        float e4 = l2.x + d4 * decay, e5 = l2.y + d5 * decay;
        float e6 = l3.x + d6 * decay, e7 = l3.y + d7 * decay;
        if (c == 0 && has_init) {
            float* ip = dinit_state + bh * PN + base_el;
            ip[0] = e0;
            ip[1] = e1;
            ip[2] = e2;
            ip[3] = e3;
            ip[4] = e4;
            ip[5] = e5;
            ip[6] = e6;
            ip[7] = e7;
        }
        d0 = carry_in ? e0 : 0.0f;
        d1 = carry_in ? e1 : 0.0f;
        d2 = carry_in ? e2 : 0.0f;
        d3 = carry_in ? e3 : 0.0f;
        d4 = carry_in ? e4 : 0.0f;
        d5 = carry_in ? e5 : 0.0f;
        d6 = carry_in ? e6 : 0.0f;
        d7 = carry_in ? e7 : 0.0f;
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
template <typename T_ST, typename T_D> __global__ __launch_bounds__(128, 2) void sm90_ssd_b3_dx_ddt_wgmma_kernel( const
        __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ B_mat, const __nv_bfloat16* __restrict__
        C_mat, const __nv_bfloat16* __restrict__ cb_shared, const float* __restrict__ dt_proc, const float*
        __restrict__ dA_cs, const T_D* __restrict__ D_in, const __nv_bfloat16* __restrict__ dO, const T_ST*
        __restrict__ states, const T_ST* __restrict__ dstates, const int32_t* __restrict__ seq_idx, __nv_bfloat16*
        __restrict__ dX, float* __restrict__ ddt_x, float* __restrict__ ddA_cs, float* __restrict__ dD_part, float*
        __restrict__ ddA_cs_last_part, int64_t sx_b, int64_t sx_l, int64_t sx_h, int64_t sb_b, int64_t sb_l, int64_t
        sb_g, int64_t sc_b, int64_t sc_l, int64_t sc_g, int64_t sdo_b, int64_t sdo_l, int64_t sdo_h, int64_t sdx_b,
        int64_t sdx_l, int64_t sdx_h, int64_t B_sz, int64_t L, int64_t H, int64_t G, int64_t P, int64_t N, int64_t
        n_chunks, int Q, int num_k_blks, bool has_init, bool has_dfinal, bool has_seq_idx ) {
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
}
else {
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
float ddA_st0 = 0.0f, ddA_st1 = 0.0f;
{
    bool chunk_has_prev = (c == 0) ? has_init : ((!has_seq_idx) || (seq_idx[b * L + t_base] == seq_idx[b * L + t_base -
            1]));
    int32_t seq0 = s_seq[0];
    float sc_st0 = (chunk_has_prev && k0 < Q && t0 < L && ((!has_seq_idx) || (s_seq[k0] == seq0))) ? ptx_ex2_approx(
            fminf(s_dA[k0], 0.0f)) : 0.0f;
    float sc_st1 = (chunk_has_prev && k1 < Q && t1 < L && ((!has_seq_idx) || (s_seq[k1] == seq0))) ? ptx_ex2_approx(
            fminf(s_dA[k1], 0.0f)) : 0.0f;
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
            load_tile_64x64_bf16_async(nxt_sC, c_base, sc_l, L, N, t_base + k_blk * 64, static_cast<int64_t>(nt + 1) *
                    64, tid);
            load_tile_64x64_bf16_async(nxt_sSt, st_base, N, P, N, 0, static_cast<int64_t>(nt + 1) * 64, tid);
            cp_async_commit_group();
            cp_async_wait_group<1>();
        }
        else {
            cp_async_wait_group<0>();
        }
        wgmma_64x64x64_ss_bf16<0, 0>(yoff_acc, cur_sC, cur_sSt, (nt == 0) ? 0 : 1);
    }
}
else {
    for (int nt = 0; nt < n_tiles; ++nt) {
        __nv_bfloat16* cur_sC = (nt & 1) ? sA1 : sA0;
        __nv_bfloat16* cur_sSt = (nt & 1) ? sB1 : sB0;
        load_tile_64x64_bf16_async(cur_sC, c_base, sc_l, L, N, t_base + k_blk * 64, static_cast<int64_t>(nt) * 64,
                tid);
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
    dst[e] = (gp < P && gn + e < N) ? __float2bfloat16(load_bf16_or_f32(st_base, gp * N + gn + e)) : __float2bfloat16(
            0.0f);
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
float dx_acc[32];
#pragma unroll
for (int i = 0; i < 32; ++i) dx_acc[i] = 0.0f;
float dA_last = s_dA[last_k];
int32_t seq_last = s_seq[last_k];
bool chunk_has_next = (c + 1 == n_chunks) ? has_dfinal : ((t_base + Q < L) && ((!has_seq_idx) || (seq_idx[b * L +
        t_base + Q] == seq_last)));
float sc_k0 = (chunk_has_next && k0 < Q && t0 < L && ((!has_seq_idx) || (s_seq[k0] == seq_last))) ? ptx_ex2_approx(
        fminf(dA_last - s_dA[k0], 0.0f)) : 0.0f;
float sc_k1 = (chunk_has_next && k1 < Q && t1 < L && ((!has_seq_idx) || (s_seq[k1] == seq_last))) ? ptx_ex2_approx(
        fminf(dA_last - s_dA[k1], 0.0f)) : 0.0f;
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
                load_tile_64x64_bf16_async(nxt_sB, b_base, sb_l, L, N, t_base + k_blk * 64, static_cast<int64_t>(nt +
                        1) * 64, tid);
                load_tile_64x64_bf16_async(nxt_sdSt, dst_base, N, P, N, 0, static_cast<int64_t>(nt + 1) * 64, tid);
                cp_async_commit_group();
                cp_async_wait_group<1>();
            }
            else {
                cp_async_wait_group<0>();
            }
            wgmma_64x64x64_ss_bf16<0, 0>(dx_acc, cur_sB, cur_sdSt, (nt == 0) ? 0 : 1);
        }
    }
    else {
        for (int nt = 0; nt < n_tiles; ++nt) {
            __nv_bfloat16* cur_sB = (nt & 1) ? sA1 : sA0;
            __nv_bfloat16* cur_sdSt = (nt & 1) ? sB1 : sB0;
            load_tile_64x64_bf16_async(cur_sB, b_base, sb_l, L, N, t_base + k_blk * 64, static_cast<int64_t>(nt) * 64,
                    tid);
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
    dst[e] = (gp < P && gn + e < N) ? __float2bfloat16(load_bf16_or_f32(dst_base, gp * N + gn + e)) :
            __float2bfloat16(0.0f);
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
float e0_dt = (k0 < last_k) ? (e_k0 * dt_k0) : 0.0f;
float e1_dt = (k1 < last_k) ? (e_k1 * dt_k1) : 0.0f;
float e_sum_local = (col_pair == 0) ? (e0_dt + e1_dt) : 0.0f;
const __nv_bfloat16* cb_base = cb_shared + (((b * n_chunks + c) * G + g) * Q) * Q;
for (int mb = k_blk; mb < num_k_blks; ++mb) {
load_tile_64x64_bf16_async(sA1, cb_base, Q, Q, Q, mb * 64, k_blk * 64, tid);
load_tile_64x64_bf16_async(sB0, do_base, sdo_l, L, P, t_base + mb * 64, 0, tid);
cp_async_commit_group();
cp_async_wait_group<0>();
__syncthreads();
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
    }
    else {
        tmp[e] = __float2bfloat16(0.0f);
    }
}
*reinterpret_cast<uint4*>(&sA0[r * 64 + sw_c]) = *reinterpret_cast<const uint4*>(tmp);
}
wgmma_64x64x64_ss_bf16<0, 1>(dx_acc, sA0, sB0, 1);
}
float d_val = load_bf16_or_f32(D_in, h);
__nv_bfloat16* dx_base = dX + b * sdx_b + h * sdx_h;
float ddt_0 = 0.0f, ddt_1 = 0.0f;
float dD_local = 0.0f;
bool vec2_ok = ((P & 1) == 0) && ((sx_l & 1) == 0) && ((sdo_l & 1) == 0) && ((sdx_l & 1) == 0) && ((
        reinterpret_cast<uintptr_t>(x_base) & 3) == 0) && ((reinterpret_cast<uintptr_t>(do_base) & 3) == 0) && ((
        reinterpret_cast<uintptr_t>(dx_base) & 3) == 0);
if (vec2_ok) {
#pragma unroll
for (int nt = 0; nt < 8; ++nt) {
    int p0 = nt * 8 + col_pair * 2;
    if (k0 < Q && t0 < L && p0 < P) {
        float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_base[t0 * sx_l + p0]));
        float2 dv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&do_base[t0 * sdo_l + p0]));
        *reinterpret_cast<uint32_t*>(&dx_base[t0 * sdx_l + p0]) = pack_bf16x2( dx_acc[nt * 4 + 0] * dt_k0 + d_val *
                dv.x, dx_acc[nt * 4 + 1] * dt_k0 + d_val * dv.y );
        ddt_0 += dx_acc[nt * 4 + 0] * xv.x + dx_acc[nt * 4 + 1] * xv.y;
        dD_local += dv.x * xv.x + dv.y * xv.y;
    }
    if (k1 < Q && t1 < L && p0 < P) {
        float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_base[t1 * sx_l + p0]));
        float2 dv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&do_base[t1 * sdo_l + p0]));
        *reinterpret_cast<uint32_t*>(&dx_base[t1 * sdx_l + p0]) = pack_bf16x2( dx_acc[nt * 4 + 2] * dt_k1 + d_val *
                dv.x, dx_acc[nt * 4 + 3] * dt_k1 + d_val * dv.y );
        ddt_1 += dx_acc[nt * 4 + 2] * xv.x + dx_acc[nt * 4 + 3] * xv.y;
        dD_local += dv.x * xv.x + dv.y * xv.y;
    }
}
}
else {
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
__global__ __launch_bounds__(128, 2) void sm90_ssd_b4pre_group_dcb_wgmma_kernel( const __nv_bfloat16* __restrict__ X,
        const __nv_bfloat16* __restrict__ dO, const __nv_bfloat16* __restrict__ cb_shared, const float* __restrict__
        dt_proc, const float* __restrict__ dA_cs, const int32_t* __restrict__ seq_idx, __nv_bfloat16* __restrict__ dCB,
        float* __restrict__ ddA_intra_row, float* __restrict__ ddA_intra_col, int64_t sx_b, int64_t sx_l, int64_t sx_h,
        int64_t sdo_b, int64_t sdo_l, int64_t sdo_h, int64_t B_sz, int64_t L, int64_t H, int64_t G, int64_t P, int64_t
        n_chunks, int Q, int tri_z, bool has_seq_idx ) {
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
while (rem > m_blk) {
rem -= (m_blk + 1);
++m_blk;
}
int k_blk = rem;
int64_t b = bg / G;
int64_t g = bg - b * G;
int64_t h_per_g = H / G;
int64_t t_base = c * Q;
if (tid < Q) {
int64_t t = t_base + tid;
s_seq[tid] = (has_seq_idx && t < L) ? seq_idx[b * L + t] : 0;
}
else {
s_seq[tid] = 0;
}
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
    }
    else {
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
        }
        else {
            cp_async_wait_group<0>();
        }
        const float* dA_c = dA_cs + ((b * H + h) * n_chunks + c) * Q;
        if (tid < Q) {
            s_dA[tid] = dA_c[tid];
            int64_t t = t_base + tid;
            s_dt[tid] = (t < L) ? dt_proc[(b * L + t) * H + h] : 0.0f;
        }
        else {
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
else {
for (int64_t hl = 0; hl < h_per_g; ++hl) {
int64_t h = g * h_per_g + hl;
const float* dA_c = dA_cs + ((b * H + h) * n_chunks + c) * Q;
if (tid < Q) {
    s_dA[tid] = dA_c[tid];
    int64_t t = t_base + tid;
    s_dt[tid] = (t < L) ? dt_proc[(b * L + t) * H + h] : 0.0f;
}
else {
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
        *reinterpret_cast<uint32_t*>(&dcb_base[m0 * Q + c0]) = pack_bf16x2( (c0 <= m0) ? dcb_acc[nt * 4 + 0] : 0.0f, (
                c0 + 1 <= m0) ? dcb_acc[nt * 4 + 1] : 0.0f );
    }
    if (m1 < Q && c0 + 1 < Q) {
        *reinterpret_cast<uint32_t*>(&dcb_base[m1 * Q + c0]) = pack_bf16x2( (c0 <= m1) ? dcb_acc[nt * 4 + 2] : 0.0f, (
                c0 + 1 <= m1) ? dcb_acc[nt * 4 + 3] : 0.0f );
    }
}
}
template <typename T_ST> __global__ __launch_bounds__(128, 2) void sm90_ssd_b4a_dc_wgmma_kernel( const __nv_bfloat16*
        __restrict__ B_mat, const __nv_bfloat16* __restrict__ dCB, const float* __restrict__ dA_cs, const T_ST*
        __restrict__ states, const __nv_bfloat16* __restrict__ dO, const int32_t* __restrict__ seq_idx, __nv_bfloat16*
        __restrict__ dC, int64_t sb_b, int64_t sb_l, int64_t sb_g, int64_t sdo_b, int64_t sdo_l, int64_t sdo_h, int64_t
        sdc_b, int64_t sdc_l, int64_t sdc_g, int64_t B_sz, int64_t L, int64_t H, int64_t G, int64_t P, int64_t N,
        int64_t n_chunks, int Q, bool has_init, bool has_seq_idx ) {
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
        load_tile_64x64_bf16_async(nxt_sB, b_base, sb_l, L, N, t_base + (kb + 1) * 64, static_cast<int64_t>(n_blk) *
                64, tid);
        cp_async_commit_group();
        cp_async_wait_group<1>();
    }
    else {
        cp_async_wait_group<0>();
    }
    wgmma_64x64x64_ss_bf16<0, 1>(acc, cur_sA, cur_sB, (kb == 0) ? 0 : 1);
}
bool chunk_has_prev = (c == 0) ? has_init : ((!has_seq_idx) || (seq_idx[b * L + t_base] == seq_idx[b * L + t_base -
        1]));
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
        }
        else {
            for (int64_t hl = 0; hl < h_per_g; ++hl) {
                int64_t h = g * h_per_g + hl;
                const float* dA_c = dA_cs + ((b * H + h) * n_chunks + c) * Q;
                float sc = row_ok_t ? ptx_ex2_approx(fminf(dA_c[gm_t], 0.0f)) : 0.0f;
                if (tid < 64) s_scale[tid] = sc;
                if (!__syncthreads_or(sc != 0.0f)) continue;
                const __nv_bfloat16* do_base = dO + b * sdo_b + h * sdo_h;
                const __nv_bfloat16* st_base = states + (((b * n_chunks + c) * H + h) * P) * N;
                for (int pt = 0; pt < n_p_tiles; ++pt) {
                    load_tile_64x64_bf16_async(sB0, st_base, N, P, N, static_cast<int64_t>(pt) * 64,
                            static_cast<int64_t>(n_blk) * 64, tid);
                    cp_async_commit_group();
                    load_tile_64x64_bf16_scaled(sA0, do_base, sdo_l, L, P, t_base + m_blk * 64, static_cast<int64_t>(
                            pt) * 64, s_scale, tid);
                    cp_async_wait_group<0>();
                    wgmma_64x64x64_ss_bf16<0, 1>(acc, sA0, sB0, 1);
                }
            }
        }
    }
    else {
        for (int64_t hl = 0; hl < h_per_g; ++hl) {
            int64_t h = g * h_per_g + hl;
            const float* dA_c = dA_cs + ((b * H + h) * n_chunks + c) * Q;
            float sc = row_ok_t ? ptx_ex2_approx(fminf(dA_c[gm_t], 0.0f)) : 0.0f;
            if (tid < 64) s_scale[tid] = sc;
            if (!__syncthreads_or(sc != 0.0f)) continue;
            const __nv_bfloat16* do_base = dO + b * sdo_b + h * sdo_h;
            const T_ST* st_base = states + (((b * n_chunks + c) * H + h) * P) * N;
            for (int pt = 0; pt < n_p_tiles; ++pt) {
                load_tile_64x64_bf16_scaled(sA0, do_base, sdo_l, L, P, t_base + m_blk * 64, static_cast<int64_t>(pt) *
                        64, s_scale, tid);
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
    dst[e] = (gp < P && gn + e < N) ? __float2bfloat16(load_bf16_or_f32(st_base, gp * N + gn + e)) : __float2bfloat16(
            0.0f);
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
}
else {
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
template <typename T_ST> __global__ __launch_bounds__(128, 2) void sm90_ssd_b4b_db_wgmma_kernel( const __nv_bfloat16*
        __restrict__ X, const __nv_bfloat16* __restrict__ C_mat, const __nv_bfloat16* __restrict__ dCB, const float*
        __restrict__ dt_proc, const float* __restrict__ dA_cs, const T_ST* __restrict__ dstates, const int32_t*
        __restrict__ seq_idx, __nv_bfloat16* __restrict__ dB, int64_t sx_b, int64_t sx_l, int64_t sx_h, int64_t sc_b,
        int64_t sc_l, int64_t sc_g, int64_t sdb_b, int64_t sdb_l, int64_t sdb_g, int64_t B_sz, int64_t L, int64_t H,
        int64_t G, int64_t P, int64_t N, int64_t n_chunks, int Q, int num_k_blks, bool has_dfinal, bool has_seq_idx ) {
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
        load_tile_64x64_bf16_async(nxt_sB, c_base, sc_l, L, N, t_base + (mb + 1) * 64, static_cast<int64_t>(n_blk) *
                64, tid);
        cp_async_commit_group();
        cp_async_wait_group<1>();
    }
    else {
        cp_async_wait_group<0>();
    }
    wgmma_64x64x64_ss_bf16<1, 1>(acc, cur_sA, cur_sB, (mb == k_blk) ? 0 : 1);
}
int32_t seq_last = has_seq_idx ? seq_idx[b * L + t_base + last_k] : 0;
bool chunk_has_next = (c + 1 == n_chunks) ? has_dfinal : ((t_base + Q < L) && ((!has_seq_idx) || (seq_idx[b * L +
        t_base + Q] == seq_last)));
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
        }
        else {
            for (int64_t hl = 0; hl < h_per_g; ++hl) {
                int64_t h = g * h_per_g + hl;
                const float* dA_c = dA_cs + ((b * H + h) * n_chunks + c) * Q;
                float dA_last = dA_c[last_k];
                float sc = row_ok_t ? (dt_proc[(b * L + t_t) * H + h] * ptx_ex2_approx(fminf(dA_last - dA_c[gk_t],
                        0.0f))) : 0.0f;
                if (tid < 64) s_scale[tid] = sc;
                if (!__syncthreads_or(sc != 0.0f)) continue;
                const __nv_bfloat16* x_base = X + b * sx_b + h * sx_h;
                const __nv_bfloat16* dst_base = dstates + (((b * n_chunks + c) * H + h) * P) * N;
                for (int pt = 0; pt < n_p_tiles; ++pt) {
                    load_tile_64x64_bf16_async(sB0, dst_base, N, P, N, static_cast<int64_t>(pt) * 64,
                            static_cast<int64_t>(n_blk) * 64, tid);
                    cp_async_commit_group();
                    load_tile_64x64_bf16_scaled(sA0, x_base, sx_l, L, P, t_base + k_blk * 64, static_cast<int64_t>(pt)
                            * 64, s_scale, tid);
                    cp_async_wait_group<0>();
                    wgmma_64x64x64_ss_bf16<0, 1>(acc, sA0, sB0, 1);
                }
            }
        }
    }
    else {
        for (int64_t hl = 0; hl < h_per_g; ++hl) {
            int64_t h = g * h_per_g + hl;
            const float* dA_c = dA_cs + ((b * H + h) * n_chunks + c) * Q;
            float dA_last = dA_c[last_k];
            float sc = row_ok_t ? (dt_proc[(b * L + t_t) * H + h] * ptx_ex2_approx(fminf(dA_last - dA_c[gk_t], 0.0f)))
                    : 0.0f;
            if (tid < 64) s_scale[tid] = sc;
            if (!__syncthreads_or(sc != 0.0f)) continue;
            const __nv_bfloat16* x_base = X + b * sx_b + h * sx_h;
            const T_ST* dst_base = dstates + (((b * n_chunks + c) * H + h) * P) * N;
            for (int pt = 0; pt < n_p_tiles; ++pt) {
                load_tile_64x64_bf16_scaled(sA0, x_base, sx_l, L, P, t_base + k_blk * 64, static_cast<int64_t>(pt) *
                        64, s_scale, tid);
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
    dst[e] = (gp < P && gn + e < N) ? __float2bfloat16(load_bf16_or_f32(dst_base, gp * N + gn + e)) :
            __float2bfloat16(0.0f);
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
}
else {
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
template <typename T_DT, typename T_A, typename T_BIAS> __global__ __launch_bounds__(128, 4) void
        sm90_ssd_b5_rev_cumsum_dt_bwd_kernel( const float* __restrict__ ddA_cs, const float* __restrict__
        ddA_last_part, const float* __restrict__ ddA_cs_last_part, const float* __restrict__ ddA_intra_row, const
        float* __restrict__ ddA_intra_col, const float* __restrict__ ddt_x, const T_DT* __restrict__ dt_raw, const
        float* __restrict__ dt_proc, const T_BIAS* __restrict__ dt_bias, const T_A* __restrict__ A_in, T_DT*
        __restrict__ ddt_out, float* __restrict__ dbias_part, float* __restrict__ dA_part, int64_t sdt_b, int64_t
        sdt_l, int64_t sdt_h, int64_t sddt_b, int64_t sddt_l, int64_t sddt_h, int64_t B_sz, int64_t L, int64_t H,
        int64_t n_chunks, int64_t num_pn_blks, int num_k_blks, int tri_z, int Q, float dt_min, float dt_max, bool
        has_bias, bool dt_softplus, bool a_is_log ) {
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
template <typename T_A> __global__ __launch_bounds__(128, 4) void sm90_ssd_b6_reduce_params_kernel( const float*
        __restrict__ dA_part, const float* __restrict__ dbias_part, const float* __restrict__ dD_part, const T_A*
        __restrict__ A_in, float* __restrict__ dA_out, float* __restrict__ dbias_out, float* __restrict__ dD_out,
        int64_t B_sz, int64_t H, int64_t n_chunks, int num_k_blks, bool has_bias, bool a_is_log ) {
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
__shared__ float rA[4], rB[4], rD[4];
int wid = tid >> 5, lid = tid & 31;
for (int off = 16; off > 0; off >>= 1) {
    s_a += __shfl_xor_sync(0xffffffff, s_a, off);
    s_b += __shfl_xor_sync(0xffffffff, s_b, off);
    s_d += __shfl_xor_sync(0xffffffff, s_d, off);
}
if (lid == 0) {
    rA[wid] = s_a;
    rB[wid] = s_b;
    rD[wid] = s_d;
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
union alignas(16) Vec8BF16 {
uint4 u4;
__nv_bfloat162 b2[4];
__device__ __forceinline__ Vec8BF16() {
}
__device__ __forceinline__ Vec8BF16(const Vec8BF16& o) : u4(o.u4) {
}
__device__ __forceinline__ Vec8BF16& operator=(const Vec8BF16& o) {
    u4 = o.u4;
    return *this;
}
};
__global__ __launch_bounds__(128, 4) void sm90_causal_conv1d_shift_fwd_bf16_vec8_kernel( const __nv_bfloat16*
        __restrict__ x, const __nv_bfloat16* __restrict__ weight, const __nv_bfloat16* __restrict__ bias, const
        int32_t* __restrict__ seq_idx, const uint8_t* __restrict__ out_mask, __nv_bfloat16* __restrict__ y, int64_t
        sx_b, int64_t sx_l, int64_t B_sz, int64_t D, int64_t L, int tile_t, bool has_bias, bool has_seq_idx, bool
        has_mask, bool apply_silu ) {
int64_t b = static_cast<int64_t>(blockIdx.y);
int64_t t_start = static_cast<int64_t>(blockIdx.z) * tile_t;
int64_t d0 = (static_cast<int64_t>(blockIdx.x) * 128 + threadIdx.x) << 3;
if (d0 >= D) return;
Vec8BF16 w01, w23, w45, w67, bv;
w01.u4 = *reinterpret_cast<const uint4*>(weight + (d0 + 0) * 4);
w23.u4 = *reinterpret_cast<const uint4*>(weight + (d0 + 2) * 4);
w45.u4 = *reinterpret_cast<const uint4*>(weight + (d0 + 4) * 4);
w67.u4 = *reinterpret_cast<const uint4*>(weight + (d0 + 6) * 4);
bv.u4 = has_bias ? *reinterpret_cast<const uint4*>(bias + d0) : make_uint4(0u, 0u, 0u, 0u);
int64_t x_bd = b * sx_b + d0;
auto ld_x8 = [&](int64_t t) -> Vec8BF16 {
    Vec8BF16 r;
    r.u4 = (t >= 0 && t < L) ? *reinterpret_cast<const uint4*>(x + x_bd + t * sx_l) : make_uint4(0u, 0u, 0u, 0u);
    return r;
};
auto ld_s = [&](int64_t t) -> int32_t {
    return (has_seq_idx && t >= 0 && t < L) ? seq_idx[b * L + t] : -1;
};
Vec8BF16 xm3 = ld_x8(t_start - 3), xm2 = ld_x8(t_start - 2), xm1 = ld_x8(t_start - 1);
int32_t sm3 = ld_s(t_start - 3), sm2 = ld_s(t_start - 2), sm1 = ld_s(t_start - 1);
auto conv_pair = [&](__nv_bfloat162 b2, __nv_bfloat162 wa0, __nv_bfloat162 wb0, __nv_bfloat162 wa1, __nv_bfloat162 wb1,
        __nv_bfloat162 p3, __nv_bfloat162 p2, __nv_bfloat162 p1, __nv_bfloat162 p0, float m3, float m2, float m1, bool
        zero_out) -> __nv_bfloat162 {
    if (zero_out) return __floats2bfloat162_rn(0.0f, 0.0f);
    float2 bf = __bfloat1622float2(b2), f3 = __bfloat1622float2(p3), f2 = __bfloat1622float2(p2), f1 =
            __bfloat1622float2(p1), f0 = __bfloat1622float2(p0);
    float2 w0a = __bfloat1622float2(wa0), w0b = __bfloat1622float2(wb0), w1a = __bfloat1622float2(wa1), w1b =
            __bfloat1622float2(wb1);
    float z0 = bf.x + w0a.x * (f3.x * m3) + w0a.y * (f2.x * m2) + w0b.x * (f1.x * m1) + w0b.y * f0.x;
    float z1 = bf.y + w1a.x * (f3.y * m3) + w1a.y * (f2.y * m2) + w1b.x * (f1.y * m1) + w1b.y * f0.y;
    if (apply_silu) {
        z0 *= ptx_sigmoid_approx(z0);
        z1 *= ptx_sigmoid_approx(z1);
    }
    return __floats2bfloat162_rn(z0, z1);
};
for (int dt_i = 0; dt_i < tile_t; ++dt_i) {
    int64_t t = t_start + dt_i;
    if (t >= L) break;
    Vec8BF16 x0 = ld_x8(t);
    int32_t s0 = has_seq_idx ? seq_idx[b * L + t] : 0;
    float m1 = ((!has_seq_idx) || (sm1 == s0)) ? 1.0f : 0.0f;
    float m2 = ((!has_seq_idx) || (sm2 == s0)) ? 1.0f : 0.0f;
    float m3 = ((!has_seq_idx) || (sm3 == s0)) ? 1.0f : 0.0f;
    bool zout = has_mask && !out_mask[b * L + t];
    Vec8BF16 ov;
    ov.b2[0] = conv_pair(bv.b2[0], w01.b2[0], w01.b2[1], w01.b2[2], w01.b2[3], xm3.b2[0], xm2.b2[0], xm1.b2[0],
            x0.b2[0], m3, m2, m1, zout);
    ov.b2[1] = conv_pair(bv.b2[1], w23.b2[0], w23.b2[1], w23.b2[2], w23.b2[3], xm3.b2[1], xm2.b2[1], xm1.b2[1],
            x0.b2[1], m3, m2, m1, zout);
    ov.b2[2] = conv_pair(bv.b2[2], w45.b2[0], w45.b2[1], w45.b2[2], w45.b2[3], xm3.b2[2], xm2.b2[2], xm1.b2[2],
            x0.b2[2], m3, m2, m1, zout);
    ov.b2[3] = conv_pair(bv.b2[3], w67.b2[0], w67.b2[1], w67.b2[2], w67.b2[3], xm3.b2[3], xm2.b2[3], xm1.b2[3],
            x0.b2[3], m3, m2, m1, zout);
    *reinterpret_cast<uint4*>(y + (b * L + t) * D + d0) = ov.u4;
    xm3 = xm2;
    xm2 = xm1;
    xm1 = x0;
    sm3 = sm2;
    sm2 = sm1;
    sm1 = s0;
}
}
__global__ __launch_bounds__(128, 2) void sm90_causal_conv1d_shift_bwd_bf16_vec8_kernel( const __nv_bfloat16*
        __restrict__ dy, const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight, const
        __nv_bfloat16* __restrict__ bias, const int32_t* __restrict__ seq_idx, const uint8_t* __restrict__ out_mask,
        __nv_bfloat16* __restrict__ dx, float* __restrict__ dw_part, float* __restrict__ db_part, int64_t sdy_b,
        int64_t sdy_l, int64_t sx_b, int64_t sx_l, int64_t sdx_b, int64_t sdx_l, int64_t B_sz, int64_t D, int64_t L,
        int tile_t, int num_t_blks, bool has_bias, bool has_seq_idx, bool has_mask, bool apply_silu, bool need_dw, bool
        need_db ) {
int64_t b = static_cast<int64_t>(blockIdx.y), t_blk = static_cast<int64_t>(blockIdx.z);
int64_t t_start = t_blk * tile_t;
int64_t d0 = (static_cast<int64_t>(blockIdx.x) * 128 + threadIdx.x) << 3;
if (d0 >= D) return;
Vec8BF16 w01, w23, w45, w67, bv;
w01.u4 = *reinterpret_cast<const uint4*>(weight + (d0 + 0) * 4);
w23.u4 = *reinterpret_cast<const uint4*>(weight + (d0 + 2) * 4);
w45.u4 = *reinterpret_cast<const uint4*>(weight + (d0 + 4) * 4);
w67.u4 = *reinterpret_cast<const uint4*>(weight + (d0 + 6) * 4);
bv.u4 = has_bias ? *reinterpret_cast<const uint4*>(bias + d0) : make_uint4(0u, 0u, 0u, 0u);
int64_t x_bd = b * sx_b + d0, dy_bd = b * sdy_b + d0, dx_bd = b * sdx_b + d0;
auto ld_x8 = [&](int64_t t) -> Vec8BF16 {
    Vec8BF16 r;
    r.u4 = (t >= 0 && t < L) ? *reinterpret_cast<const uint4*>(x + x_bd + t * sx_l) : make_uint4(0u, 0u, 0u, 0u);
    return r;
};
auto ld_s = [&](int64_t t) -> int32_t {
    return (has_seq_idx && t >= 0 && t < L) ? seq_idx[b * L + t] : -1;
};
int64_t t_hi = t_start + tile_t + 2;
Vec8BF16 x0 = ld_x8(t_hi), xm1 = ld_x8(t_hi - 1), xm2 = ld_x8(t_hi - 2);
int32_t s0 = (has_seq_idx && t_hi >= 0 && t_hi < L) ? seq_idx[b * L + t_hi] : -2;
int32_t sm1 = ld_s(t_hi - 1), sm2 = ld_s(t_hi - 2);
float dzp1[8] = {}, dzp2[8] = {}, dzp3[8] = {};
float dw[32] = {}, db[8] = {};
int32_t sp1 = -3, sp2 = -3, sp3 = -3;
#define _CBWD_PAIR(P, C0, C1, WPAIR) { float2 bf = __bfloat1622float2(bv.b2[P]), f3 = __bfloat1622float2(xm3.b2[P]), f2 = __bfloat1622float2(xm2.b2[P]), f1 = __bfloat1622float2(xm1.b2[P]), f0 = __bfloat1622float2(x0.b2[P]); float2 w0a = __bfloat1622float2(WPAIR.b2[0]), w0b = __bfloat1622float2(WPAIR.b2[1]), w1a = __bfloat1622float2(WPAIR.b2[2]), w1b = __bfloat1622float2(WPAIR.b2[3]); float2 df = (t_valid && !mzero) ? __bfloat1622float2(dyv.b2[P]) : make_float2(0.0f, 0.0f); float vm3_0 = f3.x * m3, vm2_0 = f2.x * m2, vm1_0 = f1.x * m1, vm3_1 = f3.y * m3, vm2_1 = f2.y * m2, vm1_1 = f1.y * m1; float z0 = bf.x + w0a.x * vm3_0 + w0a.y * vm2_0 + w0b.x * vm1_0 + w0b.y * f0.x; float z1 = bf.y + w1a.x * vm3_1 + w1a.y * vm2_1 + w1b.x * vm1_1 + w1b.y * f0.y; float dz0 = 0.0f, dz1 = 0.0f; if (t_valid) { if (apply_silu) { float sg0 = ptx_sigmoid_approx(z0), sg1 = ptx_sigmoid_approx(z1); dz0 = df.x * sg0 * (1.0f + z0 * (1.0f - sg0)); dz1 = df.y * sg1 * (1.0f + z1 * (1.0f - sg1)); } else { dz0 = df.x; dz1 = df.y; } } if (in_tile) { db[C0] += dz0; db[C1] += dz1; dw[C0 * 4 + 0] += dz0 * vm3_0; dw[C0 * 4 + 1] += dz0 * vm2_0; dw[C0 * 4 + 2] += dz0 * vm1_0; dw[C0 * 4 + 3] += dz0 * f0.x; dw[C1 * 4 + 0] += dz1 * vm3_1; dw[C1 * 4 + 1] += dz1 * vm2_1; dw[C1 * 4 + 2] += dz1 * vm1_1; dw[C1 * 4 + 3] += dz1 * f0.y; float dxv0 = w0b.y * dz0 + w0b.x * (dzp1[C0] * g1) + w0a.y * (dzp2[C0] * g2) + w0a.x * (dzp3[C0] * g3); float dxv1 = w1b.y * dz1 + w1b.x * (dzp1[C1] * g1) + w1a.y * (dzp2[C1] * g2) + w1a.x * (dzp3[C1] * g3); dxv.b2[P] = __floats2bfloat162_rn(dxv0, dxv1); } dzp3[C0] = dzp2[C0]; dzp3[C1] = dzp2[C1]; dzp2[C0] = dzp1[C0]; dzp2[C1] = dzp1[C1]; dzp1[C0] = dz0; dzp1[C1] = dz1; }
 for (int rev_i = 0; rev_i < tile_t + 3; ++rev_i) {
     int64_t t = t_hi - rev_i;
     bool t_valid = (t >= 0 && t < L);
     Vec8BF16 xm3 = ld_x8(t - 3);
     int32_t sm3 = ld_s(t - 3);
     bool mzero = has_mask && t_valid && !out_mask[b * L + t];
     Vec8BF16 dyv;
     dyv.u4 = (t_valid && !mzero) ? *reinterpret_cast<const uint4*>(dy + dy_bd + t * sdy_l) : make_uint4(0u, 0u, 0u,
             0u);
     float m1 = ((!has_seq_idx) || (sm1 == s0)) ? 1.0f : 0.0f;
     float m2 = ((!has_seq_idx) || (sm2 == s0)) ? 1.0f : 0.0f;
     float m3 = ((!has_seq_idx) || (sm3 == s0)) ? 1.0f : 0.0f;
     float g1 = ((!has_seq_idx) || (sp1 == s0)) ? 1.0f : 0.0f;
     float g2 = ((!has_seq_idx) || (sp2 == s0)) ? 1.0f : 0.0f;
     float g3 = ((!has_seq_idx) || (sp3 == s0)) ? 1.0f : 0.0f;
     bool in_tile = (t >= t_start && t < t_start + tile_t && t_valid);
     Vec8BF16 dxv;
     dxv.u4 = make_uint4(0u, 0u, 0u, 0u);
     _CBWD_PAIR(0, 0, 1, w01);
     _CBWD_PAIR(1, 2, 3, w23);
     _CBWD_PAIR(2, 4, 5, w45);
     _CBWD_PAIR(3, 6, 7, w67);
     if (in_tile) *reinterpret_cast<uint4*>(dx + dx_bd + t * sdx_l) = dxv.u4;
     sp3 = sp2;
     sp2 = sp1;
     sp1 = s0;
     x0 = xm1;
     xm1 = xm2;
     xm2 = xm3;
     s0 = sm1;
     sm1 = sm2;
     sm2 = sm3;
 }
#undef _CBWD_PAIR
 int64_t p_row = b * num_t_blks + t_blk;
 if (need_dw) {
     float4* dw4 = reinterpret_cast<float4*>(dw_part + (p_row * D + d0) * 4);
     dw4[0] = make_float4(dw[0], dw[1], dw[2], dw[3]);
     dw4[1] = make_float4(dw[4], dw[5], dw[6], dw[7]);
     dw4[2] = make_float4(dw[8], dw[9], dw[10], dw[11]);
     dw4[3] = make_float4(dw[12], dw[13], dw[14], dw[15]);
     dw4[4] = make_float4(dw[16], dw[17], dw[18], dw[19]);
     dw4[5] = make_float4(dw[20], dw[21], dw[22], dw[23]);
     dw4[6] = make_float4(dw[24], dw[25], dw[26], dw[27]);
     dw4[7] = make_float4(dw[28], dw[29], dw[30], dw[31]);
 }
 if (has_bias && need_db) {
     float4* db4 = reinterpret_cast<float4*>(db_part + p_row * D + d0);
     db4[0] = make_float4(db[0], db[1], db[2], db[3]);
     db4[1] = make_float4(db[4], db[5], db[6], db[7]);
 }
 }
 template <typename T> __global__ __launch_bounds__(128, 4) void sm90_causal_conv1d_reduce_dwdb_kernel( const float*
         __restrict__ dw_part, const float* __restrict__ db_part, T* __restrict__ dw_out, T* __restrict__ db_out,
         int64_t n_parts, int64_t D, int K, bool has_bias ) {
 int64_t d = static_cast<int64_t>(blockIdx.x) * 128 + threadIdx.x;
 if (d >= D) return;
 float sw0 = 0.0f, sw1 = 0.0f, sw2 = 0.0f, sw3 = 0.0f, sb = 0.0f;
 if (K == 4) {
     const float4* src4 = reinterpret_cast<const float4*>(dw_part);
     for (int64_t p = 0; p < n_parts; ++p) {
         float4 v = src4[p * D + d];
         sw0 += v.x;
         sw1 += v.y;
         sw2 += v.z;
         sw3 += v.w;
         if (has_bias) sb += db_part[p * D + d];
     }
 }
 else {
     for (int64_t p = 0; p < n_parts; ++p) {
         const float* src = dw_part + (p * D + d) * K;
         sw0 += src[0];
         if (K >= 2) sw1 += src[1];
         if (K >= 3) sw2 += src[2];
         if (K >= 4) sw3 += src[3];
         if (has_bias) sb += db_part[p * D + d];
     }
 }
 store_bf16_or_f32(dw_out, d * K + 0, sw0);
 if (K >= 2) store_bf16_or_f32(dw_out, d * K + 1, sw1);
 if (K >= 3) store_bf16_or_f32(dw_out, d * K + 2, sw2);
 if (K >= 4) store_bf16_or_f32(dw_out, d * K + 3, sw3);
 if (has_bias) store_bf16_or_f32(db_out, d, sb);
 }
 __global__ __launch_bounds__(64, 8) void sm90_rmsnorm_gated_g512_fwd_bf16_kernel( const __nv_bfloat16* __restrict__ x,
         const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ weight, __nv_bfloat16* __restrict__
         y, float* __restrict__ rstd_out, int64_t n_rows, int64_t seq_len, int64_t hidden_size, int64_t sxb, int64_t
         sxs, int64_t sgb, int64_t sgs, float eps, bool has_gate, bool norm_before_gate ) {
 int64_t row = static_cast<int64_t>(blockIdx.x);
 int64_t grp = static_cast<int64_t>(blockIdx.y);
 int tid = threadIdx.x;
 int64_t ngroups = hidden_size >> 9;
 int64_t grp_base = grp << 9;
 constexpr float inv_g = 1.0f / 512.0f;
 bool save_act = has_gate && norm_before_gate;
 int64_t b = (n_rows == seq_len) ? 0 : (row / seq_len);
 int64_t s = (n_rows == seq_len) ? row : (row - b * seq_len);
 Vec8BF16 wv, xv, gv, yv;
 wv.u4 = reinterpret_cast<const uint4*>(weight + grp_base)[tid];
 xv.u4 = reinterpret_cast<const uint4*>(x + b * sxb + s * sxs + grp_base)[tid];
 if (has_gate) gv.u4 = reinterpret_cast<const uint4*>(gate + b * sgb + s * sgs + grp_base)[tid];
 float u[8], a[8];
 float sum_sq = 0.0f;
#pragma unroll
for (int i = 0; i < 4; ++i) {
    float2 xf = __bfloat1622float2(xv.b2[i]);
    float u0 = xf.x, u1 = xf.y, a0 = 1.0f, a1 = 1.0f;
    if (has_gate) {
        float2 gf = __bfloat1622float2(gv.b2[i]);
        a0 = gf.x * ptx_sigmoid_approx(gf.x);
        a1 = gf.y * ptx_sigmoid_approx(gf.y);
        if (!norm_before_gate) {
            u0 *= a0;
            u1 *= a1;
        }
    }
    u[i * 2] = u0;
    u[i * 2 + 1] = u1;
    a[i * 2] = a0;
    a[i * 2 + 1] = a1;
    sum_sq += u0 * u0 + u1 * u1;
}
__shared__ float s_red[2];
int wid = tid >> 5, lid = tid & 31;
for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
if (lid == 0) s_red[wid] = sum_sq;
__syncthreads();
float rstd = ptx_rsqrt_approx((s_red[0] + s_red[1]) * inv_g + eps);
if (tid == 0) rstd_out[row * ngroups + grp] = rstd;
#pragma unroll
for (int i = 0; i < 4; ++i) {
    float2 wf = __bfloat1622float2(wv.b2[i]);
    float o0 = u[i * 2] * rstd * wf.x, o1 = u[i * 2 + 1] * rstd * wf.y;
    if (save_act) {
        o0 *= a[i * 2];
        o1 *= a[i * 2 + 1];
    }
    yv.b2[i] = __floats2bfloat162_rn(o0, o1);
}
reinterpret_cast<uint4*>(y + row * hidden_size + grp_base)[tid] = yv.u4;
}
__global__ __launch_bounds__(64, 4) void sm90_rmsnorm_gated_g512_bwd_bf16_kernel( const __nv_bfloat16* __restrict__ dy,
        const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__
        weight, const float* __restrict__ rstd_in, __nv_bfloat16* __restrict__ dx, __nv_bfloat16* __restrict__ dgate,
        float* __restrict__ dw_partial, int64_t n_rows, int64_t seq_len, int64_t hidden_size, int64_t num_row_progs,
        int64_t sdyb, int64_t sdys, int64_t sxb, int64_t sxs, int64_t sgb, int64_t sgs, int64_t sdgb, int64_t sdgs,
        bool has_gate, bool norm_before_gate, bool need_dx, bool need_dgate, bool need_dw ) {
int64_t pid_r = static_cast<int64_t>(blockIdx.x);
int64_t grp = static_cast<int64_t>(blockIdx.y);
int tid = threadIdx.x;
int64_t ngroups = hidden_size >> 9;
int64_t grp_base = grp << 9;
constexpr float inv_g = 1.0f / 512.0f;
Vec8BF16 wv, dyv, xv, gv, dxv, dgv;
wv.u4 = reinterpret_cast<const uint4*>(weight + grp_base)[tid];
float w[8], dw[8];
#pragma unroll
for (int i = 0; i < 4; ++i) {
    float2 wf = __bfloat1622float2(wv.b2[i]);
    w[i * 2] = wf.x;
    w[i * 2 + 1] = wf.y;
    dw[i * 2] = 0.0f;
    dw[i * 2 + 1] = 0.0f;
}
__shared__ float s_red[2][2];
int wid = tid >> 5, lid = tid & 31;
int iter = 0;
for (int64_t row = pid_r; row < n_rows; row += num_row_progs, ++iter) {
    int buf = iter & 1;
    int64_t b = (n_rows == seq_len) ? 0 : (row / seq_len);
    int64_t s = (n_rows == seq_len) ? row : (row - b * seq_len);
    float rstd = rstd_in[row * ngroups + grp];
    dyv.u4 = reinterpret_cast<const uint4*>(dy + b * sdyb + s * sdys + grp_base)[tid];
    xv.u4 = reinterpret_cast<const uint4*>(x + b * sxb + s * sxs + grp_base)[tid];
    if (has_gate) gv.u4 = reinterpret_cast<const uint4*>(gate + b * sgb + s * sgs + grp_base)[tid];
    float dyf[8], xf[8], uh[8], a[8], da[8];
    float sum_cu = 0.0f;
#pragma unroll
for (int i = 0; i < 4; ++i) {
    float2 df = __bfloat1622float2(dyv.b2[i]), xx = __bfloat1622float2(xv.b2[i]);
    dyf[i * 2] = df.x;
    dyf[i * 2 + 1] = df.y;
    xf[i * 2] = xx.x;
    xf[i * 2 + 1] = xx.y;
    float a0 = 1.0f, a1 = 1.0f, da0 = 0.0f, da1 = 0.0f;
    if (has_gate) {
        float2 gf = __bfloat1622float2(gv.b2[i]);
        float s0 = ptx_sigmoid_approx(gf.x), s1 = ptx_sigmoid_approx(gf.y);
        a0 = gf.x * s0;
        a1 = gf.y * s1;
        da0 = s0 * (1.0f + gf.x * (1.0f - s0));
        da1 = s1 * (1.0f + gf.y * (1.0f - s1));
    }
    a[i * 2] = a0;
    a[i * 2 + 1] = a1;
    da[i * 2] = da0;
    da[i * 2 + 1] = da1;
    float u0, u1;
    if (has_gate && norm_before_gate) {
        u0 = xx.x * rstd;
        u1 = xx.y * rstd;
        if (need_dw) {
            dw[i * 2] += df.x * u0 * a0;
            dw[i * 2 + 1] += df.y * u1 * a1;
        }
        sum_cu += (df.x * w[i * 2] * a0) * u0 + (df.y * w[i * 2 + 1] * a1) * u1;
    }
    else {
        u0 = (has_gate ? (xx.x * a0) : xx.x) * rstd;
        u1 = (has_gate ? (xx.y * a1) : xx.y) * rstd;
        if (need_dw) {
            dw[i * 2] += df.x * u0;
            dw[i * 2 + 1] += df.y * u1;
        }
        sum_cu += (df.x * w[i * 2]) * u0 + (df.y * w[i * 2 + 1]) * u1;
    }
    uh[i * 2] = u0;
    uh[i * 2 + 1] = u1;
}
for (int off = 16; off > 0; off >>= 1) sum_cu += __shfl_xor_sync(0xffffffff, sum_cu, off);
if (lid == 0) s_red[buf][wid] = sum_cu;
__syncthreads();
float mean_cu = (s_red[buf][0] + s_red[buf][1]) * inv_g;
#pragma unroll
for (int i = 0; i < 4; ++i) {
    int j0 = i * 2, j1 = i * 2 + 1;
    if (has_gate && norm_before_gate) {
        dxv.b2[i] = __floats2bfloat162_rn(rstd * (dyf[j0] * w[j0] * a[j0] - uh[j0] * mean_cu), rstd * (dyf[j1] * w[j1]
                * a[j1] - uh[j1] * mean_cu));
        dgv.b2[i] = __floats2bfloat162_rn(dyf[j0] * w[j0] * uh[j0] * da[j0], dyf[j1] * w[j1] * uh[j1] * da[j1]);
    }
    else if (has_gate) {
        float du0 = rstd * (dyf[j0] * w[j0] - uh[j0] * mean_cu), du1 = rstd * (dyf[j1] * w[j1] - uh[j1] * mean_cu);
        dxv.b2[i] = __floats2bfloat162_rn(du0 * a[j0], du1 * a[j1]);
        dgv.b2[i] = __floats2bfloat162_rn(du0 * xf[j0] * da[j0], du1 * xf[j1] * da[j1]);
    }
    else {
        dxv.b2[i] = __floats2bfloat162_rn(rstd * (dyf[j0] * w[j0] - uh[j0] * mean_cu), rstd * (dyf[j1] * w[j1] - uh[j1]
                * mean_cu));
    }
}
if (need_dx) reinterpret_cast<uint4*>(dx + row * hidden_size + grp_base)[tid] = dxv.u4;
if (has_gate && need_dgate) reinterpret_cast<uint4*>(dgate + b * sdgb + s * sdgs + grp_base)[tid] = dgv.u4;
}
if (need_dw) {
float* dwp = dw_partial + pid_r * hidden_size + grp_base + (tid << 3);
*reinterpret_cast<float4*>(dwp) = make_float4(dw[0], dw[1], dw[2], dw[3]);
*reinterpret_cast<float4*>(dwp + 4) = make_float4(dw[4], dw[5], dw[6], dw[7]);
}
}
template <typename T> __global__ __launch_bounds__(128, 4) void sm90_reduce_dw_rows_kernel( const float* __restrict__
        dw_part, T* __restrict__ dw_out, int64_t num_progs, int64_t hidden_size ) {
int64_t idx = static_cast<int64_t>(blockIdx.x) * 128 + threadIdx.x;
if ((hidden_size & 3) == 0) {
int64_t n4 = hidden_size >> 2;
if (idx >= n4) return;
float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
const float4* src4 = reinterpret_cast<const float4*>(dw_part);
for (int64_t p = 0; p < num_progs; ++p) {
    float4 v = src4[p * n4 + idx];
    acc.x += v.x;
    acc.y += v.y;
    acc.z += v.z;
    acc.w += v.w;
}
int64_t d0 = idx << 2;
store_bf16_or_f32(dw_out, d0, acc.x);
store_bf16_or_f32(dw_out, d0 + 1, acc.y);
store_bf16_or_f32(dw_out, d0 + 2, acc.z);
store_bf16_or_f32(dw_out, d0 + 3, acc.w);
return;
}
if (idx >= hidden_size) return;
float s = 0.0f;
for (int64_t p = 0; p < num_progs; ++p) s += dw_part[p * hidden_size + idx];
store_bf16_or_f32(dw_out, idx, s);
}
__device__ __forceinline__ void online_softmax_merge(float& m, float& d, float om, float od) {
float nm = fmaxf(m, om);
float s1 = (d > 0.0f) ? expf(m - nm) : 0.0f;
float s2 = (od > 0.0f) ? expf(om - nm) : 0.0f;
d = d * s1 + od * s2;
m = nm;
}
template <bool VEC8_BF16, typename T> __global__ __launch_bounds__(256, 2) void sm90_rowwise_softcap_ce_inplace_kernel(
        T* __restrict__ logits, const int64_t* __restrict__ targets, float* __restrict__ loss_out, float* __restrict__
        correct_out, const float* __restrict__ row_scales, int64_t M, int64_t V, int64_t ignore_index, float softcap,
        float inv_softcap, bool has_softcap, bool has_row_scale, bool write_grad ) {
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
    }
    else {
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
    if (v0 > best_v || (v0 == best_v && c0 < best_idx)) {
        best_v = v0;
        best_idx = c0;
    }
    if (v1 > best_v || (v1 == best_v && c1 < best_idx)) {
        best_v = v1;
        best_idx = c1;
    }
    float mx = fmaxf(v0, v1);
    if (mx > m) {
        d = (d > 0.0f) ? (d * ptx_exp_approx(m - mx)) : 0.0f;
        m = mx;
    }
    d += ptx_exp_approx(v0 - m) + ptx_exp_approx(v1 - m);
}
}
}
else {
for (int64_t c = tid; c < V; c += 256) {
float x = load_bf16_or_f32(row_ptr, c);
float v = has_softcap ? (softcap * tanhf(x * inv_softcap)) : x;
int32_t ci = static_cast<int32_t>(c);
if (v > best_v || (v == best_v && ci < best_idx)) {
    best_v = v;
    best_idx = ci;
}
if (v > m) {
    d = (d > 0.0f) ? (d * ptx_exp_approx(m - v)) : 0.0f;
    m = v;
}
d += ptx_exp_approx(v - m);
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
    if (ov > best_v || (ov == best_v && oi < best_idx)) {
        best_v = ov;
        best_idx = oi;
    }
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
    if (ov > wbv || (ov == wbv && oi < wbi)) {
        wbv = ov;
        wbi = oi;
    }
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
        g0 = (ptx_exp_approx(softcap * t0 - lse) - ((c0 == tgt32) ? 1.0f : 0.0f)) * (1.0f - t0 * t0) * rscale;
        g1 = (ptx_exp_approx(softcap * t1 - lse) - ((c1 == tgt32) ? 1.0f : 0.0f)) * (1.0f - t1 * t1) * rscale;
    }
    else {
        g0 = (ptx_exp_approx(f.x - lse) - ((c0 == tgt32) ? 1.0f : 0.0f)) * rscale;
        g1 = (ptx_exp_approx(f.y - lse) - ((c1 == tgt32) ? 1.0f : 0.0f)) * rscale;
    }
    vg.b2[i] = __floats2bfloat162_rn(g0, g1);
}
vptr[vc] = vg.u4;
}
}
else {
for (int64_t c = tid; c < V; c += 256) {
float x = load_bf16_or_f32(row_ptr, c);
float g;
if (has_softcap) {
    float th = tanhf(x * inv_softcap);
    g = (ptx_exp_approx(softcap * th - lse) - ((c == tgt) ? 1.0f : 0.0f)) * (1.0f - th * th) * rscale;
}
else {
    g = (ptx_exp_approx(x - lse) - ((c == tgt) ? 1.0f : 0.0f)) * rscale;
}
store_bf16_or_f32(row_ptr, c, g);
}
}
}
__global__ __launch_bounds__(256, 4) void sm90_compact_count_kernel(const int64_t* __restrict__ labels, int32_t*
        __restrict__ block_counts, int64_t n, int64_t ignore_idx, int64_t V) {
int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
bool valid = false;
if (idx < n) {
int64_t y = labels[idx];
valid = (y != ignore_idx) && (y >= 0) && (y < V);
}
int wid = threadIdx.x >> 5, lid = threadIdx.x & 31;
int w_cnt = __popc(__ballot_sync(0xffffffff, valid));
__shared__ int32_t s_warp[8];
if (lid == 0) s_warp[wid] = w_cnt;
__syncthreads();
if (threadIdx.x == 0) {
int32_t tot = 0;
#pragma unroll
for (int w = 0; w < 8; ++w) tot += s_warp[w];
block_counts[blockIdx.x] = tot;
}
}
__global__ __launch_bounds__(256, 1) void sm90_compact_scan_kernel(const int32_t* __restrict__ block_counts, int32_t*
        __restrict__ block_offsets, int32_t* __restrict__ n_active_out, int64_t n_blocks) {
__shared__ int32_t s_w[8];
__shared__ int32_t s_base;
int tid = threadIdx.x, wid = tid >> 5, lid = tid & 31;
if (tid == 0) s_base = 0;
__syncthreads();
for (int64_t base_b = 0; base_b < n_blocks; base_b += 256) {
int64_t b = base_b + tid;
int32_t val = (b < n_blocks) ? block_counts[b] : 0;
int32_t x = val;
#pragma unroll
for (int off = 1; off < 32; off <<= 1) {
    int32_t n_v = __shfl_up_sync(0xffffffff, x, off);
    if (lid >= off) x += n_v;
}
if (lid == 31) s_w[wid] = x;
__syncthreads();
if (wid == 0) {
    int32_t ws = (lid < 8) ? s_w[lid] : 0;
#pragma unroll
for (int off = 1; off < 8; off <<= 1) {
    int32_t n_v = __shfl_up_sync(0xffffffff, ws, off);
    if (lid >= off) ws += n_v;
}
if (lid < 8) s_w[lid] = ws;
}
__syncthreads();
int32_t w_off = (wid > 0) ? s_w[wid - 1] : 0;
int32_t excl = s_base + w_off + x - val;
if (b < n_blocks) block_offsets[b] = excl;
__syncthreads();
if (tid == 0) s_base += s_w[7];
__syncthreads();
}
if (tid == 0) n_active_out[0] = s_base;
}
__global__ __launch_bounds__(256, 4) void sm90_compact_place_kernel(const int64_t* __restrict__ labels, const int32_t*
        __restrict__ block_offsets, int64_t* __restrict__ active_idx, int64_t n, int64_t ignore_idx, int64_t V) {
int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
bool valid = false;
if (idx < n) {
int64_t y = labels[idx];
valid = (y != ignore_idx) && (y >= 0) && (y < V);
}
int wid = threadIdx.x >> 5, lid = threadIdx.x & 31;
unsigned mask = __ballot_sync(0xffffffff, valid);
int w_cnt = __popc(mask);
int lane_rank = __popc(mask & ((1u << lid) - 1u));
__shared__ int32_t s_w[8];
if (lid == 0) s_w[wid] = w_cnt;
__syncthreads();
if (wid == 0) {
int32_t ws = (lid < 8) ? s_w[lid] : 0;
#pragma unroll
for (int off = 1; off < 8; off <<= 1) {
    int32_t n_v = __shfl_up_sync(0xffffffff, ws, off);
    if (lid >= off) ws += n_v;
}
if (lid < 8) s_w[lid] = ws;
}
__syncthreads();
if (valid) {
int32_t pos = block_offsets[blockIdx.x] + ((wid > 0) ? s_w[wid - 1] : 0) + lane_rank;
active_idx[pos] = idx;
}
}
__global__ __launch_bounds__(256, 4) void sm90_scale_inplace_bf16_vec8_kernel(__nv_bfloat16* __restrict__ data, const
        float* __restrict__ scale_ptr, int64_t n_vec) {
float s = *scale_ptr;
if (s == 1.0f) return;
int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
if (i >= n_vec) return;
Vec8BF16 v;
v.u4 = ld_cs_u4(data + (i << 3));
#pragma unroll
for (int j = 0; j < 4; ++j) {
    float2 f = __bfloat1622float2(v.b2[j]);
    v.b2[j] = __floats2bfloat162_rn(f.x * s, f.y * s);
}
reinterpret_cast<uint4*>(data)[i] = v.u4;
}
__global__ __launch_bounds__(256, 4) void sm90_scatter_scale_bf16_vec8_kernel(const __nv_bfloat16* __restrict__ src,
        const int64_t* __restrict__ idx, const float* __restrict__ scale_ptr, __nv_bfloat16* __restrict__ dst, int64_t
        n_active, int64_t H) {
int64_t row = static_cast<int64_t>(blockIdx.x);
if (row >= n_active) return;
int64_t dst_row = idx[row];
float s = *scale_ptr;
int64_t h8 = H >> 3;
const uint4* sp = reinterpret_cast<const uint4*>(src + row * H);
uint4* dp = reinterpret_cast<uint4*>(dst + dst_row * H);
for (int64_t j = threadIdx.x; j < h8; j += 256) {
    Vec8BF16 v;
    v.u4 = sp[j];
#pragma unroll
for (int k = 0; k < 4; ++k) {
    float2 f = __bfloat1622float2(v.b2[k]);
    v.b2[k] = __floats2bfloat162_rn(f.x * s, f.y * s);
}
dp[j] = v.u4;
}
}
__global__ __launch_bounds__(256, 4) void sm90_relu2_fwd_bf16_vec8_kernel( const __nv_bfloat16* __restrict__ x,
        __nv_bfloat16* __restrict__ y, int64_t n_vec ) {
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
__global__ __launch_bounds__(256, 4) void sm90_relu2_bwd_bf16_vec8_kernel( const __nv_bfloat16* __restrict__ dy, const
        __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ dx, int64_t n_vec ) {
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
__global__ __launch_bounds__(256, 4) void sm90_relu2_bwd_and_recompute_fwd_bf16_vec8_kernel( const __nv_bfloat16*
        __restrict__ dy, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ dx, __nv_bfloat16*
        __restrict__ y_out, int64_t n_vec ) {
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
__global__ __launch_bounds__(256, 4) void sm90_moe_gather_permute_bf16_vec8_kernel( const __nv_bfloat16* __restrict__
        tokens, const int64_t* __restrict__ token_idx, __nv_bfloat16* __restrict__ out, int64_t n_sorted, int64_t H,
        int64_t tok_stride ) {
int64_t row = static_cast<int64_t>(blockIdx.x);
if (row >= n_sorted) return;
int64_t src_row = token_idx[row];
int64_t n_vec = H >> 3;
const __nv_bfloat16* src_p = tokens + src_row * tok_stride;
__nv_bfloat16* dst_p = out + row * H;
for (int64_t c = threadIdx.x; c < n_vec; c += 256) {
    st_cs_u4(dst_p + (c << 3), ld_cs_u4(src_p + (c << 3)));
}
}
template <typename WType> __global__ __launch_bounds__(256, 4) void sm90_moe_gather_reduce_bf16_vec8_kernel( const
        __nv_bfloat16* __restrict__ src, const int64_t* __restrict__ inv_map, const WType* __restrict__ weight, const
        __nv_bfloat16* __restrict__ residual, __nv_bfloat16* __restrict__ out, int64_t n_out, int64_t n_src, int64_t H,
        int top_k, bool has_weight, bool has_residual ) {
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
        a0 += f0.x * wv;
        a1 += f0.y * wv;
        a2 += f1.x * wv;
        a3 += f1.y * wv;
        a4 += f2.x * wv;
        a5 += f2.y * wv;
        a6 += f3.x * wv;
        a7 += f3.y * wv;
    }
    Vec8BF16 ov;
    ov.b2[0] = __floats2bfloat162_rn(a0, a1);
    ov.b2[1] = __floats2bfloat162_rn(a2, a3);
    ov.b2[2] = __floats2bfloat162_rn(a4, a5);
    ov.b2[3] = __floats2bfloat162_rn(a6, a7);
    if (has_residual) {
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
template <typename WType> __global__ __launch_bounds__(256, 4) void sm90_moe_weighted_unpermute_bwd_bf16_vec8_kernel(
        const __nv_bfloat16* __restrict__ grad_out, const __nv_bfloat16* __restrict__ expert_out, const WType*
        __restrict__ weight, const int64_t* __restrict__ token_idx, __nv_bfloat16* __restrict__ grad_expert, float*
        __restrict__ grad_weight, int64_t n_sorted, int64_t H, int64_t grad_out_stride, bool weight_grad ) {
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
        dot += g0.x * y0.x + g0.y * y0.y + g1.x * y1.x + g1.y * y1.y + g2.x * y2.x + g2.y * y2.y + g3.x * y3.x + g3.y *
                y3.y;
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
__global__ __launch_bounds__(64, 4) void sm90_moe_route_hist_kernel( const int64_t* __restrict__ experts, int32_t*
        __restrict__ hist, int64_t n_rows, int num_local, int top_k ) {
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
__global__ __launch_bounds__(256, 1) void sm90_moe_route_scan_kernel( const int32_t* __restrict__ hist, int32_t*
        __restrict__ offs, int32_t* __restrict__ shift, int32_t* __restrict__ ok_out, int64_t n_blocks, int num_local,
        int64_t n_valid ) {
int e = threadIdx.x;
int32_t tot = 0;
if (e < num_local) {
    for (int64_t b = 0; b < n_blocks; ++b) {
        tot += hist[b * num_local + e];
    }
}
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
template <typename WType> __global__ __launch_bounds__(64, 4) void sm90_moe_route_place_kernel( const int64_t*
        __restrict__ experts, const WType* __restrict__ weights, const int32_t* __restrict__ shift, int32_t*
        __restrict__ dest_out, int64_t* __restrict__ sorted_token_idx, WType* __restrict__ sorted_weights, int64_t*
        __restrict__ sorted_expert_ids, int64_t* __restrict__ inv_map, int64_t n_rows, int num_local, int top_k,
        int64_t n_valid ) {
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
template <typename WType> __global__ __launch_bounds__(256, 4) void sm90_moe_route_sort_bwd_kernel( const WType*
        __restrict__ sorted_weights_grad, const int32_t* __restrict__ dest, WType* __restrict__ weights_grad, int64_t
        n_slots, int64_t n_valid ) {
int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
if (i >= n_slots) return;
int32_t d = dest[i];
if (d >= 0 && static_cast<int64_t>(d) < n_valid) {
weights_grad[i] = sorted_weights_grad[d];
}
else {
if constexpr (std::is_same<WType, __nv_bfloat16>::value) {
    weights_grad[i] = __float2bfloat16(0.0f);
}
else {
    weights_grad[i] = static_cast<WType>(0.0f);
}
}
}
__global__ __launch_bounds__(128, 4) void sm90_moe_router_topk_sigmoid_fwd_kernel( const float* __restrict__ logits,
        const float* __restrict__ bias, int64_t* __restrict__ topk_indices, float* __restrict__ topk_weights, int64_t
        n_tokens, int num_experts, int top_k, bool has_bias, bool norm_topk_prob, float norm_eps, float scale ) {
__shared__ int s_ce[4][16];
__shared__ float s_cw[4][16];
int warp_in_blk = threadIdx.x >> 5;
int lane = threadIdx.x & 31;
int64_t tok = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_blk;
if (tok >= n_tokens) return;
const float* lrow = logits + tok * num_experts;
float sc_reg[8];
float sel_reg[8];
int n_iters = (num_experts + 31) >> 5;
#pragma unroll
for (int it = 0; it < 8; ++it) {
    int e = (it << 5) + lane;
    if (it < n_iters && e < num_experts) {
        float lv = lrow[e];
        float s = exact_sigmoid(lv);
        sc_reg[it] = s;
        sel_reg[it] = has_bias ? (s + bias[e]) : s;
    }
    else {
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
__global__ __launch_bounds__(128, 4) void sm90_moe_router_topk_sigmoid_bwd_kernel( const float* __restrict__
        grad_weights, const float* __restrict__ logits, const int64_t* __restrict__ topk_indices, float* __restrict__
        grad_logits, int64_t n_tokens, int num_experts, int top_k, bool norm_topk_prob, float norm_eps, float scale ) {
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
}
else {
for (int k = 0; k < top_k; ++k) {
int64_t e = irow[k];
float sv = ptx_sigmoid_approx(lrow[e]);
float gv = grow[k] * scale;
glrow[e] = gv * sv * (1.0f - sv);
}
}
}
__global__ __launch_bounds__(128, 4) void sm90_moe_router_linear_bf16_to_fp32_fwd_kernel( const __nv_bfloat16*
        __restrict__ x, const __nv_bfloat16* __restrict__ w, float* __restrict__ out, int64_t T, int64_t H, int64_t E )
        {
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
auto dot8 = [](const uint4& wu, float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7) ->
        float {
Vec8BF16 wv;
wv.u4 = wu;
float2 f0 = __bfloat1622float2(wv.b2[0]);
float2 f1 = __bfloat1622float2(wv.b2[1]);
float2 f2 = __bfloat1622float2(wv.b2[2]);
float2 f3 = __bfloat1622float2(wv.b2[3]);
return fmaf(x0, f0.x, fmaf(x1, f0.y, fmaf(x2, f1.x, fmaf(x3, f1.y, fmaf(x4, f2.x, fmaf(x5, f2.y, fmaf(x6, f3.x, x7 *
        f3.y)))))));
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
    if (v0) op[0] = a0;
    if (v1) op[1] = a1;
    if (v2) op[2] = a2;
    if (v3) op[3] = a3;
    if (v4) op[4] = a4;
    if (v5) op[5] = a5;
    if (v6) op[6] = a6;
    if (v7) op[7] = a7;
}
}
__global__ __launch_bounds__(256, 4) void sm90_moe_router_linear_bwd_dx_bf16_kernel( const float* __restrict__
        grad_logits, const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ dx, int64_t T, int64_t H, int64_t
        E ) {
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
        a0 = fmaf(gv, f0.x, a0);
        a1 = fmaf(gv, f0.y, a1);
        a2 = fmaf(gv, f1.x, a2);
        a3 = fmaf(gv, f1.y, a3);
        a4 = fmaf(gv, f2.x, a4);
        a5 = fmaf(gv, f2.y, a5);
        a6 = fmaf(gv, f3.x, a6);
        a7 = fmaf(gv, f3.y, a7);
    }
    Vec8BF16 ov;
    ov.b2[0] = __floats2bfloat162_rn(a0, a1);
    ov.b2[1] = __floats2bfloat162_rn(a2, a3);
    ov.b2[2] = __floats2bfloat162_rn(a4, a5);
    ov.b2[3] = __floats2bfloat162_rn(a6, a7);
    dx_v[c] = ov.u4;
}
}
__global__ __launch_bounds__(128, 4) void sm90_moe_router_linear_bwd_dw_bf16_kernel( const float* __restrict__
        grad_logits, const __nv_bfloat16* __restrict__ x, float* __restrict__ dw_part, int64_t T, int64_t H, int64_t E,
        int64_t chunk_t, int num_parts ) {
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
    union {
        uint2 u2;
        __nv_bfloat162 b2[2];
    }
    xv;
    xv.u2 = reinterpret_cast<const uint2*>(x + t * H)[c4];
    float2 f0 = __bfloat1622float2(xv.b2[0]);
    float2 f1 = __bfloat1622float2(xv.b2[1]);
    a00 = fmaf(g0, f0.x, a00);
    a01 = fmaf(g0, f0.y, a01);
    a02 = fmaf(g0, f1.x, a02);
    a03 = fmaf(g0, f1.y, a03);
    a10 = fmaf(g1, f0.x, a10);
    a11 = fmaf(g1, f0.y, a11);
    a12 = fmaf(g1, f1.x, a12);
    a13 = fmaf(g1, f1.y, a13);
    a20 = fmaf(g2, f0.x, a20);
    a21 = fmaf(g2, f0.y, a21);
    a22 = fmaf(g2, f1.x, a22);
    a23 = fmaf(g2, f1.y, a23);
    a30 = fmaf(g3, f0.x, a30);
    a31 = fmaf(g3, f0.y, a31);
    a32 = fmaf(g3, f1.x, a32);
    a33 = fmaf(g3, f1.y, a33);
}
(void)n_vec4;
(void)num_parts;
int64_t p_base = static_cast<int64_t>(p) * E * H;
if (v0) {
    float* d = dw_part + p_base + (e0 + 0) * H + h0;
    d[0] = a00;
    d[1] = a01;
    d[2] = a02;
    d[3] = a03;
}
if (v1) {
    float* d = dw_part + p_base + (e0 + 1) * H + h0;
    d[0] = a10;
    d[1] = a11;
    d[2] = a12;
    d[3] = a13;
}
if (v2) {
    float* d = dw_part + p_base + (e0 + 2) * H + h0;
    d[0] = a20;
    d[1] = a21;
    d[2] = a22;
    d[3] = a23;
}
if (v3) {
    float* d = dw_part + p_base + (e0 + 3) * H + h0;
    d[0] = a30;
    d[1] = a31;
    d[2] = a32;
    d[3] = a33;
}
}
template <typename T> __global__ __launch_bounds__(256, 4) void sm90_moe_router_linear_reduce_dw_kernel( const float*
        __restrict__ dw_part, T* __restrict__ dw_out, int num_parts, int64_t total_eh ) {
int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
if (idx >= total_eh) return;
float s = 0.0f;
for (int p = 0; p < num_parts; ++p) {
    s += dw_part[static_cast<int64_t>(p) * total_eh + idx];
}
store_bf16_or_f32(dw_out, idx, s);
}
__device__ __forceinline__ uint2 ld_cs_u2(const void* p) {
uint2 v;
asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
return v;
}
__device__ __forceinline__ void philox4x32_10(uint32_t c0, uint32_t k0, uint32_t rnd[4]) {
uint32_t c1 = 0u, c2 = 0u, c3 = 0u, k1 = 0u;
#pragma unroll
 for (int r = 0; r < 10; ++r) {
     uint32_t hi0 = __umulhi(0xD2511F53u, c0), lo0 = 0xD2511F53u * c0;
     uint32_t hi1 = __umulhi(0xCD9E8D57u, c2), lo1 = 0xCD9E8D57u * c2;
     uint32_t nc0 = hi1 ^ c1 ^ k0, nc1 = lo1, nc2 = hi0 ^ c3 ^ k1, nc3 = lo0;
     c0 = nc0;
     c1 = nc1;
     c2 = nc2;
     c3 = nc3;
     k0 += 0x9E3779B9u;
     k1 += 0xBB67AE85u;
 }
 rnd[0] = c0;
 rnd[1] = c2;
 rnd[2] = c1;
 rnd[3] = c3;
 }
 __device__ __forceinline__ __nv_bfloat16 sr_bf16(float x, uint32_t noise) {
 return __float2bfloat16_rn(__uint_as_float((__float_as_uint(x) + noise) & 0xFFFF0000u));
 }
 __device__ __forceinline__ float ptx_div_full(float a, float b) {
 float r;
 asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
 return r;
 }
 __global__ __launch_bounds__(256, 4) void sm90_adamw_bf16_multi_kernel(const int64_t*
         __restrict__ meta, const float* __restrict__ hp, int n_tensors, int64_t total_blks, const float* __restrict__
         grad_scale_ptr, bool has_gs, const uint8_t* __restrict__ skip_ptr, bool has_skip) {
 if (has_skip && skip_ptr[0] != 0) return;
 float gs_val = has_gs ? grad_scale_ptr[0] : 1.0f;
 float gs_bf16 = has_gs ? __bfloat162float(__float2bfloat16_rn(gs_val)) : 1.0f;
 int64_t b0 = (total_blks * static_cast<int64_t>(blockIdx.x)) / static_cast<int64_t>(gridDim.x), b1 = (total_blks *
         static_cast<int64_t>(blockIdx.x + 1)) / static_cast<int64_t>(gridDim.x);
 if (b0 >= b1) return;
 int lo = 0, hi = n_tensors - 1;
 while (lo < hi) {
     int mid = (lo + hi + 1) >> 1;
     if (meta[mid * 7 + 5] <= b0) lo = mid;
     else hi = mid - 1;
 }
 int cur_t = lo;
 int64_t next_b = (cur_t + 1 < n_tensors) ? meta[(cur_t + 1) * 7 + 5] : total_blks;
 for (int64_t blk = b0; blk < b1; ++blk) {
     while (blk >= next_b && cur_t + 1 < n_tensors) {
         ++cur_t;
         next_b = (cur_t + 1 < n_tensors) ? meta[(cur_t + 1) * 7 + 5] : total_blks;
     }
     const int64_t* m = meta + cur_t * 7;
     int64_t numel = m[4], e0 = ((blk - m[5]) * 256 + threadIdx.x) * 8;
     if (e0 >= numel) continue;
     __nv_bfloat16* p_p = reinterpret_cast<__nv_bfloat16*>(m[0]);
     __nv_bfloat16* ea_p = reinterpret_cast<__nv_bfloat16*>(m[2]);
     __nv_bfloat16* easq_p = reinterpret_cast<__nv_bfloat16*>(m[3]);
     uint32_t seed = static_cast<uint32_t>(m[6] >> 1);
     bool g_f32 = (m[6] & 1) != 0;
     const float* h = hp + cur_t * 9;
     float b1_h = h[0], b2_h = h[1], step_sz = h[2], bc2_sqrt = h[3], eps = h[4], wd_f = h[5], om_b1 = h[6], om_b2 =
             h[7], g_div = h[8];
     uint32_t q0 = static_cast<uint32_t>(e0 >> 2);
     uint32_t rnd0[4], rnd1[4];
     philox4x32_10(q0, seed, rnd0);
     philox4x32_10(q0 + 1u, seed, rnd1);
     bool vec8_ok = (e0 + 8 <= numel) && (((m[0] | m[1] | m[2] | m[3]) & 15) == 0);
     if (vec8_ok) {
         union {
             uint4 u4;
             __nv_bfloat16 b[8];
         }
         vp, vg, vea, veasq;
         vp.u4 = ld_cs_u4(p_p + e0);
         vea.u4 = ld_cs_u4(ea_p + e0);
         veasq.u4 = ld_cs_u4(easq_p + e0);
         float gf[8];
         if (g_f32) {
             union {
                 uint4 u4;
                 float f[4];
             }
             g0, g1;
             g0.u4 = ld_cs_u4(reinterpret_cast<const float*>(m[1]) + e0);
             g1.u4 = ld_cs_u4(reinterpret_cast<const float*>(m[1]) + e0 + 4);
             gf[0] = g0.f[0];
             gf[1] = g0.f[1];
             gf[2] = g0.f[2];
             gf[3] = g0.f[3];
             gf[4] = g1.f[0];
             gf[5] = g1.f[1];
             gf[6] = g1.f[2];
             gf[7] = g1.f[3];
         }
         else {
             vg.u4 = ld_cs_u4(reinterpret_cast<const __nv_bfloat16*>(m[1]) + e0);
             gf[0] = __bfloat162float(vg.b[0]);
             gf[1] = __bfloat162float(vg.b[1]);
             gf[2] = __bfloat162float(vg.b[2]);
             gf[3] = __bfloat162float(vg.b[3]);
             gf[4] = __bfloat162float(vg.b[4]);
             gf[5] = __bfloat162float(vg.b[5]);
             gf[6] = __bfloat162float(vg.b[6]);
             gf[7] = __bfloat162float(vg.b[7]);
         }
#pragma unroll
     for (int k = 0; k < 8; ++k) {
         uint32_t rk = (k < 4) ? rnd0[k] : rnd1[k - 4];
         float gv = __fmul_rn(gf[k], g_div);
         if (has_gs) gv = g_f32 ? __fmul_rn(gv, gs_val) : __bfloat162float(__float2bfloat16_rn(__fmul_rn(gv, gs_bf16)));
         float eav = __fmaf_rn(om_b1, gv, __fmul_rn(b1_h, __bfloat162float(vea.b[k])));
         float easqv = __fmaf_rn(__fmul_rn(om_b2, gv), gv, __fmul_rn(b2_h, __bfloat162float(veasq.b[k])));
         vea.b[k] = __float2bfloat16_rn(eav);
         veasq.b[k] = sr_bf16(easqv, rk >> 16);
         float p_cur = __bfloat162float(vp.b[k]), pv;
         asm(
             "{\n"
             "  .reg .f32 sq, d0, dn, nm, st, nst;\n"
             "  sqrt.approx.ftz.f32 sq, %1;\n"
             "  div.full.f32 d0, sq, %2;\n"
             "  add.f32 dn, %3, d0;\n"
             "  mul.f32 nm, %4, %5;\n"
             "  div.full.f32 st, nm, dn;\n"
             "  neg.f32 nst, st;\n"
             "  fma.rn.f32 %0, %6, %7, nst;\n"
             "}\n"
             : "=f"(pv) : "f"(easqv), "f"(bc2_sqrt), "f"(eps), "f"(step_sz), "f"(eav), "f"(wd_f), "f"(p_cur)
         );
         vp.b[k] = sr_bf16(pv, rk & 0xFFFFu);
       }
       st_cs_u4(ea_p + e0, vea.u4);
       st_cs_u4(easq_p + e0, veasq.u4);
       st_cs_u4(p_p + e0, vp.u4);
       }
       else {
#pragma unroll
     for (int k = 0; k < 8; ++k) {
         int64_t idx = e0 + k;
         if (idx < numel) {
             uint32_t rk = (k < 4) ? rnd0[k] : rnd1[k - 4];
             float gv = __fmul_rn(g_f32 ? reinterpret_cast<const float*>(m[1])[idx] : __bfloat162float(
                     reinterpret_cast<const __nv_bfloat16*>(m[1])[idx]), g_div);
             if (has_gs) gv = g_f32 ? __fmul_rn(gv, gs_val) : __bfloat162float(__float2bfloat16_rn(
                     __fmul_rn(gv, gs_bf16)));
             float eav = __fmaf_rn(om_b1, gv, __fmul_rn(b1_h, __bfloat162float(ea_p[idx])));
             float easqv = __fmaf_rn(__fmul_rn(om_b2, gv), gv, __fmul_rn(b2_h, __bfloat162float(easq_p[idx])));
             ea_p[idx] = __float2bfloat16_rn(eav);
             easq_p[idx] = sr_bf16(easqv, rk >> 16);
             float p_cur = __bfloat162float(p_p[idx]), pv;
             asm(
                 "{\n"
                 "  .reg .f32 sq, d0, dn, nm, st, nst;\n"
                 "  sqrt.approx.ftz.f32 sq, %1;\n"
                 "  div.full.f32 d0, sq, %2;\n"
                 "  add.f32 dn, %3, d0;\n"
                 "  mul.f32 nm, %4, %5;\n"
                 "  div.full.f32 st, nm, dn;\n"
                 "  neg.f32 nst, st;\n"
                 "  fma.rn.f32 %0, %6, %7, nst;\n"
                 "}\n"
                 : "=f"(pv) : "f"(easqv), "f"(bc2_sqrt), "f"(eps), "f"(step_sz), "f"(eav), "f"(wd_f), "f"(p_cur)
             );
             p_p[idx] = sr_bf16(pv, rk & 0xFFFFu);
         }
     }
     }
     }
     }
     __global__ __launch_bounds__(256, 4) void sm90_grad_norm_sq_stage1_kernel(const int64_t* __restrict__ meta, int
             n_tensors, int64_t total_blks, double* __restrict__ partial) {
     int64_t b0 = (total_blks * static_cast<int64_t>(blockIdx.x)) / static_cast<int64_t>(gridDim.x), b1 = (total_blks *
             static_cast<int64_t>(blockIdx.x + 1)) / static_cast<int64_t>(gridDim.x);
     double acc = 0.0;
     if (b0 < b1) {
     int lo = 0, hi = n_tensors - 1;
     while (lo < hi) {
     int mid = (lo + hi + 1) >> 1;
     if (meta[mid * 4 + 2] <= b0) lo = mid;
     else hi = mid - 1;
     }
     int cur_t = lo;
     int64_t next_b = (cur_t + 1 < n_tensors) ? meta[(cur_t + 1) * 4 + 2] : total_blks;
     for (int64_t blk = b0; blk < b1; ++blk) {
     while (blk >= next_b && cur_t + 1 < n_tensors) {
         ++cur_t;
         next_b = (cur_t + 1 < n_tensors) ? meta[(cur_t + 1) * 4 + 2] : total_blks;
     }
     const int64_t* m = meta + cur_t * 4;
     int64_t ptr = m[0], numel = m[1], lblk = blk - m[2];
     if (m[3] != 0) {
         int64_t e0 = (lblk * 256 + threadIdx.x) * 4;
         if (e0 + 4 <= numel && (ptr & 15) == 0) {
             union {
                 uint4 u4;
                 float f[4];
             }
             v;
             v.u4 = ld_cs_u4(reinterpret_cast<const float*>(ptr) + e0);
             double d0 = v.f[0], d1 = v.f[1], d2 = v.f[2], d3 = v.f[3];
             acc += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
         }
         else {
             const float* fp = reinterpret_cast<const float*>(ptr);
             for (int k = 0; k < 4; ++k) if (e0 + k < numel) {
                 double x = fp[e0 + k];
                 acc += x * x;
             }
         }
     }
     else {
         int64_t e0 = (lblk * 256 + threadIdx.x) * 8;
         if (e0 + 8 <= numel && (ptr & 15) == 0) {
             Vec8BF16 v;
             v.u4 = ld_cs_u4(reinterpret_cast<const __nv_bfloat16*>(ptr) + e0);
#pragma unroll
         for (int k = 0; k < 4; ++k) {
             float2 f = __bfloat1622float2(v.b2[k]);
             double fx = f.x, fy = f.y;
             acc += fx * fx + fy * fy;
         }
         }
         else {
         const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(ptr);
         for (int k = 0; k < 8; ++k) if (e0 + k < numel) {
             double x = __bfloat162float(bp[e0 + k]);
             acc += x * x;
         }
         }
         }
         }
         }
         int wid = threadIdx.x >> 5, lid = threadIdx.x & 31;
         for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, off);
         __shared__ double s_w[8];
         if (lid == 0) s_w[wid] = acc;
         __syncthreads();
         if (wid == 0) {
         double ws = (lid < 8) ? s_w[lid] : 0.0;
         for (int off = 4; off > 0; off >>= 1) ws += __shfl_xor_sync(0xffffffff, ws, off);
         if (lid == 0) partial[blockIdx.x] = ws;
         }
         }
         __global__ __launch_bounds__(256, 1) void sm90_grad_norm_sq_stage2_kernel(const double* __restrict__ partial,
                 int n_ctas, float* __restrict__ out) {
         double acc = 0.0;
         for (int i = threadIdx.x; i < n_ctas; i += 256) acc += partial[i];
         int wid = threadIdx.x >> 5, lid = threadIdx.x & 31;
         for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, off);
         __shared__ double s_w[8];
         if (lid == 0) s_w[wid] = acc;
         __syncthreads();
         if (wid == 0) {
         double ws = (lid < 8) ? s_w[lid] : 0.0;
         for (int off = 4; off > 0; off >>= 1) ws += __shfl_xor_sync(0xffffffff, ws, off);
         if (lid == 0) out[0] = static_cast<float>(ws);
         }
         }
         template <bool W_F32> __global__ __launch_bounds__(256, 4) void sm90_rmsnorm_bf16_vec8_fwd_kernel(const
                 __nv_bfloat16* __restrict__ x, const void* __restrict__ w_raw, __nv_bfloat16* __restrict__ y, float*
                 __restrict__ rstd_out, int64_t n_rows, int64_t H, float eps) {
         int64_t row = static_cast<int64_t>(blockIdx.x);
         if (row >= n_rows) return;
         int tid = threadIdx.x, n_vec = static_cast<int>(H >> 3);
         const uint4* xp = reinterpret_cast<const uint4*>(x + row * H);
         uint4* yp = reinterpret_cast<uint4*>(y + row * H);
         Vec8BF16 x0, x1;
         float ss = 0.0f;
         bool has0 = (tid < n_vec), has1 = (tid + 256 < n_vec);
         if (has0) {
         x0.u4 = xp[tid];
#pragma unroll
   for (int k = 0; k < 4; ++k) {
       float2 f = __bfloat1622float2(x0.b2[k]);
       ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
   }
   }
   if (has1) {
   x1.u4 = xp[tid + 256];
#pragma unroll
   for (int k = 0; k < 4; ++k) {
       float2 f = __bfloat1622float2(x1.b2[k]);
       ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
   }
   }
   int wid = tid >> 5, lid = tid & 31;
   for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
   __shared__ float s_w[8];
   if (lid == 0) s_w[wid] = ss;
   __syncthreads();
   if (wid == 0) {
   float ws = (lid < 8) ? s_w[lid] : 0.0f;
   for (int off = 4; off > 0; off >>= 1) ws += __shfl_xor_sync(0xffffffff, ws, off);
   if (lid == 0) s_w[0] = rsqrtf(ws / static_cast<float>(H) + eps);
   }
   __syncthreads();
   float rstd = s_w[0];
   if (tid == 0) rstd_out[row] = rstd;
   auto apply_u4 = [&](const Vec8BF16& xv, int c) -> uint4 {
   Vec8BF16 yv;
   if constexpr (W_F32) {
       const float4* wf = reinterpret_cast<const float4*>(w_raw) + (c << 1);
       float4 wa = wf[0], wb = wf[1];
       float2 f0 = __bfloat1622float2(xv.b2[0]), f1 = __bfloat1622float2(xv.b2[1]), f2 = __bfloat1622float2(xv.b2[2]),
               f3 = __bfloat1622float2(xv.b2[3]);
       yv.b2[0] = __floats2bfloat162_rn(f0.x * rstd * wa.x, f0.y * rstd * wa.y);
       yv.b2[1] = __floats2bfloat162_rn(f1.x * rstd * wa.z, f1.y * rstd * wa.w);
       yv.b2[2] = __floats2bfloat162_rn(f2.x * rstd * wb.x, f2.y * rstd * wb.y);
       yv.b2[3] = __floats2bfloat162_rn(f3.x * rstd * wb.z, f3.y * rstd * wb.w);
   }
   else {
       Vec8BF16 wv;
       wv.u4 = reinterpret_cast<const uint4*>(w_raw)[c];
#pragma unroll
     for (int k = 0; k < 4; ++k) {
         float2 fx = __bfloat1622float2(xv.b2[k]), fw = __bfloat1622float2(wv.b2[k]);
         yv.b2[k] = __floats2bfloat162_rn(fx.x * rstd * fw.x, fx.y * rstd * fw.y);
     }
     }
     return yv.u4;
     };
     if (has0) yp[tid] = apply_u4(x0, tid);
     if (has1) yp[tid + 256] = apply_u4(x1, tid + 256);
     }
     template <bool W_F32> __global__ __launch_bounds__(256, 2) void sm90_rmsnorm_bf16_vec8_bwd_kernel(const
             __nv_bfloat16* __restrict__ dy, const __nv_bfloat16* __restrict__ x, const void* __restrict__ w_raw, const
             float* __restrict__ rstd_in, __nv_bfloat16* __restrict__ dx, float* __restrict__ dw_part, int64_t n_rows,
             int64_t H, int num_progs) {
     int tid = threadIdx.x, n_vec = static_cast<int>(H >> 3), wid = tid >> 5, lid = tid & 31;
     bool has0 = (tid < n_vec), has1 = (tid + 256 < n_vec);
     float w0[8] = {}, w1[8] = {}, dw0[8] = {}, dw1[8] = {};
#define _LD_RMSW(C, ARR) { if constexpr (W_F32) { const float4* wf = reinterpret_cast<const float4*>(w_raw) + ((C) << 1); float4 a = wf[0], b = wf[1]; ARR[0]=a.x; ARR[1]=a.y; ARR[2]=a.z; ARR[3]=a.w; ARR[4]=b.x; ARR[5]=b.y; ARR[6]=b.z; ARR[7]=b.w; } else { Vec8BF16 wv; wv.u4 = reinterpret_cast<const uint4*>(w_raw)[C]; float2 f0=__bfloat1622float2(wv.b2[0]), f1=__bfloat1622float2(wv.b2[1]), f2=__bfloat1622float2(wv.b2[2]), f3=__bfloat1622float2(wv.b2[3]); ARR[0]=f0.x; ARR[1]=f0.y; ARR[2]=f1.x; ARR[3]=f1.y; ARR[4]=f2.x; ARR[5]=f2.y; ARR[6]=f3.x; ARR[7]=f3.y; } }
 if (has0) _LD_RMSW(tid, w0); if (has1) _LD_RMSW(tid + 256, w1);
#undef _LD_RMSW
 float inv_H = 1.0f / static_cast<float>(H);
 __shared__ float s_w[8];
 for (int64_t row = blockIdx.x; row < n_rows; row += num_progs) {
     float rstd = rstd_in[row];
     const uint4* xp = reinterpret_cast<const uint4*>(x + row * H);
     const uint4* dyp = reinterpret_cast<const uint4*>(dy + row * H);
     uint4* dxp = reinterpret_cast<uint4*>(dx + row * H);
     Vec8BF16 x0, g0, x1, g1;
     float dot = 0.0f;
     if (has0) {
         x0.u4 = xp[tid];
         g0.u4 = dyp[tid];
#pragma unroll
     for (int k = 0; k < 4; ++k) {
         float2 fx = __bfloat1622float2(x0.b2[k]), fg = __bfloat1622float2(g0.b2[k]);
         dot = fmaf(fg.x * w0[2*k], fx.x, fmaf(fg.y * w0[2*k+1], fx.y, dot));
     }
     }
     if (has1) {
     x1.u4 = xp[tid + 256];
     g1.u4 = dyp[tid + 256];
#pragma unroll
     for (int k = 0; k < 4; ++k) {
         float2 fx = __bfloat1622float2(x1.b2[k]), fg = __bfloat1622float2(g1.b2[k]);
         dot = fmaf(fg.x * w1[2*k], fx.x, fmaf(fg.y * w1[2*k+1], fx.y, dot));
     }
     }
     for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, off);
     if (lid == 0) s_w[wid] = dot;
     __syncthreads();
     if (wid == 0) {
     float ws = (lid < 8) ? s_w[lid] : 0.0f;
     for (int off = 4; off > 0; off >>= 1) ws += __shfl_xor_sync(0xffffffff, ws, off);
     if (lid == 0) s_w[0] = ws * rstd * rstd * inv_H;
     }
     __syncthreads();
     float c_dot = s_w[0];
     if (has0) {
     Vec8BF16 dv;
#pragma unroll
     for (int k = 0; k < 4; ++k) {
         float2 fx = __bfloat1622float2(x0.b2[k]), fg = __bfloat1622float2(g0.b2[k]);
         dw0[2*k] = fmaf(fg.x * rstd, fx.x, dw0[2*k]);
         dw0[2*k+1] = fmaf(fg.y * rstd, fx.y, dw0[2*k+1]);
         dv.b2[k] = __floats2bfloat162_rn(rstd * (fg.x * w0[2*k] - fx.x * c_dot), rstd * (fg.y * w0[2*k+1] - fx.y *
                 c_dot));
     }
     dxp[tid] = dv.u4;
     }
     if (has1) {
     Vec8BF16 dv;
#pragma unroll
     for (int k = 0; k < 4; ++k) {
         float2 fx = __bfloat1622float2(x1.b2[k]), fg = __bfloat1622float2(g1.b2[k]);
         dw1[2*k] = fmaf(fg.x * rstd, fx.x, dw1[2*k]);
         dw1[2*k+1] = fmaf(fg.y * rstd, fx.y, dw1[2*k+1]);
         dv.b2[k] = __floats2bfloat162_rn(rstd * (fg.x * w1[2*k] - fx.x * c_dot), rstd * (fg.y * w1[2*k+1] - fx.y *
                 c_dot));
     }
     dxp[tid + 256] = dv.u4;
     }
     __syncthreads();
     }
     float4* dwp = reinterpret_cast<float4*>(dw_part + static_cast<int64_t>(blockIdx.x) * H);
     if (has0) {
     dwp[tid << 1] = make_float4(dw0[0], dw0[1], dw0[2], dw0[3]);
     dwp[(tid << 1) + 1] = make_float4(dw0[4], dw0[5], dw0[6], dw0[7]);
     }
     if (has1) {
     dwp[(tid + 256) << 1] = make_float4(dw1[0], dw1[1], dw1[2], dw1[3]);
     dwp[((tid + 256) << 1) + 1] = make_float4(dw1[4], dw1[5], dw1[6], dw1[7]);
     }
     }
     static inline void set_smem_attr(const void* func, int smem_bytes) {
     TORCH_CHECK(smem_bytes <= kMaxDynamicSmem, "SMEM budget exceeds Hopper 228 KB ceiling: ", smem_bytes);
     if (smem_bytes > 49152) {
     cudaFuncSetAttribute(func, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
     }
     }
     }
     std::vector<torch::Tensor> sm90_ssd_fwd( torch::Tensor x, torch::Tensor dt, torch::Tensor A, torch::Tensor B,
             torch::Tensor C, torch::Tensor D, torch::Tensor dt_bias, torch::Tensor init_states, torch::Tensor seq_idx,
             int64_t chunk_size, bool has_dt_bias, bool has_init, bool has_seq_idx, bool dt_softplus, double dt_min,
             double dt_max, bool return_final_states, bool states_bf16, bool a_is_log ) {
     c10::cuda::CUDAGuard guard(x.device());
     cudaStream_t stream = at::cuda::getCurrentCUDAStream();
     (void)states_bf16;
     int64_t B_sz = x.size(0), L = x.size(1), H = x.size(2), P = x.size(3), G = B.size(2), N = B.size(3);
     int Q = static_cast<int>(chunk_size);
     int64_t n_chunks = (L + Q - 1) / Q, PN = P * N;
     TORCH_CHECK(x.scalar_type() == at::kBFloat16 && N == 128 && P <= 64 && Q <= 128 && (PN & 7) == 0,
             "BF16 N=128 P<=64 Q<=128 required");
     TORCH_CHECK(x.stride(3) == 1 && B.stride(3) == 1 && C.stride(3) == 1, "Last dim of X, B, C must be contiguous.");
     auto f32_opts = x.options().dtype(torch::kFloat32), bf16_opts = x.options().dtype(torch::kBFloat16);
     torch::Tensor dt_proc = torch::empty({B_sz, L, H}, f32_opts), dA_cs = torch::empty({B_sz, H, n_chunks, Q},
             f32_opts);
     torch::Tensor A_f32 = A.to(torch::kFloat32).contiguous(), D_f32 = D.to(torch::kFloat32).contiguous();
     torch::Tensor bias_f32 = has_dt_bias ? dt_bias.to(torch::kFloat32).contiguous() : torch::empty({1}, f32_opts);
     torch::Tensor seq_i32 = has_seq_idx ? seq_idx.to(torch::kInt32).contiguous() : torch::empty({1}, x.options(
             ).dtype(torch::kInt32));
     torch::Tensor init_f32 = has_init ? init_states.to(torch::kFloat32).contiguous() : torch::empty({1}, f32_opts);
     torch::Tensor dt_b = (dt.scalar_type() == at::kBFloat16) ? dt : dt.to(torch::kBFloat16);
     dim3 grid_f1(static_cast<unsigned>(B_sz * H), static_cast<unsigned>(n_chunks));
     nem_sm90::sm90_ssd_f1_dt_cumsum_kernel<<<grid_f1, 128, 0, stream>>>( reinterpret_cast<const __nv_bfloat16*>(
             dt_b.data_ptr()), bias_f32.data_ptr<float>(), A_f32.data_ptr<float>(), dt_proc.data_ptr<float>(),
             dA_cs.data_ptr<float>(), dt_b.stride(0), dt_b.stride(1), dt_b.stride(2), B_sz, L, H, n_chunks, Q,
             static_cast<float>(dt_min), static_cast<float>(dt_max), has_dt_bias, dt_softplus, a_is_log );
     torch::Tensor states = torch::empty({B_sz, n_chunks, H, P, N}, bf16_opts);
     torch::Tensor final_st = return_final_states ? torch::empty({B_sz, H, P, N}, f32_opts) : torch::empty({1},
             f32_opts);
     torch::Tensor cb_shared = torch::empty({B_sz, n_chunks, G, Q, Q}, bf16_opts);
     torch::Tensor out = torch::empty({B_sz, L, H, P}, bf16_opts);
     int n_p_blks = static_cast<int>((P + 63) / 64), n_q_blks = (Q + 63) / 64, tri_z = (n_q_blks * (n_q_blks + 1)) / 2;
     int smem_f2 = 40960 + 512;
     nem_sm90::set_smem_attr(reinterpret_cast<const void*>(nem_sm90::sm90_ssd_f2_chunk_state_n128_wgmma_kernel),
             smem_f2);
     nem_sm90::sm90_ssd_f2_chunk_state_n128_wgmma_kernel<<<grid_f1, 128, smem_f2, stream>>>( reinterpret_cast<const
             __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(B.data_ptr()),
             dt_proc.data_ptr<float>(), dA_cs.data_ptr<float>(), seq_i32.data_ptr<int32_t>(),
             reinterpret_cast<__nv_bfloat16*>(states.data_ptr()), x.stride(0), x.stride(1), x.stride(2), B.stride(0),
             B.stride(1), B.stride(2), B_sz, L, H, G, P, n_chunks, Q, has_seq_idx );
     dim3 grid_f3(static_cast<unsigned>(B_sz * H), static_cast<unsigned>(((PN >> 3) + 127) / 128));
     nem_sm90::sm90_ssd_f3_state_passing_fwd_bf16_vec8_kernel<<<grid_f3, 128, 0, stream>>>(
             reinterpret_cast<__nv_bfloat16*>(states.data_ptr()), dA_cs.data_ptr<float>(), init_f32.data_ptr<float>(),
             final_st.data_ptr<float>(), seq_i32.data_ptr<int32_t>(), B_sz, L, H, PN, n_chunks, Q, has_init,
             return_final_states, has_seq_idx );
     dim3 grid_f35(static_cast<unsigned>(B_sz * G), static_cast<unsigned>(n_chunks), static_cast<unsigned>(tri_z));
     nem_sm90::sm90_ssd_f35_group_cb_wgmma_kernel<<<grid_f35, 128, 32768, stream>>>( reinterpret_cast<const
             __nv_bfloat16*>(C.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(B.data_ptr()),
             reinterpret_cast<__nv_bfloat16*>(cb_shared.data_ptr()), C.stride(0), C.stride(1), C.stride(2), B.stride(
             0), B.stride(1), B.stride(2), B_sz, L, G, N, n_chunks, Q );
     dim3 grid_f4(static_cast<unsigned>(B_sz * H), static_cast<unsigned>(n_chunks), static_cast<unsigned>(n_q_blks *
             n_p_blks));
     nem_sm90::sm90_ssd_f4_chunk_scan_wgmma_kernel<__nv_bfloat16, float><<<grid_f4, 128, 32768 + 1536, stream>>>(
             reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(
             cb_shared.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(C.data_ptr()), dt_proc.data_ptr<float>(),
             dA_cs.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(states.data_ptr()),
             D_f32.data_ptr<float>(), seq_i32.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
             x.stride(0), x.stride(1), x.stride(2), C.stride(0), C.stride(1), C.stride(2), B_sz, L, H, G, P, N,
             n_chunks, Q, has_init, has_seq_idx );
     return {out, final_st, dt_proc, dA_cs, states, cb_shared};
     }
     std::vector<torch::Tensor> sm90_ssd_bwd( torch::Tensor dout, torch::Tensor dfinal_state, torch::Tensor x,
             torch::Tensor dt_raw, torch::Tensor dt_proc, torch::Tensor A, torch::Tensor B, torch::Tensor C,
             torch::Tensor D, torch::Tensor dt_bias, torch::Tensor dA_cs, torch::Tensor states, torch::Tensor out,
             torch::Tensor cb_shared, torch::Tensor seq_idx, torch::Tensor dX_out, torch::Tensor dB_out, torch::Tensor
             dC_out, torch::Tensor ddt_out, int64_t chunk_size, bool has_dt_bias, bool has_init, bool has_dfinal, bool
             has_seq_idx, bool dt_softplus, double dt_min, double dt_max, bool a_is_log, bool need_param_grads ) {
     c10::cuda::CUDAGuard guard(x.device());
     cudaStream_t stream = at::cuda::getCurrentCUDAStream();
     (void)out;
     int64_t B_sz = x.size(0), L = x.size(1), H = x.size(2), P = x.size(3), G = B.size(2), N = B.size(3);
     int Q = static_cast<int>(chunk_size);
     int64_t n_chunks = (L + Q - 1) / Q, PN = P * N, num_pn_blks = ((PN >> 3) + 127) / 128;
     int n_n_blks = static_cast<int>((N + 63) / 64), num_k_blks = (Q + 63) / 64, tri_z = (num_k_blks * (num_k_blks +
             1)) / 2;
     auto f32_opts = x.options().dtype(torch::kFloat32), bf16_opts = x.options().dtype(torch::kBFloat16);
     torch::Tensor A_f32 = A.to(torch::kFloat32).contiguous(), D_f32 = D.to(torch::kFloat32).contiguous();
     torch::Tensor bias_f32 = has_dt_bias ? dt_bias.to(torch::kFloat32).contiguous() : torch::empty({1}, f32_opts);
     torch::Tensor seq_i32 = has_seq_idx ? seq_idx.to(torch::kInt32).contiguous() : torch::empty({1}, x.options(
             ).dtype(torch::kInt32));
     torch::Tensor dfin_f32 = has_dfinal ? dfinal_state.to(torch::kFloat32).contiguous() : torch::empty({1}, f32_opts);
     torch::Tensor dstates = torch::empty({B_sz, n_chunks, H, P, N}, bf16_opts);
     torch::Tensor dinit = has_init ? torch::empty({B_sz, H, P, N}, f32_opts) : torch::empty({1}, f32_opts);
     torch::Tensor ddA_last_part = torch::empty({B_sz, H, n_chunks, num_pn_blks}, f32_opts);
     torch::Tensor ddt_x = torch::empty({B_sz, H, n_chunks, Q}, f32_opts), ddA_cs = torch::empty({B_sz, H, n_chunks,
             Q}, f32_opts);
     torch::Tensor dD_part = torch::empty({B_sz, H, n_chunks, num_k_blks}, f32_opts), ddA_cs_last_part = torch::empty(
             {B_sz, H, n_chunks, num_k_blks}, f32_opts);
     torch::Tensor dCB = torch::empty({B_sz, n_chunks, G, Q, Q}, bf16_opts);
     torch::Tensor ddA_intra_row = torch::empty({B_sz, H, n_chunks, tri_z, 64}, f32_opts), ddA_intra_col =
             torch::empty({B_sz, H, n_chunks, tri_z, 64}, f32_opts);
     torch::Tensor dA_part = torch::empty({B_sz, H, n_chunks}, f32_opts), dbias_part = torch::empty({B_sz, H,
             n_chunks}, f32_opts);
     torch::Tensor dA_out = torch::empty({H}, f32_opts), dbias_out = has_dt_bias ? torch::empty({H}, f32_opts) :
             torch::empty({1}, f32_opts), dD_out = torch::empty({H}, f32_opts);
     dim3 grid_bhc(static_cast<unsigned>(B_sz * H), static_cast<unsigned>(n_chunks));
     int smem_b1 = 40960 + 512;
     nem_sm90::set_smem_attr(reinterpret_cast<const void*>(nem_sm90::sm90_ssd_b1_dprev_n128_wgmma_kernel), smem_b1);
     nem_sm90::sm90_ssd_b1_dprev_n128_wgmma_kernel<<<grid_bhc, 128, smem_b1, stream>>>( reinterpret_cast<const
             __nv_bfloat16*>(dout.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(C.data_ptr()),
             dA_cs.data_ptr<float>(), seq_i32.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(dstates.data_ptr(
             )), dout.stride(0), dout.stride(1), dout.stride(2), C.stride(0), C.stride(1), C.stride(2), B_sz, L, H, G,
             P, n_chunks, Q, has_seq_idx );
     dim3 grid_b2(static_cast<unsigned>(B_sz * H), static_cast<unsigned>(num_pn_blks));
     nem_sm90::sm90_ssd_b2_state_passing_bwd_bf16_vec8_kernel<<<grid_b2, 128, 0, stream>>>(
             reinterpret_cast<__nv_bfloat16*>(dstates.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(
             states.data_ptr()), dA_cs.data_ptr<float>(), dfin_f32.data_ptr<float>(), dinit.data_ptr<float>(),
             ddA_last_part.data_ptr<float>(), seq_i32.data_ptr<int32_t>(), B_sz, L, H, PN, n_chunks, num_pn_blks, Q,
             has_dfinal, has_init, has_seq_idx );
     dim3 grid_b3(static_cast<unsigned>(B_sz * H), static_cast<unsigned>(n_chunks), static_cast<unsigned>(num_k_blks));
     nem_sm90::sm90_ssd_b3_dx_ddt_wgmma_kernel<__nv_bfloat16, float><<<grid_b3, 128, 32768 + 2048, stream>>>(
             reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(B.data_ptr(
             )), reinterpret_cast<const __nv_bfloat16*>(C.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(
             cb_shared.data_ptr()), dt_proc.data_ptr<float>(), dA_cs.data_ptr<float>(), D_f32.data_ptr<float>(),
             reinterpret_cast<const __nv_bfloat16*>(dout.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(
             states.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(dstates.data_ptr()),
             seq_i32.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(dX_out.data_ptr()), ddt_x.data_ptr<float>(),
             ddA_cs.data_ptr<float>(), dD_part.data_ptr<float>(), ddA_cs_last_part.data_ptr<float>(), x.stride(0),
             x.stride(1), x.stride(2), B.stride(0), B.stride(1), B.stride(2), C.stride(0), C.stride(1), C.stride(2),
             dout.stride(0), dout.stride(1), dout.stride(2), dX_out.stride(0), dX_out.stride(1), dX_out.stride(2),
             B_sz, L, H, G, P, N, n_chunks, Q, num_k_blks, has_init, has_dfinal, has_seq_idx );
     dim3 grid_b4pre(static_cast<unsigned>(B_sz * G), static_cast<unsigned>(n_chunks), static_cast<unsigned>(tri_z));
     nem_sm90::sm90_ssd_b4pre_group_dcb_wgmma_kernel<<<grid_b4pre, 128, 32768 + 2560 + 8192, stream>>>(
             reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(
             dout.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(cb_shared.data_ptr()), dt_proc.data_ptr<float>(),
             dA_cs.data_ptr<float>(), seq_i32.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(dCB.data_ptr()),
             ddA_intra_row.data_ptr<float>(), ddA_intra_col.data_ptr<float>(), x.stride(0), x.stride(1), x.stride(2),
             dout.stride(0), dout.stride(1), dout.stride(2), B_sz, L, H, G, P, n_chunks, Q, tri_z, has_seq_idx );
     dim3 grid_b4(static_cast<unsigned>(B_sz * G), static_cast<unsigned>(n_chunks), static_cast<unsigned>(num_k_blks *
             n_n_blks));
     nem_sm90::sm90_ssd_b4a_dc_wgmma_kernel<__nv_bfloat16><<<grid_b4, 128, 32768 + 1024, stream>>>(
             reinterpret_cast<const __nv_bfloat16*>(B.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(
             dCB.data_ptr()), dA_cs.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(states.data_ptr()),
             reinterpret_cast<const __nv_bfloat16*>(dout.data_ptr()), seq_i32.data_ptr<int32_t>(),
             reinterpret_cast<__nv_bfloat16*>(dC_out.data_ptr()), B.stride(0), B.stride(1), B.stride(2), dout.stride(
             0), dout.stride(1), dout.stride(2), dC_out.stride(0), dC_out.stride(1), dC_out.stride(2), B_sz, L, H, G,
             P, N, n_chunks, Q, has_init, has_seq_idx );
     nem_sm90::sm90_ssd_b4b_db_wgmma_kernel<__nv_bfloat16><<<grid_b4, 128, 32768 + 1024, stream>>>(
             reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(C.data_ptr(
             )), reinterpret_cast<const __nv_bfloat16*>(dCB.data_ptr()), dt_proc.data_ptr<float>(),
             dA_cs.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(dstates.data_ptr()),
             seq_i32.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(dB_out.data_ptr()), x.stride(0), x.stride(
             1), x.stride(2), C.stride(0), C.stride(1), C.stride(2), dB_out.stride(0), dB_out.stride(1),
             dB_out.stride(2), B_sz, L, H, G, P, N, n_chunks, Q, num_k_blks, has_dfinal, has_seq_idx );
     torch::Tensor dt_rb = (dt_raw.scalar_type() == at::kBFloat16) ? dt_raw : dt_raw.to(torch::kBFloat16);
     torch::Tensor ddt_b = (ddt_out.scalar_type() == at::kBFloat16) ? ddt_out : torch::empty_like(dt_rb);
     nem_sm90::sm90_ssd_b5_rev_cumsum_dt_bwd_kernel<__nv_bfloat16, float, float><<<grid_bhc, 128, 0, stream>>>(
             ddA_cs.data_ptr<float>(), ddA_last_part.data_ptr<float>(), ddA_cs_last_part.data_ptr<float>(),
             ddA_intra_row.data_ptr<float>(), ddA_intra_col.data_ptr<float>(), ddt_x.data_ptr<float>(),
             reinterpret_cast<const __nv_bfloat16*>(dt_rb.data_ptr()), dt_proc.data_ptr<float>(),
             bias_f32.data_ptr<float>(), A_f32.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(ddt_b.data_ptr()),
             dbias_part.data_ptr<float>(), dA_part.data_ptr<float>(), dt_rb.stride(0), dt_rb.stride(1), dt_rb.stride(
             2), ddt_b.stride(0), ddt_b.stride(1), ddt_b.stride(2), B_sz, L, H, n_chunks, num_pn_blks, num_k_blks,
             tri_z, Q, static_cast<float>(dt_min), static_cast<float>(dt_max), has_dt_bias, dt_softplus, a_is_log );
     if (ddt_out.scalar_type() != at::kBFloat16) ddt_out.copy_(ddt_b);
     if (need_param_grads) {
     nem_sm90::sm90_ssd_b6_reduce_params_kernel<float><<<static_cast<unsigned>(H), 128, 0, stream>>>(
             dA_part.data_ptr<float>(), dbias_part.data_ptr<float>(), dD_part.data_ptr<float>(),
             A_f32.data_ptr<float>(), dA_out.data_ptr<float>(), dbias_out.data_ptr<float>(), dD_out.data_ptr<float>(),
             B_sz, H, n_chunks, num_k_blks, has_dt_bias, a_is_log );
     }
     return {dA_out, dD_out, dbias_out, dinit};
     }
torch::Tensor sm90_causal_conv1d_fwd(torch::Tensor x, torch::Tensor weight, torch::Tensor bias, torch::Tensor seq_idx,
        torch::Tensor out_mask, bool has_bias, bool has_seq_idx, bool has_mask, bool apply_silu) {
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t B_sz = x.size(0), D = x.size(1), L = x.size(2);
    torch::Tensor y_bld = torch::empty({B_sz, L, D}, x.options());
    if (B_sz == 0 || D == 0 || L == 0) return y_bld.transpose(1, 2);
    int tile_t = (L >= 16384) ? 256 : ((L >= 1024) ? 64 : ((L >= 512) ? 32 : 8)), num_t_blks = static_cast<int>((L +
            tile_t - 1) / tile_t);
    torch::Tensor seq_i32 = has_seq_idx ? seq_idx.to(torch::kInt32).contiguous() : torch::empty({1}, x.options(
            ).dtype(torch::kInt32));
    torch::Tensor om_u8 = has_mask ? out_mask.to(torch::kUInt8).contiguous() : torch::empty({1}, x.options().dtype(
            torch::kUInt8));
    torch::Tensor w_c = weight.to(torch::kBFloat16).reshape({D, 4}).contiguous();
    torch::Tensor b_c = has_bias ? bias.to(torch::kBFloat16).contiguous() : torch::empty({1}, x.options());
    bool v8_ok = ((D & 7) == 0) && ((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0) && ((x.stride(0) & 7) == 0)
            && ((x.stride(2) & 7) == 0);
    if (v8_ok) {
        dim3 grid_v8(static_cast<unsigned>(((D >> 3) + 127) / 128), static_cast<unsigned>(B_sz),
                static_cast<unsigned>(num_t_blks));
        nem_sm90::sm90_causal_conv1d_shift_fwd_bf16_vec8_kernel<<<grid_v8, 128, 0, stream>>>(   reinterpret_cast<const
                __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(w_c.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(b_c.data_ptr()), seq_i32.data_ptr<int32_t>(),
                om_u8.data_ptr<uint8_t>(),   reinterpret_cast<__nv_bfloat16*>(y_bld.data_ptr()), x.stride(0),
                x.stride(2), B_sz, D, L, tile_t, has_bias, has_seq_idx, has_mask, apply_silu );
    }
    else {
        TORCH_CHECK(false, "sm90_causal_conv1d_fwd requires D % 8 == 0");
    }
    return y_bld.transpose(1, 2);
}
std::vector<torch::Tensor> sm90_causal_conv1d_bwd( torch::Tensor dy, torch::Tensor x, torch::Tensor weight,
        torch::Tensor bias, torch::Tensor seq_idx, torch::Tensor out_mask, torch::Tensor dx_out, bool has_bias, bool
        has_seq_idx, bool has_mask, bool apply_silu, bool need_dw, bool need_db ) {
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t B_sz = x.size(0), D = x.size(1), L = x.size(2);
    if (B_sz == 0 || D == 0 || L == 0) {
        torch::Tensor dw_z = need_dw ? torch::zeros({D, 4}, weight.options()) : torch::empty({1}, weight.options());
        torch::Tensor db_z = (has_bias && need_db) ? torch::zeros({D}, bias.options()) : torch::empty({1}, x.options(
                ));
        return {dx_out, need_dw ? dw_z.view(weight.sizes()) : dw_z, db_z};
    }
    int tile_t = (L >= 16384) ? 256 : ((L >= 1024) ? 64 : ((L >= 512) ? 32 : 8)), num_t_blks = static_cast<int>((L +
            tile_t - 1) / tile_t);
    int64_t n_parts = B_sz * num_t_blks;
    auto f32_opts = x.options().dtype(torch::kFloat32);
    torch::Tensor dw_out = need_dw ? torch::empty({D, 4}, weight.options()) : torch::empty({1}, weight.options());
    torch::Tensor db_out = (has_bias && need_db) ? torch::empty({D}, bias.options()) : torch::empty({1}, x.options());
    torch::Tensor seq_i32 = has_seq_idx ? seq_idx.to(torch::kInt32).contiguous() : torch::empty({1}, x.options(
            ).dtype(torch::kInt32));
    torch::Tensor om_u8 = has_mask ? out_mask.to(torch::kUInt8).contiguous() : torch::empty({1}, x.options().dtype(
            torch::kUInt8));
    torch::Tensor dw_part = need_dw ? torch::empty({n_parts, D, 4}, f32_opts) : torch::empty({1}, f32_opts);
    torch::Tensor db_part = (has_bias && need_db) ? torch::empty({n_parts, D}, f32_opts) : torch::empty({1}, f32_opts);
    torch::Tensor dy_b = (dy.scalar_type() == at::kBFloat16) ? dy : dy.to(torch::kBFloat16);
    torch::Tensor w_c = weight.to(torch::kBFloat16).reshape({D, 4}).contiguous();
    torch::Tensor b_c = has_bias ? bias.to(torch::kBFloat16).contiguous() : torch::empty({1}, x.options());
    bool v8_ok = ((D & 7) == 0) && (((reinterpret_cast<uintptr_t>(dy_b.data_ptr()) | reinterpret_cast<uintptr_t>(
            x.data_ptr()) | reinterpret_cast<uintptr_t>(dx_out.data_ptr())) & 15) == 0) && (((dy_b.stride(0) |
            dy_b.stride(2) | x.stride(0) | x.stride(2) | dx_out.stride(0) | dx_out.stride(2)) & 7) == 0);
    if (v8_ok) {
        dim3 grid_v8(static_cast<unsigned>(((D >> 3) + 127) / 128), static_cast<unsigned>(B_sz),
                static_cast<unsigned>(num_t_blks));
        nem_sm90::sm90_causal_conv1d_shift_bwd_bf16_vec8_kernel<<<grid_v8, 128, 0, stream>>>(   reinterpret_cast<const
                __nv_bfloat16*>(dy_b.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w_c.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(
                b_c.data_ptr()),   seq_i32.data_ptr<int32_t>(), om_u8.data_ptr<uint8_t>(),
                reinterpret_cast<__nv_bfloat16*>(dx_out.data_ptr()),   dw_part.data_ptr<float>(),
                db_part.data_ptr<float>(), dy_b.stride(0), dy_b.stride(2), x.stride(0), x.stride(2),   dx_out.stride(
                0), dx_out.stride(2), B_sz, D, L, tile_t, num_t_blks, has_bias, has_seq_idx, has_mask, apply_silu,
                need_dw, need_db );
    }
    else {
        TORCH_CHECK(false, "sm90_causal_conv1d_bwd requires D % 8 == 0");
    }
    if (need_dw || (has_bias && need_db)) {
        dim3 gr(static_cast<unsigned>((D + 127) / 128));
        if (weight.scalar_type() == at::kBFloat16 && (!has_bias || bias.scalar_type() == at::kBFloat16)) {
            nem_sm90::sm90_causal_conv1d_reduce_dwdb_kernel<__nv_bfloat16><<<gr, 128, 0, stream>>>(
                    dw_part.data_ptr<float>(), db_part.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(
                    dw_out.data_ptr()), reinterpret_cast<__nv_bfloat16*>(db_out.data_ptr()), n_parts, D, 4, has_bias &&
                    need_db );
        }
        else {
            torch::Tensor dwf = torch::empty({D, 4}, f32_opts), dbf = (has_bias && need_db) ? torch::empty({D},
                    f32_opts) : torch::empty({1}, f32_opts);
            nem_sm90::sm90_causal_conv1d_reduce_dwdb_kernel<float><<<gr, 128, 0, stream>>>( dw_part.data_ptr<float>(),
                    db_part.data_ptr<float>(), dwf.data_ptr<float>(), dbf.data_ptr<float>(), n_parts, D, 4, has_bias &&
                    need_db );
            if (need_dw) dw_out.copy_(dwf);
            if (has_bias && need_db) db_out.copy_(dbf);
        }
    }
    return {dx_out, need_dw ? dw_out.view(weight.sizes()) : dw_out, db_out};
}
std::vector<torch::Tensor> sm90_rmsnorm_gated_fwd(torch::Tensor x, torch::Tensor gate, torch::Tensor weight, int64_t
        ngroups, double eps, bool has_gate, bool norm_before_gate) {
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t B_sz = x.size(0), S = x.size(1), D = x.size(2), n_rows = B_sz * S, group_size = D / ngroups;
    torch::Tensor y = torch::empty({B_sz, S, D}, x.options()), rstd = torch::empty({n_rows, ngroups}, x.options(
            ).dtype(torch::kFloat32));
    if (n_rows == 0 || D == 0) return {y, rstd};
    torch::Tensor g_b = (has_gate ? gate : x).to(torch::kBFloat16), w_c = weight.to(torch::kBFloat16).contiguous();
    const __nv_bfloat16 *xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), *gp = reinterpret_cast<const
            __nv_bfloat16*>(g_b.data_ptr()), *wp = reinterpret_cast<const __nv_bfloat16*>(w_c.data_ptr());
    __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
    bool use_g512 = (group_size == 512) && x.stride(2) == 1 && g_b.stride(2) == 1 && ((x.stride(0) & 7) == 0) && ((
            x.stride(1) & 7) == 0) && ((g_b.stride(0) & 7) == 0) && ((g_b.stride(1) & 7) == 0) && ((
            reinterpret_cast<uintptr_t>(xp) & 15) == 0) && ((reinterpret_cast<uintptr_t>(gp) & 15) == 0) && ((
            reinterpret_cast<uintptr_t>(wp) & 15) == 0) && ((reinterpret_cast<uintptr_t>(yp) & 15) == 0);
    if (use_g512) {
        dim3 grid_g512(static_cast<unsigned>(n_rows), static_cast<unsigned>(ngroups));
        nem_sm90::sm90_rmsnorm_gated_g512_fwd_bf16_kernel<<<grid_g512, 64, 0, stream>>>( xp, gp, wp, yp,
                rstd.data_ptr<float>(), n_rows, S, D, x.stride(0), x.stride(1), g_b.stride(0), g_b.stride(1),
                static_cast<float>(eps), has_gate, norm_before_gate );
    }
    else {
        TORCH_CHECK(false, "sm90_rmsnorm_gated_fwd requires group_size==512 16B-aligned BF16");
    }
    return {y, rstd};
}
std::vector<torch::Tensor> sm90_rmsnorm_gated_bwd( torch::Tensor dy, torch::Tensor x, torch::Tensor gate, torch::Tensor
        weight, torch::Tensor rstd, torch::Tensor dgate_out, int64_t ngroups, bool has_gate, bool norm_before_gate,
        bool need_dx, bool need_dgate, bool need_dw ) {
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t B_sz = x.size(0), S = x.size(1), D = x.size(2), n_rows = B_sz * S, group_size = D / ngroups;
    torch::Tensor dx = need_dx ? torch::empty({B_sz, S, D}, x.options()) : torch::empty({1}, x.options());
    torch::Tensor dw = need_dw ? torch::zeros({D}, weight.options()) : torch::empty({1}, weight.options());
    if (n_rows == 0 || D == 0) return {dx, dgate_out, dw};
    torch::Tensor dy_b = dy.to(torch::kBFloat16), g_b = (has_gate ? gate : x).to(torch::kBFloat16), w_c = weight.to(
            torch::kBFloat16).contiguous();
    torch::Tensor dg_ref = (has_gate && need_dgate) ? dgate_out : dx;
    torch::Tensor dg_b = (dg_ref.scalar_type() == at::kBFloat16) ? dg_ref : torch::empty({B_sz, S, D}, x.options());
    const __nv_bfloat16 *dyp = reinterpret_cast<const __nv_bfloat16*>(dy_b.data_ptr()), *xp = reinterpret_cast<const
            __nv_bfloat16*>(x.data_ptr()), *gp = reinterpret_cast<const __nv_bfloat16*>(g_b.data_ptr()), *wp =
            reinterpret_cast<const __nv_bfloat16*>(w_c.data_ptr());
    __nv_bfloat16 *dxp = reinterpret_cast<__nv_bfloat16*>(dx.data_ptr()), *dgp = reinterpret_cast<__nv_bfloat16*>(
            dg_b.data_ptr());
    bool use_g512 = (group_size == 512) && dy_b.stride(2) == 1 && x.stride(2) == 1 && g_b.stride(2) == 1 &&
            dg_b.stride(2) == 1 && ((dy_b.stride(0) & 7) == 0) && ((dy_b.stride(1) & 7) == 0) && ((x.stride(0) & 7) ==
            0) && ((x.stride(1) & 7) == 0) && ((g_b.stride(0) & 7) == 0) && ((g_b.stride(1) & 7) == 0) && ((
            dg_b.stride(0) & 7) == 0) && ((dg_b.stride(1) & 7) == 0) && ((reinterpret_cast<uintptr_t>(dyp) & 15) == 0)
            && ((reinterpret_cast<uintptr_t>(xp) & 15) == 0) && ((reinterpret_cast<uintptr_t>(gp) & 15) == 0) && ((
            reinterpret_cast<uintptr_t>(wp) & 15) == 0) && ((reinterpret_cast<uintptr_t>(dxp) & 15) == 0) && ((
            reinterpret_cast<uintptr_t>(dgp) & 15) == 0);
    int64_t num_row_progs = std::min(n_rows, std::max<int64_t>(1, ((use_g512 ? 1056 : 528) + ngroups - 1) / ngroups));
    torch::Tensor dw_part = need_dw ? torch::empty({num_row_progs, D}, x.options().dtype(torch::kFloat32)) :
            torch::empty({1}, x.options().dtype(torch::kFloat32));
    dim3 grid(static_cast<unsigned>(num_row_progs), static_cast<unsigned>(ngroups));
    if (use_g512) {
        nem_sm90::sm90_rmsnorm_gated_g512_bwd_bf16_kernel<<<grid, 64, 0, stream>>>( dyp, xp, gp, wp,
                rstd.data_ptr<float>(), dxp, dgp, dw_part.data_ptr<float>(), n_rows, S, D, num_row_progs, dy_b.stride(
                0), dy_b.stride(1), x.stride(0), x.stride(1), g_b.stride(0), g_b.stride(1), dg_b.stride(0),
                dg_b.stride(1), has_gate, norm_before_gate, need_dx, has_gate && need_dgate, need_dw );
    }
    else {
        TORCH_CHECK(false, "sm90_rmsnorm_gated_bwd requires group_size==512 16B-aligned BF16");
    }
    if (has_gate && need_dgate && dg_ref.scalar_type() != at::kBFloat16) dgate_out.copy_(dg_b);
    if (need_dw) {
        dim3 gr(static_cast<unsigned>((D + 127) / 128));
        if (weight.scalar_type() == at::kBFloat16) {
            nem_sm90::sm90_reduce_dw_rows_kernel<__nv_bfloat16><<<gr, 128, 0, stream>>>(dw_part.data_ptr<float>(),
                    reinterpret_cast<__nv_bfloat16*>(dw.data_ptr()), num_row_progs, D);
        }
        else {
            nem_sm90::sm90_reduce_dw_rows_kernel<float><<<gr, 128, 0, stream>>>(dw_part.data_ptr<float>(),
                    dw.data_ptr<float>(), num_row_progs, D);
        }
    }
    return {dx, dgate_out, dw};
}
void sm90_rowwise_softcap_ce_inplace(torch::Tensor logits, torch::Tensor targets, torch::Tensor loss_out, torch::Tensor
        correct_out, torch::Tensor row_scales, int64_t ignore_index, double softcap, bool has_softcap, bool
        has_row_scale, bool write_grad) {
    c10::cuda::CUDAGuard guard(logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t M = logits.size(0), V = logits.size(1);
    if (M == 0 || V == 0) return;
    torch::Tensor tgt = targets.to(torch::kInt64).contiguous();
    float cap_f = has_softcap ? static_cast<float>(softcap) : 1.0f, inv_cap_f = has_softcap ? (1.0f / cap_f) : 1.0f;
    const float* rs_ptr = has_row_scale ? row_scales.data_ptr<float>() : nullptr;
    if (logits.scalar_type() == at::kBFloat16) {
        __nv_bfloat16* lp = reinterpret_cast<__nv_bfloat16*>(logits.data_ptr());
        if (((V & 7) == 0) && ((reinterpret_cast<uintptr_t>(lp) & 15) == 0)) {
            nem_sm90::sm90_rowwise_softcap_ce_inplace_kernel<true, __nv_bfloat16><<<static_cast<unsigned>(M), 256, 0,
                    stream>>>(lp, tgt.data_ptr<int64_t>(), loss_out.data_ptr<float>(), correct_out.data_ptr<float>(),
                    rs_ptr, M, V, ignore_index, cap_f, inv_cap_f, has_softcap, has_row_scale, write_grad);
        }
        else {
            nem_sm90::sm90_rowwise_softcap_ce_inplace_kernel<false, __nv_bfloat16><<<static_cast<unsigned>(M), 256, 0,
                    stream>>>(lp, tgt.data_ptr<int64_t>(), loss_out.data_ptr<float>(), correct_out.data_ptr<float>(),
                    rs_ptr, M, V, ignore_index, cap_f, inv_cap_f, has_softcap, has_row_scale, write_grad);
        }
    }
    else {
        nem_sm90::sm90_rowwise_softcap_ce_inplace_kernel<false, float><<<static_cast<unsigned>(M), 256, 0, stream>>>(
                logits.data_ptr<float>(), tgt.data_ptr<int64_t>(), loss_out.data_ptr<float>(),
                correct_out.data_ptr<float>(), rs_ptr, M, V, ignore_index, cap_f, inv_cap_f, has_softcap,
                has_row_scale, write_grad);
    }
}
std::vector<torch::Tensor> sm90_compact_active_labels(torch::Tensor labels, int64_t ignore_index, int64_t vocab_size) {
    c10::cuda::CUDAGuard guard(labels.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor lc = labels.reshape({-1}).to(torch::kInt64).contiguous();
    int64_t n = lc.numel();
    auto i64_opts = lc.options(), i32_opts = lc.options().dtype(torch::kInt32);
    torch::Tensor active_idx = torch::empty({n}, i64_opts);
    torch::Tensor n_active = torch::zeros({1}, i32_opts);
    if (n == 0) return {active_idx, n_active};
    int64_t n_blocks = (n + 255) / 256;
    torch::Tensor b_cnt = torch::empty({n_blocks}, i32_opts), b_off = torch::empty({n_blocks}, i32_opts);
    nem_sm90::sm90_compact_count_kernel<<<static_cast<unsigned>(n_blocks), 256, 0, stream>>>(lc.data_ptr<int64_t>(),
            b_cnt.data_ptr<int32_t>(), n, ignore_index, vocab_size);
    nem_sm90::sm90_compact_scan_kernel<<<1, 256, 0, stream>>>(b_cnt.data_ptr<int32_t>(), b_off.data_ptr<int32_t>(),
            n_active.data_ptr<int32_t>(), n_blocks);
    nem_sm90::sm90_compact_place_kernel<<<static_cast<unsigned>(n_blocks), 256, 0, stream>>>(lc.data_ptr<int64_t>(),
            b_off.data_ptr<int32_t>(), active_idx.data_ptr<int64_t>(), n, ignore_index, vocab_size);
    return {active_idx, n_active};
}
void sm90_scale_inplace_bf16(torch::Tensor data, torch::Tensor scale) {
    c10::cuda::CUDAGuard guard(data.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int64_t n = data.numel();
    if (n == 0) return;
    int64_t n_vec = n >> 3;
    nem_sm90::sm90_scale_inplace_bf16_vec8_kernel<<<static_cast<unsigned>((n_vec + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(data.data_ptr()), scale.data_ptr<float>(), n_vec );
}
inline torch::Tensor align16_contig(const torch::Tensor& t) {
    return (!t.is_contiguous() || (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) != 0u) ? t.clone(
            at::MemoryFormat::Contiguous) : t;
}
torch::Tensor sm90_scatter_scale_bf16(torch::Tensor src, torch::Tensor idx, torch::Tensor scale, int64_t n_total) {
    c10::cuda::CUDAGuard guard(src.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    src = align16_contig(src);
    int64_t n_active = src.size(0), H = src.size(1);
    torch::Tensor dst = torch::zeros({n_total, H}, src.options());
    if (n_active == 0 || H == 0) return dst;
    nem_sm90::sm90_scatter_scale_bf16_vec8_kernel<<<static_cast<unsigned>(n_active), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(src.data_ptr()), idx.data_ptr<int64_t>(), scale.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(dst.data_ptr()), n_active, H );
    return dst;
}
torch::Tensor sm90_relu2_fwd(torch::Tensor x) {
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor xc = align16_contig(x), y = torch::empty_like(xc);
    int64_t n = xc.numel();
    if (n == 0) return y;
    int64_t n_vec = n >> 3;
    nem_sm90::sm90_relu2_fwd_bf16_vec8_kernel<<<static_cast<unsigned>((n_vec + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()), reinterpret_cast<__nv_bfloat16*>(y.data_ptr()),
            n_vec );
    return y;
}
torch::Tensor sm90_relu2_bwd(torch::Tensor dy, torch::Tensor x) {
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor dyb = align16_contig(dy.to(torch::kBFloat16)), xc = align16_contig(x), dx = torch::empty_like(xc);
    int64_t n = xc.numel();
    if (n == 0) return dx;
    int64_t n_vec = n >> 3;
    nem_sm90::sm90_relu2_bwd_bf16_vec8_kernel<<<static_cast<unsigned>((n_vec + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dyb.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(
            xc.data_ptr()), reinterpret_cast<__nv_bfloat16*>(dx.data_ptr()), n_vec );
    return dx;
}
std::vector<torch::Tensor> sm90_relu2_bwd_and_recompute_fwd(torch::Tensor dy, torch::Tensor x) {
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor dyb = align16_contig(dy.to(torch::kBFloat16)), xc = align16_contig(x), dx = torch::empty_like(xc), y =
            torch::empty_like(xc);
    int64_t n = xc.numel();
    if (n == 0) return {dx, y};
    int64_t n_vec = n >> 3;
    nem_sm90::sm90_relu2_bwd_and_recompute_fwd_bf16_vec8_kernel<<<static_cast<unsigned>((n_vec + 255) / 256), 256, 0,
            stream>>>( reinterpret_cast<const __nv_bfloat16*>(dyb.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(
            xc.data_ptr()), reinterpret_cast<__nv_bfloat16*>(dx.data_ptr()), reinterpret_cast<__nv_bfloat16*>(
            y.data_ptr()), n_vec );
    return {dx, y};
}
torch::Tensor sm90_moe_gather_permute_fwd(torch::Tensor tokens, torch::Tensor sorted_token_idx) {
    c10::cuda::CUDAGuard guard(tokens.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor tok = (tokens.stride(-1) == 1 && (tokens.stride(0) & 7) == 0 && (reinterpret_cast<uintptr_t>(
            tokens.data_ptr()) & 15u) == 0u) ? tokens : align16_contig(tokens);
    torch::Tensor idx = sorted_token_idx.to(torch::kInt64).contiguous();
    int64_t n_sorted = idx.size(0), H = tok.size(1);
    torch::Tensor out = torch::empty({n_sorted, H}, tok.options());
    if (n_sorted == 0 || H == 0) return out;
    nem_sm90::sm90_moe_gather_permute_bf16_vec8_kernel<<<static_cast<unsigned>(n_sorted), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(tok.data_ptr()), idx.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), n_sorted, H, tok.stride(0) );
    return out;
}
torch::Tensor sm90_moe_gather_reduce(torch::Tensor src, torch::Tensor inv_map, torch::Tensor weight, bool has_weight,
        torch::Tensor residual, bool has_residual) {
    c10::cuda::CUDAGuard guard(src.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor sc = align16_contig(src), im = inv_map.to(torch::kInt64).contiguous();
    int64_t n_out = im.size(0), n_src = sc.size(0), H = sc.size(1);
    int top_k = static_cast<int>(im.size(1));
    torch::Tensor out = torch::empty({n_out, H}, sc.options());
    if (n_out == 0 || H == 0) return out;
    torch::Tensor wc = has_weight ? weight.contiguous() : torch::empty({1}, sc.options().dtype(torch::kFloat32));
    bool w_bf16 = has_weight && (wc.scalar_type() == at::kBFloat16);
    torch::Tensor wf = (has_weight && !w_bf16) ? wc.to(torch::kFloat32).contiguous() : wc;
    torch::Tensor rc = has_residual ? align16_contig(residual.to(torch::kBFloat16)) : sc;
    const __nv_bfloat16 *sp = reinterpret_cast<const __nv_bfloat16*>(sc.data_ptr()), *rp = reinterpret_cast<const
            __nv_bfloat16*>(rc.data_ptr());
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    if (w_bf16) {
        nem_sm90::sm90_moe_gather_reduce_bf16_vec8_kernel<__nv_bfloat16><<<static_cast<unsigned>(n_out), 256, 0,
                stream>>>(sp, im.data_ptr<int64_t>(), reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()), rp, op,
                n_out, n_src, H, top_k, has_weight, has_residual);
    }
    else {
        nem_sm90::sm90_moe_gather_reduce_bf16_vec8_kernel<float><<<static_cast<unsigned>(n_out), 256, 0, stream>>>(sp,
                im.data_ptr<int64_t>(), wf.data_ptr<float>(), rp, op, n_out, n_src, H, top_k, has_weight,
                has_residual);
    }
    return out;
}
std::vector<torch::Tensor> sm90_moe_weighted_unpermute_bwd(torch::Tensor grad_out, torch::Tensor expert_out,
        torch::Tensor weight, torch::Tensor token_idx, bool weight_grad) {
    c10::cuda::CUDAGuard guard(grad_out.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor go = (grad_out.stride(-1) == 1 && (grad_out.stride(0) & 7) == 0 && (reinterpret_cast<uintptr_t>(
            grad_out.data_ptr()) & 15u) == 0u) ? grad_out : align16_contig(grad_out);
    torch::Tensor idx = token_idx.to(torch::kInt64).contiguous();
    int64_t n_sorted = idx.size(0), H = go.size(1), go_stride = go.stride(0);
    torch::Tensor grad_expert = torch::empty({n_sorted, H}, go.options());
    torch::Tensor grad_weight = torch::empty({weight_grad ? n_sorted : 0}, go.options().dtype(torch::kFloat32));
    if (n_sorted == 0 || H == 0) {
        if (weight_grad && n_sorted > 0) grad_weight.zero_();
        return {grad_expert, grad_weight};
    }
    torch::Tensor wc = weight.contiguous();
    bool w_bf16 = (wc.scalar_type() == at::kBFloat16);
    torch::Tensor wf = w_bf16 ? wc : wc.to(torch::kFloat32).contiguous();
    torch::Tensor eo = weight_grad ? align16_contig(expert_out.to(torch::kBFloat16)) : grad_expert;
    const __nv_bfloat16 *gop = reinterpret_cast<const __nv_bfloat16*>(go.data_ptr()), *eop = reinterpret_cast<const
            __nv_bfloat16*>(eo.data_ptr());
    __nv_bfloat16* gep = reinterpret_cast<__nv_bfloat16*>(grad_expert.data_ptr());
    if (w_bf16) {
        nem_sm90::sm90_moe_weighted_unpermute_bwd_bf16_vec8_kernel<__nv_bfloat16><<<static_cast<unsigned>(n_sorted),
                256, 0, stream>>>(gop, eop, reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()),
                idx.data_ptr<int64_t>(), gep, grad_weight.data_ptr<float>(), n_sorted, H, go_stride, weight_grad);
    }
    else {
        nem_sm90::sm90_moe_weighted_unpermute_bwd_bf16_vec8_kernel<float><<<static_cast<unsigned>(n_sorted), 256, 0,
                stream>>>(gop, eop, wf.data_ptr<float>(), idx.data_ptr<int64_t>(), gep, grad_weight.data_ptr<float>(),
                n_sorted, H, go_stride, weight_grad);
    }
    return {grad_expert, grad_weight};
}
std::vector<torch::Tensor> sm90_moe_route_sort( torch::Tensor experts, torch::Tensor weights, int64_t
        num_local_experts, int64_t n_valid ) {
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
    nem_sm90::sm90_moe_route_hist_kernel<<<static_cast<unsigned>(n_blocks), 64, 0, stream>>>( ec.data_ptr<int64_t>(),
            hist.data_ptr<int32_t>(), n_rows, num_local, top_k );
    nem_sm90::sm90_moe_route_scan_kernel<<<1, 256, 0, stream>>>( hist.data_ptr<int32_t>(), offs.data_ptr<int32_t>(),
            shift.data_ptr<int32_t>(), ok.data_ptr<int32_t>(), n_blocks, num_local, n_valid );
    if (wc.scalar_type() == at::kBFloat16) {
        nem_sm90::sm90_moe_route_place_kernel<__nv_bfloat16><<<static_cast<unsigned>(n_blocks), 64, 0, stream>>>(
                ec.data_ptr<int64_t>(), reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()),
                shift.data_ptr<int32_t>(), dest.data_ptr<int32_t>(), sorted_token_idx.data_ptr<int64_t>(),
                reinterpret_cast<__nv_bfloat16*>(sorted_weights.data_ptr()), sorted_expert_ids.data_ptr<int64_t>(),
                inv_map.data_ptr<int64_t>(), n_rows, num_local, top_k, n_valid );
    }
    else {
        torch::Tensor wf = (wc.scalar_type() == at::kFloat) ? wc : wc.to(torch::kFloat32);
        torch::Tensor swf = (wc.scalar_type() == at::kFloat) ? sorted_weights : torch::empty({n_valid}, wc.options(
                ).dtype(torch::kFloat32));
        nem_sm90::sm90_moe_route_place_kernel<float><<<static_cast<unsigned>(n_blocks), 64, 0, stream>>>(
                ec.data_ptr<int64_t>(), wf.data_ptr<float>(), shift.data_ptr<int32_t>(), dest.data_ptr<int32_t>(),
                sorted_token_idx.data_ptr<int64_t>(), swf.data_ptr<float>(), sorted_expert_ids.data_ptr<int64_t>(),
                inv_map.data_ptr<int64_t>(), n_rows, num_local, top_k, n_valid );
        if (wc.scalar_type() != at::kFloat) sorted_weights.copy_(swf);
    }
    return {sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, dest, ok};
}
torch::Tensor sm90_moe_route_sort_bwd( torch::Tensor sorted_weights_grad, torch::Tensor dest ) {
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
        nem_sm90::sm90_moe_route_sort_bwd_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>( reinterpret_cast<const
                __nv_bfloat16*>(swg.data_ptr()), dc.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(
                out.data_ptr()), n_slots, n_valid );
    }
    else {
        torch::Tensor swgf = (swg.scalar_type() == at::kFloat) ? swg : swg.to(torch::kFloat32);
        torch::Tensor outf = (swg.scalar_type() == at::kFloat) ? out : torch::empty({n_slots}, swg.options().dtype(
                torch::kFloat32));
        nem_sm90::sm90_moe_route_sort_bwd_kernel<float><<<grid, 256, 0, stream>>>( swgf.data_ptr<float>(),
                dc.data_ptr<int32_t>(), outf.data_ptr<float>(), n_slots, n_valid );
        if (swg.scalar_type() != at::kFloat) out.copy_(outf);
    }
    return out;
}
std::vector<torch::Tensor> sm90_moe_router_topk_sigmoid_fwd( torch::Tensor router_logits, torch::Tensor bias, bool
        has_bias, int64_t top_k, bool norm_topk_prob, double norm_eps, double routed_scaling_factor ) {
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
    nem_sm90::sm90_moe_router_topk_sigmoid_fwd_kernel<<<blocks, 128, 0, stream>>>( lf.data_ptr<float>(),
            bf.data_ptr<float>(), idx.data_ptr<int64_t>(), w.data_ptr<float>(), n_tokens, num_experts,
            static_cast<int>(top_k), has_bias, norm_topk_prob, static_cast<float>(norm_eps), static_cast<float>(
            routed_scaling_factor) );
    return {idx, w};
}
torch::Tensor sm90_moe_router_topk_sigmoid_bwd( torch::Tensor grad_weights, torch::Tensor router_logits, torch::Tensor
        topk_indices, bool norm_topk_prob, double norm_eps, double routed_scaling_factor ) {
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
    nem_sm90::sm90_moe_router_topk_sigmoid_bwd_kernel<<<blocks, 128, 0, stream>>>( gwf.data_ptr<float>(),
            lf.data_ptr<float>(), idx.data_ptr<int64_t>(), gl.data_ptr<float>(), n_tokens, num_experts, top_k,
            norm_topk_prob, static_cast<float>(norm_eps), static_cast<float>(routed_scaling_factor) );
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
    if (xc.scalar_type() == at::kBFloat16 && wc.scalar_type() == at::kBFloat16 && ((H & 7) == 0) && ((
            reinterpret_cast<uintptr_t>(xc.data_ptr()) & 15) == 0) && ((reinterpret_cast<uintptr_t>(wc.data_ptr()) &
            15) == 0)) {
        dim3 grid(static_cast<unsigned>((T + 3) / 4), static_cast<unsigned>((E + 7) / 8));
        nem_sm90::sm90_moe_router_linear_bf16_to_fp32_fwd_kernel<<<grid, 128, 0, stream>>>( reinterpret_cast<const
                __nv_bfloat16*>(xc.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()),
                out.data_ptr<float>(), T, H, E );
        return out;
    }
    return at::linear(xc.to(torch::kFloat32), wc.to(torch::kFloat32));
}
std::vector<torch::Tensor> sm90_moe_router_linear_bwd( torch::Tensor grad_logits, torch::Tensor x, torch::Tensor
        weight, bool need_dx, bool need_dw ) {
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
    bool fast_bf16 = (xc.scalar_type() == at::kBFloat16) && (wc.scalar_type() == at::kBFloat16) && ((H & 7) == 0) && (E
            <= 256) && ((reinterpret_cast<uintptr_t>(xc.data_ptr()) & 15) == 0)
&& ((reinterpret_cast<uintptr_t>(wc.data_ptr()) & 15) == 0);
if (need_dx) {
    if (fast_bf16 && ((reinterpret_cast<uintptr_t>(dx.data_ptr()) & 15) == 0)) {
        nem_sm90::sm90_moe_router_linear_bwd_dx_bf16_kernel<<<static_cast<unsigned>(T), 256, 0, stream>>>(
                gl.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(dx.data_ptr()), T, H, E );
    }
    else {
        dx = at::matmul(gl, wc.to(torch::kFloat32)).to(xc.scalar_type());
    }
}
if (need_dw) {
    if (fast_bf16) {
        int num_parts = static_cast<int>(std::min<int64_t>(16, (T + 255) / 256));
        if (num_parts < 1) num_parts = 1;
        int64_t chunk_t = (T + num_parts - 1) / num_parts;
        torch::Tensor dw_part = torch::empty({num_parts, E, H}, gl.options());
        dim3 grid_dw(static_cast<unsigned>(((H >> 2) + 127) / 128), static_cast<unsigned>((E + 3) / 4),
                static_cast<unsigned>(num_parts));
        nem_sm90::sm90_moe_router_linear_bwd_dw_bf16_kernel<<<grid_dw, 128, 0, stream>>>( gl.data_ptr<float>(),
                reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()), dw_part.data_ptr<float>(), T, H, E, chunk_t,
                num_parts );
        int64_t total_eh = E * H;
        unsigned gr = static_cast<unsigned>((total_eh + 255) / 256);
        nem_sm90::sm90_moe_router_linear_reduce_dw_kernel<__nv_bfloat16><<<gr, 256, 0, stream>>>(
                dw_part.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(dw.data_ptr()), num_parts, total_eh );
    }
    else {
        dw = at::matmul(gl.transpose(0, 1), xc.to(torch::kFloat32)).to(wc.scalar_type());
    }
}
return {dx, dw};
}
namespace {
struct DescSlot {
    int64_t* h_i64 = nullptr;
    int64_t* d_i64 = nullptr;
    size_t cap_i64 = 0;
    float* h_f32 = nullptr;
    float* d_f32 = nullptr;
    size_t cap_f32 = 0;
    cudaEvent_t ev = nullptr;
    bool used = false;
    void ensure(size_t ni, size_t nf) {
        if (!ev) cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
        if (used) {
            cudaEventSynchronize(ev);
            used = false;
        }
        if (ni > cap_i64) {
            if (h_i64) cudaFreeHost(h_i64);
            if (d_i64) cudaFree(d_i64);
            cap_i64 = std::max(ni, cap_i64 * 2 + 1024);
            cudaHostAlloc(&h_i64, cap_i64 * sizeof(int64_t), cudaHostAllocDefault);
            cudaMalloc(&d_i64, cap_i64 * sizeof(int64_t));
        }
        if (nf > cap_f32) {
            if (h_f32) cudaFreeHost(h_f32);
            if (d_f32) cudaFree(d_f32);
            cap_f32 = std::max(nf, cap_f32 * 2 + 1024);
            cudaHostAlloc(&h_f32, cap_f32 * sizeof(float), cudaHostAllocDefault);
            cudaMalloc(&d_f32, cap_f32 * sizeof(float));
        }
    }
};
struct DescRing {
    DescSlot s[2];
    int cur = 0;
    DescSlot& next() {
        int i = cur;
        cur ^= 1;
        return s[i];
    }
};
DescRing& get_ring(int dev, bool is_gn) {
    static DescRing rings[16][2];
    return rings[dev & 15][is_gn ? 1 : 0];
}
}
void sm90_adamw_bf16_multi_step(std::vector<torch::Tensor> p_list, std::vector<torch::Tensor> g_list,
        std::vector<torch::Tensor> ea_list, std::vector<torch::Tensor> easq_list, torch::Tensor seeds, torch::Tensor
        hparams, torch::Tensor grad_scale, bool has_grad_scale, torch::Tensor skip, bool has_skip) {
int n = static_cast<int>(p_list.size());
if (n == 0) return;
c10::cuda::CUDAGuard guard(p_list[0].device());
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
int dev = p_list[0].device().index();
int nsms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
DescSlot& sl = get_ring(dev, false).next();
sl.ensure(static_cast<size_t>(n) * 7, static_cast<size_t>(n) * 9);
int64_t* mp = sl.h_i64;
const int64_t* sp = seeds.data_ptr<int64_t>();
int64_t total_blks = 0;
for (int i = 0; i < n; ++i) {
    int64_t numel = p_list[i].numel();
    int64_t n_blks = (numel + 2047) >> 11;
    mp[i * 7 + 0] = reinterpret_cast<int64_t>(p_list[i].data_ptr());
    mp[i * 7 + 1] = reinterpret_cast<int64_t>(g_list[i].data_ptr());
    mp[i * 7 + 2] = reinterpret_cast<int64_t>(ea_list[i].data_ptr());
    mp[i * 7 + 3] = reinterpret_cast<int64_t>(easq_list[i].data_ptr());
    mp[i * 7 + 4] = numel;
    mp[i * 7 + 5] = total_blks;
    mp[i * 7 + 6] = (sp[i] << 1) | ((g_list[i].scalar_type() == at::kFloat) ? 1 : 0);
    total_blks += n_blks;
}
if (total_blks == 0) return;
torch::Tensor hp_c = hparams.to(torch::kCPU, torch::kFloat32).contiguous();
std::copy_n(hp_c.data_ptr<float>(), static_cast<size_t>(n) * 9, sl.h_f32);
cudaMemcpyAsync(sl.d_i64, sl.h_i64, static_cast<size_t>(n) * 7 * sizeof(int64_t), cudaMemcpyHostToDevice, stream);
cudaMemcpyAsync(sl.d_f32, sl.h_f32, static_cast<size_t>(n) * 9 * sizeof(float), cudaMemcpyHostToDevice, stream);
torch::Tensor gs_f = has_grad_scale ? grad_scale.to(torch::kFloat32).contiguous() : torch::empty({1},
        p_list[0].options().dtype(torch::kFloat32));
torch::Tensor sk_u = has_skip ? skip.to(torch::kUInt8).contiguous() : torch::empty({1}, p_list[0].options().dtype(
        torch::kUInt8));
unsigned grid = static_cast<unsigned>(std::min<int64_t>(total_blks, static_cast<int64_t>(nsms) * 8));
nem_sm90::sm90_adamw_bf16_multi_kernel<<<grid, 256, 0, stream>>>(sl.d_i64, sl.d_f32, n, total_blks,
        gs_f.data_ptr<float>(), has_grad_scale, sk_u.data_ptr<uint8_t>(), has_skip);
cudaEventRecord(sl.ev, stream);
sl.used = true;
}
torch::Tensor sm90_grad_norm_sq(std::vector<torch::Tensor> shards) {
int n = static_cast<int>(shards.size());
if (n == 0) return torch::zeros({}, torch::TensorOptions().dtype(torch::kFloat32));
c10::cuda::CUDAGuard guard(shards[0].device());
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
auto f32_opts = shards[0].options().dtype(torch::kFloat32);
auto f64_opts = shards[0].options().dtype(torch::kFloat64);
int dev = shards[0].device().index();
int nsms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
DescSlot& sl = get_ring(dev, true).next();
sl.ensure(static_cast<size_t>(n) * 4, 0);
int64_t* mp = sl.h_i64;
int64_t total_blks = 0;
int cnt = 0;
for (int i = 0; i < n; ++i) {
    int64_t numel = shards[i].numel();
    if (numel == 0) continue;
    bool is_f32 = (shards[i].scalar_type() == at::kFloat);
    int64_t n_blks = is_f32 ? ((numel + 1023) >> 10) : ((numel + 2047) >> 11);
    mp[cnt * 4 + 0] = reinterpret_cast<int64_t>(shards[i].data_ptr());
    mp[cnt * 4 + 1] = numel;
    mp[cnt * 4 + 2] = total_blks;
    mp[cnt * 4 + 3] = is_f32 ? 1 : 0;
    total_blks += n_blks;
    ++cnt;
}
if (total_blks == 0) return torch::zeros({}, f32_opts);
cudaMemcpyAsync(sl.d_i64, sl.h_i64, static_cast<size_t>(cnt) * 4 * sizeof(int64_t), cudaMemcpyHostToDevice, stream);
int n_ctas = static_cast<int>(std::min<int64_t>(total_blks, static_cast<int64_t>(nsms) * 4));
torch::Tensor partial = torch::empty({n_ctas}, f64_opts), out = torch::empty({}, f32_opts);
nem_sm90::sm90_grad_norm_sq_stage1_kernel<<<static_cast<unsigned>(n_ctas), 256, 0, stream>>>(sl.d_i64, cnt, total_blks,
        partial.data_ptr<double>());
nem_sm90::sm90_grad_norm_sq_stage2_kernel<<<1, 256, 0, stream>>>(partial.data_ptr<double>(), n_ctas,
        out.data_ptr<float>());
cudaEventRecord(sl.ev, stream);
sl.used = true;
return out;
}
std::vector<torch::Tensor> sm90_rmsnorm_bf16_fwd(torch::Tensor x, torch::Tensor w, double eps) {
c10::cuda::CUDAGuard guard(x.device());
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
torch::Tensor xc = x.contiguous(), wc = w.contiguous();
int64_t H = xc.size(-1);
TORCH_CHECK(H > 0 && H <= 4096 && (H & 7) == 0, "sm90_rmsnorm_bf16_fwd requires 0 < H <= 4096 and H % 8 == 0");
int64_t n_rows = xc.numel() / H;
torch::Tensor y = torch::empty_like(xc), rstd = torch::empty({n_rows}, xc.options().dtype(torch::kFloat32));
if (n_rows == 0) return {y, rstd};
if (wc.scalar_type() == at::kFloat) {
    nem_sm90::sm90_rmsnorm_bf16_vec8_fwd_kernel<true><<<static_cast<unsigned>(n_rows), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()), wc.data_ptr(), reinterpret_cast<__nv_bfloat16*>(
            y.data_ptr()), rstd.data_ptr<float>(), n_rows, H, static_cast<float>(eps));
}
else {
    nem_sm90::sm90_rmsnorm_bf16_vec8_fwd_kernel<false><<<static_cast<unsigned>(n_rows), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr()), wc.data_ptr(), reinterpret_cast<__nv_bfloat16*>(
            y.data_ptr()), rstd.data_ptr<float>(), n_rows, H, static_cast<float>(eps));
}
return {y, rstd};
}
std::vector<torch::Tensor> sm90_rmsnorm_bf16_bwd(torch::Tensor dy, torch::Tensor x, torch::Tensor w, torch::Tensor
        rstd) {
c10::cuda::CUDAGuard guard(x.device());
cudaStream_t stream = at::cuda::getCurrentCUDAStream();
torch::Tensor dyc = dy.contiguous(), xc = x.contiguous(), wc = w.contiguous(), rc = rstd.contiguous();
int64_t H = xc.size(-1);
TORCH_CHECK(H > 0 && H <= 4096 && (H & 7) == 0, "sm90_rmsnorm_bf16_bwd requires 0 < H <= 4096 and H % 8 == 0");
int64_t n_rows = xc.numel() / H;
torch::Tensor dx = torch::empty_like(xc), dw = torch::empty_like(wc);
if (n_rows == 0) {
    dw.zero_();
    return {dx, dw};
}
int nsms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
int num_progs = static_cast<int>(std::min<int64_t>(n_rows, static_cast<int64_t>(nsms) * 2));
torch::Tensor dw_part = torch::empty({num_progs, H}, xc.options().dtype(torch::kFloat32));
if (wc.scalar_type() == at::kFloat) {
    nem_sm90::sm90_rmsnorm_bf16_vec8_bwd_kernel<true><<<static_cast<unsigned>(num_progs), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dyc.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(
            xc.data_ptr()), wc.data_ptr(), rc.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(dx.data_ptr()),
            dw_part.data_ptr<float>(), n_rows, H, num_progs);
    nem_sm90::sm90_reduce_dw_rows_kernel<float><<<static_cast<unsigned>((H + 127) / 128), 128, 0, stream>>>(
            dw_part.data_ptr<float>(), dw.data_ptr<float>(), num_progs, H);
}
else {
    nem_sm90::sm90_rmsnorm_bf16_vec8_bwd_kernel<false><<<static_cast<unsigned>(num_progs), 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dyc.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(
            xc.data_ptr()), wc.data_ptr(), rc.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(dx.data_ptr()),
            dw_part.data_ptr<float>(), n_rows, H, num_progs);
    nem_sm90::sm90_reduce_dw_rows_kernel<__nv_bfloat16><<<static_cast<unsigned>((H + 127) / 128), 128, 0, stream>>>(
            dw_part.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(dw.data_ptr()), num_progs, H);
}
return {dx, dw};
}
"""

logger = logging.getLogger(__name__)
_ext_lock = threading.Lock()
_fallback_logged = False
_ext_mod: Any = None
_ext_build_dir: str | None = None
_sm90_cap_cache: dict[int, bool] = {}


def get_build_dir() -> str | None:
    return _ext_build_dir


_wgmma_sm90_cap_cache: dict[int, bool] = {}


def _is_sm90_available(device: torch.device | int | None = None) -> bool:
    """Cached SM90+ (compute capability >= 9.0) check (zero repeated cudaGetDeviceProperties syscalls)."""
    if isinstance(device, torch.device) and device.type != "cuda":
        return False
    if not torch.cuda.is_available():
        return False
    idx = (
        device.index
        if isinstance(device, torch.device) and device.index is not None
        else (device if isinstance(device, int) else torch.cuda.current_device())
    )
    res = _sm90_cap_cache.get(idx)
    if res is None:
        res = torch.cuda.get_device_capability(torch.device("cuda", idx))[0] >= 9
        _sm90_cap_cache[idx] = res
    return res


def _is_wgmma_sm90_available(device: torch.device | int | None = None) -> bool:
    """True only on Hopper sm_90 / sm_90a where WGMMA tensor-core SSD scan kernels execute."""
    if isinstance(device, torch.device) and device.type != "cuda":
        return False
    if not torch.cuda.is_available():
        return False
    idx = (
        device.index
        if isinstance(device, torch.device) and device.index is not None
        else (device if isinstance(device, int) else torch.cuda.current_device())
    )
    res = _wgmma_sm90_cap_cache.get(idx)
    if res is None:
        res = torch.cuda.get_device_capability(torch.device("cuda", idx)) == (9, 0)
        _wgmma_sm90_cap_cache[idx] = res
    return res


def _is_sm90_cuda(t: torch.Tensor) -> bool:
    return t.is_cuda and t.device.type == "cuda" and _is_sm90_available(t.device)


def _sm90_ready(t: torch.Tensor) -> bool:
    if not t.is_cuda or t.device.type != "cuda":
        return False
    return (_ext_mod is not None or _load_sm90_ext() is not None) and _is_sm90_available(t.device)


def _wgmma_sm90_ready(t: torch.Tensor) -> bool:
    if not t.is_cuda or t.device.type != "cuda" or not _is_wgmma_sm90_available(t.device):
        return False
    return _ext_mod is not None or _load_sm90_ext() is not None


def _load_sm90_ext() -> Any:
    """Compile and cache the raw CUDA/PTX SM90+ extension (cross-rank flock safe; fails loud on SM90+)."""
    global _ext_mod, _ext_build_dir
    global _fallback_logged
    if _ext_mod is not None:
        return _ext_mod
    if not _is_sm90_available():
        if not _fallback_logged:
            _fallback_logged = True
            logger.info(
                "Nemotron-H SM90+ kernels are not in use: %s. Halo's own kernels run instead.",
                "no CUDA device" if not torch.cuda.is_available() else "the device is below compute capability 9.0",
            )
        return None
    with _ext_lock:
        if _ext_mod is not None:
            return _ext_mod
        from torch.utils.cpp_extension import get_default_build_root, load_inline  # noqa: PLC0415

        cap = torch.cuda.get_device_capability(torch.device("cuda", torch.cuda.current_device()))
        arch = "90a" if cap == (9, 0) else f"{cap[0]}{cap[1]}"
        nvcc_flags = [
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
            "-O3",
            "--threads=8",
            "-maxrregcount=168",
            "-Xptxas",
            "-v",
        ]
        src_hash = hashlib.sha256((CPP_FORWARD_DECLS + CUDA_SRC).encode("utf-8")).hexdigest()[:12]
        ext_name = f"nemotron_sm90_ptx_{src_hash}" if cap == (9, 0) else f"nemotron_sm{arch}_ptx_{src_hash}"
        build_root = os.environ.get("TORCH_EXTENSIONS_DIR") or get_default_build_root()
        dir_tag = f"nemotron_sm90_{src_hash}" if cap == (9, 0) else f"nemotron_sm{arch}_{src_hash}"
        base_dir = os.path.join(build_root, dir_tag)
        os.makedirs(base_dir, exist_ok=True)
        _ext_build_dir = base_dir
        lock_path = os.path.join(build_root, f"{ext_name}.lock")
        with open(lock_path, "a+", encoding="utf-8") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            try:
                if _ext_mod is not None:
                    return _ext_mod
                _ext_mod = load_inline(
                    name=ext_name,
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
                        "sm90_compact_active_labels",
                        "sm90_scale_inplace_bf16",
                        "sm90_scatter_scale_bf16",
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
                        "sm90_adamw_bf16_multi_step",
                        "sm90_grad_norm_sq",
                        "sm90_rmsnorm_bf16_fwd",
                        "sm90_rmsnorm_bf16_bwd",
                    ],
                    extra_cflags=["-O3"],
                    extra_cuda_cflags=nvcc_flags,
                    build_directory=base_dir,
                    verbose=False,
                )
            finally:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        return _ext_mod


def prewarm_sm90_ext() -> Any:
    """Multi-rank safe pre-warm via OS-level ``fcntl.flock`` inside :func:`_load_sm90_ext`."""
    return _load_sm90_ext()


# ==============================================================================
# 4. PyTorch Autograd Wrappers (Exact Arity, Zero Atomics, Zero Spills)
# ==============================================================================


class _SM90Mamba2SSDFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dt, A, B_mat, C_mat, D, dt_bias, initial_states, seq_idx, cfg):
        cs, sp, dmin, dmax, ret_f, sbf16, alog = cfg
        hb, hi, hs = dt_bias is not None, initial_states is not None, seq_idx is not None
        ef, ei = (
            torch.empty(1, device=x.device, dtype=torch.float32),
            torch.empty(1, device=x.device, dtype=torch.int32),
        )
        b_t, i_t, s_t = dt_bias if hb else ef, initial_states if hi else ef, seq_idx if hs else ei
        fl = (cs, hb, hi, hs, sp, dmin, dmax, ret_f, sbf16, alog)
        out, fin_st, dt_proc, dA_cs, states, cb_sh = _load_sm90_ext().sm90_ssd_fwd(
            x, dt, A, B_mat, C_mat, D, b_t, i_t, s_t, *fl
        )
        ctx.save_for_backward(x, dt, dt_proc, A, B_mat, C_mat, D, b_t, dA_cs, states, out, cb_sh, s_t)
        dts = (A.dtype, D.dtype, dt_bias.dtype if hb else torch.float32, initial_states.dtype if hi else torch.float32)
        ctx.meta = (cs, hb, hi, hs, sp, dmin, dmax, ret_f, alog, dts)
        return (out, fin_st) if ret_f else out

    @staticmethod
    def backward(ctx, *go):
        sv = ctx.saved_tensors
        x, dt_r, _, _, Bm, Cm = sv[0], sv[1], sv[2], sv[3], sv[4], sv[5]
        cs, hb, hi, hs, sp, dmin, dmax, ret_f, alog, (a_dt, d_dt, b_dt, i_dt) = ctx.meta
        hdf = ret_f and len(go) > 1 and go[1] is not None
        dfin = go[1].contiguous() if hdf else torch.empty(1, device=x.device, dtype=torch.float32)
        d_out = (torch.empty_like(x), torch.empty_like(Bm), torch.empty_like(Cm), torch.empty_like(dt_r))
        ng = ctx.needs_input_grad
        fl = (cs, hb, hi, hdf, hs, sp, dmin, dmax, alog, bool(ng[2] or ng[5] or (hb and ng[6])))
        dA, dD, ddb, di = _load_sm90_ext().sm90_ssd_bwd(go[0].contiguous(), dfin, *sv, *d_out, *fl)
        return (
            d_out[0],
            d_out[3],
            dA.to(a_dt) if ng[2] else None,
            d_out[1],
            d_out[2],
            dD.to(d_dt) if ng[5] else None,
            ddb.to(b_dt) if (hb and ng[6]) else None,
            di.to(i_dt) if (hi and ng[7]) else None,
            None,
            None,
        )


def sm90_mamba2_ssd(
    x,
    dt,
    A,
    B,
    C,
    chunk_size=128,
    D=None,
    *,
    dt_bias=None,
    initial_states=None,
    dt_softplus=True,
    dt_limit=(0.0, float("inf")),
    return_final_states=False,
    seq_idx=None,
    states_bf16=True,
    a_is_log=False,
):
    if D is None:
        D = torch.zeros((x.shape[2],), device=x.device, dtype=torch.float32)
    x_c = x if x.stride(-1) == 1 else x.contiguous()
    b_c = B if B.stride(-1) == 1 else B.contiguous()
    c_c = C if C.stride(-1) == 1 else C.contiguous()
    cfg = (
        int(chunk_size),
        bool(dt_softplus),
        float(dt_limit[0]),
        float(dt_limit[1]),
        bool(return_final_states),
        bool(states_bf16),
        bool(a_is_log),
    )
    return _SM90Mamba2SSDFn.apply(x_c, dt, A, b_c, c_c, D, dt_bias, initial_states, seq_idx, cfg)


class _SM90RMSNormGatedFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, eps, ngroups, nbg):
        sh, hg = x.shape, gate is not None
        x3 = x.view(1, -1, sh[-1]) if x.ndim == 2 else x
        g3 = (gate.view(1, -1, sh[-1]) if gate.ndim == 2 else gate) if hg else x3
        y, rstd = _load_sm90_ext().sm90_rmsnorm_gated_fwd(x3, g3, weight, int(ngroups), float(eps), hg, bool(nbg))
        ctx.save_for_backward(x3, g3, weight, rstd)
        ctx.meta = (sh, int(ngroups), hg, bool(nbg))
        return y.view(sh)

    @staticmethod
    def backward(ctx, dy):
        x3, g3, weight, rstd = ctx.saved_tensors
        sh, ng, hg, nbg = ctx.meta
        ndx, ndg, ndw = (
            bool(ctx.needs_input_grad[0]),
            bool(hg and ctx.needs_input_grad[1]),
            bool(ctx.needs_input_grad[2]),
        )
        dg_o = torch.empty_like(g3) if ndg else torch.empty(1, device=x3.device, dtype=x3.dtype)
        dx, dgate, dw = _load_sm90_ext().sm90_rmsnorm_gated_bwd(
            dy.contiguous().view(x3.shape), x3, g3, weight, rstd, dg_o, ng, hg, nbg, ndx, ndg, ndw
        )
        return (
            (dx.view(sh) if ndx else None),
            (dgate.view(sh) if ndg else None),
            (dw if ndw else None),
            None,
            None,
            None,
        )


def sm90_rmsnorm_gated(x, gate, weight, *, eps: float = 1e-5, ngroups: int = 1, norm_before_gate: bool = False):
    return _SM90RMSNormGatedFn.apply(x, gate, weight, float(eps), int(ngroups), bool(norm_before_gate))


class _SM90ReLU2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return _load_sm90_ext().sm90_relu2_fwd(x)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        return _load_sm90_ext().sm90_relu2_bwd(dy, ctx.saved_tensors[0])


def sm90_relu2(x: torch.Tensor) -> torch.Tensor:
    return (
        _SM90ReLU2Fn.apply(x)
        if (x.is_cuda and x.dtype == torch.bfloat16 and (x.numel() & 7) == 0)
        else F.relu(x).pow(2)
    )


# ==============================================================================
# 5. Zero-Copy Fused Mamba-2 Core + RecomputeScope Replay Helpers
# ==============================================================================

_sm90_mem_total_cache: dict[int, int] = {}
_sm90_replay_budget: dict[int, int] = {}
_sm90_replay_live: dict[int, int] = {}
_RECOMPUTE_RESERVE_BYTES = 18 * (1 << 30)


class _ReplayLease:
    """O(1) leak-proof byte lease attached to a RecomputeScope slot; auto-releases on slot.clear()."""

    __slots__ = ("_idx", "_nbytes")

    def __init__(self, idx: int, nbytes: int):
        self._idx = idx
        self._nbytes = nbytes
        _sm90_replay_live[idx] = _sm90_replay_live.get(idx, 0) + nbytes

    def __del__(self):
        nb = self._nbytes
        if nb:
            self._nbytes = 0
            cur = _sm90_replay_live.get(self._idx, 0) - nb
            _sm90_replay_live[self._idx] = cur if cur > 0 else 0


def _try_acquire_replay_lease(device: torch.device, est_bytes: int, slot: dict) -> bool:
    """Zero-mutex O(1) replay budget guard: queries memory_allocated() once per step (when live==0)."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    live = _sm90_replay_live.get(idx, 0)
    budget = _sm90_replay_budget.get(idx)
    if live == 0 or budget is None:
        total = _sm90_mem_total_cache.get(idx)
        if total is None:
            total = int(torch.cuda.get_device_properties(idx).total_memory)
            _sm90_mem_total_cache[idx] = total
        budget = total - torch.cuda.memory_allocated(idx) - _RECOMPUTE_RESERVE_BYTES
        _sm90_replay_budget[idx] = budget
    est = int(est_bytes)
    if live + est >= budget:
        return False
    slot["_lease"] = _ReplayLease(idx, est)
    return True


def _is_plain_bf16_linear(mod: Any) -> bool:
    return (
        type(mod) is torch.nn.Linear
        and mod.bias is None
        and mod.weight.dtype == torch.bfloat16
        and not mod._forward_pre_hooks
        and not mod._forward_hooks
        and not mod._backward_pre_hooks
        and not mod._backward_hooks
        and not _is_sharded_dtensor(mod.weight)
    )


class _SM90ReplayLinearFn(torch.autograd.Function):
    """Bias-free BF16 linear that replays pass-1 output from a RecomputeScope slot during GC recompute."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, slot: dict | None, is_recomp: bool) -> torch.Tensor:
        if is_recomp and slot is not None and "y" in slot:
            out = slot["y"]
            ctx.save_for_backward(x, weight)
            return out.view_as(out)
        out = F.linear(x, weight)
        if (
            not is_recomp
            and slot is not None
            and _try_acquire_replay_lease(x.device, out.numel() * out.element_size(), slot)
        ):
            slot["y"] = out.detach()
        ctx.save_for_backward(x, weight)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        ndx, ndw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        if not (ndx or ndw):
            return None, None, None, None
        go = grad_out if grad_out.dtype == weight.dtype else grad_out.to(weight.dtype)
        dx = F.linear(go, weight.t()) if ndx else None
        dw = torch.mm(go.reshape(-1, weight.shape[0]).t(), x.reshape(-1, weight.shape[1])) if ndw else None
        return dx, dw, None, None


def sm90_replay_linear(x: torch.Tensor, weight: torch.Tensor, slot: dict | None, is_recomp: bool) -> torch.Tensor:
    return _SM90ReplayLinearFn.apply(x, weight, slot, bool(is_recomp))


class _SM90FusedNemotronMLPFn(torch.autograd.Function):
    """Fused NemotronHMLP (up_proj -> ReLU² -> down_proj): never saves act_out & replays under RecomputeScope."""

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, up_w: torch.Tensor, dn_w: torch.Tensor, slot: dict | None, is_recomp: bool
    ) -> torch.Tensor:
        if is_recomp and slot is not None and "mlp" in slot:
            out, up_out = slot["mlp"]
            ctx.save_for_backward(x, up_out, up_w, dn_w)
            return out.view_as(out)
        ext = _load_sm90_ext()
        up_out = F.linear(x, up_w)
        out = F.linear(ext.sm90_relu2_fwd(up_out), dn_w)
        est = (up_out.numel() + out.numel()) * out.element_size()
        if not is_recomp and slot is not None and _try_acquire_replay_lease(x.device, est, slot):
            slot["mlp"] = (out.detach(), up_out.detach())
        ctx.save_for_backward(x, up_out, up_w, dn_w)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, up_out, up_w, dn_w = ctx.saved_tensors
        ndx, ndu, ndd = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1]), bool(ctx.needs_input_grad[2])
        if not (ndx or ndu or ndd):
            return None, None, None, None, None
        go = grad_out if grad_out.dtype == torch.bfloat16 else grad_out.to(torch.bfloat16)
        ext = _load_sm90_ext()
        g_act = F.linear(go, dn_w.t())
        if ndd:
            g_up, act_out = ext.sm90_relu2_bwd_and_recompute_fwd(g_act, up_out)
            d_dn = torch.mm(go.reshape(-1, dn_w.shape[0]).t(), act_out.reshape(-1, dn_w.shape[1]))
            del act_out
        else:
            g_up, d_dn = ext.sm90_relu2_bwd(g_act, up_out), None
        dx = F.linear(g_up, up_w.t()) if ndx else None
        d_up = torch.mm(g_up.reshape(-1, up_w.shape[0]).t(), x.reshape(-1, up_w.shape[1])) if ndu else None
        return dx, d_up, d_dn, None, None


def sm90_fused_nemotron_mlp(
    x: torch.Tensor, up_w: torch.Tensor, dn_w: torch.Tensor, slot: dict | None = None, is_recomp: bool = False
) -> torch.Tensor:
    return _SM90FusedNemotronMLPFn.apply(x, up_w, dn_w, slot, bool(is_recomp))


class _SM90FusedCausalConv1dMamba2CoreFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, proj, conv_w, conv_b, A_p, D_p, dt_bias, norm_w, seq_idx, cfg, attn_mask, slot, is_recomp
    ) -> torch.Tensor:
        d_in, c_dim, nh, hd, ng, n_ng, s_sz, cs, dmin, dmax, eps, nbg, alog, sbf16 = cfg
        ext, (B_sz, L, _), gs = _load_sm90_ext(), proj.shape, ng * s_sz
        hcb, hdb, hsq, hm = conv_b is not None, dt_bias is not None, seq_idx is not None, attn_mask is not None
        ef = torch.empty(1, device=proj.device, dtype=torch.float32)
        cb_t = conv_b if hcb else torch.empty(1, device=proj.device, dtype=proj.dtype)
        dtb_t = dt_bias if hdb else ef
        seq_t = seq_idx if hsq else torch.empty(1, device=proj.device, dtype=torch.int32)
        if is_recomp and slot is not None and "core" in slot:
            y, xBC_c, dt_proc, dA_cs, states, scan_out, cb_sh, rstd, om_t = slot["core"]
            ctx.save_for_backward(
                proj,
                conv_w,
                cb_t,
                A_p,
                D_p,
                dtb_t,
                norm_w,
                xBC_c,
                dt_proc,
                dA_cs,
                states,
                scan_out,
                cb_sh,
                rstd,
                seq_t,
                om_t,
            )
            ctx.meta = (hcb, hdb, hsq, hm, cfg, (A_p.dtype, D_p.dtype, dt_bias.dtype if hdb else torch.float32))
            return y.view_as(y)
        om_t = (
            (attn_mask != 0).to(torch.uint8).contiguous()
            if hm
            else torch.empty(1, device=proj.device, dtype=torch.uint8)
        )
        gate, xBC_in, dt_raw = (
            proj[:, :, :d_in],
            proj[:, :, d_in : d_in + c_dim],
            proj[:, :, d_in + c_dim : d_in + c_dim + nh],
        )
        xBC_c = ext.sm90_causal_conv1d_fwd(
            xBC_in.transpose(1, 2), conv_w, cb_t, seq_t, om_t, hcb, hsq, hm, True
        ).transpose(1, 2)
        x_v = xBC_c[:, :, :d_in].view(B_sz, L, nh, hd)
        b_v = xBC_c[:, :, d_in : d_in + gs].view(B_sz, L, ng, s_sz)
        c_v = xBC_c[:, :, d_in + gs : d_in + 2 * gs].view(B_sz, L, ng, s_sz)
        ssd_fl = (cs, hdb, False, hsq, True, dmin, dmax, False, sbf16, alog)
        scan_out, _, dt_proc, dA_cs, states, cb_sh = ext.sm90_ssd_fwd(
            x_v, dt_raw, A_p, b_v, c_v, D_p, dtb_t, ef, seq_t, *ssd_fl
        )
        y, rstd = ext.sm90_rmsnorm_gated_fwd(scan_out.view(B_sz, L, d_in), gate, norm_w, n_ng, eps, True, nbg)
        if not is_recomp and slot is not None:
            est = sum(t.numel() * t.element_size() for t in (y, xBC_c, dt_proc, dA_cs, states, scan_out, cb_sh, rstd))
            if _try_acquire_replay_lease(proj.device, est, slot):
                slot["core"] = (
                    y.detach(),
                    xBC_c.detach(),
                    dt_proc.detach(),
                    dA_cs.detach(),
                    states.detach(),
                    scan_out.detach(),
                    cb_sh.detach(),
                    rstd.detach(),
                    om_t,
                )
        ctx.save_for_backward(
            proj,
            conv_w,
            cb_t,
            A_p,
            D_p,
            dtb_t,
            norm_w,
            xBC_c,
            dt_proc,
            dA_cs,
            states,
            scan_out,
            cb_sh,
            rstd,
            seq_t,
            om_t,
        )
        ctx.meta = (hcb, hdb, hsq, hm, cfg, (A_p.dtype, D_p.dtype, dt_bias.dtype if hdb else torch.float32))
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (
            proj,
            conv_w,
            cb_t,
            A_p,
            D_p,
            dtb_t,
            norm_w,
            xBC_c,
            dt_proc,
            dA_cs,
            states,
            scan_out,
            cb_sh,
            rstd,
            seq_t,
            om_t,
        ) = ctx.saved_tensors
        hcb, hdb, hsq, hm, cfg, (a_dt, d_dt, dtb_dt) = ctx.meta
        d_in, c_dim, nh, hd, ng, n_ng, s_sz, cs, dmin, dmax, _eps, nbg, alog, _sbf16 = cfg
        ext, (B_sz, L, _), gs = _load_sm90_ext(), proj.shape, ng * s_sz
        d_proj = torch.empty_like(proj)
        dg_v, dxBC_v, ddt_v = (
            d_proj[:, :, :d_in],
            d_proj[:, :, d_in : d_in + c_dim],
            d_proj[:, :, d_in + c_dim : d_in + c_dim + nh],
        )
        dxBC_c = torch.empty((B_sz, L, c_dim), device=proj.device, dtype=proj.dtype)
        d_views = (
            dxBC_c[:, :, :d_in].view(B_sz, L, nh, hd),
            dxBC_c[:, :, d_in : d_in + gs].view(B_sz, L, ng, s_sz),
            dxBC_c[:, :, d_in + gs : d_in + 2 * gs].view(B_sz, L, ng, s_sz),
            ddt_v,
        )
        gate, xBC_in, dt_raw = (
            proj[:, :, :d_in],
            proj[:, :, d_in : d_in + c_dim],
            proj[:, :, d_in + c_dim : d_in + c_dim + nh],
        )
        x_v = xBC_c[:, :, :d_in].view(B_sz, L, nh, hd)
        b_v = xBC_c[:, :, d_in : d_in + gs].view(B_sz, L, ng, s_sz)
        c_v = xBC_c[:, :, d_in + gs : d_in + 2 * gs].view(B_sz, L, ng, s_sz)
        n_fl = (n_ng, True, nbg, True, True, bool(ctx.needs_input_grad[6]))
        d_scan_3d, _, d_norm_w = ext.sm90_rmsnorm_gated_bwd(
            dy.contiguous().view(B_sz, L, d_in), scan_out.view(B_sz, L, d_in), gate, norm_w, rstd, dg_v, *n_fl
        )
        ef = torch.empty(1, device=proj.device, dtype=torch.float32)
        need_p = bool(ctx.needs_input_grad[3] or ctx.needs_input_grad[4] or (hdb and ctx.needs_input_grad[5]))
        b_fl = (cs, hdb, False, False, hsq, True, dmin, dmax, alog, need_p)
        dA, dD, ddt_b, _ = ext.sm90_ssd_bwd(
            d_scan_3d.view(B_sz, L, nh, hd),
            ef,
            x_v,
            dt_raw,
            dt_proc,
            A_p,
            b_v,
            c_v,
            D_p,
            dtb_t,
            dA_cs,
            states,
            scan_out,
            cb_sh,
            seq_t,
            *d_views,
            *b_fl,
        )
        c_fl = (hcb, hsq, hm, True, bool(ctx.needs_input_grad[1]), bool(hcb and ctx.needs_input_grad[2]))
        _, d_cw, d_cb = ext.sm90_causal_conv1d_bwd(
            dxBC_c.transpose(1, 2), xBC_in.transpose(1, 2), conv_w, cb_t, seq_t, om_t, dxBC_v.transpose(1, 2), *c_fl
        )
        ng_i = ctx.needs_input_grad
        return (
            d_proj if ng_i[0] else None,
            d_cw if ng_i[1] else None,
            d_cb if (hcb and ng_i[2]) else None,
            dA.to(a_dt) if ng_i[3] else None,
            dD.to(d_dt) if ng_i[4] else None,
            ddt_b.to(dtb_dt) if (hdb and ng_i[5]) else None,
            d_norm_w if ng_i[6] else None,
            None,
            None,
            None,
            None,
            None,
        )


def sm90_moe_gather_reduce(src, inv_map, weight=None, residual=None):
    hw, hr = weight is not None, residual is not None
    wt = weight if hw else torch.empty(1, device=src.device, dtype=torch.float32)
    return _load_sm90_ext().sm90_moe_gather_reduce(src, inv_map, wt, hw, residual if hr else src, hr)


class _SM90MoERouterLinearFP32Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        return _load_sm90_ext().sm90_moe_router_linear_fwd(x, weight)

    @staticmethod
    def backward(ctx, grad_logits):
        if grad_logits is None:
            return None, None
        x, weight = ctx.saved_tensors
        ndx, ndw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        dx, dw = _load_sm90_ext().sm90_moe_router_linear_bwd(grad_logits, x, weight, ndx, ndw)
        return (dx if ndx else None), (dw if ndw else None)


def sm90_moe_router_linear_fp32(x, weight):
    return _SM90MoERouterLinearFP32Fn.apply(x, weight)


def sm90_moe_weighted_unpermute_bwd(grad_out, expert_out, weight, token_idx, weight_grad):
    eo = expert_out if (weight_grad and expert_out is not None) else grad_out
    return tuple(_load_sm90_ext().sm90_moe_weighted_unpermute_bwd(grad_out, eo, weight, token_idx, bool(weight_grad)))


class _SM90MoERouterTopKSigmoidFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, bias, top_k, norm_topk_prob, norm_eps, scale):
        hb = bias is not None
        bt = bias if hb else torch.empty(1, device=logits.device, dtype=torch.float32)
        idx, w = _load_sm90_ext().sm90_moe_router_topk_sigmoid_fwd(
            logits, bt, hb, int(top_k), bool(norm_topk_prob), float(norm_eps), float(scale)
        )
        ctx.save_for_backward(logits, idx)
        ctx.meta = (bool(norm_topk_prob), float(norm_eps), float(scale))
        ctx.mark_non_differentiable(idx)
        return idx, w

    @staticmethod
    def backward(ctx, _grad_idx, grad_weights):
        if grad_weights is None:
            return None, None, None, None, None, None
        logits, idx = ctx.saved_tensors
        gl = _load_sm90_ext().sm90_moe_router_topk_sigmoid_bwd(grad_weights, logits, idx, *ctx.meta)
        return gl.to(logits.dtype), None, None, None, None, None


def sm90_moe_router_topk_sigmoid(
    logits, bias, *, top_k: int, norm_topk_prob=True, norm_eps=1e-20, routed_scaling_factor=1.0
):
    return _SM90MoERouterTopKSigmoidFn.apply(
        logits, bias, int(top_k), bool(norm_topk_prob), float(norm_eps), float(routed_scaling_factor)
    )


def sm90_fused_mamba2_core(
    proj, conv_w, conv_b, A, D, dt_bias, norm_w, seq_idx, cfg, attn_mask=None, slot=None, is_recomp=False
):
    return _SM90FusedCausalConv1dMamba2CoreFn.apply(
        proj, conv_w, conv_b, A, D, dt_bias, norm_w, seq_idx, cfg, attn_mask, slot, bool(is_recomp)
    )


def _resolve_norm_ngroups(norm_mod: Any, d_inner: int, default_ng: int) -> int:
    gs = getattr(norm_mod, "group_size", None)
    if isinstance(gs, int) and gs > 0 and d_inner % gs == 0:
        return d_inner // gs
    ng = getattr(norm_mod, "n_groups", getattr(norm_mod, "ngroups", None))
    if isinstance(ng, int) and ng > 0 and d_inner % ng == 0:
        return ng
    return default_ng if (default_ng > 0 and d_inner % default_ng == 0) else 1


def _is_sharded_dtensor(t: torch.Tensor | None) -> bool:
    pl, mesh = getattr(t, "placements", None), getattr(t, "device_mesh", None)
    return (
        pl is not None
        and mesh is not None
        and mesh.size() > 1
        and any(getattr(p, "is_shard", lambda: False)() for p in pl)
    )


def _unwrap_local_tensor(t: torch.Tensor | None) -> torch.Tensor | None:
    fn = getattr(t, "to_local", None)
    return fn() if callable(fn) else t


_active_label_tls = threading.local()


def _get_side_stream(device: torch.device) -> tuple[torch.cuda.Stream, torch.Tensor]:
    streams = getattr(_active_label_tls, "streams", {})
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in streams:
        streams[idx] = (torch.cuda.Stream(device=device), torch.empty((1,), dtype=torch.int32, pin_memory=True))
        _active_label_tls.streams = streams
    return streams[idx]


def launch_async_active_labels(shift_labels, *, ignore_index: int = -100, vocab_size: int = 0) -> None:
    """Overlap 0-atomic active-label compaction on a side stream behind backbone layers (0.000 ms main stall)."""
    if shift_labels is None or vocab_size <= 0 or not _is_sm90_cuda(shift_labels) or _load_sm90_ext() is None:
        return
    y_l = _unwrap_local_tensor(shift_labels)
    if y_l is None or y_l.numel() == 0:
        return
    key = (y_l.data_ptr(), tuple(y_l.shape), tuple(y_l.stride()), int(ignore_index), int(vocab_size))
    side, pcnt = _get_side_stream(y_l.device)
    revt, devt = torch.cuda.Event(), torch.cuda.Event()
    revt.record(torch.cuda.current_stream(y_l.device))
    with torch.cuda.stream(side):
        side.wait_event(revt)
        aidx, ngpu = _load_sm90_ext().sm90_compact_active_labels(y_l, int(ignore_index), int(vocab_size))
        pcnt.copy_(ngpu, non_blocking=True)
        devt.record(side)
    _active_label_tls.pending = (key, aidx, ngpu, pcnt, devt)


def _consume_async_active_labels(y_l: torch.Tensor, ign: int, v: int) -> tuple[torch.Tensor, int] | None:
    pending = getattr(_active_label_tls, "pending", None)
    if pending is None:
        return None
    key, aidx, _ng, pcnt, devt = pending
    _active_label_tls.pending = None
    if key != (y_l.data_ptr(), tuple(y_l.shape), tuple(y_l.stride()), int(ign), int(v)):
        return None
    torch.cuda.current_stream(y_l.device).wait_event(devt)
    devt.synchronize()
    return aidx, int(pcnt[0].item())


def _pad8_bf16(h: torch.Tensor, y: torch.Tensor, ign: int) -> tuple[torch.Tensor, torch.Tensor]:
    n = h.shape[0]
    if n == 0 or (n & 7) == 0 or h.dtype != torch.bfloat16:
        return h, y
    pr = ((n + 63) & ~63) - n
    return (
        torch.cat([h, torch.zeros((pr, h.shape[1]), device=h.device, dtype=h.dtype)], dim=0),
        torch.cat([y, torch.full((pr,), int(ign), device=h.device, dtype=torch.long)], dim=0),
    )


def _run_chunked_ce_mm(h_w, w_c, y_w, rs, ign, cap_v, has_sc, has_rs, ndh, ndw, ec):
    n_w, H, V, dev, dt, ext = h_w.shape[0], h_w.shape[1], w_c.shape[0], h_w.device, w_c.dtype, _load_sm90_ext()
    lr = torch.empty((n_w,), device=dev, dtype=torch.float32)
    cr = torch.empty((n_w,), device=dev, dtype=torch.float32)
    gh = torch.empty((n_w, H), device=dev, dtype=dt) if ndh else None
    n_chunks = (n_w + ec - 1) // ec if n_w > 0 else 0
    use_f32_gw = n_chunks > 4
    gw = (
        (
            torch.zeros((V, H), device=dev, dtype=torch.float32)
            if use_f32_gw
            else (torch.empty if n_w > 0 else torch.zeros)((V, H), device=dev, dtype=dt)
        )
        if ndw
        else None
    )
    if n_w > 0:
        lbuf, w_t = torch.empty((ec, V), device=dev, dtype=dt), w_c.t()
        ef = torch.empty((1,), device=dev, dtype=torch.float32) if not has_rs else rs
        ce_fl = (int(ign), cap_v, has_sc, has_rs, ndh or ndw)
        for s in range(0, n_w, ec):
            e = min(s + ec, n_w)
            hc = (h_w[s:e] if h_w.dtype == dt else h_w[s:e].to(dt)).contiguous()
            yc, lc = y_w[s:e].contiguous(), lbuf[: e - s]
            torch.mm(hc, w_t, out=lc)
            ext.sm90_rowwise_softcap_ce_inplace(lc, yc, lr[s:e], cr[s:e], rs[s:e] if has_rs else ef, *ce_fl)
            if gh is not None:
                torch.mm(lc, w_c, out=gh[s:e])
            if gw is not None:
                if use_f32_gw:
                    dw_c = torch.mm(lc.t(), hc)
                    gw.add_(dw_c)
                    del dw_c
                elif s == 0:
                    torch.mm(lc.t(), hc, out=gw)
                else:
                    gw.addmm_(lc.t(), hc)
        del lbuf
        if gw is not None and use_f32_gw:
            gw = gw.to(dt)
    return lr, cr, gh, gw


class _PTXChunkedSoftcapCEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, active_idx, denom_t, cfg) -> tuple[torch.Tensor, torch.Tensor]:
        softcap, unpadded_vocab_size, ignore_index, reduction, chunk_rows, n_active = cfg
        orig_h_shape, hidden_dim = hidden.shape, hidden.shape[-1]
        h_flat, y_flat = hidden.reshape(-1, hidden_dim), labels.reshape(-1).to(torch.long)
        n_total, full_vocab = h_flat.shape[0], weight.shape[0]
        v_eff = (
            int(unpadded_vocab_size)
            if (unpadded_vocab_size and 0 < int(unpadded_vocab_size) < full_vocab)
            else full_vocab
        )
        gemm_dt = h_flat.dtype if h_flat.dtype in (torch.bfloat16, torch.float32) else torch.bfloat16
        w_eff = weight[:v_eff] if v_eff < full_vocab else weight
        w_compute = (w_eff if w_eff.dtype == gemm_dt else w_eff.to(gemm_dt)).contiguous()
        need_dh, need_dw, dev, ext = (
            bool(ctx.needs_input_grad[0]),
            bool(ctx.needs_input_grad[1]),
            h_flat.device,
            _load_sm90_ext(),
        )
        use_compact = (
            active_idx is not None and 0 <= n_active < n_total and gemm_dt == torch.bfloat16 and (hidden_dim & 7) == 0
        )
        if use_compact:
            act_slice = active_idx[:n_active]
            h_src = h_flat if h_flat.dtype == gemm_dt else h_flat.to(gemm_dt)
            if (h_src.stride(0) & 7) != 0 or h_src.stride(-1) != 1:
                h_src = h_src.contiguous()
            h_work, y_work, n_real = (
                ext.sm90_moe_gather_permute_fwd(h_src, act_slice),
                y_flat.index_select(0, act_slice),
                n_active,
            )
        else:
            act_slice, h_work, y_work, n_real = None, h_flat, y_flat, n_total
        h_work, y_work = _pad8_bf16(h_work, y_work, ignore_index)
        n_work = h_work.shape[0]
        elem_bytes = 2 if gemm_dt == torch.bfloat16 else 4
        eff_chunk = min(
            max(1, n_work), min(int(chunk_rows), max(256, (1024 * 1024 * 1024) // max(1, v_eff * elem_bytes)))
        )
        if n_work >= 8 and (n_work & 7) == 0:
            eff_chunk = max(8, eff_chunk & ~7)
        if use_compact:
            inv_valid = torch.tensor(1.0 / max(1, n_active), device=dev, dtype=torch.float32)
        else:
            cnt = ((y_flat != int(ignore_index)) & (y_flat >= 0) & (y_flat < v_eff)).sum().to(torch.float32)
            inv_valid = cnt.clamp(min=1.0).reciprocal()
        if denom_t is not None:
            inv_denom = denom_t.to(device=dev, dtype=torch.float32).clamp(min=1.0).reciprocal()
        elif reduction == "mean":
            inv_denom = inv_valid
        else:
            inv_denom = torch.ones((), device=dev, dtype=torch.float32)
        # Pre-scale dlogits in-register inside CE kernel so grad_w/grad_h are already scaled by inv_denom;
        # when grad_loss == 1.0 in backward, sm90_scale_inplace_bf16 skips the entire 704 MB grad_w R+W!
        pre_rs = inv_denom.reshape(1).expand(n_work).contiguous() if n_work > 0 else None
        has_sc = softcap is not None and float(softcap) > 0.0
        ce_a = (
            ignore_index,
            float(softcap) if has_sc else 1.0,
            has_sc,
            pre_rs is not None,
            need_dh,
            need_dw,
            eff_chunk,
        )
        loss_rows, correct_rows, grad_h, grad_w = _run_chunked_ce_mm(h_work, w_compute, y_work, pre_rs, *ce_a)
        if grad_h is not None and n_work > n_real:
            grad_h = grad_h[:n_real].contiguous()
        z0 = torch.zeros((), device=dev, dtype=torch.float32)
        token_accuracy = correct_rows.sum() * inv_valid if n_work > 0 else z0
        out_loss = (loss_rows.sum() if n_work > 0 else z0) * inv_denom
        ctx.mark_non_differentiable(token_accuracy)
        ctx.save_for_backward(grad_h, grad_w, act_slice)
        ctx.meta = (orig_h_shape, n_total, hidden.dtype, weight.dtype, full_vocab, v_eff)
        return out_loss, token_accuracy

    @staticmethod
    def backward(ctx, grad_loss, _grad_acc):
        grad_h, grad_w, act_slice = ctx.saved_tensors
        orig_h_shape, n_total, h_dt, w_dt, full_v, v_eff = ctx.meta
        scale, ext = grad_loss.to(torch.float32).reshape(1).contiguous(), _load_sm90_ext()
        out_gh = None
        if grad_h is not None:
            if act_slice is not None:
                out_gh = ext.sm90_scatter_scale_bf16(grad_h, act_slice, scale, n_total).to(h_dt).view(orig_h_shape)
            else:
                out_gh = (grad_h * scale.reshape(())).to(h_dt).view(orig_h_shape)
        out_gw = None
        if grad_w is not None:
            # Saved gradients can feed more than one backward on a retained graph.
            gw_eff = (grad_w * scale.reshape(())).to(w_dt)
            if v_eff < full_v:
                out_gw = torch.zeros((full_v, gw_eff.shape[1]), device=gw_eff.device, dtype=w_dt)
                out_gw[:v_eff] = gw_eff
            else:
                out_gw = gw_eff
        return out_gh, out_gw, None, None, None, None


def causal_lm_ptx_softcap_loss(
    hidden_states,
    lm_head_weight,
    labels=None,
    *,
    shift_labels=None,
    num_items_in_batch=None,
    softcap=None,
    unpadded_vocab_size=None,
    ignore_index=-100,
    chunk_rows=4096,
):
    if shift_labels is None:
        if labels is None:
            raise ValueError("Either labels or shift_labels must be provided.")
        hidden_states, shift_labels = hidden_states[..., :-1, :], labels[..., 1:]
    h_l, w_l, y_l = (
        _unwrap_local_tensor(hidden_states),
        _unwrap_local_tensor(lm_head_weight),
        _unwrap_local_tensor(shift_labels),
    )
    assert h_l is not None and w_l is not None and y_l is not None
    v_eff = (
        int(unpadded_vocab_size)
        if (unpadded_vocab_size and 0 < int(unpadded_vocab_size) < w_l.shape[0])
        else w_l.shape[0]
    )
    a_idx, n_act = _consume_async_active_labels(y_l, int(ignore_index), v_eff) or (None, -1)
    denom_t = None
    if num_items_in_batch is not None:
        rd = _unwrap_local_tensor(num_items_in_batch) if isinstance(num_items_in_batch, torch.Tensor) else None
        denom_t = (
            rd.to(device=h_l.device, dtype=torch.float32)
            if rd is not None
            else torch.tensor(float(num_items_in_batch), device=h_l.device, dtype=torch.float32)
        )
    red = "sum" if denom_t is not None else "mean"
    cfg = (softcap, unpadded_vocab_size, int(ignore_index), red, int(chunk_rows), n_act)
    return _PTXChunkedSoftcapCEFn.apply(h_l, w_l, y_l, a_idx, denom_t, cfg)


class _PTXActiveLogProbsFn(torch.autograd.Function):
    """Active-token chunked PTX log-probs (skips prompt/pad tokens, never materializes full [B, L, V] logits)."""

    @staticmethod
    def forward(ctx, hidden, weight, targets, ign):
        orig_sh, H = hidden.shape[:-1], hidden.shape[-1]
        h_f, y_f = hidden.reshape(-1, H), targets.reshape(-1).to(torch.long)
        n_tot, V, dev, ext = h_f.shape[0], weight.shape[0], h_f.device, _load_sm90_ext()
        comp = _consume_async_active_labels(y_f, int(ign), V)
        if comp is not None:
            act_idx, n_act = comp
        else:
            act_idx, n_t = ext.sm90_compact_active_labels(y_f, int(ign), V)
            n_act = int(n_t.item())
        out = torch.zeros((n_tot,), device=dev, dtype=torch.float32)
        if n_act == 0:
            ctx.save_for_backward(None, weight, None, None)
            ctx.meta = (hidden.shape, hidden.dtype, weight.dtype, n_tot, int(ign), 0)
            return out.view(orig_sh)
        act = act_idx[:n_act]
        h_b = h_f if h_f.dtype == torch.bfloat16 else h_f.to(torch.bfloat16)
        if (h_b.stride(0) & 7) != 0 or h_b.stride(-1) != 1:
            h_b = h_b.contiguous()
        h_w, y_w = _pad8_bf16(ext.sm90_moe_gather_permute_fwd(h_b, act), y_f.index_select(0, act), ign)
        w_b = (weight if weight.dtype == torch.bfloat16 else weight.to(torch.bfloat16)).contiguous()
        ec = min(h_w.shape[0], max(256, (1024 * 1024 * 1024) // max(1, V * 2)) & ~7)
        lr, _, _, _ = _run_chunked_ce_mm(h_w, w_b, y_w, None, ign, 1.0, False, False, False, False, ec)
        out.index_copy_(0, act, -lr[:n_act])
        ctx.save_for_backward(h_w, weight, y_w, act)
        ctx.meta = (hidden.shape, hidden.dtype, weight.dtype, n_tot, int(ign), n_act)
        return out.view(orig_sh)

    @staticmethod
    def backward(ctx, grad_logps):
        h_w, weight, y_w, act = ctx.saved_tensors
        h_sh, h_dt, w_dt, n_tot, ign, n_act = ctx.meta
        ndh, ndw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        if n_act == 0 or not (ndh or ndw):
            return (
                (torch.zeros(h_sh, device=grad_logps.device, dtype=h_dt) if ndh else None),
                (torch.zeros_like(weight, dtype=w_dt) if ndw else None),
                None,
                None,
            )
        dev, ext, n_w = h_w.device, _load_sm90_ext(), h_w.shape[0]
        w_b = (weight if weight.dtype == torch.bfloat16 else weight.to(torch.bfloat16)).contiguous()
        rs = torch.zeros((n_w,), device=dev, dtype=torch.float32)
        rs[:n_act] = -grad_logps.reshape(-1).index_select(0, act).float()
        ec = min(n_w, max(256, (1024 * 1024 * 1024) // max(1, w_b.shape[0] * 2)) & ~7)
        _, _, gh, gw = _run_chunked_ce_mm(h_w, w_b, y_w, rs, ign, 1.0, False, True, ndh, ndw, ec)
        one = torch.ones((1,), device=dev, dtype=torch.float32)
        ogh = (
            ext.sm90_scatter_scale_bf16(gh[:n_act].contiguous(), act, one, n_tot).to(h_dt).view(h_sh)
            if gh is not None
            else None
        )
        ogw = (gw if w_dt == torch.bfloat16 else gw.to(w_dt)) if gw is not None else None
        return ogh, ogw, None, None


def sm90_active_logprobs(hidden, weight, targets, ignore_index=-100):
    return _PTXActiveLogProbsFn.apply(hidden, weight, targets, int(ignore_index))


class _SM90ReplayFA3Fn(torch.autograd.Function):
    """Hopper FA3 forward (out, lse) replay across gradient-checkpoint recompute (dense + varlen)."""

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        cu_q,
        cu_k,
        mq,
        mk,
        softmax_scale,
        causal,
        deterministic,
        slot,
        is_recompute,
        fa3_fwd,
        fa3_bwd,
    ):
        cached = slot.pop("fa3", None) if (is_recompute and slot is not None) else None
        if cached is not None:
            out, lse = cached
            out = out.view_as(out)
        else:
            out, lse, *_ = fa3_fwd(
                q,
                k,
                v,
                None,
                None,
                None,
                None,
                cu_q,
                cu_k,
                None,
                None,
                None,
                mq,
                mk,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                softmax_scale,
                causal=causal,
                window_size_left=-1,
                window_size_right=-1,
                attention_chunk=0,
                softcap=0.0,
                num_splits=1,
                pack_gqa=None,
                sm_margin=0,
            )
            if (
                not is_recompute
                and slot is not None
                and _try_acquire_replay_lease(out.device, out.nbytes + lse.nbytes, slot)
            ):
                slot["fa3"] = (out.detach(), lse.detach())
        ctx.save_for_backward(q, k, v, out, lse, cu_q, cu_k)
        ctx.mq, ctx.mk = mq, mk
        ctx.softmax_scale, ctx.causal, ctx.deterministic = softmax_scale, causal, deterministic
        ctx.fa3_bwd = fa3_bwd
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, lse, cu_q, cu_k = ctx.saved_tensors
        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        ctx.fa3_bwd(
            dout,
            q,
            k,
            v,
            out,
            lse,
            cu_q,
            cu_k,
            None,
            None,
            ctx.mq,
            ctx.mk,
            dq,
            dk,
            dv,
            ctx.softmax_scale,
            ctx.causal,
            -1,
            -1,
            0.0,
            ctx.deterministic,
            0,
        )
        return (
            dq[..., : q.shape[-1]],
            dk[..., : k.shape[-1]],
            dv[..., : v.shape[-1]],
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


def sm90_replay_fa3(
    q, k, v, cu_q, cu_k, mq, mk, softmax_scale, causal, deterministic, slot, is_recompute, fa3_fwd, fa3_bwd
):
    return _SM90ReplayFA3Fn.apply(
        q,
        k,
        v,
        cu_q,
        cu_k,
        mq,
        mk,
        float(softmax_scale),
        bool(causal),
        bool(deterministic),
        slot,
        bool(is_recompute),
        fa3_fwd,
        fa3_bwd,
    )


class _SM90RMSNormBF16Fn(torch.autograd.Function):
    """128-bit uint4 LDG.E.128/STG.E.128 PTX RMSNorm (BF16 x, BF16/FP32 w) with optional RecomputeScope replay."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, eps: float, slot: dict | None, is_rec: bool) -> torch.Tensor:
        if is_rec and slot is not None and "rms" in slot:
            y, rstd = slot["rms"]
            ctx.save_for_backward(x, w, rstd)
            return y.view_as(y)
        y, rstd = _load_sm90_ext().sm90_rmsnorm_bf16_fwd(x, w, float(eps))
        if not is_rec and slot is not None and _try_acquire_replay_lease(x.device, y.nbytes + rstd.nbytes, slot):
            slot["rms"] = (y.detach(), rstd.detach())
        ctx.save_for_backward(x, w, rstd)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, w, rstd = ctx.saved_tensors
        dx, dw = _load_sm90_ext().sm90_rmsnorm_bf16_bwd(dy, x, w, rstd)
        return dx, dw, None, None, None


def sm90_rmsnorm_bf16(
    x: torch.Tensor, w: torch.Tensor, eps: float, slot: dict | None = None, is_rec: bool = False
) -> torch.Tensor:
    return _SM90RMSNormBF16Fn.apply(x, w, float(eps), slot, bool(is_rec))


__all__ = [
    "CPP_FORWARD_DECLS",
    "CUDA_SRC",
    "NVCC_FLAGS",
    "_get_side_stream",
    "_is_plain_bf16_linear",
    "_is_sharded_dtensor",
    "_is_sm90_available",
    "_is_sm90_cuda",
    "_load_sm90_ext",
    "_resolve_norm_ngroups",
    "_sm90_ready",
    "_try_acquire_replay_lease",
    "causal_lm_ptx_softcap_loss",
    "get_build_dir",
    "launch_async_active_labels",
    "prewarm_sm90_ext",
    "sm90_active_logprobs",
    "sm90_fused_mamba2_core",
    "sm90_fused_nemotron_mlp",
    "sm90_mamba2_ssd",
    "sm90_moe_gather_reduce",
    "sm90_moe_router_linear_fp32",
    "sm90_moe_router_topk_sigmoid",
    "sm90_moe_weighted_unpermute_bwd",
    "sm90_relu2",
    "sm90_replay_fa3",
    "sm90_replay_linear",
    "sm90_rmsnorm_bf16",
    "sm90_rmsnorm_gated",
]
