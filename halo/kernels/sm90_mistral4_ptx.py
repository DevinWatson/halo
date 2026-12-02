"""Pure Hopper (sm_90a) CUDA C++ + Inline PTX kernels for Mistral Small 4 (119B MoE + MLA).

Provides zero-spill, zero-atomic, bitwise-deterministic strided GLU, MoE permute/unpermute,
match.any counting sort, MLA QKV prep + YARN RoPE + Llama-4 scaling, router top-k, and CE.
"""

from __future__ import annotations

import hashlib
import os
import sys
import threading
from pathlib import Path
from typing import Any

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_PTX_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

_MISTRAL4_CPP_SRC = r"""
#include <torch/extension.h>
#include <vector>

torch::Tensor glu_strided_fwd_cuda(
    torch::Tensor gate,
    torch::Tensor up,
    int64_t activation,
    double alpha,
    double limit,
    bool clamp_activated,
    bool up_plus_one
);

void glu_strided_bwd_cuda(
    torch::Tensor gate,
    torch::Tensor up,
    torch::Tensor dout,
    torch::Tensor dgate,
    torch::Tensor dup,
    int64_t activation,
    double alpha,
    double limit,
    bool clamp_activated,
    bool up_plus_one
);

void glu_strided_bwd_with_act_cuda(
    torch::Tensor gate,
    torch::Tensor up,
    torch::Tensor dout,
    torch::Tensor dgate,
    torch::Tensor dup,
    torch::Tensor act_out,
    int64_t activation,
    double alpha,
    double limit,
    bool clamp_activated,
    bool up_plus_one
);

torch::Tensor router_bf16_fp32_fwd_cuda(torch::Tensor x, torch::Tensor w);
torch::Tensor router_bf16_fp32_bwd_dx_cuda(torch::Tensor dy, torch::Tensor w);
torch::Tensor router_bf16_fp32_bwd_dw_cuda(torch::Tensor dy, torch::Tensor x);

torch::Tensor moe_gather_permute_fwd_cuda(
    torch::Tensor tokens,
    torch::Tensor sorted_token_idx
);

torch::Tensor moe_gather_reduce_cuda(
    torch::Tensor src,
    torch::Tensor inv_map,
    c10::optional<torch::Tensor> weight_opt
);

std::vector<torch::Tensor> moe_weighted_unpermute_bwd_cuda(
    torch::Tensor grad_out,
    c10::optional<torch::Tensor> expert_out_opt,
    torch::Tensor weights,
    torch::Tensor token_idx,
    bool need_weight_grad
);

std::vector<torch::Tensor> moe_route_hist_scan_cuda(
    torch::Tensor experts,
    int64_t num_local_experts,
    int64_t n_valid
);

std::vector<torch::Tensor> moe_route_place_cuda(
    torch::Tensor experts,
    torch::Tensor weights,
    torch::Tensor shift,
    int64_t num_local_experts,
    int64_t n_valid
);

std::vector<torch::Tensor> mistral4_rope_scale_fwd_cuda(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor cos,
    torch::Tensor sin,
    c10::optional<torch::Tensor> q_scale_opt,
    c10::optional<torch::Tensor> position_ids_opt,
    int64_t nope_dim,
    int64_t rot_dim,
    bool interleaved,
    bool deinterleave_out,
    bool seq_first,
    bool use_pos_scale,
    double beta,
    double orig_max_pe
);

std::vector<torch::Tensor> mistral4_rope_scale_bwd_cuda(
    torch::Tensor dq_out,
    torch::Tensor dk_out,
    torch::Tensor cos,
    torch::Tensor sin,
    c10::optional<torch::Tensor> q_scale_opt,
    c10::optional<torch::Tensor> position_ids_opt,
    int64_t nope_dim,
    int64_t rot_dim,
    bool interleaved,
    bool deinterleave_out,
    bool seq_first,
    bool use_pos_scale,
    double beta,
    double orig_max_pe
);

std::vector<torch::Tensor> ptx_ce_fwd_cuda(
    torch::Tensor logits,
    torch::Tensor target,
    int64_t ignore_index
);

torch::Tensor ptx_ce_bwd_cuda(
    torch::Tensor logits,
    torch::Tensor target,
    torch::Tensor lse,
    torch::Tensor grad_row_scale,
    int64_t ignore_index
);

std::vector<torch::Tensor> mistral4_router_softmax_topk_fwd_cuda(
    torch::Tensor logits,
    c10::optional<torch::Tensor> bias_opt,
    int64_t top_k,
    bool norm_topk_prob,
    double routed_scaling_factor,
    double eps
);

torch::Tensor mistral4_router_softmax_topk_bwd_cuda(
    torch::Tensor grad_weights,
    torch::Tensor logits,
    torch::Tensor topk_indices,
    torch::Tensor lse_log2,
    bool norm_topk_prob,
    double routed_scaling_factor,
    double eps
);

std::vector<torch::Tensor> mistral4_mla_prep_qkv_fwd_cuda(
    torch::Tensor q_bshd,
    torch::Tensor kv_bshd,
    torch::Tensor k_rot_shared,
    torch::Tensor cos,
    torch::Tensor sin,
    c10::optional<torch::Tensor> q_scale_opt,
    c10::optional<torch::Tensor> position_ids_opt,
    int64_t nope_dim,
    int64_t rot_dim,
    int64_t v_dim,
    bool interleaved,
    bool deinterleave_out,
    bool pad_v_to_qk,
    bool out_bshd,
    bool use_pos_scale,
    double beta,
    double orig_max_pe
);

std::vector<torch::Tensor> mistral4_mla_prep_qkv_bwd_cuda(
    torch::Tensor dq_out,
    torch::Tensor dk_out,
    torch::Tensor dv_out,
    torch::Tensor cos,
    torch::Tensor sin,
    c10::optional<torch::Tensor> q_scale_opt,
    c10::optional<torch::Tensor> position_ids_opt,
    int64_t nope_dim,
    int64_t rot_dim,
    int64_t v_dim,
    bool interleaved,
    bool deinterleave_out,
    bool use_pos_scale,
    double beta,
    double orig_max_pe
);
"""

_MISTRAL4_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <vector>

#include "sm90_ptx_primitives.cuh"

using namespace halo_sm90;

namespace {

template <typename T>
inline T* tptr(torch::Tensor& t);
template <> inline float* tptr<float>(torch::Tensor& t) { return t.data_ptr<float>(); }
template <> inline __nv_bfloat16* tptr<__nv_bfloat16>(torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }
template <> inline __half* tptr<__half>(torch::Tensor& t) { return reinterpret_cast<__half*>(t.data_ptr<at::Half>()); }

template <typename T>
inline const T* tcptr(const torch::Tensor& t);
template <> inline const float* tcptr<float>(const torch::Tensor& t) { return t.data_ptr<float>(); }
template <> inline const __nv_bfloat16* tcptr<__nv_bfloat16>(const torch::Tensor& t) { return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }
template <> inline const __half* tcptr<__half>(const torch::Tensor& t) { return reinterpret_cast<const __half*>(t.data_ptr<at::Half>()); }

// ============================================================================
// 1. Zero-Copy Strided / Packed GLU Kernels (SiLU, tanh-GELU, Clamped-SiLU)
// ============================================================================

template <int ACT, bool CLAMP_ACT, bool UP_PLUS_ONE>
__device__ __forceinline__ float eval_glu_fwd(float g, float u, float alpha, float limit) {
    if constexpr (ACT == 0) {
        return (g * ptx_fast_sigmoid_f32(g)) * u;
    } else if constexpr (ACT == 1) {
        float k = PTX_SQRT_2_OVER_PI * (g + PTX_GELU_K * g * g * g);
        float t = ptx_fast_tanh_f32(k);
        return (0.5f * g * (1.0f + t)) * u;
    } else {
        float ug = fminf(fmaxf(u, -limit), limit);
        if constexpr (UP_PLUS_ONE) ug += 1.0f;
        float ga = CLAMP_ACT ? g : fminf(g, limit);
        float s = ptx_fast_sigmoid_f32(ga * alpha);
        float glu = ga * s;
        float act = CLAMP_ACT ? fminf(glu, limit) : glu;
        return act * ug;
    }
}

template <int ACT, bool CLAMP_ACT, bool UP_PLUS_ONE, bool EMIT_ACT>
__device__ __forceinline__ void eval_glu_bwd(
    float dout, float g, float u, float alpha, float limit, float& dg, float& du, float& act_out
) {
    if constexpr (ACT == 0) {
        float s = ptx_fast_sigmoid_f32(g);
        float act = g * s;
        dg = dout * u * (s * (1.0f + g * (1.0f - s)));
        du = dout * act;
        if constexpr (EMIT_ACT) act_out = act * u;
    } else if constexpr (ACT == 1) {
        float g2 = g * g;
        float k = PTX_SQRT_2_OVER_PI * (g + PTX_GELU_K * g2 * g);
        float t = ptx_fast_tanh_f32(k);
        float act = 0.5f * g * (1.0f + t);
        float dk = PTX_SQRT_2_OVER_PI * (1.0f + 3.0f * PTX_GELU_K * g2);
        float dact = 0.5f * (1.0f + t) + 0.5f * g * (1.0f - t * t) * dk;
        dg = dout * u * dact;
        du = dout * act;
        if constexpr (EMIT_ACT) act_out = act * u;
    } else {
        float ug = fminf(fmaxf(u, -limit), limit);
        if constexpr (UP_PLUS_ONE) ug += 1.0f;
        float ga = CLAMP_ACT ? g : fminf(g, limit);
        float s = ptx_fast_sigmoid_f32(ga * alpha);
        float glu = ga * s;
        float act = CLAMP_ACT ? fminf(glu, limit) : glu;
        float dglu = s + ga * alpha * s * (1.0f - s);
        float g_in = (CLAMP_ACT ? (glu <= limit) : (g <= limit)) ? 1.0f : 0.0f;
        float u_in = (u >= -limit && u <= limit) ? 1.0f : 0.0f;
        dg = dout * ug * dglu * g_in;
        du = dout * act * u_in;
        if constexpr (EMIT_ACT) act_out = act * ug;
    }
}

template <typename T, int ACT, bool CLAMP_ACT, bool UP_PLUS_ONE>
__global__ __launch_bounds__(256, 4)
void glu_strided_fwd_ptx_kernel(
    const T* __restrict__ Gate,
    const T* __restrict__ Up,
    T* __restrict__ Out,
    int64_t n_rows,
    int64_t width,
    int64_t sg,
    int64_t su,
    float alpha,
    float limit,
    bool is_vec128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int64_t tid = threadIdx.x;

    if (is_vec128) {
        const int64_t n_vec = width / VEC;
        if (n_vec >= 64) {
            for (int64_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
                const T* g_row = Gate + row * sg;
                const T* u_row = Up + row * su;
                T* o_row = Out + row * width;
                for (int64_t vc = tid; vc < n_vec; vc += blockDim.x) {
                    float gv[VEC], uv[VEC], ov[VEC];
                    PtxVecTraits<T>::load128(g_row + vc * VEC, gv);
                    PtxVecTraits<T>::load128(u_row + vc * VEC, uv);
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) {
                        ov[i] = eval_glu_fwd<ACT, CLAMP_ACT, UP_PLUS_ONE>(gv[i], uv[i], alpha, limit);
                    }
                    PtxVecTraits<T>::store128(o_row + vc * VEC, ov);
                }
            }
        } else {
            const int64_t total_v = n_rows * n_vec;
            const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
            for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid; idx < total_v; idx += step) {
                const int64_t row = idx / n_vec;
                const int64_t vc = idx - row * n_vec;
                float gv[VEC], uv[VEC], ov[VEC];
                PtxVecTraits<T>::load128(Gate + row * sg + vc * VEC, gv);
                PtxVecTraits<T>::load128(Up + row * su + vc * VEC, uv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    ov[i] = eval_glu_fwd<ACT, CLAMP_ACT, UP_PLUS_ONE>(gv[i], uv[i], alpha, limit);
                }
                PtxVecTraits<T>::store128(Out + row * width + vc * VEC, ov);
            }
        }
        return;
    }

    const int64_t total = n_rows * width;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid; idx < total; idx += step) {
        const int64_t row = idx / width;
        const int64_t col = idx - row * width;
        float g = PtxVecTraits<T>::to_f32(Gate[row * sg + col]);
        float u = PtxVecTraits<T>::to_f32(Up[row * su + col]);
        Out[idx] = PtxVecTraits<T>::from_f32(eval_glu_fwd<ACT, CLAMP_ACT, UP_PLUS_ONE>(g, u, alpha, limit));
    }
}

template <typename T, int ACT, bool CLAMP_ACT, bool UP_PLUS_ONE, bool EMIT_ACT>
__global__ __launch_bounds__(256, 2)
void glu_strided_bwd_ptx_kernel(
    const T* __restrict__ Gate,
    const T* __restrict__ Up,
    const T* __restrict__ dOut,
    T* __restrict__ dGate,
    T* __restrict__ dUp,
    T* __restrict__ ActOut,
    int64_t n_rows,
    int64_t width,
    int64_t sg,
    int64_t su,
    int64_t sdg,
    int64_t sdu,
    float alpha,
    float limit,
    bool is_vec128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int64_t tid = threadIdx.x;

    if (is_vec128) {
        const int64_t n_vec = width / VEC;
        if (n_vec >= 64) {
            for (int64_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
                const T* g_row = Gate + row * sg;
                const T* u_row = Up + row * su;
                const T* do_row = dOut + row * width;
                T* dg_row = dGate + row * sdg;
                T* du_row = dUp + row * sdu;
                T* act_row = EMIT_ACT ? (ActOut + row * width) : nullptr;
                for (int64_t vc = tid; vc < n_vec; vc += blockDim.x) {
                    float gv[VEC], uv[VEC], dov[VEC], dgv[VEC], duv[VEC];
                    PtxVecTraits<T>::load128(g_row + vc * VEC, gv);
                    PtxVecTraits<T>::load128(u_row + vc * VEC, uv);
                    PtxVecTraits<T>::load128(do_row + vc * VEC, dov);
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) {
                        float act_v = 0.0f;
                        eval_glu_bwd<ACT, CLAMP_ACT, UP_PLUS_ONE, EMIT_ACT>(
                            dov[i], gv[i], uv[i], alpha, limit, dgv[i], duv[i], act_v);
                        if constexpr (EMIT_ACT) dov[i] = act_v;
                    }
                    PtxVecTraits<T>::store128(dg_row + vc * VEC, dgv);
                    PtxVecTraits<T>::store128(du_row + vc * VEC, duv);
                    if constexpr (EMIT_ACT) PtxVecTraits<T>::store128(act_row + vc * VEC, dov);
                }
            }
        } else {
            const int64_t total_v = n_rows * n_vec;
            const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
            for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid; idx < total_v; idx += step) {
                const int64_t row = idx / n_vec;
                const int64_t vc = idx - row * n_vec;
                float gv[VEC], uv[VEC], dov[VEC], dgv[VEC], duv[VEC];
                PtxVecTraits<T>::load128(Gate + row * sg + vc * VEC, gv);
                PtxVecTraits<T>::load128(Up + row * su + vc * VEC, uv);
                PtxVecTraits<T>::load128(dOut + row * width + vc * VEC, dov);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float act_v = 0.0f;
                    eval_glu_bwd<ACT, CLAMP_ACT, UP_PLUS_ONE, EMIT_ACT>(
                        dov[i], gv[i], uv[i], alpha, limit, dgv[i], duv[i], act_v);
                    if constexpr (EMIT_ACT) dov[i] = act_v;
                }
                PtxVecTraits<T>::store128(dGate + row * sdg + vc * VEC, dgv);
                PtxVecTraits<T>::store128(dUp + row * sdu + vc * VEC, duv);
                if constexpr (EMIT_ACT) PtxVecTraits<T>::store128(ActOut + row * width + vc * VEC, dov);
            }
        }
        return;
    }

    const int64_t total = n_rows * width;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid; idx < total; idx += step) {
        const int64_t row = idx / width;
        const int64_t col = idx - row * width;
        float g = PtxVecTraits<T>::to_f32(Gate[row * sg + col]);
        float u = PtxVecTraits<T>::to_f32(Up[row * su + col]);
        float dov = PtxVecTraits<T>::to_f32(dOut[idx]);
        float dg, du, act_v = 0.0f;
        eval_glu_bwd<ACT, CLAMP_ACT, UP_PLUS_ONE, EMIT_ACT>(dov, g, u, alpha, limit, dg, du, act_v);
        dGate[row * sdg + col] = PtxVecTraits<T>::from_f32(dg);
        dUp[row * sdu + col] = PtxVecTraits<T>::from_f32(du);
        if constexpr (EMIT_ACT) ActOut[idx] = PtxVecTraits<T>::from_f32(act_v);
    }
}

// ============================================================================
// 2. Vectorized uint4 Atomic-Free MoE Permute / Unpermute Kernels
// ============================================================================

template <typename T>
__global__ __launch_bounds__(256, 4)
void moe_gather_permute_fwd_ptx_kernel(
    const T* __restrict__ Tokens,
    const int64_t* __restrict__ SortedIdx,
    T* __restrict__ Out,
    int64_t n_sorted,
    int64_t hidden,
    int64_t tok_stride,
    bool is_vec128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int tid = threadIdx.x;
    if (is_vec128) {
        const int64_t n_vec = hidden / VEC;
        const int64_t tok_vstride = tok_stride / VEC;
        const uint4* tok_v = reinterpret_cast<const uint4*>(Tokens);
        uint4* out_v = reinterpret_cast<uint4*>(Out);
        for (int64_t row = blockIdx.x; row < n_sorted; row += gridDim.x) {
            const int64_t src_row = SortedIdx[row];
            const uint4* src = tok_v + src_row * tok_vstride;
            uint4* dst = out_v + row * n_vec;
            for (int64_t vc = tid; vc < n_vec; vc += blockDim.x) {
                ptx_stg128(dst + vc, ptx_ldg128(src + vc));
            }
        }
        return;
    }
    for (int64_t row = blockIdx.x; row < n_sorted; row += gridDim.x) {
        const int64_t src_row = SortedIdx[row];
        const T* src = Tokens + src_row * tok_stride;
        T* dst = Out + row * hidden;
        for (int64_t c = tid; c < hidden; c += blockDim.x) {
            dst[c] = src[c];
        }
    }
}

template <typename T, bool HAS_W>
__global__ __launch_bounds__(256, 2)
void moe_gather_reduce_ptx_kernel(
    const T* __restrict__ Src,
    const float* __restrict__ Weight,
    const int64_t* __restrict__ InvMap,
    T* __restrict__ Out,
    int64_t n_out,
    int64_t n_src,
    int64_t hidden,
    int64_t src_stride,
    int64_t top_k,
    bool is_vec128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    __shared__ int64_t s_idx[64];
    __shared__ float s_w[64];
    const int tid = threadIdx.x;
    const bool use_smem = (top_k <= 64);

    for (int64_t row = blockIdx.x; row < n_out; row += gridDim.x) {
        const int64_t* imap_row = InvMap + row * top_k;
        if (use_smem) {
            if (tid < top_k) {
                int64_t sr = imap_row[tid];
                s_idx[tid] = sr;
                if constexpr (HAS_W) {
                    s_w[tid] = (sr >= 0 && sr < n_src) ? Weight[sr] : 0.0f;
                }
            }
            __syncthreads();
        }

        if (is_vec128) {
            const int64_t n_vec = hidden / VEC;
            for (int64_t vc = tid; vc < n_vec; vc += blockDim.x) {
                float acc[VEC];
                #pragma unroll
                for (int i = 0; i < VEC; ++i) acc[i] = 0.0f;
                for (int64_t k = 0; k < top_k; ++k) {
                    const int64_t sr = use_smem ? s_idx[k] : imap_row[k];
                    if (sr >= 0 && sr < n_src) {
                        float v[VEC];
                        PtxVecTraits<T>::load128(Src + sr * src_stride + vc * VEC, v);
                        if constexpr (HAS_W) {
                            const float w = use_smem ? s_w[k] : Weight[sr];
                            #pragma unroll
                            for (int i = 0; i < VEC; ++i) acc[i] = fmaf(v[i], w, acc[i]);
                        } else {
                            #pragma unroll
                            for (int i = 0; i < VEC; ++i) acc[i] += v[i];
                        }
                    }
                }
                PtxVecTraits<T>::store128(Out + row * hidden + vc * VEC, acc);
            }
        } else {
            for (int64_t c = tid; c < hidden; c += blockDim.x) {
                float acc = 0.0f;
                for (int64_t k = 0; k < top_k; ++k) {
                    const int64_t sr = use_smem ? s_idx[k] : imap_row[k];
                    if (sr >= 0 && sr < n_src) {
                        float v = PtxVecTraits<T>::to_f32(Src[sr * src_stride + c]);
                        if constexpr (HAS_W) {
                            const float w = use_smem ? s_w[k] : Weight[sr];
                            acc = fmaf(v, w, acc);
                        } else {
                            acc += v;
                        }
                    }
                }
                Out[row * hidden + c] = PtxVecTraits<T>::from_f32(acc);
            }
        }
        if (use_smem) __syncthreads();
    }
}

template <typename T, bool NEED_WG>
__global__ __launch_bounds__(256, 2)
void moe_weighted_unpermute_bwd_ptx_kernel(
    const T* __restrict__ GradOut,
    const T* __restrict__ ExpertOut,
    const float* __restrict__ Weight,
    const int64_t* __restrict__ TokenIdx,
    T* __restrict__ GradExpert,
    float* __restrict__ GradWeight,
    int64_t n_sorted,
    int64_t hidden,
    int64_t grad_out_stride,
    bool is_vec128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    constexpr int NUM_WARPS = 8;
    __shared__ float smem_warp[NUM_WARPS];
    const int tid = threadIdx.x;

    for (int64_t row = blockIdx.x; row < n_sorted; row += gridDim.x) {
        const int64_t tok = TokenIdx[row];
        const float w = Weight[row];
        const T* go_row = GradOut + tok * grad_out_stride;
        T* ge_row = GradExpert + row * hidden;
        const T* eo_row = NEED_WG ? (ExpertOut + row * hidden) : nullptr;
        float dot = 0.0f;

        if (is_vec128) {
            const int64_t n_vec = hidden / VEC;
            for (int64_t vc = tid; vc < n_vec; vc += blockDim.x) {
                float gv[VEC], gev[VEC];
                PtxVecTraits<T>::load128(go_row + vc * VEC, gv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) gev[i] = gv[i] * w;
                PtxVecTraits<T>::store128(ge_row + vc * VEC, gev);
                if constexpr (NEED_WG) {
                    float yv[VEC];
                    PtxVecTraits<T>::load128(eo_row + vc * VEC, yv);
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) dot = fmaf(gv[i], yv[i], dot);
                }
            }
        } else {
            for (int64_t c = tid; c < hidden; c += blockDim.x) {
                float gv = PtxVecTraits<T>::to_f32(go_row[c]);
                ge_row[c] = PtxVecTraits<T>::from_f32(gv * w);
                if constexpr (NEED_WG) {
                    float yv = PtxVecTraits<T>::to_f32(eo_row[c]);
                    dot = fmaf(gv, yv, dot);
                }
            }
        }

        if constexpr (NEED_WG) {
            float total = block_reduce_sum_f32<NUM_WARPS>(dot, smem_warp);
            if (tid == 0) GradWeight[row] = total;
        }
    }
}

// ============================================================================
// 3. Hopper MATCH.ANY O(N) Atomic-Free MoE Route Counting Sort Kernels
// ============================================================================

template <int TOP_K_SHIFT>
__global__ __launch_bounds__(256, 4)
void moe_route_hist_ptx_kernel(
    const int64_t* __restrict__ Experts,
    int32_t* __restrict__ Hist,
    int64_t n_rows,
    int64_t top_k,
    int64_t n_local,
    int64_t rows_per_block
) {
    extern __shared__ uint16_t warp_cnt[]; // 8 * n_local
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t slots_per_block = rows_per_block * top_k;

    for (int64_t i = tid; i < 8 * n_local; i += 256) {
        warp_cnt[i] = 0;
    }
    __syncthreads();

    int e = -1;
    if (tid < slots_per_block) {
        int64_t r_loc, k;
        if constexpr (TOP_K_SHIFT > 0) {
            r_loc = tid >> TOP_K_SHIFT;
            k = tid & ((1 << TOP_K_SHIFT) - 1);
        } else {
            r_loc = tid / top_k;
            k = tid - r_loc * top_k;
        }
        const int64_t row = static_cast<int64_t>(blockIdx.x) * rows_per_block + r_loc;
        if (row < n_rows) {
            int64_t e64 = Experts[row * top_k + k];
            if (e64 >= 0 && e64 < n_local) e = static_cast<int>(e64);
        }
    }

    const uint32_t mask = __match_any_sync(0xffffffffu, e);
    if (e >= 0) {
        const uint32_t lt_mask = (1u << lane) - 1u;
        if (__popc(mask & lt_mask) == 0) {
            warp_cnt[warp * n_local + e] = static_cast<uint16_t>(__popc(mask));
        }
    }
    __syncthreads();

    int32_t* hist_row = Hist + static_cast<int64_t>(blockIdx.x) * n_local;
    for (int64_t e_idx = tid; e_idx < n_local; e_idx += 256) {
        int32_t sum = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sum += static_cast<int32_t>(warp_cnt[w * n_local + e_idx]);
        }
        hist_row[e_idx] = sum;
    }
}

__global__ __launch_bounds__(256, 1)
void moe_route_scan_ptx_kernel(
    const int32_t* __restrict__ Hist,
    int32_t* __restrict__ Offs,
    int32_t* __restrict__ Shift,
    int32_t* __restrict__ Ok,
    int64_t n_blocks,
    int64_t n_local,
    int64_t n_valid
) {
    extern __shared__ int32_t smem_buf[]; // 2 * n_local: [totals | running]
    int32_t* s_totals = smem_buf;
    int32_t* s_running = smem_buf + n_local;
    const int tid = threadIdx.x;

    for (int64_t e = tid; e < n_local; e += 256) {
        int32_t tot = 0;
        for (int64_t b = 0; b < n_blocks; ++b) {
            tot += Hist[b * n_local + e];
        }
        s_totals[e] = tot;
    }
    __syncthreads();

    if (tid == 0) {
        int32_t acc = 0;
        for (int64_t e = 0; e < n_local; ++e) {
            s_running[e] = acc;
            acc += s_totals[e];
            Offs[e] = acc;
        }
        Ok[0] = (static_cast<int64_t>(acc) == n_valid) ? 1 : 0;
    }
    __syncthreads();

    for (int64_t e = tid; e < n_local; e += 256) {
        int32_t run = s_running[e];
        for (int64_t b = 0; b < n_blocks; ++b) {
            Shift[b * n_local + e] = run;
            run += Hist[b * n_local + e];
        }
    }
}

template <typename WT, int TOP_K_SHIFT>
__global__ __launch_bounds__(256, 4)
void moe_route_place_ptx_kernel(
    const int64_t* __restrict__ Experts,
    const WT* __restrict__ Weights,
    const int32_t* __restrict__ Shift,
    int32_t* __restrict__ Dest,
    int64_t* __restrict__ SortedTokenIdx,
    WT* __restrict__ SortedWeights,
    int64_t* __restrict__ SortedExpertIds,
    int64_t* __restrict__ InvMap,
    int64_t n_rows,
    int64_t top_k,
    int64_t n_local,
    int64_t n_valid,
    int64_t rows_per_block
) {
    extern __shared__ int32_t smem_raw[];
    int32_t* s_dest_buf = smem_raw; // 256 int32s
    uint16_t* warp_cnt = reinterpret_cast<uint16_t*>(smem_raw + 256); // 8 * n_local uint16s

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t slots_per_block = rows_per_block * top_k;
    const int64_t block_row0 = static_cast<int64_t>(blockIdx.x) * rows_per_block;

    for (int64_t i = tid; i < 8 * n_local; i += 256) {
        warp_cnt[i] = 0;
    }
    __syncthreads();

    int e = -1;
    int64_t row = -1;
    int64_t slot = -1;
    if (tid < slots_per_block) {
        int64_t r_loc, k;
        if constexpr (TOP_K_SHIFT > 0) {
            r_loc = tid >> TOP_K_SHIFT;
            k = tid & ((1 << TOP_K_SHIFT) - 1);
        } else {
            r_loc = tid / top_k;
            k = tid - r_loc * top_k;
        }
        row = block_row0 + r_loc;
        if (row < n_rows) {
            slot = row * top_k + k;
            int64_t e64 = Experts[slot];
            if (e64 >= 0 && e64 < n_local) e = static_cast<int>(e64);
        }
    }

    const uint32_t mask = __match_any_sync(0xffffffffu, e);
    int rank_in_warp = 0;
    if (e >= 0) {
        const uint32_t lt_mask = (1u << lane) - 1u;
        rank_in_warp = __popc(mask & lt_mask);
        if (rank_in_warp == 0) {
            warp_cnt[warp * n_local + e] = static_cast<uint16_t>(__popc(mask));
        }
    }
    __syncthreads();

    // Exclusive prefix sum across the 8 warps per expert
    for (int64_t e_idx = tid; e_idx < n_local; e_idx += 256) {
        uint16_t acc = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint16_t c = warp_cnt[w * n_local + e_idx];
            warp_cnt[w * n_local + e_idx] = acc;
            acc = static_cast<uint16_t>(acc + c);
        }
    }
    __syncthreads();

    int32_t my_dest = static_cast<int32_t>(n_valid);
    if (slot >= 0) {
        if (e >= 0) {
            const int32_t d = Shift[static_cast<int64_t>(blockIdx.x) * n_local + e]
                            + static_cast<int32_t>(warp_cnt[warp * n_local + e])
                            + rank_in_warp;
            my_dest = d;
            SortedTokenIdx[d] = row;
            SortedWeights[d] = Weights[slot];
            SortedExpertIds[d] = static_cast<int64_t>(e);
        }
        Dest[slot] = my_dest;
    }
    s_dest_buf[tid] = my_dest;
    __syncthreads();

    // Sort each row's top_k destinations in ascending order (non-local n_valid ends up last)
    for (int64_t r_loc = tid; r_loc < rows_per_block; r_loc += 256) {
        const int64_t r = block_row0 + r_loc;
        if (r < n_rows) {
            int32_t* rd = s_dest_buf + r_loc * top_k;
            for (int64_t i = 1; i < top_k; ++i) {
                int32_t key = rd[i];
                int64_t j = i - 1;
                while (j >= 0 && rd[j] > key) {
                    rd[j + 1] = rd[j];
                    --j;
                }
                rd[j + 1] = key;
            }
            int64_t* imap = InvMap + r * top_k;
            for (int64_t i = 0; i < top_k; ++i) {
                imap[i] = static_cast<int64_t>(rd[i]);
            }
        }
    }
}

// ============================================================================
// 4. Fused Interleaved YARN RoPE + Llama-4 Log-Scale Q + MLA Partial RoPE
// ============================================================================

template <typename T, bool IS_BWD, bool HAS_Q_SCALE, bool USE_POS_SCALE>
__global__ __launch_bounds__(128, 4)
void mistral4_rope_scale_ptx_kernel(
    const T* __restrict__ Q_in,
    const T* __restrict__ K_in,
    const T* __restrict__ Cos,
    const T* __restrict__ Sin,
    const float* __restrict__ QScale,
    const int64_t* __restrict__ PosIds,
    T* __restrict__ Q_out,
    T* __restrict__ K_out,
    int64_t B,
    int64_t S,
    int64_t H_q,
    int64_t H_kv,
    int64_t D,
    int64_t nope_dim,
    int64_t rot_dim,
    int64_t q_sb, int64_t q_ss, int64_t q_sh,
    int64_t k_sb, int64_t k_ss, int64_t k_sh,
    int64_t qo_sb, int64_t qo_ss, int64_t qo_sh,
    int64_t ko_sb, int64_t ko_ss, int64_t ko_sh,
    int64_t cs_sb, int64_t cs_ss,
    int64_t qs_sb, int64_t qs_ss,
    bool interleaved,
    bool deinterleave_out,
    bool cs_is_half,
    float beta,
    float inv_orig_max_pe
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t warps_per_grid = static_cast<int64_t>(gridDim.x) * (blockDim.x >> 5);
    const int64_t total_q = B * S * H_q;
    const int64_t total_all = B * S * (H_q + H_kv);
    const int64_t half_rot = rot_dim >> 1;

    for (int64_t wid = static_cast<int64_t>(blockIdx.x) * (blockDim.x >> 5) + warp_in_cta;
         wid < total_all;
         wid += warps_per_grid) {
        const bool is_q = (wid < total_q);
        const int64_t local_id = is_q ? wid : (wid - total_q);
        const int64_t H_cur = is_q ? H_q : H_kv;
        const int64_t h = local_id % H_cur;
        const int64_t bs = local_id / H_cur;
        const int64_t s = bs % S;
        const int64_t b = bs / S;

        const T* src = is_q
            ? (Q_in + b * q_sb + s * q_ss + h * q_sh)
            : (K_in + b * k_sb + s * k_ss + h * k_sh);
        T* dst = is_q
            ? (Q_out + b * qo_sb + s * qo_ss + h * qo_sh)
            : (K_out + b * ko_sb + s * ko_ss + h * ko_sh);
        const T* cos_row = Cos + b * cs_sb + s * cs_ss;
        const T* sin_row = Sin + b * cs_sb + s * cs_ss;

        float q_sc = 1.0f;
        if constexpr (HAS_Q_SCALE) {
            if (is_q) {
                if constexpr (USE_POS_SCALE) {
                    const float pos = static_cast<float>(PosIds[b * qs_sb + s * qs_ss]);
                    const float step_val = floorf(pos * inv_orig_max_pe);
                    q_sc = PtxVecTraits<T>::round_t(1.0f + beta * (ptx_lg2_f32(1.0f + step_val) * PTX_LN2));
                } else {
                    q_sc = PtxVecTraits<T>::round_t(QScale[b * qs_sb + s * qs_ss]);
                }
            }
        }

        // 1. Leading NoPE channels [0 .. nope_dim - 1] (128-bit uint4 vectorized when aligned)
        if (nope_dim > 0) {
            constexpr int VEC = PtxVecTraits<T>::VEC;
            const bool nope_vec = ((nope_dim % VEC) == 0) &&
                                  (((reinterpret_cast<uintptr_t>(src) & 15u) == 0u)) &&
                                  (((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u));
            if (nope_vec) {
                const int64_t n_vec = nope_dim / VEC;
                if constexpr (HAS_Q_SCALE) {
                    if (is_q) {
                        for (int64_t vc = lane; vc < n_vec; vc += 32) {
                            float xv[VEC];
                            PtxVecTraits<T>::load128(src + vc * VEC, xv);
                            #pragma unroll
                            for (int i = 0; i < VEC; ++i) xv[i] *= q_sc;
                            PtxVecTraits<T>::store128(dst + vc * VEC, xv);
                        }
                    } else {
                        const uint4* sv = reinterpret_cast<const uint4*>(src);
                        uint4* dv = reinterpret_cast<uint4*>(dst);
                        for (int64_t vc = lane; vc < n_vec; vc += 32) {
                            ptx_stg128(dv + vc, ptx_ldg128(sv + vc));
                        }
                    }
                } else {
                    const uint4* sv = reinterpret_cast<const uint4*>(src);
                    uint4* dv = reinterpret_cast<uint4*>(dst);
                    for (int64_t vc = lane; vc < n_vec; vc += 32) {
                        ptx_stg128(dv + vc, ptx_ldg128(sv + vc));
                    }
                }
            } else {
                for (int64_t d = lane; d < nope_dim; d += 32) {
                    if constexpr (HAS_Q_SCALE) {
                        if (is_q) {
                            dst[d] = PtxVecTraits<T>::from_f32(PtxVecTraits<T>::to_f32(src[d]) * q_sc);
                        } else {
                            dst[d] = src[d];
                        }
                    } else {
                        dst[d] = src[d];
                    }
                }
            }
        }

        // 2. Trailing RoPE channels [nope_dim .. nope_dim + rot_dim - 1]
        const T* r_src = src + nope_dim;
        T* r_dst = dst + nope_dim;
        for (int64_t j = lane; j < half_rot; j += 32) {
            const int64_t in0 = interleaved ? (j << 1) : j;
            const int64_t in1 = interleaved ? ((j << 1) + 1) : (j + half_rot);
            const int64_t out0 = (interleaved && !deinterleave_out) ? (j << 1) : j;
            const int64_t out1 = (interleaved && !deinterleave_out) ? ((j << 1) + 1) : (j + half_rot);

            const int64_t cs_idx0 = cs_is_half ? j : j;
            const int64_t cs_idx1 = cs_is_half ? j : (j + half_rot);
            const float c0 = PtxVecTraits<T>::to_f32(cos_row[cs_idx0]);
            const float s0 = PtxVecTraits<T>::to_f32(sin_row[cs_idx0]);
            const float c1 = PtxVecTraits<T>::to_f32(cos_row[cs_idx1]);
            const float s1 = PtxVecTraits<T>::to_f32(sin_row[cs_idx1]);

            if constexpr (!IS_BWD) {
                float x0 = PtxVecTraits<T>::to_f32(r_src[in0]);
                float x1 = PtxVecTraits<T>::to_f32(r_src[in1]);
                float y0 = x0 * c0 - x1 * s0;
                float y1 = x1 * c1 + x0 * s1;
                if constexpr (HAS_Q_SCALE) {
                    if (is_q) {
                        y0 = PtxVecTraits<T>::round_t(y0) * q_sc;
                        y1 = PtxVecTraits<T>::round_t(y1) * q_sc;
                    }
                }
                r_dst[out0] = PtxVecTraits<T>::from_f32(y0);
                r_dst[out1] = PtxVecTraits<T>::from_f32(y1);
            } else {
                float dy0 = PtxVecTraits<T>::to_f32(r_src[out0]);
                float dy1 = PtxVecTraits<T>::to_f32(r_src[out1]);
                if constexpr (HAS_Q_SCALE) {
                    if (is_q) {
                        dy0 *= q_sc;
                        dy1 *= q_sc;
                    }
                }
                float dx0 = dy0 * c0 + dy1 * s1;
                float dx1 = -dy0 * s0 + dy1 * c1;
                r_dst[in0] = PtxVecTraits<T>::from_f32(dx0);
                r_dst[in1] = PtxVecTraits<T>::from_f32(dx1);
            }
        }

        // 3. Any tail past nope_dim + rot_dim
        for (int64_t d = nope_dim + rot_dim + lane; d < D; d += 32) {
            if constexpr (HAS_Q_SCALE) {
                if (is_q) {
                    dst[d] = PtxVecTraits<T>::from_f32(PtxVecTraits<T>::to_f32(src[d]) * q_sc);
                } else {
                    dst[d] = src[d];
                }
            } else {
                dst[d] = src[d];
            }
        }
    }
}

// ============================================================================
// 5. Saved-LSE Pure PTX Cross-Entropy (Zero Extra Logits VRAM, Zero Triton)
// ============================================================================

template <typename T>
__global__ __launch_bounds__(512, 1)
void ptx_ce_fwd_kernel(
    const T* __restrict__ Logits,
    const int64_t* __restrict__ Target,
    float* __restrict__ LossOut,
    float* __restrict__ LseOut,
    int64_t n_rows,
    int64_t vocab_size,
    int64_t stride_row,
    int64_t ignore_index
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    constexpr int BLOCK_THREADS = 512;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    __shared__ float smem_warp[NUM_WARPS];
    const int tid = threadIdx.x;

    for (int64_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
        const int64_t tgt = Target[row];
        if (tgt == ignore_index || tgt < 0 || tgt >= vocab_size) {
            if (tid == 0) {
                LossOut[row] = 0.0f;
                LseOut[row] = 0.0f;
            }
            continue;
        }
        const T* row_ptr = Logits + row * stride_row;
        const bool vec_ok = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
        const int64_t n_vec = vec_ok ? (vocab_size / VEC) : 0;
        const int64_t tail = n_vec * VEC;

        float m_t = -INFINITY;
        float l_t = 0.0f;
        for (int64_t v = tid; v < n_vec; v += BLOCK_THREADS) {
            float xv[VEC];
            PtxVecTraits<T>::load128(row_ptr + v * VEC, xv);
            float vmax = -INFINITY;
            #pragma unroll
            for (int i = 0; i < VEC; ++i) vmax = fmaxf(vmax, xv[i]);
            if (vmax > m_t) {
                l_t = (m_t == -INFINITY) ? 0.0f : (l_t * ptx_ex2_f32((m_t - vmax) * PTX_LOG2E));
                m_t = vmax;
            }
            #pragma unroll
            for (int i = 0; i < VEC; ++i) l_t += ptx_ex2_f32((xv[i] - m_t) * PTX_LOG2E);
        }
        for (int64_t c = tail + tid; c < vocab_size; c += BLOCK_THREADS) {
            float x = PtxVecTraits<T>::to_f32(row_ptr[c]);
            if (x > m_t) {
                l_t = (m_t == -INFINITY) ? 1.0f : (l_t * ptx_ex2_f32((m_t - x) * PTX_LOG2E) + 1.0f);
                m_t = x;
            } else if (m_t > -INFINITY) {
                l_t += ptx_ex2_f32((x - m_t) * PTX_LOG2E);
            }
        }

        const float m_row = block_reduce_max_f32<NUM_WARPS>(m_t, smem_warp);
        const float l_sc = (m_t > -INFINITY && m_row > -INFINITY) ? (l_t * ptx_ex2_f32((m_t - m_row) * PTX_LOG2E)) : 0.0f;
        const float l_row = block_reduce_sum_f32<NUM_WARPS>(l_sc, smem_warp);
        const float lse_log2 = m_row * PTX_LOG2E + ptx_lg2_f32(l_row);

        if (tid == 0) {
            LseOut[row] = lse_log2;
            LossOut[row] = lse_log2 * PTX_LN2 - PtxVecTraits<T>::to_f32(row_ptr[tgt]);
        }
    }
}

template <typename T>
__global__ __launch_bounds__(512, 1)
void ptx_ce_bwd_kernel(
    const T* __restrict__ Logits,
    const int64_t* __restrict__ Target,
    const float* __restrict__ LseLog2,
    const float* __restrict__ RowScale,
    T* __restrict__ GradLogits,
    int64_t n_rows,
    int64_t vocab_size,
    int64_t stride_row,
    int64_t ignore_index
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    constexpr int BLOCK_THREADS = 512;
    const int tid = threadIdx.x;

    for (int64_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
        const T* src_ptr = Logits + row * stride_row;
        T* dst_ptr = GradLogits + row * vocab_size;
        const int64_t tgt = Target[row];
        const bool vec_ok = (((reinterpret_cast<uintptr_t>(src_ptr) & 15u) == 0u) &&
                             ((reinterpret_cast<uintptr_t>(dst_ptr) & 15u) == 0u));
        const int64_t n_vec = vec_ok ? (vocab_size / VEC) : 0;
        const int64_t tail = n_vec * VEC;

        if (tgt == ignore_index || tgt < 0 || tgt >= vocab_size) {
            float zeros[VEC];
            #pragma unroll
            for (int i = 0; i < VEC; ++i) zeros[i] = 0.0f;
            for (int64_t v = tid; v < n_vec; v += BLOCK_THREADS) {
                PtxVecTraits<T>::store128(dst_ptr + v * VEC, zeros);
            }
            for (int64_t c = tail + tid; c < vocab_size; c += BLOCK_THREADS) {
                dst_ptr[c] = PtxVecTraits<T>::from_f32(0.0f);
            }
            continue;
        }

        const float lse_log2 = LseLog2[row];
        const float r_sc = RowScale[row];
        for (int64_t v = tid; v < n_vec; v += BLOCK_THREADS) {
            float xv[VEC], dxv[VEC];
            const int64_t base_c = v * VEC;
            PtxVecTraits<T>::load128(src_ptr + base_c, xv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                float p = ptx_ex2_f32(fmaf(xv[i], PTX_LOG2E, -lse_log2));
                float is_t = ptx_selp_f32((base_c + i) == tgt, 1.0f, 0.0f);
                dxv[i] = (p - is_t) * r_sc;
            }
            PtxVecTraits<T>::store128(dst_ptr + base_c, dxv);
        }
        for (int64_t c = tail + tid; c < vocab_size; c += BLOCK_THREADS) {
            float p = ptx_ex2_f32(fmaf(PtxVecTraits<T>::to_f32(src_ptr[c]), PTX_LOG2E, -lse_log2));
            float is_t = ptx_selp_f32(c == tgt, 1.0f, 0.0f);
            dst_ptr[c] = PtxVecTraits<T>::from_f32((p - is_t) * r_sc);
        }
    }
}

// ============================================================================
// 6. Warp-Per-Token Fused Mistral4 Router (Softmax + Bias + Top-K + Renorm)
// ============================================================================

template <typename T, int MAX_ITEMS, bool HAS_BIAS, bool NORM_TOPK>
__global__ __launch_bounds__(128, 4)
void mistral4_router_softmax_topk_fwd_ptx_kernel(
    const T* __restrict__ Logits,
    const float* __restrict__ Bias,
    int64_t* __restrict__ TopkIndices,
    float* __restrict__ TopkWeights,
    float* __restrict__ LseLog2Out,
    int64_t T_rows,
    int64_t E,
    int64_t stride_row,
    int64_t top_k,
    float routed_scaling_factor,
    float eps
) {
    __shared__ int s_sel_e[4][16];
    __shared__ float s_sel_p[4][16];
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t warps_per_grid = static_cast<int64_t>(gridDim.x) * 4;

    for (int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_cta;
         row < T_rows;
         row += warps_per_grid) {
        const T* row_ptr = Logits + row * stride_row;
        float x[MAX_ITEMS];
        float m = -INFINITY;
        #pragma unroll
        for (int i = 0; i < MAX_ITEMS; ++i) {
            const int e = lane + (i << 5);
            if (e < E) {
                float v = PtxVecTraits<T>::to_f32(row_ptr[e]);
                x[i] = v;
                m = fmaxf(m, v);
            } else {
                x[i] = -INFINITY;
            }
        }
        const float m_row = warp_reduce_max_f32(m);
        float p[MAX_ITEMS];
        float sum_exp = 0.0f;
        #pragma unroll
        for (int i = 0; i < MAX_ITEMS; ++i) {
            const int e = lane + (i << 5);
            if (e < E) {
                float ev = ptx_ex2_f32((x[i] - m_row) * PTX_LOG2E);
                p[i] = ev;
                sum_exp += ev;
            } else {
                p[i] = 0.0f;
            }
        }
        const float total_exp = warp_reduce_sum_f32(sum_exp);
        const float inv_sum = ptx_rcp_rn_f32(total_exp);
        if (lane == 0) {
            LseLog2Out[row] = m_row * PTX_LOG2E + ptx_lg2_f32(total_exp);
        }

        float sel[MAX_ITEMS];
        #pragma unroll
        for (int i = 0; i < MAX_ITEMS; ++i) {
            const int e = lane + (i << 5);
            p[i] *= inv_sum;
            if (e < E) {
                sel[i] = HAS_BIAS ? (p[i] + Bias[e]) : p[i];
            } else {
                sel[i] = -INFINITY;
            }
        }

        float topk_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float best_v = -INFINITY;
            int best_e = E;
            float best_p = 0.0f;
            #pragma unroll
            for (int i = 0; i < MAX_ITEMS; ++i) {
                const int e = lane + (i << 5);
                if (e < E && (sel[i] > best_v || (sel[i] == best_v && e < best_e))) {
                    best_v = sel[i];
                    best_e = e;
                    best_p = p[i];
                }
            }
            // Deterministic warp-butterfly argmax (tie-break by smaller expert id)
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
                int oe = __shfl_xor_sync(0xffffffffu, best_e, offset);
                float op = __shfl_xor_sync(0xffffffffu, best_p, offset);
                if (ov > best_v || (ov == best_v && oe < best_e)) {
                    best_v = ov;
                    best_e = oe;
                    best_p = op;
                }
            }
            #pragma unroll
            for (int i = 0; i < MAX_ITEMS; ++i) {
                if ((lane + (i << 5)) == best_e) {
                    sel[i] = -INFINITY;
                }
            }
            if (lane == 0) {
                s_sel_e[warp_in_cta][k] = best_e;
                s_sel_p[warp_in_cta][k] = best_p;
                topk_sum += best_p;
            }
        }

        if (lane == 0) {
            const float scale = NORM_TOPK ? (routed_scaling_factor * ptx_rcp_rn_f32(topk_sum + eps)) : routed_scaling_factor;
            int64_t* idx_out = TopkIndices + row * top_k;
            float* w_out = TopkWeights + row * top_k;
            for (int k = 0; k < top_k; ++k) {
                idx_out[k] = static_cast<int64_t>(s_sel_e[warp_in_cta][k]);
                w_out[k] = s_sel_p[warp_in_cta][k] * scale;
            }
        }
    }
}

template <typename T, int MAX_ITEMS, bool NORM_TOPK>
__global__ __launch_bounds__(128, 4)
void mistral4_router_softmax_topk_bwd_ptx_kernel(
    const float* __restrict__ GradWeights,
    const T* __restrict__ Logits,
    const int64_t* __restrict__ TopkIndices,
    const float* __restrict__ LseLog2,
    T* __restrict__ GradLogits,
    int64_t T_rows,
    int64_t E,
    int64_t stride_row,
    int64_t top_k,
    float routed_scaling_factor,
    float eps
) {
    __shared__ int s_idx[4][16];
    __shared__ float s_alpha[4][16];
    __shared__ float s_pk[4][16];
    __shared__ float s_gk[4][16];
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t warps_per_grid = static_cast<int64_t>(gridDim.x) * 4;

    for (int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_cta;
         row < T_rows;
         row += warps_per_grid) {
        const T* row_ptr = Logits + row * stride_row;
        T* d_ptr = GradLogits + row * E;
        const float lse_log2 = LseLog2[row];

        float dot_pa = 0.0f;
        if (lane == 0) {
            const int64_t* idx_row = TopkIndices + row * top_k;
            const float* gw_row = GradWeights + row * top_k;
            float sum_p = 0.0f;
            float dot_gp = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                int e = static_cast<int>(idx_row[k]);
                s_idx[warp_in_cta][k] = e;
                float pe = ptx_ex2_f32(fmaf(PtxVecTraits<T>::to_f32(row_ptr[e]), PTX_LOG2E, -lse_log2));
                float ge = gw_row[k];
                s_pk[warp_in_cta][k] = pe;
                s_gk[warp_in_cta][k] = ge;
                sum_p += pe;
                dot_gp = fmaf(ge, pe, dot_gp);
            }
            if constexpr (NORM_TOPK) {
                float inv_s = ptx_rcp_rn_f32(sum_p + eps);
                float c_term = dot_gp * inv_s;
                float sc = routed_scaling_factor * inv_s;
                for (int k = 0; k < top_k; ++k) {
                    float a = sc * (s_gk[warp_in_cta][k] - c_term);
                    s_alpha[warp_in_cta][k] = a;
                    dot_pa = fmaf(s_pk[warp_in_cta][k], a, dot_pa);
                }
            } else {
                for (int k = 0; k < top_k; ++k) {
                    float a = routed_scaling_factor * s_gk[warp_in_cta][k];
                    s_alpha[warp_in_cta][k] = a;
                    dot_pa = fmaf(s_pk[warp_in_cta][k], a, dot_pa);
                }
            }
        }

        __syncwarp();
        dot_pa = __shfl_sync(0xffffffffu, dot_pa, 0);

        #pragma unroll
        for (int i = 0; i < MAX_ITEMS; ++i) {
            const int e = lane + (i << 5);
            if (e < E) {
                float a_e = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    a_e += ptx_selp_f32(e == s_idx[warp_in_cta][k], s_alpha[warp_in_cta][k], 0.0f);
                }
                float pe = ptx_ex2_f32(fmaf(PtxVecTraits<T>::to_f32(row_ptr[e]), PTX_LOG2E, -lse_log2));
                d_ptr[e] = PtxVecTraits<T>::from_f32(pe * (a_e - dot_pa));
            }
        }
        __syncwarp();
    }
}

// ============================================================================
// 7. Single-Launch Fused MLA Q/K/V Prep + BSHD->BHSD + Interleaved YARN RoPE
//    + Llama-4 Log-Scale Q + Shared k_rot Broadcast + Optional V Zero-Pad
// ============================================================================

template <typename T, bool HAS_Q_SCALE, bool USE_POS_SCALE, bool PAD_V>
__global__ __launch_bounds__(128, 4)
void mistral4_mla_prep_qkv_fwd_ptx_kernel(
    const T* __restrict__ Q_bshd,
    const T* __restrict__ KV_bshd,
    const T* __restrict__ KRot_bs,
    const T* __restrict__ Cos,
    const T* __restrict__ Sin,
    const float* __restrict__ QScale,
    const int64_t* __restrict__ PosIds,
    T* __restrict__ Q_out,
    T* __restrict__ K_out,
    T* __restrict__ V_out,
    int64_t B,
    int64_t S,
    int64_t H,
    int64_t nope_dim,
    int64_t rot_dim,
    int64_t v_dim,
    int64_t v_out_dim,
    int64_t q_sb, int64_t q_ss, int64_t q_sh,
    int64_t kv_sb, int64_t kv_ss, int64_t kv_sh,
    int64_t kr_sb, int64_t kr_ss,
    int64_t cs_sb, int64_t cs_ss,
    int64_t qs_sb, int64_t qs_ss,
    bool interleaved,
    bool deinterleave_out,
    bool cs_is_half,
    bool out_bshd,
    float beta,
    float inv_orig_max_pe,
    int64_t orig_max_pe_i,
    int orig_max_pe_shift
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t warps_per_grid = static_cast<int64_t>(gridDim.x) * 4;
    const int64_t total_heads = B * S * H;
    const int64_t qk_dim = nope_dim + rot_dim;
    const int64_t half_rot = rot_dim >> 1;

    for (int64_t wid = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_cta;
         wid < total_heads;
         wid += warps_per_grid) {
        const int64_t h = wid % H;
        const int64_t bs = wid / H;
        const int64_t s = bs % S;
        const int64_t b = bs / S;

        const T* q_src = Q_bshd + b * q_sb + s * q_ss + h * q_sh;
        const T* kv_src = KV_bshd + b * kv_sb + s * kv_ss + h * kv_sh;
        const T* kr_src = KRot_bs + b * kr_sb + s * kr_ss;
        const T* cos_row = Cos + b * cs_sb + s * cs_ss;
        const T* sin_row = Sin + b * cs_sb + s * cs_ss;

        const int64_t dst_idx = out_bshd ? wid : ((b * H + h) * S + s);
        T* q_dst = Q_out + dst_idx * qk_dim;
        T* k_dst = K_out + dst_idx * qk_dim;
        T* v_dst = V_out + dst_idx * v_out_dim;

        float q_sc = 1.0f;
        if constexpr (HAS_Q_SCALE) {
            if constexpr (USE_POS_SCALE) {
                const int64_t pos_i = PosIds[b * qs_sb + s * qs_ss];
                float step_val;
                if (orig_max_pe_shift >= 0 && pos_i >= 0) {
                    step_val = static_cast<float>(pos_i >> orig_max_pe_shift);
                } else if (orig_max_pe_i > 0 && pos_i >= 0) {
                    step_val = static_cast<float>(pos_i / orig_max_pe_i);
                } else {
                    step_val = floorf(static_cast<float>(pos_i) * inv_orig_max_pe);
                }
                q_sc = PtxVecTraits<T>::round_t(1.0f + beta * (ptx_lg2_f32(1.0f + step_val) * PTX_LN2));
            } else {
                q_sc = PtxVecTraits<T>::round_t(QScale[b * qs_sb + s * qs_ss]);
            }
        }

        // 1. Q NoPE (128-bit uint4) + K NoPE (raw uint4 copy)
        const bool nope_vec = ((nope_dim % VEC) == 0) &&
                              (((reinterpret_cast<uintptr_t>(q_src) & 15u) == 0u)) &&
                              (((reinterpret_cast<uintptr_t>(q_dst) & 15u) == 0u)) &&
                              (((reinterpret_cast<uintptr_t>(kv_src) & 15u) == 0u)) &&
                              (((reinterpret_cast<uintptr_t>(k_dst) & 15u) == 0u));
        if (nope_vec) {
            const int64_t n_vec = nope_dim / VEC;
            const uint4* k_sv = reinterpret_cast<const uint4*>(kv_src);
            uint4* k_dv = reinterpret_cast<uint4*>(k_dst);
            for (int64_t vc = lane; vc < n_vec; vc += 32) {
                if constexpr (HAS_Q_SCALE) {
                    float qv[VEC];
                    PtxVecTraits<T>::load128(q_src + vc * VEC, qv);
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) qv[i] *= q_sc;
                    PtxVecTraits<T>::store128(q_dst + vc * VEC, qv);
                } else {
                    ptx_stg128(reinterpret_cast<uint4*>(q_dst) + vc, ptx_ldg128(reinterpret_cast<const uint4*>(q_src) + vc));
                }
                ptx_stg128(k_dv + vc, ptx_ldg128(k_sv + vc));
            }
        } else {
            for (int64_t d = lane; d < nope_dim; d += 32) {
                if constexpr (HAS_Q_SCALE) {
                    q_dst[d] = PtxVecTraits<T>::from_f32(PtxVecTraits<T>::to_f32(q_src[d]) * q_sc);
                } else {
                    q_dst[d] = q_src[d];
                }
                k_dst[d] = kv_src[d];
            }
        }

        // 2. Q RoPE + broadcast-rotated K RoPE (interleaved or rotate-half)
        const T* qr_src = q_src + nope_dim;
        T* qr_dst = q_dst + nope_dim;
        T* kr_dst = k_dst + nope_dim;
        for (int64_t j = lane; j < half_rot; j += 32) {
            const int64_t in0 = interleaved ? (j << 1) : j;
            const int64_t in1 = interleaved ? ((j << 1) + 1) : (j + half_rot);
            const int64_t out0 = (interleaved && !deinterleave_out) ? (j << 1) : j;
            const int64_t out1 = (interleaved && !deinterleave_out) ? ((j << 1) + 1) : (j + half_rot);
            const int64_t cs_idx0 = j;
            const int64_t cs_idx1 = cs_is_half ? j : (j + half_rot);
            const float c0 = PtxVecTraits<T>::to_f32(cos_row[cs_idx0]);
            const float s0 = PtxVecTraits<T>::to_f32(sin_row[cs_idx0]);
            const float c1 = PtxVecTraits<T>::to_f32(cos_row[cs_idx1]);
            const float s1 = PtxVecTraits<T>::to_f32(sin_row[cs_idx1]);

            float qx0 = PtxVecTraits<T>::to_f32(qr_src[in0]);
            float qx1 = PtxVecTraits<T>::to_f32(qr_src[in1]);
            float qy0 = qx0 * c0 - qx1 * s0;
            float qy1 = qx1 * c1 + qx0 * s1;
            if constexpr (HAS_Q_SCALE) {
                qy0 = PtxVecTraits<T>::round_t(qy0) * q_sc;
                qy1 = PtxVecTraits<T>::round_t(qy1) * q_sc;
            }
            qr_dst[out0] = PtxVecTraits<T>::from_f32(qy0);
            qr_dst[out1] = PtxVecTraits<T>::from_f32(qy1);

            float kx0 = PtxVecTraits<T>::to_f32(kr_src[in0]);
            float kx1 = PtxVecTraits<T>::to_f32(kr_src[in1]);
            kr_dst[out0] = PtxVecTraits<T>::from_f32(kx0 * c0 - kx1 * s0);
            kr_dst[out1] = PtxVecTraits<T>::from_f32(kx1 * c1 + kx0 * s1);
        }

        // 3. V transpose + optional zero-pad to qk_dim
        const T* v_src = kv_src + nope_dim;
        const bool v_vec = ((v_dim % VEC) == 0) && ((v_out_dim % VEC) == 0) &&
                           (((reinterpret_cast<uintptr_t>(v_src) & 15u) == 0u)) &&
                           (((reinterpret_cast<uintptr_t>(v_dst) & 15u) == 0u));
        if (v_vec) {
            const int64_t nv_vec = v_dim / VEC;
            const uint4* v_sv = reinterpret_cast<const uint4*>(v_src);
            uint4* v_dv = reinterpret_cast<uint4*>(v_dst);
            for (int64_t vc = lane; vc < nv_vec; vc += 32) {
                ptx_stg128(v_dv + vc, ptx_ldg128(v_sv + vc));
            }
            if constexpr (PAD_V) {
                const int64_t nv_out_vec = v_out_dim / VEC;
                const uint4 z4 = {0u, 0u, 0u, 0u};
                for (int64_t vc = nv_vec + lane; vc < nv_out_vec; vc += 32) {
                    ptx_stg128(v_dv + vc, z4);
                }
            }
        } else {
            for (int64_t d = lane; d < v_dim; d += 32) v_dst[d] = v_src[d];
            if constexpr (PAD_V) {
                for (int64_t d = v_dim + lane; d < v_out_dim; d += 32) v_dst[d] = PtxVecTraits<T>::from_f32(0.0f);
            }
        }
    }
}

template <typename T, bool HAS_Q_SCALE, bool USE_POS_SCALE>
__global__ __launch_bounds__(128, 4)
void mistral4_mla_prep_qkv_bwd_qkv_ptx_kernel(
    const T* __restrict__ dQ_out,
    const T* __restrict__ dK_out,
    const T* __restrict__ dV_out,
    const T* __restrict__ Cos,
    const T* __restrict__ Sin,
    const float* __restrict__ QScale,
    const int64_t* __restrict__ PosIds,
    T* __restrict__ dQ_bshd,
    T* __restrict__ dKV_bshd,
    int64_t B,
    int64_t S,
    int64_t H,
    int64_t nope_dim,
    int64_t rot_dim,
    int64_t v_dim,
    int64_t dq_sb, int64_t dq_sh, int64_t dq_ss,
    int64_t dk_sb, int64_t dk_sh, int64_t dk_ss,
    int64_t dv_sb, int64_t dv_sh, int64_t dv_ss,
    int64_t cs_sb, int64_t cs_ss,
    int64_t qs_sb, int64_t qs_ss,
    bool interleaved,
    bool deinterleave_out,
    bool cs_is_half,
    float beta,
    float inv_orig_max_pe,
    int64_t orig_max_pe_i,
    int orig_max_pe_shift
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t warps_per_grid = static_cast<int64_t>(gridDim.x) * 4;
    const int64_t total_heads = B * S * H;
    const int64_t qk_dim = nope_dim + rot_dim;
    const int64_t kv_dim = nope_dim + v_dim;
    const int64_t half_rot = rot_dim >> 1;

    for (int64_t wid = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_cta;
         wid < total_heads;
         wid += warps_per_grid) {
        const int64_t h = wid % H;
        const int64_t bs = wid / H;
        const int64_t s = bs % S;
        const int64_t b = bs / S;

        const T* dq_src = dQ_out + b * dq_sb + h * dq_sh + s * dq_ss;
        const T* dk_src = dK_out + b * dk_sb + h * dk_sh + s * dk_ss;
        const T* dv_src = dV_out + b * dv_sb + h * dv_sh + s * dv_ss;
        const T* cos_row = Cos + b * cs_sb + s * cs_ss;
        const T* sin_row = Sin + b * cs_sb + s * cs_ss;

        const int64_t bsh_idx = (b * S + s) * H + h;
        T* dq_dst = dQ_bshd + bsh_idx * qk_dim;
        T* dkv_dst = dKV_bshd + bsh_idx * kv_dim;

        float q_sc = 1.0f;
        if constexpr (HAS_Q_SCALE) {
            if constexpr (USE_POS_SCALE) {
                const int64_t pos_i = PosIds[b * qs_sb + s * qs_ss];
                float step_val;
                if (orig_max_pe_shift >= 0 && pos_i >= 0) {
                    step_val = static_cast<float>(pos_i >> orig_max_pe_shift);
                } else if (orig_max_pe_i > 0 && pos_i >= 0) {
                    step_val = static_cast<float>(pos_i / orig_max_pe_i);
                } else {
                    step_val = floorf(static_cast<float>(pos_i) * inv_orig_max_pe);
                }
                q_sc = PtxVecTraits<T>::round_t(1.0f + beta * (ptx_lg2_f32(1.0f + step_val) * PTX_LN2));
            } else {
                q_sc = PtxVecTraits<T>::round_t(QScale[b * qs_sb + s * qs_ss]);
            }
        }

        // 1. dQ NoPE + dK NoPE (128-bit uint4)
        const bool nope_vec = ((nope_dim % VEC) == 0) &&
                              (((reinterpret_cast<uintptr_t>(dq_src) & 15u) == 0u)) &&
                              (((reinterpret_cast<uintptr_t>(dq_dst) & 15u) == 0u)) &&
                              (((reinterpret_cast<uintptr_t>(dk_src) & 15u) == 0u)) &&
                              (((reinterpret_cast<uintptr_t>(dkv_dst) & 15u) == 0u));
        if (nope_vec) {
            const int64_t n_vec = nope_dim / VEC;
            for (int64_t vc = lane; vc < n_vec; vc += 32) {
                if constexpr (HAS_Q_SCALE) {
                    float qv[VEC];
                    PtxVecTraits<T>::load128(dq_src + vc * VEC, qv);
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) qv[i] *= q_sc;
                    PtxVecTraits<T>::store128(dq_dst + vc * VEC, qv);
                } else {
                    ptx_stg128(reinterpret_cast<uint4*>(dq_dst) + vc, ptx_ldg128(reinterpret_cast<const uint4*>(dq_src) + vc));
                }
                ptx_stg128(reinterpret_cast<uint4*>(dkv_dst) + vc, ptx_ldg128(reinterpret_cast<const uint4*>(dk_src) + vc));
            }
        } else {
            for (int64_t d = lane; d < nope_dim; d += 32) {
                if constexpr (HAS_Q_SCALE) {
                    dq_dst[d] = PtxVecTraits<T>::from_f32(PtxVecTraits<T>::to_f32(dq_src[d]) * q_sc);
                } else {
                    dq_dst[d] = dq_src[d];
                }
                dkv_dst[d] = dk_src[d];
            }
        }

        // 2. dQ RoPE (unscale + inverse rotation)
        const T* dqr_src = dq_src + nope_dim;
        T* dqr_dst = dq_dst + nope_dim;
        for (int64_t j = lane; j < half_rot; j += 32) {
            const int64_t in0 = interleaved ? (j << 1) : j;
            const int64_t in1 = interleaved ? ((j << 1) + 1) : (j + half_rot);
            const int64_t out0 = (interleaved && !deinterleave_out) ? (j << 1) : j;
            const int64_t out1 = (interleaved && !deinterleave_out) ? ((j << 1) + 1) : (j + half_rot);
            const int64_t cs_idx0 = j;
            const int64_t cs_idx1 = cs_is_half ? j : (j + half_rot);
            const float c0 = PtxVecTraits<T>::to_f32(cos_row[cs_idx0]);
            const float s0 = PtxVecTraits<T>::to_f32(sin_row[cs_idx0]);
            const float c1 = PtxVecTraits<T>::to_f32(cos_row[cs_idx1]);
            const float s1 = PtxVecTraits<T>::to_f32(sin_row[cs_idx1]);

            float dy0 = PtxVecTraits<T>::to_f32(dqr_src[out0]);
            float dy1 = PtxVecTraits<T>::to_f32(dqr_src[out1]);
            if constexpr (HAS_Q_SCALE) {
                dy0 *= q_sc;
                dy1 *= q_sc;
            }
            dqr_dst[in0] = PtxVecTraits<T>::from_f32(dy0 * c0 + dy1 * s1);
            dqr_dst[in1] = PtxVecTraits<T>::from_f32(-dy0 * s0 + dy1 * c1);
        }

        // 3. dV (cropped to v_dim, written directly into dkv_dst + nope_dim)
        T* dv_dst = dkv_dst + nope_dim;
        const bool v_vec = ((v_dim % VEC) == 0) &&
                           (((reinterpret_cast<uintptr_t>(dv_src) & 15u) == 0u)) &&
                           (((reinterpret_cast<uintptr_t>(dv_dst) & 15u) == 0u));
        if (v_vec) {
            const int64_t nv_vec = v_dim / VEC;
            for (int64_t vc = lane; vc < nv_vec; vc += 32) {
                ptx_stg128(reinterpret_cast<uint4*>(dv_dst) + vc, ptx_ldg128(reinterpret_cast<const uint4*>(dv_src) + vc));
            }
        } else {
            for (int64_t d = lane; d < v_dim; d += 32) dv_dst[d] = dv_src[d];
        }
    }
}

// Algebraic zero-atomic deterministic reduction: inv_rope(sum_{h=0..H-1} dK_rot[b, h, s, :])
template <typename T>
__global__ __launch_bounds__(128, 4)
void mistral4_mla_prep_qkv_bwd_krot_ptx_kernel(
    const T* __restrict__ dK_out,
    const T* __restrict__ Cos,
    const T* __restrict__ Sin,
    T* __restrict__ dKRot_bs,
    int64_t B,
    int64_t S,
    int64_t H,
    int64_t nope_dim,
    int64_t rot_dim,
    int64_t dk_sb, int64_t dk_sh, int64_t dk_ss,
    int64_t cs_sb, int64_t cs_ss,
    bool interleaved,
    bool deinterleave_out,
    bool cs_is_half
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t warps_per_grid = static_cast<int64_t>(gridDim.x) * 4;
    const int64_t total_bs = B * S;
    const int64_t half_rot = rot_dim >> 1;

    for (int64_t bs = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_cta;
         bs < total_bs;
         bs += warps_per_grid) {
        const int64_t s = bs % S;
        const int64_t b = bs / S;
        const T* cos_row = Cos + b * cs_sb + s * cs_ss;
        const T* sin_row = Sin + b * cs_sb + s * cs_ss;
        T* dst = dKRot_bs + bs * rot_dim;

        for (int64_t j = lane; j < half_rot; j += 32) {
            const int64_t in0 = interleaved ? (j << 1) : j;
            const int64_t in1 = interleaved ? ((j << 1) + 1) : (j + half_rot);
            const int64_t out0 = (interleaved && !deinterleave_out) ? (j << 1) : j;
            const int64_t out1 = (interleaved && !deinterleave_out) ? ((j << 1) + 1) : (j + half_rot);

            float sum0 = 0.0f;
            float sum1 = 0.0f;
            const T* base_dk = dK_out + b * dk_sb + s * dk_ss + nope_dim;
            for (int64_t h = 0; h < H; ++h) {
                const T* hr = base_dk + h * dk_sh;
                sum0 += PtxVecTraits<T>::to_f32(hr[out0]);
                sum1 += PtxVecTraits<T>::to_f32(hr[out1]);
            }
            const int64_t cs_idx0 = j;
            const int64_t cs_idx1 = cs_is_half ? j : (j + half_rot);
            const float c0 = PtxVecTraits<T>::to_f32(cos_row[cs_idx0]);
            const float s0 = PtxVecTraits<T>::to_f32(sin_row[cs_idx0]);
            const float c1 = PtxVecTraits<T>::to_f32(cos_row[cs_idx1]);
            const float s1 = PtxVecTraits<T>::to_f32(sin_row[cs_idx1]);

            dst[in0] = PtxVecTraits<T>::from_f32(sum0 * c0 + sum1 * s1);
            dst[in1] = PtxVecTraits<T>::from_f32(-sum0 * s0 + sum1 * c1);
        }
    }
}

// ============================================================================
// 8. Zero-Upcast BF16 x FP32 -> FP32 Tiled PTX Router Linear (0 temp upcast!)
// ============================================================================

__global__ __launch_bounds__(256, 2)
void router_bf16_fp32_fwd_ptx_kernel(
    const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ Y,
    int64_t M,
    int64_t N,
    int64_t K,
    bool x_vec8,
    bool w_vec8
) {
    __shared__ float sX[32][65];
    __shared__ float sW[32][65];

    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int64_t n_base = static_cast<int64_t>(blockIdx.x) * 64;
    const int64_t m_base = static_cast<int64_t>(blockIdx.y) * 64;

    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;
    }

    const int row_loc = tid >> 2;
    const int k_loc = (tid & 3) * 8;
    const int64_t m_load = m_base + row_loc;
    const int64_t n_load = n_base + row_loc;

    for (int64_t kb = 0; kb < K; kb += 32) {
        if (m_load < M && x_vec8 && (kb + k_loc + 8 <= K)) {
            float xv[8];
            PtxVecTraits<__nv_bfloat16>::load128(X + m_load * K + kb + k_loc, xv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) sX[k_loc + i][row_loc] = xv[i];
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t kk = kb + k_loc + i;
                sX[k_loc + i][row_loc] = (m_load < M && kk < K) ? __bfloat162float(X[m_load * K + kk]) : 0.0f;
            }
        }

        if (n_load < N && w_vec8 && (kb + k_loc + 8 <= K)) {
            float w0[4], w1[4];
            PtxVecTraits<float>::load128(W + n_load * K + kb + k_loc, w0);
            PtxVecTraits<float>::load128(W + n_load * K + kb + k_loc + 4, w1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                sW[k_loc + i][row_loc] = w0[i];
                sW[k_loc + 4 + i][row_loc] = w1[i];
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t kk = kb + k_loc + i;
                sW[k_loc + i][row_loc] = (n_load < N && kk < K) ? W[n_load * K + kk] : 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 32; ++kk) {
            float a[4], b[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) a[r] = sX[kk][ty + r * 16];
            #pragma unroll
            for (int c = 0; c < 4; ++c) b[c] = sW[kk][tx + c * 16];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) acc[r][c] = fmaf(a[r], b[c], acc[r][c]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int64_t m = m_base + ty + r * 16;
        if (m < M) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int64_t n = n_base + tx + c * 16;
                if (n < N) Y[m * N + n] = acc[r][c];
            }
        }
    }
}

__global__ __launch_bounds__(256, 2)
void router_bf16_fp32_bwd_dx_ptx_kernel(
    const float* __restrict__ dY,
    const float* __restrict__ W,
    __nv_bfloat16* __restrict__ dX,
    int64_t M,
    int64_t N,
    int64_t K,
    bool dy_vec8,
    bool w_vec8
) {
    __shared__ float sDY[32][65];
    __shared__ float sW[32][65];

    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int64_t k_base = static_cast<int64_t>(blockIdx.x) * 64;
    const int64_t m_base = static_cast<int64_t>(blockIdx.y) * 64;

    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;
    }

    const int dy_m_loc = tid >> 2;
    const int dy_n_loc = (tid & 3) * 8;
    const int w_n_loc = tid >> 3;
    const int w_k_loc = (tid & 7) * 8;
    const int64_t m_load = m_base + dy_m_loc;
    const int64_t k_load = k_base + w_k_loc;

    for (int64_t nb = 0; nb < N; nb += 32) {
        if (m_load < M && dy_vec8 && (nb + dy_n_loc + 8 <= N)) {
            float v0[4], v1[4];
            PtxVecTraits<float>::load128(dY + m_load * N + nb + dy_n_loc, v0);
            PtxVecTraits<float>::load128(dY + m_load * N + nb + dy_n_loc + 4, v1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                sDY[dy_n_loc + i][dy_m_loc] = v0[i];
                sDY[dy_n_loc + 4 + i][dy_m_loc] = v1[i];
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t nn = nb + dy_n_loc + i;
                sDY[dy_n_loc + i][dy_m_loc] = (m_load < M && nn < N) ? dY[m_load * N + nn] : 0.0f;
            }
        }

        const int64_t n_load = nb + w_n_loc;
        if (n_load < N && w_vec8 && (k_load + 8 <= K)) {
            float w0[4], w1[4];
            PtxVecTraits<float>::load128(W + n_load * K + k_load, w0);
            PtxVecTraits<float>::load128(W + n_load * K + k_load + 4, w1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                sW[w_n_loc][w_k_loc + i] = w0[i];
                sW[w_n_loc][w_k_loc + 4 + i] = w1[i];
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t kk = k_load + i;
                sW[w_n_loc][w_k_loc + i] = (n_load < N && kk < K) ? W[n_load * K + kk] : 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int nn = 0; nn < 32; ++nn) {
            float a[4], b[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) a[r] = sDY[nn][ty + r * 16];
            #pragma unroll
            for (int c = 0; c < 4; ++c) b[c] = sW[nn][tx + c * 16];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) acc[r][c] = fmaf(a[r], b[c], acc[r][c]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int64_t m = m_base + ty + r * 16;
        if (m < M) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int64_t k = k_base + tx + c * 16;
                if (k < K) dX[m * K + k] = __float2bfloat16(acc[r][c]);
            }
        }
    }
}

__global__ __launch_bounds__(256, 2)
void router_bf16_fp32_bwd_dw_ptx_kernel(
    const float* __restrict__ dY,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ dW,
    int64_t M,
    int64_t N,
    int64_t K,
    bool dy_vec8,
    bool x_vec8
) {
    __shared__ float sDY[32][65];
    __shared__ float sX[32][65];

    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int64_t k_base = static_cast<int64_t>(blockIdx.x) * 64;
    const int64_t n_base = static_cast<int64_t>(blockIdx.y) * 64;

    float acc[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;
    }

    const int m_loc = tid >> 3;
    const int col_loc = (tid & 7) * 8;
    const int64_t n_load = n_base + col_loc;
    const int64_t k_load = k_base + col_loc;

    for (int64_t mb = 0; mb < M; mb += 32) {
        const int64_t m_load = mb + m_loc;
        if (m_load < M && dy_vec8 && (n_load + 8 <= N)) {
            float v0[4], v1[4];
            PtxVecTraits<float>::load128(dY + m_load * N + n_load, v0);
            PtxVecTraits<float>::load128(dY + m_load * N + n_load + 4, v1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                sDY[m_loc][col_loc + i] = v0[i];
                sDY[m_loc][col_loc + 4 + i] = v1[i];
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t nn = n_load + i;
                sDY[m_loc][col_loc + i] = (m_load < M && nn < N) ? dY[m_load * N + nn] : 0.0f;
            }
        }

        if (m_load < M && x_vec8 && (k_load + 8 <= K)) {
            float xv[8];
            PtxVecTraits<__nv_bfloat16>::load128(X + m_load * K + k_load, xv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) sX[m_loc][col_loc + i] = xv[i];
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t kk = k_load + i;
                sX[m_loc][col_loc + i] = (m_load < M && kk < K) ? __bfloat162float(X[m_load * K + kk]) : 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int mm = 0; mm < 32; ++mm) {
            float a[4], b[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) a[r] = sDY[mm][ty + r * 16];
            #pragma unroll
            for (int c = 0; c < 4; ++c) b[c] = sX[mm][tx + c * 16];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) acc[r][c] = fmaf(a[r], b[c], acc[r][c]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int64_t n = n_base + ty + r * 16;
        if (n < N) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int64_t k = k_base + tx + c * 16;
                if (k < K) dW[n * K + k] = acc[r][c];
            }
        }
    }
}

// ============================================================================
// Typed Launch Dispatchers
// ============================================================================

template <typename T>
torch::Tensor launch_glu_strided_fwd(
    torch::Tensor gate, torch::Tensor up, int64_t activation,
    float alpha, float limit, bool clamp_activated, bool up_plus_one
) {
    const int64_t n_rows = gate.size(0);
    const int64_t width = gate.size(1);
    auto out = torch::empty({n_rows, width}, gate.options());
    if (n_rows == 0 || width == 0) return out;

    const int64_t sg = gate.stride(0);
    const int64_t su = up.stride(0);
    const T* gp = tcptr<T>(gate);
    const T* up_p = tcptr<T>(up);
    T* op = tptr<T>(out);

    constexpr int VEC = PtxVecTraits<T>::VEC;
    const bool is_vec128 = ((width % VEC) == 0) && ((sg % VEC) == 0) && ((su % VEC) == 0) &&
                           (((reinterpret_cast<uintptr_t>(gp) & 15u) == 0u)) &&
                           (((reinterpret_cast<uintptr_t>(up_p) & 15u) == 0u)) &&
                           (((reinterpret_cast<uintptr_t>(op) & 15u) == 0u));

    const int64_t n_vec = width / VEC;
    const int64_t grid = (is_vec128 && n_vec >= 64)
        ? std::min<int64_t>(n_rows, HOPPER_NUM_SMS * 8)
        : std::min<int64_t>((n_rows * (is_vec128 ? n_vec : width) + 255) / 256, HOPPER_NUM_SMS * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(gate.device().index());

    #define DISPATCH_GLU_FWD(A, CA, UPO) \
        glu_strided_fwd_ptx_kernel<T, A, CA, UPO><<<grid, 256, 0, stream>>>( \
            gp, up_p, op, n_rows, width, sg, su, alpha, limit, is_vec128)
    if (activation == 0) {
        DISPATCH_GLU_FWD(0, false, false);
    } else if (activation == 1) {
        DISPATCH_GLU_FWD(1, false, false);
    } else if (up_plus_one) {
        DISPATCH_GLU_FWD(2, false, true);
    } else if (clamp_activated) {
        DISPATCH_GLU_FWD(2, true, false);
    } else {
        DISPATCH_GLU_FWD(2, false, false);
    }
    #undef DISPATCH_GLU_FWD
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

template <typename T, bool EMIT_ACT>
void launch_glu_strided_bwd(
    torch::Tensor gate, torch::Tensor up, torch::Tensor dout,
    torch::Tensor dgate, torch::Tensor dup,
    T* act_out_ptr,
    int64_t activation, float alpha, float limit, bool clamp_activated, bool up_plus_one
) {
    const int64_t n_rows = gate.size(0);
    const int64_t width = gate.size(1);
    if (n_rows == 0 || width == 0) return;

    const int64_t sg = gate.stride(0), su = up.stride(0);
    const int64_t sdg = dgate.stride(0), sdu = dup.stride(0);
    const T* gp = tcptr<T>(gate);
    const T* up_p = tcptr<T>(up);
    const T* dop = tcptr<T>(dout);
    T* dgp = tptr<T>(dgate);
    T* dup_p = tptr<T>(dup);

    constexpr int VEC = PtxVecTraits<T>::VEC;
    const bool is_vec128 = ((width % VEC) == 0) && ((sg % VEC) == 0) && ((su % VEC) == 0) &&
                           ((sdg % VEC) == 0) && ((sdu % VEC) == 0) &&
                           (((reinterpret_cast<uintptr_t>(gp) & 15u) == 0u)) &&
                           (((reinterpret_cast<uintptr_t>(up_p) & 15u) == 0u)) &&
                           (((reinterpret_cast<uintptr_t>(dop) & 15u) == 0u)) &&
                           (((reinterpret_cast<uintptr_t>(dgp) & 15u) == 0u)) &&
                           (((reinterpret_cast<uintptr_t>(dup_p) & 15u) == 0u)) &&
                           (!EMIT_ACT || ((reinterpret_cast<uintptr_t>(act_out_ptr) & 15u) == 0u));

    const int64_t n_vec = width / VEC;
    const int64_t grid = (is_vec128 && n_vec >= 64)
        ? std::min<int64_t>(n_rows, HOPPER_NUM_SMS * 8)
        : std::min<int64_t>((n_rows * (is_vec128 ? n_vec : width) + 255) / 256, HOPPER_NUM_SMS * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(gate.device().index());

    #define DISPATCH_GLU_BWD(A, CA, UPO) \
        glu_strided_bwd_ptx_kernel<T, A, CA, UPO, EMIT_ACT><<<grid, 256, 0, stream>>>( \
            gp, up_p, dop, dgp, dup_p, act_out_ptr, n_rows, width, sg, su, sdg, sdu, alpha, limit, is_vec128)
    if (activation == 0) {
        DISPATCH_GLU_BWD(0, false, false);
    } else if (activation == 1) {
        DISPATCH_GLU_BWD(1, false, false);
    } else if (up_plus_one) {
        DISPATCH_GLU_BWD(2, false, true);
    } else if (clamp_activated) {
        DISPATCH_GLU_BWD(2, true, false);
    } else {
        DISPATCH_GLU_BWD(2, false, false);
    }
    #undef DISPATCH_GLU_BWD
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T>
torch::Tensor launch_moe_gather_permute(torch::Tensor tokens, torch::Tensor sorted_token_idx) {
    const int64_t n_sorted = sorted_token_idx.size(0);
    const int64_t hidden = tokens.size(1);
    const int64_t tok_stride = tokens.stride(0);
    auto out = torch::empty({n_sorted, hidden}, tokens.options());
    if (n_sorted == 0 || hidden == 0) return out;

    const T* tp = tcptr<T>(tokens);
    T* op = tptr<T>(out);
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const bool is_vec128 = ((hidden % VEC) == 0) && ((tok_stride % VEC) == 0) &&
                           (((reinterpret_cast<uintptr_t>(tp) & 15u) == 0u)) &&
                           (((reinterpret_cast<uintptr_t>(op) & 15u) == 0u));
    const int64_t grid = std::min<int64_t>(n_sorted, HOPPER_NUM_SMS * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(tokens.device().index());
    moe_gather_permute_fwd_ptx_kernel<T><<<grid, 256, 0, stream>>>(
        tp, sorted_token_idx.data_ptr<int64_t>(), op, n_sorted, hidden, tok_stride, is_vec128
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

template <typename T>
torch::Tensor launch_moe_gather_reduce(
    torch::Tensor src, torch::Tensor inv_map, c10::optional<torch::Tensor> weight_opt
) {
    const int64_t n_out = inv_map.size(0);
    const int64_t top_k = inv_map.size(1);
    const int64_t n_src = src.size(0);
    const int64_t hidden = src.size(1);
    const int64_t src_stride = src.stride(0);
    auto out = torch::empty({n_out, hidden}, src.options());
    if (n_out == 0 || hidden == 0) return out;

    const bool has_w = weight_opt.has_value() && weight_opt.value().defined();
    torch::Tensor w_f32 = has_w ? weight_opt.value().to(torch::kFloat32).contiguous() : torch::Tensor();
    const T* sp = tcptr<T>(src);
    T* op = tptr<T>(out);
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const bool is_vec128 = ((hidden % VEC) == 0) && ((src_stride % VEC) == 0) &&
                           (((reinterpret_cast<uintptr_t>(sp) & 15u) == 0u)) &&
                           (((reinterpret_cast<uintptr_t>(op) & 15u) == 0u));
    const int64_t grid = std::min<int64_t>(n_out, HOPPER_NUM_SMS * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(src.device().index());

    if (has_w) {
        moe_gather_reduce_ptx_kernel<T, true><<<grid, 256, 0, stream>>>(
            sp, w_f32.data_ptr<float>(), inv_map.data_ptr<int64_t>(), op, n_out, n_src, hidden, src_stride, top_k, is_vec128
        );
    } else {
        moe_gather_reduce_ptx_kernel<T, false><<<grid, 256, 0, stream>>>(
            sp, nullptr, inv_map.data_ptr<int64_t>(), op, n_out, n_src, hidden, src_stride, top_k, is_vec128
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

template <typename T>
std::vector<torch::Tensor> launch_moe_weighted_unpermute_bwd(
    torch::Tensor grad_out,
    c10::optional<torch::Tensor> expert_out_opt,
    torch::Tensor weights,
    torch::Tensor token_idx,
    bool need_weight_grad
) {
    const int64_t n_sorted = token_idx.size(0);
    const int64_t hidden = grad_out.size(1);
    const int64_t go_stride = grad_out.stride(0);
    auto grad_expert = torch::empty({n_sorted, hidden}, grad_out.options());
    auto grad_weight = torch::empty({need_weight_grad ? n_sorted : 0}, grad_out.options().dtype(torch::kFloat32));
    if (n_sorted == 0 || hidden == 0) return {grad_expert, grad_weight};

    auto w_f32 = weights.to(torch::kFloat32).contiguous();
    const T* gop = tcptr<T>(grad_out);
    const T* eop = (need_weight_grad && expert_out_opt.has_value() && expert_out_opt.value().defined())
        ? tcptr<T>(expert_out_opt.value()) : nullptr;
    T* gep = tptr<T>(grad_expert);

    constexpr int VEC = PtxVecTraits<T>::VEC;
    const bool is_vec128 = ((hidden % VEC) == 0) && ((go_stride % VEC) == 0) &&
                           (((reinterpret_cast<uintptr_t>(gop) & 15u) == 0u)) &&
                           (((reinterpret_cast<uintptr_t>(gep) & 15u) == 0u)) &&
                           (!need_weight_grad || ((reinterpret_cast<uintptr_t>(eop) & 15u) == 0u));
    const int64_t grid = std::min<int64_t>(n_sorted, HOPPER_NUM_SMS * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(grad_out.device().index());

    if (need_weight_grad) {
        moe_weighted_unpermute_bwd_ptx_kernel<T, true><<<grid, 256, 0, stream>>>(
            gop, eop, w_f32.data_ptr<float>(), token_idx.data_ptr<int64_t>(),
            gep, grad_weight.data_ptr<float>(), n_sorted, hidden, go_stride, is_vec128
        );
    } else {
        moe_weighted_unpermute_bwd_ptx_kernel<T, false><<<grid, 256, 0, stream>>>(
            gop, nullptr, w_f32.data_ptr<float>(), token_idx.data_ptr<int64_t>(),
            gep, nullptr, n_sorted, hidden, go_stride, is_vec128
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {grad_expert, grad_weight};
}

template <typename T, bool IS_BWD>
std::vector<torch::Tensor> launch_mistral4_rope_scale(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor cos,
    torch::Tensor sin,
    c10::optional<torch::Tensor> q_scale_opt,
    c10::optional<torch::Tensor> position_ids_opt,
    int64_t nope_dim,
    int64_t rot_dim,
    bool interleaved,
    bool deinterleave_out,
    bool seq_first,
    bool use_pos_scale,
    float beta,
    float orig_max_pe
) {
    const int64_t B = q.size(0);
    const int64_t S = seq_first ? q.size(1) : q.size(2);
    const int64_t H_q = seq_first ? q.size(2) : q.size(1);
    const int64_t H_kv = seq_first ? k.size(2) : k.size(1);
    const int64_t D = q.size(3);

    auto q_out = torch::empty(q.sizes(), q.options());
    auto k_out = torch::empty(k.sizes(), k.options());
    if (B == 0 || S == 0) return {q_out, k_out};

    const int64_t q_sb = q.stride(0), q_ss = seq_first ? q.stride(1) : q.stride(2), q_sh = seq_first ? q.stride(2) : q.stride(1);
    const int64_t k_sb = k.stride(0), k_ss = seq_first ? k.stride(1) : k.stride(2), k_sh = seq_first ? k.stride(2) : k.stride(1);
    const int64_t qo_sb = q_out.stride(0), qo_ss = seq_first ? q_out.stride(1) : q_out.stride(2), qo_sh = seq_first ? q_out.stride(2) : q_out.stride(1);
    const int64_t ko_sb = k_out.stride(0), ko_ss = seq_first ? k_out.stride(1) : k_out.stride(2), ko_sh = seq_first ? k_out.stride(2) : k_out.stride(1);

    const bool cs_is_half = (cos.size(-1) == (rot_dim / 2));
    const int64_t cs_sb = (cos.size(0) == 1) ? 0 : cos.stride(0);
    const int64_t cs_ss = cos.stride(1);

    const bool has_q_scale_tensor = q_scale_opt.has_value() && q_scale_opt.value().defined();
    const bool has_pos = use_pos_scale && position_ids_opt.has_value() && position_ids_opt.value().defined();
    const bool has_q_scale = has_q_scale_tensor || has_pos;

    torch::Tensor qs_f32;
    torch::Tensor pos_i64;
    int64_t qs_sb = 0, qs_ss = 0;
    if (has_pos) {
        pos_i64 = position_ids_opt.value().to(torch::kInt64).contiguous();
        qs_sb = (pos_i64.size(0) == 1) ? 0 : pos_i64.stride(0);
        qs_ss = pos_i64.stride(1);
    } else if (has_q_scale_tensor) {
        qs_f32 = q_scale_opt.value().to(torch::kFloat32).contiguous();
        qs_sb = (qs_f32.size(0) == 1) ? 0 : qs_f32.stride(0);
        qs_ss = qs_f32.stride(1);
    }

    const float inv_orig = (orig_max_pe > 0.0f) ? (1.0f / orig_max_pe) : 0.0f;
    const int64_t total_warps = B * S * (H_q + H_kv);
    const int64_t grid = std::min<int64_t>((total_warps + 3) / 4, HOPPER_NUM_SMS * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.device().index());

    #define LAUNCH_M4_ROPE(HAS_SC, USE_POS) \
        mistral4_rope_scale_ptx_kernel<T, IS_BWD, HAS_SC, USE_POS><<<grid, 128, 0, stream>>>( \
            tcptr<T>(q), tcptr<T>(k), tcptr<T>(cos), tcptr<T>(sin), \
            has_q_scale_tensor ? qs_f32.data_ptr<float>() : nullptr, \
            has_pos ? pos_i64.data_ptr<int64_t>() : nullptr, \
            tptr<T>(q_out), tptr<T>(k_out), \
            B, S, H_q, H_kv, D, nope_dim, rot_dim, \
            q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, \
            qo_sb, qo_ss, qo_sh, ko_sb, ko_ss, ko_sh, \
            cs_sb, cs_ss, qs_sb, qs_ss, \
            interleaved, deinterleave_out, cs_is_half, beta, inv_orig)

    if (!has_q_scale) {
        LAUNCH_M4_ROPE(false, false);
    } else if (has_pos) {
        LAUNCH_M4_ROPE(true, true);
    } else {
        LAUNCH_M4_ROPE(true, false);
    }
    #undef LAUNCH_M4_ROPE
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q_out, k_out};
}

template <typename T>
std::vector<torch::Tensor> launch_ptx_ce_fwd(torch::Tensor logits, torch::Tensor target, int64_t ignore_index) {
    const int64_t n_rows = logits.size(0);
    const int64_t V = logits.size(1);
    auto loss_out = torch::empty({n_rows}, logits.options().dtype(torch::kFloat32));
    auto lse_out = torch::empty({n_rows}, logits.options().dtype(torch::kFloat32));
    if (n_rows == 0 || V == 0) return {loss_out, lse_out};
    const int64_t grid = std::min<int64_t>(n_rows, HOPPER_NUM_SMS * 4);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(logits.device().index());
    ptx_ce_fwd_kernel<T><<<grid, 512, 0, stream>>>(
        tcptr<T>(logits), target.data_ptr<int64_t>(), loss_out.data_ptr<float>(), lse_out.data_ptr<float>(),
        n_rows, V, logits.stride(0), ignore_index
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {loss_out, lse_out};
}

template <typename T>
torch::Tensor launch_ptx_ce_bwd(
    torch::Tensor logits, torch::Tensor target, torch::Tensor lse, torch::Tensor row_scale, int64_t ignore_index
) {
    const int64_t n_rows = logits.size(0);
    const int64_t V = logits.size(1);
    auto grad_logits = torch::empty({n_rows, V}, logits.options());
    if (n_rows == 0 || V == 0) return grad_logits;
    const int64_t grid = std::min<int64_t>(n_rows, HOPPER_NUM_SMS * 4);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(logits.device().index());
    ptx_ce_bwd_kernel<T><<<grid, 512, 0, stream>>>(
        tcptr<T>(logits), target.data_ptr<int64_t>(), lse.data_ptr<float>(), row_scale.data_ptr<float>(),
        tptr<T>(grad_logits), n_rows, V, logits.stride(0), ignore_index
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return grad_logits;
}

template <typename T>
std::vector<torch::Tensor> launch_router_softmax_topk_fwd(
    torch::Tensor logits,
    c10::optional<torch::Tensor> bias_opt,
    int64_t top_k,
    bool norm_topk_prob,
    float routed_scaling_factor,
    float eps
) {
    const int64_t T_rows = logits.size(0);
    const int64_t E = logits.size(1);
    auto idx = torch::empty({T_rows, top_k}, logits.options().dtype(torch::kInt64));
    auto wts = torch::empty({T_rows, top_k}, logits.options().dtype(torch::kFloat32));
    auto lse = torch::empty({T_rows}, logits.options().dtype(torch::kFloat32));
    if (T_rows == 0 || E == 0) return {idx, wts, lse};

    const bool has_bias = bias_opt.has_value() && bias_opt.value().defined();
    torch::Tensor b_f32 = has_bias ? bias_opt.value().to(torch::kFloat32).contiguous() : torch::Tensor();
    const float* bp = has_bias ? b_f32.data_ptr<float>() : nullptr;
    const int64_t grid = std::min<int64_t>((T_rows + 3) / 4, HOPPER_NUM_SMS * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(logits.device().index());

    #define DISPATCH_ROUTER_FWD(ITEMS, HB, NT) \
        mistral4_router_softmax_topk_fwd_ptx_kernel<T, ITEMS, HB, NT><<<grid, 128, 0, stream>>>( \
            tcptr<T>(logits), bp, idx.data_ptr<int64_t>(), wts.data_ptr<float>(), lse.data_ptr<float>(), \
            T_rows, E, logits.stride(0), top_k, routed_scaling_factor, eps)

    #define DISPATCH_ROUTER_FWD_ITEMS(ITEMS) \
        if (has_bias && norm_topk_prob) { DISPATCH_ROUTER_FWD(ITEMS, true, true); } \
        else if (has_bias && !norm_topk_prob) { DISPATCH_ROUTER_FWD(ITEMS, true, false); } \
        else if (!has_bias && norm_topk_prob) { DISPATCH_ROUTER_FWD(ITEMS, false, true); } \
        else { DISPATCH_ROUTER_FWD(ITEMS, false, false); }

    if (E <= 32) { DISPATCH_ROUTER_FWD_ITEMS(1); }
    else if (E <= 64) { DISPATCH_ROUTER_FWD_ITEMS(2); }
    else if (E <= 128) { DISPATCH_ROUTER_FWD_ITEMS(4); }
    else { DISPATCH_ROUTER_FWD_ITEMS(8); }

    #undef DISPATCH_ROUTER_FWD_ITEMS
    #undef DISPATCH_ROUTER_FWD
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {idx, wts, lse};
}

template <typename T>
torch::Tensor launch_router_softmax_topk_bwd(
    torch::Tensor grad_weights,
    torch::Tensor logits,
    torch::Tensor topk_indices,
    torch::Tensor lse_log2,
    bool norm_topk_prob,
    float routed_scaling_factor,
    float eps
) {
    const int64_t T_rows = logits.size(0);
    const int64_t E = logits.size(1);
    const int64_t top_k = topk_indices.size(1);
    auto d_logits = torch::empty({T_rows, E}, logits.options());
    if (T_rows == 0 || E == 0) return d_logits;

    auto gw_f32 = grad_weights.to(torch::kFloat32).contiguous();
    const int64_t grid = std::min<int64_t>((T_rows + 3) / 4, HOPPER_NUM_SMS * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(logits.device().index());

    #define DISPATCH_ROUTER_BWD(ITEMS, NT) \
        mistral4_router_softmax_topk_bwd_ptx_kernel<T, ITEMS, NT><<<grid, 128, 0, stream>>>( \
            gw_f32.data_ptr<float>(), tcptr<T>(logits), topk_indices.data_ptr<int64_t>(), \
            lse_log2.data_ptr<float>(), tptr<T>(d_logits), T_rows, E, logits.stride(0), \
            top_k, routed_scaling_factor, eps)

    #define DISPATCH_ROUTER_BWD_ITEMS(ITEMS) \
        if (norm_topk_prob) { DISPATCH_ROUTER_BWD(ITEMS, true); } \
        else { DISPATCH_ROUTER_BWD(ITEMS, false); }

    if (E <= 32) { DISPATCH_ROUTER_BWD_ITEMS(1); }
    else if (E <= 64) { DISPATCH_ROUTER_BWD_ITEMS(2); }
    else if (E <= 128) { DISPATCH_ROUTER_BWD_ITEMS(4); }
    else { DISPATCH_ROUTER_BWD_ITEMS(8); }

    #undef DISPATCH_ROUTER_BWD_ITEMS
    #undef DISPATCH_ROUTER_BWD
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return d_logits;
}

inline void decode_orig_max_pe(float orig_max_pe, int64_t& orig_i, int& orig_shift) {
    orig_i = 0;
    orig_shift = -1;
    if (orig_max_pe > 0.0f) {
        int64_t cand = static_cast<int64_t>(orig_max_pe);
        if (static_cast<float>(cand) == orig_max_pe && cand > 0) {
            orig_i = cand;
            if ((cand & (cand - 1)) == 0) {
                int sh = 0;
                int64_t t = cand;
                while (t > 1) { t >>= 1; ++sh; }
                orig_shift = sh;
            }
        }
    }
}

template <typename T>
std::vector<torch::Tensor> launch_mla_prep_qkv_fwd(
    torch::Tensor q_bshd,
    torch::Tensor kv_bshd,
    torch::Tensor k_rot_shared,
    torch::Tensor cos,
    torch::Tensor sin,
    c10::optional<torch::Tensor> q_scale_opt,
    c10::optional<torch::Tensor> position_ids_opt,
    int64_t nope_dim,
    int64_t rot_dim,
    int64_t v_dim,
    bool interleaved,
    bool deinterleave_out,
    bool pad_v_to_qk,
    bool out_bshd,
    bool use_pos_scale,
    float beta,
    float orig_max_pe
) {
    const int64_t B = q_bshd.size(0);
    const int64_t S = q_bshd.size(1);
    const int64_t H = q_bshd.size(2);
    const int64_t qk_dim = nope_dim + rot_dim;
    const int64_t v_out_dim = (pad_v_to_qk && qk_dim > v_dim) ? qk_dim : v_dim;

    auto q_out = out_bshd ? torch::empty({B, S, H, qk_dim}, q_bshd.options())
                          : torch::empty({B, H, S, qk_dim}, q_bshd.options());
    auto k_out = out_bshd ? torch::empty({B, S, H, qk_dim}, q_bshd.options())
                          : torch::empty({B, H, S, qk_dim}, q_bshd.options());
    auto v_out = out_bshd ? torch::empty({B, S, H, v_out_dim}, kv_bshd.options())
                          : torch::empty({B, H, S, v_out_dim}, kv_bshd.options());
    if (B == 0 || S == 0) {
        if (out_bshd) return {q_out.transpose(1, 2), k_out.transpose(1, 2), v_out.transpose(1, 2)};
        return {q_out, k_out, v_out};
    }

    const bool cs_is_half = (cos.size(-1) == (rot_dim / 2));
    const int64_t cs_sb = (cos.size(0) == 1) ? 0 : cos.stride(0);
    const int64_t cs_ss = cos.stride(1);

    const bool has_qs = q_scale_opt.has_value() && q_scale_opt.value().defined();
    const bool has_pos = use_pos_scale && position_ids_opt.has_value() && position_ids_opt.value().defined();
    const bool has_q_scale = has_qs || has_pos;
    torch::Tensor qs_f32, pos_i64;
    int64_t qs_sb = 0, qs_ss = 0;
    if (has_pos) {
        pos_i64 = position_ids_opt.value().to(torch::kInt64).contiguous();
        qs_sb = (pos_i64.size(0) == 1) ? 0 : pos_i64.stride(0);
        qs_ss = pos_i64.stride(1);
    } else if (has_qs) {
        qs_f32 = q_scale_opt.value().to(torch::kFloat32).contiguous();
        qs_sb = (qs_f32.size(0) == 1) ? 0 : qs_f32.stride(0);
        qs_ss = qs_f32.stride(1);
    }

    const float inv_orig = (orig_max_pe > 0.0f) ? (1.0f / orig_max_pe) : 0.0f;
    int64_t orig_i = 0;
    int orig_shift = -1;
    decode_orig_max_pe(orig_max_pe, orig_i, orig_shift);
    const bool do_pad_v = (v_out_dim > v_dim);
    const int64_t total_warps = B * S * H;
    const int64_t grid = std::min<int64_t>((total_warps + 3) / 4, HOPPER_NUM_SMS * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(q_bshd.device().index());

    #define LAUNCH_MLA_PREP_FWD(HS, UP, PV) \
        mistral4_mla_prep_qkv_fwd_ptx_kernel<T, HS, UP, PV><<<grid, 128, 0, stream>>>( \
            tcptr<T>(q_bshd), tcptr<T>(kv_bshd), tcptr<T>(k_rot_shared), \
            tcptr<T>(cos), tcptr<T>(sin), \
            has_qs ? qs_f32.data_ptr<float>() : nullptr, \
            has_pos ? pos_i64.data_ptr<int64_t>() : nullptr, \
            tptr<T>(q_out), tptr<T>(k_out), tptr<T>(v_out), \
            B, S, H, nope_dim, rot_dim, v_dim, v_out_dim, \
            q_bshd.stride(0), q_bshd.stride(1), q_bshd.stride(2), \
            kv_bshd.stride(0), kv_bshd.stride(1), kv_bshd.stride(2), \
            k_rot_shared.stride(0), k_rot_shared.stride(1), \
            cs_sb, cs_ss, qs_sb, qs_ss, \
            interleaved, deinterleave_out, cs_is_half, out_bshd, beta, inv_orig, orig_i, orig_shift)

    if (!has_q_scale) {
        if (do_pad_v) { LAUNCH_MLA_PREP_FWD(false, false, true); }
        else { LAUNCH_MLA_PREP_FWD(false, false, false); }
    } else if (has_pos) {
        if (do_pad_v) { LAUNCH_MLA_PREP_FWD(true, true, true); }
        else { LAUNCH_MLA_PREP_FWD(true, true, false); }
    } else {
        if (do_pad_v) { LAUNCH_MLA_PREP_FWD(true, false, true); }
        else { LAUNCH_MLA_PREP_FWD(true, false, false); }
    }
    #undef LAUNCH_MLA_PREP_FWD
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (out_bshd) return {q_out.transpose(1, 2), k_out.transpose(1, 2), v_out.transpose(1, 2)};
    return {q_out, k_out, v_out};
}

template <typename T>
std::vector<torch::Tensor> launch_mla_prep_qkv_bwd(
    torch::Tensor dq_out,
    torch::Tensor dk_out,
    torch::Tensor dv_out,
    torch::Tensor cos,
    torch::Tensor sin,
    c10::optional<torch::Tensor> q_scale_opt,
    c10::optional<torch::Tensor> position_ids_opt,
    int64_t nope_dim,
    int64_t rot_dim,
    int64_t v_dim,
    bool interleaved,
    bool deinterleave_out,
    bool use_pos_scale,
    float beta,
    float orig_max_pe
) {
    const int64_t B = dq_out.size(0);
    const int64_t H = dq_out.size(1);
    const int64_t S = dq_out.size(2);
    const int64_t qk_dim = nope_dim + rot_dim;

    auto dq_bshd = torch::empty({B, S, H, qk_dim}, dq_out.options());
    auto dkv_bshd = torch::empty({B, S, H, nope_dim + v_dim}, dk_out.options());
    auto dkrot_bs = torch::empty({B, S, rot_dim}, dk_out.options());
    if (B == 0 || S == 0) return {dq_bshd, dkv_bshd, dkrot_bs};

    const bool cs_is_half = (cos.size(-1) == (rot_dim / 2));
    const int64_t cs_sb = (cos.size(0) == 1) ? 0 : cos.stride(0);
    const int64_t cs_ss = cos.stride(1);

    const bool has_qs = q_scale_opt.has_value() && q_scale_opt.value().defined();
    const bool has_pos = use_pos_scale && position_ids_opt.has_value() && position_ids_opt.value().defined();
    const bool has_q_scale = has_qs || has_pos;
    torch::Tensor qs_f32, pos_i64;
    int64_t qs_sb = 0, qs_ss = 0;
    if (has_pos) {
        pos_i64 = position_ids_opt.value().to(torch::kInt64).contiguous();
        qs_sb = (pos_i64.size(0) == 1) ? 0 : pos_i64.stride(0);
        qs_ss = pos_i64.stride(1);
    } else if (has_qs) {
        qs_f32 = q_scale_opt.value().to(torch::kFloat32).contiguous();
        qs_sb = (qs_f32.size(0) == 1) ? 0 : qs_f32.stride(0);
        qs_ss = qs_f32.stride(1);
    }

    const float inv_orig = (orig_max_pe > 0.0f) ? (1.0f / orig_max_pe) : 0.0f;
    int64_t orig_i = 0;
    int orig_shift = -1;
    decode_orig_max_pe(orig_max_pe, orig_i, orig_shift);
    const int64_t grid_qkv = std::min<int64_t>((B * S * H + 3) / 4, HOPPER_NUM_SMS * 8);
    const int64_t grid_krot = std::min<int64_t>((B * S + 3) / 4, HOPPER_NUM_SMS * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dq_out.device().index());

    #define LAUNCH_MLA_PREP_BWD(HS, UP) \
        mistral4_mla_prep_qkv_bwd_qkv_ptx_kernel<T, HS, UP><<<grid_qkv, 128, 0, stream>>>( \
            tcptr<T>(dq_out), tcptr<T>(dk_out), tcptr<T>(dv_out), \
            tcptr<T>(cos), tcptr<T>(sin), \
            has_qs ? qs_f32.data_ptr<float>() : nullptr, \
            has_pos ? pos_i64.data_ptr<int64_t>() : nullptr, \
            tptr<T>(dq_bshd), tptr<T>(dkv_bshd), \
            B, S, H, nope_dim, rot_dim, v_dim, \
            dq_out.stride(0), dq_out.stride(1), dq_out.stride(2), \
            dk_out.stride(0), dk_out.stride(1), dk_out.stride(2), \
            dv_out.stride(0), dv_out.stride(1), dv_out.stride(2), \
            cs_sb, cs_ss, qs_sb, qs_ss, \
            interleaved, deinterleave_out, cs_is_half, beta, inv_orig, orig_i, orig_shift)

    if (!has_q_scale) { LAUNCH_MLA_PREP_BWD(false, false); }
    else if (has_pos) { LAUNCH_MLA_PREP_BWD(true, true); }
    else { LAUNCH_MLA_PREP_BWD(true, false); }
    #undef LAUNCH_MLA_PREP_BWD
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    mistral4_mla_prep_qkv_bwd_krot_ptx_kernel<T><<<grid_krot, 128, 0, stream>>>(
        tcptr<T>(dk_out), tcptr<T>(cos), tcptr<T>(sin), tptr<T>(dkrot_bs),
        B, S, H, nope_dim, rot_dim,
        dk_out.stride(0), dk_out.stride(1), dk_out.stride(2),
        cs_sb, cs_ss, interleaved, deinterleave_out, cs_is_half
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq_bshd, dkv_bshd, dkrot_bs};
}

} // namespace

// ============================================================================
// C++ Entry Points
// ============================================================================

torch::Tensor glu_strided_fwd_cuda(
    torch::Tensor gate, torch::Tensor up, int64_t activation,
    double alpha, double limit, bool clamp_activated, bool up_plus_one
) {
    c10::cuda::CUDAGuard guard(gate.device());
    if (gate.scalar_type() == torch::kBFloat16)
        return launch_glu_strided_fwd<__nv_bfloat16>(gate, up, activation, float(alpha), float(limit), clamp_activated, up_plus_one);
    if (gate.scalar_type() == torch::kHalf)
        return launch_glu_strided_fwd<__half>(gate, up, activation, float(alpha), float(limit), clamp_activated, up_plus_one);
    return launch_glu_strided_fwd<float>(gate, up, activation, float(alpha), float(limit), clamp_activated, up_plus_one);
}

void glu_strided_bwd_cuda(
    torch::Tensor gate, torch::Tensor up, torch::Tensor dout,
    torch::Tensor dgate, torch::Tensor dup,
    int64_t activation, double alpha, double limit, bool clamp_activated, bool up_plus_one
) {
    c10::cuda::CUDAGuard guard(gate.device());
    if (gate.scalar_type() == torch::kBFloat16)
        launch_glu_strided_bwd<__nv_bfloat16, false>(gate, up, dout, dgate, dup, nullptr, activation, float(alpha), float(limit), clamp_activated, up_plus_one);
    else if (gate.scalar_type() == torch::kHalf)
        launch_glu_strided_bwd<__half, false>(gate, up, dout, dgate, dup, nullptr, activation, float(alpha), float(limit), clamp_activated, up_plus_one);
    else
        launch_glu_strided_bwd<float, false>(gate, up, dout, dgate, dup, nullptr, activation, float(alpha), float(limit), clamp_activated, up_plus_one);
}

void glu_strided_bwd_with_act_cuda(
    torch::Tensor gate, torch::Tensor up, torch::Tensor dout,
    torch::Tensor dgate, torch::Tensor dup, torch::Tensor act_out,
    int64_t activation, double alpha, double limit, bool clamp_activated, bool up_plus_one
) {
    c10::cuda::CUDAGuard guard(gate.device());
    if (gate.scalar_type() == torch::kBFloat16)
        launch_glu_strided_bwd<__nv_bfloat16, true>(gate, up, dout, dgate, dup, tptr<__nv_bfloat16>(act_out), activation, float(alpha), float(limit), clamp_activated, up_plus_one);
    else if (gate.scalar_type() == torch::kHalf)
        launch_glu_strided_bwd<__half, true>(gate, up, dout, dgate, dup, tptr<__half>(act_out), activation, float(alpha), float(limit), clamp_activated, up_plus_one);
    else
        launch_glu_strided_bwd<float, true>(gate, up, dout, dgate, dup, tptr<float>(act_out), activation, float(alpha), float(limit), clamp_activated, up_plus_one);
}

torch::Tensor router_bf16_fp32_fwd_cuda(torch::Tensor x, torch::Tensor w) {
    c10::cuda::CUDAGuard guard(x.device());
    auto xc = x.contiguous();
    auto wc = w.contiguous();
    const int64_t M = xc.size(0);
    const int64_t K = xc.size(1);
    const int64_t N = wc.size(0);
    auto y = torch::empty({M, N}, wc.options().dtype(torch::kFloat32));
    if (M == 0 || N == 0 || K == 0) {
        y.zero_();
        return y;
    }
    const __nv_bfloat16* xp = tcptr<__nv_bfloat16>(xc);
    const float* wp = wc.data_ptr<float>();
    const bool x_vec8 = ((reinterpret_cast<uintptr_t>(xp) & 15u) == 0u) && ((K & 7) == 0);
    const bool w_vec8 = ((reinterpret_cast<uintptr_t>(wp) & 15u) == 0u) && ((K & 7) == 0);
    dim3 grid(static_cast<unsigned int>((N + 63) / 64), static_cast<unsigned int>((M + 63) / 64));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(xc.device().index());
    router_bf16_fp32_fwd_ptx_kernel<<<grid, 256, 0, stream>>>(xp, wp, y.data_ptr<float>(), M, N, K, x_vec8, w_vec8);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor router_bf16_fp32_bwd_dx_cuda(torch::Tensor dy, torch::Tensor w) {
    c10::cuda::CUDAGuard guard(dy.device());
    auto dyc = dy.contiguous();
    auto wc = w.contiguous();
    const int64_t M = dyc.size(0);
    const int64_t N = dyc.size(1);
    const int64_t K = wc.size(1);
    auto dx = torch::empty({M, K}, dyc.options().dtype(torch::kBFloat16));
    if (M == 0 || N == 0 || K == 0) {
        dx.zero_();
        return dx;
    }
    const float* dyp = dyc.data_ptr<float>();
    const float* wp = wc.data_ptr<float>();
    const bool dy_vec8 = ((reinterpret_cast<uintptr_t>(dyp) & 15u) == 0u) && ((N & 7) == 0);
    const bool w_vec8 = ((reinterpret_cast<uintptr_t>(wp) & 15u) == 0u) && ((K & 7) == 0);
    dim3 grid(static_cast<unsigned int>((K + 63) / 64), static_cast<unsigned int>((M + 63) / 64));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dyc.device().index());
    router_bf16_fp32_bwd_dx_ptx_kernel<<<grid, 256, 0, stream>>>(dyp, wp, tptr<__nv_bfloat16>(dx), M, N, K, dy_vec8, w_vec8);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dx;
}

torch::Tensor router_bf16_fp32_bwd_dw_cuda(torch::Tensor dy, torch::Tensor x) {
    c10::cuda::CUDAGuard guard(dy.device());
    auto dyc = dy.contiguous();
    auto xc = x.contiguous();
    const int64_t M = dyc.size(0);
    const int64_t N = dyc.size(1);
    const int64_t K = xc.size(1);
    auto dw = torch::empty({N, K}, dyc.options().dtype(torch::kFloat32));
    if (M == 0 || N == 0 || K == 0) {
        dw.zero_();
        return dw;
    }
    const float* dyp = dyc.data_ptr<float>();
    const __nv_bfloat16* xp = tcptr<__nv_bfloat16>(xc);
    const bool dy_vec8 = ((reinterpret_cast<uintptr_t>(dyp) & 15u) == 0u) && ((N & 7) == 0);
    const bool x_vec8 = ((reinterpret_cast<uintptr_t>(xp) & 15u) == 0u) && ((K & 7) == 0);
    dim3 grid(static_cast<unsigned int>((K + 63) / 64), static_cast<unsigned int>((N + 63) / 64));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dyc.device().index());
    router_bf16_fp32_bwd_dw_ptx_kernel<<<grid, 256, 0, stream>>>(dyp, xp, dw.data_ptr<float>(), M, N, K, dy_vec8, x_vec8);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dw;
}

torch::Tensor moe_gather_permute_fwd_cuda(torch::Tensor tokens, torch::Tensor sorted_token_idx) {
    c10::cuda::CUDAGuard guard(tokens.device());
    if (tokens.scalar_type() == torch::kBFloat16) return launch_moe_gather_permute<__nv_bfloat16>(tokens, sorted_token_idx);
    if (tokens.scalar_type() == torch::kHalf) return launch_moe_gather_permute<__half>(tokens, sorted_token_idx);
    return launch_moe_gather_permute<float>(tokens, sorted_token_idx);
}

torch::Tensor moe_gather_reduce_cuda(
    torch::Tensor src, torch::Tensor inv_map, c10::optional<torch::Tensor> weight_opt
) {
    c10::cuda::CUDAGuard guard(src.device());
    if (src.scalar_type() == torch::kBFloat16) return launch_moe_gather_reduce<__nv_bfloat16>(src, inv_map, weight_opt);
    if (src.scalar_type() == torch::kHalf) return launch_moe_gather_reduce<__half>(src, inv_map, weight_opt);
    return launch_moe_gather_reduce<float>(src, inv_map, weight_opt);
}

std::vector<torch::Tensor> moe_weighted_unpermute_bwd_cuda(
    torch::Tensor grad_out,
    c10::optional<torch::Tensor> expert_out_opt,
    torch::Tensor weights,
    torch::Tensor token_idx,
    bool need_weight_grad
) {
    c10::cuda::CUDAGuard guard(grad_out.device());
    if (grad_out.scalar_type() == torch::kBFloat16)
        return launch_moe_weighted_unpermute_bwd<__nv_bfloat16>(grad_out, expert_out_opt, weights, token_idx, need_weight_grad);
    if (grad_out.scalar_type() == torch::kHalf)
        return launch_moe_weighted_unpermute_bwd<__half>(grad_out, expert_out_opt, weights, token_idx, need_weight_grad);
    return launch_moe_weighted_unpermute_bwd<float>(grad_out, expert_out_opt, weights, token_idx, need_weight_grad);
}

std::vector<torch::Tensor> moe_route_hist_scan_cuda(
    torch::Tensor experts, int64_t num_local_experts, int64_t n_valid
) {
    c10::cuda::CUDAGuard guard(experts.device());
    const int64_t n_rows = experts.size(0);
    const int64_t top_k = experts.size(1);
    const int64_t rows_per_block = std::max<int64_t>(1, 256 / top_k);
    const int64_t n_blocks = (n_rows + rows_per_block - 1) / rows_per_block;

    auto opts_i32 = experts.options().dtype(torch::kInt32);
    auto offs = torch::zeros({num_local_experts}, opts_i32);
    auto ok = torch::empty({1}, opts_i32);
    if (n_rows == 0) {
        ok.fill_(n_valid == 0 ? 1 : 0);
        auto shift = torch::empty({0, num_local_experts}, opts_i32);
        return {offs, shift, ok};
    }
    auto hist = torch::empty({n_blocks, num_local_experts}, opts_i32);
    auto shift = torch::empty({n_blocks, num_local_experts}, opts_i32);

    const uint32_t hist_smem = static_cast<uint32_t>(8 * num_local_experts * sizeof(uint16_t));
    const uint32_t scan_smem = static_cast<uint32_t>(2 * num_local_experts * sizeof(int32_t));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(experts.device().index());

    if (top_k == 4) {
        moe_route_hist_ptx_kernel<2><<<n_blocks, 256, hist_smem, stream>>>(
            experts.data_ptr<int64_t>(), hist.data_ptr<int32_t>(),
            n_rows, top_k, num_local_experts, rows_per_block
        );
    } else if (top_k == 8) {
        moe_route_hist_ptx_kernel<3><<<n_blocks, 256, hist_smem, stream>>>(
            experts.data_ptr<int64_t>(), hist.data_ptr<int32_t>(),
            n_rows, top_k, num_local_experts, rows_per_block
        );
    } else {
        moe_route_hist_ptx_kernel<0><<<n_blocks, 256, hist_smem, stream>>>(
            experts.data_ptr<int64_t>(), hist.data_ptr<int32_t>(),
            n_rows, top_k, num_local_experts, rows_per_block
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    moe_route_scan_ptx_kernel<<<1, 256, scan_smem, stream>>>(
        hist.data_ptr<int32_t>(), offs.data_ptr<int32_t>(), shift.data_ptr<int32_t>(),
        ok.data_ptr<int32_t>(), n_blocks, num_local_experts, n_valid
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {offs, shift, ok};
}

std::vector<torch::Tensor> moe_route_place_cuda(
    torch::Tensor experts,
    torch::Tensor weights,
    torch::Tensor shift,
    int64_t num_local_experts,
    int64_t n_valid
) {
    c10::cuda::CUDAGuard guard(experts.device());
    const int64_t n_rows = experts.size(0);
    const int64_t top_k = experts.size(1);
    const int64_t rows_per_block = std::max<int64_t>(1, 256 / top_k);
    const int64_t n_blocks = (n_rows + rows_per_block - 1) / rows_per_block;

    auto dest = torch::empty({n_rows * top_k}, experts.options().dtype(torch::kInt32));
    auto sorted_token_idx = torch::empty({n_valid}, experts.options().dtype(torch::kInt64));
    auto sorted_weights = torch::empty({n_valid}, weights.options());
    auto sorted_expert_ids = torch::empty({n_valid}, experts.options().dtype(torch::kInt64));
    auto inv_map = torch::empty({n_rows, top_k}, experts.options().dtype(torch::kInt64));
    if (n_rows == 0) return {dest, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map};

    const uint32_t place_smem = static_cast<uint32_t>(256 * sizeof(int32_t) + 8 * num_local_experts * sizeof(uint16_t));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(experts.device().index());

    #define LAUNCH_ROUTE_PLACE_SH(WT, SH) \
        moe_route_place_ptx_kernel<WT, SH><<<n_blocks, 256, place_smem, stream>>>( \
            experts.data_ptr<int64_t>(), tcptr<WT>(weights), shift.data_ptr<int32_t>(), \
            dest.data_ptr<int32_t>(), sorted_token_idx.data_ptr<int64_t>(), \
            tptr<WT>(sorted_weights), sorted_expert_ids.data_ptr<int64_t>(), \
            inv_map.data_ptr<int64_t>(), n_rows, top_k, num_local_experts, n_valid, rows_per_block)

    #define LAUNCH_ROUTE_PLACE(WT) \
        if (top_k == 4) { LAUNCH_ROUTE_PLACE_SH(WT, 2); } \
        else if (top_k == 8) { LAUNCH_ROUTE_PLACE_SH(WT, 3); } \
        else { LAUNCH_ROUTE_PLACE_SH(WT, 0); }

    if (weights.scalar_type() == torch::kFloat32) {
        LAUNCH_ROUTE_PLACE(float);
    } else if (weights.scalar_type() == torch::kBFloat16) {
        LAUNCH_ROUTE_PLACE(__nv_bfloat16);
    } else {
        LAUNCH_ROUTE_PLACE(__half);
    }
    #undef LAUNCH_ROUTE_PLACE
    #undef LAUNCH_ROUTE_PLACE_SH
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dest, sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map};
}

std::vector<torch::Tensor> mistral4_rope_scale_fwd_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor cos, torch::Tensor sin,
    c10::optional<torch::Tensor> q_scale_opt, c10::optional<torch::Tensor> position_ids_opt,
    int64_t nope_dim, int64_t rot_dim, bool interleaved, bool deinterleave_out, bool seq_first,
    bool use_pos_scale, double beta, double orig_max_pe
) {
    c10::cuda::CUDAGuard guard(q.device());
    if (q.scalar_type() == torch::kBFloat16)
        return launch_mistral4_rope_scale<__nv_bfloat16, false>(
            q, k, cos, sin, q_scale_opt, position_ids_opt, nope_dim, rot_dim,
            interleaved, deinterleave_out, seq_first, use_pos_scale, float(beta), float(orig_max_pe));
    if (q.scalar_type() == torch::kHalf)
        return launch_mistral4_rope_scale<__half, false>(
            q, k, cos, sin, q_scale_opt, position_ids_opt, nope_dim, rot_dim,
            interleaved, deinterleave_out, seq_first, use_pos_scale, float(beta), float(orig_max_pe));
    return launch_mistral4_rope_scale<float, false>(
        q, k, cos, sin, q_scale_opt, position_ids_opt, nope_dim, rot_dim,
        interleaved, deinterleave_out, seq_first, use_pos_scale, float(beta), float(orig_max_pe));
}

std::vector<torch::Tensor> mistral4_rope_scale_bwd_cuda(
    torch::Tensor dq_out, torch::Tensor dk_out, torch::Tensor cos, torch::Tensor sin,
    c10::optional<torch::Tensor> q_scale_opt, c10::optional<torch::Tensor> position_ids_opt,
    int64_t nope_dim, int64_t rot_dim, bool interleaved, bool deinterleave_out, bool seq_first,
    bool use_pos_scale, double beta, double orig_max_pe
) {
    c10::cuda::CUDAGuard guard(dq_out.device());
    if (dq_out.scalar_type() == torch::kBFloat16)
        return launch_mistral4_rope_scale<__nv_bfloat16, true>(
            dq_out, dk_out, cos, sin, q_scale_opt, position_ids_opt, nope_dim, rot_dim,
            interleaved, deinterleave_out, seq_first, use_pos_scale, float(beta), float(orig_max_pe));
    if (dq_out.scalar_type() == torch::kHalf)
        return launch_mistral4_rope_scale<__half, true>(
            dq_out, dk_out, cos, sin, q_scale_opt, position_ids_opt, nope_dim, rot_dim,
            interleaved, deinterleave_out, seq_first, use_pos_scale, float(beta), float(orig_max_pe));
    return launch_mistral4_rope_scale<float, true>(
        dq_out, dk_out, cos, sin, q_scale_opt, position_ids_opt, nope_dim, rot_dim,
        interleaved, deinterleave_out, seq_first, use_pos_scale, float(beta), float(orig_max_pe));
}

std::vector<torch::Tensor> ptx_ce_fwd_cuda(torch::Tensor logits, torch::Tensor target, int64_t ignore_index) {
    c10::cuda::CUDAGuard guard(logits.device());
    if (logits.scalar_type() == torch::kBFloat16) return launch_ptx_ce_fwd<__nv_bfloat16>(logits, target, ignore_index);
    if (logits.scalar_type() == torch::kHalf) return launch_ptx_ce_fwd<__half>(logits, target, ignore_index);
    return launch_ptx_ce_fwd<float>(logits, target, ignore_index);
}

torch::Tensor ptx_ce_bwd_cuda(
    torch::Tensor logits, torch::Tensor target, torch::Tensor lse, torch::Tensor grad_row_scale, int64_t ignore_index
) {
    c10::cuda::CUDAGuard guard(logits.device());
    if (logits.scalar_type() == torch::kBFloat16)
        return launch_ptx_ce_bwd<__nv_bfloat16>(logits, target, lse, grad_row_scale, ignore_index);
    if (logits.scalar_type() == torch::kHalf)
        return launch_ptx_ce_bwd<__half>(logits, target, lse, grad_row_scale, ignore_index);
    return launch_ptx_ce_bwd<float>(logits, target, lse, grad_row_scale, ignore_index);
}

std::vector<torch::Tensor> mistral4_router_softmax_topk_fwd_cuda(
    torch::Tensor logits,
    c10::optional<torch::Tensor> bias_opt,
    int64_t top_k,
    bool norm_topk_prob,
    double routed_scaling_factor,
    double eps
) {
    c10::cuda::CUDAGuard guard(logits.device());
    if (logits.scalar_type() == torch::kFloat32)
        return launch_router_softmax_topk_fwd<float>(logits, bias_opt, top_k, norm_topk_prob, float(routed_scaling_factor), float(eps));
    if (logits.scalar_type() == torch::kBFloat16)
        return launch_router_softmax_topk_fwd<__nv_bfloat16>(logits, bias_opt, top_k, norm_topk_prob, float(routed_scaling_factor), float(eps));
    return launch_router_softmax_topk_fwd<__half>(logits, bias_opt, top_k, norm_topk_prob, float(routed_scaling_factor), float(eps));
}

torch::Tensor mistral4_router_softmax_topk_bwd_cuda(
    torch::Tensor grad_weights,
    torch::Tensor logits,
    torch::Tensor topk_indices,
    torch::Tensor lse_log2,
    bool norm_topk_prob,
    double routed_scaling_factor,
    double eps
) {
    c10::cuda::CUDAGuard guard(logits.device());
    if (logits.scalar_type() == torch::kFloat32)
        return launch_router_softmax_topk_bwd<float>(grad_weights, logits, topk_indices, lse_log2, norm_topk_prob, float(routed_scaling_factor), float(eps));
    if (logits.scalar_type() == torch::kBFloat16)
        return launch_router_softmax_topk_bwd<__nv_bfloat16>(grad_weights, logits, topk_indices, lse_log2, norm_topk_prob, float(routed_scaling_factor), float(eps));
    return launch_router_softmax_topk_bwd<__half>(grad_weights, logits, topk_indices, lse_log2, norm_topk_prob, float(routed_scaling_factor), float(eps));
}

std::vector<torch::Tensor> mistral4_mla_prep_qkv_fwd_cuda(
    torch::Tensor q_bshd, torch::Tensor kv_bshd, torch::Tensor k_rot_shared,
    torch::Tensor cos, torch::Tensor sin,
    c10::optional<torch::Tensor> q_scale_opt, c10::optional<torch::Tensor> position_ids_opt,
    int64_t nope_dim, int64_t rot_dim, int64_t v_dim,
    bool interleaved, bool deinterleave_out, bool pad_v_to_qk, bool out_bshd,
    bool use_pos_scale, double beta, double orig_max_pe
) {
    c10::cuda::CUDAGuard guard(q_bshd.device());
    if (q_bshd.scalar_type() == torch::kBFloat16)
        return launch_mla_prep_qkv_fwd<__nv_bfloat16>(
            q_bshd, kv_bshd, k_rot_shared, cos, sin, q_scale_opt, position_ids_opt,
            nope_dim, rot_dim, v_dim, interleaved, deinterleave_out, pad_v_to_qk, out_bshd,
            use_pos_scale, float(beta), float(orig_max_pe));
    if (q_bshd.scalar_type() == torch::kHalf)
        return launch_mla_prep_qkv_fwd<__half>(
            q_bshd, kv_bshd, k_rot_shared, cos, sin, q_scale_opt, position_ids_opt,
            nope_dim, rot_dim, v_dim, interleaved, deinterleave_out, pad_v_to_qk, out_bshd,
            use_pos_scale, float(beta), float(orig_max_pe));
    return launch_mla_prep_qkv_fwd<float>(
        q_bshd, kv_bshd, k_rot_shared, cos, sin, q_scale_opt, position_ids_opt,
        nope_dim, rot_dim, v_dim, interleaved, deinterleave_out, pad_v_to_qk, out_bshd,
        use_pos_scale, float(beta), float(orig_max_pe));
}

std::vector<torch::Tensor> mistral4_mla_prep_qkv_bwd_cuda(
    torch::Tensor dq_out, torch::Tensor dk_out, torch::Tensor dv_out,
    torch::Tensor cos, torch::Tensor sin,
    c10::optional<torch::Tensor> q_scale_opt, c10::optional<torch::Tensor> position_ids_opt,
    int64_t nope_dim, int64_t rot_dim, int64_t v_dim,
    bool interleaved, bool deinterleave_out,
    bool use_pos_scale, double beta, double orig_max_pe
) {
    c10::cuda::CUDAGuard guard(dq_out.device());
    if (dq_out.scalar_type() == torch::kBFloat16)
        return launch_mla_prep_qkv_bwd<__nv_bfloat16>(
            dq_out, dk_out, dv_out, cos, sin, q_scale_opt, position_ids_opt,
            nope_dim, rot_dim, v_dim, interleaved, deinterleave_out,
            use_pos_scale, float(beta), float(orig_max_pe));
    if (dq_out.scalar_type() == torch::kHalf)
        return launch_mla_prep_qkv_bwd<__half>(
            dq_out, dk_out, dv_out, cos, sin, q_scale_opt, position_ids_opt,
            nope_dim, rot_dim, v_dim, interleaved, deinterleave_out,
            use_pos_scale, float(beta), float(orig_max_pe));
    return launch_mla_prep_qkv_bwd<float>(
        dq_out, dk_out, dv_out, cos, sin, q_scale_opt, position_ids_opt,
        nope_dim, rot_dim, v_dim, interleaved, deinterleave_out,
        use_pos_scale, float(beta), float(orig_max_pe));
}
"""

_ext_lock = threading.Lock()
_ext_module: Any = None


def _is_hopper_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


def _get_dist() -> Any:
    dist = sys.modules.get("torch.distributed")
    if dist is not None and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        return dist
    return None


def _local_rank(dist: Any) -> int:
    return int(os.environ.get("LOCAL_RANK", str(dist.get_rank())))


def get_mistral4_ptx_ext(force_reload: bool = False) -> Any:
    """Compile (once, multi-rank safe) and return the Hopper sm_90a Mistral4 MoE+MLA+CE PTX extension."""
    global _ext_module
    if not _is_hopper_cuda():
        return None
    if _ext_module is not None and not force_reload:
        return _ext_module
    with _ext_lock:
        if _ext_module is not None and not force_reload:
            return _ext_module
        header_dir = Path(__file__).resolve().parent
        header_text = (header_dir / "sm90_ptx_primitives.cuh").read_text(encoding="utf-8")
        sig = hashlib.sha256((header_text + _MISTRAL4_CPP_SRC + _MISTRAL4_CUDA_SRC).encode("utf-8")).hexdigest()[:12]
        mod_name = f"halo_mistral4_sm90_ptx_ext_{sig}"

        def _compile():
            return load_inline(
                name=mod_name,
                cpp_sources=_MISTRAL4_CPP_SRC,
                cuda_sources=_MISTRAL4_CUDA_SRC,
                functions=[
                    "glu_strided_fwd_cuda",
                    "glu_strided_bwd_cuda",
                    "glu_strided_bwd_with_act_cuda",
                    "router_bf16_fp32_fwd_cuda",
                    "router_bf16_fp32_bwd_dx_cuda",
                    "router_bf16_fp32_bwd_dw_cuda",
                    "moe_gather_permute_fwd_cuda",
                    "moe_gather_reduce_cuda",
                    "moe_weighted_unpermute_bwd_cuda",
                    "moe_route_hist_scan_cuda",
                    "moe_route_place_cuda",
                    "mistral4_rope_scale_fwd_cuda",
                    "mistral4_rope_scale_bwd_cuda",
                    "ptx_ce_fwd_cuda",
                    "ptx_ce_bwd_cuda",
                    "mistral4_router_softmax_topk_fwd_cuda",
                    "mistral4_router_softmax_topk_bwd_cuda",
                    "mistral4_mla_prep_qkv_fwd_cuda",
                    "mistral4_mla_prep_qkv_bwd_cuda",
                ],
                extra_include_paths=[str(header_dir)],
                extra_cflags=["-O3"],
                extra_cuda_cflags=[
                    "-gencode=arch=compute_90a,code=sm_90a",
                    "-O3",
                    "--expt-relaxed-constexpr",
                ],
                verbose=False,
            )

        dist = _get_dist()
        if dist is not None and _local_rank(dist) != 0:
            dist.barrier()
            _ext_module = _compile()
        else:
            _ext_module = _compile()
            if dist is not None:
                dist.barrier()
        return _ext_module


def _normalize_cos_sin_3d(cos: torch.Tensor, sin: torch.Tensor, B: int, S: int) -> tuple[torch.Tensor, torch.Tensor]:
    if cos.ndim == 2:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    elif cos.ndim == 4:
        cos = cos.squeeze(1) if cos.shape[1] == 1 else cos.squeeze(2)
        sin = sin.squeeze(1) if sin.shape[1] == 1 else sin.squeeze(2)
    return cos[:, :S, :].contiguous(), sin[:, :S, :].contiguous()


def _eager_mistral4_rope_scale(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    nope_dim: int,
    rot_dim: int,
    interleaved: bool,
    deinterleave_out: bool,
    seq_first: bool,
    q_scale: torch.Tensor | None,
    is_bwd: bool,
) -> torch.Tensor:
    B = x.shape[0]
    S = x.shape[1] if seq_first else x.shape[2]
    c3, s3 = _normalize_cos_sin_3d(cos, sin, B, S)
    half_rot = rot_dim // 2
    if c3.shape[-1] == rot_dim:
        c0, c1 = c3[..., :half_rot], c3[..., half_rot:]
        s0, s1 = s3[..., :half_rot], s3[..., half_rot:]
    else:
        c0 = c1 = c3[..., :half_rot]
        s0 = s1 = s3[..., :half_rot]

    if seq_first:
        c0, c1, s0, s1 = c0.unsqueeze(2), c1.unsqueeze(2), s0.unsqueeze(2), s1.unsqueeze(2)
        sc = q_scale.unsqueeze(2).unsqueeze(-1) if q_scale is not None else None
    else:
        c0, c1, s0, s1 = c0.unsqueeze(1), c1.unsqueeze(1), s0.unsqueeze(1), s1.unsqueeze(1)
        sc = q_scale.unsqueeze(1).unsqueeze(-1) if q_scale is not None else None

    dt = x.dtype
    xf = x.float()
    c0, c1, s0, s1 = c0.float(), c1.float(), s0.float(), s1.float()
    sc_f = sc.to(dt).float() if sc is not None else None

    parts = []
    if nope_dim > 0:
        xn = xf[..., :nope_dim]
        parts.append(xn * sc_f if sc_f is not None else xn)

    xr = xf[..., nope_dim : nope_dim + rot_dim]
    if not is_bwd:
        if interleaved:
            x0, x1 = xr[..., 0::2], xr[..., 1::2]
        else:
            x0, x1 = xr[..., :half_rot], xr[..., half_rot:]
        y0 = x0 * c0 - x1 * s0
        y1 = x1 * c1 + x0 * s1
        if sc_f is not None:
            y0 = y0.to(dt).float() * sc_f
            y1 = y1.to(dt).float() * sc_f
        if interleaved and not deinterleave_out:
            yr = torch.stack((y0, y1), dim=-1).flatten(-2)
        else:
            yr = torch.cat((y0, y1), dim=-1)
    else:
        if interleaved and not deinterleave_out:
            dy0, dy1 = xr[..., 0::2], xr[..., 1::2]
        else:
            dy0, dy1 = xr[..., :half_rot], xr[..., half_rot:]
        if sc_f is not None:
            dy0 = dy0 * sc_f
            dy1 = dy1 * sc_f
        dx0 = dy0 * c0 + dy1 * s1
        dx1 = -dy0 * s0 + dy1 * c1
        yr = torch.stack((dx0, dx1), dim=-1).flatten(-2) if interleaved else torch.cat((dx0, dx1), dim=-1)
    parts.append(yr)

    if nope_dim + rot_dim < x.shape[-1]:
        xt = xf[..., nope_dim + rot_dim :]
        parts.append(xt * sc_f if sc_f is not None else xt)

    return torch.cat(parts, dim=-1).to(dt)


class _PTXMistral4RoPEScaleFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_scale: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        nope_dim: int,
        rot_dim: int,
        interleaved: bool,
        deinterleave_out: bool,
        seq_first: bool,
        use_pos_scale: bool,
        beta: float,
        orig_max_pe: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = q.shape[0]
        S = q.shape[1] if seq_first else q.shape[2]
        c3, s3 = _normalize_cos_sin_3d(cos, sin, B, S)
        ext = get_mistral4_ptx_ext() if (q.is_cuda and q.dtype in _CUDA_PTX_DTYPES and k.dtype == q.dtype) else None

        if ext is not None and q.stride(-1) == 1 and k.stride(-1) == 1:
            c3_t = c3.to(q.dtype)
            s3_t = s3.to(q.dtype)
            q_out, k_out = ext.mistral4_rope_scale_fwd_cuda(
                q,
                k,
                c3_t,
                s3_t,
                q_scale,
                position_ids,
                int(nope_dim),
                int(rot_dim),
                bool(interleaved),
                bool(deinterleave_out),
                bool(seq_first),
                bool(use_pos_scale),
                float(beta),
                float(orig_max_pe),
            )
            ctx.save_for_backward(
                c3_t,
                s3_t,
                q_scale if q_scale is not None else torch.empty(0, device=q.device),
                position_ids if position_ids is not None else torch.empty(0, device=q.device, dtype=torch.long),
            )
        else:
            if use_pos_scale and position_ids is not None:
                eff_scale = 1.0 + float(beta) * torch.log(1.0 + torch.floor(position_ids.float() / float(orig_max_pe)))
            else:
                eff_scale = q_scale
            q_out = _eager_mistral4_rope_scale(
                q, c3, s3, nope_dim, rot_dim, interleaved, deinterleave_out, seq_first, eff_scale, False
            )
            k_out = _eager_mistral4_rope_scale(
                k, c3, s3, nope_dim, rot_dim, interleaved, deinterleave_out, seq_first, None, False
            )
            ctx.save_for_backward(
                c3,
                s3,
                eff_scale if eff_scale is not None else torch.empty(0, device=q.device),
                position_ids if position_ids is not None else torch.empty(0, device=q.device, dtype=torch.long),
            )

        ctx.has_q_scale = q_scale is not None
        ctx.use_pos_scale = bool(use_pos_scale and position_ids is not None)
        ctx.nope_dim = int(nope_dim)
        ctx.rot_dim = int(rot_dim)
        ctx.interleaved = bool(interleaved)
        ctx.deinterleave_out = bool(deinterleave_out)
        ctx.seq_first = bool(seq_first)
        ctx.beta = float(beta)
        ctx.orig_max_pe = float(orig_max_pe)
        return q_out, k_out

    @staticmethod
    def backward(ctx: Any, dq_out: torch.Tensor, dk_out: torch.Tensor):
        c3, s3, qs_saved, pos_saved = ctx.saved_tensors
        q_scale = qs_saved if ctx.has_q_scale else None
        pos_ids = pos_saved if ctx.use_pos_scale else None
        ext = (
            get_mistral4_ptx_ext()
            if (dq_out.is_cuda and dq_out.dtype in _CUDA_PTX_DTYPES and dk_out.dtype == dq_out.dtype)
            else None
        )

        if ext is not None and dq_out.stride(-1) == 1 and dk_out.stride(-1) == 1:
            dq, dk = ext.mistral4_rope_scale_bwd_cuda(
                dq_out,
                dk_out,
                c3.to(dq_out.dtype),
                s3.to(dq_out.dtype),
                q_scale,
                pos_ids,
                ctx.nope_dim,
                ctx.rot_dim,
                ctx.interleaved,
                ctx.deinterleave_out,
                ctx.seq_first,
                ctx.use_pos_scale,
                ctx.beta,
                ctx.orig_max_pe,
            )
        else:
            eff_scale = qs_saved if (ctx.has_q_scale or ctx.use_pos_scale) else None
            dq = _eager_mistral4_rope_scale(
                dq_out,
                c3,
                s3,
                ctx.nope_dim,
                ctx.rot_dim,
                ctx.interleaved,
                ctx.deinterleave_out,
                ctx.seq_first,
                eff_scale,
                True,
            )
            dk = _eager_mistral4_rope_scale(
                dk_out,
                c3,
                s3,
                ctx.nope_dim,
                ctx.rot_dim,
                ctx.interleaved,
                ctx.deinterleave_out,
                ctx.seq_first,
                None,
                True,
            )
        return dq, dk, None, None, None, None, None, None, None, None, None, None, None, None


def ptx_mistral4_rope_scale(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    q_scale: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    nope_dim: int = 0,
    rot_dim: int | None = None,
    interleaved: bool = True,
    deinterleave_out: bool = True,
    seq_first: bool = False,
    beta: float = 0.0,
    orig_max_pe: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch Hopper PTX Interleaved YARN RoPE + Llama-4 log-scale Q fusion for Mistral4 MLA."""
    rdim = int(q.shape[-1] - nope_dim) if rot_dim is None else int(rot_dim)
    use_pos_scale = (q_scale is None) and (position_ids is not None) and (beta != 0.0) and (orig_max_pe > 0.0)
    qs_2d = None
    if q_scale is not None:
        qs_2d = q_scale.reshape(q_scale.shape[0], -1)
    return _PTXMistral4RoPEScaleFn.apply(
        q,
        k,
        cos,
        sin,
        qs_2d,
        position_ids,
        int(nope_dim),
        rdim,
        bool(interleaved),
        bool(deinterleave_out),
        bool(seq_first),
        bool(use_pos_scale),
        float(beta),
        float(orig_max_pe),
    )


def ptx_apply_rotary_pos_emb_interleave(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact drop-in replacement for transformers ``apply_rotary_pos_emb_interleave``."""
    del position_ids
    return ptx_mistral4_rope_scale(
        q,
        k,
        cos,
        sin,
        nope_dim=0,
        rot_dim=q.shape[-1],
        interleaved=True,
        deinterleave_out=True,
        seq_first=(unsqueeze_dim == 2),
    )


def ptx_apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact drop-in replacement for transformers ``apply_rotary_pos_emb``."""
    del position_ids
    return ptx_mistral4_rope_scale(
        q,
        k,
        cos,
        sin,
        nope_dim=0,
        rot_dim=q.shape[-1],
        interleaved=False,
        deinterleave_out=False,
        seq_first=(unsqueeze_dim == 2),
    )


class _PTXCrossEntropyFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, logits: torch.Tensor, target: torch.Tensor, ignore_index: int, reduction: str
    ) -> torch.Tensor:
        logits_2d = logits.reshape(-1, logits.shape[-1])
        if logits_2d.stride(-1) != 1:
            logits_2d = logits_2d.contiguous()
        target_1d = target.reshape(-1).to(torch.long).contiguous()
        ext = get_mistral4_ptx_ext()
        loss_rows, lse = ext.ptx_ce_fwd_cuda(logits_2d, target_1d, int(ignore_index))

        ctx.save_for_backward(logits_2d, target_1d, lse)
        ctx.orig_shape = logits.shape
        ctx.target_shape = target.shape
        ctx.ignore_index = int(ignore_index)
        ctx.reduction = reduction

        if reduction == "none":
            return loss_rows.view(target.shape)
        if reduction == "sum":
            return loss_rows.sum()
        # mean over non-ignored tokens
        valid = (target_1d != int(ignore_index)) & (target_1d >= 0) & (target_1d < logits_2d.shape[1])
        denom = valid.to(torch.float32).sum().clamp(min=1.0)
        ctx.denom = denom
        return loss_rows.sum() / denom

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        logits_2d, target_1d, lse = ctx.saved_tensors
        n_rows = logits_2d.shape[0]
        if ctx.reduction == "none":
            row_scale = grad_output.reshape(-1).to(torch.float32).contiguous()
        elif ctx.reduction == "sum":
            row_scale = grad_output.to(torch.float32).expand(n_rows).contiguous()
        else:
            row_scale = (grad_output.to(torch.float32) / ctx.denom).expand(n_rows).contiguous()
        ext = get_mistral4_ptx_ext()
        grad_2d = ext.ptx_ce_bwd_cuda(logits_2d, target_1d, lse, row_scale, ctx.ignore_index)
        return grad_2d.view(ctx.orig_shape), None, None, None


def ptx_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int = -100,
    reduction: str = "mean",
) -> torch.Tensor:
    """Zero-Triton, zero-extra-logits-VRAM Hopper PTX cross-entropy (saved-LSE single-pass bwd)."""
    return _PTXCrossEntropyFn.apply(input, target, int(ignore_index), reduction)


class _PTXMistral4RouterSoftmaxTopKFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        logits: torch.Tensor,
        bias: torch.Tensor | None,
        top_k: int,
        norm_topk_prob: bool,
        routed_scaling_factor: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits_2d = logits if logits.stride(-1) == 1 else logits.contiguous()
        ext = get_mistral4_ptx_ext()
        topk_indices, topk_weights, lse_log2 = ext.mistral4_router_softmax_topk_fwd_cuda(
            logits_2d,
            bias,
            int(top_k),
            bool(norm_topk_prob),
            float(routed_scaling_factor),
            float(eps),
        )
        ctx.save_for_backward(logits_2d, topk_indices, lse_log2)
        ctx.norm_topk_prob = bool(norm_topk_prob)
        ctx.routed_scaling_factor = float(routed_scaling_factor)
        ctx.eps = float(eps)
        ctx.mark_non_differentiable(topk_indices)
        return topk_indices, topk_weights

    @staticmethod
    def backward(ctx: Any, _grad_indices, grad_weights: torch.Tensor):
        if grad_weights is None:
            return None, None, None, None, None, None
        logits_2d, topk_indices, lse_log2 = ctx.saved_tensors
        ext = get_mistral4_ptx_ext()
        d_logits = ext.mistral4_router_softmax_topk_bwd_cuda(
            grad_weights,
            logits_2d,
            topk_indices,
            lse_log2,
            ctx.norm_topk_prob,
            ctx.routed_scaling_factor,
            ctx.eps,
        )
        return d_logits, None, None, None, None, None


def ptx_mistral4_router_softmax_topk(
    logits: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    top_k: int = 4,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch Hopper PTX warp-per-token fused softmax + bias + top-k + renorm + scale."""
    return _PTXMistral4RouterSoftmaxTopKFn.apply(
        logits, bias, int(top_k), bool(norm_topk_prob), float(routed_scaling_factor), float(eps)
    )


class _PTXMistral4MLAPrepQKVFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q_bshd: torch.Tensor,
        kv_bshd: torch.Tensor,
        k_rot_shared: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        q_scale: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        nope_dim: int,
        rot_dim: int,
        v_dim: int,
        interleaved: bool,
        deinterleave_out: bool,
        pad_v_to_qk: bool,
        out_bshd: bool,
        use_pos_scale: bool,
        beta: float,
        orig_max_pe: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, H, _ = q_bshd.shape
        c3, s3 = _normalize_cos_sin_3d(cos, sin, B, S)
        c3_t = c3.to(q_bshd.dtype)
        s3_t = s3.to(q_bshd.dtype)
        q_in = q_bshd if q_bshd.stride(-1) == 1 else q_bshd.contiguous()
        kv_in = kv_bshd if kv_bshd.stride(-1) == 1 else kv_bshd.contiguous()
        kr_in = k_rot_shared if k_rot_shared.stride(-1) == 1 else k_rot_shared.contiguous()

        ext = get_mistral4_ptx_ext()
        q_out, k_out, v_out = ext.mistral4_mla_prep_qkv_fwd_cuda(
            q_in,
            kv_in,
            kr_in,
            c3_t,
            s3_t,
            q_scale,
            position_ids,
            int(nope_dim),
            int(rot_dim),
            int(v_dim),
            bool(interleaved),
            bool(deinterleave_out),
            bool(pad_v_to_qk),
            bool(out_bshd),
            bool(use_pos_scale),
            float(beta),
            float(orig_max_pe),
        )
        ctx.save_for_backward(
            c3_t,
            s3_t,
            q_scale if q_scale is not None else torch.empty(0, device=q_bshd.device),
            position_ids if position_ids is not None else torch.empty(0, device=q_bshd.device, dtype=torch.long),
        )
        ctx.has_q_scale = q_scale is not None
        ctx.use_pos_scale = bool(use_pos_scale and position_ids is not None)
        ctx.nope_dim = int(nope_dim)
        ctx.rot_dim = int(rot_dim)
        ctx.v_dim = int(v_dim)
        ctx.interleaved = bool(interleaved)
        ctx.deinterleave_out = bool(deinterleave_out)
        ctx.beta = float(beta)
        ctx.orig_max_pe = float(orig_max_pe)
        return q_out, k_out, v_out

    @staticmethod
    def backward(ctx: Any, dq_out: torch.Tensor, dk_out: torch.Tensor, dv_out: torch.Tensor):
        c3_t, s3_t, qs_saved, pos_saved = ctx.saved_tensors
        q_scale = qs_saved if ctx.has_q_scale else None
        pos_ids = pos_saved if ctx.use_pos_scale else None
        dq_in = dq_out if dq_out.stride(-1) == 1 else dq_out.contiguous()
        dk_in = dk_out if dk_out.stride(-1) == 1 else dk_out.contiguous()
        dv_in = dv_out if dv_out.stride(-1) == 1 else dv_out.contiguous()

        ext = get_mistral4_ptx_ext()
        dq_bshd, dkv_bshd, dkrot_bs = ext.mistral4_mla_prep_qkv_bwd_cuda(
            dq_in,
            dk_in,
            dv_in,
            c3_t.to(dq_in.dtype),
            s3_t.to(dq_in.dtype),
            q_scale,
            pos_ids,
            ctx.nope_dim,
            ctx.rot_dim,
            ctx.v_dim,
            ctx.interleaved,
            ctx.deinterleave_out,
            ctx.use_pos_scale,
            ctx.beta,
            ctx.orig_max_pe,
        )
        return (
            dq_bshd,
            dkv_bshd,
            dkrot_bs,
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


def ptx_mistral4_mla_prep_qkv(
    q_bshd: torch.Tensor,
    kv_bshd: torch.Tensor,
    k_rot_shared: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    q_scale: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    nope_dim: int,
    rot_dim: int,
    v_dim: int,
    interleaved: bool = True,
    deinterleave_out: bool = True,
    pad_v_to_qk: bool = True,
    out_bshd: bool = False,
    beta: float = 0.0,
    orig_max_pe: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch Hopper PTX full MLA Q/K/V prep: BSHD->BHSD (or zero-copy BSHD-backed BHSD view) +
    Interleaved YARN RoPE + Llama-4 log-scale Q + shared k_rot broadcast + optional V zero-pad."""
    use_pos_scale = (q_scale is None) and (position_ids is not None) and (beta != 0.0) and (orig_max_pe > 0.0)
    qs_2d = q_scale.reshape(q_scale.shape[0], -1) if q_scale is not None else None
    return _PTXMistral4MLAPrepQKVFn.apply(
        q_bshd,
        kv_bshd,
        k_rot_shared,
        cos,
        sin,
        qs_2d,
        position_ids,
        int(nope_dim),
        int(rot_dim),
        int(v_dim),
        bool(interleaved),
        bool(deinterleave_out),
        bool(pad_v_to_qk),
        bool(out_bshd),
        bool(use_pos_scale),
        float(beta),
        float(orig_max_pe),
    )


class _PTXRouterBF16FP32LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        ext = get_mistral4_ptx_ext()
        if ext is not None and x_2d.is_cuda and x_2d.dtype == torch.bfloat16 and weight.dtype == torch.float32:
            y_2d = ext.router_bf16_fp32_fwd_cuda(x_2d, weight)
        else:
            y_2d = torch.nn.functional.linear(x_2d.float(), weight)
        ctx.save_for_backward(
            x_2d if ctx.needs_input_grad[1] else None,
            weight if ctx.needs_input_grad[0] else None,
        )
        ctx.orig_shape = orig_shape
        return y_2d.view(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        x_2d, weight = ctx.saved_tensors
        dy_2d = grad_out.contiguous().to(torch.float32).view(-1, grad_out.shape[-1])
        ext = get_mistral4_ptx_ext()
        use_ptx = ext is not None and dy_2d.is_cuda
        grad_x = None
        if ctx.needs_input_grad[0]:
            dx_2d = (
                ext.router_bf16_fp32_bwd_dx_cuda(dy_2d, weight)
                if use_ptx and weight.dtype == torch.float32
                else (dy_2d @ weight).to(torch.bfloat16)
            )
            grad_x = dx_2d.view(ctx.orig_shape)
        grad_w = None
        if ctx.needs_input_grad[1]:
            grad_w = (
                ext.router_bf16_fp32_bwd_dw_cuda(dy_2d, x_2d)
                if use_ptx and x_2d.dtype == torch.bfloat16
                else (dy_2d.t() @ x_2d.float())
            )
        return grad_x, grad_w


def ptx_bf16_fp32_router_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Zero-upcast Hopper PTX BF16-input x FP32-weight -> FP32 router linear (eliminates flat.float() alloc/save)."""
    return _PTXRouterBF16FP32LinearFn.apply(x, weight)
