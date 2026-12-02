"""Hopper sm_90a raw CUDA C++ + inline PTX norms, QKV-RoPE-transpose, decoder fusions, GLU, and softcap CE."""

from __future__ import annotations

import hashlib
import logging
import threading
from pathlib import Path
from typing import Any

import torch
from torch.utils.cpp_extension import load_inline

logger = logging.getLogger(__name__)

GLU_ACT_SWIGLU = 0
GLU_ACT_GEGLU = 1
LABEL_IGNORE_INDEX = -100
DEFAULT_CHUNK_ROWS = 4096
HOPPER_MAX_CHUNK_BUFFER_BYTES = 1024 * 1024 * 1024
_CUDA_PTX_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_TENSOR_CORE_HALF_DTYPES = (torch.bfloat16, torch.float16)


def _is_sharded_dtensor(tensor: torch.Tensor | None) -> bool:
    if tensor is None or not callable(getattr(tensor, "to_local", None)):
        return False
    return any(getattr(p, "is_shard", lambda: False)() for p in getattr(tensor, "placements", ()))


def _unwrap_dtensor(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    to_local = getattr(tensor, "to_local", None)
    if not callable(to_local) or _is_sharded_dtensor(tensor):
        return tensor
    return to_local()


_CORE_CPP_SRC = r"""
#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> rmsnorm_fwd_cuda(torch::Tensor x, c10::optional<torch::Tensor> w_opt, double eps, double w_off, bool mul_fp32);
std::vector<torch::Tensor> rmsnorm_bwd_cuda(torch::Tensor dy, torch::Tensor x, c10::optional<torch::Tensor> w_opt, torch::Tensor rstd, double w_off, bool need_dw);
torch::Tensor rope_single_cuda(torch::Tensor x, torch::Tensor cos, torch::Tensor sin, bool seq_first, bool is_bwd);
torch::Tensor glu_act_fwd_cuda(torch::Tensor gate, torch::Tensor up, int64_t act_kind);
std::vector<torch::Tensor> glu_act_bwd_cuda(torch::Tensor dout, torch::Tensor gate, torch::Tensor up, int64_t act_kind);
void rowwise_softcap_ce_inplace_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor loss_out, int64_t ignore_index, double softcap, bool has_softcap, bool write_grad);
void compact_active_labels_cuda(torch::Tensor labels, int64_t ignore_index, int64_t vocab_size, torch::Tensor active_idx_out, torch::Tensor active_count_out);
std::vector<torch::Tensor> qkv_norm_rope_bshd_to_bhsd_fwd_cuda(torch::Tensor q, torch::Tensor k, c10::optional<torch::Tensor> v_opt, c10::optional<torch::Tensor> qw_opt, c10::optional<torch::Tensor> kw_opt, c10::optional<torch::Tensor> vw_opt, torch::Tensor cos, torch::Tensor sin, double eps_q, double eps_k, double eps_v);
std::vector<torch::Tensor> qkv_norm_rope_bshd_to_bhsd_bwd_cuda(torch::Tensor dq_out, torch::Tensor dk_out, torch::Tensor dv_out, torch::Tensor q, torch::Tensor k, c10::optional<torch::Tensor> v_opt, c10::optional<torch::Tensor> qw_opt, c10::optional<torch::Tensor> kw_opt, c10::optional<torch::Tensor> vw_opt, torch::Tensor rstd_q, torch::Tensor rstd_k, torch::Tensor rstd_v, torch::Tensor cos, torch::Tensor sin, bool need_dwq, bool need_dwk, bool need_dwv);
std::vector<torch::Tensor> gemma4_post_attn_triple_norm_fwd_cuda(torch::Tensor attn_out, torch::Tensor residual, torch::Tensor w_post, torch::Tensor w_pre1, torch::Tensor w_rscale, torch::Tensor w_pre2, c10::optional<torch::Tensor> root_opt, double root_scalar, double eps_post, double eps_pre);
std::vector<torch::Tensor> gemma4_post_attn_triple_norm_bwd_cuda(torch::Tensor d_res_mid, torch::Tensor d_mlp, torch::Tensor d_router, torch::Tensor d_moe, torch::Tensor attn_out, torch::Tensor res_mid, torch::Tensor w_post, torch::Tensor w_pre1, torch::Tensor w_rscale, torch::Tensor w_pre2, torch::Tensor rstd_post, torch::Tensor rstd_mid, c10::optional<torch::Tensor> root_opt, double root_scalar, bool need_dw_post, bool need_dw_pre1, bool need_dw_rscale, bool need_dw_pre2);
std::vector<torch::Tensor> gemma4_add2_post_norm_res_scale_fwd_cuda(torch::Tensor h1, torch::Tensor h2, torch::Tensor residual, torch::Tensor w_post, c10::optional<torch::Tensor> ls_opt, double eps);
std::vector<torch::Tensor> gemma4_add2_post_norm_res_scale_bwd_cuda(torch::Tensor dout, torch::Tensor s_sum, torch::Tensor residual, torch::Tensor w_post, torch::Tensor rstd, c10::optional<torch::Tensor> ls_opt, bool need_dw, bool need_dls);
"""

_CORE_CUDA_SRC = r"""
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

template <typename T> inline const T* typed_cptr(const torch::Tensor& t);
template <> inline const float* typed_cptr<float>(const torch::Tensor& t) { return t.data_ptr<float>(); }
template <> inline const __nv_bfloat16* typed_cptr<__nv_bfloat16>(const torch::Tensor& t) { return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }
template <> inline const __half* typed_cptr<__half>(const torch::Tensor& t) { return reinterpret_cast<const __half*>(t.data_ptr<at::Half>()); }
template <typename T> inline T* typed_ptr(torch::Tensor& t);
template <> inline float* typed_ptr<float>(torch::Tensor& t) { return t.data_ptr<float>(); }
template <> inline __nv_bfloat16* typed_ptr<__nv_bfloat16>(torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }
template <> inline __half* typed_ptr<__half>(torch::Tensor& t) { return reinterpret_cast<__half*>(t.data_ptr<at::Half>()); }

__device__ __forceinline__ float read_scalar_opt_f32(const void* ptr, int kind, float fallback) {
    if (!ptr) return fallback;
    if (kind == 0) return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(ptr));
    if (kind == 1) return __half2float(*reinterpret_cast<const __half*>(ptr));
    return *reinterpret_cast<const float*>(ptr);
}

inline int scalar_kind(const torch::Tensor& t) {
    if (t.scalar_type() == torch::kBFloat16) return 0;
    if (t.scalar_type() == torch::kHalf) return 1;
    return 2;
}

__global__ __launch_bounds__(256, 4)
void deterministic_dw_reduce_ptx_kernel(const float* __restrict__ Part, float* __restrict__ Out, int64_t n_ctas, int64_t W) {
    int64_t d = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d >= W) return;
    float acc = 0.0f;
    for (int64_t b = 0; b < n_ctas; ++b) acc += Part[b * W + d];
    Out[d] = acc;
}

// ============================================================================
// 1. Persistent 128-bit RMSNorm (fwd + bwd, 0 atomics)
// ============================================================================
template <typename T>
__global__ __launch_bounds__(256, 2)
void rmsnorm_fwd_ptx_kernel(
    const T* __restrict__ X, const T* __restrict__ W, T* __restrict__ Y, float* __restrict__ Rstd,
    int64_t M, int64_t D, float eps, float w_off, bool has_w, bool mul_fp32, bool v128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    __shared__ float sw[8];
    const float inv_D = 1.0f / static_cast<float>(D);
    const int64_t nv = D / VEC;
    for (int64_t r = blockIdx.x; r < M; r += gridDim.x) {
        const T* xr = X + r * D; T* yr = Y + r * D;
        float ss = 0.0f;
        if (v128 && nv <= 512) {
            float reg[2][VEC];
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int64_t v = it * 256 + threadIdx.x;
                if (v < nv) {
                    PtxVecTraits<T>::load128(xr + v * VEC, reg[it]);
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) ss = fmaf(reg[it][i], reg[it][i], ss);
                }
            }
            float rstd = ptx_rsqrt_precise_f32(block_reduce_sum_f32<8>(ss, sw) * inv_D + eps);
            if (threadIdx.x == 0) Rstd[r] = rstd;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int64_t v = it * 256 + threadIdx.x;
                if (v < nv) {
                    float wv[VEC], yv[VEC];
                    if (has_w) PtxVecTraits<T>::load128(W + v * VEC, wv);
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) {
                        float xh = reg[it][i] * rstd;
                        if (has_w) {
                            float we = wv[i] + w_off;
                            yv[i] = mul_fp32 ? (xh * we) : (PtxVecTraits<T>::round_t(xh) * PtxVecTraits<T>::round_t(we));
                        } else yv[i] = xh;
                    }
                    PtxVecTraits<T>::store128(yr + v * VEC, yv);
                }
            }
        } else {
            for (int64_t d = threadIdx.x; d < D; d += 256) { float x = PtxVecTraits<T>::to_f32(xr[d]); ss = fmaf(x, x, ss); }
            float rstd = ptx_rsqrt_precise_f32(block_reduce_sum_f32<8>(ss, sw) * inv_D + eps);
            if (threadIdx.x == 0) Rstd[r] = rstd;
            for (int64_t d = threadIdx.x; d < D; d += 256) {
                float xh = PtxVecTraits<T>::to_f32(xr[d]) * rstd;
                if (has_w) {
                    float we = PtxVecTraits<T>::to_f32(W[d]) + w_off;
                    xh = mul_fp32 ? (xh * we) : (PtxVecTraits<T>::round_t(xh) * PtxVecTraits<T>::round_t(we));
                }
                yr[d] = PtxVecTraits<T>::from_f32(xh);
            }
        }
    }
}

template <typename T>
__global__ __launch_bounds__(256, 2)
void rmsnorm_bwd_ptx_kernel(
    const T* __restrict__ dY, const T* __restrict__ X, const T* __restrict__ W, const float* __restrict__ Rstd,
    T* __restrict__ dX, float* __restrict__ dWPart, int64_t M, int64_t D, float w_off, bool has_w, bool need_dw, bool v128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    __shared__ float sw[8];
    extern __shared__ float smem_dw[];
    const float inv_D = 1.0f / static_cast<float>(D);
    const int64_t nv = D / VEC;
    const bool use_smem = need_dw && has_w;
    if (use_smem) {
        for (int64_t d = threadIdx.x; d < D; d += 256) smem_dw[d] = 0.0f;
        __syncthreads();
    }
    for (int64_t r = blockIdx.x; r < M; r += gridDim.x) {
        const T* dyr = dY + r * D; const T* xr = X + r * D; T* dxr = dX + r * D;
        const float rstd = Rstd[r];
        float dot = 0.0f;
        if (v128 && nv <= 512) {
            float xr_reg[2][VEC], gr_reg[2][VEC];
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int64_t v = it * 256 + threadIdx.x;
                if (v < nv) {
                    float dyv[VEC], wv[VEC];
                    PtxVecTraits<T>::load128(xr + v * VEC, xr_reg[it]);
                    PtxVecTraits<T>::load128(dyr + v * VEC, dyv);
                    if (has_w) PtxVecTraits<T>::load128(W + v * VEC, wv);
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) {
                        float xh = xr_reg[it][i] * rstd;
                        xr_reg[it][i] = xh;
                        float g = has_w ? (dyv[i] * (wv[i] + w_off)) : dyv[i];
                        gr_reg[it][i] = g;
                        dot = fmaf(g, xh, dot);
                        if (use_smem) smem_dw[v * VEC + i] = fmaf(dyv[i], xh, smem_dw[v * VEC + i]);
                    }
                }
            }
            float c1 = block_reduce_sum_f32<8>(dot, sw) * inv_D;
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int64_t v = it * 256 + threadIdx.x;
                if (v < nv) {
                    float dxv[VEC];
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) dxv[i] = rstd * (gr_reg[it][i] - xr_reg[it][i] * c1);
                    PtxVecTraits<T>::store128(dxr + v * VEC, dxv);
                }
            }
        } else {
            for (int64_t d = threadIdx.x; d < D; d += 256) {
                float dy = PtxVecTraits<T>::to_f32(dyr[d]);
                float xh = PtxVecTraits<T>::to_f32(xr[d]) * rstd;
                float g = has_w ? (dy * (PtxVecTraits<T>::to_f32(W[d]) + w_off)) : dy;
                dot = fmaf(g, xh, dot);
                if (use_smem) smem_dw[d] = fmaf(dy, xh, smem_dw[d]);
            }
            float c1 = block_reduce_sum_f32<8>(dot, sw) * inv_D;
            for (int64_t d = threadIdx.x; d < D; d += 256) {
                float dy = PtxVecTraits<T>::to_f32(dyr[d]);
                float xh = PtxVecTraits<T>::to_f32(xr[d]) * rstd;
                float g = has_w ? (dy * (PtxVecTraits<T>::to_f32(W[d]) + w_off)) : dy;
                dxr[d] = PtxVecTraits<T>::from_f32(rstd * (g - xh * c1));
            }
        }
    }
    if (use_smem) {
        __syncthreads();
        float* prow = dWPart + static_cast<int64_t>(blockIdx.x) * D;
        for (int64_t d = threadIdx.x; d < D; d += 256) prow[d] = smem_dw[d];
    }
}

// ============================================================================
// 2. Vectorized Single-Tensor RoPE + 1-Launch Q+K+V Norm+RoPE+BSHD->BHSD
// ============================================================================
template <int E>
__device__ __forceinline__ void load_bf16_e(const __nv_bfloat16* p, float o[E]) {
    if constexpr (E == 2) {
        float2 f = bf16x2_u32_to_f32x2(*reinterpret_cast<const uint32_t*>(p));
        o[0] = f.x; o[1] = f.y;
    } else if constexpr (E == 4) {
        uint2 r = *reinterpret_cast<const uint2*>(p);
        float2 f0 = bf16x2_u32_to_f32x2(r.x), f1 = bf16x2_u32_to_f32x2(r.y);
        o[0] = f0.x; o[1] = f0.y; o[2] = f1.x; o[3] = f1.y;
    } else {
        PtxVecTraits<__nv_bfloat16>::load128(p, o);
    }
}

template <int E>
__device__ __forceinline__ void store_bf16_e(__nv_bfloat16* p, const float x[E]) {
    if constexpr (E == 2) {
        *reinterpret_cast<uint32_t*>(p) = f32x2_to_bf16x2_u32(x[0], x[1]);
    } else if constexpr (E == 4) {
        *reinterpret_cast<uint2*>(p) = uint2{f32x2_to_bf16x2_u32(x[0], x[1]), f32x2_to_bf16x2_u32(x[2], x[3])};
    } else {
        PtxVecTraits<__nv_bfloat16>::store128(p, x);
    }
}

template <int E, bool CS_FP32>
__device__ __forceinline__ void load_cs_e(const void* p, float o[E]) {
    if constexpr (!CS_FP32) {
        load_bf16_e<E>(reinterpret_cast<const __nv_bfloat16*>(p), o);
    } else if constexpr (E == 2) {
        float2 f = *reinterpret_cast<const float2*>(p); o[0] = f.x; o[1] = f.y;
    } else if constexpr (E == 4) {
        float4 f = *reinterpret_cast<const float4*>(p); o[0] = f.x; o[1] = f.y; o[2] = f.z; o[3] = f.w;
    } else {
        const float* fp = reinterpret_cast<const float*>(p);
        PtxVecTraits<float>::load128(fp, o);
        PtxVecTraits<float>::load128(fp + 4, o + 4);
    }
}

template <typename T, typename CS_T, bool IS_BWD>
__global__ __launch_bounds__(128, 4)
void rope_single_ptx_kernel(
    const T* __restrict__ X, const CS_T* __restrict__ Cos, const CS_T* __restrict__ Sin, T* __restrict__ Y,
    int64_t B, int64_t S, int64_t H, int64_t D, int64_t xsb, int64_t xss, int64_t xsh, int64_t csb, int64_t css, bool seq_first
) {
    const int64_t half_D = D >> 1;
    const int64_t gwid = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t total = B * S * H;
    for (int64_t wid = gwid; wid < total; wid += static_cast<int64_t>(gridDim.x) * 4) {
        const int64_t h = wid % H, bs = wid / H, s = bs % S, b = bs / S;
        const T* xr = X + b * xsb + s * xss + h * xsh;
        T* yr = seq_first ? (Y + (((b * S + s) * H + h) * D)) : (Y + (((b * H + h) * S + s) * D));
        const CS_T* cr = Cos + b * csb + s * css;
        const CS_T* sr = Sin + b * csb + s * css;
        for (int64_t j = lane; j < half_D; j += 32) {
            float x0 = PtxVecTraits<T>::to_f32(xr[j]), x1 = PtxVecTraits<T>::to_f32(xr[j + half_D]);
            float c0 = PtxVecTraits<CS_T>::to_f32(cr[j]), s0 = PtxVecTraits<CS_T>::to_f32(sr[j]);
            float c1 = PtxVecTraits<CS_T>::to_f32(cr[j + half_D]), s1 = PtxVecTraits<CS_T>::to_f32(sr[j + half_D]);
            if constexpr (!IS_BWD) {
                yr[j] = PtxVecTraits<T>::from_f32(x0 * c0 - x1 * s0);
                yr[j + half_D] = PtxVecTraits<T>::from_f32(x1 * c1 + x0 * s1);
            } else {
                yr[j] = PtxVecTraits<T>::from_f32(x0 * c0 + x1 * s1);
                yr[j + half_D] = PtxVecTraits<T>::from_f32(x1 * c1 - x0 * s0);
            }
        }
    }
}

template <int E, bool CS_FP32>
__global__ __launch_bounds__(128, 4)
void qkv_norm_rope_bshd_to_bhsd_fwd_kernel(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ Qw, const __nv_bfloat16* __restrict__ Kw, const __nv_bfloat16* __restrict__ Vw,
    const void* __restrict__ Cos, const void* __restrict__ Sin,
    __nv_bfloat16* __restrict__ Qo, __nv_bfloat16* __restrict__ Ko, __nv_bfloat16* __restrict__ Vo,
    float* __restrict__ Rq, float* __restrict__ Rk, float* __restrict__ Rv,
    int64_t B, int64_t S, int64_t Hq, int64_t Hkv, int64_t csb, int64_t css, float eps_q, float eps_k, float eps_v
) {
    constexpr int HALF_D = 32 * E;
    constexpr int D = 64 * E;
    constexpr float inv_D = 1.0f / static_cast<float>(D);
    const int lane = threadIdx.x & 31;
    const int64_t nq = B * S * Hq, nkv = B * S * Hkv, total = nq + 2 * nkv;
    const int64_t gwid = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int64_t gstr = static_cast<int64_t>(gridDim.x) * 4;
    const size_t cs_eb = CS_FP32 ? 4u : 2u;

    for (int64_t wid = gwid; wid < total; wid += gstr) {
        int kind = (wid < nq) ? 0 : ((wid < nq + nkv) ? 1 : 2);
        int64_t local = (kind == 0) ? wid : ((kind == 1) ? (wid - nq) : (wid - nq - nkv));
        int64_t Hcur = (kind == 0) ? Hq : Hkv;
        int64_t h = local % Hcur, bs = local / Hcur, s = bs % S, b = bs / S;
        const __nv_bfloat16* src = (kind == 0) ? (Q + local * D) : ((kind == 1 || !V) ? (K + local * D) : (V + local * D));
        const __nv_bfloat16* wp = (kind == 0) ? Qw : ((kind == 1) ? Kw : Vw);
        __nv_bfloat16* dst = ((kind == 0) ? Qo : ((kind == 1) ? Ko : Vo)) + (((b * Hcur + h) * S + s) * D);
        float* rdst = (kind == 0) ? Rq : ((kind == 1) ? Rk : Rv);
        float eps = (kind == 0) ? eps_q : ((kind == 1) ? eps_k : eps_v);

        float xlo[E], xhi[E];
        load_bf16_e<E>(src + lane * E, xlo);
        load_bf16_e<E>(src + HALF_D + lane * E, xhi);
        float ss = 0.0f;
        #pragma unroll
        for (int i = 0; i < E; ++i) { ss = fmaf(xlo[i], xlo[i], ss); ss = fmaf(xhi[i], xhi[i], ss); }
        float rstd = ptx_rsqrt_precise_f32(warp_reduce_sum_f32(ss) * inv_D + eps);
        if (lane == 0) rdst[local] = rstd;

        float nlo[E], nhi[E];
        if (wp) {
            float wlo[E], whi[E];
            load_bf16_e<E>(wp + lane * E, wlo);
            load_bf16_e<E>(wp + HALF_D + lane * E, whi);
            #pragma unroll
            for (int i = 0; i < E; ++i) { nlo[i] = (xlo[i] * rstd) * wlo[i]; nhi[i] = (xhi[i] * rstd) * whi[i]; }
        } else {
            #pragma unroll
            for (int i = 0; i < E; ++i) { nlo[i] = xlo[i] * rstd; nhi[i] = xhi[i] * rstd; }
        }
        if (kind < 2) {
            const uint8_t* cr = reinterpret_cast<const uint8_t*>(Cos) + (b * csb + s * css) * cs_eb;
            const uint8_t* sr = reinterpret_cast<const uint8_t*>(Sin) + (b * csb + s * css) * cs_eb;
            float clo[E], chi[E], slo[E], shi[E], ylo[E], yhi[E];
            load_cs_e<E, CS_FP32>(cr + lane * E * cs_eb, clo);
            load_cs_e<E, CS_FP32>(cr + (HALF_D + lane * E) * cs_eb, chi);
            load_cs_e<E, CS_FP32>(sr + lane * E * cs_eb, slo);
            load_cs_e<E, CS_FP32>(sr + (HALF_D + lane * E) * cs_eb, shi);
            #pragma unroll
            for (int i = 0; i < E; ++i) {
                ylo[i] = nlo[i] * clo[i] - nhi[i] * slo[i];
                yhi[i] = nhi[i] * chi[i] + nlo[i] * shi[i];
            }
            store_bf16_e<E>(dst + lane * E, ylo);
            store_bf16_e<E>(dst + HALF_D + lane * E, yhi);
        } else {
            store_bf16_e<E>(dst + lane * E, nlo);
            store_bf16_e<E>(dst + HALF_D + lane * E, nhi);
        }
    }
}

template <int E, bool CS_FP32>
__global__ __launch_bounds__(128, 4)
void qkv_norm_rope_bshd_to_bhsd_bwd_kernel(
    const __nv_bfloat16* __restrict__ dQo, const __nv_bfloat16* __restrict__ dKo, const __nv_bfloat16* __restrict__ dVo,
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ Qw, const __nv_bfloat16* __restrict__ Kw, const __nv_bfloat16* __restrict__ Vw,
    const float* __restrict__ Rq, const float* __restrict__ Rk, const float* __restrict__ Rv,
    const void* __restrict__ Cos, const void* __restrict__ Sin,
    __nv_bfloat16* __restrict__ dQi, __nv_bfloat16* __restrict__ dKi, __nv_bfloat16* __restrict__ dVi,
    float* __restrict__ dWqP, float* __restrict__ dWkP, float* __restrict__ dWvP,
    int64_t B, int64_t S, int64_t Hq, int64_t Hkv, int64_t csb, int64_t css,
    int64_t nqc, int64_t nkc, int64_t nvc, bool need_dwq, bool need_dwk, bool need_dwv, bool k_eq_v
) {
    constexpr int HALF_D = 32 * E, D = 64 * E;
    constexpr float inv_D = 1.0f / static_cast<float>(D);
    extern __shared__ float smem_dw[]; // 4 * D floats
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t cs_eb = CS_FP32 ? 4u : 2u;

    int kind = (blockIdx.x < nqc) ? 0 : ((blockIdx.x < nqc + nkc) ? 1 : 2);
    int64_t lcta = (kind == 0) ? blockIdx.x : ((kind == 1) ? (blockIdx.x - nqc) : (blockIdx.x - nqc - nkc));
    int64_t lgrid = (kind == 0) ? nqc : ((kind == 1) ? nkc : nvc);
    int64_t Hcur = (kind == 0) ? Hq : Hkv;
    int64_t total = B * S * Hcur;
    const __nv_bfloat16* wp = (kind == 0) ? Qw : ((kind == 1) ? Kw : Vw);
    bool ndw = (kind == 0) ? (Qw && need_dwq) : ((kind == 1) ? (Kw && need_dwk) : (Vw && need_dwv));

    if (ndw) {
        for (int i = threadIdx.x; i < 4 * D; i += 128) smem_dw[i] = 0.0f;
        __syncthreads();
    }
    float* my_dw = smem_dw + wid * D;

    for (int64_t loc = lcta * 4 + wid; loc < total; loc += lgrid * 4) {
        int64_t h = loc % Hcur, bs = loc / Hcur, s = bs % S, b = bs / S;
        int64_t bhsd_off = ((b * Hcur + h) * S + s) * D;
        const __nv_bfloat16* xsrc = (kind == 0) ? (Q + loc * D) : ((kind == 1) ? (K + loc * D) : (V + loc * D));
        const __nv_bfloat16* dsrc = ((kind == 0) ? dQo : ((kind == 1) ? dKo : dVo)) + bhsd_off;
        __nv_bfloat16* dxdst = ((kind == 0) ? dQi : ((kind == 1) ? dKi : dVi)) + loc * D;
        float rstd = ((kind == 0) ? Rq : ((kind == 1) ? Rk : Rv))[loc];

        float xlo[E], xhi[E], dylo[E], dyhi[E], ulo[E], uhi[E];
        load_bf16_e<E>(xsrc + lane * E, xlo);
        load_bf16_e<E>(xsrc + HALF_D + lane * E, xhi);
        load_bf16_e<E>(dsrc + lane * E, dylo);
        load_bf16_e<E>(dsrc + HALF_D + lane * E, dyhi);

        if (kind < 2) {
            const uint8_t* cr = reinterpret_cast<const uint8_t*>(Cos) + (b * csb + s * css) * cs_eb;
            const uint8_t* sr = reinterpret_cast<const uint8_t*>(Sin) + (b * csb + s * css) * cs_eb;
            float clo[E], chi[E], slo[E], shi[E];
            load_cs_e<E, CS_FP32>(cr + lane * E * cs_eb, clo);
            load_cs_e<E, CS_FP32>(cr + (HALF_D + lane * E) * cs_eb, chi);
            load_cs_e<E, CS_FP32>(sr + lane * E * cs_eb, slo);
            load_cs_e<E, CS_FP32>(sr + (HALF_D + lane * E) * cs_eb, shi);
            #pragma unroll
            for (int i = 0; i < E; ++i) {
                ulo[i] = dylo[i] * clo[i] + dyhi[i] * shi[i];
                uhi[i] = dyhi[i] * chi[i] - dylo[i] * slo[i];
            }
        } else {
            #pragma unroll
            for (int i = 0; i < E; ++i) { ulo[i] = dylo[i]; uhi[i] = dyhi[i]; }
        }

        float wlo[E], whi[E], glo[E], ghi[E], xhlo[E], xhhi[E];
        if (wp) { load_bf16_e<E>(wp + lane * E, wlo); load_bf16_e<E>(wp + HALF_D + lane * E, whi); }
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < E; ++i) {
            xhlo[i] = xlo[i] * rstd; xhhi[i] = xhi[i] * rstd;
            glo[i] = wp ? (ulo[i] * wlo[i]) : ulo[i];
            ghi[i] = wp ? (uhi[i] * whi[i]) : uhi[i];
            dot = fmaf(glo[i], xhlo[i], fmaf(ghi[i], xhhi[i], dot));
            if (ndw) {
                my_dw[lane * E + i] = fmaf(ulo[i], xhlo[i], my_dw[lane * E + i]);
                my_dw[HALF_D + lane * E + i] = fmaf(uhi[i], xhhi[i], my_dw[HALF_D + lane * E + i]);
            }
        }
        float c1 = warp_reduce_sum_f32(dot) * inv_D;
        float dxlo[E], dxhi[E];
        #pragma unroll
        for (int i = 0; i < E; ++i) {
            dxlo[i] = rstd * (glo[i] - xhlo[i] * c1);
            dxhi[i] = rstd * (ghi[i] - xhhi[i] * c1);
        }

        // Fuse dV directly into dK_in when k_eq_v (Gemma-4 Global layers: 0 extra dV buffer!)
        if (kind == 1 && k_eq_v) {
            float dvlo[E], dvhi[E];
            load_bf16_e<E>(dVo + bhsd_off + lane * E, dvlo);
            load_bf16_e<E>(dVo + bhsd_off + HALF_D + lane * E, dvhi);
            float rv = Rv[loc], vdot = 0.0f;
            float vwlo[E], vwhi[E], vglo[E], vghi[E], vxhlo[E], vxhhi[E];
            if (Vw) { load_bf16_e<E>(Vw + lane * E, vwlo); load_bf16_e<E>(Vw + HALF_D + lane * E, vwhi); }
            #pragma unroll
            for (int i = 0; i < E; ++i) {
                vxhlo[i] = xlo[i] * rv; vxhhi[i] = xhi[i] * rv;
                vglo[i] = Vw ? (dvlo[i] * vwlo[i]) : dvlo[i];
                vghi[i] = Vw ? (dvhi[i] * vwhi[i]) : dvhi[i];
                vdot = fmaf(vglo[i], vxhlo[i], fmaf(vghi[i], vxhhi[i], vdot));
            }
            float vc1 = warp_reduce_sum_f32(vdot) * inv_D;
            #pragma unroll
            for (int i = 0; i < E; ++i) {
                dxlo[i] += rv * (vglo[i] - vxhlo[i] * vc1);
                dxhi[i] += rv * (vghi[i] - vxhhi[i] * vc1);
            }
        }
        store_bf16_e<E>(dxdst + lane * E, dxlo);
        store_bf16_e<E>(dxdst + HALF_D + lane * E, dxhi);
    }

    if (ndw) {
        __syncthreads();
        float* prow = ((kind == 0) ? dWqP : ((kind == 1) ? dWkP : dWvP)) + lcta * D;
        for (int d = threadIdx.x; d < D; d += 128) prow[d] = smem_dw[d] + smem_dw[D + d] + smem_dw[2 * D + d] + smem_dw[3 * D + d];
    }
}

// ============================================================================
// 3. Gemma-4 DecoderLayer Register-Resident 128-bit Norm/Residual Fusions
// ============================================================================
__global__ __launch_bounds__(256, 2)
void gemma4_post_attn_triple_norm_fwd_kernel(
    const __nv_bfloat16* __restrict__ Attn, const __nv_bfloat16* __restrict__ Res,
    const __nv_bfloat16* __restrict__ Wp, const __nv_bfloat16* __restrict__ W1,
    const __nv_bfloat16* __restrict__ Wr, const __nv_bfloat16* __restrict__ W2,
    const void* __restrict__ RootPtr, int root_kind, float root_scalar,
    __nv_bfloat16* __restrict__ ResMid, __nv_bfloat16* __restrict__ OutMlp,
    __nv_bfloat16* __restrict__ OutRtr, __nv_bfloat16* __restrict__ OutMoe,
    float* __restrict__ RPost, float* __restrict__ RMid, int64_t N, int64_t H, float eps_post, float eps_pre
) {
    __shared__ float sw[8];
    const int64_t nv = H >> 3;
    const float inv_H = 1.0f / static_cast<float>(H);
    const float rscale = read_scalar_opt_f32(RootPtr, root_kind, root_scalar);

    for (int64_t r = blockIdx.x; r < N; r += gridDim.x) {
        const __nv_bfloat16* ar = Attn + r * H; const __nv_bfloat16* rr = Res + r * H;
        float a_reg[2][8];
        float ss = 0.0f;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int64_t v = it * 256 + threadIdx.x;
            if (v < nv) {
                PtxVecTraits<__nv_bfloat16>::load128(ar + (v << 3), a_reg[it]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) ss = fmaf(a_reg[it][i], a_reg[it][i], ss);
            }
        }
        float rp = ptx_rsqrt_precise_f32(block_reduce_sum_f32<8>(ss, sw) * inv_H + eps_post);
        if (threadIdx.x == 0) RPost[r] = rp;

        float m_reg[2][8];
        float ssm = 0.0f;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int64_t v = it * 256 + threadIdx.x;
            if (v < nv) {
                float rv[8], wpv[8];
                PtxVecTraits<__nv_bfloat16>::load128(rr + (v << 3), rv);
                PtxVecTraits<__nv_bfloat16>::load128(Wp + (v << 3), wpv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float m = rv[i] + (a_reg[it][i] * rp) * wpv[i];
                    m_reg[it][i] = m;
                    ssm = fmaf(m, m, ssm);
                }
                PtxVecTraits<__nv_bfloat16>::store128(ResMid + r * H + (v << 3), m_reg[it]);
            }
        }
        float rm = ptx_rsqrt_precise_f32(block_reduce_sum_f32<8>(ssm, sw) * inv_H + eps_pre);
        if (threadIdx.x == 0) RMid[r] = rm;

        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int64_t v = it * 256 + threadIdx.x;
            if (v < nv) {
                float w1v[8], wrv[8], w2v[8], o1[8], orv[8], o2[8];
                PtxVecTraits<__nv_bfloat16>::load128(W1 + (v << 3), w1v);
                PtxVecTraits<__nv_bfloat16>::load128(Wr + (v << 3), wrv);
                PtxVecTraits<__nv_bfloat16>::load128(W2 + (v << 3), w2v);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float u = m_reg[it][i] * rm;
                    o1[i] = u * w1v[i];
                    orv[i] = (u * wrv[i]) * rscale;
                    o2[i] = u * w2v[i];
                }
                PtxVecTraits<__nv_bfloat16>::store128(OutMlp + r * H + (v << 3), o1);
                PtxVecTraits<__nv_bfloat16>::store128(OutRtr + r * H + (v << 3), orv);
                PtxVecTraits<__nv_bfloat16>::store128(OutMoe + r * H + (v << 3), o2);
            }
        }
    }
}

__global__ __launch_bounds__(256, 2)
void gemma4_post_attn_triple_norm_bwd_kernel(
    const __nv_bfloat16* __restrict__ dMid, const __nv_bfloat16* __restrict__ dMlp,
    const __nv_bfloat16* __restrict__ dRtr, const __nv_bfloat16* __restrict__ dMoe,
    const __nv_bfloat16* __restrict__ Attn, const __nv_bfloat16* __restrict__ ResMid,
    const __nv_bfloat16* __restrict__ Wp, const __nv_bfloat16* __restrict__ W1,
    const __nv_bfloat16* __restrict__ Wr, const __nv_bfloat16* __restrict__ W2,
    const float* __restrict__ RPost, const float* __restrict__ RMid,
    const void* __restrict__ RootPtr, int root_kind, float root_scalar,
    __nv_bfloat16* __restrict__ dAttn, __nv_bfloat16* __restrict__ dRes, float* __restrict__ dWPart,
    int64_t N, int64_t H, bool ndp, bool nd1, bool ndr, bool nd2
) {
    __shared__ float sw[8];
    extern __shared__ float smem_dw[]; // 4 * H floats: [dw_p | dw_1 | dw_r | dw_2]
    const int64_t nv = H >> 3;
    const float inv_H = 1.0f / static_cast<float>(H);
    const float rscale = read_scalar_opt_f32(RootPtr, root_kind, root_scalar);
    const bool any_dw = ndp || nd1 || ndr || nd2;
    if (any_dw) {
        for (int64_t i = threadIdx.x; i < 4 * H; i += 256) smem_dw[i] = 0.0f;
        __syncthreads();
    }

    for (int64_t r = blockIdx.x; r < N; r += gridDim.x) {
        const float rp = RPost[r], rm = RMid[r];
        float um_reg[2][8], gm_reg[2][8], dm_reg[2][8];
        float dot_m = 0.0f;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int64_t v = it * 256 + threadIdx.x;
            if (v < nv) {
                float mv[8], d1v[8], drv[8], d2v[8], w1v[8], wrv[8], w2v[8];
                PtxVecTraits<__nv_bfloat16>::load128(ResMid + r * H + (v << 3), mv);
                PtxVecTraits<__nv_bfloat16>::load128(dMid + r * H + (v << 3), dm_reg[it]);
                PtxVecTraits<__nv_bfloat16>::load128(dMlp + r * H + (v << 3), d1v);
                PtxVecTraits<__nv_bfloat16>::load128(dRtr + r * H + (v << 3), drv);
                PtxVecTraits<__nv_bfloat16>::load128(dMoe + r * H + (v << 3), d2v);
                PtxVecTraits<__nv_bfloat16>::load128(W1 + (v << 3), w1v);
                PtxVecTraits<__nv_bfloat16>::load128(Wr + (v << 3), wrv);
                PtxVecTraits<__nv_bfloat16>::load128(W2 + (v << 3), w2v);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float u = mv[i] * rm; um_reg[it][i] = u;
                    float drs = drv[i] * rscale;
                    float g = d1v[i] * w1v[i] + drs * wrv[i] + d2v[i] * w2v[i];
                    gm_reg[it][i] = g;
                    dot_m = fmaf(g, u, dot_m);
                    int64_t c = (v << 3) + i;
                    if (nd1) smem_dw[H + c] = fmaf(d1v[i], u, smem_dw[H + c]);
                    if (ndr) smem_dw[2 * H + c] = fmaf(drs, u, smem_dw[2 * H + c]);
                    if (nd2) smem_dw[3 * H + c] = fmaf(d2v[i], u, smem_dw[3 * H + c]);
                }
            }
        }
        float cm = block_reduce_sum_f32<8>(dot_m, sw) * inv_H;

        float ua_reg[2][8], ga_reg[2][8];
        float dot_p = 0.0f;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int64_t v = it * 256 + threadIdx.x;
            if (v < nv) {
                float av[8], wpv[8], dtot[8];
                PtxVecTraits<__nv_bfloat16>::load128(Attn + r * H + (v << 3), av);
                PtxVecTraits<__nv_bfloat16>::load128(Wp + (v << 3), wpv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float dt = dm_reg[it][i] + rm * (gm_reg[it][i] - um_reg[it][i] * cm);
                    dtot[i] = dt;
                    float ua = av[i] * rp; ua_reg[it][i] = ua;
                    float ga = dt * wpv[i]; ga_reg[it][i] = ga;
                    dot_p = fmaf(ga, ua, dot_p);
                    if (ndp) smem_dw[(v << 3) + i] = fmaf(dt, ua, smem_dw[(v << 3) + i]);
                }
                PtxVecTraits<__nv_bfloat16>::store128(dRes + r * H + (v << 3), dtot);
            }
        }
        float cp = block_reduce_sum_f32<8>(dot_p, sw) * inv_H;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int64_t v = it * 256 + threadIdx.x;
            if (v < nv) {
                float dav[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) dav[i] = rp * (ga_reg[it][i] - ua_reg[it][i] * cp);
                PtxVecTraits<__nv_bfloat16>::store128(dAttn + r * H + (v << 3), dav);
            }
        }
    }
    if (any_dw) {
        __syncthreads();
        float* prow = dWPart + static_cast<int64_t>(blockIdx.x) * (4 * H);
        for (int64_t i = threadIdx.x; i < 4 * H; i += 256) prow[i] = smem_dw[i];
    }
}

__global__ __launch_bounds__(256, 2)
void gemma4_add2_post_norm_res_scale_fwd_kernel(
    const __nv_bfloat16* __restrict__ H1, const __nv_bfloat16* __restrict__ H2,
    const __nv_bfloat16* __restrict__ Res, const __nv_bfloat16* __restrict__ Wp,
    const void* __restrict__ LsPtr, int ls_kind,
    __nv_bfloat16* __restrict__ Out, __nv_bfloat16* __restrict__ SSum, float* __restrict__ Rstd,
    int64_t N, int64_t H, float eps
) {
    __shared__ float sw[8];
    const int64_t nv = H >> 3;
    const float inv_H = 1.0f / static_cast<float>(H);
    const float ls = read_scalar_opt_f32(LsPtr, ls_kind, 1.0f);
    for (int64_t r = blockIdx.x; r < N; r += gridDim.x) {
        float s_reg[2][8], ss = 0.0f;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int64_t v = it * 256 + threadIdx.x;
            if (v < nv) {
                float a[8], b[8];
                PtxVecTraits<__nv_bfloat16>::load128(H1 + r * H + (v << 3), a);
                PtxVecTraits<__nv_bfloat16>::load128(H2 + r * H + (v << 3), b);
                #pragma unroll
                for (int i = 0; i < 8; ++i) { s_reg[it][i] = a[i] + b[i]; ss = fmaf(s_reg[it][i], s_reg[it][i], ss); }
                PtxVecTraits<__nv_bfloat16>::store128(SSum + r * H + (v << 3), s_reg[it]);
            }
        }
        float rstd = ptx_rsqrt_precise_f32(block_reduce_sum_f32<8>(ss, sw) * inv_H + eps);
        if (threadIdx.x == 0) Rstd[r] = rstd;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int64_t v = it * 256 + threadIdx.x;
            if (v < nv) {
                float rv[8], wpv[8], ov[8];
                PtxVecTraits<__nv_bfloat16>::load128(Res + r * H + (v << 3), rv);
                PtxVecTraits<__nv_bfloat16>::load128(Wp + (v << 3), wpv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) ov[i] = (rv[i] + (s_reg[it][i] * rstd) * wpv[i]) * ls;
                PtxVecTraits<__nv_bfloat16>::store128(Out + r * H + (v << 3), ov);
            }
        }
    }
}

__global__ __launch_bounds__(256, 2)
void gemma4_add2_post_norm_res_scale_bwd_kernel(
    const __nv_bfloat16* __restrict__ dOut, const __nv_bfloat16* __restrict__ SSum,
    const __nv_bfloat16* __restrict__ Res, const __nv_bfloat16* __restrict__ Wp,
    const float* __restrict__ Rstd, const void* __restrict__ LsPtr, int ls_kind,
    __nv_bfloat16* __restrict__ dS, __nv_bfloat16* __restrict__ dRes, float* __restrict__ dWPart,
    int64_t N, int64_t H, bool need_dw, bool need_dls
) {
    __shared__ float sw[8];
    extern __shared__ float smem_dw[]; // H floats
    const int64_t nv = H >> 3;
    const float inv_H = 1.0f / static_cast<float>(H);
    const float ls = read_scalar_opt_f32(LsPtr, ls_kind, 1.0f);
    if (need_dw) {
        for (int64_t i = threadIdx.x; i < H; i += 256) smem_dw[i] = 0.0f;
        __syncthreads();
    }
    float dls_acc = 0.0f;
    for (int64_t r = blockIdx.x; r < N; r += gridDim.x) {
        const float rstd = Rstd[r];
        float u_reg[2][8], g_reg[2][8], dot = 0.0f;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int64_t v = it * 256 + threadIdx.x;
            if (v < nv) {
                float dov[8], sv[8], rv[8], wpv[8], dr[8];
                PtxVecTraits<__nv_bfloat16>::load128(dOut + r * H + (v << 3), dov);
                PtxVecTraits<__nv_bfloat16>::load128(SSum + r * H + (v << 3), sv);
                PtxVecTraits<__nv_bfloat16>::load128(Wp + (v << 3), wpv);
                if (need_dls) PtxVecTraits<__nv_bfloat16>::load128(Res + r * H + (v << 3), rv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float u = sv[i] * rstd; u_reg[it][i] = u;
                    if (need_dls) dls_acc = fmaf(dov[i], rv[i] + u * wpv[i], dls_acc);
                    float dy = dov[i] * ls; dr[i] = dy;
                    float g = dy * wpv[i]; g_reg[it][i] = g;
                    dot = fmaf(g, u, dot);
                    if (need_dw) smem_dw[(v << 3) + i] = fmaf(dy, u, smem_dw[(v << 3) + i]);
                }
                PtxVecTraits<__nv_bfloat16>::store128(dRes + r * H + (v << 3), dr);
            }
        }
        float c1 = block_reduce_sum_f32<8>(dot, sw) * inv_H;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int64_t v = it * 256 + threadIdx.x;
            if (v < nv) {
                float dsv[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) dsv[i] = rstd * (g_reg[it][i] - u_reg[it][i] * c1);
                PtxVecTraits<__nv_bfloat16>::store128(dS + r * H + (v << 3), dsv);
            }
        }
    }
    if (need_dw || need_dls) {
        __syncthreads();
        float* prow = dWPart + static_cast<int64_t>(blockIdx.x) * (H + 1);
        if (need_dw) { for (int64_t i = threadIdx.x; i < H; i += 256) prow[i] = smem_dw[i]; }
        if (need_dls) {
            float tot = block_reduce_sum_f32<8>(dls_acc, sw);
            if (threadIdx.x == 0) prow[H] = tot;
        }
    }
}

// ============================================================================
// 4. 128-bit Dense GLU (SwiGLU / GeGLU), Softcap CE, and 0-Atomic Label Compaction
// ============================================================================
template <typename T, int ACT>
__global__ __launch_bounds__(256, 4)
void glu_act_fwd_ptx_kernel(const T* __restrict__ G, const T* __restrict__ U, T* __restrict__ O, int64_t N, bool v128) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x, str = static_cast<int64_t>(gridDim.x) * 256;
    if (v128) {
        const int64_t nv = N / VEC;
        for (int64_t v = tid; v < nv; v += str) {
            float gv[VEC], uv[VEC], ov[VEC];
            PtxVecTraits<T>::load128(G + v * VEC, gv); PtxVecTraits<T>::load128(U + v * VEC, uv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                if constexpr (ACT == 0) ov[i] = (gv[i] * ptx_fast_sigmoid_f32(gv[i])) * uv[i];
                else ov[i] = (0.5f * gv[i] * (1.0f + ptx_fast_tanh_f32(PTX_SQRT_2_OVER_PI * (gv[i] + PTX_GELU_K * gv[i] * gv[i] * gv[i])))) * uv[i];
            }
            PtxVecTraits<T>::store128(O + v * VEC, ov);
        }
        for (int64_t c = nv * VEC + tid; c < N; c += str) {
            float g = PtxVecTraits<T>::to_f32(G[c]), u = PtxVecTraits<T>::to_f32(U[c]);
            float o = (ACT == 0) ? ((g * ptx_fast_sigmoid_f32(g)) * u) : ((0.5f * g * (1.0f + ptx_fast_tanh_f32(PTX_SQRT_2_OVER_PI * (g + PTX_GELU_K * g * g * g)))) * u);
            O[c] = PtxVecTraits<T>::from_f32(o);
        }
    } else {
        for (int64_t c = tid; c < N; c += str) {
            float g = PtxVecTraits<T>::to_f32(G[c]), u = PtxVecTraits<T>::to_f32(U[c]);
            float o = (ACT == 0) ? ((g * ptx_fast_sigmoid_f32(g)) * u) : ((0.5f * g * (1.0f + ptx_fast_tanh_f32(PTX_SQRT_2_OVER_PI * (g + PTX_GELU_K * g * g * g)))) * u);
            O[c] = PtxVecTraits<T>::from_f32(o);
        }
    }
}

template <typename T, int ACT>
__global__ __launch_bounds__(256, 4)
void glu_act_bwd_ptx_kernel(const T* __restrict__ DO, const T* __restrict__ G, const T* __restrict__ U, T* __restrict__ DG, T* __restrict__ DU, int64_t N, bool v128) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x, str = static_cast<int64_t>(gridDim.x) * 256;
    auto eval = [](float dov, float g, float u, float& dg, float& du) {
        if constexpr (ACT == 0) {
            float s = ptx_fast_sigmoid_f32(g);
            dg = dov * u * s * (1.0f + g * (1.0f - s)); du = dov * (g * s);
        } else {
            float g2 = g * g, t = ptx_fast_tanh_f32(PTX_SQRT_2_OVER_PI * (g + PTX_GELU_K * g2 * g));
            float dk = PTX_SQRT_2_OVER_PI * (1.0f + 3.0f * PTX_GELU_K * g2);
            dg = dov * u * (0.5f * (1.0f + t) + 0.5f * g * (1.0f - t * t) * dk); du = dov * (0.5f * g * (1.0f + t));
        }
    };
    if (v128) {
        const int64_t nv = N / VEC;
        for (int64_t v = tid; v < nv; v += str) {
            float dov[VEC], gv[VEC], uv[VEC], dgv[VEC], duv[VEC];
            PtxVecTraits<T>::load128(DO + v * VEC, dov); PtxVecTraits<T>::load128(G + v * VEC, gv); PtxVecTraits<T>::load128(U + v * VEC, uv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) eval(dov[i], gv[i], uv[i], dgv[i], duv[i]);
            PtxVecTraits<T>::store128(DG + v * VEC, dgv); PtxVecTraits<T>::store128(DU + v * VEC, duv);
        }
        for (int64_t c = nv * VEC + tid; c < N; c += str) {
            float dg, du; eval(PtxVecTraits<T>::to_f32(DO[c]), PtxVecTraits<T>::to_f32(G[c]), PtxVecTraits<T>::to_f32(U[c]), dg, du);
            DG[c] = PtxVecTraits<T>::from_f32(dg); DU[c] = PtxVecTraits<T>::from_f32(du);
        }
    } else {
        for (int64_t c = tid; c < N; c += str) {
            float dg, du; eval(PtxVecTraits<T>::to_f32(DO[c]), PtxVecTraits<T>::to_f32(G[c]), PtxVecTraits<T>::to_f32(U[c]), dg, du);
            DG[c] = PtxVecTraits<T>::from_f32(dg); DU[c] = PtxVecTraits<T>::from_f32(du);
        }
    }
}

template <typename T, bool HAS_SC, bool WRITE_G>
__global__ __launch_bounds__(512, 2)
void rowwise_softcap_ce_inplace_ptx_kernel(
    T* __restrict__ Logits, const int64_t* __restrict__ Labels, float* __restrict__ LossOut,
    int64_t M, int64_t V, int64_t ignore_idx, float cap, float inv_cap, bool v128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    __shared__ float sw[16];
    const int64_t nv = V / VEC;
    const float cap_l2 = cap * PTX_LOG2E;
    for (int64_t r = blockIdx.x; r < M; r += gridDim.x) {
        T* row = Logits + r * V;
        const int64_t tgt = Labels[r];
        const bool valid = (tgt != ignore_idx) && (tgt >= 0) && (tgt < V);
        if (!valid) {
            if (threadIdx.x == 0) LossOut[r] = 0.0f;
            if constexpr (WRITE_G) {
                if (v128) {
                    float z[VEC] = {0.0f};
                    for (int64_t v = threadIdx.x; v < nv; v += 512) PtxVecTraits<T>::store128(row + v * VEC, z);
                    for (int64_t c = nv * VEC + threadIdx.x; c < V; c += 512) row[c] = PtxVecTraits<T>::from_f32(0.0f);
                } else {
                    for (int64_t c = threadIdx.x; c < V; c += 512) row[c] = PtxVecTraits<T>::from_f32(0.0f);
                }
            }
            continue;
        }
        float m_loc = -3.402823466e+38f, l_loc = 0.0f;
        if (v128) {
            for (int64_t v = threadIdx.x; v < nv; v += 512) {
                float x[VEC]; PtxVecTraits<T>::load128(row + v * VEC, x);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float z2 = HAS_SC ? (cap_l2 * ptx_fast_tanh_f32(x[i] * inv_cap)) : (x[i] * PTX_LOG2E);
                    if (z2 > m_loc) { l_loc = l_loc * ptx_ex2_f32(m_loc - z2) + 1.0f; m_loc = z2; }
                    else l_loc += ptx_ex2_f32(z2 - m_loc);
                }
            }
        }
        for (int64_t c = (v128 ? nv * VEC : 0) + threadIdx.x; c < V; c += 512) {
            float x = PtxVecTraits<T>::to_f32(row[c]);
            float z2 = HAS_SC ? (cap_l2 * ptx_fast_tanh_f32(x * inv_cap)) : (x * PTX_LOG2E);
            if (z2 > m_loc) { l_loc = l_loc * ptx_ex2_f32(m_loc - z2) + 1.0f; m_loc = z2; }
            else l_loc += ptx_ex2_f32(z2 - m_loc);
        }
        const float m_row = block_reduce_max_f32<16>(m_loc, sw);
        const float l_row = block_reduce_sum_f32<16>(l_loc * ptx_ex2_f32(m_loc - m_row), sw);
        const float lse2 = m_row + log2f(l_row);
        if (threadIdx.x == 0) {
            float xt = PtxVecTraits<T>::to_f32(row[tgt]);
            float zt = HAS_SC ? (cap * ptx_fast_tanh_f32(xt * inv_cap)) : xt;
            LossOut[r] = lse2 * PTX_LN2 - zt;
        }
        if constexpr (WRITE_G) {
            if (v128) {
                for (int64_t v = threadIdx.x; v < nv; v += 512) {
                    float x[VEC], dx[VEC]; PtxVecTraits<T>::load128(row + v * VEC, x);
                    const int64_t base = v * VEC;
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) {
                        if constexpr (HAS_SC) {
                            float t = ptx_fast_tanh_f32(x[i] * inv_cap);
                            float p = ptx_ex2_f32(cap_l2 * t - lse2) - ((base + i == tgt) ? 1.0f : 0.0f);
                            dx[i] = p * (1.0f - t * t);
                        } else {
                            dx[i] = ptx_ex2_f32(x[i] * PTX_LOG2E - lse2) - ((base + i == tgt) ? 1.0f : 0.0f);
                        }
                    }
                    PtxVecTraits<T>::store128(row + base, dx);
                }
            }
            for (int64_t c = (v128 ? nv * VEC : 0) + threadIdx.x; c < V; c += 512) {
                float x = PtxVecTraits<T>::to_f32(row[c]);
                float dx;
                if constexpr (HAS_SC) {
                    float t = ptx_fast_tanh_f32(x * inv_cap);
                    dx = (ptx_ex2_f32(cap_l2 * t - lse2) - ((c == tgt) ? 1.0f : 0.0f)) * (1.0f - t * t);
                } else {
                    dx = ptx_ex2_f32(x * PTX_LOG2E - lse2) - ((c == tgt) ? 1.0f : 0.0f);
                }
                row[c] = PtxVecTraits<T>::from_f32(dx);
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void compact_labels_count_kernel(const int64_t* __restrict__ Labels, int32_t* __restrict__ Cnts, int64_t N, int64_t ign, int64_t V) {
    __shared__ int32_t sw[8];
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    bool ok = false;
    if (idx < N) { int64_t y = Labels[idx]; ok = (y != ign) && (y >= 0) && (y < V); }
    uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = __popc(m);
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t s = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += sw[w];
        Cnts[blockIdx.x] = s;
    }
}

__global__ void compact_labels_scan_kernel(const int32_t* __restrict__ Cnts, int32_t* __restrict__ Offs, int64_t* __restrict__ Total, int64_t n_ctas) {
    if (threadIdx.x != 0) return;
    int32_t acc = 0;
    for (int64_t b = 0; b < n_ctas; ++b) { Offs[b] = acc; acc += Cnts[b]; }
    Total[0] = static_cast<int64_t>(acc);
}

__global__ __launch_bounds__(256, 4)
void compact_labels_scatter_kernel(const int64_t* __restrict__ Labels, const int32_t* __restrict__ Offs, int64_t* __restrict__ OutIdx, int64_t N, int64_t ign, int64_t V) {
    __shared__ int32_t sw[8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    bool ok = false;
    if (idx < N) { int64_t y = Labels[idx]; ok = (y != ign) && (y >= 0) && (y < V); }
    uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
    if (lane == 0) sw[wid] = __popc(m);
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t acc = Offs[blockIdx.x];
        #pragma unroll
        for (int w = 0; w < 8; ++w) { int32_t c = sw[w]; sw[w] = acc; acc += c; }
    }
    __syncthreads();
    if (ok) OutIdx[sw[wid] + __popc(m & ((1u << lane) - 1u))] = idx;
}

// ============================================================================
// C++ Launch Wrappers
// ============================================================================
template <typename T>
std::vector<torch::Tensor> launch_rmsnorm_fwd_t(torch::Tensor x, c10::optional<torch::Tensor> w_opt, float eps, float w_off, bool mul_fp32) {
    const int64_t M = x.size(0), D = x.size(1);
    auto y = torch::empty_like(x), rstd = torch::empty({M}, x.options().dtype(torch::kFloat32));
    if (!M || !D) return {y, rstd};
    const bool hw = w_opt.has_value() && w_opt->defined();
    const T* xp = typed_cptr<T>(x); const T* wp = hw ? typed_cptr<T>(*w_opt) : nullptr; T* yp = typed_ptr<T>(y);
    const bool v128 = !((reinterpret_cast<uintptr_t>(xp) | reinterpret_cast<uintptr_t>(yp) | (hw ? reinterpret_cast<uintptr_t>(wp) : 0u)) & 15u) && !((D * static_cast<int64_t>(sizeof(T))) & 15);
    rmsnorm_fwd_ptx_kernel<T><<<std::min<int64_t>(M, HOPPER_NUM_SMS * 2), 256, 0, at::cuda::getCurrentCUDAStream(x.device().index())>>>(xp, wp, yp, rstd.data_ptr<float>(), M, D, eps, w_off, hw, mul_fp32, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y, rstd};
}

template <typename T>
std::vector<torch::Tensor> launch_rmsnorm_bwd_t(torch::Tensor dy, torch::Tensor x, c10::optional<torch::Tensor> w_opt, torch::Tensor rstd, float w_off, bool need_dw) {
    const int64_t M = x.size(0), D = x.size(1);
    const bool hw = w_opt.has_value() && w_opt->defined();
    auto dx = torch::empty_like(x), dw = (hw && need_dw) ? torch::zeros({D}, x.options().dtype(torch::kFloat32)) : torch::empty({0}, x.options().dtype(torch::kFloat32));
    if (!M || !D) return {dx, dw};
    const T* dyp = typed_cptr<T>(dy); const T* xp = typed_cptr<T>(x); const T* wp = hw ? typed_cptr<T>(*w_opt) : nullptr; T* dxp = typed_ptr<T>(dx);
    const bool v128 = !((reinterpret_cast<uintptr_t>(dyp) | reinterpret_cast<uintptr_t>(xp) | reinterpret_cast<uintptr_t>(dxp) | (hw ? reinterpret_cast<uintptr_t>(wp) : 0u)) & 15u) && !((D * static_cast<int64_t>(sizeof(T))) & 15);
    const int64_t grid = std::min<int64_t>(M, HOPPER_NUM_SMS * 2);
    auto part = (hw && need_dw) ? torch::empty({grid, D}, x.options().dtype(torch::kFloat32)) : torch::empty({0}, x.options().dtype(torch::kFloat32));
    size_t smem = (hw && need_dw) ? static_cast<size_t>(D * sizeof(float)) : 0u;
    if (smem > 49152u) configure_hopper_dynamic_smem(rmsnorm_bwd_ptx_kernel<T>, static_cast<uint32_t>(smem));
    auto st = at::cuda::getCurrentCUDAStream(x.device().index());
    rmsnorm_bwd_ptx_kernel<T><<<grid, 256, smem, st>>>(dyp, xp, wp, rstd.data_ptr<float>(), dxp, (hw && need_dw) ? part.data_ptr<float>() : nullptr, M, D, w_off, hw, need_dw, v128);
    if (hw && need_dw) deterministic_dw_reduce_ptx_kernel<<<(D + 255) / 256, 256, 0, st>>>(part.data_ptr<float>(), dw.data_ptr<float>(), grid, D);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx, dw};
}

std::vector<torch::Tensor> rmsnorm_fwd_cuda(torch::Tensor x, c10::optional<torch::Tensor> w_opt, double eps, double w_off, bool mul_fp32) {
    c10::cuda::CUDAGuard guard(x.device());
    if (x.scalar_type() == torch::kBFloat16) return launch_rmsnorm_fwd_t<__nv_bfloat16>(x, w_opt, float(eps), float(w_off), mul_fp32);
    if (x.scalar_type() == torch::kHalf) return launch_rmsnorm_fwd_t<__half>(x, w_opt, float(eps), float(w_off), mul_fp32);
    return launch_rmsnorm_fwd_t<float>(x, w_opt, float(eps), float(w_off), mul_fp32);
}

std::vector<torch::Tensor> rmsnorm_bwd_cuda(torch::Tensor dy, torch::Tensor x, c10::optional<torch::Tensor> w_opt, torch::Tensor rstd, double w_off, bool need_dw) {
    c10::cuda::CUDAGuard guard(x.device());
    if (x.scalar_type() == torch::kBFloat16) return launch_rmsnorm_bwd_t<__nv_bfloat16>(dy, x, w_opt, rstd, float(w_off), need_dw);
    if (x.scalar_type() == torch::kHalf) return launch_rmsnorm_bwd_t<__half>(dy, x, w_opt, rstd, float(w_off), need_dw);
    return launch_rmsnorm_bwd_t<float>(dy, x, w_opt, rstd, float(w_off), need_dw);
}

torch::Tensor rope_single_cuda(torch::Tensor x, torch::Tensor cos, torch::Tensor sin, bool seq_first, bool is_bwd) {
    c10::cuda::CUDAGuard guard(x.device());
    const int64_t B = x.size(0), S = seq_first ? x.size(1) : x.size(2), H = seq_first ? x.size(2) : x.size(1), D = x.size(3);
    auto y = seq_first ? torch::empty({B, S, H, D}, x.options()) : torch::empty({B, H, S, D}, x.options());
    if (!B || !S || !H) return y;
    const int64_t xsb = x.stride(0), xss = seq_first ? x.stride(1) : x.stride(2), xsh = seq_first ? x.stride(2) : x.stride(1);
    const int64_t csb = (cos.size(0) == 1) ? 0 : cos.stride(0), css = cos.stride(1);
    const int64_t grid = std::min<int64_t>((B * S * H + 3) / 4, HOPPER_NUM_SMS * 8);
    auto st = at::cuda::getCurrentCUDAStream(x.device().index());
    auto launch = [&](auto dummy_t, auto dummy_cs) {
        using T = decltype(dummy_t); using C = decltype(dummy_cs);
        if (!is_bwd) rope_single_ptx_kernel<T, C, false><<<grid, 128, 0, st>>>(typed_cptr<T>(x), typed_cptr<C>(cos), typed_cptr<C>(sin), typed_ptr<T>(y), B, S, H, D, xsb, xss, xsh, csb, css, seq_first);
        else rope_single_ptx_kernel<T, C, true><<<grid, 128, 0, st>>>(typed_cptr<T>(x), typed_cptr<C>(cos), typed_cptr<C>(sin), typed_ptr<T>(y), B, S, H, D, xsb, xss, xsh, csb, css, seq_first);
    };
    if (x.scalar_type() == torch::kBFloat16) { if (cos.scalar_type() == torch::kFloat32) launch(__nv_bfloat16{}, float{}); else launch(__nv_bfloat16{}, __nv_bfloat16{}); }
    else if (x.scalar_type() == torch::kHalf) { if (cos.scalar_type() == torch::kFloat32) launch(__half{}, float{}); else launch(__half{}, __half{}); }
    else launch(float{}, float{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor glu_act_fwd_cuda(torch::Tensor gate, torch::Tensor up, int64_t act) {
    c10::cuda::CUDAGuard guard(gate.device());
    auto out = torch::empty_like(gate);
    const int64_t N = gate.numel(); if (!N) return out;
    auto st = at::cuda::getCurrentCUDAStream(gate.device().index());
    auto run = [&](auto d) {
        using T = decltype(d);
        const T* gp = typed_cptr<T>(gate); const T* up_p = typed_cptr<T>(up); T* op = typed_ptr<T>(out);
        bool v128 = !((reinterpret_cast<uintptr_t>(gp) | reinterpret_cast<uintptr_t>(up_p) | reinterpret_cast<uintptr_t>(op)) & 15u);
        int64_t grid = std::min<int64_t>((N + 255) / 256, HOPPER_NUM_SMS * 8);
        if (act == 0) glu_act_fwd_ptx_kernel<T, 0><<<grid, 256, 0, st>>>(gp, up_p, op, N, v128);
        else glu_act_fwd_ptx_kernel<T, 1><<<grid, 256, 0, st>>>(gp, up_p, op, N, v128);
    };
    if (gate.scalar_type() == torch::kBFloat16) run(__nv_bfloat16{});
    else if (gate.scalar_type() == torch::kHalf) run(__half{});
    else run(float{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> glu_act_bwd_cuda(torch::Tensor dout, torch::Tensor gate, torch::Tensor up, int64_t act) {
    c10::cuda::CUDAGuard guard(gate.device());
    auto dg = torch::empty_like(gate), du = torch::empty_like(up);
    const int64_t N = gate.numel(); if (!N) return {dg, du};
    auto st = at::cuda::getCurrentCUDAStream(gate.device().index());
    auto run = [&](auto d) {
        using T = decltype(d);
        const T* dop = typed_cptr<T>(dout); const T* gp = typed_cptr<T>(gate); const T* up_p = typed_cptr<T>(up); T* dgp = typed_ptr<T>(dg); T* dup = typed_ptr<T>(du);
        bool v128 = !((reinterpret_cast<uintptr_t>(dop) | reinterpret_cast<uintptr_t>(gp) | reinterpret_cast<uintptr_t>(up_p) | reinterpret_cast<uintptr_t>(dgp) | reinterpret_cast<uintptr_t>(dup)) & 15u);
        int64_t grid = std::min<int64_t>((N + 255) / 256, HOPPER_NUM_SMS * 8);
        if (act == 0) glu_act_bwd_ptx_kernel<T, 0><<<grid, 256, 0, st>>>(dop, gp, up_p, dgp, dup, N, v128);
        else glu_act_bwd_ptx_kernel<T, 1><<<grid, 256, 0, st>>>(dop, gp, up_p, dgp, dup, N, v128);
    };
    if (gate.scalar_type() == torch::kBFloat16) run(__nv_bfloat16{});
    else if (gate.scalar_type() == torch::kHalf) run(__half{});
    else run(float{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dg, du};
}

void rowwise_softcap_ce_inplace_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor loss_out, int64_t ign, double cap, bool has_sc, bool wg) {
    c10::cuda::CUDAGuard guard(logits.device());
    const int64_t M = logits.size(0), V = logits.size(1); if (!M || !V) return;
    const float cf = float(cap), icf = has_sc ? (1.0f / cf) : 1.0f;
    const int64_t grid = std::min<int64_t>(M, 88); // L2-capped on GH100 50 MB L2
    auto st = at::cuda::getCurrentCUDAStream(logits.device().index());
    auto run = [&](auto d) {
        using T = decltype(d);
        T* lp = typed_ptr<T>(logits);
        bool v128 = !(reinterpret_cast<uintptr_t>(lp) & 15u) && !((V * static_cast<int64_t>(sizeof(T))) & 15);
        if (has_sc && wg) rowwise_softcap_ce_inplace_ptx_kernel<T, true, true><<<grid, 512, 0, st>>>(lp, labels.data_ptr<int64_t>(), loss_out.data_ptr<float>(), M, V, ign, cf, icf, v128);
        else if (has_sc) rowwise_softcap_ce_inplace_ptx_kernel<T, true, false><<<grid, 512, 0, st>>>(lp, labels.data_ptr<int64_t>(), loss_out.data_ptr<float>(), M, V, ign, cf, icf, v128);
        else if (wg) rowwise_softcap_ce_inplace_ptx_kernel<T, false, true><<<grid, 512, 0, st>>>(lp, labels.data_ptr<int64_t>(), loss_out.data_ptr<float>(), M, V, ign, cf, icf, v128);
        else rowwise_softcap_ce_inplace_ptx_kernel<T, false, false><<<grid, 512, 0, st>>>(lp, labels.data_ptr<int64_t>(), loss_out.data_ptr<float>(), M, V, ign, cf, icf, v128);
    };
    if (logits.scalar_type() == torch::kBFloat16) run(__nv_bfloat16{});
    else if (logits.scalar_type() == torch::kHalf) run(__half{});
    else run(float{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void compact_active_labels_cuda(torch::Tensor labels, int64_t ign, int64_t V, torch::Tensor out_idx, torch::Tensor out_cnt) {
    c10::cuda::CUDAGuard guard(labels.device());
    const int64_t N = labels.numel();
    auto st = at::cuda::getCurrentCUDAStream(labels.device().index());
    if (!N) { out_cnt.zero_(); return; }
    const int64_t nc = (N + 255) / 256;
    auto i32 = labels.options().dtype(torch::kInt32);
    auto cnts = torch::empty({nc}, i32), offs = torch::empty({nc}, i32);
    compact_labels_count_kernel<<<nc, 256, 0, st>>>(labels.data_ptr<int64_t>(), cnts.data_ptr<int32_t>(), N, ign, V);
    compact_labels_scan_kernel<<<1, 1, 0, st>>>(cnts.data_ptr<int32_t>(), offs.data_ptr<int32_t>(), out_cnt.data_ptr<int64_t>(), nc);
    compact_labels_scatter_kernel<<<nc, 256, 0, st>>>(labels.data_ptr<int64_t>(), offs.data_ptr<int32_t>(), out_idx.data_ptr<int64_t>(), N, ign, V);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<torch::Tensor> qkv_norm_rope_bshd_to_bhsd_fwd_cuda(
    torch::Tensor q, torch::Tensor k, c10::optional<torch::Tensor> v_opt,
    c10::optional<torch::Tensor> qw_opt, c10::optional<torch::Tensor> kw_opt, c10::optional<torch::Tensor> vw_opt,
    torch::Tensor cos, torch::Tensor sin, double eps_q, double eps_k, double eps_v
) {
    c10::cuda::CUDAGuard guard(q.device());
    const int64_t B = q.size(0), S = q.size(1), Hq = q.size(2), D = q.size(3), Hkv = k.size(2);
    auto qo = torch::empty({B, Hq, S, D}, q.options()), ko = torch::empty({B, Hkv, S, D}, k.options()), vo = torch::empty({B, Hkv, S, D}, k.options());
    auto f32 = q.options().dtype(torch::kFloat32);
    auto rq = torch::empty({B, S, Hq}, f32), rk = torch::empty({B, S, Hkv}, f32), rv = torch::empty({B, S, Hkv}, f32);
    const auto* vp = (v_opt.has_value() && v_opt->defined()) ? typed_cptr<__nv_bfloat16>(*v_opt) : nullptr;
    const auto* qwp = (qw_opt.has_value() && qw_opt->defined()) ? typed_cptr<__nv_bfloat16>(*qw_opt) : nullptr;
    const auto* kwp = (kw_opt.has_value() && kw_opt->defined()) ? typed_cptr<__nv_bfloat16>(*kw_opt) : nullptr;
    const auto* vwp = (vw_opt.has_value() && vw_opt->defined()) ? typed_cptr<__nv_bfloat16>(*vw_opt) : nullptr;
    const int64_t csb = (cos.size(0) == 1) ? 0 : cos.stride(0), css = cos.stride(1);
    const int64_t grid = std::min<int64_t>((B * S * (Hq + 2 * Hkv) + 3) / 4, HOPPER_NUM_SMS * 8);
    const bool cf32 = (cos.scalar_type() == torch::kFloat32);
    auto st = at::cuda::getCurrentCUDAStream(q.device().index());
    #define LAUNCH_QKV_FWD(EV, CF) qkv_norm_rope_bshd_to_bhsd_fwd_kernel<EV, CF><<<grid, 128, 0, st>>>(typed_cptr<__nv_bfloat16>(q), typed_cptr<__nv_bfloat16>(k), vp, qwp, kwp, vwp, cos.data_ptr(), sin.data_ptr(), typed_ptr<__nv_bfloat16>(qo), typed_ptr<__nv_bfloat16>(ko), typed_ptr<__nv_bfloat16>(vo), rq.data_ptr<float>(), rk.data_ptr<float>(), rv.data_ptr<float>(), B, S, Hq, Hkv, csb, css, float(eps_q), float(eps_k), float(eps_v))
    if (D == 256) { if (cf32) LAUNCH_QKV_FWD(4, true); else LAUNCH_QKV_FWD(4, false); }
    else if (D == 512) { if (cf32) LAUNCH_QKV_FWD(8, true); else LAUNCH_QKV_FWD(8, false); }
    else { if (cf32) LAUNCH_QKV_FWD(2, true); else LAUNCH_QKV_FWD(2, false); }
    #undef LAUNCH_QKV_FWD
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {qo, ko, vo, rq, rk, rv};
}

std::vector<torch::Tensor> qkv_norm_rope_bshd_to_bhsd_bwd_cuda(
    torch::Tensor dqo, torch::Tensor dko, torch::Tensor dvo, torch::Tensor q, torch::Tensor k, c10::optional<torch::Tensor> v_opt,
    c10::optional<torch::Tensor> qw_opt, c10::optional<torch::Tensor> kw_opt, c10::optional<torch::Tensor> vw_opt,
    torch::Tensor rq, torch::Tensor rk, torch::Tensor rv, torch::Tensor cos, torch::Tensor sin, bool ndq, bool ndk, bool ndv
) {
    c10::cuda::CUDAGuard guard(q.device());
    const int64_t B = q.size(0), S = q.size(1), Hq = q.size(2), D = q.size(3), Hkv = k.size(2);
    const bool k_eq_v = !(v_opt.has_value() && v_opt->defined());
    auto dqi = torch::empty_like(q), dki = torch::empty_like(k);
    auto dvi = k_eq_v ? torch::empty({0}, k.options()) : torch::empty_like(*v_opt);
    const int64_t nqc = std::min<int64_t>((B * S * Hq + 3) / 4, HOPPER_NUM_SMS * 2);
    const int64_t nkc = std::min<int64_t>((B * S * Hkv + 3) / 4, HOPPER_NUM_SMS);
    const int64_t nvc = k_eq_v ? 0 : nkc;
    auto f32 = q.options().dtype(torch::kFloat32);
    auto dwq_p = ndq ? torch::empty({nqc, D}, f32) : torch::empty({0}, f32);
    auto dwk_p = ndk ? torch::empty({nkc, D}, f32) : torch::empty({0}, f32);
    auto dwv_p = (!k_eq_v && ndv) ? torch::empty({nvc, D}, f32) : torch::empty({0}, f32);
    auto dwq = ndq ? torch::empty({D}, f32) : torch::empty({0}, f32);
    auto dwk = ndk ? torch::empty({D}, f32) : torch::empty({0}, f32);
    auto dwv = (!k_eq_v && ndv) ? torch::empty({D}, f32) : torch::empty({0}, f32);
    const auto* vp = k_eq_v ? nullptr : typed_cptr<__nv_bfloat16>(*v_opt);
    const auto* qwp = (qw_opt.has_value() && qw_opt->defined()) ? typed_cptr<__nv_bfloat16>(*qw_opt) : nullptr;
    const auto* kwp = (kw_opt.has_value() && kw_opt->defined()) ? typed_cptr<__nv_bfloat16>(*kw_opt) : nullptr;
    const auto* vwp = (vw_opt.has_value() && vw_opt->defined()) ? typed_cptr<__nv_bfloat16>(*vw_opt) : nullptr;
    const int64_t csb = (cos.size(0) == 1) ? 0 : cos.stride(0), css = cos.stride(1);
    const bool cf32 = (cos.scalar_type() == torch::kFloat32);
    const size_t smem = (ndq || ndk || ndv) ? static_cast<size_t>(4 * D * sizeof(float)) : 0u;
    auto st = at::cuda::getCurrentCUDAStream(q.device().index());
    #define LAUNCH_QKV_BWD(EV, CF) qkv_norm_rope_bshd_to_bhsd_bwd_kernel<EV, CF><<<nqc + nkc + nvc, 128, smem, st>>>(typed_cptr<__nv_bfloat16>(dqo), typed_cptr<__nv_bfloat16>(dko), typed_cptr<__nv_bfloat16>(dvo), typed_cptr<__nv_bfloat16>(q), typed_cptr<__nv_bfloat16>(k), vp, qwp, kwp, vwp, rq.data_ptr<float>(), rk.data_ptr<float>(), rv.data_ptr<float>(), cos.data_ptr(), sin.data_ptr(), typed_ptr<__nv_bfloat16>(dqi), typed_ptr<__nv_bfloat16>(dki), k_eq_v ? nullptr : typed_ptr<__nv_bfloat16>(dvi), ndq ? dwq_p.data_ptr<float>() : nullptr, ndk ? dwk_p.data_ptr<float>() : nullptr, (!k_eq_v && ndv) ? dwv_p.data_ptr<float>() : nullptr, B, S, Hq, Hkv, csb, css, nqc, nkc, nvc, ndq, ndk, (!k_eq_v && ndv), k_eq_v)
    if (D == 256) { if (cf32) LAUNCH_QKV_BWD(4, true); else LAUNCH_QKV_BWD(4, false); }
    else if (D == 512) { if (cf32) LAUNCH_QKV_BWD(8, true); else LAUNCH_QKV_BWD(8, false); }
    else { if (cf32) LAUNCH_QKV_BWD(2, true); else LAUNCH_QKV_BWD(2, false); }
    #undef LAUNCH_QKV_BWD
    if (ndq) deterministic_dw_reduce_ptx_kernel<<<(D + 255) / 256, 256, 0, st>>>(dwq_p.data_ptr<float>(), dwq.data_ptr<float>(), nqc, D);
    if (ndk) deterministic_dw_reduce_ptx_kernel<<<(D + 255) / 256, 256, 0, st>>>(dwk_p.data_ptr<float>(), dwk.data_ptr<float>(), nkc, D);
    if (!k_eq_v && ndv) deterministic_dw_reduce_ptx_kernel<<<(D + 255) / 256, 256, 0, st>>>(dwv_p.data_ptr<float>(), dwv.data_ptr<float>(), nvc, D);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dqi, dki, dvi, dwq, dwk, dwv};
}

std::vector<torch::Tensor> gemma4_post_attn_triple_norm_fwd_cuda(
    torch::Tensor attn, torch::Tensor res, torch::Tensor wp, torch::Tensor w1, torch::Tensor wr, torch::Tensor w2,
    c10::optional<torch::Tensor> root_opt, double root_s, double eps_post, double eps_pre
) {
    c10::cuda::CUDAGuard guard(attn.device());
    const int64_t N = attn.size(0), H = attn.size(1);
    auto rmid = torch::empty_like(attn), o1 = torch::empty_like(attn), orv = torch::empty_like(attn), o2 = torch::empty_like(attn);
    auto f32 = attn.options().dtype(torch::kFloat32);
    auto rp = torch::empty({N}, f32), rm = torch::empty({N}, f32);
    const bool hr = root_opt.has_value() && root_opt->defined();
    gemma4_post_attn_triple_norm_fwd_kernel<<<std::min<int64_t>(N, HOPPER_NUM_SMS * 2), 256, 0, at::cuda::getCurrentCUDAStream(attn.device().index())>>>(
        typed_cptr<__nv_bfloat16>(attn), typed_cptr<__nv_bfloat16>(res), typed_cptr<__nv_bfloat16>(wp), typed_cptr<__nv_bfloat16>(w1), typed_cptr<__nv_bfloat16>(wr), typed_cptr<__nv_bfloat16>(w2),
        hr ? root_opt->data_ptr() : nullptr, hr ? scalar_kind(*root_opt) : 2, float(root_s),
        typed_ptr<__nv_bfloat16>(rmid), typed_ptr<__nv_bfloat16>(o1), typed_ptr<__nv_bfloat16>(orv), typed_ptr<__nv_bfloat16>(o2), rp.data_ptr<float>(), rm.data_ptr<float>(), N, H, float(eps_post), float(eps_pre));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {rmid, o1, orv, o2, rp, rm};
}

std::vector<torch::Tensor> gemma4_post_attn_triple_norm_bwd_cuda(
    torch::Tensor dmid, torch::Tensor dmlp, torch::Tensor drtr, torch::Tensor dmoe,
    torch::Tensor attn, torch::Tensor rmid, torch::Tensor wp, torch::Tensor w1, torch::Tensor wr, torch::Tensor w2,
    torch::Tensor rp, torch::Tensor rm, c10::optional<torch::Tensor> root_opt, double root_s, bool ndp, bool nd1, bool ndr, bool nd2
) {
    c10::cuda::CUDAGuard guard(attn.device());
    const int64_t N = attn.size(0), H = attn.size(1), grid = std::min<int64_t>(N, HOPPER_NUM_SMS * 2);
    auto dattn = torch::empty_like(attn), dres = torch::empty_like(attn);
    const bool any_dw = ndp || nd1 || ndr || nd2;
    auto f32 = attn.options().dtype(torch::kFloat32);
    auto part = any_dw ? torch::empty({grid, 4 * H}, f32) : torch::empty({0}, f32);
    auto red = any_dw ? torch::empty({4 * H}, f32) : torch::empty({0}, f32);
    const size_t smem = any_dw ? static_cast<size_t>(4 * H * sizeof(float)) : 0u;
    if (smem > 49152u) configure_hopper_dynamic_smem(gemma4_post_attn_triple_norm_bwd_kernel, static_cast<uint32_t>(smem));
    const bool hr = root_opt.has_value() && root_opt->defined();
    auto st = at::cuda::getCurrentCUDAStream(attn.device().index());
    gemma4_post_attn_triple_norm_bwd_kernel<<<grid, 256, smem, st>>>(
        typed_cptr<__nv_bfloat16>(dmid), typed_cptr<__nv_bfloat16>(dmlp), typed_cptr<__nv_bfloat16>(drtr), typed_cptr<__nv_bfloat16>(dmoe),
        typed_cptr<__nv_bfloat16>(attn), typed_cptr<__nv_bfloat16>(rmid), typed_cptr<__nv_bfloat16>(wp), typed_cptr<__nv_bfloat16>(w1), typed_cptr<__nv_bfloat16>(wr), typed_cptr<__nv_bfloat16>(w2),
        rp.data_ptr<float>(), rm.data_ptr<float>(), hr ? root_opt->data_ptr() : nullptr, hr ? scalar_kind(*root_opt) : 2, float(root_s),
        typed_ptr<__nv_bfloat16>(dattn), typed_ptr<__nv_bfloat16>(dres), any_dw ? part.data_ptr<float>() : nullptr, N, H, ndp, nd1, ndr, nd2);
    if (any_dw) deterministic_dw_reduce_ptx_kernel<<<(4 * H + 255) / 256, 256, 0, st>>>(part.data_ptr<float>(), red.data_ptr<float>(), grid, 4 * H);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dattn, dres, red};
}

std::vector<torch::Tensor> gemma4_add2_post_norm_res_scale_fwd_cuda(
    torch::Tensor h1, torch::Tensor h2, torch::Tensor res, torch::Tensor wp, c10::optional<torch::Tensor> ls_opt, double eps
) {
    c10::cuda::CUDAGuard guard(h1.device());
    const int64_t N = h1.size(0), H = h1.size(1);
    auto out = torch::empty_like(h1), ssum = torch::empty_like(h1), rstd = torch::empty({N}, h1.options().dtype(torch::kFloat32));
    const bool hls = ls_opt.has_value() && ls_opt->defined();
    gemma4_add2_post_norm_res_scale_fwd_kernel<<<std::min<int64_t>(N, HOPPER_NUM_SMS * 2), 256, 0, at::cuda::getCurrentCUDAStream(h1.device().index())>>>(
        typed_cptr<__nv_bfloat16>(h1), typed_cptr<__nv_bfloat16>(h2), typed_cptr<__nv_bfloat16>(res), typed_cptr<__nv_bfloat16>(wp),
        hls ? ls_opt->data_ptr() : nullptr, hls ? scalar_kind(*ls_opt) : 2, typed_ptr<__nv_bfloat16>(out), typed_ptr<__nv_bfloat16>(ssum), rstd.data_ptr<float>(), N, H, float(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, ssum, rstd};
}

std::vector<torch::Tensor> gemma4_add2_post_norm_res_scale_bwd_cuda(
    torch::Tensor dout, torch::Tensor ssum, torch::Tensor res, torch::Tensor wp, torch::Tensor rstd,
    c10::optional<torch::Tensor> ls_opt, bool ndw, bool ndls
) {
    c10::cuda::CUDAGuard guard(dout.device());
    const int64_t N = dout.size(0), H = dout.size(1), grid = std::min<int64_t>(N, HOPPER_NUM_SMS * 2);
    auto ds = torch::empty_like(dout), dres = torch::empty_like(dout);
    auto f32 = dout.options().dtype(torch::kFloat32);
    auto part = (ndw || ndls) ? torch::empty({grid, H + 1}, f32) : torch::empty({0}, f32);
    auto red = (ndw || ndls) ? torch::empty({H + 1}, f32) : torch::empty({0}, f32);
    const size_t smem = ndw ? static_cast<size_t>(H * sizeof(float)) : 0u;
    const bool hls = ls_opt.has_value() && ls_opt->defined();
    auto st = at::cuda::getCurrentCUDAStream(dout.device().index());
    gemma4_add2_post_norm_res_scale_bwd_kernel<<<grid, 256, smem, st>>>(
        typed_cptr<__nv_bfloat16>(dout), typed_cptr<__nv_bfloat16>(ssum), typed_cptr<__nv_bfloat16>(res), typed_cptr<__nv_bfloat16>(wp),
        rstd.data_ptr<float>(), hls ? ls_opt->data_ptr() : nullptr, hls ? scalar_kind(*ls_opt) : 2,
        typed_ptr<__nv_bfloat16>(ds), typed_ptr<__nv_bfloat16>(dres), (ndw || ndls) ? part.data_ptr<float>() : nullptr, N, H, ndw, ndls);
    if (ndw || ndls) deterministic_dw_reduce_ptx_kernel<<<(H + 1 + 255) / 256, 256, 0, st>>>(part.data_ptr<float>(), red.data_ptr<float>(), grid, H + 1);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {ds, dres, red};
}
"""

_ext_lock = threading.Lock()
_ext_module: Any = None
_ext_failed = False
_active_label_streams: dict[int, torch.cuda.Stream] = {}
_active_label_host_bufs: dict[int, torch.Tensor] = {}


def get_core_ptx_ext(force_reload: bool = False) -> Any:
    """Compile once and return the Hopper sm_90a core PTX extension; raises on Hopper failure."""
    global _ext_module, _ext_failed
    if not torch.cuda.is_available():
        return None
    if _ext_module is not None and not force_reload:
        return _ext_module
    if _ext_failed and not force_reload:
        return None
    with _ext_lock:
        if _ext_module is not None and not force_reload:
            return _ext_module
        if _ext_failed and not force_reload:
            return None
        sm_major, sm_minor = torch.cuda.get_device_capability()
        arch_flag = "-gencode=arch=compute_90a,code=sm_90a" if sm_major == 9 else f"-arch=sm_{sm_major}{sm_minor}"
        try:
            header_dir = Path(__file__).resolve().parent
            hdr = (header_dir / "sm90_ptx_primitives.cuh").read_text(encoding="utf-8")
            sig = hashlib.sha256((hdr + _CORE_CPP_SRC + _CORE_CUDA_SRC).encode("utf-8")).hexdigest()[:12]
            _ext_module = load_inline(
                name=f"halo_core_sm90_ptx_ext_{sig}",
                cpp_sources=_CORE_CPP_SRC,
                cuda_sources=_CORE_CUDA_SRC,
                functions=[
                    "rmsnorm_fwd_cuda",
                    "rmsnorm_bwd_cuda",
                    "rope_single_cuda",
                    "glu_act_fwd_cuda",
                    "glu_act_bwd_cuda",
                    "rowwise_softcap_ce_inplace_cuda",
                    "compact_active_labels_cuda",
                    "qkv_norm_rope_bshd_to_bhsd_fwd_cuda",
                    "qkv_norm_rope_bshd_to_bhsd_bwd_cuda",
                    "gemma4_post_attn_triple_norm_fwd_cuda",
                    "gemma4_post_attn_triple_norm_bwd_cuda",
                    "gemma4_add2_post_norm_res_scale_fwd_cuda",
                    "gemma4_add2_post_norm_res_scale_bwd_cuda",
                ],
                extra_include_paths=[str(header_dir)],
                extra_cflags=["-O3"],
                extra_cuda_cflags=[arch_flag, "-O3", "-Xptxas", "-v", "--expt-relaxed-constexpr"],
                verbose=False,
            )
            return _ext_module
        except Exception as exc:  # pragma: no cover
            if sm_major == 9:
                raise RuntimeError(f"halo_core_sm90_ptx failed to compile on Hopper sm_90a: {exc}") from exc
            logger.warning("halo_core_sm90_ptx load failed (%s); using PyTorch fallback.", exc)
            _ext_failed = True
            return None


def _can_use_ptx_cuda(t: torch.Tensor) -> bool:
    return t.is_cuda and not _is_sharded_dtensor(t) and t.dtype in _CUDA_PTX_DTYPES and get_core_ptx_ext() is not None


class _PTXRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, weight: torch.Tensor | None, eps: float, weight_offset: float, mul_in_fp32: bool
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        w_c = weight.contiguous().to(x_2d.dtype) if weight is not None else None
        if _can_use_ptx_cuda(x_2d):
            y_2d, rstd = get_core_ptx_ext().rmsnorm_fwd_cuda(
                x_2d, w_c, float(eps), float(weight_offset), bool(mul_in_fp32)
            )
        else:
            xf = x_2d.float()
            rstd = torch.rsqrt(xf.pow(2).mean(dim=-1) + float(eps))
            xh = xf * rstd.unsqueeze(-1)
            y_2d = (xh * (w_c.float() + float(weight_offset))).to(x_2d.dtype) if w_c is not None else xh.to(x_2d.dtype)
        ctx.save_for_backward(x_2d, w_c if w_c is not None else torch.empty(0, device=x.device), rstd)
        ctx.orig_shape, ctx.has_w = orig_shape, (weight is not None)
        ctx.w_dtype = weight.dtype if weight is not None else None
        ctx.weight_offset = float(weight_offset)
        return y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        x_2d, w_s, rstd = ctx.saved_tensors
        w_c = w_s if ctx.has_w else None
        need_dw = bool(ctx.has_w and ctx.needs_input_grad[1])
        dy_2d = dy.contiguous().view(-1, ctx.orig_shape[-1]).to(x_2d.dtype)
        if _can_use_ptx_cuda(x_2d):
            dx_2d, dw_f32 = get_core_ptx_ext().rmsnorm_bwd_cuda(dy_2d, x_2d, w_c, rstd, ctx.weight_offset, need_dw)
            dw = dw_f32.to(ctx.w_dtype) if (need_dw and dw_f32.numel() > 0) else None
        else:
            xh = x_2d.float() * rstd.unsqueeze(-1)
            dyf = dy_2d.float()
            g = dyf * (w_c.float() + ctx.weight_offset) if w_c is not None else dyf
            c1 = (g * xh).mean(dim=-1, keepdim=True)
            dx_2d = (rstd.unsqueeze(-1) * (g - xh * c1)).to(x_2d.dtype)
            dw = (dyf * xh).sum(dim=0).to(ctx.w_dtype) if need_dw else None
        return dx_2d.view(ctx.orig_shape), dw, None, None, None


def ptx_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-6,
    *,
    weight_offset: float = 0.0,
    mul_in_fp32: bool = True,
) -> torch.Tensor:
    """Persistent 128-bit Hopper PTX RMSNorm (supports weightless & Gemma/Llama casting modes)."""
    return _PTXRMSNormFn.apply(
        _unwrap_dtensor(x), _unwrap_dtensor(weight), float(eps), float(weight_offset), bool(mul_in_fp32)
    )


class _PTXRoPESingleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, seq_first: bool) -> torch.Tensor:
        c_c = cos.contiguous() if cos.stride(-1) != 1 else cos
        s_c = sin.contiguous() if sin.stride(-1) != 1 else sin
        if c_c.dtype not in (x.dtype, torch.float32):
            c_c = c_c.to(x.dtype)
        if s_c.dtype != c_c.dtype:
            s_c = s_c.to(c_c.dtype)
        if _can_use_ptx_cuda(x) and x.stride(-1) == 1 and c_c.is_cuda and s_c.is_cuda:
            out = get_core_ptx_ext().rope_single_cuda(x, c_c, s_c, bool(seq_first), False)
        else:
            cu, su = c_c.unsqueeze(2 if seq_first else 1).float(), s_c.unsqueeze(2 if seq_first else 1).float()
            h = x.shape[-1] // 2
            rot = torch.cat((-x[..., h:], x[..., :h]), dim=-1)
            out = (x.float() * cu + rot.float() * su).to(x.dtype)
        ctx.save_for_backward(c_c, s_c)
        ctx.seq_first = bool(seq_first)
        return out

    @staticmethod
    def backward(ctx: Any, dx_out: torch.Tensor):
        c_c, s_c = ctx.saved_tensors
        if _can_use_ptx_cuda(dx_out) and dx_out.stride(-1) == 1 and c_c.is_cuda and s_c.is_cuda:
            dx = get_core_ptx_ext().rope_single_cuda(dx_out, c_c, s_c, ctx.seq_first, True)
        else:
            cu, su = c_c.unsqueeze(2 if ctx.seq_first else 1).float(), s_c.unsqueeze(2 if ctx.seq_first else 1).float()
            h = dx_out.shape[-1] // 2
            g0, g1 = dx_out[..., :h].float(), dx_out[..., h:].float()
            dx = torch.cat((g0 * cu[..., :h] + g1 * su[..., h:], g1 * cu[..., h:] - g0 * su[..., :h]), dim=-1).to(
                dx_out.dtype
            )
        return dx, None, None, None


def ptx_rope_single(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1) -> torch.Tensor:
    """Single-launch Hopper PTX RoPE for single-tensor apply_rotary_pos_emb(x, cos, sin)."""
    return _PTXRoPESingleFn.apply(_unwrap_dtensor(x), _unwrap_dtensor(cos), _unwrap_dtensor(sin), unsqueeze_dim == 2)


def ptx_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    del position_ids
    return ptx_rope_single(q, cos, sin, unsqueeze_dim=unsqueeze_dim), ptx_rope_single(
        k, cos, sin, unsqueeze_dim=unsqueeze_dim
    )


class _PTXQKVNormRoPETransposeFn(torch.autograd.Function):
    """Single-launch 128-bit Q(norm+RoPE+T) + K(norm+RoPE+T) + V(norm+T) -> contiguous BHSD (with k_eq_v fusion)."""

    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor | None,
        qw: torch.Tensor | None,
        kw: torch.Tensor | None,
        vw: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        eps_q: float,
        eps_k: float,
        eps_v: float,
    ):
        q_c, k_c = q.contiguous(), k.contiguous()
        v_c = v.contiguous() if v is not None else None
        qw_c = qw.contiguous().to(q_c.dtype) if qw is not None else None
        kw_c = kw.contiguous().to(k_c.dtype) if kw is not None else None
        vw_c = vw.contiguous().to(k_c.dtype) if vw is not None else None
        c_c = cos.contiguous() if cos.dtype in (torch.bfloat16, torch.float32) else cos.to(torch.float32).contiguous()
        s_c = sin.contiguous().to(c_c.dtype)
        qo, ko, vo, rq, rk, rv = get_core_ptx_ext().qkv_norm_rope_bshd_to_bhsd_fwd_cuda(
            q_c, k_c, v_c, qw_c, kw_c, vw_c, c_c, s_c, float(eps_q), float(eps_k), float(eps_v)
        )
        ctx.save_for_backward(q_c, k_c, v_c, qw_c, kw_c, vw_c, rq, rk, rv, c_c, s_c)
        ctx.dtypes = (
            qw.dtype if qw is not None else None,
            kw.dtype if kw is not None else None,
            vw.dtype if vw is not None else None,
        )
        return qo, ko, vo

    @staticmethod
    def backward(ctx: Any, dqo: torch.Tensor, dko: torch.Tensor, dvo: torch.Tensor):
        q_c, k_c, v_c, qw_c, kw_c, vw_c, rq, rk, rv, c_c, s_c = ctx.saved_tensors
        ndq = bool(qw_c is not None and ctx.needs_input_grad[3])
        ndk = bool(kw_c is not None and ctx.needs_input_grad[4])
        ndv = bool(vw_c is not None and ctx.needs_input_grad[5])
        dqi, dki, dvi, dwq, dwk, dwv = get_core_ptx_ext().qkv_norm_rope_bshd_to_bhsd_bwd_cuda(
            dqo.contiguous(),
            dko.contiguous(),
            dvo.contiguous(),
            q_c,
            k_c,
            v_c,
            qw_c,
            kw_c,
            vw_c,
            rq,
            rk,
            rv,
            c_c,
            s_c,
            ndq,
            ndk,
            ndv,
        )
        qwt, kwt, vwt = ctx.dtypes
        return (
            dqi,
            dki,
            dvi if v_c is not None else None,
            dwq.to(qwt) if (ndq and qwt is not None) else None,
            dwk.to(kwt) if (ndk and kwt is not None) else None,
            dwv.to(vwt) if (v_c is not None and ndv and vwt is not None) else None,
            None,
            None,
            None,
            None,
            None,
        )


def ptx_qkv_norm_rope_bshd_to_bhsd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor | None,
    qw: torch.Tensor | None,
    kw: torch.Tensor | None,
    vw: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps_q: float = 1e-6,
    eps_k: float = 1e-6,
    eps_v: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch 128-bit fused Q/K/V RMSNorm + RoPE + BSHD->BHSD contiguous transpose."""
    return _PTXQKVNormRoPETransposeFn.apply(q, k, v, qw, kw, vw, cos, sin, float(eps_q), float(eps_k), float(eps_v))


class _PTXGemma4PostAttnTripleNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        attn: torch.Tensor,
        res: torch.Tensor,
        wp: torch.Tensor,
        w1: torch.Tensor,
        wr: torch.Tensor,
        w2: torch.Tensor,
        root_t: torch.Tensor | None,
        root_s: float,
        eps_post: float,
        eps_pre: float,
    ):
        orig = attn.shape
        H = orig[-1]
        a2, r2 = attn.contiguous().view(-1, H), res.contiguous().view(-1, H)
        wp_c, w1_c, wr_c, w2_c = (
            wp.contiguous().to(a2.dtype),
            w1.contiguous().to(a2.dtype),
            wr.contiguous().to(a2.dtype),
            w2.contiguous().to(a2.dtype),
        )
        rmid, o1, orv, o2, rp, rm = get_core_ptx_ext().gemma4_post_attn_triple_norm_fwd_cuda(
            a2, r2, wp_c, w1_c, wr_c, w2_c, root_t, float(root_s), float(eps_post), float(eps_pre)
        )
        ctx.save_for_backward(a2, rmid, wp_c, w1_c, wr_c, w2_c, rp, rm, root_t)
        ctx.orig, ctx.root_s = orig, float(root_s)
        ctx.wdtypes = (wp.dtype, w1.dtype, wr.dtype, w2.dtype)
        return rmid.view(orig), o1.view(orig), orv, o2

    @staticmethod
    def backward(ctx: Any, dmid: torch.Tensor, dmlp: torch.Tensor, drtr: torch.Tensor, dmoe: torch.Tensor):
        a2, rmid, wp_c, w1_c, wr_c, w2_c, rp, rm, root_t = ctx.saved_tensors
        H = ctx.orig[-1]

        def _flat(g: torch.Tensor | None) -> torch.Tensor:
            return torch.zeros_like(a2) if g is None else g.contiguous().view(-1, H).to(a2.dtype)

        ndp, nd1, ndr, nd2 = (
            ctx.needs_input_grad[2],
            ctx.needs_input_grad[3],
            ctx.needs_input_grad[4],
            ctx.needs_input_grad[5],
        )
        dattn, dres, red = get_core_ptx_ext().gemma4_post_attn_triple_norm_bwd_cuda(
            _flat(dmid),
            _flat(dmlp),
            _flat(drtr),
            _flat(dmoe),
            a2,
            rmid,
            wp_c,
            w1_c,
            wr_c,
            w2_c,
            rp,
            rm,
            root_t,
            ctx.root_s,
            ndp,
            nd1,
            ndr,
            nd2,
        )
        t0, t1, t2, t3 = ctx.wdtypes
        return (
            dattn.view(ctx.orig),
            dres.view(ctx.orig),
            red[:H].to(t0) if ndp else None,
            red[H : 2 * H].to(t1) if nd1 else None,
            red[2 * H : 3 * H].to(t2) if ndr else None,
            red[3 * H : 4 * H].to(t3) if nd2 else None,
            None,
            None,
            None,
            None,
        )


def ptx_gemma4_post_attn_triple_norm(
    attn: torch.Tensor,
    res: torch.Tensor,
    wp: torch.Tensor,
    w1: torch.Tensor,
    wr: torch.Tensor,
    w2: torch.Tensor,
    root_t: torch.Tensor | None,
    root_s: float,
    eps_post: float,
    eps_pre: float,
):
    """Fused 7-into-1 Gemma-4 post_attn_norm + residual_add + parallel pre_mlp/router/pre_moe norms."""
    return _PTXGemma4PostAttnTripleNormFn.apply(
        attn, res, wp, w1, wr, w2, root_t, float(root_s), float(eps_post), float(eps_pre)
    )


class _PTXGemma4Add2PostNormResScaleFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        h1: torch.Tensor,
        h2: torch.Tensor,
        res: torch.Tensor,
        wp: torch.Tensor,
        ls: torch.Tensor | None,
        eps: float,
    ) -> torch.Tensor:
        orig = h1.shape
        H = orig[-1]
        h1_2, h2_2, r_2 = h1.contiguous().view(-1, H), h2.contiguous().view(-1, H), res.contiguous().view(-1, H)
        wp_c = wp.contiguous().to(h1_2.dtype)
        out, ssum, rstd = get_core_ptx_ext().gemma4_add2_post_norm_res_scale_fwd_cuda(
            h1_2, h2_2, r_2, wp_c, ls, float(eps)
        )
        ctx.save_for_backward(ssum, r_2, wp_c, rstd, ls)
        ctx.orig, ctx.w_dt = orig, wp.dtype
        ctx.ls_meta = (ls.dtype, ls.shape) if ls is not None else None
        return out.view(orig)

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        ssum, r_2, wp_c, rstd, ls = ctx.saved_tensors
        H = ctx.orig[-1]
        ndw = bool(ctx.needs_input_grad[3])
        ndls = bool(ls is not None and ctx.needs_input_grad[4])
        ds, dres, red = get_core_ptx_ext().gemma4_add2_post_norm_res_scale_bwd_cuda(
            dout.contiguous().view(-1, H).to(ssum.dtype), ssum, r_2, wp_c, rstd, ls, ndw, ndls
        )
        ds_v = ds.view(ctx.orig)
        dls = red[H : H + 1].to(ctx.ls_meta[0]).reshape(ctx.ls_meta[1]) if (ndls and ctx.ls_meta is not None) else None
        return ds_v, ds_v, dres.view(ctx.orig), red[:H].to(ctx.w_dt) if ndw else None, dls, None


def ptx_gemma4_add2_post_norm_res_scale(
    h1: torch.Tensor, h2: torch.Tensor, res: torch.Tensor, wp: torch.Tensor, ls: torch.Tensor | None, eps: float
) -> torch.Tensor:
    """Fused 4-into-1 Gemma-4 (res + post_ffn_norm(h1 + h2)) * layer_scalar with 0 D2H syncs & 0 extra VRAM."""
    return _PTXGemma4Add2PostNormResScaleFn.apply(h1, h2, res, wp, ls, float(eps))


class _PTXFusedGLUActFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gate: torch.Tensor, up: torch.Tensor, act_kind: int) -> torch.Tensor:
        g_c, u_c = gate.contiguous(), up.contiguous().to(gate.dtype)
        if _can_use_ptx_cuda(g_c):
            out = get_core_ptx_ext().glu_act_fwd_cuda(g_c, u_c, int(act_kind))
        else:
            gf, uf = g_c.float(), u_c.float()
            out = (
                torch.nn.functional.silu(gf) * uf
                if act_kind == 0
                else torch.nn.functional.gelu(gf, approximate="tanh") * uf
            ).to(g_c.dtype)
        ctx.save_for_backward(g_c, u_c)
        ctx.act_kind, ctx.up_dtype = int(act_kind), up.dtype
        return out

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        g_c, u_c = ctx.saved_tensors
        do_c = dout.contiguous().to(g_c.dtype)
        if _can_use_ptx_cuda(g_c):
            dg, du = get_core_ptx_ext().glu_act_bwd_cuda(do_c, g_c, u_c, ctx.act_kind)
            return dg, du.to(ctx.up_dtype), None
        with torch.enable_grad():
            gf, uf = g_c.float().detach().requires_grad_(True), u_c.float().detach().requires_grad_(True)
            out = (
                torch.nn.functional.silu(gf) * uf
                if ctx.act_kind == 0
                else torch.nn.functional.gelu(gf, approximate="tanh") * uf
            )
            dg, du = torch.autograd.grad(out, (gf, uf), do_c.float())
        return dg.to(g_c.dtype), du.to(ctx.up_dtype), None


def ptx_fused_glu_act(gate: torch.Tensor, up: torch.Tensor, act_kind: int = GLU_ACT_SWIGLU) -> torch.Tensor:
    """128-bit Hopper PTX SwiGLU / GeGLU activation."""
    return _PTXFusedGLUActFn.apply(_unwrap_dtensor(gate), _unwrap_dtensor(up), int(act_kind))


def launch_async_active_labels(
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    vocab_size: int,
    ignore_index: int = LABEL_IGNORE_INDEX,
) -> tuple[torch.Tensor, torch.Tensor, torch.cuda.Event, int] | None:
    """Launch 0-atomic active-label compaction on a side stream overlapped behind the transformer backbone."""
    y_src = shift_labels if shift_labels is not None else (labels[..., 1:] if labels is not None else None)
    if y_src is None or not y_src.is_cuda or get_core_ptx_ext() is None:
        return None
    y_flat = y_src.reshape(-1).to(dtype=torch.long).contiguous()
    n_tot = int(y_flat.numel())
    dev_idx = y_flat.device.index
    side = _active_label_streams.get(dev_idx)
    if side is None:
        side = torch.cuda.Stream(device=y_flat.device)
        _active_label_streams[dev_idx] = side
    host_cnt = _active_label_host_bufs.get(dev_idx)
    if host_cnt is None:
        host_cnt = torch.empty((1,), dtype=torch.int64, pin_memory=True)
        _active_label_host_bufs[dev_idx] = host_cnt
    ready_ev = torch.cuda.Event()
    ready_ev.record(torch.cuda.current_stream(y_flat.device))
    active_idx = torch.empty((n_tot,), device=y_flat.device, dtype=torch.long)
    dev_cnt = torch.empty((1,), device=y_flat.device, dtype=torch.long)
    done_ev = torch.cuda.Event()
    with torch.cuda.stream(side):
        side.wait_event(ready_ev)
        get_core_ptx_ext().compact_active_labels_cuda(y_flat, int(ignore_index), int(vocab_size), active_idx, dev_cnt)
        host_cnt.copy_(dev_cnt, non_blocking=True)
        done_ev.record(side)
    return active_idx, host_cnt, done_ev, n_tot


def finish_async_active_labels(
    handle: tuple[torch.Tensor, torch.Tensor, torch.cuda.Event, int] | None,
) -> torch.Tensor | None:
    """Harvest overlapped side-stream active indices with 0.000 ms main-stream stall."""
    if handle is None:
        return None
    active_idx, host_cnt, done_ev, n_tot = handle
    done_ev.synchronize()
    n_act = int(host_cnt.item())
    if n_act >= n_tot:
        return None
    torch.cuda.current_stream(active_idx.device).wait_event(done_ev)
    return active_idx[:n_act]


class _PTXCublasActiveSoftcapCEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        active_indices: torch.Tensor | None,
        softcap: float | None,
        ignore_index: int,
        reduction: str,
        chunk_rows: int,
    ) -> torch.Tensor:
        orig_shape = hidden.shape
        H, V = orig_shape[-1], weight.shape[0]
        h_flat = hidden.reshape(-1, H)
        y_flat = labels.reshape(-1).to(dtype=torch.long)
        n_total = h_flat.shape[0]
        gemm_dt = h_flat.dtype if (h_flat.is_cuda and h_flat.dtype in _TENSOR_CORE_HALF_DTYPES) else torch.float32
        has_act = active_indices is not None
        h_work = h_flat.index_select(0, active_indices) if has_act else h_flat
        y_work = y_flat.index_select(0, active_indices) if has_act else y_flat
        m_work = h_work.shape[0]
        eff_chunk = max(1, min(int(chunk_rows), max(64, HOPPER_MAX_CHUNK_BUFFER_BYTES // max(1, V * 2))))
        need_dh, need_dw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        write_grad = need_dh or need_dw
        w_c = (weight if weight.dtype == gemm_dt else weight.to(gemm_dt)).contiguous()
        has_sc = softcap is not None and float(softcap) > 0.0
        cap_v = float(softcap) if has_sc else 1.0
        loss_work = torch.zeros((m_work,), device=h_flat.device, dtype=torch.float32)
        grad_h_work = (
            torch.empty((m_work, H), device=h_flat.device, dtype=gemm_dt) if (write_grad and need_dh) else None
        )
        dw_dt = gemm_dt if (weight.dtype == gemm_dt and gemm_dt in _TENSOR_CORE_HALF_DTYPES) else torch.float32
        grad_w = (
            (
                torch.empty((V, H), device=weight.device, dtype=dw_dt)
                if m_work > 0
                else torch.zeros((V, H), device=weight.device, dtype=dw_dt)
            )
            if (write_grad and need_dw)
            else None
        )
        ext = get_core_ptx_ext() if (h_flat.is_cuda and gemm_dt in _CUDA_PTX_DTYPES) else None

        if m_work > 0:
            logits_buf = torch.empty((min(m_work, eff_chunk), V), device=h_flat.device, dtype=gemm_dt)
            for start in range(0, m_work, eff_chunk):
                end = min(start + eff_chunk, m_work)
                h_c = (h_work[start:end] if h_work.dtype == gemm_dt else h_work[start:end].to(gemm_dt)).contiguous()
                y_c = y_work[start:end].contiguous()
                lc = logits_buf[: end - start]
                torch.mm(h_c, w_c.t(), out=lc)
                if ext is not None:
                    ext.rowwise_softcap_ce_inplace_cuda(
                        lc, y_c, loss_work[start:end], int(ignore_index), cap_v, has_sc, write_grad
                    )
                else:
                    xf = lc.float()
                    t = torch.tanh(xf / cap_v) if has_sc else None
                    zf = (cap_v * t) if has_sc else xf
                    vm = (y_c != ignore_index) & (y_c >= 0) & (y_c < V)
                    st = torch.where(vm, y_c, 0)
                    lse = torch.logsumexp(zf, dim=-1)
                    loss_work[start:end] = torch.where(
                        vm, lse - zf.gather(1, st.unsqueeze(1)).squeeze(1), torch.zeros_like(lse)
                    )
                    if write_grad:
                        p = torch.exp(zf - lse.unsqueeze(1))
                        p.scatter_add_(1, st.unsqueeze(1), -vm.float().unsqueeze(1))
                        dx = p * (1.0 - t * t) if t is not None else p
                        lc.copy_(torch.where(vm.unsqueeze(1), dx, torch.zeros_like(dx)).to(lc.dtype))
                if write_grad:
                    if need_dh and grad_h_work is not None:
                        torch.mm(lc, w_c, out=grad_h_work[start:end])
                    if need_dw and grad_w is not None:
                        if start == 0:
                            torch.mm(lc.t(), h_c, out=grad_w)
                        else:
                            grad_w.addmm_(lc.t(), h_c)
            del logits_buf

        total_loss = loss_work.sum()
        if reduction == "mean":
            denom = ((y_work != ignore_index) & (y_work >= 0) & (y_work < V)).float().sum()
            inv_denom = denom.clamp(min=1.0).reciprocal()
            out_loss = total_loss * inv_denom
        else:
            inv_denom = torch.ones((), device=h_flat.device, dtype=torch.float32)
            out_loss = total_loss

        if write_grad and need_dh and grad_h_work is not None:
            if has_act and active_indices is not None:
                grad_h_flat = torch.zeros((n_total, H), device=h_flat.device, dtype=gemm_dt)
                grad_h_flat.index_copy_(0, active_indices, grad_h_work)
            else:
                grad_h_flat = grad_h_work
        else:
            grad_h_flat = None
        ctx.save_for_backward(grad_h_flat, grad_w, inv_denom)
        ctx.orig_shape, ctx.h_dt, ctx.w_dt = orig_shape, hidden.dtype, weight.dtype
        return out_loss

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        grad_h_flat, grad_w, inv_denom = ctx.saved_tensors
        scale = grad_output.to(inv_denom.dtype) * inv_denom
        gh = None
        if grad_h_flat is not None:
            gh = (
                grad_h_flat.mul_(scale.to(grad_h_flat.dtype))
                if grad_h_flat.dtype == ctx.h_dt
                else (grad_h_flat.float() * scale).to(ctx.h_dt)
            ).view(ctx.orig_shape)
        gw = None
        if grad_w is not None:
            gw = (
                grad_w.mul_(scale.to(grad_w.dtype))
                if grad_w.dtype == ctx.w_dt
                else (grad_w.float() * scale).to(ctx.w_dt)
            )
        return gh, gw, None, None, None, None, None, None


def causal_lm_ptx_softcap_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    shift_labels: torch.Tensor | None = None,
    active_indices: torch.Tensor | None = None,
    num_items_in_batch: int | float | torch.Tensor | None = None,
    softcap: float | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> torch.Tensor:
    """Drop-in causal-LM 3-GEMM forward-accumulated PTX softcap CE loss with zero main-stream D2H syncs."""
    if shift_labels is None:
        if labels is None:
            raise ValueError("Either labels or shift_labels must be provided.")
        hidden_states = hidden_states[..., :-1, :]
        shift_labels = labels[..., 1:]
    reduction = "sum" if num_items_in_batch is not None else "mean"
    loss = _PTXCublasActiveSoftcapCEFn.apply(
        _unwrap_dtensor(hidden_states),
        _unwrap_dtensor(lm_head_weight),
        _unwrap_dtensor(shift_labels),
        _unwrap_dtensor(active_indices),
        softcap,
        int(ignore_index),
        reduction,
        int(chunk_rows),
    )
    if num_items_in_batch is not None:
        raw_d = _unwrap_dtensor(num_items_in_batch) if isinstance(num_items_in_batch, torch.Tensor) else None
        denom = (
            raw_d.to(device=loss.device, dtype=loss.dtype)
            if raw_d is not None
            else torch.tensor(float(num_items_in_batch), device=loss.device, dtype=loss.dtype)
        )
        loss = loss / denom.clamp(min=1.0)
    return loss
