"""Hopper sm_90a raw CUDA C++ kernels for Meta Muse Glimmer: RMSNorm, fused post-norm+residual+pre-norm, QK-norm+RoPE,
gated attention multiply, packed SwiGLU, Philox LoRA dropout, and zero-sync softcapped fused linear cross-entropy."""

from __future__ import annotations

import hashlib
import logging
import threading
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

logger = logging.getLogger(__name__)

LABEL_IGNORE_INDEX = -100
DEFAULT_CE_CHUNK_ROWS = 256
# Pin logits tile inside H100's 50 MB L2 cache (V=202,048 BF16 -> 96 rows = 38.8 MB).
MAX_CE_BUFFER_BYTES = 40 * 1024 * 1024
_CUDA_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

_ext_lock = threading.Lock()
_ext_module: Any = None
_zero_scalars: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

_MUSE_CPP_SRC = r"""
#include <torch/extension.h>
#include <tuple>
#include <vector>

std::vector<torch::Tensor> muse_rmsnorm_fwd_cuda(torch::Tensor x, c10::optional<torch::Tensor> w, double eps, double off);
std::vector<torch::Tensor> muse_rmsnorm_bwd_cuda(torch::Tensor dy, torch::Tensor x, c10::optional<torch::Tensor> w, torch::Tensor rstd, double off, bool need_dw);
std::vector<torch::Tensor> muse_post_norm_res_pre_norm_fwd_cuda(torch::Tensor sub, torch::Tensor res, torch::Tensor wp, c10::optional<torch::Tensor> wq, double ep, double eq, double off);
std::vector<torch::Tensor> muse_post_norm_res_pre_norm_bwd_cuda(torch::Tensor dh, c10::optional<torch::Tensor> dy, torch::Tensor sub, torch::Tensor hn, torch::Tensor wp, c10::optional<torch::Tensor> wq, torch::Tensor rp, c10::optional<torch::Tensor> rq, double off, bool need_wp, bool need_wq);
std::vector<torch::Tensor> muse_qknorm_rope_bshd_fwd_cuda(torch::Tensor q, torch::Tensor k, c10::optional<torch::Tensor> cos, c10::optional<torch::Tensor> sin, double eps, double scale);
std::vector<torch::Tensor> muse_qknorm_rope_bshd_bwd_cuda(torch::Tensor dq, torch::Tensor dk, torch::Tensor qi, torch::Tensor ki, torch::Tensor rq, torch::Tensor rk, c10::optional<torch::Tensor> cos, c10::optional<torch::Tensor> sin, double scale);
torch::Tensor muse_gate_sigmoid_mul_fwd_cuda(torch::Tensor a, torch::Tensor g);
std::vector<torch::Tensor> muse_gate_sigmoid_mul_bwd_cuda(torch::Tensor dout, torch::Tensor a, torch::Tensor g);
torch::Tensor muse_packed_swiglu_fwd_cuda(torch::Tensor gu);
torch::Tensor muse_packed_swiglu_bwd_cuda(torch::Tensor dout, torch::Tensor gu);
void muse_softcap_ce_inplace_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor loss_out, torch::Tensor valid_out, torch::Tensor correct_out, int64_t ignore_index, double logit_scale, double softcap, bool has_softcap, bool write_grad);
std::tuple<torch::Tensor, int64_t, int64_t> muse_philox_dropout_fwd_cuda(torch::Tensor x, double p);
void muse_philox_dropout_bwd_add_cuda(c10::optional<torch::Tensor> dx_base, c10::optional<torch::Tensor> dx_lora, c10::optional<torch::Tensor> x_in, c10::optional<torch::Tensor> x_drop, double p, int64_t seed, int64_t offset);
void muse_set_l2_persist_cuda(torch::Tensor buf);
void muse_reset_l2_persist_cuda(int64_t device_index);
"""

_MUSE_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <tuple>
#include <vector>

namespace {

template <typename T> struct VecTraits;

template <> struct VecTraits<__nv_bfloat16> {
    static constexpr int VEC = 8;
    __device__ __forceinline__ static float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
    __device__ __forceinline__ static __nv_bfloat16 from_f32(float v) { return __float2bfloat16_rn(v); }
    __device__ __forceinline__ static void load128(const __nv_bfloat16* p, float out[8]) {
        const uint4 raw = *reinterpret_cast<const uint4*>(p);
        const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(v2[i]);
            out[2 * i] = f.x;
            out[2 * i + 1] = f.y;
        }
    }
    __device__ __forceinline__ static void store128(__nv_bfloat16* p, const float in[8]) {
        uint4 raw;
        __nv_bfloat162* v2 = reinterpret_cast<__nv_bfloat162*>(&raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v2[i] = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
        *reinterpret_cast<uint4*>(p) = raw;
    }
};

template <> struct VecTraits<__half> {
    static constexpr int VEC = 8;
    __device__ __forceinline__ static float to_f32(__half v) { return __half2float(v); }
    __device__ __forceinline__ static __half from_f32(float v) { return __float2half_rn(v); }
    __device__ __forceinline__ static void load128(const __half* p, float out[8]) {
        const uint4 raw = *reinterpret_cast<const uint4*>(p);
        const __half2* v2 = reinterpret_cast<const __half2*>(&raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __half22float2(v2[i]);
            out[2 * i] = f.x;
            out[2 * i + 1] = f.y;
        }
    }
    __device__ __forceinline__ static void store128(__half* p, const float in[8]) {
        uint4 raw;
        __half2* v2 = reinterpret_cast<__half2*>(&raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v2[i] = __floats2half2_rn(in[2 * i], in[2 * i + 1]);
        *reinterpret_cast<uint4*>(p) = raw;
    }
};

template <> struct VecTraits<float> {
    static constexpr int VEC = 4;
    __device__ __forceinline__ static float to_f32(float v) { return v; }
    __device__ __forceinline__ static float from_f32(float v) { return v; }
    __device__ __forceinline__ static void load128(const float* p, float out[4]) {
        const float4 raw = *reinterpret_cast<const float4*>(p);
        out[0] = raw.x; out[1] = raw.y; out[2] = raw.z; out[3] = raw.w;
    }
    __device__ __forceinline__ static void store128(float* p, const float in[4]) {
        *reinterpret_cast<float4*>(p) = make_float4(in[0], in[1], in[2], in[3]);
    }
};

template <typename T> inline T* typed_ptr(torch::Tensor& t);
template <> inline float* typed_ptr<float>(torch::Tensor& t) { return t.data_ptr<float>(); }
template <> inline __nv_bfloat16* typed_ptr<__nv_bfloat16>(torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }
template <> inline __half* typed_ptr<__half>(torch::Tensor& t) { return reinterpret_cast<__half*>(t.data_ptr<at::Half>()); }

template <typename T> inline const T* typed_cptr(const torch::Tensor& t);
template <> inline const float* typed_cptr<float>(const torch::Tensor& t) { return t.data_ptr<float>(); }
template <> inline const __nv_bfloat16* typed_cptr<__nv_bfloat16>(const torch::Tensor& t) { return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }
template <> inline const __half* typed_cptr<__half>(const torch::Tensor& t) { return reinterpret_cast<const __half*>(t.data_ptr<at::Half>()); }

inline bool is_aligned_16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }
inline int clamp_grid(int64_t n, int64_t cap) { int64_t g = n < cap ? n : cap; return g > 1 ? static_cast<int>(g) : 1; }

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

template <int NUM_WARPS>
__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    v = warp_reduce_sum(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < NUM_WARPS) ? smem[lane] : 0.0f;
        w = warp_reduce_sum(w);
        if (lane == 0) smem[0] = w;
    }
    __syncthreads();
    return smem[0];
}

template <typename T>
__global__ __launch_bounds__(256, 4)
void deterministic_dw_reduce_kernel(const float* __restrict__ partials, T* __restrict__ dw, int64_t G, int64_t D) {
    const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= D) return;
    float acc = 0.0f;
    for (int64_t g = 0; g < G; ++g) acc += partials[g * D + col];
    dw[col] = VecTraits<T>::from_f32(acc);
}

// ============================================================================
// 1. RMSNorm (weightless, standard offset=0, centered offset=1)
// ============================================================================
template <typename T, bool HAS_W, int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, BLOCK_THREADS <= 256 ? 2 : 1)
void muse_rmsnorm_fwd_kernel(
    const T* __restrict__ X, const T* __restrict__ W, T* __restrict__ Y, float* __restrict__ Rstd,
    int64_t M, int64_t D, float eps, float offset, bool vec128
) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    constexpr int VEC = VecTraits<T>::VEC;
    __shared__ float smem[NUM_WARPS];
    const int tid = threadIdx.x;
    const float inv_D = 1.0f / static_cast<float>(D);
    const int64_t D_vec = vec128 ? (D / VEC) : 0;

    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const T* x_row = X + row * D;
        T* y_row = Y + row * D;
        float sum_sq = 0.0f;
        for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
            float xv[VEC];
            VecTraits<T>::load128(x_row + v * VEC, xv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) sum_sq = fmaf(xv[i], xv[i], sum_sq);
        }
        for (int64_t d = D_vec * VEC + tid; d < D; d += BLOCK_THREADS) {
            float xv = VecTraits<T>::to_f32(x_row[d]);
            sum_sq = fmaf(xv, xv, sum_sq);
        }
        const float rstd = rsqrtf(block_reduce_sum<NUM_WARPS>(sum_sq, smem) * inv_D + eps);
        if (tid == 0) Rstd[row] = rstd;

        for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
            float xv[VEC], yv[VEC];
            VecTraits<T>::load128(x_row + v * VEC, xv);
            if constexpr (HAS_W) {
                float wv[VEC];
                VecTraits<T>::load128(W + v * VEC, wv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) yv[i] = (xv[i] * rstd) * (wv[i] + offset);
            } else {
                #pragma unroll
                for (int i = 0; i < VEC; ++i) yv[i] = xv[i] * rstd;
            }
            VecTraits<T>::store128(y_row + v * VEC, yv);
        }
        for (int64_t d = D_vec * VEC + tid; d < D; d += BLOCK_THREADS) {
            float val = VecTraits<T>::to_f32(x_row[d]) * rstd;
            if constexpr (HAS_W) val *= (VecTraits<T>::to_f32(W[d]) + offset);
            y_row[d] = VecTraits<T>::from_f32(val);
        }
    }
}

template <typename T, bool HAS_W, int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, BLOCK_THREADS <= 256 ? 2 : 1)
void muse_rmsnorm_bwd_kernel(
    const T* __restrict__ dY, const T* __restrict__ X, const T* __restrict__ W, const float* __restrict__ Rstd,
    T* __restrict__ dX, float* __restrict__ Partial_dW,
    int64_t M, int64_t D, float offset, bool need_dw, bool vec128
) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    constexpr int VEC = VecTraits<T>::VEC;
    __shared__ float smem[NUM_WARPS];
    const int tid = threadIdx.x;
    const float inv_D = 1.0f / static_cast<float>(D);
    const int64_t D_vec = vec128 ? (D / VEC) : 0;
    float* p_dw = (HAS_W && need_dw) ? (Partial_dW + static_cast<int64_t>(blockIdx.x) * D) : nullptr;
    if constexpr (HAS_W) {
        if (need_dw) {
            for (int64_t d = tid; d < D; d += BLOCK_THREADS) p_dw[d] = 0.0f;
            __syncthreads();
        }
    }

    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const T* dy_row = dY + row * D;
        const T* x_row = X + row * D;
        T* dx_row = dX + row * D;
        const float rstd = Rstd[row];
        float dot = 0.0f;
        for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
            float dyv[VEC], xv[VEC];
            VecTraits<T>::load128(dy_row + v * VEC, dyv);
            VecTraits<T>::load128(x_row + v * VEC, xv);
            if constexpr (HAS_W) {
                float wv[VEC];
                VecTraits<T>::load128(W + v * VEC, wv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) dot = fmaf(dyv[i] * (wv[i] + offset), xv[i] * rstd, dot);
            } else {
                #pragma unroll
                for (int i = 0; i < VEC; ++i) dot = fmaf(dyv[i], xv[i] * rstd, dot);
            }
        }
        for (int64_t d = D_vec * VEC + tid; d < D; d += BLOCK_THREADS) {
            float g = VecTraits<T>::to_f32(dy_row[d]);
            if constexpr (HAS_W) g *= (VecTraits<T>::to_f32(W[d]) + offset);
            dot = fmaf(g, VecTraits<T>::to_f32(x_row[d]) * rstd, dot);
        }
        const float c1 = block_reduce_sum<NUM_WARPS>(dot, smem) * inv_D;

        for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
            const int64_t base = v * VEC;
            float dyv[VEC], xv[VEC], dxv[VEC];
            VecTraits<T>::load128(dy_row + base, dyv);
            VecTraits<T>::load128(x_row + base, xv);
            if constexpr (HAS_W) {
                float wv[VEC];
                VecTraits<T>::load128(W + base, wv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    const float xh = xv[i] * rstd;
                    dxv[i] = rstd * fmaf(-xh, c1, dyv[i] * (wv[i] + offset));
                    if (need_dw) p_dw[base + i] += dyv[i] * xh;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < VEC; ++i) dxv[i] = rstd * fmaf(-(xv[i] * rstd), c1, dyv[i]);
            }
            VecTraits<T>::store128(dx_row + base, dxv);
        }
        for (int64_t d = D_vec * VEC + tid; d < D; d += BLOCK_THREADS) {
            const float dyv = VecTraits<T>::to_f32(dy_row[d]);
            const float xh = VecTraits<T>::to_f32(x_row[d]) * rstd;
            float g = dyv;
            if constexpr (HAS_W) {
                g *= (VecTraits<T>::to_f32(W[d]) + offset);
                if (need_dw) p_dw[d] += dyv * xh;
            }
            dx_row[d] = VecTraits<T>::from_f32(rstd * fmaf(-xh, c1, g));
        }
    }
}

// ============================================================================
// 2. Fused Post-Norm + Residual (+ Optional Next Pre-Norm)
// ============================================================================
template <typename T, bool HAS_PRE, int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, BLOCK_THREADS <= 256 ? 2 : 1)
void muse_post_norm_res_pre_norm_fwd_kernel(
    const T* __restrict__ Sub, const T* __restrict__ Res, const T* __restrict__ W_post, const T* __restrict__ W_pre,
    T* __restrict__ H_next, T* __restrict__ Y_pre, float* __restrict__ Rstd_post, float* __restrict__ Rstd_pre,
    int64_t M, int64_t D, float eps_post, float eps_pre, float offset, bool vec128
) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    constexpr int VEC = VecTraits<T>::VEC;
    __shared__ float smem[NUM_WARPS];
    const int tid = threadIdx.x;
    const float inv_D = 1.0f / static_cast<float>(D);
    const int64_t D_vec = vec128 ? (D / VEC) : 0;

    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const T* s_row = Sub + row * D;
        const T* r_row = Res + row * D;
        T* h_row = H_next + row * D;
        T* y_row = HAS_PRE ? (Y_pre + row * D) : nullptr;

        float sq_post = 0.0f;
        for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
            float sv[VEC];
            VecTraits<T>::load128(s_row + v * VEC, sv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) sq_post = fmaf(sv[i], sv[i], sq_post);
        }
        for (int64_t d = D_vec * VEC + tid; d < D; d += BLOCK_THREADS) {
            float sv = VecTraits<T>::to_f32(s_row[d]);
            sq_post = fmaf(sv, sv, sq_post);
        }
        const float rstd_p = rsqrtf(block_reduce_sum<NUM_WARPS>(sq_post, smem) * inv_D + eps_post);
        if (tid == 0) Rstd_post[row] = rstd_p;

        float sq_pre = 0.0f;
        for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
            const int64_t base = v * VEC;
            float sv[VEC], rv[VEC], wpv[VEC], hv[VEC];
            VecTraits<T>::load128(s_row + base, sv);
            VecTraits<T>::load128(r_row + base, rv);
            VecTraits<T>::load128(W_post + base, wpv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                const float pn = VecTraits<T>::to_f32(VecTraits<T>::from_f32((sv[i] * rstd_p) * (wpv[i] + offset)));
                const float h_r = VecTraits<T>::to_f32(VecTraits<T>::from_f32(rv[i] + pn));
                hv[i] = h_r;
                if constexpr (HAS_PRE) sq_pre = fmaf(h_r, h_r, sq_pre);
            }
            VecTraits<T>::store128(h_row + base, hv);
        }
        for (int64_t d = D_vec * VEC + tid; d < D; d += BLOCK_THREADS) {
            const float pn = VecTraits<T>::to_f32(VecTraits<T>::from_f32(
                (VecTraits<T>::to_f32(s_row[d]) * rstd_p) * (VecTraits<T>::to_f32(W_post[d]) + offset)));
            const float h_r = VecTraits<T>::to_f32(VecTraits<T>::from_f32(VecTraits<T>::to_f32(r_row[d]) + pn));
            h_row[d] = VecTraits<T>::from_f32(h_r);
            if constexpr (HAS_PRE) sq_pre = fmaf(h_r, h_r, sq_pre);
        }

        if constexpr (HAS_PRE) {
            const float rstd_q = rsqrtf(block_reduce_sum<NUM_WARPS>(sq_pre, smem) * inv_D + eps_pre);
            if (tid == 0) Rstd_pre[row] = rstd_q;
            for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
                const int64_t base = v * VEC;
                float hv[VEC], wqv[VEC], yv[VEC];
                VecTraits<T>::load128(h_row + base, hv);
                VecTraits<T>::load128(W_pre + base, wqv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) yv[i] = (hv[i] * rstd_q) * (wqv[i] + offset);
                VecTraits<T>::store128(y_row + base, yv);
            }
            for (int64_t d = D_vec * VEC + tid; d < D; d += BLOCK_THREADS) {
                y_row[d] = VecTraits<T>::from_f32(
                    (VecTraits<T>::to_f32(h_row[d]) * rstd_q) * (VecTraits<T>::to_f32(W_pre[d]) + offset));
            }
        }
    }
}

template <typename T, bool HAS_PRE, int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, BLOCK_THREADS <= 256 ? 2 : 1)
void muse_post_norm_res_pre_norm_bwd_kernel(
    const T* __restrict__ dH_next, const T* __restrict__ dY_pre, const T* __restrict__ Sub, const T* __restrict__ H_next,
    const T* __restrict__ W_post, const T* __restrict__ W_pre, const float* __restrict__ Rstd_post, const float* __restrict__ Rstd_pre,
    T* __restrict__ dRes, T* __restrict__ dSub, float* __restrict__ Partial_dWp, float* __restrict__ Partial_dWq,
    int64_t M, int64_t D, float offset, bool need_dwp, bool need_dwq, bool vec128
) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    constexpr int VEC = VecTraits<T>::VEC;
    __shared__ float smem[NUM_WARPS];
    const int tid = threadIdx.x;
    const float inv_D = 1.0f / static_cast<float>(D);
    const int64_t D_vec = vec128 ? (D / VEC) : 0;
    float* p_wp = need_dwp ? (Partial_dWp + static_cast<int64_t>(blockIdx.x) * D) : nullptr;
    float* p_wq = (HAS_PRE && need_dwq) ? (Partial_dWq + static_cast<int64_t>(blockIdx.x) * D) : nullptr;
    if (need_dwp) for (int64_t d = tid; d < D; d += BLOCK_THREADS) p_wp[d] = 0.0f;
    if constexpr (HAS_PRE) { if (need_dwq) for (int64_t d = tid; d < D; d += BLOCK_THREADS) p_wq[d] = 0.0f; }
    if (need_dwp || (HAS_PRE && need_dwq)) __syncthreads();

    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const T* dh_row = dH_next + row * D;
        const T* dy_row = HAS_PRE ? (dY_pre + row * D) : nullptr;
        const T* s_row = Sub + row * D;
        const T* h_row = H_next + row * D;
        T* dr_row = dRes + row * D;
        T* ds_row = dSub + row * D;
        const float rstd_p = Rstd_post[row];
        const float rstd_q = HAS_PRE ? Rstd_pre[row] : 0.0f;

        float c_pre = 0.0f;
        if constexpr (HAS_PRE) {
            float dot_q = 0.0f;
            for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
                const int64_t base = v * VEC;
                float dyv[VEC], hv[VEC], wqv[VEC];
                VecTraits<T>::load128(dy_row + base, dyv);
                VecTraits<T>::load128(h_row + base, hv);
                VecTraits<T>::load128(W_pre + base, wqv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) dot_q = fmaf(dyv[i] * (wqv[i] + offset), hv[i] * rstd_q, dot_q);
            }
            for (int64_t d = D_vec * VEC + tid; d < D; d += BLOCK_THREADS) {
                dot_q = fmaf(VecTraits<T>::to_f32(dy_row[d]) * (VecTraits<T>::to_f32(W_pre[d]) + offset),
                             VecTraits<T>::to_f32(h_row[d]) * rstd_q, dot_q);
            }
            c_pre = block_reduce_sum<NUM_WARPS>(dot_q, smem) * inv_D;
        }

        float dot_p = 0.0f;
        for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
            const int64_t base = v * VEC;
            float dhv[VEC], sv[VEC], wpv[VEC], drv[VEC];
            VecTraits<T>::load128(dh_row + base, dhv);
            VecTraits<T>::load128(s_row + base, sv);
            VecTraits<T>::load128(W_post + base, wpv);
            if constexpr (HAS_PRE) {
                float dyv[VEC], hv[VEC], wqv[VEC];
                VecTraits<T>::load128(dy_row + base, dyv);
                VecTraits<T>::load128(h_row + base, hv);
                VecTraits<T>::load128(W_pre + base, wqv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    const float hhat = hv[i] * rstd_q;
                    const float dr = dhv[i] + rstd_q * fmaf(-hhat, c_pre, dyv[i] * (wqv[i] + offset));
                    drv[i] = dr;
                    dot_p = fmaf(dr * (wpv[i] + offset), sv[i] * rstd_p, dot_p);
                    if (need_dwq) p_wq[base + i] += dyv[i] * hhat;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    drv[i] = dhv[i];
                    dot_p = fmaf(dhv[i] * (wpv[i] + offset), sv[i] * rstd_p, dot_p);
                }
            }
            VecTraits<T>::store128(dr_row + base, drv);
        }
        for (int64_t d = D_vec * VEC + tid; d < D; d += BLOCK_THREADS) {
            float dr = VecTraits<T>::to_f32(dh_row[d]);
            if constexpr (HAS_PRE) {
                const float dyv = VecTraits<T>::to_f32(dy_row[d]);
                const float hhat = VecTraits<T>::to_f32(h_row[d]) * rstd_q;
                dr += rstd_q * fmaf(-hhat, c_pre, dyv * (VecTraits<T>::to_f32(W_pre[d]) + offset));
                if (need_dwq) p_wq[d] += dyv * hhat;
            }
            dr_row[d] = VecTraits<T>::from_f32(dr);
            dot_p = fmaf(dr * (VecTraits<T>::to_f32(W_post[d]) + offset), VecTraits<T>::to_f32(s_row[d]) * rstd_p, dot_p);
        }
        const float c_post = block_reduce_sum<NUM_WARPS>(dot_p, smem) * inv_D;

        for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
            const int64_t base = v * VEC;
            float drv[VEC], sv[VEC], wpv[VEC], dsv[VEC];
            VecTraits<T>::load128(dr_row + base, drv);
            VecTraits<T>::load128(s_row + base, sv);
            VecTraits<T>::load128(W_post + base, wpv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                const float sh = sv[i] * rstd_p;
                dsv[i] = rstd_p * fmaf(-sh, c_post, drv[i] * (wpv[i] + offset));
                if (need_dwp) p_wp[base + i] += drv[i] * sh;
            }
            VecTraits<T>::store128(ds_row + base, dsv);
        }
        for (int64_t d = D_vec * VEC + tid; d < D; d += BLOCK_THREADS) {
            const float dr = VecTraits<T>::to_f32(dr_row[d]);
            const float sh = VecTraits<T>::to_f32(s_row[d]) * rstd_p;
            ds_row[d] = VecTraits<T>::from_f32(rstd_p * fmaf(-sh, c_post, dr * (VecTraits<T>::to_f32(W_post[d]) + offset)));
            if (need_dwp) p_wp[d] += dr * sh;
        }
    }
}

// ============================================================================
// 3. Fused QK-Norm (Weightless + Q Scale) + Optional RoPE -> Coalesced BSHD
// ============================================================================
template <typename T, bool HAS_ROPE>
__global__ __launch_bounds__(128, 2)
void muse_qknorm_rope_bshd_fwd_kernel(
    const T* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ Cos, const T* __restrict__ Sin,
    T* __restrict__ Q_out, T* __restrict__ K_out, float* __restrict__ Rstd_q, float* __restrict__ Rstd_k,
    int64_t B, int64_t S, int64_t H_q, int64_t H_kv, int64_t D,
    int64_t q_sb, int64_t q_ss, int64_t q_sh, int64_t k_sb, int64_t k_ss, int64_t k_sh,
    int64_t cs_sb, int64_t cs_ss, float eps, float qk_scale
) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t total_q = B * S * H_q, total_all = total_q + B * S * H_kv;
    const int64_t warps_grid = static_cast<int64_t>(gridDim.x) * 4;
    const float inv_D = 1.0f / static_cast<float>(D);
    const int64_t half_D = D >> 1;

    for (int64_t wid = static_cast<int64_t>(blockIdx.x) * 4 + warp; wid < total_all; wid += warps_grid) {
        const bool is_q = wid < total_q;
        const int64_t lid = is_q ? wid : (wid - total_q);
        const int64_t H_cur = is_q ? H_q : H_kv;
        const int64_t h = lid % H_cur, bs = lid / H_cur, s = bs % S, b = bs / S;
        const T* src = is_q ? (Q + b * q_sb + s * q_ss + h * q_sh) : (K + b * k_sb + s * k_ss + h * k_sh);
        T* dst = is_q ? (Q_out + lid * D) : (K_out + lid * D);
        const float scale = is_q ? qk_scale : 1.0f;

        if (D == 128) {
            const int j0 = lane, j1 = lane + 32, k0 = lane + 64, k1 = lane + 96;
            float x0a = VecTraits<T>::to_f32(src[j0]), x1a = VecTraits<T>::to_f32(src[k0]);
            float x0b = VecTraits<T>::to_f32(src[j1]), x1b = VecTraits<T>::to_f32(src[k1]);
            const float rstd = rsqrtf(warp_reduce_sum(fmaf(x0a, x0a, fmaf(x1a, x1a, fmaf(x0b, x0b, x1b * x1b)))) * (1.0f / 128.0f) + eps);
            if (lane == 0) (is_q ? Rstd_q : Rstd_k)[lid] = rstd;
            float n0a = VecTraits<T>::to_f32(VecTraits<T>::from_f32(x0a * rstd)) * scale;
            float n1a = VecTraits<T>::to_f32(VecTraits<T>::from_f32(x1a * rstd)) * scale;
            float n0b = VecTraits<T>::to_f32(VecTraits<T>::from_f32(x0b * rstd)) * scale;
            float n1b = VecTraits<T>::to_f32(VecTraits<T>::from_f32(x1b * rstd)) * scale;
            if constexpr (HAS_ROPE) {
                const T* cr = Cos + b * cs_sb + s * cs_ss;
                const T* sr = Sin + b * cs_sb + s * cs_ss;
                float ca = VecTraits<T>::to_f32(cr[j0]), sa = VecTraits<T>::to_f32(sr[j0]);
                float cb = VecTraits<T>::to_f32(cr[j1]), sb = VecTraits<T>::to_f32(sr[j1]);
                dst[j0] = VecTraits<T>::from_f32(fmaf(n0a, ca, -n1a * sa));
                dst[k0] = VecTraits<T>::from_f32(fmaf(n0a, sa, n1a * ca));
                dst[j1] = VecTraits<T>::from_f32(fmaf(n0b, cb, -n1b * sb));
                dst[k1] = VecTraits<T>::from_f32(fmaf(n0b, sb, n1b * cb));
            } else {
                dst[j0] = VecTraits<T>::from_f32(n0a); dst[k0] = VecTraits<T>::from_f32(n1a);
                dst[j1] = VecTraits<T>::from_f32(n0b); dst[k1] = VecTraits<T>::from_f32(n1b);
            }
            continue;
        }
        float sq = 0.0f;
        for (int64_t d = lane; d < D; d += 32) { float xv = VecTraits<T>::to_f32(src[d]); sq = fmaf(xv, xv, sq); }
        const float rstd = rsqrtf(warp_reduce_sum(sq) * inv_D + eps);
        if (lane == 0) (is_q ? Rstd_q : Rstd_k)[lid] = rstd;
        if constexpr (HAS_ROPE) {
            const T* cr = Cos + b * cs_sb + s * cs_ss;
            const T* sr = Sin + b * cs_sb + s * cs_ss;
            for (int64_t j = lane; j < half_D; j += 32) {
                float n0 = VecTraits<T>::to_f32(VecTraits<T>::from_f32(VecTraits<T>::to_f32(src[j]) * rstd)) * scale;
                float n1 = VecTraits<T>::to_f32(VecTraits<T>::from_f32(VecTraits<T>::to_f32(src[j + half_D]) * rstd)) * scale;
                float c = VecTraits<T>::to_f32(cr[j]), sn = VecTraits<T>::to_f32(sr[j]);
                dst[j] = VecTraits<T>::from_f32(fmaf(n0, c, -n1 * sn));
                dst[j + half_D] = VecTraits<T>::from_f32(fmaf(n0, sn, n1 * c));
            }
        } else {
            for (int64_t d = lane; d < D; d += 32)
                dst[d] = VecTraits<T>::from_f32(VecTraits<T>::to_f32(VecTraits<T>::from_f32(VecTraits<T>::to_f32(src[d]) * rstd)) * scale);
        }
    }
}

template <typename T, bool HAS_ROPE>
__global__ __launch_bounds__(128, 2)
void muse_qknorm_rope_bshd_bwd_kernel(
    const T* __restrict__ dQ_out, const T* __restrict__ dK_out, const T* __restrict__ Q_in, const T* __restrict__ K_in,
    const float* __restrict__ Rstd_q, const float* __restrict__ Rstd_k, const T* __restrict__ Cos, const T* __restrict__ Sin,
    T* __restrict__ dQ_in, T* __restrict__ dK_in,
    int64_t B, int64_t S, int64_t H_q, int64_t H_kv, int64_t D,
    int64_t q_sb, int64_t q_ss, int64_t q_sh, int64_t k_sb, int64_t k_ss, int64_t k_sh,
    int64_t cs_sb, int64_t cs_ss, float qk_scale
) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t total_q = B * S * H_q, total_all = total_q + B * S * H_kv;
    const int64_t warps_grid = static_cast<int64_t>(gridDim.x) * 4;
    const float inv_D = 1.0f / static_cast<float>(D);
    const int64_t half_D = D >> 1;

    for (int64_t wid = static_cast<int64_t>(blockIdx.x) * 4 + warp; wid < total_all; wid += warps_grid) {
        const bool is_q = wid < total_q;
        const int64_t lid = is_q ? wid : (wid - total_q);
        const int64_t H_cur = is_q ? H_q : H_kv;
        const int64_t h = lid % H_cur, bs = lid / H_cur, s = bs % S, b = bs / S;
        const T* dy_src = (is_q ? dQ_out : dK_out) + lid * D;
        const T* x_src = is_q ? (Q_in + b * q_sb + s * q_ss + h * q_sh) : (K_in + b * k_sb + s * k_ss + h * k_sh);
        T* dx_dst = (is_q ? dQ_in : dK_in) + lid * D;
        const float rstd = (is_q ? Rstd_q : Rstd_k)[lid];
        const float scale = is_q ? qk_scale : 1.0f;

        if (D == 128) {
            const int j0 = lane, j1 = lane + 32, k0 = lane + 64, k1 = lane + 96;
            float u0a = VecTraits<T>::to_f32(dy_src[j0]), u1a = VecTraits<T>::to_f32(dy_src[k0]);
            float u0b = VecTraits<T>::to_f32(dy_src[j1]), u1b = VecTraits<T>::to_f32(dy_src[k1]);
            if constexpr (HAS_ROPE) {
                const T* cr = Cos + b * cs_sb + s * cs_ss;
                const T* sr = Sin + b * cs_sb + s * cs_ss;
                float ca = VecTraits<T>::to_f32(cr[j0]), sa = VecTraits<T>::to_f32(sr[j0]);
                float cb = VecTraits<T>::to_f32(cr[j1]), sb = VecTraits<T>::to_f32(sr[j1]);
                float t0a = fmaf(u0a, ca, u1a * sa), t1a = fmaf(-u0a, sa, u1a * ca);
                float t0b = fmaf(u0b, cb, u1b * sb), t1b = fmaf(-u0b, sb, u1b * cb);
                u0a = t0a; u1a = t1a; u0b = t0b; u1b = t1b;
            }
            u0a *= scale; u1a *= scale; u0b *= scale; u1b *= scale;
            float xh0a = VecTraits<T>::to_f32(x_src[j0]) * rstd, xh1a = VecTraits<T>::to_f32(x_src[k0]) * rstd;
            float xh0b = VecTraits<T>::to_f32(x_src[j1]) * rstd, xh1b = VecTraits<T>::to_f32(x_src[k1]) * rstd;
            const float c1 = warp_reduce_sum(fmaf(u0a, xh0a, fmaf(u1a, xh1a, fmaf(u0b, xh0b, u1b * xh1b)))) * (1.0f / 128.0f);
            dx_dst[j0] = VecTraits<T>::from_f32(rstd * fmaf(-xh0a, c1, u0a));
            dx_dst[k0] = VecTraits<T>::from_f32(rstd * fmaf(-xh1a, c1, u1a));
            dx_dst[j1] = VecTraits<T>::from_f32(rstd * fmaf(-xh0b, c1, u0b));
            dx_dst[k1] = VecTraits<T>::from_f32(rstd * fmaf(-xh1b, c1, u1b));
            continue;
        }
        float dot = 0.0f;
        if constexpr (HAS_ROPE) {
            const T* cr = Cos + b * cs_sb + s * cs_ss;
            const T* sr = Sin + b * cs_sb + s * cs_ss;
            for (int64_t j = lane; j < half_D; j += 32) {
                float d0 = VecTraits<T>::to_f32(dy_src[j]), d1 = VecTraits<T>::to_f32(dy_src[j + half_D]);
                float c = VecTraits<T>::to_f32(cr[j]), sn = VecTraits<T>::to_f32(sr[j]);
                dot = fmaf(fmaf(d0, c, d1 * sn) * scale, VecTraits<T>::to_f32(x_src[j]) * rstd, dot);
                dot = fmaf(fmaf(-d0, sn, d1 * c) * scale, VecTraits<T>::to_f32(x_src[j + half_D]) * rstd, dot);
            }
            const float c1 = warp_reduce_sum(dot) * inv_D;
            for (int64_t j = lane; j < half_D; j += 32) {
                float d0 = VecTraits<T>::to_f32(dy_src[j]), d1 = VecTraits<T>::to_f32(dy_src[j + half_D]);
                float c = VecTraits<T>::to_f32(cr[j]), sn = VecTraits<T>::to_f32(sr[j]);
                dx_dst[j] = VecTraits<T>::from_f32(rstd * fmaf(-(VecTraits<T>::to_f32(x_src[j]) * rstd), c1, fmaf(d0, c, d1 * sn) * scale));
                dx_dst[j + half_D] = VecTraits<T>::from_f32(rstd * fmaf(-(VecTraits<T>::to_f32(x_src[j + half_D]) * rstd), c1, fmaf(-d0, sn, d1 * c) * scale));
            }
        } else {
            for (int64_t d = lane; d < D; d += 32)
                dot = fmaf(VecTraits<T>::to_f32(dy_src[d]) * scale, VecTraits<T>::to_f32(x_src[d]) * rstd, dot);
            const float c1 = warp_reduce_sum(dot) * inv_D;
            for (int64_t d = lane; d < D; d += 32)
                dx_dst[d] = VecTraits<T>::from_f32(rstd * fmaf(-(VecTraits<T>::to_f32(x_src[d]) * rstd), c1, VecTraits<T>::to_f32(dy_src[d]) * scale));
        }
    }
}

// ============================================================================
// 4. Fused Gated Attention Multiply (a * sigmoid(g)) & Packed SwiGLU
// ============================================================================
template <typename T>
__global__ __launch_bounds__(256, 4)
void muse_gate_sigmoid_mul_fwd_kernel(const T* __restrict__ A, const T* __restrict__ G, T* __restrict__ Out, int64_t N, bool vec128) {
    constexpr int VEC = VecTraits<T>::VEC;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n_vec = vec128 ? (N / VEC) : 0;
    for (int64_t v = tid; v < n_vec; v += stride) {
        float av[VEC], gv[VEC], ov[VEC];
        VecTraits<T>::load128(A + v * VEC, av);
        VecTraits<T>::load128(G + v * VEC, gv);
        #pragma unroll
        for (int i = 0; i < VEC; ++i) ov[i] = av[i] / (1.0f + expf(-gv[i]));
        VecTraits<T>::store128(Out + v * VEC, ov);
    }
    for (int64_t idx = n_vec * VEC + tid; idx < N; idx += stride) {
        Out[idx] = VecTraits<T>::from_f32(VecTraits<T>::to_f32(A[idx]) / (1.0f + expf(-VecTraits<T>::to_f32(G[idx]))));
    }
}

template <typename T>
__global__ __launch_bounds__(256, 4)
void muse_gate_sigmoid_mul_bwd_kernel(const T* __restrict__ dOut, const T* __restrict__ A, const T* __restrict__ G, T* __restrict__ dA, T* __restrict__ dG, int64_t N, bool vec128) {
    constexpr int VEC = VecTraits<T>::VEC;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n_vec = vec128 ? (N / VEC) : 0;
    for (int64_t v = tid; v < n_vec; v += stride) {
        float dov[VEC], av[VEC], gv[VEC], dav[VEC], dgv[VEC];
        VecTraits<T>::load128(dOut + v * VEC, dov);
        VecTraits<T>::load128(A + v * VEC, av);
        VecTraits<T>::load128(G + v * VEC, gv);
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
            const float s = 1.0f / (1.0f + expf(-gv[i]));
            dav[i] = dov[i] * s;
            dgv[i] = dov[i] * av[i] * s * (1.0f - s);
        }
        VecTraits<T>::store128(dA + v * VEC, dav);
        VecTraits<T>::store128(dG + v * VEC, dgv);
    }
    for (int64_t idx = n_vec * VEC + tid; idx < N; idx += stride) {
        const float d = VecTraits<T>::to_f32(dOut[idx]);
        const float a = VecTraits<T>::to_f32(A[idx]);
        const float s = 1.0f / (1.0f + expf(-VecTraits<T>::to_f32(G[idx])));
        dA[idx] = VecTraits<T>::from_f32(d * s);
        dG[idx] = VecTraits<T>::from_f32(d * a * s * (1.0f - s));
    }
}

template <typename T>
__global__ __launch_bounds__(256, 4)
void muse_packed_swiglu_fwd_kernel(const T* __restrict__ GU, T* __restrict__ Out, int64_t rows, int64_t M, bool vec128) {
    constexpr int VEC = VecTraits<T>::VEC;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vec128) {
        const int64_t M_vec = M / VEC, total = rows * M_vec;
        for (int64_t idx = tid; idx < total; idx += stride) {
            const int64_t r = idx / M_vec, c = (idx - r * M_vec) * VEC;
            float gv[VEC], uv[VEC], ov[VEC];
            VecTraits<T>::load128(GU + r * (2 * M) + c, gv);
            VecTraits<T>::load128(GU + r * (2 * M) + M + c, uv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) ov[i] = (gv[i] / (1.0f + expf(-gv[i]))) * uv[i];
            VecTraits<T>::store128(Out + r * M + c, ov);
        }
    } else {
        const int64_t total = rows * M;
        for (int64_t idx = tid; idx < total; idx += stride) {
            const int64_t r = idx / M, c = idx - r * M;
            const float g = VecTraits<T>::to_f32(GU[r * (2 * M) + c]);
            const float u = VecTraits<T>::to_f32(GU[r * (2 * M) + M + c]);
            Out[r * M + c] = VecTraits<T>::from_f32((g / (1.0f + expf(-g))) * u);
        }
    }
}

template <typename T>
__global__ __launch_bounds__(256, 4)
void muse_packed_swiglu_bwd_kernel(const T* __restrict__ dOut, const T* __restrict__ GU, T* __restrict__ dGU, int64_t rows, int64_t M, bool vec128) {
    constexpr int VEC = VecTraits<T>::VEC;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vec128) {
        const int64_t M_vec = M / VEC, total = rows * M_vec;
        for (int64_t idx = tid; idx < total; idx += stride) {
            const int64_t r = idx / M_vec, c = (idx - r * M_vec) * VEC;
            float dov[VEC], gv[VEC], uv[VEC], dgv[VEC], duv[VEC];
            VecTraits<T>::load128(dOut + r * M + c, dov);
            VecTraits<T>::load128(GU + r * (2 * M) + c, gv);
            VecTraits<T>::load128(GU + r * (2 * M) + M + c, uv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                const float s = 1.0f / (1.0f + expf(-gv[i]));
                const float silu = gv[i] * s;
                dgv[i] = dov[i] * uv[i] * s * fmaf(gv[i], 1.0f - s, 1.0f);
                duv[i] = dov[i] * silu;
            }
            VecTraits<T>::store128(dGU + r * (2 * M) + c, dgv);
            VecTraits<T>::store128(dGU + r * (2 * M) + M + c, duv);
        }
    } else {
        const int64_t total = rows * M;
        for (int64_t idx = tid; idx < total; idx += stride) {
            const int64_t r = idx / M, c = idx - r * M;
            const float d = VecTraits<T>::to_f32(dOut[r * M + c]);
            const float g = VecTraits<T>::to_f32(GU[r * (2 * M) + c]);
            const float u = VecTraits<T>::to_f32(GU[r * (2 * M) + M + c]);
            const float s = 1.0f / (1.0f + expf(-g));
            dGU[r * (2 * M) + c] = VecTraits<T>::from_f32(d * u * s * fmaf(g, 1.0f - s, 1.0f));
            dGU[r * (2 * M) + M + c] = VecTraits<T>::from_f32(d * g * s);
        }
    }
}

// ============================================================================
// 5. Vectorized 128-bit 2-Pass Online-Softmax Softcap CE In-Place + Token Acc
// ============================================================================
template <typename T, bool HAS_SOFTCAP, bool WRITE_GRAD>
__global__ __launch_bounds__(256, 2)
void muse_softcap_ce_inplace_kernel(
    T* __restrict__ Logits, const int64_t* __restrict__ Labels,
    float* __restrict__ LossOut, int64_t* __restrict__ ValidOut, int64_t* __restrict__ CorrectOut,
    int64_t M, int64_t V, int64_t ignore_index, float logit_scale, float softcap, float inv_softcap, bool vec128
) {
    constexpr int NUM_WARPS = 8;
    constexpr int VEC = VecTraits<T>::VEC;
    __shared__ float smem_max[NUM_WARPS];
    __shared__ float smem_sum[NUM_WARPS];
    __shared__ int32_t smem_arg[NUM_WARPS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t V_vec = vec128 ? (V / VEC) : 0;

    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const int64_t target = Labels[row];
        T* row_ptr = Logits + row * V;
        const bool valid = (target != ignore_index) && (target >= 0) && (target < V);
        if (!valid) {
            if (tid == 0) { LossOut[row] = 0.0f; ValidOut[row] = 0; CorrectOut[row] = 0; }
            if constexpr (WRITE_GRAD) {
                float zv[VEC];
                #pragma unroll
                for (int i = 0; i < VEC; ++i) zv[i] = 0.0f;
                for (int64_t v = tid; v < V_vec; v += 256) VecTraits<T>::store128(row_ptr + v * VEC, zv);
                const T zero_t = VecTraits<T>::from_f32(0.0f);
                for (int64_t c = V_vec * VEC + tid; c < V; c += 256) row_ptr[c] = zero_t;
            }
            continue;
        }

        // Single online-softmax + exact argmax pass over 128-bit coalesced loads.
        float m = -INFINITY, s = 0.0f;
        int32_t arg = 0;
        for (int64_t v = tid; v < V_vec; v += 256) {
            float lv[VEC];
            VecTraits<T>::load128(row_ptr + v * VEC, lv);
            const int32_t base_c = static_cast<int32_t>(v * VEC);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                const float x = lv[i] * logit_scale;
                const float z = HAS_SOFTCAP ? (softcap * tanhf(x * inv_softcap)) : x;
                if (z > m) {
                    s = s * expf(m - z) + 1.0f;
                    m = z;
                    arg = base_c + i;
                } else {
                    s += expf(z - m);
                }
            }
        }
        for (int64_t c = V_vec * VEC + tid; c < V; c += 256) {
            const float x = VecTraits<T>::to_f32(row_ptr[c]) * logit_scale;
            const float z = HAS_SOFTCAP ? (softcap * tanhf(x * inv_softcap)) : x;
            if (z > m) {
                s = s * expf(m - z) + 1.0f;
                m = z;
                arg = static_cast<int32_t>(c);
            } else {
                s += expf(z - m);
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const float os = __shfl_xor_sync(0xffffffffu, s, off);
            const int32_t oa = __shfl_xor_sync(0xffffffffu, arg, off);
            if (om > m) {
                s = s * expf(m - om) + os;
                m = om;
                arg = oa;
            } else if (om == m) {
                s += os;
                if (oa < arg) arg = oa;
            } else if (om > -INFINITY) {
                s += os * expf(om - m);
            }
        }
        if (lane == 0) { smem_max[warp] = m; smem_sum[warp] = s; smem_arg[warp] = arg; }
        __syncthreads();
        if (warp == 0) {
            float bm = (lane < NUM_WARPS) ? smem_max[lane] : -INFINITY;
            float bs = (lane < NUM_WARPS) ? smem_sum[lane] : 0.0f;
            int32_t ba = (lane < NUM_WARPS) ? smem_arg[lane] : static_cast<int32_t>(V);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float om = __shfl_xor_sync(0xffffffffu, bm, off);
                const float os = __shfl_xor_sync(0xffffffffu, bs, off);
                const int32_t oa = __shfl_xor_sync(0xffffffffu, ba, off);
                if (om > bm) {
                    bs = bs * expf(bm - om) + os;
                    bm = om;
                    ba = oa;
                } else if (om == bm) {
                    bs += os;
                    if (oa < ba) ba = oa;
                } else if (om > -INFINITY) {
                    bs += os * expf(om - bm);
                }
            }
            if (lane == 0) { smem_max[0] = bm; smem_sum[0] = bs; smem_arg[0] = ba; }
        }
        __syncthreads();
        const float row_max = smem_max[0];
        const float sum_exp = smem_sum[0];
        const int32_t row_arg = smem_arg[0];
        const float inv_sum = 1.0f / sum_exp;

        if (tid == 0) {
            const float xt = VecTraits<T>::to_f32(row_ptr[target]) * logit_scale;
            const float zt = HAS_SOFTCAP ? (softcap * tanhf(xt * inv_softcap)) : xt;
            LossOut[row] = (row_max + logf(sum_exp)) - zt;
            ValidOut[row] = 1;
            CorrectOut[row] = (row_arg == static_cast<int32_t>(target)) ? 1 : 0;
        }
        if constexpr (WRITE_GRAD) {
            for (int64_t v = tid; v < V_vec; v += 256) {
                const int64_t base_c = v * VEC;
                float lv[VEC], gv[VEC];
                VecTraits<T>::load128(row_ptr + base_c, lv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    const float x = lv[i] * logit_scale;
                    const float t = HAS_SOFTCAP ? tanhf(x * inv_softcap) : 0.0f;
                    const float z = HAS_SOFTCAP ? (softcap * t) : x;
                    const float p = expf(z - row_max) * inv_sum;
                    const float dz = ((base_c + i) == target) ? (p - 1.0f) : p;
                    gv[i] = HAS_SOFTCAP ? (dz * (1.0f - t * t) * logit_scale) : (dz * logit_scale);
                }
                VecTraits<T>::store128(row_ptr + base_c, gv);
            }
            for (int64_t c = V_vec * VEC + tid; c < V; c += 256) {
                const float x = VecTraits<T>::to_f32(row_ptr[c]) * logit_scale;
                const float t = HAS_SOFTCAP ? tanhf(x * inv_softcap) : 0.0f;
                const float z = HAS_SOFTCAP ? (softcap * t) : x;
                const float p = expf(z - row_max) * inv_sum;
                const float dz = (c == target) ? (p - 1.0f) : p;
                row_ptr[c] = VecTraits<T>::from_f32(HAS_SOFTCAP ? (dz * (1.0f - t * t) * logit_scale) : (dz * logit_scale));
            }
        }
    }
}

// ============================================================================
// 6. Zero-Mask-Memory 128-bit Philox4x32-10 LoRA Dropout Fwd / Bwd+Add
// ============================================================================
__device__ __forceinline__ uint4 philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint64_t key64) {
    uint32_t k0 = static_cast<uint32_t>(key64), k1 = static_cast<uint32_t>(key64 >> 32);
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t hi0 = __umulhi(0xD2511F53u, c0), lo0 = 0xD2511F53u * c0;
        const uint32_t hi1 = __umulhi(0xCD9E8D57u, c2), lo1 = 0xCD9E8D57u * c2;
        c0 = hi1 ^ c1 ^ k0; c1 = lo1; c2 = hi0 ^ c3 ^ k1; c3 = lo0;
        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
    }
    return make_uint4(c0, c1, c2, c3);
}

__device__ __forceinline__ uint32_t philox_lane(uint64_t v, int sub, uint32_t off_lo, uint32_t off_hi, uint64_t seed) {
    const uint32_t c0 = static_cast<uint32_t>(v);
    const uint32_t c1 = (static_cast<uint32_t>(v >> 32) & 0x7FFFFFFFu) | ((sub >= 4) ? 0x80000000u : 0u);
    const uint4 r = philox4x32_10(c0, c1, off_lo, off_hi, seed);
    const int lane = sub & 3;
    return (lane == 0) ? r.x : ((lane == 1) ? r.y : ((lane == 2) ? r.z : r.w));
}

template <typename T>
__global__ __launch_bounds__(256, 4)
void muse_philox_dropout_fwd_kernel(const T* __restrict__ X, T* __restrict__ Out, int64_t N, uint32_t thresh, float inv_keep, uint64_t seed, uint64_t offset, bool vec128) {
    constexpr int VEC = VecTraits<T>::VEC;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint32_t off_lo = static_cast<uint32_t>(offset), off_hi = static_cast<uint32_t>(offset >> 32);
    const int64_t n_vec = vec128 ? (N / VEC) : 0;

    for (int64_t v = tid; v < n_vec; v += stride) {
        float xv[VEC], ov[VEC];
        VecTraits<T>::load128(X + v * VEC, xv);
        const uint32_t c0 = static_cast<uint32_t>(v), c1 = static_cast<uint32_t>(static_cast<uint64_t>(v) >> 32) & 0x7FFFFFFFu;
        const uint4 r0 = philox4x32_10(c0, c1, off_lo, off_hi, seed);
        ov[0] = (r0.x >= thresh) ? (xv[0] * inv_keep) : 0.0f; ov[1] = (r0.y >= thresh) ? (xv[1] * inv_keep) : 0.0f;
        ov[2] = (r0.z >= thresh) ? (xv[2] * inv_keep) : 0.0f; ov[3] = (r0.w >= thresh) ? (xv[3] * inv_keep) : 0.0f;
        if constexpr (VEC == 8) {
            const uint4 r1 = philox4x32_10(c0, c1 | 0x80000000u, off_lo, off_hi, seed);
            ov[4] = (r1.x >= thresh) ? (xv[4] * inv_keep) : 0.0f; ov[5] = (r1.y >= thresh) ? (xv[5] * inv_keep) : 0.0f;
            ov[6] = (r1.z >= thresh) ? (xv[6] * inv_keep) : 0.0f; ov[7] = (r1.w >= thresh) ? (xv[7] * inv_keep) : 0.0f;
        }
        VecTraits<T>::store128(Out + v * VEC, ov);
    }
    for (int64_t idx = n_vec * VEC + tid; idx < N; idx += stride) {
        const uint32_t rv = philox_lane(static_cast<uint64_t>(idx / VEC), static_cast<int>(idx % VEC), off_lo, off_hi, seed);
        Out[idx] = VecTraits<T>::from_f32((rv >= thresh) ? (VecTraits<T>::to_f32(X[idx]) * inv_keep) : 0.0f);
    }
}

template <typename T, bool HAS_DX, bool HAS_XD>
__global__ __launch_bounds__(256, 4)
void muse_philox_dropout_bwd_add_kernel(T* __restrict__ dX_base, const T* __restrict__ dX_lora, const T* __restrict__ X_in, T* __restrict__ X_drop, int64_t N, uint32_t thresh, float inv_keep, uint64_t seed, uint64_t offset, bool vec128) {
    constexpr int VEC = VecTraits<T>::VEC;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint32_t off_lo = static_cast<uint32_t>(offset), off_hi = static_cast<uint32_t>(offset >> 32);
    const int64_t n_vec = vec128 ? (N / VEC) : 0;

    for (int64_t v = tid; v < n_vec; v += stride) {
        const uint32_t c0 = static_cast<uint32_t>(v), c1 = static_cast<uint32_t>(static_cast<uint64_t>(v) >> 32) & 0x7FFFFFFFu;
        const uint4 r0 = philox4x32_10(c0, c1, off_lo, off_hi, seed);
        float m[VEC];
        m[0] = (r0.x >= thresh) ? inv_keep : 0.0f; m[1] = (r0.y >= thresh) ? inv_keep : 0.0f;
        m[2] = (r0.z >= thresh) ? inv_keep : 0.0f; m[3] = (r0.w >= thresh) ? inv_keep : 0.0f;
        if constexpr (VEC == 8) {
            const uint4 r1 = philox4x32_10(c0, c1 | 0x80000000u, off_lo, off_hi, seed);
            m[4] = (r1.x >= thresh) ? inv_keep : 0.0f; m[5] = (r1.y >= thresh) ? inv_keep : 0.0f;
            m[6] = (r1.z >= thresh) ? inv_keep : 0.0f; m[7] = (r1.w >= thresh) ? inv_keep : 0.0f;
        }
        if constexpr (HAS_DX) {
            float db[VEC], dl[VEC];
            VecTraits<T>::load128(dX_base + v * VEC, db);
            VecTraits<T>::load128(dX_lora + v * VEC, dl);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) db[i] = fmaf(dl[i], m[i], db[i]);
            VecTraits<T>::store128(dX_base + v * VEC, db);
        }
        if constexpr (HAS_XD) {
            float xv[VEC], xd[VEC];
            VecTraits<T>::load128(X_in + v * VEC, xv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) xd[i] = xv[i] * m[i];
            VecTraits<T>::store128(X_drop + v * VEC, xd);
        }
    }
    for (int64_t idx = n_vec * VEC + tid; idx < N; idx += stride) {
        const uint32_t rv = philox_lane(static_cast<uint64_t>(idx / VEC), static_cast<int>(idx % VEC), off_lo, off_hi, seed);
        const float mv = (rv >= thresh) ? inv_keep : 0.0f;
        if constexpr (HAS_DX) dX_base[idx] = VecTraits<T>::from_f32(fmaf(VecTraits<T>::to_f32(dX_lora[idx]), mv, VecTraits<T>::to_f32(dX_base[idx])));
        if constexpr (HAS_XD) X_drop[idx] = VecTraits<T>::from_f32(VecTraits<T>::to_f32(X_in[idx]) * mv);
    }
}

// ============================================================================
// Typed Launchers
// ============================================================================
template <typename T>
std::vector<torch::Tensor> launch_rmsnorm_fwd(torch::Tensor x, c10::optional<torch::Tensor> w_opt, float eps, float off) {
    const int64_t M = x.size(0), D = x.size(1);
    auto y = torch::empty_like(x);
    auto rstd = torch::empty({M}, x.options().dtype(torch::kFloat32));
    if (M == 0) return {y, rstd};
    const bool has_w = w_opt.has_value() && w_opt->defined();
    const T* xp = typed_cptr<T>(x); const T* wp = has_w ? typed_cptr<T>(*w_opt) : nullptr; T* yp = typed_ptr<T>(y);
    const bool v128 = (D % VecTraits<T>::VEC == 0) && is_aligned_16(xp) && is_aligned_16(yp) && (!has_w || is_aligned_16(wp));
    const int grid = clamp_grid(M, 132 * 4);
    auto st = at::cuda::getCurrentCUDAStream();
    if (D <= 2048) {
        if (has_w) muse_rmsnorm_fwd_kernel<T, true, 256><<<grid, 256, 0, st>>>(xp, wp, yp, rstd.data_ptr<float>(), M, D, eps, off, v128);
        else muse_rmsnorm_fwd_kernel<T, false, 256><<<grid, 256, 0, st>>>(xp, nullptr, yp, rstd.data_ptr<float>(), M, D, eps, off, v128);
    } else {
        if (has_w) muse_rmsnorm_fwd_kernel<T, true, 512><<<grid, 512, 0, st>>>(xp, wp, yp, rstd.data_ptr<float>(), M, D, eps, off, v128);
        else muse_rmsnorm_fwd_kernel<T, false, 512><<<grid, 512, 0, st>>>(xp, nullptr, yp, rstd.data_ptr<float>(), M, D, eps, off, v128);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y, rstd};
}

template <typename T>
std::vector<torch::Tensor> launch_rmsnorm_bwd(torch::Tensor dy, torch::Tensor x, c10::optional<torch::Tensor> w_opt, torch::Tensor rstd, float off, bool need_dw) {
    const int64_t M = x.size(0), D = x.size(1);
    const bool has_w = w_opt.has_value() && w_opt->defined();
    auto dx = torch::empty_like(x);
    auto dw = (has_w && need_dw) ? torch::zeros({D}, w_opt->options()) : torch::empty({0}, x.options());
    if (M == 0) return {dx, dw};
    const int grid = clamp_grid(M, 132 * 2);
    auto part = (has_w && need_dw) ? torch::empty({grid, D}, x.options().dtype(torch::kFloat32)) : torch::empty({0}, x.options().dtype(torch::kFloat32));
    const T* dyp = typed_cptr<T>(dy); const T* xp = typed_cptr<T>(x); const T* wp = has_w ? typed_cptr<T>(*w_opt) : nullptr; T* dxp = typed_ptr<T>(dx);
    const bool v128 = (D % VecTraits<T>::VEC == 0) && is_aligned_16(dyp) && is_aligned_16(xp) && is_aligned_16(dxp) && (!has_w || is_aligned_16(wp));
    float* pp = (has_w && need_dw) ? part.data_ptr<float>() : nullptr;
    auto st = at::cuda::getCurrentCUDAStream();
    if (D <= 2048) {
        if (has_w) muse_rmsnorm_bwd_kernel<T, true, 256><<<grid, 256, 0, st>>>(dyp, xp, wp, rstd.data_ptr<float>(), dxp, pp, M, D, off, need_dw, v128);
        else muse_rmsnorm_bwd_kernel<T, false, 256><<<grid, 256, 0, st>>>(dyp, xp, nullptr, rstd.data_ptr<float>(), dxp, nullptr, M, D, off, false, v128);
    } else {
        if (has_w) muse_rmsnorm_bwd_kernel<T, true, 512><<<grid, 512, 0, st>>>(dyp, xp, wp, rstd.data_ptr<float>(), dxp, pp, M, D, off, need_dw, v128);
        else muse_rmsnorm_bwd_kernel<T, false, 512><<<grid, 512, 0, st>>>(dyp, xp, nullptr, rstd.data_ptr<float>(), dxp, nullptr, M, D, off, false, v128);
    }
    if (has_w && need_dw) deterministic_dw_reduce_kernel<T><<<static_cast<int>((D + 255) / 256), 256, 0, st>>>(pp, typed_ptr<T>(dw), grid, D);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx, dw};
}

template <typename T>
std::vector<torch::Tensor> launch_post_pre_fwd(torch::Tensor sub, torch::Tensor res, torch::Tensor wp, c10::optional<torch::Tensor> wq_opt, float ep, float eq, float off) {
    const int64_t M = sub.size(0), D = sub.size(1);
    const bool has_pre = wq_opt.has_value() && wq_opt->defined();
    auto hn = torch::empty_like(sub);
    auto yp = has_pre ? torch::empty_like(sub) : torch::empty({0}, sub.options());
    auto rp = torch::empty({M}, sub.options().dtype(torch::kFloat32));
    auto rq = has_pre ? torch::empty({M}, sub.options().dtype(torch::kFloat32)) : torch::empty({0}, sub.options().dtype(torch::kFloat32));
    if (M == 0) return {hn, yp, rp, rq};
    const T* sp = typed_cptr<T>(sub); const T* rsp = typed_cptr<T>(res); const T* wpp = typed_cptr<T>(wp);
    const T* wqp = has_pre ? typed_cptr<T>(*wq_opt) : nullptr; T* hnp = typed_ptr<T>(hn); T* ypp = has_pre ? typed_ptr<T>(yp) : nullptr;
    const bool v128 = (D % VecTraits<T>::VEC == 0) && is_aligned_16(sp) && is_aligned_16(rsp) && is_aligned_16(wpp) && is_aligned_16(hnp) && (!has_pre || (is_aligned_16(wqp) && is_aligned_16(ypp)));
    const int grid = clamp_grid(M, 132 * 4);
    auto st = at::cuda::getCurrentCUDAStream();
    if (D <= 2048) {
        if (has_pre) muse_post_norm_res_pre_norm_fwd_kernel<T, true, 256><<<grid, 256, 0, st>>>(sp, rsp, wpp, wqp, hnp, ypp, rp.data_ptr<float>(), rq.data_ptr<float>(), M, D, ep, eq, off, v128);
        else muse_post_norm_res_pre_norm_fwd_kernel<T, false, 256><<<grid, 256, 0, st>>>(sp, rsp, wpp, nullptr, hnp, nullptr, rp.data_ptr<float>(), nullptr, M, D, ep, eq, off, v128);
    } else {
        if (has_pre) muse_post_norm_res_pre_norm_fwd_kernel<T, true, 512><<<grid, 512, 0, st>>>(sp, rsp, wpp, wqp, hnp, ypp, rp.data_ptr<float>(), rq.data_ptr<float>(), M, D, ep, eq, off, v128);
        else muse_post_norm_res_pre_norm_fwd_kernel<T, false, 512><<<grid, 512, 0, st>>>(sp, rsp, wpp, nullptr, hnp, nullptr, rp.data_ptr<float>(), nullptr, M, D, ep, eq, off, v128);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {hn, yp, rp, rq};
}

template <typename T>
std::vector<torch::Tensor> launch_post_pre_bwd(
    torch::Tensor dh, c10::optional<torch::Tensor> dy_opt, torch::Tensor sub, torch::Tensor hn,
    torch::Tensor wp, c10::optional<torch::Tensor> wq_opt, torch::Tensor rp, c10::optional<torch::Tensor> rq_opt,
    float off, bool need_wp, bool need_wq
) {
    const int64_t M = sub.size(0), D = sub.size(1);
    const bool has_pre = dy_opt.has_value() && dy_opt->defined() && wq_opt.has_value() && wq_opt->defined();
    auto dr = torch::empty_like(sub);
    auto ds = torch::empty_like(sub);
    auto dwp = need_wp ? torch::zeros({D}, wp.options()) : torch::empty({0}, sub.options());
    auto dwq = (has_pre && need_wq) ? torch::zeros({D}, wq_opt->options()) : torch::empty({0}, sub.options());
    if (M == 0) return {dr, ds, dwp, dwq};
    const int grid = clamp_grid(M, 132 * 2);
    auto pp_t = need_wp ? torch::empty({grid, D}, sub.options().dtype(torch::kFloat32)) : torch::empty({0}, sub.options().dtype(torch::kFloat32));
    auto pq_t = (has_pre && need_wq) ? torch::empty({grid, D}, sub.options().dtype(torch::kFloat32)) : torch::empty({0}, sub.options().dtype(torch::kFloat32));
    const T* dhp = typed_cptr<T>(dh); const T* dyp = has_pre ? typed_cptr<T>(*dy_opt) : nullptr;
    const T* sp = typed_cptr<T>(sub); const T* hnp = typed_cptr<T>(hn);
    const T* wpp = typed_cptr<T>(wp); const T* wqp = has_pre ? typed_cptr<T>(*wq_opt) : nullptr;
    T* drp = typed_ptr<T>(dr); T* dsp = typed_ptr<T>(ds);
    const bool v128 = (D % VecTraits<T>::VEC == 0) && is_aligned_16(dhp) && is_aligned_16(sp) && is_aligned_16(hnp) && is_aligned_16(wpp) && is_aligned_16(drp) && is_aligned_16(dsp) && (!has_pre || (is_aligned_16(dyp) && is_aligned_16(wqp)));
    float* pp = need_wp ? pp_t.data_ptr<float>() : nullptr;
    float* pq = (has_pre && need_wq) ? pq_t.data_ptr<float>() : nullptr;
    const float* rqp = has_pre ? rq_opt->data_ptr<float>() : nullptr;
    auto st = at::cuda::getCurrentCUDAStream();
    if (D <= 2048) {
        if (has_pre) muse_post_norm_res_pre_norm_bwd_kernel<T, true, 256><<<grid, 256, 0, st>>>(dhp, dyp, sp, hnp, wpp, wqp, rp.data_ptr<float>(), rqp, drp, dsp, pp, pq, M, D, off, need_wp, need_wq, v128);
        else muse_post_norm_res_pre_norm_bwd_kernel<T, false, 256><<<grid, 256, 0, st>>>(dhp, nullptr, sp, hnp, wpp, nullptr, rp.data_ptr<float>(), nullptr, drp, dsp, pp, nullptr, M, D, off, need_wp, false, v128);
    } else {
        if (has_pre) muse_post_norm_res_pre_norm_bwd_kernel<T, true, 512><<<grid, 512, 0, st>>>(dhp, dyp, sp, hnp, wpp, wqp, rp.data_ptr<float>(), rqp, drp, dsp, pp, pq, M, D, off, need_wp, need_wq, v128);
        else muse_post_norm_res_pre_norm_bwd_kernel<T, false, 512><<<grid, 512, 0, st>>>(dhp, nullptr, sp, hnp, wpp, nullptr, rp.data_ptr<float>(), nullptr, drp, dsp, pp, nullptr, M, D, off, need_wp, false, v128);
    }
    const int rgrid = static_cast<int>((D + 255) / 256);
    if (need_wp) deterministic_dw_reduce_kernel<T><<<rgrid, 256, 0, st>>>(pp, typed_ptr<T>(dwp), grid, D);
    if (has_pre && need_wq) deterministic_dw_reduce_kernel<T><<<rgrid, 256, 0, st>>>(pq, typed_ptr<T>(dwq), grid, D);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dr, ds, dwp, dwq};
}

template <typename T>
std::vector<torch::Tensor> launch_qknorm_rope_fwd(torch::Tensor q, torch::Tensor k, c10::optional<torch::Tensor> cos_opt, c10::optional<torch::Tensor> sin_opt, float eps, float scale) {
    const int64_t B = q.size(0), S = q.size(1), Hq = q.size(2), D = q.size(3), Hkv = k.size(2);
    auto qo = torch::empty({B, S, Hq, D}, q.options()); auto ko = torch::empty({B, S, Hkv, D}, k.options());
    auto rq = torch::empty({B * S * Hq}, q.options().dtype(torch::kFloat32)); auto rk = torch::empty({B * S * Hkv}, k.options().dtype(torch::kFloat32));
    if (B == 0 || S == 0) return {qo, ko, rq, rk};
    const bool has_r = cos_opt.has_value() && cos_opt->defined() && sin_opt.has_value() && sin_opt->defined();
    const int grid = clamp_grid((B * S * (Hq + Hkv) + 3) / 4, 132 * 8);
    auto st = at::cuda::getCurrentCUDAStream();
    if (has_r) {
        muse_qknorm_rope_bshd_fwd_kernel<T, true><<<grid, 128, 0, st>>>(
            typed_cptr<T>(q), typed_cptr<T>(k), typed_cptr<T>(*cos_opt), typed_cptr<T>(*sin_opt),
            typed_ptr<T>(qo), typed_ptr<T>(ko), rq.data_ptr<float>(), rk.data_ptr<float>(),
            B, S, Hq, Hkv, D, q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
            cos_opt->size(0) == 1 ? 0 : cos_opt->stride(0), cos_opt->stride(1), eps, scale);
    } else {
        muse_qknorm_rope_bshd_fwd_kernel<T, false><<<grid, 128, 0, st>>>(
            typed_cptr<T>(q), typed_cptr<T>(k), nullptr, nullptr,
            typed_ptr<T>(qo), typed_ptr<T>(ko), rq.data_ptr<float>(), rk.data_ptr<float>(),
            B, S, Hq, Hkv, D, q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2), 0, 0, eps, scale);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {qo, ko, rq, rk};
}

template <typename T>
std::vector<torch::Tensor> launch_qknorm_rope_bwd(torch::Tensor dq, torch::Tensor dk, torch::Tensor qi, torch::Tensor ki, torch::Tensor rq, torch::Tensor rk, c10::optional<torch::Tensor> cos_opt, c10::optional<torch::Tensor> sin_opt, float scale) {
    const int64_t B = qi.size(0), S = qi.size(1), Hq = qi.size(2), D = qi.size(3), Hkv = ki.size(2);
    auto dqi = torch::empty({B, S, Hq, D}, qi.options()); auto dki = torch::empty({B, S, Hkv, D}, ki.options());
    if (B == 0 || S == 0) return {dqi, dki};
    const bool has_r = cos_opt.has_value() && cos_opt->defined() && sin_opt.has_value() && sin_opt->defined();
    const int grid = clamp_grid((B * S * (Hq + Hkv) + 3) / 4, 132 * 8);
    auto st = at::cuda::getCurrentCUDAStream();
    if (has_r) {
        muse_qknorm_rope_bshd_bwd_kernel<T, true><<<grid, 128, 0, st>>>(
            typed_cptr<T>(dq), typed_cptr<T>(dk), typed_cptr<T>(qi), typed_cptr<T>(ki), rq.data_ptr<float>(), rk.data_ptr<float>(),
            typed_cptr<T>(*cos_opt), typed_cptr<T>(*sin_opt), typed_ptr<T>(dqi), typed_ptr<T>(dki),
            B, S, Hq, Hkv, D, qi.stride(0), qi.stride(1), qi.stride(2), ki.stride(0), ki.stride(1), ki.stride(2),
            cos_opt->size(0) == 1 ? 0 : cos_opt->stride(0), cos_opt->stride(1), scale);
    } else {
        muse_qknorm_rope_bshd_bwd_kernel<T, false><<<grid, 128, 0, st>>>(
            typed_cptr<T>(dq), typed_cptr<T>(dk), typed_cptr<T>(qi), typed_cptr<T>(ki), rq.data_ptr<float>(), rk.data_ptr<float>(),
            nullptr, nullptr, typed_ptr<T>(dqi), typed_ptr<T>(dki),
            B, S, Hq, Hkv, D, qi.stride(0), qi.stride(1), qi.stride(2), ki.stride(0), ki.stride(1), ki.stride(2), 0, 0, scale);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dqi, dki};
}

template <typename T>
torch::Tensor launch_gate_mul_fwd(torch::Tensor a, torch::Tensor g) {
    auto out = torch::empty_like(a); const int64_t N = a.numel(); if (N == 0) return out;
    const T* ap = typed_cptr<T>(a); const T* gp = typed_cptr<T>(g); T* op = typed_ptr<T>(out);
    const bool v128 = is_aligned_16(ap) && is_aligned_16(gp) && is_aligned_16(op);
    const int grid = clamp_grid(((v128 ? (N + VecTraits<T>::VEC - 1) / VecTraits<T>::VEC : N) + 255) / 256, 132 * 8);
    muse_gate_sigmoid_mul_fwd_kernel<T><<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(ap, gp, op, N, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return out;
}

template <typename T>
std::vector<torch::Tensor> launch_gate_mul_bwd(torch::Tensor dout, torch::Tensor a, torch::Tensor g) {
    auto da = torch::empty_like(a); auto dg = torch::empty_like(g); const int64_t N = a.numel(); if (N == 0) return {da, dg};
    const T* dop = typed_cptr<T>(dout); const T* ap = typed_cptr<T>(a); const T* gp = typed_cptr<T>(g); T* dap = typed_ptr<T>(da); T* dgp = typed_ptr<T>(dg);
    const bool v128 = is_aligned_16(dop) && is_aligned_16(ap) && is_aligned_16(gp) && is_aligned_16(dap) && is_aligned_16(dgp);
    const int grid = clamp_grid(((v128 ? (N + VecTraits<T>::VEC - 1) / VecTraits<T>::VEC : N) + 255) / 256, 132 * 8);
    muse_gate_sigmoid_mul_bwd_kernel<T><<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(dop, ap, gp, dap, dgp, N, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return {da, dg};
}

template <typename T>
torch::Tensor launch_swiglu_fwd(torch::Tensor gu) {
    const int64_t rows = gu.size(0), M = gu.size(1) >> 1; auto out = torch::empty({rows, M}, gu.options());
    if (rows == 0 || M == 0) return out;
    const T* gp = typed_cptr<T>(gu); T* op = typed_ptr<T>(out);
    const bool v128 = (M % VecTraits<T>::VEC == 0) && is_aligned_16(gp) && is_aligned_16(op);
    const int grid = clamp_grid(((v128 ? rows * (M / VecTraits<T>::VEC) : rows * M) + 255) / 256, 132 * 8);
    muse_packed_swiglu_fwd_kernel<T><<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(gp, op, rows, M, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return out;
}

template <typename T>
torch::Tensor launch_swiglu_bwd(torch::Tensor dout, torch::Tensor gu) {
    const int64_t rows = gu.size(0), M = gu.size(1) >> 1; auto dgu = torch::empty_like(gu);
    if (rows == 0 || M == 0) return dgu;
    const T* dop = typed_cptr<T>(dout); const T* gp = typed_cptr<T>(gu); T* dgp = typed_ptr<T>(dgu);
    const bool v128 = (M % VecTraits<T>::VEC == 0) && is_aligned_16(dop) && is_aligned_16(gp) && is_aligned_16(dgp);
    const int grid = clamp_grid(((v128 ? rows * (M / VecTraits<T>::VEC) : rows * M) + 255) / 256, 132 * 8);
    muse_packed_swiglu_bwd_kernel<T><<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(dop, gp, dgp, rows, M, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return dgu;
}

template <typename T>
void launch_softcap_ce(torch::Tensor logits, torch::Tensor labels, torch::Tensor loss_o, torch::Tensor valid_o, torch::Tensor corr_o, int64_t ign, float scale, float cap, bool has_cap, bool wr_g) {
    const int64_t M = logits.size(0), V = logits.size(1);
    if (M == 0 || V == 0) return;
    T* lp = typed_ptr<T>(logits);
    const bool v128 = (V % VecTraits<T>::VEC == 0) && is_aligned_16(lp);
    const float inv_cap = has_cap ? (1.0f / cap) : 0.0f;
    const int grid = clamp_grid(M, 132 * 4);
    auto st = at::cuda::getCurrentCUDAStream();
    if (has_cap && wr_g) muse_softcap_ce_inplace_kernel<T, true, true><<<grid, 256, 0, st>>>(lp, labels.data_ptr<int64_t>(), loss_o.data_ptr<float>(), valid_o.data_ptr<int64_t>(), corr_o.data_ptr<int64_t>(), M, V, ign, scale, cap, inv_cap, v128);
    else if (has_cap) muse_softcap_ce_inplace_kernel<T, true, false><<<grid, 256, 0, st>>>(lp, labels.data_ptr<int64_t>(), loss_o.data_ptr<float>(), valid_o.data_ptr<int64_t>(), corr_o.data_ptr<int64_t>(), M, V, ign, scale, cap, inv_cap, v128);
    else if (wr_g) muse_softcap_ce_inplace_kernel<T, false, true><<<grid, 256, 0, st>>>(lp, labels.data_ptr<int64_t>(), loss_o.data_ptr<float>(), valid_o.data_ptr<int64_t>(), corr_o.data_ptr<int64_t>(), M, V, ign, scale, cap, inv_cap, v128);
    else muse_softcap_ce_inplace_kernel<T, false, false><<<grid, 256, 0, st>>>(lp, labels.data_ptr<int64_t>(), loss_o.data_ptr<float>(), valid_o.data_ptr<int64_t>(), corr_o.data_ptr<int64_t>(), M, V, ign, scale, cap, inv_cap, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T>
std::tuple<torch::Tensor, int64_t, int64_t> launch_philox_fwd(torch::Tensor x, double p) {
    TORCH_CHECK(x.is_contiguous() && p >= 0.0 && p < 1.0, "contiguous x and p in [0, 1) required");
    const int64_t N = x.numel(); auto out = torch::empty_like(x);
    auto gen = at::check_generator<at::CUDAGeneratorImpl>(at::cuda::detail::getDefaultCUDAGenerator(x.get_device()));
    uint64_t seed = 0, offset = 0;
    { std::lock_guard<std::mutex> lock(gen->mutex_); seed = gen->current_seed(); offset = gen->get_offset(); gen->set_offset(offset + 4); }
    if (N == 0) return std::make_tuple(out, static_cast<int64_t>(seed), static_cast<int64_t>(offset));
    const uint32_t th = (p <= 0.0) ? 0u : static_cast<uint32_t>(p * 4294967296.0);
    const T* xp = typed_cptr<T>(x); T* op = typed_ptr<T>(out);
    const bool v128 = is_aligned_16(xp) && is_aligned_16(op);
    const int grid = clamp_grid(((v128 ? (N + VecTraits<T>::VEC - 1) / VecTraits<T>::VEC : N) + 255) / 256, 132 * 8);
    muse_philox_dropout_fwd_kernel<T><<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(xp, op, N, th, static_cast<float>(1.0 / (1.0 - p)), seed, offset, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(out, static_cast<int64_t>(seed), static_cast<int64_t>(offset));
}

template <typename T>
void launch_philox_bwd_add(c10::optional<torch::Tensor> db_o, c10::optional<torch::Tensor> dl_o, c10::optional<torch::Tensor> xi_o, c10::optional<torch::Tensor> xd_o, double p, uint64_t seed, uint64_t offset) {
    const bool has_dx = db_o.has_value() && dl_o.has_value(), has_xd = xi_o.has_value() && xd_o.has_value();
    if (!has_dx && !has_xd) return;
    const int64_t N = has_dx ? db_o->numel() : xi_o->numel();
    if (N == 0) return;
    T* db = has_dx ? typed_ptr<T>(*db_o) : nullptr; const T* dl = has_dx ? typed_cptr<T>(*dl_o) : nullptr;
    const T* xi = has_xd ? typed_cptr<T>(*xi_o) : nullptr; T* xd = has_xd ? typed_ptr<T>(*xd_o) : nullptr;
    const bool v128 = (!has_dx || (is_aligned_16(db) && is_aligned_16(dl))) && (!has_xd || (is_aligned_16(xi) && is_aligned_16(xd)));
    const uint32_t th = (p <= 0.0) ? 0u : static_cast<uint32_t>(p * 4294967296.0);
    const float ik = static_cast<float>(1.0 / (1.0 - p));
    const int grid = clamp_grid(((v128 ? (N + VecTraits<T>::VEC - 1) / VecTraits<T>::VEC : N) + 255) / 256, 132 * 8);
    auto st = at::cuda::getCurrentCUDAStream();
    if (has_dx && has_xd) muse_philox_dropout_bwd_add_kernel<T, true, true><<<grid, 256, 0, st>>>(db, dl, xi, xd, N, th, ik, seed, offset, v128);
    else if (has_dx) muse_philox_dropout_bwd_add_kernel<T, true, false><<<grid, 256, 0, st>>>(db, dl, xi, xd, N, th, ik, seed, offset, v128);
    else muse_philox_dropout_bwd_add_kernel<T, false, true><<<grid, 256, 0, st>>>(db, dl, xi, xd, N, th, ik, seed, offset, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

#define DISPATCH_MUSE(TENSOR, FUNC, ...) \
    if ((TENSOR).scalar_type() == torch::kBFloat16) return FUNC<__nv_bfloat16>(__VA_ARGS__); \
    else if ((TENSOR).scalar_type() == torch::kHalf) return FUNC<__half>(__VA_ARGS__); \
    return FUNC<float>(__VA_ARGS__)

std::vector<torch::Tensor> muse_rmsnorm_fwd_cuda(torch::Tensor x, c10::optional<torch::Tensor> w, double eps, double off) { c10::cuda::CUDAGuard g(x.device()); DISPATCH_MUSE(x, launch_rmsnorm_fwd, x, w, static_cast<float>(eps), static_cast<float>(off)); }
std::vector<torch::Tensor> muse_rmsnorm_bwd_cuda(torch::Tensor dy, torch::Tensor x, c10::optional<torch::Tensor> w, torch::Tensor rstd, double off, bool need_dw) { c10::cuda::CUDAGuard g(x.device()); DISPATCH_MUSE(x, launch_rmsnorm_bwd, dy, x, w, rstd, static_cast<float>(off), need_dw); }
std::vector<torch::Tensor> muse_post_norm_res_pre_norm_fwd_cuda(torch::Tensor sub, torch::Tensor res, torch::Tensor wp, c10::optional<torch::Tensor> wq, double ep, double eq, double off) { c10::cuda::CUDAGuard g(sub.device()); DISPATCH_MUSE(sub, launch_post_pre_fwd, sub, res, wp, wq, static_cast<float>(ep), static_cast<float>(eq), static_cast<float>(off)); }
std::vector<torch::Tensor> muse_post_norm_res_pre_norm_bwd_cuda(torch::Tensor dh, c10::optional<torch::Tensor> dy, torch::Tensor sub, torch::Tensor hn, torch::Tensor wp, c10::optional<torch::Tensor> wq, torch::Tensor rp, c10::optional<torch::Tensor> rq, double off, bool need_wp, bool need_wq) { c10::cuda::CUDAGuard g(sub.device()); DISPATCH_MUSE(sub, launch_post_pre_bwd, dh, dy, sub, hn, wp, wq, rp, rq, static_cast<float>(off), need_wp, need_wq); }
std::vector<torch::Tensor> muse_qknorm_rope_bshd_fwd_cuda(torch::Tensor q, torch::Tensor k, c10::optional<torch::Tensor> cos, c10::optional<torch::Tensor> sin, double eps, double scale) { c10::cuda::CUDAGuard g(q.device()); DISPATCH_MUSE(q, launch_qknorm_rope_fwd, q, k, cos, sin, static_cast<float>(eps), static_cast<float>(scale)); }
std::vector<torch::Tensor> muse_qknorm_rope_bshd_bwd_cuda(torch::Tensor dq, torch::Tensor dk, torch::Tensor qi, torch::Tensor ki, torch::Tensor rq, torch::Tensor rk, c10::optional<torch::Tensor> cos, c10::optional<torch::Tensor> sin, double scale) { c10::cuda::CUDAGuard g(qi.device()); DISPATCH_MUSE(qi, launch_qknorm_rope_bwd, dq, dk, qi, ki, rq, rk, cos, sin, static_cast<float>(scale)); }
torch::Tensor muse_gate_sigmoid_mul_fwd_cuda(torch::Tensor a, torch::Tensor g) { c10::cuda::CUDAGuard grd(a.device()); DISPATCH_MUSE(a, launch_gate_mul_fwd, a, g); }
std::vector<torch::Tensor> muse_gate_sigmoid_mul_bwd_cuda(torch::Tensor dout, torch::Tensor a, torch::Tensor g) { c10::cuda::CUDAGuard grd(a.device()); DISPATCH_MUSE(a, launch_gate_mul_bwd, dout, a, g); }
torch::Tensor muse_packed_swiglu_fwd_cuda(torch::Tensor gu) { c10::cuda::CUDAGuard g(gu.device()); DISPATCH_MUSE(gu, launch_swiglu_fwd, gu); }
torch::Tensor muse_packed_swiglu_bwd_cuda(torch::Tensor dout, torch::Tensor gu) { c10::cuda::CUDAGuard g(gu.device()); DISPATCH_MUSE(gu, launch_swiglu_bwd, dout, gu); }
void muse_softcap_ce_inplace_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor lo, torch::Tensor vo, torch::Tensor co, int64_t ign, double scale, double cap, bool has_cap, bool wr_g) {
    c10::cuda::CUDAGuard g(logits.device());
    if (logits.scalar_type() == torch::kBFloat16) launch_softcap_ce<__nv_bfloat16>(logits, labels, lo, vo, co, ign, static_cast<float>(scale), static_cast<float>(cap), has_cap, wr_g);
    else if (logits.scalar_type() == torch::kHalf) launch_softcap_ce<__half>(logits, labels, lo, vo, co, ign, static_cast<float>(scale), static_cast<float>(cap), has_cap, wr_g);
    else launch_softcap_ce<float>(logits, labels, lo, vo, co, ign, static_cast<float>(scale), static_cast<float>(cap), has_cap, wr_g);
}
std::tuple<torch::Tensor, int64_t, int64_t> muse_philox_dropout_fwd_cuda(torch::Tensor x, double p) { c10::cuda::CUDAGuard g(x.device()); DISPATCH_MUSE(x, launch_philox_fwd, x, p); }
void muse_philox_dropout_bwd_add_cuda(c10::optional<torch::Tensor> db, c10::optional<torch::Tensor> dl, c10::optional<torch::Tensor> xi, c10::optional<torch::Tensor> xd, double p, int64_t seed, int64_t off) {
    const bool has_dx = db.has_value() && dl.has_value(), has_xd = xi.has_value() && xd.has_value();
    if (!has_dx && !has_xd) return;
    const torch::Tensor& ref = has_dx ? *db : *xi;
    c10::cuda::CUDAGuard g(ref.device());
    if (ref.scalar_type() == torch::kBFloat16) launch_philox_bwd_add<__nv_bfloat16>(db, dl, xi, xd, p, static_cast<uint64_t>(seed), static_cast<uint64_t>(off));
    else if (ref.scalar_type() == torch::kHalf) launch_philox_bwd_add<__half>(db, dl, xi, xd, p, static_cast<uint64_t>(seed), static_cast<uint64_t>(off));
    else launch_philox_bwd_add<float>(db, dl, xi, xd, p, static_cast<uint64_t>(seed), static_cast<uint64_t>(off));
}

void muse_set_l2_persist_cuda(torch::Tensor buf) {
    c10::cuda::CUDAGuard g(buf.device());
    const int dev = buf.get_device();
    int max_persist = 0;
    if (cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev) != cudaSuccess || max_persist <= 0) return;
    const size_t nbytes = static_cast<size_t>(buf.numel()) * static_cast<size_t>(buf.element_size());
    const size_t win = nbytes < static_cast<size_t>(max_persist) ? nbytes : static_cast<size_t>(max_persist);
    if (win == 0) return;
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, win);
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = buf.data_ptr();
    attr.accessPolicyWindow.num_bytes = win;
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    cudaStreamSetAttribute(at::cuda::getCurrentCUDAStream(), cudaStreamAttributeAccessPolicyWindow, &attr);
}

void muse_reset_l2_persist_cuda(int64_t device_index) {
    c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(device_index));
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.num_bytes = 0;
    cudaStreamSetAttribute(at::cuda::getCurrentCUDAStream(), cudaStreamAttributeAccessPolicyWindow, &attr);
}
"""


def is_hopper_cuda(device: torch.device | None = None) -> bool:
    """True when ``device`` (or current CUDA device) is SM 9.x Hopper."""
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major == 9


def get_muse_ptx_module() -> Any:
    """Compile once and return the Hopper sm_90a Muse CUDA module; raises loud on Hopper failure, None off Hopper."""
    global _ext_module
    if not is_hopper_cuda():
        return None
    if _ext_module is not None:
        return _ext_module
    with _ext_lock:
        if _ext_module is not None:
            return _ext_module
        sig = hashlib.sha256((_MUSE_CPP_SRC + _MUSE_CUDA_SRC).encode("utf-8")).hexdigest()[:12]
        _ext_module = load_inline(
            name=f"halo_muse_sm90_ptx_{sig}",
            cpp_sources=_MUSE_CPP_SRC,
            cuda_sources=_MUSE_CUDA_SRC,
            functions=[
                "muse_rmsnorm_fwd_cuda",
                "muse_rmsnorm_bwd_cuda",
                "muse_post_norm_res_pre_norm_fwd_cuda",
                "muse_post_norm_res_pre_norm_bwd_cuda",
                "muse_qknorm_rope_bshd_fwd_cuda",
                "muse_qknorm_rope_bshd_bwd_cuda",
                "muse_gate_sigmoid_mul_fwd_cuda",
                "muse_gate_sigmoid_mul_bwd_cuda",
                "muse_packed_swiglu_fwd_cuda",
                "muse_packed_swiglu_bwd_cuda",
                "muse_softcap_ce_inplace_cuda",
                "muse_philox_dropout_fwd_cuda",
                "muse_philox_dropout_bwd_add_cuda",
                "muse_set_l2_persist_cuda",
                "muse_reset_l2_persist_cuda",
            ],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-O3", "--expt-relaxed-constexpr"],
            verbose=False,
        )
        return _ext_module


def _zero_scalar(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    scalar = _zero_scalars.get(key)
    if scalar is None:
        scalar = torch.zeros((1, 1), device=device, dtype=dtype)
        _zero_scalars[key] = scalar
    return scalar


def scaled_mm(a: torch.Tensor, b: torch.Tensor, scale: float, out: torch.Tensor | None = None) -> torch.Tensor:
    """Compute ``scale * (a @ b)`` in one cuBLAS launch via Tensor Core epilogue ``alpha=scale, beta=0``."""
    if out is None:
        if scale == 1.0:
            return torch.mm(a, b)
        out = torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=a.dtype)
    if scale == 1.0:
        torch.mm(a, b, out=out)
        return out
    torch.addmm(_zero_scalar(a.device, a.dtype), a, b, beta=0.0, alpha=scale, out=out)
    return out


class _MuseRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, weight: torch.Tensor | None, eps: float, weight_offset: float
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        w_c = weight.contiguous() if weight is not None else None
        y, rstd = get_muse_ptx_module().muse_rmsnorm_fwd_cuda(x_2d, w_c, eps, weight_offset)
        ctx.save_for_backward(x_2d, w_c, rstd)
        ctx.orig_shape = orig_shape
        ctx.weight_offset = weight_offset
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        x_2d, w_c, rstd = ctx.saved_tensors
        dy_2d = dy.reshape(-1, dy.shape[-1]).contiguous()
        need_dw = w_c is not None and bool(ctx.needs_input_grad[1])
        dx, dw = get_muse_ptx_module().muse_rmsnorm_bwd_cuda(dy_2d, x_2d, w_c, rstd, ctx.weight_offset, need_dw)
        return dx.view(ctx.orig_shape), (dw if need_dw else None), None, None


def muse_rmsnorm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, weight_offset: float = 0.0) -> torch.Tensor:
    """Fused FP32-precision RMSNorm supporting weightless, standard (offset=0), and centered (offset=1) Muse norms."""
    if x.is_cuda and x.dtype in _CUDA_DTYPES and get_muse_ptx_module() is not None:
        return _MuseRMSNormFn.apply(x, weight, float(eps), float(weight_offset))
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if weight is not None:
        normed = normed * (weight.float() + weight_offset)
    return normed.to(x.dtype)


class _MusePostNormResPreNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        sub_out: torch.Tensor,
        residual: torch.Tensor,
        w_post: torch.Tensor,
        w_pre: torch.Tensor | None,
        eps_post: float,
        eps_pre: float,
        weight_offset: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = sub_out.shape
        sub_2d = sub_out.reshape(-1, orig_shape[-1]).contiguous()
        res_2d = residual.reshape(-1, orig_shape[-1]).contiguous()
        wp_c = w_post.contiguous()
        wq_c = w_pre.contiguous() if w_pre is not None else None
        h_next, y_pre, rstd_post, rstd_pre = get_muse_ptx_module().muse_post_norm_res_pre_norm_fwd_cuda(
            sub_2d, res_2d, wp_c, wq_c, eps_post, eps_pre, weight_offset
        )
        ctx.save_for_backward(sub_2d, h_next, wp_c, wq_c, rstd_post, rstd_pre if wq_c is not None else None)
        ctx.orig_shape = orig_shape
        ctx.weight_offset = weight_offset
        ctx.has_pre = wq_c is not None
        return h_next.view(orig_shape), (y_pre.view(orig_shape) if wq_c is not None else h_next.view(orig_shape))

    @staticmethod
    def backward(ctx: Any, dh_next: torch.Tensor, dy_pre: torch.Tensor):
        sub_2d, h_next, wp_c, wq_c, rstd_post, rstd_pre = ctx.saved_tensors
        dh_2d = dh_next.reshape(-1, dh_next.shape[-1]).contiguous()
        dy_2d = dy_pre.reshape(-1, dy_pre.shape[-1]).contiguous() if ctx.has_pre else None
        need_dwp = bool(ctx.needs_input_grad[2])
        need_dwq = ctx.has_pre and bool(ctx.needs_input_grad[3])
        d_res, d_sub, dw_post, dw_pre = get_muse_ptx_module().muse_post_norm_res_pre_norm_bwd_cuda(
            dh_2d, dy_2d, sub_2d, h_next, wp_c, wq_c, rstd_post, rstd_pre, ctx.weight_offset, need_dwp, need_dwq
        )
        return (
            d_sub.view(ctx.orig_shape),
            d_res.view(ctx.orig_shape),
            dw_post if need_dwp else None,
            dw_pre if need_dwq else None,
            None,
            None,
            None,
        )


def muse_post_norm_res_pre_norm(
    sub_out: torch.Tensor,
    residual: torch.Tensor,
    w_post: torch.Tensor,
    w_pre: torch.Tensor | None,
    eps_post: float,
    eps_pre: float = 1e-5,
    weight_offset: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch fused Muse post-norm + residual (+ optional next pre-norm); returns ``(h_next, y_pre)``."""
    if sub_out.is_cuda and sub_out.dtype in _CUDA_DTYPES and get_muse_ptx_module() is not None:
        return _MusePostNormResPreNormFn.apply(
            sub_out, residual, w_post, w_pre, float(eps_post), float(eps_pre), float(weight_offset)
        )
    h_next = residual + muse_rmsnorm(sub_out, w_post, eps_post, weight_offset)
    y_pre = muse_rmsnorm(h_next, w_pre, eps_pre, weight_offset) if w_pre is not None else h_next
    return h_next, y_pre


class _MuseQKNormRoPEBSHDFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q_bshd: torch.Tensor,
        k_bshd: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        eps: float,
        qk_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos_c = cos.contiguous() if cos is not None else None
        sin_c = sin.contiguous() if sin is not None else None
        q_out, k_out, rstd_q, rstd_k = get_muse_ptx_module().muse_qknorm_rope_bshd_fwd_cuda(
            q_bshd, k_bshd, cos_c, sin_c, eps, qk_scale
        )
        ctx.save_for_backward(q_bshd, k_bshd, rstd_q, rstd_k, cos_c, sin_c)
        ctx.qk_scale = qk_scale
        return q_out, k_out

    @staticmethod
    def backward(ctx: Any, dq_out: torch.Tensor, dk_out: torch.Tensor):
        q_in, k_in, rstd_q, rstd_k, cos_c, sin_c = ctx.saved_tensors
        dq_in, dk_in = get_muse_ptx_module().muse_qknorm_rope_bshd_bwd_cuda(
            dq_out.contiguous(), dk_out.contiguous(), q_in, k_in, rstd_q, rstd_k, cos_c, sin_c, ctx.qk_scale
        )
        return dq_in, dk_in, None, None, None, None


def muse_qknorm_rope_bshd(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    qk_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch weightless scaled QK-Norm + optional RoPE returning contiguous BSHD tensors."""
    if q_bshd.is_cuda and q_bshd.dtype in _CUDA_DTYPES and get_muse_ptx_module() is not None:
        return _MuseQKNormRoPEBSHDFn.apply(q_bshd, k_bshd, cos, sin, float(eps), float(qk_scale))
    q_n = muse_rmsnorm(q_bshd, None, eps, 0.0) * qk_scale
    k_n = muse_rmsnorm(k_bshd, None, eps, 0.0)
    if cos is not None and sin is not None:
        c, s = cos.unsqueeze(2), sin.unsqueeze(2)
        half = q_n.shape[-1] // 2
        q_n = q_n * c + torch.cat((-q_n[..., half:], q_n[..., :half]), dim=-1) * s
        k_n = k_n * c + torch.cat((-k_n[..., half:], k_n[..., :half]), dim=-1) * s
    return q_n.contiguous(), k_n.contiguous()


class _MuseGateSigmoidMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        a_c, g_c = a.contiguous(), g.contiguous()
        out = get_muse_ptx_module().muse_gate_sigmoid_mul_fwd_cuda(a_c, g_c)
        ctx.save_for_backward(a_c, g_c)
        return out

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        a_c, g_c = ctx.saved_tensors
        da, dg = get_muse_ptx_module().muse_gate_sigmoid_mul_bwd_cuda(dout.contiguous(), a_c, g_c)
        return da, dg


def muse_gate_sigmoid_mul(a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Fused ``a * sigmoid(g)`` for Muse gated attention output."""
    if a.is_cuda and a.dtype in _CUDA_DTYPES and get_muse_ptx_module() is not None:
        return _MuseGateSigmoidMulFn.apply(a, g)
    return a * torch.sigmoid(g)


class _MusePackedSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gu: torch.Tensor) -> torch.Tensor:
        orig_shape = gu.shape
        gu_2d = gu.reshape(-1, orig_shape[-1]).contiguous()
        out = get_muse_ptx_module().muse_packed_swiglu_fwd_cuda(gu_2d)
        ctx.save_for_backward(gu_2d)
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], orig_shape[-1] // 2)

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        (gu_2d,) = ctx.saved_tensors
        dgu = get_muse_ptx_module().muse_packed_swiglu_bwd_cuda(dout.reshape(-1, dout.shape[-1]).contiguous(), gu_2d)
        return dgu.view(ctx.orig_shape)


def muse_packed_swiglu(gu: torch.Tensor) -> torch.Tensor:
    """Fused SwiGLU over packed ``[gate, up]`` tensor."""
    if gu.is_cuda and gu.dtype in _CUDA_DTYPES and get_muse_ptx_module() is not None:
        return _MusePackedSwiGLUFn.apply(gu)
    half = gu.shape[-1] // 2
    return F.silu(gu[..., :half]) * gu[..., half:]


class _MuseSoftcapFLCEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        logit_scale: float,
        softcap: float | None,
        ignore_index: int,
        num_items_in_batch: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = hidden.shape
        h_flat = hidden.reshape(-1, orig_shape[-1]).contiguous()
        y_flat = labels.reshape(-1).to(dtype=torch.long).contiguous()
        n_total, hidden_dim = h_flat.shape
        vocab_size = weight.shape[0]
        w_c = weight.to(h_flat.dtype).contiguous() if weight.dtype != h_flat.dtype else weight.contiguous()
        ext = get_muse_ptx_module()

        row_bytes = max(1, vocab_size * h_flat.element_size())
        raw_rows = max(64, min(DEFAULT_CE_CHUNK_ROWS, MAX_CE_BUFFER_BYTES // row_bytes))
        chunk_rows = max(64, (raw_rows // 32) * 32)
        need_dh = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        write_grad = need_dh or need_dw
        has_cap = softcap is not None and softcap > 0.0
        cap_v = float(softcap) if has_cap else 1.0

        loss_rows = torch.empty((n_total,), device=h_flat.device, dtype=torch.float32)
        valid_rows = torch.empty((n_total,), device=h_flat.device, dtype=torch.int64)
        correct_rows = torch.empty((n_total,), device=h_flat.device, dtype=torch.int64)
        grad_h = torch.empty_like(h_flat) if need_dh else None
        grad_w = torch.zeros((vocab_size, hidden_dim), device=weight.device, dtype=h_flat.dtype) if need_dw else None

        if n_total > 0:
            logits_buf = torch.empty((min(n_total, chunk_rows), vocab_size), device=h_flat.device, dtype=h_flat.dtype)
            dev_idx = h_flat.device.index or 0
            ext.muse_set_l2_persist_cuda(logits_buf)
            try:
                for start in range(0, n_total, chunk_rows):
                    end = min(start + chunk_rows, n_total)
                    h_c = h_flat[start:end]
                    logits_c = logits_buf[: end - start]
                    torch.mm(h_c, w_c.t(), out=logits_c)
                    ext.muse_softcap_ce_inplace_cuda(
                        logits_c,
                        y_flat[start:end],
                        loss_rows[start:end],
                        valid_rows[start:end],
                        correct_rows[start:end],
                        ignore_index,
                        logit_scale,
                        cap_v,
                        has_cap,
                        write_grad,
                    )
                    if need_dh and grad_h is not None:
                        torch.mm(logits_c, w_c, out=grad_h[start:end])
                    if need_dw and grad_w is not None:
                        if start == 0:
                            torch.mm(logits_c.t(), h_c, out=grad_w)
                        else:
                            grad_w.addmm_(logits_c.t(), h_c)
            finally:
                ext.muse_reset_l2_persist_cuda(dev_idx)
            del logits_buf

        valid_sum = valid_rows.sum().to(torch.float32)
        token_acc = correct_rows.sum().to(torch.float32) / valid_sum.clamp(min=1.0)
        denom = (
            num_items_in_batch.to(device=h_flat.device, dtype=torch.float32).clamp(min=1.0)
            if num_items_in_batch is not None
            else valid_sum.clamp(min=1.0)
        )
        inv_denom = torch.where(denom > 0.0, 1.0 / denom, torch.zeros_like(denom))
        loss = loss_rows.sum() * inv_denom
        ctx.save_for_backward(grad_h, grad_w, inv_denom)
        ctx.orig_shape = orig_shape
        ctx.weight_dtype = weight.dtype
        ctx.mark_non_differentiable(token_acc)
        return loss, token_acc

    @staticmethod
    def backward(ctx: Any, grad_loss: torch.Tensor, _grad_acc: torch.Tensor | None):
        grad_h, grad_w, inv_denom = ctx.saved_tensors
        scale = (grad_loss.to(torch.float32) * inv_denom).to(grad_h.dtype if grad_h is not None else ctx.weight_dtype)
        dh = (grad_h * scale).view(ctx.orig_shape) if grad_h is not None else None
        dw = (grad_w * scale).to(ctx.weight_dtype) if grad_w is not None else None
        return dh, dw, None, None, None, None, None


def muse_softcap_flce(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    logit_scale: float = 1.0,
    softcap: float | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    num_items_in_batch: int | float | torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-D2H-sync chunked cuBLAS + sm_90a softcap CE returning ``(loss, token_accuracy)``."""
    shift_hidden = hidden_states[..., :-1, :]
    shift_labels = labels[..., 1:]
    denom_t = None
    if num_items_in_batch is not None:
        denom_t = (
            num_items_in_batch
            if isinstance(num_items_in_batch, torch.Tensor)
            else torch.tensor(float(num_items_in_batch), device=hidden_states.device, dtype=torch.float32)
        )
    if shift_hidden.is_cuda and shift_hidden.dtype in _CUDA_DTYPES and get_muse_ptx_module() is not None:
        return _MuseSoftcapFLCEFn.apply(
            shift_hidden,
            lm_head_weight,
            shift_labels,
            float(logit_scale),
            softcap,
            int(ignore_index),
            denom_t,
        )
    logits = F.linear(shift_hidden, lm_head_weight).float() * float(logit_scale)
    if softcap is not None and softcap > 0.0:
        logits = torch.tanh(logits / float(softcap)) * float(softcap)
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_labels = shift_labels.reshape(-1).to(torch.long)
    mask = flat_labels != ignore_index
    valid = mask.sum().to(torch.float32)
    with torch.no_grad():
        acc = ((flat_logits.argmax(dim=-1) == flat_labels) & mask).sum().to(torch.float32) / valid.clamp(min=1.0)
    reduction = "sum" if denom_t is not None else "mean"
    loss = F.cross_entropy(flat_logits, flat_labels, ignore_index=ignore_index, reduction=reduction)
    if denom_t is not None:
        loss = loss / denom_t.to(device=loss.device, dtype=loss.dtype).clamp(min=1.0)
    return loss, acc
