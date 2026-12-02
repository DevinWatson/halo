"""Hopper sm_90a PTX core kernels: single-launch Last-CTA RMSNorm/FusedAddRMSNorm, Q+K RoPE,
Clamped-SwiGLU, L2-pinned active-token Softcap CE with real token_accuracy, and async label compaction."""

from __future__ import annotations

import hashlib
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

import torch
from torch.utils.cpp_extension import load_inline

LABEL_IGNORE_INDEX = -100
GLU_ACT_CLAMPED_SWIGLU = 4
DEFAULT_CHUNK_ROWS = 4096
HOPPER_CHUNK_BUFFER_BYTES = 512 * 1024 * 1024
MAX_CHUNK_BUFFER_BYTES = 256 * 1024 * 1024
LOW_VRAM_CHUNK_BUFFER_BYTES = 128 * 1024 * 1024
MIN_DYNAMIC_CHUNK_ROWS = 64
_TENSOR_CORE_HALF_DTYPES = (torch.bfloat16, torch.float16)
_CUDA_PTX_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_VALID_REDUCTIONS = frozenset({"mean", "sum", "none"})


def _unwrap_dtensor(tensor: torch.Tensor | None) -> torch.Tensor | None:
    """Unwrap a ``DTensor`` via ``to_local()`` without ever all-gathering CP-sharded activations."""
    if tensor is None:
        return None
    to_local = getattr(tensor, "to_local", None)
    return to_local() if callable(to_local) else tensor


def _work_dtype(t: torch.Tensor) -> torch.dtype:
    return torch.float64 if t.dtype == torch.float64 else torch.float32


_CORE_CPP_SRC = r"""
#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> rmsnorm_fwd_cuda(
    torch::Tensor x, c10::optional<torch::Tensor> weight_opt,
    double eps, double weight_offset, bool mul_in_fp32);
std::vector<torch::Tensor> rmsnorm_bwd_cuda(
    torch::Tensor dy, torch::Tensor x, c10::optional<torch::Tensor> weight_opt,
    torch::Tensor rstd, double weight_offset, bool need_dw);
std::vector<torch::Tensor> fused_add_rmsnorm_fwd_cuda(
    torch::Tensor x, torch::Tensor residual, c10::optional<torch::Tensor> weight_opt,
    double eps, double weight_offset, bool mul_in_fp32);
std::vector<torch::Tensor> fused_add_rmsnorm_bwd_cuda(
    torch::Tensor dy, c10::optional<torch::Tensor> dh_opt, torch::Tensor h,
    c10::optional<torch::Tensor> weight_opt, torch::Tensor rstd, double weight_offset, bool need_dw);
std::vector<torch::Tensor> rope_qk_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor cos, torch::Tensor sin,
    int64_t rot_dim, bool interleaved, bool seq_first, bool is_bwd);
torch::Tensor clamped_swiglu_fwd_cuda(torch::Tensor gate, torch::Tensor up, double alpha, double limit);
std::vector<torch::Tensor> clamped_swiglu_bwd_cuda(
    torch::Tensor dout, torch::Tensor gate, torch::Tensor up, double alpha, double limit);
void rowwise_softcap_ce_inplace_cuda(
    torch::Tensor logits, torch::Tensor labels, torch::Tensor loss_out,
    c10::optional<torch::Tensor> correct_out_opt, c10::optional<torch::Tensor> row_scale_opt,
    int64_t ignore_index, double softcap, bool has_softcap, double logit_scale,
    bool has_logit_scale, bool has_row_scale, bool write_grad);
void compact_active_labels_cuda(
    torch::Tensor labels, torch::Tensor active_out, torch::Tensor pinned_total_cpu,
    int64_t ignore_index, int64_t vocab_size);
void set_l2_persist_window_cuda(torch::Tensor buf, bool enable);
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
#include <mutex>
#include <vector>

namespace {

constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kLn2 = 0.69314718055994530942f;
constexpr int64_t kHopperSMs = 132;
constexpr uint32_t kMaxDynamicSmem = 227u * 1024u;

__device__ __forceinline__ float ptx_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float ptx_lg2(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float ptx_rsqrt(float x) {
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float ptx_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float ptx_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float ptx_sigmoid(float x) {
    float xc = fmaxf(fminf(-x * kLog2E, 58.0f), -58.0f);
    return ptx_rcp(1.0f + ptx_ex2(xc));
}
__device__ __forceinline__ uint32_t ptx_retire_cta(uint32_t* counter) {
    uint32_t ticket;
    asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;" : "=r"(ticket) : "l"(counter) : "memory");
    return ticket;
}
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
template <int NUM_WARPS>
__device__ __forceinline__ float block_sum(float v, float* smem) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float acc = (lane < NUM_WARPS) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = (NUM_WARPS >> 1); off >= 1; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) smem[0] = acc;
    }
    __syncthreads();
    float out = smem[0];
    __syncthreads();
    return out;
}

template <typename T> struct VecTraits;
template <> struct VecTraits<__nv_bfloat16> {
    static constexpr int VEC = 8;
    __device__ __forceinline__ static float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
    __device__ __forceinline__ static __nv_bfloat16 from_f32(float v) { return __float2bfloat16_rn(v); }
    __device__ __forceinline__ static float round_t(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
    __device__ __forceinline__ static void load128(const __nv_bfloat16* p, float out[8]) {
        uint4 u = *reinterpret_cast<const uint4*>(p);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(b[i]); out[2*i] = f.x; out[2*i+1] = f.y; }
    }
    __device__ __forceinline__ static void store128(__nv_bfloat16* p, const float in[8]) {
        uint4 u;
        __nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) b[i] = __floats2bfloat162_rn(in[2*i], in[2*i+1]);
        *reinterpret_cast<uint4*>(p) = u;
    }
};
template <> struct VecTraits<__half> {
    static constexpr int VEC = 8;
    __device__ __forceinline__ static float to_f32(__half v) { return __half2float(v); }
    __device__ __forceinline__ static __half from_f32(float v) { return __float2half_rn(v); }
    __device__ __forceinline__ static float round_t(float v) { return __half2float(__float2half_rn(v)); }
    __device__ __forceinline__ static void load128(const __half* p, float out[8]) {
        uint4 u = *reinterpret_cast<const uint4*>(p);
        const __half2* h = reinterpret_cast<const __half2*>(&u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) { float2 f = __half22float2(h[i]); out[2*i] = f.x; out[2*i+1] = f.y; }
    }
    __device__ __forceinline__ static void store128(__half* p, const float in[8]) {
        uint4 u;
        __half2* h = reinterpret_cast<__half2*>(&u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) h[i] = __floats2half2_rn(in[2*i], in[2*i+1]);
        *reinterpret_cast<uint4*>(p) = u;
    }
};
template <> struct VecTraits<float> {
    static constexpr int VEC = 4;
    __device__ __forceinline__ static float to_f32(float v) { return v; }
    __device__ __forceinline__ static float from_f32(float v) { return v; }
    __device__ __forceinline__ static float round_t(float v) { return v; }
    __device__ __forceinline__ static void load128(const float* p, float out[4]) {
        float4 f = *reinterpret_cast<const float4*>(p);
        out[0] = f.x; out[1] = f.y; out[2] = f.z; out[3] = f.w;
    }
    __device__ __forceinline__ static void store128(float* p, const float in[4]) {
        *reinterpret_cast<float4*>(p) = make_float4(in[0], in[1], in[2], in[3]);
    }
};

template <typename T> inline T* tptr(torch::Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); }
template <typename T> inline const T* tcptr(const torch::Tensor& t) { return reinterpret_cast<const T*>(t.data_ptr()); }

// Static per-device L2-warm workspace for single-launch deterministic Last-CTA RMSNorm bwd
struct NormBwdScratch {
    torch::Tensor partials;
    torch::Tensor retire;
    int64_t cap_d = 0;
};
std::mutex g_scratch_mu;
NormBwdScratch g_scratch[16];

std::pair<float*, uint32_t*> get_norm_bwd_scratch(int dev, int64_t n_ctas, int64_t D, const torch::TensorOptions& opts) {
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    auto& sc = g_scratch[dev & 15];
    if (!sc.retire.defined() || sc.retire.device().index() != dev) {
        sc.retire = torch::zeros({1}, opts.dtype(torch::kInt32));
    }
    if (!sc.partials.defined() || sc.partials.device().index() != dev || sc.partials.size(0) < n_ctas || sc.cap_d < D) {
        int64_t alloc_d = std::max<int64_t>(D, 4096);
        int64_t alloc_c = std::max<int64_t>(n_ctas, kHopperSMs);
        sc.partials = torch::empty({alloc_c, alloc_d}, opts.dtype(torch::kFloat32));
        sc.cap_d = alloc_d;
    }
    return {sc.partials.data_ptr<float>(), reinterpret_cast<uint32_t*>(sc.retire.data_ptr<int32_t>())};
}

// ============================================================================
// 1. Single-Launch Deterministic Last-CTA RMSNorm & FusedAddRMSNorm
// ============================================================================
template <typename T, bool FUSED_ADD>
__global__ __launch_bounds__(256, 2)
void rmsnorm_fwd_kernel(
    const T* __restrict__ X, const T* __restrict__ Res, const T* __restrict__ W,
    T* __restrict__ Y, T* __restrict__ H_out, float* __restrict__ Rstd,
    int64_t M, int64_t D, float eps, float w_off, bool has_w, bool mul_fp32, bool vec128
) {
    constexpr int VEC = VecTraits<T>::VEC;
    __shared__ float s_warp[8];
    const int tid = threadIdx.x;
    const int64_t n_vec = vec128 ? (D / VEC) : 0;
    const int64_t tail = n_vec * VEC;
    const float inv_D = 1.0f / static_cast<float>(D);

    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const T* x_r = X + row * D;
        const T* r_r = FUSED_ADD ? (Res + row * D) : nullptr;
        T* y_r = Y + row * D;
        T* h_r = FUSED_ADD ? (H_out + row * D) : nullptr;

        float sum_sq = 0.0f;
        for (int64_t v = tid; v < n_vec; v += 256) {
            float xv[VEC];
            VecTraits<T>::load128(x_r + v * VEC, xv);
            if constexpr (FUSED_ADD) {
                float rv[VEC];
                VecTraits<T>::load128(r_r + v * VEC, rv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) xv[i] += rv[i];
                VecTraits<T>::store128(h_r + v * VEC, xv);
            }
            #pragma unroll
            for (int i = 0; i < VEC; ++i) sum_sq = fmaf(xv[i], xv[i], sum_sq);
        }
        for (int64_t d = tail + tid; d < D; d += 256) {
            float xv = VecTraits<T>::to_f32(x_r[d]);
            if constexpr (FUSED_ADD) {
                xv += VecTraits<T>::to_f32(r_r[d]);
                h_r[d] = VecTraits<T>::from_f32(xv);
            }
            sum_sq = fmaf(xv, xv, sum_sq);
        }
        const float rstd = ptx_rsqrt(block_sum<8>(sum_sq, s_warp) * inv_D + eps);
        if (tid == 0) Rstd[row] = rstd;

        const T* src_r = FUSED_ADD ? h_r : x_r;
        for (int64_t v = tid; v < n_vec; v += 256) {
            float xv[VEC], yv[VEC];
            VecTraits<T>::load128(src_r + v * VEC, xv);
            if (has_w) {
                float wv[VEC];
                VecTraits<T>::load128(W + v * VEC, wv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float xh = xv[i] * rstd;
                    float w = wv[i] + w_off;
                    yv[i] = mul_fp32 ? (xh * w) : (VecTraits<T>::round_t(xh) * VecTraits<T>::round_t(w));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < VEC; ++i) yv[i] = xv[i] * rstd;
            }
            VecTraits<T>::store128(y_r + v * VEC, yv);
        }
        for (int64_t d = tail + tid; d < D; d += 256) {
            float xh = VecTraits<T>::to_f32(src_r[d]) * rstd;
            if (has_w) {
                float w = VecTraits<T>::to_f32(W[d]) + w_off;
                xh = mul_fp32 ? (xh * w) : (VecTraits<T>::round_t(xh) * VecTraits<T>::round_t(w));
            }
            y_r[d] = VecTraits<T>::from_f32(xh);
        }
    }
}

template <typename T, bool FUSED_ADD>
__global__ __launch_bounds__(256, 2)
void rmsnorm_bwd_last_cta_kernel(
    const T* __restrict__ dY, const T* __restrict__ dH, const T* __restrict__ X,
    const T* __restrict__ W, const float* __restrict__ Rstd,
    T* __restrict__ dX, T* __restrict__ dW,
    float* __restrict__ Partials, uint32_t* __restrict__ Retire,
    int64_t M, int64_t D, float w_off, bool has_w, bool has_dh, bool need_dw, bool vec128
) {
    constexpr int VEC = VecTraits<T>::VEC;
    extern __shared__ float smem_dw[];
    __shared__ float s_warp[8];
    __shared__ int s_is_last;
    const int tid = threadIdx.x;
    const int64_t n_vec = vec128 ? (D / VEC) : 0;
    const int64_t tail = n_vec * VEC;
    const float inv_D = 1.0f / static_cast<float>(D);

    if (need_dw) {
        for (int64_t d = tid; d < D; d += 256) smem_dw[d] = 0.0f;
        __syncthreads();
    }

    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const T* dy_r = dY + row * D;
        const T* dh_r = (FUSED_ADD && has_dh) ? (dH + row * D) : nullptr;
        const T* x_r = X + row * D;
        T* dx_r = dX + row * D;
        const float rstd = Rstd[row];

        float dot_gx = 0.0f;
        for (int64_t v = tid; v < n_vec; v += 256) {
            float dyv[VEC], xv[VEC];
            VecTraits<T>::load128(dy_r + v * VEC, dyv);
            VecTraits<T>::load128(x_r + v * VEC, xv);
            if (has_w) {
                float wv[VEC];
                VecTraits<T>::load128(W + v * VEC, wv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) dot_gx = fmaf(dyv[i] * (wv[i] + w_off), xv[i] * rstd, dot_gx);
            } else {
                #pragma unroll
                for (int i = 0; i < VEC; ++i) dot_gx = fmaf(dyv[i], xv[i] * rstd, dot_gx);
            }
        }
        for (int64_t d = tail + tid; d < D; d += 256) {
            float g = VecTraits<T>::to_f32(dy_r[d]) * (has_w ? (VecTraits<T>::to_f32(W[d]) + w_off) : 1.0f);
            dot_gx = fmaf(g, VecTraits<T>::to_f32(x_r[d]) * rstd, dot_gx);
        }
        const float c1 = block_sum<8>(dot_gx, s_warp) * inv_D;

        for (int64_t v = tid; v < n_vec; v += 256) {
            float dyv[VEC], xv[VEC], dxv[VEC], dhv[VEC];
            const int64_t base = v * VEC;
            VecTraits<T>::load128(dy_r + base, dyv);
            VecTraits<T>::load128(x_r + base, xv);
            if constexpr (FUSED_ADD) {
                if (has_dh) VecTraits<T>::load128(dh_r + base, dhv);
            }
            if (has_w) {
                float wv[VEC];
                VecTraits<T>::load128(W + base, wv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float xh = xv[i] * rstd;
                    float dx = rstd * (dyv[i] * (wv[i] + w_off) - xh * c1);
                    if constexpr (FUSED_ADD) { if (has_dh) dx += dhv[i]; }
                    dxv[i] = dx;
                    if (need_dw) smem_dw[base + i] = fmaf(dyv[i], xh, smem_dw[base + i]);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float xh = xv[i] * rstd;
                    float dx = rstd * (dyv[i] - xh * c1);
                    if constexpr (FUSED_ADD) { if (has_dh) dx += dhv[i]; }
                    dxv[i] = dx;
                }
            }
            VecTraits<T>::store128(dx_r + base, dxv);
        }
        for (int64_t d = tail + tid; d < D; d += 256) {
            float dyv = VecTraits<T>::to_f32(dy_r[d]);
            float xh = VecTraits<T>::to_f32(x_r[d]) * rstd;
            float g = dyv * (has_w ? (VecTraits<T>::to_f32(W[d]) + w_off) : 1.0f);
            float dx = rstd * (g - xh * c1);
            if constexpr (FUSED_ADD) { if (has_dh) dx += VecTraits<T>::to_f32(dh_r[d]); }
            dx_r[d] = VecTraits<T>::from_f32(dx);
            if (need_dw) smem_dw[d] = fmaf(dyv, xh, smem_dw[d]);
        }
    }

    if (need_dw) {
        __syncthreads();
        float* my_part = Partials + static_cast<int64_t>(blockIdx.x) * D;
        for (int64_t d = tid; d < D; d += 256) my_part[d] = smem_dw[d];
        __syncthreads();
        __threadfence();
        if (tid == 0) {
            uint32_t ticket = ptx_retire_cta(Retire);
            s_is_last = (ticket == gridDim.x - 1) ? 1 : 0;
        }
        __syncthreads();
        if (s_is_last) {
            for (int64_t d = tid; d < D; d += 256) {
                float acc = 0.0f;
                for (unsigned c = 0; c < gridDim.x; ++c) {
                    acc += __ldcg(Partials + static_cast<int64_t>(c) * D + d);
                }
                dW[d] = VecTraits<T>::from_f32(acc);
            }
            __syncthreads();
            if (tid == 0) *Retire = 0u;
        }
    }
}

// ============================================================================
// 2. Single-Launch Coalesced Q+K RoPE (BSHD / BHSD)
// ============================================================================
template <typename T, bool IS_BWD>
__global__ __launch_bounds__(128, 4)
void rope_qk_kernel(
    const T* __restrict__ Q_in, const T* __restrict__ K_in,
    const T* __restrict__ Cos, const T* __restrict__ Sin,
    T* __restrict__ Q_out, T* __restrict__ K_out,
    int64_t B, int64_t S, int64_t H_q, int64_t H_kv, int64_t D, int64_t rot_dim,
    int64_t q_sb, int64_t q_sh, int64_t q_ss, int64_t k_sb, int64_t k_sh, int64_t k_ss,
    int64_t cs_sb, int64_t cs_ss, bool interleaved, bool seq_first, bool cs_is_half
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_q = B * S * H_q;
    const int64_t total_all = B * S * (H_q + H_kv);
    const int64_t half_rot = rot_dim >> 1;
    const int64_t stride_w = static_cast<int64_t>(gridDim.x) * 4;

    for (int64_t w = static_cast<int64_t>(blockIdx.x) * 4 + wid; w < total_all; w += stride_w) {
        const bool is_q = (w < total_q);
        const int64_t lid = is_q ? w : (w - total_q);
        const int64_t H = is_q ? H_q : H_kv;
        const int64_t h = lid % H;
        const int64_t bs = lid / H;
        const int64_t s = bs % S;
        const int64_t b = bs / S;

        const T* src = is_q ? (Q_in + b * q_sb + h * q_sh + s * q_ss) : (K_in + b * k_sb + h * k_sh + s * k_ss);
        const int64_t dst_off = seq_first ? (((b * S + s) * H + h) * D) : (((b * H + h) * S + s) * D);
        T* dst = (is_q ? Q_out : K_out) + dst_off;
        const T* cos_r = Cos + b * cs_sb + s * cs_ss;
        const T* sin_r = Sin + b * cs_sb + s * cs_ss;

        for (int64_t j = lane; j < half_rot; j += 32) {
            const int64_t i0 = interleaved ? (j << 1) : j;
            const int64_t i1 = interleaved ? ((j << 1) + 1) : (j + half_rot);
            const int64_t ci = cs_is_half ? j : i0;
            const float x0 = VecTraits<T>::to_f32(src[i0]);
            const float x1 = VecTraits<T>::to_f32(src[i1]);
            const float c = VecTraits<T>::to_f32(cos_r[ci]);
            const float sn = VecTraits<T>::to_f32(sin_r[ci]);
            if constexpr (IS_BWD) {
                dst[i0] = VecTraits<T>::from_f32(x0 * c + x1 * sn);
                dst[i1] = VecTraits<T>::from_f32(-x0 * sn + x1 * c);
            } else {
                dst[i0] = VecTraits<T>::from_f32(x0 * c - x1 * sn);
                dst[i1] = VecTraits<T>::from_f32(x0 * sn + x1 * c);
            }
        }
        for (int64_t d = rot_dim + lane; d < D; d += 32) dst[d] = src[d];
    }
}

// ============================================================================
// 3. Vectorized Clamped-SwiGLU (ETP Fallback)
// ============================================================================
template <typename T>
__global__ __launch_bounds__(256, 4)
void clamped_swiglu_fwd_kernel(
    const T* __restrict__ G, const T* __restrict__ U, T* __restrict__ Out,
    int64_t N, float alpha, float limit, bool vec128
) {
    constexpr int VEC = VecTraits<T>::VEC;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    const int64_t n_vec = vec128 ? (N / VEC) : 0;
    for (int64_t v = tid; v < n_vec; v += stride) {
        float gv[VEC], uv[VEC], ov[VEC];
        VecTraits<T>::load128(G + v * VEC, gv);
        VecTraits<T>::load128(U + v * VEC, uv);
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
            float gc = fminf(gv[i], limit);
            float uc = fminf(fmaxf(uv[i], -limit), limit);
            ov[i] = (uc + 1.0f) * (gc * ptx_sigmoid(gc * alpha));
        }
        VecTraits<T>::store128(Out + v * VEC, ov);
    }
    for (int64_t i = n_vec * VEC + tid; i < N; i += stride) {
        float gc = fminf(VecTraits<T>::to_f32(G[i]), limit);
        float uc = fminf(fmaxf(VecTraits<T>::to_f32(U[i]), -limit), limit);
        Out[i] = VecTraits<T>::from_f32((uc + 1.0f) * (gc * ptx_sigmoid(gc * alpha)));
    }
}

template <typename T>
__global__ __launch_bounds__(256, 4)
void clamped_swiglu_bwd_kernel(
    const T* __restrict__ dO, const T* __restrict__ G, const T* __restrict__ U,
    T* __restrict__ dG, T* __restrict__ dU, int64_t N, float alpha, float limit, bool vec128
) {
    constexpr int VEC = VecTraits<T>::VEC;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    const int64_t n_vec = vec128 ? (N / VEC) : 0;
    for (int64_t v = tid; v < n_vec; v += stride) {
        float dv[VEC], gv[VEC], uv[VEC], dgv[VEC], duv[VEC];
        VecTraits<T>::load128(dO + v * VEC, dv);
        VecTraits<T>::load128(G + v * VEC, gv);
        VecTraits<T>::load128(U + v * VEC, uv);
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
            float g = gv[i], u = uv[i];
            float gc = fminf(g, limit);
            float uc = fminf(fmaxf(u, -limit), limit);
            float s = ptx_sigmoid(gc * alpha);
            float glu = gc * s;
            float dglu = fmaf(gc * alpha * s, 1.0f - s, s);
            dgv[i] = (g <= limit) ? (dv[i] * (uc + 1.0f) * dglu) : 0.0f;
            duv[i] = (u >= -limit && u <= limit) ? (dv[i] * glu) : 0.0f;
        }
        VecTraits<T>::store128(dG + v * VEC, dgv);
        VecTraits<T>::store128(dU + v * VEC, duv);
    }
    for (int64_t i = n_vec * VEC + tid; i < N; i += stride) {
        float dv = VecTraits<T>::to_f32(dO[i]), g = VecTraits<T>::to_f32(G[i]), u = VecTraits<T>::to_f32(U[i]);
        float gc = fminf(g, limit), uc = fminf(fmaxf(u, -limit), limit);
        float s = ptx_sigmoid(gc * alpha), glu = gc * s, dglu = fmaf(gc * alpha * s, 1.0f - s, s);
        dG[i] = VecTraits<T>::from_f32((g <= limit) ? (dv * (uc + 1.0f) * dglu) : 0.0f);
        dU[i] = VecTraits<T>::from_f32((u >= -limit && u <= limit) ? (dv * glu) : 0.0f);
    }
}

// ============================================================================
// 4. Base-2 Online-Softmax In-Place Softcap CE + Deterministic Argmax + Async Label Compaction
// ============================================================================
template <typename T, bool HAS_SOFTCAP, bool HAS_LSCALE, bool HAS_RSCALE, bool WRITE_GRAD>
__global__ __launch_bounds__(512, 2)
void rowwise_ce_inplace_kernel(
    T* __restrict__ Logits, const int64_t* __restrict__ Labels,
    float* __restrict__ Loss_out, float* __restrict__ Correct_out, const float* __restrict__ Row_scale,
    int64_t n_rows, int64_t V, int64_t stride_row, int64_t ignore_index,
    float softcap, float inv_softcap, float lscale
) {
    constexpr int VEC = VecTraits<T>::VEC;
    __shared__ float smem_warp[16];
    __shared__ int32_t smem_arg[16];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    for (int64_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
        T* row_ptr = Logits + row * stride_row;
        const int64_t target = Labels[row];
        const bool vec_ok = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
        const int64_t n_vec = vec_ok ? (V / VEC) : 0;
        const int64_t tail = n_vec * VEC;

        if (target == ignore_index || target < 0 || target >= V) {
            if (tid == 0) {
                Loss_out[row] = 0.0f;
                if (Correct_out != nullptr) Correct_out[row] = 0.0f;
            }
            if constexpr (WRITE_GRAD) {
                float zeros[VEC];
                #pragma unroll
                for (int i = 0; i < VEC; ++i) zeros[i] = 0.0f;
                for (int64_t v = tid; v < n_vec; v += 512) VecTraits<T>::store128(row_ptr + v * VEC, zeros);
                for (int64_t c = tail + tid; c < V; c += 512) row_ptr[c] = VecTraits<T>::from_f32(0.0f);
            }
            continue;
        }

        float m_t = -INFINITY, l_t = 0.0f;
        int32_t arg_t = -1;
        const float sc_log2 = softcap * kLog2E;
        const float ls_log2 = lscale * kLog2E;

        for (int64_t v = tid; v < n_vec; v += 512) {
            float xv[VEC];
            const int64_t base = v * VEC;
            VecTraits<T>::load128(row_ptr + base, xv);
            float vm = -INFINITY;
            int32_t va = -1;
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                float z2 = HAS_SOFTCAP
                    ? (sc_log2 * ptx_tanh((HAS_LSCALE ? xv[i] * lscale : xv[i]) * inv_softcap))
                    : (xv[i] * (HAS_LSCALE ? ls_log2 : kLog2E));
                xv[i] = z2;
                if (z2 > vm) { vm = z2; va = static_cast<int32_t>(base + i); }
            }
            if (vm > m_t || (vm == m_t && va >= 0 && (arg_t < 0 || va < arg_t))) {
                if (vm > m_t) { l_t = (m_t == -INFINITY) ? 0.0f : (l_t * ptx_ex2(m_t - vm)); m_t = vm; }
                arg_t = va;
            }
            #pragma unroll
            for (int i = 0; i < VEC; ++i) l_t += ptx_ex2(xv[i] - m_t);
        }
        for (int64_t c = tail + tid; c < V; c += 512) {
            float x = VecTraits<T>::to_f32(row_ptr[c]);
            float z2 = HAS_SOFTCAP
                ? (sc_log2 * ptx_tanh((HAS_LSCALE ? x * lscale : x) * inv_softcap))
                : (x * (HAS_LSCALE ? ls_log2 : kLog2E));
            const int32_t c32 = static_cast<int32_t>(c);
            if (z2 > m_t) {
                l_t = (m_t == -INFINITY) ? 1.0f : (l_t * ptx_ex2(m_t - z2) + 1.0f);
                m_t = z2; arg_t = c32;
            } else if (m_t > -INFINITY) {
                if (z2 == m_t && (arg_t < 0 || c32 < arg_t)) arg_t = c32;
                l_t += ptx_ex2(z2 - m_t);
            }
        }

        float wm = m_t; int32_t wa = arg_t;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float om = __shfl_xor_sync(0xffffffffu, wm, off);
            int32_t oa = __shfl_xor_sync(0xffffffffu, wa, off);
            if (om > wm || (om == wm && oa >= 0 && (wa < 0 || oa < wa))) { wm = om; wa = oa; }
        }
        if (lane == 0) { smem_warp[wid] = wm; smem_arg[wid] = wa; }
        __syncthreads();
        if (wid == 0) {
            wm = (lane < 16) ? smem_warp[lane] : -INFINITY;
            wa = (lane < 16) ? smem_arg[lane] : -1;
            #pragma unroll
            for (int off = 8; off >= 1; off >>= 1) {
                float om = __shfl_xor_sync(0xffffffffu, wm, off);
                int32_t oa = __shfl_xor_sync(0xffffffffu, wa, off);
                if (om > wm || (om == wm && oa >= 0 && (wa < 0 || oa < wa))) { wm = om; wa = oa; }
            }
            if (lane == 0) { smem_warp[0] = wm; smem_arg[0] = wa; }
        }
        __syncthreads();
        const float m_row = smem_warp[0];
        const int64_t argmax_row = static_cast<int64_t>(smem_arg[0]);
        __syncthreads();
        const float l_row = block_sum<16>((m_t > -INFINITY && m_row > -INFINITY) ? (l_t * ptx_ex2(m_t - m_row)) : 0.0f, smem_warp);
        const float lse_log2 = m_row + ptx_lg2(l_row);

        if (tid == 0) {
            float xt = VecTraits<T>::to_f32(row_ptr[target]);
            if constexpr (HAS_LSCALE) xt *= lscale;
            float zy = HAS_SOFTCAP ? (softcap * ptx_tanh(xt * inv_softcap)) : xt;
            Loss_out[row] = lse_log2 * kLn2 - zy;
            if (Correct_out != nullptr) Correct_out[row] = (argmax_row == target) ? 1.0f : 0.0f;
        }
        if constexpr (WRITE_GRAD) {
            __syncthreads();
            const float rs = HAS_RSCALE ? Row_scale[row] : 1.0f;
            for (int64_t v = tid; v < n_vec; v += 512) {
                float xv[VEC], dxv[VEC];
                const int64_t base = v * VEC;
                VecTraits<T>::load128(row_ptr + base, xv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float is_t = ((base + i) == target) ? 1.0f : 0.0f;
                    float dx;
                    if constexpr (HAS_SOFTCAP) {
                        float x = HAS_LSCALE ? (xv[i] * lscale) : xv[i];
                        float t = ptx_tanh(x * inv_softcap);
                        dx = (ptx_ex2(fmaf(sc_log2, t, -lse_log2)) - is_t) * (1.0f - t * t);
                    } else {
                        dx = ptx_ex2(fmaf(xv[i], HAS_LSCALE ? ls_log2 : kLog2E, -lse_log2)) - is_t;
                    }
                    if constexpr (HAS_LSCALE) dx *= lscale;
                    if constexpr (HAS_RSCALE) dx *= rs;
                    dxv[i] = dx;
                }
                VecTraits<T>::store128(row_ptr + base, dxv);
            }
            for (int64_t c = tail + tid; c < V; c += 512) {
                float xr = VecTraits<T>::to_f32(row_ptr[c]);
                float is_t = (c == target) ? 1.0f : 0.0f;
                float dx;
                if constexpr (HAS_SOFTCAP) {
                    float x = HAS_LSCALE ? (xr * lscale) : xr;
                    float t = ptx_tanh(x * inv_softcap);
                    dx = (ptx_ex2(fmaf(sc_log2, t, -lse_log2)) - is_t) * (1.0f - t * t);
                } else {
                    dx = ptx_ex2(fmaf(xr, HAS_LSCALE ? ls_log2 : kLog2E, -lse_log2)) - is_t;
                }
                if constexpr (HAS_LSCALE) dx *= lscale;
                if constexpr (HAS_RSCALE) dx *= rs;
                row_ptr[c] = VecTraits<T>::from_f32(dx);
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void count_active_labels_kernel(
    const int64_t* __restrict__ Labels, int32_t* __restrict__ Block_counts,
    int64_t N, int64_t ignore_index, int64_t vocab_size, int64_t chunk_size
) {
    __shared__ int32_t s_warp[8];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int64_t start = static_cast<int64_t>(blockIdx.x) * chunk_size;
    const int64_t end = (start + chunk_size < N) ? (start + chunk_size) : N;
    int32_t cnt = 0;
    for (int64_t i = start + tid; i < end; i += 256) {
        int64_t y = Labels[i];
        if (y != ignore_index && y >= 0 && y < vocab_size) cnt += 1;
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) cnt += __shfl_down_sync(0xffffffffu, cnt, off);
    if (lane == 0) s_warp[wid] = cnt;
    __syncthreads();
    if (wid == 0) {
        int32_t v = (lane < 8) ? s_warp[lane] : 0;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) Block_counts[blockIdx.x] = v;
    }
}

__global__ __launch_bounds__(256, 4)
void scatter_active_labels_kernel(
    const int64_t* __restrict__ Labels, const int32_t* __restrict__ Block_counts,
    int64_t* __restrict__ Active_out, int64_t* __restrict__ Total_out,
    int64_t N, int64_t ignore_index, int64_t vocab_size, int64_t chunk_size, int32_t n_blocks
) {
    __shared__ int32_t s_counts[256], s_warp[8], s_base;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    s_counts[tid] = (tid < n_blocks) ? Block_counts[tid] : 0;
    __syncthreads();
    if (tid == 0) {
        int32_t b_base = 0, total = 0;
        for (int32_t b = 0; b < n_blocks; ++b) {
            if (b == static_cast<int32_t>(blockIdx.x)) b_base = total;
            total += s_counts[b];
        }
        s_base = b_base;
        if (blockIdx.x == 0) Total_out[0] = static_cast<int64_t>(total);
    }
    __syncthreads();
    int64_t running = static_cast<int64_t>(s_base);
    const int64_t start = static_cast<int64_t>(blockIdx.x) * chunk_size;
    const int64_t end = (start + chunk_size < N) ? (start + chunk_size) : N;
    const uint32_t mask_lt = (1u << lane) - 1u;

    for (int64_t tile = start; tile < end; tile += 256) {
        const int64_t idx = tile + tid;
        bool valid = (idx < end) && (Labels[idx] != ignore_index) && (Labels[idx] >= 0) && (Labels[idx] < vocab_size);
        uint32_t ballot = __ballot_sync(0xffffffffu, valid);
        int32_t w_off = __popc(ballot & mask_lt);
        if (lane == 0) s_warp[wid] = __popc(ballot);
        __syncthreads();
        int32_t w_base = 0, t_tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { if (w == wid) w_base = t_tot; t_tot += s_warp[w]; }
        if (valid) Active_out[running + w_base + w_off] = idx;
        running += t_tot;
        __syncthreads();
    }
}

template <typename T, bool FUSED_ADD>
std::vector<torch::Tensor> launch_rmsnorm_fwd(
    torch::Tensor x, c10::optional<torch::Tensor> res_opt, c10::optional<torch::Tensor> w_opt,
    float eps, float w_off, bool mul_fp32
) {
    const int64_t M = x.size(0), D = x.size(1);
    auto y = torch::empty_like(x);
    auto rstd = torch::empty({M}, x.options().dtype(torch::kFloat32));
    torch::Tensor h = FUSED_ADD ? torch::empty_like(x) : torch::Tensor();
    if (M == 0 || D == 0) return FUSED_ADD ? std::vector<torch::Tensor>{y, h, rstd} : std::vector<torch::Tensor>{y, rstd};
    const bool has_w = w_opt.has_value() && w_opt.value().defined();
    const bool vec128 = ((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(y.data_ptr()) & 15u) == 0u) &&
                        (!has_w || ((reinterpret_cast<uintptr_t>(w_opt.value().data_ptr()) & 15u) == 0u)) &&
                        (!FUSED_ADD || (((reinterpret_cast<uintptr_t>(res_opt.value().data_ptr()) & 15u) == 0u) &&
                                        ((reinterpret_cast<uintptr_t>(h.data_ptr()) & 15u) == 0u)));
    const int64_t grid = std::min<int64_t>(M, kHopperSMs * 4);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index());
    rmsnorm_fwd_kernel<T, FUSED_ADD><<<grid, 256, 0, stream>>>(
        tcptr<T>(x), FUSED_ADD ? tcptr<T>(res_opt.value()) : nullptr, has_w ? tcptr<T>(w_opt.value()) : nullptr,
        tptr<T>(y), FUSED_ADD ? tptr<T>(h) : nullptr, rstd.data_ptr<float>(),
        M, D, eps, w_off, has_w, mul_fp32, vec128
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return FUSED_ADD ? std::vector<torch::Tensor>{y, h, rstd} : std::vector<torch::Tensor>{y, rstd};
}

template <typename T, bool FUSED_ADD>
std::vector<torch::Tensor> launch_rmsnorm_bwd(
    torch::Tensor dy, c10::optional<torch::Tensor> dh_opt, torch::Tensor x,
    c10::optional<torch::Tensor> w_opt, torch::Tensor rstd, float w_off, bool need_dw
) {
    const int64_t M = x.size(0), D = x.size(1);
    const bool has_w = w_opt.has_value() && w_opt.value().defined();
    const bool has_dh = FUSED_ADD && dh_opt.has_value() && dh_opt.value().defined();
    const bool do_dw = has_w && need_dw;
    auto dx = torch::empty_like(x);
    torch::Tensor dw = do_dw ? torch::empty({D}, w_opt.value().options()) : torch::Tensor();
    if (M == 0 || D == 0) {
        if (do_dw) dw.zero_();
        return {dx, dw};
    }
    const int64_t grid = std::min<int64_t>(M, kHopperSMs);
    const uint32_t smem = do_dw ? static_cast<uint32_t>(D * sizeof(float)) : 0u;
    TORCH_CHECK(smem <= kMaxDynamicSmem, "RMSNorm bwd SMEM exceeded Hopper 228 KB limit");
    if (smem > 48u * 1024u) {
        cudaFuncSetAttribute(rmsnorm_bwd_last_cta_kernel<T, FUSED_ADD>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    }
    float* partials = nullptr;
    uint32_t* retire = nullptr;
    if (do_dw) {
        auto p = get_norm_bwd_scratch(x.device().index(), grid, D, x.options());
        partials = p.first; retire = p.second;
    }
    const bool vec128 = ((reinterpret_cast<uintptr_t>(dy.data_ptr()) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(dx.data_ptr()) & 15u) == 0u) &&
                        (!has_w || ((reinterpret_cast<uintptr_t>(w_opt.value().data_ptr()) & 15u) == 0u)) &&
                        (!has_dh || ((reinterpret_cast<uintptr_t>(dh_opt.value().data_ptr()) & 15u) == 0u));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index());
    rmsnorm_bwd_last_cta_kernel<T, FUSED_ADD><<<grid, 256, smem, stream>>>(
        tcptr<T>(dy), has_dh ? tcptr<T>(dh_opt.value()) : nullptr, tcptr<T>(x),
        has_w ? tcptr<T>(w_opt.value()) : nullptr, rstd.data_ptr<float>(),
        tptr<T>(dx), do_dw ? tptr<T>(dw) : nullptr, partials, retire,
        M, D, w_off, has_w, has_dh, do_dw, vec128
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx, dw};
}

template <typename T>
std::vector<torch::Tensor> launch_rope_qk(
    torch::Tensor q, torch::Tensor k, torch::Tensor cos, torch::Tensor sin,
    int64_t rot_dim, bool interleaved, bool seq_first, bool is_bwd
) {
    const int64_t B = q.size(0);
    const int64_t S = seq_first ? q.size(1) : q.size(2);
    const int64_t H_q = seq_first ? q.size(2) : q.size(1);
    const int64_t H_kv = seq_first ? k.size(2) : k.size(1);
    const int64_t D = q.size(3);
    auto q_out = seq_first ? torch::empty({B, S, H_q, D}, q.options()) : torch::empty({B, H_q, S, D}, q.options());
    auto k_out = seq_first ? torch::empty({B, S, H_kv, D}, k.options()) : torch::empty({B, H_kv, S, D}, k.options());
    if (B == 0 || S == 0) return {q_out, k_out};
    const bool cs_half = (cos.size(-1) == (rot_dim / 2));
    const int64_t cs_sb = (cos.size(0) == 1) ? 0 : cos.stride(0), cs_ss = cos.stride(1);
    const int64_t q_sh = seq_first ? q.stride(2) : q.stride(1), q_ss = seq_first ? q.stride(1) : q.stride(2);
    const int64_t k_sh = seq_first ? k.stride(2) : k.stride(1), k_ss = seq_first ? k.stride(1) : k.stride(2);
    const int64_t grid = std::min<int64_t>((B * S * (H_q + H_kv) + 3) / 4, kHopperSMs * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.device().index());
    if (is_bwd) {
        rope_qk_kernel<T, true><<<grid, 128, 0, stream>>>(
            tcptr<T>(q), tcptr<T>(k), tcptr<T>(cos), tcptr<T>(sin), tptr<T>(q_out), tptr<T>(k_out),
            B, S, H_q, H_kv, D, rot_dim, q.stride(0), q_sh, q_ss, k.stride(0), k_sh, k_ss,
            cs_sb, cs_ss, interleaved, seq_first, cs_half);
    } else {
        rope_qk_kernel<T, false><<<grid, 128, 0, stream>>>(
            tcptr<T>(q), tcptr<T>(k), tcptr<T>(cos), tcptr<T>(sin), tptr<T>(q_out), tptr<T>(k_out),
            B, S, H_q, H_kv, D, rot_dim, q.stride(0), q_sh, q_ss, k.stride(0), k_sh, k_ss,
            cs_sb, cs_ss, interleaved, seq_first, cs_half);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q_out, k_out};
}

template <typename T>
void launch_ce_typed(
    torch::Tensor logits, torch::Tensor labels, torch::Tensor loss_out,
    c10::optional<torch::Tensor> corr_opt, c10::optional<torch::Tensor> rs_opt,
    int64_t ignore_index, float softcap, bool has_sc, float lscale, bool has_ls, bool has_rs, bool write_grad
) {
    const int64_t M = logits.size(0), V = logits.size(1);
    if (M == 0 || V == 0) return;
    const float inv_sc = has_sc ? (1.0f / softcap) : 1.0f;
    float* corr_p = (corr_opt.has_value() && corr_opt.value().defined()) ? corr_opt.value().data_ptr<float>() : nullptr;
    const float* rs_p = (has_rs && rs_opt.has_value() && rs_opt.value().defined()) ? rs_opt.value().data_ptr<float>() : nullptr;
    const int64_t grid = std::min<int64_t>(M, kHopperSMs * 4);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(logits.device().index());
    auto run = [&](auto sc_c, auto ls_c, auto rs_c, auto wg_c) {
        rowwise_ce_inplace_kernel<T, decltype(sc_c)::value, decltype(ls_c)::value, decltype(rs_c)::value, decltype(wg_c)::value>
            <<<grid, 512, 0, stream>>>(
                tptr<T>(logits), labels.data_ptr<int64_t>(), loss_out.data_ptr<float>(), corr_p, rs_p,
                M, V, logits.stride(0), ignore_index, softcap, inv_sc, lscale);
    };
    #define DISPATCH_WG(SC, LS, RS) if (write_grad) run(std::bool_constant<SC>{}, std::bool_constant<LS>{}, std::bool_constant<RS>{}, std::true_type{}); \
                                    else run(std::bool_constant<SC>{}, std::bool_constant<LS>{}, std::bool_constant<RS>{}, std::false_type{});
    #define DISPATCH_RS(SC, LS) if (has_rs) { DISPATCH_WG(SC, LS, true); } else { DISPATCH_WG(SC, LS, false); }
    #define DISPATCH_LS(SC) if (has_ls) { DISPATCH_RS(SC, true); } else { DISPATCH_RS(SC, false); }
    if (has_sc) { DISPATCH_LS(true); } else { DISPATCH_LS(false); }
    #undef DISPATCH_LS
    #undef DISPATCH_RS
    #undef DISPATCH_WG
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

#define DISPATCH_PTX_TYPE(ST, FN, ...) \
    if ((ST) == torch::kBFloat16) return FN<__nv_bfloat16>(__VA_ARGS__); \
    if ((ST) == torch::kHalf) return FN<__half>(__VA_ARGS__); \
    return FN<float>(__VA_ARGS__);

std::vector<torch::Tensor> rmsnorm_fwd_cuda(
    torch::Tensor x, c10::optional<torch::Tensor> w, double eps, double w_off, bool mul_fp32) {
    c10::cuda::CUDAGuard g(x.device());
    if (x.scalar_type() == torch::kBFloat16) return launch_rmsnorm_fwd<__nv_bfloat16, false>(x, c10::nullopt, w, float(eps), float(w_off), mul_fp32);
    if (x.scalar_type() == torch::kHalf) return launch_rmsnorm_fwd<__half, false>(x, c10::nullopt, w, float(eps), float(w_off), mul_fp32);
    return launch_rmsnorm_fwd<float, false>(x, c10::nullopt, w, float(eps), float(w_off), mul_fp32);
}
std::vector<torch::Tensor> rmsnorm_bwd_cuda(
    torch::Tensor dy, torch::Tensor x, c10::optional<torch::Tensor> w, torch::Tensor rstd, double w_off, bool need_dw) {
    c10::cuda::CUDAGuard g(x.device());
    if (x.scalar_type() == torch::kBFloat16) return launch_rmsnorm_bwd<__nv_bfloat16, false>(dy, c10::nullopt, x, w, rstd, float(w_off), need_dw);
    if (x.scalar_type() == torch::kHalf) return launch_rmsnorm_bwd<__half, false>(dy, c10::nullopt, x, w, rstd, float(w_off), need_dw);
    return launch_rmsnorm_bwd<float, false>(dy, c10::nullopt, x, w, rstd, float(w_off), need_dw);
}
std::vector<torch::Tensor> fused_add_rmsnorm_fwd_cuda(
    torch::Tensor x, torch::Tensor res, c10::optional<torch::Tensor> w, double eps, double w_off, bool mul_fp32) {
    c10::cuda::CUDAGuard g(x.device());
    if (x.scalar_type() == torch::kBFloat16) return launch_rmsnorm_fwd<__nv_bfloat16, true>(x, res, w, float(eps), float(w_off), mul_fp32);
    if (x.scalar_type() == torch::kHalf) return launch_rmsnorm_fwd<__half, true>(x, res, w, float(eps), float(w_off), mul_fp32);
    return launch_rmsnorm_fwd<float, true>(x, res, w, float(eps), float(w_off), mul_fp32);
}
std::vector<torch::Tensor> fused_add_rmsnorm_bwd_cuda(
    torch::Tensor dy, c10::optional<torch::Tensor> dh, torch::Tensor h, c10::optional<torch::Tensor> w,
    torch::Tensor rstd, double w_off, bool need_dw) {
    c10::cuda::CUDAGuard g(h.device());
    if (h.scalar_type() == torch::kBFloat16) return launch_rmsnorm_bwd<__nv_bfloat16, true>(dy, dh, h, w, rstd, float(w_off), need_dw);
    if (h.scalar_type() == torch::kHalf) return launch_rmsnorm_bwd<__half, true>(dy, dh, h, w, rstd, float(w_off), need_dw);
    return launch_rmsnorm_bwd<float, true>(dy, dh, h, w, rstd, float(w_off), need_dw);
}
std::vector<torch::Tensor> rope_qk_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor cos, torch::Tensor sin,
    int64_t rot_dim, bool interleaved, bool seq_first, bool is_bwd) {
    c10::cuda::CUDAGuard g(q.device());
    DISPATCH_PTX_TYPE(q.scalar_type(), launch_rope_qk, q, k, cos, sin, rot_dim, interleaved, seq_first, is_bwd);
}
torch::Tensor clamped_swiglu_fwd_cuda(torch::Tensor gate, torch::Tensor up, double alpha, double limit) {
    c10::cuda::CUDAGuard g(gate.device());
    auto out = torch::empty_like(gate);
    const int64_t N = gate.numel();
    if (N == 0) return out;
    const bool vec128 = ((reinterpret_cast<uintptr_t>(gate.data_ptr()) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(up.data_ptr()) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u);
    const int64_t grid = std::min<int64_t>((N + 1023) / 1024, kHopperSMs * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(gate.device().index());
    if (gate.scalar_type() == torch::kBFloat16) {
        clamped_swiglu_fwd_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(tcptr<__nv_bfloat16>(gate), tcptr<__nv_bfloat16>(up), tptr<__nv_bfloat16>(out), N, float(alpha), float(limit), vec128);
    } else if (gate.scalar_type() == torch::kHalf) {
        clamped_swiglu_fwd_kernel<__half><<<grid, 256, 0, stream>>>(tcptr<__half>(gate), tcptr<__half>(up), tptr<__half>(out), N, float(alpha), float(limit), vec128);
    } else {
        clamped_swiglu_fwd_kernel<float><<<grid, 256, 0, stream>>>(tcptr<float>(gate), tcptr<float>(up), tptr<float>(out), N, float(alpha), float(limit), vec128);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
std::vector<torch::Tensor> clamped_swiglu_bwd_cuda(
    torch::Tensor dout, torch::Tensor gate, torch::Tensor up, double alpha, double limit) {
    c10::cuda::CUDAGuard g(gate.device());
    auto dg = torch::empty_like(gate), du = torch::empty_like(up);
    const int64_t N = gate.numel();
    if (N == 0) return {dg, du};
    const bool vec128 = ((reinterpret_cast<uintptr_t>(dout.data_ptr()) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(gate.data_ptr()) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(up.data_ptr()) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(dg.data_ptr()) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(du.data_ptr()) & 15u) == 0u);
    const int64_t grid = std::min<int64_t>((N + 1023) / 1024, kHopperSMs * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(gate.device().index());
    if (gate.scalar_type() == torch::kBFloat16) {
        clamped_swiglu_bwd_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(tcptr<__nv_bfloat16>(dout), tcptr<__nv_bfloat16>(gate), tcptr<__nv_bfloat16>(up), tptr<__nv_bfloat16>(dg), tptr<__nv_bfloat16>(du), N, float(alpha), float(limit), vec128);
    } else if (gate.scalar_type() == torch::kHalf) {
        clamped_swiglu_bwd_kernel<__half><<<grid, 256, 0, stream>>>(tcptr<__half>(dout), tcptr<__half>(gate), tcptr<__half>(up), tptr<__half>(dg), tptr<__half>(du), N, float(alpha), float(limit), vec128);
    } else {
        clamped_swiglu_bwd_kernel<float><<<grid, 256, 0, stream>>>(tcptr<float>(dout), tcptr<float>(gate), tcptr<float>(up), tptr<float>(dg), tptr<float>(du), N, float(alpha), float(limit), vec128);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dg, du};
}
void rowwise_softcap_ce_inplace_cuda(
    torch::Tensor logits, torch::Tensor labels, torch::Tensor loss_out,
    c10::optional<torch::Tensor> corr_opt, c10::optional<torch::Tensor> rs_opt,
    int64_t ignore_index, double softcap, bool has_sc, double lscale, bool has_ls, bool has_rs, bool write_grad) {
    c10::cuda::CUDAGuard g(logits.device());
    if (logits.scalar_type() == torch::kBFloat16) {
        launch_ce_typed<__nv_bfloat16>(logits, labels, loss_out, corr_opt, rs_opt, ignore_index, float(softcap), has_sc, float(lscale), has_ls, has_rs, write_grad);
    } else if (logits.scalar_type() == torch::kHalf) {
        launch_ce_typed<__half>(logits, labels, loss_out, corr_opt, rs_opt, ignore_index, float(softcap), has_sc, float(lscale), has_ls, has_rs, write_grad);
    } else {
        launch_ce_typed<float>(logits, labels, loss_out, corr_opt, rs_opt, ignore_index, float(softcap), has_sc, float(lscale), has_ls, has_rs, write_grad);
    }
}
void compact_active_labels_cuda(
    torch::Tensor labels, torch::Tensor active_out, torch::Tensor pinned_total_cpu,
    int64_t ignore_index, int64_t vocab_size) {
    c10::cuda::CUDAGuard g(labels.device());
    const int64_t N = labels.numel();
    if (N == 0) { pinned_total_cpu.data_ptr<int64_t>()[0] = 0; return; }
    const int32_t n_blocks = static_cast<int32_t>(std::min<int64_t>(256, (N + 255) / 256));
    const int64_t chunk = (N + n_blocks - 1) / n_blocks;
    auto b_cnt = torch::empty({n_blocks}, labels.options().dtype(torch::kInt32));
    auto tot_d = torch::empty({1}, labels.options().dtype(torch::kInt64));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(labels.device().index());
    count_active_labels_kernel<<<n_blocks, 256, 0, stream>>>(
        labels.data_ptr<int64_t>(), b_cnt.data_ptr<int32_t>(), N, ignore_index, vocab_size, chunk);
    scatter_active_labels_kernel<<<n_blocks, 256, 0, stream>>>(
        labels.data_ptr<int64_t>(), b_cnt.data_ptr<int32_t>(), active_out.data_ptr<int64_t>(),
        tot_d.data_ptr<int64_t>(), N, ignore_index, vocab_size, chunk, n_blocks);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    C10_CUDA_CHECK(cudaMemcpyAsync(
        pinned_total_cpu.data_ptr<int64_t>(), tot_d.data_ptr<int64_t>(), sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
}
void set_l2_persist_window_cuda(torch::Tensor buf, bool enable) {
    if (!buf.is_cuda() || buf.nbytes() == 0) return;
    const int dev = buf.device().index();
    c10::cuda::CUDAGuard g(buf.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    cudaStreamAttrValue attr{};
    if (enable) {
        int max_p = 0;
        if (cudaDeviceGetAttribute(&max_p, cudaDevAttrMaxPersistingL2CacheSize, dev) != cudaSuccess || max_p <= 0) return;
        static int s_cfg[16] = {};
        if (dev >= 0 && dev < 16 && !s_cfg[dev]) {
            (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, std::min<size_t>(max_p, 38ULL * 1024ULL * 1024ULL));
            s_cfg[dev] = 1;
        }
        attr.accessPolicyWindow.base_ptr = buf.data_ptr();
        attr.accessPolicyWindow.num_bytes = std::min<size_t>(buf.nbytes(), static_cast<size_t>(max_p));
        attr.accessPolicyWindow.hitRatio = 1.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    } else {
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    }
    (void)cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
}
"""

_ext_lock = threading.Lock()
_ext_module: Any = None
_ext_build_dir: str | None = None
_active_label_streams: dict[int, torch.cuda.Stream] = {}
_active_label_pinned: dict[int, torch.Tensor] = {}
_active_label_last_evt: dict[int, torch.cuda.Event] = {}


def _is_hopper_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


def get_core_ptx_ext(force_reload: bool = False) -> Any:
    """Compile (once) and return the Hopper sm_90a PTX core extension; fails loudly on Hopper, skips non-Hopper."""
    global _ext_module, _ext_build_dir
    if not _is_hopper_cuda():
        return None
    if _ext_module is not None and not force_reload:
        return _ext_module
    with _ext_lock:
        if _ext_module is not None and not force_reload:
            return _ext_module
        sig = hashlib.sha256((_CORE_CPP_SRC + _CORE_CUDA_SRC).encode("utf-8")).hexdigest()[:12]
        mod_name = f"halo_core_sm90_ptx_ext_{sig}"
        build_dir = os.path.join(os.environ.get("TORCH_EXTENSIONS_DIR") or tempfile.gettempdir(), mod_name)
        Path(build_dir).mkdir(parents=True, exist_ok=True)
        _ext_build_dir = build_dir
        _ext_module = load_inline(
            name=mod_name,
            cpp_sources=_CORE_CPP_SRC,
            cuda_sources=_CORE_CUDA_SRC,
            functions=[
                "rmsnorm_fwd_cuda",
                "rmsnorm_bwd_cuda",
                "fused_add_rmsnorm_fwd_cuda",
                "fused_add_rmsnorm_bwd_cuda",
                "rope_qk_cuda",
                "clamped_swiglu_fwd_cuda",
                "clamped_swiglu_bwd_cuda",
                "rowwise_softcap_ce_inplace_cuda",
                "compact_active_labels_cuda",
                "set_l2_persist_window_cuda",
            ],
            extra_cflags=["-O3"],
            extra_cuda_cflags=[
                "-gencode=arch=compute_90a,code=sm_90a",
                "-O3",
                "-std=c++17",
                "--expt-relaxed-constexpr",
            ],
            build_directory=build_dir,
            verbose=False,
        )
        return _ext_module


def _can_use_ptx_cuda(t: torch.Tensor) -> bool:
    return t.is_cuda and t.dtype in _CUDA_PTX_DTYPES and get_core_ptx_ext() is not None


def _eager_rmsnorm_fwd(
    x_2d: torch.Tensor, weight: torch.Tensor | None, eps: float, weight_offset: float, mul_in_fp32: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    w_dt = _work_dtype(x_2d)
    xf = x_2d.to(w_dt)
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    xh = xf * rstd
    if weight is not None:
        wf = weight.to(w_dt) + float(weight_offset)
        y = (xh * wf).to(x_2d.dtype) if mul_in_fp32 or w_dt == torch.float64 else xh.to(x_2d.dtype) * wf.to(x_2d.dtype)
    else:
        y = xh.to(x_2d.dtype)
    return y, rstd.squeeze(-1)


def _eager_rmsnorm_bwd(
    dy_2d: torch.Tensor,
    dh_2d: torch.Tensor | None,
    x_2d: torch.Tensor,
    weight: torch.Tensor | None,
    rstd: torch.Tensor,
    weight_offset: float,
    need_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    w_dt = _work_dtype(x_2d)
    xf, dyf, rs = x_2d.to(w_dt), dy_2d.to(w_dt), rstd.to(w_dt).unsqueeze(-1)
    xh = xf * rs
    g = dyf * (weight.to(w_dt) + float(weight_offset)) if weight is not None else dyf
    dxf = rs * (g - xh * (g * xh).mean(dim=-1, keepdim=True))
    if dh_2d is not None:
        dxf = dxf + dh_2d.to(w_dt)
    dw = (dyf * xh).sum(dim=0).to(weight.dtype) if (weight is not None and need_dw) else None
    return dxf.to(x_2d.dtype), dw


def _normalize_cos_sin_3d(
    cos: torch.Tensor, sin: torch.Tensor, bsz: int, seq: int
) -> tuple[torch.Tensor, torch.Tensor]:
    if cos.ndim == 2:
        cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    elif cos.ndim == 4:
        cos, sin = cos.squeeze(1), sin.squeeze(1)
    if cos.ndim != 3 or cos.shape[0] not in (1, bsz) or cos.shape[1] < seq:
        raise ValueError(f"Incompatible cos shape {tuple(cos.shape)} for B={bsz}, S={seq}.")
    return cos[:, :seq, :].contiguous(), sin[:, :seq, :].contiguous()


def _eager_rope_one(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rot_dim: int,
    interleaved: bool,
    seq_first: bool,
    is_bwd: bool,
) -> torch.Tensor:
    w_dt = _work_dtype(x)
    bsz, seq, dim = x.shape[0], (x.shape[1] if seq_first else x.shape[2]), x.shape[-1]
    c3, s3 = _normalize_cos_sin_3d(cos, sin, bsz, seq)
    half_rot = rot_dim // 2
    c_half = (c3[..., 0::2] if interleaved else c3[..., :half_rot]) if c3.shape[-1] == rot_dim else c3[..., :half_rot]
    s_half = (s3[..., 0::2] if interleaved else s3[..., :half_rot]) if c3.shape[-1] == rot_dim else s3[..., :half_rot]
    c_b = c_half.unsqueeze(2 if seq_first else 1).to(w_dt)
    s_b = s_half.unsqueeze(2 if seq_first else 1).to(w_dt)
    xf = x.to(w_dt)
    x_rot = xf[..., :rot_dim]
    x0, x1 = (x_rot[..., 0::2], x_rot[..., 1::2]) if interleaved else (x_rot[..., :half_rot], x_rot[..., half_rot:])
    y0, y1 = (x0 * c_b + x1 * s_b, -x0 * s_b + x1 * c_b) if is_bwd else (x0 * c_b - x1 * s_b, x0 * s_b + x1 * c_b)
    y_rot = torch.stack((y0, y1), dim=-1).flatten(-2) if interleaved else torch.cat((y0, y1), dim=-1)
    y = torch.cat((y_rot, xf[..., rot_dim:]), dim=-1) if rot_dim < dim else y_rot
    return y.to(x.dtype)


class _PTXRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, weight: torch.Tensor | None, eps: float, weight_offset: float, mul_in_fp32: bool
    ):
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        w_c = weight.contiguous().to(x_2d.dtype) if weight is not None else None
        if _can_use_ptx_cuda(x_2d):
            y_2d, rstd = get_core_ptx_ext().rmsnorm_fwd_cuda(
                x_2d, w_c, float(eps), float(weight_offset), bool(mul_in_fp32)
            )
        else:
            y_2d, rstd = _eager_rmsnorm_fwd(x_2d, w_c, float(eps), float(weight_offset), bool(mul_in_fp32))
        ctx.save_for_backward(x_2d, w_c if w_c is not None else torch.empty(0, device=x.device), rstd)
        ctx.meta = (orig_shape, weight is not None, weight.dtype if weight is not None else None, float(weight_offset))
        return y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        x_2d, w_s, rstd = ctx.saved_tensors
        orig_shape, has_w, w_dtype, weight_offset = ctx.meta
        w_c = w_s if has_w else None
        dy_2d = dy.contiguous().view(-1, orig_shape[-1]).to(x_2d.dtype)
        need_dw = bool(has_w and ctx.needs_input_grad[1])
        if _can_use_ptx_cuda(x_2d):
            dx_2d, dw_o = get_core_ptx_ext().rmsnorm_bwd_cuda(dy_2d, x_2d, w_c, rstd, weight_offset, need_dw)
            dw = dw_o.to(w_dtype) if (need_dw and dw_o is not None and dw_o.numel() > 0) else None
        else:
            dx_2d, dw_r = _eager_rmsnorm_bwd(dy_2d, None, x_2d, w_c, rstd, weight_offset, need_dw)
            dw = dw_r.to(w_dtype) if (dw_r is not None and w_dtype is not None) else None
        return dx_2d.view(orig_shape), dw, None, None, None


def ptx_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-6,
    *,
    weight_offset: float = 0.0,
    mul_in_fp32: bool = True,
) -> torch.Tensor:
    """Single-launch Hopper sm_90a PTX RMSNorm with deterministic Last-CTA backward."""
    x_l, w_l = _unwrap_dtensor(x), _unwrap_dtensor(weight)
    assert x_l is not None
    return _PTXRMSNormFn.apply(x_l, w_l, float(eps), float(weight_offset), bool(mul_in_fp32))


class _PTXFusedAddRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor | None,
        eps: float,
        weight_offset: float,
        mul_in_fp32: bool,
    ):
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        r_2d = residual.contiguous().to(x_2d.dtype).view(-1, orig_shape[-1])
        w_c = weight.contiguous().to(x_2d.dtype) if weight is not None else None
        if _can_use_ptx_cuda(x_2d):
            y_2d, h_2d, rstd = get_core_ptx_ext().fused_add_rmsnorm_fwd_cuda(
                x_2d, r_2d, w_c, float(eps), float(weight_offset), bool(mul_in_fp32)
            )
        else:
            h_2d = (x_2d.to(_work_dtype(x_2d)) + r_2d.to(_work_dtype(x_2d))).to(x_2d.dtype)
            y_2d, rstd = _eager_rmsnorm_fwd(h_2d, w_c, float(eps), float(weight_offset), bool(mul_in_fp32))
        ctx.save_for_backward(h_2d, w_c if w_c is not None else torch.empty(0, device=x.device), rstd)
        ctx.meta = (
            orig_shape,
            residual.dtype,
            weight is not None,
            weight.dtype if weight is not None else None,
            float(weight_offset),
        )
        return y_2d.view(orig_shape), h_2d.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor, dh: torch.Tensor | None):
        h_2d, w_s, rstd = ctx.saved_tensors
        orig_shape, res_dtype, has_w, w_dtype, weight_offset = ctx.meta
        w_c = w_s if has_w else None
        dy_2d = dy.contiguous().view(-1, orig_shape[-1]).to(h_2d.dtype)
        dh_2d = dh.contiguous().view(-1, orig_shape[-1]).to(h_2d.dtype) if dh is not None else None
        need_dw = bool(has_w and ctx.needs_input_grad[2])
        if _can_use_ptx_cuda(h_2d):
            dx_2d, dw_o = get_core_ptx_ext().fused_add_rmsnorm_bwd_cuda(
                dy_2d, dh_2d, h_2d, w_c, rstd, weight_offset, need_dw
            )
            dw = dw_o.to(w_dtype) if (need_dw and dw_o is not None and dw_o.numel() > 0) else None
        else:
            dx_2d, dw_r = _eager_rmsnorm_bwd(dy_2d, dh_2d, h_2d, w_c, rstd, weight_offset, need_dw)
            dw = dw_r.to(w_dtype) if (dw_r is not None and w_dtype is not None) else None
        dx = dx_2d.view(orig_shape)
        return dx, dx.to(res_dtype), dw, None, None, None


def ptx_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-6,
    *,
    weight_offset: float = 0.0,
    mul_in_fp32: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ResidualAdd + RMSNorm with single-launch deterministic Last-CTA backward."""
    x_l, r_l, w_l = _unwrap_dtensor(x), _unwrap_dtensor(residual), _unwrap_dtensor(weight)
    assert x_l is not None and r_l is not None
    return _PTXFusedAddRMSNormFn.apply(x_l, r_l, w_l, float(eps), float(weight_offset), bool(mul_in_fp32))


class _PTXRoPEQKFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        rot_dim: int,
        interleaved: bool,
        seq_first: bool,
    ):
        bsz, seq = q.shape[0], (q.shape[1] if seq_first else q.shape[2])
        c3, s3 = _normalize_cos_sin_3d(cos, sin, bsz, seq)
        if _can_use_ptx_cuda(q) and k.dtype == q.dtype and q.stride(-1) == 1 and k.stride(-1) == 1:
            c3_t, s3_t = c3.to(q.dtype), s3.to(q.dtype)
            q_out, k_out = get_core_ptx_ext().rope_qk_cuda(
                q, k, c3_t, s3_t, int(rot_dim), bool(interleaved), bool(seq_first), False
            )
            ctx.save_for_backward(c3_t, s3_t)
        else:
            q_out = _eager_rope_one(q, c3, s3, int(rot_dim), bool(interleaved), bool(seq_first), False)
            k_out = _eager_rope_one(k, c3, s3, int(rot_dim), bool(interleaved), bool(seq_first), False)
            ctx.save_for_backward(c3, s3)
        ctx.meta = (int(rot_dim), bool(interleaved), bool(seq_first))
        return q_out, k_out

    @staticmethod
    def backward(ctx: Any, dq: torch.Tensor, dk: torch.Tensor):
        c3, s3 = ctx.saved_tensors
        rot_dim, interleaved, seq_first = ctx.meta
        if _can_use_ptx_cuda(dq) and dk.dtype == dq.dtype and dq.stride(-1) == 1 and dk.stride(-1) == 1:
            dq_in, dk_in = get_core_ptx_ext().rope_qk_cuda(
                dq, dk, c3.to(dq.dtype), s3.to(dq.dtype), rot_dim, interleaved, seq_first, True
            )
        else:
            dq_in = _eager_rope_one(dq, c3, s3, rot_dim, interleaved, seq_first, True)
            dk_in = _eager_rope_one(dk, c3, s3, rot_dim, interleaved, seq_first, True)
        return dq_in, dk_in, None, None, None, None, None


def ptx_rope_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    rot_dim: int | None = None,
    interleaved: bool = False,
    seq_first: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch Hopper PTX Q+K RoPE supporting BSHD and BHSD layouts."""
    q_l, k_l, c_l, s_l = _unwrap_dtensor(q), _unwrap_dtensor(k), _unwrap_dtensor(cos), _unwrap_dtensor(sin)
    assert q_l is not None and k_l is not None and c_l is not None and s_l is not None
    return _PTXRoPEQKFn.apply(
        q_l, k_l, c_l, s_l, int(q_l.shape[-1] if rot_dim is None else rot_dim), bool(interleaved), bool(seq_first)
    )


def ptx_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop-in replacement for transformers ``apply_rotary_pos_emb`` backed by ``ptx_rope_qk``."""
    del position_ids
    return ptx_rope_qk(q, k, cos, sin, seq_first=(unsqueeze_dim == 2))


class _PTXClampedSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gate: torch.Tensor, up: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
        g_c, u_c = gate.contiguous(), up.contiguous().to(gate.dtype)
        if _can_use_ptx_cuda(g_c):
            out = get_core_ptx_ext().clamped_swiglu_fwd_cuda(g_c, u_c, float(alpha), float(limit))
        else:
            w_dt = _work_dtype(g_c)
            gc = g_c.to(w_dt).clamp(max=float(limit))
            uc = u_c.to(w_dt).clamp(min=-float(limit), max=float(limit))
            out = ((uc + 1.0) * (gc * torch.sigmoid(gc * float(alpha)))).to(g_c.dtype)
        ctx.save_for_backward(g_c, u_c)
        ctx.meta = (up.dtype, float(alpha), float(limit))
        return out

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        g_c, u_c = ctx.saved_tensors
        up_dtype, alpha, limit = ctx.meta
        do_c = dout.contiguous().to(g_c.dtype)
        if _can_use_ptx_cuda(g_c):
            dg, du = get_core_ptx_ext().clamped_swiglu_bwd_cuda(do_c, g_c, u_c, alpha, limit)
            return dg, du.to(up_dtype), None, None
        w_dt = _work_dtype(g_c)
        gw, uw, dw = g_c.to(w_dt), u_c.to(w_dt), do_c.to(w_dt)
        gc, uc = gw.clamp(max=limit), uw.clamp(min=-limit, max=limit)
        s = torch.sigmoid(gc * alpha)
        dglu = s + gc * alpha * s * (1.0 - s)
        dg = torch.where(gw <= limit, dw * (uc + 1.0) * dglu, torch.zeros_like(dw)).to(g_c.dtype)
        du = torch.where((uw >= -limit) & (uw <= limit), dw * gc * s, torch.zeros_like(dw)).to(up_dtype)
        return dg, du, None, None


def ptx_fused_glu_act(
    gate: torch.Tensor,
    up: torch.Tensor | None = None,
    act_kind: int | str = GLU_ACT_CLAMPED_SWIGLU,
    *,
    alpha: float = 1.702,
    limit: float = 7.0,
) -> torch.Tensor:
    """Vectorized 128-bit Hopper PTX Clamped-SwiGLU op (ETP fallback)."""
    del act_kind
    g_l, u_l = _unwrap_dtensor(gate), _unwrap_dtensor(up)
    assert g_l is not None and u_l is not None
    return _PTXClampedSwiGLUFn.apply(g_l, u_l, float(alpha), float(limit))


def _select_gemm_dtype(hidden: torch.Tensor, weight: torch.Tensor) -> torch.dtype:
    if hidden.is_cuda:
        if hidden.dtype in _TENSOR_CORE_HALF_DTYPES:
            return hidden.dtype
        return weight.dtype if weight.dtype in _TENSOR_CORE_HALF_DTYPES else torch.float32
    if hidden.dtype == torch.float64 or weight.dtype == torch.float64:
        return torch.float64
    return (
        hidden.dtype if (hidden.dtype in _TENSOR_CORE_HALF_DTYPES and weight.dtype == hidden.dtype) else torch.float32
    )


def _resolve_chunk_rows(
    requested: int, vocab_size: int, elem_bytes: int, device: torch.device, override_bytes: int | None
) -> int:
    if override_bytes is not None:
        budget = max(16 * 1024 * 1024, int(override_bytes))
    elif device.type == "cuda" and _is_hopper_cuda():
        # Optimal HBM3 roofline at V=201k: B_tile=1024 avoids 14x W+dW HBM3 reloads while h_c (5.9 MB) stays pinned in L2.
        budget = HOPPER_CHUNK_BUFFER_BYTES
    elif device.type == "cuda":
        budget = MAX_CHUNK_BUFFER_BYTES
    else:
        budget = LOW_VRAM_CHUNK_BUFFER_BYTES
    row_bytes = max(1, vocab_size * max(2, elem_bytes))
    raw = max(MIN_DYNAMIC_CHUNK_ROWS, budget // row_bytes)
    capped = (raw // 64) * 64 if raw >= 64 else raw
    return max(1, min(int(requested), capped))


def _accum_weight_grad(grad_w: torch.Tensor, dx_c: torch.Tensor, h_c: torch.Tensor, *, is_first: bool) -> None:
    if dx_c.is_cuda and dx_c.dtype in _TENSOR_CORE_HALF_DTYPES and grad_w.dtype == torch.float32:
        if is_first:
            torch.mm(dx_c.t(), h_c, out_dtype=torch.float32, out=grad_w)
        else:
            torch.addmm(grad_w, dx_c.t(), h_c, out_dtype=torch.float32, out=grad_w)
    elif dx_c.dtype == grad_w.dtype:
        if is_first:
            torch.mm(dx_c.t(), h_c, out=grad_w)
        else:
            grad_w.addmm_(dx_c.t(), h_c)
    else:
        dt = grad_w.dtype
        if is_first:
            torch.mm(dx_c.to(dt).t(), h_c.to(dt), out=grad_w)
        else:
            grad_w.addmm_(dx_c.to(dt).t(), h_c.to(dt))


def _eager_rowwise_ce(
    logits_c: torch.Tensor,
    y_c: torch.Tensor,
    *,
    ignore_index: int,
    softcap: float | None,
    logit_scale: float | None,
    write_grad: bool,
    compute_correct: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    acc_dt = _work_dtype(logits_c)
    x = logits_c.to(acc_dt) * (float(logit_scale) if logit_scale is not None else 1.0)
    t = torch.tanh(x / float(softcap)) if softcap is not None else None
    z = float(softcap) * t if (t is not None and softcap is not None) else x
    valid = (y_c != ignore_index) & (y_c >= 0) & (y_c < logits_c.shape[1])
    safe_y = torch.where(valid, y_c, 0)
    lse = torch.logsumexp(z, dim=-1)
    loss_rows = torch.where(valid, lse - z.gather(1, safe_y.unsqueeze(1)).squeeze(1), torch.zeros_like(lse))
    corr_rows = (
        torch.where(valid, (z.argmax(dim=-1) == safe_y).to(torch.float32), torch.zeros_like(lse, dtype=torch.float32))
        if compute_correct
        else None
    )
    if write_grad:
        probs = torch.exp(z - lse.unsqueeze(1))
        probs.scatter_add_(1, safe_y.unsqueeze(1), -valid.to(acc_dt).unsqueeze(1))
        dx = (probs * (1.0 - t * t) if t is not None else probs) * (
            float(logit_scale) if logit_scale is not None else 1.0
        )
        logits_c.copy_(torch.where(valid.unsqueeze(1), dx, torch.zeros_like(dx)).to(logits_c.dtype))
    return loss_rows, corr_rows


class _PTXCublasActiveSoftcapCEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        bias: torch.Tensor | None,
        active_indices: torch.Tensor | None,
        softcap: float | None,
        unpadded_vocab_size: int | None,
        hidden_scale: float | None,
        logit_scale: float | None,
        ignore_index: int,
        reduction: str,
        chunk_rows: int,
        max_buffer_bytes: int | None,
        return_token_accuracy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_h_shape = hidden.shape
        h_dim, full_v = orig_h_shape[-1], weight.shape[0]
        if weight.shape[1] != h_dim:
            raise ValueError(f"weight hidden dim ({weight.shape[1]}) != hidden dim ({h_dim}).")
        h_flat = hidden.reshape(-1, h_dim)
        y_flat = labels.reshape(-1).to(dtype=torch.long)
        n_total = h_flat.shape[0]
        v_eff = (
            int(unpadded_vocab_size)
            if (unpadded_vocab_size is not None and 0 < int(unpadded_vocab_size) < full_v)
            else full_v
        )
        w_eff = weight[:v_eff] if v_eff < full_v else weight
        b_eff = (bias[:v_eff] if v_eff < full_v else bias) if bias is not None else None
        gemm_dt = _select_gemm_dtype(h_flat, w_eff)
        acc_dt = _work_dtype(torch.empty((), dtype=gemm_dt))

        if active_indices is not None:
            act_idx = active_indices.reshape(-1).to(dtype=torch.long)
            h_work, y_work = h_flat.index_select(0, act_idx), y_flat.index_select(0, act_idx)
        else:
            act_idx, h_work, y_work = None, h_flat, y_flat
        m_work = h_work.shape[0]
        eff_chunk = _resolve_chunk_rows(
            chunk_rows, v_eff, torch.empty((), dtype=gemm_dt).element_size(), h_flat.device, max_buffer_bytes
        )

        need_dh, need_dw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        need_db = bool(bias is not None and ctx.needs_input_grad[3])
        write_grad = (reduction in ("mean", "sum")) and (need_dh or need_dw or need_db)

        w_c = (w_eff if w_eff.dtype == gemm_dt else w_eff.to(gemm_dt)).contiguous()
        b_c = None if b_eff is None else (b_eff if b_eff.dtype == gemm_dt else b_eff.to(gemm_dt)).contiguous()
        has_hs = hidden_scale is not None and float(hidden_scale) != 1.0
        hs_val = float(hidden_scale) if has_hs and hidden_scale is not None else 1.0
        has_ls = logit_scale is not None and float(logit_scale) != 1.0
        ls_val = float(logit_scale) if has_ls and logit_scale is not None else 1.0
        has_sc = softcap is not None and float(softcap) > 0.0
        sc_val = float(softcap) if has_sc and softcap is not None else 1.0

        loss_work = torch.zeros((m_work,), device=h_flat.device, dtype=acc_dt)
        corr_work = (
            torch.zeros((m_work,), device=h_flat.device, dtype=torch.float32) if return_token_accuracy else None
        )
        grad_h_work = (
            torch.empty((m_work, h_dim), device=h_flat.device, dtype=gemm_dt) if (write_grad and need_dh) else None
        )
        dw_dt = gemm_dt if (weight.dtype == gemm_dt and gemm_dt in _TENSOR_CORE_HALF_DTYPES) else acc_dt
        grad_w = (
            (
                torch.empty((v_eff, h_dim), device=weight.device, dtype=dw_dt)
                if m_work > 0
                else torch.zeros((v_eff, h_dim), device=weight.device, dtype=dw_dt)
            )
            if (write_grad and need_dw)
            else None
        )
        grad_b = torch.zeros((v_eff,), device=weight.device, dtype=acc_dt) if (write_grad and need_db) else None

        ext = get_core_ptx_ext() if (h_flat.is_cuda and gemm_dt in _CUDA_PTX_DTYPES) else None
        if m_work > 0:
            logits_buf = torch.empty((min(m_work, eff_chunk), v_eff), device=h_flat.device, dtype=gemm_dt)
            can_pin = ext is not None and not torch.cuda.is_current_stream_capturing()
            pin_logits = can_pin and logits_buf.nbytes() <= 38 * 1024 * 1024
            if pin_logits:
                ext.set_l2_persist_window_cuda(logits_buf, True)
            try:
                for start in range(0, m_work, eff_chunk):
                    end = min(start + eff_chunk, m_work)
                    h_c = h_work[start:end]
                    h_c = (h_c if h_c.dtype == gemm_dt else h_c.to(gemm_dt)).contiguous()
                    if has_hs:
                        h_c = (h_c.to(acc_dt) * hs_val).to(gemm_dt)
                    y_c = y_work[start:end].contiguous()
                    pin_h = can_pin and (not pin_logits) and h_c.nbytes() <= 38 * 1024 * 1024
                    if pin_h:
                        ext.set_l2_persist_window_cuda(h_c, True)
                    logits_c = logits_buf[: end - start]
                    if b_c is None:
                        torch.mm(h_c, w_c.t(), out=logits_c)
                    else:
                        torch.addmm(b_c, h_c, w_c.t(), out=logits_c)
                    corr_s = corr_work[start:end] if corr_work is not None else None
                    if ext is not None:
                        ext.rowwise_softcap_ce_inplace_cuda(
                            logits_c,
                            y_c,
                            loss_work[start:end],
                            corr_s,
                            None,
                            int(ignore_index),
                            sc_val,
                            has_sc,
                            ls_val,
                            has_ls,
                            False,
                            write_grad,
                        )
                    else:
                        lc, cc = _eager_rowwise_ce(
                            logits_c,
                            y_c,
                            ignore_index=int(ignore_index),
                            softcap=sc_val if has_sc else None,
                            logit_scale=ls_val if has_ls else None,
                            write_grad=write_grad,
                            compute_correct=return_token_accuracy,
                        )
                        loss_work[start:end] = lc
                        if corr_s is not None and cc is not None:
                            corr_s.copy_(cc)
                    if write_grad:
                        if need_dh and grad_h_work is not None:
                            torch.mm(logits_c, w_c, out=grad_h_work[start:end])
                            if has_hs:
                                grad_h_work[start:end].mul_(hs_val)
                        if need_dw and grad_w is not None:
                            _accum_weight_grad(grad_w, logits_c, h_c, is_first=(start == 0))
                        if need_db and grad_b is not None:
                            grad_b.add_(logits_c.to(acc_dt).sum(dim=0))
            finally:
                if can_pin:
                    ext.set_l2_persist_window_cuda(logits_buf, False)
            del logits_buf

        valid_src = y_work if act_idx is not None else y_flat
        valid_f32 = (
            ((valid_src != ignore_index) & (valid_src >= 0) & (valid_src < v_eff)).to(torch.float32).sum()
            if (reduction == "mean" or return_token_accuracy)
            else None
        )
        token_acc = (
            corr_work.sum() / valid_f32.clamp(min=1.0)
            if (return_token_accuracy and corr_work is not None and valid_f32 is not None)
            else torch.empty(0, device=h_flat.device, dtype=torch.float32)
        )
        ctx.mark_non_differentiable(token_acc)

        if reduction == "none":
            full_loss = (
                torch.zeros((n_total,), device=h_flat.device, dtype=acc_dt) if act_idx is not None else loss_work
            )
            if act_idx is not None:
                full_loss.index_copy_(0, act_idx, loss_work)
            ctx.save_for_backward(None, None, None, None)
            ctx.meta = (
                orig_h_shape,
                hidden.dtype,
                weight.dtype,
                bias.dtype if bias is not None else None,
                full_v,
                v_eff,
            )
            return full_loss.view(labels.shape), token_acc

        inv_denom = (
            valid_f32.to(acc_dt).clamp(min=1.0).reciprocal()
            if (reduction == "mean" and valid_f32 is not None)
            else torch.ones((), device=h_flat.device, dtype=acc_dt)
        )
        out_loss = loss_work.sum() * inv_denom if reduction == "mean" else loss_work.sum()
        if write_grad and need_dh and grad_h_work is not None:
            if act_idx is not None:
                grad_h_flat = torch.zeros((n_total, h_dim), device=h_flat.device, dtype=gemm_dt)
                grad_h_flat.index_copy_(0, act_idx, grad_h_work)
            else:
                grad_h_flat = grad_h_work
        else:
            grad_h_flat = None

        ctx.save_for_backward(grad_h_flat, grad_w, grad_b, inv_denom)
        ctx.meta = (orig_h_shape, hidden.dtype, weight.dtype, bias.dtype if bias is not None else None, full_v, v_eff)
        return out_loss, token_acc

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor, _grad_acc: torch.Tensor | None):
        grad_h_flat, grad_w, grad_b, inv_denom = ctx.saved_tensors
        orig_h_shape, h_dt, w_dt, b_dt, full_v, v_eff = ctx.meta
        scale = grad_output.to(inv_denom.dtype) * inv_denom
        grad_h = (
            (grad_h_flat.to(inv_denom.dtype) * scale).to(h_dt).view(orig_h_shape) if grad_h_flat is not None else None
        )
        grad_wt = None
        if grad_w is not None:
            gw = grad_w.mul_(scale.to(grad_w.dtype)) if grad_w.dtype == w_dt else (grad_w * scale).to(w_dt)
            if v_eff < full_v:
                grad_wt = torch.zeros((full_v, gw.shape[1]), device=gw.device, dtype=w_dt)
                grad_wt[:v_eff] = gw
            else:
                grad_wt = gw
        grad_bi = None
        if grad_b is not None and b_dt is not None:
            gb = (grad_b * scale).to(b_dt)
            if v_eff < full_v:
                grad_bi = torch.zeros((full_v,), device=gb.device, dtype=b_dt)
                grad_bi[:v_eff] = gb
            else:
                grad_bi = gb
        return grad_h, grad_wt, None, grad_bi, None, None, None, None, None, None, None, None, None, None


def launch_async_active_labels(
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    *,
    vocab_size: int,
    ignore_index: int = LABEL_IGNORE_INDEX,
) -> tuple[torch.Tensor, torch.Tensor, torch.cuda.Event, int, torch.Tensor] | None:
    """Overlap deterministic GPU active-label compaction on a side stream before backbone forward (0 main-stream sync)."""
    if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing():
        return None
    ext = get_core_ptx_ext()
    if ext is None:
        return None
    raw = shift_labels if shift_labels is not None else (labels[..., 1:] if labels is not None else None)
    if raw is None or not raw.is_cuda or raw.numel() == 0:
        return None
    dev = raw.device
    dev_idx = int(dev.index if dev.index is not None else torch.cuda.current_device())
    aux_stream = _active_label_streams.setdefault(dev_idx, torch.cuda.Stream(device=dev))
    pinned_cnt = _active_label_pinned.get(dev_idx)
    if pinned_cnt is None:
        pinned_cnt = torch.empty((1,), dtype=torch.int64, pin_memory=True)
        _active_label_pinned[dev_idx] = pinned_cnt
    if (prev_evt := _active_label_last_evt.get(dev_idx)) is not None:
        prev_evt.synchronize()

    cur_stream = torch.cuda.current_stream(dev)
    ready_evt = torch.cuda.Event()
    ready_evt.record(cur_stream)
    raw.record_stream(aux_stream)
    total_rows = int(raw.numel())
    with torch.cuda.stream(aux_stream):
        aux_stream.wait_event(ready_evt)
        y_flat = raw.to(dtype=torch.long).contiguous().reshape(-1)
        indices_buf = torch.empty((total_rows,), device=dev, dtype=torch.long)
        ext.compact_active_labels_cuda(y_flat, indices_buf, pinned_cnt, int(ignore_index), int(vocab_size))
        done_evt = torch.cuda.Event()
        done_evt.record(aux_stream)
    indices_buf.record_stream(cur_stream)
    _active_label_last_evt[dev_idx] = done_evt
    return (indices_buf, pinned_cnt, done_evt, total_rows, y_flat)


def finish_async_active_labels(
    handle: tuple[torch.Tensor, torch.Tensor, torch.cuda.Event, int, torch.Tensor] | None, expected_rows: int
) -> torch.Tensor | None:
    """Resolve an overlapped active-label compaction handle without stalling the main compute stream."""
    if handle is None:
        return None
    indices_buf, pinned_cnt, done_evt, total_rows, _keepalive = handle
    done_evt.synchronize()
    torch.cuda.current_stream(indices_buf.device).wait_event(done_evt)
    if total_rows != expected_rows:
        return None
    m_active = int(pinned_cnt.item())
    return indices_buf[:m_active] if m_active < total_rows else None


def ptx_cublas_active_softcap_ce(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    softcap: float | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    *,
    bias: torch.Tensor | None = None,
    active_indices: torch.Tensor | None = None,
    unpadded_vocab_size: int | None = None,
    hidden_scale: float | None = None,
    logit_scale: float | None = None,
    reduction: str = "mean",
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    max_buffer_bytes: int | None = None,
    return_token_accuracy: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """cuBLAS active-row GEMM + raw sm_90a PTX online-softmax in-place softcap CE (0 Triton, 0 D2H sync)."""
    if reduction not in _VALID_REDUCTIONS:
        raise ValueError(f"Unsupported reduction={reduction!r}; expected one of {sorted(_VALID_REDUCTIONS)}.")
    h_l, w_l, y_l = _unwrap_dtensor(hidden), _unwrap_dtensor(weight), _unwrap_dtensor(labels)
    assert h_l is not None and w_l is not None and y_l is not None
    loss, acc = _PTXCublasActiveSoftcapCEFn.apply(
        h_l,
        w_l,
        y_l,
        _unwrap_dtensor(bias),
        _unwrap_dtensor(active_indices),
        softcap,
        unpadded_vocab_size,
        hidden_scale,
        logit_scale,
        int(ignore_index),
        reduction,
        int(chunk_rows),
        max_buffer_bytes,
        bool(return_token_accuracy),
    )
    return (loss, acc) if return_token_accuracy else loss


def causal_lm_ptx_softcap_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    lm_head_bias: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    active_indices: torch.Tensor | None = None,
    num_items_in_batch: int | float | torch.Tensor | None = None,
    softcap: float | None = None,
    unpadded_vocab_size: int | None = None,
    hidden_scale: float | None = None,
    logit_scale: float | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    return_token_accuracy: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Drop-in causal-LM fused cuBLAS + PTX softcap CE loss with next-token shifting and zero D2H sync."""
    if shift_labels is None:
        if labels is None:
            raise ValueError("Either labels or shift_labels must be provided.")
        hidden_states = hidden_states[..., :-1, :]
        shift_labels = labels[..., 1:]
    out = ptx_cublas_active_softcap_ce(
        hidden_states,
        lm_head_weight,
        shift_labels,
        softcap=softcap,
        ignore_index=ignore_index,
        bias=lm_head_bias,
        active_indices=active_indices,
        unpadded_vocab_size=unpadded_vocab_size,
        hidden_scale=hidden_scale,
        logit_scale=logit_scale,
        reduction="sum" if num_items_in_batch is not None else "mean",
        chunk_rows=chunk_rows,
        return_token_accuracy=return_token_accuracy,
    )
    loss, token_acc = out if return_token_accuracy else (out, None)
    if num_items_in_batch is not None:
        raw_d = _unwrap_dtensor(num_items_in_batch) if isinstance(num_items_in_batch, torch.Tensor) else None
        denom = (
            raw_d.to(device=loss.device, dtype=loss.dtype)
            if raw_d is not None
            else torch.tensor(float(num_items_in_batch), device=loss.device, dtype=loss.dtype)
        )
        loss = loss / denom.clamp(min=1.0)
    if return_token_accuracy:
        assert token_acc is not None
        return loss, token_acc
    return loss
