"""Hopper (sm_90a) raw CUDA C++ and inline PTX RMSNorm and rowwise softcap cross-entropy kernels."""

from __future__ import annotations

import fcntl
import hashlib
import tempfile
import threading
from pathlib import Path
from typing import Any

import torch
from torch.utils.cpp_extension import load_inline

# ============================================================================
# Constants
# ============================================================================
LABEL_IGNORE_INDEX = -100
DEFAULT_CHUNK_ROWS = 2048
MIN_DYNAMIC_CHUNK_ROWS = 256
MAX_CHUNK_BUFFER_BYTES = 512 * 1024 * 1024
LOW_VRAM_CHUNK_BUFFER_BYTES = 128 * 1024 * 1024
_TENSOR_CORE_HALF_DTYPES = (torch.bfloat16, torch.float16)
_CUDA_PTX_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_VALID_REDUCTIONS = frozenset({"mean", "sum", "none"})


def _is_sharded_or_partial_dtensor(tensor: torch.Tensor | None) -> bool:
    """True when ``tensor`` is a sharded or partial ``DTensor`` across >1 ranks (never call ``.full_tensor()``)."""
    if tensor is None or not callable(getattr(tensor, "to_local", None)):
        return False
    mesh = getattr(tensor, "device_mesh", None)
    if mesh is None or mesh.size() <= 1:
        return False
    placements = getattr(tensor, "placements", ())
    return any(
        getattr(p, "is_shard", lambda: False)() or getattr(p, "is_partial", lambda: False)() for p in placements
    )


def _unwrap_dtensor(tensor: torch.Tensor | None) -> torch.Tensor | None:
    """Unwrap a replicated ``DTensor`` locally without ever calling ``.full_tensor()`` on sharded tensors."""
    if tensor is None:
        return None
    to_local = getattr(tensor, "to_local", None)
    if not callable(to_local):
        return tensor
    if _is_sharded_or_partial_dtensor(tensor):
        raise RuntimeError(
            "Sharded or partial DTensor cannot be silently unwrapped via .full_tensor() in sm90_ptx_norms_and_loss."
        )
    return to_local()


def _work_dtype(t: torch.Tensor) -> torch.dtype:
    return torch.float64 if t.dtype == torch.float64 else torch.float32


# ============================================================================
# Raw CUDA C++ + Inline PTX Source (Zero External Dependencies)
# ============================================================================
_CORE_CPP_SRC = r"""
#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> rmsnorm_fwd_cuda(
    torch::Tensor x,
    c10::optional<torch::Tensor> weight_opt,
    double eps,
    double weight_offset,
    bool mul_in_fp32
);

std::vector<torch::Tensor> rmsnorm_bwd_cuda(
    torch::Tensor dy,
    torch::Tensor x,
    c10::optional<torch::Tensor> weight_opt,
    torch::Tensor rstd,
    double weight_offset,
    bool need_dw
);

void rowwise_softcap_ce_inplace_cuda(
    torch::Tensor logits,
    torch::Tensor labels,
    torch::Tensor loss_out,
    c10::optional<torch::Tensor> row_scale_opt,
    c10::optional<torch::Tensor> correct_out_opt,
    int64_t ignore_index,
    int64_t zero_end_col,
    double softcap,
    bool has_softcap,
    double logit_scale,
    bool has_logit_scale,
    bool has_row_scale,
    bool write_grad
);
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

namespace {

template <typename T>
inline T* typed_ptr(torch::Tensor& t);

template <>
inline float* typed_ptr<float>(torch::Tensor& t) {
    return t.data_ptr<float>();
}
template <>
inline __nv_bfloat16* typed_ptr<__nv_bfloat16>(torch::Tensor& t) {
    return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>());
}
template <>
inline __half* typed_ptr<__half>(torch::Tensor& t) {
    return reinterpret_cast<__half*>(t.data_ptr<at::Half>());
}

template <typename T>
inline const T* typed_cptr(const torch::Tensor& t);

template <>
inline const float* typed_cptr<float>(const torch::Tensor& t) {
    return t.data_ptr<float>();
}
template <>
inline const __nv_bfloat16* typed_cptr<__nv_bfloat16>(const torch::Tensor& t) {
    return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>());
}
template <>
inline const __half* typed_cptr<__half>(const torch::Tensor& t) {
    return reinterpret_cast<const __half*>(t.data_ptr<at::Half>());
}

// ============================================================================
// 1. Persistent 132-SM Vectorized Mixed-Dtype RMSNorm Kernels (0 B spills)
// ============================================================================

template <typename W_T, int VEC>
__device__ __forceinline__ void load_w_vec(const W_T* __restrict__ W, int64_t col, float out[VEC]) {
    if constexpr (std::is_same<W_T, float>::value) {
        PtxVecTraits<float>::load128(W + col, out);
        if constexpr (VEC == 8) {
            PtxVecTraits<float>::load128(W + col + 4, out + 4);
        }
    } else if constexpr (VEC == 8) {
        PtxVecTraits<W_T>::load128(W + col, out);
    } else {
        uint2 u = *reinterpret_cast<const uint2*>(W + col);
        if constexpr (std::is_same<W_T, __nv_bfloat16>::value) {
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&u);
            float2 f0 = __bfloat1622float2(v2[0]);
            float2 f1 = __bfloat1622float2(v2[1]);
            out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        } else {
            const __half2* v2 = reinterpret_cast<const __half2*>(&u);
            float2 f0 = __half22float2(v2[0]);
            float2 f1 = __half22float2(v2[1]);
            out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        }
    }
}

template <typename T, typename W_T, bool HAS_W, bool MUL_FP32, int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, BLOCK_THREADS <= 256 ? 2 : 1)
void rmsnorm_fwd_ptx_kernel(
    const T* __restrict__ X,
    const W_T* __restrict__ W,
    T* __restrict__ Y,
    float* __restrict__ Rstd,
    int64_t M,
    int64_t D,
    float eps,
    float weight_offset,
    bool is_vec128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    __shared__ float smem_warp[NUM_WARPS];

    const float inv_D = 1.0f / static_cast<float>(D);
    const int tid = threadIdx.x;

    if (is_vec128 && D <= static_cast<int64_t>(BLOCK_THREADS * VEC)) {
        const int64_t n_vec = D / VEC;
        float w_buf[VEC];
        if (HAS_W && tid < n_vec) {
            load_w_vec<W_T, VEC>(W, tid * VEC, w_buf);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                w_buf[i] += weight_offset;
                if (!MUL_FP32) w_buf[i] = PtxVecTraits<T>::round_t(w_buf[i]);
            }
        }
        for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
            const int64_t row_off = row * D;
            float x_buf[VEC];
            float sum_sq = 0.0f;
            if (tid < n_vec) {
                PtxVecTraits<T>::load128(X + row_off + tid * VEC, x_buf);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) sum_sq = fmaf(x_buf[i], x_buf[i], sum_sq);
            }
            float total_sq = block_reduce_sum_f32<NUM_WARPS>(sum_sq, smem_warp);
            float rstd = ptx_rsqrt_f32(total_sq * inv_D + eps);
            if (tid == 0) Rstd[row] = rstd;
            if (tid < n_vec) {
                float y_buf[VEC];
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float xh = x_buf[i] * rstd;
                    if (!MUL_FP32) xh = PtxVecTraits<T>::round_t(xh);
                    y_buf[i] = HAS_W ? (xh * w_buf[i]) : xh;
                }
                PtxVecTraits<T>::store128(Y + row_off + tid * VEC, y_buf);
            }
        }
        return;
    }

    if (is_vec128 && D <= static_cast<int64_t>(2 * BLOCK_THREADS * VEC)) {
        const int64_t n_vec = D / VEC;
        const int64_t v0 = tid;
        const int64_t v1 = tid + BLOCK_THREADS;
        float w0[VEC], w1[VEC];
        if (HAS_W) {
            if (v0 < n_vec) {
                load_w_vec<W_T, VEC>(W, v0 * VEC, w0);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    w0[i] += weight_offset;
                    if (!MUL_FP32) w0[i] = PtxVecTraits<T>::round_t(w0[i]);
                }
            }
            if (v1 < n_vec) {
                load_w_vec<W_T, VEC>(W, v1 * VEC, w1);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    w1[i] += weight_offset;
                    if (!MUL_FP32) w1[i] = PtxVecTraits<T>::round_t(w1[i]);
                }
            }
        }
        for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
            const int64_t row_off = row * D;
            float x0[VEC], x1[VEC];
            float sum_sq = 0.0f;
            if (v0 < n_vec) {
                PtxVecTraits<T>::load128(X + row_off + v0 * VEC, x0);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) sum_sq = fmaf(x0[i], x0[i], sum_sq);
            }
            if (v1 < n_vec) {
                PtxVecTraits<T>::load128(X + row_off + v1 * VEC, x1);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) sum_sq = fmaf(x1[i], x1[i], sum_sq);
            }
            float total_sq = block_reduce_sum_f32<NUM_WARPS>(sum_sq, smem_warp);
            float rstd = ptx_rsqrt_f32(total_sq * inv_D + eps);
            if (tid == 0) Rstd[row] = rstd;

            if (v0 < n_vec) {
                float y0[VEC];
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float xh = x0[i] * rstd;
                    if (!MUL_FP32) xh = PtxVecTraits<T>::round_t(xh);
                    y0[i] = HAS_W ? (xh * w0[i]) : xh;
                }
                PtxVecTraits<T>::store128(Y + row_off + v0 * VEC, y0);
            }
            if (v1 < n_vec) {
                float y1[VEC];
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float xh = x1[i] * rstd;
                    if (!MUL_FP32) xh = PtxVecTraits<T>::round_t(xh);
                    y1[i] = HAS_W ? (xh * w1[i]) : xh;
                }
                PtxVecTraits<T>::store128(Y + row_off + v1 * VEC, y1);
            }
        }
        return;
    }

    // Streaming 2-pass path for arbitrary large D or unaligned D (0 B spills)
    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const int64_t row_off = row * D;
        float sum_sq = 0.0f;
        if (is_vec128) {
            const int64_t n_vec = D / VEC;
            for (int64_t v = tid; v < n_vec; v += BLOCK_THREADS) {
                float xv[VEC];
                PtxVecTraits<T>::load128(X + row_off + v * VEC, xv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) sum_sq = fmaf(xv[i], xv[i], sum_sq);
            }
        } else {
            for (int64_t c = tid; c < D; c += BLOCK_THREADS) {
                float xv = PtxVecTraits<T>::to_f32(X[row_off + c]);
                sum_sq = fmaf(xv, xv, sum_sq);
            }
        }
        float total_sq = block_reduce_sum_f32<NUM_WARPS>(sum_sq, smem_warp);
        float rstd = ptx_rsqrt_f32(total_sq * inv_D + eps);
        if (tid == 0) Rstd[row] = rstd;

        if (is_vec128) {
            const int64_t n_vec = D / VEC;
            for (int64_t v = tid; v < n_vec; v += BLOCK_THREADS) {
                float xv[VEC], yv[VEC];
                PtxVecTraits<T>::load128(X + row_off + v * VEC, xv);
                if (HAS_W) {
                    float wv[VEC];
                    load_w_vec<W_T, VEC>(W, v * VEC, wv);
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) {
                        float xh = xv[i] * rstd;
                        float we = wv[i] + weight_offset;
                        if (!MUL_FP32) {
                            xh = PtxVecTraits<T>::round_t(xh);
                            we = PtxVecTraits<T>::round_t(we);
                        }
                        yv[i] = xh * we;
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) yv[i] = xv[i] * rstd;
                }
                PtxVecTraits<T>::store128(Y + row_off + v * VEC, yv);
            }
        } else {
            for (int64_t c = tid; c < D; c += BLOCK_THREADS) {
                float xv = PtxVecTraits<T>::to_f32(X[row_off + c]);
                float xh = xv * rstd;
                float yv = xh;
                if (HAS_W) {
                    float we = PtxVecTraits<W_T>::to_f32(W[c]) + weight_offset;
                    if (!MUL_FP32) {
                        xh = PtxVecTraits<T>::round_t(xh);
                        we = PtxVecTraits<T>::round_t(we);
                    }
                    yv = xh * we;
                }
                Y[row_off + c] = PtxVecTraits<T>::from_f32(yv);
            }
        }
    }
}

template <typename T, typename W_T, bool HAS_W, int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, BLOCK_THREADS <= 256 ? 2 : 1)
void rmsnorm_bwd_ptx_kernel(
    const T* __restrict__ dY,
    const T* __restrict__ X,
    const W_T* __restrict__ W,
    const float* __restrict__ Rstd,
    T* __restrict__ dX,
    float* __restrict__ dW_part,
    int64_t M,
    int64_t D,
    float weight_offset,
    bool need_dw,
    bool is_vec128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    __shared__ float smem_warp[NUM_WARPS];

    const float inv_D = 1.0f / static_cast<float>(D);
    const int tid = threadIdx.x;
    const int64_t cta_id = blockIdx.x;

    // 1-vec register-cached fast path (D <= BLOCK_THREADS * VEC: <= 4096 BF16@512, <= 2048 FP32@512)
    if (is_vec128 && D <= static_cast<int64_t>(BLOCK_THREADS * VEC)) {
        const int64_t n_vec = D / VEC;
        float w_buf[VEC];
        float dw_acc[VEC];
        #pragma unroll
        for (int i = 0; i < VEC; ++i) dw_acc[i] = 0.0f;
        if (HAS_W && tid < n_vec) {
            load_w_vec<W_T, VEC>(W, tid * VEC, w_buf);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) w_buf[i] += weight_offset;
        }
        for (int64_t row = cta_id; row < M; row += gridDim.x) {
            const int64_t row_off = row * D;
            const float rstd = Rstd[row];
            float x_buf[VEC], dy_buf[VEC];
            float dot_gx = 0.0f;
            if (tid < n_vec) {
                PtxVecTraits<T>::load128(X + row_off + tid * VEC, x_buf);
                PtxVecTraits<T>::load128(dY + row_off + tid * VEC, dy_buf);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float xh = x_buf[i] * rstd;
                    float g = HAS_W ? (dy_buf[i] * w_buf[i]) : dy_buf[i];
                    dot_gx = fmaf(g, xh, dot_gx);
                }
            }
            float c1 = block_reduce_sum_f32<NUM_WARPS>(dot_gx, smem_warp) * inv_D;
            if (tid < n_vec) {
                float dx_buf[VEC];
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float xh = x_buf[i] * rstd;
                    float g = HAS_W ? (dy_buf[i] * w_buf[i]) : dy_buf[i];
                    dx_buf[i] = rstd * (g - xh * c1);
                    if (HAS_W && need_dw) dw_acc[i] = fmaf(dy_buf[i], xh, dw_acc[i]);
                }
                PtxVecTraits<T>::store128(dX + row_off + tid * VEC, dx_buf);
            }
        }
        if (HAS_W && need_dw && tid < n_vec) {
            float* dst = dW_part + cta_id * D + tid * VEC;
            #pragma unroll
            for (int i = 0; i < VEC; ++i) dst[i] = dw_acc[i];
        }
        return;
    }

    // 2-vec register-cached fast path for FP32 D <= 4096@512 (e.g. D=2304 FP32 -> 1 HBM pass, 0 spills!)
    if constexpr (VEC == 4) {
        if (is_vec128 && D <= static_cast<int64_t>(2 * BLOCK_THREADS * VEC)) {
            const int64_t n_vec = D / VEC;
            const int64_t v0 = tid;
            const int64_t v1 = tid + BLOCK_THREADS;
            float w0[4], w1[4], dw0[4], dw1[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) { dw0[i] = 0.0f; dw1[i] = 0.0f; }
            if (HAS_W) {
                if (v0 < n_vec) {
                    load_w_vec<W_T, 4>(W, v0 * 4, w0);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) w0[i] += weight_offset;
                }
                if (v1 < n_vec) {
                    load_w_vec<W_T, 4>(W, v1 * 4, w1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) w1[i] += weight_offset;
                }
            }
            for (int64_t row = cta_id; row < M; row += gridDim.x) {
                const int64_t row_off = row * D;
                const float rstd = Rstd[row];
                float x0[4], x1[4], dy0[4], dy1[4];
                float dot_gx = 0.0f;
                if (v0 < n_vec) {
                    PtxVecTraits<T>::load128(X + row_off + v0 * 4, x0);
                    PtxVecTraits<T>::load128(dY + row_off + v0 * 4, dy0);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float xh = x0[i] * rstd;
                        float g = HAS_W ? (dy0[i] * w0[i]) : dy0[i];
                        dot_gx = fmaf(g, xh, dot_gx);
                    }
                }
                if (v1 < n_vec) {
                    PtxVecTraits<T>::load128(X + row_off + v1 * 4, x1);
                    PtxVecTraits<T>::load128(dY + row_off + v1 * 4, dy1);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float xh = x1[i] * rstd;
                        float g = HAS_W ? (dy1[i] * w1[i]) : dy1[i];
                        dot_gx = fmaf(g, xh, dot_gx);
                    }
                }
                float c1 = block_reduce_sum_f32<NUM_WARPS>(dot_gx, smem_warp) * inv_D;
                if (v0 < n_vec) {
                    float dx0[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float xh = x0[i] * rstd;
                        float g = HAS_W ? (dy0[i] * w0[i]) : dy0[i];
                        dx0[i] = rstd * (g - xh * c1);
                        if (HAS_W && need_dw) dw0[i] = fmaf(dy0[i], xh, dw0[i]);
                    }
                    PtxVecTraits<T>::store128(dX + row_off + v0 * 4, dx0);
                }
                if (v1 < n_vec) {
                    float dx1[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float xh = x1[i] * rstd;
                        float g = HAS_W ? (dy1[i] * w1[i]) : dy1[i];
                        dx1[i] = rstd * (g - xh * c1);
                        if (HAS_W && need_dw) dw1[i] = fmaf(dy1[i], xh, dw1[i]);
                    }
                    PtxVecTraits<T>::store128(dX + row_off + v1 * 4, dx1);
                }
            }
            if (HAS_W && need_dw) {
                if (v0 < n_vec) {
                    float* dst = dW_part + cta_id * D + v0 * 4;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) dst[i] = dw0[i];
                }
                if (v1 < n_vec) {
                    float* dst = dW_part + cta_id * D + v1 * 4;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) dst[i] = dw1[i];
                }
            }
            return;
        }
    }

    // Streaming deterministic path for large or unaligned D (0 B spills, 0 atomics)
    if (HAS_W && need_dw) {
        float* part_row = dW_part + cta_id * D;
        for (int64_t c = tid; c < D; c += BLOCK_THREADS) part_row[c] = 0.0f;
        __syncthreads();
    }
    for (int64_t row = cta_id; row < M; row += gridDim.x) {
        const int64_t row_off = row * D;
        const float rstd = Rstd[row];
        float dot_gx = 0.0f;
        if (is_vec128) {
            const int64_t n_vec = D / VEC;
            for (int64_t v = tid; v < n_vec; v += BLOCK_THREADS) {
                float xv[VEC], dyv[VEC], wv[VEC];
                PtxVecTraits<T>::load128(X + row_off + v * VEC, xv);
                PtxVecTraits<T>::load128(dY + row_off + v * VEC, dyv);
                if (HAS_W) load_w_vec<W_T, VEC>(W, v * VEC, wv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float xh = xv[i] * rstd;
                    float g = HAS_W ? (dyv[i] * (wv[i] + weight_offset)) : dyv[i];
                    dot_gx = fmaf(g, xh, dot_gx);
                }
            }
            float c1 = block_reduce_sum_f32<NUM_WARPS>(dot_gx, smem_warp) * inv_D;
            float* part_row = dW_part + cta_id * D;
            for (int64_t v = tid; v < n_vec; v += BLOCK_THREADS) {
                float xv[VEC], dyv[VEC], wv[VEC], dxv[VEC];
                PtxVecTraits<T>::load128(X + row_off + v * VEC, xv);
                PtxVecTraits<T>::load128(dY + row_off + v * VEC, dyv);
                if (HAS_W) load_w_vec<W_T, VEC>(W, v * VEC, wv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float xh = xv[i] * rstd;
                    float g = HAS_W ? (dyv[i] * (wv[i] + weight_offset)) : dyv[i];
                    dxv[i] = rstd * (g - xh * c1);
                    if (HAS_W && need_dw) part_row[v * VEC + i] = fmaf(dyv[i], xh, part_row[v * VEC + i]);
                }
                PtxVecTraits<T>::store128(dX + row_off + v * VEC, dxv);
            }
        } else {
            for (int64_t c = tid; c < D; c += BLOCK_THREADS) {
                float xh = PtxVecTraits<T>::to_f32(X[row_off + c]) * rstd;
                float dyv = PtxVecTraits<T>::to_f32(dY[row_off + c]);
                float g = HAS_W ? (dyv * (PtxVecTraits<W_T>::to_f32(W[c]) + weight_offset)) : dyv;
                dot_gx = fmaf(g, xh, dot_gx);
            }
            float c1 = block_reduce_sum_f32<NUM_WARPS>(dot_gx, smem_warp) * inv_D;
            float* part_row = dW_part + cta_id * D;
            for (int64_t c = tid; c < D; c += BLOCK_THREADS) {
                float xh = PtxVecTraits<T>::to_f32(X[row_off + c]) * rstd;
                float dyv = PtxVecTraits<T>::to_f32(dY[row_off + c]);
                float g = HAS_W ? (dyv * (PtxVecTraits<W_T>::to_f32(W[c]) + weight_offset)) : dyv;
                dX[row_off + c] = PtxVecTraits<T>::from_f32(rstd * (g - xh * c1));
                if (HAS_W && need_dw) part_row[c] = fmaf(dyv, xh, part_row[c]);
            }
        }
    }
}

template <typename W_T>
__global__ void deterministic_dw_reduce_ptx_kernel(
    const float* __restrict__ dW_part,
    W_T* __restrict__ dW,
    int64_t n_ctas,
    int64_t D
) {
    int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= D) return;
    float acc = 0.0f;
    for (int64_t b = 0; b < n_ctas; ++b) {
        acc += dW_part[b * D + col];
    }
    dW[col] = PtxVecTraits<W_T>::from_f32(acc);
}

// Fast 1-warp-per-row RMSNorm fwd for small head dims (D <= 32 * VEC: <= 256 BF16/FP16, <= 128 FP32).
template <typename T, typename W_T, bool HAS_W, bool MUL_FP32>
__global__ __launch_bounds__(128, 4)
void rmsnorm_fwd_warp_ptx_kernel(
    const T* __restrict__ X,
    const W_T* __restrict__ W,
    T* __restrict__ Y,
    float* __restrict__ Rstd,
    int64_t M,
    int64_t D,
    float eps,
    float weight_offset
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t n_vec = D / VEC;
    const float inv_D = 1.0f / static_cast<float>(D);
    const int64_t warp_id = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_cta;
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * 4;

    float w_reg[VEC];
    if (HAS_W && lane < n_vec) {
        load_w_vec<W_T, VEC>(W, lane * VEC, w_reg);
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
            w_reg[i] += weight_offset;
            if (!MUL_FP32) w_reg[i] = PtxVecTraits<T>::round_t(w_reg[i]);
        }
    }

    for (int64_t row = warp_id; row < M; row += total_warps) {
        const int64_t row_off = row * D;
        float x_reg[VEC];
        float sum_sq = 0.0f;
        if (lane < n_vec) {
            PtxVecTraits<T>::load128(X + row_off + lane * VEC, x_reg);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) sum_sq = fmaf(x_reg[i], x_reg[i], sum_sq);
        }
        float total_sq = warp_reduce_sum_f32(sum_sq);
        float rstd = ptx_rsqrt_f32(total_sq * inv_D + eps);
        if (lane == 0) Rstd[row] = rstd;
        if (lane < n_vec) {
            float y_reg[VEC];
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                float xh = x_reg[i] * rstd;
                if (!MUL_FP32) xh = PtxVecTraits<T>::round_t(xh);
                y_reg[i] = HAS_W ? (xh * w_reg[i]) : xh;
            }
            PtxVecTraits<T>::store128(Y + row_off + lane * VEC, y_reg);
        }
    }
}

// Fast 1-warp-per-row RMSNorm bwd for small head dims (D <= 32 * VEC: <= 256 BF16/FP16, <= 128 FP32).
template <typename T, typename W_T, bool HAS_W>
__global__ __launch_bounds__(128, 4)
void rmsnorm_bwd_warp_ptx_kernel(
    const T* __restrict__ dY,
    const T* __restrict__ X,
    const W_T* __restrict__ W,
    const float* __restrict__ Rstd,
    T* __restrict__ dX,
    float* __restrict__ dW_part,
    int64_t M,
    int64_t D,
    float weight_offset,
    bool need_dw
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    __shared__ float smem_dw[4 * 256];
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t n_vec = D / VEC;
    const float inv_D = 1.0f / static_cast<float>(D);
    const int64_t cta_id = blockIdx.x;
    const int64_t warp_id = cta_id * 4 + warp_in_cta;
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * 4;

    float w_reg[VEC];
    float dw_acc[VEC];
    #pragma unroll
    for (int i = 0; i < VEC; ++i) dw_acc[i] = 0.0f;
    if (HAS_W && lane < n_vec) {
        load_w_vec<W_T, VEC>(W, lane * VEC, w_reg);
        #pragma unroll
        for (int i = 0; i < VEC; ++i) w_reg[i] += weight_offset;
    }

    for (int64_t row = warp_id; row < M; row += total_warps) {
        const int64_t row_off = row * D;
        const float rstd = Rstd[row];
        float x_reg[VEC], dy_reg[VEC];
        float dot_gx = 0.0f;
        if (lane < n_vec) {
            PtxVecTraits<T>::load128(X + row_off + lane * VEC, x_reg);
            PtxVecTraits<T>::load128(dY + row_off + lane * VEC, dy_reg);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                float xh = x_reg[i] * rstd;
                float g = HAS_W ? (dy_reg[i] * w_reg[i]) : dy_reg[i];
                dot_gx = fmaf(g, xh, dot_gx);
            }
        }
        float c1 = warp_reduce_sum_f32(dot_gx) * inv_D;
        if (lane < n_vec) {
            float dx_reg[VEC];
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                float xh = x_reg[i] * rstd;
                float g = HAS_W ? (dy_reg[i] * w_reg[i]) : dy_reg[i];
                dx_reg[i] = rstd * (g - xh * c1);
                if (HAS_W && need_dw) dw_acc[i] = fmaf(dy_reg[i], xh, dw_acc[i]);
            }
            PtxVecTraits<T>::store128(dX + row_off + lane * VEC, dx_reg);
        }
    }

    if (HAS_W && need_dw) {
        if (lane < n_vec) {
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                smem_dw[warp_in_cta * 256 + lane * VEC + i] = dw_acc[i];
            }
        }
        __syncthreads();
        for (int64_t col = threadIdx.x; col < D; col += 128) {
            dW_part[cta_id * D + col] =
                smem_dw[0 * 256 + col] + smem_dw[1 * 256 + col] +
                smem_dw[2 * 256 + col] + smem_dw[3 * 256 + col];
        }
    }
}

// ============================================================================
// 4. Rowwise Online-Softmax + In-Place Softcap CE Kernel (MUFU.EX2 + LDG.E.128)
// ============================================================================

__device__ __forceinline__ void online_softmax_update(float z, float& m_t, float& l_t) {
    if (z > m_t) {
        l_t = (m_t == -INFINITY) ? 1.0f : (l_t * ptx_ex2_f32((m_t - z) * PTX_LOG2E) + 1.0f);
        m_t = z;
    } else if (m_t > -INFINITY) {
        l_t += ptx_ex2_f32((z - m_t) * PTX_LOG2E);
    }
}

template <typename T, bool HAS_SOFTCAP, bool HAS_LOGIT_SCALE, bool HAS_ROW_SCALE, bool WRITE_GRAD>
__global__ __launch_bounds__(512, 1)
void rowwise_softcap_ce_inplace_ptx_kernel(
    T* __restrict__ Logits,
    const int64_t* __restrict__ Labels,
    float* __restrict__ Loss_out,
    const float* __restrict__ Row_scale,
    float* __restrict__ Correct_out,
    int64_t n_rows,
    int64_t vocab_size,
    int64_t stride_logits_row,
    int64_t ignore_index,
    int64_t zero_end_col,
    float softcap,
    float inv_softcap,
    float logit_scale
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    constexpr int BLOCK_THREADS = 512;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    __shared__ float smem_warp[NUM_WARPS];

    const int tid = threadIdx.x;

    for (int64_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
        T* row_ptr = Logits + row * stride_logits_row;
        const int64_t target = Labels[row];
        const bool is_ignored = (target == ignore_index) || (target < 0) || (target >= vocab_size);
        const bool row_vec_ok = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
        const int64_t n_vec = row_vec_ok ? (vocab_size / VEC) : 0;
        const int64_t tail_start = n_vec * VEC;

        if (is_ignored) {
            if (tid == 0) {
                Loss_out[row] = 0.0f;
                if (Correct_out != nullptr) Correct_out[row] = 0.0f;
            }
            if (WRITE_GRAD) {
                float zeros[VEC];
                #pragma unroll
                for (int i = 0; i < VEC; ++i) zeros[i] = 0.0f;
                const int64_t z_end = (zero_end_col > vocab_size) ? zero_end_col : vocab_size;
                const int64_t z_vec = row_vec_ok ? (z_end / VEC) : 0;
                for (int64_t v = tid; v < z_vec; v += BLOCK_THREADS) {
                    PtxVecTraits<T>::store128(row_ptr + v * VEC, zeros);
                }
                for (int64_t c = z_vec * VEC + tid; c < z_end; c += BLOCK_THREADS) {
                    row_ptr[c] = PtxVecTraits<T>::from_f32(0.0f);
                }
            }
            continue;
        }

        // Broadcast target logit z_y once (L1-cached) for loss + exact tie-broken argmax token_accuracy
        float x_tgt = PtxVecTraits<T>::to_f32(row_ptr[target]);
        if (HAS_LOGIT_SCALE) x_tgt *= logit_scale;
        const float z_y = HAS_SOFTCAP ? (softcap * ptx_fast_tanh_f32(x_tgt * inv_softcap)) : x_tgt;

        // Pass 1: Vectorized 8-wide branchless block-max online softmax (1 rescale per uint4!)
        float m_t = -INFINITY;
        float l_t = 0.0f;
        int beaten = 0;

        for (int64_t v = tid; v < n_vec; v += BLOCK_THREADS) {
            float xv[VEC];
            const int64_t base_c = v * VEC;
            PtxVecTraits<T>::load128(row_ptr + base_c, xv);
            float vec_max = -INFINITY;
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                float x = HAS_LOGIT_SCALE ? (xv[i] * logit_scale) : xv[i];
                float z = HAS_SOFTCAP ? (softcap * ptx_fast_tanh_f32(x * inv_softcap)) : x;
                xv[i] = z;
                vec_max = fmaxf(vec_max, z);
                if (Correct_out != nullptr && ((z > z_y) || (z == z_y && (base_c + i) < target))) {
                    beaten = 1;
                }
            }
            if (vec_max > m_t) {
                l_t = (m_t == -INFINITY) ? 0.0f : (l_t * ptx_ex2_f32((m_t - vec_max) * PTX_LOG2E));
                m_t = vec_max;
            }
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                l_t += ptx_ex2_f32((xv[i] - m_t) * PTX_LOG2E);
            }
        }
        for (int64_t c = tail_start + tid; c < vocab_size; c += BLOCK_THREADS) {
            float x = PtxVecTraits<T>::to_f32(row_ptr[c]);
            if (HAS_LOGIT_SCALE) x *= logit_scale;
            float z = HAS_SOFTCAP ? (softcap * ptx_fast_tanh_f32(x * inv_softcap)) : x;
            if (Correct_out != nullptr && ((z > z_y) || (z == z_y && c < target))) {
                beaten = 1;
            }
            online_softmax_update(z, m_t, l_t);
        }

        const float m_row = block_reduce_max_f32<NUM_WARPS>(m_t, smem_warp);
        const float l_scaled = (m_t > -INFINITY && m_row > -INFINITY)
            ? (l_t * ptx_ex2_f32((m_t - m_row) * PTX_LOG2E))
            : 0.0f;
        const float l_row = block_reduce_sum_f32<NUM_WARPS>(l_scaled, smem_warp);
        const float lse = m_row + logf(l_row);
        const int any_beaten = (Correct_out != nullptr) ? __syncthreads_or(beaten) : 0;

        if (tid == 0) {
            Loss_out[row] = lse - z_y;
            if (Correct_out != nullptr) Correct_out[row] = any_beaten ? 0.0f : 1.0f;
        }

        // Pass 2: In-place softcap CE backward overwrite
        if (WRITE_GRAD) {
            // Ensure thread 0 finished reading row_ptr[target] before overwriting in-place
            __syncthreads();
            const float r_scale = HAS_ROW_SCALE ? Row_scale[row] : 1.0f;
            for (int64_t v = tid; v < n_vec; v += BLOCK_THREADS) {
                float xv[VEC], dxv[VEC];
                const int64_t base_c = v * VEC;
                PtxVecTraits<T>::load128(row_ptr + base_c, xv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float x = HAS_LOGIT_SCALE ? (xv[i] * logit_scale) : xv[i];
                    float is_tgt = ((base_c + i) == target) ? 1.0f : 0.0f;
                    float dx;
                    if (HAS_SOFTCAP) {
                        float t = ptx_fast_tanh_f32(x * inv_softcap);
                        float p = ptx_ex2_f32((softcap * t - lse) * PTX_LOG2E);
                        dx = (p - is_tgt) * (1.0f - t * t);
                    } else {
                        float p = ptx_ex2_f32((x - lse) * PTX_LOG2E);
                        dx = p - is_tgt;
                    }
                    if (HAS_LOGIT_SCALE) dx *= logit_scale;
                    if (HAS_ROW_SCALE) dx *= r_scale;
                    dxv[i] = dx;
                }
                PtxVecTraits<T>::store128(row_ptr + base_c, dxv);
            }
            for (int64_t c = tail_start + tid; c < vocab_size; c += BLOCK_THREADS) {
                float x = PtxVecTraits<T>::to_f32(row_ptr[c]);
                if (HAS_LOGIT_SCALE) x *= logit_scale;
                float is_tgt = (c == target) ? 1.0f : 0.0f;
                float dx;
                if (HAS_SOFTCAP) {
                    float t = ptx_fast_tanh_f32(x * inv_softcap);
                    float p = ptx_ex2_f32((softcap * t - lse) * PTX_LOG2E);
                    dx = (p - is_tgt) * (1.0f - t * t);
                } else {
                    float p = ptx_ex2_f32((x - lse) * PTX_LOG2E);
                    dx = p - is_tgt;
                }
                if (HAS_LOGIT_SCALE) dx *= logit_scale;
                if (HAS_ROW_SCALE) dx *= r_scale;
                row_ptr[c] = PtxVecTraits<T>::from_f32(dx);
            }
            for (int64_t c = vocab_size + tid; c < zero_end_col; c += BLOCK_THREADS) {
                row_ptr[c] = PtxVecTraits<T>::from_f32(0.0f);
            }
        }
    }
}

// ============================================================================
// Typed Launch Dispatch Helpers
// ============================================================================

template <typename T, typename W_T>
std::vector<torch::Tensor> launch_rmsnorm_fwd_typed(
    torch::Tensor x,
    c10::optional<torch::Tensor> weight_opt,
    float eps,
    float weight_offset,
    bool mul_in_fp32
) {
    const int64_t M = x.size(0);
    const int64_t D = x.size(1);
    auto y = torch::empty_like(x);
    auto rstd = torch::empty({M}, x.options().dtype(torch::kFloat32));
    if (M == 0 || D == 0) return {y, rstd};

    const bool has_w = weight_opt.has_value() && weight_opt.value().defined();
    const T* x_ptr = typed_cptr<T>(x);
    const W_T* w_ptr = has_w ? typed_cptr<W_T>(weight_opt.value()) : nullptr;
    T* y_ptr = typed_ptr<T>(y);
    float* rstd_ptr = rstd.data_ptr<float>();

    constexpr int VEC = PtxVecTraits<T>::VEC;
    bool is_vec128 = ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(y_ptr) & 15u) == 0u) &&
                     (!has_w || ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u)) &&
                     ((D % VEC) == 0);

    const bool use_warp_small = is_vec128 && (D <= static_cast<int64_t>(32 * VEC));
    const bool use_512 = (!use_warp_small) && is_vec128 &&
                         (D > static_cast<int64_t>(2 * 256 * VEC)) &&
                         (D <= static_cast<int64_t>(2 * 512 * VEC));
    const int64_t grid = use_warp_small
        ? std::min<int64_t>((M + 3) / 4, HOPPER_NUM_SMS * 16)
        : std::min<int64_t>(M, use_512 ? HOPPER_NUM_SMS : (HOPPER_NUM_SMS * 2));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index());

    auto dispatch = [&](auto has_w_tag, auto mul_tag) {
        constexpr bool HW = decltype(has_w_tag)::value;
        constexpr bool MF = decltype(mul_tag)::value;
        if (use_warp_small) {
            rmsnorm_fwd_warp_ptx_kernel<T, W_T, HW, MF><<<grid, 128, 0, stream>>>(
                x_ptr, w_ptr, y_ptr, rstd_ptr, M, D, eps, weight_offset
            );
        } else if (use_512) {
            rmsnorm_fwd_ptx_kernel<T, W_T, HW, MF, 512><<<grid, 512, 0, stream>>>(
                x_ptr, w_ptr, y_ptr, rstd_ptr, M, D, eps, weight_offset, true
            );
        } else {
            rmsnorm_fwd_ptx_kernel<T, W_T, HW, MF, 256><<<grid, 256, 0, stream>>>(
                x_ptr, w_ptr, y_ptr, rstd_ptr, M, D, eps, weight_offset, is_vec128
            );
        }
    };
    if (has_w) {
        if (mul_in_fp32) dispatch(std::true_type{}, std::true_type{});
        else dispatch(std::true_type{}, std::false_type{});
    } else {
        if (mul_in_fp32) dispatch(std::false_type{}, std::true_type{});
        else dispatch(std::false_type{}, std::false_type{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y, rstd};
}

template <typename T, typename W_T>
std::vector<torch::Tensor> launch_rmsnorm_bwd_typed(
    torch::Tensor dy,
    torch::Tensor x,
    c10::optional<torch::Tensor> weight_opt,
    torch::Tensor rstd,
    float weight_offset,
    bool need_dw
) {
    const int64_t M = x.size(0);
    const int64_t D = x.size(1);
    const bool has_w = weight_opt.has_value() && weight_opt.value().defined();

    auto dx = torch::empty_like(x);
    torch::Tensor dw = (has_w && need_dw) ? torch::zeros({D}, weight_opt.value().options()) : torch::Tensor();
    if (M == 0 || D == 0) return {dx, dw};

    constexpr int VEC = PtxVecTraits<T>::VEC;
    const T* dy_ptr = typed_cptr<T>(dy);
    const T* x_ptr = typed_cptr<T>(x);
    const W_T* w_ptr = has_w ? typed_cptr<W_T>(weight_opt.value()) : nullptr;
    const float* rstd_ptr = rstd.data_ptr<float>();
    T* dx_ptr = typed_ptr<T>(dx);

    bool is_vec128 = ((reinterpret_cast<uintptr_t>(dy_ptr) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(dx_ptr) & 15u) == 0u) &&
                     (!has_w || ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u)) &&
                     ((D % VEC) == 0);

    const bool use_warp_small = is_vec128 && (D <= static_cast<int64_t>(32 * VEC));
    const int64_t max_512_d = (VEC == 4) ? static_cast<int64_t>(2 * 512 * VEC) : static_cast<int64_t>(512 * VEC);
    const bool use_512_reg = (!use_warp_small) && is_vec128 &&
                             (D > static_cast<int64_t>(256 * VEC)) &&
                             (D <= max_512_d);
    const int64_t n_ctas = use_warp_small
        ? std::min<int64_t>((M + 3) / 4, HOPPER_NUM_SMS * 4)
        : std::min<int64_t>(M, (M <= 512 || use_512_reg) ? HOPPER_NUM_SMS : (HOPPER_NUM_SMS * 2));
    torch::Tensor dw_part = (has_w && need_dw)
        ? torch::empty({n_ctas, D}, x.options().dtype(torch::kFloat32))
        : torch::empty({1}, x.options().dtype(torch::kFloat32));
    float* dwp_ptr = dw_part.data_ptr<float>();

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index());
    auto launch_bwd = [&](auto hw_tag) {
        constexpr bool HW = decltype(hw_tag)::value;
        if (use_warp_small) {
            rmsnorm_bwd_warp_ptx_kernel<T, W_T, HW><<<n_ctas, 128, 0, stream>>>(
                dy_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, dwp_ptr, M, D, weight_offset, need_dw
            );
        } else if (use_512_reg) {
            rmsnorm_bwd_ptx_kernel<T, W_T, HW, 512><<<n_ctas, 512, 0, stream>>>(
                dy_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, dwp_ptr, M, D, weight_offset, need_dw, true
            );
        } else {
            rmsnorm_bwd_ptx_kernel<T, W_T, HW, 256><<<n_ctas, 256, 0, stream>>>(
                dy_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, dwp_ptr, M, D, weight_offset, need_dw, is_vec128
            );
        }
    };
    if (has_w) launch_bwd(std::true_type{});
    else launch_bwd(std::false_type{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    if (has_w && need_dw) {
        const int64_t red_blocks = (D + 255) / 256;
        deterministic_dw_reduce_ptx_kernel<W_T><<<red_blocks, 256, 0, stream>>>(
            dwp_ptr, typed_ptr<W_T>(dw), n_ctas, D
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {dx, dw};
}

template <typename T>
void launch_rowwise_ce_typed(
    torch::Tensor logits,
    torch::Tensor labels,
    torch::Tensor loss_out,
    c10::optional<torch::Tensor> row_scale_opt,
    c10::optional<torch::Tensor> correct_out_opt,
    int64_t ignore_index,
    int64_t zero_end_col,
    float softcap,
    bool has_softcap,
    float logit_scale,
    bool has_logit_scale,
    bool has_row_scale,
    bool write_grad
) {
    const int64_t n_rows = logits.size(0);
    const int64_t vocab_size = logits.size(1);
    if (n_rows == 0 || vocab_size == 0) return;

    const float inv_softcap = has_softcap ? (1.0f / softcap) : 0.0f;
    const float* rs_ptr = (has_row_scale && row_scale_opt.has_value() && row_scale_opt.value().defined())
        ? row_scale_opt.value().data_ptr<float>()
        : nullptr;
    float* corr_ptr = (correct_out_opt.has_value() && correct_out_opt.value().defined())
        ? correct_out_opt.value().data_ptr<float>()
        : nullptr;
    const int64_t grid = std::min<int64_t>(n_rows, HOPPER_NUM_SMS * 4);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(logits.device().index());

    const int mask = (has_softcap ? 8 : 0) | (has_logit_scale ? 4 : 0) | (has_row_scale ? 2 : 0) | (write_grad ? 1 : 0);
    #define LAUNCH_CE_CASE(SC, LS, RS, WG)                                                     \
        rowwise_softcap_ce_inplace_ptx_kernel<T, SC, LS, RS, WG><<<grid, 512, 0, stream>>>(    \
            typed_ptr<T>(logits), labels.data_ptr<int64_t>(), loss_out.data_ptr<float>(),      \
            rs_ptr, corr_ptr, n_rows, vocab_size, logits.stride(0), ignore_index,              \
            zero_end_col, softcap, inv_softcap, logit_scale);                                  \
        break

    switch (mask) {
        case 0:  LAUNCH_CE_CASE(false, false, false, false);
        case 1:  LAUNCH_CE_CASE(false, false, false, true);
        case 2:  LAUNCH_CE_CASE(false, false, true,  false);
        case 3:  LAUNCH_CE_CASE(false, false, true,  true);
        case 4:  LAUNCH_CE_CASE(false, true,  false, false);
        case 5:  LAUNCH_CE_CASE(false, true,  false, true);
        case 6:  LAUNCH_CE_CASE(false, true,  true,  false);
        case 7:  LAUNCH_CE_CASE(false, true,  true,  true);
        case 8:  LAUNCH_CE_CASE(true,  false, false, false);
        case 9:  LAUNCH_CE_CASE(true,  false, false, true);
        case 10: LAUNCH_CE_CASE(true,  false, true,  false);
        case 11: LAUNCH_CE_CASE(true,  false, true,  true);
        case 12: LAUNCH_CE_CASE(true,  true,  false, false);
        case 13: LAUNCH_CE_CASE(true,  true,  false, true);
        case 14: LAUNCH_CE_CASE(true,  true,  true,  false);
        case 15: LAUNCH_CE_CASE(true,  true,  true,  true);
    }
    #undef LAUNCH_CE_CASE
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

// ============================================================================
// Exported PyTorch C++ Entrypoints
// ============================================================================

std::vector<torch::Tensor> rmsnorm_fwd_cuda(
    torch::Tensor x,
    c10::optional<torch::Tensor> weight_opt,
    double eps,
    double weight_offset,
    bool mul_in_fp32
) {
    c10::cuda::CUDAGuard guard(x.device());
    const bool has_w = weight_opt.has_value() && weight_opt.value().defined();
    const auto x_dt = x.scalar_type();
    const auto w_dt = has_w ? weight_opt.value().scalar_type() : x_dt;
    if (x_dt == torch::kBFloat16) {
        if (w_dt == torch::kFloat32) return launch_rmsnorm_fwd_typed<__nv_bfloat16, float>(x, weight_opt, float(eps), float(weight_offset), mul_in_fp32);
        return launch_rmsnorm_fwd_typed<__nv_bfloat16, __nv_bfloat16>(x, has_w && w_dt != torch::kBFloat16 ? c10::optional<torch::Tensor>(weight_opt.value().to(torch::kBFloat16)) : weight_opt, float(eps), float(weight_offset), mul_in_fp32);
    } else if (x_dt == torch::kHalf) {
        if (w_dt == torch::kFloat32) return launch_rmsnorm_fwd_typed<__half, float>(x, weight_opt, float(eps), float(weight_offset), mul_in_fp32);
        return launch_rmsnorm_fwd_typed<__half, __half>(x, has_w && w_dt != torch::kHalf ? c10::optional<torch::Tensor>(weight_opt.value().to(torch::kHalf)) : weight_opt, float(eps), float(weight_offset), mul_in_fp32);
    }
    if (w_dt == torch::kBFloat16) return launch_rmsnorm_fwd_typed<float, __nv_bfloat16>(x, weight_opt, float(eps), float(weight_offset), mul_in_fp32);
    if (w_dt == torch::kHalf) return launch_rmsnorm_fwd_typed<float, __half>(x, weight_opt, float(eps), float(weight_offset), mul_in_fp32);
    return launch_rmsnorm_fwd_typed<float, float>(x, weight_opt, float(eps), float(weight_offset), mul_in_fp32);
}

std::vector<torch::Tensor> rmsnorm_bwd_cuda(
    torch::Tensor dy,
    torch::Tensor x,
    c10::optional<torch::Tensor> weight_opt,
    torch::Tensor rstd,
    double weight_offset,
    bool need_dw
) {
    c10::cuda::CUDAGuard guard(x.device());
    const bool has_w = weight_opt.has_value() && weight_opt.value().defined();
    const auto x_dt = x.scalar_type();
    const auto w_dt = has_w ? weight_opt.value().scalar_type() : x_dt;
    if (x_dt == torch::kBFloat16) {
        if (w_dt == torch::kFloat32) return launch_rmsnorm_bwd_typed<__nv_bfloat16, float>(dy, x, weight_opt, rstd, float(weight_offset), need_dw);
        return launch_rmsnorm_bwd_typed<__nv_bfloat16, __nv_bfloat16>(dy, x, has_w && w_dt != torch::kBFloat16 ? c10::optional<torch::Tensor>(weight_opt.value().to(torch::kBFloat16)) : weight_opt, rstd, float(weight_offset), need_dw);
    } else if (x_dt == torch::kHalf) {
        if (w_dt == torch::kFloat32) return launch_rmsnorm_bwd_typed<__half, float>(dy, x, weight_opt, rstd, float(weight_offset), need_dw);
        return launch_rmsnorm_bwd_typed<__half, __half>(dy, x, has_w && w_dt != torch::kHalf ? c10::optional<torch::Tensor>(weight_opt.value().to(torch::kHalf)) : weight_opt, rstd, float(weight_offset), need_dw);
    }
    if (w_dt == torch::kBFloat16) return launch_rmsnorm_bwd_typed<float, __nv_bfloat16>(dy, x, weight_opt, rstd, float(weight_offset), need_dw);
    if (w_dt == torch::kHalf) return launch_rmsnorm_bwd_typed<float, __half>(dy, x, weight_opt, rstd, float(weight_offset), need_dw);
    return launch_rmsnorm_bwd_typed<float, float>(dy, x, weight_opt, rstd, float(weight_offset), need_dw);
}

void rowwise_softcap_ce_inplace_cuda(
    torch::Tensor logits,
    torch::Tensor labels,
    torch::Tensor loss_out,
    c10::optional<torch::Tensor> row_scale_opt,
    c10::optional<torch::Tensor> correct_out_opt,
    int64_t ignore_index,
    int64_t zero_end_col,
    double softcap,
    bool has_softcap,
    double logit_scale,
    bool has_logit_scale,
    bool has_row_scale,
    bool write_grad
) {
    c10::cuda::CUDAGuard guard(logits.device());
    if (logits.scalar_type() == torch::kBFloat16) {
        launch_rowwise_ce_typed<__nv_bfloat16>(
            logits, labels, loss_out, row_scale_opt, correct_out_opt, ignore_index, zero_end_col,
            float(softcap), has_softcap, float(logit_scale), has_logit_scale, has_row_scale, write_grad);
    } else if (logits.scalar_type() == torch::kHalf) {
        launch_rowwise_ce_typed<__half>(
            logits, labels, loss_out, row_scale_opt, correct_out_opt, ignore_index, zero_end_col,
            float(softcap), has_softcap, float(logit_scale), has_logit_scale, has_row_scale, write_grad);
    } else {
        launch_rowwise_ce_typed<float>(
            logits, labels, loss_out, row_scale_opt, correct_out_opt, ignore_index, zero_end_col,
            float(softcap), has_softcap, float(logit_scale), has_logit_scale, has_row_scale, write_grad);
    }
}
"""

# ============================================================================
# Thread-Safe Multi-Rank-Safe JIT Loader (torch.utils.cpp_extension.load_inline)
# ============================================================================
_ext_lock = threading.Lock()
_ext_module: Any = None


def _is_hopper_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 9


def get_core_ptx_ext(force_reload: bool = False) -> Any:
    """Compile (once) and return the Hopper sm_90a raw CUDA C++ + inline PTX extension.
    Cleanly returns ``None`` on non-Hopper hosts; raises loudly if compilation fails on Hopper."""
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
        sig = hashlib.sha256((header_text + _CORE_CPP_SRC + _CORE_CUDA_SRC).encode("utf-8")).hexdigest()[:12]
        mod_name = f"halo_core_sm90_ptx_ext_{sig}"
        lock_path = Path(tempfile.gettempdir()) / f"{mod_name}.lock"
        with lock_path.open("a+") as lock_fd:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
            try:
                _ext_module = load_inline(
                    name=mod_name,
                    cpp_sources=_CORE_CPP_SRC,
                    cuda_sources=_CORE_CUDA_SRC,
                    functions=[
                        "rmsnorm_fwd_cuda",
                        "rmsnorm_bwd_cuda",
                        "rowwise_softcap_ce_inplace_cuda",
                    ],
                    extra_include_paths=[str(header_dir)],
                    extra_cflags=["-O3"],
                    extra_cuda_cflags=[
                        "-gencode=arch=compute_90a,code=sm_90a",
                        "-O3",
                        "-Xptxas",
                        "-v",
                        "--expt-relaxed-constexpr",
                    ],
                    verbose=False,
                )
            finally:
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
        return _ext_module


def _can_use_ptx_cuda(t: torch.Tensor) -> bool:
    return t.is_cuda and t.dtype in _CUDA_PTX_DTYPES and get_core_ptx_ext() is not None


# ============================================================================
# Exact Eager FP64/FP32 Reference Fallbacks
# ============================================================================
def _eager_rmsnorm_fwd(
    x_2d: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    weight_offset: float,
    mul_in_fp32: bool,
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
    xf = x_2d.to(w_dt)
    dyf = dy_2d.to(w_dt)
    rs = rstd.to(w_dt).unsqueeze(-1)
    xh = xf * rs
    if weight is not None:
        wf = weight.to(w_dt) + float(weight_offset)
        g = dyf * wf
    else:
        g = dyf
    c1 = (g * xh).mean(dim=-1, keepdim=True)
    dxf = rs * (g - xh * c1)
    if dh_2d is not None:
        dxf = dxf + dh_2d.to(w_dt)
    dx = dxf.to(x_2d.dtype)
    dw = (dyf * xh).sum(dim=0).to(weight.dtype) if (weight is not None and need_dw) else None
    return dx, dw


# 1. ptx_rmsnorm
# ============================================================================
class _PTXRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor | None,
        eps: float,
        weight_offset: float,
        mul_in_fp32: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        D = orig_shape[-1]
        x_2d = x.contiguous().view(-1, D)
        w_c = (
            weight.contiguous()
            if (weight is not None and weight.dtype in _CUDA_PTX_DTYPES)
            else (weight.contiguous().to(x_2d.dtype) if weight is not None else None)
        )

        if _can_use_ptx_cuda(x_2d):
            ext = get_core_ptx_ext()
            y_2d, rstd = ext.rmsnorm_fwd_cuda(x_2d, w_c, float(eps), float(weight_offset), bool(mul_in_fp32))
        else:
            y_2d, rstd = _eager_rmsnorm_fwd(x_2d, w_c, float(eps), float(weight_offset), bool(mul_in_fp32))

        ctx.save_for_backward(x_2d, w_c if w_c is not None else torch.empty(0, device=x.device), rstd)
        ctx.has_weight = weight is not None
        ctx.weight_dtype = weight.dtype if weight is not None else None
        ctx.orig_shape = orig_shape
        ctx.weight_offset = float(weight_offset)
        return y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        x_2d, w_saved, rstd = ctx.saved_tensors
        w_c = w_saved if ctx.has_weight else None
        dy_2d = dy.contiguous().to(x_2d.dtype).view(-1, ctx.orig_shape[-1])
        need_dw = bool(ctx.has_weight and ctx.needs_input_grad[1])

        if _can_use_ptx_cuda(x_2d):
            ext = get_core_ptx_ext()
            dx_2d, dw_out = ext.rmsnorm_bwd_cuda(dy_2d, x_2d, w_c, rstd, ctx.weight_offset, need_dw)
            dw = (
                (dw_out if dw_out.dtype == ctx.weight_dtype else dw_out.to(ctx.weight_dtype))
                if (need_dw and dw_out is not None and dw_out.numel() > 0)
                else None
            )
        else:
            dx_2d, dw_raw = _eager_rmsnorm_bwd(dy_2d, None, x_2d, w_c, rstd, ctx.weight_offset, need_dw)
            dw = dw_raw.to(ctx.weight_dtype) if (dw_raw is not None and ctx.weight_dtype is not None) else None

        return dx_2d.view(ctx.orig_shape), dw, None, None, None


def ptx_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-6,
    *,
    weight_offset: float = 0.0,
    mul_in_fp32: bool = True,
) -> torch.Tensor:
    """132-SM persistent, 128-bit vectorized, zero-atomic Hopper PTX RMSNorm."""
    x_l = _unwrap_dtensor(x)
    w_l = _unwrap_dtensor(weight)
    assert x_l is not None
    return _PTXRMSNormFn.apply(x_l, w_l, float(eps), float(weight_offset), bool(mul_in_fp32))


# ============================================================================
# 5. ptx_cublas_active_softcap_ce (cuBLAS + Raw CUDA/PTX Online-Softmax CE)
# ============================================================================
def _select_gemm_dtype(hidden: torch.Tensor, weight: torch.Tensor) -> torch.dtype:
    if hidden.is_cuda:
        if hidden.dtype in _TENSOR_CORE_HALF_DTYPES:
            return hidden.dtype
        if weight.dtype in _TENSOR_CORE_HALF_DTYPES:
            return weight.dtype
        return torch.float32
    if hidden.dtype == torch.float64 or weight.dtype == torch.float64:
        return torch.float64
    if hidden.dtype in _TENSOR_CORE_HALF_DTYPES and weight.dtype == hidden.dtype:
        return hidden.dtype
    return torch.float32


def _accum_dtype(gemm_dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if gemm_dtype == torch.float64 else torch.float32


def _resolve_chunk_buffer_budget(device: torch.device, override_bytes: int | None = None) -> int:
    if override_bytes is not None:
        return max(16 * 1024 * 1024, int(override_bytes))
    if device.type == "cuda":
        try:
            total_hbm = torch.cuda.get_device_properties(device).total_memory
            if total_hbm >= 40 * (1024**3):
                return MAX_CHUNK_BUFFER_BYTES
        except Exception:
            pass
    return LOW_VRAM_CHUNK_BUFFER_BYTES


def _resolve_chunk_rows(
    requested_chunk_rows: int,
    vocab_size: int,
    elem_bytes: int,
    max_buffer_bytes: int = MAX_CHUNK_BUFFER_BYTES,
) -> int:
    row_bytes = max(1, vocab_size * max(2, elem_bytes))
    mem_capped = max(MIN_DYNAMIC_CHUNK_ROWS, max_buffer_bytes // row_bytes)
    return max(1, min(int(requested_chunk_rows), mem_capped))


def _linear_chunk_into(
    h_c: torch.Tensor,
    w_compute: torch.Tensor,
    b_compute: torch.Tensor | None,
    out_buf: torch.Tensor,
) -> torch.Tensor:
    logits_c = out_buf[: h_c.shape[0]]
    if b_compute is None:
        torch.mm(h_c, w_compute.t(), out=logits_c)
    else:
        torch.addmm(b_compute, h_c, w_compute.t(), out=logits_c)
    return logits_c


def _accum_weight_grad(
    grad_w_accum: torch.Tensor,
    dx_c: torch.Tensor,
    h_c: torch.Tensor,
    *,
    is_first_chunk: bool,
) -> None:
    if dx_c.is_cuda and dx_c.dtype in _TENSOR_CORE_HALF_DTYPES and grad_w_accum.dtype == torch.float32:
        if is_first_chunk:
            torch.mm(dx_c.t(), h_c, out_dtype=torch.float32, out=grad_w_accum)
        else:
            torch.addmm(grad_w_accum, dx_c.t(), h_c, out_dtype=torch.float32, out=grad_w_accum)
    elif dx_c.dtype == grad_w_accum.dtype:
        if is_first_chunk:
            torch.mm(dx_c.t(), h_c, out=grad_w_accum)
        else:
            grad_w_accum.addmm_(dx_c.t(), h_c)
    else:
        acc_dt = grad_w_accum.dtype
        if is_first_chunk:
            torch.mm(dx_c.to(acc_dt).t(), h_c.to(acc_dt), out=grad_w_accum)
        else:
            grad_w_accum.addmm_(dx_c.to(acc_dt).t(), h_c.to(acc_dt))


def _eager_rowwise_softcap_ce_inplace(
    logits_c: torch.Tensor,
    y_c: torch.Tensor,
    *,
    ignore_index: int,
    logit_softcap: float | None,
    logit_scale: float | None,
    write_grad: bool,
    row_scales: torch.Tensor | None = None,
) -> torch.Tensor:
    acc_dt = _accum_dtype(logits_c.dtype)
    vocab_size = logits_c.shape[1]
    x = logits_c.to(acc_dt)
    if logit_scale is not None:
        x = x * float(logit_scale)
    if logit_softcap is not None:
        cap = float(logit_softcap)
        t = torch.tanh(x / cap)
        z = cap * t
    else:
        t = None
        z = x

    valid_mask = (y_c != ignore_index) & (y_c >= 0) & (y_c < vocab_size)
    safe_targets = torch.where(valid_mask, y_c, 0)
    lse = torch.logsumexp(z, dim=-1)
    z_y = z.gather(1, safe_targets.unsqueeze(1)).squeeze(1)
    loss_rows = torch.where(valid_mask, lse - z_y, torch.zeros_like(lse))

    if write_grad:
        probs = torch.exp(z - lse.unsqueeze(1))
        probs.scatter_add_(1, safe_targets.unsqueeze(1), -valid_mask.to(acc_dt).unsqueeze(1))
        dx = probs * (1.0 - t * t) if t is not None else probs
        if logit_scale is not None:
            dx = dx * float(logit_scale)
        dx = torch.where(valid_mask.unsqueeze(1), dx, torch.zeros_like(dx))
        if row_scales is not None:
            dx = dx * row_scales.to(acc_dt).unsqueeze(1)
        logits_c.copy_(dx.to(logits_c.dtype))

    return loss_rows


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
        compute_accuracy: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_hidden_shape = hidden.shape
        orig_label_shape = labels.shape
        hidden_dim = orig_hidden_shape[-1]
        full_vocab = weight.shape[0]
        if weight.shape[1] != hidden_dim:
            raise ValueError(f"weight hidden dim ({weight.shape[1]}) must equal hidden dim ({hidden_dim}).")

        h_flat = hidden.reshape(-1, hidden_dim)
        y_flat = labels.reshape(-1).to(dtype=torch.long)
        n_total = h_flat.shape[0]
        if y_flat.shape[0] != n_total:
            raise ValueError(f"Flattened hidden rows ({n_total}) != flattened labels ({y_flat.shape[0]}).")

        v_eff = (
            int(unpadded_vocab_size)
            if unpadded_vocab_size is not None and 0 < int(unpadded_vocab_size) < full_vocab
            else full_vocab
        )
        w_eff = weight[:v_eff] if v_eff < full_vocab else weight
        b_eff = (bias[:v_eff] if v_eff < full_vocab else bias) if bias is not None else None

        gemm_dt = _select_gemm_dtype(h_flat, w_eff)
        acc_dt = _accum_dtype(gemm_dt)
        # Round GEMM vocab width up to a 16-byte-aligned multiple of 8 (within full_vocab, bias-free)
        # so Hopper cuBLAS uses SM90 WGMMA nvjet instead of Ampere align2 fallback (~5x faster!)
        # and every row in rowwise_softcap_ce_inplace_ptx_kernel is 16-byte LDG.E.128 aligned.
        v_gemm = (
            min(full_vocab, ((v_eff + 7) // 8) * 8)
            if (bias is None and gemm_dt in _TENSOR_CORE_HALF_DTYPES and (v_eff % 8) != 0)
            else v_eff
        )
        w_gemm_src = weight[:v_gemm] if v_gemm < full_vocab else weight

        has_active = active_indices is not None
        if has_active:
            assert active_indices is not None
            act_idx = active_indices.reshape(-1).to(dtype=torch.long)
            h_work = h_flat.index_select(0, act_idx)
            y_work = y_flat.index_select(0, act_idx)
        else:
            act_idx = None
            h_work = h_flat
            y_work = y_flat

        need_dh = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        need_db = bool(bias is not None and ctx.needs_input_grad[3])
        is_scalar_reduction = reduction in ("mean", "sum")
        write_grad_in_fwd = is_scalar_reduction and (need_dh or need_dw or need_db)

        m_work = h_work.shape[0]
        buf_budget = _resolve_chunk_buffer_budget(h_flat.device, max_buffer_bytes)
        if (
            max_buffer_bytes is None
            and not need_dw
            and h_flat.is_cuda
            and 0 < m_work <= 4096
            and torch.cuda.get_device_properties(h_flat.device).total_memory >= 75 * (1024**3)
        ):
            buf_budget = max(buf_budget, 1024 * 1024 * 1024)
        eff_chunk = _resolve_chunk_rows(
            chunk_rows, v_eff, torch.empty((), dtype=gemm_dt).element_size(), max_buffer_bytes=buf_budget
        )

        w_compute = (w_gemm_src if w_gemm_src.dtype == gemm_dt else w_gemm_src.to(gemm_dt)).contiguous()
        b_compute = None if b_eff is None else (b_eff if b_eff.dtype == gemm_dt else b_eff.to(gemm_dt)).contiguous()
        has_hscale = hidden_scale is not None and float(hidden_scale) != 1.0
        hscale_val = float(hidden_scale) if has_hscale and hidden_scale is not None else 1.0
        eff_logit_scale = float(logit_scale) if (logit_scale is not None and float(logit_scale) != 1.0) else None
        has_softcap = softcap is not None and float(softcap) > 0.0
        cap_val = float(softcap) if has_softcap and softcap is not None else 1.0
        has_lscale = eff_logit_scale is not None
        lscale_val = float(eff_logit_scale) if eff_logit_scale is not None else 1.0

        loss_work = torch.zeros((m_work,), device=h_flat.device, dtype=acc_dt)
        correct_work = torch.zeros((m_work,), device=h_flat.device, dtype=torch.float32) if compute_accuracy else None
        grad_h_work = (
            torch.empty((m_work, hidden_dim), device=h_flat.device, dtype=gemm_dt)
            if (write_grad_in_fwd and need_dh)
            else None
        )
        if write_grad_in_fwd and need_dw:
            dw_dt = gemm_dt if (weight.dtype == gemm_dt and gemm_dt in _TENSOR_CORE_HALF_DTYPES) else acc_dt
            grad_w_accum = (
                torch.empty((v_gemm, hidden_dim), device=weight.device, dtype=dw_dt)
                if m_work > 0
                else torch.zeros((v_gemm, hidden_dim), device=weight.device, dtype=dw_dt)
            )
        else:
            grad_w_accum = None
        grad_b_accum = (
            torch.zeros((v_eff,), device=weight.device, dtype=acc_dt) if (write_grad_in_fwd and need_db) else None
        )

        ext = get_core_ptx_ext() if (h_flat.is_cuda and gemm_dt in _CUDA_PTX_DTYPES) else None
        if m_work > 0:
            buf_rows = min(m_work, eff_chunk)
            logits_buf = torch.empty((buf_rows, v_gemm), device=h_flat.device, dtype=gemm_dt)
            for start in range(0, m_work, eff_chunk):
                end = min(start + eff_chunk, m_work)
                h_c = h_work[start:end]
                h_c_cast = (h_c if h_c.dtype == gemm_dt else h_c.to(gemm_dt)).contiguous()
                if has_hscale:
                    h_c_cast = (h_c_cast.to(acc_dt) * hscale_val).to(gemm_dt)
                y_c = y_work[start:end].contiguous()

                logits_full = _linear_chunk_into(h_c_cast, w_compute, b_compute, logits_buf)
                logits_c = logits_full[:, :v_eff] if v_gemm > v_eff else logits_full
                if ext is not None:
                    ext.rowwise_softcap_ce_inplace_cuda(
                        logits_c,
                        y_c,
                        loss_work[start:end],
                        None,
                        correct_work[start:end] if correct_work is not None else None,
                        int(ignore_index),
                        int(v_gemm),
                        cap_val,
                        has_softcap,
                        lscale_val,
                        has_lscale,
                        False,
                        write_grad_in_fwd,
                    )
                else:
                    if correct_work is not None:
                        with torch.no_grad():
                            preds = logits_c.argmax(dim=-1)
                            valid_c = (y_c != ignore_index) & (y_c >= 0) & (y_c < v_eff)
                            correct_work[start:end] = (valid_c & (preds == y_c)).to(torch.float32)
                    loss_work[start:end] = _eager_rowwise_softcap_ce_inplace(
                        logits_c,
                        y_c,
                        ignore_index=int(ignore_index),
                        logit_softcap=cap_val if has_softcap else None,
                        logit_scale=lscale_val if has_lscale else None,
                        write_grad=write_grad_in_fwd,
                    )
                    if write_grad_in_fwd and v_gemm > v_eff:
                        logits_full[:, v_eff:].zero_()

                if write_grad_in_fwd:
                    if need_dh and grad_h_work is not None:
                        torch.mm(logits_full, w_compute, out=grad_h_work[start:end])
                        if has_hscale:
                            grad_h_work[start:end].mul_(hscale_val)
                    if need_dw and grad_w_accum is not None:
                        _accum_weight_grad(grad_w_accum, logits_full, h_c_cast, is_first_chunk=(start == 0))
                    if need_db and grad_b_accum is not None:
                        grad_b_accum.add_(logits_c.to(acc_dt).sum(dim=0))
            del logits_buf
        if grad_w_accum is not None and v_gemm > v_eff:
            grad_w_accum = grad_w_accum[:v_eff]

        valid_source = y_work if has_active else y_flat
        valid_count = (
            ((valid_source != ignore_index) & (valid_source >= 0) & (valid_source < v_eff)).to(acc_dt).sum()
            if (reduction == "mean" or compute_accuracy)
            else None
        )
        if compute_accuracy and correct_work is not None and valid_count is not None:
            token_accuracy = (correct_work.sum() / valid_count.to(torch.float32).clamp(min=1.0)).detach()
        else:
            token_accuracy = torch.empty(0, device=h_flat.device, dtype=torch.float32)
        ctx.mark_non_differentiable(token_accuracy)

        if reduction == "none":
            if has_active and act_idx is not None:
                full_loss = torch.zeros((n_total,), device=h_flat.device, dtype=acc_dt)
                full_loss.index_copy_(0, act_idx, loss_work)
            else:
                full_loss = loss_work
            ctx.is_scalar_reduction = False
            ctx.save_for_backward(h_work, w_eff, b_eff, y_work, act_idx)
            ctx.orig_hidden_shape = orig_hidden_shape
            ctx.hidden_dtype = hidden.dtype
            ctx.weight_dtype = weight.dtype
            ctx.bias_dtype = bias.dtype if bias is not None else None
            ctx.full_vocab = full_vocab
            ctx.v_eff = v_eff
            ctx.n_total = n_total
            ctx.eff_chunk = eff_chunk
            ctx.ignore_index = int(ignore_index)
            ctx.cap_val = cap_val if has_softcap else None
            ctx.hscale_val = hscale_val if has_hscale else None
            ctx.lscale_val = lscale_val if has_lscale else None
            return full_loss.view(orig_label_shape), token_accuracy

        total_loss = loss_work.sum()
        if reduction == "mean" and valid_count is not None:
            inv_denom = valid_count.clamp(min=1.0).reciprocal()
            out_loss = total_loss * inv_denom
        else:
            inv_denom = torch.ones((), device=h_flat.device, dtype=acc_dt)
            out_loss = total_loss

        if write_grad_in_fwd and need_dh and grad_h_work is not None:
            if has_active and act_idx is not None:
                grad_h_flat = torch.zeros((n_total, hidden_dim), device=h_flat.device, dtype=gemm_dt)
                grad_h_flat.index_copy_(0, act_idx, grad_h_work)
            else:
                grad_h_flat = grad_h_work
        else:
            grad_h_flat = None

        ctx.is_scalar_reduction = True
        ctx.save_for_backward(grad_h_flat, grad_w_accum, grad_b_accum, inv_denom)
        ctx.orig_hidden_shape = orig_hidden_shape
        ctx.hidden_dtype = hidden.dtype
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.full_vocab = full_vocab
        ctx.v_eff = v_eff
        return out_loss, token_accuracy

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor, _grad_accuracy: torch.Tensor | None):
        if ctx.is_scalar_reduction:
            grad_h_flat, grad_w_accum, grad_b_accum, inv_denom = ctx.saved_tensors
            scale = grad_output.to(inv_denom.dtype) * inv_denom

            grad_hidden = None
            if grad_h_flat is not None:
                gh = grad_h_flat.to(inv_denom.dtype) * scale
                grad_hidden = gh.to(ctx.hidden_dtype).view(ctx.orig_hidden_shape)

            grad_weight = None
            if grad_w_accum is not None:
                if grad_w_accum.dtype == ctx.weight_dtype:
                    gw_eff = grad_w_accum.mul_(scale.to(grad_w_accum.dtype))
                else:
                    gw_eff = (grad_w_accum * scale).to(ctx.weight_dtype)
                if ctx.v_eff < ctx.full_vocab:
                    grad_weight = torch.zeros(
                        (ctx.full_vocab, gw_eff.shape[1]), device=gw_eff.device, dtype=ctx.weight_dtype
                    )
                    grad_weight[: ctx.v_eff] = gw_eff
                else:
                    grad_weight = gw_eff

            grad_bias = None
            if grad_b_accum is not None and ctx.bias_dtype is not None:
                gb_eff = (grad_b_accum * scale).to(ctx.bias_dtype)
                if ctx.v_eff < ctx.full_vocab:
                    grad_bias = torch.zeros((ctx.full_vocab,), device=gb_eff.device, dtype=ctx.bias_dtype)
                    grad_bias[: ctx.v_eff] = gb_eff
                else:
                    grad_bias = gb_eff

            return (
                grad_hidden,
                grad_weight,
                None,
                grad_bias,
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

        h_work, w_eff, b_eff, y_work, act_idx = ctx.saved_tensors
        need_dh = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        need_db = bool(ctx.bias_dtype is not None and ctx.needs_input_grad[3])

        gemm_dt = _select_gemm_dtype(h_work, w_eff)
        acc_dt = _accum_dtype(gemm_dt)
        go_flat = grad_output.reshape(-1)
        go_work = (go_flat.index_select(0, act_idx) if act_idx is not None else go_flat).to(acc_dt).contiguous()
        m_work, hidden_dim = h_work.shape

        w_compute = (w_eff if w_eff.dtype == gemm_dt else w_eff.to(gemm_dt)).contiguous()
        b_compute = None if b_eff is None else (b_eff if b_eff.dtype == gemm_dt else b_eff.to(gemm_dt)).contiguous()
        grad_h_work = torch.empty((m_work, hidden_dim), device=h_work.device, dtype=gemm_dt) if need_dh else None
        if need_dw:
            grad_w_accum = (
                torch.empty((ctx.v_eff, hidden_dim), device=w_eff.device, dtype=acc_dt)
                if m_work > 0
                else torch.zeros((ctx.v_eff, hidden_dim), device=w_eff.device, dtype=acc_dt)
            )
        else:
            grad_w_accum = None
        grad_b_accum = torch.zeros((ctx.v_eff,), device=w_eff.device, dtype=acc_dt) if need_db else None
        ext = get_core_ptx_ext() if (h_work.is_cuda and gemm_dt in _CUDA_PTX_DTYPES) else None

        if m_work > 0 and (need_dh or need_dw or need_db):
            logits_buf = torch.empty((min(m_work, ctx.eff_chunk), ctx.v_eff), device=h_work.device, dtype=gemm_dt)
            dummy_loss = torch.empty((min(m_work, ctx.eff_chunk),), device=h_work.device, dtype=acc_dt)
            has_sc = ctx.cap_val is not None
            cap_v = float(ctx.cap_val) if has_sc else 1.0
            has_ls = ctx.lscale_val is not None
            ls_v = float(ctx.lscale_val) if has_ls else 1.0
            for start in range(0, m_work, ctx.eff_chunk):
                end = min(start + ctx.eff_chunk, m_work)
                m_c = end - start
                h_c_cast = (
                    h_work[start:end] if h_work.dtype == gemm_dt else h_work[start:end].to(gemm_dt)
                ).contiguous()
                if ctx.hscale_val is not None:
                    h_c_cast = (h_c_cast.to(acc_dt) * ctx.hscale_val).to(gemm_dt)
                y_c = y_work[start:end].contiguous()
                logits_c = _linear_chunk_into(h_c_cast, w_compute, b_compute, logits_buf)
                if ext is not None:
                    ext.rowwise_softcap_ce_inplace_cuda(
                        logits_c,
                        y_c,
                        dummy_loss[:m_c],
                        go_work[start:end].to(torch.float32),
                        None,
                        ctx.ignore_index,
                        ctx.v_eff,
                        cap_v,
                        has_sc,
                        ls_v,
                        has_ls,
                        True,
                        True,
                    )
                else:
                    _eager_rowwise_softcap_ce_inplace(
                        logits_c,
                        y_c,
                        ignore_index=ctx.ignore_index,
                        logit_softcap=ctx.cap_val,
                        logit_scale=ctx.lscale_val,
                        write_grad=True,
                        row_scales=go_work[start:end],
                    )
                if need_dh and grad_h_work is not None:
                    torch.mm(logits_c, w_compute, out=grad_h_work[start:end])
                    if ctx.hscale_val is not None:
                        grad_h_work[start:end].mul_(ctx.hscale_val)
                if need_dw and grad_w_accum is not None:
                    _accum_weight_grad(grad_w_accum, logits_c, h_c_cast, is_first_chunk=(start == 0))
                if need_db and grad_b_accum is not None:
                    grad_b_accum.add_(logits_c.to(acc_dt).sum(dim=0))
            del logits_buf

        grad_hidden = None
        if need_dh and grad_h_work is not None:
            if act_idx is not None:
                gh_flat = torch.zeros((ctx.n_total, hidden_dim), device=h_work.device, dtype=gemm_dt)
                gh_flat.index_copy_(0, act_idx, grad_h_work)
            else:
                gh_flat = grad_h_work
            grad_hidden = gh_flat.to(ctx.hidden_dtype).view(ctx.orig_hidden_shape)

        grad_weight = None
        if need_dw and grad_w_accum is not None:
            gw_eff = grad_w_accum.to(ctx.weight_dtype)
            if ctx.v_eff < ctx.full_vocab:
                grad_weight = torch.zeros((ctx.full_vocab, hidden_dim), device=w_eff.device, dtype=ctx.weight_dtype)
                grad_weight[: ctx.v_eff] = gw_eff
            else:
                grad_weight = gw_eff

        grad_bias = None
        if need_db and grad_b_accum is not None and ctx.bias_dtype is not None:
            gb_eff = grad_b_accum.to(ctx.bias_dtype)
            if ctx.v_eff < ctx.full_vocab:
                grad_bias = torch.zeros((ctx.full_vocab,), device=w_eff.device, dtype=ctx.bias_dtype)
                grad_bias[: ctx.v_eff] = gb_eff
            else:
                grad_bias = gb_eff

        return (
            grad_hidden,
            grad_weight,
            None,
            grad_bias,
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
    """cuBLAS chunked GEMM + raw CUDA/PTX online-softmax in-place softcap CE (0 Triton, 0 D2H syncs)."""
    if reduction not in _VALID_REDUCTIONS:
        raise ValueError(f"Unsupported reduction={reduction!r}; expected one of {sorted(_VALID_REDUCTIONS)}.")
    h_l = _unwrap_dtensor(hidden)
    w_l = _unwrap_dtensor(weight)
    y_l = _unwrap_dtensor(labels)
    b_l = _unwrap_dtensor(bias)
    act_l = _unwrap_dtensor(active_indices)
    assert h_l is not None and w_l is not None and y_l is not None
    loss, token_accuracy = _PTXCublasActiveSoftcapCEFn.apply(
        h_l,
        w_l,
        y_l,
        b_l,
        act_l,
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
    if return_token_accuracy:
        return loss, token_accuracy
    return loss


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
    """Drop-in causal-LM fused cuBLAS + PTX softcap CE loss with next-token label shifting (0 D2H syncs)."""
    if shift_labels is None:
        if labels is None:
            raise ValueError("Either labels or shift_labels must be provided.")
        hidden_states = hidden_states[..., :-1, :]
        shift_labels = labels[..., 1:]
    reduction = "sum" if num_items_in_batch is not None else "mean"
    result = ptx_cublas_active_softcap_ce(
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
        reduction=reduction,
        chunk_rows=chunk_rows,
        return_token_accuracy=return_token_accuracy,
    )
    if return_token_accuracy:
        loss, token_accuracy = result
    else:
        loss = result
        token_accuracy = None
    if num_items_in_batch is not None:
        raw_denom = _unwrap_dtensor(num_items_in_batch) if isinstance(num_items_in_batch, torch.Tensor) else None
        denom = (
            raw_denom.to(device=loss.device, dtype=loss.dtype)
            if raw_denom is not None
            else torch.tensor(float(num_items_in_batch), device=loss.device, dtype=loss.dtype)
        )
        loss = loss / denom.clamp(min=1.0)
    if return_token_accuracy:
        assert token_accuracy is not None
        return loss, token_accuracy
    return loss
