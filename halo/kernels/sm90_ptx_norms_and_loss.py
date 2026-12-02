"""Pure Hopper (sm_90a) CUDA C++ + Inline PTX RMSNorm, Fused Add+RMSNorm, and Fused Linear CE.

Provides zero-spill, zero-atomic, bitwise-deterministic kernels for Mistral4 norms and causal-LM
loss with in-kernel ignore-index handling, zero D2H syncs, and real token-accuracy tracking.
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

LABEL_IGNORE_INDEX = -100
DEFAULT_CHUNK_ROWS = 4096
MIN_DYNAMIC_CHUNK_ROWS = 64
MAX_CHUNK_BUFFER_BYTES = 256 * 1024 * 1024
LOW_VRAM_CHUNK_BUFFER_BYTES = 128 * 1024 * 1024
_L2_PIN_LIMIT_BYTES = 38 * 1024 * 1024
_TENSOR_CORE_HALF_DTYPES = (torch.bfloat16, torch.float16)
_CUDA_PTX_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_VALID_REDUCTIONS = frozenset({"mean", "sum", "none"})

_ext_lock = threading.Lock()
_ext_module: Any = None
_l2_logits_scratch: dict[tuple[int, torch.dtype], torch.Tensor] = {}


def _unwrap_activation(tensor: torch.Tensor | None) -> torch.Tensor | None:
    """Unwrap a DTensor activation locally; never full_tensor() a CP-sharded hidden state."""
    if tensor is None:
        return None
    to_local = getattr(tensor, "to_local", None)
    return to_local() if callable(to_local) else tensor


def _unwrap_param(tensor: torch.Tensor | None) -> torch.Tensor | None:
    """Unwrap an FSDP2/replicated parameter DTensor differentiably."""
    if tensor is None:
        return None
    to_local = getattr(tensor, "to_local", None)
    if not callable(to_local):
        return tensor
    placements = getattr(tensor, "placements", ())
    mesh = getattr(tensor, "device_mesh", None)
    if any(getattr(p, "is_shard", lambda: False)() for p in placements) and mesh is not None and mesh.size() > 1:
        return tensor.full_tensor()
    return to_local()


def _work_dtype(t: torch.Tensor) -> torch.dtype:
    return torch.float64 if t.dtype == torch.float64 else torch.float32


def _is_hopper_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


def _get_dist() -> Any:
    dist = sys.modules.get("torch.distributed")
    if dist is not None and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        return dist
    return None


def _local_rank(dist: Any) -> int:
    return int(os.environ.get("LOCAL_RANK", str(dist.get_rank())))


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

std::vector<torch::Tensor> fused_add_rmsnorm_fwd_cuda(
    torch::Tensor x,
    torch::Tensor residual,
    c10::optional<torch::Tensor> weight_opt,
    double eps,
    double weight_offset,
    bool mul_in_fp32
);

std::vector<torch::Tensor> fused_add_rmsnorm_bwd_cuda(
    torch::Tensor dy,
    c10::optional<torch::Tensor> dh_opt,
    torch::Tensor h,
    c10::optional<torch::Tensor> weight_opt,
    torch::Tensor rstd,
    double weight_offset,
    bool need_dw
);

void rowwise_softcap_ce_inplace_cuda(
    torch::Tensor logits,
    torch::Tensor labels,
    torch::Tensor loss_out,
    c10::optional<torch::Tensor> correct_out_opt,
    c10::optional<torch::Tensor> row_scale_opt,
    int64_t ignore_index,
    double softcap,
    bool has_softcap,
    double logit_scale,
    bool has_logit_scale,
    bool has_row_scale,
    bool write_grad
);

void pin_l2_window_cuda(torch::Tensor buf, bool enable);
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
#include <unordered_map>
#include <vector>

#include "sm90_ptx_primitives.cuh"

using namespace halo_sm90;

namespace {

template <typename T> inline T* typed_ptr(torch::Tensor& t);
template <> inline float* typed_ptr<float>(torch::Tensor& t) { return t.data_ptr<float>(); }
template <> inline __nv_bfloat16* typed_ptr<__nv_bfloat16>(torch::Tensor& t) {
    return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>());
}
template <> inline __half* typed_ptr<__half>(torch::Tensor& t) {
    return reinterpret_cast<__half*>(t.data_ptr<at::Half>());
}

template <typename T> inline const T* typed_cptr(const torch::Tensor& t);
template <> inline const float* typed_cptr<float>(const torch::Tensor& t) { return t.data_ptr<float>(); }
template <> inline const __nv_bfloat16* typed_cptr<__nv_bfloat16>(const torch::Tensor& t) {
    return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>());
}
template <> inline const __half* typed_cptr<__half>(const torch::Tensor& t) {
    return reinterpret_cast<const __half*>(t.data_ptr<at::Half>());
}

// ============================================================================
// 1. Persistent 132-SM Vectorized RMSNorm & Fused Add+RMSNorm Kernels
// ============================================================================

template <typename T, bool HAS_W, bool MUL_FP32, bool FUSED_ADD, int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, 2)
void rmsnorm_fwd_ptx_kernel(
    const T* __restrict__ X,
    const T* __restrict__ R,
    const T* __restrict__ W,
    T* __restrict__ Y,
    T* __restrict__ H_out,
    float* __restrict__ Rstd,
    int64_t M,
    int64_t D,
    int64_t x_row_stride,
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
            PtxVecTraits<T>::load128(W + tid * VEC, w_buf);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                w_buf[i] += weight_offset;
                if (!MUL_FP32) w_buf[i] = PtxVecTraits<T>::round_t(w_buf[i]);
            }
        }
        for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
            const int64_t x_off = row * x_row_stride;
            const int64_t y_off = row * D;
            float x_buf[VEC];
            float sum_sq = 0.0f;
            if (tid < n_vec) {
                PtxVecTraits<T>::load128(X + x_off + tid * VEC, x_buf);
                if constexpr (FUSED_ADD) {
                    float r_buf[VEC];
                    PtxVecTraits<T>::load128(R + y_off + tid * VEC, r_buf);
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) x_buf[i] = PtxVecTraits<T>::round_t(x_buf[i] + r_buf[i]);
                    PtxVecTraits<T>::store128(H_out + y_off + tid * VEC, x_buf);
                }
                #pragma unroll
                for (int i = 0; i < VEC; ++i) sum_sq = fmaf(x_buf[i], x_buf[i], sum_sq);
            }
            float total_sq = block_reduce_sum_f32<NUM_WARPS>(sum_sq, smem_warp);
            float rstd = ptx_rsqrt_precise_f32(total_sq * inv_D + eps);
            if (tid == 0) Rstd[row] = rstd;
            if (tid < n_vec) {
                float y_buf[VEC];
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float xh = x_buf[i] * rstd;
                    if (!MUL_FP32) xh = PtxVecTraits<T>::round_t(xh);
                    y_buf[i] = HAS_W ? (xh * w_buf[i]) : xh;
                }
                PtxVecTraits<T>::store128(Y + y_off + tid * VEC, y_buf);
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
                PtxVecTraits<T>::load128(W + v0 * VEC, w0);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    w0[i] += weight_offset;
                    if (!MUL_FP32) w0[i] = PtxVecTraits<T>::round_t(w0[i]);
                }
            }
            if (v1 < n_vec) {
                PtxVecTraits<T>::load128(W + v1 * VEC, w1);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    w1[i] += weight_offset;
                    if (!MUL_FP32) w1[i] = PtxVecTraits<T>::round_t(w1[i]);
                }
            }
        }
        for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
            const int64_t x_off = row * x_row_stride;
            const int64_t y_off = row * D;
            float x0[VEC], x1[VEC];
            float sum_sq = 0.0f;
            if (v0 < n_vec) {
                PtxVecTraits<T>::load128(X + x_off + v0 * VEC, x0);
                if constexpr (FUSED_ADD) {
                    float r0[VEC];
                    PtxVecTraits<T>::load128(R + y_off + v0 * VEC, r0);
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) x0[i] = PtxVecTraits<T>::round_t(x0[i] + r0[i]);
                    PtxVecTraits<T>::store128(H_out + y_off + v0 * VEC, x0);
                }
                #pragma unroll
                for (int i = 0; i < VEC; ++i) sum_sq = fmaf(x0[i], x0[i], sum_sq);
            }
            if (v1 < n_vec) {
                PtxVecTraits<T>::load128(X + x_off + v1 * VEC, x1);
                if constexpr (FUSED_ADD) {
                    float r1[VEC];
                    PtxVecTraits<T>::load128(R + y_off + v1 * VEC, r1);
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) x1[i] = PtxVecTraits<T>::round_t(x1[i] + r1[i]);
                    PtxVecTraits<T>::store128(H_out + y_off + v1 * VEC, x1);
                }
                #pragma unroll
                for (int i = 0; i < VEC; ++i) sum_sq = fmaf(x1[i], x1[i], sum_sq);
            }
            float total_sq = block_reduce_sum_f32<NUM_WARPS>(sum_sq, smem_warp);
            float rstd = ptx_rsqrt_precise_f32(total_sq * inv_D + eps);
            if (tid == 0) Rstd[row] = rstd;

            if (v0 < n_vec) {
                float y0[VEC];
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float xh = x0[i] * rstd;
                    if (!MUL_FP32) xh = PtxVecTraits<T>::round_t(xh);
                    y0[i] = HAS_W ? (xh * w0[i]) : xh;
                }
                PtxVecTraits<T>::store128(Y + y_off + v0 * VEC, y0);
            }
            if (v1 < n_vec) {
                float y1[VEC];
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float xh = x1[i] * rstd;
                    if (!MUL_FP32) xh = PtxVecTraits<T>::round_t(xh);
                    y1[i] = HAS_W ? (xh * w1[i]) : xh;
                }
                PtxVecTraits<T>::store128(Y + y_off + v1 * VEC, y1);
            }
        }
        return;
    }

    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const int64_t x_off = row * x_row_stride;
        const int64_t y_off = row * D;
        float sum_sq = 0.0f;
        if (is_vec128) {
            const int64_t n_vec = D / VEC;
            for (int64_t v = tid; v < n_vec; v += BLOCK_THREADS) {
                float xv[VEC];
                PtxVecTraits<T>::load128(X + x_off + v * VEC, xv);
                if constexpr (FUSED_ADD) {
                    float rv[VEC];
                    PtxVecTraits<T>::load128(R + y_off + v * VEC, rv);
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) xv[i] = PtxVecTraits<T>::round_t(xv[i] + rv[i]);
                    PtxVecTraits<T>::store128(H_out + y_off + v * VEC, xv);
                }
                #pragma unroll
                for (int i = 0; i < VEC; ++i) sum_sq = fmaf(xv[i], xv[i], sum_sq);
            }
        } else {
            for (int64_t c = tid; c < D; c += BLOCK_THREADS) {
                float xv = PtxVecTraits<T>::to_f32(X[x_off + c]);
                if constexpr (FUSED_ADD) {
                    float rv = PtxVecTraits<T>::to_f32(R[y_off + c]);
                    xv = PtxVecTraits<T>::round_t(xv + rv);
                    H_out[y_off + c] = PtxVecTraits<T>::from_f32(xv);
                }
                sum_sq = fmaf(xv, xv, sum_sq);
            }
        }
        float total_sq = block_reduce_sum_f32<NUM_WARPS>(sum_sq, smem_warp);
        float rstd = ptx_rsqrt_precise_f32(total_sq * inv_D + eps);
        if (tid == 0) Rstd[row] = rstd;

        if (is_vec128) {
            const int64_t n_vec = D / VEC;
            for (int64_t v = tid; v < n_vec; v += BLOCK_THREADS) {
                float xv[VEC], yv[VEC];
                PtxVecTraits<T>::load128(X + x_off + v * VEC, xv);
                if constexpr (FUSED_ADD) {
                    float rv[VEC];
                    PtxVecTraits<T>::load128(R + y_off + v * VEC, rv);
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) xv[i] = PtxVecTraits<T>::round_t(xv[i] + rv[i]);
                }
                if (HAS_W) {
                    float wv[VEC];
                    PtxVecTraits<T>::load128(W + v * VEC, wv);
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
                PtxVecTraits<T>::store128(Y + y_off + v * VEC, yv);
            }
        } else {
            for (int64_t c = tid; c < D; c += BLOCK_THREADS) {
                float xv = PtxVecTraits<T>::to_f32(X[x_off + c]);
                if constexpr (FUSED_ADD) {
                    xv = PtxVecTraits<T>::round_t(xv + PtxVecTraits<T>::to_f32(R[y_off + c]));
                }
                float xh = xv * rstd;
                float yv = xh;
                if (HAS_W) {
                    float we = PtxVecTraits<T>::to_f32(W[c]) + weight_offset;
                    if (!MUL_FP32) {
                        xh = PtxVecTraits<T>::round_t(xh);
                        we = PtxVecTraits<T>::round_t(we);
                    }
                    yv = xh * we;
                }
                Y[y_off + c] = PtxVecTraits<T>::from_f32(yv);
            }
        }
    }
}

template <typename T, bool HAS_W, bool HAS_DH_RES, int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, BLOCK_THREADS <= 256 ? 2 : 1)
void rmsnorm_bwd_ptx_kernel(
    const T* __restrict__ dY,
    const T* __restrict__ dH_res,
    const T* __restrict__ X,
    const T* __restrict__ W,
    const float* __restrict__ Rstd,
    T* __restrict__ dX,
    float* __restrict__ dW_part,
    T* __restrict__ dW_out,
    uint32_t* __restrict__ RetireCnt,
    int64_t M,
    int64_t D,
    int64_t x_row_stride,
    float weight_offset,
    bool need_dw,
    bool is_vec128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    __shared__ float smem_warp[NUM_WARPS];
    __shared__ int s_is_last;

    const float inv_D = 1.0f / static_cast<float>(D);
    const int tid = threadIdx.x;
    const int64_t cta_id = blockIdx.x;

    if (is_vec128 && D <= static_cast<int64_t>(BLOCK_THREADS * VEC)) {
        const int64_t n_vec = D / VEC;
        float w_buf[VEC];
        float dw_acc[VEC];
        #pragma unroll
        for (int i = 0; i < VEC; ++i) dw_acc[i] = 0.0f;
        if (HAS_W && tid < n_vec) {
            PtxVecTraits<T>::load128(W + tid * VEC, w_buf);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) w_buf[i] += weight_offset;
        }
        for (int64_t row = cta_id; row < M; row += gridDim.x) {
            const int64_t x_off = row * x_row_stride;
            const int64_t y_off = row * D;
            const float rstd = Rstd[row];
            float x_buf[VEC], dy_buf[VEC];
            float dot_gx = 0.0f;
            if (tid < n_vec) {
                PtxVecTraits<T>::load128(X + x_off + tid * VEC, x_buf);
                PtxVecTraits<T>::load128(dY + y_off + tid * VEC, dy_buf);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float xh = x_buf[i] * rstd;
                    float g = HAS_W ? (dy_buf[i] * w_buf[i]) : dy_buf[i];
                    dot_gx = fmaf(g, xh, dot_gx);
                }
            }
            float c1 = block_reduce_sum_f32<NUM_WARPS>(dot_gx, smem_warp) * inv_D;
            if (tid < n_vec) {
                float dx_buf[VEC], dhr_buf[VEC];
                if constexpr (HAS_DH_RES) {
                    PtxVecTraits<T>::load128(dH_res + y_off + tid * VEC, dhr_buf);
                }
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float xh = x_buf[i] * rstd;
                    float g = HAS_W ? (dy_buf[i] * w_buf[i]) : dy_buf[i];
                    float dxv = rstd * (g - xh * c1);
                    if constexpr (HAS_DH_RES) dxv += dhr_buf[i];
                    dx_buf[i] = dxv;
                    if (HAS_W && need_dw) dw_acc[i] = fmaf(dy_buf[i], xh, dw_acc[i]);
                }
                PtxVecTraits<T>::store128(dX + y_off + tid * VEC, dx_buf);
            }
        }
        if (HAS_W && need_dw) {
            if (tid < n_vec) {
                float* dst = dW_part + cta_id * D + tid * VEC;
                #pragma unroll
                for (int i = 0; i < VEC; ++i) dst[i] = dw_acc[i];
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                uint32_t ticket = ptx_retire_cta(RetireCnt);
                s_is_last = (ticket == static_cast<uint32_t>(gridDim.x) - 1u) ? 1 : 0;
            }
            __syncthreads();
            if (s_is_last) {
                const int64_t n_ctas = static_cast<int64_t>(gridDim.x);
                for (int64_t col = tid; col < D; col += BLOCK_THREADS) {
                    float acc = 0.0f;
                    for (int64_t b = 0; b < n_ctas; ++b) acc += __ldcg(&dW_part[b * D + col]);
                    dW_out[col] = PtxVecTraits<T>::from_f32(acc);
                }
                __syncthreads();
                if (tid == 0) *RetireCnt = 0u;
            }
        }
        return;
    }

    if (HAS_W && need_dw) {
        float* part_row = dW_part + cta_id * D;
        for (int64_t c = tid; c < D; c += BLOCK_THREADS) part_row[c] = 0.0f;
        __syncthreads();
    }
    for (int64_t row = cta_id; row < M; row += gridDim.x) {
        const int64_t x_off = row * x_row_stride;
        const int64_t y_off = row * D;
        const float rstd = Rstd[row];
        float dot_gx = 0.0f;
        if (is_vec128) {
            const int64_t n_vec = D / VEC;
            for (int64_t v = tid; v < n_vec; v += BLOCK_THREADS) {
                float xv[VEC], dyv[VEC], wv[VEC];
                PtxVecTraits<T>::load128(X + x_off + v * VEC, xv);
                PtxVecTraits<T>::load128(dY + y_off + v * VEC, dyv);
                if (HAS_W) PtxVecTraits<T>::load128(W + v * VEC, wv);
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
                float xv[VEC], dyv[VEC], wv[VEC], dxv[VEC], dhr[VEC];
                PtxVecTraits<T>::load128(X + x_off + v * VEC, xv);
                PtxVecTraits<T>::load128(dY + y_off + v * VEC, dyv);
                if (HAS_W) PtxVecTraits<T>::load128(W + v * VEC, wv);
                if constexpr (HAS_DH_RES) PtxVecTraits<T>::load128(dH_res + y_off + v * VEC, dhr);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float xh = xv[i] * rstd;
                    float g = HAS_W ? (dyv[i] * (wv[i] + weight_offset)) : dyv[i];
                    float val = rstd * (g - xh * c1);
                    if constexpr (HAS_DH_RES) val += dhr[i];
                    dxv[i] = val;
                    if (HAS_W && need_dw) part_row[v * VEC + i] = fmaf(dyv[i], xh, part_row[v * VEC + i]);
                }
                PtxVecTraits<T>::store128(dX + y_off + v * VEC, dxv);
            }
        } else {
            for (int64_t c = tid; c < D; c += BLOCK_THREADS) {
                float xh = PtxVecTraits<T>::to_f32(X[x_off + c]) * rstd;
                float dyv = PtxVecTraits<T>::to_f32(dY[y_off + c]);
                float g = HAS_W ? (dyv * (PtxVecTraits<T>::to_f32(W[c]) + weight_offset)) : dyv;
                dot_gx = fmaf(g, xh, dot_gx);
            }
            float c1 = block_reduce_sum_f32<NUM_WARPS>(dot_gx, smem_warp) * inv_D;
            float* part_row = dW_part + cta_id * D;
            for (int64_t c = tid; c < D; c += BLOCK_THREADS) {
                float xh = PtxVecTraits<T>::to_f32(X[x_off + c]) * rstd;
                float dyv = PtxVecTraits<T>::to_f32(dY[y_off + c]);
                float g = HAS_W ? (dyv * (PtxVecTraits<T>::to_f32(W[c]) + weight_offset)) : dyv;
                float val = rstd * (g - xh * c1);
                if constexpr (HAS_DH_RES) val += PtxVecTraits<T>::to_f32(dH_res[y_off + c]);
                dX[y_off + c] = PtxVecTraits<T>::from_f32(val);
                if (HAS_W && need_dw) part_row[c] = fmaf(dyv, xh, part_row[c]);
            }
        }
    }
    if (HAS_W && need_dw) {
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            uint32_t ticket = ptx_retire_cta(RetireCnt);
            s_is_last = (ticket == static_cast<uint32_t>(gridDim.x) - 1u) ? 1 : 0;
        }
        __syncthreads();
        if (s_is_last) {
            const int64_t n_ctas = static_cast<int64_t>(gridDim.x);
            for (int64_t col = tid; col < D; col += BLOCK_THREADS) {
                float acc = 0.0f;
                for (int64_t b = 0; b < n_ctas; ++b) acc += __ldcg(&dW_part[b * D + col]);
                dW_out[col] = PtxVecTraits<T>::from_f32(acc);
            }
            __syncthreads();
            if (tid == 0) *RetireCnt = 0u;
        }
    }
}

// 1-warp-per-row RMSNorm for small dims (D <= 256 BF16, e.g. kv_a_layernorm), supporting strided X!
template <typename T, bool HAS_W, bool MUL_FP32, bool FUSED_ADD>
__global__ __launch_bounds__(128, 4)
void rmsnorm_fwd_warp_ptx_kernel(
    const T* __restrict__ X,
    const T* __restrict__ R,
    const T* __restrict__ W,
    T* __restrict__ Y,
    T* __restrict__ H_out,
    float* __restrict__ Rstd,
    int64_t M,
    int64_t D,
    int64_t x_row_stride,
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
        PtxVecTraits<T>::load128(W + lane * VEC, w_reg);
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
            w_reg[i] += weight_offset;
            if (!MUL_FP32) w_reg[i] = PtxVecTraits<T>::round_t(w_reg[i]);
        }
    }

    for (int64_t row = warp_id; row < M; row += total_warps) {
        const int64_t x_off = row * x_row_stride;
        const int64_t y_off = row * D;
        float x_reg[VEC];
        float sum_sq = 0.0f;
        if (lane < n_vec) {
            PtxVecTraits<T>::load128(X + x_off + lane * VEC, x_reg);
            if constexpr (FUSED_ADD) {
                float r_reg[VEC];
                PtxVecTraits<T>::load128(R + y_off + lane * VEC, r_reg);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) x_reg[i] = PtxVecTraits<T>::round_t(x_reg[i] + r_reg[i]);
                PtxVecTraits<T>::store128(H_out + y_off + lane * VEC, x_reg);
            }
            #pragma unroll
            for (int i = 0; i < VEC; ++i) sum_sq = fmaf(x_reg[i], x_reg[i], sum_sq);
        }
        float total_sq = warp_reduce_sum_f32(sum_sq);
        float rstd = ptx_rsqrt_precise_f32(total_sq * inv_D + eps);
        if (lane == 0) Rstd[row] = rstd;
        if (lane < n_vec) {
            float y_reg[VEC];
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                float xh = x_reg[i] * rstd;
                if (!MUL_FP32) xh = PtxVecTraits<T>::round_t(xh);
                y_reg[i] = HAS_W ? (xh * w_reg[i]) : xh;
            }
            PtxVecTraits<T>::store128(Y + y_off + lane * VEC, y_reg);
        }
    }
}

template <typename T, bool HAS_W, bool HAS_DH_RES>
__global__ __launch_bounds__(128, 4)
void rmsnorm_bwd_warp_ptx_kernel(
    const T* __restrict__ dY,
    const T* __restrict__ dH_res,
    const T* __restrict__ X,
    const T* __restrict__ W,
    const float* __restrict__ Rstd,
    T* __restrict__ dX,
    float* __restrict__ dW_part,
    T* __restrict__ dW_out,
    uint32_t* __restrict__ RetireCnt,
    int64_t M,
    int64_t D,
    int64_t x_row_stride,
    float weight_offset,
    bool need_dw
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    __shared__ float smem_dw[4 * 256];
    __shared__ int s_is_last;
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
        PtxVecTraits<T>::load128(W + lane * VEC, w_reg);
        #pragma unroll
        for (int i = 0; i < VEC; ++i) w_reg[i] += weight_offset;
    }

    for (int64_t row = warp_id; row < M; row += total_warps) {
        const int64_t x_off = row * x_row_stride;
        const int64_t y_off = row * D;
        const float rstd = Rstd[row];
        float x_reg[VEC], dy_reg[VEC];
        float dot_gx = 0.0f;
        if (lane < n_vec) {
            PtxVecTraits<T>::load128(X + x_off + lane * VEC, x_reg);
            PtxVecTraits<T>::load128(dY + y_off + lane * VEC, dy_reg);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                float xh = x_reg[i] * rstd;
                float g = HAS_W ? (dy_reg[i] * w_reg[i]) : dy_reg[i];
                dot_gx = fmaf(g, xh, dot_gx);
            }
        }
        float c1 = warp_reduce_sum_f32(dot_gx) * inv_D;
        if (lane < n_vec) {
            float dx_reg[VEC], dhr_reg[VEC];
            if constexpr (HAS_DH_RES) PtxVecTraits<T>::load128(dH_res + y_off + lane * VEC, dhr_reg);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                float xh = x_reg[i] * rstd;
                float g = HAS_W ? (dy_reg[i] * w_reg[i]) : dy_reg[i];
                float dxv = rstd * (g - xh * c1);
                if constexpr (HAS_DH_RES) dxv += dhr_reg[i];
                dx_reg[i] = dxv;
                if (HAS_W && need_dw) dw_acc[i] = fmaf(dy_reg[i], xh, dw_acc[i]);
            }
            PtxVecTraits<T>::store128(dX + y_off + lane * VEC, dx_reg);
        }
    }

    if (HAS_W && need_dw) {
        if (lane < n_vec) {
            #pragma unroll
            for (int i = 0; i < VEC; ++i) smem_dw[warp_in_cta * 256 + lane * VEC + i] = dw_acc[i];
        }
        __syncthreads();
        for (int64_t col = threadIdx.x; col < D; col += 128) {
            dW_part[cta_id * D + col] =
                smem_dw[0 * 256 + col] + smem_dw[1 * 256 + col] +
                smem_dw[2 * 256 + col] + smem_dw[3 * 256 + col];
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            uint32_t ticket = ptx_retire_cta(RetireCnt);
            s_is_last = (ticket == static_cast<uint32_t>(gridDim.x) - 1u) ? 1 : 0;
        }
        __syncthreads();
        if (s_is_last) {
            const int64_t n_ctas = static_cast<int64_t>(gridDim.x);
            for (int64_t col = threadIdx.x; col < D; col += 128) {
                float acc = 0.0f;
                for (int64_t b = 0; b < n_ctas; ++b) acc += __ldcg(&dW_part[b * D + col]);
                dW_out[col] = PtxVecTraits<T>::from_f32(acc);
            }
            __syncthreads();
            if (threadIdx.x == 0) *RetireCnt = 0u;
        }
    }
}

// ============================================================================
// 2. Rowwise In-Place Softcap CE + In-Kernel Token Accuracy (0 D2H syncs!)
// ============================================================================

template <typename T, bool HAS_SOFTCAP, bool HAS_LOGIT_SCALE, bool HAS_ROW_SCALE, bool WRITE_GRAD>
__global__ __launch_bounds__(512, 1)
void rowwise_softcap_ce_inplace_ptx_kernel(
    T* __restrict__ Logits,
    const int64_t* __restrict__ Labels,
    float* __restrict__ LossOut,
    float* __restrict__ CorrectOut,
    const float* __restrict__ RowScale,
    int64_t n_rows,
    int64_t vocab_size,
    int64_t logit_stride,
    int64_t ignore_index,
    float softcap,
    float inv_softcap,
    float logit_scale
) {
    constexpr int BLOCK_THREADS = 512;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    constexpr int VEC = PtxVecTraits<T>::VEC;
    __shared__ float smem_warp[NUM_WARPS];
    __shared__ int64_t smem_arg[NUM_WARPS];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const bool track_acc = (CorrectOut != nullptr);

    for (int64_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
        const int64_t label = Labels[row];
        const bool is_valid = (label != ignore_index) && (label >= 0) && (label < vocab_size);
        T* row_ptr = Logits + row * logit_stride;
        const bool is_vec128 = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u) && ((vocab_size % VEC) == 0);

        if (!is_valid) {
            if (tid == 0) {
                LossOut[row] = 0.0f;
                if (track_acc) CorrectOut[row] = 0.0f;
            }
            if constexpr (WRITE_GRAD) {
                if (is_vec128) {
                    const int64_t n_vec = vocab_size / VEC;
                    const uint4 z4{0u, 0u, 0u, 0u};
                    uint4* dst_v = reinterpret_cast<uint4*>(row_ptr);
                    for (int64_t v = tid; v < n_vec; v += BLOCK_THREADS) ptx_stg128(dst_v + v, z4);
                } else {
                    const T z = PtxVecTraits<T>::from_f32(0.0f);
                    for (int64_t c = tid; c < vocab_size; c += BLOCK_THREADS) row_ptr[c] = z;
                }
            }
            continue;
        }

        // Pass 1: Row max + deterministic argmax (lowest index wins ties)
        float local_max = -1e30f;
        int64_t local_arg = 0;
        if (is_vec128) {
            const int64_t n_vec = vocab_size / VEC;
            for (int64_t v = tid; v < n_vec; v += BLOCK_THREADS) {
                float vals[VEC];
                PtxVecTraits<T>::load128(row_ptr + v * VEC, vals);
                const int64_t base_c = v * VEC;
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float z = vals[i];
                    if constexpr (HAS_LOGIT_SCALE) z *= logit_scale;
                    if constexpr (HAS_SOFTCAP) z = softcap * ptx_fast_tanh_f32(z * inv_softcap);
                    if (z > local_max || (z == local_max && (base_c + i) < local_arg)) {
                        local_max = z;
                        local_arg = base_c + i;
                    }
                }
            }
        } else {
            for (int64_t c = tid; c < vocab_size; c += BLOCK_THREADS) {
                float z = PtxVecTraits<T>::to_f32(row_ptr[c]);
                if constexpr (HAS_LOGIT_SCALE) z *= logit_scale;
                if constexpr (HAS_SOFTCAP) z = softcap * ptx_fast_tanh_f32(z * inv_softcap);
                if (z > local_max || (z == local_max && c < local_arg)) {
                    local_max = z;
                    local_arg = c;
                }
            }
        }

        // Warp argmax reduction
        float w_max = local_max;
        int64_t w_arg = local_arg;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xffffffffu, w_max, off);
            int64_t oa = __shfl_xor_sync(0xffffffffu, w_arg, off);
            if (om > w_max || (om == w_max && oa < w_arg)) {
                w_max = om;
                w_arg = oa;
            }
        }
        if (lane == 0) {
            smem_warp[warp] = w_max;
            smem_arg[warp] = w_arg;
        }
        __syncthreads();
        if (tid == 0) {
            float b_max = smem_warp[0];
            int64_t b_arg = smem_arg[0];
            #pragma unroll
            for (int w = 1; w < NUM_WARPS; ++w) {
                float om = smem_warp[w];
                int64_t oa = smem_arg[w];
                if (om > b_max || (om == b_max && oa < b_arg)) {
                    b_max = om;
                    b_arg = oa;
                }
            }
            smem_warp[0] = b_max;
            smem_arg[0] = b_arg;
        }
        __syncthreads();
        const float row_max = smem_warp[0];
        const int64_t row_arg = smem_arg[0];
        __syncthreads();

        // Pass 2: sum(2^((z - row_max) * log2(e)))
        float local_sum = 0.0f;
        if (is_vec128) {
            const int64_t n_vec = vocab_size / VEC;
            for (int64_t v = tid; v < n_vec; v += BLOCK_THREADS) {
                float vals[VEC];
                PtxVecTraits<T>::load128(row_ptr + v * VEC, vals);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float z = vals[i];
                    if constexpr (HAS_LOGIT_SCALE) z *= logit_scale;
                    if constexpr (HAS_SOFTCAP) z = softcap * ptx_fast_tanh_f32(z * inv_softcap);
                    local_sum += ptx_ex2_f32((z - row_max) * PTX_LOG2E);
                }
            }
        } else {
            for (int64_t c = tid; c < vocab_size; c += BLOCK_THREADS) {
                float z = PtxVecTraits<T>::to_f32(row_ptr[c]);
                if constexpr (HAS_LOGIT_SCALE) z *= logit_scale;
                if constexpr (HAS_SOFTCAP) z = softcap * ptx_fast_tanh_f32(z * inv_softcap);
                local_sum += ptx_ex2_f32((z - row_max) * PTX_LOG2E);
            }
        }
        const float row_sum = block_reduce_sum_f32<NUM_WARPS>(local_sum, smem_warp);
        const float log2_sum = ptx_lg2_f32(fmaxf(row_sum, 1e-38f));
        const float lse_log2 = row_max * PTX_LOG2E + log2_sum;
        const float lse = lse_log2 * PTX_LN2;

        if (tid == 0) {
            float z_y = PtxVecTraits<T>::to_f32(row_ptr[label]);
            if constexpr (HAS_LOGIT_SCALE) z_y *= logit_scale;
            if constexpr (HAS_SOFTCAP) z_y = softcap * ptx_fast_tanh_f32(z_y * inv_softcap);
            LossOut[row] = lse - z_y;
            if (track_acc) CorrectOut[row] = (row_arg == label) ? 1.0f : 0.0f;
        }
        __syncthreads();

        if constexpr (WRITE_GRAD) {
            const float rscale = HAS_ROW_SCALE ? RowScale[row] : 1.0f;
            const float g_scale = HAS_LOGIT_SCALE ? (rscale * logit_scale) : rscale;
            if (is_vec128) {
                const int64_t n_vec = vocab_size / VEC;
                for (int64_t v = tid; v < n_vec; v += BLOCK_THREADS) {
                    float vals[VEC], grads[VEC];
                    PtxVecTraits<T>::load128(row_ptr + v * VEC, vals);
                    const int64_t base_c = v * VEC;
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) {
                        float x = vals[i];
                        if constexpr (HAS_LOGIT_SCALE) x *= logit_scale;
                        float z = x;
                        float dcap = 1.0f;
                        if constexpr (HAS_SOFTCAP) {
                            float th = ptx_fast_tanh_f32(x * inv_softcap);
                            z = softcap * th;
                            dcap = 1.0f - th * th;
                        }
                        float prob = ptx_ex2_f32(z * PTX_LOG2E - lse_log2);
                        float g = ptx_selp_f32((base_c + i) == label, prob - 1.0f, prob);
                        grads[i] = g * dcap * g_scale;
                    }
                    PtxVecTraits<T>::store128(row_ptr + v * VEC, grads);
                }
            } else {
                for (int64_t c = tid; c < vocab_size; c += BLOCK_THREADS) {
                    float x = PtxVecTraits<T>::to_f32(row_ptr[c]);
                    if constexpr (HAS_LOGIT_SCALE) x *= logit_scale;
                    float z = x;
                    float dcap = 1.0f;
                    if constexpr (HAS_SOFTCAP) {
                        float th = ptx_fast_tanh_f32(x * inv_softcap);
                        z = softcap * th;
                        dcap = 1.0f - th * th;
                    }
                    float prob = ptx_ex2_f32(z * PTX_LOG2E - lse_log2);
                    float g = ptx_selp_f32(c == label, prob - 1.0f, prob);
                    row_ptr[c] = PtxVecTraits<T>::from_f32(g * dcap * g_scale);
                }
            }
        }
    }
}

// ============================================================================
// Typed Launch Helpers
// ============================================================================

template <typename T, bool FUSED_ADD>
std::vector<torch::Tensor> launch_rmsnorm_fwd_typed(
    torch::Tensor x,
    c10::optional<torch::Tensor> residual_opt,
    c10::optional<torch::Tensor> weight_opt,
    float eps,
    float weight_offset,
    bool mul_in_fp32
) {
    const int64_t M = x.size(0);
    const int64_t D = x.size(1);
    const int64_t x_row_stride = x.stride(0);
    auto y = torch::empty({M, D}, x.options());
    auto rstd = torch::empty({M}, x.options().dtype(torch::kFloat32));
    torch::Tensor h_out = FUSED_ADD ? torch::empty({M, D}, x.options()) : torch::Tensor();
    if (M == 0 || D == 0) {
        return FUSED_ADD ? std::vector<torch::Tensor>{y, h_out, rstd} : std::vector<torch::Tensor>{y, rstd};
    }

    const bool has_w = weight_opt.has_value() && weight_opt.value().defined();
    const T* x_ptr = typed_cptr<T>(x);
    const T* r_ptr = FUSED_ADD ? typed_cptr<T>(residual_opt.value()) : nullptr;
    const T* w_ptr = has_w ? typed_cptr<T>(weight_opt.value()) : nullptr;
    T* y_ptr = typed_ptr<T>(y);
    T* h_ptr = FUSED_ADD ? typed_ptr<T>(h_out) : nullptr;
    float* rstd_ptr = rstd.data_ptr<float>();

    constexpr int VEC = PtxVecTraits<T>::VEC;
    bool is_vec128 = ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(y_ptr) & 15u) == 0u) &&
                     (!has_w || ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u)) &&
                     (!FUSED_ADD || (((reinterpret_cast<uintptr_t>(r_ptr) & 15u) == 0u) &&
                                     ((reinterpret_cast<uintptr_t>(h_ptr) & 15u) == 0u))) &&
                     ((D % VEC) == 0) &&
                     ((x_row_stride % VEC) == 0);

    const bool use_warp_small = is_vec128 && (D <= static_cast<int64_t>(32 * VEC));
    const int64_t grid = use_warp_small
        ? std::min<int64_t>((M + 3) / 4, HOPPER_NUM_SMS * 16)
        : std::min<int64_t>(M, HOPPER_NUM_SMS * 2);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index());

    auto dispatch = [&](auto has_w_tag, auto mul_tag) {
        constexpr bool HW = decltype(has_w_tag)::value;
        constexpr bool MF = decltype(mul_tag)::value;
        if (use_warp_small) {
            rmsnorm_fwd_warp_ptx_kernel<T, HW, MF, FUSED_ADD><<<grid, 128, 0, stream>>>(
                x_ptr, r_ptr, w_ptr, y_ptr, h_ptr, rstd_ptr, M, D, x_row_stride, eps, weight_offset
            );
        } else {
            rmsnorm_fwd_ptx_kernel<T, HW, MF, FUSED_ADD, 256><<<grid, 256, 0, stream>>>(
                x_ptr, r_ptr, w_ptr, y_ptr, h_ptr, rstd_ptr, M, D, x_row_stride, eps, weight_offset, is_vec128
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
    return FUSED_ADD ? std::vector<torch::Tensor>{y, h_out, rstd} : std::vector<torch::Tensor>{y, rstd};
}

struct NormBwdScratch {
    torch::Tensor dw_part;
    torch::Tensor retire;
};

NormBwdScratch& get_norm_bwd_scratch(int device_idx, int64_t n_elems, const torch::TensorOptions& opts) {
    static std::mutex mu;
    static std::unordered_map<int, NormBwdScratch> table;
    std::lock_guard<std::mutex> lock(mu);
    auto& s = table[device_idx];
    if (!s.retire.defined()) {
        s.retire = torch::zeros({1}, opts.dtype(torch::kInt32));
    }
    if (!s.dw_part.defined() || s.dw_part.numel() < n_elems) {
        s.dw_part = torch::empty({n_elems}, opts.dtype(torch::kFloat32));
    }
    return s;
}

template <typename T>
std::vector<torch::Tensor> launch_rmsnorm_bwd_typed(
    torch::Tensor dy,
    c10::optional<torch::Tensor> dh_opt,
    torch::Tensor x,
    c10::optional<torch::Tensor> weight_opt,
    torch::Tensor rstd,
    float weight_offset,
    bool need_dw
) {
    const int64_t M = x.size(0);
    const int64_t D = x.size(1);
    const int64_t x_row_stride = x.stride(0);
    const bool has_w = weight_opt.has_value() && weight_opt.value().defined();
    const bool has_dh = dh_opt.has_value() && dh_opt.value().defined();

    auto dx = torch::empty({M, D}, x.options());
    torch::Tensor dw = (has_w && need_dw) ? torch::empty({D}, weight_opt.value().options()) : torch::Tensor();
    if (M == 0 || D == 0) {
        if (has_w && need_dw) dw.zero_();
        return {dx, dw};
    }

    constexpr int VEC = PtxVecTraits<T>::VEC;
    const T* dy_ptr = typed_cptr<T>(dy);
    const T* dh_ptr = has_dh ? typed_cptr<T>(dh_opt.value()) : nullptr;
    const T* x_ptr = typed_cptr<T>(x);
    const T* w_ptr = has_w ? typed_cptr<T>(weight_opt.value()) : nullptr;
    const float* rstd_ptr = rstd.data_ptr<float>();
    T* dx_ptr = typed_ptr<T>(dx);

    bool is_vec128 = ((reinterpret_cast<uintptr_t>(dy_ptr) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u) &&
                     ((reinterpret_cast<uintptr_t>(dx_ptr) & 15u) == 0u) &&
                     (!has_w || ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u)) &&
                     (!has_dh || ((reinterpret_cast<uintptr_t>(dh_ptr) & 15u) == 0u)) &&
                     ((D % VEC) == 0) &&
                     ((x_row_stride % VEC) == 0);

    const bool use_warp_small = is_vec128 && (D <= static_cast<int64_t>(32 * VEC));
    const bool use_512_reg = (!use_warp_small) && is_vec128 &&
                             (D > static_cast<int64_t>(256 * VEC)) &&
                             (D <= static_cast<int64_t>(512 * VEC));
    const int64_t n_ctas = use_warp_small
        ? std::min<int64_t>((M + 3) / 4, HOPPER_NUM_SMS * 4)
        : std::min<int64_t>(M, (M <= 512) ? HOPPER_NUM_SMS : (HOPPER_NUM_SMS * 2));

    float* dwp_ptr = nullptr;
    T* dw_out_ptr = nullptr;
    uint32_t* retire_ptr = nullptr;
    if (has_w && need_dw) {
        auto& scratch = get_norm_bwd_scratch(x.device().index(), n_ctas * D, x.options());
        dwp_ptr = scratch.dw_part.data_ptr<float>();
        dw_out_ptr = typed_ptr<T>(dw);
        retire_ptr = reinterpret_cast<uint32_t*>(scratch.retire.data_ptr<int32_t>());
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index());
    auto launch_bwd = [&](auto hw_tag, auto dh_tag) {
        constexpr bool HW = decltype(hw_tag)::value;
        constexpr bool DH = decltype(dh_tag)::value;
        if (use_warp_small) {
            rmsnorm_bwd_warp_ptx_kernel<T, HW, DH><<<n_ctas, 128, 0, stream>>>(
                dy_ptr, dh_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, dwp_ptr, dw_out_ptr, retire_ptr,
                M, D, x_row_stride, weight_offset, need_dw
            );
        } else if (use_512_reg) {
            rmsnorm_bwd_ptx_kernel<T, HW, DH, 512><<<n_ctas, 512, 0, stream>>>(
                dy_ptr, dh_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, dwp_ptr, dw_out_ptr, retire_ptr,
                M, D, x_row_stride, weight_offset, need_dw, true
            );
        } else {
            rmsnorm_bwd_ptx_kernel<T, HW, DH, 256><<<n_ctas, 256, 0, stream>>>(
                dy_ptr, dh_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, dwp_ptr, dw_out_ptr, retire_ptr,
                M, D, x_row_stride, weight_offset, need_dw, is_vec128
            );
        }
    };
    if (has_w) {
        if (has_dh) launch_bwd(std::true_type{}, std::true_type{});
        else launch_bwd(std::true_type{}, std::false_type{});
    } else {
        if (has_dh) launch_bwd(std::false_type{}, std::true_type{});
        else launch_bwd(std::false_type{}, std::false_type{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx, dw};
}

template <typename T>
void launch_rowwise_ce_typed(
    torch::Tensor logits,
    torch::Tensor labels,
    torch::Tensor loss_out,
    c10::optional<torch::Tensor> correct_out_opt,
    c10::optional<torch::Tensor> row_scale_opt,
    int64_t ignore_index,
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
    float* corr_ptr = (correct_out_opt.has_value() && correct_out_opt.value().defined())
        ? correct_out_opt.value().data_ptr<float>()
        : nullptr;
    const float* rs_ptr = (has_row_scale && row_scale_opt.has_value() && row_scale_opt.value().defined())
        ? row_scale_opt.value().data_ptr<float>()
        : nullptr;
    const int64_t grid = std::min<int64_t>(n_rows, HOPPER_NUM_SMS * 4);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(logits.device().index());

    const int mask = (has_softcap ? 8 : 0) | (has_logit_scale ? 4 : 0) | (has_row_scale ? 2 : 0) | (write_grad ? 1 : 0);
    #define LAUNCH_CE_CASE(SC, LS, RS, WG)                                                     \
        rowwise_softcap_ce_inplace_ptx_kernel<T, SC, LS, RS, WG><<<grid, 512, 0, stream>>>(    \
            typed_ptr<T>(logits), labels.data_ptr<int64_t>(), loss_out.data_ptr<float>(),      \
            corr_ptr, rs_ptr, n_rows, vocab_size, logits.stride(0), ignore_index,              \
            softcap, inv_softcap, logit_scale);                                                \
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

std::vector<torch::Tensor> rmsnorm_fwd_cuda(
    torch::Tensor x, c10::optional<torch::Tensor> weight_opt, double eps, double weight_offset, bool mul_in_fp32
) {
    c10::cuda::CUDAGuard guard(x.device());
    if (x.scalar_type() == torch::kBFloat16)
        return launch_rmsnorm_fwd_typed<__nv_bfloat16, false>(x, c10::nullopt, weight_opt, float(eps), float(weight_offset), mul_in_fp32);
    if (x.scalar_type() == torch::kHalf)
        return launch_rmsnorm_fwd_typed<__half, false>(x, c10::nullopt, weight_opt, float(eps), float(weight_offset), mul_in_fp32);
    return launch_rmsnorm_fwd_typed<float, false>(x, c10::nullopt, weight_opt, float(eps), float(weight_offset), mul_in_fp32);
}

std::vector<torch::Tensor> rmsnorm_bwd_cuda(
    torch::Tensor dy, torch::Tensor x, c10::optional<torch::Tensor> weight_opt,
    torch::Tensor rstd, double weight_offset, bool need_dw
) {
    c10::cuda::CUDAGuard guard(x.device());
    if (x.scalar_type() == torch::kBFloat16)
        return launch_rmsnorm_bwd_typed<__nv_bfloat16>(dy, c10::nullopt, x, weight_opt, rstd, float(weight_offset), need_dw);
    if (x.scalar_type() == torch::kHalf)
        return launch_rmsnorm_bwd_typed<__half>(dy, c10::nullopt, x, weight_opt, rstd, float(weight_offset), need_dw);
    return launch_rmsnorm_bwd_typed<float>(dy, c10::nullopt, x, weight_opt, rstd, float(weight_offset), need_dw);
}

std::vector<torch::Tensor> fused_add_rmsnorm_fwd_cuda(
    torch::Tensor x, torch::Tensor residual, c10::optional<torch::Tensor> weight_opt,
    double eps, double weight_offset, bool mul_in_fp32
) {
    c10::cuda::CUDAGuard guard(x.device());
    if (x.scalar_type() == torch::kBFloat16)
        return launch_rmsnorm_fwd_typed<__nv_bfloat16, true>(x, residual, weight_opt, float(eps), float(weight_offset), mul_in_fp32);
    if (x.scalar_type() == torch::kHalf)
        return launch_rmsnorm_fwd_typed<__half, true>(x, residual, weight_opt, float(eps), float(weight_offset), mul_in_fp32);
    return launch_rmsnorm_fwd_typed<float, true>(x, residual, weight_opt, float(eps), float(weight_offset), mul_in_fp32);
}

std::vector<torch::Tensor> fused_add_rmsnorm_bwd_cuda(
    torch::Tensor dy, c10::optional<torch::Tensor> dh_opt, torch::Tensor h,
    c10::optional<torch::Tensor> weight_opt, torch::Tensor rstd, double weight_offset, bool need_dw
) {
    c10::cuda::CUDAGuard guard(h.device());
    if (h.scalar_type() == torch::kBFloat16)
        return launch_rmsnorm_bwd_typed<__nv_bfloat16>(dy, dh_opt, h, weight_opt, rstd, float(weight_offset), need_dw);
    if (h.scalar_type() == torch::kHalf)
        return launch_rmsnorm_bwd_typed<__half>(dy, dh_opt, h, weight_opt, rstd, float(weight_offset), need_dw);
    return launch_rmsnorm_bwd_typed<float>(dy, dh_opt, h, weight_opt, rstd, float(weight_offset), need_dw);
}

void rowwise_softcap_ce_inplace_cuda(
    torch::Tensor logits, torch::Tensor labels, torch::Tensor loss_out,
    c10::optional<torch::Tensor> correct_out_opt, c10::optional<torch::Tensor> row_scale_opt,
    int64_t ignore_index, double softcap, bool has_softcap,
    double logit_scale, bool has_logit_scale, bool has_row_scale, bool write_grad
) {
    c10::cuda::CUDAGuard guard(logits.device());
    if (logits.scalar_type() == torch::kBFloat16) {
        launch_rowwise_ce_typed<__nv_bfloat16>(
            logits, labels, loss_out, correct_out_opt, row_scale_opt, ignore_index,
            float(softcap), has_softcap, float(logit_scale), has_logit_scale, has_row_scale, write_grad);
    } else if (logits.scalar_type() == torch::kHalf) {
        launch_rowwise_ce_typed<__half>(
            logits, labels, loss_out, correct_out_opt, row_scale_opt, ignore_index,
            float(softcap), has_softcap, float(logit_scale), has_logit_scale, has_row_scale, write_grad);
    } else {
        launch_rowwise_ce_typed<float>(
            logits, labels, loss_out, correct_out_opt, row_scale_opt, ignore_index,
            float(softcap), has_softcap, float(logit_scale), has_logit_scale, has_row_scale, write_grad);
    }
}

void pin_l2_window_cuda(torch::Tensor buf, bool enable) {
    if (!buf.defined() || !buf.is_cuda() || buf.numel() == 0) return;
    c10::cuda::CUDAGuard guard(buf.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(buf.device().index());
    cudaStreamAttrValue attr{};
    auto& win = attr.accessPolicyWindow;
    if (!enable) {
        win.base_ptr = nullptr;
        win.num_bytes = 0;
        win.hitRatio = 0.0f;
        win.hitProp = cudaAccessPropertyNormal;
        win.missProp = cudaAccessPropertyNormal;
        cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
        cudaCtxResetPersistingL2Cache();
        return;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, buf.device().index()) != cudaSuccess) return;
    if (prop.persistingL2CacheMaxSize <= 0 || prop.accessPolicyMaxWindowSize <= 0) return;
    const size_t buf_bytes = static_cast<size_t>(buf.numel()) * static_cast<size_t>(buf.element_size());
    const size_t max_persist = static_cast<size_t>(prop.persistingL2CacheMaxSize);
    const size_t max_win = static_cast<size_t>(prop.accessPolicyMaxWindowSize);
    const size_t limit_bytes = (buf_bytes < max_persist) ? buf_bytes : max_persist;
    const size_t win_bytes = (buf_bytes < max_win) ? buf_bytes : max_win;
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, limit_bytes);
    win.base_ptr = buf.data_ptr();
    win.num_bytes = win_bytes;
    win.hitRatio = 1.0f;
    win.hitProp = cudaAccessPropertyPersisting;
    win.missProp = cudaAccessPropertyStreaming;
    cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
}
"""


def get_core_ptx_ext(force_reload: bool = False) -> Any:
    """Compile (once, multi-rank safe) and return the Hopper sm_90a core PTX extension."""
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

        def _compile():
            return load_inline(
                name=mod_name,
                cpp_sources=_CORE_CPP_SRC,
                cuda_sources=_CORE_CUDA_SRC,
                functions=[
                    "rmsnorm_fwd_cuda",
                    "rmsnorm_bwd_cuda",
                    "fused_add_rmsnorm_fwd_cuda",
                    "fused_add_rmsnorm_bwd_cuda",
                    "rowwise_softcap_ce_inplace_cuda",
                    "pin_l2_window_cuda",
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


def _can_use_ptx_cuda(t: torch.Tensor) -> bool:
    return t.is_cuda and t.dtype in _CUDA_PTX_DTYPES and get_core_ptx_ext() is not None


def _as_2d_last_contig(x: torch.Tensor) -> torch.Tensor:
    """View a tensor as 2D [M, D] preserving strided rows when stride(-1) == 1 and rows are uniformly strided."""
    D = x.shape[-1]
    if x.ndim == 2 and x.stride(1) == 1:
        return x
    if x.ndim == 3 and x.stride(2) == 1 and x.stride(0) == x.shape[1] * x.stride(1):
        return x.as_strided((x.shape[0] * x.shape[1], D), (x.stride(1), 1))
    return x.contiguous().view(-1, D)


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
    g = dyf * (weight.to(w_dt) + float(weight_offset)) if weight is not None else dyf
    c1 = (g * xh).mean(dim=-1, keepdim=True)
    dxf = rs * (g - xh * c1)
    if dh_2d is not None:
        dxf = dxf + dh_2d.to(w_dt)
    dx = dxf.to(x_2d.dtype)
    dw = (dyf * xh).sum(dim=0).to(weight.dtype) if (weight is not None and need_dw) else None
    return dx, dw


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
        x_2d = _as_2d_last_contig(x)
        w_c = weight.contiguous().to(x_2d.dtype) if weight is not None else None
        if _can_use_ptx_cuda(x_2d):
            y_2d, rstd = get_core_ptx_ext().rmsnorm_fwd_cuda(
                x_2d, w_c, float(eps), float(weight_offset), bool(mul_in_fp32)
            )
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
            dx_2d, dw_out = get_core_ptx_ext().rmsnorm_bwd_cuda(dy_2d, x_2d, w_c, rstd, ctx.weight_offset, need_dw)
            dw = dw_out.to(ctx.weight_dtype) if (need_dw and dw_out is not None and dw_out.numel() > 0) else None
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
    """132-SM persistent, 128-bit vectorized, zero-atomic Hopper PTX RMSNorm (supports strided rows)."""
    x_l = _unwrap_activation(x)
    w_l = _unwrap_param(weight)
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        D = orig_shape[-1]
        x_2d = x.contiguous().view(-1, D)
        r_2d = residual.contiguous().to(x_2d.dtype).view(-1, D)
        w_c = weight.contiguous().to(x_2d.dtype) if weight is not None else None
        if _can_use_ptx_cuda(x_2d):
            y_2d, h_2d, rstd = get_core_ptx_ext().fused_add_rmsnorm_fwd_cuda(
                x_2d, r_2d, w_c, float(eps), float(weight_offset), bool(mul_in_fp32)
            )
        else:
            w_dt = _work_dtype(x_2d)
            h_2d = (x_2d.to(w_dt) + r_2d.to(w_dt)).to(x_2d.dtype)
            y_2d, rstd = _eager_rmsnorm_fwd(h_2d, w_c, float(eps), float(weight_offset), bool(mul_in_fp32))

        ctx.save_for_backward(h_2d, w_c if w_c is not None else torch.empty(0, device=x.device), rstd)
        ctx.has_weight = weight is not None
        ctx.weight_dtype = weight.dtype if weight is not None else None
        ctx.res_dtype = residual.dtype
        ctx.orig_shape = orig_shape
        ctx.weight_offset = float(weight_offset)
        return y_2d.view(orig_shape), h_2d.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor | None, dh: torch.Tensor | None):
        h_2d, w_saved, rstd = ctx.saved_tensors
        w_c = w_saved if ctx.has_weight else None
        D = ctx.orig_shape[-1]
        dy_2d = dy.contiguous().to(h_2d.dtype).view(-1, D) if dy is not None else torch.zeros_like(h_2d)
        dh_2d = dh.contiguous().to(h_2d.dtype).view(-1, D) if dh is not None else None
        need_dw = bool(ctx.has_weight and ctx.needs_input_grad[2])
        if _can_use_ptx_cuda(h_2d):
            dx_2d, dw_out = get_core_ptx_ext().fused_add_rmsnorm_bwd_cuda(
                dy_2d, dh_2d, h_2d, w_c, rstd, ctx.weight_offset, need_dw
            )
            dw = dw_out.to(ctx.weight_dtype) if (need_dw and dw_out is not None and dw_out.numel() > 0) else None
        else:
            dx_2d, dw_raw = _eager_rmsnorm_bwd(dy_2d, dh_2d, h_2d, w_c, rstd, ctx.weight_offset, need_dw)
            dw = dw_raw.to(ctx.weight_dtype) if (dw_raw is not None and ctx.weight_dtype is not None) else None

        dx = dx_2d.view(ctx.orig_shape)
        dres = dx.to(ctx.res_dtype) if ctx.needs_input_grad[1] else None
        return (dx if ctx.needs_input_grad[0] else None), dres, dw, None, None, None


def ptx_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-6,
    *,
    weight_offset: float = 0.0,
    mul_in_fp32: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass Hopper PTX fused residual-add + RMSNorm returning ``(normed_y, updated_residual_h)``."""
    x_l = _unwrap_activation(x)
    r_l = _unwrap_activation(residual)
    w_l = _unwrap_param(weight)
    assert x_l is not None and r_l is not None
    return _PTXFusedAddRMSNormFn.apply(x_l, r_l, w_l, float(eps), float(weight_offset), bool(mul_in_fp32))


def _select_gemm_dtype(hidden: torch.Tensor, weight: torch.Tensor) -> torch.dtype:
    if hidden.dtype == torch.float64 or weight.dtype == torch.float64:
        return torch.float64
    if hidden.is_cuda and torch.is_autocast_enabled():
        ac = torch.get_autocast_dtype("cuda")
        if ac in _TENSOR_CORE_HALF_DTYPES:
            return ac
    if hidden.dtype in _TENSOR_CORE_HALF_DTYPES:
        return hidden.dtype
    if weight.dtype in _TENSOR_CORE_HALF_DTYPES:
        return weight.dtype
    return torch.float32


def _accum_dtype(gemm_dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if gemm_dtype == torch.float64 else torch.float32


def _resolve_chunk_rows(chunk_rows: int, vocab_size: int, elem_bytes: int, max_buffer_bytes: int) -> int:
    max_rows = max(1, max_buffer_bytes // max(1, vocab_size * elem_bytes))
    if max_rows >= MIN_DYNAMIC_CHUNK_ROWS:
        max_rows = (max_rows // 64) * 64
    return max(1, min(int(chunk_rows), max_rows))


def _get_l2_logits_scratch(device: torch.device, dtype: torch.dtype, rows: int, cols: int) -> torch.Tensor:
    needed = rows * cols
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    if device.type != "cuda" or needed * elem_bytes > _L2_PIN_LIMIT_BYTES:
        return torch.empty((rows, cols), device=device, dtype=dtype)
    key = (device.index if device.index is not None else torch.cuda.current_device(), dtype)
    buf = _l2_logits_scratch.get(key)
    if buf is None or buf.numel() < needed:
        buf = torch.empty((needed,), device=device, dtype=dtype)
        _l2_logits_scratch[key] = buf
    return buf[:needed].view(rows, cols)


def _linear_chunk_into(
    h_c: torch.Tensor, w_c: torch.Tensor, b_c: torch.Tensor | None, buf: torch.Tensor
) -> torch.Tensor:
    out = buf[: h_c.shape[0]]
    torch.mm(h_c, w_c.t(), out=out)
    if b_c is not None:
        out.add_(b_c)
    return out


def _accum_weight_grad(
    grad_w_accum: torch.Tensor, dx_c: torch.Tensor, h_c: torch.Tensor, *, is_first_chunk: bool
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
) -> tuple[torch.Tensor, torch.Tensor]:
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
    correct_rows = ((z.argmax(dim=-1) == safe_targets) & valid_mask).to(acc_dt)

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

    return loss_rows, correct_rows


class _PTXCublasSoftcapCEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        bias: torch.Tensor | None,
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

        h_flat = hidden.reshape(-1, hidden_dim)
        y_flat = labels.reshape(-1).to(dtype=torch.long)
        n_total = h_flat.shape[0]
        v_eff = (
            int(unpadded_vocab_size)
            if unpadded_vocab_size is not None and 0 < int(unpadded_vocab_size) < full_vocab
            else full_vocab
        )
        w_eff = weight[:v_eff] if v_eff < full_vocab else weight
        b_eff = (bias[:v_eff] if v_eff < full_vocab else bias) if bias is not None else None

        gemm_dt = _select_gemm_dtype(h_flat, w_eff)
        acc_dt = _accum_dtype(gemm_dt)
        buf_budget = int(max_buffer_bytes) if max_buffer_bytes is not None else MAX_CHUNK_BUFFER_BYTES
        eff_chunk = _resolve_chunk_rows(
            chunk_rows, v_eff, torch.empty((), dtype=gemm_dt).element_size(), max_buffer_bytes=buf_budget
        )

        need_dh = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        need_db = bool(bias is not None and ctx.needs_input_grad[3])
        is_scalar_reduction = reduction in ("mean", "sum")
        write_grad_in_fwd = is_scalar_reduction and (need_dh or need_dw or need_db)

        w_compute = (w_eff if w_eff.dtype == gemm_dt else w_eff.to(gemm_dt)).contiguous()
        b_compute = None if b_eff is None else (b_eff if b_eff.dtype == gemm_dt else b_eff.to(gemm_dt)).contiguous()
        has_hscale = hidden_scale is not None and float(hidden_scale) != 1.0
        hscale_val = float(hidden_scale) if has_hscale and hidden_scale is not None else 1.0
        eff_logit_scale = float(logit_scale) if (logit_scale is not None and float(logit_scale) != 1.0) else None
        has_softcap = softcap is not None and float(softcap) > 0.0
        cap_val = float(softcap) if has_softcap and softcap is not None else 1.0
        has_lscale = eff_logit_scale is not None
        lscale_val = float(eff_logit_scale) if eff_logit_scale is not None else 1.0

        loss_rows = torch.zeros((n_total,), device=h_flat.device, dtype=acc_dt)
        corr_rows = torch.zeros((n_total,), device=h_flat.device, dtype=acc_dt) if compute_accuracy else None
        grad_h_flat = (
            torch.empty((n_total, hidden_dim), device=h_flat.device, dtype=gemm_dt)
            if (write_grad_in_fwd and need_dh)
            else None
        )
        if write_grad_in_fwd and need_dw:
            dw_dt = gemm_dt if (weight.dtype == gemm_dt and gemm_dt in _TENSOR_CORE_HALF_DTYPES) else acc_dt
            grad_w_accum = (
                torch.empty((v_eff, hidden_dim), device=weight.device, dtype=dw_dt)
                if n_total > 0
                else torch.zeros((v_eff, hidden_dim), device=weight.device, dtype=dw_dt)
            )
        else:
            grad_w_accum = None
        grad_b_accum = (
            torch.zeros((v_eff,), device=weight.device, dtype=acc_dt) if (write_grad_in_fwd and need_db) else None
        )

        ext = get_core_ptx_ext() if (h_flat.is_cuda and gemm_dt in _CUDA_PTX_DTYPES) else None
        if n_total > 0:
            buf_rows = min(n_total, eff_chunk)
            logits_buf = _get_l2_logits_scratch(h_flat.device, gemm_dt, buf_rows, v_eff)
            l2_target: torch.Tensor | None = None
            if ext is not None:
                if logits_buf.numel() * logits_buf.element_size() <= _L2_PIN_LIMIT_BYTES:
                    l2_target = logits_buf
                elif h_flat.is_contiguous() and h_flat.numel() * h_flat.element_size() <= _L2_PIN_LIMIT_BYTES:
                    l2_target = h_flat
            if l2_target is not None:
                ext.pin_l2_window_cuda(l2_target, True)
            try:
                for start in range(0, n_total, eff_chunk):
                    end = min(start + eff_chunk, n_total)
                    h_c = h_flat[start:end]
                    h_c_cast = (h_c if h_c.dtype == gemm_dt else h_c.to(gemm_dt)).contiguous()
                    if has_hscale:
                        h_c_cast = (h_c_cast.to(acc_dt) * hscale_val).to(gemm_dt)
                    y_c = y_flat[start:end].contiguous()

                    logits_c = _linear_chunk_into(h_c_cast, w_compute, b_compute, logits_buf)
                    if ext is not None:
                        ext.rowwise_softcap_ce_inplace_cuda(
                            logits_c,
                            y_c,
                            loss_rows[start:end],
                            corr_rows[start:end] if corr_rows is not None else None,
                            None,
                            int(ignore_index),
                            cap_val,
                            has_softcap,
                            lscale_val,
                            has_lscale,
                            False,
                            write_grad_in_fwd,
                        )
                    else:
                        lr_c, cr_c = _eager_rowwise_softcap_ce_inplace(
                            logits_c,
                            y_c,
                            ignore_index=int(ignore_index),
                            logit_softcap=cap_val if has_softcap else None,
                            logit_scale=lscale_val if has_lscale else None,
                            write_grad=write_grad_in_fwd,
                        )
                        loss_rows[start:end] = lr_c
                        if corr_rows is not None:
                            corr_rows[start:end] = cr_c

                    if write_grad_in_fwd:
                        if need_dh and grad_h_flat is not None:
                            torch.mm(logits_c, w_compute, out=grad_h_flat[start:end])
                            if has_hscale:
                                grad_h_flat[start:end].mul_(hscale_val)
                        if need_dw and grad_w_accum is not None:
                            _accum_weight_grad(grad_w_accum, logits_c, h_c_cast, is_first_chunk=(start == 0))
                        if need_db and grad_b_accum is not None:
                            grad_b_accum.add_(logits_c.to(acc_dt).sum(dim=0))
            finally:
                if l2_target is not None:
                    ext.pin_l2_window_cuda(l2_target, False)
            del logits_buf

        valid_denom = ((y_flat != ignore_index) & (y_flat >= 0) & (y_flat < v_eff)).to(acc_dt).sum()
        inv_valid = valid_denom.clamp(min=1.0).reciprocal()
        token_acc = (
            (corr_rows.sum() * inv_valid)
            if corr_rows is not None
            else torch.zeros((), device=h_flat.device, dtype=acc_dt)
        )
        ctx.mark_non_differentiable(token_acc)

        if reduction == "none":
            ctx.is_scalar_reduction = False
            ctx.save_for_backward(h_flat, w_eff, b_eff, y_flat)
            ctx.orig_hidden_shape = orig_hidden_shape
            ctx.hidden_dtype = hidden.dtype
            ctx.weight_dtype = weight.dtype
            ctx.bias_dtype = bias.dtype if bias is not None else None
            ctx.full_vocab = full_vocab
            ctx.v_eff = v_eff
            ctx.eff_chunk = eff_chunk
            ctx.ignore_index = int(ignore_index)
            ctx.cap_val = cap_val if has_softcap else None
            ctx.hscale_val = hscale_val if has_hscale else None
            ctx.lscale_val = lscale_val if has_lscale else None
            return loss_rows.view(orig_label_shape), token_acc

        total_loss = loss_rows.sum()
        if reduction == "mean":
            inv_denom = inv_valid
            out_loss = total_loss * inv_denom
        else:
            inv_denom = torch.ones((), device=h_flat.device, dtype=acc_dt)
            out_loss = total_loss

        ctx.is_scalar_reduction = True
        ctx.save_for_backward(grad_h_flat, grad_w_accum, grad_b_accum, inv_denom)
        ctx.orig_hidden_shape = orig_hidden_shape
        ctx.hidden_dtype = hidden.dtype
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.full_vocab = full_vocab
        ctx.v_eff = v_eff
        return out_loss, token_acc

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor, _grad_acc: Any):
        if ctx.is_scalar_reduction:
            grad_h_flat, grad_w_accum, grad_b_accum, inv_denom = ctx.saved_tensors
            scale = grad_output.to(inv_denom.dtype) * inv_denom

            grad_hidden = None
            if grad_h_flat is not None:
                if grad_h_flat.dtype == ctx.hidden_dtype:
                    grad_hidden = grad_h_flat.mul_(scale.to(grad_h_flat.dtype)).view(ctx.orig_hidden_shape)
                else:
                    grad_hidden = (
                        (grad_h_flat.to(inv_denom.dtype) * scale).to(ctx.hidden_dtype).view(ctx.orig_hidden_shape)
                    )

            grad_weight = None
            if grad_w_accum is not None:
                gw_eff = (
                    grad_w_accum.mul_(scale.to(grad_w_accum.dtype))
                    if grad_w_accum.dtype == ctx.weight_dtype
                    else (grad_w_accum * scale).to(ctx.weight_dtype)
                )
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

            return (grad_hidden, grad_weight, None, grad_bias, None, None, None, None, None, None, None, None, None)

        h_flat, w_eff, b_eff, y_flat = ctx.saved_tensors
        need_dh = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        need_db = bool(ctx.bias_dtype is not None and ctx.needs_input_grad[3])
        gemm_dt = _select_gemm_dtype(h_flat, w_eff)
        acc_dt = _accum_dtype(gemm_dt)
        n_total, hidden_dim = h_flat.shape
        v_eff = ctx.v_eff
        w_compute = (w_eff if w_eff.dtype == gemm_dt else w_eff.to(gemm_dt)).contiguous()
        b_compute = None if b_eff is None else (b_eff if b_eff.dtype == gemm_dt else b_eff.to(gemm_dt)).contiguous()
        rs_flat = grad_output.reshape(-1).to(acc_dt).contiguous()

        grad_h_flat = torch.empty((n_total, hidden_dim), device=h_flat.device, dtype=gemm_dt) if need_dh else None
        grad_w_accum = torch.zeros((v_eff, hidden_dim), device=w_eff.device, dtype=acc_dt) if need_dw else None
        grad_b_accum = torch.zeros((v_eff,), device=w_eff.device, dtype=acc_dt) if need_db else None
        ext = get_core_ptx_ext() if (h_flat.is_cuda and gemm_dt in _CUDA_PTX_DTYPES) else None

        if n_total > 0:
            buf_rows = min(n_total, ctx.eff_chunk)
            logits_buf = _get_l2_logits_scratch(h_flat.device, gemm_dt, buf_rows, v_eff)
            l2_target_bwd: torch.Tensor | None = None
            if ext is not None:
                if logits_buf.numel() * logits_buf.element_size() <= _L2_PIN_LIMIT_BYTES:
                    l2_target_bwd = logits_buf
                elif h_flat.is_contiguous() and h_flat.numel() * h_flat.element_size() <= _L2_PIN_LIMIT_BYTES:
                    l2_target_bwd = h_flat
            if l2_target_bwd is not None:
                ext.pin_l2_window_cuda(l2_target_bwd, True)
            try:
                for start in range(0, n_total, ctx.eff_chunk):
                    end = min(start + ctx.eff_chunk, n_total)
                    h_c = h_flat[start:end]
                    h_c_cast = (h_c if h_c.dtype == gemm_dt else h_c.to(gemm_dt)).contiguous()
                    if ctx.hscale_val is not None:
                        h_c_cast = (h_c_cast.to(acc_dt) * ctx.hscale_val).to(gemm_dt)
                    y_c = y_flat[start:end].contiguous()
                    rs_c = rs_flat[start:end].contiguous()
                    logits_c = _linear_chunk_into(h_c_cast, w_compute, b_compute, logits_buf)
                    if ext is not None:
                        ext.rowwise_softcap_ce_inplace_cuda(
                            logits_c,
                            y_c,
                            torch.empty((end - start,), device=h_flat.device, dtype=acc_dt),
                            None,
                            rs_c,
                            ctx.ignore_index,
                            float(ctx.cap_val or 1.0),
                            ctx.cap_val is not None,
                            float(ctx.lscale_val or 1.0),
                            ctx.lscale_val is not None,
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
                            row_scales=rs_c,
                        )
                    if need_dh and grad_h_flat is not None:
                        torch.mm(logits_c, w_compute, out=grad_h_flat[start:end])
                        if ctx.hscale_val is not None:
                            grad_h_flat[start:end].mul_(ctx.hscale_val)
                    if need_dw and grad_w_accum is not None:
                        _accum_weight_grad(grad_w_accum, logits_c, h_c_cast, is_first_chunk=(start == 0))
                    if need_db and grad_b_accum is not None:
                        grad_b_accum.add_(logits_c.to(acc_dt).sum(dim=0))
            finally:
                if l2_target_bwd is not None:
                    ext.pin_l2_window_cuda(l2_target_bwd, False)
            del logits_buf

        grad_hidden = grad_h_flat.to(ctx.hidden_dtype).view(ctx.orig_hidden_shape) if grad_h_flat is not None else None
        grad_weight = None
        if need_dw and grad_w_accum is not None:
            gw_eff = grad_w_accum.to(ctx.weight_dtype)
            if v_eff < ctx.full_vocab:
                grad_weight = torch.zeros((ctx.full_vocab, hidden_dim), device=w_eff.device, dtype=ctx.weight_dtype)
                grad_weight[:v_eff] = gw_eff
            else:
                grad_weight = gw_eff
        grad_bias = None
        if need_db and grad_b_accum is not None and ctx.bias_dtype is not None:
            gb_eff = grad_b_accum.to(ctx.bias_dtype)
            if v_eff < ctx.full_vocab:
                grad_bias = torch.zeros((ctx.full_vocab,), device=w_eff.device, dtype=ctx.bias_dtype)
                grad_bias[:v_eff] = gb_eff
            else:
                grad_bias = gb_eff
        return (grad_hidden, grad_weight, None, grad_bias, None, None, None, None, None, None, None, None, None)


def causal_lm_ptx_softcap_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    lm_head_bias: torch.Tensor | None = None,
    shift_labels: torch.Tensor | None = None,
    num_items_in_batch: int | float | torch.Tensor | None = None,
    softcap: float | None = None,
    unpadded_vocab_size: int | None = None,
    hidden_scale: float | None = None,
    logit_scale: float | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    return_accuracy: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Drop-in causal-LM fused cuBLAS + PTX softcap CE loss with zero D2H syncs & real token accuracy."""
    if shift_labels is None:
        if labels is None:
            raise ValueError("Either labels or shift_labels must be provided.")
        hidden_states = hidden_states[..., :-1, :]
        shift_labels = labels[..., 1:]
    reduction = "sum" if num_items_in_batch is not None else "mean"
    h_l = _unwrap_activation(hidden_states)
    w_l = _unwrap_param(lm_head_weight)
    y_l = _unwrap_activation(shift_labels)
    b_l = _unwrap_param(lm_head_bias)
    assert h_l is not None and w_l is not None and y_l is not None

    loss, token_acc = _PTXCublasSoftcapCEFn.apply(
        h_l,
        w_l,
        y_l,
        b_l,
        softcap,
        unpadded_vocab_size,
        hidden_scale,
        logit_scale,
        int(ignore_index),
        reduction,
        int(chunk_rows),
        None,
        bool(return_accuracy),
    )
    if num_items_in_batch is not None:
        raw_denom = _unwrap_activation(num_items_in_batch) if isinstance(num_items_in_batch, torch.Tensor) else None
        denom = (
            raw_denom.to(device=loss.device, dtype=loss.dtype)
            if raw_denom is not None
            else torch.tensor(float(num_items_in_batch), device=loss.device, dtype=loss.dtype)
        )
        loss = loss / denom.clamp(min=1.0)
    if return_accuracy:
        return loss, token_acc
    return loss
