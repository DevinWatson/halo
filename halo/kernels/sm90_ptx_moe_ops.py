"""Pure raw Hopper (sm_90a) CUDA C++ + Inline PTX MoE & Mask Kernels.

Zero Triton, zero CUTLASS/CuTe, zero CUB, zero global atomics, 0 B spills, 100% deterministic:
  1. ``glu_strided_fwd_cuda`` / ``glu_strided_bwd_cuda``: 128-bit vectorized strided/packed GLU
     (SiLU, tanh-GeGLU, clamped SiLU, GPT-OSS, SiLU-then-clamp) operating directly in-place on
     ``[N, 2M]`` packed ``gate_up`` buffers with zero copies.
  2. ``moe_gather_permute_fwd_cuda``: 128-bit raw uint4 token gather-permute.
  3. ``moe_gather_reduce_cuda``: 128-bit atomic-free FP32 gather-reduce with SMEM index/weight cache.
  4. ``moe_weighted_unpermute_bwd_cuda``: 128-bit strided grad_out + warp-shuffle FP32 grad_weight.
  5. ``moe_route_hist_scan_cuda`` / ``moe_route_place_cuda``: 3-kernel deterministic counting sort
     producing bit-exact ``(sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, dest, ok)``.
  6. ``check_plain_causal_mask_cuda``: single-launch GPU verifier for plain/sliding causal bool masks.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)

_CUDA_PTX_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

_MOE_CPP_SRC = r"""
#include <torch/extension.h>
#include <vector>

void glu_strided_fwd_cuda(
    torch::Tensor gate,
    torch::Tensor up,
    torch::Tensor out,
    int64_t act_kind,
    bool clamp_activated,
    bool up_plus_one,
    double alpha,
    double limit
);

void glu_strided_bwd_cuda(
    torch::Tensor gate,
    torch::Tensor up,
    torch::Tensor dout,
    torch::Tensor dgate,
    torch::Tensor dup,
    int64_t act_kind,
    bool clamp_activated,
    bool up_plus_one,
    double alpha,
    double limit
);

torch::Tensor moe_gather_permute_fwd_cuda(
    torch::Tensor tokens,
    torch::Tensor token_idx
);

torch::Tensor moe_gather_reduce_cuda(
    torch::Tensor src,
    c10::optional<torch::Tensor> weight_opt,
    torch::Tensor inv_map
);

std::vector<torch::Tensor> moe_weighted_unpermute_bwd_cuda(
    torch::Tensor grad_out,
    c10::optional<torch::Tensor> expert_out_opt,
    torch::Tensor weight,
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
    torch::Tensor block_start,
    int64_t num_local_experts,
    int64_t n_valid,
    int64_t rows_per_block
);

torch::Tensor check_plain_causal_mask_cuda(
    torch::Tensor mask,
    int64_t window
);
"""

_MOE_CUDA_SRC = r"""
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

__device__ __forceinline__ float load_scalar_w_f32(const void* ptr, int64_t idx, int dtype_tag) {
    if (dtype_tag == 0) {
        return reinterpret_cast<const float*>(ptr)[idx];
    } else if (dtype_tag == 1) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    } else {
        return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
    }
}

inline int weight_dtype_tag(const torch::Tensor& t) {
    if (t.scalar_type() == torch::kFloat32) return 0;
    if (t.scalar_type() == torch::kBFloat16) return 1;
    return 2;
}

// ============================================================================
// 1. Strided / Packed 128-bit Vectorized GLU (SiLU, GeGLU, Clamped SwiGLU)
// ============================================================================

template <int ACT_KIND, bool CLAMP_ACTIVATED, bool UP_PLUS_ONE>
__device__ __forceinline__ float moe_glu_fwd_scalar(float g, float u, float alpha, float limit) {
    if constexpr (ACT_KIND == 0) {
        float s = ptx_fast_sigmoid_f32(g);
        return (g * s) * u;
    } else if constexpr (ACT_KIND == 1) {
        float k = PTX_SQRT_2_OVER_PI * (g + PTX_GELU_K * g * g * g);
        float t = ptx_fast_tanh_f32(k);
        return (0.5f * g * (1.0f + t)) * u;
    } else {
        float up_g = fminf(fmaxf(u, -limit), limit);
        if constexpr (UP_PLUS_ONE) {
            up_g += 1.0f;
        }
        float gate_a = CLAMP_ACTIVATED ? g : fminf(g, limit);
        float s = ptx_fast_sigmoid_f32(gate_a * alpha);
        float glu = gate_a * s;
        float act = CLAMP_ACTIVATED ? fminf(glu, limit) : glu;
        return act * up_g;
    }
}

template <int ACT_KIND, bool CLAMP_ACTIVATED, bool UP_PLUS_ONE>
__device__ __forceinline__ void moe_glu_bwd_scalar(
    float dout, float g, float u, float alpha, float limit, float& dg, float& du
) {
    if constexpr (ACT_KIND == 0) {
        float s = ptx_fast_sigmoid_f32(g);
        float act = g * s;
        dg = dout * u * (s * (1.0f + g * (1.0f - s)));
        du = dout * act;
    } else if constexpr (ACT_KIND == 1) {
        float g2 = g * g;
        float k = PTX_SQRT_2_OVER_PI * fmaf(PTX_GELU_K * g2, g, g);
        float t = ptx_fast_tanh_f32(k);
        float half_1pt = 0.5f * (1.0f + t);
        float act = g * half_1pt;
        float dk = PTX_SQRT_2_OVER_PI * fmaf(3.0f * PTX_GELU_K, g2, 1.0f);
        float dact = fmaf(0.5f * g * fmaf(-t, t, 1.0f), dk, half_1pt);
        dg = dout * u * dact;
        du = dout * act;
    } else {
        float up_g = fminf(fmaxf(u, -limit), limit);
        if constexpr (UP_PLUS_ONE) {
            up_g += 1.0f;
        }
        float gate_a = CLAMP_ACTIVATED ? g : fminf(g, limit);
        float s = ptx_fast_sigmoid_f32(gate_a * alpha);
        float glu = gate_a * s;
        float act = CLAMP_ACTIVATED ? fminf(glu, limit) : glu;
        float dglu = s + gate_a * alpha * s * (1.0f - s);
        float up_in = (u >= -limit && u <= limit) ? 1.0f : 0.0f;
        float gate_in = CLAMP_ACTIVATED ? ((glu <= limit) ? 1.0f : 0.0f) : ((g <= limit) ? 1.0f : 0.0f);
        dg = dout * up_g * dglu * gate_in;
        du = dout * act * up_in;
    }
}

template <typename T, int ACT_KIND, bool CLAMP_ACTIVATED, bool UP_PLUS_ONE>
__global__ __launch_bounds__(256, 4)
void glu_strided_fwd_ptx_kernel(
    const T* __restrict__ Gate,
    const T* __restrict__ Up,
    T* __restrict__ Out,
    int64_t n_rows,
    int64_t width,
    int64_t stride_gate,
    int64_t stride_up,
    int64_t stride_out,
    float alpha,
    float limit,
    bool is_vec128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int tid = threadIdx.x;
    const int64_t n_vec = is_vec128 ? (width / VEC) : 0;
    const int64_t tail_start = n_vec * VEC;

    for (int64_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
        const T* g_row = Gate + row * stride_gate;
        const T* u_row = Up + row * stride_up;
        T* o_row = Out + row * stride_out;

        for (int64_t v = tid; v < n_vec; v += blockDim.x) {
            float gv[VEC], uv[VEC], ov[VEC];
            PtxVecTraits<T>::load128(g_row + v * VEC, gv);
            PtxVecTraits<T>::load128(u_row + v * VEC, uv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                ov[i] = moe_glu_fwd_scalar<ACT_KIND, CLAMP_ACTIVATED, UP_PLUS_ONE>(gv[i], uv[i], alpha, limit);
            }
            PtxVecTraits<T>::store128(o_row + v * VEC, ov);
        }
        for (int64_t c = tail_start + tid; c < width; c += blockDim.x) {
            float gv = PtxVecTraits<T>::to_f32(g_row[c]);
            float uv = PtxVecTraits<T>::to_f32(u_row[c]);
            o_row[c] = PtxVecTraits<T>::from_f32(
                moe_glu_fwd_scalar<ACT_KIND, CLAMP_ACTIVATED, UP_PLUS_ONE>(gv, uv, alpha, limit)
            );
        }
    }
}

template <typename T, int ACT_KIND, bool CLAMP_ACTIVATED, bool UP_PLUS_ONE>
__global__ __launch_bounds__(256, 4)
void glu_strided_bwd_ptx_kernel(
    const T* __restrict__ Gate,
    const T* __restrict__ Up,
    const T* __restrict__ dOut,
    T* __restrict__ dGate,
    T* __restrict__ dUp,
    int64_t n_rows,
    int64_t width,
    int64_t stride_gate,
    int64_t stride_up,
    int64_t stride_dout,
    int64_t stride_dgate,
    int64_t stride_dup,
    float alpha,
    float limit,
    bool is_vec128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int tid = threadIdx.x;
    const int64_t n_vec = is_vec128 ? (width / VEC) : 0;
    const int64_t tail_start = n_vec * VEC;

    for (int64_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
        const T* g_row = Gate + row * stride_gate;
        const T* u_row = Up + row * stride_up;
        const T* do_row = dOut + row * stride_dout;
        T* dg_row = dGate + row * stride_dgate;
        T* du_row = dUp + row * stride_dup;

        for (int64_t v = tid; v < n_vec; v += blockDim.x) {
            float gv[VEC], uv[VEC], dov[VEC], dgv[VEC], duv[VEC];
            PtxVecTraits<T>::load128(g_row + v * VEC, gv);
            PtxVecTraits<T>::load128(u_row + v * VEC, uv);
            PtxVecTraits<T>::load128(do_row + v * VEC, dov);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                moe_glu_bwd_scalar<ACT_KIND, CLAMP_ACTIVATED, UP_PLUS_ONE>(
                    dov[i], gv[i], uv[i], alpha, limit, dgv[i], duv[i]
                );
            }
            PtxVecTraits<T>::store128(dg_row + v * VEC, dgv);
            PtxVecTraits<T>::store128(du_row + v * VEC, duv);
        }
        for (int64_t c = tail_start + tid; c < width; c += blockDim.x) {
            float gv = PtxVecTraits<T>::to_f32(g_row[c]);
            float uv = PtxVecTraits<T>::to_f32(u_row[c]);
            float dov = PtxVecTraits<T>::to_f32(do_row[c]);
            float dg, du;
            moe_glu_bwd_scalar<ACT_KIND, CLAMP_ACTIVATED, UP_PLUS_ONE>(dov, gv, uv, alpha, limit, dg, du);
            dg_row[c] = PtxVecTraits<T>::from_f32(dg);
            du_row[c] = PtxVecTraits<T>::from_f32(du);
        }
    }
}

// ============================================================================
// 2. 128-bit Raw Gather Permute Forward (MoEGatherPermute.forward)
// ============================================================================

__global__ __launch_bounds__(256, 4)
void moe_gather_permute_fwd_ptx_kernel(
    const uint8_t* __restrict__ Tokens,
    const int64_t* __restrict__ TokenIdx,
    uint8_t* __restrict__ Out,
    int64_t n_sorted,
    int64_t row_bytes,
    bool is_vec128
) {
    const int tid = threadIdx.x;
    const int64_t n_vec = is_vec128 ? (row_bytes >> 4) : 0;
    const int64_t tail_start = n_vec << 4;

    for (int64_t row = blockIdx.x; row < n_sorted; row += gridDim.x) {
        const int64_t src_row = TokenIdx[row];
        const uint8_t* src_p = Tokens + src_row * row_bytes;
        uint8_t* dst_p = Out + row * row_bytes;
        for (int64_t v = tid; v < n_vec; v += blockDim.x) {
            uint4 val = ptx_ldg128(src_p + (v << 4));
            ptx_stg128(dst_p + (v << 4), val);
        }
        for (int64_t b = tail_start + tid; b < row_bytes; b += blockDim.x) {
            dst_p[b] = src_p[b];
        }
    }
}

// ============================================================================
// 3. Zero-Atomic 128-bit Gather-Reduce (MoEWeightedUnpermute.fwd & Permute.bwd)
// ============================================================================

template <typename T, bool HAS_WEIGHT>
__global__ __launch_bounds__(256, 4)
void moe_gather_reduce_ptx_kernel(
    const T* __restrict__ Src,
    const void* __restrict__ Weight,
    int w_dtype_tag,
    const int64_t* __restrict__ InvMap,
    T* __restrict__ Out,
    int64_t n_out,
    int64_t n_src,
    int64_t hidden,
    int64_t top_k,
    bool is_vec128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    constexpr int K_TILE = 64;
    __shared__ int64_t s_src[K_TILE];
    __shared__ float s_w[K_TILE];

    const int tid = threadIdx.x;
    const int64_t n_vec = is_vec128 ? (hidden / VEC) : 0;
    const int64_t tail_start = n_vec * VEC;

    for (int64_t row = blockIdx.x; row < n_out; row += gridDim.x) {
        T* out_row = Out + row * hidden;
        const int64_t* map_row = InvMap + row * top_k;

        if (top_k <= K_TILE) {
            if (tid < top_k) {
                int64_t sr = map_row[tid];
                s_src[tid] = sr;
                s_w[tid] = (HAS_WEIGHT && sr >= 0 && sr < n_src)
                    ? load_scalar_w_f32(Weight, sr, w_dtype_tag)
                    : 1.0f;
            }
            __syncthreads();

            for (int64_t v = tid; v < n_vec; v += blockDim.x) {
                float acc[VEC];
                #pragma unroll
                for (int i = 0; i < VEC; ++i) acc[i] = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    int64_t sr = s_src[k];
                    if (sr >= 0 && sr < n_src) {
                        float vals[VEC];
                        PtxVecTraits<T>::load128(Src + sr * hidden + v * VEC, vals);
                        if constexpr (HAS_WEIGHT) {
                            float wk = s_w[k];
                            #pragma unroll
                            for (int i = 0; i < VEC; ++i) acc[i] = fmaf(vals[i], wk, acc[i]);
                        } else {
                            #pragma unroll
                            for (int i = 0; i < VEC; ++i) acc[i] += vals[i];
                        }
                    }
                }
                PtxVecTraits<T>::store128(out_row + v * VEC, acc);
            }
            for (int64_t c = tail_start + tid; c < hidden; c += blockDim.x) {
                float acc = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    int64_t sr = s_src[k];
                    if (sr >= 0 && sr < n_src) {
                        float val = PtxVecTraits<T>::to_f32(Src[sr * hidden + c]);
                        acc = HAS_WEIGHT ? fmaf(val, s_w[k], acc) : (acc + val);
                    }
                }
                out_row[c] = PtxVecTraits<T>::from_f32(acc);
            }
            __syncthreads();
        } else {
            // Arbitrary large top_k path: direct streaming
            for (int64_t v = tid; v < n_vec; v += blockDim.x) {
                float acc[VEC];
                #pragma unroll
                for (int i = 0; i < VEC; ++i) acc[i] = 0.0f;
                for (int64_t k = 0; k < top_k; ++k) {
                    int64_t sr = map_row[k];
                    if (sr >= 0 && sr < n_src) {
                        float vals[VEC];
                        PtxVecTraits<T>::load128(Src + sr * hidden + v * VEC, vals);
                        if constexpr (HAS_WEIGHT) {
                            float wk = load_scalar_w_f32(Weight, sr, w_dtype_tag);
                            #pragma unroll
                            for (int i = 0; i < VEC; ++i) acc[i] = fmaf(vals[i], wk, acc[i]);
                        } else {
                            #pragma unroll
                            for (int i = 0; i < VEC; ++i) acc[i] += vals[i];
                        }
                    }
                }
                PtxVecTraits<T>::store128(out_row + v * VEC, acc);
            }
            for (int64_t c = tail_start + tid; c < hidden; c += blockDim.x) {
                float acc = 0.0f;
                for (int64_t k = 0; k < top_k; ++k) {
                    int64_t sr = map_row[k];
                    if (sr >= 0 && sr < n_src) {
                        float val = PtxVecTraits<T>::to_f32(Src[sr * hidden + c]);
                        if constexpr (HAS_WEIGHT) {
                            float wk = load_scalar_w_f32(Weight, sr, w_dtype_tag);
                            acc = fmaf(val, wk, acc);
                        } else {
                            acc += val;
                        }
                    }
                }
                out_row[c] = PtxVecTraits<T>::from_f32(acc);
            }
        }
    }
}

// ============================================================================
// 4. 128-bit Weighted Unpermute Backward (MoEWeightedUnpermute.backward)
// ============================================================================

template <typename T, bool NEED_WGRAD>
__global__ __launch_bounds__(256, 4)
void moe_weighted_unpermute_bwd_ptx_kernel(
    const T* __restrict__ GradOut,
    const T* __restrict__ ExpertOut,
    const void* __restrict__ Weight,
    int w_dtype_tag,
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
    const int64_t n_vec = is_vec128 ? (hidden / VEC) : 0;
    const int64_t tail_start = n_vec * VEC;

    for (int64_t row = blockIdx.x; row < n_sorted; row += gridDim.x) {
        const int64_t tok = TokenIdx[row];
        const float w = load_scalar_w_f32(Weight, row, w_dtype_tag);
        const T* go_row = GradOut + tok * grad_out_stride;
        const T* y_row = NEED_WGRAD ? (ExpertOut + row * hidden) : nullptr;
        T* ge_row = GradExpert + row * hidden;

        float dot = 0.0f;
        for (int64_t v = tid; v < n_vec; v += blockDim.x) {
            float gv[VEC], gev[VEC];
            PtxVecTraits<T>::load128(go_row + v * VEC, gv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                gev[i] = gv[i] * w;
            }
            PtxVecTraits<T>::store128(ge_row + v * VEC, gev);
            if constexpr (NEED_WGRAD) {
                float yv[VEC];
                PtxVecTraits<T>::load128(y_row + v * VEC, yv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    dot = fmaf(gv[i], yv[i], dot);
                }
            }
        }
        for (int64_t c = tail_start + tid; c < hidden; c += blockDim.x) {
            float g = PtxVecTraits<T>::to_f32(go_row[c]);
            ge_row[c] = PtxVecTraits<T>::from_f32(g * w);
            if constexpr (NEED_WGRAD) {
                float y = PtxVecTraits<T>::to_f32(y_row[c]);
                dot = fmaf(g, y, dot);
            }
        }
        if constexpr (NEED_WGRAD) {
            float total_dot = block_reduce_sum_f32<NUM_WARPS>(dot, smem_warp);
            if (tid == 0) {
                GradWeight[row] = total_dot;
            }
        }
    }
}

// ============================================================================
// 5. Pure Raw CUDA+PTX Deterministic 3-Stage Counting Sort (moe_route_sort.py)
// ============================================================================

__global__ __launch_bounds__(256, 4)
void route_hist_ptx_kernel(
    const int64_t* __restrict__ Experts,
    int32_t* __restrict__ Hist,
    int64_t n_rows,
    int64_t top_k,
    int64_t n_local,
    int64_t rows_per_block
) {
    extern __shared__ int32_t s_hist[];
    const int tid = threadIdx.x;
    for (int e = tid; e < n_local; e += blockDim.x) {
        s_hist[e] = 0;
    }
    __syncthreads();

    const int64_t row0 = static_cast<int64_t>(blockIdx.x) * rows_per_block;
    const int64_t rows_here = (row0 < n_rows) ? min(rows_per_block, n_rows - row0) : 0;
    const int64_t active_slots = rows_here * top_k;
    const int64_t slot_base = row0 * top_k;

    for (int64_t s = tid; s < active_slots; s += blockDim.x) {
        int64_t e = Experts[slot_base + s];
        if (e >= 0 && e < n_local) {
            atomicAdd(&s_hist[static_cast<int>(e)], 1);
        }
    }
    __syncthreads();

    int32_t* out_row = Hist + static_cast<int64_t>(blockIdx.x) * n_local;
    for (int e = tid; e < n_local; e += blockDim.x) {
        out_row[e] = s_hist[e];
    }
}

__global__ __launch_bounds__(256, 2)
void route_scan_ptx_kernel(
    const int32_t* __restrict__ Hist,
    int32_t* __restrict__ Offs,
    int32_t* __restrict__ BlockStart,
    int32_t* __restrict__ Ok,
    int64_t n_blocks,
    int64_t n_local,
    int64_t n_valid
) {
    extern __shared__ int32_t smem[];
    int32_t* s_tot = smem;
    int32_t* s_run = smem + n_local;
    const int tid = threadIdx.x;

    for (int e = tid; e < n_local; e += blockDim.x) {
        int32_t tot = 0;
        for (int64_t b = 0; b < n_blocks; ++b) {
            tot += Hist[b * n_local + e];
        }
        s_tot[e] = tot;
    }
    __syncthreads();

    if (tid == 0) {
        int32_t acc = 0;
        for (int e = 0; e < n_local; ++e) {
            s_run[e] = acc;
            acc += s_tot[e];
            Offs[e] = acc;
        }
        Ok[0] = (static_cast<int64_t>(acc) == n_valid) ? 1 : 0;
    }
    __syncthreads();

    for (int e = tid; e < n_local; e += blockDim.x) {
        int32_t cur = s_run[e];
        for (int64_t b = 0; b < n_blocks; ++b) {
            int32_t h = Hist[b * n_local + e];
            BlockStart[b * n_local + e] = cur;
            cur += h;
        }
    }
}

template <typename W>
__global__ __launch_bounds__(256, 4)
void route_place_ptx_kernel(
    const int64_t* __restrict__ Experts,
    const W* __restrict__ Weights,
    const int32_t* __restrict__ BlockStart,
    int32_t* __restrict__ Dest,
    int64_t* __restrict__ SortedTokenIdx,
    W* __restrict__ SortedWeights,
    int64_t* __restrict__ SortedExpertIds,
    int64_t* __restrict__ InvMap,
    int64_t n_rows,
    int64_t top_k,
    int64_t n_local,
    int64_t n_valid,
    int64_t rows_per_block
) {
    extern __shared__ int32_t smem[];
    const int64_t max_slots = rows_per_block * top_k;
    int32_t* s_cur = smem;
    int32_t* s_exp = s_cur + n_local;
    int32_t* s_dest = s_exp + max_slots;

    const int tid = threadIdx.x;
    const int64_t row0 = static_cast<int64_t>(blockIdx.x) * rows_per_block;
    const int64_t rows_here = (row0 < n_rows) ? min(rows_per_block, n_rows - row0) : 0;
    const int64_t active_slots = rows_here * top_k;
    const int64_t slot_base = row0 * top_k;

    const int32_t* bs_row = BlockStart + static_cast<int64_t>(blockIdx.x) * n_local;
    for (int e = tid; e < n_local; e += blockDim.x) {
        s_cur[e] = bs_row[e];
    }
    for (int64_t s = tid; s < active_slots; s += blockDim.x) {
        int64_t raw = Experts[slot_base + s];
        s_exp[s] = (raw >= 0 && raw < n_local) ? static_cast<int32_t>(raw) : -1;
        s_dest[s] = static_cast<int32_t>(n_valid);
    }
    __syncthreads();

    // Deterministic exact slot-order rank assignment: 1 thread per expert scans s=0..active_slots-1
    for (int e = tid; e < n_local; e += blockDim.x) {
        int32_t cur = s_cur[e];
        for (int64_t s = 0; s < active_slots; ++s) {
            if (s_exp[s] == e) {
                s_dest[s] = cur++;
            }
        }
    }
    __syncthreads();

    // Scatter sorted outputs + dest (zero integer division: iterate per-row + top_k, then sort row inv_map)
    for (int64_t rl = tid; rl < rows_here; rl += blockDim.x) {
        const int64_t r = row0 + rl;
        const int64_t r_slot0 = rl * top_k;
        const int64_t g_slot0 = r * top_k;
        int32_t* row_d = s_dest + r_slot0;
        for (int64_t k = 0; k < top_k; ++k) {
            const int64_t gslot = g_slot0 + k;
            const int32_t d = row_d[k];
            const int32_t ev = s_exp[r_slot0 + k];
            Dest[gslot] = d;
            if (ev >= 0 && d >= 0 && static_cast<int64_t>(d) < n_valid) {
                SortedTokenIdx[d] = r;
                SortedWeights[d] = Weights[gslot];
                SortedExpertIds[d] = static_cast<int64_t>(ev);
            }
        }
        // Sort this row's top_k destinations ascending in-place in s_dest and write inv_map
        for (int64_t i = 1; i < top_k; ++i) {
            int32_t key = row_d[i];
            int64_t j = i - 1;
            while (j >= 0 && row_d[j] > key) {
                row_d[j + 1] = row_d[j];
                --j;
            }
            row_d[j + 1] = key;
        }
        int64_t* inv_row = InvMap + g_slot0;
        for (int64_t k = 0; k < top_k; ++k) {
            inv_row[k] = static_cast<int64_t>(row_d[k]);
        }
    }
}

// ============================================================================
// 6. Single-Launch 2D 128-bit GPU Verifier for Plain / Sliding Causal Bool Mask
//    Zero int64 division/modulo: 2D grid (S, B), 16 bools/thread per uint4 load!
// ============================================================================

__global__ __launch_bounds__(256, 4)
void check_plain_causal_mask_ptx_kernel(
    const uint8_t* __restrict__ Mask,
    int32_t* __restrict__ Ok,
    int64_t S,
    int64_t window
) {
    const int64_t q = static_cast<int64_t>(blockIdx.x);
    const int64_t b = static_cast<int64_t>(blockIdx.y);
    const uint8_t* row_ptr = Mask + (b * S + q) * S;
    const int64_t lo = (window > 0 && q >= window) ? (q - window + 1) : 0;
    const int64_t hi = q; // inclusive

    const bool vec_ok = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
    const int64_t n_vec16 = vec_ok ? (S >> 4) : 0;
    const int64_t tail_start = n_vec16 << 4;

    for (int64_t v = threadIdx.x; v < n_vec16; v += blockDim.x) {
        const int64_t k0 = v << 4;
        const int64_t k15 = k0 + 15;
        uint4 raw = ptx_ldg128_cs(row_ptr + k0);
        if (k15 < lo || k0 > hi) {
            // Entire 16-byte chunk must be all-zero
            if ((raw.x | raw.y | raw.z | raw.w) != 0u) {
                Ok[0] = 0;
                return;
            }
        } else if (k0 >= lo && k15 <= hi) {
            // Entire 16-byte chunk must be all-one (0x01010101)
            constexpr uint32_t ALL_TRUE = 0x01010101u;
            if (((raw.x ^ ALL_TRUE) | (raw.y ^ ALL_TRUE) | (raw.z ^ ALL_TRUE) | (raw.w ^ ALL_TRUE)) != 0u) {
                Ok[0] = 0;
                return;
            }
        } else {
            // Boundary chunk (at most 2 per row): exact byte check
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int64_t k = k0 + i;
                const uint8_t exp_b = (k >= lo && k <= hi) ? 1u : 0u;
                if (row_ptr[k] != exp_b) {
                    Ok[0] = 0;
                    return;
                }
            }
        }
    }
    for (int64_t k = tail_start + threadIdx.x; k < S; k += blockDim.x) {
        const uint8_t exp_b = (k >= lo && k <= hi) ? 1u : 0u;
        if (row_ptr[k] != exp_b) {
            Ok[0] = 0;
            return;
        }
    }
}

// ============================================================================
// Typed Launch Helpers
// ============================================================================

template <typename T>
void launch_glu_strided_fwd_typed(
    torch::Tensor gate,
    torch::Tensor up,
    torch::Tensor out,
    int64_t act_kind,
    bool clamp_activated,
    bool up_plus_one,
    float alpha,
    float limit
) {
    const int64_t n_rows = gate.size(0);
    const int64_t width = gate.size(1);
    if (n_rows == 0 || width == 0) return;

    const T* g_ptr = typed_cptr<T>(gate);
    const T* u_ptr = typed_cptr<T>(up);
    T* o_ptr = typed_ptr<T>(out);
    const int64_t sg = gate.stride(0);
    const int64_t su = up.stride(0);
    const int64_t so = out.stride(0);

    const bool is_vec128 =
        ((reinterpret_cast<uintptr_t>(g_ptr) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(u_ptr) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(o_ptr) & 15u) == 0u) &&
        (((sg * static_cast<int64_t>(sizeof(T))) & 15) == 0) &&
        (((su * static_cast<int64_t>(sizeof(T))) & 15) == 0) &&
        (((so * static_cast<int64_t>(sizeof(T))) & 15) == 0);

    const int64_t grid = std::min<int64_t>(n_rows, HOPPER_NUM_SMS * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(gate.device().index());

    if (act_kind == 0) {
        glu_strided_fwd_ptx_kernel<T, 0, false, false><<<grid, 256, 0, stream>>>(
            g_ptr, u_ptr, o_ptr, n_rows, width, sg, su, so, alpha, limit, is_vec128);
    } else if (act_kind == 1) {
        glu_strided_fwd_ptx_kernel<T, 1, false, false><<<grid, 256, 0, stream>>>(
            g_ptr, u_ptr, o_ptr, n_rows, width, sg, su, so, alpha, limit, is_vec128);
    } else if (up_plus_one) {
        glu_strided_fwd_ptx_kernel<T, 2, false, true><<<grid, 256, 0, stream>>>(
            g_ptr, u_ptr, o_ptr, n_rows, width, sg, su, so, alpha, limit, is_vec128);
    } else if (clamp_activated) {
        glu_strided_fwd_ptx_kernel<T, 2, true, false><<<grid, 256, 0, stream>>>(
            g_ptr, u_ptr, o_ptr, n_rows, width, sg, su, so, alpha, limit, is_vec128);
    } else {
        glu_strided_fwd_ptx_kernel<T, 2, false, false><<<grid, 256, 0, stream>>>(
            g_ptr, u_ptr, o_ptr, n_rows, width, sg, su, so, alpha, limit, is_vec128);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T>
void launch_glu_strided_bwd_typed(
    torch::Tensor gate,
    torch::Tensor up,
    torch::Tensor dout,
    torch::Tensor dgate,
    torch::Tensor dup,
    int64_t act_kind,
    bool clamp_activated,
    bool up_plus_one,
    float alpha,
    float limit
) {
    const int64_t n_rows = gate.size(0);
    const int64_t width = gate.size(1);
    if (n_rows == 0 || width == 0) return;

    const T* g_ptr = typed_cptr<T>(gate);
    const T* u_ptr = typed_cptr<T>(up);
    const T* do_ptr = typed_cptr<T>(dout);
    T* dg_ptr = typed_ptr<T>(dgate);
    T* du_ptr = typed_ptr<T>(dup);
    const int64_t sg = gate.stride(0);
    const int64_t su = up.stride(0);
    const int64_t sdo = dout.stride(0);
    const int64_t sdg = dgate.stride(0);
    const int64_t sdu = dup.stride(0);

    const bool is_vec128 =
        ((reinterpret_cast<uintptr_t>(g_ptr) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(u_ptr) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(do_ptr) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dg_ptr) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(du_ptr) & 15u) == 0u) &&
        (((sg * static_cast<int64_t>(sizeof(T))) & 15) == 0) &&
        (((su * static_cast<int64_t>(sizeof(T))) & 15) == 0) &&
        (((sdo * static_cast<int64_t>(sizeof(T))) & 15) == 0) &&
        (((sdg * static_cast<int64_t>(sizeof(T))) & 15) == 0) &&
        (((sdu * static_cast<int64_t>(sizeof(T))) & 15) == 0);

    const int64_t grid = std::min<int64_t>(n_rows, HOPPER_NUM_SMS * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(gate.device().index());

    if (act_kind == 0) {
        glu_strided_bwd_ptx_kernel<T, 0, false, false><<<grid, 256, 0, stream>>>(
            g_ptr, u_ptr, do_ptr, dg_ptr, du_ptr, n_rows, width, sg, su, sdo, sdg, sdu, alpha, limit, is_vec128);
    } else if (act_kind == 1) {
        glu_strided_bwd_ptx_kernel<T, 1, false, false><<<grid, 256, 0, stream>>>(
            g_ptr, u_ptr, do_ptr, dg_ptr, du_ptr, n_rows, width, sg, su, sdo, sdg, sdu, alpha, limit, is_vec128);
    } else if (up_plus_one) {
        glu_strided_bwd_ptx_kernel<T, 2, false, true><<<grid, 256, 0, stream>>>(
            g_ptr, u_ptr, do_ptr, dg_ptr, du_ptr, n_rows, width, sg, su, sdo, sdg, sdu, alpha, limit, is_vec128);
    } else if (clamp_activated) {
        glu_strided_bwd_ptx_kernel<T, 2, true, false><<<grid, 256, 0, stream>>>(
            g_ptr, u_ptr, do_ptr, dg_ptr, du_ptr, n_rows, width, sg, su, sdo, sdg, sdu, alpha, limit, is_vec128);
    } else {
        glu_strided_bwd_ptx_kernel<T, 2, false, false><<<grid, 256, 0, stream>>>(
            g_ptr, u_ptr, do_ptr, dg_ptr, du_ptr, n_rows, width, sg, su, sdo, sdg, sdu, alpha, limit, is_vec128);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T>
torch::Tensor launch_gather_reduce_typed(
    torch::Tensor src,
    c10::optional<torch::Tensor> weight_opt,
    torch::Tensor inv_map
) {
    const int64_t n_out = inv_map.size(0);
    const int64_t top_k = inv_map.size(1);
    const int64_t n_src = src.size(0);
    const int64_t hidden = src.size(1);
    auto out = torch::empty({n_out, hidden}, src.options());
    if (n_out == 0 || hidden == 0) return out;

    const T* src_ptr = typed_cptr<T>(src);
    T* out_ptr = typed_ptr<T>(out);
    const bool has_w = weight_opt.has_value() && weight_opt.value().defined();
    const void* w_ptr = has_w ? weight_opt.value().data_ptr() : nullptr;
    const int w_tag = has_w ? weight_dtype_tag(weight_opt.value()) : 0;

    const bool is_vec128 =
        ((reinterpret_cast<uintptr_t>(src_ptr) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u) &&
        (((hidden * static_cast<int64_t>(sizeof(T))) & 15) == 0);

    const int64_t grid = std::min<int64_t>(n_out, HOPPER_NUM_SMS * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(src.device().index());
    if (has_w) {
        moe_gather_reduce_ptx_kernel<T, true><<<grid, 256, 0, stream>>>(
            src_ptr, w_ptr, w_tag, inv_map.data_ptr<int64_t>(), out_ptr, n_out, n_src, hidden, top_k, is_vec128);
    } else {
        moe_gather_reduce_ptx_kernel<T, false><<<grid, 256, 0, stream>>>(
            src_ptr, nullptr, 0, inv_map.data_ptr<int64_t>(), out_ptr, n_out, n_src, hidden, top_k, is_vec128);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

template <typename T>
std::vector<torch::Tensor> launch_weighted_unpermute_bwd_typed(
    torch::Tensor grad_out,
    c10::optional<torch::Tensor> expert_out_opt,
    torch::Tensor weight,
    torch::Tensor token_idx,
    bool need_weight_grad
) {
    const int64_t n_sorted = token_idx.size(0);
    const int64_t hidden = grad_out.size(1);
    auto grad_expert = torch::empty({n_sorted, hidden}, grad_out.options());
    auto grad_weight = torch::empty({need_weight_grad ? n_sorted : 0}, grad_out.options().dtype(torch::kFloat32));
    if (n_sorted == 0 || hidden == 0) return {grad_expert, grad_weight};

    const T* go_ptr = typed_cptr<T>(grad_out);
    const T* y_ptr = need_weight_grad ? typed_cptr<T>(expert_out_opt.value()) : nullptr;
    T* ge_ptr = typed_ptr<T>(grad_expert);
    float* gw_ptr = need_weight_grad ? grad_weight.data_ptr<float>() : nullptr;
    const int64_t go_stride = grad_out.stride(0);

    const bool is_vec128 =
        ((reinterpret_cast<uintptr_t>(go_ptr) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(ge_ptr) & 15u) == 0u) &&
        (!need_weight_grad || ((reinterpret_cast<uintptr_t>(y_ptr) & 15u) == 0u)) &&
        (((go_stride * static_cast<int64_t>(sizeof(T))) & 15) == 0) &&
        (((hidden * static_cast<int64_t>(sizeof(T))) & 15) == 0);

    const int64_t grid = std::min<int64_t>(n_sorted, HOPPER_NUM_SMS * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(grad_out.device().index());
    const int w_tag = weight_dtype_tag(weight);
    if (need_weight_grad) {
        moe_weighted_unpermute_bwd_ptx_kernel<T, true><<<grid, 256, 0, stream>>>(
            go_ptr, y_ptr, weight.data_ptr(), w_tag, token_idx.data_ptr<int64_t>(),
            ge_ptr, gw_ptr, n_sorted, hidden, go_stride, is_vec128);
    } else {
        moe_weighted_unpermute_bwd_ptx_kernel<T, false><<<grid, 256, 0, stream>>>(
            go_ptr, nullptr, weight.data_ptr(), w_tag, token_idx.data_ptr<int64_t>(),
            ge_ptr, nullptr, n_sorted, hidden, go_stride, is_vec128);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {grad_expert, grad_weight};
}

} // namespace

// ============================================================================
// Exported PyTorch C++ Entrypoints
// ============================================================================

void glu_strided_fwd_cuda(
    torch::Tensor gate,
    torch::Tensor up,
    torch::Tensor out,
    int64_t act_kind,
    bool clamp_activated,
    bool up_plus_one,
    double alpha,
    double limit
) {
    c10::cuda::CUDAGuard guard(gate.device());
    if (gate.scalar_type() == torch::kBFloat16) {
        launch_glu_strided_fwd_typed<__nv_bfloat16>(
            gate, up, out, act_kind, clamp_activated, up_plus_one, float(alpha), float(limit));
    } else if (gate.scalar_type() == torch::kHalf) {
        launch_glu_strided_fwd_typed<__half>(
            gate, up, out, act_kind, clamp_activated, up_plus_one, float(alpha), float(limit));
    } else {
        launch_glu_strided_fwd_typed<float>(
            gate, up, out, act_kind, clamp_activated, up_plus_one, float(alpha), float(limit));
    }
}

void glu_strided_bwd_cuda(
    torch::Tensor gate,
    torch::Tensor up,
    torch::Tensor dout,
    torch::Tensor dgate,
    torch::Tensor dup,
    int64_t act_kind,
    bool clamp_activated,
    bool up_plus_one,
    double alpha,
    double limit
) {
    c10::cuda::CUDAGuard guard(gate.device());
    if (gate.scalar_type() == torch::kBFloat16) {
        launch_glu_strided_bwd_typed<__nv_bfloat16>(
            gate, up, dout, dgate, dup, act_kind, clamp_activated, up_plus_one, float(alpha), float(limit));
    } else if (gate.scalar_type() == torch::kHalf) {
        launch_glu_strided_bwd_typed<__half>(
            gate, up, dout, dgate, dup, act_kind, clamp_activated, up_plus_one, float(alpha), float(limit));
    } else {
        launch_glu_strided_bwd_typed<float>(
            gate, up, dout, dgate, dup, act_kind, clamp_activated, up_plus_one, float(alpha), float(limit));
    }
}

torch::Tensor moe_gather_permute_fwd_cuda(
    torch::Tensor tokens,
    torch::Tensor token_idx
) {
    c10::cuda::CUDAGuard guard(tokens.device());
    const int64_t n_sorted = token_idx.size(0);
    const int64_t hidden = tokens.size(1);
    auto out = torch::empty({n_sorted, hidden}, tokens.options());
    if (n_sorted == 0 || hidden == 0) return out;

    const int64_t row_bytes = hidden * tokens.element_size();
    const uint8_t* src_p = reinterpret_cast<const uint8_t*>(tokens.data_ptr());
    uint8_t* dst_p = reinterpret_cast<uint8_t*>(out.data_ptr());
    const bool is_vec128 =
        ((reinterpret_cast<uintptr_t>(src_p) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_p) & 15u) == 0u) &&
        ((row_bytes & 15) == 0);

    const int64_t grid = std::min<int64_t>(n_sorted, HOPPER_NUM_SMS * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(tokens.device().index());
    moe_gather_permute_fwd_ptx_kernel<<<grid, 256, 0, stream>>>(
        src_p, token_idx.data_ptr<int64_t>(), dst_p, n_sorted, row_bytes, is_vec128);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor moe_gather_reduce_cuda(
    torch::Tensor src,
    c10::optional<torch::Tensor> weight_opt,
    torch::Tensor inv_map
) {
    c10::cuda::CUDAGuard guard(src.device());
    if (src.scalar_type() == torch::kBFloat16) {
        return launch_gather_reduce_typed<__nv_bfloat16>(src, weight_opt, inv_map);
    } else if (src.scalar_type() == torch::kHalf) {
        return launch_gather_reduce_typed<__half>(src, weight_opt, inv_map);
    }
    return launch_gather_reduce_typed<float>(src, weight_opt, inv_map);
}

std::vector<torch::Tensor> moe_weighted_unpermute_bwd_cuda(
    torch::Tensor grad_out,
    c10::optional<torch::Tensor> expert_out_opt,
    torch::Tensor weight,
    torch::Tensor token_idx,
    bool need_weight_grad
) {
    c10::cuda::CUDAGuard guard(grad_out.device());
    if (grad_out.scalar_type() == torch::kBFloat16) {
        return launch_weighted_unpermute_bwd_typed<__nv_bfloat16>(
            grad_out, expert_out_opt, weight, token_idx, need_weight_grad);
    } else if (grad_out.scalar_type() == torch::kHalf) {
        return launch_weighted_unpermute_bwd_typed<__half>(
            grad_out, expert_out_opt, weight, token_idx, need_weight_grad);
    }
    return launch_weighted_unpermute_bwd_typed<float>(
        grad_out, expert_out_opt, weight, token_idx, need_weight_grad);
}

std::vector<torch::Tensor> moe_route_hist_scan_cuda(
    torch::Tensor experts,
    int64_t num_local_experts,
    int64_t n_valid
) {
    c10::cuda::CUDAGuard guard(experts.device());
    const int64_t n_rows = experts.size(0);
    const int64_t top_k = experts.size(1);
    const int64_t rows_per_block = std::max<int64_t>(1, std::min<int64_t>(64, 256 / std::max<int64_t>(1, top_k)));
    const int64_t n_blocks = (n_rows + rows_per_block - 1) / rows_per_block;

    auto opts_i32 = experts.options().dtype(torch::kInt32);
    auto offs = torch::zeros({num_local_experts}, opts_i32);
    auto ok = torch::empty({1}, opts_i32);
    if (n_rows == 0 || n_blocks == 0) {
        ok.fill_(n_valid == 0 ? 1 : 0);
        auto block_start = torch::empty({0, num_local_experts}, opts_i32);
        auto rpb = torch::tensor({rows_per_block}, torch::TensorOptions().dtype(torch::kInt64));
        return {offs, block_start, ok, rpb};
    }

    auto hist = torch::empty({n_blocks, num_local_experts}, opts_i32);
    auto block_start = torch::empty({n_blocks, num_local_experts}, opts_i32);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(experts.device().index());

    const uint32_t smem_hist = static_cast<uint32_t>(num_local_experts * sizeof(int32_t));
    route_hist_ptx_kernel<<<n_blocks, 256, smem_hist, stream>>>(
        experts.data_ptr<int64_t>(), hist.data_ptr<int32_t>(),
        n_rows, top_k, num_local_experts, rows_per_block);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    const uint32_t smem_scan = static_cast<uint32_t>(2 * num_local_experts * sizeof(int32_t));
    route_scan_ptx_kernel<<<1, 256, smem_scan, stream>>>(
        hist.data_ptr<int32_t>(), offs.data_ptr<int32_t>(), block_start.data_ptr<int32_t>(),
        ok.data_ptr<int32_t>(), n_blocks, num_local_experts, n_valid);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto rpb = torch::tensor({rows_per_block}, torch::TensorOptions().dtype(torch::kInt64));
    return {offs, block_start, ok, rpb};
}

std::vector<torch::Tensor> moe_route_place_cuda(
    torch::Tensor experts,
    torch::Tensor weights,
    torch::Tensor block_start,
    int64_t num_local_experts,
    int64_t n_valid,
    int64_t rows_per_block
) {
    c10::cuda::CUDAGuard guard(experts.device());
    const int64_t n_rows = experts.size(0);
    const int64_t top_k = experts.size(1);
    const int64_t n_blocks = (n_rows + rows_per_block - 1) / rows_per_block;

    auto dest = torch::empty({n_rows * top_k}, experts.options().dtype(torch::kInt32));
    auto sorted_token_idx = torch::empty({n_valid}, experts.options().dtype(torch::kInt64));
    auto sorted_weights = torch::empty({n_valid}, weights.options());
    auto sorted_expert_ids = torch::empty({n_valid}, experts.options().dtype(torch::kInt64));
    auto inv_map = torch::empty({n_rows, top_k}, experts.options().dtype(torch::kInt64));
    if (n_rows == 0 || n_blocks == 0) {
        return {sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map, dest};
    }

    const int64_t max_slots = rows_per_block * top_k;
    const uint32_t smem_place = static_cast<uint32_t>((num_local_experts + 2 * max_slots) * sizeof(int32_t));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(experts.device().index());

    if (weights.scalar_type() == torch::kFloat32) {
        route_place_ptx_kernel<float><<<n_blocks, 256, smem_place, stream>>>(
            experts.data_ptr<int64_t>(), weights.data_ptr<float>(), block_start.data_ptr<int32_t>(),
            dest.data_ptr<int32_t>(), sorted_token_idx.data_ptr<int64_t>(), sorted_weights.data_ptr<float>(),
            sorted_expert_ids.data_ptr<int64_t>(), inv_map.data_ptr<int64_t>(),
            n_rows, top_k, num_local_experts, n_valid, rows_per_block);
    } else if (weights.scalar_type() == torch::kBFloat16) {
        route_place_ptx_kernel<__nv_bfloat16><<<n_blocks, 256, smem_place, stream>>>(
            experts.data_ptr<int64_t>(), typed_cptr<__nv_bfloat16>(weights), block_start.data_ptr<int32_t>(),
            dest.data_ptr<int32_t>(), sorted_token_idx.data_ptr<int64_t>(), typed_ptr<__nv_bfloat16>(sorted_weights),
            sorted_expert_ids.data_ptr<int64_t>(), inv_map.data_ptr<int64_t>(),
            n_rows, top_k, num_local_experts, n_valid, rows_per_block);
    } else {
        route_place_ptx_kernel<__half><<<n_blocks, 256, smem_place, stream>>>(
            experts.data_ptr<int64_t>(), typed_cptr<__half>(weights), block_start.data_ptr<int32_t>(),
            dest.data_ptr<int32_t>(), sorted_token_idx.data_ptr<int64_t>(), typed_ptr<__half>(sorted_weights),
            sorted_expert_ids.data_ptr<int64_t>(), inv_map.data_ptr<int64_t>(),
            n_rows, top_k, num_local_experts, n_valid, rows_per_block);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {sorted_token_idx, sorted_weights, sorted_expert_ids, inv_map, dest};
}

torch::Tensor check_plain_causal_mask_cuda(
    torch::Tensor mask,
    int64_t window
) {
    c10::cuda::CUDAGuard guard(mask.device());
    auto ok = torch::ones({1}, mask.options().dtype(torch::kInt32));
    const int64_t B = mask.size(0);
    const int64_t S = mask.size(2);
    if (B == 0 || S == 0) return ok;

    dim3 grid(static_cast<unsigned int>(S), static_cast<unsigned int>(B));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(mask.device().index());
    check_plain_causal_mask_ptx_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(mask.data_ptr<bool>()), ok.data_ptr<int32_t>(), S, window);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return ok;
}
"""

_EXT_LOCK = threading.Lock()
_EXT_MODULE: Any = None
_EXT_FAILED: bool = False


def _select_nvcc_arch_flag() -> str:
    if not torch.cuda.is_available():
        return "-gencode=arch=compute_90a,code=sm_90a"
    sm_major, sm_minor = torch.cuda.get_device_capability()
    if sm_major == 9:
        return "-gencode=arch=compute_90a,code=sm_90a"
    if sm_major == 8:
        return f"-arch=sm_8{sm_minor}"
    return f"-arch=sm_{sm_major}{sm_minor}"


def get_moe_ptx_ext(force_reload: bool = False) -> Any:
    """Compile (once) and return the Hopper sm_90a pure CUDA+PTX MoE extension."""
    global _EXT_MODULE, _EXT_FAILED
    if not torch.cuda.is_available():
        return None
    if _EXT_MODULE is not None and not force_reload:
        return _EXT_MODULE
    if _EXT_FAILED and not force_reload:
        return None
    with _EXT_LOCK:
        if _EXT_MODULE is not None and not force_reload:
            return _EXT_MODULE
        if _EXT_FAILED and not force_reload:
            return None
        try:
            from torch.utils.cpp_extension import load_inline

            header_dir = Path(__file__).resolve().parent
            header_text = (header_dir / "sm90_ptx_primitives.cuh").read_text(encoding="utf-8")
            sig = hashlib.sha256((header_text + _MOE_CPP_SRC + _MOE_CUDA_SRC).encode("utf-8")).hexdigest()[:12]
            mod_name = f"halo_moe_sm90_ptx_ext_{sig}"
            build_dir = os.environ.get("HALO_PTX_BUILD_DIR")
            if build_dir:
                Path(build_dir).mkdir(parents=True, exist_ok=True)
            _EXT_MODULE = load_inline(
                name=mod_name,
                cpp_sources=_MOE_CPP_SRC,
                cuda_sources=_MOE_CUDA_SRC,
                functions=[
                    "glu_strided_fwd_cuda",
                    "glu_strided_bwd_cuda",
                    "moe_gather_permute_fwd_cuda",
                    "moe_gather_reduce_cuda",
                    "moe_weighted_unpermute_bwd_cuda",
                    "moe_route_hist_scan_cuda",
                    "moe_route_place_cuda",
                    "check_plain_causal_mask_cuda",
                ],
                extra_include_paths=[str(header_dir)],
                extra_cflags=["-O3"],
                extra_cuda_cflags=[
                    _select_nvcc_arch_flag(),
                    "-O3",
                    "--use_fast_math",
                    "-Xptxas",
                    "-v",
                    "--expt-relaxed-constexpr",
                ],
                build_directory=build_dir,
                verbose=bool(int(os.environ.get("HALO_PTX_VERBOSE", "0"))),
            )
            return _EXT_MODULE
        except Exception as exc:  # pragma: no cover
            logger.warning("halo_moe_sm90_ptx CUDA extension load failed (%s); using fallback.", exc)
            _EXT_FAILED = True
            return None


def can_use_moe_ptx(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda and tensor.dtype in _CUDA_PTX_DTYPES and get_moe_ptx_ext() is not None
