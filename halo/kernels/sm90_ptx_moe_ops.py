"""Pure raw Hopper (sm_90a) CUDA C++ + inline PTX MoE, router, and causal-mask kernels.

Zero-spill, atomic-free strided GLU, token gather-permute/unpermute, counting sort,
1-warp MoE softmax-topk router, and single-launch causal mask verification.
"""

from __future__ import annotations

import hashlib
import logging
import threading
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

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

void glu_strided_bwd_recompute_cuda(
    torch::Tensor gate,
    torch::Tensor up,
    torch::Tensor dout,
    torch::Tensor dgate,
    torch::Tensor dup,
    c10::optional<torch::Tensor> act_out_opt,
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

std::vector<torch::Tensor> moe_router_softmax_topk_fwd_cuda(
    torch::Tensor logits,
    c10::optional<torch::Tensor> scale_opt,
    int64_t top_k
);

std::vector<torch::Tensor> moe_router_softmax_topk_bwd_cuda(
    torch::Tensor grad_weights,
    torch::Tensor topk_norm,
    torch::Tensor topk_idx,
    c10::optional<torch::Tensor> scale_opt,
    int64_t num_experts,
    int64_t logits_dtype_tag,
    bool need_dscale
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
    float dout, float g, float u, float alpha, float limit, float& dg, float& du, float& act_out
) {
    if constexpr (ACT_KIND == 0) {
        float s = ptx_fast_sigmoid_f32(g);
        float act = g * s;
        dg = dout * u * (s * (1.0f + g * (1.0f - s)));
        du = dout * act;
        act_out = act * u;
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
        act_out = act * u;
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
        act_out = act * up_g;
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

template <typename T, int ACT_KIND, bool CLAMP_ACTIVATED, bool UP_PLUS_ONE, bool EMIT_ACT>
__global__ __launch_bounds__(256, 4)
void glu_strided_bwd_ptx_kernel(
    const T* __restrict__ Gate,
    const T* __restrict__ Up,
    const T* __restrict__ dOut,
    T* __restrict__ dGate,
    T* __restrict__ dUp,
    T* __restrict__ ActOut,
    int64_t n_rows,
    int64_t width,
    int64_t stride_gate,
    int64_t stride_up,
    int64_t stride_dout,
    int64_t stride_dgate,
    int64_t stride_dup,
    int64_t stride_act,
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
        T* act_row = EMIT_ACT ? (ActOut + row * stride_act) : nullptr;

        for (int64_t v = tid; v < n_vec; v += blockDim.x) {
            float gv[VEC], uv[VEC], dov[VEC], dgv[VEC], duv[VEC], actv[VEC];
            PtxVecTraits<T>::load128(g_row + v * VEC, gv);
            PtxVecTraits<T>::load128(u_row + v * VEC, uv);
            PtxVecTraits<T>::load128(do_row + v * VEC, dov);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                moe_glu_bwd_scalar<ACT_KIND, CLAMP_ACTIVATED, UP_PLUS_ONE>(
                    dov[i], gv[i], uv[i], alpha, limit, dgv[i], duv[i], actv[i]
                );
            }
            PtxVecTraits<T>::store128(dg_row + v * VEC, dgv);
            PtxVecTraits<T>::store128(du_row + v * VEC, duv);
            if constexpr (EMIT_ACT) {
                PtxVecTraits<T>::store128(act_row + v * VEC, actv);
            }
        }
        for (int64_t c = tail_start + tid; c < width; c += blockDim.x) {
            float gv = PtxVecTraits<T>::to_f32(g_row[c]);
            float uv = PtxVecTraits<T>::to_f32(u_row[c]);
            float dov = PtxVecTraits<T>::to_f32(do_row[c]);
            float dg, du, act_val;
            moe_glu_bwd_scalar<ACT_KIND, CLAMP_ACTIVATED, UP_PLUS_ONE>(dov, gv, uv, alpha, limit, dg, du, act_val);
            dg_row[c] = PtxVecTraits<T>::from_f32(dg);
            du_row[c] = PtxVecTraits<T>::from_f32(du);
            if constexpr (EMIT_ACT) {
                act_row[c] = PtxVecTraits<T>::from_f32(act_val);
            }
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
//    Hopper warp `match.any.sync.b32` + `popc`: ZERO atomics in hist & place,
//    8 warp-prefix steps instead of 256 slot-scan steps (32x fewer iterations)!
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
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int64_t row0 = static_cast<int64_t>(blockIdx.x) * rows_per_block;
    const int64_t rows_here = (row0 < n_rows) ? min(rows_per_block, n_rows - row0) : 0;
    const int64_t active_slots = rows_here * top_k;
    const int64_t slot_base = row0 * top_k;

    if (n_local <= 512 && active_slots <= 256) {
        // 100% atomic-free Hopper match.any.sync.b32 warp-local histogram (8 warps x n_local)
        for (int i = tid; i < 8 * n_local; i += blockDim.x) {
            s_hist[i] = 0;
        }
        __syncthreads();
        int32_t ev = -1;
        if (tid < active_slots) {
            int64_t raw = Experts[slot_base + tid];
            if (raw >= 0 && raw < n_local) ev = static_cast<int32_t>(raw);
        }
        uint32_t peers = __match_any_sync(0xFFFFFFFFu, ev);
        int rank_in_warp = __popc(peers & ((1u << lane) - 1u));
        if (ev >= 0 && rank_in_warp == 0) {
            s_hist[warp_id * n_local + ev] = __popc(peers);
        }
        __syncthreads();
        int32_t* out_row = Hist + static_cast<int64_t>(blockIdx.x) * n_local;
        for (int e = tid; e < n_local; e += blockDim.x) {
            int32_t sum = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                sum += s_hist[w * n_local + e];
            }
            out_row[e] = sum;
        }
        return;
    }

    for (int e = tid; e < n_local; e += blockDim.x) {
        s_hist[e] = 0;
    }
    __syncthreads();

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

    // Deterministic exact slot-order rank assignment:
    // Fast Hopper match.any.sync.b32 warp-prefix path (8 warp steps vs 256 slot steps!)
    if (n_local <= 512 && active_slots <= 256) {
        int32_t* s_wcnt = s_dest + max_slots; // 8 * n_local ints
        for (int i = tid; i < 8 * n_local; i += blockDim.x) {
            s_wcnt[i] = 0;
        }
        __syncthreads();
        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        const int32_t ev = (tid < active_slots) ? s_exp[tid] : -1;
        const uint32_t peers = __match_any_sync(0xFFFFFFFFu, ev);
        const int rank_in_warp = __popc(peers & ((1u << lane) - 1u));
        if (ev >= 0 && rank_in_warp == 0) {
            s_wcnt[warp_id * n_local + ev] = __popc(peers);
        }
        __syncthreads();
        for (int e = tid; e < n_local; e += blockDim.x) {
            int32_t cur = s_cur[e];
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                int32_t c = s_wcnt[w * n_local + e];
                s_wcnt[w * n_local + e] = cur;
                cur += c;
            }
        }
        __syncthreads();
        if (ev >= 0) {
            s_dest[tid] = s_wcnt[warp_id * n_local + ev] + rank_in_warp;
        }
        __syncthreads();
    } else {
        for (int e = tid; e < n_local; e += blockDim.x) {
            int32_t cur = s_cur[e];
            for (int64_t s = 0; s < active_slots; ++s) {
                if (s_exp[s] == e) {
                    s_dest[s] = cur++;
                }
            }
        }
        __syncthreads();
    }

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
// 7. 1-Warp-Per-Token Pure sm_90a PTX MoE Router (Softmax + TopK + Renorm + Scale)
//    Exact identity: renorm(topk(softmax(z))) == softmax(topk(z)) -> ZERO exp on unselected experts!
//    Zero dynamic array indexing -> 0 B spills, ZERO atomics -> 100% bitwise deterministic!
// ============================================================================

template <typename T, bool HAS_SCALE, int MAX_SLOTS>
__global__ __launch_bounds__(128, 4)
void moe_router_softmax_topk_fwd_ptx_kernel(
    const T* __restrict__ Logits,
    const void* __restrict__ Scale,
    int scale_tag,
    float* __restrict__ TopkWeights,
    float* __restrict__ TopkNorm,
    int64_t* __restrict__ TopkIdx,
    int64_t N,
    int64_t E,
    int top_k
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t warp_id = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_cta;
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * 4;

    for (int64_t tok = warp_id; tok < N; tok += total_warps) {
        const T* row = Logits + tok * E;
        float vals[MAX_SLOTS];
        #pragma unroll
        for (int c = 0; c < MAX_SLOTS; ++c) {
            int e = lane + (c << 5);
            vals[c] = (e < E) ? PtxVecTraits<T>::to_f32(row[e]) : -INFINITY;
        }

        float my_top_v = -INFINITY;
        int my_top_e = 0;
        for (int step = 0; step < top_k; ++step) {
            float best_v = -INFINITY;
            int best_e = 0x7FFFFFFF;
            #pragma unroll
            for (int c = 0; c < MAX_SLOTS; ++c) {
                int e = lane + (c << 5);
                float v = vals[c];
                if (v > best_v || (v == best_v && e < best_e)) {
                    best_v = v;
                    best_e = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
                int oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
                if (ov > best_v || (ov == best_v && oe < best_e)) {
                    best_v = ov;
                    best_e = oe;
                }
            }
            if (lane == step) {
                my_top_v = best_v;
                my_top_e = best_e;
            }
            #pragma unroll
            for (int c = 0; c < MAX_SLOTS; ++c) {
                if ((lane + (c << 5)) == best_e) {
                    vals[c] = -INFINITY;
                }
            }
        }

        const float max_v = __shfl_sync(0xFFFFFFFFu, my_top_v, 0);
        const float ex = (lane < top_k) ? ptx_ex2_f32((my_top_v - max_v) * PTX_LOG2E) : 0.0f;
        float sum_ex = ex;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum_ex += __shfl_xor_sync(0xFFFFFFFFu, sum_ex, off);
        }
        const float inv_sum = (sum_ex > 0.0f) ? ptx_rcp_f32(sum_ex) : 0.0f;

        if (lane < top_k) {
            const float w_norm = ex * inv_sum;
            const int64_t out_off = tok * top_k + lane;
            TopkIdx[out_off] = static_cast<int64_t>(my_top_e);
            TopkNorm[out_off] = w_norm;
            const float w_out = HAS_SCALE ? (w_norm * load_scalar_w_f32(Scale, my_top_e, scale_tag)) : w_norm;
            TopkWeights[out_off] = w_out;
        }
    }
}

template <typename T, bool HAS_SCALE, bool NEED_DSCALE>
__global__ __launch_bounds__(128, 4)
void moe_router_softmax_topk_bwd_ptx_kernel(
    const float* __restrict__ GradWeights,
    const float* __restrict__ TopkNorm,
    const int64_t* __restrict__ TopkIdx,
    const void* __restrict__ Scale,
    int scale_tag,
    T* __restrict__ dLogits,
    float* __restrict__ dScalePart,
    int64_t N,
    int64_t E,
    int top_k
) {
    extern __shared__ float s_dscale[];
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t warp_id = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_cta;
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * 4;

    if constexpr (HAS_SCALE && NEED_DSCALE) {
        for (int i = threadIdx.x; i < 4 * E; i += blockDim.x) {
            s_dscale[i] = 0.0f;
        }
        __syncthreads();
    }
    float* my_warp_ds = (HAS_SCALE && NEED_DSCALE) ? (s_dscale + warp_in_cta * E) : nullptr;

    for (int64_t tok = warp_id; tok < N; tok += total_warps) {
        T* drow = dLogits + tok * E;
        // Zero this token's dLogits row directly (zero extra memset kernel!)
        for (int e = lane; e < E; e += 32) {
            drow[e] = PtxVecTraits<T>::from_f32(0.0f);
        }
        __syncwarp();

        float w_norm = 0.0f;
        float g_norm = 0.0f;
        int64_t idx = 0;
        if (lane < top_k) {
            const int64_t off = tok * top_k + lane;
            const float dw = GradWeights[off];
            w_norm = TopkNorm[off];
            idx = TopkIdx[off];
            if constexpr (HAS_SCALE) {
                const float sc = load_scalar_w_f32(Scale, idx, scale_tag);
                g_norm = dw * sc;
                if constexpr (NEED_DSCALE) {
                    // All top_k indices for one token are distinct -> zero race inside warp!
                    my_warp_ds[idx] = fmaf(dw, w_norm, my_warp_ds[idx]);
                }
            } else {
                g_norm = dw;
            }
        }
        float dot = (lane < top_k) ? (g_norm * w_norm) : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        if (lane < top_k) {
            drow[idx] = PtxVecTraits<T>::from_f32(w_norm * (g_norm - dot));
        }
    }

    if constexpr (HAS_SCALE && NEED_DSCALE) {
        __syncthreads();
        float* part_row = dScalePart + static_cast<int64_t>(blockIdx.x) * E;
        for (int e = threadIdx.x; e < E; e += blockDim.x) {
            part_row[e] = s_dscale[e] + s_dscale[E + e] + s_dscale[2 * E + e] + s_dscale[3 * E + e];
        }
    }
}

__global__ void moe_router_dscale_reduce_ptx_kernel(
    const float* __restrict__ Part,
    float* __restrict__ Out,
    int64_t n_ctas,
    int64_t E
) {
    int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= E) return;
    float acc = 0.0f;
    for (int64_t b = 0; b < n_ctas; ++b) {
        acc += Part[b * E + e];
    }
    Out[e] = acc;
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

template <typename T, bool EMIT_ACT>
void launch_glu_strided_bwd_typed(
    torch::Tensor gate,
    torch::Tensor up,
    torch::Tensor dout,
    torch::Tensor dgate,
    torch::Tensor dup,
    T* act_ptr,
    int64_t sact,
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
        (!EMIT_ACT || ((reinterpret_cast<uintptr_t>(act_ptr) & 15u) == 0u)) &&
        (((sg * static_cast<int64_t>(sizeof(T))) & 15) == 0) &&
        (((su * static_cast<int64_t>(sizeof(T))) & 15) == 0) &&
        (((sdo * static_cast<int64_t>(sizeof(T))) & 15) == 0) &&
        (((sdg * static_cast<int64_t>(sizeof(T))) & 15) == 0) &&
        (((sdu * static_cast<int64_t>(sizeof(T))) & 15) == 0) &&
        (!EMIT_ACT || (((sact * static_cast<int64_t>(sizeof(T))) & 15) == 0));

    const int64_t grid = std::min<int64_t>(n_rows, HOPPER_NUM_SMS * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(gate.device().index());

    if (act_kind == 0) {
        glu_strided_bwd_ptx_kernel<T, 0, false, false, EMIT_ACT><<<grid, 256, 0, stream>>>(
            g_ptr, u_ptr, do_ptr, dg_ptr, du_ptr, act_ptr, n_rows, width, sg, su, sdo, sdg, sdu, sact, alpha, limit, is_vec128);
    } else if (act_kind == 1) {
        glu_strided_bwd_ptx_kernel<T, 1, false, false, EMIT_ACT><<<grid, 256, 0, stream>>>(
            g_ptr, u_ptr, do_ptr, dg_ptr, du_ptr, act_ptr, n_rows, width, sg, su, sdo, sdg, sdu, sact, alpha, limit, is_vec128);
    } else if (up_plus_one) {
        glu_strided_bwd_ptx_kernel<T, 2, false, true, EMIT_ACT><<<grid, 256, 0, stream>>>(
            g_ptr, u_ptr, do_ptr, dg_ptr, du_ptr, act_ptr, n_rows, width, sg, su, sdo, sdg, sdu, sact, alpha, limit, is_vec128);
    } else if (clamp_activated) {
        glu_strided_bwd_ptx_kernel<T, 2, true, false, EMIT_ACT><<<grid, 256, 0, stream>>>(
            g_ptr, u_ptr, do_ptr, dg_ptr, du_ptr, act_ptr, n_rows, width, sg, su, sdo, sdg, sdu, sact, alpha, limit, is_vec128);
    } else {
        glu_strided_bwd_ptx_kernel<T, 2, false, false, EMIT_ACT><<<grid, 256, 0, stream>>>(
            g_ptr, u_ptr, do_ptr, dg_ptr, du_ptr, act_ptr, n_rows, width, sg, su, sdo, sdg, sdu, sact, alpha, limit, is_vec128);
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
        launch_glu_strided_bwd_typed<__nv_bfloat16, false>(
            gate, up, dout, dgate, dup, nullptr, 0, act_kind, clamp_activated, up_plus_one, float(alpha), float(limit));
    } else if (gate.scalar_type() == torch::kHalf) {
        launch_glu_strided_bwd_typed<__half, false>(
            gate, up, dout, dgate, dup, nullptr, 0, act_kind, clamp_activated, up_plus_one, float(alpha), float(limit));
    } else {
        launch_glu_strided_bwd_typed<float, false>(
            gate, up, dout, dgate, dup, nullptr, 0, act_kind, clamp_activated, up_plus_one, float(alpha), float(limit));
    }
}

void glu_strided_bwd_recompute_cuda(
    torch::Tensor gate,
    torch::Tensor up,
    torch::Tensor dout,
    torch::Tensor dgate,
    torch::Tensor dup,
    c10::optional<torch::Tensor> act_out_opt,
    int64_t act_kind,
    bool clamp_activated,
    bool up_plus_one,
    double alpha,
    double limit
) {
    c10::cuda::CUDAGuard guard(gate.device());
    const bool emit_act = act_out_opt.has_value() && act_out_opt.value().defined();
    if (!emit_act) {
        glu_strided_bwd_cuda(gate, up, dout, dgate, dup, act_kind, clamp_activated, up_plus_one, alpha, limit);
        return;
    }
    auto act_out = act_out_opt.value();
    const int64_t sact = act_out.stride(0);
    if (gate.scalar_type() == torch::kBFloat16) {
        launch_glu_strided_bwd_typed<__nv_bfloat16, true>(
            gate, up, dout, dgate, dup, typed_ptr<__nv_bfloat16>(act_out), sact,
            act_kind, clamp_activated, up_plus_one, float(alpha), float(limit));
    } else if (gate.scalar_type() == torch::kHalf) {
        launch_glu_strided_bwd_typed<__half, true>(
            gate, up, dout, dgate, dup, typed_ptr<__half>(act_out), sact,
            act_kind, clamp_activated, up_plus_one, float(alpha), float(limit));
    } else {
        launch_glu_strided_bwd_typed<float, true>(
            gate, up, dout, dgate, dup, typed_ptr<float>(act_out), sact,
            act_kind, clamp_activated, up_plus_one, float(alpha), float(limit));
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

    const uint32_t smem_hist = static_cast<uint32_t>(
        ((num_local_experts <= 512 && rows_per_block * top_k <= 256) ? (8 * num_local_experts) : num_local_experts)
        * sizeof(int32_t)
    );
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
    const int64_t extra_wcnt = (num_local_experts <= 512 && max_slots <= 256) ? (8 * num_local_experts) : 0;
    const uint32_t smem_place = static_cast<uint32_t>((num_local_experts + 2 * max_slots + extra_wcnt) * sizeof(int32_t));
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

template <typename T>
std::vector<torch::Tensor> launch_router_fwd_typed(
    torch::Tensor logits,
    c10::optional<torch::Tensor> scale_opt,
    int64_t top_k
) {
    const int64_t N = logits.size(0);
    const int64_t E = logits.size(1);
    auto topk_w = torch::empty({N, top_k}, logits.options().dtype(torch::kFloat32));
    auto topk_norm = torch::empty({N, top_k}, logits.options().dtype(torch::kFloat32));
    auto topk_idx = torch::empty({N, top_k}, logits.options().dtype(torch::kInt64));
    if (N == 0 || E == 0) return {topk_w, topk_norm, topk_idx};

    const bool has_sc = scale_opt.has_value() && scale_opt.value().defined();
    const void* sc_ptr = has_sc ? scale_opt.value().data_ptr() : nullptr;
    const int sc_tag = has_sc ? weight_dtype_tag(scale_opt.value()) : 0;
    const int64_t grid = std::min<int64_t>((N + 3) / 4, HOPPER_NUM_SMS * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(logits.device().index());

    if (E <= 128) {
        if (has_sc) {
            moe_router_softmax_topk_fwd_ptx_kernel<T, true, 4><<<grid, 128, 0, stream>>>(
                typed_cptr<T>(logits), sc_ptr, sc_tag,
                topk_w.data_ptr<float>(), topk_norm.data_ptr<float>(), topk_idx.data_ptr<int64_t>(),
                N, E, static_cast<int>(top_k));
        } else {
            moe_router_softmax_topk_fwd_ptx_kernel<T, false, 4><<<grid, 128, 0, stream>>>(
                typed_cptr<T>(logits), nullptr, 0,
                topk_w.data_ptr<float>(), topk_norm.data_ptr<float>(), topk_idx.data_ptr<int64_t>(),
                N, E, static_cast<int>(top_k));
        }
    } else {
        if (has_sc) {
            moe_router_softmax_topk_fwd_ptx_kernel<T, true, 8><<<grid, 128, 0, stream>>>(
                typed_cptr<T>(logits), sc_ptr, sc_tag,
                topk_w.data_ptr<float>(), topk_norm.data_ptr<float>(), topk_idx.data_ptr<int64_t>(),
                N, E, static_cast<int>(top_k));
        } else {
            moe_router_softmax_topk_fwd_ptx_kernel<T, false, 8><<<grid, 128, 0, stream>>>(
                typed_cptr<T>(logits), nullptr, 0,
                topk_w.data_ptr<float>(), topk_norm.data_ptr<float>(), topk_idx.data_ptr<int64_t>(),
                N, E, static_cast<int>(top_k));
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {topk_w, topk_norm, topk_idx};
}

std::vector<torch::Tensor> moe_router_softmax_topk_fwd_cuda(
    torch::Tensor logits,
    c10::optional<torch::Tensor> scale_opt,
    int64_t top_k
) {
    c10::cuda::CUDAGuard guard(logits.device());
    if (logits.scalar_type() == torch::kBFloat16) {
        return launch_router_fwd_typed<__nv_bfloat16>(logits, scale_opt, top_k);
    } else if (logits.scalar_type() == torch::kHalf) {
        return launch_router_fwd_typed<__half>(logits, scale_opt, top_k);
    }
    return launch_router_fwd_typed<float>(logits, scale_opt, top_k);
}

template <typename T>
std::vector<torch::Tensor> launch_router_bwd_typed(
    torch::Tensor grad_weights,
    torch::Tensor topk_norm,
    torch::Tensor topk_idx,
    c10::optional<torch::Tensor> scale_opt,
    int64_t E,
    torch::ScalarType out_st,
    bool need_dscale
) {
    const int64_t N = grad_weights.size(0);
    const int64_t top_k = grad_weights.size(1);
    const bool has_sc = scale_opt.has_value() && scale_opt.value().defined();
    auto dlogits = torch::empty({N, E}, grad_weights.options().dtype(out_st));
    torch::Tensor dscale = (has_sc && need_dscale)
        ? torch::zeros({E}, grad_weights.options().dtype(torch::kFloat32))
        : torch::Tensor();
    if (N == 0 || E == 0) return {dlogits, dscale};

    const void* sc_ptr = has_sc ? scale_opt.value().data_ptr() : nullptr;
    const int sc_tag = has_sc ? weight_dtype_tag(scale_opt.value()) : 0;
    const int64_t n_ctas = std::min<int64_t>((N + 3) / 4, HOPPER_NUM_SMS * 2);
    auto dsc_part = (has_sc && need_dscale)
        ? torch::empty({n_ctas, E}, grad_weights.options().dtype(torch::kFloat32))
        : torch::empty({1}, grad_weights.options().dtype(torch::kFloat32));
    const uint32_t smem_bytes = (has_sc && need_dscale) ? static_cast<uint32_t>(4 * E * sizeof(float)) : 0u;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(grad_weights.device().index());

    if (has_sc && need_dscale) {
        moe_router_softmax_topk_bwd_ptx_kernel<T, true, true><<<n_ctas, 128, smem_bytes, stream>>>(
            grad_weights.data_ptr<float>(), topk_norm.data_ptr<float>(), topk_idx.data_ptr<int64_t>(),
            sc_ptr, sc_tag, typed_ptr<T>(dlogits), dsc_part.data_ptr<float>(), N, E, static_cast<int>(top_k));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        const int64_t red_blocks = (E + 255) / 256;
        moe_router_dscale_reduce_ptx_kernel<<<red_blocks, 256, 0, stream>>>(
            dsc_part.data_ptr<float>(), dscale.data_ptr<float>(), n_ctas, E);
    } else if (has_sc) {
        moe_router_softmax_topk_bwd_ptx_kernel<T, true, false><<<n_ctas, 128, 0, stream>>>(
            grad_weights.data_ptr<float>(), topk_norm.data_ptr<float>(), topk_idx.data_ptr<int64_t>(),
            sc_ptr, sc_tag, typed_ptr<T>(dlogits), nullptr, N, E, static_cast<int>(top_k));
    } else {
        moe_router_softmax_topk_bwd_ptx_kernel<T, false, false><<<n_ctas, 128, 0, stream>>>(
            grad_weights.data_ptr<float>(), topk_norm.data_ptr<float>(), topk_idx.data_ptr<int64_t>(),
            nullptr, 0, typed_ptr<T>(dlogits), nullptr, N, E, static_cast<int>(top_k));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dlogits, dscale};
}

std::vector<torch::Tensor> moe_router_softmax_topk_bwd_cuda(
    torch::Tensor grad_weights,
    torch::Tensor topk_norm,
    torch::Tensor topk_idx,
    c10::optional<torch::Tensor> scale_opt,
    int64_t num_experts,
    int64_t logits_dtype_tag,
    bool need_dscale
) {
    c10::cuda::CUDAGuard guard(grad_weights.device());
    if (logits_dtype_tag == 1) {
        return launch_router_bwd_typed<__nv_bfloat16>(
            grad_weights, topk_norm, topk_idx, scale_opt, num_experts, torch::kBFloat16, need_dscale);
    } else if (logits_dtype_tag == 2) {
        return launch_router_bwd_typed<__half>(
            grad_weights, topk_norm, topk_idx, scale_opt, num_experts, torch::kHalf, need_dscale);
    }
    return launch_router_bwd_typed<float>(
        grad_weights, topk_norm, topk_idx, scale_opt, num_experts, torch::kFloat32, need_dscale);
}
"""

_ext_lock = threading.Lock()
_ext_module: Any = None
_ext_failed: bool = False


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
    """Compile (once) and return the Hopper sm_90a pure CUDA+PTX MoE extension; raises on Hopper failure."""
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
        sm_major, _ = torch.cuda.get_device_capability()
        try:
            header_dir = Path(__file__).resolve().parent
            header_text = (header_dir / "sm90_ptx_primitives.cuh").read_text(encoding="utf-8")
            sig = hashlib.sha256((header_text + _MOE_CPP_SRC + _MOE_CUDA_SRC).encode("utf-8")).hexdigest()[:12]
            mod_name = f"halo_moe_sm90_ptx_ext_{sig}"
            _ext_module = load_inline(
                name=mod_name,
                cpp_sources=_MOE_CPP_SRC,
                cuda_sources=_MOE_CUDA_SRC,
                functions=[
                    "glu_strided_fwd_cuda",
                    "glu_strided_bwd_cuda",
                    "glu_strided_bwd_recompute_cuda",
                    "moe_gather_permute_fwd_cuda",
                    "moe_gather_reduce_cuda",
                    "moe_weighted_unpermute_bwd_cuda",
                    "moe_route_hist_scan_cuda",
                    "moe_route_place_cuda",
                    "check_plain_causal_mask_cuda",
                    "moe_router_softmax_topk_fwd_cuda",
                    "moe_router_softmax_topk_bwd_cuda",
                ],
                extra_include_paths=[str(header_dir)],
                extra_cflags=["-O3"],
                extra_cuda_cflags=[
                    _select_nvcc_arch_flag(),
                    "-O3",
                    "-Xptxas",
                    "-v",
                    "--expt-relaxed-constexpr",
                ],
                verbose=False,
            )
            return _ext_module
        except Exception as exc:  # pragma: no cover
            if sm_major == 9:
                raise RuntimeError(
                    f"halo_moe_sm90_ptx CUDA extension failed to compile on Hopper sm_90a: {exc}"
                ) from exc
            logger.warning("halo_moe_sm90_ptx CUDA extension load failed (%s); using fallback.", exc)
            _ext_failed = True
            return None


def can_use_moe_ptx(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda and tensor.dtype in _CUDA_PTX_DTYPES and get_moe_ptx_ext() is not None


class _PTXMoERouterSoftmaxTopKFn(torch.autograd.Function):
    """1-warp-per-token pure sm_90a PTX MoE router: exact ``scale[idx] * renorm(topk(softmax(logits)))``
    exploiting the exact identity ``renorm(topk(softmax(z))) == softmax(topk(z))`` (0 exp on unselected experts,
    sparse zero-exp backward, 0 atomics, 0 B spills, 100% torch.equal deterministic)."""

    @staticmethod
    def forward(
        ctx: Any,
        logits: torch.Tensor,
        per_expert_scale: torch.Tensor | None,
        top_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = logits.shape
        E = orig_shape[-1]
        logits_2d = logits.contiguous().view(-1, E)
        scale_c = per_expert_scale.contiguous() if per_expert_scale is not None else None
        ext = get_moe_ptx_ext()
        topk_w, topk_norm, topk_idx = ext.moe_router_softmax_topk_fwd_cuda(logits_2d, scale_c, int(top_k))
        ctx.save_for_backward(
            topk_norm, topk_idx, scale_c if scale_c is not None else torch.empty(0, device=logits.device)
        )
        ctx.has_scale = scale_c is not None
        ctx.scale_dtype = per_expert_scale.dtype if per_expert_scale is not None else None
        ctx.logits_dtype = logits.dtype
        ctx.orig_shape = orig_shape
        ctx.num_experts = E
        ctx.mark_non_differentiable(topk_idx)
        out_shape = (*orig_shape[:-1], int(top_k))
        return topk_w.view(out_shape), topk_idx.view(out_shape)

    @staticmethod
    def backward(ctx: Any, grad_weights: torch.Tensor, _grad_idx: Any):
        topk_norm, topk_idx, scale_saved = ctx.saved_tensors
        scale_c = scale_saved if ctx.has_scale else None
        need_dscale = bool(ctx.has_scale and ctx.needs_input_grad[1])
        top_k = topk_idx.shape[-1]
        gw_2d = grad_weights.contiguous().to(torch.float32).view(-1, top_k)
        tag = 1 if ctx.logits_dtype == torch.bfloat16 else (2 if ctx.logits_dtype == torch.float16 else 0)
        ext = get_moe_ptx_ext()
        dlogits_2d, dscale_f32 = ext.moe_router_softmax_topk_bwd_cuda(
            gw_2d, topk_norm, topk_idx, scale_c, int(ctx.num_experts), int(tag), need_dscale
        )
        dscale = (
            dscale_f32.to(ctx.scale_dtype)
            if (need_dscale and dscale_f32 is not None and dscale_f32.numel() > 0 and ctx.scale_dtype is not None)
            else None
        )
        return dlogits_2d.view(ctx.orig_shape), dscale, None


def ptx_moe_router_softmax_topk(
    logits: torch.Tensor,
    top_k: int,
    per_expert_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 1-warp-per-token sm_90a PTX softmax + topk + renorm + optional per_expert_scale."""
    E = logits.shape[-1]
    if (
        logits.is_cuda
        and 0 < E <= 256
        and 0 < top_k <= min(32, E)
        and can_use_moe_ptx(logits)
        and (per_expert_scale is None or can_use_moe_ptx(per_expert_scale))
    ):
        return _PTXMoERouterSoftmaxTopKFn.apply(logits, per_expert_scale, int(top_k))
    probs = torch.softmax(logits.float(), dim=-1)
    topk_w, topk_idx = torch.topk(probs, k=int(top_k), dim=-1)
    topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
    if per_expert_scale is not None:
        topk_w = topk_w * per_expert_scale[topk_idx].float()
    return topk_w, topk_idx


def _materialize_broadcast_grad(grad_output: torch.Tensor) -> torch.Tensor:
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            return torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        return grad_output.contiguous()
    return grad_output


class _FusedPermuteGateUpFn(torch.autograd.Function):
    """Fuse ``gather_permute + gate_up grouped_mm``, saving L2-resident ``tokens [T, H]`` instead of
    ``top_k``-duplicated ``sorted_tokens [T*top_k, H]`` (-75% to -87.5% MoE input activation VRAM)."""

    @staticmethod
    def forward(
        ctx: Any,
        tokens: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        w_gate_up: torch.Tensor,
        offs: torch.Tensor,
    ) -> torch.Tensor:
        tokens_c = tokens.contiguous()
        idx_c = sorted_token_idx.contiguous()
        offs_i32 = offs.to(torch.int32)
        ext = get_moe_ptx_ext()
        sorted_tokens = ext.moe_gather_permute_fwd_cuda(tokens_c, idx_c)
        gate_up = F.grouped_mm(sorted_tokens, w_gate_up, offs=offs_i32)
        needs_x, needs_w = ctx.needs_input_grad[0], ctx.needs_input_grad[3]
        ctx.save_for_backward(
            tokens_c if needs_w else None,
            idx_c if needs_w else None,
            inv_map.contiguous() if needs_x else None,
            w_gate_up if needs_x else None,
            offs_i32,
        )
        return gate_up

    @staticmethod
    def backward(ctx: Any, grad_gate_up: torch.Tensor):
        tokens_c, idx_c, inv_map_c, w_gate_up, offs_i32 = ctx.saved_tensors
        needs_x, needs_w = ctx.needs_input_grad[0], ctx.needs_input_grad[3]
        g_out = _materialize_broadcast_grad(grad_gate_up)
        ext = get_moe_ptx_ext()
        grad_tokens = None
        if needs_x:
            grad_sorted = F.grouped_mm(g_out, w_gate_up.transpose(-2, -1), offs=offs_i32)
            grad_tokens = ext.moe_gather_reduce_cuda(grad_sorted.contiguous(), None, inv_map_c)
            del grad_sorted
        grad_w = None
        if needs_w:
            sorted_tokens = ext.moe_gather_permute_fwd_cuda(tokens_c, idx_c)
            grad_w = F.grouped_mm(sorted_tokens.transpose(-2, -1), g_out, offs=offs_i32)
            del sorted_tokens
        return grad_tokens, None, None, grad_w, None


def ptx_fused_permute_gate_up(
    tokens: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
    w_gate_up: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """Memory-optimal fused gather-permute + gate_up grouped GEMM (never saves ``sorted_tokens``)."""
    return _FusedPermuteGateUpFn.apply(tokens, sorted_token_idx, inv_map, w_gate_up, offs)


class _FusedGluDownFn(torch.autograd.Function):
    """Fuse packed GLU activation + ``down_proj grouped_mm``, saving only ``gate_up [N, 2M]`` (never double-saving
    ``glu_out [N, M]``). In backward, recomputes ``glu_out`` in registers during ``glu_bwd`` with 0 extra HBM reads."""

    @staticmethod
    def forward(
        ctx: Any,
        gate_up: torch.Tensor,
        w_down: torch.Tensor,
        offs: torch.Tensor,
        act_kind: int,
        clamp_activated: bool,
        up_plus_one: bool,
        alpha: float,
        limit: float,
    ) -> torch.Tensor:
        n_rows, two_m = gate_up.shape
        width = two_m // 2
        offs_i32 = offs.to(torch.int32)
        gate_up_c = gate_up.contiguous()
        gate, up = gate_up_c[:, :width], gate_up_c[:, width:]
        glu_out = torch.empty((n_rows, width), device=gate_up_c.device, dtype=gate_up_c.dtype)
        ext = get_moe_ptx_ext()
        ext.glu_strided_fwd_cuda(
            gate, up, glu_out, int(act_kind), bool(clamp_activated), bool(up_plus_one), float(alpha), float(limit)
        )
        expert_out = F.grouped_mm(glu_out, w_down, offs=offs_i32)
        needs_gu, needs_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        ctx.save_for_backward(
            gate_up_c if (needs_gu or needs_w) else None,
            w_down if needs_gu else None,
            offs_i32,
        )
        ctx.glu_params = (int(act_kind), bool(clamp_activated), bool(up_plus_one), float(alpha), float(limit))
        return expert_out

    @staticmethod
    def backward(ctx: Any, grad_expert_out: torch.Tensor):
        gate_up_c, w_down, offs_i32 = ctx.saved_tensors
        act_kind, clamp_activated, up_plus_one, alpha, limit = ctx.glu_params
        needs_gu, needs_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        g_out = _materialize_broadcast_grad(grad_expert_out)
        ext = get_moe_ptx_ext()
        if not needs_gu and not needs_w:
            return None, None, None, None, None, None, None, None
        n_rows, two_m = gate_up_c.shape
        width = two_m // 2
        gate, up = gate_up_c[:, :width], gate_up_c[:, width:]
        if not needs_gu:
            glu_recomp = torch.empty((n_rows, width), device=gate_up_c.device, dtype=gate_up_c.dtype)
            ext.glu_strided_fwd_cuda(gate, up, glu_recomp, act_kind, clamp_activated, up_plus_one, alpha, limit)
            grad_w = F.grouped_mm(glu_recomp.transpose(-2, -1), g_out, offs=offs_i32)
            return None, grad_w, None, None, None, None, None, None
        grad_glu = F.grouped_mm(g_out, w_down.transpose(-2, -1), offs=offs_i32)
        d_gate_up = torch.empty_like(gate_up_c)
        glu_recomp = torch.empty((n_rows, width), device=gate_up_c.device, dtype=gate_up_c.dtype) if needs_w else None
        ext.glu_strided_bwd_recompute_cuda(
            gate,
            up,
            grad_glu.contiguous(),
            d_gate_up[:, :width],
            d_gate_up[:, width:],
            glu_recomp,
            act_kind,
            clamp_activated,
            up_plus_one,
            alpha,
            limit,
        )
        del grad_glu
        grad_w = None
        if needs_w:
            grad_w = F.grouped_mm(glu_recomp.transpose(-2, -1), g_out, offs=offs_i32)
            del glu_recomp
        return d_gate_up, grad_w, None, None, None, None, None, None


def ptx_fused_glu_down(
    gate_up: torch.Tensor,
    w_down: torch.Tensor,
    offs: torch.Tensor,
    combine: Any,
) -> torch.Tensor:
    """Memory-optimal fused packed GLU + down_proj grouped GEMM (never saves ``glu_out``)."""
    return _FusedGluDownFn.apply(
        gate_up,
        w_down,
        offs,
        int(combine.activation),
        bool(combine.clamp_activated),
        bool(combine.up_plus_one),
        float(combine.alpha),
        float(combine.limit),
    )
