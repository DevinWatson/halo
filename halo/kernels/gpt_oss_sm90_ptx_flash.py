"""Pure Hopper sm_90a PTX MoE, router, aux-loss, and counting-sort kernels for GptOss.

Zero Triton, zero CUTLASS/CuTe, zero atomics, zero local-memory spills, and 100% bitwise determinism.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import threading
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.moe_route_sort import sort_routing_by_expert

NVCC_FLAGS = [
    "-O3",
    "-std=c++17",
    "-gencode=arch=compute_90a,code=sm_90a",
    "--expt-relaxed-constexpr",
]

CPP_FORWARD_DECLS = r"""
#include <torch/extension.h>
#include <vector>

torch::Tensor sm90_segmented_bias_bwd(
    torch::Tensor grad_sorted,
    torch::Tensor offs,
    int64_t num_experts,
    int64_t split_k,
    int64_t out_dtype_code
);

torch::Tensor sm90_interleaved_glu_fwd(
    torch::Tensor gate_up,
    torch::Tensor bias,
    torch::Tensor sorted_eids,
    double alpha,
    double limit,
    bool has_bias
);

torch::Tensor sm90_interleaved_glu_bwd(
    torch::Tensor gate_up,
    torch::Tensor bias,
    torch::Tensor sorted_eids,
    torch::Tensor dout,
    double alpha,
    double limit,
    bool has_bias
);

torch::Tensor sm90_interleaved_glu_fwd_grouped(
    torch::Tensor gate_up,
    torch::Tensor bias,
    torch::Tensor offs,
    double alpha,
    double limit
);

std::vector<torch::Tensor> sm90_interleaved_glu_bwd_fused_dbias(
    torch::Tensor gate_up,
    torch::Tensor bias,
    torch::Tensor offs,
    torch::Tensor dout,
    double alpha,
    double limit,
    bool need_dbias,
    bool emit_glu_out,
    int64_t bias_dtype_code
);

torch::Tensor sm90_gather_permute_fwd(
    torch::Tensor flat,
    torch::Tensor sorted_token_idx
);

torch::Tensor sm90_gather_reduce_fwd(
    torch::Tensor src,
    torch::Tensor weights,
    torch::Tensor bias,
    torch::Tensor sorted_eids,
    torch::Tensor inv_map,
    torch::Tensor residual,
    bool has_weight,
    bool has_bias,
    bool has_residual
);

std::vector<torch::Tensor> sm90_weighted_unpermute_bwd(
    torch::Tensor grad_out,
    torch::Tensor expert_out,
    torch::Tensor bias,
    torch::Tensor sorted_weights,
    torch::Tensor sorted_token_idx,
    torch::Tensor sorted_eids,
    bool has_bias,
    bool need_exp,
    bool need_w
);

std::vector<torch::Tensor> sm90_weighted_unpermute_bwd_fused_dbias(
    torch::Tensor grad_out,
    torch::Tensor expert_out,
    torch::Tensor bias,
    torch::Tensor sorted_weights,
    torch::Tensor sorted_token_idx,
    torch::Tensor offs,
    bool need_exp,
    bool need_w,
    bool need_bias,
    int64_t bias_dtype_code
);

std::vector<torch::Tensor> sm90_route_sort_counting_cuda(
    torch::Tensor experts,
    torch::Tensor weights,
    int64_t num_local_experts,
    int64_t n_valid
);

std::vector<torch::Tensor> sm90_gptoss_topk_softmax_fwd(
    torch::Tensor logits,
    int64_t top_k
);

torch::Tensor sm90_gptoss_topk_softmax_bwd(
    torch::Tensor grad_weights,
    torch::Tensor weights,
    torch::Tensor indices,
    int64_t num_experts,
    int64_t out_dtype_code
);

std::vector<torch::Tensor> sm90_gptoss_aux_loss_fwd(
    std::vector<torch::Tensor> gate_logits,
    int64_t top_k,
    torch::Tensor mask_u8,
    bool has_mask
);

std::vector<torch::Tensor> sm90_gptoss_aux_loss_bwd(
    torch::Tensor grad_loss,
    torch::Tensor coeff,
    std::vector<torch::Tensor> gate_logits,
    torch::Tensor mask_u8,
    bool has_mask
);

std::vector<torch::Tensor> sm90_live_sink_rescale_fwd(
    torch::Tensor out_nosink,
    torch::Tensor lse_nosink,
    torch::Tensor sinks,
    bool lse_is_varlen
);

torch::Tensor sm90_live_sink_grad_bwd(
    torch::Tensor dout,
    torch::Tensor out_sink,
    torch::Tensor lse_sink,
    torch::Tensor sinks,
    bool lse_is_varlen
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

namespace gptoss_sm90 {

constexpr float kLog2E = 1.44269504088896340736f;

__device__ __forceinline__ float ptx_ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_rcp_approx(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_sigmoid_neg_log2(float x_neg_log2) {
    float xc = fmaxf(fminf(x_neg_log2, 58.0f), -58.0f);
    return ptx_rcp_approx(1.0f + ptx_ex2_approx(xc));
}

__device__ __forceinline__ float ptx_selp_f32(bool pred, float a, float b) {
    float out;
    int p = pred ? 1 : 0;
    asm("{\n\t"
        ".reg .pred qp;\n\t"
        "setp.ne.s32 qp, %3, 0;\n\t"
        "selp.f32 %0, %1, %2, qp;\n\t"
        "}"
        : "=f"(out)
        : "f"(a), "f"(b), "r"(p));
    return out;
}

__device__ __forceinline__ float exact_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&v);
}

template <typename T>
__device__ __forceinline__ float load_t(const T* p, int64_t idx) {
    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        return __bfloat162float(p[idx]);
    } else if constexpr (std::is_same<T, __half>::value) {
        return __half2float(p[idx]);
    } else {
        return static_cast<float>(p[idx]);
    }
}

template <typename T>
__device__ __forceinline__ void store_t(T* p, int64_t idx, float v) {
    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        p[idx] = __float2bfloat16_rn(v);
    } else if constexpr (std::is_same<T, __half>::value) {
        p[idx] = __float2half_rn(v);
    } else {
        p[idx] = static_cast<T>(v);
    }
}

// =============================================================================
// 1. Segmented Expert Bias Backward (0 Atomics, LDG.E.128)
// =============================================================================

template <typename T_IN, typename T_OUT>
__global__ __launch_bounds__(128, 4)
void sm90_segmented_bias_bwd_kernel(
    const T_IN* __restrict__ grad_sorted,
    const int32_t* __restrict__ offs,
    T_OUT* __restrict__ out,
    int64_t n_cols, int64_t num_experts, int64_t split_k
) {
    int64_t e = static_cast<int64_t>(blockIdx.x);
    int64_t k_id = static_cast<int64_t>(blockIdx.z);
    if (e >= num_experts) return;

    int64_t start = (e == 0) ? 0 : static_cast<int64_t>(offs[e - 1]);
    int64_t end = static_cast<int64_t>(offs[e]);
    int64_t len = end - start;
    int64_t r0 = end, r1 = end;
    if (len > 0) {
        int64_t chunk = (len + split_k - 1) / split_k;
        r0 = start + k_id * chunk;
        r1 = (r0 + chunk < end) ? (r0 + chunk) : end;
    }

    if constexpr (std::is_same<T_IN, __nv_bfloat16>::value && std::is_same<T_OUT, float>::value) {
        if ((n_cols & 7) == 0) {
            int64_t v = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x;
            int64_t n_vec = n_cols >> 3;
            if (v >= n_vec) return;
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            int64_t c0 = v << 3;
            for (int64_t r = r0; r < r1; ++r) {
                uint4 u4 = *reinterpret_cast<const uint4*>(grad_sorted + r * n_cols + c0);
                const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(p[i]);
                    acc[2 * i]     += f.x;
                    acc[2 * i + 1] += f.y;
                }
            }
            float* out_ptr = out + (k_id * num_experts + e) * n_cols + c0;
            *reinterpret_cast<float4*>(out_ptr)     = make_float4(acc[0], acc[1], acc[2], acc[3]);
            *reinterpret_cast<float4*>(out_ptr + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
            return;
        }
    }

    int64_t c = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x;
    if (c >= n_cols) return;
    float acc = 0.0f;
    for (int64_t r = r0; r < r1; ++r) {
        acc += load_t(grad_sorted, r * n_cols + c);
    }
    store_t(out, (k_id * num_experts + e) * n_cols + c, acc);
}

// =============================================================================
// 2. Clamped Interleaved SwiGLU (Row-wise & Expert-Grouped Fused Bias/dBias)
// =============================================================================

template <typename T, bool HAS_BIAS>
__global__ __launch_bounds__(128, 4)
void sm90_interleaved_glu_fwd_kernel(
    const T* __restrict__ gate_up,
    const T* __restrict__ bias,
    const int32_t* __restrict__ sorted_eids,
    T* __restrict__ out,
    int64_t n_rows, int64_t width,
    float alpha, float neg_alpha_log2e, float limit
) {
    int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= n_rows) return;
    int64_t eid = HAS_BIAS ? static_cast<int64_t>(sorted_eids[row]) : 0;
    const T* gu_row = gate_up + row * (2 * width);
    const T* b_row = HAS_BIAS ? (bias + eid * (2 * width)) : nullptr;
    T* o_row = out + row * width;

    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        int64_t vec_w = width >> 2;
        for (int64_t v = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x; v < vec_w; v += static_cast<int64_t>(gridDim.y) * 128) {
            uint4 gu_u4 = *reinterpret_cast<const uint4*>(gu_row + v * 8);
            const __nv_bfloat162* gu_p = reinterpret_cast<const __nv_bfloat162*>(&gu_u4);
            uint4 b_u4 = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (HAS_BIAS) {
                b_u4 = *reinterpret_cast<const uint4*>(b_row + v * 8);
            }
            const __nv_bfloat162* b_p = reinterpret_cast<const __nv_bfloat162*>(&b_u4);
            float res[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(gu_p[k]);
                if constexpr (HAS_BIAS) {
                    float2 fb = __bfloat1622float2(b_p[k]);
                    f.x += fb.x;
                    f.y += fb.y;
                }
                float g_c = fminf(f.x, limit);
                float u_c = fminf(fmaxf(f.y, -limit), limit);
                res[k] = (u_c + 1.0f) * (g_c * ptx_sigmoid_neg_log2(g_c * neg_alpha_log2e));
            }
            uint2 out_u2;
            out_u2.x = pack_bf16x2(res[0], res[1]);
            out_u2.y = pack_bf16x2(res[2], res[3]);
            *reinterpret_cast<uint2*>(o_row + v * 4) = out_u2;
        }
        int64_t tail_start = vec_w * 4;
        for (int64_t m = tail_start + threadIdx.x; m < width && blockIdx.y == 0; m += 128) {
            float g = load_t(gu_row, 2 * m) + (HAS_BIAS ? load_t(b_row, 2 * m) : 0.0f);
            float u = load_t(gu_row, 2 * m + 1) + (HAS_BIAS ? load_t(b_row, 2 * m + 1) : 0.0f);
            float g_c = fminf(g, limit);
            float u_c = fminf(fmaxf(u, -limit), limit);
            store_t(o_row, m, (u_c + 1.0f) * (g_c * ptx_sigmoid_neg_log2(g_c * neg_alpha_log2e)));
        }
    } else {
        for (int64_t m = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x; m < width; m += static_cast<int64_t>(gridDim.y) * 128) {
            float g = load_t(gu_row, 2 * m) + (HAS_BIAS ? load_t(b_row, 2 * m) : 0.0f);
            float u = load_t(gu_row, 2 * m + 1) + (HAS_BIAS ? load_t(b_row, 2 * m + 1) : 0.0f);
            float g_c = fminf(g, limit);
            float u_c = fminf(fmaxf(u, -limit), limit);
            store_t(o_row, m, (u_c + 1.0f) * (g_c * exact_sigmoid(g_c * alpha)));
        }
    }
}

__device__ __forceinline__ float eval_clamped_glu_bwd_pair(
    float g, float u, float dv, float alpha, float neg_alpha_log2e, float limit,
    float& dg, float& du
) {
    float g_c = fminf(g, limit);
    float u_c = fminf(fmaxf(u, -limit), limit);
    float sig = ptx_sigmoid_neg_log2(g_c * neg_alpha_log2e);
    float glu = g_c * sig;
    float dglu = fmaf(g_c * alpha * sig, 1.0f - sig, sig);
    float up1 = u_c + 1.0f;
    dg = ptx_selp_f32(g <= limit, dv * up1 * dglu, 0.0f);
    du = ptx_selp_f32((u >= -limit) & (u <= limit), dv * glu, 0.0f);
    return up1 * glu;
}

template <typename T, bool HAS_BIAS>
__global__ __launch_bounds__(128, 4)
void sm90_interleaved_glu_bwd_kernel(
    const T* __restrict__ gate_up,
    const T* __restrict__ bias,
    const int32_t* __restrict__ sorted_eids,
    const T* __restrict__ dout,
    T* __restrict__ dgu,
    int64_t n_rows, int64_t width,
    float alpha, float neg_alpha_log2e, float limit
) {
    int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= n_rows) return;
    int64_t eid = HAS_BIAS ? static_cast<int64_t>(sorted_eids[row]) : 0;
    const T* gu_row = gate_up + row * (2 * width);
    const T* b_row = HAS_BIAS ? (bias + eid * (2 * width)) : nullptr;
    const T* do_row = dout + row * width;
    T* dgu_row = dgu + row * (2 * width);

    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        int64_t vec_w = width >> 2;
        for (int64_t v = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x; v < vec_w; v += static_cast<int64_t>(gridDim.y) * 128) {
            uint4 gu_u4 = *reinterpret_cast<const uint4*>(gu_row + v * 8);
            const __nv_bfloat162* gu_p = reinterpret_cast<const __nv_bfloat162*>(&gu_u4);
            uint4 b_u4 = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (HAS_BIAS) {
                b_u4 = *reinterpret_cast<const uint4*>(b_row + v * 8);
            }
            const __nv_bfloat162* b_p = reinterpret_cast<const __nv_bfloat162*>(&b_u4);
            uint2 do_u2 = *reinterpret_cast<const uint2*>(do_row + v * 4);
            const __nv_bfloat162* do_p = reinterpret_cast<const __nv_bfloat162*>(&do_u2);
            float2 do_f0 = __bfloat1622float2(do_p[0]);
            float2 do_f1 = __bfloat1622float2(do_p[1]);
            float dv_arr[4] = {do_f0.x, do_f0.y, do_f1.x, do_f1.y};
            uint32_t out_pairs[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(gu_p[k]);
                if constexpr (HAS_BIAS) {
                    float2 fb = __bfloat1622float2(b_p[k]);
                    f.x += fb.x;
                    f.y += fb.y;
                }
                float dg, du;
                eval_clamped_glu_bwd_pair(f.x, f.y, dv_arr[k], alpha, neg_alpha_log2e, limit, dg, du);
                out_pairs[k] = pack_bf16x2(dg, du);
            }
            *reinterpret_cast<uint4*>(dgu_row + v * 8) = make_uint4(out_pairs[0], out_pairs[1], out_pairs[2], out_pairs[3]);
        }
        int64_t tail_start = vec_w * 4;
        for (int64_t m = tail_start + threadIdx.x; m < width && blockIdx.y == 0; m += 128) {
            float g = load_t(gu_row, 2 * m) + (HAS_BIAS ? load_t(b_row, 2 * m) : 0.0f);
            float u = load_t(gu_row, 2 * m + 1) + (HAS_BIAS ? load_t(b_row, 2 * m + 1) : 0.0f);
            float dg, du;
            eval_clamped_glu_bwd_pair(g, u, load_t(do_row, m), alpha, neg_alpha_log2e, limit, dg, du);
            store_t(dgu_row, 2 * m, dg);
            store_t(dgu_row, 2 * m + 1, du);
        }
    } else {
        for (int64_t m = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x; m < width; m += static_cast<int64_t>(gridDim.y) * 128) {
            float g = load_t(gu_row, 2 * m) + (HAS_BIAS ? load_t(b_row, 2 * m) : 0.0f);
            float u = load_t(gu_row, 2 * m + 1) + (HAS_BIAS ? load_t(b_row, 2 * m + 1) : 0.0f);
            float dv = load_t(do_row, m);
            float g_c = fminf(g, limit);
            float u_c = fminf(fmaxf(u, -limit), limit);
            float sig = exact_sigmoid(g_c * alpha);
            float glu = g_c * sig;
            float dglu = sig + g_c * alpha * sig * (1.0f - sig);
            store_t(dgu_row, 2 * m, (g <= limit) ? (dv * (u_c + 1.0f) * dglu) : 0.0f);
            store_t(dgu_row, 2 * m + 1, (u >= -limit && u <= limit) ? (dv * glu) : 0.0f);
        }
    }
}

__global__ __launch_bounds__(128, 4)
void sm90_interleaved_glu_fwd_grouped_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    const __nv_bfloat16* __restrict__ bias,
    const int32_t* __restrict__ offs,
    __nv_bfloat16* __restrict__ out,
    int64_t width, int64_t num_experts, int64_t split_k,
    float neg_alpha_log2e, float limit
) {
    const int64_t e = static_cast<int64_t>(blockIdx.x);
    const int64_t k_id = static_cast<int64_t>(blockIdx.z);
    if (e >= num_experts) return;
    const int64_t v = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x;
    const int64_t vec_w = width >> 2;
    if (v >= vec_w) return;

    const int64_t start = (e == 0) ? 0 : static_cast<int64_t>(offs[e - 1]);
    const int64_t end = static_cast<int64_t>(offs[e]);
    const int64_t len = end - start;
    if (len <= 0) return;

    const int64_t chunk = (len + split_k - 1) / split_k;
    const int64_t r0 = start + k_id * chunk;
    if (r0 >= end) return;
    const int64_t r1 = (r0 + chunk < end) ? (r0 + chunk) : end;

    const int64_t c8 = v << 3;
    const int64_t c4 = v << 2;
    const int64_t gu_stride = 2 * width;
    const uint4 b_u4 = *reinterpret_cast<const uint4*>(bias + e * gu_stride + c8);
    const __nv_bfloat162* b_p = reinterpret_cast<const __nv_bfloat162*>(&b_u4);
    const float2 fb0 = __bfloat1622float2(b_p[0]);
    const float2 fb1 = __bfloat1622float2(b_p[1]);
    const float2 fb2 = __bfloat1622float2(b_p[2]);
    const float2 fb3 = __bfloat1622float2(b_p[3]);

    for (int64_t r = r0; r < r1; ++r) {
        const uint4 gu_u4 = *reinterpret_cast<const uint4*>(gate_up + r * gu_stride + c8);
        const __nv_bfloat162* gu_p = reinterpret_cast<const __nv_bfloat162*>(&gu_u4);
        const float2 f0 = __bfloat1622float2(gu_p[0]);
        const float2 f1 = __bfloat1622float2(gu_p[1]);
        const float2 f2 = __bfloat1622float2(gu_p[2]);
        const float2 f3 = __bfloat1622float2(gu_p[3]);

        float g0 = fminf(f0.x + fb0.x, limit), u0 = fminf(fmaxf(f0.y + fb0.y, -limit), limit);
        float g1 = fminf(f1.x + fb1.x, limit), u1 = fminf(fmaxf(f1.y + fb1.y, -limit), limit);
        float g2 = fminf(f2.x + fb2.x, limit), u2 = fminf(fmaxf(f2.y + fb2.y, -limit), limit);
        float g3 = fminf(f3.x + fb3.x, limit), u3 = fminf(fmaxf(f3.y + fb3.y, -limit), limit);

        uint2 out_u2;
        out_u2.x = pack_bf16x2(
            (u0 + 1.0f) * (g0 * ptx_sigmoid_neg_log2(g0 * neg_alpha_log2e)),
            (u1 + 1.0f) * (g1 * ptx_sigmoid_neg_log2(g1 * neg_alpha_log2e))
        );
        out_u2.y = pack_bf16x2(
            (u2 + 1.0f) * (g2 * ptx_sigmoid_neg_log2(g2 * neg_alpha_log2e)),
            (u3 + 1.0f) * (g3 * ptx_sigmoid_neg_log2(g3 * neg_alpha_log2e))
        );
        *reinterpret_cast<uint2*>(out + r * width + c4) = out_u2;
    }
}

template <bool NEED_DBIAS, bool EMIT_GLU_OUT>
__global__ __launch_bounds__(128, 4)
void sm90_interleaved_glu_bwd_fused_dbias_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    const __nv_bfloat16* __restrict__ bias,
    const int32_t* __restrict__ offs,
    const __nv_bfloat16* __restrict__ dout,
    __nv_bfloat16* __restrict__ dgu,
    __nv_bfloat16* __restrict__ glu_out_recomp,
    float* __restrict__ dbias_part,
    int64_t width, int64_t num_experts, int64_t split_k,
    float alpha, float neg_alpha_log2e, float limit
) {
    const int64_t e = static_cast<int64_t>(blockIdx.x);
    const int64_t k_id = static_cast<int64_t>(blockIdx.z);
    if (e >= num_experts) return;
    const int64_t v = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x;
    const int64_t vec_w = width >> 2;
    if (v >= vec_w) return;

    const int64_t c8 = v << 3;
    const int64_t c4 = v << 2;
    const int64_t gu_stride = 2 * width;

    const int64_t start = (e == 0) ? 0 : static_cast<int64_t>(offs[e - 1]);
    const int64_t end = static_cast<int64_t>(offs[e]);
    const int64_t len = end - start;
    int64_t r0 = end, r1 = end;
    if (len > 0) {
        const int64_t chunk = (len + split_k - 1) / split_k;
        r0 = start + k_id * chunk;
        r1 = (r0 + chunk < end) ? (r0 + chunk) : end;
    }

    float ag0 = 0.f, au0 = 0.f, ag1 = 0.f, au1 = 0.f;
    float ag2 = 0.f, au2 = 0.f, ag3 = 0.f, au3 = 0.f;

    if (r0 < r1) {
        const uint4 b_u4 = *reinterpret_cast<const uint4*>(bias + e * gu_stride + c8);
        const __nv_bfloat162* b_p = reinterpret_cast<const __nv_bfloat162*>(&b_u4);
        const float2 fb0 = __bfloat1622float2(b_p[0]);
        const float2 fb1 = __bfloat1622float2(b_p[1]);
        const float2 fb2 = __bfloat1622float2(b_p[2]);
        const float2 fb3 = __bfloat1622float2(b_p[3]);

        for (int64_t r = r0; r < r1; ++r) {
            const uint4 gu_u4 = *reinterpret_cast<const uint4*>(gate_up + r * gu_stride + c8);
            const __nv_bfloat162* gu_p = reinterpret_cast<const __nv_bfloat162*>(&gu_u4);
            const uint2 do_u2 = *reinterpret_cast<const uint2*>(dout + r * width + c4);
            const __nv_bfloat162* do_p = reinterpret_cast<const __nv_bfloat162*>(&do_u2);
            const float2 dof0 = __bfloat1622float2(do_p[0]);
            const float2 dof1 = __bfloat1622float2(do_p[1]);

            const float2 f0 = __bfloat1622float2(gu_p[0]);
            const float2 f1 = __bfloat1622float2(gu_p[1]);
            const float2 f2 = __bfloat1622float2(gu_p[2]);
            const float2 f3 = __bfloat1622float2(gu_p[3]);

            float dg0, du0, dg1, du1, dg2, du2, dg3, du3;
            float y0 = eval_clamped_glu_bwd_pair(f0.x + fb0.x, f0.y + fb0.y, dof0.x, alpha, neg_alpha_log2e, limit, dg0, du0);
            float y1 = eval_clamped_glu_bwd_pair(f1.x + fb1.x, f1.y + fb1.y, dof0.y, alpha, neg_alpha_log2e, limit, dg1, du1);
            float y2 = eval_clamped_glu_bwd_pair(f2.x + fb2.x, f2.y + fb2.y, dof1.x, alpha, neg_alpha_log2e, limit, dg2, du2);
            float y3 = eval_clamped_glu_bwd_pair(f3.x + fb3.x, f3.y + fb3.y, dof1.y, alpha, neg_alpha_log2e, limit, dg3, du3);

            *reinterpret_cast<uint4*>(dgu + r * gu_stride + c8) = make_uint4(
                pack_bf16x2(dg0, du0), pack_bf16x2(dg1, du1),
                pack_bf16x2(dg2, du2), pack_bf16x2(dg3, du3)
            );
            if constexpr (EMIT_GLU_OUT) {
                *reinterpret_cast<uint2*>(glu_out_recomp + r * width + c4) = make_uint2(
                    pack_bf16x2(y0, y1), pack_bf16x2(y2, y3)
                );
            }
            if constexpr (NEED_DBIAS) {
                ag0 += dg0; au0 += du0;
                ag1 += dg1; au1 += du1;
                ag2 += dg2; au2 += du2;
                ag3 += dg3; au3 += du3;
            }
        }
    }

    if constexpr (NEED_DBIAS) {
        float* db_ptr = dbias_part + (k_id * num_experts + e) * gu_stride + c8;
        *reinterpret_cast<float4*>(db_ptr)     = make_float4(ag0, au0, ag1, au1);
        *reinterpret_cast<float4*>(db_ptr + 4) = make_float4(ag2, au2, ag3, au3);
    }
}

// =============================================================================
// 3. Vectorized Gather-Permute, Gather-Reduce & Weighted Unpermute (0 Atomics)
// =============================================================================

template <typename T>
__global__ __launch_bounds__(128, 4)
void sm90_gather_permute_fwd_kernel(
    const T* __restrict__ flat,
    const int64_t* __restrict__ sorted_token_idx,
    T* __restrict__ out,
    int64_t n_sorted, int64_t hidden
) {
    int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= n_sorted) return;
    int64_t src_tok = sorted_token_idx[r];
    const T* src_row = flat + src_tok * hidden;
    T* dst_row = out + r * hidden;

    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        if ((hidden & 7) == 0) {
            int64_t n_vec = hidden >> 3;
            for (int64_t v = threadIdx.x; v < n_vec; v += 128) {
                int64_t c0 = v << 3;
                *reinterpret_cast<uint4*>(dst_row + c0) = *reinterpret_cast<const uint4*>(src_row + c0);
            }
            return;
        }
    } else if constexpr (std::is_same<T, float>::value) {
        if ((hidden & 3) == 0) {
            int64_t n_vec = hidden >> 2;
            for (int64_t v = threadIdx.x; v < n_vec; v += 128) {
                int64_t c0 = v << 2;
                *reinterpret_cast<float4*>(dst_row + c0) = *reinterpret_cast<const float4*>(src_row + c0);
            }
            return;
        }
    }
    for (int64_t c = threadIdx.x; c < hidden; c += 128) {
        dst_row[c] = src_row[c];
    }
}

template <typename T, bool HAS_WEIGHT, bool HAS_BIAS, bool HAS_RESIDUAL>
__global__ __launch_bounds__(128, 4)
void sm90_gather_reduce_kernel(
    const T* __restrict__ src,
    const float* __restrict__ weights,
    const T* __restrict__ bias,
    const int32_t* __restrict__ sorted_eids,
    const int64_t* __restrict__ inv_map,
    const T* __restrict__ residual,
    T* __restrict__ out,
    int64_t n_tokens, int64_t n_src, int64_t top_k, int64_t hidden
) {
    int64_t tok = static_cast<int64_t>(blockIdx.x);
    if (tok >= n_tokens) return;
    const int64_t* inv_row = inv_map + tok * top_k;

    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        if ((hidden & 7) == 0) {
            int64_t v = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x;
            int64_t n_vec = hidden >> 3;
            if (v >= n_vec) return;
            int64_t c0 = v << 3;
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if constexpr (HAS_RESIDUAL) {
                uint4 r_u4 = *reinterpret_cast<const uint4*>(residual + tok * hidden + c0);
                const __nv_bfloat162* r_p = reinterpret_cast<const __nv_bfloat162*>(&r_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 fr = __bfloat1622float2(r_p[i]);
                    acc[2 * i] = fr.x;
                    acc[2 * i + 1] = fr.y;
                }
            }
            for (int64_t k = 0; k < top_k; ++k) {
                int64_t r = inv_row[k];
                if (r < 0 || r >= n_src) continue;
                float w = HAS_WEIGHT ? weights[r] : 1.0f;
                uint4 s_u4 = *reinterpret_cast<const uint4*>(src + r * hidden + c0);
                const __nv_bfloat162* s_p = reinterpret_cast<const __nv_bfloat162*>(&s_u4);
                uint4 b_u4 = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (HAS_BIAS) {
                    int64_t e = static_cast<int64_t>(sorted_eids[r]);
                    b_u4 = *reinterpret_cast<const uint4*>(bias + e * hidden + c0);
                }
                const __nv_bfloat162* b_p = reinterpret_cast<const __nv_bfloat162*>(&b_u4);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 fs = __bfloat1622float2(s_p[i]);
                    if constexpr (HAS_BIAS) {
                        float2 fb = __bfloat1622float2(b_p[i]);
                        fs.x += fb.x;
                        fs.y += fb.y;
                    }
                    if constexpr (HAS_WEIGHT) {
                        acc[2 * i]     = fmaf(fs.x, w, acc[2 * i]);
                        acc[2 * i + 1] = fmaf(fs.y, w, acc[2 * i + 1]);
                    } else {
                        acc[2 * i]     += fs.x;
                        acc[2 * i + 1] += fs.y;
                    }
                }
            }
            *reinterpret_cast<uint4*>(out + tok * hidden + c0) = make_uint4(
                pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]),
                pack_bf16x2(acc[4], acc[5]), pack_bf16x2(acc[6], acc[7])
            );
            return;
        }
    }

    int64_t c = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x;
    if (c >= hidden) return;
    float acc = HAS_RESIDUAL ? load_t(residual, tok * hidden + c) : 0.0f;
    for (int64_t k = 0; k < top_k; ++k) {
        int64_t r = inv_row[k];
        if (r < 0 || r >= n_src) continue;
        float v = load_t(src, r * hidden + c);
        if constexpr (HAS_BIAS) {
            int64_t e = static_cast<int64_t>(sorted_eids[r]);
            v += load_t(bias, e * hidden + c);
        }
        if constexpr (HAS_WEIGHT) v *= weights[r];
        acc += v;
    }
    store_t(out, tok * hidden + c, acc);
}

template <typename T, bool HAS_BIAS, bool NEED_EXP, bool NEED_W>
__global__ __launch_bounds__(128, 4)
void sm90_weighted_unpermute_bwd_kernel(
    const T* __restrict__ grad_out,
    const T* __restrict__ expert_out,
    const T* __restrict__ bias,
    const float* __restrict__ sorted_weights,
    const int64_t* __restrict__ sorted_token_idx,
    const int32_t* __restrict__ sorted_eids,
    T* __restrict__ grad_expert,
    float* __restrict__ grad_weights,
    int64_t n_sorted, int64_t hidden, int64_t go_stride
) {
    int64_t r = static_cast<int64_t>(blockIdx.x);
    if (r >= n_sorted) return;
    int tid = threadIdx.x;
    int64_t tok = sorted_token_idx[r];
    int64_t eid = (HAS_BIAS && NEED_W) ? static_cast<int64_t>(sorted_eids[r]) : 0;
    float w = sorted_weights[r];

    const T* go_row = grad_out + tok * go_stride;
    const T* exp_row = NEED_W ? (expert_out + r * hidden) : nullptr;
    const T* b_row = (HAS_BIAS && NEED_W) ? (bias + eid * hidden) : nullptr;
    T* ge_row = NEED_EXP ? (grad_expert + r * hidden) : nullptr;

    float gw_loc = 0.0f;
    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        if ((hidden & 7) == 0 && (go_stride & 7) == 0) {
            int64_t n_vec = hidden >> 3;
            for (int64_t v = tid; v < n_vec; v += 128) {
                int64_t c0 = v << 3;
                uint4 go_u4 = *reinterpret_cast<const uint4*>(go_row + c0);
                const __nv_bfloat162* go_p = reinterpret_cast<const __nv_bfloat162*>(&go_u4);
                uint4 exp_u4 = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (NEED_W) exp_u4 = *reinterpret_cast<const uint4*>(exp_row + c0);
                const __nv_bfloat162* exp_p = reinterpret_cast<const __nv_bfloat162*>(&exp_u4);
                uint4 b_u4 = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (HAS_BIAS && NEED_W) b_u4 = *reinterpret_cast<const uint4*>(b_row + c0);
                const __nv_bfloat162* b_p = reinterpret_cast<const __nv_bfloat162*>(&b_u4);
                uint32_t ge_pairs[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 fg = __bfloat1622float2(go_p[i]);
                    if constexpr (NEED_EXP) ge_pairs[i] = pack_bf16x2(fg.x * w, fg.y * w);
                    if constexpr (NEED_W) {
                        float2 fe = __bfloat1622float2(exp_p[i]);
                        if constexpr (HAS_BIAS) {
                            float2 fb = __bfloat1622float2(b_p[i]);
                            fe.x += fb.x;
                            fe.y += fb.y;
                        }
                        gw_loc = fmaf(fg.x, fe.x, gw_loc);
                        gw_loc = fmaf(fg.y, fe.y, gw_loc);
                    }
                }
                if constexpr (NEED_EXP) {
                    *reinterpret_cast<uint4*>(ge_row + c0) = make_uint4(ge_pairs[0], ge_pairs[1], ge_pairs[2], ge_pairs[3]);
                }
            }
        } else {
            for (int64_t c = tid; c < hidden; c += 128) {
                float g = load_t(go_row, c);
                if constexpr (NEED_EXP) store_t(ge_row, c, g * w);
                if constexpr (NEED_W) gw_loc += g * (load_t(exp_row, c) + (HAS_BIAS ? load_t(b_row, c) : 0.0f));
            }
        }
    } else {
        for (int64_t c = tid; c < hidden; c += 128) {
            float g = load_t(go_row, c);
            if constexpr (NEED_EXP) store_t(ge_row, c, g * w);
            if constexpr (NEED_W) gw_loc += g * (load_t(exp_row, c) + (HAS_BIAS ? load_t(b_row, c) : 0.0f));
        }
    }
    if constexpr (NEED_W) {
        __shared__ float s_red[4];
        int wid = tid >> 5, lid = tid & 31;
        for (int off = 16; off > 0; off >>= 1) gw_loc += __shfl_xor_sync(0xffffffffu, gw_loc, off);
        if (lid == 0) s_red[wid] = gw_loc;
        __syncthreads();
        if (tid == 0) grad_weights[r] = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    }
}

template <bool NEED_EXP, bool NEED_W, bool NEED_BIAS>
__global__ __launch_bounds__(384, 2)
void sm90_weighted_unpermute_bwd_fused_dbias_bf16_kernel(
    const __nv_bfloat16* __restrict__ grad_out,
    const __nv_bfloat16* __restrict__ expert_out,
    const __nv_bfloat16* __restrict__ bias,
    const float* __restrict__ sorted_weights,
    const int64_t* __restrict__ sorted_token_idx,
    const int32_t* __restrict__ offs,
    __nv_bfloat16* __restrict__ grad_expert,
    float* __restrict__ grad_weights,
    float* __restrict__ dbias_part,
    int64_t hidden, int64_t go_stride, int64_t num_experts, int64_t split_k
) {
    constexpr int NUM_WARPS = 12;
    __shared__ float s_red[NUM_WARPS];

    const int64_t e = static_cast<int64_t>(blockIdx.x);
    const int64_t k_id = static_cast<int64_t>(blockIdx.y);
    if (e >= num_experts) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lid = tid & 31;
    const int64_t n_vec = hidden >> 3;
    const bool active_col = (tid < n_vec);
    const int64_t c0 = static_cast<int64_t>(tid) << 3;

    const int64_t start = (e == 0) ? 0 : static_cast<int64_t>(offs[e - 1]);
    const int64_t end = static_cast<int64_t>(offs[e]);
    const int64_t len = end - start;
    int64_t r0 = end, r1 = end;
    if (len > 0) {
        const int64_t chunk = (len + split_k - 1) / split_k;
        r0 = start + k_id * chunk;
        r1 = (r0 + chunk < end) ? (r0 + chunk) : end;
    }

    float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f, b4 = 0.f, b5 = 0.f, b6 = 0.f, b7 = 0.f;
    if constexpr (NEED_W) {
        if (active_col && r0 < r1) {
            const uint4 b_u4 = *reinterpret_cast<const uint4*>(bias + e * hidden + c0);
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b_u4);
            const float2 f0 = __bfloat1622float2(bp[0]);
            const float2 f1 = __bfloat1622float2(bp[1]);
            const float2 f2 = __bfloat1622float2(bp[2]);
            const float2 f3 = __bfloat1622float2(bp[3]);
            b0 = f0.x; b1 = f0.y; b2 = f1.x; b3 = f1.y;
            b4 = f2.x; b5 = f2.y; b6 = f3.x; b7 = f3.y;
        }
    }

    float db0 = 0.f, db1 = 0.f, db2 = 0.f, db3 = 0.f, db4 = 0.f, db5 = 0.f, db6 = 0.f, db7 = 0.f;

    for (int64_t r = r0; r < r1; ++r) {
        const int64_t tok = sorted_token_idx[r];
        const float w = sorted_weights[r];
        float gw_loc = 0.f;

        if (active_col) {
            const uint4 go_u4 = *reinterpret_cast<const uint4*>(grad_out + tok * go_stride + c0);
            const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&go_u4);
            const float2 g0 = __bfloat1622float2(gp[0]);
            const float2 g1 = __bfloat1622float2(gp[1]);
            const float2 g2 = __bfloat1622float2(gp[2]);
            const float2 g3 = __bfloat1622float2(gp[3]);

            if constexpr (NEED_EXP || NEED_BIAS) {
                const float e0 = g0.x * w, e1 = g0.y * w;
                const float e2 = g1.x * w, e3 = g1.y * w;
                const float e4 = g2.x * w, e5 = g2.y * w;
                const float e6 = g3.x * w, e7 = g3.y * w;
                if constexpr (NEED_EXP) {
                    *reinterpret_cast<uint4*>(grad_expert + r * hidden + c0) = make_uint4(
                        pack_bf16x2(e0, e1), pack_bf16x2(e2, e3),
                        pack_bf16x2(e4, e5), pack_bf16x2(e6, e7)
                    );
                }
                if constexpr (NEED_BIAS) {
                    db0 += e0; db1 += e1; db2 += e2; db3 += e3;
                    db4 += e4; db5 += e5; db6 += e6; db7 += e7;
                }
            }
            if constexpr (NEED_W) {
                const uint4 ex_u4 = *reinterpret_cast<const uint4*>(expert_out + r * hidden + c0);
                const __nv_bfloat162* ep = reinterpret_cast<const __nv_bfloat162*>(&ex_u4);
                const float2 x0 = __bfloat1622float2(ep[0]);
                const float2 x1 = __bfloat1622float2(ep[1]);
                const float2 x2 = __bfloat1622float2(ep[2]);
                const float2 x3 = __bfloat1622float2(ep[3]);
                gw_loc = fmaf(g0.x, x0.x + b0, gw_loc);
                gw_loc = fmaf(g0.y, x0.y + b1, gw_loc);
                gw_loc = fmaf(g1.x, x1.x + b2, gw_loc);
                gw_loc = fmaf(g1.y, x1.y + b3, gw_loc);
                gw_loc = fmaf(g2.x, x2.x + b4, gw_loc);
                gw_loc = fmaf(g2.y, x2.y + b5, gw_loc);
                gw_loc = fmaf(g3.x, x3.x + b6, gw_loc);
                gw_loc = fmaf(g3.y, x3.y + b7, gw_loc);
            }
        }

        if constexpr (NEED_W) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                gw_loc += __shfl_xor_sync(0xffffffffu, gw_loc, off);
            }
            if (lid == 0) s_red[wid] = gw_loc;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.f;
                #pragma unroll
                for (int w_i = 0; w_i < NUM_WARPS; ++w_i) tot += s_red[w_i];
                grad_weights[r] = tot;
            }
            __syncthreads();
        }
    }

    if constexpr (NEED_BIAS) {
        if (active_col) {
            float* db_ptr = dbias_part + (k_id * num_experts + e) * hidden + c0;
            *reinterpret_cast<float4*>(db_ptr)     = make_float4(db0, db1, db2, db3);
            *reinterpret_cast<float4*>(db_ptr + 4) = make_float4(db4, db5, db6, db7);
        }
    }
}

// =============================================================================
// 4. Zero-Atomic Hopper match.any.sync.b32 PTX Counting Sort (0 B Spills)
// =============================================================================

constexpr int kRouteSortBlockRows = 256;
constexpr int kRouteSortMaxExperts = 64;
constexpr int kRouteSortMaxTopK = 16;

template <typename E_T>
__global__ __launch_bounds__(kRouteSortBlockRows, 2)
void sm90_route_hist_kernel(
    const E_T* __restrict__ experts,
    int32_t* __restrict__ hist,
    int64_t n_rows, int32_t top_k, int32_t num_local_experts
) {
    __shared__ int32_t s_wcnt[8][kRouteSortMaxExperts];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (lane < num_local_experts) s_wcnt[wid][lane] = 0;
    if (lane + 32 < num_local_experts) s_wcnt[wid][lane + 32] = 0;
    __syncwarp();

    const int64_t warp_row_start = static_cast<int64_t>(blockIdx.x) * kRouteSortBlockRows + static_cast<int64_t>(wid) * 32;
    const int64_t rem_rows = (warp_row_start < n_rows) ? (n_rows - warp_row_start) : 0;
    const int64_t warp_rows = (rem_rows < 32) ? rem_rows : 32;
    const int32_t n_warp_slots = static_cast<int32_t>(warp_rows * top_k);
    const int64_t warp_slot_start = warp_row_start * top_k;

    for (int32_t c = 0; c < top_k; ++c) {
        const int32_t local_slot = c * 32 + lane;
        int32_t eid = -1;
        if (local_slot < n_warp_slots) {
            const int64_t ev = static_cast<int64_t>(experts[warp_slot_start + local_slot]);
            if (ev >= 0 && ev < num_local_experts) eid = static_cast<int32_t>(ev);
        }
        unsigned int peers = 0u;
        asm volatile("match.any.sync.b32 %0, %1, 0xffffffff;" : "=r"(peers) : "r"(eid));
        if (eid >= 0) {
            const int leader = __ffs(peers) - 1;
            if (lane == leader) s_wcnt[wid][eid] += __popc(peers);
        }
        __syncwarp();
    }
    __syncthreads();

    if (tid < num_local_experts) {
        int32_t tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wcnt[w][tid];
        hist[static_cast<int64_t>(blockIdx.x) * num_local_experts + tid] = tot;
    }
}

__global__ __launch_bounds__(64, 1)
void sm90_route_scan_kernel(
    const int32_t* __restrict__ hist,
    int32_t* __restrict__ offs,
    int32_t* __restrict__ block_base,
    int32_t* __restrict__ ok,
    int64_t n_blocks, int32_t num_local_experts, int32_t n_valid
) {
    __shared__ int32_t s_tot[kRouteSortMaxExperts];
    __shared__ int32_t s_excl[kRouteSortMaxExperts];
    const int tid = threadIdx.x;

    if (tid < num_local_experts) {
        int32_t t = 0;
        for (int64_t b = 0; b < n_blocks; ++b) {
            t += hist[b * num_local_experts + tid];
        }
        s_tot[tid] = t;
    }
    __syncthreads();

    if (tid == 0) {
        int32_t run = 0;
        for (int e = 0; e < num_local_experts; ++e) {
            s_excl[e] = run;
            run += s_tot[e];
            offs[e] = run;
        }
        ok[0] = (run == n_valid) ? 1 : 0;
    }
    __syncthreads();

    if (tid < num_local_experts) {
        int32_t run = s_excl[tid];
        for (int64_t b = 0; b < n_blocks; ++b) {
            int64_t idx = b * num_local_experts + tid;
            int32_t h = hist[idx];
            block_base[idx] = run;
            run += h;
        }
    }
}

template <typename E_T, typename W_T>
__global__ __launch_bounds__(kRouteSortBlockRows, 2)
void sm90_route_place_kernel(
    const E_T* __restrict__ experts,
    const W_T* __restrict__ weights,
    const int32_t* __restrict__ block_base,
    int32_t* __restrict__ dest,
    int64_t* __restrict__ sorted_token_idx,
    W_T* __restrict__ sorted_weights,
    E_T* __restrict__ sorted_expert_ids,
    int64_t* __restrict__ inv_map,
    int64_t n_rows, int32_t top_k, int32_t num_local_experts, int32_t n_valid
) {
    __shared__ int32_t s_base[kRouteSortMaxExperts];
    __shared__ int32_t s_wcnt[8][kRouteSortMaxExperts];
    __shared__ int32_t s_my_d[kRouteSortBlockRows][kRouteSortMaxTopK];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int64_t block_row_start = static_cast<int64_t>(blockIdx.x) * kRouteSortBlockRows;
    const int64_t row = block_row_start + tid;

    if (tid < num_local_experts) {
        s_base[tid] = block_base[static_cast<int64_t>(blockIdx.x) * num_local_experts + tid];
    }
    if (lane < num_local_experts) s_wcnt[wid][lane] = 0;
    if (lane + 32 < num_local_experts) s_wcnt[wid][lane + 32] = 0;
    __syncwarp();

    const int64_t warp_row_start = block_row_start + static_cast<int64_t>(wid) * 32;
    const int64_t rem_rows = (warp_row_start < n_rows) ? (n_rows - warp_row_start) : 0;
    const int64_t warp_rows = (rem_rows < 32) ? rem_rows : 32;
    const int32_t n_warp_slots = static_cast<int32_t>(warp_rows * top_k);
    const int64_t warp_slot_start = warp_row_start * top_k;

    for (int32_t c = 0; c < top_k; ++c) {
        const int32_t local_slot = c * 32 + lane;
        int32_t eid = -1;
        if (local_slot < n_warp_slots) {
            const int64_t ev = static_cast<int64_t>(experts[warp_slot_start + local_slot]);
            if (ev >= 0 && ev < num_local_experts) eid = static_cast<int32_t>(ev);
        }
        unsigned int peers = 0u;
        asm volatile("match.any.sync.b32 %0, %1, 0xffffffff;" : "=r"(peers) : "r"(eid));
        if (eid >= 0) {
            const int leader = __ffs(peers) - 1;
            if (lane == leader) s_wcnt[wid][eid] += __popc(peers);
        }
        __syncwarp();
    }
    __syncthreads();

    if (tid < num_local_experts) {
        int32_t run = s_base[tid];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            int32_t c = s_wcnt[w][tid];
            s_wcnt[w][tid] = run;
            run += c;
        }
    }
    __syncthreads();

    const unsigned int lane_mask_lt = (1u << lane) - 1u;
    for (int32_t c = 0; c < top_k; ++c) {
        const int32_t local_slot = c * 32 + lane;
        const int64_t gslot = warp_slot_start + local_slot;
        int32_t eid = -1;
        if (local_slot < n_warp_slots) {
            const int64_t ev = static_cast<int64_t>(experts[gslot]);
            if (ev >= 0 && ev < num_local_experts) eid = static_cast<int32_t>(ev);
        }
        unsigned int peers = 0u;
        asm volatile("match.any.sync.b32 %0, %1, 0xffffffff;" : "=r"(peers) : "r"(eid));
        const int leader = (eid >= 0) ? (__ffs(peers) - 1) : lane;
        int32_t base = 0;
        if (eid >= 0 && lane == leader) {
            base = s_wcnt[wid][eid];
            s_wcnt[wid][eid] = base + __popc(peers);
        }
        base = __shfl_sync(0xffffffffu, base, leader);
        const int32_t d = (eid >= 0) ? (base + __popc(peers & lane_mask_lt)) : n_valid;

        if (local_slot < n_warp_slots) {
            const int32_t local_row = local_slot / top_k;
            const int32_t k_in_row = local_slot - local_row * top_k;
            dest[gslot] = d;
            s_my_d[(wid << 5) + local_row][k_in_row] = d;
            if (eid >= 0) {
                sorted_token_idx[d] = warp_row_start + local_row;
                sorted_weights[d] = weights[gslot];
                sorted_expert_ids[d] = static_cast<E_T>(eid);
            }
        }
        __syncwarp();
    }

    if (row < n_rows) {
        const int64_t slot_base = row * top_k;
        int32_t* my_d = s_my_d[tid];
        if (top_k == 4) {
            int32_t d0 = my_d[0], d1 = my_d[1], d2 = my_d[2], d3 = my_d[3];
            int32_t lo, hi;
            lo = (d0 < d1) ? d0 : d1; hi = (d0 < d1) ? d1 : d0; d0 = lo; d1 = hi;
            lo = (d2 < d3) ? d2 : d3; hi = (d2 < d3) ? d3 : d2; d2 = lo; d3 = hi;
            lo = (d0 < d2) ? d0 : d2; hi = (d0 < d2) ? d2 : d0; d0 = lo; d2 = hi;
            lo = (d1 < d3) ? d1 : d3; hi = (d1 < d3) ? d3 : d1; d1 = lo; d3 = hi;
            lo = (d1 < d2) ? d1 : d2; hi = (d1 < d2) ? d2 : d1; d1 = lo; d2 = hi;
            inv_map[slot_base + 0] = static_cast<int64_t>(d0);
            inv_map[slot_base + 1] = static_cast<int64_t>(d1);
            inv_map[slot_base + 2] = static_cast<int64_t>(d2);
            inv_map[slot_base + 3] = static_cast<int64_t>(d3);
        } else {
            for (int32_t i = 1; i < top_k; ++i) {
                int32_t key = my_d[i];
                int32_t j = i - 1;
                while (j >= 0 && my_d[j] > key) {
                    my_d[j + 1] = my_d[j];
                    --j;
                }
                my_d[j + 1] = key;
            }
            for (int32_t k = 0; k < top_k; ++k) {
                inv_map[slot_base + k] = static_cast<int64_t>(my_d[k]);
            }
        }
    }
}

// =============================================================================
// 5. 1-Warp-Per-Token TopK + Softmax Router (0 Atomics, 0 B Spills)
// =============================================================================

template <typename T>
__global__ __launch_bounds__(128, 4)
void sm90_gptoss_topk_softmax_fwd_kernel(
    const T* __restrict__ logits,
    T* __restrict__ out_weights,
    int64_t* __restrict__ out_indices,
    int64_t n_rows,
    int32_t num_experts,
    int32_t top_k
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_cta;
    if (row >= n_rows) return;

    const T* row_ptr = logits + row * num_experts;
    float v0 = (lane < num_experts) ? load_t(row_ptr, lane) : -INFINITY;
    float v1 = (lane + 32 < num_experts) ? load_t(row_ptr, lane + 32) : -INFINITY;

    float my_top_v = -INFINITY;
    int32_t my_top_i = 0;

    for (int32_t k = 0; k < top_k; ++k) {
        float best_v = v0;
        int32_t best_i = lane;
        if (v1 > best_v) {
            best_v = v1;
            best_i = lane + 32;
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == k) {
            my_top_v = best_v;
            my_top_i = best_i;
        }
        if (lane == best_i) v0 = -INFINITY;
        if (lane + 32 == best_i) v1 = -INFINITY;
    }

    const float max_v = __shfl_sync(0xffffffffu, my_top_v, 0);
    float e = (lane < top_k) ? expf(my_top_v - max_v) : 0.0f;
    float sum_e = e;
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        sum_e += __shfl_xor_sync(0xffffffffu, sum_e, off);
    }
    const float inv_sum = 1.0f / sum_e;

    if (lane < top_k) {
        const int64_t out_off = row * top_k + lane;
        store_t(out_weights, out_off, e * inv_sum);
        out_indices[out_off] = static_cast<int64_t>(my_top_i);
    }
}

template <typename T_W, typename T_OUT>
__global__ __launch_bounds__(128, 4)
void sm90_gptoss_topk_softmax_bwd_kernel(
    const T_W* __restrict__ grad_weights,
    const T_W* __restrict__ weights,
    const int64_t* __restrict__ indices,
    T_OUT* __restrict__ grad_logits,
    int64_t n_rows,
    int32_t num_experts,
    int32_t top_k
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_cta;
    if (row >= n_rows) return;

    float w = 0.0f;
    float gw = 0.0f;
    int32_t idx = -1;
    if (lane < top_k) {
        const int64_t off = row * top_k + lane;
        w = load_t(weights, off);
        gw = load_t(grad_weights, off);
        idx = static_cast<int32_t>(indices[off]);
    }

    float dot = w * gw;
    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        dot += __shfl_xor_sync(0xffffffffu, dot, off);
    }
    const float dz = (lane < top_k) ? (w * (gw - dot)) : 0.0f;

    float out0 = 0.0f;
    float out1 = 0.0f;
    for (int32_t k = 0; k < top_k; ++k) {
        int32_t ek = __shfl_sync(0xffffffffu, idx, k);
        float dzk = __shfl_sync(0xffffffffu, dz, k);
        if (lane == ek) out0 += dzk;
        if (lane + 32 == ek) out1 += dzk;
    }

    T_OUT* gl_row = grad_logits + row * num_experts;
    if (lane < num_experts) store_t(gl_row, lane, out0);
    if (lane + 32 < num_experts) store_t(gl_row, lane + 32, out1);
}

// =============================================================================
// 6. Zero-Cat, Zero-OneHot, Zero-Atomic 1-Launch Router Aux Loss (Exact FP32)
// =============================================================================

template <typename T>
struct AuxLayerPtrs {
    const T* ptrs[64];
    int64_t n_layers;
    int64_t rows_per_layer;
};

template <typename T>
struct AuxLayerMutPtrs {
    T* ptrs[64];
    int64_t n_layers;
    int64_t rows_per_layer;
};

template <typename T, bool HAS_MASK>
__global__ __launch_bounds__(256, 2)
void sm90_gptoss_aux_loss_partial_kernel(
    AuxLayerPtrs<T> layers,
    const uint8_t* __restrict__ mask_u8,
    float* __restrict__ partial_p,
    float* __restrict__ partial_c,
    int64_t* __restrict__ partial_cnt,
    int32_t num_experts,
    int32_t top_k
) {
    constexpr int NUM_WARPS = 8;
    __shared__ float s_p[NUM_WARPS][64];
    __shared__ float s_c[NUM_WARPS][64];
    __shared__ int64_t s_cnt[NUM_WARPS];

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_rows = layers.n_layers * layers.rows_per_layer;
    const int64_t rows_per_layer = layers.rows_per_layer;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * NUM_WARPS;
    const int64_t start_row = static_cast<int64_t>(blockIdx.x) * NUM_WARPS + wid;

    float acc_p0 = 0.0f;
    float acc_p1 = 0.0f;
    float acc_c0 = 0.0f;
    float acc_c1 = 0.0f;
    int64_t local_valid = 0;

    for (int64_t grow = start_row; grow < total_rows; grow += stride) {
        const int64_t layer = grow / rows_per_layer;
        const int64_t tok = grow - layer * rows_per_layer;
        if constexpr (HAS_MASK) {
            if (mask_u8[tok] == 0) continue;
        }
        local_valid += 1;

        const T* row_ptr = layers.ptrs[layer] + tok * num_experts;
        const float z0 = (lane < num_experts) ? load_t(row_ptr, lane) : -INFINITY;
        const float z1 = (lane + 32 < num_experts) ? load_t(row_ptr, lane + 32) : -INFINITY;

        float m = fmaxf(z0, z1);
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }

        const float e0 = (lane < num_experts) ? expf(z0 - m) : 0.0f;
        const float e1 = (lane + 32 < num_experts) ? expf(z1 - m) : 0.0f;
        float sum_e = e0 + e1;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            sum_e += __shfl_xor_sync(0xffffffffu, sum_e, off);
        }
        const float inv_s = 1.0f / sum_e;
        const float p0 = e0 * inv_s;
        const float p1 = e1 * inv_s;

        acc_p0 += p0;
        acc_p1 += p1;

        float tp0 = (lane < num_experts) ? p0 : -1.0f;
        float tp1 = (lane + 32 < num_experts) ? p1 : -1.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            float bv = tp0;
            int32_t bi = lane;
            if (tp1 > bv) {
                bv = tp1;
                bi = lane + 32;
            }
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == bi) {
                acc_c0 += 1.0f;
                tp0 = -1.0f;
            }
            if (lane + 32 == bi) {
                acc_c1 += 1.0f;
                tp1 = -1.0f;
            }
        }
    }

    s_p[wid][lane] = acc_p0;
    s_p[wid][lane + 32] = acc_p1;
    s_c[wid][lane] = acc_c0;
    s_c[wid][lane + 32] = acc_c1;
    if (lane == 0) s_cnt[wid] = local_valid;
    __syncthreads();

    if (wid == 0) {
        float sp0 = 0.0f, sp1 = 0.0f, sc0 = 0.0f, sc1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            sp0 += s_p[w][lane];
            sp1 += s_p[w][lane + 32];
            sc0 += s_c[w][lane];
            sc1 += s_c[w][lane + 32];
        }
        const int64_t cta_off = static_cast<int64_t>(blockIdx.x) * num_experts;
        if (lane < num_experts) {
            partial_p[cta_off + lane] = sp0;
            partial_c[cta_off + lane] = sc0;
        }
        if (lane + 32 < num_experts) {
            partial_p[cta_off + lane + 32] = sp1;
            partial_c[cta_off + lane + 32] = sc1;
        }
        if (lane == 0) {
            int64_t c_tot = 0;
            #pragma unroll
            for (int w = 0; w < NUM_WARPS; ++w) c_tot += s_cnt[w];
            partial_cnt[blockIdx.x] = c_tot;
        }
    }
}

__global__ __launch_bounds__(64, 1)
void sm90_gptoss_aux_loss_finalize_kernel(
    const float* __restrict__ partial_p,
    const float* __restrict__ partial_c,
    const int64_t* __restrict__ partial_cnt,
    float* __restrict__ loss_out,
    float* __restrict__ coeff_out,
    int32_t n_ctas,
    int32_t num_experts
) {
    __shared__ double s_inv_n2;
    __shared__ float s_terms[64];

    const int tid = threadIdx.x;
    if (tid == 0) {
        int64_t n_valid = 0;
        for (int32_t b = 0; b < n_ctas; ++b) n_valid += partial_cnt[b];
        s_inv_n2 = (n_valid > 0)
            ? (static_cast<double>(num_experts) / (static_cast<double>(n_valid) * static_cast<double>(n_valid)))
            : 0.0;
    }
    __syncthreads();

    float term = 0.0f;
    if (tid < num_experts) {
        double p_sum = 0.0;
        double c_sum = 0.0;
        for (int32_t b = 0; b < n_ctas; ++b) {
            p_sum += static_cast<double>(partial_p[static_cast<int64_t>(b) * num_experts + tid]);
            c_sum += static_cast<double>(partial_c[static_cast<int64_t>(b) * num_experts + tid]);
        }
        const float coeff = static_cast<float>(c_sum * s_inv_n2);
        coeff_out[tid] = coeff;
        term = static_cast<float>(static_cast<double>(coeff) * p_sum);
    }
    s_terms[tid] = term;
    __syncthreads();

    if (tid == 0) {
        double total = 0.0;
        for (int32_t e = 0; e < num_experts; ++e) total += static_cast<double>(s_terms[e]);
        loss_out[0] = static_cast<float>(total);
    }
}

template <typename T, bool HAS_MASK>
__global__ __launch_bounds__(256, 2)
void sm90_gptoss_aux_loss_bwd_kernel(
    const float* __restrict__ grad_loss_ptr,
    const float* __restrict__ coeff_ptr,
    AuxLayerPtrs<T> layers,
    AuxLayerMutPtrs<T> d_layers,
    const uint8_t* __restrict__ mask_u8,
    int32_t num_experts
) {
    constexpr int NUM_WARPS = 8;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const float go = grad_loss_ptr[0];
    const float c0 = (lane < num_experts) ? coeff_ptr[lane] : 0.0f;
    const float c1 = (lane + 32 < num_experts) ? coeff_ptr[lane + 32] : 0.0f;

    const int64_t total_rows = layers.n_layers * layers.rows_per_layer;
    const int64_t rows_per_layer = layers.rows_per_layer;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * NUM_WARPS;
    const int64_t start_row = static_cast<int64_t>(blockIdx.x) * NUM_WARPS + wid;

    for (int64_t grow = start_row; grow < total_rows; grow += stride) {
        const int64_t layer = grow / rows_per_layer;
        const int64_t tok = grow - layer * rows_per_layer;
        T* d_row = d_layers.ptrs[layer] + tok * num_experts;
        if constexpr (HAS_MASK) {
            if (mask_u8[tok] == 0) {
                if (lane < num_experts) store_t(d_row, lane, 0.0f);
                if (lane + 32 < num_experts) store_t(d_row, lane + 32, 0.0f);
                continue;
            }
        }

        const T* row_ptr = layers.ptrs[layer] + tok * num_experts;
        const float z0 = (lane < num_experts) ? load_t(row_ptr, lane) : -INFINITY;
        const float z1 = (lane + 32 < num_experts) ? load_t(row_ptr, lane + 32) : -INFINITY;

        float m = fmaxf(z0, z1);
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }
        const float e0 = (lane < num_experts) ? expf(z0 - m) : 0.0f;
        const float e1 = (lane + 32 < num_experts) ? expf(z1 - m) : 0.0f;
        float sum_e = e0 + e1;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            sum_e += __shfl_xor_sync(0xffffffffu, sum_e, off);
        }
        const float inv_s = 1.0f / sum_e;
        const float p0 = e0 * inv_s;
        const float p1 = e1 * inv_s;

        float dot = p0 * c0 + p1 * c1;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }

        if (lane < num_experts) store_t(d_row, lane, go * p0 * (c0 - dot));
        if (lane + 32 < num_experts) store_t(d_row, lane + 32, go * p1 * (c1 - dot));
    }
}

}  // namespace gptoss_sm90

template <typename T> struct TypeTag { using type = T; };

torch::Tensor sm90_segmented_bias_bwd(
    torch::Tensor grad_sorted,
    torch::Tensor offs,
    int64_t num_experts,
    int64_t split_k,
    int64_t out_dtype_code
) {
    c10::cuda::CUDAGuard guard(grad_sorted.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor gc = grad_sorted.contiguous();
    torch::Tensor oc = offs.to(torch::kInt32).contiguous();
    int64_t n_cols = gc.size(1);
    int64_t sk = std::max<int64_t>(1, split_k);
    torch::Tensor buf = torch::empty({sk, num_experts, n_cols}, gc.options().dtype(torch::kFloat32));
    if (gc.scalar_type() == at::kBFloat16) {
        int64_t grid_y = ((n_cols & 7) == 0) ? (((n_cols >> 3) + 127) / 128) : ((n_cols + 127) / 128);
        dim3 grid(static_cast<unsigned>(num_experts), static_cast<unsigned>(std::max<int64_t>(1, grid_y)), static_cast<unsigned>(sk));
        gptoss_sm90::sm90_segmented_bias_bwd_kernel<__nv_bfloat16, float><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gc.data_ptr()),
            oc.data_ptr<int32_t>(), buf.data_ptr<float>(), n_cols, num_experts, sk
        );
    } else if (gc.scalar_type() == at::kHalf) {
        dim3 grid(static_cast<unsigned>(num_experts), static_cast<unsigned>((n_cols + 127) / 128), static_cast<unsigned>(sk));
        gptoss_sm90::sm90_segmented_bias_bwd_kernel<__half, float><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(gc.data_ptr()),
            oc.data_ptr<int32_t>(), buf.data_ptr<float>(), n_cols, num_experts, sk
        );
    } else {
        dim3 grid(static_cast<unsigned>(num_experts), static_cast<unsigned>((n_cols + 127) / 128), static_cast<unsigned>(sk));
        torch::Tensor gf = gc.to(torch::kFloat32);
        gptoss_sm90::sm90_segmented_bias_bwd_kernel<float, float><<<grid, 128, 0, stream>>>(
            gf.data_ptr<float>(), oc.data_ptr<int32_t>(), buf.data_ptr<float>(), n_cols, num_experts, sk
        );
    }
    torch::Tensor res = (sk == 1) ? buf.squeeze(0) : buf.sum(0);
    if (out_dtype_code == 1) return res.to(torch::kBFloat16);
    if (out_dtype_code == 2) return res.to(torch::kHalf);
    return res;
}

torch::Tensor sm90_interleaved_glu_fwd(
    torch::Tensor gate_up,
    torch::Tensor bias,
    torch::Tensor sorted_eids,
    double alpha,
    double limit,
    bool has_bias
) {
    c10::cuda::CUDAGuard guard(gate_up.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor gu = gate_up.contiguous();
    int64_t n_rows = gu.size(0);
    int64_t width = gu.size(1) / 2;
    torch::Tensor out = torch::empty({n_rows, width}, gu.options());
    if (n_rows == 0 || width == 0) return out;
    torch::Tensor b_c = has_bias ? bias.to(gu.scalar_type()).contiguous() : gu;
    torch::Tensor e_c = has_bias ? sorted_eids.to(torch::kInt32).contiguous() : torch::empty({1}, gu.options().dtype(torch::kInt32));
    float alpha_f = static_cast<float>(alpha);
    float neg_alpha_log2e = -alpha_f * gptoss_sm90::kLog2E;
    float limit_f = static_cast<float>(limit);

    if (gu.scalar_type() == at::kBFloat16) {
        int64_t tiles_y = std::max<int64_t>(1, (width + 511) / 512);
        dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>(tiles_y));
        if (has_bias) {
            gptoss_sm90::sm90_interleaved_glu_fwd_kernel<__nv_bfloat16, true><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(b_c.data_ptr()),
                e_c.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                n_rows, width, alpha_f, neg_alpha_log2e, limit_f
            );
        } else {
            gptoss_sm90::sm90_interleaved_glu_fwd_kernel<__nv_bfloat16, false><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(b_c.data_ptr()),
                e_c.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                n_rows, width, alpha_f, neg_alpha_log2e, limit_f
            );
        }
    } else {
        int64_t tiles_y = std::max<int64_t>(1, (width + 127) / 128);
        dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>(tiles_y));
        torch::Tensor guf = gu.to(torch::kFloat32);
        torch::Tensor bf = b_c.to(torch::kFloat32);
        torch::Tensor outf = torch::empty({n_rows, width}, gu.options().dtype(torch::kFloat32));
        if (has_bias) {
            gptoss_sm90::sm90_interleaved_glu_fwd_kernel<float, true><<<grid, 128, 0, stream>>>(
                guf.data_ptr<float>(), bf.data_ptr<float>(), e_c.data_ptr<int32_t>(), outf.data_ptr<float>(),
                n_rows, width, alpha_f, neg_alpha_log2e, limit_f
            );
        } else {
            gptoss_sm90::sm90_interleaved_glu_fwd_kernel<float, false><<<grid, 128, 0, stream>>>(
                guf.data_ptr<float>(), bf.data_ptr<float>(), e_c.data_ptr<int32_t>(), outf.data_ptr<float>(),
                n_rows, width, alpha_f, neg_alpha_log2e, limit_f
            );
        }
        out = outf.to(gu.scalar_type());
    }
    return out;
}

torch::Tensor sm90_interleaved_glu_bwd(
    torch::Tensor gate_up,
    torch::Tensor bias,
    torch::Tensor sorted_eids,
    torch::Tensor dout,
    double alpha,
    double limit,
    bool has_bias
) {
    c10::cuda::CUDAGuard guard(gate_up.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor gu = gate_up.contiguous();
    torch::Tensor doc = dout.contiguous();
    int64_t n_rows = gu.size(0);
    int64_t width = gu.size(1) / 2;
    torch::Tensor dgu = torch::empty_like(gu);
    if (n_rows == 0 || width == 0) return dgu;
    torch::Tensor b_c = has_bias ? bias.to(gu.scalar_type()).contiguous() : gu;
    torch::Tensor e_c = has_bias ? sorted_eids.to(torch::kInt32).contiguous() : torch::empty({1}, gu.options().dtype(torch::kInt32));
    float alpha_f = static_cast<float>(alpha);
    float neg_alpha_log2e = -alpha_f * gptoss_sm90::kLog2E;
    float limit_f = static_cast<float>(limit);

    if (gu.scalar_type() == at::kBFloat16) {
        int64_t tiles_y = std::max<int64_t>(1, (width + 511) / 512);
        dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>(tiles_y));
        if (has_bias) {
            gptoss_sm90::sm90_interleaved_glu_bwd_kernel<__nv_bfloat16, true><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(b_c.data_ptr()),
                e_c.data_ptr<int32_t>(),
                reinterpret_cast<const __nv_bfloat16*>(doc.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(dgu.data_ptr()),
                n_rows, width, alpha_f, neg_alpha_log2e, limit_f
            );
        } else {
            gptoss_sm90::sm90_interleaved_glu_bwd_kernel<__nv_bfloat16, false><<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(b_c.data_ptr()),
                e_c.data_ptr<int32_t>(),
                reinterpret_cast<const __nv_bfloat16*>(doc.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(dgu.data_ptr()),
                n_rows, width, alpha_f, neg_alpha_log2e, limit_f
            );
        }
    } else {
        int64_t tiles_y = std::max<int64_t>(1, (width + 127) / 128);
        dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>(tiles_y));
        torch::Tensor guf = gu.to(torch::kFloat32);
        torch::Tensor bf = b_c.to(torch::kFloat32);
        torch::Tensor dof = doc.to(torch::kFloat32);
        torch::Tensor dguf = torch::empty_like(guf);
        if (has_bias) {
            gptoss_sm90::sm90_interleaved_glu_bwd_kernel<float, true><<<grid, 128, 0, stream>>>(
                guf.data_ptr<float>(), bf.data_ptr<float>(), e_c.data_ptr<int32_t>(),
                dof.data_ptr<float>(), dguf.data_ptr<float>(),
                n_rows, width, alpha_f, neg_alpha_log2e, limit_f
            );
        } else {
            gptoss_sm90::sm90_interleaved_glu_bwd_kernel<float, false><<<grid, 128, 0, stream>>>(
                guf.data_ptr<float>(), bf.data_ptr<float>(), e_c.data_ptr<int32_t>(),
                dof.data_ptr<float>(), dguf.data_ptr<float>(),
                n_rows, width, alpha_f, neg_alpha_log2e, limit_f
            );
        }
        dgu = dguf.to(gu.scalar_type());
    }
    return dgu;
}

torch::Tensor sm90_interleaved_glu_fwd_grouped(
    torch::Tensor gate_up,
    torch::Tensor bias,
    torch::Tensor offs,
    double alpha,
    double limit
) {
    c10::cuda::CUDAGuard guard(gate_up.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor gu = gate_up.contiguous();
    torch::Tensor bc = bias.to(torch::kBFloat16).contiguous();
    torch::Tensor oc = offs.to(torch::kInt32).contiguous();
    const int64_t n_rows = gu.size(0);
    const int64_t width = gu.size(1) / 2;
    const int64_t num_experts = bc.size(0);
    torch::Tensor out = torch::empty({n_rows, width}, gu.options());
    if (n_rows == 0 || width == 0 || num_experts == 0) return out;

    const int64_t sk = (n_rows <= 4096) ? 2 : ((n_rows <= 32768) ? 4 : 8);
    const int64_t grid_y = std::max<int64_t>(1, ((width >> 2) + 127) / 128);
    dim3 grid(static_cast<unsigned>(num_experts), static_cast<unsigned>(grid_y), static_cast<unsigned>(sk));
    gptoss_sm90::sm90_interleaved_glu_fwd_grouped_bf16_kernel<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(bc.data_ptr()),
        oc.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        width, num_experts, sk, -static_cast<float>(alpha) * gptoss_sm90::kLog2E, static_cast<float>(limit)
    );
    return out;
}

std::vector<torch::Tensor> sm90_interleaved_glu_bwd_fused_dbias(
    torch::Tensor gate_up,
    torch::Tensor bias,
    torch::Tensor offs,
    torch::Tensor dout,
    double alpha,
    double limit,
    bool need_dbias,
    bool emit_glu_out,
    int64_t bias_dtype_code
) {
    c10::cuda::CUDAGuard guard(gate_up.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor gu = gate_up.contiguous();
    torch::Tensor doc = dout.contiguous();
    torch::Tensor bc = bias.to(torch::kBFloat16).contiguous();
    torch::Tensor oc = offs.to(torch::kInt32).contiguous();
    const int64_t n_rows = gu.size(0);
    const int64_t two_m = gu.size(1);
    const int64_t width = two_m / 2;
    const int64_t num_experts = bc.size(0);
    torch::Tensor dgu = torch::empty_like(gu);
    torch::Tensor glu_recomp = emit_glu_out
        ? torch::empty({n_rows, width}, gu.options())
        : torch::empty({1}, gu.options());
    at::ScalarType b_st = (bias_dtype_code == 1) ? at::kBFloat16 : ((bias_dtype_code == 2) ? at::kHalf : at::kFloat);
    if (n_rows == 0 || width == 0 || num_experts == 0) {
        torch::Tensor db_zero = need_dbias ? torch::zeros({num_experts, two_m}, gu.options().dtype(b_st)) : torch::empty({1}, gu.options());
        return {dgu, db_zero, glu_recomp};
    }

    const int64_t sk = (n_rows <= 4096) ? 2 : ((n_rows <= 32768) ? 4 : 8);
    const int64_t grid_y = std::max<int64_t>(1, ((width >> 2) + 127) / 128);
    dim3 grid(static_cast<unsigned>(num_experts), static_cast<unsigned>(grid_y), static_cast<unsigned>(sk));
    torch::Tensor db_part = need_dbias
        ? torch::empty({sk, num_experts, two_m}, gu.options().dtype(torch::kFloat32))
        : torch::empty({1}, gu.options().dtype(torch::kFloat32));
    const float alpha_f = static_cast<float>(alpha);
    const float neg_alpha_log2e = -alpha_f * gptoss_sm90::kLog2E;
    __nv_bfloat16* glu_ptr = emit_glu_out ? reinterpret_cast<__nv_bfloat16*>(glu_recomp.data_ptr()) : nullptr;

    if (need_dbias && emit_glu_out) {
        gptoss_sm90::sm90_interleaved_glu_bwd_fused_dbias_bf16_kernel<true, true><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(bc.data_ptr()),
            oc.data_ptr<int32_t>(),
            reinterpret_cast<const __nv_bfloat16*>(doc.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(dgu.data_ptr()),
            glu_ptr,
            db_part.data_ptr<float>(),
            width, num_experts, sk, alpha_f, neg_alpha_log2e, static_cast<float>(limit)
        );
        return {dgu, ((sk == 1) ? db_part.squeeze(0) : db_part.sum(0)).to(b_st), glu_recomp};
    } else if (need_dbias) {
        gptoss_sm90::sm90_interleaved_glu_bwd_fused_dbias_bf16_kernel<true, false><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(bc.data_ptr()),
            oc.data_ptr<int32_t>(),
            reinterpret_cast<const __nv_bfloat16*>(doc.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(dgu.data_ptr()),
            glu_ptr,
            db_part.data_ptr<float>(),
            width, num_experts, sk, alpha_f, neg_alpha_log2e, static_cast<float>(limit)
        );
        return {dgu, ((sk == 1) ? db_part.squeeze(0) : db_part.sum(0)).to(b_st), glu_recomp};
    } else if (emit_glu_out) {
        gptoss_sm90::sm90_interleaved_glu_bwd_fused_dbias_bf16_kernel<false, true><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(bc.data_ptr()),
            oc.data_ptr<int32_t>(),
            reinterpret_cast<const __nv_bfloat16*>(doc.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(dgu.data_ptr()),
            glu_ptr,
            db_part.data_ptr<float>(),
            width, num_experts, sk, alpha_f, neg_alpha_log2e, static_cast<float>(limit)
        );
        return {dgu, db_part, glu_recomp};
    }
    gptoss_sm90::sm90_interleaved_glu_bwd_fused_dbias_bf16_kernel<false, false><<<grid, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(bc.data_ptr()),
        oc.data_ptr<int32_t>(),
        reinterpret_cast<const __nv_bfloat16*>(doc.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dgu.data_ptr()),
        glu_ptr,
        db_part.data_ptr<float>(),
        width, num_experts, sk, alpha_f, neg_alpha_log2e, static_cast<float>(limit)
    );
    return {dgu, db_part, glu_recomp};
}

torch::Tensor sm90_gather_permute_fwd(
    torch::Tensor flat,
    torch::Tensor sorted_token_idx
) {
    c10::cuda::CUDAGuard guard(flat.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor fc = flat.contiguous();
    torch::Tensor idx_c = sorted_token_idx.to(torch::kInt64).contiguous();
    int64_t n_sorted = idx_c.size(0);
    int64_t hidden = fc.size(1);
    torch::Tensor out = torch::empty({n_sorted, hidden}, fc.options());
    if (n_sorted == 0 || hidden == 0) return out;
    if (fc.scalar_type() == at::kBFloat16) {
        gptoss_sm90::sm90_gather_permute_fwd_kernel<__nv_bfloat16><<<static_cast<unsigned>(n_sorted), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(fc.data_ptr()),
            idx_c.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            n_sorted, hidden
        );
    } else if (fc.scalar_type() == at::kFloat) {
        gptoss_sm90::sm90_gather_permute_fwd_kernel<float><<<static_cast<unsigned>(n_sorted), 128, 0, stream>>>(
            fc.data_ptr<float>(), idx_c.data_ptr<int64_t>(), out.data_ptr<float>(), n_sorted, hidden
        );
    } else {
        out = fc.index_select(0, idx_c);
    }
    return out;
}

torch::Tensor sm90_gather_reduce_fwd(
    torch::Tensor src,
    torch::Tensor weights,
    torch::Tensor bias,
    torch::Tensor sorted_eids,
    torch::Tensor inv_map,
    torch::Tensor residual,
    bool has_weight,
    bool has_bias,
    bool has_residual
) {
    c10::cuda::CUDAGuard guard(src.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor sc = src.contiguous();
    torch::Tensor inv_c = inv_map.to(torch::kInt64).contiguous();
    int64_t n_tokens = inv_c.size(0);
    int64_t top_k = inv_c.size(1);
    int64_t n_src = sc.size(0);
    int64_t hidden = sc.size(1);
    torch::Tensor out = torch::empty({n_tokens, hidden}, sc.options());
    if (n_tokens == 0 || hidden == 0) return out;
    torch::Tensor wf = has_weight ? weights.to(torch::kFloat32).contiguous() : torch::empty({1}, sc.options().dtype(torch::kFloat32));
    torch::Tensor bc = has_bias ? bias.to(sc.scalar_type()).contiguous() : sc;
    torch::Tensor ec = has_bias ? sorted_eids.to(torch::kInt32).contiguous() : torch::empty({1}, sc.options().dtype(torch::kInt32));
    torch::Tensor rc = has_residual ? residual.to(sc.scalar_type()).contiguous() : sc;

    auto launch_gr = [&](auto type_tag, dim3 grid, const auto* s_p, const auto* b_p, const auto* r_p, auto* o_p) {
        using T = typename decltype(type_tag)::type;
        const int mask = (has_weight ? 4 : 0) | (has_bias ? 2 : 0) | (has_residual ? 1 : 0);
        #define LAUNCH_GR_CASE(HW, HB, HR) \
            gptoss_sm90::sm90_gather_reduce_kernel<T, HW, HB, HR><<<grid, 128, 0, stream>>>( \
                s_p, wf.data_ptr<float>(), b_p, ec.data_ptr<int32_t>(), inv_c.data_ptr<int64_t>(), r_p, o_p, \
                n_tokens, n_src, top_k, hidden); \
            break
        switch (mask) {
            case 0: LAUNCH_GR_CASE(false, false, false);
            case 1: LAUNCH_GR_CASE(false, false, true);
            case 2: LAUNCH_GR_CASE(false, true,  false);
            case 3: LAUNCH_GR_CASE(false, true,  true);
            case 4: LAUNCH_GR_CASE(true,  false, false);
            case 5: LAUNCH_GR_CASE(true,  false, true);
            case 6: LAUNCH_GR_CASE(true,  true,  false);
            case 7: LAUNCH_GR_CASE(true,  true,  true);
        }
        #undef LAUNCH_GR_CASE
    };

    if (sc.scalar_type() == at::kBFloat16) {
        int64_t grid_y = ((hidden & 7) == 0) ? (((hidden >> 3) + 127) / 128) : ((hidden + 127) / 128);
        dim3 grid(static_cast<unsigned>(n_tokens), static_cast<unsigned>(std::max<int64_t>(1, grid_y)));
        launch_gr(
            TypeTag<__nv_bfloat16>{}, grid,
            reinterpret_cast<const __nv_bfloat16*>(sc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(bc.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(rc.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr())
        );
    } else {
        dim3 grid(static_cast<unsigned>(n_tokens), static_cast<unsigned>((hidden + 127) / 128));
        torch::Tensor sf = sc.to(torch::kFloat32);
        torch::Tensor bf = bc.to(torch::kFloat32);
        torch::Tensor rf = rc.to(torch::kFloat32);
        torch::Tensor outf = torch::empty({n_tokens, hidden}, sc.options().dtype(torch::kFloat32));
        launch_gr(TypeTag<float>{}, grid, sf.data_ptr<float>(), bf.data_ptr<float>(), rf.data_ptr<float>(), outf.data_ptr<float>());
        out = outf.to(sc.scalar_type());
    }
    return out;
}

std::vector<torch::Tensor> sm90_weighted_unpermute_bwd(
    torch::Tensor grad_out,
    torch::Tensor expert_out,
    torch::Tensor bias,
    torch::Tensor sorted_weights,
    torch::Tensor sorted_token_idx,
    torch::Tensor sorted_eids,
    bool has_bias,
    bool need_exp,
    bool need_w
) {
    c10::cuda::CUDAGuard guard(grad_out.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor go = (grad_out.stride(-1) == 1) ? grad_out : grad_out.contiguous();
    torch::Tensor st_idx = sorted_token_idx.to(torch::kInt64).contiguous();
    int64_t n_sorted = st_idx.size(0);
    int64_t hidden = go.size(1);
    int64_t go_stride = go.stride(0);

    torch::Tensor grad_exp = need_exp ? torch::empty({n_sorted, hidden}, go.options()) : torch::empty({1}, go.options());
    torch::Tensor grad_w = need_w ? torch::empty({n_sorted}, go.options().dtype(torch::kFloat32)) : torch::empty({1}, go.options().dtype(torch::kFloat32));
    if (n_sorted == 0 || hidden == 0) return {grad_exp, grad_w.to(sorted_weights.scalar_type())};

    torch::Tensor wf = sorted_weights.to(torch::kFloat32).contiguous();
    torch::Tensor ec = has_bias ? sorted_eids.to(torch::kInt32).contiguous() : torch::empty({1}, go.options().dtype(torch::kInt32));
    torch::Tensor exp_c = need_w ? expert_out.to(go.scalar_type()).contiguous() : go;
    torch::Tensor b_c = (has_bias && need_w) ? bias.to(go.scalar_type()).contiguous() : go;

    auto launch_wu = [&](auto type_tag, const auto* go_p, const auto* exp_p, const auto* b_p, auto* ge_p, int64_t gs) {
        using T = typename decltype(type_tag)::type;
        unsigned g = static_cast<unsigned>(n_sorted);
        int mode = (has_bias ? 4 : 0) | (need_exp ? 2 : 0) | (need_w ? 1 : 0);
        #define LAUNCH_WU_CASE(HB, NE, NW) \
            gptoss_sm90::sm90_weighted_unpermute_bwd_kernel<T, HB, NE, NW><<<g, 128, 0, stream>>>( \
                go_p, exp_p, b_p, wf.data_ptr<float>(), st_idx.data_ptr<int64_t>(), ec.data_ptr<int32_t>(), \
                ge_p, grad_w.data_ptr<float>(), n_sorted, hidden, gs); \
            break
        switch (mode) {
            case 7: LAUNCH_WU_CASE(true,  true,  true);
            case 6: LAUNCH_WU_CASE(true,  true,  false);
            case 5: LAUNCH_WU_CASE(true,  false, true);
            case 3: LAUNCH_WU_CASE(false, true,  true);
            case 2: LAUNCH_WU_CASE(false, true,  false);
            case 1: LAUNCH_WU_CASE(false, false, true);
            default: break;
        }
        #undef LAUNCH_WU_CASE
    };

    if (go.scalar_type() == at::kBFloat16) {
        launch_wu(
            TypeTag<__nv_bfloat16>{},
            reinterpret_cast<const __nv_bfloat16*>(go.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(exp_c.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(b_c.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(grad_exp.data_ptr()), go_stride
        );
    } else {
        torch::Tensor gof = go.to(torch::kFloat32).contiguous();
        torch::Tensor expf = need_w ? exp_c.to(torch::kFloat32).contiguous() : gof;
        torch::Tensor bf = (has_bias && need_w) ? b_c.to(torch::kFloat32).contiguous() : gof;
        torch::Tensor gef = need_exp ? torch::empty({n_sorted, hidden}, gof.options()) : torch::empty({1}, gof.options());
        launch_wu(TypeTag<float>{}, gof.data_ptr<float>(), expf.data_ptr<float>(), bf.data_ptr<float>(), gef.data_ptr<float>(), hidden);
        if (need_exp) grad_exp = gef.to(go.scalar_type());
    }
    return {grad_exp, grad_w.to(sorted_weights.scalar_type())};
}

std::vector<torch::Tensor> sm90_weighted_unpermute_bwd_fused_dbias(
    torch::Tensor grad_out,
    torch::Tensor expert_out,
    torch::Tensor bias,
    torch::Tensor sorted_weights,
    torch::Tensor sorted_token_idx,
    torch::Tensor offs,
    bool need_exp,
    bool need_w,
    bool need_bias,
    int64_t bias_dtype_code
) {
    c10::cuda::CUDAGuard guard(grad_out.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor go = (grad_out.stride(-1) == 1) ? grad_out : grad_out.contiguous();
    torch::Tensor st_idx = sorted_token_idx.to(torch::kInt64).contiguous();
    torch::Tensor oc = offs.to(torch::kInt32).contiguous();
    torch::Tensor bc = bias.to(torch::kBFloat16).contiguous();
    const int64_t n_sorted = st_idx.size(0);
    const int64_t hidden = go.size(1);
    const int64_t go_stride = go.stride(0);
    const int64_t num_experts = bc.size(0);
    at::ScalarType b_st = (bias_dtype_code == 1) ? at::kBFloat16 : ((bias_dtype_code == 2) ? at::kHalf : at::kFloat);

    torch::Tensor grad_exp = need_exp ? torch::empty({n_sorted, hidden}, go.options()) : torch::empty({1}, go.options());
    torch::Tensor grad_w = need_w ? torch::empty({n_sorted}, go.options().dtype(torch::kFloat32)) : torch::empty({1}, go.options().dtype(torch::kFloat32));
    if (n_sorted == 0 || hidden == 0 || num_experts == 0) {
        torch::Tensor gb = need_bias ? torch::zeros({num_experts, hidden}, go.options().dtype(b_st)) : torch::empty({1}, go.options());
        return {grad_exp, grad_w.to(sorted_weights.scalar_type()), gb};
    }

    torch::Tensor wf = sorted_weights.to(torch::kFloat32).contiguous();
    torch::Tensor exp_c = need_w ? expert_out.to(torch::kBFloat16).contiguous() : go;
    const int64_t sk = (n_sorted <= 4096) ? 4 : ((n_sorted <= 32768) ? 8 : 16);
    torch::Tensor db_part = need_bias
        ? torch::empty({sk, num_experts, hidden}, go.options().dtype(torch::kFloat32))
        : torch::empty({1}, go.options().dtype(torch::kFloat32));

    dim3 grid(static_cast<unsigned>(num_experts), static_cast<unsigned>(sk));
    const int mode = (need_exp ? 4 : 0) | (need_w ? 2 : 0) | (need_bias ? 1 : 0);
    #define LAUNCH_WUF_CASE(NE, NW, NB) \
        gptoss_sm90::sm90_weighted_unpermute_bwd_fused_dbias_bf16_kernel<NE, NW, NB><<<grid, 384, 0, stream>>>( \
            reinterpret_cast<const __nv_bfloat16*>(go.data_ptr()), \
            reinterpret_cast<const __nv_bfloat16*>(exp_c.data_ptr()), \
            reinterpret_cast<const __nv_bfloat16*>(bc.data_ptr()), \
            wf.data_ptr<float>(), st_idx.data_ptr<int64_t>(), oc.data_ptr<int32_t>(), \
            reinterpret_cast<__nv_bfloat16*>(grad_exp.data_ptr()), \
            grad_w.data_ptr<float>(), db_part.data_ptr<float>(), \
            hidden, go_stride, num_experts, sk); \
        break
    switch (mode) {
        case 7: LAUNCH_WUF_CASE(true,  true,  true);
        case 6: LAUNCH_WUF_CASE(true,  true,  false);
        case 5: LAUNCH_WUF_CASE(true,  false, true);
        case 4: LAUNCH_WUF_CASE(true,  false, false);
        case 3: LAUNCH_WUF_CASE(false, true,  true);
        case 2: LAUNCH_WUF_CASE(false, true,  false);
        case 1: LAUNCH_WUF_CASE(false, false, true);
        default: break;
    }
    #undef LAUNCH_WUF_CASE

    torch::Tensor grad_bias = need_bias ? ((sk == 1) ? db_part.squeeze(0) : db_part.sum(0)).to(b_st) : db_part;
    return {grad_exp, grad_w.to(sorted_weights.scalar_type()), grad_bias};
}

std::vector<torch::Tensor> sm90_route_sort_counting_cuda(
    torch::Tensor experts,
    torch::Tensor weights,
    int64_t num_local_experts,
    int64_t n_valid
) {
    c10::cuda::CUDAGuard guard(experts.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor e_c = experts.contiguous();
    torch::Tensor w_c = weights.contiguous();
    const int64_t n_rows = e_c.size(0);
    const int32_t top_k = static_cast<int32_t>(e_c.size(1));
    const int32_t n_exp = static_cast<int32_t>(num_local_experts);
    const int32_t n_val = static_cast<int32_t>(n_valid);
    TORCH_CHECK(n_exp >= 1 && n_exp <= gptoss_sm90::kRouteSortMaxExperts, "sm90_route_sort_counting requires E <= 64");
    TORCH_CHECK(top_k >= 1 && top_k <= gptoss_sm90::kRouteSortMaxTopK, "sm90_route_sort_counting requires top_k <= 16");

    auto i32_opts = e_c.options().dtype(torch::kInt32);
    auto i64_opts = e_c.options().dtype(torch::kLong);
    torch::Tensor offs = torch::zeros({n_exp}, i32_opts);
    torch::Tensor ok = torch::ones({1}, i32_opts).to(torch::kBool).squeeze(0);
    torch::Tensor sorted_token_idx = torch::empty({n_valid}, i64_opts);
    torch::Tensor sorted_weights = torch::empty({n_valid}, w_c.options());
    torch::Tensor sorted_expert_ids = torch::empty({n_valid}, e_c.options());
    torch::Tensor inv_map = torch::empty({n_rows, top_k}, i64_opts);
    torch::Tensor dest = torch::empty({n_rows * top_k}, i32_opts);

    if (n_rows == 0) {
        if (n_valid != 0) ok.fill_(false);
        return {sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, dest, ok};
    }

    const int64_t n_blocks = (n_rows + gptoss_sm90::kRouteSortBlockRows - 1) / gptoss_sm90::kRouteSortBlockRows;
    torch::Tensor hist = torch::empty({n_blocks, n_exp}, i32_opts);
    torch::Tensor block_base = torch::empty({n_blocks, n_exp}, i32_opts);
    torch::Tensor ok_i32 = torch::empty({1}, i32_opts);

    if (e_c.scalar_type() == at::kLong) {
        gptoss_sm90::sm90_route_hist_kernel<int64_t><<<static_cast<unsigned>(n_blocks), gptoss_sm90::kRouteSortBlockRows, 0, stream>>>(
            e_c.data_ptr<int64_t>(), hist.data_ptr<int32_t>(), n_rows, top_k, n_exp
        );
    } else {
        torch::Tensor e32 = e_c.to(torch::kInt32).contiguous();
        gptoss_sm90::sm90_route_hist_kernel<int32_t><<<static_cast<unsigned>(n_blocks), gptoss_sm90::kRouteSortBlockRows, 0, stream>>>(
            e32.data_ptr<int32_t>(), hist.data_ptr<int32_t>(), n_rows, top_k, n_exp
        );
    }
    gptoss_sm90::sm90_route_scan_kernel<<<1, 64, 0, stream>>>(
        hist.data_ptr<int32_t>(), offs.data_ptr<int32_t>(), block_base.data_ptr<int32_t>(),
        ok_i32.data_ptr<int32_t>(), n_blocks, n_exp, n_val
    );
    ok = ok_i32.squeeze(0).ne(0);

    auto launch_place = [&](auto e_tag, auto w_tag, const auto* ep, const auto* wp, auto* swp, auto* sep) {
        using E_T = typename decltype(e_tag)::type;
        using W_T = typename decltype(w_tag)::type;
        gptoss_sm90::sm90_route_place_kernel<E_T, W_T><<<static_cast<unsigned>(n_blocks), gptoss_sm90::kRouteSortBlockRows, 0, stream>>>(
            ep, wp, block_base.data_ptr<int32_t>(), dest.data_ptr<int32_t>(),
            sorted_token_idx.data_ptr<int64_t>(), swp, sep, inv_map.data_ptr<int64_t>(),
            n_rows, top_k, n_exp, n_val
        );
    };

    if (e_c.scalar_type() == at::kLong && w_c.scalar_type() == at::kFloat) {
        launch_place(TypeTag<int64_t>{}, TypeTag<float>{}, e_c.data_ptr<int64_t>(), w_c.data_ptr<float>(), sorted_weights.data_ptr<float>(), sorted_expert_ids.data_ptr<int64_t>());
    } else if (e_c.scalar_type() == at::kLong && w_c.scalar_type() == at::kBFloat16) {
        launch_place(TypeTag<int64_t>{}, TypeTag<__nv_bfloat16>{}, e_c.data_ptr<int64_t>(), reinterpret_cast<const __nv_bfloat16*>(w_c.data_ptr()), reinterpret_cast<__nv_bfloat16*>(sorted_weights.data_ptr()), sorted_expert_ids.data_ptr<int64_t>());
    } else if (e_c.scalar_type() == at::kInt && w_c.scalar_type() == at::kFloat) {
        launch_place(TypeTag<int32_t>{}, TypeTag<float>{}, e_c.data_ptr<int32_t>(), w_c.data_ptr<float>(), sorted_weights.data_ptr<float>(), sorted_expert_ids.data_ptr<int32_t>());
    } else {
        torch::Tensor e64 = e_c.to(torch::kLong).contiguous();
        torch::Tensor wf = w_c.to(torch::kFloat32).contiguous();
        torch::Tensor swf = torch::empty({n_valid}, wf.options());
        torch::Tensor se64 = torch::empty({n_valid}, i64_opts);
        launch_place(TypeTag<int64_t>{}, TypeTag<float>{}, e64.data_ptr<int64_t>(), wf.data_ptr<float>(), swf.data_ptr<float>(), se64.data_ptr<int64_t>());
        sorted_weights = swf.to(w_c.scalar_type());
        sorted_expert_ids = se64.to(e_c.scalar_type());
    }
    return {sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, dest, ok};
}

std::vector<torch::Tensor> sm90_gptoss_topk_softmax_fwd(torch::Tensor logits, int64_t top_k) {
    c10::cuda::CUDAGuard guard(logits.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor lc = logits.contiguous();
    const int64_t n_rows = lc.size(0);
    const int32_t num_experts = static_cast<int32_t>(lc.size(1));
    const int32_t tk = static_cast<int32_t>(top_k);
    TORCH_CHECK(num_experts >= 1 && num_experts <= 64, "sm90_gptoss_topk_softmax requires 1 <= E <= 64");
    TORCH_CHECK(tk >= 1 && tk <= 8 && tk <= num_experts, "sm90_gptoss_topk_softmax requires 1 <= top_k <= min(8, E)");

    torch::Tensor out_w = torch::empty({n_rows, top_k}, lc.options());
    torch::Tensor out_i = torch::empty({n_rows, top_k}, lc.options().dtype(torch::kLong));
    if (n_rows == 0) return {out_w, out_i};

    const int64_t grid = (n_rows + 3) / 4;
    if (lc.scalar_type() == at::kBFloat16) {
        gptoss_sm90::sm90_gptoss_topk_softmax_fwd_kernel<__nv_bfloat16><<<static_cast<unsigned>(grid), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out_w.data_ptr()),
            out_i.data_ptr<int64_t>(), n_rows, num_experts, tk
        );
    } else if (lc.scalar_type() == at::kHalf) {
        gptoss_sm90::sm90_gptoss_topk_softmax_fwd_kernel<__half><<<static_cast<unsigned>(grid), 128, 0, stream>>>(
            reinterpret_cast<const __half*>(lc.data_ptr()),
            reinterpret_cast<__half*>(out_w.data_ptr()),
            out_i.data_ptr<int64_t>(), n_rows, num_experts, tk
        );
    } else {
        torch::Tensor lf = lc.to(torch::kFloat32);
        torch::Tensor wf = torch::empty({n_rows, top_k}, lc.options().dtype(torch::kFloat32));
        gptoss_sm90::sm90_gptoss_topk_softmax_fwd_kernel<float><<<static_cast<unsigned>(grid), 128, 0, stream>>>(
            lf.data_ptr<float>(), wf.data_ptr<float>(), out_i.data_ptr<int64_t>(), n_rows, num_experts, tk
        );
        out_w = wf.to(lc.scalar_type());
    }
    return {out_w, out_i};
}

torch::Tensor sm90_gptoss_topk_softmax_bwd(
    torch::Tensor grad_weights,
    torch::Tensor weights,
    torch::Tensor indices,
    int64_t num_experts,
    int64_t out_dtype_code
) {
    c10::cuda::CUDAGuard guard(grad_weights.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor gw = grad_weights.contiguous();
    torch::Tensor wc = weights.to(gw.scalar_type()).contiguous();
    torch::Tensor ic = indices.to(torch::kLong).contiguous();
    const int64_t n_rows = gw.size(0);
    const int32_t tk = static_cast<int32_t>(gw.size(1));
    const int32_t E = static_cast<int32_t>(num_experts);

    at::ScalarType out_st = (out_dtype_code == 1) ? at::kBFloat16 : ((out_dtype_code == 2) ? at::kHalf : at::kFloat);
    torch::Tensor grad_logits = torch::empty({n_rows, num_experts}, gw.options().dtype(out_st));
    if (n_rows == 0) return grad_logits;

    const int64_t grid = (n_rows + 3) / 4;
    if (gw.scalar_type() == at::kBFloat16 && out_st == at::kBFloat16) {
        gptoss_sm90::sm90_gptoss_topk_softmax_bwd_kernel<__nv_bfloat16, __nv_bfloat16><<<static_cast<unsigned>(grid), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(gw.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()),
            ic.data_ptr<int64_t>(), reinterpret_cast<__nv_bfloat16*>(grad_logits.data_ptr()), n_rows, E, tk
        );
    } else if (gw.scalar_type() == at::kFloat && out_st == at::kBFloat16) {
        gptoss_sm90::sm90_gptoss_topk_softmax_bwd_kernel<float, __nv_bfloat16><<<static_cast<unsigned>(grid), 128, 0, stream>>>(
            gw.data_ptr<float>(), wc.data_ptr<float>(), ic.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(grad_logits.data_ptr()), n_rows, E, tk
        );
    } else if (gw.scalar_type() == at::kFloat && out_st == at::kFloat) {
        gptoss_sm90::sm90_gptoss_topk_softmax_bwd_kernel<float, float><<<static_cast<unsigned>(grid), 128, 0, stream>>>(
            gw.data_ptr<float>(), wc.data_ptr<float>(), ic.data_ptr<int64_t>(), grad_logits.data_ptr<float>(), n_rows, E, tk
        );
    } else {
        torch::Tensor gwf = gw.to(torch::kFloat32);
        torch::Tensor wf = wc.to(torch::kFloat32);
        torch::Tensor glf = torch::empty({n_rows, num_experts}, gw.options().dtype(torch::kFloat32));
        gptoss_sm90::sm90_gptoss_topk_softmax_bwd_kernel<float, float><<<static_cast<unsigned>(grid), 128, 0, stream>>>(
            gwf.data_ptr<float>(), wf.data_ptr<float>(), ic.data_ptr<int64_t>(), glf.data_ptr<float>(), n_rows, E, tk
        );
        grad_logits = glf.to(out_st);
    }
    return grad_logits;
}

std::vector<torch::Tensor> sm90_gptoss_aux_loss_fwd(
    std::vector<torch::Tensor> gate_logits,
    int64_t top_k,
    torch::Tensor mask_u8,
    bool has_mask
) {
    const int64_t n_layers = static_cast<int64_t>(gate_logits.size());
    TORCH_CHECK(n_layers >= 1 && n_layers <= 64, "sm90_gptoss_aux_loss requires 1 <= n_layers <= 64");
    c10::cuda::CUDAGuard guard(gate_logits[0].device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    std::vector<torch::Tensor> contigs;
    contigs.reserve(n_layers);
    const auto st = gate_logits[0].scalar_type();
    const int64_t rows_per_layer = gate_logits[0].size(0);
    const int32_t E = static_cast<int32_t>(gate_logits[0].size(1));
    const int32_t tk = static_cast<int32_t>(top_k);
    TORCH_CHECK(E >= 1 && E <= 64 && tk >= 1 && tk <= E, "sm90_gptoss_aux_loss requires 1 <= top_k <= E <= 64");

    for (int64_t i = 0; i < n_layers; ++i) {
        TORCH_CHECK(gate_logits[i].size(0) == rows_per_layer && gate_logits[i].size(1) == E, "aux_loss layer shape mismatch");
        contigs.push_back(gate_logits[i].to(st).contiguous());
    }
    torch::Tensor mc = has_mask ? mask_u8.to(torch::kUInt8).contiguous() : torch::empty({1}, contigs[0].options().dtype(torch::kUInt8));
    const uint8_t* m_ptr = has_mask ? mc.data_ptr<uint8_t>() : nullptr;

    auto f32_opts = contigs[0].options().dtype(torch::kFloat32);
    auto i64_opts = contigs[0].options().dtype(torch::kLong);
    torch::Tensor loss_out = torch::zeros({1}, f32_opts);
    torch::Tensor coeff_out = torch::zeros({E}, f32_opts);
    const int64_t total_rows = n_layers * rows_per_layer;
    if (total_rows == 0) return {loss_out.squeeze(0), coeff_out};

    const int32_t n_ctas = static_cast<int32_t>(std::min<int64_t>(132, std::max<int64_t>(1, (total_rows + 7) / 8)));
    torch::Tensor partial_p = torch::empty({n_ctas, E}, f32_opts);
    torch::Tensor partial_c = torch::empty({n_ctas, E}, f32_opts);
    torch::Tensor partial_cnt = torch::empty({n_ctas}, i64_opts);

    if (st == at::kBFloat16) {
        gptoss_sm90::AuxLayerPtrs<__nv_bfloat16> lp{};
        lp.n_layers = n_layers;
        lp.rows_per_layer = rows_per_layer;
        for (int64_t i = 0; i < n_layers; ++i) lp.ptrs[i] = reinterpret_cast<const __nv_bfloat16*>(contigs[i].data_ptr());
        if (has_mask) {
            gptoss_sm90::sm90_gptoss_aux_loss_partial_kernel<__nv_bfloat16, true><<<n_ctas, 256, 0, stream>>>(
                lp, m_ptr, partial_p.data_ptr<float>(), partial_c.data_ptr<float>(), partial_cnt.data_ptr<int64_t>(), E, tk);
        } else {
            gptoss_sm90::sm90_gptoss_aux_loss_partial_kernel<__nv_bfloat16, false><<<n_ctas, 256, 0, stream>>>(
                lp, m_ptr, partial_p.data_ptr<float>(), partial_c.data_ptr<float>(), partial_cnt.data_ptr<int64_t>(), E, tk);
        }
    } else {
        std::vector<torch::Tensor> f32s;
        f32s.reserve(n_layers);
        gptoss_sm90::AuxLayerPtrs<float> lp{};
        lp.n_layers = n_layers;
        lp.rows_per_layer = rows_per_layer;
        for (int64_t i = 0; i < n_layers; ++i) {
            f32s.push_back(contigs[i].to(torch::kFloat32).contiguous());
            lp.ptrs[i] = f32s[i].data_ptr<float>();
        }
        if (has_mask) {
            gptoss_sm90::sm90_gptoss_aux_loss_partial_kernel<float, true><<<n_ctas, 256, 0, stream>>>(
                lp, m_ptr, partial_p.data_ptr<float>(), partial_c.data_ptr<float>(), partial_cnt.data_ptr<int64_t>(), E, tk);
        } else {
            gptoss_sm90::sm90_gptoss_aux_loss_partial_kernel<float, false><<<n_ctas, 256, 0, stream>>>(
                lp, m_ptr, partial_p.data_ptr<float>(), partial_c.data_ptr<float>(), partial_cnt.data_ptr<int64_t>(), E, tk);
        }
    }

    gptoss_sm90::sm90_gptoss_aux_loss_finalize_kernel<<<1, 64, 0, stream>>>(
        partial_p.data_ptr<float>(), partial_c.data_ptr<float>(), partial_cnt.data_ptr<int64_t>(),
        loss_out.data_ptr<float>(), coeff_out.data_ptr<float>(), n_ctas, E
    );
    return {loss_out.squeeze(0), coeff_out};
}

std::vector<torch::Tensor> sm90_gptoss_aux_loss_bwd(
    torch::Tensor grad_loss,
    torch::Tensor coeff,
    std::vector<torch::Tensor> gate_logits,
    torch::Tensor mask_u8,
    bool has_mask
) {
    const int64_t n_layers = static_cast<int64_t>(gate_logits.size());
    TORCH_CHECK(n_layers >= 1 && n_layers <= 64, "sm90_gptoss_aux_loss_bwd requires 1 <= n_layers <= 64");
    c10::cuda::CUDAGuard guard(gate_logits[0].device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const auto st = gate_logits[0].scalar_type();
    const int64_t rows_per_layer = gate_logits[0].size(0);
    const int32_t E = static_cast<int32_t>(gate_logits[0].size(1));
    std::vector<torch::Tensor> contigs;
    std::vector<torch::Tensor> grads;
    contigs.reserve(n_layers);
    grads.reserve(n_layers);
    for (int64_t i = 0; i < n_layers; ++i) {
        contigs.push_back(gate_logits[i].to(st).contiguous());
        grads.push_back(torch::empty_like(contigs[i]));
    }
    const int64_t total_rows = n_layers * rows_per_layer;
    if (total_rows == 0) return grads;

    torch::Tensor gl_f = grad_loss.to(contigs[0].device(), torch::kFloat32).contiguous();
    torch::Tensor cf_f = coeff.to(contigs[0].device(), torch::kFloat32).contiguous();
    torch::Tensor mc = has_mask ? mask_u8.to(torch::kUInt8).contiguous() : torch::empty({1}, contigs[0].options().dtype(torch::kUInt8));
    const uint8_t* m_ptr = has_mask ? mc.data_ptr<uint8_t>() : nullptr;
    const int32_t n_ctas = static_cast<int32_t>(std::min<int64_t>(264, std::max<int64_t>(1, (total_rows + 7) / 8)));

    if (st == at::kBFloat16) {
        gptoss_sm90::AuxLayerPtrs<__nv_bfloat16> lp{};
        gptoss_sm90::AuxLayerMutPtrs<__nv_bfloat16> dp{};
        lp.n_layers = n_layers;
        lp.rows_per_layer = rows_per_layer;
        dp.n_layers = n_layers;
        dp.rows_per_layer = rows_per_layer;
        for (int64_t i = 0; i < n_layers; ++i) {
            lp.ptrs[i] = reinterpret_cast<const __nv_bfloat16*>(contigs[i].data_ptr());
            dp.ptrs[i] = reinterpret_cast<__nv_bfloat16*>(grads[i].data_ptr());
        }
        if (has_mask) {
            gptoss_sm90::sm90_gptoss_aux_loss_bwd_kernel<__nv_bfloat16, true><<<n_ctas, 256, 0, stream>>>(
                gl_f.data_ptr<float>(), cf_f.data_ptr<float>(), lp, dp, m_ptr, E);
        } else {
            gptoss_sm90::sm90_gptoss_aux_loss_bwd_kernel<__nv_bfloat16, false><<<n_ctas, 256, 0, stream>>>(
                gl_f.data_ptr<float>(), cf_f.data_ptr<float>(), lp, dp, m_ptr, E);
        }
    } else {
        std::vector<torch::Tensor> f32s, gf32s;
        f32s.reserve(n_layers);
        gf32s.reserve(n_layers);
        gptoss_sm90::AuxLayerPtrs<float> lp{};
        gptoss_sm90::AuxLayerMutPtrs<float> dp{};
        lp.n_layers = n_layers;
        lp.rows_per_layer = rows_per_layer;
        dp.n_layers = n_layers;
        dp.rows_per_layer = rows_per_layer;
        for (int64_t i = 0; i < n_layers; ++i) {
            f32s.push_back(contigs[i].to(torch::kFloat32).contiguous());
            gf32s.push_back(torch::empty_like(f32s[i]));
            lp.ptrs[i] = f32s[i].data_ptr<float>();
            dp.ptrs[i] = gf32s[i].data_ptr<float>();
        }
        if (has_mask) {
            gptoss_sm90::sm90_gptoss_aux_loss_bwd_kernel<float, true><<<n_ctas, 256, 0, stream>>>(
                gl_f.data_ptr<float>(), cf_f.data_ptr<float>(), lp, dp, m_ptr, E);
        } else {
            gptoss_sm90::sm90_gptoss_aux_loss_bwd_kernel<float, false><<<n_ctas, 256, 0, stream>>>(
                gl_f.data_ptr<float>(), cf_f.data_ptr<float>(), lp, dp, m_ptr, E);
        }
        for (int64_t i = 0; i < n_layers; ++i) grads[i] = gf32s[i].to(st);
    }
    return grads;
}

namespace gptoss_sm90 {

template <typename T>
__global__ __launch_bounds__(128, 4)
void sm90_live_sink_rescale_fwd_kernel(
    const T* __restrict__ O_in,
    const float* __restrict__ LSE_in,
    const float* __restrict__ Sinks_f32,
    T* __restrict__ O_out,
    float* __restrict__ LSE_out,
    int64_t B, int64_t S, int64_t H_q, int64_t D,
    bool lse_is_varlen
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_heads = B * S * H_q;
    const int64_t warps_per_grid = static_cast<int64_t>(gridDim.x) * 4;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 4 + wid; idx < total_heads; idx += warps_per_grid) {
        const int64_t h = idx % H_q;
        const int64_t bs = idx / H_q;
        const int64_t s = bs % S;
        const int64_t b = bs / S;
        const int64_t lse_idx = lse_is_varlen ? (h * S + s) : ((b * H_q + h) * S + s);
        const float lse0 = LSE_in[lse_idx];
        const float sh = Sinks_f32[h];
        float lse_sink, gate;
        if (lse0 == -INFINITY) {
            lse_sink = sh;
            gate = 0.0f;
        } else {
            const float m = (lse0 > sh) ? lse0 : sh;
            lse_sink = m + log1pf(expf(-fabsf(lse0 - sh)));
            gate = expf(lse0 - lse_sink);
        }
        if (lane == 0) LSE_out[lse_idx] = lse_sink;
        const T* src = O_in + idx * D;
        T* dst = O_out + idx * D;
        for (int64_t d = lane; d < D; d += 32) {
            store_t(dst, d, load_t(src, d) * gate);
        }
    }
}

template <typename T>
__global__ __launch_bounds__(256, 4)
void sm90_live_sink_grad_bwd_kernel(
    const T* __restrict__ dO,
    const T* __restrict__ O_sink,
    const float* __restrict__ LSE_sink,
    const float* __restrict__ Sinks_f32,
    float* __restrict__ dSinks_out,
    int64_t B, int64_t S, int64_t H_q, int64_t D,
    bool lse_is_varlen
) {
    __shared__ float s_warp[8];
    const int64_t h = static_cast<int64_t>(blockIdx.x);
    if (h >= H_q) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float sh = Sinks_f32[h];
    const int64_t BS = B * S;
    float acc_w = 0.0f;
    for (int64_t bs = wid; bs < BS; bs += 8) {
        const int64_t s = bs % S;
        const int64_t b = bs / S;
        const int64_t o_base = (bs * H_q + h) * D;
        const int64_t lse_idx = lse_is_varlen ? (h * S + s) : ((b * H_q + h) * S + s);
        float dot_t = 0.0f;
        for (int64_t d = lane; d < D; d += 32) {
            dot_t = fmaf(load_t(dO, o_base + d), load_t(O_sink, o_base + d), dot_t);
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            dot_t += __shfl_down_sync(0xffffffffu, dot_t, off);
        }
        if (lane == 0) {
            const float lse_v = LSE_sink[lse_idx];
            const float p_sink = expf(sh - lse_v);
            acc_w -= p_sink * dot_t;
        }
    }
    if (lane == 0) s_warp[wid] = acc_w;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total += s_warp[w];
        dSinks_out[h] = total;
    }
}

} // namespace gptoss_sm90

std::vector<torch::Tensor> sm90_live_sink_rescale_fwd(
    torch::Tensor out_nosink,
    torch::Tensor lse_nosink,
    torch::Tensor sinks,
    bool lse_is_varlen
) {
    c10::cuda::CUDAGuard guard(out_nosink.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor o_c = out_nosink.contiguous();
    torch::Tensor lse_c = lse_nosink.to(torch::kFloat32).contiguous();
    torch::Tensor s_f32 = sinks.to(torch::kFloat32).contiguous();
    torch::Tensor o_out = torch::empty_like(o_c);
    torch::Tensor lse_out = torch::empty_like(lse_c);
    const int64_t B = lse_is_varlen ? 1 : o_c.size(0);
    const int64_t S = lse_is_varlen ? o_c.size(0) : o_c.size(1);
    const int64_t H_q = lse_is_varlen ? o_c.size(1) : o_c.size(2);
    const int64_t D = o_c.size(-1);
    if (B == 0 || S == 0 || H_q == 0 || D == 0) return {o_out, lse_out};
    const int64_t total_heads = B * S * H_q;
    const int64_t grid = std::min<int64_t>((total_heads + 3) / 4, 132 * 8);
    if (o_c.scalar_type() == at::kBFloat16) {
        gptoss_sm90::sm90_live_sink_rescale_fwd_kernel<__nv_bfloat16><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(o_c.data_ptr()),
            lse_c.data_ptr<float>(), s_f32.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(o_out.data_ptr()),
            lse_out.data_ptr<float>(), B, S, H_q, D, lse_is_varlen
        );
    } else if (o_c.scalar_type() == at::kHalf) {
        gptoss_sm90::sm90_live_sink_rescale_fwd_kernel<__half><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __half*>(o_c.data_ptr()),
            lse_c.data_ptr<float>(), s_f32.data_ptr<float>(),
            reinterpret_cast<__half*>(o_out.data_ptr()),
            lse_out.data_ptr<float>(), B, S, H_q, D, lse_is_varlen
        );
    } else {
        gptoss_sm90::sm90_live_sink_rescale_fwd_kernel<float><<<grid, 128, 0, stream>>>(
            o_c.data_ptr<float>(), lse_c.data_ptr<float>(), s_f32.data_ptr<float>(),
            o_out.data_ptr<float>(), lse_out.data_ptr<float>(), B, S, H_q, D, lse_is_varlen
        );
    }
    return {o_out, lse_out};
}

torch::Tensor sm90_live_sink_grad_bwd(
    torch::Tensor dout,
    torch::Tensor out_sink,
    torch::Tensor lse_sink,
    torch::Tensor sinks,
    bool lse_is_varlen
) {
    c10::cuda::CUDAGuard guard(dout.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    torch::Tensor do_c = dout.contiguous();
    torch::Tensor os_c = out_sink.contiguous();
    torch::Tensor lse_c = lse_sink.to(torch::kFloat32).contiguous();
    torch::Tensor s_f32 = sinks.to(torch::kFloat32).contiguous();
    const int64_t B = lse_is_varlen ? 1 : os_c.size(0);
    const int64_t S = lse_is_varlen ? os_c.size(0) : os_c.size(1);
    const int64_t H_q = lse_is_varlen ? os_c.size(1) : os_c.size(2);
    const int64_t D = os_c.size(-1);
    torch::Tensor ds_f32 = torch::zeros({H_q}, lse_c.options());
    if (B == 0 || S == 0 || H_q == 0 || D == 0) return ds_f32.to(sinks.scalar_type());
    if (do_c.scalar_type() == at::kBFloat16) {
        gptoss_sm90::sm90_live_sink_grad_bwd_kernel<__nv_bfloat16><<<H_q, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(do_c.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(os_c.data_ptr()),
            lse_c.data_ptr<float>(), s_f32.data_ptr<float>(),
            ds_f32.data_ptr<float>(), B, S, H_q, D, lse_is_varlen
        );
    } else if (do_c.scalar_type() == at::kHalf) {
        gptoss_sm90::sm90_live_sink_grad_bwd_kernel<__half><<<H_q, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(do_c.data_ptr()),
            reinterpret_cast<const __half*>(os_c.data_ptr()),
            lse_c.data_ptr<float>(), s_f32.data_ptr<float>(),
            ds_f32.data_ptr<float>(), B, S, H_q, D, lse_is_varlen
        );
    } else {
        gptoss_sm90::sm90_live_sink_grad_bwd_kernel<float><<<H_q, 256, 0, stream>>>(
            do_c.data_ptr<float>(), os_c.data_ptr<float>(),
            lse_c.data_ptr<float>(), s_f32.data_ptr<float>(),
            ds_f32.data_ptr<float>(), B, S, H_q, D, lse_is_varlen
        );
    }
    return ds_f32.to(sinks.scalar_type());
}
"""

_ext_lock = threading.Lock()
_ext_mod: Any = None
_ext_build_dir: str | None = None


def _is_hopper_cuda(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available():
        return False
    cap = torch.cuda.get_device_capability(device) if device is not None else torch.cuda.get_device_capability()
    return cap[0] == 9


def get_build_dir() -> str | None:
    return _ext_build_dir


def _load_sm90_ext() -> Any:
    """Compile and cache the Hopper sm_90a GptOss PTX extension; fails loudly on Hopper, skips non-Hopper."""
    global _ext_mod, _ext_build_dir
    if _ext_mod is not None:
        return _ext_mod
    if not _is_hopper_cuda():
        return None
    with _ext_lock:
        if _ext_mod is not None:
            return _ext_mod
        src_hash = hashlib.sha256((CPP_FORWARD_DECLS + CUDA_SRC).encode("utf-8")).hexdigest()[:12]
        base_dir = os.path.join(
            os.environ.get("TORCH_EXTENSIONS_DIR") or tempfile.gettempdir(),
            f"halo_gptoss_sm90_{src_hash}",
        )
        os.makedirs(base_dir, exist_ok=True)
        _ext_build_dir = base_dir
        _ext_mod = load_inline(
            name=f"gptoss_sm90_ptx_{src_hash}",
            cpp_sources=[CPP_FORWARD_DECLS],
            cuda_sources=[CUDA_SRC],
            functions=[
                "sm90_segmented_bias_bwd",
                "sm90_interleaved_glu_fwd",
                "sm90_interleaved_glu_bwd",
                "sm90_interleaved_glu_fwd_grouped",
                "sm90_interleaved_glu_bwd_fused_dbias",
                "sm90_gather_permute_fwd",
                "sm90_gather_reduce_fwd",
                "sm90_weighted_unpermute_bwd",
                "sm90_weighted_unpermute_bwd_fused_dbias",
                "sm90_route_sort_counting_cuda",
                "sm90_gptoss_topk_softmax_fwd",
                "sm90_gptoss_topk_softmax_bwd",
                "sm90_gptoss_aux_loss_fwd",
                "sm90_gptoss_aux_loss_bwd",
                "sm90_live_sink_rescale_fwd",
                "sm90_live_sink_grad_bwd",
            ],
            extra_cflags=["-O3"],
            extra_cuda_cflags=list(NVCC_FLAGS),
            build_directory=base_dir,
            verbose=False,
        )
        return _ext_mod


def _work_dtype(tensor: torch.Tensor) -> torch.dtype:
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def sm90_segmented_expert_bias_bwd(
    grad_sorted: torch.Tensor,
    offs: torch.Tensor,
    num_experts: int,
    bias_dtype: torch.dtype,
    *,
    split_k: int | None = None,
) -> torch.Tensor:
    """Zero-alloc, zero-atomic deterministic segmented MoE bias reduction."""
    n_rows, n_cols = grad_sorted.shape
    if n_rows == 0 or num_experts == 0:
        return torch.zeros((num_experts, n_cols), device=grad_sorted.device, dtype=bias_dtype)
    if (
        grad_sorted.is_cuda
        and _is_hopper_cuda(grad_sorted.device)
        and grad_sorted.dtype in (torch.bfloat16, torch.float16, torch.float32)
    ):
        sk = int(split_k) if split_k is not None else (1 if n_rows <= 8192 else (4 if n_rows <= 65536 else 8))
        code = 1 if bias_dtype == torch.bfloat16 else (2 if bias_dtype == torch.float16 else 0)
        return _load_sm90_ext().sm90_segmented_bias_bwd(grad_sorted, offs, int(num_experts), max(1, sk), code)
    work_dt = torch.float64 if (grad_sorted.dtype == torch.float64 or bias_dtype == torch.float64) else torch.float32
    grad_w = grad_sorted.to(work_dt)
    offs_cpu = offs.to(torch.long)
    out_w = torch.zeros((num_experts, n_cols), device=grad_sorted.device, dtype=work_dt)
    prev = 0
    for e in range(num_experts):
        end = int(offs_cpu[e])
        if end > prev:
            out_w[e] = grad_w[prev:end].sum(dim=0)
        prev = end
    return out_w.to(bias_dtype)


class _SM90InterleavedClampedGluFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        alpha: float,
        limit: float,
        bias: torch.Tensor | None = None,
        sorted_eids: torch.Tensor | None = None,
        offs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if gate_up.shape[-1] % 2 != 0:
            raise ValueError(f"Interleaved gate_up width must be even, got {gate_up.shape[-1]}.")
        gu_2d = gate_up.contiguous().view(-1, gate_up.shape[-1])
        n_rows, two_m = gu_2d.shape
        width = two_m // 2
        has_bias = bias is not None and sorted_eids is not None
        bias_c = bias.contiguous() if has_bias and bias is not None else None
        eids_c = sorted_eids.contiguous() if has_bias and sorted_eids is not None else None
        offs_c = offs.contiguous() if offs is not None else None
        is_hopper = gu_2d.is_cuda and _is_hopper_cuda(gu_2d.device)

        use_grouped_fused = (
            is_hopper
            and n_rows > 0
            and gu_2d.dtype == torch.bfloat16
            and (width % 4) == 0
            and has_bias
            and bias_c is not None
            and offs_c is not None
        )
        if use_grouped_fused:
            out = _load_sm90_ext().sm90_interleaved_glu_fwd_grouped(gu_2d, bias_c, offs_c, float(alpha), float(limit))
            used_cuda = True
        elif is_hopper and n_rows > 0 and gu_2d.dtype in (torch.bfloat16, torch.float32):
            out = _load_sm90_ext().sm90_interleaved_glu_fwd(
                gu_2d,
                bias_c if bias_c is not None else gu_2d,
                eids_c if eids_c is not None else torch.empty(1, device=gu_2d.device, dtype=torch.int32),
                float(alpha),
                float(limit),
                has_bias,
            )
            used_cuda = True
        else:
            work_dt = _work_dtype(gu_2d)
            gu_w = gu_2d.to(work_dt)
            if has_bias and bias_c is not None and eids_c is not None:
                gu_w = gu_w + bias_c.to(work_dt).index_select(0, eids_c.to(torch.long))
            gate, up = gu_w.view(n_rows, width, 2).unbind(dim=-1)
            gate_c = gate.clamp(max=limit)
            up_c = up.clamp(min=-limit, max=limit)
            out = ((up_c + 1.0) * (gate_c * torch.sigmoid(gate_c * alpha))).to(gu_2d.dtype)
            used_cuda = False

        ctx.save_for_backward(
            gu_2d,
            bias_c if bias_c is not None else torch.empty(1, device=gu_2d.device, dtype=gu_2d.dtype),
            eids_c if eids_c is not None else torch.empty(1, device=gu_2d.device, dtype=torch.int32),
            offs_c if offs_c is not None else torch.empty(1, device=gu_2d.device, dtype=torch.int32),
        )
        ctx.meta = (
            float(alpha),
            float(limit),
            gate_up.shape,
            has_bias,
            offs_c is not None,
            used_cuda,
            use_grouped_fused,
        )
        return out.view(*gate_up.shape[:-1], width)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        gu_2d, bias_t, eids_t, offs_t = ctx.saved_tensors
        alpha, limit, orig_shape, has_bias, has_offs, used_cuda, use_grouped_fused = ctx.meta
        n_rows, two_m = gu_2d.shape
        width = two_m // 2
        dout_2d = dout.contiguous().view(n_rows, width)

        if use_grouped_fused and n_rows > 0:
            need_db = bool(ctx.needs_input_grad[3])
            code = 1 if bias_t.dtype == torch.bfloat16 else (2 if bias_t.dtype == torch.float16 else 0)
            dgu, db_raw, _ = _load_sm90_ext().sm90_interleaved_glu_bwd_fused_dbias(
                gu_2d, bias_t, offs_t, dout_2d, alpha, limit, need_db, False, code
            )
            return dgu.view(orig_shape), None, None, db_raw if need_db else None, None, None

        if used_cuda and n_rows > 0:
            dgu = _load_sm90_ext().sm90_interleaved_glu_bwd(gu_2d, bias_t, eids_t, dout_2d, alpha, limit, has_bias)
        else:
            work_dt = _work_dtype(gu_2d)
            gu_w = gu_2d.to(work_dt)
            if has_bias:
                gu_w = gu_w + bias_t.to(work_dt).index_select(0, eids_t.to(torch.long))
            gate, up = gu_w.view(n_rows, width, 2).unbind(dim=-1)
            dout_w = dout_2d.to(work_dt)
            gate_c = gate.clamp(max=limit)
            up_c = up.clamp(min=-limit, max=limit)
            sig = torch.sigmoid(gate_c * alpha)
            glu = gate_c * sig
            dglu = sig + gate_c * alpha * sig * (1.0 - sig)
            dgate = torch.where(gate <= limit, dout_w * (up_c + 1.0) * dglu, 0.0)
            dup = torch.where((up >= -limit) & (up <= limit), dout_w * glu, 0.0)
            dgu = torch.stack((dgate, dup), dim=-1).reshape(n_rows, two_m).to(gu_2d.dtype)

        dbias = None
        if has_bias and ctx.needs_input_grad[3]:
            offs_use = (
                offs_t
                if has_offs
                else torch.searchsorted(
                    eids_t.to(torch.int32),
                    torch.arange(bias_t.shape[0], device=eids_t.device, dtype=torch.int32),
                    side="right",
                ).to(torch.int32)
            )
            dbias = sm90_segmented_expert_bias_bwd(dgu, offs_use, bias_t.shape[0], bias_t.dtype)

        return dgu.view(orig_shape), None, None, dbias, None, None


def gptoss_sm90_interleaved_clamped_glu(
    gate_up: torch.Tensor,
    *,
    alpha: float,
    limit: float,
    bias: torch.Tensor | None = None,
    sorted_eids: torch.Tensor | None = None,
    offs: torch.Tensor | None = None,
) -> torch.Tensor:
    return _SM90InterleavedClampedGluFn.apply(gate_up, float(alpha), float(limit), bias, sorted_eids, offs)


class _SM90SingleGpuGatherPermuteFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, flat: torch.Tensor, sorted_token_idx: torch.Tensor, inv_map: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(inv_map)
        if (
            flat.is_cuda
            and _is_hopper_cuda(flat.device)
            and flat.dtype in (torch.bfloat16, torch.float32)
            and sorted_token_idx.numel() > 0
        ):
            return _load_sm90_ext().sm90_gather_permute_fwd(flat, sorted_token_idx)
        return flat.index_select(0, sorted_token_idx)

    @staticmethod
    def backward(ctx, grad_sorted: torch.Tensor):
        (inv_map,) = ctx.saved_tensors
        n_tokens, top_k = inv_map.shape
        hidden = grad_sorted.shape[-1]
        if n_tokens == 0:
            return torch.empty((0, hidden), device=grad_sorted.device, dtype=grad_sorted.dtype), None, None
        grad_c = grad_sorted.contiguous()
        if grad_c.is_cuda and _is_hopper_cuda(grad_c.device) and grad_c.dtype in (torch.bfloat16, torch.float32):
            empty_i = torch.empty(1, device=grad_c.device, dtype=torch.int32)
            grad_flat = _load_sm90_ext().sm90_gather_reduce_fwd(
                grad_c, grad_c, grad_c, empty_i, inv_map, grad_c, False, False, False
            )
            return grad_flat, None, None
        work_dt = _work_dtype(grad_c)
        pad = grad_c.new_zeros((1, hidden), dtype=work_dt)
        padded = torch.cat((grad_c.to(work_dt), pad), dim=0)
        safe_inv = inv_map.clamp(min=0, max=grad_c.shape[0])
        gathered = padded.index_select(0, safe_inv.reshape(-1)).view(n_tokens, top_k, hidden)
        return gathered.sum(dim=1).to(grad_c.dtype), None, None


class _SM90SingleGpuWeightedUnpermuteFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        expert_out: torch.Tensor,
        sorted_weights: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        down_bias: torch.Tensor | None = None,
        sorted_eids: torch.Tensor | None = None,
        offs: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n_tokens, top_k = inv_map.shape
        hidden = expert_out.shape[-1]
        exp_c = expert_out.contiguous()
        w_c = sorted_weights.contiguous()
        has_bias = down_bias is not None and sorted_eids is not None
        has_residual = residual is not None
        bias_c = down_bias.contiguous() if has_bias and down_bias is not None else None
        eids_c = sorted_eids.contiguous() if has_bias and sorted_eids is not None else None
        offs_c = offs.contiguous() if offs is not None else None
        res_c = residual.contiguous().view(n_tokens, hidden) if has_residual and residual is not None else None
        need_w_grad = bool(ctx.needs_input_grad[1])

        empty_t = torch.empty(1, device=exp_c.device, dtype=exp_c.dtype)
        empty_i = torch.empty(1, device=exp_c.device, dtype=torch.int32)
        ctx.save_for_backward(
            exp_c if need_w_grad else empty_t,
            w_c,
            sorted_token_idx.contiguous(),
            bias_c if bias_c is not None else empty_t,
            eids_c if eids_c is not None else empty_i,
            offs_c if offs_c is not None else empty_i,
        )
        ctx.meta = (
            need_w_grad,
            has_bias,
            offs_c is not None,
            has_residual,
            residual.shape if has_residual and residual is not None else None,
            residual.dtype if has_residual and residual is not None else None,
        )

        if n_tokens == 0:
            return torch.empty((0, hidden), device=exp_c.device, dtype=exp_c.dtype)

        if exp_c.is_cuda and _is_hopper_cuda(exp_c.device) and exp_c.dtype in (torch.bfloat16, torch.float32):
            return _load_sm90_ext().sm90_gather_reduce_fwd(
                exp_c,
                w_c,
                bias_c if bias_c is not None else exp_c,
                eids_c if eids_c is not None else empty_i,
                inv_map,
                res_c if res_c is not None else exp_c,
                True,
                has_bias,
                has_residual,
            )

        work_dt = _work_dtype(exp_c)
        exp_w = exp_c.to(work_dt)
        if has_bias and bias_c is not None and eids_c is not None:
            exp_w = exp_w + bias_c.to(work_dt).index_select(0, eids_c.to(torch.long))
        weighted = exp_w * w_c.to(work_dt).unsqueeze(-1)
        pad = weighted.new_zeros((1, hidden))
        safe_inv = inv_map.clamp(min=0, max=weighted.shape[0])
        gathered = (
            torch.cat((weighted, pad), dim=0).index_select(0, safe_inv.reshape(-1)).view(n_tokens, top_k, hidden)
        )
        out = gathered.sum(dim=1)
        if has_residual and res_c is not None:
            out = out + res_c.to(work_dt)
        return out.to(exp_c.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        exp_t, w_c, sorted_token_idx, bias_t, eids_t, offs_t = ctx.saved_tensors
        need_w, has_bias, has_offs, has_residual, res_shape, res_dtype = ctx.meta
        need_exp = bool(ctx.needs_input_grad[0])
        need_bias = bool(has_bias and ctx.needs_input_grad[4])
        need_res = bool(has_residual and ctx.needs_input_grad[7])
        grad_res = (
            (grad_out.to(res_dtype) if grad_out.dtype != res_dtype else grad_out).view(res_shape) if need_res else None
        )
        if not (need_exp or need_w or need_bias):
            return None, None, None, None, None, None, None, grad_res

        go_c = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        n_sorted = sorted_token_idx.shape[0]
        if n_sorted == 0:
            hidden = go_c.shape[-1]
            grad_exp = torch.empty((0, hidden), device=go_c.device, dtype=go_c.dtype) if need_exp else None
            grad_w = torch.empty((0,), device=go_c.device, dtype=w_c.dtype) if need_w else None
            grad_bias = torch.zeros_like(bias_t) if need_bias else None
            return grad_exp, grad_w, None, None, grad_bias, None, None, grad_res

        if go_c.is_cuda and _is_hopper_cuda(go_c.device) and go_c.dtype in (torch.bfloat16, torch.float32):
            hidden = go_c.shape[-1]
            if (
                has_bias
                and has_offs
                and go_c.dtype == torch.bfloat16
                and (hidden % 8) == 0
                and (go_c.stride(0) % 8) == 0
                and hidden <= 3072
            ):
                code = 1 if bias_t.dtype == torch.bfloat16 else (2 if bias_t.dtype == torch.float16 else 0)
                grad_exp, grad_w, grad_bias_raw = _load_sm90_ext().sm90_weighted_unpermute_bwd_fused_dbias(
                    go_c, exp_t, bias_t, w_c, sorted_token_idx, offs_t, need_exp, need_w, need_bias, code
                )
                return (
                    grad_exp if need_exp else None,
                    grad_w if need_w else None,
                    None,
                    None,
                    grad_bias_raw if need_bias else None,
                    None,
                    None,
                    grad_res,
                )

            compute_ge = need_exp or need_bias
            grad_exp, grad_w = _load_sm90_ext().sm90_weighted_unpermute_bwd(
                go_c, exp_t, bias_t, w_c, sorted_token_idx, eids_t, has_bias, compute_ge, need_w
            )
            grad_bias = None
            if need_bias:
                offs_use = (
                    offs_t
                    if has_offs
                    else torch.searchsorted(
                        eids_t.to(torch.int32),
                        torch.arange(bias_t.shape[0], device=eids_t.device, dtype=torch.int32),
                        side="right",
                    ).to(torch.int32)
                )
                grad_bias = sm90_segmented_expert_bias_bwd(grad_exp, offs_use, bias_t.shape[0], bias_t.dtype)
            return (
                grad_exp if need_exp else None,
                grad_w if need_w else None,
                None,
                None,
                grad_bias,
                None,
                None,
                grad_res,
            )

        work_dt = _work_dtype(go_c)
        gathered_grad = go_c.index_select(0, sorted_token_idx).to(work_dt)
        grad_exp_w = gathered_grad * w_c.to(work_dt).unsqueeze(-1)
        grad_exp = grad_exp_w.to(go_c.dtype) if need_exp else None
        grad_w = None
        if need_w:
            exp_w = exp_t.to(work_dt)
            if has_bias:
                exp_w = exp_w + bias_t.to(work_dt).index_select(0, eids_t.to(torch.long))
            grad_w = (gathered_grad * exp_w).sum(dim=-1).to(w_c.dtype)
        grad_bias = None
        if need_bias:
            offs_use = (
                offs_t
                if has_offs
                else torch.searchsorted(
                    eids_t.to(torch.int32),
                    torch.arange(bias_t.shape[0], device=eids_t.device, dtype=torch.int32),
                    side="right",
                ).to(torch.int32)
            )
            grad_bias = sm90_segmented_expert_bias_bwd(
                grad_exp_w.to(go_c.dtype), offs_use, bias_t.shape[0], bias_t.dtype
            )
        return grad_exp, grad_w, None, None, grad_bias, None, None, grad_res


class SM90EPBiasAdd(torch.autograd.Function):
    """Add per-expert bias ``x + bias[eids]`` with zero-alloc deterministic PTX segmented bias backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, bias: torch.Tensor, eids: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(offs)
        ctx.num_experts = bias.shape[0]
        ctx.bias_dtype = bias.dtype
        return x + bias.index_select(0, eids.to(torch.long)).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (offs,) = ctx.saved_tensors
        grad_bias = (
            sm90_segmented_expert_bias_bwd(grad_out, offs, ctx.num_experts, ctx.bias_dtype)
            if ctx.needs_input_grad[1]
            else None
        )
        return grad_out if ctx.needs_input_grad[0] else None, grad_bias, None, None


class _SM90RouteSortCountingFn(torch.autograd.Function):
    """Zero-atomic, zero-Triton Hopper match.any.sync.b32 PTX counting sort (`E_local <= 64`, `top_k <= 16`)."""

    @staticmethod
    def forward(
        ctx,
        weights: torch.Tensor,
        experts: torch.Tensor,
        num_local_experts: int,
        counts: tuple[int, ...] | None,
    ):
        n_rows, top_k = experts.shape
        n_valid = n_rows * top_k if counts is None else sum(counts)
        sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map, dest, ok = (
            _load_sm90_ext().sm90_route_sort_counting_cuda(experts, weights, int(num_local_experts), int(n_valid))
        )
        msg = (
            "An expert id outside the local experts at ep_size 1, where the routing hands over only local ids"
            if counts is None
            else "DeepEP receive counts disagree with the received expert ids"
        )
        torch._assert_async(ok, msg)
        ctx.save_for_backward(dest)
        ctx.weights_shape = weights.shape
        ctx.mark_non_differentiable(sorted_token_idx, sorted_expert_ids, offs, inv_map)
        ctx.set_materialize_grads(False)
        return sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map

    @staticmethod
    def backward(ctx, _token_grad, sorted_weights_grad, _expert_grad, _offs_grad, _inv_map_grad):
        if sorted_weights_grad is None:
            return None, None, None, None
        (dest,) = ctx.saved_tensors
        grad = F.pad(sorted_weights_grad, (0, 1)).gather(0, dest.to(torch.long))
        return grad.view(ctx.weights_shape), None, None, None


@torch.compiler.disable
def sm90_route_sort_counting(
    experts: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    counts: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure raw sm_90a PTX counting sort (0 Triton, 0 atomics, 0 B spills) with exact fallback."""
    if (
        experts.is_cuda
        and _is_hopper_cuda(experts.device)
        and num_local_experts <= 64
        and experts.shape[1] <= 16
        and experts.dtype in (torch.int64, torch.int32)
        and weights.dtype in (torch.float32, torch.bfloat16)
    ):
        return _SM90RouteSortCountingFn.apply(weights, experts, int(num_local_experts), counts)
    return sort_routing_by_expert(experts, weights, num_local_experts, counts)


SM90EPGatherPermute = _SM90SingleGpuGatherPermuteFn
SM90EPWeightedUnpermute = _SM90SingleGpuWeightedUnpermuteFn


class _SM90GptOssTopKSoftmaxFn(torch.autograd.Function):
    """1-warp-per-token pure sm_90a PTX top-k + softmax over selected logits (0 atomics, 0 B spills)."""

    @staticmethod
    def forward(ctx, logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = logits.shape
        num_experts = int(orig_shape[-1])
        flat = logits.reshape(-1, num_experts)
        if (
            flat.is_cuda
            and _is_hopper_cuda(flat.device)
            and num_experts <= 64
            and 1 <= top_k <= min(8, num_experts)
            and flat.dtype in (torch.bfloat16, torch.float16, torch.float32)
        ):
            weights, indices = _load_sm90_ext().sm90_gptoss_topk_softmax_fwd(flat, int(top_k))
            ctx.save_for_backward(weights, indices)
            ctx.meta = (True, orig_shape, num_experts, logits.dtype)
            ctx.mark_non_differentiable(indices)
            return weights.view(*orig_shape[:-1], top_k), indices.view(*orig_shape[:-1], top_k)

        top_v, indices = torch.topk(flat, top_k, dim=-1)
        weights = F.softmax(top_v, dim=-1, dtype=top_v.dtype)
        ctx.save_for_backward(weights, indices)
        ctx.meta = (False, orig_shape, num_experts, logits.dtype)
        ctx.mark_non_differentiable(indices)
        return weights.view(*orig_shape[:-1], top_k), indices.view(*orig_shape[:-1], top_k)

    @staticmethod
    def backward(ctx, grad_weights: torch.Tensor, _grad_indices=None):
        weights, indices = ctx.saved_tensors
        used_cuda, orig_shape, num_experts, out_dtype = ctx.meta
        if grad_weights is None or not ctx.needs_input_grad[0]:
            return None, None
        gw_2d = grad_weights.reshape(-1, weights.shape[-1])
        if used_cuda and gw_2d.is_cuda:
            code = 1 if out_dtype == torch.bfloat16 else (2 if out_dtype == torch.float16 else 0)
            gl = _load_sm90_ext().sm90_gptoss_topk_softmax_bwd(gw_2d, weights, indices, num_experts, code)
            return gl.view(orig_shape), None

        work_dt = _work_dtype(weights)
        w_f = weights.to(work_dt)
        gw_f = gw_2d.to(work_dt)
        dot = (w_f * gw_f).sum(dim=-1, keepdim=True)
        dz = w_f * (gw_f - dot)
        gl = torch.zeros((w_f.shape[0], num_experts), device=w_f.device, dtype=work_dt)
        gl.scatter_add_(1, indices.to(torch.long), dz)
        return gl.to(out_dtype).view(orig_shape), None


def sm90_gptoss_topk_softmax(logits: torch.Tensor, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure sm_90a PTX fused top-k selection + softmax for ``GptOssTopKRouter``."""
    return _SM90GptOssTopKSoftmaxFn.apply(logits, int(top_k))


class _SM90GptOssAuxLossFn(torch.autograd.Function):
    """Zero-cat, zero-one-hot, zero-atomic pure sm_90a PTX Switch/GptOss load-balancing aux loss."""

    @staticmethod
    def forward(ctx, top_k: int, mask_u8: torch.Tensor | None, *gate_logits: torch.Tensor) -> torch.Tensor:
        has_mask = mask_u8 is not None
        empty_m = torch.empty(1, device=gate_logits[0].device, dtype=torch.uint8)
        m_arg = mask_u8 if has_mask else empty_m
        loss, coeff = _load_sm90_ext().sm90_gptoss_aux_loss_fwd(list(gate_logits), int(top_k), m_arg, has_mask)
        ctx.save_for_backward(coeff, m_arg, *gate_logits)
        ctx.has_mask = has_mask
        return loss

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor):
        coeff, m_arg, *gate_logits = ctx.saved_tensors
        grads = _load_sm90_ext().sm90_gptoss_aux_loss_bwd(grad_loss, coeff, list(gate_logits), m_arg, ctx.has_mask)
        return (None, None, *grads)


def sm90_gptoss_aux_loss(
    gate_logits: tuple[torch.Tensor, ...] | list[torch.Tensor],
    num_experts: int,
    top_k: int,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Zero-cat/zero-onehot pure sm_90a PTX load-balancing aux loss; returns ``None`` if fallback is needed."""
    if not isinstance(gate_logits, (tuple, list)) or not (1 <= len(gate_logits) <= 64):
        return None
    if not (1 <= top_k <= num_experts <= 64):
        return None
    first = gate_logits[0]
    if not isinstance(first, torch.Tensor) or not first.is_cuda or not _is_hopper_cuda(first.device):
        return None
    if first.dim() != 2 or first.shape[1] != num_experts or first.dtype not in (torch.bfloat16, torch.float32):
        return None
    rows = first.shape[0]
    dev = first.device
    dt = first.dtype
    for g in gate_logits[1:]:
        if (
            not isinstance(g, torch.Tensor)
            or g.device != dev
            or g.dtype != dt
            or g.dim() != 2
            or g.shape != (rows, num_experts)
        ):
            return None

    mask_u8: torch.Tensor | None = None
    if attention_mask is not None:
        if not isinstance(attention_mask, torch.Tensor) or attention_mask.dim() != 2 or attention_mask.numel() != rows:
            return None
        mask_u8 = attention_mask.to(device=dev).ne(0).to(torch.uint8).reshape(rows).contiguous()

    return _SM90GptOssAuxLossFn.apply(int(top_k), mask_u8, *gate_logits)


class SM90EPPermuteGroupedMM(torch.autograd.Function):
    """Fused gather-permute + grouped GEMM saving L2-resident ``tokens [T, H]`` instead of ``sorted_tokens [T*K, H]``."""

    @staticmethod
    def forward(
        ctx,
        tokens: torch.Tensor,
        weight: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        offs: torch.Tensor,
    ) -> torch.Tensor:
        offs_i32 = offs.to(torch.int32)
        use_ptx = (
            tokens.is_cuda
            and _is_hopper_cuda(tokens.device)
            and tokens.dtype in (torch.bfloat16, torch.float32)
            and sorted_token_idx.numel() > 0
        )
        sorted_tokens = (
            _load_sm90_ext().sm90_gather_permute_fwd(tokens, sorted_token_idx)
            if use_ptx
            else tokens.index_select(0, sorted_token_idx)
        )
        out = F.grouped_mm(sorted_tokens, weight, offs=offs_i32)
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        ctx.save_for_backward(
            tokens if need_w else None,
            weight if need_x else None,
            sorted_token_idx if need_w else None,
            inv_map if need_x else None,
            offs_i32,
        )
        ctx.use_ptx = use_ptx
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        tokens, weight, sorted_token_idx, inv_map, offs_i32 = ctx.saved_tensors
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        grad_tokens = None
        grad_weight = None

        if any(s == 0 for s in grad_out.stride()):
            grad_out = (
                torch.empty(grad_out.shape, dtype=grad_out.dtype, device=grad_out.device)
                if grad_out.numel() == 0
                else grad_out.contiguous()
            )

        if need_x and weight is not None and inv_map is not None:
            grad_sorted = F.grouped_mm(grad_out, weight.transpose(-2, -1), offs=offs_i32)
            n_tokens, top_k = inv_map.shape
            hidden = grad_sorted.shape[-1]
            if n_tokens == 0:
                grad_tokens = torch.empty((0, hidden), device=grad_sorted.device, dtype=grad_sorted.dtype)
            else:
                grad_c = grad_sorted.contiguous()
                if (
                    grad_c.is_cuda
                    and _is_hopper_cuda(grad_c.device)
                    and grad_c.dtype in (torch.bfloat16, torch.float32)
                ):
                    empty_i = torch.empty(1, device=grad_c.device, dtype=torch.int32)
                    grad_tokens = _load_sm90_ext().sm90_gather_reduce_fwd(
                        grad_c, grad_c, grad_c, empty_i, inv_map, grad_c, False, False, False
                    )
                else:
                    work_dt = _work_dtype(grad_c)
                    pad = grad_c.new_zeros((1, hidden), dtype=work_dt)
                    padded = torch.cat((grad_c.to(work_dt), pad), dim=0)
                    safe_inv = inv_map.clamp(min=0, max=grad_c.shape[0])
                    grad_tokens = (
                        padded.index_select(0, safe_inv.reshape(-1))
                        .view(n_tokens, top_k, hidden)
                        .sum(dim=1)
                        .to(grad_c.dtype)
                    )

        if need_w and tokens is not None and sorted_token_idx is not None:
            sorted_tmp = (
                _load_sm90_ext().sm90_gather_permute_fwd(tokens, sorted_token_idx)
                if (ctx.use_ptx and sorted_token_idx.numel() > 0)
                else tokens.index_select(0, sorted_token_idx)
            )
            grad_weight = F.grouped_mm(sorted_tmp.transpose(-2, -1), grad_out, offs=offs_i32)

        return grad_tokens, grad_weight, None, None, None


class SM90InterleavedClampedGluDown(torch.autograd.Function):
    """Fused interleaved Clamped-SwiGLU + down grouped GEMM saving ONLY ``gate_up [N, 2M]`` (never ``glu_out [N, M]``)."""

    @staticmethod
    def forward(
        ctx,
        gate_up: torch.Tensor,
        bias: torch.Tensor | None,
        down_weight: torch.Tensor,
        sorted_eids: torch.Tensor,
        offs: torch.Tensor,
        alpha: float,
        limit: float,
    ) -> torch.Tensor:
        gu_2d = gate_up.contiguous().view(-1, gate_up.shape[-1])
        n_rows, two_m = gu_2d.shape
        width = two_m // 2
        offs_i32 = offs.to(torch.int32).contiguous()
        has_bias = bias is not None
        bias_c = bias.contiguous() if has_bias and bias is not None else None
        eids_c = sorted_eids.contiguous()
        is_hopper = gu_2d.is_cuda and _is_hopper_cuda(gu_2d.device)
        use_grouped_fused = (
            is_hopper
            and n_rows > 0
            and gu_2d.dtype == torch.bfloat16
            and (width % 4) == 0
            and has_bias
            and bias_c is not None
        )
        if use_grouped_fused and bias_c is not None:
            gated = _load_sm90_ext().sm90_interleaved_glu_fwd_grouped(
                gu_2d, bias_c, offs_i32, float(alpha), float(limit)
            )
            used_cuda = True
        elif is_hopper and n_rows > 0 and gu_2d.dtype in (torch.bfloat16, torch.float32):
            gated = _load_sm90_ext().sm90_interleaved_glu_fwd(
                gu_2d,
                bias_c if bias_c is not None else gu_2d,
                eids_c,
                float(alpha),
                float(limit),
                has_bias,
            )
            used_cuda = True
        else:
            work_dt = _work_dtype(gu_2d)
            gu_w = gu_2d.to(work_dt)
            if has_bias and bias_c is not None:
                gu_w = gu_w + bias_c.to(work_dt).index_select(0, eids_c.to(torch.long))
            gate, up = gu_w.view(n_rows, width, 2).unbind(dim=-1)
            gate_c = gate.clamp(max=limit)
            up_c = up.clamp(min=-limit, max=limit)
            gated = ((up_c + 1.0) * (gate_c * torch.sigmoid(gate_c * alpha))).to(gu_2d.dtype)
            used_cuda = False

        gated_dt = gated if gated.dtype == down_weight.dtype else gated.to(down_weight.dtype)
        down_out = F.grouped_mm(gated_dt, down_weight, offs=offs_i32)

        need_gu = bool(ctx.needs_input_grad[0])
        need_b = bool(has_bias and ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])
        ctx.save_for_backward(
            gu_2d if (need_gu or need_b or need_dw) else None,
            bias_c if (has_bias and (need_gu or need_b or need_dw)) else None,
            down_weight if (need_gu or need_b) else None,
            eids_c if (not use_grouped_fused and (need_gu or need_b or need_dw)) else None,
            offs_i32,
        )
        ctx.meta = (
            float(alpha),
            float(limit),
            gate_up.shape,
            down_weight.dtype,
            has_bias,
            used_cuda,
            use_grouped_fused,
        )
        return down_out

    @staticmethod
    def backward(ctx, grad_down: torch.Tensor):
        gu_2d, bias_c, down_weight, eids_c, offs_i32 = ctx.saved_tensors
        alpha, limit, orig_shape, dw_dtype, has_bias, used_cuda, use_grouped_fused = ctx.meta
        need_gu = bool(ctx.needs_input_grad[0])
        need_b = bool(has_bias and ctx.needs_input_grad[1])
        need_dw = bool(ctx.needs_input_grad[2])

        if any(s == 0 for s in grad_down.stride()):
            grad_down = (
                torch.empty(grad_down.shape, dtype=grad_down.dtype, device=grad_down.device)
                if grad_down.numel() == 0
                else grad_down.contiguous()
            )

        grad_gu = None
        grad_bias = None
        grad_dw = None

        if gu_2d is None:
            return None, None, None, None, None, None, None

        n_rows, two_m = gu_2d.shape
        width = two_m // 2

        if (need_gu or need_b) and down_weight is not None:
            grad_gated, _ = grouped_mm_grads(gu_2d, down_weight, grad_down, offs_i32, True, False)
            dout_2d = grad_gated.contiguous().view(n_rows, width)
            if use_grouped_fused and n_rows > 0 and bias_c is not None:
                code = 1 if bias_c.dtype == torch.bfloat16 else (2 if bias_c.dtype == torch.float16 else 0)
                dgu, db_raw, glu_recomp = _load_sm90_ext().sm90_interleaved_glu_bwd_fused_dbias(
                    gu_2d, bias_c, offs_i32, dout_2d, alpha, limit, need_b, need_dw, code
                )
                grad_gu = dgu.view(orig_shape) if need_gu else None
                grad_bias = db_raw if need_b else None
                if need_dw:
                    g_dt = glu_recomp if glu_recomp.dtype == dw_dtype else glu_recomp.to(dw_dtype)
                    _, grad_dw = grouped_mm_grads(g_dt, down_weight, grad_down, offs_i32, False, True)
                return grad_gu, grad_bias, grad_dw, None, None, None, None

            # General fallback (non-grouped-fused or no bias)
            if used_cuda and n_rows > 0:
                dgu = _load_sm90_ext().sm90_interleaved_glu_bwd(
                    gu_2d,
                    bias_c if bias_c is not None else gu_2d,
                    eids_c if eids_c is not None else torch.empty(1, device=gu_2d.device, dtype=torch.int32),
                    dout_2d,
                    alpha,
                    limit,
                    has_bias,
                )
            else:
                work_dt = _work_dtype(gu_2d)
                gu_w = gu_2d.to(work_dt)
                if has_bias and bias_c is not None and eids_c is not None:
                    gu_w = gu_w + bias_c.to(work_dt).index_select(0, eids_c.to(torch.long))
                gate, up = gu_w.view(n_rows, width, 2).unbind(dim=-1)
                dout_w = dout_2d.to(work_dt)
                gate_c = gate.clamp(max=limit)
                up_c = up.clamp(min=-limit, max=limit)
                sig = torch.sigmoid(gate_c * alpha)
                glu = gate_c * sig
                dglu = sig + gate_c * alpha * sig * (1.0 - sig)
                dgate = torch.where(gate <= limit, dout_w * (up_c + 1.0) * dglu, 0.0)
                dup = torch.where((up >= -limit) & (up <= limit), dout_w * glu, 0.0)
                dgu = torch.stack((dgate, dup), dim=-1).reshape(n_rows, two_m).to(gu_2d.dtype)
            grad_gu = dgu.view(orig_shape) if need_gu else None
            if need_b and bias_c is not None:
                grad_bias = sm90_segmented_expert_bias_bwd(dgu, offs_i32, bias_c.shape[0], bias_c.dtype)

        if need_dw:
            if use_grouped_fused and n_rows > 0 and bias_c is not None:
                glu_recomp = _load_sm90_ext().sm90_interleaved_glu_fwd_grouped(gu_2d, bias_c, offs_i32, alpha, limit)
            elif used_cuda and n_rows > 0:
                glu_recomp = _load_sm90_ext().sm90_interleaved_glu_fwd(
                    gu_2d,
                    bias_c if bias_c is not None else gu_2d,
                    eids_c if eids_c is not None else torch.empty(1, device=gu_2d.device, dtype=torch.int32),
                    alpha,
                    limit,
                    has_bias,
                )
            else:
                work_dt = _work_dtype(gu_2d)
                gu_w = gu_2d.to(work_dt)
                if has_bias and bias_c is not None and eids_c is not None:
                    gu_w = gu_w + bias_c.to(work_dt).index_select(0, eids_c.to(torch.long))
                gate, up = gu_w.view(n_rows, width, 2).unbind(dim=-1)
                gate_c = gate.clamp(max=limit)
                up_c = up.clamp(min=-limit, max=limit)
                glu_recomp = ((up_c + 1.0) * (gate_c * torch.sigmoid(gate_c * alpha))).to(gu_2d.dtype)
            g_dt = glu_recomp if glu_recomp.dtype == dw_dtype else glu_recomp.to(dw_dtype)
            grad_dw = F.grouped_mm(g_dt.transpose(-2, -1), grad_down, offs=offs_i32)

        return grad_gu, grad_bias, grad_dw, None, None, None, None


def sm90_live_sink_rescale_fwd(
    out_nosink: torch.Tensor,
    lse_nosink: torch.Tensor,
    sinks: torch.Tensor,
    *,
    lse_is_varlen: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply exact ``(O_sink, LSE_sink)`` Hopper PTX sink rescale to sink-less FA3 outputs."""
    if out_nosink.is_cuda and _is_hopper_cuda(out_nosink.device):
        o_sink, lse_sink = _load_sm90_ext().sm90_live_sink_rescale_fwd(
            out_nosink, lse_nosink, sinks, bool(lse_is_varlen)
        )
        return o_sink, lse_sink
    head_dim = 0 if lse_is_varlen else 1
    s_f32 = sinks.float().reshape([-1 if d == head_dim else 1 for d in range(lse_nosink.dim())])
    lse_f32 = lse_nosink.float()
    lse_sink = torch.logaddexp(lse_f32, s_f32)
    gate = torch.exp(lse_f32 - lse_sink)
    out_sink = (out_nosink.float() * gate.movedim(head_dim, -1).unsqueeze(-1)).to(out_nosink.dtype)
    return out_sink, lse_sink


def sm90_live_sink_grad_bwd(
    dout: torch.Tensor,
    out_sink: torch.Tensor,
    lse_sink: torch.Tensor,
    sinks: torch.Tensor,
    *,
    lse_is_varlen: bool = False,
) -> torch.Tensor:
    """Compute exact deterministic ``ds_h = -sum_i exp(s_h - LSE_sink_i) * dot(dO_i, O_sink_i)``."""
    if dout.is_cuda and _is_hopper_cuda(dout.device):
        return _load_sm90_ext().sm90_live_sink_grad_bwd(dout, out_sink, lse_sink, sinks, bool(lse_is_varlen))
    head_dim = 0 if lse_is_varlen else 1
    dot = (dout.float() * out_sink.float()).sum(dim=-1)
    dot = dot.transpose(0, 1) if lse_is_varlen else dot.transpose(1, 2)
    s_f32 = sinks.float().reshape([-1 if d == head_dim else 1 for d in range(lse_sink.dim())])
    p_sink = torch.exp(s_f32 - lse_sink.float())
    reduce_dims = tuple(d for d in range(lse_sink.dim()) if d != head_dim)
    return (-(p_sink * dot).sum(dim=reduce_dims)).to(sinks.dtype)


__all__ = [
    "CPP_FORWARD_DECLS",
    "CUDA_SRC",
    "NVCC_FLAGS",
    "SM90EPBiasAdd",
    "SM90EPGatherPermute",
    "SM90EPPermuteGroupedMM",
    "SM90EPWeightedUnpermute",
    "SM90InterleavedClampedGluDown",
    "_load_sm90_ext",
    "get_build_dir",
    "gptoss_sm90_interleaved_clamped_glu",
    "sm90_gptoss_aux_loss",
    "sm90_gptoss_topk_softmax",
    "sm90_live_sink_grad_bwd",
    "sm90_live_sink_rescale_fwd",
    "sm90_route_sort_counting",
    "sm90_segmented_expert_bias_bwd",
]
