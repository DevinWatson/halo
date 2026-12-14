"""CUDA C++ and inline PTX kernels for Mistral Small 4 on Hopper and Blackwell GPUs (SM90+): fused MLA query/key/value
preparation with interleaved YaRN RoPE and Llama-4 log-scale Q, last-dim V padding/slicing, and MoE router softmax with
top-k. On older GPUs or CPU, Halo's eager paths run instead."""

from __future__ import annotations

import fcntl
import hashlib
import logging
import os
import threading
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import get_default_build_root, load_inline

logger = logging.getLogger(__name__)

_PTX_DTYPES = (torch.bfloat16, torch.float32)

_SUPPORTED_CAPS = ((9, 0), (10, 0))

_ext_lock = threading.Lock()
_ext_module: Any = False
_fallback_logged = False

_MISTRAL4_CPP_SRC = r"""
#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> mistral4_router_softmax_topk_fwd_cuda(
    torch::Tensor logits,
    c10::optional<torch::Tensor> bias,
    int64_t top_k,
    bool norm_topk,
    double scale,
    double eps);

torch::Tensor mistral4_router_softmax_topk_bwd_cuda(
    torch::Tensor gw,
    torch::Tensor logits,
    torch::Tensor topk_idx,
    torch::Tensor lse_log2,
    bool norm_topk,
    double scale,
    double eps);

std::vector<torch::Tensor> mistral4_mla_prep_qkv_fwd_cuda(
    torch::Tensor q_bshd,
    torch::Tensor kv_bshd,
    torch::Tensor krot,
    torch::Tensor cos,
    torch::Tensor sin,
    c10::optional<torch::Tensor> pos,
    int64_t nope,
    int64_t rot,
    int64_t v_dim,
    int64_t v_pad,
    bool inter,
    bool deinter,
    bool out_bshd,
    bool use_pos,
    double beta,
    double orig_pe);

std::vector<torch::Tensor> mistral4_mla_prep_qkv_bwd_cuda(
    torch::Tensor dq,
    torch::Tensor dk,
    torch::Tensor dv,
    torch::Tensor cos,
    torch::Tensor sin,
    c10::optional<torch::Tensor> pos,
    int64_t nope,
    int64_t rot,
    int64_t v_dim,
    bool inter,
    bool deinter,
    bool use_pos,
    double beta,
    double orig_pe);

torch::Tensor slice_pad_last_dim_cuda(torch::Tensor x, int64_t out_dim);
"""

_MISTRAL4_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <stdint.h>
#include <vector>

namespace {

static constexpr float PTX_LOG2E = 1.44269504088896340736f;
static constexpr float PTX_LN2 = 0.69314718055994530942f;

inline int get_num_sms(int dev) {
    static int cached[64] = {0};
    if (dev >= 0 && dev < 64 && cached[dev] > 0) return cached[dev];
    int n = 132;
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    if (n <= 0) n = 132;
    if (dev >= 0 && dev < 64) cached[dev] = n;
    return n;
}

__host__ __device__ __forceinline__ bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

template <typename T>
inline T* tensor_ptr(torch::Tensor& t) {
    return reinterpret_cast<T*>(t.data_ptr());
}

template <typename T>
inline const T* tensor_cptr(const torch::Tensor& t) {
    return reinterpret_cast<const T*>(t.data_ptr());
}

__device__ __forceinline__ float ptx_ex2(float x) {
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_lg2(float x) {
    float y;
    asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_rcp_rn(float x) {
    float y;
    asm volatile("rcp.rn.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_selp(bool pred, float a, float b) {
    float out;
    int pi = pred ? 1 : 0;
    asm volatile(
        "{.reg .pred %%p; setp.ne.s32 %%p, %3, 0; selp.f32 %0, %1, %2, %%p;}"
        : "=f"(out)
        : "f"(a), "f"(b), "r"(pi));
    return out;
}

__device__ __forceinline__ uint4 ptx_ldg128_cs(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void ptx_stg128_cs(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.b32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

template <typename T>
struct VecT;

template <>
struct VecT<float> {
    static constexpr int VEC = 4;
    __device__ __forceinline__ static float to_f(float v) { return v; }
    __device__ __forceinline__ static float from_f(float v) { return v; }
    __device__ __forceinline__ static float rnd(float v) { return v; }
    __device__ __forceinline__ static void ld_cs(const float* p, float o[4]) {
        uint4 r = ptx_ldg128_cs(p);
        o[0] = __uint_as_float(r.x);
        o[1] = __uint_as_float(r.y);
        o[2] = __uint_as_float(r.z);
        o[3] = __uint_as_float(r.w);
    }
    __device__ __forceinline__ static void st_cs(float* p, const float x[4]) {
        ptx_stg128_cs(
            p,
            uint4{
                __float_as_uint(x[0]),
                __float_as_uint(x[1]),
                __float_as_uint(x[2]),
                __float_as_uint(x[3]),
            });
    }
};

template <>
struct VecT<__nv_bfloat16> {
    static constexpr int VEC = 8;
    __device__ __forceinline__ static float to_f(__nv_bfloat16 v) { return __bfloat162float(v); }
    __device__ __forceinline__ static __nv_bfloat16 from_f(float v) { return __float2bfloat16_rn(v); }
    __device__ __forceinline__ static float rnd(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
    __device__ __forceinline__ static void ld_cs(const __nv_bfloat16* p, float o[8]) {
        uint4 r = ptx_ldg128_cs(p);
        uint32_t w[4] = {r.x, r.y, r.z, r.w};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(
                __nv_bfloat162(__ushort_as_bfloat16(w[i] & 0xFFFFu), __ushort_as_bfloat16(w[i] >> 16)));
            o[2 * i] = f.x;
            o[2 * i + 1] = f.y;
        }
    }
    __device__ __forceinline__ static void st_cs(__nv_bfloat16* p, const float x[8]) {
        uint32_t w[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __nv_bfloat162 b2 = __floats2bfloat162_rn(x[2 * i], x[2 * i + 1]);
            uint16_t lo = __bfloat16_as_ushort(b2.x);
            uint16_t hi = __bfloat16_as_ushort(b2.y);
            w[i] = uint32_t(lo) | (uint32_t(hi) << 16);
        }
        ptx_stg128_cs(p, uint4{w[0], w[1], w[2], w[3]});
    }
};

template <typename T, int MI>
__global__ __launch_bounds__(128, 4) void router_topk_fwd_k(
    const T* __restrict__ logits,
    const float* __restrict__ bias,
    int64_t* __restrict__ topk_idx,
    float* __restrict__ topk_w,
    float* __restrict__ lse_out,
    int64_t n_rows,
    int64_t n_experts,
    int64_t row_stride,
    int64_t top_k,
    float routed_scale,
    float eps,
    bool norm_topk) {
    __shared__ int s_idx[4][16];
    __shared__ float s_prob[4][16];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int64_t row = int64_t(blockIdx.x) * 4 + warp; row < n_rows; row += int64_t(gridDim.x) * 4) {
        const T* rp = logits + row * row_stride;
        float x[MI], p[MI], sel[MI];
        float row_max = -INFINITY;
        float sum_exp = 0.0f;
        for (int i = 0; i < MI; ++i) {
            int e = lane + (i << 5);
            x[i] = (e < n_experts) ? VecT<T>::to_f(rp[e]) : -INFINITY;
            row_max = fmaxf(row_max, x[i]);
        }
        row_max = warp_max(row_max);
        for (int i = 0; i < MI; ++i) {
            int e = lane + (i << 5);
            p[i] = (e < n_experts) ? ptx_ex2((x[i] - row_max) * PTX_LOG2E) : 0.0f;
            sum_exp += p[i];
        }
        float total = warp_sum(sum_exp);
        float inv_sum = ptx_rcp_rn(total);
        if (lane == 0) {
            lse_out[row] = row_max * PTX_LOG2E + ptx_lg2(total);
        }
        for (int i = 0; i < MI; ++i) {
            int e = lane + (i << 5);
            p[i] *= inv_sum;
            sel[i] = (e < n_experts) ? (bias ? (p[i] + bias[e]) : p[i]) : -INFINITY;
        }
        float topk_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float best_v = -INFINITY;
            float best_p = 0.0f;
            int best_e = int(n_experts);
            for (int i = 0; i < MI; ++i) {
                int e = lane + (i << 5);
                if (e < n_experts && (sel[i] > best_v || (sel[i] == best_v && e < best_e))) {
                    best_v = sel[i];
                    best_e = e;
                    best_p = p[i];
                }
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, best_v, offset);
                float op = __shfl_xor_sync(0xffffffffu, best_p, offset);
                int oe = __shfl_xor_sync(0xffffffffu, best_e, offset);
                if (ov > best_v || (ov == best_v && oe < best_e)) {
                    best_v = ov;
                    best_e = oe;
                    best_p = op;
                }
            }
            for (int i = 0; i < MI; ++i) {
                if ((lane + (i << 5)) == best_e) sel[i] = -INFINITY;
            }
            if (lane == 0) {
                s_idx[warp][k] = best_e;
                s_prob[warp][k] = best_p;
                topk_sum += best_p;
            }
        }
        if (lane == 0) {
            float sc = norm_topk ? (routed_scale * ptx_rcp_rn(topk_sum + eps)) : routed_scale;
            for (int k = 0; k < top_k; ++k) {
                topk_idx[row * top_k + k] = int64_t(s_idx[warp][k]);
                topk_w[row * top_k + k] = s_prob[warp][k] * sc;
            }
        }
    }
}

template <typename T, int MI>
__global__ __launch_bounds__(128, 4) void router_topk_bwd_k(
    const float* __restrict__ gw,
    const T* __restrict__ logits,
    const int64_t* __restrict__ topk_idx,
    const float* __restrict__ lse_in,
    T* __restrict__ grad_logits,
    int64_t n_rows,
    int64_t n_experts,
    int64_t row_stride,
    int64_t top_k,
    float routed_scale,
    float eps,
    bool norm_topk) {
    __shared__ int s_idx[4][16];
    __shared__ float s_a[4][16], s_pk[4][16], s_gk[4][16];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int64_t row = int64_t(blockIdx.x) * 4 + warp; row < n_rows; row += int64_t(gridDim.x) * 4) {
        const T* rp = logits + row * row_stride;
        T* dp = grad_logits + row * n_experts;
        const float lse = lse_in[row];
        float dpa = 0.0f;
        if (lane == 0) {
            float sum_p = 0.0f;
            float dot_gp = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                int e = int(topk_idx[row * top_k + k]);
                float pe = ptx_ex2(fmaf(VecT<T>::to_f(rp[e]), PTX_LOG2E, -lse));
                float ge = gw[row * top_k + k];
                s_idx[warp][k] = e;
                s_pk[warp][k] = pe;
                s_gk[warp][k] = ge;
                sum_p += pe;
                dot_gp = fmaf(ge, pe, dot_gp);
            }
            float inv_s = norm_topk ? ptx_rcp_rn(sum_p + eps) : 1.0f;
            float center = norm_topk ? (dot_gp * inv_s) : 0.0f;
            float sc = routed_scale * inv_s;
            for (int k = 0; k < top_k; ++k) {
                float a = sc * (s_gk[warp][k] - center);
                s_a[warp][k] = a;
                dpa = fmaf(s_pk[warp][k], a, dpa);
            }
        }
        __syncwarp();
        dpa = __shfl_sync(0xffffffffu, dpa, 0);
        for (int i = 0; i < MI; ++i) {
            int e = lane + (i << 5);
            if (e < n_experts) {
                float ae = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    ae += ptx_selp(e == s_idx[warp][k], s_a[warp][k], 0.0f);
                }
                float pe = ptx_ex2(fmaf(VecT<T>::to_f(rp[e]), PTX_LOG2E, -lse));
                dp[e] = VecT<T>::from_f(pe * (ae - dpa));
            }
        }
        __syncwarp();
    }
}

template <typename T>
__global__ __launch_bounds__(256, 4) void slice_pad_k(
    const T* __restrict__ x,
    T* __restrict__ y,
    int64_t n_rows,
    int64_t in_dim,
    int64_t out_dim,
    int64_t x_stride) {
    constexpr int VEC = VecT<T>::VEC;
    const int64_t step = int64_t(gridDim.x) * 256;
    const int64_t tid = int64_t(blockIdx.x) * 256 + threadIdx.x;
    const int64_t in_vecs = in_dim / VEC;
    const int64_t out_vecs = out_dim / VEC;
    const int64_t x_stride_vecs = x_stride / VEC;
    const int64_t total_vecs = n_rows * out_vecs;
    for (int64_t idx = tid; idx < total_vecs; idx += step) {
        const int64_t row = idx / out_vecs;
        const int64_t col = idx - row * out_vecs;
        uint4 val = (col < in_vecs)
            ? ptx_ldg128_cs(reinterpret_cast<const uint4*>(x) + row * x_stride_vecs + col)
            : uint4{0u, 0u, 0u, 0u};
        ptx_stg128_cs(reinterpret_cast<uint4*>(y) + idx, val);
    }
}

template <typename T>
__device__ __forceinline__ float eval_qscale(
    const int64_t* pos,
    int64_t off,
    float beta,
    float inv_pe,
    int64_t pe_i,
    int pe_sh) {
    if (!pos) return 1.0f;
    const int64_t pi = pos[off];
    float bucket = (pe_sh >= 0 && pi >= 0)
        ? float(pi >> pe_sh)
        : ((pe_i > 0 && pi >= 0) ? float(pi / pe_i) : floorf(float(pi) * inv_pe));
    return VecT<T>::rnd(1.0f + beta * (ptx_lg2(1.0f + bucket) * PTX_LN2));
}

template <typename T>
__global__ __launch_bounds__(256, 3) void mla_fwd_fast_k(
    const T* __restrict__ q_in,
    const T* __restrict__ kv_in,
    const T* __restrict__ kr_in,
    const T* __restrict__ cos_in,
    const T* __restrict__ sin_in,
    const int64_t* __restrict__ pos_in,
    T* __restrict__ q_out,
    T* __restrict__ k_out,
    T* __restrict__ v_out,
    int64_t B,
    int64_t S,
    int64_t H,
    int64_t nope,
    int64_t rot,
    int64_t vd,
    int64_t vpad,
    int64_t qsb,
    int64_t qss,
    int64_t qsh,
    int64_t ksb,
    int64_t kss,
    int64_t ksh,
    int64_t rsb,
    int64_t rss,
    int64_t csb,
    int64_t css,
    int64_t psb,
    int64_t pss,
    bool inter,
    bool deinter,
    bool cos_half,
    bool out_bshd,
    float beta,
    float inv_pe,
    int64_t pe_i,
    int pe_sh) {
    constexpr int VEC = VecT<T>::VEC;
    __shared__ float sc0[32], ss0[32], sc1[32], ss1[32], s_qsc;
    __shared__ uint4 skr_u4[16], sqr_u4[8][16];
    T* skr = reinterpret_cast<T*>(skr_u4);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nv = int(nope / VEC);
    const int vv = int(vd / VEC);
    const int rv = int(rot / VEC);
    const int zv = int((vpad - vd) / VEC);
    const int hrot = int(rot >> 1);
    T* sqt = reinterpret_cast<T*>(sqr_u4[warp]);
    const int64_t qkd = nope + rot;
    const int64_t total_tokens = B * S;
    for (int64_t bs = blockIdx.x; bs < total_tokens; bs += gridDim.x) {
        const int64_t s = bs % S;
        const int64_t b = bs / S;
        const T* cr = cos_in + b * csb + s * css;
        const T* sr = sin_in + b * csb + s * css;
        const T* krs = kr_in + b * rsb + s * rss;
        if (tid == 0) {
            s_qsc = eval_qscale<T>(pos_in, b * psb + s * pss, beta, inv_pe, pe_i, pe_sh);
        }
        if (tid < hrot) {
            int i0 = inter ? (tid << 1) : tid;
            int i1 = inter ? (i0 + 1) : (tid + hrot);
            int o0 = (inter && !deinter) ? (tid << 1) : tid;
            int o1 = (inter && !deinter) ? (o0 + 1) : (tid + hrot);
            int c1i = cos_half ? tid : (tid + hrot);
            float c0 = VecT<T>::to_f(cr[tid]);
            float s0 = VecT<T>::to_f(sr[tid]);
            float c1 = VecT<T>::to_f(cr[c1i]);
            float s1 = VecT<T>::to_f(sr[c1i]);
            float k0 = VecT<T>::to_f(krs[i0]);
            float k1 = VecT<T>::to_f(krs[i1]);
            sc0[tid] = c0;
            ss0[tid] = s0;
            sc1[tid] = c1;
            ss1[tid] = s1;
            skr[o0] = VecT<T>::from_f(k0 * c0 - k1 * s0);
            skr[o1] = VecT<T>::from_f(k1 * c1 + k0 * s1);
        }
        __syncthreads();
        const float qsc = s_qsc;
        for (int64_t h = warp; h < H; h += 8) {
            const T* qs = q_in + b * qsb + s * qss + h * qsh;
            const T* kvs = kv_in + b * ksb + s * kss + h * ksh;
            const int64_t didx = out_bshd ? (bs * H + h) : ((b * H + h) * S + s);
            T* qd = q_out + didx * qkd;
            T* kd = k_out + didx * qkd;
            T* vdst = v_out + didx * vpad;
            if (lane < nv) {
                if (pos_in) {
                    float qv[VEC];
                    VecT<T>::ld_cs(qs + lane * VEC, qv);
                    for (int i = 0; i < VEC; ++i) qv[i] *= qsc;
                    VecT<T>::st_cs(qd + lane * VEC, qv);
                } else {
                    ptx_stg128_cs(
                        reinterpret_cast<uint4*>(qd) + lane,
                        ptx_ldg128_cs(reinterpret_cast<const uint4*>(qs) + lane));
                }
            } else if (lane >= 16 && lane < 16 + nv) {
                ptx_stg128_cs(
                    reinterpret_cast<uint4*>(kd) + (lane - 16),
                    ptx_ldg128_cs(reinterpret_cast<const uint4*>(kvs) + (lane - 16)));
            }
            if (lane < vv) {
                ptx_stg128_cs(
                    reinterpret_cast<uint4*>(vdst) + lane,
                    ptx_ldg128_cs(reinterpret_cast<const uint4*>(kvs + nope) + lane));
            } else if (lane >= 16 && lane < 16 + rv) {
                ptx_stg128_cs(reinterpret_cast<uint4*>(kd + nope) + (lane - 16), skr_u4[lane - 16]);
            } else if (lane >= 16 + rv && lane < 16 + rv + zv) {
                ptx_stg128_cs(reinterpret_cast<uint4*>(vdst + vd) + (lane - 16 - rv), uint4{0u, 0u, 0u, 0u});
            }
            if (lane < rv) {
                sqr_u4[warp][lane] = ptx_ldg128_cs(reinterpret_cast<const uint4*>(qs + nope) + lane);
            }
            __syncwarp();
            float y0 = 0.0f;
            float y1 = 0.0f;
            int o0 = 0;
            int o1 = 0;
            if (lane < hrot) {
                int i0 = inter ? (lane << 1) : lane;
                int i1 = inter ? (i0 + 1) : (lane + hrot);
                o0 = (inter && !deinter) ? (lane << 1) : lane;
                o1 = (inter && !deinter) ? (o0 + 1) : (lane + hrot);
                float q0 = VecT<T>::to_f(sqt[i0]);
                float q1 = VecT<T>::to_f(sqt[i1]);
                y0 = q0 * sc0[lane] - q1 * ss0[lane];
                y1 = q1 * sc1[lane] + q0 * ss1[lane];
                if (pos_in) {
                    y0 = VecT<T>::rnd(y0) * qsc;
                    y1 = VecT<T>::rnd(y1) * qsc;
                }
            }
            __syncwarp();
            if (lane < hrot) {
                sqt[o0] = VecT<T>::from_f(y0);
                sqt[o1] = VecT<T>::from_f(y1);
            }
            __syncwarp();
            if (lane < rv) {
                ptx_stg128_cs(reinterpret_cast<uint4*>(qd + nope) + lane, sqr_u4[warp][lane]);
            }
        }
        __syncthreads();
    }
}

template <typename T>
__global__ __launch_bounds__(256, 3) void mla_bwd_fast_k(
    const T* __restrict__ dq_in,
    const T* __restrict__ dk_in,
    const T* __restrict__ dv_in,
    const T* __restrict__ cos_in,
    const T* __restrict__ sin_in,
    const int64_t* __restrict__ pos_in,
    T* __restrict__ dq_out,
    T* __restrict__ dkv_out,
    T* __restrict__ dkr_out,
    int64_t B,
    int64_t S,
    int64_t H,
    int64_t nope,
    int64_t rot,
    int64_t vd,
    int64_t qsb,
    int64_t qsh,
    int64_t qss,
    int64_t ksb,
    int64_t ksh,
    int64_t kss,
    int64_t vsb,
    int64_t vsh,
    int64_t vss,
    int64_t csb,
    int64_t css,
    int64_t psb,
    int64_t pss,
    bool inter,
    bool deinter,
    bool cos_half,
    float beta,
    float inv_pe,
    int64_t pe_i,
    int pe_sh) {
    constexpr int VEC = VecT<T>::VEC;
    __shared__ float sc0[32], ss0[32], sc1[32], ss1[32], s_qsc, sdk0[8][32], sdk1[8][32];
    __shared__ uint4 sqr_u4[8][16], skg_u4[8][16];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nv = int(nope / VEC);
    const int vv = int(vd / VEC);
    const int rv = int(rot / VEC);
    const int hrot = int(rot >> 1);
    T* sqt = reinterpret_cast<T*>(sqr_u4[warp]);
    T* skt = reinterpret_cast<T*>(skg_u4[warp]);
    const int64_t qkd = nope + rot;
    const int64_t kvd = nope + vd;
    const int64_t total_tokens = B * S;
    for (int64_t bs = blockIdx.x; bs < total_tokens; bs += gridDim.x) {
        const int64_t s = bs % S;
        const int64_t b = bs / S;
        const T* cr = cos_in + b * csb + s * css;
        const T* sr = sin_in + b * csb + s * css;
        if (tid == 0) {
            s_qsc = eval_qscale<T>(pos_in, b * psb + s * pss, beta, inv_pe, pe_i, pe_sh);
        }
        if (tid < hrot) {
            int c1i = cos_half ? tid : (tid + hrot);
            sc0[tid] = VecT<T>::to_f(cr[tid]);
            ss0[tid] = VecT<T>::to_f(sr[tid]);
            sc1[tid] = VecT<T>::to_f(cr[c1i]);
            ss1[tid] = VecT<T>::to_f(sr[c1i]);
        }
        float dk0_r = 0.0f;
        float dk1_r = 0.0f;
        __syncthreads();
        const float qsc = s_qsc;
        for (int64_t h = warp; h < H; h += 8) {
            const T* dqs = dq_in + b * qsb + h * qsh + s * qss;
            const T* dks = dk_in + b * ksb + h * ksh + s * kss;
            const T* dvs = dv_in + b * vsb + h * vsh + s * vss;
            T* dqd = dq_out + (bs * H + h) * qkd;
            T* dkvd = dkv_out + (bs * H + h) * kvd;
            if (lane < nv) {
                if (pos_in) {
                    float qv[VEC];
                    VecT<T>::ld_cs(dqs + lane * VEC, qv);
                    for (int i = 0; i < VEC; ++i) qv[i] *= qsc;
                    VecT<T>::st_cs(dqd + lane * VEC, qv);
                } else {
                    ptx_stg128_cs(
                        reinterpret_cast<uint4*>(dqd) + lane,
                        ptx_ldg128_cs(reinterpret_cast<const uint4*>(dqs) + lane));
                }
            } else if (lane >= 16 && lane < 16 + nv) {
                ptx_stg128_cs(
                    reinterpret_cast<uint4*>(dkvd) + (lane - 16),
                    ptx_ldg128_cs(reinterpret_cast<const uint4*>(dks) + (lane - 16)));
            }
            if (lane < vv) {
                ptx_stg128_cs(
                    reinterpret_cast<uint4*>(dkvd + nope) + lane,
                    ptx_ldg128_cs(reinterpret_cast<const uint4*>(dvs) + lane));
            }
            if (lane < rv) {
                sqr_u4[warp][lane] = ptx_ldg128_cs(reinterpret_cast<const uint4*>(dqs + nope) + lane);
                skg_u4[warp][lane] = ptx_ldg128_cs(reinterpret_cast<const uint4*>(dks + nope) + lane);
            }
            __syncwarp();
            float x0 = 0.0f;
            float x1 = 0.0f;
            int i0 = 0;
            int i1 = 0;
            if (lane < hrot) {
                i0 = inter ? (lane << 1) : lane;
                i1 = inter ? (i0 + 1) : (lane + hrot);
                int o0 = (inter && !deinter) ? (lane << 1) : lane;
                int o1 = (inter && !deinter) ? (o0 + 1) : (lane + hrot);
                float dy0 = VecT<T>::to_f(sqt[o0]);
                float dy1 = VecT<T>::to_f(sqt[o1]);
                if (pos_in) {
                    dy0 *= qsc;
                    dy1 *= qsc;
                }
                x0 = dy0 * sc0[lane] + dy1 * ss1[lane];
                x1 = -dy0 * ss0[lane] + dy1 * sc1[lane];
                dk0_r += VecT<T>::to_f(skt[o0]);
                dk1_r += VecT<T>::to_f(skt[o1]);
            }
            __syncwarp();
            if (lane < hrot) {
                sqt[i0] = VecT<T>::from_f(x0);
                sqt[i1] = VecT<T>::from_f(x1);
            }
            __syncwarp();
            if (lane < rv) {
                ptx_stg128_cs(reinterpret_cast<uint4*>(dqd + nope) + lane, sqr_u4[warp][lane]);
            }
        }
        if (lane < hrot) {
            sdk0[warp][lane] = dk0_r;
            sdk1[warp][lane] = dk1_r;
        }
        __syncthreads();
        if (warp == 0 && lane < hrot) {
            T* dst = dkr_out + bs * rot;
            int i0 = inter ? (lane << 1) : lane;
            int i1 = inter ? (i0 + 1) : (lane + hrot);
            float s0a = 0.0f;
            float s1a = 0.0f;
            for (int w = 0; w < 8; ++w) {
                s0a += sdk0[w][lane];
                s1a += sdk1[w][lane];
            }
            dst[i0] = VecT<T>::from_f(s0a * sc0[lane] + s1a * ss1[lane]);
            dst[i1] = VecT<T>::from_f(-s0a * ss0[lane] + s1a * sc1[lane]);
        }
        __syncthreads();
    }
}

inline void resolve_pe(double ope, float& ipe, int64_t& pei, int& pesh) {
    ipe = (ope > 0.0) ? float(1.0 / ope) : 0.0f;
    pei = (ope > 0.0) ? int64_t(ope) : 0;
    pesh = -1;
    if (pei > 0 && double(pei) == ope && (pei & (pei - 1)) == 0) {
        pesh = __builtin_ctzll(static_cast<unsigned long long>(pei));
    }
}

template <typename Fn>
inline void dispatch_t(torch::ScalarType dt, Fn&& fn) {
    if (dt == torch::kBFloat16) {
        fn(__nv_bfloat16{});
    } else {
        fn(float{});
    }
}

template <typename Fn>
inline void dispatch_mi(int64_t n_experts, Fn&& fn) {
    if (n_experts <= 128) {
        fn(std::integral_constant<int, 4>{});
    } else {
        fn(std::integral_constant<int, 8>{});
    }
}

}  // namespace

std::vector<torch::Tensor> mistral4_router_softmax_topk_fwd_cuda(
    torch::Tensor logits,
    c10::optional<torch::Tensor> bias,
    int64_t top_k,
    bool norm_topk,
    double scale,
    double eps) {
    c10::cuda::CUDAGuard cg(logits.device());
    const int64_t n_rows = logits.size(0);
    const int64_t n_experts = logits.size(1);
    auto idx = torch::empty({n_rows, top_k}, logits.options().dtype(torch::kInt64));
    auto w = torch::empty({n_rows, top_k}, logits.options().dtype(torch::kFloat32));
    auto lse = torch::empty({n_rows}, logits.options().dtype(torch::kFloat32));
    if (n_rows == 0) return {idx, w, lse};
    const bool has_bias = bias.has_value() && bias.value().defined();
    torch::Tensor bf = has_bias ? bias.value().contiguous().to(torch::kFloat32) : torch::Tensor();
    const int dev = logits.device().index();
    const int64_t nsm = get_num_sms(dev);
    const int64_t grid = std::min<int64_t>((n_rows + 3) / 4, nsm * 16);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev);
    dispatch_t(logits.scalar_type(), [&](auto tag) {
        using T = decltype(tag);
        dispatch_mi(n_experts, [&](auto mi) {
            router_topk_fwd_k<T, decltype(mi)::value><<<grid, 128, 0, st>>>(
                tensor_cptr<T>(logits),
                has_bias ? bf.data_ptr<float>() : nullptr,
                idx.data_ptr<int64_t>(),
                w.data_ptr<float>(),
                lse.data_ptr<float>(),
                n_rows,
                n_experts,
                logits.stride(0),
                top_k,
                float(scale),
                float(eps),
                norm_topk);
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {idx, w, lse};
}

torch::Tensor mistral4_router_softmax_topk_bwd_cuda(
    torch::Tensor gw,
    torch::Tensor logits,
    torch::Tensor topk_idx,
    torch::Tensor lse_log2,
    bool norm_topk,
    double scale,
    double eps) {
    c10::cuda::CUDAGuard cg(logits.device());
    const int64_t n_rows = logits.size(0);
    const int64_t n_experts = logits.size(1);
    const int64_t top_k = topk_idx.size(1);
    auto dl = torch::empty({n_rows, n_experts}, logits.options());
    if (n_rows == 0) return dl;
    auto gwf = gw.contiguous().to(torch::kFloat32);
    const int dev = logits.device().index();
    const int64_t nsm = get_num_sms(dev);
    const int64_t grid = std::min<int64_t>((n_rows + 3) / 4, nsm * 16);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev);
    dispatch_t(logits.scalar_type(), [&](auto tag) {
        using T = decltype(tag);
        dispatch_mi(n_experts, [&](auto mi) {
            router_topk_bwd_k<T, decltype(mi)::value><<<grid, 128, 0, st>>>(
                gwf.data_ptr<float>(),
                tensor_cptr<T>(logits),
                topk_idx.data_ptr<int64_t>(),
                lse_log2.data_ptr<float>(),
                tensor_ptr<T>(dl),
                n_rows,
                n_experts,
                logits.stride(0),
                top_k,
                float(scale),
                float(eps),
                norm_topk);
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dl;
}

torch::Tensor slice_pad_last_dim_cuda(torch::Tensor x, int64_t out_dim) {
    c10::cuda::CUDAGuard cg(x.device());
    const int64_t n_rows = x.size(0);
    const int64_t in_dim = x.size(1);
    const int64_t x_stride = x.stride(0);
    auto y = torch::empty({n_rows, out_dim}, x.options());
    if (n_rows == 0 || out_dim == 0) return y;
    const int dev = x.device().index();
    const int64_t nsm = get_num_sms(dev);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev);
    dispatch_t(x.scalar_type(), [&](auto tag) {
        using T = decltype(tag);
        constexpr int VEC = VecT<T>::VEC;
        const T* xp = tensor_cptr<T>(x);
        T* yp = tensor_ptr<T>(y);
        TORCH_CHECK(
            (in_dim % VEC) == 0 && (out_dim % VEC) == 0 && (x_stride % VEC) == 0
            && is_aligned16(xp) && is_aligned16(yp),
            "slice_pad_last_dim_cuda requires 16-byte alignment and vector-divisible widths");
        const int64_t total_vecs = n_rows * (out_dim / VEC);
        const int grid = int(std::min<int64_t>(nsm * 8, (total_vecs + 255) / 256));
        slice_pad_k<T><<<grid, 256, 0, st>>>(xp, yp, n_rows, in_dim, out_dim, x_stride);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

std::vector<torch::Tensor> mistral4_mla_prep_qkv_fwd_cuda(
    torch::Tensor q,
    torch::Tensor kv,
    torch::Tensor kr,
    torch::Tensor cos,
    torch::Tensor sin,
    c10::optional<torch::Tensor> pos,
    int64_t nope,
    int64_t rot,
    int64_t vd,
    int64_t vpad,
    bool inter,
    bool deinter,
    bool out_bshd,
    bool use_pos,
    double beta,
    double ope) {
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16, "bfloat16 inputs required");
    TORCH_CHECK(rot <= 64 && vpad >= vd, "rot <= 64 and vpad >= vd required");
    TORCH_CHECK(
        nope % 8 == 0 && rot % 8 == 0 && vd % 8 == 0 && vpad % 8 == 0
        && nope <= 128 && vd <= 128 && rot + vpad - vd <= 128,
        "head dims must be multiples of 8 and fit one warp of 16-byte lanes");
    c10::cuda::CUDAGuard cg(q.device());
    const int64_t B = q.size(0);
    const int64_t S = q.size(1);
    const int64_t H = q.size(2);
    const int64_t qkd = nope + rot;
    auto qo = out_bshd ? torch::empty({B, S, H, qkd}, q.options()) : torch::empty({B, H, S, qkd}, q.options());
    auto ko = out_bshd ? torch::empty({B, S, H, qkd}, q.options()) : torch::empty({B, H, S, qkd}, q.options());
    auto vo = out_bshd ? torch::empty({B, S, H, vpad}, q.options()) : torch::empty({B, H, S, vpad}, q.options());
    if (B * S * H == 0) return {qo, ko, vo};
    const int dev = q.device().index();
    const int64_t nsm = get_num_sms(dev);
    const bool upos = use_pos && pos.has_value() && pos.value().defined();
    torch::Tensor pi = upos ? pos.value().contiguous().to(torch::kInt64) : torch::Tensor();
    const int64_t psb = upos ? ((pi.size(0) == 1) ? 0 : pi.stride(0)) : 0;
    const int64_t pss = upos ? pi.stride(1) : 0;
    const int64_t csb = (cos.size(0) == 1) ? 0 : cos.stride(0);
    const int64_t grid = std::min<int64_t>(B * S, nsm * 8);
    float ipe;
    int64_t pei;
    int pesh;
    resolve_pe(ope, ipe, pei, pesh);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev);
    dispatch_t(q.scalar_type(), [&](auto tag) {
        using T = decltype(tag);
        mla_fwd_fast_k<T><<<grid, 256, 0, st>>>(
            tensor_cptr<T>(q),
            tensor_cptr<T>(kv),
            tensor_cptr<T>(kr),
            tensor_cptr<T>(cos),
            tensor_cptr<T>(sin),
            upos ? pi.data_ptr<int64_t>() : nullptr,
            tensor_ptr<T>(qo),
            tensor_ptr<T>(ko),
            tensor_ptr<T>(vo),
            B,
            S,
            H,
            nope,
            rot,
            vd,
            vpad,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            kv.stride(0),
            kv.stride(1),
            kv.stride(2),
            kr.stride(0),
            kr.stride(1),
            csb,
            cos.stride(1),
            psb,
            pss,
            inter,
            deinter,
            cos.size(2) == (rot >> 1),
            out_bshd,
            float(beta),
            ipe,
            pei,
            pesh);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {qo, ko, vo};
}

std::vector<torch::Tensor> mistral4_mla_prep_qkv_bwd_cuda(
    torch::Tensor dq,
    torch::Tensor dk,
    torch::Tensor dv,
    torch::Tensor cos,
    torch::Tensor sin,
    c10::optional<torch::Tensor> pos,
    int64_t nope,
    int64_t rot,
    int64_t vd,
    bool inter,
    bool deinter,
    bool use_pos,
    double beta,
    double ope) {
    TORCH_CHECK(dq.scalar_type() == torch::kBFloat16, "bfloat16 inputs required");
    TORCH_CHECK(rot <= 64, "rot <= 64 required");
    TORCH_CHECK(
        nope % 8 == 0 && rot % 8 == 0 && vd % 8 == 0 && nope <= 128 && vd <= 128,
        "head dims must be multiples of 8 and fit one warp of 16-byte lanes");
    c10::cuda::CUDAGuard cg(dq.device());
    const int64_t B = dq.size(0);
    const int64_t H = dq.size(1);
    const int64_t S = dq.size(2);
    auto dqb = torch::empty({B, S, H, nope + rot}, dq.options());
    auto dkvb = torch::empty({B, S, H, nope + vd}, dq.options());
    auto dkr = torch::empty({B, S, rot}, dq.options());
    if (B * S * H == 0) return {dqb, dkvb, dkr};
    const int dev = dq.device().index();
    const int64_t nsm = get_num_sms(dev);
    const bool upos = use_pos && pos.has_value() && pos.value().defined();
    torch::Tensor pi = upos ? pos.value().contiguous().to(torch::kInt64) : torch::Tensor();
    const int64_t psb = upos ? ((pi.size(0) == 1) ? 0 : pi.stride(0)) : 0;
    const int64_t pss = upos ? pi.stride(1) : 0;
    const int64_t csb = (cos.size(0) == 1) ? 0 : cos.stride(0);
    const int64_t grid = std::min<int64_t>(B * S, nsm * 8);
    float ipe;
    int64_t pei;
    int pesh;
    resolve_pe(ope, ipe, pei, pesh);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev);
    dispatch_t(dq.scalar_type(), [&](auto tag) {
        using T = decltype(tag);
        mla_bwd_fast_k<T><<<grid, 256, 0, st>>>(
            tensor_cptr<T>(dq),
            tensor_cptr<T>(dk),
            tensor_cptr<T>(dv),
            tensor_cptr<T>(cos),
            tensor_cptr<T>(sin),
            upos ? pi.data_ptr<int64_t>() : nullptr,
            tensor_ptr<T>(dqb),
            tensor_ptr<T>(dkvb),
            tensor_ptr<T>(dkr),
            B,
            S,
            H,
            nope,
            rot,
            vd,
            dq.stride(0),
            dq.stride(1),
            dq.stride(2),
            dk.stride(0),
            dk.stride(1),
            dk.stride(2),
            dv.stride(0),
            dv.stride(1),
            dv.stride(2),
            csb,
            cos.stride(1),
            psb,
            pss,
            inter,
            deinter,
            cos.size(2) == (rot >> 1),
            float(beta),
            ipe,
            pei,
            pesh);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dqb, dkvb, dkr};
}
"""

_EXT_FUNCS = [
    "mistral4_router_softmax_topk_fwd_cuda",
    "mistral4_router_softmax_topk_bwd_cuda",
    "mistral4_mla_prep_qkv_fwd_cuda",
    "mistral4_mla_prep_qkv_bwd_cuda",
    "slice_pad_last_dim_cuda",
]


def _current_cuda_capability() -> tuple[int, int]:
    return torch.cuda.get_device_capability(torch.device("cuda", torch.cuda.current_device()))


def _gencode_flag(cap: tuple[int, int]) -> str:
    arch = "90a" if cap == (9, 0) else f"{cap[0]}{cap[1]}"
    return f"-gencode=arch=compute_{arch},code=sm_{arch}"


def _log_fallback_once(reason: str | None = None) -> None:
    global _fallback_logged
    if _fallback_logged:
        return
    _fallback_logged = True
    if reason is None:
        if torch.cuda.is_available():
            cap = _current_cuda_capability()
            reason = f"the GPU has compute capability {cap[0]}.{cap[1]} and supported capabilities are 9.0 and 10.0"
        else:
            reason = "CUDA is not available"
    logger.info(
        "The Mistral Small 4 SM90+ kernels are not in use: %s. Halo's own kernels run instead.",
        reason,
    )


def get_mistral4_ptx_ext(force_reload: bool = False) -> Any:
    """Compile once under an OS flock and return the SM90+ Mistral Small 4 extension, or ``None`` if unavailable."""
    global _ext_module
    if _ext_module is not False and not force_reload:
        return _ext_module
    if not (torch.cuda.is_available() and _current_cuda_capability() in _SUPPORTED_CAPS):
        _ext_module = None
        _log_fallback_once()
        return None
    with _ext_lock:
        if _ext_module is not False and not force_reload:
            return _ext_module
        cap = _current_cuda_capability()
        gencode = _gencode_flag(cap)
        sig = hashlib.sha256((_MISTRAL4_CPP_SRC + _MISTRAL4_CUDA_SRC + gencode).encode("utf-8")).hexdigest()[:12]
        ext_name = f"halo_mistral4_ptx_ext_{cap[0]}{cap[1]}_{sig}"
        build_root = os.environ.get("TORCH_EXTENSIONS_DIR") or get_default_build_root()
        build_dir = os.path.join(build_root, ext_name)
        os.makedirs(build_dir, exist_ok=True)
        try:
            with open(os.path.join(build_root, f"{ext_name}.lock"), "w", encoding="utf-8") as lock_f:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
                try:
                    if _ext_module is False or force_reload:
                        _ext_module = load_inline(
                            name=ext_name,
                            cpp_sources=_MISTRAL4_CPP_SRC,
                            cuda_sources=_MISTRAL4_CUDA_SRC,
                            functions=_EXT_FUNCS,
                            build_directory=build_dir,
                            extra_cflags=["-O3"],
                            extra_cuda_cflags=[
                                gencode,
                                "-O3",
                                "--expt-relaxed-constexpr",
                                "--threads=8",
                            ],
                            verbose=False,
                        )
                finally:
                    fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        except Exception as exc:
            _ext_module = None
            _log_fallback_once(f"extension build failed ({type(exc).__name__}: {exc})")
        return _ext_module


def mla_dims_supported(nope_dim: int, rot_dim: int, v_dim: int, v_pad_dim: int) -> bool:
    """Whether ``(nope_dim, rot_dim, v_dim, v_pad_dim)`` satisfies the 16-byte lane layout of ``mla_fwd_fast_k``."""
    return (
        0 < rot_dim <= 64
        and 0 < nope_dim <= 128
        and 0 < v_dim <= 128
        and v_pad_dim >= v_dim
        and (rot_dim + v_pad_dim - v_dim) <= 128
        and nope_dim % 8 == 0
        and rot_dim % 8 == 0
        and v_dim % 8 == 0
        and v_pad_dim % 8 == 0
    )


class _PTXSlicePadLastDimFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, out_dim: int) -> torch.Tensor:
        ctx.in_dim, ctx.shape = x.shape[-1], x.shape
        x2 = x.reshape(-1, ctx.in_dim) if x.is_contiguous() else x.contiguous().view(-1, ctx.in_dim)
        return get_mistral4_ptx_ext().slice_pad_last_dim_cuda(x2, int(out_dim)).view(*ctx.shape[:-1], int(out_dim))

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        g2 = (
            grad_out.reshape(-1, grad_out.shape[-1])
            if grad_out.is_contiguous()
            else grad_out.contiguous().view(-1, grad_out.shape[-1])
        )
        return get_mistral4_ptx_ext().slice_pad_last_dim_cuda(g2, int(ctx.in_dim)).view(*ctx.shape), None


def ptx_slice_pad_last_dim(x: torch.Tensor, out_dim: int) -> torch.Tensor:
    """Single-launch 128-bit streaming slice or zero-pad along the last dimension."""
    in_dim = x.shape[-1]
    if in_dim == out_dim:
        return x
    vec = 8 if x.dtype == torch.bfloat16 else 4
    if (
        x.is_cuda
        and x.dtype in _PTX_DTYPES
        and in_dim % vec == 0
        and out_dim % vec == 0
        and (x.data_ptr() & 15) == 0
        and get_mistral4_ptx_ext() is not None
    ):
        return _PTXSlicePadLastDimFn.apply(x, int(out_dim))
    return x[..., :out_dim].contiguous() if out_dim < in_dim else F.pad(x, (0, out_dim - in_dim))


class _PTXMistral4MLAPrepQKVFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        kv: torch.Tensor,
        kr: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos: torch.Tensor | None,
        cfg: tuple,
    ):
        nope, rot, vd, vpad, inter, deinter, obshd, upos, beta, ope = cfg
        seqlen = q.shape[1]
        if cos.ndim == 2:
            cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
        elif cos.ndim == 4:
            dim = 1 if cos.shape[1] == 1 else 2
            cos, sin = cos.squeeze(dim), sin.squeeze(dim)
        c3 = (
            cos
            if (cos.shape[1] == seqlen and cos.dtype == q.dtype and cos.is_contiguous())
            else cos[:, :seqlen, :].contiguous().to(q.dtype)
        )
        s3 = (
            sin
            if (sin.shape[1] == seqlen and sin.dtype == q.dtype and sin.is_contiguous())
            else sin[:, :seqlen, :].contiguous().to(q.dtype)
        )
        qo, ko, vo = get_mistral4_ptx_ext().mistral4_mla_prep_qkv_fwd_cuda(
            q, kv, kr, c3, s3, pos, nope, rot, vd, vpad, inter, deinter, obshd, upos, beta, ope
        )
        ctx.save_for_backward(c3, s3, pos if pos is not None else torch.empty(0, device=q.device))
        ctx.meta = (pos is not None, nope, rot, vd, inter, deinter, upos, beta, ope)
        return (qo.transpose(1, 2), ko.transpose(1, 2), vo.transpose(1, 2)) if obshd else (qo, ko, vo)

    @staticmethod
    def backward(ctx: Any, dqo: torch.Tensor, dko: torch.Tensor, dvo: torch.Tensor):
        c3, s3, pt = ctx.saved_tensors
        hpos, *rest = ctx.meta
        dqi, dki, dvi = (
            t if (t.stride(-1) == 1 and all(s > 0 for s in t.stride())) else t.contiguous() for t in (dqo, dko, dvo)
        )
        c3d = c3 if c3.dtype == dqi.dtype else c3.to(dqi.dtype)
        s3d = s3 if s3.dtype == dqi.dtype else s3.to(dqi.dtype)
        dqb, dkvb, dkr = get_mistral4_ptx_ext().mistral4_mla_prep_qkv_bwd_cuda(
            dqi, dki, dvi, c3d, s3d, pt if hpos else None, *rest
        )
        return dqb, dkvb, dkr, None, None, None, None


def eager_mistral4_mla_prep_qkv(
    q_bshd: torch.Tensor,
    kv_bshd: torch.Tensor,
    k_rot_shared: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    position_ids: torch.Tensor | None = None,
    nope_dim: int,
    rot_dim: int,
    v_dim: int,
    v_pad_dim: int | None = None,
    interleaved: bool = True,
    deinterleave_out: bool = True,
    out_bshd: bool = False,
    beta: float = 0.0,
    orig_max_pe: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Eager PyTorch reference and fallback for ``ptx_mistral4_mla_prep_qkv``."""
    bsz, seqlen, n_heads, _ = q_bshd.shape
    hrot = rot_dim // 2
    if cos.ndim == 2:
        cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    elif cos.ndim == 4:
        dim = 1 if cos.shape[1] == 1 else 2
        cos, sin = cos.squeeze(dim), sin.squeeze(dim)
    c3 = cos[:, :seqlen, :].to(torch.float32)
    s3 = sin[:, :seqlen, :].to(torch.float32)
    c0, s0 = c3[..., :hrot], s3[..., :hrot]
    c1, s1 = (c0, s0) if c3.shape[-1] == hrot else (c3[..., hrot:rot_dim], s3[..., hrot:rot_dim])

    def _apply_rope(x: torch.Tensor, expand_heads: bool) -> torch.Tensor:
        xf = x.to(torch.float32)
        x0, x1 = (xf[..., 0::2], xf[..., 1::2]) if interleaved else (xf[..., :hrot], xf[..., hrot:])
        cc0, ss0 = (c0.unsqueeze(2), s0.unsqueeze(2)) if expand_heads else (c0, s0)
        cc1, ss1 = (c1.unsqueeze(2), s1.unsqueeze(2)) if expand_heads else (c1, s1)
        y0 = x0 * cc0 - x1 * ss0
        y1 = x1 * cc1 + x0 * ss1
        if interleaved and not deinterleave_out:
            return torch.stack((y0, y1), dim=-1).flatten(-2)
        return torch.cat((y0, y1), dim=-1)

    q_nope = q_bshd[..., :nope_dim]
    q_rot = _apply_rope(q_bshd[..., nope_dim : nope_dim + rot_dim], expand_heads=True).to(q_bshd.dtype)
    if position_ids is not None and beta != 0.0 and orig_max_pe > 0.0:
        bucket = torch.floor(position_ids.to(torch.float32) / float(orig_max_pe))
        qsc = (1.0 + float(beta) * torch.log(1.0 + bucket)).to(q_bshd.dtype).unsqueeze(-1).unsqueeze(-1)
        q_nope = (q_nope.to(torch.float32) * qsc.to(torch.float32)).to(q_bshd.dtype)
        q_rot = (q_rot.to(torch.float32) * qsc.to(torch.float32)).to(q_bshd.dtype)

    k_nope = kv_bshd[..., :nope_dim]
    k_rot = _apply_rope(k_rot_shared[..., :rot_dim], expand_heads=False).to(q_bshd.dtype)
    k_rot = k_rot.unsqueeze(2).expand(bsz, seqlen, n_heads, rot_dim)
    v = kv_bshd[..., nope_dim : nope_dim + v_dim]
    vp = int(v_pad_dim) if (v_pad_dim is not None and int(v_pad_dim) > int(v_dim)) else int(v_dim)
    if vp > v_dim:
        v = F.pad(v, (0, vp - v_dim))

    q_out = torch.cat((q_nope, q_rot), dim=-1)
    k_out = torch.cat((k_nope, k_rot), dim=-1)
    if out_bshd:
        return q_out.transpose(1, 2), k_out.transpose(1, 2), v.transpose(1, 2)
    return q_out.transpose(1, 2).contiguous(), k_out.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()


def ptx_mistral4_mla_prep_qkv(
    q_bshd: torch.Tensor,
    kv_bshd: torch.Tensor,
    k_rot_shared: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    position_ids: torch.Tensor | None = None,
    nope_dim: int,
    rot_dim: int,
    v_dim: int,
    v_pad_dim: int | None = None,
    interleaved: bool = True,
    deinterleave_out: bool = True,
    out_bshd: bool = False,
    beta: float = 0.0,
    orig_max_pe: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Token-per-CTA fused MLA Q/K/V preparation (interleaved YaRN RoPE + Llama-4 log-scale Q + V pad)."""
    vp = int(v_pad_dim) if (v_pad_dim is not None and int(v_pad_dim) > int(v_dim)) else int(v_dim)
    if not (
        q_bshd.is_cuda
        and q_bshd.dtype in _PTX_DTYPES
        and mla_dims_supported(int(nope_dim), int(rot_dim), int(v_dim), vp)
        and get_mistral4_ptx_ext() is not None
    ):
        return eager_mistral4_mla_prep_qkv(
            q_bshd,
            kv_bshd,
            k_rot_shared,
            cos,
            sin,
            position_ids=position_ids,
            nope_dim=nope_dim,
            rot_dim=rot_dim,
            v_dim=v_dim,
            v_pad_dim=vp,
            interleaved=interleaved,
            deinterleave_out=deinterleave_out,
            out_bshd=out_bshd,
            beta=beta,
            orig_max_pe=orig_max_pe,
        )
    upos = (position_ids is not None) and (beta != 0.0) and (orig_max_pe > 0.0)
    cfg = (
        int(nope_dim),
        int(rot_dim),
        int(v_dim),
        vp,
        bool(interleaved),
        bool(deinterleave_out),
        bool(out_bshd),
        bool(upos),
        float(beta),
        float(orig_max_pe),
    )
    return _PTXMistral4MLAPrepQKVFn.apply(q_bshd, kv_bshd, k_rot_shared, cos, sin, position_ids, cfg)


class _PTXMistral4RouterSoftmaxTopKFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, logits: torch.Tensor, bias: torch.Tensor | None, cfg: tuple):
        lc = logits if logits.stride(-1) == 1 else logits.contiguous()
        idx, w, lse = get_mistral4_ptx_ext().mistral4_router_softmax_topk_fwd_cuda(lc, bias, *cfg)
        ctx.save_for_backward(lc, idx, lse)
        ctx.meta = cfg[1:]
        ctx.mark_non_differentiable(idx)
        return idx, w

    @staticmethod
    def backward(ctx: Any, _gi: Any, grad_w: torch.Tensor):
        logits, idx, lse = ctx.saved_tensors
        return (
            get_mistral4_ptx_ext().mistral4_router_softmax_topk_bwd_cuda(grad_w, logits, idx, lse, *ctx.meta),
            None,
            None,
        )


def ptx_mistral4_router_softmax_topk(
    logits: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    top_k: int,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
    eps: float = 1e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Warp-per-token fused router softmax, transient bias add, top-k selection, renormalization, and scaling."""
    if (
        logits.is_cuda
        and logits.dtype in _PTX_DTYPES
        and 0 < int(top_k) <= min(16, logits.shape[-1])
        and logits.shape[-1] <= 256
        and get_mistral4_ptx_ext() is not None
    ):
        cfg = (int(top_k), bool(norm_topk_prob), float(routed_scaling_factor), float(eps))
        return _PTXMistral4RouterSoftmaxTopKFn.apply(logits, bias, cfg)
    probs = F.softmax(logits.float(), dim=-1)
    scores = probs.detach() + (bias.to(probs.dtype) if bias is not None else 0)
    idx = torch.topk(scores, int(top_k), dim=-1, sorted=True)[1]
    w = probs.gather(-1, idx)
    if norm_topk_prob:
        w = w / (w.sum(dim=-1, keepdim=True) + float(eps))
    return idx, w * float(routed_scaling_factor)


def warm_mistral4_ptx_kernels(model: nn.Module) -> None:
    """Compile and warm the SM90+ Mistral Small 4 MLA and router kernels during post-load finalization."""
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    if getattr(text_cfg, "model_type", None) != "mistral4" or not torch.cuda.is_available():
        return
    if get_mistral4_ptx_ext() is None:
        return
    dev = next((p.device for p in model.parameters() if p.is_cuda), None)
    if dev is None:
        return
    q = torch.zeros((1, 2, 1, 192), device=dev, dtype=torch.bfloat16, requires_grad=True)
    kv = torch.zeros((1, 2, 1, 256), device=dev, dtype=torch.bfloat16, requires_grad=True)
    kr = torch.zeros((1, 2, 64), device=dev, dtype=torch.bfloat16, requires_grad=True)
    cos = torch.ones((1, 2, 64), device=dev, dtype=torch.bfloat16)
    sin = torch.zeros((1, 2, 64), device=dev, dtype=torch.bfloat16)
    pos = torch.arange(2, device=dev, dtype=torch.long).unsqueeze(0)
    qo, ko, vo = ptx_mistral4_mla_prep_qkv(
        q,
        kv,
        kr,
        cos,
        sin,
        position_ids=pos,
        nope_dim=128,
        rot_dim=64,
        v_dim=128,
        v_pad_dim=192,
        beta=0.1,
        orig_max_pe=8192.0,
    )
    cropped = ptx_slice_pad_last_dim(vo, 128)
    (qo.sum() + ko.sum() + cropped.sum()).backward()
    logits = torch.zeros((2, 128), device=dev, dtype=torch.bfloat16, requires_grad=True)
    _, weights = ptx_mistral4_router_softmax_topk(logits, None, top_k=4)
    (weights * torch.arange(1, 5, device=dev, dtype=weights.dtype)).sum().backward()
