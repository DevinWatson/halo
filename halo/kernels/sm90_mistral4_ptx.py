"""Unified Hopper (sm_90a) CUDA C++ + Inline PTX kernels for Mistral Small 4 (119B MoE + MLA).

Single-extension, zero-spill, zero-atomic, bitwise-deterministic kernels: RMSNorm/AddRMSNorm
(Last-CTA bwd), L2-pinned overlapped active-token FLCE, GLU+act bwd, MoE permute/sort, BF16xFP32
router GEMM, warp router softmax+top-k, and zero-copy BSHD MLA Q/K/V prep.
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import tempfile
import threading
import weakref
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

LABEL_IGNORE_INDEX = -100
DEFAULT_CHUNK_ROWS = 4096
MAX_CHUNK_BUFFER_BYTES = 1024 * 1024 * 1024
_HALF_DTYPES = (torch.bfloat16,)
_PTX_DTYPES = (torch.bfloat16, torch.float32)

_ext_lock = threading.Lock()
_ext_module: Any = None
_active_streams: dict[int, torch.cuda.Stream] = {}
_active_count_cpu: dict[int, torch.Tensor] = {}


@dataclass
class _ActiveLabelPlan:
    active_idx: torch.Tensor
    active_labels: torch.Tensor
    count_cpu: torch.Tensor
    done_ev: torch.cuda.Event
    n_total: int
    vocab_size: int
    ignore_index: int


_MISTRAL4_CPP_SRC = r"""
#include <torch/extension.h>
#include <vector>
std::vector<torch::Tensor> rmsnorm_fwd_cuda(torch::Tensor x, c10::optional<torch::Tensor> r,
        c10::optional<torch::Tensor> w, double eps, double off, bool fp32_mul);
std::vector<torch::Tensor> rmsnorm_bwd_cuda(torch::Tensor dy, c10::optional<torch::Tensor> dh, torch::Tensor x,
        c10::optional<torch::Tensor> w, torch::Tensor rstd, double off, bool need_dw);
std::vector<torch::Tensor> compact_active_labels_cuda(torch::Tensor labels, torch::Tensor count_cpu, int64_t
        vocab_size, int64_t ignore_index);
void scatter_active_rows_cuda(torch::Tensor src, torch::Tensor active_idx, torch::Tensor dst);
void rowwise_softcap_ce_inplace_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor loss_out,
        c10::optional<torch::Tensor> corr_out, c10::optional<torch::Tensor> gscale, int64_t ignore_index, double
        softcap, bool has_softcap, bool write_grad);
torch::Tensor glu_strided_fwd_cuda(torch::Tensor gate, torch::Tensor up, int64_t act, double alpha, double limit, bool
        clamp_act, bool up_p1);
void glu_strided_bwd_cuda(torch::Tensor gate, torch::Tensor up, torch::Tensor dout, torch::Tensor dgate, torch::Tensor
        dup, c10::optional<torch::Tensor> act_out, int64_t act, double alpha, double limit, bool clamp_act, bool
        up_p1);
torch::Tensor moe_gather_permute_fwd_cuda(torch::Tensor tokens, torch::Tensor sorted_idx);
torch::Tensor moe_gather_reduce_cuda(torch::Tensor src, torch::Tensor inv_map, c10::optional<torch::Tensor> w,
        c10::optional<torch::Tensor> add1, c10::optional<torch::Tensor> add2);
std::vector<torch::Tensor> moe_weighted_unpermute_bwd_cuda(torch::Tensor grad_out, c10::optional<torch::Tensor>
        exp_out, torch::Tensor w, torch::Tensor tok_idx, bool need_wg);
std::vector<torch::Tensor> moe_route_hist_scan_cuda(torch::Tensor experts, int64_t n_local, int64_t n_valid);
std::vector<torch::Tensor> moe_route_place_cuda(torch::Tensor experts, torch::Tensor w, torch::Tensor shift, int64_t
        n_local, int64_t n_valid);
std::vector<torch::Tensor> mistral4_router_softmax_topk_fwd_cuda(torch::Tensor logits, c10::optional<torch::Tensor>
        bias, int64_t top_k, bool norm_topk, double scale, double eps);
torch::Tensor mistral4_router_softmax_topk_bwd_cuda(torch::Tensor gw, torch::Tensor logits, torch::Tensor topk_idx,
        torch::Tensor lse_log2, bool norm_topk, double scale, double eps);
std::vector<torch::Tensor> mistral4_mla_prep_qkv_fwd_cuda(torch::Tensor q_bshd, torch::Tensor kv_bshd, torch::Tensor
        krot, torch::Tensor cos, torch::Tensor sin, c10::optional<torch::Tensor> pos, int64_t nope, int64_t rot,
        int64_t v_dim, int64_t v_pad, bool inter, bool deinter, bool out_bshd, bool use_pos, double beta, double
        orig_pe);
std::vector<torch::Tensor> mistral4_mla_prep_qkv_bwd_cuda(torch::Tensor dq, torch::Tensor dk, torch::Tensor dv,
        torch::Tensor cos, torch::Tensor sin, c10::optional<torch::Tensor> pos, int64_t nope, int64_t rot, int64_t
        v_dim, bool inter, bool deinter, bool use_pos, double beta, double orig_pe);
torch::Tensor persistent_grad_norm_sq_cuda(std::vector<torch::Tensor> tensors);
void fused_adamw_step_cuda(std::vector<torch::Tensor> params, std::vector<torch::Tensor> grads,
        std::vector<torch::Tensor> exp_avgs, std::vector<torch::Tensor> exp_avg_sqs, std::vector<torch::Tensor>
        bf16_outs, c10::optional<torch::Tensor> clip_coef, double lr, double beta1, double beta2, double eps, double
        weight_decay, int64_t step, int64_t grid_mul, int64_t flags);
void scale_if_not_one_inplace_cuda(torch::Tensor x, torch::Tensor scale);
torch::Tensor cast_dtype_cuda(torch::Tensor x, bool to_bf16, int64_t grid_mul);
std::vector<torch::Tensor> cast_bf16_f32_with_norm_cuda(torch::Tensor x, int64_t grid_mul);
torch::Tensor slice_pad_last_dim_cuda(torch::Tensor x, int64_t out_dim);
"""

_MISTRAL4_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <math.h>
#include <stdint.h>
#include <mutex>
#include <unordered_map>
#include <vector>
namespace {
static constexpr float PTX_LOG2E = 1.44269504088896340736f, PTX_LN2 = 0.69314718055994530942f, PTX_SQRT_2_OVER_PI =
        0.79788456080286535588f, PTX_GELU_K = 0.044715f;
inline int get_num_sms(int dev) {
    static int c[64] = {0};
    if (dev >= 0 && dev < 64 && c[dev] > 0) return c[dev];
    int n = 132;
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    if (n <= 0) n = 132;
    if (dev >= 0 && dev < 64) c[dev] = n;
    return n;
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
__device__ __forceinline__ float ptx_rcp(float x) {
    float y;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float ptx_sqrt_a(float x) {
    float y;
    asm volatile("sqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float ptx_rcp_rn(float x) {
    float y;
    asm volatile("rcp.rn.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float ptx_rsqrt_p(float x) {
    float y;
    asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y * (1.5f - 0.5f * x * y * y);
}
__device__ __forceinline__ float ptx_tanh(float x) {
    float y;
    asm volatile("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float ptx_sig(float x) {
    return ptx_rcp(1.0f + ptx_ex2(-PTX_LOG2E * fminf(fmaxf(x, -88.0f), 88.0f)));
}
__device__ __forceinline__ float ptx_selp(bool p, float a, float b) {
    float o;
    int pi = p ? 1 : 0;
    asm volatile("{.reg .pred %%p; setp.ne.s32 %%p, %3, 0; selp.f32 %0, %1, %2, %%p;}" : "=f"(o) : "f"(a), "f"(b),
            "r"(pi));
    return o;
}
__device__ __forceinline__ uint4 ptx_ldg128(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint4 ptx_ldg128_wb(const void* p) {
    uint4 v;
    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint4 ptx_ldg128_cs(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint4 ptx_ldg128_wb_256(const void* p) {
    uint4 v;
    asm volatile("ld.global.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(
            p));
    return v;
}
__device__ __forceinline__ uint4 ptx_ldg128_cs_256(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) :
            "l"(p));
    return v;
}
__device__ __forceinline__ void ptx_stg128(void* p, uint4 v) {
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void ptx_stg128_cs(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) :
            "memory");
}
__device__ __forceinline__ uint32_t ptx_retire_cta(uint32_t* c) {
    uint32_t prev;
    asm volatile("atom.global.gpu.add.u32 %0, [%1], 1;" : "=r"(prev) : "l"(c) : "memory");
    return prev;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
template <int NW> __device__ __forceinline__ float blk_sum(float v, float s[NW]) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float a = 0.0f;
        for (int w = 0; w < NW; ++w) a += s[w];
        s[0] = a;
    }
    __syncthreads();
    float r = s[0];
    __syncthreads();
    return r;
}
template <typename T> struct VecT;
template <> struct VecT<float> {
    static constexpr int VEC = 4;
    __device__ __forceinline__ static float to_f(float v) {
        return v;
    }
    __device__ __forceinline__ static float from_f(float v) {
        return v;
    }
    __device__ __forceinline__ static float rnd(float v) {
        return v;
    }
    __device__ __forceinline__ static void unpack(uint4 r, float o[4]) {
        o[0]=__uint_as_float(r.x);
        o[1]=__uint_as_float(r.y);
        o[2]=__uint_as_float(r.z);
        o[3]=__uint_as_float(r.w);
    }
    __device__ __forceinline__ static uint4 pack(const float x[4]) {
        return uint4{
            __float_as_uint(x[0]),__float_as_uint(x[1]),__float_as_uint(x[2]),__float_as_uint(x[3])
        };
    }
    __device__ __forceinline__ static void ld(const float* p, float o[4]) {
        unpack(ptx_ldg128(p), o);
    }
    __device__ __forceinline__ static void ld_wb(const float* p, float o[4]) {
        unpack(ptx_ldg128_wb(p), o);
    }
    __device__ __forceinline__ static void ld_cs(const float* p, float o[4]) {
        unpack(ptx_ldg128_cs(p), o);
    }
    __device__ __forceinline__ static void st(float* p, const float x[4]) {
        ptx_stg128(p, pack(x));
    }
    __device__ __forceinline__ static void st_cs(float* p, const float x[4]) {
        ptx_stg128_cs(p, pack(x));
    }
};
template <> struct VecT<__nv_bfloat16> {
    static constexpr int VEC = 8;
    __device__ __forceinline__ static float to_f(__nv_bfloat16 v) {
        return __bfloat162float(v);
    }
    __device__ __forceinline__ static __nv_bfloat16 from_f(float v) {
        return __float2bfloat16_rn(v);
    }
    __device__ __forceinline__ static float rnd(float v) {
        return __bfloat162float(__float2bfloat16_rn(v));
    }
    __device__ __forceinline__ static void unpack(uint4 r, float o[8]) {
        uint32_t u[4] = {r.x, r.y, r.z, r.w};
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(__nv_bfloat162(__ushort_as_bfloat16(u[i]&0xFFFFu), __ushort_as_bfloat16(
                    u[i]>>16)));
            o[2*i]=f.x;
            o[2*i+1]=f.y;
        }
    }
    __device__ __forceinline__ static uint4 pack(const float x[8]) {
        uint32_t u[4];
        for (int i = 0; i < 4; ++i) {
            __nv_bfloat162 b = __floats2bfloat162_rn(x[2*i], x[2*i+1]);
            u[i] = uint32_t(__bfloat16_as_ushort(b.x)) | (uint32_t(__bfloat16_as_ushort(b.y)) << 16);
        }
        return uint4{
            u[0], u[1], u[2], u[3]
        };
    }
    __device__ __forceinline__ static void ld(const __nv_bfloat16* p, float o[8]) {
        unpack(ptx_ldg128(p), o);
    }
    __device__ __forceinline__ static void ld_wb(const __nv_bfloat16* p, float o[8]) {
        unpack(ptx_ldg128_wb(p), o);
    }
    __device__ __forceinline__ static void ld_cs(const __nv_bfloat16* p, float o[8]) {
        unpack(ptx_ldg128_cs(p), o);
    }
    __device__ __forceinline__ static void st(__nv_bfloat16* p, const float x[8]) {
        ptx_stg128(p, pack(x));
    }
    __device__ __forceinline__ static void st_cs(__nv_bfloat16* p, const float x[8]) {
        ptx_stg128_cs(p, pack(x));
    }
};
template <typename T> inline T* tptr(torch::Tensor& t);
template <> inline float* tptr<float>(torch::Tensor& t) {
    return t.data_ptr<float>();
}
template <> inline __nv_bfloat16* tptr<__nv_bfloat16>(torch::Tensor& t) {
    return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>());
}
template <typename T> inline const T* tcptr(const torch::Tensor& t);
template <> inline const float* tcptr<float>(const torch::Tensor& t) {
    return t.data_ptr<float>();
}
template <> inline const __nv_bfloat16* tcptr<__nv_bfloat16>(const torch::Tensor& t) {
    return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>());
}
__host__ __device__ __forceinline__ bool a16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }
// ---- 1. RMSNorm / FusedAddRMSNorm + Single-Launch Last-CTA Bwd ----
template <typename T, int BT> __global__ __launch_bounds__(BT, BT <= 256 ? 2 : 1) void rmsnorm_fwd_k(const T*
        __restrict__ X, const T* __restrict__ R, const T* __restrict__ W, T* __restrict__ Y, T* __restrict__ H, float*
        __restrict__ Rs, int64_t M, int64_t D, int64_t xs, float eps, float off, bool mf) {
    constexpr int VEC = VecT<T>::VEC;
    __shared__ float sm[BT / 32];
    const int tid = threadIdx.x;
    const float invD = 1.0f / float(D);
    const int64_t nv = D / VEC;
    float wb[VEC];
    if (W && tid < nv) {
        VecT<T>::ld(W + tid * VEC, wb);
        for (int i = 0; i < VEC; ++i) {
            wb[i] += off;
            if (!mf) wb[i] = VecT<T>::rnd(wb[i]);
        }
    }
    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const int64_t xo = row * xs, yo = row * D;
        float xv[VEC], sq = 0.0f;
        if (tid < nv) {
            VecT<T>::ld(X + xo + tid * VEC, xv);
            if (R) {
                float rv[VEC];
                VecT<T>::ld(R + yo + tid * VEC, rv);
                for (int i = 0; i < VEC; ++i) xv[i] = VecT<T>::rnd(xv[i] + rv[i]);
                VecT<T>::st(H + yo + tid * VEC, xv);
            }
            for (int i = 0; i < VEC; ++i) sq = fmaf(xv[i], xv[i], sq);
        }
        float rs = ptx_rsqrt_p(blk_sum<BT / 32>(sq, sm) * invD + eps);
        if (tid == 0) Rs[row] = rs;
        if (tid < nv) {
            float yv[VEC];
            for (int i = 0; i < VEC; ++i) {
                float xh = xv[i] * rs;
                if (!mf) xh = VecT<T>::rnd(xh);
                yv[i] = W ? (xh * wb[i]) : xh;
            }
            VecT<T>::st(Y + yo + tid * VEC, yv);
        }
    }
}
template <typename T> __global__ __launch_bounds__(128, 4) void rmsnorm_fwd_warp_k(const T* __restrict__ X, const T*
        __restrict__ R, const T* __restrict__ W, T* __restrict__ Y, T* __restrict__ H, float* __restrict__ Rs, int64_t
        M, int64_t D, int64_t xs, float eps, float off, bool mf) {
    constexpr int VEC = VecT<T>::VEC;
    const int lane = threadIdx.x & 31, nv = int(D / VEC);
    const float invD = 1.0f / float(D);
    float wr[VEC];
    if (W && lane < nv) {
        VecT<T>::ld(W + lane * VEC, wr);
        for (int i = 0; i < VEC; ++i) {
            wr[i] += off;
            if (!mf) wr[i] = VecT<T>::rnd(wr[i]);
        }
    }
    for (int64_t row = int64_t(blockIdx.x) * 4 + (threadIdx.x >> 5); row < M; row += int64_t(gridDim.x) * 4) {
        const int64_t xo = row * xs, yo = row * D;
        float xr[VEC], sq = 0.0f;
        if (lane < nv) {
            VecT<T>::ld(X + xo + lane * VEC, xr);
            if (R) {
                float rr[VEC];
                VecT<T>::ld(R + yo + lane * VEC, rr);
                for (int i = 0; i < VEC; ++i) xr[i] = VecT<T>::rnd(xr[i] + rr[i]);
                VecT<T>::st(H + yo + lane * VEC, xr);
            }
            for (int i = 0; i < VEC; ++i) sq = fmaf(xr[i], xr[i], sq);
        }
        float rs = ptx_rsqrt_p(warp_sum(sq) * invD + eps);
        if (lane == 0) Rs[row] = rs;
        if (lane < nv) {
            float yr[VEC];
            for (int i = 0; i < VEC; ++i) {
                float xh = xr[i] * rs;
                if (!mf) xh = VecT<T>::rnd(xh);
                yr[i] = W ? (xh * wr[i]) : xh;
            }
            VecT<T>::st(Y + yo + lane * VEC, yr);
        }
    }
}
template <typename T> __global__ __launch_bounds__(256, 4) void col_reduce_dw_k(const float* __restrict__ dWp, T*
        __restrict__ dWo, int64_t nc, int64_t D) {
    __shared__ float sm[8][128];
    const int tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
    const int64_t vc = int64_t(blockIdx.x) * 32 + tx, col4 = vc * 4;
    if (col4 + 4 <= D) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        const int64_t dv = D >> 2;
        for (int64_t r = ty; r < nc; r += 8) {
            uint4 u = ptx_ldg128_cs(reinterpret_cast<const uint4*>(dWp) + r * dv + vc);
            a0 += __uint_as_float(u.x);
            a1 += __uint_as_float(u.y);
            a2 += __uint_as_float(u.z);
            a3 += __uint_as_float(u.w);
        }
        sm[ty][tx * 4 + 0] = a0;
        sm[ty][tx * 4 + 1] = a1;
        sm[ty][tx * 4 + 2] = a2;
        sm[ty][tx * 4 + 3] = a3;
        __syncthreads();
        if (ty == 0) {
            for (int k = 0; k < 4; ++k) {
                float tot = sm[0][tx * 4 + k];
                for (int w = 1; w < 8; ++w) tot += sm[w][tx * 4 + k];
                dWo[col4 + k] = VecT<T>::from_f(tot);
            }
        }
    }
}
template <typename T, int BT> __global__ __launch_bounds__(BT, BT <= 256 ? 2 : 1) void rmsnorm_bwd_k(const T*
        __restrict__ dY, const T* __restrict__ dH, const T* __restrict__ X, const T* __restrict__ W, const float*
        __restrict__ Rs, T* __restrict__ dX, float* __restrict__ dWp, int64_t M, int64_t D, int64_t xs, float off, bool
        need_dw) {
    constexpr int VEC = VecT<T>::VEC;
    __shared__ float sm[BT / 32];
    const int tid = threadIdx.x;
    const int64_t cta = blockIdx.x, nv = D / VEC;
    const float invD = 1.0f / float(D);
    float wb[VEC], dwa[VEC] = {0};
    if (W && tid < nv) {
        VecT<T>::ld(W + tid * VEC, wb);
        for (int i = 0; i < VEC; ++i) wb[i] += off;
    }
    for (int64_t row = cta; row < M; row += gridDim.x) {
        const int64_t xo = row * xs, yo = row * D;
        const float rs = Rs[row];
        float xv[VEC], dyv[VEC], dot = 0.0f;
        if (tid < nv) {
            VecT<T>::ld(X + xo + tid * VEC, xv);
            VecT<T>::ld(dY + yo + tid * VEC, dyv);
            for (int i = 0; i < VEC; ++i) dot = fmaf(W ? (dyv[i] * wb[i]) : dyv[i], xv[i] * rs, dot);
        }
        float c1 = blk_sum<BT / 32>(dot, sm) * invD;
        if (tid < nv) {
            float dxv[VEC], dhv[VEC];
            if (dH) VecT<T>::ld(dH + yo + tid * VEC, dhv);
            for (int i = 0; i < VEC; ++i) {
                float xh = xv[i] * rs, g = W ? (dyv[i] * wb[i]) : dyv[i];
                dxv[i] = rs * (g - xh * c1) + (dH ? dhv[i] : 0.0f);
                if (W && need_dw) dwa[i] = fmaf(dyv[i], xh, dwa[i]);
            }
            VecT<T>::st(dX + yo + tid * VEC, dxv);
        }
    }
    if (W && need_dw && tid < nv) {
        for (int i = 0; i < VEC; ++i) dWp[cta * D + tid * VEC + i] = dwa[i];
    }
}
template <typename T> __global__ __launch_bounds__(128, 4) void rmsnorm_bwd_warp_k(const T* __restrict__ dY, const T*
        __restrict__ dH, const T* __restrict__ X, const T* __restrict__ W, const float* __restrict__ Rs, T*
        __restrict__ dX, float* __restrict__ dWp, int64_t M, int64_t D, int64_t xs, float off, bool need_dw) {
    constexpr int VEC = VecT<T>::VEC;
    __shared__ float sm_dw[4 * 256];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nv = int(D / VEC);
    const int64_t cta = blockIdx.x;
    const float invD = 1.0f / float(D);
    float wr[VEC], dwa[VEC] = {0};
    if (W && lane < nv) {
        VecT<T>::ld(W + lane * VEC, wr);
        for (int i = 0; i < VEC; ++i) wr[i] += off;
    }
    for (int64_t row = cta * 4 + warp; row < M; row += int64_t(gridDim.x) * 4) {
        const int64_t xo = row * xs, yo = row * D;
        const float rs = Rs[row];
        float xr[VEC], dyr[VEC], dot = 0.0f;
        if (lane < nv) {
            VecT<T>::ld(X + xo + lane * VEC, xr);
            VecT<T>::ld(dY + yo + lane * VEC, dyr);
            for (int i = 0; i < VEC; ++i) dot = fmaf(W ? (dyr[i] * wr[i]) : dyr[i], xr[i] * rs, dot);
        }
        float c1 = warp_sum(dot) * invD;
        if (lane < nv) {
            float dxr[VEC], dhr[VEC];
            if (dH) VecT<T>::ld(dH + yo + lane * VEC, dhr);
            for (int i = 0; i < VEC; ++i) {
                float xh = xr[i] * rs, g = W ? (dyr[i] * wr[i]) : dyr[i];
                dxr[i] = rs * (g - xh * c1) + (dH ? dhr[i] : 0.0f);
                if (W && need_dw) dwa[i] = fmaf(dyr[i], xh, dwa[i]);
            }
            VecT<T>::st(dX + yo + lane * VEC, dxr);
        }
    }
    if (W && need_dw) {
        if (lane < nv) for (int i = 0; i < VEC; ++i) sm_dw[warp * 256 + lane * VEC + i] = dwa[i];
        __syncthreads();
        for (int64_t c = threadIdx.x; c < D; c += 128) dWp[cta * D + c] = sm_dw[c] + sm_dw[256 + c] + sm_dw[512 + c] +
                sm_dw[768 + c];
    }
}
// ---- 2. Active-Token Compaction / Scatter + In-Place Softcap CE ----
__global__ __launch_bounds__(256, 1) void compact_active_k(const int64_t* __restrict__ L, int64_t* __restrict__ AIdx,
        int64_t* __restrict__ ALbl, int32_t* __restrict__ Cnt, int64_t N, int64_t V, int64_t ign) {
    __shared__ int sw[9];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int run = 0;
    for (int64_t base = 0; base < N; base += 256) {
        const int64_t i = base + tid, lbl = (i < N) ? L[i] : ign;
        const bool ok = (i < N) && (lbl != ign) && (lbl >= 0) && (lbl < V);
        const uint32_t m = __ballot_sync(0xffffffffu, ok);
        const int rk = __popc(m & ((1u << lane) - 1u));
        if (lane == 0) sw[warp] = __popc(m);
        __syncthreads();
        if (tid == 0) {
            int a = run;
            for (int w = 0; w < 8; ++w) {
                int c = sw[w];
                sw[w] = a;
                a += c;
            }
            sw[8] = a;
        }
        __syncthreads();
        if (ok) {
            int p = sw[warp] + rk;
            AIdx[p] = i;
            ALbl[p] = lbl;
        }
        run = sw[8];
        __syncthreads();
    }
    if (tid == 0) Cnt[0] = run;
}
template <typename T> __global__ __launch_bounds__(256, 4) void scatter_active_k(const T* __restrict__ Src, const
        int64_t* __restrict__ AIdx, T* __restrict__ Dst, int64_t na, int64_t H) {
    constexpr int VEC = VecT<T>::VEC;
    const int tid = threadIdx.x;
    const int64_t nv = H / VEC;
    for (int64_t i = blockIdx.x; i < na; i += gridDim.x) {
        const int64_t dr = AIdx[i];
        for (int64_t v = tid; v < nv; v += 256) ptx_stg128(reinterpret_cast<uint4*>(Dst) + dr * nv + v, ptx_ldg128(
                reinterpret_cast<const uint4*>(Src) + i * nv + v));
    }
}
template <typename T> __global__ __launch_bounds__(512, 1) void rowwise_ce_k(T* __restrict__ Logits, const int64_t*
        __restrict__ Labels, float* __restrict__ Loss, float* __restrict__ Corr, const float* __restrict__ GSc, int64_t
        nr, int64_t V, int64_t st, int64_t ign, float sc, float isc, bool has_sc, bool wg) {
    constexpr int VEC = VecT<T>::VEC;
    __shared__ float smw[16];
    __shared__ int64_t sma[16];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float gsc = GSc ? *GSc : 1.0f;
    const int64_t nv = V / VEC;
    auto ez = [&](float x) {
        return has_sc ? (sc * ptx_tanh(x * isc)) : x;
    };
    for (int64_t row = blockIdx.x; row < nr; row += gridDim.x) {
        const int64_t lbl = Labels[row];
        T* rp = Logits + row * st;
        if (lbl == ign || lbl < 0 || lbl >= V) {
            if (tid == 0) {
                Loss[row] = 0.0f;
                if (Corr) Corr[row] = 0.0f;
            }
            if (wg) {
                uint4 z{
                    0,0,0,0
                };
                for (int64_t v = tid; v < nv; v += 512) ptx_stg128(reinterpret_cast<uint4*>(rp) + v, z);
            }
            continue;
        }
        float vm = -INFINITY, tz = 0.0f;
        int64_t bc = V;
        auto p1 = [&](int64_t c, float x) {
            float z = ez(x);
            if (z > vm || (z == vm && c < bc)) {
                vm = z;
                bc = c;
            }
            if (c == lbl) tz = z;
        };
        for (int64_t v = tid; v < nv; v += 512) {
            float a[VEC];
            VecT<T>::ld(rp + v * VEC, a);
            for (int i = 0; i < VEC; ++i) p1(v * VEC + i, a[i]);
        }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, vm, o);
            int64_t oc = __shfl_xor_sync(0xffffffffu, bc, o);
            if (ov > vm || (ov == vm && oc < bc)) {
                vm = ov;
                bc = oc;
            }
        }
        if (lane == 0) {
            smw[warp] = vm;
            sma[warp] = bc;
        }
        __syncthreads();
        if (tid == 0) {
            float bm = smw[0];
            int64_t ba = sma[0];
            for (int w = 1; w < 16; ++w) if (smw[w] > bm || (smw[w] == bm && sma[w] < ba)) {
                bm = smw[w];
                ba = sma[w];
            }
            smw[0] = bm;
            sma[0] = ba;
        }
        __syncthreads();
        const float rmax = smw[0];
        const int64_t rarg = sma[0];
        __syncthreads();
        const float zy = blk_sum<16>(tz, smw), ml2 = rmax * PTX_LOG2E;
        float se = 0.0f;
        for (int64_t v = tid; v < nv; v += 512) {
            float a[VEC];
            VecT<T>::ld(rp + v * VEC, a);
            for (int i = 0; i < VEC; ++i) se += ptx_ex2(ez(a[i]) * PTX_LOG2E - ml2);
        }
        const float lse2 = ml2 + ptx_lg2(blk_sum<16>(se, smw));
        if (tid == 0) {
            Loss[row] = lse2 * PTX_LN2 - zy;
            if (Corr) Corr[row] = (rarg == lbl) ? 1.0f : 0.0f;
        }
        if (wg) {
            auto p3 = [&](int64_t c, float x) {
                float z = x, dc = 1.0f;
                if (has_sc) {
                    float th = ptx_tanh(x * isc);
                    z = sc * th;
                    dc = 1.0f - th * th;
                }
                float pr = ptx_ex2(z * PTX_LOG2E - lse2);
                return ptx_selp(c == lbl, pr - 1.0f, pr) * dc * gsc;
            };
            for (int64_t v = tid; v < nv; v += 512) {
                float a[VEC], o[VEC];
                VecT<T>::ld(rp + v * VEC, a);
                for (int i = 0; i < VEC; ++i) o[i] = p3(v * VEC + i, a[i]);
                VecT<T>::st(rp + v * VEC, o);
            }
        }
    }
}
// ---- 3. Strided/Packed GLU Fwd + Bwd (optional AO emit) ----
__device__ __forceinline__ float glu_f(float g, float u, int act, float a, float lim, bool ca, bool u1) {
    if (act == 0) return (g * ptx_sig(g)) * u;
    if (act == 1) return (0.5f * g * (1.0f + ptx_tanh(PTX_SQRT_2_OVER_PI * (g + PTX_GELU_K * g * g * g)))) * u;
    float ug = fminf(fmaxf(u, -lim), lim) + (u1 ? 1.0f : 0.0f), ga = ca ? g : fminf(g, lim), gl = ga * ptx_sig(ga * a);
    return (ca ? fminf(gl, lim) : gl) * ug;
}
__device__ __forceinline__ void glu_b(float d, float g, float u, int act, float a, float lim, bool ca, bool u1, float&
        dg, float& du, float& ao) {
    if (act == 0) {
        float s = ptx_sig(g), r = g * s;
        dg = d * u * (s * (1.0f + g * (1.0f - s)));
        du = d * r;
        ao = r * u;
    }
    else if (act == 1) {
        float g2 = g * g, t = ptx_tanh(PTX_SQRT_2_OVER_PI * (g + PTX_GELU_K * g2 * g)), r = 0.5f * g * (1.0f + t);
        dg = d * u * (0.5f * (1.0f + t) + 0.5f * g * (1.0f - t * t) * PTX_SQRT_2_OVER_PI * (1.0f + 3.0f * PTX_GELU_K *
                g2));
        du = d * r;
        ao = r * u;
    }
    else {
        float ug = fminf(fmaxf(u, -lim), lim) + (u1 ? 1.0f : 0.0f), ga = ca ? g : fminf(g, lim), s = ptx_sig(ga * a),
                gl = ga * s, r = ca ? fminf(gl, lim) : gl;
        dg = d * ug * (s + ga * a * s * (1.0f - s)) * ((ca ? (gl <= lim) : (g <= lim)) ? 1.0f : 0.0f);
        du = d * r * ((u >= -lim && u <= lim) ? 1.0f : 0.0f);
        ao = r * ug;
    }
}
template <typename T> __global__ __launch_bounds__(256, 4) void glu_fwd_k(const T* __restrict__ G, const T*
        __restrict__ U, T* __restrict__ O, int64_t nr, int64_t w, int64_t sg, int64_t su, int act, float a, float lim,
        bool ca, bool u1) {
    constexpr int VEC = VecT<T>::VEC;
    const int64_t nv = w / VEC;
    for (int64_t r = blockIdx.x; r < nr; r += gridDim.x) {
        const T* gp = G + r * sg;
        const T* up = U + r * su;
        T* op = O + r * w;
        for (int64_t vc = threadIdx.x; vc < nv; vc += 256) {
            float gv[VEC], uv[VEC], ov[VEC];
            VecT<T>::ld_cs(gp + vc * VEC, gv);
            VecT<T>::ld_cs(up + vc * VEC, uv);
            for (int i = 0; i < VEC; ++i) ov[i] = glu_f(gv[i], uv[i], act, a, lim, ca, u1);
            VecT<T>::st(op + vc * VEC, ov);
        }
    }
}
template <typename T> __global__ __launch_bounds__(256, 2) void glu_bwd_k(const T* __restrict__ G, const T*
        __restrict__ U, const T* __restrict__ dO, T* __restrict__ dG, T* __restrict__ dU, T* __restrict__ AO, int64_t
        nr, int64_t w, int64_t sg, int64_t su, int64_t sdg, int64_t sdu, int act, float a, float lim, bool ca, bool u1)
        {
    constexpr int VEC = VecT<T>::VEC;
    const int64_t nv = w / VEC;
    for (int64_t r = blockIdx.x; r < nr; r += gridDim.x) {
        const T* gp = G + r * sg;
        const T* up = U + r * su;
        const T* dop = dO + r * w;
        T* dgp = dG + r * sdg;
        T* dup = dU + r * sdu;
        T* aop = AO ? (AO + r * w) : nullptr;
        for (int64_t vc = threadIdx.x; vc < nv; vc += 256) {
            float gv[VEC], uv[VEC], dov[VEC], dgv[VEC], duv[VEC];
            VecT<T>::ld_cs(gp + vc * VEC, gv);
            VecT<T>::ld_cs(up + vc * VEC, uv);
            VecT<T>::ld_cs(dop + vc * VEC, dov);
            for (int i = 0; i < VEC; ++i) {
                float ao = 0.0f;
                glu_b(dov[i], gv[i], uv[i], act, a, lim, ca, u1, dgv[i], duv[i], ao);
                if (aop) dov[i] = ao;
            }
            VecT<T>::st_cs(dgp + vc * VEC, dgv);
            VecT<T>::st_cs(dup + vc * VEC, duv);
            if (aop) VecT<T>::st(aop + vc * VEC, dov);
        }
    }
}
// ---- 4. MoE Permute / Unpermute + MATCH.ANY O(N) Counting Sort ----
template <typename T> __global__ __launch_bounds__(256, 4) void moe_perm_k(const T* __restrict__ Tok, const int64_t*
        __restrict__ SIdx, T* __restrict__ Out, int64_t ns, int64_t H, int64_t ts) {
    constexpr int VEC = VecT<T>::VEC;
    const int64_t nv = H / VEC, tv = ts / VEC;
    for (int64_t r = blockIdx.x; r < ns; r += gridDim.x) {
        const int64_t sr = SIdx[r];
        const uint4* sp = reinterpret_cast<const uint4*>(Tok) + sr * tv;
        uint4* dp = reinterpret_cast<uint4*>(Out) + r * nv;
        int64_t vc = threadIdx.x;
        for (; vc + 256 < nv; vc += 512) {
            uint4 u0 = ptx_ldg128(sp + vc), u1 = ptx_ldg128(sp + vc + 256);
            ptx_stg128_cs(dp + vc, u0);
            ptx_stg128_cs(dp + vc + 256, u1);
        }
        for (; vc < nv; vc += 256) ptx_stg128_cs(dp + vc, ptx_ldg128(sp + vc));
    }
}
template <typename T> __global__ __launch_bounds__(256, 2) void moe_reduce_k(const T* __restrict__ Src, const float*
        __restrict__ W, const int64_t* __restrict__ Imap, const T* __restrict__ A1, const T* __restrict__ A2, T*
        __restrict__ Out, int64_t no, int64_t ns, int64_t H, int64_t ss, int64_t a1s, int64_t a2s, int64_t tk) {
    constexpr int VEC = VecT<T>::VEC;
    __shared__ int64_t si[64];
    __shared__ float sw[64];
    const int tid = threadIdx.x;
    const bool usm = (tk <= 64);
    const int64_t nv = H / VEC;
    for (int64_t row = blockIdx.x; row < no; row += gridDim.x) {
        const int64_t* im = Imap + row * tk;
        if (usm) {
            if (tid < tk) {
                int64_t sr = im[tid];
                si[tid] = sr;
                if (W) sw[tid] = (sr >= 0 && sr < ns) ? W[sr] : 0.0f;
            }
            __syncthreads();
        }
        for (int64_t vc = tid; vc < nv; vc += 256) {
            float acc[VEC] = {0};
            for (int64_t k = 0; k < tk; ++k) {
                int64_t sr = usm ? si[k] : im[k];
                if (sr >= 0 && sr < ns) {
                    float v[VEC];
                    VecT<T>::ld_cs(Src + sr * ss + vc * VEC, v);
                    float w = W ? (usm ? sw[k] : W[sr]) : 1.0f;
                    for (int i = 0; i < VEC; ++i) acc[i] = W ? fmaf(v[i], w, acc[i]) : (acc[i] + v[i]);
                }
            }
            if (A1) {
                float v1[VEC];
                VecT<T>::ld_cs(A1 + row * a1s + vc * VEC, v1);
                for (int i = 0; i < VEC; ++i) acc[i] = VecT<T>::rnd(VecT<T>::rnd(acc[i]) + v1[i]);
            }
            if (A2) {
                float v2[VEC];
                VecT<T>::ld_cs(A2 + row * a2s + vc * VEC, v2);
                for (int i = 0; i < VEC; ++i) acc[i] = (A1 ? acc[i] : VecT<T>::rnd(acc[i])) + v2[i];
            }
            VecT<T>::st(Out + row * H + vc * VEC, acc);
        }
        if (usm) __syncthreads();
    }
}
template <typename T> __global__ __launch_bounds__(256, 2) void moe_unperm_bwd_k(const T* __restrict__ GO, const T*
        __restrict__ EO, const float* __restrict__ W, const int64_t* __restrict__ TI, T* __restrict__ GE, float*
        __restrict__ GW, int64_t ns, int64_t H, int64_t gs) {
    constexpr int VEC = VecT<T>::VEC;
    __shared__ float sm[8];
    const int tid = threadIdx.x;
    const int64_t nv = H / VEC;
    for (int64_t r = blockIdx.x; r < ns; r += gridDim.x) {
        const T* go = GO + TI[r] * gs;
        T* ge = GE + r * H;
        const T* eo = EO ? (EO + r * H) : nullptr;
        const float w = W[r];
        float dot = 0.0f;
        int64_t vc = tid;
        for (; vc + 256 < nv; vc += 512) {
            const int64_t c0 = vc * VEC, c1 = (vc + 256) * VEC;
            uint4 ug0 = ptx_ldg128(go + c0), ug1 = ptx_ldg128(go + c1);
            uint4 ue0 = eo ? ptx_ldg128_cs(eo + c0) : uint4{
                0,0,0,0
            },
            ue1 = eo ? ptx_ldg128_cs(eo + c1) : uint4{
                0,0,0,0
            };
            float gv[VEC], gev[VEC], yv[VEC];
            VecT<T>::unpack(ug0, gv);
            for (int i = 0; i < VEC; ++i) gev[i] = gv[i] * w;
            VecT<T>::st_cs(ge + c0, gev);
            if (eo) {
                VecT<T>::unpack(ue0, yv);
                for (int i = 0; i < VEC; ++i) dot = fmaf(gv[i], yv[i], dot);
            }
            VecT<T>::unpack(ug1, gv);
            for (int i = 0; i < VEC; ++i) gev[i] = gv[i] * w;
            VecT<T>::st_cs(ge + c1, gev);
            if (eo) {
                VecT<T>::unpack(ue1, yv);
                for (int i = 0; i < VEC; ++i) dot = fmaf(gv[i], yv[i], dot);
            }
        }
        for (; vc < nv; vc += 256) {
            float gv[VEC], gev[VEC];
            VecT<T>::ld(go + vc * VEC, gv);
            for (int i = 0; i < VEC; ++i) gev[i] = gv[i] * w;
            VecT<T>::st_cs(ge + vc * VEC, gev);
            if (eo) {
                float yv[VEC];
                VecT<T>::ld_cs(eo + vc * VEC, yv);
                for (int i = 0; i < VEC; ++i) dot = fmaf(gv[i], yv[i], dot);
            }
        }
        if (GW) {
            float tot = blk_sum<8>(dot, sm);
            if (tid == 0) GW[r] = tot;
        }
    }
}
__global__ __launch_bounds__(256, 4) void route_hist_k(const int64_t* __restrict__ Ex, int32_t* __restrict__ H, int64_t
        nr, int64_t tk, int64_t nl, int64_t rpb) {
    extern __shared__ uint16_t wc[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int64_t i = tid; i < 8 * nl; i += 256) wc[i] = 0;
    __syncthreads();
    int e = -1;
    if (tid < rpb * tk) {
        int64_t r = int64_t(blockIdx.x) * rpb + (tid / tk);
        if (r < nr) {
            int64_t e64 = Ex[r * tk + (tid % tk)];
            if (e64 >= 0 && e64 < nl) e = int(e64);
        }
    }
    uint32_t m = __match_any_sync(0xffffffffu, e);
    if (e >= 0 && __popc(m & ((1u << lane) - 1u)) == 0) wc[warp * nl + e] = uint16_t(__popc(m));
    __syncthreads();
    for (int64_t ei = tid; ei < nl; ei += 256) {
        int32_t s = 0;
        for (int w = 0; w < 8; ++w) s += int32_t(wc[w * nl + ei]);
        H[int64_t(blockIdx.x) * nl + ei] = s;
    }
}
__global__ __launch_bounds__(256, 1) void route_scan_k(const int32_t* __restrict__ H, int32_t* __restrict__ Off,
        int32_t* __restrict__ Sh, int32_t* __restrict__ Ok, int64_t nb, int64_t nl, int64_t nv) {
    extern __shared__ int32_t sb[];
    int32_t* st = sb;
    int32_t* sr = sb + nl;
    for (int64_t e = threadIdx.x; e < nl; e += 256) {
        int32_t t = 0;
        for (int64_t b = 0; b < nb; ++b) t += H[b * nl + e];
        st[e] = t;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t a = 0;
        for (int64_t e = 0; e < nl; ++e) {
            sr[e] = a;
            a += st[e];
            Off[e] = a;
        }
        Ok[0] = (int64_t(a) == nv) ? 1 : 0;
    }
    __syncthreads();
    for (int64_t e = threadIdx.x; e < nl; e += 256) {
        int32_t r = sr[e];
        for (int64_t b = 0; b < nb; ++b) {
            Sh[b * nl + e] = r;
            r += H[b * nl + e];
        }
    }
}
template <typename WT> __global__ __launch_bounds__(256, 4) void route_place_k(const int64_t* __restrict__ Ex, const
        WT* __restrict__ W, const int32_t* __restrict__ Sh, int32_t* __restrict__ Dest, int64_t* __restrict__ STok, WT*
        __restrict__ SW, int64_t* __restrict__ SEid, int64_t* __restrict__ Imap, int64_t nr, int64_t tk, int64_t nl,
        int64_t nv, int64_t rpb) {
    extern __shared__ int32_t sm_r[];
    int32_t* sd = sm_r;
    uint16_t* wc = reinterpret_cast<uint16_t*>(sm_r + 256);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int64_t br0 = int64_t(blockIdx.x) * rpb;
    for (int64_t i = tid; i < 8 * nl; i += 256) wc[i] = 0;
    __syncthreads();
    int e = -1;
    int64_t row = -1, slot = -1;
    if (tid < rpb * tk) {
        row = br0 + (tid / tk);
        if (row < nr) {
            slot = row * tk + (tid % tk);
            int64_t e64 = Ex[slot];
            if (e64 >= 0 && e64 < nl) e = int(e64);
        }
    }
    uint32_t m = __match_any_sync(0xffffffffu, e);
    int rw = 0;
    if (e >= 0) {
        rw = __popc(m & ((1u << lane) - 1u));
        if (rw == 0) wc[warp * nl + e] = uint16_t(__popc(m));
    }
    __syncthreads();
    for (int64_t ei = tid; ei < nl; ei += 256) {
        uint16_t a = 0;
        for (int w = 0; w < 8; ++w) {
            uint16_t c = wc[w * nl + ei];
            wc[w * nl + ei] = a;
            a += c;
        }
    }
    __syncthreads();
    int32_t md = int32_t(nv);
    if (slot >= 0) {
        if (e >= 0) {
            md = Sh[int64_t(blockIdx.x) * nl + e] + int32_t(wc[warp * nl + e]) + rw;
            STok[md] = row;
            SW[md] = W[slot];
            SEid[md] = int64_t(e);
        }
        Dest[slot] = md;
    }
    sd[tid] = md;
    __syncthreads();
    for (int64_t rl = tid; rl < rpb; rl += 256) {
        int64_t r = br0 + rl;
        if (r < nr) {
            int32_t* rd = sd + rl * tk;
            for (int64_t i = 1; i < tk; ++i) {
                int32_t k = rd[i];
                int64_t j = i - 1;
                while (j >= 0 && rd[j] > k) {
                    rd[j + 1] = rd[j];
                    --j;
                }
                rd[j + 1] = k;
            }
            for (int64_t i = 0; i < tk; ++i) Imap[r * tk + i] = int64_t(rd[i]);
        }
    }
}
// ---- 5. Warp-Per-Token Router Softmax+TopK ----
template <typename T, int MI> __global__ __launch_bounds__(128, 4) void router_topk_fwd_k(const T* __restrict__ L,
        const float* __restrict__ B, int64_t* __restrict__ Idx, float* __restrict__ W, float* __restrict__ Lse, int64_t
        nr, int64_t E, int64_t st, int64_t tk, float rsc, float eps, bool nt) {
    __shared__ int se[4][16];
    __shared__ float sp[4][16];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int64_t row = int64_t(blockIdx.x) * 4 + warp; row < nr; row += int64_t(gridDim.x) * 4) {
        const T* rp = L + row * st;
        float x[MI], p[MI], sel[MI], m = -INFINITY, sexp = 0.0f;
        for (int i = 0; i < MI; ++i) {
            int e = lane + (i << 5);
            x[i] = (e < E) ? VecT<T>::to_f(rp[e]) : -INFINITY;
            m = fmaxf(m, x[i]);
        }
        float mr = warp_max(m);
        for (int i = 0; i < MI; ++i) {
            int e = lane + (i << 5);
            p[i] = (e < E) ? ptx_ex2((x[i] - mr) * PTX_LOG2E) : 0.0f;
            sexp += p[i];
        }
        float tot = warp_sum(sexp), invs = ptx_rcp_rn(tot);
        if (lane == 0) Lse[row] = mr * PTX_LOG2E + ptx_lg2(tot);
        for (int i = 0; i < MI; ++i) {
            int e = lane + (i << 5);
            p[i] *= invs;
            sel[i] = (e < E) ? (B ? (p[i] + B[e]) : p[i]) : -INFINITY;
        }
        float tks = 0.0f;
        for (int k = 0; k < tk; ++k) {
            float bv = -INFINITY, bp = 0.0f;
            int be = int(E);
            for (int i = 0; i < MI; ++i) {
                int e = lane + (i << 5);
                if (e < E && (sel[i] > bv || (sel[i] == bv && e < be))) {
                    bv = sel[i];
                    be = e;
                    bp = p[i];
                }
            }
            for (int o = 16; o > 0; o >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, o), op = __shfl_xor_sync(0xffffffffu, bp, o);
                int oe = __shfl_xor_sync(0xffffffffu, be, o);
                if (ov > bv || (ov == bv && oe < be)) {
                    bv = ov;
                    be = oe;
                    bp = op;
                }
            }
            for (int i = 0; i < MI; ++i) if ((lane + (i << 5)) == be) sel[i] = -INFINITY;
            if (lane == 0) {
                se[warp][k] = be;
                sp[warp][k] = bp;
                tks += bp;
            }
        }
        if (lane == 0) {
            float sc = nt ? (rsc * ptx_rcp_rn(tks + eps)) : rsc;
            for (int k = 0; k < tk; ++k) {
                Idx[row * tk + k] = int64_t(se[warp][k]);
                W[row * tk + k] = sp[warp][k] * sc;
            }
        }
    }
}
template <typename T, int MI> __global__ __launch_bounds__(128, 4) void router_topk_bwd_k(const float* __restrict__ GW,
        const T* __restrict__ L, const int64_t* __restrict__ Idx, const float* __restrict__ Lse, T* __restrict__ GL,
        int64_t nr, int64_t E, int64_t st, int64_t tk, float rsc, float eps, bool nt) {
    __shared__ int si[4][16];
    __shared__ float sa[4][16], spk[4][16], sgk[4][16];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int64_t row = int64_t(blockIdx.x) * 4 + warp; row < nr; row += int64_t(gridDim.x) * 4) {
        const T* rp = L + row * st;
        T* dp = GL + row * E;
        const float lse = Lse[row];
        float dpa = 0.0f;
        if (lane == 0) {
            float sp = 0.0f, dgp = 0.0f;
            for (int k = 0; k < tk; ++k) {
                int e = int(Idx[row * tk + k]);
                float pe = ptx_ex2(fmaf(VecT<T>::to_f(rp[e]), PTX_LOG2E, -lse)), ge = GW[row * tk + k];
                si[warp][k] = e;
                spk[warp][k] = pe;
                sgk[warp][k] = ge;
                sp += pe;
                dgp = fmaf(ge, pe, dgp);
            }
            float invs = nt ? ptx_rcp_rn(sp + eps) : 1.0f, ct = nt ? (dgp * invs) : 0.0f, sc = rsc * invs;
            for (int k = 0; k < tk; ++k) {
                float a = sc * (sgk[warp][k] - ct);
                sa[warp][k] = a;
                dpa = fmaf(spk[warp][k], a, dpa);
            }
        }
        __syncwarp();
        dpa = __shfl_sync(0xffffffffu, dpa, 0);
        for (int i = 0; i < MI; ++i) {
            int e = lane + (i << 5);
            if (e < E) {
                float ae = 0.0f;
                for (int k = 0; k < tk; ++k) ae += ptx_selp(e == si[warp][k], sa[warp][k], 0.0f);
                dp[e] = VecT<T>::from_f(ptx_ex2(fmaf(VecT<T>::to_f(rp[e]), PTX_LOG2E, -lse)) * (ae - dpa));
            }
        }
        __syncwarp();
    }
}
// ---- 5b. 1-Launch Streaming LDG128 Grad-Norm, Fused Deferred-Clip AdamW & Streaming Cast ----
static constexpr int GN_MAX_T = 128, AW_MAX_T = 64;
struct GNBatch { const void* ptrs[GN_MAX_T]; int64_t offs[GN_MAX_T + 1]; int n; };
struct AWBatch {
    void* p[AW_MAX_T];
    const void* g[AW_MAX_T];
    void* m[AW_MAX_T];
    void* v[AW_MAX_T];
    void* b[AW_MAX_T];
    int64_t offs[AW_MAX_T + 1];
    int n;
};
template <typename T> __device__ __forceinline__ float vec_sq_sum(uint4 u);
template <> __device__ __forceinline__ float vec_sq_sum<float>(uint4 u) {
    float a = __uint_as_float(u.x), b = __uint_as_float(u.y), c = __uint_as_float(u.z), d = __uint_as_float(u.w);
    return fmaf(a, a, fmaf(b, b, fmaf(c, c, d * d)));
}
template <> __device__ __forceinline__ float vec_sq_sum<__nv_bfloat16>(uint4 u) {
    uint32_t w[4] = {u.x, u.y, u.z, u.w};
    float s = 0.0f;
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(__nv_bfloat162(__ushort_as_bfloat16(w[i] & 0xFFFFu), __ushort_as_bfloat16(w[i] >>
                16)));
        s = fmaf(f.x, f.x, fmaf(f.y, f.y, s));
    }
    return s;
}
template <typename T> __global__ __launch_bounds__(256, 4) void grad_norm_sq_k(GNBatch B, double* __restrict__ Part,
        uint32_t* __restrict__ Ret, double* __restrict__ Out, bool accum) {
    constexpr int VEC = VecT<T>::VEC;
    __shared__ double sm[8];
    __shared__ int s_last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t total = B.offs[B.n], g = int64_t(gridDim.x), chunk = (((total + g - 1) / g + 255) / 256) * 256;
    int64_t pos = int64_t(blockIdx.x) * chunk, end = (pos + chunk < total) ? (pos + chunk) : total;
    double acc = 0.0;
    if (pos < end) {
        int lo = 0, hi = B.n - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (B.offs[mid] <= pos) lo = mid;
            else hi = mid - 1;
        }
        for (int t = lo; pos < end && t < B.n; ++t) {
            int64_t se = (end < B.offs[t + 1]) ? end : B.offs[t + 1], sl = se - pos;
            const T* base = reinterpret_cast<const T*>(B.ptrs[t]) + (pos - B.offs[t]);
            float s0 = 0.0f, s1 = 0.0f;
            if (a16(base)) {
                const int64_t nv = sl / VEC;
                const uint4* vp = reinterpret_cast<const uint4*>(base);
                int64_t vi = tid;
                for (; vi + 256 < nv; vi += 512) {
                    s0 += vec_sq_sum<T>(ptx_ldg128_cs_256(vp + vi));
                    s1 += vec_sq_sum<T>(ptx_ldg128_cs_256(vp + vi + 256));
                }
                for (; vi < nv; vi += 256) s0 += vec_sq_sum<T>(ptx_ldg128_cs_256(vp + vi));
                for (int64_t i = nv * VEC + tid; i < sl; i += 256) {
                    float v = VecT<T>::to_f(base[i]);
                    s0 = fmaf(v, v, s0);
                }
            }
            else {
                for (int64_t i = tid; i < sl; i += 256) {
                    float v = VecT<T>::to_f(base[i]);
                    s0 = fmaf(v, v, s0);
                }
            }
            acc += double(s0) + double(s1);
            pos = se;
        }
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        double bs = 0.0;
        for (int w = 0; w < 8; ++w) bs += sm[w];
        Part[blockIdx.x] = bs;
        __threadfence();
        s_last = (ptx_retire_cta(Ret) == uint32_t(gridDim.x) - 1u) ? 1 : 0;
    }
    __syncthreads();
    if (s_last) {
        double d = 0.0;
        for (int b = tid; b < int(gridDim.x); b += 256) d += __ldcg(&Part[b]);
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        if (lane == 0) sm[warp] = d;
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            for (int w = 0; w < 8; ++w) tot += sm[w];
            Out[0] = accum ? (Out[0] + tot) : tot;
            *Ret = 0u;
        }
    }
}
template <typename T, int BT> __global__ __launch_bounds__(BT, 4) void adamw_step_k(AWBatch B, uint32_t* __restrict__
        WIdx, const float* __restrict__ Clip, float ss, float ib2, float wds, float b1, float b2, float ob1, float ob2,
        float eps) {
    constexpr int VEC = VecT<T>::VEC;
    constexpr int64_t TILE = int64_t(BT) * VEC * 2;
    __shared__ uint32_t s_base;
    const int tid = threadIdx.x;
    const int64_t total = B.offs[B.n], n_tiles = (total + TILE - 1) / TILE;
    const float clip = Clip ? *Clip : 1.0f;
    auto upd = [&](float& pv, float gv, float& mv, float& vv) {
        float gg = gv * clip;
        mv = fmaf(b1, mv, ob1 * gg);
        vv = fmaf(b2, vv, ob2 * gg * gg);
        pv = fmaf(-ss, mv * ptx_rcp(fmaf(ptx_sqrt_a(vv), ib2, eps)), pv * wds);
    };
    auto upd_u32 = [&](uint32_t& pu, uint32_t gu, uint32_t& mu, uint32_t& vu) {
        if constexpr (sizeof(T) == 4) {
            float pf = __uint_as_float(pu), mf = __uint_as_float(mu), vf = __uint_as_float(vu);
            upd(pf, __uint_as_float(gu), mf, vf);
            pu = __float_as_uint(pf);
            mu = __float_as_uint(mf);
            vu = __float_as_uint(vf);
        }
        else {
            float2 pf = __bfloat1622float2(__nv_bfloat162(__ushort_as_bfloat16(pu & 0xFFFFu), __ushort_as_bfloat16(pu
                    >> 16)));
            float2 gf = __bfloat1622float2(__nv_bfloat162(__ushort_as_bfloat16(gu & 0xFFFFu), __ushort_as_bfloat16(gu
                    >> 16)));
            float2 mf = __bfloat1622float2(__nv_bfloat162(__ushort_as_bfloat16(mu & 0xFFFFu), __ushort_as_bfloat16(mu
                    >> 16)));
            float2 vf = __bfloat1622float2(__nv_bfloat162(__ushort_as_bfloat16(vu & 0xFFFFu), __ushort_as_bfloat16(vu
                    >> 16)));
            upd(pf.x, gf.x, mf.x, vf.x);
            upd(pf.y, gf.y, mf.y, vf.y);
            __nv_bfloat162 pb2 = __floats2bfloat162_rn(pf.x, pf.y), mb2 = __floats2bfloat162_rn(mf.x, mf.y), vb2 =
                    __floats2bfloat162_rn(vf.x, vf.y);
            pu = uint32_t(__bfloat16_as_ushort(pb2.x)) | (uint32_t(__bfloat16_as_ushort(pb2.y)) << 16);
            mu = uint32_t(__bfloat16_as_ushort(mb2.x)) | (uint32_t(__bfloat16_as_ushort(mb2.y)) << 16);
            vu = uint32_t(__bfloat16_as_ushort(vb2.x)) | (uint32_t(__bfloat16_as_ushort(vb2.y)) << 16);
        }
    };
    auto apply_v = [&](uint4& up, uint4 ug, uint4& um, uint4& uv) {
        upd_u32(up.x, ug.x, um.x, uv.x);
        upd_u32(up.y, ug.y, um.y, uv.y);
        upd_u32(up.z, ug.z, um.z, uv.z);
        upd_u32(up.w, ug.w, um.w, uv.w);
    };
    auto st_bf16 = [&](__nv_bfloat16* dst, uint4 u) {
        __nv_bfloat162 lo2 = __floats2bfloat162_rn(__uint_as_float(u.x), __uint_as_float(u.y)), hi2 =
                __floats2bfloat162_rn(__uint_as_float(u.z), __uint_as_float(u.w));
        uint32_t x0 = uint32_t(__bfloat16_as_ushort(lo2.x)) | (uint32_t(__bfloat16_as_ushort(lo2.y)) << 16), x1 =
                uint32_t(__bfloat16_as_ushort(hi2.x)) | (uint32_t(__bfloat16_as_ushort(hi2.y)) << 16);
        asm volatile("st.global.cs.v2.b32 [%0], {%1,%2};" :: "l"(dst), "r"(x0), "r"(x1) : "memory");
    };
    while (true) {
        if (tid == 0) s_base = atomicAdd(WIdx, 16u);
        __syncthreads();
        const int64_t t0 = int64_t(s_base);
        if (t0 >= n_tiles) break;
        int64_t pos = t0 * TILE, end = (t0 + 16 < n_tiles) ? ((t0 + 16) * TILE) : total;
        int lo = 0, hi = B.n - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (B.offs[mid] <= pos) lo = mid;
            else hi = mid - 1;
        }
        for (int t = lo; pos < end && t < B.n; ++t) {
            int64_t se = (end < B.offs[t + 1]) ? end : B.offs[t + 1], sl = se - pos, off = pos - B.offs[t];
            T* pb = reinterpret_cast<T*>(B.p[t]) + off;
            const T* gb = reinterpret_cast<const T*>(B.g[t]) + off;
            T* mb = reinterpret_cast<T*>(B.m[t]) + off;
            T* vb = reinterpret_cast<T*>(B.v[t]) + off;
            __nv_bfloat16* bb = (sizeof(T) == 4 && B.b[t]) ? (reinterpret_cast<__nv_bfloat16*>(B.b[t]) + off) :
                    nullptr;
            const bool vok = a16(pb) && a16(gb) && a16(mb) && a16(vb) && (!bb || ((reinterpret_cast<uintptr_t>(bb) &
                    7u) == 0u));
            const int64_t nv = vok ? (sl / VEC) : 0;
            if (vok) {
                int64_t vi = tid;
                for (; vi + BT < nv; vi += 2 * BT) {
                    const int64_t b0 = vi * VEC, b1i = (vi + BT) * VEC;
                    uint4 up0 = ptx_ldg128_wb_256(pb + b0), ug0 = ptx_ldg128_cs_256(gb + b0), um0 = ptx_ldg128_wb_256(
                            mb + b0), uv0 = ptx_ldg128_wb_256(vb + b0);
                    uint4 up1 = ptx_ldg128_wb_256(pb + b1i), ug1 = ptx_ldg128_cs_256(gb + b1i), um1 =
                            ptx_ldg128_wb_256(mb + b1i), uv1 = ptx_ldg128_wb_256(vb + b1i);
                    apply_v(up0, ug0, um0, uv0);
                    ptx_stg128_cs(pb + b0, up0);
                    ptx_stg128_cs(mb + b0, um0);
                    ptx_stg128_cs(vb + b0, uv0);
                    if constexpr (sizeof(T) == 4) if (bb) st_bf16(bb + b0, up0);
                    apply_v(up1, ug1, um1, uv1);
                    ptx_stg128_cs(pb + b1i, up1);
                    ptx_stg128_cs(mb + b1i, um1);
                    ptx_stg128_cs(vb + b1i, uv1);
                    if constexpr (sizeof(T) == 4) if (bb) st_bf16(bb + b1i, up1);
                }
                for (; vi < nv; vi += BT) {
                    const int64_t b0 = vi * VEC;
                    uint4 up0 = ptx_ldg128_wb_256(pb + b0), ug0 = ptx_ldg128_cs_256(gb + b0), um0 = ptx_ldg128_wb_256(
                            mb + b0), uv0 = ptx_ldg128_wb_256(vb + b0);
                    apply_v(up0, ug0, um0, uv0);
                    ptx_stg128_cs(pb + b0, up0);
                    ptx_stg128_cs(mb + b0, um0);
                    ptx_stg128_cs(vb + b0, uv0);
                    if constexpr (sizeof(T) == 4) if (bb) st_bf16(bb + b0, up0);
                }
            }
#pragma unroll 1
for (int64_t i = nv * VEC + tid; i < sl; i += BT) {
    float pf = VecT<T>::to_f(pb[i]), mf = VecT<T>::to_f(mb[i]), vf = VecT<T>::to_f(vb[i]);
    upd(pf, VecT<T>::to_f(gb[i]), mf, vf);
    pb[i] = VecT<T>::from_f(pf);
    mb[i] = VecT<T>::from_f(mf);
    vb[i] = VecT<T>::from_f(vf);
    if constexpr (sizeof(T) == 4) if (bb) bb[i] = __float2bfloat16_rn(pf);
}
pos = se;
}
__syncthreads();
}
}
template <typename T> __global__ __launch_bounds__(256, 4) void scale_if_not_one_k(T* __restrict__ X, const float*
        __restrict__ Sc, int64_t N) {
    const float s = *Sc;
    if (s == 1.0f) return;
    constexpr int VEC = VecT<T>::VEC;
    const int64_t st = int64_t(gridDim.x) * 256, tg = int64_t(blockIdx.x) * 256 + threadIdx.x, nv = N / VEC;
    for (int64_t i = tg; i < nv; i += st) {
        float v[VEC];
        VecT<T>::ld_cs(X + i * VEC, v);
        for (int j = 0; j < VEC; ++j) v[j] *= s;
        VecT<T>::st(X + i * VEC, v);
    }
}
template <bool CS_ST, bool DO_NORM> __global__ __launch_bounds__(256, 4) void cast_bf16_f32_k(const __nv_bfloat16*
        __restrict__ X, float* __restrict__ Y, double* __restrict__ Part, uint32_t* __restrict__ Ret, double*
        __restrict__ SqOut, int64_t N, bool iv) {
    __shared__ double sm[8];
    __shared__ int s_last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float s0 = 0.0f, s1 = 0.0f;
    if (iv) {
        const int64_t n4 = N >> 2, g = int64_t(gridDim.x), chunk = (((n4 + g - 1) / g + 255) / 256) * 256;
        int64_t pos = int64_t(blockIdx.x) * chunk, end = (pos + chunk < n4) ? (pos + chunk) : n4;
        const uint2* xp = reinterpret_cast<const uint2*>(X);
        uint4* yp = reinterpret_cast<uint4*>(Y);
        auto conv4 = [&](uint2 u, float& acc) -> uint4 {
            float2 a = __bfloat1622float2(__nv_bfloat162(__ushort_as_bfloat16(u.x & 0xFFFFu), __ushort_as_bfloat16(u.x
                    >> 16)));
            float2 b = __bfloat1622float2(__nv_bfloat162(__ushort_as_bfloat16(u.y & 0xFFFFu), __ushort_as_bfloat16(u.y
                    >> 16)));
            if constexpr (DO_NORM) acc = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(b.x, b.x, fmaf(b.y, b.y, acc))));
            return make_uint4(__float_as_uint(a.x), __float_as_uint(a.y), __float_as_uint(b.x), __float_as_uint(b.y));
        };
        int64_t vi = pos + tid;
        for (; vi + 256 < end; vi += 512) {
            uint2 u0, u1;
            asm volatile("ld.global.cs.L2::256B.v2.b32 {%0,%1}, [%2];" : "=r"(u0.x), "=r"(u0.y) : "l"(xp + vi));
            asm volatile("ld.global.cs.L2::256B.v2.b32 {%0,%1}, [%2];" : "=r"(u1.x), "=r"(u1.y) : "l"(xp + vi + 256));
            uint4 o0 = conv4(u0, s0), o1 = conv4(u1, s1);
            if constexpr (CS_ST) {
                ptx_stg128_cs(yp + vi, o0);
                ptx_stg128_cs(yp + vi + 256, o1);
            }
            else {
                ptx_stg128(yp + vi, o0);
                ptx_stg128(yp + vi + 256, o1);
            }
        }
        for (; vi < end; vi += 256) {
            uint2 u0;
            asm volatile("ld.global.cs.L2::256B.v2.b32 {%0,%1}, [%2];" : "=r"(u0.x), "=r"(u0.y) : "l"(xp + vi));
            uint4 o0 = conv4(u0, s0);
            if constexpr (CS_ST) ptx_stg128_cs(yp + vi, o0);
            else ptx_stg128(yp + vi, o0);
        }
        if (blockIdx.x == 0) {
#pragma unroll 1
for (int64_t j = (n4 << 2) + tid; j < N; j += 256) {
    float v = __bfloat162float(X[j]);
    Y[j] = v;
    if constexpr (DO_NORM) s0 = fmaf(v, v, s0);
}
}
}
else {
const int64_t g = int64_t(gridDim.x), chunk = (((N + g - 1) / g + 255) / 256) * 256;
int64_t pos = int64_t(blockIdx.x) * chunk, end = (pos + chunk < N) ? (pos + chunk) : N;
#pragma unroll 1
for (int64_t i = pos + tid; i < end; i += 256) {
    float v = __bfloat162float(X[i]);
    Y[i] = v;
    if constexpr (DO_NORM) s0 = fmaf(v, v, s0);
}
}
if constexpr (DO_NORM) {
double acc = double(s0) + double(s1);
for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
if (lane == 0) sm[warp] = acc;
__syncthreads();
if (tid == 0) {
    double bs = 0.0;
    for (int w = 0; w < 8; ++w) bs += sm[w];
    Part[blockIdx.x] = bs;
    __threadfence();
    s_last = (ptx_retire_cta(Ret) == uint32_t(gridDim.x) - 1u) ? 1 : 0;
}
__syncthreads();
if (s_last) {
    double d = 0.0;
    for (int b = tid; b < int(gridDim.x); b += 256) d += __ldcg(&Part[b]);
    for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
    if (lane == 0) sm[warp] = d;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < 8; ++w) tot += sm[w];
        SqOut[0] = tot;
        *Ret = 0u;
    }
}
}
}
template <bool CS_ST> __global__ __launch_bounds__(256, 4) void cast_f32_bf16_k(const float* __restrict__ X,
        __nv_bfloat16* __restrict__ Y, int64_t N, bool iv) {
    const int tid = threadIdx.x;
    if (iv) {
        const int64_t n8 = N >> 3, g = int64_t(gridDim.x), chunk = (((n8 + g - 1) / g + 255) / 256) * 256;
        int64_t pos = int64_t(blockIdx.x) * chunk, end = (pos + chunk < n8) ? (pos + chunk) : n8;
        int64_t vi = pos + tid;
        for (; vi + 256 < end; vi += 512) {
            uint4 a0 = ptx_ldg128_cs_256(X + (vi << 3)), b0 = ptx_ldg128_cs_256(X + (vi << 3) + 4);
            uint4 a1 = ptx_ldg128_cs_256(X + ((vi + 256) << 3)), b1 = ptx_ldg128_cs_256(X + ((vi + 256) << 3) + 4);
            float f0[8], f1[8];
            VecT<float>::unpack(a0, f0);
            VecT<float>::unpack(b0, f0 + 4);
            if constexpr (CS_ST) VecT<__nv_bfloat16>::st_cs(Y + (vi << 3), f0);
            else VecT<__nv_bfloat16>::st(Y + (vi << 3), f0);
            VecT<float>::unpack(a1, f1);
            VecT<float>::unpack(b1, f1 + 4);
            if constexpr (CS_ST) VecT<__nv_bfloat16>::st_cs(Y + ((vi + 256) << 3), f1);
            else VecT<__nv_bfloat16>::st(Y + ((vi + 256) << 3), f1);
        }
        for (; vi < end; vi += 256) {
            float f0[8];
            VecT<float>::unpack(ptx_ldg128_cs_256(X + (vi << 3)), f0);
            VecT<float>::unpack(ptx_ldg128_cs_256(X + (vi << 3) + 4), f0 + 4);
            if constexpr (CS_ST) VecT<__nv_bfloat16>::st_cs(Y + (vi << 3), f0);
            else VecT<__nv_bfloat16>::st(Y + (vi << 3), f0);
        }
        if (blockIdx.x == 0) {
#pragma unroll 1
for (int64_t j = (n8 << 3) + tid; j < N; j += 256) Y[j] = __float2bfloat16_rn(X[j]);
}
}
else {
const int64_t g = int64_t(gridDim.x), chunk = (((N + g - 1) / g + 255) / 256) * 256;
int64_t pos = int64_t(blockIdx.x) * chunk, end = (pos + chunk < N) ? (pos + chunk) : N;
#pragma unroll 1
for (int64_t i = pos + tid; i < end; i += 256) Y[i] = __float2bfloat16_rn(X[i]); } }
template <typename T> __global__ __launch_bounds__(256, 4) void slice_pad_k(const T* __restrict__ X, T* __restrict__ Y,
        int64_t nr, int64_t idim, int64_t odim, int64_t xst) {
    constexpr int VEC = VecT<T>::VEC;
    const int64_t st = int64_t(gridDim.x) * 256, tg = int64_t(blockIdx.x) * 256 + threadIdx.x;
    const int64_t ivn = idim / VEC, ovn = odim / VEC, xsv = xst / VEC, tot = nr * ovn;
    for (int64_t idx = tg; idx < tot; idx += st) {
        const int64_t r = idx / ovn, vc = idx - r * ovn;
        ptx_stg128_cs(reinterpret_cast<uint4*>(Y) + idx, (vc < ivn) ? ptx_ldg128_cs(reinterpret_cast<const uint4*>(X) +
                r * xsv + vc) : uint4{0u, 0u, 0u, 0u});
    }
}
// ---- 6. Token-Per-CTA Zero-Copy BSHD MLA Q/K/V Prep + Interleaved YARN RoPE ----
template <typename T> __device__ __forceinline__ float eval_qsc(const int64_t* pos, int64_t off, float beta, float
        inv_pe, int64_t pe_i, int pe_sh) {
    if (!pos) return 1.0f;
    const int64_t pi = pos[off];
    return VecT<T>::rnd(1.0f + beta * (ptx_lg2(1.0f + ((pe_sh >= 0 && pi >= 0) ? float(pi >> pe_sh) : ((pe_i > 0 && pi
            >= 0) ? float(pi / pe_i) : floorf(float(pi) * inv_pe)))) * PTX_LN2));
}
template <typename T> __global__ __launch_bounds__(256, 3) void mla_fwd_fast_k(const T* __restrict__ Qi, const T*
        __restrict__ KVi, const T* __restrict__ KRi, const T* __restrict__ Cos, const T* __restrict__ Sin, const
        int64_t* __restrict__ Pos, T* __restrict__ Qo, T* __restrict__ Ko, T* __restrict__ Vo, int64_t B, int64_t S,
        int64_t H, int64_t nope, int64_t rot, int64_t vd, int64_t vpad, int64_t qsb, int64_t qss, int64_t qsh, int64_t
        ksb, int64_t kss, int64_t ksh, int64_t rsb, int64_t rss, int64_t csb, int64_t css, int64_t psb, int64_t pss,
        bool inter, bool deinter, bool csh, bool obshd, float beta, float ipe, int64_t pei, int pesh) {
    constexpr int VEC = VecT<T>::VEC;
    __shared__ float sc0[32], ss0[32], sc1[32], ss1[32], s_qsc;
    __shared__ uint4 skr_u4[8], sqr_u4[8][8];
    T* skr = reinterpret_cast<T*>(skr_u4);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nv = int(nope / VEC), vv = int(vd / VEC), rv = int(
            rot / VEC), zv = int((vpad - vd) / VEC), hrot = int(rot >> 1);
    T* sqt = reinterpret_cast<T*>(sqr_u4[warp]);
    const int64_t qkd = nope + rot, tot = B * S;
    for (int64_t bs = blockIdx.x; bs < tot; bs += gridDim.x) {
        const int64_t s = bs % S, b = bs / S;
        const T* cr = Cos + b * csb + s * css;
        const T* sr = Sin + b * csb + s * css;
        const T* krs = KRi + b * rsb + s * rss;
        if (tid == 0) s_qsc = eval_qsc<T>(Pos, b * psb + s * pss, beta, ipe, pei, pesh);
        if (tid < hrot) {
            int i0 = inter ? (tid << 1) : tid, i1 = inter ? (i0 + 1) : (tid + hrot), o0 = (inter && !deinter) ? (tid <<
                    1) : tid, o1 = (inter && !deinter) ? (o0 + 1) : (tid + hrot), c1i = csh ? tid : (tid + hrot);
            float c0 = VecT<T>::to_f(cr[tid]), s0 = VecT<T>::to_f(sr[tid]), c1 = VecT<T>::to_f(cr[c1i]), s1 =
                    VecT<T>::to_f(sr[c1i]), k0 = VecT<T>::to_f(krs[i0]), k1 = VecT<T>::to_f(krs[i1]);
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
            const T* qs = Qi + b * qsb + s * qss + h * qsh;
            const T* kvs = KVi + b * ksb + s * kss + h * ksh;
            const int64_t didx = obshd ? (bs * H + h) : ((b * H + h) * S + s);
            T* qd = Qo + didx * qkd;
            T* kd = Ko + didx * qkd;
            T* vdst = Vo + didx * vpad;
            if (lane < nv) {
                if (Pos) {
                    float qv[VEC];
                    VecT<T>::ld_cs(qs + lane * VEC, qv);
                    for (int i = 0; i < VEC; ++i) qv[i] *= qsc;
                    VecT<T>::st_cs(qd + lane * VEC, qv);
                }
                else ptx_stg128_cs(reinterpret_cast<uint4*>(qd) + lane, ptx_ldg128_cs(reinterpret_cast<const uint4*>(
                        qs) + lane));
            }
            else if (lane >= 16 && lane < 16 + nv) ptx_stg128_cs(reinterpret_cast<uint4*>(kd) + (lane - 16),
                    ptx_ldg128_cs(reinterpret_cast<const uint4*>(kvs) + (lane - 16)));
            if (lane < vv) ptx_stg128_cs(reinterpret_cast<uint4*>(vdst) + lane, ptx_ldg128_cs(reinterpret_cast<const
                    uint4*>(kvs + nope) + lane));
            else if (lane >= 16 && lane < 16 + rv) ptx_stg128_cs(reinterpret_cast<uint4*>(kd + nope) + (lane - 16),
                    skr_u4[lane - 16]);
            else if (lane >= 16 + rv && lane < 16 + rv + zv) ptx_stg128_cs(reinterpret_cast<uint4*>(vdst + vd) + (lane
                    - 16 - rv), uint4{0u, 0u, 0u, 0u});
            if (lane < rv) sqr_u4[warp][lane] = ptx_ldg128_cs(reinterpret_cast<const uint4*>(qs + nope) + lane);
            __syncwarp();
            float y0 = 0.0f, y1 = 0.0f;
            int o0 = 0, o1 = 0;
            if (lane < hrot) {
                int i0 = inter ? (lane << 1) : lane, i1 = inter ? (i0 + 1) : (lane + hrot);
                o0 = (inter && !deinter) ? (lane << 1) : lane;
                o1 = (inter && !deinter) ? (o0 + 1) : (lane + hrot);
                float q0 = VecT<T>::to_f(sqt[i0]), q1 = VecT<T>::to_f(sqt[i1]);
                y0 = q0 * sc0[lane] - q1 * ss0[lane];
                y1 = q1 * sc1[lane] + q0 * ss1[lane];
                if (Pos) {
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
            if (lane < rv) ptx_stg128_cs(reinterpret_cast<uint4*>(qd + nope) + lane, sqr_u4[warp][lane]);
        }
        __syncthreads();
    }
}
template <typename T> __global__ __launch_bounds__(256, 3) void mla_bwd_fast_k(const T* __restrict__ dQo, const T*
        __restrict__ dKo, const T* __restrict__ dVo, const T* __restrict__ Cos, const T* __restrict__ Sin, const
        int64_t* __restrict__ Pos, T* __restrict__ dQb, T* __restrict__ dKVb, T* __restrict__ dKR, int64_t B, int64_t
        S, int64_t H, int64_t nope, int64_t rot, int64_t vd, int64_t qsb, int64_t qsh, int64_t qss, int64_t ksb,
        int64_t ksh, int64_t kss, int64_t vsb, int64_t vsh, int64_t vss, int64_t csb, int64_t css, int64_t psb, int64_t
        pss, bool inter, bool deinter, bool csh, float beta, float ipe, int64_t pei, int pesh) {
    constexpr int VEC = VecT<T>::VEC;
    __shared__ float sc0[32], ss0[32], sc1[32], ss1[32], s_qsc, sdk0[8][32], sdk1[8][32];
    __shared__ uint4 sqr_u4[8][8], skg_u4[8][8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nv = int(nope / VEC), vv = int(vd / VEC), rv = int(
            rot / VEC), hrot = int(rot >> 1);
    T* sqt = reinterpret_cast<T*>(sqr_u4[warp]);
    T* skt = reinterpret_cast<T*>(skg_u4[warp]);
    const int64_t qkd = nope + rot, kvd = nope + vd, tot = B * S;
    for (int64_t bs = blockIdx.x; bs < tot; bs += gridDim.x) {
        const int64_t s = bs % S, b = bs / S;
        const T* cr = Cos + b * csb + s * css;
        const T* sr = Sin + b * csb + s * css;
        if (tid == 0) s_qsc = eval_qsc<T>(Pos, b * psb + s * pss, beta, ipe, pei, pesh);
        if (tid < hrot) {
            int c1i = csh ? tid : (tid + hrot);
            sc0[tid] = VecT<T>::to_f(cr[tid]);
            ss0[tid] = VecT<T>::to_f(sr[tid]);
            sc1[tid] = VecT<T>::to_f(cr[c1i]);
            ss1[tid] = VecT<T>::to_f(sr[c1i]);
        }
        float dk0_r = 0.0f, dk1_r = 0.0f;
        __syncthreads();
        const float qsc = s_qsc;
        for (int64_t h = warp; h < H; h += 8) {
            const T* dqs = dQo + b * qsb + h * qsh + s * qss;
            const T* dks = dKo + b * ksb + h * ksh + s * kss;
            const T* dvs = dVo + b * vsb + h * vsh + s * vss;
            T* dqd = dQb + (bs * H + h) * qkd;
            T* dkvd = dKVb + (bs * H + h) * kvd;
            if (lane < nv) {
                if (Pos) {
                    float qv[VEC];
                    VecT<T>::ld_cs(dqs + lane * VEC, qv);
                    for (int i = 0; i < VEC; ++i) qv[i] *= qsc;
                    VecT<T>::st_cs(dqd + lane * VEC, qv);
                }
                else ptx_stg128_cs(reinterpret_cast<uint4*>(dqd) + lane, ptx_ldg128_cs(reinterpret_cast<const uint4*>(
                        dqs) + lane));
            }
            else if (lane >= 16 && lane < 16 + nv) ptx_stg128_cs(reinterpret_cast<uint4*>(dkvd) + (lane - 16),
                    ptx_ldg128_cs(reinterpret_cast<const uint4*>(dks) + (lane - 16)));
            if (lane < vv) ptx_stg128_cs(reinterpret_cast<uint4*>(dkvd + nope) + lane, ptx_ldg128_cs(
                    reinterpret_cast<const uint4*>(dvs) + lane));
            if (lane < rv) {
                sqr_u4[warp][lane] = ptx_ldg128_cs(reinterpret_cast<const uint4*>(dqs + nope) + lane);
                skg_u4[warp][lane] = ptx_ldg128_cs(reinterpret_cast<const uint4*>(dks + nope) + lane);
            }
            __syncwarp();
            float x0 = 0.0f, x1 = 0.0f;
            int i0 = 0, i1 = 0;
            if (lane < hrot) {
                i0 = inter ? (lane << 1) : lane;
                i1 = inter ? (i0 + 1) : (lane + hrot);
                int o0 = (inter && !deinter) ? (lane << 1) : lane, o1 = (inter && !deinter) ? (o0 + 1) : (lane + hrot);
                float dy0 = VecT<T>::to_f(sqt[o0]), dy1 = VecT<T>::to_f(sqt[o1]);
                if (Pos) {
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
            if (lane < rv) ptx_stg128_cs(reinterpret_cast<uint4*>(dqd + nope) + lane, sqr_u4[warp][lane]);
        }
        if (lane < hrot) {
            sdk0[warp][lane] = dk0_r;
            sdk1[warp][lane] = dk1_r;
        }
        __syncthreads();
        if (warp == 0 && lane < hrot) {
            T* dst = dKR + bs * rot;
            int i0 = inter ? (lane << 1) : lane, i1 = inter ? (i0 + 1) : (lane + hrot);
            float s0a = 0.0f, s1a = 0.0f;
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
struct NormScratch { torch::Tensor dw_part, retire, widx; };
NormScratch& get_norm_scratch(int dev, cudaStream_t st, int64_t elems, const torch::TensorOptions& opts) {
    static std::mutex mu;
    static std::unordered_map<uint64_t, NormScratch> tbl;
    std::lock_guard<std::mutex> lk(mu);
    const uint64_t key = (uint64_t(uint16_t(dev)) << 48) ^ (reinterpret_cast<uintptr_t>(st) & 0x0000ffffffffffffULL);
    auto& s = tbl[key];
    if (!s.retire.defined()) s.retire = torch::zeros({1}, opts.dtype(torch::kInt32));
    if (!s.widx.defined()) s.widx = torch::zeros({1}, opts.dtype(torch::kInt32));
    if (!s.dw_part.defined() || s.dw_part.numel() < elems) s.dw_part = torch::empty({elems}, opts.dtype(
            torch::kFloat32));
    return s;
}
inline void resolve_pe(double ope, float& ipe, int64_t& pei, int& pesh) {
    ipe = (ope > 0.0) ? float(1.0 / ope) : 0.0f;
    pei = (ope > 0.0) ? int64_t(ope) : 0;
    pesh = -1;
    if (pei > 0 && double(pei) == ope && (pei & (pei - 1)) == 0) pesh = __builtin_ctzll(static_cast<unsigned long
            long>(pei));
}
template <typename Fn> inline void dispatch_t(torch::ScalarType dt, Fn&& fn) {
    if (dt == torch::kBFloat16) fn(__nv_bfloat16{});
    else fn(float{});
}
template <typename Fn> inline void dispatch_mi(int64_t E, Fn&& fn) {
    if (E <= 128) fn(std::integral_constant<int, 4>{});
    else fn(std::integral_constant<int, 8>{});
}
} // namespace
std::vector<torch::Tensor> rmsnorm_fwd_cuda(torch::Tensor x, c10::optional<torch::Tensor> r_o,
        c10::optional<torch::Tensor> w_o, double eps, double off, bool fp32_mul) {
    c10::cuda::CUDAGuard cg(x.device());
    const int64_t M = x.size(0), D = x.size(1), xs = x.stride(0);
    const bool fa = r_o.has_value() && r_o.value().defined(), hw = w_o.has_value() && w_o.value().defined();
    auto y = torch::empty({M, D}, x.options()), rstd = torch::empty({M}, x.options().dtype(torch::kFloat32));
    torch::Tensor ho = fa ? torch::empty({M, D}, x.options()) : torch::Tensor();
    if (M == 0 || D == 0) return fa ? std::vector<torch::Tensor>{
        y, ho, rstd
    }
    : std::vector<torch::Tensor>{
        y, rstd
    };
    const int dev = x.device().index();
    const int64_t nsm = get_num_sms(dev);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev);
    dispatch_t(x.scalar_type(), [&](auto tag) { using T = decltype(tag); constexpr int VEC = VecT<T>::VEC; const T* xp
            = tcptr<T>(x); const T* rp = fa ? tcptr<T>(r_o.value()) : nullptr; const T* wp = hw ? tcptr<T>(w_o.value())
            : nullptr; T* yp = tptr<T>(y); T* hp = fa ? tptr<T>(ho) : nullptr; TORCH_CHECK(a16(xp) && a16(yp) && (!hw
            || a16(wp)) && (!fa || (a16(rp) && a16(hp))) && ((D % VEC) == 0) && ((xs % VEC) == 0) && D <= int64_t(512 *
            VEC), "rmsnorm_fwd_cuda requires 16B alignment and D % VEC == 0"); const bool wsm = (D <= int64_t(32 *
            VEC)), r512 = !wsm && (D > int64_t(256 * VEC)); const int64_t g = wsm ? std::min<int64_t>((M + 3) / 4, nsm
            * 16) : std::min<int64_t>(M, nsm * 2); if (wsm) rmsnorm_fwd_warp_k<T><<<g, 128, 0, st>>>(xp, rp, wp, yp,
            hp, rstd.data_ptr<float>(), M, D, xs, float(eps), float(off), fp32_mul); else if (r512) rmsnorm_fwd_k<T,
            512><<<g, 512, 0, st>>>(xp, rp, wp, yp, hp, rstd.data_ptr<float>(), M, D, xs, float(eps), float(off),
            fp32_mul); else rmsnorm_fwd_k<T, 256><<<g, 256, 0, st>>>(xp, rp, wp, yp, hp, rstd.data_ptr<float>(), M, D,
            xs, float(eps), float(off), fp32_mul); });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return fa ? std::vector<torch::Tensor>{
        y, ho, rstd
    }
    : std::vector<torch::Tensor>{
        y, rstd
    };
}
std::vector<torch::Tensor> rmsnorm_bwd_cuda(torch::Tensor dy, c10::optional<torch::Tensor> dh_o, torch::Tensor x,
        c10::optional<torch::Tensor> w_o, torch::Tensor rstd, double off, bool need_dw) {
    c10::cuda::CUDAGuard cg(x.device());
    const int64_t M = x.size(0), D = x.size(1), xs = x.stride(0);
    const bool hw = w_o.has_value() && w_o.value().defined(), hdh = dh_o.has_value() && dh_o.value().defined();
    auto dx = torch::empty({M, D}, x.options());
    torch::Tensor dw = (hw && need_dw) ? torch::empty({D}, w_o.value().options()) : torch::Tensor();
    if (M == 0 || D == 0) {
        if (hw && need_dw) dw.zero_();
        return {dx, dw};
    }
    const int dev = x.device().index();
    const int64_t nsm = get_num_sms(dev);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev);
    dispatch_t(x.scalar_type(), [&](auto tag) { using T = decltype(tag); constexpr int VEC = VecT<T>::VEC; const T* dyp
            = tcptr<T>(dy); const T* dhp = hdh ? tcptr<T>(dh_o.value()) : nullptr; const T* xp = tcptr<T>(x); const T*
            wp = hw ? tcptr<T>(w_o.value()) : nullptr; T* dxp = tptr<T>(dx); TORCH_CHECK(a16(dyp) && a16(xp) && a16(
            dxp) && (!hw || a16(wp)) && (!hdh || a16(dhp)) && ((D % VEC) == 0) && ((xs % VEC) == 0) && D <= int64_t(512
            * VEC), "rmsnorm_bwd_cuda requires 16B alignment and D % VEC == 0"); const bool wsm = (D <= int64_t(32 *
            VEC)), r512 = !wsm && (D > int64_t(256 * VEC)); const int64_t nc = wsm ? std::min<int64_t>((M + 3) / 4, nsm
            * 4) : std::min<int64_t>(M, (M <= 512) ? nsm : (nsm * 2)); float* dwp = (hw && need_dw) ?
            get_norm_scratch(dev, st, nc * D, x.options()).dw_part.data_ptr<float>() : nullptr; if (wsm)
            rmsnorm_bwd_warp_k<T><<<nc, 128, 0, st>>>(dyp, dhp, xp, wp, rstd.data_ptr<float>(), dxp, dwp, M, D, xs,
            float(off), need_dw); else if (r512) rmsnorm_bwd_k<T, 512><<<nc, 512, 0, st>>>(dyp, dhp, xp, wp,
            rstd.data_ptr<float>(), dxp, dwp, M, D, xs, float(off), need_dw); else rmsnorm_bwd_k<T, 256><<<nc, 256, 0,
            st>>>(dyp, dhp, xp, wp, rstd.data_ptr<float>(), dxp, dwp, M, D, xs, float(off), need_dw); if (hw &&
            need_dw) col_reduce_dw_k<T><<<(D + 127) / 128, 256, 0, st>>>(dwp, tptr<T>(dw), nc, D); });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx, dw};
}
std::vector<torch::Tensor> compact_active_labels_cuda(torch::Tensor labels, torch::Tensor count_cpu, int64_t
        vocab_size, int64_t ignore_index) {
    c10::cuda::CUDAGuard cg(labels.device());
    auto lc = labels.contiguous();
    const int64_t N = lc.numel();
    auto ai = torch::empty({N}, lc.options().dtype(torch::kInt64)), al = torch::empty({N}, lc.options().dtype(
            torch::kInt64)), cnt = torch::empty({1}, lc.options().dtype(torch::kInt32));
    cudaStream_t st = at::cuda::getCurrentCUDAStream(lc.device().index());
    compact_active_k<<<1, 256, 0, st>>>(lc.data_ptr<int64_t>(), ai.data_ptr<int64_t>(), al.data_ptr<int64_t>(),
            cnt.data_ptr<int32_t>(), N, vocab_size, ignore_index);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    cudaMemcpyAsync(count_cpu.data_ptr<int32_t>(), cnt.data_ptr<int32_t>(), sizeof(int32_t), cudaMemcpyDeviceToHost,
            st);
    return {ai, al};
}
void scatter_active_rows_cuda(torch::Tensor src, torch::Tensor active_idx, torch::Tensor dst) {
    c10::cuda::CUDAGuard cg(src.device());
    const int64_t na = active_idx.size(0), H = src.size(1);
    if (na == 0 || H == 0) return;
    const int dev = src.device().index();
    const int64_t nsm = get_num_sms(dev);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev);
    dispatch_t(src.scalar_type(), [&](auto tag) { using T = decltype(tag); const T* sp = tcptr<T>(src); T* dp =
            tptr<T>(dst); TORCH_CHECK(((H % VecT<T>::VEC) == 0) && a16(sp) && a16(dp),
            "scatter_active_rows_cuda alignment"); scatter_active_k<T><<<std::min<int64_t>(na, nsm * 8), 256, 0,
            st>>>(sp, active_idx.data_ptr<int64_t>(), dp, na, H); });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void rowwise_softcap_ce_inplace_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor loss_out,
        c10::optional<torch::Tensor> corr_out, c10::optional<torch::Tensor> gscale, int64_t ignore_index, double
        softcap, bool has_softcap, bool write_grad) {
    c10::cuda::CUDAGuard cg(logits.device());
    const int64_t nr = logits.size(0), V = logits.size(1);
    if (nr == 0 || V == 0) return;
    float* cp = (corr_out.has_value() && corr_out.value().defined()) ? corr_out.value().data_ptr<float>() : nullptr;
    torch::Tensor gsf = (gscale.has_value() && gscale.value().defined()) ? gscale.value().to(
            torch::kFloat32).contiguous() : torch::Tensor();
    const int dev = logits.device().index();
    const int64_t nsm = get_num_sms(dev);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev);
    dispatch_t(logits.scalar_type(), [&](auto tag) { using T = decltype(tag); TORCH_CHECK((V % VecT<T>::VEC) == 0 &&
            a16(tptr<T>(logits)), "rowwise_ce alignment"); rowwise_ce_k<T><<<std::min<int64_t>(nr, nsm * 4), 512, 0,
            st>>>(tptr<T>(logits), labels.data_ptr<int64_t>(), loss_out.data_ptr<float>(), cp, gsf.defined() ?
            gsf.data_ptr<float>() : nullptr, nr, V, logits.stride(0), ignore_index, float(softcap), has_softcap ?
            float(1.0 / softcap) : 0.0f, has_softcap, write_grad); });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
torch::Tensor glu_strided_fwd_cuda(torch::Tensor g, torch::Tensor u, int64_t act, double alpha, double lim, bool ca,
        bool up1) {
    c10::cuda::CUDAGuard cg(g.device());
    const int64_t nr = g.size(0), w = g.size(1);
    auto o = torch::empty({nr, w}, g.options());
    if (nr == 0 || w == 0) return o;
    const int dev = g.device().index();
    const int64_t nsm = get_num_sms(dev);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev);
    dispatch_t(g.scalar_type(), [&](auto tag) { using T = decltype(tag); constexpr int VEC = VecT<T>::VEC; const T* gp
            = tcptr<T>(g); const T* up = tcptr<T>(u); T* op = tptr<T>(o); TORCH_CHECK(((w % VEC) == 0) && ((g.stride(0)
            % VEC) == 0) && ((u.stride(0) % VEC) == 0) && a16(gp) && a16(up) && a16(op), "glu_fwd alignment");
            glu_fwd_k<T><<<std::min<int64_t>(nr, nsm * 8), 256, 0, st>>>(gp, up, op, nr, w, g.stride(0), u.stride(0),
            int(act), float(alpha), float(lim), ca, up1); });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return o;
}
void glu_strided_bwd_cuda(torch::Tensor g, torch::Tensor u, torch::Tensor dout, torch::Tensor dg, torch::Tensor du,
        c10::optional<torch::Tensor> ao_o, int64_t act, double alpha, double lim, bool ca, bool up1) {
    c10::cuda::CUDAGuard cg(g.device());
    const int64_t nr = g.size(0), w = g.size(1);
    if (nr == 0 || w == 0) return;
    const bool ea = ao_o.has_value() && ao_o.value().defined();
    const int dev = g.device().index();
    const int64_t nsm = get_num_sms(dev);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev);
    dispatch_t(g.scalar_type(), [&](auto tag) { using T = decltype(tag); constexpr int VEC = VecT<T>::VEC; const T* gp
            = tcptr<T>(g); const T* up = tcptr<T>(u); const T* dop = tcptr<T>(dout); T* dgp = tptr<T>(dg); T* dup =
            tptr<T>(du); T* aop = ea ? tptr<T>(ao_o.value()) : nullptr; TORCH_CHECK(((w % VEC) == 0) && ((g.stride(0) %
            VEC) == 0) && ((u.stride(0) % VEC) == 0) && ((dg.stride(0) % VEC) == 0) && ((du.stride(0) % VEC) == 0) &&
            a16(gp) && a16(up) && a16(dop) && a16(dgp) && a16(dup) && (!ea || a16(aop)), "glu_bwd alignment");
            glu_bwd_k<T><<<std::min<int64_t>(nr, nsm * 8), 256, 0, st>>>(gp, up, dop, dgp, dup, aop, nr, w, g.stride(
            0), u.stride(0), dg.stride(0), du.stride(0), int(act), float(alpha), float(lim), ca, up1); });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
torch::Tensor moe_gather_permute_fwd_cuda(torch::Tensor tokens, torch::Tensor sorted_idx) {
    c10::cuda::CUDAGuard cg(tokens.device());
    const int64_t ns = sorted_idx.size(0), H = tokens.size(1), ts = tokens.stride(0);
    auto o = torch::empty({ns, H}, tokens.options());
    if (ns == 0 || H == 0) return o;
    const int dev = tokens.device().index();
    const int64_t nsm = get_num_sms(dev);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev);
    dispatch_t(tokens.scalar_type(), [&](auto tag) { using T = decltype(tag); const T* tp = tcptr<T>(tokens); T* op =
            tptr<T>(o); TORCH_CHECK(((H % VecT<T>::VEC) == 0) && ((ts % VecT<T>::VEC) == 0) && a16(tp) && a16(op),
            "moe_perm alignment"); moe_perm_k<T><<<std::min<int64_t>(ns, nsm * 8), 256, 0, st>>>(tp,
            sorted_idx.data_ptr<int64_t>(), op, ns, H, ts); });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return o;
}
torch::Tensor moe_gather_reduce_cuda(torch::Tensor src, torch::Tensor inv_map, c10::optional<torch::Tensor> w_opt,
        c10::optional<torch::Tensor> a1_opt, c10::optional<torch::Tensor> a2_opt) {
    c10::cuda::CUDAGuard cg(src.device());
    const int64_t no = inv_map.size(0), tk = inv_map.size(1), ns = src.size(0), H = src.size(1), ss = src.stride(0);
    auto o = torch::empty({no, H}, src.options());
    if (no == 0 || H == 0) return o;
    const bool hw = w_opt.has_value() && w_opt.value().defined(), ha1 = a1_opt.has_value() && a1_opt.value().defined(),
            ha2 = a2_opt.has_value() && a2_opt.value().defined();
    torch::Tensor wf = hw ? w_opt.value().contiguous().to(torch::kFloat32) : torch::Tensor();
    torch::Tensor a1 = ha1 ? a1_opt.value() : torch::Tensor(), a2 = ha2 ? a2_opt.value() : torch::Tensor();
    const int64_t a1s = ha1 ? a1.stride(0) : 0, a2s = ha2 ? a2.stride(0) : 0;
    const int dev = src.device().index();
    const int64_t nsm = get_num_sms(dev);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev);
    dispatch_t(src.scalar_type(), [&](auto tag) { using T = decltype(tag); constexpr int VEC = VecT<T>::VEC; const T*
            sp = tcptr<T>(src); const T* a1p = ha1 ? tcptr<T>(a1) : nullptr; const T* a2p = ha2 ? tcptr<T>(a2) :
            nullptr; T* op = tptr<T>(o); TORCH_CHECK(((H % VEC) == 0) && ((ss % VEC) == 0) && a16(sp) && a16(op) && (
            !ha1 || (a16(a1p) && ((a1s % VEC) == 0))) && (!ha2 || (a16(a2p) && ((a2s % VEC) == 0))),
            "moe_reduce alignment"); moe_reduce_k<T><<<std::min<int64_t>(no, nsm * 8), 256, 0, st>>>(sp, hw ?
            wf.data_ptr<float>() : nullptr, inv_map.data_ptr<int64_t>(), a1p, a2p, op, no, ns, H, ss, a1s, a2s, tk);
            });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return o;
}
std::vector<torch::Tensor> moe_weighted_unpermute_bwd_cuda(torch::Tensor grad_out, c10::optional<torch::Tensor>
        exp_opt, torch::Tensor w, torch::Tensor tok_idx, bool need_wg) {
    c10::cuda::CUDAGuard cg(grad_out.device());
    const int64_t ns = tok_idx.size(0), H = grad_out.size(1), gs = grad_out.stride(0);
    auto ge = torch::empty({ns, H}, grad_out.options()), gw = torch::empty({need_wg ? ns : 0}, grad_out.options(
            ).dtype(torch::kFloat32));
    if (ns == 0 || H == 0) {
        if (need_wg) gw.zero_();
        return {ge, gw};
    }
    auto wf = w.contiguous().to(torch::kFloat32);
    const int dev = grad_out.device().index();
    const int64_t nsm = get_num_sms(dev);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev);
    dispatch_t(grad_out.scalar_type(), [&](auto tag) { using T = decltype(tag); const T* gop = tcptr<T>(grad_out); T*
            gep = tptr<T>(ge); const T* eop = (need_wg && exp_opt.has_value() && exp_opt.value().defined()) ?
            tcptr<T>(exp_opt.value()) : nullptr; TORCH_CHECK(((H % VecT<T>::VEC) == 0) && ((gs % VecT<T>::VEC) == 0) &&
            a16(gop) && a16(gep) && (!need_wg || a16(eop)), "moe_unperm_bwd alignment");
            moe_unperm_bwd_k<T><<<std::min<int64_t>(ns, nsm * 8), 256, 0, st>>>(gop, eop, wf.data_ptr<float>(),
            tok_idx.data_ptr<int64_t>(), gep, need_wg ? gw.data_ptr<float>() : nullptr, ns, H, gs); });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {ge, gw};
}
std::vector<torch::Tensor> moe_route_hist_scan_cuda(torch::Tensor experts, int64_t n_local, int64_t n_valid) {
    c10::cuda::CUDAGuard cg(experts.device());
    const int64_t nr = experts.size(0), tk = experts.size(1), rpb = std::max<int64_t>(1, 256 / tk), nb = (nr + rpb - 1)
            / rpb;
    auto oi = experts.options().dtype(torch::kInt32);
    auto offs = torch::zeros({n_local}, oi), ok = torch::empty({1}, oi);
    if (nr == 0) {
        ok.fill_(n_valid == 0 ? 1 : 0);
        return {offs, torch::empty({0, n_local}, oi), ok};
    }
    auto hist = torch::empty({nb, n_local}, oi), shift = torch::empty({nb, n_local}, oi);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(experts.device().index());
    route_hist_k<<<nb, 256, uint32_t(8 * n_local * sizeof(uint16_t)), st>>>(experts.data_ptr<int64_t>(),
            hist.data_ptr<int32_t>(), nr, tk, n_local, rpb);
    route_scan_k<<<1, 256, uint32_t(2 * n_local * sizeof(int32_t)), st>>>(hist.data_ptr<int32_t>(),
            offs.data_ptr<int32_t>(), shift.data_ptr<int32_t>(), ok.data_ptr<int32_t>(), nb, n_local, n_valid);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {offs, shift, ok};
}
std::vector<torch::Tensor> moe_route_place_cuda(torch::Tensor experts, torch::Tensor w, torch::Tensor shift, int64_t
        n_local, int64_t n_valid) {
    c10::cuda::CUDAGuard cg(experts.device());
    const int64_t nr = experts.size(0), tk = experts.size(1), rpb = std::max<int64_t>(1, 256 / tk), nb = (nr + rpb - 1)
            / rpb;
    auto dest = torch::empty({nr * tk}, experts.options().dtype(torch::kInt32)), stok = torch::empty({n_valid},
            experts.options().dtype(torch::kInt64)), sw = torch::empty({n_valid}, w.options()), seid = torch::empty(
            {n_valid}, experts.options().dtype(torch::kInt64)), imap = torch::empty({nr, tk}, experts.options().dtype(
            torch::kInt64));
    if (nr == 0) return {dest, stok, sw, seid, imap};
    cudaStream_t st = at::cuda::getCurrentCUDAStream(experts.device().index());
    dispatch_t(w.scalar_type(), [&](auto tag) { using WT = decltype(tag); route_place_k<WT><<<nb, 256, uint32_t(256 *
            sizeof(int32_t) + 8 * n_local * sizeof(uint16_t)), st>>>(experts.data_ptr<int64_t>(), tcptr<WT>(w),
            shift.data_ptr<int32_t>(), dest.data_ptr<int32_t>(), stok.data_ptr<int64_t>(), tptr<WT>(sw),
            seid.data_ptr<int64_t>(), imap.data_ptr<int64_t>(), nr, tk, n_local, n_valid, rpb); });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dest, stok, sw, seid, imap};
}
std::vector<torch::Tensor> mistral4_router_softmax_topk_fwd_cuda(torch::Tensor logits, c10::optional<torch::Tensor> b,
        int64_t tk, bool norm, double sc, double eps) {
    c10::cuda::CUDAGuard cg(logits.device());
    const int64_t nr = logits.size(0), E = logits.size(1);
    auto idx = torch::empty({nr, tk}, logits.options().dtype(torch::kInt64)), w = torch::empty({nr, tk},
            logits.options().dtype(torch::kFloat32)), lse = torch::empty({nr}, logits.options().dtype(
            torch::kFloat32));
    if (nr == 0) return {idx, w, lse};
    const bool hb = b.has_value() && b.value().defined();
    torch::Tensor bf = hb ? b.value().contiguous().to(torch::kFloat32) : torch::Tensor();
    const int dev = logits.device().index();
    const int64_t nsm = get_num_sms(dev), gr = std::min<int64_t>((nr + 3) / 4, nsm * 16);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev);
    dispatch_t(logits.scalar_type(), [&](auto tag) { using T = decltype(tag); dispatch_mi(E, [&](auto mi) {
            router_topk_fwd_k<T, decltype(mi)::value><<<gr, 128, 0, st>>>(tcptr<T>(logits), hb ? bf.data_ptr<float>() :
            nullptr, idx.data_ptr<int64_t>(), w.data_ptr<float>(), lse.data_ptr<float>(), nr, E, logits.stride(0), tk,
            float(sc), float(eps), norm); }); });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {idx, w, lse};
}
torch::Tensor mistral4_router_softmax_topk_bwd_cuda(torch::Tensor gw, torch::Tensor logits, torch::Tensor idx,
        torch::Tensor lse, bool norm, double sc, double eps) {
    c10::cuda::CUDAGuard cg(logits.device());
    const int64_t nr = logits.size(0), E = logits.size(1), tk = idx.size(1);
    auto dl = torch::empty({nr, E}, logits.options());
    if (nr == 0) return dl;
    auto gwf = gw.contiguous().to(torch::kFloat32);
    const int dev = logits.device().index();
    const int64_t nsm = get_num_sms(dev), gr = std::min<int64_t>((nr + 3) / 4, nsm * 16);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev);
    dispatch_t(logits.scalar_type(), [&](auto tag) { using T = decltype(tag); dispatch_mi(E, [&](auto mi) {
            router_topk_bwd_k<T, decltype(mi)::value><<<gr, 128, 0, st>>>(gwf.data_ptr<float>(), tcptr<T>(logits),
            idx.data_ptr<int64_t>(), lse.data_ptr<float>(), tptr<T>(dl), nr, E, logits.stride(0), tk, float(sc),
            float(eps), norm); }); });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dl;
}
torch::Tensor persistent_grad_norm_sq_cuda(std::vector<torch::Tensor> tensors) {
    TORCH_CHECK(!tensors.empty(), "tensors must be non-empty");
    const auto dev = tensors[0].device();
    c10::cuda::CUDAGuard cg(dev);
    const auto opts = tensors[0].options();
    const int di = dev.index();
    const int64_t nsm = get_num_sms(di);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(di);
    auto out_f64 = torch::zeros({1}, opts.dtype(torch::kFloat64));
    std::vector<torch::Tensor> f32_ts, bf16_ts, other_ts;
    for (const auto& t : tensors) {
        if (!t.defined() || t.numel() == 0) continue;
        if (t.is_contiguous() && t.scalar_type() == torch::kFloat32) f32_ts.push_back(t);
        else if (t.is_contiguous() && t.scalar_type() == torch::kBFloat16) bf16_ts.push_back(t);
        else other_ts.push_back(t);
    }
    bool started = false;
    auto launch_list = [&](const std::vector<torch::Tensor>& vec, auto tag) {
        using T = decltype(tag);
        for (size_t i = 0; i < vec.size(); ) {
            GNBatch B;
            B.n = 0;
            B.offs[0] = 0;
            while (i < vec.size() && B.n < GN_MAX_T) {
                B.ptrs[B.n] = vec[i].data_ptr();
                B.offs[B.n + 1] = B.offs[B.n] + vec[i].numel();
                ++B.n;
                ++i;
            }
            const int64_t total = B.offs[B.n];
            if (total <= 0) continue;
            const int grid = int(std::min<int64_t>(nsm * 4, (total + 1023) / 1024));
            auto& sc = get_norm_scratch(di, st, int64_t(grid) * 2, opts);
            grad_norm_sq_k<T><<<grid, 256, 0, st>>>(B, reinterpret_cast<double*>(sc.dw_part.data_ptr<float>()),
                    reinterpret_cast<uint32_t*>(sc.retire.data_ptr<int32_t>()), out_f64.data_ptr<double>(), started);
            started = true;
        }
    };
    launch_list(f32_ts, float{});
    launch_list(bf16_ts, __nv_bfloat16{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    for (const auto& t : other_ts) {
        auto tf = t.to(torch::kFloat64);
        out_f64.add_((tf * tf).sum());
    }
    return out_f64.squeeze(0).to(torch::kFloat32);
}
void fused_adamw_step_cuda(std::vector<torch::Tensor> params, std::vector<torch::Tensor> grads,
        std::vector<torch::Tensor> exp_avgs, std::vector<torch::Tensor> exp_avg_sqs, std::vector<torch::Tensor>
        bf16_outs, c10::optional<torch::Tensor> clip_coef, double lr, double beta1, double beta2, double eps, double
        weight_decay, int64_t step, int64_t grid_mul, int64_t flags) {
    const size_t nt = params.size();
    if (nt == 0) return;
    const auto dev = params[0].device();
    c10::cuda::CUDAGuard cg(dev);
    const int di = dev.index();
    const int64_t nsm = get_num_sms(di);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(di);
    torch::Tensor clip_f = (clip_coef.has_value() && clip_coef.value().defined()) ? clip_coef.value().to(
            torch::kFloat32).contiguous() : torch::Tensor();
    const float* cp = clip_f.defined() ? clip_f.data_ptr<float>() : nullptr;
    const double bc1 = 1.0 - std::pow(beta1, double(step)), bc2 = 1.0 - std::pow(beta2, double(step));
    const float ss = float(lr / bc1), ib2 = float(1.0 / std::sqrt(bc2)), wds = float(1.0 - lr * weight_decay), b1 =
            float(beta1), b2 = float(beta2), ob1 = float(1.0 - beta1), ob2 = float(1.0 - beta2), ef = float(eps);
    const int64_t gm = std::max<int64_t>(1, grid_mul);
    (void)flags;
    auto& sc = get_norm_scratch(di, st, 16, params[0].options());
    uint32_t* widx = reinterpret_cast<uint32_t*>(sc.widx.data_ptr<int32_t>());
    dispatch_t(params[0].scalar_type(), [&](auto tag) { using T = decltype(tag); constexpr int BT = 128; constexpr
            int64_t TILE = int64_t(BT) * VecT<T>::VEC * 2; for (size_t i = 0; i < nt; ) { AWBatch B; B.n = 0; B.offs[0]
            = 0; while (i < nt && B.n < AW_MAX_T) { const int64_t nel = params[i].numel(); if (nel > 0) { B.p[B.n] =
            params[i].data_ptr(); B.g[B.n] = grads[i].data_ptr(); B.m[B.n] = exp_avgs[i].data_ptr(); B.v[B.n] =
            exp_avg_sqs[i].data_ptr(); B.b[B.n] = (i < bf16_outs.size() && bf16_outs[i].defined() &&
            bf16_outs[i].numel() == nel) ? bf16_outs[i].data_ptr() : nullptr; B.offs[B.n + 1] = B.offs[B.n] + nel;
            ++B.n; } ++i; } const int64_t total = B.offs[B.n]; if (total <= 0) continue; const int64_t n_tiles = (total
            + TILE - 1) / TILE; const int gr = int(std::min<int64_t>(nsm * gm, (n_tiles + 15) / 16)); cudaMemsetAsync(
            widx, 0, sizeof(uint32_t), st); adamw_step_k<T, BT><<<gr, BT, 0, st>>>(B, widx, cp, ss, ib2, wds, b1, b2,
            ob1, ob2, ef); } });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void scale_if_not_one_inplace_cuda(torch::Tensor x, torch::Tensor scale) {
    c10::cuda::CUDAGuard cg(x.device());
    const int64_t N = x.numel();
    if (N == 0) return;
    auto sf = scale.to(x.device(), torch::kFloat32).contiguous();
    const int dev = x.device().index();
    const int64_t nsm = get_num_sms(dev);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev);
    dispatch_t(x.scalar_type(), [&](auto tag) { using T = decltype(tag); T* xp = tptr<T>(x); TORCH_CHECK(a16(xp) && (N
            % VecT<T>::VEC) == 0, "scale_if_not_one alignment"); scale_if_not_one_k<T><<<int(std::min<int64_t>(nsm * 4,
            (N + 2047) / 2048)), 256, 0, st>>>(xp, sf.data_ptr<float>(), N); });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
torch::Tensor cast_dtype_cuda(torch::Tensor x, bool to_bf16, int64_t grid_mul) {
    c10::cuda::CUDAGuard cg(x.device());
    auto xc = x.contiguous();
    auto y = torch::empty(xc.sizes(), xc.options().dtype(to_bf16 ? torch::kBFloat16 : torch::kFloat32));
    const int64_t N = xc.numel();
    if (N == 0) return y;
    const int dev = xc.device().index();
    const int64_t nsm = get_num_sms(dev);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev);
    const int64_t abs_gm = (grid_mul == 0) ? 4 : std::abs(grid_mul);
    if (to_bf16) {
        const float* xp = xc.data_ptr<float>();
        __nv_bfloat16* yp = tptr<__nv_bfloat16>(y);
        const bool iv = a16(xp) && a16(yp);
        const int64_t nb = std::max<int64_t>(1, iv ? ((N + 4095) / 4096) : ((N + 255) / 256));
        cast_f32_bf16_k<true><<<int(std::min<int64_t>(nsm * abs_gm, nb)), 256, 0, st>>>(xp, yp, N, iv);
    }
    else {
        const __nv_bfloat16* xp = tcptr<__nv_bfloat16>(xc);
        float* yp = y.data_ptr<float>();
        const bool iv = ((reinterpret_cast<uintptr_t>(xp) & 7u) == 0u) && a16(yp);
        const int64_t nb = std::max<int64_t>(1, iv ? ((N + 1023) / 1024) : ((N + 255) / 256));
        cast_bf16_f32_k<true, false><<<int(std::min<int64_t>(nsm * abs_gm, nb)), 256, 0, st>>>(xp, yp, nullptr,
                nullptr, nullptr, N, iv);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
std::vector<torch::Tensor> cast_bf16_f32_with_norm_cuda(torch::Tensor x, int64_t grid_mul) {
    c10::cuda::CUDAGuard cg(x.device());
    auto xc = x.contiguous();
    auto y = torch::empty(xc.sizes(), xc.options().dtype(torch::kFloat32));
    const int64_t N = xc.numel();
    auto sq_out = torch::zeros({1}, xc.options().dtype(torch::kFloat64));
    if (N == 0) return {y, sq_out};
    const int dev = xc.device().index();
    const int64_t nsm = get_num_sms(dev);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev);
    const int64_t abs_gm = (grid_mul == 0) ? 4 : std::abs(grid_mul);
    const __nv_bfloat16* xp = tcptr<__nv_bfloat16>(xc);
    float* yp = y.data_ptr<float>();
    const bool iv = ((reinterpret_cast<uintptr_t>(xp) & 7u) == 0u) && a16(yp);
    const int64_t nb = std::max<int64_t>(1, iv ? ((N + 1023) / 1024) : ((N + 255) / 256));
    const int gr = int(std::min<int64_t>(nsm * abs_gm, nb));
    auto& sc = get_norm_scratch(dev, st, int64_t(gr) * 2, xc.options());
    cast_bf16_f32_k<true, true><<<gr, 256, 0, st>>>(xp, yp, reinterpret_cast<double*>(sc.dw_part.data_ptr<float>()),
            reinterpret_cast<uint32_t*>(sc.retire.data_ptr<int32_t>()), sq_out.data_ptr<double>(), N, iv);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y, sq_out};
}
torch::Tensor slice_pad_last_dim_cuda(torch::Tensor x, int64_t out_dim) {
    c10::cuda::CUDAGuard cg(x.device());
    const int64_t nr = x.size(0), idim = x.size(1), xst = x.stride(0);
    auto y = torch::empty({nr, out_dim}, x.options());
    if (nr == 0 || out_dim == 0) return y;
    const int dev = x.device().index();
    const int64_t nsm = get_num_sms(dev);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev);
    dispatch_t(x.scalar_type(), [&](auto tag) { using T = decltype(tag); constexpr int VEC = VecT<T>::VEC; const T* xp
            = tcptr<T>(x); T* yp = tptr<T>(y); TORCH_CHECK(((idim % VEC) == 0) && ((out_dim % VEC) == 0) && ((xst %
            VEC) == 0) && a16(xp) && a16(yp), "slice_pad alignment"); const int64_t tot = nr * (out_dim / VEC);
            slice_pad_k<T><<<int(std::min<int64_t>(nsm * 8, (tot + 255) / 256)), 256, 0, st>>>(xp, yp, nr, idim,
            out_dim, xst); });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
std::vector<torch::Tensor> mistral4_mla_prep_qkv_fwd_cuda(torch::Tensor q, torch::Tensor kv, torch::Tensor kr,
        torch::Tensor cos, torch::Tensor sin, c10::optional<torch::Tensor> pos, int64_t nope, int64_t rot, int64_t vd,
        int64_t vpad, bool inter, bool deinter, bool obshd, bool use_pos, double beta, double ope) {
    TORCH_CHECK(rot <= 64 && vpad >= vd, "rot <= 64 and vpad >= vd required");
    c10::cuda::CUDAGuard cg(q.device());
    const int64_t B = q.size(0), S = q.size(1), H = q.size(2), qkd = nope + rot;
    auto qo = obshd ? torch::empty({B, S, H, qkd}, q.options()) : torch::empty({B, H, S, qkd}, q.options()), ko = obshd
            ? torch::empty({B, S, H, qkd}, q.options()) : torch::empty({B, H, S, qkd}, q.options()), vo = obshd ?
            torch::empty({B, S, H, vpad}, q.options()) : torch::empty({B, H, S, vpad}, q.options());
    if (B * S * H == 0) return {qo, ko, vo};
    const int dev = q.device().index();
    const int64_t nsm = get_num_sms(dev);
    const bool upos = use_pos && pos.has_value() && pos.value().defined();
    torch::Tensor pi = upos ? pos.value().contiguous().to(torch::kInt64) : torch::Tensor();
    const int64_t psb = upos ? ((pi.size(0) == 1) ? 0 : pi.stride(0)) : 0, pss = upos ? pi.stride(1) : 0, csb = (
            cos.size(0) == 1) ? 0 : cos.stride(0), gr = std::min<int64_t>(B * S, nsm * 8);
    float ipe;
    int64_t pei;
    int pesh;
    resolve_pe(ope, ipe, pei, pesh);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev);
    dispatch_t(q.scalar_type(), [&](auto tag) { using T = decltype(tag); mla_fwd_fast_k<T><<<gr, 256, 0, st>>>(
            tcptr<T>(q), tcptr<T>(kv), tcptr<T>(kr), tcptr<T>(cos), tcptr<T>(sin), upos ? pi.data_ptr<int64_t>() :
            nullptr, tptr<T>(qo), tptr<T>(ko), tptr<T>(vo), B, S, H, nope, rot, vd, vpad, q.stride(0), q.stride(1),
            q.stride(2), kv.stride(0), kv.stride(1), kv.stride(2), kr.stride(0), kr.stride(1), csb, cos.stride(1), psb,
            pss, inter, deinter, cos.size(2) == (rot >> 1), obshd, float(beta), ipe, pei, pesh); });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {qo, ko, vo};
}
std::vector<torch::Tensor> mistral4_mla_prep_qkv_bwd_cuda(torch::Tensor dq, torch::Tensor dk, torch::Tensor dv,
        torch::Tensor cos, torch::Tensor sin, c10::optional<torch::Tensor> pos, int64_t nope, int64_t rot, int64_t vd,
        bool inter, bool deinter, bool use_pos, double beta, double ope) {
    TORCH_CHECK(rot <= 64, "rot <= 64 required");
    c10::cuda::CUDAGuard cg(dq.device());
    const int64_t B = dq.size(0), H = dq.size(1), S = dq.size(2);
    auto dqb = torch::empty({B, S, H, nope + rot}, dq.options()), dkvb = torch::empty({B, S, H, nope + vd},
            dq.options()), dkr = torch::empty({B, S, rot}, dq.options());
    if (B * S * H == 0) return {dqb, dkvb, dkr};
    const int dev = dq.device().index();
    const int64_t nsm = get_num_sms(dev);
    const bool upos = use_pos && pos.has_value() && pos.value().defined();
    torch::Tensor pi = upos ? pos.value().contiguous().to(torch::kInt64) : torch::Tensor();
    const int64_t psb = upos ? ((pi.size(0) == 1) ? 0 : pi.stride(0)) : 0, pss = upos ? pi.stride(1) : 0, csb = (
            cos.size(0) == 1) ? 0 : cos.stride(0), gr = std::min<int64_t>(B * S, nsm * 8);
    float ipe;
    int64_t pei;
    int pesh;
    resolve_pe(ope, ipe, pei, pesh);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev);
    dispatch_t(dq.scalar_type(), [&](auto tag) { using T = decltype(tag); mla_bwd_fast_k<T><<<gr, 256, 0, st>>>(
            tcptr<T>(dq), tcptr<T>(dk), tcptr<T>(dv), tcptr<T>(cos), tcptr<T>(sin), upos ? pi.data_ptr<int64_t>() :
            nullptr, tptr<T>(dqb), tptr<T>(dkvb), tptr<T>(dkr), B, S, H, nope, rot, vd, dq.stride(0), dq.stride(1),
            dq.stride(2), dk.stride(0), dk.stride(1), dk.stride(2), dv.stride(0), dv.stride(1), dv.stride(2), csb,
            cos.stride(1), psb, pss, inter, deinter, cos.size(2) == (rot >> 1), float(beta), ipe, pei, pesh); });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dqb, dkvb, dkr};
}"""


def _unwrap_act(t: torch.Tensor | None) -> torch.Tensor | None:
    fn = getattr(t, "to_local", None) if t is not None else None
    return fn() if callable(fn) else t


def _unwrap_param(t: torch.Tensor | None) -> torch.Tensor | None:
    fn = getattr(t, "to_local", None) if t is not None else None
    if not callable(fn):
        return t
    mesh = getattr(t, "device_mesh", None)
    if (
        mesh is not None
        and mesh.size() > 1
        and any(getattr(p, "is_shard", lambda: False)() for p in getattr(t, "placements", ()))
    ):
        return t.full_tensor()
    return fn()


_EXT_FUNCS = (
    "rmsnorm_fwd_cuda rmsnorm_bwd_cuda compact_active_labels_cuda scatter_active_rows_cuda "
    "rowwise_softcap_ce_inplace_cuda glu_strided_fwd_cuda glu_strided_bwd_cuda "
    "moe_gather_permute_fwd_cuda moe_gather_reduce_cuda moe_weighted_unpermute_bwd_cuda "
    "moe_route_hist_scan_cuda moe_route_place_cuda mistral4_router_softmax_topk_fwd_cuda "
    "mistral4_router_softmax_topk_bwd_cuda mistral4_mla_prep_qkv_fwd_cuda "
    "mistral4_mla_prep_qkv_bwd_cuda persistent_grad_norm_sq_cuda fused_adamw_step_cuda "
    "scale_if_not_one_inplace_cuda cast_dtype_cuda cast_bf16_f32_with_norm_cuda slice_pad_last_dim_cuda"
).split()


def get_mistral4_ptx_ext(force_reload: bool = False) -> Any:
    """Compile (once, OS-flock multi-rank safe) and return the unified Hopper sm_90a Mistral4 PTX extension."""
    global _ext_module
    if _ext_module is not None and not force_reload:
        return _ext_module
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9):
        return None
    with _ext_lock:
        if _ext_module is not None and not force_reload:
            return _ext_module
        sig = hashlib.sha256((_MISTRAL4_CPP_SRC + _MISTRAL4_CUDA_SRC).encode("utf-8")).hexdigest()[:12]
        ext_name = f"halo_mistral4_sm90_ptx_ext_{sig}"
        build_root = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(tempfile.gettempdir(), "halo_ptx_ext")
        build_dir = os.path.join(build_root, ext_name)
        os.makedirs(build_dir, exist_ok=True)
        with open(os.path.join(build_root, f"{ext_name}.lock"), "w", encoding="utf-8") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            try:
                if _ext_module is None or force_reload:
                    _ext_module = load_inline(
                        name=ext_name,
                        cpp_sources=_MISTRAL4_CPP_SRC,
                        cuda_sources=_MISTRAL4_CUDA_SRC,
                        functions=_EXT_FUNCS,
                        build_directory=build_dir,
                        extra_cflags=["-O3"],
                        extra_cuda_cflags=[
                            "-gencode=arch=compute_90a,code=sm_90a",
                            "-O3",
                            "--expt-relaxed-constexpr",
                            "--threads=8",
                        ],
                        verbose=False,
                    )
            finally:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        return _ext_module


def _as_2d_last_contig(x: torch.Tensor) -> torch.Tensor:
    D = x.shape[-1]
    if x.ndim == 2 and x.stride(1) == 1:
        return x
    if x.ndim == 3 and x.stride(2) == 1 and x.stride(0) == x.shape[1] * x.stride(1):
        return x.as_strided((x.shape[0] * x.shape[1], D), (x.stride(1), 1))
    return x.contiguous().view(-1, D)


def _eager_rmsnorm(x: torch.Tensor, w: torch.Tensor | None, eps: float, off: float, fp32_mul: bool) -> torch.Tensor:
    xf = x.float()
    xh = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if w is None:
        return xh.to(x.dtype)
    wf = w.float() + off
    return (xh * wf).to(x.dtype) if fp32_mul else xh.to(x.dtype) * wf.to(x.dtype)


class _PTXRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        res: torch.Tensor | None,
        w: torch.Tensor | None,
        cfg: tuple,
        replay_info: tuple[dict, str, bool] | None = None,
    ):
        eps, off, fp32_mul = cfg
        wc = (
            (w if (w.dtype == x.dtype and w.is_contiguous()) else w.contiguous().to(x.dtype))
            if w is not None
            else None
        )
        ws = wc if wc is not None else torch.empty(0, device=x.device)
        if res is None:
            x2 = _as_2d_last_contig(x)
            cached = (
                replay_slot_pop(replay_info[0], replay_info[1])
                if (replay_info is not None and replay_info[2])
                else None
            )
            if cached is not None:
                y2, rs = cached
            else:
                y2, rs = get_mistral4_ptx_ext().rmsnorm_fwd_cuda(x2, None, wc, eps, off, fp32_mul)
                if replay_info is not None and not replay_info[2]:
                    replay_slot_store(
                        replay_info[0], replay_info[1], x.device, y2.nbytes + rs.nbytes, (y2.detach(), rs.detach())
                    )
            ctx.save_for_backward(x2, ws, rs)
            ctx.meta = (False, w is not None, w.dtype if w is not None else None, None, x.shape, off)
            return y2.view(x.shape)
        cached = (
            replay_slot_pop(replay_info[0], replay_info[1]) if (replay_info is not None and replay_info[2]) else None
        )
        if cached is not None:
            y2, h2, rs = cached
        else:
            D = x.shape[-1]
            xc = x if x.is_contiguous() else x.contiguous()
            rc = res if (res.dtype == x.dtype and res.is_contiguous()) else res.contiguous().to(x.dtype)
            y2, h2, rs = get_mistral4_ptx_ext().rmsnorm_fwd_cuda(
                xc.view(-1, D), rc.view(-1, D), wc, eps, off, fp32_mul
            )
            if replay_info is not None and not replay_info[2]:
                replay_slot_store(
                    replay_info[0],
                    replay_info[1],
                    x.device,
                    y2.nbytes + h2.nbytes + rs.nbytes,
                    (y2.detach(), h2.detach(), rs.detach()),
                )
        ctx.save_for_backward(h2, ws, rs)
        ctx.meta = (True, w is not None, w.dtype if w is not None else None, res.dtype, x.shape, off)
        return y2.view(x.shape), h2.view(x.shape)

    @staticmethod
    def backward(ctx: Any, *grads):
        h2, ws, rs = ctx.saved_tensors
        fused, hw, wdt, rdt, shape, off = ctx.meta
        wc, ndw, dt, D = (ws if hw else None), bool(hw and ctx.needs_input_grad[2]), h2.dtype, shape[-1]
        g0 = grads[0]
        dy2 = (
            (g0 if (g0.dtype == dt and g0.is_contiguous()) else g0.contiguous().to(dt)).view(-1, D)
            if g0 is not None
            else torch.zeros_like(h2)
        )
        g1 = grads[1] if fused else None
        dh2 = (
            (g1 if (g1.dtype == dt and g1.is_contiguous()) else g1.contiguous().to(dt)).view(-1, D)
            if g1 is not None
            else None
        )
        dx2, dwo = get_mistral4_ptx_ext().rmsnorm_bwd_cuda(dy2, dh2, h2, wc, rs, off, ndw)
        dx, dw = dx2.view(shape), (dwo.to(wdt) if (ndw and dwo.numel() > 0) else None)
        if not fused:
            return dx, None, dw, None, None
        return (
            (dx if ctx.needs_input_grad[0] else None),
            (dx.to(rdt) if ctx.needs_input_grad[1] else None),
            dw,
            None,
            None,
        )


def ptx_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-6,
    *,
    weight_offset: float = 0.0,
    mul_in_fp32: bool = True,
    replay_info: tuple[dict, str, bool] | None = None,
) -> torch.Tensor:
    """Persistent 132-SM, Last-CTA deterministic Hopper PTX RMSNorm (supports strided rows)."""
    xl, wl = _unwrap_act(x), _unwrap_param(weight)
    assert xl is not None
    if xl.is_cuda and xl.dtype in _PTX_DTYPES and get_mistral4_ptx_ext() is not None:
        return _PTXRMSNormFn.apply(xl, None, wl, (float(eps), float(weight_offset), bool(mul_in_fp32)), replay_info)
    return _eager_rmsnorm(xl, wl, float(eps), float(weight_offset), bool(mul_in_fp32))


def ptx_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float = 1e-6,
    *,
    weight_offset: float = 0.0,
    mul_in_fp32: bool = True,
    replay_info: tuple[dict, str, bool] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass Hopper PTX fused residual-add + RMSNorm returning ``(normed_y, updated_residual_h)``."""
    xl, rl, wl = _unwrap_act(x), _unwrap_act(residual), _unwrap_param(weight)
    assert xl is not None and rl is not None
    if xl.is_cuda and xl.dtype in _PTX_DTYPES and get_mistral4_ptx_ext() is not None:
        return _PTXRMSNormFn.apply(xl, rl, wl, (float(eps), float(weight_offset), bool(mul_in_fp32)), replay_info)
    h = (xl.float() + rl.float()).to(xl.dtype)
    return _eager_rmsnorm(h, wl, float(eps), float(weight_offset), bool(mul_in_fp32)), h


def launch_async_active_labels(
    shift_labels: torch.Tensor | None, vocab_size: int, ignore_index: int = LABEL_IGNORE_INDEX
) -> _ActiveLabelPlan | None:
    """Launch 0-atomic side-stream label compaction overlapped behind the backbone (0 main-stream sync)."""
    if shift_labels is None or not shift_labels.is_cuda or get_mistral4_ptx_ext() is None:
        return None
    yl = _unwrap_act(shift_labels)
    assert yl is not None
    yf = yl.reshape(-1)
    if yf.numel() == 0:
        return None
    dev = yf.device
    di = dev.index if dev.index is not None else torch.cuda.current_device()
    side = _active_streams.get(di)
    if side is None:
        side = _active_streams[di] = torch.cuda.Stream(device=dev)
    cnt = _active_count_cpu.get(di)
    if cnt is None:
        cnt = _active_count_cpu[di] = torch.empty((1,), dtype=torch.int32, pin_memory=True)
    rev, done = torch.cuda.Event(), torch.cuda.Event()
    rev.record(torch.cuda.current_stream(dev))
    side.wait_event(rev)
    with torch.cuda.stream(side):
        ai, al = get_mistral4_ptx_ext().compact_active_labels_cuda(
            yf.to(torch.long), cnt, int(vocab_size), int(ignore_index)
        )
        done.record(side)
    return _ActiveLabelPlan(ai, al, cnt, done, yf.numel(), int(vocab_size), int(ignore_index))


class _PTXCublasSoftcapCEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        cfg: tuple,
        plan: _ActiveLabelPlan | None,
        denom_t: torch.Tensor | None,
    ):
        softcap, unpadded_v, ign, is_mean, chunk_rows, ret_acc = cfg
        orig_hs, H, full_v = hidden.shape, hidden.shape[-1], weight.shape[0]
        hf, yf = hidden.reshape(-1, H), labels.reshape(-1).to(torch.long)
        n_total = hf.shape[0]
        v_eff = int(unpadded_v) if (unpadded_v is not None and 0 < int(unpadded_v) < full_v) else full_v
        w_eff = weight[:v_eff] if v_eff < full_v else weight
        ac = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else None
        gdt = next((d for d in (ac, hf.dtype, w_eff.dtype) if d in _HALF_DTYPES), torch.float32)
        ndh, ndw, ext = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1]), get_mistral4_ptx_ext()
        if w_eff.dtype == gdt:
            wc = w_eff.contiguous()
        elif _TUNING["ptx_fwd_cast"] and w_eff.dtype == torch.float32 and gdt == torch.bfloat16:
            wc = ext.cast_dtype_cuda(w_eff, True, int(_TUNING["cast_grid_mul"]))
        else:
            wc = w_eff.to(gdt).contiguous()
        eb = torch.empty((), dtype=gdt).element_size()
        max_r = max(1, MAX_CHUNK_BUFFER_BYTES // max(1, v_eff * eb))
        eff_c = max(1, min(chunk_rows, (max_r // 64) * 64 if max_r >= 64 else max_r))
        wg, cap_v = (ndh or ndw), (float(softcap) if (softcap is not None and float(softcap) > 0.0) else None)

        a_idx, hw, yw, vden = None, hf, yf, None
        if plan is not None and plan.n_total == n_total and plan.vocab_size == v_eff and plan.ignore_index == ign:
            plan.done_ev.synchronize()
            torch.cuda.current_stream(hf.device).wait_event(plan.done_ev)
            na = int(plan.count_cpu.item())
            vden = float(na)
            if 0 < na < n_total:
                a_idx = plan.active_idx[:na]
                hw = ext.moe_gather_permute_fwd_cuda(hf if hf.stride(-1) == 1 else hf.contiguous(), a_idx)
                yw = plan.active_labels[:na]
            elif na == 0:
                hw, yw = hf[:0], yf[:0]

        inv_v = (
            torch.tensor(1.0 / max(1.0, vden), device=hf.device, dtype=torch.float32)
            if vden is not None
            else ((yf != ign) & (yf >= 0) & (yf < v_eff)).float().sum().clamp(min=1.0).reciprocal()
        )
        inv_d = (
            denom_t.to(device=hf.device, dtype=torch.float32).clamp(min=1.0).reciprocal()
            if denom_t is not None
            else (inv_v if is_mean else torch.ones((), device=hf.device, dtype=torch.float32))
        )
        nr_real = hw.shape[0]
        pad_r = ((nr_real + 7) & ~7) - nr_real if nr_real > 0 else 0
        if pad_r > 0:
            hw, yw = F.pad(hw, (0, 0, 0, pad_r)), F.pad(yw, (0, pad_r), value=ign)
        nr = hw.shape[0]
        loss_r = (torch.empty if nr > 0 else torch.zeros)((nr,), device=hf.device, dtype=torch.float32)
        corr_r = (
            (torch.empty if nr > 0 else torch.zeros)((nr,), device=hf.device, dtype=torch.float32) if ret_acc else None
        )
        gh_w = torch.empty((nr, H), device=hf.device, dtype=gdt) if (wg and ndh) else None
        n_chunks = (nr + eff_c - 1) // eff_c if nr > 0 else 0
        fp32_dw = (w_eff.dtype == torch.float32 or n_chunks > 1) and gdt in _HALF_DTYPES
        dw_dt = torch.float32 if fp32_dw else (gdt if gdt in _HALF_DTYPES else torch.float32)
        alloc = torch.empty if nr > 0 else torch.zeros
        gw = (
            None
            if (fp32_dw and nr > 0)
            else (alloc((v_eff, H), device=wc.device, dtype=dw_dt) if (wg and ndw) else None)
        )
        if nr > 0:
            lbuf = torch.empty((min(nr, eff_c), v_eff), device=hf.device, dtype=gdt)
            for s in range(0, nr, eff_c):
                e = min(s + eff_c, nr)
                hc = (hw[s:e] if hw[s:e].dtype == gdt else hw[s:e].to(gdt)).contiguous()
                lc = lbuf[: e - s]
                torch.mm(hc, wc.t(), out=lc)
                ext.rowwise_softcap_ce_inplace_cuda(
                    lc,
                    yw[s:e].contiguous(),
                    loss_r[s:e],
                    corr_r[s:e] if corr_r is not None else None,
                    inv_d,
                    ign,
                    float(cap_v or 1.0),
                    cap_v is not None,
                    wg,
                )
                if wg:
                    if ndh and gh_w is not None:
                        torch.mm(lc, wc, out=gh_w[s:e])
                    if ndw:
                        if fp32_dw:
                            if gw is None:
                                gw = torch.mm(lc.t(), hc, out_dtype=torch.float32)
                            else:
                                torch.addmm(gw, lc.t(), hc, out_dtype=torch.float32, out=gw)
                        elif gw is not None:
                            torch.mm(lc.t(), hc, out=gw) if s == 0 else gw.addmm_(lc.t(), hc)

        gh_flat = gh_w[:nr_real] if (gh_w is not None and pad_r > 0) else gh_w
        if wg and ndh and gh_flat is not None and (a_idx is not None or vden == 0.0):
            gh_src = gh_flat
            gh_flat = torch.zeros((n_total, H), device=hf.device, dtype=gdt)
            if a_idx is not None:
                ext.scatter_active_rows_cuda(gh_src, a_idx, gh_flat)
        acc = (corr_r.sum() * inv_v) if corr_r is not None else torch.zeros((), device=hf.device, dtype=torch.float32)
        ctx.mark_non_differentiable(acc)
        ctx.save_for_backward(gh_flat, gw)
        ctx.meta = (orig_hs, hidden.dtype, weight.dtype, full_v, v_eff)
        return loss_r.sum() * inv_d, acc

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor, _ga: Any):
        gh, gw = ctx.saved_tensors
        orig_hs, hdt, wdt, full_v, v_eff = ctx.meta
        ext = get_mistral4_ptx_ext()
        grad_h = None
        if gh is not None:
            if gh.dtype == hdt:
                ext.scale_if_not_one_inplace_cuda(gh, grad_out)
                grad_h = gh.view(orig_hs)
            else:
                grad_h = (gh.float() * grad_out.float()).to(hdt).view(orig_hs)
        grad_w = None
        if gw is not None:
            if gw.dtype == wdt:
                ext.scale_if_not_one_inplace_cuda(gw, grad_out)
                gwe = gw
            else:
                gwe = (gw * grad_out.float()).to(wdt)
            grad_w = torch.zeros((full_v, gwe.shape[1]), device=gwe.device, dtype=wdt) if v_eff < full_v else gwe
            if v_eff < full_v:
                grad_w[:v_eff] = gwe
        return grad_h, grad_w, None, None, None, None


def causal_lm_ptx_softcap_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    shift_labels: torch.Tensor | None = None,
    num_items_in_batch: int | float | torch.Tensor | None = None,
    softcap: float | None = None,
    unpadded_vocab_size: int | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    return_accuracy: bool = False,
    active_plan: _ActiveLabelPlan | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """L2-pinned, overlapped active-token Hopper PTX FLCE with 0 main-stream syncs and real token accuracy."""
    if shift_labels is None:
        if labels is None:
            raise ValueError("Either labels or shift_labels must be provided.")
        hidden_states, shift_labels = hidden_states[..., :-1, :], labels[..., 1:]
    hl, wl, yl = _unwrap_act(hidden_states), _unwrap_param(lm_head_weight), _unwrap_act(shift_labels)
    assert hl is not None and wl is not None and yl is not None
    denom_t = None
    if num_items_in_batch is not None:
        raw_d = _unwrap_act(num_items_in_batch) if isinstance(num_items_in_batch, torch.Tensor) else None
        denom_t = (
            raw_d.to(device=hl.device, dtype=torch.float32)
            if raw_d is not None
            else torch.tensor(float(num_items_in_batch), device=hl.device, dtype=torch.float32)
        )
    if hl.is_cuda and hl.dtype in _PTX_DTYPES and get_mistral4_ptx_ext() is not None:
        cfg = (
            softcap,
            unpadded_vocab_size,
            int(ignore_index),
            num_items_in_batch is None,
            int(chunk_rows),
            bool(return_accuracy),
        )
        loss, acc = _PTXCublasSoftcapCEFn.apply(hl, wl, yl, cfg, active_plan, denom_t)
    else:
        w_eff = wl[:unpadded_vocab_size] if unpadded_vocab_size else wl
        logits = F.linear(hl.reshape(-1, hl.shape[-1]), w_eff).float()
        if softcap is not None and float(softcap) > 0.0:
            logits = float(softcap) * torch.tanh(logits / float(softcap))
        yf = yl.reshape(-1).to(torch.long)
        loss = F.cross_entropy(
            logits, yf, ignore_index=int(ignore_index), reduction="mean" if num_items_in_batch is None else "sum"
        )
        if denom_t is not None:
            loss = loss / denom_t.to(device=loss.device, dtype=loss.dtype).clamp(min=1.0)
        vm = yf != int(ignore_index)
        acc = ((logits.argmax(-1) == yf) & vm).float().sum() / vm.float().sum().clamp(min=1.0)
    return (loss, acc) if return_accuracy else loss


class _PTXMistral4RouterSoftmaxTopKFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        logits: torch.Tensor,
        bias: torch.Tensor | None,
        cfg: tuple,
        replay_info: tuple[dict, str, bool] | None = None,
    ):
        lc = logits if logits.stride(-1) == 1 else logits.contiguous()
        cached = (
            replay_slot_pop(replay_info[0], replay_info[1]) if (replay_info is not None and replay_info[2]) else None
        )
        if cached is not None:
            idx, w, lse = cached
            w = w.view_as(w)
        else:
            idx, w, lse = get_mistral4_ptx_ext().mistral4_router_softmax_topk_fwd_cuda(lc, bias, *cfg)
            if replay_info is not None and not replay_info[2]:
                replay_slot_store(
                    replay_info[0],
                    replay_info[1],
                    lc.device,
                    idx.nbytes + w.nbytes + lse.nbytes,
                    (idx.detach(), w.detach(), lse.detach()),
                )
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
    replay_info: tuple[dict, str, bool] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Warp-per-token Hopper PTX fused router softmax + bias + top-k + renorm + scale."""
    if (
        logits.is_cuda
        and logits.dtype in _PTX_DTYPES
        and logits.shape[-1] <= 256
        and top_k <= 16
        and get_mistral4_ptx_ext() is not None
    ):
        return _PTXMistral4RouterSoftmaxTopKFn.apply(
            logits,
            bias,
            (int(top_k), bool(norm_topk_prob), float(routed_scaling_factor), float(eps)),
            replay_info,
        )
    pr = F.softmax(logits.float(), dim=-1)
    idx = torch.topk(pr.detach() + (bias.to(pr.dtype) if bias is not None else 0), int(top_k), dim=-1, sorted=True)[1]
    w = pr.gather(-1, idx)
    return idx, (w / (w.sum(dim=-1, keepdim=True) + float(eps)) if norm_topk_prob else w) * float(
        routed_scaling_factor
    )


_sq_norm_cache: dict[tuple[int, int, int, int], tuple[torch.Tensor, int]] = {}


def _record_sq_norm(y: torch.Tensor, sq_f64: torch.Tensor) -> None:
    if y.numel() >= (1 << 20):
        if len(_sq_norm_cache) >= 256:
            _sq_norm_cache.clear()
        di = y.device.index if y.device.index is not None else torch.cuda.current_device()
        _sq_norm_cache[(di, y.untyped_storage()._cdata, y.data_ptr(), y.numel())] = (sq_f64.squeeze(0), y._version)


def ptx_persistent_grad_norm_sq(shards: list[torch.Tensor]) -> torch.Tensor | None:
    """Single-launch LDG128 deterministic squared L2 norm across contiguous CUDA grad shards."""
    if not shards:
        return None
    dev = shards[0].device
    if dev.type != "cuda" or get_mistral4_ptx_ext() is None:
        return None
    if any(t.device != dev or hasattr(t, "_local_tensor") for t in shards):
        return None
    if not _sq_norm_cache:
        return get_mistral4_ptx_ext().persistent_grad_norm_sq_cuda(shards)
    di = dev.index if dev.index is not None else torch.cuda.current_device()
    cached_sq: list[torch.Tensor] = []
    rem: list[torch.Tensor] = []
    for t in shards:
        if t.dtype == torch.float32 and t.is_contiguous() and t.numel() >= (1 << 20):
            hit = _sq_norm_cache.get((di, t.untyped_storage()._cdata, t.data_ptr(), t.numel()))
            if hit is not None and hit[1] == t._version and hit[0].device == dev:
                cached_sq.append(hit[0])
                continue
        rem.append(t)
    if not cached_sq:
        return get_mistral4_ptx_ext().persistent_grad_norm_sq_cuda(shards)
    tot_f64 = torch.stack(cached_sq).sum()
    if rem:
        tot_f64 = tot_f64 + get_mistral4_ptx_ext().persistent_grad_norm_sq_cuda(rem).to(torch.float64)
    return tot_f64.to(torch.float32)


_TUNING = {
    "aw_f32_gm": 8,
    "aw_bf16_gm": 8,
    "aw_cs_st": True,
    "aw_wb_ld": True,
    "aw_ilp2": True,
    "ptx_fwd_cast": False,
    "cast_grid_mul": -4,
    "fused_cast_norm": True,
    "w_bf16_shadow": True,
    "selective_replay": True,
    "replay_weights": True,
    "replay_min_tokens": 0,
}

_dev_total_mem: dict[int, int] = {}
_replay_step_base: dict[int, int] = {}
_replay_live_bytes: dict[int, int] = {}
_REPLAY_RESERVE_MIN = 18 << 30
_REPLAY_RESERVE_FRAC = 0.16
_REPLAY_HI_RESERVE_MIN = 26 << 30
_REPLAY_HI_RESERVE_FRAC = 0.28


class _ReplayLease:
    """Tracks cached replay bytes with true O(1) pure-Python accounting; releases on Pass-2 pop or GC."""

    __slots__ = ("dev_idx", "nbytes", "payload", "_released")

    def __init__(self, dev_idx: int, nbytes: int, payload: Any) -> None:
        self.dev_idx = dev_idx
        self.nbytes = nbytes
        self.payload = payload
        self._released = False
        _replay_live_bytes[dev_idx] = _replay_live_bytes.get(dev_idx, 0) + nbytes

    def release(self) -> Any:
        payload = self.payload
        if not self._released:
            self._released = True
            self.payload = None
            rem = _replay_live_bytes.get(self.dev_idx, 0) - self.nbytes
            _replay_live_bytes[self.dev_idx] = rem if rem > 0 else 0
        return payload

    def __del__(self) -> None:
        if not self._released:
            self._released = True
            self.payload = None
            rem = _replay_live_bytes.get(self.dev_idx, 0) - self.nbytes
            _replay_live_bytes[self.dev_idx] = rem if rem > 0 else 0


def _dev_mem_budget(device: torch.device) -> tuple[int, int, int]:
    """Return ``(dev_idx, total_bytes, estimated_used_bytes)`` calling ``memory_allocated`` at most once per step."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    total = _dev_total_mem.get(idx)
    if total is None:
        total = _dev_total_mem[idx] = int(torch.cuda.get_device_properties(idx).total_memory)
    live = _replay_live_bytes.get(idx, 0)
    if live == 0:
        base = int(torch.cuda.memory_allocated(idx))
        _replay_step_base[idx] = base
    else:
        base = _replay_step_base.get(idx, 0)
    return idx, total, base + live


def replay_enabled_for(n_tokens: int) -> bool:
    """True when selective RecomputeScope replay is active for ``n_tokens`` (skips launch-bound tiny batches)."""
    return bool(_TUNING["selective_replay"]) and int(n_tokens) >= int(_TUNING["replay_min_tokens"])


def _replay_reserve(total: int, high_water: bool) -> int:
    return (
        max(_REPLAY_HI_RESERVE_MIN, int(total * _REPLAY_HI_RESERVE_FRAC))
        if high_water
        else max(_REPLAY_RESERVE_MIN, int(total * _REPLAY_RESERVE_FRAC))
    )


def has_replay_headroom(device: torch.device, need_bytes: int, *, high_water: bool = False) -> bool:
    """True O(1) pure-Python HBM headroom guard (calls ``memory_allocated`` at most once per step)."""
    if not _TUNING["selective_replay"] or device.type != "cuda" or (high_water and not _TUNING["replay_weights"]):
        return False
    _, total, used = _dev_mem_budget(device)
    return (total - used) >= (need_bytes + _replay_reserve(total, high_water))


def replay_slot_store(
    slot: dict, key: str, device: torch.device, nbytes: int, payload: Any, *, high_water: bool = False
) -> bool:
    """Store ``payload`` in ``slot[key]`` under a leak-proof ``_ReplayLease`` if O(1) HBM budget permits."""
    if not _TUNING["selective_replay"] or device.type != "cuda" or (high_water and not _TUNING["replay_weights"]):
        return False
    idx, total, used = _dev_mem_budget(device)
    if (total - used) < (nbytes + _replay_reserve(total, high_water)):
        return False
    old = slot.get(key)
    if isinstance(old, _ReplayLease):
        old.release()
    slot[key] = _ReplayLease(idx, int(nbytes), payload)
    return True


def replay_slot_pop(slot: dict, key: str) -> Any:
    """Pop & release ``slot[key]`` on Pass 2, returning payload (or ``None`` if absent)."""
    entry = slot.pop(key, None)
    if isinstance(entry, _ReplayLease):
        return entry.release()
    return entry


class _ReplayLinearFn(torch.autograd.Function):
    """Autograd edge for a replayable ``nn.Linear`` (identical saved tensors across Pass 1 & Pass 2)."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        cached_out: torch.Tensor | None = None,
        out_shape: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        if cached_out is not None:
            ctx.meta = (bias is not None, bias.dtype if bias is not None else None, cached_out.dtype)
            return cached_out.expand_as(cached_out)
        orig_shape = x.shape
        x2 = x.view(-1, orig_shape[-1]) if x.is_contiguous() else x.reshape(-1, orig_shape[-1]).contiguous()
        ac = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else None
        cdt = ac if (ac is not None and x2.dtype in (torch.bfloat16, torch.float32)) else x2.dtype
        x2c = x2 if x2.dtype == cdt else x2.to(cdt)
        wc = weight if weight.dtype == cdt else weight.to(cdt)
        out = torch.mm(x2c, wc.t())
        if bias is not None:
            out = out + (bias if bias.dtype == cdt else bias.to(cdt))
        ctx.meta = (bias is not None, bias.dtype if bias is not None else None, cdt)
        return out.view(*out_shape) if out_shape is not None else out.view(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        has_bias, bdt, cdt = ctx.meta
        orig_shape = x.shape
        go2 = (
            grad_out.contiguous().view(-1, weight.shape[0])
            if not grad_out.is_contiguous()
            else grad_out.view(-1, weight.shape[0])
        )
        if go2.dtype != cdt:
            go2 = go2.to(cdt)
        x2 = x.reshape(-1, orig_shape[-1])
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        x2c = x2 if x2.dtype == cdt else x2.to(cdt)
        wc = weight if weight.dtype == cdt else weight.to(cdt)
        dx = None
        if ctx.needs_input_grad[0]:
            dx2 = torch.mm(go2, wc)
            dx = (dx2 if dx2.dtype == x.dtype else dx2.to(x.dtype)).view(orig_shape)
        dw = None
        if ctx.needs_input_grad[1]:
            if weight.dtype == torch.float32 and cdt == torch.bfloat16:
                dw = torch.mm(go2.t(), x2c, out_dtype=torch.float32)
            else:
                dw = torch.mm(go2.t(), x2c)
                if dw.dtype != weight.dtype:
                    dw = dw.to(weight.dtype)
        db = go2.sum(0).to(bdt) if (has_bias and ctx.needs_input_grad[2]) else None
        return dx, dw, db, None, None


def can_replay_linear(mod: Any) -> bool:
    return (
        type(mod) is torch.nn.Linear
        and not (mod._forward_hooks or mod._forward_pre_hooks)
        and not hasattr(mod.weight, "_local_tensor")
    )


def make_replay_dummy(x: torch.Tensor, out_shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """2-byte zero-stride placeholder output when the sole downstream consumer also replays."""
    return torch.empty((1,), device=x.device, dtype=dtype).expand(*out_shape)


def replay_linear_apply(
    mod: torch.nn.Linear,
    x: torch.Tensor,
    cached_out: torch.Tensor | None = None,
    out_shape: tuple[int, ...] | None = None,
) -> torch.Tensor:
    return _ReplayLinearFn.apply(x, mod.weight, mod.bias, cached_out, out_shape)


def replay_linear_weights_apply(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cached_out: torch.Tensor | None = None,
    out_shape: tuple[int, ...] | None = None,
) -> torch.Tensor:
    return _ReplayLinearFn.apply(x, weight, bias, cached_out, out_shape)


class _ReplayAddFn(torch.autograd.Function):
    """Autograd add skipping Pass-2 recompute output (0 saved tensors, exact AddBackward0)."""

    @staticmethod
    def forward(ctx: Any, a: torch.Tensor, b: torch.Tensor, skip_out: bool = False) -> torch.Tensor:
        return make_replay_dummy(a, a.shape, a.dtype) if skip_out else (a + b)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        return grad_out, grad_out, None


def replay_add_apply(a: torch.Tensor, b: torch.Tensor, skip_out: bool = False) -> torch.Tensor:
    if a.shape == b.shape and a.dtype == b.dtype:
        return _ReplayAddFn.apply(a, b, bool(skip_out))
    return a + b


_w_bf16_cache: dict[tuple[int, int, int, int], tuple[int, torch.Tensor]] = {}


def _w_bf16_key(x: torch.Tensor) -> tuple[int, int, int, int]:
    di = x.device.index if x.device.index is not None else torch.cuda.current_device()
    return (di, x.untyped_storage()._cdata, x.data_ptr(), x.numel())


def ptx_fused_adamw_step(
    params,
    grads,
    exp_avgs,
    exp_avg_sqs,
    clip_coef,
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    step: int,
) -> bool:
    """Streaming LDG128/STG128 Hopper PTX FP32/BF16 AdamW step with in-register clip & fused w_bf16 shadow output."""
    ext = get_mistral4_ptx_ext()
    if ext is None or not params:
        return False
    is_f32 = params[0].dtype == torch.float32
    gm = int(_TUNING["aw_f32_gm"] if is_f32 else _TUNING["aw_bf16_gm"])
    flags = (1 if _TUNING["aw_cs_st"] else 0) | (2 if _TUNING["aw_wb_ld"] else 0) | (4 if _TUNING["aw_ilp2"] else 0)
    bf16_outs: list[torch.Tensor] = []
    if is_f32 and _TUNING["w_bf16_shadow"] and _w_bf16_cache:
        empty_b = torch.empty(0, device=params[0].device, dtype=torch.bfloat16)
        for p in params:
            hit = _w_bf16_cache.get(_w_bf16_key(p)) if p.numel() >= (1 << 20) else None
            bf16_outs.append(hit[1] if (hit is not None and hit[1].numel() == p.numel()) else empty_b)
    ext.fused_adamw_step_cuda(
        params,
        grads,
        exp_avgs,
        exp_avg_sqs,
        bf16_outs,
        clip_coef,
        float(lr),
        float(beta1),
        float(beta2),
        float(eps),
        float(weight_decay),
        int(step),
        gm,
        flags,
    )
    if bf16_outs:
        for p, bo in zip(params, bf16_outs, strict=True):
            if bo.numel() == p.numel():
                _w_bf16_cache[_w_bf16_key(p)] = (p._version, bo)
    _sq_norm_cache.clear()
    return True


class _PTXCastF32ToBF16Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, cached_out: torch.Tensor | None = None) -> torch.Tensor:
        if cached_out is not None:
            return cached_out.view_as(cached_out)
        if _TUNING["ptx_fwd_cast"]:
            return get_mistral4_ptx_ext().cast_dtype_cuda(x, True, int(_TUNING["cast_grid_mul"]))
        return x.to(torch.bfloat16)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        ext = get_mistral4_ptx_ext()
        if _TUNING["fused_cast_norm"] and grad_out.numel() >= (1 << 20):
            y, sq = ext.cast_bf16_f32_with_norm_cuda(grad_out, int(_TUNING["cast_grid_mul"]))
            _record_sq_norm(y, sq)
            return y, None
        return ext.cast_dtype_cuda(grad_out, False, int(_TUNING["cast_grid_mul"])), None


def ptx_cast_bf16_to_fp32(x: torch.Tensor) -> torch.Tensor:
    """Streaming LDG128/STG128 BF16->FP32 grad cast with optional fused deterministic squared-norm."""
    if x.is_cuda and x.dtype == torch.bfloat16 and get_mistral4_ptx_ext() is not None:
        ext = get_mistral4_ptx_ext()
        if _TUNING["fused_cast_norm"] and x.numel() >= (1 << 20):
            y, sq = ext.cast_bf16_f32_with_norm_cuda(x, int(_TUNING["cast_grid_mul"]))
            _record_sq_norm(y, sq)
            return y
        return ext.cast_dtype_cuda(x, False, int(_TUNING["cast_grid_mul"]))
    return x.float()


def ptx_cast_fp32_to_bf16(
    x: torch.Tensor, target_dtype: torch.dtype, *, cached_out: torch.Tensor | None = None
) -> torch.Tensor:
    """Streaming LDG128/STG128 FP32<->BF16 weight cast with fused AdamW BF16 shadow cache."""
    if x.dtype == target_dtype:
        return x
    if (
        x.is_cuda
        and x.dtype == torch.float32
        and target_dtype == torch.bfloat16
        and not hasattr(x, "_local_tensor")
        and get_mistral4_ptx_ext() is not None
    ):
        if cached_out is None and _TUNING["w_bf16_shadow"] and x.is_contiguous() and x.numel() >= (1 << 20):
            key = _w_bf16_key(x)
            hit = _w_bf16_cache.get(key)
            if hit is not None and hit[0] == x._version and hit[1].shape == x.shape:
                return _PTXCastF32ToBF16Fn.apply(x, hit[1])
            di = key[0]
            total = _dev_total_mem.get(di)
            if total is None:
                total = _dev_total_mem[di] = int(torch.cuda.get_device_properties(di).total_memory)
            if (torch.cuda.memory_allocated(di) + x.numel() * 2 + (16 << 30)) < total:
                y = x.detach().to(torch.bfloat16)
                _w_bf16_cache[key] = (x._version, y)
                weakref.finalize(x, _w_bf16_cache.pop, key, None)
                return _PTXCastF32ToBF16Fn.apply(x, y)
        return _PTXCastF32ToBF16Fn.apply(x, cached_out)
    return x.to(target_dtype)


class _PTXSlicePadLastDimFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, out_dim: int, replay_info: tuple[dict, str, bool] | None = None
    ) -> torch.Tensor:
        ctx.in_dim, ctx.shape = x.shape[-1], x.shape
        cached = (
            replay_slot_pop(replay_info[0], replay_info[1]) if (replay_info is not None and replay_info[2]) else None
        )
        if cached is not None and cached.shape[:-1] == ctx.shape[:-1] and cached.shape[-1] == out_dim:
            return cached.view_as(cached)
        x2 = x.reshape(-1, ctx.in_dim) if x.is_contiguous() else x.contiguous().view(-1, ctx.in_dim)
        y = get_mistral4_ptx_ext().slice_pad_last_dim_cuda(x2, int(out_dim)).view(*ctx.shape[:-1], int(out_dim))
        if replay_info is not None and not replay_info[2]:
            replay_slot_store(replay_info[0], replay_info[1], x.device, y.nbytes, y.detach())
        return y

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        g2 = (
            grad_out.reshape(-1, grad_out.shape[-1])
            if grad_out.is_contiguous()
            else grad_out.contiguous().view(-1, grad_out.shape[-1])
        )
        return get_mistral4_ptx_ext().slice_pad_last_dim_cuda(g2, int(ctx.in_dim)).view(*ctx.shape), None, None


def ptx_slice_pad_last_dim(
    x: torch.Tensor, out_dim: int, *, replay_info: tuple[dict, str, bool] | None = None
) -> torch.Tensor:
    """Single-launch 128-bit streaming compact/zero-pad along the last dim (MLA V-pad/unpad)."""
    if x.shape[-1] == out_dim:
        return x
    if x.is_cuda and x.dtype in _PTX_DTYPES and get_mistral4_ptx_ext() is not None:
        return _PTXSlicePadLastDimFn.apply(x, int(out_dim), replay_info)
    return x[..., :out_dim].contiguous() if out_dim < x.shape[-1] else F.pad(x, (0, out_dim - x.shape[-1]))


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
        replay_info: tuple[dict, str, bool] | None = None,
    ):
        nope, rot, vd, vpad, inter, deinter, obshd, upos, beta, ope = cfg
        cached = (
            replay_slot_pop(replay_info[0], replay_info[1]) if (replay_info is not None and replay_info[2]) else None
        )
        if cached is not None:
            qo, ko, vo, c3, s3 = cached
            ctx.save_for_backward(c3, s3, pos if pos is not None else torch.empty(0, device=q.device))
            ctx.meta = (pos is not None, nope, rot, vd, inter, deinter, upos, beta, ope)
            return (
                (qo.transpose(1, 2), ko.transpose(1, 2), vo.transpose(1, 2))
                if obshd
                else (qo.view_as(qo), ko.view_as(ko), vo.view_as(vo))
            )
        S = q.shape[1]
        if cos.ndim == 2:
            cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
        elif cos.ndim == 4:
            d = 1 if cos.shape[1] == 1 else 2
            cos, sin = cos.squeeze(d), sin.squeeze(d)
        c3 = (
            cos
            if (cos.shape[1] == S and cos.dtype == q.dtype and cos.is_contiguous())
            else cos[:, :S, :].contiguous().to(q.dtype)
        )
        s3 = (
            sin
            if (sin.shape[1] == S and sin.dtype == q.dtype and sin.is_contiguous())
            else sin[:, :S, :].contiguous().to(q.dtype)
        )
        qo, ko, vo = get_mistral4_ptx_ext().mistral4_mla_prep_qkv_fwd_cuda(
            q, kv, kr, c3, s3, pos, nope, rot, vd, vpad, inter, deinter, obshd, upos, beta, ope
        )
        if replay_info is not None and not replay_info[2]:
            replay_slot_store(
                replay_info[0],
                replay_info[1],
                q.device,
                qo.nbytes + ko.nbytes + vo.nbytes,
                (qo.detach(), ko.detach(), vo.detach(), c3.detach(), s3.detach()),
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
        return dqb, dkvb, dkr, None, None, None, None, None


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
    replay_info: tuple[dict, str, bool] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Token-per-CTA Hopper PTX MLA Q/K/V prep (BSHD/BHSD + Interleaved YARN RoPE + Llama-4 log-scale Q)."""
    upos = (position_ids is not None) and (beta != 0.0) and (orig_max_pe > 0.0)
    vp = int(v_pad_dim) if (v_pad_dim is not None and int(v_pad_dim) > int(v_dim)) else int(v_dim)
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
    return _PTXMistral4MLAPrepQKVFn.apply(q_bshd, kv_bshd, k_rot_shared, cos, sin, position_ids, cfg, replay_info)
