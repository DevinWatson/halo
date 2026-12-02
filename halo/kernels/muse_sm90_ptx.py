"""Hopper sm_90a raw CUDA C++ kernels for Meta Muse Glimmer: RMSNorm, fused post-norm+residual+pre-norm, QK-norm+RoPE,
gated attention multiply, packed SwiGLU (+bwd recompute), and L2-pinned zero-sync softcap FLCE."""

from __future__ import annotations

import hashlib
import threading
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

LABEL_IGNORE_INDEX = -100
# Roofline-optimal tile for Muse V=202,048, D=6,656 (W=2.69 GB): 1024 rows = 414 MB buffer, 10x less W HBM3 reload.
DEFAULT_CE_CHUNK_ROWS = 1024
MAX_CE_BUFFER_BYTES = 512 * 1024 * 1024
_L2_PERSIST_MAX_BYTES = 40 * 1024 * 1024
_CUDA_DTYPES = (torch.bfloat16, torch.float32)

_ext_lock = threading.Lock()
_ext_module: Any = None
_zero_scalars: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

_MUSE_CPP_SRC = r"""
#include <torch/extension.h>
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
std::vector<torch::Tensor> muse_packed_swiglu_bwd_cuda(torch::Tensor dout, torch::Tensor gu, bool write_h);
void muse_softcap_ce_inplace_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor loss_out, torch::Tensor valid_out, torch::Tensor correct_out, int64_t ignore_index, double logit_scale, double softcap, bool has_softcap, bool write_grad);
void muse_set_l2_persist_cuda(torch::Tensor buf);
void muse_reset_l2_persist_cuda(int64_t device_index);
"""

_MUSE_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <mutex>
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
        for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(v2[i]); out[2 * i] = f.x; out[2 * i + 1] = f.y; }
    }
    __device__ __forceinline__ static void store128(__nv_bfloat16* p, const float in[8]) {
        uint4 raw; __nv_bfloat162* v2 = reinterpret_cast<__nv_bfloat162*>(&raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) v2[i] = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
        *reinterpret_cast<uint4*>(p) = raw;
    }
};
template <> struct VecTraits<float> {
    static constexpr int VEC = 4;
    __device__ __forceinline__ static float to_f32(float v) { return v; }
    __device__ __forceinline__ static float from_f32(float v) { return v; }
    __device__ __forceinline__ static void load128(const float* p, float out[4]) { const float4 r = *reinterpret_cast<const float4*>(p); out[0] = r.x; out[1] = r.y; out[2] = r.z; out[3] = r.w; }
    __device__ __forceinline__ static void store128(float* p, const float in[4]) { *reinterpret_cast<float4*>(p) = make_float4(in[0], in[1], in[2], in[3]); }
};
template <typename T> inline T* typed_ptr(torch::Tensor& t);
template <> inline float* typed_ptr<float>(torch::Tensor& t) { return t.data_ptr<float>(); }
template <> inline __nv_bfloat16* typed_ptr<__nv_bfloat16>(torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }
template <typename T> inline const T* typed_cptr(const torch::Tensor& t);
template <> inline const float* typed_cptr<float>(const torch::Tensor& t) { return t.data_ptr<float>(); }
template <> inline const __nv_bfloat16* typed_cptr<__nv_bfloat16>(const torch::Tensor& t) { return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }
inline bool is_aligned_16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }
inline int clamp_grid(int64_t n, int64_t cap) { int64_t g = n < cap ? n : cap; return g > 1 ? static_cast<int>(g) : 1; }
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
template <int NUM_WARPS>
__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    v = warp_reduce_sum(v); const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) { float w = warp_reduce_sum((lane < NUM_WARPS) ? smem[lane] : 0.0f); if (lane == 0) smem[NUM_WARPS] = w; }
    __syncthreads();
    const float res = smem[NUM_WARPS];
    __syncthreads();
    return res;
}
__device__ __forceinline__ unsigned int ptx_retire_cta(unsigned int* ptr) {
    unsigned int old; asm volatile("atom.global.gpu.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(ptr) : "memory"); return old;
}
struct DwWorkspace { float* partials = nullptr; unsigned int* retire = nullptr; size_t cap_floats = 0; };
static DwWorkspace g_ws[16];
static std::mutex g_ws_mu;
inline DwWorkspace& ensure_dw_workspace(int dev, size_t need) {
    std::lock_guard<std::mutex> lk(g_ws_mu); DwWorkspace& ws = g_ws[dev & 15];
    if (!ws.retire) { TORCH_CHECK(cudaMalloc(&ws.retire, sizeof(unsigned int)) == cudaSuccess && cudaMemset(ws.retire, 0, sizeof(unsigned int)) == cudaSuccess, "retire alloc failed"); }
    if (ws.cap_floats < need) {
        if (ws.partials) cudaFree(ws.partials);
        size_t alloc = need < (264u * 16384u) ? (264u * 16384u) : need;
        TORCH_CHECK(cudaMalloc(&ws.partials, alloc * sizeof(float)) == cudaSuccess, "partials alloc failed");
        ws.cap_floats = alloc;
    }
    return ws;
}

template <typename T, int BLOCK_THREADS>
__device__ __forceinline__ void reduce_part_to_dw(const float* __restrict__ part, T* __restrict__ dw, int64_t D) {
    for (int64_t d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        float acc = 0.0f;
        for (int g = 0; g < gridDim.x; ++g) acc += __ldcg(part + static_cast<int64_t>(g) * D + d);
        dw[d] = VecTraits<T>::from_f32(acc);
    }
}

template <typename T, int BLOCK_THREADS>
__device__ __forceinline__ void last_cta_reduce_dw(const float* __restrict__ part, T* __restrict__ dw, unsigned int* __restrict__ retire, int64_t D, bool do_reduce) {
    __shared__ bool is_last;
    if (!do_reduce) return;
    __syncthreads(); __threadfence();
    if (threadIdx.x == 0) is_last = (ptx_retire_cta(retire) == static_cast<unsigned int>(gridDim.x - 1));
    __syncthreads();
    if (!is_last) return;
    reduce_part_to_dw<T, BLOCK_THREADS>(part, dw, D);
    __syncthreads();
    if (threadIdx.x == 0) *retire = 0u;
}

// 1. RMSNorm (weightless, standard offset=0, centered offset=1)
template <typename T, bool HAS_W, int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, BLOCK_THREADS <= 256 ? 2 : 1)
void muse_rmsnorm_fwd_kernel(const T* __restrict__ X, const T* __restrict__ W, T* __restrict__ Y, float* __restrict__ Rstd, int64_t M, int64_t D, float eps, float offset, bool vec128) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32, VEC = VecTraits<T>::VEC;
    __shared__ float smem[NUM_WARPS + 1];
    const int tid = threadIdx.x;
    const float inv_D = 1.0f / static_cast<float>(D);
    const int64_t D_vec = vec128 ? (D / VEC) : 0;
    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const T* xr = X + row * D; T* yr = Y + row * D;
        float sq = 0.0f;
        for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
            float xv[VEC]; VecTraits<T>::load128(xr + v * VEC, xv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) sq = fmaf(xv[i], xv[i], sq);
        }
        for (int64_t d = D_vec * VEC + tid; d < D; d += BLOCK_THREADS) { float xv = VecTraits<T>::to_f32(xr[d]); sq = fmaf(xv, xv, sq); }
        const float rstd = rsqrtf(block_reduce_sum<NUM_WARPS>(sq, smem) * inv_D + eps);
        if (tid == 0) Rstd[row] = rstd;
        for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
            float xv[VEC], yv[VEC]; VecTraits<T>::load128(xr + v * VEC, xv);
            if constexpr (HAS_W) {
                float wv[VEC]; VecTraits<T>::load128(W + v * VEC, wv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) yv[i] = (xv[i] * rstd) * (wv[i] + offset);
            } else {
                #pragma unroll
                for (int i = 0; i < VEC; ++i) yv[i] = xv[i] * rstd;
            }
            VecTraits<T>::store128(yr + v * VEC, yv);
        }
        for (int64_t d = D_vec * VEC + tid; d < D; d += BLOCK_THREADS) {
            float val = VecTraits<T>::to_f32(xr[d]) * rstd;
            if constexpr (HAS_W) val *= (VecTraits<T>::to_f32(W[d]) + offset);
            yr[d] = VecTraits<T>::from_f32(val);
        }
    }
}

template <typename T, bool HAS_W, int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, BLOCK_THREADS <= 256 ? 2 : 1)
void muse_rmsnorm_bwd_kernel(const T* __restrict__ dY, const T* __restrict__ X, const T* __restrict__ W, const float* __restrict__ Rstd, T* __restrict__ dX, T* __restrict__ dW, float* __restrict__ Part, unsigned int* __restrict__ Retire, int64_t M, int64_t D, float offset, bool need_dw, bool vec128) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32, VEC = VecTraits<T>::VEC;
    __shared__ float smem[NUM_WARPS + 1];
    const int tid = threadIdx.x;
    const float inv_D = 1.0f / static_cast<float>(D);
    const int64_t D_vec = vec128 ? (D / VEC) : 0;
    float* p_dw = (HAS_W && need_dw) ? (Part + static_cast<int64_t>(blockIdx.x) * D) : nullptr;
    if constexpr (HAS_W) { if (need_dw) { for (int64_t d = tid; d < D; d += BLOCK_THREADS) p_dw[d] = 0.0f; __syncthreads(); } }
    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const T* dyr = dY + row * D; const T* xr = X + row * D; T* dxr = dX + row * D;
        const float rstd = Rstd[row];
        float dot = 0.0f;
        for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
            float dyv[VEC], xv[VEC]; VecTraits<T>::load128(dyr + v * VEC, dyv); VecTraits<T>::load128(xr + v * VEC, xv);
            if constexpr (HAS_W) {
                float wv[VEC]; VecTraits<T>::load128(W + v * VEC, wv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) dot = fmaf(dyv[i] * (wv[i] + offset), xv[i] * rstd, dot);
            } else {
                #pragma unroll
                for (int i = 0; i < VEC; ++i) dot = fmaf(dyv[i], xv[i] * rstd, dot);
            }
        }
        for (int64_t d = D_vec * VEC + tid; d < D; d += BLOCK_THREADS) {
            float g = VecTraits<T>::to_f32(dyr[d]);
            if constexpr (HAS_W) g *= (VecTraits<T>::to_f32(W[d]) + offset);
            dot = fmaf(g, VecTraits<T>::to_f32(xr[d]) * rstd, dot);
        }
        const float c1 = block_reduce_sum<NUM_WARPS>(dot, smem) * inv_D;
        for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
            const int64_t base = v * VEC;
            float dyv[VEC], xv[VEC], dxv[VEC]; VecTraits<T>::load128(dyr + base, dyv); VecTraits<T>::load128(xr + base, xv);
            if constexpr (HAS_W) {
                float wv[VEC]; VecTraits<T>::load128(W + base, wv);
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
            VecTraits<T>::store128(dxr + base, dxv);
        }
        for (int64_t d = D_vec * VEC + tid; d < D; d += BLOCK_THREADS) {
            const float dyv = VecTraits<T>::to_f32(dyr[d]), xh = VecTraits<T>::to_f32(xr[d]) * rstd;
            float g = dyv;
            if constexpr (HAS_W) { g *= (VecTraits<T>::to_f32(W[d]) + offset); if (need_dw) p_dw[d] += dyv * xh; }
            dxr[d] = VecTraits<T>::from_f32(rstd * fmaf(-xh, c1, g));
        }
    }
    if constexpr (HAS_W) last_cta_reduce_dw<T, BLOCK_THREADS>(Part, dW, Retire, D, need_dw);
}

// 2. Fused Post-Norm + Residual (+ Optional Next Pre-Norm)
template <typename T, bool HAS_PRE, int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, BLOCK_THREADS <= 256 ? 2 : 1)
void muse_post_pre_fwd_kernel(const T* __restrict__ Sub, const T* __restrict__ Res, const T* __restrict__ Wp, const T* __restrict__ Wq, T* __restrict__ Hn, T* __restrict__ Yp, float* __restrict__ Rp, float* __restrict__ Rq, int64_t M, int64_t D, float ep, float eq, float offset, bool vec128) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32, VEC = VecTraits<T>::VEC;
    __shared__ float smem[NUM_WARPS + 1];
    const int tid = threadIdx.x;
    const float inv_D = 1.0f / static_cast<float>(D);
    const int64_t D_vec = vec128 ? (D / VEC) : 0;
    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const T* sr = Sub + row * D; const T* rr = Res + row * D; T* hr = Hn + row * D; T* yr = HAS_PRE ? (Yp + row * D) : nullptr;
        float sq_p = 0.0f;
        for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
            float sv[VEC]; VecTraits<T>::load128(sr + v * VEC, sv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) sq_p = fmaf(sv[i], sv[i], sq_p);
        }
        for (int64_t d = D_vec * VEC + tid; d < D; d += BLOCK_THREADS) { float sv = VecTraits<T>::to_f32(sr[d]); sq_p = fmaf(sv, sv, sq_p); }
        const float rp = rsqrtf(block_reduce_sum<NUM_WARPS>(sq_p, smem) * inv_D + ep);
        if (tid == 0) Rp[row] = rp;
        float sq_q = 0.0f;
        for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
            const int64_t b = v * VEC;
            float sv[VEC], rv[VEC], wpv[VEC], hv[VEC];
            VecTraits<T>::load128(sr + b, sv); VecTraits<T>::load128(rr + b, rv); VecTraits<T>::load128(Wp + b, wpv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                const float pn = VecTraits<T>::to_f32(VecTraits<T>::from_f32((sv[i] * rp) * (wpv[i] + offset)));
                const float h_r = VecTraits<T>::to_f32(VecTraits<T>::from_f32(rv[i] + pn));
                hv[i] = h_r;
                if constexpr (HAS_PRE) sq_q = fmaf(h_r, h_r, sq_q);
            }
            VecTraits<T>::store128(hr + b, hv);
        }
        for (int64_t d = D_vec * VEC + tid; d < D; d += BLOCK_THREADS) {
            const float pn = VecTraits<T>::to_f32(VecTraits<T>::from_f32((VecTraits<T>::to_f32(sr[d]) * rp) * (VecTraits<T>::to_f32(Wp[d]) + offset)));
            const float h_r = VecTraits<T>::to_f32(VecTraits<T>::from_f32(VecTraits<T>::to_f32(rr[d]) + pn));
            hr[d] = VecTraits<T>::from_f32(h_r);
            if constexpr (HAS_PRE) sq_q = fmaf(h_r, h_r, sq_q);
        }
        if constexpr (HAS_PRE) {
            const float rq = rsqrtf(block_reduce_sum<NUM_WARPS>(sq_q, smem) * inv_D + eq);
            if (tid == 0) Rq[row] = rq;
            for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
                const int64_t b = v * VEC;
                float hv[VEC], wqv[VEC], yv[VEC]; VecTraits<T>::load128(hr + b, hv); VecTraits<T>::load128(Wq + b, wqv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) yv[i] = (hv[i] * rq) * (wqv[i] + offset);
                VecTraits<T>::store128(yr + b, yv);
            }
            for (int64_t d = D_vec * VEC + tid; d < D; d += BLOCK_THREADS)
                yr[d] = VecTraits<T>::from_f32((VecTraits<T>::to_f32(hr[d]) * rq) * (VecTraits<T>::to_f32(Wq[d]) + offset));
        }
    }
}

template <typename T, bool HAS_PRE, int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, BLOCK_THREADS <= 256 ? 2 : 1)
void muse_post_pre_bwd_kernel(const T* __restrict__ dHn, const T* __restrict__ dYp, const T* __restrict__ Sub, const T* __restrict__ Hn, const T* __restrict__ Wp, const T* __restrict__ Wq, const float* __restrict__ Rp, const float* __restrict__ Rq, T* __restrict__ dRes, T* __restrict__ dSub, T* __restrict__ dWp, T* __restrict__ dWq, float* __restrict__ Part, unsigned int* __restrict__ Retire, int64_t M, int64_t D, float offset, bool need_wp, bool need_wq, bool vec128) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32, VEC = VecTraits<T>::VEC;
    __shared__ float smem[NUM_WARPS + 1];
    const int tid = threadIdx.x;
    const float inv_D = 1.0f / static_cast<float>(D);
    const int64_t D_vec = vec128 ? (D / VEC) : 0;
    const int64_t grid_stride = static_cast<int64_t>(gridDim.x) * D;
    float* p_wp = need_wp ? (Part + static_cast<int64_t>(blockIdx.x) * D) : nullptr;
    float* p_wq = (HAS_PRE && need_wq) ? (Part + grid_stride + static_cast<int64_t>(blockIdx.x) * D) : nullptr;
    if (need_wp) for (int64_t d = tid; d < D; d += BLOCK_THREADS) p_wp[d] = 0.0f;
    if constexpr (HAS_PRE) { if (need_wq) for (int64_t d = tid; d < D; d += BLOCK_THREADS) p_wq[d] = 0.0f; }
    if (need_wp || (HAS_PRE && need_wq)) __syncthreads();

    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const T* dhr = dHn + row * D; const T* dyr = HAS_PRE ? (dYp + row * D) : nullptr;
        const T* sr = Sub + row * D; const T* hr = Hn + row * D; T* drr = dRes + row * D; T* dsr = dSub + row * D;
        const float rp = Rp[row], rq = HAS_PRE ? Rq[row] : 0.0f;
        float c_pre = 0.0f;
        if constexpr (HAS_PRE) {
            float dot_q = 0.0f;
            for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
                const int64_t b = v * VEC; float dyv[VEC], hv[VEC], wqv[VEC];
                VecTraits<T>::load128(dyr + b, dyv); VecTraits<T>::load128(hr + b, hv); VecTraits<T>::load128(Wq + b, wqv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) dot_q = fmaf(dyv[i] * (wqv[i] + offset), hv[i] * rq, dot_q);
            }
            for (int64_t d = D_vec * VEC + tid; d < D; d += BLOCK_THREADS)
                dot_q = fmaf(VecTraits<T>::to_f32(dyr[d]) * (VecTraits<T>::to_f32(Wq[d]) + offset), VecTraits<T>::to_f32(hr[d]) * rq, dot_q);
            c_pre = block_reduce_sum<NUM_WARPS>(dot_q, smem) * inv_D;
        }
        float dot_p = 0.0f;
        for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
            const int64_t b = v * VEC; float dhv[VEC], sv[VEC], wpv[VEC], drv[VEC];
            VecTraits<T>::load128(dhr + b, dhv); VecTraits<T>::load128(sr + b, sv); VecTraits<T>::load128(Wp + b, wpv);
            if constexpr (HAS_PRE) {
                float dyv[VEC], hv[VEC], wqv[VEC];
                VecTraits<T>::load128(dyr + b, dyv); VecTraits<T>::load128(hr + b, hv); VecTraits<T>::load128(Wq + b, wqv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    const float hh = hv[i] * rq, dr = dhv[i] + rq * fmaf(-hh, c_pre, dyv[i] * (wqv[i] + offset));
                    drv[i] = dr; dot_p = fmaf(dr * (wpv[i] + offset), sv[i] * rp, dot_p);
                    if (need_wq) p_wq[b + i] += dyv[i] * hh;
                }
            } else {
                #pragma unroll
                for (int i = 0; i < VEC; ++i) { drv[i] = dhv[i]; dot_p = fmaf(dhv[i] * (wpv[i] + offset), sv[i] * rp, dot_p); }
            }
            VecTraits<T>::store128(drr + b, drv);
        }
        for (int64_t d = D_vec * VEC + tid; d < D; d += BLOCK_THREADS) {
            float dr = VecTraits<T>::to_f32(dhr[d]);
            if constexpr (HAS_PRE) {
                const float dyv = VecTraits<T>::to_f32(dyr[d]), hh = VecTraits<T>::to_f32(hr[d]) * rq;
                dr += rq * fmaf(-hh, c_pre, dyv * (VecTraits<T>::to_f32(Wq[d]) + offset));
                if (need_wq) p_wq[d] += dyv * hh;
            }
            drr[d] = VecTraits<T>::from_f32(dr);
            dot_p = fmaf(dr * (VecTraits<T>::to_f32(Wp[d]) + offset), VecTraits<T>::to_f32(sr[d]) * rp, dot_p);
        }
        const float c_post = block_reduce_sum<NUM_WARPS>(dot_p, smem) * inv_D;
        for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
            const int64_t b = v * VEC; float drv[VEC], sv[VEC], wpv[VEC], dsv[VEC];
            VecTraits<T>::load128(drr + b, drv); VecTraits<T>::load128(sr + b, sv); VecTraits<T>::load128(Wp + b, wpv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                const float sh = sv[i] * rp;
                dsv[i] = rp * fmaf(-sh, c_post, drv[i] * (wpv[i] + offset));
                if (need_wp) p_wp[b + i] += drv[i] * sh;
            }
            VecTraits<T>::store128(dsr + b, dsv);
        }
        for (int64_t d = D_vec * VEC + tid; d < D; d += BLOCK_THREADS) {
            const float dr = VecTraits<T>::to_f32(drr[d]), sh = VecTraits<T>::to_f32(sr[d]) * rp;
            dsr[d] = VecTraits<T>::from_f32(rp * fmaf(-sh, c_post, dr * (VecTraits<T>::to_f32(Wp[d]) + offset)));
            if (need_wp) p_wp[d] += dr * sh;
        }
    }
    if (need_wp || (HAS_PRE && need_wq)) {
        __shared__ bool is_last;
        __syncthreads(); __threadfence();
        if (tid == 0) is_last = (ptx_retire_cta(Retire) == static_cast<unsigned int>(gridDim.x - 1));
        __syncthreads();
        if (is_last) {
            if (need_wp) reduce_part_to_dw<T, BLOCK_THREADS>(Part, dWp, D);
            if constexpr (HAS_PRE) { if (need_wq) reduce_part_to_dw<T, BLOCK_THREADS>(Part + grid_stride, dWq, D); }
            __syncthreads();
            if (tid == 0) *Retire = 0u;
        }
    }
}

// 3. Fused QK-Norm (Weightless + Q Scale) + Optional RoPE -> Coalesced BSHD
template <typename T, bool HAS_ROPE>
__global__ __launch_bounds__(128, 2)
void muse_qknorm_rope_fwd_kernel(const T* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ Cos, const T* __restrict__ Sin, T* __restrict__ Qo, T* __restrict__ Ko, float* __restrict__ Rq, float* __restrict__ Rk, int64_t B, int64_t S, int64_t Hq, int64_t Hkv, int64_t D, int64_t qsb, int64_t qss, int64_t qsh, int64_t ksb, int64_t kss, int64_t ksh, int64_t csb, int64_t css, float eps, float qk_scale) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t tq = B * S * Hq, tall = tq + B * S * Hkv, wg = static_cast<int64_t>(gridDim.x) * 4, half_D = D >> 1;
    const float inv_D = 1.0f / static_cast<float>(D);
    for (int64_t wid = static_cast<int64_t>(blockIdx.x) * 4 + warp; wid < tall; wid += wg) {
        const bool is_q = wid < tq; const int64_t lid = is_q ? wid : (wid - tq), Hc = is_q ? Hq : Hkv;
        const int64_t h = lid % Hc, bs = lid / Hc, s = bs % S, b = bs / S;
        const T* src = is_q ? (Q + b * qsb + s * qss + h * qsh) : (K + b * ksb + s * kss + h * ksh);
        T* dst = (is_q ? Qo : Ko) + lid * D;
        const float scale = is_q ? qk_scale : 1.0f;
        float sq = 0.0f;
        #pragma unroll 4
        for (int64_t d = lane; d < D; d += 32) { float xv = VecTraits<T>::to_f32(src[d]); sq = fmaf(xv, xv, sq); }
        const float rstd = rsqrtf(warp_reduce_sum(sq) * inv_D + eps);
        if (lane == 0) (is_q ? Rq : Rk)[lid] = rstd;
        if constexpr (HAS_ROPE) {
            const T* cr = Cos + b * csb + s * css; const T* sr = Sin + b * csb + s * css;
            #pragma unroll 2
            for (int64_t j = lane; j < half_D; j += 32) {
                float n0 = VecTraits<T>::to_f32(VecTraits<T>::from_f32(VecTraits<T>::to_f32(src[j]) * rstd)) * scale;
                float n1 = VecTraits<T>::to_f32(VecTraits<T>::from_f32(VecTraits<T>::to_f32(src[j + half_D]) * rstd)) * scale;
                float c = VecTraits<T>::to_f32(cr[j]), sn = VecTraits<T>::to_f32(sr[j]);
                dst[j] = VecTraits<T>::from_f32(fmaf(n0, c, -n1 * sn)); dst[j + half_D] = VecTraits<T>::from_f32(fmaf(n0, sn, n1 * c));
            }
        } else {
            #pragma unroll 4
            for (int64_t d = lane; d < D; d += 32) dst[d] = VecTraits<T>::from_f32(VecTraits<T>::to_f32(VecTraits<T>::from_f32(VecTraits<T>::to_f32(src[d]) * rstd)) * scale);
        }
    }
}

template <typename T, bool HAS_ROPE>
__global__ __launch_bounds__(128, 2)
void muse_qknorm_rope_bwd_kernel(const T* __restrict__ dQo, const T* __restrict__ dKo, const T* __restrict__ Qi, const T* __restrict__ Ki, const float* __restrict__ Rq, const float* __restrict__ Rk, const T* __restrict__ Cos, const T* __restrict__ Sin, T* __restrict__ dQi, T* __restrict__ dKi, int64_t B, int64_t S, int64_t Hq, int64_t Hkv, int64_t D, int64_t qsb, int64_t qss, int64_t qsh, int64_t ksb, int64_t kss, int64_t ksh, int64_t csb, int64_t css, float qk_scale) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t tq = B * S * Hq, tall = tq + B * S * Hkv, wg = static_cast<int64_t>(gridDim.x) * 4, half_D = D >> 1;
    const float inv_D = 1.0f / static_cast<float>(D);
    for (int64_t wid = static_cast<int64_t>(blockIdx.x) * 4 + warp; wid < tall; wid += wg) {
        const bool is_q = wid < tq; const int64_t lid = is_q ? wid : (wid - tq), Hc = is_q ? Hq : Hkv;
        const int64_t h = lid % Hc, bs = lid / Hc, s = bs % S, b = bs / S;
        const T* dy = (is_q ? dQo : dKo) + lid * D;
        const T* xs = is_q ? (Qi + b * qsb + s * qss + h * qsh) : (Ki + b * ksb + s * kss + h * ksh);
        T* dx = (is_q ? dQi : dKi) + lid * D;
        const float rstd = (is_q ? Rq : Rk)[lid], scale = is_q ? qk_scale : 1.0f;
        float dot = 0.0f;
        if constexpr (HAS_ROPE) {
            const T* cr = Cos + b * csb + s * css; const T* sr = Sin + b * csb + s * css;
            #pragma unroll 2
            for (int64_t j = lane; j < half_D; j += 32) {
                float d0 = VecTraits<T>::to_f32(dy[j]), d1 = VecTraits<T>::to_f32(dy[j + half_D]), c = VecTraits<T>::to_f32(cr[j]), sn = VecTraits<T>::to_f32(sr[j]);
                dot = fmaf(fmaf(d0, c, d1 * sn) * scale, VecTraits<T>::to_f32(xs[j]) * rstd, dot);
                dot = fmaf(fmaf(-d0, sn, d1 * c) * scale, VecTraits<T>::to_f32(xs[j + half_D]) * rstd, dot);
            }
            const float c1 = warp_reduce_sum(dot) * inv_D;
            #pragma unroll 2
            for (int64_t j = lane; j < half_D; j += 32) {
                float d0 = VecTraits<T>::to_f32(dy[j]), d1 = VecTraits<T>::to_f32(dy[j + half_D]), c = VecTraits<T>::to_f32(cr[j]), sn = VecTraits<T>::to_f32(sr[j]);
                dx[j] = VecTraits<T>::from_f32(rstd * fmaf(-(VecTraits<T>::to_f32(xs[j]) * rstd), c1, fmaf(d0, c, d1 * sn) * scale));
                dx[j + half_D] = VecTraits<T>::from_f32(rstd * fmaf(-(VecTraits<T>::to_f32(xs[j + half_D]) * rstd), c1, fmaf(-d0, sn, d1 * c) * scale));
            }
        } else {
            #pragma unroll 4
            for (int64_t d = lane; d < D; d += 32) dot = fmaf(VecTraits<T>::to_f32(dy[d]) * scale, VecTraits<T>::to_f32(xs[d]) * rstd, dot);
            const float c1 = warp_reduce_sum(dot) * inv_D;
            #pragma unroll 4
            for (int64_t d = lane; d < D; d += 32) dx[d] = VecTraits<T>::from_f32(rstd * fmaf(-(VecTraits<T>::to_f32(xs[d]) * rstd), c1, VecTraits<T>::to_f32(dy[d]) * scale));
        }
    }
}

// 4. Fused Gated Attention Multiply & Packed SwiGLU (+ optional H recompute in bwd)
template <typename T>
__global__ __launch_bounds__(256, 4)
void muse_gate_mul_fwd_kernel(const T* __restrict__ A, const T* __restrict__ G, T* __restrict__ Out, int64_t N, bool vec128) {
    constexpr int VEC = VecTraits<T>::VEC;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x, tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n_vec = vec128 ? (N / VEC) : 0;
    for (int64_t v = tid; v < n_vec; v += stride) {
        float av[VEC], gv[VEC], ov[VEC]; VecTraits<T>::load128(A + v * VEC, av); VecTraits<T>::load128(G + v * VEC, gv);
        #pragma unroll
        for (int i = 0; i < VEC; ++i) ov[i] = av[i] / (1.0f + expf(-gv[i]));
        VecTraits<T>::store128(Out + v * VEC, ov);
    }
    for (int64_t idx = n_vec * VEC + tid; idx < N; idx += stride)
        Out[idx] = VecTraits<T>::from_f32(VecTraits<T>::to_f32(A[idx]) / (1.0f + expf(-VecTraits<T>::to_f32(G[idx]))));
}

template <typename T>
__global__ __launch_bounds__(256, 4)
void muse_gate_mul_bwd_kernel(const T* __restrict__ dOut, const T* __restrict__ A, const T* __restrict__ G, T* __restrict__ dA, T* __restrict__ dG, int64_t N, bool vec128) {
    constexpr int VEC = VecTraits<T>::VEC;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x, tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n_vec = vec128 ? (N / VEC) : 0;
    for (int64_t v = tid; v < n_vec; v += stride) {
        float dov[VEC], av[VEC], gv[VEC], dav[VEC], dgv[VEC];
        VecTraits<T>::load128(dOut + v * VEC, dov); VecTraits<T>::load128(A + v * VEC, av); VecTraits<T>::load128(G + v * VEC, gv);
        #pragma unroll
        for (int i = 0; i < VEC; ++i) { const float s = 1.0f / (1.0f + expf(-gv[i])); dav[i] = dov[i] * s; dgv[i] = dov[i] * av[i] * s * (1.0f - s); }
        VecTraits<T>::store128(dA + v * VEC, dav); VecTraits<T>::store128(dG + v * VEC, dgv);
    }
    for (int64_t idx = n_vec * VEC + tid; idx < N; idx += stride) {
        const float d = VecTraits<T>::to_f32(dOut[idx]), a = VecTraits<T>::to_f32(A[idx]), s = 1.0f / (1.0f + expf(-VecTraits<T>::to_f32(G[idx])));
        dA[idx] = VecTraits<T>::from_f32(d * s); dG[idx] = VecTraits<T>::from_f32(d * a * s * (1.0f - s));
    }
}

template <typename T>
__global__ __launch_bounds__(256, 4)
void muse_packed_swiglu_fwd_kernel(const T* __restrict__ GU, T* __restrict__ Out, int64_t rows, int64_t M, bool vec128) {
    constexpr int VEC = VecTraits<T>::VEC;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x, tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vec128) {
        const int64_t Mv = M / VEC, tot = rows * Mv;
        for (int64_t idx = tid; idx < tot; idx += stride) {
            const int64_t r = idx / Mv, c = (idx - r * Mv) * VEC;
            float gv[VEC], uv[VEC], ov[VEC]; VecTraits<T>::load128(GU + r * (2 * M) + c, gv); VecTraits<T>::load128(GU + r * (2 * M) + M + c, uv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) ov[i] = (gv[i] / (1.0f + expf(-gv[i]))) * uv[i];
            VecTraits<T>::store128(Out + r * M + c, ov);
        }
    } else {
        for (int64_t idx = tid; idx < rows * M; idx += stride) {
            const int64_t r = idx / M, c = idx - r * M;
            const float g = VecTraits<T>::to_f32(GU[r * (2 * M) + c]), u = VecTraits<T>::to_f32(GU[r * (2 * M) + M + c]);
            Out[r * M + c] = VecTraits<T>::from_f32((g / (1.0f + expf(-g))) * u);
        }
    }
}

template <typename T, bool WRITE_H>
__global__ __launch_bounds__(256, 4)
void muse_packed_swiglu_bwd_kernel(const T* __restrict__ dOut, const T* __restrict__ GU, T* __restrict__ dGU, T* __restrict__ Hout, int64_t rows, int64_t M, bool vec128) {
    constexpr int VEC = VecTraits<T>::VEC;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x, tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vec128) {
        const int64_t Mv = M / VEC, tot = rows * Mv;
        for (int64_t idx = tid; idx < tot; idx += stride) {
            const int64_t r = idx / Mv, c = (idx - r * Mv) * VEC;
            float dov[VEC], gv[VEC], uv[VEC], dgv[VEC], duv[VEC], hv[VEC];
            VecTraits<T>::load128(dOut + r * M + c, dov); VecTraits<T>::load128(GU + r * (2 * M) + c, gv); VecTraits<T>::load128(GU + r * (2 * M) + M + c, uv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                const float s = 1.0f / (1.0f + expf(-gv[i])), silu = gv[i] * s;
                dgv[i] = dov[i] * uv[i] * s * fmaf(gv[i], 1.0f - s, 1.0f);
                duv[i] = dov[i] * silu;
                if constexpr (WRITE_H) hv[i] = silu * uv[i];
            }
            VecTraits<T>::store128(dGU + r * (2 * M) + c, dgv); VecTraits<T>::store128(dGU + r * (2 * M) + M + c, duv);
            if constexpr (WRITE_H) VecTraits<T>::store128(Hout + r * M + c, hv);
        }
    } else {
        for (int64_t idx = tid; idx < rows * M; idx += stride) {
            const int64_t r = idx / M, c = idx - r * M;
            const float d = VecTraits<T>::to_f32(dOut[r * M + c]), g = VecTraits<T>::to_f32(GU[r * (2 * M) + c]), u = VecTraits<T>::to_f32(GU[r * (2 * M) + M + c]);
            const float s = 1.0f / (1.0f + expf(-g)), silu = g * s;
            dGU[r * (2 * M) + c] = VecTraits<T>::from_f32(d * u * s * fmaf(g, 1.0f - s, 1.0f));
            dGU[r * (2 * M) + M + c] = VecTraits<T>::from_f32(d * silu);
            if constexpr (WRITE_H) Hout[r * M + c] = VecTraits<T>::from_f32(silu * u);
        }
    }
}

// 5. Vectorized 128-bit 2-Pass Online-Softmax Softcap CE In-Place + Token Acc
__device__ __forceinline__ void warp_online_merge(float& m, float& s, int32_t& arg) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, off), os = __shfl_xor_sync(0xffffffffu, s, off);
        const int32_t oa = __shfl_xor_sync(0xffffffffu, arg, off);
        if (om > m) { s = s * expf(m - om) + os; m = om; arg = oa; }
        else if (om == m) { s += os; if (oa < arg) arg = oa; }
        else if (om > -INFINITY) { s += os * expf(om - m); }
    }
}

template <typename T, bool HAS_SOFTCAP, bool WRITE_GRAD>
__global__ __launch_bounds__(256, 2)
void muse_softcap_ce_inplace_kernel(T* __restrict__ Logits, const int64_t* __restrict__ Labels, float* __restrict__ LossOut, int64_t* __restrict__ ValidOut, int64_t* __restrict__ CorrectOut, int64_t M, int64_t V, int64_t ignore_index, float logit_scale, float softcap, float inv_softcap, bool vec128) {
    constexpr int NUM_WARPS = 8, VEC = VecTraits<T>::VEC;
    __shared__ float smem_max[NUM_WARPS + 1], smem_sum[NUM_WARPS + 1];
    __shared__ int32_t smem_arg[NUM_WARPS + 1];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t V_vec = vec128 ? (V / VEC) : 0;

    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const int64_t target = Labels[row];
        T* rp = Logits + row * V;
        if (target == ignore_index || target < 0 || target >= V) {
            if (tid == 0) { LossOut[row] = 0.0f; ValidOut[row] = 0; CorrectOut[row] = 0; }
            if constexpr (WRITE_GRAD) {
                float zv[VEC] = {};
                for (int64_t v = tid; v < V_vec; v += 256) VecTraits<T>::store128(rp + v * VEC, zv);
                for (int64_t c = V_vec * VEC + tid; c < V; c += 256) rp[c] = VecTraits<T>::from_f32(0.0f);
            }
            continue;
        }
        float m = -INFINITY, s = 0.0f; int32_t arg = 0;
        for (int64_t v = tid; v < V_vec; v += 256) {
            float lv[VEC]; VecTraits<T>::load128(rp + v * VEC, lv);
            const int32_t bc = static_cast<int32_t>(v * VEC);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                const float x = lv[i] * logit_scale, z = HAS_SOFTCAP ? (softcap * tanhf(x * inv_softcap)) : x;
                if (z > m) { s = s * expf(m - z) + 1.0f; m = z; arg = bc + i; } else { s += expf(z - m); }
            }
        }
        for (int64_t c = V_vec * VEC + tid; c < V; c += 256) {
            const float x = VecTraits<T>::to_f32(rp[c]) * logit_scale, z = HAS_SOFTCAP ? (softcap * tanhf(x * inv_softcap)) : x;
            if (z > m) { s = s * expf(m - z) + 1.0f; m = z; arg = static_cast<int32_t>(c); } else { s += expf(z - m); }
        }
        warp_online_merge(m, s, arg);
        if (lane == 0) { smem_max[warp] = m; smem_sum[warp] = s; smem_arg[warp] = arg; }
        __syncthreads();
        if (warp == 0) {
            float bm = (lane < NUM_WARPS) ? smem_max[lane] : -INFINITY, bs = (lane < NUM_WARPS) ? smem_sum[lane] : 0.0f;
            int32_t ba = (lane < NUM_WARPS) ? smem_arg[lane] : static_cast<int32_t>(V);
            warp_online_merge(bm, bs, ba);
            if (lane == 0) { smem_max[NUM_WARPS] = bm; smem_sum[NUM_WARPS] = bs; smem_arg[NUM_WARPS] = ba; }
        }
        __syncthreads();
        const float row_max = smem_max[NUM_WARPS], sum_exp = smem_sum[NUM_WARPS], inv_sum = 1.0f / sum_exp;
        const int32_t row_arg = smem_arg[NUM_WARPS];
        __syncthreads();
        if (tid == 0) {
            const float xt = VecTraits<T>::to_f32(rp[target]) * logit_scale;
            LossOut[row] = (row_max + logf(sum_exp)) - (HAS_SOFTCAP ? (softcap * tanhf(xt * inv_softcap)) : xt);
            ValidOut[row] = 1;
            CorrectOut[row] = (row_arg == static_cast<int32_t>(target)) ? 1 : 0;
        }
        if constexpr (WRITE_GRAD) {
            for (int64_t v = tid; v < V_vec; v += 256) {
                const int64_t bc = v * VEC; float lv[VEC], gv[VEC]; VecTraits<T>::load128(rp + bc, lv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    const float x = lv[i] * logit_scale, t = HAS_SOFTCAP ? tanhf(x * inv_softcap) : 0.0f;
                    const float p = expf((HAS_SOFTCAP ? (softcap * t) : x) - row_max) * inv_sum;
                    const float dz = ((bc + i) == target) ? (p - 1.0f) : p;
                    gv[i] = HAS_SOFTCAP ? (dz * (1.0f - t * t) * logit_scale) : (dz * logit_scale);
                }
                VecTraits<T>::store128(rp + bc, gv);
            }
            for (int64_t c = V_vec * VEC + tid; c < V; c += 256) {
                const float x = VecTraits<T>::to_f32(rp[c]) * logit_scale, t = HAS_SOFTCAP ? tanhf(x * inv_softcap) : 0.0f;
                const float p = expf((HAS_SOFTCAP ? (softcap * t) : x) - row_max) * inv_sum;
                const float dz = (c == target) ? (p - 1.0f) : p;
                rp[c] = VecTraits<T>::from_f32(HAS_SOFTCAP ? (dz * (1.0f - t * t) * logit_scale) : (dz * logit_scale));
            }
        }
    }
}

// Launchers
template <typename T>
std::vector<torch::Tensor> launch_rmsnorm_fwd(torch::Tensor x, c10::optional<torch::Tensor> w_opt, float eps, float off) {
    const int64_t M = x.size(0), D = x.size(1);
    auto y = torch::empty_like(x), rstd = torch::empty({M}, x.options().dtype(torch::kFloat32));
    if (M == 0) return {y, rstd};
    const bool hw = w_opt.has_value() && w_opt->defined();
    const T* xp = typed_cptr<T>(x); const T* wp = hw ? typed_cptr<T>(*w_opt) : nullptr; T* yp = typed_ptr<T>(y);
    const bool v128 = (D % VecTraits<T>::VEC == 0) && is_aligned_16(xp) && is_aligned_16(yp) && (!hw || is_aligned_16(wp));
    const int grid = clamp_grid(M, 528); auto st = at::cuda::getCurrentCUDAStream();
    if (hw) muse_rmsnorm_fwd_kernel<T, true, 256><<<grid, 256, 0, st>>>(xp, wp, yp, rstd.data_ptr<float>(), M, D, eps, off, v128);
    else muse_rmsnorm_fwd_kernel<T, false, 256><<<grid, 256, 0, st>>>(xp, nullptr, yp, rstd.data_ptr<float>(), M, D, eps, off, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return {y, rstd};
}

template <typename T>
std::vector<torch::Tensor> launch_rmsnorm_bwd(torch::Tensor dy, torch::Tensor x, c10::optional<torch::Tensor> w_opt, torch::Tensor rstd, float off, bool need_dw) {
    const int64_t M = x.size(0), D = x.size(1); const bool hw = w_opt.has_value() && w_opt->defined();
    auto dx = torch::empty_like(x), dw = (hw && need_dw) ? torch::zeros({D}, w_opt->options()) : torch::empty({0}, x.options());
    if (M == 0) return {dx, dw};
    const int grid = clamp_grid(M, 264);
    float* pp = nullptr; unsigned int* ret = nullptr;
    if (hw && need_dw) { auto& ws = ensure_dw_workspace(x.get_device(), static_cast<size_t>(grid) * static_cast<size_t>(D)); pp = ws.partials; ret = ws.retire; }
    const T* dyp = typed_cptr<T>(dy); const T* xp = typed_cptr<T>(x); const T* wp = hw ? typed_cptr<T>(*w_opt) : nullptr; T* dxp = typed_ptr<T>(dx); T* dwp = (hw && need_dw) ? typed_ptr<T>(dw) : nullptr;
    const bool v128 = (D % VecTraits<T>::VEC == 0) && is_aligned_16(dyp) && is_aligned_16(xp) && is_aligned_16(dxp) && (!hw || is_aligned_16(wp));
    auto st = at::cuda::getCurrentCUDAStream();
    if (hw) muse_rmsnorm_bwd_kernel<T, true, 256><<<grid, 256, 0, st>>>(dyp, xp, wp, rstd.data_ptr<float>(), dxp, dwp, pp, ret, M, D, off, need_dw, v128);
    else muse_rmsnorm_bwd_kernel<T, false, 256><<<grid, 256, 0, st>>>(dyp, xp, nullptr, rstd.data_ptr<float>(), dxp, nullptr, nullptr, nullptr, M, D, off, false, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return {dx, dw};
}

template <typename T>
std::vector<torch::Tensor> launch_post_pre_fwd(torch::Tensor sub, torch::Tensor res, torch::Tensor wp, c10::optional<torch::Tensor> wq_opt, float ep, float eq, float off) {
    const int64_t M = sub.size(0), D = sub.size(1); const bool hp = wq_opt.has_value() && wq_opt->defined();
    auto hn = torch::empty_like(sub), yp = hp ? torch::empty_like(sub) : torch::empty({0}, sub.options());
    auto rp = torch::empty({M}, sub.options().dtype(torch::kFloat32)), rq = hp ? torch::empty({M}, sub.options().dtype(torch::kFloat32)) : torch::empty({0}, sub.options().dtype(torch::kFloat32));
    if (M == 0) return {hn, yp, rp, rq};
    const T* sp = typed_cptr<T>(sub); const T* rsp = typed_cptr<T>(res); const T* wpp = typed_cptr<T>(wp); const T* wqp = hp ? typed_cptr<T>(*wq_opt) : nullptr; T* hnp = typed_ptr<T>(hn); T* ypp = hp ? typed_ptr<T>(yp) : nullptr;
    const bool v128 = (D % VecTraits<T>::VEC == 0) && is_aligned_16(sp) && is_aligned_16(rsp) && is_aligned_16(wpp) && is_aligned_16(hnp) && (!hp || (is_aligned_16(wqp) && is_aligned_16(ypp)));
    const int grid = clamp_grid(M, 528); auto st = at::cuda::getCurrentCUDAStream();
    if (hp) muse_post_pre_fwd_kernel<T, true, 256><<<grid, 256, 0, st>>>(sp, rsp, wpp, wqp, hnp, ypp, rp.data_ptr<float>(), rq.data_ptr<float>(), M, D, ep, eq, off, v128);
    else muse_post_pre_fwd_kernel<T, false, 256><<<grid, 256, 0, st>>>(sp, rsp, wpp, nullptr, hnp, nullptr, rp.data_ptr<float>(), nullptr, M, D, ep, eq, off, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return {hn, yp, rp, rq};
}

template <typename T>
std::vector<torch::Tensor> launch_post_pre_bwd(torch::Tensor dh, c10::optional<torch::Tensor> dy_opt, torch::Tensor sub, torch::Tensor hn, torch::Tensor wp, c10::optional<torch::Tensor> wq_opt, torch::Tensor rp, c10::optional<torch::Tensor> rq_opt, float off, bool need_wp, bool need_wq) {
    const int64_t M = sub.size(0), D = sub.size(1); const bool hp = dy_opt.has_value() && dy_opt->defined() && wq_opt.has_value() && wq_opt->defined();
    auto dr = torch::empty_like(sub), ds = torch::empty_like(sub);
    auto dwp = need_wp ? torch::zeros({D}, wp.options()) : torch::empty({0}, sub.options());
    auto dwq = (hp && need_wq) ? torch::zeros({D}, wq_opt->options()) : torch::empty({0}, sub.options());
    if (M == 0) return {dr, ds, dwp, dwq};
    const int grid = clamp_grid(M, 264);
    float* pp = nullptr; unsigned int* ret = nullptr;
    if (need_wp || (hp && need_wq)) { auto& ws = ensure_dw_workspace(sub.get_device(), static_cast<size_t>(grid) * static_cast<size_t>(D) * 2u); pp = ws.partials; ret = ws.retire; }
    const T* dhp = typed_cptr<T>(dh); const T* dyp = hp ? typed_cptr<T>(*dy_opt) : nullptr; const T* sp = typed_cptr<T>(sub); const T* hnp = typed_cptr<T>(hn); const T* wpp = typed_cptr<T>(wp); const T* wqp = hp ? typed_cptr<T>(*wq_opt) : nullptr;
    T* drp = typed_ptr<T>(dr); T* dsp = typed_ptr<T>(ds); T* dwpp = need_wp ? typed_ptr<T>(dwp) : nullptr; T* dwqp = (hp && need_wq) ? typed_ptr<T>(dwq) : nullptr;
    const bool v128 = (D % VecTraits<T>::VEC == 0) && is_aligned_16(dhp) && is_aligned_16(sp) && is_aligned_16(hnp) && is_aligned_16(wpp) && is_aligned_16(drp) && is_aligned_16(dsp) && (!hp || (is_aligned_16(dyp) && is_aligned_16(wqp)));
    const float* rqp = hp ? rq_opt->data_ptr<float>() : nullptr; auto st = at::cuda::getCurrentCUDAStream();
    if (hp) muse_post_pre_bwd_kernel<T, true, 256><<<grid, 256, 0, st>>>(dhp, dyp, sp, hnp, wpp, wqp, rp.data_ptr<float>(), rqp, drp, dsp, dwpp, dwqp, pp, ret, M, D, off, need_wp, need_wq, v128);
    else muse_post_pre_bwd_kernel<T, false, 256><<<grid, 256, 0, st>>>(dhp, nullptr, sp, hnp, wpp, nullptr, rp.data_ptr<float>(), nullptr, drp, dsp, dwpp, nullptr, pp, ret, M, D, off, need_wp, false, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return {dr, ds, dwp, dwq};
}

template <typename T>
std::vector<torch::Tensor> launch_qknorm_rope_fwd(torch::Tensor q, torch::Tensor k, c10::optional<torch::Tensor> co, c10::optional<torch::Tensor> so, float eps, float scale) {
    const int64_t B = q.size(0), S = q.size(1), Hq = q.size(2), D = q.size(3), Hkv = k.size(2);
    auto qo = torch::empty({B, S, Hq, D}, q.options()), ko = torch::empty({B, S, Hkv, D}, k.options());
    auto rq = torch::empty({B * S * Hq}, q.options().dtype(torch::kFloat32)), rk = torch::empty({B * S * Hkv}, k.options().dtype(torch::kFloat32));
    if (B == 0 || S == 0) return {qo, ko, rq, rk};
    const bool hr = co.has_value() && co->defined() && so.has_value() && so->defined();
    const int grid = clamp_grid((B * S * (Hq + Hkv) + 3) / 4, 1056); auto st = at::cuda::getCurrentCUDAStream();
    if (hr) muse_qknorm_rope_fwd_kernel<T, true><<<grid, 128, 0, st>>>(typed_cptr<T>(q), typed_cptr<T>(k), typed_cptr<T>(*co), typed_cptr<T>(*so), typed_ptr<T>(qo), typed_ptr<T>(ko), rq.data_ptr<float>(), rk.data_ptr<float>(), B, S, Hq, Hkv, D, q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2), co->size(0) == 1 ? 0 : co->stride(0), co->stride(1), eps, scale);
    else muse_qknorm_rope_fwd_kernel<T, false><<<grid, 128, 0, st>>>(typed_cptr<T>(q), typed_cptr<T>(k), nullptr, nullptr, typed_ptr<T>(qo), typed_ptr<T>(ko), rq.data_ptr<float>(), rk.data_ptr<float>(), B, S, Hq, Hkv, D, q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2), 0, 0, eps, scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return {qo, ko, rq, rk};
}

template <typename T>
std::vector<torch::Tensor> launch_qknorm_rope_bwd(torch::Tensor dq, torch::Tensor dk, torch::Tensor qi, torch::Tensor ki, torch::Tensor rq, torch::Tensor rk, c10::optional<torch::Tensor> co, c10::optional<torch::Tensor> so, float scale) {
    const int64_t B = qi.size(0), S = qi.size(1), Hq = qi.size(2), D = qi.size(3), Hkv = ki.size(2);
    auto dqi = torch::empty({B, S, Hq, D}, qi.options()), dki = torch::empty({B, S, Hkv, D}, ki.options());
    if (B == 0 || S == 0) return {dqi, dki};
    const bool hr = co.has_value() && co->defined() && so.has_value() && so->defined();
    const int grid = clamp_grid((B * S * (Hq + Hkv) + 3) / 4, 1056); auto st = at::cuda::getCurrentCUDAStream();
    if (hr) muse_qknorm_rope_bwd_kernel<T, true><<<grid, 128, 0, st>>>(typed_cptr<T>(dq), typed_cptr<T>(dk), typed_cptr<T>(qi), typed_cptr<T>(ki), rq.data_ptr<float>(), rk.data_ptr<float>(), typed_cptr<T>(*co), typed_cptr<T>(*so), typed_ptr<T>(dqi), typed_ptr<T>(dki), B, S, Hq, Hkv, D, qi.stride(0), qi.stride(1), qi.stride(2), ki.stride(0), ki.stride(1), ki.stride(2), co->size(0) == 1 ? 0 : co->stride(0), co->stride(1), scale);
    else muse_qknorm_rope_bwd_kernel<T, false><<<grid, 128, 0, st>>>(typed_cptr<T>(dq), typed_cptr<T>(dk), typed_cptr<T>(qi), typed_cptr<T>(ki), rq.data_ptr<float>(), rk.data_ptr<float>(), nullptr, nullptr, typed_ptr<T>(dqi), typed_ptr<T>(dki), B, S, Hq, Hkv, D, qi.stride(0), qi.stride(1), qi.stride(2), ki.stride(0), ki.stride(1), ki.stride(2), 0, 0, scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return {dqi, dki};
}

template <typename T>
torch::Tensor launch_gate_mul_fwd(torch::Tensor a, torch::Tensor g) {
    auto out = torch::empty_like(a); const int64_t N = a.numel(); if (N == 0) return out;
    const T* ap = typed_cptr<T>(a); const T* gp = typed_cptr<T>(g); T* op = typed_ptr<T>(out);
    const bool v128 = is_aligned_16(ap) && is_aligned_16(gp) && is_aligned_16(op);
    muse_gate_mul_fwd_kernel<T><<<clamp_grid(((v128 ? (N + VecTraits<T>::VEC - 1) / VecTraits<T>::VEC : N) + 255) / 256, 1056), 256, 0, at::cuda::getCurrentCUDAStream()>>>(ap, gp, op, N, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return out;
}

template <typename T>
std::vector<torch::Tensor> launch_gate_mul_bwd(torch::Tensor dout, torch::Tensor a, torch::Tensor g) {
    auto da = torch::empty_like(a), dg = torch::empty_like(g); const int64_t N = a.numel(); if (N == 0) return {da, dg};
    const T* dop = typed_cptr<T>(dout); const T* ap = typed_cptr<T>(a); const T* gp = typed_cptr<T>(g); T* dap = typed_ptr<T>(da); T* dgp = typed_ptr<T>(dg);
    const bool v128 = is_aligned_16(dop) && is_aligned_16(ap) && is_aligned_16(gp) && is_aligned_16(dap) && is_aligned_16(dgp);
    muse_gate_mul_bwd_kernel<T><<<clamp_grid(((v128 ? (N + VecTraits<T>::VEC - 1) / VecTraits<T>::VEC : N) + 255) / 256, 1056), 256, 0, at::cuda::getCurrentCUDAStream()>>>(dop, ap, gp, dap, dgp, N, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return {da, dg};
}

template <typename T>
torch::Tensor launch_swiglu_fwd(torch::Tensor gu) {
    const int64_t rows = gu.size(0), M = gu.size(1) >> 1; auto out = torch::empty({rows, M}, gu.options());
    if (rows == 0 || M == 0) return out;
    const T* gp = typed_cptr<T>(gu); T* op = typed_ptr<T>(out);
    const bool v128 = (M % VecTraits<T>::VEC == 0) && is_aligned_16(gp) && is_aligned_16(op);
    muse_packed_swiglu_fwd_kernel<T><<<clamp_grid(((v128 ? rows * (M / VecTraits<T>::VEC) : rows * M) + 255) / 256, 1056), 256, 0, at::cuda::getCurrentCUDAStream()>>>(gp, op, rows, M, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return out;
}

template <typename T>
std::vector<torch::Tensor> launch_swiglu_bwd(torch::Tensor dout, torch::Tensor gu, bool write_h) {
    const int64_t rows = gu.size(0), M = gu.size(1) >> 1;
    auto dgu = torch::empty_like(gu), hout = write_h ? torch::empty({rows, M}, gu.options()) : torch::empty({0}, gu.options());
    if (rows == 0 || M == 0) return {dgu, hout};
    const T* dop = typed_cptr<T>(dout); const T* gp = typed_cptr<T>(gu); T* dgp = typed_ptr<T>(dgu); T* hp = write_h ? typed_ptr<T>(hout) : nullptr;
    const bool v128 = (M % VecTraits<T>::VEC == 0) && is_aligned_16(dop) && is_aligned_16(gp) && is_aligned_16(dgp) && (!write_h || is_aligned_16(hp));
    const int grid = clamp_grid(((v128 ? rows * (M / VecTraits<T>::VEC) : rows * M) + 255) / 256, 1056); auto st = at::cuda::getCurrentCUDAStream();
    if (write_h) muse_packed_swiglu_bwd_kernel<T, true><<<grid, 256, 0, st>>>(dop, gp, dgp, hp, rows, M, v128);
    else muse_packed_swiglu_bwd_kernel<T, false><<<grid, 256, 0, st>>>(dop, gp, dgp, nullptr, rows, M, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return {dgu, hout};
}

template <typename T>
void launch_softcap_ce(torch::Tensor logits, torch::Tensor labels, torch::Tensor lo, torch::Tensor vo, torch::Tensor co, int64_t ign, float scale, float cap, bool hc, bool wg) {
    const int64_t M = logits.size(0), V = logits.size(1); if (M == 0 || V == 0) return;
    T* lp = typed_ptr<T>(logits); const bool v128 = (V % VecTraits<T>::VEC == 0) && is_aligned_16(lp);
    const float ic = hc ? (1.0f / cap) : 0.0f; const int grid = clamp_grid(M, 528); auto st = at::cuda::getCurrentCUDAStream();
    if (hc && wg) muse_softcap_ce_inplace_kernel<T, true, true><<<grid, 256, 0, st>>>(lp, labels.data_ptr<int64_t>(), lo.data_ptr<float>(), vo.data_ptr<int64_t>(), co.data_ptr<int64_t>(), M, V, ign, scale, cap, ic, v128);
    else if (hc) muse_softcap_ce_inplace_kernel<T, true, false><<<grid, 256, 0, st>>>(lp, labels.data_ptr<int64_t>(), lo.data_ptr<float>(), vo.data_ptr<int64_t>(), co.data_ptr<int64_t>(), M, V, ign, scale, cap, ic, v128);
    else if (wg) muse_softcap_ce_inplace_kernel<T, false, true><<<grid, 256, 0, st>>>(lp, labels.data_ptr<int64_t>(), lo.data_ptr<float>(), vo.data_ptr<int64_t>(), co.data_ptr<int64_t>(), M, V, ign, scale, cap, ic, v128);
    else muse_softcap_ce_inplace_kernel<T, false, false><<<grid, 256, 0, st>>>(lp, labels.data_ptr<int64_t>(), lo.data_ptr<float>(), vo.data_ptr<int64_t>(), co.data_ptr<int64_t>(), M, V, ign, scale, cap, ic, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

#define DISPATCH_MUSE(TENSOR, FUNC, ...) \
    if ((TENSOR).scalar_type() == torch::kBFloat16) return FUNC<__nv_bfloat16>(__VA_ARGS__); \
    return FUNC<float>(__VA_ARGS__)

std::vector<torch::Tensor> muse_rmsnorm_fwd_cuda(torch::Tensor x, c10::optional<torch::Tensor> w, double eps, double off) { c10::cuda::CUDAGuard g(x.device()); DISPATCH_MUSE(x, launch_rmsnorm_fwd, x, w, static_cast<float>(eps), static_cast<float>(off)); }
std::vector<torch::Tensor> muse_rmsnorm_bwd_cuda(torch::Tensor dy, torch::Tensor x, c10::optional<torch::Tensor> w, torch::Tensor rstd, double off, bool need_dw) { c10::cuda::CUDAGuard g(x.device()); DISPATCH_MUSE(x, launch_rmsnorm_bwd, dy, x, w, rstd, static_cast<float>(off), need_dw); }
std::vector<torch::Tensor> muse_post_norm_res_pre_norm_fwd_cuda(torch::Tensor sub, torch::Tensor res, torch::Tensor wp, c10::optional<torch::Tensor> wq, double ep, double eq, double off) { c10::cuda::CUDAGuard g(sub.device()); DISPATCH_MUSE(sub, launch_post_pre_fwd, sub, res, wp, wq, static_cast<float>(ep), static_cast<float>(eq), static_cast<float>(off)); }
std::vector<torch::Tensor> muse_post_norm_res_pre_norm_bwd_cuda(torch::Tensor dh, c10::optional<torch::Tensor> dy, torch::Tensor sub, torch::Tensor hn, torch::Tensor wp, c10::optional<torch::Tensor> wq, torch::Tensor rp, c10::optional<torch::Tensor> rq, double off, bool need_wp, bool need_wq) { c10::cuda::CUDAGuard g(sub.device()); DISPATCH_MUSE(sub, launch_post_pre_bwd, dh, dy, sub, hn, wp, wq, rp, rq, static_cast<float>(off), need_wp, need_wq); }
std::vector<torch::Tensor> muse_qknorm_rope_bshd_fwd_cuda(torch::Tensor q, torch::Tensor k, c10::optional<torch::Tensor> co, c10::optional<torch::Tensor> so, double eps, double sc) { c10::cuda::CUDAGuard g(q.device()); DISPATCH_MUSE(q, launch_qknorm_rope_fwd, q, k, co, so, static_cast<float>(eps), static_cast<float>(sc)); }
std::vector<torch::Tensor> muse_qknorm_rope_bshd_bwd_cuda(torch::Tensor dq, torch::Tensor dk, torch::Tensor qi, torch::Tensor ki, torch::Tensor rq, torch::Tensor rk, c10::optional<torch::Tensor> co, c10::optional<torch::Tensor> so, double sc) { c10::cuda::CUDAGuard g(qi.device()); DISPATCH_MUSE(qi, launch_qknorm_rope_bwd, dq, dk, qi, ki, rq, rk, co, so, static_cast<float>(sc)); }
torch::Tensor muse_gate_sigmoid_mul_fwd_cuda(torch::Tensor a, torch::Tensor g) { c10::cuda::CUDAGuard grd(a.device()); DISPATCH_MUSE(a, launch_gate_mul_fwd, a, g); }
std::vector<torch::Tensor> muse_gate_sigmoid_mul_bwd_cuda(torch::Tensor dout, torch::Tensor a, torch::Tensor g) { c10::cuda::CUDAGuard grd(a.device()); DISPATCH_MUSE(a, launch_gate_mul_bwd, dout, a, g); }
torch::Tensor muse_packed_swiglu_fwd_cuda(torch::Tensor gu) { c10::cuda::CUDAGuard g(gu.device()); DISPATCH_MUSE(gu, launch_swiglu_fwd, gu); }
std::vector<torch::Tensor> muse_packed_swiglu_bwd_cuda(torch::Tensor dout, torch::Tensor gu, bool write_h) { c10::cuda::CUDAGuard g(gu.device()); DISPATCH_MUSE(gu, launch_swiglu_bwd, dout, gu, write_h); }
void muse_softcap_ce_inplace_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor lo, torch::Tensor vo, torch::Tensor co, int64_t ign, double sc, double cap, bool hc, bool wg) {
    c10::cuda::CUDAGuard g(logits.device());
    if (logits.scalar_type() == torch::kBFloat16) launch_softcap_ce<__nv_bfloat16>(logits, labels, lo, vo, co, ign, static_cast<float>(sc), static_cast<float>(cap), hc, wg);
    else launch_softcap_ce<float>(logits, labels, lo, vo, co, ign, static_cast<float>(sc), static_cast<float>(cap), hc, wg);
}
void muse_set_l2_persist_cuda(torch::Tensor buf) {
    c10::cuda::CUDAGuard g(buf.device()); int mp = 0;
    if (cudaDeviceGetAttribute(&mp, cudaDevAttrMaxPersistingL2CacheSize, buf.get_device()) != cudaSuccess || mp <= 0) return;
    const size_t nb = static_cast<size_t>(buf.numel()) * static_cast<size_t>(buf.element_size()), win = nb < static_cast<size_t>(mp) ? nb : static_cast<size_t>(mp);
    if (win == 0) return;
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, win);
    cudaStreamAttrValue a{}; a.accessPolicyWindow.base_ptr = buf.data_ptr(); a.accessPolicyWindow.num_bytes = win; a.accessPolicyWindow.hitRatio = 1.0f; a.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting; a.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    cudaStreamSetAttribute(at::cuda::getCurrentCUDAStream(), cudaStreamAttributeAccessPolicyWindow, &a);
}
void muse_reset_l2_persist_cuda(int64_t device_index) {
    c10::cuda::CUDAGuard g(static_cast<c10::DeviceIndex>(device_index));
    cudaStreamAttrValue a{}; a.accessPolicyWindow.num_bytes = 0;
    cudaStreamSetAttribute(at::cuda::getCurrentCUDAStream(), cudaStreamAttributeAccessPolicyWindow, &a);
}
"""


def is_hopper_cuda(device: torch.device | None = None) -> bool:
    """True when ``device`` (or current CUDA device) is SM 9.x Hopper."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability(device)[0] == 9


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
                "muse_set_l2_persist_cuda",
                "muse_reset_l2_persist_cuda",
            ],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-O3", "--expt-relaxed-constexpr"],
            verbose=False,
        )
        return _ext_module


def scaled_mm(a: torch.Tensor, b: torch.Tensor, scale: float, out: torch.Tensor | None = None) -> torch.Tensor:
    """Compute ``scale * (a @ b)`` in one cuBLAS launch via Tensor Core epilogue ``alpha=scale, beta=0``."""
    if out is None:
        if scale == 1.0:
            return torch.mm(a, b)
        out = torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=a.dtype)
    if scale == 1.0:
        torch.mm(a, b, out=out)
        return out
    key = (a.device, a.dtype)
    zero = _zero_scalars.get(key)
    if zero is None:
        zero = torch.zeros((1, 1), device=a.device, dtype=a.dtype)
        _zero_scalars[key] = zero
    torch.addmm(zero, a, b, beta=0.0, alpha=scale, out=out)
    return out


class _MuseRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor | None, eps: float, offset: float) -> torch.Tensor:
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        w_c = weight.contiguous() if weight is not None else None
        y, rstd = get_muse_ptx_module().muse_rmsnorm_fwd_cuda(x_2d, w_c, eps, offset)
        ctx.save_for_backward(x_2d, w_c, rstd)
        ctx.orig_shape, ctx.offset = x.shape, offset
        return y.view(x.shape)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        x_2d, w_c, rstd = ctx.saved_tensors
        need_dw = w_c is not None and bool(ctx.needs_input_grad[1])
        dx, dw = get_muse_ptx_module().muse_rmsnorm_bwd_cuda(
            dy.reshape(-1, dy.shape[-1]).contiguous(), x_2d, w_c, rstd, ctx.offset, need_dw
        )
        return dx.view(ctx.orig_shape), (dw if need_dw else None), None, None


def muse_rmsnorm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, weight_offset: float = 0.0) -> torch.Tensor:
    """Fused FP32-precision RMSNorm supporting weightless, standard (offset=0), and centered (offset=1) Muse norms."""
    if x.is_cuda and x.dtype in _CUDA_DTYPES and get_muse_ptx_module() is not None:
        return _MuseRMSNormFn.apply(x, weight, float(eps), float(weight_offset))
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (normed * (weight.float() + weight_offset) if weight is not None else normed).to(x.dtype)


class _MusePostPreNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        sub: torch.Tensor,
        res: torch.Tensor,
        wp: torch.Tensor,
        wq: torch.Tensor | None,
        ep: float,
        eq: float,
        off: float,
    ):
        s2, r2, wpc = (
            sub.reshape(-1, sub.shape[-1]).contiguous(),
            res.reshape(-1, res.shape[-1]).contiguous(),
            wp.contiguous(),
        )
        wqc = wq.contiguous() if wq is not None else None
        hn, yp, rp, rq = get_muse_ptx_module().muse_post_norm_res_pre_norm_fwd_cuda(s2, r2, wpc, wqc, ep, eq, off)
        ctx.save_for_backward(s2, hn, wpc, wqc, rp, rq if wqc is not None else None)
        ctx.orig_shape, ctx.off, ctx.has_pre = sub.shape, off, wqc is not None
        return hn.view(sub.shape), (yp.view(sub.shape) if wqc is not None else hn.view(sub.shape))

    @staticmethod
    def backward(ctx: Any, dhn: torch.Tensor, dyp: torch.Tensor):
        s2, hn, wpc, wqc, rp, rq = ctx.saved_tensors
        need_wp, need_wq = bool(ctx.needs_input_grad[2]), ctx.has_pre and bool(ctx.needs_input_grad[3])
        dr, ds, dwp, dwq = get_muse_ptx_module().muse_post_norm_res_pre_norm_bwd_cuda(
            dhn.reshape(-1, dhn.shape[-1]).contiguous(),
            dyp.reshape(-1, dyp.shape[-1]).contiguous() if ctx.has_pre else None,
            s2,
            hn,
            wpc,
            wqc,
            rp,
            rq,
            ctx.off,
            need_wp,
            need_wq,
        )
        return (
            ds.view(ctx.orig_shape),
            dr.view(ctx.orig_shape),
            (dwp if need_wp else None),
            (dwq if need_wq else None),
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
        return _MusePostPreNormFn.apply(
            sub_out, residual, w_post, w_pre, float(eps_post), float(eps_pre), float(weight_offset)
        )
    h_next = residual + muse_rmsnorm(sub_out, w_post, eps_post, weight_offset)
    return h_next, (muse_rmsnorm(h_next, w_pre, eps_pre, weight_offset) if w_pre is not None else h_next)


class _MuseQKNormRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        eps: float,
        scale: float,
    ):
        cc, sc = (cos.contiguous() if cos is not None else None), (sin.contiguous() if sin is not None else None)
        qo, ko, rq, rk = get_muse_ptx_module().muse_qknorm_rope_bshd_fwd_cuda(q, k, cc, sc, eps, scale)
        ctx.save_for_backward(q, k, rq, rk, cc, sc)
        ctx.scale = scale
        return qo, ko

    @staticmethod
    def backward(ctx: Any, dq: torch.Tensor, dk: torch.Tensor):
        q, k, rq, rk, cc, sc = ctx.saved_tensors
        dqi, dki = get_muse_ptx_module().muse_qknorm_rope_bshd_bwd_cuda(
            dq.contiguous(), dk.contiguous(), q, k, rq, rk, cc, sc, ctx.scale
        )
        return dqi, dki, None, None, None, None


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
        return _MuseQKNormRoPEFn.apply(q_bshd, k_bshd, cos, sin, float(eps), float(qk_scale))
    q_n, k_n = muse_rmsnorm(q_bshd, None, eps, 0.0) * qk_scale, muse_rmsnorm(k_bshd, None, eps, 0.0)
    if cos is not None and sin is not None:
        c, s, half = cos.unsqueeze(2), sin.unsqueeze(2), q_n.shape[-1] // 2
        q_n = q_n * c + torch.cat((-q_n[..., half:], q_n[..., :half]), dim=-1) * s
        k_n = k_n * c + torch.cat((-k_n[..., half:], k_n[..., :half]), dim=-1) * s
    return q_n.contiguous(), k_n.contiguous()


class _MuseGateMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        ac, gc = a.contiguous(), g.contiguous()
        ctx.save_for_backward(ac, gc)
        return get_muse_ptx_module().muse_gate_sigmoid_mul_fwd_cuda(ac, gc)

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        ac, gc = ctx.saved_tensors
        return tuple(get_muse_ptx_module().muse_gate_sigmoid_mul_bwd_cuda(dout.contiguous(), ac, gc))


def muse_gate_sigmoid_mul(a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Fused ``a * sigmoid(g)`` for Muse gated attention output."""
    if a.is_cuda and a.dtype in _CUDA_DTYPES and get_muse_ptx_module() is not None:
        return _MuseGateMulFn.apply(a, g)
    return a * torch.sigmoid(g)


class _MusePackedSwiGLUFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gu: torch.Tensor) -> torch.Tensor:
        gu_2d = gu.reshape(-1, gu.shape[-1]).contiguous()
        ctx.save_for_backward(gu_2d)
        ctx.orig_shape = gu.shape
        return get_muse_ptx_module().muse_packed_swiglu_fwd_cuda(gu_2d).view(*gu.shape[:-1], gu.shape[-1] // 2)

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        (gu_2d,) = ctx.saved_tensors
        dgu, _ = get_muse_ptx_module().muse_packed_swiglu_bwd_cuda(
            dout.reshape(-1, dout.shape[-1]).contiguous(), gu_2d, False
        )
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
        num_items: torch.Tensor | None,
    ):
        h_flat = hidden.reshape(-1, hidden.shape[-1]).contiguous()
        y_flat = labels.reshape(-1).to(dtype=torch.long).contiguous()
        n_total, h_dim = h_flat.shape
        v_size = weight.shape[0]
        w_c = weight.to(h_flat.dtype).contiguous() if weight.dtype != h_flat.dtype else weight.contiguous()
        ext = get_muse_ptx_module()

        raw_rows = max(64, min(DEFAULT_CE_CHUNK_ROWS, MAX_CE_BUFFER_BYTES // max(1, v_size * h_flat.element_size())))
        chunk_rows = max(64, (raw_rows // 32) * 32)
        need_dh, need_dw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        has_cap, cap_v = (
            (softcap is not None and softcap > 0.0),
            (float(softcap) if (softcap is not None and softcap > 0.0) else 1.0),
        )

        loss_rows = torch.empty((n_total,), device=h_flat.device, dtype=torch.float32)
        valid_rows = torch.empty((n_total,), device=h_flat.device, dtype=torch.int64)
        correct_rows = torch.empty((n_total,), device=h_flat.device, dtype=torch.int64)
        grad_h = torch.empty_like(h_flat) if need_dh else None
        grad_w = torch.zeros((v_size, h_dim), device=weight.device, dtype=h_flat.dtype) if need_dw else None

        if n_total > 0:
            logits_buf = torch.empty((min(n_total, chunk_rows), v_size), device=h_flat.device, dtype=h_flat.dtype)
            dev_idx = h_flat.device.index or 0
            pin_logits = logits_buf.numel() * logits_buf.element_size() <= _L2_PERSIST_MAX_BYTES
            if pin_logits:
                ext.muse_set_l2_persist_cuda(logits_buf)
            try:
                for start in range(0, n_total, chunk_rows):
                    end = min(start + chunk_rows, n_total)
                    h_c, logits_c = h_flat[start:end], logits_buf[: end - start]
                    if not pin_logits and need_dw:
                        ext.muse_set_l2_persist_cuda(h_c)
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
                        need_dh or need_dw,
                    )
                    if need_dh and grad_h is not None:
                        torch.mm(logits_c, w_c, out=grad_h[start:end])
                    if need_dw and grad_w is not None:
                        if start == 0:
                            torch.mm(logits_c.t(), h_c, out=grad_w)
                        else:
                            grad_w.addmm_(logits_c.t(), h_c)
            finally:
                if pin_logits or need_dw:
                    ext.muse_reset_l2_persist_cuda(dev_idx)
            del logits_buf

        valid_sum = valid_rows.sum().to(torch.float32)
        token_acc = correct_rows.sum().to(torch.float32) / valid_sum.clamp(min=1.0)
        denom = (
            num_items.to(device=h_flat.device, dtype=torch.float32).clamp(min=1.0)
            if num_items is not None
            else valid_sum.clamp(min=1.0)
        )
        inv_denom = torch.where(denom > 0.0, 1.0 / denom, torch.zeros_like(denom))
        loss = loss_rows.sum() * inv_denom
        ctx.save_for_backward(grad_h, grad_w, inv_denom)
        ctx.orig_shape, ctx.weight_dtype = hidden.shape, weight.dtype
        ctx.mark_non_differentiable(token_acc)
        return loss, token_acc

    @staticmethod
    def backward(ctx: Any, grad_loss: torch.Tensor, _grad_acc: torch.Tensor | None):
        grad_h, grad_w, inv_denom = ctx.saved_tensors
        scale = (grad_loss.to(torch.float32) * inv_denom).to(grad_h.dtype if grad_h is not None else ctx.weight_dtype)
        return (
            (grad_h * scale).view(ctx.orig_shape) if grad_h is not None else None,
            (grad_w * scale).to(ctx.weight_dtype) if grad_w is not None else None,
            None,
            None,
            None,
            None,
            None,
        )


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
    """Zero-D2H-sync L2-pinned chunked cuBLAS + sm_90a softcap CE returning ``(loss, token_accuracy)``."""
    shift_hidden, shift_labels = hidden_states[..., :-1, :], labels[..., 1:]
    denom_t = None
    if num_items_in_batch is not None:
        denom_t = (
            num_items_in_batch
            if isinstance(num_items_in_batch, torch.Tensor)
            else torch.tensor(float(num_items_in_batch), device=hidden_states.device, dtype=torch.float32)
        )
    if shift_hidden.is_cuda and shift_hidden.dtype in _CUDA_DTYPES and get_muse_ptx_module() is not None:
        return _MuseSoftcapFLCEFn.apply(
            shift_hidden, lm_head_weight, shift_labels, float(logit_scale), softcap, int(ignore_index), denom_t
        )
    logits = F.linear(shift_hidden, lm_head_weight).float() * float(logit_scale)
    if softcap is not None and softcap > 0.0:
        logits = torch.tanh(logits / float(softcap)) * float(softcap)
    flat_logits, flat_labels = logits.reshape(-1, logits.shape[-1]), shift_labels.reshape(-1).to(torch.long)
    mask = flat_labels != ignore_index
    with torch.no_grad():
        acc = ((flat_logits.argmax(dim=-1) == flat_labels) & mask).sum().to(torch.float32) / mask.sum().to(
            torch.float32
        ).clamp(min=1.0)
    loss = F.cross_entropy(
        flat_logits, flat_labels, ignore_index=ignore_index, reduction="sum" if denom_t is not None else "mean"
    )
    if denom_t is not None:
        loss = loss / denom_t.to(device=loss.device, dtype=loss.dtype).clamp(min=1.0)
    return loss, acc
