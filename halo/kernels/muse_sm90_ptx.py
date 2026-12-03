"""Hopper sm_90a raw CUDA C++ kernels for Meta Muse Glimmer: SMEM-cached RMSNorm & post-norm+residual+pre-norm,
register-cached QK-norm+RoPE+V, strided gated attention multiply (+bwd recompute), fused rank-16 LoRA-B+SwiGLU
(+bwd recompute), 1-launch multi-proj LoRA-B add, roofline-tiled base-2 streaming softcap FLCE, 1-launch streaming
LDG128 grad_norm, and 1-launch PTX AdamWBF16-SR / DeferredClip-AdamW."""

from __future__ import annotations

import fcntl
import functools
import hashlib
import os
import tempfile
import threading
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

LABEL_IGNORE_INDEX = -100
DEFAULT_CE_CHUNK_ROWS = 2048
MAX_CE_BUFFER_BYTES = 1024 * 1024 * 1024
_CUDA_DTYPES = (torch.bfloat16, torch.float32)

_TUNING: dict[str, Any] = {
    "ce_chunk_rows": DEFAULT_CE_CHUNK_ROWS,
    "ce_max_bytes": MAX_CE_BUFFER_BYTES,
    "adamw_grid_mul": 4,
    "adamw_cs_st": False,
    "packed_lora_a": True,
    "fused_gate_o": True,
    "fused_mlp_lora_b": True,
    "recompute_replay": True,
    "selective_gc": True,
    "fa3_replay": True,
    "fa3_replay_all": False,
    "replay_reserve_gib": 4.5,
    "replay_x_mul": 46,
}

_ext_lock = threading.Lock()
_ext_module: Any = None
_zero_scalars: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

_MUSE_CPP_SRC = r"""
#include <torch/extension.h>
#include <vector>
std::vector<torch::Tensor> muse_rmsnorm_fwd_cuda(torch::Tensor x, c10::optional<torch::Tensor> w, double eps, double
        off);
std::vector<torch::Tensor> muse_rmsnorm_bwd_cuda(torch::Tensor dy, torch::Tensor x, c10::optional<torch::Tensor> w,
        torch::Tensor rstd, double off, bool need_dw);
std::vector<torch::Tensor> muse_post_norm_res_pre_norm_fwd_cuda(torch::Tensor sub, torch::Tensor res, torch::Tensor wp,
        c10::optional<torch::Tensor> wq, double ep, double eq, double off);
std::vector<torch::Tensor> muse_post_norm_res_pre_norm_bwd_cuda(torch::Tensor dh, c10::optional<torch::Tensor> dy,
        torch::Tensor sub, torch::Tensor hn, torch::Tensor wp, c10::optional<torch::Tensor> wq, torch::Tensor rp,
        c10::optional<torch::Tensor> rq, double off, bool need_wp, bool need_wq);
std::vector<torch::Tensor> muse_qknorm_rope_bshd_fwd_cuda(torch::Tensor q, torch::Tensor k,
        c10::optional<torch::Tensor> v, c10::optional<torch::Tensor> cos, c10::optional<torch::Tensor> sin, double eps,
        double scale);
std::vector<torch::Tensor> muse_qknorm_rope_bshd_bwd_cuda(torch::Tensor dq, torch::Tensor dk, torch::Tensor qi,
        torch::Tensor ki, torch::Tensor rq, torch::Tensor rk, c10::optional<torch::Tensor> cos,
        c10::optional<torch::Tensor> sin, double scale);
torch::Tensor muse_gate_sigmoid_mul_fwd_cuda(torch::Tensor a, torch::Tensor g);
std::vector<torch::Tensor> muse_gate_sigmoid_mul_bwd_cuda(torch::Tensor dout, torch::Tensor a, torch::Tensor g, bool
        write_h, c10::optional<torch::Tensor> mask, double inv_k);
torch::Tensor muse_packed_swiglu_fwd_cuda(torch::Tensor gu);
std::vector<torch::Tensor> muse_packed_swiglu_bwd_cuda(torch::Tensor dout, torch::Tensor gu, bool write_h,
        c10::optional<torch::Tensor> mask, double inv_k);
void muse_add_masked_scale_inplace_cuda(torch::Tensor dst, torch::Tensor src, torch::Tensor mask, double inv_k);
void muse_softcap_ce_inplace_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor loss_out, torch::Tensor
        valid_out, torch::Tensor correct_out, int64_t ignore_index, double logit_scale, double softcap, bool
        has_softcap, bool write_grad);
torch::Tensor muse_grad_norm_sq_cuda(torch::Tensor meta, int64_t num_tensors, int64_t total_blks);
void muse_adamw_bf16_sr_multi_cuda(torch::Tensor meta, torch::Tensor hparams, int64_t num_tensors, int64_t total_blks,
        bool grad_f32, int64_t grid_mult, bool cs_st, c10::optional<torch::Tensor> gs_opt, c10::optional<torch::Tensor>
        skip_opt);
void muse_fused_adamw_step_cuda(torch::Tensor meta, int64_t num_tensors, int64_t total_blks, bool is_bf16,
        c10::optional<torch::Tensor> clip_opt, double lr, double b1, double b2, double eps, double wd, int64_t step,
        int64_t grid_mult, bool cs_st);
"""

_MUSE_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <vector>
namespace {
    static int g_num_sms[16] = {};
    inline int get_num_sms(int dev) {
        int& s = g_num_sms[dev & 15];
        if (s <= 0) {
            int v = 0;
            cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
            s = v > 0 ? v : 132;
        }
        return s;
    }
    static constexpr float PTX_LOG2E = 1.44269504088896340736f, PTX_LN2 = 0.69314718055994530942f;
    __device__ __forceinline__ uint4 ptx_ldg128_cs(const void* p) {
        uint4 v;
        asm volatile("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) :
                "memory");
        return v;
    }
    __device__ __forceinline__ void ptx_stg128_cs(void* p, uint4 v) {
        asm volatile("st.global.cs.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) :
                "memory");
    }
    __device__ __forceinline__ void ptx_stg128(void* p, uint4 v) {
        asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) :
                "memory");
    }
    __device__ __forceinline__ float2 bf2_f2(uint32_t u) {
        return __bfloat1622float2(__nv_bfloat162(__ushort_as_bfloat16(u & 0xFFFFu), __ushort_as_bfloat16(u >> 16)));
    }
    __device__ __forceinline__ uint32_t f2_bf2(float a, float b) {
        return uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(a))) | (uint32_t(__bfloat16_as_ushort(
                __float2bfloat16_rn(b))) << 16);
    }
__device__ __forceinline__ float ptx_ex2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float ptx_exp(float x) {
    return ptx_ex2(x * PTX_LOG2E);
}
__device__ __forceinline__ float ptx_tanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float ptx_rcp(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float ptx_rcp_rn(float x) {
    float r;
    asm("rcp.rn.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float ptx_sigmoid(float x) {
    return ptx_rcp(1.0f + ptx_exp(-x));
}
__device__ __forceinline__ uint32_t ptx_retire_cta(uint32_t* ptr) {
    uint32_t old;
    asm volatile("atom.global.gpu.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(ptr) : "memory");
    return old;
}
template <typename T> struct VecTraits;
template <> struct VecTraits<__nv_bfloat16> {
    static constexpr int VEC = 8;
    __device__ __forceinline__ static float to_f32(__nv_bfloat16 v) {
        return __bfloat162float(v);
    }
    __device__ __forceinline__ static __nv_bfloat16 from_f32(float v) {
        return __float2bfloat16_rn(v);
    }
    __device__ __forceinline__ static void unpack(uint4 raw, float out[8]) {
        float2 f0 = bf2_f2(raw.x), f1 = bf2_f2(raw.y), f2 = bf2_f2(raw.z), f3 = bf2_f2(raw.w);
        out[0]=f0.x;
        out[1]=f0.y;
        out[2]=f1.x;
        out[3]=f1.y;
        out[4]=f2.x;
        out[5]=f2.y;
        out[6]=f3.x;
        out[7]=f3.y;
    }
    __device__ __forceinline__ static uint4 pack(const float in[8]) {
        return make_uint4(f2_bf2(in[0], in[1]), f2_bf2(in[2], in[3]), f2_bf2(in[4], in[5]), f2_bf2(in[6], in[7]));
    }
    __device__ __forceinline__ static void load128(const __nv_bfloat16* p, float out[8]) {
        unpack(*reinterpret_cast<const uint4*>(p), out);
    }
__device__ __forceinline__ static void load128_cs(const __nv_bfloat16* p, float out[8]) {
    unpack(ptx_ldg128_cs(p), out);
}
__device__ __forceinline__ static void store128(__nv_bfloat16* p, const float in[8]) {
    *reinterpret_cast<uint4*>(p) = pack(in);
}
__device__ __forceinline__ static void store128_cs(__nv_bfloat16* p, const float in[8]) {
    ptx_stg128_cs(p, pack(in));
}
};
template <> struct VecTraits<float> {
static constexpr int VEC = 4;
__device__ __forceinline__ static float to_f32(float v) {
    return v;
}
__device__ __forceinline__ static float from_f32(float v) {
    return v;
}
__device__ __forceinline__ static void unpack(uint4 r, float out[4]) {
    out[0]=__uint_as_float(r.x);
    out[1]=__uint_as_float(r.y);
    out[2]=__uint_as_float(r.z);
    out[3]=__uint_as_float(r.w);
}
__device__ __forceinline__ static uint4 pack(const float in[4]) {
    return make_uint4(__float_as_uint(in[0]), __float_as_uint(in[1]), __float_as_uint(in[2]), __float_as_uint(in[3]));
}
__device__ __forceinline__ static void load128(const float* p, float out[4]) {
    unpack(*reinterpret_cast<const uint4*>(p), out);
}
__device__ __forceinline__ static void load128_cs(const float* p, float out[4]) {
    unpack(ptx_ldg128_cs(p), out);
}
__device__ __forceinline__ static void store128(float* p, const float in[4]) {
    *reinterpret_cast<uint4*>(p) = pack(in);
}
__device__ __forceinline__ static void store128_cs(float* p, const float in[4]) {
    ptx_stg128_cs(p, pack(in));
}
};
template <typename T> inline T* typed_ptr(torch::Tensor& t);
template <> inline float* typed_ptr<float>(torch::Tensor& t) {
return t.data_ptr<float>();
}
template <> inline __nv_bfloat16* typed_ptr<__nv_bfloat16>(torch::Tensor& t) {
return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>());
}
template <typename T> inline const T* typed_cptr(const torch::Tensor& t);
template <> inline const float* typed_cptr<float>(const torch::Tensor& t) {
return t.data_ptr<float>();
}
template <> inline const __nv_bfloat16* typed_cptr<__nv_bfloat16>(const torch::Tensor& t) {
return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>());
}
inline bool is_aligned_16(const void* p) {
return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}
inline int clamp_grid(int64_t n, int64_t cap) {
    int64_t g = n < cap ? n : cap;
    return g > 1 ? static_cast<int>(g) : 1;
}
__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
return v;
}
__device__ __forceinline__ double warp_reduce_sum_d(double v) {
#pragma unroll
for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
return v;
}
template <int NUM_WARPS> __device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
v = warp_reduce_sum(v);
const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
if (lane == 0) smem[warp] = v;
__syncthreads();
if (warp == 0) {
    float w = warp_reduce_sum((lane < NUM_WARPS) ? smem[lane] : 0.0f);
    if (lane == 0) smem[NUM_WARPS] = w;
}
__syncthreads();
const float res = smem[NUM_WARPS];
__syncthreads();
return res;
}
struct DwWorkspace {
float* partials = nullptr;
uint32_t* retire = nullptr;
size_t cap_floats = 0;
};
static std::unordered_map<uint64_t, DwWorkspace> g_ws;
static std::mutex g_ws_mu;
inline DwWorkspace& ensure_dw_workspace(int dev, cudaStream_t stream, size_t need) {
    std::lock_guard<std::mutex> lk(g_ws_mu);
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(dev)) << 48) ^ static_cast<uint64_t>(
            reinterpret_cast<uintptr_t>(stream));
    DwWorkspace& ws = g_ws[key];
    if (!ws.retire) {
        TORCH_CHECK(cudaMalloc(&ws.retire, sizeof(uint32_t)) == cudaSuccess && cudaMemsetAsync(ws.retire, 0, sizeof(
                uint32_t), stream) == cudaSuccess, "retire alloc failed");
    }
    if (ws.cap_floats < need) {
        if (ws.partials) cudaFree(ws.partials);
        size_t alloc = need < (264u * 16384u) ? (264u * 16384u) : need;
        TORCH_CHECK(cudaMalloc(&ws.partials, alloc * sizeof(float)) == cudaSuccess, "partials alloc failed");
        ws.cap_floats = alloc;
    }
    return ws;
}
template <typename T, int BLOCK_THREADS> __device__ __forceinline__ void reduce_part_to_dw(const float* __restrict__
        part, T* __restrict__ dw, int64_t D) {
    for (int64_t d = threadIdx.x; d < D; d += BLOCK_THREADS) {
        float acc = 0.0f;
        for (int g = 0; g < gridDim.x; ++g) acc += __ldcg(part + static_cast<int64_t>(g) * D + d);
        dw[d] = VecTraits<T>::from_f32(acc);
    }
}
// 1. SMEM-Cached 1-Read RMSNorm (Pure 128-bit LDG/STG)
template <typename T, bool HAS_W, int BLOCK_THREADS> __global__ __launch_bounds__(BLOCK_THREADS, 2) void
        muse_rmsnorm_fwd_kernel(const T* __restrict__ X, const T* __restrict__ W, T* __restrict__ Y, float*
        __restrict__ Rstd, int64_t M, int64_t D, float eps, float offset) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32, VEC = VecTraits<T>::VEC;
    __shared__ float smem[NUM_WARPS + 1];
    __shared__ uint4 s_row[1024];
    const int tid = threadIdx.x;
    const float inv_D = 1.0f / static_cast<float>(D);
    const int64_t D_vec = D / VEC;
    const bool use_sm = (D_vec <= 1024);
    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const T* xr = X + row * D;
        T* yr = Y + row * D;
        float sq = 0.0f;
        for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
            uint4 raw = *reinterpret_cast<const uint4*>(xr + v * VEC);
            if (use_sm) s_row[v] = raw;
            float xv[VEC];
            VecTraits<T>::unpack(raw, xv);
#pragma unroll
for (int i = 0; i < VEC; ++i) sq = fmaf(xv[i], xv[i], sq);
}
const float rstd = rsqrtf(block_reduce_sum<NUM_WARPS>(sq, smem) * inv_D + eps);
if (tid == 0) Rstd[row] = rstd;
for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
float xv[VEC], yv[VEC];
if (use_sm) VecTraits<T>::unpack(s_row[v], xv);
else VecTraits<T>::load128(xr + v * VEC, xv);
if constexpr (HAS_W) {
    float wv[VEC];
    VecTraits<T>::load128(W + v * VEC, wv);
#pragma unroll
for (int i = 0; i < VEC; ++i) yv[i] = (xv[i] * rstd) * (wv[i] + offset); } else {
#pragma unroll
for (int i = 0; i < VEC; ++i) yv[i] = xv[i] * rstd;
}
VecTraits<T>::store128(yr + v * VEC, yv);
}
}
}
template <typename T, bool HAS_W, int BLOCK_THREADS> __global__ __launch_bounds__(BLOCK_THREADS, 2) void
        muse_rmsnorm_bwd_kernel(const T* __restrict__ dY, const T* __restrict__ X, const T* __restrict__ W, const
        float* __restrict__ Rstd, T* __restrict__ dX, T* __restrict__ dW, float* __restrict__ Part, uint32_t*
        __restrict__ Retire, int64_t M, int64_t D, float offset, bool need_dw) {
constexpr int NUM_WARPS = BLOCK_THREADS / 32, VEC = VecTraits<T>::VEC;
__shared__ float smem[NUM_WARPS + 1];
const int tid = threadIdx.x;
const float inv_D = 1.0f / static_cast<float>(D);
const int64_t D_vec = D / VEC;
float* p_dw = (HAS_W && need_dw) ? (Part + static_cast<int64_t>(blockIdx.x) * D) : nullptr;
if constexpr (HAS_W) {
if (need_dw) {
for (int64_t d = tid; d < D; d += BLOCK_THREADS) p_dw[d] = 0.0f;
__syncthreads();
}
}
for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
    const T* dyr = dY + row * D;
    const T* xr = X + row * D;
    T* dxr = dX + row * D;
    const float rstd = Rstd[row];
    float dot = 0.0f;
    for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
        float dyv[VEC], xv[VEC];
        VecTraits<T>::load128(dyr + v * VEC, dyv);
        VecTraits<T>::load128(xr + v * VEC, xv);
        if constexpr (HAS_W) {
            float wv[VEC];
            VecTraits<T>::load128(W + v * VEC, wv);
#pragma unroll
for (int i = 0; i < VEC; ++i) dot = fmaf(dyv[i] * (wv[i] + offset), xv[i] * rstd, dot); } else {
#pragma unroll
for (int i = 0; i < VEC; ++i) dot = fmaf(dyv[i], xv[i] * rstd, dot);
}
}
const float c1 = block_reduce_sum<NUM_WARPS>(dot, smem) * inv_D;
for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
const int64_t base = v * VEC;
float dyv[VEC], xv[VEC], dxv[VEC];
VecTraits<T>::load128(dyr + base, dyv);
VecTraits<T>::load128(xr + base, xv);
if constexpr (HAS_W) {
float wv[VEC];
VecTraits<T>::load128(W + base, wv);
#pragma unroll
for (int i = 0; i < VEC; ++i) {
    const float xh = xv[i] * rstd;
    dxv[i] = rstd * fmaf(-xh, c1, dyv[i] * (wv[i] + offset));
    if (need_dw) p_dw[base + i] += dyv[i] * xh;
}
}
else {
#pragma unroll
for (int i = 0; i < VEC; ++i) dxv[i] = rstd * fmaf(-(xv[i] * rstd), c1, dyv[i]);
}
VecTraits<T>::store128(dxr + base, dxv);
}
}
if constexpr (HAS_W) {
if (need_dw) {
__shared__ bool is_last;
__syncthreads();
__threadfence();
if (tid == 0) is_last = (ptx_retire_cta(Retire) == static_cast<uint32_t>(gridDim.x - 1));
__syncthreads();
if (is_last) {
reduce_part_to_dw<T, BLOCK_THREADS>(Part, dW, D);
__syncthreads();
if (tid == 0) *Retire = 0u;
}
}
}
}
// 2. SMEM-Cached Fused Post-Norm + Residual (+ Optional Next Pre-Norm, Pure 128-bit LDG/STG)
template <typename T, bool HAS_PRE, int BLOCK_THREADS> __global__ __launch_bounds__(BLOCK_THREADS, 2) void
        muse_post_pre_fwd_kernel(const T* __restrict__ Sub, const T* __restrict__ Res, const T* __restrict__ Wp, const
        T* __restrict__ Wq, T* __restrict__ Hn, T* __restrict__ Yp, float* __restrict__ Rp, float* __restrict__ Rq,
        int64_t M, int64_t D, float ep, float eq, float offset) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32, VEC = VecTraits<T>::VEC;
    __shared__ float smem[NUM_WARPS + 1];
    __shared__ uint4 s_row[1024];
    const int tid = threadIdx.x;
    const float inv_D = 1.0f / static_cast<float>(D);
    const int64_t D_vec = D / VEC;
    const bool use_sm = (D_vec <= 1024);
    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const T* sr = Sub + row * D;
        const T* rr = Res + row * D;
        T* hr = Hn + row * D;
        T* yr = HAS_PRE ? (Yp + row * D) : nullptr;
        float sq_p = 0.0f;
        for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
            uint4 raw = *reinterpret_cast<const uint4*>(sr + v * VEC);
            if (use_sm) s_row[v] = raw;
            float sv[VEC];
            VecTraits<T>::unpack(raw, sv);
#pragma unroll
for (int i = 0; i < VEC; ++i) sq_p = fmaf(sv[i], sv[i], sq_p);
}
const float rp = rsqrtf(block_reduce_sum<NUM_WARPS>(sq_p, smem) * inv_D + ep);
if (tid == 0) Rp[row] = rp;
float sq_q = 0.0f;
for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
const int64_t b = v * VEC;
float sv[VEC], rv[VEC], wpv[VEC], hv[VEC];
if (use_sm) VecTraits<T>::unpack(s_row[v], sv);
else VecTraits<T>::load128(sr + b, sv);
VecTraits<T>::load128(rr + b, rv);
VecTraits<T>::load128(Wp + b, wpv);
#pragma unroll
for (int i = 0; i < VEC; ++i) {
    const float pn = VecTraits<T>::to_f32(VecTraits<T>::from_f32((sv[i] * rp) * (wpv[i] + offset)));
    const float h_r = VecTraits<T>::to_f32(VecTraits<T>::from_f32(rv[i] + pn));
    hv[i] = h_r;
    if constexpr (HAS_PRE) sq_q = fmaf(h_r, h_r, sq_q);
}
uint4 hp = VecTraits<T>::pack(hv);
*reinterpret_cast<uint4*>(hr + b) = hp;
if constexpr (HAS_PRE) {
    if (use_sm) s_row[v] = hp;
}
}
if constexpr (HAS_PRE) {
const float rq = rsqrtf(block_reduce_sum<NUM_WARPS>(sq_q, smem) * inv_D + eq);
if (tid == 0) Rq[row] = rq;
for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
    const int64_t b = v * VEC;
    float hv[VEC], wqv[VEC], yv[VEC];
    if (use_sm) VecTraits<T>::unpack(s_row[v], hv);
    else VecTraits<T>::load128(hr + b, hv);
    VecTraits<T>::load128(Wq + b, wqv);
#pragma unroll
for (int i = 0; i < VEC; ++i) yv[i] = (hv[i] * rq) * (wqv[i] + offset);
VecTraits<T>::store128(yr + b, yv);
}
}
}
}
template <typename T, bool HAS_PRE, int BLOCK_THREADS> __global__ __launch_bounds__(BLOCK_THREADS, 2) void
        muse_post_pre_bwd_kernel(const T* __restrict__ dHn, const T* __restrict__ dYp, const T* __restrict__ Sub, const
        T* __restrict__ Hn, const T* __restrict__ Wp, const T* __restrict__ Wq, const float* __restrict__ Rp, const
        float* __restrict__ Rq, T* __restrict__ dRes, T* __restrict__ dSub, T* __restrict__ dWp, T* __restrict__ dWq,
        float* __restrict__ Part, uint32_t* __restrict__ Retire, int64_t M, int64_t D, float offset, bool need_wp, bool
        need_wq) {
constexpr int NUM_WARPS = BLOCK_THREADS / 32, VEC = VecTraits<T>::VEC;
__shared__ float smem[NUM_WARPS + 1];
__shared__ uint4 s_row[1024];
const int tid = threadIdx.x;
const float inv_D = 1.0f / static_cast<float>(D);
const int64_t D_vec = D / VEC, grid_stride = static_cast<int64_t>(gridDim.x) * D;
const bool use_sm = (D_vec <= 1024);
float* p_wp = need_wp ? (Part + static_cast<int64_t>(blockIdx.x) * D) : nullptr;
float* p_wq = (HAS_PRE && need_wq) ? (Part + grid_stride + static_cast<int64_t>(blockIdx.x) * D) : nullptr;
if (need_wp) for (int64_t d = tid; d < D; d += BLOCK_THREADS) p_wp[d] = 0.0f;
if constexpr (HAS_PRE) {
    if (need_wq) for (int64_t d = tid; d < D; d += BLOCK_THREADS) p_wq[d] = 0.0f;
}
if (need_wp || (HAS_PRE && need_wq)) __syncthreads();
for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
    const T* dhr = dHn + row * D;
    const T* dyr = HAS_PRE ? (dYp + row * D) : nullptr;
    const T* sr = Sub + row * D;
    const T* hr = Hn + row * D;
    T* drr = dRes + row * D;
    T* dsr = dSub + row * D;
    const float rp = Rp[row], rq = HAS_PRE ? Rq[row] : 0.0f;
    float c_pre = 0.0f;
if constexpr (HAS_PRE) {
    float dot_q = 0.0f;
    for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
        const int64_t b = v * VEC;
        float dyv[VEC], hv[VEC], wqv[VEC];
        VecTraits<T>::load128(dyr + b, dyv);
        VecTraits<T>::load128(hr + b, hv);
        VecTraits<T>::load128(Wq + b, wqv);
#pragma unroll
for (int i = 0; i < VEC; ++i) dot_q = fmaf(dyv[i] * (wqv[i] + offset), hv[i] * rq, dot_q);
}
c_pre = block_reduce_sum<NUM_WARPS>(dot_q, smem) * inv_D;
}
float dot_p = 0.0f;
for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
const int64_t b = v * VEC;
float dhv[VEC], sv[VEC], wpv[VEC], drv[VEC];
VecTraits<T>::load128(dhr + b, dhv);
VecTraits<T>::load128(sr + b, sv);
VecTraits<T>::load128(Wp + b, wpv);
if constexpr (HAS_PRE) {
float dyv[VEC], hv[VEC], wqv[VEC];
VecTraits<T>::load128(dyr + b, dyv);
VecTraits<T>::load128(hr + b, hv);
VecTraits<T>::load128(Wq + b, wqv);
#pragma unroll
for (int i = 0; i < VEC; ++i) {
    const float hh = hv[i] * rq, dr = dhv[i] + rq * fmaf(-hh, c_pre, dyv[i] * (wqv[i] + offset));
    drv[i] = dr;
    dot_p = fmaf(dr * (wpv[i] + offset), sv[i] * rp, dot_p);
    if (need_wq) p_wq[b + i] += dyv[i] * hh;
}
}
else {
#pragma unroll
for (int i = 0; i < VEC; ++i) {
    drv[i] = dhv[i];
    dot_p = fmaf(dhv[i] * (wpv[i] + offset), sv[i] * rp, dot_p);
}
}
uint4 drp = VecTraits<T>::pack(drv);
*reinterpret_cast<uint4*>(drr + b) = drp;
if (use_sm) s_row[v] = drp;
}
const float c_post = block_reduce_sum<NUM_WARPS>(dot_p, smem) * inv_D;
for (int64_t v = tid; v < D_vec; v += BLOCK_THREADS) {
const int64_t b = v * VEC;
float drv[VEC], sv[VEC], wpv[VEC], dsv[VEC];
if (use_sm) VecTraits<T>::unpack(s_row[v], drv);
else VecTraits<T>::load128(drr + b, drv);
VecTraits<T>::load128(sr + b, sv);
VecTraits<T>::load128(Wp + b, wpv);
#pragma unroll
for (int i = 0; i < VEC; ++i) {
    const float sh = sv[i] * rp;
    dsv[i] = rp * fmaf(-sh, c_post, drv[i] * (wpv[i] + offset));
    if (need_wp) p_wp[b + i] += drv[i] * sh;
}
VecTraits<T>::store128(dsr + b, dsv);
}
}
if (need_wp || (HAS_PRE && need_wq)) {
__shared__ bool is_last;
__syncthreads();
__threadfence();
if (tid == 0) is_last = (ptx_retire_cta(Retire) == static_cast<uint32_t>(gridDim.x - 1));
__syncthreads();
if (is_last) {
if (need_wp) reduce_part_to_dw<T, BLOCK_THREADS>(Part, dWp, D);
if constexpr (HAS_PRE) {
    if (need_wq) reduce_part_to_dw<T, BLOCK_THREADS>(Part + grid_stride, dWq, D);
}
__syncthreads();
if (tid == 0) *Retire = 0u;
}
}
}
// 3. Register-Cached 1-Pass QK-Norm + Optional RoPE + Optional V-Copy -> Coalesced BSHD
template <typename T, bool HAS_ROPE, bool HAS_V> __global__ __launch_bounds__(128, 4) void
        muse_qknorm_rope_fwd_kernel(const T* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ V, const T*
        __restrict__ Cos, const T* __restrict__ Sin, T* __restrict__ Qo, T* __restrict__ Ko, T* __restrict__ Vo, float*
        __restrict__ Rq, float* __restrict__ Rk, int64_t B, int64_t S, int64_t Hq, int64_t Hkv, int64_t D, int64_t qsb,
        int64_t qss, int64_t qsh, int64_t ksb, int64_t kss, int64_t ksh, int64_t vsb, int64_t vss, int64_t vsh, int64_t
        csb, int64_t css, float eps, float qk_scale) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t tq = B * S * Hq, tk = B * S * Hkv, tqk = tq + tk, tall = HAS_V ? (tqk + tk) : tqk, wg =
            static_cast<int64_t>(gridDim.x) * 4, half_D = D >> 1;
    const float inv_D = 1.0f / static_cast<float>(D);
    for (int64_t wid = static_cast<int64_t>(blockIdx.x) * 4 + warp; wid < tall; wid += wg) {
if constexpr (HAS_V) {
    if (wid >= tqk) {
        const int64_t vid = wid - tqk, h = vid % Hkv, bs = vid / Hkv, s = bs % S, b = bs / S;
        const T* vs = V + b * vsb + s * vss + h * vsh;
        T* vd = Vo + vid * D;
        constexpr int VEC = VecTraits<T>::VEC;
        if ((D % VEC == 0) && (((reinterpret_cast<uintptr_t>(vs) | reinterpret_cast<uintptr_t>(vd)) & 15u) == 0u)) {
            for (int64_t vc = lane; vc < D / VEC; vc += 32) reinterpret_cast<uint4*>(vd)[vc] = reinterpret_cast<const
                    uint4*>(vs)[vc];
        }
        else {
            for (int64_t d = lane; d < D; d += 32) vd[d] = vs[d];
        }
        continue;
    }
}
const bool is_q = wid < tq;
const int64_t lid = is_q ? wid : (wid - tq), Hc = is_q ? Hq : Hkv, h = lid % Hc, bs = lid / Hc, s = bs % S, b = bs / S;
const T* src = is_q ? (Q + b * qsb + s * qss + h * qsh) : (K + b * ksb + s * kss + h * ksh);
T* dst = (is_q ? Qo : Ko) + lid * D;
const float scale = is_q ? qk_scale : 1.0f;
float sq = 0.0f;
for (int64_t d = lane; d < D; d += 32) {
    float xv = VecTraits<T>::to_f32(src[d]);
    sq = fmaf(xv, xv, sq);
}
const float rstd = rsqrtf(warp_reduce_sum(sq) * inv_D + eps);
if (lane == 0) (is_q ? Rq : Rk)[lid] = rstd;
if constexpr (HAS_ROPE) {
    const T* cr = Cos + b * csb + s * css;
    const T* sr = Sin + b * csb + s * css;
    for (int64_t j = lane; j < half_D; j += 32) {
        float n0 = VecTraits<T>::to_f32(VecTraits<T>::from_f32(VecTraits<T>::to_f32(src[j]) * rstd)) * scale, n1 =
                VecTraits<T>::to_f32(VecTraits<T>::from_f32(VecTraits<T>::to_f32(src[j + half_D]) * rstd)) * scale, c =
                VecTraits<T>::to_f32(cr[j]), sn = VecTraits<T>::to_f32(sr[j]);
        dst[j] = VecTraits<T>::from_f32(fmaf(n0, c, -n1 * sn));
        dst[j + half_D] = VecTraits<T>::from_f32(fmaf(n0, sn, n1 * c));
    }
}
else {
    for (int64_t d = lane; d < D; d += 32) dst[d] = VecTraits<T>::from_f32(VecTraits<T>::to_f32(
            VecTraits<T>::from_f32(VecTraits<T>::to_f32(src[d]) * rstd)) * scale);
}
}
}
template <typename T, bool HAS_ROPE> __global__ __launch_bounds__(128, 4) void muse_qknorm_rope_bwd_kernel(const T*
        __restrict__ dQo, const T* __restrict__ dKo, const T* __restrict__ Qi, const T* __restrict__ Ki, const float*
        __restrict__ Rq, const float* __restrict__ Rk, const T* __restrict__ Cos, const T* __restrict__ Sin, T*
        __restrict__ dQi, T* __restrict__ dKi, int64_t B, int64_t S, int64_t Hq, int64_t Hkv, int64_t D, int64_t qsb,
        int64_t qss, int64_t qsh, int64_t ksb, int64_t kss, int64_t ksh, int64_t csb, int64_t css, float qk_scale) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t tq = B * S * Hq, tall = tq + B * S * Hkv, wg = static_cast<int64_t>(gridDim.x) * 4, half_D = D >> 1;
    const float inv_D = 1.0f / static_cast<float>(D);
for (int64_t wid = static_cast<int64_t>(blockIdx.x) * 4 + warp; wid < tall; wid += wg) {
    const bool is_q = wid < tq;
    const int64_t lid = is_q ? wid : (wid - tq), Hc = is_q ? Hq : Hkv, h = lid % Hc, bs = lid / Hc, s = bs % S, b = bs
            / S;
    const T* dy = (is_q ? dQo : dKo) + lid * D;
    const T* xs = is_q ? (Qi + b * qsb + s * qss + h * qsh) : (Ki + b * ksb + s * kss + h * ksh);
    T* dx = (is_q ? dQi : dKi) + lid * D;
    const float rstd = (is_q ? Rq : Rk)[lid], scale = is_q ? qk_scale : 1.0f;
float dot = 0.0f;
if constexpr (HAS_ROPE) {
    const T* cr = Cos + b * csb + s * css;
    const T* sr = Sin + b * csb + s * css;
    for (int64_t j = lane; j < half_D; j += 32) {
        float d0 = VecTraits<T>::to_f32(dy[j]), d1 = VecTraits<T>::to_f32(dy[j + half_D]), c = VecTraits<T>::to_f32(
                cr[j]), sn = VecTraits<T>::to_f32(sr[j]);
        dot = fmaf(fmaf(d0, c, d1 * sn) * scale, VecTraits<T>::to_f32(xs[j]) * rstd, dot);
        dot = fmaf(fmaf(-d0, sn, d1 * c) * scale, VecTraits<T>::to_f32(xs[j + half_D]) * rstd, dot);
    }
    const float c1 = warp_reduce_sum(dot) * inv_D;
    for (int64_t j = lane; j < half_D; j += 32) {
        float d0 = VecTraits<T>::to_f32(dy[j]), d1 = VecTraits<T>::to_f32(dy[j + half_D]), c = VecTraits<T>::to_f32(
                cr[j]), sn = VecTraits<T>::to_f32(sr[j]);
        dx[j] = VecTraits<T>::from_f32(rstd * fmaf(-(VecTraits<T>::to_f32(xs[j]) * rstd), c1, fmaf(d0, c, d1 * sn) *
                scale));
        dx[j + half_D] = VecTraits<T>::from_f32(rstd * fmaf(-(VecTraits<T>::to_f32(xs[j + half_D]) * rstd), c1, fmaf(
                -d0, sn, d1 * c) * scale));
    }
}
else {
    for (int64_t d = lane; d < D; d += 32) dot = fmaf(VecTraits<T>::to_f32(dy[d]) * scale, VecTraits<T>::to_f32(xs[d])
            * rstd, dot);
    const float c1 = warp_reduce_sum(dot) * inv_D;
    for (int64_t d = lane; d < D; d += 32) dx[d] = VecTraits<T>::from_f32(rstd * fmaf(-(VecTraits<T>::to_f32(xs[d]) *
            rstd), c1, VecTraits<T>::to_f32(dy[d]) * scale));
}
}
}
// 3b. Vectorized uint4 (LDG.E.128/STG.E.128) 8-Thread/Head D=128 BF16 Fast Path for QK-Norm+RoPE+V
template <bool HAS_ROPE, bool HAS_V> __global__ __launch_bounds__(128, 4) void muse_qknorm_rope_fwd_d128_u4_k(const
        __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V, const
        __nv_bfloat16* __restrict__ Cos, const __nv_bfloat16* __restrict__ Sin, __nv_bfloat16* __restrict__ Qo,
        __nv_bfloat16* __restrict__ Ko, __nv_bfloat16* __restrict__ Vo, float* __restrict__ Rq, float* __restrict__ Rk,
        int64_t B, int64_t S, int64_t Hq, int64_t Hkv, int64_t qsb, int64_t qss, int64_t qsh, int64_t ksb, int64_t kss,
        int64_t ksh, int64_t vsb, int64_t vss, int64_t vsh, int64_t csb, int64_t css, float eps, float qk_scale) {
    const int lane8 = threadIdx.x & 7, slot = threadIdx.x >> 3;
    const int64_t tq = B * S * Hq, tk = B * S * Hkv, tqk = tq + tk, tall = HAS_V ? (tqk + tk) : tqk, hg =
            static_cast<int64_t>(gridDim.x) * 16;
    for (int64_t hid = static_cast<int64_t>(blockIdx.x) * 16 + slot; hid < tall; hid += hg) {
if constexpr (HAS_V) {
    if (hid >= tqk) {
        const int64_t vid = hid - tqk, h = vid % Hkv, bs = vid / Hkv, s = bs % S, b = bs / S;
        const uint4* vs = reinterpret_cast<const uint4*>(V + b * vsb + s * vss + h * vsh);
        uint4* vd = reinterpret_cast<uint4*>(Vo + vid * 128);
        vd[lane8] = vs[lane8];
        vd[lane8 + 8] = vs[lane8 + 8];
        continue;
    }
}
const bool is_q = hid < tq;
const int64_t lid = is_q ? hid : (hid - tq), Hc = is_q ? Hq : Hkv, h = lid % Hc, bs = lid / Hc, s = bs % S, b = bs / S;
const __nv_bfloat16* src = is_q ? (Q + b * qsb + s * qss + h * qsh) : (K + b * ksb + s * kss + h * ksh);
__nv_bfloat16* dst = (is_q ? Qo : Ko) + lid * 128;
const float scale = is_q ? qk_scale : 1.0f;
float a[8], bv[8];
VecTraits<__nv_bfloat16>::load128(src + lane8 * 8, a);
VecTraits<__nv_bfloat16>::load128(src + 64 + lane8 * 8, bv);
float sq = 0.0f;
#pragma unroll
for (int i = 0; i < 8; ++i) sq = fmaf(a[i], a[i], fmaf(bv[i], bv[i], sq));
sq += __shfl_xor_sync(0xffffffffu, sq, 4);
sq += __shfl_xor_sync(0xffffffffu, sq, 2);
sq += __shfl_xor_sync(0xffffffffu, sq, 1);
const float rstd = rsqrtf(sq * (1.0f / 128.0f) + eps);
if (lane8 == 0) (is_q ? Rq : Rk)[lid] = rstd;
float o0[8], o1[8];
if constexpr (HAS_ROPE) {
    float cv[8], sv[8];
    VecTraits<__nv_bfloat16>::load128(Cos + b * csb + s * css + lane8 * 8, cv);
    VecTraits<__nv_bfloat16>::load128(Sin + b * csb + s * css + lane8 * 8, sv);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    const float n0 = __bfloat162float(__float2bfloat16_rn(a[i] * rstd)) * scale, n1 = __bfloat162float(
            __float2bfloat16_rn(bv[i] * rstd)) * scale;
    o0[i] = fmaf(n0, cv[i], -n1 * sv[i]);
    o1[i] = fmaf(n0, sv[i], n1 * cv[i]);
}
}
else {
#pragma unroll
for (int i = 0; i < 8; ++i) {
    o0[i] = __bfloat162float(__float2bfloat16_rn(a[i] * rstd)) * scale;
    o1[i] = __bfloat162float(__float2bfloat16_rn(bv[i] * rstd)) * scale;
}
}
VecTraits<__nv_bfloat16>::store128(dst + lane8 * 8, o0);
VecTraits<__nv_bfloat16>::store128(dst + 64 + lane8 * 8, o1);
}
}
template <bool HAS_ROPE> __global__ __launch_bounds__(128, 4) void muse_qknorm_rope_bwd_d128_u4_k(const __nv_bfloat16*
        __restrict__ dQo, const __nv_bfloat16* __restrict__ dKo, const __nv_bfloat16* __restrict__ Qi, const
        __nv_bfloat16* __restrict__ Ki, const float* __restrict__ Rq, const float* __restrict__ Rk, const
        __nv_bfloat16* __restrict__ Cos, const __nv_bfloat16* __restrict__ Sin, __nv_bfloat16* __restrict__ dQi,
        __nv_bfloat16* __restrict__ dKi, int64_t B, int64_t S, int64_t Hq, int64_t Hkv, int64_t qsb, int64_t qss,
        int64_t qsh, int64_t ksb, int64_t kss, int64_t ksh, int64_t csb, int64_t css, float qk_scale) {
    const int lane8 = threadIdx.x & 7, slot = threadIdx.x >> 3;
    const int64_t tq = B * S * Hq, tall = tq + B * S * Hkv, hg = static_cast<int64_t>(gridDim.x) * 16;
    for (int64_t hid = static_cast<int64_t>(blockIdx.x) * 16 + slot; hid < tall; hid += hg) {
        const bool is_q = hid < tq;
        const int64_t lid = is_q ? hid : (hid - tq), Hc = is_q ? Hq : Hkv, h = lid % Hc, bs = lid / Hc, s = bs % S, b =
                bs / S;
        const __nv_bfloat16* dy = (is_q ? dQo : dKo) + lid * 128;
        const __nv_bfloat16* xs = is_q ? (Qi + b * qsb + s * qss + h * qsh) : (Ki + b * ksb + s * kss + h * ksh);
        __nv_bfloat16* dx = (is_q ? dQi : dKi) + lid * 128;
        const float rstd = (is_q ? Rq : Rk)[lid], scale = is_q ? qk_scale : 1.0f;
        float d0[8], d1[8], x0[8], x1[8], g0[8], g1[8];
        VecTraits<__nv_bfloat16>::load128(dy + lane8 * 8, d0);
        VecTraits<__nv_bfloat16>::load128(dy + 64 + lane8 * 8, d1);
        VecTraits<__nv_bfloat16>::load128(xs + lane8 * 8, x0);
        VecTraits<__nv_bfloat16>::load128(xs + 64 + lane8 * 8, x1);
        if constexpr (HAS_ROPE) {
            float cv[8], sv[8];
            VecTraits<__nv_bfloat16>::load128(Cos + b * csb + s * css + lane8 * 8, cv);
            VecTraits<__nv_bfloat16>::load128(Sin + b * csb + s * css + lane8 * 8, sv);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    g0[i] = fmaf(d0[i], cv[i], d1[i] * sv[i]) * scale;
    g1[i] = fmaf(-d0[i], sv[i], d1[i] * cv[i]) * scale;
}
}
else {
#pragma unroll
for (int i = 0; i < 8; ++i) { g0[i] = d0[i] * scale; g1[i] = d1[i] * scale; } } float dot = 0.0f;
#pragma unroll
for (int i = 0; i < 8; ++i) dot = fmaf(g0[i], x0[i] * rstd, fmaf(g1[i], x1[i] * rstd, dot));
dot += __shfl_xor_sync(0xffffffffu, dot, 4);
dot += __shfl_xor_sync(0xffffffffu, dot, 2);
dot += __shfl_xor_sync(0xffffffffu, dot, 1);
const float c1 = dot * (1.0f / 128.0f);
float o0[8], o1[8];
#pragma unroll
for (int i = 0; i < 8; ++i) {
    o0[i] = rstd * fmaf(-(x0[i] * rstd), c1, g0[i]);
    o1[i] = rstd * fmaf(-(x1[i] * rstd), c1, g1[i]);
}
VecTraits<__nv_bfloat16>::store128(dx + lane8 * 8, o0);
VecTraits<__nv_bfloat16>::store128(dx + 64 + lane8 * 8, o1);
}
}
// 4. Pure 128-bit Strided Gated Attention Multiply, Packed SwiGLU, & Masked Scale Add
template <typename T> __device__ __forceinline__ uint64_t load_mask_vec(const uint8_t* mp) {
    if constexpr (VecTraits<T>::VEC == 8) return *reinterpret_cast<const uint64_t*>(mp);
    else return static_cast<uint64_t>(*reinterpret_cast<const uint32_t*>(mp));
}
template <typename T> __global__ __launch_bounds__(256, 4) void muse_gate_mul_fwd_kernel(const T* __restrict__ A, const
        T* __restrict__ G, T* __restrict__ Out, int64_t rows, int64_t D, int64_t gs0) {
    constexpr int VEC = VecTraits<T>::VEC;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x, tid = static_cast<int64_t>(blockIdx.x) *
            blockDim.x + threadIdx.x, Dv = D / VEC, tot = rows * Dv;
    for (int64_t idx = tid; idx < tot; idx += stride) {
        const int64_t r = idx / Dv, c = (idx - r * Dv) * VEC;
        float av[VEC], gv[VEC], ov[VEC];
        VecTraits<T>::load128(A + r * D + c, av);
        VecTraits<T>::load128(G + r * gs0 + c, gv);
#pragma unroll
for (int i = 0; i < VEC; ++i) ov[i] = av[i] * ptx_sigmoid(gv[i]);
VecTraits<T>::store128(Out + r * D + c, ov);
}
}
template <typename T, bool WRITE_H> __global__ __launch_bounds__(256, 4) void muse_gate_mul_bwd_kernel(const T*
        __restrict__ dOut, const T* __restrict__ A, const T* __restrict__ G, T* __restrict__ dA, T* __restrict__ dG, T*
        __restrict__ Hout, const uint8_t* __restrict__ Mask, float inv_k, int64_t rows, int64_t D, int64_t gs0) {
constexpr int VEC = VecTraits<T>::VEC;
const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x, tid = static_cast<int64_t>(blockIdx.x) *
        blockDim.x + threadIdx.x, Dv = D / VEC, tot = rows * Dv;
for (int64_t idx = tid; idx < tot; idx += stride) {
const int64_t r = idx / Dv, c = (idx - r * Dv) * VEC;
float dov[VEC], av[VEC], gv[VEC], dav[VEC], dgv[VEC], hv[VEC];
VecTraits<T>::load128(dOut + r * D + c, dov);
VecTraits<T>::load128(A + r * D + c, av);
VecTraits<T>::load128(G + r * gs0 + c, gv);
const bool hm = WRITE_H && (Mask != nullptr);
const uint64_t mv = hm ? load_mask_vec<T>(Mask + r * D + c) : 0ull;
#pragma unroll
for (int i = 0; i < VEC; ++i) {
    const float s = ptx_sigmoid(gv[i]);
    dav[i] = dov[i] * s;
    dgv[i] = dov[i] * av[i] * s * (1.0f - s);
    if constexpr (WRITE_H) {
        const float h0 = av[i] * s;
        hv[i] = hm ? (((mv >> (i * 8)) & 0xFFu) ? (h0 * inv_k) : 0.0f) : h0;
    }
}
VecTraits<T>::store128(dA + r * D + c, dav);
VecTraits<T>::store128(dG + r * D + c, dgv);
if constexpr (WRITE_H) VecTraits<T>::store128(Hout + r * D + c, hv);
}
}
template <typename T> __global__ __launch_bounds__(256, 4) void muse_packed_swiglu_fwd_kernel(const T* __restrict__ GU,
        T* __restrict__ Out, int64_t rows, int64_t M) {
constexpr int VEC = VecTraits<T>::VEC;
const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x, tid = static_cast<int64_t>(blockIdx.x) *
        blockDim.x + threadIdx.x, Mv = M / VEC, tot = rows * Mv;
for (int64_t idx = tid; idx < tot; idx += stride) {
const int64_t r = idx / Mv, c = (idx - r * Mv) * VEC;
float gv[VEC], uv[VEC], ov[VEC];
VecTraits<T>::load128(GU + r * (2 * M) + c, gv);
VecTraits<T>::load128(GU + r * (2 * M) + M + c, uv);
#pragma unroll
for (int i = 0; i < VEC; ++i) ov[i] = gv[i] * ptx_sigmoid(gv[i]) * uv[i];
VecTraits<T>::store128(Out + r * M + c, ov);
}
}
template <typename T, bool WRITE_H> __global__ __launch_bounds__(256, 4) void muse_packed_swiglu_bwd_kernel(const T*
        __restrict__ dOut, const T* __restrict__ GU, T* __restrict__ dGU, T* __restrict__ Hout, const uint8_t*
        __restrict__ Mask, float inv_k, int64_t rows, int64_t M) {
constexpr int VEC = VecTraits<T>::VEC;
const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x, tid = static_cast<int64_t>(blockIdx.x) *
        blockDim.x + threadIdx.x, Mv = M / VEC, tot = rows * Mv;
for (int64_t idx = tid; idx < tot; idx += stride) {
const int64_t r = idx / Mv, c = (idx - r * Mv) * VEC;
float dov[VEC], gv[VEC], uv[VEC], dgv[VEC], duv[VEC], hv[VEC];
VecTraits<T>::load128(dOut + r * M + c, dov);
VecTraits<T>::load128(GU + r * (2 * M) + c, gv);
VecTraits<T>::load128(GU + r * (2 * M) + M + c, uv);
const bool hm = WRITE_H && (Mask != nullptr);
const uint64_t mv = hm ? load_mask_vec<T>(Mask + r * M + c) : 0ull;
#pragma unroll
for (int i = 0; i < VEC; ++i) {
    const float s = ptx_sigmoid(gv[i]), silu = gv[i] * s;
    dgv[i] = dov[i] * uv[i] * s * fmaf(gv[i], 1.0f - s, 1.0f);
    duv[i] = dov[i] * silu;
    if constexpr (WRITE_H) {
        const float h0 = silu * uv[i];
        hv[i] = hm ? (((mv >> (i * 8)) & 0xFFu) ? (h0 * inv_k) : 0.0f) : h0;
    }
}
VecTraits<T>::store128(dGU + r * (2 * M) + c, dgv);
VecTraits<T>::store128(dGU + r * (2 * M) + M + c, duv);
if constexpr (WRITE_H) VecTraits<T>::store128(Hout + r * M + c, hv);
}
}
template <typename T> __global__ __launch_bounds__(256, 4) void muse_add_masked_scale_inplace_k(T* __restrict__ Dst,
        const T* __restrict__ Src, const uint8_t* __restrict__ Mask, int64_t N, float inv_k) {
    constexpr int VEC = VecTraits<T>::VEC;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x, tid = static_cast<int64_t>(blockIdx.x) *
            blockDim.x + threadIdx.x, Nv = N / VEC;
    for (int64_t idx = tid; idx < Nv; idx += stride) {
        const int64_t off = idx * VEC;
        float dv[VEC], sv[VEC];
        VecTraits<T>::load128(Dst + off, dv);
        VecTraits<T>::load128(Src + off, sv);
        const uint64_t mv = load_mask_vec<T>(Mask + off);
#pragma unroll
for (int i = 0; i < VEC; ++i) if ((mv >> (i * 8)) & 0xFFu) dv[i] += sv[i] * inv_k;
VecTraits<T>::store128(Dst + off, dv);
}
}
// 5. Streaming LDG128 Base-2 Online-Softmax Softcap CE In-Place + Token Acc
__device__ __forceinline__ void warp_online_merge2(float& m2, float& s, int32_t& arg) {
#pragma unroll
for (int off = 16; off > 0; off >>= 1) {
    const float om = __shfl_xor_sync(0xffffffffu, m2, off), os = __shfl_xor_sync(0xffffffffu, s, off);
    const int32_t oa = __shfl_xor_sync(0xffffffffu, arg, off);
    if (om > m2) {
        s = (m2 == -INFINITY) ? os : fmaf(s, ptx_ex2(m2 - om), os);
        m2 = om;
        arg = oa;
    }
    else if (om == m2) {
        s += os;
        if (oa < arg) arg = oa;
    }
    else if (om > -INFINITY) {
        s = fmaf(os, ptx_ex2(om - m2), s);
    }
}
}
template <typename T, bool HAS_SOFTCAP, bool WRITE_GRAD> __global__ __launch_bounds__(256, 2) void
        muse_softcap_ce_inplace_kernel(T* __restrict__ Logits, const int64_t* __restrict__ Labels, float* __restrict__
        LossOut, int64_t* __restrict__ ValidOut, int64_t* __restrict__ CorrectOut, int64_t M, int64_t V, int64_t
        ignore_index, float logit_scale, float softcap, float inv_softcap, bool vec128) {
constexpr int NUM_WARPS = 8, VEC = VecTraits<T>::VEC;
__shared__ float smem_max[NUM_WARPS + 1], smem_sum[NUM_WARPS + 1];
__shared__ int32_t smem_arg[NUM_WARPS + 1];
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int64_t V_vec = vec128 ? (V / VEC) : 0;
const float sc_inv = logit_scale * inv_softcap, sc_l2 = softcap * PTX_LOG2E, ls_l2 = logit_scale * PTX_LOG2E;
for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
    const int64_t target = Labels[row];
    T* rp = Logits + row * V;
    if (target == ignore_index || target < 0 || target >= V) {
        if (tid == 0) {
            LossOut[row] = 0.0f;
            ValidOut[row] = 0;
            CorrectOut[row] = 0;
        }
        if constexpr (WRITE_GRAD) {
            float zv[VEC] = {};
            for (int64_t v = tid; v < V_vec; v += 256) VecTraits<T>::store128_cs(rp + v * VEC, zv);
            for (int64_t c = V_vec * VEC + tid; c < V; c += 256) rp[c] = VecTraits<T>::from_f32(0.0f);
        }
        continue;
    }
    float m2 = -INFINITY, s = 0.0f;
    int32_t arg = 0;
    for (int64_t v = tid; v < V_vec; v += 256) {
        float lv[VEC];
        VecTraits<T>::load128_cs(rp + v * VEC, lv);
        const int32_t bc = static_cast<int32_t>(v * VEC);
#pragma unroll
for (int i = 0; i < VEC; ++i) {
    const float z2 = HAS_SOFTCAP ? (sc_l2 * ptx_tanh(lv[i] * sc_inv)) : (lv[i] * ls_l2);
    if (z2 > m2) {
        s = (m2 == -INFINITY) ? 1.0f : fmaf(s, ptx_ex2(m2 - z2), 1.0f);
        m2 = z2;
        arg = bc + i;
    }
    else {
        s += ptx_ex2(z2 - m2);
    }
}
}
for (int64_t c = V_vec * VEC + tid; c < V; c += 256) {
const float v0 = VecTraits<T>::to_f32(rp[c]), z2 = HAS_SOFTCAP ? (sc_l2 * ptx_tanh(v0 * sc_inv)) : (v0 * ls_l2);
if (z2 > m2) {
    s = (m2 == -INFINITY) ? 1.0f : fmaf(s, ptx_ex2(m2 - z2), 1.0f);
    m2 = z2;
    arg = static_cast<int32_t>(c);
}
else {
    s += ptx_ex2(z2 - m2);
}
}
warp_online_merge2(m2, s, arg);
if (lane == 0) {
smem_max[warp] = m2;
smem_sum[warp] = s;
smem_arg[warp] = arg;
}
__syncthreads();
if (warp == 0) {
float bm = (lane < NUM_WARPS) ? smem_max[lane] : -INFINITY, bs = (lane < NUM_WARPS) ? smem_sum[lane] : 0.0f;
int32_t ba = (lane < NUM_WARPS) ? smem_arg[lane] : static_cast<int32_t>(V);
warp_online_merge2(bm, bs, ba);
if (lane == 0) {
    smem_max[NUM_WARPS] = bm;
    smem_sum[NUM_WARPS] = bs;
    smem_arg[NUM_WARPS] = ba;
}
}
__syncthreads();
const float row_max2 = smem_max[NUM_WARPS], sum_exp = smem_sum[NUM_WARPS], inv_sum = ptx_rcp(sum_exp);
const int32_t row_arg = smem_arg[NUM_WARPS];
__syncthreads();
if (tid == 0) {
    const float vt = VecTraits<T>::to_f32(rp[target]);
    LossOut[row] = (row_max2 * PTX_LN2 + logf(sum_exp)) - (HAS_SOFTCAP ? (softcap * ptx_tanh(vt * sc_inv)) : (vt *
            logit_scale));
    ValidOut[row] = 1;
    CorrectOut[row] = (row_arg == static_cast<int32_t>(target)) ? 1 : 0;
}
if constexpr (WRITE_GRAD) {
    for (int64_t v = tid; v < V_vec; v += 256) {
        const int64_t bc = v * VEC;
        float lv[VEC], gv[VEC];
        VecTraits<T>::load128_cs(rp + bc, lv);
#pragma unroll
for (int i = 0; i < VEC; ++i) {
    const float t = HAS_SOFTCAP ? ptx_tanh(lv[i] * sc_inv) : 0.0f, p = ptx_ex2((HAS_SOFTCAP ? (sc_l2 * t) : (lv[i] *
            ls_l2)) - row_max2) * inv_sum, dz = ((bc + i) == target) ? (p - 1.0f) : p;
    gv[i] = HAS_SOFTCAP ? (dz * (1.0f - t * t) * logit_scale) : (dz * logit_scale);
}
VecTraits<T>::store128_cs(rp + bc, gv);
}
for (int64_t c = V_vec * VEC + tid; c < V; c += 256) {
const float v0 = VecTraits<T>::to_f32(rp[c]), t = HAS_SOFTCAP ? ptx_tanh(v0 * sc_inv) : 0.0f, p = ptx_ex2((HAS_SOFTCAP
        ? (sc_l2 * t) : (v0 * ls_l2)) - row_max2) * inv_sum, dz = (c == target) ? (p - 1.0f) : p;
rp[c] = VecTraits<T>::from_f32(HAS_SOFTCAP ? (dz * (1.0f - t * t) * logit_scale) : (dz * logit_scale));
}
}
}
}
// 6. 1-Launch Streaming LDG128 Grad-Norm (256t, Double Accum + Deterministic Last-CTA Reduction)
__global__ __launch_bounds__(256, 2) void muse_grad_norm_sq_k(const int64_t* __restrict__ M, int64_t T, int64_t TB,
        double* __restrict__ Part, uint32_t* __restrict__ Ret, float* __restrict__ Out) {
    __shared__ double sm[8];
    __shared__ int s_last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t rb0 = (TB * int64_t(blockIdx.x)) / int64_t(gridDim.x), rb1 = (TB * int64_t(blockIdx.x + 1)) /
            int64_t(gridDim.x);
    double acc = 0.0;
    if (rb0 < rb1) {
        const int64_t* fb = M + 3 * T;
        int64_t lo = 0, hi = T - 1;
        while (lo < hi) {
            int64_t mid = (lo + hi + 1) >> 1;
            if (fb[mid] <= rb0) lo = mid;
            else hi = mid - 1;
        }
        for (int64_t gb = rb0; gb < rb1; ++gb) {
            while (lo + 1 < T && fb[lo + 1] <= gb) ++lo;
            const int64_t blk = gb - fb[lo], n = M[T + lo], f32 = M[2 * T + lo];
            const uintptr_t base = uintptr_t(M[lo]);
            float s0 = 0.0f;
if (f32) {
    const int64_t off = (blk * 256 + tid) * 4;
    if (off + 4 <= n && !((base + size_t(off) * 4u) & 15u)) {
        uint4 v = ptx_ldg128_cs(reinterpret_cast<const void*>(base + size_t(off) * 4u));
        float a = __uint_as_float(v.x), b = __uint_as_float(v.y), c = __uint_as_float(v.z), d = __uint_as_float(v.w);
        s0 = fmaf(a, a, fmaf(b, b, fmaf(c, c, d * d)));
    }
    else {
        const float* fp = reinterpret_cast<const float*>(base);
        for (int i = 0; i < 4; ++i) if (off + i < n) {
            float x = fp[off + i];
            s0 = fmaf(x, x, s0);
        }
    }
}
else {
    const int64_t off = (blk * 256 + tid) * 8;
    if (off + 8 <= n && !((base + size_t(off) * 2u) & 15u)) {
        uint4 v = ptx_ldg128_cs(reinterpret_cast<const void*>(base + size_t(off) * 2u));
        float2 f0 = bf2_f2(v.x), f1 = bf2_f2(v.y), f2 = bf2_f2(v.z), f3 = bf2_f2(v.w);
        s0 = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, fmaf(f2.x, f2.x, fmaf(f2.y, f2.y,
                fmaf(f3.x, f3.x, f3.y * f3.y)))))));
    }
    else {
        const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(base);
        for (int i = 0; i < 8; ++i) if (off + i < n) {
            float x = __bfloat162float(bp[off + i]);
            s0 = fmaf(x, x, s0);
        }
    }
}
acc += double(s0);
}
}
acc = warp_reduce_sum_d(acc);
if (lane == 0) sm[warp] = acc;
__syncthreads();
if (tid == 0) {
    double s = 0.0;
    for (int w = 0; w < 8; ++w) s += sm[w];
    Part[blockIdx.x] = s;
    __threadfence();
    s_last = (ptx_retire_cta(Ret) == static_cast<uint32_t>(gridDim.x - 1)) ? 1 : 0;
}
__syncthreads();
if (s_last) {
    double d = 0.0;
    for (int b = tid; b < int(gridDim.x); b += 256) d += __ldcg(&Part[b]);
    d = warp_reduce_sum_d(d);
    if (lane == 0) sm[warp] = d;
    __syncthreads();
    if (tid == 0) {
        double s = 0.0;
        for (int w = 0; w < 8; ++w) s += sm[w];
        Out[0] = static_cast<float>(s);
        *Ret = 0u;
    }
}
}
// 7. 1-Launch Hopper PTX AdamWBF16-SR (256t, Bit-Exact Philox4x32-10) + 1-Launch Deferred-Clip AdamW
__device__ __forceinline__ __nv_bfloat16 sr_bf16(float x, uint32_t n16) {
    return __float2bfloat16_rn(__uint_as_float((__float_as_uint(x) + n16) & 0xFFFF0000u));
}
__device__ __forceinline__ void philox4(uint32_t c0, uint32_t k0, uint32_t rv[4]) {
    uint32_t c1 = 0u, c2 = 0u, c3 = 0u, k1 = 0u;
#pragma unroll
for (int r = 0; r < 10; ++r) {
    uint32_t h0 = __umulhi(0xD2511F53u, c0), l0 = 0xD2511F53u * c0, h1 = __umulhi(0xCD9E8D57u, c2), l1 = 0xCD9E8D57u *
            c2;
    c0 = h1 ^ c1 ^ k0;
    c1 = l1;
    c2 = h0 ^ c3 ^ k1;
    c3 = l0;
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
}
rv[0] = c0;
rv[1] = c2;
rv[2] = c1;
rv[3] = c3;
}
template <bool GF32> __device__ __forceinline__ void adamw_sr_lane4(uint32_t& px, uint32_t& py, uint32_t& eax,
        uint32_t& eay, uint32_t& eqx, uint32_t& eqy, const float gf[4], const uint32_t rv[4], bool hgs, float gsc,
        float b1, float b2, float ss, float bc2, float eps, float wdf, float om1, float om2) {
float2 p0 = bf2_f2(px), p1 = bf2_f2(py), ea0 = bf2_f2(eax), ea1 = bf2_f2(eay), eq0 = bf2_f2(eqx), eq1 = bf2_f2(eqy);
float pf[4] = {p0.x, p0.y, p1.x, p1.y}, eaf[4] = {ea0.x, ea0.y, ea1.x, ea1.y}, eqf[4] = {eq0.x, eq0.y, eq1.x, eq1.y};
__nv_bfloat16 eo[4], qo[4], po[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
    float g = gf[i];
    if (hgs) {
        if constexpr (GF32) {
            g *= gsc;
        }
        else {
            g = __bfloat162float(__float2bfloat16_rn(g * gsc));
        }
    }
    float ea = fmaf(om1, g, b1 * eaf[i]), eq = fmaf(om2 * g, g, b2 * eqf[i]);
    eo[i] = __float2bfloat16_rn(ea);
    qo[i] = sr_bf16(eq, rv[i] >> 16);
    po[i] = sr_bf16(pf[i] * wdf - ss * ea / (sqrtf(eq) / bc2 + eps), rv[i] & 0xFFFFu);
}
eax = uint32_t(__bfloat16_as_ushort(eo[0])) | (uint32_t(__bfloat16_as_ushort(eo[1])) << 16);
eay = uint32_t(__bfloat16_as_ushort(eo[2])) | (uint32_t(__bfloat16_as_ushort(eo[3])) << 16);
eqx = uint32_t(__bfloat16_as_ushort(qo[0])) | (uint32_t(__bfloat16_as_ushort(qo[1])) << 16);
eqy = uint32_t(__bfloat16_as_ushort(qo[2])) | (uint32_t(__bfloat16_as_ushort(qo[3])) << 16);
px = uint32_t(__bfloat16_as_ushort(po[0])) | (uint32_t(__bfloat16_as_ushort(po[1])) << 16);
py = uint32_t(__bfloat16_as_ushort(po[2])) | (uint32_t(__bfloat16_as_ushort(po[3])) << 16);
}
template <bool GF32, bool CS_ST> __global__ __launch_bounds__(256, 2) void muse_adamw_sr_k(const int64_t* __restrict__
        M, const float* __restrict__ HP, int64_t T, int64_t TB, const float* __restrict__ GS, const uint8_t*
        __restrict__ SK) {
if (SK && *SK) return;
const int64_t rb0 = (TB * int64_t(blockIdx.x)) / int64_t(gridDim.x), rb1 = (TB * int64_t(blockIdx.x + 1)) / int64_t(
        gridDim.x);
if (rb0 >= rb1) return;
const bool hgs = (GS != nullptr);
float gsc = 1.0f;
if (hgs) {
    gsc = *GS;
    if constexpr (!GF32) gsc = __bfloat162float(__float2bfloat16_rn(gsc));
}
const int64_t* fb = M + 6 * T;
int64_t lo = 0, hi = T - 1;
while (lo < hi) {
    int64_t mid = (lo + hi + 1) >> 1;
    if (fb[mid] <= rb0) lo = mid;
    else hi = mid - 1;
}
int64_t cur = -1, n = 0;
uint32_t k0 = 0u;
float b1 = 0, b2 = 0, ss = 0, bc2 = 1, eps = 0, wdf = 1, om1 = 0, om2 = 0;
__nv_bfloat16 *pp = nullptr, *eap = nullptr, *eqp = nullptr;
uintptr_t gbase = 0;
for (int64_t gb = rb0; gb < rb1; ++gb) {
    while (lo + 1 < T && fb[lo + 1] <= gb) ++lo;
    if (lo != cur) {
        cur = lo;
        n = M[4 * T + lo];
        k0 = uint32_t(M[5 * T + lo]);
        const float* h = HP + lo * 8;
        b1 = h[0];
        b2 = h[1];
        ss = h[2];
        bc2 = h[3];
        eps = h[4];
        wdf = h[5];
        om1 = h[6];
        om2 = h[7];
        pp = reinterpret_cast<__nv_bfloat16*>(M[lo]);
        gbase = uintptr_t(M[T + lo]);
        eap = reinterpret_cast<__nv_bfloat16*>(M[2 * T + lo]);
        eqp = reinterpret_cast<__nv_bfloat16*>(M[3 * T + lo]);
    }
const int64_t blk = gb - fb[lo], off8 = (blk * 256 + threadIdx.x) * 8;
if (off8 >= n) continue;
const uintptr_t ga = gbase + size_t(off8) * (GF32 ? 4u : 2u);
if ((off8 + 8 <= n) && !(((uintptr_t(pp + off8) | uintptr_t(eap + off8) | uintptr_t(eqp + off8) | ga) & 15u))) {
    uint4 pv = ptx_ldg128_cs(pp + off8), eav = ptx_ldg128_cs(eap + off8), eqv = ptx_ldg128_cs(eqp + off8);
    uint32_t rv[4];
    float gf[4];
    if constexpr (GF32) {
        uint4 gv0 = ptx_ldg128_cs(reinterpret_cast<const void*>(ga));
        gf[0]=__uint_as_float(gv0.x);
        gf[1]=__uint_as_float(gv0.y);
        gf[2]=__uint_as_float(gv0.z);
        gf[3]=__uint_as_float(gv0.w);
        philox4(uint32_t(blk * 512 + threadIdx.x * 2), k0, rv);
        adamw_sr_lane4<true>(pv.x, pv.y, eav.x, eav.y, eqv.x, eqv.y, gf, rv, hgs, gsc, b1, b2, ss, bc2, eps, wdf, om1,
                om2);
        uint4 gv1 = ptx_ldg128_cs(reinterpret_cast<const void*>(ga + 16u));
        gf[0]=__uint_as_float(gv1.x);
        gf[1]=__uint_as_float(gv1.y);
        gf[2]=__uint_as_float(gv1.z);
        gf[3]=__uint_as_float(gv1.w);
        philox4(uint32_t(blk * 512 + threadIdx.x * 2 + 1), k0, rv);
        adamw_sr_lane4<true>(pv.z, pv.w, eav.z, eav.w, eqv.z, eqv.w, gf, rv, hgs, gsc, b1, b2, ss, bc2, eps, wdf, om1,
                om2);
    }
else {
    uint4 gv = ptx_ldg128_cs(reinterpret_cast<const void*>(ga));
    float2 t0 = bf2_f2(gv.x), t1 = bf2_f2(gv.y);
    gf[0]=t0.x;
    gf[1]=t0.y;
    gf[2]=t1.x;
    gf[3]=t1.y;
    philox4(uint32_t(blk * 512 + threadIdx.x * 2), k0, rv);
    adamw_sr_lane4<false>(pv.x, pv.y, eav.x, eav.y, eqv.x, eqv.y, gf, rv, hgs, gsc, b1, b2, ss, bc2, eps, wdf, om1,
            om2);
    t0 = bf2_f2(gv.z);
    t1 = bf2_f2(gv.w);
    gf[0]=t0.x;
    gf[1]=t0.y;
    gf[2]=t1.x;
    gf[3]=t1.y;
    philox4(uint32_t(blk * 512 + threadIdx.x * 2 + 1), k0, rv);
    adamw_sr_lane4<false>(pv.z, pv.w, eav.z, eav.w, eqv.z, eqv.w, gf, rv, hgs, gsc, b1, b2, ss, bc2, eps, wdf, om1,
            om2);
}
if constexpr (CS_ST) {
    ptx_stg128_cs(eap + off8, eav);
    ptx_stg128_cs(eqp + off8, eqv);
    ptx_stg128_cs(pp + off8, pv);
}
else {
    ptx_stg128(eap + off8, eav);
    ptx_stg128(eqp + off8, eqv);
    ptx_stg128(pp + off8, pv);
}
}
else {
#pragma unroll
for (int u = 0; u < 2; ++u) {
    const int64_t off4 = off8 + u * 4;
    if (off4 >= n) break;
    uint32_t rv[4];
    philox4(uint32_t(blk * 512 + threadIdx.x * 2 + u), k0, rv);
#pragma unroll
for (int i = 0; i < 4; ++i) if (off4 + i < n) {
    const int64_t ix = off4 + i;
    float g = GF32 ? reinterpret_cast<const float*>(gbase)[ix] : __bfloat162float(reinterpret_cast<const
            __nv_bfloat16*>(gbase)[ix]);
    if (hgs) {
        if constexpr (GF32) {
            g *= gsc;
        }
        else {
            g = __bfloat162float(__float2bfloat16_rn(g * gsc));
        }
    }
    float ea = fmaf(om1, g, b1 * __bfloat162float(eap[ix])), eq = fmaf(om2 * g, g, b2 * __bfloat162float(eqp[ix]));
    eap[ix] = __float2bfloat16_rn(ea);
    eqp[ix] = sr_bf16(eq, rv[i] >> 16);
    pp[ix] = sr_bf16(__bfloat162float(pp[ix]) * wdf - ss * ea / (sqrtf(eq) / bc2 + eps), rv[i] & 0xFFFFu);
}
}
}
}
}
template <typename T, bool CS_ST> __global__ __launch_bounds__(256, 2) void muse_fused_adamw_k(const int64_t*
        __restrict__ M, int64_t T_n, int64_t TB, const float* __restrict__ Clip, float ss, float ib2, float wds, float
        b1, float b2, float ob1, float ob2, float eps) {
constexpr int VEC = VecTraits<T>::VEC;
const int64_t rb0 = (TB * int64_t(blockIdx.x)) / int64_t(gridDim.x), rb1 = (TB * int64_t(blockIdx.x + 1)) / int64_t(
        gridDim.x);
if (rb0 >= rb1) return;
const float clip = Clip ? *Clip : 1.0f;
if (clip == 0.0f) return;
const int64_t* fb = M + 5 * T_n;
int64_t lo = 0, hi = T_n - 1;
while (lo < hi) {
    int64_t mid = (lo + hi + 1) >> 1;
    if (fb[mid] <= rb0) lo = mid;
    else hi = mid - 1;
}
auto upd = [&](float& pv, float gv, float& mv, float& vv) {
    float gg = gv * clip;
    mv = fmaf(b1, mv, ob1 * gg);
    vv = fmaf(b2, vv, ob2 * gg * gg);
    pv = fmaf(-ss, mv * ptx_rcp_rn(fmaf(sqrtf(vv), ib2, eps)), pv * wds);
};
for (int64_t gb = rb0; gb < rb1; ++gb) {
    while (lo + 1 < T_n && fb[lo + 1] <= gb) ++lo;
    const int64_t blk = gb - fb[lo], n = M[4 * T_n + lo], off = (blk * 256 + threadIdx.x) * VEC;
    if (off >= n) continue;
    T* pb = reinterpret_cast<T*>(M[lo]);
    const T* gb_p = reinterpret_cast<const T*>(M[T_n + lo]);
    T* mb = reinterpret_cast<T*>(M[2 * T_n + lo]);
    T* vb = reinterpret_cast<T*>(M[3 * T_n + lo]);
if ((off + VEC <= n) && !(((uintptr_t(pb + off) | uintptr_t(gb_p + off) | uintptr_t(mb + off) | uintptr_t(vb + off)) &
        15u))) {
    float pf[VEC], gf[VEC], mf[VEC], vf[VEC];
    VecTraits<T>::load128_cs(pb + off, pf);
    VecTraits<T>::load128_cs(gb_p + off, gf);
    VecTraits<T>::load128_cs(mb + off, mf);
    VecTraits<T>::load128_cs(vb + off, vf);
#pragma unroll
for (int i = 0; i < VEC; ++i) upd(pf[i], gf[i], mf[i], vf[i]);
if constexpr (CS_ST) {
    VecTraits<T>::store128_cs(pb + off, pf);
    VecTraits<T>::store128_cs(mb + off, mf);
    VecTraits<T>::store128_cs(vb + off, vf);
}
else {
    VecTraits<T>::store128(pb + off, pf);
    VecTraits<T>::store128(mb + off, mf);
    VecTraits<T>::store128(vb + off, vf);
}
}
else {
for (int i = 0; i < VEC; ++i) if (off + i < n) {
    float pf = VecTraits<T>::to_f32(pb[off + i]), mf = VecTraits<T>::to_f32(mb[off + i]), vf = VecTraits<T>::to_f32(
            vb[off + i]);
    upd(pf, VecTraits<T>::to_f32(gb_p[off + i]), mf, vf);
    pb[off + i] = VecTraits<T>::from_f32(pf);
    mb[off + i] = VecTraits<T>::from_f32(mf);
    vb[off + i] = VecTraits<T>::from_f32(vf);
}
}
}
}
// Launchers
template <typename T> std::vector<torch::Tensor> launch_rmsnorm_fwd(torch::Tensor x, c10::optional<torch::Tensor>
        w_opt, float eps, float off) {
    const int64_t M = x.size(0), D = x.size(1);
    auto y = torch::empty_like(x), rstd = torch::empty({M}, x.options().dtype(torch::kFloat32));
    if (M == 0) return {y, rstd};
    const bool hw = w_opt.has_value() && w_opt->defined();
    const T* xp = typed_cptr<T>(x);
    const T* wp = hw ? typed_cptr<T>(*w_opt) : nullptr;
    T* yp = typed_ptr<T>(y);
    TORCH_CHECK((D % VecTraits<T>::VEC == 0) && is_aligned_16(xp) && is_aligned_16(yp) && (!hw || is_aligned_16(wp)),
            "rmsnorm requires 16B alignment");
    const int grid = clamp_grid(M, get_num_sms(x.get_device()) * 4);
    auto st = at::cuda::getCurrentCUDAStream();
    if (hw) muse_rmsnorm_fwd_kernel<T, true, 256><<<grid, 256, 0, st>>>(xp, wp, yp, rstd.data_ptr<float>(), M, D, eps,
            off);
    else muse_rmsnorm_fwd_kernel<T, false, 256><<<grid, 256, 0, st>>>(xp, nullptr, yp, rstd.data_ptr<float>(), M, D,
            eps, off);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {y, rstd};
}
template <typename T> std::vector<torch::Tensor> launch_rmsnorm_bwd(torch::Tensor dy, torch::Tensor x,
        c10::optional<torch::Tensor> w_opt, torch::Tensor rstd, float off, bool need_dw) {
    const int64_t M = x.size(0), D = x.size(1);
    const bool hw = w_opt.has_value() && w_opt->defined();
    auto dx = torch::empty_like(x), dw = (hw && need_dw) ? torch::zeros({D}, w_opt->options()) : torch::empty({0},
            x.options());
    if (M == 0) return {dx, dw};
    auto st = at::cuda::getCurrentCUDAStream();
    const int sms = get_num_sms(x.get_device());
    const int grid = clamp_grid(M, (hw && need_dw) ? (sms * 2) : (sms * 4));
    float* pp = nullptr;
    uint32_t* ret = nullptr;
    if (hw && need_dw) {
        auto& ws = ensure_dw_workspace(x.get_device(), st.stream(), static_cast<size_t>(grid) * static_cast<size_t>(
                D));
        pp = ws.partials;
        ret = ws.retire;
    }
    const T* dyp = typed_cptr<T>(dy);
    const T* xp = typed_cptr<T>(x);
    const T* wp = hw ? typed_cptr<T>(*w_opt) : nullptr;
    T* dxp = typed_ptr<T>(dx);
    T* dwp = (hw && need_dw) ? typed_ptr<T>(dw) : nullptr;
    TORCH_CHECK((D % VecTraits<T>::VEC == 0) && is_aligned_16(dyp) && is_aligned_16(xp) && is_aligned_16(dxp) && (!hw
            || is_aligned_16(wp)), "rmsnorm_bwd requires 16B alignment");
    if (hw) muse_rmsnorm_bwd_kernel<T, true, 256><<<grid, 256, 0, st>>>(dyp, xp, wp, rstd.data_ptr<float>(), dxp, dwp,
            pp, ret, M, D, off, need_dw);
    else muse_rmsnorm_bwd_kernel<T, false, 256><<<grid, 256, 0, st>>>(dyp, xp, nullptr, rstd.data_ptr<float>(), dxp,
            nullptr, nullptr, nullptr, M, D, off, false);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx, dw};
}
template <typename T> std::vector<torch::Tensor> launch_post_pre_fwd(torch::Tensor sub, torch::Tensor res,
        torch::Tensor wp, c10::optional<torch::Tensor> wq_opt, float ep, float eq, float off) {
    const int64_t M = sub.size(0), D = sub.size(1);
    const bool hp = wq_opt.has_value() && wq_opt->defined();
    auto hn = torch::empty_like(sub), yp = hp ? torch::empty_like(sub) : torch::empty({0}, sub.options());
    auto rp = torch::empty({M}, sub.options().dtype(torch::kFloat32)), rq = hp ? torch::empty({M}, sub.options(
            ).dtype(torch::kFloat32)) : torch::empty({0}, sub.options().dtype(torch::kFloat32));
    if (M == 0) return {hn, yp, rp, rq};
    const T* sp = typed_cptr<T>(sub);
    const T* rsp = typed_cptr<T>(res);
    const T* wpp = typed_cptr<T>(wp);
    const T* wqp = hp ? typed_cptr<T>(*wq_opt) : nullptr;
    T* hnp = typed_ptr<T>(hn);
    T* ypp = hp ? typed_ptr<T>(yp) : nullptr;
    TORCH_CHECK((D % VecTraits<T>::VEC == 0) && is_aligned_16(sp) && is_aligned_16(rsp) && is_aligned_16(wpp) &&
            is_aligned_16(hnp) && (!hp || (is_aligned_16(wqp) && is_aligned_16(ypp))),
            "post_pre_fwd requires 16B alignment");
    const int grid = clamp_grid(M, get_num_sms(sub.get_device()) * 4);
    auto st = at::cuda::getCurrentCUDAStream();
    if (hp) muse_post_pre_fwd_kernel<T, true, 256><<<grid, 256, 0, st>>>(sp, rsp, wpp, wqp, hnp, ypp,
            rp.data_ptr<float>(), rq.data_ptr<float>(), M, D, ep, eq, off);
    else muse_post_pre_fwd_kernel<T, false, 256><<<grid, 256, 0, st>>>(sp, rsp, wpp, nullptr, hnp, nullptr,
            rp.data_ptr<float>(), nullptr, M, D, ep, eq, off);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {hn, yp, rp, rq};
}
template <typename T> std::vector<torch::Tensor> launch_post_pre_bwd(torch::Tensor dh, c10::optional<torch::Tensor>
        dy_opt, torch::Tensor sub, torch::Tensor hn, torch::Tensor wp, c10::optional<torch::Tensor> wq_opt,
        torch::Tensor rp, c10::optional<torch::Tensor> rq_opt, float off, bool need_wp, bool need_wq) {
    const int64_t M = sub.size(0), D = sub.size(1);
    const bool hp = dy_opt.has_value() && dy_opt->defined() && wq_opt.has_value() && wq_opt->defined();
    auto dr = torch::empty_like(sub), ds = torch::empty_like(sub);
    auto dwp = need_wp ? torch::zeros({D}, wp.options()) : torch::empty({0}, sub.options());
    auto dwq = (hp && need_wq) ? torch::zeros({D}, wq_opt->options()) : torch::empty({0}, sub.options());
    if (M == 0) return {dr, ds, dwp, dwq};
    auto st = at::cuda::getCurrentCUDAStream();
    const bool any_dw = need_wp || (hp && need_wq);
    const int sms = get_num_sms(sub.get_device());
    const int grid = clamp_grid(M, any_dw ? (sms * 2) : (sms * 4));
    float* pp = nullptr;
    uint32_t* ret = nullptr;
    if (any_dw) {
        auto& ws = ensure_dw_workspace(sub.get_device(), st.stream(), static_cast<size_t>(grid) * static_cast<size_t>(
                D) * 2u);
        pp = ws.partials;
        ret = ws.retire;
    }
    const T* dhp = typed_cptr<T>(dh);
    const T* dyp = hp ? typed_cptr<T>(*dy_opt) : nullptr;
    const T* sp = typed_cptr<T>(sub);
    const T* hnp = typed_cptr<T>(hn);
    const T* wpp = typed_cptr<T>(wp);
    const T* wqp = hp ? typed_cptr<T>(*wq_opt) : nullptr;
    T* drp = typed_ptr<T>(dr);
    T* dsp = typed_ptr<T>(ds);
    T* dwpp = need_wp ? typed_ptr<T>(dwp) : nullptr;
    T* dwqp = (hp && need_wq) ? typed_ptr<T>(dwq) : nullptr;
    TORCH_CHECK((D % VecTraits<T>::VEC == 0) && is_aligned_16(dhp) && is_aligned_16(sp) && is_aligned_16(hnp) &&
            is_aligned_16(wpp) && is_aligned_16(drp) && is_aligned_16(dsp) && (!hp || (is_aligned_16(dyp) &&
            is_aligned_16(wqp))), "post_pre_bwd requires 16B alignment");
    const float* rqp = hp ? rq_opt->data_ptr<float>() : nullptr;
    if (hp) muse_post_pre_bwd_kernel<T, true, 256><<<grid, 256, 0, st>>>(dhp, dyp, sp, hnp, wpp, wqp,
            rp.data_ptr<float>(), rqp, drp, dsp, dwpp, dwqp, pp, ret, M, D, off, need_wp, need_wq);
    else muse_post_pre_bwd_kernel<T, false, 256><<<grid, 256, 0, st>>>(dhp, nullptr, sp, hnp, wpp, nullptr,
            rp.data_ptr<float>(), nullptr, drp, dsp, dwpp, nullptr, pp, ret, M, D, off, need_wp, false);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dr, ds, dwp, dwq};
}
template <typename T> std::vector<torch::Tensor> launch_qknorm_rope_fwd(torch::Tensor q, torch::Tensor k,
        c10::optional<torch::Tensor> vo_opt, c10::optional<torch::Tensor> co, c10::optional<torch::Tensor> so, float
        eps, float scale) {
    const int64_t B = q.size(0), S = q.size(1), Hq = q.size(2), D = q.size(3), Hkv = k.size(2);
    const bool hv = vo_opt.has_value() && vo_opt->defined(), hr = co.has_value() && co->defined() && so.has_value() &&
            so->defined();
    auto qo = torch::empty({B, S, Hq, D}, q.options()), ko = torch::empty({B, S, Hkv, D}, k.options()), vo = hv ?
            torch::empty({B, S, Hkv, D}, k.options()) : torch::empty({0}, k.options());
    auto rq = torch::empty({B * S * Hq}, q.options().dtype(torch::kFloat32)), rk = torch::empty({B * S * Hkv},
            k.options().dtype(torch::kFloat32));
    if (B == 0 || S == 0) return {qo, ko, vo, rq, rk};
    auto st = at::cuda::getCurrentCUDAStream();
    const int sms = get_num_sms(q.get_device());
    const T* vp = hv ? typed_cptr<T>(*vo_opt) : nullptr;
    T* vop = hv ? typed_ptr<T>(vo) : nullptr;
    const int64_t vsb = hv ? vo_opt->stride(0) : 0, vss = hv ? vo_opt->stride(1) : 0, vsh = hv ? vo_opt->stride(2) : 0,
            csb = hr ? (co->size(0) == 1 ? 0 : co->stride(0)) : 0, css = hr ? co->stride(1) : 0;
    const T* cp = hr ? typed_cptr<T>(*co) : nullptr;
    const T* sp = hr ? typed_cptr<T>(*so) : nullptr;
if constexpr (std::is_same<T, __nv_bfloat16>::value) {
    const bool u4_ok = (D == 128) && is_aligned_16(typed_cptr<T>(q)) && is_aligned_16(typed_cptr<T>(k)) &&
            is_aligned_16(typed_ptr<T>(qo)) && is_aligned_16(typed_ptr<T>(ko)) && ((q.stride(0) | q.stride(1) |
            q.stride(2) | k.stride(0) | k.stride(1) | k.stride(2)) & 7) == 0 && (!hv || (is_aligned_16(vp) &&
            is_aligned_16(vop) && ((vsb | vss | vsh) & 7) == 0)) && (!hr || (is_aligned_16(cp) && is_aligned_16(sp) &&
            ((csb | css) & 7) == 0));
    if (u4_ok) {
        const int grid = clamp_grid((B * S * (Hq + (hv ? 2 * Hkv : Hkv)) + 15) / 16, sms * 8);
        if (hr && hv) muse_qknorm_rope_fwd_d128_u4_k<true, true><<<grid, 128, 0, st>>>(typed_cptr<T>(q),
                typed_cptr<T>(k), vp, cp, sp, typed_ptr<T>(qo), typed_ptr<T>(ko), vop, rq.data_ptr<float>(),
                rk.data_ptr<float>(), B, S, Hq, Hkv, q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1),
                k.stride(2), vsb, vss, vsh, csb, css, eps, scale);
        else if (hr) muse_qknorm_rope_fwd_d128_u4_k<true, false><<<grid, 128, 0, st>>>(typed_cptr<T>(q),
                typed_cptr<T>(k), nullptr, cp, sp, typed_ptr<T>(qo), typed_ptr<T>(ko), nullptr, rq.data_ptr<float>(),
                rk.data_ptr<float>(), B, S, Hq, Hkv, q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1),
                k.stride(2), 0, 0, 0, csb, css, eps, scale);
        else if (hv) muse_qknorm_rope_fwd_d128_u4_k<false, true><<<grid, 128, 0, st>>>(typed_cptr<T>(q),
                typed_cptr<T>(k), vp, nullptr, nullptr, typed_ptr<T>(qo), typed_ptr<T>(ko), vop, rq.data_ptr<float>(),
                rk.data_ptr<float>(), B, S, Hq, Hkv, q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1),
                k.stride(2), vsb, vss, vsh, 0, 0, eps, scale);
        else muse_qknorm_rope_fwd_d128_u4_k<false, false><<<grid, 128, 0, st>>>(typed_cptr<T>(q), typed_cptr<T>(k),
                nullptr, nullptr, nullptr, typed_ptr<T>(qo), typed_ptr<T>(ko), nullptr, rq.data_ptr<float>(),
                rk.data_ptr<float>(), B, S, Hq, Hkv, q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1),
                k.stride(2), 0, 0, 0, 0, 0, eps, scale);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {qo, ko, vo, rq, rk};
    }
}
const int grid = clamp_grid((B * S * (Hq + (hv ? 2 * Hkv : Hkv)) + 3) / 4, sms * 8);
if (hr && hv) muse_qknorm_rope_fwd_kernel<T, true, true><<<grid, 128, 0, st>>>(typed_cptr<T>(q), typed_cptr<T>(k), vp,
        cp, sp, typed_ptr<T>(qo), typed_ptr<T>(ko), vop, rq.data_ptr<float>(), rk.data_ptr<float>(), B, S, Hq, Hkv, D,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2), vsb, vss, vsh, csb, css, eps,
        scale);
else if (hr) muse_qknorm_rope_fwd_kernel<T, true, false><<<grid, 128, 0, st>>>(typed_cptr<T>(q), typed_cptr<T>(k),
        nullptr, cp, sp, typed_ptr<T>(qo), typed_ptr<T>(ko), nullptr, rq.data_ptr<float>(), rk.data_ptr<float>(), B, S,
        Hq, Hkv, D, q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2), 0, 0, 0, csb, css,
        eps, scale);
else if (hv) muse_qknorm_rope_fwd_kernel<T, false, true><<<grid, 128, 0, st>>>(typed_cptr<T>(q), typed_cptr<T>(k), vp,
        nullptr, nullptr, typed_ptr<T>(qo), typed_ptr<T>(ko), vop, rq.data_ptr<float>(), rk.data_ptr<float>(), B, S,
        Hq, Hkv, D, q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2), vsb, vss, vsh, 0, 0,
        eps, scale);
else muse_qknorm_rope_fwd_kernel<T, false, false><<<grid, 128, 0, st>>>(typed_cptr<T>(q), typed_cptr<T>(k), nullptr,
        nullptr, nullptr, typed_ptr<T>(qo), typed_ptr<T>(ko), nullptr, rq.data_ptr<float>(), rk.data_ptr<float>(), B,
        S, Hq, Hkv, D, q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2), 0, 0, 0, 0, 0,
        eps, scale);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {qo, ko, vo, rq, rk};
}
template <typename T> std::vector<torch::Tensor> launch_qknorm_rope_bwd(torch::Tensor dq, torch::Tensor dk,
        torch::Tensor qi, torch::Tensor ki, torch::Tensor rq, torch::Tensor rk, c10::optional<torch::Tensor> co,
        c10::optional<torch::Tensor> so, float scale) {
    const int64_t B = qi.size(0), S = qi.size(1), Hq = qi.size(2), D = qi.size(3), Hkv = ki.size(2);
    auto dqi = torch::empty({B, S, Hq, D}, qi.options()), dki = torch::empty({B, S, Hkv, D}, ki.options());
    if (B == 0 || S == 0) return {dqi, dki};
    const bool hr = co.has_value() && co->defined() && so.has_value() && so->defined();
    auto st = at::cuda::getCurrentCUDAStream();
    const int sms = get_num_sms(qi.get_device());
    const int64_t csb = hr ? (co->size(0) == 1 ? 0 : co->stride(0)) : 0, css = hr ? co->stride(1) : 0;
    const T* cp = hr ? typed_cptr<T>(*co) : nullptr;
    const T* sp = hr ? typed_cptr<T>(*so) : nullptr;
if constexpr (std::is_same<T, __nv_bfloat16>::value) {
    const bool u4_ok = (D == 128) && is_aligned_16(typed_cptr<T>(dq)) && is_aligned_16(typed_cptr<T>(dk)) &&
            is_aligned_16(typed_cptr<T>(qi)) && is_aligned_16(typed_cptr<T>(ki)) && is_aligned_16(typed_ptr<T>(dqi)) &&
            is_aligned_16(typed_ptr<T>(dki)) && ((qi.stride(0) | qi.stride(1) | qi.stride(2) | ki.stride(0) |
            ki.stride(1) | ki.stride(2)) & 7) == 0 && (!hr || (is_aligned_16(cp) && is_aligned_16(sp) && ((csb | css) &
            7) == 0));
    if (u4_ok) {
        const int grid = clamp_grid((B * S * (Hq + Hkv) + 15) / 16, sms * 8);
        if (hr) muse_qknorm_rope_bwd_d128_u4_k<true><<<grid, 128, 0, st>>>(typed_cptr<T>(dq), typed_cptr<T>(dk),
                typed_cptr<T>(qi), typed_cptr<T>(ki), rq.data_ptr<float>(), rk.data_ptr<float>(), cp, sp,
                typed_ptr<T>(dqi), typed_ptr<T>(dki), B, S, Hq, Hkv, qi.stride(0), qi.stride(1), qi.stride(2),
                ki.stride(0), ki.stride(1), ki.stride(2), csb, css, scale);
        else muse_qknorm_rope_bwd_d128_u4_k<false><<<grid, 128, 0, st>>>(typed_cptr<T>(dq), typed_cptr<T>(dk),
                typed_cptr<T>(qi), typed_cptr<T>(ki), rq.data_ptr<float>(), rk.data_ptr<float>(), nullptr, nullptr,
                typed_ptr<T>(dqi), typed_ptr<T>(dki), B, S, Hq, Hkv, qi.stride(0), qi.stride(1), qi.stride(2),
                ki.stride(0), ki.stride(1), ki.stride(2), 0, 0, scale);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {dqi, dki};
    }
}
const int grid = clamp_grid((B * S * (Hq + Hkv) + 3) / 4, sms * 8);
if (hr) muse_qknorm_rope_bwd_kernel<T, true><<<grid, 128, 0, st>>>(typed_cptr<T>(dq), typed_cptr<T>(dk),
        typed_cptr<T>(qi), typed_cptr<T>(ki), rq.data_ptr<float>(), rk.data_ptr<float>(), cp, sp, typed_ptr<T>(dqi),
        typed_ptr<T>(dki), B, S, Hq, Hkv, D, qi.stride(0), qi.stride(1), qi.stride(2), ki.stride(0), ki.stride(1),
        ki.stride(2), csb, css, scale);
else muse_qknorm_rope_bwd_kernel<T, false><<<grid, 128, 0, st>>>(typed_cptr<T>(dq), typed_cptr<T>(dk), typed_cptr<T>(
        qi), typed_cptr<T>(ki), rq.data_ptr<float>(), rk.data_ptr<float>(), nullptr, nullptr, typed_ptr<T>(dqi),
        typed_ptr<T>(dki), B, S, Hq, Hkv, D, qi.stride(0), qi.stride(1), qi.stride(2), ki.stride(0), ki.stride(1),
        ki.stride(2), 0, 0, scale);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {dqi, dki};
}
template <typename T> torch::Tensor launch_gate_mul_fwd(torch::Tensor a, torch::Tensor g) {
    const int64_t rows = a.size(0), D = a.size(1), gs0 = g.stride(0);
    auto out = torch::empty({rows, D}, a.options());
    if (rows == 0 || D == 0) return out;
    const T* ap = typed_cptr<T>(a);
    const T* gp = typed_cptr<T>(g);
    T* op = typed_ptr<T>(out);
    const bool v128 = (D % VecTraits<T>::VEC == 0) && (gs0 % VecTraits<T>::VEC == 0) && is_aligned_16(ap) &&
            is_aligned_16(gp) && is_aligned_16(op);
    if (!v128) return (a.to(torch::kFloat32) * torch::sigmoid(g.to(torch::kFloat32))).to(a.scalar_type());
    muse_gate_mul_fwd_kernel<T><<<clamp_grid((rows * (D / VecTraits<T>::VEC) + 255) / 256, get_num_sms(a.get_device())
            * 8), 256, 0, at::cuda::getCurrentCUDAStream()>>>(ap, gp, op, rows, D, gs0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
template <typename T> std::vector<torch::Tensor> launch_gate_mul_bwd(torch::Tensor dout, torch::Tensor a, torch::Tensor
        g, bool write_h, c10::optional<torch::Tensor> mask_opt, float inv_k) {
    const int64_t rows = a.size(0), D = a.size(1), gs0 = g.stride(0);
    auto da = torch::empty({rows, D}, a.options()), dg = torch::empty({rows, D}, a.options()), ho = write_h ?
            torch::empty({rows, D}, a.options()) : torch::empty({0}, a.options());
    if (rows == 0 || D == 0) return {da, dg, ho};
    const T* dop = typed_cptr<T>(dout);
    const T* ap = typed_cptr<T>(a);
    const T* gp = typed_cptr<T>(g);
    T* dap = typed_ptr<T>(da);
    T* dgp = typed_ptr<T>(dg);
    T* hp = write_h ? typed_ptr<T>(ho) : nullptr;
    const uint8_t* mp = (write_h && mask_opt.has_value() && mask_opt->defined()) ? reinterpret_cast<const uint8_t*>(
            mask_opt->data_ptr()) : nullptr;
    const bool v128 = (D % VecTraits<T>::VEC == 0) && (gs0 % VecTraits<T>::VEC == 0) && is_aligned_16(dop) &&
            is_aligned_16(ap) && is_aligned_16(gp) && is_aligned_16(dap) && is_aligned_16(dgp) && (!write_h ||
            is_aligned_16(hp)) && (!mp || ((reinterpret_cast<uintptr_t>(mp) & (VecTraits<T>::VEC - 1u)) == 0u));
    if (!v128) {
        auto df = dout.to(torch::kFloat32), af = a.to(torch::kFloat32), s = torch::sigmoid(g.to(torch::kFloat32));
        auto da_f = (df * s).to(a.scalar_type()), dg_f = (df * af * s * (1.0f - s)).to(a.scalar_type());
        if (!write_h) return {da_f, dg_f, ho};
        auto hf = af * s;
        if (mp) hf = hf * mask_opt->to(torch::kFloat32) * inv_k;
        return {da_f, dg_f, hf.to(a.scalar_type())};
    }
    const int grid = clamp_grid((rows * (D / VecTraits<T>::VEC) + 255) / 256, get_num_sms(a.get_device()) * 8);
    auto st = at::cuda::getCurrentCUDAStream();
    if (write_h) muse_gate_mul_bwd_kernel<T, true><<<grid, 256, 0, st>>>(dop, ap, gp, dap, dgp, hp, mp, inv_k, rows, D,
            gs0);
    else muse_gate_mul_bwd_kernel<T, false><<<grid, 256, 0, st>>>(dop, ap, gp, dap, dgp, nullptr, nullptr, 1.0f, rows,
            D, gs0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {da, dg, ho};
}
template <typename T> torch::Tensor launch_swiglu_fwd(torch::Tensor gu) {
    const int64_t rows = gu.size(0), M = gu.size(1) >> 1;
    auto out = torch::empty({rows, M}, gu.options());
    if (rows == 0 || M == 0) return out;
    const T* gp = typed_cptr<T>(gu);
    T* op = typed_ptr<T>(out);
    const bool v128 = (M % VecTraits<T>::VEC == 0) && is_aligned_16(gp) && is_aligned_16(op);
    if (!v128) {
        auto sp = gu.to(torch::kFloat32).chunk(2, -1);
        return (torch::silu(sp[0]) * sp[1]).to(gu.scalar_type());
    }
    muse_packed_swiglu_fwd_kernel<T><<<clamp_grid((rows * (M / VecTraits<T>::VEC) + 255) / 256, get_num_sms(
            gu.get_device()) * 8), 256, 0, at::cuda::getCurrentCUDAStream()>>>(gp, op, rows, M);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
template <typename T> std::vector<torch::Tensor> launch_swiglu_bwd(torch::Tensor dout, torch::Tensor gu, bool write_h,
        c10::optional<torch::Tensor> mask_opt, float inv_k) {
    const int64_t rows = gu.size(0), M = gu.size(1) >> 1;
    auto dgu = torch::empty_like(gu), hout = write_h ? torch::empty({rows, M}, gu.options()) : torch::empty({0},
            gu.options());
    if (rows == 0 || M == 0) return {dgu, hout};
    const T* dop = typed_cptr<T>(dout);
    const T* gp = typed_cptr<T>(gu);
    T* dgp = typed_ptr<T>(dgu);
    T* hp = write_h ? typed_ptr<T>(hout) : nullptr;
    const uint8_t* mp = (write_h && mask_opt.has_value() && mask_opt->defined()) ? reinterpret_cast<const uint8_t*>(
            mask_opt->data_ptr()) : nullptr;
    const bool v128 = (M % VecTraits<T>::VEC == 0) && is_aligned_16(dop) && is_aligned_16(gp) && is_aligned_16(dgp) &&
            (!write_h || is_aligned_16(hp)) && (!mp || ((reinterpret_cast<uintptr_t>(mp) & (VecTraits<T>::VEC - 1u)) ==
            0u));
    if (!v128) {
        auto df = dout.to(torch::kFloat32), gf = gu.narrow(1, 0, M).to(torch::kFloat32), uf = gu.narrow(1, M, M).to(
                torch::kFloat32), s = torch::sigmoid(gf), silu = gf * s;
        auto dgu_f = torch::cat({df * uf * s * (1.0f + gf * (1.0f - s)), df * silu}, 1).to(gu.scalar_type());
        if (!write_h) return {dgu_f, hout};
        auto hf = silu * uf;
        if (mp) hf = hf * mask_opt->to(torch::kFloat32) * inv_k;
        return {dgu_f, hf.to(gu.scalar_type())};
    }
    const int grid = clamp_grid((rows * (M / VecTraits<T>::VEC) + 255) / 256, get_num_sms(gu.get_device()) * 8);
    auto st = at::cuda::getCurrentCUDAStream();
    if (write_h) muse_packed_swiglu_bwd_kernel<T, true><<<grid, 256, 0, st>>>(dop, gp, dgp, hp, mp, inv_k, rows, M);
    else muse_packed_swiglu_bwd_kernel<T, false><<<grid, 256, 0, st>>>(dop, gp, dgp, nullptr, nullptr, 1.0f, rows, M);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dgu, hout};
}
template <typename T> void launch_add_masked_scale(torch::Tensor dst, torch::Tensor src, torch::Tensor mask, float
        inv_k) {
    const int64_t N = dst.numel();
    if (N == 0) return;
    T* dp = typed_ptr<T>(dst);
    const T* sp = typed_cptr<T>(src);
    const uint8_t* mp = reinterpret_cast<const uint8_t*>(mask.data_ptr());
    const bool v128 = (N % VecTraits<T>::VEC == 0) && is_aligned_16(dp) && is_aligned_16(sp) && ((
            reinterpret_cast<uintptr_t>(mp) & (VecTraits<T>::VEC - 1u)) == 0u);
    if (!v128) {
        dst.add_(src * mask.to(src.scalar_type()) * inv_k);
        return;
    }
    const int grid = clamp_grid((N / VecTraits<T>::VEC + 255) / 256, get_num_sms(dst.get_device()) * 8);
    muse_add_masked_scale_inplace_k<T><<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(dp, sp, mp, N, inv_k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <typename T> void launch_softcap_ce(torch::Tensor logits, torch::Tensor labels, torch::Tensor lo,
        torch::Tensor vo, torch::Tensor co, int64_t ign, float scale, float cap, bool hc, bool wg) {
    const int64_t M = logits.size(0), V = logits.size(1);
    if (M == 0 || V == 0) return;
    T* lp = typed_ptr<T>(logits);
    const bool v128 = (V % VecTraits<T>::VEC == 0) && is_aligned_16(lp);
    const float ic = hc ? (1.0f / cap) : 0.0f;
    const int grid = clamp_grid(M, get_num_sms(logits.get_device()) * 4);
    auto st = at::cuda::getCurrentCUDAStream();
    if (hc && wg) muse_softcap_ce_inplace_kernel<T, true, true><<<grid, 256, 0, st>>>(lp, labels.data_ptr<int64_t>(),
            lo.data_ptr<float>(), vo.data_ptr<int64_t>(), co.data_ptr<int64_t>(), M, V, ign, scale, cap, ic, v128);
    else if (hc) muse_softcap_ce_inplace_kernel<T, true, false><<<grid, 256, 0, st>>>(lp, labels.data_ptr<int64_t>(),
            lo.data_ptr<float>(), vo.data_ptr<int64_t>(), co.data_ptr<int64_t>(), M, V, ign, scale, cap, ic, v128);
    else if (wg) muse_softcap_ce_inplace_kernel<T, false, true><<<grid, 256, 0, st>>>(lp, labels.data_ptr<int64_t>(),
            lo.data_ptr<float>(), vo.data_ptr<int64_t>(), co.data_ptr<int64_t>(), M, V, ign, scale, cap, ic, v128);
    else muse_softcap_ce_inplace_kernel<T, false, false><<<grid, 256, 0, st>>>(lp, labels.data_ptr<int64_t>(),
            lo.data_ptr<float>(), vo.data_ptr<int64_t>(), co.data_ptr<int64_t>(), M, V, ign, scale, cap, ic, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}
// namespace
#define DISPATCH_MUSE(TENSOR, FUNC, ...) if ((TENSOR).scalar_type() == torch::kBFloat16) return FUNC<__nv_bfloat16>(__VA_ARGS__); return FUNC<float>(__VA_ARGS__)
std::vector<torch::Tensor> muse_rmsnorm_fwd_cuda(torch::Tensor x, c10::optional<torch::Tensor> w, double eps, double
        off) {
    c10::cuda::CUDAGuard g(x.device());
    DISPATCH_MUSE(x, launch_rmsnorm_fwd, x, w, static_cast<float>(eps), static_cast<float>(off));
}
std::vector<torch::Tensor> muse_rmsnorm_bwd_cuda(torch::Tensor dy, torch::Tensor x, c10::optional<torch::Tensor> w,
        torch::Tensor rstd, double off, bool need_dw) {
    c10::cuda::CUDAGuard g(x.device());
    DISPATCH_MUSE(x, launch_rmsnorm_bwd, dy, x, w, rstd, static_cast<float>(off), need_dw);
}
std::vector<torch::Tensor> muse_post_norm_res_pre_norm_fwd_cuda(torch::Tensor sub, torch::Tensor res, torch::Tensor wp,
        c10::optional<torch::Tensor> wq, double ep, double eq, double off) {
    c10::cuda::CUDAGuard g(sub.device());
    DISPATCH_MUSE(sub, launch_post_pre_fwd, sub, res, wp, wq, static_cast<float>(ep), static_cast<float>(eq),
            static_cast<float>(off));
}
std::vector<torch::Tensor> muse_post_norm_res_pre_norm_bwd_cuda(torch::Tensor dh, c10::optional<torch::Tensor> dy,
        torch::Tensor sub, torch::Tensor hn, torch::Tensor wp, c10::optional<torch::Tensor> wq, torch::Tensor rp,
        c10::optional<torch::Tensor> rq, double off, bool need_wp, bool need_wq) {
    c10::cuda::CUDAGuard g(sub.device());
    DISPATCH_MUSE(sub, launch_post_pre_bwd, dh, dy, sub, hn, wp, wq, rp, rq, static_cast<float>(off), need_wp,
            need_wq);
}
std::vector<torch::Tensor> muse_qknorm_rope_bshd_fwd_cuda(torch::Tensor q, torch::Tensor k,
        c10::optional<torch::Tensor> v, c10::optional<torch::Tensor> co, c10::optional<torch::Tensor> so, double eps,
        double sc) {
    c10::cuda::CUDAGuard g(q.device());
    DISPATCH_MUSE(q, launch_qknorm_rope_fwd, q, k, v, co, so, static_cast<float>(eps), static_cast<float>(sc));
}
std::vector<torch::Tensor> muse_qknorm_rope_bshd_bwd_cuda(torch::Tensor dq, torch::Tensor dk, torch::Tensor qi,
        torch::Tensor ki, torch::Tensor rq, torch::Tensor rk, c10::optional<torch::Tensor> co,
        c10::optional<torch::Tensor> so, double sc) {
    c10::cuda::CUDAGuard g(qi.device());
    DISPATCH_MUSE(qi, launch_qknorm_rope_bwd, dq, dk, qi, ki, rq, rk, co, so, static_cast<float>(sc));
}
torch::Tensor muse_gate_sigmoid_mul_fwd_cuda(torch::Tensor a, torch::Tensor g) {
    c10::cuda::CUDAGuard grd(a.device());
    DISPATCH_MUSE(a, launch_gate_mul_fwd, a, g);
}
std::vector<torch::Tensor> muse_gate_sigmoid_mul_bwd_cuda(torch::Tensor dout, torch::Tensor a, torch::Tensor g, bool
        write_h, c10::optional<torch::Tensor> mask, double inv_k) {
    c10::cuda::CUDAGuard grd(a.device());
    DISPATCH_MUSE(a, launch_gate_mul_bwd, dout, a, g, write_h, mask, static_cast<float>(inv_k));
}
torch::Tensor muse_packed_swiglu_fwd_cuda(torch::Tensor gu) {
    c10::cuda::CUDAGuard g(gu.device());
    DISPATCH_MUSE(gu, launch_swiglu_fwd, gu);
}
std::vector<torch::Tensor> muse_packed_swiglu_bwd_cuda(torch::Tensor dout, torch::Tensor gu, bool write_h,
        c10::optional<torch::Tensor> mask, double inv_k) {
    c10::cuda::CUDAGuard g(gu.device());
    DISPATCH_MUSE(gu, launch_swiglu_bwd, dout, gu, write_h, mask, static_cast<float>(inv_k));
}
void muse_add_masked_scale_inplace_cuda(torch::Tensor dst, torch::Tensor src, torch::Tensor mask, double inv_k) {
    c10::cuda::CUDAGuard g(dst.device());
    if (dst.scalar_type() == torch::kBFloat16) launch_add_masked_scale<__nv_bfloat16>(dst, src, mask,
            static_cast<float>(inv_k));
    else launch_add_masked_scale<float>(dst, src, mask, static_cast<float>(inv_k));
}
void muse_softcap_ce_inplace_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor lo, torch::Tensor vo,
        torch::Tensor co, int64_t ign, double sc, double cap, bool hc, bool wg) {
    c10::cuda::CUDAGuard g(logits.device());
    if (logits.scalar_type() == torch::kBFloat16) launch_softcap_ce<__nv_bfloat16>(logits, labels, lo, vo, co, ign,
            static_cast<float>(sc), static_cast<float>(cap), hc, wg);
    else launch_softcap_ce<float>(logits, labels, lo, vo, co, ign, static_cast<float>(sc), static_cast<float>(cap), hc,
            wg);
}
torch::Tensor muse_grad_norm_sq_cuda(torch::Tensor meta, int64_t num_tensors, int64_t total_blks) {
    c10::cuda::CUDAGuard gd(meta.device());
    auto out = torch::zeros({}, meta.options().dtype(torch::kFloat32));
    if (num_tensors <= 0 || total_blks <= 0) return out;
    auto st = at::cuda::getCurrentCUDAStream();
    const int grid = clamp_grid(total_blks, get_num_sms(meta.get_device()) * 4);
    auto& ws = ensure_dw_workspace(meta.get_device(), st.stream(), static_cast<size_t>(grid) * 2u);
    muse_grad_norm_sq_k<<<grid, 256, 0, st>>>(meta.data_ptr<int64_t>(), num_tensors, total_blks,
            reinterpret_cast<double*>(ws.partials), ws.retire, out.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
void muse_adamw_bf16_sr_multi_cuda(torch::Tensor meta, torch::Tensor hparams, int64_t num_tensors, int64_t total_blks,
        bool grad_f32, int64_t grid_mult, bool cs_st, c10::optional<torch::Tensor> gs_opt, c10::optional<torch::Tensor>
        skip_opt) {
    if (num_tensors <= 0 || total_blks <= 0) return;
    c10::cuda::CUDAGuard gd(meta.device());
    const float* gs = (gs_opt.has_value() && gs_opt->defined()) ? gs_opt->data_ptr<float>() : nullptr;
    const uint8_t* sk = (skip_opt.has_value() && skip_opt->defined()) ? reinterpret_cast<const uint8_t*>(
            skip_opt->data_ptr<bool>()) : nullptr;
    const int gr = clamp_grid(total_blks, get_num_sms(meta.get_device()) * (grid_mult > 0 ? grid_mult : 4));
    auto st = at::cuda::getCurrentCUDAStream();
    if (grad_f32 && cs_st) muse_adamw_sr_k<true, true><<<gr, 256, 0, st>>>(meta.data_ptr<int64_t>(),
            hparams.data_ptr<float>(), num_tensors, total_blks, gs, sk);
    else if (grad_f32) muse_adamw_sr_k<true, false><<<gr, 256, 0, st>>>(meta.data_ptr<int64_t>(),
            hparams.data_ptr<float>(), num_tensors, total_blks, gs, sk);
    else if (cs_st) muse_adamw_sr_k<false, true><<<gr, 256, 0, st>>>(meta.data_ptr<int64_t>(),
            hparams.data_ptr<float>(), num_tensors, total_blks, gs, sk);
    else muse_adamw_sr_k<false, false><<<gr, 256, 0, st>>>(meta.data_ptr<int64_t>(), hparams.data_ptr<float>(),
            num_tensors, total_blks, gs, sk);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void muse_fused_adamw_step_cuda(torch::Tensor meta, int64_t num_tensors, int64_t total_blks, bool is_bf16,
        c10::optional<torch::Tensor> clip_opt, double lr, double b1, double b2, double eps, double wd, int64_t step,
        int64_t grid_mult, bool cs_st) {
    if (num_tensors <= 0 || total_blks <= 0) return;
    c10::cuda::CUDAGuard gd(meta.device());
    torch::Tensor cf = (clip_opt.has_value() && clip_opt->defined()) ? clip_opt->to(torch::kFloat32).contiguous() :
            torch::Tensor();
    const float* cp = cf.defined() ? cf.data_ptr<float>() : nullptr;
    const double bc1 = 1.0 - std::pow(b1, double(step)), bc2 = 1.0 - std::pow(b2, double(step));
    const float ss = float(lr / bc1), ib2 = float(1.0 / std::sqrt(bc2)), wds = float(1.0 - lr * wd), fb1 = float(b1),
            fb2 = float(b2), ob1 = float(1.0 - b1), ob2 = float(1.0 - b2), feps = float(eps);
    const int gr = clamp_grid(total_blks, get_num_sms(meta.get_device()) * (grid_mult > 0 ? grid_mult : 4));
    auto st = at::cuda::getCurrentCUDAStream();
    if (is_bf16 && cs_st) muse_fused_adamw_k<__nv_bfloat16, true><<<gr, 256, 0, st>>>(meta.data_ptr<int64_t>(),
            num_tensors, total_blks, cp, ss, ib2, wds, fb1, fb2, ob1, ob2, feps);
    else if (is_bf16) muse_fused_adamw_k<__nv_bfloat16, false><<<gr, 256, 0, st>>>(meta.data_ptr<int64_t>(),
            num_tensors, total_blks, cp, ss, ib2, wds, fb1, fb2, ob1, ob2, feps);
    else if (cs_st) muse_fused_adamw_k<float, true><<<gr, 256, 0, st>>>(meta.data_ptr<int64_t>(), num_tensors,
            total_blks, cp, ss, ib2, wds, fb1, fb2, ob1, ob2, feps);
    else muse_fused_adamw_k<float, false><<<gr, 256, 0, st>>>(meta.data_ptr<int64_t>(), num_tensors, total_blks, cp,
            ss, ib2, wds, fb1, fb2, ob1, ob2, feps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

_EXT_FUNCS = (
    "muse_rmsnorm_fwd_cuda muse_rmsnorm_bwd_cuda muse_post_norm_res_pre_norm_fwd_cuda "
    "muse_post_norm_res_pre_norm_bwd_cuda muse_qknorm_rope_bshd_fwd_cuda muse_qknorm_rope_bshd_bwd_cuda "
    "muse_gate_sigmoid_mul_fwd_cuda muse_gate_sigmoid_mul_bwd_cuda muse_packed_swiglu_fwd_cuda "
    "muse_packed_swiglu_bwd_cuda muse_add_masked_scale_inplace_cuda muse_softcap_ce_inplace_cuda "
    "muse_grad_norm_sq_cuda muse_adamw_bf16_sr_multi_cuda muse_fused_adamw_step_cuda"
).split()


@functools.lru_cache(maxsize=16)
def is_hopper_cuda(device: torch.device | None = None) -> bool:
    """True when ``device`` (or current CUDA device) is SM 9.x Hopper."""
    return torch.cuda.is_available() and torch.cuda.get_device_capability(device)[0] == 9


def get_muse_ptx_module() -> Any:
    """Compile once and return the Hopper sm_90a Muse CUDA module; raises loud on Hopper failure, None off Hopper."""
    global _ext_module
    if _ext_module is not None:
        return _ext_module
    if not is_hopper_cuda():
        return None
    with _ext_lock:
        if _ext_module is not None:
            return _ext_module
        sig = hashlib.sha256((_MUSE_CPP_SRC + _MUSE_CUDA_SRC).encode("utf-8")).hexdigest()[:12]
        ext_name = f"halo_muse_sm90_ptx_{sig}"
        build_root = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(tempfile.gettempdir(), "torch_extensions")
        build_dir = os.path.join(build_root, ext_name)
        os.makedirs(build_dir, exist_ok=True)
        with open(os.path.join(build_root, f"{ext_name}.lock"), "a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                if _ext_module is None:
                    _ext_module = load_inline(
                        name=ext_name,
                        cpp_sources=_MUSE_CPP_SRC,
                        cuda_sources=_MUSE_CUDA_SRC,
                        functions=list(_EXT_FUNCS),
                        extra_cflags=["-O3"],
                        extra_cuda_cflags=[
                            "-gencode=arch=compute_90a,code=sm_90a",
                            "-O3",
                            "--expt-relaxed-constexpr",
                            "--threads=8",
                        ],
                        build_directory=build_dir,
                        verbose=False,
                    )
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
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


def _plain_cuda(t: torch.Tensor | None) -> bool:
    return t is not None and t.is_cuda and not hasattr(t, "to_local")


def muse_rmsnorm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, weight_offset: float = 0.0) -> torch.Tensor:
    """Fused FP32-precision RMSNorm supporting weightless, standard (offset=0), and centered (offset=1) Muse norms."""
    vec = 8 if x.dtype == torch.bfloat16 else 4
    if (
        _plain_cuda(x)
        and (weight is None or _plain_cuda(weight))
        and x.dtype in _CUDA_DTYPES
        and (x.shape[-1] % vec == 0)
        and get_muse_ptx_module() is not None
    ):
        return _MuseRMSNormFn.apply(x, weight, float(eps), float(weight_offset))
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (normed * (weight.float() + weight_offset) if weight is not None else normed).to(x.dtype)


class _MusePostPreNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, sub, res, wp, wq, ep: float, eq: float, off: float):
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
        dh_c, dy_c = (
            dhn.reshape(-1, dhn.shape[-1]).contiguous(),
            (dyp.reshape(-1, dyp.shape[-1]).contiguous() if ctx.has_pre else None),
        )
        dr, ds, dwp, dwq = get_muse_ptx_module().muse_post_norm_res_pre_norm_bwd_cuda(
            dh_c, dy_c, s2, hn, wpc, wqc, rp, rq, ctx.off, need_wp, need_wq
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
    vec = 8 if sub_out.dtype == torch.bfloat16 else 4
    if (
        sub_out.is_cuda
        and sub_out.dtype in _CUDA_DTYPES
        and (sub_out.shape[-1] % vec == 0)
        and get_muse_ptx_module() is not None
    ):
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
        v: torch.Tensor | None,
        cos: torch.Tensor | None,
        sin: torch.Tensor | None,
        eps: float,
        scale: float,
    ):
        cc, sc = (cos.contiguous() if cos is not None else None), (sin.contiguous() if sin is not None else None)
        qo, ko, vo, rq, rk = get_muse_ptx_module().muse_qknorm_rope_bshd_fwd_cuda(q, k, v, cc, sc, eps, scale)
        ctx.save_for_backward(q, k, rq, rk, cc, sc)
        ctx.scale, ctx.has_v = scale, v is not None
        return (qo, ko, vo) if v is not None else (qo, ko)

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor):
        q, k, rq, rk, cc, sc = ctx.saved_tensors
        dqi, dki = get_muse_ptx_module().muse_qknorm_rope_bshd_bwd_cuda(
            grads[0].contiguous(), grads[1].contiguous(), q, k, rq, rk, cc, sc, ctx.scale
        )
        return dqi, dki, (grads[2] if ctx.has_v else None), None, None, None, None


def muse_qknorm_rope_bshd(
    q_bshd: torch.Tensor,
    k_bshd: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    eps: float,
    qk_scale: float,
    v_bshd: torch.Tensor | None = None,
):
    """Single-launch register-cached QK-Norm + optional RoPE (+ optional contiguous V copy) returning BSHD tensors."""
    if q_bshd.is_cuda and q_bshd.dtype in _CUDA_DTYPES and get_muse_ptx_module() is not None:
        return _MuseQKNormRoPEFn.apply(q_bshd, k_bshd, v_bshd, cos, sin, float(eps), float(qk_scale))
    q_n, k_n = muse_rmsnorm(q_bshd, None, eps, 0.0) * qk_scale, muse_rmsnorm(k_bshd, None, eps, 0.0)
    if cos is not None and sin is not None:
        c, s, half = cos.unsqueeze(2), sin.unsqueeze(2), q_n.shape[-1] // 2
        q_n = q_n * c + torch.cat((-q_n[..., half:], q_n[..., :half]), dim=-1) * s
        k_n = k_n * c + torch.cat((-k_n[..., half:], k_n[..., :half]), dim=-1) * s
    if v_bshd is not None:
        return q_n.contiguous(), k_n.contiguous(), v_bshd.contiguous()
    return q_n.contiguous(), k_n.contiguous()


class _MuseGateMulFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        d = a.shape[-1]
        a2 = a.reshape(-1, d).contiguous()
        g2 = (
            g.view(-1, d)
            if (g.stride(-1) == 1 and g.ndim >= 2 and (g.ndim == 2 or g.stride(0) == g.shape[1] * g.stride(1)))
            else g.reshape(-1, d).contiguous()
        )
        ctx.save_for_backward(a2, g2)
        ctx.orig_shape = a.shape
        return get_muse_ptx_module().muse_gate_sigmoid_mul_fwd_cuda(a2, g2).view(a.shape)

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        a2, g2 = ctx.saved_tensors
        da, dg, _ = get_muse_ptx_module().muse_gate_sigmoid_mul_bwd_cuda(
            dout.reshape(-1, a2.shape[-1]).contiguous(), a2, g2, False, None, 1.0
        )
        return da.view(ctx.orig_shape), dg.view(ctx.orig_shape)


def muse_gate_sigmoid_mul(a: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Fused ``a * sigmoid(g)`` for Muse gated attention output (accepts strided ``g`` without copying)."""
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
            dout.reshape(-1, dout.shape[-1]).contiguous(), gu_2d, False, None, 1.0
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
        n_raw, h_dim = h_flat.shape
        if n_raw > 1024:
            active_idx = torch.nonzero(y_flat != ignore_index, as_tuple=False).squeeze(-1)
            n_act = active_idx.numel()
            compacted = n_act < n_raw
            h_work = h_flat.index_select(0, active_idx) if compacted else h_flat
            y_work = y_flat.index_select(0, active_idx) if compacted else y_flat
        else:
            active_idx = None
            n_act = n_raw
            compacted = False
            h_work, y_work = h_flat, y_flat
        pad_rows = (((n_act + 7) & ~7) - n_act) if n_act > 0 else 0
        if pad_rows:
            h_work, y_work = F.pad(h_work, (0, 0, 0, pad_rows)), F.pad(y_work, (0, pad_rows), value=ignore_index)
        n_total, v_size = h_work.shape[0], weight.shape[0]
        w_c = weight.to(h_work.dtype).contiguous() if weight.dtype != h_work.dtype else weight.contiguous()
        ext = get_muse_ptx_module()
        # Adaptive long-context VRAM cap: 128 rows (51.7 MiB) at >=24k unlocks 32768x1 on 80GB H100!
        max_rows_cap = 128 if n_total >= 24576 else int(_TUNING["ce_chunk_rows"])
        max_bytes = (64 * 1024 * 1024) if n_total >= 24576 else int(_TUNING["ce_max_bytes"])
        raw_rows = max(64, min(max_rows_cap, max_bytes // max(1, v_size * h_work.element_size())))
        chunk_rows = max(64, (raw_rows // 32) * 32)
        need_dh, need_dw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        has_cap, cap_v = (softcap is not None and softcap > 0.0), (float(softcap) if softcap else 1.0)
        loss_rows = torch.empty((n_total,), device=h_flat.device, dtype=torch.float32)
        valid_rows = torch.empty((n_total,), device=h_flat.device, dtype=torch.int64)
        correct_rows = torch.empty((n_total,), device=h_flat.device, dtype=torch.int64)
        grad_h_work = torch.empty_like(h_work) if (need_dh and n_total > 0) else None
        multi_chunk = n_total > chunk_rows
        grad_w = (
            torch.zeros((v_size, h_dim), device=weight.device, dtype=torch.float32 if multi_chunk else h_work.dtype)
            if need_dw
            else None
        )
        if n_total > 0:
            logits_buf = torch.empty((min(n_total, chunk_rows), v_size), device=h_flat.device, dtype=h_work.dtype)
            for start in range(0, n_total, chunk_rows):
                end = min(start + chunk_rows, n_total)
                h_c, logits_c = h_work[start:end], logits_buf[: end - start]
                torch.mm(h_c, w_c.t(), out=logits_c)
                ext.muse_softcap_ce_inplace_cuda(
                    logits_c,
                    y_work[start:end],
                    loss_rows[start:end],
                    valid_rows[start:end],
                    correct_rows[start:end],
                    ignore_index,
                    logit_scale,
                    cap_v,
                    has_cap,
                    need_dh or need_dw,
                )
                if need_dh and grad_h_work is not None:
                    torch.mm(logits_c, w_c, out=grad_h_work[start:end])
                if need_dw and grad_w is not None:
                    if multi_chunk:
                        grad_w.add_(torch.mm(logits_c.t(), h_c), alpha=1.0)
                    elif start == 0:
                        torch.mm(logits_c.t(), h_c, out=grad_w)
                    else:
                        grad_w.addmm_(logits_c.t(), h_c)
            del logits_buf
        grad_h = None
        if need_dh:
            if compacted or n_total == 0:
                grad_h = torch.zeros_like(h_flat)
                if n_act > 0 and grad_h_work is not None and active_idx is not None:
                    grad_h.index_copy_(0, active_idx, grad_h_work[:n_act])
            elif grad_h_work is not None:
                grad_h = grad_h_work[:n_raw] if pad_rows else grad_h_work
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
        scale_f32 = grad_loss.to(torch.float32) * inv_denom
        dh = (grad_h * scale_f32.to(grad_h.dtype)).view(ctx.orig_shape) if grad_h is not None else None
        dw = (grad_w * scale_f32.to(grad_w.dtype)).to(ctx.weight_dtype) if grad_w is not None else None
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
    """Active-row-compacted roofline-tiled chunked cuBLAS + sm_90a softcap CE returning ``(loss, token_accuracy)``."""
    shift_hidden, shift_labels = hidden_states[..., :-1, :], labels[..., 1:]
    denom_t = None
    if num_items_in_batch is not None:
        denom_t = (
            num_items_in_batch
            if isinstance(num_items_in_batch, torch.Tensor)
            else torch.tensor(float(num_items_in_batch), device=hidden_states.device, dtype=torch.float32)
        )
    if (
        _plain_cuda(shift_hidden)
        and _plain_cuda(lm_head_weight)
        and shift_hidden.dtype in _CUDA_DTYPES
        and get_muse_ptx_module() is not None
    ):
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


_h2d_rings: dict[tuple[torch.device, torch.dtype], list[Any]] = {}


def _stage_h2d(vals: list[int] | list[float], dtype: torch.dtype, dev: torch.device) -> torch.Tensor:
    """Event-synchronized 4-slot pinned->GPU descriptor ring (zero blocking torch.tensor(..., device=dev) syncs)."""
    n = len(vals)
    key = (dev, dtype)
    ring = _h2d_rings.get(key)
    if ring is None:
        ring = [0, [[None, None, None] for _ in range(4)]]
        _h2d_rings[key] = ring
    slot_idx = ring[0]
    ring[0] = (slot_idx + 1) & 3
    slot = ring[1][slot_idx]
    h_buf, d_buf, ev = slot
    if ev is not None:
        ev.synchronize()
    if h_buf is None or h_buf.numel() < n:
        cap = max(n, 4096)
        h_buf = torch.empty((cap,), dtype=dtype, pin_memory=True)
        d_buf = torch.empty((cap,), dtype=dtype, device=dev)
        ev = torch.cuda.Event()
        slot[0], slot[1], slot[2] = h_buf, d_buf, ev
    h_buf[:n].copy_(torch.tensor(vals, dtype=dtype))
    d_view = d_buf[:n]
    d_view.copy_(h_buf[:n], non_blocking=True)
    ev.record(torch.cuda.current_stream(dev))
    return d_view


def ptx_persistent_grad_norm_sq(shards: list[torch.Tensor]) -> torch.Tensor | None:
    """1-launch streaming LDG128 deterministic L2 squared grad norm (256t, zero blocking H2D syncs)."""
    ext = get_muse_ptx_module()
    if not shards or ext is None:
        return None
    dev = shards[0].device
    if dev.type != "cuda" or not is_hopper_cuda(dev):
        return None
    rows: list[list[int]] = [[], [], [], []]
    tb = 0
    for s in shards:
        if s.device != dev or not s.is_contiguous() or s.dtype not in _CUDA_DTYPES:
            return None
        n = s.numel()
        if n == 0:
            continue
        f32 = 1 if s.dtype == torch.float32 else 0
        rows[0].append(s.data_ptr())
        rows[1].append(n)
        rows[2].append(f32)
        rows[3].append(tb)
        tb += (n + (1023 if f32 else 2047)) // (1024 if f32 else 2048)
    if tb == 0:
        return torch.zeros((), device=dev, dtype=torch.float32)
    meta = _stage_h2d([v for r in rows for v in r], torch.int64, dev)
    return ext.muse_grad_norm_sq_cuda(meta, len(rows[0]), tb)


def ptx_adamw_bf16_sr_multi_step(updates: Any, grad_scale: torch.Tensor | None, skip: torch.Tensor | None) -> bool:
    """1-launch 256t 128-bit Hopper sm_90a streaming Philox4x32-10 SR AdamWBF16 (zero blocking H2D syncs)."""
    ext = get_muse_ptx_module()
    if not updates or ext is None:
        return False
    dev, gdt = updates[0].tensors[0].device, updates[0].tensors[1].dtype
    if dev.type != "cuda" or gdt not in _CUDA_DTYPES:
        return False
    r0, r1, r2, r3, r4, r5, r6 = [], [], [], [], [], [], []
    hp: list[float] = []
    tb = 0
    bf16 = torch.bfloat16
    for u in updates:
        p, g, ea, eq = u.tensors
        n = p.numel()
        if not (
            p.is_contiguous()
            and g.is_contiguous()
            and ea.is_contiguous()
            and eq.is_contiguous()
            and g.numel() == n
            and ea.numel() == n
            and eq.numel() == n
            and p.dtype == bf16
            and ea.dtype == bf16
            and eq.dtype == bf16
        ):
            return False
        r0.append(p.data_ptr())
        r1.append(g.data_ptr())
        r2.append(ea.data_ptr())
        r3.append(eq.data_ptr())
        r4.append(n)
        r5.append(int(u.seed))
        r6.append(tb)
        tb += (n + 2047) >> 11
        hp.extend(u.hparams)
    if tb == 0:
        return True
    meta = _stage_h2d(r0 + r1 + r2 + r3 + r4 + r5 + r6, torch.int64, dev)
    hpt = _stage_h2d(hp, torch.float32, dev)
    gs = grad_scale.to(device=dev, dtype=torch.float32).contiguous() if grad_scale is not None else None
    sk = skip.to(device=dev, dtype=torch.bool).contiguous() if skip is not None else None
    ext.muse_adamw_bf16_sr_multi_cuda(
        meta,
        hpt,
        len(updates),
        tb,
        gdt == torch.float32,
        int(_TUNING["adamw_grid_mul"]),
        bool(_TUNING["adamw_cs_st"]),
        gs,
        sk,
    )
    return True


def ptx_fused_adamw_step(
    params: list[torch.Tensor],
    grads: list[torch.Tensor],
    exp_avgs: list[torch.Tensor],
    exp_avg_sqs: list[torch.Tensor],
    clip_coef: torch.Tensor | None,
    *,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    step: int,
) -> bool:
    """1-launch 256t 128-bit Hopper sm_90a streaming AdamW with in-register deferred clip (zero blocking H2D syncs)."""
    ext = get_muse_ptx_module()
    if not params or ext is None:
        return False
    dev, dt = params[0].device, params[0].dtype
    if dev.type != "cuda" or dt not in _CUDA_DTYPES:
        return False
    is_bf16 = dt == torch.bfloat16
    bsize = 2048 if is_bf16 else 1024
    r0, r1, r2, r3, r4, r5 = [], [], [], [], [], []
    tb = 0
    for p, g, m, v in zip(params, grads, exp_avgs, exp_avg_sqs, strict=True):
        n = p.numel()
        if n == 0:
            continue
        r0.append(p.data_ptr())
        r1.append(g.data_ptr())
        r2.append(m.data_ptr())
        r3.append(v.data_ptr())
        r4.append(n)
        r5.append(tb)
        tb += (n + bsize - 1) // bsize
    if tb == 0:
        return True
    meta = _stage_h2d(r0 + r1 + r2 + r3 + r4 + r5, torch.int64, dev)
    ext.muse_fused_adamw_step_cuda(
        meta,
        len(r0),
        tb,
        is_bf16,
        clip_coef,
        lr,
        beta1,
        beta2,
        eps,
        weight_decay,
        step,
        int(_TUNING["adamw_grid_mul"]),
        bool(_TUNING["adamw_cs_st"]),
    )
    return True
