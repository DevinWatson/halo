"""Hopper sm_90a raw CUDA C++ + inline PTX ops for Gemma-4: norms, QKV-RoPE-T, decoder fusions, SonicMoE, router, softcap CE."""

from __future__ import annotations

import fcntl
import hashlib
import logging
import os
import tempfile
import threading
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

logger = logging.getLogger(__name__)

GLU_ACT_SWIGLU = 0
GLU_ACT_GEGLU = 1
LABEL_IGNORE_INDEX = -100
DEFAULT_CHUNK_ROWS = 4096
HOPPER_MAX_CHUNK_BUFFER_BYTES = 2 * 1024 * 1024 * 1024


def _is_sharded_dtensor(tensor: torch.Tensor | None) -> bool:
    if tensor is None or not callable(getattr(tensor, "to_local", None)):
        return False
    return any(getattr(p, "is_shard", lambda: False)() for p in getattr(tensor, "placements", ()))


def _unwrap_dtensor(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    to_local = getattr(tensor, "to_local", None)
    return tensor if (not callable(to_local) or _is_sharded_dtensor(tensor)) else to_local()


_CORE_CPP_SRC = r"""
#include <torch/extension.h>
#include <vector>
std::vector<torch::Tensor> rmsnorm_fwd_cuda(torch::Tensor x, c10::optional<torch::Tensor> w_opt, double eps, double
        w_off, bool mul_fp32);
std::vector<torch::Tensor> rmsnorm_bwd_cuda(torch::Tensor dy, torch::Tensor x, c10::optional<torch::Tensor> w_opt,
        torch::Tensor rstd, double w_off, bool need_dw, bool out_bf16);
torch::Tensor glu_act_fwd_cuda(torch::Tensor gate, torch::Tensor up, int64_t act_kind);
std::vector<torch::Tensor> glu_act_bwd_cuda(torch::Tensor dout, torch::Tensor gate, torch::Tensor up, int64_t
        act_kind);
void rowwise_softcap_ce_inplace_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor loss_out,
        c10::optional<torch::Tensor> acc_opt, c10::optional<torch::Tensor> gsc_opt, int64_t ignore_index, double
        softcap, bool has_softcap, bool write_grad);
void maybe_scale_bf16_inplace_cuda(torch::Tensor t, torch::Tensor scale_f32);
std::vector<torch::Tensor> moe_route_sort_cuda(torch::Tensor idx, torch::Tensor w, int64_t E);
torch::Tensor moe_route_bwd_w_cuda(torch::Tensor g_sw, torch::Tensor inv, bool out_bf16);
void compact_active_labels_cuda(torch::Tensor labels, int64_t ignore_index, int64_t vocab_size, torch::Tensor
        active_idx_out, torch::Tensor active_count_out);
void glu_strided_fwd_cuda(torch::Tensor gate, torch::Tensor up, torch::Tensor out, int64_t act_kind);
void glu_strided_bwd_recompute_cuda(torch::Tensor gate, torch::Tensor up, torch::Tensor dout, torch::Tensor dgate,
        torch::Tensor dup, c10::optional<torch::Tensor> act_out_opt, int64_t act_kind);
std::vector<torch::Tensor> qkv_norm_rope_bshd_to_bhsd_fwd_cuda(torch::Tensor q, torch::Tensor k,
        c10::optional<torch::Tensor> v_opt, c10::optional<torch::Tensor> qw_opt, c10::optional<torch::Tensor> kw_opt,
        c10::optional<torch::Tensor> vw_opt, torch::Tensor cos, torch::Tensor sin, double eps_q, double eps_k, double
        eps_v);
std::vector<torch::Tensor> qkv_norm_rope_bshd_to_bhsd_bwd_cuda(torch::Tensor dq_out, torch::Tensor dk_out,
        torch::Tensor dv_out, torch::Tensor q, torch::Tensor k, c10::optional<torch::Tensor> v_opt,
        c10::optional<torch::Tensor> qw_opt, c10::optional<torch::Tensor> kw_opt, c10::optional<torch::Tensor> vw_opt,
        torch::Tensor rstd_q, torch::Tensor rstd_k, torch::Tensor rstd_v, torch::Tensor cos, torch::Tensor sin, bool
        need_dwq, bool need_dwk, bool need_dwv, bool q_bf16, bool k_bf16, bool v_bf16);
std::vector<torch::Tensor> gemma4_post_attn_triple_norm_fwd_cuda(torch::Tensor attn_out, torch::Tensor residual,
        torch::Tensor w_post, torch::Tensor w_pre1, torch::Tensor w_rscale, torch::Tensor w_pre2,
        c10::optional<torch::Tensor> root_opt, double root_scalar, double eps_post, double eps_pre);
std::vector<torch::Tensor> gemma4_post_attn_triple_norm_bwd_cuda(torch::Tensor d_res_mid, torch::Tensor d_mlp,
        torch::Tensor d_router, torch::Tensor d_moe, torch::Tensor attn_out, torch::Tensor res_mid, torch::Tensor
        w_post, torch::Tensor w_pre1, torch::Tensor w_rscale, torch::Tensor w_pre2, torch::Tensor rstd_post,
        torch::Tensor rstd_mid, c10::optional<torch::Tensor> root_opt, double root_scalar, bool need_dw_post, bool
        need_dw_pre1, bool need_dw_rscale, bool need_dw_pre2, bool out_bf16);
std::vector<torch::Tensor> gemma4_add2_post_norm_res_scale_fwd_cuda(torch::Tensor h1, torch::Tensor h2, torch::Tensor
        residual, torch::Tensor w1, torch::Tensor w2, torch::Tensor w_post, c10::optional<torch::Tensor> ls_opt, double
        eps1, double eps2, double eps_p);
std::vector<torch::Tensor> gemma4_add2_post_norm_res_scale_bwd_cuda(torch::Tensor dout, torch::Tensor h1, torch::Tensor
        h2, torch::Tensor residual, torch::Tensor w1, torch::Tensor w2, torch::Tensor w_post, torch::Tensor r1,
        torch::Tensor r2, torch::Tensor rs, c10::optional<torch::Tensor> ls_opt, bool nd1, bool nd2, bool ndp, bool
        ndls, bool out_bf16);
torch::Tensor moe_gather_permute_fwd_cuda(torch::Tensor tokens, torch::Tensor token_idx);
torch::Tensor moe_gather_reduce_cuda(torch::Tensor src, torch::Tensor inv_map);
torch::Tensor moe_weighted_unpermute_fwd_cuda(torch::Tensor src, torch::Tensor w, torch::Tensor inv_map);
std::vector<torch::Tensor> moe_weighted_unpermute_bwd_cuda(torch::Tensor go, c10::optional<torch::Tensor> eo_opt,
        torch::Tensor w, torch::Tensor tok_idx, bool need_gw);
std::vector<torch::Tensor> moe_router_softmax_topk_fwd_cuda(torch::Tensor logits, int64_t top_k,
        c10::optional<torch::Tensor> scale_opt);
std::vector<torch::Tensor> moe_router_softmax_topk_bwd_cuda(torch::Tensor grad_w, torch::Tensor norm_w, torch::Tensor
        idx, c10::optional<torch::Tensor> scale_opt, int64_t E, torch::ScalarType ldt, bool need_ds, bool out_bf16);
torch::Tensor check_plain_causal_mask_cuda(torch::Tensor mask, int64_t window);
void adamw_bf16_sr_multi_cuda(torch::Tensor meta, torch::Tensor hparams, int64_t num_tensors, int64_t total_blks, bool
        grad_f32, int64_t grid_mult, c10::optional<torch::Tensor> gs_opt, c10::optional<torch::Tensor> skip_opt);
void adamw_fused_multi_cuda(torch::Tensor meta, torch::Tensor hparams, int64_t num_tensors, int64_t total_blks, bool
        is_bf16, c10::optional<torch::Tensor> gs_opt);
torch::Tensor grad_norm_sq_cuda(torch::Tensor meta, int64_t num_tensors, int64_t total_blks);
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
static constexpr float PTX_LOG2E = 1.4426950408889634f, PTX_LN2 = 0.6931471805599453f;
static constexpr float PTX_SQRT_2_OVER_PI = 0.7978845608028654f, PTX_GELU_K = 0.044715f;
inline int num_sms_cur() {
    static int c[16] = {};
    int d = 0;
    cudaGetDevice(&d);
    if (d >= 0 && d < 16 && c[d] > 0) return c[d];
    int s = 132;
    cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, d);
    if (s <= 0) s = 132;
    if (d >= 0 && d < 16) c[d] = s;
    return s;
}
__device__ __forceinline__ float ptx_ex2(float x) {
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float ptx_rcp(float x) {
    float y;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float ptx_sqrt(float x) {
    float y;
    asm volatile("sqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float ptx_rsqrt(float x) {
    return rsqrtf(x);
}
__device__ __forceinline__ float ptx_tanh(float x) {
    float y;
    asm volatile("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float ptx_sig(float x) {
    return ptx_rcp(1.0f + ptx_ex2(-PTX_LOG2E * fminf(fmaxf(x, -88.0f), 88.0f)));
}
__device__ __forceinline__ uint4 ptx_ldg128(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p) :
            "memory");
    return v;
}
__device__ __forceinline__ uint4 ptx_ld128_rw(const void* p) {
    uint4 v;
    asm volatile("ld.global.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p) :
            "memory");
    return v;
}
__device__ __forceinline__ void ptx_stg128(void* p, uint4 v) {
    asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(p),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 ld128_cs(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p)
            : "memory");
    return v;
}
__device__ __forceinline__ void st128_cs(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(p),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w) : "memory");
}
__device__ __forceinline__ float bf16_r(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ float2 bf2_f2(uint32_t u) {
    return __bfloat1622float2(__nv_bfloat162(__ushort_as_bfloat16(u & 0xFFFFu), __ushort_as_bfloat16(u >> 16)));
}
__device__ __forceinline__ uint32_t f2_bf2(float a, float b) {
    auto q = __floats2bfloat162_rn(a, b);
    return uint32_t(__bfloat16_as_ushort(q.x)) | (uint32_t(__bfloat16_as_ushort(q.y)) << 16);
}
__device__ __forceinline__ void ld128_bf16(const __nv_bfloat16* p, float o[8]) {
    uint4 r = ptx_ldg128(p);
    float2 f0 = bf2_f2(r.x), f1 = bf2_f2(r.y), f2 = bf2_f2(r.z), f3 = bf2_f2(r.w);
    o[0]=f0.x;
    o[1]=f0.y;
    o[2]=f1.x;
    o[3]=f1.y;
    o[4]=f2.x;
    o[5]=f2.y;
    o[6]=f3.x;
    o[7]=f3.y;
}
__device__ __forceinline__ void ld128_cs_bf16(const __nv_bfloat16* p, float o[8]) {
    uint4 r = ld128_cs(p);
    float2 f0 = bf2_f2(r.x), f1 = bf2_f2(r.y), f2 = bf2_f2(r.z), f3 = bf2_f2(r.w);
    o[0]=f0.x;
    o[1]=f0.y;
    o[2]=f1.x;
    o[3]=f1.y;
    o[4]=f2.x;
    o[5]=f2.y;
    o[6]=f3.x;
    o[7]=f3.y;
}
__device__ __forceinline__ void st128_bf16(__nv_bfloat16* p, const float x[8]) {
    ptx_stg128(p, uint4{f2_bf2(x[0],x[1]), f2_bf2(x[2],x[3]), f2_bf2(x[4],x[5]), f2_bf2(x[6],x[7])});
}
__device__ __forceinline__ void st128_cs_bf16(__nv_bfloat16* p, const float x[8]) {
    st128_cs(p, uint4{f2_bf2(x[0],x[1]), f2_bf2(x[2],x[3]), f2_bf2(x[4],x[5]), f2_bf2(x[6],x[7])});
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
return v;
}
template <int NL> __device__ __forceinline__ float wsum_n(float v) {
#pragma unroll
for (int o = NL >> 1; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
return v;
}
template <int NW> __device__ __forceinline__ float bsum(float v, float* sw) {
int l = threadIdx.x & 31, w = threadIdx.x >> 5;
v = wsum(v);
if (l == 0) sw[w] = v;
__syncthreads();
if (w == 0) {
    float o = wsum((l < NW) ? sw[l] : 0.0f);
    if (l == 0) sw[NW] = o;
}
__syncthreads();
return sw[NW];
}
template <int NW> __device__ __forceinline__ float bmax(float v, float* sw) {
int l = threadIdx.x & 31, w = threadIdx.x >> 5;
v = wmax(v);
if (l == 0) sw[w] = v;
__syncthreads();
if (w == 0) {
    float o = wmax((l < NW) ? sw[l] : -3.402823466e+38f);
    if (l == 0) sw[NW] = o;
}
__syncthreads();
return sw[NW];
}
inline const __nv_bfloat16* cbf(const torch::Tensor& t) {
return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>());
}
inline __nv_bfloat16* pbf(torch::Tensor& t) {
return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>());
}
inline int skind(const torch::Tensor& t) {
return t.scalar_type() == torch::kBFloat16 ? 0 : (t.scalar_type() == torch::kHalf ? 1 : 2);
}
__device__ __forceinline__ float rd_sc(const void* p, int k, float fb) {
if (!p) return fb;
return k == 0 ? __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(p)) : (k == 1 ? __half2float(
        *reinterpret_cast<const __half*>(p)) : *reinterpret_cast<const float*>(p));
}
template <bool OBF> __global__ __launch_bounds__(256, 4) void dw_red_k(const float* __restrict__ P, void* __restrict__
        O, int64_t nc, int64_t W, int64_t st_p) {
int64_t v = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
if ((W & 3) == 0 && (st_p & 3) == 0 && !(reinterpret_cast<uintptr_t>(P) & 15u)) {
    int64_t nv = W >> 2;
    if (v >= nv) return;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int64_t b = 0; b < nc; ++b) {
        uint4 u = ptx_ldg128(P + b * st_p + (v << 2));
        a0 += __uint_as_float(u.x);
        a1 += __uint_as_float(u.y);
        a2 += __uint_as_float(u.z);
        a3 += __uint_as_float(u.w);
    }
    if constexpr (OBF) {
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(O) + (v << 2)) = uint2{
            f2_bf2(a0, a1), f2_bf2(a2, a3)
        };
    }
    else {
        ptx_stg128(reinterpret_cast<float*>(O) + (v << 2), uint4{__float_as_uint(a0), __float_as_uint(a1),
                __float_as_uint(a2), __float_as_uint(a3)});
    }
}
else {
    if (v >= W) return;
    float a = 0.0f;
    for (int64_t b = 0; b < nc; ++b) a += P[b * st_p + v];
    if constexpr (OBF) reinterpret_cast<__nv_bfloat16*>(O)[v] = __float2bfloat16_rn(a);
    else reinterpret_cast<float*>(O)[v] = a;
}
}
inline void launch_dw_red(const float* p, torch::Tensor& o, int64_t nc, int64_t W, int64_t st_p, cudaStream_t st) {
bool v4 = ((W & 3) == 0) && ((st_p & 3) == 0) && !(reinterpret_cast<uintptr_t>(p) & 15u);
int64_t gr = ((v4 ? (W >> 2) : W) + 255) / 256;
if (o.scalar_type() == torch::kBFloat16) dw_red_k<true><<<gr, 256, 0, st>>>(p, o.data_ptr(), nc, W, st_p);
else dw_red_k<false><<<gr, 256, 0, st>>>(p, o.data_ptr(), nc, W, st_p);
}
__global__ __launch_bounds__(256, 2) void rms_fwd_k(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16*
        __restrict__ W, __nv_bfloat16* __restrict__ Y, float* __restrict__ R, int64_t M, int64_t D, float eps, float
        woff, bool hw, bool m32, bool v128) {
__shared__ float sw[9];
const float invD = 1.0f / float(D);
const int64_t nv = D >> 3;
for (int64_t r = blockIdx.x; r < M; r += gridDim.x) {
    const __nv_bfloat16* xr = X + r * D;
    __nv_bfloat16* yr = Y + r * D;
    float ss = 0.0f;
    if (v128 && nv <= 512) {
        float reg[2][8];
#pragma unroll
for (int it = 0; it < 2; ++it) { int64_t v = it * 256 + threadIdx.x; if (v < nv) { ld128_bf16(xr + (v << 3), reg[it]);
#pragma unroll
for (int i = 0; i < 8; ++i) ss = fmaf(reg[it][i], reg[it][i], ss);
}
}
float rs = ptx_rsqrt(bsum<8>(ss, sw) * invD + eps);
if (threadIdx.x == 0) R[r] = rs;
#pragma unroll
for (int it = 0; it < 2; ++it) {
    int64_t v = it * 256 + threadIdx.x;
    if (v < nv) {
        float wv[8], yv[8];
        if (hw) ld128_bf16(W + (v << 3), wv);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    float xh = reg[it][i] * rs;
    if (hw) {
        float we = wv[i] + woff;
        yv[i] = m32 ? (xh * we) : (__bfloat162float(__float2bfloat16_rn(xh)) * __bfloat162float(__float2bfloat16_rn(
                we)));
    }
    else yv[i] = xh;
}
st128_bf16(yr + (v << 3), yv);
}
}
}
else {
for (int64_t v = threadIdx.x; v < nv; v += 256) {
float xv[8];
ld128_bf16(xr + (v << 3), xv);
#pragma unroll
for (int i = 0; i < 8; ++i) ss = fmaf(xv[i], xv[i], ss);
}
float rs = ptx_rsqrt(bsum<8>(ss, sw) * invD + eps);
if (threadIdx.x == 0) R[r] = rs;
for (int64_t v = threadIdx.x; v < nv; v += 256) {
float xv[8], wv[8], yv[8];
ld128_bf16(xr + (v << 3), xv);
if (hw) ld128_bf16(W + (v << 3), wv);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    float xh = xv[i] * rs;
    if (hw) {
        float we = wv[i] + woff;
        yv[i] = m32 ? (xh * we) : (__bfloat162float(__float2bfloat16_rn(xh)) * __bfloat162float(__float2bfloat16_rn(
                we)));
    }
    else yv[i] = xh;
}
st128_bf16(yr + (v << 3), yv);
}
}
}
}
__global__ __launch_bounds__(256, 2) void rms_bwd_k(const __nv_bfloat16* __restrict__ dY, const __nv_bfloat16*
        __restrict__ X, const __nv_bfloat16* __restrict__ W, const float* __restrict__ R, __nv_bfloat16* __restrict__
        dX, float* __restrict__ dWP, int64_t M, int64_t D, float woff, bool hw, bool ndw, bool v128) {
__shared__ float sw[9];
extern __shared__ float sdw[];
const float invD = 1.0f / float(D);
const int64_t nv = D >> 3;
const bool us = ndw && hw;
if (us) {
for (int64_t d = threadIdx.x; d < D; d += 256) sdw[d] = 0.0f;
__syncthreads();
}
for (int64_t r = blockIdx.x; r < M; r += gridDim.x) {
const __nv_bfloat16* dyr = dY + r * D;
const __nv_bfloat16* xr = X + r * D;
__nv_bfloat16* dxr = dX + r * D;
float rs = R[r], dot = 0.0f;
if (nv <= 512) {
float xr_r[2][8], gr_r[2][8];
#pragma unroll
for (int it = 0; it < 2; ++it) {
    int64_t v = it * 256 + threadIdx.x;
    if (v < nv) {
        float dyv[8], wv[8];
        ld128_bf16(xr + (v << 3), xr_r[it]);
        ld128_bf16(dyr + (v << 3), dyv);
        if (hw) ld128_bf16(W + (v << 3), wv);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    float xh = xr_r[it][i] * rs;
    xr_r[it][i] = xh;
    float g = hw ? (dyv[i] * (wv[i] + woff)) : dyv[i];
    gr_r[it][i] = g;
    dot = fmaf(g, xh, dot);
    if (us) sdw[(v << 3) + i] = fmaf(dyv[i], xh, sdw[(v << 3) + i]);
}
}
}
float c1 = bsum<8>(dot, sw) * invD;
#pragma unroll
for (int it = 0; it < 2; ++it) { int64_t v = it * 256 + threadIdx.x; if (v < nv) { float dxv[8];
#pragma unroll
for (int i = 0; i < 8; ++i) dxv[i] = rs * (gr_r[it][i] - xr_r[it][i] * c1);
st128_bf16(dxr + (v << 3), dxv);
}
}
}
else {
for (int64_t v = threadIdx.x; v < nv; v += 256) {
float xv[8], dyv[8], wv[8];
ld128_bf16(xr + (v << 3), xv);
ld128_bf16(dyr + (v << 3), dyv);
if (hw) ld128_bf16(W + (v << 3), wv);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    float xh = xv[i] * rs, g = hw ? (dyv[i] * (wv[i] + woff)) : dyv[i];
    dot = fmaf(g, xh, dot);
    if (us) sdw[(v << 3) + i] = fmaf(dyv[i], xh, sdw[(v << 3) + i]);
}
}
float c1 = bsum<8>(dot, sw) * invD;
for (int64_t v = threadIdx.x; v < nv; v += 256) {
float xv[8], dyv[8], wv[8], dxv[8];
ld128_bf16(xr + (v << 3), xv);
ld128_bf16(dyr + (v << 3), dyv);
if (hw) ld128_bf16(W + (v << 3), wv);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    float xh = xv[i] * rs, g = hw ? (dyv[i] * (wv[i] + woff)) : dyv[i];
    dxv[i] = rs * (g - xh * c1);
}
st128_bf16(dxr + (v << 3), dxv);
}
}
}
if (us) {
__syncthreads();
float* pr = dWP + static_cast<int64_t>(blockIdx.x) * D;
for (int64_t d = threadIdx.x; d < D; d += 256) pr[d] = sdw[d];
}
}
template <bool F32> __device__ __forceinline__ void ld_cs_8(const void* p, float o[8]) {
if constexpr (!F32) ld128_bf16(reinterpret_cast<const __nv_bfloat16*>(p), o);
else {
const float* fp = reinterpret_cast<const float*>(p);
uint4 a = ptx_ldg128(fp), b = ptx_ldg128(fp + 4);
o[0]=__uint_as_float(a.x);
o[1]=__uint_as_float(a.y);
o[2]=__uint_as_float(a.z);
o[3]=__uint_as_float(a.w);
o[4]=__uint_as_float(b.x);
o[5]=__uint_as_float(b.y);
o[6]=__uint_as_float(b.z);
o[7]=__uint_as_float(b.w);
}
}
template <int NL, bool F32> __global__ __launch_bounds__(128, 4) void qkv_fwd_k(const __nv_bfloat16* __restrict__ Q,
        const __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V, const __nv_bfloat16* __restrict__ Qw,
        const __nv_bfloat16* __restrict__ Kw, const __nv_bfloat16* __restrict__ Vw, const void* __restrict__ C, const
        void* __restrict__ Sn, __nv_bfloat16* __restrict__ Qo, __nv_bfloat16* __restrict__ Ko, __nv_bfloat16*
        __restrict__ Vo, float* __restrict__ Rq, float* __restrict__ Rk, float* __restrict__ Rv, int64_t B, int64_t S,
        int64_t Hq, int64_t Hkv, int64_t csb, int64_t css, float eq, float ek, float ev) {
constexpr int HD = NL * 8, D = NL * 16, WPC = 128 / NL;
constexpr float invD = 1.0f / float(D);
const int lane = threadIdx.x & (NL - 1), wid = threadIdx.x / NL;
const int64_t nq = B * S * Hq, nkv = B * S * Hkv, tot = nq + 2 * nkv;
const size_t eb = F32 ? 4u : 2u;
for (int64_t w = static_cast<int64_t>(blockIdx.x) * WPC + wid; w < tot; w += static_cast<int64_t>(gridDim.x) * WPC) {
int knd = w < nq ? 0 : (w < nq + nkv ? 1 : 2);
int64_t loc = knd == 0 ? w : (knd == 1 ? w - nq : w - nq - nkv), Hc = knd == 0 ? Hq : Hkv;
int64_t h = loc % Hc, bs = loc / Hc, s = bs % S, b = bs / S;
const __nv_bfloat16* src = knd == 0 ? (Q + loc * D) : ((knd == 1 || !V) ? (K + loc * D) : (V + loc * D));
const __nv_bfloat16* wp = knd == 0 ? Qw : (knd == 1 ? Kw : Vw);
__nv_bfloat16* dst = (knd == 0 ? Qo : (knd == 1 ? Ko : Vo)) + (((b * Hc + h) * S + s) * D);
float xlo[8], xhi[8], nlo[8], nhi[8];
ld128_bf16(src + lane * 8, xlo);
ld128_bf16(src + HD + lane * 8, xhi);
float ss = 0.0f;
#pragma unroll
for (int i = 0; i < 8; ++i) ss = fmaf(xlo[i], xlo[i], fmaf(xhi[i], xhi[i], ss));
float rs = ptx_rsqrt(wsum_n<NL>(ss) * invD + (knd == 0 ? eq : (knd == 1 ? ek : ev)));
if (lane == 0) (knd == 0 ? Rq : (knd == 1 ? Rk : Rv))[loc] = rs;
if (wp) {
    float wlo[8], whi[8];
    ld128_bf16(wp + lane * 8, wlo);
    ld128_bf16(wp + HD + lane * 8, whi);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    nlo[i] = bf16_r((xlo[i] * rs) * wlo[i]);
    nhi[i] = bf16_r((xhi[i] * rs) * whi[i]);
}
}
else {
#pragma unroll
for (int i = 0; i < 8; ++i) {
    nlo[i] = bf16_r(xlo[i] * rs);
    nhi[i] = bf16_r(xhi[i] * rs);
}
}
if (knd < 2) {
const uint8_t* cr = reinterpret_cast<const uint8_t*>(C) + (b * csb + s * css) * eb;
const uint8_t* sr = reinterpret_cast<const uint8_t*>(Sn) + (b * csb + s * css) * eb;
float clo[8], chi[8], slo[8], shi[8], ylo[8], yhi[8];
ld_cs_8<F32>(cr + lane * 8 * eb, clo);
ld_cs_8<F32>(cr + (HD + lane * 8) * eb, chi);
ld_cs_8<F32>(sr + lane * 8 * eb, slo);
ld_cs_8<F32>(sr + (HD + lane * 8) * eb, shi);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    ylo[i] = bf16_r(nlo[i] * clo[i]) - bf16_r(nhi[i] * slo[i]);
    yhi[i] = bf16_r(nhi[i] * chi[i]) + bf16_r(nlo[i] * shi[i]);
}
st128_bf16(dst + lane * 8, ylo);
st128_bf16(dst + HD + lane * 8, yhi);
}
else {
st128_bf16(dst + lane * 8, nlo);
st128_bf16(dst + HD + lane * 8, nhi);
}
}
}
template <int NL, bool F32> __global__ __launch_bounds__(128, 2) void qkv_bwd_k(const __nv_bfloat16* __restrict__ dQo,
        const __nv_bfloat16* __restrict__ dKo, const __nv_bfloat16* __restrict__ dVo, const __nv_bfloat16* __restrict__
        Q, const __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V, const __nv_bfloat16* __restrict__
        Qw, const __nv_bfloat16* __restrict__ Kw, const __nv_bfloat16* __restrict__ Vw, const float* __restrict__ Rq,
        const float* __restrict__ Rk, const float* __restrict__ Rv, const void* __restrict__ C, const void*
        __restrict__ Sn, __nv_bfloat16* __restrict__ dQi, __nv_bfloat16* __restrict__ dKi, __nv_bfloat16* __restrict__
        dVi, float* __restrict__ dWqP, float* __restrict__ dWkP, float* __restrict__ dWvP, int64_t B, int64_t S,
        int64_t Hq, int64_t Hkv, int64_t csb, int64_t css, int64_t nqc, int64_t nkc, int64_t nvc, bool ndq, bool ndk,
        bool ndv, bool keqv) {
constexpr int HD = NL * 8, D = NL * 16, WPC = 128 / NL;
constexpr float invD = 1.0f / float(D);
extern __shared__ float sdw[];
const int wid = threadIdx.x / NL, lane = threadIdx.x & (NL - 1);
const size_t eb = F32 ? 4u : 2u;
int knd = blockIdx.x < nqc ? 0 : (blockIdx.x < nqc + nkc ? 1 : 2);
int64_t lcta = knd == 0 ? blockIdx.x : (knd == 1 ? blockIdx.x - nqc : blockIdx.x - nqc - nkc), lgrid = knd == 0 ? nqc :
        (knd == 1 ? nkc : nvc), Hc = knd == 0 ? Hq : Hkv, tot = B * S * Hc;
const __nv_bfloat16* wp = knd == 0 ? Qw : (knd == 1 ? Kw : Vw);
bool ndw = knd == 0 ? (Qw && ndq) : (knd == 1 ? (Kw && ndk) : (Vw && ndv));
if (ndw) {
for (int i = threadIdx.x; i < WPC * D; i += 128) sdw[i] = 0.0f;
__syncthreads();
}
float* mdw = sdw + wid * D;
for (int64_t loc = lcta * WPC + wid; loc < tot; loc += lgrid * WPC) {
int64_t h = loc % Hc, bs = loc / Hc, s = bs % S, b = bs / S, boff = ((b * Hc + h) * S + s) * D;
const __nv_bfloat16* xs = knd == 0 ? (Q + loc * D) : (knd == 1 ? (K + loc * D) : (V + loc * D));
const __nv_bfloat16* ds = (knd == 0 ? dQo : (knd == 1 ? dKo : dVo)) + boff;
__nv_bfloat16* dx = (knd == 0 ? dQi : (knd == 1 ? dKi : dVi)) + loc * D;
float rs = (knd == 0 ? Rq : (knd == 1 ? Rk : Rv))[loc];
float xlo[8], xhi[8], ulo[8], uhi[8], tlo[8], thi[8];
ld128_bf16(xs + lane * 8, xlo);
ld128_bf16(xs + HD + lane * 8, xhi);
ld128_bf16(ds + lane * 8, ulo);
ld128_bf16(ds + HD + lane * 8, uhi);
if (knd < 2) {
const uint8_t* cr = reinterpret_cast<const uint8_t*>(C) + (b * csb + s * css) * eb;
const uint8_t* sr = reinterpret_cast<const uint8_t*>(Sn) + (b * csb + s * css) * eb;
float slo[8], shi[8];
ld_cs_8<F32>(cr + lane * 8 * eb, tlo);
ld_cs_8<F32>(cr + (HD + lane * 8) * eb, thi);
ld_cs_8<F32>(sr + lane * 8 * eb, slo);
ld_cs_8<F32>(sr + (HD + lane * 8) * eb, shi);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    float a = ulo[i], c_ = uhi[i];
    ulo[i] = a * tlo[i] + c_ * shi[i];
    uhi[i] = c_ * thi[i] - a * slo[i];
}
}
if (wp) {
ld128_bf16(wp + lane * 8, tlo);
ld128_bf16(wp + HD + lane * 8, thi);
}
float dot = 0.0f;
#pragma unroll
for (int i = 0; i < 8; ++i) {
    xlo[i] *= rs;
    xhi[i] *= rs;
    float g0 = wp ? ulo[i] * tlo[i] : ulo[i], g1 = wp ? uhi[i] * thi[i] : uhi[i];
    tlo[i] = g0;
    thi[i] = g1;
    dot = fmaf(g0, xlo[i], fmaf(g1, xhi[i], dot));
    if (ndw) {
        mdw[lane * 8 + i] = fmaf(ulo[i], xlo[i], mdw[lane * 8 + i]);
        mdw[HD + lane * 8 + i] = fmaf(uhi[i], xhi[i], mdw[HD + lane * 8 + i]);
    }
}
float c1 = wsum_n<NL>(dot) * invD;
#pragma unroll
for (int i = 0; i < 8; ++i) {
    tlo[i] = rs * (tlo[i] - xlo[i] * c1);
    thi[i] = rs * (thi[i] - xhi[i] * c1);
}
if (knd == 1 && keqv) {
    float rv = Rv[loc], rrat = rv * ptx_rcp(rs), vd = 0.0f;
    ld128_bf16(dVo + boff + lane * 8, ulo);
    ld128_bf16(dVo + boff + HD + lane * 8, uhi);
    if (Vw) {
        float vwl[8], vwh[8];
        ld128_bf16(Vw + lane * 8, vwl);
        ld128_bf16(Vw + HD + lane * 8, vwh);
#pragma unroll
for (int i = 0; i < 8; ++i) { ulo[i] *= vwl[i]; uhi[i] *= vwh[i]; } }
#pragma unroll
for (int i = 0; i < 8; ++i) {
    xlo[i] *= rrat;
    xhi[i] *= rrat;
    vd = fmaf(ulo[i], xlo[i], fmaf(uhi[i], xhi[i], vd));
}
float vc1 = wsum_n<NL>(vd) * invD;
#pragma unroll
for (int i = 0; i < 8; ++i) {
    tlo[i] += rv * (ulo[i] - xlo[i] * vc1);
    thi[i] += rv * (uhi[i] - xhi[i] * vc1);
}
}
st128_bf16(dx + lane * 8, tlo);
st128_bf16(dx + HD + lane * 8, thi);
}
if (ndw) {
__syncthreads();
float* pr = (knd == 0 ? dWqP : (knd == 1 ? dWkP : dWvP)) + lcta * D;
for (int d = threadIdx.x; d < D; d += 128) {
float s_ = 0.0f;
#pragma unroll
for (int w = 0; w < WPC; ++w) s_ += sdw[w * D + d];
pr[d] = s_;
}
}
}
__global__ __launch_bounds__(256, 2) void g4_tri_fwd_k(const __nv_bfloat16* __restrict__ A, const __nv_bfloat16*
        __restrict__ R, const __nv_bfloat16* __restrict__ Wp, const __nv_bfloat16* __restrict__ W1, const
        __nv_bfloat16* __restrict__ Wr, const __nv_bfloat16* __restrict__ W2, const void* __restrict__ Rp, int rk,
        float rs_s, __nv_bfloat16* __restrict__ RM, __nv_bfloat16* __restrict__ O1, __nv_bfloat16* __restrict__ Or,
        __nv_bfloat16* __restrict__ O2, float* __restrict__ RP, float* __restrict__ RMd, int64_t N, int64_t H, float
        ep, float epre) {
__shared__ float sw[9];
const int64_t nv = H >> 3;
const float invH = 1.0f / float(H), rsc = rd_sc(Rp, rk, rs_s);
for (int64_t r = blockIdx.x; r < N; r += gridDim.x) {
float ar[2][8], mr[2][8], ss = 0.0f, ssm = 0.0f;
#pragma unroll
for (int it = 0; it < 2; ++it) {
    int64_t v = it * 256 + threadIdx.x;
    if (v < nv) {
        ld128_bf16(A + r * H + (v << 3), ar[it]);
#pragma unroll
for (int i = 0; i < 8; ++i) ss = fmaf(ar[it][i], ar[it][i], ss);
}
}
float rp = ptx_rsqrt(bsum<8>(ss, sw) * invH + ep);
if (threadIdx.x == 0) RP[r] = rp;
#pragma unroll
for (int it = 0; it < 2; ++it) {
    int64_t v = it * 256 + threadIdx.x;
    if (v < nv) {
        float rv[8], wpv[8];
        ld128_bf16(R + r * H + (v << 3), rv);
        ld128_bf16(Wp + (v << 3), wpv);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    float m = bf16_r(rv[i] + bf16_r((ar[it][i] * rp) * wpv[i]));
    mr[it][i] = m;
    ssm = fmaf(m, m, ssm);
}
st128_bf16(RM + r * H + (v << 3), mr[it]);
}
}
float rm = ptx_rsqrt(bsum<8>(ssm, sw) * invH + epre);
if (threadIdx.x == 0) RMd[r] = rm;
#pragma unroll
for (int it = 0; it < 2; ++it) {
    int64_t v = it * 256 + threadIdx.x;
    if (v < nv) {
        float w1v[8], wrv[8], w2v[8], o1[8], orv[8], o2[8];
        ld128_bf16(W1 + (v << 3), w1v);
        ld128_bf16(Wr + (v << 3), wrv);
        ld128_bf16(W2 + (v << 3), w2v);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    float u = mr[it][i] * rm;
    o1[i] = u * w1v[i];
    orv[i] = bf16_r(bf16_r(u) * wrv[i]) * rsc;
    o2[i] = u * w2v[i];
}
st128_bf16(O1 + r * H + (v << 3), o1);
st128_bf16(Or + r * H + (v << 3), orv);
st128_bf16(O2 + r * H + (v << 3), o2);
}
}
}
}
__global__ __launch_bounds__(256, 2) void g4_tri_bwd_k(const __nv_bfloat16* __restrict__ dM, const __nv_bfloat16*
        __restrict__ d1, const __nv_bfloat16* __restrict__ dRt, const __nv_bfloat16* __restrict__ d2, const
        __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ RM, const __nv_bfloat16* __restrict__ Wp,
        const __nv_bfloat16* __restrict__ W1, const __nv_bfloat16* __restrict__ Wr, const __nv_bfloat16* __restrict__
        W2, const float* __restrict__ RP, const float* __restrict__ RMd, const void* __restrict__ Rp, int rk, float
        rs_s, __nv_bfloat16* __restrict__ dA, __nv_bfloat16* __restrict__ dR, float* __restrict__ dWP, int64_t N,
        int64_t H, bool ndp, bool nd1, bool ndr, bool nd2) {
__shared__ float sw[9];
extern __shared__ float sdw[];
const int64_t nv = H >> 3;
const float invH = 1.0f / float(H), rsc = rd_sc(Rp, rk, rs_s);
const bool adw = ndp || nd1 || ndr || nd2;
if (adw) {
for (int64_t i = threadIdx.x; i < 4 * H; i += 256) sdw[i] = 0.0f;
__syncthreads();
}
for (int64_t r = blockIdx.x; r < N; r += gridDim.x) {
float rp = RP[r], rm = RMd[r], um[2][8], gm[2][8], dm[2][8], dotm = 0.0f, dotp = 0.0f;
#pragma unroll
for (int it = 0; it < 2; ++it) {
    int64_t v = it * 256 + threadIdx.x;
    if (v < nv) {
        float tv[8], wv[8];
        ld128_bf16(RM + r * H + (v << 3), um[it]);
        ld128_bf16(dM + r * H + (v << 3), dm[it]);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    um[it][i] *= rm;
    gm[it][i] = 0.0f;
}
ld128_bf16(d1 + r * H + (v << 3), tv);
ld128_bf16(W1 + (v << 3), wv);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    gm[it][i] = fmaf(tv[i], wv[i], gm[it][i]);
    if (nd1) sdw[H + (v << 3) + i] = fmaf(tv[i], um[it][i], sdw[H + (v << 3) + i]);
}
ld128_bf16(dRt + r * H + (v << 3), tv);
ld128_bf16(Wr + (v << 3), wv);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    float drs = tv[i] * rsc;
    gm[it][i] = fmaf(drs, wv[i], gm[it][i]);
    if (ndr) sdw[2 * H + (v << 3) + i] = fmaf(drs, um[it][i], sdw[2 * H + (v << 3) + i]);
}
ld128_bf16(d2 + r * H + (v << 3), tv);
ld128_bf16(W2 + (v << 3), wv);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    gm[it][i] = fmaf(tv[i], wv[i], gm[it][i]);
    dotm = fmaf(gm[it][i], um[it][i], dotm);
    if (nd2) sdw[3 * H + (v << 3) + i] = fmaf(tv[i], um[it][i], sdw[3 * H + (v << 3) + i]);
}
}
}
float cm = bsum<8>(dotm, sw) * invH;
#pragma unroll
for (int it = 0; it < 2; ++it) {
    int64_t v = it * 256 + threadIdx.x;
    if (v < nv) {
        float av[8], wpv[8], dt[8];
        ld128_bf16(A + r * H + (v << 3), av);
        ld128_bf16(Wp + (v << 3), wpv);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    float d = dm[it][i] + rm * (gm[it][i] - um[it][i] * cm);
    dt[i] = d;
    float u = av[i] * rp, g = d * wpv[i];
    um[it][i] = u;
    gm[it][i] = g;
    dotp = fmaf(g, u, dotp);
    if (ndp) sdw[(v << 3) + i] = fmaf(d, u, sdw[(v << 3) + i]);
}
st128_bf16(dR + r * H + (v << 3), dt);
}
}
float cp = bsum<8>(dotp, sw) * invH;
#pragma unroll
for (int it = 0; it < 2; ++it) { int64_t v = it * 256 + threadIdx.x; if (v < nv) { float dav[8];
#pragma unroll
for (int i = 0; i < 8; ++i) dav[i] = rp * (gm[it][i] - um[it][i] * cp);
st128_bf16(dA + r * H + (v << 3), dav);
}
}
}
if (adw) {
__syncthreads();
float* pr = dWP + static_cast<int64_t>(blockIdx.x) * (4 * H);
for (int64_t i = threadIdx.x; i < 4 * H; i += 256) pr[i] = sdw[i];
}
}
__global__ __launch_bounds__(256, 2) void g4_add2_fwd_k(const __nv_bfloat16* __restrict__ H1, const __nv_bfloat16*
        __restrict__ H2, const __nv_bfloat16* __restrict__ R, const __nv_bfloat16* __restrict__ W1, const
        __nv_bfloat16* __restrict__ W2, const __nv_bfloat16* __restrict__ Wp, const void* __restrict__ Lp, int lk,
        __nv_bfloat16* __restrict__ O, float* __restrict__ R1, float* __restrict__ R2, float* __restrict__ Rs, int64_t
        N, int64_t H, float eps1, float eps2, float epsp) {
__shared__ float sw[9];
const int64_t nv = H >> 3;
const float invH = 1.0f / float(H), ls = rd_sc(Lp, lk, 1.0f);
for (int64_t r = blockIdx.x; r < N; r += gridDim.x) {
float a[2][8], b[2][8], ss1 = 0.0f, ss2 = 0.0f, sss = 0.0f;
#pragma unroll
for (int it = 0; it < 2; ++it) {
    int64_t v = it * 256 + threadIdx.x;
    if (v < nv) {
        ld128_bf16(H1 + r * H + (v << 3), a[it]);
        ld128_bf16(H2 + r * H + (v << 3), b[it]);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    ss1 = fmaf(a[it][i], a[it][i], ss1);
    ss2 = fmaf(b[it][i], b[it][i], ss2);
}
}
}
float rs1 = ptx_rsqrt(bsum<8>(ss1, sw) * invH + eps1), rs2 = ptx_rsqrt(bsum<8>(ss2, sw) * invH + eps2);
if (threadIdx.x == 0) {
R1[r] = rs1;
R2[r] = rs2;
}
#pragma unroll
for (int it = 0; it < 2; ++it) {
    int64_t v = it * 256 + threadIdx.x;
    if (v < nv) {
        float w1v[8], w2v[8];
        ld128_bf16(W1 + (v << 3), w1v);
        ld128_bf16(W2 + (v << 3), w2v);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    float s = bf16_r(bf16_r((a[it][i] * rs1) * w1v[i]) + bf16_r((b[it][i] * rs2) * w2v[i]));
    a[it][i] = s;
    sss = fmaf(s, s, sss);
}
}
}
float rs = ptx_rsqrt(bsum<8>(sss, sw) * invH + epsp);
if (threadIdx.x == 0) Rs[r] = rs;
#pragma unroll
for (int it = 0; it < 2; ++it) {
    int64_t v = it * 256 + threadIdx.x;
    if (v < nv) {
        float rv[8], wpv[8], ov[8];
        ld128_bf16(R + r * H + (v << 3), rv);
        ld128_bf16(Wp + (v << 3), wpv);
#pragma unroll
for (int i = 0; i < 8; ++i) ov[i] = bf16_r(rv[i] + bf16_r((a[it][i] * rs) * wpv[i])) * ls;
st128_bf16(O + r * H + (v << 3), ov);
}
}
}
}
__global__ __launch_bounds__(256, 2) void g4_add2_bwd_k(const __nv_bfloat16* __restrict__ dO, const __nv_bfloat16*
        __restrict__ H1, const __nv_bfloat16* __restrict__ H2, const __nv_bfloat16* __restrict__ R, const
        __nv_bfloat16* __restrict__ W1, const __nv_bfloat16* __restrict__ W2, const __nv_bfloat16* __restrict__ Wp,
        const float* __restrict__ R1, const float* __restrict__ R2, const float* __restrict__ Rs, const void*
        __restrict__ Lp, int lk, __nv_bfloat16* __restrict__ dH1, __nv_bfloat16* __restrict__ dH2, __nv_bfloat16*
        __restrict__ dR, float* __restrict__ dWP, int64_t N, int64_t H, bool nd1, bool nd2, bool ndp, bool ndls) {
__shared__ float sw[9];
extern __shared__ float sdw[];
const int64_t nv = H >> 3;
const float invH = 1.0f / float(H), ls = rd_sc(Lp, lk, 1.0f);
const bool adw = nd1 || nd2 || ndp;
if (adw) {
for (int64_t i = threadIdx.x; i < 3 * H; i += 256) sdw[i] = 0.0f;
__syncthreads();
}
float dls = 0.0f;
for (int64_t r = blockIdx.x; r < N; r += gridDim.x) {
float rs1 = R1[r], rs2 = R2[r], rs = Rs[r], ur[2][8], gr[2][8], dots = 0.0f, dot1 = 0.0f, dot2 = 0.0f;
#pragma unroll
for (int it = 0; it < 2; ++it) {
    int64_t v = it * 256 + threadIdx.x;
    if (v < nv) {
        float dov[8], av[8], bv[8], w1v[8], w2v[8], wpv[8], rv[8], dr[8];
        ld128_bf16(dO + r * H + (v << 3), dov);
        ld128_bf16(H1 + r * H + (v << 3), av);
        ld128_bf16(H2 + r * H + (v << 3), bv);
        ld128_bf16(W1 + (v << 3), w1v);
        ld128_bf16(W2 + (v << 3), w2v);
        ld128_bf16(Wp + (v << 3), wpv);
        if (ndls) ld128_bf16(R + r * H + (v << 3), rv);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    float s = bf16_r(bf16_r((av[i] * rs1) * w1v[i]) + bf16_r((bv[i] * rs2) * w2v[i]));
    float u = s * rs;
    ur[it][i] = u;
    if (ndls) dls = fmaf(dov[i], rv[i] + u * wpv[i], dls);
    float dy = dov[i] * ls;
    dr[i] = dy;
    float g = dy * wpv[i];
    gr[it][i] = g;
    dots = fmaf(g, u, dots);
    if (ndp) sdw[2 * H + (v << 3) + i] = fmaf(dy, u, sdw[2 * H + (v << 3) + i]);
}
st128_bf16(dR + r * H + (v << 3), dr);
}
}
float cs = bsum<8>(dots, sw) * invH;
#pragma unroll
for (int it = 0; it < 2; ++it) {
    int64_t v = it * 256 + threadIdx.x;
    if (v < nv) {
        float av[8], bv[8], w1v[8], w2v[8];
        ld128_bf16(H1 + r * H + (v << 3), av);
        ld128_bf16(H2 + r * H + (v << 3), bv);
        ld128_bf16(W1 + (v << 3), w1v);
        ld128_bf16(W2 + (v << 3), w2v);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    float ds = rs * (gr[it][i] - ur[it][i] * cs);
    gr[it][i] = ds;
    float u1 = av[i] * rs1, u2 = bv[i] * rs2;
    dot1 = fmaf(ds * w1v[i], u1, dot1);
    dot2 = fmaf(ds * w2v[i], u2, dot2);
    if (nd1) sdw[(v << 3) + i] = fmaf(ds, u1, sdw[(v << 3) + i]);
    if (nd2) sdw[H + (v << 3) + i] = fmaf(ds, u2, sdw[H + (v << 3) + i]);
}
}
}
float c1 = bsum<8>(dot1, sw) * invH, c2 = bsum<8>(dot2, sw) * invH;
#pragma unroll
for (int it = 0; it < 2; ++it) {
    int64_t v = it * 256 + threadIdx.x;
    if (v < nv) {
        float av[8], bv[8], w1v[8], w2v[8], d1[8], d2[8];
        ld128_bf16(H1 + r * H + (v << 3), av);
        ld128_bf16(H2 + r * H + (v << 3), bv);
        ld128_bf16(W1 + (v << 3), w1v);
        ld128_bf16(W2 + (v << 3), w2v);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    float ds = gr[it][i];
    d1[i] = rs1 * (ds * w1v[i] - (av[i] * rs1) * c1);
    d2[i] = rs2 * (ds * w2v[i] - (bv[i] * rs2) * c2);
}
st128_bf16(dH1 + r * H + (v << 3), d1);
st128_bf16(dH2 + r * H + (v << 3), d2);
}
}
}
if (adw || ndls) {
__syncthreads();
float* pr = dWP + static_cast<int64_t>(blockIdx.x) * (3 * H + 4);
if (adw) {
for (int64_t i = threadIdx.x; i < 3 * H; i += 256) pr[i] = sdw[i];
}
else {
for (int64_t i = threadIdx.x; i < 3 * H; i += 256) pr[i] = 0.0f;
}
if (ndls) {
float t = bsum<8>(dls, sw);
if (threadIdx.x == 0) pr[3 * H] = t;
}
else if (threadIdx.x == 0) {
pr[3 * H] = 0.0f;
}
}
}
template <int ACT> __device__ __forceinline__ float glu_f(float g, float u) {
if constexpr (ACT == 0) return (g * ptx_sig(g)) * u;
else return (0.5f * g * (1.0f + ptx_tanh(PTX_SQRT_2_OVER_PI * (g + PTX_GELU_K * g * g * g)))) * u;
}
template <int ACT> __device__ __forceinline__ void glu_b(float d, float g, float u, float& dg, float& du, float& ao) {
if constexpr (ACT == 0) {
float s = ptx_sig(g), sg = g * s;
ao = sg * u;
dg = d * u * s * (1.0f + g * (1.0f - s));
du = d * sg;
}
else {
float g2 = g * g, t = ptx_tanh(PTX_SQRT_2_OVER_PI * (g + PTX_GELU_K * g2 * g)), gg = 0.5f * g * (1.0f + t), dk =
        PTX_SQRT_2_OVER_PI * (1.0f + 3.0f * PTX_GELU_K * g2);
ao = gg * u;
dg = d * u * (0.5f * (1.0f + t) + 0.5f * g * (1.0f - t * t) * dk);
du = d * gg;
}
}
template <int ACT> __global__ __launch_bounds__(256, 4) void glu_s_fwd_k(const __nv_bfloat16* __restrict__ G, const
        __nv_bfloat16* __restrict__ U, __nv_bfloat16* __restrict__ O, int64_t nr, int64_t W, int64_t sg, int64_t su,
        int64_t so, bool v128) {
const int64_t nv = W >> 3;
for (int64_t r = blockIdx.x; r < nr; r += gridDim.x) {
const __nv_bfloat16* gr = G + r * sg;
const __nv_bfloat16* ur = U + r * su;
__nv_bfloat16* orw = O + r * so;
for (int64_t v = threadIdx.x; v < nv; v += 256) {
float gv[8], uv[8], ov[8];
ld128_bf16(gr + (v << 3), gv);
ld128_bf16(ur + (v << 3), uv);
#pragma unroll
for (int i = 0; i < 8; ++i) ov[i] = glu_f<ACT>(gv[i], uv[i]);
st128_bf16(orw + (v << 3), ov);
}
}
}
template <int ACT, bool EMIT> __global__ __launch_bounds__(256, 4) void glu_s_bwd_k(const __nv_bfloat16* __restrict__
        G, const __nv_bfloat16* __restrict__ U, const __nv_bfloat16* __restrict__ DO, __nv_bfloat16* __restrict__ DG,
        __nv_bfloat16* __restrict__ DU, __nv_bfloat16* __restrict__ AO, int64_t nr, int64_t W, int64_t sg, int64_t su,
        int64_t sdo, int64_t sdg, int64_t sdu, int64_t sao, bool v128) {
const int64_t nv = W >> 3;
for (int64_t r = blockIdx.x; r < nr; r += gridDim.x) {
const __nv_bfloat16* gr = G + r * sg;
const __nv_bfloat16* ur = U + r * su;
const __nv_bfloat16* dor = DO + r * sdo;
__nv_bfloat16* dgr = DG + r * sdg;
__nv_bfloat16* dur = DU + r * sdu;
__nv_bfloat16* ar = EMIT ? (AO + r * sao) : nullptr;
for (int64_t v = threadIdx.x; v < nv; v += 256) {
float gv[8], uv[8], dov[8], dgv[8], duv[8], av[8];
ld128_bf16(gr + (v << 3), gv);
ld128_bf16(ur + (v << 3), uv);
ld128_bf16(dor + (v << 3), dov);
#pragma unroll
for (int i = 0; i < 8; ++i) glu_b<ACT>(dov[i], gv[i], uv[i], dgv[i], duv[i], av[i]);
st128_bf16(dgr + (v << 3), dgv);
st128_bf16(dur + (v << 3), duv);
if constexpr (EMIT) st128_bf16(ar + (v << 3), av);
}
}
}
__global__ __launch_bounds__(256, 4) void moe_gp_k(const uint8_t* __restrict__ T, const int64_t* __restrict__ I,
        uint8_t* __restrict__ O, int64_t nv, int64_t rb, bool v128) {
const int64_t n16 = rb >> 4;
for (int64_t r = blockIdx.x; r < nv; r += gridDim.x) {
const uint8_t* s = T + I[r] * rb;
uint8_t* d = O + r * rb;
for (int64_t v = threadIdx.x; v < n16; v += 256) ptx_stg128(d + (v << 4), ptx_ldg128(s + (v << 4)));
}
}
template <bool HW> __global__ __launch_bounds__(256, 4) void moe_gr_k(const __nv_bfloat16* __restrict__ S, const float*
        __restrict__ W, const int64_t* __restrict__ Inv, __nv_bfloat16* __restrict__ O, int64_t nt, int64_t tk, int64_t
        H, int64_t nval, bool v128) {
const int64_t nv = H >> 3;
for (int64_t t = blockIdx.x; t < nt; t += gridDim.x) {
const int64_t* ir = Inv + t * tk;
__nv_bfloat16* orw = O + t * H;
for (int64_t v = threadIdx.x; v < nv; v += 256) {
float acc[8] = {0};
for (int64_t k = 0; k < tk; ++k) {
    int64_t d = ir[k];
    if (d < nval) {
        float sv[8];
        ld128_bf16(S + d * H + (v << 3), sv);
        float wt = HW ? W[d] : 1.0f;
#pragma unroll
for (int i = 0; i < 8; ++i) acc[i] = HW ? fmaf(sv[i], wt, acc[i]) : (acc[i] + sv[i]);
}
}
st128_bf16(orw + (v << 3), acc);
}
}
}
template <bool NGW> __global__ __launch_bounds__(256, 4) void moe_wu_bwd_k(const __nv_bfloat16* __restrict__ GO, const
        __nv_bfloat16* __restrict__ EO, const float* __restrict__ W, const int64_t* __restrict__ Tok, __nv_bfloat16*
        __restrict__ GE, float* __restrict__ GW, int64_t ns, int64_t H, int64_t gos, bool v128) {
__shared__ float sw[9];
const int64_t nv = H >> 3;
for (int64_t r = blockIdx.x; r < ns; r += gridDim.x) {
const __nv_bfloat16* gr = GO + Tok[r] * gos;
const __nv_bfloat16* er = NGW ? (EO + r * H) : nullptr;
__nv_bfloat16* ger = GE + r * H;
float wt = W[r], dot = 0.0f;
for (int64_t v = threadIdx.x; v < nv; v += 256) {
float gv[8], ov[8];
ld128_bf16(gr + (v << 3), gv);
#pragma unroll
for (int i = 0; i < 8; ++i) ov[i] = gv[i] * wt;
st128_bf16(ger + (v << 3), ov);
if constexpr (NGW) {
    float ev[8];
    ld128_bf16(er + (v << 3), ev);
#pragma unroll
for (int i = 0; i < 8; ++i) dot = fmaf(gv[i], ev[i], dot);
}
}
if constexpr (NGW) {
float t = bsum<8>(dot, sw);
if (threadIdx.x == 0) GW[r] = t;
}
}
}
template <typename T, bool HS> __global__ __launch_bounds__(128, 4) void rtr_fwd_k(const T* __restrict__ L, const T*
        __restrict__ Sc, float* __restrict__ OW, float* __restrict__ NW, int64_t* __restrict__ OI, int64_t Tr, int64_t
        E, int64_t tk) {
auto tf = [](T v) -> float {
if constexpr (std::is_same_v<T, float>) return v;
else return __bfloat162float(v);
};
const int lane = threadIdx.x & 31;
for (int64_t r = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 5); r < Tr; r += static_cast<int64_t>(
        gridDim.x) * 4) {
const T* lr = L + r * E;
float rm = -3.402823466e+38f, rs = 0.0f, pl[8], tkp = 0.0f, tks = 0.0f;
int tke = 0;
#pragma unroll
for (int c = 0; c < 8; ++c) {
    int e = lane + (c << 5);
    if (e < E) {
        float v = tf(lr[e]);
        pl[c] = v;
        rm = fmaxf(rm, v);
    }
    else pl[c] = -3.402823466e+38f;
}
rm = wmax(rm);
#pragma unroll
for (int c = 0; c < 8; ++c) {
    int e = lane + (c << 5);
    if (e < E) {
        pl[c] = expf(pl[c] - rm);
        rs += pl[c];
    }
    else pl[c] = -2.0f;
}
float is = 1.0f / wsum(rs);
#pragma unroll
for (int c = 0; c < 8; ++c) if (lane + (c << 5) < E) pl[c] *= is;
for (int k = 0; k < tk; ++k) {
    float bv = -1.0f;
    int bi = 0x7FFFFFFF;
#pragma unroll
for (int c = 0; c < 8; ++c) {
    int e = lane + (c << 5);
    if (e < E && (pl[c] > bv || (pl[c] == bv && e < bi))) {
        bv = pl[c];
        bi = e;
    }
}
float wv = bv;
int wi = bi;
#pragma unroll
for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, o);
    int oi = __shfl_xor_sync(0xFFFFFFFFu, wi, o);
    if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
    }
}
#pragma unroll
for (int c = 0; c < 8; ++c) if (lane + (c << 5) == wi) pl[c] = -2.0f;
if (lane == k) {
    tkp = wv;
    tke = wi;
}
tks += wv;
}
if (lane < tk) {
float nw = tkp / tks;
NW[r * tk + lane] = nw;
OI[r * tk + lane] = tke;
if constexpr (HS) OW[r * tk + lane] = nw * tf(Sc[tke]);
else OW[r * tk + lane] = nw;
}
}
}
template <typename T, bool HS, bool NDS> __global__ __launch_bounds__(128, 4) void rtr_bwd_k(const float* __restrict__
        GW, const float* __restrict__ NW, const int64_t* __restrict__ Idx, const T* __restrict__ Sc, T* __restrict__
        DL, float* __restrict__ DSP, int64_t Tr, int64_t E, int64_t tk) {
auto tf = [](T v) -> float {
if constexpr (std::is_same_v<T, float>) return v;
else return __bfloat162float(v);
};
auto ff = [](float v) -> T {
if constexpr (std::is_same_v<T, float>) return v;
else return __float2bfloat16_rn(v);
};
extern __shared__ float sds[];
const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
if constexpr (HS && NDS) {
for (int i = threadIdx.x; i < 4 * E; i += 128) sds[i] = 0.0f;
__syncthreads();
}
float* mds = sds + wid * E;
for (int64_t r = static_cast<int64_t>(blockIdx.x) * 4 + wid; r < Tr; r += static_cast<int64_t>(gridDim.x) * 4) {
T* dr = DL + r * E;
for (int e = lane; e < E; e += 32) dr[e] = ff(0.0f);
float gn = 0.0f, wn = 0.0f;
int64_t ix = 0;
if (lane < tk) {
float gw = GW[r * tk + lane];
wn = NW[r * tk + lane];
ix = Idx[r * tk + lane];
if constexpr (HS) gn = gw * tf(Sc[ix]);
else gn = gw;
if constexpr (HS && NDS) mds[ix] += gw * wn;
}
float dt = wsum(lane < tk ? gn * wn : 0.0f);
if (lane < tk) dr[ix] = ff(wn * (gn - dt));
}
if constexpr (HS && NDS) {
__syncthreads();
float* pr = DSP + static_cast<int64_t>(blockIdx.x) * E;
for (int e = threadIdx.x; e < E; e += 128) pr[e] = sds[e] + sds[E + e] + sds[2 * E + e] + sds[3 * E + e];
}
}
template <bool HSC, bool WG> __global__ __launch_bounds__(512, 2) void ce_bf16_k(__nv_bfloat16* __restrict__ L, const
        int64_t* __restrict__ Y, float* __restrict__ LO, float* __restrict__ AO, const float* __restrict__ GSC, int64_t
        M, int64_t V, int64_t ign, float cap, float icap, bool v128) {
__shared__ float sw[17];
const int64_t nv = V >> 3;
const float gsc = GSC ? *GSC : 1.0f;
for (int64_t r = blockIdx.x; r < M; r += gridDim.x) {
__nv_bfloat16* row = L + r * V;
int64_t tgt = Y[r];
if (tgt == ign || tgt < 0 || tgt >= V) {
if (threadIdx.x == 0) {
    LO[r] = 0.0f;
    if (AO) AO[r] = 0.0f;
}
if constexpr (WG) {
    float z[8] = {0};
    for (int64_t v = threadIdx.x; v < nv; v += 512) st128_cs_bf16(row + (v << 3), z);
}
continue;
}
float ml = -3.402823466e+38f, ll = 0.0f;
for (int64_t v = threadIdx.x; v < nv; v += 512) {
float x[8];
ld128_cs_bf16(row + (v << 3), x);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    float z = HSC ? bf16_r(bf16_r(ptx_tanh(bf16_r(x[i] * icap))) * cap) : x[i];
    float z2 = z * PTX_LOG2E;
    if (z2 > ml) {
        ll = ll * ptx_ex2(ml - z2) + 1.0f;
        ml = z2;
    }
    else ll += ptx_ex2(z2 - ml);
}
}
float mr = bmax<16>(ml, sw), lr = bsum<16>(ll * ptx_ex2(ml - mr), sw), lse2 = mr + log2f(lr);
if (threadIdx.x == 0) {
float xt = __bfloat162float(row[tgt]), zt = HSC ? bf16_r(bf16_r(ptx_tanh(bf16_r(xt * icap))) * cap) : xt;
LO[r] = lse2 * PTX_LN2 - zt;
if (AO) AO[r] = (zt * PTX_LOG2E >= mr) ? 1.0f : 0.0f;
}
__syncthreads();
if constexpr (WG) {
for (int64_t v = threadIdx.x; v < nv; v += 512) {
    float x[8], dx[8];
    int64_t base = v << 3;
    ld128_cs_bf16(row + base, x);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    if constexpr (HSC) {
        float t = bf16_r(ptx_tanh(bf16_r(x[i] * icap)));
        float z = bf16_r(t * cap);
        dx[i] = (ptx_ex2(z * PTX_LOG2E - lse2) - (base + i == tgt ? 1.0f : 0.0f)) * (1.0f - t * t) * gsc;
    }
    else dx[i] = (ptx_ex2(x[i] * PTX_LOG2E - lse2) - (base + i == tgt ? 1.0f : 0.0f)) * gsc;
}
st128_cs_bf16(row + base, dx);
}
}
}
}
__global__ __launch_bounds__(256, 4) void maybe_scale_bf16_k(__nv_bfloat16* __restrict__ P, int64_t N, const float*
        __restrict__ S) {
float s = *S;
if (s == 1.0f) return;
int64_t n8 = N >> 3, v = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x, st = static_cast<int64_t>(gridDim.x) *
        256;
bool aln = !(reinterpret_cast<uintptr_t>(P) & 15u);
if (aln) {
for (int64_t i = v; i < n8; i += st) {
uint4 u = ld128_cs(P + (i << 3));
float2 f0 = bf2_f2(u.x), f1 = bf2_f2(u.y), f2 = bf2_f2(u.z), f3 = bf2_f2(u.w);
st128_cs(P + (i << 3), uint4{f2_bf2(f0.x * s, f0.y * s), f2_bf2(f1.x * s, f1.y * s), f2_bf2(f2.x * s, f2.y * s),
        f2_bf2(f3.x * s, f3.y * s)});
}
if (v == 0) for (int64_t i = n8 << 3; i < N; ++i) P[i] = __float2bfloat16_rn(__bfloat162float(P[i]) * s);
}
else {
for (int64_t i = v; i < N; i += st) P[i] = __float2bfloat16_rn(__bfloat162float(P[i]) * s);
}
}
__global__ __launch_bounds__(32, 8) void rt_cnt_k(const int64_t* __restrict__ Idx, int32_t* __restrict__ B, int64_t N,
        int64_t E) {
__shared__ int32_t sc[256];
int lane = threadIdx.x;
for (int e = lane; e < E; e += 32) sc[e] = 0;
__syncwarp();
int64_t c0 = (N * int64_t(blockIdx.x)) / int64_t(gridDim.x), c1 = (N * int64_t(blockIdx.x + 1)) / int64_t(gridDim.x);
for (int64_t bi = c0; bi < c1; bi += 32) {
int64_t i = bi + lane;
uint32_t am = __ballot_sync(0xFFFFFFFFu, i < c1);
if (i < c1) {
int e = int(Idx[i]);
uint32_t sm = __match_any_sync(am, e);
int ld = __ffs(sm) - 1;
if (lane == ld && e >= 0 && e < E) sc[e] += __popc(sm);
__syncwarp(am);
}
}
__syncwarp();
int32_t* dst = B + int64_t(blockIdx.x) * E;
for (int e = lane; e < E; e += 32) dst[e] = sc[e];
}
__global__ __launch_bounds__(256, 1) void rt_scan_k(int32_t* __restrict__ B, int32_t* __restrict__ Offs, int64_t nc,
        int64_t E) {
__shared__ int32_t tot[256];
int e = threadIdx.x;
if (e < E) {
int32_t r = 0;
for (int64_t c = 0; c < nc; ++c) {
int32_t v = B[c * E + e];
B[c * E + e] = r;
r += v;
}
tot[e] = r;
}
__syncthreads();
if (e == 0) {
int32_t a = 0;
for (int i = 0; i < E; ++i) {
int32_t t = tot[i];
tot[i] = a;
a += t;
Offs[i] = a;
}
}
__syncthreads();
if (e < E) {
int32_t ex = tot[e];
for (int64_t c = 0; c < nc; ++c) B[c * E + e] += ex;
}
}
__global__ __launch_bounds__(32, 8) void rt_sct_k(const int64_t* __restrict__ Idx, const float* __restrict__ W, const
        int32_t* __restrict__ B, int64_t* __restrict__ STok, float* __restrict__ SW, int64_t* __restrict__ Inv, int64_t
        N, int64_t K, int64_t E) {
__shared__ int32_t pos[256];
int lane = threadIdx.x;
const int32_t* src = B + int64_t(blockIdx.x) * E;
for (int e = lane; e < E; e += 32) pos[e] = src[e];
__syncwarp();
int64_t c0 = (N * int64_t(blockIdx.x)) / int64_t(gridDim.x), c1 = (N * int64_t(blockIdx.x + 1)) / int64_t(gridDim.x);
for (int64_t bi = c0; bi < c1; bi += 32) {
int64_t i = bi + lane;
uint32_t am = __ballot_sync(0xFFFFFFFFu, i < c1);
if (i < c1) {
int e = int(Idx[i]);
uint32_t sm = __match_any_sync(am, e);
int rk = __popc(sm & ((1u << lane) - 1u)), ld = __ffs(sm) - 1;
int p = (e >= 0 && e < E) ? pos[e] : 0;
int d = p + rk;
__syncwarp(am);
if (lane == ld && e >= 0 && e < E) pos[e] = p + __popc(sm);
__syncwarp(am);
if (e >= 0 && e < E) {
STok[d] = i / K;
SW[d] = W[i];
Inv[i] = d;
}
}
}
}
template <bool OBF> __global__ __launch_bounds__(256, 4) void rt_bwd_w_k(const float* __restrict__ GSW, const int64_t*
        __restrict__ Inv, void* __restrict__ O, int64_t N) {
int64_t v = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x, st = static_cast<int64_t>(gridDim.x) * 256;
for (int64_t i = v; i < N; i += st) {
float g = GSW[Inv[i]];
if constexpr (OBF) reinterpret_cast<__nv_bfloat16*>(O)[i] = __float2bfloat16_rn(g);
else reinterpret_cast<float*>(O)[i] = g;
}
}
__global__ __launch_bounds__(256, 4) void cmp_cnt_k(const int64_t* __restrict__ Y, int32_t* __restrict__ C, int64_t N,
        int64_t ign, int64_t V) {
__shared__ int32_t sw[8];
int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
bool ok = (i < N) && (Y[i] != ign) && (Y[i] >= 0) && (Y[i] < V);
uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = __popc(m);
__syncthreads();
if (threadIdx.x == 0) {
int32_t s = 0;
for (int w = 0; w < 8; ++w) s += sw[w];
C[blockIdx.x] = s;
}
}
__global__ void cmp_scn_k(const int32_t* __restrict__ C, int32_t* __restrict__ O, int64_t* __restrict__ T, int64_t nc)
        {
if (threadIdx.x != 0) return;
int32_t a = 0;
for (int64_t b = 0; b < nc; ++b) {
O[b] = a;
a += C[b];
}
T[0] = a;
}
__global__ __launch_bounds__(256, 4) void cmp_sct_k(const int64_t* __restrict__ Y, const int32_t* __restrict__ O,
        int64_t* __restrict__ OI, int64_t N, int64_t ign, int64_t V) {
__shared__ int32_t sw[8];
int l = threadIdx.x & 31, w = threadIdx.x >> 5;
int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
bool ok = (i < N) && (Y[i] != ign) && (Y[i] >= 0) && (Y[i] < V);
uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
if (l == 0) sw[w] = __popc(m);
__syncthreads();
if (threadIdx.x == 0) {
int32_t a = O[blockIdx.x];
for (int k = 0; k < 8; ++k) {
int32_t c = sw[k];
sw[k] = a;
a += c;
}
}
__syncthreads();
if (ok) OI[sw[w] + __popc(m & ((1u << l) - 1u))] = i;
}
__global__ __launch_bounds__(256, 4) void chk_mask_k(const uint8_t* __restrict__ M, int32_t* __restrict__ Ok, int64_t
        S, int64_t win) {
int64_t q = blockIdx.x, b = blockIdx.y, lo = (win > 0 && q >= win) ? (q - win + 1) : 0;
const uint8_t* row = M + (b * S + q) * S;
int bad = 0;
for (int64_t k = threadIdx.x; k < S; k += 256) if ((row[k] != 0) != (k >= lo && k <= q)) {
bad = 1;
break;
}
if (__any_sync(0xFFFFFFFFu, bad)) Ok[0] = 0;
}
std::vector<torch::Tensor> rmsnorm_fwd_cuda(torch::Tensor x, c10::optional<torch::Tensor> wo, double eps, double woff,
        bool m32) {
c10::cuda::CUDAGuard g(x.device());
int64_t M = x.size(0), D = x.size(1);
auto y = torch::empty_like(x), rs = torch::empty({M}, x.options().dtype(torch::kFloat32));
if (!M || !D) return {y, rs};
bool hw = wo.has_value() && wo->defined();
auto* xp = cbf(x);
auto* wp = hw ? cbf(*wo) : nullptr;
auto* yp = pbf(y);
bool v128 = !((reinterpret_cast<uintptr_t>(xp) | reinterpret_cast<uintptr_t>(yp) | (hw ? reinterpret_cast<uintptr_t>(
        wp) : 0u)) & 15u) && !((D * 2) & 15);
rms_fwd_k<<<std::min<int64_t>(M, num_sms_cur() * 2), 256, 0, at::cuda::getCurrentCUDAStream(x.device().index())>>>(xp,
        wp, yp, rs.data_ptr<float>(), M, D, float(eps), float(woff), hw, m32, v128);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {y, rs};
}
std::vector<torch::Tensor> rmsnorm_bwd_cuda(torch::Tensor dy, torch::Tensor x, c10::optional<torch::Tensor> wo,
        torch::Tensor rs, double woff, bool ndw, bool obf) {
c10::cuda::CUDAGuard g(x.device());
int64_t M = x.size(0), D = x.size(1), grid = std::min<int64_t>(M, num_sms_cur() * 2);
bool hw = wo.has_value() && wo->defined(), us = hw && ndw;
auto f32 = x.options().dtype(torch::kFloat32);
auto odt = obf ? x.options().dtype(torch::kBFloat16) : f32;
auto dx = torch::empty_like(x), dw = us ? torch::empty({D}, odt) : torch::empty({0}, odt);
if (!M || !D) return {dx, dw};
auto part = us ? torch::empty({grid, D}, f32) : torch::empty({0}, f32);
auto* dyp = cbf(dy);
auto* xp = cbf(x);
auto* wp = hw ? cbf(*wo) : nullptr;
auto* dxp = pbf(dx);
bool v128 = !((reinterpret_cast<uintptr_t>(dyp) | reinterpret_cast<uintptr_t>(xp) | reinterpret_cast<uintptr_t>(dxp) |
        (hw ? reinterpret_cast<uintptr_t>(wp) : 0u)) & 15u) && !((D * 2) & 15);
size_t sm = us ? size_t(D * 4) : 0u;
if (sm > 49152u) cudaFuncSetAttribute(rms_bwd_k, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm));
auto st = at::cuda::getCurrentCUDAStream(x.device().index());
rms_bwd_k<<<grid, 256, sm, st>>>(dyp, xp, wp, rs.data_ptr<float>(), dxp, us ? part.data_ptr<float>() : nullptr, M, D,
        float(woff), hw, ndw, v128);
if (us) launch_dw_red(part.data_ptr<float>(), dw, grid, D, D, st);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {dx, dw};
}
torch::Tensor glu_act_fwd_cuda(torch::Tensor g, torch::Tensor u, int64_t act) {
c10::cuda::CUDAGuard gd(g.device());
auto o = torch::empty_like(g);
int64_t N = g.numel();
if (!N) return o;
int64_t W = g.size(-1), nr = N / W;
bool v128 = !((reinterpret_cast<uintptr_t>(cbf(g)) | reinterpret_cast<uintptr_t>(cbf(u)) |
        reinterpret_cast<uintptr_t>(pbf(o))) & 15u) && !((W * 2) & 15);
auto st = at::cuda::getCurrentCUDAStream(g.device().index());
int64_t gr = std::min<int64_t>(nr, num_sms_cur() * 8);
if (act == 0) glu_s_fwd_k<0><<<gr, 256, 0, st>>>(cbf(g), cbf(u), pbf(o), nr, W, W, W, W, v128);
else glu_s_fwd_k<1><<<gr, 256, 0, st>>>(cbf(g), cbf(u), pbf(o), nr, W, W, W, W, v128);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return o;
}
std::vector<torch::Tensor> glu_act_bwd_cuda(torch::Tensor do_, torch::Tensor g, torch::Tensor u, int64_t act) {
c10::cuda::CUDAGuard gd(g.device());
auto dg = torch::empty_like(g), du = torch::empty_like(u);
int64_t N = g.numel();
if (!N) return {dg, du};
int64_t W = g.size(-1), nr = N / W;
bool v128 = !((reinterpret_cast<uintptr_t>(cbf(g)) | reinterpret_cast<uintptr_t>(cbf(u)) |
        reinterpret_cast<uintptr_t>(cbf(do_)) | reinterpret_cast<uintptr_t>(pbf(dg)) | reinterpret_cast<uintptr_t>(
        pbf(du))) & 15u) && !((W * 2) & 15);
auto st = at::cuda::getCurrentCUDAStream(g.device().index());
int64_t gr = std::min<int64_t>(nr, num_sms_cur() * 8);
if (act == 0) glu_s_bwd_k<0, false><<<gr, 256, 0, st>>>(cbf(g), cbf(u), cbf(do_), pbf(dg), pbf(du), nullptr, nr, W, W,
        W, W, W, W, 0, v128);
else glu_s_bwd_k<1, false><<<gr, 256, 0, st>>>(cbf(g), cbf(u), cbf(do_), pbf(dg), pbf(du), nullptr, nr, W, W, W, W, W,
        W, 0, v128);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {dg, du};
}
void glu_strided_fwd_cuda(torch::Tensor g, torch::Tensor u, torch::Tensor o, int64_t act) {
c10::cuda::CUDAGuard gd(g.device());
int64_t nr = g.size(0), W = g.size(1);
if (!nr || !W) return;
int64_t sg = g.stride(0), su = u.stride(0), so = o.stride(0);
bool v128 = !((reinterpret_cast<uintptr_t>(cbf(g)) | reinterpret_cast<uintptr_t>(cbf(u)) |
        reinterpret_cast<uintptr_t>(pbf(o))) & 15u) && !(((sg | su | so) * 2) & 15);
auto st = at::cuda::getCurrentCUDAStream(g.device().index());
int64_t gr = std::min<int64_t>(nr, num_sms_cur() * 8);
if (act == 0) glu_s_fwd_k<0><<<gr, 256, 0, st>>>(cbf(g), cbf(u), pbf(o), nr, W, sg, su, so, v128);
else glu_s_fwd_k<1><<<gr, 256, 0, st>>>(cbf(g), cbf(u), pbf(o), nr, W, sg, su, so, v128);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void glu_strided_bwd_recompute_cuda(torch::Tensor g, torch::Tensor u, torch::Tensor do_, torch::Tensor dg,
        torch::Tensor du, c10::optional<torch::Tensor> ao, int64_t act) {
c10::cuda::CUDAGuard gd(g.device());
int64_t nr = g.size(0), W = g.size(1);
if (!nr || !W) return;
bool em = ao.has_value() && ao->defined();
auto* ap = em ? pbf(*ao) : nullptr;
int64_t sa = em ? ao->stride(0) : 0, sg = g.stride(0), su = u.stride(0), sdo = do_.stride(0), sdg = dg.stride(0), sdu =
        du.stride(0);
bool v128 = !((reinterpret_cast<uintptr_t>(cbf(g)) | reinterpret_cast<uintptr_t>(cbf(u)) |
        reinterpret_cast<uintptr_t>(cbf(do_)) | reinterpret_cast<uintptr_t>(pbf(dg)) | reinterpret_cast<uintptr_t>(
        pbf(du)) | (em ? reinterpret_cast<uintptr_t>(ap) : 0u)) & 15u) && !(((sg | su | sdo | sdg | sdu | sa) * 2) &
        15);
auto st = at::cuda::getCurrentCUDAStream(g.device().index());
int64_t gr = std::min<int64_t>(nr, num_sms_cur() * 8);
if (act == 0 && em) glu_s_bwd_k<0, true><<<gr, 256, 0, st>>>(cbf(g), cbf(u), cbf(do_), pbf(dg), pbf(du), ap, nr, W, sg,
        su, sdo, sdg, sdu, sa, v128);
else if (act == 0) glu_s_bwd_k<0, false><<<gr, 256, 0, st>>>(cbf(g), cbf(u), cbf(do_), pbf(dg), pbf(du), nullptr, nr,
        W, sg, su, sdo, sdg, sdu, 0, v128);
else if (em) glu_s_bwd_k<1, true><<<gr, 256, 0, st>>>(cbf(g), cbf(u), cbf(do_), pbf(dg), pbf(du), ap, nr, W, sg, su,
        sdo, sdg, sdu, sa, v128);
else glu_s_bwd_k<1, false><<<gr, 256, 0, st>>>(cbf(g), cbf(u), cbf(do_), pbf(dg), pbf(du), nullptr, nr, W, sg, su, sdo,
        sdg, sdu, 0, v128);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
torch::Tensor moe_gather_permute_fwd_cuda(torch::Tensor tok, torch::Tensor idx) {
c10::cuda::CUDAGuard gd(tok.device());
int64_t nv = idx.size(0), H = tok.size(1), rb = H * tok.element_size();
auto o = torch::empty({nv, H}, tok.options());
if (!nv || !rb) return o;
auto* tp = reinterpret_cast<const uint8_t*>(tok.data_ptr());
auto* op = reinterpret_cast<uint8_t*>(o.data_ptr());
bool v128 = !((reinterpret_cast<uintptr_t>(tp) | reinterpret_cast<uintptr_t>(op)) & 15u) && !(rb & 15);
moe_gp_k<<<std::min<int64_t>(nv, num_sms_cur() * 8), 256, 0, at::cuda::getCurrentCUDAStream(tok.device().index())>>>(
        tp, idx.data_ptr<int64_t>(), op, nv, rb, v128);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return o;
}
torch::Tensor moe_gather_reduce_cuda(torch::Tensor src, torch::Tensor inv) {
c10::cuda::CUDAGuard gd(src.device());
int64_t nt = inv.size(0), tk = inv.size(1), H = src.size(1), nv = src.size(0);
auto o = torch::empty({nt, H}, src.options());
if (!nt || !H) return o;
bool v128 = !((reinterpret_cast<uintptr_t>(cbf(src)) | reinterpret_cast<uintptr_t>(pbf(o))) & 15u) && !((H * 2) & 15);
moe_gr_k<false><<<std::min<int64_t>(nt, num_sms_cur() * 8), 256, 0, at::cuda::getCurrentCUDAStream(src.device().index(
        ))>>>(cbf(src), nullptr, inv.data_ptr<int64_t>(), pbf(o), nt, tk, H, nv, v128);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return o;
}
torch::Tensor moe_weighted_unpermute_fwd_cuda(torch::Tensor src, torch::Tensor w, torch::Tensor inv) {
c10::cuda::CUDAGuard gd(src.device());
int64_t nt = inv.size(0), tk = inv.size(1), H = src.size(1), nv = src.size(0);
auto o = torch::empty({nt, H}, src.options());
if (!nt || !H) return o;
bool v128 = !((reinterpret_cast<uintptr_t>(cbf(src)) | reinterpret_cast<uintptr_t>(pbf(o))) & 15u) && !((H * 2) & 15);
moe_gr_k<true><<<std::min<int64_t>(nt, num_sms_cur() * 8), 256, 0, at::cuda::getCurrentCUDAStream(src.device().index(
        ))>>>(cbf(src), w.data_ptr<float>(), inv.data_ptr<int64_t>(), pbf(o), nt, tk, H, nv, v128);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return o;
}
std::vector<torch::Tensor> moe_weighted_unpermute_bwd_cuda(torch::Tensor go, c10::optional<torch::Tensor> eoo,
        torch::Tensor w, torch::Tensor tok, bool ngw) {
c10::cuda::CUDAGuard gd(go.device());
int64_t ns = tok.size(0), H = go.size(1), gos = go.stride(0);
auto ge = torch::empty({ns, H}, go.options()), gw = torch::empty({ngw ? ns : 0}, go.options().dtype(torch::kFloat32));
if (!ns || !H) return {ge, gw};
const __nv_bfloat16* ep = (ngw && eoo.has_value() && eoo->defined()) ? cbf(*eoo) : nullptr;
bool v128 = !((reinterpret_cast<uintptr_t>(cbf(go)) | reinterpret_cast<uintptr_t>(pbf(ge)) | (ep ?
        reinterpret_cast<uintptr_t>(ep) : 0u)) & 15u) && !(((H | gos) * 2) & 15);
auto st = at::cuda::getCurrentCUDAStream(go.device().index());
int64_t gr = std::min<int64_t>(ns, num_sms_cur() * 8);
if (ngw) moe_wu_bwd_k<true><<<gr, 256, 0, st>>>(cbf(go), ep, w.data_ptr<float>(), tok.data_ptr<int64_t>(), pbf(ge),
        gw.data_ptr<float>(), ns, H, gos, v128);
else moe_wu_bwd_k<false><<<gr, 256, 0, st>>>(cbf(go), nullptr, w.data_ptr<float>(), tok.data_ptr<int64_t>(), pbf(ge),
        nullptr, ns, H, gos, v128);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {ge, gw};
}
std::vector<torch::Tensor> moe_router_softmax_topk_fwd_cuda(torch::Tensor l, int64_t tk, c10::optional<torch::Tensor>
        so) {
c10::cuda::CUDAGuard gd(l.device());
int64_t Tr = l.size(0), E = l.size(1);
auto f32 = l.options().dtype(torch::kFloat32);
auto ow = torch::empty({Tr, tk}, f32), nw = torch::empty({Tr, tk}, f32), oi = torch::empty({Tr, tk}, l.options(
        ).dtype(torch::kLong));
if (!Tr) return {ow, nw, oi};
bool hs = so.has_value() && so->defined();
int64_t gr = std::min<int64_t>((Tr + 3) / 4, num_sms_cur() * 8);
auto st = at::cuda::getCurrentCUDAStream(l.device().index());
if (l.scalar_type() == torch::kBFloat16) {
if (hs) rtr_fwd_k<__nv_bfloat16, true><<<gr, 128, 0, st>>>(cbf(l), cbf(*so), ow.data_ptr<float>(), nw.data_ptr<float>(
        ), oi.data_ptr<int64_t>(), Tr, E, tk);
else rtr_fwd_k<__nv_bfloat16, false><<<gr, 128, 0, st>>>(cbf(l), nullptr, ow.data_ptr<float>(), nw.data_ptr<float>(),
        oi.data_ptr<int64_t>(), Tr, E, tk);
}
else {
if (hs) rtr_fwd_k<float, true><<<gr, 128, 0, st>>>(l.data_ptr<float>(), so->data_ptr<float>(), ow.data_ptr<float>(),
        nw.data_ptr<float>(), oi.data_ptr<int64_t>(), Tr, E, tk);
else rtr_fwd_k<float, false><<<gr, 128, 0, st>>>(l.data_ptr<float>(), nullptr, ow.data_ptr<float>(),
        nw.data_ptr<float>(), oi.data_ptr<int64_t>(), Tr, E, tk);
}
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {ow, nw, oi};
}
std::vector<torch::Tensor> moe_router_softmax_topk_bwd_cuda(torch::Tensor gw, torch::Tensor nw, torch::Tensor idx,
        c10::optional<torch::Tensor> so, int64_t E, torch::ScalarType ldt, bool nds, bool obf) {
c10::cuda::CUDAGuard gd(gw.device());
int64_t Tr = gw.size(0), tk = gw.size(1);
bool hs = so.has_value() && so->defined();
auto f32 = gw.options().dtype(torch::kFloat32);
auto odt = obf ? gw.options().dtype(torch::kBFloat16) : f32;
auto dl = torch::empty({Tr, E}, gw.options().dtype(ldt)), ds = (hs && nds) ? torch::zeros({E}, odt) : torch::empty({0},
        odt);
if (!Tr) return {dl, ds};
int64_t gr = std::min<int64_t>((Tr + 3) / 4, num_sms_cur() * 2);
auto part = (hs && nds) ? torch::empty({gr, E}, f32) : torch::empty({0}, f32);
auto st = at::cuda::getCurrentCUDAStream(gw.device().index());
size_t sm = (hs && nds) ? size_t(4 * E * 4) : 0u;
if (ldt == torch::kBFloat16) {
if (hs && nds) rtr_bwd_k<__nv_bfloat16, true, true><<<gr, 128, sm, st>>>(gw.data_ptr<float>(), nw.data_ptr<float>(),
        idx.data_ptr<int64_t>(), cbf(*so), pbf(dl), part.data_ptr<float>(), Tr, E, tk);
else if (hs) rtr_bwd_k<__nv_bfloat16, true, false><<<gr, 128, 0, st>>>(gw.data_ptr<float>(), nw.data_ptr<float>(),
        idx.data_ptr<int64_t>(), cbf(*so), pbf(dl), nullptr, Tr, E, tk);
else rtr_bwd_k<__nv_bfloat16, false, false><<<gr, 128, 0, st>>>(gw.data_ptr<float>(), nw.data_ptr<float>(),
        idx.data_ptr<int64_t>(), nullptr, pbf(dl), nullptr, Tr, E, tk);
}
else {
if (hs && nds) rtr_bwd_k<float, true, true><<<gr, 128, sm, st>>>(gw.data_ptr<float>(), nw.data_ptr<float>(),
        idx.data_ptr<int64_t>(), so->data_ptr<float>(), dl.data_ptr<float>(), part.data_ptr<float>(), Tr, E, tk);
else if (hs) rtr_bwd_k<float, true, false><<<gr, 128, 0, st>>>(gw.data_ptr<float>(), nw.data_ptr<float>(),
        idx.data_ptr<int64_t>(), so->data_ptr<float>(), dl.data_ptr<float>(), nullptr, Tr, E, tk);
else rtr_bwd_k<float, false, false><<<gr, 128, 0, st>>>(gw.data_ptr<float>(), nw.data_ptr<float>(),
        idx.data_ptr<int64_t>(), nullptr, dl.data_ptr<float>(), nullptr, Tr, E, tk);
}
if (hs && nds) launch_dw_red(part.data_ptr<float>(), ds, gr, E, E, st);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {dl, ds};
}
void rowwise_softcap_ce_inplace_cuda(torch::Tensor l, torch::Tensor y, torch::Tensor lo, c10::optional<torch::Tensor>
        ao, c10::optional<torch::Tensor> gso, int64_t ign, double cap, bool hsc, bool wg) {
c10::cuda::CUDAGuard gd(l.device());
int64_t M = l.size(0), V = l.size(1);
if (!M || !V) return;
float cf = float(cap), icf = hsc ? (1.0f / cf) : 1.0f;
float* ap = (ao.has_value() && ao->defined()) ? ao->data_ptr<float>() : nullptr;
const float* gp = (gso.has_value() && gso->defined()) ? gso->data_ptr<float>() : nullptr;
int64_t gr = std::min<int64_t>(M, num_sms_cur() * 2);
bool v128 = !(reinterpret_cast<uintptr_t>(pbf(l)) & 15u) && !((V * 2) & 15);
auto st = at::cuda::getCurrentCUDAStream(l.device().index());
if (hsc && wg) ce_bf16_k<true, true><<<gr, 512, 0, st>>>(pbf(l), y.data_ptr<int64_t>(), lo.data_ptr<float>(), ap, gp,
        M, V, ign, cf, icf, v128);
else if (hsc) ce_bf16_k<true, false><<<gr, 512, 0, st>>>(pbf(l), y.data_ptr<int64_t>(), lo.data_ptr<float>(), ap, gp,
        M, V, ign, cf, icf, v128);
else if (wg) ce_bf16_k<false, true><<<gr, 512, 0, st>>>(pbf(l), y.data_ptr<int64_t>(), lo.data_ptr<float>(), ap, gp, M,
        V, ign, cf, icf, v128);
else ce_bf16_k<false, false><<<gr, 512, 0, st>>>(pbf(l), y.data_ptr<int64_t>(), lo.data_ptr<float>(), ap, gp, M, V,
        ign, cf, icf, v128);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void maybe_scale_bf16_inplace_cuda(torch::Tensor t, torch::Tensor sf) {
c10::cuda::CUDAGuard gd(t.device());
int64_t N = t.numel();
if (!N) return;
auto st = at::cuda::getCurrentCUDAStream(t.device().index());
int64_t gr = std::min<int64_t>((N + 2047) / 2048, num_sms_cur() * 4);
maybe_scale_bf16_k<<<gr, 256, 0, st>>>(pbf(t), N, sf.data_ptr<float>());
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
std::vector<torch::Tensor> moe_route_sort_cuda(torch::Tensor idx, torch::Tensor w, int64_t E) {
c10::cuda::CUDAGuard gd(idx.device());
int64_t Tr = idx.size(0), K = idx.size(1), N = Tr * K;
auto i64 = idx.options().dtype(torch::kLong), i32 = idx.options().dtype(torch::kInt32), f32 = idx.options().dtype(
        torch::kFloat32);
auto stok = torch::empty({N}, i64), inv = torch::empty({Tr, K}, i64);
auto sw = torch::empty({N}, f32), offs = torch::zeros({E}, i32);
if (!N) return {stok, sw, inv, offs};
int64_t nc = std::min<int64_t>((N + 255) / 256, int64_t(num_sms_cur()));
auto B = torch::empty({nc, E}, i32);
auto st = at::cuda::getCurrentCUDAStream(idx.device().index());
rt_cnt_k<<<nc, 32, 0, st>>>(idx.data_ptr<int64_t>(), B.data_ptr<int32_t>(), N, E);
rt_scan_k<<<1, 256, 0, st>>>(B.data_ptr<int32_t>(), offs.data_ptr<int32_t>(), nc, E);
rt_sct_k<<<nc, 32, 0, st>>>(idx.data_ptr<int64_t>(), w.data_ptr<float>(), B.data_ptr<int32_t>(),
        stok.data_ptr<int64_t>(), sw.data_ptr<float>(), inv.data_ptr<int64_t>(), N, K, E);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {stok, sw, inv, offs};
}
torch::Tensor moe_route_bwd_w_cuda(torch::Tensor g_sw, torch::Tensor inv, bool obf) {
c10::cuda::CUDAGuard gd(g_sw.device());
int64_t N = inv.numel();
auto odt = obf ? g_sw.options().dtype(torch::kBFloat16) : g_sw.options().dtype(torch::kFloat32);
auto out = torch::empty(inv.sizes(), odt);
if (!N) return out;
auto st = at::cuda::getCurrentCUDAStream(g_sw.device().index());
int64_t gr = std::min<int64_t>((N + 255) / 256, num_sms_cur() * 8);
if (obf) rt_bwd_w_k<true><<<gr, 256, 0, st>>>(g_sw.data_ptr<float>(), inv.data_ptr<int64_t>(), out.data_ptr(), N);
else rt_bwd_w_k<false><<<gr, 256, 0, st>>>(g_sw.data_ptr<float>(), inv.data_ptr<int64_t>(), out.data_ptr(), N);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return out;
}
void compact_active_labels_cuda(torch::Tensor y, int64_t ign, int64_t V, torch::Tensor oi, torch::Tensor oc) {
c10::cuda::CUDAGuard gd(y.device());
int64_t N = y.numel();
auto st = at::cuda::getCurrentCUDAStream(y.device().index());
if (!N) {
oc.zero_();
return;
}
int64_t nc = (N + 255) / 256;
auto i32 = y.options().dtype(torch::kInt32);
auto cnt = torch::empty({nc}, i32), off = torch::empty({nc}, i32);
cmp_cnt_k<<<nc, 256, 0, st>>>(y.data_ptr<int64_t>(), cnt.data_ptr<int32_t>(), N, ign, V);
cmp_scn_k<<<1, 1, 0, st>>>(cnt.data_ptr<int32_t>(), off.data_ptr<int32_t>(), oc.data_ptr<int64_t>(), nc);
cmp_sct_k<<<nc, 256, 0, st>>>(y.data_ptr<int64_t>(), off.data_ptr<int32_t>(), oi.data_ptr<int64_t>(), N, ign, V);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
torch::Tensor check_plain_causal_mask_cuda(torch::Tensor m, int64_t win) {
c10::cuda::CUDAGuard gd(m.device());
auto ok = torch::ones({1}, m.options().dtype(torch::kInt32));
int64_t B = m.size(0), S = m.size(2);
if (!B || !S) return ok;
chk_mask_k<<<dim3(unsigned(S), unsigned(B)), 256, 0, at::cuda::getCurrentCUDAStream(m.device().index())>>>(
        reinterpret_cast<const uint8_t*>(m.data_ptr<bool>()), ok.data_ptr<int32_t>(), S, win);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return ok;
}
std::vector<torch::Tensor> qkv_norm_rope_bshd_to_bhsd_fwd_cuda(torch::Tensor q, torch::Tensor k,
        c10::optional<torch::Tensor> vo, c10::optional<torch::Tensor> qwo, c10::optional<torch::Tensor> kwo,
        c10::optional<torch::Tensor> vwo, torch::Tensor c, torch::Tensor sn, double eq, double ek, double ev) {
c10::cuda::CUDAGuard gd(q.device());
int64_t B = q.size(0), S = q.size(1), Hq = q.size(2), D = q.size(3), Hkv = k.size(2);
auto qo = torch::empty({B, Hq, S, D}, q.options()), ko = torch::empty({B, Hkv, S, D}, k.options()), vout =
        torch::empty({B, Hkv, S, D}, k.options());
auto f32 = q.options().dtype(torch::kFloat32);
auto rq = torch::empty({B, S, Hq}, f32), rk = torch::empty({B, S, Hkv}, f32), rv = torch::empty({B, S, Hkv}, f32);
auto* vp = (vo.has_value() && vo->defined()) ? cbf(*vo) : nullptr;
auto* qwp = (qwo.has_value() && qwo->defined()) ? cbf(*qwo) : nullptr;
auto* kwp = (kwo.has_value() && kwo->defined()) ? cbf(*kwo) : nullptr;
auto* vwp = (vwo.has_value() && vwo->defined()) ? cbf(*vwo) : nullptr;
int64_t csb = (c.size(0) == 1) ? 0 : c.stride(0), css = c.stride(1), wpc = (D == 256) ? 8 : 4, gr = std::min<int64_t>(
        (B * S * (Hq + 2 * Hkv) + wpc - 1) / wpc, num_sms_cur() * 8);
bool f32c = (c.scalar_type() == torch::kFloat32);
auto st = at::cuda::getCurrentCUDAStream(q.device().index());
#define LQKVF(NL, CF) qkv_fwd_k<NL, CF><<<gr, 128, 0, st>>>(cbf(q), cbf(k), vp, qwp, kwp, vwp, c.data_ptr(), sn.data_ptr(), pbf(qo), pbf(ko), pbf(vout), rq.data_ptr<float>(), rk.data_ptr<float>(), rv.data_ptr<float>(), B, S, Hq, Hkv, csb, css, float(eq), float(ek), float(ev))
if (D == 256) {
    if (f32c) LQKVF(16, true);
    else LQKVF(16, false);
}
else {
    if (f32c) LQKVF(32, true);
    else LQKVF(32, false);
}
#undef LQKVF
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {qo, ko, vout, rq, rk, rv};
}
std::vector<torch::Tensor> qkv_norm_rope_bshd_to_bhsd_bwd_cuda(torch::Tensor dqo, torch::Tensor dko, torch::Tensor dvo,
        torch::Tensor q, torch::Tensor k, c10::optional<torch::Tensor> vo, c10::optional<torch::Tensor> qwo,
        c10::optional<torch::Tensor> kwo, c10::optional<torch::Tensor> vwo, torch::Tensor rq, torch::Tensor rk,
        torch::Tensor rv, torch::Tensor c, torch::Tensor sn, bool ndq, bool ndk, bool ndv, bool qbf, bool kbf, bool
        vbf) {
c10::cuda::CUDAGuard gd(q.device());
int64_t B = q.size(0), S = q.size(1), Hq = q.size(2), D = q.size(3), Hkv = k.size(2);
bool keqv = !(vo.has_value() && vo->defined());
auto dqi = torch::empty_like(q), dki = torch::empty_like(k), dvi = keqv ? torch::empty({0}, k.options()) :
        torch::empty_like(*vo);
int64_t wpc = (D == 256) ? 8 : 4, nqc = std::min<int64_t>((B * S * Hq + wpc - 1) / wpc, num_sms_cur() * 2), nkc =
        std::min<int64_t>((B * S * Hkv + wpc - 1) / wpc, num_sms_cur()), nvc = keqv ? 0 : nkc;
auto f32 = q.options().dtype(torch::kFloat32);
auto bf = q.options().dtype(torch::kBFloat16);
auto dwqp = ndq ? torch::empty({nqc, D}, f32) : torch::empty({0}, f32), dwkp = ndk ? torch::empty({nkc, D}, f32) :
        torch::empty({0}, f32), dwvp = (!keqv && ndv) ? torch::empty({nvc, D}, f32) : torch::empty({0}, f32);
auto dwq = ndq ? torch::empty({D}, qbf ? bf : f32) : torch::empty({0}, f32), dwk = ndk ? torch::empty({D}, kbf ? bf :
        f32) : torch::empty({0}, f32), dwv = (!keqv && ndv) ? torch::empty({D}, vbf ? bf : f32) : torch::empty({0},
        f32);
auto* vp = keqv ? nullptr : cbf(*vo);
auto* qwp = (qwo.has_value() && qwo->defined()) ? cbf(*qwo) : nullptr;
auto* kwp = (kwo.has_value() && kwo->defined()) ? cbf(*kwo) : nullptr;
auto* vwp = (vwo.has_value() && vwo->defined()) ? cbf(*vwo) : nullptr;
int64_t csb = (c.size(0) == 1) ? 0 : c.stride(0), css = c.stride(1);
bool f32c = (c.scalar_type() == torch::kFloat32);
size_t sm = (ndq || ndk || ndv) ? size_t(wpc * D * 4) : 0u;
auto st = at::cuda::getCurrentCUDAStream(q.device().index());
#define LQKVB(NL, CF) qkv_bwd_k<NL, CF><<<nqc + nkc + nvc, 128, sm, st>>>(cbf(dqo), cbf(dko), cbf(dvo), cbf(q), cbf(k), vp, qwp, kwp, vwp, rq.data_ptr<float>(), rk.data_ptr<float>(), rv.data_ptr<float>(), c.data_ptr(), sn.data_ptr(), pbf(dqi), pbf(dki), keqv ? nullptr : pbf(dvi), ndq ? dwqp.data_ptr<float>() : nullptr, ndk ? dwkp.data_ptr<float>() : nullptr, (!keqv && ndv) ? dwvp.data_ptr<float>() : nullptr, B, S, Hq, Hkv, csb, css, nqc, nkc, nvc, ndq, ndk, (!keqv && ndv), keqv)
if (D == 256) {
    if (f32c) LQKVB(16, true);
    else LQKVB(16, false);
}
else {
    if (f32c) LQKVB(32, true);
    else LQKVB(32, false);
}
#undef LQKVB
if (ndq) launch_dw_red(dwqp.data_ptr<float>(), dwq, nqc, D, D, st);
if (ndk) launch_dw_red(dwkp.data_ptr<float>(), dwk, nkc, D, D, st);
if (!keqv && ndv) launch_dw_red(dwvp.data_ptr<float>(), dwv, nvc, D, D, st);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {dqi, dki, dvi, dwq, dwk, dwv};
}
std::vector<torch::Tensor> gemma4_post_attn_triple_norm_fwd_cuda(torch::Tensor a, torch::Tensor r, torch::Tensor wp,
        torch::Tensor w1, torch::Tensor wr, torch::Tensor w2, c10::optional<torch::Tensor> ro, double rs, double ep,
        double epre) {
c10::cuda::CUDAGuard gd(a.device());
int64_t N = a.size(0), H = a.size(1);
auto rm = torch::empty_like(a), o1 = torch::empty_like(a), orv = torch::empty_like(a), o2 = torch::empty_like(a), rp =
        torch::empty({N}, a.options().dtype(torch::kFloat32)), rmd = torch::empty({N}, a.options().dtype(
        torch::kFloat32));
bool hr = ro.has_value() && ro->defined();
g4_tri_fwd_k<<<std::min<int64_t>(N, num_sms_cur() * 2), 256, 0, at::cuda::getCurrentCUDAStream(a.device().index())>>>(
        cbf(a), cbf(r), cbf(wp), cbf(w1), cbf(wr), cbf(w2), hr ? ro->data_ptr() : nullptr, hr ? skind(*ro) : 2, float(
        rs), pbf(rm), pbf(o1), pbf(orv), pbf(o2), rp.data_ptr<float>(), rmd.data_ptr<float>(), N, H, float(ep), float(
        epre));
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {rm, o1, orv, o2, rp, rmd};
}
std::vector<torch::Tensor> gemma4_post_attn_triple_norm_bwd_cuda(torch::Tensor dm, torch::Tensor d1, torch::Tensor drt,
        torch::Tensor d2, torch::Tensor a, torch::Tensor rm, torch::Tensor wp, torch::Tensor w1, torch::Tensor wr,
        torch::Tensor w2, torch::Tensor rp, torch::Tensor rmd, c10::optional<torch::Tensor> ro, double rs, bool ndp,
        bool nd1, bool ndr, bool nd2, bool obf) {
c10::cuda::CUDAGuard gd(a.device());
int64_t N = a.size(0), H = a.size(1), gr = std::min<int64_t>(N, num_sms_cur() * 2);
auto da = torch::empty_like(a), dr = torch::empty_like(a);
bool adw = ndp || nd1 || ndr || nd2;
auto f32 = a.options().dtype(torch::kFloat32);
auto odt = obf ? a.options().dtype(torch::kBFloat16) : f32;
auto part = adw ? torch::empty({gr, 4 * H}, f32) : torch::empty({0}, f32), red = adw ? torch::empty({4 * H}, odt) :
        torch::empty({0}, odt);
size_t sm = adw ? size_t(4 * H * 4) : 0u;
if (sm > 49152u) cudaFuncSetAttribute(g4_tri_bwd_k, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm));
bool hr = ro.has_value() && ro->defined();
auto st = at::cuda::getCurrentCUDAStream(a.device().index());
g4_tri_bwd_k<<<gr, 256, sm, st>>>(cbf(dm), cbf(d1), cbf(drt), cbf(d2), cbf(a), cbf(rm), cbf(wp), cbf(w1), cbf(wr),
        cbf(w2), rp.data_ptr<float>(), rmd.data_ptr<float>(), hr ? ro->data_ptr() : nullptr, hr ? skind(*ro) : 2,
        float(rs), pbf(da), pbf(dr), adw ? part.data_ptr<float>() : nullptr, N, H, ndp, nd1, ndr, nd2);
if (adw) launch_dw_red(part.data_ptr<float>(), red, gr, 4 * H, 4 * H, st);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {da, dr, red};
}
std::vector<torch::Tensor> gemma4_add2_post_norm_res_scale_fwd_cuda(torch::Tensor h1, torch::Tensor h2, torch::Tensor
        r, torch::Tensor w1, torch::Tensor w2, torch::Tensor wp, c10::optional<torch::Tensor> lo, double eps1, double
        eps2, double epsp) {
c10::cuda::CUDAGuard gd(h1.device());
int64_t N = h1.size(0), H = h1.size(1);
auto f32 = h1.options().dtype(torch::kFloat32);
auto o = torch::empty_like(h1), r1 = torch::empty({N}, f32), r2 = torch::empty({N}, f32), rs = torch::empty({N}, f32);
bool hl = lo.has_value() && lo->defined();
g4_add2_fwd_k<<<std::min<int64_t>(N, num_sms_cur() * 2), 256, 0, at::cuda::getCurrentCUDAStream(h1.device().index(
        ))>>>(cbf(h1), cbf(h2), cbf(r), cbf(w1), cbf(w2), cbf(wp), hl ? lo->data_ptr() : nullptr, hl ? skind(*lo) : 2,
        pbf(o), r1.data_ptr<float>(), r2.data_ptr<float>(), rs.data_ptr<float>(), N, H, float(eps1), float(eps2),
        float(epsp));
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {o, r1, r2, rs};
}
__device__ __forceinline__ __nv_bfloat16 sr_bf16(float x, uint32_t n16) {
uint32_t b = __float_as_uint(x);
if ((b & 0x7FFFFFFFu) < 0x7F800000u) b += n16;
return __ushort_as_bfloat16(uint16_t(b >> 16));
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
template <bool GF32, bool FAST> __device__ __forceinline__ void adamw_lane4(uint32_t& px, uint32_t& py, uint32_t& eax,
        uint32_t& eay, uint32_t& eqx, uint32_t& eqy, const float gf[4], const uint32_t rv[4], bool hgs, float gsc,
        float b1, float b2, float ss, float ibc2, float rbc2, float eps, float wdf, float om1, float om2) {
float2 p0 = bf2_f2(px), p1 = bf2_f2(py), ea0 = bf2_f2(eax), ea1 = bf2_f2(eay), eq0 = bf2_f2(eqx), eq1 = bf2_f2(eqy);
float pf[4] = {p0.x, p0.y, p1.x, p1.y}, eaf[4] = {ea0.x, ea0.y, ea1.x, ea1.y}, eqf[4] = {eq0.x, eq0.y, eq1.x, eq1.y};
__nv_bfloat16 eo[4], qo[4], po[4];
#pragma unroll
for (int i = 0; i < 4; ++i) {
    float g = gf[i];
    if (hgs) {
        if constexpr (GF32) {
            g = __fmul_rn(g, gsc);
        }
        else {
            g = bf16_r(__fmul_rn(g, gsc));
        }
    }
    float ea = fmaf(om1, g, __fmul_rn(b1, eaf[i])), eq = fmaf(__fmul_rn(om2, g), g, __fmul_rn(b2, eqf[i]));
    eo[i] = __float2bfloat16_rn(ea);
    qo[i] = sr_bf16(eq, rv[i] >> 16);
    if constexpr (FAST) {
        float dn = fmaf(ptx_sqrt(eq), rbc2, eps);
        po[i] = sr_bf16(fmaf(pf[i], wdf, -(ss * ea) * ptx_rcp(dn)), rv[i] & 0xFFFFu);
    }
    else {
        float dn = __fadd_rn(__fdiv_rn(__fsqrt_rn(eq), ibc2), eps);
        po[i] = sr_bf16(pf[i] * wdf - __fdiv_rn(__fmul_rn(ss, ea), dn), rv[i] & 0xFFFFu);
    }
}
eax = uint32_t(__bfloat16_as_ushort(eo[0])) | (uint32_t(__bfloat16_as_ushort(eo[1])) << 16);
eay = uint32_t(__bfloat16_as_ushort(eo[2])) | (uint32_t(__bfloat16_as_ushort(eo[3])) << 16);
eqx = uint32_t(__bfloat16_as_ushort(qo[0])) | (uint32_t(__bfloat16_as_ushort(qo[1])) << 16);
eqy = uint32_t(__bfloat16_as_ushort(qo[2])) | (uint32_t(__bfloat16_as_ushort(qo[3])) << 16);
px = uint32_t(__bfloat16_as_ushort(po[0])) | (uint32_t(__bfloat16_as_ushort(po[1])) << 16);
py = uint32_t(__bfloat16_as_ushort(po[2])) | (uint32_t(__bfloat16_as_ushort(po[3])) << 16);
}
template <bool GF32, bool FAST> __global__ __launch_bounds__(256, 2) void adamw_sr_k(const int64_t* __restrict__ M,
        const float* __restrict__ HP, int64_t T, int64_t TB, const float* __restrict__ GS, const uint8_t* __restrict__
        SK, unsigned int* __restrict__ WIDX) {
if (SK && *SK) return;
__shared__ int64_t s_tb;
bool hgs = (GS != nullptr);
float gsc = 1.0f;
if (hgs) {
    gsc = *GS;
    if constexpr (!GF32) {
        gsc = bf16_r(gsc);
    }
}
const int64_t* fb = M + 6 * T;
while (true) {
    if (threadIdx.x == 0) s_tb = static_cast<int64_t>(atomicAdd(WIDX, 16u));
    __syncthreads();
    int64_t rb0 = s_tb;
    if (rb0 >= TB) break;
    int64_t rb1 = (rb0 + 16 < TB) ? (rb0 + 16) : TB;
    int64_t lo = 0, hi = T - 1;
    while (lo < hi) {
        int64_t mid = (lo + hi + 1) >> 1;
        if (fb[mid] <= rb0) lo = mid;
        else hi = mid - 1;
    }
    for (int64_t gb = rb0; gb < rb1; ) {
        while (lo + 1 < T && fb[lo + 1] <= gb) ++lo;
        int64_t cfb = fb[lo], nfb = (lo + 1 < T) ? fb[lo + 1] : TB, end_gb = (rb1 < nfb) ? rb1 : nfb;
        int64_t n = M[4 * T + lo];
        uint32_t k0 = uint32_t(M[5 * T + lo]);
        const float* h = HP + lo * 8;
        uint4 hu0 = ptx_ldg128(h), hu1 = ptx_ldg128(h + 4);
        float b1 = __uint_as_float(hu0.x), b2 = __uint_as_float(hu0.y), ss = __uint_as_float(hu0.z), ibc2 =
                __uint_as_float(hu0.w), eps = __uint_as_float(hu1.x), wdf = __uint_as_float(hu1.y), om1 =
                __uint_as_float(hu1.z), om2 = __uint_as_float(hu1.w), rbc2 = FAST ? ptx_rcp(ibc2) : 0.0f;
        __nv_bfloat16 *pp = reinterpret_cast<__nv_bfloat16*>(M[lo]), *eap = reinterpret_cast<__nv_bfloat16*>(M[2 * T +
                lo]), *eqp = reinterpret_cast<__nv_bfloat16*>(M[3 * T + lo]);
        uintptr_t gbase = uintptr_t(M[T + lo]);
        bool aln = !((uintptr_t(pp) | uintptr_t(eap) | uintptr_t(eqp) | gbase) & 15u);
        int64_t b0 = gb - cfb, b1_e = end_gb - cfb, full = n >> 11;
        int64_t f_end = aln ? (b0 < (b1_e < full ? b1_e : full) ? (b1_e < full ? b1_e : full) : b0) : b0;
        for (int64_t blk = b0; blk < f_end; ++blk) {
            int64_t off8 = (blk * 256 + threadIdx.x) * 8;
            uintptr_t ga = gbase + size_t(off8) * (GF32 ? 4u : 2u);
            uint32_t lane0 = uint32_t(off8 >> 2);
            uint4 pv = ld128_cs(pp + off8), eav = ld128_cs(eap + off8), eqv = ld128_cs(eqp + off8);
            uint32_t rv[4];
            float gf[4];
            if constexpr (GF32) {
                uint4 gv0 = ld128_cs(reinterpret_cast<const void*>(ga)), gv1 = ld128_cs(reinterpret_cast<const void*>(
                        ga + 16u));
                philox4(lane0, k0, rv);
                gf[0]=__uint_as_float(gv0.x);
                gf[1]=__uint_as_float(gv0.y);
                gf[2]=__uint_as_float(gv0.z);
                gf[3]=__uint_as_float(gv0.w);
                adamw_lane4<true, FAST>(pv.x, pv.y, eav.x, eav.y, eqv.x, eqv.y, gf, rv, hgs, gsc, b1, b2, ss, ibc2,
                        rbc2, eps, wdf, om1, om2);
                philox4(lane0 + 1u, k0, rv);
                gf[0]=__uint_as_float(gv1.x);
                gf[1]=__uint_as_float(gv1.y);
                gf[2]=__uint_as_float(gv1.z);
                gf[3]=__uint_as_float(gv1.w);
                adamw_lane4<true, FAST>(pv.z, pv.w, eav.z, eav.w, eqv.z, eqv.w, gf, rv, hgs, gsc, b1, b2, ss, ibc2,
                        rbc2, eps, wdf, om1, om2);
            }
            else {
                uint4 gv = ld128_cs(reinterpret_cast<const void*>(ga));
                philox4(lane0, k0, rv);
                float2 t0 = bf2_f2(gv.x), t1 = bf2_f2(gv.y);
                gf[0]=t0.x;
                gf[1]=t0.y;
                gf[2]=t1.x;
                gf[3]=t1.y;
                adamw_lane4<false, FAST>(pv.x, pv.y, eav.x, eav.y, eqv.x, eqv.y, gf, rv, hgs, gsc, b1, b2, ss, ibc2,
                        rbc2, eps, wdf, om1, om2);
                philox4(lane0 + 1u, k0, rv);
                t0 = bf2_f2(gv.z);
                t1 = bf2_f2(gv.w);
                gf[0]=t0.x;
                gf[1]=t0.y;
                gf[2]=t1.x;
                gf[3]=t1.y;
                adamw_lane4<false, FAST>(pv.z, pv.w, eav.z, eav.w, eqv.z, eqv.w, gf, rv, hgs, gsc, b1, b2, ss, ibc2,
                        rbc2, eps, wdf, om1, om2);
            }
            st128_cs(eap + off8, eav);
            st128_cs(eqp + off8, eqv);
            st128_cs(pp + off8, pv);
        }
        for (int64_t blk = f_end; blk < b1_e; ++blk) {
            int64_t off8 = (blk * 256 + threadIdx.x) * 8;
            if (off8 >= n) continue;
            uint32_t lane0 = uint32_t(off8 >> 2);
#pragma unroll 1
for (int u = 0; u < 2; ++u) {
    int64_t off4 = off8 + u * 4;
    if (off4 >= n) break;
    uint32_t rv[4];
    philox4(lane0 + uint32_t(u), k0, rv);
#pragma unroll
for (int i = 0; i < 4; ++i) if (off4 + i < n) {
    int64_t ix = off4 + i;
    float g;
    if constexpr (GF32) {
        g = reinterpret_cast<const float*>(gbase)[ix];
    }
    else {
        g = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(gbase)[ix]);
    }
    if (hgs) {
        if constexpr (GF32) {
            g = __fmul_rn(g, gsc);
        }
        else {
            g = bf16_r(__fmul_rn(g, gsc));
        }
    }
    float ea = fmaf(om1, g, __fmul_rn(b1, __bfloat162float(eap[ix]))), eq = fmaf(__fmul_rn(om2, g), g, __fmul_rn(b2,
            __bfloat162float(eqp[ix])));
    eap[ix] = __float2bfloat16_rn(ea);
    eqp[ix] = sr_bf16(eq, rv[i] >> 16);
    if constexpr (FAST) {
        float dn = fmaf(ptx_sqrt(eq), rbc2, eps);
        pp[ix] = sr_bf16(fmaf(__bfloat162float(pp[ix]), wdf, -(ss * ea) * ptx_rcp(dn)), rv[i] & 0xFFFFu);
    }
    else {
        float dn = __fadd_rn(__fdiv_rn(__fsqrt_rn(eq), ibc2), eps);
        pp[ix] = sr_bf16(__bfloat162float(pp[ix]) * wdf - __fdiv_rn(__fmul_rn(ss, ea), dn), rv[i] & 0xFFFFu);
    }
}
}
}
gb = end_gb;
}
}
}
void adamw_bf16_sr_multi_cuda(torch::Tensor meta, torch::Tensor hparams, int64_t num_tensors, int64_t total_blks, bool
        grad_f32, int64_t grid_mult, c10::optional<torch::Tensor> gs_opt, c10::optional<torch::Tensor> skip_opt) {
if (!num_tensors || !total_blks) return;
c10::cuda::CUDAGuard gd(meta.device());
const float* gs = (gs_opt.has_value() && gs_opt->defined()) ? gs_opt->data_ptr<float>() : nullptr;
const uint8_t* sk = (skip_opt.has_value() && skip_opt->defined()) ? reinterpret_cast<const uint8_t*>(
        skip_opt->data_ptr<bool>()) : nullptr;
auto st = at::cuda::getCurrentCUDAStream(meta.device().index());
auto wi = torch::zeros({1}, meta.options().dtype(torch::kInt32));
unsigned int* wp = reinterpret_cast<unsigned int*>(wi.data_ptr<int32_t>());
bool fast = (num_tensors > 16);
int64_t gr = std::min<int64_t>((total_blks + 15) / 16, num_sms_cur() * std::max<int64_t>(1, grid_mult));
if (grad_f32 && fast) adamw_sr_k<true, true><<<gr, 256, 0, st>>>(meta.data_ptr<int64_t>(), hparams.data_ptr<float>(),
        num_tensors, total_blks, gs, sk, wp);
else if (grad_f32) adamw_sr_k<true, false><<<gr, 256, 0, st>>>(meta.data_ptr<int64_t>(), hparams.data_ptr<float>(),
        num_tensors, total_blks, gs, sk, wp);
else if (fast) adamw_sr_k<false, true><<<gr, 256, 0, st>>>(meta.data_ptr<int64_t>(), hparams.data_ptr<float>(),
        num_tensors, total_blks, gs, sk, wp);
else adamw_sr_k<false, false><<<gr, 256, 0, st>>>(meta.data_ptr<int64_t>(), hparams.data_ptr<float>(), num_tensors,
        total_blks, gs, sk, wp);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <bool PBF> __global__ __launch_bounds__(256, 2) void adamw_fused_k(const int64_t* __restrict__ M, const float*
        __restrict__ HP, int64_t T, int64_t TB, const float* __restrict__ GS, unsigned int* __restrict__ WIDX) {
__shared__ int64_t s_tb;
float gsc = GS ? *GS : 1.0f;
bool hgs = (GS != nullptr);
const int64_t* fb = M + 5 * T;
while (true) {
if (threadIdx.x == 0) s_tb = static_cast<int64_t>(atomicAdd(WIDX, 16u));
__syncthreads();
int64_t rb0 = s_tb;
if (rb0 >= TB) break;
int64_t rb1 = (rb0 + 16 < TB) ? (rb0 + 16) : TB;
int64_t lo = 0, hi = T - 1;
while (lo < hi) {
int64_t mid = (lo + hi + 1) >> 1;
if (fb[mid] <= rb0) lo = mid;
else hi = mid - 1;
}
for (int64_t gb = rb0; gb < rb1; ) {
while (lo + 1 < T && fb[lo + 1] <= gb) ++lo;
int64_t cfb = fb[lo], nfb = (lo + 1 < T) ? fb[lo + 1] : TB, end_gb = (rb1 < nfb) ? rb1 : nfb;
int64_t n = M[4 * T + lo];
const float* h = HP + lo * 8;
uint4 hu0 = ptx_ldg128(h), hu1 = ptx_ldg128(h + 4);
float b1 = __uint_as_float(hu0.x), b2 = __uint_as_float(hu0.y), ss = __uint_as_float(hu0.z), ibc2 = ptx_rcp(
        __uint_as_float(hu0.w)), eps = __uint_as_float(hu1.x), wdf = __uint_as_float(hu1.y), om1 = __uint_as_float(
        hu1.z), om2 = __uint_as_float(hu1.w);
uintptr_t pb = uintptr_t(M[lo]), gb_p = uintptr_t(M[T + lo]), eb = uintptr_t(M[2 * T + lo]), qb = uintptr_t(M[3 * T +
        lo]);
bool aln = !((pb | gb_p | eb | qb) & 15u);
int64_t b0 = gb - cfb, b1_e = end_gb - cfb, full = PBF ? (n >> 11) : (n >> 10);
int64_t f_end = aln ? (b0 < (b1_e < full ? b1_e : full) ? (b1_e < full ? b1_e : full) : b0) : b0;
if constexpr (PBF) {
__nv_bfloat16 *pp = reinterpret_cast<__nv_bfloat16*>(pb), *gp = reinterpret_cast<__nv_bfloat16*>(gb_p), *eap =
        reinterpret_cast<__nv_bfloat16*>(eb), *eqp = reinterpret_cast<__nv_bfloat16*>(qb);
for (int64_t blk = b0; blk < f_end; ++blk) {
int64_t off = (blk * 256 + threadIdx.x) * 8;
float pf[8], gf[8], eaf[8], eqf[8];
ld128_cs_bf16(pp + off, pf);
ld128_cs_bf16(gp + off, gf);
ld128_cs_bf16(eap + off, eaf);
ld128_cs_bf16(eqp + off, eqf);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    float g = hgs ? (gf[i] * gsc) : gf[i];
    float ea = fmaf(om1, g, b1 * eaf[i]), eq = fmaf(om2 * g, g, b2 * eqf[i]);
    eaf[i] = ea;
    eqf[i] = eq;
    pf[i] = fmaf(pf[i], wdf, -(ss * ea) * ptx_rcp(fmaf(ptx_sqrt(eq), ibc2, eps)));
}
st128_cs_bf16(eap + off, eaf);
st128_cs_bf16(eqp + off, eqf);
st128_cs_bf16(pp + off, pf);
}
for (int64_t blk = f_end; blk < b1_e; ++blk) {
int64_t off = (blk * 256 + threadIdx.x) * 8;
#pragma unroll 1
for (int i = 0; i < 8; ++i) if (off + i < n) {
    int64_t ix = off + i;
    float g = __bfloat162float(gp[ix]);
    if (hgs) g *= gsc;
    float ea = fmaf(om1, g, b1 * __bfloat162float(eap[ix])), eq = fmaf(om2 * g, g, b2 * __bfloat162float(eqp[ix]));
    eap[ix] = __float2bfloat16_rn(ea);
    eqp[ix] = __float2bfloat16_rn(eq);
    pp[ix] = __float2bfloat16_rn(fmaf(__bfloat162float(pp[ix]), wdf, -(ss * ea) * ptx_rcp(fmaf(ptx_sqrt(eq), ibc2,
            eps))));
}
}
}
else {
float *pp = reinterpret_cast<float*>(pb), *gp = reinterpret_cast<float*>(gb_p), *eap = reinterpret_cast<float*>(eb),
        *eqp = reinterpret_cast<float*>(qb);
for (int64_t blk = b0; blk < f_end; ++blk) {
int64_t off = (blk * 256 + threadIdx.x) * 4;
uint4 pv = ld128_cs(pp + off), gv = ld128_cs(gp + off), eav = ld128_cs(eap + off), eqv = ld128_cs(eqp + off);
float pf[4] = {__uint_as_float(pv.x), __uint_as_float(pv.y), __uint_as_float(pv.z), __uint_as_float(pv.w)}, gf[4] =
        {__uint_as_float(gv.x), __uint_as_float(gv.y), __uint_as_float(gv.z), __uint_as_float(gv.w)}, eaf[4] =
        {__uint_as_float(eav.x), __uint_as_float(eav.y), __uint_as_float(eav.z), __uint_as_float(eav.w)}, eqf[4] =
        {__uint_as_float(eqv.x), __uint_as_float(eqv.y), __uint_as_float(eqv.z), __uint_as_float(eqv.w)};
#pragma unroll
for (int i = 0; i < 4; ++i) {
    float g = hgs ? (gf[i] * gsc) : gf[i];
    float ea = fmaf(om1, g, b1 * eaf[i]), eq = fmaf(om2 * g, g, b2 * eqf[i]);
    eaf[i] = ea;
    eqf[i] = eq;
    pf[i] = fmaf(pf[i], wdf, -(ss * ea) * ptx_rcp(fmaf(ptx_sqrt(eq), ibc2, eps)));
}
st128_cs(eap + off, uint4{__float_as_uint(eaf[0]), __float_as_uint(eaf[1]), __float_as_uint(eaf[2]), __float_as_uint(
        eaf[3])});
st128_cs(eqp + off, uint4{__float_as_uint(eqf[0]), __float_as_uint(eqf[1]), __float_as_uint(eqf[2]), __float_as_uint(
        eqf[3])});
st128_cs(pp + off, uint4{__float_as_uint(pf[0]), __float_as_uint(pf[1]), __float_as_uint(pf[2]), __float_as_uint(
        pf[3])});
}
for (int64_t blk = f_end; blk < b1_e; ++blk) {
int64_t off = (blk * 256 + threadIdx.x) * 4;
#pragma unroll 1
for (int i = 0; i < 4; ++i) if (off + i < n) {
    int64_t ix = off + i;
    float g = hgs ? (gp[ix] * gsc) : gp[ix];
    float ea = fmaf(om1, g, b1 * eap[ix]), eq = fmaf(om2 * g, g, b2 * eqp[ix]);
    eap[ix] = ea;
    eqp[ix] = eq;
    pp[ix] = fmaf(pp[ix], wdf, -(ss * ea) * ptx_rcp(fmaf(ptx_sqrt(eq), ibc2, eps)));
}
}
}
gb = end_gb;
}
}
}
void adamw_fused_multi_cuda(torch::Tensor meta, torch::Tensor hparams, int64_t num_tensors, int64_t total_blks, bool
        is_bf16, c10::optional<torch::Tensor> gs_opt) {
if (!num_tensors || !total_blks) return;
c10::cuda::CUDAGuard gd(meta.device());
const float* gs = (gs_opt.has_value() && gs_opt->defined()) ? gs_opt->data_ptr<float>() : nullptr;
auto st = at::cuda::getCurrentCUDAStream(meta.device().index());
auto wi = torch::zeros({1}, meta.options().dtype(torch::kInt32));
unsigned int* wp = reinterpret_cast<unsigned int*>(wi.data_ptr<int32_t>());
int64_t gr = std::min<int64_t>((total_blks + 15) / 16, num_sms_cur() * 4);
if (is_bf16) adamw_fused_k<true><<<gr, 256, 0, st>>>(meta.data_ptr<int64_t>(), hparams.data_ptr<float>(), num_tensors,
        total_blks, gs, wp);
else adamw_fused_k<false><<<gr, 256, 0, st>>>(meta.data_ptr<int64_t>(), hparams.data_ptr<float>(), num_tensors,
        total_blks, gs, wp);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
__device__ __forceinline__ double wsum_d(double v) {
#pragma unroll
for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
return v;
}
template <int NW> __device__ __forceinline__ double bsum_d(double v, double* sw) {
int l = threadIdx.x & 31, w = threadIdx.x >> 5;
v = wsum_d(v);
if (l == 0) sw[w] = v;
__syncthreads();
if (w == 0) {
    double o = wsum_d((l < NW) ? sw[l] : 0.0);
    if (l == 0) sw[NW] = o;
}
__syncthreads();
return sw[NW];
}
__global__ __launch_bounds__(256, 4) void grad_norm_sq_k(const int64_t* __restrict__ M, int64_t T, int64_t TB, double*
        __restrict__ P) {
__shared__ double sw[9];
int64_t rb0 = (TB * int64_t(blockIdx.x)) / int64_t(gridDim.x), rb1 = (TB * int64_t(blockIdx.x + 1)) / int64_t(
        gridDim.x);
double acc = 0.0;
if (rb0 < rb1) {
    const int64_t* fb = M + 3 * T;
    int64_t lo = 0, hi = T - 1;
    while (lo < hi) {
        int64_t mid = (lo + hi + 1) >> 1;
        if (fb[mid] <= rb0) lo = mid;
        else hi = mid - 1;
    }
    for (int64_t gb = rb0; gb < rb1; ) {
        while (lo + 1 < T && fb[lo + 1] <= gb) ++lo;
        int64_t cfb = fb[lo], nfb = (lo + 1 < T) ? fb[lo + 1] : TB, end_gb = (rb1 < nfb) ? rb1 : nfb;
        uintptr_t base = uintptr_t(M[lo]);
        int64_t n = M[T + lo], f32 = M[2 * T + lo], b0 = gb - cfb, b1_e = end_gb - cfb;
        bool aln = !(base & 15u);
        int64_t full = f32 ? (n >> 10) : (n >> 11);
        int64_t f_end = aln ? (b0 < (b1_e < full ? b1_e : full) ? (b1_e < full ? b1_e : full) : b0) : b0;
        if (f32) {
            for (int64_t blk = b0; blk < f_end; ++blk) {
                int64_t off = (blk * 256 + threadIdx.x) * 4;
                uint4 v = ld128_cs(reinterpret_cast<const void*>(base + size_t(off) * 4u));
                double a = __uint_as_float(v.x), b = __uint_as_float(v.y), c = __uint_as_float(v.z), d =
                        __uint_as_float(v.w);
                acc += a * a + b * b + c * c + d * d;
            }
            const float* fp = reinterpret_cast<const float*>(base);
            for (int64_t blk = f_end; blk < b1_e; ++blk) {
                int64_t off = (blk * 256 + threadIdx.x) * 4;
#pragma unroll 1
for (int i = 0; i < 4; ++i) if (off + i < n) {
    double x = fp[off + i];
    acc += x * x;
}
}
}
else {
for (int64_t blk = b0; blk < f_end; ++blk) {
int64_t off = (blk * 256 + threadIdx.x) * 8;
uint4 v = ld128_cs(reinterpret_cast<const void*>(base + size_t(off) * 2u));
float2 f0 = bf2_f2(v.x), f1 = bf2_f2(v.y), f2 = bf2_f2(v.z), f3 = bf2_f2(v.w);
double a = f0.x, b = f0.y, c = f1.x, d = f1.y, e = f2.x, f = f2.y, g = f3.x, h = f3.y;
acc += a * a + b * b + c * c + d * d + e * e + f * f + g * g + h * h;
}
const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(base);
for (int64_t blk = f_end; blk < b1_e; ++blk) {
int64_t off = (blk * 256 + threadIdx.x) * 8;
#pragma unroll 1
for (int i = 0; i < 8; ++i) if (off + i < n) {
    double x = __bfloat162float(bp[off + i]);
    acc += x * x;
}
}
}
gb = end_gb;
}
}
double tot = bsum_d<8>(acc, sw);
if (threadIdx.x == 0) P[blockIdx.x] = tot;
}
__global__ __launch_bounds__(256, 4) void gn_red_k(const double* __restrict__ P, float* __restrict__ O, int64_t n) {
__shared__ double sw[9];
double s = 0.0;
for (int64_t i = threadIdx.x; i < n; i += 256) s += P[i];
double tot = bsum_d<8>(s, sw);
if (threadIdx.x == 0) O[0] = float(tot);
}
torch::Tensor grad_norm_sq_cuda(torch::Tensor meta, int64_t num_tensors, int64_t total_blks) {
c10::cuda::CUDAGuard gd(meta.device());
auto f32 = meta.options().dtype(torch::kFloat32);
auto out = torch::zeros({}, f32);
if (!num_tensors || !total_blks) return out;
int64_t gr = std::min<int64_t>(total_blks, num_sms_cur() * 8);
auto part = torch::empty({gr}, meta.options().dtype(torch::kFloat64));
auto st = at::cuda::getCurrentCUDAStream(meta.device().index());
grad_norm_sq_k<<<gr, 256, 0, st>>>(meta.data_ptr<int64_t>(), num_tensors, total_blks, part.data_ptr<double>());
gn_red_k<<<1, 256, 0, st>>>(part.data_ptr<double>(), out.data_ptr<float>(), gr);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return out;
}
std::vector<torch::Tensor> gemma4_add2_post_norm_res_scale_bwd_cuda(torch::Tensor do_, torch::Tensor h1, torch::Tensor
        h2, torch::Tensor r, torch::Tensor w1, torch::Tensor w2, torch::Tensor wp, torch::Tensor r1, torch::Tensor r2,
        torch::Tensor rs, c10::optional<torch::Tensor> lo, bool nd1, bool nd2, bool ndp, bool ndls, bool obf) {
c10::cuda::CUDAGuard gd(do_.device());
int64_t N = do_.size(0), H = do_.size(1), gr = std::min<int64_t>(N, num_sms_cur() * 2);
auto dh1 = torch::empty_like(do_), dh2 = torch::empty_like(do_), dr = torch::empty_like(do_);
bool adw = nd1 || nd2 || ndp;
auto f32 = do_.options().dtype(torch::kFloat32);
auto odt = obf ? do_.options().dtype(torch::kBFloat16) : f32;
auto part = (adw || ndls) ? torch::empty({gr, 3 * H + 4}, f32) : torch::empty({0}, f32);
auto red = adw ? torch::empty({3 * H}, odt) : torch::empty({0}, odt);
bool hl = lo.has_value() && lo->defined();
auto ldt = (hl && lo->scalar_type() == torch::kBFloat16) ? do_.options().dtype(torch::kBFloat16) : f32;
auto dls = ndls ? torch::empty({1}, ldt) : torch::empty({0}, f32);
size_t sm = adw ? size_t(3 * H * 4) : 0u;
if (sm > 49152u) cudaFuncSetAttribute(g4_add2_bwd_k, cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm));
auto st = at::cuda::getCurrentCUDAStream(do_.device().index());
g4_add2_bwd_k<<<gr, 256, sm, st>>>(cbf(do_), cbf(h1), cbf(h2), cbf(r), cbf(w1), cbf(w2), cbf(wp), r1.data_ptr<float>(),
        r2.data_ptr<float>(), rs.data_ptr<float>(), hl ? lo->data_ptr() : nullptr, hl ? skind(*lo) : 2, pbf(dh1), pbf(
        dh2), pbf(dr), (adw || ndls) ? part.data_ptr<float>() : nullptr, N, H, nd1, nd2, ndp, ndls);
if (adw) launch_dw_red(part.data_ptr<float>(), red, gr, 3 * H, 3 * H + 4, st);
if (ndls) launch_dw_red(part.data_ptr<float>() + 3 * H, dls, gr, 1, 3 * H + 4, st);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {dh1, dh2, dr, red, dls};
}
"""

_ext_lock, _ext_module, _ext_failed = threading.Lock(), None, False
ADAMW_GRID_MULT = 4
_active_label_streams: dict[int, torch.cuda.Stream] = {}
_active_label_host_bufs: dict[int, list] = {}
_h2d_ring: dict[tuple, list] = {}
_CORE_FUNCS = (
    "rmsnorm_fwd_cuda rmsnorm_bwd_cuda glu_act_fwd_cuda glu_act_bwd_cuda rowwise_softcap_ce_inplace_cuda "
    "maybe_scale_bf16_inplace_cuda moe_route_sort_cuda moe_route_bwd_w_cuda "
    "compact_active_labels_cuda qkv_norm_rope_bshd_to_bhsd_fwd_cuda qkv_norm_rope_bshd_to_bhsd_bwd_cuda "
    "gemma4_post_attn_triple_norm_fwd_cuda gemma4_post_attn_triple_norm_bwd_cuda "
    "gemma4_add2_post_norm_res_scale_fwd_cuda gemma4_add2_post_norm_res_scale_bwd_cuda "
    "glu_strided_fwd_cuda glu_strided_bwd_recompute_cuda moe_gather_permute_fwd_cuda moe_gather_reduce_cuda "
    "moe_weighted_unpermute_fwd_cuda moe_weighted_unpermute_bwd_cuda "
    "moe_router_softmax_topk_fwd_cuda moe_router_softmax_topk_bwd_cuda check_plain_causal_mask_cuda "
    "adamw_bf16_sr_multi_cuda adamw_fused_multi_cuda grad_norm_sq_cuda"
).split()


_replay_dev_total_mem: dict[int, int] = {}
_replay_live_bytes: dict[int, int] = {}
_replay_step_base: dict[int, int] = {}
_replay_step_base_fresh: dict[int, bool] = {}


def set_replay_step_base(idx: int, mem_bytes: int) -> None:
    """Share a step-start `memory_allocated(idx)` reading from GC-skip so `_ReplayLease` avoids a duplicate query."""
    _replay_step_base[idx] = mem_bytes
    _replay_step_base_fresh[idx] = True


class _ReplayLease:
    """Leak-proof O(1) byte lease stored in a RecomputeScope slot; auto-releases on pop() or slot.clear()."""

    __slots__ = ("_idx", "_nbytes")

    def __init__(self, idx: int, nbytes: int) -> None:
        self._idx = idx
        self._nbytes = nbytes
        _replay_live_bytes[idx] = _replay_live_bytes.get(idx, 0) + nbytes

    def release(self) -> None:
        if self._nbytes:
            cur = _replay_live_bytes.get(self._idx, 0) - self._nbytes
            _replay_live_bytes[self._idx] = cur if cur > 0 else 0
            self._nbytes = 0

    def __del__(self) -> None:
        self.release()


def try_acquire_replay_lease(device: torch.device, nbytes: int, frac: float, slot: dict, key: str = "_lease") -> bool:
    """O(1) pure-Python headroom check: queries torch.cuda.memory_allocated() AT MOST ONCE per step (when live==0)."""
    if device.type != "cuda" or nbytes <= 0:
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    tot = _replay_dev_total_mem.get(idx)
    if tot is None:
        tot = _replay_dev_total_mem[idx] = int(torch.cuda.get_device_properties(idx).total_memory)
    live = _replay_live_bytes.get(idx, 0)
    if live == 0 and not _replay_step_base_fresh.pop(idx, False):
        _replay_step_base[idx] = int(torch.cuda.memory_allocated(idx))
    if _replay_step_base.get(idx, 0) + live + nbytes >= int(tot * frac):
        return False
    prev = slot.get(key)
    if isinstance(prev, _ReplayLease):
        prev.release()
    slot[key] = _ReplayLease(idx, nbytes)
    return True


def release_replay_lease(slot: dict | None, key: str = "_lease") -> None:
    if slot is not None:
        lease = slot.pop(key, None)
        if isinstance(lease, _ReplayLease):
            lease.release()


def replay_live_bytes(device: torch.device | int = 0) -> int:
    idx = device if isinstance(device, int) else (device.index if device.index is not None else 0)
    return _replay_live_bytes.get(idx, 0)


def get_core_ptx_ext(force_reload: bool = False) -> Any:
    """Compile once and return the Hopper sm_90a unified Gemma-4 core+SonicMoE PTX extension."""
    global _ext_module, _ext_failed
    if _ext_module is not None and not force_reload:
        return _ext_module
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9):
        return None
    if _ext_failed and not force_reload:
        return None
    with _ext_lock:
        if _ext_module is not None and not force_reload:
            return _ext_module
        sm_major, sm_minor = torch.cuda.get_device_capability()
        arch = "-gencode=arch=compute_90a,code=sm_90a" if sm_major == 9 else f"-arch=sm_{sm_major}{sm_minor}"
        sig = hashlib.sha256((_CORE_CPP_SRC + _CORE_CUDA_SRC).encode("utf-8")).hexdigest()[:12]
        ext_name = f"halo_gemma4_core_sm90_{sig}"
        root = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(tempfile.gettempdir(), "halo_torch_ext")
        bdir = os.path.join(root, ext_name)
        os.makedirs(bdir, exist_ok=True)
        cflags = [arch, "-O3", "--expt-relaxed-constexpr", "--threads=8"]
        try:
            with open(os.path.join(root, f"{ext_name}.lock"), "w") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                _ext_module = load_inline(
                    name=ext_name,
                    cpp_sources=_CORE_CPP_SRC,
                    cuda_sources=_CORE_CUDA_SRC,
                    functions=_CORE_FUNCS,
                    extra_cflags=["-O3"],
                    extra_cuda_cflags=cflags,
                    build_directory=bdir,
                    verbose=False,
                )
            return _ext_module
        except Exception as exc:  # pragma: no cover
            if sm_major == 9:
                raise RuntimeError(f"halo_gemma4_core_sm90 failed on Hopper sm_90a: {exc}") from exc
            logger.warning("halo_gemma4_core_sm90 load failed (%s); falling back.", exc)
            _ext_failed = True
            return None


def _can_bf16_ptx(t: torch.Tensor) -> bool:
    return (
        t.is_cuda
        and not _is_sharded_dtensor(t)
        and t.dtype == torch.bfloat16
        and (t.shape[-1] & 7) == 0
        and get_core_ptx_ext() is not None
    )


def _opt_contig(t: torch.Tensor | None, dtype: torch.dtype | None = None) -> torch.Tensor | None:
    return None if t is None else (t.contiguous() if dtype is None else t.contiguous().to(dtype))


class _PTXRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor | None, cfg: tuple) -> torch.Tensor:
        eps, woff, m32 = cfg
        orig, x2, wc = x.shape, x.contiguous().view(-1, x.shape[-1]), _opt_contig(w, x.dtype)
        y2, rs = get_core_ptx_ext().rmsnorm_fwd_cuda(x2, wc, eps, woff, m32)
        ctx.save_for_backward(x2, wc, rs)
        ctx.meta = (orig, w.dtype if w is not None else None, woff)
        return y2.view(orig)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        x2, wc, rs = ctx.saved_tensors
        orig, wdt, woff = ctx.meta
        ndw = bool(wc is not None and ctx.needs_input_grad[1])
        dx2, dwf = get_core_ptx_ext().rmsnorm_bwd_cuda(
            dy.contiguous().view(-1, orig[-1]).to(x2.dtype), x2, wc, rs, woff, ndw, wdt == torch.bfloat16
        )
        dw = (dwf if dwf.dtype == wdt else dwf.to(wdt)) if (ndw and dwf.numel() > 0) else None
        return dx2.view(orig), dw, None


def ptx_rmsnorm(x, weight, eps: float = 1e-6, *, weight_offset: float = 0.0, mul_in_fp32: bool = True):
    xl, wl = _unwrap_dtensor(x), _unwrap_dtensor(weight)
    if _can_bf16_ptx(xl):
        return _PTXRMSNormFn.apply(xl, wl, (float(eps), float(weight_offset), bool(mul_in_fp32)))
    xf = xl.float()
    xh = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return (xh * (wl.float() + float(weight_offset)) if wl is not None else xh).to(xl.dtype)


class _PTXQKVNormRoPEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, q, k, v, qw, kw, vw, cos, sin, eps_t: tuple):
        qc, kc, vc = q.contiguous(), k.contiguous(), _opt_contig(v)
        qwc, kwc, vwc = _opt_contig(qw, qc.dtype), _opt_contig(kw, kc.dtype), _opt_contig(vw, kc.dtype)
        cc = cos.contiguous() if cos.dtype in (torch.bfloat16, torch.float32) else cos.to(torch.float32).contiguous()
        sc = sin.contiguous().to(cc.dtype)
        qo, ko, vo, rq, rk, rv = get_core_ptx_ext().qkv_norm_rope_bshd_to_bhsd_fwd_cuda(
            qc, kc, vc, qwc, kwc, vwc, cc, sc, *eps_t
        )
        ctx.save_for_backward(qc, kc, vc, qwc, kwc, vwc, rq, rk, rv, cc, sc)
        ctx.dtypes = tuple(t.dtype if t is not None else None for t in (qw, kw, vw))
        return qo, ko, vo

    @staticmethod
    def backward(ctx: Any, dqo, dko, dvo):
        qc, kc, vc, qwc, kwc, vwc, rq, rk, rv, cc, sc = ctx.saved_tensors
        nd = tuple(bool(w is not None and g) for w, g in zip((qwc, kwc, vwc), ctx.needs_input_grad[3:6], strict=True))
        qt, kt, vt = ctx.dtypes
        dqi, dki, dvi, dwq, dwk, dwv = get_core_ptx_ext().qkv_norm_rope_bshd_to_bhsd_bwd_cuda(
            dqo.contiguous(),
            dko.contiguous(),
            dvo.contiguous(),
            qc,
            kc,
            vc,
            qwc,
            kwc,
            vwc,
            rq,
            rk,
            rv,
            cc,
            sc,
            *nd,
            qt == torch.bfloat16,
            kt == torch.bfloat16,
            vt == torch.bfloat16,
        )
        dqw = (dwq if dwq.dtype == qt else dwq.to(qt)) if (nd[0] and qt) else None
        dkw = (dwk if dwk.dtype == kt else dwk.to(kt)) if (nd[1] and kt) else None
        dvw = (dwv if dwv.dtype == vt else dwv.to(vt)) if (vc is not None and nd[2] and vt) else None
        return dqi, dki, dvi if vc is not None else None, dqw, dkw, dvw, None, None, None


def ptx_qkv_norm_rope_bshd_to_bhsd(q, k, v, qw, kw, vw, cos, sin, eps_q=1e-6, eps_k=1e-6, eps_v=1e-6):
    return _PTXQKVNormRoPEFn.apply(q, k, v, qw, kw, vw, cos, sin, (float(eps_q), float(eps_k), float(eps_v)))


class _PTXG4TriNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, a, r, wp, w1, wr, w2, rt, cfg: tuple):
        orig, H = a.shape, a.shape[-1]
        a2, r2 = a.contiguous().view(-1, H), r.contiguous().view(-1, H)
        ws = tuple(w.contiguous().to(a2.dtype) for w in (wp, w1, wr, w2))
        rm, o1, orv, o2, rp, rmd = get_core_ptx_ext().gemma4_post_attn_triple_norm_fwd_cuda(a2, r2, *ws, rt, *cfg)
        ctx.save_for_backward(a2, rm, *ws, rp, rmd, rt)
        ctx.meta = (orig, cfg[0], tuple(w.dtype for w in (wp, w1, wr, w2)))
        return rm.view(orig), o1.view(orig), orv, o2

    @staticmethod
    def backward(ctx: Any, dm, d1, drt, d2):
        a2, rm, wpc, w1c, wrc, w2c, rp, rmd, rt = ctx.saved_tensors
        orig, rs, dts = ctx.meta
        H = orig[-1]
        fl = [
            torch.zeros_like(a2) if g is None else g.contiguous().view(-1, H).to(a2.dtype) for g in (dm, d1, drt, d2)
        ]
        nd = tuple(bool(x) for x in ctx.needs_input_grad[2:6])
        all_bf = all(dt == torch.bfloat16 for dt in dts)
        da, dr, red = get_core_ptx_ext().gemma4_post_attn_triple_norm_bwd_cuda(
            *fl, a2, rm, wpc, w1c, wrc, w2c, rp, rmd, rt, rs, *nd, all_bf
        )
        dws = tuple(
            (red[i * H : (i + 1) * H] if red.dtype == dts[i] else red[i * H : (i + 1) * H].to(dts[i]))
            if nd[i]
            else None
            for i in range(4)
        )
        return da.view(orig), dr.view(orig), *dws, None, None


def ptx_gemma4_post_attn_triple_norm(attn, res, wp, w1, wr, w2, root_t, root_s, eps_post, eps_pre):
    return _PTXG4TriNormFn.apply(attn, res, wp, w1, wr, w2, root_t, (float(root_s), float(eps_post), float(eps_pre)))


class _PTXG4Add2Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, h1, h2, r, w1, w2, wp, ls, eps_t: tuple) -> torch.Tensor:
        orig, H = h1.shape, h1.shape[-1]
        h1_2, h2_2, r_2 = h1.contiguous().view(-1, H), h2.contiguous().view(-1, H), r.contiguous().view(-1, H)
        ws = tuple(w.contiguous().to(h1.dtype) for w in (w1, w2, wp))
        o, r1, r2, rs = get_core_ptx_ext().gemma4_add2_post_norm_res_scale_fwd_cuda(h1_2, h2_2, r_2, *ws, ls, *eps_t)
        ctx.save_for_backward(h1_2, h2_2, r_2, *ws, r1, r2, rs, ls)
        ctx.meta = (orig, tuple(w.dtype for w in (w1, w2, wp)), (ls.dtype, ls.shape) if ls is not None else None)
        return o.view(orig)

    @staticmethod
    def backward(ctx: Any, do: torch.Tensor):
        h1_2, h2_2, r_2, w1c, w2c, wpc, r1, r2, rs, ls = ctx.saved_tensors
        orig, wdts, lsm = ctx.meta
        H = orig[-1]
        nd1, nd2, ndp = (bool(x) for x in ctx.needs_input_grad[3:6])
        ndls = bool(ls is not None and ctx.needs_input_grad[6])
        all_bf = all(dt == torch.bfloat16 for dt in wdts)
        dh1, dh2, dr, red, dls_t = get_core_ptx_ext().gemma4_add2_post_norm_res_scale_bwd_cuda(
            do.contiguous().view(-1, H).to(h1_2.dtype),
            h1_2,
            h2_2,
            r_2,
            w1c,
            w2c,
            wpc,
            r1,
            r2,
            rs,
            ls,
            nd1,
            nd2,
            ndp,
            ndls,
            all_bf,
        )
        dws = tuple(
            (red[i * H : (i + 1) * H] if red.dtype == wdts[i] else red[i * H : (i + 1) * H].to(wdts[i])) if f else None
            for i, f in enumerate((nd1, nd2, ndp))
        )
        dls = (dls_t if dls_t.dtype == lsm[0] else dls_t.to(lsm[0])).reshape(lsm[1]) if (ndls and lsm) else None
        return dh1.view(orig), dh2.view(orig), dr.view(orig), *dws, dls, None


def ptx_gemma4_add2_post_norm_res_scale(
    h1, h2, res, w1, w2, wp, ls, eps1: float, eps2: float, eps_p: float
) -> torch.Tensor:
    return _PTXG4Add2Fn.apply(h1, h2, res, w1, w2, wp, ls, (float(eps1), float(eps2), float(eps_p)))


class _PTXFusedGLUActFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gate: torch.Tensor, up: torch.Tensor, act_kind: int) -> torch.Tensor:
        gc, uc = gate.contiguous(), up.contiguous().to(gate.dtype)
        ctx.save_for_backward(gc, uc)
        ctx.meta = (int(act_kind), up.dtype)
        return get_core_ptx_ext().glu_act_fwd_cuda(gc, uc, int(act_kind))

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        gc, uc = ctx.saved_tensors
        act_kind, udt = ctx.meta
        dg, du = get_core_ptx_ext().glu_act_bwd_cuda(dout.contiguous().to(gc.dtype), gc, uc, act_kind)
        return dg, du.to(udt), None


def ptx_fused_glu_act(gate: torch.Tensor, up: torch.Tensor, act_kind: int = GLU_ACT_SWIGLU) -> torch.Tensor:
    gl, ul = _unwrap_dtensor(gate), _unwrap_dtensor(up)
    if _can_bf16_ptx(gl):
        return _PTXFusedGLUActFn.apply(gl, ul, int(act_kind))
    gf, uf = gl.float(), ul.float()
    return (F.silu(gf) * uf if act_kind == 0 else F.gelu(gf, approximate="tanh") * uf).to(gl.dtype)


class _PTXMoERouterFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, logits: torch.Tensor, top_k: int, scale: torch.Tensor | None):
        lc, sc = logits.contiguous(), _opt_contig(scale, logits.dtype)
        ow, nw, idx = get_core_ptx_ext().moe_router_softmax_topk_fwd_cuda(lc, int(top_k), sc)
        ctx.save_for_backward(nw, idx, sc)
        ctx.meta = (scale.dtype if scale is not None else None, int(lc.shape[-1]), lc.dtype)
        return ow, idx

    @staticmethod
    def backward(ctx: Any, gw: torch.Tensor, _gidx: Any):
        nw, idx, sc = ctx.saved_tensors
        sdt, E, ldt = ctx.meta
        nds = bool(sc is not None and ctx.needs_input_grad[2])
        dl, ds = get_core_ptx_ext().moe_router_softmax_topk_bwd_cuda(
            gw.contiguous().float(), nw, idx, sc, E, ldt, nds, sdt == torch.bfloat16
        )
        return dl, None, (ds if ds.dtype == sdt else ds.to(sdt)) if (nds and ds.numel() > 0) else None


def ptx_moe_router_softmax_topk(logits, top_k: int, per_expert_scale=None):
    ok = logits.is_cuda and logits.ndim == 2 and logits.dtype in (torch.bfloat16, torch.float32)
    if ok and logits.shape[-1] <= 256 and top_k <= 32 and get_core_ptx_ext() is not None:
        return _PTXMoERouterFn.apply(logits, int(top_k), per_expert_scale)
    tkp, idx = torch.topk(torch.softmax(logits.float(), dim=-1), k=int(top_k), dim=-1)
    nw = tkp / tkp.sum(dim=-1, keepdim=True)
    return (nw * per_expert_scale[idx].float() if per_expert_scale is not None else nw), idx


def _mat_bcast(g: torch.Tensor) -> torch.Tensor:
    if not any(s == 0 for s in g.stride()):
        return g
    return torch.empty(g.shape, dtype=g.dtype, device=g.device) if g.numel() == 0 else g.contiguous()


class _FusedPermuteGateUpFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, tokens, sorted_token_idx, inv_map, w_gu, offs) -> torch.Tensor:
        tc, ic, oi = tokens.contiguous(), sorted_token_idx.contiguous(), offs.to(torch.int32)
        gu = F.grouped_mm(get_core_ptx_ext().moe_gather_permute_fwd_cuda(tc, ic), w_gu, offs=oi)
        nx, nw = ctx.needs_input_grad[0], ctx.needs_input_grad[3]
        ic_s = inv_map.contiguous() if nx else None
        ctx.save_for_backward(tc if nw else None, ic if nw else None, ic_s, w_gu if nx else None, oi)
        return gu

    @staticmethod
    def backward(ctx: Any, g_gu: torch.Tensor):
        tc, ic, invc, wgu, oi = ctx.saved_tensors
        nx, nw, go, ext = ctx.needs_input_grad[0], ctx.needs_input_grad[3], _mat_bcast(g_gu), get_core_ptx_ext()
        gt = (
            ext.moe_gather_reduce_cuda(F.grouped_mm(go, wgu.transpose(-2, -1), offs=oi).contiguous(), invc)
            if nx
            else None
        )
        gw = F.grouped_mm(ext.moe_gather_permute_fwd_cuda(tc, ic).transpose(-2, -1), go, offs=oi) if nw else None
        return gt, None, None, gw, None


def ptx_fused_permute_gate_up(tokens, sorted_token_idx, inv_map, w_gate_up, offs) -> torch.Tensor:
    return _FusedPermuteGateUpFn.apply(tokens, sorted_token_idx, inv_map, w_gate_up, offs)


class _FusedGluDownFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gate_up, w_down, offs, act_kind: int) -> torch.Tensor:
        nr, w, oi, guc = gate_up.shape[0], gate_up.shape[1] // 2, offs.to(torch.int32), gate_up.contiguous()
        glu = torch.empty((nr, w), device=guc.device, dtype=guc.dtype)
        get_core_ptx_ext().glu_strided_fwd_cuda(guc[:, :w], guc[:, w:], glu, int(act_kind))
        out = F.grouped_mm(glu, w_down, offs=oi)
        ngu, nw = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        ctx.save_for_backward(guc if (ngu or nw) else None, w_down if ngu else None, oi)
        ctx.act_kind = int(act_kind)
        return out

    @staticmethod
    def backward(ctx: Any, g_eo: torch.Tensor):
        guc, wd, oi = ctx.saved_tensors
        ngu, nw, act = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.act_kind
        if not ngu and not nw:
            return None, None, None, None
        go, ext, nr, w = _mat_bcast(g_eo), get_core_ptx_ext(), guc.shape[0], guc.shape[1] // 2
        if not ngu:
            rec = torch.empty((nr, w), device=guc.device, dtype=guc.dtype)
            ext.glu_strided_fwd_cuda(guc[:, :w], guc[:, w:], rec, act)
            return None, F.grouped_mm(rec.transpose(-2, -1), go, offs=oi), None, None
        gglu = F.grouped_mm(go, wd.transpose(-2, -1), offs=oi)
        dgu, rec = torch.empty_like(guc), (torch.empty((nr, w), device=guc.device, dtype=guc.dtype) if nw else None)
        ext.glu_strided_bwd_recompute_cuda(guc[:, :w], guc[:, w:], gglu.contiguous(), dgu[:, :w], dgu[:, w:], rec, act)
        del gglu
        return dgu, F.grouped_mm(rec.transpose(-2, -1), go, offs=oi) if nw else None, None, None


def ptx_fused_glu_down(gate_up, w_down, offs, combine: Any) -> torch.Tensor:
    return _FusedGluDownFn.apply(gate_up, w_down, offs, int(combine.activation))


class _PTXMoEWeightedUnpermuteFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, eo, sw, tok_idx, inv) -> torch.Tensor:
        eoc, swf, idxc, ngw = (
            eo.contiguous(),
            sw.contiguous().float(),
            tok_idx.contiguous(),
            bool(ctx.needs_input_grad[1]),
        )
        ctx.save_for_backward(eoc if ngw else None, swf, idxc)
        ctx.meta = (ngw, sw.dtype)
        return get_core_ptx_ext().moe_weighted_unpermute_fwd_cuda(eoc, swf, inv.contiguous())

    @staticmethod
    def backward(ctx: Any, go: torch.Tensor):
        eo, swf, idxc = ctx.saved_tensors
        ngw, wdt = ctx.meta
        ge, gw = get_core_ptx_ext().moe_weighted_unpermute_bwd_cuda(
            go if go.stride(-1) == 1 else go.contiguous(), eo, swf, idxc, ngw
        )
        return ge, (gw.to(wdt) if ngw else None), None, None


def ptx_moe_weighted_unpermute(eo, sw, tok_idx, inv) -> torch.Tensor:
    return _PTXMoEWeightedUnpermuteFn.apply(eo, sw, tok_idx, inv)


def can_use_sonic_moe_ptx(tokens: torch.Tensor, combine: Any) -> bool:
    return (
        _can_bf16_ptx(tokens)
        and int(combine.activation) in (0, 1)
        and not combine.clamp_activated
        and not combine.up_plus_one
    )


def launch_async_active_labels(labels, shift_labels, vocab_size: int, ignore_index: int = LABEL_IGNORE_INDEX):
    y_src = shift_labels if shift_labels is not None else (labels[..., 1:] if labels is not None else None)
    if y_src is None or not y_src.is_cuda or get_core_ptx_ext() is None:
        return None
    yf = y_src.reshape(-1).to(dtype=torch.long).contiguous()
    ntot, dev = int(yf.numel()), yf.device.index
    side = _active_label_streams.setdefault(dev, torch.cuda.Stream(device=yf.device))
    ring = _active_label_host_bufs.setdefault(dev, [0, [None] * 4])
    slot_i = ring[0] & 3
    ring[0] += 1
    entry = ring[1][slot_i]
    if entry is None:
        hcnt, prev_ev = torch.empty((1,), dtype=torch.int64, pin_memory=True), None
    else:
        hcnt, prev_ev = entry
        if prev_ev is not None:
            prev_ev.synchronize()
    rev, dev_ev = torch.cuda.Event(), torch.cuda.Event()
    rev.record(torch.cuda.current_stream(yf.device))
    yf.record_stream(side)
    with torch.cuda.stream(side):
        side.wait_event(rev)
        aidx = torch.empty((ntot,), device=yf.device, dtype=torch.long)
        dcnt = torch.empty((1,), device=yf.device, dtype=torch.long)
        get_core_ptx_ext().compact_active_labels_cuda(yf, int(ignore_index), int(vocab_size), aidx, dcnt)
        hcnt.copy_(dcnt, non_blocking=True)
        dev_ev.record(side)
    ring[1][slot_i] = (hcnt, dev_ev)
    return aidx, hcnt, dev_ev, ntot, yf, dcnt


def finish_async_active_labels(handle) -> torch.Tensor | None:
    if handle is None:
        return None
    aidx, hcnt, dev_ev, ntot, _yf, _dcnt = handle
    dev_ev.synchronize()
    if (nact := int(hcnt.item())) >= ntot:
        return None
    cur = torch.cuda.current_stream(aidx.device)
    cur.wait_event(dev_ev)
    aidx.record_stream(cur)
    return aidx[:nact]


class _PTXGemma4ExpertsFn(torch.autograd.Function):
    """Single-GPU / non-EP Gemma4TextExperts fused SonicMoE PTX + Tier-2 RecomputeScope.slot() replay."""

    @staticmethod
    def forward(ctx: Any, tokens, top_k_index, top_k_weights, w_gu, w_dn, cfg: tuple) -> torch.Tensor:
        act_kind, rslot, is_rec, can_cache = cfg
        ext = get_core_ptx_ext()
        tc = tokens.contiguous()
        E, M = w_gu.shape[0], w_dn.shape[2]
        if rslot is not None and is_rec and "out" in rslot:
            stok, sw, inv, oi, gu, eo, out = rslot.pop("out")
            release_replay_lease(rslot, "_moe_lease")
        else:
            stok, sw, inv, oi = ext.moe_route_sort_cuda(
                top_k_index.to(torch.long).contiguous(), top_k_weights.to(torch.float32).contiguous(), int(E)
            )
            px = ext.moe_gather_permute_fwd_cuda(tc, stok)
            gu = F.grouped_mm(px, w_gu.transpose(1, 2), offs=oi)
            glu = torch.empty((gu.shape[0], M), device=tc.device, dtype=tc.dtype)
            ext.glu_strided_fwd_cuda(gu[:, :M], gu[:, M:], glu, int(act_kind))
            eo = F.grouped_mm(glu, w_dn.transpose(1, 2), offs=oi)
            out = ext.moe_weighted_unpermute_fwd_cuda(eo, sw, inv)
            if can_cache and rslot is not None and not is_rec:
                rslot["out"] = (stok, sw, inv, oi, gu.detach(), eo.detach(), out.detach())
        ctx.save_for_backward(tc, stok, sw, inv, oi, gu, eo, w_gu, w_dn)
        ctx.meta = (int(act_kind), top_k_weights.dtype)
        return out.view_as(out)

    @staticmethod
    def backward(ctx: Any, go: torch.Tensor):
        tc, stok, sw, inv, oi, gu, eo, w_gu, w_dn = ctx.saved_tensors
        act_kind, wdt = ctx.meta
        nx, ngw, nwgu, nwdn = (
            ctx.needs_input_grad[0],
            ctx.needs_input_grad[2],
            ctx.needs_input_grad[3],
            ctx.needs_input_grad[4],
        )
        ext, M = get_core_ptx_ext(), w_dn.shape[2]
        go_t = go if go.dtype == tc.dtype else go.to(tc.dtype)
        goc = go_t if go_t.stride(-1) == 1 else go_t.contiguous()
        g_eo, g_sw = ext.moe_weighted_unpermute_bwd_cuda(goc, eo if ngw else None, sw, stok, bool(ngw))
        g_w = ext.moe_route_bwd_w_cuda(g_sw, inv, wdt == torch.bfloat16) if ngw else None
        if not (nx or nwgu or nwdn):
            return None, None, g_w, None, None, None
        g_glu = F.grouped_mm(g_eo, w_dn, offs=oi)
        d_gu = torch.empty_like(gu)
        rec = torch.empty((gu.shape[0], M), device=gu.device, dtype=gu.dtype) if nwdn else None
        ext.glu_strided_bwd_recompute_cuda(
            gu[:, :M], gu[:, M:], g_glu.contiguous(), d_gu[:, :M], d_gu[:, M:], rec, act_kind
        )
        del g_glu
        dw_dn = F.grouped_mm(g_eo.transpose(-2, -1), rec, offs=oi) if (nwdn and rec is not None) else None
        del rec, g_eo
        g_tok = ext.moe_gather_reduce_cuda(F.grouped_mm(d_gu, w_gu, offs=oi).contiguous(), inv) if nx else None
        dw_gu = (
            F.grouped_mm(d_gu.transpose(-2, -1), ext.moe_gather_permute_fwd_cuda(tc, stok), offs=oi) if nwgu else None
        )
        return g_tok, None, g_w, dw_gu, dw_dn, None


def ptx_gemma4_experts(
    tokens: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    w_gu: torch.Tensor,
    w_dn: torch.Tensor,
    act_kind: int,
    *,
    replay_slot: dict | None = None,
    is_recompute: bool = False,
    can_cache: bool = False,
) -> torch.Tensor:
    return _PTXGemma4ExpertsFn.apply(
        tokens,
        top_k_index,
        top_k_weights,
        w_gu,
        w_dn,
        (int(act_kind), replay_slot, bool(is_recompute), bool(can_cache)),
    )


class _PTXSoftcapCEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, hidden, weight, labels, active_idx, num_items_t, cfg: tuple) -> torch.Tensor:
        softcap, ign, reduction, chunk_rows, acc_box = cfg
        orig, H, V, dev = hidden.shape, hidden.shape[-1], weight.shape[0], hidden.device
        hf, yf = hidden.reshape(-1, H), labels.reshape(-1).to(dtype=torch.long)
        gdt = torch.bfloat16 if (hf.is_cuda and hf.dtype == torch.bfloat16) else torch.float32
        hw, yw = (
            (hf.index_select(0, active_idx), yf.index_select(0, active_idx)) if active_idx is not None else (hf, yf)
        )
        mw, ext = hw.shape[0], get_core_ptx_ext() if (hf.is_cuda and gdt == torch.bfloat16) else None
        if mw > 0 and ext is not None and (mw & 63):
            pad_r = ((mw + 63) & ~63) - mw
            hw, yw = F.pad(hw, (0, 0, 0, pad_r)), F.pad(yw, (0, pad_r), value=ign)
        mw_p = hw.shape[0]
        ec = max(8, (min(chunk_rows, max(64, HOPPER_MAX_CHUNK_BUFFER_BYTES // max(1, V * 2))) // 8) * 8)
        ndh, ndw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        wg, wc = ndh or ndw, (weight if weight.dtype == gdt else weight.to(gdt)).contiguous()
        hsc, cap = (softcap is not None and float(softcap) > 0.0), (float(softcap) if softcap else 1.0)
        if num_items_t is not None:
            inv_d = num_items_t.to(device=dev, dtype=torch.float32).clamp(min=1.0).reciprocal()
        elif reduction == "mean":
            inv_d = (
                torch.tensor(1.0 / max(1, mw), device=dev, dtype=torch.float32)
                if active_idx is not None
                else ((yw != ign) & (yw >= 0) & (yw < V)).float().sum().clamp(min=1.0).reciprocal()
            )
        else:
            inv_d = None
        pre_scaled = bool(ext is not None and inv_d is not None)
        lw = torch.zeros((mw_p,), device=dev, dtype=torch.float32)
        abuf = torch.zeros((mw_p,), device=dev, dtype=torch.float32) if acc_box is not None else None
        ghw = torch.empty((mw_p, H), device=dev, dtype=gdt) if (wg and ndh) else None
        dw_dt = gdt if (weight.dtype == gdt == torch.bfloat16 and mw_p <= ec) else torch.float32
        gw = (torch.empty if mw_p > 0 else torch.zeros)((V, H), device=dev, dtype=dw_dt) if (wg and ndw) else None
        if mw_p > 0:
            lbuf = torch.empty((min(mw_p, ec), V), device=dev, dtype=gdt)
            for st in range(0, mw_p, ec):
                en = min(st + ec, mw_p)
                hc = (hw[st:en] if hw.dtype == gdt else hw[st:en].to(gdt)).contiguous()
                yc, lc = yw[st:en].contiguous(), lbuf[: en - st]
                torch.mm(hc, wc.t(), out=lc)
                if ext is not None:
                    a_sl = abuf[st:en] if abuf is not None else None
                    ext.rowwise_softcap_ce_inplace_cuda(lc, yc, lw[st:en], a_sl, inv_d, ign, cap, hsc, wg)
                else:
                    with torch.enable_grad():
                        xf = lc.float().detach().requires_grad_(wg)
                        lv = F.cross_entropy(
                            cap * torch.tanh(xf / cap) if hsc else xf, yc, ignore_index=ign, reduction="none"
                        )
                        lw[st:en] = lv.detach()
                        if abuf is not None:
                            abuf[st:en] = ((xf.detach().argmax(dim=-1) == yc) & (yc != ign)).float()
                        if wg:
                            lc.copy_(torch.autograd.grad(lv.sum(), xf)[0].to(lc.dtype))
                if wg:
                    if ndh and ghw is not None:
                        torch.mm(lc, wc, out=ghw[st:en])
                    if ndw and gw is not None:
                        if dw_dt == gdt:
                            torch.mm(lc.t(), hc, out=gw) if st == 0 else gw.addmm_(lc.t(), hc)
                        else:
                            gw.copy_(torch.mm(lc.t(), hc)) if st == 0 else gw.add_(torch.mm(lc.t(), hc))
            del lbuf
        tl = lw.sum()
        if acc_box is not None and abuf is not None:
            inv_cnt = (
                inv_d
                if (num_items_t is None and inv_d is not None)
                else ((yw != ign) & (yw >= 0) & (yw < V)).float().sum().clamp(min=1.0).reciprocal()
            )
            acc_box.append((abuf.sum() * inv_cnt).detach())
        ghf = None
        if wg and ndh and ghw is not None:
            ghf = (
                torch.zeros((hf.shape[0], H), device=dev, dtype=gdt).index_copy_(0, active_idx, ghw[:mw])
                if active_idx is not None
                else ghw[:mw]
            )
        ctx.save_for_backward(ghf, gw, None if pre_scaled else inv_d)
        ctx.meta = (orig, hidden.dtype, weight.dtype)
        return tl * inv_d if inv_d is not None else tl

    @staticmethod
    def backward(ctx: Any, go: torch.Tensor):
        ghf, gw, inv_d = ctx.saved_tensors
        orig, hdt, wdt = ctx.meta
        sc = go.to(torch.float32) if inv_d is None else (go.to(inv_d.dtype) * inv_d)
        ext = get_core_ptx_ext() if (sc.is_cuda and sc.numel() == 1) else None

        def _scale_out(t: torch.Tensor | None, dt: torch.dtype) -> torch.Tensor | None:
            if t is None:
                return None
            if ext is not None and t.is_cuda and t.dtype == dt == torch.bfloat16 and t.is_contiguous():
                ext.maybe_scale_bf16_inplace_cuda(t, sc)
                return t
            return t.mul_(sc) if t.dtype == dt else (t.float() * sc).to(dt)

        gh = _scale_out(ghf, hdt)
        return (gh.view(orig) if gh is not None else None), _scale_out(gw, wdt), None, None, None, None


def _stage_h2d(vals: list, dtype: torch.dtype, dev: torch.device, key: str) -> torch.Tensor:
    ring = _h2d_ring.setdefault((dev.index, dtype, key), [0, [None] * 4])
    idx, n = ring[0] & 3, len(vals)
    ring[0] += 1
    entry = ring[1][idx]
    if entry is None or entry[0].numel() < n:
        cap = max(n, 2048)
        entry = (
            torch.empty((cap,), dtype=dtype, pin_memory=True),
            torch.empty((cap,), dtype=dtype, device=dev),
            torch.cuda.Event(),
            False,
        )
    h, d, ev, used = entry
    if used:
        ev.synchronize()
    h[:n].copy_(torch.tensor(vals, dtype=dtype))
    d[:n].copy_(h[:n], non_blocking=True)
    ev.record(torch.cuda.current_stream(dev))
    ring[1][idx] = (h, d, ev, True)
    return d[:n]


def ptx_adamw_bf16_sr_multi_step(updates: Any, grad_scale, skip, grid_mult: int = 0) -> bool:
    ext = get_core_ptx_ext()
    if not updates or ext is None:
        return False
    dev, gdt = updates[0].tensors[0].device, updates[0].tensors[1].dtype
    if dev.type != "cuda" or gdt not in (torch.bfloat16, torch.float32):
        return False
    rows: list[list[int]] = [[] for _ in range(7)]
    hp, tb = [], 0
    for u in updates:
        p, g, ea, eq = u.tensors
        n = p.numel()
        if not (
            all(t.is_contiguous() and t.numel() == n for t in (p, g, ea, eq))
            and p.dtype == ea.dtype == eq.dtype == torch.bfloat16
        ):
            return False
        for i, v in enumerate((p.data_ptr(), g.data_ptr(), ea.data_ptr(), eq.data_ptr(), n, int(u.seed), tb)):
            rows[i].append(v)
        tb += (n + 2047) // 2048
        b1, b2, ss, bc2, eps, wdf, om1, om2 = u.hparams
        hp.extend((b1, b2, ss, bc2, eps, wdf, om1, om2))
    if tb == 0:
        return True
    meta, hpt = (
        _stage_h2d([v for r in rows for v in r], torch.int64, dev, "aw_m"),
        _stage_h2d(hp, torch.float32, dev, "aw_h"),
    )
    gs = grad_scale.to(device=dev, dtype=torch.float32) if grad_scale is not None else None
    sk = skip.to(device=dev, dtype=torch.bool) if skip is not None else None
    ext.adamw_bf16_sr_multi_cuda(
        meta, hpt, len(updates), tb, gdt == torch.float32, grid_mult or ADAMW_GRID_MULT, gs, sk
    )
    return True


def ptx_adamw_fused_multi_step(entries: list[tuple], grad_scale=None) -> bool:
    """Single-launch persistent SM90 PTX AdamW for stock ``adamw_torch_fused`` (both FP32 and BF16)."""
    ext = get_core_ptx_ext()
    if not entries or ext is None:
        return False
    dev, dt = entries[0][0].device, entries[0][0].dtype
    if dev.type != "cuda" or dt not in (torch.float32, torch.bfloat16):
        return False
    is_bf, blk_sz = (dt == torch.bfloat16), (2048 if dt == torch.bfloat16 else 1024)
    rows: list[list[int]] = [[] for _ in range(6)]
    hp, tb = [], 0
    for p, g, ea, eq, hvals in entries:
        n = p.numel()
        if not all(t.is_contiguous() and t.dtype == dt and t.device == dev and t.numel() == n for t in (p, g, ea, eq)):
            return False
        for i, v in enumerate((p.data_ptr(), g.data_ptr(), ea.data_ptr(), eq.data_ptr(), n, tb)):
            rows[i].append(v)
        tb += (n + blk_sz - 1) // blk_sz
        hp.extend(hvals)
    if tb == 0:
        return True
    meta = _stage_h2d([v for r in rows for v in r], torch.int64, dev, "awf_m")
    hpt = _stage_h2d(hp, torch.float32, dev, "awf_h")
    gs = grad_scale.to(device=dev, dtype=torch.float32) if grad_scale is not None else None
    ext.adamw_fused_multi_cuda(meta, hpt, len(entries), tb, is_bf, gs)
    return True


def ptx_local_grad_norm_sq(shards: list[torch.Tensor], *, device: Any) -> torch.Tensor | None:
    ext = get_core_ptx_ext()
    if not shards or ext is None:
        return None
    dev = shards[0].device
    if dev.type != "cuda" or torch.cuda.get_device_capability(dev)[0] != 9:
        return None
    rows, tb = [[] for _ in range(4)], 0
    for s in shards:
        if s.device != dev or not s.is_contiguous() or s.dtype not in (torch.bfloat16, torch.float32):
            return None
        if (n := s.numel()) == 0:
            continue
        f32 = 1 if s.dtype == torch.float32 else 0
        for i, v in enumerate((s.data_ptr(), n, f32, tb)):
            rows[i].append(v)
        tb += (n + (1023 if f32 else 2047)) // (1024 if f32 else 2048)
    if tb == 0:
        return torch.zeros((), device=device, dtype=torch.float32)
    out = ext.grad_norm_sq_cuda(_stage_h2d([v for r in rows for v in r], torch.int64, dev, "gn_m"), len(rows[0]), tb)
    return out if out.device == torch.device(device) else out.to(device)


def causal_lm_ptx_softcap_loss(
    hidden_states,
    lm_head_weight,
    labels=None,
    *,
    shift_labels=None,
    active_indices=None,
    num_items_in_batch=None,
    softcap=None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    return_accuracy: bool = False,
):
    if shift_labels is None:
        if labels is None:
            raise ValueError("Either labels or shift_labels must be provided.")
        hidden_states, shift_labels = hidden_states[..., :-1, :], labels[..., 1:]
    acc_box: list[torch.Tensor] | None = [] if return_accuracy else None
    num_t: torch.Tensor | None = None
    if num_items_in_batch is not None:
        rd = _unwrap_dtensor(num_items_in_batch) if isinstance(num_items_in_batch, torch.Tensor) else None
        num_t = (
            rd
            if rd is not None
            else torch.tensor(float(num_items_in_batch), device=hidden_states.device, dtype=torch.float32)
        )
    cfg = (softcap, int(ignore_index), "sum" if num_t is not None else "mean", int(chunk_rows), acc_box)
    args = tuple(_unwrap_dtensor(t) for t in (hidden_states, lm_head_weight, shift_labels, active_indices))
    loss = _PTXSoftcapCEFn.apply(*args, num_t, cfg)
    if not return_accuracy:
        return loss
    return loss, (acc_box[0] if acc_box else torch.zeros((), device=loss.device, dtype=torch.float32))
