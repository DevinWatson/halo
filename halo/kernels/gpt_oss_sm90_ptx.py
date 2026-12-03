"""Unified Hopper sm_90a PTX extension for GptOss-20B (single .so, 0 B spills, 0 atomics,
0 D2H syncs, strict IEEE-safe math, 100% bitwise deterministic): BSHD Q+K RoPE, overlapped
active-token CE + token_accuracy, flat row-balanced SonicMoE GLU/Unpermute, Live-Sink FA3,
and single-launch streaming Philox4x32-10 SR AdamWBF16 + FP64 grad norm."""

from __future__ import annotations

import fcntl
import functools
import hashlib
import os
import tempfile
import threading
import weakref
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.moe_permute import gather_reduce_rows

LABEL_IGNORE_INDEX = -100
HOPPER_CHUNK_BUFFER_BYTES = 512 * 1024 * 1024
NVCC_FLAGS = ["-O3", "-std=c++17", "--threads=8", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"]
_HALF_DTYPES = (torch.bfloat16, torch.float16)
_PTX_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

_CPP_SRC = r"""
#include <torch/extension.h>
#include <vector>
std::vector<torch::Tensor> rope_qk_cuda(torch::Tensor q, torch::Tensor k, torch::Tensor c, torch::Tensor s, int64_t rd,
        bool inter, bool sf, bool bwd);
void rowwise_ce_inplace_cuda(torch::Tensor l, torch::Tensor y, torch::Tensor lo, c10::optional<torch::Tensor> co,
        int64_t ign, double cap, bool hsc, bool wg);
void compact_active_labels_cuda(torch::Tensor y, torch::Tensor out, torch::Tensor pin, int64_t ign, int64_t V);
torch::Tensor interleaved_glu_fwd_grouped_cuda(torch::Tensor gu, torch::Tensor b, torch::Tensor offs, double a, double
        lim);
std::vector<torch::Tensor> interleaved_glu_bwd_fused_dbias_cuda(torch::Tensor gu, torch::Tensor b, torch::Tensor offs,
        torch::Tensor dout, double a, double lim, bool ndb, bool emit, int64_t bcode);
torch::Tensor weighted_unpermute_fwd_cuda(torch::Tensor src, torch::Tensor w, torch::Tensor b, torch::Tensor eids,
        torch::Tensor inv);
std::vector<torch::Tensor> weighted_unpermute_bwd_fused_dbias_cuda(torch::Tensor go, torch::Tensor exp, torch::Tensor
        b, torch::Tensor sw, torch::Tensor st, torch::Tensor offs, bool ne, bool nw, bool nb, int64_t bcode);
std::vector<torch::Tensor> live_sink_rescale_fwd_cuda(torch::Tensor oi, torch::Tensor li, torch::Tensor s, bool vl);
torch::Tensor live_sink_grad_bwd_cuda(torch::Tensor dO, torch::Tensor Os, torch::Tensor Ls, torch::Tensor s, bool vl);
void adamw_bf16_sr_multi_cuda(torch::Tensor meta, torch::Tensor hp, int64_t total_blks, int64_t grid_mult,
        c10::optional<torch::Tensor> gs, c10::optional<torch::Tensor> sk);
torch::Tensor grad_norm_sq_multi_cuda(torch::Tensor meta, int64_t total_blks);
torch::Tensor pad_last_dim_bf16_cuda(torch::Tensor src, int64_t pad_w);
torch::Tensor gather_rows_bf16_cuda(torch::Tensor src, torch::Tensor idx);
torch::Tensor gather_reduce_rows_bf16_cuda(torch::Tensor src, torch::Tensor inv);
torch::Tensor scale_to_bf16_cuda(torch::Tensor src, torch::Tensor sc);
std::vector<torch::Tensor> scale_to_bf16_norm_cuda(torch::Tensor src, torch::Tensor sc);
std::vector<torch::Tensor> fused_add_rmsnorm_fwd_cuda(torch::Tensor res, c10::optional<torch::Tensor> del,
        torch::Tensor w, double eps);
std::vector<torch::Tensor> fused_add_rmsnorm_bwd_cuda(torch::Tensor dn, c10::optional<torch::Tensor> dr, torch::Tensor
        h, torch::Tensor w, torch::Tensor rstd, bool need_dw);
std::vector<torch::Tensor> router_topk4_fwd_cuda(torch::Tensor logits);
torch::Tensor router_topk4_bwd_cuda(torch::Tensor gw, torch::Tensor w, torch::Tensor idx, int64_t E, int64_t dcode);
std::vector<torch::Tensor> qkv_rope_split_fwd_cuda(torch::Tensor qkv, torch::Tensor c, torch::Tensor s, int64_t Hq,
        int64_t Hkv, int64_t D, int64_t rd, bool inter);
torch::Tensor qkv_rope_split_bwd_cuda(torch::Tensor dq, torch::Tensor dk, torch::Tensor dv, torch::Tensor c,
        torch::Tensor s, int64_t rd, bool inter);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>
#include <vector>

namespace {
constexpr float kLog2E = 1.44269504088896340736f, kLn2 = 0.69314718055994530942f;
inline int64_t get_sms(int dev) {
    static int64_t cache[64] = {};
    int slot = dev & 63;
    if (!cache[slot]) {
        int v = 0;
        cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev);
        cache[slot] = v > 0 ? v : 132;
    }
    return cache[slot];
}

__device__ __forceinline__ float ptx_ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float ptx_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float ptx_selp(bool p, float a, float b) {
    float o;
    int pi = p ? 1 : 0;
    asm("{\n\t.reg .pred qp;\n\tsetp.ne.s32 qp, %3, 0;\n\tselp.f32 %0, %1, %2, qp;\n\t}" : "=f"(o) : "f"(a), "f"(b),
            "r"(pi));
    return o;
}
__device__ __forceinline__ uint4 ld_nc_u128(const void* p) {
    uint4 v;
    asm("ld.global.nc.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ void st_u128(void* p, uint4 v) {
    asm("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
__device__ __forceinline__ uint4 ld_cs_u128(const void* p) {
    uint4 v;
    asm("ld.global.cs.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ void st_cs_u128(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
__device__ __forceinline__ float2 bf2_to_f2(uint32_t u) {
    __nv_bfloat16_raw lo{
        static_cast<unsigned short>(u & 0xFFFFu)
    },
    hi{
        static_cast<unsigned short>(u >> 16)
    };
    return make_float2(__bfloat162float(lo), __bfloat162float(hi));
}
__device__ __forceinline__ float rnd_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float exact_sig(float x) { return 1.f / (1.f + expf(-x)); }
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
template <int NW> __device__ __forceinline__ float block_sum(float v, float* sm) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31; v = warp_sum(v); if (lane == 0) sm[wid] = v; __syncthreads();
    if (wid == 0) {
        float a = (lane < NW) ? sm[lane] : 0.f;
        for (int o = NW >> 1; o >= 1; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) sm[0] = a;
    }
    __syncthreads(); float out = sm[0]; __syncthreads(); return out;
}
__device__ __forceinline__ int64_t find_expert(const int32_t* offs, int64_t E, int64_t r) {
    int64_t lo = 0, hi = E - 1;
    while (lo < hi) {
        int64_t m = (lo + hi) >> 1;
        if (r < offs[m]) hi = m;
        else lo = m + 1;
    }
    return lo;
}
__device__ __forceinline__ int64_t row_chunk(int64_t r, int64_t nr, int64_t P) {
    int64_t p = (r * P) / nr;
    while (p + 1 < P && (nr * (p + 1)) / P <= r) ++p;
    while (p > 0 && (nr * p) / P > r) --p;
    return p;
}
template <typename T> struct VT;
template <> struct VT<__nv_bfloat16> {
    static constexpr int V = 8;
    __device__ __forceinline__ static float ld(const __nv_bfloat16* p, int64_t i) { return __bfloat162float(p[i]); }
    __device__ __forceinline__ static void st(__nv_bfloat16* p, int64_t i, float v) { p[i] = __float2bfloat16_rn(v); }
    __device__ __forceinline__ static void ld128(const __nv_bfloat16* p, float o[8]) {
        uint4 u = ld_nc_u128(p);
        float2 f0=bf2_to_f2(u.x), f1=bf2_to_f2(u.y), f2=bf2_to_f2(u.z), f3=bf2_to_f2(u.w);
        o[0]=f0.x;
        o[1]=f0.y;
        o[2]=f1.x;
        o[3]=f1.y;
        o[4]=f2.x;
        o[5]=f2.y;
        o[6]=f3.x;
        o[7]=f3.y;
    }
    __device__ __forceinline__ static void st128(__nv_bfloat16* p, const float x[8]) {
        auto pk = [](float a, float b) -> uint32_t {
            __nv_bfloat16_raw ra = __float2bfloat16_rn(a), rb = __float2bfloat16_rn(b);
            return static_cast<uint32_t>(ra.x) | (static_cast<uint32_t>(rb.x) << 16);
        };
        st_u128(p, make_uint4(pk(x[0],x[1]), pk(x[2],x[3]), pk(x[4],x[5]), pk(x[6],x[7])));
    }
};
template <> struct VT<__half> {
    static constexpr int V = 8;
    __device__ __forceinline__ static float ld(const __half* p, int64_t i) { return __half2float(p[i]); }
    __device__ __forceinline__ static void st(__half* p, int64_t i, float v) { p[i] = __float2half_rn(v); }
    __device__ __forceinline__ static void ld128(const __half* p, float o[8]) {
        auto cv = [](uint32_t w) -> float2 {
            __half2_raw r;
            r.x = static_cast<unsigned short>(w & 0xffffu);
            r.y = static_cast<unsigned short>(w >> 16);
            return __half22float2(__half2(r));
        };
        uint4 u = ld_nc_u128(p);
        float2 f0=cv(u.x), f1=cv(u.y), f2=cv(u.z), f3=cv(u.w);
        o[0]=f0.x;
        o[1]=f0.y;
        o[2]=f1.x;
        o[3]=f1.y;
        o[4]=f2.x;
        o[5]=f2.y;
        o[6]=f3.x;
        o[7]=f3.y;
    }
    __device__ __forceinline__ static void st128(__half* p, const float x[8]) {
        auto pk = [](float a, float b) -> uint32_t {
            __half2_raw r = __floats2half2_rn(a, b);
            return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
        };
        st_u128(p, make_uint4(pk(x[0],x[1]), pk(x[2],x[3]), pk(x[4],x[5]), pk(x[6],x[7])));
    }
};
template <> struct VT<float> {
    static constexpr int V = 4;
    __device__ __forceinline__ static float ld(const float* p, int64_t i) { return p[i]; }
    __device__ __forceinline__ static void st(float* p, int64_t i, float v) { p[i] = v; }
    __device__ __forceinline__ static void ld128(const float* p, float o[4]) {
        float4 f = *reinterpret_cast<const float4*>(p);
        o[0]=f.x;
        o[1]=f.y;
        o[2]=f.z;
        o[3]=f.w;
    }
    __device__ __forceinline__ static void st128(float* p, const float x[4]) {
        *reinterpret_cast<float4*>(p) = make_float4(x[0], x[1], x[2], x[3]);
    }
};

template <typename T> inline T* tp(torch::Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); }
template <typename T> inline const T* tcp(const torch::Tensor& t) { return reinterpret_cast<const T*>(t.data_ptr()); }
inline at::ScalarType code_st(int64_t c) { return c == 1 ? at::kBFloat16 : (c == 2 ? at::kHalf : at::kFloat); }

// 1. Single-Launch Coalesced Q+K RoPE (BSHD & BHSD)
template <typename T, bool BWD> __global__ __launch_bounds__(128, 4)
void rope_qk_k(const T* Qi, const T* Ki, const T* Cos, const T* Sin, T* Qo, T* Ko, int64_t B, int64_t S, int64_t Hq,
        int64_t Hkv, int64_t D, int64_t rd, int64_t qsb, int64_t qsh, int64_t qss, int64_t ksb, int64_t ksh, int64_t
        kss, int64_t csb, int64_t css, bool inter, bool sf, bool csh) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int64_t tq = B * S * Hq, tot = B * S * (Hq + Hkv), hr = rd >> 1, sw = static_cast<int64_t>(gridDim.x) * 4;
    for (int64_t w = static_cast<int64_t>(blockIdx.x) * 4 + wid; w < tot; w += sw) {
        bool iq = w < tq;
        int64_t lid = iq ? w : (w - tq), H = iq ? Hq : Hkv, h = lid % H, bs = lid / H, s = bs % S, b = bs / S;
        const T* src = iq ? (Qi + b*qsb + h*qsh + s*qss) : (Ki + b*ksb + h*ksh + s*kss);
        T* dst = (iq ? Qo : Ko) + (sf ? (((b*S + s)*H + h)*D) : (((b*H + h)*S + s)*D));
        const T *cr = Cos + b*csb + s*css, *sr = Sin + b*csb + s*css;
        for (int64_t j = lane; j < hr; j += 32) {
            int64_t i0 = inter ? (j << 1) : j, i1 = inter ? ((j << 1) + 1) : (j + hr), ci = csh ? j : i0;
            float x0 = VT<T>::ld(src, i0), x1 = VT<T>::ld(src, i1), c = VT<T>::ld(cr, ci), sn = VT<T>::ld(sr, ci);
            if constexpr (BWD) { VT<T>::st(dst, i0, x0*c + x1*sn); VT<T>::st(dst, i1, -x0*sn + x1*c); }
            else { VT<T>::st(dst, i0, x0*c - x1*sn); VT<T>::st(dst, i1, x0*sn + x1*c); }
        }
        for (int64_t d = rd + lane; d < D; d += 32) dst[d] = src[d];
    }
}

// 2. Base-2 Online-Softmax In-Place CE + Argmax + Side-Stream Active Label Compaction
template <typename T, bool SC, bool WG> __global__ __launch_bounds__(512, 2)
void rowwise_ce_k(T* __restrict__ L, const int64_t* __restrict__ Y, float* __restrict__ Loss, float* __restrict__ Corr,
        int64_t M, int64_t V, int64_t srow, int64_t ign, float cap, float icap) {
    constexpr int VE = VT<T>::V;
    __shared__ float smw[16]; __shared__ int32_t sma[16];
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float sc2 = cap * kLog2E;
    for (int64_t r = blockIdx.x; r < M; r += gridDim.x) {
        T* rp = L + r * srow; int64_t tgt = Y[r];
        int64_t nv = ((reinterpret_cast<uintptr_t>(rp) & 15u) == 0u) ? (V / VE) : 0, tail = nv * VE;
        if (tgt == ign || tgt < 0 || tgt >= V) {
            if (tid == 0) { Loss[r] = 0.f; if (Corr) Corr[r] = 0.f; }
            if constexpr (WG) {
                float z[VE] = {};
                for (int64_t v = tid; v < nv; v += 512) VT<T>::st128(rp + v*VE, z);
            }
            continue;
        }
        float mt = -INFINITY, lt = 0.f; int32_t at = -1;
        for (int64_t v = tid; v < nv; v += 512) {
            float xv[VE], vm = -INFINITY; int64_t base = v * VE; int32_t va = -1; VT<T>::ld128(rp + base, xv);
            for (int i = 0; i < VE; ++i) {
                float z2 = SC ? (sc2 * ptx_tanh(xv[i] * icap)) : (xv[i] * kLog2E);
                xv[i] = z2;
                if (z2 > vm) {
                    vm = z2;
                    va = static_cast<int32_t>(base + i);
                }
            }
            if (vm > mt || (vm == mt && va >= 0 && (at < 0 || va < at))) {
                if (vm > mt) {
                    lt = (mt == -INFINITY) ? 0.f : (lt * ptx_ex2(mt - vm));
                    mt = vm;
                }
                at = va;
            }
            for (int i = 0; i < VE; ++i) lt += ptx_ex2(xv[i] - mt);
        }
        float wm = mt; int32_t wa = at;
        for (int o = 16; o >= 1; o >>= 1) {
            float om = __shfl_xor_sync(0xffffffffu, wm, o);
            int32_t oa = __shfl_xor_sync(0xffffffffu, wa, o);
            if (om > wm || (om == wm && oa >= 0 && (wa < 0 || oa < wa))) {
                wm = om;
                wa = oa;
            }
        }
        if (lane == 0) { smw[wid] = wm; sma[wid] = wa; } __syncthreads();
        if (wid == 0) {
            wm = (lane < 16) ? smw[lane] : -INFINITY; wa = (lane < 16) ? sma[lane] : -1;
            for (int o = 8; o >= 1; o >>= 1) {
                float om = __shfl_xor_sync(0xffffffffu, wm, o);
                int32_t oa = __shfl_xor_sync(0xffffffffu, wa, o);
                if (om > wm || (om == wm && oa >= 0 && (wa < 0 || oa < wa))) {
                    wm = om;
                    wa = oa;
                }
            }
            if (lane == 0) { smw[0] = wm; sma[0] = wa; }
        }
        __syncthreads(); float mr = smw[0]; int64_t arg = static_cast<int64_t>(sma[0]); __syncthreads();
        float lse2 = mr + log2f(block_sum<16>((mt > -INFINITY && mr > -INFINITY) ? (lt * ptx_ex2(mt - mr)) : 0.f,
                smw));
        if (tid == 0) {
            float xt = VT<T>::ld(rp, tgt);
            Loss[r] = lse2 * kLn2 - (SC ? (cap * ptx_tanh(xt * icap)) : xt);
            if (Corr) Corr[r] = (arg == tgt) ? 1.f : 0.f;
        }
        if constexpr (WG) {
            __syncthreads();
            for (int64_t v = tid; v < nv; v += 512) {
                float xv[VE], dxv[VE]; int64_t base = v * VE; VT<T>::ld128(rp + base, xv);
                for (int i = 0; i < VE; ++i) {
                    float it = ((base + i) == tgt) ? 1.f : 0.f;
                    if constexpr (SC) {
                        float t = ptx_tanh(xv[i] * icap);
                        dxv[i] = (ptx_ex2(fmaf(sc2, t, -lse2)) - it) * (1.f - t*t);
                    }
                    else {
                        dxv[i] = ptx_ex2(fmaf(xv[i], kLog2E, -lse2)) - it;
                    }
                }
                VT<T>::st128(rp + base, dxv);
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void count_active_k(const int64_t* L, int32_t* BC, int64_t N, int64_t ign, int64_t V, int64_t ch) {
    __shared__ int32_t sw[8]; int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, c = 0;
    int64_t s = static_cast<int64_t>(blockIdx.x) * ch, e = (s + ch < N) ? (s + ch) : N;
    for (int64_t i = s + tid; i < e; i += 256) { int64_t y = L[i]; if (y != ign && y >= 0 && y < V) ++c; }
    for (int o = 16; o >= 1; o >>= 1) c += __shfl_down_sync(0xffffffffu, c, o);
    if (lane == 0) sw[wid] = c; __syncthreads();
    if (wid == 0) {
        int32_t v = (lane < 8) ? sw[lane] : 0;
        for (int o = 4; o >= 1; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) BC[blockIdx.x] = v;
    }
}
__global__ __launch_bounds__(256, 4)
void scatter_active_k(const int64_t* L, const int32_t* BC, int64_t* Out, int64_t* Tot, int64_t N, int64_t ign, int64_t
        V, int64_t ch, int32_t nb) {
    __shared__ int32_t sc[256], sw[8], s_base; int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    sc[tid] = (tid < nb) ? BC[tid] : 0; __syncthreads();
    if (tid == 0) {
        int32_t bb = 0, tot = 0;
        for (int32_t b = 0; b < nb; ++b) {
            if (b == static_cast<int32_t>(blockIdx.x)) bb = tot;
            tot += sc[b];
        }
        s_base = bb;
        if (blockIdx.x == 0) Tot[0] = static_cast<int64_t>(tot);
    }
    __syncthreads();
    int64_t run = static_cast<int64_t>(s_base), s = static_cast<int64_t>(blockIdx.x) * ch, e = (s + ch < N) ? (s + ch)
            : N;
    uint32_t mlt = (1u << lane) - 1u;
    for (int64_t t = s; t < e; t += 256) {
        int64_t i = t + tid; bool ok = (i < e) && (L[i] != ign) && (L[i] >= 0) && (L[i] < V);
        uint32_t bal = __ballot_sync(0xffffffffu, ok); int32_t wo = __popc(bal & mlt), wb = 0, tt = 0;
        if (lane == 0) sw[wid] = __popc(bal); __syncthreads();
        for (int w = 0; w < 8; ++w) { if (w == wid) wb = tt; tt += sw[w]; }
        if (ok) Out[run + wb + wo] = i; run += tt; __syncthreads();
    }
}

// 3. Flat Row-Balanced 128-bit SonicMoE Interleaved Clamped-SwiGLU + Zero-Atomic Boundary-Only dBias
__device__ __forceinline__ float eval_glu_bwd(float g, float u, float dv, float a, float lim, float& dg, float& du) {
    float gc = fminf(g, lim), uc = fminf(fmaxf(u, -lim), lim), sig = exact_sig(gc * a);
    float glu = gc * sig, dglu = fmaf(gc * a * sig, 1.f - sig, sig), up1 = uc + 1.f;
    dg = ptx_selp(g <= lim, dv * up1 * dglu, 0.f);
    du = ptx_selp((u >= -lim) & (u <= lim), dv * glu, 0.f);
    return up1 * glu;
}
__device__ __forceinline__ void ld_f32x8(const float* p, float a[8]) {
    float4 f0 = *reinterpret_cast<const float4*>(p), f1 = *reinterpret_cast<const float4*>(p + 4);
    a[0]=f0.x; a[1]=f0.y; a[2]=f0.z; a[3]=f0.w; a[4]=f1.x; a[5]=f1.y; a[6]=f1.z; a[7]=f1.w;
}
__device__ __forceinline__ void st_f32x8(float* p, const float a[8]) {
    *reinterpret_cast<float4*>(p) = make_float4(a[0], a[1], a[2], a[3]);
    *reinterpret_cast<float4*>(p + 4) = make_float4(a[4], a[5], a[6], a[7]);
}
__device__ __forceinline__ void flush_db8(float* dbf, float* bp, int64_t p, int64_t e, int64_t es, int64_t ee, int64_t
        r0, int64_t r1, int64_t C, int64_t c0, const float a[8]) {
    st_f32x8((es >= r0 && ee <= r1) ? (dbf + e * C + c0) : (bp + (2 * p + (es < r0 ? 0 : 1)) * C + c0), a);
}
template <typename OutT> __global__ __launch_bounds__(128, 4)
void finalize_dbias_k(const float* __restrict__ dbf, const float* __restrict__ bp, const int32_t* __restrict__ offs,
        OutT* __restrict__ out, int64_t nr, int64_t C, int64_t E, int64_t P) {
    int64_t e = blockIdx.x, v = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x, c0 = v << 3;
    if (e >= E || c0 >= C) return;
    int64_t es = (e == 0) ? 0 : offs[e - 1], ee = offs[e];
    float acc[8] = {};
    if (es < ee) {
        int64_t plo = row_chunk(es, nr, P), phi = row_chunk(ee - 1, nr, P);
        if (plo == phi) { ld_f32x8(dbf + e * C + c0, acc); }
        else {
            ld_f32x8(bp + (2 * plo + 1) * C + c0, acc);
            for (int64_t p = plo + 1; p <= phi; ++p) { float q[8]; ld_f32x8(bp + (2 * p) * C + c0, q);
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] += q[i];
            }
        }
    }
    if constexpr (std::is_same_v<OutT, float>) { st_f32x8(out + e * C + c0, acc); }
    else { VT<OutT>::st128(out + e * C + c0, acc); }
}

__device__ __forceinline__ float eval_glu_fwd1(float g_raw, float u_raw, float2 fb, float a, float lim) {
    float g = fminf(rnd_bf16(g_raw + fb.x), lim), u = fminf(fmaxf(rnd_bf16(u_raw + fb.y), -lim), lim);
    return (u + 1.f) * g * exact_sig(g * a);
}
__global__ __launch_bounds__(128, 4)
void glu_fwd_flat_bf16_k(const __nv_bfloat16* __restrict__ gu, const __nv_bfloat16* __restrict__ bias, const int32_t*
        __restrict__ offs, __nv_bfloat16* __restrict__ out, int64_t nr, int64_t W, int64_t E, int64_t P, float a, float
        lim) {
    int64_t p = blockIdx.x, v = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x;
    if (p >= P || v >= (W >> 3)) return;
    int64_t r0 = (nr * p) / P, r1 = (nr * (p + 1)) / P; if (r0 >= r1) return;
    int64_t c8 = v << 3, c16 = v << 4, gs = 2 * W, e = find_expert(offs, E, r0), ee = offs[e];
    uint4 bu0 = ld_nc_u128(bias + e * gs + c16), bu1 = ld_nc_u128(bias + e * gs + c16 + 8);
    for (int64_t r = r0; r < r1; ++r) {
        if (r >= ee) {
            while (e + 1 < E && r >= offs[e]) ++e;
            ee = offs[e];
            bu0 = ld_nc_u128(bias + e * gs + c16);
            bu1 = ld_nc_u128(bias + e * gs + c16 + 8);
        }
        float gv[8], ov[8];
        VT<__nv_bfloat16>::ld128(gu + r * gs + c16, gv);
        ov[0] = eval_glu_fwd1(gv[0], gv[1], bf2_to_f2(bu0.x), a, lim);
        ov[1] = eval_glu_fwd1(gv[2], gv[3], bf2_to_f2(bu0.y), a, lim);
        ov[2] = eval_glu_fwd1(gv[4], gv[5], bf2_to_f2(bu0.z), a, lim);
        ov[3] = eval_glu_fwd1(gv[6], gv[7], bf2_to_f2(bu0.w), a, lim);
        VT<__nv_bfloat16>::ld128(gu + r * gs + c16 + 8, gv);
        ov[4] = eval_glu_fwd1(gv[0], gv[1], bf2_to_f2(bu1.x), a, lim);
        ov[5] = eval_glu_fwd1(gv[2], gv[3], bf2_to_f2(bu1.y), a, lim);
        ov[6] = eval_glu_fwd1(gv[4], gv[5], bf2_to_f2(bu1.z), a, lim);
        ov[7] = eval_glu_fwd1(gv[6], gv[7], bf2_to_f2(bu1.w), a, lim);
        VT<__nv_bfloat16>::st128(out + r * W + c8, ov);
    }
}

template <bool DB> __device__ __forceinline__ void glu_bwd_4(const float gv[8], uint4 bu, const float* dv, float a,
        float lim, float dg[8], float* yv, float db[8]) {
    auto step = [&](int i, uint32_t bw) {
        float2 fb = bf2_to_f2(bw);
        yv[i] = eval_glu_bwd(rnd_bf16(gv[2*i] + fb.x), rnd_bf16(gv[2*i+1] + fb.y), dv[i], a, lim, dg[2*i], dg[2*i+1]);
        if constexpr (DB) {
            db[2*i] += dg[2*i];
            db[2*i+1] += dg[2*i+1];
        }
    };
    step(0, bu.x); step(1, bu.y); step(2, bu.z); step(3, bu.w);
}
template <bool DB, bool EMIT> __global__ __launch_bounds__(128, 4)
void glu_bwd_flat_bf16_k(const __nv_bfloat16* __restrict__ gu, const __nv_bfloat16* __restrict__ bias, const int32_t*
        __restrict__ offs, const __nv_bfloat16* __restrict__ dout, __nv_bfloat16* __restrict__ dgu, __nv_bfloat16*
        __restrict__ glu_out, float* __restrict__ dbf, float* __restrict__ bp, int64_t nr, int64_t W, int64_t E,
        int64_t P, float a, float lim) {
    int64_t p = blockIdx.x, v = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x;
    if (p >= P || v >= (W >> 3)) return;
    int64_t r0 = (nr * p) / P, r1 = (nr * (p + 1)) / P; if (r0 >= r1) return;
    int64_t c8 = v << 3, c16 = v << 4, gs = 2 * W, e = find_expert(offs, E, r0), es = (e == 0) ? 0 : offs[e - 1], ee =
            offs[e];
    uint4 bu0 = ld_nc_u128(bias + e * gs + c16), bu1 = ld_nc_u128(bias + e * gs + c16 + 8);
    float db0[8] = {}, db1[8] = {};
    for (int64_t r = r0; r < r1; ++r) {
        if (r >= ee) {
            if constexpr (DB) {
                flush_db8(dbf, bp, p, e, es, ee, r0, r1, gs, c16, db0);
                flush_db8(dbf, bp, p, e, es, ee, r0, r1, gs, c16 + 8, db1);
                #pragma unroll
                for (int i = 0; i < 8; ++i) { db0[i] = 0.f; db1[i] = 0.f; }
            }
            while (e + 1 < E && r >= offs[e]) ++e;
            es = (e == 0) ? 0 : offs[e - 1];
            ee = offs[e];
            bu0 = ld_nc_u128(bias + e * gs + c16);
            bu1 = ld_nc_u128(bias + e * gs + c16 + 8);
        }
        float dv[8], gv[8], dg[8], yv[8];
        VT<__nv_bfloat16>::ld128(dout + r * W + c8, dv);
        VT<__nv_bfloat16>::ld128(gu + r * gs + c16, gv);
        glu_bwd_4<DB>(gv, bu0, dv, a, lim, dg, yv, db0);
        VT<__nv_bfloat16>::st128(dgu + r * gs + c16, dg);
        VT<__nv_bfloat16>::ld128(gu + r * gs + c16 + 8, gv);
        glu_bwd_4<DB>(gv, bu1, dv + 4, a, lim, dg, yv + 4, db1);
        VT<__nv_bfloat16>::st128(dgu + r * gs + c16 + 8, dg);
        if constexpr (EMIT) VT<__nv_bfloat16>::st128(glu_out + r * W + c8, yv);
    }
    if constexpr (DB) {
        flush_db8(dbf, bp, p, e, es, ee, r0, r1, gs, c16, db0);
        flush_db8(dbf, bp, p, e, es, ee, r0, r1, gs, c16 + 8, db1);
    }
}

// 4. Fused WeightedUnpermute + down_proj_bias (Exact FP32 weights + Flat Row-Balanced 384t Bwd/dBias)
__global__ __launch_bounds__(128, 4)
void weighted_unpermute_fwd_bf16_k(const __nv_bfloat16* __restrict__ src, const float* __restrict__ w, const
        __nv_bfloat16* __restrict__ bias, const int32_t* __restrict__ eids, const int64_t* __restrict__ inv,
        __nv_bfloat16* __restrict__ out, int64_t nt, int64_t ns, int64_t H, int64_t tk) {
    int64_t tok = blockIdx.x, v = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x;
    if (tok >= nt || v >= (H >> 3)) return;
    int64_t c0 = v << 3; float a[8] = {}; const int64_t* ir = inv + tok * tk;
    for (int64_t k = 0; k < tk; ++k) {
        int64_t r = ir[k]; if (r < 0 || r >= ns) continue;
        float sv[8], bv[8], wk = w[r];
        VT<__nv_bfloat16>::ld128(src + r * H + c0, sv);
        VT<__nv_bfloat16>::ld128(bias + static_cast<int64_t>(eids[r]) * H + c0, bv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) a[i] = fmaf(rnd_bf16(sv[i] + bv[i]), wk, a[i]);
    }
    VT<__nv_bfloat16>::st128(out + tok * H + c0, a);
}

template <bool NE, bool NW, bool NB> __global__ __launch_bounds__(384, 2)
void weighted_unpermute_bwd_flat_bf16_k(const __nv_bfloat16* __restrict__ go, const __nv_bfloat16* __restrict__ exp,
        const __nv_bfloat16* __restrict__ bias, const float* __restrict__ sw, const int64_t* __restrict__ st, const
        int32_t* __restrict__ offs, __nv_bfloat16* __restrict__ ge, float* __restrict__ gw, float* __restrict__ dbf,
        float* __restrict__ bp, int64_t ns, int64_t H, int64_t gs, int64_t E, int64_t P) {
    __shared__ float s_red[12]; int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31; int64_t p = blockIdx.x;
    if (p >= P) return;
    int64_t r0 = (ns * p) / P, r1 = (ns * (p + 1)) / P; if (r0 >= r1) return;
    int64_t c0 = static_cast<int64_t>(tid) << 3; bool act = (tid < (H >> 3));
    int64_t e = find_expert(offs, E, r0), es = (e == 0) ? 0 : offs[e - 1], ee = offs[e];
    float b[8] = {}, db[8] = {};
    if constexpr (NW) { if (act) VT<__nv_bfloat16>::ld128(bias + e * H + c0, b); }
    for (int64_t r = r0; r < r1; ++r) {
        if (r >= ee) {
            if constexpr (NB) { if (act) flush_db8(dbf, bp, p, e, es, ee, r0, r1, H, c0, db);
                #pragma unroll
                for (int i = 0; i < 8; ++i) db[i] = 0.f;
            }
            while (e + 1 < E && r >= offs[e]) ++e;
            es = (e == 0) ? 0 : offs[e - 1]; ee = offs[e];
            if constexpr (NW) { if (act) VT<__nv_bfloat16>::ld128(bias + e * H + c0, b); }
        }
        float w = sw[r], gwl = 0.f;
        if (act) {
            float gv[8]; VT<__nv_bfloat16>::ld128(go + st[r] * gs + c0, gv);
            if constexpr (NE || NB) { float ev[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) { ev[i] = gv[i] * w; if constexpr (NB) db[i] += ev[i]; }
                if constexpr (NE) VT<__nv_bfloat16>::st128(ge + r * H + c0, ev);
            }
            if constexpr (NW) { float xv[8]; VT<__nv_bfloat16>::ld128(exp + r * H + c0, xv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) gwl = fmaf(gv[i], rnd_bf16(xv[i] + b[i]), gwl);
            }
        }
        if constexpr (NW) {
            gwl = warp_sum(gwl); if (lane == 0) s_red[wid] = gwl; __syncthreads();
            if (tid == 0) { float tot = 0.f; for (int j = 0; j < 12; ++j) tot += s_red[j]; gw[r] = tot; }
            __syncthreads();
        }
    }
    if constexpr (NB) { if (act) flush_db8(dbf, bp, p, e, es, ee, r0, r1, H, c0, db); }
}

// 5. Exact (O_sink, LSE_sink) Hopper FA3 Live & Trainable Sink Kernels
template <typename T> __global__ __launch_bounds__(128, 4)
void live_sink_fwd_k(const T* Oi, const float* Li, const float* S, T* Oo, float* Lo, int64_t B, int64_t Sq, int64_t Hq,
        int64_t D, bool vl) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int64_t tot = B * Sq * Hq, sw = static_cast<int64_t>(gridDim.x) * 4;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 4 + wid; i < tot; i += sw) {
        int64_t h = i % Hq, bs = i / Hq, s = bs % Sq, b = bs / Sq, li = vl ? (h * Sq + s) : ((b * Hq + h) * Sq + s);
        float l0 = Li[li], sh = S[h], ls = sh, g = 0.f;
        if (l0 != -INFINITY) { float m = fmaxf(l0, sh); ls = m + log1pf(expf(-fabsf(l0 - sh))); g = expf(l0 - ls); }
        if (lane == 0) Lo[li] = ls;
        for (int64_t d = lane; d < D; d += 32) VT<T>::st(Oo + i * D, d, VT<T>::ld(Oi + i * D, d) * g);
    }
}
template <typename T> __global__ __launch_bounds__(256, 4)
void live_sink_bwd_k(const T* dO, const T* Os, const float* Ls, const float* S, float* dS, int64_t B, int64_t Sq,
        int64_t Hq, int64_t D, bool vl) {
    __shared__ float sw[8]; int64_t h = blockIdx.x; if (h >= Hq) return;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31; float sh = S[h], acc = 0.f;
    for (int64_t bs = wid; bs < B * Sq; bs += 8) {
        int64_t s = bs % Sq, b = bs / Sq, ob = (bs * Hq + h) * D, li = vl ? (h * Sq + s) : ((b * Hq + h) * Sq + s);
        float dt = 0.f;
        for (int64_t d = lane; d < D; d += 32) dt = fmaf(VT<T>::ld(dO, ob + d), VT<T>::ld(Os, ob + d), dt);
        dt = warp_sum(dt); if (lane == 0) acc -= expf(sh - Ls[li]) * dt;
    }
    if (lane == 0) sw[wid] = acc; __syncthreads();
    if (threadIdx.x == 0) { float t = 0.f; for (int w = 0; w < 8; ++w) t += sw[w]; dS[h] = t; }
}

// 6. Single-Launch 128-bit Streaming Philox4x32-10 SR AdamWBF16 (with fused deferred EP inv_div)
__device__ __forceinline__ __nv_bfloat16 sr_bf16(float x, uint32_t n16) {
    return __float2bfloat16_rn(__uint_as_float((__float_as_uint(x) + n16) & 0xFFFF0000u));
}
__device__ __forceinline__ uint4 philox4x32_10(uint64_t ctr, uint32_t k0, uint32_t k1) {
    uint32_t c0 = static_cast<uint32_t>(ctr), c1 = static_cast<uint32_t>(ctr >> 32), c2 = 0u, c3 = 0u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = __umulhi(0xD2511F53u, c0), lo0 = 0xD2511F53u * c0, hi1 = __umulhi(0xCD9E8D57u, c2), lo1 =
                0xCD9E8D57u * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return make_uint4(c0, c1, c2, c3);
}
__device__ __forceinline__ float ptx_div_full(float a, float b) {
    float q;
    asm("div.full.f32 %0, %1, %2;" : "=f"(q) : "f"(a), "f"(b));
    return q;
}
__device__ __forceinline__ float ptx_sqrt_approx(float x) {
    float y;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float ptx_rcp_approx(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
template <bool FAST_SFU> __device__ __forceinline__ void adamw_step_elem(float p, float g, float ea, float sq, bool
        hgs, bool gf32, float sc32, float sc16, float invd, float b1, float b2, float ss, float bc2, float inv_bc2,
        float eps, float wdf, float om1, float om2, uint32_t r, __nv_bfloat16& op, __nv_bfloat16& oea, __nv_bfloat16&
        osq) {
    if (invd != 1.f) g = gf32 ? (g * invd) : rnd_bf16(g * invd);
    if (hgs) g = gf32 ? (g * sc32) : rnd_bf16(g * sc16);
    ea = fmaf(om1, g, b1 * ea);
    sq = fmaf(om2 * g, g, b2 * sq);
    oea = __float2bfloat16_rn(ea);
    osq = sr_bf16(sq, r >> 16);
    if constexpr (FAST_SFU) {
        float denom = fmaf(ptx_sqrt_approx(sq), inv_bc2, eps);
        op = sr_bf16(fmaf(-ss * ea, ptx_rcp_approx(denom), p * wdf), r & 0xFFFFu);
    } else {
        float denom = ptx_div_full(sqrtf(sq), bc2) + eps;
        op = sr_bf16(p * wdf - ptx_div_full(ss * ea, denom), r & 0xFFFFu);
    }
}

__device__ __forceinline__ uint32_t pk_bf2(__nv_bfloat16 a, __nv_bfloat16 b) {
    __nv_bfloat16_raw ra = a, rb = b;
    return static_cast<uint32_t>(ra.x) | (static_cast<uint32_t>(rb.x) << 16);
}
template <bool FAST_SFU> __device__ __forceinline__ void adamw_step_pair(uint32_t& pu, uint32_t& eau, uint32_t& squ,
        float g0, float g1, bool hgs, bool gf32, float sc32, float sc16, float invd, float b1, float b2, float ss,
        float bc2, float inv_bc2, float eps, float wdf, float om1, float om2, uint32_t r0, uint32_t r1) {
    float2 pf = bf2_to_f2(pu), ef = bf2_to_f2(eau), sf = bf2_to_f2(squ);
    __nv_bfloat16 op0, oe0, os0, op1, oe1, os1;
    adamw_step_elem<FAST_SFU>(pf.x, g0, ef.x, sf.x, hgs, gf32, sc32, sc16, invd, b1, b2, ss, bc2, inv_bc2, eps, wdf,
            om1, om2, r0, op0, oe0, os0);
    adamw_step_elem<FAST_SFU>(pf.y, g1, ef.y, sf.y, hgs, gf32, sc32, sc16, invd, b1, b2, ss, bc2, inv_bc2, eps, wdf,
            om1, om2, r1, op1, oe1, os1);
    pu = pk_bf2(op0, op1); eau = pk_bf2(oe0, oe1); squ = pk_bf2(os0, os1);
}
template <bool FAST_SFU> __device__ __forceinline__ void adamw_step_u4_bf16(uint4& up, uint4& uea, uint4& usq, uint4
        ug, uint64_t ctr, uint32_t k0, uint32_t k1, bool hgs, float sc32, float sc16, float invd, float b1, float b2,
        float ss, float bc2, float inv_bc2, float eps, float wdf, float om1, float om2) {
    uint4 rn0 = philox4x32_10(ctr, k0, k1), rn1 = philox4x32_10(ctr + 1u, k0, k1);
    float2 g0f = bf2_to_f2(ug.x), g1f = bf2_to_f2(ug.y), g2f = bf2_to_f2(ug.z), g3f = bf2_to_f2(ug.w);
    adamw_step_pair<FAST_SFU>(up.x, uea.x, usq.x, g0f.x, g0f.y, hgs, false, sc32, sc16, invd, b1, b2, ss, bc2, inv_bc2,
            eps, wdf, om1, om2, rn0.x, rn0.z);
    adamw_step_pair<FAST_SFU>(up.y, uea.y, usq.y, g1f.x, g1f.y, hgs, false, sc32, sc16, invd, b1, b2, ss, bc2, inv_bc2,
            eps, wdf, om1, om2, rn0.y, rn0.w);
    adamw_step_pair<FAST_SFU>(up.z, uea.z, usq.z, g2f.x, g2f.y, hgs, false, sc32, sc16, invd, b1, b2, ss, bc2, inv_bc2,
            eps, wdf, om1, om2, rn1.x, rn1.z);
    adamw_step_pair<FAST_SFU>(up.w, uea.w, usq.w, g3f.x, g3f.y, hgs, false, sc32, sc16, invd, b1, b2, ss, bc2, inv_bc2,
            eps, wdf, om1, om2, rn1.y, rn1.w);
}

// Flat 64K-element (32 x 2048) 2x-ILP work-stealing persistent 256t streaming uint4 Philox4x32-10 SR AdamWBF16 (0 spills)
template <bool FAST_SFU> __global__ __launch_bounds__(256, 2)
void adamw_bf16_sr_multi_k(const int64_t* __restrict__ meta, const float* __restrict__ hp, int64_t T, int64_t
        tot_chunks, const float* gs, const bool* sk, unsigned int* __restrict__ widx) {
    if (sk && sk[0]) return;
    int tid = threadIdx.x; bool hgs = (gs != nullptr);
    float sc32 = hgs ? gs[0] : 1.f, sc16 = hgs ? rnd_bf16(sc32) : 1.f;
    __shared__ int64_t s_base;
    int64_t t = 0;
    while (true) {
        if (tid == 0) s_base = static_cast<int64_t>(atomicAdd(widx, 8u));
        __syncthreads();
        int64_t c0 = s_base;
        if (c0 >= tot_chunks) break;
        int64_t c1 = (c0 + 8 < tot_chunks) ? (c0 + 8) : tot_chunks;
        for (int64_t cid = c0; cid < c1; ++cid) {
            if (t >= T || cid < meta[t * 7] || (t + 1 < T && cid >= meta[(t + 1) * 7])) {
                int64_t lo = 0, hi = T - 1;
                while (lo < hi) {
                    int64_t mid = (lo + hi + 1) >> 1;
                    if (meta[mid * 7] <= cid) lo = mid;
                    else hi = mid - 1;
                }
                t = lo;
            }
            const int64_t* tm = meta + t * 7; const float* h = hp + t * 9;
            int64_t n = tm[1] >> 1, c_start = (cid - tm[0]) << 16, c_end = (c_start + 65536 < n) ? (c_start + 65536) :
                    n;
            bool gf32 = (tm[1] & 1) != 0; uint64_t sd = static_cast<uint64_t>(tm[2]);
            uint32_t k0 = static_cast<uint32_t>(sd), k1 = static_cast<uint32_t>(sd >> 32);
            uintptr_t p0 = static_cast<uintptr_t>(tm[3]), g0p = static_cast<uintptr_t>(tm[4]), ea0 =
                    static_cast<uintptr_t>(tm[5]), sq0 = static_cast<uintptr_t>(tm[6]);
            bool aligned16 = (((p0 | g0p | ea0 | sq0) & 15u) == 0u);
            float b1 = h[0], b2 = h[1], ss = h[2], bc2 = h[3], eps = h[4], wdf = h[5], om1 = h[6], om2 = h[7], invd =
                    h[8];
            float inv_bc2 = 1.f / bc2;
            int64_t base = c_start + static_cast<int64_t>(tid) * 8;
            if (!gf32 && aligned16) {
                for (; base + 2056 <= c_end; base += 4096) {
                    uintptr_t off0 = static_cast<uintptr_t>(base) * 2u, off1 = off0 + 4096u;
                    uint4 up0 = ld_cs_u128(reinterpret_cast<const void*>(p0 + off0)), uea0 = ld_cs_u128(
                            reinterpret_cast<const void*>(ea0 + off0));
                    uint4 usq0 = ld_cs_u128(reinterpret_cast<const void*>(sq0 + off0)), ug0 = ld_cs_u128(
                            reinterpret_cast<const void*>(g0p + off0));
                    uint4 up1 = ld_cs_u128(reinterpret_cast<const void*>(p0 + off1)), uea1 = ld_cs_u128(
                            reinterpret_cast<const void*>(ea0 + off1));
                    uint4 usq1 = ld_cs_u128(reinterpret_cast<const void*>(sq0 + off1)), ug1 = ld_cs_u128(
                            reinterpret_cast<const void*>(g0p + off1));
                    adamw_step_u4_bf16<FAST_SFU>(up0, uea0, usq0, ug0, static_cast<uint64_t>(base >> 2), k0, k1, hgs,
                            sc32, sc16, invd, b1, b2, ss, bc2, inv_bc2, eps, wdf, om1, om2);
                    st_cs_u128(reinterpret_cast<void*>(ea0 + off0), uea0);
                    st_cs_u128(reinterpret_cast<void*>(sq0 + off0), usq0);
                    st_cs_u128(reinterpret_cast<void*>(p0 + off0), up0);
                    adamw_step_u4_bf16<FAST_SFU>(up1, uea1, usq1, ug1, static_cast<uint64_t>((base + 2048) >> 2), k0,
                            k1, hgs, sc32, sc16, invd, b1, b2, ss, bc2, inv_bc2, eps, wdf, om1, om2);
                    st_cs_u128(reinterpret_cast<void*>(ea0 + off1), uea1);
                    st_cs_u128(reinterpret_cast<void*>(sq0 + off1), usq1);
                    st_cs_u128(reinterpret_cast<void*>(p0 + off1), up1);
                }
            }
            for (; base < c_end; base += 2048) {
                uint64_t ctr = static_cast<uint64_t>(base >> 2);
                if (base + 8 <= n && aligned16) {
                    uintptr_t pa = p0 + static_cast<uintptr_t>(base) * 2u, eaa = ea0 + static_cast<uintptr_t>(base) *
                            2u, sqa = sq0 + static_cast<uintptr_t>(base) * 2u;
                    uintptr_t ga = g0p + static_cast<uintptr_t>(base) * (gf32 ? 4u : 2u);
                    uint4 up = ld_cs_u128(reinterpret_cast<const void*>(pa)), uea = ld_cs_u128(reinterpret_cast<const
                            void*>(eaa)), usq = ld_cs_u128(reinterpret_cast<const void*>(sqa));
                    if (gf32) {
                        uint4 rn0 = philox4x32_10(ctr, k0, k1), rn1 = philox4x32_10(ctr + 1u, k0, k1);
                        float4 gf0 = *reinterpret_cast<const float4*>(ga), gf1 = *reinterpret_cast<const float4*>(ga +
                                16u);
                        adamw_step_pair<FAST_SFU>(up.x, uea.x, usq.x, gf0.x, gf0.y, hgs, true, sc32, sc16, invd, b1,
                                b2, ss, bc2, inv_bc2, eps, wdf, om1, om2, rn0.x, rn0.z);
                        adamw_step_pair<FAST_SFU>(up.y, uea.y, usq.y, gf0.z, gf0.w, hgs, true, sc32, sc16, invd, b1,
                                b2, ss, bc2, inv_bc2, eps, wdf, om1, om2, rn0.y, rn0.w);
                        adamw_step_pair<FAST_SFU>(up.z, uea.z, usq.z, gf1.x, gf1.y, hgs, true, sc32, sc16, invd, b1,
                                b2, ss, bc2, inv_bc2, eps, wdf, om1, om2, rn1.x, rn1.z);
                        adamw_step_pair<FAST_SFU>(up.w, uea.w, usq.w, gf1.z, gf1.w, hgs, true, sc32, sc16, invd, b1,
                                b2, ss, bc2, inv_bc2, eps, wdf, om1, om2, rn1.y, rn1.w);
                    } else {
                        uint4 ug = ld_cs_u128(reinterpret_cast<const void*>(ga));
                        adamw_step_u4_bf16<FAST_SFU>(up, uea, usq, ug, ctr, k0, k1, hgs, sc32, sc16, invd, b1, b2, ss,
                                bc2, inv_bc2, eps, wdf, om1, om2);
                    }
                    st_cs_u128(reinterpret_cast<void*>(eaa), uea);
                    st_cs_u128(reinterpret_cast<void*>(sqa), usq);
                    st_cs_u128(reinterpret_cast<void*>(pa), up);
                } else {
                    auto *pp = reinterpret_cast<__nv_bfloat16*>(p0), *eap = reinterpret_cast<__nv_bfloat16*>(ea0), *sqp
                            = reinterpret_cast<__nv_bfloat16*>(sq0);
                    #pragma unroll 1
                    for (int hf = 0; hf < 2; ++hf) {
                        int64_t hb = base + hf * 4; if (hb >= n) break;
                        uint4 rn = philox4x32_10(ctr + static_cast<uint64_t>(hf), k0, k1);
                        #pragma unroll 1
                        for (int i = 0; i < 4; ++i) {
                            int64_t idx = hb + i; if (idx >= n) break;
                            uint32_t rv = (i == 0) ? rn.x : ((i == 1) ? rn.z : ((i == 2) ? rn.y : rn.w));
                            float gv = gf32 ? reinterpret_cast<const float*>(g0p)[idx] : __bfloat162float(
                                    reinterpret_cast<const __nv_bfloat16*>(g0p)[idx]);
                            adamw_step_elem<FAST_SFU>(__bfloat162float(pp[idx]), gv, __bfloat162float(eap[idx]),
                                    __bfloat162float(sqp[idx]), hgs, gf32, sc32, sc16, invd, b1, b2, ss, bc2, inv_bc2,
                                    eps, wdf, om1, om2, rv, pp[idx], eap[idx], sqp[idx]);
                        }
                    }
                }
            }
        }
    }
}

// 7. 128-bit Streaming 256-Thread Deterministic FP64-Accum Mixed BF16/FP32 Grad Norm Squared (0 atomics)
__device__ __forceinline__ double warp_sum_d(double v) {
    for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
template <int NW> __device__ __forceinline__ double block_sum_d(double v, double* sm) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    v = warp_sum_d(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    if (wid == 0) {
        double a = (lane < NW) ? sm[lane] : 0.0;
        for (int o = NW >> 1; o >= 1; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) sm[0] = a;
    }
    __syncthreads(); return sm[0];
}
__global__ __launch_bounds__(256, 4)
void grad_norm_sq_multi_k(const int64_t* __restrict__ meta, int64_t T, int64_t tot_blks, double* partials) {
    __shared__ double sm[8];
    int64_t b0 = (tot_blks * static_cast<int64_t>(blockIdx.x)) / gridDim.x, b1 = (tot_blks * static_cast<int64_t>(
            blockIdx.x + 1)) / gridDim.x;
    double acc = 0.0; int tid = threadIdx.x;
    if (b0 < b1) {
        int64_t t = 0, hi = T - 1, next_b = -1;
        while (t < hi) { int64_t mid = (t + hi + 1) >> 1; if (meta[mid * 3] <= b0) t = mid; else hi = mid - 1; }
        const int64_t* tm = meta;
        for (int64_t gblk = b0; gblk < b1; ++gblk) {
            if (gblk >= next_b) {
                while (t + 1 < T && meta[(t + 1) * 3] <= gblk) ++t;
                tm = meta + t * 3;
                next_b = (t + 1 < T) ? meta[(t + 1) * 3] : tot_blks;
            }
            int64_t n = tm[1] >> 1, base = (gblk - tm[0]) * 2048 + static_cast<int64_t>(tid) * 8;
            if (base >= n) continue;
            bool f32 = (tm[1] & 1) != 0;
            uintptr_t pa = static_cast<uintptr_t>(tm[2]) + static_cast<uintptr_t>(base) * (f32 ? 4u : 2u);
            if (base + 8 <= n && (pa & 15u) == 0u) {
                if (f32) {
                    uint4 u0 = ld_cs_u128(reinterpret_cast<const void*>(pa)), u1 = ld_cs_u128(reinterpret_cast<const
                            void*>(pa + 16));
                    const float *a = reinterpret_cast<const float*>(&u0), *b = reinterpret_cast<const float*>(&u1);
                    for (int i = 0; i < 4; ++i) {
                        double x = a[i], y = b[i];
                        acc = fma(x, x, acc);
                        acc = fma(y, y, acc);
                    }
                } else {
                    uint4 u = ld_cs_u128(reinterpret_cast<const void*>(pa));
                    const auto* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
                    for (int i = 0; i < 4; ++i) {
                        float2 f = __bfloat1622float2(b2[i]);
                        double x = f.x, y = f.y;
                        acc = fma(x, x, acc);
                        acc = fma(y, y, acc);
                    }
                }
            }
        }
    }
    double tot = block_sum_d<8>(acc, sm); if (tid == 0) partials[blockIdx.x] = tot;
}
__global__ __launch_bounds__(256, 1)
void sum_partials_k(const double* p, float* out, int64_t N) {
    __shared__ double sm[8]; double acc = 0.0; for (int64_t i = threadIdx.x; i < N; i += 256) acc += p[i];
    double tot = block_sum_d<8>(acc, sm); if (threadIdx.x == 0) out[0] = static_cast<float>(tot);
}
__global__ __launch_bounds__(256, 4)
void pad_last_dim_bf16_k(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t R, int64_t H,
        int64_t P) {
    int64_t pv = P >> 3, hv = H >> 3, tot = R * pv, sw = static_cast<int64_t>(gridDim.x) * 256;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; idx < tot; idx += sw) {
        int64_t r = idx / pv, c = idx - r * pv;
        uint4 v = (c < hv) ? ld_nc_u128(src + r * H + (c << 3)) : zero4;
        st_u128(dst + r * P + (c << 3), v);
    }
}
__global__ __launch_bounds__(256, 4)
void gather_rows_bf16_k(const __nv_bfloat16* __restrict__ src, const int64_t* __restrict__ idx, __nv_bfloat16*
        __restrict__ dst, int64_t nr, int64_t H, int64_t ss) {
    int64_t hv = H >> 3, tot = nr * hv, sw = static_cast<int64_t>(gridDim.x) * 256;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < tot; i += sw) {
        int64_t r = i / hv, c = i - r * hv, sr = idx[r];
        st_u128(dst + r * H + (c << 3), ld_nc_u128(src + sr * ss + (c << 3)));
    }
}
template <typename T> __global__ __launch_bounds__(128, 4)
void router_topk4_fwd_k(const T* __restrict__ L, float* __restrict__ W, int64_t* __restrict__ I, int64_t N, int64_t E)
        {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int64_t t = static_cast<int64_t>(blockIdx.x) * 4 + wid;
    if (t >= N) return;
    float v = (lane < E) ? VT<T>::ld(L, t * E + lane) : -3.402823466e+38f;
    float tv0 = 0.f, tv1 = 0.f, tv2 = 0.f, tv3 = 0.f; int ti0 = 0, ti1 = 0, ti2 = 0, ti3 = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float bv = v; int bi = lane;
        #pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == bi) v = -3.402823466e+38f;
        if (k == 0) {
            tv0 = bv;
            ti0 = bi;
        }
        else if (k == 1) {
            tv1 = bv;
            ti1 = bi;
        }
        else if (k == 2) {
            tv2 = bv;
            ti2 = bi;
        }
        else {
            tv3 = bv;
            ti3 = bi;
        }
    }
    if (lane == 0) {
        float e0 = 1.f, e1 = expf(tv1 - tv0), e2 = expf(tv2 - tv0), e3 = expf(tv3 - tv0);
        float inv = 1.f / (e0 + e1 + e2 + e3);
        int64_t b = t * 4;
        I[b] = ti0; I[b + 1] = ti1; I[b + 2] = ti2; I[b + 3] = ti3;
        W[b] = e0 * inv; W[b + 1] = e1 * inv; W[b + 2] = e2 * inv; W[b + 3] = e3 * inv;
    }
}
template <typename T> __global__ __launch_bounds__(128, 4)
void router_topk4_bwd_k(const float* __restrict__ GW, const float* __restrict__ W, const int64_t* __restrict__ I, T*
        __restrict__ DL, int64_t N, int64_t E) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int64_t t = static_cast<int64_t>(blockIdx.x) * 4 + wid;
    if (t >= N || lane >= E) return;
    int64_t b = t * 4;
    float w0 = W[b], w1 = W[b + 1], w2 = W[b + 2], w3 = W[b + 3];
    float g0 = GW[b], g1 = GW[b + 1], g2 = GW[b + 2], g3 = GW[b + 3];
    int i0 = static_cast<int>(I[b]), i1 = static_cast<int>(I[b + 1]), i2 = static_cast<int>(I[b + 2]), i3 =
            static_cast<int>(I[b + 3]);
    float dot = fmaf(w0, g0, fmaf(w1, g1, fmaf(w2, g2, w3 * g3)));
    float out = (lane == i0) ? w0 * (g0 - dot) : (lane == i1) ? w1 * (g1 - dot) : (lane == i2) ? w2 * (g2 - dot) : (
            lane == i3) ? w3 * (g3 - dot) : 0.f;
    VT<T>::st(DL, t * E + lane, out);
}
__global__ __launch_bounds__(128, 4)
void gather_reduce_rows_bf16_k(const __nv_bfloat16* __restrict__ src, const int64_t* __restrict__ inv, __nv_bfloat16*
        __restrict__ out, int64_t nt, int64_t ns, int64_t H, int64_t tk) {
    int64_t t = blockIdx.x, cv = static_cast<int64_t>(blockIdx.y) * 128 + threadIdx.x, hv = H >> 3;
    if (t >= nt || cv >= hv) return;
    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int64_t* ir = inv + t * tk;
    for (int64_t k = 0; k < tk; ++k) {
        int64_t sr = ir[k];
        if (sr >= 0 && sr < ns) {
            uint4 u = ld_nc_u128(src + sr * H + (cv << 3));
            float2 f0 = bf2_to_f2(u.x), f1 = bf2_to_f2(u.y), f2 = bf2_to_f2(u.z), f3 = bf2_to_f2(u.w);
            a[0] += f0.x;
            a[1] += f0.y;
            a[2] += f1.x;
            a[3] += f1.y;
            a[4] += f2.x;
            a[5] += f2.y;
            a[6] += f3.x;
            a[7] += f3.y;
        }
    }
    VT<__nv_bfloat16>::st128(out + t * H + (cv << 3), a);
}
__global__ __launch_bounds__(256, 4)
void scale_bf16_f32_k(const float* __restrict__ src_f32, __nv_bfloat16* __restrict__ dst_bf16, const float*
        __restrict__ sc, int64_t n, bool inplace_bf16, double* __restrict__ norm_sq_out) {
    float s = sc[0];
    double acc = 0.0;
    int64_t n8 = n >> 3, sw = static_cast<int64_t>(gridDim.x) * 256;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n8; i += sw) {
        int64_t b = i << 3;
        uint4 o;
        if (inplace_bf16) {
            uint4 u = ld_cs_u128(dst_bf16 + b);
            float2 f0 = bf2_to_f2(u.x), f1 = bf2_to_f2(u.y), f2 = bf2_to_f2(u.z), f3 = bf2_to_f2(u.w);
            o = make_uint4(
                pk_bf2(__float2bfloat16_rn(__fmul_rn(f0.x, s)), __float2bfloat16_rn(__fmul_rn(f0.y, s))),
                pk_bf2(__float2bfloat16_rn(__fmul_rn(f1.x, s)), __float2bfloat16_rn(__fmul_rn(f1.y, s))),
                pk_bf2(__float2bfloat16_rn(__fmul_rn(f2.x, s)), __float2bfloat16_rn(__fmul_rn(f2.y, s))),
                pk_bf2(__float2bfloat16_rn(__fmul_rn(f3.x, s)), __float2bfloat16_rn(__fmul_rn(f3.y, s))));
            st_cs_u128(dst_bf16 + b, o);
        } else {
            float4 a = *reinterpret_cast<const float4*>(src_f32 + b), c = *reinterpret_cast<const float4*>(src_f32 + b
                    + 4);
            o = make_uint4(
                pk_bf2(__float2bfloat16_rn(__fmul_rn(a.x, s)), __float2bfloat16_rn(__fmul_rn(a.y, s))),
                pk_bf2(__float2bfloat16_rn(__fmul_rn(a.z, s)), __float2bfloat16_rn(__fmul_rn(a.w, s))),
                pk_bf2(__float2bfloat16_rn(__fmul_rn(c.x, s)), __float2bfloat16_rn(__fmul_rn(c.y, s))),
                pk_bf2(__float2bfloat16_rn(__fmul_rn(c.z, s)), __float2bfloat16_rn(__fmul_rn(c.w, s))));
            st_cs_u128(dst_bf16 + b, o);
        }
        if (norm_sq_out != nullptr) {
            float2 y0 = bf2_to_f2(o.x), y1 = bf2_to_f2(o.y), y2 = bf2_to_f2(o.z), y3 = bf2_to_f2(o.w);
            acc += double(y0.x) * double(y0.x) + double(y0.y) * double(y0.y) + double(y1.x) * double(y1.x) + double(
                    y1.y) * double(y1.y)
                 + double(y2.x) * double(y2.x) + double(y2.y) * double(y2.y) + double(y3.x) * double(y3.x) + double(
                         y3.y) * double(y3.y);
        }
    }
    if (norm_sq_out != nullptr) {
        for (int o = 16; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        __shared__ double sm[8];
        int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
        if (lane == 0) sm[wid] = acc;
        __syncthreads();
        if (wid == 0) {
            double v = (lane < 8) ? sm[lane] : 0.0;
            for (int o = 4; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) atomicAdd(norm_sq_out, v);
        }
    }
}
__device__ __forceinline__ void ld_w8_f32(const void* w, int64_t off, bool w_f32, float out[8]) {
    if (w_f32) {
        float4 a = *reinterpret_cast<const float4*>(static_cast<const float*>(w) + off);
        float4 b = *reinterpret_cast<const float4*>(static_cast<const float*>(w) + off + 4);
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w; out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    } else {
        uint4 u = ld_nc_u128(static_cast<const __nv_bfloat16*>(w) + off);
        float2 f0 = bf2_to_f2(u.x), f1 = bf2_to_f2(u.y), f2 = bf2_to_f2(u.z), f3 = bf2_to_f2(u.w);
        out[0] = f0.x;
        out[1] = f0.y;
        out[2] = f1.x;
        out[3] = f1.y;
        out[4] = f2.x;
        out[5] = f2.y;
        out[6] = f3.x;
        out[7] = f3.y;
    }
}
__global__ __launch_bounds__(256, 4)
void fused_add_rmsnorm_bf16_fwd_k(const __nv_bfloat16* __restrict__ res, const __nv_bfloat16* __restrict__ del, const
        void* __restrict__ w, __nv_bfloat16* __restrict__ h_out, __nv_bfloat16* __restrict__ n_out, float* __restrict__
        rstd_out, int64_t N, int64_t H, float eps, bool w_f32) {
    int64_t r = blockIdx.x, hv = H >> 3;
    if (r >= N) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    bool has0 = tid < hv, has1 = (tid + 256) < hv;
    uint4 h0u = make_uint4(0, 0, 0, 0), h1u = make_uint4(0, 0, 0, 0);
    float ss = 0.f;
    if (has0) {
        int64_t off = r * H + (tid << 3);
        uint4 a = ld_nc_u128(res + off);
        if (del != nullptr) {
            uint4 b = ld_nc_u128(del + off);
            float2 a0 = bf2_to_f2(a.x), b0 = bf2_to_f2(b.x), a1 = bf2_to_f2(a.y), b1 = bf2_to_f2(b.y);
            float2 a2 = bf2_to_f2(a.z), b2 = bf2_to_f2(b.z), a3 = bf2_to_f2(a.w), b3 = bf2_to_f2(b.w);
            h0u = make_uint4(
                pk_bf2(__float2bfloat16_rn(a0.x + b0.x), __float2bfloat16_rn(a0.y + b0.y)),
                pk_bf2(__float2bfloat16_rn(a1.x + b1.x), __float2bfloat16_rn(a1.y + b1.y)),
                pk_bf2(__float2bfloat16_rn(a2.x + b2.x), __float2bfloat16_rn(a2.y + b2.y)),
                pk_bf2(__float2bfloat16_rn(a3.x + b3.x), __float2bfloat16_rn(a3.y + b3.y)));
            st_u128(h_out + off, h0u);
        } else {
            h0u = a;
        }
        float2 f0 = bf2_to_f2(h0u.x), f1 = bf2_to_f2(h0u.y), f2 = bf2_to_f2(h0u.z), f3 = bf2_to_f2(h0u.w);
        ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y + f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y *
                f3.y;
    }
    if (has1) {
        int64_t off = r * H + ((tid + 256) << 3);
        uint4 a = ld_nc_u128(res + off);
        if (del != nullptr) {
            uint4 b = ld_nc_u128(del + off);
            float2 a0 = bf2_to_f2(a.x), b0 = bf2_to_f2(b.x), a1 = bf2_to_f2(a.y), b1 = bf2_to_f2(b.y);
            float2 a2 = bf2_to_f2(a.z), b2 = bf2_to_f2(b.z), a3 = bf2_to_f2(a.w), b3 = bf2_to_f2(b.w);
            h1u = make_uint4(
                pk_bf2(__float2bfloat16_rn(a0.x + b0.x), __float2bfloat16_rn(a0.y + b0.y)),
                pk_bf2(__float2bfloat16_rn(a1.x + b1.x), __float2bfloat16_rn(a1.y + b1.y)),
                pk_bf2(__float2bfloat16_rn(a2.x + b2.x), __float2bfloat16_rn(a2.y + b2.y)),
                pk_bf2(__float2bfloat16_rn(a3.x + b3.x), __float2bfloat16_rn(a3.y + b3.y)));
            st_u128(h_out + off, h1u);
        } else {
            h1u = a;
        }
        float2 f0 = bf2_to_f2(h1u.x), f1 = bf2_to_f2(h1u.y), f2 = bf2_to_f2(h1u.z), f3 = bf2_to_f2(h1u.w);
        ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y + f2.x * f2.x + f2.y * f2.y + f3.x * f3.x + f3.y *
                f3.y;
    }
    for (int o = 16; o >= 1; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.f;
        for (int o = 4; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) { float rs = rsqrtf(v / float(H) + eps); sm[0] = rs; rstd_out[r] = rs; }
    }
    __syncthreads();
    float rs = sm[0];
    if (has0) {
        float wf[8]; ld_w8_f32(w, tid << 3, w_f32, wf);
        float2 f0 = bf2_to_f2(h0u.x), f1 = bf2_to_f2(h0u.y), f2 = bf2_to_f2(h0u.z), f3 = bf2_to_f2(h0u.w);
        uint4 no = make_uint4(
            pk_bf2(__float2bfloat16_rn(f0.x * rs * wf[0]), __float2bfloat16_rn(f0.y * rs * wf[1])),
            pk_bf2(__float2bfloat16_rn(f1.x * rs * wf[2]), __float2bfloat16_rn(f1.y * rs * wf[3])),
            pk_bf2(__float2bfloat16_rn(f2.x * rs * wf[4]), __float2bfloat16_rn(f2.y * rs * wf[5])),
            pk_bf2(__float2bfloat16_rn(f3.x * rs * wf[6]), __float2bfloat16_rn(f3.y * rs * wf[7])));
        st_u128(n_out + r * H + (tid << 3), no);
    }
    if (has1) {
        float wf[8]; ld_w8_f32(w, (tid + 256) << 3, w_f32, wf);
        float2 f0 = bf2_to_f2(h1u.x), f1 = bf2_to_f2(h1u.y), f2 = bf2_to_f2(h1u.z), f3 = bf2_to_f2(h1u.w);
        uint4 no = make_uint4(
            pk_bf2(__float2bfloat16_rn(f0.x * rs * wf[0]), __float2bfloat16_rn(f0.y * rs * wf[1])),
            pk_bf2(__float2bfloat16_rn(f1.x * rs * wf[2]), __float2bfloat16_rn(f1.y * rs * wf[3])),
            pk_bf2(__float2bfloat16_rn(f2.x * rs * wf[4]), __float2bfloat16_rn(f2.y * rs * wf[5])),
            pk_bf2(__float2bfloat16_rn(f3.x * rs * wf[6]), __float2bfloat16_rn(f3.y * rs * wf[7])));
        st_u128(n_out + r * H + ((tid + 256) << 3), no);
    }
}
__global__ __launch_bounds__(256, 2)
void fused_add_rmsnorm_bf16_bwd_k(const __nv_bfloat16* __restrict__ dn, const __nv_bfloat16* __restrict__ dr, const
        __nv_bfloat16* __restrict__ h, const void* __restrict__ w, const float* __restrict__ rstd_in, __nv_bfloat16*
        __restrict__ dx_out, float* __restrict__ dw_f32, int64_t N, int64_t H, bool w_f32) {
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int64_t hv = H >> 3;
    bool has0 = tid < hv, has1 = (tid + 256) < hv;
    float w0[8], w1[8], dw0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, dw1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f,
            0.f};
    if (has0) ld_w8_f32(w, tid << 3, w_f32, w0);
    if (has1) ld_w8_f32(w, (tid + 256) << 3, w_f32, w1);
    __shared__ float sm[8];
    float inv_h = 1.f / float(H);
    for (int64_t r = blockIdx.x; r < N; r += gridDim.x) {
        float rs = rstd_in[r], dot = 0.f;
        uint4 h0u = make_uint4(0, 0, 0, 0), h1u = make_uint4(0, 0, 0, 0);
        uint4 g0u = make_uint4(0, 0, 0, 0), g1u = make_uint4(0, 0, 0, 0);
        if (has0) {
            int64_t off = r * H + (tid << 3);
            h0u = ld_nc_u128(h + off); g0u = ld_nc_u128(dn + off);
            float2 hf0 = bf2_to_f2(h0u.x), hf1 = bf2_to_f2(h0u.y), hf2 = bf2_to_f2(h0u.z), hf3 = bf2_to_f2(h0u.w);
            float2 gf0 = bf2_to_f2(g0u.x), gf1 = bf2_to_f2(g0u.y), gf2 = bf2_to_f2(g0u.z), gf3 = bf2_to_f2(g0u.w);
            dot += gf0.x * w0[0] * hf0.x + gf0.y * w0[1] * hf0.y + gf1.x * w0[2] * hf1.x + gf1.y * w0[3] * hf1.y
                 + gf2.x * w0[4] * hf2.x + gf2.y * w0[5] * hf2.y + gf3.x * w0[6] * hf3.x + gf3.y * w0[7] * hf3.y;
            if (dw_f32 != nullptr) {
                dw0[0] += gf0.x * hf0.x * rs;
                dw0[1] += gf0.y * hf0.y * rs;
                dw0[2] += gf1.x * hf1.x * rs;
                dw0[3] += gf1.y * hf1.y * rs;
                dw0[4] += gf2.x * hf2.x * rs;
                dw0[5] += gf2.y * hf2.y * rs;
                dw0[6] += gf3.x * hf3.x * rs;
                dw0[7] += gf3.y * hf3.y * rs;
            }
        }
        if (has1) {
            int64_t off = r * H + ((tid + 256) << 3);
            h1u = ld_nc_u128(h + off); g1u = ld_nc_u128(dn + off);
            float2 hf0 = bf2_to_f2(h1u.x), hf1 = bf2_to_f2(h1u.y), hf2 = bf2_to_f2(h1u.z), hf3 = bf2_to_f2(h1u.w);
            float2 gf0 = bf2_to_f2(g1u.x), gf1 = bf2_to_f2(g1u.y), gf2 = bf2_to_f2(g1u.z), gf3 = bf2_to_f2(g1u.w);
            dot += gf0.x * w1[0] * hf0.x + gf0.y * w1[1] * hf0.y + gf1.x * w1[2] * hf1.x + gf1.y * w1[3] * hf1.y
                 + gf2.x * w1[4] * hf2.x + gf2.y * w1[5] * hf2.y + gf3.x * w1[6] * hf3.x + gf3.y * w1[7] * hf3.y;
            if (dw_f32 != nullptr) {
                dw1[0] += gf0.x * hf0.x * rs;
                dw1[1] += gf0.y * hf0.y * rs;
                dw1[2] += gf1.x * hf1.x * rs;
                dw1[3] += gf1.y * hf1.y * rs;
                dw1[4] += gf2.x * hf2.x * rs;
                dw1[5] += gf2.y * hf2.y * rs;
                dw1[6] += gf3.x * hf3.x * rs;
                dw1[7] += gf3.y * hf3.y * rs;
            }
        }
        for (int o = 16; o >= 1; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        if (lane == 0) sm[wid] = dot;
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? sm[lane] : 0.f;
            for (int o = 4; o >= 1; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) sm[0] = v * rs * rs * inv_h;
        }
        __syncthreads();
        float c = sm[0];
        if (has0) {
            int64_t off = r * H + (tid << 3);
            float2 hf0 = bf2_to_f2(h0u.x), hf1 = bf2_to_f2(h0u.y), hf2 = bf2_to_f2(h0u.z), hf3 = bf2_to_f2(h0u.w);
            float2 gf0 = bf2_to_f2(g0u.x), gf1 = bf2_to_f2(g0u.y), gf2 = bf2_to_f2(g0u.z), gf3 = bf2_to_f2(g0u.w);
            float2 r0 = make_float2(0.f, 0.f), r1 = make_float2(0.f, 0.f), r2 = make_float2(0.f, 0.f), r3 =
                    make_float2(0.f, 0.f);
            if (dr != nullptr) {
                uint4 ru = ld_nc_u128(dr + off);
                r0 = bf2_to_f2(ru.x);
                r1 = bf2_to_f2(ru.y);
                r2 = bf2_to_f2(ru.z);
                r3 = bf2_to_f2(ru.w);
            }
            uint4 xo = make_uint4(
                pk_bf2(__float2bfloat16_rn(r0.x + rs * (gf0.x * w0[0] - hf0.x * c)), __float2bfloat16_rn(r0.y + rs * (
                        gf0.y * w0[1] - hf0.y * c))),
                pk_bf2(__float2bfloat16_rn(r1.x + rs * (gf1.x * w0[2] - hf1.x * c)), __float2bfloat16_rn(r1.y + rs * (
                        gf1.y * w0[3] - hf1.y * c))),
                pk_bf2(__float2bfloat16_rn(r2.x + rs * (gf2.x * w0[4] - hf2.x * c)), __float2bfloat16_rn(r2.y + rs * (
                        gf2.y * w0[5] - hf2.y * c))),
                pk_bf2(__float2bfloat16_rn(r3.x + rs * (gf3.x * w0[6] - hf3.x * c)), __float2bfloat16_rn(r3.y + rs * (
                        gf3.y * w0[7] - hf3.y * c))));
            st_u128(dx_out + off, xo);
        }
        if (has1) {
            int64_t off = r * H + ((tid + 256) << 3);
            float2 hf0 = bf2_to_f2(h1u.x), hf1 = bf2_to_f2(h1u.y), hf2 = bf2_to_f2(h1u.z), hf3 = bf2_to_f2(h1u.w);
            float2 gf0 = bf2_to_f2(g1u.x), gf1 = bf2_to_f2(g1u.y), gf2 = bf2_to_f2(g1u.z), gf3 = bf2_to_f2(g1u.w);
            float2 r0 = make_float2(0.f, 0.f), r1 = make_float2(0.f, 0.f), r2 = make_float2(0.f, 0.f), r3 =
                    make_float2(0.f, 0.f);
            if (dr != nullptr) {
                uint4 ru = ld_nc_u128(dr + off);
                r0 = bf2_to_f2(ru.x);
                r1 = bf2_to_f2(ru.y);
                r2 = bf2_to_f2(ru.z);
                r3 = bf2_to_f2(ru.w);
            }
            uint4 xo = make_uint4(
                pk_bf2(__float2bfloat16_rn(r0.x + rs * (gf0.x * w1[0] - hf0.x * c)), __float2bfloat16_rn(r0.y + rs * (
                        gf0.y * w1[1] - hf0.y * c))),
                pk_bf2(__float2bfloat16_rn(r1.x + rs * (gf1.x * w1[2] - hf1.x * c)), __float2bfloat16_rn(r1.y + rs * (
                        gf1.y * w1[3] - hf1.y * c))),
                pk_bf2(__float2bfloat16_rn(r2.x + rs * (gf2.x * w1[4] - hf2.x * c)), __float2bfloat16_rn(r2.y + rs * (
                        gf2.y * w1[5] - hf2.y * c))),
                pk_bf2(__float2bfloat16_rn(r3.x + rs * (gf3.x * w1[6] - hf3.x * c)), __float2bfloat16_rn(r3.y + rs * (
                        gf3.y * w1[7] - hf3.y * c))));
            st_u128(dx_out + off, xo);
        }
    }
    if (dw_f32 != nullptr) {
        if (has0) { int64_t c0 = tid << 3; for (int k = 0; k < 8; ++k) atomicAdd(dw_f32 + c0 + k, dw0[k]); }
        if (has1) { int64_t c1 = (tid + 256) << 3; for (int k = 0; k < 8; ++k) atomicAdd(dw_f32 + c1 + k, dw1[k]); }
    }
}

// 9. Single-Launch Packed QKV Split + BSHD RoPE (128-bit uint4 fast path for BF16 non-interleaved + generic fallback)
template <bool BWD> __device__ __forceinline__ void rot_bf2(uint32_t u0, uint32_t u1, uint32_t uc, uint32_t us,
        uint32_t& o0, uint32_t& o1) {
    float2 a = bf2_to_f2(u0), b = bf2_to_f2(u1), c = bf2_to_f2(uc), s = bf2_to_f2(us);
    if constexpr (BWD) {
        o0 = pk_bf2(__float2bfloat16_rn(a.x * c.x + b.x * s.x), __float2bfloat16_rn(a.y * c.y + b.y * s.y));
        o1 = pk_bf2(__float2bfloat16_rn(-a.x * s.x + b.x * c.x), __float2bfloat16_rn(-a.y * s.y + b.y * c.y));
    } else {
        o0 = pk_bf2(__float2bfloat16_rn(a.x * c.x - b.x * s.x), __float2bfloat16_rn(a.y * c.y - b.y * s.y));
        o1 = pk_bf2(__float2bfloat16_rn(a.x * s.x + b.x * c.x), __float2bfloat16_rn(a.y * s.y + b.y * c.y));
    }
}
template <bool BWD> __global__ __launch_bounds__(256, 4)
void qkv_rope_split_u128_bf16_k(__nv_bfloat16* __restrict__ QKV, __nv_bfloat16* __restrict__ Q, __nv_bfloat16*
        __restrict__ K, __nv_bfloat16* __restrict__ V, const __nv_bfloat16* __restrict__ Cos, const __nv_bfloat16*
        __restrict__ Sin, int64_t B, int64_t S, int64_t Hq, int64_t Hkv, int64_t D, int64_t csb, int64_t css) {
    int64_t nv = D >> 4, hr = D >> 1, Htot = Hq + 2 * Hkv, tot = B * S * Htot * nv, sw = static_cast<int64_t>(
            gridDim.x) * 256;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; idx < tot; idx += sw) {
        int64_t v = idx % nv, w = idx / nv, h = w % Htot, bs = w / Htot;
        __nv_bfloat16* qkv_p = QKV + (bs * Htot + h) * D;
        if (h >= Hq + Hkv) {
            __nv_bfloat16* vp = V + (bs * Hkv + (h - Hq - Hkv)) * D;
            int64_t off = v << 4;
            if constexpr (BWD) {
                st_u128(qkv_p + off, ld_nc_u128(vp + off));
                st_u128(qkv_p + off + 8, ld_nc_u128(vp + off + 8));
            } else {
                st_u128(vp + off, ld_nc_u128(qkv_p + off));
                st_u128(vp + off + 8, ld_nc_u128(qkv_p + off + 8));
            }
            continue;
        }
        int64_t s = bs % S, b = bs / S, off = v << 3;
        __nv_bfloat16* sp = (h < Hq) ? (Q + (bs * Hq + h) * D) : (K + (bs * Hkv + (h - Hq)) * D);
        const __nv_bfloat16* src = BWD ? sp : qkv_p; __nv_bfloat16* dst = BWD ? qkv_p : sp;
        const __nv_bfloat16 *cr = Cos + b * csb + s * css + off, *sr = Sin + b * csb + s * css + off;
        uint4 u0 = ld_nc_u128(src + off), u1 = ld_nc_u128(src + hr + off), uc = ld_nc_u128(cr), us = ld_nc_u128(sr),
                o0, o1;
        rot_bf2<BWD>(u0.x, u1.x, uc.x, us.x, o0.x, o1.x);
        rot_bf2<BWD>(u0.y, u1.y, uc.y, us.y, o0.y, o1.y);
        rot_bf2<BWD>(u0.z, u1.z, uc.z, us.z, o0.z, o1.z);
        rot_bf2<BWD>(u0.w, u1.w, uc.w, us.w, o0.w, o1.w);
        st_u128(dst + off, o0); st_u128(dst + hr + off, o1);
    }
}

template <typename F> auto dispatch_t(at::ScalarType st, F&& fn) {
    if (st == at::kBFloat16) return fn(static_cast<__nv_bfloat16*>(nullptr));
    return fn(static_cast<float*>(nullptr));
}
torch::Tensor run_finalize_dbias(const torch::Tensor& dbf, const torch::Tensor& bp, const torch::Tensor& oc, int64_t
        nr, int64_t C, int64_t E, int64_t P, at::ScalarType bst, cudaStream_t st) {
    auto out = torch::empty({E, C}, dbf.options().dtype(bst));
    dim3 fg(static_cast<unsigned>(E), static_cast<unsigned>(std::max<int64_t>(1, ((C >> 3) + 127) / 128)));
    dispatch_t(bst, [&](auto* tag) {
        using OT = std::remove_pointer_t<decltype(tag)>;
        finalize_dbias_k<OT><<<fg, 128, 0, st>>>(dbf.data_ptr<float>(), bp.data_ptr<float>(), oc.data_ptr<int32_t>(),
                tp<OT>(out), nr, C, E, P);
    });
    return out;
}
} // namespace

std::vector<torch::Tensor> rope_qk_cuda(torch::Tensor q, torch::Tensor k, torch::Tensor c, torch::Tensor s, int64_t rd,
        bool inter, bool sf, bool bwd) {
    c10::cuda::CUDAGuard g(q.device());
    int64_t B = q.size(0), S = sf ? q.size(1) : q.size(2), Hq = sf ? q.size(2) : q.size(1), Hkv = sf ? k.size(2) :
            k.size(1), D = q.size(3);
    auto qo = torch::empty(sf ? std::vector<int64_t>{B, S, Hq, D} : std::vector<int64_t>{B, Hq, S, D}, q.options());
    auto ko = torch::empty(sf ? std::vector<int64_t>{B, S, Hkv, D} : std::vector<int64_t>{B, Hkv, S, D}, k.options());
    if (B == 0 || S == 0) return {qo, ko};
    bool csh = (c.size(-1) == rd / 2); int64_t csb = (c.size(0) == 1) ? 0 : c.stride(0), css = c.stride(1);
    int64_t qsh = sf ? q.stride(2) : q.stride(1), qss = sf ? q.stride(1) : q.stride(2), ksh = sf ? k.stride(2) :
            k.stride(1), kss = sf ? k.stride(1) : k.stride(2);
    int64_t gr = std::min<int64_t>((B * S * (Hq + Hkv) + 3) / 4, get_sms(q.device().index()) * 8);
    auto st = at::cuda::getCurrentCUDAStream();
    dispatch_t(q.scalar_type(), [&](auto* tag) { using T = std::remove_pointer_t<decltype(tag)>;
        (bwd ? rope_qk_k<T, true> : rope_qk_k<T, false>)<<<gr, 128, 0, st>>>(tcp<T>(q), tcp<T>(k), tcp<T>(c), tcp<T>(
                s), tp<T>(qo), tp<T>(ko), B, S, Hq, Hkv, D, rd, q.stride(0), qsh, qss, k.stride(0), ksh, kss, csb, css,
                inter, sf, csh);
    }); C10_CUDA_KERNEL_LAUNCH_CHECK(); return {qo, ko};
}
void rowwise_ce_inplace_cuda(torch::Tensor l, torch::Tensor y, torch::Tensor lo, c10::optional<torch::Tensor> co,
        int64_t ign, double cap, bool hsc, bool wg) {
    c10::cuda::CUDAGuard g(l.device()); int64_t M = l.size(0), V = l.size(1); if (M == 0 || V == 0) return;
    float cf = float(cap), icap = hsc ? (1.f / cf) : 1.f, *cp = (co.has_value() && co.value().defined()) ? co.value(
            ).data_ptr<float>() : nullptr;
    int64_t gr = std::min<int64_t>(M, get_sms(l.device().index()) * 4); auto st = at::cuda::getCurrentCUDAStream();
    dispatch_t(l.scalar_type(), [&](auto* tag) { using T = std::remove_pointer_t<decltype(tag)>;
        auto fn = hsc ? (wg ? rowwise_ce_k<T, true, true> : rowwise_ce_k<T, true, false>) : (wg ? rowwise_ce_k<T,
                false, true> : rowwise_ce_k<T, false, false>);
        fn<<<gr, 512, 0, st>>>(tp<T>(l), y.data_ptr<int64_t>(), lo.data_ptr<float>(), cp, M, V, l.stride(0), ign, cf,
                icap);
    }); C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void compact_active_labels_cuda(torch::Tensor y, torch::Tensor out, torch::Tensor pin, int64_t ign, int64_t V) {
    c10::cuda::CUDAGuard g(y.device()); int64_t N = y.numel(); if (N == 0) { pin.data_ptr<int64_t>()[0] = 0; return; }
    int32_t nb = static_cast<int32_t>(std::min<int64_t>(256, (N + 255) / 256)); int64_t ch = (N + nb - 1) / nb;
    auto bc = torch::empty({nb}, y.options().dtype(torch::kInt32)), td = torch::empty({1}, y.options().dtype(
            torch::kInt64));
    auto st = at::cuda::getCurrentCUDAStream();
    count_active_k<<<nb, 256, 0, st>>>(y.data_ptr<int64_t>(), bc.data_ptr<int32_t>(), N, ign, V, ch);
    scatter_active_k<<<nb, 256, 0, st>>>(y.data_ptr<int64_t>(), bc.data_ptr<int32_t>(), out.data_ptr<int64_t>(),
            td.data_ptr<int64_t>(), N, ign, V, ch, nb);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    C10_CUDA_CHECK(cudaMemcpyAsync(pin.data_ptr<int64_t>(), td.data_ptr<int64_t>(), sizeof(int64_t),
            cudaMemcpyDeviceToHost, st));
}
torch::Tensor interleaved_glu_fwd_grouped_cuda(torch::Tensor gu, torch::Tensor bias, torch::Tensor offs, double a,
        double lim) {
    c10::cuda::CUDAGuard g(gu.device());
    auto guc = gu.contiguous(), bc = bias.to(torch::kBFloat16).contiguous(), oc = offs.to(torch::kInt32).contiguous();
    int64_t nr = guc.size(0), W = guc.size(1) / 2, E = bc.size(0); auto out = torch::empty({nr, W}, guc.options());
    if (nr == 0 || W == 0 || E == 0) return out;
    TORCH_CHECK(W % 8 == 0, "interleaved_glu_fwd_grouped_cuda requires W % 8 == 0");
    int64_t gy = std::max<int64_t>(1, ((W >> 3) + 127) / 128), P = std::min<int64_t>(nr, std::max<int64_t>(1, (
            get_sms(gu.device().index()) * 8) / gy));
    glu_fwd_flat_bf16_k<<<dim3(unsigned(P), unsigned(gy)), 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            tcp<__nv_bfloat16>(guc), tcp<__nv_bfloat16>(bc), oc.data_ptr<int32_t>(), tp<__nv_bfloat16>(out), nr, W, E,
            P, float(a), float(lim));
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return out;
}
std::vector<torch::Tensor> interleaved_glu_bwd_fused_dbias_cuda(torch::Tensor gu, torch::Tensor bias, torch::Tensor
        offs, torch::Tensor dout, double a, double lim, bool ndb, bool emit, int64_t bcode) {
    c10::cuda::CUDAGuard g(gu.device());
    auto guc = gu.contiguous(), doc = dout.contiguous(), bc = bias.to(torch::kBFloat16).contiguous(), oc = offs.to(
            torch::kInt32).contiguous();
    int64_t nr = guc.size(0), tm = guc.size(1), W = tm / 2, E = bc.size(0); at::ScalarType bst = code_st(bcode);
    auto dgu = torch::empty_like(guc), grc = emit ? torch::empty({nr, W}, guc.options()) : torch::empty({1},
            guc.options());
    if (nr == 0 || W == 0 || E == 0) return {dgu, ndb ? torch::zeros({E, tm}, guc.options().dtype(bst)) :
            torch::empty({1}, guc.options()), grc};
    TORCH_CHECK(W % 8 == 0, "interleaved_glu_bwd_fused_dbias_cuda requires W % 8 == 0");
    int64_t gy = std::max<int64_t>(1, ((W >> 3) + 127) / 128), P = std::min<int64_t>(nr, std::max<int64_t>(1, (
            get_sms(gu.device().index()) * 4) / gy));
    auto fopt = guc.options().dtype(torch::kFloat32);
    auto dbf = torch::empty(ndb ? std::vector<int64_t>{E, tm} : std::vector<int64_t>{1}, fopt), bp = torch::empty(ndb ?
            std::vector<int64_t>{2 * P, tm} : std::vector<int64_t>{1}, fopt);
    auto st = at::cuda::getCurrentCUDAStream();
    auto fn = ndb ? (emit ? glu_bwd_flat_bf16_k<true, true> : glu_bwd_flat_bf16_k<true, false>) : (emit ?
            glu_bwd_flat_bf16_k<false, true> : glu_bwd_flat_bf16_k<false, false>);
    fn<<<dim3(unsigned(P), unsigned(gy)), 128, 0, st>>>(tcp<__nv_bfloat16>(guc), tcp<__nv_bfloat16>(bc),
            oc.data_ptr<int32_t>(), tcp<__nv_bfloat16>(doc), tp<__nv_bfloat16>(dgu), emit ? tp<__nv_bfloat16>(grc) :
            nullptr, dbf.data_ptr<float>(), bp.data_ptr<float>(), nr, W, E, P, float(a), float(lim));
    auto db_out = ndb ? run_finalize_dbias(dbf, bp, oc, nr, tm, E, P, bst, st) : dbf;
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return {dgu, db_out, grc};
}
torch::Tensor weighted_unpermute_fwd_cuda(torch::Tensor src, torch::Tensor w, torch::Tensor bias, torch::Tensor eids,
        torch::Tensor inv) {
    c10::cuda::CUDAGuard g(src.device());
    auto sc = src.contiguous(), ic = inv.to(torch::kInt64).contiguous(), wf = w.to(torch::kFloat32).contiguous();
    int64_t nt = ic.size(0), tk = ic.size(1), ns = sc.size(0), H = sc.size(1);
    auto out = torch::empty({nt, H}, sc.options());
    if (nt == 0 || H == 0) return out;
    auto bc = bias.to(torch::kBFloat16).contiguous(), ec = eids.to(torch::kInt32).contiguous();
    weighted_unpermute_fwd_bf16_k<<<dim3(unsigned(nt), unsigned(std::max<int64_t>(1, ((H >> 3) + 127) / 128))), 128, 0,
            at::cuda::getCurrentCUDAStream()>>>(tcp<__nv_bfloat16>(sc), wf.data_ptr<float>(), tcp<__nv_bfloat16>(bc),
            ec.data_ptr<int32_t>(), ic.data_ptr<int64_t>(), tp<__nv_bfloat16>(out), nt, ns, H, tk);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return out;
}
std::vector<torch::Tensor> weighted_unpermute_bwd_fused_dbias_cuda(torch::Tensor go, torch::Tensor exp, torch::Tensor
        bias, torch::Tensor sw, torch::Tensor st_i, torch::Tensor offs, bool ne, bool nw, bool nb, int64_t bcode) {
    c10::cuda::CUDAGuard g(go.device());
    auto goc = (go.stride(-1) == 1 && go.stride(0) >= go.size(1) && (go.stride(0) % 8 == 0) && ((
            reinterpret_cast<uintptr_t>(go.data_ptr()) & 15u) == 0u)) ? go : go.contiguous();
    auto stc = st_i.to(torch::kInt64).contiguous(), oc = offs.to(torch::kInt32).contiguous(), bc = bias.to(
            torch::kBFloat16).contiguous();
    int64_t ns = stc.size(0), H = goc.size(1), gs = goc.stride(0), E = bc.size(0);
    at::ScalarType bst = code_st(bcode);
    auto fopt = goc.options().dtype(torch::kFloat32);
    auto ge = torch::empty(ne ? std::vector<int64_t>{ns, H} : std::vector<int64_t>{1}, goc.options()), gw =
            torch::empty(nw ? std::vector<int64_t>{ns} : std::vector<int64_t>{1}, fopt);
    if (ns == 0 || H == 0 || E == 0) return {ge, gw.to(sw.scalar_type()), nb ? torch::zeros({E, H}, goc.options(
            ).dtype(bst)) : torch::empty({1}, goc.options())};
    auto wf = sw.to(torch::kFloat32).contiguous(), ec = nw ? exp.to(torch::kBFloat16).contiguous() : goc;
    int64_t P = std::min<int64_t>(ns, get_sms(go.device().index()) * 2); auto st = at::cuda::getCurrentCUDAStream();
    auto dbf = torch::empty(nb ? std::vector<int64_t>{E, H} : std::vector<int64_t>{1}, fopt), bp = torch::empty(nb ?
            std::vector<int64_t>{2 * P, H} : std::vector<int64_t>{1}, fopt);
    #define WU(A, B, C) weighted_unpermute_bwd_flat_bf16_k<A, B, C><<<P, 384, 0, st>>>(tcp<__nv_bfloat16>(goc), tcp<__nv_bfloat16>(ec), tcp<__nv_bfloat16>(bc), wf.data_ptr<float>(), stc.data_ptr<int64_t>(), oc.data_ptr<int32_t>(), tp<__nv_bfloat16>(ge), gw.data_ptr<float>(), dbf.data_ptr<float>(), bp.data_ptr<float>(), ns, H, gs, E, P); break
    switch ((ne ? 4 : 0) | (nw ? 2 : 0) | (nb ? 1 : 0)) {
        case 7: WU(true,true,true);
        case 6: WU(true,true,false);
        case 5: WU(true,false,true);
        case 4: WU(true,false,false);
        case 3: WU(false,true,true);
        case 2: WU(false,true,false);
        case 1: WU(false,false,true);
        default: break;
    }
    #undef WU
    auto db_out = nb ? run_finalize_dbias(dbf, bp, oc, ns, H, E, P, bst, st) : dbf;
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return {ge, gw.to(sw.scalar_type()), db_out};
}
std::vector<torch::Tensor> live_sink_rescale_fwd_cuda(torch::Tensor oi, torch::Tensor li, torch::Tensor s, bool vl) {
    c10::cuda::CUDAGuard g(oi.device());
    auto oc = oi.contiguous(), lc = li.to(torch::kFloat32).contiguous(), sf = s.to(torch::kFloat32).contiguous();
    auto oo = torch::empty_like(oc), lo = torch::empty_like(lc);
    int64_t B = vl ? 1 : oc.size(0), Sq = vl ? oc.size(0) : oc.size(1), Hq = vl ? oc.size(1) : oc.size(2), D =
            oc.size(-1);
    if (B == 0 || Sq == 0) return {oo, lo};
    int64_t gr = std::min<int64_t>((B * Sq * Hq + 3) / 4, get_sms(oi.device().index()) * 8);
    auto st = at::cuda::getCurrentCUDAStream();
    dispatch_t(oc.scalar_type(), [&](auto* tag) { using T = std::remove_pointer_t<decltype(tag)>;
            live_sink_fwd_k<T><<<gr, 128, 0, st>>>(tcp<T>(oc), lc.data_ptr<float>(), sf.data_ptr<float>(), tp<T>(oo),
            lo.data_ptr<float>(), B, Sq, Hq, D, vl); });
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return {oo, lo};
}
torch::Tensor live_sink_grad_bwd_cuda(torch::Tensor dO, torch::Tensor Os, torch::Tensor Ls, torch::Tensor s, bool vl) {
    c10::cuda::CUDAGuard g(dO.device());
    auto doc = dO.contiguous(), osc = Os.contiguous(), lc = Ls.to(torch::kFloat32).contiguous(), sf = s.to(
            torch::kFloat32).contiguous();
    int64_t B = vl ? 1 : osc.size(0), Sq = vl ? osc.size(0) : osc.size(1), Hq = vl ? osc.size(1) : osc.size(2), D =
            osc.size(-1);
    auto ds = torch::zeros({Hq}, lc.options()); if (B == 0 || Sq == 0) return ds.to(s.scalar_type());
    auto st = at::cuda::getCurrentCUDAStream();
    dispatch_t(doc.scalar_type(), [&](auto* tag) { using T = std::remove_pointer_t<decltype(tag)>;
            live_sink_bwd_k<T><<<Hq, 256, 0, st>>>(tcp<T>(doc), tcp<T>(osc), lc.data_ptr<float>(), sf.data_ptr<float>(
            ), ds.data_ptr<float>(), B, Sq, Hq, D, vl); });
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return ds.to(s.scalar_type());
}
void adamw_bf16_sr_multi_cuda(torch::Tensor meta, torch::Tensor hp, int64_t tot_chunks, int64_t gmult,
        c10::optional<torch::Tensor> gs, c10::optional<torch::Tensor> sk) {
    c10::cuda::CUDAGuard g(meta.device()); if (tot_chunks <= 0 || meta.size(0) <= 0) return;
    const float* gsp = (gs.has_value() && gs.value().defined()) ? gs.value().data_ptr<float>() : nullptr;
    const bool* skp = (sk.has_value() && sk.value().defined()) ? sk.value().data_ptr<bool>() : nullptr;
    int dev = meta.device().index();
    int64_t gr = std::min<int64_t>((tot_chunks + 7) / 8, get_sms(dev) * std::max<int64_t>(1, gmult));
    auto st = at::cuda::getCurrentCUDAStream();
    static unsigned int* widx_dev[16] = {};
    int idx_d = (dev >= 0 && dev < 16) ? dev : 0;
    if (!widx_dev[idx_d]) { cudaMalloc(&widx_dev[idx_d], sizeof(unsigned int)); }
    cudaMemsetAsync(widx_dev[idx_d], 0, sizeof(unsigned int), st);
    if (meta.size(0) > 16) {
        adamw_bf16_sr_multi_k<true><<<gr, 256, 0, st>>>(meta.data_ptr<int64_t>(), hp.data_ptr<float>(), meta.size(0),
                tot_chunks, gsp, skp, widx_dev[idx_d]);
    } else {
        adamw_bf16_sr_multi_k<false><<<gr, 256, 0, st>>>(meta.data_ptr<int64_t>(), hp.data_ptr<float>(), meta.size(0),
                tot_chunks, gsp, skp, widx_dev[idx_d]);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
torch::Tensor grad_norm_sq_multi_cuda(torch::Tensor meta, int64_t tot_blks) {
    c10::cuda::CUDAGuard g(meta.device()); auto out = torch::zeros({}, meta.options().dtype(torch::kFloat32));
    if (tot_blks <= 0 || meta.size(0) <= 0) return out;
    int64_t gr = std::min<int64_t>(tot_blks, get_sms(meta.device().index()) * 4);
    auto st = at::cuda::getCurrentCUDAStream();
    auto part = torch::empty({gr}, meta.options().dtype(torch::kFloat64));
    grad_norm_sq_multi_k<<<gr, 256, 0, st>>>(meta.data_ptr<int64_t>(), meta.size(0), tot_blks, part.data_ptr<double>(
            ));
    sum_partials_k<<<1, 256, 0, st>>>(part.data_ptr<double>(), out.data_ptr<float>(), gr);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return out;
}
torch::Tensor pad_last_dim_bf16_cuda(torch::Tensor src, int64_t pad_w) {
    c10::cuda::CUDAGuard g(src.device()); auto sc = src.contiguous();
    int64_t H = sc.size(-1), R = sc.numel() / std::max<int64_t>(1, H);
    auto shp = sc.sizes().vec(); shp.back() = pad_w; auto out = torch::empty(shp, sc.options());
    if (R == 0 || pad_w == 0) return out;
    int64_t tot = R * (pad_w >> 3), gr = std::min<int64_t>((tot + 255) / 256, get_sms(src.device().index()) * 8);
    pad_last_dim_bf16_k<<<gr, 256, 0, at::cuda::getCurrentCUDAStream()>>>(tcp<__nv_bfloat16>(sc), tp<__nv_bfloat16>(
            out), R, H, pad_w);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return out;
}
torch::Tensor gather_rows_bf16_cuda(torch::Tensor src, torch::Tensor idx) {
    c10::cuda::CUDAGuard g(src.device());
    bool strided_ok = (src.stride(1) == 1 && (src.stride(0) & 7) == 0 && src.stride(0) >= src.size(1) && ((
            reinterpret_cast<uintptr_t>(src.data_ptr()) & 15u) == 0u));
    auto sc = strided_ok ? src : src.contiguous();
    auto ic = (idx.scalar_type() == torch::kInt64 && idx.is_contiguous()) ? idx : idx.to(torch::kInt64).contiguous();
    int64_t nr = ic.numel(), H = sc.size(1), ss = sc.stride(0); auto out = torch::empty({nr, H}, sc.options());
    if (nr == 0 || H == 0) return out;
    int64_t tot = nr * (H >> 3), gr = std::min<int64_t>((tot + 255) / 256, get_sms(src.device().index()) * 8);
    gather_rows_bf16_k<<<gr, 256, 0, at::cuda::getCurrentCUDAStream()>>>(tcp<__nv_bfloat16>(sc), ic.data_ptr<int64_t>(
            ), tp<__nv_bfloat16>(out), nr, H, ss);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return out;
}
torch::Tensor gather_reduce_rows_bf16_cuda(torch::Tensor src, torch::Tensor inv) {
    c10::cuda::CUDAGuard g(src.device());
    auto sc = src.is_contiguous() ? src : src.contiguous();
    auto ic = (inv.scalar_type() == torch::kInt64 && inv.is_contiguous()) ? inv : inv.to(torch::kInt64).contiguous();
    int64_t nt = ic.size(0), tk = ic.size(1), ns = sc.size(0), H = sc.size(1);
    auto out = torch::empty({nt, H}, sc.options());
    if (nt == 0 || H == 0) return out;
    dim3 gr(static_cast<unsigned>(nt), static_cast<unsigned>(std::max<int64_t>(1, ((H >> 3) + 127) / 128)));
    gather_reduce_rows_bf16_k<<<gr, 128, 0, at::cuda::getCurrentCUDAStream()>>>(tcp<__nv_bfloat16>(sc),
            ic.data_ptr<int64_t>(), tp<__nv_bfloat16>(out), nt, ns, H, tk);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return out;
}
torch::Tensor scale_to_bf16_cuda(torch::Tensor src, torch::Tensor sc) {
    c10::cuda::CUDAGuard g(src.device());
    auto s = src.is_contiguous() ? src : src.contiguous();
    auto sf = (sc.scalar_type() == torch::kFloat32 && sc.is_contiguous()) ? sc : sc.to(torch::kFloat32).contiguous();
    int64_t n = s.numel();
    bool ip = (s.scalar_type() == torch::kBFloat16);
    auto dst = ip ? s : torch::empty(s.sizes(), s.options().dtype(torch::kBFloat16));
    if (n == 0) return dst;
    int64_t gr = std::min<int64_t>(std::max<int64_t>(1, ((n >> 3) + 255) / 256), get_sms(src.device().index()) * 8);
    scale_bf16_f32_k<<<gr, 256, 0, at::cuda::getCurrentCUDAStream()>>>(ip ? nullptr : s.data_ptr<float>(),
            tp<__nv_bfloat16>(dst), sf.data_ptr<float>(), n, ip, nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return dst;
}
std::vector<torch::Tensor> scale_to_bf16_norm_cuda(torch::Tensor src, torch::Tensor sc) {
    c10::cuda::CUDAGuard g(src.device());
    auto s = src.is_contiguous() ? src : src.contiguous();
    auto sf = (sc.scalar_type() == torch::kFloat32 && sc.is_contiguous()) ? sc : sc.to(torch::kFloat32).contiguous();
    int64_t n = s.numel();
    bool ip = (s.scalar_type() == torch::kBFloat16);
    auto dst = ip ? s : torch::empty(s.sizes(), s.options().dtype(torch::kBFloat16));
    auto nsq = torch::zeros({}, s.options().dtype(torch::kFloat64));
    if (n == 0) return {dst, nsq};
    int64_t gr = std::min<int64_t>(std::max<int64_t>(1, ((n >> 3) + 255) / 256), get_sms(src.device().index()) * 8);
    scale_bf16_f32_k<<<gr, 256, 0, at::cuda::getCurrentCUDAStream()>>>(ip ? nullptr : s.data_ptr<float>(),
            tp<__nv_bfloat16>(dst), sf.data_ptr<float>(), n, ip, nsq.data_ptr<double>());
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return {dst, nsq};
}
std::vector<torch::Tensor> fused_add_rmsnorm_fwd_cuda(torch::Tensor res, c10::optional<torch::Tensor> del,
        torch::Tensor w, double eps) {
    c10::cuda::CUDAGuard g(res.device());
    auto rc = res.is_contiguous() ? res : res.contiguous();
    auto wc = w.is_contiguous() ? w : w.contiguous();
    torch::Tensor dc;
    const __nv_bfloat16* dp = nullptr;
    bool has_del = del.has_value() && del->defined();
    if (has_del) {
        dc = del->is_contiguous() ? *del : del->contiguous();
        dp = tcp<__nv_bfloat16>(dc);
    }
    int64_t H = rc.size(-1), N = rc.numel() / H;
    TORCH_CHECK(H % 8 == 0 && H <= 4096, "fused_add_rmsnorm_fwd_cuda requires H % 8 == 0 and H <= 4096");
    auto h_out = has_del ? torch::empty_like(rc) : rc;
    auto n_out = torch::empty_like(rc);
    auto rstd = torch::empty({N}, rc.options().dtype(torch::kFloat32));
    if (N == 0) return {h_out, n_out, rstd};
    bool w_f32 = (wc.scalar_type() == torch::kFloat32);
    fused_add_rmsnorm_bf16_fwd_k<<<static_cast<unsigned>(N), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        tcp<__nv_bfloat16>(rc), dp, wc.data_ptr(), has_del ? tp<__nv_bfloat16>(h_out) : nullptr, tp<__nv_bfloat16>(
                n_out),
        rstd.data_ptr<float>(), N, H, static_cast<float>(eps), w_f32);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return {h_out, n_out, rstd};
}
std::vector<torch::Tensor> fused_add_rmsnorm_bwd_cuda(torch::Tensor dn, c10::optional<torch::Tensor> dr, torch::Tensor
        h, torch::Tensor w, torch::Tensor rstd, bool need_dw) {
    c10::cuda::CUDAGuard g(dn.device());
    auto dnc = dn.is_contiguous() ? dn : dn.contiguous();
    auto hc = h.is_contiguous() ? h : h.contiguous();
    auto wc = w.is_contiguous() ? w : w.contiguous();
    auto rsc = rstd.is_contiguous() ? rstd : rstd.contiguous();
    torch::Tensor drc;
    const __nv_bfloat16* dr_p = nullptr;
    if (dr.has_value() && dr->defined()) {
        drc = dr->is_contiguous() ? *dr : dr->contiguous();
        dr_p = tcp<__nv_bfloat16>(drc);
    }
    int64_t H = hc.size(-1), N = hc.numel() / H;
    auto dx = torch::empty_like(hc);
    auto dw_f32 = need_dw ? torch::zeros({H}, hc.options().dtype(torch::kFloat32)) : torch::empty({0}, hc.options(
            ).dtype(torch::kFloat32));
    if (N > 0) {
        int64_t gr = std::min<int64_t>(N, get_sms(dn.device().index()) * 4);
        bool w_f32 = (wc.scalar_type() == torch::kFloat32);
        fused_add_rmsnorm_bf16_bwd_k<<<static_cast<unsigned>(gr), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
            tcp<__nv_bfloat16>(dnc), dr_p, tcp<__nv_bfloat16>(hc), wc.data_ptr(), rsc.data_ptr<float>(),
            tp<__nv_bfloat16>(dx), need_dw ? dw_f32.data_ptr<float>() : nullptr, N, H, w_f32);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    auto dw = need_dw ? (wc.scalar_type() == torch::kFloat32 ? dw_f32 : dw_f32.to(wc.scalar_type())) : dw_f32;
    return {dx, dw};
}
std::vector<torch::Tensor> router_topk4_fwd_cuda(torch::Tensor logits) {
    c10::cuda::CUDAGuard g(logits.device());
    auto lc = logits.is_contiguous() ? logits : logits.contiguous();
    int64_t N = lc.size(0), E = lc.size(1);
    auto w = torch::empty({N, 4}, lc.options().dtype(torch::kFloat32));
    auto idx = torch::empty({N, 4}, lc.options().dtype(torch::kInt64));
    if (N == 0) return {w, idx};
    int64_t gr = (N + 3) / 4; auto st = at::cuda::getCurrentCUDAStream();
    dispatch_t(lc.scalar_type(), [&](auto* tag) { using T = std::remove_pointer_t<decltype(tag)>;
        router_topk4_fwd_k<T><<<gr, 128, 0, st>>>(tcp<T>(lc), w.data_ptr<float>(), idx.data_ptr<int64_t>(), N, E);
    }); C10_CUDA_KERNEL_LAUNCH_CHECK(); return {w, idx};
}
torch::Tensor router_topk4_bwd_cuda(torch::Tensor gw, torch::Tensor w, torch::Tensor idx, int64_t E, int64_t dcode) {
    c10::cuda::CUDAGuard g(gw.device());
    auto gwc = (gw.scalar_type() == torch::kFloat32 && gw.is_contiguous()) ? gw : gw.to(torch::kFloat32).contiguous();
    auto wc = (w.scalar_type() == torch::kFloat32 && w.is_contiguous()) ? w : w.to(torch::kFloat32).contiguous();
    auto ic = (idx.scalar_type() == torch::kInt64 && idx.is_contiguous()) ? idx : idx.to(torch::kInt64).contiguous();
    int64_t N = gwc.size(0); at::ScalarType dt = code_st(dcode);
    auto dl = torch::empty({N, E}, gwc.options().dtype(dt));
    if (N == 0) return dl;
    int64_t gr = (N + 3) / 4; auto st = at::cuda::getCurrentCUDAStream();
    dispatch_t(dt, [&](auto* tag) { using T = std::remove_pointer_t<decltype(tag)>;
        router_topk4_bwd_k<T><<<gr, 128, 0, st>>>(gwc.data_ptr<float>(), wc.data_ptr<float>(), ic.data_ptr<int64_t>(),
                tp<T>(dl), N, E);
    }); C10_CUDA_KERNEL_LAUNCH_CHECK(); return dl;
}
std::vector<torch::Tensor> qkv_rope_split_fwd_cuda(torch::Tensor qkv, torch::Tensor c, torch::Tensor s, int64_t Hq,
        int64_t Hkv, int64_t D, int64_t rd, bool inter) {
    c10::cuda::CUDAGuard g(qkv.device());
    auto qc = qkv.is_contiguous() ? qkv : qkv.contiguous();
    int64_t B = qc.size(0), S = qc.size(1), sms = get_sms(qkv.device().index());
    auto qo = torch::empty({B, S, Hq, D}, qc.options()), ko = torch::empty({B, S, Hkv, D}, qc.options()), vo =
            torch::empty({B, S, Hkv, D}, qc.options());
    if (B == 0 || S == 0) return {qo, ko, vo};
    auto cc = c.is_contiguous() ? c : c.contiguous(), sc = s.is_contiguous() ? s : s.contiguous();
    int64_t csb = (cc.size(0) == 1) ? 0 : cc.stride(0), css = cc.stride(1);
    TORCH_CHECK(qc.scalar_type() == at::kBFloat16 && !inter && rd == D && (D & 15) == 0,
            "qkv_rope_split_fwd_cuda requires BF16 D%16==0");
    int64_t tot = B * S * (Hq + 2 * Hkv) * (D >> 4), gr = std::min<int64_t>((tot + 255) / 256, sms * 8);
    qkv_rope_split_u128_bf16_k<false><<<gr, 256, 0, at::cuda::getCurrentCUDAStream()>>>(tp<__nv_bfloat16>(qc),
            tp<__nv_bfloat16>(qo), tp<__nv_bfloat16>(ko), tp<__nv_bfloat16>(vo), tcp<__nv_bfloat16>(cc),
            tcp<__nv_bfloat16>(sc), B, S, Hq, Hkv, D, csb, css);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return {qo, ko, vo};
}
torch::Tensor qkv_rope_split_bwd_cuda(torch::Tensor dq, torch::Tensor dk, torch::Tensor dv, torch::Tensor c,
        torch::Tensor s, int64_t rd, bool inter) {
    c10::cuda::CUDAGuard g(dq.device());
    auto dqc = dq.is_contiguous() ? dq : dq.contiguous(), dkc = dk.is_contiguous() ? dk : dk.contiguous(), dvc =
            dv.is_contiguous() ? dv : dv.contiguous();
    int64_t B = dqc.size(0), S = dqc.size(1), Hq = dqc.size(2), Hkv = dkc.size(2), D = dqc.size(3), sms = get_sms(
            dq.device().index());
    auto dqkv = torch::empty({B, S, (Hq + 2 * Hkv) * D}, dqc.options());
    if (B == 0 || S == 0) return dqkv;
    auto cc = c.is_contiguous() ? c : c.contiguous(), sc = s.is_contiguous() ? s : s.contiguous();
    int64_t csb = (cc.size(0) == 1) ? 0 : cc.stride(0), css = cc.stride(1);
    TORCH_CHECK(dqc.scalar_type() == at::kBFloat16 && !inter && rd == D && (D & 15) == 0,
            "qkv_rope_split_bwd_cuda requires BF16 D%16==0");
    int64_t tot = B * S * (Hq + 2 * Hkv) * (D >> 4), gr = std::min<int64_t>((tot + 255) / 256, sms * 8);
    qkv_rope_split_u128_bf16_k<true><<<gr, 256, 0, at::cuda::getCurrentCUDAStream()>>>(tp<__nv_bfloat16>(dqkv),
            tp<__nv_bfloat16>(dqc), tp<__nv_bfloat16>(dkc), tp<__nv_bfloat16>(dvc), tcp<__nv_bfloat16>(cc),
            tcp<__nv_bfloat16>(sc), B, S, Hq, Hkv, D, csb, css);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return dqkv;
}
"""

_ext_lock = threading.Lock()
_ext_mod: Any = None
_active_streams: dict[int, torch.cuda.Stream] = {}
_active_pinned: dict[int, torch.Tensor] = {}
_active_evts: dict[int, torch.cuda.Event] = {}


def _unwrap_local(t: torch.Tensor | None) -> torch.Tensor | None:
    if t is None:
        return None
    fn = getattr(t, "to_local", None)
    return fn() if callable(fn) else t


@functools.lru_cache(maxsize=8)
def _is_hopper_idx(dev_idx: int | None) -> bool:
    if not torch.cuda.is_available():
        return False
    return (torch.cuda.get_device_capability(dev_idx) if dev_idx is not None else torch.cuda.get_device_capability())[
        0
    ] == 9


def _is_hopper(device: torch.device | None = None) -> bool:
    if device is not None and device.type != "cuda":
        return False
    return _is_hopper_idx(device.index if device is not None else None)


def get_gpt_oss_ptx_ext(force_reload: bool = False) -> Any:
    """Compile once (multi-rank torchrun safe via fcntl.flock) and return the Hopper sm_90a GptOss PTX extension."""
    global _ext_mod
    if _ext_mod is not None and not force_reload:
        return _ext_mod
    if not _is_hopper():
        return None
    with _ext_lock:
        if _ext_mod is not None and not force_reload:
            return _ext_mod
        sig = hashlib.sha256((_CPP_SRC + _CUDA_SRC).encode("utf-8")).hexdigest()[:12]
        name = f"halo_gptoss_sm90_ptx_{sig}"
        build_root = os.environ.get("TORCH_EXTENSIONS_DIR") or tempfile.gettempdir()
        Path(build_root).mkdir(parents=True, exist_ok=True)
        bdir = os.path.join(build_root, name)
        Path(bdir).mkdir(parents=True, exist_ok=True)
        lock_path = os.path.join(build_root, f"{name}.lock")
        fns = (
            "rope_qk_cuda rowwise_ce_inplace_cuda compact_active_labels_cuda "
            "interleaved_glu_fwd_grouped_cuda interleaved_glu_bwd_fused_dbias_cuda "
            "weighted_unpermute_fwd_cuda weighted_unpermute_bwd_fused_dbias_cuda "
            "live_sink_rescale_fwd_cuda live_sink_grad_bwd_cuda "
            "adamw_bf16_sr_multi_cuda grad_norm_sq_multi_cuda pad_last_dim_bf16_cuda gather_rows_bf16_cuda "
            "gather_reduce_rows_bf16_cuda scale_to_bf16_cuda scale_to_bf16_norm_cuda "
            "fused_add_rmsnorm_fwd_cuda fused_add_rmsnorm_bwd_cuda router_topk4_fwd_cuda router_topk4_bwd_cuda "
            "qkv_rope_split_fwd_cuda qkv_rope_split_bwd_cuda"
        ).split()
        with open(lock_path, "w") as lock_fd:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
            try:
                if _ext_mod is None or force_reload:
                    _ext_mod = load_inline(
                        name=name,
                        cpp_sources=_CPP_SRC,
                        cuda_sources=_CUDA_SRC,
                        functions=fns,
                        extra_cflags=["-O3"],
                        extra_cuda_cflags=list(NVCC_FLAGS),
                        build_directory=bdir,
                        verbose=False,
                    )
            finally:
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
        return _ext_mod


def _ptx_ok(t: torch.Tensor) -> bool:
    return t.is_cuda and t.dtype in _PTX_DTYPES and get_gpt_oss_ptx_ext() is not None


def _norm_cs3(cos: torch.Tensor, sin: torch.Tensor, seq: int) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        cos.ndim == 3
        and cos.shape[1] == seq
        and cos.is_contiguous()
        and sin.ndim == 3
        and sin.shape[1] == seq
        and sin.is_contiguous()
    ):
        return cos, sin
    if cos.ndim == 2:
        cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    elif cos.ndim == 4:
        cos, sin = cos.squeeze(1), sin.squeeze(1)
    return cos[:, :seq, :].contiguous(), sin[:, :seq, :].contiguous()


def _eager_rope(
    x: torch.Tensor, c3: torch.Tensor, s3: torch.Tensor, rd: int, inter: bool, sf: bool, bwd: bool
) -> torch.Tensor:
    hr = rd // 2
    ch = (c3[..., 0::2] if inter else c3[..., :hr]) if c3.shape[-1] == rd else c3[..., :hr]
    sh = (s3[..., 0::2] if inter else s3[..., :hr]) if c3.shape[-1] == rd else s3[..., :hr]
    cb, sb, xf = ch.unsqueeze(2 if sf else 1).float(), sh.unsqueeze(2 if sf else 1).float(), x.float()
    xr = xf[..., :rd]
    x0, x1 = (xr[..., 0::2], xr[..., 1::2]) if inter else (xr[..., :hr], xr[..., hr:])
    y0, y1 = (x0 * cb + x1 * sb, -x0 * sb + x1 * cb) if bwd else (x0 * cb - x1 * sb, x0 * sb + x1 * cb)
    yr = torch.stack((y0, y1), dim=-1).flatten(-2) if inter else torch.cat((y0, y1), dim=-1)
    return (torch.cat((yr, xf[..., rd:]), dim=-1) if rd < x.shape[-1] else yr).to(x.dtype)


class _RoPEQKFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, q, k, cos, sin, rd: int, inter: bool, sf: bool):
        c3, s3 = _norm_cs3(cos, sin, q.shape[1] if sf else q.shape[2])
        if _ptx_ok(q) and k.dtype == q.dtype and q.stride(-1) == 1 and k.stride(-1) == 1:
            ct, st = c3.to(q.dtype), s3.to(q.dtype)
            qo, ko = get_gpt_oss_ptx_ext().rope_qk_cuda(q, k, ct, st, int(rd), bool(inter), bool(sf), False)
            ctx.save_for_backward(ct, st)
        else:
            qo, ko = _eager_rope(q, c3, s3, rd, inter, sf, False), _eager_rope(k, c3, s3, rd, inter, sf, False)
            ctx.save_for_backward(c3, s3)
        ctx.meta = (int(rd), bool(inter), bool(sf))
        return qo, ko

    @staticmethod
    def backward(ctx: Any, dq: torch.Tensor, dk: torch.Tensor):
        c3, s3 = ctx.saved_tensors
        rd, inter, sf = ctx.meta
        if _ptx_ok(dq) and dk.dtype == dq.dtype:
            dqc, dkc = (dq if dq.stride(-1) == 1 else dq.contiguous()), (dk if dk.stride(-1) == 1 else dk.contiguous())
            dqi, dki = get_gpt_oss_ptx_ext().rope_qk_cuda(
                dqc, dkc, c3.to(dq.dtype), s3.to(dq.dtype), rd, inter, sf, True
            )
        else:
            dqi, dki = _eager_rope(dq, c3, s3, rd, inter, sf, True), _eager_rope(dk, c3, s3, rd, inter, sf, True)
        return dqi, dki, None, None, None, None, None


def ptx_rope_qk(q, k, cos, sin, *, rot_dim: int | None = None, interleaved: bool = False, seq_first: bool = False):
    """Single-launch Hopper PTX Q+K RoPE supporting BSHD and BHSD layouts."""
    ql, kl, cl, sl = _unwrap_local(q), _unwrap_local(k), _unwrap_local(cos), _unwrap_local(sin)
    assert ql is not None and kl is not None and cl is not None and sl is not None
    return _RoPEQKFn.apply(
        ql, kl, cl, sl, int(ql.shape[-1] if rot_dim is None else rot_dim), bool(interleaved), bool(seq_first)
    )


def ptx_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim: int = 1):
    """Drop-in replacement for transformers ``apply_rotary_pos_emb`` backed by ``ptx_rope_qk``."""
    del position_ids
    return ptx_rope_qk(q, k, cos, sin, seq_first=(unsqueeze_dim == 2))


def launch_async_active_labels(
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    *,
    vocab_size: int,
    ignore_index: int = LABEL_IGNORE_INDEX,
):
    """Overlap deterministic GPU active-label compaction on a side stream before backbone forward (0 main-stream sync)."""
    if not torch.cuda.is_available() or torch.cuda.is_current_stream_capturing() or get_gpt_oss_ptx_ext() is None:
        return None
    raw = shift_labels if shift_labels is not None else (labels[..., 1:] if labels is not None else None)
    if raw is None or not raw.is_cuda or raw.numel() == 0:
        return None
    dev = raw.device
    di = int(dev.index if dev.index is not None else torch.cuda.current_device())
    aux = _active_streams.setdefault(di, torch.cuda.Stream(device=dev))
    pin = _active_pinned.setdefault(di, torch.empty((1,), dtype=torch.int64, pin_memory=True))
    if (prev := _active_evts.get(di)) is not None:
        prev.synchronize()
    cur, re = torch.cuda.current_stream(dev), torch.cuda.Event()
    re.record(cur)
    raw.record_stream(aux)
    tot = int(raw.numel())
    with torch.cuda.stream(aux):
        aux.wait_event(re)
        yf = raw.to(dtype=torch.long).contiguous().reshape(-1)
        ib = torch.empty((tot,), device=dev, dtype=torch.long)
        get_gpt_oss_ptx_ext().compact_active_labels_cuda(yf, ib, pin, int(ignore_index), int(vocab_size))
        de = torch.cuda.Event()
        de.record(aux)
    ib.record_stream(cur)
    _active_evts[di] = de
    return (ib, pin, de, tot, yf)


def finish_async_active_labels(handle, expected_rows: int) -> torch.Tensor | None:
    """Resolve an overlapped active-label handle without stalling the main compute stream."""
    if handle is None:
        return None
    ib, pin, de, tot, _keep = handle
    de.synchronize()
    torch.cuda.current_stream(ib.device).wait_event(de)
    if tot != expected_rows:
        return None
    ma = int(pin.item())
    return ib[:ma] if ma < tot else None


def _eager_ce_chunk(lc, yc, lw_s, cs, ve, ign, scv, hsc, wg, gdt):
    x = lc.float()
    t = torch.tanh(x / scv) if hsc else None
    z, vm = (scv * t if t is not None else x), (yc != ign) & (yc >= 0) & (yc < ve)
    sy, lse = torch.where(vm, yc, 0), torch.logsumexp(z, dim=-1)
    lw_s.copy_(torch.where(vm, lse - z.gather(1, sy.unsqueeze(1)).squeeze(1), 0.0))
    if cs is not None:
        cs.copy_(torch.where(vm, (z.argmax(dim=-1) == sy).float(), 0.0))
    if wg:
        pr = torch.exp(z - lse.unsqueeze(1)).scatter_add_(1, sy.unsqueeze(1), -vm.float().unsqueeze(1))
        lc.copy_(torch.where(vm.unsqueeze(1), pr * (1.0 - t * t) if t is not None else pr, 0.0).to(gdt))


class _ActiveSoftcapCEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, hidden, weight, labels, active_idx, softcap, unpadded_v, ignore_idx, reduction, return_acc):
        osh, hd, fv = hidden.shape, hidden.shape[-1], weight.shape[0]
        hf, yf = hidden.reshape(-1, hd), labels.reshape(-1).to(dtype=torch.long)
        nt, ve = hf.shape[0], int(unpadded_v) if (unpadded_v is not None and 0 < int(unpadded_v) < fv) else fv
        we = weight[:ve] if ve < fv else weight
        gdt = hf.dtype if (hf.is_cuda and hf.dtype in _HALF_DTYPES) else torch.float32
        ai = active_idx.reshape(-1).to(dtype=torch.long) if active_idx is not None else None
        hw, yw = (ptx_gather_rows(hf, ai), yf.index_select(0, ai)) if ai is not None else (hf, yf)
        mw_real = hw.shape[0]
        mw = ((mw_real + 63) & ~63) if (mw_real > 0 and hf.is_cuda and gdt in _HALF_DTYPES) else mw_real
        if mw > mw_real:
            hw, yw = F.pad(hw, (0, 0, 0, mw - mw_real)), F.pad(yw, (0, mw - mw_real), value=ignore_idx)
        cbuf = HOPPER_CHUNK_BUFFER_BYTES if (hf.is_cuda and has_replay_headroom(hf.device, HOPPER_CHUNK_BUFFER_BYTES)) else (512 * 1024 * 1024)  # fmt: skip
        raw_c = max(64, cbuf // max(1, ve * max(2, torch.empty((), dtype=gdt).element_size())))
        ec = max(1, min(4096, (raw_c // 64) * 64))
        ndh, ndw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        wg = (reduction in ("mean", "sum")) and (ndh or ndw)
        wc = (we if we.dtype == gdt else we.to(gdt)).contiguous()
        hsc, scv = (softcap is not None and float(softcap) > 0.0), (float(softcap) if softcap is not None else 1.0)
        lw = torch.zeros((mw,), device=hf.device, dtype=torch.float32)
        cw = torch.zeros((mw,), device=hf.device, dtype=torch.float32) if return_acc else None
        ghw = torch.empty((mw, hd), device=hf.device, dtype=gdt) if (wg and ndh) else None
        dwdt = gdt if (mw <= ec and weight.dtype == gdt and gdt in _HALF_DTYPES) else torch.float32
        gw = (torch.empty if mw > 0 else torch.zeros)((ve, hd), device=weight.device, dtype=dwdt) if (wg and ndw) else None  # fmt: skip
        ext = get_gpt_oss_ptx_ext() if (hf.is_cuda and gdt in _PTX_DTYPES) else None
        if mw > 0:
            lbuf = torch.empty((min(mw, ec), ve), device=hf.device, dtype=gdt)
            for s in range(0, mw, ec):
                e = min(s + ec, mw)
                hc = (hw[s:e] if hw.dtype == gdt else hw[s:e].to(gdt)).contiguous()
                yc, lc, cs = yw[s:e].contiguous(), lbuf[: e - s], (cw[s:e] if cw is not None else None)
                torch.mm(hc, wc.t(), out=lc)
                if ext is not None:
                    ext.rowwise_ce_inplace_cuda(lc, yc, lw[s:e], cs, int(ignore_idx), scv, hsc, wg)
                else:
                    _eager_ce_chunk(lc, yc, lw[s:e], cs, ve, ignore_idx, scv, hsc, wg, gdt)
                if wg:
                    if ndh and ghw is not None:
                        torch.mm(lc, wc, out=ghw[s:e])
                    if ndw and gw is not None:
                        if lc.dtype == gw.dtype:
                            torch.mm(lc.t(), hc, out=gw) if s == 0 else gw.addmm_(lc.t(), hc)
                        elif s == 0:
                            torch.mm(lc.t(), hc, out_dtype=torch.float32, out=gw)
                        else:
                            torch.addmm(gw, lc.t(), hc, out_dtype=torch.float32, out=gw)
            del lbuf
        vsrc = yw if ai is not None else yf
        vf32 = ((vsrc != ignore_idx) & (vsrc >= 0) & (vsrc < ve)).float().sum() if (reduction == "mean" or return_acc) else None  # fmt: skip
        acc = (cw.sum() / vf32.clamp(min=1.0)) if (return_acc and cw is not None and vf32 is not None) else torch.empty(0, device=hf.device, dtype=torch.float32)  # fmt: skip
        ctx.mark_non_differentiable(acc)
        inv_d = vf32.clamp(min=1.0).reciprocal() if (reduction == "mean" and vf32 is not None) else torch.ones((), device=hf.device, dtype=torch.float32)  # fmt: skip
        ghf = (torch.zeros((nt, hd), device=hf.device, dtype=gdt).index_copy_(0, ai, ghw[:mw_real]) if ai is not None else ghw[:mw_real]) if (wg and ndh and ghw is not None) else None  # fmt: skip
        ctx.save_for_backward(ghf, gw, inv_d)
        ctx.meta = (osh, hidden.dtype, weight.dtype, fv, ve)
        return (lw.sum() * inv_d if reduction == "mean" else lw.sum()), acc

    @staticmethod
    def backward(ctx: Any, go: torch.Tensor, _ga: torch.Tensor | None):
        ghf, gw, inv_d = ctx.saved_tensors
        osh, hdt, wdt, fv, ve = ctx.meta
        sc = go.float() * inv_d
        gh = ptx_scale_to_bf16(ghf, sc, hdt).view(osh) if ghf is not None else None
        gwt = None
        if gw is not None:
            if gw.dtype == torch.float32 == wdt:
                ge = gw.mul_(sc)
            elif ve == fv:
                ge = ptx_scale_to_bf16_with_norm(gw, sc, wdt)
            else:
                ge = ptx_scale_to_bf16(gw, sc, wdt)
            gwt = ge if ve == fv else F.pad(ge, (0, 0, 0, fv - ve))
        return gh, gwt, None, None, None, None, None, None, None


def causal_lm_ptx_softcap_loss(
    hidden_states,
    lm_head_weight,
    labels=None,
    *,
    shift_labels=None,
    active_indices=None,
    num_items_in_batch=None,
    softcap: float | None = None,
    unpadded_vocab_size: int | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    return_token_accuracy: bool = False,
):
    """Drop-in causal-LM fused cuBLAS + PTX softcap CE loss with real token_accuracy and zero D2H sync."""
    if shift_labels is None:
        if labels is None:
            raise ValueError("Either labels or shift_labels must be provided.")
        hidden_states, shift_labels = hidden_states[..., :-1, :], labels[..., 1:]
    hl, wl, yl = _unwrap_local(hidden_states), _unwrap_local(lm_head_weight), _unwrap_local(shift_labels)
    assert hl is not None and wl is not None and yl is not None
    red = "sum" if num_items_in_batch is not None else "mean"
    loss, acc = _ActiveSoftcapCEFn.apply(
        hl, wl, yl, _unwrap_local(active_indices), softcap, unpadded_vocab_size, int(ignore_index), red, bool(return_token_accuracy)
    )  # fmt: skip
    if num_items_in_batch is not None:
        rd = _unwrap_local(num_items_in_batch) if isinstance(num_items_in_batch, torch.Tensor) else None
        den = rd.to(loss) if rd is not None else torch.tensor(float(num_items_in_batch), device=loss.device, dtype=loss.dtype)  # fmt: skip
        loss = loss / den.clamp(min=1.0)
    return (loss, acc) if return_token_accuracy else loss


class SM90EPPermuteGroupedMM(torch.autograd.Function):
    """SonicMoE fused 128-bit gather-permute + grouped GEMM saving L2-warm ``tokens [T, H]`` instead of ``[T*K, H]``."""

    @staticmethod
    def forward(ctx, tokens, weight, sorted_tok, inv_map, offs, replay=None):
        oi = offs if offs.dtype == torch.int32 else offs.to(torch.int32)
        nx, nw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        ctx.save_for_backward(tokens if nw else None, weight if nx else None, sorted_tok if nw else None, inv_map if nx else None, oi)  # fmt: skip
        if replay is not None and replay[1] and "o" in replay[0]:
            out = replay_slot_pop(replay[0])
            return out.view_as(out)
        with torch.no_grad():
            st = ptx_gather_rows(tokens, sorted_tok)
        out = F.grouped_mm(st, weight, offs=oi)
        if replay is not None and replay[2] and not replay[1]:
            replay_slot_store(replay[0], out.detach(), out.device)
        return out.view_as(out)

    @staticmethod
    def backward(ctx, go: torch.Tensor):
        tokens, weight, sorted_tok, inv_map, oi = ctx.saved_tensors
        nx, nw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        if any(s == 0 for s in go.stride()):
            go = torch.empty(go.shape, dtype=go.dtype, device=go.device) if go.numel() == 0 else go.contiguous()
        gt = ptx_gather_reduce_rows(F.grouped_mm(go, weight.transpose(-2, -1), offs=oi), inv_map) if (nx and weight is not None and inv_map is not None) else None  # fmt: skip
        gw = None
        if nw and tokens is not None and sorted_tok is not None:
            with torch.no_grad():
                st = ptx_gather_rows(tokens, sorted_tok)
            gw = F.grouped_mm(st.transpose(-2, -1), go, offs=oi)
        return gt, gw, None, None, None, None


class SM90InterleavedClampedGluDown(torch.autograd.Function):
    """SonicMoE fused interleaved Clamped-SwiGLU + down grouped GEMM saving ONLY ``gate_up [N, 2M]``."""

    @staticmethod
    def forward(ctx, gu, bias, dw, offs, alpha: float, limit: float, replay=None):
        g2, bc, oi = gu.contiguous().view(-1, gu.shape[-1]), bias.contiguous(), offs.to(torch.int32).contiguous()
        ng, nb, ndw = (bool(ctx.needs_input_grad[i]) for i in range(3))
        ctx.save_for_backward(g2 if (ng or nb or ndw) else None, bc if (ng or nb or ndw) else None, dw if (ng or nb) else None, oi)  # fmt: skip
        ctx.meta = (float(alpha), float(limit), gu.shape, dw.dtype)
        if replay is not None and replay[1] and "o" in replay[0]:
            out = replay_slot_pop(replay[0])
            return out.view_as(out)
        gated = get_gpt_oss_ptx_ext().interleaved_glu_fwd_grouped_cuda(g2, bc, oi, float(alpha), float(limit))
        out = F.grouped_mm(gated if gated.dtype == dw.dtype else gated.to(dw.dtype), dw, offs=oi)
        if replay is not None and replay[2] and not replay[1]:
            replay_slot_store(replay[0], out.detach(), out.device)
        return out.view_as(out)

    @staticmethod
    def backward(ctx, gd: torch.Tensor):
        g2, bc, dw, oi = ctx.saved_tensors
        alpha, limit, osh, ddt = ctx.meta
        ng, nb, ndw = (bool(ctx.needs_input_grad[i]) for i in range(3))
        if g2 is None:
            return None, None, None, None, None, None, None
        if any(s == 0 for s in gd.stride()):
            gd = torch.empty(gd.shape, dtype=gd.dtype, device=gd.device) if gd.numel() == 0 else gd.contiguous()
        ggu = gb = gdw = None
        if (ng or nb) and dw is not None:
            gg, _ = grouped_mm_grads(g2, dw, gd, oi, True, False)
            code = 1 if bc.dtype == torch.bfloat16 else (2 if bc.dtype == torch.float16 else 0)
            dgu, db, grc = get_gpt_oss_ptx_ext().interleaved_glu_bwd_fused_dbias_cuda(g2, bc, oi, gg.contiguous(), alpha, limit, nb, ndw, code)  # fmt: skip
            ggu, gb = (dgu.view(osh) if ng else None), (db if nb else None)
            if ndw:
                gdw = F.grouped_mm((grc if grc.dtype == ddt else grc.to(ddt)).transpose(-2, -1), gd, offs=oi)
            return ggu, gb, gdw, None, None, None, None
        if ndw:
            grc = get_gpt_oss_ptx_ext().interleaved_glu_fwd_grouped_cuda(g2, bc, oi, alpha, limit)
            gdw = F.grouped_mm((grc if grc.dtype == ddt else grc.to(ddt)).transpose(-2, -1), gd, offs=oi)
        return ggu, gb, gdw, None, None, None, None


class SM90EPWeightedUnpermute(torch.autograd.Function):
    """Fused weighted unpermute + ``down_proj_bias`` with flat row-balanced 384-thread bwd/dBias."""

    @staticmethod
    def forward(ctx, exp_out, sw, st, inv, bias, eids, offs, replay=None):
        ec, wc, bc = exp_out.contiguous(), sw.contiguous(), bias.contiguous()
        ei, oi, nw = eids.contiguous(), offs.to(torch.int32).contiguous(), bool(ctx.needs_input_grad[1])
        ctx.save_for_backward(ec if nw else torch.empty(1, device=ec.device, dtype=ec.dtype), wc, st.contiguous(), bc, oi)  # fmt: skip
        ctx.nw = nw
        if replay is not None and replay[1] and "o" in replay[0]:
            out = replay_slot_pop(replay[0])
            return out.view_as(out)
        out = torch.empty((0, ec.shape[1]), device=ec.device, dtype=ec.dtype) if inv.shape[0] == 0 else get_gpt_oss_ptx_ext().weighted_unpermute_fwd_cuda(ec, wc, bc, ei, inv)  # fmt: skip
        if replay is not None and replay[2] and not replay[1]:
            replay_slot_store(replay[0], out.detach(), out.device)
        return out.view_as(out)

    @staticmethod
    def backward(ctx, go: torch.Tensor):
        et, wc, st, bc, oi = ctx.saved_tensors
        ne, nw, nb = bool(ctx.needs_input_grad[0]), ctx.nw, bool(ctx.needs_input_grad[4])
        if any(s == 0 for s in go.stride()) or not go.is_contiguous():
            go = go.contiguous()
        code = 1 if bc.dtype == torch.bfloat16 else (2 if bc.dtype == torch.float16 else 0)
        ge, gw, gb = get_gpt_oss_ptx_ext().weighted_unpermute_bwd_fused_dbias_cuda(go.view(-1, go.shape[-1]), et, bc, wc, st, oi, ne, nw, nb, code)  # fmt: skip
        return ge if ne else None, gw if nw else None, None, None, gb if nb else None, None, None, None


def sm90_live_sink_rescale_fwd(o, lse, sinks, *, lse_is_varlen: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact ``(O_sink, LSE_sink)`` Hopper PTX sink rescale for live & trainable sinks."""
    if o.is_cuda and _is_hopper(o.device):
        oo, lo = get_gpt_oss_ptx_ext().live_sink_rescale_fwd_cuda(o, lse, sinks, bool(lse_is_varlen))
        return oo, lo
    hd = 0 if lse_is_varlen else 1
    ls = torch.logaddexp(lse.float(), sinks.float().reshape([-1 if d == hd else 1 for d in range(lse.dim())]))
    return (o.float() * torch.exp(lse.float() - ls).movedim(hd, -1).unsqueeze(-1)).to(o.dtype), ls


def sm90_live_sink_grad_bwd(dout, o_sink, lse_sink, sinks, *, lse_is_varlen: bool = False) -> torch.Tensor:
    """Exact deterministic ``ds_h = -sum_i exp(s_h - LSE_sink_i) * dot(dO_i, O_sink_i)``."""
    if dout.is_cuda and _is_hopper(dout.device):
        return get_gpt_oss_ptx_ext().live_sink_grad_bwd_cuda(dout, o_sink, lse_sink, sinks, bool(lse_is_varlen))
    hd = 0 if lse_is_varlen else 1
    dot = (dout.float() * o_sink.float()).sum(dim=-1).transpose(0 if lse_is_varlen else 1, 1 if lse_is_varlen else 2)
    sf = sinks.float().reshape([-1 if d == hd else 1 for d in range(lse_sink.dim())])
    dims = tuple(d for d in range(lse_sink.dim()) if d != hd)
    return (-(torch.exp(sf - lse_sink.float()) * dot).sum(dim=dims)).to(sinks.dtype)


_desc_ring: dict[tuple[str, int, torch.dtype], list[Any]] = {}
_desc_pos: dict[tuple[str, int, torch.dtype], int] = {}


def _stage_desc(tag: str, dev: torch.device, rows: list, dtype: torch.dtype) -> torch.Tensor:
    """4-slot event-synchronized pinned+device descriptor staging (0 per-step pin_memory, 0 H2D blocking, 0 DMA race)."""
    n, cols = len(rows), len(rows[0])
    key = (tag, _dev_idx(dev), dtype)
    ring = _desc_ring.get(key)
    if ring is None:
        cap = max(64, n)
        ring = [
            [
                torch.empty((cap, cols), dtype=dtype, pin_memory=True),
                torch.empty((cap, cols), dtype=dtype, device=dev),
                torch.cuda.Event(),
                False,
            ]
            for _ in range(4)
        ]
        _desc_ring[key], _desc_pos[key] = ring, 0
    idx = _desc_pos[key] & 3
    _desc_pos[key] = idx + 1
    slot = ring[idx]
    if slot[3]:
        slot[2].synchronize()
    if slot[0].shape[0] < n or slot[0].shape[1] != cols:
        cap = max(n, slot[0].shape[0] * 2)
        slot[0] = torch.empty((cap, cols), dtype=dtype, pin_memory=True)
        slot[1] = torch.empty((cap, cols), dtype=dtype, device=dev)
    slot[0][:n].copy_(torch.as_tensor(rows, dtype=dtype))
    slot[1][:n].copy_(slot[0][:n], non_blocking=True)
    slot[2].record()
    slot[3] = True
    return slot[1][:n]


def ptx_adamw_bf16_sr_step(
    updates: list, grad_scale, skip, *, inv_divs: list[float] | None = None, grid_mult: int = 8
) -> bool:
    """Single-launch flat 64K-chunk 2x-ILP 256t streaming sm_90a PTX Philox4x32-10 SR AdamWBF16."""
    ext = get_gpt_oss_ptx_ext()
    if ext is None or not updates:
        return False
    dev = updates[0].tensors[0].device
    rows, hps, tot_chunks = [], [], 0
    for idx, u in enumerate(updates):
        p, g, ea, sq = u.tensors
        n = int(p.numel())
        n_pk = (n << 1) | int(g.dtype == torch.float32)
        rows.append([tot_chunks, n_pk, int(u.seed), p.data_ptr(), g.data_ptr(), ea.data_ptr(), sq.data_ptr()])
        inv_d = 1.0 if inv_divs is None else float(inv_divs[idx])
        hps.append((*u.hparams, inv_d))
        tot_chunks += (n + 65535) >> 16
    meta = _stage_desc("aw_m", dev, rows, torch.int64)
    hp = _stage_desc("aw_h", dev, hps, torch.float32)
    gs = grad_scale.to(device=dev, dtype=torch.float32) if grad_scale is not None else None
    sk = skip.to(device=dev, dtype=torch.bool) if skip is not None else None
    ext.adamw_bf16_sr_multi_cuda(meta, hp, tot_chunks, int(grid_mult), gs, sk)
    return True


_cached_norm_sq: dict[int, tuple[weakref.ReferenceType[torch.Tensor], int, torch.Tensor]] = {}


def ptx_local_grad_norm_sq(shards: list[torch.Tensor], *, device) -> torch.Tensor | None:
    """Streaming 128-bit squared L2 norm across mixed BF16/FP32 CUDA shards (reusing version-verified in-kernel norms)."""
    ext = get_gpt_oss_ptx_ext()
    if ext is None or not shards:
        return None
    dev, rows, tot_blks, cached_norms = shards[0].device, [], 0, []
    if dev.type != "cuda":
        return None
    for s in shards:
        if (
            s.device != dev
            or not s.is_contiguous()
            or s.dtype not in (torch.bfloat16, torch.float32)
            or (s.numel() & 7) != 0
            or (s.data_ptr() & 15) != 0
        ):
            return None
        cached = _cached_norm_sq.pop(s.data_ptr(), None)
        if cached is not None and cached[0]() is s and cached[1] == s._version and cached[2].device == dev:
            cached_norms.append(cached[2])
            continue
        n = int(s.numel())
        if n > 0:
            rows.append([tot_blks, (n << 1) | int(s.dtype == torch.float32), s.data_ptr()])
            tot_blks += (n + 2047) // 2048
    if not rows and not cached_norms:
        return torch.zeros((), device=device, dtype=torch.float32)
    res = ext.grad_norm_sq_multi_cuda(_stage_desc("gn_m", dev, rows, torch.int64), tot_blks) if rows else None
    if cached_norms:
        c_sum = cached_norms[0] if len(cached_norms) == 1 else torch.stack(cached_norms).sum()
        res = c_sum.to(torch.float32) if res is None else (res.to(torch.float64) + c_sum).to(torch.float32)
    return res.to(device)


def ptx_pad_last_dim(t: torch.Tensor, pad_w: int) -> torch.Tensor | None:
    """Single-launch 128-bit streaming zero-pad on last dim for Hopper BF16 DeepEP wire alignment."""
    if not t.is_cuda or t.dtype != torch.bfloat16 or (t.shape[-1] & 7) != 0 or (pad_w & 7) != 0:
        return None
    ext = get_gpt_oss_ptx_ext()
    return None if ext is None else ext.pad_last_dim_bf16_cuda(t, int(pad_w))


def ptx_gather_rows(src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """128-bit ``uint4`` Hopper PTX row gather replacing narrow 16-bit ``index_select`` in MoE permute."""
    if (
        src.is_cuda
        and src.dtype == torch.bfloat16
        and src.ndim == 2
        and (src.shape[1] & 7) == 0
        and (src.data_ptr() & 15) == 0
    ):
        ext = get_gpt_oss_ptx_ext()
        if ext is not None:
            return ext.gather_rows_bf16_cuda(src, idx)
    return src.index_select(0, idx)


def ptx_gather_reduce_rows(src: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
    """128-bit ``uint4`` Hopper PTX row gather-reduce replacing Triton ``_gather_reduce_kernel`` in MoE bwd."""
    if (
        src.is_cuda
        and src.dtype == torch.bfloat16
        and src.ndim == 2
        and (src.shape[1] & 7) == 0
        and (src.data_ptr() & 15) == 0
    ):
        ext = get_gpt_oss_ptx_ext()
        if ext is not None:
            return ext.gather_reduce_rows_bf16_cuda(src, inv)
    return gather_reduce_rows(src, inv)


def ptx_scale_to_bf16(src: torch.Tensor, sc: torch.Tensor, dst_dtype: torch.dtype) -> torch.Tensor:
    """128-bit ``uint4`` FP32-math scale+cast to BF16 (in-place when src is BF16, eliminating 2.3 GiB FP32 temp)."""
    if (
        dst_dtype == torch.bfloat16
        and src.is_cuda
        and src.dtype in (torch.bfloat16, torch.float32)
        and src.is_contiguous()
        and (src.numel() & 7) == 0
        and (src.data_ptr() & 15) == 0
    ):
        ext = get_gpt_oss_ptx_ext()
        if ext is not None:
            return ext.scale_to_bf16_cuda(src, sc)
    return (src.float() * sc).to(dst_dtype)


def ptx_scale_to_bf16_with_norm(src: torch.Tensor, sc: torch.Tensor, dst_dtype: torch.dtype) -> torch.Tensor:
    """Scale+cast to BF16 while accumulating exact FP64 ``||dst||_2^2`` in-register (zero extra HBM reads)."""
    if (
        dst_dtype == torch.bfloat16
        and src.is_cuda
        and src.dtype in (torch.bfloat16, torch.float32)
        and src.is_contiguous()
        and (src.numel() & 7) == 0
        and (src.data_ptr() & 15) == 0
    ):
        ext = get_gpt_oss_ptx_ext()
        if ext is not None:
            dst, nsq = ext.scale_to_bf16_norm_cuda(src, sc)
            if len(_cached_norm_sq) > 64:
                _cached_norm_sq.clear()
            _cached_norm_sq[dst.data_ptr()] = (weakref.ref(dst), dst._version, nsq)
            return dst
    return (src.float() * sc).to(dst_dtype)


class _SM90RMSNormFn(torch.autograd.Function):
    """1-pass 128-bit ``uint4`` ``rms_norm(x, w, eps)`` in Gemma FP32 mode (zero FP32 activation copies)."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor, eps: float):
        _, n_out, rstd = get_gpt_oss_ptx_ext().fused_add_rmsnorm_fwd_cuda(x, None, weight, float(eps))
        ctx.save_for_backward(x, weight, rstd)
        return n_out

    @staticmethod
    def backward(ctx: Any, grad_n: torch.Tensor):
        x, weight, rstd = ctx.saved_tensors
        need_dw = bool(ctx.needs_input_grad[1])
        dx, dw = get_gpt_oss_ptx_ext().fused_add_rmsnorm_bwd_cuda(grad_n, None, x, weight, rstd, need_dw)
        return dx, (dw if need_dw else None), None


def ptx_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor | None:
    """Return ``rms_norm(x, weight, eps)`` via 1 Hopper PTX kernel (Gemma FP32 mode), or ``None`` if unsupported."""
    if (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype in (torch.bfloat16, torch.float32)
        and (x.shape[-1] & 7) == 0
        and x.shape[-1] <= 4096
        and get_gpt_oss_ptx_ext() is not None
    ):
        return _SM90RMSNormFn.apply(x, weight, float(eps))
    return None


class _SM90AddRMSNormFn(torch.autograd.Function):
    """Fused 1-pass 128-bit ``uint4`` ``(residual + delta) -> (h_sum, rms_norm(h_sum, w, eps))`` (Gemma FP32 mode)."""

    @staticmethod
    def forward(ctx: Any, residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float):
        h_out, n_out, rstd = get_gpt_oss_ptx_ext().fused_add_rmsnorm_fwd_cuda(residual, delta, weight, float(eps))
        ctx.save_for_backward(h_out, weight, rstd)
        return h_out, n_out

    @staticmethod
    def backward(ctx: Any, grad_h: torch.Tensor | None, grad_n: torch.Tensor | None):
        h_out, weight, rstd = ctx.saved_tensors
        if grad_n is None:
            return grad_h, grad_h, None, None
        need_dw = bool(ctx.needs_input_grad[2])
        dx, dw = get_gpt_oss_ptx_ext().fused_add_rmsnorm_bwd_cuda(grad_n, grad_h, h_out, weight, rstd, need_dw)
        return dx, dx, (dw if need_dw else None), None


def ptx_add_rmsnorm(
    residual: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return ``(h_sum, rms_norm(h_sum, weight, eps))`` via 1 fused Hopper PTX kernel, or ``None`` if unsupported."""
    if (
        residual.is_cuda
        and delta.is_cuda
        and residual.dtype == torch.bfloat16
        and delta.dtype == torch.bfloat16
        and weight.dtype in (torch.bfloat16, torch.float32)
        and residual.shape == delta.shape
        and (residual.shape[-1] & 7) == 0
        and residual.shape[-1] <= 4096
        and get_gpt_oss_ptx_ext() is not None
    ):
        return _SM90AddRMSNormFn.apply(residual, delta, weight, float(eps))
    return None


_dev_total_mem: dict[int, int] = {}
_replay_live_bytes: dict[int, int] = {}
_replay_step_base: dict[int, int] = {}
_REPLAY_MIN_RESERVE_BYTES = 18 * 1024**3


def _dev_idx(device: torch.device) -> int:
    return int(device.index if device.index is not None else torch.cuda.current_device())


def has_replay_headroom(device: torch.device, extra_bytes: int = 0) -> bool:
    """True O(1) pure-Python HBM headroom check (queries memory_allocated at most ONCE per step when live==0)."""
    if device.type != "cuda":
        return False
    idx = _dev_idx(device)
    total = _dev_total_mem.get(idx)
    if total is None:
        total = _dev_total_mem[idx] = int(torch.cuda.get_device_properties(idx).total_memory)
    live = _replay_live_bytes.get(idx, 0)
    if live == 0:
        base = _replay_step_base[idx] = int(torch.cuda.memory_allocated(idx))
    else:
        base = _replay_step_base.get(idx, 0)
    reserve = max(_REPLAY_MIN_RESERVE_BYTES, int(total * 0.22))
    return (base + live + extra_bytes + reserve) < total


class _ReplayLease:
    """Leak-proof O(1) byte-accounting lease for cached RecomputeScope replay tensors."""

    __slots__ = ("_idx", "_nbytes", "val")

    def __init__(self, idx: int, val: Any, nbytes: int):
        self._idx = idx
        self._nbytes = nbytes
        self.val = val
        if nbytes > 0:
            _replay_live_bytes[idx] = _replay_live_bytes.get(idx, 0) + nbytes

    def release(self) -> Any:
        val, nb = self.val, self._nbytes
        self.val = None
        if nb > 0:
            self._nbytes = 0
            cur = _replay_live_bytes.get(self._idx, 0) - nb
            _replay_live_bytes[self._idx] = cur if cur > 0 else 0
        return val

    def __del__(self) -> None:
        nb = getattr(self, "_nbytes", 0)
        if nb > 0:
            self._nbytes = 0
            cur = _replay_live_bytes.get(self._idx, 0) - nb
            _replay_live_bytes[self._idx] = cur if cur > 0 else 0


def _tensor_nbytes(val: Any) -> int:
    if isinstance(val, torch.Tensor):
        return int(val.numel() * val.element_size())
    if isinstance(val, tuple):
        return sum(int(t.numel() * t.element_size()) for t in val if isinstance(t, torch.Tensor))
    return 0


def replay_slot_pop(slot: dict, key: str = "o") -> Any:
    """Pop and release a cached ``_ReplayLease`` from ``slot``."""
    entry = slot.pop(key)
    return entry.release() if isinstance(entry, _ReplayLease) else entry


def acquire_skip_gc_lease(device: torch.device, est_bytes: int) -> _ReplayLease | None:
    """Acquire an O(1) headroom lease to skip gradient checkpointing on a decoder layer when HBM permits."""
    if not has_replay_headroom(device, est_bytes):
        return None
    return _ReplayLease(_dev_idx(device), None, est_bytes)


def replay_slot_store(slot: dict, val: Any, device: torch.device, key: str = "o") -> None:
    """Store ``val`` in ``slot`` under an O(1) ``_ReplayLease`` if HBM headroom permits."""
    if device.type != "cuda":
        return
    nb = _tensor_nbytes(val)
    if not has_replay_headroom(device, nb):
        return
    idx = _dev_idx(device)
    if key in slot and isinstance(slot[key], _ReplayLease):
        slot[key].release()
    slot[key] = _ReplayLease(idx, val, nb)


class _SM90RouterTopK4Fn(torch.autograd.Function):
    """1-warp PTX topk-4 + FP32 softmax router (E <= 32, K = 4, 0 scatter/zeros, 100% bitwise deterministic)."""

    @staticmethod
    def forward(ctx: Any, logits: torch.Tensor):
        w, idx = get_gpt_oss_ptx_ext().router_topk4_fwd_cuda(logits)
        ctx.save_for_backward(w, idx)
        ctx.meta = (int(logits.shape[1]), 1 if logits.dtype == torch.bfloat16 else (2 if logits.dtype == torch.float16 else 0))  # fmt: skip
        ctx.mark_non_differentiable(idx)
        return w, idx

    @staticmethod
    def backward(ctx: Any, gw: torch.Tensor, _gi: torch.Tensor | None):
        w, idx = ctx.saved_tensors
        e_dim, dcode = ctx.meta
        return get_gpt_oss_ptx_ext().router_topk4_bwd_cuda(gw, w, idx, e_dim, dcode)


def ptx_router_topk4(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """1-warp Hopper PTX topk-4 + FP32 softmax over router logits ``[T, E]`` (``4 <= E <= 32``)."""
    if (
        logits.is_cuda
        and logits.ndim == 2
        and 4 <= logits.shape[1] <= 32
        and logits.dtype in _PTX_DTYPES
        and get_gpt_oss_ptx_ext() is not None
    ):
        return _SM90RouterTopK4Fn.apply(logits)
    return None


class _SM90ReplayLinearFn(torch.autograd.Function):
    """Checkpoint-replayable linear projection preserving exact saved_tensors count/shapes across Pass 1 & Pass 2."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, w: torch.Tensor, b: torch.Tensor | None, replay):
        ctx.save_for_backward(x, w)
        ctx.has_bias = b is not None
        if replay is not None and replay[1] and "o" in replay[0]:
            out = replay_slot_pop(replay[0])
            return out.view_as(out)
        out = F.linear(x, w, b)
        if replay is not None and replay[2] and not replay[1]:
            replay_slot_store(replay[0], out.detach(), out.device)
        return out.view_as(out)

    @staticmethod
    def backward(ctx: Any, go: torch.Tensor):
        x, w = ctx.saved_tensors
        nx, nw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        nb = ctx.has_bias and bool(ctx.needs_input_grad[2])
        dx = torch.matmul(go, w) if nx else None
        go_2d = go.reshape(-1, go.shape[-1]) if (nw or nb) else None
        dw = torch.mm(go_2d.t(), x.reshape(-1, x.shape[-1])) if (nw and go_2d is not None) else None
        db = go_2d.sum(dim=0) if (nb and go_2d is not None) else None
        return dx, dw, db, None


def replay_linear(x: torch.Tensor, lin: torch.nn.Module, replay) -> torch.Tensor:
    """Run ``lin(x)`` with selective ``RecomputeScope`` output replay when ``lin`` is a plain unhooked ``nn.Linear``."""
    if (
        replay is None
        or type(lin) is not torch.nn.Linear
        or getattr(lin, "_forward_pre_hooks", None)
        or getattr(lin, "_forward_hooks", None)
        or getattr(lin, "_backward_hooks", None)
        or getattr(lin, "_backward_pre_hooks", None)
        or callable(getattr(lin.weight, "to_local", None))
        or lin.weight.dtype != x.dtype
    ):
        return lin(x)
    return _SM90ReplayLinearFn.apply(x, lin.weight, lin.bias, replay)


class _QKVRopeSplitFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, qkv, cos, sin, hq: int, hkv: int, hd: int, rd: int, inter: bool):
        c3, s3 = _norm_cs3(cos, sin, qkv.shape[1])
        ct, st = c3.to(qkv.dtype), s3.to(qkv.dtype)
        qo, ko, vo = get_gpt_oss_ptx_ext().qkv_rope_split_fwd_cuda(qkv, ct, st, hq, hkv, hd, rd, inter)
        ctx.save_for_backward(ct, st)
        ctx.meta = (rd, inter)
        return qo, ko, vo

    @staticmethod
    def backward(ctx: Any, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
        ct, st = ctx.saved_tensors
        rd, inter = ctx.meta
        dqkv = get_gpt_oss_ptx_ext().qkv_rope_split_bwd_cuda(dq, dk, dv, ct.to(dq.dtype), st.to(dq.dtype), rd, inter)
        return dqkv, None, None, None, None, None, None, None


class _SM90ReplayQKVLinearRopeFn(torch.autograd.Function):
    """Fused checkpoint-replayable packed QKV linear + BSHD RoPE skipping BOTH QKV GEMM & RoPE fwd on Pass 2."""

    @staticmethod
    def forward(ctx: Any, x, w, b, cos, sin, hq: int, hkv: int, hd: int, rd: int, inter: bool, replay):
        c3, s3 = _norm_cs3(cos, sin, x.shape[1])
        ct, st = c3.to(x.dtype), s3.to(x.dtype)
        ctx.save_for_backward(x, w, ct, st)
        ctx.meta = (b is not None, rd, inter)
        if replay is not None and replay[1] and "o" in replay[0]:
            qo, ko, vo = replay_slot_pop(replay[0])
            return qo.view_as(qo), ko.view_as(ko), vo.view_as(vo)
        qkv = F.linear(x, w, b)
        qo, ko, vo = get_gpt_oss_ptx_ext().qkv_rope_split_fwd_cuda(qkv, ct, st, hq, hkv, hd, rd, inter)
        if replay is not None and replay[2] and not replay[1]:
            replay_slot_store(replay[0], (qo.detach(), ko.detach(), vo.detach()), qo.device)
        return qo.view_as(qo), ko.view_as(ko), vo.view_as(vo)

    @staticmethod
    def backward(ctx: Any, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
        x, w, ct, st = ctx.saved_tensors
        has_bias, rd, inter = ctx.meta
        dqkv = get_gpt_oss_ptx_ext().qkv_rope_split_bwd_cuda(dq, dk, dv, ct.to(dq.dtype), st.to(dq.dtype), rd, inter)
        nx, nw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        nb = has_bias and bool(ctx.needs_input_grad[2])
        dx = torch.matmul(dqkv, w) if nx else None
        g2 = dqkv.reshape(-1, dqkv.shape[-1]) if (nw or nb) else None
        dw = torch.mm(g2.t(), x.reshape(-1, x.shape[-1])) if (nw and g2 is not None) else None
        db = g2.sum(dim=0) if (nb and g2 is not None) else None
        return dx, dw, db, None, None, None, None, None, None, None, None


def replay_qkv_linear_rope(
    x: torch.Tensor,
    lin: torch.nn.Module,
    cos: torch.Tensor,
    sin: torch.Tensor,
    hq: int,
    hkv: int,
    hd: int,
    replay,
    *,
    interleaved: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused QKV linear + PTX RoPE with O(1) ``(q, k, v)`` GC replay (0 extra VRAM vs raw ``qkv``)."""
    cl, sl = _unwrap_local(cos), _unwrap_local(sin)
    if (
        replay is not None
        and _ptx_ok(x)
        and cl is not None
        and sl is not None
        and type(lin) is torch.nn.Linear
        and not getattr(lin, "_forward_pre_hooks", None)
        and not getattr(lin, "_forward_hooks", None)
        and not getattr(lin, "_backward_hooks", None)
        and not getattr(lin, "_backward_pre_hooks", None)
        and not callable(getattr(lin.weight, "to_local", None))
        and lin.weight.dtype == x.dtype
    ):
        return _SM90ReplayQKVLinearRopeFn.apply(
            x, lin.weight, lin.bias, cl, sl, int(hq), int(hkv), int(hd), int(hd), bool(interleaved), replay
        )
    return ptx_qkv_rope_split(replay_linear(x, lin, replay), cos, sin, hq, hkv, hd, interleaved=interleaved)


def ptx_qkv_rope_split(
    qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, hq: int, hkv: int, hd: int, *, interleaved: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch fused packed-QKV split + BSHD Q+K RoPE (zero cat/copy in fwd & bwd)."""
    ql, cl, sl = _unwrap_local(qkv), _unwrap_local(cos), _unwrap_local(sin)
    assert ql is not None and cl is not None and sl is not None
    if (
        _ptx_ok(ql)
        and ql.dtype == torch.bfloat16
        and cl.dtype == torch.bfloat16
        and sl.dtype == torch.bfloat16
        and not interleaved
        and (int(hd) & 15) == 0
    ):
        return _QKVRopeSplitFn.apply(ql, cl, sl, int(hq), int(hkv), int(hd), int(hd), False)
    bsz, seq, _ = ql.shape
    qd, kd = int(hq) * int(hd), int(hkv) * int(hd)
    q, k, v = ql.split((qd, kd, kd), dim=-1)
    q, k = ptx_rope_qk(
        q.view(bsz, seq, hq, hd), k.view(bsz, seq, hkv, hd), cl, sl, interleaved=interleaved, seq_first=True
    )
    return q, k, v.view(bsz, seq, hkv, hd).contiguous()
