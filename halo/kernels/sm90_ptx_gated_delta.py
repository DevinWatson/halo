"""Pure Hopper sm_90a WGMMA + cp.async inline-PTX backward kernel for GatedDeltaNet ``chunk_bwd_dqkwg``.

Replaces the eager PyTorch fallback ``chunk_bwd_dqkwg_torch`` on Hopper (SM90) under Triton [3.4.0, 3.7.1)
across all 30/40 GatedDeltaNet layers of Qwen3.5-35B-A3B without Triton, CUTLASS, or Liger.
"""

from __future__ import annotations

import fcntl
import hashlib
import logging
import os
import threading
from pathlib import Path

import torch
from torch.utils.cpp_extension import get_default_build_root, load_inline

logger = logging.getLogger(__name__)

_gdn_lock = threading.Lock()
_gdn_ext = None
_logged_not_hopper = False

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <type_traits>
namespace {
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ uint64_t make_wgmma_desc_128b(const void* p) {
    uint64_t d = (static_cast<uint64_t>(smem_u32(p)) & 0x3FFFFULL) >> 4;
    return d | (1ULL << 16) | (64ULL << 32) | (1ULL << 62);
}
__device__ __forceinline__ void cp_async_16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit_wait() {
    asm volatile("cp.async.commit_group;\n cp.async.wait_group 0;\n" ::: "memory");
}
__device__ __forceinline__ void fence_proxy_async_shared_cta() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void wgmma_fence() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void wgmma_commit_wait() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.commit_group.sync.aligned;\n wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
#endif
}
struct Acc32 {
    float r00, r01, r02, r03, r04, r05, r06, r07, r08, r09, r10, r11, r12, r13, r14, r15, r16, r17, r18, r19, r20, r21,
            r22, r23, r24, r25, r26, r27, r28, r29, r30, r31;
};
__device__ __forceinline__ void acc_zero(Acc32& a) {
    a.r00=a.r01=a.r02=a.r03=a.r04=a.r05=a.r06=a.r07=a.r08=a.r09=a.r10=a.r11=a.r12=a.r13=a.r14=a.r15=a.r16=a.r17=a.r18=a.r19=a.r20=a.r21=a.r22=a.r23=a.r24=a.r25=a.r26=a.r27=a.r28=a.r29=a.r30=a.r31=0.0f;
}
template <int SCALE_D, int TRANS_A, int TRANS_B>
__device__ __forceinline__ void wgmma_m64n64k16_bf16_ss(Acc32& a, uint64_t da, uint64_t db) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm
            volatile("{\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, %34, 1, 1, %35, %36;\n}\n"
        : "+f"(a.r00),"+f"(a.r01),"+f"(a.r02),"+f"(a.r03),"+f"(a.r04),"+f"(a.r05),"+f"(a.r06),"+f"(a.r07),"+f"(
                a.r08),"+f"(a.r09),"+f"(a.r10),"+f"(a.r11),"+f"(a.r12),"+f"(a.r13),"+f"(a.r14),"+f"(a.r15),"+f"(
                a.r16),"+f"(a.r17),"+f"(a.r18),"+f"(a.r19),"+f"(a.r20),"+f"(a.r21),"+f"(a.r22),"+f"(a.r23),"+f"(
                a.r24),"+f"(a.r25),"+f"(a.r26),"+f"(a.r27),"+f"(a.r28),"+f"(a.r29),"+f"(a.r30),"+f"(a.r31)
        : "l"(da), "l"(db), "n"(SCALE_D), "n"(TRANS_A), "n"(TRANS_B)
        : "memory");
#endif
}
#define FOR_EACH_ACC_GRP(a, FN) FN(0,a.r00,a.r01,a.r02,a.r03); FN(1,a.r04,a.r05,a.r06,a.r07); FN(2,a.r08,a.r09,a.r10,a.r11); FN(3,a.r12,a.r13,a.r14,a.r15); FN(4,a.r16,a.r17,a.r18,a.r19); FN(5,a.r20,a.r21,a.r22,a.r23); FN(6,a.r24,a.r25,a.r26,a.r27); FN(7,a.r28,a.r29,a.r30,a.r31)
__device__ __forceinline__ void gemm_64x64x128_nt(Acc32& acc, const __nv_bfloat16* a0, const __nv_bfloat16* a1, const
        __nv_bfloat16* b0, const __nv_bfloat16* b1) {
    wgmma_fence(); const uint64_t da0 = make_wgmma_desc_128b(a0), db0 = make_wgmma_desc_128b(b0);
    wgmma_m64n64k16_bf16_ss<0,0,0>(acc, da0+0, db0+0); wgmma_m64n64k16_bf16_ss<1,0,0>(acc, da0+2, db0+2);
    wgmma_m64n64k16_bf16_ss<1,0,0>(acc, da0+4, db0+4); wgmma_m64n64k16_bf16_ss<1,0,0>(acc, da0+6, db0+6);
    const uint64_t da1 = make_wgmma_desc_128b(a1), db1 = make_wgmma_desc_128b(b1);
    wgmma_m64n64k16_bf16_ss<1,0,0>(acc, da1+0, db1+0); wgmma_m64n64k16_bf16_ss<1,0,0>(acc, da1+2, db1+2);
    wgmma_m64n64k16_bf16_ss<1,0,0>(acc, da1+4, db1+4); wgmma_m64n64k16_bf16_ss<1,0,0>(acc, da1+6, db1+6);
    wgmma_commit_wait();
}
__device__ __forceinline__ void gemm_64x64x64_acc_mn(Acc32& acc, const __nv_bfloat16* a, const __nv_bfloat16* b) {
    wgmma_fence(); const uint64_t da = make_wgmma_desc_128b(a), db = make_wgmma_desc_128b(b);
    wgmma_m64n64k16_bf16_ss<1,0,1>(acc, da+0, db+0ULL); wgmma_m64n64k16_bf16_ss<1,0,1>(acc, da+2, db+128ULL);
    wgmma_m64n64k16_bf16_ss<1,0,1>(acc, da+4, db+256ULL); wgmma_m64n64k16_bf16_ss<1,0,1>(acc, da+6, db+384ULL);
    wgmma_commit_wait();
}
__device__ __forceinline__ void load_tile_64x64_cpasync(__nv_bfloat16* dst_smem, const __nv_bfloat16* src_base, int64_t
        rs, int co, int vl, int tid) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 128, r = idx >> 3, c8 = idx & 7;
        __nv_bfloat16* dst = dst_smem + r * 64 + (c8 ^ (r & 7)) * 8;
        if (r < vl) cp_async_16(dst, src_base + static_cast<int64_t>(r) * rs + co + c8 * 8);
        else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
}
__device__ __forceinline__ float dot_bf16x2_u32(uint32_t a, uint32_t b, float acc) {
    return fmaf(__uint_as_float((a & 0xFFFFu) << 16), __uint_as_float((b & 0xFFFFu) << 16), fmaf(__uint_as_float(a &
            0xFFFF0000u), __uint_as_float(b & 0xFFFF0000u), acc));
}
__device__ __forceinline__ uint32_t pack_bf16x2_f32(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}
template <typename TState> __device__ __forceinline__ float state_to_f32(TState x);
template <> __device__ __forceinline__ float state_to_f32<__nv_bfloat16>(__nv_bfloat16 x) {
    return __bfloat162float(x);
}
template <> __device__ __forceinline__ float state_to_f32<float>(float x) { return x; }
template <typename TState, bool STATE_V_FIRST>
__device__ __forceinline__ float load_state_half_64x128(__nv_bfloat16* dst0, __nv_bfloat16* dst1, const TState* sp,
        const TState* pp, int kh, int tid) {
    float dot = 0.0f; const int kb = kh * 64;
    if constexpr (!STATE_V_FIRST) {
#pragma unroll 2
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * 128, r = idx >> 4, v8 = idx & 15, vh = v8 >> 3, sw = (v8 & 7) ^ (r & 7);
            __nv_bfloat16* dst = (vh == 0 ? dst0 : dst1) + r * 64 + sw * 8;
            const int64_t off = static_cast<int64_t>(kb + r) * 128 + v8 * 8;
            if constexpr (std::is_same<TState, __nv_bfloat16>::value) {
                const uint4 s_u4 = *reinterpret_cast<const uint4*>(sp + off); *reinterpret_cast<uint4*>(dst) = s_u4;
                if (pp != nullptr) {
                    const uint4 p_u4 = *reinterpret_cast<const uint4*>(pp + off);
                    dot = dot_bf16x2_u32(s_u4.w, p_u4.w, dot_bf16x2_u32(s_u4.z, p_u4.z, dot_bf16x2_u32(s_u4.y, p_u4.y,
                            dot_bf16x2_u32(s_u4.x, p_u4.x, dot))));
                }
            } else {
                const float4 s0 = *reinterpret_cast<const float4*>(sp + off), s1 = *reinterpret_cast<const float4*>(sp
                        + off + 4);
                *reinterpret_cast<uint4*>(dst) = make_uint4(pack_bf16x2_f32(s0.x, s0.y), pack_bf16x2_f32(s0.z, s0.w),
                        pack_bf16x2_f32(s1.x, s1.y), pack_bf16x2_f32(s1.z, s1.w));
                if (pp != nullptr) {
                    const float4 p0 = *reinterpret_cast<const float4*>(pp + off), p1 = *reinterpret_cast<const
                            float4*>(pp + off + 4);
                    dot = fmaf(s1.x, p1.x, fmaf(s1.y, p1.y, fmaf(s1.z, p1.z, fmaf(s1.w, p1.w, fmaf(s0.x, p0.x, fmaf(
                            s0.y, p0.y, fmaf(s0.z, p0.z, fmaf(s0.w, p0.w, dot))))))));
                }
            }
        }
    } else {
#pragma unroll 1
        for (int it = 0; it < 64; ++it) {
            const int elem = tid + it * 128, vi = elem >> 6, r = elem & 63;
            const int64_t off = static_cast<int64_t>(vi) * 128 + (kb + r);
            const float sv = state_to_f32(sp[off]); if (pp != nullptr) dot = fmaf(sv, state_to_f32(pp[off]), dot);
            const int vh = vi >> 6, vc = vi & 63, sw = (vc >> 3) ^ (r & 7);
            (vh == 0 ? dst0 : dst1)[r * 64 + sw * 8 + (vc & 7)] = __float2bfloat16_rn(sv);
        }
    }
    return dot;
}
template <typename TState, bool STATE_V_FIRST, bool HAS_DW>
__global__ __launch_bounds__(128, 2) void sm90_chunk_bwd_dqkwg_kernel(const __nv_bfloat16* __restrict__ qp, const
        __nv_bfloat16* __restrict__ kp, const __nv_bfloat16* __restrict__ vp, const __nv_bfloat16* __restrict__ dop,
        const __nv_bfloat16* __restrict__ dvp, const float* __restrict__ gp, const TState* __restrict__ hp, const
        TState* __restrict__ dhp, const int32_t* __restrict__ cs, const int32_t* __restrict__ cl, __nv_bfloat16*
        __restrict__ dqo, __nv_bfloat16* __restrict__ dko, __nv_bfloat16* __restrict__ dwo, float* __restrict__ dgo,
        int64_t H, int64_t HV, int64_t grp, float sc) {
    extern __shared__ __align__(1024) uint8_t sr[];
    __nv_bfloat16 *s_do0 = reinterpret_cast<__nv_bfloat16*>(sr), *s_do1 = reinterpret_cast<__nv_bfloat16*>(sr+8192),
            *s_v0 = reinterpret_cast<__nv_bfloat16*>(sr+16384), *s_v1 = reinterpret_cast<__nv_bfloat16*>(sr+24576),
            *s_dv0 = reinterpret_cast<__nv_bfloat16*>(sr+32768), *s_dv1 = reinterpret_cast<__nv_bfloat16*>(sr+40960),
            *s_S = reinterpret_cast<__nv_bfloat16*>(sr+49152), *s_St = reinterpret_cast<__nv_bfloat16*>(sr+57344), *s_q
            = reinterpret_cast<__nv_bfloat16*>(sr+65536), *s_k = reinterpret_cast<__nv_bfloat16*>(sr+73728), *s_h0 =
            reinterpret_cast<__nv_bfloat16*>(sr+81920), *s_h1 = reinterpret_cast<__nv_bfloat16*>(sr+90112);
    float *s_g = reinterpret_cast<float*>(sr+98304), *s_red = reinterpret_cast<float*>(sr+98560);
    const int tid = static_cast<int>(threadIdx.x), vl = static_cast<int>(cl[blockIdx.x]); if (vl <= 0) return;
    const int64_t c = blockIdx.x, hv = blockIdx.y, kh_i = hv / grp, st = cs[c], sh = H * 128, shv = HV * 128, soff = (c
            * HV + hv) * 16384;
    const int last = vl - 1;
    const __nv_bfloat16 *qc = qp + st*sh + kh_i*128, *kc = kp + st*sh + kh_i*128, *vc = vp + st*shv + hv*128, *doc =
            dop + st*shv + hv*128, *dvc = HAS_DW ? (dvp + st*shv + hv*128) : nullptr;
    __nv_bfloat16 *dqc = dqo + st*shv + hv*128, *dkc = dko + st*shv + hv*128, *dwc = HAS_DW ? (dwo + st*shv + hv*128) :
            nullptr;
    const TState *hc = hp + soff, *dhc = dhp + soff;
    if (tid < 64) s_g[tid] = (tid < vl) ? gp[(st + tid) * HV + hv] : 0.0f;
    load_tile_64x64_cpasync(s_do0, doc, shv, 0, vl, tid); load_tile_64x64_cpasync(s_do1, doc, shv, 64, vl, tid);
    load_tile_64x64_cpasync(s_v0, vc, shv, 0, vl, tid); load_tile_64x64_cpasync(s_v1, vc, shv, 64, vl, tid);
    if constexpr (HAS_DW) {
        load_tile_64x64_cpasync(s_dv0, dvc, shv, 0, vl, tid);
        load_tile_64x64_cpasync(s_dv1, dvc, shv, 64, vl, tid);
    }
    cp_async_commit_wait(); fence_proxy_async_shared_cta(); __syncthreads();
    const int wid = tid >> 5, lane = tid & 31, gid = lane >> 2, tg = lane & 3, r0 = wid * 16 + gid, r1 = r0 + 8;
    const float gl = s_g[last], gr0 = (r0 < vl) ? s_g[r0] : 0.0f, gr1 = (r1 < vl) ? s_g[r1] : 0.0f;
    const float eq0 = (r0 < vl) ? (exp2f(gr0) * sc) : 0.0f, eq1 = (r1 < vl) ? (exp2f(gr1) * sc) : 0.0f, ek0 = (r0 < vl)
            ? exp2f(gl - gr0) : 0.0f, ek1 = (r1 < vl) ? exp2f(gl - gr1) : 0.0f;
    Acc32 acc; acc_zero(acc); gemm_64x64x128_nt(acc, s_do0, s_do1, s_v0, s_v1);
#define STORE_S_GRP(NG, A0, A1, A2, A3) do { const int c0=(NG)*8+tg*2, c1=c0+1; const float gc0=s_g[c0], gc1=s_g[c1]; \
    const __nv_bfloat16 b00=__float2bfloat16_rn((r0<vl&&c0<=r0)?((A0)*exp2f(gr0-gc0)*sc):0.0f), b01=__float2bfloat16_rn((r0<vl&&c1<=r0)?((A1)*exp2f(gr0-gc1)*sc):0.0f), b10=__float2bfloat16_rn((r1<vl&&c0<=r1)?((A2)*exp2f(gr1-gc0)*sc):0.0f), b11=__float2bfloat16_rn((r1<vl&&c1<=r1)?((A3)*exp2f(gr1-gc1)*sc):0.0f); \
    const int sw0=(c0>>3)^(r0&7), sw1=(c0>>3)^(r1&7), ci=c0&7; *reinterpret_cast<__nv_bfloat162*>(s_S+r0*64+sw0*8+ci)=__halves2bfloat162(b00,b01); *reinterpret_cast<__nv_bfloat162*>(s_S+r1*64+sw1*8+ci)=__halves2bfloat162(b10,b11); \
    s_St[c0*64+((r0>>3)^(c0&7))*8+(r0&7)]=b00; s_St[c1*64+((r0>>3)^(c1&7))*8+(r0&7)]=b01; s_St[c0*64+((r1>>3)^(c0&7))*8+(r1&7)]=b10; s_St[c1*64+((r1>>3)^(c1&7))*8+(r1&7)]=b11; } while(0)
    FOR_EACH_ACC_GRP(acc, STORE_S_GRP);
#undef STORE_S_GRP
    float dgq0=0.0f, dgq1=0.0f, dgk0=0.0f, dgk1=0.0f, dgls=0.0f, dgld=0.0f;
#pragma unroll 1
    for (int kh = 0; kh < 2; ++kh) {
        const int ko = kh * 64;
        load_tile_64x64_cpasync(s_q, qc, sh, ko, vl, tid); load_tile_64x64_cpasync(s_k, kc, sh, ko, vl, tid);
        dgls += load_state_half_64x128<TState, STATE_V_FIRST>(s_h0, s_h1, hc, dhc, kh, tid);
        cp_async_commit_wait();
        fence_proxy_async_shared_cta();
        __syncthreads();
        gemm_64x64x128_nt(acc, s_do0, s_do1, s_h0, s_h1);
#define SC_Q(NG,A0,A1,A2,A3) do { (A0)*=eq0; (A1)*=eq0; (A2)*=eq1; (A3)*=eq1; } while(0)
        FOR_EACH_ACC_GRP(acc, SC_Q);
#undef SC_Q
        gemm_64x64x64_acc_mn(acc, s_S, s_k);
#define ST_DQ(NG,A0,A1,A2,A3) do { const int c0=(NG)*8+tg*2, sw0=(c0>>3)^(r0&7), sw1=(c0>>3)^(r1&7), ci=c0&7; \
    if (r0<vl) { const float2 qf=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_q+r0*64+sw0*8+ci)); dgq0=fmaf((A0),qf.x,fmaf((A1),qf.y,dgq0)); *reinterpret_cast<__nv_bfloat162*>(dqc+static_cast<int64_t>(r0)*shv+ko+c0)=__floats2bfloat162_rn((A0),(A1)); } \
    if (r1<vl) { const float2 qf=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_q+r1*64+sw1*8+ci)); dgq1=fmaf((A2),qf.x,fmaf((A3),qf.y,dgq1)); *reinterpret_cast<__nv_bfloat162*>(dqc+static_cast<int64_t>(r1)*shv+ko+c0)=__floats2bfloat162_rn((A2),(A3)); } } while(0)
        FOR_EACH_ACC_GRP(acc, ST_DQ);
#undef ST_DQ
        if constexpr (HAS_DW) {
            gemm_64x64x128_nt(acc, s_dv0, s_dv1, s_h0, s_h1);
#define ST_DW(NG,A0,A1,A2,A3) do { const int c0=(NG)*8+tg*2; \
    if (r0<vl) *reinterpret_cast<__nv_bfloat162*>(dwc+static_cast<int64_t>(r0)*shv+ko+c0)=__floats2bfloat162_rn(-(A0),-(A1)); \
    if (r1<vl) *reinterpret_cast<__nv_bfloat162*>(dwc+static_cast<int64_t>(r1)*shv+ko+c0)=__floats2bfloat162_rn(-(A2),-(A3)); } while(0)
            FOR_EACH_ACC_GRP(acc, ST_DW);
#undef ST_DW
        }
        __syncthreads();
        load_state_half_64x128<TState, STATE_V_FIRST>(s_h0, s_h1, dhc, nullptr, kh, tid);
        fence_proxy_async_shared_cta();
        __syncthreads();
        gemm_64x64x128_nt(acc, s_v0, s_v1, s_h0, s_h1);
#define SC_K(NG,A0,A1,A2,A3) do { const int c0=(NG)*8+tg*2, sw0=(c0>>3)^(r0&7), sw1=(c0>>3)^(r1&7), ci=c0&7; (A0)*=ek0;(A1)*=ek0;(A2)*=ek1;(A3)*=ek1; \
    if (r0<vl) { const float2 kf=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_k+r0*64+sw0*8+ci)); dgld=fmaf((A0),kf.x,fmaf((A1),kf.y,dgld)); } \
    if (r1<vl) { const float2 kf=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_k+r1*64+sw1*8+ci)); dgld=fmaf((A2),kf.x,fmaf((A3),kf.y,dgld)); } } while(0)
        FOR_EACH_ACC_GRP(acc, SC_K);
#undef SC_K
        gemm_64x64x64_acc_mn(acc, s_St, s_q);
#define ST_DK(NG,A0,A1,A2,A3) do { const int c0=(NG)*8+tg*2, sw0=(c0>>3)^(r0&7), sw1=(c0>>3)^(r1&7), ci=c0&7; \
    if (r0<vl) { const float2 kf=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_k+r0*64+sw0*8+ci)); dgk0=fmaf((A0),kf.x,fmaf((A1),kf.y,dgk0)); *reinterpret_cast<__nv_bfloat162*>(dkc+static_cast<int64_t>(r0)*shv+ko+c0)=__floats2bfloat162_rn((A0),(A1)); } \
    if (r1<vl) { const float2 kf=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_k+r1*64+sw1*8+ci)); dgk1=fmaf((A2),kf.x,fmaf((A3),kf.y,dgk1)); *reinterpret_cast<__nv_bfloat162*>(dkc+static_cast<int64_t>(r1)*shv+ko+c0)=__floats2bfloat162_rn((A2),(A3)); } } while(0)
        FOR_EACH_ACC_GRP(acc, ST_DK);
#undef ST_DK
        __syncthreads();
    }
    float dgl = dgls * exp2f(gl) + dgld;
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) dgl += __shfl_xor_sync(0xffffffffu, dgl, off);
    if (lane == 0) s_red[wid] = dgl; __syncthreads();
    const float dgl_tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    float dr0 = dgq0 - dgk0, dr1 = dgq1 - dgk1;
    dr0 += __shfl_xor_sync(0xffffffffu, dr0, 1); dr0 += __shfl_xor_sync(0xffffffffu, dr0, 2);
    dr1 += __shfl_xor_sync(0xffffffffu, dr1, 1); dr1 += __shfl_xor_sync(0xffffffffu, dr1, 2);
    if (tg == 0) {
        if (r0 < vl) dgo[(st + r0) * HV + hv] = dr0 + (r0 == last ? dgl_tot : 0.0f);
        if (r1 < vl) dgo[(st + r1) * HV + hv] = dr1 + (r1 == last ? dgl_tot : 0.0f);
    }
}
template <typename TState, bool STATE_V_FIRST, bool HAS_DW>
void launch_gdn_bwd_impl(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor d_o,
        c10::optional<torch::Tensor> dv_opt, torch::Tensor g, torch::Tensor h, torch::Tensor dh, torch::Tensor
        c_starts, torch::Tensor c_lens, torch::Tensor dq, torch::Tensor dk, c10::optional<torch::Tensor> dw_opt,
        torch::Tensor dg, int64_t H, int64_t HV, int64_t group, float scale) {
    constexpr int SMEM_BYTES = 99328; static uint32_t attr_mask = 0u;
    auto* fn = sm90_chunk_bwd_dqkwg_kernel<TState, STATE_V_FIRST, HAS_DW>;
    const uint32_t dbit = 1u << (static_cast<uint32_t>(q.device().index()) & 31u);
    if (!(attr_mask & dbit)) {
        TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES) == cudaSuccess,
                "cudaFuncSetAttribute failed");
        attr_mask |= dbit;
    }
    const dim3 grid(static_cast<unsigned int>(c_starts.size(0)), static_cast<unsigned int>(HV), 1);
    fn<<<grid, 128, SMEM_BYTES, at::cuda::getCurrentCUDAStream(q.device().index())>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()), reinterpret_cast<const __nv_bfloat16*>(
                k.data_ptr<at::BFloat16>()), reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
                reinterpret_cast<const __nv_bfloat16*>(d_o.data_ptr<at::BFloat16>()),
        HAS_DW ? reinterpret_cast<const __nv_bfloat16*>(dv_opt->data_ptr<at::BFloat16>()) : nullptr,
                g.data_ptr<float>(), reinterpret_cast<const TState*>(h.data_ptr()), reinterpret_cast<const TState*>(
                dh.data_ptr()), c_starts.data_ptr<int32_t>(), c_lens.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(dq.data_ptr<at::BFloat16>()), reinterpret_cast<__nv_bfloat16*>(
                dk.data_ptr<at::BFloat16>()), HAS_DW ? reinterpret_cast<__nv_bfloat16*>(
                dw_opt->data_ptr<at::BFloat16>()) : nullptr, dg.data_ptr<float>(), H, HV, group, scale);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace
std::vector<torch::Tensor> sm90_chunk_bwd_dqkwg_cuda(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor
        d_o, c10::optional<torch::Tensor> dv_opt, torch::Tensor g, torch::Tensor h, torch::Tensor dh, torch::Tensor
        c_starts, torch::Tensor c_lens, int64_t H, int64_t HV, float scale, bool state_v_first, bool zero_out) {
    const at::cuda::CUDAGuard guard(q.device()); const int64_t N = q.size(0), group = HV / H;
    const bool has_dw = dv_opt.has_value() && dv_opt->defined();
    auto dq = zero_out ? torch::zeros({N, HV, 128}, q.options()) : torch::empty({N, HV, 128}, q.options());
    auto dk = zero_out ? torch::zeros({N, HV, 128}, k.options()) : torch::empty({N, HV, 128}, k.options());
    auto dw = has_dw ? (zero_out ? torch::zeros({N, HV, 128}, q.options()) : torch::empty({N, HV, 128}, q.options())) :
            torch::Tensor();
    auto dg = zero_out ? torch::zeros({N, HV}, g.options().dtype(torch::kFloat32)) : torch::empty({N, HV}, g.options(
            ).dtype(torch::kFloat32));
    if (c_starts.size(0) == 0 || N == 0) return {dq, dk, dw, dg};
    const bool state_bf16 = (h.scalar_type() == at::kBFloat16);
    TORCH_CHECK(h.scalar_type() == dh.scalar_type() && (state_bf16 || h.scalar_type() == at::kFloat),
            "h/dh dtype mismatch");
#define LGDN(TS, VF, DW) launch_gdn_bwd_impl<TS, VF, DW>(q, k, v, d_o, dv_opt, g, h, dh, c_starts, c_lens, dq, dk, dw, dg, H, HV, group, scale); break
    switch ((state_bf16 ? 4 : 0) | (state_v_first ? 2 : 0) | (has_dw ? 1 : 0)) {
        case 0: LGDN(float,false,false);
        case 1: LGDN(float,false,true);
        case 2: LGDN(float,true,false);
        case 3: LGDN(float,true,true);
        case 4: LGDN(__nv_bfloat16,false,false);
        case 5: LGDN(__nv_bfloat16,false,true);
        case 6: LGDN(__nv_bfloat16,true,false);
        case 7: LGDN(__nv_bfloat16,true,true);
    }
#undef LGDN
    return {dq, dk, dw, dg};
}
"""

_CPP_SRC = """
#include <torch/extension.h>
std::vector<torch::Tensor> sm90_chunk_bwd_dqkwg_cuda(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor d_o, c10::optional<torch::Tensor> dv_opt, torch::Tensor g, torch::Tensor h, torch::Tensor dh, torch::Tensor c_starts, torch::Tensor c_lens, int64_t H, int64_t HV, float scale, bool state_v_first, bool zero_out);
"""


def _current_cuda_capability() -> tuple[int, int]:
    return torch.cuda.get_device_capability(torch.device("cuda", torch.cuda.current_device()))


def _log_not_hopper_once() -> None:
    """Say once, at INFO, that this kernel is off here and why, since the caller then falls back silently."""
    global _logged_not_hopper
    if _logged_not_hopper:
        return
    _logged_not_hopper = True
    if torch.cuda.is_available():
        major, minor = _current_cuda_capability()
        why = f"the GPU has compute capability {major}.{minor} and the kernel needs 9.x"
    else:
        why = "no CUDA device is available"
    logger.info(
        f"The Hopper SM90A gated-delta backward kernel is not in use ({why}); the torch backward runs instead."
    )


def get_gated_delta_ptx_ext():
    """Compile/load the pure SM90A WGMMA GatedDeltaNet backward extension (fcntl.flock + content-hashed). Returns None
    off Hopper; on Hopper a build or load failure raises."""
    global _gdn_ext
    if _gdn_ext is not None:
        return _gdn_ext
    if not torch.cuda.is_available() or _current_cuda_capability()[0] != 9:
        _log_not_hopper_once()
        return None
    with _gdn_lock:
        if _gdn_ext is not None:
            return _gdn_ext
        name = f"halo_gdn_sm90_ptx_ext_{hashlib.sha256((_CPP_SRC + _CUDA_SRC).encode()).hexdigest()[:12]}"
        root = Path(os.environ.get("TORCH_EXTENSIONS_DIR") or get_default_build_root())
        bdir = root / name
        bdir.mkdir(parents=True, exist_ok=True)
        with open(root / f"{name}.lock", "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                _gdn_ext = load_inline(
                    name=name,
                    cpp_sources=[_CPP_SRC],
                    cuda_sources=[_CUDA_SRC],
                    functions=["sm90_chunk_bwd_dqkwg_cuda"],
                    build_directory=str(bdir),
                    extra_cuda_cflags=[
                        "-O3",
                        "-std=c++17",
                        "--expt-relaxed-constexpr",
                        "-gencode=arch=compute_90a,code=sm_90a",
                    ],
                    with_cuda=True,
                    verbose=False,
                )
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
        return _gdn_ext


def _chunk_starts_and_lens(
    batch: int,
    length: int,
    chunk_size: int,
    cu_seqlens: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cu_seqlens is None:
        n_c = (length + chunk_size - 1) // chunk_size
        base = torch.arange(0, n_c * chunk_size, chunk_size, device=device, dtype=torch.int32)
        starts = (torch.arange(batch, device=device, dtype=torch.int32)[:, None] * length + base[None, :]).reshape(-1)
        return starts.contiguous(), (length - base).clamp(max=chunk_size).expand(batch, n_c).reshape(-1).contiguous()
    if chunk_indices is None:
        counts = (cu_seqlens[1:] - cu_seqlens[:-1] + chunk_size - 1) // chunk_size
        segments = torch.repeat_interleave(torch.arange(len(counts), device=device), counts)
        first = torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
        chunk_indices = torch.stack((segments, torch.arange(len(segments), device=device) - first), dim=1)
    seg, chk = chunk_indices[:, 0].long(), chunk_indices[:, 1].long()
    s_off = cu_seqlens[seg].long() + chk * chunk_size
    return s_off.to(torch.int32).contiguous(), (cu_seqlens[seg + 1].long() - s_off).clamp(min=0, max=chunk_size).to(
        torch.int32
    ).contiguous()


def try_sm90_ptx_chunk_bwd_dqkwg(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    w: torch.Tensor | None,
    g: torch.Tensor,
    dv: torch.Tensor | None,
    scale: float,
    state_v_first: bool,
    cu_seqlens: torch.LongTensor | None,
    chunk_size: int,
    chunk_indices: torch.LongTensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor] | None:
    """Fast SM90A WGMMA path for BT=64, K=128, V=128 BF16 GatedDeltaNet backward; returns None to fall back."""
    if (
        chunk_size != 64
        or not q.is_cuda
        or not all(t.dtype == torch.bfloat16 for t in (q, k, v, do))
        or k.shape[-1] != 128
        or v.shape[-1] != 128
        or h.dtype not in (torch.bfloat16, torch.float32)
        or dh.dtype not in (torch.bfloat16, torch.float32)
        or (w is not None and (dv is None or w.dtype != torch.bfloat16))
    ):
        return None
    ext = get_gated_delta_ptx_ext()
    batch, length, heads, key_dim = k.shape
    value_heads = v.shape[2]
    if ext is None or value_heads % heads != 0:
        return None
    group, n_tok = value_heads // heads, batch * length
    with torch.autocast(q.device.type, enabled=False):
        starts, lens = _chunk_starts_and_lens(batch, length, chunk_size, cu_seqlens, chunk_indices, q.device)
        st_dt = h.dtype if h.dtype == dh.dtype else torch.float32
        dq_hv, dk_hv, dw_hv, dg_f = ext.sm90_chunk_bwd_dqkwg_cuda(
            q.reshape(n_tok, heads, key_dim).contiguous(),
            k.reshape(n_tok, heads, key_dim).contiguous(),
            v.reshape(n_tok, value_heads, 128).contiguous(),
            do.reshape(n_tok, value_heads, 128).contiguous(),
            dv.reshape(n_tok, value_heads, 128).to(torch.bfloat16).contiguous()
            if (w is not None and dv is not None)
            else None,
            g.reshape(n_tok, value_heads).to(torch.float32).contiguous(),
            h.reshape(-1, value_heads, 128, 128).to(st_dt).contiguous(),
            dh.reshape(-1, value_heads, 128, 128).to(st_dt).contiguous(),
            starts,
            lens,
            heads,
            value_heads,
            float(scale),
            bool(state_v_first),
            bool(cu_seqlens is not None),
        )
        dq, dk = dq_hv.view(batch, length, value_heads, key_dim), dk_hv.view(batch, length, value_heads, key_dim)
        if group != 1:
            dq, dk = (
                dq.view(batch, length, heads, group, key_dim).sum(3),
                dk.view(batch, length, heads, group, key_dim).sum(3),
            )
    return (
        dq,
        dk,
        (None if w is None else dw_hv.view_as(w)),
        dg_f.to(torch.promote_types(g.dtype, torch.float32)).view_as(g),
    )
