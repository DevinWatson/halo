"""Hopper (sm_90a) unified raw CUDA C++ and inline PTX kernel engine for Inkling 2 and Inkling-2-Mini."""

from __future__ import annotations

import contextlib
import fcntl
import functools
import hashlib
import logging
import math
import threading
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import get_default_build_root, load_inline

from halo.hardware import device_headroom_bytes

try:
    from peft.tuners.lora.layer import Linear as PeftLoraLinear
except ImportError:
    PeftLoraLinear = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

_MAX_RES_BLOCKS, _MAX_RES_QUERIES = 16, 8
_ext_lock, _ext_mod = threading.Lock(), None
_BF_FP = (torch.bfloat16, torch.float32)
CUDA_NVCC_FLAGS = [
    "-O3",
    "-std=c++17",
    "-gencode=arch=compute_90a,code=sm_90a",
    "--expt-relaxed-constexpr",
    "--threads=8",
    "-Xptxas=-v",
]
_EXPORT_FUNCS = [
    "inkling2_rel_flash_fwd_cuda",
    "inkling2_rel_flash_bwd_cuda",
    "inkling2_sconv_fwd_cuda",
    "inkling2_sconv_bwd_cuda",
    "inkling2_dyn_sconv_fwd_cuda",
    "inkling2_dyn_sconv_bwd_cuda",
    "inkling2_l2_clip_fwd_cuda",
    "inkling2_l2_clip_bwd_cuda",
    "inkling2_sig_gate_mul_fwd_cuda",
    "inkling2_sig_gate_mul_bwd_cuda",
    "inkling2_adamw_bf16_sr_multi_cuda",
    "inkling2_block_attn_res_fwd_cuda",
    "inkling2_block_attn_res_bwd_cuda",
    "inkling2_moe_gather_permute_cuda",
    "inkling2_moe_gather_reduce_cuda",
    "inkling2_moe_unpermute_bwd_cuda",
    "inkling2_softcap_swiglu_fwd_cuda",
    "inkling2_softcap_swiglu_bwd_cuda",
    "inkling2_dual_rmsnorm_concat_fwd_cuda",
    "inkling2_dual_rmsnorm_concat_bwd_cuda",
    "inkling2_message_gate_combine_fwd_cuda",
    "inkling2_message_gate_combine_bwd_cuda",
    "inkling2_router_topk128_fwd_cuda",
    "inkling2_router_topk128_bwd_cuda",
    "inkling2_route_sort_fwd_cuda",
    "inkling2_route_sort_bwd_cuda",
    "inkling2_split_bf16_cuda",
    "rmsnorm_fwd_cuda",
    "rmsnorm_bwd_cuda",
    "rowwise_softcap_ce_inplace_cuda",
]

INKLING2_SM90_CPP_SOURCE = r"""
#include <torch/extension.h>
#include <vector>
using T=torch::Tensor; using TV=std::vector<T>;
TV inkling2_rel_flash_fwd_cuda(T q,T k,T v,T b,T sk,T f,T vk,bool p,double s2);
TV inkling2_rel_flash_bwd_cuda(T q,T k,T v,T b,T sk,T f,T vk,T o,T l2,T do_,bool p,bool w,int64_t ws,bool ndb,bool nr,
        double s,double s2);
T inkling2_sconv_fwd_cuda(T x,T w,T b,T pos,bool hb,bool hp,double isc);
TV inkling2_sconv_bwd_cuda(T dy,T x,T w,T pos,bool hb,bool hp,double isc,bool ndw,bool ndb);
T inkling2_dyn_sconv_fwd_cuda(T x,T sw,T dw,T pos,int64_t nh,bool hp,double isc);
TV inkling2_dyn_sconv_bwd_cuda(T dy,T x,T sw,T dw,T pos,int64_t nh,bool hp,double isc,bool ndx,bool nds,bool ndd);
TV inkling2_l2_clip_fwd_cuda(T x,c10::optional<T> w,int64_t H,int64_t S,bool hi,int64_t mode,double thr,double scl);
T inkling2_l2_clip_bwd_cuda(T dy,T x,c10::optional<T> w,T invn,int64_t H,int64_t S,bool hi,int64_t mode,double thr,
        double scl);
T inkling2_sig_gate_mul_fwd_cuda(T x,T g); TV inkling2_sig_gate_mul_bwd_cuda(T dy,T x,T g,bool ndx,bool ndg);
void inkling2_adamw_bf16_sr_multi_cuda(T meta,T hp,T fblk,c10::optional<T> gs,c10::optional<T> sk,int64_t nt,int64_t
        tb,bool gbf);
TV inkling2_block_attn_res_fwd_cuda(T bs,T ps,T q,T nw,bool hnw,double eps);
TV inkling2_block_attn_res_bwd_cuda(T bs,T ps,T q,T nw,T do_,T rs,T l2,T sc,bool hnw,bool ndb,bool ndp,bool ndq,bool
        ndnw);
T inkling2_moe_gather_permute_cuda(T tok,T idx);
T inkling2_moe_gather_reduce_cuda(T src,T w,T im,int64_t tk,bool hw);
TV inkling2_moe_unpermute_bwd_cuda(T go,T eo,T sw,T idx,bool ngw);
T inkling2_softcap_swiglu_fwd_cuda(T gu,double gc,double uc);
T inkling2_softcap_swiglu_bwd_cuda(T do_,T gu,double gc,double uc);
TV inkling2_dual_rmsnorm_concat_fwd_cuda(T h,T m,T w,bool hw,double eps,int64_t oc);
TV inkling2_dual_rmsnorm_concat_bwd_cuda(T do_,T h,T m,T w,T rh,T rm,bool hw,bool ndh,bool ndm,bool ndw,
        c10::optional<T> dho,c10::optional<T> dmo);
T inkling2_message_gate_combine_fwd_cuda(T h,T m,T fm);
TV inkling2_message_gate_combine_bwd_cuda(T do_,T h,T m,T fm,bool ndh,bool ndm,bool ndfm);
TV inkling2_router_topk128_fwd_cuda(T l,T b,bool hb,double rsc,double eps);
T inkling2_router_topk128_bwd_cuda(T gw,T idx,T sc,T wt,int64_t E,double rsc,double eps);
TV inkling2_route_sort_fwd_cuda(T e,T w,int64_t E); T inkling2_route_sort_bwd_cuda(T gsw,T d,int64_t nv);
TV inkling2_split_bf16_cuda(T src,std::vector<int64_t> dims);
TV rmsnorm_fwd_cuda(T x,c10::optional<T> w,double eps,double wo,bool mf);
TV rmsnorm_bwd_cuda(T dy,T x,c10::optional<T> w,T rs,double wo,bool ndw);
void rowwise_softcap_ce_inplace_cuda(T l,T y,T lo,c10::optional<T> rs,c10::optional<T> co,int64_t ign,int64_t ze,double
        sc,bool hsc,double lsc,bool hlsc,bool hrs,bool wg);
"""

INKLING2_SM90_CUDA_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <algorithm>
#include <type_traits>
#include <vector>
#define INK2_CK(call) do { cudaError_t _e=(call); TORCH_CHECK(_e==cudaSuccess,"CUDA: ",cudaGetErrorString(_e)); } while (0)
using BF16=__nv_bfloat16;
using BF16x2=__nv_bfloat162;
namespace {
    static constexpr float kLog2E=1.44269504088896340736f;
    inline int dev_sms(int dev){
        static int c[64]={0};
        int d=dev&63;
        if(c[d]<=0){
            int v=132;
            cudaDeviceGetAttribute(&v,cudaDevAttrMultiProcessorCount,dev);
            c[d]=v>0?v:132;
        }
        return c[d];
    }
    __device__ __forceinline__ float ptx_ex2(float x){
        float r;
        asm volatile("ex2.approx.ftz.f32 %0, %1;":"=f"(r):"f"(x));
        return r;
    }
__device__ __forceinline__ float ptx_rsqrt(float x){
    float r;
    asm volatile("rsqrt.approx.ftz.f32 %0, %1;":"=f"(r):"f"(x));
    return r;
}
__device__ __forceinline__ float ptx_rsqrt_p(float x){
    float r=ptx_rsqrt(x);
    return r*(1.5f-0.5f*x*r*r);
}
__device__ __forceinline__ float ptx_tanh(float x){
    float r;
    asm volatile("tanh.approx.f32 %0, %1;":"=f"(r):"f"(x));
    return r;
}
__device__ __forceinline__ float ptx_sig(float x){
    return __fdividef(1.0f,1.0f+ptx_ex2(-x*kLog2E));
}
__device__ __forceinline__ uint4 ptx_ldg128(const void* p){
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];":"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"l"(p));
    return v;
}
__device__ __forceinline__ void ptx_stg128(void* p,uint4 v){
    asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};"::"l"(p),"r"(v.x),"r"(v.y),"r"(v.z),"r"(v.w):"memory");
}
__device__ __forceinline__ float2 u32_bf2f(uint32_t p){
    return __bfloat1622float2(BF16x2(__ushort_as_bfloat16(p&0xFFFFu),__ushort_as_bfloat16(p>>16)));
}
__device__ __forceinline__ uint32_t f2bf_u32(float a,float b){
    BF16x2 v=__floats2bfloat162_rn(a,b);
    return static_cast<uint32_t>(__bfloat16_as_ushort(v.x))|(static_cast<uint32_t>(__bfloat16_as_ushort(v.y))<<16);
}
__device__ __forceinline__ float2 u32_fp2f(uint32_t p){
    return __half22float2(__half2(__ushort_as_half(p&0xFFFFu),__ushort_as_half(p>>16)));
}
__device__ __forceinline__ uint32_t f2fp_u32(float a,float b){
    __half2 v=__floats2half2_rn(a,b);
    return static_cast<uint32_t>(__half_as_ushort(v.x))|(static_cast<uint32_t>(__half_as_ushort(v.y))<<16);
}
template <typename T> __device__ __forceinline__ float to_f32(T v){
    return static_cast<float>(v);
}
template <> __device__ __forceinline__ float to_f32<BF16>(BF16 v){
    return __bfloat162float(v);
}
template <> __device__ __forceinline__ float to_f32<__half>(__half v){
    return __half2float(v);
}
template <typename T> __device__ __forceinline__ T from_f32(float v){
    return static_cast<T>(v);
}
template <> __device__ __forceinline__ BF16 from_f32<BF16>(float v){
    return __float2bfloat16_rn(v);
}
template <> __device__ __forceinline__ __half from_f32<__half>(float v){
    return __float2half_rn(v);
}
template <typename T> struct VecT;
template <> struct VecT<float> {
    static constexpr int VEC=4;
    __device__ __forceinline__ static float round_t(float v){
        return v;
    }
    __device__ __forceinline__ static void load128(const float* p,float o[4]){
        uint4 u=ptx_ldg128(p);
        o[0]=__uint_as_float(u.x);
        o[1]=__uint_as_float(u.y);
        o[2]=__uint_as_float(u.z);
        o[3]=__uint_as_float(u.w);
    }
    __device__ __forceinline__ static void store128(float* p,const float i[4]){
        ptx_stg128(p,make_uint4(__float_as_uint(i[0]),__float_as_uint(i[1]),__float_as_uint(i[2]),__float_as_uint(
                i[3])));
    }
};
template <> struct VecT<BF16> {
    static constexpr int VEC=8;
    __device__ __forceinline__ static float round_t(float v){
        return __bfloat162float(__float2bfloat16_rn(v));
    }
    __device__ __forceinline__ static void load128(const BF16* p,float o[8]){
        uint4 u=ptx_ldg128(p);
        float2 a=u32_bf2f(u.x),b=u32_bf2f(u.y),c=u32_bf2f(u.z),d=u32_bf2f(u.w);
        o[0]=a.x;
        o[1]=a.y;
        o[2]=b.x;
        o[3]=b.y;
        o[4]=c.x;
        o[5]=c.y;
        o[6]=d.x;
        o[7]=d.y;
    }
    __device__ __forceinline__ static void store128(BF16* p,const float i[8]){
        ptx_stg128(p,make_uint4(f2bf_u32(i[0],i[1]),f2bf_u32(i[2],i[3]),f2bf_u32(i[4],i[5]),f2bf_u32(i[6],i[7])));
    }
};
template <> struct VecT<__half> {
    static constexpr int VEC=8;
    __device__ __forceinline__ static float round_t(float v){
        return __half2float(__float2half_rn(v));
    }
    __device__ __forceinline__ static void load128(const __half* p,float o[8]){
        uint4 u=ptx_ldg128(p);
        float2 a=u32_fp2f(u.x),b=u32_fp2f(u.y),c=u32_fp2f(u.z),d=u32_fp2f(u.w);
        o[0]=a.x;
        o[1]=a.y;
        o[2]=b.x;
        o[3]=b.y;
        o[4]=c.x;
        o[5]=c.y;
        o[6]=d.x;
        o[7]=d.y;
    }
    __device__ __forceinline__ static void store128(__half* p,const float i[8]){
        ptx_stg128(p,make_uint4(f2fp_u32(i[0],i[1]),f2fp_u32(i[2],i[3]),f2fp_u32(i[4],i[5]),f2fp_u32(i[6],i[7])));
    }
};
template <typename T> __device__ __forceinline__ void load8_f32(const T* p,int d8,float o[8]){
    if constexpr(std::is_same<T,BF16>::value)VecT<BF16>::load128(p+(d8<<3),o);
    else{
        VecT<float>::load128(p+(d8<<3),o);
        VecT<float>::load128(p+(d8<<3)+4,o+4);
    }
}
template <typename T> __device__ __forceinline__ void store8_f32(T* p,int d8,const float i[8]){
    if constexpr(std::is_same<T,BF16>::value)VecT<BF16>::store128(p+(d8<<3),i);
    else{
        VecT<float>::store128(p+(d8<<3),i);
        VecT<float>::store128(p+(d8<<3)+4,i+4);
    }
}
template <typename T> __device__ __forceinline__ void load4_f32(const T* p,int64_t i4,float& a,float& b,float& c,float&
        d){
    if constexpr(std::is_same<T,float>::value){
        uint4 u=ptx_ldg128(p+(i4<<2));
        a=__uint_as_float(u.x);
        b=__uint_as_float(u.y);
        c=__uint_as_float(u.z);
        d=__uint_as_float(u.w);
    }
    else{
        uint2 u=reinterpret_cast<const uint2*>(p)[i4];
        float2 f0=u32_bf2f(u.x),f1=u32_bf2f(u.y);
        a=f0.x;
        b=f0.y;
        c=f1.x;
        d=f1.y;
    }
}
template <typename T> __device__ __forceinline__ void store4_f32(T* p,int64_t i4,float a,float b,float c,float d){
    if constexpr(std::is_same<T,float>::value)ptx_stg128(p+(i4<<2),make_uint4(__float_as_uint(a),__float_as_uint(b),
            __float_as_uint(c),__float_as_uint(d)));
    else reinterpret_cast<uint2*>(p)[i4]=make_uint2(f2bf_u32(a,b),f2bf_u32(c,d));
}
template <typename W_T,int VEC> __device__ __forceinline__ void load_w_vec(const W_T* W,int64_t c,float o[VEC]){
    if constexpr(std::is_same<W_T,float>::value){
        VecT<float>::load128(W+c,o);
        if constexpr(VEC==8)VecT<float>::load128(W+c+4,o+4);
    }
    else if constexpr(VEC==8)VecT<W_T>::load128(W+c,o);
    else{
        uint2 u=*reinterpret_cast<const uint2*>(W+c);
        float2 f0=std::is_same<W_T,BF16>::value?u32_bf2f(u.x):u32_fp2f(u.x),f1=std::is_same<W_T,BF16>::value?u32_bf2f(
                u.y):u32_fp2f(u.y);
        o[0]=f0.x;
        o[1]=f0.y;
        o[2]=f1.x;
        o[3]=f1.y;
    }
}
__device__ __forceinline__ float quad_max(float v){
    v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,1));
    return fmaxf(v,__shfl_xor_sync(0xffffffffu,v,2));
}
__device__ __forceinline__ float quad_sum(float v){
    v+=__shfl_xor_sync(0xffffffffu,v,1);
    return v+__shfl_xor_sync(0xffffffffu,v,2);
}
__device__ __forceinline__ float warp_sum(float v){
    v+=__shfl_xor_sync(0xffffffffu,v,16);
    v+=__shfl_xor_sync(0xffffffffu,v,8);
    v+=__shfl_xor_sync(0xffffffffu,v,4);
    v+=__shfl_xor_sync(0xffffffffu,v,2);
    return v+__shfl_xor_sync(0xffffffffu,v,1);
}
__device__ __forceinline__ float warp_max(float v){
    v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,16));
    v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,8));
    v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,4));
    v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,2));
    return fmaxf(v,__shfl_xor_sync(0xffffffffu,v,1));
}
template <int NW> __device__ __forceinline__ float blk_sum(float v,float s[NW]){
    int l=threadIdx.x&31,w=threadIdx.x>>5;
    v=warp_sum(v);
    if(l==0)s[w]=v;
    __syncthreads();
    if(threadIdx.x==0){
        float t=0;
        for(int i=0;i<NW;++i)t+=s[i];
        s[0]=t;
    }
    __syncthreads();
    float r=s[0];
    __syncthreads();
    return r;
}
template <int NW> __device__ __forceinline__ float blk_max(float v,float s[NW]){
    int l=threadIdx.x&31,w=threadIdx.x>>5;
    v=warp_max(v);
    if(l==0)s[w]=v;
    __syncthreads();
    if(threadIdx.x==0){
        float t=s[0];
        for(int i=1;i<NW;++i)t=fmaxf(t,s[i]);
        s[0]=t;
    }
    __syncthreads();
    float r=s[0];
    __syncthreads();
    return r;
}
// --- Hopper sm_90a cp.async & WGMMA ---
__device__ __forceinline__ void cp_async16(void* s,const void* g,int n){
    uint32_t a=static_cast<uint32_t>(__cvta_generic_to_shared(s));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"::"r"(a),"l"(g),"r"(n):"memory");
}
__device__ __forceinline__ void cp_commit(){
    asm volatile("cp.async.commit_group;\n":::"memory");
}
template <int N> __device__ __forceinline__ void cp_wait(){
    asm volatile("cp.async.wait_group %0;\n"::"n"(N):"memory");
}
__device__ __forceinline__ uint64_t desc128(const void* p){
    return static_cast<uint64_t>((static_cast<uint32_t>(__cvta_generic_to_shared(p))&0x3FFFFu)>>4)|(1ULL<<16)|(
            64ULL<<32)|(1ULL<<62);
}
__device__ __forceinline__ uint64_t desc128_n(const void* p){
    return static_cast<uint64_t>((static_cast<uint32_t>(__cvta_generic_to_shared(p))&0x3FFFFu)>>4)|(512ULL<<16)|(
            64ULL<<32)|(1ULL<<62);
}
__device__ __forceinline__ void wg_fence(){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.fence.sync.aligned;\n":::"memory");
#endif
}
__device__ __forceinline__ void wg_commit(){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.commit_group.sync.aligned;\n":::"memory");
#endif
}
template <int N> __device__ __forceinline__ void wg_wait(){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.wait_group.sync.aligned %0;\n"::"n"(N):"memory");
#endif
}
__device__ __forceinline__ void fence_proxy_async_shared_cta(){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("fence.proxy.async.shared::cta;\n":::"memory");
#endif
}
template <int SD> __device__ __forceinline__ void wg_ss(float d[32],uint64_t da,uint64_t db){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm
            volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, %34, 1, 1, 0, 0;\n":"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]):"l"(da),"l"(db),"n"(SD):"memory");
#endif
}
template <int SD> __device__ __forceinline__ void wg_rs(float d0[32],float d1[32],const uint32_t a[4],uint64_t db){
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm
            volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, %69, 1, 1, 1;\n":"+f"(d0[0]),"+f"(d0[1]),"+f"(d0[2]),"+f"(d0[3]),"+f"(d0[4]),"+f"(d0[5]),"+f"(d0[6]),"+f"(d0[7]),"+f"(d0[8]),"+f"(d0[9]),"+f"(d0[10]),"+f"(d0[11]),"+f"(d0[12]),"+f"(d0[13]),"+f"(d0[14]),"+f"(d0[15]),"+f"(d0[16]),"+f"(d0[17]),"+f"(d0[18]),"+f"(d0[19]),"+f"(d0[20]),"+f"(d0[21]),"+f"(d0[22]),"+f"(d0[23]),"+f"(d0[24]),"+f"(d0[25]),"+f"(d0[26]),"+f"(d0[27]),"+f"(d0[28]),"+f"(d0[29]),"+f"(d0[30]),"+f"(d0[31]),"+f"(d1[0]),"+f"(d1[1]),"+f"(d1[2]),"+f"(d1[3]),"+f"(d1[4]),"+f"(d1[5]),"+f"(d1[6]),"+f"(d1[7]),"+f"(d1[8]),"+f"(d1[9]),"+f"(d1[10]),"+f"(d1[11]),"+f"(d1[12]),"+f"(d1[13]),"+f"(d1[14]),"+f"(d1[15]),"+f"(d1[16]),"+f"(d1[17]),"+f"(d1[18]),"+f"(d1[19]),"+f"(d1[20]),"+f"(d1[21]),"+f"(d1[22]),"+f"(d1[23]),"+f"(d1[24]),"+f"(d1[25]),"+f"(d1[26]),"+f"(d1[27]),"+f"(d1[28]),"+f"(d1[29]),"+f"(d1[30]),"+f"(d1[31]):"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"l"(db),"n"(SD):"memory");
#endif
}
__device__ __forceinline__ void cp_tile_64x128(uint8_t* dst,const BF16* g,int64_t rstr,int r0,int S,int tid){
int c16=tid&15,pan=c16>>3,ch=c16&7,dc=c16<<3,ri=tid>>4;
uint8_t* pp=dst+pan*8192;
#pragma unroll
    for(int it=0;it<8;++it){
        int r=ri+(it<<3),gr=r0+r;
        bool ok=(gr<S);
        cp_async16(pp+r*128+((ch^(r&7))<<4),ok?(g+static_cast<int64_t>(gr)*rstr+dc):g,ok?16:0);
    }
    }
    __device__ __forceinline__ void wg_nt(float acc[32],const uint8_t* sa,const uint8_t* sb){
    uint64_t da0=desc128(sa),db0=desc128(sb),da1=desc128(sa+8192),db1=desc128(sb+8192);
    wg_fence();
    wg_ss<0>(acc,da0,db0);
    wg_ss<1>(acc,da0+2,db0+2);
    wg_ss<1>(acc,da0+4,db0+4);
    wg_ss<1>(acc,da0+6,db0+6);
    wg_ss<1>(acc,da1,db1);
    wg_ss<1>(acc,da1+2,db1+2);
    wg_ss<1>(acc,da1+4,db1+4);
    wg_ss<1>(acc,da1+6,db1+6);
    wg_commit();
    }
    __device__ __forceinline__ void wg_tn(float o0[32],float o1[32],const float p[32],const uint8_t* sv){
    uint64_t dv=desc128_n(sv);
    wg_fence();
#pragma unroll
    for(int ks=0;ks<4;++ks){
        int b0=ks*2,b1=b0+1;
        uint32_t ar[4]={f2bf_u32(p[b0*4],p[b0*4+1]),f2bf_u32(p[b0*4+2],p[b0*4+3]),f2bf_u32(p[b1*4],p[b1*4+1]),
                f2bf_u32(p[b1*4+2],p[b1*4+3])};
        wg_rs<1>(o0,o1,ar,dv+static_cast<uint64_t>(ks*128));
    }
    wg_commit();
    }
__device__ __forceinline__ void load_rel_bias_64x64(BF16* sB,const BF16* bh,int64_t sbs,int m0,int n0,int S,int E,int
        wid,int lid){
#pragma unroll 4
    for(int ri=0;ri<16;++ri){
        int rb=wid+(ri<<2),gm=m0+rb,c0=lid,c1=lid+32;
        BF16 v0=__float2bfloat16(0.0f),v1=__float2bfloat16(0.0f);
        if(gm<S){
            const BF16* br=bh+static_cast<int64_t>(gm)*sbs;
            int d0=gm-(n0+c0),d1=gm-(n0+c1);
            if(n0+c0<S&&d0>=0&&d0<E)v0=br[d0];
            if(n0+c1<S&&d1>=0&&d1<E)v1=br[d1];
        }
        sB[rb*72+c0]=v0;
        sB[rb*72+c1]=v1;
    }
    }
__device__ __forceinline__ void cp_rel_bias_64x72(BF16* sB,const BF16* bh,int64_t sbs,int m0,int n0,int S,int E,int
        tid){
#pragma unroll
    for(int it=0;it<5;++it){
        int idx=tid+(it<<7);
        if(idx<576){
            int rb=idx/9,k=idx-rb*9,gm=m0+rb,dc=((gm-n0-63)&~7)+(k<<3);
            bool ok=(gm<S)&&(dc>=0)&&(dc+8<=E);
            cp_async16(sB+rb*72+(k<<3),ok?(bh+static_cast<int64_t>(gm)*sbs+dc):bh,ok?16:0);
        }
    }
    }
__device__ __forceinline__ void store_tile_64x128(BF16* sO,const float o0[32],const float o1[32],float sc0,float sc1,
        int r0,int r1,int tg,BF16* gd,int64_t gstr,int g0,int S,int tid){
#pragma unroll
    for(int nb=0;nb<8;++nb){
        int c0=(nb<<3)+(tg<<1);
        *reinterpret_cast<BF16x2*>(sO+r0*136+c0)=__floats2bfloat162_rn(o0[nb*4]*sc0,o0[nb*4+1]*sc0);
        *reinterpret_cast<BF16x2*>(sO+r1*136+c0)=__floats2bfloat162_rn(o0[nb*4+2]*sc1,o0[nb*4+3]*sc1);
        *reinterpret_cast<BF16x2*>(sO+r0*136+64+c0)=__floats2bfloat162_rn(o1[nb*4]*sc0,o1[nb*4+1]*sc0);
        *reinterpret_cast<BF16x2*>(sO+r1*136+64+c0)=__floats2bfloat162_rn(o1[nb*4+2]*sc1,o1[nb*4+3]*sc1);
    }
    __syncthreads();int c16=tid&15,ri=tid>>4;
#pragma unroll
    for(int it=0;it<8;++it){
        int r=ri+(it<<3),gm=g0+r;
        if(gm<S)reinterpret_cast<uint4*>(gd+static_cast<int64_t>(gm)*gstr)[c16]=reinterpret_cast<const uint4*>(
                sO+r*136)[c16];
    }
    }
// --- 1) Inkling2 Relative-Bias + Dynamic-Sink FlashAttention (2 CTAs/SM, WGMMA) ---
__global__ void __launch_bounds__(128, 2)
inkling2_rel_flash_fwd_sm90_kernel(const BF16* __restrict__ Q,const BF16* __restrict__ K,const BF16* __restrict__ V,
        const BF16* __restrict__ Bias,const BF16* __restrict__ Sink,const int32_t* __restrict__ First,const int32_t*
        __restrict__ ValidKV,BF16* __restrict__ Out,float* __restrict__ LSE2,int64_t sqb,int64_t sqh,int64_t sqs,
        int64_t skb,int64_t skh,int64_t sks,int64_t svb,int64_t svh,int64_t svs,int64_t sbb,int64_t sbh,int64_t sbs,
        int64_t ssb,int64_t ssh,int64_t sss,int64_t sfb,int64_t svkb,int64_t sob,int64_t sos,int64_t soh,int64_t slb,
        int64_t slh,int S,int H_Q,int GQA,int E,float sc2,int pad) {
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t *sQ=smem,*sK0=smem+16384,*sK1=smem+32768,*sV0=smem+49152,*sV1=smem+65536;
    BF16 *sB0=reinterpret_cast<BF16*>(smem+81920),*sB1=reinterpret_cast<BF16*>(smem+91136);
    int32_t *sF=reinterpret_cast<int32_t*>(smem+100352),*sVkv0=reinterpret_cast<int32_t*>(smem+100864),
            *sVkv1=reinterpret_cast<int32_t*>(smem+101120);
    float* sSk=reinterpret_cast<float*>(smem+100608);
    const int tid=threadIdx.x,wid=tid>>5,lid=tid&31,gid=lid>>2,tg=lid&3,r0=(wid<<4)+gid,r1=r0+8,m0=(static_cast<int>(
            gridDim.x-1)-static_cast<int>(blockIdx.x))*64;
    const int64_t pbh=blockIdx.y,b=pbh/H_Q,hq=pbh%H_Q,hkv=hq/GQA;
    const BF16 *qh=Q+b*sqb+hq*sqh,*kh=K+b*skb+hkv*skh,*vh=V+b*svb+hkv*svh,*bh=Bias+b*sbb+hq*sbh,*sh=Sink+b*ssb+hq*ssh;
    const int32_t *fb=First+b*sfb,*vb=ValidKV+b*svkb;
    bool bcp=((E&7)==0)&&((sbs&7)==0)&&((reinterpret_cast<uintptr_t>(bh)&15u)==0u);
    cp_tile_64x128(sQ,qh,sqs,m0,S,tid);
    cp_commit();
    if(tid<64){
        int m=m0+tid;
        sF[tid]=(m<S)?fb[m]:S;
        sSk[tid]=(m<S)?__bfloat162float(sh[static_cast<int64_t>(m)*sss]):0.0f;
    }
    cp_wait<0>();fence_proxy_async_shared_cta();__syncthreads(); int nmin=S,nfmax=0;
#pragma unroll
    for(int i=0;i<64;++i){
        int fi=sF[i];
        nmin=min(nmin,fi);
        if(m0+i<S)nfmax=max(nfmax,fi);
    }
    int ns0=max(0,(nmin/64)*64),ne=min(S,m0+64),nnt=(ne>ns0)?((ne-ns0+63)/64):0;
    float mi0=sSk[r0]*kLog2E,mi1=sSk[r1]*kLog2E,li0=1,li1=1,o0[32],o1[32];
#pragma unroll
    for(int i=0;i<32;++i){
        o0[i]=0;
        o1[i]=0;
    }
    int fr0=sF[r0],fr1=sF[r1],gm0=m0+r0,gm1=m0+r1;
    if(nnt>0){
        cp_tile_64x128(sK0,kh,sks,ns0,S,tid);
        cp_tile_64x128(sV0,vh,svs,ns0,S,tid);
        if(bcp&&(m0-(ns0+63)<E)&&(m0+63>=ns0))cp_rel_bias_64x72(sB0,bh,sbs,m0,ns0,S,E,tid);
        cp_commit();
        if(pad&&tid<64)sVkv0[tid]=(ns0+tid<S)?vb[ns0+tid]:0;
        cp_wait<0>();
        fence_proxy_async_shared_cta();
        __syncthreads();
    }
    for(int nt=0;nt<nnt;++nt){
        int cur=nt&1,nc=ns0+nt*64;
        uint8_t *kc=cur?sK1:sK0,*vc=cur?sV1:sV0;
        BF16* bc=cur?sB1:sB0;
        int32_t* vkv=cur?sVkv1:sVkv0;
        if(nt+1<nnt){
            int nn=nc+64;
            cp_tile_64x128(cur?sK0:sK1,kh,sks,nn,S,tid);
            cp_tile_64x128(cur?sV0:sV1,vh,svs,nn,S,tid);
            if(bcp&&(m0-(nn+63)<E)&&(m0+63>=nn))cp_rel_bias_64x72(cur?sB0:sB1,bh,sbs,m0,nn,S,E,tid);
            cp_commit();
            if(pad&&tid<64)(cur?sVkv0:sVkv1)[tid]=(nn+tid<S)?vb[nn+tid]:0;
        }
        float sa[32];
        wg_nt(sa,sQ,kc);
        bool hr=(m0-(nc+63)<E)&&(m0+63>=nc);
        if(hr&&!bcp)load_rel_bias_64x64(bc,bh,sbs,m0,nc,S,E,wid,lid);
        wg_wait<0>();
        if(hr&&!bcp)__syncthreads();
        bool nm=pad||(nc<nfmax)||(nc+64>m0)||(nc+64>S);
        float rm0=-INFINITY,rm1=-INFINITY;
        const BF16 *br0=bc+r0*72+((gm0-nc-63)&7),*br1=bc+r1*72+((gm1-nc-63)&7);
#pragma unroll
        for(int nb=0;nb<8;++nb){
            int c0=(nb<<3)+(tg<<1),c1=c0+1;
            float s00=sa[nb*4]*sc2,s01=sa[nb*4+1]*sc2,s10=sa[nb*4+2]*sc2,s11=sa[nb*4+3]*sc2;
            if(hr){
                if(bcp){
                    int j=63-c0;
                    s00+=__bfloat162float(br0[j])*kLog2E;
                    s01+=__bfloat162float(br0[j-1])*kLog2E;
                    s10+=__bfloat162float(br1[j])*kLog2E;
                    s11+=__bfloat162float(br1[j-1])*kLog2E;
                }
                else{
                    float2 b0=__bfloat1622float2(*reinterpret_cast<const BF16x2*>(bc+r0*72+c0)),b1=__bfloat1622float2(
                            *reinterpret_cast<const BF16x2*>(bc+r1*72+c0));
                    s00+=b0.x*kLog2E;
                    s01+=b0.y*kLog2E;
                    s10+=b1.x*kLog2E;
                    s11+=b1.y*kLog2E;
                }
            }
            if(nm){
                int g0=nc+c0,g1=nc+c1;
                bool k0=(g0<S)&&(!pad||vkv[c0]>0),k1=(g1<S)&&(!pad||vkv[c1]>0);
                if(!(k0&&gm0<S&&g0<=gm0&&g0>=fr0))s00=-INFINITY;
                if(!(k1&&gm0<S&&g1<=gm0&&g1>=fr0))s01=-INFINITY;
                if(!(k0&&gm1<S&&g0<=gm1&&g0>=fr1))s10=-INFINITY;
                if(!(k1&&gm1<S&&g1<=gm1&&g1>=fr1))s11=-INFINITY;
            }
            sa[nb*4]=s00;
            sa[nb*4+1]=s01;
            sa[nb*4+2]=s10;
            sa[nb*4+3]=s11;
            rm0=fmaxf(rm0,fmaxf(s00,s01));
            rm1=fmaxf(rm1,fmaxf(s10,s11));
            }
            float mn0=fmaxf(mi0,quad_max(rm0)),mn1=fmaxf(mi1,quad_max(rm1)),a0=ptx_ex2(mi0-mn0),a1=ptx_ex2(mi1-mn1),
                    ps0=0,ps1=0;
#pragma unroll
        for(int nb=0;nb<8;++nb){
            float p00=ptx_ex2(sa[nb*4]-mn0),p01=ptx_ex2(sa[nb*4+1]-mn0),p10=ptx_ex2(sa[nb*4+2]-mn1),p11=ptx_ex2(
                    sa[nb*4+3]-mn1);
            sa[nb*4]=p00;
            sa[nb*4+1]=p01;
            sa[nb*4+2]=p10;
            sa[nb*4+3]=p11;
            ps0+=p00+p01;
            ps1+=p10+p11;
        }
        li0=li0*a0+quad_sum(ps0);
        li1=li1*a1+quad_sum(ps1);
        mi0=mn0;
        mi1=mn1;
#pragma unroll
        for(int nb=0;nb<8;++nb){
            o0[nb*4]*=a0;
            o0[nb*4+1]*=a0;
            o0[nb*4+2]*=a1;
            o0[nb*4+3]*=a1;
            o1[nb*4]*=a0;
            o1[nb*4+1]*=a0;
            o1[nb*4+2]*=a1;
            o1[nb*4+3]*=a1;
        }
        wg_tn(o0,o1,sa,vc);
        wg_wait<0>();
        if(nt+1<nnt){
            cp_wait<0>();
            fence_proxy_async_shared_cta();
            __syncthreads();
        }
        }
        if(tg==0){
        float* lh=LSE2+b*slb+hq*slh;
        if(gm0<S)lh[gm0]=mi0+__logf(li0)*kLog2E;
        if(gm1<S)lh[gm1]=mi1+__logf(li1)*kLog2E;
        }
    __syncthreads();
    store_tile_64x128(reinterpret_cast<BF16*>(sK0),o0,o1,__fdividef(1.0f,li0),__fdividef(1.0f,li1),r0,r1,tg,
            Out+b*sob+hq*soh,sos,m0,S,tid);
    }
__global__ void __launch_bounds__(128, 4)
inkling2_rel_bwd_prep_dsink_sm90_kernel(const BF16* __restrict__ O,const BF16* __restrict__ dO,const BF16* __restrict__
        Sk,const float* __restrict__ LSE2,float* __restrict__ Del,BF16* __restrict__ dSk,int64_t sob,int64_t sos,
        int64_t soh,int64_t sdob,int64_t sdos,int64_t sdoh,int64_t ssb,int64_t ssh,int64_t sss,int64_t slb,int64_t
        slh,int64_t sdsb,int64_t sdsh,int64_t sdss,int S,int H_Q) {
    int tid=threadIdx.x,lr=tid>>4,c16=tid&15,m=blockIdx.x*8+lr;
    if(m>=S)return;
    int64_t pbh=blockIdx.y,b=pbh/H_Q,hq=pbh%H_Q;
    float ov[8],dv[8],acc=0;
    VecT<BF16>::load128(O+b*sob+static_cast<int64_t>(m)*sos+hq*soh+(c16<<3),ov);
    VecT<BF16>::load128(dO+b*sdob+static_cast<int64_t>(m)*sdos+hq*sdoh+(c16<<3),dv);
    for(int i=0;i<8;++i)acc=fmaf(ov[i],dv[i],acc);
    unsigned hm=(lr&1)?0xffff0000u:0x0000ffffu;
    acc+=__shfl_xor_sync(hm,acc,1);
    acc+=__shfl_xor_sync(hm,acc,2);
    acc+=__shfl_xor_sync(hm,acc,4);
    acc+=__shfl_xor_sync(hm,acc,8);
    if(c16==0){
        Del[b*slb+hq*slh+m]=acc;
        float sv=__bfloat162float(Sk[b*ssb+hq*ssh+static_cast<int64_t>(m)*sss]);
        dSk[b*sdsb+hq*sdsh+static_cast<int64_t>(m)*sdss]=__float2bfloat16(-ptx_ex2(
                sv*kLog2E-LSE2[b*slb+hq*slh+m])*acc);
    }
    }
__global__ void __launch_bounds__(128, 2)
inkling2_rel_bwd_dq_dbias_sm90_kernel(const BF16* __restrict__ Q,const BF16* __restrict__ K,const BF16* __restrict__
        V,const BF16* __restrict__ Bias,const BF16* __restrict__ dO,const int32_t* __restrict__ First,const int32_t*
        __restrict__ ValidKV,const float* __restrict__ LSE2,const float* __restrict__ Del,BF16* __restrict__ dQ,BF16*
        __restrict__ dBias,int64_t sqb,int64_t sqh,int64_t sqs,int64_t skb,int64_t skh,int64_t sks,int64_t svb,int64_t
        svh,int64_t svs,int64_t sbb,int64_t sbh,int64_t sbs,int64_t sdob,int64_t sdos,int64_t sdoh,int64_t sfb,int64_t
        svkb,int64_t slb,int64_t slh,int64_t sdqb,int64_t sdqh,int64_t sdqs,int64_t sdbb,int64_t sdbh,int64_t sdbs,int
        S,int H_Q,int GQA,int E,float sc,float sc2,int pad,int ndb) {
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t *sQ=smem,*sdO=smem+16384,*sK0=smem+32768,*sK1=smem+49152,*sV0=smem+65536,*sV1=smem+81920;
    BF16* sB=reinterpret_cast<BF16*>(smem+98304);
    int32_t *sF=reinterpret_cast<int32_t*>(smem+107520),*sVkv0=reinterpret_cast<int32_t*>(smem+108288),
            *sVkv1=reinterpret_cast<int32_t*>(smem+108544);
    float *sL=reinterpret_cast<float*>(smem+107776),*sD=reinterpret_cast<float*>(smem+108032);
    const int tid=threadIdx.x,wid=tid>>5,lid=tid&31,gid=lid>>2,tg=lid&3,r0=(wid<<4)+gid,r1=r0+8,m0=(static_cast<int>(
            gridDim.x-1)-static_cast<int>(blockIdx.x))*64;
    const int64_t pbh=blockIdx.y,b=pbh/H_Q,hq=pbh%H_Q,hkv=hq/GQA;
    const BF16 *qh=Q+b*sqb+hq*sqh,*doh=dO+b*sdob+hq*sdoh,*kh=K+b*skb+hkv*skh,*vh=V+b*svb+hkv*svh,*bh=Bias+b*sbb+hq*sbh;
    BF16* dbh=dBias+b*sdbb+hq*sdbh;
    const int32_t *fb=First+b*sfb,*vb=ValidKV+b*svkb;
    const float *lh=LSE2+b*slb+hq*slh,*dh=Del+b*slb+hq*slh;
    bool bcp=((E&7)==0)&&((sbs&7)==0)&&((reinterpret_cast<uintptr_t>(bh)&15u)==0u);
    cp_tile_64x128(sQ,qh,sqs,m0,S,tid);
    cp_tile_64x128(sdO,doh,sdos,m0,S,tid);
    cp_commit();
    if(tid<64){
        int m=m0+tid;
        sF[tid]=(m<S)?fb[m]:S;
        sL[tid]=(m<S)?lh[m]:0;
        sD[tid]=(m<S)?dh[m]:0;
    }
    cp_wait<0>();
    fence_proxy_async_shared_cta();
    __syncthreads();
    int nmin=S,nfmax=0;
#pragma unroll
    for(int i=0;i<64;++i){
        int fi=sF[i];
        nmin=min(nmin,fi);
        if(m0+i<S)nfmax=max(nfmax,fi);
    }
    int ns0=max(0,(nmin/64)*64),ne=min(S,m0+64),nnt=(ne>ns0)?((ne-ns0+63)/64):0;
    float dq0[32],dq1[32];
#pragma unroll
    for(int i=0;i<32;++i){
        dq0[i]=0;
        dq1[i]=0;
    }
    int fr0=sF[r0],fr1=sF[r1],gm0=m0+r0,gm1=m0+r1;
    float lr0=sL[r0],lr1=sL[r1],dr0=sD[r0],dr1=sD[r1];
    if(nnt>0){
        cp_tile_64x128(sK0,kh,sks,ns0,S,tid);
        cp_tile_64x128(sV0,vh,svs,ns0,S,tid);
        cp_commit();
        if(pad&&tid<64)sVkv0[tid]=(ns0+tid<S)?vb[ns0+tid]:0;
        cp_wait<0>();
        fence_proxy_async_shared_cta();
        __syncthreads();
    }
    for(int nt=0;nt<nnt;++nt){
        int cur=nt&1,nc=ns0+nt*64;
        uint8_t *kc=cur?sK1:sK0,*vc=cur?sV1:sV0;
        int32_t* vkv=cur?sVkv1:sVkv0;
        bool hr=(m0-(nc+63)<E)&&(m0+63>=nc),hn=(nt+1<nnt);
        if(hr&&bcp){cp_rel_bias_64x72(sB,bh,sbs,m0,nc,S,E,tid);cp_commit();}
        if(hn){
            int nn=nc+64;
            cp_tile_64x128(cur?sK0:sK1,kh,sks,nn,S,tid);
            cp_tile_64x128(cur?sV0:sV1,vh,svs,nn,S,tid);
            cp_commit();
            if(pad&&tid<64)(cur?sVkv0:sVkv1)[tid]=(nn+tid<S)?vb[nn+tid]:0;
        }
        float pa[32];
        wg_nt(pa,sQ,kc);
        if(hr&&!bcp)load_rel_bias_64x64(sB,bh,sbs,m0,nc,S,E,wid,lid);
        wg_wait<0>();
        if(hr){
            if(bcp){
                if(hn)cp_wait<1>();
                else cp_wait<0>();
            }
            __syncthreads();
        }
        bool nm=pad||(nc<nfmax)||(nc+64>m0)||(nc+64>S)||(m0+64>S);
        const BF16 *br0=sB+r0*72+((gm0-nc-63)&7),*br1=sB+r1*72+((gm1-nc-63)&7);
#pragma unroll
        for(int nb=0;nb<8;++nb){
            int c0=(nb<<3)+(tg<<1),c1=c0+1;
            float s00=pa[nb*4]*sc2,s01=pa[nb*4+1]*sc2,s10=pa[nb*4+2]*sc2,s11=pa[nb*4+3]*sc2;
            if(hr){
                if(bcp){
                    int j=63-c0;
                    s00+=__bfloat162float(br0[j])*kLog2E;
                    s01+=__bfloat162float(br0[j-1])*kLog2E;
                    s10+=__bfloat162float(br1[j])*kLog2E;
                    s11+=__bfloat162float(br1[j-1])*kLog2E;
                }
                else{
                    float2 b0=__bfloat1622float2(*reinterpret_cast<const BF16x2*>(sB+r0*72+c0)),b1=__bfloat1622float2(
                            *reinterpret_cast<const BF16x2*>(sB+r1*72+c0));
                    s00+=b0.x*kLog2E;
                    s01+=b0.y*kLog2E;
                    s10+=b1.x*kLog2E;
                    s11+=b1.y*kLog2E;
                }
            }
            if(nm){
                int g0=nc+c0,g1=nc+c1;
                bool k0=(g0<S)&&(!pad||vkv[c0]>0),k1=(g1<S)&&(!pad||vkv[c1]>0);
                pa[nb*4]=(k0&&gm0<S&&g0<=gm0&&g0>=fr0)?ptx_ex2(s00-lr0):0;
                pa[nb*4+1]=(k1&&gm0<S&&g1<=gm0&&g1>=fr0)?ptx_ex2(s01-lr0):0;
                pa[nb*4+2]=(k0&&gm1<S&&g0<=gm1&&g0>=fr1)?ptx_ex2(s10-lr1):0;
                pa[nb*4+3]=(k1&&gm1<S&&g1<=gm1&&g1>=fr1)?ptx_ex2(s11-lr1):0;
            }
            else{
                pa[nb*4]=ptx_ex2(s00-lr0);
                pa[nb*4+1]=ptx_ex2(s01-lr0);
                pa[nb*4+2]=ptx_ex2(s10-lr1);
                pa[nb*4+3]=ptx_ex2(s11-lr1);
            }
            }
            float dpa[32];
            wg_nt(dpa,sdO,vc);
            wg_wait<0>();
            if(ndb&&hr)__syncthreads();
#pragma unroll
        for(int nb=0;nb<8;++nb){
            float d00=pa[nb*4]*(dpa[nb*4]-dr0),d01=pa[nb*4+1]*(dpa[nb*4+1]-dr0),d10=pa[nb*4+2]*(dpa[nb*4+2]-dr1),
                    d11=pa[nb*4+3]*(dpa[nb*4+3]-dr1);
            dpa[nb*4]=d00;
            dpa[nb*4+1]=d01;
            dpa[nb*4+2]=d10;
            dpa[nb*4+3]=d11;
            if(ndb&&hr){
                int c0=(nb<<3)+(tg<<1);
                *reinterpret_cast<BF16x2*>(sB+r0*72+c0)=__floats2bfloat162_rn(d00,d01);
                *reinterpret_cast<BF16x2*>(sB+r1*72+c0)=__floats2bfloat162_rn(d10,d11);
            }
        }
        if(ndb&&hr)__syncthreads(); wg_tn(dq0,dq1,dpa,kc); if(ndb&&hr){
#pragma unroll 4
            for(int ri=0;ri<16;++ri){
                int rb=wid+(ri<<2),gm=m0+rb;
                if(gm<S){
                    BF16* dbr=dbh+static_cast<int64_t>(gm)*sdbs;
                    int c0=lid,c1=lid+32,d0=gm-(nc+c0),d1=gm-(nc+c1);
                    if(nc+c0<S&&d0>=0&&d0<E)dbr[d0]=sB[rb*72+c0];
                    if(nc+c1<S&&d1>=0&&d1<E)dbr[d1]=sB[rb*72+c1];
                }
            }
            }
            wg_wait<0>();
            if(hn){
            cp_wait<0>();
            fence_proxy_async_shared_cta();
            __syncthreads();
            }
            }
    if(ndb&&(nnt==0||m0-ns0<E-1)){
        BF16 z0=__float2bfloat16(0.0f);
        for(int rb=wid;rb<64;rb+=4){
            int gm=m0+rb;
            if(gm<S){
                int ds=(nnt>0)?max(0,gm-ns0+1):0;
                if(ds<E){
                    BF16* dbr=dbh+static_cast<int64_t>(gm)*sdbs;
                    for(int d=ds+lid;d<E;d+=32)dbr[d]=z0;
                }
            }
        }
    }
    __syncthreads();
    store_tile_64x128(reinterpret_cast<BF16*>(sK0),dq0,dq1,sc,sc,r0,r1,tg,dQ+b*sdqb+hq*sdqh,sdqs,m0,S,tid);
    }
__global__ void __launch_bounds__(128, 2)
inkling2_rel_bwd_dkdv_sm90_kernel(const BF16* __restrict__ Q,const BF16* __restrict__ K,const BF16* __restrict__ V,
        const BF16* __restrict__ Bias,const BF16* __restrict__ dO,const int32_t* __restrict__ First,const int32_t*
        __restrict__ ValidKV,const float* __restrict__ LSE2,const float* __restrict__ Del,BF16* __restrict__ dK,BF16*
        __restrict__ dV,int64_t sqb,int64_t sqh,int64_t sqs,int64_t skb,int64_t skh,int64_t sks,int64_t svb,int64_t
        svh,int64_t svs,int64_t sbb,int64_t sbh,int64_t sbs,int64_t sdob,int64_t sdos,int64_t sdoh,int64_t sfb,int64_t
        svkb,int64_t slb,int64_t slh,int64_t sdkb,int64_t sdkh,int64_t sdks,int64_t sdvb,int64_t sdvh,int64_t sdvs,int
        S,int H_KV,int GQA,int E,int hwin,int wspan,float sc,float sc2,int pad) {
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t *sK=smem,*sV=smem+16384,*sQ0=smem+32768,*sQ1=smem+49152,*sdO0=smem+65536,*sdO1=smem+81920;
    BF16* sBT=reinterpret_cast<BF16*>(smem+98304);
    int32_t *sVkv=reinterpret_cast<int32_t*>(smem+107520),*sF=reinterpret_cast<int32_t*>(smem+107776);
    float *sL=reinterpret_cast<float*>(smem+108032),*sD=reinterpret_cast<float*>(smem+108288);
    const int tid=threadIdx.x,wid=tid>>5,lid=tid&31,gid=lid>>2,tg=lid&3,r0=(wid<<4)+gid,r1=r0+8,n0=blockIdx.x*64;
    const int64_t pbkv=blockIdx.y,b=pbkv/H_KV,hkv=pbkv%H_KV;
    const int32_t *fb=First+b*sfb;
    cp_tile_64x128(sK,K+b*skb+hkv*skh,sks,n0,S,tid);
    cp_tile_64x128(sV,V+b*svb+hkv*svh,svs,n0,S,tid);
    cp_commit();
    if(tid<64){
        int gn=n0+tid;
        sVkv[tid]=(gn<S)?(pad?(ValidKV[b*svkb+gn]>0?1:0):1):0;
    }
    cp_wait<0>();
    fence_proxy_async_shared_cta();
    __syncthreads();
    float dv0[32],dv1[32],dk0[32],dk1[32];
#pragma unroll
    for(int i=0;i<32;++i){
        dv0[i]=0;
        dv1[i]=0;
        dk0[i]=0;
        dk1[i]=0;
    }
    int me=hwin?min(S,((n0+63+wspan)/64+1)*64):S,nmt=(me>n0)?((me-n0+63)/64):0,tot=GQA*nmt;
    bool bcp=((E&7)==0)&&((sbs&7)==0)&&((sbh&7)==0)&&((reinterpret_cast<uintptr_t>(Bias+b*sbb)&15u)==0u);
    if(tot>0){
        int64_t h0=hkv*GQA;
        cp_tile_64x128(sQ0,Q+b*sqb+h0*sqh,sqs,n0,S,tid);
        cp_tile_64x128(sdO0,dO+b*sdob+h0*sdoh,sdos,n0,S,tid);
        cp_commit();
        cp_wait<0>();
        fence_proxy_async_shared_cta();
        __syncthreads();
    }
    for(int st=0;st<tot;++st){
        int cur=st&1,mc=n0+(st%nmt)*64;
        int64_t hq=hkv*GQA+(st/nmt);
        uint8_t *qc=cur?sQ1:sQ0,*doc=cur?sdO1:sdO0;
        bool hr=(mc-(n0+63)<E)&&(mc+63>=n0),hn=(st+1<tot);
        if(hr&&bcp){cp_rel_bias_64x72(sBT,Bias+b*sbb+hq*sbh,sbs,mc,n0,S,E,tid);cp_commit();}
        if(hn){
            int mn=n0+((st+1)%nmt)*64;
            int64_t hqn=hkv*GQA+((st+1)/nmt);
            cp_tile_64x128(cur?sQ0:sQ1,Q+b*sqb+hqn*sqh,sqs,mn,S,tid);
            cp_tile_64x128(cur?sdO0:sdO1,dO+b*sdob+hqn*sdoh,sdos,mn,S,tid);
            cp_commit();
        }
        float pa[32];
        wg_nt(pa,sK,qc);
        if(tid<64){
            int gm=mc+tid;
            sF[tid]=(gm<S)?fb[gm]:S;
            sL[tid]=(gm<S)?LSE2[b*slb+hq*slh+gm]:0;
            sD[tid]=(gm<S)?Del[b*slb+hq*slh+gm]:0;
        }
        if(hr&&!bcp){const BF16* bh=Bias+b*sbb+hq*sbh;
#pragma unroll 4
            for(int ri=0;ri<16;++ri){
                int ml=wid+(ri<<2),gm=mc+ml,nl0=lid,nl1=lid+32;
                BF16 v0=__float2bfloat16(0.0f),v1=__float2bfloat16(0.0f);
                if(gm<S){
                    const BF16* br=bh+static_cast<int64_t>(gm)*sbs;
                    int d0=gm-(n0+nl0),d1=gm-(n0+nl1);
                    if(n0+nl0<S&&d0>=0&&d0<E)v0=br[d0];
                    if(n0+nl1<S&&d1>=0&&d1<E)v1=br[d1];
                }
                sBT[nl0*72+(ml^(((nl0>>3)&3)<<1))]=v0;
                sBT[nl1*72+(ml^(((nl1>>3)&3)<<1))]=v1;
            }
            }
        wg_wait<0>(); if(hr&&bcp){if(hn)cp_wait<1>();else cp_wait<0>();} __syncthreads();
#pragma unroll
        for(int nb=0;nb<8;++nb){
            int mc0=(nb<<3)+(tg<<1),mc1=mc0+1,gm0=mc+mc0,gm1=mc+mc1,f0=sF[mc0],f1=sF[mc1];
            float l0=sL[mc0],l1=sL[mc1],s00=pa[nb*4]*sc2,s01=pa[nb*4+1]*sc2,s10=pa[nb*4+2]*sc2,s11=pa[nb*4+3]*sc2;
            if(hr){
                if(bcp){
                    const BF16 *br0=sBT+mc0*72+((gm0-n0-63)&7),*br1=sBT+mc1*72+((gm1-n0-63)&7);
                    s00+=__bfloat162float(br0[63-r0])*kLog2E;
                    s01+=__bfloat162float(br1[63-r0])*kLog2E;
                    s10+=__bfloat162float(br0[63-r1])*kLog2E;
                    s11+=__bfloat162float(br1[63-r1])*kLog2E;
                }
                else{
                    float2 b0=__bfloat1622float2(*reinterpret_cast<const BF16x2*>(sBT+r0*72+(mc0^(((r0>>3)&3)<<1)))),
                            b1=__bfloat1622float2(*reinterpret_cast<const BF16x2*>(sBT+r1*72+(mc0^(((r1>>3)&3)<<1))));
                    s00+=b0.x*kLog2E;
                    s01+=b0.y*kLog2E;
                    s10+=b1.x*kLog2E;
                    s11+=b1.y*kLog2E;
                }
            }
            int g0=n0+r0,g1=n0+r1; bool k0=(sVkv[r0]!=0),k1=(sVkv[r1]!=0);
            pa[nb*4]=(k0&&gm0<S&&g0<=gm0&&g0>=f0)?ptx_ex2(s00-l0):0;
            pa[nb*4+1]=(k0&&gm1<S&&g0<=gm1&&g0>=f1)?ptx_ex2(s01-l1):0;
            pa[nb*4+2]=(k1&&gm0<S&&g1<=gm0&&g1>=f0)?ptx_ex2(s10-l0):0;
            pa[nb*4+3]=(k1&&gm1<S&&g1<=gm1&&g1>=f1)?ptx_ex2(s11-l1):0;
            }
            wg_tn(dv0,dv1,pa,doc);
            float dpa[32];
            wg_nt(dpa,sV,doc);
            wg_wait<0>();
#pragma unroll
        for(int nb=0;nb<8;++nb){
            int mc0=(nb<<3)+(tg<<1);
            float d0=sD[mc0],d1=sD[mc0+1];
            pa[nb*4]*=(dpa[nb*4]-d0);
            pa[nb*4+1]*=(dpa[nb*4+1]-d1);
            pa[nb*4+2]*=(dpa[nb*4+2]-d0);
            pa[nb*4+3]*=(dpa[nb*4+3]-d1);
        }
        wg_tn(dk0,dk1,pa,qc);
        wg_wait<0>();
        if(hn){
            cp_wait<0>();
            fence_proxy_async_shared_cta();
            __syncthreads();
        }
        }
        __syncthreads();
    store_tile_64x128(reinterpret_cast<BF16*>(sQ0),dk0,dk1,sc,sc,r0,r1,tg,dK+b*sdkb+hkv*sdkh,sdks,n0,S,tid);
    store_tile_64x128(reinterpret_cast<BF16*>(sdO0),dv0,dv1,1.0f,1.0f,r0,r1,tg,dV+b*sdvb+hkv*sdvh,sdvs,n0,S,tid);
    }
// --- 2) Shift-Register ShortConv (vec8, 32t x 32t warp-coalesced + frozen-weight dX-only fast path, 0 LDL/STL) ---
__global__ void __launch_bounds__(32, 16)
inkling2_sconv_bf16_fwd_vec8_kernel(const BF16* __restrict__ X,const BF16* __restrict__ W,const BF16* __restrict__ B,
        const int64_t* __restrict__ Pos,BF16* __restrict__ Out,int64_t sxb,int64_t sxl,int64_t spb,int L,int D,int K,
        int nt,float isc,int hb,int hp) {
    int db=(blockIdx.x*32+threadIdx.x)<<3;
    if(db>=D)return;
    int64_t pbt=blockIdx.y,b=pbt/nt;
    int ts=static_cast<int>(pbt%nt)*32;
    float w0[8],w1[8],w2[8],w3[8],bs[8],xm3[8],xm2[8],xm1[8],x0[8];
#pragma unroll
    for(int i=0;i<8;++i){
        const BF16* wr=W+static_cast<int64_t>(db+i)*K;
        w0[i]=(((K>=1)?__bfloat162float(wr[K-1]):0.0f)+1.0f)*isc;
        w1[i]=(K>=2)?(__bfloat162float(wr[K-2])*isc):0.0f;
        w2[i]=(K>=3)?(__bfloat162float(wr[K-3])*isc):0.0f;
        w3[i]=(K>=4)?(__bfloat162float(wr[K-4])*isc):0.0f;
        bs[i]=hb?(__bfloat162float(B[db+i])*isc):0.0f;
    }
    const BF16* xb=X+b*sxb+db;
    BF16* ob=Out+b*sxb+db;
    const int64_t* pb=Pos+b*spb;
    auto ld=[&](int t,float d[8]){
        if(t>=0&&t<L)VecT<BF16>::load128(xb+static_cast<int64_t>(t)*sxl,d);
        else for(int i=0;i<8;++i)d[i]=0;
    };
    if(K>=4)ld(ts-3,xm3);
    if(K>=3)ld(ts-2,xm2);
    if(K>=2)ld(ts-1,xm1);
    for(int dt=0;dt<32;++dt){
        int t=ts+dt;
        if(t>=L)break;
        ld(t,x0);
        int pos=hp?static_cast<int>(pb[t]):t;
        float ov[8];
#pragma unroll
        for(int i=0;i<8;++i){
            float a=fmaf(w0[i],x0[i],bs[i]);
            if(K>=2&&t>=1&&pos>=1)a=fmaf(w1[i],xm1[i],a);
            if(K>=3&&t>=2&&pos>=2)a=fmaf(w2[i],xm2[i],a);
            if(K>=4&&t>=3&&pos>=3)a=fmaf(w3[i],xm3[i],a);
            ov[i]=a;
        }
        VecT<BF16>::store128(ob+static_cast<int64_t>(t)*sxl,ov);
#pragma unroll
        for(int i=0;i<8;++i){xm3[i]=xm2[i];xm2[i]=xm1[i];xm1[i]=x0[i];}}}
__global__ void __launch_bounds__(32, 16)
inkling2_sconv_bf16_bwd_dx_vec8_kernel(const BF16* __restrict__ dY,const BF16* __restrict__ W,const int64_t*
        __restrict__ Pos,BF16* __restrict__ dX,int64_t sxb,int64_t sxl,int64_t spb,int L,int D,int K,int nt,float isc,
        int hp) {
    int db=(blockIdx.x*32+threadIdx.x)<<3;
    if(db>=D)return;
    int64_t pbt=blockIdx.y,b=pbt/nt;
    int ts=static_cast<int>(pbt%nt)*32;
    float w0[8],w1[8],w2[8],w3[8],g0[8],g1[8],g2[8],g3[8];
#pragma unroll
    for(int i=0;i<8;++i){
        const BF16* wr=W+static_cast<int64_t>(db+i)*K;
        w0[i]=(((K>=1)?__bfloat162float(wr[K-1]):0.0f)+1.0f)*isc;
        w1[i]=(K>=2)?(__bfloat162float(wr[K-2])*isc):0.0f;
        w2[i]=(K>=3)?(__bfloat162float(wr[K-3])*isc):0.0f;
        w3[i]=(K>=4)?(__bfloat162float(wr[K-4])*isc):0.0f;
    }
    const BF16* dyb=dY+b*sxb+db;
    BF16* dxb=dX+b*sxb+db;
    const int64_t* pb=Pos+b*spb;
    auto ld=[&](int t,float d[8]){
        if(t>=0&&t<L)VecT<BF16>::load128(dyb+static_cast<int64_t>(t)*sxl,d);
        else for(int i=0;i<8;++i)d[i]=0;
    };
    auto gp=[&](int t){
        return(t<L)?(hp?static_cast<int>(pb[t]):t):0;
    };
    ld(ts,g0);
    if(K>=2)ld(ts+1,g1);
    if(K>=3)ld(ts+2,g2);
    int p1=(K>=2)?gp(ts+1):0,p2=(K>=3)?gp(ts+2):0;
    for(int dt=0;dt<32;++dt){
        int t=ts+dt;
        if(t>=L)break;
        int p3=0;
        if(K>=4){
            ld(t+3,g3);
            p3=gp(t+3);
        }
        float dxv[8];
#pragma unroll
        for(int c=0;c<8;++c){
            float v=w0[c]*g0[c];
            if(K>=2&&t+1<L&&p1>=1)v=fmaf(w1[c],g1[c],v);
            if(K>=3&&t+2<L&&p2>=2)v=fmaf(w2[c],g2[c],v);
            if(K>=4&&t+3<L&&p3>=3)v=fmaf(w3[c],g3[c],v);
            dxv[c]=v;
        }
        VecT<BF16>::store128(dxb+static_cast<int64_t>(t)*sxl,dxv);
        if(K==4){
            for(int c=0;c<8;++c){
                g0[c]=g1[c];
                g1[c]=g2[c];
                g2[c]=g3[c];
            }
            p1=p2;
            p2=p3;
        }
        else if(K==3){
            for(int c=0;c<8;++c){
                g0[c]=g1[c];
                g1[c]=g2[c];
            }
            ld(t+3,g2);
            p1=p2;
            p2=gp(t+3);
        }
        else if(K==2){
            for(int c=0;c<8;++c)g0[c]=g1[c];
            ld(t+2,g1);
            p1=gp(t+2);
        }
        else ld(t+1,g0);
        }
        }
__global__ void __launch_bounds__(128, 2)
inkling2_sconv_bf16_bwd_vec8_kernel(const BF16* __restrict__ dY,const BF16* __restrict__ X,const BF16* __restrict__ W,
        const int64_t* __restrict__ Pos,BF16* __restrict__ dX,float* __restrict__ dWp,float* __restrict__ dBp,int64_t
        sxb,int64_t sxl,int64_t spb,int L,int D,int K,int nt,float isc,int hb,int hp) {
    int db=(blockIdx.x*128+threadIdx.x)<<3;
    if(db>=D)return;
    int64_t pbt=blockIdx.y,b=pbt/nt;
    int ts=static_cast<int>(pbt%nt)*64;
    float w0[8],w1[8],w2[8],w3[8],dw0[8],dw1[8],dw2[8],dw3[8],dbs[8],xm3[8],xm2[8],xm1[8],x0[8],g0[8],g1[8],g2[8],
            g3[8];
#pragma unroll
    for(int i=0;i<8;++i){
        const BF16* wr=W+static_cast<int64_t>(db+i)*K;
        w0[i]=(K>=1)?__bfloat162float(wr[K-1]):0;
        w1[i]=(K>=2)?__bfloat162float(wr[K-2]):0;
        w2[i]=(K>=3)?__bfloat162float(wr[K-3]):0;
        w3[i]=(K>=4)?__bfloat162float(wr[K-4]):0;
        dw0[i]=dw1[i]=dw2[i]=dw3[i]=dbs[i]=0;
    }
    const BF16 *xb=X+b*sxb+db,*dyb=dY+b*sxb+db;
    BF16* dxb=dX+b*sxb+db;
    const int64_t* pb=Pos+b*spb;
    auto ld=[&](const BF16* ptr,int t,float sc,float d[8]){
        if(t>=0&&t<L){
            VecT<BF16>::load128(ptr+static_cast<int64_t>(t)*sxl,d);
            if(sc!=1.0f)for(int i=0;i<8;++i)d[i]*=sc;
        }
        else for(int i=0;i<8;++i)d[i]=0;
    };
    auto gp=[&](int t){
        return(t<L)?(hp?static_cast<int>(pb[t]):t):0;
    };
    if(K>=4)ld(xb,ts-3,1,xm3);
    if(K>=3)ld(xb,ts-2,1,xm2);
    if(K>=2)ld(xb,ts-1,1,xm1);
    ld(dyb,ts,isc,g0);
    if(K>=2)ld(dyb,ts+1,isc,g1);
    if(K>=3)ld(dyb,ts+2,isc,g2);
    int p0=gp(ts),p1=(K>=2)?gp(ts+1):0,p2=(K>=3)?gp(ts+2):0;
    for(int dt=0;dt<64;++dt){
        int t=ts+dt;
        if(t>=L)break;
        ld(xb,t,1,x0);
        int p3=0;
        if(K>=4){
            ld(dyb,t+3,isc,g3);
            p3=gp(t+3);
        }
        float dxv[8];
#pragma unroll
        for(int c=0;c<8;++c){
            if(hb)dbs[c]+=g0[c];
            dw0[c]+=g0[c]*x0[c];
            if(K>=2&&t>=1&&p0>=1)dw1[c]+=g0[c]*xm1[c];
            if(K>=3&&t>=2&&p0>=2)dw2[c]+=g0[c]*xm2[c];
            if(K>=4&&t>=3&&p0>=3)dw3[c]+=g0[c]*xm3[c];
            float v=g0[c]+w0[c]*g0[c];
            if(K>=2&&t+1<L&&p1>=1)v+=w1[c]*g1[c];
            if(K>=3&&t+2<L&&p2>=2)v+=w2[c]*g2[c];
            if(K>=4&&t+3<L&&p3>=3)v+=w3[c]*g3[c];
            dxv[c]=v;
        }
        VecT<BF16>::store128(dxb+static_cast<int64_t>(t)*sxl,dxv);
#pragma unroll
        for(int c=0;c<8;++c){xm3[c]=xm2[c];xm2[c]=xm1[c];xm1[c]=x0[c];} if(K==4){
#pragma unroll
            for(int c=0;c<8;++c){
                g0[c]=g1[c];
                g1[c]=g2[c];
                g2[c]=g3[c];
            }
            p0=p1;
            p1=p2;
            p2=p3;
            }
            else {
            ld(dyb,t+1,isc,g0);
            p0=gp(t+1);
            if(K>=2){
                ld(dyb,t+2,isc,g1);
                p1=gp(t+2);
            }
            if(K>=3){
                ld(dyb,t+3,isc,g2);
                p2=gp(t+3);
            }
            }
            }
#pragma unroll
    for(int c=0;c<8;++c){
        float* p=dWp+(pbt*D+db+c)*K;
        if(K>=1)p[K-1]=dw0[c];
        if(K>=2)p[K-2]=dw1[c];
        if(K>=3)p[K-3]=dw2[c];
        if(K>=4)p[K-4]=dw3[c];
        if(hb)dBp[pbt*D+db+c]=dbs[c];
    }
    }
// --- 3) Universal 128-bit BlockAttnResidual (288t exact D=2304 + reg-resident Q=1 fast path) ---
template <int NV> __device__ __forceinline__ void blk_sum_multi(float v[NV],float sr[NV][16],int w,int l,int nw){
#pragma unroll
    for(int k=0;k<NV;++k){float t=warp_sum(v[k]);if(l==0)sr[k][w]=t;} __syncthreads(); if(w==0){
#pragma unroll
        for(int k=0;k<NV;++k){float t=warp_sum((l<nw)?sr[k][l]:0.0f);if(l==0)sr[k][0]=t;}} __syncthreads();
#pragma unroll
    for(int k=0;k<NV;++k)v[k]=sr[k][0];}
template <typename BS_T,typename PS_T,int QS> __global__ void __launch_bounds__(288, 2)
inkling2_block_attn_res_fwd_q_sm90_kernel(const BS_T* __restrict__ BS,const PS_T* __restrict__ PS,const float*
        __restrict__ Qs,const float* __restrict__ NW,float* __restrict__ Rstd,float* __restrict__ LSE2,float*
        __restrict__ Sc,float* __restrict__ Out,int64_t M,int NF,int NT,int QD,int D,int64_t sbm,int64_t sbn,int64_t
        spm,float eps,float sc,int hnw) {
    constexpr int QM=(QS>0)?QS:8;
    __shared__ float sr[2][QM+1][16],s_rs[16],s_sc[16][QM],s_w[16][QM],s_mx[QM],s_ls[QM];
    int Q=(QS>0)?QS:QD,tid=threadIdx.x,wid=tid>>5,lid=tid&31,nw=blockDim.x>>5,nv8=D>>3;
    int64_t m=blockIdx.x;
    if(m>=M)return;
    if(tid<Q){
        s_mx[tid]=-INFINITY;
        s_ls[tid]=0;
    }
    __syncthreads();
    const PS_T* pr=PS+m*spm;
    const BS_T* bb=BS+m*sbm;
    if constexpr(QS==1){
        if(nv8==static_cast<int>(blockDim.x)){
            float gw[8],gq[8];
            if(hnw)load8_f32<float>(NW,tid,gw);
            else for(int i=0;i<8;++i)gw[i]=1.0f;
            load8_f32<float>(Qs,tid,gq);
            if(hnw)for(int i=0;i<8;++i)gq[i]*=gw[i];
            for(int b=0;b<NT;++b){
                float xv[8],rv[2]={0,0};
                if(b==NF)load8_f32<PS_T>(pr,tid,xv);
                else load8_f32<BS_T>(bb+static_cast<int64_t>(b)*sbn,tid,xv);
                for(int i=0;i<8;++i){
                    rv[0]=fmaf(xv[i],xv[i],rv[0]);
                    rv[1]=fmaf(xv[i],gq[i],rv[1]);
                }
                blk_sum_multi<2>(rv,sr[b&1],wid,lid,nw);
                if(tid==0){
                    float rb=ptx_rsqrt(rv[0]/static_cast<float>(D)+eps);
                    s_rs[b]=rb;
                    Rstd[m*NT+b]=rb;
                    float s=rv[1]*(rb*sc),s2=s*kLog2E,pm=s_mx[0],nm=fmaxf(pm,s2);
                    s_sc[b][0]=s;
                    Sc[m*NT+b]=s;
                    s_ls[0]=s_ls[0]*ptx_ex2(pm-nm)+ptx_ex2(s2-nm);
                    s_mx[0]=nm;
                }
            }
            if(tid==0){
                float l2=s_mx[0]+__logf(s_ls[0])*kLog2E;
                LSE2[m]=l2;
                for(int b=0;b<NT;++b)s_w[b][0]=ptx_ex2(s_sc[b][0]*kLog2E-l2)*s_rs[b];
            }
            __syncthreads();
            float acc[8]={0,0,0,0,0,0,0,0};
            for(int b=0;b<NT;++b){
                float xv[8];
                if(b==NF)load8_f32<PS_T>(pr,tid,xv);
                else load8_f32<BS_T>(bb+static_cast<int64_t>(b)*sbn,tid,xv);
                float w=s_w[b][0];
                for(int i=0;i<8;++i)acc[i]=fmaf(w,xv[i],acc[i]);
            }
            if(hnw)for(int i=0;i<8;++i)acc[i]*=gw[i];
            store8_f32<float>(Out+m*D,tid,acc);
            return;
        }
    }
    for(int b=0;b<NT;++b){
        bool isp=(b==NF);
        const BS_T* br=isp?nullptr:(bb+static_cast<int64_t>(b)*sbn);
        float rv[QM+1];
#pragma unroll
        for(int k=0;k<QM+1;++k)rv[k]=0;
        for(int d8=tid;d8<nv8;d8+=blockDim.x){
            float xv[8];
            if(isp)load8_f32<PS_T>(pr,d8,xv);
            else load8_f32<BS_T>(br,d8,xv);
            for(int i=0;i<8;++i)rv[0]=fmaf(xv[i],xv[i],rv[0]);
            if(hnw){
                float wv[8];
                load8_f32<float>(NW,d8,wv);
                for(int i=0;i<8;++i)xv[i]*=wv[i];
            }
            for(int q=0;q<Q;++q){
                float qv[8];
                load8_f32<float>(Qs+static_cast<int64_t>(q)*D,d8,qv);
                float dq=rv[q+1];
                for(int i=0;i<8;++i)dq=fmaf(xv[i],qv[i],dq);
                rv[q+1]=dq;
            }
            }
            blk_sum_multi<QM+1>(rv,sr[b&1],wid,lid,nw);
        if(tid==0){
            float rb=ptx_rsqrt(rv[0]/static_cast<float>(D)+eps);
            s_rs[b]=rb;
            Rstd[m*NT+b]=rb;
            float rs=rb*sc;
            for(int q=0;q<Q;++q){
                float s=rv[q+1]*rs,s2=s*kLog2E,pm=s_mx[q],nm=fmaxf(pm,s2);
                s_sc[b][q]=s;
                Sc[(m*NT+b)*Q+q]=s;
                s_ls[q]=s_ls[q]*ptx_ex2(pm-nm)+ptx_ex2(s2-nm);
                s_mx[q]=nm;
            }
        }
        }
    if(tid==0)for(int q=0;q<Q;++q){
        float l2=s_mx[q]+__logf(s_ls[q])*kLog2E;
        LSE2[m*Q+q]=l2;
        for(int b=0;b<NT;++b)s_w[b][q]=ptx_ex2(s_sc[b][q]*kLog2E-l2)*s_rs[b];
    }
    __syncthreads();
    float* om=Out+m*Q*D;
    for(int d8=tid;d8<nv8;d8+=blockDim.x){
        float gw[8];
        if(hnw)load8_f32<float>(NW,d8,gw);
        if constexpr(QS>0){
            float acc[QS][8];
            for(int q=0;q<QS;++q)for(int i=0;i<8;++i)acc[q][i]=0;
            for(int b=0;b<NT;++b){
                float xv[8];
                if(b==NF)load8_f32<PS_T>(pr,d8,xv);
                else load8_f32<BS_T>(bb+static_cast<int64_t>(b)*sbn,d8,xv);
                for(int q=0;q<QS;++q){
                    float w=s_w[b][q];
                    for(int i=0;i<8;++i)acc[q][i]=fmaf(w,xv[i],acc[q][i]);
                }
            }
            for(int q=0;q<QS;++q){
                if(hnw)for(int i=0;i<8;++i)acc[q][i]*=gw[i];
                store8_f32<float>(om+static_cast<int64_t>(q)*D,d8,acc[q]);
            }
            }
            else {
            for(int q=0;q<Q;++q){
                float acc[8]={0,0,0,0,0,0,0,0};
                for(int b=0;b<NT;++b){
                    float xv[8];
                    if(b==NF)load8_f32<PS_T>(pr,d8,xv);
                    else load8_f32<BS_T>(bb+static_cast<int64_t>(b)*sbn,d8,xv);
                    float w=s_w[b][q];
                    for(int i=0;i<8;++i)acc[i]=fmaf(w,xv[i],acc[i]);
                }
                if(hnw)for(int i=0;i<8;++i)acc[i]*=gw[i];
                store8_f32<float>(om+static_cast<int64_t>(q)*D,d8,acc);
            }
            }
            }
            }
template <typename BS_T,typename PS_T,int QS> __global__ void __launch_bounds__(288, 2)
inkling2_block_attn_res_bwd_dx_fused_sm90_kernel(const BS_T* __restrict__ BS,const PS_T* __restrict__ PS,const float*
        __restrict__ Qs,const float* __restrict__ NW,const float* __restrict__ dO,const float* __restrict__ Rstd,const
        float* __restrict__ LSE2,const float* __restrict__ Sc,BS_T* __restrict__ dB,PS_T* __restrict__ dP,int64_t M,int
        NF,int NT,int QD,int D,int64_t sbm,int64_t sbn,int64_t spm,float sc,int hnw,int ndb,int ndp) {
    constexpr int QM=(QS>0)?QS:8;
    __shared__ float sr[2][QM][16],s_rs[16],s_raw[16][QM],s_sc[16][QM],s_w[16][QM],s_ds[16][QM],s_my[16];
    int Q=(QS>0)?QS:QD,tid=threadIdx.x,wid=tid>>5,lid=tid&31,nw=blockDim.x>>5,nv8=D>>3;
    int64_t m=blockIdx.x;
    if(m>=M)return;
    const PS_T* pr=PS+m*spm;
    const BS_T* bb=BS+m*sbm;
    const float* dom=dO+m*Q*D;
    if constexpr(QS==1){
        if(nv8==static_cast<int>(blockDim.x)){
            float gw[8],dv[8],qv[8];
            if(hnw)load8_f32<float>(NW,tid,gw);
            else for(int i=0;i<8;++i)gw[i]=1.0f;
            load8_f32<float>(dom,tid,dv);
            load8_f32<float>(Qs,tid,qv);
            for(int b=0;b<NT;++b){
                float rb=Rstd[m*NT+b];
                if(tid==0)s_rs[b]=rb;
                float xv[8],ra[1]={0};
                if(b==NF)load8_f32<PS_T>(pr,tid,xv);
                else load8_f32<BS_T>(bb+static_cast<int64_t>(b)*sbn,tid,xv);
                for(int i=0;i<8;++i)ra[0]=fmaf(dv[i]*gw[i],xv[i]*rb,ra[0]);
                blk_sum_multi<1>(ra,sr[b&1],wid,lid,nw);
                if(tid==0){
                    float s=Sc[m*NT+b];
                    s_raw[b][0]=ra[0];
                    s_sc[b][0]=s;
                    s_w[b][0]=ptx_ex2(s*kLog2E-LSE2[m]);
                }
            }
            __syncthreads();
            if(tid==0){
                float dw=0,invd=1.0f/static_cast<float>(D);
                for(int b=0;b<NT;++b)dw=fmaf(s_w[b][0],s_raw[b][0],dw);
                for(int b=0;b<NT;++b){
                    float ds=s_w[b][0]*(s_raw[b][0]-dw);
                    s_ds[b][0]=ds*sc;
                    s_my[b]=fmaf(s_w[b][0],s_raw[b][0],ds*s_sc[b][0])*invd;
                }
            }
            __syncthreads();
            PS_T* dpr=ndp?(dP+m*D):nullptr;
            BS_T* dbb=ndb?(dB+m*static_cast<int64_t>(NF)*D):nullptr;
            for(int b=0;b<NT;++b){
                bool isp=(b==NF);
                if(isp?!ndp:!ndb)continue;
                float w=s_w[b][0],dss=s_ds[b][0],rb=s_rs[b],my=s_my[b],xv[8],dx[8];
                if(isp)load8_f32<PS_T>(pr,tid,xv);
                else load8_f32<BS_T>(bb+static_cast<int64_t>(b)*sbn,tid,xv);
                for(int i=0;i<8;++i)dx[i]=rb*(fmaf(w,dv[i],dss*qv[i])*gw[i]-my*(xv[i]*rb));
                if(isp)store8_f32<PS_T>(dpr,tid,dx);
                else store8_f32<BS_T>(dbb+static_cast<int64_t>(b)*D,tid,dx);
            }
            return;
        }
    }
    for(int b=0;b<NT;++b){
        bool isp=(b==NF);
        const BS_T* br=isp?nullptr:(bb+static_cast<int64_t>(b)*sbn);
        float rb=Rstd[m*NT+b];
        if(tid==0)s_rs[b]=rb;
        float ra[QM];
#pragma unroll
        for(int q=0;q<QM;++q)ra[q]=0;
        for(int d8=tid;d8<nv8;d8+=blockDim.x){
            float xv[8];
            if(isp)load8_f32<PS_T>(pr,d8,xv);
            else load8_f32<BS_T>(br,d8,xv);
            if(hnw){
                float wv[8];
                load8_f32<float>(NW,d8,wv);
                for(int i=0;i<8;++i)xv[i]*=(rb*wv[i]);
            }
            else for(int i=0;i<8;++i)xv[i]*=rb;
            for(int q=0;q<Q;++q){
                float dv[8];
                load8_f32<float>(dom+static_cast<int64_t>(q)*D,d8,dv);
                float rq=ra[q];
                for(int i=0;i<8;++i)rq=fmaf(dv[i],xv[i],rq);
                ra[q]=rq;
            }
            }
            blk_sum_multi<QM>(ra,sr[b&1],wid,lid,nw);
            if(tid==0)for(int q=0;q<Q;++q){
            float s=Sc[(m*NT+b)*Q+q];
            s_raw[b][q]=ra[q];
            s_sc[b][q]=s;
            s_w[b][q]=ptx_ex2(s*kLog2E-LSE2[m*Q+q]);
            }
            }
            __syncthreads();
            if(tid==0){
        float dw[QM],invd=1.0f/static_cast<float>(D);
        for(int q=0;q<Q;++q){
            float s=0;
            for(int b=0;b<NT;++b)s=fmaf(s_w[b][q],s_raw[b][q],s);
            dw[q]=s;
        }
        for(int b=0;b<NT;++b){
            float my=0;
            for(int q=0;q<Q;++q){
                float ds=s_w[b][q]*(s_raw[b][q]-dw[q]);
                s_ds[b][q]=ds*sc;
                my=fmaf(s_w[b][q],s_raw[b][q],fmaf(ds,s_sc[b][q],my));
            }
            s_my[b]=my*invd;
        }
        }
    __syncthreads();
    PS_T* dpr=ndp?(dP+m*D):nullptr;
    BS_T* dbb=ndb?(dB+m*static_cast<int64_t>(NF)*D):nullptr;
    for(int d8=tid;d8<nv8;d8+=blockDim.x){
        float gw[8];
        if(hnw)load8_f32<float>(NW,d8,gw);
        else for(int i=0;i<8;++i)gw[i]=1.0f;
        for(int b=0;b<NT;++b){
            bool isp=(b==NF);
            if(isp?!ndp:!ndb)continue;
            float dy[8]={0,0,0,0,0,0,0,0},xv[8],dx[8];
            for(int q=0;q<Q;++q){
                float w=s_w[b][q],dss=s_ds[b][q],dv[8],qv[8];
                load8_f32<float>(dom+static_cast<int64_t>(q)*D,d8,dv);
                load8_f32<float>(Qs+static_cast<int64_t>(q)*D,d8,qv);
                for(int i=0;i<8;++i)dy[i]=fmaf(w,dv[i],fmaf(dss,qv[i],dy[i]));
            }
            if(isp)load8_f32<PS_T>(pr,d8,xv);
            else load8_f32<BS_T>(bb+static_cast<int64_t>(b)*sbn,d8,xv);
            float rb=s_rs[b],my=s_my[b];
            for(int i=0;i<8;++i)dx[i]=rb*(dy[i]*gw[i]-my*(xv[i]*rb));
            if(isp)store8_f32<PS_T>(dpr,d8,dx);
            else store8_f32<BS_T>(dbb+static_cast<int64_t>(b)*D,d8,dx);
            }
            }
            }
// --- 4) MoE uint4 Permute/Reduce/Unpermute-Bwd & Softcapped SwiGLU ---
__global__ void __launch_bounds__(256, 4)
inkling2_moe_gather_permute_bf16_vec8_kernel(const BF16* __restrict__ Tok,const int64_t* __restrict__ Idx,BF16*
        __restrict__ Out,int64_t ns,int64_t H) {
    int64_t h8t=H>>3,i=static_cast<int64_t>(blockIdx.x)*256+threadIdx.x;
    if(i>=ns*h8t)return;
    int64_t r=i/h8t,h=(i-r*h8t)<<3;
    ptx_stg128(Out+r*H+h,ptx_ldg128(Tok+Idx[r]*H+h));
}
template <typename W_T> __global__ void __launch_bounds__(256, 4)
inkling2_moe_gather_reduce_bf16_vec8_kernel(const BF16* __restrict__ Src,const W_T* __restrict__ Wt,const int64_t*
        __restrict__ IM,BF16* __restrict__ Out,int64_t nt,int64_t ns,int64_t H,int tk,int hw) {
    int64_t h8t=H>>3,i=static_cast<int64_t>(blockIdx.x)*256+threadIdx.x;
    if(i>=nt*h8t)return;
    int64_t tok=i/h8t,h=(i-tok*h8t)<<3;
    float a[8]={0,0,0,0,0,0,0,0};
    for(int k=0;k<tk;++k){
        int64_t sr=IM[tok*tk+k];
        if(sr<ns){
            float v[8];
            VecT<BF16>::load128(Src+sr*H+h,v);
            float w=hw?to_f32(Wt[sr]):1.0f;
            for(int j=0;j<8;++j)a[j]=fmaf(v[j],w,a[j]);
        }
    }
    VecT<BF16>::store128(Out+tok*H+h,a);
    }
template <typename W_T> __global__ void __launch_bounds__(256, 2)
inkling2_moe_unpermute_bwd_bf16_vec8_kernel(const BF16* __restrict__ GO,const BF16* __restrict__ EO,const W_T*
        __restrict__ SW,const int64_t* __restrict__ Idx,BF16* __restrict__ GE,float* __restrict__ GW,int64_t ns,int64_t
        H,int64_t gos,int ngw) {
    __shared__ float sr[8];
    int64_t r=blockIdx.x;
    if(r>=ns)return;
    int tid=threadIdx.x,wid=tid>>5,lid=tid&31;
    float w=to_f32(SW[r]),gwa=0;
    const BF16 *gor=GO+Idx[r]*gos,*eor=EO+r*H;
    BF16* ger=GE+r*H;
    for(int h8=tid;h8<(H>>3);h8+=256){
        float gov[8],gev[8];
        VecT<BF16>::load128(gor+(h8<<3),gov);
        if(ngw){
            float eov[8];
            VecT<BF16>::load128(eor+(h8<<3),eov);
            for(int i=0;i<8;++i){
                gev[i]=gov[i]*w;
                gwa=fmaf(gov[i],eov[i],gwa);
            }
        }
        else for(int i=0;i<8;++i)gev[i]=gov[i]*w;
        VecT<BF16>::store128(ger+(h8<<3),gev);
    }
    if(ngw){
        gwa=warp_sum(gwa);
        if(lid==0)sr[wid]=gwa;
        __syncthreads();
        if(wid==0){
            float t=warp_sum((lid<8)?sr[lid]:0.0f);
            if(lid==0)GW[r]=t;
        }
    }
    }
__global__ void __launch_bounds__(256, 4)
inkling2_softcap_swiglu_fwd_bf16_vec8_kernel(const BF16* __restrict__ GU,BF16* __restrict__ Out,int64_t M,int64_t W,
        float gc,float igc,float uc,float iuc) {
    int64_t w8t=W>>3,i=static_cast<int64_t>(blockIdx.x)*256+threadIdx.x;
    if(i>=M*w8t)return;
    int64_t m=i/w8t,w=(i-m*w8t)<<3;
    float gv[8],uv[8],ov[8];
    VecT<BF16>::load128(GU+m*(2*W)+w,gv);
    VecT<BF16>::load128(GU+m*(2*W)+W+w,uv);
    for(int j=0;j<8;++j){
        float g=(gc>0)?(gc*ptx_tanh(gv[j]*igc)):gv[j],u=(uc>0)?(uc*ptx_tanh(uv[j]*iuc)):uv[j];
        ov[j]=(g*ptx_sig(gv[j]))*u;
    }
    VecT<BF16>::store128(Out+m*W+w,ov);
    }
__global__ void __launch_bounds__(256, 4)
inkling2_softcap_swiglu_bwd_bf16_vec8_kernel(const BF16* __restrict__ dO,const BF16* __restrict__ GU,BF16* __restrict__
        dGU,int64_t M,int64_t W,float gc,float igc,float uc,float iuc) {
    int64_t w8t=W>>3,i=static_cast<int64_t>(blockIdx.x)*256+threadIdx.x;
    if(i>=M*w8t)return;
    int64_t m=i/w8t,w=(i-m*w8t)<<3;
    float dov[8],gv[8],uv[8],dgv[8],duv[8];
    VecT<BF16>::load128(dO+m*W+w,dov);
    VecT<BF16>::load128(GU+m*(2*W)+w,gv);
    VecT<BF16>::load128(GU+m*(2*W)+W+w,uv);
    for(int j=0;j<8;++j){
        float tg=(gc>0)?ptx_tanh(gv[j]*igc):0,g=(gc>0)?(gc*tg):gv[j],dg=(gc>0)?(1-tg*tg):1,tu=(uc>0)?ptx_tanh(
                uv[j]*iuc):0,u=(uc>0)?(uc*tu):uv[j],du=(uc>0)?(1-tu*tu):1,s=ptx_sig(gv[j]);
        dgv[j]=dov[j]*u*(s*(dg+g*(1-s)));
        duv[j]=dov[j]*(g*s)*du;
    }
    VecT<BF16>::store128(dGU+m*(2*W)+w,dgv);
    VecT<BF16>::store128(dGU+m*(2*W)+W+w,duv);
    }
// --- 5) Single-Pass Strided Dual-RMSNorm+Concat (D<=3072, 288t exact D=2304, fused grad-accum) & Packed Tanh MessageGate ---
template <typename H_T,typename M_T,typename O_T> __global__ void __launch_bounds__(288, 2)
inkling2_dual_rmsnorm_concat_fwd_sm90_kernel(const H_T* __restrict__ H,const M_T* __restrict__ M,const float*
        __restrict__ W,O_T* __restrict__ Out,float* __restrict__ RH,float* __restrict__ RM,int64_t N,int64_t D,int64_t
        sh,int64_t sm,float eps,int hw) {
    __shared__ float s_h[16],s_m[16];
    int64_t r=blockIdx.x;
    if(r>=N)return;
    int tid=threadIdx.x,wid=tid>>5,lid=tid&31,nw=blockDim.x>>5,bt=blockDim.x;
    int64_t d4n=D>>2;
    const H_T* hr=H+r*sh; const M_T* mr=M+r*sm; O_T* orow=Out+r*(2*D); float hc[3][4],mc[3][4],ssh=0,ssm=0;
#pragma unroll
    for(int k=0;k<3;++k){
        int64_t d4=tid+k*bt;
        if(d4<d4n){
            load4_f32(hr,d4,hc[k][0],hc[k][1],hc[k][2],hc[k][3]);
            load4_f32(mr,d4,mc[k][0],mc[k][1],mc[k][2],mc[k][3]);
            for(int i=0;i<4;++i){
                ssh=fmaf(hc[k][i],hc[k][i],ssh);
                ssm=fmaf(mc[k][i],mc[k][i],ssm);
            }
        }
    }
    ssh=warp_sum(ssh);
    ssm=warp_sum(ssm);
    if(lid==0){
        s_h[wid]=ssh;
        s_m[wid]=ssm;
    }
    __syncthreads();
    if(wid==0){
        float th=warp_sum((lid<nw)?s_h[lid]:0.0f),tm=warp_sum((lid<nw)?s_m[lid]:0.0f);
        if(lid==0){
            float id=__fdividef(1.0f,static_cast<float>(D));
            float rh=ptx_rsqrt_p(th*id+eps),rm=ptx_rsqrt_p(tm*id+eps);
            s_h[0]=rh;
            s_m[0]=rm;
            RH[r]=rh;
            RM[r]=rm;
        }
    }
    __syncthreads();
    float rh=s_h[0],rm=s_m[0];
#pragma unroll
    for(int k=0;k<3;++k){
        int64_t d4=tid+k*bt;
        if(d4<d4n){
            float4 gw=hw?reinterpret_cast<const float4*>(W)[d4]:make_float4(1,1,1,1);
            store4_f32(orow,d4,hc[k][0]*rh*gw.x,hc[k][1]*rh*gw.y,hc[k][2]*rh*gw.z,hc[k][3]*rh*gw.w);
            store4_f32(orow+D,d4,mc[k][0]*rm*gw.x,mc[k][1]*rm*gw.y,mc[k][2]*rm*gw.z,mc[k][3]*rm*gw.w);
        }
    }
    }
template <typename DO_T,typename H_T,typename M_T> __global__ void __launch_bounds__(288, 2)
inkling2_dual_rmsnorm_concat_bwd_dx_sm90_kernel(const DO_T* __restrict__ dO,const H_T* __restrict__ H,const M_T*
        __restrict__ M,const float* __restrict__ W,const float* __restrict__ RH,const float* __restrict__ RM,H_T*
        __restrict__ dH,M_T* __restrict__ dM,int64_t N,int64_t D,int64_t sh,int64_t sm,int hw,int ndh,int ndm,int
        acch,int accm) {
    __shared__ float s_h[16],s_m[16];
    int64_t r=blockIdx.x;
    if(r>=N)return;
    int tid=threadIdx.x,wid=tid>>5,lid=tid&31,nw=blockDim.x>>5,bt=blockDim.x;
    int64_t d4n=D>>2;
    const DO_T* dor=dO+r*(2*D);
    const H_T* hr=H+r*sh;
    const M_T* mr=M+r*sm;
    float rh=RH[r],rm=RM[r],hc[3][4],mc[3][4],dhc[3][4],dmc[3][4],dhd=0,dmd=0;
#pragma unroll
    for(int k=0;k<3;++k){
        int64_t d4=tid+k*bt;
        if(d4<d4n){
            float4 gw=hw?reinterpret_cast<const float4*>(W)[d4]:make_float4(1,1,1,1);
            if(ndh){
                load4_f32(dor,d4,dhc[k][0],dhc[k][1],dhc[k][2],dhc[k][3]);
                load4_f32(hr,d4,hc[k][0],hc[k][1],hc[k][2],hc[k][3]);
                dhc[k][0]*=gw.x;
                dhc[k][1]*=gw.y;
                dhc[k][2]*=gw.z;
                dhc[k][3]*=gw.w;
                for(int i=0;i<4;++i)dhd=fmaf(dhc[k][i],hc[k][i],dhd);
            }
            if(ndm){
                load4_f32(dor+D,d4,dmc[k][0],dmc[k][1],dmc[k][2],dmc[k][3]);
                load4_f32(mr,d4,mc[k][0],mc[k][1],mc[k][2],mc[k][3]);
                dmc[k][0]*=gw.x;
                dmc[k][1]*=gw.y;
                dmc[k][2]*=gw.z;
                dmc[k][3]*=gw.w;
                for(int i=0;i<4;++i)dmd=fmaf(dmc[k][i],mc[k][i],dmd);
            }
        }
    }
    dhd=warp_sum(dhd);
    dmd=warp_sum(dmd);
    if(lid==0){
        s_h[wid]=dhd;
        s_m[wid]=dmd;
    }
    __syncthreads();
    if(wid==0){
        float th=warp_sum((lid<nw)?s_h[lid]:0.0f),tm=warp_sum((lid<nw)?s_m[lid]:0.0f);
        if(lid==0){
            float id=__fdividef(1.0f,static_cast<float>(D));
            s_h[0]=th*(rh*rh*id);
            s_m[0]=tm*(rm*rm*id);
        }
    }
    __syncthreads(); float ch=s_h[0],cm=s_m[0]; H_T* dhr=ndh?(dH+r*D):nullptr; M_T* dmr=ndm?(dM+r*D):nullptr;
#pragma unroll
    for(int k=0;k<3;++k){
        int64_t d4=tid+k*bt;
        if(d4<d4n){
            if(ndh){
                float g0=rh*(dhc[k][0]-ch*hc[k][0]),g1=rh*(dhc[k][1]-ch*hc[k][1]),g2=rh*(dhc[k][2]-ch*hc[k][2]),
                        g3=rh*(dhc[k][3]-ch*hc[k][3]);
                if(acch){
                    float a0,a1,a2,a3;
                    load4_f32(dhr,d4,a0,a1,a2,a3);
                    g0+=a0;
                    g1+=a1;
                    g2+=a2;
                    g3+=a3;
                }
                store4_f32(dhr,d4,g0,g1,g2,g3);
            }
            if(ndm){
                float g0=rm*(dmc[k][0]-cm*mc[k][0]),g1=rm*(dmc[k][1]-cm*mc[k][1]),g2=rm*(dmc[k][2]-cm*mc[k][2]),
                        g3=rm*(dmc[k][3]-cm*mc[k][3]);
                if(accm){
                    float a0,a1,a2,a3;
                    load4_f32(dmr,d4,a0,a1,a2,a3);
                    g0+=a0;
                    g1+=a1;
                    g2+=a2;
                    g3+=a3;
                }
                store4_f32(dmr,d4,g0,g1,g2,g3);
            }
        }
    }
    }
template <typename H_T,typename M_T,typename G_T> __global__ void __launch_bounds__(256, 4)
        inkling2_message_gate_combine_fwd_sm90_kernel(const H_T* __restrict__ H,const M_T* __restrict__ M,const G_T*
        __restrict__ FM,float* __restrict__ Out,int64_t N,int64_t D,int64_t sh,int64_t sm) {
    int64_t d4=D>>2,i4=static_cast<int64_t>(blockIdx.x)*256+threadIdx.x;
    if(i4>=N*d4)return;
    int64_t r=i4/d4,c4=i4-r*d4;
    float h0,h1,h2,h3,m0,m1,m2,m3,f0,f1,f2,f3,g0,g1,g2,g3;
    load4_f32(H+r*sh,c4,h0,h1,h2,h3);
    load4_f32(M+r*sm,c4,m0,m1,m2,m3);
    const G_T* fmr=FM+r*(2*D);
    load4_f32(fmr,c4,f0,f1,f2,f3);
    load4_f32(fmr+D,c4,g0,g1,g2,g3);
    store4_f32<float>(Out+r*D,c4,(1-ptx_tanh(f0))*h0+ptx_tanh(g0)*m0,(1-ptx_tanh(f1))*h1+ptx_tanh(g1)*m1,(1-ptx_tanh(
            f2))*h2+ptx_tanh(g2)*m2,(1-ptx_tanh(f3))*h3+ptx_tanh(g3)*m3);
}
template <typename H_T,typename M_T,typename G_T> __global__ void __launch_bounds__(256, 4)
        inkling2_message_gate_combine_bwd_sm90_kernel(const float* __restrict__ dO,const H_T* __restrict__ H,const M_T*
        __restrict__ M,const G_T* __restrict__ FM,H_T* __restrict__ dH,M_T* __restrict__ dM,G_T* __restrict__ dFM,
        int64_t N,int64_t D,int64_t sh,int64_t sm,int ndh,int ndm,int ndfm) {
    int64_t d4=D>>2,i4=static_cast<int64_t>(blockIdx.x)*256+threadIdx.x;
    if(i4>=N*d4)return;
    int64_t r=i4/d4,c4=i4-r*d4;
    float d0,d1,d2,d3,f0,f1,f2,f3,g0,g1,g2,g3;
    load4_f32<float>(dO+r*D,c4,d0,d1,d2,d3);
    const G_T* fmr=FM+r*(2*D);
    load4_f32(fmr,c4,f0,f1,f2,f3);
    load4_f32(fmr+D,c4,g0,g1,g2,g3);
    float tf0=ptx_tanh(f0),tf1=ptx_tanh(f1),tf2=ptx_tanh(f2),tf3=ptx_tanh(f3),tm0=ptx_tanh(g0),tm1=ptx_tanh(g1),
            tm2=ptx_tanh(g2),tm3=ptx_tanh(g3);
    if(ndh)store4_f32(dH+r*D,c4,d0*(1-tf0),d1*(1-tf1),d2*(1-tf2),d3*(1-tf3));
    if(ndm)store4_f32(dM+r*D,c4,d0*tm0,d1*tm1,d2*tm2,d3*tm3);
    if(ndfm){
        float h0,h1,h2,h3,m0,m1,m2,m3;
        load4_f32(H+r*sh,c4,h0,h1,h2,h3);
        load4_f32(M+r*sm,c4,m0,m1,m2,m3);
        G_T* dfmr=dFM+r*(2*D);
        store4_f32(dfmr,c4,-d0*h0*(1-tf0*tf0),-d1*h1*(1-tf1*tf1),-d2*h2*(1-tf2*tf2),-d3*h3*(1-tf3*tf3));
        store4_f32(dfmr+D,c4,d0*m0*(1-tm0*tm0),d1*m1*(1-tm1*tm1),d2*m2*(1-tm2*tm2),d3*m3*(1-tm3*tm3));
    }
}
// --- 6) Router: TopK-128, Counting Route Sort, DynConv, L2Clip, SigGate, AdamWBF16-SR ---
__global__ void __launch_bounds__(256, 4) inkling2_router_topk128_fwd_sm90_kernel(const float* __restrict__ L,const
        float* __restrict__ B,int64_t* __restrict__ Idx,float* __restrict__ Sc,float* __restrict__ Wt,int64_t T,int
        hb,float rsc,float eps) {
    __shared__ int si[8][8];
    __shared__ float ss[8][8];
    int tid=threadIdx.x,wid=tid>>5,l=tid&31;
    int64_t tok=static_cast<int64_t>(blockIdx.x)*8+wid;
    if(tok>=T)return;
    const float* r=L+tok*128;
    float s0=ptx_sig(r[l]),s1=ptx_sig(r[l+32]),s2=ptx_sig(r[l+64]),s3=ptx_sig(r[l+96]);
    float u0=hb?(s0+B[l]):s0,u1=hb?(s1+B[l+32]):s1,u2=hb?(s2+B[l+64]):s2,u3=hb?(s3+B[l+96]):s3;
#pragma unroll
    for(int k=0;k<8;++k){
        float bs=u0,bsc=s0;
        int bi=l;
        if(u1>bs){
            bs=u1;
            bi=l+32;
            bsc=s1;
        }
        if(u2>bs){
            bs=u2;
            bi=l+64;
            bsc=s2;
        }
        if(u3>bs){
            bs=u3;
            bi=l+96;
            bsc=s3;
        }
#pragma unroll
        for(int o=16;o>0;o>>=1){
            float os=__shfl_xor_sync(0xffffffffu,bs,o),osc=__shfl_xor_sync(0xffffffffu,bsc,o);
            int oi=__shfl_xor_sync(0xffffffffu,bi,o);
            if(os>bs||(os==bs&&oi<bi)){
                bs=os;
                bi=oi;
                bsc=osc;
            }
        }
        if(l==0){
            si[wid][k]=bi;
            ss[wid][k]=bsc;
        }
        if(bi==l)u0=-INFINITY;
        else if(bi==l+32)u1=-INFINITY;
        else if(bi==l+64)u2=-INFINITY;
        else if(bi==l+96)u3=-INFINITY;
        }
    __syncwarp();
    if(l<8){
        float sm=0;
        for(int k=0;k<8;++k)sm+=ss[wid][k];
        float sc=ss[wid][l];
        Idx[tok*8+l]=si[wid][l];
        Sc[tok*8+l]=sc;
        Wt[tok*8+l]=sc*__fdividef(rsc,sm+eps);
    }
    }
__global__ void __launch_bounds__(256, 4) inkling2_router_topk128_bwd_sm90_kernel(const float* __restrict__ GW,const
        int64_t* __restrict__ Idx,const float* __restrict__ Sc,const float* __restrict__ Wt,float* __restrict__ GL,
        int64_t T,int64_t E,float rsc,float eps) {
    int64_t tok=static_cast<int64_t>(blockIdx.x)*256+threadIdx.x;
    if(tok>=T)return;
    float sm=0,dot=0;
    for(int k=0;k<8;++k){
        sm+=Sc[tok*8+k];
        dot=fmaf(GW[tok*8+k],Wt[tok*8+k],dot);
    }
    float iz=__fdividef(1.0f,sm+eps);
    float* gl=GL+tok*E;
    for(int k=0;k<8;++k){
        float s=Sc[tok*8+k];
        gl[Idx[tok*8+k]]=((rsc*GW[tok*8+k]-dot)*iz)*s*(1-s);
    }
}
__global__ void __launch_bounds__(256, 4) inkling2_route_hist_sm90_kernel(const int64_t* __restrict__ Exp,int32_t*
        __restrict__ Hist,int64_t nr,int tk,int E) {
    __shared__ int32_t sh[512];
    int tid=threadIdx.x;
    for(int e=tid;e<E;e+=256)sh[e]=0;
    __syncthreads();
    int64_t rs=static_cast<int64_t>(blockIdx.x)*32,rem=nr-rs;
    int ns=((rem<32)?static_cast<int>(rem):32)*tk;
    for(int s=tid;s<ns;s+=256){
        int64_t e=Exp[rs*tk+s];
        if(e>=0&&e<E)atomicAdd(&sh[static_cast<int>(e)],1);
    }
    __syncthreads();
    int32_t* oh=Hist+static_cast<int64_t>(blockIdx.x)*E;
    for(int e=tid;e<E;e+=256)oh[e]=sh[e];
}
__global__ void __launch_bounds__(512, 1) inkling2_route_scan_sm90_kernel(const int32_t* __restrict__ Hist,int32_t*
        __restrict__ Offs,int32_t* __restrict__ BOffs,int32_t* __restrict__ Ok,int nb,int E,int64_t nv) {
    __shared__ int32_t st[512];
    int tid=threadIdx.x;
    int32_t tot=0;
    if(tid<E)for(int b=0;b<nb;++b)tot+=Hist[static_cast<int64_t>(b)*E+tid];
    st[tid]=tot;
    __syncthreads();
    for(int k=1;k<512;k<<=1){
        int32_t v=(tid>=k)?st[tid-k]:0;
        __syncthreads();
        st[tid]+=v;
        __syncthreads();
    }
    if(tid<E){
        int32_t ee=st[tid],run=ee-tot;
        Offs[tid]=ee;
        for(int b=0;b<nb;++b){
            BOffs[static_cast<int64_t>(b)*E+tid]=run;
            run+=Hist[static_cast<int64_t>(b)*E+tid];
        }
    }
    if(tid==0)Ok[0]=(static_cast<int64_t>((E>0)?st[E-1]:0)==nv)?1:0;
}
template <typename W_T> __global__ void __launch_bounds__(256, 2) inkling2_route_place_sm90_kernel(const int64_t*
        __restrict__ Exp,const W_T* __restrict__ W,const int32_t* __restrict__ BO,int32_t* __restrict__ Dest,int64_t*
        __restrict__ ST,W_T* __restrict__ SW,int64_t* __restrict__ SE,int64_t* __restrict__ IM,int64_t nr,int tk,int
        E,int32_t nv) {
    __shared__ int32_t se[512],sd[512];
    int tid=threadIdx.x;
    int64_t rs=static_cast<int64_t>(blockIdx.x)*32,rem=nr-rs,bs=rs*tk;
    int rh=(rem<32)?static_cast<int>(rem):32,ns=rh*tk;
    for(int s=tid;s<ns;s+=256){
        int64_t e=Exp[bs+s];
        se[s]=(e>=0&&e<E)?static_cast<int32_t>(e):-1;
        sd[s]=nv;
    }
    __syncthreads();
    const int32_t* bo=BO+static_cast<int64_t>(blockIdx.x)*E;
    for(int e=tid;e<E;e+=256){
        int32_t pos=bo[e];
        for(int s=0;s<ns;++s)if(se[s]==e){
            if(pos<nv){
                sd[s]=pos;
                ST[pos]=rs+(s/tk);
                SW[pos]=W[bs+s];
                SE[pos]=e;
            }
            ++pos;
        }
    }
    __syncthreads();
    for(int s=tid;s<ns;s+=256)Dest[bs+s]=sd[s];
    __syncthreads();
    if(tid<rh){
        int32_t* rd=sd+tid*tk;
        for(int i=1;i<tk;++i){
            int32_t k=rd[i],j=i-1;
            while(j>=0&&rd[j]>k){
                rd[j+1]=rd[j];
                --j;
            }
            rd[j+1]=k;
        }
        int64_t* im=IM+(rs+tid)*tk;
        for(int k=0;k<tk;++k)im[k]=rd[k];
    }
}
template <typename W_T> __global__ void __launch_bounds__(256, 4) inkling2_route_sort_bwd_sm90_kernel(const W_T*
        __restrict__ GSW,const int32_t* __restrict__ Dest,W_T* __restrict__ GW,int64_t ns,int32_t nv) {
    int64_t i=static_cast<int64_t>(blockIdx.x)*256+threadIdx.x;
    if(i>=ns)return;
    int32_t d=Dest[i];
    GW[i]=(d<nv)?GSW[d]:from_f32<W_T>(0.0f);
}
template <typename DW_T> __global__ void __launch_bounds__(128, 4) inkling2_dyn_sconv_bf16_fwd_kernel(const BF16*
        __restrict__ X,const float* __restrict__ SW,const DW_T* __restrict__ DW,const int64_t* __restrict__ Pos,BF16*
        __restrict__ Out,int64_t sxb,int64_t sxl,int64_t spb,int L,int D,int K,int nh,int hd,int nt,float isc,int hp) {
    int d=blockIdx.x*128+threadIdx.x;
    if(d>=D)return;
    int h=d/hd;
    int64_t pbt=blockIdx.y,b=pbt/nt,dws=static_cast<int64_t>(nh)*K;
    int ts=static_cast<int>(pbt%nt)*64;
    float sw0=(K>=1)?SW[d]:0,sw1=(K>=2)?SW[D+d]:0,sw2=(K>=3)?SW[2*D+d]:0,sw3=(K>=4)?SW[3*D+d]:0;
    const BF16* xb=X+b*sxb+d;
    BF16* ob=Out+b*sxb+d;
    const int64_t* pb=Pos+b*spb;
    const DW_T* dwb=DW+b*L*dws+static_cast<int64_t>(h)*K;
    auto ld=[&](int t){
        return(t>=0&&t<L)?__bfloat162float(xb[static_cast<int64_t>(t)*sxl]):0.0f;
    };
    float xm3=(K>=4)?ld(ts-3):0,xm2=(K>=3)?ld(ts-2):0,xm1=(K>=2)?ld(ts-1):0;
    for(int dt=0;dt<64;++dt){
        int t=ts+dt;
        if(t>=L)break;
        float x0=ld(t),a=x0;
        int p=hp?static_cast<int>(pb[t]):t;
        const DW_T* dwt=dwb+static_cast<int64_t>(t)*dws;
        if(K>=1)a+=(sw0+to_f32(dwt[0]))*x0;
        if(K>=2&&t>=1&&p>=1)a+=(sw1+to_f32(dwt[1]))*xm1;
        if(K>=3&&t>=2&&p>=2)a+=(sw2+to_f32(dwt[2]))*xm2;
        if(K>=4&&t>=3&&p>=3)a+=(sw3+to_f32(dwt[3]))*xm3;
        ob[static_cast<int64_t>(t)*sxl]=__float2bfloat16(a*isc);
        xm3=xm2;
        xm2=xm1;
        xm1=x0;
    }
}
template <typename DW_T> __global__ void __launch_bounds__(32, 16) inkling2_dyn_sconv_bf16_fwd_vec8_kernel(const BF16*
        __restrict__ X,const float* __restrict__ SW,const DW_T* __restrict__ DW,const int64_t* __restrict__ Pos,BF16*
        __restrict__ Out,int64_t sxb,int64_t sxl,int64_t spb,int L,int D,int K,int nh,int hd,int nt,float isc,int hp) {
    int db=(blockIdx.x*32+threadIdx.x)<<3;
    if(db>=D)return;
    int h=db/hd;
    int64_t pbt=blockIdx.y,b=pbt/nt,dws=static_cast<int64_t>(nh)*K;
    int ts=static_cast<int>(pbt%nt)*32;
    float sw0[8],sw1[8],sw2[8],sw3[8],xm3[8],xm2[8],xm1[8],x0[8];
    for(int i=0;i<8;++i){
        sw0[i]=(K>=1)?SW[db+i]:0;
        sw1[i]=(K>=2)?SW[D+db+i]:0;
        sw2[i]=(K>=3)?SW[2*D+db+i]:0;
        sw3[i]=(K>=4)?SW[3*D+db+i]:0;
    }
    const BF16* xb=X+b*sxb+db;
    BF16* ob=Out+b*sxb+db;
    const int64_t* pb=Pos+b*spb;
    const DW_T* dwb=DW+b*L*dws+static_cast<int64_t>(h)*K;
    auto ld=[&](int t,float d[8]){
        if(t>=0&&t<L)VecT<BF16>::load128(xb+static_cast<int64_t>(t)*sxl,d);
        else for(int i=0;i<8;++i)d[i]=0;
    };
    if(K>=4)ld(ts-3,xm3);
    if(K>=3)ld(ts-2,xm2);
    if(K>=2)ld(ts-1,xm1);
    for(int dt=0;dt<32;++dt){
        int t=ts+dt;
        if(t>=L)break;
        ld(t,x0);
        int p=hp?static_cast<int>(pb[t]):t;
        const DW_T* dwt=dwb+static_cast<int64_t>(t)*dws;
        float w0=(K>=1)?to_f32(dwt[0]):0,w1=(K>=2&&t>=1&&p>=1)?to_f32(dwt[1]):0,w2=(K>=3&&t>=2&&p>=2)?to_f32(
                dwt[2]):0,w3=(K>=4&&t>=3&&p>=3)?to_f32(dwt[3]):0,ov[8];
        for(int i=0;i<8;++i){
            float a=x0[i];
            if(K>=1)a+=(sw0[i]+w0)*x0[i];
            if(K>=2&&t>=1&&p>=1)a+=(sw1[i]+w1)*xm1[i];
            if(K>=3&&t>=2&&p>=2)a+=(sw2[i]+w2)*xm2[i];
            if(K>=4&&t>=3&&p>=3)a+=(sw3[i]+w3)*xm3[i];
            ov[i]=a*isc;
            xm3[i]=xm2[i];
            xm2[i]=xm1[i];
            xm1[i]=x0[i];
        }
        VecT<BF16>::store128(ob+static_cast<int64_t>(t)*sxl,ov);
    }
}
template <typename DW_T> __global__ void __launch_bounds__(128, 4) inkling2_dyn_sconv_bf16_bwd_dx_kernel(const BF16*
        __restrict__ dY,const BF16* __restrict__ X,const float* __restrict__ SW,const DW_T* __restrict__ DW,const
        int64_t* __restrict__ Pos,BF16* __restrict__ dX,float* __restrict__ dSP,int64_t sxb,int64_t sxl,int64_t spb,int
        L,int D,int K,int nh,int hd,int nt,float isc,int hp,int ndx,int nds) {
    int d=blockIdx.x*128+threadIdx.x;
    if(d>=D)return;
    int h=d/hd;
    int64_t pbt=blockIdx.y,b=pbt/nt,dws=static_cast<int64_t>(nh)*K;
    int ts=static_cast<int>(pbt%nt)*64;
    float sw0=(K>=1)?SW[d]:0,sw1=(K>=2)?SW[D+d]:0,sw2=(K>=3)?SW[2*D+d]:0,sw3=(K>=4)?SW[3*D+d]:0,ds0=0,ds1=0,ds2=0,
            ds3=0;
    const BF16 *dyb=dY+b*sxb+d,*xb=X+b*sxb+d;
    BF16* dxb=ndx?(dX+b*sxb+d):nullptr;
    const int64_t* pb=Pos+b*spb;
    const DW_T* dwb=DW+b*L*dws+static_cast<int64_t>(h)*K;
    auto ldy=[&](int t){
        return(t>=0&&t<L)?(__bfloat162float(dyb[static_cast<int64_t>(t)*sxl])*isc):0.0f;
    };
    auto lx=[&](int t){
        return(t>=0&&t<L)?__bfloat162float(xb[static_cast<int64_t>(t)*sxl]):0.0f;
    };
    for(int dt=0;dt<64;++dt){
        int t=ts+dt;
        if(t>=L)break;
        float dy0=ldy(t);
        if(ndx){
            float a=dy0;
            if(K>=1)a+=dy0*(sw0+to_f32(dwb[static_cast<int64_t>(t)*dws]));
            if(K>=2&&t+1<L&&(hp?static_cast<int>(pb[t+1]):t+1)>=1)a+=ldy(t+1)*(sw1+to_f32(dwb[static_cast<int64_t>(
                    t+1)*dws+1]));
            if(K>=3&&t+2<L&&(hp?static_cast<int>(pb[t+2]):t+2)>=2)a+=ldy(t+2)*(sw2+to_f32(dwb[static_cast<int64_t>(
                    t+2)*dws+2]));
            if(K>=4&&t+3<L&&(hp?static_cast<int>(pb[t+3]):t+3)>=3)a+=ldy(t+3)*(sw3+to_f32(dwb[static_cast<int64_t>(
                    t+3)*dws+3]));
            dxb[static_cast<int64_t>(t)*sxl]=__float2bfloat16(a);
        }
        if(nds){
            int p=hp?static_cast<int>(pb[t]):t;
            if(K>=1)ds0+=dy0*lx(t);
            if(K>=2&&t>=1&&p>=1)ds1+=dy0*lx(t-1);
            if(K>=3&&t>=2&&p>=2)ds2+=dy0*lx(t-2);
            if(K>=4&&t>=3&&p>=3)ds3+=dy0*lx(t-3);
        }
    }
    if(nds){
        float* sp=dSP+pbt*(static_cast<int64_t>(K)*D)+d;
        if(K>=1)sp[0]=ds0;
        if(K>=2)sp[D]=ds1;
        if(K>=3)sp[2*D]=ds2;
        if(K>=4)sp[3*D]=ds3;
    }
}
template <typename DW_T> __global__ void __launch_bounds__(256, 4) inkling2_dyn_sconv_bf16_bwd_ddyn_kernel(const BF16*
        __restrict__ dY,const BF16* __restrict__ X,const int64_t* __restrict__ Pos,DW_T* __restrict__ dDW,int64_t sxb,
        int64_t sxl,int64_t spb,int B,int L,int K,int nh,int hd,float isc,int hp) {
    int wid=threadIdx.x>>5,l=threadIdx.x&31;
    int64_t bth=static_cast<int64_t>(blockIdx.x)*8+wid;
    if(bth>=static_cast<int64_t>(B)*L*nh)return;
    int h=static_cast<int>(bth%nh);
    int64_t bt=bth/nh;
    int t=static_cast<int>(bt%L);
    int64_t b=bt/L;
    int p=hp?static_cast<int>(Pos[b*spb+t]):t,doff=h*hd;
    const BF16 *dyr=dY+b*sxb+static_cast<int64_t>(t)*sxl+doff,*xb=X+b*sxb+doff;
    float a0=0,a1=0,a2=0,a3=0;
    for(int c=l;c<hd;c+=32){
        float dv=__bfloat162float(dyr[c])*isc;
        if(K>=1)a0+=dv*__bfloat162float(xb[static_cast<int64_t>(t)*sxl+c]);
        if(K>=2&&t>=1&&p>=1)a1+=dv*__bfloat162float(xb[static_cast<int64_t>(t-1)*sxl+c]);
        if(K>=3&&t>=2&&p>=2)a2+=dv*__bfloat162float(xb[static_cast<int64_t>(t-2)*sxl+c]);
        if(K>=4&&t>=3&&p>=3)a3+=dv*__bfloat162float(xb[static_cast<int64_t>(t-3)*sxl+c]);
    }
    a0=warp_sum(a0);
    a1=warp_sum(a1);
    a2=warp_sum(a2);
    a3=warp_sum(a3);
    if(l==0){
        DW_T* op=dDW+bth*K;
        if(K>=1)op[0]=from_f32<DW_T>(a0);
        if(K>=2)op[1]=from_f32<DW_T>(a1);
        if(K>=3)op[2]=from_f32<DW_T>(a2);
        if(K>=4)op[3]=from_f32<DW_T>(a3);
    }
}
template <typename T,int TPR> __global__ void __launch_bounds__(256, 4) inkling2_l2_clip_fwd_kernel(const T*
        __restrict__ X,const float* __restrict__ W,T* __restrict__ Y,float* __restrict__ InvN,int64_t M,int D,int H,int
        S,int hi,int mode,float thr,float scl) {
    constexpr int V=VecT<T>::VEC,RPW=32/TPR;
    int tid=threadIdx.x,wid=tid>>5,lid=tid&31,rw=lid/TPR,cr=lid&(TPR-1);
    int64_t row=(static_cast<int64_t>(blockIdx.x)*8+wid)*RPW+rw;
    bool ok=(row<M);
    float xv[V],wv[V],ss=0;
    if(ok){
        VecT<T>::load128(X+row*D+cr*V,xv);
        if(mode>0){
            int h=hi?static_cast<int>(row%H):static_cast<int>((row/S)%H);
            const float* wp=W+h*D+cr*V;
            VecT<float>::load128(wp,wv);
            if constexpr(V==8)VecT<float>::load128(wp+4,wv+4);
        }
        for(int i=0;i<V;++i){
            float u=(mode==2)?(xv[i]*wv[i]):xv[i];
            ss=fmaf(u,u,ss);
        }
    }
    for(int o=TPR>>1;o>0;o>>=1)ss+=__shfl_xor_sync(0xffffffffu,ss,o);
    if(ok){
        float in=(ss>thr*thr)?ptx_rsqrt_p(ss):0.0f,sc=(in>0.0f)?(thr*scl*in):scl,yv[V];
        for(int i=0;i<V;++i)yv[i]=(mode>0)?(xv[i]*wv[i]*sc):(xv[i]*sc);
        VecT<T>::store128(Y+row*D+cr*V,yv);
        if(cr==0)InvN[row]=in;
    }
}
template <typename T,int TPR> __global__ void __launch_bounds__(256, 4) inkling2_l2_clip_bwd_kernel(const T*
        __restrict__ dY,const T* __restrict__ X,const float* __restrict__ W,const float* __restrict__ InvN,T*
        __restrict__ dX,int64_t M,int D,int H,int S,int hi,int mode,float thr,float scl) {
    constexpr int V=VecT<T>::VEC,RPW=32/TPR;
    int tid=threadIdx.x,wid=tid>>5,lid=tid&31,rw=lid/TPR,cr=lid&(TPR-1);
    int64_t row=(static_cast<int64_t>(blockIdx.x)*8+wid)*RPW+rw;
    bool ok=(row<M);
    float in=ok?InvN[row]:0.0f,dyv[V],xv[V],wv[V],dot=0;
    if(ok){
        VecT<T>::load128(dY+row*D+cr*V,dyv);
        if(mode>0){
            int h=hi?static_cast<int>(row%H):static_cast<int>((row/S)%H);
            const float* wp=W+h*D+cr*V;
            VecT<float>::load128(wp,wv);
            if constexpr(V==8)VecT<float>::load128(wp+4,wv+4);
        }
        if(in>0.0f){
            VecT<T>::load128(X+row*D+cr*V,xv);
            for(int i=0;i<V;++i){
                float u=(mode==2)?(xv[i]*wv[i]):xv[i],g=(mode==1)?(dyv[i]*wv[i]):dyv[i];
                dot=fmaf(g,u,dot);
            }
        }
    }
    for(int o=TPR>>1;o>0;o>>=1)dot+=__shfl_xor_sync(0xffffffffu,dot,o);
    if(ok){
        if(in>0.0f){
            float c=dot*in*in,s=thr*scl*in;
            for(int i=0;i<V;++i){
                float u=(mode==2)?(xv[i]*wv[i]):xv[i],g=(mode==1)?(dyv[i]*wv[i]):dyv[i],d=s*(g-c*u);
                dyv[i]=(mode==2)?(d*wv[i]):d;
            }
        }
        else if(mode>0||scl!=1.0f){
            for(int i=0;i<V;++i)dyv[i]=(mode>0)?(dyv[i]*wv[i]*scl):(dyv[i]*scl);
        }
        VecT<T>::store128(dX+row*D+cr*V,dyv);
    }
}
__global__ void __launch_bounds__(256, 4) inkling2_sig_gate_mul_fwd_bf16_kernel(const BF16* __restrict__ X,const BF16*
        __restrict__ G,BF16* __restrict__ Y,int64_t n8) {
    int64_t i=static_cast<int64_t>(blockIdx.x)*256+threadIdx.x;
    if(i>=n8)return;
    float xv[8],gv[8],yv[8];
    VecT<BF16>::load128(X+(i<<3),xv);
    VecT<BF16>::load128(G+(i<<3),gv);
    for(int k=0;k<8;++k)yv[k]=xv[k]*ptx_sig(gv[k]);
    VecT<BF16>::store128(Y+(i<<3),yv);
}
__global__ void __launch_bounds__(256, 4) inkling2_sig_gate_mul_bwd_bf16_kernel(const BF16* __restrict__ dY,const BF16*
        __restrict__ X,const BF16* __restrict__ G,BF16* __restrict__ dX,BF16* __restrict__ dG,int64_t n8,int ndx,int
        ndg) {
    int64_t i=static_cast<int64_t>(blockIdx.x)*256+threadIdx.x;
    if(i>=n8)return;
    float dv[8],xv[8],gv[8],dxv[8],dgv[8];
    VecT<BF16>::load128(dY+(i<<3),dv);
    VecT<BF16>::load128(X+(i<<3),xv);
    VecT<BF16>::load128(G+(i<<3),gv);
    for(int k=0;k<8;++k){
        float s=ptx_sig(gv[k]);
        dxv[k]=dv[k]*s;
        dgv[k]=dv[k]*xv[k]*s*(1.0f-s);
    }
    if(ndx)VecT<BF16>::store128(dX+(i<<3),dxv);
    if(ndg)VecT<BF16>::store128(dG+(i<<3),dgv);
}
__device__ __forceinline__ BF16 ptx_sr_bf16(float x,uint32_t n){
    return __float2bfloat16_rn(__uint_as_float((__float_as_uint(x)+n)&0xFFFF0000u));
}
__device__ __forceinline__ uint4 philox4_sr(uint32_t c0,uint32_t k0,uint32_t k1){uint32_t c1=0,c2=0,c3=0;
#pragma unroll
    for(int r=0;r<10;++r){
        uint32_t l0=0xD2511F53u*c0,h0=__umulhi(0xD2511F53u,c0),l1=0xCD9E8D57u*c2,h1=__umulhi(0xCD9E8D57u,c2);
        c0=h1^c1^k0;
        c1=l1;
        c2=h0^c3^k1;
        c3=l0;
        k0+=0x9E3779B9u;
        k1+=0xBB67AE85u;
    }
    return make_uint4(c0,c2,c1,c3);
    }
template <bool GBF> __global__ void __launch_bounds__(256, 4)
inkling2_adamw_bf16_sr_multi_kernel(const int64_t* __restrict__ meta,const float* __restrict__ hp,const int64_t*
        __restrict__ fblk,const float* __restrict__ gsf,const BF16* __restrict__ gsb,const bool* __restrict__ skip,int
        nt,int has_gs,int gs_bf16) {
    if(skip&&skip[0])return;
    int64_t bid=blockIdx.x;
    int lo=0,hi=nt-1;
    while(lo<hi){
        int mid=(lo+hi+1)>>1;
        if(fblk[mid]<=bid)lo=mid;
        else hi=mid-1;
    }
    const int64_t* mr=meta+static_cast<int64_t>(lo)*6;
    const float* hr=hp+static_cast<int64_t>(lo)*8;
    BF16 *pp=reinterpret_cast<BF16*>(mr[0]),*ea=reinterpret_cast<BF16*>(mr[2]),*eq=reinterpret_cast<BF16*>(mr[3]);
    int64_t n=mr[4],blk=bid-fblk[lo],o0=blk*2048+static_cast<int64_t>(threadIdx.x)*8;
    if(o0>=n)return;
    uint32_t k0=static_cast<uint32_t>(mr[5]),k1=static_cast<uint32_t>(static_cast<uint64_t>(mr[5])>>32),
            ln0=static_cast<uint32_t>(o0>>2);
    uint4 r0=philox4_sr(ln0,k0,k1),r1=philox4_sr(ln0+1u,k0,k1);
    uint32_t rv[8]={r0.x,r0.y,r0.z,r0.w,r1.x,r1.y,r1.z,r1.w};
    float b1=hr[0],b2=hr[1],ss=hr[2],bc2=hr[3],eps=hr[4],wd=hr[5],ob1=hr[6],ob2=hr[7],sc=has_gs?(
            gs_bf16?__bfloat162float(gsb[0]):gsf[0]):1.0f;
    if constexpr(GBF)sc=__bfloat162float(__float2bfloat16_rn(sc));
    const BF16* gb=GBF?reinterpret_cast<const BF16*>(mr[1]):nullptr;
    const float* gf=GBF?nullptr:reinterpret_cast<const float*>(mr[1]);
    bool v8=(o0+8<=n)&&((reinterpret_cast<uintptr_t>(pp)&15u)==0)&&((reinterpret_cast<uintptr_t>(ea)&15u)==0)&&((
            reinterpret_cast<uintptr_t>(eq)&15u)==0)&&((reinterpret_cast<uintptr_t>(GBF?static_cast<const void*>(
            gb):static_cast<const void*>(gf))&15u)==0);
    if(v8){
        float pv[8],gv[8],ev[8],qv[8];
        VecT<BF16>::load128(pp+o0,pv);
        VecT<BF16>::load128(ea+o0,ev);
        VecT<BF16>::load128(eq+o0,qv);
        if constexpr(GBF)VecT<BF16>::load128(gb+o0,gv);
        else{
            VecT<float>::load128(gf+o0,gv);
            VecT<float>::load128(gf+o0+4,gv+4);
        }
        auto triton_step=[&](float p_in,float ea_in,float eq_in){
            float out;
            asm(
                "{\n"
                "  .reg .f32 sq, d0, dn, nm, st, nst;\n"
                "  sqrt.approx.ftz.f32 sq, %1;\n"
                "  div.full.f32 d0, sq, %2;\n"
                "  add.f32 dn, %3, d0;\n"
                "  mul.f32 nm, %4, %5;\n"
                "  div.full.f32 st, nm, dn;\n"
                "  neg.f32 nst, st;\n"
                "  fma.rn.f32 %0, %6, %7, nst;\n"
                "}\n"
                :"=f"(out):"f"(eq_in),"f"(bc2),"f"(eps),"f"(ss),"f"(ea_in),"f"(wd),"f"(p_in)
            );
            return out;
        };
        BF16 qb[8],pb[8];
#pragma unroll
        for(int k=0;k<8;++k){
            float g=gv[k];
            if(has_gs){
                g=__fmul_rn(g,sc);
                if constexpr(GBF)g=__bfloat162float(__float2bfloat16_rn(g));
            }
            ev[k]=__fmaf_rn(ob1,g,__fmul_rn(b1,ev[k]));
            qv[k]=__fmaf_rn(__fmul_rn(ob2,g),g,__fmul_rn(b2,qv[k]));
            qb[k]=ptx_sr_bf16(qv[k],rv[k]>>16);
            pv[k]=triton_step(pv[k],ev[k],qv[k]);
            pb[k]=ptx_sr_bf16(pv[k],rv[k]&0xFFFFu);
        }
        auto pk2=[](BF16 a,BF16 b){
            return static_cast<uint32_t>(__bfloat16_as_ushort(a))|(static_cast<uint32_t>(__bfloat16_as_ushort(b))<<16);
        };
        VecT<BF16>::store128(ea+o0,ev);
        ptx_stg128(eq+o0,make_uint4(pk2(qb[0],qb[1]),pk2(qb[2],qb[3]),pk2(qb[4],qb[5]),pk2(qb[6],qb[7])));
        ptx_stg128(pp+o0,make_uint4(pk2(pb[0],pb[1]),pk2(pb[2],pb[3]),pk2(pb[4],pb[5]),pk2(pb[6],pb[7])));
        return;
        }
#pragma unroll
    for(int k=0;k<8;++k){
        int64_t i=o0+k;
        if(i>=n)break;
        float pv=__bfloat162float(pp[i]),gv=GBF?__bfloat162float(gb[i]):gf[i],ev=__bfloat162float(ea[i]),
                qv=__bfloat162float(eq[i]);
        if(has_gs){
            gv=__fmul_rn(gv,sc);
            if constexpr(GBF)gv=__bfloat162float(__float2bfloat16_rn(gv));
        }
        ev=__fmaf_rn(ob1,gv,__fmul_rn(b1,ev));
        qv=__fmaf_rn(__fmul_rn(ob2,gv),gv,__fmul_rn(b2,qv));
        ea[i]=__float2bfloat16_rn(ev);
        eq[i]=ptx_sr_bf16(qv,rv[k]>>16);
        asm(
            "{\n"
            "  .reg .f32 sq, d0, dn, nm, st, nst;\n"
            "  sqrt.approx.ftz.f32 sq, %1;\n"
            "  div.full.f32 d0, sq, %2;\n"
            "  add.f32 dn, %3, d0;\n"
            "  mul.f32 nm, %4, %5;\n"
            "  div.full.f32 st, nm, dn;\n"
            "  neg.f32 nst, st;\n"
            "  fma.rn.f32 %0, %6, %7, nst;\n"
            "}\n"
            :"=f"(pv):"f"(qv),"f"(bc2),"f"(eps),"f"(ss),"f"(ev),"f"(wd),"f"(pv)
        );
        pp[i]=ptx_sr_bf16(pv,rv[k]&0xFFFFu);
        }
        }
// --- 7) M-CTA Single-Pass Mixed-Dtype RMSNorm (0 B Spills!) & Softcap CE ---
template <typename T,typename W_T,bool HW,bool MF> __global__ void __launch_bounds__(288, 2)
rmsnorm_fwd_row_ptx_kernel(const T* __restrict__ X,const W_T* __restrict__ W,T* __restrict__ Y,float* __restrict__
        Rstd,int64_t M,int64_t D,float eps,float woff,int v128) {
    constexpr int V=VecT<T>::VEC;
    __shared__ float sm[16];
    int64_t r=blockIdx.x;
    if(r>=M)return;
    int tid=threadIdx.x,wid=tid>>5,lid=tid&31,nw=blockDim.x>>5,bt=blockDim.x;
    int64_t ro=r*D,nv=D/V;
    float invd=1.0f/static_cast<float>(D);
    if(v128&&nv<=768){ float xc[3][V],ss=0;
#pragma unroll
        for(int k=0;k<3;++k){
            int64_t v=tid+k*bt;
            if(v<nv){
                VecT<T>::load128(X+ro+v*V,xc[k]);
                for(int i=0;i<V;++i)ss=fmaf(xc[k][i],xc[k][i],ss);
            }
        }
        ss=warp_sum(ss);
        if(lid==0)sm[wid]=ss;
        __syncthreads();
        if(wid==0){
            float t=warp_sum((lid<nw)?sm[lid]:0.0f);
            if(lid==0){
                float rs=ptx_rsqrt(t*invd+eps);
                sm[0]=rs;
                Rstd[r]=rs;
            }
        }
        __syncthreads();
        float rs=sm[0];
#pragma unroll
        for(int k=0;k<3;++k){
            int64_t v=tid+k*bt;
            if(v<nv){
                float wv[V],yv[V];
                if(HW)load_w_vec<W_T,V>(W,v*V,wv);
                for(int i=0;i<V;++i){
                    float xh=xc[k][i]*rs,we=HW?(wv[i]+woff):1.0f;
                    if(!MF){
                        xh=VecT<T>::round_t(xh);
                        we=VecT<T>::round_t(we);
                    }
                    yv[i]=HW?(xh*we):xh;
                }
                VecT<T>::store128(Y+ro+v*V,yv);
            }
        }
        return;
        }
        float ss=0;
        for(int64_t c=tid;c<D;c+=bt){
        float x=to_f32(X[ro+c]);
        ss=fmaf(x,x,ss);
        }
    float rs=ptx_rsqrt(blk_sum<8>(ss,sm)*invd+eps);
    if(tid==0)Rstd[r]=rs;
    for(int64_t c=tid;c<D;c+=bt){
        float xh=to_f32(X[ro+c])*rs,we=HW?(to_f32(W[c])+woff):1.0f;
        if(!MF){
            xh=VecT<T>::round_t(xh);
            we=VecT<T>::round_t(we);
        }
        Y[ro+c]=from_f32<T>(HW?(xh*we):xh);
    }
    }
template <typename T,typename W_T,bool HW> __global__ void __launch_bounds__(288, 2)
rmsnorm_bwd_dx_row_ptx_kernel(const T* __restrict__ dY,const T* __restrict__ X,const W_T* __restrict__ W,const float*
        __restrict__ Rstd,T* __restrict__ dX,int64_t M,int64_t D,float woff,int v128) {
    constexpr int V=VecT<T>::VEC;
    __shared__ float sm[16];
    int64_t r=blockIdx.x;
    if(r>=M)return;
    int tid=threadIdx.x,wid=tid>>5,lid=tid&31,nw=blockDim.x>>5,bt=blockDim.x;
    int64_t ro=r*D,nv=D/V;
    float rs=Rstd[r],invd=1.0f/static_cast<float>(D);
    if(v128&&nv<=768){
        float xc[3][V],gc[3][V],dot=0;
#pragma unroll
        for(int k=0;k<3;++k){
            int64_t v=tid+k*bt;
            if(v<nv){
                float dyv[V],wv[V];
                VecT<T>::load128(X+ro+v*V,xc[k]);
                VecT<T>::load128(dY+ro+v*V,dyv);
                if(HW)load_w_vec<W_T,V>(W,v*V,wv);
                for(int i=0;i<V;++i){
                    float g=HW?(dyv[i]*(wv[i]+woff)):dyv[i];
                    gc[k][i]=g;
                    dot=fmaf(g,xc[k][i]*rs,dot);
                }
            }
        }
        dot=warp_sum(dot);
        if(lid==0)sm[wid]=dot;
        __syncthreads();
        if(wid==0){
            float t=warp_sum((lid<nw)?sm[lid]:0.0f);
            if(lid==0)sm[0]=t*invd;
        }
        __syncthreads();
        float c1=sm[0];
#pragma unroll
        for(int k=0;k<3;++k){
            int64_t v=tid+k*bt;
            if(v<nv){
                float dxv[V];
                for(int i=0;i<V;++i)dxv[i]=rs*(gc[k][i]-(xc[k][i]*rs)*c1);
                VecT<T>::store128(dX+ro+v*V,dxv);
            }
        }
        return;
        }
        float dot=0;
        for(int64_t c=tid;c<D;c+=bt)dot=fmaf(HW?(to_f32(dY[ro+c])*(to_f32(W[c])+woff)):to_f32(dY[ro+c]),to_f32(
                X[ro+c])*rs,dot);
    float c1=blk_sum<8>(dot,sm)*invd;
    for(int64_t c=tid;c<D;c+=bt){
        float xh=to_f32(X[ro+c])*rs,g=HW?(to_f32(dY[ro+c])*(to_f32(W[c])+woff)):to_f32(dY[ro+c]);
        dX[ro+c]=from_f32<T>(rs*(g-xh*c1));
    }
    }
template <typename T,typename W_T,bool HW,bool MF> __global__ void __launch_bounds__(128, 4)
rmsnorm_fwd_warp_ptx_kernel(const T* __restrict__ X,const W_T* __restrict__ W,T* __restrict__ Y,float* __restrict__
        Rstd,int64_t M,int64_t D,float eps,float woff) {
    constexpr int V=VecT<T>::VEC;
    int wid=threadIdx.x>>5,l=threadIdx.x&31;
    int64_t nv=D/V,gw=static_cast<int64_t>(blockIdx.x)*4+wid,tw=static_cast<int64_t>(gridDim.x)*4;
    float invd=1.0f/static_cast<float>(D),wr[V];
    if(HW&&l<nv){load_w_vec<W_T,V>(W,l*V,wr);for(int i=0;i<V;++i){wr[i]+=woff;if(!MF)wr[i]=VecT<T>::round_t(wr[i]);}}
    for(int64_t r=gw;r<M;r+=tw){
        float xr[V],ss=0;
        if(l<nv){
            VecT<T>::load128(X+r*D+l*V,xr);
            for(int i=0;i<V;++i)ss=fmaf(xr[i],xr[i],ss);
        }
        float rs=ptx_rsqrt(warp_sum(ss)*invd+eps);
        if(l==0)Rstd[r]=rs;
        if(l<nv){
            float yr[V];
            for(int i=0;i<V;++i){
                float xh=xr[i]*rs;
                if(!MF)xh=VecT<T>::round_t(xh);
                yr[i]=HW?(xh*wr[i]):xh;
            }
            VecT<T>::store128(Y+r*D+l*V,yr);
        }
    }
    }
template <typename T,typename W_T,bool HW> __global__ void __launch_bounds__(128, 4)
rmsnorm_bwd_warp_ptx_kernel(const T* __restrict__ dY,const T* __restrict__ X,const W_T* __restrict__ W,const float*
        __restrict__ Rstd,T* __restrict__ dX,int64_t M,int64_t D,float woff) {
    constexpr int V=VecT<T>::VEC;
    int wid=threadIdx.x>>5,l=threadIdx.x&31;
    int64_t nv=D/V,gw=static_cast<int64_t>(blockIdx.x)*4+wid,tw=static_cast<int64_t>(gridDim.x)*4;
    float invd=1.0f/static_cast<float>(D),wr[V];
    if(HW&&l<nv){
        load_w_vec<W_T,V>(W,l*V,wr);
        for(int i=0;i<V;++i)wr[i]+=woff;
    }
    for(int64_t r=gw;r<M;r+=tw){
        float rs=Rstd[r],xr[V],dyr[V],dot=0;
        if(l<nv){
            VecT<T>::load128(X+r*D+l*V,xr);
            VecT<T>::load128(dY+r*D+l*V,dyr);
            for(int i=0;i<V;++i)dot=fmaf(HW?(dyr[i]*wr[i]):dyr[i],xr[i]*rs,dot);
        }
        float c1=warp_sum(dot)*invd;
        if(l<nv){
            float dxr[V];
            for(int i=0;i<V;++i){
                float xh=xr[i]*rs,g=HW?(dyr[i]*wr[i]):dyr[i];
                dxr[i]=rs*(g-xh*c1);
            }
            VecT<T>::store128(dX+r*D+l*V,dxr);
        }
    }
    }
template <typename T,bool HSC,bool WG> __global__ void __launch_bounds__(512, 1)
rowwise_softcap_ce_inplace_ptx_kernel(T* __restrict__ L,const int64_t* __restrict__ Y,float* __restrict__ Loss,const
        float* __restrict__ RS,float* __restrict__ Co,int64_t nr,int64_t V,int64_t sr,int64_t ign,int64_t zend,float
        sc,float isc,float lsc,int hlsc,int hrs) {
    constexpr int VEC=VecT<T>::VEC;
    __shared__ float sm[16];
    int tid=threadIdx.x;
    for(int64_t r=blockIdx.x;r<nr;r+=gridDim.x){
        T* rp=L+r*sr;
        int64_t tgt=Y[r];
        bool ig=(tgt==ign)||(tgt<0)||(tgt>=V),vok=((reinterpret_cast<uintptr_t>(rp)&15u)==0u);
        int64_t nv=vok?(V/VEC):0,ts=nv*VEC;
        if(ig){
            if(tid==0){
                Loss[r]=0;
                if(Co)Co[r]=0;
            }
            if(WG){
                float z[VEC];
                for(int i=0;i<VEC;++i)z[i]=0;
                int64_t ze=(zend>V)?zend:V,zv=vok?(ze/VEC):0;
                for(int64_t v=tid;v<zv;v+=512)VecT<T>::store128(rp+v*VEC,z);
                for(int64_t c=zv*VEC+tid;c<ze;c+=512)rp[c]=from_f32<T>(0.0f);
            }
            continue;
        }
        float xt=to_f32(rp[tgt]); if(hlsc)xt*=lsc; float zy=HSC?(sc*ptx_tanh(xt*isc)):xt,mt=-INFINITY,lt=0; int bt=0;
        for(int64_t v=tid;v<nv;v+=512){
            float xv[VEC],vm=-INFINITY;
            int64_t bc=v*VEC;
            VecT<T>::load128(rp+bc,xv);
            for(int i=0;i<VEC;++i){
                float x=hlsc?(xv[i]*lsc):xv[i],z=HSC?(sc*ptx_tanh(x*isc)):x;
                xv[i]=z;
                vm=fmaxf(vm,z);
                if(Co&&((z>zy)||(z==zy&&(bc+i)<tgt)))bt=1;
            }
            if(vm>mt){
                lt=(mt==-INFINITY)?0.0f:(lt*ptx_ex2((mt-vm)*kLog2E));
                mt=vm;
            }
            for(int i=0;i<VEC;++i)lt+=ptx_ex2((xv[i]-mt)*kLog2E);
        }
        for(int64_t c=ts+tid;c<V;c+=512){
            float x=to_f32(rp[c]);
            if(hlsc)x*=lsc;
            float z=HSC?(sc*ptx_tanh(x*isc)):x;
            if(Co&&((z>zy)||(z==zy&&c<tgt)))bt=1;
            if(z>mt){
                lt=(mt==-INFINITY)?1.0f:(lt*ptx_ex2((mt-z)*kLog2E)+1.0f);
                mt=z;
            }
            else if(mt>-INFINITY)lt+=ptx_ex2((z-mt)*kLog2E);
        }
        float mr=blk_max<16>(mt,sm),lse=mr+logf(blk_sum<16>((mt>-INFINITY&&mr>-INFINITY)?(lt*ptx_ex2((
                mt-mr)*kLog2E)):0.0f,sm));
        int ab=Co?__syncthreads_or(bt):0;
        if(tid==0){
            Loss[r]=lse-zy;
            if(Co)Co[r]=ab?0.0f:1.0f;
        }
        if(WG){
            __syncthreads();
            float rs=hrs?RS[r]:1.0f;
            for(int64_t v=tid;v<nv;v+=512){
                float xv[VEC],dxv[VEC];
                int64_t bc=v*VEC;
                VecT<T>::load128(rp+bc,xv);
                for(int i=0;i<VEC;++i){
                    float x=hlsc?(xv[i]*lsc):xv[i],ist=((bc+i)==tgt)?1.0f:0.0f,dx;
                    if(HSC){
                        float t=ptx_tanh(x*isc);
                        dx=(ptx_ex2((sc*t-lse)*kLog2E)-ist)*(1-t*t);
                    }
                    else dx=ptx_ex2((x-lse)*kLog2E)-ist;
                    if(hlsc)dx*=lsc;
                    if(hrs)dx*=rs;
                    dxv[i]=dx;
                }
                VecT<T>::store128(rp+bc,dxv);
            }
            for(int64_t c=ts+tid;c<V;c+=512){
                float x=to_f32(rp[c]);
                if(hlsc)x*=lsc;
                float ist=(c==tgt)?1.0f:0.0f,dx;
                if(HSC){
                    float t=ptx_tanh(x*isc);
                    dx=(ptx_ex2((sc*t-lse)*kLog2E)-ist)*(1-t*t);
                }
                else dx=ptx_ex2((x-lse)*kLog2E)-ist;
                if(hlsc)dx*=lsc;
                if(hrs)dx*=rs;
                rp[c]=from_f32<T>(dx);
            }
            for(int64_t c=V+tid;c<zend;c+=512)rp[c]=from_f32<T>(0.0f);
            }
            }
            }
template <typename T> inline T* tp(torch::Tensor& t);
template <> inline float* tp<float>(torch::Tensor& t){
    return t.data_ptr<float>();
}
template <> inline BF16* tp<BF16>(torch::Tensor& t){
    return reinterpret_cast<BF16*>(t.data_ptr<at::BFloat16>());
}
template <> inline __half* tp<__half>(torch::Tensor& t){
    return reinterpret_cast<__half*>(t.data_ptr<at::Half>());
}
template <typename T> inline const T* tcp(const torch::Tensor& t);
template <> inline const float* tcp<float>(const torch::Tensor& t){
    return t.data_ptr<float>();
}
template <> inline const BF16* tcp<BF16>(const torch::Tensor& t){
    return reinterpret_cast<const BF16*>(t.data_ptr<at::BFloat16>());
}
template <> inline const __half* tcp<__half>(const torch::Tensor& t){
    return reinterpret_cast<const __half*>(t.data_ptr<at::Half>());
}
template <typename T,typename W_T> std::vector<torch::Tensor> launch_rn_fwd(torch::Tensor x,
        c10::optional<torch::Tensor> wo,float eps,float woff,bool mf){
    int64_t M=x.size(0),D=x.size(1);
    auto y=torch::empty_like(x),rstd=torch::empty({M},x.options().dtype(torch::kFloat32));
    if(M==0||D==0)return{y,rstd};
    bool hw=wo.has_value()&&wo.value().defined();
    const T* xp=tcp<T>(x);
    const W_T* wp=hw?tcp<W_T>(wo.value()):nullptr;
    T* yp=tp<T>(y);
    constexpr int V=VecT<T>::VEC;
    bool v128=((reinterpret_cast<uintptr_t>(xp)&15u)==0)&&((reinterpret_cast<uintptr_t>(yp)&15u)==0)&&(!hw||(
            reinterpret_cast<uintptr_t>(wp)&15u)==0)&&((D%V)==0);
    unsigned bt=(v128&&(D/V==288||D/V==576))?288u:256u;
    int di=x.device().index();
    int64_t gmax=static_cast<int64_t>(dev_sms(di))*16;
    cudaStream_t st=at::cuda::getCurrentCUDAStream(di);
    auto go=[&](auto hwt,auto mft){
        constexpr bool HW=decltype(hwt)::value,MF=decltype(mft)::value;
        if(v128&&D<=32*V)rmsnorm_fwd_warp_ptx_kernel<T,W_T,HW,MF><<<std::min<int64_t>((M+3)/4,gmax),128,0,st>>>(xp,wp,
                yp,rstd.data_ptr<float>(),M,D,eps,woff);
        else rmsnorm_fwd_row_ptx_kernel<T,W_T,HW,MF><<<static_cast<unsigned>(M),bt,0,st>>>(xp,wp,yp,
                rstd.data_ptr<float>(),M,D,eps,woff,v128?1:0);
    };
    if(hw){
        if(mf)go(std::true_type{},std::true_type{});
        else go(std::true_type{},std::false_type{});
    }
    else{
        if(mf)go(std::false_type{},std::true_type{});
        else go(std::false_type{},std::false_type{});
    }
    INK2_CK(cudaGetLastError());
    return{y,rstd};
}
template <typename T,typename W_T> std::vector<torch::Tensor> launch_rn_bwd(torch::Tensor dy,torch::Tensor x,
        c10::optional<torch::Tensor> wo,torch::Tensor rstd,float woff){
    int64_t M=x.size(0),D=x.size(1);
    bool hw=wo.has_value()&&wo.value().defined();
    auto dx=torch::empty_like(x);
    if(M==0||D==0)return{dx,torch::Tensor()};
    const T *dyp=tcp<T>(dy),*xp=tcp<T>(x);
    T* dxp=tp<T>(dx);
    const W_T* wp=hw?tcp<W_T>(wo.value()):nullptr;
    constexpr int V=VecT<T>::VEC;
    bool v128=((reinterpret_cast<uintptr_t>(dyp)&15u)==0)&&((reinterpret_cast<uintptr_t>(xp)&15u)==0)&&((
            reinterpret_cast<uintptr_t>(dxp)&15u)==0)&&(!hw||(reinterpret_cast<uintptr_t>(wp)&15u)==0)&&((D%V)==0);
    unsigned bt=(v128&&(D/V==288||D/V==576))?288u:256u;
    int di=x.device().index();
    int64_t gmax=static_cast<int64_t>(dev_sms(di))*16;
    cudaStream_t st=at::cuda::getCurrentCUDAStream(di);
    if(v128&&D<=32*V){
        if(hw)rmsnorm_bwd_warp_ptx_kernel<T,W_T,true><<<std::min<int64_t>((M+3)/4,gmax),128,0,st>>>(dyp,xp,wp,
                rstd.data_ptr<float>(),dxp,M,D,woff);
        else rmsnorm_bwd_warp_ptx_kernel<T,W_T,false><<<std::min<int64_t>((M+3)/4,gmax),128,0,st>>>(dyp,xp,wp,
                rstd.data_ptr<float>(),dxp,M,D,woff);
    }
    else{
        if(hw)rmsnorm_bwd_dx_row_ptx_kernel<T,W_T,true><<<static_cast<unsigned>(M),bt,0,st>>>(dyp,xp,wp,
                rstd.data_ptr<float>(),dxp,M,D,woff,v128?1:0);
        else rmsnorm_bwd_dx_row_ptx_kernel<T,W_T,false><<<static_cast<unsigned>(M),bt,0,st>>>(dyp,xp,wp,
                rstd.data_ptr<float>(),dxp,M,D,woff,v128?1:0);
    }
    INK2_CK(cudaGetLastError());
    return{dx,torch::Tensor()};
}
} // namespace
std::vector<torch::Tensor> inkling2_rel_flash_fwd_cuda(torch::Tensor q,torch::Tensor k,torch::Tensor v,torch::Tensor
        bias,torch::Tensor sinks,torch::Tensor first,torch::Tensor vkv,bool pad,double sc2){
    c10::cuda::CUDAGuard gd(q.device());
    int64_t B=q.size(0),HQ=q.size(1),S=q.size(2),D=q.size(3),HKV=k.size(1),E=bias.size(3);
    TORCH_CHECK(D==128&&q.scalar_type()==torch::kBFloat16);
    auto out=torch::empty({B,S,HQ,D},q.options()),lse2=torch::empty({B,HQ,S},q.options().dtype(torch::kFloat32));
    static uint64_t sf_mask=0;
    uint64_t bit=1ULL<<(q.device().index()&63);
    if(!(sf_mask&bit)){
        INK2_CK(cudaFuncSetAttribute(inkling2_rel_flash_fwd_sm90_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,
                102400));
        sf_mask|=bit;
    }
    inkling2_rel_flash_fwd_sm90_kernel<<<dim3((S+63)/64,B*HQ),128,102400,at::cuda::getCurrentCUDAStream()>>>(
            tcp<BF16>(q),tcp<BF16>(k),tcp<BF16>(v),tcp<BF16>(bias),tcp<BF16>(sinks),first.data_ptr<int32_t>(),
            vkv.data_ptr<int32_t>(),tp<BF16>(out),lse2.data_ptr<float>(),q.stride(0),q.stride(1),q.stride(2),k.stride(
            0),k.stride(1),k.stride(2),v.stride(0),v.stride(1),v.stride(2),bias.stride(0),bias.stride(1),bias.stride(
            2),sinks.stride(0),sinks.stride(1),sinks.stride(2),first.stride(0),vkv.stride(0),out.stride(0),out.stride(
            1),out.stride(2),lse2.stride(0),lse2.stride(1),S,HQ,HQ/HKV,E,sc2,pad?1:0);
    INK2_CK(cudaGetLastError());
    return{out,lse2};
}
std::vector<torch::Tensor> inkling2_rel_flash_bwd_cuda(torch::Tensor q,torch::Tensor k,torch::Tensor v,torch::Tensor
        bias,torch::Tensor sinks,torch::Tensor first,torch::Tensor vkv,torch::Tensor out,torch::Tensor lse2,
        torch::Tensor dout,bool pad,bool win,int64_t wspan,bool ndb,bool norest,double sc,double sc2){
    (void)norest;
    c10::cuda::CUDAGuard gd(q.device());
    int64_t B=q.size(0),HQ=q.size(1),S=q.size(2),HKV=k.size(1),E=bias.size(3);
    cudaStream_t st=at::cuda::getCurrentCUDAStream();
    auto del=torch::empty_like(lse2),dsk=torch::empty_like(sinks);
    inkling2_rel_bwd_prep_dsink_sm90_kernel<<<dim3((S+7)/8,B*HQ),128,0,st>>>(tcp<BF16>(out),tcp<BF16>(dout),tcp<BF16>(
            sinks),lse2.data_ptr<float>(),del.data_ptr<float>(),tp<BF16>(dsk),out.stride(0),out.stride(1),out.stride(
            2),dout.stride(0),dout.stride(1),dout.stride(2),sinks.stride(0),sinks.stride(1),sinks.stride(2),
            lse2.stride(0),lse2.stride(1),dsk.stride(0),dsk.stride(1),dsk.stride(2),S,HQ);
    auto al=[](const torch::Tensor& t){
        return(t.stride(1)==t.size(3)&&t.stride(2)>=t.size(1)*t.size(3))?torch::empty({t.size(0),t.size(2),t.size(1),
                t.size(3)},t.options()).transpose(1,2):torch::empty({t.size(0),t.size(1),t.size(2),t.size(3)},
                t.options());
    };
    auto dq=al(q),dk=al(k),dv=al(v);
    torch::Tensor db=ndb?al(bias):bias;
    static uint64_t sb_mask=0;
    uint64_t bit=1ULL<<(q.device().index()&63);
    if(!(sb_mask&bit)){
        INK2_CK(cudaFuncSetAttribute(inkling2_rel_bwd_dq_dbias_sm90_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,109568));
        INK2_CK(cudaFuncSetAttribute(inkling2_rel_bwd_dkdv_sm90_kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,
                109568));
        sb_mask|=bit;
    }
    inkling2_rel_bwd_dq_dbias_sm90_kernel<<<dim3((S+63)/64,B*HQ),128,109568,st>>>(tcp<BF16>(q),tcp<BF16>(k),tcp<BF16>(
            v),tcp<BF16>(bias),tcp<BF16>(dout),first.data_ptr<int32_t>(),vkv.data_ptr<int32_t>(),lse2.data_ptr<float>(
            ),del.data_ptr<float>(),tp<BF16>(dq),tp<BF16>(db),q.stride(0),q.stride(1),q.stride(2),k.stride(0),
            k.stride(1),k.stride(2),v.stride(0),v.stride(1),v.stride(2),bias.stride(0),bias.stride(1),bias.stride(2),
            dout.stride(0),dout.stride(1),dout.stride(2),first.stride(0),vkv.stride(0),lse2.stride(0),lse2.stride(1),
            dq.stride(0),dq.stride(1),dq.stride(2),db.stride(0),db.stride(1),db.stride(2),S,HQ,HQ/HKV,E,sc,sc2,
            pad?1:0,ndb?1:0);
    inkling2_rel_bwd_dkdv_sm90_kernel<<<dim3((S+63)/64,B*HKV),128,109568,st>>>(tcp<BF16>(q),tcp<BF16>(k),tcp<BF16>(v),
            tcp<BF16>(bias),tcp<BF16>(dout),first.data_ptr<int32_t>(),vkv.data_ptr<int32_t>(),lse2.data_ptr<float>(),
            del.data_ptr<float>(),tp<BF16>(dk),tp<BF16>(dv),q.stride(0),q.stride(1),q.stride(2),k.stride(0),k.stride(
            1),k.stride(2),v.stride(0),v.stride(1),v.stride(2),bias.stride(0),bias.stride(1),bias.stride(2),
            dout.stride(0),dout.stride(1),dout.stride(2),first.stride(0),vkv.stride(0),lse2.stride(0),lse2.stride(1),
            dk.stride(0),dk.stride(1),dk.stride(2),dv.stride(0),dv.stride(1),dv.stride(2),S,HKV,HQ/HKV,E,win?1:0,
            wspan,sc,sc2,pad?1:0);
    INK2_CK(cudaGetLastError());
    return{dq,dk,dv,db,dsk};
}
inline torch::Tensor align16_contig(const torch::Tensor& t){
    return (!t.is_contiguous() || (reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) != 0u) ? t.clone(
            at::MemoryFormat::Contiguous) : t;
}
torch::Tensor inkling2_sconv_fwd_cuda(torch::Tensor x,torch::Tensor w,torch::Tensor b,torch::Tensor pos,bool hb,bool
        hp,double isc){
    int64_t B=x.size(0),L=x.size(1),D=x.size(2),K=w.size(1),spb=(hp&&pos.size(0)>1)?pos.stride(0):0;
    int nt=(L+31)/32;
    TORCH_CHECK((D&7)==0&&1<=K&&K<=4&&B*nt<=65535,"inkling2_sconv_fwd_cuda requires D%8==0, 1<=K<=4, B*nt<=65535");
    if(x.numel()>0&&(x.stride(2)!=1||(x.stride(1)&7)!=0||(x.stride(0)&7)!=0||(reinterpret_cast<uintptr_t>(
            x.data_ptr())&15u)!=0))x=align16_contig(x);
    w=align16_contig(w);
    if(hb)b=align16_contig(b);
    auto out=torch::empty_like(x,at::MemoryFormat::Contiguous);
    if(B*L*D>0)inkling2_sconv_bf16_fwd_vec8_kernel<<<dim3(((D/8)+31)/32,B*nt),32,0,at::cuda::getCurrentCUDAStream()>>>(
            tcp<BF16>(x),tcp<BF16>(w),hb?tcp<BF16>(b):nullptr,hp?pos.data_ptr<int64_t>():nullptr,tp<BF16>(out),
            x.stride(0),x.stride(1),spb,L,D,K,nt,isc,hb?1:0,hp?1:0);
    INK2_CK(cudaGetLastError());
    return out;
}
std::vector<torch::Tensor> inkling2_sconv_bwd_cuda(torch::Tensor dy,torch::Tensor x,torch::Tensor w,torch::Tensor pos,
        bool hb,bool hp,double isc,bool ndw,bool ndb){
    int64_t B=x.size(0),L=x.size(1),D=x.size(2),K=w.size(1),spb=(hp&&pos.size(0)>1)?pos.stride(0):0;
    TORCH_CHECK((D&7)==0&&1<=K&&K<=4,"inkling2_sconv_bwd_cuda requires D%8==0 and 1<=K<=4");
    dy=align16_contig(dy);
    x=align16_contig(x);
    w=align16_contig(w);
    auto dx=torch::empty_like(x,at::MemoryFormat::Contiguous);
    cudaStream_t st=at::cuda::getCurrentCUDAStream();
    if(!ndw&&!ndb){
        int nt=(L+31)/32;
        TORCH_CHECK(B*nt<=65535,"inkling2_sconv_bwd_cuda requires B*nt<=65535");
        auto emp=torch::empty({0},x.options().dtype(torch::kFloat32));
        if(B*L*D>0)inkling2_sconv_bf16_bwd_dx_vec8_kernel<<<dim3(((D/8)+31)/32,B*nt),32,0,st>>>(tcp<BF16>(dy),
                tcp<BF16>(w),hp?pos.data_ptr<int64_t>():nullptr,tp<BF16>(dx),x.stride(0),x.stride(1),spb,L,D,K,nt,isc,
                hp?1:0);
        INK2_CK(cudaGetLastError());
        return{dx,emp,emp};
    }
    int nt=(L+63)/64;
    TORCH_CHECK(B*nt<=65535,"inkling2_sconv_bwd_cuda requires B*nt<=65535");
    auto dwp=torch::empty({B*nt,D,K},x.options().dtype(torch::kFloat32)),dbp=hb?torch::empty({B*nt,D},x.options(
            ).dtype(torch::kFloat32)):torch::empty({0},x.options().dtype(torch::kFloat32));
    if(B*L*D>0)inkling2_sconv_bf16_bwd_vec8_kernel<<<dim3(((D/8)+127)/128,B*nt),128,0,st>>>(tcp<BF16>(dy),tcp<BF16>(x),
            tcp<BF16>(w),hp?pos.data_ptr<int64_t>():nullptr,tp<BF16>(dx),dwp.data_ptr<float>(),
            hb?dbp.data_ptr<float>():nullptr,x.stride(0),x.stride(1),spb,L,D,K,nt,isc,hb?1:0,hp?1:0);
    INK2_CK(cudaGetLastError());
    return{dx,dwp,dbp};
}
std::vector<torch::Tensor> inkling2_block_attn_res_fwd_cuda(torch::Tensor bs,torch::Tensor ps,torch::Tensor q,
        torch::Tensor nw,bool hnw,double eps){
    int64_t M=ps.size(0),D=ps.size(1);
    int NF=bs.size(1),NT=NF+1,Q=q.size(0);
    float sc=1.0f/sqrtf(D);
    unsigned bt=((D>>3)<=288&&((D>>3)&31)==0&&(D>>3)>=32)?static_cast<unsigned>(D>>3):256u;
    auto rstd=torch::empty({M,NT},ps.options().dtype(torch::kFloat32)),lse2=torch::empty({M,Q},ps.options().dtype(
            torch::kFloat32)),scs=torch::empty({M,NT,Q},ps.options().dtype(torch::kFloat32)),out=torch::empty({M,Q,D},
            ps.options().dtype(torch::kFloat32));
    if(bs.numel()>0&&(bs.stride(2)!=1||(bs.stride(0)&7)!=0||(bs.stride(1)&7)!=0||(reinterpret_cast<uintptr_t>(
            bs.data_ptr())&15u)!=0))bs=align16_contig(bs);
    if(ps.numel()>0&&(ps.stride(1)!=1||(ps.stride(0)&7)!=0||(reinterpret_cast<uintptr_t>(ps.data_ptr(
            ))&15u)!=0))ps=align16_contig(ps);
    int64_t sbm=bs.numel()>0?bs.stride(0):0,sbn=bs.numel()>0?bs.stride(1):0,spm=ps.stride(0);
    const float* nwp=hnw?nw.data_ptr<float>():nullptr;
    cudaStream_t st=at::cuda::getCurrentCUDAStream();
    auto go=[&](auto bt_,auto pt,const auto* bp,const auto* pp,int64_t bm,int64_t bn,int64_t pm){
        using BT=decltype(bt_);
        using PT=decltype(pt);
        if(Q==1)inkling2_block_attn_res_fwd_q_sm90_kernel<BT,PT,1><<<M,bt,0,st>>>(bp,pp,q.data_ptr<float>(),nwp,
                rstd.data_ptr<float>(),lse2.data_ptr<float>(),scs.data_ptr<float>(),out.data_ptr<float>(),M,NF,NT,1,D,
                bm,bn,pm,eps,sc,hnw?1:0);
        else if(Q==2)inkling2_block_attn_res_fwd_q_sm90_kernel<BT,PT,2><<<M,bt,0,st>>>(bp,pp,q.data_ptr<float>(),nwp,
                rstd.data_ptr<float>(),lse2.data_ptr<float>(),scs.data_ptr<float>(),out.data_ptr<float>(),M,NF,NT,2,D,
                bm,bn,pm,eps,sc,hnw?1:0);
        else if(Q==4)inkling2_block_attn_res_fwd_q_sm90_kernel<BT,PT,4><<<M,bt,0,st>>>(bp,pp,q.data_ptr<float>(),nwp,
                rstd.data_ptr<float>(),lse2.data_ptr<float>(),scs.data_ptr<float>(),out.data_ptr<float>(),M,NF,NT,4,D,
                bm,bn,pm,eps,sc,hnw?1:0);
        else inkling2_block_attn_res_fwd_q_sm90_kernel<BT,PT,0><<<M,bt,0,st>>>(bp,pp,q.data_ptr<float>(),nwp,
                rstd.data_ptr<float>(),lse2.data_ptr<float>(),scs.data_ptr<float>(),out.data_ptr<float>(),M,NF,NT,Q,D,
                bm,bn,pm,eps,sc,hnw?1:0);
    };
    bool bbf=bs.scalar_type()==torch::kBFloat16,pbf=ps.scalar_type()==torch::kBFloat16,bf32=bs.scalar_type(
            )==torch::kFloat32,pf32=ps.scalar_type()==torch::kFloat32;
    if(bbf&&pf32)go(BF16{},float{},tcp<BF16>(bs),ps.data_ptr<float>(),sbm,sbn,spm);
    else if(bbf&&pbf)go(BF16{},BF16{},tcp<BF16>(bs),tcp<BF16>(ps),sbm,sbn,spm);
    else if(bf32&&pf32)go(float{},float{},bs.data_ptr<float>(),ps.data_ptr<float>(),sbm,sbn,spm);
    else if(bf32&&pbf)go(float{},BF16{},bs.data_ptr<float>(),tcp<BF16>(ps),sbm,sbn,spm);
    else{
        auto bf=bs.to(torch::kFloat32).contiguous(),pf=ps.to(torch::kFloat32).contiguous();
        go(float{},float{},bf.data_ptr<float>(),pf.data_ptr<float>(),bf.numel()>0?bf.stride(0):0,bf.numel(
                )>0?bf.stride(1):0,pf.stride(0));
    }
    INK2_CK(cudaGetLastError());
    return{out,rstd,lse2,scs};
}
std::vector<torch::Tensor> inkling2_block_attn_res_bwd_cuda(torch::Tensor bs,torch::Tensor ps,torch::Tensor q,
        torch::Tensor nw,torch::Tensor dout,torch::Tensor rstd,torch::Tensor lse2,torch::Tensor scs,bool hnw,bool ndb,
        bool ndp,bool ndq,bool ndnw){
    int64_t M=ps.size(0),D=ps.size(1);
    int NF=bs.size(1),NT=NF+1,Q=q.size(0);
    float sc=1.0f/sqrtf(D);
    unsigned bt=((D>>3)<=288&&((D>>3)&31)==0&&(D>>3)>=32)?static_cast<unsigned>(D>>3):256u;
    if(bs.numel()>0&&(bs.stride(2)!=1||(bs.stride(0)&7)!=0||(bs.stride(1)&7)!=0||(reinterpret_cast<uintptr_t>(
            bs.data_ptr())&15u)!=0))bs=align16_contig(bs);
    if(ps.numel()>0&&(ps.stride(1)!=1||(ps.stride(0)&7)!=0||(reinterpret_cast<uintptr_t>(ps.data_ptr(
            ))&15u)!=0))ps=align16_contig(ps);
    int64_t sbm=bs.numel()>0?bs.stride(0):0,sbn=bs.numel()>0?bs.stride(1):0,spm=ps.stride(0);
    const float* nwp=hnw?nw.data_ptr<float>():nullptr;
    cudaStream_t st=at::cuda::getCurrentCUDAStream();
    auto dbs=ndb?torch::empty({M,NF,D},bs.options()):torch::empty({0},bs.options()),dps=ndp?torch::empty({M,D},
            ps.options()):torch::empty({0},ps.options()),ef=torch::empty({0},dout.options());
    auto go=[&](auto bt_,auto pt,const auto* bp,const auto* pp,auto* dbp,auto* dpp,int64_t bm,int64_t bn,int64_t pm){
        using BT=decltype(bt_);
        using PT=decltype(pt);
        if(Q==1)inkling2_block_attn_res_bwd_dx_fused_sm90_kernel<BT,PT,1><<<M,bt,0,st>>>(bp,pp,q.data_ptr<float>(),
                nwp,dout.data_ptr<float>(),rstd.data_ptr<float>(),lse2.data_ptr<float>(),scs.data_ptr<float>(),dbp,
                dpp,M,NF,NT,1,D,bm,bn,pm,sc,hnw?1:0,ndb?1:0,ndp?1:0);
        else if(Q==2)inkling2_block_attn_res_bwd_dx_fused_sm90_kernel<BT,PT,2><<<M,bt,0,st>>>(bp,pp,q.data_ptr<float>(
                ),nwp,dout.data_ptr<float>(),rstd.data_ptr<float>(),lse2.data_ptr<float>(),scs.data_ptr<float>(),dbp,
                dpp,M,NF,NT,2,D,bm,bn,pm,sc,hnw?1:0,ndb?1:0,ndp?1:0);
        else if(Q==4)inkling2_block_attn_res_bwd_dx_fused_sm90_kernel<BT,PT,4><<<M,bt,0,st>>>(bp,pp,q.data_ptr<float>(
                ),nwp,dout.data_ptr<float>(),rstd.data_ptr<float>(),lse2.data_ptr<float>(),scs.data_ptr<float>(),dbp,
                dpp,M,NF,NT,4,D,bm,bn,pm,sc,hnw?1:0,ndb?1:0,ndp?1:0);
        else inkling2_block_attn_res_bwd_dx_fused_sm90_kernel<BT,PT,0><<<M,bt,0,st>>>(bp,pp,q.data_ptr<float>(),nwp,
                dout.data_ptr<float>(),rstd.data_ptr<float>(),lse2.data_ptr<float>(),scs.data_ptr<float>(),dbp,dpp,M,
                NF,NT,Q,D,bm,bn,pm,sc,hnw?1:0,ndb?1:0,ndp?1:0);
    };
    bool bbf=bs.scalar_type()==torch::kBFloat16,pbf=ps.scalar_type()==torch::kBFloat16,bf32=bs.scalar_type(
            )==torch::kFloat32,pf32=ps.scalar_type()==torch::kFloat32;
    if(bbf&&pf32)go(BF16{},float{},tcp<BF16>(bs),ps.data_ptr<float>(),ndb?tp<BF16>(dbs):nullptr,
            ndp?dps.data_ptr<float>():nullptr,sbm,sbn,spm);
    else if(bbf&&pbf)go(BF16{},BF16{},tcp<BF16>(bs),tcp<BF16>(ps),ndb?tp<BF16>(dbs):nullptr,ndp?tp<BF16>(dps):nullptr,
            sbm,sbn,spm);
    else if(bf32&&pf32)go(float{},float{},bs.data_ptr<float>(),ps.data_ptr<float>(),ndb?dbs.data_ptr<float>():nullptr,
            ndp?dps.data_ptr<float>():nullptr,sbm,sbn,spm);
    else if(bf32&&pbf)go(float{},BF16{},bs.data_ptr<float>(),tcp<BF16>(ps),ndb?dbs.data_ptr<float>():nullptr,
            ndp?tp<BF16>(dps):nullptr,sbm,sbn,spm);
    else{
        auto bf=bs.to(torch::kFloat32).contiguous(),pf=ps.to(torch::kFloat32).contiguous(),dbf=ndb?torch::empty({M,NF,
                D},bf.options()):torch::empty({0},bf.options()),dpf=ndp?torch::empty({M,D},pf.options()):torch::empty(
                {0},pf.options());
        go(float{},float{},bf.data_ptr<float>(),pf.data_ptr<float>(),ndb?dbf.data_ptr<float>():nullptr,
                ndp?dpf.data_ptr<float>():nullptr,bf.numel()>0?bf.stride(0):0,bf.numel()>0?bf.stride(1):0,pf.stride(
                0));
        if(ndb)dbs=dbf.to(bs.scalar_type());
        if(ndp)dps=dpf.to(ps.scalar_type());
    }
    INK2_CK(cudaGetLastError());
    (void)ndq;
    (void)ndnw;
    return{dbs,dps,ef,ef};
}
torch::Tensor inkling2_moe_gather_permute_cuda(torch::Tensor tok,torch::Tensor idx){
    tok=align16_contig(tok);
    int64_t ns=idx.size(0),H=tok.size(1);
    auto out=torch::empty({ns,H},tok.options());
    if(ns>0)inkling2_moe_gather_permute_bf16_vec8_kernel<<<(ns*(H>>3)+255)/256,256,0,at::cuda::getCurrentCUDAStream(
            )>>>(tcp<BF16>(tok),idx.data_ptr<int64_t>(),tp<BF16>(out),ns,H);
    INK2_CK(cudaGetLastError());
    return out;
}
torch::Tensor inkling2_moe_gather_reduce_cuda(torch::Tensor src,torch::Tensor w,torch::Tensor imap,int64_t tk,bool hw){
    src=align16_contig(src);
    int64_t nt=imap.size(0),ns=src.size(0),H=src.size(1);
    auto out=torch::empty({nt,H},src.options());
    if(nt==0)return out;
    unsigned blk=(nt*(H>>3)+255)/256;
    cudaStream_t st=at::cuda::getCurrentCUDAStream();
    if(hw&&w.scalar_type()==torch::kBFloat16)inkling2_moe_gather_reduce_bf16_vec8_kernel<BF16><<<blk,256,0,st>>>(
            tcp<BF16>(src),tcp<BF16>(w),imap.data_ptr<int64_t>(),tp<BF16>(out),nt,ns,H,tk,1);
    else{
        auto wf=hw?w.to(torch::kFloat32).contiguous():w;
        inkling2_moe_gather_reduce_bf16_vec8_kernel<float><<<blk,256,0,st>>>(tcp<BF16>(src),hw?wf.data_ptr<float>(
                ):nullptr,imap.data_ptr<int64_t>(),tp<BF16>(out),nt,ns,H,tk,hw?1:0);
    }
    INK2_CK(cudaGetLastError());
    return out;
}
std::vector<torch::Tensor> inkling2_moe_unpermute_bwd_cuda(torch::Tensor go,torch::Tensor eo,torch::Tensor sw,
        torch::Tensor idx,bool ngw){
    if(go.stride(1)!=1||(go.stride(0)&7)!=0||(reinterpret_cast<uintptr_t>(go.data_ptr())&15u)!=0)go=align16_contig(go);
    if(ngw)eo=align16_contig(eo);
    int64_t ns=idx.size(0),H=go.size(1);
    auto ge=torch::empty({ns,H},go.options()),gw=ngw?torch::empty({ns},sw.options().dtype(
            torch::kFloat32)):torch::empty({0},sw.options().dtype(torch::kFloat32));
    if(ns==0)return{ge,gw};
    cudaStream_t st=at::cuda::getCurrentCUDAStream();
    if(sw.scalar_type()==torch::kBFloat16)inkling2_moe_unpermute_bwd_bf16_vec8_kernel<BF16><<<ns,256,0,st>>>(
            tcp<BF16>(go),ngw?tcp<BF16>(eo):nullptr,tcp<BF16>(sw),idx.data_ptr<int64_t>(),tp<BF16>(ge),
            ngw?gw.data_ptr<float>():nullptr,ns,H,go.stride(0),ngw?1:0);
    else{
        auto wf=sw.to(torch::kFloat32).contiguous();
        inkling2_moe_unpermute_bwd_bf16_vec8_kernel<float><<<ns,256,0,st>>>(tcp<BF16>(go),ngw?tcp<BF16>(eo):nullptr,
                wf.data_ptr<float>(),idx.data_ptr<int64_t>(),tp<BF16>(ge),ngw?gw.data_ptr<float>():nullptr,ns,H,
                go.stride(0),ngw?1:0);
    }
    INK2_CK(cudaGetLastError());
    return{ge,gw};
}
torch::Tensor inkling2_softcap_swiglu_fwd_cuda(torch::Tensor gu,double gc,double uc){
    gu=align16_contig(gu);
    int64_t M=gu.size(0),W=gu.size(1)/2;
    auto out=torch::empty({M,W},gu.options());
    if(M>0&&W>0)inkling2_softcap_swiglu_fwd_bf16_vec8_kernel<<<(M*(W>>3)+255)/256,256,0,
            at::cuda::getCurrentCUDAStream()>>>(tcp<BF16>(gu),tp<BF16>(out),M,W,gc,gc>0?1.0f/gc:0,uc,uc>0?1.0f/uc:0);
    INK2_CK(cudaGetLastError());
    return out;
}
torch::Tensor inkling2_softcap_swiglu_bwd_cuda(torch::Tensor dout,torch::Tensor gu,double gc,double uc){
    dout=align16_contig(dout);
    gu=align16_contig(gu);
    int64_t M=gu.size(0),W=gu.size(1)/2;
    auto dgu=torch::empty_like(gu);
    if(M>0&&W>0)inkling2_softcap_swiglu_bwd_bf16_vec8_kernel<<<(M*(W>>3)+255)/256,256,0,
            at::cuda::getCurrentCUDAStream()>>>(tcp<BF16>(dout),tcp<BF16>(gu),tp<BF16>(dgu),M,W,gc,gc>0?1.0f/gc:0,uc,
            uc>0?1.0f/uc:0);
    INK2_CK(cudaGetLastError());
    return dgu;
}
std::vector<torch::Tensor> inkling2_dual_rmsnorm_concat_fwd_cuda(torch::Tensor h,torch::Tensor m,torch::Tensor w,bool
        hw,double eps,int64_t oc){
    int64_t N=h.size(0),D=h.size(1);
    auto out=torch::empty({N,2*D},h.options().dtype(oc==1?torch::kBFloat16:torch::kFloat32)),rh=torch::empty({N},
            h.options().dtype(torch::kFloat32)),rm=torch::empty({N},h.options().dtype(torch::kFloat32));
    if(N==0)return{out,rh,rm};
    if(h.stride(1)!=1||(h.stride(0)&3)!=0||(reinterpret_cast<uintptr_t>(h.data_ptr())&15u)!=0)h=align16_contig(h);
    if(m.stride(1)!=1||(m.stride(0)&3)!=0||(reinterpret_cast<uintptr_t>(m.data_ptr())&15u)!=0)m=align16_contig(m);
    int64_t sh=h.stride(0),sm=m.stride(0);
    const float* wp=hw?w.data_ptr<float>():nullptr;
    unsigned bt=(D==2304)?288u:256u;
    cudaStream_t st=at::cuda::getCurrentCUDAStream();
    bool hbf=h.scalar_type()==torch::kBFloat16,mbf=m.scalar_type()==torch::kBFloat16,hf32=h.scalar_type(
            )==torch::kFloat32,mf32=m.scalar_type()==torch::kFloat32,obf=(oc==1);
    if(hf32&&mf32&&obf)inkling2_dual_rmsnorm_concat_fwd_sm90_kernel<float,float,BF16><<<N,bt,0,st>>>(
            h.data_ptr<float>(),m.data_ptr<float>(),wp,tp<BF16>(out),rh.data_ptr<float>(),rm.data_ptr<float>(),N,D,sh,
            sm,eps,hw?1:0);
    else if(hbf&&mbf&&obf)inkling2_dual_rmsnorm_concat_fwd_sm90_kernel<BF16,BF16,BF16><<<N,bt,0,st>>>(tcp<BF16>(h),
            tcp<BF16>(m),wp,tp<BF16>(out),rh.data_ptr<float>(),rm.data_ptr<float>(),N,D,sh,sm,eps,hw?1:0);
    else if(hf32&&mf32&&!obf)inkling2_dual_rmsnorm_concat_fwd_sm90_kernel<float,float,float><<<N,bt,0,st>>>(
            h.data_ptr<float>(),m.data_ptr<float>(),wp,out.data_ptr<float>(),rh.data_ptr<float>(),rm.data_ptr<float>(
            ),N,D,sh,sm,eps,hw?1:0);
    else if(hbf&&mbf&&!obf)inkling2_dual_rmsnorm_concat_fwd_sm90_kernel<BF16,BF16,float><<<N,bt,0,st>>>(tcp<BF16>(h),
            tcp<BF16>(m),wp,out.data_ptr<float>(),rh.data_ptr<float>(),rm.data_ptr<float>(),N,D,sh,sm,eps,hw?1:0);
    else{
        auto hf=h.to(torch::kFloat32).contiguous(),mf=m.to(torch::kFloat32).contiguous();
        if(obf)inkling2_dual_rmsnorm_concat_fwd_sm90_kernel<float,float,BF16><<<N,bt,0,st>>>(hf.data_ptr<float>(),
                mf.data_ptr<float>(),wp,tp<BF16>(out),rh.data_ptr<float>(),rm.data_ptr<float>(),N,D,D,D,eps,hw?1:0);
        else inkling2_dual_rmsnorm_concat_fwd_sm90_kernel<float,float,float><<<N,bt,0,st>>>(hf.data_ptr<float>(),
                mf.data_ptr<float>(),wp,out.data_ptr<float>(),rh.data_ptr<float>(),rm.data_ptr<float>(),N,D,D,D,eps,
                hw?1:0);
    }
    INK2_CK(cudaGetLastError());
    return{out,rh,rm};
}
std::vector<torch::Tensor> inkling2_dual_rmsnorm_concat_bwd_cuda(torch::Tensor dout,torch::Tensor h,torch::Tensor m,
        torch::Tensor w,torch::Tensor rh,torch::Tensor rm,bool hw,bool ndh,bool ndm,bool ndw,
        c10::optional<torch::Tensor> dho,c10::optional<torch::Tensor> dmo){
    int64_t N=h.size(0),D=h.size(1);
    bool acch=ndh&&dho.has_value()&&dho.value().defined()&&dho.value().is_contiguous()&&dho.value().scalar_type(
            )==h.scalar_type()&&dho.value().size(0)==N&&dho.value().size(1)==D,accm=ndm&&dmo.has_value()&&dmo.value(
            ).defined()&&dmo.value().is_contiguous()&&dmo.value().scalar_type()==m.scalar_type()&&dmo.value().size(
            0)==N&&dmo.value().size(1)==D;
    auto dh=acch?dho.value():(ndh?torch::empty({N,D},h.options()):torch::empty({0},h.options())),dm=accm?dmo.value():(
            ndm?torch::empty({N,D},m.options()):torch::empty({0},m.options())),dwp=torch::empty({0},h.options().dtype(
            torch::kFloat32));
    (void)ndw;
    if(N==0||(!ndh&&!ndm))return{dh,dm,dwp};
    dout=align16_contig(dout);
    if(h.stride(1)!=1||(h.stride(0)&3)!=0||(reinterpret_cast<uintptr_t>(h.data_ptr())&15u)!=0)h=align16_contig(h);
    if(m.stride(1)!=1||(m.stride(0)&3)!=0||(reinterpret_cast<uintptr_t>(m.data_ptr())&15u)!=0)m=align16_contig(m);
    int64_t sh=h.stride(0),sm=m.stride(0);
    const float* wp=hw?w.data_ptr<float>():nullptr;
    unsigned bt=(D==2304)?288u:256u;
    cudaStream_t st=at::cuda::getCurrentCUDAStream();
    bool dbf=dout.scalar_type()==torch::kBFloat16,df32=dout.scalar_type()==torch::kFloat32,hbf=h.scalar_type(
            )==torch::kBFloat16,mbf=m.scalar_type()==torch::kBFloat16,hf32=h.scalar_type()==torch::kFloat32,
            mf32=m.scalar_type()==torch::kFloat32;
    if(dbf&&hf32&&mf32)inkling2_dual_rmsnorm_concat_bwd_dx_sm90_kernel<BF16,float,float><<<N,bt,0,st>>>(tcp<BF16>(
            dout),h.data_ptr<float>(),m.data_ptr<float>(),wp,rh.data_ptr<float>(),rm.data_ptr<float>(),
            ndh?dh.data_ptr<float>():nullptr,ndm?dm.data_ptr<float>():nullptr,N,D,sh,sm,hw?1:0,ndh?1:0,ndm?1:0,
            acch?1:0,accm?1:0);
    else if(dbf&&hbf&&mbf)inkling2_dual_rmsnorm_concat_bwd_dx_sm90_kernel<BF16,BF16,BF16><<<N,bt,0,st>>>(tcp<BF16>(
            dout),tcp<BF16>(h),tcp<BF16>(m),wp,rh.data_ptr<float>(),rm.data_ptr<float>(),ndh?tp<BF16>(dh):nullptr,
            ndm?tp<BF16>(dm):nullptr,N,D,sh,sm,hw?1:0,ndh?1:0,ndm?1:0,acch?1:0,accm?1:0);
    else if(df32&&hf32&&mf32)inkling2_dual_rmsnorm_concat_bwd_dx_sm90_kernel<float,float,float><<<N,bt,0,st>>>(
            dout.data_ptr<float>(),h.data_ptr<float>(),m.data_ptr<float>(),wp,rh.data_ptr<float>(),rm.data_ptr<float>(
            ),ndh?dh.data_ptr<float>():nullptr,ndm?dm.data_ptr<float>():nullptr,N,D,sh,sm,hw?1:0,ndh?1:0,ndm?1:0,
            acch?1:0,accm?1:0);
    else{
        auto df=dout.to(torch::kFloat32).contiguous(),hf=h.to(torch::kFloat32).contiguous(),mf=m.to(
                torch::kFloat32).contiguous(),dhf=ndh?torch::empty({N,D},hf.options()):torch::empty({0},hf.options()),
                dmf=ndm?torch::empty({N,D},mf.options()):torch::empty({0},mf.options());
        inkling2_dual_rmsnorm_concat_bwd_dx_sm90_kernel<float,float,float><<<N,bt,0,st>>>(df.data_ptr<float>(),
                hf.data_ptr<float>(),mf.data_ptr<float>(),wp,rh.data_ptr<float>(),rm.data_ptr<float>(),
                ndh?dhf.data_ptr<float>():nullptr,ndm?dmf.data_ptr<float>():nullptr,N,D,D,D,hw?1:0,ndh?1:0,ndm?1:0,0,
                0);
        if(ndh){
            if(acch)dh.add_(dhf.to(h.scalar_type()));
            else dh=dhf.to(h.scalar_type());
        }
        if(ndm){
            if(accm)dm.add_(dmf.to(m.scalar_type()));
            else dm=dmf.to(m.scalar_type());
        }
    }
    INK2_CK(cudaGetLastError());
    return{dh,dm,dwp};
}
torch::Tensor inkling2_message_gate_combine_fwd_cuda(torch::Tensor h,torch::Tensor m,torch::Tensor fm){
    int64_t N=h.size(0),D=h.size(1),n4=N*(D>>2);
    auto out=torch::empty({N,D},h.options().dtype(torch::kFloat32));
    if(n4==0)return out;
    if(h.stride(1)!=1||(h.stride(0)&3)!=0||(reinterpret_cast<uintptr_t>(h.data_ptr())&15u)!=0)h=align16_contig(h);
    if(m.stride(1)!=1||(m.stride(0)&3)!=0||(reinterpret_cast<uintptr_t>(m.data_ptr())&15u)!=0)m=align16_contig(m);
    fm=align16_contig(fm);
    int64_t sh=h.stride(0),sm=m.stride(0);
    unsigned blk=(n4+255)/256;
    cudaStream_t st=at::cuda::getCurrentCUDAStream();
    bool hbf=h.scalar_type()==torch::kBFloat16,mbf=m.scalar_type()==torch::kBFloat16,hf32=h.scalar_type(
            )==torch::kFloat32,mf32=m.scalar_type()==torch::kFloat32,gbf=fm.scalar_type()==torch::kBFloat16,
            gf32=fm.scalar_type()==torch::kFloat32;
    if(hf32&&mf32&&gbf)inkling2_message_gate_combine_fwd_sm90_kernel<float,float,BF16><<<blk,256,0,st>>>(
            h.data_ptr<float>(),m.data_ptr<float>(),tcp<BF16>(fm),out.data_ptr<float>(),N,D,sh,sm);
    else if(hbf&&mbf&&gbf)inkling2_message_gate_combine_fwd_sm90_kernel<BF16,BF16,BF16><<<blk,256,0,st>>>(tcp<BF16>(
            h),tcp<BF16>(m),tcp<BF16>(fm),out.data_ptr<float>(),N,D,sh,sm);
    else if(hf32&&mf32&&gf32)inkling2_message_gate_combine_fwd_sm90_kernel<float,float,float><<<blk,256,0,st>>>(
            h.data_ptr<float>(),m.data_ptr<float>(),fm.data_ptr<float>(),out.data_ptr<float>(),N,D,sh,sm);
    else if(hbf&&mbf&&gf32)inkling2_message_gate_combine_fwd_sm90_kernel<BF16,BF16,float><<<blk,256,0,st>>>(tcp<BF16>(
            h),tcp<BF16>(m),fm.data_ptr<float>(),out.data_ptr<float>(),N,D,sh,sm);
    else{
        auto hf=h.to(torch::kFloat32).contiguous(),mf=m.to(torch::kFloat32).contiguous(),fmf=fm.to(
                torch::kFloat32).contiguous();
        inkling2_message_gate_combine_fwd_sm90_kernel<float,float,float><<<blk,256,0,st>>>(hf.data_ptr<float>(),
                mf.data_ptr<float>(),fmf.data_ptr<float>(),out.data_ptr<float>(),N,D,D,D);
    }
    INK2_CK(cudaGetLastError());
    return out;
}
std::vector<torch::Tensor> inkling2_message_gate_combine_bwd_cuda(torch::Tensor dout,torch::Tensor h,torch::Tensor m,
        torch::Tensor fm,bool ndh,bool ndm,bool ndfm){
    int64_t N=h.size(0),D=h.size(1),n4=N*(D>>2);
    auto dh=ndh?torch::empty({N,D},h.options()):torch::empty({0},h.options()),dm=ndm?torch::empty({N,D},m.options(
            )):torch::empty({0},m.options()),dfm=ndfm?torch::empty({N,2*D},fm.options()):torch::empty({0},fm.options(
            ));
    if(n4==0)return{dh,dm,dfm};
    dout=align16_contig(dout);
    if(h.stride(1)!=1||(h.stride(0)&3)!=0||(reinterpret_cast<uintptr_t>(h.data_ptr())&15u)!=0)h=align16_contig(h);
    if(m.stride(1)!=1||(m.stride(0)&3)!=0||(reinterpret_cast<uintptr_t>(m.data_ptr())&15u)!=0)m=align16_contig(m);
    fm=align16_contig(fm);
    int64_t sh=h.stride(0),sm=m.stride(0);
    unsigned blk=(n4+255)/256;
    cudaStream_t st=at::cuda::getCurrentCUDAStream();
    bool hbf=h.scalar_type()==torch::kBFloat16,mbf=m.scalar_type()==torch::kBFloat16,hf32=h.scalar_type(
            )==torch::kFloat32,mf32=m.scalar_type()==torch::kFloat32,gbf=fm.scalar_type()==torch::kBFloat16,
            gf32=fm.scalar_type()==torch::kFloat32;
    if(hf32&&mf32&&gbf)inkling2_message_gate_combine_bwd_sm90_kernel<float,float,BF16><<<blk,256,0,st>>>(
            dout.data_ptr<float>(),h.data_ptr<float>(),m.data_ptr<float>(),tcp<BF16>(fm),ndh?dh.data_ptr<float>(
            ):nullptr,ndm?dm.data_ptr<float>():nullptr,ndfm?tp<BF16>(dfm):nullptr,N,D,sh,sm,ndh?1:0,ndm?1:0,ndfm?1:0);
    else if(hbf&&mbf&&gbf)inkling2_message_gate_combine_bwd_sm90_kernel<BF16,BF16,BF16><<<blk,256,0,st>>>(
            dout.data_ptr<float>(),tcp<BF16>(h),tcp<BF16>(m),tcp<BF16>(fm),ndh?tp<BF16>(dh):nullptr,ndm?tp<BF16>(
            dm):nullptr,ndfm?tp<BF16>(dfm):nullptr,N,D,sh,sm,ndh?1:0,ndm?1:0,ndfm?1:0);
    else if(hf32&&mf32&&gf32)inkling2_message_gate_combine_bwd_sm90_kernel<float,float,float><<<blk,256,0,st>>>(
            dout.data_ptr<float>(),h.data_ptr<float>(),m.data_ptr<float>(),fm.data_ptr<float>(),
            ndh?dh.data_ptr<float>():nullptr,ndm?dm.data_ptr<float>():nullptr,ndfm?dfm.data_ptr<float>():nullptr,N,D,
            sh,sm,ndh?1:0,ndm?1:0,ndfm?1:0);
    else if(hbf&&mbf&&gf32)inkling2_message_gate_combine_bwd_sm90_kernel<BF16,BF16,float><<<blk,256,0,st>>>(
            dout.data_ptr<float>(),tcp<BF16>(h),tcp<BF16>(m),fm.data_ptr<float>(),ndh?tp<BF16>(dh):nullptr,
            ndm?tp<BF16>(dm):nullptr,ndfm?dfm.data_ptr<float>():nullptr,N,D,sh,sm,ndh?1:0,ndm?1:0,ndfm?1:0);
    else{
        auto hf=h.to(torch::kFloat32).contiguous(),mf=m.to(torch::kFloat32).contiguous(),fmf=fm.to(
                torch::kFloat32).contiguous(),dhf=ndh?torch::empty({N,D},hf.options()):torch::empty({0},hf.options()),
                dmf=ndm?torch::empty({N,D},mf.options()):torch::empty({0},mf.options()),dfmf=ndfm?torch::empty({N,
                2*D},fmf.options()):torch::empty({0},fmf.options());
        inkling2_message_gate_combine_bwd_sm90_kernel<float,float,float><<<blk,256,0,st>>>(dout.data_ptr<float>(),
                hf.data_ptr<float>(),mf.data_ptr<float>(),fmf.data_ptr<float>(),ndh?dhf.data_ptr<float>():nullptr,
                ndm?dmf.data_ptr<float>():nullptr,ndfm?dfmf.data_ptr<float>():nullptr,N,D,D,D,ndh?1:0,ndm?1:0,
                ndfm?1:0);
        if(ndh)dh=dhf.to(h.scalar_type());
        if(ndm)dm=dmf.to(m.scalar_type());
        if(ndfm)dfm=dfmf.to(fm.scalar_type());
    }
    INK2_CK(cudaGetLastError());
    return{dh,dm,dfm};
}
std::vector<torch::Tensor> inkling2_router_topk128_fwd_cuda(torch::Tensor l,torch::Tensor b,bool hb,double rsc,double
        eps){
    int64_t T=l.size(0);
    auto idx=torch::empty({T,8},l.options().dtype(torch::kInt64)),sc=torch::empty({T,8},l.options().dtype(
            torch::kFloat32)),wt=torch::empty({T,8},l.options().dtype(torch::kFloat32));
    if(T>0)inkling2_router_topk128_fwd_sm90_kernel<<<(T+7)/8,256,0,at::cuda::getCurrentCUDAStream()>>>(
            l.data_ptr<float>(),hb?b.data_ptr<float>():nullptr,idx.data_ptr<int64_t>(),sc.data_ptr<float>(),
            wt.data_ptr<float>(),T,hb?1:0,rsc,eps);
    INK2_CK(cudaGetLastError());
    return{idx,sc,wt};
}
torch::Tensor inkling2_router_topk128_bwd_cuda(torch::Tensor gw,torch::Tensor idx,torch::Tensor sc,torch::Tensor wt,
        int64_t E,double rsc,double eps){
    int64_t T=gw.size(0);
    auto gl=torch::zeros({T,E},gw.options().dtype(torch::kFloat32));
    if(T>0)inkling2_router_topk128_bwd_sm90_kernel<<<(T+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(
            gw.data_ptr<float>(),idx.data_ptr<int64_t>(),sc.data_ptr<float>(),wt.data_ptr<float>(),gl.data_ptr<float>(
            ),T,E,rsc,eps);
    INK2_CK(cudaGetLastError());
    return gl;
}
std::vector<torch::Tensor> inkling2_route_sort_fwd_cuda(torch::Tensor exp,torch::Tensor w,int64_t E){
    int64_t nr=exp.size(0),tk=exp.size(1),ns=nr*tk;
    int nb=(nr+31)/32;
    auto o64=exp.options().dtype(torch::kInt64),o32=exp.options().dtype(torch::kInt32);
    auto offs=torch::zeros({E},o32),ok=torch::ones({1},o32),stok=torch::empty({ns},o64),sw=torch::empty({ns},
            w.options()),sexp=torch::empty({ns},o64),im=torch::empty({nr,tk},o64),dest=torch::empty({ns},o32);
    if(nr==0)return{stok,sw,sexp,offs,im,dest,ok};
    auto hist=torch::empty({nb,E},o32),boffs=torch::empty({nb,E},o32);
    cudaStream_t st=at::cuda::getCurrentCUDAStream();
    inkling2_route_hist_sm90_kernel<<<nb,256,0,st>>>(exp.data_ptr<int64_t>(),hist.data_ptr<int32_t>(),nr,tk,E);
    inkling2_route_scan_sm90_kernel<<<1,512,0,st>>>(hist.data_ptr<int32_t>(),offs.data_ptr<int32_t>(),
            boffs.data_ptr<int32_t>(),ok.data_ptr<int32_t>(),nb,E,ns);
    if(w.scalar_type()==torch::kBFloat16)inkling2_route_place_sm90_kernel<BF16><<<nb,256,0,st>>>(
            exp.data_ptr<int64_t>(),tcp<BF16>(w),boffs.data_ptr<int32_t>(),dest.data_ptr<int32_t>(),
            stok.data_ptr<int64_t>(),tp<BF16>(sw),sexp.data_ptr<int64_t>(),im.data_ptr<int64_t>(),nr,tk,E,ns);
    else{
        auto wf=w.to(torch::kFloat32).contiguous(),swf=torch::empty({ns},w.options().dtype(torch::kFloat32));
        inkling2_route_place_sm90_kernel<float><<<nb,256,0,st>>>(exp.data_ptr<int64_t>(),wf.data_ptr<float>(),
                boffs.data_ptr<int32_t>(),dest.data_ptr<int32_t>(),stok.data_ptr<int64_t>(),swf.data_ptr<float>(),
                sexp.data_ptr<int64_t>(),im.data_ptr<int64_t>(),nr,tk,E,ns);
        sw=(w.scalar_type()==torch::kFloat32)?swf:swf.to(w.scalar_type());
    }
    INK2_CK(cudaGetLastError());
    return{stok,sw,sexp,offs,im,dest,ok};
}
torch::Tensor inkling2_route_sort_bwd_cuda(torch::Tensor gsw,torch::Tensor dest,int64_t nv){
    int64_t ns=dest.numel();
    auto gw=torch::empty({ns},gsw.options());
    if(ns==0)return gw;
    cudaStream_t st=at::cuda::getCurrentCUDAStream();
    if(gsw.scalar_type()==torch::kBFloat16)inkling2_route_sort_bwd_sm90_kernel<BF16><<<(ns+255)/256,256,0,st>>>(
            tcp<BF16>(gsw),dest.data_ptr<int32_t>(),tp<BF16>(gw),ns,nv);
    else{
        auto gf=gsw.to(torch::kFloat32).contiguous(),of=torch::empty({ns},gsw.options().dtype(torch::kFloat32));
        inkling2_route_sort_bwd_sm90_kernel<float><<<(ns+255)/256,256,0,st>>>(gf.data_ptr<float>(),
                dest.data_ptr<int32_t>(),of.data_ptr<float>(),ns,nv);
        gw=(gsw.scalar_type()==torch::kFloat32)?of:of.to(gsw.scalar_type());
    }
    INK2_CK(cudaGetLastError());
    return gw;
}
torch::Tensor inkling2_dyn_sconv_fwd_cuda(torch::Tensor x,torch::Tensor sw,torch::Tensor dw,torch::Tensor pos,int64_t
        nh,bool hp,double isc){
    int64_t B=x.size(0),L=x.size(1),D=x.size(2),K=sw.size(0),spb=(hp&&pos.size(0)>1)?pos.stride(0):0;
    int hd=D/nh;
    auto out=torch::empty_like(x),swf=(sw.scalar_type()==torch::kFloat32&&sw.is_contiguous())?sw:sw.to(
            torch::kFloat32).contiguous();
    cudaStream_t st=at::cuda::getCurrentCUDAStream();
    bool v8=((hd&7)==0)&&((D&7)==0)&&((x.stride(1)&7)==0)&&((x.stride(0)&7)==0)&&((reinterpret_cast<uintptr_t>(
            x.data_ptr())&15u)==0)&&((reinterpret_cast<uintptr_t>(out.data_ptr())&15u)==0);
    if(v8){
        int nt=(L+31)/32;
        dim3 g(((D>>3)+31)/32,B*nt);
        if(dw.scalar_type()==torch::kBFloat16)inkling2_dyn_sconv_bf16_fwd_vec8_kernel<BF16><<<g,32,0,st>>>(tcp<BF16>(
                x),swf.data_ptr<float>(),tcp<BF16>(dw),hp?pos.data_ptr<int64_t>():nullptr,tp<BF16>(out),x.stride(0),
                x.stride(1),spb,L,D,K,nh,hd,nt,isc,hp?1:0);
        else{
            auto dwf=dw.to(torch::kFloat32).contiguous();
            inkling2_dyn_sconv_bf16_fwd_vec8_kernel<float><<<g,32,0,st>>>(tcp<BF16>(x),swf.data_ptr<float>(),
                    dwf.data_ptr<float>(),hp?pos.data_ptr<int64_t>():nullptr,tp<BF16>(out),x.stride(0),x.stride(1),
                    spb,L,D,K,nh,hd,nt,isc,hp?1:0);
        }
    }
    else{
        int nt=(L+63)/64;
        dim3 g((D+127)/128,B*nt);
        if(dw.scalar_type()==torch::kBFloat16)inkling2_dyn_sconv_bf16_fwd_kernel<BF16><<<g,128,0,st>>>(tcp<BF16>(x),
                swf.data_ptr<float>(),tcp<BF16>(dw),hp?pos.data_ptr<int64_t>():nullptr,tp<BF16>(out),x.stride(0),
                x.stride(1),spb,L,D,K,nh,hd,nt,isc,hp?1:0);
        else{
            auto dwf=dw.to(torch::kFloat32).contiguous();
            inkling2_dyn_sconv_bf16_fwd_kernel<float><<<g,128,0,st>>>(tcp<BF16>(x),swf.data_ptr<float>(),
                    dwf.data_ptr<float>(),hp?pos.data_ptr<int64_t>():nullptr,tp<BF16>(out),x.stride(0),x.stride(1),
                    spb,L,D,K,nh,hd,nt,isc,hp?1:0);
        }
    }
    INK2_CK(cudaGetLastError());
    return out;
}
std::vector<torch::Tensor> inkling2_dyn_sconv_bwd_cuda(torch::Tensor dy,torch::Tensor x,torch::Tensor sw,torch::Tensor
        dw,torch::Tensor pos,int64_t nh,bool hp,double isc,bool ndx,bool nds,bool ndd){
    int64_t B=x.size(0),L=x.size(1),D=x.size(2),K=sw.size(0),spb=(hp&&pos.size(0)>1)?pos.stride(0):0;
    int nt=(L+63)/64,hd=D/nh;
    cudaStream_t st=at::cuda::getCurrentCUDAStream();
    auto dx=ndx?torch::empty_like(x):torch::empty({0},x.options()),dsp=nds?torch::empty({B*nt,K,D},x.options().dtype(
            torch::kFloat32)):torch::empty({0},x.options().dtype(torch::kFloat32)),ddw=ndd?torch::empty_like(
            dw):torch::empty({0},dw.options());
    if(ndx||nds){
        auto swf=sw.to(torch::kFloat32).contiguous();
        dim3 g((D+127)/128,B*nt);
        if(dw.scalar_type()==torch::kBFloat16)inkling2_dyn_sconv_bf16_bwd_dx_kernel<BF16><<<g,128,0,st>>>(tcp<BF16>(
                dy),tcp<BF16>(x),swf.data_ptr<float>(),tcp<BF16>(dw),hp?pos.data_ptr<int64_t>():nullptr,ndx?tp<BF16>(
                dx):nullptr,nds?dsp.data_ptr<float>():nullptr,x.stride(0),x.stride(1),spb,L,D,K,nh,hd,nt,isc,hp?1:0,
                ndx?1:0,nds?1:0);
        else{
            auto dwf=dw.to(torch::kFloat32).contiguous();
            inkling2_dyn_sconv_bf16_bwd_dx_kernel<float><<<g,128,0,st>>>(tcp<BF16>(dy),tcp<BF16>(x),
                    swf.data_ptr<float>(),dwf.data_ptr<float>(),hp?pos.data_ptr<int64_t>():nullptr,ndx?tp<BF16>(
                    dx):nullptr,nds?dsp.data_ptr<float>():nullptr,x.stride(0),x.stride(1),spb,L,D,K,nh,hd,nt,isc,
                    hp?1:0,ndx?1:0,nds?1:0);
        }
    }
    if(ndd){
        int64_t bth=B*L*nh;
        unsigned blk=(bth+7)/8;
        if(dw.scalar_type()==torch::kBFloat16)inkling2_dyn_sconv_bf16_bwd_ddyn_kernel<BF16><<<blk,256,0,st>>>(
                tcp<BF16>(dy),tcp<BF16>(x),hp?pos.data_ptr<int64_t>():nullptr,tp<BF16>(ddw),x.stride(0),x.stride(1),
                spb,B,L,K,nh,hd,isc,hp?1:0);
        else{
            auto ddf=torch::empty_like(dw,dw.options().dtype(torch::kFloat32));
            inkling2_dyn_sconv_bf16_bwd_ddyn_kernel<float><<<blk,256,0,st>>>(tcp<BF16>(dy),tcp<BF16>(x),
                    hp?pos.data_ptr<int64_t>():nullptr,ddf.data_ptr<float>(),x.stride(0),x.stride(1),spb,B,L,K,nh,hd,
                    isc,hp?1:0);
            ddw=(dw.scalar_type()==torch::kFloat32)?ddf:ddf.to(dw.scalar_type());
        }
    }
    INK2_CK(cudaGetLastError());
    return{dx,dsp,ddw};
}
std::vector<torch::Tensor> inkling2_l2_clip_fwd_cuda(torch::Tensor x,c10::optional<torch::Tensor> wo,int64_t H,int64_t
        S,bool hi,int64_t mode,double thr,double scl){
    int64_t M=x.size(0),D=x.size(1);
    auto y=torch::empty_like(x),in=torch::empty({M},x.options().dtype(torch::kFloat32));
    if(M==0)return{y,in};
    cudaStream_t st=at::cuda::getCurrentCUDAStream();
    const float* wp=(mode>0&&wo.has_value()&&wo.value().defined())?wo.value().data_ptr<float>():nullptr;
    auto go=[&](auto tag){
        using T=decltype(tag);
        int nv=D/VecT<T>::VEC;
        auto ln=[&](auto tpr){
            constexpr int R=256/decltype(tpr)::value;
            inkling2_l2_clip_fwd_kernel<T,decltype(tpr)::value><<<(M+R-1)/R,256,0,st>>>(tcp<T>(x),wp,tp<T>(y),
                    in.data_ptr<float>(),M,D,H,S,hi?1:0,mode,thr,scl);
        };
        if(nv==2)ln(std::integral_constant<int,2>{});
        else if(nv==4)ln(std::integral_constant<int,4>{});
        else if(nv==8)ln(std::integral_constant<int,8>{});
        else if(nv==16)ln(std::integral_constant<int,16>{});
        else ln(std::integral_constant<int,32>{});
    };
    if(x.scalar_type()==torch::kBFloat16)go(BF16{});
    else go(float{});
    INK2_CK(cudaGetLastError());
    return{y,in};
}
torch::Tensor inkling2_l2_clip_bwd_cuda(torch::Tensor dy,torch::Tensor x,c10::optional<torch::Tensor> wo,torch::Tensor
        invn,int64_t H,int64_t S,bool hi,int64_t mode,double thr,double scl){
    int64_t M=x.size(0),D=x.size(1);
    auto dx=torch::empty_like(x);
    if(M==0)return dx;
    cudaStream_t st=at::cuda::getCurrentCUDAStream();
    const float* wp=(mode>0&&wo.has_value()&&wo.value().defined())?wo.value().data_ptr<float>():nullptr;
    auto go=[&](auto tag){
        using T=decltype(tag);
        int nv=D/VecT<T>::VEC;
        auto ln=[&](auto tpr){
            constexpr int R=256/decltype(tpr)::value;
            inkling2_l2_clip_bwd_kernel<T,decltype(tpr)::value><<<(M+R-1)/R,256,0,st>>>(tcp<T>(dy),tcp<T>(x),wp,
                    invn.data_ptr<float>(),tp<T>(dx),M,D,H,S,hi?1:0,mode,thr,scl);
        };
        if(nv==2)ln(std::integral_constant<int,2>{});
        else if(nv==4)ln(std::integral_constant<int,4>{});
        else if(nv==8)ln(std::integral_constant<int,8>{});
        else if(nv==16)ln(std::integral_constant<int,16>{});
        else ln(std::integral_constant<int,32>{});
    };
    if(x.scalar_type()==torch::kBFloat16)go(BF16{});
    else go(float{});
    INK2_CK(cudaGetLastError());
    return dx;
}
torch::Tensor inkling2_sig_gate_mul_fwd_cuda(torch::Tensor x,torch::Tensor g){
    int64_t n8=x.numel()>>3;
    auto y=torch::empty_like(x);
    if(n8>0)inkling2_sig_gate_mul_fwd_bf16_kernel<<<(n8+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(tcp<BF16>(
            x),tcp<BF16>(g),tp<BF16>(y),n8);
    INK2_CK(cudaGetLastError());
    return y;
}
std::vector<torch::Tensor> inkling2_sig_gate_mul_bwd_cuda(torch::Tensor dy,torch::Tensor x,torch::Tensor g,bool ndx,
        bool ndg){
    int64_t n8=x.numel()>>3;
    auto dx=ndx?torch::empty_like(x):torch::empty({0},x.options()),dg=ndg?torch::empty_like(g):torch::empty({0},
            g.options());
    if(n8>0&&(ndx||ndg))inkling2_sig_gate_mul_bwd_bf16_kernel<<<(n8+255)/256,256,0,at::cuda::getCurrentCUDAStream(
            )>>>(tcp<BF16>(dy),tcp<BF16>(x),tcp<BF16>(g),ndx?tp<BF16>(dx):nullptr,ndg?tp<BF16>(dg):nullptr,n8,ndx?1:0,
            ndg?1:0);
    INK2_CK(cudaGetLastError());
    return{dx,dg};
}
void inkling2_adamw_bf16_sr_multi_cuda(torch::Tensor meta,torch::Tensor hp,torch::Tensor fblk,
        c10::optional<torch::Tensor> gs,c10::optional<torch::Tensor> sk,int64_t nt,int64_t tb,bool gbf){
    if(nt<=0||tb<=0)return;
    c10::cuda::CUDAGuard gd(meta.device());
    bool hgs=gs.has_value()&&gs.value().defined(),gsb=hgs&&gs.value().scalar_type()==torch::kBFloat16;
    const float* gsf=(hgs&&!gsb)?gs.value().data_ptr<float>():nullptr;
    const BF16* gsbp=gsb?tcp<BF16>(gs.value()):nullptr;
    const bool* skp=(sk.has_value()&&sk.value().defined())?sk.value().data_ptr<bool>():nullptr;
    cudaStream_t st=at::cuda::getCurrentCUDAStream(meta.device().index());
    if(gbf)inkling2_adamw_bf16_sr_multi_kernel<true><<<static_cast<unsigned>(tb),256,0,st>>>(meta.data_ptr<int64_t>(),
            hp.data_ptr<float>(),fblk.data_ptr<int64_t>(),gsf,gsbp,skp,nt,hgs?1:0,gsb?1:0);
    else inkling2_adamw_bf16_sr_multi_kernel<false><<<static_cast<unsigned>(tb),256,0,st>>>(meta.data_ptr<int64_t>(),
            hp.data_ptr<float>(),fblk.data_ptr<int64_t>(),gsf,gsbp,skp,nt,hgs?1:0,gsb?1:0);
    INK2_CK(cudaGetLastError());
}
std::vector<torch::Tensor> rmsnorm_fwd_cuda(torch::Tensor x,c10::optional<torch::Tensor> wo,double eps,double woff,bool
        mf){
    c10::cuda::CUDAGuard g(x.device());
    bool hw=wo.has_value()&&wo.value().defined();
    auto xd=x.scalar_type(),wd=hw?wo.value().scalar_type():xd;
    if(xd==torch::kBFloat16)return(wd==torch::kFloat32)?launch_rn_fwd<BF16,float>(x,wo,eps,woff,
            mf):launch_rn_fwd<BF16,BF16>(x,hw&&wd!=torch::kBFloat16?c10::optional<torch::Tensor>(wo.value().to(
            torch::kBFloat16)):wo,eps,woff,mf);
    if(xd==torch::kHalf)return(wd==torch::kFloat32)?launch_rn_fwd<__half,float>(x,wo,eps,woff,
            mf):launch_rn_fwd<__half,__half>(x,hw&&wd!=torch::kHalf?c10::optional<torch::Tensor>(wo.value().to(
            torch::kHalf)):wo,eps,woff,mf);
    if(wd==torch::kBFloat16)return launch_rn_fwd<float,BF16>(x,wo,eps,woff,mf);
    return(wd==torch::kHalf)?launch_rn_fwd<float,__half>(x,wo,eps,woff,mf):launch_rn_fwd<float,float>(x,wo,eps,woff,
            mf);
}
std::vector<torch::Tensor> rmsnorm_bwd_cuda(torch::Tensor dy,torch::Tensor x,c10::optional<torch::Tensor> wo,
        torch::Tensor rstd,double woff,bool ndw){
    (void)ndw;
    c10::cuda::CUDAGuard g(x.device());
    bool hw=wo.has_value()&&wo.value().defined();
    auto xd=x.scalar_type(),wd=hw?wo.value().scalar_type():xd;
    if(xd==torch::kBFloat16)return(wd==torch::kFloat32)?launch_rn_bwd<BF16,float>(dy,x,wo,rstd,
            woff):launch_rn_bwd<BF16,BF16>(dy,x,hw&&wd!=torch::kBFloat16?c10::optional<torch::Tensor>(wo.value().to(
            torch::kBFloat16)):wo,rstd,woff);
    if(xd==torch::kHalf)return(wd==torch::kFloat32)?launch_rn_bwd<__half,float>(dy,x,wo,rstd,
            woff):launch_rn_bwd<__half,__half>(dy,x,hw&&wd!=torch::kHalf?c10::optional<torch::Tensor>(wo.value().to(
            torch::kHalf)):wo,rstd,woff);
    if(wd==torch::kBFloat16)return launch_rn_bwd<float,BF16>(dy,x,wo,rstd,woff);
    return(wd==torch::kHalf)?launch_rn_bwd<float,__half>(dy,x,wo,rstd,woff):launch_rn_bwd<float,float>(dy,x,wo,rstd,
            woff);
}
void rowwise_softcap_ce_inplace_cuda(torch::Tensor l,torch::Tensor y,torch::Tensor loss,c10::optional<torch::Tensor>
        rso,c10::optional<torch::Tensor> coo,int64_t ign,int64_t zend,double sc,bool hsc,double lsc,bool hlsc,bool
        hrs,bool wg){
    c10::cuda::CUDAGuard guard(l.device());
    int64_t nr=l.size(0),V=l.size(1);
    if(nr==0||V==0)return;
    float isc=hsc?(1.0f/static_cast<float>(sc)):0.0f;
    const float* rs=(hrs&&rso.has_value()&&rso.value().defined())?rso.value().data_ptr<float>():nullptr;
    float* co=(coo.has_value()&&coo.value().defined())?coo.value().data_ptr<float>():nullptr;
    int64_t g=std::min<int64_t>(nr,static_cast<int64_t>(dev_sms(l.device().index()))*4);
    cudaStream_t st=at::cuda::getCurrentCUDAStream(l.device().index());
    auto go=[&](auto tag){
        using T=decltype(tag);
        if(hsc&&wg)rowwise_softcap_ce_inplace_ptx_kernel<T,true,true><<<g,512,0,st>>>(tp<T>(l),y.data_ptr<int64_t>(),
                loss.data_ptr<float>(),rs,co,nr,V,l.stride(0),ign,zend,sc,isc,lsc,hlsc?1:0,hrs?1:0);
        else if(hsc)rowwise_softcap_ce_inplace_ptx_kernel<T,true,false><<<g,512,0,st>>>(tp<T>(l),y.data_ptr<int64_t>(
                ),loss.data_ptr<float>(),rs,co,nr,V,l.stride(0),ign,zend,sc,isc,lsc,hlsc?1:0,hrs?1:0);
        else if(wg)rowwise_softcap_ce_inplace_ptx_kernel<T,false,true><<<g,512,0,st>>>(tp<T>(l),y.data_ptr<int64_t>(),
                loss.data_ptr<float>(),rs,co,nr,V,l.stride(0),ign,zend,sc,isc,lsc,hlsc?1:0,hrs?1:0);
        else rowwise_softcap_ce_inplace_ptx_kernel<T,false,false><<<g,512,0,st>>>(tp<T>(l),y.data_ptr<int64_t>(),
                loss.data_ptr<float>(),rs,co,nr,V,l.stride(0),ign,zend,sc,isc,lsc,hlsc?1:0,hrs?1:0);
    };
    if(l.scalar_type()==torch::kBFloat16)go(BF16{});
    else if(l.scalar_type()==torch::kHalf)go(__half{});
    else go(float{});
    INK2_CK(cudaGetLastError());
}
struct Ink2SplitDesc{BF16* p[5];int64_t o8[6];int K;};
__global__ void inkling2_split_bf16_vec8_kernel(const BF16* __restrict__ src,Ink2SplitDesc d,int64_t N,int64_t D8){
    int64_t i=static_cast<int64_t>(blockIdx.x)*256+threadIdx.x;
    if(i>=N*D8)return;
    int64_t r=i/D8,c8=i-r*D8;
    uint4 v=ptx_ldg128(src+(i<<3));
#pragma unroll
for(int k=0;k<5;++k){
    if(k<d.K&&c8<d.o8[k+1]){
        int64_t w8=d.o8[k+1]-d.o8[k],lc8=c8-d.o8[k];
        ptx_stg128(d.p[k]+((r*w8+lc8)<<3),v);
        return;
    }
}
}
std::vector<torch::Tensor> inkling2_split_bf16_cuda(torch::Tensor src,std::vector<int64_t> dims){
    c10::cuda::CUDAGuard guard(src.device());
    int K=static_cast<int>(dims.size());
    TORCH_CHECK(src.is_cuda()&&src.dim()==2&&src.scalar_type()==torch::kBFloat16&&src.is_contiguous()&&K>=1&&K<=5);
    int64_t N=src.size(0),D=src.size(1),D8=D>>3;
    std::vector<torch::Tensor> outs;
    outs.reserve(K);
    Ink2SplitDesc d{
    };
    d.K=K;
    d.o8[0]=0;
    for(int k=0;k<K;++k){
        int64_t dk=dims[k];
        TORCH_CHECK(dk>0&&(dk&7)==0);
        auto o=torch::empty({N,dk},src.options());
        d.p[k]=tp<BF16>(o);
        d.o8[k+1]=d.o8[k]+(dk>>3);
        outs.push_back(std::move(o));
    }
    TORCH_CHECK(d.o8[K]==D8);
    int64_t tot=N*D8;
    if(tot>0){
        inkling2_split_bf16_vec8_kernel<<<static_cast<unsigned>((tot+255)/256),256,0,at::cuda::getCurrentCUDAStream(
                src.device().index())>>>(tcp<BF16>(src),d,N,D8);
        INK2_CK(cudaGetLastError());
    }
    return outs;
}
"""


_hopper_cache: dict[int, bool] = {}
_wgmma_hopper_cache: dict[int, bool] = {}


def is_hopper_cuda(device: torch.device | None = None) -> bool:
    if device is not None and device.type != "cuda":
        return False
    if not torch.cuda.is_available():
        return False
    idx = device.index if (device is not None and device.index is not None) else torch.cuda.current_device()
    if (hit := _hopper_cache.get(idx)) is not None:
        return hit
    val = bool(torch.cuda.get_device_capability(torch.device("cuda", idx))[0] >= 9)
    _hopper_cache[idx] = val
    return val


def is_wgmma_hopper_cuda(device: torch.device | None = None) -> bool:
    if device is not None and device.type != "cuda":
        return False
    if not torch.cuda.is_available():
        return False
    idx = device.index if (device is not None and device.index is not None) else torch.cuda.current_device()
    if (hit := _wgmma_hopper_cache.get(idx)) is not None:
        return hit
    val = bool(torch.cuda.get_device_capability(torch.device("cuda", idx)) == (9, 0))
    _wgmma_hopper_cache[idx] = val
    return val


@functools.cache
def _report_hopper_kernels_off() -> None:
    reason = (
        f"the current device has compute capability "
        f"{torch.cuda.get_device_capability(torch.device('cuda', torch.cuda.current_device()))}, below 9.0"
        if torch.cuda.is_available()
        else "CUDA is not available"
    )
    logger.info(f"The Inkling SM90+ kernels are not in use: {reason}. The upstream code paths run instead.")


def get_inkling2_sm90_ext(verbose: bool = False) -> Any:
    """Compile (once, OS-flock protected) and return the unified SM90+ CUDA/PTX extension."""
    global _ext_mod
    if _ext_mod is not None:
        return _ext_mod
    if not is_hopper_cuda():
        _report_hopper_kernels_off()
        return None
    with _ext_lock:
        if _ext_mod is not None:
            return _ext_mod
        cap = torch.cuda.get_device_capability(torch.device("cuda", torch.cuda.current_device()))
        arch = "90a" if cap == (9, 0) else f"{cap[0]}{cap[1]}"
        sig = hashlib.sha256((INKLING2_SM90_CPP_SOURCE + INKLING2_SM90_CUDA_SOURCE).encode()).hexdigest()[:12]
        mod_name = f"inkling2_sm90_ptx_ext_{sig}" if cap == (9, 0) else f"inkling2_sm{arch}_ptx_ext_{sig}"
        nvcc_flags = [
            "-O3",
            "-std=c++17",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
            "--expt-relaxed-constexpr",
            "--threads=8",
            "-Xptxas=-v",
        ]
        # Torch's default root already follows TORCH_EXTENSIONS_DIR.
        build_dir = Path(get_default_build_root()) / mod_name
        build_dir.mkdir(parents=True, exist_ok=True)
        with (build_dir / "halo_build.lock").open("a+") as fd:
            fcntl.flock(fd.fileno(), fcntl.LOCK_EX)
            try:
                _ext_mod = load_inline(
                    name=mod_name,
                    cpp_sources=[INKLING2_SM90_CPP_SOURCE],
                    cuda_sources=[INKLING2_SM90_CUDA_SOURCE],
                    functions=_EXPORT_FUNCS,
                    extra_cuda_cflags=nvcc_flags,
                    extra_cflags=["-O3"],
                    build_directory=str(build_dir),
                    verbose=verbose,
                )
            finally:
                fcntl.flock(fd.fileno(), fcntl.LOCK_UN)
    return _ext_mod


def _ext() -> Any:
    assert (ext := get_inkling2_sm90_ext()) is not None
    return ext


def _hop(t: torch.Tensor) -> bool:
    return t.is_cuda and is_hopper_cuda(t.device) and get_inkling2_sm90_ext() is not None


def _f32c(t: torch.Tensor) -> torch.Tensor:
    return t if (t.dtype == torch.float32 and t.is_contiguous()) else t.float().contiguous()


def _i64c(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.int64 and t.is_contiguous():
        return t
    if (hit := getattr(t, "_ink2_i64", None)) is not None and hit[0] == (t.data_ptr(), t._version, t.shape):
        return hit[1]
    res = t.to(torch.int64).contiguous()
    t._ink2_i64 = ((t.data_ptr(), t._version, t.shape), res)  # type: ignore[attr-defined]
    return res


def _flat2d_strided(t: torch.Tensor, align: int = 4) -> torch.Tensor:
    D = t.shape[-1]
    if t.is_contiguous():
        return t.view(-1, D)
    if t.stride(-1) == 1 and (t.data_ptr() & 15) == 0 and (t.stride(-2) & (align - 1)) == 0:
        if t.ndim == 2:
            return t
        if t.ndim == 3 and (t.size(0) == 1 or t.stride(0) == t.size(1) * t.stride(1)):
            return t.as_strided((t.size(0) * t.size(1), D), (t.stride(1), 1))
    return t.contiguous().view(-1, D)


def _flat3d_strided(t: torch.Tensor, M: int, nf: int, D: int, align: int = 8) -> torch.Tensor:
    if nf == 0 or t.is_contiguous():
        return t.reshape(M, nf, D)
    if (
        t.ndim == 4
        and t.stride(-1) == 1
        and (t.data_ptr() & 15) == 0
        and (t.stride(-2) & (align - 1)) == 0
        and (t.stride(-3) & (align - 1)) == 0
        and (t.size(0) == 1 or t.stride(0) == t.size(1) * t.stride(1))
    ):
        return t.as_strided((M, nf, D), (t.stride(1), t.stride(2), 1))
    return t.reshape(M, nf, D).contiguous()


_recompute_scope_getter: Any = None
_replay_tls = threading.local()
_replay_live: dict[int, list[int]] = {}
_replay_headroom_bytes: dict[int, int] = {}


def _live_bucket(idx: int) -> list[int]:
    if (b := _replay_live.get(idx)) is None:
        b = _replay_live[idx] = [0, 0, 0]
    return b


def _live_add(idx: int, tier: int, delta: int) -> None:
    b = _live_bucket(idx)
    b[tier] = max(0, b[tier] + delta)


def replay_live_total(dev_idx: int | None = None) -> int:
    if dev_idx is not None:
        return sum(_replay_live.get(dev_idx, (0, 0, 0)))
    return sum(sum(b) for b in _replay_live.values())


class _ReplayLease:
    __slots__ = ("val", "nb", "tier", "idx")

    def __init__(self, val: Any, nb: int, tier: int, idx: int) -> None:
        self.val, self.nb, self.tier, self.idx = val, nb, tier, idx
        _live_add(idx, tier, nb)

    def release(self) -> Any:
        v, nb = self.val, self.nb
        self.val, self.nb = None, 0
        if nb:
            _live_add(self.idx, self.tier, -nb)
        return v

    def __del__(self) -> None:
        if self.nb:
            _live_add(self.idx, self.tier, -self.nb)
            self.nb = 0


@contextlib.contextmanager
def suppress_replay():
    """Disable RecomputeScope replay slot access during one-time module probes."""
    depth = getattr(_replay_tls, "suppress", 0)
    _replay_tls.suppress = depth + 1
    try:
        yield
    finally:
        _replay_tls.suppress = depth


_moe_scope = threading.local()


@contextlib.contextmanager
def inkling2_moe_kernels():
    """Mark the enclosed MoE forward as an Inkling layer's, so the shared sort, permute and unpermute helpers take the
    Hopper kernels here and nowhere else."""
    depth = getattr(_moe_scope, "depth", 0)
    _moe_scope.depth = depth + 1
    try:
        yield
    finally:
        _moe_scope.depth = depth


def inkling2_moe_kernels_active() -> bool:
    return getattr(_moe_scope, "depth", 0) > 0


def register_recompute_scope_getter(getter: Any) -> None:
    global _recompute_scope_getter
    _recompute_scope_getter = getter


def replay_scope() -> Any:
    if getattr(_replay_tls, "suppress", 0) > 0:
        return None
    g = _recompute_scope_getter
    if g is None:
        return None
    sc = g()
    return sc if (sc is not None and sc.grad_enabled) else None


def _replay_room(dev: torch.device, n_tokens: int, need_bytes: int, tier: int = 0) -> bool:
    if n_tokens <= 0 or n_tokens > 16384 or dev.type != "cuda":
        return False
    idx = dev.index or 0
    b = _live_bucket(idx)
    if n_tokens > 8192:
        return tier == 0 and need_bytes <= 5_000_000 and (b[0] + need_bytes) <= 500_000_000
    tot_live = b[0] + b[1] + b[2]
    if tot_live == 0 or idx not in _replay_headroom_bytes:
        # Read again once per microbatch, when no replay is live, so gradients and optimizer states are counted.
        _replay_headroom_bytes[idx] = device_headroom_bytes(dev)
    total_budget = _replay_headroom_bytes[idx] - n_tokens * 2_200_000 - 2_600_000_000
    if total_budget <= 0 or (tot_live + need_bytes) > total_budget:
        return False
    if tier == 0:
        return True
    r0 = n_tokens * 1_100_000
    if tier == 1:
        return (b[1] + need_bytes) <= max(0, total_budget - r0)
    return (b[2] + need_bytes) <= max(0, total_budget - r0 - n_tokens * 3_400_000)


def replay_put(slot: dict, val: Any, dev: torch.device, n_tokens: int, need_bytes: int, tier: int = 0) -> bool:
    if _replay_room(dev, n_tokens, need_bytes, tier):
        slot["v"] = _ReplayLease(val, need_bytes, tier, dev.index or 0)
        return True
    return False


def replay_pop(slot: dict | None, is_recompute: bool) -> Any:
    if slot is None or not is_recompute:
        return None
    lease = slot.pop("v", None)
    return lease.release() if isinstance(lease, _ReplayLease) else lease


def _get_first_keys_cached(pos, wspan: int | None, B: int, S: int, dev: torch.device):
    if pos is None:
        idx = torch.arange(S, device=dev, dtype=torch.int32)
        f1 = torch.clamp(idx - wspan, min=0) if wspan is not None else torch.zeros_like(idx)
        return f1.unsqueeze(0).expand(B, S), True
    version, cache = getattr(pos, "_ink2_ptx_first_keys", (None, None))
    if version != pos._version:
        cache = {}
        pos._ink2_ptx_first_keys = (pos._version, cache)  # type: ignore[attr-defined]
    if (key := (wspan, B, S)) in cache:
        return cache[key]
    idx, p = torch.arange(S, device=dev, dtype=torch.int32), pos.to(device=dev)
    p = p.unsqueeze(0) if p.dim() == 1 else p
    first = torch.where((p.expand(B, S) if p.shape[0] != B else p) == 0, idx, 0).cummax(dim=-1).values
    first = torch.maximum(first, idx - wspan) if wspan is not None else first
    cache[key] = res = (first.to(torch.int32).contiguous(), False)
    return res


def _get_valid_kv_cached(mask: torch.Tensor | None) -> torch.Tensor | None:
    if mask is None:
        return None
    version, cached = getattr(mask, "_ink2_ptx_valid_kv", (None, None))
    if version == mask._version:
        return cached
    valid = (mask > 0).to(torch.int32).contiguous()
    mask._ink2_ptx_valid_kv = (mask._version, valid)  # type: ignore[attr-defined]
    return valid


def _wgl(t: torch.Tensor) -> bool:
    return t.stride(-1) == 1 and (t.stride(2) % 8 == 0) and (t.stride(1) % 8 == 0) and (t.data_ptr() & 15) == 0


class _Inkling2RelSinkPTXFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, q, k, v, pb, sinks, rs, rp, f32, vkv, sc: float, wspan, norest: bool):
        qc, kc, vc = (t if _wgl(t) else t.contiguous() for t in (q, k, v))
        pbc = pb if pb.stride(-1) == 1 else pb.contiguous()
        sk3 = sinks.squeeze(-1) if sinks.dim() == 4 else sinks
        skc = sk3 if sk3.is_contiguous() else sk3.contiguous()
        hp, sc2 = vkv is not None, float(sc) * 1.4426950408889634
        va = vkv if hp else f32
        sc_r = replay_scope()
        slot = sc_r.slot(_Inkling2RelSinkPTXFn, "fa") if sc_r is not None else None
        cached = replay_pop(slot, sc_r is not None and sc_r.is_recompute)
        if cached is not None and cached[0].shape == (qc.size(0), qc.size(2), qc.size(1), qc.size(3)):
            out, lse2 = cached[0].detach().view_as(cached[0]), cached[1].detach()
        else:
            out, lse2 = _ext().inkling2_rel_flash_fwd_cuda(qc, kc, vc, pbc, skc, f32, va, hp, sc2)
            if slot is not None and not sc_r.is_recompute:
                replay_put(
                    slot,
                    (out.detach(), lse2.detach()),
                    qc.device,
                    qc.size(0) * qc.size(2),
                    out.nbytes + lse2.nbytes,
                    0,
                )
        cr = rs is not None and rp is not None
        emp = torch.empty(0, device=qc.device, dtype=pbc.dtype)
        ctx.save_for_backward(
            qc, kc, vc, emp if cr else pbc, skc, rs if cr else emp, rp if cr else emp, f32, va, out, lse2
        )
        ctx.meta = (float(sc), sc2, hp, wspan is not None, int(wspan or 0), bool(norest), sinks.dim() == 4, cr)
        return out.view_as(out)

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        qc, kc, vc, pbs, skc, rs, rp, f32, va, out, lse2 = ctx.saved_tensors
        sc, sc2, hp, hw, ws, nr, s4, cr = ctx.meta
        pbc = (rs @ rp).transpose(1, 2) if cr else pbs
        doc = dout if _wgl(dout) else dout.contiguous()
        ng = ctx.needs_input_grad
        ndb = bool(ng[3])
        args = (qc, kc, vc, pbc, skc, f32, va, out, lse2, doc, hp, hw, ws, ndb, nr, sc, sc2)
        dq, dk, dv, db, dsk = _ext().inkling2_rel_flash_bwd_cuda(*args)
        g = [t if ng[i] else None for i, t in enumerate((dq, dk, dv, db, dsk.unsqueeze(-1) if s4 else dsk))]
        return (*g, *(None,) * 7)


def inkling2_rel_sink_flash_attn_ptx(query, key, value, position_bias, sinks, scaling: float, **kw) -> torch.Tensor:
    B, _, S, _ = query.shape
    sw = kw.get("sliding_window")
    ws = (int(sw) - 1) if (sw is not None and sw > 0) else None
    f32, nr = _get_first_keys_cached(kw.get("position_ids"), ws, B, S, query.device)
    comp = getattr(position_bias, "_ink2_rel_compact", None)
    rs, rp = (comp[0], comp[1]) if (comp is not None and position_bias.dtype == torch.bfloat16) else (None, None)
    vkv = _get_valid_kv_cached(kw.get("attention_mask"))
    return _Inkling2RelSinkPTXFn.apply(
        query, key, value, position_bias, sinks, rs, rp, f32, vkv, float(scaling), ws, nr
    )


class _Ink2ShortConvPTXFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x, w, b, pos):
        xc, wc, hb, hp = x.contiguous(), w.contiguous(), b is not None, pos is not None
        bc = b.contiguous() if hb else xc.new_empty(0)
        pc = _i64c(pos) if hp else torch.empty(0, device=x.device, dtype=torch.int64)
        isc = 1.0 / math.sqrt(wc.shape[1] + 1)
        ctx.save_for_backward(xc, wc, pc)
        ctx.meta = (hb, hp, isc)
        sc_r = replay_scope()
        slot = sc_r.slot(_Ink2ShortConvPTXFn, "sc") if sc_r is not None else None
        cached = replay_pop(slot, sc_r is not None and sc_r.is_recompute)
        if cached is not None and cached.shape == xc.shape and cached.dtype == xc.dtype:
            return cached.detach().view_as(cached)
        out = _ext().inkling2_sconv_fwd_cuda(xc, wc, bc, pc, hb, hp, isc)
        if slot is not None and not sc_r.is_recompute:
            replay_put(slot, out.detach(), xc.device, xc.size(0) * xc.size(1), out.nbytes, 2)
        return out

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        xc, wc, pc = ctx.saved_tensors
        hb, hp, isc = ctx.meta
        ng = ctx.needs_input_grad
        ndw, ndb = bool(ng[1]), bool(hb and ng[2])
        dx, dwp, dbp = _ext().inkling2_sconv_bwd_cuda(dout.contiguous(), xc, wc, pc, hb, hp, isc, ndw, ndb)
        dw = dwp.sum(0).to(wc.dtype) if ndw else None
        db = dbp.sum(0).to(xc.dtype) if ndb else None
        return (dx if ng[0] else None), dw, db, None


def ink2_fused_short_conv_ptx(x, weight, bias=None, position_ids=None) -> torch.Tensor:
    return _Ink2ShortConvPTXFn.apply(x, weight.squeeze(1) if weight.dim() == 3 else weight, bias, position_ids)


class _BlockAttnResPTXFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, bs, ps, q, nw, eps: float):
        lead, D, nf, Q = ps.shape[:-1], ps.shape[-1], bs.shape[-2], q.shape[0]
        M = ps.numel() // D if D > 0 else 0
        if M == 0:
            ctx.save_for_backward(bs, ps, q, nw)
            ctx.meta = (True,)
            return torch.empty(*lead, Q, D, device=ps.device, dtype=torch.float32)
        bsf, psf = _flat3d_strided(bs, M, nf, D, 8), _flat2d_strided(ps, 8)
        qf, hnw = _f32c(q), nw is not None
        nwf = _f32c(nw) if hnw else psf.new_empty(0, dtype=torch.float32)
        sc_r = replay_scope()
        slot = sc_r.slot(_BlockAttnResPTXFn, "bar") if sc_r is not None else None
        cached = replay_pop(slot, sc_r is not None and sc_r.is_recompute)
        if cached is not None and cached[0].shape == (M, qf.size(0), D):
            out, rstd, lse2, sc = (t.detach() for t in cached)
        else:
            out, rstd, lse2, sc = _ext().inkling2_block_attn_res_fwd_cuda(bsf, psf, qf, nwf, hnw, float(eps))
            if slot is not None and not sc_r.is_recompute:
                nb = out.nbytes + rstd.nbytes + lse2.nbytes + sc.nbytes
                replay_put(slot, (out.detach(), rstd.detach(), lse2.detach(), sc.detach()), psf.device, M, nb, 2)
        ctx.save_for_backward(bsf, psf, qf, nwf, rstd, lse2, sc)
        ctx.meta = (False, hnw, bs.shape, ps.shape, q.dtype, nw.dtype if hnw else None)
        return out.view(*lead, Q, D)

    @staticmethod
    def backward(ctx: Any, go: torch.Tensor):
        ng = ctx.needs_input_grad
        if ctx.meta[0]:
            z = [torch.zeros_like(t) if (t is not None and ng[i]) else None for i, t in enumerate(ctx.saved_tensors)]
            return (*z, None)
        _, hnw, obsh, opsh, qdt, nwdt = ctx.meta
        bsf, psf, qf, nwf, rstd, lse2, sc = ctx.saved_tensors
        M, nf, D = bsf.shape
        dof = _f32c(go).view(M, qf.shape[0], D)
        ndb, ndp, ndq, ndnw = bool(ng[0]) and nf > 0, bool(ng[1]), bool(ng[2]), bool(ng[3]) and hnw
        bargs = (bsf, psf, qf, nwf, dof, rstd, lse2, sc, hnw, ndb, ndp, False, False)
        dbs, dps, _, _ = _ext().inkling2_block_attn_res_bwd_cuda(*bargs)
        dq = dnw = None
        if ndq or ndnw:
            st = torch.cat([bsf.float(), psf.float().unsqueeze(1)], dim=1)
            nm = (st * rstd.unsqueeze(-1)) * (nwf if hnw else 1.0)
            w = torch.exp2(sc * 1.4426950408889634 - lse2.unsqueeze(1))
            raw = torch.bmm(nm, dof.transpose(1, 2))
            ds = w * (raw - (w * raw).sum(dim=1, keepdim=True))
            if ndq:
                dq = (torch.bmm(ds.transpose(1, 2), nm).sum(0) * (D**-0.5)).to(qdt)
            if ndnw:
                dy = torch.bmm(w, dof) + torch.bmm(ds, qf.unsqueeze(0).expand(M, -1, -1)) * (D**-0.5)
                dnw = (dy * (st * rstd.unsqueeze(-1))).sum((0, 1)).to(nwdt)
        odbs = dbs.view(obsh) if ndb else (torch.zeros(obsh, device=bsf.device, dtype=bsf.dtype) if ng[0] else None)
        return odbs, dps.view(opsh) if ndp else None, dq, dnw, None


def block_attn_residual_ptx(block_states, partial_block_states, queries, eps: float = 1e-6, norm_weight=None):
    D, q2 = partial_block_states.shape[-1], queries.reshape(-1, partial_block_states.shape[-1])
    ok = (D % 8) == 0 and torch.float64 not in (block_states.dtype, partial_block_states.dtype)
    ok = ok and 1 <= (block_states.shape[-2] + 1) <= _MAX_RES_BLOCKS and 1 <= q2.shape[0] <= _MAX_RES_QUERIES
    if ok and block_states.is_cuda and q2.is_cuda and _hop(partial_block_states):
        return _BlockAttnResPTXFn.apply(block_states, partial_block_states, q2, norm_weight, float(eps))
    st = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    nm = st * torch.rsqrt(st.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    nm = nm * norm_weight.float() if norm_weight is not None else nm
    return (nm @ q2.float().T * (D**-0.5)).softmax(dim=-2).transpose(-1, -2) @ nm


class _SoftcapSwiGLUPTXFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gu: torch.Tensor, gc: float, uc: float):
        guc = gu.contiguous().view(-1, gu.shape[-1])
        ctx.save_for_backward(guc)
        ctx.meta = (gu.shape, float(gc), float(uc))
        out = _ext().inkling2_softcap_swiglu_fwd_cuda(guc, float(gc), float(uc))
        return out.view(*gu.shape[:-1], gu.shape[-1] // 2)

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        (guc,) = ctx.saved_tensors
        osh, gc, uc = ctx.meta
        do2 = dout.contiguous().view(-1, guc.shape[-1] // 2)
        return _ext().inkling2_softcap_swiglu_bwd_cuda(do2, guc, gc, uc).view(osh), None, None


def ink2_packed_softcap_swiglu_ptx(gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    return _SoftcapSwiGLUPTXFn.apply(gate_up, float(gate_cap), float(up_cap))


def ink2_moe_gather_permute_ptx(tokens: torch.Tensor, sorted_token_idx: torch.Tensor):
    if tokens.dtype == torch.bfloat16 and (tokens.shape[1] % 8) == 0 and _hop(tokens):
        return _ext().inkling2_moe_gather_permute_cuda(
            tokens.contiguous(), sorted_token_idx.to(torch.int64).contiguous()
        )
    return None


def ink2_moe_gather_reduce_rows_ptx(src: torch.Tensor, inv_map: torch.Tensor, weights=None):
    if src.dtype == torch.bfloat16 and (src.shape[1] % 8) == 0 and _hop(src):
        wa = weights.contiguous() if weights is not None else src.new_empty(0)
        return _ext().inkling2_moe_gather_reduce_cuda(
            src.contiguous(), wa, inv_map.to(torch.int64).contiguous(), inv_map.shape[1], weights is not None
        )
    return None


def ink2_moe_unpermute_bwd_ptx(grad_out, expert_out, sorted_weights, sorted_token_idx, need_gw: bool):
    if grad_out.dtype == torch.bfloat16 and (grad_out.shape[1] % 8) == 0 and _hop(grad_out):
        eo = expert_out.contiguous() if (need_gw and expert_out is not None) else grad_out.new_empty(0)
        ge, gw = _ext().inkling2_moe_unpermute_bwd_cuda(
            grad_out.contiguous(),
            eo,
            sorted_weights.contiguous(),
            sorted_token_idx.to(torch.int64).contiguous(),
            bool(need_gw),
        )
        return ge, (gw.to(sorted_weights.dtype) if need_gw else None)
    return None


class _Ink2DualRMSNormConcatPTXFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, h, m, w, eps: float, odt: torch.dtype):
        D, hw = h.shape[-1], w is not None
        h2, m2 = _flat2d_strided(h, 4), _flat2d_strided(m, 4)
        wf = _f32c(w) if hw else h2.new_empty(0, dtype=torch.float32)
        oc = 1 if odt == torch.bfloat16 else 0
        sc_r = replay_scope()
        slot = sc_r.slot(_Ink2DualRMSNormConcatPTXFn, "drc") if sc_r is not None else None
        cached = replay_pop(slot, sc_r is not None and sc_r.is_recompute)
        if cached is not None and cached[0].shape == (h2.size(0), 2 * D) and cached[0].dtype == odt:
            out, rh, rm = (t.detach() for t in cached)
        else:
            out, rh, rm = _ext().inkling2_dual_rmsnorm_concat_fwd_cuda(h2, m2, wf, hw, float(eps), oc)
            if slot is not None and not sc_r.is_recompute:
                nb = out.nbytes + rh.nbytes + rm.nbytes
                replay_put(slot, (out.detach(), rh.detach(), rm.detach()), h2.device, h2.size(0), nb, 2)
        ctx.save_for_backward(h2, m2, wf, rh, rm)
        ctx.meta = (h.shape, hw, w.dtype if hw else None)
        return out.view(*h.shape[:-1], 2 * D)

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        h2, m2, wf, rh, rm = ctx.saved_tensors
        osh, hw, wdt = ctx.meta
        D, ng = osh[-1], ctx.needs_input_grad
        ndh, ndm, ndw = bool(ng[0]), bool(ng[1]), bool(ng[2]) and hw
        do2 = dout.contiguous().view(-1, 2 * D)
        dh, dm, _ = _ext().inkling2_dual_rmsnorm_concat_bwd_cuda(
            do2, h2, m2, wf, rh, rm, hw, ndh, ndm, False, None, None
        )
        dw = None
        if ndw:
            dw = (
                (do2[:, :D].float() * (h2.float() * rh[:, None]) + do2[:, D:].float() * (m2.float() * rm[:, None]))
                .sum(0)
                .to(wdt)
            )
        return dh.view(osh) if ndh else None, dm.view(osh) if ndm else None, dw, None, None


def ink2_dual_rmsnorm_concat_ptx(h, m, weight, eps: float, out_dtype: torch.dtype):
    D = h.shape[-1]
    ok = m.is_cuda and (D % 4) == 0 and D <= 3072 and h.dtype in _BF_FP and m.dtype in _BF_FP and out_dtype in _BF_FP
    return _Ink2DualRMSNormConcatPTXFn.apply(h, m, weight, float(eps), out_dtype) if (ok and _hop(h)) else None


def _pack_fm_cached(
    mod: Any, wfg: torch.Tensor, bfg: torch.Tensor | None, wmg: torch.Tensor, bmg: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if (cache := getattr(mod, "_ink2_lora_cast_cache", None)) is None:
        cache = mod._ink2_lora_cast_cache = {}
    sig = (
        wfg.data_ptr(),
        wfg._version,
        wmg.data_ptr(),
        wmg._version,
        None if bfg is None else (bfg.data_ptr(), bfg._version),
        None if bmg is None else (bmg.data_ptr(), bmg._version),
    )
    if (hit := cache.get("pack_fm")) is not None and hit[0] == sig:
        return hit[1]
    w_fm = torch.cat([wfg.detach(), wmg.detach()], dim=0).contiguous()
    if bfg is None and bmg is None:
        b_fm = None
    else:
        bf = bfg.detach() if bfg is not None else torch.zeros(wfg.shape[0], device=wfg.device, dtype=wfg.dtype)
        bm = bmg.detach() if bmg is not None else torch.zeros(wmg.shape[0], device=wmg.device, dtype=wmg.dtype)
        b_fm = torch.cat([bf, bm], dim=0).contiguous()
    cache["pack_fm"] = (sig, res := (w_fm, b_fm))
    return res


class _Ink2FusedMessageGateProjCombineFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, h, m, gh, w_fm, b_fm):
        osh, h2, m2 = h.shape, _flat2d_strided(h, 4), _flat2d_strided(m, 4)
        ghc = (gh if gh.dtype == w_fm.dtype else gh.to(w_fm.dtype)).contiguous()
        sc_r = replay_scope()
        slot = sc_r.slot(_Ink2FusedMessageGateProjCombineFn, "mg") if sc_r is not None else None
        cached = replay_pop(slot, sc_r is not None and sc_r.is_recompute)
        if cached is not None and cached[0].shape == h2.shape:
            out, fm = cached[0].detach(), (cached[1].detach() if cached[1] is not None else None)
        else:
            gh2 = ghc.view(-1, ghc.shape[-1])
            fm_t = torch.addmm(b_fm, gh2, w_fm.t()) if b_fm is not None else torch.mm(gh2, w_fm.t())
            out = _ext().inkling2_message_gate_combine_fwd_cuda(h2, m2, fm_t)
            if slot is not None and not sc_r.is_recompute:
                replay_put(slot, (out.detach(), None), h2.device, h2.size(0), out.nbytes, 2)
            fm = fm_t if (sc_r is not None and sc_r.is_recompute) else None
        ctx.save_for_backward(h2, m2, ghc, w_fm, b_fm)
        ctx._cached_fm = fm
        ctx.meta = (osh, gh.dtype)
        return out.view(osh)

    @staticmethod
    def backward(ctx: Any, go: torch.Tensor):
        h2, m2, ghc, w_fm, b_fm = ctx.saved_tensors
        fm = getattr(ctx, "_cached_fm", None)
        ctx._cached_fm = None
        osh, gh_dt = ctx.meta
        if fm is None:
            gh2 = ghc.view(-1, ghc.shape[-1])
            fm = torch.addmm(b_fm, gh2, w_fm.t()) if b_fm is not None else torch.mm(gh2, w_fm.t())
        ng = ctx.needs_input_grad
        ndh, ndm, ndgh = bool(ng[0]), bool(ng[1]), bool(ng[2])
        go2 = _f32c(go).view(-1, osh[-1])
        dh, dm, dfm = _ext().inkling2_message_gate_combine_bwd_cuda(go2, h2, m2, fm, ndh, ndm, ndgh)
        dgh = None
        if ndgh:
            dgh = torch.mm(dfm, w_fm).view_as(ghc)
            if dgh.dtype != gh_dt:
                dgh = dgh.to(gh_dt)
        return dh.view(osh) if ndh else None, dm.view(osh) if ndm else None, dgh, None, None


class _Ink2FusedMessageGateFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, h, m, nw, wd, bd, w_fm, b_fm, eps: float):
        osh, D, hw = h.shape, h.shape[-1], nw is not None
        h2, m2 = _flat2d_strided(h, 4), _flat2d_strided(m, 4)
        wf = _f32c(nw) if hw else h2.new_empty(0, dtype=torch.float32)
        oc = 1 if wd.dtype == torch.bfloat16 else 0
        sc_r = replay_scope()
        slot = sc_r.slot(_Ink2FusedMessageGateFn, "mgf") if sc_r is not None else None
        cached = replay_pop(slot, sc_r is not None and sc_r.is_recompute)
        if (
            cached is not None
            and cached[1].shape == (h2.size(0), wd.shape[0])
            and cached[1].dtype == wd.dtype
            and cached[2].shape == (h2.size(0),)
        ):
            out_c, gh, rh, rm = cached[0], cached[1].detach(), cached[2].detach(), cached[3].detach()
            if out_c is not None and out_c.shape == (h2.size(0), D):
                out, fm = out_c.detach(), None
            else:
                fm_t = torch.addmm(b_fm, gh, w_fm.t()) if b_fm is not None else torch.mm(gh, w_fm.t())
                out = _ext().inkling2_message_gate_combine_fwd_cuda(h2, m2, fm_t)
                fm = fm_t if (sc_r is not None and sc_r.is_recompute) else None
        else:
            gate_in, rh, rm = _ext().inkling2_dual_rmsnorm_concat_fwd_cuda(h2, m2, wf, hw, float(eps), oc)
            gh = torch.addmm(bd, gate_in, wd.t()) if bd is not None else torch.mm(gate_in, wd.t())
            fm_t = torch.addmm(b_fm, gh, w_fm.t()) if b_fm is not None else torch.mm(gh, w_fm.t())
            out = _ext().inkling2_message_gate_combine_fwd_cuda(h2, m2, fm_t)
            if slot is not None and not sc_r.is_recompute:
                nb_tiny = gh.nbytes + rh.nbytes + rm.nbytes
                if not replay_put(
                    slot,
                    (out.detach(), gh.detach(), rh.detach(), rm.detach()),
                    h2.device,
                    h2.size(0),
                    out.nbytes + nb_tiny,
                    2,
                ):
                    replay_put(slot, (None, gh.detach(), rh.detach(), rm.detach()), h2.device, h2.size(0), nb_tiny, 0)
            fm = fm_t if (sc_r is not None and sc_r.is_recompute) else None
        ctx.save_for_backward(h2, m2, wf, wd, w_fm, b_fm, gh, rh, rm)
        ctx._cached_fm = fm
        ctx.meta = (osh, hw)
        return out.view(osh)

    @staticmethod
    def backward(ctx: Any, go: torch.Tensor):
        h2, m2, wf, wd, w_fm, b_fm, gh, rh, rm = ctx.saved_tensors
        fm = getattr(ctx, "_cached_fm", None)
        ctx._cached_fm = None
        osh, hw = ctx.meta
        ng = ctx.needs_input_grad
        ndh, ndm = bool(ng[0]), bool(ng[1])
        if not (ndh or ndm):
            return (None,) * 8
        if fm is None:
            fm = torch.addmm(b_fm, gh, w_fm.t()) if b_fm is not None else torch.mm(gh, w_fm.t())
        go2 = _f32c(go).view(-1, osh[-1])
        ext = _ext()
        dh, dm, dfm = ext.inkling2_message_gate_combine_bwd_cuda(go2, h2, m2, fm, ndh, ndm, True)
        dgate_in = torch.mm(torch.mm(dfm, w_fm), wd)
        dh, dm, _ = ext.inkling2_dual_rmsnorm_concat_bwd_cuda(
            dgate_in, h2, m2, wf, rh, rm, hw, ndh, ndm, False, dh if ndh else None, dm if ndm else None
        )
        return dh.view(osh) if ndh else None, dm.view(osh) if ndm else None, None, None, None, None, None, None


class _Ink2FrozenLinearReplayFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x, w, b):
        osh, x2 = x.shape, x.contiguous().view(-1, x.shape[-1])
        sc_r = replay_scope()
        slot = sc_r.slot(_Ink2FrozenLinearReplayFn, "fl") if sc_r is not None else None
        cached = replay_pop(slot, sc_r is not None and sc_r.is_recompute)
        if cached is not None and cached.shape == (x2.size(0), w.shape[0]) and cached.dtype == x2.dtype:
            out = cached.detach()
        else:
            out = torch.addmm(b, x2, w.t()) if b is not None else torch.mm(x2, w.t())
            if slot is not None and not sc_r.is_recompute:
                replay_put(slot, out.detach(), x2.device, x2.size(0), out.nbytes, 0)
        ctx.save_for_backward(w)
        ctx.osh = osh
        return out.view(*osh[:-1], w.shape[0])

    @staticmethod
    def backward(ctx: Any, go: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        (w,) = ctx.saved_tensors
        g2 = (go if go.dtype == w.dtype else go.to(w.dtype)).contiguous().view(-1, w.shape[0])
        return torch.mm(g2, w).view(ctx.osh), None, None


def ink2_frozen_linear_replay_ptx(linear: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if (
        _plain_lin(linear)
        and not linear.weight.requires_grad
        and (linear.bias is None or not linear.bias.requires_grad)
        and x.is_cuda
        and x.dtype == linear.weight.dtype
        and (linear.bias is None or linear.bias.dtype == x.dtype)
        and replay_scope() is not None
    ):
        return _Ink2FrozenLinearReplayFn.apply(x, linear.weight, linear.bias)
    return linear(x)


class _Ink2FrozenMoEReplayFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, flat, wf, gu_w, dn_w, gc: float, uc: float, rsc: float, eps: float, cached: tuple):
        out, gate_up, expert_out, sw_bf, stok, im, dest, offs, topk_idx, sc, topk_weights = cached
        ctx.save_for_backward(
            wf, gu_w, dn_w, gate_up, expert_out, sw_bf, stok, im, dest, offs, topk_idx, sc, topk_weights
        )
        ctx.meta = (float(gc), float(uc), float(rsc), float(eps))
        return out.detach().view_as(out)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return (None,) * 9
        wf, gu_w, dn_w, gate_up, expert_out, sw_bf, stok, im, dest, offs, topk_idx, sc, topk_weights = (
            ctx.saved_tensors
        )
        gc, uc, rsc, eps = ctx.meta
        ext = _ext()
        go = grad_out if (grad_out.stride(-1) == 1 and grad_out.is_contiguous()) else grad_out.contiguous()
        ge, gsw_f32 = ext.inkling2_moe_unpermute_bwd_cuda(go, expert_out, sw_bf, stok, True)
        g_act = F.grouped_mm(ge, dn_w.transpose(-2, -1), offs=offs)
        g_gu = ext.inkling2_softcap_swiglu_bwd_cuda(g_act, gate_up, gc, uc)
        g_st = F.grouped_mm(g_gu, gu_w.transpose(-2, -1), offs=offs)
        g_flat = ext.inkling2_moe_gather_reduce_cuda(g_st, g_st.new_empty(0), im, 8, False)
        gsw = gsw_f32.to(sw_bf.dtype).float().contiguous()
        gw = ext.inkling2_route_sort_bwd_cuda(gsw, dest, int(sw_bf.numel())).view(topk_idx.shape)
        gl = ext.inkling2_router_topk128_bwd_cuda(gw, topk_idx, sc, topk_weights, 128, rsc, eps)
        with torch.amp.autocast("cuda", enabled=False):
            g_flat.add_(torch.mm(gl, wf))
        return g_flat, None, None, None, None, None, None, None, None


def ink2_frozen_moe_replay_ptx(
    flat: torch.Tensor,
    wf: torch.Tensor,
    gu_w: torch.Tensor,
    dn_w: torch.Tensor,
    gc: float,
    uc: float,
    rsc: float,
    eps: float,
    cached: tuple,
) -> torch.Tensor:
    return _Ink2FrozenMoEReplayFn.apply(flat, wf, gu_w, dn_w, float(gc), float(uc), float(rsc), float(eps), cached)


def _plain_lin(m: nn.Module) -> bool:
    return type(m) is nn.Linear and not m._forward_hooks and not m._forward_pre_hooks


def ink2_fused_message_gate_proj_combine_ptx(h, m, gate_hidden, forget_proj: nn.Module, message_proj: nn.Module):
    if not (_plain_lin(forget_proj) and _plain_lin(message_proj)):
        return None
    wfg, bfg, wmg, bmg = forget_proj.weight, forget_proj.bias, message_proj.weight, message_proj.bias
    if any(t is not None and t.requires_grad for t in (wfg, bfg, wmg, bmg)):
        return None
    if (
        wfg.dtype == wmg.dtype
        and (h.shape[-1] % 4) == 0
        and all(t.dtype in _BF_FP and t.is_cuda for t in (h, m, wfg, wmg))
        and gate_hidden.is_cuda
        and _hop(h)
    ):
        w_fm, b_fm = _pack_fm_cached(forget_proj, wfg, bfg, wmg, bmg)
        return _Ink2FusedMessageGateProjCombineFn.apply(h, m, gate_hidden, w_fm, b_fm)
    return None


def ink2_fused_message_gate_ptx(
    mod: Any,
    h: torch.Tensor,
    m: torch.Tensor,
    nw: torch.Tensor | None,
    eps: float,
    down_proj: nn.Module,
    forget_proj: nn.Module,
    message_proj: nn.Module,
):
    if not (_plain_lin(down_proj) and _plain_lin(forget_proj) and _plain_lin(message_proj)):
        return None
    wd, bd = down_proj.weight, down_proj.bias
    wfg, bfg, wmg, bmg = forget_proj.weight, forget_proj.bias, message_proj.weight, message_proj.bias
    if any(t is not None and t.requires_grad for t in (nw, wd, bd, wfg, bfg, wmg, bmg)):
        return None
    D = h.shape[-1]
    if (
        (D % 4) == 0
        and D <= 3072
        and wd.dtype == wfg.dtype == wmg.dtype
        and (bd is None or bd.dtype == wd.dtype)
        and (bfg is None or bfg.dtype == wfg.dtype)
        and (bmg is None or bmg.dtype == wmg.dtype)
        and all(t.dtype in _BF_FP and t.is_cuda for t in (h, m, wd, wfg, wmg))
        and _hop(h)
    ):
        w_fm, b_fm = _pack_fm_cached(mod, wfg, bfg, wmg, bmg)
        return _Ink2FusedMessageGateFn.apply(h, m, nw, wd, bd, w_fm, b_fm, float(eps))
    return None


class _Ink2RouterTopK128PTXFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, logits, bias, rsc: float, eps: float):
        lf, hb = logits.float().contiguous(), bias is not None
        bf = bias.float().contiguous() if hb else lf.new_empty(0)
        idx, sc, wt = _ext().inkling2_router_topk128_fwd_cuda(lf, bf, hb, float(rsc), float(eps))
        ctx.save_for_backward(idx, sc, wt)
        ctx.meta = (logits.shape[-1], logits.dtype, float(rsc), float(eps))
        ctx.mark_non_differentiable(idx)
        return idx, wt

    @staticmethod
    def backward(ctx: Any, _gi: Any, gw: torch.Tensor):
        idx, sc, wt = ctx.saved_tensors
        E, ldt, rsc, eps = ctx.meta
        gl = _ext().inkling2_router_topk128_bwd_cuda(gw.float().contiguous(), idx, sc, wt, int(E), rsc, eps).to(ldt)
        return (gl if ctx.needs_input_grad[0] else None), None, None, None


def ink2_router_topk128_ptx(logits, bias, route_scale: float, norm_eps: float):
    if logits.dim() == 2 and logits.shape[1] == 128 and _hop(logits):
        return _Ink2RouterTopK128PTXFn.apply(logits, bias, float(route_scale), float(norm_eps))
    return None


class _Ink2RouteSortPTXFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, exp, w, E: int):
        ec, wc = exp.to(torch.int64).contiguous(), w.contiguous()
        stok, sw, sexp, offs, im, dest, ok = _ext().inkling2_route_sort_fwd_cuda(ec, wc, int(E))
        ctx.save_for_backward(dest)
        ctx.meta = (wc.shape, int(ec.numel()))
        ctx.mark_non_differentiable(stok, sexp, offs, im, ok)
        return stok, sw, sexp, offs, im, ok

    @staticmethod
    def backward(ctx: Any, _t, swg, _e, _o, _i, _k):
        if swg is None or not ctx.needs_input_grad[1]:
            return None, None, None
        (dest,) = ctx.saved_tensors
        wsh, nv = ctx.meta
        return None, _ext().inkling2_route_sort_bwd_cuda(swg.contiguous(), dest, nv).view(wsh), None


def ink2_route_sort_ptx(experts, weights, num_experts: int, counts: tuple[int, ...] | None = None, err_msg: str = ""):
    shape_ok = weights.is_cuda and 0 < num_experts <= 512 and 0 < experts.shape[1] <= 16
    if shape_ok and (counts is None or sum(counts) == experts.numel()) and _hop(experts):
        stok, sw, sexp, offs, im, ok = _Ink2RouteSortPTXFn.apply(experts, weights, int(num_experts))
        # ``ok`` is set when every slot holds a local expert id, which is the receive count at the sizes taken here.
        torch._assert_async(ok, err_msg)
        return stok, sw, sexp, offs, im
    return None


class _Ink2DynShortConvPTXFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x, sw, dw, nh: int, pos):
        xc, swc, dwc, hp = x.contiguous(), sw.contiguous(), dw.contiguous(), pos is not None
        pc = _i64c(pos) if hp else torch.empty(0, device=x.device, dtype=torch.int64)
        isc = 1.0 / math.sqrt(2 * swc.shape[0] + 1)
        ctx.save_for_backward(xc, swc, dwc, pc)
        ctx.meta = (int(nh), hp, isc, sw.dtype)
        return _ext().inkling2_dyn_sconv_fwd_cuda(xc, swc, dwc, pc, int(nh), hp, isc)

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        xc, swc, dwc, pc = ctx.saved_tensors
        nh, hp, isc, swdt = ctx.meta
        ng = ctx.needs_input_grad
        args = (dout.contiguous(), xc, swc, dwc, pc, nh, hp, isc, bool(ng[0]), bool(ng[1]), bool(ng[2]))
        dx, dsp, ddw = _ext().inkling2_dyn_sconv_bwd_cuda(*args)
        return (dx if ng[0] else None), (dsp.sum(0).to(swdt) if ng[1] else None), (ddw if ng[2] else None), None, None


def ink2_dynamic_short_conv_ptx(x, static_weight, dyn_weights, num_heads: int, position_ids=None):
    ok = (
        x.dtype == torch.bfloat16
        and static_weight.is_cuda
        and dyn_weights.is_cuda
        and 1 <= static_weight.shape[0] <= 4
    )
    if ok and (x.shape[-1] % num_heads) == 0 and _hop(x):
        return _Ink2DynShortConvPTXFn.apply(x, static_weight, dyn_weights, int(num_heads), position_ids)
    return None


class _Ink2L2ClipPTXFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, w: torch.Tensor | None, H: int, S: int, hi: bool, mode: int, thr: float, scl: float
    ):
        x2 = x.contiguous().view(-1, x.shape[-1])
        y, invn = _ext().inkling2_l2_clip_fwd_cuda(x2, w, int(H), int(S), bool(hi), int(mode), float(thr), float(scl))
        ctx.save_for_backward(x2, w, invn)
        ctx.meta = (x.shape, int(H), int(S), bool(hi), int(mode), float(thr), float(scl))
        return y.view(x.shape)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        x2, w, invn = ctx.saved_tensors
        osh, H, S, hi, mode, thr, scl = ctx.meta
        dx = _ext().inkling2_l2_clip_bwd_cuda(dy.contiguous().view(-1, osh[-1]), x2, w, invn, H, S, hi, mode, thr, scl)
        return dx.view(osh), None, None, None, None, None, None, None


def ink2_l2_clip_ptx(
    x: torch.Tensor,
    threshold: float,
    scale: float = 1.0,
    weight: torch.Tensor | None = None,
    h_inner: bool = True,
    mode: int = 0,
):
    v = 8 if x.dtype == torch.bfloat16 else 4
    if x.dtype in _BF_FP and (x.shape[-1] % v) == 0 and (x.shape[-1] // v) in (2, 4, 8, 16, 32) and _hop(x):
        H = x.shape[2 if h_inner else 1] if (mode > 0 and x.ndim == 4) else 1
        S = x.shape[1 if h_inner else 2] if (mode > 0 and x.ndim == 4) else 1
        w = weight.contiguous() if (mode > 0 and weight is not None) else None
        return _Ink2L2ClipPTXFn.apply(
            x, w, H, S, h_inner, mode if w is not None else 0, float(threshold), float(scale)
        )
    return None


class _Ink2SigGateMulPTXFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, g: torch.Tensor):
        xc, gc = x.contiguous(), g.contiguous()
        ctx.save_for_backward(xc, gc)
        return _ext().inkling2_sig_gate_mul_fwd_cuda(xc, gc)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        xc, gc = ctx.saved_tensors
        ng = ctx.needs_input_grad
        dx, dg = _ext().inkling2_sig_gate_mul_bwd_cuda(dy.contiguous(), xc, gc, bool(ng[0]), bool(ng[1]))
        return (dx if ng[0] else None), (dg if ng[1] else None)


def ink2_sig_gate_mul_ptx(x: torch.Tensor, gate: torch.Tensor):
    if x.dtype == torch.bfloat16 == gate.dtype and x.numel() == gate.numel() and (x.numel() % 8) == 0 and _hop(x):
        return _Ink2SigGateMulPTXFn.apply(x.reshape(gate.shape), gate)
    return None


def cast_cached(mod: Any, key: str, t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    if t.dtype == dt and t.is_contiguous():
        return t.detach()
    if (cache := getattr(mod, "_ink2_lora_cast_cache", None)) is None:
        cache = mod._ink2_lora_cast_cache = {}
    sig = (t.data_ptr(), t._version, dt)
    if (hit := cache.get(key)) is not None and hit[0] == sig:
        return hit[1]
    cache[key] = (sig, val := t.detach().to(dt).contiguous())
    return val


class _FusedFrozenBaseLoRALinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x, wb, bb, la, lb, aw, bw, sc: float):
        osh, x2 = x.shape, x.contiguous().view(-1, x.shape[-1])
        dt, wbc = x2.dtype, (wb if wb.dtype == x2.dtype else wb.to(x2.dtype))
        sc_r = replay_scope()
        slot = sc_r.slot(_FusedFrozenBaseLoRALinearFn, "lora") if sc_r is not None else None
        cached = replay_pop(slot, sc_r is not None and sc_r.is_recompute)
        if (
            cached is not None
            and cached[0].shape == (x2.size(0), wb.shape[0])
            and cached[0].dtype == dt
            and cached[1].shape == (x2.size(0), aw.shape[0])
        ):
            out, h = cached[0].detach(), cached[1].detach()
        else:
            h = torch.mm(x2, aw.t())
            out = torch.addmm(bb.to(dt), x2, wbc.t()) if bb is not None else torch.mm(x2, wbc.t())
            out.addmm_(h, bw.t(), beta=1.0, alpha=sc)
            if slot is not None and not sc_r.is_recompute:
                replay_put(slot, (out.detach(), h.detach()), x2.device, x2.size(0), out.nbytes + h.nbytes, 0)
        ctx.save_for_backward(x2, h, wbc, aw, bw)
        ctx.meta = (osh, float(sc), la.dtype, lb.dtype)
        return out.view(*osh[:-1], wb.shape[0])

    @staticmethod
    def backward(ctx: Any, go: torch.Tensor):
        x2, h, wbc, aw, bw = ctx.saved_tensors
        osh, sc, ladt, lbdt = ctx.meta
        g2, ng = (
            (go if go.dtype == x2.dtype else go.to(x2.dtype)).contiguous().view(-1, wbc.shape[0]),
            ctx.needs_input_grad,
        )
        gb = torch.mm(g2, bw) if (ng[0] or ng[3]) else None
        dx = torch.mm(g2, wbc).addmm_(gb, aw, beta=1.0, alpha=sc).view(osh) if ng[0] else None  # type: ignore[arg-type]
        dlb = (torch.mm(g2.t(), h).mul_(sc) if sc != 1.0 else torch.mm(g2.t(), h)) if ng[4] else None
        dla = (torch.mm(gb.t(), x2).mul_(sc) if sc != 1.0 else torch.mm(gb.t(), x2)) if ng[3] else None  # type: ignore[union-attr]
        dlb = dlb.to(lbdt) if (dlb is not None and dlb.dtype != lbdt) else dlb
        dla = dla.to(ladt) if (dla is not None and dla.dtype != ladt) else dla
        return dx, None, None, dla, dlb, None, None, None


_adamw_desc_cache: dict[int, list[Any]] = {}


def _adamw_stage_desc(
    dev: torch.device, meta: list, hp: list, fblk: list
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    idx, nt = dev.index or 0, len(meta)
    slot = _adamw_desc_cache.get(idx)
    if slot is None or slot[0] < nt:
        cap = max(nt, 64)
        mc = torch.empty((cap, 6), dtype=torch.int64, pin_memory=True)
        hc = torch.empty((cap, 8), dtype=torch.float32, pin_memory=True)
        fc = torch.empty((cap,), dtype=torch.int64, pin_memory=True)
        mg = torch.empty((cap, 6), dtype=torch.int64, device=dev)
        hg = torch.empty((cap, 8), dtype=torch.float32, device=dev)
        fg = torch.empty((cap,), dtype=torch.int64, device=dev)
        ev = torch.cuda.Event()
        slot = _adamw_desc_cache[idx] = [cap, mc, hc, fc, mg, hg, fg, ev, False]
    else:
        _, mc, hc, fc, mg, hg, fg, ev, armed = slot
        if armed:
            ev.synchronize()
    mc[:nt].copy_(torch.tensor(meta, dtype=torch.int64))
    hc[:nt].copy_(torch.tensor(hp, dtype=torch.float32))
    fc[:nt].copy_(torch.tensor(fblk, dtype=torch.int64))
    mg[:nt].copy_(mc[:nt], non_blocking=True)
    hg[:nt].copy_(hc[:nt], non_blocking=True)
    fg[:nt].copy_(fc[:nt], non_blocking=True)
    ev.record(torch.cuda.current_stream(dev))
    slot[8] = True
    return mg[:nt], hg[:nt], fg[:nt]


def ink2_adamw_bf16_sr_multi_ptx(
    updates: list[tuple], grad_scale: torch.Tensor | None, skip: torch.Tensor | None
) -> bool:
    if not updates:
        return True
    p0, g0, _, _ = updates[0][0]
    if not (p0.is_cuda and p0.dtype == torch.bfloat16 and g0.dtype in _BF_FP and _hop(p0)):
        return False
    meta, hp, fblk, tb, dev = [], [], [], 0, p0.device
    for (p, g, ea, eq), hpr, seed in updates:
        n = p.numel()
        if not (p.is_contiguous() and g.is_contiguous() and ea.is_contiguous() and eq.is_contiguous()):
            return False
        fblk.append(tb)
        tb += (n + 2047) // 2048
        meta.append((p.data_ptr(), g.data_ptr(), ea.data_ptr(), eq.data_ptr(), n, int(seed)))
        hp.append(hpr)
    mt, ht, ft = _adamw_stage_desc(dev, meta, hp, fblk)
    gs = grad_scale if (grad_scale is None or grad_scale.dtype in _BF_FP) else grad_scale.float()
    _ext().inkling2_adamw_bf16_sr_multi_cuda(mt, ht, ft, gs, skip, len(updates), tb, g0.dtype == torch.bfloat16)
    return True


def _fast_lora_ok(m: Any, x: torch.Tensor):
    if not x.is_cuda or m.disable_adapters or m.merged or len(m.active_adapters) != 1:
        return None
    ad = m.active_adapters[0]
    if (mc := getattr(m, "_ink2_lora_meta", None)) is not None and mc[0] == ad:
        _, wb, bb, la_w, lb_w, sc = mc
    else:
        bl = m.base_layer
        if not _plain_lin(bl) or ad not in m.lora_A or ad not in m.lora_B:
            return None
        if getattr(m, "use_dora", {}).get(ad, False) or getattr(m, "lora_variant", {}).get(ad, None):
            return None
        dr, la, lb, wb, bb = m.lora_dropout[ad], m.lora_A[ad], m.lora_B[ad], bl.weight, bl.bias
        ok_dr = isinstance(dr, nn.Identity) or (isinstance(dr, nn.Dropout) and dr.p == 0.0)
        ok_l = _plain_lin(la) and _plain_lin(lb) and la.bias is None and lb.bias is None
        ok_w = not wb.requires_grad and (bb is None or not bb.requires_grad) and type(wb) is nn.Parameter
        if not (ok_dr and ok_l and ok_w and wb.device == x.device and la.weight.is_cuda and lb.weight.is_cuda):
            return None
        la_w, lb_w, sc = la.weight, lb.weight, float(m.scaling[ad])
        m._ink2_lora_meta = (ad, wb, bb, la_w, lb_w, sc)
    dt = x.dtype
    aw = la_w.detach() if la_w.dtype == dt else cast_cached(m, "a", la_w, dt)
    bw = lb_w.detach() if lb_w.dtype == dt else cast_cached(m, "b", lb_w, dt)
    return (wb, bb, la_w, lb_w, aw, bw, sc)


class _PackedFrozenBaseLoRAGroupFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x,
        wb_cat,
        bb_cat,
        aw_cat,
        dims: tuple[int, ...],
        ranks: tuple[int, ...],
        scs: tuple[float, ...],
        *rest,
    ):
        K = len(dims)
        la_ws, lb_ws, bws = rest[:K], rest[K : 2 * K], rest[2 * K : 3 * K]
        osh, x2 = x.shape, x.contiguous().view(-1, x.shape[-1])
        dt, wbc = x2.dtype, (wb_cat if wb_cat.dtype == x2.dtype else wb_cat.to(x2.dtype))
        sc_r = replay_scope()
        slot = sc_r.slot(_PackedFrozenBaseLoRAGroupFn, "plora") if sc_r is not None else None
        cached = replay_pop(slot, sc_r is not None and sc_r.is_recompute)
        if (
            cached is not None
            and cached[0].shape == (x2.size(0), wbc.shape[0])
            and cached[0].dtype == dt
            and cached[1].shape == (x2.size(0), aw_cat.shape[0])
        ):
            out, h = cached[0].detach(), cached[1].detach()
        else:
            h = torch.mm(x2, aw_cat.t())
            out = torch.addmm(bb_cat.to(dt), x2, wbc.t()) if bb_cat is not None else torch.mm(x2, wbc.t())
            o0 = r0 = 0
            for d, r, bw, sc in zip(dims, ranks, bws, scs, strict=True):
                out[:, o0 : o0 + d].addmm_(h[:, r0 : r0 + r], bw.t(), beta=1.0, alpha=sc)
                o0 += d
                r0 += r
            if slot is not None and not sc_r.is_recompute:
                replay_put(slot, (out.detach(), h.detach()), x2.device, x2.size(0), out.nbytes + h.nbytes, 0)
        ctx.save_for_backward(x2, h, wbc, aw_cat, *bws)
        ctx.meta = (osh, dims, ranks, scs, tuple(t.dtype for t in la_ws), tuple(t.dtype for t in lb_ws))
        if (
            dt == torch.bfloat16
            and out.is_contiguous()
            and (out.data_ptr() & 15) == 0
            and 1 <= K <= 5
            and all(d > 0 and (d & 7) == 0 for d in dims)
            and _hop(out)
        ):
            parts = _ext().inkling2_split_bf16_cuda(out, list(dims))
        else:
            parts = out.split(dims, dim=-1)
        return tuple(y.view(*osh[:-1], d) for y, d in zip(parts, dims, strict=True))

    @staticmethod
    def backward(ctx: Any, *gos: torch.Tensor | None):
        x2, h, wbc, aw_cat, *bws = ctx.saved_tensors
        osh, dims, ranks, scs, ladts, lbdts = ctx.meta
        K, ng, N, dt = len(dims), ctx.needs_input_grad, x2.size(0), x2.dtype
        g_slices = [
            (
                (go if go.dtype == dt else go.to(dt)).contiguous().view(-1, d)
                if go is not None
                else torch.zeros((N, d), device=x2.device, dtype=dt)
            )
            for go, d in zip(gos, dims, strict=True)
        ]
        g_cat = torch.cat(g_slices, dim=-1)
        need_gb = bool(ng[0]) or any(ng[7 + i] for i in range(K))
        gb_cat = None
        if need_gb:
            gbs = []
            for g2, bw, sc in zip(g_slices, bws, scs, strict=True):
                gb = torch.mm(g2, bw)
                gbs.append(gb.mul_(sc) if sc != 1.0 else gb)
            gb_cat = torch.cat(gbs, dim=-1)
        dx = torch.mm(g_cat, wbc).addmm_(gb_cat, aw_cat).view(osh) if ng[0] else None  # type: ignore[arg-type]
        if any(ng[7 + i] for i in range(K)):
            dla_parts = torch.mm(gb_cat.t(), x2).split(ranks, dim=0)  # type: ignore[union-attr]
            dlas = [
                (p.to(ldt) if p.dtype != ldt else p) if ng[7 + i] else None
                for i, (p, ldt) in enumerate(zip(dla_parts, ladts, strict=True))
            ]
        else:
            dlas = [None] * K
        h_parts = h.split(ranks, dim=-1)
        dlbs = []
        for i, (g2, hp, sc, ldt) in enumerate(zip(g_slices, h_parts, scs, lbdts, strict=True)):
            if ng[7 + K + i]:
                dlb = torch.mm(g2.t(), hp)
                if sc != 1.0:
                    dlb.mul_(sc)
                dlbs.append(dlb.to(ldt) if dlb.dtype != ldt else dlb)
            else:
                dlbs.append(None)
        return (dx, None, None, None, None, None, None, *dlas, *dlbs, *(None,) * K)


class _LoRASharedInputGroup:
    __slots__ = (
        "cands",
        "probed",
        "probe_sig",
        "probe_seen",
        "members",
        "member_ids",
        "pending",
        "wb_cache",
        "aw_cache",
    )

    def __init__(self, cands: list[Any]) -> None:
        self.cands, self.probed, self.probe_sig = cands, False, None
        self.probe_seen: list[Any] = []
        self.members: list[Any] = []
        self.member_ids: set[int] = set()
        self.pending: dict[int, tuple[tuple, torch.Tensor]] = {}
        self.wb_cache: dict[tuple, tuple[torch.Tensor, torch.Tensor | None, tuple[int, ...]]] = {}
        self.aw_cache: dict[tuple, tuple[torch.Tensor, tuple[int, ...]]] = {}

    def _packed_weights(self, ps: list[tuple]) -> tuple[torch.Tensor, torch.Tensor | None, tuple[int, ...]]:
        sig = tuple(
            (p[0].data_ptr(), p[0]._version, None if p[1] is None else (p[1].data_ptr(), p[1]._version)) for p in ps
        )
        if (hit := self.wb_cache.get(sig)) is not None:
            return hit
        wbs, bbs = [p[0].detach() for p in ps], [p[1] for p in ps]
        wb_cat = torch.cat(wbs, dim=0).contiguous()
        dims = tuple(w.shape[0] for w in wbs)
        if all(b is None for b in bbs):
            bb_cat = None
        else:
            bb_cat = torch.cat(
                [
                    b.detach() if b is not None else torch.zeros(d, device=wb_cat.device, dtype=wb_cat.dtype)
                    for b, d in zip(bbs, dims, strict=True)
                ],
                dim=0,
            ).contiguous()
        self.wb_cache.clear()
        self.wb_cache[sig] = res = (wb_cat, bb_cat, dims)
        return res

    def _packed_aw(self, aws: list[torch.Tensor]) -> tuple[torch.Tensor, tuple[int, ...]]:
        sig = tuple((a.data_ptr(), a._version, a.dtype) for a in aws)
        if (hit := self.aw_cache.get(sig)) is not None:
            return hit
        aw_cat = torch.cat(aws, dim=0).contiguous()
        ranks = tuple(a.shape[0] for a in aws)
        self.aw_cache.clear()
        self.aw_cache[sig] = res = (aw_cat, ranks)
        return res

    def try_run(self, m: Any, x: torch.Tensor) -> torch.Tensor | None:
        if getattr(_replay_tls, "suppress", 0) > 0:
            return None
        xsig = (id(x), x.data_ptr(), x._version, x.shape, x.dtype)
        if not self.probed:
            sc_r = replay_scope()
            if sc_r is not None and sc_r.is_recompute:
                return None
            if x.ndim >= 2 and x.numel() > x.shape[-1] * 4:
                if self.probe_sig is None:
                    self.probe_sig, self.probe_seen = xsig, [m]
                elif m is self.probe_seen[0]:
                    self.members = list(self.probe_seen) if len(self.probe_seen) >= 2 else []
                    self.member_ids = {id(mi) for mi in self.members}
                    self.probed = True
                elif self.probe_sig == xsig and m not in self.probe_seen:
                    self.probe_seen.append(m)
            if not self.probed:
                return None
        if len(self.members) < 2 or id(m) not in self.member_ids:
            return None
        if m is self.members[0]:
            self.pending.clear()
            sc_r = replay_scope()
            if sc_r is not None and sc_r.is_recompute:
                key = (id(_PackedFrozenBaseLoRAGroupFn), "plora")
                if sc_r._cursors.get(key, 0) >= len(sc_r._slots.get(key, ())):
                    return None
            ps = [_fast_lora_ok(mi, x) for mi in self.members]
            if any(p is None for p in ps) or len({p[0].dtype for p in ps}) != 1:  # type: ignore[index]
                return None
            wb_cat, bb_cat, dims = self._packed_weights(ps)  # type: ignore[arg-type]
            la_ws = [p[2] for p in ps]  # type: ignore[index]
            lb_ws = [p[3] for p in ps]  # type: ignore[index]
            aws = [p[4] for p in ps]  # type: ignore[index]
            bws = [p[5] for p in ps]  # type: ignore[index]
            scs = tuple(p[6] for p in ps)  # type: ignore[index]
            aw_cat, ranks = self._packed_aw(aws)
            outs = _PackedFrozenBaseLoRAGroupFn.apply(
                x, wb_cat, bb_cat, aw_cat, dims, ranks, scs, *la_ws, *lb_ws, *bws
            )
            for mi, yi in zip(self.members[1:], outs[1:], strict=True):
                self.pending[id(mi)] = (xsig, yi)
            return outs[0]
        if (hit := self.pending.pop(id(m), None)) is not None and hit[0] == xsig:
            return hit[1]
        return None


def _unwrap_lora_child(obj: Any, attr: str = "linear") -> Any:
    if PeftLoraLinear is None or obj is None:
        return None
    if type(obj) is PeftLoraLinear:
        return obj
    ch = getattr(obj, attr, None)
    return ch if type(ch) is PeftLoraLinear else None


def patch_inkling2_peft_lora_fast(model: nn.Module) -> int:
    """Replace PEFT ``lora.Linear.forward`` on frozen-base single-adapter layers with fused ``addmm_`` + QKV packing.
    Only an Inkling 2 family model (``model_type`` starting ``inkling2``) is touched; any other returns 0."""
    if PeftLoraLinear is None:
        return 0
    config = getattr(model, "config", None)
    text_config = config.get_text_config() if callable(getattr(config, "get_text_config", None)) else config
    if not any(str(getattr(c, "model_type", "")).startswith("inkling2") for c in (config, text_config)):
        return 0
    mod_to_grp: dict[int, _LoRASharedInputGroup] = {}
    for mod in model.modules():
        q = _unwrap_lora_child(getattr(mod, "q_proj", None))
        if q is None or id(q) in mod_to_grp:
            continue
        in_f = getattr(getattr(q, "base_layer", None), "in_features", None)
        cands = [q]
        for child in (
            _unwrap_lora_child(getattr(mod, "k_proj", None)),
            _unwrap_lora_child(getattr(mod, "v_proj", None)),
            _unwrap_lora_child(getattr(mod, "o_proj", None), "gate_proj"),
            _unwrap_lora_child(getattr(mod, "relative_position_bias", None)),
        ):
            if (
                child is not None
                and child not in cands
                and getattr(getattr(child, "base_layer", None), "in_features", None) == in_f
            ):
                cands.append(child)
        if len(cands) >= 2:
            grp = _LoRASharedInputGroup(cands)
            for c in cands:
                mod_to_grp[id(c)] = grp
    patched = 0
    for mod in model.modules():
        if type(mod) is not PeftLoraLinear or getattr(mod, "_ink2_fast_lora_patched", False):
            continue
        grp = mod_to_grp.get(id(mod))

        def _make(m: PeftLoraLinear, fb, g: _LoRASharedInputGroup | None):
            def _fwd(x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
                ok = not args and not kwargs and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
                if ok and g is not None and (y := g.try_run(m, x)) is not None:
                    return y
                return (
                    _FusedFrozenBaseLoRALinearFn.apply(x, *p)
                    if (ok and (p := _fast_lora_ok(m, x)))
                    else fb(x, *args, **kwargs)
                )

            return _fwd

        mod.forward, mod._ink2_fast_lora_patched = _make(mod, mod.forward, grp), True  # type: ignore[method-assign,attr-defined]
        patched += 1
    return patched
