"""Hopper (sm_90a) raw CUDA C++ + inline PTX kernels: packed SwiGLU recompute, single-launch QKV+QKNorm+RoPE (BSHD),
0-sync active-label compaction, and single-GPU / TP vocab-parallel softcap CE."""

from __future__ import annotations

import fcntl
import hashlib
import os
import struct
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

import torch
from torch.utils.cpp_extension import load_inline

LABEL_IGNORE_INDEX = -100
DEFAULT_CHUNK_ROWS = 4096
_HALF_DTYPES = (torch.bfloat16, torch.float16)
_SR_CHUNK_ELEMS, _SR_KEY, _MASK64 = 65536, 0xB165EED, (1 << 64) - 1
_BF16_SR_DESC_STRUCT = struct.Struct("<QQQQqqqQIIQ")
_GRAD_DESC_STRUCT = struct.Struct("<QqqqIIQ")
_DTYPE_CODE = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}
_ext_lock = threading.Lock()
_ext_module: Any = None
_label_stream_state: dict[int, tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event, torch.Tensor]] = {}
_sr_desc_cache: OrderedDict[tuple[Any, ...], tuple[torch.Tensor, int, int]] = OrderedDict()
_grad_desc_cache: OrderedDict[tuple[Any, ...], tuple[torch.Tensor, int, int]] = OrderedDict()
_pinned_desc_stage: dict[tuple[int, int], torch.Tensor] = {}
_nsms_cache: dict[int, int] = {}
_total_mem_cache: dict[int, int] = {}


def _as_contig_dtype(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    if t.dtype != dt:
        t = t.to(dt)
    return t if t.is_contiguous() else t.contiguous()


def _device_nsms(dev: torch.device) -> int:
    idx = int(dev.index or 0)
    ns = _nsms_cache.get(idx)
    if ns is None:
        ns = _nsms_cache[idx] = int(getattr(torch.cuda.get_device_properties(dev), "multi_processor_count", 132))
    return ns


def _unwrap_local_tensor(tensor: torch.Tensor | None) -> torch.Tensor | None:
    fn = getattr(tensor, "to_local", None) if tensor is not None else None
    return fn() if callable(fn) else tensor


_CORE_CPP_SRC = r"""
#include <torch/extension.h>
#include <c10/util/Optional.h>
#include <vector>
void rowwise_softcap_ce_inplace_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor loss_out, torch::Tensor
        correct_out, int64_t ignore_idx, double softcap, bool has_sc, double lscale, bool has_ls, bool write_grad,
        c10::optional<torch::Tensor> dscale_opt);
torch::Tensor packed_swiglu_fwd_cuda(torch::Tensor gate_up);
std::vector<torch::Tensor> packed_swiglu_bwd_recompute_cuda(torch::Tensor dh, torch::Tensor gate_up, bool need_h);
std::vector<torch::Tensor> qkv_qknorm_rope_bshd_fwd_cuda(torch::Tensor qkv, c10::optional<torch::Tensor> qw,
        c10::optional<torch::Tensor> kw, torch::Tensor cos, torch::Tensor sin, int64_t hq, int64_t hkv, int64_t hd,
        double eps, double w_off, bool mul_fp32);
std::vector<torch::Tensor> qkv_qknorm_rope_bshd_bwd_cuda(torch::Tensor dq, torch::Tensor dk, torch::Tensor dv,
        torch::Tensor qkv, c10::optional<torch::Tensor> qw, c10::optional<torch::Tensor> kw, torch::Tensor rq,
        torch::Tensor rk, torch::Tensor cos, torch::Tensor sin, int64_t hq, int64_t hkv, int64_t hd, double w_off, bool
        need_dwq, bool need_dwk);
void compact_active_labels_cuda(torch::Tensor labels, torch::Tensor active_out, torch::Tensor pinned_total_cpu, int64_t
        ignore_idx, int64_t vocab_size);
void tp_vocab_ce_stats_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor ordered_key, torch::Tensor
        local_max2, torch::Tensor local_sumexp2, torch::Tensor local_tgt2, int64_t vocab_start, int64_t vocab_total,
        int64_t ignore_idx, double softcap, bool has_sc, double lscale, bool has_ls);
void tp_vocab_ce_combine_stats_cuda(torch::Tensor ordered_key, torch::Tensor labels, torch::Tensor local_max2,
        torch::Tensor local_sumexp2, torch::Tensor local_tgt2, torch::Tensor sum_buf, torch::Tensor global_max2,
        torch::Tensor correct_out, int64_t vocab_total, int64_t ignore_idx);
void tp_vocab_ce_grad_inplace_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor lse2_global, int64_t
        vocab_start, int64_t vocab_total, int64_t ignore_idx, double softcap, bool has_sc, double lscale, bool has_ls,
        c10::optional<torch::Tensor> dscale_opt);
void scale_if_not_one_inplace_cuda(torch::Tensor x, torch::Tensor sc);
void sm90_persistent_adamw_bf16_sr_launch_cuda(torch::Tensor desc_bytes, int64_t num_params, int64_t total_chunks,
        std::vector<float> group_hparams, int64_t num_groups, uint64_t step_seed_mix, c10::optional<torch::Tensor>
        grad_scale_opt, c10::optional<torch::Tensor> skip_opt, int64_t num_sms);
torch::Tensor sm90_persistent_grad_norm_launch_cuda(torch::Tensor desc_bytes, int64_t num_grads, int64_t total_chunks,
        int64_t num_sms);
std::vector<torch::Tensor> fused_add_rmsnorm_fwd_cuda(torch::Tensor x, c10::optional<torch::Tensor> res, torch::Tensor
        w, double eps);
std::vector<torch::Tensor> fused_add_rmsnorm_bwd_cuda(torch::Tensor dy, c10::optional<torch::Tensor> dres,
        torch::Tensor res_out, torch::Tensor w, torch::Tensor rstd, bool need_dw);
"""

_CORE_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mutex>
#include <stdint.h>
#include <unordered_map>
#include <vector>
namespace {
    static constexpr float PTX_LOG2E = 1.44269504088896340736f, PTX_LN2 = 0.69314718055994530942f, PTX_NEG_TWO_LOG2E =
            -2.88539008177792681472f;
    inline int64_t device_nsms_cuda(int dev) {
        static std::mutex mu;
        static int64_t cache[32] = {};
        int idx = dev & 31;
        if (cache[idx] > 0) return cache[idx];
        std::lock_guard<std::mutex> lk(mu);
        if (cache[idx] <= 0) {
            int n = 132;
            if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) n = 132;
            cache[idx] = n;
        }
        return cache[idx];
    }
    __device__ __forceinline__ float ptx_ex2_f32(float x) {
        float y;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    }
    __device__ __forceinline__ float ptx_lg2_f32(float x) {
        float y;
        asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    }
    __device__ __forceinline__ float ptx_rcp_f32(float x) {
        float y;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    }
    __device__ __forceinline__ float ptx_sqrt_f32(float x) {
        float y;
        asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    }
    __device__ __forceinline__ float ptx_rsqrt_f32(float x) {
        float y;
        asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    }
    __device__ __forceinline__ float ptx_fast_tanh_f32(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
#else
float ax = fabsf(x), e = ptx_ex2_f32(PTX_NEG_TWO_LOG2E * ax), t = (1.0f - e) * ptx_rcp_f32(1.0f + e);
return (x < 0.0f) ? -t : t;
#endif
}
__device__ __forceinline__ float ptx_fast_sigmoid_f32(float x) {
return ptx_rcp_f32(1.0f + ptx_ex2_f32(-PTX_LOG2E * fminf(fmaxf(x, -88.0f), 88.0f)));
}
__device__ __forceinline__ uint4 ptx_ldg128(const void* p) {
uint4 v;
asm("ld.global.nc.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
__device__ __forceinline__ void ptx_stg128(void* p, uint4 v) {
asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ uint4 ptx_ldg128_cs(const void* p) {
uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
asm("ld.global.cs.L2::256B.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
asm("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#endif
return v;
}
__device__ __forceinline__ void ptx_stg128_cs(void* p, uint4 v) {
asm volatile("st.global.cs.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
#pragma unroll
for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
return v;
}
template <int LPH> __device__ __forceinline__ float subwarp_reduce_sum_f32(float v, uint32_t mask) {
#pragma unroll
for (int off = LPH >> 1; off > 0; off >>= 1) v += __shfl_xor_sync(mask, v, off);
return v;
}
__device__ __forceinline__ void warp_reduce_argmax_f32(float& val, int64_t& idx) {
#pragma unroll
for (int off = 16; off > 0; off >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, val, off);
    int64_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
    if (ov > val || (ov == val && oi < idx)) {
        val = ov;
        idx = oi;
    }
}
}
template <int NW> __device__ __forceinline__ float block_reduce_sum_f32(float v, float sw[NW]) {
v = warp_reduce_sum_f32(v);
if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = v;
__syncthreads();
if (threadIdx.x == 0) {
    float acc = 0.0f;
#pragma unroll
for (int w = 0; w < NW; ++w) acc += sw[w];
sw[0] = acc;
}
__syncthreads();
float res = sw[0];
__syncthreads();
return res;
}
__device__ __forceinline__ float block_reduce_sum_f32_db(float v, float sbuf[32], int nw) {
v = warp_reduce_sum_f32(v);
if ((threadIdx.x & 31) == 0) sbuf[threadIdx.x >> 5] = v;
__syncthreads();
if (threadIdx.x < 32) {
float s = (threadIdx.x < nw) ? sbuf[threadIdx.x] : 0.0f;
s = warp_reduce_sum_f32(s);
if (threadIdx.x == 0) sbuf[0] = s;
}
__syncthreads();
return sbuf[0];
}
template <int NW> __device__ __forceinline__ float block_reduce_argmax_f32(float val, int64_t& idx, float sv[NW],
        int64_t si[NW]) {
warp_reduce_argmax_f32(val, idx);
if ((threadIdx.x & 31) == 0) {
sv[threadIdx.x >> 5] = val;
si[threadIdx.x >> 5] = idx;
}
__syncthreads();
if (threadIdx.x == 0) {
float bv = sv[0];
int64_t bi = si[0];
#pragma unroll
for (int w = 1; w < NW; ++w) {
    if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
        bv = sv[w];
        bi = si[w];
    }
}
sv[0] = bv;
si[0] = bi;
}
__syncthreads();
float res = sv[0];
idx = si[0];
__syncthreads();
return res;
}
__device__ __forceinline__ float2 bf16x2_u32_to_f32x2(uint32_t p) {
return __bfloat1622float2(__nv_bfloat162(__ushort_as_bfloat16(static_cast<unsigned short>(p & 0xFFFFu)),
        __ushort_as_bfloat16(static_cast<unsigned short>(p >> 16))));
}
__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float a, float b) {
__nv_bfloat162 b2 = __floats2bfloat162_rn(a, b);
return static_cast<uint32_t>(__bfloat16_as_ushort(b2.x)) | (static_cast<uint32_t>(__bfloat16_as_ushort(b2.y)) << 16);
}
__device__ __forceinline__ float2 fp16x2_u32_to_f32x2(uint32_t p) {
return __half22float2(__half2(__ushort_as_half(static_cast<unsigned short>(p & 0xFFFFu)), __ushort_as_half(
        static_cast<unsigned short>(p >> 16))));
}
__device__ __forceinline__ uint32_t f32x2_to_fp16x2_u32(float a, float b) {
__half2 h2 = __floats2half2_rn(a, b);
return static_cast<uint32_t>(__half_as_ushort(h2.x)) | (static_cast<uint32_t>(__half_as_ushort(h2.y)) << 16);
}
__device__ __forceinline__ void unpack_bf16x8(uint4 r, float o[8]) {
float2 f0=bf16x2_u32_to_f32x2(r.x), f1=bf16x2_u32_to_f32x2(r.y), f2=bf16x2_u32_to_f32x2(r.z), f3=bf16x2_u32_to_f32x2(
        r.w);
o[0]=f0.x;
o[1]=f0.y;
o[2]=f1.x;
o[3]=f1.y;
o[4]=f2.x;
o[5]=f2.y;
o[6]=f3.x;
o[7]=f3.y;
}
template <typename T> struct PtxVecTraits;
template <> struct PtxVecTraits<float> {
    static constexpr int VEC = 4;
    __device__ __forceinline__ static float to_f32(float v) {
        return v;
    }
    __device__ __forceinline__ static float from_f32(float v) {
        return v;
    }
    __device__ __forceinline__ static float round_t(float v) {
        return v;
    }
    __device__ __forceinline__ static void unpack(uint4 r, float o[4]) {
        o[0]=__uint_as_float(r.x);
        o[1]=__uint_as_float(r.y);
        o[2]=__uint_as_float(r.z);
        o[3]=__uint_as_float(r.w);
    }
    __device__ __forceinline__ static uint4 pack(const float i[4]) {
        return {__float_as_uint(i[0]), __float_as_uint(i[1]), __float_as_uint(i[2]), __float_as_uint(i[3])};
    }
    __device__ __forceinline__ static void load128(const float* p, float o[4]) {
        unpack(ptx_ldg128(p), o);
    }
    __device__ __forceinline__ static void store128(float* p, const float i[4]) {
        ptx_stg128(p, pack(i));
    }
    __device__ __forceinline__ static void load128_cs(const float* p, float o[4]) {
        unpack(ptx_ldg128_cs(p), o);
    }
    __device__ __forceinline__ static void store128_cs(float* p, const float i[4]) {
        ptx_stg128_cs(p, pack(i));
    }
};
template <> struct PtxVecTraits<__nv_bfloat16> {
    static constexpr int VEC = 8;
    __device__ __forceinline__ static float to_f32(__nv_bfloat16 v) {
        return __bfloat162float(v);
    }
    __device__ __forceinline__ static __nv_bfloat16 from_f32(float v) {
        return __float2bfloat16_rn(v);
    }
    __device__ __forceinline__ static float round_t(float v) {
        return __bfloat162float(__float2bfloat16_rn(v));
    }
    __device__ __forceinline__ static void unpack(uint4 r, float o[8]) {
        unpack_bf16x8(r, o);
    }
    __device__ __forceinline__ static uint4 pack(const float i[8]) {
        return {f32x2_to_bf16x2_u32(i[0],i[1]), f32x2_to_bf16x2_u32(i[2],i[3]), f32x2_to_bf16x2_u32(i[4],i[5]),
                f32x2_to_bf16x2_u32(i[6],i[7])};
    }
    __device__ __forceinline__ static void load128(const __nv_bfloat16* p, float o[8]) {
        unpack_bf16x8(ptx_ldg128(p), o);
    }
    __device__ __forceinline__ static void store128(__nv_bfloat16* p, const float i[8]) {
        ptx_stg128(p, pack(i));
    }
    __device__ __forceinline__ static void load128_cs(const __nv_bfloat16* p, float o[8]) {
        unpack_bf16x8(ptx_ldg128_cs(p), o);
    }
    __device__ __forceinline__ static void store128_cs(__nv_bfloat16* p, const float i[8]) {
        ptx_stg128_cs(p, pack(i));
    }
};
template <> struct PtxVecTraits<__half> {
    static constexpr int VEC = 8;
    __device__ __forceinline__ static float to_f32(__half v) {
        return __half2float(v);
    }
    __device__ __forceinline__ static __half from_f32(float v) {
        return __float2half_rn(v);
    }
    __device__ __forceinline__ static float round_t(float v) {
        return __half2float(__float2half_rn(v));
    }
    __device__ __forceinline__ static void unpack(uint4 r, float o[8]) {
        float2 f0=fp16x2_u32_to_f32x2(r.x), f1=fp16x2_u32_to_f32x2(r.y), f2=fp16x2_u32_to_f32x2(r.z),
                f3=fp16x2_u32_to_f32x2(r.w);
        o[0]=f0.x;
        o[1]=f0.y;
        o[2]=f1.x;
        o[3]=f1.y;
        o[4]=f2.x;
        o[5]=f2.y;
        o[6]=f3.x;
        o[7]=f3.y;
    }
    __device__ __forceinline__ static uint4 pack(const float i[8]) {
        return {f32x2_to_fp16x2_u32(i[0],i[1]), f32x2_to_fp16x2_u32(i[2],i[3]), f32x2_to_fp16x2_u32(i[4],i[5]),
                f32x2_to_fp16x2_u32(i[6],i[7])};
    }
    __device__ __forceinline__ static void load128(const __half* p, float o[8]) {
        unpack(ptx_ldg128(p), o);
    }
    __device__ __forceinline__ static void store128(__half* p, const float i[8]) {
        ptx_stg128(p, pack(i));
    }
    __device__ __forceinline__ static void load128_cs(const __half* p, float o[8]) {
        unpack(ptx_ldg128_cs(p), o);
    }
    __device__ __forceinline__ static void store128_cs(__half* p, const float i[8]) {
        ptx_stg128_cs(p, pack(i));
    }
};
template <typename T> inline T* typed_ptr(torch::Tensor& t) {
    return reinterpret_cast<T*>(t.data_ptr());
}
template <typename T> inline const T* typed_cptr(const torch::Tensor& t) {
    return reinterpret_cast<const T*>(t.data_ptr());
}
inline int pow2_shift_host(int64_t v) {
    if (v <= 0 || (v & (v - 1)) != 0) return -1;
    int s = 0;
    while ((v >> s) > 1) ++s;
    return s;
}
__device__ __forceinline__ void fast_divmod_i64(int64_t x, int64_t d, int sh, int64_t& q, int64_t& r) {
    if (sh >= 0) {
        q = x >> sh;
        r = x & ((1LL << sh) - 1LL);
    }
    else {
        q = x / d;
        r = x - q * d;
    }
}
static std::mutex g_norm_ws_mu;
static std::unordered_map<uint64_t, torch::Tensor> g_norm_ws_map;
static std::unordered_map<uint64_t, torch::Tensor> g_widx_map;
inline float* get_norm_bwd_workspace(const torch::Device& dev, cudaStream_t stream, int64_t needed) {
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(dev.index())) << 48) ^
            reinterpret_cast<uintptr_t>(stream);
    std::lock_guard<std::mutex> lk(g_norm_ws_mu);
    auto& ws = g_norm_ws_map[key];
if (!ws.defined() || ws.numel() < needed) ws = torch::empty({std::max<int64_t>(needed, 528LL * 4096LL)},
        torch::TensorOptions().device(dev).dtype(torch::kFloat32));
return ws.data_ptr<float>();
}
inline uint32_t* get_adamw_work_counter(const torch::Device& dev, cudaStream_t stream) {
const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(dev.index())) << 48) ^ reinterpret_cast<uintptr_t>(
        stream);
std::lock_guard<std::mutex> lk(g_norm_ws_mu);
auto& wc = g_widx_map[key];
if (!wc.defined()) wc = torch::zeros({1}, torch::TensorOptions().device(dev).dtype(torch::kInt32));
return reinterpret_cast<uint32_t*>(wc.data_ptr<int32_t>());
}
template <typename T> __device__ __forceinline__ void col_reduce_128_block(const float* __restrict__ Part, T*
        __restrict__ Out, int64_t G, int64_t D, int64_t blk_idx, float sw[8][128]) {
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const int64_t col = blk_idx * 128 + static_cast<int64_t>(lane) * 4;
float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
if (col + 3 < D) {
    for (int64_t b = warp; b < G; b += 8) {
        uint4 r = ptx_ldg128(Part + b * D + col);
        a0 += __uint_as_float(r.x);
        a1 += __uint_as_float(r.y);
        a2 += __uint_as_float(r.z);
        a3 += __uint_as_float(r.w);
    }
}
sw[warp][lane * 4] = a0;
sw[warp][lane * 4 + 1] = a1;
sw[warp][lane * 4 + 2] = a2;
sw[warp][lane * 4 + 3] = a3;
__syncthreads();
if (tid < 128) {
    const int64_t c = blk_idx * 128 + tid;
    if (c < D) {
        float s = 0.0f;
#pragma unroll
for (int w = 0; w < 8; ++w) s += sw[w][tid];
Out[c] = PtxVecTraits<T>::from_f32(s);
}
}
}
template <typename T> __global__ __launch_bounds__(256, 4) void col_reduce_f32_to_t_ptx_kernel(const float*
        __restrict__ Part, T* __restrict__ Out, int64_t G, int64_t D) {
__shared__ float sw[8][128];
col_reduce_128_block<T>(Part, Out, G, D, static_cast<int64_t>(blockIdx.x), sw);
}
template <typename T> __global__ __launch_bounds__(256, 4) void col_reduce_dual_f32_to_t_ptx_kernel(const float*
        __restrict__ P0, T* __restrict__ O0, int64_t G0, const float* __restrict__ P1, T* __restrict__ O1, int64_t G1,
        int64_t D) {
__shared__ float sw[8][128];
if (blockIdx.x == 0) col_reduce_128_block<T>(P0, O0, G0, D, 0, sw);
else col_reduce_128_block<T>(P1, O1, G1, D, 0, sw);
}
template <typename T> __global__ __launch_bounds__(256, 4) void scale_if_not_one_inplace_ptx_kernel(T* __restrict__ X,
        const float* __restrict__ Sc, int64_t N, bool v128) {
const float s = *Sc;
if (s == 1.0f) return;
constexpr int VEC = PtxVecTraits<T>::VEC;
const int64_t stride = static_cast<int64_t>(gridDim.x) * 256, nv = v128 ? (N / VEC) : 0, ts = nv * VEC;
for (int64_t v = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; v < nv; v += stride) {
float xv[VEC];
PtxVecTraits<T>::load128(X + v * VEC, xv);
#pragma unroll
for (int i = 0; i < VEC; ++i) xv[i] *= s;
PtxVecTraits<T>::store128(X + v * VEC, xv);
}
for (int64_t i = ts + static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < N; i += stride) X[i] =
        PtxVecTraits<T>::from_f32(PtxVecTraits<T>::to_f32(X[i]) * s);
}
template <typename T, bool HAS_SC, bool HAS_LS> __device__ __forceinline__ void ce_scan_row_ptx(const T* __restrict__
        rp, int64_t V_loc, int64_t vs, float sc_l2, float inv_sc, float ls, float s_l2, float sv[32], int64_t si[32],
        float& mr, float& lr, int64_t& amr) {
constexpr int VEC = PtxVecTraits<T>::VEC, BT = 1024;
const int tid = threadIdx.x;
const int64_t nv = ((reinterpret_cast<uintptr_t>(rp) & 15u) == 0u) ? (V_loc / VEC) : 0, ts = nv * VEC;
float mt = -INFINITY, lt = 0.0f;
int64_t amt = vs;
for (int64_t v = tid; v < nv; v += BT) {
float xv[VEC], vmax = -INFINITY;
int64_t bc = v * VEC, vidx = vs + bc;
PtxVecTraits<T>::load128(rp + bc, xv);
#pragma unroll
for (int i = 0; i < VEC; ++i) {
    float z2 = HAS_SC ? (sc_l2 * ptx_fast_tanh_f32((HAS_LS ? xv[i] * ls : xv[i]) * inv_sc)) : (xv[i] * s_l2);
    xv[i] = z2;
    if (z2 > vmax) {
        vmax = z2;
        vidx = vs + bc + i;
    }
}
if (vmax > mt || (vmax == mt && vidx < amt)) {
    if (vmax > mt) {
        lt = (mt == -INFINITY) ? 0.0f : lt * ptx_ex2_f32(mt - vmax);
        mt = vmax;
    }
    amt = vidx;
}
#pragma unroll
for (int i = 0; i < VEC; ++i) lt += ptx_ex2_f32(xv[i] - mt);
}
for (int64_t c = ts + tid; c < V_loc; c += BT) {
float x = PtxVecTraits<T>::to_f32(rp[c]), z2 = HAS_SC ? (sc_l2 * ptx_fast_tanh_f32((HAS_LS ? x * ls : x) * inv_sc)) :
        (x * s_l2);
int64_t gc = vs + c;
if (z2 > mt || (z2 == mt && gc < amt)) {
    if (z2 > mt) {
        lt = (mt == -INFINITY) ? 1.0f : lt * ptx_ex2_f32(mt - z2) + 1.0f;
        mt = z2;
    }
    else lt += 1.0f;
    amt = gc;
}
else if (mt > -INFINITY) lt += ptx_ex2_f32(z2 - mt);
}
amr = amt;
mr = block_reduce_argmax_f32<32>(mt, amr, sv, si);
lr = block_reduce_sum_f32<32>((mt > -INFINITY && mr > -INFINITY) ? lt * ptx_ex2_f32(mt - mr) : 0.0f, sv);
}
template <typename T, bool HAS_SC, bool HAS_LS> __device__ __forceinline__ void ce_grad_row_ptx(T* __restrict__ rp,
        int64_t V_loc, int64_t vs, int64_t tgt, float lse2, float sc_l2, float inv_sc, float ls, float s_l2, float
        dscale) {
constexpr int VEC = PtxVecTraits<T>::VEC, BT = 1024;
const int tid = threadIdx.x;
const int64_t nv = ((reinterpret_cast<uintptr_t>(rp) & 15u) == 0u) ? (V_loc / VEC) : 0, ts = nv * VEC;
const float gmul = HAS_LS ? (ls * dscale) : dscale;
for (int64_t v = tid; v < nv; v += BT) {
float xv[VEC], dxv[VEC];
int64_t bc = v * VEC;
PtxVecTraits<T>::load128(rp + bc, xv);
#pragma unroll
for (int i = 0; i < VEC; ++i) {
    float is_t = ((vs + bc + i) == tgt) ? 1.0f : 0.0f, dx;
    if constexpr (HAS_SC) {
        float t = ptx_fast_tanh_f32((HAS_LS ? xv[i] * ls : xv[i]) * inv_sc);
        dx = (ptx_ex2_f32(fmaf(sc_l2, t, -lse2)) - is_t) * fmaf(-t, t, 1.0f);
    }
    else dx = ptx_ex2_f32(fmaf(xv[i], s_l2, -lse2)) - is_t;
    dxv[i] = dx * gmul;
}
PtxVecTraits<T>::store128(rp + bc, dxv);
}
for (int64_t c = ts + tid; c < V_loc; c += BT) {
float x = PtxVecTraits<T>::to_f32(rp[c]), is_t = ((vs + c) == tgt) ? 1.0f : 0.0f, dx;
if constexpr (HAS_SC) {
    float t = ptx_fast_tanh_f32((HAS_LS ? x * ls : x) * inv_sc);
    dx = (ptx_ex2_f32(fmaf(sc_l2, t, -lse2)) - is_t) * fmaf(-t, t, 1.0f);
}
else dx = ptx_ex2_f32(fmaf(x, s_l2, -lse2)) - is_t;
rp[c] = PtxVecTraits<T>::from_f32(dx * gmul);
}
}
template <typename T> __device__ __forceinline__ void ce_zero_row_ptx(T* __restrict__ rp, int64_t V_loc) {
constexpr int VEC = PtxVecTraits<T>::VEC, BT = 1024;
const int64_t nv = ((reinterpret_cast<uintptr_t>(rp) & 15u) == 0u) ? (V_loc / VEC) : 0, ts = nv * VEC;
float z[VEC] = {};
for (int64_t v = threadIdx.x; v < nv; v += BT) PtxVecTraits<T>::store128(rp + v * VEC, z);
for (int64_t c = ts + threadIdx.x; c < V_loc; c += BT) rp[c] = PtxVecTraits<T>::from_f32(0.0f);
}
template <typename T, bool HAS_SC, bool HAS_LS, bool WG> __global__ __launch_bounds__(1024, 1) void
        rowwise_softcap_ce_inplace_ptx_kernel(T* __restrict__ Logits, const int64_t* __restrict__ Labels, float*
        __restrict__ Lo, float* __restrict__ Co, const float* __restrict__ Dsc, int64_t nr, int64_t V, int64_t sr,
        int64_t ign, float sc, float inv_sc, float ls) {
__shared__ float sv[32];
__shared__ int64_t si[32];
const float sc_l2 = sc * PTX_LOG2E, s_l2 = HAS_LS ? (ls * PTX_LOG2E) : PTX_LOG2E, dscale = (Dsc != nullptr) ? (*Dsc) :
        1.0f;
for (int64_t row = blockIdx.x; row < nr; row += gridDim.x) {
    T* rp = Logits + row * sr;
    const int64_t tgt = Labels[row];
    if (tgt == ign || tgt < 0 || tgt >= V) {
        if (threadIdx.x == 0) {
            Lo[row] = 0.0f;
            Co[row] = 0.0f;
        }
        if constexpr (WG) ce_zero_row_ptx(rp, V);
        continue;
    }
    float mr, lr;
    int64_t amr;
    ce_scan_row_ptx<T, HAS_SC, HAS_LS>(rp, V, 0, sc_l2, inv_sc, ls, s_l2, sv, si, mr, lr, amr);
    const float lse2 = mr + ptx_lg2_f32(lr);
if (threadIdx.x == 0) {
    float xt = PtxVecTraits<T>::to_f32(rp[tgt]), zy2 = HAS_SC ? (sc_l2 * ptx_fast_tanh_f32((HAS_LS ? xt * ls : xt) *
            inv_sc)) : (xt * s_l2);
    Lo[row] = (lse2 - zy2) * PTX_LN2;
    Co[row] = (amr == tgt) ? 1.0f : 0.0f;
}
if constexpr (WG) {
    __syncthreads();
    ce_grad_row_ptx<T, HAS_SC, HAS_LS>(rp, V, 0, tgt, lse2, sc_l2, inv_sc, ls, s_l2, dscale);
}
}
}
__device__ __forceinline__ int64_t pack_f32_col_max_key(float val, int64_t gcol) {
uint32_t u = __float_as_uint(val), su = (u & 0x80000000u) ? ((~u) ^ 0x80000000u) : u;
return static_cast<int64_t>((static_cast<uint64_t>(su) << 32) | static_cast<uint64_t>(0xFFFFFFFFu -
        static_cast<uint32_t>(gcol)));
}
template <typename T, bool HAS_SC, bool HAS_LS> __global__ __launch_bounds__(1024, 1) void
        tp_vocab_ce_stats_ptx_kernel(const T* __restrict__ Logits, const int64_t* __restrict__ Labels, int64_t*
        __restrict__ Ok, float* __restrict__ Lm, float* __restrict__ Ls, float* __restrict__ Lt, int64_t nr, int64_t
        Vl, int64_t sr, int64_t vs, int64_t Vt, int64_t ign, float sc, float inv_sc, float ls) {
__shared__ float sv[32];
__shared__ int64_t si[32];
const float sc_l2 = sc * PTX_LOG2E, s_l2 = HAS_LS ? (ls * PTX_LOG2E) : PTX_LOG2E;
for (int64_t row = blockIdx.x; row < nr; row += gridDim.x) {
    const T* rp = Logits + row * sr;
    const int64_t tgt = Labels[row];
    if (tgt == ign || tgt < 0 || tgt >= Vt) {
        if (threadIdx.x == 0) {
            Ok[row] = pack_f32_col_max_key(-INFINITY, 0);
            Lm[row] = -INFINITY;
            Ls[row] = 0.0f;
            Lt[row] = 0.0f;
        }
        continue;
    }
    float mr, lr;
    int64_t amr;
    ce_scan_row_ptx<T, HAS_SC, HAS_LS>(rp, Vl, vs, sc_l2, inv_sc, ls, s_l2, sv, si, mr, lr, amr);
    if (threadIdx.x == 0) {
        Ok[row] = pack_f32_col_max_key(mr, amr);
        Lm[row] = mr;
        Ls[row] = lr;
        if (tgt >= vs && tgt < vs + Vl) {
            float xt = PtxVecTraits<T>::to_f32(rp[tgt - vs]);
            Lt[row] = HAS_SC ? (sc_l2 * ptx_fast_tanh_f32((HAS_LS ? xt * ls : xt) * inv_sc)) : (xt * s_l2);
        }
        else Lt[row] = 0.0f;
    }
}
}
__global__ __launch_bounds__(256, 4) void tp_vocab_ce_combine_stats_ptx_kernel(const int64_t* __restrict__ Ok, const
        int64_t* __restrict__ Labels, const float* __restrict__ Lm, const float* __restrict__ Ls, const float*
        __restrict__ Lt, float* __restrict__ Sb, float* __restrict__ Gm, float* __restrict__ Co, int64_t nr, int64_t
        Vt, int64_t ign) {
const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
if (row >= nr) return;
const int64_t tgt = Labels[row];
if (tgt == ign || tgt < 0 || tgt >= Vt) {
    Sb[row] = 0.0f;
    Sb[nr + row] = 0.0f;
    Gm[row] = 0.0f;
    Co[row] = 0.0f;
    return;
}
uint64_t pk = static_cast<uint64_t>(Ok[row]);
int32_t s32 = static_cast<int32_t>(static_cast<uint32_t>(pk >> 32));
uint32_t u32 = (s32 < 0) ? (~(static_cast<uint32_t>(s32) ^ 0x80000000u)) : static_cast<uint32_t>(s32);
float mg = __uint_as_float(u32), ml = Lm[row], sl = Ls[row];
int64_t amg = static_cast<int64_t>(0xFFFFFFFFu - static_cast<uint32_t>(pk & 0xFFFFFFFFull));
Sb[row] = (ml > -INFINITY && mg > -INFINITY) ? (sl * ptx_ex2_f32(ml - mg)) : 0.0f;
Sb[nr + row] = Lt[row];
Gm[row] = mg;
Co[row] = (amg == tgt) ? 1.0f : 0.0f;
}
template <typename T, bool HAS_SC, bool HAS_LS> __global__ __launch_bounds__(1024, 1) void
        tp_vocab_ce_grad_inplace_ptx_kernel(T* __restrict__ Logits, const int64_t* __restrict__ Labels, const float*
        __restrict__ Lse2, const float* __restrict__ Dsc, int64_t nr, int64_t Vl, int64_t sr, int64_t vs, int64_t Vt,
        int64_t ign, float sc, float inv_sc, float ls) {
const float sc_l2 = sc * PTX_LOG2E, s_l2 = HAS_LS ? (ls * PTX_LOG2E) : PTX_LOG2E, dscale = (Dsc != nullptr) ? (*Dsc) :
        1.0f;
for (int64_t row = blockIdx.x; row < nr; row += gridDim.x) {
    T* rp = Logits + row * sr;
    const int64_t tgt = Labels[row];
    if (tgt == ign || tgt < 0 || tgt >= Vt) {
        ce_zero_row_ptx(rp, Vl);
        continue;
    }
    ce_grad_row_ptx<T, HAS_SC, HAS_LS>(rp, Vl, vs, tgt, Lse2[row], sc_l2, inv_sc, ls, s_l2, dscale);
}
}
template <typename T> __global__ __launch_bounds__(256, 4) void packed_swiglu_fwd_ptx_kernel(const T* __restrict__ GU,
        T* __restrict__ Out, int64_t M, int64_t I, bool v128) {
constexpr int VEC = PtxVecTraits<T>::VEC;
const int64_t sgu = I << 1;
for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
    const T* rgu = GU + row * sgu;
    T* ro = Out + row * I;
    if (v128) {
        for (int64_t cv = threadIdx.x; cv < I / VEC; cv += blockDim.x) {
            const int64_t c = cv * VEC;
            float gv[VEC], uv[VEC], ov[VEC];
            PtxVecTraits<T>::load128_cs(rgu + c, gv);
            PtxVecTraits<T>::load128_cs(rgu + I + c, uv);
#pragma unroll
for (int i = 0; i < VEC; ++i) ov[i] = (gv[i] * ptx_fast_sigmoid_f32(gv[i])) * uv[i];
PtxVecTraits<T>::store128_cs(ro + c, ov);
}
}
else {
for (int64_t c = threadIdx.x; c < I; c += blockDim.x) {
float g = PtxVecTraits<T>::to_f32(rgu[c]), u = PtxVecTraits<T>::to_f32(rgu[I + c]);
ro[c] = PtxVecTraits<T>::from_f32((g * ptx_fast_sigmoid_f32(g)) * u);
}
}
}
}
template <typename T, bool NEED_H> __global__ __launch_bounds__(256, 4) void packed_swiglu_bwd_recompute_ptx_kernel(
        const T* __restrict__ dH, const T* __restrict__ GU, T* __restrict__ dGU, T* __restrict__ Hr, int64_t M, int64_t
        I, bool v128) {
constexpr int VEC = PtxVecTraits<T>::VEC;
const int64_t sgu = I << 1;
for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
const T* rdh = dH + row * I, *rgu = GU + row * sgu;
T* rdgu = dGU + row * sgu, *rhr = NEED_H ? (Hr + row * I) : nullptr;
if (v128) {
for (int64_t cv = threadIdx.x; cv < I / VEC; cv += blockDim.x) {
const int64_t c = cv * VEC;
float dhv[VEC], gv[VEC], uv[VEC], dgv[VEC], duv[VEC], hv[VEC];
PtxVecTraits<T>::load128_cs(rdh + c, dhv);
PtxVecTraits<T>::load128_cs(rgu + c, gv);
PtxVecTraits<T>::load128_cs(rgu + I + c, uv);
#pragma unroll
for (int i = 0; i < VEC; ++i) {
    float s = ptx_fast_sigmoid_f32(gv[i]), sg = gv[i] * s;
    if constexpr (NEED_H) hv[i] = sg * uv[i];
    dgv[i] = dhv[i] * uv[i] * (s * fmaf(gv[i], 1.0f - s, 1.0f));
    duv[i] = dhv[i] * sg;
}
PtxVecTraits<T>::store128_cs(rdgu + c, dgv);
PtxVecTraits<T>::store128_cs(rdgu + I + c, duv);
if constexpr (NEED_H) PtxVecTraits<T>::store128_cs(rhr + c, hv);
}
}
else {
for (int64_t c = threadIdx.x; c < I; c += blockDim.x) {
float dh = PtxVecTraits<T>::to_f32(rdh[c]), g = PtxVecTraits<T>::to_f32(rgu[c]), u = PtxVecTraits<T>::to_f32(rgu[I +
        c]), s = ptx_fast_sigmoid_f32(g), sg = g * s;
if constexpr (NEED_H) rhr[c] = PtxVecTraits<T>::from_f32(sg * u);
rdgu[c] = PtxVecTraits<T>::from_f32(dh * u * (s * fmaf(g, 1.0f - s, 1.0f)));
rdgu[I + c] = PtxVecTraits<T>::from_f32(dh * sg);
}
}
}
}
template <typename T, bool HAS_QW, bool HAS_KW, bool MUL_FP32>
__global__ __launch_bounds__(128, 4) void qkv_qknorm_rope_bshd_fwd_hd128_ptx_kernel(const T* __restrict__ QKV, const T*
        __restrict__ Qw, const T* __restrict__ Kw, const T* __restrict__ Cos, const T* __restrict__ Sin, T*
        __restrict__ Qo, T* __restrict__ Ko, T* __restrict__ Vo, float* __restrict__ Rq, float* __restrict__ Rk,
        int64_t B, int64_t S, int64_t Hq, int64_t Hkv, int hq_sh, int hkv_sh, int s_sh, int64_t cs_sb, int64_t cs_ss,
        float eps, float w_off, bool cs_half) {
    constexpr int64_t D = 128;
    constexpr float INV_D = 1.0f / 128.0f;
    constexpr int VEC = PtxVecTraits<T>::VEC, LPH = 128 / VEC, HL = LPH / 2, HPC = 128 / LPH;
    const int hid_cta = threadIdx.x / LPH, hl = threadIdx.x & (LPH - 1), eoff = hl * VEC, cs_off = (cs_half ? (hl & (HL
            - 1)) : hl) * VEC;
    const uint32_t hmask = (LPH == 16) ? ((threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu) : 0xffffffffu;
    const bool is_lo = (hl < HL);
    const int64_t wpg = static_cast<int64_t>(gridDim.x) * HPC, tq = B * S * Hq, tqk = tq + B * S * Hkv, tall = tqk + B
            * S * Hkv, qkv_s = (Hq + 2 * Hkv) * D;
    float qw[VEC], kw[VEC];
if constexpr (HAS_QW) { PtxVecTraits<T>::load128(Qw + eoff, qw);
#pragma unroll
for (int i = 0; i < VEC; ++i) {
    qw[i] += w_off;
    if constexpr (!MUL_FP32) qw[i] = PtxVecTraits<T>::round_t(qw[i]);
}
}
if constexpr (HAS_KW) {
PtxVecTraits<T>::load128(Kw + eoff, kw);
#pragma unroll
for (int i = 0; i < VEC; ++i) {
    kw[i] += w_off;
    if constexpr (!MUL_FP32) kw[i] = PtxVecTraits<T>::round_t(kw[i]);
}
}
const int64_t gw = static_cast<int64_t>(blockIdx.x) * HPC + hid_cta, w0 = (tall * gw) / wpg, w1 = (tall * (gw + 1)) /
        wpg;
for (int64_t wid = w0; wid < w1; ++wid) {
if (wid >= tqk) {
    int64_t vid = wid - tqk, bs, h;
    fast_divmod_i64(vid, Hkv, hkv_sh, bs, h);
    ptx_stg128(Vo + vid * D + eoff, ptx_ldg128(QKV + bs * qkv_s + (Hq + Hkv + h) * D + eoff));
    continue;
}
const bool is_q = (wid < tq);
const int64_t lid = is_q ? wid : (wid - tq);
int64_t bs, h, b, s;
fast_divmod_i64(lid, is_q ? Hq : Hkv, is_q ? hq_sh : hkv_sh, bs, h);
fast_divmod_i64(bs, S, s_sh, b, s);
const T* src = QKV + bs * qkv_s + (is_q ? h : (Hq + h)) * D, *cr = Cos + b * cs_sb + s * cs_ss, *sr = Sin + b * cs_sb +
        s * cs_ss;
T* dst = (is_q ? Qo : Ko) + lid * D;
float xv[VEC], cv[VEC], sv[VEC], ov[VEC];
PtxVecTraits<T>::load128(src + eoff, xv);
PtxVecTraits<T>::load128(cr + cs_off, cv);
PtxVecTraits<T>::load128(sr + cs_off, sv);
if (is_q ? HAS_QW : HAS_KW) {
    float ssq = 0.0f;
#pragma unroll
for (int i = 0; i < VEC; ++i) ssq = fmaf(xv[i], xv[i], ssq);
float rstd = ptx_rsqrt_f32(subwarp_reduce_sum_f32<LPH>(ssq, hmask) * INV_D + eps);
if (hl == 0) {
    if (is_q) Rq[lid] = rstd;
    else Rk[lid] = rstd;
}
#pragma unroll
for (int i = 0; i < VEC; ++i) {
    float xh = xv[i] * rstd;
    if constexpr (!MUL_FP32) xh = PtxVecTraits<T>::round_t(xh);
    float wv = is_q ? qw[i] : kw[i];
    float y = xh * wv;
    if constexpr (!MUL_FP32) y = PtxVecTraits<T>::round_t(y);
    xv[i] = y;
}
}
else if (hl == 0) {
if (is_q) Rq[lid] = 1.0f;
else Rk[lid] = 1.0f;
}
#pragma unroll
for (int i = 0; i < VEC; ++i) {
    float xp = __shfl_xor_sync(hmask, xv[i], HL);
    ov[i] = fmaf(xv[i], cv[i], (is_lo ? -xp : xp) * sv[i]);
}
PtxVecTraits<T>::store128(dst + eoff, ov);
}
}
template <typename T, bool HAS_QW, bool HAS_KW>
__global__ __launch_bounds__(128, 4) void qkv_qknorm_rope_bshd_bwd_hd128_ptx_kernel(const T* __restrict__ dQo, const T*
        __restrict__ dKo, const T* __restrict__ dVo, const T* __restrict__ QKV, const T* __restrict__ Qw, const T*
        __restrict__ Kw, const float* __restrict__ Rq, const float* __restrict__ Rk, const T* __restrict__ Cos, const
        T* __restrict__ Sin, T* __restrict__ dQKV, float* __restrict__ dWqp, float* __restrict__ dWkp, int64_t B,
        int64_t S, int64_t Hq, int64_t Hkv, int hq_sh, int hkv_sh, int s_sh, int64_t cs_sb, int64_t cs_ss, int64_t nq,
        int64_t nk, int64_t nv, float w_off, bool need_dwq, bool need_dwk, bool cs_half) {
    constexpr int64_t D = 128;
    constexpr float INV_D = 1.0f / 128.0f;
    constexpr int VEC = PtxVecTraits<T>::VEC, LPH = 128 / VEC, HL = LPH / 2, HPC = 128 / LPH;
    __shared__ float smem_dw[HPC * 128];
    const int hid_cta = threadIdx.x / LPH, hl = threadIdx.x & (LPH - 1), tid = threadIdx.x, eoff = hl * VEC, cs_off =
            (cs_half ? (hl & (HL - 1)) : hl) * VEC;
    const uint32_t hmask = (LPH == 16) ? ((threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu) : 0xffffffffu;
    const bool is_lo = (hl < HL);
    const int64_t qkv_s = (Hq + 2 * Hkv) * D;
if (blockIdx.x >= nq + nk) {
    const int64_t lc = blockIdx.x - (nq + nk), tv = B * S * Hkv, gw = lc * HPC + hid_cta, v0 = (tv * gw) / (nv * HPC),
            v1 = (tv * (gw + 1)) / (nv * HPC);
    for (int64_t vid = v0; vid < v1; ++vid) {
        int64_t bs, h;
        fast_divmod_i64(vid, Hkv, hkv_sh, bs, h);
        ptx_stg128(dQKV + bs * qkv_s + (Hq + Hkv + h) * D + eoff, ptx_ldg128(dVo + vid * D + eoff));
    }
    return;
}
const bool is_q = (blockIdx.x < nq), has_w = is_q ? HAS_QW : HAS_KW, need_dw = is_q ? (HAS_QW && need_dwq) : (HAS_KW &&
        need_dwk);
const int64_t lc = is_q ? blockIdx.x : (blockIdx.x - nq), lg = is_q ? nq : nk, Hc = is_q ? Hq : Hkv, th = B * S * Hc;
const int hsh = is_q ? hq_sh : hkv_sh;
const T* wp = is_q ? Qw : Kw;
float wv[VEC], dw[VEC] = {};
if (has_w) {
    PtxVecTraits<T>::load128(wp + eoff, wv);
#pragma unroll
for (int i = 0; i < VEC; ++i) wv[i] += w_off;
}
const int64_t gw = lc * HPC + hid_cta, lo_w = (th * gw) / (lg * HPC), hi_w = (th * (gw + 1)) / (lg * HPC);
for (int64_t wid = lo_w; wid < hi_w; ++wid) {
int64_t bs, h, b, s;
fast_divmod_i64(wid, Hc, hsh, bs, h);
fast_divmod_i64(bs, S, s_sh, b, s);
const T* dys = (is_q ? dQo : dKo) + wid * D, *xs = QKV + bs * qkv_s + (is_q ? h : (Hq + h)) * D, *cr = Cos + b * cs_sb
        + s * cs_ss, *sr = Sin + b * cs_sb + s * cs_ss;
T* dxd = dQKV + bs * qkv_s + (is_q ? h : (Hq + h)) * D;
float dyv[VEC], cv[VEC], sv[VEC], uv[VEC];
PtxVecTraits<T>::load128(dys + eoff, dyv);
PtxVecTraits<T>::load128(cr + cs_off, cv);
PtxVecTraits<T>::load128(sr + cs_off, sv);
#pragma unroll
for (int i = 0; i < VEC; ++i) {
    float dys_p = __shfl_xor_sync(hmask, dyv[i] * sv[i], HL);
    uv[i] = fmaf(dyv[i], cv[i], is_lo ? dys_p : -dys_p);
}
if (!has_w) {
    PtxVecTraits<T>::store128(dxd + eoff, uv);
    continue;
}
const float rstd = is_q ? Rq[wid] : Rk[wid];
float xv[VEC], uw[VEC], ds = 0.0f;
PtxVecTraits<T>::load128(xs + eoff, xv);
#pragma unroll
for (int i = 0; i < VEC; ++i) {
    xv[i] *= rstd;
    uw[i] = uv[i] * wv[i];
    ds = fmaf(uw[i], xv[i], ds);
}
float kd = subwarp_reduce_sum_f32<LPH>(ds, hmask) * INV_D;
#pragma unroll
for (int i = 0; i < VEC; ++i) {
    float gx = rstd * fmaf(-xv[i], kd, uw[i]);
    if (need_dw) dw[i] = fmaf(uv[i], xv[i], dw[i]);
    uw[i] = gx;
}
PtxVecTraits<T>::store128(dxd + eoff, uw);
}
if (need_dw) {
float* md = smem_dw + hid_cta * 128 + eoff;
#pragma unroll
for (int i = 0; i < VEC; ++i) md[i] = dw[i]; __syncthreads(); float sd = 0.0f;
#pragma unroll
for (int h = 0; h < HPC; ++h) sd += smem_dw[h * 128 + tid];
(is_q ? dWqp : dWkp)[lc * 128 + tid] = sd;
}
}
__global__ __launch_bounds__(256, 4) void count_active_labels_ptx_kernel(const int64_t* __restrict__ L, int32_t*
        __restrict__ Bc, int64_t N, int64_t ign, int64_t V, int64_t cs) {
__shared__ int32_t sw[8];
const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
const int64_t st = static_cast<int64_t>(blockIdx.x) * cs, en = (st + cs < N) ? (st + cs) : N;
int32_t cnt = 0;
for (int64_t i = st + tid; i < en; i += 256) {
    int64_t y = L[i];
    if (y != ign && y >= 0 && y < V) ++cnt;
}
#pragma unroll
for (int off = 16; off >= 1; off >>= 1) cnt += __shfl_down_sync(0xffffffffu, cnt, off);
if (lane == 0) sw[wid] = cnt;
__syncthreads();
if (wid == 0) {
    int32_t v = (lane < 8) ? sw[lane] : 0;
#pragma unroll
for (int off = 4; off >= 1; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
if (lane == 0) Bc[blockIdx.x] = v;
}
}
__global__ __launch_bounds__(256, 4) void scatter_active_labels_ptx_kernel(const int64_t* __restrict__ L, const
        int32_t* __restrict__ Bc, int64_t* __restrict__ Ao, int64_t* __restrict__ To, int64_t N, int64_t ign, int64_t
        V, int64_t cs, int32_t nb) {
__shared__ int32_t sc[256], sw[8], s_base;
const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
sc[tid] = (tid < nb) ? Bc[tid] : 0;
__syncthreads();
if (tid == 0) {
int32_t bb = 0, tot = 0;
for (int32_t b = 0; b < nb; ++b) {
    if (b == static_cast<int32_t>(blockIdx.x)) bb = tot;
    tot += sc[b];
}
s_base = bb;
if (blockIdx.x == 0) To[0] = static_cast<int64_t>(tot);
}
__syncthreads();
int64_t rbase = static_cast<int64_t>(s_base);
const int64_t st = static_cast<int64_t>(blockIdx.x) * cs, en = (st + cs < N) ? (st + cs) : N;
const uint32_t lml = (1u << lane) - 1u;
for (int64_t tile = st; tile < en; tile += 256) {
const int64_t idx = tile + tid;
bool valid = (idx < en) && (L[idx] != ign && L[idx] >= 0 && L[idx] < V);
uint32_t bal = __ballot_sync(0xffffffffu, valid);
if (lane == 0) sw[wid] = __popc(bal); __syncthreads(); int32_t wb = 0, tt = 0;
#pragma unroll
for (int w = 0; w < 8; ++w) {
    if (w == wid) wb = tt;
    tt += sw[w];
}
if (valid) Ao[rbase + wb + __popc(bal & lml)] = idx;
rbase += tt;
__syncthreads();
}
}
template <typename T> inline int64_t ce_grid_size(int64_t nr, int64_t V, int dev) {
return std::min<int64_t>(nr, std::max<int64_t>(32, std::min<int64_t>(device_nsms_cuda(dev), (38LL * 1024LL * 1024LL) /
        std::max<int64_t>(1, V * static_cast<int64_t>(sizeof(T))))));
}
template <typename T> void launch_rowwise_ce_typed(torch::Tensor logits, torch::Tensor labels, torch::Tensor lo,
        torch::Tensor co, int64_t ign, float sc, bool hsc, float ls, bool hls, bool wg, c10::optional<torch::Tensor>
        dso) {
const int64_t nr = logits.size(0), V = logits.size(1);
if (nr == 0 || V == 0) return;
cudaStream_t st = at::cuda::getCurrentCUDAStream(logits.device().index());
const float inv_sc = hsc ? (1.0f / sc) : 0.0f;
const int64_t grid = ce_grid_size<T>(nr, V, logits.device().index());
const float* dsc = (dso.has_value() && dso->defined()) ? dso->data_ptr<float>() : nullptr;
#define LCE(SC, LS, WG) rowwise_softcap_ce_inplace_ptx_kernel<T, SC, LS, WG><<<grid, 1024, 0, st>>>(typed_ptr<T>(logits), labels.data_ptr<int64_t>(), lo.data_ptr<float>(), co.data_ptr<float>(), dsc, nr, V, logits.stride(0), ign, sc, inv_sc, ls); break
switch ((hsc ? 4 : 0) | (hls ? 2 : 0) | (wg ? 1 : 0)) {
    case 0: LCE(false,false,false);
    case 1: LCE(false,false,true);
    case 2: LCE(false,true,false);
    case 3: LCE(false,true,true);
    case 4: LCE(true,false,false);
    case 5: LCE(true,false,true);
    case 6: LCE(true,true,false);
    case 7: LCE(true,true,true);
}
#undef LCE
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <typename T> void launch_tp_vocab_ce_stats_typed(torch::Tensor logits, torch::Tensor labels, torch::Tensor
        okey, torch::Tensor lmax, torch::Tensor lsum, torch::Tensor ltgt, int64_t vs, int64_t vt, int64_t ign, float
        sc, bool hsc, float ls, bool hls) {
const int64_t nr = logits.size(0), Vl = logits.size(1);
if (nr == 0 || Vl == 0) return;
cudaStream_t st = at::cuda::getCurrentCUDAStream(logits.device().index());
const float inv_sc = hsc ? (1.0f / sc) : 0.0f;
const int64_t grid = ce_grid_size<T>(nr, Vl, logits.device().index());
#define LTPS(SC, LS) tp_vocab_ce_stats_ptx_kernel<T, SC, LS><<<grid, 1024, 0, st>>>(typed_cptr<T>(logits), labels.data_ptr<int64_t>(), okey.data_ptr<int64_t>(), lmax.data_ptr<float>(), lsum.data_ptr<float>(), ltgt.data_ptr<float>(), nr, Vl, logits.stride(0), vs, vt, ign, sc, inv_sc, ls); break
switch ((hsc ? 2 : 0) | (hls ? 1 : 0)) {
    case 0: LTPS(false,false);
    case 1: LTPS(false,true);
    case 2: LTPS(true,false);
    case 3: LTPS(true,true);
}
#undef LTPS
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <typename T> void launch_tp_vocab_ce_grad_typed(torch::Tensor logits, torch::Tensor labels, torch::Tensor
        lse2, int64_t vs, int64_t vt, int64_t ign, float sc, bool hsc, float ls, bool hls, c10::optional<torch::Tensor>
        dso) {
const int64_t nr = logits.size(0), Vl = logits.size(1);
if (nr == 0 || Vl == 0) return;
cudaStream_t st = at::cuda::getCurrentCUDAStream(logits.device().index());
const float inv_sc = hsc ? (1.0f / sc) : 0.0f;
const int64_t grid = ce_grid_size<T>(nr, Vl, logits.device().index());
const float* dsc = (dso.has_value() && dso->defined()) ? dso->data_ptr<float>() : nullptr;
#define LTPG(SC, LS) tp_vocab_ce_grad_inplace_ptx_kernel<T, SC, LS><<<grid, 1024, 0, st>>>(typed_ptr<T>(logits), labels.data_ptr<int64_t>(), lse2.data_ptr<float>(), dsc, nr, Vl, logits.stride(0), vs, vt, ign, sc, inv_sc, ls); break
switch ((hsc ? 2 : 0) | (hls ? 1 : 0)) {
    case 0: LTPG(false,false);
    case 1: LTPG(false,true);
    case 2: LTPG(true,false);
    case 3: LTPG(true,true);
}
#undef LTPG
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <typename T> void launch_scale_if_not_one_typed(torch::Tensor x, torch::Tensor sc) {
const int64_t N = x.numel();
if (N == 0) return;
TORCH_CHECK(x.is_contiguous() && sc.scalar_type() == torch::kFloat32 && sc.numel() == 1);
T* xp = typed_ptr<T>(x);
const bool v128 = ((reinterpret_cast<uintptr_t>(xp) & 15u) == 0u);
const int64_t grid = std::min<int64_t>((N + 255) / 256, device_nsms_cuda(x.device().index()) * 4);
scale_if_not_one_inplace_ptx_kernel<T><<<grid, 256, 0, at::cuda::getCurrentCUDAStream(x.device().index())>>>(xp,
        sc.data_ptr<float>(), N, v128);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
template <typename T> torch::Tensor launch_packed_swiglu_fwd_typed(torch::Tensor gu) {
const int64_t M = gu.size(0), I = gu.size(1) / 2;
auto out = torch::empty({M, I}, gu.options());
if (M == 0 || I == 0) return out;
const T* gup = typed_cptr<T>(gu);
T* op = typed_ptr<T>(out);
packed_swiglu_fwd_ptx_kernel<T><<<std::min<int64_t>(M, device_nsms_cuda(gu.device().index()) * 8), 256, 0,
        at::cuda::getCurrentCUDAStream(gu.device().index())>>>(gup, op, M, I, ((reinterpret_cast<uintptr_t>(gup) |
        reinterpret_cast<uintptr_t>(op)) & 15u) == 0u && ((I % PtxVecTraits<T>::VEC) == 0));
C10_CUDA_KERNEL_LAUNCH_CHECK();
return out;
}
template <typename T> std::vector<torch::Tensor> launch_packed_swiglu_bwd_recompute_typed(torch::Tensor dh,
        torch::Tensor gu, bool nh) {
const int64_t M = gu.size(0), I = gu.size(1) / 2;
auto dgu = torch::empty_like(gu);
torch::Tensor hr = nh ? torch::empty({M, I}, gu.options()) : torch::Tensor();
if (M == 0 || I == 0) return {dgu, hr};
const T* dhp = typed_cptr<T>(dh), *gup = typed_cptr<T>(gu);
T* dgup = typed_ptr<T>(dgu), *hrp = nh ? typed_ptr<T>(hr) : nullptr;
const bool v128 = ((reinterpret_cast<uintptr_t>(dhp) | reinterpret_cast<uintptr_t>(gup) | reinterpret_cast<uintptr_t>(
        dgup) | (nh ? reinterpret_cast<uintptr_t>(hrp) : 0u)) & 15u) == 0u && ((I % PtxVecTraits<T>::VEC) == 0);
cudaStream_t st = at::cuda::getCurrentCUDAStream(gu.device().index());
const int64_t grid = std::min<int64_t>(M, device_nsms_cuda(gu.device().index()) * 8);
if (nh) packed_swiglu_bwd_recompute_ptx_kernel<T, true><<<grid, 256, 0, st>>>(dhp, gup, dgup, hrp, M, I, v128);
else packed_swiglu_bwd_recompute_ptx_kernel<T, false><<<grid, 256, 0, st>>>(dhp, gup, dgup, nullptr, M, I, v128);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {dgu, hr};
}
template <typename T> std::vector<torch::Tensor> launch_qkv_fwd_typed(torch::Tensor qkv, c10::optional<torch::Tensor>
        qw, c10::optional<torch::Tensor> kw, torch::Tensor cos, torch::Tensor sin, int64_t Hq, int64_t Hkv, int64_t D,
        float eps, float wo, bool mf) {
TORCH_CHECK(D == 128, "head_dim must be 128");
const int64_t B = qkv.size(0), S = qkv.size(1);
auto qo = torch::empty({B, S, Hq, D}, qkv.options()), ko = torch::empty({B, S, Hkv, D}, qkv.options()), vo =
        torch::empty({B, S, Hkv, D}, qkv.options());
auto rq = torch::empty({B, S, Hq}, qkv.options().dtype(torch::kFloat32)), rk = torch::empty({B, S, Hkv}, qkv.options(
        ).dtype(torch::kFloat32));
if (B == 0 || S == 0) return {qo, ko, vo, rq, rk};
const bool hqw = qw.has_value() && qw->defined(), hkw = kw.has_value() && kw->defined();
TORCH_CHECK(hqw == hkw, "qw/kw mismatch");
constexpr int64_t HPC = PtxVecTraits<T>::VEC;
const int64_t grid = std::min<int64_t>((B * S * (Hq + 2 * Hkv) + HPC - 1) / HPC, device_nsms_cuda(qkv.device().index())
        * 8), cs_sb = (cos.size(0) == 1) ? 0 : cos.stride(0), cs_ss = cos.stride(1);
cudaStream_t st = at::cuda::getCurrentCUDAStream(qkv.device().index());
auto go = [&](auto hw, auto mfp) {
    qkv_qknorm_rope_bshd_fwd_hd128_ptx_kernel<T, decltype(hw)::value, decltype(hw)::value, decltype(
            mfp)::value><<<grid, 128, 0, st>>>(typed_cptr<T>(qkv), hqw ? typed_cptr<T>(*qw) : nullptr, hkw ?
            typed_cptr<T>(*kw) : nullptr, typed_cptr<T>(cos), typed_cptr<T>(sin), typed_ptr<T>(qo), typed_ptr<T>(ko),
            typed_ptr<T>(vo), rq.data_ptr<float>(), rk.data_ptr<float>(), B, S, Hq, Hkv, pow2_shift_host(Hq),
            pow2_shift_host(Hkv), pow2_shift_host(S), cs_sb, cs_ss, eps, wo, cos.size(-1) == 64);
};
if (hqw) {
    if (mf) go(std::true_type{}, std::true_type{});
    else go(std::true_type{}, std::false_type{});
}
else go(std::false_type{}, std::false_type{});
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {qo, ko, vo, rq, rk};
}
template <typename T> std::vector<torch::Tensor> launch_qkv_bwd_typed(torch::Tensor dq, torch::Tensor dk, torch::Tensor
        dv, torch::Tensor qkv, c10::optional<torch::Tensor> qw, c10::optional<torch::Tensor> kw, torch::Tensor rq,
        torch::Tensor rk, torch::Tensor cos, torch::Tensor sin, int64_t Hq, int64_t Hkv, int64_t D, float wo, bool
        ndwq, bool ndwk) {
TORCH_CHECK(D == 128, "head_dim must be 128");
const int64_t B = qkv.size(0), S = qkv.size(1);
const bool hqw = qw.has_value() && qw->defined(), hkw = kw.has_value() && kw->defined();
TORCH_CHECK(hqw == hkw, "qw/kw mismatch");
auto dqkv = torch::empty_like(qkv);
torch::Tensor dwq = (hqw && ndwq) ? torch::empty({D}, qw->options()) : torch::Tensor(), dwk = (hkw && ndwk) ?
        torch::empty({D}, kw->options()) : torch::Tensor();
if (B == 0 || S == 0) {
    if (dwq.defined()) dwq.zero_();
    if (dwk.defined()) dwk.zero_();
    return {dqkv, dwq, dwk};
}
constexpr int64_t HPC = PtxVecTraits<T>::VEC;
const int64_t nsms = device_nsms_cuda(qkv.device().index()), nq = std::min<int64_t>(std::max<int64_t>(1, (B * S * Hq +
        HPC - 1) / HPC), nsms * 4), nk = std::min<int64_t>(std::max<int64_t>(1, (B * S * Hkv + HPC - 1) / HPC), nsms),
        cs_sb = (cos.size(0) == 1) ? 0 : cos.stride(0), cs_ss = cos.stride(1);
cudaStream_t st = at::cuda::getCurrentCUDAStream(qkv.device().index());
float* dWqp = nullptr, *dWkp = nullptr;
if ((hqw && ndwq) || (hkw && ndwk)) {
    dWqp = get_norm_bwd_workspace(qkv.device(), st, (nq + nk) * D);
    dWkp = dWqp + nq * D;
}
auto go = [&](auto hw) {
    qkv_qknorm_rope_bshd_bwd_hd128_ptx_kernel<T, decltype(hw)::value, decltype(hw)::value><<<nq + nk + nk, 128, 0,
            st>>>(typed_cptr<T>(dq), typed_cptr<T>(dk), typed_cptr<T>(dv), typed_cptr<T>(qkv), hqw ? typed_cptr<T>(*qw)
            : nullptr, hkw ? typed_cptr<T>(*kw) : nullptr, rq.data_ptr<float>(), rk.data_ptr<float>(), typed_cptr<T>(
            cos), typed_cptr<T>(sin), typed_ptr<T>(dqkv), dWqp, dWkp, B, S, Hq, Hkv, pow2_shift_host(Hq),
            pow2_shift_host(Hkv), pow2_shift_host(S), cs_sb, cs_ss, nq, nk, nk, wo, ndwq, ndwk, cos.size(-1) == 64);
};
if (hqw) go(std::true_type{});
else go(std::false_type{});
if (hqw && ndwq && hkw && ndwk) col_reduce_dual_f32_to_t_ptx_kernel<T><<<2, 256, 0, st>>>(dWqp, typed_ptr<T>(dwq), nq,
        dWkp, typed_ptr<T>(dwk), nk, D);
else {
    if (hqw && ndwq) col_reduce_f32_to_t_ptx_kernel<T><<<1, 256, 0, st>>>(dWqp, typed_ptr<T>(dwq), nq, D);
    if (hkw && ndwk) col_reduce_f32_to_t_ptx_kernel<T><<<1, 256, 0, st>>>(dWkp, typed_ptr<T>(dwk), nk, D);
}
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {dqkv, dwq, dwk};
}
struct alignas(16) BF16SRParamDesc {
uint64_t p_ptr, g_ptr, m_ptr, v_ptr;
int64_t numel, chunk_start, chunk_end;
uint64_t param_hash;
uint32_t group_idx, aligned16;
uint64_t _pad0;
};
struct BF16SRGroupParams {
float beta1, one_minus_beta1, beta2, one_minus_beta2, step_size, bc2_sqrt, eps, wd_factor;
};
struct BF16SRGroupTable {
BF16SRGroupParams groups[8];
};
__device__ __forceinline__ float ptx_div_full_f32(float a, float b) {
    float y;
    asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
    return y;
}
__device__ __forceinline__ uint64_t splitmix64_dev(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
__device__ __forceinline__ uint4 philox4x32_10(uint4 c, uint2 k) {
    constexpr uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u, W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
#pragma unroll
for (int r = 0; r < 10; ++r) {
    uint32_t hi0 = __umulhi(M0, c.x), lo0 = M0 * c.x, hi1 = __umulhi(M1, c.z), lo1 = M1 * c.z;
    c.x = hi1 ^ c.y ^ k.x;
    c.y = lo1;
    c.z = hi0 ^ c.w ^ k.y;
    c.w = lo0;
    k.x += W0;
    k.y += W1;
}
return c;
}
__device__ __forceinline__ uint16_t sr_f32_to_bf16_u16(float x, uint32_t n16) {
return static_cast<uint16_t>((__float_as_uint(x) + n16) >> 16);
}
__device__ __forceinline__ uint32_t sr_f32x2_u32(float a, float b, uint32_t n0, uint32_t n1) {
return static_cast<uint32_t>(sr_f32_to_bf16_u16(a, n0)) | (static_cast<uint32_t>(sr_f32_to_bf16_u16(b, n1)) << 16);
}
__device__ __forceinline__ void load_bf16x8_cs(const __nv_bfloat16* p, float o[8]) {
unpack_bf16x8(ptx_ldg128_cs(p), o);
}
template <bool FAST_APPROX> __global__ __launch_bounds__(256, 4) void sm90_persistent_adamw_bf16_sr_kernel(const
        BF16SRParamDesc* __restrict__ descs, int64_t np, int64_t tc, BF16SRGroupTable gt, uint64_t smix, const float*
        __restrict__ gsp, const bool* __restrict__ skp, uint32_t* __restrict__ widx) {
    if (skp != nullptr && *skp) return;
    const bool hs = (gsp != nullptr);
    const float gs = hs ? (*gsp) : 1.0f, gs_bf16 = hs ? __bfloat162float(__float2bfloat16_rn(gs)) : 1.0f;
    __shared__ int64_t s_c0;
    int64_t cur = 0;
    const int64_t gsz = static_cast<int64_t>(gridDim.x), sc0 = (tc * static_cast<int64_t>(blockIdx.x)) / gsz, sc1 = (tc
            * (static_cast<int64_t>(blockIdx.x) + 1)) / gsz;
    bool first_batch = true;
    for (;;) {
        int64_t c0, c1;
        if constexpr (FAST_APPROX) {
            __syncthreads();
            if (threadIdx.x == 0) s_c0 = static_cast<int64_t>(atomicAdd(widx, 4u));
            __syncthreads();
            c0 = s_c0;
            if (c0 >= tc) break;
            c1 = (c0 + 4LL < tc) ? (c0 + 4LL) : tc;
        }
        else {
            if (!first_batch) break;
            first_batch = false;
            c0 = sc0;
            c1 = sc1;
            if (c0 >= c1) break;
        }
        if (cur == 0 && c0 > 0) {
            int64_t lo = 0, hi = np - 1;
            while (lo < hi) {
                int64_t m = lo + ((hi - lo) >> 1);
                if (c0 < descs[m].chunk_end) hi = m;
                else lo = m + 1;
            }
            cur = lo;
        }
        for (int64_t cid = c0; cid < c1; ++cid) {
            while (cur + 1 < np && cid >= descs[cur].chunk_end) ++cur;
            const BF16SRParamDesc d = descs[cur];
            const BF16SRGroupParams gp = gt.groups[d.group_idx];
            const float inv_bc2 = FAST_APPROX ? (1.0f / gp.bc2_sqrt) : 0.0f;
            const bool al16 = (d.aligned16 & 1u) != 0u, g_f32 = (d.aligned16 & 2u) != 0u, p_f32 = (d.aligned16 & 4u) !=
                    0u;
            const int64_t base = (cid - d.chunk_start) * 65536LL, clen = (d.numel - base) < 65536LL ? (d.numel - base)
                    : 65536LL;
            if (p_f32) {
                float* pb = reinterpret_cast<float*>(d.p_ptr) + base, *mb = reinterpret_cast<float*>(d.m_ptr) + base,
                        *vb = reinterpret_cast<float*>(d.v_ptr) + base;
                const int64_t ts = al16 ? (clen & ~3LL) : 0;
                for (int64_t off = static_cast<int64_t>(threadIdx.x) * 4; off < ts; off += 1024) {
                    uint4 pr = ptx_ldg128_cs(pb + off), mr = ptx_ldg128_cs(mb + off), vr = ptx_ldg128_cs(vb + off);
                    float pf[4] = {__uint_as_float(pr.x), __uint_as_float(pr.y), __uint_as_float(pr.z),
                            __uint_as_float(pr.w)}, mf[4] = {__uint_as_float(mr.x), __uint_as_float(mr.y),
                            __uint_as_float(mr.z), __uint_as_float(mr.w)}, vf[4] = {__uint_as_float(vr.x),
                            __uint_as_float(vr.y), __uint_as_float(vr.z), __uint_as_float(vr.w)}, gf[4];
                    if (g_f32) {
                        uint4 gr = ptx_ldg128_cs(reinterpret_cast<const float*>(d.g_ptr) + base + off);
                        gf[0]=__uint_as_float(gr.x);
                        gf[1]=__uint_as_float(gr.y);
                        gf[2]=__uint_as_float(gr.z);
                        gf[3]=__uint_as_float(gr.w);
                    }
                    else {
                        uint2 gr;
                        asm("ld.global.cs.v2.b32 {%0,%1}, [%2];" : "=r"(gr.x), "=r"(gr.y) : "l"(reinterpret_cast<const
                                __nv_bfloat16*>(d.g_ptr) + base + off));
                        float2 f0 = bf16x2_u32_to_f32x2(gr.x), f1 = bf16x2_u32_to_f32x2(gr.y);
                        gf[0]=f0.x;
                        gf[1]=f0.y;
                        gf[2]=f1.x;
                        gf[3]=f1.y;
                    }
#pragma unroll
for (int i = 0; i < 4; ++i) {
    float ge = hs ? ((gs == 0.0f) ? 0.0f : (g_f32 ? __fmul_rn(gf[i], gs) : __bfloat162float(__float2bfloat16_rn(
            __fmul_rn(gf[i], gs_bf16))))) : gf[i], ea = __fmaf_rn(gp.one_minus_beta1, ge, __fmul_rn(gp.beta1, mf[i])),
            esq = __fmaf_rn(__fmul_rn(gp.one_minus_beta2, ge), ge, __fmul_rn(gp.beta2, vf[i]));
    if constexpr (FAST_APPROX) {
        pf[i] = fmaf(pf[i], gp.wd_factor, -(gp.step_size * ea * ptx_rcp_f32(fmaf(ptx_sqrt_f32(esq), inv_bc2,
                gp.eps))));
    }
    else {
        float denom = __fadd_rn(__fdiv_rn(__fsqrt_rn(esq), gp.bc2_sqrt), gp.eps);
        pf[i] = __fmaf_rn(pf[i], gp.wd_factor, -__fdiv_rn(__fmul_rn(gp.step_size, ea), denom));
    }
    mf[i] = ea;
    vf[i] = esq;
}
ptx_stg128_cs(pb + off, {__float_as_uint(pf[0]), __float_as_uint(pf[1]), __float_as_uint(pf[2]), __float_as_uint(
        pf[3])});
ptx_stg128_cs(mb + off, {__float_as_uint(mf[0]), __float_as_uint(mf[1]), __float_as_uint(mf[2]), __float_as_uint(
        mf[3])});
ptx_stg128_cs(vb + off, {__float_as_uint(vf[0]), __float_as_uint(vf[1]), __float_as_uint(vf[2]), __float_as_uint(
        vf[3])});
}
for (int64_t off = ts + threadIdx.x; off < clen; off += 256) {
float gf = g_f32 ? reinterpret_cast<const float*>(d.g_ptr)[base + off] : __bfloat162float(reinterpret_cast<const
        __nv_bfloat16*>(d.g_ptr)[base + off]), ge = hs ? ((gs == 0.0f) ? 0.0f : (g_f32 ? __fmul_rn(gf, gs) :
        __bfloat162float(__float2bfloat16_rn(__fmul_rn(gf, gs_bf16))))) : gf, ea = __fmaf_rn(gp.one_minus_beta1, ge,
        __fmul_rn(gp.beta1, mb[off])), esq = __fmaf_rn(__fmul_rn(gp.one_minus_beta2, ge), ge, __fmul_rn(gp.beta2,
        vb[off])), denom = __fadd_rn(__fdiv_rn(__fsqrt_rn(esq), gp.bc2_sqrt), gp.eps);
pb[off] = __fmaf_rn(pb[off], gp.wd_factor, -__fdiv_rn(__fmul_rn(gp.step_size, ea), denom));
mb[off] = ea;
vb[off] = esq;
}
continue;
}
const uint64_t ms = splitmix64_dev(smix ^ d.param_hash);
const uint2 key = {static_cast<uint32_t>(ms & 0x3FFFFFFFULL), 0u};
const int64_t ts = al16 ? (clen & ~7LL) : 0;
__nv_bfloat16* pb = reinterpret_cast<__nv_bfloat16*>(d.p_ptr) + base, *mb = reinterpret_cast<__nv_bfloat16*>(d.m_ptr) +
        base, *vb = reinterpret_cast<__nv_bfloat16*>(d.v_ptr) + base;
if (!g_f32) {
    const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(d.g_ptr) + base;
    for (int64_t off = static_cast<int64_t>(threadIdx.x) * 8; off < ts; off += 2048) {
        uint4 pr = ptx_ldg128_cs(pb + off), gr = ptx_ldg128_cs(gb + off), mr = ptx_ldg128_cs(mb + off), vr =
                ptx_ldg128_cs(vb + off);
        const uint64_t li = static_cast<uint64_t>(base + off) >> 2;
        uint4 r0 = philox4x32_10({static_cast<uint32_t>(li), static_cast<uint32_t>(li >> 32), 0u, 0u}, key), r1 =
                philox4x32_10({static_cast<uint32_t>(li + 1ULL), static_cast<uint32_t>((li + 1ULL) >> 32), 0u, 0u},
                key);
        float pf[8], gf[8], mf[8], vf[8];
        unpack_bf16x8(pr, pf);
        unpack_bf16x8(gr, gf);
        unpack_bf16x8(mr, mf);
        unpack_bf16x8(vr, vf);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    float ge = hs ? ((gs == 0.0f) ? 0.0f : __bfloat162float(__float2bfloat16_rn(__fmul_rn(gf[i], gs_bf16)))) : gf[i],
            ea = __fmaf_rn(gp.one_minus_beta1, ge, __fmul_rn(gp.beta1, mf[i])), esq = __fmaf_rn(__fmul_rn(
            gp.one_minus_beta2, ge), ge, __fmul_rn(gp.beta2, vf[i]));
    if constexpr (FAST_APPROX) {
        pf[i] = fmaf(pf[i], gp.wd_factor, -(gp.step_size * ea * ptx_rcp_f32(fmaf(ptx_sqrt_f32(esq), inv_bc2,
                gp.eps))));
    }
    else {
        float denom = __fadd_rn(ptx_div_full_f32(__fsqrt_rn(esq), gp.bc2_sqrt), gp.eps);
        pf[i] = __fmaf_rn(pf[i], gp.wd_factor, -ptx_div_full_f32(__fmul_rn(gp.step_size, ea), denom));
    }
    mf[i] = ea;
    vf[i] = esq;
}
ptx_stg128_cs(pb + off, {sr_f32x2_u32(pf[0], pf[1], r0.x & 0xFFFFu, r0.z & 0xFFFFu), sr_f32x2_u32(pf[2], pf[3], r0.y &
        0xFFFFu, r0.w & 0xFFFFu), sr_f32x2_u32(pf[4], pf[5], r1.x & 0xFFFFu, r1.z & 0xFFFFu), sr_f32x2_u32(pf[6],
        pf[7], r1.y & 0xFFFFu, r1.w & 0xFFFFu)});
ptx_stg128_cs(mb + off, {f32x2_to_bf16x2_u32(mf[0], mf[1]), f32x2_to_bf16x2_u32(mf[2], mf[3]), f32x2_to_bf16x2_u32(
        mf[4], mf[5]), f32x2_to_bf16x2_u32(mf[6], mf[7])});
ptx_stg128_cs(vb + off, {sr_f32x2_u32(vf[0], vf[1], r0.x >> 16, r0.z >> 16), sr_f32x2_u32(vf[2], vf[3], r0.y >> 16,
        r0.w >> 16), sr_f32x2_u32(vf[4], vf[5], r1.x >> 16, r1.z >> 16), sr_f32x2_u32(vf[6], vf[7], r1.y >> 16, r1.w >>
        16)});
}
}
else {
const float* gbf = reinterpret_cast<const float*>(d.g_ptr) + base;
for (int64_t off = static_cast<int64_t>(threadIdx.x) * 8; off < ts; off += 2048) {
uint4 pr = ptx_ldg128_cs(pb + off), g0 = ptx_ldg128_cs(gbf + off), g1 = ptx_ldg128_cs(gbf + off + 4), mr =
        ptx_ldg128_cs(mb + off), vr = ptx_ldg128_cs(vb + off);
const uint64_t li = static_cast<uint64_t>(base + off) >> 2;
uint4 r0 = philox4x32_10({static_cast<uint32_t>(li), static_cast<uint32_t>(li >> 32), 0u, 0u}, key), r1 =
        philox4x32_10({static_cast<uint32_t>(li + 1ULL), static_cast<uint32_t>((li + 1ULL) >> 32), 0u, 0u}, key);
float pf[8], mf[8], vf[8], gf[8] = {__uint_as_float(g0.x), __uint_as_float(g0.y), __uint_as_float(g0.z),
        __uint_as_float(g0.w), __uint_as_float(g1.x), __uint_as_float(g1.y), __uint_as_float(g1.z), __uint_as_float(
        g1.w)};
unpack_bf16x8(pr, pf);
unpack_bf16x8(mr, mf);
unpack_bf16x8(vr, vf);
#pragma unroll
for (int i = 0; i < 8; ++i) {
    float ge = hs ? ((gs == 0.0f) ? 0.0f : __fmul_rn(gf[i], gs)) : gf[i], ea = __fmaf_rn(gp.one_minus_beta1, ge,
            __fmul_rn(gp.beta1, mf[i])), esq = __fmaf_rn(__fmul_rn(gp.one_minus_beta2, ge), ge, __fmul_rn(gp.beta2,
            vf[i]));
    if constexpr (FAST_APPROX) {
        pf[i] = fmaf(pf[i], gp.wd_factor, -(gp.step_size * ea * ptx_rcp_f32(fmaf(ptx_sqrt_f32(esq), inv_bc2,
                gp.eps))));
    }
    else {
        float denom = __fadd_rn(ptx_div_full_f32(__fsqrt_rn(esq), gp.bc2_sqrt), gp.eps);
        pf[i] = __fmaf_rn(pf[i], gp.wd_factor, -ptx_div_full_f32(__fmul_rn(gp.step_size, ea), denom));
    }
    mf[i] = ea;
    vf[i] = esq;
}
ptx_stg128_cs(pb + off, {sr_f32x2_u32(pf[0], pf[1], r0.x & 0xFFFFu, r0.z & 0xFFFFu), sr_f32x2_u32(pf[2], pf[3], r0.y &
        0xFFFFu, r0.w & 0xFFFFu), sr_f32x2_u32(pf[4], pf[5], r1.x & 0xFFFFu, r1.z & 0xFFFFu), sr_f32x2_u32(pf[6],
        pf[7], r1.y & 0xFFFFu, r1.w & 0xFFFFu)});
ptx_stg128_cs(mb + off, {f32x2_to_bf16x2_u32(mf[0], mf[1]), f32x2_to_bf16x2_u32(mf[2], mf[3]), f32x2_to_bf16x2_u32(
        mf[4], mf[5]), f32x2_to_bf16x2_u32(mf[6], mf[7])});
ptx_stg128_cs(vb + off, {sr_f32x2_u32(vf[0], vf[1], r0.x >> 16, r0.z >> 16), sr_f32x2_u32(vf[2], vf[3], r0.y >> 16,
        r0.w >> 16), sr_f32x2_u32(vf[4], vf[5], r1.x >> 16, r1.z >> 16), sr_f32x2_u32(vf[6], vf[7], r1.y >> 16, r1.w >>
        16)});
}
}
for (int64_t off = ts + threadIdx.x; off < clen; off += 256) {
float pf = __bfloat162float(pb[off]), gf = g_f32 ? reinterpret_cast<const float*>(d.g_ptr)[base + off] :
        __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(d.g_ptr)[base + off]), mf = __bfloat162float(mb[off]),
        vf = __bfloat162float(vb[off]), ge = hs ? ((gs == 0.0f) ? 0.0f : (g_f32 ? __fmul_rn(gf, gs) :
        __bfloat162float(__float2bfloat16_rn(__fmul_rn(gf, gs_bf16))))) : gf, ea = __fmaf_rn(gp.one_minus_beta1, ge,
        __fmul_rn(gp.beta1, mf)), esq = __fmaf_rn(__fmul_rn(gp.one_minus_beta2, ge), ge, __fmul_rn(gp.beta2, vf)),
        denom = __fadd_rn(ptx_div_full_f32(__fsqrt_rn(esq), gp.bc2_sqrt), gp.eps), pn = __fmaf_rn(pf, gp.wd_factor,
        -ptx_div_full_f32(__fmul_rn(gp.step_size, ea), denom));
const uint64_t ei = static_cast<uint64_t>(base + off);
uint4 r = philox4x32_10({static_cast<uint32_t>(ei >> 2), static_cast<uint32_t>(ei >> 34), 0u, 0u}, key);
uint32_t rw = ((ei & 3ULL) == 0ULL) ? r.x : (((ei & 3ULL) == 1ULL) ? r.z : (((ei & 3ULL) == 2ULL) ? r.y : r.w));
reinterpret_cast<uint16_t*>(pb)[off] = sr_f32_to_bf16_u16(pn, rw & 0xFFFFu);
mb[off] = __float2bfloat16_rn(ea);
reinterpret_cast<uint16_t*>(vb)[off] = sr_f32_to_bf16_u16(esq, rw >> 16);
}
}
}
}
struct alignas(16) GradDesc {
    uint64_t g_ptr;
    int64_t numel, chunk_start, chunk_end;
    uint32_t dtype, aligned16;
    uint64_t _pad0;
};
__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
#pragma unroll
for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
return v;
}
__global__ __launch_bounds__(256, 4) void sm90_persistent_grad_norm_sq_kernel(const GradDesc* __restrict__ ds, int64_t
        ng, int64_t tc, double* __restrict__ psq) {
__shared__ double sw[8];
double acc = 0.0;
const int64_t gsz = static_cast<int64_t>(gridDim.x), c0 = (tc * static_cast<int64_t>(blockIdx.x)) / gsz, c1 = (tc * (
        static_cast<int64_t>(blockIdx.x) + 1)) / gsz;
if (c0 < c1) {
    int64_t lo = 0, hi = ng - 1;
    while (lo < hi) {
        int64_t m = lo + ((hi - lo) >> 1);
        if (c0 < ds[m].chunk_end) hi = m;
        else lo = m + 1;
    }
    for (int64_t cur = lo, cid = c0; cid < c1; ++cid) {
        while (cur + 1 < ng && cid >= ds[cur].chunk_end) ++cur;
        const GradDesc d = ds[cur];
        const int64_t base = (cid - d.chunk_start) * 65536LL, clen = (d.numel - base) < 65536LL ? (d.numel - base) :
                65536LL;
        int64_t ts = 0;
        if (d.aligned16 && d.dtype == 1u) {
            ts = clen & ~7LL;
            const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(d.g_ptr) + base;
            for (int64_t off = static_cast<int64_t>(threadIdx.x) * 8; off < ts; off += 2048) {
                float gf[8];
                load_bf16x8_cs(gb + off, gf);
#pragma unroll
for (int i = 0; i < 8; ++i) acc += static_cast<double>(gf[i]) * static_cast<double>(gf[i]);
}
}
else if (d.aligned16 && d.dtype == 0u) {
ts = clen & ~3LL;
const float* gb = reinterpret_cast<const float*>(d.g_ptr) + base;
for (int64_t off = static_cast<int64_t>(threadIdx.x) * 4; off < ts; off += 1024) {
uint4 r = ptx_ldg128_cs(gb + off);
double a = __uint_as_float(r.x), b = __uint_as_float(r.y), c = __uint_as_float(r.z), e = __uint_as_float(r.w);
acc += a*a + b*b + c*c + e*e;
}
}
for (int64_t off = ts + threadIdx.x; off < clen; off += 256) {
double v = (d.dtype == 0u) ? reinterpret_cast<const float*>(d.g_ptr)[base + off] : ((d.dtype == 1u) ?
        __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(d.g_ptr)[base + off]) : __half2float(
        reinterpret_cast<const __half*>(d.g_ptr)[base + off]));
acc += v * v;
}
}
}
acc = warp_reduce_sum_f64(acc);
if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = acc;
__syncthreads();
if ((threadIdx.x >> 5) == 0) {
double v = warp_reduce_sum_f64((threadIdx.x < 8) ? sw[threadIdx.x] : 0.0);
if (threadIdx.x == 0) psq[blockIdx.x] = v;
}
}
__global__ __launch_bounds__(256, 1) void sm90_grad_norm_final_reduce_kernel(const double* __restrict__ psq, int64_t
        nb, float* __restrict__ out) {
    __shared__ double sw[8];
    double acc = 0.0;
    for (int64_t i = threadIdx.x; i < nb; i += 256) acc += psq[i];
    acc = warp_reduce_sum_f64(acc);
    if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = acc;
    __syncthreads();
    if ((threadIdx.x >> 5) == 0) {
        double v = warp_reduce_sum_f64((threadIdx.x < 8) ? sw[threadIdx.x] : 0.0);
        if (threadIdx.x == 0) out[0] = static_cast<float>(sqrt(v));
    }
}
template <typename T, bool HAS_RES> __global__ __launch_bounds__(512, 2) void fused_add_rmsnorm_fwd_ptx_kernel(const T*
        __restrict__ X, const T* __restrict__ Res, const T* __restrict__ W, T* __restrict__ Y, T* __restrict__ Ro,
        float* __restrict__ Rs, int64_t M, int64_t D, float eps) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    __shared__ float sw[2][32];
    const int tid = threadIdx.x, nv = static_cast<int>(D / VEC), nw = static_cast<int>(blockDim.x >> 5);
    const float inv_d = 1.0f / static_cast<float>(D);
    float w0[VEC];
    if (tid < nv) PtxVecTraits<T>::load128(W + tid * VEC, w0);
    for (int64_t row = blockIdx.x, it = 0; row < M; row += gridDim.x, ++it) {
const T* rx = X + row * D, *rr = HAS_RES ? (Res + row * D) : nullptr;
T* ry = Y + row * D, *rro = HAS_RES ? (Ro + row * D) : nullptr;
float s0[VEC], r0[VEC], ssq = 0.0f;
if (tid < nv) {
    PtxVecTraits<T>::load128(rx + tid * VEC, s0);
    if constexpr (HAS_RES) PtxVecTraits<T>::load128(rr + tid * VEC, r0);
#pragma unroll
for (int i = 0; i < VEC; ++i) {
    float v = HAS_RES ? PtxVecTraits<T>::round_t(s0[i] + r0[i]) : s0[i];
    s0[i] = v;
    ssq = fmaf(v, v, ssq);
}
if constexpr (HAS_RES) PtxVecTraits<T>::store128(rro + tid * VEC, s0);
}
float rstd = ptx_rsqrt_f32(block_reduce_sum_f32_db(ssq, sw[it & 1], nw) * inv_d + eps);
if (tid == 0) Rs[row] = rstd;
if (tid < nv) {
#pragma unroll
for (int i = 0; i < VEC; ++i) r0[i] = PtxVecTraits<T>::round_t(s0[i] * rstd) * w0[i];
PtxVecTraits<T>::store128(ry + tid * VEC, r0);
}
}
}
template <typename T, bool HAS_DRES, bool NEED_DW> __global__ __launch_bounds__(512, 2) void
        fused_add_rmsnorm_bwd_ptx_kernel(const T* __restrict__ dY, const T* __restrict__ dRes, const T* __restrict__
        Ro, const T* __restrict__ W, const float* __restrict__ Rs, T* __restrict__ dXR, float* __restrict__ dWp,
        int64_t M, int64_t D) {
constexpr int VEC = PtxVecTraits<T>::VEC;
__shared__ float sw[2][32];
const int tid = threadIdx.x, nv = static_cast<int>(D / VEC), nw = static_cast<int>(blockDim.x >> 5);
const float inv_d = 1.0f / static_cast<float>(D);
float w0[VEC], dw0[VEC] = {};
if (tid < nv) PtxVecTraits<T>::load128(W + tid * VEC, w0);
for (int64_t row = blockIdx.x, it = 0; row < M; row += gridDim.x, ++it) {
const T* rdy = dY + row * D, *rro = Ro + row * D, *rdr = HAS_DRES ? (dRes + row * D) : nullptr;
T* rdx = dXR + row * D;
const float rstd = Rs[row];
float y0[VEC], x0[VEC], dr0[VEC] = {}, ds = 0.0f;
if (tid < nv) {
    PtxVecTraits<T>::load128(rdy + tid * VEC, y0);
    PtxVecTraits<T>::load128(rro + tid * VEC, x0);
    if constexpr (HAS_DRES) PtxVecTraits<T>::load128(rdr + tid * VEC, dr0);
#pragma unroll
for (int i = 0; i < VEC; ++i) {
    x0[i] *= rstd;
    float yw = y0[i] * w0[i];
    ds = fmaf(yw, x0[i], ds);
    if constexpr (NEED_DW) dw0[i] = fmaf(y0[i], x0[i], dw0[i]);
    y0[i] = yw;
}
}
float kd = block_reduce_sum_f32_db(ds, sw[it & 1], nw) * inv_d;
if (tid < nv) {
#pragma unroll
for (int i = 0; i < VEC; ++i) {
    float g = rstd * fmaf(-x0[i], kd, y0[i]);
    y0[i] = HAS_DRES ? (dr0[i] + g) : g;
}
PtxVecTraits<T>::store128(rdx + tid * VEC, y0);
}
}
if constexpr (NEED_DW) {
float* bp = dWp + static_cast<int64_t>(blockIdx.x) * D;
if (tid < nv) {
PtxVecTraits<float>::store128(bp + tid * VEC, dw0);
if constexpr (VEC == 8) PtxVecTraits<float>::store128(bp + tid * VEC + 4, dw0 + 4);
}
}
}
template <typename T> std::vector<torch::Tensor> launch_add_rmsnorm_fwd(torch::Tensor x, c10::optional<torch::Tensor>
        res, torch::Tensor w, float eps) {
const int64_t M = x.size(0), D = x.size(1);
const int nv = static_cast<int>(D / PtxVecTraits<T>::VEC);
TORCH_CHECK(D > 0 && (D % PtxVecTraits<T>::VEC) == 0 && nv <= 512, "D out of range");
const bool hres = res.has_value() && res->defined();
auto y = torch::empty_like(x), ro = hres ? torch::empty_like(x) : x, rs = torch::empty({M}, x.options().dtype(
        torch::kFloat32));
if (M == 0) return {y, ro, rs};
const int bt = ((nv + 31) / 32) * 32;
const int64_t grid = std::min<int64_t>(M, device_nsms_cuda(x.device().index()) * 16);
cudaStream_t st = at::cuda::getCurrentCUDAStream(x.device().index());
if (hres) fused_add_rmsnorm_fwd_ptx_kernel<T, true><<<grid, bt, 0, st>>>(typed_cptr<T>(x), typed_cptr<T>(*res),
        typed_cptr<T>(w), typed_ptr<T>(y), typed_ptr<T>(ro), rs.data_ptr<float>(), M, D, eps);
else fused_add_rmsnorm_fwd_ptx_kernel<T, false><<<grid, bt, 0, st>>>(typed_cptr<T>(x), nullptr, typed_cptr<T>(w),
        typed_ptr<T>(y), nullptr, rs.data_ptr<float>(), M, D, eps);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {y, ro, rs};
}
template <typename T> std::vector<torch::Tensor> launch_add_rmsnorm_bwd(torch::Tensor dy, c10::optional<torch::Tensor>
        dres, torch::Tensor ro, torch::Tensor w, torch::Tensor rs, bool ndw) {
const int64_t M = ro.size(0), D = ro.size(1);
const int nv = static_cast<int>(D / PtxVecTraits<T>::VEC);
TORCH_CHECK(D > 0 && (D % PtxVecTraits<T>::VEC) == 0 && nv <= 512, "D out of range");
auto dxr = torch::empty_like(ro);
torch::Tensor dw = ndw ? torch::empty({D}, w.options()) : torch::Tensor();
if (M == 0) {
    if (dw.defined()) dw.zero_();
    return {dxr, dw};
}
const bool hdr = dres.has_value() && dres->defined();
const int bt = ((nv + 31) / 32) * 32;
const int64_t grid = std::min<int64_t>(M, device_nsms_cuda(ro.device().index()) * 2);
cudaStream_t st = at::cuda::getCurrentCUDAStream(ro.device().index());
float* dwp = ndw ? get_norm_bwd_workspace(ro.device(), st, grid * D) : nullptr;
auto go = [&](auto hd, auto nw) {
    fused_add_rmsnorm_bwd_ptx_kernel<T, decltype(hd)::value, decltype(nw)::value><<<grid, bt, 0, st>>>(typed_cptr<T>(
            dy), hdr ? typed_cptr<T>(*dres) : nullptr, typed_cptr<T>(ro), typed_cptr<T>(w), rs.data_ptr<float>(),
            typed_ptr<T>(dxr), dwp, M, D);
};
if (hdr) {
    if (ndw) go(std::true_type{}, std::true_type{});
    else go(std::true_type{}, std::false_type{});
}
else {
    if (ndw) go(std::false_type{}, std::true_type{});
    else go(std::false_type{}, std::false_type{});
}
if (ndw) col_reduce_f32_to_t_ptx_kernel<T><<<(D + 127) / 128, 256, 0, st>>>(dwp, typed_ptr<T>(dw), grid, D);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {dxr, dw};
}
} // namespace
#define DISPATCH_PTX(DT, CALL) if ((DT) == torch::kBFloat16) { using s_t = __nv_bfloat16; return CALL; } if ((DT) == torch::kFloat16) { using s_t = __half; return CALL; } if ((DT) == torch::kFloat32) { using s_t = float; return CALL; } TORCH_CHECK(false, "Unsupported dtype")
void rowwise_softcap_ce_inplace_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor lo, torch::Tensor co,
        int64_t ign, double sc, bool hsc, double ls, bool hls, bool wg, c10::optional<torch::Tensor> dso) {
    const at::cuda::CUDAGuard g(logits.device());
    DISPATCH_PTX(logits.scalar_type(), (launch_rowwise_ce_typed<s_t>(logits, labels, lo, co, ign, float(sc), hsc,
            float(ls), hls, wg, dso)));
}
torch::Tensor packed_swiglu_fwd_cuda(torch::Tensor gu) {
    const at::cuda::CUDAGuard g(gu.device());
    DISPATCH_PTX(gu.scalar_type(), (launch_packed_swiglu_fwd_typed<s_t>(gu)));
}
std::vector<torch::Tensor> packed_swiglu_bwd_recompute_cuda(torch::Tensor dh, torch::Tensor gu, bool nh) {
    const at::cuda::CUDAGuard g(gu.device());
    DISPATCH_PTX(gu.scalar_type(), (launch_packed_swiglu_bwd_recompute_typed<s_t>(dh, gu, nh)));
}
std::vector<torch::Tensor> qkv_qknorm_rope_bshd_fwd_cuda(torch::Tensor qkv, c10::optional<torch::Tensor> qw,
        c10::optional<torch::Tensor> kw, torch::Tensor cos, torch::Tensor sin, int64_t hq, int64_t hkv, int64_t hd,
        double eps, double wo, bool mf) {
    const at::cuda::CUDAGuard g(qkv.device());
    DISPATCH_PTX(qkv.scalar_type(), (launch_qkv_fwd_typed<s_t>(qkv, qw, kw, cos, sin, hq, hkv, hd, float(eps), float(
            wo), mf)));
}
std::vector<torch::Tensor> qkv_qknorm_rope_bshd_bwd_cuda(torch::Tensor dq, torch::Tensor dk, torch::Tensor dv,
        torch::Tensor qkv, c10::optional<torch::Tensor> qw, c10::optional<torch::Tensor> kw, torch::Tensor rq,
        torch::Tensor rk, torch::Tensor cos, torch::Tensor sin, int64_t hq, int64_t hkv, int64_t hd, double wo, bool
        ndwq, bool ndwk) {
    const at::cuda::CUDAGuard g(qkv.device());
    DISPATCH_PTX(qkv.scalar_type(), (launch_qkv_bwd_typed<s_t>(dq, dk, dv, qkv, qw, kw, rq, rk, cos, sin, hq, hkv, hd,
            float(wo), ndwq, ndwk)));
}
void compact_active_labels_cuda(torch::Tensor labels, torch::Tensor active_out, torch::Tensor pinned_total_cpu, int64_t
        ign, int64_t V) {
    const at::cuda::CUDAGuard g(labels.device());
    const int64_t N = labels.numel();
TORCH_CHECK(labels.scalar_type() == torch::kInt64 && labels.is_contiguous() && active_out.scalar_type() ==
        torch::kInt64 && active_out.is_contiguous() && active_out.numel() >= N && !pinned_total_cpu.is_cuda() &&
        pinned_total_cpu.scalar_type() == torch::kInt64 && pinned_total_cpu.numel() >= 1);
if (N == 0) {
    pinned_total_cpu.data_ptr<int64_t>()[0] = 0;
    return;
}
const int32_t nb = static_cast<int32_t>(std::min<int64_t>(256, (N + 255) / 256));
const int64_t cs = (N + nb - 1) / nb;
auto bc = torch::empty({nb}, labels.options().dtype(torch::kInt32)), tot = torch::empty({1}, labels.options().dtype(
        torch::kInt64));
cudaStream_t st = at::cuda::getCurrentCUDAStream(labels.device().index());
count_active_labels_ptx_kernel<<<nb, 256, 0, st>>>(labels.data_ptr<int64_t>(), bc.data_ptr<int32_t>(), N, ign, V, cs);
scatter_active_labels_ptx_kernel<<<nb, 256, 0, st>>>(labels.data_ptr<int64_t>(), bc.data_ptr<int32_t>(),
        active_out.data_ptr<int64_t>(), tot.data_ptr<int64_t>(), N, ign, V, cs, nb);
C10_CUDA_KERNEL_LAUNCH_CHECK();
TORCH_CHECK(cudaMemcpyAsync(pinned_total_cpu.data_ptr<int64_t>(), tot.data_ptr<int64_t>(), sizeof(int64_t),
        cudaMemcpyDeviceToHost, st) == cudaSuccess);
}
void tp_vocab_ce_stats_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor okey, torch::Tensor lmax,
        torch::Tensor lsum, torch::Tensor ltgt, int64_t vs, int64_t vt, int64_t ign, double sc, bool hsc, double ls,
        bool hls) {
    const at::cuda::CUDAGuard g(logits.device());
    DISPATCH_PTX(logits.scalar_type(), (launch_tp_vocab_ce_stats_typed<s_t>(logits, labels, okey, lmax, lsum, ltgt, vs,
            vt, ign, float(sc), hsc, float(ls), hls)));
}
void tp_vocab_ce_combine_stats_cuda(torch::Tensor okey, torch::Tensor labels, torch::Tensor lmax, torch::Tensor lsum,
        torch::Tensor ltgt, torch::Tensor sbuf, torch::Tensor gmax, torch::Tensor corr, int64_t vt, int64_t ign) {
    const at::cuda::CUDAGuard g(okey.device());
    const int64_t nr = okey.numel();
    if (nr == 0) return;
    tp_vocab_ce_combine_stats_ptx_kernel<<<(nr + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream(okey.device(
            ).index())>>>(okey.data_ptr<int64_t>(), labels.data_ptr<int64_t>(), lmax.data_ptr<float>(),
            lsum.data_ptr<float>(), ltgt.data_ptr<float>(), sbuf.data_ptr<float>(), gmax.data_ptr<float>(),
            corr.data_ptr<float>(), nr, vt, ign);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void tp_vocab_ce_grad_inplace_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor lse2, int64_t vs, int64_t
        vt, int64_t ign, double sc, bool hsc, double ls, bool hls, c10::optional<torch::Tensor> dso) {
    const at::cuda::CUDAGuard g(logits.device());
    DISPATCH_PTX(logits.scalar_type(), (launch_tp_vocab_ce_grad_typed<s_t>(logits, labels, lse2, vs, vt, ign, float(
            sc), hsc, float(ls), hls, dso)));
}
void scale_if_not_one_inplace_cuda(torch::Tensor x, torch::Tensor sc) {
    const at::cuda::CUDAGuard g(x.device());
    DISPATCH_PTX(x.scalar_type(), (launch_scale_if_not_one_typed<s_t>(x, sc)));
}
void sm90_persistent_adamw_bf16_sr_launch_cuda(torch::Tensor db, int64_t np, int64_t tc, std::vector<float> gh, int64_t
        ng, uint64_t smix, c10::optional<torch::Tensor> gso, c10::optional<torch::Tensor> sko, int64_t nsms) {
    if (np <= 0 || tc <= 0) return;
    TORCH_CHECK(ng >= 1 && ng <= 8 && static_cast<int64_t>(gh.size()) >= ng * 8);
    const at::cuda::CUDAGuard g(db.device());
    BF16SRGroupTable gt{
    };
    for (int64_t i = 0; i < ng; ++i) gt.groups[i] = {gh[i*8], gh[i*8+1], gh[i*8+2], gh[i*8+3], gh[i*8+4], gh[i*8+5],
            gh[i*8+6], gh[i*8+7]};
    const int64_t dev_sms = (nsms > 0 ? nsms : device_nsms_cuda(db.device().index()));
    const bool fast_ok = (np > 16 || tc > 16);
    const int blk = static_cast<int>(std::min<int64_t>(tc, dev_sms * 4));
    if (blk <= 0) return;
    cudaStream_t st = at::cuda::getCurrentCUDAStream(db.device().index());
if (fast_ok) {
    uint32_t* widx = get_adamw_work_counter(db.device(), st);
    cudaMemsetAsync(widx, 0, sizeof(uint32_t), st);
    sm90_persistent_adamw_bf16_sr_kernel<true><<<blk, 256, 0, st>>>(reinterpret_cast<const BF16SRParamDesc*>(
            db.data_ptr<uint8_t>()), np, tc, gt, smix, (gso.has_value() && gso->defined()) ? gso->data_ptr<float>() :
            nullptr, (sko.has_value() && sko->defined()) ? sko->data_ptr<bool>() : nullptr, widx);
}
else {
    sm90_persistent_adamw_bf16_sr_kernel<false><<<blk, 256, 0, st>>>(reinterpret_cast<const BF16SRParamDesc*>(
            db.data_ptr<uint8_t>()), np, tc, gt, smix, (gso.has_value() && gso->defined()) ? gso->data_ptr<float>() :
            nullptr, (sko.has_value() && sko->defined()) ? sko->data_ptr<bool>() : nullptr, nullptr);
}
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
torch::Tensor sm90_persistent_grad_norm_launch_cuda(torch::Tensor db, int64_t ng, int64_t tc, int64_t nsms) {
const at::cuda::CUDAGuard g(db.device());
auto out = torch::zeros({}, db.options().dtype(torch::kFloat32));
if (ng <= 0 || tc <= 0) return out;
const int blk = static_cast<int>(std::min<int64_t>(tc, (nsms > 0 ? nsms : device_nsms_cuda(db.device().index())) * 4));
cudaStream_t st = at::cuda::getCurrentCUDAStream(db.device().index());
auto psq = torch::empty({blk}, db.options().dtype(torch::kFloat64));
sm90_persistent_grad_norm_sq_kernel<<<blk, 256, 0, st>>>(reinterpret_cast<const GradDesc*>(db.data_ptr<uint8_t>()), ng,
        tc, psq.data_ptr<double>());
sm90_grad_norm_final_reduce_kernel<<<1, 256, 0, st>>>(psq.data_ptr<double>(), blk, out.data_ptr<float>());
C10_CUDA_KERNEL_LAUNCH_CHECK();
return out;
}
std::vector<torch::Tensor> fused_add_rmsnorm_fwd_cuda(torch::Tensor x, c10::optional<torch::Tensor> res, torch::Tensor
        w, double eps) {
    const at::cuda::CUDAGuard g(x.device());
    DISPATCH_PTX(x.scalar_type(), (launch_add_rmsnorm_fwd<s_t>(x, res, w, float(eps))));
}
std::vector<torch::Tensor> fused_add_rmsnorm_bwd_cuda(torch::Tensor dy, c10::optional<torch::Tensor> dres,
        torch::Tensor ro, torch::Tensor w, torch::Tensor rs, bool ndw) {
    const at::cuda::CUDAGuard g(ro.device());
    DISPATCH_PTX(ro.scalar_type(), (launch_add_rmsnorm_bwd<s_t>(dy, dres, ro, w, rs, ndw)));
}
"""


_EXT_FNS = (
    "rowwise_softcap_ce_inplace_cuda packed_swiglu_fwd_cuda packed_swiglu_bwd_recompute_cuda "
    "qkv_qknorm_rope_bshd_fwd_cuda qkv_qknorm_rope_bshd_bwd_cuda compact_active_labels_cuda "
    "tp_vocab_ce_stats_cuda tp_vocab_ce_combine_stats_cuda tp_vocab_ce_grad_inplace_cuda "
    "scale_if_not_one_inplace_cuda sm90_persistent_adamw_bf16_sr_launch_cuda "
    "sm90_persistent_grad_norm_launch_cuda fused_add_rmsnorm_fwd_cuda fused_add_rmsnorm_bwd_cuda"
).split()


def get_core_ptx_ext(force_reload: bool = False) -> Any:
    """Compile once (multi-rank OS-flock safe) and return the Hopper sm_90a PTX core extension."""
    global _ext_module
    if _ext_module is not None and not force_reload:
        return _ext_module
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return None
    with _ext_lock:
        if _ext_module is not None and not force_reload:
            return _ext_module
        sig = hashlib.sha256((_CORE_CPP_SRC + _CORE_CUDA_SRC).encode("utf-8")).hexdigest()[:12]
        ext_name = f"halo_core_sm90_ptx_ext_{sig}"
        build_root = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(tempfile.gettempdir(), "halo_ptx_ext")
        build_dir = os.path.join(build_root, ext_name)
        os.makedirs(build_dir, exist_ok=True)
        with open(os.path.join(build_root, f"{ext_name}.lock"), "w", encoding="utf-8") as lock_f:
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX)
            try:
                if _ext_module is None or force_reload:
                    _ext_module = load_inline(
                        name=ext_name,
                        cpp_sources=_CORE_CPP_SRC,
                        cuda_sources=_CORE_CUDA_SRC,
                        functions=_EXT_FNS,
                        build_directory=build_dir,
                        extra_cflags=["-O3"],
                        extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-O3", "--threads=8"],
                        with_cuda=True,
                        verbose=False,
                    )
            finally:
                fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
        return _ext_module


def warm_core_ptx_ext() -> Any:
    """Pre-compile/load the Hopper PTX core extension (no-op off Hopper)."""
    return get_core_ptx_ext()


class _PTXFusedPackedSwiGLUMLPFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        w_gu,
        w_down,
        residual=None,
        replay_slot=None,
        is_recompute: bool = False,
        cache_ok: bool = False,
    ):
        orig = x.shape
        x2 = (x if x.is_contiguous() else x.contiguous()).view(-1, orig[-1])
        wgu = w_gu if w_gu.dtype == x2.dtype else w_gu.to(x2.dtype)
        wd = w_down if w_down.dtype == x2.dtype else w_down.to(x2.dtype)
        if is_recompute and replay_slot is not None and "out" in replay_slot:
            gu = replay_slot.pop("gu")
            out = replay_slot.pop("out")
        else:
            gu = torch.mm(x2, wgu.t())
            h = get_core_ptx_ext().packed_swiglu_fwd_cuda(gu)
            if residual is not None:
                r2 = _as_contig_dtype(residual, x2.dtype).view(-1, orig[-1])
                out = torch.addmm(r2, h, wd.t())
            else:
                out = torch.mm(h, wd.t())
            if replay_slot is not None and not is_recompute and cache_ok and x2.shape[0] > 0:
                replay_slot["gu"] = gu.detach()
                replay_slot["out"] = out.detach()
        ctx.save_for_backward(x2, gu, wgu, wd)
        ctx.meta = (orig, w_gu.dtype, w_down.dtype, residual.dtype if residual is not None else None)
        return out.view(orig)

    @staticmethod
    def backward(ctx, dy):
        x2, gu, wgu, wd = ctx.saved_tensors
        orig, dt_gu, dt_d, dt_r = ctx.meta
        dy2 = _as_contig_dtype(dy, x2.dtype).view(-1, orig[-1])
        dh = torch.mm(dy2, wd)
        need_h = bool(ctx.needs_input_grad[2])
        dgu, h = get_core_ptx_ext().packed_swiglu_bwd_recompute_cuda(dh, gu, need_h)
        if need_h and h is not None:
            dw_d = torch.mm(dy2.t(), h)
            if dw_d.dtype != dt_d:
                dw_d = dw_d.to(dt_d)
        else:
            dw_d = None
        del h, dh
        dx = torch.mm(dgu, wgu).view(orig) if ctx.needs_input_grad[0] else None
        if ctx.needs_input_grad[1]:
            dw_gu = torch.mm(dgu.t(), x2)
            if dw_gu.dtype != dt_gu:
                dw_gu = dw_gu.to(dt_gu)
        else:
            dw_gu = None
        del dgu
        d_res = (dy if dy.dtype == dt_r else dy.to(dt_r)) if (dt_r is not None and ctx.needs_input_grad[3]) else None
        return dx, dw_gu, dw_d, d_res, None, None, None


def ptx_fused_packed_swiglu_mlp(
    x: torch.Tensor,
    w_gu: torch.Tensor,
    w_down: torch.Tensor,
    *,
    residual: torch.Tensor | None = None,
    replay_slot: dict | None = None,
    is_recompute: bool = False,
    cache_ok: bool = False,
) -> torch.Tensor:
    """Fused gate_up GEMM + packed PTX SwiGLU + down GEMM (+ optional addmm residual; supports RecomputeScope)."""
    return _PTXFusedPackedSwiGLUMLPFn.apply(x, w_gu, w_down, residual, replay_slot, is_recompute, cache_ok)


def _norm_cs_3d(cos: torch.Tensor, sin: torch.Tensor, bsz: int, seq_len: int):
    c, s = cos, sin
    if c.ndim == 2:
        c, s = c.unsqueeze(0), s.unsqueeze(0)
    elif c.ndim == 4:
        c, s = (c.squeeze(1), s.squeeze(1)) if c.shape[1] == 1 else (c.squeeze(2), s.squeeze(2))
    if c.shape[0] not in (1, bsz) or c.shape[1] != seq_len:
        raise ValueError(f"cos/sin shape {tuple(c.shape)} incompatible with B={bsz}, S={seq_len}")
    return c.contiguous(), s.contiguous()


class _PTXQKVQKNormRoPEBSHDFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, qw, kw, cos, sin, cfg: tuple):
        hq, hkv, hd, eps, w_off, mul_fp32 = cfg
        qc = qkv if qkv.is_contiguous() else qkv.contiguous()
        c3, s3 = _norm_cs_3d(cos, sin, qkv.shape[0], qkv.shape[1])
        c3, s3 = _as_contig_dtype(c3, qc.dtype), _as_contig_dtype(s3, qc.dtype)
        qwc = _as_contig_dtype(qw, qc.dtype) if qw is not None else None
        kwc = _as_contig_dtype(kw, qc.dtype) if kw is not None else None
        qo, ko, vo, rq, rk = get_core_ptx_ext().qkv_qknorm_rope_bshd_fwd_cuda(
            qc, qwc, kwc, c3, s3, hq, hkv, hd, eps, w_off, mul_fp32
        )
        ctx.save_for_backward(qc, qwc, kwc, rq, rk, c3, s3)
        qdt, kdt = getattr(qw, "dtype", None), getattr(kw, "dtype", None)
        ctx.meta = (qw is not None, kw is not None, qdt, kdt, hq, hkv, hd, w_off)
        return qo, ko, vo

    @staticmethod
    def backward(ctx, dqo, dko, dvo):
        qc, qws, kws, rq, rk, c3, s3 = ctx.saved_tensors
        hqw, hkw, qdt, kdt, hq, hkv, hd, w_off = ctx.meta
        ndq, ndk, dt = bool(hqw and ctx.needs_input_grad[1]), bool(hkw and ctx.needs_input_grad[2]), qc.dtype
        dq, dk, dv = _as_contig_dtype(dqo, dt), _as_contig_dtype(dko, dt), _as_contig_dtype(dvo, dt)
        dqkv, dwqo, dwko = get_core_ptx_ext().qkv_qknorm_rope_bshd_bwd_cuda(
            dq, dk, dv, qc, qws if hqw else None, kws if hkw else None, rq, rk, c3, s3, hq, hkv, hd, w_off, ndq, ndk
        )
        dwq = (
            (dwqo if dwqo.dtype == qdt else dwqo.to(qdt)) if (ndq and dwqo is not None and dwqo.numel() > 0) else None
        )
        dwk = (
            (dwko if dwko.dtype == kdt else dwko.to(kdt)) if (ndk and dwko is not None and dwko.numel() > 0) else None
        )
        return dqkv, dwq, dwk, None, None, None


def ptx_qkv_qknorm_rope_bshd(
    qkv,
    qw,
    kw,
    cos,
    sin,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float = 1e-6,
    *,
    weight_offset: float = 0.0,
    mul_in_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch QKV split + QK-RMSNorm + RoPE returning contiguous BSHD ``(q, k, v)``."""
    cfg = (int(num_q_heads), int(num_kv_heads), int(head_dim), float(eps), float(weight_offset), bool(mul_in_fp32))
    return _PTXQKVQKNormRoPEBSHDFn.apply(qkv, qw, kw, cos, sin, cfg)


def launch_async_active_labels(
    *,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    vocab_size: int,
    ignore_index: int = LABEL_IGNORE_INDEX,
    logits_to_keep: int | torch.Tensor = 0,
):
    """Overlap 0-atomic active-label compaction on a side stream behind backbone layers (0 main-stream sync)."""
    ext = get_core_ptx_ext() if logits_to_keep == 0 else None
    raw = shift_labels if shift_labels is not None else (labels[..., 1:] if labels is not None else None)
    raw_l = _unwrap_local_tensor(raw)
    if ext is None or raw_l is None or not raw_l.is_cuda or raw_l.numel() == 0:
        return None
    dev_idx = int(raw_l.device.index or 0)
    state = _label_stream_state.get(dev_idx)
    if state is None:
        state = (
            torch.cuda.Stream(device=raw_l.device),
            torch.cuda.Event(),
            torch.cuda.Event(),
            torch.zeros((1,), dtype=torch.int64, pin_memory=True),
        )
        _label_stream_state[dev_idx] = state
    side_stream, ready_evt, done_evt, pinned_total = state
    y_flat = raw_l.reshape(-1).to(dtype=torch.int64).contiguous()
    n_total = int(y_flat.numel())
    active_buf = torch.empty((n_total,), device=y_flat.device, dtype=torch.int64)
    ready_evt.record(torch.cuda.current_stream(raw_l.device))
    y_flat.record_stream(side_stream)
    active_buf.record_stream(side_stream)
    with torch.cuda.stream(side_stream):
        side_stream.wait_event(ready_evt)
        ext.compact_active_labels_cuda(y_flat, active_buf, pinned_total, int(ignore_index), int(vocab_size))
        done_evt.record(side_stream)
    return (active_buf, pinned_total, done_evt, y_flat, n_total)


def finish_async_active_labels(handle):
    """Collect side-stream active-label indices with zero main-stream synchronization."""
    if handle is None:
        return None
    active_buf, pinned_total, done_evt, _y_flat, n_total = handle
    done_evt.synchronize()
    main_stream = torch.cuda.current_stream(active_buf.device)
    main_stream.wait_event(done_evt)
    active_buf.record_stream(main_stream)
    n_active = int(pinned_total[0].item())
    return active_buf[:n_active], n_active, n_total


def _resolve_chunk_budget(device: torch.device) -> tuple[int, int]:
    mib, gib = 1024 * 1024, 1024**3
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        total = _total_mem_cache.get(idx)
        if total is None:
            total = _total_mem_cache[idx] = int(torch.cuda.get_device_properties(idx).total_memory)
        if total >= 70 * gib:
            avail = max(0, total - torch.cuda.memory_allocated(idx) - 3 * gib)
            return (
                (1536 * mib, 256) if avail >= 6 * gib else ((1024 * mib, 256) if avail >= 4 * gib else (38 * mib, 32))
            )
        if total >= 40 * gib:
            return 1024 * mib, 256
    return 128 * mib, 256


class _PTXChunkedSoftcapCEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, cfg: tuple, active_idx, n_active_hint: int, tp_hooks, ext_denom):
        softcap, unpadded_vocab, logit_scale, ignore_idx, reduction, chunk_rows = cfg
        orig, hdim, full_v = hidden.shape, hidden.shape[-1], weight.shape[0]
        h_flat, y_flat = hidden.reshape(-1, hdim), labels.reshape(-1).to(dtype=torch.long)
        n_total = h_flat.shape[0]
        v_eff = int(unpadded_vocab) if (unpadded_vocab is not None and 0 < int(unpadded_vocab) < full_v) else full_v
        w_eff = weight[:v_eff] if v_eff < full_v else weight
        gdt = h_flat.dtype if (h_flat.is_cuda and h_flat.dtype in _HALF_DTYPES) else torch.float32
        need_dh, need_dw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        wg = need_dh or need_dw
        use_act = active_idx is not None and 0 <= n_active_hint < n_total
        dev = h_flat.device
        if use_act and n_active_hint == 0:
            z_loss, z_acc = (
                torch.zeros((), device=dev, dtype=torch.float32),
                torch.zeros((), device=dev, dtype=torch.float32),
            )
            gh = torch.zeros((n_total, hdim), device=dev, dtype=gdt) if need_dh else None
            gw = torch.zeros((v_eff, hdim), device=weight.device, dtype=weight.dtype) if need_dw else None
            ctx.mark_non_differentiable(z_acc)
            ctx.save_for_backward(gh, gw, torch.ones((), device=dev, dtype=torch.float32))
            ctx.meta = (orig, hidden.dtype, weight.dtype, full_v, v_eff, True)
            return z_loss, z_acc
        if use_act and active_idx is not None:
            h_work, y_work, n_work = (
                h_flat.index_select(0, active_idx),
                y_flat.index_select(0, active_idx),
                int(n_active_hint),
            )
        else:
            h_work, y_work, n_work = h_flat, y_flat, n_total
        v_valid = tp_hooks[2] if tp_hooks is not None else v_eff
        if use_act:
            act_denom = torch.full((), float(max(1, n_work)), device=dev, dtype=torch.float32)
        else:
            act_denom = ((y_flat != ignore_idx) & (y_flat >= 0) & (y_flat < v_valid)).float().sum().clamp(min=1.0)
        if ext_denom is not None:
            loss_denom = ext_denom.to(device=dev, dtype=torch.float32).clamp(min=1.0)
        else:
            loss_denom = act_denom if reduction == "mean" else None
        inv_d = loss_denom.reciprocal() if loss_denom is not None else torch.ones((), device=dev, dtype=torch.float32)
        fuse_inv = (loss_denom is not None) and (gdt != torch.float16)
        dscale_opt, pad_r = (inv_d if fuse_inv else None), (((-n_work) & 63) if n_work > 0 else 0)
        n_pad = n_work + pad_r
        if pad_r > 0:
            h_work = torch.cat((h_work, torch.zeros((pad_r, hdim), device=dev, dtype=h_work.dtype)), dim=0)
            y_work = torch.cat((y_work, torch.full((pad_r,), ignore_idx, device=dev, dtype=y_work.dtype)), dim=0)
        budget, min_c = _resolve_chunk_budget(dev)
        el_b = torch.empty((), dtype=gdt).element_size()
        eff_c = max(1, min(int(chunk_rows), max(min_c, budget // max(1, v_eff * el_b))))
        if n_pad >= 64 and eff_c >= 64:
            eff_c &= ~63
        elif n_pad >= 8 and eff_c >= 8:
            eff_c &= ~7
        w_c = (w_eff if w_eff.dtype == gdt else w_eff.to(gdt)).contiguous()
        has_sc, cap = bool(softcap and float(softcap) > 0.0), float(softcap or 1.0)
        has_ls, lscale = bool(logit_scale is not None and float(logit_scale) != 1.0), float(logit_scale or 1.0)
        alloc_lc = torch.empty if n_pad > 0 else torch.zeros
        loss_w, corr_w = (
            alloc_lc((n_pad,), device=dev, dtype=torch.float32),
            alloc_lc((n_pad,), device=dev, dtype=torch.float32),
        )
        gh_w = torch.empty((n_pad, hdim), device=dev, dtype=gdt) if (wg and need_dh) else None
        n_chunks = (n_pad + eff_c - 1) // eff_c if n_pad > 0 else 0
        dw_dt = torch.float32 if (n_chunks > 4 or gdt not in _HALF_DTYPES) else gdt
        alloc_w = torch.empty if n_pad > 0 else torch.zeros
        gw_acc = alloc_w((v_eff, hdim), device=weight.device, dtype=dw_dt) if (wg and need_dw) else None
        ext = get_core_ptx_ext()
        if n_pad > 0:
            lbuf = torch.empty((min(n_pad, eff_c), v_eff), device=dev, dtype=gdt)
            ce_fn = tp_hooks[0] if tp_hooks is not None else None
            ce_tail = (ignore_idx, cap, has_sc, lscale, has_ls, wg, dscale_opt)
            for st in range(0, n_pad, eff_c):
                en = min(st + eff_c, n_pad)
                hc = (h_work[st:en] if h_work.dtype == gdt else h_work[st:en].to(gdt)).contiguous()
                yc, lc = y_work[st:en].contiguous(), lbuf[: en - st]
                torch.mm(hc, w_c.t(), out=lc)
                if ce_fn is not None:
                    ce_fn(ext, lc, yc, loss_w[st:en], corr_w[st:en], *ce_tail)
                else:
                    ext.rowwise_softcap_ce_inplace_cuda(lc, yc, loss_w[st:en], corr_w[st:en], *ce_tail)
                if wg and need_dh and gh_w is not None:
                    torch.mm(lc, w_c, out=gh_w[st:en])
                if wg and need_dw and gw_acc is not None:
                    if dw_dt == torch.float32 and lc.dtype in _HALF_DTYPES:
                        dw_chunk = torch.mm(lc.t(), hc)
                        gw_acc.copy_(dw_chunk) if st == 0 else gw_acc.add_(dw_chunk)
                        del dw_chunk
                    else:
                        a, b = (lc, hc) if lc.dtype == gw_acc.dtype else (lc.to(gw_acc.dtype), hc.to(gw_acc.dtype))
                        torch.mm(a.t(), b, out=gw_acc) if st == 0 else gw_acc.addmm_(a.t(), b)
            del lbuf
        if pad_r > 0 and gh_w is not None:
            gh_w = gh_w[:n_work]
        if wg and need_dh and gh_w is not None and tp_hooks is not None:
            tp_hooks[1](gh_w)
        if use_act and gh_w is not None and active_idx is not None:
            gh_f = torch.zeros((n_total, hdim), device=h_flat.device, dtype=gdt)
            gh_f.index_copy_(0, active_idx, gh_w)
            del gh_w
        else:
            gh_f = gh_w
        acc = corr_w.sum() / act_denom
        out_loss = loss_w.sum() * inv_d if loss_denom is not None else loss_w.sum()
        ctx.mark_non_differentiable(acc)
        ctx.save_for_backward(gh_f, gw_acc, inv_d)
        ctx.meta = (orig, hidden.dtype, weight.dtype, full_v, v_eff, fuse_inv)
        return out_loss, acc

    @staticmethod
    def backward(ctx, grad_out, _grad_acc):
        gh_f, gw_acc, inv_d = ctx.saved_tensors
        orig, hdt, wdt, full_v, v_eff, fuse_inv = ctx.meta
        sc = grad_out.to(torch.float32) if fuse_inv else (grad_out.to(torch.float32) * inv_d)
        # Retained graphs may replay backward with a different upstream gradient.
        gh = None if gh_f is None else (gh_f * sc).to(hdt).view(orig)
        gw = None
        if gw_acc is not None:
            gwe = (gw_acc * sc).to(wdt)
            if v_eff < full_v:
                gw = torch.zeros((full_v, gwe.shape[1]), device=gwe.device, dtype=wdt)
                gw[:v_eff] = gwe
            else:
                gw = gwe
        return gh, gw, None, None, None, None, None, None


def causal_lm_ptx_softcap_loss(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor | None = None,
    *,
    shift_labels: torch.Tensor | None = None,
    num_items_in_batch: int | float | torch.Tensor | None = None,
    softcap: float | None = None,
    unpadded_vocab_size: int | None = None,
    logit_scale: float | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    return_accuracy: bool = False,
    active_label_handle=None,
    tp_hooks=None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync chunked causal-LM PTX softcap CE loss with overlapped active-token skip (single-GPU & TP)."""
    if shift_labels is None:
        if labels is None:
            raise ValueError("Either labels or shift_labels must be provided.")
        hidden_states, shift_labels = hidden_states[..., :-1, :], labels[..., 1:]
    hl, wl, yl = (_unwrap_local_tensor(t) for t in (hidden_states, lm_head_weight, shift_labels))
    assert hl is not None and wl is not None and yl is not None
    fin = finish_async_active_labels(active_label_handle) if active_label_handle is not None else None
    act_idx, n_act = (fin[0], fin[1]) if (fin is not None and fin[2] == int(yl.numel())) else (None, -1)
    ext_denom = None
    if num_items_in_batch is not None:
        rd = _unwrap_local_tensor(num_items_in_batch) if isinstance(num_items_in_batch, torch.Tensor) else None
        ext_denom = (
            rd.to(device=hl.device, dtype=torch.float32)
            if rd is not None
            else torch.full((), float(num_items_in_batch), device=hl.device, dtype=torch.float32)
        )
    red = "sum" if num_items_in_batch is not None else "mean"
    cfg = (softcap, unpadded_vocab_size, logit_scale, int(ignore_index), red, int(chunk_rows))
    loss, acc = _PTXChunkedSoftcapCEFn.apply(hl, wl, yl, cfg, act_idx, int(n_act), tp_hooks, ext_denom)
    return (loss, acc) if return_accuracy else loss


def _cached_descs(cache: OrderedDict, dev: torch.device, items: list, stride: int, pack_row):
    key = (dev.index, tuple(items))
    with _ext_lock:
        entry = cache.get(key)
        if entry is not None:
            cache.move_to_end(key)
            return entry
    nbytes = len(items) * stride
    buf, cursor = bytearray(nbytes), 0
    for idx, it in enumerate(items):
        cursor = pack_row(buf, idx * stride, it, cursor)
    stage_key = (int(dev.index or 0), id(cache))
    with _ext_lock:
        stage = _pinned_desc_stage.get(stage_key)
        if stage is None or stage.numel() < nbytes:
            stage = torch.empty((max(nbytes, 65536),), dtype=torch.uint8, pin_memory=True)
            _pinned_desc_stage[stage_key] = stage
        stage[:nbytes].copy_(torch.frombuffer(buf, dtype=torch.uint8))
        t_gpu = torch.empty((nbytes,), dtype=torch.uint8, device=dev)
        t_gpu.copy_(stage[:nbytes], non_blocking=False)
    entry = (t_gpu, len(items), cursor)
    with _ext_lock:
        cache[key] = entry
        while len(cache) > 16:
            cache.popitem(last=False)
    return entry


def sm90_persistent_adamw_bf16_sr_step(
    params: Sequence[torch.Tensor],
    grads: Sequence[torch.Tensor],
    exp_avgs: Sequence[torch.Tensor],
    exp_avg_sqs: Sequence[torch.Tensor],
    param_hashes: Sequence[int],
    group_indices: Sequence[int],
    group_hparams: Sequence[float],
    num_groups: int,
    step: int,
    grad_scale: torch.Tensor | None = None,
    skip: torch.Tensor | None = None,
) -> None:
    """Single-launch persistent SM90A PTX AdamWBF16 with Philox4x32-10 stochastic rounding (0 Triton)."""
    if not params:
        return
    ext, dev = get_core_ptx_ext(), params[0].device
    if ext is None:
        raise RuntimeError("sm90_persistent_adamw_bf16_sr_step requires Hopper CUDA")
    items = []
    for p, g, m, v, ph, gi in zip(params, grads, exp_avgs, exp_avg_sqs, param_hashes, group_indices, strict=True):
        if p.numel() > 0:
            pp, gp, mp, vp = p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr()
            f32 = torch.float32
            flg = int(((pp | gp | mp | vp) & 15) == 0) | (2 if g.dtype == f32 else 0) | (4 if p.dtype == f32 else 0)
            items.append((pp, gp, mp, vp, p.numel(), ph & _MASK64, gi, flg))
    if not items:
        return

    def _pack(buf, off, it, cur):
        pp, gp, mp, vp, n, ph, gi, flg = it
        nc = (n + _SR_CHUNK_ELEMS - 1) // _SR_CHUNK_ELEMS
        _BF16_SR_DESC_STRUCT.pack_into(buf, off, pp, gp, mp, vp, n, cur, cur + nc, ph, gi, flg, 0)
        return cur + nc

    desc_u8, n_p, total_c = _cached_descs(_sr_desc_cache, dev, items, 80, _pack)
    x = ((_SR_KEY ^ int(step)) + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    smix = (x ^ (x >> 31)) & _MASK64
    gs = grad_scale.to(device=dev, dtype=torch.float32) if grad_scale is not None else None
    sk = skip.to(device=dev, dtype=torch.bool) if skip is not None else None
    ext.sm90_persistent_adamw_bf16_sr_launch_cuda(
        desc_u8, n_p, total_c, list(group_hparams), int(num_groups), int(smix), gs, sk, _device_nsms(dev)
    )


def sm90_persistent_grad_norm(grads: Sequence[torch.Tensor], *, device: torch.device | None = None) -> torch.Tensor:
    """Single-launch persistent SM90A PTX L2 norm over contiguous CUDA gradient tensors."""
    if not grads:
        return torch.zeros((), device=device or torch.device("cuda", torch.cuda.current_device()), dtype=torch.float32)
    ext, contig = get_core_ptx_ext(), [g if g.is_contiguous() else g.contiguous() for g in grads]
    dev = contig[0].device
    items = [(g.data_ptr(), g.numel(), _DTYPE_CODE[g.dtype]) for g in contig if g.numel() > 0]
    if not items or ext is None:
        return torch.zeros((), device=dev, dtype=torch.float32)

    def _pack(buf, off, it, cur):
        gp, n, dc = it
        nc = (n + _SR_CHUNK_ELEMS - 1) // _SR_CHUNK_ELEMS
        _GRAD_DESC_STRUCT.pack_into(buf, off, gp, n, cur, cur + nc, dc, int((gp & 15) == 0), 0)
        return cur + nc

    entry = _cached_descs(_grad_desc_cache, dev, items, 48, _pack)
    return ext.sm90_persistent_grad_norm_launch_cuda(entry[0], entry[1], entry[2], _device_nsms(dev))


class _PTXFusedAddRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, res, weight, eps: float):
        orig, d, xdt = x.shape, x.shape[-1], x.dtype
        x2 = (x if x.is_contiguous() else x.contiguous()).view(-1, d)
        r2 = _as_contig_dtype(res, xdt).view(-1, d) if res is not None else None
        wc = _as_contig_dtype(weight, xdt)
        y, ro, rs = get_core_ptx_ext().fused_add_rmsnorm_fwd_cuda(x2, r2, wc, float(eps))
        ctx.save_for_backward(ro, wc, rs)
        ctx.meta = (orig, xdt, res.dtype if res is not None else None, weight.dtype)
        return y.view(orig), ro.view(orig)

    @staticmethod
    def backward(ctx, dy, dres):
        ro, wc, rs = ctx.saved_tensors
        orig, xdt, rdt, wdt = ctx.meta
        d, rdt_l = orig[-1], ro.dtype
        dy2 = torch.zeros_like(ro) if dy is None else _as_contig_dtype(dy, rdt_l).view(-1, d)
        dr2 = _as_contig_dtype(dres, rdt_l).view(-1, d) if dres is not None else None
        ndw = bool(ctx.needs_input_grad[2])
        dxr, dwo = get_core_ptx_ext().fused_add_rmsnorm_bwd_cuda(dy2, dr2, ro, wc, rs, ndw)
        dx = (dxr if dxr.dtype == xdt else dxr.to(xdt)).view(orig) if ctx.needs_input_grad[0] else None
        dr = (
            (dxr if dxr.dtype == rdt else dxr.to(rdt)).view(orig)
            if (rdt is not None and ctx.needs_input_grad[1])
            else None
        )
        dw = (dwo if dwo.dtype == wdt else dwo.to(wdt)) if (ndw and dwo is not None and dwo.numel() > 0) else None
        return dx, dr, dw, None


def ptx_fused_add_rmsnorm(x: torch.Tensor, res: torch.Tensor | None, weight: torch.Tensor, eps: float = 1e-6):
    """Single-pass Hopper SM90A PTX fused ``ResidualAdd + RMSNorm`` (or pure ``RMSNorm`` when ``res=None``)."""
    return _PTXFusedAddRMSNormFn.apply(x, res, weight, float(eps))
