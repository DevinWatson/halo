"""Single-launch persistent SM90A PTX AdamWBF16 (Philox4x32-10 SR) and L2 gradient norm."""

from __future__ import annotations

import hashlib
import os
import struct
import threading
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.utils.cpp_extension import load_inline

_SR_CHUNK_ELEMS = 16384
_DEFAULT_NUM_SMS = 132
_DESC_CACHE_MAX_ENTRIES = 16
_SR_KEY = 0xB165EED
_MASK64 = (1 << 64) - 1
_DTYPE_CODE = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}
_BF16_SR_DESC_STRUCT = struct.Struct("<QQQQqqqQIIQ")
_GRAD_DESC_STRUCT = struct.Struct("<QqqqIIQ")

_ext_lock = threading.Lock()
_ext_module: Any = None
_desc_cache_lock = threading.Lock()
_bf16_sr_desc_cache: OrderedDict[tuple[Any, ...], tuple[torch.Tensor, int, int]] = OrderedDict()
_grad_desc_cache: OrderedDict[tuple[Any, ...], tuple[torch.Tensor, int, int]] = OrderedDict()
_sms_cache: dict[int, int] = {}


def _splitmix64_py(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


_ADAMW_CPP_SRC = r"""
#include <torch/extension.h>
#include <c10/util/Optional.h>
#include <vector>
void sm90_persistent_adamw_bf16_sr_launch_cuda(
    torch::Tensor desc_bytes, int64_t num_params, int64_t total_chunks, std::vector<float> group_hparams,
    int64_t num_groups, uint64_t step_seed_mix, c10::optional<torch::Tensor> grad_scale_opt,
    c10::optional<torch::Tensor> skip_opt, int64_t num_sms);
torch::Tensor sm90_persistent_grad_norm_launch_cuda(
    torch::Tensor grad_desc_bytes, int64_t num_grads, int64_t total_chunks, int64_t num_sms);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sm90_persistent_adamw_bf16_sr_launch_cuda", &sm90_persistent_adamw_bf16_sr_launch_cuda);
    m.def("sm90_persistent_grad_norm_launch_cuda", &sm90_persistent_grad_norm_launch_cuda);
}
"""

_ADAMW_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include "sm90_ptx_primitives.cuh"
using namespace halo_sm90;
namespace {
static constexpr int kSRChunkElems = 16384;
static constexpr int kAdamThreads = 256;

struct alignas(16) BF16SRParamDesc {
    uint64_t p_ptr, g_ptr, m_ptr, v_ptr;
    int64_t numel, chunk_start, chunk_end;
    uint64_t param_hash;
    uint32_t group_idx, aligned16;
    uint64_t _pad0;
};
static_assert(sizeof(BF16SRParamDesc) == 80, "BF16SRParamDesc must be 80B");

struct BF16SRGroupParams { float beta1, one_minus_beta1, beta2, one_minus_beta2, step_size, inv_sqrt_bc2, eps, wd_factor; };
struct BF16SRGroupTable { BF16SRGroupParams groups[8]; };

struct alignas(16) GradDesc {
    uint64_t g_ptr;
    int64_t numel, chunk_start, chunk_end;
    uint32_t dtype, aligned16;
    uint64_t _pad0;
};
static_assert(sizeof(GradDesc) == 48, "GradDesc must be 48B");

__device__ __forceinline__ float load_scalar_f32(uint64_t p, int64_t i, uint32_t dt) {
    if (dt == 0u) return reinterpret_cast<const float*>(p)[i];
    if (dt == 1u) return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p)[i]);
    return __half2float(reinterpret_cast<const __half*>(p)[i]);
}
__device__ __forceinline__ uint64_t splitmix64_dev(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL; return x ^ (x >> 31);
}
__device__ __forceinline__ uint4 philox4x32_10(uint4 c, uint2 k) {
    constexpr uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u, W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = __umulhi(M0, c.x), lo0 = M0 * c.x, hi1 = __umulhi(M1, c.z), lo1 = M1 * c.z;
        c.x = hi1 ^ c.y ^ k.x; c.y = lo1; c.z = hi0 ^ c.w ^ k.y; c.w = lo0; k.x += W0; k.y += W1;
    }
    return c;
}
__device__ __forceinline__ uint16_t sr_f32_to_bf16_u16(float x, uint32_t n16) {
    uint32_t b = __float_as_uint(x);
    if ((b & 0x7FFFFFFFu) < 0x7F800000u) b += n16;
    return static_cast<uint16_t>(b >> 16);
}
__device__ __forceinline__ uint32_t sr_f32x2_to_bf16x2_u32(float a, float b, uint32_t n0, uint32_t n1) {
    return static_cast<uint32_t>(sr_f32_to_bf16_u16(a, n0)) | (static_cast<uint32_t>(sr_f32_to_bf16_u16(b, n1)) << 16);
}
template <typename DescT>
__device__ __forceinline__ int64_t find_desc_bsearch(const DescT* __restrict__ descs, int64_t n, int64_t cid) {
    int64_t lo = 0, hi = n - 1;
    while (lo < hi) { int64_t m = lo + ((hi - lo) >> 1); if (cid < descs[m].chunk_end) hi = m; else lo = m + 1; }
    return lo;
}
__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
}
__device__ __forceinline__ void adamw_sr_scalar_elem(
    __nv_bfloat16* p_b, const __nv_bfloat16* g_b, __nv_bfloat16* m_b, __nv_bfloat16* v_b,
    int64_t off, int64_t base_elem, const BF16SRGroupParams& gp, uint2 key, bool has_scale, float g_scale
) {
    float pf = __bfloat162float(p_b[off]), gf = __bfloat162float(g_b[off]);
    float mf = __bfloat162float(m_b[off]), vf = __bfloat162float(v_b[off]);
    float ge = has_scale ? __bfloat162float(__float2bfloat16_rn(gf * g_scale)) : gf;
    float ea = fmaf(gp.beta1, mf, gp.one_minus_beta1 * ge);
    float easq = fmaf(gp.beta2, vf, gp.one_minus_beta2 * (ge * ge));
    float p_new = fmaf(pf, gp.wd_factor, -(gp.step_size * ea) * ptx_rcp_f32(fmaf(ptx_sqrt_approx_f32(easq), gp.inv_sqrt_bc2, gp.eps)));
    const uint64_t eidx = static_cast<uint64_t>(base_elem + off);
    uint4 r = philox4x32_10({static_cast<uint32_t>(eidx >> 2), static_cast<uint32_t>(eidx >> 34), 0u, 0u}, key);
    uint32_t rw = ((eidx & 3ULL) == 0ULL) ? r.x : (((eidx & 3ULL) == 1ULL) ? r.y : (((eidx & 3ULL) == 2ULL) ? r.z : r.w));
    reinterpret_cast<uint16_t*>(p_b)[off] = sr_f32_to_bf16_u16(p_new, rw & 0xFFFFu);
    m_b[off] = __float2bfloat16_rn(ea);
    reinterpret_cast<uint16_t*>(v_b)[off] = sr_f32_to_bf16_u16(easq, rw >> 16);
}

__global__ void __launch_bounds__(kAdamThreads, 4)
sm90_persistent_adamw_bf16_sr_kernel(
    const BF16SRParamDesc* __restrict__ descs, int64_t num_params, int64_t total_chunks,
    BF16SRGroupTable gtable, uint64_t step_seed_mix, const float* __restrict__ gscale_p, const bool* __restrict__ skip_p
) {
    if (skip_p != nullptr && *skip_p) return;
    const bool has_scale = (gscale_p != nullptr);
    const float g_scale = has_scale ? (*gscale_p) : 1.0f;
    const int64_t first = static_cast<int64_t>(blockIdx.x);
    if (first >= total_chunks) return;
    int64_t cur = find_desc_bsearch(descs, num_params, first);
    for (int64_t cid = first; cid < total_chunks; cid += static_cast<int64_t>(gridDim.x)) {
        while (cur + 1 < num_params && cid >= descs[cur].chunk_end) ++cur;
        const BF16SRParamDesc d = descs[cur];
        const BF16SRGroupParams gp = gtable.groups[d.group_idx];
        const uint64_t ms = splitmix64_dev(step_seed_mix ^ d.param_hash);
        const uint2 key = {static_cast<uint32_t>(ms & 0x3FFFFFFFULL), static_cast<uint32_t>((ms >> 32) & 0x3FFFFFFFULL)};
        const int64_t base = (cid - d.chunk_start) * kSRChunkElems;
        const int64_t clen = (d.numel - base) < kSRChunkElems ? (d.numel - base) : kSRChunkElems;
        __nv_bfloat16* p_b = reinterpret_cast<__nv_bfloat16*>(d.p_ptr) + base;
        const __nv_bfloat16* g_b = reinterpret_cast<const __nv_bfloat16*>(d.g_ptr) + base;
        __nv_bfloat16* m_b = reinterpret_cast<__nv_bfloat16*>(d.m_ptr) + base;
        __nv_bfloat16* v_b = reinterpret_cast<__nv_bfloat16*>(d.v_ptr) + base;
        int64_t tail_start = 0;
        if (d.aligned16) {
            tail_start = clen & ~7LL;
            for (int64_t off = static_cast<int64_t>(threadIdx.x) * 8; off < tail_start; off += kAdamThreads * 8) {
                uint4 pv = ptx_ldg128_cs(p_b + off), gv = ptx_ldg128_cs(g_b + off);
                uint4 mv = ptx_ldg128_cs(m_b + off), vv = ptx_ldg128_cs(v_b + off);
                float pf[8], gf[8], mf[8], vf[8];
                float2 t0, t1, t2, t3;
                t0 = bf16x2_u32_to_f32x2(pv.x); t1 = bf16x2_u32_to_f32x2(pv.y); t2 = bf16x2_u32_to_f32x2(pv.z); t3 = bf16x2_u32_to_f32x2(pv.w);
                pf[0] = t0.x; pf[1] = t0.y; pf[2] = t1.x; pf[3] = t1.y; pf[4] = t2.x; pf[5] = t2.y; pf[6] = t3.x; pf[7] = t3.y;
                t0 = bf16x2_u32_to_f32x2(gv.x); t1 = bf16x2_u32_to_f32x2(gv.y); t2 = bf16x2_u32_to_f32x2(gv.z); t3 = bf16x2_u32_to_f32x2(gv.w);
                gf[0] = t0.x; gf[1] = t0.y; gf[2] = t1.x; gf[3] = t1.y; gf[4] = t2.x; gf[5] = t2.y; gf[6] = t3.x; gf[7] = t3.y;
                t0 = bf16x2_u32_to_f32x2(mv.x); t1 = bf16x2_u32_to_f32x2(mv.y); t2 = bf16x2_u32_to_f32x2(mv.z); t3 = bf16x2_u32_to_f32x2(mv.w);
                mf[0] = t0.x; mf[1] = t0.y; mf[2] = t1.x; mf[3] = t1.y; mf[4] = t2.x; mf[5] = t2.y; mf[6] = t3.x; mf[7] = t3.y;
                t0 = bf16x2_u32_to_f32x2(vv.x); t1 = bf16x2_u32_to_f32x2(vv.y); t2 = bf16x2_u32_to_f32x2(vv.z); t3 = bf16x2_u32_to_f32x2(vv.w);
                vf[0] = t0.x; vf[1] = t0.y; vf[2] = t1.x; vf[3] = t1.y; vf[4] = t2.x; vf[5] = t2.y; vf[6] = t3.x; vf[7] = t3.y;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float ge = has_scale ? __bfloat162float(__float2bfloat16_rn(gf[i] * g_scale)) : gf[i];
                    float ea = fmaf(gp.beta1, mf[i], gp.one_minus_beta1 * ge);
                    float easq = fmaf(gp.beta2, vf[i], gp.one_minus_beta2 * (ge * ge));
                    pf[i] = fmaf(pf[i], gp.wd_factor, -(gp.step_size * ea) * ptx_rcp_f32(fmaf(ptx_sqrt_approx_f32(easq), gp.inv_sqrt_bc2, gp.eps)));
                    mf[i] = ea; vf[i] = easq;
                }
                const uint64_t lidx = static_cast<uint64_t>(base + off) >> 2;
                uint4 r0 = philox4x32_10({static_cast<uint32_t>(lidx), static_cast<uint32_t>(lidx >> 32), 0u, 0u}, key);
                uint4 r1 = philox4x32_10({static_cast<uint32_t>(lidx + 1ULL), static_cast<uint32_t>((lidx + 1ULL) >> 32), 0u, 0u}, key);
                ptx_stg128_cs(p_b + off, {sr_f32x2_to_bf16x2_u32(pf[0], pf[1], r0.x & 0xFFFFu, r0.y & 0xFFFFu), sr_f32x2_to_bf16x2_u32(pf[2], pf[3], r0.z & 0xFFFFu, r0.w & 0xFFFFu), sr_f32x2_to_bf16x2_u32(pf[4], pf[5], r1.x & 0xFFFFu, r1.y & 0xFFFFu), sr_f32x2_to_bf16x2_u32(pf[6], pf[7], r1.z & 0xFFFFu, r1.w & 0xFFFFu)});
                ptx_stg128_cs(m_b + off, {f32x2_to_bf16x2_u32(mf[0], mf[1]), f32x2_to_bf16x2_u32(mf[2], mf[3]), f32x2_to_bf16x2_u32(mf[4], mf[5]), f32x2_to_bf16x2_u32(mf[6], mf[7])});
                ptx_stg128_cs(v_b + off, {sr_f32x2_to_bf16x2_u32(vf[0], vf[1], r0.x >> 16, r0.y >> 16), sr_f32x2_to_bf16x2_u32(vf[2], vf[3], r0.z >> 16, r0.w >> 16), sr_f32x2_to_bf16x2_u32(vf[4], vf[5], r1.x >> 16, r1.y >> 16), sr_f32x2_to_bf16x2_u32(vf[6], vf[7], r1.z >> 16, r1.w >> 16)});
            }
        }
        for (int64_t off = tail_start + static_cast<int64_t>(threadIdx.x); off < clen; off += kAdamThreads) {
            adamw_sr_scalar_elem(p_b, g_b, m_b, v_b, off, base, gp, key, has_scale, g_scale);
        }
    }
}

__global__ void __launch_bounds__(kAdamThreads, 4)
sm90_persistent_grad_norm_sq_kernel(const GradDesc* __restrict__ descs, int64_t n_grads, int64_t total_chunks, double* __restrict__ partial_sq) {
    __shared__ double smem_warp[8];
    double acc = 0.0;
    const int64_t first = static_cast<int64_t>(blockIdx.x);
    if (first < total_chunks) {
        int64_t cur = find_desc_bsearch(descs, n_grads, first);
        for (int64_t cid = first; cid < total_chunks; cid += static_cast<int64_t>(gridDim.x)) {
            while (cur + 1 < n_grads && cid >= descs[cur].chunk_end) ++cur;
            const GradDesc d = descs[cur];
            const int64_t base = (cid - d.chunk_start) * kSRChunkElems;
            const int64_t clen = (d.numel - base) < kSRChunkElems ? (d.numel - base) : kSRChunkElems;
            if (d.aligned16 && d.dtype == 1u) {
                const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(d.g_ptr) + base;
                const int64_t vend = clen & ~7LL;
                for (int64_t off = static_cast<int64_t>(threadIdx.x) * 8; off < vend; off += kAdamThreads * 8) {
                    uint4 gv = ptx_ldg128_cs(gb + off);
                    float2 g0 = bf16x2_u32_to_f32x2(gv.x), g1 = bf16x2_u32_to_f32x2(gv.y), g2 = bf16x2_u32_to_f32x2(gv.z), g3 = bf16x2_u32_to_f32x2(gv.w);
                    acc += static_cast<double>(fmaf(g0.x, g0.x, fmaf(g0.y, g0.y, fmaf(g1.x, g1.x, g1.y * g1.y))) + fmaf(g2.x, g2.x, fmaf(g2.y, g2.y, fmaf(g3.x, g3.x, g3.y * g3.y))));
                }
                for (int64_t off = vend + threadIdx.x; off < clen; off += kAdamThreads) { double v = __bfloat162float(gb[off]); acc += v * v; }
            } else if (d.aligned16 && d.dtype == 0u) {
                const float* gb = reinterpret_cast<const float*>(d.g_ptr) + base;
                const int64_t vend = clen & ~3LL;
                for (int64_t off = static_cast<int64_t>(threadIdx.x) * 4; off < vend; off += kAdamThreads * 4) {
                    uint4 gv = ptx_ldg128_cs(gb + off);
                    double a0 = __uint_as_float(gv.x), a1 = __uint_as_float(gv.y), a2 = __uint_as_float(gv.z), a3 = __uint_as_float(gv.w);
                    acc += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
                }
                for (int64_t off = vend + threadIdx.x; off < clen; off += kAdamThreads) { double v = gb[off]; acc += v * v; }
            } else {
                for (int64_t off = threadIdx.x; off < clen; off += kAdamThreads) { double v = load_scalar_f32(d.g_ptr, base + off, d.dtype); acc += v * v; }
            }
        }
    }
    acc = warp_reduce_sum_f64(acc);
    if ((threadIdx.x & 31) == 0) smem_warp[threadIdx.x >> 5] = acc;
    __syncthreads();
    if ((threadIdx.x >> 5) == 0) {
        double v = warp_reduce_sum_f64((threadIdx.x < 8) ? smem_warp[threadIdx.x] : 0.0);
        if (threadIdx.x == 0) partial_sq[blockIdx.x] = v;
    }
}

__global__ void sm90_grad_norm_final_reduce_kernel(const double* __restrict__ partial_sq, int64_t n_blocks, float* __restrict__ out_norm) {
    __shared__ double smem_warp[8];
    double acc = 0.0;
    for (int64_t i = threadIdx.x; i < n_blocks; i += 256) acc += partial_sq[i];
    acc = warp_reduce_sum_f64(acc);
    if ((threadIdx.x & 31) == 0) smem_warp[threadIdx.x >> 5] = acc;
    __syncthreads();
    if ((threadIdx.x >> 5) == 0) {
        double v = warp_reduce_sum_f64((threadIdx.x < 8) ? smem_warp[threadIdx.x] : 0.0);
        if (threadIdx.x == 0) out_norm[0] = static_cast<float>(sqrt(v));
    }
}
} // namespace

void sm90_persistent_adamw_bf16_sr_launch_cuda(
    torch::Tensor desc_bytes, int64_t num_params, int64_t total_chunks, std::vector<float> group_hparams,
    int64_t num_groups, uint64_t step_seed_mix, c10::optional<torch::Tensor> grad_scale_opt,
    c10::optional<torch::Tensor> skip_opt, int64_t num_sms
) {
    if (num_params <= 0 || total_chunks <= 0) return;
    TORCH_CHECK(num_groups >= 1 && num_groups <= 8 && static_cast<int64_t>(group_hparams.size()) >= num_groups * 8);
    const at::cuda::OptionalCUDAGuard guard(desc_bytes.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(desc_bytes.get_device());
    BF16SRGroupTable gt{};
    for (int64_t g = 0; g < num_groups; ++g) {
        gt.groups[g] = {group_hparams[g*8], group_hparams[g*8+1], group_hparams[g*8+2], group_hparams[g*8+3], group_hparams[g*8+4], group_hparams[g*8+5], group_hparams[g*8+6], group_hparams[g*8+7]};
    }
    const int blocks = static_cast<int>(std::min<int64_t>(total_chunks, (num_sms > 0 ? num_sms : HOPPER_NUM_SMS) * 4));
    if (blocks <= 0) return;
    const float* gs = (grad_scale_opt.has_value() && grad_scale_opt->defined()) ? grad_scale_opt->data_ptr<float>() : nullptr;
    const bool* sk = (skip_opt.has_value() && skip_opt->defined()) ? skip_opt->data_ptr<bool>() : nullptr;
    sm90_persistent_adamw_bf16_sr_kernel<<<blocks, kAdamThreads, 0, stream>>>(
        reinterpret_cast<const BF16SRParamDesc*>(desc_bytes.data_ptr<uint8_t>()), num_params, total_chunks, gt, step_seed_mix, gs, sk);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor sm90_persistent_grad_norm_launch_cuda(torch::Tensor grad_desc_bytes, int64_t num_grads, int64_t total_chunks, int64_t num_sms) {
    const at::cuda::OptionalCUDAGuard guard(grad_desc_bytes.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(grad_desc_bytes.get_device());
    auto out_norm = torch::zeros({}, grad_desc_bytes.options().dtype(torch::kFloat32));
    if (num_grads <= 0 || total_chunks <= 0) return out_norm;
    const int blocks = static_cast<int>(std::min<int64_t>(total_chunks, (num_sms > 0 ? num_sms : HOPPER_NUM_SMS) * 4));
    auto partial_sq = torch::empty({blocks}, grad_desc_bytes.options().dtype(torch::kFloat64));
    sm90_persistent_grad_norm_sq_kernel<<<blocks, kAdamThreads, 0, stream>>>(
        reinterpret_cast<const GradDesc*>(grad_desc_bytes.data_ptr<uint8_t>()), num_grads, total_chunks, partial_sq.data_ptr<double>());
    sm90_grad_norm_final_reduce_kernel<<<1, 256, 0, stream>>>(partial_sq.data_ptr<double>(), blocks, out_norm.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_norm;
}
"""


def _is_hopper_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


def _num_sms_for_device(device: torch.device) -> int:
    idx = int(device.index or 0)
    if idx not in _sms_cache:
        _sms_cache[idx] = int(
            getattr(torch.cuda.get_device_properties(device), "multi_processor_count", _DEFAULT_NUM_SMS)
        )
    return _sms_cache[idx]


def get_adamw_ptx_ext() -> Any:
    """Compile once and return the Hopper sm_90a PTX AdamWBF16/GradNorm extension."""
    global _ext_module
    if not _is_hopper_cuda():
        return None
    if _ext_module is not None:
        return _ext_module
    with _ext_lock:
        if _ext_module is not None:
            return _ext_module
        inc_dir = str(Path(__file__).resolve().parent.parent / "kernels")
        header_txt = (Path(inc_dir) / "sm90_ptx_primitives.cuh").read_text(encoding="utf-8")
        sig = hashlib.sha256((header_txt + _ADAMW_CPP_SRC + _ADAMW_CUDA_SRC).encode("utf-8")).hexdigest()[:12]
        _ext_module = load_inline(
            name=f"halo_sm90_adamw_ptx_ext_{sig}",
            cpp_sources=[_ADAMW_CPP_SRC],
            cuda_sources=[_ADAMW_CUDA_SRC],
            extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-O3", f"-I{inc_dir}"],
            extra_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
        return _ext_module


_load_adamw_extension = get_adamw_ptx_ext


def warm_adamw_ptx_ext() -> Any:
    """Multi-rank-safe compile/load pre-warm (local rank 0 compiles before peers load)."""
    if not _is_hopper_cuda():
        return None
    if dist.is_available() and dist.is_initialized():
        if int(os.environ.get("LOCAL_RANK", "0")) == 0:
            get_adamw_ptx_ext()
        dist.barrier()
    return get_adamw_ptx_ext()


def _upload_desc_bytes(buf: bytearray, device: torch.device) -> torch.Tensor:
    return torch.frombuffer(buf, dtype=torch.uint8).clone().pin_memory().to(device=device, non_blocking=True)


def _get_or_build_bf16_sr_descs(
    params: Sequence[torch.Tensor],
    grads: Sequence[torch.Tensor],
    exp_avgs: Sequence[torch.Tensor],
    exp_avg_sqs: Sequence[torch.Tensor],
    param_hashes: Sequence[int],
    group_indices: Sequence[int],
) -> tuple[torch.Tensor, int, int]:
    device = params[0].device
    items = [
        (p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(), p.numel(), ph & _MASK64, gi)
        for p, g, m, v, ph, gi in zip(params, grads, exp_avgs, exp_avg_sqs, param_hashes, group_indices, strict=True)
        if p.numel() > 0
    ]
    key = (device.index, tuple(items))
    with _desc_cache_lock:
        if key in _bf16_sr_desc_cache:
            _bf16_sr_desc_cache.move_to_end(key)
            return _bf16_sr_desc_cache[key]
    buf = bytearray(len(items) * _BF16_SR_DESC_STRUCT.size)
    cursor = 0
    for idx, (pp, gp, mp, vp, numel, ph, gi) in enumerate(items):
        nc = (numel + _SR_CHUNK_ELEMS - 1) // _SR_CHUNK_ELEMS
        al = 1 if ((pp | gp | mp | vp) & 15) == 0 else 0
        _BF16_SR_DESC_STRUCT.pack_into(
            buf, idx * _BF16_SR_DESC_STRUCT.size, pp, gp, mp, vp, numel, cursor, cursor + nc, ph, gi, al, 0
        )
        cursor += nc
    entry = (_upload_desc_bytes(buf, device), len(items), cursor)
    with _desc_cache_lock:
        _bf16_sr_desc_cache[key] = entry
        while len(_bf16_sr_desc_cache) > _DESC_CACHE_MAX_ENTRIES:
            _bf16_sr_desc_cache.popitem(last=False)
    return entry


def _get_or_build_grad_descs(grads: Sequence[torch.Tensor]) -> tuple[torch.Tensor, int, int]:
    device = grads[0].device
    items = [(g.data_ptr(), g.numel(), g.dtype) for g in grads if g.numel() > 0]
    key = (device.index, tuple(items))
    with _desc_cache_lock:
        if key in _grad_desc_cache:
            _grad_desc_cache.move_to_end(key)
            return _grad_desc_cache[key]
    buf = bytearray(len(items) * _GRAD_DESC_STRUCT.size)
    cursor = 0
    for idx, (gp, numel, dt) in enumerate(items):
        if dt not in _DTYPE_CODE:
            raise TypeError(f"Unsupported grad dtype for persistent grad norm: {dt}")
        nc = (numel + _SR_CHUNK_ELEMS - 1) // _SR_CHUNK_ELEMS
        _GRAD_DESC_STRUCT.pack_into(
            buf, idx * _GRAD_DESC_STRUCT.size, gp, numel, cursor, cursor + nc, _DTYPE_CODE[dt], int((gp & 15) == 0), 0
        )
        cursor += nc
    entry = (_upload_desc_bytes(buf, device), len(items), cursor)
    with _desc_cache_lock:
        _grad_desc_cache[key] = entry
        while len(_grad_desc_cache) > _DESC_CACHE_MAX_ENTRIES:
            _grad_desc_cache.popitem(last=False)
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
    """Single-launch SM90A PTX persistent multi-tensor AdamWBF16 with Philox4x32-10 stochastic rounding."""
    if not params:
        return
    ext = get_adamw_ptx_ext()
    if ext is None:
        raise RuntimeError("sm90_persistent_adamw_bf16_sr_step requires a Hopper (SM90) CUDA GPU")
    dev = params[0].device
    desc_u8, n_p, total_c = _get_or_build_bf16_sr_descs(
        params, grads, exp_avgs, exp_avg_sqs, param_hashes, group_indices
    )
    if n_p == 0 or total_c == 0:
        return
    gs = (
        grad_scale.to(device=dev, dtype=torch.float32)
        if grad_scale is not None and (grad_scale.device != dev or grad_scale.dtype != torch.float32)
        else grad_scale
    )
    sk = (
        skip.to(device=dev, dtype=torch.bool)
        if skip is not None and (skip.device != dev or skip.dtype != torch.bool)
        else skip
    )
    ext.sm90_persistent_adamw_bf16_sr_launch_cuda(
        desc_u8,
        n_p,
        total_c,
        list(group_hparams),
        int(num_groups),
        int(_splitmix64_py(_SR_KEY ^ int(step))),
        gs,
        sk,
        _num_sms_for_device(dev),
    )


def sm90_persistent_grad_norm(grads: Sequence[torch.Tensor], *, device: torch.device | None = None) -> torch.Tensor:
    """Single-launch persistent SM90A PTX L2 norm over contiguous CUDA gradient tensors."""
    if not grads:
        dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
        return torch.zeros((), device=dev, dtype=torch.float32)
    ext = get_adamw_ptx_ext()
    if ext is None:
        raise RuntimeError("sm90_persistent_grad_norm requires a Hopper (SM90) CUDA GPU")
    contig = [g if g.is_contiguous() else g.contiguous() for g in grads]
    dev = contig[0].device
    desc_u8, n_g, total_c = _get_or_build_grad_descs(contig)
    if n_g == 0 or total_c == 0:
        return torch.zeros((), device=dev, dtype=torch.float32)
    return ext.sm90_persistent_grad_norm_launch_cuda(desc_u8, n_g, total_c, _num_sms_for_device(dev))
