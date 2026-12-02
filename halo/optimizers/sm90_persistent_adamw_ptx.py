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
_MAX_SR_GROUPS = 8
_SR_KEY = 0xB165EED
_MASK64 = (1 << 64) - 1

_DTYPE_CODE: dict[torch.dtype, int] = {
    torch.float32: 0,
    torch.bfloat16: 1,
    torch.float16: 2,
}

# Matches C++ `struct alignas(16) BF16SRParamDesc` (80 B) and `struct alignas(16) GradDesc` (48 B).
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
    torch::Tensor desc_bytes,
    int64_t num_params,
    int64_t total_chunks,
    std::vector<float> group_hparams,
    int64_t num_groups,
    uint64_t step_seed_mix,
    c10::optional<torch::Tensor> grad_scale_opt,
    c10::optional<torch::Tensor> skip_opt,
    int64_t num_sms
);

torch::Tensor sm90_persistent_grad_norm_launch_cuda(
    torch::Tensor grad_desc_bytes,
    int64_t num_grads,
    int64_t total_chunks,
    int64_t num_sms
);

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
    uint64_t p_ptr;
    uint64_t g_ptr;
    uint64_t m_ptr;
    uint64_t v_ptr;
    int64_t numel;
    int64_t chunk_start;
    int64_t chunk_end;
    uint64_t param_hash;
    uint32_t group_idx;
    uint32_t aligned16;
    uint64_t _pad0;
};
static_assert(sizeof(BF16SRParamDesc) == 80, "BF16SRParamDesc must be 80 bytes");

struct BF16SRGroupParams {
    float beta1;
    float one_minus_beta1;
    float beta2;
    float one_minus_beta2;
    float step_size;
    float inv_sqrt_bc2;
    float eps;
    float wd_factor;
};

struct BF16SRGroupTable {
    BF16SRGroupParams groups[8];
};

struct alignas(16) GradDesc {
    uint64_t g_ptr;
    int64_t numel;
    int64_t chunk_start;
    int64_t chunk_end;
    uint32_t dtype;
    uint32_t aligned16;
    uint64_t _pad0;
};
static_assert(sizeof(GradDesc) == 48, "GradDesc must be 48 bytes");

__device__ __forceinline__ float load_scalar_f32(uint64_t base_ptr, int64_t idx, uint32_t dtype_code) {
    if (dtype_code == 0u) return reinterpret_cast<const float*>(base_ptr)[idx];
    if (dtype_code == 1u) return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(base_ptr)[idx]);
    return __half2float(reinterpret_cast<const __half*>(base_ptr)[idx]);
}

__device__ __forceinline__ uint64_t splitmix64_dev(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, uint2 key) {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = __umulhi(kM0, ctr.x);
        uint32_t lo0 = kM0 * ctr.x;
        uint32_t hi1 = __umulhi(kM1, ctr.z);
        uint32_t lo1 = kM1 * ctr.z;
        ctr.x = hi1 ^ ctr.y ^ key.x;
        ctr.y = lo1;
        ctr.z = hi0 ^ ctr.w ^ key.y;
        ctr.w = lo0;
        key.x += kW0;
        key.y += kW1;
    }
    return ctr;
}

__device__ __forceinline__ uint16_t sr_f32_to_bf16_u16(float x, uint32_t noise16) {
    uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7FFFFFFFu) < 0x7F800000u) bits += noise16;
    return static_cast<uint16_t>(bits >> 16);
}

__device__ __forceinline__ uint32_t sr_f32x2_to_bf16x2_u32(float x0, float x1, uint32_t n0, uint32_t n1) {
    return static_cast<uint32_t>(sr_f32_to_bf16_u16(x0, n0)) |
           (static_cast<uint32_t>(sr_f32_to_bf16_u16(x1, n1)) << 16);
}

template <typename DescT>
__device__ __forceinline__ int64_t find_desc_bsearch(
    const DescT* __restrict__ descs,
    int64_t count,
    int64_t chunk_id
) {
    int64_t lo = 0;
    int64_t hi = count - 1;
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        if (chunk_id < descs[mid].chunk_end) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}

__device__ __forceinline__ double warp_reduce_sum_f64(double val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__global__ void __launch_bounds__(kAdamThreads, 4)
sm90_persistent_adamw_bf16_sr_kernel(
    const BF16SRParamDesc* __restrict__ descs,
    int64_t num_params,
    int64_t total_chunks,
    BF16SRGroupTable group_table,
    uint64_t step_seed_mix,
    const float* __restrict__ grad_scale_ptr,
    const bool* __restrict__ skip_ptr
) {
    if (skip_ptr != nullptr && *skip_ptr) return;
    const bool has_scale = (grad_scale_ptr != nullptr);
    const float g_scale = has_scale ? (*grad_scale_ptr) : 1.0f;

    const int64_t first_chunk = static_cast<int64_t>(blockIdx.x);
    if (first_chunk >= total_chunks) return;

    int64_t cur_param = find_desc_bsearch(descs, num_params, first_chunk);

    for (int64_t chunk_id = first_chunk; chunk_id < total_chunks; chunk_id += static_cast<int64_t>(gridDim.x)) {
        while (cur_param + 1 < num_params && chunk_id >= descs[cur_param].chunk_end) ++cur_param;
        const BF16SRParamDesc d = descs[cur_param];
        const BF16SRGroupParams gp = group_table.groups[d.group_idx];
        const uint64_t mixed_seed = splitmix64_dev(step_seed_mix ^ d.param_hash);
        const uint2 philox_key = {
            static_cast<uint32_t>(mixed_seed & 0x3FFFFFFFULL),
            static_cast<uint32_t>((mixed_seed >> 32) & 0x3FFFFFFFULL)
        };

        const int64_t local_chunk = chunk_id - d.chunk_start;
        const int64_t base_elem = local_chunk * static_cast<int64_t>(kSRChunkElems);
        const int64_t chunk_rem = d.numel - base_elem;
        const int64_t chunk_len = chunk_rem < kSRChunkElems ? chunk_rem : static_cast<int64_t>(kSRChunkElems);

        __nv_bfloat16* p_base = reinterpret_cast<__nv_bfloat16*>(d.p_ptr) + base_elem;
        const __nv_bfloat16* g_base = reinterpret_cast<const __nv_bfloat16*>(d.g_ptr) + base_elem;
        __nv_bfloat16* m_base = reinterpret_cast<__nv_bfloat16*>(d.m_ptr) + base_elem;
        __nv_bfloat16* v_base = reinterpret_cast<__nv_bfloat16*>(d.v_ptr) + base_elem;

        if (d.aligned16) {
            const int64_t vec_end = chunk_len & ~7LL;
            for (int64_t off = static_cast<int64_t>(threadIdx.x) * 8; off < vec_end; off += kAdamThreads * 8) {
                uint4 pv = ptx_ldg128_cs(p_base + off);
                uint4 gv = ptx_ldg128_cs(g_base + off);
                uint4 mv = ptx_ldg128_cs(m_base + off);
                uint4 vv = ptx_ldg128_cs(v_base + off);

                float2 p01 = bf16x2_u32_to_f32x2(pv.x), p23 = bf16x2_u32_to_f32x2(pv.y);
                float2 p45 = bf16x2_u32_to_f32x2(pv.z), p67 = bf16x2_u32_to_f32x2(pv.w);
                float2 g01 = bf16x2_u32_to_f32x2(gv.x), g23 = bf16x2_u32_to_f32x2(gv.y);
                float2 g45 = bf16x2_u32_to_f32x2(gv.z), g67 = bf16x2_u32_to_f32x2(gv.w);
                float2 m01 = bf16x2_u32_to_f32x2(mv.x), m23 = bf16x2_u32_to_f32x2(mv.y);
                float2 m45 = bf16x2_u32_to_f32x2(mv.z), m67 = bf16x2_u32_to_f32x2(mv.w);
                float2 v01 = bf16x2_u32_to_f32x2(vv.x), v23 = bf16x2_u32_to_f32x2(vv.y);
                float2 v45 = bf16x2_u32_to_f32x2(vv.z), v67 = bf16x2_u32_to_f32x2(vv.w);

                float pf[8] = {p01.x, p01.y, p23.x, p23.y, p45.x, p45.y, p67.x, p67.y};
                float gf[8] = {g01.x, g01.y, g23.x, g23.y, g45.x, g45.y, g67.x, g67.y};
                float mf[8] = {m01.x, m01.y, m23.x, m23.y, m45.x, m45.y, m67.x, m67.y};
                float vf[8] = {v01.x, v01.y, v23.x, v23.y, v45.x, v45.y, v67.x, v67.y};

                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float ge = has_scale ? __bfloat162float(__float2bfloat16_rn(gf[i] * g_scale)) : gf[i];
                    float ea = fmaf(gp.beta1, mf[i], gp.one_minus_beta1 * ge);
                    float easq = fmaf(gp.beta2, vf[i], gp.one_minus_beta2 * (ge * ge));
                    float denom = fmaf(ptx_sqrt_approx_f32(easq), gp.inv_sqrt_bc2, gp.eps);
                    pf[i] = fmaf(pf[i], gp.wd_factor, -(gp.step_size * ea) * ptx_rcp_f32(denom));
                    mf[i] = ea;
                    vf[i] = easq;
                }

                const uint64_t lane_idx = static_cast<uint64_t>(base_elem + off) >> 2;
                uint4 r0 = philox4x32_10(
                    {static_cast<uint32_t>(lane_idx), static_cast<uint32_t>(lane_idx >> 32), 0u, 0u},
                    philox_key
                );
                uint4 r1 = philox4x32_10(
                    {static_cast<uint32_t>(lane_idx + 1ULL), static_cast<uint32_t>((lane_idx + 1ULL) >> 32), 0u, 0u},
                    philox_key
                );

                uint4 po = {
                    sr_f32x2_to_bf16x2_u32(pf[0], pf[1], r0.x & 0xFFFFu, r0.y & 0xFFFFu),
                    sr_f32x2_to_bf16x2_u32(pf[2], pf[3], r0.z & 0xFFFFu, r0.w & 0xFFFFu),
                    sr_f32x2_to_bf16x2_u32(pf[4], pf[5], r1.x & 0xFFFFu, r1.y & 0xFFFFu),
                    sr_f32x2_to_bf16x2_u32(pf[6], pf[7], r1.z & 0xFFFFu, r1.w & 0xFFFFu)
                };
                uint4 mo = {
                    f32x2_to_bf16x2_u32(mf[0], mf[1]), f32x2_to_bf16x2_u32(mf[2], mf[3]),
                    f32x2_to_bf16x2_u32(mf[4], mf[5]), f32x2_to_bf16x2_u32(mf[6], mf[7])
                };
                uint4 vo = {
                    sr_f32x2_to_bf16x2_u32(vf[0], vf[1], r0.x >> 16, r0.y >> 16),
                    sr_f32x2_to_bf16x2_u32(vf[2], vf[3], r0.z >> 16, r0.w >> 16),
                    sr_f32x2_to_bf16x2_u32(vf[4], vf[5], r1.x >> 16, r1.y >> 16),
                    sr_f32x2_to_bf16x2_u32(vf[6], vf[7], r1.z >> 16, r1.w >> 16)
                };
                ptx_stg128_cs(p_base + off, po);
                ptx_stg128_cs(m_base + off, mo);
                ptx_stg128_cs(v_base + off, vo);
            }
            for (int64_t off = vec_end + static_cast<int64_t>(threadIdx.x); off < chunk_len; off += kAdamThreads) {
                float pf = __bfloat162float(p_base[off]);
                float gf = __bfloat162float(g_base[off]);
                float mf = __bfloat162float(m_base[off]);
                float vf = __bfloat162float(v_base[off]);
                float ge = has_scale ? __bfloat162float(__float2bfloat16_rn(gf * g_scale)) : gf;
                float ea = fmaf(gp.beta1, mf, gp.one_minus_beta1 * ge);
                float easq = fmaf(gp.beta2, vf, gp.one_minus_beta2 * (ge * ge));
                float denom = fmaf(ptx_sqrt_approx_f32(easq), gp.inv_sqrt_bc2, gp.eps);
                float p_new = fmaf(pf, gp.wd_factor, -(gp.step_size * ea) * ptx_rcp_f32(denom));
                const uint64_t eidx = static_cast<uint64_t>(base_elem + off);
                uint4 r = philox4x32_10(
                    {static_cast<uint32_t>(eidx >> 2), static_cast<uint32_t>((eidx >> 2) >> 32), 0u, 0u},
                    philox_key
                );
                uint32_t rw = ((eidx & 3ULL) == 0ULL) ? r.x : (((eidx & 3ULL) == 1ULL) ? r.y : (((eidx & 3ULL) == 2ULL) ? r.z : r.w));
                reinterpret_cast<uint16_t*>(p_base)[off] = sr_f32_to_bf16_u16(p_new, rw & 0xFFFFu);
                m_base[off] = __float2bfloat16_rn(ea);
                reinterpret_cast<uint16_t*>(v_base)[off] = sr_f32_to_bf16_u16(easq, rw >> 16);
            }
        } else {
            for (int64_t off = static_cast<int64_t>(threadIdx.x); off < chunk_len; off += kAdamThreads) {
                float pf = __bfloat162float(p_base[off]);
                float gf = __bfloat162float(g_base[off]);
                float mf = __bfloat162float(m_base[off]);
                float vf = __bfloat162float(v_base[off]);
                float ge = has_scale ? __bfloat162float(__float2bfloat16_rn(gf * g_scale)) : gf;
                float ea = fmaf(gp.beta1, mf, gp.one_minus_beta1 * ge);
                float easq = fmaf(gp.beta2, vf, gp.one_minus_beta2 * (ge * ge));
                float denom = fmaf(ptx_sqrt_approx_f32(easq), gp.inv_sqrt_bc2, gp.eps);
                float p_new = fmaf(pf, gp.wd_factor, -(gp.step_size * ea) * ptx_rcp_f32(denom));
                const uint64_t eidx = static_cast<uint64_t>(base_elem + off);
                uint4 r = philox4x32_10(
                    {static_cast<uint32_t>(eidx >> 2), static_cast<uint32_t>((eidx >> 2) >> 32), 0u, 0u},
                    philox_key
                );
                uint32_t rw = ((eidx & 3ULL) == 0ULL) ? r.x : (((eidx & 3ULL) == 1ULL) ? r.y : (((eidx & 3ULL) == 2ULL) ? r.z : r.w));
                reinterpret_cast<uint16_t*>(p_base)[off] = sr_f32_to_bf16_u16(p_new, rw & 0xFFFFu);
                m_base[off] = __float2bfloat16_rn(ea);
                reinterpret_cast<uint16_t*>(v_base)[off] = sr_f32_to_bf16_u16(easq, rw >> 16);
            }
        }
    }
}

__global__ void __launch_bounds__(kAdamThreads, 4)
sm90_persistent_grad_norm_sq_kernel(
    const GradDesc* __restrict__ descs,
    int64_t num_grads,
    int64_t total_chunks,
    double* __restrict__ partial_sq
) {
    __shared__ double smem_warp[8];
    const int64_t first_chunk = static_cast<int64_t>(blockIdx.x);
    double acc = 0.0;

    if (first_chunk < total_chunks) {
        int64_t cur_g = find_desc_bsearch(descs, num_grads, first_chunk);
        for (int64_t chunk_id = first_chunk; chunk_id < total_chunks; chunk_id += static_cast<int64_t>(gridDim.x)) {
            while (cur_g + 1 < num_grads && chunk_id >= descs[cur_g].chunk_end) ++cur_g;
            const GradDesc d = descs[cur_g];
            const int64_t local_chunk = chunk_id - d.chunk_start;
            const int64_t base_elem = local_chunk * static_cast<int64_t>(kSRChunkElems);
            const int64_t chunk_rem = d.numel - base_elem;
            const int64_t chunk_len = chunk_rem < kSRChunkElems ? chunk_rem : static_cast<int64_t>(kSRChunkElems);

            if (d.aligned16 && d.dtype == 1u) {
                const __nv_bfloat16* g_base = reinterpret_cast<const __nv_bfloat16*>(d.g_ptr) + base_elem;
                const int64_t vec_end = chunk_len & ~7LL;
                for (int64_t off = static_cast<int64_t>(threadIdx.x) * 8; off < vec_end; off += kAdamThreads * 8) {
                    uint4 gv = ptx_ldg128_cs(g_base + off);
                    float2 g01 = bf16x2_u32_to_f32x2(gv.x);
                    float2 g23 = bf16x2_u32_to_f32x2(gv.y);
                    float2 g45 = bf16x2_u32_to_f32x2(gv.z);
                    float2 g67 = bf16x2_u32_to_f32x2(gv.w);
                    float s0 = fmaf(g01.x, g01.x, fmaf(g01.y, g01.y, fmaf(g23.x, g23.x, g23.y * g23.y)));
                    float s1 = fmaf(g45.x, g45.x, fmaf(g45.y, g45.y, fmaf(g67.x, g67.x, g67.y * g67.y)));
                    acc += static_cast<double>(s0 + s1);
                }
                for (int64_t off = vec_end + static_cast<int64_t>(threadIdx.x); off < chunk_len; off += kAdamThreads) {
                    double v = static_cast<double>(__bfloat162float(g_base[off]));
                    acc += v * v;
                }
            } else if (d.aligned16 && d.dtype == 0u) {
                const float* g_base = reinterpret_cast<const float*>(d.g_ptr) + base_elem;
                const int64_t vec_end = chunk_len & ~3LL;
                for (int64_t off = static_cast<int64_t>(threadIdx.x) * 4; off < vec_end; off += kAdamThreads * 4) {
                    uint4 gv = ptx_ldg128_cs(g_base + off);
                    double a0 = static_cast<double>(__uint_as_float(gv.x));
                    double a1 = static_cast<double>(__uint_as_float(gv.y));
                    double a2 = static_cast<double>(__uint_as_float(gv.z));
                    double a3 = static_cast<double>(__uint_as_float(gv.w));
                    acc += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
                }
                for (int64_t off = vec_end + static_cast<int64_t>(threadIdx.x); off < chunk_len; off += kAdamThreads) {
                    double v = static_cast<double>(g_base[off]);
                    acc += v * v;
                }
            } else {
                for (int64_t off = static_cast<int64_t>(threadIdx.x); off < chunk_len; off += kAdamThreads) {
                    double v = static_cast<double>(load_scalar_f32(d.g_ptr, base_elem + off, d.dtype));
                    acc += v * v;
                }
            }
        }
    }

    acc = warp_reduce_sum_f64(acc);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem_warp[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < 8) ? smem_warp[lane] : 0.0;
        v = warp_reduce_sum_f64(v);
        if (lane == 0) partial_sq[blockIdx.x] = v;
    }
}

__global__ void sm90_grad_norm_final_reduce_kernel(
    const double* __restrict__ partial_sq,
    int64_t n_blocks,
    float* __restrict__ out_norm
) {
    __shared__ double smem_warp[8];
    double acc = 0.0;
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < n_blocks; i += 256) acc += partial_sq[i];
    acc = warp_reduce_sum_f64(acc);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) smem_warp[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        double v = (lane < 8) ? smem_warp[lane] : 0.0;
        v = warp_reduce_sum_f64(v);
        if (lane == 0) out_norm[0] = static_cast<float>(sqrt(v));
    }
}

} // namespace

void sm90_persistent_adamw_bf16_sr_launch_cuda(
    torch::Tensor desc_bytes,
    int64_t num_params,
    int64_t total_chunks,
    std::vector<float> group_hparams,
    int64_t num_groups,
    uint64_t step_seed_mix,
    c10::optional<torch::Tensor> grad_scale_opt,
    c10::optional<torch::Tensor> skip_opt,
    int64_t num_sms
) {
    if (num_params <= 0 || total_chunks <= 0) return;
    TORCH_CHECK(num_groups >= 1 && num_groups <= 8, "num_groups must be in [1, 8]");
    TORCH_CHECK(static_cast<int64_t>(group_hparams.size()) >= num_groups * 8, "group_hparams length mismatch");

    const at::cuda::OptionalCUDAGuard device_guard(desc_bytes.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(desc_bytes.get_device());

    BF16SRGroupTable gtable{};
    for (int64_t g = 0; g < num_groups; ++g) {
        gtable.groups[g].beta1 = group_hparams[g * 8 + 0];
        gtable.groups[g].one_minus_beta1 = group_hparams[g * 8 + 1];
        gtable.groups[g].beta2 = group_hparams[g * 8 + 2];
        gtable.groups[g].one_minus_beta2 = group_hparams[g * 8 + 3];
        gtable.groups[g].step_size = group_hparams[g * 8 + 4];
        gtable.groups[g].inv_sqrt_bc2 = group_hparams[g * 8 + 5];
        gtable.groups[g].eps = group_hparams[g * 8 + 6];
        gtable.groups[g].wd_factor = group_hparams[g * 8 + 7];
    }

    const int64_t max_blocks = (num_sms > 0 ? num_sms : HOPPER_NUM_SMS) * 4;
    const int blocks = static_cast<int>(total_chunks < max_blocks ? total_chunks : max_blocks);
    if (blocks <= 0) return;

    const float* grad_scale_ptr =
        (grad_scale_opt.has_value() && grad_scale_opt->defined()) ? grad_scale_opt->data_ptr<float>() : nullptr;
    const bool* skip_ptr =
        (skip_opt.has_value() && skip_opt->defined()) ? skip_opt->data_ptr<bool>() : nullptr;
    const BF16SRParamDesc* descs = reinterpret_cast<const BF16SRParamDesc*>(desc_bytes.data_ptr<uint8_t>());

    sm90_persistent_adamw_bf16_sr_kernel<<<blocks, kAdamThreads, 0, stream>>>(
        descs, num_params, total_chunks, gtable, step_seed_mix, grad_scale_ptr, skip_ptr
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor sm90_persistent_grad_norm_launch_cuda(
    torch::Tensor grad_desc_bytes,
    int64_t num_grads,
    int64_t total_chunks,
    int64_t num_sms
) {
    const at::cuda::OptionalCUDAGuard device_guard(grad_desc_bytes.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(grad_desc_bytes.get_device());
    auto out_norm = torch::zeros({}, grad_desc_bytes.options().dtype(torch::kFloat32));
    if (num_grads <= 0 || total_chunks <= 0) return out_norm;

    const int64_t max_blocks = (num_sms > 0 ? num_sms : HOPPER_NUM_SMS) * 4;
    const int blocks = static_cast<int>(total_chunks < max_blocks ? total_chunks : max_blocks);
    if (blocks <= 0) return out_norm;

    auto partial_sq = torch::empty({blocks}, grad_desc_bytes.options().dtype(torch::kFloat64));
    const GradDesc* descs = reinterpret_cast<const GradDesc*>(grad_desc_bytes.data_ptr<uint8_t>());
    sm90_persistent_grad_norm_sq_kernel<<<blocks, kAdamThreads, 0, stream>>>(
        descs, num_grads, total_chunks, partial_sq.data_ptr<double>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    sm90_grad_norm_final_reduce_kernel<<<1, 256, 0, stream>>>(
        partial_sq.data_ptr<double>(), blocks, out_norm.data_ptr<float>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_norm;
}
"""


def _is_hopper_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 9


def _num_sms_for_device(device: torch.device) -> int:
    idx = int(device.index or 0)
    cached = _sms_cache.get(idx)
    if cached is not None:
        return cached
    props = torch.cuda.get_device_properties(device)
    sms = int(getattr(props, "multi_processor_count", _DEFAULT_NUM_SMS))
    _sms_cache[idx] = sms
    return sms


def get_adamw_ptx_ext() -> Any:
    """Compile once and return the Hopper sm_90a PTX AdamWBF16/GradNorm extension (raises on Hopper failure)."""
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
            extra_cuda_cflags=[
                "-gencode=arch=compute_90a,code=sm_90a",
                "-O3",
                f"-I{inc_dir}",
            ],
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
    dist_ready = dist.is_available() and dist.is_initialized()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if dist_ready:
        if local_rank == 0:
            get_adamw_ptx_ext()
        dist.barrier()
    return get_adamw_ptx_ext()


def _upload_desc_bytes(buf: bytearray, device: torch.device) -> torch.Tensor:
    host_u8 = torch.frombuffer(buf, dtype=torch.uint8).clone().pin_memory()
    return host_u8.to(device=device, non_blocking=True)


def _get_or_build_bf16_sr_descs(
    params: Sequence[torch.Tensor],
    grads: Sequence[torch.Tensor],
    exp_avgs: Sequence[torch.Tensor],
    exp_avg_sqs: Sequence[torch.Tensor],
    param_hashes: Sequence[int],
    group_indices: Sequence[int],
) -> tuple[torch.Tensor, int, int]:
    device = params[0].device
    key_items: list[tuple[int, int, int, int, int, int, int]] = []
    for p, g, m, v, ph, gi in zip(params, grads, exp_avgs, exp_avg_sqs, param_hashes, group_indices, strict=True):
        n = p.numel()
        if n == 0:
            continue
        key_items.append((p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(), n, ph & _MASK64, gi))
    cache_key = (device.index, tuple(key_items))

    with _desc_cache_lock:
        hit = _bf16_sr_desc_cache.get(cache_key)
        if hit is not None:
            _bf16_sr_desc_cache.move_to_end(cache_key)
            return hit

    buf = bytearray(len(key_items) * _BF16_SR_DESC_STRUCT.size)
    chunk_cursor = 0
    for idx, (p_ptr, g_ptr, m_ptr, v_ptr, numel, ph, gi) in enumerate(key_items):
        n_chunks = (numel + _SR_CHUNK_ELEMS - 1) // _SR_CHUNK_ELEMS
        aligned16 = 1 if ((p_ptr | g_ptr | m_ptr | v_ptr) & 15) == 0 else 0
        _BF16_SR_DESC_STRUCT.pack_into(
            buf,
            idx * _BF16_SR_DESC_STRUCT.size,
            p_ptr,
            g_ptr,
            m_ptr,
            v_ptr,
            numel,
            chunk_cursor,
            chunk_cursor + n_chunks,
            ph,
            gi,
            aligned16,
            0,
        )
        chunk_cursor += n_chunks

    entry = (_upload_desc_bytes(buf, device), len(key_items), chunk_cursor)
    with _desc_cache_lock:
        _bf16_sr_desc_cache[cache_key] = entry
        while len(_bf16_sr_desc_cache) > _DESC_CACHE_MAX_ENTRIES:
            _bf16_sr_desc_cache.popitem(last=False)
    return entry


def _get_or_build_grad_descs(grads: Sequence[torch.Tensor]) -> tuple[torch.Tensor, int, int]:
    device = grads[0].device
    key_items: list[tuple[int, int, torch.dtype]] = []
    for g in grads:
        n = g.numel()
        if n == 0:
            continue
        key_items.append((g.data_ptr(), n, g.dtype))
    cache_key = (device.index, tuple(key_items))

    with _desc_cache_lock:
        hit = _grad_desc_cache.get(cache_key)
        if hit is not None:
            _grad_desc_cache.move_to_end(cache_key)
            return hit

    buf = bytearray(len(key_items) * _GRAD_DESC_STRUCT.size)
    chunk_cursor = 0
    for idx, (g_ptr, numel, g_dt) in enumerate(key_items):
        if g_dt not in _DTYPE_CODE:
            raise TypeError(f"Unsupported grad dtype for persistent grad norm: {g_dt}")
        n_chunks = (numel + _SR_CHUNK_ELEMS - 1) // _SR_CHUNK_ELEMS
        aligned16 = 1 if (g_ptr & 15) == 0 else 0
        _GRAD_DESC_STRUCT.pack_into(
            buf,
            idx * _GRAD_DESC_STRUCT.size,
            g_ptr,
            numel,
            chunk_cursor,
            chunk_cursor + n_chunks,
            _DTYPE_CODE[g_dt],
            aligned16,
            0,
        )
        chunk_cursor += n_chunks

    entry = (_upload_desc_bytes(buf, device), len(key_items), chunk_cursor)
    with _desc_cache_lock:
        _grad_desc_cache[cache_key] = entry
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
    desc_u8, num_params, total_chunks = _get_or_build_bf16_sr_descs(
        params, grads, exp_avgs, exp_avg_sqs, param_hashes, group_indices
    )
    if num_params == 0 or total_chunks == 0:
        return
    step_seed_mix = _splitmix64_py(_SR_KEY ^ int(step))
    gs_opt = (
        grad_scale.to(device=dev, dtype=torch.float32)
        if grad_scale is not None and (grad_scale.device != dev or grad_scale.dtype != torch.float32)
        else grad_scale
    )
    sk_opt = (
        skip.to(device=dev, dtype=torch.bool)
        if skip is not None and (skip.device != dev or skip.dtype != torch.bool)
        else skip
    )
    ext.sm90_persistent_adamw_bf16_sr_launch_cuda(
        desc_u8,
        num_params,
        total_chunks,
        list(group_hparams),
        int(num_groups),
        int(step_seed_mix),
        gs_opt,
        sk_opt,
        _num_sms_for_device(dev),
    )


def sm90_persistent_grad_norm(grads: Sequence[torch.Tensor], *, device: torch.device | None = None) -> torch.Tensor:
    """Single-launch persistent SM90A PTX L2 norm over contiguous CUDA gradient tensors (0 atomics, FP64 accum)."""
    if not grads:
        dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
        return torch.zeros((), device=dev, dtype=torch.float32)
    ext = get_adamw_ptx_ext()
    if ext is None:
        raise RuntimeError("sm90_persistent_grad_norm requires a Hopper (SM90) CUDA GPU")
    contig = [g if g.is_contiguous() else g.contiguous() for g in grads]
    dev = contig[0].device
    desc_u8, num_grads, total_chunks = _get_or_build_grad_descs(contig)
    if num_grads == 0 or total_chunks == 0:
        return torch.zeros((), device=dev, dtype=torch.float32)
    return ext.sm90_persistent_grad_norm_launch_cuda(desc_u8, num_grads, total_chunks, _num_sms_for_device(dev))
