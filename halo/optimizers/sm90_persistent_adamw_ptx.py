"""Wave-12 Single-Launch Persistent Multi-Tensor Raw CUDA C++ + Inline PTX AdamW.

Attacks Layer 3 (host cudaLaunchKernel overhead across hundreds of parameter tensors)
and Layer 2 (128-bit LDG.E.128 / STG.E.128 vectorization & zero-spill register budget):

  - Packs all parameter/grad/exp_avg/exp_avg_sq pointers + chunk prefix bounds into a
    single device-side `ParamDesc[]` table (cached per tensor-pointer tuple -> 0 H2D
    copies per step and 100% CUDA Graph replayable).
  - Launches ONE persistent CUDA kernel (`grid = min(num_sms * 4, total_chunks)` =
    528 blocks on H100) streaming across every parameter in fixed deterministic chunk
    order (0 atomics -> 100% bitwise deterministic).
  - Uses inline PTX `ld.global.nc.v4.b32` / `st.global.v4.b32` (128-bit vectorized I/O)
    with FP32 moment accumulation and decoupled weight decay matching `torch.optim.AdamW`.
  - Accepts a 0-D device `int64` step tensor so CUDA Graph replay never synchronizes
    with the host.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import math
from pathlib import Path
import struct
import threading
from typing import Any, Callable, Iterable, Sequence

import torch
from torch.optim import Optimizer

_CHUNK_ELEMS = 2048
_DEFAULT_NUM_SMS = 132
_DEFAULT_CTAS_PER_SM = 4
_DESC_CACHE_MAX_ENTRIES = 16
_MAX_SR_GROUPS = 8
_SR_KEY = 0xB165EED
_MASK64 = (1 << 64) - 1

_DTYPE_CODE: dict[torch.dtype, int] = {
    torch.float32: 0,
    torch.bfloat16: 1,
    torch.float16: 2,
}

# Struct layout matches C++ `struct alignas(16) ParamDesc` (80 bytes = 5 x 16B):
#   4x uint64 (p, g, m, v) + 3x int64 (numel, chunk_start, chunk_end) + 4x uint32 (p_dt, m_dt, aligned16, pad)
_PARAM_DESC_STRUCT = struct.Struct("<QQQQqqqIIIIQ")
assert _PARAM_DESC_STRUCT.size == 80

# Struct layout matches C++ `struct alignas(16) BF16SRParamDesc` (80 bytes = 5 x 16B)
_BF16_SR_DESC_STRUCT = struct.Struct("<QQQQqqqQIIQ")
assert _BF16_SR_DESC_STRUCT.size == 80

# Struct layout matches C++ `struct alignas(16) GradDesc` (48 bytes = 3 x 16B)
_GRAD_DESC_STRUCT = struct.Struct("<QqqqIIQ")
assert _GRAD_DESC_STRUCT.size == 48


def _splitmix64_py(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (x ^ (x >> 31)) & _MASK64


_ADAMW_CPP_SRC = r"""
#include <torch/extension.h>
#include <c10/util/Optional.h>
#include <vector>

void wave12_persistent_adamw_launch_cuda(
    torch::Tensor desc_bytes,
    int64_t num_params,
    int64_t total_chunks,
    c10::optional<torch::Tensor> step_tensor_opt,
    int64_t step_scalar,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double weight_decay,
    int64_t num_sms
);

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
    m.def(
        "wave12_persistent_adamw_launch_cuda",
        &wave12_persistent_adamw_launch_cuda,
        "Wave-12 single-launch persistent multi-tensor PTX AdamW"
    );
    m.def(
        "sm90_persistent_adamw_bf16_sr_launch_cuda",
        &sm90_persistent_adamw_bf16_sr_launch_cuda,
        "SM90A single-launch persistent multi-tensor PTX AdamWBF16 with Philox SR"
    );
    m.def(
        "sm90_persistent_grad_norm_launch_cuda",
        &sm90_persistent_grad_norm_launch_cuda,
        "SM90A single-launch persistent multi-tensor PTX L2 grad norm"
    );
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

#include "sm90_warpspec_primitives.cuh"

using namespace wave12_sm90;

namespace {

static constexpr int kAdamChunkElems = 2048;
static constexpr int kAdamThreads = 256;

struct alignas(16) ParamDesc {
    uint64_t p_ptr;
    uint64_t g_ptr;
    uint64_t m_ptr;
    uint64_t v_ptr;
    int64_t numel;
    int64_t chunk_start;
    int64_t chunk_end;
    uint32_t p_dtype;   // 0=FP32, 1=BF16, 2=FP16
    uint32_t m_dtype;   // 0=FP32, 1=BF16, 2=FP16
    uint32_t aligned16; // 1 iff all 4 pointers are 16-byte aligned
    uint32_t _pad0;
    uint64_t _pad1;
};

static_assert(sizeof(ParamDesc) == 80, "ParamDesc must be exactly 80 bytes");

__device__ __forceinline__ float load_scalar_f32(uint64_t base_ptr, int64_t idx, uint32_t dtype_code) {
    if (dtype_code == 0u) {
        return reinterpret_cast<const float*>(base_ptr)[idx];
    } else if (dtype_code == 1u) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(base_ptr)[idx]);
    } else {
        return __half2float(reinterpret_cast<const __half*>(base_ptr)[idx]);
    }
}

__device__ __forceinline__ void store_scalar_f32(uint64_t base_ptr, int64_t idx, uint32_t dtype_code, float val) {
    if (dtype_code == 0u) {
        reinterpret_cast<float*>(base_ptr)[idx] = val;
    } else if (dtype_code == 1u) {
        reinterpret_cast<__nv_bfloat16*>(base_ptr)[idx] = __float2bfloat16_rn(val);
    } else {
        reinterpret_cast<__half*>(base_ptr)[idx] = __float2half_rn(val);
    }
}

__device__ __forceinline__ void adamw_scalar_math(
    float& p,
    float g,
    float& m,
    float& v,
    float beta1,
    float one_minus_beta1,
    float beta2,
    float one_minus_beta2,
    float decay_factor,
    float step_size,
    float inv_sqrt_bc2,
    float eps
) {
    p *= decay_factor;
    m = fmaf(beta1, m, one_minus_beta1 * g);
    v = fmaf(beta2, v, one_minus_beta2 * (g * g));
    float denom = fmaf(sqrtf(v), inv_sqrt_bc2, eps);
    p -= step_size * (m / denom);
}

__device__ __forceinline__ int64_t find_param_bsearch(
    const ParamDesc* __restrict__ descs,
    int64_t num_params,
    int64_t chunk_id
) {
    int64_t lo = 0;
    int64_t hi = num_params - 1;
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        if (chunk_id < descs[mid].chunk_end) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return lo;
}

__global__ void __launch_bounds__(kAdamThreads, 4)
wave12_persistent_adamw_kernel(
    const ParamDesc* __restrict__ descs,
    int64_t num_params,
    int64_t total_chunks,
    const int64_t* __restrict__ step_ptr,
    int64_t step_scalar,
    double lr,
    double beta1_d,
    double beta2_d,
    float eps,
    double weight_decay
) {
    const int64_t step_val = (step_ptr != nullptr) ? *step_ptr : step_scalar;
    const double step_d = static_cast<double>(step_val > 0 ? step_val : 1);
    const double bc1 = 1.0 - pow(beta1_d, step_d);
    const double bc2 = 1.0 - pow(beta2_d, step_d);
    const float beta1 = static_cast<float>(beta1_d);
    const float one_minus_beta1 = static_cast<float>(1.0 - beta1_d);
    const float beta2 = static_cast<float>(beta2_d);
    const float one_minus_beta2 = static_cast<float>(1.0 - beta2_d);
    const float decay_factor = static_cast<float>(1.0 - lr * weight_decay);
    const float step_size = static_cast<float>(lr / bc1);
    const float inv_sqrt_bc2 = static_cast<float>(1.0 / sqrt(bc2));

    const int64_t first_chunk = static_cast<int64_t>(blockIdx.x);
    if (first_chunk >= total_chunks) {
        return;
    }

    int64_t cur_param = find_param_bsearch(descs, num_params, first_chunk);

    for (int64_t chunk_id = first_chunk; chunk_id < total_chunks; chunk_id += static_cast<int64_t>(gridDim.x)) {
        while (cur_param + 1 < num_params && chunk_id >= descs[cur_param].chunk_end) {
            ++cur_param;
        }
        const ParamDesc d = descs[cur_param];
        const int64_t local_chunk = chunk_id - d.chunk_start;
        const int64_t base_elem = local_chunk * static_cast<int64_t>(kAdamChunkElems);
        const int64_t chunk_rem = d.numel - base_elem;
        const int64_t chunk_len = chunk_rem < kAdamChunkElems ? chunk_rem : static_cast<int64_t>(kAdamChunkElems);

        // Fast Path 1: All FP32 with 128-bit LDG.E.128 / STG.E.128 (4x FP32 per thread x 2 iters = 2048 elems)
        if (d.aligned16 && d.p_dtype == 0u && d.m_dtype == 0u) {
            float* p_base = reinterpret_cast<float*>(d.p_ptr) + base_elem;
            const float* g_base = reinterpret_cast<const float*>(d.g_ptr) + base_elem;
            float* m_base = reinterpret_cast<float*>(d.m_ptr) + base_elem;
            float* v_base = reinterpret_cast<float*>(d.v_ptr) + base_elem;

            const int64_t vec_end = chunk_len & ~3LL;
            for (int64_t off = static_cast<int64_t>(threadIdx.x) * 4; off < vec_end; off += kAdamThreads * 4) {
                uint4 pv = ptx_ldg128(p_base + off);
                uint4 gv = ptx_ldg128(g_base + off);
                uint4 mv = ptx_ldg128(m_base + off);
                uint4 vv = ptx_ldg128(v_base + off);

                float pf[4] = {__uint_as_float(pv.x), __uint_as_float(pv.y), __uint_as_float(pv.z), __uint_as_float(pv.w)};
                float gf[4] = {__uint_as_float(gv.x), __uint_as_float(gv.y), __uint_as_float(gv.z), __uint_as_float(gv.w)};
                float mf[4] = {__uint_as_float(mv.x), __uint_as_float(mv.y), __uint_as_float(mv.z), __uint_as_float(mv.w)};
                float vf[4] = {__uint_as_float(vv.x), __uint_as_float(vv.y), __uint_as_float(vv.z), __uint_as_float(vv.w)};

                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    adamw_scalar_math(
                        pf[i], gf[i], mf[i], vf[i],
                        beta1, one_minus_beta1, beta2, one_minus_beta2,
                        decay_factor, step_size, inv_sqrt_bc2, eps
                    );
                }

                uint4 po = {__float_as_uint(pf[0]), __float_as_uint(pf[1]), __float_as_uint(pf[2]), __float_as_uint(pf[3])};
                uint4 mo = {__float_as_uint(mf[0]), __float_as_uint(mf[1]), __float_as_uint(mf[2]), __float_as_uint(mf[3])};
                uint4 vo = {__float_as_uint(vf[0]), __float_as_uint(vf[1]), __float_as_uint(vf[2]), __float_as_uint(vf[3])};
                ptx_stg128(p_base + off, po);
                ptx_stg128(m_base + off, mo);
                ptx_stg128(v_base + off, vo);
            }
            for (int64_t off = vec_end + static_cast<int64_t>(threadIdx.x); off < chunk_len; off += kAdamThreads) {
                float pf = p_base[off];
                float gf = g_base[off];
                float mf = m_base[off];
                float vf = v_base[off];
                adamw_scalar_math(
                    pf, gf, mf, vf,
                    beta1, one_minus_beta1, beta2, one_minus_beta2,
                    decay_factor, step_size, inv_sqrt_bc2, eps
                );
                p_base[off] = pf;
                m_base[off] = mf;
                v_base[off] = vf;
            }
            continue;
        }

        // Fast Path 2: BF16 params/grads + FP32 moments (128-bit LDG.E.128 / STG.E.128: 8x BF16 = 1x uint4, 8x FP32 = 2x uint4)
        if (d.aligned16 && d.p_dtype == 1u && d.m_dtype == 0u) {
            __nv_bfloat16* p_base = reinterpret_cast<__nv_bfloat16*>(d.p_ptr) + base_elem;
            const __nv_bfloat16* g_base = reinterpret_cast<const __nv_bfloat16*>(d.g_ptr) + base_elem;
            float* m_base = reinterpret_cast<float*>(d.m_ptr) + base_elem;
            float* v_base = reinterpret_cast<float*>(d.v_ptr) + base_elem;

            const int64_t vec_end = chunk_len & ~7LL;
            for (int64_t off = static_cast<int64_t>(threadIdx.x) * 8; off < vec_end; off += kAdamThreads * 8) {
                uint4 pv = ptx_ldg128(p_base + off);
                uint4 gv = ptx_ldg128(g_base + off);
                uint4 mv0 = ptx_ldg128(m_base + off);
                uint4 mv1 = ptx_ldg128(m_base + off + 4);
                uint4 vv0 = ptx_ldg128(v_base + off);
                uint4 vv1 = ptx_ldg128(v_base + off + 4);

                float2 p01 = bf16x2_u32_to_f32x2(pv.x);
                float2 p23 = bf16x2_u32_to_f32x2(pv.y);
                float2 p45 = bf16x2_u32_to_f32x2(pv.z);
                float2 p67 = bf16x2_u32_to_f32x2(pv.w);

                float2 g01 = bf16x2_u32_to_f32x2(gv.x);
                float2 g23 = bf16x2_u32_to_f32x2(gv.y);
                float2 g45 = bf16x2_u32_to_f32x2(gv.z);
                float2 g67 = bf16x2_u32_to_f32x2(gv.w);

                float pf[8] = {p01.x, p01.y, p23.x, p23.y, p45.x, p45.y, p67.x, p67.y};
                float gf[8] = {g01.x, g01.y, g23.x, g23.y, g45.x, g45.y, g67.x, g67.y};
                float mf[8] = {
                    __uint_as_float(mv0.x), __uint_as_float(mv0.y), __uint_as_float(mv0.z), __uint_as_float(mv0.w),
                    __uint_as_float(mv1.x), __uint_as_float(mv1.y), __uint_as_float(mv1.z), __uint_as_float(mv1.w)
                };
                float vf[8] = {
                    __uint_as_float(vv0.x), __uint_as_float(vv0.y), __uint_as_float(vv0.z), __uint_as_float(vv0.w),
                    __uint_as_float(vv1.x), __uint_as_float(vv1.y), __uint_as_float(vv1.z), __uint_as_float(vv1.w)
                };

                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    adamw_scalar_math(
                        pf[i], gf[i], mf[i], vf[i],
                        beta1, one_minus_beta1, beta2, one_minus_beta2,
                        decay_factor, step_size, inv_sqrt_bc2, eps
                    );
                }

                uint4 po = {
                    f32x2_to_bf16x2_u32(pf[0], pf[1]),
                    f32x2_to_bf16x2_u32(pf[2], pf[3]),
                    f32x2_to_bf16x2_u32(pf[4], pf[5]),
                    f32x2_to_bf16x2_u32(pf[6], pf[7])
                };
                uint4 mo0 = {__float_as_uint(mf[0]), __float_as_uint(mf[1]), __float_as_uint(mf[2]), __float_as_uint(mf[3])};
                uint4 mo1 = {__float_as_uint(mf[4]), __float_as_uint(mf[5]), __float_as_uint(mf[6]), __float_as_uint(mf[7])};
                uint4 vo0 = {__float_as_uint(vf[0]), __float_as_uint(vf[1]), __float_as_uint(vf[2]), __float_as_uint(vf[3])};
                uint4 vo1 = {__float_as_uint(vf[4]), __float_as_uint(vf[5]), __float_as_uint(vf[6]), __float_as_uint(vf[7])};

                ptx_stg128(p_base + off, po);
                ptx_stg128(m_base + off, mo0);
                ptx_stg128(m_base + off + 4, mo1);
                ptx_stg128(v_base + off, vo0);
                ptx_stg128(v_base + off + 4, vo1);
            }
            for (int64_t off = vec_end + static_cast<int64_t>(threadIdx.x); off < chunk_len; off += kAdamThreads) {
                float pf = __bfloat162float(p_base[off]);
                float gf = __bfloat162float(g_base[off]);
                float mf = m_base[off];
                float vf = v_base[off];
                adamw_scalar_math(
                    pf, gf, mf, vf,
                    beta1, one_minus_beta1, beta2, one_minus_beta2,
                    decay_factor, step_size, inv_sqrt_bc2, eps
                );
                p_base[off] = __float2bfloat16_rn(pf);
                m_base[off] = mf;
                v_base[off] = vf;
            }
            continue;
        }

        // Fast Path 3: All BF16 (128-bit LDG.E.128 / STG.E.128 with FP32 register accumulation)
        if (d.aligned16 && d.p_dtype == 1u && d.m_dtype == 1u) {
            __nv_bfloat16* p_base = reinterpret_cast<__nv_bfloat16*>(d.p_ptr) + base_elem;
            const __nv_bfloat16* g_base = reinterpret_cast<const __nv_bfloat16*>(d.g_ptr) + base_elem;
            __nv_bfloat16* m_base = reinterpret_cast<__nv_bfloat16*>(d.m_ptr) + base_elem;
            __nv_bfloat16* v_base = reinterpret_cast<__nv_bfloat16*>(d.v_ptr) + base_elem;

            const int64_t vec_end = chunk_len & ~7LL;
            for (int64_t off = static_cast<int64_t>(threadIdx.x) * 8; off < vec_end; off += kAdamThreads * 8) {
                uint4 pv = ptx_ldg128(p_base + off);
                uint4 gv = ptx_ldg128(g_base + off);
                uint4 mv = ptx_ldg128(m_base + off);
                uint4 vv = ptx_ldg128(v_base + off);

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
                    adamw_scalar_math(
                        pf[i], gf[i], mf[i], vf[i],
                        beta1, one_minus_beta1, beta2, one_minus_beta2,
                        decay_factor, step_size, inv_sqrt_bc2, eps
                    );
                }

                uint4 po = {
                    f32x2_to_bf16x2_u32(pf[0], pf[1]), f32x2_to_bf16x2_u32(pf[2], pf[3]),
                    f32x2_to_bf16x2_u32(pf[4], pf[5]), f32x2_to_bf16x2_u32(pf[6], pf[7])
                };
                uint4 mo = {
                    f32x2_to_bf16x2_u32(mf[0], mf[1]), f32x2_to_bf16x2_u32(mf[2], mf[3]),
                    f32x2_to_bf16x2_u32(mf[4], mf[5]), f32x2_to_bf16x2_u32(mf[6], mf[7])
                };
                uint4 vo = {
                    f32x2_to_bf16x2_u32(vf[0], vf[1]), f32x2_to_bf16x2_u32(vf[2], vf[3]),
                    f32x2_to_bf16x2_u32(vf[4], vf[5]), f32x2_to_bf16x2_u32(vf[6], vf[7])
                };
                ptx_stg128(p_base + off, po);
                ptx_stg128(m_base + off, mo);
                ptx_stg128(v_base + off, vo);
            }
            for (int64_t off = vec_end + static_cast<int64_t>(threadIdx.x); off < chunk_len; off += kAdamThreads) {
                float pf = __bfloat162float(p_base[off]);
                float gf = __bfloat162float(g_base[off]);
                float mf = __bfloat162float(m_base[off]);
                float vf = __bfloat162float(v_base[off]);
                adamw_scalar_math(
                    pf, gf, mf, vf,
                    beta1, one_minus_beta1, beta2, one_minus_beta2,
                    decay_factor, step_size, inv_sqrt_bc2, eps
                );
                p_base[off] = __float2bfloat16_rn(pf);
                m_base[off] = __float2bfloat16_rn(mf);
                v_base[off] = __float2bfloat16_rn(vf);
            }
            continue;
        }

        // Generic exact fallback for FP16 or unaligned tensors (FP32 accumulation)
        for (int64_t off = static_cast<int64_t>(threadIdx.x); off < chunk_len; off += kAdamThreads) {
            const int64_t idx = base_elem + off;
            float pf = load_scalar_f32(d.p_ptr, idx, d.p_dtype);
            float gf = load_scalar_f32(d.g_ptr, idx, d.p_dtype);
            float mf = load_scalar_f32(d.m_ptr, idx, d.m_dtype);
            float vf = load_scalar_f32(d.v_ptr, idx, d.m_dtype);
            adamw_scalar_math(
                pf, gf, mf, vf,
                beta1, one_minus_beta1, beta2, one_minus_beta2,
                decay_factor, step_size, inv_sqrt_bc2, eps
            );
            store_scalar_f32(d.p_ptr, idx, d.p_dtype, pf);
            store_scalar_f32(d.m_ptr, idx, d.m_dtype, mf);
            store_scalar_f32(d.v_ptr, idx, d.m_dtype, vf);
        }
    }
}

// ============================================================================
// SM90A Single-Launch Persistent AdamWBF16 + Philox4x32-10 Stochastic Rounding
// ============================================================================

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

__device__ __forceinline__ float ptx_sqrt_approx_f32(float x) {
    float y;
    asm volatile("sqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint16_t sr_f32_to_bf16_u16(float x, uint32_t noise16) {
    uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7FFFFFFFu) < 0x7F800000u) {
        bits += noise16;
    }
    return static_cast<uint16_t>(bits >> 16);
}

__device__ __forceinline__ uint32_t sr_f32x2_to_bf16x2_u32(float x0, float x1, uint32_t n0, uint32_t n1) {
    uint32_t lo = static_cast<uint32_t>(sr_f32_to_bf16_u16(x0, n0));
    uint32_t hi = static_cast<uint32_t>(sr_f32_to_bf16_u16(x1, n1));
    return lo | (hi << 16);
}

__device__ __forceinline__ int64_t find_bf16sr_param_bsearch(
    const BF16SRParamDesc* __restrict__ descs,
    int64_t num_params,
    int64_t chunk_id
) {
    int64_t lo = 0;
    int64_t hi = num_params - 1;
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        if (chunk_id < descs[mid].chunk_end) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return lo;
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
    if (skip_ptr != nullptr && *skip_ptr) {
        return;
    }
    const bool has_scale = (grad_scale_ptr != nullptr);
    const float g_scale = has_scale ? (*grad_scale_ptr) : 1.0f;

    const int64_t first_chunk = static_cast<int64_t>(blockIdx.x);
    if (first_chunk >= total_chunks) {
        return;
    }

    int64_t cur_param = find_bf16sr_param_bsearch(descs, num_params, first_chunk);

    for (int64_t chunk_id = first_chunk; chunk_id < total_chunks; chunk_id += static_cast<int64_t>(gridDim.x)) {
        while (cur_param + 1 < num_params && chunk_id >= descs[cur_param].chunk_end) {
            ++cur_param;
        }
        const BF16SRParamDesc d = descs[cur_param];
        const BF16SRGroupParams gp = group_table.groups[d.group_idx];
        const uint64_t mixed_seed = splitmix64_dev(step_seed_mix ^ d.param_hash);
        const uint2 philox_key = {
            static_cast<uint32_t>(mixed_seed & 0x3FFFFFFFULL),
            static_cast<uint32_t>((mixed_seed >> 32) & 0x3FFFFFFFULL)
        };

        const int64_t local_chunk = chunk_id - d.chunk_start;
        const int64_t base_elem = local_chunk * static_cast<int64_t>(kAdamChunkElems);
        const int64_t chunk_rem = d.numel - base_elem;
        const int64_t chunk_len = chunk_rem < kAdamChunkElems ? chunk_rem : static_cast<int64_t>(kAdamChunkElems);

        __nv_bfloat16* p_base = reinterpret_cast<__nv_bfloat16*>(d.p_ptr) + base_elem;
        const __nv_bfloat16* g_base = reinterpret_cast<const __nv_bfloat16*>(d.g_ptr) + base_elem;
        __nv_bfloat16* m_base = reinterpret_cast<__nv_bfloat16*>(d.m_ptr) + base_elem;
        __nv_bfloat16* v_base = reinterpret_cast<__nv_bfloat16*>(d.v_ptr) + base_elem;

        if (d.aligned16) {
            const int64_t vec_end = chunk_len & ~7LL;
            for (int64_t off = static_cast<int64_t>(threadIdx.x) * 8; off < vec_end; off += kAdamThreads * 8) {
                uint4 pv = ptx_ldg128(p_base + off);
                uint4 gv = ptx_ldg128(g_base + off);
                uint4 mv = ptx_ldg128(m_base + off);
                uint4 vv = ptx_ldg128(v_base + off);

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
                    float p_new = fmaf(pf[i], gp.wd_factor, -(gp.step_size * ea) * ptx_rcp_approx_ftz(denom));
                    pf[i] = p_new;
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
                    f32x2_to_bf16x2_u32(mf[0], mf[1]),
                    f32x2_to_bf16x2_u32(mf[2], mf[3]),
                    f32x2_to_bf16x2_u32(mf[4], mf[5]),
                    f32x2_to_bf16x2_u32(mf[6], mf[7])
                };
                uint4 vo = {
                    sr_f32x2_to_bf16x2_u32(vf[0], vf[1], r0.x >> 16, r0.y >> 16),
                    sr_f32x2_to_bf16x2_u32(vf[2], vf[3], r0.z >> 16, r0.w >> 16),
                    sr_f32x2_to_bf16x2_u32(vf[4], vf[5], r1.x >> 16, r1.y >> 16),
                    sr_f32x2_to_bf16x2_u32(vf[6], vf[7], r1.z >> 16, r1.w >> 16)
                };
                ptx_stg128(p_base + off, po);
                ptx_stg128(m_base + off, mo);
                ptx_stg128(v_base + off, vo);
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
                float p_new = fmaf(pf, gp.wd_factor, -(gp.step_size * ea) * ptx_rcp_approx_ftz(denom));
                const uint64_t eidx = static_cast<uint64_t>(base_elem + off);
                uint4 r = philox4x32_10(
                    {static_cast<uint32_t>(eidx >> 2), static_cast<uint32_t>((eidx >> 2) >> 32), 0u, 0u},
                    philox_key
                );
                uint32_t rw = ((eidx & 3ULL) == 0ULL) ? r.x : (((eidx & 3ULL) == 1ULL) ? r.y : (((eidx & 3ULL) == 2ULL) ? r.z : r.w));
                uint16_t p_u16 = sr_f32_to_bf16_u16(p_new, rw & 0xFFFFu);
                uint16_t v_u16 = sr_f32_to_bf16_u16(easq, rw >> 16);
                reinterpret_cast<uint16_t*>(p_base)[off] = p_u16;
                m_base[off] = __float2bfloat16_rn(ea);
                reinterpret_cast<uint16_t*>(v_base)[off] = v_u16;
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
                float p_new = fmaf(pf, gp.wd_factor, -(gp.step_size * ea) * ptx_rcp_approx_ftz(denom));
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

// ============================================================================
// SM90A Single-Launch Persistent Multi-Tensor L2 Gradient Norm (Zero Atomics)
// ============================================================================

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

__device__ __forceinline__ int64_t find_grad_bsearch(
    const GradDesc* __restrict__ descs,
    int64_t num_grads,
    int64_t chunk_id
) {
    int64_t lo = 0;
    int64_t hi = num_grads - 1;
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        if (chunk_id < descs[mid].chunk_end) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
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
        int64_t cur_g = find_grad_bsearch(descs, num_grads, first_chunk);
        for (int64_t chunk_id = first_chunk; chunk_id < total_chunks; chunk_id += static_cast<int64_t>(gridDim.x)) {
            while (cur_g + 1 < num_grads && chunk_id >= descs[cur_g].chunk_end) {
                ++cur_g;
            }
            const GradDesc d = descs[cur_g];
            const int64_t local_chunk = chunk_id - d.chunk_start;
            const int64_t base_elem = local_chunk * static_cast<int64_t>(kAdamChunkElems);
            const int64_t chunk_rem = d.numel - base_elem;
            const int64_t chunk_len = chunk_rem < kAdamChunkElems ? chunk_rem : static_cast<int64_t>(kAdamChunkElems);

            if (d.aligned16 && d.dtype == 1u) {
                const __nv_bfloat16* g_base = reinterpret_cast<const __nv_bfloat16*>(d.g_ptr) + base_elem;
                const int64_t vec_end = chunk_len & ~7LL;
                for (int64_t off = static_cast<int64_t>(threadIdx.x) * 8; off < vec_end; off += kAdamThreads * 8) {
                    uint4 gv = ptx_ldg128_cs(g_base + off);
                    float2 g01 = bf16x2_u32_to_f32x2(gv.x);
                    float2 g23 = bf16x2_u32_to_f32x2(gv.y);
                    float2 g45 = bf16x2_u32_to_f32x2(gv.z);
                    float2 g67 = bf16x2_u32_to_f32x2(gv.w);
                    double a0 = static_cast<double>(g01.x), a1 = static_cast<double>(g01.y);
                    double a2 = static_cast<double>(g23.x), a3 = static_cast<double>(g23.y);
                    double a4 = static_cast<double>(g45.x), a5 = static_cast<double>(g45.y);
                    double a6 = static_cast<double>(g67.x), a7 = static_cast<double>(g67.y);
                    acc += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 + a4 * a4 + a5 * a5 + a6 * a6 + a7 * a7;
                }
                for (int64_t off = vec_end + static_cast<int64_t>(threadIdx.x); off < chunk_len; off += kAdamThreads) {
                    double v = static_cast<double>(__bfloat162float(g_base[off]));
                    acc += v * v;
                }
            } else if (d.aligned16 && d.dtype == 0u) {
                const float* g_base = reinterpret_cast<const float*>(d.g_ptr) + base_elem;
                const int64_t vec_end = chunk_len & ~3LL;
                for (int64_t off = static_cast<int64_t>(threadIdx.x) * 4; off < vec_end; off += kAdamThreads * 4) {
                    uint4 gv = ptx_ldg128(g_base + off);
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
    for (int64_t i = static_cast<int64_t>(threadIdx.x); i < n_blocks; i += 256) {
        acc += partial_sq[i];
    }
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

    const float* grad_scale_ptr = nullptr;
    if (grad_scale_opt.has_value() && grad_scale_opt->defined()) {
        TORCH_CHECK(grad_scale_opt->is_cuda() && grad_scale_opt->scalar_type() == torch::kFloat32);
        grad_scale_ptr = grad_scale_opt->data_ptr<float>();
    }
    const bool* skip_ptr = nullptr;
    if (skip_opt.has_value() && skip_opt->defined()) {
        TORCH_CHECK(skip_opt->is_cuda() && skip_opt->scalar_type() == torch::kBool);
        skip_ptr = skip_opt->data_ptr<bool>();
    }

    PersistentTileGrid grid_sched(total_chunks, static_cast<int>(num_sms));
    int blocks = grid_sched.grid_dim(4);
    if (blocks <= 0) return;

    const BF16SRParamDesc* descs = reinterpret_cast<const BF16SRParamDesc*>(desc_bytes.data_ptr<uint8_t>());
    sm90_persistent_adamw_bf16_sr_kernel<<<blocks, kAdamThreads, 0, stream>>>(
        descs,
        num_params,
        total_chunks,
        gtable,
        step_seed_mix,
        grad_scale_ptr,
        skip_ptr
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
    auto out_norm = torch::zeros({}, grad_desc_bytes.options().dtype(torch::kFloat32));
    if (num_grads <= 0 || total_chunks <= 0) return out_norm;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(grad_desc_bytes.get_device());
    PersistentTileGrid grid_sched(total_chunks, static_cast<int>(num_sms));
    int blocks = grid_sched.grid_dim(4);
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

void wave12_persistent_adamw_launch_cuda(
    torch::Tensor desc_bytes,
    int64_t num_params,
    int64_t total_chunks,
    c10::optional<torch::Tensor> step_tensor_opt,
    int64_t step_scalar,
    double lr,
    double beta1,
    double beta2,
    double eps,
    double weight_decay,
    int64_t num_sms
) {
    if (num_params <= 0 || total_chunks <= 0) {
        return;
    }
    const at::cuda::OptionalCUDAGuard device_guard(desc_bytes.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(desc_bytes.get_device());

    PersistentTileGrid grid_sched(total_chunks, static_cast<int>(num_sms));
    int blocks = grid_sched.grid_dim(4);
    if (blocks <= 0) {
        return;
    }

    const int64_t* step_ptr = nullptr;
    if (step_tensor_opt.has_value()) {
        TORCH_CHECK(step_tensor_opt->is_cuda(), "step_tensor must be on CUDA");
        TORCH_CHECK(step_tensor_opt->scalar_type() == torch::kInt64, "step_tensor must be int64");
        step_ptr = step_tensor_opt->data_ptr<int64_t>();
    }

    const ParamDesc* descs = reinterpret_cast<const ParamDesc*>(desc_bytes.data_ptr<uint8_t>());
    wave12_persistent_adamw_kernel<<<blocks, kAdamThreads, 0, stream>>>(
        descs,
        num_params,
        total_chunks,
        step_ptr,
        step_scalar,
        lr,
        beta1,
        beta2,
        static_cast<float>(eps),
        weight_decay
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

_EXT_LOCK = threading.Lock()
_EXT_MODULE: Any = None
_DESC_CACHE_LOCK = threading.Lock()
_DESC_CACHE: OrderedDict[tuple[Any, ...], tuple[torch.Tensor, int, int]] = OrderedDict()


def _detect_nvcc_arch_flag() -> str:
    if not torch.cuda.is_available():
        return "-gencode=arch=compute_90a,code=sm_90a"
    sm_major, sm_minor = torch.cuda.get_device_capability()
    if sm_major == 9 and sm_minor == 0:
        return "-gencode=arch=compute_90a,code=sm_90a"
    if sm_major == 10 and sm_minor == 0:
        return "-gencode=arch=compute_100a,code=sm_100a"
    return f"-arch=sm_{sm_major}{sm_minor}"


def _load_adamw_extension() -> Any:
    global _EXT_MODULE
    if _EXT_MODULE is not None:
        return _EXT_MODULE
    with _EXT_LOCK:
        if _EXT_MODULE is not None:
            return _EXT_MODULE
        from torch.utils.cpp_extension import load_inline

        inc_dir = str(Path(__file__).resolve().parent.parent / "kernels")
        header_txt = (Path(inc_dir) / "sm90_warpspec_primitives.cuh").read_text(encoding="utf-8")
        sig = hashlib.sha256((header_txt + _ADAMW_CPP_SRC + _ADAMW_CUDA_SRC).encode("utf-8")).hexdigest()[:12]
        arch_flag = _detect_nvcc_arch_flag()
        _EXT_MODULE = load_inline(
            name=f"wave12_persistent_adamw_sm90_ext_{sig}",
            cpp_sources=[_ADAMW_CPP_SRC],
            cuda_sources=[_ADAMW_CUDA_SRC],
            extra_cuda_cflags=[
                arch_flag,
                "-O3",
                "--use_fast_math",
                "-Xptxas",
                "-v",
                f"-I{inc_dir}",
            ],
            extra_cflags=["-O3"],
            with_cuda=True,
            verbose=False,
        )
        return _EXT_MODULE


_BF16_SR_DESC_CACHE: OrderedDict[tuple[Any, ...], tuple[torch.Tensor, int, int]] = OrderedDict()
_GRAD_DESC_CACHE: OrderedDict[tuple[Any, ...], tuple[torch.Tensor, int, int]] = OrderedDict()


def clear_descriptor_cache() -> None:
    """Release all cached device-side ParamDesc tables."""
    with _DESC_CACHE_LOCK:
        _DESC_CACHE.clear()
        _BF16_SR_DESC_CACHE.clear()
        _GRAD_DESC_CACHE.clear()


def _get_or_build_bf16_sr_descs(
    params: Sequence[torch.Tensor],
    grads: Sequence[torch.Tensor],
    exp_avgs: Sequence[torch.Tensor],
    exp_avg_sqs: Sequence[torch.Tensor],
    param_hashes: Sequence[int],
    group_indices: Sequence[int],
) -> tuple[torch.Tensor, int, int]:
    """Pack and cache device-side BF16SRParamDesc[] keyed by pointer & group identity (0 H2D copies on steady steps)."""
    device = params[0].device
    key_items: list[tuple[int, int, int, int, int, int, int]] = []
    for p, g, m, v, ph, gi in zip(params, grads, exp_avgs, exp_avg_sqs, param_hashes, group_indices):
        n = p.numel()
        if n == 0:
            continue
        key_items.append((p.data_ptr(), g.data_ptr(), m.data_ptr(), v.data_ptr(), n, ph & _MASK64, gi))
    cache_key = (device.index, tuple(key_items))

    with _DESC_CACHE_LOCK:
        hit = _BF16_SR_DESC_CACHE.get(cache_key)
        if hit is not None:
            _BF16_SR_DESC_CACHE.move_to_end(cache_key)
            return hit

    buf = bytearray(len(key_items) * _BF16_SR_DESC_STRUCT.size)
    chunk_cursor = 0
    for idx, (p_ptr, g_ptr, m_ptr, v_ptr, numel, ph, gi) in enumerate(key_items):
        n_chunks = (numel + _CHUNK_ELEMS - 1) // _CHUNK_ELEMS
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

    host_u8 = torch.frombuffer(buf, dtype=torch.uint8).clone()
    dev_u8 = host_u8.to(device=device, non_blocking=False)
    entry = (dev_u8, len(key_items), chunk_cursor)

    with _DESC_CACHE_LOCK:
        _BF16_SR_DESC_CACHE[cache_key] = entry
        while len(_BF16_SR_DESC_CACHE) > _DESC_CACHE_MAX_ENTRIES:
            _BF16_SR_DESC_CACHE.popitem(last=False)
    return entry


def _get_or_build_grad_descs(grads: Sequence[torch.Tensor]) -> tuple[torch.Tensor, int, int]:
    """Pack and cache device-side GradDesc[] for single-launch persistent L2 grad norm."""
    device = grads[0].device
    key_items: list[tuple[int, int, torch.dtype]] = []
    for g in grads:
        n = g.numel()
        if n == 0:
            continue
        key_items.append((g.data_ptr(), n, g.dtype))
    cache_key = (device.index, tuple(key_items))

    with _DESC_CACHE_LOCK:
        hit = _GRAD_DESC_CACHE.get(cache_key)
        if hit is not None:
            _GRAD_DESC_CACHE.move_to_end(cache_key)
            return hit

    buf = bytearray(len(key_items) * _GRAD_DESC_STRUCT.size)
    chunk_cursor = 0
    for idx, (g_ptr, numel, g_dt) in enumerate(key_items):
        if g_dt not in _DTYPE_CODE:
            raise TypeError(f"Unsupported grad dtype for persistent grad norm: {g_dt}")
        n_chunks = (numel + _CHUNK_ELEMS - 1) // _CHUNK_ELEMS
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

    host_u8 = torch.frombuffer(buf, dtype=torch.uint8).clone()
    dev_u8 = host_u8.to(device=device, non_blocking=False)
    entry = (dev_u8, len(key_items), chunk_cursor)

    with _DESC_CACHE_LOCK:
        _GRAD_DESC_CACHE[cache_key] = entry
        while len(_GRAD_DESC_CACHE) > _DESC_CACHE_MAX_ENTRIES:
            _GRAD_DESC_CACHE.popitem(last=False)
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
    dev = params[0].device
    desc_u8, num_params, total_chunks = _get_or_build_bf16_sr_descs(
        params, grads, exp_avgs, exp_avg_sqs, param_hashes, group_indices
    )
    if num_params == 0 or total_chunks == 0:
        return
    step_seed_mix = _splitmix64_py(_SR_KEY ^ int(step))
    props = torch.cuda.get_device_properties(dev)
    num_sms = int(getattr(props, "multi_processor_count", _DEFAULT_NUM_SMS))
    gs_opt = grad_scale.to(device=dev, dtype=torch.float32) if (grad_scale is not None and (grad_scale.device != dev or grad_scale.dtype != torch.float32)) else grad_scale
    sk_opt = skip.to(device=dev, dtype=torch.bool) if (skip is not None and (skip.device != dev or skip.dtype != torch.bool)) else skip
    ext = _load_adamw_extension()
    ext.sm90_persistent_adamw_bf16_sr_launch_cuda(
        desc_u8,
        num_params,
        total_chunks,
        list(group_hparams),
        int(num_groups),
        int(step_seed_mix),
        gs_opt,
        sk_opt,
        num_sms,
    )


def sm90_persistent_grad_norm(grads: Sequence[torch.Tensor], *, device: torch.device | None = None) -> torch.Tensor:
    """Single-launch persistent SM90A PTX L2 norm over contiguous CUDA gradient tensors (0 atomics, FP64 accum)."""
    if not grads:
        dev = device if device is not None else torch.device("cuda", torch.cuda.current_device())
        return torch.zeros((), device=dev, dtype=torch.float32)
    contig = [g if g.is_contiguous() else g.contiguous() for g in grads]
    dev = contig[0].device
    desc_u8, num_grads, total_chunks = _get_or_build_grad_descs(contig)
    if num_grads == 0 or total_chunks == 0:
        return torch.zeros((), device=dev, dtype=torch.float32)
    props = torch.cuda.get_device_properties(dev)
    num_sms = int(getattr(props, "multi_processor_count", _DEFAULT_NUM_SMS))
    ext = _load_adamw_extension()
    return ext.sm90_persistent_grad_norm_launch_cuda(desc_u8, num_grads, total_chunks, num_sms)


def _get_or_build_param_descs(
    params: Sequence[torch.Tensor],
    grads: Sequence[torch.Tensor],
    exp_avgs: Sequence[torch.Tensor],
    exp_avg_sqs: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, int, int]:
    """Pack and cache device-side ParamDesc[] keyed by tensor pointer & shape identity."""
    device = params[0].device
    key_items: list[tuple[int, int, int, int, int, torch.dtype, torch.dtype]] = []
    for p, g, m, v in zip(params, grads, exp_avgs, exp_avg_sqs):
        if p.numel() == 0:
            continue
        key_items.append(
            (
                p.data_ptr(),
                g.data_ptr(),
                m.data_ptr(),
                v.data_ptr(),
                p.numel(),
                p.dtype,
                m.dtype,
            )
        )
    cache_key = (device.index, tuple(key_items))

    with _DESC_CACHE_LOCK:
        hit = _DESC_CACHE.get(cache_key)
        if hit is not None:
            _DESC_CACHE.move_to_end(cache_key)
            return hit

    buf = bytearray(len(key_items) * _PARAM_DESC_STRUCT.size)
    chunk_cursor = 0
    for idx, (p_ptr, g_ptr, m_ptr, v_ptr, numel, p_dt, m_dt) in enumerate(key_items):
        if p_dt not in _DTYPE_CODE or m_dt not in _DTYPE_CODE:
            raise TypeError(f"Unsupported dtype pair: param={p_dt}, state={m_dt}")
        n_chunks = (numel + _CHUNK_ELEMS - 1) // _CHUNK_ELEMS
        aligned16 = 1 if ((p_ptr | g_ptr | m_ptr | v_ptr) & 15) == 0 else 0
        _PARAM_DESC_STRUCT.pack_into(
            buf,
            idx * _PARAM_DESC_STRUCT.size,
            p_ptr,
            g_ptr,
            m_ptr,
            v_ptr,
            numel,
            chunk_cursor,
            chunk_cursor + n_chunks,
            _DTYPE_CODE[p_dt],
            _DTYPE_CODE[m_dt],
            aligned16,
            0,
            0,
        )
        chunk_cursor += n_chunks

    host_u8 = torch.frombuffer(buf, dtype=torch.uint8).clone()
    dev_u8 = host_u8.to(device=device, non_blocking=False)
    entry = (dev_u8, len(key_items), chunk_cursor)

    with _DESC_CACHE_LOCK:
        _DESC_CACHE[cache_key] = entry
        while len(_DESC_CACHE) > _DESC_CACHE_MAX_ENTRIES:
            _DESC_CACHE.popitem(last=False)
    return entry


def _cpu_reference_adamw_step(
    params: Sequence[torch.Tensor],
    grads: Sequence[torch.Tensor],
    exp_avgs: Sequence[torch.Tensor],
    exp_avg_sqs: Sequence[torch.Tensor],
    step: int | torch.Tensor,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
) -> None:
    """Exact FP32-accumulated reference matching the CUDA PTX kernel math."""
    step_val = int(step.detach().cpu().reshape(-1)[0]) if isinstance(step, torch.Tensor) else int(step)
    step_f = float(max(step_val, 1))
    bc1 = 1.0 - (beta1 ** step_f)
    bc2 = 1.0 - (beta2 ** step_f)
    step_size = float(lr / bc1)
    inv_sqrt_bc2 = float(1.0 / math.sqrt(bc2))
    decay_factor = float(1.0 - lr * weight_decay)
    one_minus_b1 = float(1.0 - beta1)
    one_minus_b2 = float(1.0 - beta2)

    with torch.no_grad():
        for p, g, m, v in zip(params, grads, exp_avgs, exp_avg_sqs):
            if p.numel() == 0:
                continue
            pf = p.to(torch.float32)
            gf = g.to(torch.float32)
            mf = m.to(torch.float32)
            vf = v.to(torch.float32)

            pf.mul_(decay_factor)
            mf.mul_(beta1).add_(gf, alpha=one_minus_b1)
            vf.mul_(beta2).addcmul_(gf, gf, value=one_minus_b2)
            denom = vf.sqrt().mul_(inv_sqrt_bc2).add_(eps)
            pf.addcdiv_(mf, denom, value=-step_size)

            p.copy_(pf.to(p.dtype))
            m.copy_(mf.to(m.dtype))
            v.copy_(vf.to(v.dtype))


def wave12_persistent_adamw_step(
    params: Sequence[torch.Tensor],
    grads: Sequence[torch.Tensor],
    exp_avgs: Sequence[torch.Tensor],
    exp_avg_sqs: Sequence[torch.Tensor],
    step: int | torch.Tensor,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
) -> None:
    """Execute a single-launch persistent multi-tensor AdamW update across all params.

    Args:
        params: Sequence of contiguous parameter tensors.
        grads: Sequence of gradient tensors matching `params`.
        exp_avgs: Sequence of first-moment tensors (`m`).
        exp_avg_sqs: Sequence of second-moment tensors (`v`).
        step: 1-based step counter as Python `int` OR 0-D device `int64` tensor
            (use a 0-D CUDA tensor for zero-sync CUDA Graph capture/replay).
        lr: Learning rate.
        beta1: First-moment decay coefficient.
        beta2: Second-moment decay coefficient.
        eps: Numerical stability epsilon.
        weight_decay: Decoupled weight decay coefficient.
    """
    n = len(params)
    if not (len(grads) == n and len(exp_avgs) == n and len(exp_avg_sqs) == n):
        raise ValueError("params, grads, exp_avgs, and exp_avg_sqs must have identical lengths")
    if n == 0:
        return

    first_dev = params[0].device
    if first_dev.type != "cuda":
        _cpu_reference_adamw_step(
            params, grads, exp_avgs, exp_avg_sqs, step, lr, beta1, beta2, eps, weight_decay
        )
        return

    # Validate contiguous layout and identical param/grad dtypes before packing descriptors
    for p, g, m, v in zip(params, grads, exp_avgs, exp_avg_sqs):
        if not (p.is_contiguous() and g.is_contiguous() and m.is_contiguous() and v.is_contiguous()):
            raise ValueError("wave12_persistent_adamw_step requires contiguous tensors on CUDA")
        if p.dtype != g.dtype or m.dtype != v.dtype:
            raise ValueError("Expected param.dtype == grad.dtype and exp_avg.dtype == exp_avg_sq.dtype")
        if p.device != first_dev or g.device != first_dev or m.device != first_dev or v.device != first_dev:
            raise ValueError("All tensors in a persistent AdamW launch must reside on the same CUDA device")

    desc_u8, num_params, total_chunks = _get_or_build_param_descs(params, grads, exp_avgs, exp_avg_sqs)
    if num_params == 0 or total_chunks == 0:
        return

    step_tensor_opt: torch.Tensor | None = None
    step_scalar = 1
    if isinstance(step, torch.Tensor):
        step_tensor_opt = step.to(device=first_dev, dtype=torch.int64) if step.device != first_dev or step.dtype != torch.int64 else step
    else:
        step_scalar = int(step)

    props = torch.cuda.get_device_properties(first_dev)
    num_sms = int(getattr(props, "multi_processor_count", _DEFAULT_NUM_SMS))

    ext = _load_adamw_extension()
    ext.wave12_persistent_adamw_launch_cuda(
        desc_u8,
        num_params,
        total_chunks,
        step_tensor_opt,
        step_scalar,
        float(lr),
        float(beta1),
        float(beta2),
        float(eps),
        float(weight_decay),
        num_sms,
    )


class Wave12PersistentAdamW(Optimizer):
    """Drop-in single-launch persistent PTX AdamW optimizer (100% CUDA Graph safe).

    Each parameter group maintains a 0-D `int64` `step_tensor` on the parameter device,
    incremented in-place via `step_tensor.add_(1)` inside `step()`, eliminating host-device
    syncs during CUDA Graph capture and replay.
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter] | Iterable[dict[str, Any]],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        state_dtype: torch.dtype | None = torch.float32,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta1 parameter: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta2 parameter: {betas[1]}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            state_dtype=state_dtype,
        )
        super().__init__(params, defaults)
        self._group_step_tensors: dict[int, torch.Tensor] = {}

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group_idx, group in enumerate(self.param_groups):
            beta1, beta2 = group["betas"]
            lr = float(group["lr"])
            eps = float(group["eps"])
            weight_decay = float(group["weight_decay"])
            state_dtype = group["state_dtype"]

            params_with_grad: list[torch.Tensor] = []
            grads: list[torch.Tensor] = []
            exp_avgs: list[torch.Tensor] = []
            exp_avg_sqs: list[torch.Tensor] = []

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("Wave12PersistentAdamW does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    s_dtype = p.dtype if state_dtype is None else state_dtype
                    state["exp_avg"] = torch.zeros_like(p, dtype=s_dtype, memory_format=torch.contiguous_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=s_dtype, memory_format=torch.contiguous_format)

                g = p.grad if p.grad.is_contiguous() else p.grad.contiguous()
                params_with_grad.append(p)
                grads.append(g)
                exp_avgs.append(state["exp_avg"])
                exp_avg_sqs.append(state["exp_avg_sq"])

            if not params_with_grad:
                continue

            dev = params_with_grad[0].device
            step_tensor = self._group_step_tensors.get(group_idx)
            if step_tensor is None or step_tensor.device != dev:
                step_tensor = torch.zeros((), dtype=torch.int64, device=dev)
                self._group_step_tensors[group_idx] = step_tensor
            step_tensor.add_(1)

            # Group by device if a single param_group ever spans multiple devices
            if all(p.device == dev for p in params_with_grad):
                wave12_persistent_adamw_step(
                    params=params_with_grad,
                    grads=grads,
                    exp_avgs=exp_avgs,
                    exp_avg_sqs=exp_avg_sqs,
                    step=step_tensor,
                    lr=lr,
                    beta1=beta1,
                    beta2=beta2,
                    eps=eps,
                    weight_decay=weight_decay,
                )
            else:
                by_dev: dict[torch.device, list[int]] = {}
                for i, p in enumerate(params_with_grad):
                    by_dev.setdefault(p.device, []).append(i)
                for d_dev, idxs in by_dev.items():
                    s_t = step_tensor if d_dev == dev else step_tensor.to(device=d_dev)
                    wave12_persistent_adamw_step(
                        params=[params_with_grad[i] for i in idxs],
                        grads=[grads[i] for i in idxs],
                        exp_avgs=[exp_avgs[i] for i in idxs],
                        exp_avg_sqs=[exp_avg_sqs[i] for i in idxs],
                        step=s_t,
                        lr=lr,
                        beta1=beta1,
                        beta2=beta2,
                        eps=eps,
                        weight_decay=weight_decay,
                    )
        return loss


__all__ = [
    "Wave12PersistentAdamW",
    "clear_descriptor_cache",
    "sm90_persistent_adamw_bf16_sr_step",
    "sm90_persistent_grad_norm",
    "wave12_persistent_adamw_step",
]
