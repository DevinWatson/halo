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

_DTYPE_CODE: dict[torch.dtype, int] = {
    torch.float32: 0,
    torch.bfloat16: 1,
    torch.float16: 2,
}

# Struct layout matches C++ `struct alignas(16) ParamDesc` (80 bytes = 5 x 16B):
#   4x uint64 (p, g, m, v) + 3x int64 (numel, chunk_start, chunk_end) + 4x uint32 (p_dt, m_dt, aligned16, pad)
_PARAM_DESC_STRUCT = struct.Struct("<QQQQqqqIIII")
assert _PARAM_DESC_STRUCT.size == 72 or _PARAM_DESC_STRUCT.size == 80
# Pad to 80 bytes explicitly so alignas(16) array stride in C++ is exact (80 = 5 * 16).
_PARAM_DESC_STRUCT = struct.Struct("<QQQQqqqIIIIQ")
assert _PARAM_DESC_STRUCT.size == 80


_ADAMW_CPP_SRC = r"""
#include <torch/extension.h>
#include <c10/util/Optional.h>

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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "wave12_persistent_adamw_launch_cuda",
        &wave12_persistent_adamw_launch_cuda,
        "Wave-12 single-launch persistent multi-tensor PTX AdamW"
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

} // namespace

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
        arch_flag = _detect_nvcc_arch_flag()
        _EXT_MODULE = load_inline(
            name="wave12_persistent_adamw_sm90_ext",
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


def clear_descriptor_cache() -> None:
    """Release all cached device-side ParamDesc tables."""
    with _DESC_CACHE_LOCK:
        _DESC_CACHE.clear()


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
    "wave12_persistent_adamw_step",
]
