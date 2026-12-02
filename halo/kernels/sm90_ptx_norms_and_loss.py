"""Hopper (sm_90a) raw CUDA C++ + inline PTX norms, RoPE, packed SwiGLU, QKV prep, and chunked CE."""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Any

import torch
from torch.utils.cpp_extension import load_inline

LABEL_IGNORE_INDEX = -100
DEFAULT_CHUNK_ROWS = 4096
MIN_DYNAMIC_CHUNK_ROWS = 256
HIGH_HEADROOM_CHUNK_BUFFER_BYTES = 1536 * 1024 * 1024
MAX_CHUNK_BUFFER_BYTES = 1024 * 1024 * 1024
LOW_VRAM_CHUNK_BUFFER_BYTES = 128 * 1024 * 1024
_TENSOR_CORE_HALF_DTYPES = (torch.bfloat16, torch.float16)
_CUDA_PTX_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

GLU_ACT_SWIGLU = 0
GLU_ACT_GEGLU = 1

_ext_lock = threading.Lock()
_ext_module: Any = None


def _is_hopper_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability()
    return major == 9


def _unwrap_local_tensor(tensor: torch.Tensor | None) -> torch.Tensor | None:
    """Return local storage without ever gathering Context-Parallel Shard(1) activations."""
    if tensor is None:
        return None
    to_local = getattr(tensor, "to_local", None)
    return to_local() if callable(to_local) else tensor


_CORE_CPP_SRC = r"""
#include <torch/extension.h>
#include <c10/util/Optional.h>
#include <tuple>
#include <vector>

std::vector<torch::Tensor> rmsnorm_fwd_cuda(
    torch::Tensor x, c10::optional<torch::Tensor> weight_opt, double eps, double weight_offset, bool mul_in_fp32
);
std::vector<torch::Tensor> rmsnorm_bwd_cuda(
    torch::Tensor dy, torch::Tensor x, c10::optional<torch::Tensor> weight_opt, torch::Tensor rstd,
    double weight_offset, bool need_dw
);
std::vector<torch::Tensor> fused_add_rmsnorm_fwd_cuda(
    torch::Tensor x, torch::Tensor residual, c10::optional<torch::Tensor> weight_opt,
    double eps, double weight_offset, bool mul_in_fp32
);
std::vector<torch::Tensor> fused_add_rmsnorm_bwd_cuda(
    torch::Tensor dy, c10::optional<torch::Tensor> dh_opt, torch::Tensor h_in,
    c10::optional<torch::Tensor> weight_opt, torch::Tensor rstd, double weight_offset, bool need_dw
);
std::vector<torch::Tensor> rope_qk_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor cos, torch::Tensor sin,
    int64_t rot_dim, bool interleaved, bool seq_first, bool is_bwd
);
torch::Tensor glu_act_fwd_cuda(torch::Tensor gate, torch::Tensor up, int64_t act_kind);
std::vector<torch::Tensor> glu_act_bwd_cuda(
    torch::Tensor dout, torch::Tensor gate, torch::Tensor up, int64_t act_kind
);
void rowwise_softcap_ce_inplace_cuda(
    torch::Tensor logits, torch::Tensor labels, torch::Tensor loss_out, torch::Tensor correct_out,
    int64_t ignore_index, double softcap, bool has_softcap, double logit_scale, bool has_logit_scale, bool write_grad
);
torch::Tensor packed_swiglu_fwd_cuda(torch::Tensor gate_up);
std::vector<torch::Tensor> packed_swiglu_bwd_recompute_cuda(torch::Tensor dh, torch::Tensor gate_up, bool need_h);
std::vector<torch::Tensor> qkv_qknorm_rope_bshd_fwd_cuda(
    torch::Tensor qkv, c10::optional<torch::Tensor> qw_opt, c10::optional<torch::Tensor> kw_opt,
    torch::Tensor cos, torch::Tensor sin, int64_t num_q_heads, int64_t num_kv_heads, int64_t head_dim,
    double eps, double weight_offset, bool mul_in_fp32
);
std::vector<torch::Tensor> qkv_qknorm_rope_bshd_bwd_cuda(
    torch::Tensor dq_out, torch::Tensor dk_out, torch::Tensor dv_out, torch::Tensor qkv,
    c10::optional<torch::Tensor> qw_opt, c10::optional<torch::Tensor> kw_opt,
    torch::Tensor rstd_q, torch::Tensor rstd_k, torch::Tensor cos, torch::Tensor sin,
    int64_t num_q_heads, int64_t num_kv_heads, int64_t head_dim,
    double weight_offset, bool need_dwq, bool need_dwk
);
std::tuple<torch::Tensor, int64_t, int64_t> ptx_philox_dropout_fwd_cuda(torch::Tensor x, double p);
void ptx_philox_dropout_bwd_add_cuda(
    c10::optional<torch::Tensor> dx_base_inplace_opt,
    c10::optional<torch::Tensor> dx_lora_raw_opt,
    c10::optional<torch::Tensor> x_in_opt,
    c10::optional<torch::Tensor> x_drop_out_opt,
    double p,
    int64_t seed,
    int64_t offset
);
void set_l2_persisting_window_cuda(torch::Tensor buf, bool enable);
void compact_active_labels_cuda(
    torch::Tensor labels,
    torch::Tensor active_out,
    torch::Tensor pinned_total_cpu,
    int64_t ignore_index,
    int64_t vocab_size
);
"""

_CORE_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mutex>
#include <stdint.h>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "sm90_ptx_primitives.cuh"

using namespace halo_sm90;

namespace {

template <typename T> inline T* typed_ptr(torch::Tensor& t);
template <> inline float* typed_ptr<float>(torch::Tensor& t) { return t.data_ptr<float>(); }
template <> inline __nv_bfloat16* typed_ptr<__nv_bfloat16>(torch::Tensor& t) {
    return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>());
}
template <> inline __half* typed_ptr<__half>(torch::Tensor& t) {
    return reinterpret_cast<__half*>(t.data_ptr<at::Half>());
}

template <typename T> inline const T* typed_cptr(const torch::Tensor& t);
template <> inline const float* typed_cptr<float>(const torch::Tensor& t) { return t.data_ptr<float>(); }
template <> inline const __nv_bfloat16* typed_cptr<__nv_bfloat16>(const torch::Tensor& t) {
    return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>());
}
template <> inline const __half* typed_cptr<__half>(const torch::Tensor& t) {
    return reinterpret_cast<const __half*>(t.data_ptr<at::Half>());
}

inline int pow2_shift_host(int64_t v) {
    if (v <= 0 || (v & (v - 1)) != 0) return -1;
    int s = 0;
    while ((v >> s) > 1) ++s;
    return s;
}

__device__ __forceinline__ void fast_divmod_i64(int64_t x, int64_t denom, int shift, int64_t& q, int64_t& r) {
    if (shift >= 0) {
        q = x >> shift;
        r = x & ((1LL << shift) - 1LL);
    } else {
        q = x / denom;
        r = x - q * denom;
    }
}

template <typename T> struct PtxPairIO;
template <> struct PtxPairIO<__nv_bfloat16> {
    __device__ __forceinline__ static float2 load2(const __nv_bfloat16* ptr) {
        uint32_t raw;
        asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(raw) : "l"(ptr) : "memory");
        return bf16x2_u32_to_f32x2(raw);
    }
    __device__ __forceinline__ static void store2(__nv_bfloat16* ptr, float a, float b) {
        uint32_t raw = f32x2_to_bf16x2_u32(a, b);
        asm volatile("st.global.b32 [%0], %1;" :: "l"(ptr), "r"(raw) : "memory");
    }
};
template <> struct PtxPairIO<__half> {
    __device__ __forceinline__ static float2 load2(const __half* ptr) {
        uint32_t raw;
        asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(raw) : "l"(ptr) : "memory");
        return fp16x2_u32_to_f32x2(raw);
    }
    __device__ __forceinline__ static void store2(__half* ptr, float a, float b) {
        uint32_t raw = f32x2_to_fp16x2_u32(a, b);
        asm volatile("st.global.b32 [%0], %1;" :: "l"(ptr), "r"(raw) : "memory");
    }
};
template <> struct PtxPairIO<float> {
    __device__ __forceinline__ static float2 load2(const float* ptr) { return {ptr[0], ptr[1]}; }
    __device__ __forceinline__ static void store2(float* ptr, float a, float b) { ptr[0] = a; ptr[1] = b; }
};

struct NormBwdWorkspace {
    torch::Tensor dw_part;
    torch::Tensor retire_ctrs;
};

static std::mutex g_norm_ws_mu;
static std::unordered_map<uint64_t, NormBwdWorkspace> g_norm_ws_map;

inline std::pair<float*, int32_t*> get_norm_bwd_workspace(
    const torch::Device& device, cudaStream_t stream, int64_t needed_floats
) {
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(device.index())) << 48) ^
                         reinterpret_cast<uintptr_t>(stream);
    std::lock_guard<std::mutex> lk(g_norm_ws_mu);
    auto& ws = g_norm_ws_map[key];
    if (!ws.retire_ctrs.defined()) {
        ws.retire_ctrs = torch::zeros({2}, torch::TensorOptions().device(device).dtype(torch::kInt32));
    }
    if (!ws.dw_part.defined() || ws.dw_part.numel() < needed_floats) {
        const int64_t alloc_n = std::max<int64_t>(needed_floats, 264LL * 4096LL);
        ws.dw_part = torch::empty({alloc_n}, torch::TensorOptions().device(device).dtype(torch::kFloat32));
    }
    return {ws.dw_part.data_ptr<float>(), ws.retire_ctrs.data_ptr<int32_t>()};
}

__device__ __forceinline__ int32_t ptx_retire_cta_ticket(int32_t* ctr) {
    uint32_t prev;
    asm volatile("atom.global.gpu.add.u32 %0, [%1], 1;" : "=r"(prev) : "l"(ctr) : "memory");
    return static_cast<int32_t>(prev);
}

__device__ __forceinline__ uint4 ptx_philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint64_t key64) {
    uint32_t k0 = static_cast<uint32_t>(key64);
    uint32_t k1 = static_cast<uint32_t>(key64 >> 32);
    constexpr uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u, W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = __umulhi(M0, c0), lo0 = M0 * c0;
        uint32_t hi1 = __umulhi(M1, c2), lo1 = M1 * c2;
        c0 = hi1 ^ c1 ^ k0; c1 = lo1;
        c2 = hi0 ^ c3 ^ k1; c3 = lo0;
        k0 += W0; k1 += W1;
    }
    return make_uint4(c0, c1, c2, c3);
}

__device__ __forceinline__ uint32_t philox_lane_u32(const uint4& r, int lane) {
    return (lane == 0) ? r.x : ((lane == 1) ? r.y : ((lane == 2) ? r.z : r.w));
}

template <typename T>
__global__ __launch_bounds__(256, 4)
void philox_dropout_fwd_ptx_kernel(
    const T* __restrict__ X, T* __restrict__ Out, int64_t N,
    uint32_t thresh, float inv_keep, uint64_t seed, uint64_t offset, bool is_vec128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid_g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint32_t off_lo = static_cast<uint32_t>(offset), off_hi = static_cast<uint32_t>(offset >> 32);
    if (is_vec128) {
        const int64_t n_vec = N / VEC;
        for (int64_t v = tid_g; v < n_vec; v += stride) {
            float xv[VEC], ov[VEC];
            PtxVecTraits<T>::load128(X + v * VEC, xv);
            const uint32_t c0 = static_cast<uint32_t>(v);
            const uint32_t c1_b = static_cast<uint32_t>(static_cast<uint64_t>(v) >> 32) & 0x7FFFFFFFu;
            const uint4 r0 = ptx_philox4x32_10(c0, c1_b, off_lo, off_hi, seed);
            ov[0] = (r0.x >= thresh) ? (xv[0] * inv_keep) : 0.0f;
            ov[1] = (r0.y >= thresh) ? (xv[1] * inv_keep) : 0.0f;
            ov[2] = (r0.z >= thresh) ? (xv[2] * inv_keep) : 0.0f;
            ov[3] = (r0.w >= thresh) ? (xv[3] * inv_keep) : 0.0f;
            if constexpr (VEC == 8) {
                const uint4 r1 = ptx_philox4x32_10(c0, c1_b | 0x80000000u, off_lo, off_hi, seed);
                ov[4] = (r1.x >= thresh) ? (xv[4] * inv_keep) : 0.0f;
                ov[5] = (r1.y >= thresh) ? (xv[5] * inv_keep) : 0.0f;
                ov[6] = (r1.z >= thresh) ? (xv[6] * inv_keep) : 0.0f;
                ov[7] = (r1.w >= thresh) ? (xv[7] * inv_keep) : 0.0f;
            }
            PtxVecTraits<T>::store128(Out + v * VEC, ov);
        }
        for (int64_t idx = n_vec * VEC + tid_g; idx < N; idx += stride) {
            const int64_t v = idx / VEC;
            const int sub = static_cast<int>(idx - v * VEC);
            const uint32_t c0 = static_cast<uint32_t>(v);
            const uint32_t c1_b = static_cast<uint32_t>(static_cast<uint64_t>(v) >> 32) & 0x7FFFFFFFu;
            const uint4 r = ptx_philox4x32_10(c0, (sub >= 4) ? (c1_b | 0x80000000u) : c1_b, off_lo, off_hi, seed);
            const float xv = PtxVecTraits<T>::to_f32(X[idx]);
            Out[idx] = PtxVecTraits<T>::from_f32((philox_lane_u32(r, sub & 3) >= thresh) ? (xv * inv_keep) : 0.0f);
        }
    } else {
        for (int64_t idx = tid_g; idx < N; idx += stride) {
            const int64_t v = idx / VEC;
            const int sub = static_cast<int>(idx - v * VEC);
            const uint32_t c0 = static_cast<uint32_t>(v);
            const uint32_t c1_b = static_cast<uint32_t>(static_cast<uint64_t>(v) >> 32) & 0x7FFFFFFFu;
            const uint4 r = ptx_philox4x32_10(c0, (sub >= 4) ? (c1_b | 0x80000000u) : c1_b, off_lo, off_hi, seed);
            const float xv = PtxVecTraits<T>::to_f32(X[idx]);
            Out[idx] = PtxVecTraits<T>::from_f32((philox_lane_u32(r, sub & 3) >= thresh) ? (xv * inv_keep) : 0.0f);
        }
    }
}

template <typename T, bool HAS_DX, bool HAS_XD>
__global__ __launch_bounds__(256, 4)
void philox_dropout_bwd_add_ptx_kernel(
    T* __restrict__ dX_base, const T* __restrict__ dX_lora, const T* __restrict__ X_in, T* __restrict__ X_drop_out,
    int64_t N, uint32_t thresh, float inv_keep, uint64_t seed, uint64_t offset, bool is_vec128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid_g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint32_t off_lo = static_cast<uint32_t>(offset), off_hi = static_cast<uint32_t>(offset >> 32);
    if (is_vec128) {
        const int64_t n_vec = N / VEC;
        for (int64_t v = tid_g; v < n_vec; v += stride) {
            const uint32_t c0 = static_cast<uint32_t>(v);
            const uint32_t c1_b = static_cast<uint32_t>(static_cast<uint64_t>(v) >> 32) & 0x7FFFFFFFu;
            const uint4 r0 = ptx_philox4x32_10(c0, c1_b, off_lo, off_hi, seed);
            float m[VEC];
            m[0] = (r0.x >= thresh) ? inv_keep : 0.0f; m[1] = (r0.y >= thresh) ? inv_keep : 0.0f;
            m[2] = (r0.z >= thresh) ? inv_keep : 0.0f; m[3] = (r0.w >= thresh) ? inv_keep : 0.0f;
            if constexpr (VEC == 8) {
                const uint4 r1 = ptx_philox4x32_10(c0, c1_b | 0x80000000u, off_lo, off_hi, seed);
                m[4] = (r1.x >= thresh) ? inv_keep : 0.0f; m[5] = (r1.y >= thresh) ? inv_keep : 0.0f;
                m[6] = (r1.z >= thresh) ? inv_keep : 0.0f; m[7] = (r1.w >= thresh) ? inv_keep : 0.0f;
            }
            if constexpr (HAS_DX) {
                float db[VEC], dl[VEC];
                PtxVecTraits<T>::load128(dX_base + v * VEC, db);
                PtxVecTraits<T>::load128(dX_lora + v * VEC, dl);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) db[i] = fmaf(dl[i], m[i], db[i]);
                PtxVecTraits<T>::store128(dX_base + v * VEC, db);
            }
            if constexpr (HAS_XD) {
                float xv[VEC], xd[VEC];
                PtxVecTraits<T>::load128(X_in + v * VEC, xv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) xd[i] = xv[i] * m[i];
                PtxVecTraits<T>::store128(X_drop_out + v * VEC, xd);
            }
        }
        for (int64_t idx = n_vec * VEC + tid_g; idx < N; idx += stride) {
            const int64_t v = idx / VEC;
            const int sub = static_cast<int>(idx - v * VEC);
            const uint32_t c0 = static_cast<uint32_t>(v);
            const uint32_t c1_b = static_cast<uint32_t>(static_cast<uint64_t>(v) >> 32) & 0x7FFFFFFFu;
            const uint4 r = ptx_philox4x32_10(c0, (sub >= 4) ? (c1_b | 0x80000000u) : c1_b, off_lo, off_hi, seed);
            const float m = (philox_lane_u32(r, sub & 3) >= thresh) ? inv_keep : 0.0f;
            if constexpr (HAS_DX) dX_base[idx] = PtxVecTraits<T>::from_f32(fmaf(PtxVecTraits<T>::to_f32(dX_lora[idx]), m, PtxVecTraits<T>::to_f32(dX_base[idx])));
            if constexpr (HAS_XD) X_drop_out[idx] = PtxVecTraits<T>::from_f32(PtxVecTraits<T>::to_f32(X_in[idx]) * m);
        }
    } else {
        for (int64_t idx = tid_g; idx < N; idx += stride) {
            const int64_t v = idx / VEC;
            const int sub = static_cast<int>(idx - v * VEC);
            const uint32_t c0 = static_cast<uint32_t>(v);
            const uint32_t c1_b = static_cast<uint32_t>(static_cast<uint64_t>(v) >> 32) & 0x7FFFFFFFu;
            const uint4 r = ptx_philox4x32_10(c0, (sub >= 4) ? (c1_b | 0x80000000u) : c1_b, off_lo, off_hi, seed);
            const float m = (philox_lane_u32(r, sub & 3) >= thresh) ? inv_keep : 0.0f;
            if constexpr (HAS_DX) dX_base[idx] = PtxVecTraits<T>::from_f32(fmaf(PtxVecTraits<T>::to_f32(dX_lora[idx]), m, PtxVecTraits<T>::to_f32(dX_base[idx])));
            if constexpr (HAS_XD) X_drop_out[idx] = PtxVecTraits<T>::from_f32(PtxVecTraits<T>::to_f32(X_in[idx]) * m);
        }
    }
}

// ============================================================================
// 1. Zero-Spill Persistent Vectorized RMSNorm & Fused Add+RMSNorm Kernels
// ============================================================================

template <typename T, bool HAS_W, bool MUL_FP32, bool FUSED_ADD, int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, BLOCK_THREADS <= 320 ? 2 : 1)
void rmsnorm_fwd_ptx_kernel(
    const T* __restrict__ X, const T* __restrict__ R, const T* __restrict__ W,
    T* __restrict__ Y, T* __restrict__ H_out, float* __restrict__ Rstd,
    int64_t M, int64_t D, float eps, float weight_offset, bool is_vec128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    __shared__ float smem_warp[NUM_WARPS];
    const float inv_D = 1.0f / static_cast<float>(D);
    const int tid = threadIdx.x;

    if (is_vec128 && D <= static_cast<int64_t>(BLOCK_THREADS * VEC)) {
        const int64_t n_vec = D / VEC;
        float w_buf[VEC];
        if (HAS_W && tid < n_vec) {
            PtxVecTraits<T>::load128(W + tid * VEC, w_buf);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                w_buf[i] += weight_offset;
                if (!MUL_FP32) w_buf[i] = PtxVecTraits<T>::round_t(w_buf[i]);
            }
        }
        for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
            const int64_t row_off = row * D;
            float x_buf[VEC];
            float sum_sq = 0.0f;
            if (tid < n_vec) {
                PtxVecTraits<T>::load128(X + row_off + tid * VEC, x_buf);
                if (FUSED_ADD) {
                    float r_buf[VEC];
                    PtxVecTraits<T>::load128(R + row_off + tid * VEC, r_buf);
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) x_buf[i] = PtxVecTraits<T>::round_t(x_buf[i] + r_buf[i]);
                    PtxVecTraits<T>::store128(H_out + row_off + tid * VEC, x_buf);
                }
                #pragma unroll
                for (int i = 0; i < VEC; ++i) sum_sq = fmaf(x_buf[i], x_buf[i], sum_sq);
            }
            float rstd = ptx_rsqrt_f32(block_reduce_sum_f32<NUM_WARPS>(sum_sq, smem_warp) * inv_D + eps);
            if (tid == 0) Rstd[row] = rstd;
            if (tid < n_vec) {
                float y_buf[VEC];
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float xh = x_buf[i] * rstd;
                    if (!MUL_FP32) xh = PtxVecTraits<T>::round_t(xh);
                    y_buf[i] = HAS_W ? (xh * w_buf[i]) : xh;
                }
                PtxVecTraits<T>::store128(Y + row_off + tid * VEC, y_buf);
            }
        }
        return;
    }

    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const int64_t row_off = row * D;
        float sum_sq = 0.0f;
        if (is_vec128) {
            const int64_t n_vec = D / VEC;
            for (int64_t v = tid; v < n_vec; v += BLOCK_THREADS) {
                float xv[VEC];
                PtxVecTraits<T>::load128(X + row_off + v * VEC, xv);
                if (FUSED_ADD) {
                    float rv[VEC];
                    PtxVecTraits<T>::load128(R + row_off + v * VEC, rv);
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) xv[i] = PtxVecTraits<T>::round_t(xv[i] + rv[i]);
                    PtxVecTraits<T>::store128(H_out + row_off + v * VEC, xv);
                }
                #pragma unroll
                for (int i = 0; i < VEC; ++i) sum_sq = fmaf(xv[i], xv[i], sum_sq);
            }
        } else {
            for (int64_t c = tid; c < D; c += BLOCK_THREADS) {
                float xv = PtxVecTraits<T>::to_f32(X[row_off + c]);
                if (FUSED_ADD) {
                    xv = PtxVecTraits<T>::round_t(xv + PtxVecTraits<T>::to_f32(R[row_off + c]));
                    H_out[row_off + c] = PtxVecTraits<T>::from_f32(xv);
                }
                sum_sq = fmaf(xv, xv, sum_sq);
            }
        }
        float rstd = ptx_rsqrt_f32(block_reduce_sum_f32<NUM_WARPS>(sum_sq, smem_warp) * inv_D + eps);
        if (tid == 0) Rstd[row] = rstd;

        const T* src_ptr = FUSED_ADD ? H_out : X;
        if (is_vec128) {
            const int64_t n_vec = D / VEC;
            for (int64_t v = tid; v < n_vec; v += BLOCK_THREADS) {
                float xv[VEC], yv[VEC];
                PtxVecTraits<T>::load128(src_ptr + row_off + v * VEC, xv);
                if (HAS_W) {
                    float wv[VEC];
                    PtxVecTraits<T>::load128(W + v * VEC, wv);
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) {
                        float xh = xv[i] * rstd;
                        float we = wv[i] + weight_offset;
                        if (!MUL_FP32) { xh = PtxVecTraits<T>::round_t(xh); we = PtxVecTraits<T>::round_t(we); }
                        yv[i] = xh * we;
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) yv[i] = xv[i] * rstd;
                }
                PtxVecTraits<T>::store128(Y + row_off + v * VEC, yv);
            }
        } else {
            for (int64_t c = tid; c < D; c += BLOCK_THREADS) {
                float xh = PtxVecTraits<T>::to_f32(src_ptr[row_off + c]) * rstd;
                float yv = xh;
                if (HAS_W) {
                    float we = PtxVecTraits<T>::to_f32(W[c]) + weight_offset;
                    if (!MUL_FP32) { xh = PtxVecTraits<T>::round_t(xh); we = PtxVecTraits<T>::round_t(we); }
                    yv = xh * we;
                }
                Y[row_off + c] = PtxVecTraits<T>::from_f32(yv);
            }
        }
    }
}

template <typename T, bool HAS_W, bool HAS_DH_RES, int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, BLOCK_THREADS <= 320 ? 2 : 1)
void rmsnorm_bwd_ptx_kernel(
    const T* __restrict__ dY, const T* __restrict__ dH_res, const T* __restrict__ X,
    const T* __restrict__ W, const float* __restrict__ Rstd,
    T* __restrict__ dX, float* __restrict__ dW_part, T* __restrict__ dW, int32_t* __restrict__ retire_ctr,
    int64_t M, int64_t D, float weight_offset, bool need_dw, bool is_vec128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    __shared__ float smem_warp[NUM_WARPS];
    __shared__ int smem_is_last;
    const float inv_D = 1.0f / static_cast<float>(D);
    const int tid = threadIdx.x;
    const int64_t cta_id = blockIdx.x;

    if (is_vec128 && D <= static_cast<int64_t>(BLOCK_THREADS * VEC)) {
        const int64_t n_vec = D / VEC;
        float w_buf[VEC], dw_acc[VEC];
        #pragma unroll
        for (int i = 0; i < VEC; ++i) dw_acc[i] = 0.0f;
        if (HAS_W && tid < n_vec) {
            PtxVecTraits<T>::load128(W + tid * VEC, w_buf);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) w_buf[i] += weight_offset;
        }
        for (int64_t row = cta_id; row < M; row += gridDim.x) {
            const int64_t row_off = row * D;
            const float rstd = Rstd[row];
            float x_buf[VEC], dy_buf[VEC];
            float dot_gx = 0.0f;
            if (tid < n_vec) {
                PtxVecTraits<T>::load128(X + row_off + tid * VEC, x_buf);
                PtxVecTraits<T>::load128(dY + row_off + tid * VEC, dy_buf);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float xh = x_buf[i] * rstd;
                    float g = HAS_W ? (dy_buf[i] * w_buf[i]) : dy_buf[i];
                    dot_gx = fmaf(g, xh, dot_gx);
                }
            }
            float c1 = block_reduce_sum_f32<NUM_WARPS>(dot_gx, smem_warp) * inv_D;
            if (tid < n_vec) {
                float dx_buf[VEC], dhr_buf[VEC];
                if (HAS_DH_RES) PtxVecTraits<T>::load128(dH_res + row_off + tid * VEC, dhr_buf);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float xh = x_buf[i] * rstd;
                    float g = HAS_W ? (dy_buf[i] * w_buf[i]) : dy_buf[i];
                    float dxv = rstd * fmaf(-xh, c1, g);
                    if (HAS_DH_RES) dxv += dhr_buf[i];
                    dx_buf[i] = dxv;
                    if (HAS_W && need_dw) dw_acc[i] = fmaf(dy_buf[i], xh, dw_acc[i]);
                }
                PtxVecTraits<T>::store128(dX + row_off + tid * VEC, dx_buf);
            }
        }
        if constexpr (HAS_W) {
            if (need_dw) {
                if (tid < n_vec) {
                    float* dst = dW_part + cta_id * D + tid * VEC;
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) dst[i] = dw_acc[i];
                }
                __syncthreads();
                __threadfence();
                if (tid == 0) {
                    int32_t prev = ptx_retire_cta_ticket(retire_ctr);
                    smem_is_last = (prev == static_cast<int32_t>(gridDim.x) - 1);
                    if (smem_is_last) *retire_ctr = 0;
                }
                __syncthreads();
                if (smem_is_last && tid < n_vec) {
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) dw_acc[i] = 0.0f;
                    for (int64_t b = 0; b < static_cast<int64_t>(gridDim.x); ++b) {
                        const float* src = dW_part + b * D + tid * VEC;
                        #pragma unroll
                        for (int i = 0; i < VEC; ++i) dw_acc[i] += __ldcg(src + i);
                    }
                    PtxVecTraits<T>::store128(dW + tid * VEC, dw_acc);
                }
            }
        }
        return;
    }

    if (HAS_W && need_dw) {
        float* part_row = dW_part + cta_id * D;
        for (int64_t c = tid; c < D; c += BLOCK_THREADS) part_row[c] = 0.0f;
        __syncthreads();
    }
    for (int64_t row = cta_id; row < M; row += gridDim.x) {
        const int64_t row_off = row * D;
        const float rstd = Rstd[row];
        float dot_gx = 0.0f;
        for (int64_t c = tid; c < D; c += BLOCK_THREADS) {
            float xh = PtxVecTraits<T>::to_f32(X[row_off + c]) * rstd;
            float dyv = PtxVecTraits<T>::to_f32(dY[row_off + c]);
            float g = HAS_W ? (dyv * (PtxVecTraits<T>::to_f32(W[c]) + weight_offset)) : dyv;
            dot_gx = fmaf(g, xh, dot_gx);
        }
        float c1 = block_reduce_sum_f32<NUM_WARPS>(dot_gx, smem_warp) * inv_D;
        float* part_row = dW_part + cta_id * D;
        for (int64_t c = tid; c < D; c += BLOCK_THREADS) {
            float xh = PtxVecTraits<T>::to_f32(X[row_off + c]) * rstd;
            float dyv = PtxVecTraits<T>::to_f32(dY[row_off + c]);
            float g = HAS_W ? (dyv * (PtxVecTraits<T>::to_f32(W[c]) + weight_offset)) : dyv;
            float val = rstd * fmaf(-xh, c1, g);
            if (HAS_DH_RES) val += PtxVecTraits<T>::to_f32(dH_res[row_off + c]);
            dX[row_off + c] = PtxVecTraits<T>::from_f32(val);
            if (HAS_W && need_dw) part_row[c] = fmaf(dyv, xh, part_row[c]);
        }
    }
    if constexpr (HAS_W) {
        if (need_dw) {
            __syncthreads();
            __threadfence();
            if (tid == 0) {
                int32_t prev = ptx_retire_cta_ticket(retire_ctr);
                smem_is_last = (prev == static_cast<int32_t>(gridDim.x) - 1);
                if (smem_is_last) *retire_ctr = 0;
            }
            __syncthreads();
            if (smem_is_last) {
                for (int64_t c = tid; c < D; c += BLOCK_THREADS) {
                    float acc = 0.0f;
                    for (int64_t b = 0; b < static_cast<int64_t>(gridDim.x); ++b) acc += __ldcg(dW_part + b * D + c);
                    dW[c] = PtxVecTraits<T>::from_f32(acc);
                }
            }
        }
    }
}

template <typename T, bool HAS_W, bool MUL_FP32, bool FUSED_ADD>
__global__ __launch_bounds__(128, 4)
void rmsnorm_fwd_warp_ptx_kernel(
    const T* __restrict__ X, const T* __restrict__ R, const T* __restrict__ W,
    T* __restrict__ Y, T* __restrict__ H_out, float* __restrict__ Rstd,
    int64_t M, int64_t D, float eps, float weight_offset
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t n_vec = D / VEC;
    const float inv_D = 1.0f / static_cast<float>(D);
    const int64_t warp_id = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_cta;
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * 4;
    float w_reg[VEC];
    if (HAS_W && lane < n_vec) {
        PtxVecTraits<T>::load128(W + lane * VEC, w_reg);
        #pragma unroll
        for (int i = 0; i < VEC; ++i) {
            w_reg[i] += weight_offset;
            if (!MUL_FP32) w_reg[i] = PtxVecTraits<T>::round_t(w_reg[i]);
        }
    }
    for (int64_t row = warp_id; row < M; row += total_warps) {
        const int64_t row_off = row * D;
        float x_reg[VEC];
        float sum_sq = 0.0f;
        if (lane < n_vec) {
            PtxVecTraits<T>::load128(X + row_off + lane * VEC, x_reg);
            if (FUSED_ADD) {
                float r_reg[VEC];
                PtxVecTraits<T>::load128(R + row_off + lane * VEC, r_reg);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) x_reg[i] = PtxVecTraits<T>::round_t(x_reg[i] + r_reg[i]);
                PtxVecTraits<T>::store128(H_out + row_off + lane * VEC, x_reg);
            }
            #pragma unroll
            for (int i = 0; i < VEC; ++i) sum_sq = fmaf(x_reg[i], x_reg[i], sum_sq);
        }
        float rstd = ptx_rsqrt_f32(warp_reduce_sum_f32(sum_sq) * inv_D + eps);
        if (lane == 0) Rstd[row] = rstd;
        if (lane < n_vec) {
            float y_reg[VEC];
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                float xh = x_reg[i] * rstd;
                if (!MUL_FP32) xh = PtxVecTraits<T>::round_t(xh);
                y_reg[i] = HAS_W ? (xh * w_reg[i]) : xh;
            }
            PtxVecTraits<T>::store128(Y + row_off + lane * VEC, y_reg);
        }
    }
}

template <typename T, bool HAS_W, bool HAS_DH_RES>
__global__ __launch_bounds__(128, 4)
void rmsnorm_bwd_warp_ptx_kernel(
    const T* __restrict__ dY, const T* __restrict__ dH_res, const T* __restrict__ X,
    const T* __restrict__ W, const float* __restrict__ Rstd,
    T* __restrict__ dX, float* __restrict__ dW_part, T* __restrict__ dW, int32_t* __restrict__ retire_ctr,
    int64_t M, int64_t D, float weight_offset, bool need_dw
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    __shared__ float smem_dw[4 * 256];
    __shared__ int smem_is_last;
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t n_vec = D / VEC;
    const float inv_D = 1.0f / static_cast<float>(D);
    const int64_t cta_id = blockIdx.x;
    const int64_t warp_id = cta_id * 4 + warp_in_cta;
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * 4;
    float w_reg[VEC], dw_acc[VEC];
    #pragma unroll
    for (int i = 0; i < VEC; ++i) dw_acc[i] = 0.0f;
    if (HAS_W && lane < n_vec) {
        PtxVecTraits<T>::load128(W + lane * VEC, w_reg);
        #pragma unroll
        for (int i = 0; i < VEC; ++i) w_reg[i] += weight_offset;
    }
    for (int64_t row = warp_id; row < M; row += total_warps) {
        const int64_t row_off = row * D;
        const float rstd = Rstd[row];
        float x_reg[VEC], dy_reg[VEC];
        float dot_gx = 0.0f;
        if (lane < n_vec) {
            PtxVecTraits<T>::load128(X + row_off + lane * VEC, x_reg);
            PtxVecTraits<T>::load128(dY + row_off + lane * VEC, dy_reg);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                float xh = x_reg[i] * rstd;
                float g = HAS_W ? (dy_reg[i] * w_reg[i]) : dy_reg[i];
                dot_gx = fmaf(g, xh, dot_gx);
            }
        }
        float c1 = warp_reduce_sum_f32(dot_gx) * inv_D;
        if (lane < n_vec) {
            float dx_reg[VEC], dhr_reg[VEC];
            if (HAS_DH_RES) PtxVecTraits<T>::load128(dH_res + row_off + lane * VEC, dhr_reg);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                float xh = x_reg[i] * rstd;
                float g = HAS_W ? (dy_reg[i] * w_reg[i]) : dy_reg[i];
                float dxv = rstd * fmaf(-xh, c1, g);
                if (HAS_DH_RES) dxv += dhr_reg[i];
                dx_reg[i] = dxv;
                if (HAS_W && need_dw) dw_acc[i] = fmaf(dy_reg[i], xh, dw_acc[i]);
            }
            PtxVecTraits<T>::store128(dX + row_off + lane * VEC, dx_reg);
        }
    }
    if constexpr (HAS_W) {
        if (need_dw) {
            if (lane < n_vec) {
                #pragma unroll
                for (int i = 0; i < VEC; ++i) smem_dw[warp_in_cta * 256 + lane * VEC + i] = dw_acc[i];
            }
            __syncthreads();
            for (int64_t col = threadIdx.x; col < D; col += 128) {
                dW_part[cta_id * D + col] =
                    smem_dw[col] + smem_dw[256 + col] + smem_dw[512 + col] + smem_dw[768 + col];
            }
            __syncthreads();
            __threadfence();
            if (threadIdx.x == 0) {
                int32_t prev = ptx_retire_cta_ticket(retire_ctr);
                smem_is_last = (prev == static_cast<int32_t>(gridDim.x) - 1);
                if (smem_is_last) *retire_ctr = 0;
            }
            __syncthreads();
            if (smem_is_last) {
                for (int64_t col = threadIdx.x; col < D; col += 128) {
                    float acc = 0.0f;
                    for (int64_t b = 0; b < static_cast<int64_t>(gridDim.x); ++b) acc += __ldcg(dW_part + b * D + col);
                    dW[col] = PtxVecTraits<T>::from_f32(acc);
                }
            }
        }
    }
}

// ============================================================================
// 2. Standalone Q+K RoPE & SwiGLU/GeGLU Kernels
// ============================================================================

template <typename T, bool IS_BWD>
__global__ __launch_bounds__(128, 4)
void rope_qk_ptx_kernel(
    const T* __restrict__ Q, const T* __restrict__ K, const T* __restrict__ Cos, const T* __restrict__ Sin,
    T* __restrict__ Q_out, T* __restrict__ K_out,
    int64_t B, int64_t S, int64_t H_q, int64_t H_kv, int64_t D, int64_t rot_dim,
    int64_t q_sb, int64_t q_ss, int64_t q_sh, int64_t k_sb, int64_t k_ss, int64_t k_sh,
    int64_t qo_sb, int64_t qo_ss, int64_t qo_sh, int64_t ko_sb, int64_t ko_ss, int64_t ko_sh,
    int64_t cs_sb, int64_t cs_ss, bool interleaved, bool cs_is_half
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t warps_per_grid = static_cast<int64_t>(gridDim.x) * 4;
    const int64_t total_q = B * S * H_q;
    const int64_t total_all = total_q + B * S * H_kv;
    const int64_t half_rot = rot_dim >> 1;

    for (int64_t wid = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_cta; wid < total_all; wid += warps_per_grid) {
        const bool is_q = (wid < total_q);
        const int64_t local_id = is_q ? wid : (wid - total_q);
        const int64_t H_cur = is_q ? H_q : H_kv;
        const int64_t h = local_id % H_cur;
        const int64_t bs = local_id / H_cur;
        const int64_t s = bs % S;
        const int64_t b = bs / S;
        const T* src = is_q ? (Q + b * q_sb + s * q_ss + h * q_sh) : (K + b * k_sb + s * k_ss + h * k_sh);
        T* dst = is_q ? (Q_out + b * qo_sb + s * qo_ss + h * qo_sh) : (K_out + b * ko_sb + s * ko_ss + h * ko_sh);
        const T* cos_row = Cos + b * cs_sb + s * cs_ss;
        const T* sin_row = Sin + b * cs_sb + s * cs_ss;
        for (int64_t j = lane; j < half_rot; j += 32) {
            const int64_t idx0 = interleaved ? (j << 1) : j;
            const int64_t idx1 = interleaved ? ((j << 1) + 1) : (j + half_rot);
            const int64_t cs_idx = cs_is_half ? j : idx0;
            float x0 = PtxVecTraits<T>::to_f32(src[idx0]);
            float x1 = PtxVecTraits<T>::to_f32(src[idx1]);
            float c = PtxVecTraits<T>::to_f32(cos_row[cs_idx]);
            float sn = PtxVecTraits<T>::to_f32(sin_row[cs_idx]);
            if constexpr (IS_BWD) {
                dst[idx0] = PtxVecTraits<T>::from_f32(x0 * c + x1 * sn);
                dst[idx1] = PtxVecTraits<T>::from_f32(-x0 * sn + x1 * c);
            } else {
                dst[idx0] = PtxVecTraits<T>::from_f32(x0 * c - x1 * sn);
                dst[idx1] = PtxVecTraits<T>::from_f32(x1 * c + x0 * sn);
            }
        }
        for (int64_t d = rot_dim + lane; d < D; d += 32) dst[d] = src[d];
    }
}

template <int ACT_KIND>
__device__ __forceinline__ float glu_fwd_s(float g, float u) {
    if constexpr (ACT_KIND == 0) return (g * ptx_fast_sigmoid_f32(g)) * u;
    float k = PTX_SQRT_2_OVER_PI * (g + PTX_GELU_K * g * g * g);
    return (0.5f * g * (1.0f + ptx_fast_tanh_f32(k))) * u;
}

template <int ACT_KIND>
__device__ __forceinline__ void glu_bwd_s(float dout, float g, float u, float& dg, float& du) {
    if constexpr (ACT_KIND == 0) {
        float s = ptx_fast_sigmoid_f32(g);
        float sg = g * s;
        dg = dout * u * (s * fmaf(g, 1.0f - s, 1.0f));
        du = dout * sg;
        return;
    }
    float g2 = g * g;
    float k = PTX_SQRT_2_OVER_PI * (g + PTX_GELU_K * g2 * g);
    float t = ptx_fast_tanh_f32(k);
    float dk = PTX_SQRT_2_OVER_PI * (1.0f + 3.0f * PTX_GELU_K * g2);
    dg = dout * u * (0.5f * (1.0f + t) + 0.5f * g * (1.0f - t * t) * dk);
    du = dout * (0.5f * g * (1.0f + t));
}

template <typename T, int ACT_KIND>
__global__ __launch_bounds__(256, 4)
void glu_act_fwd_ptx_kernel(const T* __restrict__ Gate, const T* __restrict__ Up, T* __restrict__ Out, int64_t N, bool is_vec128) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid_g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (is_vec128) {
        const int64_t n_vec = N / VEC;
        for (int64_t v = tid_g; v < n_vec; v += stride) {
            float gv[VEC], uv[VEC], ov[VEC];
            PtxVecTraits<T>::load128(Gate + v * VEC, gv);
            PtxVecTraits<T>::load128(Up + v * VEC, uv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) ov[i] = glu_fwd_s<ACT_KIND>(gv[i], uv[i]);
            PtxVecTraits<T>::store128(Out + v * VEC, ov);
        }
        for (int64_t idx = n_vec * VEC + tid_g; idx < N; idx += stride) {
            Out[idx] = PtxVecTraits<T>::from_f32(glu_fwd_s<ACT_KIND>(PtxVecTraits<T>::to_f32(Gate[idx]), PtxVecTraits<T>::to_f32(Up[idx])));
        }
    } else {
        for (int64_t idx = tid_g; idx < N; idx += stride) {
            Out[idx] = PtxVecTraits<T>::from_f32(glu_fwd_s<ACT_KIND>(PtxVecTraits<T>::to_f32(Gate[idx]), PtxVecTraits<T>::to_f32(Up[idx])));
        }
    }
}

template <typename T, int ACT_KIND>
__global__ __launch_bounds__(256, 4)
void glu_act_bwd_ptx_kernel(
    const T* __restrict__ dOut, const T* __restrict__ Gate, const T* __restrict__ Up,
    T* __restrict__ dGate, T* __restrict__ dUp, int64_t N, bool is_vec128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int64_t tid_g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (is_vec128) {
        const int64_t n_vec = N / VEC;
        for (int64_t v = tid_g; v < n_vec; v += stride) {
            float dov[VEC], gv[VEC], uv[VEC], dgv[VEC], duv[VEC];
            PtxVecTraits<T>::load128(dOut + v * VEC, dov);
            PtxVecTraits<T>::load128(Gate + v * VEC, gv);
            PtxVecTraits<T>::load128(Up + v * VEC, uv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) glu_bwd_s<ACT_KIND>(dov[i], gv[i], uv[i], dgv[i], duv[i]);
            PtxVecTraits<T>::store128(dGate + v * VEC, dgv);
            PtxVecTraits<T>::store128(dUp + v * VEC, duv);
        }
        for (int64_t idx = n_vec * VEC + tid_g; idx < N; idx += stride) {
            float dg, du;
            glu_bwd_s<ACT_KIND>(PtxVecTraits<T>::to_f32(dOut[idx]), PtxVecTraits<T>::to_f32(Gate[idx]), PtxVecTraits<T>::to_f32(Up[idx]), dg, du);
            dGate[idx] = PtxVecTraits<T>::from_f32(dg);
            dUp[idx] = PtxVecTraits<T>::from_f32(du);
        }
    } else {
        for (int64_t idx = tid_g; idx < N; idx += stride) {
            float dg, du;
            glu_bwd_s<ACT_KIND>(PtxVecTraits<T>::to_f32(dOut[idx]), PtxVecTraits<T>::to_f32(Gate[idx]), PtxVecTraits<T>::to_f32(Up[idx]), dg, du);
            dGate[idx] = PtxVecTraits<T>::from_f32(dg);
            dUp[idx] = PtxVecTraits<T>::from_f32(du);
        }
    }
}

// ============================================================================
// 3. L2-Pinned Base-2 Online-Softmax Softcap CE + In-Kernel Argmax Accuracy
// ============================================================================

template <typename T, bool HAS_SOFTCAP, bool HAS_LOGIT_SCALE, bool WRITE_GRAD>
__global__ __launch_bounds__(1024, 1)
void rowwise_softcap_ce_inplace_ptx_kernel(
    T* __restrict__ Logits,
    const int64_t* __restrict__ Labels,
    float* __restrict__ Loss_out,
    float* __restrict__ Correct_out,
    int64_t n_rows,
    int64_t vocab_size,
    int64_t stride_logits_row,
    int64_t ignore_index,
    float softcap,
    float inv_softcap,
    float logit_scale
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    constexpr int BLOCK_THREADS = 1024;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    __shared__ float smem_val[NUM_WARPS];
    __shared__ int64_t smem_idx[NUM_WARPS];

    const int tid = threadIdx.x;
    const float scale_log2 = HAS_LOGIT_SCALE ? (logit_scale * PTX_LOG2E) : PTX_LOG2E;
    const float softcap_log2 = softcap * PTX_LOG2E;

    for (int64_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
        T* row_ptr = Logits + row * stride_logits_row;
        const int64_t target = Labels[row];
        const bool is_ignored = (target == ignore_index) || (target < 0) || (target >= vocab_size);
        const bool row_vec_ok = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
        const int64_t n_vec = row_vec_ok ? (vocab_size / VEC) : 0;
        const int64_t tail_start = n_vec * VEC;

        if (is_ignored) {
            if (tid == 0) {
                Loss_out[row] = 0.0f;
                Correct_out[row] = 0.0f;
            }
            if constexpr (WRITE_GRAD) {
                float zeros[VEC];
                #pragma unroll
                for (int i = 0; i < VEC; ++i) zeros[i] = 0.0f;
                for (int64_t v = tid; v < n_vec; v += BLOCK_THREADS) PtxVecTraits<T>::store128(row_ptr + v * VEC, zeros);
                for (int64_t c = tail_start + tid; c < vocab_size; c += BLOCK_THREADS) row_ptr[c] = PtxVecTraits<T>::from_f32(0.0f);
            }
            continue;
        }

        float m_t = -INFINITY;
        int64_t argmax_t = 0;
        float l_t = 0.0f;

        for (int64_t v = tid; v < n_vec; v += BLOCK_THREADS) {
            float xv[VEC];
            const int64_t base_c = v * VEC;
            PtxVecTraits<T>::load128(row_ptr + base_c, xv);
            float vec_max = -INFINITY;
            int64_t vec_idx = base_c;
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                float z2;
                if constexpr (HAS_SOFTCAP) {
                    float x = HAS_LOGIT_SCALE ? (xv[i] * logit_scale) : xv[i];
                    z2 = softcap_log2 * ptx_fast_tanh_f32(x * inv_softcap);
                } else {
                    z2 = xv[i] * scale_log2;
                }
                xv[i] = z2;
                if (z2 > vec_max) {
                    vec_max = z2;
                    vec_idx = base_c + i;
                }
            }
            if (vec_max > m_t || (vec_max == m_t && vec_idx < argmax_t)) {
                if (vec_max > m_t) {
                    l_t = (m_t == -INFINITY) ? 0.0f : (l_t * ptx_ex2_f32(m_t - vec_max));
                    m_t = vec_max;
                }
                argmax_t = vec_idx;
            }
            #pragma unroll
            for (int i = 0; i < VEC; ++i) l_t += ptx_ex2_f32(xv[i] - m_t);
        }
        for (int64_t c = tail_start + tid; c < vocab_size; c += BLOCK_THREADS) {
            float x = PtxVecTraits<T>::to_f32(row_ptr[c]);
            float z2;
            if constexpr (HAS_SOFTCAP) {
                if (HAS_LOGIT_SCALE) x *= logit_scale;
                z2 = softcap_log2 * ptx_fast_tanh_f32(x * inv_softcap);
            } else {
                z2 = x * scale_log2;
            }
            if (z2 > m_t || (z2 == m_t && c < argmax_t)) {
                if (z2 > m_t) {
                    l_t = (m_t == -INFINITY) ? 1.0f : (l_t * ptx_ex2_f32(m_t - z2) + 1.0f);
                    m_t = z2;
                } else {
                    l_t += 1.0f;
                }
                argmax_t = c;
            } else if (m_t > -INFINITY) {
                l_t += ptx_ex2_f32(z2 - m_t);
            }
        }

        int64_t argmax_row = argmax_t;
        const float m_row = block_reduce_argmax_f32<NUM_WARPS>(m_t, argmax_row, smem_val, smem_idx);
        const float l_scaled = (m_t > -INFINITY && m_row > -INFINITY) ? (l_t * ptx_ex2_f32(m_t - m_row)) : 0.0f;
        const float l_row = block_reduce_sum_f32<NUM_WARPS>(l_scaled, smem_val);
        const float lse_log2 = m_row + ptx_lg2_f32(l_row);

        if (tid == 0) {
            float x_t = PtxVecTraits<T>::to_f32(row_ptr[target]);
            float z_y_log2;
            if constexpr (HAS_SOFTCAP) {
                if (HAS_LOGIT_SCALE) x_t *= logit_scale;
                z_y_log2 = softcap_log2 * ptx_fast_tanh_f32(x_t * inv_softcap);
            } else {
                z_y_log2 = x_t * scale_log2;
            }
            Loss_out[row] = (lse_log2 - z_y_log2) * PTX_LN2;
            Correct_out[row] = (argmax_row == target) ? 1.0f : 0.0f;
        }

        if constexpr (WRITE_GRAD) {
            __syncthreads();
            for (int64_t v = tid; v < n_vec; v += BLOCK_THREADS) {
                float xv[VEC], dxv[VEC];
                const int64_t base_c = v * VEC;
                PtxVecTraits<T>::load128(row_ptr + base_c, xv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float is_tgt = ((base_c + i) == target) ? 1.0f : 0.0f;
                    float dx;
                    if constexpr (HAS_SOFTCAP) {
                        float x = HAS_LOGIT_SCALE ? (xv[i] * logit_scale) : xv[i];
                        float t = ptx_fast_tanh_f32(x * inv_softcap);
                        float p = ptx_ex2_f32(fmaf(softcap_log2, t, -lse_log2));
                        dx = (p - is_tgt) * fmaf(-t, t, 1.0f);
                    } else {
                        float p = ptx_ex2_f32(fmaf(xv[i], scale_log2, -lse_log2));
                        dx = p - is_tgt;
                    }
                    if constexpr (HAS_LOGIT_SCALE) dx *= logit_scale;
                    dxv[i] = dx;
                }
                PtxVecTraits<T>::store128(row_ptr + base_c, dxv);
            }
            for (int64_t c = tail_start + tid; c < vocab_size; c += BLOCK_THREADS) {
                float x = PtxVecTraits<T>::to_f32(row_ptr[c]);
                float is_tgt = (c == target) ? 1.0f : 0.0f;
                float dx;
                if constexpr (HAS_SOFTCAP) {
                    if (HAS_LOGIT_SCALE) x *= logit_scale;
                    float t = ptx_fast_tanh_f32(x * inv_softcap);
                    float p = ptx_ex2_f32(fmaf(softcap_log2, t, -lse_log2));
                    dx = (p - is_tgt) * fmaf(-t, t, 1.0f);
                } else {
                    float p = ptx_ex2_f32(fmaf(x, scale_log2, -lse_log2));
                    dx = p - is_tgt;
                }
                if constexpr (HAS_LOGIT_SCALE) dx *= logit_scale;
                row_ptr[c] = PtxVecTraits<T>::from_f32(dx);
            }
        }
    }
}

// ============================================================================
// 4. Row-Strided Zero-Div Packed SwiGLU Fwd & Bwd+Recompute-H Kernels
// ============================================================================

template <typename T>
__global__ __launch_bounds__(256, 4)
void packed_swiglu_fwd_ptx_kernel(const T* __restrict__ GateUp, T* __restrict__ Out, int64_t M, int64_t I, bool is_vec128) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int64_t stride_gu = I << 1;
    if (is_vec128) {
        const int64_t n_vec_i = I / VEC;
        for (int64_t row = static_cast<int64_t>(blockIdx.x); row < M; row += static_cast<int64_t>(gridDim.x)) {
            const T* row_gu = GateUp + row * stride_gu;
            T* row_out = Out + row * I;
            for (int64_t col_v = static_cast<int64_t>(threadIdx.x); col_v < n_vec_i; col_v += blockDim.x) {
                const int64_t col = col_v * VEC;
                float gv[VEC], uv[VEC], ov[VEC];
                PtxVecTraits<T>::load128(row_gu + col, gv);
                PtxVecTraits<T>::load128(row_gu + I + col, uv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) ov[i] = (gv[i] * ptx_fast_sigmoid_f32(gv[i])) * uv[i];
                PtxVecTraits<T>::store128(row_out + col, ov);
            }
        }
    } else {
        for (int64_t row = static_cast<int64_t>(blockIdx.x); row < M; row += static_cast<int64_t>(gridDim.x)) {
            const T* row_gu = GateUp + row * stride_gu;
            T* row_out = Out + row * I;
            for (int64_t col = static_cast<int64_t>(threadIdx.x); col < I; col += blockDim.x) {
                float g = PtxVecTraits<T>::to_f32(row_gu[col]);
                float u = PtxVecTraits<T>::to_f32(row_gu[I + col]);
                row_out[col] = PtxVecTraits<T>::from_f32((g * ptx_fast_sigmoid_f32(g)) * u);
            }
        }
    }
}

template <typename T, bool NEED_H>
__global__ __launch_bounds__(256, 4)
void packed_swiglu_bwd_recompute_ptx_kernel(
    const T* __restrict__ dH, const T* __restrict__ GateUp, T* __restrict__ dGateUp, T* __restrict__ H_recomp,
    int64_t M, int64_t I, bool is_vec128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int64_t stride_gu = I << 1;
    if (is_vec128) {
        const int64_t n_vec_i = I / VEC;
        for (int64_t row = static_cast<int64_t>(blockIdx.x); row < M; row += static_cast<int64_t>(gridDim.x)) {
            const T* row_dh = dH + row * I;
            const T* row_gu = GateUp + row * stride_gu;
            T* row_dgu = dGateUp + row * stride_gu;
            T* row_hr = NEED_H ? (H_recomp + row * I) : nullptr;
            for (int64_t col_v = static_cast<int64_t>(threadIdx.x); col_v < n_vec_i; col_v += blockDim.x) {
                const int64_t col = col_v * VEC;
                float dhv[VEC], gv[VEC], uv[VEC], dgv[VEC], duv[VEC], hv[VEC];
                PtxVecTraits<T>::load128(row_dh + col, dhv);
                PtxVecTraits<T>::load128(row_gu + col, gv);
                PtxVecTraits<T>::load128(row_gu + I + col, uv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float g = gv[i], u = uv[i], dh = dhv[i];
                    float s = ptx_fast_sigmoid_f32(g);
                    float sg = g * s;
                    if constexpr (NEED_H) hv[i] = sg * u;
                    dgv[i] = dh * u * (s * fmaf(g, 1.0f - s, 1.0f));
                    duv[i] = dh * sg;
                }
                PtxVecTraits<T>::store128(row_dgu + col, dgv);
                PtxVecTraits<T>::store128(row_dgu + I + col, duv);
                if constexpr (NEED_H) PtxVecTraits<T>::store128(row_hr + col, hv);
            }
        }
    } else {
        for (int64_t row = static_cast<int64_t>(blockIdx.x); row < M; row += static_cast<int64_t>(gridDim.x)) {
            const T* row_dh = dH + row * I;
            const T* row_gu = GateUp + row * stride_gu;
            T* row_dgu = dGateUp + row * stride_gu;
            T* row_hr = NEED_H ? (H_recomp + row * I) : nullptr;
            for (int64_t col = static_cast<int64_t>(threadIdx.x); col < I; col += blockDim.x) {
                float dh = PtxVecTraits<T>::to_f32(row_dh[col]);
                float g = PtxVecTraits<T>::to_f32(row_gu[col]);
                float u = PtxVecTraits<T>::to_f32(row_gu[I + col]);
                float s = ptx_fast_sigmoid_f32(g);
                float sg = g * s;
                if constexpr (NEED_H) row_hr[col] = PtxVecTraits<T>::from_f32(sg * u);
                row_dgu[col] = PtxVecTraits<T>::from_f32(dh * u * (s * fmaf(g, 1.0f - s, 1.0f)));
                row_dgu[I + col] = PtxVecTraits<T>::from_f32(dh * sg);
            }
        }
    }
}

// ============================================================================
// 5. Fused QKV Split + QK-RMSNorm + RoPE -> Contiguous BSHD (HD=128 Fast Path)
// ============================================================================

template <typename T, bool HAS_QW, bool HAS_KW, bool MUL_FP32>
__global__ __launch_bounds__(128, 4)
void qkv_qknorm_rope_bshd_fwd_hd128_ptx_kernel(
    const T* __restrict__ QKV, const T* __restrict__ Qw, const T* __restrict__ Kw,
    const T* __restrict__ Cos, const T* __restrict__ Sin,
    T* __restrict__ Q_out, T* __restrict__ K_out, T* __restrict__ V_out,
    float* __restrict__ Rstd_q, float* __restrict__ Rstd_k,
    int64_t B, int64_t S, int64_t H_q, int64_t H_kv,
    int hq_shift, int hkv_shift, int s_shift,
    int64_t cs_sb, int64_t cs_ss, float eps, float weight_offset, bool cs_is_half
) {
    constexpr int64_t D = 128;
    constexpr int64_t HALF = 64;
    constexpr float INV_D = 1.0f / 128.0f;
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t warps_per_grid = static_cast<int64_t>(gridDim.x) * 4;
    const int64_t total_q = B * S * H_q;
    const int64_t total_qk = total_q + B * S * H_kv;
    const int64_t total_all = total_qk + B * S * H_kv;
    const int64_t qkv_stride = (H_q + 2 * H_kv) * D;
    const int i0 = lane << 1;
    const int j0 = HALF + i0;

    float qw0 = 1.0f, qw1 = 1.0f, qw2 = 1.0f, qw3 = 1.0f;
    if constexpr (HAS_QW) {
        float2 p0 = PtxPairIO<T>::load2(Qw + i0), p1 = PtxPairIO<T>::load2(Qw + j0);
        qw0 = p0.x + weight_offset; qw1 = p0.y + weight_offset;
        qw2 = p1.x + weight_offset; qw3 = p1.y + weight_offset;
        if constexpr (!MUL_FP32) {
            qw0 = PtxVecTraits<T>::round_t(qw0); qw1 = PtxVecTraits<T>::round_t(qw1);
            qw2 = PtxVecTraits<T>::round_t(qw2); qw3 = PtxVecTraits<T>::round_t(qw3);
        }
    }
    float kw0 = 1.0f, kw1 = 1.0f, kw2 = 1.0f, kw3 = 1.0f;
    if constexpr (HAS_KW) {
        float2 p0 = PtxPairIO<T>::load2(Kw + i0), p1 = PtxPairIO<T>::load2(Kw + j0);
        kw0 = p0.x + weight_offset; kw1 = p0.y + weight_offset;
        kw2 = p1.x + weight_offset; kw3 = p1.y + weight_offset;
        if constexpr (!MUL_FP32) {
            kw0 = PtxVecTraits<T>::round_t(kw0); kw1 = PtxVecTraits<T>::round_t(kw1);
            kw2 = PtxVecTraits<T>::round_t(kw2); kw3 = PtxVecTraits<T>::round_t(kw3);
        }
    }

    for (int64_t wid = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_cta; wid < total_all; wid += warps_per_grid) {
        if (wid >= total_qk) {
            const int64_t vid = wid - total_qk;
            int64_t bs, h;
            fast_divmod_i64(vid, H_kv, hkv_shift, bs, h);
            const T* src = QKV + bs * qkv_stride + (H_q + H_kv + h) * D;
            T* dst = V_out + vid * D;
            constexpr int n_vec = D / VEC;
            if (lane < n_vec) ptx_stg128(dst + lane * VEC, ptx_ldg128(src + lane * VEC));
            continue;
        }
        const bool is_q = (wid < total_q);
        const int64_t local_id = is_q ? wid : (wid - total_q);
        int64_t bs, h, b, s;
        fast_divmod_i64(local_id, is_q ? H_q : H_kv, is_q ? hq_shift : hkv_shift, bs, h);
        fast_divmod_i64(bs, S, s_shift, b, s);

        const T* src = QKV + bs * qkv_stride + (is_q ? h : (H_q + h)) * D;
        T* dst = is_q ? (Q_out + local_id * D) : (K_out + local_id * D);
        float2 xp0 = PtxPairIO<T>::load2(src + i0), xp1 = PtxPairIO<T>::load2(src + j0);
        float x0 = xp0.x, x1 = xp0.y, x2 = xp1.x, x3 = xp1.y;

        if (is_q ? HAS_QW : HAS_KW) {
            float sum_sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
            float rstd = ptx_rsqrt_f32(warp_reduce_sum_f32(sum_sq) * INV_D + eps);
            if (lane == 0) { if (is_q) Rstd_q[local_id] = rstd; else Rstd_k[local_id] = rstd; }
            float xh0 = x0 * rstd, xh1 = x1 * rstd, xh2 = x2 * rstd, xh3 = x3 * rstd;
            if constexpr (!MUL_FP32) {
                xh0 = PtxVecTraits<T>::round_t(xh0); xh1 = PtxVecTraits<T>::round_t(xh1);
                xh2 = PtxVecTraits<T>::round_t(xh2); xh3 = PtxVecTraits<T>::round_t(xh3);
            }
            x0 = xh0 * (is_q ? qw0 : kw0); x1 = xh1 * (is_q ? qw1 : kw1);
            x2 = xh2 * (is_q ? qw2 : kw2); x3 = xh3 * (is_q ? qw3 : kw3);
            if constexpr (!MUL_FP32) {
                x0 = PtxVecTraits<T>::round_t(x0); x1 = PtxVecTraits<T>::round_t(x1);
                x2 = PtxVecTraits<T>::round_t(x2); x3 = PtxVecTraits<T>::round_t(x3);
            }
        } else if (lane == 0) {
            if (is_q) Rstd_q[local_id] = 1.0f; else Rstd_k[local_id] = 1.0f;
        }

        const T* cos_row = Cos + b * cs_sb + s * cs_ss;
        const T* sin_row = Sin + b * cs_sb + s * cs_ss;
        float2 cp0 = PtxPairIO<T>::load2(cos_row + i0), sp0 = PtxPairIO<T>::load2(sin_row + i0);
        float2 cp1 = cs_is_half ? cp0 : PtxPairIO<T>::load2(cos_row + j0);
        float2 sp1 = cs_is_half ? sp0 : PtxPairIO<T>::load2(sin_row + j0);
        PtxPairIO<T>::store2(dst + i0, fmaf(x0, cp0.x, -x2 * sp0.x), fmaf(x1, cp0.y, -x3 * sp0.y));
        PtxPairIO<T>::store2(dst + j0, fmaf(x2, cp1.x, x0 * sp1.x), fmaf(x3, cp1.y, x1 * sp1.y));
    }
}

template <typename T, bool HAS_QW, bool HAS_KW>
__global__ __launch_bounds__(128, 4)
void qkv_qknorm_rope_bshd_bwd_hd128_ptx_kernel(
    const T* __restrict__ dQ_out, const T* __restrict__ dK_out, const T* __restrict__ dV_out,
    const T* __restrict__ QKV, const T* __restrict__ Qw, const T* __restrict__ Kw,
    const float* __restrict__ Rstd_q, const float* __restrict__ Rstd_k,
    const T* __restrict__ Cos, const T* __restrict__ Sin,
    T* __restrict__ dQKV, float* __restrict__ dWq_part, float* __restrict__ dWk_part,
    T* __restrict__ dWq, T* __restrict__ dWk, int32_t* __restrict__ retire_ctrs,
    int64_t B, int64_t S, int64_t H_q, int64_t H_kv,
    int hq_shift, int hkv_shift, int s_shift,
    int64_t cs_sb, int64_t cs_ss, int64_t n_q_ctas, int64_t n_k_ctas, int64_t n_v_ctas,
    float weight_offset, bool need_dwq, bool need_dwk, bool cs_is_half
) {
    constexpr int64_t D = 128;
    constexpr int64_t HALF = 64;
    constexpr float INV_D = 1.0f / 128.0f;
    constexpr int VEC = PtxVecTraits<T>::VEC;
    __shared__ float smem_dw[4 * 128];
    __shared__ int smem_is_last;
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tid = threadIdx.x;
    const int64_t qkv_stride = (H_q + 2 * H_kv) * D;

    if (blockIdx.x >= n_q_ctas + n_k_ctas) {
        const int64_t local_cta = blockIdx.x - (n_q_ctas + n_k_ctas);
        const int64_t total_v = B * S * H_kv;
        constexpr int n_vec = D / VEC;
        for (int64_t vid = local_cta * 4 + warp_in_cta; vid < total_v; vid += n_v_ctas * 4) {
            int64_t bs, h;
            fast_divmod_i64(vid, H_kv, hkv_shift, bs, h);
            const T* src = dV_out + vid * D;
            T* dst = dQKV + bs * qkv_stride + (H_q + H_kv + h) * D;
            if (lane < n_vec) ptx_stg128(dst + lane * VEC, ptx_ldg128(src + lane * VEC));
        }
        return;
    }

    const bool is_q = (blockIdx.x < n_q_ctas);
    const int64_t local_cta = is_q ? blockIdx.x : (blockIdx.x - n_q_ctas);
    const int64_t local_grid = is_q ? n_q_ctas : n_k_ctas;
    const int64_t H_cur = is_q ? H_q : H_kv;
    const int h_shift = is_q ? hq_shift : hkv_shift;
    const int64_t total_heads = B * S * H_cur;
    const bool has_w = is_q ? HAS_QW : HAS_KW;
    const bool need_dw = is_q ? (HAS_QW && need_dwq) : (HAS_KW && need_dwk);
    const T* w_ptr = is_q ? Qw : Kw;
    const int i0 = lane << 1;
    const int j0 = HALF + i0;

    float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f, w3 = 1.0f;
    if (has_w) {
        float2 wp0 = PtxPairIO<T>::load2(w_ptr + i0), wp1 = PtxPairIO<T>::load2(w_ptr + j0);
        w0 = wp0.x + weight_offset; w1 = wp0.y + weight_offset;
        w2 = wp1.x + weight_offset; w3 = wp1.y + weight_offset;
    }

    float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;
    for (int64_t wid = local_cta * 4 + warp_in_cta; wid < total_heads; wid += local_grid * 4) {
        int64_t bs, h, b, s;
        fast_divmod_i64(wid, H_cur, h_shift, bs, h);
        fast_divmod_i64(bs, S, s_shift, b, s);

        const T* dy_src = is_q ? (dQ_out + wid * D) : (dK_out + wid * D);
        const T* x_src = QKV + bs * qkv_stride + (is_q ? h : (H_q + h)) * D;
        T* dx_dst = dQKV + bs * qkv_stride + (is_q ? h : (H_q + h)) * D;
        const T* cos_row = Cos + b * cs_sb + s * cs_ss;
        const T* sin_row = Sin + b * cs_sb + s * cs_ss;

        float2 dyp0 = PtxPairIO<T>::load2(dy_src + i0), dyp1 = PtxPairIO<T>::load2(dy_src + j0);
        float2 cp0 = PtxPairIO<T>::load2(cos_row + i0), sp0 = PtxPairIO<T>::load2(sin_row + i0);
        float2 cp1 = cs_is_half ? cp0 : PtxPairIO<T>::load2(cos_row + j0);
        float2 sp1 = cs_is_half ? sp0 : PtxPairIO<T>::load2(sin_row + j0);

        float u0 = fmaf(dyp0.x, cp0.x, dyp1.x * sp1.x);
        float u1 = fmaf(dyp0.y, cp0.y, dyp1.y * sp1.y);
        float u2 = fmaf(dyp1.x, cp1.x, -dyp0.x * sp0.x);
        float u3 = fmaf(dyp1.y, cp1.y, -dyp0.y * sp0.y);

        if (!has_w) {
            PtxPairIO<T>::store2(dx_dst + i0, u0, u1);
            PtxPairIO<T>::store2(dx_dst + j0, u2, u3);
            continue;
        }

        const float rstd = is_q ? Rstd_q[wid] : Rstd_k[wid];
        float2 xp0 = PtxPairIO<T>::load2(x_src + i0), xp1 = PtxPairIO<T>::load2(x_src + j0);
        float xh0 = xp0.x * rstd, xh1 = xp0.y * rstd, xh2 = xp1.x * rstd, xh3 = xp1.y * rstd;
        float uw0 = u0 * w0, uw1 = u1 * w1, uw2 = u2 * w2, uw3 = u3 * w3;
        float k_dot = warp_reduce_sum_f32(fmaf(uw0, xh0, fmaf(uw1, xh1, fmaf(uw2, xh2, uw3 * xh3)))) * INV_D;

        PtxPairIO<T>::store2(dx_dst + i0, rstd * fmaf(-xh0, k_dot, uw0), rstd * fmaf(-xh1, k_dot, uw1));
        PtxPairIO<T>::store2(dx_dst + j0, rstd * fmaf(-xh2, k_dot, uw2), rstd * fmaf(-xh3, k_dot, uw3));
        if (need_dw) {
            dw0 = fmaf(u0, xh0, dw0); dw1 = fmaf(u1, xh1, dw1);
            dw2 = fmaf(u2, xh2, dw2); dw3 = fmaf(u3, xh3, dw3);
        }
    }

    if (need_dw) {
        float* my_dw = smem_dw + warp_in_cta * 128;
        my_dw[i0] = dw0; my_dw[i0 + 1] = dw1; my_dw[j0] = dw2; my_dw[j0 + 1] = dw3;
        __syncthreads();
        float* base_part = is_q ? dWq_part : dWk_part;
        base_part[local_cta * 128 + tid] = smem_dw[tid] + smem_dw[128 + tid] + smem_dw[256 + tid] + smem_dw[384 + tid];
        __syncthreads();
        __threadfence();
        if (tid == 0) {
            int32_t* ctr = retire_ctrs + (is_q ? 0 : 1);
            int32_t prev = ptx_retire_cta_ticket(ctr);
            smem_is_last = (prev == static_cast<int32_t>(local_grid) - 1);
            if (smem_is_last) *ctr = 0;
        }
        __syncthreads();
        if (smem_is_last) {
            float acc = 0.0f;
            for (int64_t b = 0; b < local_grid; ++b) acc += __ldcg(base_part + b * 128 + tid);
            T* dw_dst = is_q ? dWq : dWk;
            dw_dst[tid] = PtxVecTraits<T>::from_f32(acc);
        }
    }
}

template <typename T>
__global__ __launch_bounds__(128, 4)
void qkv_qknorm_rope_bshd_fwd_generic_ptx_kernel(
    const T* __restrict__ QKV, const T* __restrict__ Qw, const T* __restrict__ Kw,
    const T* __restrict__ Cos, const T* __restrict__ Sin,
    T* __restrict__ Q_out, T* __restrict__ K_out, T* __restrict__ V_out,
    float* __restrict__ Rstd_q, float* __restrict__ Rstd_k,
    int64_t B, int64_t S, int64_t H_q, int64_t H_kv, int64_t D,
    int64_t cs_sb, int64_t cs_ss, float eps, float weight_offset,
    bool has_qw, bool has_kw, bool mul_in_fp32, bool cs_is_half
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t warps_per_grid = static_cast<int64_t>(gridDim.x) * 4;
    const int64_t total_q = B * S * H_q;
    const int64_t total_qk = total_q + B * S * H_kv;
    const int64_t total_all = total_qk + B * S * H_kv;
    const int64_t qkv_stride = (H_q + 2 * H_kv) * D;
    const int64_t half = D >> 1;
    const float inv_D = 1.0f / static_cast<float>(D);

    for (int64_t wid = static_cast<int64_t>(blockIdx.x) * 4 + warp_in_cta; wid < total_all; wid += warps_per_grid) {
        if (wid >= total_qk) {
            const int64_t vid = wid - total_qk;
            const int64_t h = vid % H_kv, bs = vid / H_kv;
            const T* src = QKV + bs * qkv_stride + (H_q + H_kv + h) * D;
            T* dst = V_out + vid * D;
            for (int64_t d = lane; d < D; d += 32) dst[d] = src[d];
            continue;
        }
        const bool is_q = (wid < total_q);
        const int64_t local_id = is_q ? wid : (wid - total_q);
        const int64_t H_cur = is_q ? H_q : H_kv;
        const int64_t h = local_id % H_cur, bs = local_id / H_cur, s = bs % S, b = bs / S;
        const T* src = QKV + bs * qkv_stride + (is_q ? h : (H_q + h)) * D;
        T* dst = is_q ? (Q_out + local_id * D) : (K_out + local_id * D);
        const T* w_ptr = is_q ? Qw : Kw;
        const bool has_w = is_q ? has_qw : has_kw;
        float rstd = 1.0f;
        if (has_w) {
            float sum_sq = 0.0f;
            for (int64_t d = lane; d < D; d += 32) {
                float xv = PtxVecTraits<T>::to_f32(src[d]);
                sum_sq = fmaf(xv, xv, sum_sq);
            }
            rstd = ptx_rsqrt_f32(warp_reduce_sum_f32(sum_sq) * inv_D + eps);
            if (lane == 0) { if (is_q) Rstd_q[local_id] = rstd; else Rstd_k[local_id] = rstd; }
        } else if (lane == 0) {
            if (is_q) Rstd_q[local_id] = 1.0f; else Rstd_k[local_id] = 1.0f;
        }
        const T* cos_row = Cos + b * cs_sb + s * cs_ss;
        const T* sin_row = Sin + b * cs_sb + s * cs_ss;
        for (int64_t j = lane; j < half; j += 32) {
            const int64_t j2 = j + half, cj2 = cs_is_half ? j : j2;
            float x0 = PtxVecTraits<T>::to_f32(src[j]), x1 = PtxVecTraits<T>::to_f32(src[j2]);
            if (has_w) {
                float xh0 = x0 * rstd, xh1 = x1 * rstd;
                float w0 = PtxVecTraits<T>::to_f32(w_ptr[j]) + weight_offset;
                float w1 = PtxVecTraits<T>::to_f32(w_ptr[j2]) + weight_offset;
                if (!mul_in_fp32) {
                    xh0 = PtxVecTraits<T>::round_t(xh0); xh1 = PtxVecTraits<T>::round_t(xh1);
                    w0 = PtxVecTraits<T>::round_t(w0); w1 = PtxVecTraits<T>::round_t(w1);
                }
                x0 = xh0 * w0; x1 = xh1 * w1;
                if (!mul_in_fp32) { x0 = PtxVecTraits<T>::round_t(x0); x1 = PtxVecTraits<T>::round_t(x1); }
            }
            float c0 = PtxVecTraits<T>::to_f32(cos_row[j]), s0 = PtxVecTraits<T>::to_f32(sin_row[j]);
            float c1 = PtxVecTraits<T>::to_f32(cos_row[cj2]), s1 = PtxVecTraits<T>::to_f32(sin_row[cj2]);
            dst[j] = PtxVecTraits<T>::from_f32(x0 * c0 - x1 * s0);
            dst[j2] = PtxVecTraits<T>::from_f32(x1 * c1 + x0 * s1);
        }
    }
}

template <typename T>
__global__ __launch_bounds__(128, 2)
void qkv_qknorm_rope_bshd_bwd_generic_ptx_kernel(
    const T* __restrict__ dQ_out, const T* __restrict__ dK_out, const T* __restrict__ dV_out,
    const T* __restrict__ QKV, const T* __restrict__ Qw, const T* __restrict__ Kw,
    const float* __restrict__ Rstd_q, const float* __restrict__ Rstd_k,
    const T* __restrict__ Cos, const T* __restrict__ Sin,
    T* __restrict__ dQKV, float* __restrict__ dWq_part, float* __restrict__ dWk_part,
    T* __restrict__ dWq, T* __restrict__ dWk, int32_t* __restrict__ retire_ctrs,
    int64_t B, int64_t S, int64_t H_q, int64_t H_kv, int64_t D,
    int64_t cs_sb, int64_t cs_ss, int64_t n_q_ctas, int64_t n_k_ctas, int64_t n_v_ctas,
    float weight_offset, bool has_qw, bool has_kw, bool need_dwq, bool need_dwk, bool cs_is_half
) {
    extern __shared__ float smem_dw[];
    __shared__ int smem_is_last;
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tid = threadIdx.x;
    const int64_t qkv_stride = (H_q + 2 * H_kv) * D;
    const int64_t half = D >> 1;
    const float inv_D = 1.0f / static_cast<float>(D);

    if (blockIdx.x >= n_q_ctas + n_k_ctas) {
        const int64_t local_cta = blockIdx.x - (n_q_ctas + n_k_ctas);
        const int64_t total_v = B * S * H_kv;
        for (int64_t vid = local_cta * 4 + warp_in_cta; vid < total_v; vid += n_v_ctas * 4) {
            const int64_t h = vid % H_kv, bs = vid / H_kv;
            const T* src = dV_out + vid * D;
            T* dst = dQKV + bs * qkv_stride + (H_q + H_kv + h) * D;
            for (int64_t d = lane; d < D; d += 32) dst[d] = src[d];
        }
        return;
    }

    const bool is_q = (blockIdx.x < n_q_ctas);
    const int64_t local_cta = is_q ? blockIdx.x : (blockIdx.x - n_q_ctas);
    const int64_t local_grid = is_q ? n_q_ctas : n_k_ctas;
    const int64_t H_cur = is_q ? H_q : H_kv;
    const int64_t total_heads = B * S * H_cur;
    const bool has_w = is_q ? has_qw : has_kw;
    const bool need_dw = is_q ? (has_qw && need_dwq) : (has_kw && need_dwk);
    const T* w_ptr = is_q ? Qw : Kw;

    if (need_dw) {
        for (int64_t i = tid; i < 4 * D; i += blockDim.x) smem_dw[i] = 0.0f;
        __syncthreads();
    }
    float* my_dw = smem_dw + warp_in_cta * D;

    for (int64_t wid = local_cta * 4 + warp_in_cta; wid < total_heads; wid += local_grid * 4) {
        const int64_t h = wid % H_cur, bs = wid / H_cur, s = bs % S, b = bs / S;
        const T* dy_src = is_q ? (dQ_out + wid * D) : (dK_out + wid * D);
        const T* x_src = QKV + bs * qkv_stride + (is_q ? h : (H_q + h)) * D;
        T* dx_dst = dQKV + bs * qkv_stride + (is_q ? h : (H_q + h)) * D;
        const T* cos_row = Cos + b * cs_sb + s * cs_ss;
        const T* sin_row = Sin + b * cs_sb + s * cs_ss;
        if (!has_w) {
            for (int64_t j = lane; j < half; j += 32) {
                const int64_t j2 = j + half, cj2 = cs_is_half ? j : j2;
                float dy0 = PtxVecTraits<T>::to_f32(dy_src[j]), dy1 = PtxVecTraits<T>::to_f32(dy_src[j2]);
                float c0 = PtxVecTraits<T>::to_f32(cos_row[j]), s0 = PtxVecTraits<T>::to_f32(sin_row[j]);
                float c1 = PtxVecTraits<T>::to_f32(cos_row[cj2]), s1 = PtxVecTraits<T>::to_f32(sin_row[cj2]);
                dx_dst[j] = PtxVecTraits<T>::from_f32(dy0 * c0 + dy1 * s1);
                dx_dst[j2] = PtxVecTraits<T>::from_f32(-dy0 * s0 + dy1 * c1);
            }
            continue;
        }
        const float rstd = is_q ? Rstd_q[wid] : Rstd_k[wid];
        float dot_gx = 0.0f;
        for (int64_t j = lane; j < half; j += 32) {
            const int64_t j2 = j + half, cj2 = cs_is_half ? j : j2;
            float dy0 = PtxVecTraits<T>::to_f32(dy_src[j]), dy1 = PtxVecTraits<T>::to_f32(dy_src[j2]);
            float c0 = PtxVecTraits<T>::to_f32(cos_row[j]), s0 = PtxVecTraits<T>::to_f32(sin_row[j]);
            float c1 = PtxVecTraits<T>::to_f32(cos_row[cj2]), s1 = PtxVecTraits<T>::to_f32(sin_row[cj2]);
            float u0 = dy0 * c0 + dy1 * s1, u1 = -dy0 * s0 + dy1 * c1;
            float xh0 = PtxVecTraits<T>::to_f32(x_src[j]) * rstd, xh1 = PtxVecTraits<T>::to_f32(x_src[j2]) * rstd;
            float w0 = PtxVecTraits<T>::to_f32(w_ptr[j]) + weight_offset, w1 = PtxVecTraits<T>::to_f32(w_ptr[j2]) + weight_offset;
            dot_gx = fmaf(u0 * w0, xh0, fmaf(u1 * w1, xh1, dot_gx));
        }
        const float k_dot = warp_reduce_sum_f32(dot_gx) * inv_D;
        for (int64_t j = lane; j < half; j += 32) {
            const int64_t j2 = j + half, cj2 = cs_is_half ? j : j2;
            float dy0 = PtxVecTraits<T>::to_f32(dy_src[j]), dy1 = PtxVecTraits<T>::to_f32(dy_src[j2]);
            float c0 = PtxVecTraits<T>::to_f32(cos_row[j]), s0 = PtxVecTraits<T>::to_f32(sin_row[j]);
            float c1 = PtxVecTraits<T>::to_f32(cos_row[cj2]), s1 = PtxVecTraits<T>::to_f32(sin_row[cj2]);
            float u0 = dy0 * c0 + dy1 * s1, u1 = -dy0 * s0 + dy1 * c1;
            float xh0 = PtxVecTraits<T>::to_f32(x_src[j]) * rstd, xh1 = PtxVecTraits<T>::to_f32(x_src[j2]) * rstd;
            float w0 = PtxVecTraits<T>::to_f32(w_ptr[j]) + weight_offset, w1 = PtxVecTraits<T>::to_f32(w_ptr[j2]) + weight_offset;
            dx_dst[j] = PtxVecTraits<T>::from_f32(rstd * fmaf(-xh0, k_dot, u0 * w0));
            dx_dst[j2] = PtxVecTraits<T>::from_f32(rstd * fmaf(-xh1, k_dot, u1 * w1));
            if (need_dw) { my_dw[j] = fmaf(u0, xh0, my_dw[j]); my_dw[j2] = fmaf(u1, xh1, my_dw[j2]); }
        }
    }
    if (need_dw) {
        __syncthreads();
        float* base_part = is_q ? dWq_part : dWk_part;
        for (int64_t d = tid; d < D; d += blockDim.x) {
            base_part[local_cta * D + d] = smem_dw[d] + smem_dw[D + d] + smem_dw[2 * D + d] + smem_dw[3 * D + d];
        }
        __syncthreads();
        __threadfence();
        if (tid == 0) {
            int32_t* ctr = retire_ctrs + (is_q ? 0 : 1);
            int32_t prev = ptx_retire_cta_ticket(ctr);
            smem_is_last = (prev == static_cast<int32_t>(local_grid) - 1);
            if (smem_is_last) *ctr = 0;
        }
        __syncthreads();
        if (smem_is_last) {
            T* dw_dst = is_q ? dWq : dWk;
            for (int64_t d = tid; d < D; d += blockDim.x) {
                float acc = 0.0f;
                for (int64_t b = 0; b < local_grid; ++b) acc += __ldcg(base_part + b * D + d);
                dw_dst[d] = PtxVecTraits<T>::from_f32(acc);
            }
        }
    }
}

// ============================================================================
// 6. Typed Launch Helpers
// ============================================================================

template <typename T, bool FUSED_ADD>
std::vector<torch::Tensor> launch_rmsnorm_fwd_typed(
    torch::Tensor x, c10::optional<torch::Tensor> residual_opt, c10::optional<torch::Tensor> weight_opt,
    float eps, float weight_offset, bool mul_in_fp32
) {
    const int64_t M = x.size(0), D = x.size(1);
    auto y = torch::empty_like(x);
    auto rstd = torch::empty({M}, x.options().dtype(torch::kFloat32));
    torch::Tensor h_out = FUSED_ADD ? torch::empty_like(x) : torch::Tensor();
    if (M == 0 || D == 0) return FUSED_ADD ? std::vector<torch::Tensor>{y, h_out, rstd} : std::vector<torch::Tensor>{y, rstd};

    const bool has_w = weight_opt.has_value() && weight_opt.value().defined();
    const T* x_ptr = typed_cptr<T>(x);
    const T* r_ptr = FUSED_ADD ? typed_cptr<T>(residual_opt.value()) : nullptr;
    const T* w_ptr = has_w ? typed_cptr<T>(weight_opt.value()) : nullptr;
    T* y_ptr = typed_ptr<T>(y);
    T* h_ptr = FUSED_ADD ? typed_ptr<T>(h_out) : nullptr;
    float* rstd_ptr = rstd.data_ptr<float>();

    constexpr int VEC = PtxVecTraits<T>::VEC;
    const bool is_vec128 = ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(y_ptr) & 15u) == 0u) &&
                           (!has_w || ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u)) &&
                           (!FUSED_ADD || (((reinterpret_cast<uintptr_t>(r_ptr) & 15u) == 0u) &&
                                           ((reinterpret_cast<uintptr_t>(h_ptr) & 15u) == 0u))) &&
                           ((D % VEC) == 0);
    const bool use_warp = is_vec128 && (D <= static_cast<int64_t>(32 * VEC));
    const bool use_320 = (!use_warp) && is_vec128 && (D > static_cast<int64_t>(256 * VEC)) && (D <= static_cast<int64_t>(320 * VEC));
    const bool use_512 = (!use_warp) && (!use_320) && is_vec128 && (D > static_cast<int64_t>(320 * VEC)) && (D <= static_cast<int64_t>(512 * VEC));
    const int64_t grid = use_warp
        ? std::min<int64_t>((M + 3) / 4, HOPPER_NUM_SMS * 16)
        : std::min<int64_t>(M, HOPPER_NUM_SMS * 4);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index());

    auto dispatch = [&](auto hw_tag, auto mf_tag) {
        constexpr bool HW = decltype(hw_tag)::value, MF = decltype(mf_tag)::value;
        if (use_warp) rmsnorm_fwd_warp_ptx_kernel<T, HW, MF, FUSED_ADD><<<grid, 128, 0, stream>>>(x_ptr, r_ptr, w_ptr, y_ptr, h_ptr, rstd_ptr, M, D, eps, weight_offset);
        else if (use_320) rmsnorm_fwd_ptx_kernel<T, HW, MF, FUSED_ADD, 320><<<grid, 320, 0, stream>>>(x_ptr, r_ptr, w_ptr, y_ptr, h_ptr, rstd_ptr, M, D, eps, weight_offset, true);
        else if (use_512) rmsnorm_fwd_ptx_kernel<T, HW, MF, FUSED_ADD, 512><<<grid, 512, 0, stream>>>(x_ptr, r_ptr, w_ptr, y_ptr, h_ptr, rstd_ptr, M, D, eps, weight_offset, true);
        else rmsnorm_fwd_ptx_kernel<T, HW, MF, FUSED_ADD, 256><<<grid, 256, 0, stream>>>(x_ptr, r_ptr, w_ptr, y_ptr, h_ptr, rstd_ptr, M, D, eps, weight_offset, is_vec128);
    };
    if (has_w) { if (mul_in_fp32) dispatch(std::true_type{}, std::true_type{}); else dispatch(std::true_type{}, std::false_type{}); }
    else { if (mul_in_fp32) dispatch(std::false_type{}, std::true_type{}); else dispatch(std::false_type{}, std::false_type{}); }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return FUSED_ADD ? std::vector<torch::Tensor>{y, h_out, rstd} : std::vector<torch::Tensor>{y, rstd};
}

template <typename T>
std::vector<torch::Tensor> launch_rmsnorm_bwd_typed(
    torch::Tensor dy, c10::optional<torch::Tensor> dh_opt, torch::Tensor x,
    c10::optional<torch::Tensor> weight_opt, torch::Tensor rstd, float weight_offset, bool need_dw
) {
    const int64_t M = x.size(0), D = x.size(1);
    const bool has_w = weight_opt.has_value() && weight_opt.value().defined();
    const bool has_dh = dh_opt.has_value() && dh_opt.value().defined();
    auto dx = torch::empty_like(x);
    torch::Tensor dw = (has_w && need_dw) ? torch::empty({D}, weight_opt.value().options()) : torch::Tensor();
    if (M == 0 || D == 0) { if (dw.defined()) dw.zero_(); return {dx, dw}; }

    constexpr int VEC = PtxVecTraits<T>::VEC;
    const T* dy_ptr = typed_cptr<T>(dy);
    const T* dh_ptr = has_dh ? typed_cptr<T>(dh_opt.value()) : nullptr;
    const T* x_ptr = typed_cptr<T>(x);
    const T* w_ptr = has_w ? typed_cptr<T>(weight_opt.value()) : nullptr;
    const float* rstd_ptr = rstd.data_ptr<float>();
    T* dx_ptr = typed_ptr<T>(dx);
    T* dw_ptr = (has_w && need_dw) ? typed_ptr<T>(dw) : nullptr;

    const bool is_vec128 = ((reinterpret_cast<uintptr_t>(dy_ptr) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(dx_ptr) & 15u) == 0u) &&
                           (!has_w || ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u)) &&
                           (!(has_w && need_dw) || ((reinterpret_cast<uintptr_t>(dw_ptr) & 15u) == 0u)) &&
                           (!has_dh || ((reinterpret_cast<uintptr_t>(dh_ptr) & 15u) == 0u)) &&
                           ((D % VEC) == 0);
    const bool use_warp = is_vec128 && (D <= static_cast<int64_t>(32 * VEC));
    const bool use_320 = (!use_warp) && is_vec128 && (D > static_cast<int64_t>(256 * VEC)) && (D <= static_cast<int64_t>(320 * VEC));
    const bool use_512 = (!use_warp) && (!use_320) && is_vec128 && (D > static_cast<int64_t>(320 * VEC)) && (D <= static_cast<int64_t>(512 * VEC));
    const int64_t n_ctas = use_warp
        ? std::min<int64_t>((M + 3) / 4, HOPPER_NUM_SMS * 4)
        : std::min<int64_t>(M, (M <= 512) ? HOPPER_NUM_SMS : (HOPPER_NUM_SMS * 2));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index());
    float* dwp_ptr = nullptr;
    int32_t* retire_ptr = nullptr;
    if (has_w && need_dw) {
        auto ws = get_norm_bwd_workspace(x.device(), stream, n_ctas * D);
        dwp_ptr = ws.first;
        retire_ptr = ws.second;
    }

    auto dispatch = [&](auto hw_tag, auto dh_tag) {
        constexpr bool HW = decltype(hw_tag)::value, DH = decltype(dh_tag)::value;
        if (use_warp) rmsnorm_bwd_warp_ptx_kernel<T, HW, DH><<<n_ctas, 128, 0, stream>>>(dy_ptr, dh_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, dwp_ptr, dw_ptr, retire_ptr, M, D, weight_offset, need_dw);
        else if (use_320) rmsnorm_bwd_ptx_kernel<T, HW, DH, 320><<<n_ctas, 320, 0, stream>>>(dy_ptr, dh_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, dwp_ptr, dw_ptr, retire_ptr, M, D, weight_offset, need_dw, true);
        else if (use_512) rmsnorm_bwd_ptx_kernel<T, HW, DH, 512><<<n_ctas, 512, 0, stream>>>(dy_ptr, dh_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, dwp_ptr, dw_ptr, retire_ptr, M, D, weight_offset, need_dw, true);
        else rmsnorm_bwd_ptx_kernel<T, HW, DH, 256><<<n_ctas, 256, 0, stream>>>(dy_ptr, dh_ptr, x_ptr, w_ptr, rstd_ptr, dx_ptr, dwp_ptr, dw_ptr, retire_ptr, M, D, weight_offset, need_dw, is_vec128);
    };
    if (has_w) { if (has_dh) dispatch(std::true_type{}, std::true_type{}); else dispatch(std::true_type{}, std::false_type{}); }
    else { if (has_dh) dispatch(std::false_type{}, std::true_type{}); else dispatch(std::false_type{}, std::false_type{}); }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx, dw};
}

template <typename T>
std::vector<torch::Tensor> launch_rope_qk_typed(
    torch::Tensor q, torch::Tensor k, torch::Tensor cos, torch::Tensor sin,
    int64_t rot_dim, bool interleaved, bool seq_first, bool is_bwd
) {
    const int64_t B = q.size(0);
    const int64_t S = seq_first ? q.size(1) : q.size(2);
    const int64_t H_q = seq_first ? q.size(2) : q.size(1);
    const int64_t H_kv = seq_first ? k.size(2) : k.size(1);
    const int64_t D = q.size(3);
    auto q_out = torch::empty(q.sizes(), q.options());
    auto k_out = torch::empty(k.sizes(), k.options());
    if (B == 0 || S == 0) return {q_out, k_out};

    const int64_t q_sb = q.stride(0), q_ss = seq_first ? q.stride(1) : q.stride(2), q_sh = seq_first ? q.stride(2) : q.stride(1);
    const int64_t k_sb = k.stride(0), k_ss = seq_first ? k.stride(1) : k.stride(2), k_sh = seq_first ? k.stride(2) : k.stride(1);
    const int64_t qo_sb = q_out.stride(0), qo_ss = seq_first ? q_out.stride(1) : q_out.stride(2), qo_sh = seq_first ? q_out.stride(2) : q_out.stride(1);
    const int64_t ko_sb = k_out.stride(0), ko_ss = seq_first ? k_out.stride(1) : k_out.stride(2), ko_sh = seq_first ? k_out.stride(2) : k_out.stride(1);
    const bool cs_is_half = (cos.size(-1) == (rot_dim / 2));
    const int64_t cs_sb = (cos.size(0) == 1) ? 0 : cos.stride(0), cs_ss = cos.stride(1);
    const int64_t grid = std::min<int64_t>((B * S * (H_q + H_kv) + 3) / 4, HOPPER_NUM_SMS * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.device().index());
    if (is_bwd) {
        rope_qk_ptx_kernel<T, true><<<grid, 128, 0, stream>>>(
            typed_cptr<T>(q), typed_cptr<T>(k), typed_cptr<T>(cos), typed_cptr<T>(sin),
            typed_ptr<T>(q_out), typed_ptr<T>(k_out), B, S, H_q, H_kv, D, rot_dim,
            q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, qo_sb, qo_ss, qo_sh, ko_sb, ko_ss, ko_sh, cs_sb, cs_ss, interleaved, cs_is_half
        );
    } else {
        rope_qk_ptx_kernel<T, false><<<grid, 128, 0, stream>>>(
            typed_cptr<T>(q), typed_cptr<T>(k), typed_cptr<T>(cos), typed_cptr<T>(sin),
            typed_ptr<T>(q_out), typed_ptr<T>(k_out), B, S, H_q, H_kv, D, rot_dim,
            q_sb, q_ss, q_sh, k_sb, k_ss, k_sh, qo_sb, qo_ss, qo_sh, ko_sb, ko_ss, ko_sh, cs_sb, cs_ss, interleaved, cs_is_half
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q_out, k_out};
}

template <typename T>
torch::Tensor launch_glu_fwd_typed(torch::Tensor gate, torch::Tensor up, int64_t act_kind) {
    auto out = torch::empty_like(gate);
    const int64_t N = gate.numel();
    if (N == 0) return out;
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const T* gp = typed_cptr<T>(gate), *up_p = typed_cptr<T>(up);
    T* op = typed_ptr<T>(out);
    const bool is_vec128 = ((reinterpret_cast<uintptr_t>(gp) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(up_p) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(op) & 15u) == 0u);
    const int64_t items = is_vec128 ? ((N + VEC - 1) / VEC) : N;
    const int64_t grid = std::min<int64_t>((items + 255) / 256, HOPPER_NUM_SMS * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(gate.device().index());
    if (act_kind == 0) glu_act_fwd_ptx_kernel<T, 0><<<grid, 256, 0, stream>>>(gp, up_p, op, N, is_vec128);
    else glu_act_fwd_ptx_kernel<T, 1><<<grid, 256, 0, stream>>>(gp, up_p, op, N, is_vec128);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

template <typename T>
std::vector<torch::Tensor> launch_glu_bwd_typed(torch::Tensor dout, torch::Tensor gate, torch::Tensor up, int64_t act_kind) {
    auto dg = torch::empty_like(gate), du = torch::empty_like(up);
    const int64_t N = gate.numel();
    if (N == 0) return {dg, du};
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const T* dop = typed_cptr<T>(dout), *gp = typed_cptr<T>(gate), *up_p = typed_cptr<T>(up);
    T* dgp = typed_ptr<T>(dg), *dup = typed_ptr<T>(du);
    const bool is_vec128 = ((reinterpret_cast<uintptr_t>(dop) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(gp) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(up_p) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(dgp) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(dup) & 15u) == 0u);
    const int64_t items = is_vec128 ? ((N + VEC - 1) / VEC) : N;
    const int64_t grid = std::min<int64_t>((items + 255) / 256, HOPPER_NUM_SMS * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(gate.device().index());
    if (act_kind == 0) glu_act_bwd_ptx_kernel<T, 0><<<grid, 256, 0, stream>>>(dop, gp, up_p, dgp, dup, N, is_vec128);
    else glu_act_bwd_ptx_kernel<T, 1><<<grid, 256, 0, stream>>>(dop, gp, up_p, dgp, dup, N, is_vec128);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dg, du};
}

template <typename T>
void launch_rowwise_ce_typed(
    torch::Tensor logits, torch::Tensor labels, torch::Tensor loss_out, torch::Tensor correct_out,
    int64_t ignore_index, float softcap, bool has_softcap, float logit_scale, bool has_logit_scale, bool write_grad
) {
    const int64_t n_rows = logits.size(0), vocab_size = logits.size(1);
    if (n_rows == 0 || vocab_size == 0) return;
    const float inv_softcap = has_softcap ? (1.0f / softcap) : 0.0f;
    const int64_t row_bytes = std::max<int64_t>(1, vocab_size * static_cast<int64_t>(sizeof(T)));
    const int64_t l2_max_ctas = std::max<int64_t>(32, std::min<int64_t>(HOPPER_NUM_SMS, (38LL * 1024LL * 1024LL) / row_bytes));
    const int64_t grid = std::min<int64_t>(n_rows, l2_max_ctas);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(logits.device().index());

    const int mask = (has_softcap ? 4 : 0) | (has_logit_scale ? 2 : 0) | (write_grad ? 1 : 0);
    #define LAUNCH_CE(SC, LS, WG) \
        rowwise_softcap_ce_inplace_ptx_kernel<T, SC, LS, WG><<<grid, 1024, 0, stream>>>( \
            typed_ptr<T>(logits), labels.data_ptr<int64_t>(), loss_out.data_ptr<float>(), \
            correct_out.data_ptr<float>(), n_rows, vocab_size, logits.stride(0), ignore_index, \
            softcap, inv_softcap, logit_scale); break
    switch (mask) {
        case 0: LAUNCH_CE(false, false, false);
        case 1: LAUNCH_CE(false, false, true);
        case 2: LAUNCH_CE(false, true,  false);
        case 3: LAUNCH_CE(false, true,  true);
        case 4: LAUNCH_CE(true,  false, false);
        case 5: LAUNCH_CE(true,  false, true);
        case 6: LAUNCH_CE(true,  true,  false);
        case 7: LAUNCH_CE(true,  true,  true);
    }
    #undef LAUNCH_CE
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T>
torch::Tensor launch_packed_swiglu_fwd_typed(torch::Tensor gate_up) {
    const int64_t M = gate_up.size(0), I = gate_up.size(1) / 2;
    auto out = torch::empty({M, I}, gate_up.options());
    if (M == 0 || I == 0) return out;
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const T* gu_ptr = typed_cptr<T>(gate_up);
    T* o_ptr = typed_ptr<T>(out);
    const bool is_vec128 = ((reinterpret_cast<uintptr_t>(gu_ptr) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(o_ptr) & 15u) == 0u) && ((I % VEC) == 0);
    const int64_t grid = std::min<int64_t>(M, HOPPER_NUM_SMS * 4);
    packed_swiglu_fwd_ptx_kernel<T><<<grid, 256, 0, at::cuda::getCurrentCUDAStream(gate_up.device().index())>>>(gu_ptr, o_ptr, M, I, is_vec128);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

template <typename T>
std::vector<torch::Tensor> launch_packed_swiglu_bwd_recompute_typed(torch::Tensor dh, torch::Tensor gate_up, bool need_h) {
    const int64_t M = gate_up.size(0), I = gate_up.size(1) / 2;
    auto dgu = torch::empty_like(gate_up);
    torch::Tensor h_recomp = need_h ? torch::empty({M, I}, gate_up.options()) : torch::Tensor();
    if (M == 0 || I == 0) return {dgu, h_recomp};
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const T* dh_ptr = typed_cptr<T>(dh), *gu_ptr = typed_cptr<T>(gate_up);
    T* dgu_ptr = typed_ptr<T>(dgu);
    T* hr_ptr = need_h ? typed_ptr<T>(h_recomp) : nullptr;
    const bool is_vec128 = ((reinterpret_cast<uintptr_t>(dh_ptr) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(gu_ptr) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(dgu_ptr) & 15u) == 0u) &&
                           (!need_h || ((reinterpret_cast<uintptr_t>(hr_ptr) & 15u) == 0u)) && ((I % VEC) == 0);
    const int64_t grid = std::min<int64_t>(M, HOPPER_NUM_SMS * 4);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(gate_up.device().index());
    if (need_h) packed_swiglu_bwd_recompute_ptx_kernel<T, true><<<grid, 256, 0, stream>>>(dh_ptr, gu_ptr, dgu_ptr, hr_ptr, M, I, is_vec128);
    else packed_swiglu_bwd_recompute_ptx_kernel<T, false><<<grid, 256, 0, stream>>>(dh_ptr, gu_ptr, dgu_ptr, nullptr, M, I, is_vec128);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dgu, h_recomp};
}

template <typename T>
std::vector<torch::Tensor> launch_qkv_qknorm_rope_bshd_fwd_typed(
    torch::Tensor qkv, c10::optional<torch::Tensor> qw_opt, c10::optional<torch::Tensor> kw_opt,
    torch::Tensor cos, torch::Tensor sin, int64_t H_q, int64_t H_kv, int64_t D,
    float eps, float weight_offset, bool mul_in_fp32
) {
    const int64_t B = qkv.size(0), S = qkv.size(1);
    auto q_out = torch::empty({B, S, H_q, D}, qkv.options());
    auto k_out = torch::empty({B, S, H_kv, D}, qkv.options());
    auto v_out = torch::empty({B, S, H_kv, D}, qkv.options());
    auto rstd_q = torch::empty({B, S, H_q}, qkv.options().dtype(torch::kFloat32));
    auto rstd_k = torch::empty({B, S, H_kv}, qkv.options().dtype(torch::kFloat32));
    if (B == 0 || S == 0) return {q_out, k_out, v_out, rstd_q, rstd_k};

    const bool has_qw = qw_opt.has_value() && qw_opt.value().defined();
    const bool has_kw = kw_opt.has_value() && kw_opt.value().defined();
    const bool cs_is_half = (cos.size(-1) == (D / 2));
    const int64_t cs_sb = (cos.size(0) == 1) ? 0 : cos.stride(0), cs_ss = cos.stride(1);
    const int64_t grid = std::min<int64_t>((B * S * (H_q + 2 * H_kv) + 3) / 4, HOPPER_NUM_SMS * 8);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(qkv.device().index());
    const T* qkv_p = typed_cptr<T>(qkv), *cos_p = typed_cptr<T>(cos), *sin_p = typed_cptr<T>(sin);
    const T* qw_p = has_qw ? typed_cptr<T>(qw_opt.value()) : nullptr;
    const T* kw_p = has_kw ? typed_cptr<T>(kw_opt.value()) : nullptr;
    const bool pair_ok = ((cs_sb & 1) == 0) && ((cs_ss & 1) == 0) &&
                         ((reinterpret_cast<uintptr_t>(cos_p) & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(sin_p) & 3u) == 0u) &&
                         (!has_qw || ((reinterpret_cast<uintptr_t>(qw_p) & 3u) == 0u)) &&
                         (!has_kw || ((reinterpret_cast<uintptr_t>(kw_p) & 3u) == 0u));

    if (D == 128 && pair_ok && ((reinterpret_cast<uintptr_t>(qkv_p) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(typed_ptr<T>(v_out)) & 15u) == 0u)) {
        const int hq_sh = pow2_shift_host(H_q), hkv_sh = pow2_shift_host(H_kv), s_sh = pow2_shift_host(S);
        auto launch_128 = [&](auto hq_t, auto hk_t, auto mf_t) {
            qkv_qknorm_rope_bshd_fwd_hd128_ptx_kernel<T, decltype(hq_t)::value, decltype(hk_t)::value, decltype(mf_t)::value><<<grid, 128, 0, stream>>>(
                qkv_p, qw_p, kw_p, cos_p, sin_p, typed_ptr<T>(q_out), typed_ptr<T>(k_out), typed_ptr<T>(v_out),
                rstd_q.data_ptr<float>(), rstd_k.data_ptr<float>(), B, S, H_q, H_kv, hq_sh, hkv_sh, s_sh, cs_sb, cs_ss, eps, weight_offset, cs_is_half
            );
        };
        if (has_qw && has_kw) { if (mul_in_fp32) launch_128(std::true_type{}, std::true_type{}, std::true_type{}); else launch_128(std::true_type{}, std::true_type{}, std::false_type{}); }
        else if (!has_qw && !has_kw) launch_128(std::false_type{}, std::false_type{}, std::false_type{});
        else qkv_qknorm_rope_bshd_fwd_generic_ptx_kernel<T><<<grid, 128, 0, stream>>>(qkv_p, qw_p, kw_p, cos_p, sin_p, typed_ptr<T>(q_out), typed_ptr<T>(k_out), typed_ptr<T>(v_out), rstd_q.data_ptr<float>(), rstd_k.data_ptr<float>(), B, S, H_q, H_kv, D, cs_sb, cs_ss, eps, weight_offset, has_qw, has_kw, mul_in_fp32, cs_is_half);
    } else {
        qkv_qknorm_rope_bshd_fwd_generic_ptx_kernel<T><<<grid, 128, 0, stream>>>(qkv_p, qw_p, kw_p, cos_p, sin_p, typed_ptr<T>(q_out), typed_ptr<T>(k_out), typed_ptr<T>(v_out), rstd_q.data_ptr<float>(), rstd_k.data_ptr<float>(), B, S, H_q, H_kv, D, cs_sb, cs_ss, eps, weight_offset, has_qw, has_kw, mul_in_fp32, cs_is_half);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q_out, k_out, v_out, rstd_q, rstd_k};
}

template <typename T>
std::vector<torch::Tensor> launch_qkv_qknorm_rope_bshd_bwd_typed(
    torch::Tensor dq_out, torch::Tensor dk_out, torch::Tensor dv_out, torch::Tensor qkv,
    c10::optional<torch::Tensor> qw_opt, c10::optional<torch::Tensor> kw_opt,
    torch::Tensor rstd_q, torch::Tensor rstd_k, torch::Tensor cos, torch::Tensor sin,
    int64_t H_q, int64_t H_kv, int64_t D, float weight_offset, bool need_dwq, bool need_dwk
) {
    const int64_t B = qkv.size(0), S = qkv.size(1);
    const bool has_qw = qw_opt.has_value() && qw_opt.value().defined();
    const bool has_kw = kw_opt.has_value() && kw_opt.value().defined();
    auto dqkv = torch::empty_like(qkv);
    torch::Tensor dwq = (has_qw && need_dwq) ? torch::empty({D}, qw_opt.value().options()) : torch::Tensor();
    torch::Tensor dwk = (has_kw && need_dwk) ? torch::empty({D}, kw_opt.value().options()) : torch::Tensor();
    if (B == 0 || S == 0) { if (dwq.defined()) dwq.zero_(); if (dwk.defined()) dwk.zero_(); return {dqkv, dwq, dwk}; }

    const int64_t n_q_ctas = std::min<int64_t>(std::max<int64_t>(1, (B * S * H_q + 3) / 4), HOPPER_NUM_SMS);
    const int64_t n_k_ctas = std::min<int64_t>(std::max<int64_t>(1, (B * S * H_kv + 3) / 4), HOPPER_NUM_SMS / 2);
    const int64_t n_v_ctas = n_k_ctas;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(qkv.device().index());
    float* dwq_part_p = nullptr;
    float* dwk_part_p = nullptr;
    int32_t* retire_ctrs_p = nullptr;
    if ((has_qw && need_dwq) || (has_kw && need_dwk)) {
        auto ws = get_norm_bwd_workspace(qkv.device(), stream, (n_q_ctas + n_k_ctas) * D);
        dwq_part_p = ws.first;
        dwk_part_p = ws.first + n_q_ctas * D;
        retire_ctrs_p = ws.second;
    }

    const bool cs_is_half = (cos.size(-1) == (D / 2));
    const int64_t cs_sb = (cos.size(0) == 1) ? 0 : cos.stride(0), cs_ss = cos.stride(1);
    const T* dq_p = typed_cptr<T>(dq_out), *dk_p = typed_cptr<T>(dk_out), *dv_p = typed_cptr<T>(dv_out), *qkv_p = typed_cptr<T>(qkv);
    const T* qw_p = has_qw ? typed_cptr<T>(qw_opt.value()) : nullptr, *kw_p = has_kw ? typed_cptr<T>(kw_opt.value()) : nullptr;
    const T* cos_p = typed_cptr<T>(cos), *sin_p = typed_cptr<T>(sin);
    T* dqkv_p = typed_ptr<T>(dqkv);
    T* dwq_p = (has_qw && need_dwq) ? typed_ptr<T>(dwq) : nullptr;
    T* dwk_p = (has_kw && need_dwk) ? typed_ptr<T>(dwk) : nullptr;
    const bool pair_ok = ((cs_sb & 1) == 0) && ((cs_ss & 1) == 0) &&
                         ((reinterpret_cast<uintptr_t>(dq_p) & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(dk_p) & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(qkv_p) & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(cos_p) & 3u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(sin_p) & 3u) == 0u) &&
                         (!has_qw || ((reinterpret_cast<uintptr_t>(qw_p) & 3u) == 0u)) &&
                         (!has_kw || ((reinterpret_cast<uintptr_t>(kw_p) & 3u) == 0u));

    if (D == 128 && pair_ok && ((reinterpret_cast<uintptr_t>(dv_p) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(dqkv_p) & 15u) == 0u) && ((has_qw && has_kw) || (!has_qw && !has_kw))) {
        const int hq_sh = pow2_shift_host(H_q), hkv_sh = pow2_shift_host(H_kv), s_sh = pow2_shift_host(S);
        if (has_qw && has_kw) {
            qkv_qknorm_rope_bshd_bwd_hd128_ptx_kernel<T, true, true><<<n_q_ctas + n_k_ctas + n_v_ctas, 128, 0, stream>>>(
                dq_p, dk_p, dv_p, qkv_p, qw_p, kw_p, rstd_q.data_ptr<float>(), rstd_k.data_ptr<float>(),
                cos_p, sin_p, dqkv_p, dwq_part_p, dwk_part_p, dwq_p, dwk_p, retire_ctrs_p,
                B, S, H_q, H_kv, hq_sh, hkv_sh, s_sh, cs_sb, cs_ss, n_q_ctas, n_k_ctas, n_v_ctas, weight_offset, need_dwq, need_dwk, cs_is_half
            );
        } else {
            qkv_qknorm_rope_bshd_bwd_hd128_ptx_kernel<T, false, false><<<n_q_ctas + n_k_ctas + n_v_ctas, 128, 0, stream>>>(
                dq_p, dk_p, dv_p, qkv_p, qw_p, kw_p, rstd_q.data_ptr<float>(), rstd_k.data_ptr<float>(),
                cos_p, sin_p, dqkv_p, dwq_part_p, dwk_part_p, dwq_p, dwk_p, retire_ctrs_p,
                B, S, H_q, H_kv, hq_sh, hkv_sh, s_sh, cs_sb, cs_ss, n_q_ctas, n_k_ctas, n_v_ctas, weight_offset, need_dwq, need_dwk, cs_is_half
            );
        }
    } else {
        const uint32_t smem_bytes = static_cast<uint32_t>((need_dwq || need_dwk) ? (4 * D * sizeof(float)) : 0);
        TORCH_CHECK(smem_bytes <= HOPPER_MAX_DYNAMIC_SMEM_BYTES, "QK-Norm SMEM exceeded Hopper 228 KB limit");
        configure_hopper_dynamic_smem(qkv_qknorm_rope_bshd_bwd_generic_ptx_kernel<T>, smem_bytes);
        qkv_qknorm_rope_bshd_bwd_generic_ptx_kernel<T><<<n_q_ctas + n_k_ctas + n_v_ctas, 128, smem_bytes, stream>>>(
            dq_p, dk_p, dv_p, qkv_p, qw_p, kw_p, rstd_q.data_ptr<float>(), rstd_k.data_ptr<float>(),
            cos_p, sin_p, dqkv_p, dwq_part_p, dwk_part_p, dwq_p, dwk_p, retire_ctrs_p,
            B, S, H_q, H_kv, D, cs_sb, cs_ss, n_q_ctas, n_k_ctas, n_v_ctas, weight_offset, has_qw, has_kw, need_dwq, need_dwk, cs_is_half
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dqkv, dwq, dwk};
}

template <typename T>
std::tuple<torch::Tensor, int64_t, int64_t> launch_philox_dropout_fwd_typed(torch::Tensor x, double p) {
    TORCH_CHECK(x.is_contiguous(), "ptx_philox_dropout_fwd_cuda expects contiguous tensor");
    TORCH_CHECK(p >= 0.0 && p < 1.0, "dropout p must be in [0, 1)");
    const int64_t N = x.numel();
    auto out = torch::empty_like(x);
    auto gen = at::check_generator<at::CUDAGeneratorImpl>(at::cuda::detail::getDefaultCUDAGenerator(x.get_device()));
    uint64_t seed = 0, offset = 0;
    {
        std::lock_guard<std::mutex> lock(gen->mutex_);
        seed = gen->current_seed();
        offset = gen->get_offset();
        gen->set_offset(offset + 4);
    }
    if (N == 0) return std::make_tuple(out, static_cast<int64_t>(seed), static_cast<int64_t>(offset));
    const uint32_t thresh = (p <= 0.0) ? 0u : static_cast<uint32_t>(p * 4294967296.0);
    const float inv_keep = static_cast<float>(1.0 / (1.0 - p));
    const T* x_ptr = typed_cptr<T>(x);
    T* out_ptr = typed_ptr<T>(out);
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const bool is_vec128 = ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(out_ptr) & 15u) == 0u);
    const int64_t work = is_vec128 ? ((N + VEC - 1) / VEC) : N;
    const int64_t grid = std::max<int64_t>(1, std::min<int64_t>((work + 255) / 256, HOPPER_NUM_SMS * 8));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index());
    philox_dropout_fwd_ptx_kernel<T><<<grid, 256, 0, stream>>>(x_ptr, out_ptr, N, thresh, inv_keep, seed, offset, is_vec128);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(out, static_cast<int64_t>(seed), static_cast<int64_t>(offset));
}

template <typename T>
void launch_philox_dropout_bwd_add_typed(
    c10::optional<torch::Tensor> dx_base_opt, c10::optional<torch::Tensor> dx_lora_opt,
    c10::optional<torch::Tensor> x_in_opt, c10::optional<torch::Tensor> x_drop_out_opt,
    double p, uint64_t seed, uint64_t offset
) {
    const bool has_dx = dx_base_opt.has_value() && dx_lora_opt.has_value();
    const bool has_xd = x_in_opt.has_value() && x_drop_out_opt.has_value();
    if (!has_dx && !has_xd) return;
    TORCH_CHECK(p >= 0.0 && p < 1.0, "dropout p must be in [0, 1)");
    const int64_t N = has_dx ? dx_base_opt->numel() : x_in_opt->numel();
    if (N == 0) return;

    T* dx_b_ptr = nullptr;
    const T* dx_l_ptr = nullptr;
    const T* xin_ptr = nullptr;
    T* xd_ptr = nullptr;
    bool is_vec128 = true;
    if (has_dx) {
        TORCH_CHECK(dx_base_opt->is_contiguous() && dx_lora_opt->is_contiguous(), "dx tensors must be contiguous");
        TORCH_CHECK(dx_base_opt->numel() == N && dx_lora_opt->numel() == N, "dx size mismatch");
        dx_b_ptr = typed_ptr<T>(*dx_base_opt);
        dx_l_ptr = typed_cptr<T>(*dx_lora_opt);
        is_vec128 = is_vec128 && ((reinterpret_cast<uintptr_t>(dx_b_ptr) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(dx_l_ptr) & 15u) == 0u);
    }
    if (has_xd) {
        TORCH_CHECK(x_in_opt->is_contiguous() && x_drop_out_opt->is_contiguous(), "x tensors must be contiguous");
        TORCH_CHECK(x_in_opt->numel() == N && x_drop_out_opt->numel() == N, "x size mismatch");
        xin_ptr = typed_cptr<T>(*x_in_opt);
        xd_ptr = typed_ptr<T>(*x_drop_out_opt);
        is_vec128 = is_vec128 && ((reinterpret_cast<uintptr_t>(xin_ptr) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(xd_ptr) & 15u) == 0u);
    }
    const uint32_t thresh = (p <= 0.0) ? 0u : static_cast<uint32_t>(p * 4294967296.0);
    const float inv_keep = static_cast<float>(1.0 / (1.0 - p));
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int64_t work = is_vec128 ? ((N + VEC - 1) / VEC) : N;
    const int64_t grid = std::max<int64_t>(1, std::min<int64_t>((work + 255) / 256, HOPPER_NUM_SMS * 8));
    const torch::Device dev = has_dx ? dx_base_opt->device() : x_in_opt->device();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev.index());
    if (has_dx && has_xd) philox_dropout_bwd_add_ptx_kernel<T, true, true><<<grid, 256, 0, stream>>>(dx_b_ptr, dx_l_ptr, xin_ptr, xd_ptr, N, thresh, inv_keep, seed, offset, is_vec128);
    else if (has_dx) philox_dropout_bwd_add_ptx_kernel<T, true, false><<<grid, 256, 0, stream>>>(dx_b_ptr, dx_l_ptr, nullptr, nullptr, N, thresh, inv_keep, seed, offset, is_vec128);
    else philox_dropout_bwd_add_ptx_kernel<T, false, true><<<grid, 256, 0, stream>>>(nullptr, nullptr, xin_ptr, xd_ptr, N, thresh, inv_keep, seed, offset, is_vec128);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static std::mutex g_l2_persist_mu;
static std::unordered_map<int, size_t> g_l2_persist_limit;

__global__ __launch_bounds__(256, 4)
void count_active_labels_ptx_kernel(
    const int64_t* __restrict__ Labels, int32_t* __restrict__ Block_counts,
    int64_t N, int64_t ignore_index, int64_t vocab_size, int64_t chunk_size
) {
    __shared__ int32_t s_warp[8];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int64_t start = static_cast<int64_t>(blockIdx.x) * chunk_size;
    const int64_t end = (start + chunk_size < N) ? (start + chunk_size) : N;
    int32_t cnt = 0;
    for (int64_t i = start + tid; i < end; i += 256) {
        const int64_t y = Labels[i];
        if (y != ignore_index && y >= 0 && y < vocab_size) cnt += 1;
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) cnt += __shfl_down_sync(0xffffffffu, cnt, off);
    if (lane == 0) s_warp[wid] = cnt;
    __syncthreads();
    if (wid == 0) {
        int32_t v = (lane < 8) ? s_warp[lane] : 0;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) Block_counts[blockIdx.x] = v;
    }
}

__global__ __launch_bounds__(256, 4)
void scatter_active_labels_ptx_kernel(
    const int64_t* __restrict__ Labels, const int32_t* __restrict__ Block_counts,
    int64_t* __restrict__ Active_out, int64_t* __restrict__ Total_out,
    int64_t N, int64_t ignore_index, int64_t vocab_size, int64_t chunk_size, int32_t n_blocks
) {
    __shared__ int32_t s_counts[256];
    __shared__ int32_t s_warp[8];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    s_counts[tid] = (tid < n_blocks) ? Block_counts[tid] : 0;
    __syncthreads();
    if (tid == 0) {
        int32_t block_base = 0, total_all = 0;
        for (int32_t b = 0; b < n_blocks; ++b) {
            if (b == static_cast<int32_t>(blockIdx.x)) block_base = total_all;
            total_all += s_counts[b];
        }
        s_warp[0] = block_base;
        if (blockIdx.x == 0) Total_out[0] = static_cast<int64_t>(total_all);
    }
    __syncthreads();
    int64_t running_base = static_cast<int64_t>(s_warp[0]);
    const int64_t start = static_cast<int64_t>(blockIdx.x) * chunk_size;
    const int64_t end = (start + chunk_size < N) ? (start + chunk_size) : N;
    const uint32_t lane_mask_lt = (1u << lane) - 1u;
    for (int64_t tile = start; tile < end; tile += 256) {
        const int64_t idx = tile + tid;
        bool valid = false;
        if (idx < end) {
            const int64_t y = Labels[idx];
            valid = (y != ignore_index && y >= 0 && y < vocab_size);
        }
        const uint32_t ballot = __ballot_sync(0xffffffffu, valid);
        const int32_t w_off = __popc(ballot & lane_mask_lt);
        const int32_t w_cnt = __popc(ballot);
        if (lane == 0) s_warp[wid] = w_cnt;
        __syncthreads();
        int32_t warp_base = 0, tile_total = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w == wid) warp_base = tile_total;
            tile_total += s_warp[w];
        }
        if (valid) Active_out[running_base + warp_base + w_off] = idx;
        running_base += tile_total;
        __syncthreads();
    }
}

} // namespace

#define DISPATCH_PTX_TYPES(DTYPE, CALL) \
    if ((DTYPE) == torch::kBFloat16) { using scalar_t = __nv_bfloat16; return CALL; } \
    if ((DTYPE) == torch::kFloat16) { using scalar_t = __half; return CALL; } \
    if ((DTYPE) == torch::kFloat32) { using scalar_t = float; return CALL; } \
    TORCH_CHECK(false, "Unsupported dtype for SM90 PTX kernel")

std::vector<torch::Tensor> rmsnorm_fwd_cuda(
    torch::Tensor x, c10::optional<torch::Tensor> weight_opt, double eps, double weight_offset, bool mul_in_fp32
) {
    const at::cuda::CUDAGuard guard(x.device());
    DISPATCH_PTX_TYPES(x.scalar_type(), (launch_rmsnorm_fwd_typed<scalar_t, false>(x, c10::nullopt, weight_opt, static_cast<float>(eps), static_cast<float>(weight_offset), mul_in_fp32)));
}

std::vector<torch::Tensor> rmsnorm_bwd_cuda(
    torch::Tensor dy, torch::Tensor x, c10::optional<torch::Tensor> weight_opt, torch::Tensor rstd,
    double weight_offset, bool need_dw
) {
    const at::cuda::CUDAGuard guard(x.device());
    DISPATCH_PTX_TYPES(x.scalar_type(), (launch_rmsnorm_bwd_typed<scalar_t>(dy, c10::nullopt, x, weight_opt, rstd, static_cast<float>(weight_offset), need_dw)));
}

std::vector<torch::Tensor> fused_add_rmsnorm_fwd_cuda(
    torch::Tensor x, torch::Tensor residual, c10::optional<torch::Tensor> weight_opt,
    double eps, double weight_offset, bool mul_in_fp32
) {
    const at::cuda::CUDAGuard guard(x.device());
    DISPATCH_PTX_TYPES(x.scalar_type(), (launch_rmsnorm_fwd_typed<scalar_t, true>(x, residual, weight_opt, static_cast<float>(eps), static_cast<float>(weight_offset), mul_in_fp32)));
}

std::vector<torch::Tensor> fused_add_rmsnorm_bwd_cuda(
    torch::Tensor dy, c10::optional<torch::Tensor> dh_opt, torch::Tensor h_in,
    c10::optional<torch::Tensor> weight_opt, torch::Tensor rstd, double weight_offset, bool need_dw
) {
    const at::cuda::CUDAGuard guard(h_in.device());
    DISPATCH_PTX_TYPES(h_in.scalar_type(), (launch_rmsnorm_bwd_typed<scalar_t>(dy, dh_opt, h_in, weight_opt, rstd, static_cast<float>(weight_offset), need_dw)));
}

std::vector<torch::Tensor> rope_qk_cuda(
    torch::Tensor q, torch::Tensor k, torch::Tensor cos, torch::Tensor sin,
    int64_t rot_dim, bool interleaved, bool seq_first, bool is_bwd
) {
    const at::cuda::CUDAGuard guard(q.device());
    DISPATCH_PTX_TYPES(q.scalar_type(), (launch_rope_qk_typed<scalar_t>(q, k, cos, sin, rot_dim, interleaved, seq_first, is_bwd)));
}

torch::Tensor glu_act_fwd_cuda(torch::Tensor gate, torch::Tensor up, int64_t act_kind) {
    const at::cuda::CUDAGuard guard(gate.device());
    DISPATCH_PTX_TYPES(gate.scalar_type(), (launch_glu_fwd_typed<scalar_t>(gate, up, act_kind)));
}

std::vector<torch::Tensor> glu_act_bwd_cuda(torch::Tensor dout, torch::Tensor gate, torch::Tensor up, int64_t act_kind) {
    const at::cuda::CUDAGuard guard(gate.device());
    DISPATCH_PTX_TYPES(gate.scalar_type(), (launch_glu_bwd_typed<scalar_t>(dout, gate, up, act_kind)));
}

void rowwise_softcap_ce_inplace_cuda(
    torch::Tensor logits, torch::Tensor labels, torch::Tensor loss_out, torch::Tensor correct_out,
    int64_t ignore_index, double softcap, bool has_softcap, double logit_scale, bool has_logit_scale, bool write_grad
) {
    const at::cuda::CUDAGuard guard(logits.device());
    if (logits.scalar_type() == torch::kBFloat16) {
        launch_rowwise_ce_typed<__nv_bfloat16>(logits, labels, loss_out, correct_out, ignore_index, static_cast<float>(softcap), has_softcap, static_cast<float>(logit_scale), has_logit_scale, write_grad);
    } else if (logits.scalar_type() == torch::kFloat16) {
        launch_rowwise_ce_typed<__half>(logits, labels, loss_out, correct_out, ignore_index, static_cast<float>(softcap), has_softcap, static_cast<float>(logit_scale), has_logit_scale, write_grad);
    } else if (logits.scalar_type() == torch::kFloat32) {
        launch_rowwise_ce_typed<float>(logits, labels, loss_out, correct_out, ignore_index, static_cast<float>(softcap), has_softcap, static_cast<float>(logit_scale), has_logit_scale, write_grad);
    } else {
        TORCH_CHECK(false, "Unsupported dtype for rowwise_softcap_ce_inplace_cuda");
    }
}

torch::Tensor packed_swiglu_fwd_cuda(torch::Tensor gate_up) {
    const at::cuda::CUDAGuard guard(gate_up.device());
    DISPATCH_PTX_TYPES(gate_up.scalar_type(), (launch_packed_swiglu_fwd_typed<scalar_t>(gate_up)));
}

std::vector<torch::Tensor> packed_swiglu_bwd_recompute_cuda(torch::Tensor dh, torch::Tensor gate_up, bool need_h) {
    const at::cuda::CUDAGuard guard(gate_up.device());
    DISPATCH_PTX_TYPES(gate_up.scalar_type(), (launch_packed_swiglu_bwd_recompute_typed<scalar_t>(dh, gate_up, need_h)));
}

std::vector<torch::Tensor> qkv_qknorm_rope_bshd_fwd_cuda(
    torch::Tensor qkv, c10::optional<torch::Tensor> qw_opt, c10::optional<torch::Tensor> kw_opt,
    torch::Tensor cos, torch::Tensor sin, int64_t num_q_heads, int64_t num_kv_heads, int64_t head_dim,
    double eps, double weight_offset, bool mul_in_fp32
) {
    const at::cuda::CUDAGuard guard(qkv.device());
    DISPATCH_PTX_TYPES(qkv.scalar_type(), (launch_qkv_qknorm_rope_bshd_fwd_typed<scalar_t>(qkv, qw_opt, kw_opt, cos, sin, num_q_heads, num_kv_heads, head_dim, static_cast<float>(eps), static_cast<float>(weight_offset), mul_in_fp32)));
}

std::vector<torch::Tensor> qkv_qknorm_rope_bshd_bwd_cuda(
    torch::Tensor dq_out, torch::Tensor dk_out, torch::Tensor dv_out, torch::Tensor qkv,
    c10::optional<torch::Tensor> qw_opt, c10::optional<torch::Tensor> kw_opt,
    torch::Tensor rstd_q, torch::Tensor rstd_k, torch::Tensor cos, torch::Tensor sin,
    int64_t num_q_heads, int64_t num_kv_heads, int64_t head_dim,
    double weight_offset, bool need_dwq, bool need_dwk
) {
    const at::cuda::CUDAGuard guard(qkv.device());
    DISPATCH_PTX_TYPES(qkv.scalar_type(), (launch_qkv_qknorm_rope_bshd_bwd_typed<scalar_t>(dq_out, dk_out, dv_out, qkv, qw_opt, kw_opt, rstd_q, rstd_k, cos, sin, num_q_heads, num_kv_heads, head_dim, static_cast<float>(weight_offset), need_dwq, need_dwk)));
}

std::tuple<torch::Tensor, int64_t, int64_t> ptx_philox_dropout_fwd_cuda(torch::Tensor x, double p) {
    const at::cuda::CUDAGuard guard(x.device());
    DISPATCH_PTX_TYPES(x.scalar_type(), (launch_philox_dropout_fwd_typed<scalar_t>(x, p)));
}

void ptx_philox_dropout_bwd_add_cuda(
    c10::optional<torch::Tensor> dx_base_inplace_opt, c10::optional<torch::Tensor> dx_lora_raw_opt,
    c10::optional<torch::Tensor> x_in_opt, c10::optional<torch::Tensor> x_drop_out_opt,
    double p, int64_t seed, int64_t offset
) {
    const bool has_dx = dx_base_inplace_opt.has_value() && dx_lora_raw_opt.has_value();
    const bool has_xd = x_in_opt.has_value() && x_drop_out_opt.has_value();
    if (!has_dx && !has_xd) return;
    const torch::Tensor& ref = has_dx ? *dx_base_inplace_opt : *x_in_opt;
    const at::cuda::CUDAGuard guard(ref.device());
    const uint64_t u_seed = static_cast<uint64_t>(seed);
    const uint64_t u_off = static_cast<uint64_t>(offset);
    if (ref.scalar_type() == torch::kBFloat16) {
        launch_philox_dropout_bwd_add_typed<__nv_bfloat16>(dx_base_inplace_opt, dx_lora_raw_opt, x_in_opt, x_drop_out_opt, p, u_seed, u_off);
    } else if (ref.scalar_type() == torch::kFloat16) {
        launch_philox_dropout_bwd_add_typed<__half>(dx_base_inplace_opt, dx_lora_raw_opt, x_in_opt, x_drop_out_opt, p, u_seed, u_off);
    } else if (ref.scalar_type() == torch::kFloat32) {
        launch_philox_dropout_bwd_add_typed<float>(dx_base_inplace_opt, dx_lora_raw_opt, x_in_opt, x_drop_out_opt, p, u_seed, u_off);
    } else {
        TORCH_CHECK(false, "Unsupported dtype for ptx_philox_dropout_bwd_add_cuda");
    }
}

void set_l2_persisting_window_cuda(torch::Tensor buf, bool enable) {
    if (!buf.is_cuda()) return;
    const int dev = buf.device().index();
    const at::cuda::CUDAGuard guard(buf.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev);
    cudaStreamAttrValue attr = {};
    if (enable) {
        size_t limit = 0;
        {
            std::lock_guard<std::mutex> lk(g_l2_persist_mu);
            auto it = g_l2_persist_limit.find(dev);
            if (it == g_l2_persist_limit.end()) {
                int max_persist = 0;
                if (cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev) == cudaSuccess && max_persist > 0) {
                    limit = std::min<size_t>(static_cast<size_t>(max_persist), 40ULL * 1024ULL * 1024ULL);
                    if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, limit) != cudaSuccess) {
                        cudaGetLastError();
                        limit = 0;
                    }
                }
                g_l2_persist_limit[dev] = limit;
            } else {
                limit = it->second;
            }
        }
        const size_t nbytes = static_cast<size_t>(buf.nbytes());
        if (limit > 0 && nbytes > 0) {
            attr.accessPolicyWindow.base_ptr = buf.data_ptr();
            attr.accessPolicyWindow.num_bytes = std::min<size_t>(nbytes, limit);
            attr.accessPolicyWindow.hitRatio = 1.0f;
            attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
            if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
                cudaGetLastError();
            }
        }
    } else {
        attr.accessPolicyWindow.num_bytes = 0;
        if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
            cudaGetLastError();
        }
        if (cudaCtxResetPersistingL2Cache() != cudaSuccess) {
            cudaGetLastError();
        }
    }
}

void compact_active_labels_cuda(
    torch::Tensor labels, torch::Tensor active_out, torch::Tensor pinned_total_cpu,
    int64_t ignore_index, int64_t vocab_size
) {
    const at::cuda::CUDAGuard guard(labels.device());
    const int64_t N = labels.numel();
    TORCH_CHECK(labels.scalar_type() == torch::kInt64 && labels.is_contiguous(), "labels must be contiguous int64");
    TORCH_CHECK(active_out.scalar_type() == torch::kInt64 && active_out.is_contiguous(), "active_out must be contiguous int64");
    TORCH_CHECK(active_out.numel() >= N, "active_out too small");
    TORCH_CHECK(!pinned_total_cpu.is_cuda() && pinned_total_cpu.scalar_type() == torch::kInt64 && pinned_total_cpu.numel() >= 1, "pinned_total_cpu must be CPU int64");
    if (N == 0) {
        pinned_total_cpu.data_ptr<int64_t>()[0] = 0;
        return;
    }
    const int32_t n_blocks = static_cast<int32_t>(std::min<int64_t>(256, (N + 255) / 256));
    const int64_t chunk_size = (N + n_blocks - 1) / n_blocks;
    auto block_counts = torch::empty({n_blocks}, labels.options().dtype(torch::kInt32));
    auto total_dev = torch::empty({1}, labels.options().dtype(torch::kInt64));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(labels.device().index());
    count_active_labels_ptx_kernel<<<n_blocks, 256, 0, stream>>>(
        labels.data_ptr<int64_t>(), block_counts.data_ptr<int32_t>(), N, ignore_index, vocab_size, chunk_size
    );
    scatter_active_labels_ptx_kernel<<<n_blocks, 256, 0, stream>>>(
        labels.data_ptr<int64_t>(), block_counts.data_ptr<int32_t>(), active_out.data_ptr<int64_t>(),
        total_dev.data_ptr<int64_t>(), N, ignore_index, vocab_size, chunk_size, n_blocks
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    TORCH_CHECK(
        cudaMemcpyAsync(pinned_total_cpu.data_ptr<int64_t>(), total_dev.data_ptr<int64_t>(), sizeof(int64_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess,
        "cudaMemcpyAsync failed in compact_active_labels_cuda"
    );
}
"""


def get_core_ptx_ext(force_reload: bool = False) -> Any:
    """Compile once and return the Hopper sm_90a PTX core extension (raises on Hopper compile failure)."""
    global _ext_module
    if not _is_hopper_cuda():
        return None
    if _ext_module is not None and not force_reload:
        return _ext_module
    with _ext_lock:
        if _ext_module is not None and not force_reload:
            return _ext_module
        header_dir = Path(__file__).resolve().parent
        header_text = (header_dir / "sm90_ptx_primitives.cuh").read_text(encoding="utf-8")
        sig = hashlib.sha256((header_text + _CORE_CPP_SRC + _CORE_CUDA_SRC).encode("utf-8")).hexdigest()[:12]
        _ext_module = load_inline(
            name=f"halo_core_sm90_ptx_ext_{sig}",
            cpp_sources=_CORE_CPP_SRC,
            cuda_sources=_CORE_CUDA_SRC,
            functions=[
                "rmsnorm_fwd_cuda",
                "rmsnorm_bwd_cuda",
                "fused_add_rmsnorm_fwd_cuda",
                "fused_add_rmsnorm_bwd_cuda",
                "rope_qk_cuda",
                "glu_act_fwd_cuda",
                "glu_act_bwd_cuda",
                "rowwise_softcap_ce_inplace_cuda",
                "packed_swiglu_fwd_cuda",
                "packed_swiglu_bwd_recompute_cuda",
                "qkv_qknorm_rope_bshd_fwd_cuda",
                "qkv_qknorm_rope_bshd_bwd_cuda",
                "ptx_philox_dropout_fwd_cuda",
                "ptx_philox_dropout_bwd_add_cuda",
                "set_l2_persisting_window_cuda",
                "compact_active_labels_cuda",
            ],
            extra_include_paths=[str(header_dir)],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-O3"],
            with_cuda=True,
            verbose=False,
        )
        return _ext_module


def warm_core_ptx_ext() -> Any:
    """Pre-compile/load the Hopper PTX core extension (no-op on non-Hopper GPUs)."""
    return get_core_ptx_ext()


def _can_use_ptx_cuda(t: torch.Tensor) -> bool:
    return t.is_cuda and t.dtype in _CUDA_PTX_DTYPES and get_core_ptx_ext() is not None


def _work_dtype(x: torch.Tensor) -> torch.dtype:
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def _eager_rmsnorm_fwd(
    x_2d: torch.Tensor, weight: torch.Tensor | None, eps: float, weight_offset: float, mul_in_fp32: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    w_dt = _work_dtype(x_2d)
    xf = x_2d.to(w_dt)
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    xh = xf * rstd
    if weight is not None:
        wf = weight.to(w_dt) + float(weight_offset)
        y = (xh * wf).to(x_2d.dtype) if mul_in_fp32 or w_dt == torch.float64 else xh.to(x_2d.dtype) * wf.to(x_2d.dtype)
    else:
        y = xh.to(x_2d.dtype)
    return y, rstd.squeeze(-1)


def _eager_rmsnorm_bwd(
    dy_2d: torch.Tensor,
    dh_2d: torch.Tensor | None,
    x_2d: torch.Tensor,
    weight: torch.Tensor | None,
    rstd: torch.Tensor,
    weight_offset: float,
    need_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    w_dt = _work_dtype(x_2d)
    xf, dyf = x_2d.to(w_dt), dy_2d.to(w_dt)
    rf = rstd.to(w_dt).unsqueeze(-1)
    xh = xf * rf
    g = dyf * (weight.to(w_dt) + float(weight_offset)) if weight is not None else dyf
    c1 = (g * xh).mean(dim=-1, keepdim=True)
    dxf = rf * (g - xh * c1)
    if dh_2d is not None:
        dxf = dxf + dh_2d.to(w_dt)
    dw = (dyf * xh).sum(dim=0).to(weight.dtype) if (weight is not None and need_dw) else None
    return dxf.to(x_2d.dtype), dw


class _PTXRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, weight: torch.Tensor | None, eps: float, weight_offset: float, mul_in_fp32: bool
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        w_c = weight.contiguous().to(x_2d.dtype) if weight is not None else None
        if _can_use_ptx_cuda(x_2d):
            y_2d, rstd = get_core_ptx_ext().rmsnorm_fwd_cuda(
                x_2d, w_c, float(eps), float(weight_offset), bool(mul_in_fp32)
            )
        else:
            y_2d, rstd = _eager_rmsnorm_fwd(x_2d, w_c, float(eps), float(weight_offset), bool(mul_in_fp32))
        ctx.save_for_backward(x_2d, w_c if w_c is not None else torch.empty(0, device=x_2d.device), rstd)
        ctx.has_weight = weight is not None
        ctx.weight_dtype = weight.dtype if weight is not None else None
        ctx.weight_offset = float(weight_offset)
        ctx.orig_shape = orig_shape
        return y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        x_2d, w_saved, rstd = ctx.saved_tensors
        w_c = w_saved if ctx.has_weight else None
        dy_2d = dy.contiguous().to(x_2d.dtype).view(-1, ctx.orig_shape[-1])
        need_dw = bool(ctx.has_weight and ctx.needs_input_grad[1])
        if _can_use_ptx_cuda(x_2d):
            dx_2d, dw_out = get_core_ptx_ext().rmsnorm_bwd_cuda(dy_2d, x_2d, w_c, rstd, ctx.weight_offset, need_dw)
            dw = dw_out.to(ctx.weight_dtype) if (need_dw and dw_out is not None and dw_out.numel() > 0) else None
        else:
            dx_2d, dw_raw = _eager_rmsnorm_bwd(dy_2d, None, x_2d, w_c, rstd, ctx.weight_offset, need_dw)
            dw = dw_raw.to(ctx.weight_dtype) if (dw_raw is not None and ctx.weight_dtype is not None) else None
        return dx_2d.view(ctx.orig_shape), dw, None, None, None


class _PTXFusedAddRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor | None,
        eps: float,
        weight_offset: float,
        mul_in_fp32: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = x.shape
        x_2d = x.contiguous().view(-1, orig_shape[-1])
        r_2d = residual.contiguous().to(x_2d.dtype).view(-1, orig_shape[-1])
        w_c = weight.contiguous().to(x_2d.dtype) if weight is not None else None
        if _can_use_ptx_cuda(x_2d):
            y_2d, h_2d, rstd = get_core_ptx_ext().fused_add_rmsnorm_fwd_cuda(
                x_2d, r_2d, w_c, float(eps), float(weight_offset), bool(mul_in_fp32)
            )
        else:
            h_2d = x_2d + r_2d
            y_2d, rstd = _eager_rmsnorm_fwd(h_2d, w_c, float(eps), float(weight_offset), bool(mul_in_fp32))
        ctx.save_for_backward(h_2d, w_c if w_c is not None else torch.empty(0, device=x_2d.device), rstd)
        ctx.has_weight = weight is not None
        ctx.weight_dtype = weight.dtype if weight is not None else None
        ctx.res_dtype = residual.dtype
        ctx.weight_offset = float(weight_offset)
        ctx.orig_shape = orig_shape
        return y_2d.view(orig_shape), h_2d.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor, dh: torch.Tensor | None):
        h_2d, w_saved, rstd = ctx.saved_tensors
        w_c = w_saved if ctx.has_weight else None
        dim = ctx.orig_shape[-1]
        dy_2d = dy.contiguous().to(h_2d.dtype).view(-1, dim)
        dh_2d = dh.contiguous().to(h_2d.dtype).view(-1, dim) if dh is not None else None
        need_dw = bool(ctx.has_weight and ctx.needs_input_grad[2])
        if _can_use_ptx_cuda(h_2d):
            dx_2d, dw_out = get_core_ptx_ext().fused_add_rmsnorm_bwd_cuda(
                dy_2d, dh_2d, h_2d, w_c, rstd, ctx.weight_offset, need_dw
            )
            dw = dw_out.to(ctx.weight_dtype) if (need_dw and dw_out is not None and dw_out.numel() > 0) else None
        else:
            dx_2d, dw_raw = _eager_rmsnorm_bwd(dy_2d, dh_2d, h_2d, w_c, rstd, ctx.weight_offset, need_dw)
            dw = dw_raw.to(ctx.weight_dtype) if (dw_raw is not None and ctx.weight_dtype is not None) else None
        dx = dx_2d.view(ctx.orig_shape)
        dr = dx if dx.dtype == ctx.res_dtype else dx.to(ctx.res_dtype)
        return dx, dr, dw, None, None, None


def ptx_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    *,
    weight_offset: float = 0.0,
    mul_in_fp32: bool = False,
) -> torch.Tensor:
    """Hopper PTX RMSNorm supporting both llama and gemma casting modes."""
    x_l = _unwrap_local_tensor(x)
    w_l = _unwrap_local_tensor(weight)
    assert x_l is not None
    return _PTXRMSNormFn.apply(x_l, w_l, float(eps), float(weight_offset), bool(mul_in_fp32))


def ptx_fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    *,
    weight_offset: float = 0.0,
    mul_in_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused residual add + RMSNorm returning ``(normed, updated_residual)``."""
    x_l = _unwrap_local_tensor(x)
    r_l = _unwrap_local_tensor(residual)
    w_l = _unwrap_local_tensor(weight)
    assert x_l is not None and r_l is not None
    return _PTXFusedAddRMSNormFn.apply(x_l, r_l, w_l, float(eps), float(weight_offset), bool(mul_in_fp32))


def _normalize_cos_sin_3d(
    cos: torch.Tensor, sin: torch.Tensor, bsz: int, seq_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    c = cos
    s = sin
    if c.ndim == 2:
        c = c.unsqueeze(0)
        s = s.unsqueeze(0)
    elif c.ndim == 4:
        c = c.squeeze(1) if c.shape[1] == 1 else c.squeeze(2)
        s = s.squeeze(1) if s.shape[1] == 1 else s.squeeze(2)
    if c.shape[0] not in (1, bsz) or c.shape[1] != seq_len:
        raise ValueError(f"cos/sin shape {tuple(c.shape)} incompatible with B={bsz}, S={seq_len}")
    return c.contiguous(), s.contiguous()


def _eager_rope_one(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    rot_dim: int,
    interleaved: bool,
    seq_first: bool,
    is_bwd: bool,
) -> torch.Tensor:
    w_dt = _work_dtype(x)
    xf = x.to(w_dt)
    c = cos.to(w_dt).unsqueeze(2 if seq_first else 1)
    s = sin.to(w_dt).unsqueeze(2 if seq_first else 1)
    half = rot_dim // 2
    x_rot = xf[..., :rot_dim]
    x0, x1 = (x_rot[..., 0::2], x_rot[..., 1::2]) if interleaved else (x_rot[..., :half], x_rot[..., half:])
    c0 = c[..., :half] if c.shape[-1] == half else (c[..., 0::2] if interleaved else c[..., :half])
    s0 = s[..., :half] if s.shape[-1] == half else (s[..., 0::2] if interleaved else s[..., :half])
    y0, y1 = (x0 * c0 + x1 * s0, -x0 * s0 + x1 * c0) if is_bwd else (x0 * c0 - x1 * s0, x1 * c0 + x0 * s0)
    y_rot = torch.stack((y0, y1), dim=-1).flatten(-2) if interleaved else torch.cat((y0, y1), dim=-1)
    y = torch.cat((y_rot, xf[..., rot_dim:]), dim=-1) if rot_dim < xf.shape[-1] else y_rot
    return y.to(x.dtype)


class _PTXRoPEQKFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        rot_dim: int,
        interleaved: bool,
        seq_first: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = q.shape[0]
        seq_len = q.shape[1] if seq_first else q.shape[2]
        c3, s3 = _normalize_cos_sin_3d(cos, sin, bsz, seq_len)
        if _can_use_ptx_cuda(q) and k.dtype == q.dtype:
            c3_t, s3_t = c3.to(q.dtype).contiguous(), s3.to(q.dtype).contiguous()
            q_out, k_out = get_core_ptx_ext().rope_qk_cuda(
                q, k, c3_t, s3_t, int(rot_dim), bool(interleaved), bool(seq_first), False
            )
            ctx.save_for_backward(c3_t, s3_t)
        else:
            q_out = _eager_rope_one(q, c3, s3, int(rot_dim), bool(interleaved), bool(seq_first), False)
            k_out = _eager_rope_one(k, c3, s3, int(rot_dim), bool(interleaved), bool(seq_first), False)
            ctx.save_for_backward(c3, s3)
        ctx.rot_dim = int(rot_dim)
        ctx.interleaved = bool(interleaved)
        ctx.seq_first = bool(seq_first)
        return q_out, k_out

    @staticmethod
    def backward(ctx: Any, dq: torch.Tensor, dk: torch.Tensor):
        c3, s3 = ctx.saved_tensors
        if _can_use_ptx_cuda(dq) and dk.dtype == dq.dtype:
            dq_in, dk_in = get_core_ptx_ext().rope_qk_cuda(
                dq, dk, c3, s3, ctx.rot_dim, ctx.interleaved, ctx.seq_first, True
            )
        else:
            dq_in = _eager_rope_one(dq, c3, s3, ctx.rot_dim, ctx.interleaved, ctx.seq_first, True)
            dk_in = _eager_rope_one(dk, c3, s3, ctx.rot_dim, ctx.interleaved, ctx.seq_first, True)
        return dq_in, dk_in, None, None, None, None, None


def ptx_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop-in replacement for transformers ``apply_rotary_pos_emb`` backed by Hopper PTX RoPE."""
    del position_ids
    q_l, k_l = _unwrap_local_tensor(q), _unwrap_local_tensor(k)
    c_l, s_l = _unwrap_local_tensor(cos), _unwrap_local_tensor(sin)
    assert q_l is not None and k_l is not None and c_l is not None and s_l is not None
    return _PTXRoPEQKFn.apply(q_l, k_l, c_l, s_l, int(q_l.shape[-1]), False, unsqueeze_dim == 2)


class _PTXFusedGLUActFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, gate: torch.Tensor, up: torch.Tensor, act_kind: int) -> torch.Tensor:
        g_c, u_c = gate.contiguous(), up.contiguous().to(gate.dtype)
        if _can_use_ptx_cuda(g_c):
            out = get_core_ptx_ext().glu_act_fwd_cuda(g_c, u_c, int(act_kind))
        else:
            gf, uf = g_c.float(), u_c.float()
            act = (
                torch.nn.functional.silu(gf)
                if act_kind == GLU_ACT_SWIGLU
                else torch.nn.functional.gelu(gf, approximate="tanh")
            )
            out = (act * uf).to(g_c.dtype)
        ctx.save_for_backward(g_c, u_c)
        ctx.act_kind = int(act_kind)
        return out

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor):
        g_c, u_c = ctx.saved_tensors
        do_c = dout.contiguous().to(g_c.dtype)
        if _can_use_ptx_cuda(g_c):
            dg, du = get_core_ptx_ext().glu_act_bwd_cuda(do_c, g_c, u_c, ctx.act_kind)
        else:
            gf = g_c.float().detach().requires_grad_(True)
            uf = u_c.float().detach().requires_grad_(True)
            act = (
                torch.nn.functional.silu(gf)
                if ctx.act_kind == GLU_ACT_SWIGLU
                else torch.nn.functional.gelu(gf, approximate="tanh")
            )
            dg_f, du_f = torch.autograd.grad(act * uf, (gf, uf), do_c.float())
            dg, du = dg_f.to(g_c.dtype), du_f.to(u_c.dtype)
        return dg, du, None


def ptx_fused_glu_act(gate: torch.Tensor, up: torch.Tensor, act_kind: int = GLU_ACT_SWIGLU) -> torch.Tensor:
    """Vectorized Hopper PTX SwiGLU/GeGLU activation-and-multiply."""
    g_l, u_l = _unwrap_local_tensor(gate), _unwrap_local_tensor(up)
    assert g_l is not None and u_l is not None
    return _PTXFusedGLUActFn.apply(g_l, u_l, int(act_kind))


class _PTXFusedPackedSwiGLUMLPFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, w_gu: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        h_dim = orig_shape[-1]
        x_2d = x.contiguous().view(-1, h_dim)
        w_gu_c = w_gu if w_gu.dtype == x_2d.dtype else w_gu.to(x_2d.dtype)
        w_down_c = w_down if w_down.dtype == x_2d.dtype else w_down.to(x_2d.dtype)
        gu = torch.mm(x_2d, w_gu_c.t())
        if _can_use_ptx_cuda(gu):
            h = get_core_ptx_ext().packed_swiglu_fwd_cuda(gu)
        else:
            inter_dim = gu.shape[-1] // 2
            h = (torch.nn.functional.silu(gu[:, :inter_dim].float()) * gu[:, inter_dim:].float()).to(gu.dtype)
        out = torch.mm(h, w_down_c.t())
        ctx.save_for_backward(x_2d, gu, w_gu_c, w_down_c)
        ctx.orig_shape = orig_shape
        ctx.w_gu_dtype = w_gu.dtype
        ctx.w_down_dtype = w_down.dtype
        return out.view(orig_shape)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor):
        x_2d, gu, w_gu_c, w_down_c = ctx.saved_tensors
        h_dim = ctx.orig_shape[-1]
        dy_2d = dy.contiguous().to(x_2d.dtype).view(-1, h_dim)
        dh = torch.mm(dy_2d, w_down_c)
        need_h = bool(ctx.needs_input_grad[2])
        if _can_use_ptx_cuda(gu):
            dgu, h = get_core_ptx_ext().packed_swiglu_bwd_recompute_cuda(dh, gu, need_h)
        else:
            inter_dim = gu.shape[-1] // 2
            gf = gu[:, :inter_dim].float().detach().requires_grad_(True)
            uf = gu[:, inter_dim:].float().detach().requires_grad_(True)
            hf = torch.nn.functional.silu(gf) * uf
            dg_f, du_f = torch.autograd.grad(hf, (gf, uf), dh.float())
            h = hf.detach().to(gu.dtype) if need_h else None
            dgu = torch.cat((dg_f.to(gu.dtype), du_f.to(gu.dtype)), dim=-1)
        dw_down = None
        if need_h and h is not None:
            dw_down = torch.mm(dy_2d.t(), h)
            if dw_down.dtype != ctx.w_down_dtype:
                dw_down = dw_down.to(ctx.w_down_dtype)
        del h, dh
        dx = torch.mm(dgu, w_gu_c).view(ctx.orig_shape) if ctx.needs_input_grad[0] else None
        dw_gu = None
        if ctx.needs_input_grad[1]:
            dw_gu = torch.mm(dgu.t(), x_2d)
            if dw_gu.dtype != ctx.w_gu_dtype:
                dw_gu = dw_gu.to(ctx.w_gu_dtype)
        del dgu
        return dx, dw_gu, dw_down


def ptx_fused_packed_swiglu_mlp(x: torch.Tensor, w_gu: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    """Fused gate_up GEMM + packed PTX SwiGLU + down GEMM (recomputes H in backward to save [M, I] VRAM/layer)."""
    return _PTXFusedPackedSwiGLUMLPFn.apply(x, w_gu, w_down)


class _PTXQKVQKNormRoPEBSHDFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        qkv: torch.Tensor,
        qw: torch.Tensor | None,
        kw: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        eps: float,
        weight_offset: float,
        mul_in_fp32: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = qkv.shape
        qkv_c = qkv.contiguous()
        c3, s3 = _normalize_cos_sin_3d(cos, sin, bsz, seq_len)
        qw_c = qw.contiguous().to(qkv_c.dtype) if qw is not None else None
        kw_c = kw.contiguous().to(qkv_c.dtype) if kw is not None else None
        if _can_use_ptx_cuda(qkv_c):
            c3_t, s3_t = c3.to(qkv_c.dtype).contiguous(), s3.to(qkv_c.dtype).contiguous()
            q_out, k_out, v_out, rstd_q, rstd_k = get_core_ptx_ext().qkv_qknorm_rope_bshd_fwd_cuda(
                qkv_c,
                qw_c,
                kw_c,
                c3_t,
                s3_t,
                int(num_q_heads),
                int(num_kv_heads),
                int(head_dim),
                float(eps),
                float(weight_offset),
                bool(mul_in_fp32),
            )
            ctx.save_for_backward(
                qkv_c,
                qw_c if qw_c is not None else torch.empty(0, device=qkv_c.device),
                kw_c if kw_c is not None else torch.empty(0, device=qkv_c.device),
                rstd_q,
                rstd_k,
                c3_t,
                s3_t,
            )
        else:
            q_dim, kv_dim = num_q_heads * head_dim, num_kv_heads * head_dim
            q_raw = qkv_c[..., :q_dim].view(bsz, seq_len, num_q_heads, head_dim)
            k_raw = qkv_c[..., q_dim : q_dim + kv_dim].view(bsz, seq_len, num_kv_heads, head_dim)
            v_out = qkv_c[..., q_dim + kv_dim :].view(bsz, seq_len, num_kv_heads, head_dim).contiguous()
            if qw_c is not None:
                qn_2d, rq = _eager_rmsnorm_fwd(
                    q_raw.contiguous().view(-1, head_dim), qw_c, float(eps), float(weight_offset), bool(mul_in_fp32)
                )
                qn, rstd_q = qn_2d.view_as(q_raw), rq.view(bsz, seq_len, num_q_heads)
            else:
                qn, rstd_q = (
                    q_raw,
                    torch.ones((bsz, seq_len, num_q_heads), device=qkv_c.device, dtype=_work_dtype(qkv_c)),
                )
            if kw_c is not None:
                kn_2d, rk = _eager_rmsnorm_fwd(
                    k_raw.contiguous().view(-1, head_dim), kw_c, float(eps), float(weight_offset), bool(mul_in_fp32)
                )
                kn, rstd_k = kn_2d.view_as(k_raw), rk.view(bsz, seq_len, num_kv_heads)
            else:
                kn, rstd_k = (
                    k_raw,
                    torch.ones((bsz, seq_len, num_kv_heads), device=qkv_c.device, dtype=_work_dtype(qkv_c)),
                )
            q_out = _eager_rope_one(qn, c3, s3, int(head_dim), False, True, False).contiguous()
            k_out = _eager_rope_one(kn, c3, s3, int(head_dim), False, True, False).contiguous()
            ctx.save_for_backward(
                qkv_c,
                qw_c if qw_c is not None else torch.empty(0, device=qkv_c.device),
                kw_c if kw_c is not None else torch.empty(0, device=qkv_c.device),
                rstd_q,
                rstd_k,
                c3,
                s3,
            )
        ctx.has_qw = qw is not None
        ctx.has_kw = kw is not None
        ctx.qw_dtype = qw.dtype if qw is not None else None
        ctx.kw_dtype = kw.dtype if kw is not None else None
        ctx.num_q_heads = int(num_q_heads)
        ctx.num_kv_heads = int(num_kv_heads)
        ctx.head_dim = int(head_dim)
        ctx.weight_offset = float(weight_offset)
        return q_out, k_out, v_out

    @staticmethod
    def backward(ctx: Any, dq_out: torch.Tensor, dk_out: torch.Tensor, dv_out: torch.Tensor):
        qkv_c, qw_s, kw_s, rstd_q, rstd_k, c3, s3 = ctx.saved_tensors
        qw_c = qw_s if ctx.has_qw else None
        kw_c = kw_s if ctx.has_kw else None
        need_dwq = bool(ctx.has_qw and ctx.needs_input_grad[1])
        need_dwk = bool(ctx.has_kw and ctx.needs_input_grad[2])
        dq_c, dk_c, dv_c = (
            dq_out.contiguous().to(qkv_c.dtype),
            dk_out.contiguous().to(qkv_c.dtype),
            dv_out.contiguous().to(qkv_c.dtype),
        )
        if _can_use_ptx_cuda(qkv_c):
            dqkv, dwq_o, dwk_o = get_core_ptx_ext().qkv_qknorm_rope_bshd_bwd_cuda(
                dq_c,
                dk_c,
                dv_c,
                qkv_c,
                qw_c,
                kw_c,
                rstd_q,
                rstd_k,
                c3,
                s3,
                ctx.num_q_heads,
                ctx.num_kv_heads,
                ctx.head_dim,
                ctx.weight_offset,
                need_dwq,
                need_dwk,
            )
            dwq = dwq_o.to(ctx.qw_dtype) if (need_dwq and dwq_o is not None and dwq_o.numel() > 0) else None
            dwk = dwk_o.to(ctx.kw_dtype) if (need_dwk and dwk_o is not None and dwk_o.numel() > 0) else None
        else:
            bsz, seq_len, _ = qkv_c.shape
            hdim = ctx.head_dim
            q_dim, kv_dim = ctx.num_q_heads * hdim, ctx.num_kv_heads * hdim
            q_raw = qkv_c[..., :q_dim].view(bsz, seq_len, ctx.num_q_heads, hdim)
            k_raw = qkv_c[..., q_dim : q_dim + kv_dim].view(bsz, seq_len, ctx.num_kv_heads, hdim)
            dq_unrot = _eager_rope_one(dq_c, c3, s3, hdim, False, True, True).contiguous()
            dk_unrot = _eager_rope_one(dk_c, c3, s3, hdim, False, True, True).contiguous()
            if qw_c is not None:
                dq_2d, dwq_r = _eager_rmsnorm_bwd(
                    dq_unrot.view(-1, hdim),
                    None,
                    q_raw.contiguous().view(-1, hdim),
                    qw_c,
                    rstd_q.reshape(-1),
                    ctx.weight_offset,
                    need_dwq,
                )
                dq_in = dq_2d.view(bsz, seq_len, q_dim)
                dwq = dwq_r.to(ctx.qw_dtype) if (dwq_r is not None and ctx.qw_dtype is not None) else None
            else:
                dq_in, dwq = dq_unrot.view(bsz, seq_len, q_dim), None
            if kw_c is not None:
                dk_2d, dwk_r = _eager_rmsnorm_bwd(
                    dk_unrot.view(-1, hdim),
                    None,
                    k_raw.contiguous().view(-1, hdim),
                    kw_c,
                    rstd_k.reshape(-1),
                    ctx.weight_offset,
                    need_dwk,
                )
                dk_in = dk_2d.view(bsz, seq_len, kv_dim)
                dwk = dwk_r.to(ctx.kw_dtype) if (dwk_r is not None and ctx.kw_dtype is not None) else None
            else:
                dk_in, dwk = dk_unrot.view(bsz, seq_len, kv_dim), None
            dqkv = torch.cat((dq_in, dk_in, dv_c.view(bsz, seq_len, kv_dim)), dim=-1)
        return dqkv, dwq, dwk, None, None, None, None, None, None, None, None


def ptx_qkv_qknorm_rope_bshd(
    qkv: torch.Tensor,
    qw: torch.Tensor | None,
    kw: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    eps: float = 1e-6,
    *,
    weight_offset: float = 0.0,
    mul_in_fp32: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch QKV split + QK-RMSNorm + RoPE returning contiguous BSHD ``(q, k, v)``."""
    return _PTXQKVQKNormRoPEBSHDFn.apply(
        qkv,
        qw,
        kw,
        cos,
        sin,
        int(num_q_heads),
        int(num_kv_heads),
        int(head_dim),
        float(eps),
        float(weight_offset),
        bool(mul_in_fp32),
    )


# ============================================================================
# 7. Zero-Sync Chunked cuBLAS + L2-Pinned Base-2 Softcap CE + Token Accuracy
# ============================================================================


L2_PINNED_CHUNK_BUFFER_BYTES = 38 * 1024 * 1024
L2_PERSIST_MAX_BYTES = 40 * 1024 * 1024
_label_stream_state: dict[int, tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event, torch.Tensor]] = {}


def launch_async_active_labels(
    *,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    vocab_size: int,
    ignore_index: int = LABEL_IGNORE_INDEX,
    logits_to_keep: int | torch.Tensor = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.cuda.Event, torch.Tensor, int] | None:
    """Overlap 0-atomic active-label compaction on a side stream behind backbone layers (0 main-stream sync)."""
    if logits_to_keep != 0:
        return None
    ext = get_core_ptx_ext()
    if ext is None:
        return None
    raw = shift_labels if shift_labels is not None else (labels[..., 1:] if labels is not None else None)
    raw_l = _unwrap_local_tensor(raw)
    if raw_l is None or not raw_l.is_cuda or raw_l.numel() == 0:
        return None
    dev_idx = int(raw_l.device.index or 0)
    state = _label_stream_state.get(dev_idx)
    if state is None:
        side_stream = torch.cuda.Stream(device=raw_l.device)
        ready_evt = torch.cuda.Event()
        done_evt = torch.cuda.Event()
        pinned_total = torch.zeros((1,), dtype=torch.int64, pin_memory=True)
        state = (side_stream, ready_evt, done_evt, pinned_total)
        _label_stream_state[dev_idx] = state
    side_stream, ready_evt, done_evt, pinned_total = state
    y_flat = raw_l.reshape(-1).to(dtype=torch.int64).contiguous()
    n_total = int(y_flat.numel())
    active_buf = torch.empty((n_total,), device=y_flat.device, dtype=torch.int64)
    main_stream = torch.cuda.current_stream(raw_l.device)
    ready_evt.record(main_stream)
    y_flat.record_stream(side_stream)
    active_buf.record_stream(side_stream)
    with torch.cuda.stream(side_stream):
        side_stream.wait_event(ready_evt)
        ext.compact_active_labels_cuda(y_flat, active_buf, pinned_total, int(ignore_index), int(vocab_size))
        done_evt.record(side_stream)
    return (active_buf, pinned_total, done_evt, y_flat, n_total)


def finish_async_active_labels(
    handle: tuple[torch.Tensor, torch.Tensor, torch.cuda.Event, torch.Tensor, int] | None,
) -> tuple[torch.Tensor, int, int] | None:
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


def _resolve_chunk_buffer_budget(device: torch.device, override_bytes: int | None = None) -> tuple[int, int]:
    if override_bytes is not None:
        return max(16 * 1024 * 1024, int(override_bytes)), MIN_DYNAMIC_CHUNK_ROWS
    if device.type == "cuda":
        total_hbm = torch.cuda.get_device_properties(device).total_memory
        if total_hbm >= 70 * (1024**3):
            free_driver, _ = torch.cuda.mem_get_info(device)
            cached_free = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
            avail = free_driver + cached_free
            if avail >= 6 * (1024**3):
                return HIGH_HEADROOM_CHUNK_BUFFER_BYTES, MIN_DYNAMIC_CHUNK_ROWS
            if avail >= 4 * (1024**3):
                return MAX_CHUNK_BUFFER_BYTES, MIN_DYNAMIC_CHUNK_ROWS
            return L2_PINNED_CHUNK_BUFFER_BYTES, 32
        if total_hbm >= 40 * (1024**3):
            return MAX_CHUNK_BUFFER_BYTES, MIN_DYNAMIC_CHUNK_ROWS
    return LOW_VRAM_CHUNK_BUFFER_BYTES, MIN_DYNAMIC_CHUNK_ROWS


def _accum_weight_grad(grad_w_accum: torch.Tensor, dx_c: torch.Tensor, h_c: torch.Tensor, *, is_first: bool) -> None:
    if dx_c.dtype == grad_w_accum.dtype:
        if is_first:
            torch.mm(dx_c.t(), h_c, out=grad_w_accum)
        else:
            grad_w_accum.addmm_(dx_c.t(), h_c)
    else:
        acc_dt = grad_w_accum.dtype
        if is_first:
            torch.mm(dx_c.to(acc_dt).t(), h_c.to(acc_dt), out=grad_w_accum)
        else:
            grad_w_accum.addmm_(dx_c.to(acc_dt).t(), h_c.to(acc_dt))


class _PTXChunkedSoftcapCEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        softcap: float | None,
        unpadded_vocab_size: int | None,
        logit_scale: float | None,
        ignore_index: int,
        reduction: str,
        chunk_rows: int,
        active_indices: torch.Tensor | None,
        n_active_hint: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        orig_hidden_shape = hidden.shape
        hidden_dim = orig_hidden_shape[-1]
        full_vocab = weight.shape[0]
        h_flat = hidden.reshape(-1, hidden_dim)
        y_flat = labels.reshape(-1).to(dtype=torch.long)
        n_total = h_flat.shape[0]

        v_eff = (
            int(unpadded_vocab_size)
            if unpadded_vocab_size is not None and 0 < int(unpadded_vocab_size) < full_vocab
            else full_vocab
        )
        w_eff = weight[:v_eff] if v_eff < full_vocab else weight
        gemm_dt = h_flat.dtype if (h_flat.is_cuda and h_flat.dtype in _TENSOR_CORE_HALF_DTYPES) else torch.float32
        acc_dt = torch.float32

        need_dh = bool(ctx.needs_input_grad[0])
        need_dw = bool(ctx.needs_input_grad[1])
        write_grad = need_dh or need_dw

        use_compacted = active_indices is not None and 0 <= n_active_hint < n_total
        if use_compacted and n_active_hint == 0:
            zero_loss = torch.zeros((), device=h_flat.device, dtype=acc_dt)
            zero_acc = torch.zeros((), device=h_flat.device, dtype=acc_dt)
            inv_denom = torch.ones((), device=h_flat.device, dtype=acc_dt)
            grad_h_flat = (
                torch.zeros((n_total, hidden_dim), device=h_flat.device, dtype=gemm_dt)
                if (write_grad and need_dh)
                else None
            )
            grad_w_accum = (
                torch.zeros((v_eff, hidden_dim), device=weight.device, dtype=weight.dtype)
                if (write_grad and need_dw)
                else None
            )
            ctx.mark_non_differentiable(zero_acc)
            ctx.save_for_backward(grad_h_flat, grad_w_accum, inv_denom)
            ctx.orig_hidden_shape = orig_hidden_shape
            ctx.hidden_dtype = hidden.dtype
            ctx.weight_dtype = weight.dtype
            ctx.full_vocab = full_vocab
            ctx.v_eff = v_eff
            return zero_loss, zero_acc

        if use_compacted and active_indices is not None:
            h_work = h_flat.index_select(0, active_indices)
            y_work = y_flat.index_select(0, active_indices)
            n_work = int(n_active_hint)
        else:
            h_work = h_flat
            y_work = y_flat
            n_work = n_total

        buf_budget, min_chunk = _resolve_chunk_buffer_budget(h_work.device)
        row_bytes = max(1, v_eff * torch.empty((), dtype=gemm_dt).element_size())
        eff_chunk = max(1, min(int(chunk_rows), max(min_chunk, buf_budget // row_bytes)))

        w_compute = (w_eff if w_eff.dtype == gemm_dt else w_eff.to(gemm_dt)).contiguous()
        has_softcap = softcap is not None and float(softcap) > 0.0
        cap_val = float(softcap) if has_softcap and softcap is not None else 1.0
        has_lscale = logit_scale is not None and float(logit_scale) != 1.0
        lscale_val = float(logit_scale) if has_lscale and logit_scale is not None else 1.0

        loss_work = torch.zeros((n_work,), device=h_work.device, dtype=acc_dt)
        correct_work = torch.zeros((n_work,), device=h_work.device, dtype=acc_dt)
        grad_h_work = (
            torch.empty((n_work, hidden_dim), device=h_work.device, dtype=gemm_dt)
            if (write_grad and need_dh)
            else None
        )
        if write_grad and need_dw:
            dw_dt = gemm_dt if (weight.dtype == gemm_dt and gemm_dt in _TENSOR_CORE_HALF_DTYPES) else acc_dt
            grad_w_accum = (
                torch.empty((v_eff, hidden_dim), device=weight.device, dtype=dw_dt)
                if n_work > 0
                else torch.zeros((v_eff, hidden_dim), device=weight.device, dtype=dw_dt)
            )
        else:
            grad_w_accum = None

        ext = get_core_ptx_ext() if (h_work.is_cuda and gemm_dt in _CUDA_PTX_DTYPES) else None
        if n_work > 0:
            logits_buf = torch.empty((min(n_work, eff_chunk), v_eff), device=h_work.device, dtype=gemm_dt)
            pin_buf = (
                logits_buf
                if (ext is not None and logits_buf.nbytes <= L2_PERSIST_MAX_BYTES)
                else (
                    h_work
                    if (ext is not None and h_work.is_contiguous() and h_work.nbytes <= L2_PERSIST_MAX_BYTES)
                    else None
                )
            )
            if pin_buf is not None:
                ext.set_l2_persisting_window_cuda(pin_buf, True)
            try:
                for start in range(0, n_work, eff_chunk):
                    end = min(start + eff_chunk, n_work)
                    h_c = (
                        h_work[start:end] if h_work.dtype == gemm_dt else h_work[start:end].to(gemm_dt)
                    ).contiguous()
                    y_c = y_work[start:end].contiguous()
                    logits_c = logits_buf[: end - start]
                    torch.mm(h_c, w_compute.t(), out=logits_c)
                    if ext is not None:
                        ext.rowwise_softcap_ce_inplace_cuda(
                            logits_c,
                            y_c,
                            loss_work[start:end],
                            correct_work[start:end],
                            int(ignore_index),
                            cap_val,
                            has_softcap,
                            lscale_val,
                            has_lscale,
                            write_grad,
                        )
                    else:
                        x_f = logits_c.float() * (lscale_val if has_lscale else 1.0)
                        t_f = torch.tanh(x_f / cap_val) if has_softcap else None
                        z_f = cap_val * t_f if t_f is not None else x_f
                        valid = (y_c != ignore_index) & (y_c >= 0) & (y_c < v_eff)
                        safe_y = torch.where(valid, y_c, 0)
                        lse = torch.logsumexp(z_f, dim=-1)
                        z_y = z_f.gather(1, safe_y.unsqueeze(1)).squeeze(1)
                        loss_work[start:end] = torch.where(valid, lse - z_y, torch.zeros_like(lse))
                        correct_work[start:end] = torch.where(
                            valid, (z_f.argmax(dim=-1) == safe_y).float(), torch.zeros_like(lse)
                        )
                        if write_grad:
                            probs = torch.exp(z_f - lse.unsqueeze(1))
                            probs.scatter_add_(1, safe_y.unsqueeze(1), -valid.float().unsqueeze(1))
                            dx_f = probs * (1.0 - t_f * t_f) if t_f is not None else probs
                            if has_lscale:
                                dx_f = dx_f * lscale_val
                            logits_c.copy_(
                                torch.where(valid.unsqueeze(1), dx_f, torch.zeros_like(dx_f)).to(logits_c.dtype)
                            )
                    if write_grad:
                        if need_dh and grad_h_work is not None:
                            torch.mm(logits_c, w_compute, out=grad_h_work[start:end])
                        if need_dw and grad_w_accum is not None:
                            _accum_weight_grad(grad_w_accum, logits_c, h_c, is_first=(start == 0))
            finally:
                if pin_buf is not None:
                    ext.set_l2_persisting_window_cuda(pin_buf, False)
            del logits_buf

        if use_compacted and grad_h_work is not None and active_indices is not None:
            grad_h_flat = torch.zeros((n_total, hidden_dim), device=h_flat.device, dtype=gemm_dt)
            grad_h_flat.index_copy_(0, active_indices, grad_h_work)
            del grad_h_work
        else:
            grad_h_flat = grad_h_work

        if use_compacted:
            denom_safe = torch.tensor(float(max(1, n_work)), device=h_flat.device, dtype=acc_dt)
        else:
            valid_count = ((y_flat != ignore_index) & (y_flat >= 0) & (y_flat < v_eff)).to(acc_dt).sum()
            denom_safe = valid_count.clamp(min=1.0)
        token_accuracy = correct_work.sum() / denom_safe
        total_loss = loss_work.sum()
        if reduction == "mean":
            inv_denom = denom_safe.reciprocal()
            out_loss = total_loss * inv_denom
        else:
            inv_denom = torch.ones((), device=h_flat.device, dtype=acc_dt)
            out_loss = total_loss

        ctx.mark_non_differentiable(token_accuracy)
        ctx.save_for_backward(grad_h_flat, grad_w_accum, inv_denom)
        ctx.orig_hidden_shape = orig_hidden_shape
        ctx.hidden_dtype = hidden.dtype
        ctx.weight_dtype = weight.dtype
        ctx.full_vocab = full_vocab
        ctx.v_eff = v_eff
        return out_loss, token_accuracy

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor, _grad_acc: torch.Tensor | None):
        grad_h_flat, grad_w_accum, inv_denom = ctx.saved_tensors
        scale = grad_output.to(inv_denom.dtype) * inv_denom
        grad_hidden = None
        if grad_h_flat is not None:
            grad_hidden = (grad_h_flat.to(inv_denom.dtype) * scale).to(ctx.hidden_dtype).view(ctx.orig_hidden_shape)
        grad_weight = None
        if grad_w_accum is not None:
            gw_eff = (
                grad_w_accum.mul_(scale.to(grad_w_accum.dtype))
                if grad_w_accum.dtype == ctx.weight_dtype
                else (grad_w_accum * scale).to(ctx.weight_dtype)
            )
            if ctx.v_eff < ctx.full_vocab:
                grad_weight = torch.zeros(
                    (ctx.full_vocab, gw_eff.shape[1]), device=gw_eff.device, dtype=ctx.weight_dtype
                )
                grad_weight[: ctx.v_eff] = gw_eff
            else:
                grad_weight = gw_eff
        return grad_hidden, grad_weight, None, None, None, None, None, None, None, None, None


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
    active_label_handle: tuple[torch.Tensor, torch.Tensor, torch.cuda.Event, torch.Tensor, int] | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync chunked causal-LM PTX softcap CE loss with optional overlapped active-token skip."""
    if shift_labels is None:
        if labels is None:
            raise ValueError("Either labels or shift_labels must be provided.")
        hidden_states = hidden_states[..., :-1, :]
        shift_labels = labels[..., 1:]
    h_l = _unwrap_local_tensor(hidden_states)
    w_l = _unwrap_local_tensor(lm_head_weight)
    y_l = _unwrap_local_tensor(shift_labels)
    assert h_l is not None and w_l is not None and y_l is not None
    active_idx: torch.Tensor | None = None
    n_active_hint = -1
    if active_label_handle is not None:
        finished = finish_async_active_labels(active_label_handle)
        if finished is not None:
            idx_t, n_act, n_exp = finished
            if n_exp == int(y_l.numel()):
                active_idx = idx_t
                n_active_hint = n_act
    reduction = "sum" if num_items_in_batch is not None else "mean"
    loss, token_acc = _PTXChunkedSoftcapCEFn.apply(
        h_l,
        w_l,
        y_l,
        softcap,
        unpadded_vocab_size,
        logit_scale,
        int(ignore_index),
        reduction,
        int(chunk_rows),
        active_idx,
        int(n_active_hint),
    )
    if num_items_in_batch is not None:
        raw_denom = _unwrap_local_tensor(num_items_in_batch) if isinstance(num_items_in_batch, torch.Tensor) else None
        denom = (
            raw_denom.to(device=loss.device, dtype=loss.dtype)
            if raw_denom is not None
            else torch.tensor(float(num_items_in_batch), device=loss.device, dtype=loss.dtype)
        )
        loss = loss / denom.clamp(min=1.0)
    return (loss, token_acc) if return_accuracy else loss
