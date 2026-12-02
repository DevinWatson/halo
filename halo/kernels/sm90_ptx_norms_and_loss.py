"""Hopper (sm_90a) raw CUDA C++ + inline PTX norms, packed SwiGLU, QKV+QKNorm+RoPE, Philox dropout, and L2-pinned active-token CE."""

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
L2_PINNED_CHUNK_BUFFER_BYTES = 38 * 1024 * 1024
_TENSOR_CORE_HALF_DTYPES = (torch.bfloat16, torch.float16)
_CUDA_PTX_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

_ext_lock = threading.Lock()
_ext_module: Any = None
_label_stream_state: dict[int, tuple[torch.cuda.Stream, torch.cuda.Event, torch.cuda.Event, torch.Tensor]] = {}


def _is_hopper_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


def _unwrap_local_tensor(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    to_local = getattr(tensor, "to_local", None)
    return to_local() if callable(to_local) else tensor


_CORE_CPP_SRC = r"""
#include <torch/extension.h>
#include <c10/util/Optional.h>
#include <tuple>
#include <vector>
std::vector<torch::Tensor> rmsnorm_fwd_cuda(torch::Tensor x, c10::optional<torch::Tensor> w, double eps, double w_off, bool mul_fp32);
std::vector<torch::Tensor> rmsnorm_bwd_cuda(torch::Tensor dy, torch::Tensor x, c10::optional<torch::Tensor> w, torch::Tensor rstd, double w_off, bool need_dw);
std::vector<torch::Tensor> fused_add_rmsnorm_fwd_cuda(torch::Tensor x, torch::Tensor r, c10::optional<torch::Tensor> w, double eps, double w_off, bool mul_fp32);
std::vector<torch::Tensor> fused_add_rmsnorm_bwd_cuda(torch::Tensor dy, c10::optional<torch::Tensor> dh, torch::Tensor h, c10::optional<torch::Tensor> w, torch::Tensor rstd, double w_off, bool need_dw);
void rowwise_softcap_ce_inplace_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor loss_out, torch::Tensor correct_out, int64_t ignore_idx, double softcap, bool has_sc, double lscale, bool has_ls, bool write_grad);
torch::Tensor packed_swiglu_fwd_cuda(torch::Tensor gate_up);
std::vector<torch::Tensor> packed_swiglu_bwd_recompute_cuda(torch::Tensor dh, torch::Tensor gate_up, bool need_h);
std::vector<torch::Tensor> qkv_qknorm_rope_bshd_fwd_cuda(torch::Tensor qkv, c10::optional<torch::Tensor> qw, c10::optional<torch::Tensor> kw, torch::Tensor cos, torch::Tensor sin, int64_t hq, int64_t hkv, int64_t hd, double eps, double w_off, bool mul_fp32);
std::vector<torch::Tensor> qkv_qknorm_rope_bshd_bwd_cuda(torch::Tensor dq, torch::Tensor dk, torch::Tensor dv, torch::Tensor qkv, c10::optional<torch::Tensor> qw, c10::optional<torch::Tensor> kw, torch::Tensor rq, torch::Tensor rk, torch::Tensor cos, torch::Tensor sin, int64_t hq, int64_t hkv, int64_t hd, double w_off, bool need_dwq, bool need_dwk);
std::tuple<torch::Tensor, int64_t, int64_t> ptx_philox_dropout_fwd_cuda(torch::Tensor x, double p);
void ptx_philox_dropout_bwd_add_cuda(c10::optional<torch::Tensor> dxb, c10::optional<torch::Tensor> dxl, c10::optional<torch::Tensor> xin, c10::optional<torch::Tensor> xdo, double p, int64_t seed, int64_t off);
void compact_active_labels_cuda(torch::Tensor labels, torch::Tensor active_out, torch::Tensor pinned_total_cpu, int64_t ignore_idx, int64_t vocab_size);
void tp_vocab_ce_stats_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor ordered_key, torch::Tensor local_max2, torch::Tensor local_sumexp2, torch::Tensor local_tgt2, int64_t vocab_start, int64_t vocab_total, int64_t ignore_idx, double softcap, bool has_sc, double lscale, bool has_ls);
void tp_vocab_ce_combine_stats_cuda(torch::Tensor ordered_key, torch::Tensor labels, torch::Tensor local_max2, torch::Tensor local_sumexp2, torch::Tensor local_tgt2, torch::Tensor sum_buf, torch::Tensor global_max2, torch::Tensor correct_out, int64_t vocab_total, int64_t ignore_idx);
void tp_vocab_ce_grad_inplace_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor lse2_global, int64_t vocab_start, int64_t vocab_total, int64_t ignore_idx, double softcap, bool has_sc, double lscale, bool has_ls);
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
template <> inline __nv_bfloat16* typed_ptr<__nv_bfloat16>(torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }
template <> inline __half* typed_ptr<__half>(torch::Tensor& t) { return reinterpret_cast<__half*>(t.data_ptr<at::Half>()); }
template <typename T> inline const T* typed_cptr(const torch::Tensor& t);
template <> inline const float* typed_cptr<float>(const torch::Tensor& t) { return t.data_ptr<float>(); }
template <> inline const __nv_bfloat16* typed_cptr<__nv_bfloat16>(const torch::Tensor& t) { return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }
template <> inline const __half* typed_cptr<__half>(const torch::Tensor& t) { return reinterpret_cast<const __half*>(t.data_ptr<at::Half>()); }

inline int pow2_shift_host(int64_t v) { if (v <= 0 || (v & (v - 1)) != 0) return -1; int s = 0; while ((v >> s) > 1) ++s; return s; }
__device__ __forceinline__ void fast_divmod_i64(int64_t x, int64_t d, int sh, int64_t& q, int64_t& r) {
    if (sh >= 0) { q = x >> sh; r = x & ((1LL << sh) - 1LL); } else { q = x / d; r = x - q * d; }
}

template <typename T> struct PtxPairIO;
template <> struct PtxPairIO<__nv_bfloat16> {
    __device__ __forceinline__ static float2 load2(const __nv_bfloat16* p) { uint32_t r; asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(r) : "l"(p) : "memory"); return bf16x2_u32_to_f32x2(r); }
    __device__ __forceinline__ static void store2(__nv_bfloat16* p, float a, float b) { uint32_t r = f32x2_to_bf16x2_u32(a, b); asm volatile("st.global.b32 [%0], %1;" :: "l"(p), "r"(r) : "memory"); }
};
template <> struct PtxPairIO<__half> {
    __device__ __forceinline__ static float2 load2(const __half* p) { uint32_t r; asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(r) : "l"(p) : "memory"); return fp16x2_u32_to_f32x2(r); }
    __device__ __forceinline__ static void store2(__half* p, float a, float b) { uint32_t r = f32x2_to_fp16x2_u32(a, b); asm volatile("st.global.b32 [%0], %1;" :: "l"(p), "r"(r) : "memory"); }
};
template <> struct PtxPairIO<float> {
    __device__ __forceinline__ static float2 load2(const float* p) { return {p[0], p[1]}; }
    __device__ __forceinline__ static void store2(float* p, float a, float b) { p[0] = a; p[1] = b; }
};

struct NormBwdWorkspace { torch::Tensor dw_part, retire_ctrs; };
static std::mutex g_norm_ws_mu;
static std::unordered_map<uint64_t, NormBwdWorkspace> g_norm_ws_map;

inline std::pair<float*, int32_t*> get_norm_bwd_workspace(const torch::Device& dev, cudaStream_t stream, int64_t needed) {
    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(dev.index())) << 48) ^ reinterpret_cast<uintptr_t>(stream);
    std::lock_guard<std::mutex> lk(g_norm_ws_mu);
    auto& ws = g_norm_ws_map[key];
    if (!ws.retire_ctrs.defined()) ws.retire_ctrs = torch::zeros({2}, torch::TensorOptions().device(dev).dtype(torch::kInt32));
    if (!ws.dw_part.defined() || ws.dw_part.numel() < needed) ws.dw_part = torch::empty({std::max<int64_t>(needed, 264LL * 4096LL)}, torch::TensorOptions().device(dev).dtype(torch::kFloat32));
    return {ws.dw_part.data_ptr<float>(), ws.retire_ctrs.data_ptr<int32_t>()};
}
__device__ __forceinline__ int32_t ptx_retire_cta_ticket(int32_t* ctr) {
    uint32_t prev;
    asm volatile("atom.global.gpu.add.u32 %0, [%1], 1;" : "=r"(prev) : "l"(ctr) : "memory");
    return static_cast<int32_t>(prev);
}
__device__ __forceinline__ uint4 ptx_philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint64_t key64) {
    uint32_t k0 = static_cast<uint32_t>(key64), k1 = static_cast<uint32_t>(key64 >> 32);
    constexpr uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u, W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t hi0 = __umulhi(M0, c0), lo0 = M0 * c0, hi1 = __umulhi(M1, c2), lo1 = M1 * c2;
        c0 = hi1 ^ c1 ^ k0; c1 = lo1; c2 = hi0 ^ c3 ^ k1; c3 = lo0; k0 += W0; k1 += W1;
    }
    return make_uint4(c0, c1, c2, c3);
}
__device__ __forceinline__ uint32_t philox_lane_u32(const uint4& r, int lane) {
    return (lane == 0) ? r.x : ((lane == 1) ? r.y : ((lane == 2) ? r.z : r.w));
}

template <typename T>
__global__ __launch_bounds__(256, 4)
void philox_dropout_fwd_ptx_kernel(const T* __restrict__ X, T* __restrict__ Out, int64_t N, uint32_t thresh, float inv_keep, uint64_t seed, uint64_t offset, bool is_vec128) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x, tid_g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint32_t olo = static_cast<uint32_t>(offset), ohi = static_cast<uint32_t>(offset >> 32);
    int64_t tail = 0;
    if (is_vec128) {
        const int64_t nv = N / VEC; tail = nv * VEC;
        for (int64_t v = tid_g; v < nv; v += stride) {
            float xv[VEC], ov[VEC]; PtxVecTraits<T>::load128(X + v * VEC, xv);
            const uint32_t c0 = static_cast<uint32_t>(v), c1 = static_cast<uint32_t>(static_cast<uint64_t>(v) >> 32) & 0x7FFFFFFFu;
            const uint4 r0 = ptx_philox4x32_10(c0, c1, olo, ohi, seed);
            ov[0] = (r0.x >= thresh) ? xv[0] * inv_keep : 0.0f; ov[1] = (r0.y >= thresh) ? xv[1] * inv_keep : 0.0f;
            ov[2] = (r0.z >= thresh) ? xv[2] * inv_keep : 0.0f; ov[3] = (r0.w >= thresh) ? xv[3] * inv_keep : 0.0f;
            if constexpr (VEC == 8) {
                const uint4 r1 = ptx_philox4x32_10(c0, c1 | 0x80000000u, olo, ohi, seed);
                ov[4] = (r1.x >= thresh) ? xv[4] * inv_keep : 0.0f; ov[5] = (r1.y >= thresh) ? xv[5] * inv_keep : 0.0f;
                ov[6] = (r1.z >= thresh) ? xv[6] * inv_keep : 0.0f; ov[7] = (r1.w >= thresh) ? xv[7] * inv_keep : 0.0f;
            }
            PtxVecTraits<T>::store128(Out + v * VEC, ov);
        }
    }
    for (int64_t idx = tail + tid_g; idx < N; idx += stride) {
        const int64_t v = idx / VEC; const int sub = static_cast<int>(idx - v * VEC);
        const uint32_t c0 = static_cast<uint32_t>(v), c1 = static_cast<uint32_t>(static_cast<uint64_t>(v) >> 32) & 0x7FFFFFFFu;
        const uint4 r = ptx_philox4x32_10(c0, (sub >= 4) ? (c1 | 0x80000000u) : c1, olo, ohi, seed);
        Out[idx] = PtxVecTraits<T>::from_f32((philox_lane_u32(r, sub & 3) >= thresh) ? PtxVecTraits<T>::to_f32(X[idx]) * inv_keep : 0.0f);
    }
}

template <typename T, bool HAS_DX, bool HAS_XD>
__global__ __launch_bounds__(256, 4)
void philox_dropout_bwd_add_ptx_kernel(T* __restrict__ dXb, const T* __restrict__ dXl, const T* __restrict__ Xin, T* __restrict__ Xdo, int64_t N, uint32_t thresh, float inv_keep, uint64_t seed, uint64_t offset, bool is_vec128) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x, tid_g = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint32_t olo = static_cast<uint32_t>(offset), ohi = static_cast<uint32_t>(offset >> 32);
    int64_t tail = 0;
    if (is_vec128) {
        const int64_t nv = N / VEC; tail = nv * VEC;
        for (int64_t v = tid_g; v < nv; v += stride) {
            const uint32_t c0 = static_cast<uint32_t>(v), c1 = static_cast<uint32_t>(static_cast<uint64_t>(v) >> 32) & 0x7FFFFFFFu;
            const uint4 r0 = ptx_philox4x32_10(c0, c1, olo, ohi, seed);
            float m[VEC];
            m[0] = (r0.x >= thresh) ? inv_keep : 0.0f; m[1] = (r0.y >= thresh) ? inv_keep : 0.0f;
            m[2] = (r0.z >= thresh) ? inv_keep : 0.0f; m[3] = (r0.w >= thresh) ? inv_keep : 0.0f;
            if constexpr (VEC == 8) {
                const uint4 r1 = ptx_philox4x32_10(c0, c1 | 0x80000000u, olo, ohi, seed);
                m[4] = (r1.x >= thresh) ? inv_keep : 0.0f; m[5] = (r1.y >= thresh) ? inv_keep : 0.0f;
                m[6] = (r1.z >= thresh) ? inv_keep : 0.0f; m[7] = (r1.w >= thresh) ? inv_keep : 0.0f;
            }
            if constexpr (HAS_DX) {
                float db[VEC], dl[VEC]; PtxVecTraits<T>::load128(dXb + v * VEC, db); PtxVecTraits<T>::load128(dXl + v * VEC, dl);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) db[i] = fmaf(dl[i], m[i], db[i]);
                PtxVecTraits<T>::store128(dXb + v * VEC, db);
            }
            if constexpr (HAS_XD) {
                float xv[VEC], xd[VEC]; PtxVecTraits<T>::load128(Xin + v * VEC, xv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) xd[i] = xv[i] * m[i];
                PtxVecTraits<T>::store128(Xdo + v * VEC, xd);
            }
        }
    }
    for (int64_t idx = tail + tid_g; idx < N; idx += stride) {
        const int64_t v = idx / VEC; const int sub = static_cast<int>(idx - v * VEC);
        const uint32_t c0 = static_cast<uint32_t>(v), c1 = static_cast<uint32_t>(static_cast<uint64_t>(v) >> 32) & 0x7FFFFFFFu;
        const uint4 r = ptx_philox4x32_10(c0, (sub >= 4) ? (c1 | 0x80000000u) : c1, olo, ohi, seed);
        const float m = (philox_lane_u32(r, sub & 3) >= thresh) ? inv_keep : 0.0f;
        if constexpr (HAS_DX) dXb[idx] = PtxVecTraits<T>::from_f32(fmaf(PtxVecTraits<T>::to_f32(dXl[idx]), m, PtxVecTraits<T>::to_f32(dXb[idx])));
        if constexpr (HAS_XD) Xdo[idx] = PtxVecTraits<T>::from_f32(PtxVecTraits<T>::to_f32(Xin[idx]) * m);
    }
}

template <typename T, bool HAS_W, bool MUL_FP32, bool FUSED_ADD, int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, BLOCK_THREADS <= 320 ? 2 : 1)
void rmsnorm_fwd_ptx_kernel(const T* __restrict__ X, const T* __restrict__ R, const T* __restrict__ W, T* __restrict__ Y, T* __restrict__ H_out, float* __restrict__ Rstd, int64_t M, int64_t D, float eps, float w_off, bool is_vec128) {
    constexpr int VEC = PtxVecTraits<T>::VEC, NUM_WARPS = BLOCK_THREADS / 32;
    __shared__ float smem_warp[NUM_WARPS];
    const float inv_D = 1.0f / static_cast<float>(D);
    const int tid = threadIdx.x;
    if (is_vec128 && D <= static_cast<int64_t>(BLOCK_THREADS * VEC)) {
        const int64_t nv = D / VEC;
        float w_buf[VEC];
        if (HAS_W && tid < nv) {
            PtxVecTraits<T>::load128(W + tid * VEC, w_buf);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) { w_buf[i] += w_off; if (!MUL_FP32) w_buf[i] = PtxVecTraits<T>::round_t(w_buf[i]); }
        }
        for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
            const int64_t ro = row * D;
            float x_buf[VEC], sum_sq = 0.0f;
            if (tid < nv) {
                PtxVecTraits<T>::load128(X + ro + tid * VEC, x_buf);
                if constexpr (FUSED_ADD) {
                    float r_buf[VEC]; PtxVecTraits<T>::load128(R + ro + tid * VEC, r_buf);
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) x_buf[i] = PtxVecTraits<T>::round_t(x_buf[i] + r_buf[i]);
                    PtxVecTraits<T>::store128(H_out + ro + tid * VEC, x_buf);
                }
                #pragma unroll
                for (int i = 0; i < VEC; ++i) sum_sq = fmaf(x_buf[i], x_buf[i], sum_sq);
            }
            float rstd = ptx_rsqrt_f32(block_reduce_sum_f32<NUM_WARPS>(sum_sq, smem_warp) * inv_D + eps);
            if (tid == 0) Rstd[row] = rstd;
            if (tid < nv) {
                float y_buf[VEC];
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float xh = x_buf[i] * rstd;
                    if (!MUL_FP32) xh = PtxVecTraits<T>::round_t(xh);
                    y_buf[i] = HAS_W ? (xh * w_buf[i]) : xh;
                }
                PtxVecTraits<T>::store128(Y + ro + tid * VEC, y_buf);
            }
        }
        return;
    }
    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const int64_t ro = row * D;
        float sum_sq = 0.0f;
        for (int64_t c = tid; c < D; c += BLOCK_THREADS) {
            float xv = PtxVecTraits<T>::to_f32(X[ro + c]);
            if constexpr (FUSED_ADD) { xv = PtxVecTraits<T>::round_t(xv + PtxVecTraits<T>::to_f32(R[ro + c])); H_out[ro + c] = PtxVecTraits<T>::from_f32(xv); }
            sum_sq = fmaf(xv, xv, sum_sq);
        }
        float rstd = ptx_rsqrt_f32(block_reduce_sum_f32<NUM_WARPS>(sum_sq, smem_warp) * inv_D + eps);
        if (tid == 0) Rstd[row] = rstd;
        const T* src = FUSED_ADD ? H_out : X;
        for (int64_t c = tid; c < D; c += BLOCK_THREADS) {
            float xh = PtxVecTraits<T>::to_f32(src[ro + c]) * rstd, yv = xh;
            if constexpr (HAS_W) {
                float we = PtxVecTraits<T>::to_f32(W[c]) + w_off;
                if (!MUL_FP32) { xh = PtxVecTraits<T>::round_t(xh); we = PtxVecTraits<T>::round_t(we); }
                yv = xh * we;
            }
            Y[ro + c] = PtxVecTraits<T>::from_f32(yv);
        }
    }
}

template <typename T, bool HAS_W, bool HAS_DH_RES, int BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, BLOCK_THREADS <= 320 ? 2 : 1)
void rmsnorm_bwd_ptx_kernel(const T* __restrict__ dY, const T* __restrict__ dH_res, const T* __restrict__ X, const T* __restrict__ W, const float* __restrict__ Rstd, T* __restrict__ dX, float* __restrict__ dW_part, T* __restrict__ dW, int32_t* __restrict__ retire_ctr, int64_t M, int64_t D, float w_off, bool need_dw, bool is_vec128) {
    constexpr int VEC = PtxVecTraits<T>::VEC, NUM_WARPS = BLOCK_THREADS / 32;
    __shared__ float smem_warp[NUM_WARPS];
    __shared__ int smem_is_last;
    const float inv_D = 1.0f / static_cast<float>(D);
    const int tid = threadIdx.x;
    const int64_t cta_id = blockIdx.x;
    if (is_vec128 && D <= static_cast<int64_t>(BLOCK_THREADS * VEC)) {
        const int64_t nv = D / VEC;
        float w_buf[VEC], dw_acc[VEC];
        #pragma unroll
        for (int i = 0; i < VEC; ++i) dw_acc[i] = 0.0f;
        if (HAS_W && tid < nv) {
            PtxVecTraits<T>::load128(W + tid * VEC, w_buf);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) w_buf[i] += w_off;
        }
        for (int64_t row = cta_id; row < M; row += gridDim.x) {
            const int64_t ro = row * D; const float rstd = Rstd[row];
            float x_buf[VEC], dy_buf[VEC], dot_gx = 0.0f;
            if (tid < nv) {
                PtxVecTraits<T>::load128(X + ro + tid * VEC, x_buf); PtxVecTraits<T>::load128(dY + ro + tid * VEC, dy_buf);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) dot_gx = fmaf(HAS_W ? dy_buf[i] * w_buf[i] : dy_buf[i], x_buf[i] * rstd, dot_gx);
            }
            float c1 = block_reduce_sum_f32<NUM_WARPS>(dot_gx, smem_warp) * inv_D;
            if (tid < nv) {
                float dx_buf[VEC], dhr_buf[VEC];
                if constexpr (HAS_DH_RES) PtxVecTraits<T>::load128(dH_res + ro + tid * VEC, dhr_buf);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float xh = x_buf[i] * rstd, g = HAS_W ? dy_buf[i] * w_buf[i] : dy_buf[i];
                    float dxv = rstd * fmaf(-xh, c1, g);
                    if constexpr (HAS_DH_RES) dxv += dhr_buf[i];
                    dx_buf[i] = dxv;
                    if (HAS_W && need_dw) dw_acc[i] = fmaf(dy_buf[i], xh, dw_acc[i]);
                }
                PtxVecTraits<T>::store128(dX + ro + tid * VEC, dx_buf);
            }
        }
        if constexpr (HAS_W) {
            if (need_dw) {
                if (tid < nv) {
                    float* dst = dW_part + cta_id * D + tid * VEC;
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) dst[i] = dw_acc[i];
                }
                __syncthreads(); __threadfence();
                if (tid == 0) { int32_t prev = ptx_retire_cta_ticket(retire_ctr); smem_is_last = (prev == static_cast<int32_t>(gridDim.x) - 1); if (smem_is_last) *retire_ctr = 0; }
                __syncthreads();
                if (smem_is_last && tid < nv) {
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
    if (HAS_W && need_dw) { for (int64_t c = tid; c < D; c += BLOCK_THREADS) dW_part[cta_id * D + c] = 0.0f; __syncthreads(); }
    for (int64_t row = cta_id; row < M; row += gridDim.x) {
        const int64_t ro = row * D; const float rstd = Rstd[row]; float dot_gx = 0.0f;
        for (int64_t c = tid; c < D; c += BLOCK_THREADS) {
            float xh = PtxVecTraits<T>::to_f32(X[ro + c]) * rstd, dyv = PtxVecTraits<T>::to_f32(dY[ro + c]);
            dot_gx = fmaf(HAS_W ? dyv * (PtxVecTraits<T>::to_f32(W[c]) + w_off) : dyv, xh, dot_gx);
        }
        float c1 = block_reduce_sum_f32<NUM_WARPS>(dot_gx, smem_warp) * inv_D;
        for (int64_t c = tid; c < D; c += BLOCK_THREADS) {
            float xh = PtxVecTraits<T>::to_f32(X[ro + c]) * rstd, dyv = PtxVecTraits<T>::to_f32(dY[ro + c]);
            float g = HAS_W ? dyv * (PtxVecTraits<T>::to_f32(W[c]) + w_off) : dyv;
            float val = rstd * fmaf(-xh, c1, g);
            if constexpr (HAS_DH_RES) val += PtxVecTraits<T>::to_f32(dH_res[ro + c]);
            dX[ro + c] = PtxVecTraits<T>::from_f32(val);
            if (HAS_W && need_dw) dW_part[cta_id * D + c] = fmaf(dyv, xh, dW_part[cta_id * D + c]);
        }
    }
    if constexpr (HAS_W) {
        if (need_dw) {
            __syncthreads(); __threadfence();
            if (tid == 0) { int32_t prev = ptx_retire_cta_ticket(retire_ctr); smem_is_last = (prev == static_cast<int32_t>(gridDim.x) - 1); if (smem_is_last) *retire_ctr = 0; }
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

template <typename T, bool HAS_SC, bool HAS_LS, bool WRITE_GRAD>
__global__ __launch_bounds__(1024, 1)
void rowwise_softcap_ce_inplace_ptx_kernel(T* __restrict__ Logits, const int64_t* __restrict__ Labels, float* __restrict__ Loss_out, float* __restrict__ Correct_out, int64_t n_rows, int64_t V, int64_t stride_row, int64_t ignore_idx, float sc, float inv_sc, float lscale) {
    constexpr int VEC = PtxVecTraits<T>::VEC, BT = 1024, NW = BT / 32;
    __shared__ float smem_val[NW];
    __shared__ int64_t smem_idx[NW];
    const int tid = threadIdx.x;
    const float sc_log2 = sc * PTX_LOG2E, scale_log2 = HAS_LS ? (lscale * PTX_LOG2E) : PTX_LOG2E;
    for (int64_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
        T* rp = Logits + row * stride_row;
        const int64_t tgt = Labels[row];
        const bool ignored = (tgt == ignore_idx) || (tgt < 0) || (tgt >= V);
        const int64_t nv = ((reinterpret_cast<uintptr_t>(rp) & 15u) == 0u) ? (V / VEC) : 0, tstart = nv * VEC;
        if (ignored) {
            if (tid == 0) { Loss_out[row] = 0.0f; Correct_out[row] = 0.0f; }
            if constexpr (WRITE_GRAD) {
                float z[VEC] = {};
                for (int64_t v = tid; v < nv; v += BT) PtxVecTraits<T>::store128(rp + v * VEC, z);
                for (int64_t c = tstart + tid; c < V; c += BT) rp[c] = PtxVecTraits<T>::from_f32(0.0f);
            }
            continue;
        }
        float m_t = -INFINITY, l_t = 0.0f; int64_t am_t = 0;
        for (int64_t v = tid; v < nv; v += BT) {
            float xv[VEC], vmax = -INFINITY; int64_t bc = v * VEC, vidx = bc;
            PtxVecTraits<T>::load128(rp + bc, xv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                float z2 = HAS_SC ? (sc_log2 * ptx_fast_tanh_f32((HAS_LS ? xv[i] * lscale : xv[i]) * inv_sc)) : (xv[i] * scale_log2);
                xv[i] = z2; if (z2 > vmax) { vmax = z2; vidx = bc + i; }
            }
            if (vmax > m_t || (vmax == m_t && vidx < am_t)) {
                if (vmax > m_t) { l_t = (m_t == -INFINITY) ? 0.0f : l_t * ptx_ex2_f32(m_t - vmax); m_t = vmax; }
                am_t = vidx;
            }
            #pragma unroll
            for (int i = 0; i < VEC; ++i) l_t += ptx_ex2_f32(xv[i] - m_t);
        }
        for (int64_t c = tstart + tid; c < V; c += BT) {
            float x = PtxVecTraits<T>::to_f32(rp[c]);
            float z2 = HAS_SC ? (sc_log2 * ptx_fast_tanh_f32((HAS_LS ? x * lscale : x) * inv_sc)) : (x * scale_log2);
            if (z2 > m_t || (z2 == m_t && c < am_t)) {
                if (z2 > m_t) { l_t = (m_t == -INFINITY) ? 1.0f : l_t * ptx_ex2_f32(m_t - z2) + 1.0f; m_t = z2; } else l_t += 1.0f;
                am_t = c;
            } else if (m_t > -INFINITY) l_t += ptx_ex2_f32(z2 - m_t);
        }
        int64_t am_row = am_t;
        const float m_row = block_reduce_argmax_f32<NW>(m_t, am_row, smem_val, smem_idx);
        const float l_row = block_reduce_sum_f32<NW>((m_t > -INFINITY && m_row > -INFINITY) ? l_t * ptx_ex2_f32(m_t - m_row) : 0.0f, smem_val);
        const float lse2 = m_row + ptx_lg2_f32(l_row);
        if (tid == 0) {
            float xt = PtxVecTraits<T>::to_f32(rp[tgt]);
            float zy2 = HAS_SC ? (sc_log2 * ptx_fast_tanh_f32((HAS_LS ? xt * lscale : xt) * inv_sc)) : (xt * scale_log2);
            Loss_out[row] = (lse2 - zy2) * PTX_LN2;
            Correct_out[row] = (am_row == tgt) ? 1.0f : 0.0f;
        }
        if constexpr (WRITE_GRAD) {
            __syncthreads();
            for (int64_t v = tid; v < nv; v += BT) {
                float xv[VEC], dxv[VEC]; int64_t bc = v * VEC; PtxVecTraits<T>::load128(rp + bc, xv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float is_t = ((bc + i) == tgt) ? 1.0f : 0.0f, dx;
                    if constexpr (HAS_SC) { float t = ptx_fast_tanh_f32((HAS_LS ? xv[i] * lscale : xv[i]) * inv_sc); dx = (ptx_ex2_f32(fmaf(sc_log2, t, -lse2)) - is_t) * fmaf(-t, t, 1.0f); }
                    else dx = ptx_ex2_f32(fmaf(xv[i], scale_log2, -lse2)) - is_t;
                    dxv[i] = HAS_LS ? dx * lscale : dx;
                }
                PtxVecTraits<T>::store128(rp + bc, dxv);
            }
            for (int64_t c = tstart + tid; c < V; c += BT) {
                float x = PtxVecTraits<T>::to_f32(rp[c]), is_t = (c == tgt) ? 1.0f : 0.0f, dx;
                if constexpr (HAS_SC) { float t = ptx_fast_tanh_f32((HAS_LS ? x * lscale : x) * inv_sc); dx = (ptx_ex2_f32(fmaf(sc_log2, t, -lse2)) - is_t) * fmaf(-t, t, 1.0f); }
                else dx = ptx_ex2_f32(fmaf(x, scale_log2, -lse2)) - is_t;
                rp[c] = PtxVecTraits<T>::from_f32(HAS_LS ? dx * lscale : dx);
            }
        }
    }
}

__device__ __forceinline__ int64_t pack_f32_col_max_key(float val, int64_t global_col) {
    uint32_t u = __float_as_uint(val);
    uint32_t su = (u & 0x80000000u) ? ((~u) ^ 0x80000000u) : u;
    uint32_t inv_col = 0xFFFFFFFFu - static_cast<uint32_t>(global_col);
    return static_cast<int64_t>((static_cast<uint64_t>(su) << 32) | static_cast<uint64_t>(inv_col));
}

template <typename T, bool HAS_SC, bool HAS_LS>
__global__ __launch_bounds__(1024, 1)
void tp_vocab_ce_stats_ptx_kernel(
    const T* __restrict__ Logits, const int64_t* __restrict__ Labels,
    int64_t* __restrict__ OrderedKey, float* __restrict__ LocalMax2, float* __restrict__ LocalSum2, float* __restrict__ LocalTgt2,
    int64_t n_rows, int64_t V_loc, int64_t stride_row, int64_t vocab_start, int64_t V_tot, int64_t ignore_idx, float sc, float inv_sc, float lscale
) {
    constexpr int VEC = PtxVecTraits<T>::VEC, BT = 1024, NW = BT / 32;
    __shared__ float smem_val[NW];
    __shared__ int64_t smem_idx[NW];
    const int tid = threadIdx.x;
    const float sc_log2 = sc * PTX_LOG2E, scale_log2 = HAS_LS ? (lscale * PTX_LOG2E) : PTX_LOG2E;
    for (int64_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
        const T* rp = Logits + row * stride_row;
        const int64_t tgt = Labels[row];
        const bool ignored = (tgt == ignore_idx) || (tgt < 0) || (tgt >= V_tot);
        if (ignored) {
            if (tid == 0) {
                OrderedKey[row] = pack_f32_col_max_key(-INFINITY, 0);
                LocalMax2[row] = -INFINITY; LocalSum2[row] = 0.0f; LocalTgt2[row] = 0.0f;
            }
            continue;
        }
        const int64_t nv = ((reinterpret_cast<uintptr_t>(rp) & 15u) == 0u) ? (V_loc / VEC) : 0, tstart = nv * VEC;
        float m_t = -INFINITY, l_t = 0.0f; int64_t am_t = vocab_start;
        for (int64_t v = tid; v < nv; v += BT) {
            float xv[VEC], vmax = -INFINITY; int64_t bc = v * VEC, vidx = vocab_start + bc;
            PtxVecTraits<T>::load128(rp + bc, xv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                float z2 = HAS_SC ? (sc_log2 * ptx_fast_tanh_f32((HAS_LS ? xv[i] * lscale : xv[i]) * inv_sc)) : (xv[i] * scale_log2);
                xv[i] = z2; if (z2 > vmax) { vmax = z2; vidx = vocab_start + bc + i; }
            }
            if (vmax > m_t || (vmax == m_t && vidx < am_t)) {
                if (vmax > m_t) { l_t = (m_t == -INFINITY) ? 0.0f : l_t * ptx_ex2_f32(m_t - vmax); m_t = vmax; }
                am_t = vidx;
            }
            #pragma unroll
            for (int i = 0; i < VEC; ++i) l_t += ptx_ex2_f32(xv[i] - m_t);
        }
        for (int64_t c = tstart + tid; c < V_loc; c += BT) {
            float x = PtxVecTraits<T>::to_f32(rp[c]);
            float z2 = HAS_SC ? (sc_log2 * ptx_fast_tanh_f32((HAS_LS ? x * lscale : x) * inv_sc)) : (x * scale_log2);
            int64_t gc = vocab_start + c;
            if (z2 > m_t || (z2 == m_t && gc < am_t)) {
                if (z2 > m_t) { l_t = (m_t == -INFINITY) ? 1.0f : l_t * ptx_ex2_f32(m_t - z2) + 1.0f; m_t = z2; } else l_t += 1.0f;
                am_t = gc;
            } else if (m_t > -INFINITY) l_t += ptx_ex2_f32(z2 - m_t);
        }
        int64_t am_row = am_t;
        const float m_row = block_reduce_argmax_f32<NW>(m_t, am_row, smem_val, smem_idx);
        const float l_row = block_reduce_sum_f32<NW>((m_t > -INFINITY && m_row > -INFINITY) ? l_t * ptx_ex2_f32(m_t - m_row) : 0.0f, smem_val);
        if (tid == 0) {
            OrderedKey[row] = pack_f32_col_max_key(m_row, am_row);
            LocalMax2[row] = m_row; LocalSum2[row] = l_row;
            if (tgt >= vocab_start && tgt < vocab_start + V_loc) {
                float xt = PtxVecTraits<T>::to_f32(rp[tgt - vocab_start]);
                LocalTgt2[row] = HAS_SC ? (sc_log2 * ptx_fast_tanh_f32((HAS_LS ? xt * lscale : xt) * inv_sc)) : (xt * scale_log2);
            } else {
                LocalTgt2[row] = 0.0f;
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void tp_vocab_ce_combine_stats_ptx_kernel(
    const int64_t* __restrict__ OrderedKey, const int64_t* __restrict__ Labels,
    const float* __restrict__ LocalMax2, const float* __restrict__ LocalSum2, const float* __restrict__ LocalTgt2,
    float* __restrict__ SumBuf, float* __restrict__ GlobalMax2, float* __restrict__ CorrectOut,
    int64_t n_rows, int64_t V_tot, int64_t ignore_idx
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= n_rows) return;
    const int64_t tgt = Labels[row];
    if (tgt == ignore_idx || tgt < 0 || tgt >= V_tot) {
        SumBuf[row] = 0.0f; SumBuf[n_rows + row] = 0.0f; GlobalMax2[row] = 0.0f; CorrectOut[row] = 0.0f;
        return;
    }
    uint64_t packed = static_cast<uint64_t>(OrderedKey[row]);
    int32_t s32 = static_cast<int32_t>(static_cast<uint32_t>(packed >> 32));
    uint32_t u32 = (s32 < 0) ? (~(static_cast<uint32_t>(s32) ^ 0x80000000u)) : static_cast<uint32_t>(s32);
    float m_g = __uint_as_float(u32);
    int64_t am_g = static_cast<int64_t>(0xFFFFFFFFu - static_cast<uint32_t>(packed & 0xFFFFFFFFull));
    float m_l = LocalMax2[row], s_l = LocalSum2[row];
    SumBuf[row] = (m_l > -INFINITY && m_g > -INFINITY) ? (s_l * ptx_ex2_f32(m_l - m_g)) : 0.0f;
    SumBuf[n_rows + row] = LocalTgt2[row];
    GlobalMax2[row] = m_g;
    CorrectOut[row] = (am_g == tgt) ? 1.0f : 0.0f;
}

template <typename T, bool HAS_SC, bool HAS_LS>
__global__ __launch_bounds__(1024, 1)
void tp_vocab_ce_grad_inplace_ptx_kernel(
    T* __restrict__ Logits, const int64_t* __restrict__ Labels, const float* __restrict__ Lse2Global,
    int64_t n_rows, int64_t V_loc, int64_t stride_row, int64_t vocab_start, int64_t V_tot, int64_t ignore_idx, float sc, float inv_sc, float lscale
) {
    constexpr int VEC = PtxVecTraits<T>::VEC, BT = 1024;
    const int tid = threadIdx.x;
    const float sc_log2 = sc * PTX_LOG2E, scale_log2 = HAS_LS ? (lscale * PTX_LOG2E) : PTX_LOG2E;
    for (int64_t row = blockIdx.x; row < n_rows; row += gridDim.x) {
        T* rp = Logits + row * stride_row;
        const int64_t tgt = Labels[row];
        const bool ignored = (tgt == ignore_idx) || (tgt < 0) || (tgt >= V_tot);
        const int64_t nv = ((reinterpret_cast<uintptr_t>(rp) & 15u) == 0u) ? (V_loc / VEC) : 0, tstart = nv * VEC;
        if (ignored) {
            float z[VEC] = {};
            for (int64_t v = tid; v < nv; v += BT) PtxVecTraits<T>::store128(rp + v * VEC, z);
            for (int64_t c = tstart + tid; c < V_loc; c += BT) rp[c] = PtxVecTraits<T>::from_f32(0.0f);
            continue;
        }
        const float lse2 = Lse2Global[row];
        for (int64_t v = tid; v < nv; v += BT) {
            float xv[VEC], dxv[VEC]; int64_t bc = v * VEC; PtxVecTraits<T>::load128(rp + bc, xv);
            #pragma unroll
            for (int i = 0; i < VEC; ++i) {
                float is_t = ((vocab_start + bc + i) == tgt) ? 1.0f : 0.0f, dx;
                if constexpr (HAS_SC) { float t = ptx_fast_tanh_f32((HAS_LS ? xv[i] * lscale : xv[i]) * inv_sc); dx = (ptx_ex2_f32(fmaf(sc_log2, t, -lse2)) - is_t) * fmaf(-t, t, 1.0f); }
                else dx = ptx_ex2_f32(fmaf(xv[i], scale_log2, -lse2)) - is_t;
                dxv[i] = HAS_LS ? dx * lscale : dx;
            }
            PtxVecTraits<T>::store128(rp + bc, dxv);
        }
        for (int64_t c = tstart + tid; c < V_loc; c += BT) {
            float x = PtxVecTraits<T>::to_f32(rp[c]), is_t = ((vocab_start + c) == tgt) ? 1.0f : 0.0f, dx;
            if constexpr (HAS_SC) { float t = ptx_fast_tanh_f32((HAS_LS ? x * lscale : x) * inv_sc); dx = (ptx_ex2_f32(fmaf(sc_log2, t, -lse2)) - is_t) * fmaf(-t, t, 1.0f); }
            else dx = ptx_ex2_f32(fmaf(x, scale_log2, -lse2)) - is_t;
            rp[c] = PtxVecTraits<T>::from_f32(HAS_LS ? dx * lscale : dx);
        }
    }
}

template <typename T>
__global__ __launch_bounds__(256, 4)
void packed_swiglu_fwd_ptx_kernel(const T* __restrict__ GU, T* __restrict__ Out, int64_t M, int64_t I, bool is_vec128) {
    constexpr int VEC = PtxVecTraits<T>::VEC; const int64_t sgu = I << 1;
    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const T* rgu = GU + row * sgu; T* ro = Out + row * I;
        if (is_vec128) {
            for (int64_t cv = threadIdx.x; cv < I / VEC; cv += blockDim.x) {
                const int64_t c = cv * VEC; float gv[VEC], uv[VEC], ov[VEC];
                PtxVecTraits<T>::load128(rgu + c, gv); PtxVecTraits<T>::load128(rgu + I + c, uv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) ov[i] = (gv[i] * ptx_fast_sigmoid_f32(gv[i])) * uv[i];
                PtxVecTraits<T>::store128(ro + c, ov);
            }
        } else {
            for (int64_t c = threadIdx.x; c < I; c += blockDim.x) {
                float g = PtxVecTraits<T>::to_f32(rgu[c]), u = PtxVecTraits<T>::to_f32(rgu[I + c]);
                ro[c] = PtxVecTraits<T>::from_f32((g * ptx_fast_sigmoid_f32(g)) * u);
            }
        }
    }
}

template <typename T, bool NEED_H>
__global__ __launch_bounds__(256, 4)
void packed_swiglu_bwd_recompute_ptx_kernel(const T* __restrict__ dH, const T* __restrict__ GU, T* __restrict__ dGU, T* __restrict__ Hr, int64_t M, int64_t I, bool is_vec128) {
    constexpr int VEC = PtxVecTraits<T>::VEC; const int64_t sgu = I << 1;
    for (int64_t row = blockIdx.x; row < M; row += gridDim.x) {
        const T* rdh = dH + row * I, *rgu = GU + row * sgu; T* rdgu = dGU + row * sgu, *rhr = NEED_H ? (Hr + row * I) : nullptr;
        if (is_vec128) {
            for (int64_t cv = threadIdx.x; cv < I / VEC; cv += blockDim.x) {
                const int64_t c = cv * VEC; float dhv[VEC], gv[VEC], uv[VEC], dgv[VEC], duv[VEC], hv[VEC];
                PtxVecTraits<T>::load128(rdh + c, dhv); PtxVecTraits<T>::load128(rgu + c, gv); PtxVecTraits<T>::load128(rgu + I + c, uv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) {
                    float s = ptx_fast_sigmoid_f32(gv[i]), sg = gv[i] * s;
                    if constexpr (NEED_H) hv[i] = sg * uv[i];
                    dgv[i] = dhv[i] * uv[i] * (s * fmaf(gv[i], 1.0f - s, 1.0f)); duv[i] = dhv[i] * sg;
                }
                PtxVecTraits<T>::store128(rdgu + c, dgv); PtxVecTraits<T>::store128(rdgu + I + c, duv);
                if constexpr (NEED_H) PtxVecTraits<T>::store128(rhr + c, hv);
            }
        } else {
            for (int64_t c = threadIdx.x; c < I; c += blockDim.x) {
                float dh = PtxVecTraits<T>::to_f32(rdh[c]), g = PtxVecTraits<T>::to_f32(rgu[c]), u = PtxVecTraits<T>::to_f32(rgu[I + c]);
                float s = ptx_fast_sigmoid_f32(g), sg = g * s;
                if constexpr (NEED_H) rhr[c] = PtxVecTraits<T>::from_f32(sg * u);
                rdgu[c] = PtxVecTraits<T>::from_f32(dh * u * (s * fmaf(g, 1.0f - s, 1.0f)));
                rdgu[I + c] = PtxVecTraits<T>::from_f32(dh * sg);
            }
        }
    }
}

template <typename T, bool HAS_QW, bool HAS_KW, bool MUL_FP32>
__global__ __launch_bounds__(128, 4)
void qkv_qknorm_rope_bshd_fwd_hd128_ptx_kernel(const T* __restrict__ QKV, const T* __restrict__ Qw, const T* __restrict__ Kw, const T* __restrict__ Cos, const T* __restrict__ Sin, T* __restrict__ Qo, T* __restrict__ Ko, T* __restrict__ Vo, float* __restrict__ Rq, float* __restrict__ Rk, int64_t B, int64_t S, int64_t Hq, int64_t Hkv, int hq_sh, int hkv_sh, int s_sh, int64_t cs_sb, int64_t cs_ss, float eps, float w_off, bool cs_half) {
    constexpr int64_t D = 128, HALF = 64; constexpr float INV_D = 1.0f / 128.0f; constexpr int VEC = PtxVecTraits<T>::VEC;
    const int wid_cta = threadIdx.x >> 5, lane = threadIdx.x & 31, i0 = lane << 1, j0 = HALF + i0;
    const int64_t wpg = static_cast<int64_t>(gridDim.x) * 4, tq = B * S * Hq, tqk = tq + B * S * Hkv, tall = tqk + B * S * Hkv, qkv_s = (Hq + 2 * Hkv) * D;
    float qw0 = 1.0f, qw1 = 1.0f, qw2 = 1.0f, qw3 = 1.0f, kw0 = 1.0f, kw1 = 1.0f, kw2 = 1.0f, kw3 = 1.0f;
    if constexpr (HAS_QW) {
        float2 p0 = PtxPairIO<T>::load2(Qw + i0), p1 = PtxPairIO<T>::load2(Qw + j0);
        qw0 = p0.x + w_off; qw1 = p0.y + w_off; qw2 = p1.x + w_off; qw3 = p1.y + w_off;
        if constexpr (!MUL_FP32) { qw0 = PtxVecTraits<T>::round_t(qw0); qw1 = PtxVecTraits<T>::round_t(qw1); qw2 = PtxVecTraits<T>::round_t(qw2); qw3 = PtxVecTraits<T>::round_t(qw3); }
    }
    if constexpr (HAS_KW) {
        float2 p0 = PtxPairIO<T>::load2(Kw + i0), p1 = PtxPairIO<T>::load2(Kw + j0);
        kw0 = p0.x + w_off; kw1 = p0.y + w_off; kw2 = p1.x + w_off; kw3 = p1.y + w_off;
        if constexpr (!MUL_FP32) { kw0 = PtxVecTraits<T>::round_t(kw0); kw1 = PtxVecTraits<T>::round_t(kw1); kw2 = PtxVecTraits<T>::round_t(kw2); kw3 = PtxVecTraits<T>::round_t(kw3); }
    }
    for (int64_t wid = static_cast<int64_t>(blockIdx.x) * 4 + wid_cta; wid < tall; wid += wpg) {
        if (wid >= tqk) {
            int64_t vid = wid - tqk, bs, h; fast_divmod_i64(vid, Hkv, hkv_sh, bs, h);
            if (lane < D / VEC) ptx_stg128(Vo + vid * D + lane * VEC, ptx_ldg128(QKV + bs * qkv_s + (Hq + Hkv + h) * D + lane * VEC));
            continue;
        }
        const bool is_q = (wid < tq); const int64_t lid = is_q ? wid : (wid - tq);
        int64_t bs, h, b, s; fast_divmod_i64(lid, is_q ? Hq : Hkv, is_q ? hq_sh : hkv_sh, bs, h); fast_divmod_i64(bs, S, s_sh, b, s);
        const T* src = QKV + bs * qkv_s + (is_q ? h : (Hq + h)) * D; T* dst = (is_q ? Qo : Ko) + lid * D;
        float2 xp0 = PtxPairIO<T>::load2(src + i0), xp1 = PtxPairIO<T>::load2(src + j0);
        float x0 = xp0.x, x1 = xp0.y, x2 = xp1.x, x3 = xp1.y;
        if (is_q ? HAS_QW : HAS_KW) {
            float rstd = ptx_rsqrt_f32(warp_reduce_sum_f32(fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)))) * INV_D + eps);
            if (lane == 0) { if (is_q) Rq[lid] = rstd; else Rk[lid] = rstd; }
            float xh0 = x0 * rstd, xh1 = x1 * rstd, xh2 = x2 * rstd, xh3 = x3 * rstd;
            if constexpr (!MUL_FP32) { xh0 = PtxVecTraits<T>::round_t(xh0); xh1 = PtxVecTraits<T>::round_t(xh1); xh2 = PtxVecTraits<T>::round_t(xh2); xh3 = PtxVecTraits<T>::round_t(xh3); }
            x0 = xh0 * (is_q ? qw0 : kw0); x1 = xh1 * (is_q ? qw1 : kw1); x2 = xh2 * (is_q ? qw2 : kw2); x3 = xh3 * (is_q ? qw3 : kw3);
            if constexpr (!MUL_FP32) { x0 = PtxVecTraits<T>::round_t(x0); x1 = PtxVecTraits<T>::round_t(x1); x2 = PtxVecTraits<T>::round_t(x2); x3 = PtxVecTraits<T>::round_t(x3); }
        } else if (lane == 0) { if (is_q) Rq[lid] = 1.0f; else Rk[lid] = 1.0f; }
        const T* cr = Cos + b * cs_sb + s * cs_ss, *sr = Sin + b * cs_sb + s * cs_ss;
        float2 cp0 = PtxPairIO<T>::load2(cr + i0), sp0 = PtxPairIO<T>::load2(sr + i0);
        float2 cp1 = cs_half ? cp0 : PtxPairIO<T>::load2(cr + j0), sp1 = cs_half ? sp0 : PtxPairIO<T>::load2(sr + j0);
        PtxPairIO<T>::store2(dst + i0, fmaf(x0, cp0.x, -x2 * sp0.x), fmaf(x1, cp0.y, -x3 * sp0.y));
        PtxPairIO<T>::store2(dst + j0, fmaf(x2, cp1.x, x0 * sp1.x), fmaf(x3, cp1.y, x1 * sp1.y));
    }
}

template <typename T, bool HAS_QW, bool HAS_KW>
__global__ __launch_bounds__(128, 4)
void qkv_qknorm_rope_bshd_bwd_hd128_ptx_kernel(const T* __restrict__ dQo, const T* __restrict__ dKo, const T* __restrict__ dVo, const T* __restrict__ QKV, const T* __restrict__ Qw, const T* __restrict__ Kw, const float* __restrict__ Rq, const float* __restrict__ Rk, const T* __restrict__ Cos, const T* __restrict__ Sin, T* __restrict__ dQKV, float* __restrict__ dWqp, float* __restrict__ dWkp, T* __restrict__ dWq, T* __restrict__ dWk, int32_t* __restrict__ retire_ctrs, int64_t B, int64_t S, int64_t Hq, int64_t Hkv, int hq_sh, int hkv_sh, int s_sh, int64_t cs_sb, int64_t cs_ss, int64_t nq, int64_t nk, int64_t nv, float w_off, bool need_dwq, bool need_dwk, bool cs_half) {
    constexpr int64_t D = 128, HALF = 64; constexpr float INV_D = 1.0f / 128.0f; constexpr int VEC = PtxVecTraits<T>::VEC;
    __shared__ float smem_dw[4 * 128]; __shared__ int smem_is_last;
    const int wid_cta = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x, i0 = lane << 1, j0 = HALF + i0;
    const int64_t qkv_s = (Hq + 2 * Hkv) * D;
    if (blockIdx.x >= nq + nk) {
        const int64_t lc = blockIdx.x - (nq + nk), tv = B * S * Hkv;
        for (int64_t vid = lc * 4 + wid_cta; vid < tv; vid += nv * 4) {
            int64_t bs, h; fast_divmod_i64(vid, Hkv, hkv_sh, bs, h);
            if (lane < D / VEC) ptx_stg128(dQKV + bs * qkv_s + (Hq + Hkv + h) * D + lane * VEC, ptx_ldg128(dVo + vid * D + lane * VEC));
        }
        return;
    }
    const bool is_q = (blockIdx.x < nq), has_w = is_q ? HAS_QW : HAS_KW, need_dw = is_q ? (HAS_QW && need_dwq) : (HAS_KW && need_dwk);
    const int64_t lc = is_q ? blockIdx.x : (blockIdx.x - nq), lg = is_q ? nq : nk, Hc = is_q ? Hq : Hkv, th = B * S * Hc;
    const int hsh = is_q ? hq_sh : hkv_sh; const T* wp = is_q ? Qw : Kw;
    float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f, w3 = 1.0f, dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;
    if (has_w) { float2 p0 = PtxPairIO<T>::load2(wp + i0), p1 = PtxPairIO<T>::load2(wp + j0); w0 = p0.x + w_off; w1 = p0.y + w_off; w2 = p1.x + w_off; w3 = p1.y + w_off; }
    for (int64_t wid = lc * 4 + wid_cta; wid < th; wid += lg * 4) {
        int64_t bs, h, b, s; fast_divmod_i64(wid, Hc, hsh, bs, h); fast_divmod_i64(bs, S, s_sh, b, s);
        const T* dys = (is_q ? dQo : dKo) + wid * D, *xs = QKV + bs * qkv_s + (is_q ? h : (Hq + h)) * D;
        T* dxd = dQKV + bs * qkv_s + (is_q ? h : (Hq + h)) * D;
        const T* cr = Cos + b * cs_sb + s * cs_ss, *sr = Sin + b * cs_sb + s * cs_ss;
        float2 dyp0 = PtxPairIO<T>::load2(dys + i0), dyp1 = PtxPairIO<T>::load2(dys + j0);
        float2 cp0 = PtxPairIO<T>::load2(cr + i0), sp0 = PtxPairIO<T>::load2(sr + i0);
        float2 cp1 = cs_half ? cp0 : PtxPairIO<T>::load2(cr + j0), sp1 = cs_half ? sp0 : PtxPairIO<T>::load2(sr + j0);
        float u0 = fmaf(dyp0.x, cp0.x, dyp1.x * sp1.x), u1 = fmaf(dyp0.y, cp0.y, dyp1.y * sp1.y);
        float u2 = fmaf(dyp1.x, cp1.x, -dyp0.x * sp0.x), u3 = fmaf(dyp1.y, cp1.y, -dyp0.y * sp0.y);
        if (!has_w) { PtxPairIO<T>::store2(dxd + i0, u0, u1); PtxPairIO<T>::store2(dxd + j0, u2, u3); continue; }
        const float rstd = is_q ? Rq[wid] : Rk[wid];
        float2 xp0 = PtxPairIO<T>::load2(xs + i0), xp1 = PtxPairIO<T>::load2(xs + j0);
        float xh0 = xp0.x * rstd, xh1 = xp0.y * rstd, xh2 = xp1.x * rstd, xh3 = xp1.y * rstd;
        float uw0 = u0 * w0, uw1 = u1 * w1, uw2 = u2 * w2, uw3 = u3 * w3;
        float kd = warp_reduce_sum_f32(fmaf(uw0, xh0, fmaf(uw1, xh1, fmaf(uw2, xh2, uw3 * xh3)))) * INV_D;
        PtxPairIO<T>::store2(dxd + i0, rstd * fmaf(-xh0, kd, uw0), rstd * fmaf(-xh1, kd, uw1));
        PtxPairIO<T>::store2(dxd + j0, rstd * fmaf(-xh2, kd, uw2), rstd * fmaf(-xh3, kd, uw3));
        if (need_dw) { dw0 = fmaf(u0, xh0, dw0); dw1 = fmaf(u1, xh1, dw1); dw2 = fmaf(u2, xh2, dw2); dw3 = fmaf(u3, xh3, dw3); }
    }
    if (need_dw) {
        float* md = smem_dw + wid_cta * 128; md[i0] = dw0; md[i0 + 1] = dw1; md[j0] = dw2; md[j0 + 1] = dw3;
        __syncthreads();
        float* bp = is_q ? dWqp : dWkp;
        bp[lc * 128 + tid] = smem_dw[tid] + smem_dw[128 + tid] + smem_dw[256 + tid] + smem_dw[384 + tid];
        __syncthreads(); __threadfence();
        if (tid == 0) { int32_t* ctr = retire_ctrs + (is_q ? 0 : 1); int32_t prev = ptx_retire_cta_ticket(ctr); smem_is_last = (prev == static_cast<int32_t>(lg) - 1); if (smem_is_last) *ctr = 0; }
        __syncthreads();
        if (smem_is_last) {
            float acc = 0.0f; for (int64_t b = 0; b < lg; ++b) acc += __ldcg(bp + b * 128 + tid);
            (is_q ? dWq : dWk)[tid] = PtxVecTraits<T>::from_f32(acc);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void count_active_labels_ptx_kernel(const int64_t* __restrict__ L, int32_t* __restrict__ Bc, int64_t N, int64_t ign, int64_t V, int64_t cs) {
    __shared__ int32_t sw[8];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int64_t st = static_cast<int64_t>(blockIdx.x) * cs, en = (st + cs < N) ? (st + cs) : N;
    int32_t cnt = 0;
    for (int64_t i = st + tid; i < en; i += 256) { int64_t y = L[i]; if (y != ign && y >= 0 && y < V) ++cnt; }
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

__global__ __launch_bounds__(256, 4)
void scatter_active_labels_ptx_kernel(const int64_t* __restrict__ L, const int32_t* __restrict__ Bc, int64_t* __restrict__ Ao, int64_t* __restrict__ To, int64_t N, int64_t ign, int64_t V, int64_t cs, int32_t nb) {
    __shared__ int32_t sc[256], sw[8], s_base;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    sc[tid] = (tid < nb) ? Bc[tid] : 0;
    __syncthreads();
    if (tid == 0) {
        int32_t bb = 0, tot = 0;
        for (int32_t b = 0; b < nb; ++b) { if (b == static_cast<int32_t>(blockIdx.x)) bb = tot; tot += sc[b]; }
        s_base = bb; if (blockIdx.x == 0) To[0] = static_cast<int64_t>(tot);
    }
    __syncthreads();
    int64_t rbase = static_cast<int64_t>(s_base);
    const int64_t st = static_cast<int64_t>(blockIdx.x) * cs, en = (st + cs < N) ? (st + cs) : N;
    const uint32_t lml = (1u << lane) - 1u;
    for (int64_t tile = st; tile < en; tile += 256) {
        const int64_t idx = tile + tid;
        bool valid = (idx < en) && (L[idx] != ign && L[idx] >= 0 && L[idx] < V);
        uint32_t bal = __ballot_sync(0xffffffffu, valid);
        if (lane == 0) sw[wid] = __popc(bal);
        __syncthreads();
        int32_t wb = 0, tt = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { if (w == wid) wb = tt; tt += sw[w]; }
        if (valid) Ao[rbase + wb + __popc(bal & lml)] = idx;
        rbase += tt;
        __syncthreads();
    }
}

template <typename T, bool FUSED_ADD>
std::vector<torch::Tensor> launch_rmsnorm_fwd_typed(torch::Tensor x, c10::optional<torch::Tensor> r_opt, c10::optional<torch::Tensor> w_opt, float eps, float w_off, bool mul_fp32) {
    const int64_t M = x.size(0), D = x.size(1);
    auto y = torch::empty_like(x), rstd = torch::empty({M}, x.options().dtype(torch::kFloat32));
    torch::Tensor h = FUSED_ADD ? torch::empty_like(x) : torch::Tensor();
    if (M == 0 || D == 0) return FUSED_ADD ? std::vector<torch::Tensor>{y, h, rstd} : std::vector<torch::Tensor>{y, rstd};
    const bool has_w = w_opt.has_value() && w_opt->defined();
    const T* xp = typed_cptr<T>(x), *rp = FUSED_ADD ? typed_cptr<T>(*r_opt) : nullptr, *wp = has_w ? typed_cptr<T>(*w_opt) : nullptr;
    T* yp = typed_ptr<T>(y), *hp = FUSED_ADD ? typed_ptr<T>(h) : nullptr;
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const bool v128 = ((reinterpret_cast<uintptr_t>(xp) | reinterpret_cast<uintptr_t>(yp) | (has_w ? reinterpret_cast<uintptr_t>(wp) : 0u) | (FUSED_ADD ? (reinterpret_cast<uintptr_t>(rp) | reinterpret_cast<uintptr_t>(hp)) : 0u)) & 15u) == 0u && ((D % VEC) == 0);
    const bool u320 = v128 && D > 256 * VEC && D <= 320 * VEC, u512 = v128 && D > 320 * VEC && D <= 512 * VEC;
    const int64_t grid = std::min<int64_t>(M, HOPPER_NUM_SMS * 4);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(x.device().index());
    auto go = [&](auto hw, auto mf) {
        constexpr bool HW = decltype(hw)::value, MF = decltype(mf)::value;
        if (u320) rmsnorm_fwd_ptx_kernel<T, HW, MF, FUSED_ADD, 320><<<grid, 320, 0, st>>>(xp, rp, wp, yp, hp, rstd.data_ptr<float>(), M, D, eps, w_off, true);
        else if (u512) rmsnorm_fwd_ptx_kernel<T, HW, MF, FUSED_ADD, 512><<<grid, 512, 0, st>>>(xp, rp, wp, yp, hp, rstd.data_ptr<float>(), M, D, eps, w_off, true);
        else rmsnorm_fwd_ptx_kernel<T, HW, MF, FUSED_ADD, 256><<<grid, 256, 0, st>>>(xp, rp, wp, yp, hp, rstd.data_ptr<float>(), M, D, eps, w_off, v128);
    };
    if (has_w) { if (mul_fp32) go(std::true_type{}, std::true_type{}); else go(std::true_type{}, std::false_type{}); }
    else { if (mul_fp32) go(std::false_type{}, std::true_type{}); else go(std::false_type{}, std::false_type{}); }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return FUSED_ADD ? std::vector<torch::Tensor>{y, h, rstd} : std::vector<torch::Tensor>{y, rstd};
}

template <typename T>
std::vector<torch::Tensor> launch_rmsnorm_bwd_typed(torch::Tensor dy, c10::optional<torch::Tensor> dh_opt, torch::Tensor x, c10::optional<torch::Tensor> w_opt, torch::Tensor rstd, float w_off, bool need_dw) {
    const int64_t M = x.size(0), D = x.size(1);
    const bool has_w = w_opt.has_value() && w_opt->defined(), has_dh = dh_opt.has_value() && dh_opt->defined();
    auto dx = torch::empty_like(x);
    torch::Tensor dw = (has_w && need_dw) ? torch::empty({D}, w_opt->options()) : torch::Tensor();
    if (M == 0 || D == 0) { if (dw.defined()) dw.zero_(); return {dx, dw}; }
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const T* dyp = typed_cptr<T>(dy), *dhp = has_dh ? typed_cptr<T>(*dh_opt) : nullptr, *xp = typed_cptr<T>(x), *wp = has_w ? typed_cptr<T>(*w_opt) : nullptr;
    T* dxp = typed_ptr<T>(dx), *dwp = (has_w && need_dw) ? typed_ptr<T>(dw) : nullptr;
    const bool v128 = ((reinterpret_cast<uintptr_t>(dyp) | reinterpret_cast<uintptr_t>(xp) | reinterpret_cast<uintptr_t>(dxp) | (has_w ? reinterpret_cast<uintptr_t>(wp) : 0u) | ((has_w && need_dw) ? reinterpret_cast<uintptr_t>(dwp) : 0u) | (has_dh ? reinterpret_cast<uintptr_t>(dhp) : 0u)) & 15u) == 0u && ((D % VEC) == 0);
    const bool u320 = v128 && D > 256 * VEC && D <= 320 * VEC, u512 = v128 && D > 320 * VEC && D <= 512 * VEC;
    const int64_t n_ctas = std::min<int64_t>(M, (M <= 512) ? HOPPER_NUM_SMS : HOPPER_NUM_SMS * 2);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(x.device().index());
    float* dwp_part = nullptr; int32_t* rctr = nullptr;
    if (has_w && need_dw) { auto ws = get_norm_bwd_workspace(x.device(), st, n_ctas * D); dwp_part = ws.first; rctr = ws.second; }
    auto go = [&](auto hw, auto dh) {
        constexpr bool HW = decltype(hw)::value, DH = decltype(dh)::value;
        if (u320) rmsnorm_bwd_ptx_kernel<T, HW, DH, 320><<<n_ctas, 320, 0, st>>>(dyp, dhp, xp, wp, rstd.data_ptr<float>(), dxp, dwp_part, dwp, rctr, M, D, w_off, need_dw, true);
        else if (u512) rmsnorm_bwd_ptx_kernel<T, HW, DH, 512><<<n_ctas, 512, 0, st>>>(dyp, dhp, xp, wp, rstd.data_ptr<float>(), dxp, dwp_part, dwp, rctr, M, D, w_off, need_dw, true);
        else rmsnorm_bwd_ptx_kernel<T, HW, DH, 256><<<n_ctas, 256, 0, st>>>(dyp, dhp, xp, wp, rstd.data_ptr<float>(), dxp, dwp_part, dwp, rctr, M, D, w_off, need_dw, v128);
    };
    if (has_w) { if (has_dh) go(std::true_type{}, std::true_type{}); else go(std::true_type{}, std::false_type{}); }
    else { if (has_dh) go(std::false_type{}, std::true_type{}); else go(std::false_type{}, std::false_type{}); }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dx, dw};
}

template <typename T>
void launch_rowwise_ce_typed(torch::Tensor logits, torch::Tensor labels, torch::Tensor loss_o, torch::Tensor corr_o, int64_t ign, float sc, bool has_sc, float ls, bool has_ls, bool wg) {
    const int64_t nr = logits.size(0), V = logits.size(1); if (nr == 0 || V == 0) return;
    const int64_t rb = std::max<int64_t>(1, V * static_cast<int64_t>(sizeof(T)));
    const int64_t grid = std::min<int64_t>(nr, std::max<int64_t>(32, std::min<int64_t>(HOPPER_NUM_SMS, (38LL * 1024LL * 1024LL) / rb)));
    cudaStream_t st = at::cuda::getCurrentCUDAStream(logits.device().index());
    const float inv_sc = has_sc ? (1.0f / sc) : 0.0f;
    #define LCE(SC, LS, WG) rowwise_softcap_ce_inplace_ptx_kernel<T, SC, LS, WG><<<grid, 1024, 0, st>>>(typed_ptr<T>(logits), labels.data_ptr<int64_t>(), loss_o.data_ptr<float>(), corr_o.data_ptr<float>(), nr, V, logits.stride(0), ign, sc, inv_sc, ls); break
    switch ((has_sc ? 4 : 0) | (has_ls ? 2 : 0) | (wg ? 1 : 0)) {
        case 0: LCE(false, false, false); case 1: LCE(false, false, true); case 2: LCE(false, true, false); case 3: LCE(false, true, true);
        case 4: LCE(true, false, false); case 5: LCE(true, false, true); case 6: LCE(true, true, false); case 7: LCE(true, true, true);
    }
    #undef LCE
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T>
void launch_tp_vocab_ce_stats_typed(torch::Tensor logits, torch::Tensor labels, torch::Tensor okey, torch::Tensor lmax, torch::Tensor lsum, torch::Tensor ltgt, int64_t vs, int64_t vt, int64_t ign, float sc, bool has_sc, float ls, bool has_ls) {
    const int64_t nr = logits.size(0), Vl = logits.size(1); if (nr == 0 || Vl == 0) return;
    const int64_t rb = std::max<int64_t>(1, Vl * static_cast<int64_t>(sizeof(T)));
    const int64_t grid = std::min<int64_t>(nr, std::max<int64_t>(32, std::min<int64_t>(HOPPER_NUM_SMS, (38LL * 1024LL * 1024LL) / rb)));
    cudaStream_t st = at::cuda::getCurrentCUDAStream(logits.device().index());
    const float inv_sc = has_sc ? (1.0f / sc) : 0.0f;
    #define LTPS(SC, LS) tp_vocab_ce_stats_ptx_kernel<T, SC, LS><<<grid, 1024, 0, st>>>(typed_cptr<T>(logits), labels.data_ptr<int64_t>(), okey.data_ptr<int64_t>(), lmax.data_ptr<float>(), lsum.data_ptr<float>(), ltgt.data_ptr<float>(), nr, Vl, logits.stride(0), vs, vt, ign, sc, inv_sc, ls); break
    switch ((has_sc ? 2 : 0) | (has_ls ? 1 : 0)) {
        case 0: LTPS(false, false); case 1: LTPS(false, true); case 2: LTPS(true, false); case 3: LTPS(true, true);
    }
    #undef LTPS
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T>
void launch_tp_vocab_ce_grad_typed(torch::Tensor logits, torch::Tensor labels, torch::Tensor lse2, int64_t vs, int64_t vt, int64_t ign, float sc, bool has_sc, float ls, bool has_ls) {
    const int64_t nr = logits.size(0), Vl = logits.size(1); if (nr == 0 || Vl == 0) return;
    const int64_t rb = std::max<int64_t>(1, Vl * static_cast<int64_t>(sizeof(T)));
    const int64_t grid = std::min<int64_t>(nr, std::max<int64_t>(32, std::min<int64_t>(HOPPER_NUM_SMS, (38LL * 1024LL * 1024LL) / rb)));
    cudaStream_t st = at::cuda::getCurrentCUDAStream(logits.device().index());
    const float inv_sc = has_sc ? (1.0f / sc) : 0.0f;
    #define LTPG(SC, LS) tp_vocab_ce_grad_inplace_ptx_kernel<T, SC, LS><<<grid, 1024, 0, st>>>(typed_ptr<T>(logits), labels.data_ptr<int64_t>(), lse2.data_ptr<float>(), nr, Vl, logits.stride(0), vs, vt, ign, sc, inv_sc, ls); break
    switch ((has_sc ? 2 : 0) | (has_ls ? 1 : 0)) {
        case 0: LTPG(false, false); case 1: LTPG(false, true); case 2: LTPG(true, false); case 3: LTPG(true, true);
    }
    #undef LTPG
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T>
torch::Tensor launch_packed_swiglu_fwd_typed(torch::Tensor gu) {
    const int64_t M = gu.size(0), I = gu.size(1) / 2; auto out = torch::empty({M, I}, gu.options());
    if (M == 0 || I == 0) return out;
    const T* gup = typed_cptr<T>(gu); T* op = typed_ptr<T>(out);
    const bool v128 = ((reinterpret_cast<uintptr_t>(gup) | reinterpret_cast<uintptr_t>(op)) & 15u) == 0u && ((I % PtxVecTraits<T>::VEC) == 0);
    packed_swiglu_fwd_ptx_kernel<T><<<std::min<int64_t>(M, HOPPER_NUM_SMS * 4), 256, 0, at::cuda::getCurrentCUDAStream(gu.device().index())>>>(gup, op, M, I, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return out;
}

template <typename T>
std::vector<torch::Tensor> launch_packed_swiglu_bwd_recompute_typed(torch::Tensor dh, torch::Tensor gu, bool need_h) {
    const int64_t M = gu.size(0), I = gu.size(1) / 2;
    auto dgu = torch::empty_like(gu); torch::Tensor hr = need_h ? torch::empty({M, I}, gu.options()) : torch::Tensor();
    if (M == 0 || I == 0) return {dgu, hr};
    const T* dhp = typed_cptr<T>(dh), *gup = typed_cptr<T>(gu); T* dgup = typed_ptr<T>(dgu), *hrp = need_h ? typed_ptr<T>(hr) : nullptr;
    const bool v128 = ((reinterpret_cast<uintptr_t>(dhp) | reinterpret_cast<uintptr_t>(gup) | reinterpret_cast<uintptr_t>(dgup) | (need_h ? reinterpret_cast<uintptr_t>(hrp) : 0u)) & 15u) == 0u && ((I % PtxVecTraits<T>::VEC) == 0);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(gu.device().index());
    const int64_t grid = std::min<int64_t>(M, HOPPER_NUM_SMS * 4);
    if (need_h) packed_swiglu_bwd_recompute_ptx_kernel<T, true><<<grid, 256, 0, st>>>(dhp, gup, dgup, hrp, M, I, v128);
    else packed_swiglu_bwd_recompute_ptx_kernel<T, false><<<grid, 256, 0, st>>>(dhp, gup, dgup, nullptr, M, I, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return {dgu, hr};
}

template <typename T>
std::vector<torch::Tensor> launch_qkv_fwd_typed(torch::Tensor qkv, c10::optional<torch::Tensor> qw, c10::optional<torch::Tensor> kw, torch::Tensor cos, torch::Tensor sin, int64_t Hq, int64_t Hkv, int64_t D, float eps, float w_off, bool mul_fp32) {
    TORCH_CHECK(D == 128, "qkv_qknorm_rope_bshd_fwd_cuda requires head_dim=128");
    const int64_t B = qkv.size(0), S = qkv.size(1);
    auto qo = torch::empty({B, S, Hq, D}, qkv.options()), ko = torch::empty({B, S, Hkv, D}, qkv.options()), vo = torch::empty({B, S, Hkv, D}, qkv.options());
    auto rq = torch::empty({B, S, Hq}, qkv.options().dtype(torch::kFloat32)), rk = torch::empty({B, S, Hkv}, qkv.options().dtype(torch::kFloat32));
    if (B == 0 || S == 0) return {qo, ko, vo, rq, rk};
    const bool hqw = qw.has_value() && qw->defined(), hkw = kw.has_value() && kw->defined();
    TORCH_CHECK(hqw == hkw, "qw and kw presence must match");
    const int64_t grid = std::min<int64_t>((B * S * (Hq + 2 * Hkv) + 3) / 4, HOPPER_NUM_SMS * 8);
    const int64_t cs_sb = (cos.size(0) == 1) ? 0 : cos.stride(0), cs_ss = cos.stride(1);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(qkv.device().index());
    auto go = [&](auto hw, auto mf) {
        qkv_qknorm_rope_bshd_fwd_hd128_ptx_kernel<T, decltype(hw)::value, decltype(hw)::value, decltype(mf)::value><<<grid, 128, 0, st>>>(
            typed_cptr<T>(qkv), hqw ? typed_cptr<T>(*qw) : nullptr, hkw ? typed_cptr<T>(*kw) : nullptr, typed_cptr<T>(cos), typed_cptr<T>(sin),
            typed_ptr<T>(qo), typed_ptr<T>(ko), typed_ptr<T>(vo), rq.data_ptr<float>(), rk.data_ptr<float>(),
            B, S, Hq, Hkv, pow2_shift_host(Hq), pow2_shift_host(Hkv), pow2_shift_host(S), cs_sb, cs_ss, eps, w_off, cos.size(-1) == 64);
    };
    if (hqw) { if (mul_fp32) go(std::true_type{}, std::true_type{}); else go(std::true_type{}, std::false_type{}); }
    else go(std::false_type{}, std::false_type{});
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return {qo, ko, vo, rq, rk};
}

template <typename T>
std::vector<torch::Tensor> launch_qkv_bwd_typed(torch::Tensor dq, torch::Tensor dk, torch::Tensor dv, torch::Tensor qkv, c10::optional<torch::Tensor> qw, c10::optional<torch::Tensor> kw, torch::Tensor rq, torch::Tensor rk, torch::Tensor cos, torch::Tensor sin, int64_t Hq, int64_t Hkv, int64_t D, float w_off, bool ndwq, bool ndwk) {
    TORCH_CHECK(D == 128, "qkv_qknorm_rope_bshd_bwd_cuda requires head_dim=128");
    const int64_t B = qkv.size(0), S = qkv.size(1);
    const bool hqw = qw.has_value() && qw->defined(), hkw = kw.has_value() && kw->defined();
    auto dqkv = torch::empty_like(qkv);
    torch::Tensor dwq = (hqw && ndwq) ? torch::empty({D}, qw->options()) : torch::Tensor();
    torch::Tensor dwk = (hkw && ndwk) ? torch::empty({D}, kw->options()) : torch::Tensor();
    if (B == 0 || S == 0) { if (dwq.defined()) dwq.zero_(); if (dwk.defined()) dwk.zero_(); return {dqkv, dwq, dwk}; }
    const int64_t nq = std::min<int64_t>(std::max<int64_t>(1, (B * S * Hq + 3) / 4), HOPPER_NUM_SMS);
    const int64_t nk = std::min<int64_t>(std::max<int64_t>(1, (B * S * Hkv + 3) / 4), HOPPER_NUM_SMS / 2);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(qkv.device().index());
    float* dWqp = nullptr, *dWkp = nullptr; int32_t* rctrs = nullptr;
    if ((hqw && ndwq) || (hkw && ndwk)) { auto ws = get_norm_bwd_workspace(qkv.device(), st, (nq + nk) * D); dWqp = ws.first; dWkp = ws.first + nq * D; rctrs = ws.second; }
    const int64_t cs_sb = (cos.size(0) == 1) ? 0 : cos.stride(0), cs_ss = cos.stride(1);
    auto go = [&](auto hw) {
        qkv_qknorm_rope_bshd_bwd_hd128_ptx_kernel<T, decltype(hw)::value, decltype(hw)::value><<<nq + nk + nk, 128, 0, st>>>(
            typed_cptr<T>(dq), typed_cptr<T>(dk), typed_cptr<T>(dv), typed_cptr<T>(qkv), hqw ? typed_cptr<T>(*qw) : nullptr, hkw ? typed_cptr<T>(*kw) : nullptr,
            rq.data_ptr<float>(), rk.data_ptr<float>(), typed_cptr<T>(cos), typed_cptr<T>(sin), typed_ptr<T>(dqkv), dWqp, dWkp,
            (hqw && ndwq) ? typed_ptr<T>(dwq) : nullptr, (hkw && ndwk) ? typed_ptr<T>(dwk) : nullptr, rctrs,
            B, S, Hq, Hkv, pow2_shift_host(Hq), pow2_shift_host(Hkv), pow2_shift_host(S), cs_sb, cs_ss, nq, nk, nk, w_off, ndwq, ndwk, cos.size(-1) == 64);
    };
    if (hqw) go(std::true_type{}); else go(std::false_type{});
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return {dqkv, dwq, dwk};
}

template <typename T>
std::tuple<torch::Tensor, int64_t, int64_t> launch_philox_fwd_typed(torch::Tensor x, double p) {
    TORCH_CHECK(x.is_contiguous() && p >= 0.0 && p < 1.0);
    const int64_t N = x.numel(); auto out = torch::empty_like(x);
    auto gen = at::check_generator<at::CUDAGeneratorImpl>(at::cuda::detail::getDefaultCUDAGenerator(x.get_device()));
    uint64_t seed = 0, off = 0;
    { std::lock_guard<std::mutex> lk(gen->mutex_); seed = gen->current_seed(); off = gen->get_offset(); gen->set_offset(off + 4); }
    if (N == 0) return {out, static_cast<int64_t>(seed), static_cast<int64_t>(off)};
    const T* xp = typed_cptr<T>(x); T* op = typed_ptr<T>(out);
    const bool v128 = ((reinterpret_cast<uintptr_t>(xp) | reinterpret_cast<uintptr_t>(op)) & 15u) == 0u;
    const int64_t work = v128 ? ((N + PtxVecTraits<T>::VEC - 1) / PtxVecTraits<T>::VEC) : N;
    philox_dropout_fwd_ptx_kernel<T><<<std::max<int64_t>(1, std::min<int64_t>((work + 255) / 256, HOPPER_NUM_SMS * 8)), 256, 0, at::cuda::getCurrentCUDAStream(x.device().index())>>>(
        xp, op, N, (p <= 0.0) ? 0u : static_cast<uint32_t>(p * 4294967296.0), static_cast<float>(1.0 / (1.0 - p)), seed, off, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); return {out, static_cast<int64_t>(seed), static_cast<int64_t>(off)};
}

template <typename T>
void launch_philox_bwd_add_typed(c10::optional<torch::Tensor> dxb, c10::optional<torch::Tensor> dxl, c10::optional<torch::Tensor> xin, c10::optional<torch::Tensor> xdo, double p, uint64_t seed, uint64_t off) {
    const bool hdx = dxb.has_value() && dxl.has_value(), hxd = xin.has_value() && xdo.has_value();
    if (!hdx && !hxd) return;
    const int64_t N = hdx ? dxb->numel() : xin->numel(); if (N == 0) return;
    T* dxbp = hdx ? typed_ptr<T>(*dxb) : nullptr, *xdop = hxd ? typed_ptr<T>(*xdo) : nullptr;
    const T* dxlp = hdx ? typed_cptr<T>(*dxl) : nullptr, *xinp = hxd ? typed_cptr<T>(*xin) : nullptr;
    const bool v128 = ((reinterpret_cast<uintptr_t>(dxbp) | reinterpret_cast<uintptr_t>(dxlp) | reinterpret_cast<uintptr_t>(xinp) | reinterpret_cast<uintptr_t>(xdop)) & 15u) == 0u;
    const int64_t work = v128 ? ((N + PtxVecTraits<T>::VEC - 1) / PtxVecTraits<T>::VEC) : N;
    const int64_t grid = std::max<int64_t>(1, std::min<int64_t>((work + 255) / 256, HOPPER_NUM_SMS * 8));
    cudaStream_t st = at::cuda::getCurrentCUDAStream((hdx ? dxb->device() : xin->device()).index());
    const uint32_t th = (p <= 0.0) ? 0u : static_cast<uint32_t>(p * 4294967296.0); const float ik = static_cast<float>(1.0 / (1.0 - p));
    if (hdx && hxd) philox_dropout_bwd_add_ptx_kernel<T, true, true><<<grid, 256, 0, st>>>(dxbp, dxlp, xinp, xdop, N, th, ik, seed, off, v128);
    else if (hdx) philox_dropout_bwd_add_ptx_kernel<T, true, false><<<grid, 256, 0, st>>>(dxbp, dxlp, nullptr, nullptr, N, th, ik, seed, off, v128);
    else philox_dropout_bwd_add_ptx_kernel<T, false, true><<<grid, 256, 0, st>>>(nullptr, nullptr, xinp, xdop, N, th, ik, seed, off, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace

#define DISPATCH_PTX(DT, CALL) if ((DT) == torch::kBFloat16) { using s_t = __nv_bfloat16; return CALL; } if ((DT) == torch::kFloat16) { using s_t = __half; return CALL; } if ((DT) == torch::kFloat32) { using s_t = float; return CALL; } TORCH_CHECK(false, "Unsupported dtype")
std::vector<torch::Tensor> rmsnorm_fwd_cuda(torch::Tensor x, c10::optional<torch::Tensor> w, double eps, double wo, bool mf) { const at::cuda::CUDAGuard g(x.device()); DISPATCH_PTX(x.scalar_type(), (launch_rmsnorm_fwd_typed<s_t, false>(x, c10::nullopt, w, float(eps), float(wo), mf))); }
std::vector<torch::Tensor> rmsnorm_bwd_cuda(torch::Tensor dy, torch::Tensor x, c10::optional<torch::Tensor> w, torch::Tensor rstd, double wo, bool ndw) { const at::cuda::CUDAGuard g(x.device()); DISPATCH_PTX(x.scalar_type(), (launch_rmsnorm_bwd_typed<s_t>(dy, c10::nullopt, x, w, rstd, float(wo), ndw))); }
std::vector<torch::Tensor> fused_add_rmsnorm_fwd_cuda(torch::Tensor x, torch::Tensor r, c10::optional<torch::Tensor> w, double eps, double wo, bool mf) { const at::cuda::CUDAGuard g(x.device()); DISPATCH_PTX(x.scalar_type(), (launch_rmsnorm_fwd_typed<s_t, true>(x, r, w, float(eps), float(wo), mf))); }
std::vector<torch::Tensor> fused_add_rmsnorm_bwd_cuda(torch::Tensor dy, c10::optional<torch::Tensor> dh, torch::Tensor h, c10::optional<torch::Tensor> w, torch::Tensor rstd, double wo, bool ndw) { const at::cuda::CUDAGuard g(h.device()); DISPATCH_PTX(h.scalar_type(), (launch_rmsnorm_bwd_typed<s_t>(dy, dh, h, w, rstd, float(wo), ndw))); }
void rowwise_softcap_ce_inplace_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor lo, torch::Tensor co, int64_t ign, double sc, bool hsc, double ls, bool hls, bool wg) {
    const at::cuda::CUDAGuard g(logits.device());
    if (logits.scalar_type() == torch::kBFloat16) launch_rowwise_ce_typed<__nv_bfloat16>(logits, labels, lo, co, ign, float(sc), hsc, float(ls), hls, wg);
    else if (logits.scalar_type() == torch::kFloat16) launch_rowwise_ce_typed<__half>(logits, labels, lo, co, ign, float(sc), hsc, float(ls), hls, wg);
    else if (logits.scalar_type() == torch::kFloat32) launch_rowwise_ce_typed<float>(logits, labels, lo, co, ign, float(sc), hsc, float(ls), hls, wg);
    else TORCH_CHECK(false, "Unsupported dtype");
}
torch::Tensor packed_swiglu_fwd_cuda(torch::Tensor gu) { const at::cuda::CUDAGuard g(gu.device()); DISPATCH_PTX(gu.scalar_type(), (launch_packed_swiglu_fwd_typed<s_t>(gu))); }
std::vector<torch::Tensor> packed_swiglu_bwd_recompute_cuda(torch::Tensor dh, torch::Tensor gu, bool nh) { const at::cuda::CUDAGuard g(gu.device()); DISPATCH_PTX(gu.scalar_type(), (launch_packed_swiglu_bwd_recompute_typed<s_t>(dh, gu, nh))); }
std::vector<torch::Tensor> qkv_qknorm_rope_bshd_fwd_cuda(torch::Tensor qkv, c10::optional<torch::Tensor> qw, c10::optional<torch::Tensor> kw, torch::Tensor cos, torch::Tensor sin, int64_t hq, int64_t hkv, int64_t hd, double eps, double wo, bool mf) { const at::cuda::CUDAGuard g(qkv.device()); DISPATCH_PTX(qkv.scalar_type(), (launch_qkv_fwd_typed<s_t>(qkv, qw, kw, cos, sin, hq, hkv, hd, float(eps), float(wo), mf))); }
std::vector<torch::Tensor> qkv_qknorm_rope_bshd_bwd_cuda(torch::Tensor dq, torch::Tensor dk, torch::Tensor dv, torch::Tensor qkv, c10::optional<torch::Tensor> qw, c10::optional<torch::Tensor> kw, torch::Tensor rq, torch::Tensor rk, torch::Tensor cos, torch::Tensor sin, int64_t hq, int64_t hkv, int64_t hd, double wo, bool ndwq, bool ndwk) { const at::cuda::CUDAGuard g(qkv.device()); DISPATCH_PTX(qkv.scalar_type(), (launch_qkv_bwd_typed<s_t>(dq, dk, dv, qkv, qw, kw, rq, rk, cos, sin, hq, hkv, hd, float(wo), ndwq, ndwk))); }
std::tuple<torch::Tensor, int64_t, int64_t> ptx_philox_dropout_fwd_cuda(torch::Tensor x, double p) { const at::cuda::CUDAGuard g(x.device()); DISPATCH_PTX(x.scalar_type(), (launch_philox_fwd_typed<s_t>(x, p))); }
void ptx_philox_dropout_bwd_add_cuda(c10::optional<torch::Tensor> dxb, c10::optional<torch::Tensor> dxl, c10::optional<torch::Tensor> xin, c10::optional<torch::Tensor> xdo, double p, int64_t seed, int64_t off) {
    const bool hdx = dxb.has_value() && dxl.has_value(), hxd = xin.has_value() && xdo.has_value(); if (!hdx && !hxd) return;
    const torch::Tensor& ref = hdx ? *dxb : *xin; const at::cuda::CUDAGuard g(ref.device());
    if (ref.scalar_type() == torch::kBFloat16) launch_philox_bwd_add_typed<__nv_bfloat16>(dxb, dxl, xin, xdo, p, uint64_t(seed), uint64_t(off));
    else if (ref.scalar_type() == torch::kFloat16) launch_philox_bwd_add_typed<__half>(dxb, dxl, xin, xdo, p, uint64_t(seed), uint64_t(off));
    else if (ref.scalar_type() == torch::kFloat32) launch_philox_bwd_add_typed<float>(dxb, dxl, xin, xdo, p, uint64_t(seed), uint64_t(off));
    else TORCH_CHECK(false, "Unsupported dtype");
}
void compact_active_labels_cuda(torch::Tensor labels, torch::Tensor active_out, torch::Tensor pinned_total_cpu, int64_t ign, int64_t V) {
    const at::cuda::CUDAGuard g(labels.device()); const int64_t N = labels.numel();
    TORCH_CHECK(labels.scalar_type() == torch::kInt64 && labels.is_contiguous() && active_out.scalar_type() == torch::kInt64 && active_out.is_contiguous() && active_out.numel() >= N);
    TORCH_CHECK(!pinned_total_cpu.is_cuda() && pinned_total_cpu.scalar_type() == torch::kInt64 && pinned_total_cpu.numel() >= 1);
    if (N == 0) { pinned_total_cpu.data_ptr<int64_t>()[0] = 0; return; }
    const int32_t nb = static_cast<int32_t>(std::min<int64_t>(256, (N + 255) / 256));
    const int64_t cs = (N + nb - 1) / nb;
    auto bc = torch::empty({nb}, labels.options().dtype(torch::kInt32)), tot = torch::empty({1}, labels.options().dtype(torch::kInt64));
    cudaStream_t st = at::cuda::getCurrentCUDAStream(labels.device().index());
    count_active_labels_ptx_kernel<<<nb, 256, 0, st>>>(labels.data_ptr<int64_t>(), bc.data_ptr<int32_t>(), N, ign, V, cs);
    scatter_active_labels_ptx_kernel<<<nb, 256, 0, st>>>(labels.data_ptr<int64_t>(), bc.data_ptr<int32_t>(), active_out.data_ptr<int64_t>(), tot.data_ptr<int64_t>(), N, ign, V, cs, nb);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    TORCH_CHECK(cudaMemcpyAsync(pinned_total_cpu.data_ptr<int64_t>(), tot.data_ptr<int64_t>(), sizeof(int64_t), cudaMemcpyDeviceToHost, st) == cudaSuccess);
}
void tp_vocab_ce_stats_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor okey, torch::Tensor lmax, torch::Tensor lsum, torch::Tensor ltgt, int64_t vs, int64_t vt, int64_t ign, double sc, bool hsc, double ls, bool hls) {
    const at::cuda::CUDAGuard g(logits.device());
    if (logits.scalar_type() == torch::kBFloat16) launch_tp_vocab_ce_stats_typed<__nv_bfloat16>(logits, labels, okey, lmax, lsum, ltgt, vs, vt, ign, float(sc), hsc, float(ls), hls);
    else if (logits.scalar_type() == torch::kFloat16) launch_tp_vocab_ce_stats_typed<__half>(logits, labels, okey, lmax, lsum, ltgt, vs, vt, ign, float(sc), hsc, float(ls), hls);
    else if (logits.scalar_type() == torch::kFloat32) launch_tp_vocab_ce_stats_typed<float>(logits, labels, okey, lmax, lsum, ltgt, vs, vt, ign, float(sc), hsc, float(ls), hls);
    else TORCH_CHECK(false, "Unsupported dtype");
}
void tp_vocab_ce_combine_stats_cuda(torch::Tensor okey, torch::Tensor labels, torch::Tensor lmax, torch::Tensor lsum, torch::Tensor ltgt, torch::Tensor sbuf, torch::Tensor gmax, torch::Tensor corr, int64_t vt, int64_t ign) {
    const at::cuda::CUDAGuard g(okey.device()); const int64_t nr = okey.numel(); if (nr == 0) return;
    cudaStream_t st = at::cuda::getCurrentCUDAStream(okey.device().index());
    tp_vocab_ce_combine_stats_ptx_kernel<<<(nr + 255) / 256, 256, 0, st>>>(okey.data_ptr<int64_t>(), labels.data_ptr<int64_t>(), lmax.data_ptr<float>(), lsum.data_ptr<float>(), ltgt.data_ptr<float>(), sbuf.data_ptr<float>(), gmax.data_ptr<float>(), corr.data_ptr<float>(), nr, vt, ign);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void tp_vocab_ce_grad_inplace_cuda(torch::Tensor logits, torch::Tensor labels, torch::Tensor lse2, int64_t vs, int64_t vt, int64_t ign, double sc, bool hsc, double ls, bool hls) {
    const at::cuda::CUDAGuard g(logits.device());
    if (logits.scalar_type() == torch::kBFloat16) launch_tp_vocab_ce_grad_typed<__nv_bfloat16>(logits, labels, lse2, vs, vt, ign, float(sc), hsc, float(ls), hls);
    else if (logits.scalar_type() == torch::kFloat16) launch_tp_vocab_ce_grad_typed<__half>(logits, labels, lse2, vs, vt, ign, float(sc), hsc, float(ls), hls);
    else if (logits.scalar_type() == torch::kFloat32) launch_tp_vocab_ce_grad_typed<float>(logits, labels, lse2, vs, vt, ign, float(sc), hsc, float(ls), hls);
    else TORCH_CHECK(false, "Unsupported dtype");
}
"""


def get_core_ptx_ext(force_reload: bool = False) -> Any:
    """Compile once and return the Hopper sm_90a PTX core extension."""
    global _ext_module
    if not _is_hopper_cuda():
        return None
    if _ext_module is not None and not force_reload:
        return _ext_module
    with _ext_lock:
        if _ext_module is not None and not force_reload:
            return _ext_module
        hdir = Path(__file__).resolve().parent
        sig = hashlib.sha256(
            ((hdir / "sm90_ptx_primitives.cuh").read_text(encoding="utf-8") + _CORE_CPP_SRC + _CORE_CUDA_SRC).encode(
                "utf-8"
            )
        ).hexdigest()[:12]
        _ext_module = load_inline(
            name=f"halo_core_sm90_ptx_ext_{sig}",
            cpp_sources=_CORE_CPP_SRC,
            cuda_sources=_CORE_CUDA_SRC,
            functions=[
                "rmsnorm_fwd_cuda",
                "rmsnorm_bwd_cuda",
                "fused_add_rmsnorm_fwd_cuda",
                "fused_add_rmsnorm_bwd_cuda",
                "rowwise_softcap_ce_inplace_cuda",
                "packed_swiglu_fwd_cuda",
                "packed_swiglu_bwd_recompute_cuda",
                "qkv_qknorm_rope_bshd_fwd_cuda",
                "qkv_qknorm_rope_bshd_bwd_cuda",
                "ptx_philox_dropout_fwd_cuda",
                "ptx_philox_dropout_bwd_add_cuda",
                "compact_active_labels_cuda",
                "tp_vocab_ce_stats_cuda",
                "tp_vocab_ce_combine_stats_cuda",
                "tp_vocab_ce_grad_inplace_cuda",
            ],
            extra_include_paths=[str(hdir)],
            extra_cflags=["-O3"],
            extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-O3"],
            with_cuda=True,
            verbose=False,
        )
        return _ext_module


def warm_core_ptx_ext() -> Any:
    """Pre-compile/load the Hopper PTX core extension (no-op off Hopper)."""
    return get_core_ptx_ext()


def _can_ptx(t: torch.Tensor) -> bool:
    return t.is_cuda and t.dtype in _CUDA_PTX_DTYPES and get_core_ptx_ext() is not None


def _wdt(x: torch.Tensor) -> torch.dtype:
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def _eager_rms_fwd(x: torch.Tensor, w: torch.Tensor | None, eps: float, w_off: float, mul_fp32: bool):
    dt = _wdt(x)
    xf = x.to(dt)
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    xh = xf * rstd
    if w is not None:
        wf = w.to(dt) + w_off
        y = (xh * wf).to(x.dtype) if (mul_fp32 or dt == torch.float64) else (xh.to(x.dtype) * wf.to(x.dtype))
    else:
        y = xh.to(x.dtype)
    return y, rstd.squeeze(-1)


def _eager_rms_bwd(
    dy: torch.Tensor,
    dh: torch.Tensor | None,
    x: torch.Tensor,
    w: torch.Tensor | None,
    rstd: torch.Tensor,
    w_off: float,
    need_dw: bool,
):
    dt = _wdt(x)
    xf, dyf, rf = x.to(dt), dy.to(dt), rstd.to(dt).unsqueeze(-1)
    xh = xf * rf
    g = dyf * (w.to(dt) + w_off) if w is not None else dyf
    dxf = rf * (g - xh * (g * xh).mean(dim=-1, keepdim=True)) + (dh.to(dt) if dh is not None else 0.0)
    dw = (dyf * xh).sum(dim=0).to(w.dtype) if (w is not None and need_dw) else None
    return dxf.to(x.dtype), dw


def _eager_rope_one(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, is_bwd: bool) -> torch.Tensor:
    dt = _wdt(x)
    xf, c, s = x.to(dt), cos.to(dt).unsqueeze(2), sin.to(dt).unsqueeze(2)
    half = xf.shape[-1] // 2
    x0, x1, c0, s0 = xf[..., :half], xf[..., half:], c[..., :half], s[..., :half]
    y0, y1 = (x0 * c0 + x1 * s0, -x0 * s0 + x1 * c0) if is_bwd else (x0 * c0 - x1 * s0, x1 * c0 + x0 * s0)
    return torch.cat((y0, y1), dim=-1).to(x.dtype)


class _PTXRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps: float, w_off: float, mul_fp32: bool):
        orig = x.shape
        x2 = x.contiguous().view(-1, orig[-1])
        wc = weight.contiguous().to(x2.dtype) if weight is not None else None
        y2, rstd = (
            get_core_ptx_ext().rmsnorm_fwd_cuda(x2, wc, eps, w_off, mul_fp32)
            if _can_ptx(x2)
            else _eager_rms_fwd(x2, wc, eps, w_off, mul_fp32)
        )
        ctx.save_for_backward(x2, wc if wc is not None else torch.empty(0, device=x2.device), rstd)
        ctx.meta = (weight is not None, weight.dtype if weight is not None else None, w_off, orig)
        return y2.view(orig)

    @staticmethod
    def backward(ctx, dy):
        x2, ws, rstd = ctx.saved_tensors
        has_w, wdt, w_off, orig = ctx.meta
        wc = ws if has_w else None
        dy2 = dy.contiguous().to(x2.dtype).view(-1, orig[-1])
        ndw = bool(has_w and ctx.needs_input_grad[1])
        if _can_ptx(x2):
            dx2, dwo = get_core_ptx_ext().rmsnorm_bwd_cuda(dy2, x2, wc, rstd, w_off, ndw)
            dw = dwo.to(wdt) if (ndw and dwo is not None and dwo.numel() > 0) else None
        else:
            dx2, dwr = _eager_rms_bwd(dy2, None, x2, wc, rstd, w_off, ndw)
            dw = dwr.to(wdt) if (dwr is not None and wdt is not None) else None
        return dx2.view(orig), dw, None, None, None


class _PTXFusedAddRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, eps: float, w_off: float, mul_fp32: bool):
        orig = x.shape
        x2, r2 = x.contiguous().view(-1, orig[-1]), residual.contiguous().to(x.dtype).view(-1, orig[-1])
        wc = weight.contiguous().to(x2.dtype) if weight is not None else None
        if _can_ptx(x2):
            y2, h2, rstd = get_core_ptx_ext().fused_add_rmsnorm_fwd_cuda(x2, r2, wc, eps, w_off, mul_fp32)
        else:
            h2 = x2 + r2
            y2, rstd = _eager_rms_fwd(h2, wc, eps, w_off, mul_fp32)
        ctx.save_for_backward(h2, wc if wc is not None else torch.empty(0, device=x2.device), rstd)
        ctx.meta = (weight is not None, weight.dtype if weight is not None else None, residual.dtype, w_off, orig)
        return y2.view(orig), h2.view(orig)

    @staticmethod
    def backward(ctx, dy, dh):
        h2, ws, rstd = ctx.saved_tensors
        has_w, wdt, rdt, w_off, orig = ctx.meta
        wc = ws if has_w else None
        dy2 = dy.contiguous().to(h2.dtype).view(-1, orig[-1])
        dh2 = dh.contiguous().to(h2.dtype).view(-1, orig[-1]) if dh is not None else None
        ndw = bool(has_w and ctx.needs_input_grad[2])
        if _can_ptx(h2):
            dx2, dwo = get_core_ptx_ext().fused_add_rmsnorm_bwd_cuda(dy2, dh2, h2, wc, rstd, w_off, ndw)
            dw = dwo.to(wdt) if (ndw and dwo is not None and dwo.numel() > 0) else None
        else:
            dx2, dwr = _eager_rms_bwd(dy2, dh2, h2, wc, rstd, w_off, ndw)
            dw = dwr.to(wdt) if (dwr is not None and wdt is not None) else None
        dx = dx2.view(orig)
        return dx, (dx if dx.dtype == rdt else dx.to(rdt)), dw, None, None, None


def ptx_rmsnorm(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    eps: float = 1e-6,
    *,
    weight_offset: float = 0.0,
    mul_in_fp32: bool = False,
) -> torch.Tensor:
    """Hopper PTX RMSNorm supporting both llama and gemma casting modes."""
    xl, wl = _unwrap_local_tensor(x), _unwrap_local_tensor(weight)
    assert xl is not None
    return _PTXRMSNormFn.apply(xl, wl, float(eps), float(weight_offset), bool(mul_in_fp32))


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
    xl, rl, wl = _unwrap_local_tensor(x), _unwrap_local_tensor(residual), _unwrap_local_tensor(weight)
    assert xl is not None and rl is not None
    return _PTXFusedAddRMSNormFn.apply(xl, rl, wl, float(eps), float(weight_offset), bool(mul_in_fp32))


class _PTXFusedPackedSwiGLUMLPFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w_gu, w_down):
        orig = x.shape
        x2 = x.contiguous().view(-1, orig[-1])
        wgu = w_gu if w_gu.dtype == x2.dtype else w_gu.to(x2.dtype)
        wd = w_down if w_down.dtype == x2.dtype else w_down.to(x2.dtype)
        gu = torch.mm(x2, wgu.t())
        if _can_ptx(gu):
            h = get_core_ptx_ext().packed_swiglu_fwd_cuda(gu)
        else:
            inter = gu.shape[-1] // 2
            h = (torch.nn.functional.silu(gu[:, :inter].float()) * gu[:, inter:].float()).to(gu.dtype)
        out = torch.mm(h, wd.t())
        ctx.save_for_backward(x2, gu, wgu, wd)
        ctx.meta = (orig, w_gu.dtype, w_down.dtype)
        return out.view(orig)

    @staticmethod
    def backward(ctx, dy):
        x2, gu, wgu, wd = ctx.saved_tensors
        orig, dt_gu, dt_d = ctx.meta
        dy2 = dy.contiguous().to(x2.dtype).view(-1, orig[-1])
        dh = torch.mm(dy2, wd)
        need_h = bool(ctx.needs_input_grad[2])
        if _can_ptx(gu):
            dgu, h = get_core_ptx_ext().packed_swiglu_bwd_recompute_cuda(dh, gu, need_h)
        else:
            inter = gu.shape[-1] // 2
            gf, uf = (
                gu[:, :inter].float().detach().requires_grad_(True),
                gu[:, inter:].float().detach().requires_grad_(True),
            )
            hf = torch.nn.functional.silu(gf) * uf
            dgf, duf = torch.autograd.grad(hf, (gf, uf), dh.float())
            h, dgu = (
                (hf.detach().to(gu.dtype) if need_h else None),
                torch.cat((dgf.to(gu.dtype), duf.to(gu.dtype)), dim=-1),
            )
        dw_d = torch.mm(dy2.t(), h).to(dt_d) if (need_h and h is not None) else None
        del h, dh
        dx = torch.mm(dgu, wgu).view(orig) if ctx.needs_input_grad[0] else None
        dw_gu = torch.mm(dgu.t(), x2).to(dt_gu) if ctx.needs_input_grad[1] else None
        del dgu
        return dx, dw_gu, dw_d


def ptx_fused_packed_swiglu_mlp(x: torch.Tensor, w_gu: torch.Tensor, w_down: torch.Tensor) -> torch.Tensor:
    """Fused gate_up GEMM + packed PTX SwiGLU + down GEMM (recomputes H in backward)."""
    return _PTXFusedPackedSwiGLUMLPFn.apply(x, w_gu, w_down)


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
    def forward(ctx, qkv, qw, kw, cos, sin, hq: int, hkv: int, hd: int, eps: float, w_off: float, mul_fp32: bool):
        bsz, slen, _ = qkv.shape
        qkv_c = qkv.contiguous()
        c3, s3 = _norm_cs_3d(cos, sin, bsz, slen)
        qwc = qw.contiguous().to(qkv_c.dtype) if qw is not None else None
        kwc = kw.contiguous().to(qkv_c.dtype) if kw is not None else None
        use_ptx = _can_ptx(qkv_c) and hd == 128 and ((qwc is None) == (kwc is None))
        if use_ptx:
            c3, s3 = c3.to(qkv_c.dtype).contiguous(), s3.to(qkv_c.dtype).contiguous()
            qo, ko, vo, rq, rk = get_core_ptx_ext().qkv_qknorm_rope_bshd_fwd_cuda(
                qkv_c, qwc, kwc, c3, s3, hq, hkv, hd, eps, w_off, mul_fp32
            )
        else:
            qd, kvd = hq * hd, hkv * hd
            qr, kr = qkv_c[..., :qd].view(bsz, slen, hq, hd), qkv_c[..., qd : qd + kvd].view(bsz, slen, hkv, hd)
            vo = qkv_c[..., qd + kvd :].view(bsz, slen, hkv, hd).contiguous()
            qn, rq = (
                _eager_rms_fwd(qr.contiguous().view(-1, hd), qwc, eps, w_off, mul_fp32)
                if qwc is not None
                else (qr, torch.ones((bsz * slen * hq,), device=qkv_c.device, dtype=_wdt(qkv_c)))
            )
            kn, rk = (
                _eager_rms_fwd(kr.contiguous().view(-1, hd), kwc, eps, w_off, mul_fp32)
                if kwc is not None
                else (kr, torch.ones((bsz * slen * hkv,), device=qkv_c.device, dtype=_wdt(qkv_c)))
            )
            qo, ko = (
                _eager_rope_one(qn.view_as(qr), c3, s3, False).contiguous(),
                _eager_rope_one(kn.view_as(kr), c3, s3, False).contiguous(),
            )
            rq, rk = rq.view(bsz, slen, hq), rk.view(bsz, slen, hkv)
        ctx.save_for_backward(
            qkv_c,
            qwc if qwc is not None else torch.empty(0, device=qkv_c.device),
            kwc if kwc is not None else torch.empty(0, device=qkv_c.device),
            rq,
            rk,
            c3,
            s3,
        )
        ctx.meta = (
            qw is not None,
            kw is not None,
            qw.dtype if qw is not None else None,
            kw.dtype if kw is not None else None,
            hq,
            hkv,
            hd,
            w_off,
            use_ptx,
        )
        return qo, ko, vo

    @staticmethod
    def backward(ctx, dqo, dko, dvo):
        qkv_c, qws, kws, rq, rk, c3, s3 = ctx.saved_tensors
        hqw, hkw, qdt, kdt, hq, hkv, hd, w_off, use_ptx = ctx.meta
        qwc, kwc = (qws if hqw else None), (kws if hkw else None)
        ndwq, ndwk = bool(hqw and ctx.needs_input_grad[1]), bool(hkw and ctx.needs_input_grad[2])
        dqc, dkc, dvc = (
            dqo.contiguous().to(qkv_c.dtype),
            dko.contiguous().to(qkv_c.dtype),
            dvo.contiguous().to(qkv_c.dtype),
        )
        if use_ptx:
            dqkv, dwqo, dwko = get_core_ptx_ext().qkv_qknorm_rope_bshd_bwd_cuda(
                dqc, dkc, dvc, qkv_c, qwc, kwc, rq, rk, c3, s3, hq, hkv, hd, w_off, ndwq, ndwk
            )
            dwq = dwqo.to(qdt) if (ndwq and dwqo is not None and dwqo.numel() > 0) else None
            dwk = dwko.to(kdt) if (ndwk and dwko is not None and dwko.numel() > 0) else None
        else:
            bsz, slen, _ = qkv_c.shape
            qd, kvd = hq * hd, hkv * hd
            dqu, dku = _eager_rope_one(dqc, c3, s3, True).contiguous(), _eager_rope_one(dkc, c3, s3, True).contiguous()
            dq2, dwqr = (
                _eager_rms_bwd(
                    dqu.view(-1, hd), None, qkv_c[..., :qd].contiguous().view(-1, hd), qwc, rq.reshape(-1), w_off, ndwq
                )
                if qwc is not None
                else (dqu, None)
            )
            dk2, dwkr = (
                _eager_rms_bwd(
                    dku.view(-1, hd),
                    None,
                    qkv_c[..., qd : qd + kvd].contiguous().view(-1, hd),
                    kwc,
                    rk.reshape(-1),
                    w_off,
                    ndwk,
                )
                if kwc is not None
                else (dku, None)
            )
            dwq = dwqr.to(qdt) if (dwqr is not None and qdt is not None) else None
            dwk = dwkr.to(kdt) if (dwkr is not None and kdt is not None) else None
            dqkv = torch.cat((dq2.view(bsz, slen, qd), dk2.view(bsz, slen, kvd), dvc.view(bsz, slen, kvd)), dim=-1)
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


def launch_async_active_labels(
    *,
    labels: torch.Tensor | None,
    shift_labels: torch.Tensor | None,
    vocab_size: int,
    ignore_index: int = LABEL_IGNORE_INDEX,
    logits_to_keep: int | torch.Tensor = 0,
):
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
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory
        if total >= 70 * (1024**3):
            free_d, _ = torch.cuda.mem_get_info(device)
            avail = free_d + max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
            if avail >= 6 * (1024**3):
                return HIGH_HEADROOM_CHUNK_BUFFER_BYTES, MIN_DYNAMIC_CHUNK_ROWS
            if avail >= 4 * (1024**3):
                return MAX_CHUNK_BUFFER_BYTES, MIN_DYNAMIC_CHUNK_ROWS
            return L2_PINNED_CHUNK_BUFFER_BYTES, 32
        if total >= 40 * (1024**3):
            return MAX_CHUNK_BUFFER_BYTES, MIN_DYNAMIC_CHUNK_ROWS
    return LOW_VRAM_CHUNK_BUFFER_BYTES, MIN_DYNAMIC_CHUNK_ROWS


class _PTXChunkedSoftcapCEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden,
        weight,
        labels,
        softcap,
        unpadded_vocab,
        logit_scale,
        ignore_idx: int,
        reduction: str,
        chunk_rows: int,
        active_idx,
        n_active_hint: int,
    ):
        orig = hidden.shape
        hdim, full_v = orig[-1], weight.shape[0]
        h_flat, y_flat = hidden.reshape(-1, hdim), labels.reshape(-1).to(dtype=torch.long)
        n_total = h_flat.shape[0]
        v_eff = int(unpadded_vocab) if (unpadded_vocab is not None and 0 < int(unpadded_vocab) < full_v) else full_v
        w_eff = weight[:v_eff] if v_eff < full_v else weight
        gdt = h_flat.dtype if (h_flat.is_cuda and h_flat.dtype in _TENSOR_CORE_HALF_DTYPES) else torch.float32
        need_dh, need_dw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
        wg = need_dh or need_dw
        use_act = active_idx is not None and 0 <= n_active_hint < n_total
        if use_act and n_active_hint == 0:
            z = torch.zeros((), device=h_flat.device, dtype=torch.float32)
            gh = torch.zeros((n_total, hdim), device=h_flat.device, dtype=gdt) if need_dh else None
            gw = torch.zeros((v_eff, hdim), device=weight.device, dtype=weight.dtype) if need_dw else None
            ctx.mark_non_differentiable(z)
            ctx.save_for_backward(gh, gw, torch.ones((), device=h_flat.device, dtype=torch.float32))
            ctx.meta = (orig, hidden.dtype, weight.dtype, full_v, v_eff)
            return z, z
        h_work, y_work, n_work = (
            (h_flat.index_select(0, active_idx), y_flat.index_select(0, active_idx), int(n_active_hint))
            if (use_act and active_idx is not None)
            else (h_flat, y_flat, n_total)
        )
        budget, min_c = _resolve_chunk_budget(h_work.device)
        eff_c = max(
            1, min(int(chunk_rows), max(min_c, budget // max(1, v_eff * torch.empty((), dtype=gdt).element_size())))
        )
        w_c = (w_eff if w_eff.dtype == gdt else w_eff.to(gdt)).contiguous()
        has_sc, cap = (softcap is not None and float(softcap) > 0.0), (float(softcap) if softcap else 1.0)
        has_ls, lscale = (
            (logit_scale is not None and float(logit_scale) != 1.0),
            (float(logit_scale) if logit_scale else 1.0),
        )
        loss_w, corr_w = (
            torch.zeros((n_work,), device=h_work.device, dtype=torch.float32),
            torch.zeros((n_work,), device=h_work.device, dtype=torch.float32),
        )
        gh_w = torch.empty((n_work, hdim), device=h_work.device, dtype=gdt) if (wg and need_dh) else None
        dw_dt = gdt if (weight.dtype == gdt and gdt in _TENSOR_CORE_HALF_DTYPES) else torch.float32
        gw_acc = (
            (
                torch.empty((v_eff, hdim), device=weight.device, dtype=dw_dt)
                if n_work > 0
                else torch.zeros((v_eff, hdim), device=weight.device, dtype=dw_dt)
            )
            if (wg and need_dw)
            else None
        )
        ext = get_core_ptx_ext() if (h_work.is_cuda and gdt in _CUDA_PTX_DTYPES) else None
        if n_work > 0:
            lbuf = torch.empty((min(n_work, eff_c), v_eff), device=h_work.device, dtype=gdt)
            for st in range(0, n_work, eff_c):
                en = min(st + eff_c, n_work)
                hc = (h_work[st:en] if h_work.dtype == gdt else h_work[st:en].to(gdt)).contiguous()
                yc, lc = y_work[st:en].contiguous(), lbuf[: en - st]
                torch.mm(hc, w_c.t(), out=lc)
                if ext is not None:
                    ext.rowwise_softcap_ce_inplace_cuda(
                        lc, yc, loss_w[st:en], corr_w[st:en], ignore_idx, cap, has_sc, lscale, has_ls, wg
                    )
                else:
                    xf = lc.float() * (lscale if has_ls else 1.0)
                    tf = torch.tanh(xf / cap) if has_sc else None
                    zf = cap * tf if tf is not None else xf
                    val = (yc != ignore_idx) & (yc >= 0) & (yc < v_eff)
                    sy = torch.where(val, yc, 0)
                    lse = torch.logsumexp(zf, dim=-1)
                    loss_w[st:en] = torch.where(
                        val, lse - zf.gather(1, sy.unsqueeze(1)).squeeze(1), torch.zeros_like(lse)
                    )
                    corr_w[st:en] = torch.where(val, (zf.argmax(dim=-1) == sy).float(), torch.zeros_like(lse))
                    if wg:
                        pr = torch.exp(zf - lse.unsqueeze(1))
                        pr.scatter_add_(1, sy.unsqueeze(1), -val.float().unsqueeze(1))
                        dxf = (pr * (1.0 - tf * tf) if tf is not None else pr) * (lscale if has_ls else 1.0)
                        lc.copy_(torch.where(val.unsqueeze(1), dxf, torch.zeros_like(dxf)).to(lc.dtype))
                if wg:
                    if need_dh and gh_w is not None:
                        torch.mm(lc, w_c, out=gh_w[st:en])
                    if need_dw and gw_acc is not None:
                        a, b = (lc, hc) if lc.dtype == gw_acc.dtype else (lc.to(gw_acc.dtype), hc.to(gw_acc.dtype))
                        if st == 0:
                            torch.mm(a.t(), b, out=gw_acc)
                        else:
                            gw_acc.addmm_(a.t(), b)
            del lbuf
        if use_act and gh_w is not None and active_idx is not None:
            gh_f = torch.zeros((n_total, hdim), device=h_flat.device, dtype=gdt)
            gh_f.index_copy_(0, active_idx, gh_w)
            del gh_w
        else:
            gh_f = gh_w
        denom = (
            torch.tensor(float(max(1, n_work)), device=h_flat.device, dtype=torch.float32)
            if use_act
            else ((y_flat != ignore_idx) & (y_flat >= 0) & (y_flat < v_eff)).float().sum().clamp(min=1.0)
        )
        acc = corr_w.sum() / denom
        inv_d = (
            denom.reciprocal() if reduction == "mean" else torch.ones((), device=h_flat.device, dtype=torch.float32)
        )
        out_loss = loss_w.sum() * inv_d if reduction == "mean" else loss_w.sum()
        ctx.mark_non_differentiable(acc)
        ctx.save_for_backward(gh_f, gw_acc, inv_d)
        ctx.meta = (orig, hidden.dtype, weight.dtype, full_v, v_eff)
        return out_loss, acc

    @staticmethod
    def backward(ctx, grad_out, _grad_acc):
        gh_f, gw_acc, inv_d = ctx.saved_tensors
        orig, hdt, wdt, full_v, v_eff = ctx.meta
        sc = grad_out.to(inv_d.dtype) * inv_d
        gh = (gh_f.to(inv_d.dtype) * sc).to(hdt).view(orig) if gh_f is not None else None
        gw = None
        if gw_acc is not None:
            gwe = gw_acc.mul_(sc.to(gw_acc.dtype)) if gw_acc.dtype == wdt else (gw_acc * sc).to(wdt)
            if v_eff < full_v:
                gw = torch.zeros((full_v, gwe.shape[1]), device=gwe.device, dtype=wdt)
                gw[:v_eff] = gwe
            else:
                gw = gwe
        return gh, gw, None, None, None, None, None, None, None, None, None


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
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync chunked causal-LM PTX softcap CE loss with overlapped active-token skip."""
    if shift_labels is None:
        if labels is None:
            raise ValueError("Either labels or shift_labels must be provided.")
        hidden_states, shift_labels = hidden_states[..., :-1, :], labels[..., 1:]
    hl, wl, yl = (
        _unwrap_local_tensor(hidden_states),
        _unwrap_local_tensor(lm_head_weight),
        _unwrap_local_tensor(shift_labels),
    )
    assert hl is not None and wl is not None and yl is not None
    act_idx, n_act = None, -1
    if active_label_handle is not None:
        fin = finish_async_active_labels(active_label_handle)
        if fin is not None and fin[2] == int(yl.numel()):
            act_idx, n_act = fin[0], fin[1]
    loss, acc = _PTXChunkedSoftcapCEFn.apply(
        hl,
        wl,
        yl,
        softcap,
        unpadded_vocab_size,
        logit_scale,
        int(ignore_index),
        "sum" if num_items_in_batch is not None else "mean",
        int(chunk_rows),
        act_idx,
        int(n_act),
    )
    if num_items_in_batch is not None:
        rd = _unwrap_local_tensor(num_items_in_batch) if isinstance(num_items_in_batch, torch.Tensor) else None
        denom = (
            rd.to(device=loss.device, dtype=loss.dtype)
            if rd is not None
            else torch.tensor(float(num_items_in_batch), device=loss.device, dtype=loss.dtype)
        )
        loss = loss / denom.clamp(min=1.0)
    return (loss, acc) if return_accuracy else loss
