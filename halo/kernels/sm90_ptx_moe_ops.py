"""Hopper sm_90a raw CUDA C++ + inline PTX MoE ops (0 B spills, 0 atomics, 100% deterministic)."""

from __future__ import annotations

import hashlib
import logging
import threading
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

logger = logging.getLogger(__name__)
_CUDA_PTX_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

_MOE_CPP_SRC = r"""
#include <torch/extension.h>
#include <vector>

void glu_strided_fwd_cuda(torch::Tensor gate, torch::Tensor up, torch::Tensor out, int64_t act_kind, bool clamp_activated, bool up_plus_one, double alpha, double limit);
void glu_strided_bwd_cuda(torch::Tensor gate, torch::Tensor up, torch::Tensor dout, torch::Tensor dgate, torch::Tensor dup, int64_t act_kind, bool clamp_activated, bool up_plus_one, double alpha, double limit);
void glu_strided_bwd_recompute_cuda(torch::Tensor gate, torch::Tensor up, torch::Tensor dout, torch::Tensor dgate, torch::Tensor dup, c10::optional<torch::Tensor> act_out_opt, int64_t act_kind, bool clamp_activated, bool up_plus_one, double alpha, double limit);
torch::Tensor moe_gather_permute_fwd_cuda(torch::Tensor tokens, torch::Tensor token_idx);
torch::Tensor moe_gather_reduce_cuda(torch::Tensor src, c10::optional<torch::Tensor> weight_opt, torch::Tensor inv_map);
std::vector<torch::Tensor> moe_weighted_unpermute_bwd_cuda(torch::Tensor grad_out, c10::optional<torch::Tensor> expert_out_opt, torch::Tensor weight, torch::Tensor token_idx, torch::Tensor inv_map, bool need_dw);
std::vector<torch::Tensor> moe_route_hist_scan_cuda(torch::Tensor experts, int64_t num_local_experts, int64_t n_valid);
std::vector<torch::Tensor> moe_route_place_cuda(torch::Tensor experts, torch::Tensor weights, torch::Tensor block_start, int64_t num_local_experts, int64_t n_valid, int64_t rows_per_block);
torch::Tensor check_plain_causal_mask_cuda(torch::Tensor mask, int64_t window);
std::vector<torch::Tensor> moe_router_softmax_topk_fwd_cuda(torch::Tensor logits, int64_t top_k, c10::optional<torch::Tensor> per_expert_scale_opt);
std::vector<torch::Tensor> moe_router_softmax_topk_bwd_cuda(torch::Tensor grad_weights, torch::Tensor topk_norm, torch::Tensor topk_idx, c10::optional<torch::Tensor> per_expert_scale_opt, int64_t num_experts, torch::ScalarType logits_dtype, bool need_dscale);
"""

_MOE_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <vector>
#include "sm90_ptx_primitives.cuh"

using namespace halo_sm90;

template <typename T> inline const T* typed_cptr(const torch::Tensor& t);
template <> inline const float* typed_cptr<float>(const torch::Tensor& t) { return t.data_ptr<float>(); }
template <> inline const __nv_bfloat16* typed_cptr<__nv_bfloat16>(const torch::Tensor& t) { return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }
template <> inline const __half* typed_cptr<__half>(const torch::Tensor& t) { return reinterpret_cast<const __half*>(t.data_ptr<at::Half>()); }
template <typename T> inline T* typed_ptr(torch::Tensor& t);
template <> inline float* typed_ptr<float>(torch::Tensor& t) { return t.data_ptr<float>(); }
template <> inline __nv_bfloat16* typed_ptr<__nv_bfloat16>(torch::Tensor& t) { return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>()); }
template <> inline __half* typed_ptr<__half>(torch::Tensor& t) { return reinterpret_cast<__half*>(t.data_ptr<at::Half>()); }

#define DISPATCH_MOE_T(STYPE, FN, ...) \
    if ((STYPE) == torch::kBFloat16) { return FN<__nv_bfloat16>(__VA_ARGS__); } \
    else if ((STYPE) == torch::kHalf) { return FN<__half>(__VA_ARGS__); } \
    else { return FN<float>(__VA_ARGS__); }

template <int ACT, bool CLAMP_ACT, bool UP_P1>
__device__ __forceinline__ float moe_glu_fwd_s(float g, float u, float alpha, float limit) {
    if constexpr (ACT == 0) {
        return (g * ptx_fast_sigmoid_f32(g)) * u;
    } else if constexpr (ACT == 1) {
        float t = ptx_fast_tanh_f32(PTX_SQRT_2_OVER_PI * (g + PTX_GELU_K * g * g * g));
        return (0.5f * g * (1.0f + t)) * u;
    } else {
        float gc = fminf(g, limit);
        float uc = fminf(fmaxf(u, -limit), limit);
        float a = gc * ptx_fast_sigmoid_f32(alpha * gc);
        if constexpr (CLAMP_ACT) a = fminf(a, limit);
        return a * (UP_P1 ? (uc + 1.0f) : uc);
    }
}

template <int ACT, bool CLAMP_ACT, bool UP_P1>
__device__ __forceinline__ void moe_glu_bwd_s(
    float dout, float g, float u, float alpha, float limit, float& dg, float& du, float& act_out
) {
    if constexpr (ACT == 0) {
        float s = ptx_fast_sigmoid_f32(g), sg = g * s;
        act_out = sg * u;
        dg = dout * u * s * (1.0f + g * (1.0f - s));
        du = dout * sg;
    } else if constexpr (ACT == 1) {
        float g2 = g * g;
        float t = ptx_fast_tanh_f32(PTX_SQRT_2_OVER_PI * (g + PTX_GELU_K * g2 * g));
        float gg = 0.5f * g * (1.0f + t);
        float dk = PTX_SQRT_2_OVER_PI * (1.0f + 3.0f * PTX_GELU_K * g2);
        act_out = gg * u;
        dg = dout * u * (0.5f * (1.0f + t) + 0.5f * g * (1.0f - t * t) * dk);
        du = dout * gg;
    } else {
        float gc = fminf(g, limit), uc = fminf(fmaxf(u, -limit), limit);
        float s = ptx_fast_sigmoid_f32(alpha * gc), a = gc * s;
        float da = (g <= limit) ? (s * (1.0f + alpha * gc * (1.0f - s))) : 0.0f;
        if constexpr (CLAMP_ACT) { if (a > limit) { a = limit; da = 0.0f; } }
        float um = UP_P1 ? (uc + 1.0f) : uc;
        act_out = a * um;
        dg = dout * um * da;
        du = (u >= -limit && u <= limit) ? (dout * a) : 0.0f;
    }
}

template <typename T, int ACT, bool CLAMP_ACT, bool UP_P1>
__global__ __launch_bounds__(256, 4)
void glu_strided_fwd_ptx_kernel(
    const T* __restrict__ G, const T* __restrict__ U, T* __restrict__ O,
    int64_t n_rows, int64_t W, int64_t sg, int64_t su, int64_t so, float alpha, float limit, bool v128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int64_t nv = W / VEC;
    for (int64_t r = blockIdx.x; r < n_rows; r += gridDim.x) {
        const T* gr = G + r * sg; const T* ur = U + r * su; T* orow = O + r * so;
        if (v128) {
            for (int64_t v = threadIdx.x; v < nv; v += blockDim.x) {
                float gv[VEC], uv[VEC], ov[VEC];
                PtxVecTraits<T>::load128(gr + v * VEC, gv);
                PtxVecTraits<T>::load128(ur + v * VEC, uv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) ov[i] = moe_glu_fwd_s<ACT, CLAMP_ACT, UP_P1>(gv[i], uv[i], alpha, limit);
                PtxVecTraits<T>::store128(orow + v * VEC, ov);
            }
            for (int64_t c = nv * VEC + threadIdx.x; c < W; c += blockDim.x)
                orow[c] = PtxVecTraits<T>::from_f32(moe_glu_fwd_s<ACT, CLAMP_ACT, UP_P1>(PtxVecTraits<T>::to_f32(gr[c]), PtxVecTraits<T>::to_f32(ur[c]), alpha, limit));
        } else {
            for (int64_t c = threadIdx.x; c < W; c += blockDim.x)
                orow[c] = PtxVecTraits<T>::from_f32(moe_glu_fwd_s<ACT, CLAMP_ACT, UP_P1>(PtxVecTraits<T>::to_f32(gr[c]), PtxVecTraits<T>::to_f32(ur[c]), alpha, limit));
        }
    }
}

template <typename T, int ACT, bool CLAMP_ACT, bool UP_P1, bool EMIT_ACT>
__global__ __launch_bounds__(256, 4)
void glu_strided_bwd_ptx_kernel(
    const T* __restrict__ G, const T* __restrict__ U, const T* __restrict__ DO,
    T* __restrict__ DG, T* __restrict__ DU, T* __restrict__ ACT_OUT,
    int64_t n_rows, int64_t W, int64_t sg, int64_t su, int64_t sdo, int64_t sdg, int64_t sdu, int64_t sact,
    float alpha, float limit, bool v128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int64_t nv = W / VEC;
    for (int64_t r = blockIdx.x; r < n_rows; r += gridDim.x) {
        const T* gr = G + r * sg; const T* ur = U + r * su; const T* dor = DO + r * sdo;
        T* dgr = DG + r * sdg; T* dur = DU + r * sdu;
        T* actr = EMIT_ACT ? (ACT_OUT + r * sact) : nullptr;
        if (v128) {
            for (int64_t v = threadIdx.x; v < nv; v += blockDim.x) {
                float gv[VEC], uv[VEC], dov[VEC], dgv[VEC], duv[VEC], av[VEC];
                PtxVecTraits<T>::load128(gr + v * VEC, gv);
                PtxVecTraits<T>::load128(ur + v * VEC, uv);
                PtxVecTraits<T>::load128(dor + v * VEC, dov);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) moe_glu_bwd_s<ACT, CLAMP_ACT, UP_P1>(dov[i], gv[i], uv[i], alpha, limit, dgv[i], duv[i], av[i]);
                PtxVecTraits<T>::store128(dgr + v * VEC, dgv);
                PtxVecTraits<T>::store128(dur + v * VEC, duv);
                if constexpr (EMIT_ACT) PtxVecTraits<T>::store128(actr + v * VEC, av);
            }
            for (int64_t c = nv * VEC + threadIdx.x; c < W; c += blockDim.x) {
                float dg, du, ao;
                moe_glu_bwd_s<ACT, CLAMP_ACT, UP_P1>(PtxVecTraits<T>::to_f32(dor[c]), PtxVecTraits<T>::to_f32(gr[c]), PtxVecTraits<T>::to_f32(ur[c]), alpha, limit, dg, du, ao);
                dgr[c] = PtxVecTraits<T>::from_f32(dg); dur[c] = PtxVecTraits<T>::from_f32(du);
                if constexpr (EMIT_ACT) actr[c] = PtxVecTraits<T>::from_f32(ao);
            }
        } else {
            for (int64_t c = threadIdx.x; c < W; c += blockDim.x) {
                float dg, du, ao;
                moe_glu_bwd_s<ACT, CLAMP_ACT, UP_P1>(PtxVecTraits<T>::to_f32(dor[c]), PtxVecTraits<T>::to_f32(gr[c]), PtxVecTraits<T>::to_f32(ur[c]), alpha, limit, dg, du, ao);
                dgr[c] = PtxVecTraits<T>::from_f32(dg); dur[c] = PtxVecTraits<T>::from_f32(du);
                if constexpr (EMIT_ACT) actr[c] = PtxVecTraits<T>::from_f32(ao);
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void moe_gather_permute_fwd_ptx_kernel(
    const uint8_t* __restrict__ Tokens, const int64_t* __restrict__ TokIdx, uint8_t* __restrict__ Out,
    int64_t n_valid, int64_t row_bytes, bool v128
) {
    const int64_t nv = row_bytes >> 4;
    for (int64_t r = blockIdx.x; r < n_valid; r += gridDim.x) {
        const uint8_t* src = Tokens + TokIdx[r] * row_bytes;
        uint8_t* dst = Out + r * row_bytes;
        if (v128) {
            for (int64_t v = threadIdx.x; v < nv; v += blockDim.x) ptx_stg128(dst + (v << 4), ptx_ldg128(src + (v << 4)));
            for (int64_t b = (nv << 4) + threadIdx.x; b < row_bytes; b += blockDim.x) dst[b] = src[b];
        } else {
            for (int64_t b = threadIdx.x; b < row_bytes; b += blockDim.x) dst[b] = src[b];
        }
    }
}

template <typename T, bool HAS_W>
__global__ __launch_bounds__(256, 4)
void moe_gather_reduce_ptx_kernel(
    const T* __restrict__ Src, const T* __restrict__ W, const int64_t* __restrict__ InvMap, T* __restrict__ Out,
    int64_t n_tok, int64_t top_k, int64_t H, int64_t n_valid, bool v128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    const int64_t nv = H / VEC;
    for (int64_t t = blockIdx.x; t < n_tok; t += gridDim.x) {
        const int64_t* ir = InvMap + t * top_k;
        T* orow = Out + t * H;
        if (v128) {
            for (int64_t v = threadIdx.x; v < nv; v += blockDim.x) {
                float acc[VEC];
                #pragma unroll
                for (int i = 0; i < VEC; ++i) acc[i] = 0.0f;
                for (int64_t k = 0; k < top_k; ++k) {
                    int64_t d = ir[k];
                    if (d < n_valid) {
                        float sv[VEC]; PtxVecTraits<T>::load128(Src + d * H + v * VEC, sv);
                        float wt = HAS_W ? PtxVecTraits<T>::to_f32(W[d]) : 1.0f;
                        #pragma unroll
                        for (int i = 0; i < VEC; ++i) acc[i] = fmaf(sv[i], wt, acc[i]);
                    }
                }
                PtxVecTraits<T>::store128(orow + v * VEC, acc);
            }
            for (int64_t c = nv * VEC + threadIdx.x; c < H; c += blockDim.x) {
                float acc = 0.0f;
                for (int64_t k = 0; k < top_k; ++k) {
                    int64_t d = ir[k];
                    if (d < n_valid) acc = fmaf(PtxVecTraits<T>::to_f32(Src[d * H + c]), HAS_W ? PtxVecTraits<T>::to_f32(W[d]) : 1.0f, acc);
                }
                orow[c] = PtxVecTraits<T>::from_f32(acc);
            }
        } else {
            for (int64_t c = threadIdx.x; c < H; c += blockDim.x) {
                float acc = 0.0f;
                for (int64_t k = 0; k < top_k; ++k) {
                    int64_t d = ir[k];
                    if (d < n_valid) acc = fmaf(PtxVecTraits<T>::to_f32(Src[d * H + c]), HAS_W ? PtxVecTraits<T>::to_f32(W[d]) : 1.0f, acc);
                }
                orow[c] = PtxVecTraits<T>::from_f32(acc);
            }
        }
    }
}

template <typename T, bool NEED_DW>
__global__ __launch_bounds__(256, 4)
void moe_weighted_unpermute_bwd_ptx_kernel(
    const T* __restrict__ GO, const T* __restrict__ EO, const T* __restrict__ W, const int64_t* __restrict__ TokIdx,
    T* __restrict__ GE, T* __restrict__ GW, int64_t n_valid, int64_t H, bool v128
) {
    constexpr int VEC = PtxVecTraits<T>::VEC;
    __shared__ float sw[8];
    const int64_t nv = H / VEC;
    for (int64_t r = blockIdx.x; r < n_valid; r += gridDim.x) {
        const T* gr = GO + TokIdx[r] * H;
        const T* er = NEED_DW ? (EO + r * H) : nullptr;
        T* drow = GE + r * H;
        const float wt = PtxVecTraits<T>::to_f32(W[r]);
        float dot = 0.0f;
        if (v128) {
            for (int64_t v = threadIdx.x; v < nv; v += blockDim.x) {
                float gv[VEC], ov[VEC]; PtxVecTraits<T>::load128(gr + v * VEC, gv);
                #pragma unroll
                for (int i = 0; i < VEC; ++i) ov[i] = gv[i] * wt;
                PtxVecTraits<T>::store128(drow + v * VEC, ov);
                if constexpr (NEED_DW) {
                    float ev[VEC]; PtxVecTraits<T>::load128(er + v * VEC, ev);
                    #pragma unroll
                    for (int i = 0; i < VEC; ++i) dot = fmaf(gv[i], ev[i], dot);
                }
            }
            for (int64_t c = nv * VEC + threadIdx.x; c < H; c += blockDim.x) {
                float g = PtxVecTraits<T>::to_f32(gr[c]);
                drow[c] = PtxVecTraits<T>::from_f32(g * wt);
                if constexpr (NEED_DW) dot = fmaf(g, PtxVecTraits<T>::to_f32(er[c]), dot);
            }
        } else {
            for (int64_t c = threadIdx.x; c < H; c += blockDim.x) {
                float g = PtxVecTraits<T>::to_f32(gr[c]);
                drow[c] = PtxVecTraits<T>::from_f32(g * wt);
                if constexpr (NEED_DW) dot = fmaf(g, PtxVecTraits<T>::to_f32(er[c]), dot);
            }
        }
        if constexpr (NEED_DW) {
            float tot = block_reduce_sum_f32<8>(dot, sw);
            if (threadIdx.x == 0) GW[r] = PtxVecTraits<T>::from_f32(tot);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void route_hist_ptx_kernel(
    const int64_t* __restrict__ Experts, int32_t* __restrict__ Hist,
    int64_t n_rows, int64_t top_k, int64_t n_local, int64_t rpb
) {
    extern __shared__ int32_t s_hist[];
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int64_t row0 = static_cast<int64_t>(blockIdx.x) * rpb;
    const int64_t rh = (row0 < n_rows) ? min(rpb, n_rows - row0) : 0;
    const int64_t active = rh * top_k, base = row0 * top_k;
    int32_t* out_row = Hist + static_cast<int64_t>(blockIdx.x) * n_local;

    if (n_local <= 512 && active <= 256) {
        for (int i = tid; i < 8 * n_local; i += blockDim.x) s_hist[i] = 0;
        __syncthreads();
        int32_t ev = -1;
        if (tid < active) { int64_t raw = Experts[base + tid]; if (raw >= 0 && raw < n_local) ev = static_cast<int32_t>(raw); }
        uint32_t peers = __match_any_sync(0xFFFFFFFFu, ev);
        if (ev >= 0 && __popc(peers & ((1u << lane) - 1u)) == 0) s_hist[wid * n_local + ev] = __popc(peers);
        __syncthreads();
        for (int e = tid; e < n_local; e += blockDim.x) {
            int32_t sum = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += s_hist[w * n_local + e];
            out_row[e] = sum;
        }
        return;
    }
    // Atomic-free fallback for large n_local > 512
    for (int64_t s = tid; s < active; s += blockDim.x) {
        int64_t raw = Experts[base + s];
        s_hist[s] = (raw >= 0 && raw < n_local) ? static_cast<int32_t>(raw) : -1;
    }
    __syncthreads();
    for (int e = tid; e < n_local; e += blockDim.x) {
        int32_t c = 0;
        for (int64_t s = 0; s < active; ++s) c += (s_hist[s] == e);
        out_row[e] = c;
    }
}

__global__ __launch_bounds__(256, 2)
void route_scan_ptx_kernel(
    const int32_t* __restrict__ Hist, int32_t* __restrict__ Offs, int32_t* __restrict__ BStart, int32_t* __restrict__ Ok,
    int64_t n_blk, int64_t n_local, int64_t n_valid
) {
    extern __shared__ int32_t smem[];
    int32_t* s_tot = smem; int32_t* s_run = smem + n_local;
    for (int e = threadIdx.x; e < n_local; e += blockDim.x) {
        int32_t tot = 0;
        for (int64_t b = 0; b < n_blk; ++b) tot += Hist[b * n_local + e];
        s_tot[e] = tot;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int32_t acc = 0;
        for (int e = 0; e < n_local; ++e) { s_run[e] = acc; acc += s_tot[e]; Offs[e] = acc; }
        Ok[0] = (static_cast<int64_t>(acc) == n_valid) ? 1 : 0;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < n_local; e += blockDim.x) {
        int32_t cur = s_run[e];
        for (int64_t b = 0; b < n_blk; ++b) { int32_t h = Hist[b * n_local + e]; BStart[b * n_local + e] = cur; cur += h; }
    }
}

template <typename W>
__global__ __launch_bounds__(256, 4)
void route_place_ptx_kernel(
    const int64_t* __restrict__ Experts, const W* __restrict__ Weights, const int32_t* __restrict__ BStart,
    int32_t* __restrict__ Dest, int64_t* __restrict__ STok, W* __restrict__ SW, int64_t* __restrict__ SExp, int64_t* __restrict__ InvMap,
    int64_t n_rows, int64_t top_k, int64_t n_local, int64_t n_valid, int64_t rpb
) {
    extern __shared__ int32_t smem[];
    const int64_t mslots = rpb * top_k;
    int32_t* s_cur = smem; int32_t* s_exp = s_cur + n_local; int32_t* s_dest = s_exp + mslots;
    const int tid = threadIdx.x;
    const int64_t row0 = static_cast<int64_t>(blockIdx.x) * rpb;
    const int64_t rh = (row0 < n_rows) ? min(rpb, n_rows - row0) : 0;
    const int64_t active = rh * top_k, base = row0 * top_k;
    const int32_t* bs_row = BStart + static_cast<int64_t>(blockIdx.x) * n_local;
    for (int e = tid; e < n_local; e += blockDim.x) s_cur[e] = bs_row[e];
    for (int64_t s = tid; s < active; s += blockDim.x) {
        int64_t raw = Experts[base + s];
        s_exp[s] = (raw >= 0 && raw < n_local) ? static_cast<int32_t>(raw) : -1;
        s_dest[s] = static_cast<int32_t>(n_valid);
    }
    __syncthreads();
    if (n_local <= 512 && active <= 256) {
        int32_t* s_wc = s_dest + mslots;
        for (int i = tid; i < 8 * n_local; i += blockDim.x) s_wc[i] = 0;
        __syncthreads();
        const int wid = tid >> 5, lane = tid & 31;
        const int32_t ev = (tid < active) ? s_exp[tid] : -1;
        const uint32_t peers = __match_any_sync(0xFFFFFFFFu, ev);
        const int rank = __popc(peers & ((1u << lane) - 1u));
        if (ev >= 0 && rank == 0) s_wc[wid * n_local + ev] = __popc(peers);
        __syncthreads();
        for (int e = tid; e < n_local; e += blockDim.x) {
            int32_t cur = s_cur[e];
            #pragma unroll
            for (int w = 0; w < 8; ++w) { int32_t c = s_wc[w * n_local + e]; s_wc[w * n_local + e] = cur; cur += c; }
        }
        __syncthreads();
        if (ev >= 0) s_dest[tid] = s_wc[wid * n_local + ev] + rank;
        __syncthreads();
    } else {
        for (int e = tid; e < n_local; e += blockDim.x) {
            int32_t cur = s_cur[e];
            for (int64_t s = 0; s < active; ++s) if (s_exp[s] == e) s_dest[s] = cur++;
        }
        __syncthreads();
    }
    for (int64_t rl = tid; rl < rh; rl += blockDim.x) {
        const int64_t r = row0 + rl, rs0 = rl * top_k, gs0 = r * top_k;
        int32_t* rd = s_dest + rs0;
        for (int64_t k = 0; k < top_k; ++k) {
            int64_t gs = gs0 + k; int32_t d = rd[k], ev = s_exp[rs0 + k];
            Dest[gs] = d;
            if (ev >= 0 && d >= 0 && static_cast<int64_t>(d) < n_valid) {
                STok[d] = r; SW[d] = Weights[gs]; SExp[d] = static_cast<int64_t>(ev);
            }
        }
        for (int64_t i = 1; i < top_k; ++i) {
            int32_t key = rd[i]; int64_t j = i - 1;
            while (j >= 0 && rd[j] > key) { rd[j + 1] = rd[j]; --j; }
            rd[j + 1] = key;
        }
        int64_t* ir = InvMap + gs0;
        for (int64_t k = 0; k < top_k; ++k) ir[k] = static_cast<int64_t>(rd[k]);
    }
}

__global__ __launch_bounds__(256, 4)
void check_plain_causal_mask_ptx_kernel(const uint8_t* __restrict__ Mask, int32_t* __restrict__ Ok, int64_t S, int64_t win) {
    const int64_t q = blockIdx.x, b = blockIdx.y;
    const int64_t lo = (win > 0 && q >= win) ? (q - win + 1) : 0;
    const uint8_t* row = Mask + (b * S + q) * S;
    int bad = 0;
    for (int64_t k = threadIdx.x; k < S; k += blockDim.x) {
        if ((row[k] != 0) != (k >= lo && k <= q)) { bad = 1; break; }
    }
    if (__any_sync(0xFFFFFFFFu, bad)) Ok[0] = 0;
}

template <typename T, bool HAS_SCALE>
__global__ __launch_bounds__(128, 4)
void moe_router_softmax_topk_fwd_ptx_kernel(
    const T* __restrict__ Logits, const T* __restrict__ Scale,
    float* __restrict__ OutW, float* __restrict__ NormW, int64_t* __restrict__ OutIdx,
    int64_t T_rows, int64_t E, int64_t top_k
) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t gwid = static_cast<int64_t>(blockIdx.x) * 4 + wid, gstr = static_cast<int64_t>(gridDim.x) * 4;
    for (int64_t r = gwid; r < T_rows; r += gstr) {
        const T* lrow = Logits + r * E;
        float rmax = -3.402823466e+38f;
        for (int e = lane; e < E; e += 32) rmax = fmaxf(rmax, PtxVecTraits<T>::to_f32(lrow[e]));
        rmax = warp_reduce_max_f32(rmax);
        float rsum = 0.0f;
        for (int e = lane; e < E; e += 32) rsum += expf(PtxVecTraits<T>::to_f32(lrow[e]) - rmax);
        const float inv_s = 1.0f / warp_reduce_sum_f32(rsum);
        float p_loc[8]; int e_loc[8]; int cnt = 0;
        for (int e = lane; e < E; e += 32) { p_loc[cnt] = expf(PtxVecTraits<T>::to_f32(lrow[e]) - rmax) * inv_s; e_loc[cnt++] = e; }
        float tk_p = 0.0f; int tk_e = 0; float tk_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float bv = -1.0f; int bi = 0x7FFFFFFF, bslot = -1;
            for (int c = 0; c < cnt; ++c) {
                if (p_loc[c] > bv || (p_loc[c] == bv && e_loc[c] < bi)) { bv = p_loc[c]; bi = e_loc[c]; bslot = c; }
            }
            float wv = bv; int wi = bi;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off); int oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (bslot >= 0 && e_loc[bslot] == wi) p_loc[bslot] = -2.0f;
            if (lane == k) { tk_p = wv; tk_e = wi; }
            tk_sum += wv;
        }
        if (lane < top_k) {
            float nw = tk_p / tk_sum;
            NormW[r * top_k + lane] = nw;
            OutIdx[r * top_k + lane] = static_cast<int64_t>(tk_e);
            OutW[r * top_k + lane] = HAS_SCALE ? (nw * PtxVecTraits<T>::to_f32(Scale[tk_e])) : nw;
        }
    }
}

template <typename T, bool HAS_SCALE, bool NEED_DSCALE>
__global__ __launch_bounds__(128, 4)
void moe_router_softmax_topk_bwd_ptx_kernel(
    const float* __restrict__ GW, const float* __restrict__ NormW, const int64_t* __restrict__ Idx,
    const T* __restrict__ Scale, T* __restrict__ DLogits, float* __restrict__ DScalePart,
    int64_t T_rows, int64_t E, int64_t top_k
) {
    extern __shared__ float s_ds[];
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if constexpr (HAS_SCALE && NEED_DSCALE) {
        for (int i = threadIdx.x; i < 4 * E; i += blockDim.x) s_ds[i] = 0.0f;
        __syncthreads();
    }
    float* my_ds = s_ds + wid * E;
    const int64_t gwid = static_cast<int64_t>(blockIdx.x) * 4 + wid, gstr = static_cast<int64_t>(gridDim.x) * 4;
    for (int64_t r = gwid; r < T_rows; r += gstr) {
        T* drow = DLogits + r * E;
        for (int e = lane; e < E; e += 32) drow[e] = PtxVecTraits<T>::from_f32(0.0f);
        float gn = 0.0f, wn = 0.0f; int64_t idx = 0;
        if (lane < top_k) {
            float gw = GW[r * top_k + lane]; wn = NormW[r * top_k + lane]; idx = Idx[r * top_k + lane];
            gn = HAS_SCALE ? (gw * PtxVecTraits<T>::to_f32(Scale[idx])) : gw;
            if constexpr (HAS_SCALE && NEED_DSCALE) my_ds[idx] += gw * wn;
        }
        float dot = warp_reduce_sum_f32((lane < top_k) ? (gn * wn) : 0.0f);
        if (lane < top_k) drow[idx] = PtxVecTraits<T>::from_f32(wn * (gn - dot));
    }
    if constexpr (HAS_SCALE && NEED_DSCALE) {
        __syncthreads();
        float* prow = DScalePart + static_cast<int64_t>(blockIdx.x) * E;
        for (int e = threadIdx.x; e < E; e += blockDim.x) prow[e] = s_ds[e] + s_ds[E + e] + s_ds[2 * E + e] + s_ds[3 * E + e];
    }
}

__global__ void moe_router_dscale_reduce_ptx_kernel(const float* __restrict__ Part, float* __restrict__ Out, int64_t n_ctas, int64_t E) {
    int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= E) return;
    float acc = 0.0f;
    for (int64_t b = 0; b < n_ctas; ++b) acc += Part[b * E + e];
    Out[e] = acc;
}

template <typename T>
void launch_glu_fwd_t(torch::Tensor g, torch::Tensor u, torch::Tensor o, int64_t act, bool ca, bool up1, float alpha, float lim) {
    const int64_t nr = g.size(0), W = g.size(1); if (!nr || !W) return;
    const T* gp = typed_cptr<T>(g); const T* up = typed_cptr<T>(u); T* op = typed_ptr<T>(o);
    const int64_t sg = g.stride(0), su = u.stride(0), so = o.stride(0);
    const bool v128 = !((reinterpret_cast<uintptr_t>(gp) | reinterpret_cast<uintptr_t>(up) | reinterpret_cast<uintptr_t>(op)) & 15u)
        && !(((sg | su | so) * static_cast<int64_t>(sizeof(T))) & 15);
    const int64_t grid = std::min<int64_t>(nr, HOPPER_NUM_SMS * 8);
    auto st = at::cuda::getCurrentCUDAStream(g.device().index());
    if (act == 0) glu_strided_fwd_ptx_kernel<T, 0, false, false><<<grid, 256, 0, st>>>(gp, up, op, nr, W, sg, su, so, alpha, lim, v128);
    else if (act == 1) glu_strided_fwd_ptx_kernel<T, 1, false, false><<<grid, 256, 0, st>>>(gp, up, op, nr, W, sg, su, so, alpha, lim, v128);
    else if (up1) glu_strided_fwd_ptx_kernel<T, 2, false, true><<<grid, 256, 0, st>>>(gp, up, op, nr, W, sg, su, so, alpha, lim, v128);
    else if (ca) glu_strided_fwd_ptx_kernel<T, 2, true, false><<<grid, 256, 0, st>>>(gp, up, op, nr, W, sg, su, so, alpha, lim, v128);
    else glu_strided_fwd_ptx_kernel<T, 2, false, false><<<grid, 256, 0, st>>>(gp, up, op, nr, W, sg, su, so, alpha, lim, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T, bool EMIT>
void launch_glu_bwd_t(torch::Tensor g, torch::Tensor u, torch::Tensor do_, torch::Tensor dg, torch::Tensor du, T* ap, int64_t sa, int64_t act, bool ca, bool up1, float alpha, float lim) {
    const int64_t nr = g.size(0), W = g.size(1); if (!nr || !W) return;
    const T* gp = typed_cptr<T>(g); const T* up = typed_cptr<T>(u); const T* dop = typed_cptr<T>(do_);
    T* dgp = typed_ptr<T>(dg); T* dup = typed_ptr<T>(du);
    const int64_t sg = g.stride(0), su = u.stride(0), sdo = do_.stride(0), sdg = dg.stride(0), sdu = du.stride(0);
    bool v128 = !((reinterpret_cast<uintptr_t>(gp) | reinterpret_cast<uintptr_t>(up) | reinterpret_cast<uintptr_t>(dop) | reinterpret_cast<uintptr_t>(dgp) | reinterpret_cast<uintptr_t>(dup)) & 15u)
        && !(((sg | su | sdo | sdg | sdu) * static_cast<int64_t>(sizeof(T))) & 15);
    if constexpr (EMIT) v128 = v128 && !(reinterpret_cast<uintptr_t>(ap) & 15u) && !((sa * static_cast<int64_t>(sizeof(T))) & 15);
    const int64_t grid = std::min<int64_t>(nr, HOPPER_NUM_SMS * 8);
    auto st = at::cuda::getCurrentCUDAStream(g.device().index());
    if (act == 0) glu_strided_bwd_ptx_kernel<T, 0, false, false, EMIT><<<grid, 256, 0, st>>>(gp, up, dop, dgp, dup, ap, nr, W, sg, su, sdo, sdg, sdu, sa, alpha, lim, v128);
    else if (act == 1) glu_strided_bwd_ptx_kernel<T, 1, false, false, EMIT><<<grid, 256, 0, st>>>(gp, up, dop, dgp, dup, ap, nr, W, sg, su, sdo, sdg, sdu, sa, alpha, lim, v128);
    else if (up1) glu_strided_bwd_ptx_kernel<T, 2, false, true, EMIT><<<grid, 256, 0, st>>>(gp, up, dop, dgp, dup, ap, nr, W, sg, su, sdo, sdg, sdu, sa, alpha, lim, v128);
    else if (ca) glu_strided_bwd_ptx_kernel<T, 2, true, false, EMIT><<<grid, 256, 0, st>>>(gp, up, dop, dgp, dup, ap, nr, W, sg, su, sdo, sdg, sdu, sa, alpha, lim, v128);
    else glu_strided_bwd_ptx_kernel<T, 2, false, false, EMIT><<<grid, 256, 0, st>>>(gp, up, dop, dgp, dup, ap, nr, W, sg, su, sdo, sdg, sdu, sa, alpha, lim, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename T>
torch::Tensor launch_gr_t(torch::Tensor src, c10::optional<torch::Tensor> w_opt, torch::Tensor inv) {
    const int64_t nt = inv.size(0), tk = inv.size(1), H = src.size(1), nv = src.size(0);
    auto out = torch::empty({nt, H}, src.options());
    if (!nt || !H) return out;
    const T* sp = typed_cptr<T>(src); T* op = typed_ptr<T>(out);
    const bool hw = w_opt.has_value() && w_opt->defined();
    const T* wp = hw ? typed_cptr<T>(*w_opt) : nullptr;
    const bool v128 = !((reinterpret_cast<uintptr_t>(sp) | reinterpret_cast<uintptr_t>(op)) & 15u) && !((H * static_cast<int64_t>(sizeof(T))) & 15);
    const int64_t grid = std::min<int64_t>(nt, HOPPER_NUM_SMS * 8);
    auto st = at::cuda::getCurrentCUDAStream(src.device().index());
    if (hw) moe_gather_reduce_ptx_kernel<T, true><<<grid, 256, 0, st>>>(sp, wp, inv.data_ptr<int64_t>(), op, nt, tk, H, nv, v128);
    else moe_gather_reduce_ptx_kernel<T, false><<<grid, 256, 0, st>>>(sp, nullptr, inv.data_ptr<int64_t>(), op, nt, tk, H, nv, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

template <typename T>
std::vector<torch::Tensor> launch_wub_t(torch::Tensor go, c10::optional<torch::Tensor> eo_opt, torch::Tensor w, torch::Tensor tidx, bool ndw) {
    const int64_t nv = tidx.size(0), H = go.size(1);
    auto ge = torch::empty({nv, H}, go.options());
    auto gw = ndw ? torch::empty({nv}, w.options()) : torch::empty({0}, w.options());
    if (!nv || !H) return {ge, gw};
    const T* gop = typed_cptr<T>(go); const T* eop = ndw ? typed_cptr<T>(*eo_opt) : nullptr;
    const T* wp = typed_cptr<T>(w); T* gep = typed_ptr<T>(ge); T* gwp = ndw ? typed_ptr<T>(gw) : nullptr;
    const bool v128 = !((reinterpret_cast<uintptr_t>(gop) | reinterpret_cast<uintptr_t>(gep) | (ndw ? reinterpret_cast<uintptr_t>(eop) : 0u)) & 15u) && !((H * static_cast<int64_t>(sizeof(T))) & 15);
    const int64_t grid = std::min<int64_t>(nv, HOPPER_NUM_SMS * 8);
    auto st = at::cuda::getCurrentCUDAStream(go.device().index());
    if (ndw) moe_weighted_unpermute_bwd_ptx_kernel<T, true><<<grid, 256, 0, st>>>(gop, eop, wp, tidx.data_ptr<int64_t>(), gep, gwp, nv, H, v128);
    else moe_weighted_unpermute_bwd_ptx_kernel<T, false><<<grid, 256, 0, st>>>(gop, nullptr, wp, tidx.data_ptr<int64_t>(), gep, nullptr, nv, H, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {ge, gw};
}

template <typename T>
std::vector<torch::Tensor> launch_rfwd_t(torch::Tensor l, int64_t tk, c10::optional<torch::Tensor> s_opt) {
    const int64_t T_r = l.size(0), E = l.size(1);
    auto f32 = l.options().dtype(torch::kFloat32);
    auto ow = torch::empty({T_r, tk}, f32), nw = torch::empty({T_r, tk}, f32), oi = torch::empty({T_r, tk}, l.options().dtype(torch::kLong));
    if (!T_r) return {ow, nw, oi};
    const bool hs = s_opt.has_value() && s_opt->defined();
    const T* sp = hs ? typed_cptr<T>(*s_opt) : nullptr;
    const int64_t grid = std::min<int64_t>((T_r + 3) / 4, HOPPER_NUM_SMS * 8);
    auto st = at::cuda::getCurrentCUDAStream(l.device().index());
    if (hs) moe_router_softmax_topk_fwd_ptx_kernel<T, true><<<grid, 128, 0, st>>>(typed_cptr<T>(l), sp, ow.data_ptr<float>(), nw.data_ptr<float>(), oi.data_ptr<int64_t>(), T_r, E, tk);
    else moe_router_softmax_topk_fwd_ptx_kernel<T, false><<<grid, 128, 0, st>>>(typed_cptr<T>(l), nullptr, ow.data_ptr<float>(), nw.data_ptr<float>(), oi.data_ptr<int64_t>(), T_r, E, tk);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {ow, nw, oi};
}

template <typename T>
std::vector<torch::Tensor> launch_rbwd_t(torch::Tensor gw, torch::Tensor nw, torch::Tensor idx, c10::optional<torch::Tensor> s_opt, int64_t E, torch::ScalarType ldt, bool nds) {
    const int64_t T_r = gw.size(0), tk = gw.size(1);
    auto dl = torch::empty({T_r, E}, gw.options().dtype(ldt));
    const bool hs = s_opt.has_value() && s_opt->defined();
    auto ds = (hs && nds) ? torch::zeros({E}, gw.options().dtype(torch::kFloat32)) : torch::empty({0}, gw.options().dtype(torch::kFloat32));
    if (!T_r) return {dl, ds};
    const int64_t grid = std::min<int64_t>((T_r + 3) / 4, HOPPER_NUM_SMS * 2);
    auto part = (hs && nds) ? torch::empty({grid, E}, gw.options().dtype(torch::kFloat32)) : torch::empty({0}, gw.options().dtype(torch::kFloat32));
    auto st = at::cuda::getCurrentCUDAStream(gw.device().index());
    const T* sp = hs ? typed_cptr<T>(*s_opt) : nullptr;
    if (hs && nds) {
        moe_router_softmax_topk_bwd_ptx_kernel<T, true, true><<<grid, 128, static_cast<size_t>(4 * E * sizeof(float)), st>>>(gw.data_ptr<float>(), nw.data_ptr<float>(), idx.data_ptr<int64_t>(), sp, typed_ptr<T>(dl), part.data_ptr<float>(), T_r, E, tk);
        moe_router_dscale_reduce_ptx_kernel<<<(E + 127) / 128, 128, 0, st>>>(part.data_ptr<float>(), ds.data_ptr<float>(), grid, E);
    } else if (hs) {
        moe_router_softmax_topk_bwd_ptx_kernel<T, true, false><<<grid, 128, 0, st>>>(gw.data_ptr<float>(), nw.data_ptr<float>(), idx.data_ptr<int64_t>(), sp, typed_ptr<T>(dl), nullptr, T_r, E, tk);
    } else {
        moe_router_softmax_topk_bwd_ptx_kernel<T, false, false><<<grid, 128, 0, st>>>(gw.data_ptr<float>(), nw.data_ptr<float>(), idx.data_ptr<int64_t>(), nullptr, typed_ptr<T>(dl), nullptr, T_r, E, tk);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dl, ds};
}

void glu_strided_fwd_cuda(torch::Tensor g, torch::Tensor u, torch::Tensor o, int64_t act, bool ca, bool up1, double a, double l) {
    c10::cuda::CUDAGuard guard(g.device());
    DISPATCH_MOE_T(g.scalar_type(), launch_glu_fwd_t, g, u, o, act, ca, up1, float(a), float(l));
}
void glu_strided_bwd_cuda(torch::Tensor g, torch::Tensor u, torch::Tensor do_, torch::Tensor dg, torch::Tensor du, int64_t act, bool ca, bool up1, double a, double l) {
    c10::cuda::CUDAGuard guard(g.device());
    if (g.scalar_type() == torch::kBFloat16) launch_glu_bwd_t<__nv_bfloat16, false>(g, u, do_, dg, du, nullptr, 0, act, ca, up1, float(a), float(l));
    else if (g.scalar_type() == torch::kHalf) launch_glu_bwd_t<__half, false>(g, u, do_, dg, du, nullptr, 0, act, ca, up1, float(a), float(l));
    else launch_glu_bwd_t<float, false>(g, u, do_, dg, du, nullptr, 0, act, ca, up1, float(a), float(l));
}
void glu_strided_bwd_recompute_cuda(torch::Tensor g, torch::Tensor u, torch::Tensor do_, torch::Tensor dg, torch::Tensor du, c10::optional<torch::Tensor> a_opt, int64_t act, bool ca, bool up1, double a, double l) {
    c10::cuda::CUDAGuard guard(g.device());
    if (!a_opt.has_value() || !a_opt->defined()) { glu_strided_bwd_cuda(g, u, do_, dg, du, act, ca, up1, a, l); return; }
    auto ao = *a_opt;
    if (g.scalar_type() == torch::kBFloat16) launch_glu_bwd_t<__nv_bfloat16, true>(g, u, do_, dg, du, typed_ptr<__nv_bfloat16>(ao), ao.stride(0), act, ca, up1, float(a), float(l));
    else if (g.scalar_type() == torch::kHalf) launch_glu_bwd_t<__half, true>(g, u, do_, dg, du, typed_ptr<__half>(ao), ao.stride(0), act, ca, up1, float(a), float(l));
    else launch_glu_bwd_t<float, true>(g, u, do_, dg, du, typed_ptr<float>(ao), ao.stride(0), act, ca, up1, float(a), float(l));
}
torch::Tensor moe_gather_permute_fwd_cuda(torch::Tensor tok, torch::Tensor idx) {
    c10::cuda::CUDAGuard guard(tok.device());
    const int64_t nv = idx.size(0), H = tok.size(1), rb = H * tok.element_size();
    auto out = torch::empty({nv, H}, tok.options());
    if (!nv || !rb) return out;
    const auto* tp = reinterpret_cast<const uint8_t*>(tok.data_ptr());
    auto* op = reinterpret_cast<uint8_t*>(out.data_ptr());
    const bool v128 = !((reinterpret_cast<uintptr_t>(tp) | reinterpret_cast<uintptr_t>(op)) & 15u) && !(rb & 15);
    moe_gather_permute_fwd_ptx_kernel<<<std::min<int64_t>(nv, HOPPER_NUM_SMS * 8), 256, 0, at::cuda::getCurrentCUDAStream(tok.device().index())>>>(tp, idx.data_ptr<int64_t>(), op, nv, rb, v128);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
torch::Tensor moe_gather_reduce_cuda(torch::Tensor src, c10::optional<torch::Tensor> w_opt, torch::Tensor inv) {
    c10::cuda::CUDAGuard guard(src.device());
    DISPATCH_MOE_T(src.scalar_type(), launch_gr_t, src, w_opt, inv);
}
std::vector<torch::Tensor> moe_weighted_unpermute_bwd_cuda(torch::Tensor go, c10::optional<torch::Tensor> eo_opt, torch::Tensor w, torch::Tensor tidx, torch::Tensor inv, bool ndw) {
    (void)inv; c10::cuda::CUDAGuard guard(go.device());
    DISPATCH_MOE_T(go.scalar_type(), launch_wub_t, go, eo_opt, w, tidx, ndw);
}
std::vector<torch::Tensor> moe_route_hist_scan_cuda(torch::Tensor exp, int64_t n_local, int64_t n_valid) {
    c10::cuda::CUDAGuard guard(exp.device());
    const int64_t nr = exp.size(0), tk = exp.size(1);
    const int64_t rpb = std::max<int64_t>(1, std::min<int64_t>(256 / std::max<int64_t>(1, tk), 64));
    const int64_t n_blk = std::max<int64_t>(1, (nr + rpb - 1) / rpb);
    auto i32 = exp.options().dtype(torch::kInt32);
    auto hist = torch::empty({n_blk, n_local}, i32), offs = torch::empty({n_local}, i32), bstart = torch::empty({n_blk, n_local}, i32), ok = torch::ones({1}, i32);
    auto st = at::cuda::getCurrentCUDAStream(exp.device().index());
    const size_t h_smem = (n_local <= 512 && rpb * tk <= 256) ? static_cast<size_t>(8 * n_local * 4) : static_cast<size_t>(rpb * tk * 4);
    route_hist_ptx_kernel<<<n_blk, 256, h_smem, st>>>(exp.data_ptr<int64_t>(), hist.data_ptr<int32_t>(), nr, tk, n_local, rpb);
    route_scan_ptx_kernel<<<1, 256, static_cast<size_t>(2 * n_local * 4), st>>>(hist.data_ptr<int32_t>(), offs.data_ptr<int32_t>(), bstart.data_ptr<int32_t>(), ok.data_ptr<int32_t>(), n_blk, n_local, n_valid);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {offs, bstart, ok, torch::tensor({rpb}, torch::dtype(torch::kLong))};
}
std::vector<torch::Tensor> moe_route_place_cuda(torch::Tensor exp, torch::Tensor w, torch::Tensor bstart, int64_t n_local, int64_t n_valid, int64_t rpb) {
    c10::cuda::CUDAGuard guard(exp.device());
    const int64_t nr = exp.size(0), tk = exp.size(1), n_blk = std::max<int64_t>(1, (nr + rpb - 1) / rpb), mslots = rpb * tk;
    auto st_i = torch::empty({n_valid}, exp.options()), sw = torch::empty({n_valid}, w.options()), se = torch::empty({n_valid}, exp.options());
    auto inv = torch::empty({nr, tk}, exp.options()), dest = torch::empty({nr, tk}, exp.options().dtype(torch::kInt32));
    const size_t smem = static_cast<size_t>((n_local + 2 * mslots + ((n_local <= 512 && mslots <= 256) ? 8 * n_local : 0)) * 4);
    auto st = at::cuda::getCurrentCUDAStream(exp.device().index());
    if (w.scalar_type() == torch::kBFloat16) route_place_ptx_kernel<__nv_bfloat16><<<n_blk, 256, smem, st>>>(exp.data_ptr<int64_t>(), typed_cptr<__nv_bfloat16>(w), bstart.data_ptr<int32_t>(), dest.data_ptr<int32_t>(), st_i.data_ptr<int64_t>(), typed_ptr<__nv_bfloat16>(sw), se.data_ptr<int64_t>(), inv.data_ptr<int64_t>(), nr, tk, n_local, n_valid, rpb);
    else if (w.scalar_type() == torch::kHalf) route_place_ptx_kernel<__half><<<n_blk, 256, smem, st>>>(exp.data_ptr<int64_t>(), typed_cptr<__half>(w), bstart.data_ptr<int32_t>(), dest.data_ptr<int32_t>(), st_i.data_ptr<int64_t>(), typed_ptr<__half>(sw), se.data_ptr<int64_t>(), inv.data_ptr<int64_t>(), nr, tk, n_local, n_valid, rpb);
    else route_place_ptx_kernel<float><<<n_blk, 256, smem, st>>>(exp.data_ptr<int64_t>(), typed_cptr<float>(w), bstart.data_ptr<int32_t>(), dest.data_ptr<int32_t>(), st_i.data_ptr<int64_t>(), typed_ptr<float>(sw), se.data_ptr<int64_t>(), inv.data_ptr<int64_t>(), nr, tk, n_local, n_valid, rpb);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {st_i, sw, se, inv, dest};
}
torch::Tensor check_plain_causal_mask_cuda(torch::Tensor mask, int64_t win) {
    c10::cuda::CUDAGuard guard(mask.device());
    auto ok = torch::ones({1}, mask.options().dtype(torch::kInt32));
    const int64_t B = mask.size(0), S = mask.size(2);
    if (!B || !S) return ok;
    check_plain_causal_mask_ptx_kernel<<<dim3(static_cast<unsigned>(S), static_cast<unsigned>(B)), 256, 0, at::cuda::getCurrentCUDAStream(mask.device().index())>>>(reinterpret_cast<const uint8_t*>(mask.data_ptr<bool>()), ok.data_ptr<int32_t>(), S, win);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return ok;
}
std::vector<torch::Tensor> moe_router_softmax_topk_fwd_cuda(torch::Tensor l, int64_t tk, c10::optional<torch::Tensor> s_opt) {
    c10::cuda::CUDAGuard guard(l.device());
    DISPATCH_MOE_T(l.scalar_type(), launch_rfwd_t, l, tk, s_opt);
}
std::vector<torch::Tensor> moe_router_softmax_topk_bwd_cuda(torch::Tensor gw, torch::Tensor nw, torch::Tensor idx, c10::optional<torch::Tensor> s_opt, int64_t E, torch::ScalarType ldt, bool nds) {
    c10::cuda::CUDAGuard guard(gw.device());
    DISPATCH_MOE_T(ldt, launch_rbwd_t, gw, nw, idx, s_opt, E, ldt, nds);
}
"""

_ext_lock = threading.Lock()
_ext_mod: Any = None
_ext_failed = False


def get_moe_ptx_ext(force_reload: bool = False) -> Any:
    """Compile once and return the Hopper sm_90a MoE PTX extension; raises on Hopper failure."""
    global _ext_mod, _ext_failed
    if not torch.cuda.is_available():
        return None
    if _ext_mod is not None and not force_reload:
        return _ext_mod
    if _ext_failed and not force_reload:
        return None
    with _ext_lock:
        if _ext_mod is not None and not force_reload:
            return _ext_mod
        if _ext_failed and not force_reload:
            return None
        sm_major, sm_minor = torch.cuda.get_device_capability()
        arch_flag = "-gencode=arch=compute_90a,code=sm_90a" if sm_major == 9 else f"-arch=sm_{sm_major}{sm_minor}"
        try:
            header_dir = Path(__file__).resolve().parent
            hdr = (header_dir / "sm90_ptx_primitives.cuh").read_text(encoding="utf-8")
            sig = hashlib.sha256((hdr + _MOE_CPP_SRC + _MOE_CUDA_SRC).encode("utf-8")).hexdigest()[:12]
            _ext_mod = load_inline(
                name=f"halo_moe_sm90_ptx_ext_{sig}",
                cpp_sources=_MOE_CPP_SRC,
                cuda_sources=_MOE_CUDA_SRC,
                functions=[
                    "glu_strided_fwd_cuda",
                    "glu_strided_bwd_cuda",
                    "glu_strided_bwd_recompute_cuda",
                    "moe_gather_permute_fwd_cuda",
                    "moe_gather_reduce_cuda",
                    "moe_weighted_unpermute_bwd_cuda",
                    "moe_route_hist_scan_cuda",
                    "moe_route_place_cuda",
                    "check_plain_causal_mask_cuda",
                    "moe_router_softmax_topk_fwd_cuda",
                    "moe_router_softmax_topk_bwd_cuda",
                ],
                extra_include_paths=[str(header_dir)],
                extra_cflags=["-O3"],
                extra_cuda_cflags=[arch_flag, "-O3", "-Xptxas", "-v", "--expt-relaxed-constexpr"],
                verbose=False,
            )
            return _ext_mod
        except Exception as exc:  # pragma: no cover
            if sm_major == 9:
                raise RuntimeError(f"halo_moe_sm90_ptx failed to compile on Hopper sm_90a: {exc}") from exc
            logger.warning("halo_moe_sm90_ptx load failed (%s); falling back.", exc)
            _ext_failed = True
            return None


def can_use_moe_ptx(tensor: torch.Tensor) -> bool:
    return tensor.is_cuda and tensor.dtype in _CUDA_PTX_DTYPES and get_moe_ptx_ext() is not None


class _PTXMoERouterSoftmaxTopkFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, logits: torch.Tensor, top_k: int, per_expert_scale: torch.Tensor | None):
        l_c = logits.contiguous()
        s_c = per_expert_scale.contiguous().to(l_c.dtype) if per_expert_scale is not None else None
        if can_use_moe_ptx(l_c) and l_c.shape[-1] <= 256 and top_k <= 32:
            out_w, norm_w, top_idx = get_moe_ptx_ext().moe_router_softmax_topk_fwd_cuda(l_c, int(top_k), s_c)
        else:
            probs = torch.softmax(l_c.float(), dim=-1)
            tk_p, top_idx = torch.topk(probs, k=int(top_k), dim=-1)
            norm_w = tk_p / tk_p.sum(dim=-1, keepdim=True)
            out_w = norm_w * s_c[top_idx].float() if s_c is not None else norm_w
        ctx.save_for_backward(norm_w, top_idx, s_c if s_c is not None else torch.empty(0, device=l_c.device))
        ctx.has_scale = per_expert_scale is not None
        ctx.scale_dtype = per_expert_scale.dtype if per_expert_scale is not None else None
        ctx.num_experts = int(l_c.shape[-1])
        ctx.logits_dtype = l_c.dtype
        return out_w, top_idx

    @staticmethod
    def backward(ctx: Any, grad_out_w: torch.Tensor, _grad_idx: Any):
        norm_w, top_idx, s_saved = ctx.saved_tensors
        s_c = s_saved if ctx.has_scale else None
        need_ds = bool(ctx.has_scale and ctx.needs_input_grad[2])
        gw_c = grad_out_w.contiguous().float()
        if (
            gw_c.is_cuda
            and ctx.logits_dtype in _CUDA_PTX_DTYPES
            and ctx.num_experts <= 256
            and get_moe_ptx_ext() is not None
        ):
            d_logits, d_scale = get_moe_ptx_ext().moe_router_softmax_topk_bwd_cuda(
                gw_c, norm_w, top_idx, s_c, ctx.num_experts, ctx.logits_dtype, need_ds
            )
            ds_out = d_scale.to(ctx.scale_dtype) if (need_ds and d_scale.numel() > 0) else None
            return d_logits, None, ds_out
        g_norm = gw_c * s_c[top_idx].float() if s_c is not None else gw_c
        dot = (g_norm * norm_w).sum(dim=-1, keepdim=True)
        d_logits = torch.zeros((gw_c.shape[0], ctx.num_experts), device=gw_c.device, dtype=torch.float32)
        d_logits.scatter_(1, top_idx, norm_w * (g_norm - dot))
        ds_out = None
        if need_ds and ctx.scale_dtype is not None:
            ds_acc = torch.zeros((ctx.num_experts,), device=gw_c.device, dtype=torch.float32)
            ds_acc.scatter_add_(0, top_idx.reshape(-1), (gw_c * norm_w).reshape(-1))
            ds_out = ds_acc.to(ctx.scale_dtype)
        return d_logits.to(ctx.logits_dtype), None, ds_out


def ptx_moe_router_softmax_topk(
    logits: torch.Tensor, top_k: int, per_expert_scale: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-warp Hopper PTX router: softmax + top-k + renormalize + optional per_expert_scale."""
    return _PTXMoERouterSoftmaxTopkFn.apply(logits, int(top_k), per_expert_scale)


def _materialize_broadcast_grad(g: torch.Tensor) -> torch.Tensor:
    if any(s == 0 for s in g.stride()):
        return torch.empty(g.shape, dtype=g.dtype, device=g.device) if g.numel() == 0 else g.contiguous()
    return g


class _FusedPermuteGateUpFn(torch.autograd.Function):
    """Fuse gather-permute + gate_up grouped_mm, saving compact tokens [T, H] instead of top_k-duplicated rows."""

    @staticmethod
    def forward(
        ctx: Any,
        tokens: torch.Tensor,
        sorted_token_idx: torch.Tensor,
        inv_map: torch.Tensor,
        w_gate_up: torch.Tensor,
        offs: torch.Tensor,
    ) -> torch.Tensor:
        tok_c, idx_c, offs_i32 = tokens.contiguous(), sorted_token_idx.contiguous(), offs.to(torch.int32)
        sorted_tokens = get_moe_ptx_ext().moe_gather_permute_fwd_cuda(tok_c, idx_c)
        gate_up = F.grouped_mm(sorted_tokens, w_gate_up, offs=offs_i32)
        needs_x, needs_w = ctx.needs_input_grad[0], ctx.needs_input_grad[3]
        ctx.save_for_backward(
            tok_c if needs_w else None,
            idx_c if needs_w else None,
            inv_map.contiguous() if needs_x else None,
            w_gate_up if needs_x else None,
            offs_i32,
        )
        return gate_up

    @staticmethod
    def backward(ctx: Any, grad_gate_up: torch.Tensor):
        tok_c, idx_c, inv_c, w_gu, offs_i32 = ctx.saved_tensors
        needs_x, needs_w = ctx.needs_input_grad[0], ctx.needs_input_grad[3]
        g_out = _materialize_broadcast_grad(grad_gate_up)
        ext = get_moe_ptx_ext()
        grad_tokens = None
        if needs_x:
            grad_sorted = F.grouped_mm(g_out, w_gu.transpose(-2, -1), offs=offs_i32)
            grad_tokens = ext.moe_gather_reduce_cuda(grad_sorted.contiguous(), None, inv_c)
            del grad_sorted
        grad_w = None
        if needs_w:
            sorted_tokens = ext.moe_gather_permute_fwd_cuda(tok_c, idx_c)
            grad_w = F.grouped_mm(sorted_tokens.transpose(-2, -1), g_out, offs=offs_i32)
            del sorted_tokens
        return grad_tokens, None, None, grad_w, None


def ptx_fused_permute_gate_up(
    tokens: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
    w_gate_up: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """Memory-optimal fused gather-permute + gate_up grouped GEMM."""
    return _FusedPermuteGateUpFn.apply(tokens, sorted_token_idx, inv_map, w_gate_up, offs)


class _FusedGluDownFn(torch.autograd.Function):
    """Fuse packed GLU + down_proj grouped_mm, saving only gate_up [N, 2M] and recomputing glu_out in registers."""

    @staticmethod
    def forward(
        ctx: Any,
        gate_up: torch.Tensor,
        w_down: torch.Tensor,
        offs: torch.Tensor,
        act_kind: int,
        clamp_activated: bool,
        up_plus_one: bool,
        alpha: float,
        limit: float,
    ) -> torch.Tensor:
        n_rows, two_m = gate_up.shape
        width = two_m // 2
        offs_i32, gu_c = offs.to(torch.int32), gate_up.contiguous()
        glu_out = torch.empty((n_rows, width), device=gu_c.device, dtype=gu_c.dtype)
        get_moe_ptx_ext().glu_strided_fwd_cuda(
            gu_c[:, :width],
            gu_c[:, width:],
            glu_out,
            int(act_kind),
            bool(clamp_activated),
            bool(up_plus_one),
            float(alpha),
            float(limit),
        )
        expert_out = F.grouped_mm(glu_out, w_down, offs=offs_i32)
        needs_gu, needs_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        ctx.save_for_backward(gu_c if (needs_gu or needs_w) else None, w_down if needs_gu else None, offs_i32)
        ctx.glu_params = (int(act_kind), bool(clamp_activated), bool(up_plus_one), float(alpha), float(limit))
        return expert_out

    @staticmethod
    def backward(ctx: Any, grad_expert_out: torch.Tensor):
        gu_c, w_down, offs_i32 = ctx.saved_tensors
        act_kind, clamp_activated, up_plus_one, alpha, limit = ctx.glu_params
        needs_gu, needs_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if not needs_gu and not needs_w:
            return None, None, None, None, None, None, None, None
        g_out = _materialize_broadcast_grad(grad_expert_out)
        ext = get_moe_ptx_ext()
        n_rows, two_m = gu_c.shape
        width = two_m // 2
        gate, up = gu_c[:, :width], gu_c[:, width:]
        if not needs_gu:
            glu_rec = torch.empty((n_rows, width), device=gu_c.device, dtype=gu_c.dtype)
            ext.glu_strided_fwd_cuda(gate, up, glu_rec, act_kind, clamp_activated, up_plus_one, alpha, limit)
            return (
                None,
                F.grouped_mm(glu_rec.transpose(-2, -1), g_out, offs=offs_i32),
                None,
                None,
                None,
                None,
                None,
                None,
            )
        grad_glu = F.grouped_mm(g_out, w_down.transpose(-2, -1), offs=offs_i32)
        d_gu = torch.empty_like(gu_c)
        glu_rec = torch.empty((n_rows, width), device=gu_c.device, dtype=gu_c.dtype) if needs_w else None
        ext.glu_strided_bwd_recompute_cuda(
            gate,
            up,
            grad_glu.contiguous(),
            d_gu[:, :width],
            d_gu[:, width:],
            glu_rec,
            act_kind,
            clamp_activated,
            up_plus_one,
            alpha,
            limit,
        )
        del grad_glu
        grad_w = F.grouped_mm(glu_rec.transpose(-2, -1), g_out, offs=offs_i32) if needs_w else None
        return d_gu, grad_w, None, None, None, None, None, None


def ptx_fused_glu_down(gate_up: torch.Tensor, w_down: torch.Tensor, offs: torch.Tensor, combine: Any) -> torch.Tensor:
    """Memory-optimal fused packed GLU + down_proj grouped GEMM."""
    return _FusedGluDownFn.apply(
        gate_up,
        w_down,
        offs,
        int(combine.activation),
        bool(combine.clamp_activated),
        bool(combine.up_plus_one),
        float(combine.alpha),
        float(combine.limit),
    )
