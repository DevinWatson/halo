"""Raw Hopper (sm_90a) CUDA C++ + inline PTX wgmma FlashAttention kernels for Gemma-4 HD=512 global and HD=256 SWA."""

from __future__ import annotations

import fcntl
import hashlib
import math
import os
import tempfile
import threading
from typing import Any

import torch
from torch.utils.cpp_extension import load_inline


def resolve_pack_gqa(group: int, block_m: int = 64, pack_req: int = 0, max_pack: int = 8) -> int:
    """Resolve power-of-2 GQA packing factor dividing both `group` and `block_m`."""
    if pack_req > 0:
        p = int(pack_req)
        return p if (p <= max_pack and (p & (p - 1)) == 0 and group % p == 0 and block_m % p == 0) else 1
    for p in range(min(group, max_pack, block_m), 1, -1):
        if (p & (p - 1)) == 0 and group % p == 0 and block_m % p == 0:
            return p
    return 1


CPP_HEADER_SOURCE = r"""

#include <torch/extension.h>
std::vector<torch::Tensor> hd512_fwd_bf16(torch::Tensor q, torch::Tensor k, torch::Tensor v,
        c10::optional<torch::Tensor> s_aux, double sm_scale, double softcap, bool causal, bool output_bshd, int64_t
        pack_gqa, bool k_eq_v);
std::vector<torch::Tensor> hd512_bwd_bf16(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out,
        torch::Tensor lse, torch::Tensor grad_out, c10::optional<torch::Tensor> s_aux, double sm_scale, double softcap,
        bool causal, bool output_bshd, int64_t pack_gqa, bool k_eq_v, bool fuse_dkv, bool needs_q, bool needs_k, bool
        needs_v, bool needs_sink);
std::vector<torch::Tensor> swa256_fwd_bf16(torch::Tensor q, torch::Tensor k, torch::Tensor v,
        c10::optional<torch::Tensor> s_aux, double sm_scale, double softcap, int64_t win_span, bool causal, bool
        output_bshd, int64_t pack_gqa, bool k_eq_v);
std::vector<torch::Tensor> swa256_bwd_bf16(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out,
        torch::Tensor lse, torch::Tensor grad_out, c10::optional<torch::Tensor> s_aux, double sm_scale, double softcap,
        int64_t win_span, bool causal, bool output_bshd, int64_t pack_gqa, bool k_eq_v, bool fuse_dkv, bool needs_q,
        bool needs_k, bool needs_v, bool needs_sink);

"""

CUDA_PTX_SOURCE = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
namespace gemma4_sm90 {
    static constexpr float LOG2E_F = 1.4426950408889634f, NEG_LARGE = -1.0e30f, NEG_THRESH = -0.5e30f;
    static constexpr uint32_t SLAB_BYTES = 64u * 64u * 2u;
    __device__ __forceinline__ uint32_t smem_ptr_to_u32(const void* ptr) {
        uint32_t a;
        asm volatile("{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }\n" : "=r"(a) :
                "l"(ptr));
        return a;
    }
    __device__ __forceinline__ uint64_t encode_wgmma_smem_desc(uint32_t smem_addr, uint32_t lbo_bytes, uint32_t
            sbo_bytes, uint32_t swizzle_mode) {
        return static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4) | (static_cast<uint64_t>((lbo_bytes & 0x3FFFFu) >> 4)
                << 16) | (static_cast<uint64_t>((sbo_bytes & 0x3FFFFu) >> 4) << 32) | (static_cast<uint64_t>(
                swizzle_mode & 0x3u) << 62);
    }
    __device__ __forceinline__ void wgmma_fence() {
        asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    }
    __device__ __forceinline__ void wgmma_commit_group() {
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    }
    __device__ __forceinline__ void wgmma_wait_group_0() {
        asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    }
    __device__ __forceinline__ void cp_async_cg_16_zfill(uint32_t d, const void* s, int n) {
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(d), "l"(s), "r"(n) : "memory");
    }
    __device__ __forceinline__ void cp_async_commit() {
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    }
    __device__ __forceinline__ void cp_async_wait_0() {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    }
    __device__ __forceinline__ void cp_async_wait_1() {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    }
    __device__ __forceinline__ float ptx_exp2(float x) {
        float y;
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    }
    __device__ __forceinline__ float ptx_rcp(float x) {
        float y;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    }
    __device__ __forceinline__ float ptx_softcap_tanh(float x) {
        float y;
        asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
        return y;
    }
    __device__ __forceinline__ uint32_t pack_bf162_rn(float lo_f, float hi_f) {
        uint32_t p;
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(p) : "f"(lo_f), "f"(hi_f));
        return p;
    }
    __device__ __forceinline__ float row_reduce_max4(float v) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
        return fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    }
    __device__ __forceinline__ float row_reduce_sum4(float v) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        return v + __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    }
    template <int ScaleD, int TransA, int TransB> __device__ __forceinline__ void wgmma_ss_m64n64k16(float d[32],
            uint64_t desc_a, uint64_t desc_b) {
        if constexpr (ScaleD == 0) {
            asm
                    volatile("{\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 0, 1, 1, %34, %35;\n}\n"
                    : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),"=f"(
                    d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),"=f"(
                    d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),"=f"(
                    d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]) : "l"(
                    desc_a),"l"(desc_b),"n"(TransA),"n"(TransB) : "memory");
        }
        else {
            asm
                    volatile("{\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, 1, 1, 1, %34, %35;\n}\n"
                    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(
                    d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(
                    d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(
                    d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]) : "l"(
                    desc_a),"l"(desc_b),"n"(TransA),"n"(TransB) : "memory");
        }
    }
    template <int ScaleD, int TransB> __device__ __forceinline__ void wgmma_rs_m64n64k16(float d[32], uint32_t a0,
            uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc_b) {
        asm
                volatile("{\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, %37, 1, 1, %38;\n}\n"
                : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(
                d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(
                d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(
                d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]) : "r"(
                a0),"r"(a1),"r"(a2),"r"(a3),"l"(desc_b),"n"(ScaleD),"n"(TransB) : "memory");
    }
    template <bool FirstAccum> __device__ __forceinline__ void wgmma_slab_qk_ss_nofence(float acc[32], uint32_t
            a_slab_u32, uint32_t b_slab_u32) {
#pragma unroll
for (int ks = 0; ks < 4; ++ks) {
    uint64_t da = encode_wgmma_smem_desc(a_slab_u32 + static_cast<uint32_t>(ks * 32), 16u, 1024u, 1u);
    uint64_t db = encode_wgmma_smem_desc(b_slab_u32 + static_cast<uint32_t>(ks * 32), 16u, 1024u, 1u);
    if constexpr (FirstAccum) {
        if (ks == 0) {
            wgmma_ss_m64n64k16<0, 0, 0>(acc, da, db);
        }
        else {
            wgmma_ss_m64n64k16<1, 0, 0>(acc, da, db);
        }
    }
    else {
        wgmma_ss_m64n64k16<1, 0, 0>(acc, da, db);
    }
}
}
__device__ __forceinline__ void wgmma_slab_pv_rs_nofence(float acc[32], const uint32_t p_reg[16], uint32_t v_slab_u32)
        {
#pragma unroll
for (int ks = 0; ks < 4; ++ks) {
    uint64_t db = encode_wgmma_smem_desc(v_slab_u32 + static_cast<uint32_t>(ks * 2048), 16u, 1024u, 1u);
    wgmma_rs_m64n64k16<1, 1>(acc, p_reg[4 * ks + 0], p_reg[4 * ks + 1], p_reg[4 * ks + 2], p_reg[4 * ks + 3], db);
}
}
__device__ __forceinline__ void fence_proxy_async_shared() {
asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_slab_pv_ss_nofence(float acc[32], uint32_t p_slab_u32, uint32_t v_slab_u32) {
#pragma unroll
for (int ks = 0; ks < 4; ++ks) {
    uint64_t da = encode_wgmma_smem_desc(p_slab_u32 + static_cast<uint32_t>(ks * 32), 16u, 1024u, 1u);
    uint64_t db = encode_wgmma_smem_desc(v_slab_u32 + static_cast<uint32_t>(ks * 2048), 16u, 1024u, 1u);
    wgmma_ss_m64n64k16<1, 0, 1>(acc, da, db);
}
}
__device__ __forceinline__ void wgmma_slab_pt_do_ss_nofence(float acc[32], uint32_t a_slab_u32, uint32_t b_slab_u32) {
#pragma unroll
for (int ks = 0; ks < 4; ++ks) {
    uint64_t da = encode_wgmma_smem_desc(a_slab_u32 + static_cast<uint32_t>(ks * 2048), 16u, 1024u, 1u);
    uint64_t db = encode_wgmma_smem_desc(b_slab_u32 + static_cast<uint32_t>(ks * 2048), 16u, 1024u, 1u);
    wgmma_ss_m64n64k16<1, 1, 1>(acc, da, db);
}
}
__device__ __forceinline__ void store_f32_32_scaled_to_swizzled_bf16_slab(uint8_t* slab_ptr, const float src[32], float
        scale0, float scale1, int lane_in_wg) {
const int warp_id = lane_in_wg >> 5;
const int lane_id = lane_in_wg & 31;
const int group_id = lane_id >> 2;
const int tid_in_group = lane_id & 3;
const int r0 = 16 * warp_id + group_id;
const int r1 = r0 + 8;
#pragma unroll
for (int nb = 0; nb < 8; ++nb) {
    uint32_t v0 = pack_bf162_rn(src[4 * nb + 0] * scale0, src[4 * nb + 1] * scale0);
    uint32_t v1 = pack_bf162_rn(src[4 * nb + 2] * scale1, src[4 * nb + 3] * scale1);
    int csw0 = nb ^ (r0 & 7);
    int csw1 = nb ^ (r1 & 7);
    *reinterpret_cast<uint32_t*>(slab_ptr + r0 * 128 + csw0 * 16 + tid_in_group * 4) = v0;
    *reinterpret_cast<uint32_t*>(slab_ptr + r1 * 128 + csw1 * 16 + tid_in_group * 4) = v1;
}
}
__device__ __forceinline__ void cp_async_load_slab_seq(uint32_t smem_slab_u32, const __nv_bfloat16* gmem_head_base,
        int64_t stride_m, int seq_start, int seq_len, int d_offset, int tid) {
#pragma unroll
for (int iter = 0; iter < 2; ++iter) {
    int idx = tid + iter * 256;
    int r = idx >> 3;
    int chunk = idx & 7;
    int chunk_phys = chunk ^ (r & 7);
    uint32_t dst = smem_slab_u32 + static_cast<uint32_t>(r * 128 + chunk_phys * 16);
    int seq_pos = seq_start + r;
    int in_bounds = (seq_pos < seq_len);
    const __nv_bfloat16* src = in_bounds ? (gmem_head_base + static_cast<int64_t>(seq_pos) * stride_m + d_offset +
            chunk * 8) : gmem_head_base;
    cp_async_cg_16_zfill(dst, src, in_bounds ? 16 : 0);
}
}
__device__ __forceinline__ void cp_async_load_slab_gqa_packed(uint32_t smem_slab_u32, const __nv_bfloat16*
        gmem_batch_base, int64_t stride_h, int64_t stride_m, int h_q_base, int pack_gqa, int q_seq_start, int seq_len,
        int d_offset, int tid) {
#pragma unroll
for (int iter = 0; iter < 2; ++iter) {
    int idx = tid + iter * 256;
    int r = idx >> 3;
    int chunk = idx & 7;
    int chunk_phys = chunk ^ (r & 7);
    uint32_t dst = smem_slab_u32 + static_cast<uint32_t>(r * 128 + chunk_phys * 16);
    int q_seq = q_seq_start + (r / pack_gqa);
    int h_q = h_q_base + (r % pack_gqa);
    int in_bounds = (q_seq < seq_len);
    const __nv_bfloat16* src = in_bounds ? (gmem_batch_base + static_cast<int64_t>(h_q) * stride_h +
            static_cast<int64_t>(q_seq) * stride_m + d_offset + chunk * 8) : gmem_batch_base;
    cp_async_cg_16_zfill(dst, src, in_bounds ? 16 : 0);
}
}
__device__ __forceinline__ void epilogue_store_2wg_gqa_stg128(uint8_t* epilogue_smem, __nv_bfloat16* gmem_batch_base,
        int64_t stride_h, int64_t stride_m, int h_q_base, int pack_gqa, int q_seq_start, int seq_len, int d_off_wg0,
        int d_off_wg1, const float acc[32], float scale0, float scale1, int wg_id, int lane_in_wg, int tid) {
__syncthreads();
store_f32_32_scaled_to_swizzled_bf16_slab(epilogue_smem + static_cast<uint32_t>(wg_id) * SLAB_BYTES, acc, scale0,
        scale1, lane_in_wg);
__syncthreads();
#pragma unroll
for (int s = 0; s < 2; ++s) {
    const uint8_t* slab_ptr = epilogue_smem + static_cast<uint32_t>(s) * SLAB_BYTES;
    const int d_off = (s == 0) ? d_off_wg0 : d_off_wg1;
#pragma unroll
for (int iter = 0; iter < 2; ++iter) {
    int idx = tid + iter * 256;
    int r = idx >> 3;
    int chunk = idx & 7;
    int chunk_phys = chunk ^ (r & 7);
    int q_seq = q_seq_start + (r / pack_gqa);
    if (q_seq < seq_len) {
        int h_q = h_q_base + (r % pack_gqa);
        uint4 vec = *reinterpret_cast<const uint4*>(slab_ptr + r * 128 + chunk_phys * 16);
        __nv_bfloat16* dst = gmem_batch_base + static_cast<int64_t>(h_q) * stride_h + static_cast<int64_t>(q_seq) *
                stride_m + d_off + chunk * 8;
        *reinterpret_cast<uint4*>(dst) = vec;
    }
}
}
}
__device__ __forceinline__ void epilogue_store_2wg_seq_stg128(uint8_t* epilogue_smem, __nv_bfloat16* gmem_head_base,
        int64_t stride_m, int seq_start, int seq_len, int d_off_wg0, int d_off_wg1, const float acc[32], int wg_id, int
        lane_in_wg, int tid) {
__syncthreads();
store_f32_32_scaled_to_swizzled_bf16_slab(epilogue_smem + static_cast<uint32_t>(wg_id) * SLAB_BYTES, acc, 1.0f, 1.0f,
        lane_in_wg);
__syncthreads();
#pragma unroll
for (int s = 0; s < 2; ++s) {
    const uint8_t* slab_ptr = epilogue_smem + static_cast<uint32_t>(s) * SLAB_BYTES;
    const int d_off = (s == 0) ? d_off_wg0 : d_off_wg1;
#pragma unroll
for (int iter = 0; iter < 2; ++iter) {
    int idx = tid + iter * 256;
    int r = idx >> 3;
    int chunk = idx & 7;
    int chunk_phys = chunk ^ (r & 7);
    int seq = seq_start + r;
    if (seq < seq_len) {
        uint4 vec = *reinterpret_cast<const uint4*>(slab_ptr + r * 128 + chunk_phys * 16);
        __nv_bfloat16* dst = gmem_head_base + static_cast<int64_t>(seq) * stride_m + d_off + chunk * 8;
        *reinterpret_cast<uint4*>(dst) = vec;
    }
}
}
}
__device__ __forceinline__ void cp_async_load_slab_seq_512(uint32_t smem_slab_u32, const __nv_bfloat16* gmem_head_base,
        int64_t stride_m, int seq_start, int seq_len, int d_offset, int tid) {
const int r = tid >> 3, chunk = tid & 7, chunk_phys = chunk ^ (r & 7);
const uint32_t dst = smem_slab_u32 + static_cast<uint32_t>(r * 128 + chunk_phys * 16);
const int seq_pos = seq_start + r, in_bounds = (seq_pos < seq_len);
const __nv_bfloat16* src = in_bounds ? (gmem_head_base + static_cast<int64_t>(seq_pos) * stride_m + d_offset + chunk *
        8) : gmem_head_base;
cp_async_cg_16_zfill(dst, src, in_bounds ? 16 : 0);
}
__device__ __forceinline__ void cp_async_load_slab_gqa_packed_512(uint32_t smem_slab_u32, const __nv_bfloat16*
        gmem_batch_base, int64_t stride_h, int64_t stride_m, int h_q_base, int pack_gqa, int q_seq_start, int seq_len,
        int d_offset, int tid) {
const int r = tid >> 3, chunk = tid & 7, chunk_phys = chunk ^ (r & 7);
const uint32_t dst = smem_slab_u32 + static_cast<uint32_t>(r * 128 + chunk_phys * 16);
const int q_seq = q_seq_start + (r / pack_gqa), h_q = h_q_base + (r % pack_gqa), in_bounds = (q_seq < seq_len);
const __nv_bfloat16* src = in_bounds ? (gmem_batch_base + static_cast<int64_t>(h_q) * stride_h + static_cast<int64_t>(
        q_seq) * stride_m + d_offset + chunk * 8) : gmem_batch_base;
cp_async_cg_16_zfill(dst, src, in_bounds ? 16 : 0);
}
__device__ __forceinline__ void epilogue_store_4wg_gqa_stg128(uint8_t* epilogue_smem, __nv_bfloat16* gmem_batch_base,
        int64_t stride_h, int64_t stride_m, int h_q_base, int pack_gqa, int q_seq_start, int seq_len, int d_base, int
        d_stride, const float acc[32], float scale0, float scale1, int wg_id, int lane_in_wg, int tid) {
__syncthreads();
store_f32_32_scaled_to_swizzled_bf16_slab(epilogue_smem + static_cast<uint32_t>(wg_id) * SLAB_BYTES, acc, scale0,
        scale1, lane_in_wg);
__syncthreads();
const int r = tid >> 3, chunk = tid & 7, chunk_phys = chunk ^ (r & 7), q_seq = q_seq_start + (r / pack_gqa);
if (q_seq < seq_len) {
const int h_q = h_q_base + (r % pack_gqa);
const uint32_t off = static_cast<uint32_t>(r * 128 + chunk_phys * 16);
__nv_bfloat16* dst = gmem_batch_base + static_cast<int64_t>(h_q) * stride_h + static_cast<int64_t>(q_seq) * stride_m +
        d_base + chunk * 8;
#pragma unroll
for (int s = 0; s < 4; ++s) {
    uint4 vec = *reinterpret_cast<const uint4*>(epilogue_smem + static_cast<uint32_t>(s) * SLAB_BYTES + off);
    *reinterpret_cast<uint4*>(dst + s * d_stride) = vec;
}
}
}
__device__ __forceinline__ void epilogue_store_4wg_seq_stg128(uint8_t* epilogue_smem, __nv_bfloat16* gmem_head_base,
        int64_t stride_m, int seq_start, int seq_len, const float acc[32], int wg_id, int lane_in_wg, int tid, int
        d_off_base = 0) {
__syncthreads();
store_f32_32_scaled_to_swizzled_bf16_slab(epilogue_smem + static_cast<uint32_t>(wg_id) * SLAB_BYTES, acc, 1.0f, 1.0f,
        lane_in_wg);
__syncthreads();
const int r = tid >> 3, chunk = tid & 7, chunk_phys = chunk ^ (r & 7), seq = seq_start + r;
if (seq < seq_len) {
const uint32_t off = static_cast<uint32_t>(r * 128 + chunk_phys * 16);
__nv_bfloat16* dst = gmem_head_base + static_cast<int64_t>(seq) * stride_m + d_off_base + chunk * 8;
#pragma unroll
for (int s = 0; s < 4; ++s) {
    uint4 vec = *reinterpret_cast<const uint4*>(epilogue_smem + static_cast<uint32_t>(s) * SLAB_BYTES + off);
    *reinterpret_cast<uint4*>(dst + s * 64) = vec;
}
}
}
__device__ __forceinline__ void reduce_4wg_s32_to_sbuf1(const float s[32], float* s_buf, int wg_id, int lane_in_wg) {
if (wg_id == 0) {
#pragma unroll
for (int i = 0; i < 32; ++i) s_buf[i * 128 + lane_in_wg] = s[i]; } __syncthreads(); if (wg_id == 1) {
#pragma unroll
for (int i = 0; i < 32; ++i) s_buf[i * 128 + lane_in_wg] += s[i]; } __syncthreads(); if (wg_id == 2) {
#pragma unroll
for (int i = 0; i < 32; ++i) s_buf[i * 128 + lane_in_wg] += s[i]; } __syncthreads(); if (wg_id == 3) {
#pragma unroll
for (int i = 0; i < 32; ++i) s_buf[i * 128 + lane_in_wg] += s[i];
}
__syncthreads();
}
__device__ __forceinline__ void reduce_4wg_s32_to_sbuf2(const float s[32], float* s0, float* s1, int wg_id, int
        lane_in_wg) {
if (wg_id == 0) {
#pragma unroll
for (int i = 0; i < 32; ++i) s0[i * 128 + lane_in_wg] = s[i]; } else if (wg_id == 2) {
#pragma unroll
for (int i = 0; i < 32; ++i) s1[i * 128 + lane_in_wg] = s[i]; } __syncthreads(); if (wg_id == 1) {
#pragma unroll
for (int i = 0; i < 32; ++i) s0[i * 128 + lane_in_wg] += s[i]; } else if (wg_id == 3) {
#pragma unroll
for (int i = 0; i < 32; ++i) s1[i * 128 + lane_in_wg] += s[i];
}
__syncthreads();
}
__device__ __forceinline__ void reduce_2wg_s32_to_sbuf(const float s[32], float* s_buf, int wg_id, int lane_in_wg) {
if (wg_id == 0) {
#pragma unroll
for (int i = 0; i < 32; ++i) { s_buf[i * 128 + lane_in_wg] = s[i]; } } __syncthreads(); if (wg_id == 1) {
#pragma unroll
for (int i = 0; i < 32; ++i) {
    s_buf[i * 128 + lane_in_wg] = s[i] + s_buf[i * 128 + lane_in_wg];
}
}
__syncthreads();
}
__device__ __forceinline__ void pack_ds_from_smem_to_rs16(const float* w_buf, const float* dp_sbuf, float del0, float
        del1, int lane_in_wg, uint32_t ds_reg[16]) {
#pragma unroll
for (int ks = 0; ks < 4; ++ks) {
    const int b = 8 * ks;
    float v0 = w_buf[(b + 0) * 128 + lane_in_wg] * (dp_sbuf[(b + 0) * 128 + lane_in_wg] - del0);
    float v1 = w_buf[(b + 1) * 128 + lane_in_wg] * (dp_sbuf[(b + 1) * 128 + lane_in_wg] - del0);
    float v2 = w_buf[(b + 2) * 128 + lane_in_wg] * (dp_sbuf[(b + 2) * 128 + lane_in_wg] - del1);
    float v3 = w_buf[(b + 3) * 128 + lane_in_wg] * (dp_sbuf[(b + 3) * 128 + lane_in_wg] - del1);
    float v4 = w_buf[(b + 4) * 128 + lane_in_wg] * (dp_sbuf[(b + 4) * 128 + lane_in_wg] - del0);
    float v5 = w_buf[(b + 5) * 128 + lane_in_wg] * (dp_sbuf[(b + 5) * 128 + lane_in_wg] - del0);
    float v6 = w_buf[(b + 6) * 128 + lane_in_wg] * (dp_sbuf[(b + 6) * 128 + lane_in_wg] - del1);
    float v7 = w_buf[(b + 7) * 128 + lane_in_wg] * (dp_sbuf[(b + 7) * 128 + lane_in_wg] - del1);
    ds_reg[4 * ks + 0] = pack_bf162_rn(v0, v1);
    ds_reg[4 * ks + 1] = pack_bf162_rn(v2, v3);
    ds_reg[4 * ks + 2] = pack_bf162_rn(v4, v5);
    ds_reg[4 * ks + 3] = pack_bf162_rn(v6, v7);
}
}
__device__ __forceinline__ float2 u32_to_bf162_f2(uint32_t u) {
return make_float2(__bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(u & 0xFFFFu))), __bfloat162float(
        __ushort_as_bfloat16(static_cast<unsigned short>(u >> 16))) );
}
template <int HEAD_DIM> __global__ void __launch_bounds__(256, 2) gemma4_bwd_delta_kernel(const __nv_bfloat16*
        __restrict__ O, const __nv_bfloat16* __restrict__ dO, float* __restrict__ Delta, int64_t s_ob, int64_t s_oh,
        int64_t s_om, int64_t s_dob, int64_t s_doh, int64_t s_dom, int64_t s_db, int64_t s_dh, int H_q, int S) {
const int warp_id = threadIdx.x >> 5;
const int lane_id = threadIdx.x & 31;
const int seq = blockIdx.x * 8 + warp_id;
const int bh = blockIdx.y;
const int b = bh / H_q;
const int hq = bh - b * H_q;
if (seq >= S) return;
const __nv_bfloat16* o_row = O + static_cast<int64_t>(b) * s_ob + static_cast<int64_t>(hq) * s_oh +
        static_cast<int64_t>(seq) * s_om;
const __nv_bfloat16* do_row = dO + static_cast<int64_t>(b) * s_dob + static_cast<int64_t>(hq) * s_doh +
        static_cast<int64_t>(seq) * s_dom;
float sum = 0.0f;
constexpr int PASSES = HEAD_DIM / 256;
#pragma unroll
for (int p = 0; p < PASSES; ++p) {
    const int off = p * 256 + lane_id * 8;
    uint4 ov = *reinterpret_cast<const uint4*>(o_row + off);
    uint4 dv = *reinterpret_cast<const uint4*>(do_row + off);
    float2 of0 = u32_to_bf162_f2(ov.x);
    float2 df0 = u32_to_bf162_f2(dv.x);
    float2 of1 = u32_to_bf162_f2(ov.y);
    float2 df1 = u32_to_bf162_f2(dv.y);
    float2 of2 = u32_to_bf162_f2(ov.z);
    float2 df2 = u32_to_bf162_f2(dv.z);
    float2 of3 = u32_to_bf162_f2(ov.w);
    float2 df3 = u32_to_bf162_f2(dv.w);
    sum = fmaf(of0.x, df0.x, sum);
    sum = fmaf(of0.y, df0.y, sum);
    sum = fmaf(of1.x, df1.x, sum);
    sum = fmaf(of1.y, df1.y, sum);
    sum = fmaf(of2.x, df2.x, sum);
    sum = fmaf(of2.y, df2.y, sum);
    sum = fmaf(of3.x, df3.x, sum);
    sum = fmaf(of3.y, df3.y, sum);
}
#pragma unroll
for (int mask = 16; mask >= 1; mask >>= 1) {
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask);
}
if (lane_id == 0) {
    Delta[static_cast<int64_t>(b) * s_db + static_cast<int64_t>(hq) * s_dh + seq] = sum;
}
}
__global__ void __launch_bounds__(256, 2) gemma4_reduce_gqa_bf16_kernel(const __nv_bfloat16* __restrict__ src_qh,
        __nv_bfloat16* __restrict__ dst_kv, int H_kv, int gqa_group, int S, int D) {
const int b_hkv = blockIdx.y;
const int b = b_hkv / H_kv;
const int hkv = b_hkv - b * H_kv;
const int64_t sd_vec8 = (static_cast<int64_t>(S) * D) / 8;
const int64_t vec_idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
if (vec_idx >= sd_vec8) return;
const int64_t elem_off = vec_idx * 8;
const int64_t h_stride = static_cast<int64_t>(S) * D;
float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
for (int g = 0; g < gqa_group; ++g) {
    int hq = hkv * gqa_group + g;
    int64_t off = (static_cast<int64_t>(b) * (H_kv * gqa_group) + hq) * h_stride + elem_off;
    uint4 v = *reinterpret_cast<const uint4*>(src_qh + off);
    float2 f0 = u32_to_bf162_f2(v.x);
    float2 f1 = u32_to_bf162_f2(v.y);
    float2 f2 = u32_to_bf162_f2(v.z);
    float2 f3 = u32_to_bf162_f2(v.w);
    a0 += f0.x;
    a1 += f0.y;
    a2 += f1.x;
    a3 += f1.y;
    a4 += f2.x;
    a5 += f2.y;
    a6 += f3.x;
    a7 += f3.y;
}
uint4 out_v;
out_v.x = pack_bf162_rn(a0, a1);
out_v.y = pack_bf162_rn(a2, a3);
out_v.z = pack_bf162_rn(a4, a5);
out_v.w = pack_bf162_rn(a6, a7);
int64_t dst_off = static_cast<int64_t>(b_hkv) * h_stride + elem_off;
*reinterpret_cast<uint4*>(dst_kv + dst_off) = out_v;
}
__global__ void __launch_bounds__(512, 1) gemma4_hd512_fwd_kernel(const __nv_bfloat16* __restrict__ Q, const
        __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V, const float* __restrict__ s_aux,
        __nv_bfloat16* __restrict__ O, float* __restrict__ LSE, int64_t s_qb, int64_t s_qh, int64_t s_qm, int64_t s_kb,
        int64_t s_kh, int64_t s_km, int64_t s_vb, int64_t s_vh, int64_t s_vm, int64_t s_ob, int64_t s_oh, int64_t s_om,
        int64_t s_lb, int64_t s_lh, int H_kv, int gqa_group, int pack_gqa, int S, bool causal, bool has_softcap, bool
        has_sink, bool k_eq_v, float sm_scale, float softcap, float inv_softcap) {
extern __shared__ __align__(1024) uint8_t smem_raw[];
const uint32_t smem_raw_u32 = smem_ptr_to_u32(smem_raw);
const uint32_t align_delta = ((smem_raw_u32 + 1023u) & ~1023u) - smem_raw_u32;
uint8_t* smem = smem_raw + align_delta;
const uint32_t sb_u32 = smem_raw_u32 + align_delta;
const int block_seq_m = 64 / pack_gqa, groups_per_kv = gqa_group / pack_gqa;
const int q_block_idx = causal ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) : static_cast<int>(
        blockIdx.x);
const int q_seq_start = q_block_idx * block_seq_m, b_hk_g = blockIdx.y, subgrp = b_hk_g % groups_per_kv, b_hkv = b_hk_g
        / groups_per_kv, hkv = b_hkv % H_kv, b = b_hkv / H_kv, h_q_base = hkv * gqa_group + subgrp * pack_gqa;
{
    const __nv_bfloat16* q_batch = Q + static_cast<int64_t>(b) * s_qb;
#pragma unroll 1
for (int sl = 0; sl < 8; ++sl) {
    cp_async_load_slab_gqa_packed_512(sb_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, q_batch, s_qh, s_qm, h_q_base,
            pack_gqa, q_seq_start, S, sl * 64, threadIdx.x);
}
cp_async_commit();
}
float o0[32], o1[32];
#pragma unroll
for (int i = 0; i < 32; ++i) {
    o0[i] = 0.0f;
    o1[i] = 0.0f;
}
float m0 = NEG_LARGE, m1 = NEG_LARGE, l0 = 0.0f, l1 = 0.0f;
if (has_sink) {
    const int lwg = threadIdx.x & 127, r0 = 16 * (lwg >> 5) + ((lwg & 31) >> 2), r1 = r0 + 8;
    m0 = s_aux[h_q_base + (r0 % pack_gqa)] * LOG2E_F;
    m1 = s_aux[h_q_base + (r1 % pack_gqa)] * LOG2E_F;
    l0 = 1.0f;
    l1 = 1.0f;
}
const int q_seq_max = min(S - 1, q_seq_start + block_seq_m - 1), num_kv_blocks = ((causal ? min(S, q_seq_max + 1) : S)
        + 63) / 64;
cp_async_wait_0();
__syncthreads();
if (num_kv_blocks > 0) {
    const __nv_bfloat16* k_head = K + static_cast<int64_t>(b) * s_kb + static_cast<int64_t>(hkv) * s_kh;
#pragma unroll 1
for (int sl = 0; sl < 8; ++sl) {
    cp_async_load_slab_seq_512(sb_u32 + static_cast<uint32_t>(8 + sl) * SLAB_BYTES, k_head, s_km, 0, S, sl * 64,
            threadIdx.x);
}
cp_async_commit();
}
const float sm_scale_log2 = sm_scale * LOG2E_F;
for (int j = 0; j < num_kv_blocks; ++j) {
const int kv_n = j * 64;
const uint32_t k_buf = sb_u32 + ((k_eq_v && (j & 1)) ? 16u : 8u) * SLAB_BYTES;
const uint32_t v_buf = k_eq_v ? k_buf : (sb_u32 + 16u * SLAB_BYTES);
if (!k_eq_v) {
    const __nv_bfloat16* v_head = V + static_cast<int64_t>(b) * s_vb + static_cast<int64_t>(hkv) * s_vh;
#pragma unroll 1
for (int sl = 0; sl < 8; ++sl) {
    cp_async_load_slab_seq_512(sb_u32 + static_cast<uint32_t>(16 + sl) * SLAB_BYTES, v_head, s_vm, kv_n, S, sl * 64,
            threadIdx.x);
}
cp_async_commit();
cp_async_wait_1();
}
else {
if (j + 1 < num_kv_blocks) {
    const uint32_t nxt_buf = sb_u32 + ((j & 1) ? 8u : 16u) * SLAB_BYTES;
    const __nv_bfloat16* k_head = K + static_cast<int64_t>(b) * s_kb + static_cast<int64_t>(hkv) * s_kh;
#pragma unroll 1
for (int sl = 0; sl < 8; ++sl) {
    cp_async_load_slab_seq_512(nxt_buf + static_cast<uint32_t>(sl) * SLAB_BYTES, k_head, s_km, (j + 1) * 64, S, sl *
            64, threadIdx.x);
}
cp_async_commit();
cp_async_wait_1();
}
else {
cp_async_wait_0();
}
}
__syncthreads();
{
float s_reg[32];
const int wg_id = threadIdx.x >> 7, lwg = threadIdx.x & 127;
const uint32_t wg_off = static_cast<uint32_t>(wg_id * 2) * SLAB_BYTES;
wgmma_fence();
wgmma_slab_qk_ss_nofence<true>(s_reg, sb_u32 + wg_off, k_buf + wg_off);
wgmma_slab_qk_ss_nofence<false>(s_reg, sb_u32 + wg_off + SLAB_BYTES, k_buf + wg_off + SLAB_BYTES);
wgmma_commit_group();
wgmma_wait_group_0();
reduce_4wg_s32_to_sbuf1(s_reg, reinterpret_cast<float*>(smem + 24u * SLAB_BYTES), wg_id, lwg);
}
{
const int wg_id = threadIdx.x >> 7, lwg = threadIdx.x & 127, r0 = 16 * (lwg >> 5) + ((lwg & 31) >> 2), r1 = r0 + 8, tig
        = lwg & 3;
const int q_seq0 = q_seq_start + (r0 / pack_gqa), q_seq1 = q_seq_start + (r1 / pack_gqa), nb_base = wg_id * 2;
const bool need_mask = (kv_n + 64 > S) || (q_seq_start + block_seq_m > S) || (causal && (kv_n + 63 > q_seq_start));
const float* s_buf = reinterpret_cast<const float*>(smem + 24u * SLAB_BYTES);
uint8_t* p_ptr = smem + 24u * SLAB_BYTES;
float* smem_red = reinterpret_cast<float*>(smem + 24u * SLAB_BYTES + 16384u);
float s_half_reg[8], row_max0 = NEG_LARGE, row_max1 = NEG_LARGE;
#pragma unroll
for (int k = 0; k < 2; ++k) {
    const int nb = nb_base + k, c0 = kv_n + 8 * nb + 2 * tig, c1 = c0 + 1;
    const bool v00 = !need_mask || ((q_seq0 < S) && (c0 < S) && (!causal || c0 <= q_seq0)), v01 = !need_mask || ((
            q_seq0 < S) && (c1 < S) && (!causal || c1 <= q_seq0)), v10 = !need_mask || ((q_seq1 < S) && (c0 < S) && (
            !causal || c0 <= q_seq1)), v11 = !need_mask || ((q_seq1 < S) && (c1 < S) && (!causal || c1 <= q_seq1));
    float x00 = v00 ? (s_buf[(4 * nb + 0) * 128 + lwg] * sm_scale_log2) : NEG_LARGE, x01 = v01 ? (s_buf[(4 * nb + 1) *
            128 + lwg] * sm_scale_log2) : NEG_LARGE, x10 = v10 ? (s_buf[(4 * nb + 2) * 128 + lwg] * sm_scale_log2) :
            NEG_LARGE, x11 = v11 ? (s_buf[(4 * nb + 3) * 128 + lwg] * sm_scale_log2) : NEG_LARGE;
    s_half_reg[4 * k + 0] = x00;
    s_half_reg[4 * k + 1] = x01;
    s_half_reg[4 * k + 2] = x10;
    s_half_reg[4 * k + 3] = x11;
    row_max0 = fmaxf(row_max0, fmaxf(x00, x01));
    row_max1 = fmaxf(row_max1, fmaxf(x10, x11));
}
row_max0 = row_reduce_max4(row_max0);
row_max1 = row_reduce_max4(row_max1);
if (tig == 0) {
    smem_red[wg_id * 64 + r0] = row_max0;
    smem_red[wg_id * 64 + r1] = row_max1;
}
__syncthreads();
row_max0 = fmaxf(fmaxf(smem_red[r0], smem_red[64 + r0]), fmaxf(smem_red[128 + r0], smem_red[192 + r0]));
row_max1 = fmaxf(fmaxf(smem_red[r1], smem_red[64 + r1]), fmaxf(smem_red[128 + r1], smem_red[192 + r1]));
const float m0_new = fmaxf(m0, row_max0), m1_new = fmaxf(m1, row_max1);
const float alpha0 = (m0 > NEG_THRESH) ? ptx_exp2(m0 - m0_new) : 0.0f, alpha1 = (m1 > NEG_THRESH) ? ptx_exp2(m1 -
        m1_new) : 0.0f;
#pragma unroll
for (int nb = 0; nb < 8; ++nb) {
    o0[4 * nb + 0] *= alpha0;
    o0[4 * nb + 1] *= alpha0;
    o0[4 * nb + 2] *= alpha1;
    o0[4 * nb + 3] *= alpha1;
    o1[4 * nb + 0] *= alpha0;
    o1[4 * nb + 1] *= alpha0;
    o1[4 * nb + 2] *= alpha1;
    o1[4 * nb + 3] *= alpha1;
}
float row_sum0 = 0.0f, row_sum1 = 0.0f;
#pragma unroll
for (int k = 0; k < 2; ++k) {
    const int nb = nb_base + k;
    float p00 = (s_half_reg[4 * k + 0] > NEG_THRESH) ? ptx_exp2(s_half_reg[4 * k + 0] - m0_new) : 0.0f, p01 = (
            s_half_reg[4 * k + 1] > NEG_THRESH) ? ptx_exp2(s_half_reg[4 * k + 1] - m0_new) : 0.0f, p10 = (s_half_reg[4
            * k + 2] > NEG_THRESH) ? ptx_exp2(s_half_reg[4 * k + 2] - m1_new) : 0.0f, p11 = (s_half_reg[4 * k + 3] >
            NEG_THRESH) ? ptx_exp2(s_half_reg[4 * k + 3] - m1_new) : 0.0f;
    row_sum0 += (p00 + p01);
    row_sum1 += (p10 + p11);
    *reinterpret_cast<uint32_t*>(p_ptr + r0 * 128 + (nb ^ (r0 & 7)) * 16 + tig * 4) = pack_bf162_rn(p00, p01);
    *reinterpret_cast<uint32_t*>(p_ptr + r1 * 128 + (nb ^ (r1 & 7)) * 16 + tig * 4) = pack_bf162_rn(p10, p11);
}
row_sum0 = row_reduce_sum4(row_sum0);
row_sum1 = row_reduce_sum4(row_sum1);
if (tig == 0) {
    smem_red[256 + wg_id * 64 + r0] = row_sum0;
    smem_red[256 + wg_id * 64 + r1] = row_sum1;
}
if (!k_eq_v) {
    if (j + 1 < num_kv_blocks) {
        const __nv_bfloat16* k_head = K + static_cast<int64_t>(b) * s_kb + static_cast<int64_t>(hkv) * s_kh;
#pragma unroll 1
for (int sl = 0; sl < 8; ++sl) {
    cp_async_load_slab_seq_512(sb_u32 + static_cast<uint32_t>(8 + sl) * SLAB_BYTES, k_head, s_km, (j + 1) * 64, S, sl *
            64, threadIdx.x);
}
cp_async_commit();
cp_async_wait_1();
}
else {
cp_async_wait_0();
}
}
__syncthreads();
fence_proxy_async_shared();
l0 = l0 * alpha0 + ((smem_red[256 + r0] + smem_red[320 + r0]) + (smem_red[384 + r0] + smem_red[448 + r0]));
l1 = l1 * alpha1 + ((smem_red[256 + r1] + smem_red[320 + r1]) + (smem_red[384 + r1] + smem_red[448 + r1]));
m0 = m0_new;
m1 = m1_new;
}
{
const uint32_t v_wg = v_buf + static_cast<uint32_t>((threadIdx.x >> 7) * 2) * SLAB_BYTES;
wgmma_fence();
wgmma_slab_pv_ss_nofence(o0, sb_u32 + 24u * SLAB_BYTES, v_wg);
wgmma_slab_pv_ss_nofence(o1, sb_u32 + 24u * SLAB_BYTES, v_wg + SLAB_BYTES);
wgmma_commit_group();
wgmma_wait_group_0();
__syncthreads();
}
}
const int tid = threadIdx.x, wg_id = tid >> 7, lwg = tid & 127;
const float inv_l0 = (l0 > 0.0f) ? ptx_rcp(l0) : 0.0f, inv_l1 = (l1 > 0.0f) ? ptx_rcp(l1) : 0.0f;
__nv_bfloat16* o_batch = O + static_cast<int64_t>(b) * s_ob;
epilogue_store_4wg_gqa_stg128(smem, o_batch, s_oh, s_om, h_q_base, pack_gqa, q_seq_start, S, 0,  128, o0, inv_l0,
        inv_l1, wg_id, lwg, tid);
epilogue_store_4wg_gqa_stg128(smem, o_batch, s_oh, s_om, h_q_base, pack_gqa, q_seq_start, S, 64, 128, o1, inv_l0,
        inv_l1, wg_id, lwg, tid);
if (wg_id == 0 && (lwg & 3) == 0) {
const int r0 = 16 * (lwg >> 5) + ((lwg & 31) >> 2), r1 = r0 + 8;
const int q_seq0 = q_seq_start + (r0 / pack_gqa), h_q0 = h_q_base + (r0 % pack_gqa), q_seq1 = q_seq_start + (r1 /
        pack_gqa), h_q1 = h_q_base + (r1 % pack_gqa);
if (q_seq0 < S) {
LSE[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q0) * s_lh + q_seq0] = (l0 > 0.0f) ? (m0 + log2f(l0)) :
        NEG_LARGE;
}
if (q_seq1 < S) {
LSE[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q1) * s_lh + q_seq1] = (l1 > 0.0f) ? (m1 + log2f(l1)) :
        NEG_LARGE;
}
}
}
__global__ void __launch_bounds__(512, 1) gemma4_hd512_bwd_dq_kernel(const __nv_bfloat16* __restrict__ Q, const
        __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V, const __nv_bfloat16* __restrict__ dO, const
        float* __restrict__ LSE, const float* __restrict__ Delta, __nv_bfloat16* __restrict__ dQ, int64_t s_qb, int64_t
        s_qh, int64_t s_qm, int64_t s_kb, int64_t s_kh, int64_t s_km, int64_t s_vb, int64_t s_vh, int64_t s_vm, int64_t
        s_dob, int64_t s_doh, int64_t s_dom, int64_t s_lb, int64_t s_lh, int64_t s_dqb, int64_t s_dqh, int64_t s_dqm,
        int H_kv, int gqa_group, int pack_gqa, int S, bool causal, bool has_softcap, bool k_eq_v, float sm_scale, float
        softcap, float inv_softcap) {
extern __shared__ __align__(1024) uint8_t smem_raw[];
const uint32_t smem_raw_u32 = smem_ptr_to_u32(smem_raw);
const uint32_t align_delta = ((smem_raw_u32 + 1023u) & ~1023u) - smem_raw_u32;
uint8_t* smem = smem_raw + align_delta;
const uint32_t sb_u32 = smem_raw_u32 + align_delta;
const int block_seq_m = 64 / pack_gqa, groups_per_kv = gqa_group / pack_gqa;
const int q_block_idx = causal ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) : static_cast<int>(
        blockIdx.x);
const int q_seq_start = q_block_idx * block_seq_m, b_hk_g = blockIdx.y, subgrp = b_hk_g % groups_per_kv, b_hkv = b_hk_g
        / groups_per_kv, hkv = b_hkv % H_kv, b = b_hkv / H_kv, h_q_base = hkv * gqa_group + subgrp * pack_gqa;
{
const __nv_bfloat16* q_batch = Q + static_cast<int64_t>(b) * s_qb;
const __nv_bfloat16* do_batch = dO + static_cast<int64_t>(b) * s_dob;
#pragma unroll 1
for (int sl = 0; sl < 8; ++sl) {
    cp_async_load_slab_gqa_packed_512(sb_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, q_batch, s_qh, s_qm, h_q_base,
            pack_gqa, q_seq_start, S, sl * 64, threadIdx.x);
    cp_async_load_slab_gqa_packed_512(sb_u32 + static_cast<uint32_t>(8 + sl) * SLAB_BYTES, do_batch, s_doh, s_dom,
            h_q_base, pack_gqa, q_seq_start, S, sl * 64, threadIdx.x);
}
cp_async_commit();
}
float dq0[32], dq1[32];
#pragma unroll
for (int i = 0; i < 32; ++i) {
    dq0[i] = 0.0f;
    dq1[i] = 0.0f;
}
const int q_seq_max = min(S - 1, q_seq_start + block_seq_m - 1), num_kv_blocks = ((causal ? min(S, q_seq_max + 1) : S)
        + 63) / 64;
cp_async_wait_0();
__syncthreads();
const float sm_scale_log2 = sm_scale * LOG2E_F;
for (int j = 0; j < num_kv_blocks; ++j) {
    const int kv_n = j * 64;
    {
        const __nv_bfloat16* k_head = K + static_cast<int64_t>(b) * s_kb + static_cast<int64_t>(hkv) * s_kh;
#pragma unroll 1
for (int sl = 0; sl < 8; ++sl) {
    cp_async_load_slab_seq_512(sb_u32 + static_cast<uint32_t>(16 + sl) * SLAB_BYTES, k_head, s_km, kv_n, S, sl * 64,
            threadIdx.x);
}
cp_async_commit();
cp_async_wait_0();
__syncthreads();
}
{
float acc[32];
const int wg_id = threadIdx.x >> 7, lwg = threadIdx.x & 127;
const uint32_t wg_off = static_cast<uint32_t>(wg_id * 2) * SLAB_BYTES;
wgmma_fence();
wgmma_slab_qk_ss_nofence<true>(acc, sb_u32 + wg_off, sb_u32 + 16u * SLAB_BYTES + wg_off);
wgmma_slab_qk_ss_nofence<false>(acc, sb_u32 + wg_off + SLAB_BYTES, sb_u32 + 17u * SLAB_BYTES + wg_off);
wgmma_commit_group();
wgmma_wait_group_0();
reduce_4wg_s32_to_sbuf1(acc, reinterpret_cast<float*>(smem + 24u * SLAB_BYTES), wg_id, lwg);
}
{
const int wg_id = threadIdx.x >> 7, lwg = threadIdx.x & 127, r0 = 16 * (lwg >> 5) + ((lwg & 31) >> 2), r1 = r0 + 8, tig
        = lwg & 3, nb_base = wg_id * 2;
const int q_seq0 = q_seq_start + (r0 / pack_gqa), h_q0 = h_q_base + (r0 % pack_gqa), q_seq1 = q_seq_start + (r1 /
        pack_gqa), h_q1 = h_q_base + (r1 % pack_gqa);
const float lse0 = (q_seq0 < S) ? LSE[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q0) * s_lh + q_seq0] :
        NEG_LARGE, lse1 = (q_seq1 < S) ? LSE[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q1) * s_lh +
        q_seq1] : NEG_LARGE;
const bool need_mask = (kv_n + 64 > S) || (q_seq_start + block_seq_m > S) || (causal && (kv_n + 63 > q_seq_start));
const float* s_buf = reinterpret_cast<const float*>(smem + 24u * SLAB_BYTES);
float* w_buf = reinterpret_cast<float*>(smem + 24u * SLAB_BYTES) + 4096;
#pragma unroll
for (int k = 0; k < 2; ++k) {
    const int nb = nb_base + k, c0 = kv_n + 8 * nb + 2 * tig, c1 = c0 + 1;
    const bool v00 = !need_mask || ((q_seq0 < S) && (c0 < S) && (!causal || c0 <= q_seq0)), v01 = !need_mask || ((
            q_seq0 < S) && (c1 < S) && (!causal || c1 <= q_seq0)), v10 = !need_mask || ((q_seq1 < S) && (c0 < S) && (
            !causal || c0 <= q_seq1)), v11 = !need_mask || ((q_seq1 < S) && (c1 < S) && (!causal || c1 <= q_seq1));
    w_buf[(4 * nb + 0) * 128 + lwg] = (v00 ? ptx_exp2(s_buf[(4 * nb + 0) * 128 + lwg] * sm_scale_log2 - lse0) : 0.0f) *
            sm_scale;
    w_buf[(4 * nb + 1) * 128 + lwg] = (v01 ? ptx_exp2(s_buf[(4 * nb + 1) * 128 + lwg] * sm_scale_log2 - lse0) : 0.0f) *
            sm_scale;
    w_buf[(4 * nb + 2) * 128 + lwg] = (v10 ? ptx_exp2(s_buf[(4 * nb + 2) * 128 + lwg] * sm_scale_log2 - lse1) : 0.0f) *
            sm_scale;
    w_buf[(4 * nb + 3) * 128 + lwg] = (v11 ? ptx_exp2(s_buf[(4 * nb + 3) * 128 + lwg] * sm_scale_log2 - lse1) : 0.0f) *
            sm_scale;
}
}
if (!k_eq_v) {
const __nv_bfloat16* v_head = V + static_cast<int64_t>(b) * s_vb + static_cast<int64_t>(hkv) * s_vh;
#pragma unroll 1
for (int sl = 0; sl < 8; ++sl) {
    cp_async_load_slab_seq_512(sb_u32 + static_cast<uint32_t>(16 + sl) * SLAB_BYTES, v_head, s_vm, kv_n, S, sl * 64,
            threadIdx.x);
}
cp_async_commit();
cp_async_wait_0();
__syncthreads();
}
{
float acc[32];
const int wg_id = threadIdx.x >> 7, lwg = threadIdx.x & 127;
const uint32_t wg_off = static_cast<uint32_t>(wg_id * 2) * SLAB_BYTES;
wgmma_fence();
wgmma_slab_qk_ss_nofence<true>(acc, sb_u32 + 8u * SLAB_BYTES + wg_off, sb_u32 + 16u * SLAB_BYTES + wg_off);
wgmma_slab_qk_ss_nofence<false>(acc, sb_u32 + 9u * SLAB_BYTES + wg_off, sb_u32 + 17u * SLAB_BYTES + wg_off);
wgmma_commit_group();
wgmma_wait_group_0();
__syncthreads();
reduce_4wg_s32_to_sbuf1(acc, reinterpret_cast<float*>(smem + 24u * SLAB_BYTES), wg_id, lwg);
}
{
uint32_t ds_reg[16];
const int wg_id = threadIdx.x >> 7, lwg = threadIdx.x & 127, r0 = 16 * (lwg >> 5) + ((lwg & 31) >> 2), r1 = r0 + 8;
const int q_seq0 = q_seq_start + (r0 / pack_gqa), h_q0 = h_q_base + (r0 % pack_gqa), q_seq1 = q_seq_start + (r1 /
        pack_gqa), h_q1 = h_q_base + (r1 % pack_gqa);
const float del0 = (q_seq0 < S) ? Delta[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q0) * s_lh + q_seq0] :
        0.0f, del1 = (q_seq1 < S) ? Delta[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q1) * s_lh + q_seq1]
        : 0.0f;
const float* s_buf = reinterpret_cast<const float*>(smem + 24u * SLAB_BYTES);
pack_ds_from_smem_to_rs16(s_buf + 4096, s_buf, del0, del1, lwg, ds_reg);
if (!k_eq_v) {
    const __nv_bfloat16* k_head = K + static_cast<int64_t>(b) * s_kb + static_cast<int64_t>(hkv) * s_kh;
#pragma unroll 1
for (int sl = 0; sl < 8; ++sl) {
    cp_async_load_slab_seq_512(sb_u32 + static_cast<uint32_t>(16 + sl) * SLAB_BYTES, k_head, s_km, kv_n, S, sl * 64,
            threadIdx.x);
}
cp_async_commit();
cp_async_wait_0();
__syncthreads();
}
const uint32_t kv_wg = sb_u32 + 16u * SLAB_BYTES + static_cast<uint32_t>(wg_id * 2) * SLAB_BYTES;
wgmma_fence();
wgmma_slab_pv_rs_nofence(dq0, ds_reg, kv_wg);
wgmma_slab_pv_rs_nofence(dq1, ds_reg, kv_wg + SLAB_BYTES);
wgmma_commit_group();
wgmma_wait_group_0();
__syncthreads();
}
}
const int tid = threadIdx.x, wg_id = tid >> 7, lwg = tid & 127;
__nv_bfloat16* dq_batch = dQ + static_cast<int64_t>(b) * s_dqb;
epilogue_store_4wg_gqa_stg128(smem, dq_batch, s_dqh, s_dqm, h_q_base, pack_gqa, q_seq_start, S, 0,  128, dq0, 1.0f,
        1.0f, wg_id, lwg, tid);
epilogue_store_4wg_gqa_stg128(smem, dq_batch, s_dqh, s_dqm, h_q_base, pack_gqa, q_seq_start, S, 64, 128, dq1, 1.0f,
        1.0f, wg_id, lwg, tid);
}
__global__ void __launch_bounds__(512, 1) gemma4_hd512_bwd_dkv_kernel(const __nv_bfloat16* __restrict__ Q, const
        __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V, const __nv_bfloat16* __restrict__ dO, const
        float* __restrict__ LSE, const float* __restrict__ Delta, __nv_bfloat16* __restrict__ dK, __nv_bfloat16*
        __restrict__ dV, int64_t s_qb, int64_t s_qh, int64_t s_qm, int64_t s_kb, int64_t s_kh, int64_t s_km, int64_t
        s_vb, int64_t s_vh, int64_t s_vm, int64_t s_dob, int64_t s_doh, int64_t s_dom, int64_t s_lb, int64_t s_lh,
        int64_t s_dkb, int64_t s_dkh, int64_t s_dkm, int64_t s_dvb, int64_t s_dvh, int64_t s_dvm, int H_out, int
        gqa_group, int gqa_loop, int S, bool causal, bool k_eq_v, bool fuse_dkv, float sm_scale) {
extern __shared__ __align__(1024) uint8_t smem_raw[];
const uint32_t smem_raw_u32 = smem_ptr_to_u32(smem_raw);
const uint32_t align_delta = ((smem_raw_u32 + 1023u) & ~1023u) - smem_raw_u32;
uint8_t* smem = smem_raw + align_delta;
const uint32_t sb_u32 = smem_raw_u32 + align_delta;
const int kv_n = static_cast<int>(blockIdx.x) * 64, b_hout = static_cast<int>(blockIdx.y), b = b_hout / H_out, h_out =
        b_hout - b * H_out, hkv = (gqa_loop == 1) ? (h_out / gqa_group) : h_out, h_q_start = (gqa_loop == 1) ? h_out :
        (hkv * gqa_group), z_half = static_cast<int>(blockIdx.z);
{
const __nv_bfloat16* k_head = K + static_cast<int64_t>(b) * s_kb + static_cast<int64_t>(hkv) * s_kh;
const __nv_bfloat16* v_head = k_eq_v ? k_head : (V + static_cast<int64_t>(b) * s_vb + static_cast<int64_t>(hkv) *
        s_vh);
#pragma unroll 1
for (int sl = 0; sl < 8; ++sl) {
    cp_async_load_slab_seq_512(sb_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, k_head, s_km, kv_n, S, sl * 64,
            threadIdx.x);
    if (!k_eq_v) {
        cp_async_load_slab_seq_512(sb_u32 + static_cast<uint32_t>(8 + sl) * SLAB_BYTES, v_head, s_vm, kv_n, S, sl * 64,
                threadIdx.x);
    }
}
cp_async_commit();
}
float dk[32], dv[32];
#pragma unroll
for (int i = 0; i < 32; ++i) {
    dk[i] = 0.0f;
    dv[i] = 0.0f;
}
cp_async_wait_0();
__syncthreads();
const int q_start_blk = causal ? static_cast<int>(blockIdx.x) : 0, num_q_blocks = (S + 63) / 64;
const float sm_scale_log2 = sm_scale * LOG2E_F;
for (int g = 0; g < gqa_loop; ++g) {
    const int hq = h_q_start + g;
    if (q_start_blk < num_q_blocks) {
        const uint32_t qa0 = sb_u32 + ((q_start_blk & 1) ? 20u : 16u) * SLAB_BYTES;
        const __nv_bfloat16* q_head = Q + static_cast<int64_t>(b) * s_qb + static_cast<int64_t>(hq) * s_qh;
#pragma unroll 1
for (int sl = 0; sl < 4; ++sl) {
    cp_async_load_slab_seq_512(qa0 + static_cast<uint32_t>(sl) * SLAB_BYTES, q_head, s_qm, q_start_blk * 64, S, sl *
            64, threadIdx.x);
}
cp_async_commit();
}
for (int mb = q_start_blk; mb < num_q_blocks; ++mb) {
const int q_m = mb * 64;
const uint32_t qa = sb_u32 + ((mb & 1) ? 20u : 16u) * SLAB_BYTES, qb = sb_u32 + ((mb & 1) ? 16u : 20u) * SLAB_BYTES;
{
    const __nv_bfloat16* q_head = Q + static_cast<int64_t>(b) * s_qb + static_cast<int64_t>(hq) * s_qh;
#pragma unroll 1
for (int sl = 0; sl < 4; ++sl) {
    cp_async_load_slab_seq_512(qb + static_cast<uint32_t>(sl) * SLAB_BYTES, q_head, s_qm, q_m, S, 256 + sl * 64,
            threadIdx.x);
}
cp_async_commit();
cp_async_wait_1();
__syncthreads();
}
{
float acc[32];
const int wg_id = threadIdx.x >> 7, lwg = threadIdx.x & 127;
const uint32_t wg_sl = static_cast<uint32_t>(wg_id) * SLAB_BYTES;
wgmma_fence();
wgmma_slab_qk_ss_nofence<true>(acc, qa + wg_sl, sb_u32 + wg_sl);
wgmma_commit_group();
wgmma_wait_group_0();
__syncthreads();
{
    const __nv_bfloat16* do_head = dO + static_cast<int64_t>(b) * s_dob + static_cast<int64_t>(hq) * s_doh;
#pragma unroll 1
for (int sl = 0; sl < 4; ++sl) {
    cp_async_load_slab_seq_512(qa + static_cast<uint32_t>(sl) * SLAB_BYTES, do_head, s_dom, q_m, S, sl * 64,
            threadIdx.x);
}
cp_async_commit();
cp_async_wait_1();
__syncthreads();
}
wgmma_fence();
wgmma_slab_qk_ss_nofence<false>(acc, qb + wg_sl, sb_u32 + 4u * SLAB_BYTES + wg_sl);
wgmma_commit_group();
wgmma_wait_group_0();
__syncthreads();
reduce_4wg_s32_to_sbuf1(acc, reinterpret_cast<float*>(smem + 24u * SLAB_BYTES), wg_id, lwg);
}
{
const __nv_bfloat16* do_head = dO + static_cast<int64_t>(b) * s_dob + static_cast<int64_t>(hq) * s_doh;
#pragma unroll 1
for (int sl = 0; sl < 4; ++sl) {
    cp_async_load_slab_seq_512(qb + static_cast<uint32_t>(sl) * SLAB_BYTES, do_head, s_dom, q_m, S, 256 + sl * 64,
            threadIdx.x);
}
cp_async_commit();
}
{
const int wg_id = threadIdx.x >> 7, lwg = threadIdx.x & 127, r0 = 16 * (lwg >> 5) + ((lwg & 31) >> 2), r1 = r0 + 8, tig
        = lwg & 3, m0 = q_m + r0, m1 = q_m + r1, nb0 = wg_id * 2;
const float* lse_head = LSE + static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(hq) * s_lh;
const float lse0 = (m0 < S) ? lse_head[m0] : NEG_LARGE, lse1 = (m1 < S) ? lse_head[m1] : NEG_LARGE;
const bool need_mask = (q_m + 64 > S) || (kv_n + 64 > S) || (causal && (q_m == kv_n));
const float* s_buf = reinterpret_cast<const float*>(smem + 24u * SLAB_BYTES);
float* w_buf = reinterpret_cast<float*>(smem + 24u * SLAB_BYTES) + 4096;
uint8_t* p_ptr = smem + 24u * SLAB_BYTES;
auto comp_p = [&](int k, uint32_t& out0, uint32_t& out1) {
    const int nb = nb0 + k, n0 = kv_n + 8 * nb + 2 * tig, n1 = n0 + 1;
    const bool v00 = !need_mask || ((m0 < S) && (n0 < S) && (!causal || m0 >= n0)), v01 = !need_mask || ((m0 < S) && (
            n1 < S) && (!causal || m0 >= n1)), v10 = !need_mask || ((m1 < S) && (n0 < S) && (!causal || m1 >= n0)), v11
            = !need_mask || ((m1 < S) && (n1 < S) && (!causal || m1 >= n1));
    float p00 = v00 ? ptx_exp2(s_buf[(4 * nb + 0) * 128 + lwg] * sm_scale_log2 - lse0) : 0.0f, p01 = v01 ? ptx_exp2(
            s_buf[(4 * nb + 1) * 128 + lwg] * sm_scale_log2 - lse0) : 0.0f, p10 = v10 ? ptx_exp2(s_buf[(4 * nb + 2) *
            128 + lwg] * sm_scale_log2 - lse1) : 0.0f, p11 = v11 ? ptx_exp2(s_buf[(4 * nb + 3) * 128 + lwg] *
            sm_scale_log2 - lse1) : 0.0f;
    w_buf[(4 * nb + 0) * 128 + lwg] = p00 * sm_scale;
    w_buf[(4 * nb + 1) * 128 + lwg] = p01 * sm_scale;
    w_buf[(4 * nb + 2) * 128 + lwg] = p10 * sm_scale;
    w_buf[(4 * nb + 3) * 128 + lwg] = p11 * sm_scale;
    out0 = pack_bf162_rn(p00, p01);
    out1 = pack_bf162_rn(p10, p11);
};
uint32_t a0, a1, b0, b1;
comp_p(0, a0, b0);
comp_p(1, a1, b1);
__syncthreads();
auto st_p = [&](int k, uint32_t v0, uint32_t v1) {
    const int nb = nb0 + k;
    *reinterpret_cast<uint32_t*>(p_ptr + r0 * 128 + (nb ^ (r0 & 7)) * 16 + tig * 4) = v0;
    *reinterpret_cast<uint32_t*>(p_ptr + r1 * 128 + (nb ^ (r1 & 7)) * 16 + tig * 4) = v1;
};
st_p(0, a0, b0);
st_p(1, a1, b1);
}
cp_async_wait_1();
__syncthreads();
fence_proxy_async_shared();
{
float acc[32];
const int wg_id = threadIdx.x >> 7, lwg = threadIdx.x & 127;
const uint32_t wg_sl = static_cast<uint32_t>(wg_id) * SLAB_BYTES, v_off = k_eq_v ? 0u : (8u * SLAB_BYTES), p_u32 =
        sb_u32 + 24u * SLAB_BYTES;
wgmma_fence();
wgmma_slab_qk_ss_nofence<true>(acc, qa + wg_sl, sb_u32 + v_off + wg_sl);
if (z_half == 0) {
    wgmma_slab_pt_do_ss_nofence(dv, p_u32, qa + wg_sl);
}
wgmma_commit_group();
wgmma_wait_group_0();
__syncthreads();
{
    const __nv_bfloat16* q_head = Q + static_cast<int64_t>(b) * s_qb + static_cast<int64_t>(hq) * s_qh;
#pragma unroll 1
for (int sl = 0; sl < 4; ++sl) {
    cp_async_load_slab_seq_512(qa + static_cast<uint32_t>(sl) * SLAB_BYTES, q_head, s_qm, q_m, S, z_half * 256 + sl *
            64, threadIdx.x);
}
cp_async_commit();
cp_async_wait_1();
__syncthreads();
}
wgmma_fence();
wgmma_slab_qk_ss_nofence<false>(acc, qb + wg_sl, sb_u32 + v_off + 4u * SLAB_BYTES + wg_sl);
if (z_half == 1) {
wgmma_slab_pt_do_ss_nofence(dv, p_u32, qb + wg_sl);
}
wgmma_commit_group();
wgmma_wait_group_0();
__syncthreads();
reduce_4wg_s32_to_sbuf1(acc, reinterpret_cast<float*>(smem + 24u * SLAB_BYTES), wg_id, lwg);
}
if (mb + 1 < num_q_blocks) {
const __nv_bfloat16* q_head = Q + static_cast<int64_t>(b) * s_qb + static_cast<int64_t>(hq) * s_qh;
#pragma unroll 1
for (int sl = 0; sl < 4; ++sl) {
    cp_async_load_slab_seq_512(qb + static_cast<uint32_t>(sl) * SLAB_BYTES, q_head, s_qm, (mb + 1) * 64, S, sl * 64,
            threadIdx.x);
}
cp_async_commit();
}
{
const int wg_id = threadIdx.x >> 7, lwg = threadIdx.x & 127, r0 = 16 * (lwg >> 5) + ((lwg & 31) >> 2), r1 = r0 + 8, tig
        = lwg & 3, m0 = q_m + r0, m1 = q_m + r1, nb0 = wg_id * 2;
const float* del_head = Delta + static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(hq) * s_lh;
const float del0 = (m0 < S) ? del_head[m0] : 0.0f, del1 = (m1 < S) ? del_head[m1] : 0.0f;
const float* s_buf = reinterpret_cast<const float*>(smem + 24u * SLAB_BYTES);
const float* w_buf = s_buf + 4096;
uint8_t* p_ptr = smem + 24u * SLAB_BYTES;
auto comp_ds = [&](int k, uint32_t& out0, uint32_t& out1) {
    const int nb = nb0 + k;
    out0 = pack_bf162_rn(w_buf[(4 * nb + 0) * 128 + lwg] * (s_buf[(4 * nb + 0) * 128 + lwg] - del0), w_buf[(4 * nb + 1)
            * 128 + lwg] * (s_buf[(4 * nb + 1) * 128 + lwg] - del0));
    out1 = pack_bf162_rn(w_buf[(4 * nb + 2) * 128 + lwg] * (s_buf[(4 * nb + 2) * 128 + lwg] - del1), w_buf[(4 * nb + 3)
            * 128 + lwg] * (s_buf[(4 * nb + 3) * 128 + lwg] - del1));
};
uint32_t a0, a1, b0, b1;
comp_ds(0, a0, b0);
comp_ds(1, a1, b1);
__syncthreads();
auto st_p = [&](int k, uint32_t v0, uint32_t v1) {
    const int nb = nb0 + k;
    *reinterpret_cast<uint32_t*>(p_ptr + r0 * 128 + (nb ^ (r0 & 7)) * 16 + tig * 4) = v0;
    *reinterpret_cast<uint32_t*>(p_ptr + r1 * 128 + (nb ^ (r1 & 7)) * 16 + tig * 4) = v1;
};
st_p(0, a0, b0);
st_p(1, a1, b1);
}
if (mb + 1 < num_q_blocks) {
cp_async_wait_1();
}
else {
cp_async_wait_0();
}
__syncthreads();
fence_proxy_async_shared();
wgmma_fence();
wgmma_slab_pt_do_ss_nofence(dk, sb_u32 + 24u * SLAB_BYTES, qa + static_cast<uint32_t>(threadIdx.x >> 7) * SLAB_BYTES);
wgmma_commit_group();
wgmma_wait_group_0();
__syncthreads();
}
}
if (fuse_dkv) {
#pragma unroll
for (int i = 0; i < 32; ++i) {
    dk[i] += dv[i];
}
}
const int tid = threadIdx.x, wg_id = tid >> 7, lwg = tid & 127, d_half_base = z_half * 256;
__nv_bfloat16* dk_head = dK + static_cast<int64_t>(b) * s_dkb + static_cast<int64_t>(h_out) * s_dkh;
epilogue_store_4wg_seq_stg128(smem, dk_head, s_dkm, kv_n, S, dk, wg_id, lwg, tid, d_half_base);
if (!fuse_dkv) {
__nv_bfloat16* dv_head = dV + static_cast<int64_t>(b) * s_dvb + static_cast<int64_t>(h_out) * s_dvh;
epilogue_store_4wg_seq_stg128(smem, dv_head, s_dvm, kv_n, S, dv, wg_id, lwg, tid, d_half_base);
}
}
__global__ void __launch_bounds__(256, 1) gemma4_swa256_fwd_kernel(const __nv_bfloat16* __restrict__ Q, const
        __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V, const float* __restrict__ s_aux,
        __nv_bfloat16* __restrict__ O, float* __restrict__ LSE, int64_t s_qb, int64_t s_qh, int64_t s_qm, int64_t s_kb,
        int64_t s_kh, int64_t s_km, int64_t s_vb, int64_t s_vh, int64_t s_vm, int64_t s_ob, int64_t s_oh, int64_t s_om,
        int64_t s_lb, int64_t s_lh, int H_kv, int gqa_group, int pack_gqa, int S, int win_span, bool causal, bool
        has_softcap, bool has_sink, bool k_eq_v, float sm_scale, float softcap, float inv_softcap) {
const bool has_window = (win_span >= 0);
extern __shared__ __align__(1024) uint8_t smem_raw[];
const uint32_t smem_raw_u32 = smem_ptr_to_u32(smem_raw);
const uint32_t align_delta = ((smem_raw_u32 + 1023u) & ~1023u) - smem_raw_u32;
uint8_t* smem = smem_raw + align_delta;
const uint32_t smem_base_u32 = smem_raw_u32 + align_delta;
const uint32_t q_smem_u32 = smem_base_u32;
const uint32_t kv_stage0_u32 = q_smem_u32 + 4u * SLAB_BYTES;
const uint32_t kv_stage1_u32 = kv_stage0_u32 + 4u * SLAB_BYTES;
const uint32_t p_smem_u32 = smem_base_u32 + 12u * SLAB_BYTES;
float* s_buf = reinterpret_cast<float*>(smem + 12u * SLAB_BYTES);
uint8_t* p_smem_ptr = reinterpret_cast<uint8_t*>(s_buf);
float* smem_red = reinterpret_cast<float*>(smem + 12u * SLAB_BYTES + 16384u);
const int tid = threadIdx.x;
const int wg_id = tid >> 7;
const int lane_in_wg = tid & 127;
const int warp_id = lane_in_wg >> 5;
const int lane_id = lane_in_wg & 31;
const int group_id = lane_id >> 2;
const int tid_in_group = lane_id & 3;
const int r0 = 16 * warp_id + group_id;
const int r1 = r0 + 8;
const int block_seq_m = 64 / pack_gqa;
const int groups_per_kv = gqa_group / pack_gqa;
const int q_block_idx = causal ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) : static_cast<int>(
        blockIdx.x);
const int q_seq_start = q_block_idx * block_seq_m;
const int b_hk_g = blockIdx.y;
const int subgrp = b_hk_g % groups_per_kv;
const int b_hkv = b_hk_g / groups_per_kv;
const int hkv = b_hkv % H_kv;
const int b = b_hkv / H_kv;
const int h_q_base = hkv * gqa_group + subgrp * pack_gqa;
const __nv_bfloat16* q_batch = Q + static_cast<int64_t>(b) * s_qb;
const __nv_bfloat16* k_head = K + static_cast<int64_t>(b) * s_kb + static_cast<int64_t>(hkv) * s_kh;
const __nv_bfloat16* v_head = k_eq_v ? k_head : (V + static_cast<int64_t>(b) * s_vb + static_cast<int64_t>(hkv) *
        s_vh);
__nv_bfloat16* o_batch = O + static_cast<int64_t>(b) * s_ob;
#pragma unroll 1
for (int sl = 0; sl < 4; ++sl) {
    cp_async_load_slab_gqa_packed(q_smem_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, q_batch, s_qh, s_qm, h_q_base,
            pack_gqa, q_seq_start, S, sl * 64, tid);
}
cp_async_commit();
float o_a[32], o_b[32];
#pragma unroll
for (int i = 0; i < 32; ++i) {
    o_a[i] = 0.0f;
    o_b[i] = 0.0f;
}
const int q_seq0 = q_seq_start + (r0 / pack_gqa);
const int h_q0 = h_q_base + (r0 % pack_gqa);
const int q_seq1 = q_seq_start + (r1 / pack_gqa);
const int h_q1 = h_q_base + (r1 % pack_gqa);
float m0 = has_sink ? (s_aux[h_q0] * LOG2E_F) : NEG_LARGE;
float m1 = has_sink ? (s_aux[h_q1] * LOG2E_F) : NEG_LARGE;
float l0 = has_sink ? 1.0f : 0.0f;
float l1 = has_sink ? 1.0f : 0.0f;
const int q_seq_max = min(S - 1, q_seq_start + block_seq_m - 1);
const int kv_start_seq = has_window ? max(0, q_seq_start - win_span) : 0;
const int kv_start_blk = kv_start_seq / 64;
const int kv_end_seq = causal ? min(S, q_seq_max + 1) : S;
const int kv_end_blk = (kv_end_seq + 63) / 64;
cp_async_wait_0();
__syncthreads();
if (kv_start_blk < kv_end_blk) {
#pragma unroll 1
for (int sl = 0; sl < 4; ++sl) {
    cp_async_load_slab_seq(kv_stage0_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, k_head, s_km, kv_start_blk * 64, S,
            sl * 64, tid);
}
cp_async_commit();
}
const float sm_scale_log2 = sm_scale * LOG2E_F;
const float softcap_log2 = softcap * LOG2E_F;
const uint32_t wg_2sl_off = static_cast<uint32_t>(wg_id * 2) * SLAB_BYTES;
for (int j = kv_start_blk; j < kv_end_blk; ++j) {
const int kv_n = j * 64;
const int iter = j - kv_start_blk;
const uint32_t k_buf = k_eq_v ? ((iter & 1) ? kv_stage1_u32 : kv_stage0_u32) : kv_stage0_u32;
const uint32_t v_buf = k_eq_v ? k_buf : kv_stage1_u32;
if (!k_eq_v) {
#pragma unroll 1
for (int sl = 0; sl < 4; ++sl) {
    cp_async_load_slab_seq(kv_stage1_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, v_head, s_vm, kv_n, S, sl * 64,
            tid);
}
cp_async_commit();
cp_async_wait_1();
}
else {
if (j + 1 < kv_end_blk) {
    const uint32_t nxt_buf = (iter & 1) ? kv_stage0_u32 : kv_stage1_u32;
#pragma unroll 1
for (int sl = 0; sl < 4; ++sl) {
    cp_async_load_slab_seq(nxt_buf + static_cast<uint32_t>(sl) * SLAB_BYTES, k_head, s_km, (j + 1) * 64, S, sl * 64,
            tid);
}
cp_async_commit();
cp_async_wait_1();
}
else {
cp_async_wait_0();
}
}
__syncthreads();
float s_reg[32];
wgmma_fence();
wgmma_slab_qk_ss_nofence<true>(s_reg, q_smem_u32 + wg_2sl_off, k_buf + wg_2sl_off);
wgmma_slab_qk_ss_nofence<false>(s_reg, q_smem_u32 + wg_2sl_off + SLAB_BYTES, k_buf + wg_2sl_off + SLAB_BYTES);
wgmma_commit_group();
wgmma_wait_group_0();
__syncthreads();
reduce_2wg_s32_to_sbuf(s_reg, s_buf, wg_id, lane_in_wg);
const bool need_mask = (kv_n + 64 > S) || (q_seq_start + block_seq_m > S) || (causal && (kv_n + 63 > q_seq_start)) ||
        (has_window && (q_seq_max - kv_n > win_span));
const int nb_base = wg_id * 4;
float s_half_reg[16];
float row_max0 = NEG_LARGE;
float row_max1 = NEG_LARGE;
#pragma unroll
for (int k = 0; k < 4; ++k) {
    const int nb = nb_base + k;
    const int c0 = kv_n + 8 * nb + 2 * tid_in_group;
    const int c1 = c0 + 1;
    const bool v00 = !need_mask ? true : ((q_seq0 < S) && (c0 < S) && (!causal || c0 <= q_seq0) && (!has_window || (
            q_seq0 - c0 <= win_span)));
    const bool v01 = !need_mask ? true : ((q_seq0 < S) && (c1 < S) && (!causal || c1 <= q_seq0) && (!has_window || (
            q_seq0 - c1 <= win_span)));
    const bool v10 = !need_mask ? true : ((q_seq1 < S) && (c0 < S) && (!causal || c0 <= q_seq1) && (!has_window || (
            q_seq1 - c0 <= win_span)));
    const bool v11 = !need_mask ? true : ((q_seq1 < S) && (c1 < S) && (!causal || c1 <= q_seq1) && (!has_window || (
            q_seq1 - c1 <= win_span)));
    float x00 = v00 ? (s_buf[(4 * nb + 0) * 128 + lane_in_wg] * sm_scale_log2) : NEG_LARGE;
    float x01 = v01 ? (s_buf[(4 * nb + 1) * 128 + lane_in_wg] * sm_scale_log2) : NEG_LARGE;
    float x10 = v10 ? (s_buf[(4 * nb + 2) * 128 + lane_in_wg] * sm_scale_log2) : NEG_LARGE;
    float x11 = v11 ? (s_buf[(4 * nb + 3) * 128 + lane_in_wg] * sm_scale_log2) : NEG_LARGE;
    s_half_reg[4 * k + 0] = x00;
    s_half_reg[4 * k + 1] = x01;
    s_half_reg[4 * k + 2] = x10;
    s_half_reg[4 * k + 3] = x11;
    row_max0 = fmaxf(row_max0, fmaxf(x00, x01));
    row_max1 = fmaxf(row_max1, fmaxf(x10, x11));
}
row_max0 = row_reduce_max4(row_max0);
row_max1 = row_reduce_max4(row_max1);
if (tid_in_group == 0) {
    smem_red[wg_id * 64 + r0] = row_max0;
    smem_red[wg_id * 64 + r1] = row_max1;
}
__syncthreads();
row_max0 = fmaxf(smem_red[r0], smem_red[64 + r0]);
row_max1 = fmaxf(smem_red[r1], smem_red[64 + r1]);
const float m0_new = fmaxf(m0, row_max0);
const float m1_new = fmaxf(m1, row_max1);
const float alpha0 = (m0 > NEG_THRESH) ? ptx_exp2(m0 - m0_new) : 0.0f;
const float alpha1 = (m1 > NEG_THRESH) ? ptx_exp2(m1 - m1_new) : 0.0f;
#pragma unroll
for (int nb = 0; nb < 8; ++nb) {
    o_a[4 * nb + 0] *= alpha0;
    o_a[4 * nb + 1] *= alpha0;
    o_a[4 * nb + 2] *= alpha1;
    o_a[4 * nb + 3] *= alpha1;
    o_b[4 * nb + 0] *= alpha0;
    o_b[4 * nb + 1] *= alpha0;
    o_b[4 * nb + 2] *= alpha1;
    o_b[4 * nb + 3] *= alpha1;
}
float row_sum0 = 0.0f;
float row_sum1 = 0.0f;
#pragma unroll
for (int k = 0; k < 4; ++k) {
    const int nb = nb_base + k;
    float p00 = (s_half_reg[4 * k + 0] > NEG_THRESH) ? ptx_exp2(s_half_reg[4 * k + 0] - m0_new) : 0.0f;
    float p01 = (s_half_reg[4 * k + 1] > NEG_THRESH) ? ptx_exp2(s_half_reg[4 * k + 1] - m0_new) : 0.0f;
    float p10 = (s_half_reg[4 * k + 2] > NEG_THRESH) ? ptx_exp2(s_half_reg[4 * k + 2] - m1_new) : 0.0f;
    float p11 = (s_half_reg[4 * k + 3] > NEG_THRESH) ? ptx_exp2(s_half_reg[4 * k + 3] - m1_new) : 0.0f;
    row_sum0 += (p00 + p01);
    row_sum1 += (p10 + p11);
    const int csw0 = nb ^ (r0 & 7);
    const int csw1 = nb ^ (r1 & 7);
    *reinterpret_cast<uint32_t*>(p_smem_ptr + r0 * 128 + csw0 * 16 + tid_in_group * 4) = pack_bf162_rn(p00, p01);
    *reinterpret_cast<uint32_t*>(p_smem_ptr + r1 * 128 + csw1 * 16 + tid_in_group * 4) = pack_bf162_rn(p10, p11);
}
row_sum0 = row_reduce_sum4(row_sum0);
row_sum1 = row_reduce_sum4(row_sum1);
if (tid_in_group == 0) {
    smem_red[128 + wg_id * 64 + r0] = row_sum0;
    smem_red[128 + wg_id * 64 + r1] = row_sum1;
}
if (!k_eq_v) {
    if (j + 1 < kv_end_blk) {
#pragma unroll 1
for (int sl = 0; sl < 4; ++sl) {
    cp_async_load_slab_seq(kv_stage0_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, k_head, s_km, (j + 1) * 64, S, sl *
            64, tid);
}
cp_async_commit();
cp_async_wait_1();
}
else {
cp_async_wait_0();
}
}
__syncthreads();
fence_proxy_async_shared();
l0 = l0 * alpha0 + (smem_red[128 + r0] + smem_red[192 + r0]);
l1 = l1 * alpha1 + (smem_red[128 + r1] + smem_red[192 + r1]);
m0 = m0_new;
m1 = m1_new;
wgmma_fence();
wgmma_slab_pv_ss_nofence(o_a, p_smem_u32, v_buf + wg_2sl_off);
wgmma_slab_pv_ss_nofence(o_b, p_smem_u32, v_buf + wg_2sl_off + SLAB_BYTES);
wgmma_commit_group();
wgmma_wait_group_0();
__syncthreads();
}
const float inv_l0 = (l0 > 0.0f) ? ptx_rcp(l0) : 0.0f;
const float inv_l1 = (l1 > 0.0f) ? ptx_rcp(l1) : 0.0f;
epilogue_store_2wg_gqa_stg128(smem, o_batch, s_oh, s_om, h_q_base, pack_gqa, q_seq_start, S, 0,  128, o_a, inv_l0,
        inv_l1, wg_id, lane_in_wg, tid);
epilogue_store_2wg_gqa_stg128(smem, o_batch, s_oh, s_om, h_q_base, pack_gqa, q_seq_start, S, 64, 192, o_b, inv_l0,
        inv_l1, wg_id, lane_in_wg, tid);
if (wg_id == 0 && tid_in_group == 0) {
if (q_seq0 < S) {
LSE[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q0) * s_lh + q_seq0] = (l0 > 0.0f) ? (m0 + log2f(l0)) :
        NEG_LARGE;
}
if (q_seq1 < S) {
LSE[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q1) * s_lh + q_seq1] = (l1 > 0.0f) ? (m1 + log2f(l1)) :
        NEG_LARGE;
}
}
}
__global__ void __launch_bounds__(256, 1) gemma4_swa256_bwd_dq_kernel(const __nv_bfloat16* __restrict__ Q, const
        __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V, const __nv_bfloat16* __restrict__ dO, const
        float* __restrict__ LSE, const float* __restrict__ Delta, __nv_bfloat16* __restrict__ dQ, int64_t s_qb, int64_t
        s_qh, int64_t s_qm, int64_t s_kb, int64_t s_kh, int64_t s_km, int64_t s_vb, int64_t s_vh, int64_t s_vm, int64_t
        s_dob, int64_t s_doh, int64_t s_dom, int64_t s_lb, int64_t s_lh, int64_t s_dqb, int64_t s_dqh, int64_t s_dqm,
        int H_kv, int gqa_group, int pack_gqa, int S, int win_span, bool causal, bool has_softcap, bool k_eq_v, float
        sm_scale, float softcap, float inv_softcap) {
const bool has_window = (win_span >= 0);
extern __shared__ __align__(1024) uint8_t smem_raw[];
const uint32_t smem_raw_u32 = smem_ptr_to_u32(smem_raw);
const uint32_t align_delta = ((smem_raw_u32 + 1023u) & ~1023u) - smem_raw_u32;
uint8_t* smem = smem_raw + align_delta;
const uint32_t smem_base_u32 = smem_raw_u32 + align_delta;
const uint32_t q_smem_u32 = smem_base_u32;
const uint32_t do_smem_u32 = q_smem_u32 + 4u * SLAB_BYTES;
const uint32_t kv_stage0_u32 = do_smem_u32 + 4u * SLAB_BYTES;
const uint32_t kv_stage1_u32 = kv_stage0_u32 + 4u * SLAB_BYTES;
float* s_buf = reinterpret_cast<float*>(smem + 16u * SLAB_BYTES);
float* w_buf = s_buf + 32 * 128;
const int tid = threadIdx.x;
const int wg_id = tid >> 7;
const int lane_in_wg = tid & 127;
const int warp_id = lane_in_wg >> 5;
const int lane_id = lane_in_wg & 31;
const int group_id = lane_id >> 2;
const int tid_in_group = lane_id & 3;
const int r0 = 16 * warp_id + group_id;
const int r1 = r0 + 8;
const int block_seq_m = 64 / pack_gqa;
const int groups_per_kv = gqa_group / pack_gqa;
const int q_block_idx = causal ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) : static_cast<int>(
        blockIdx.x);
const int q_seq_start = q_block_idx * block_seq_m;
const int b_hk_g = blockIdx.y;
const int subgrp = b_hk_g % groups_per_kv;
const int b_hkv = b_hk_g / groups_per_kv;
const int hkv = b_hkv % H_kv;
const int b = b_hkv / H_kv;
const int h_q_base = hkv * gqa_group + subgrp * pack_gqa;
const __nv_bfloat16* q_batch = Q + static_cast<int64_t>(b) * s_qb;
const __nv_bfloat16* do_batch = dO + static_cast<int64_t>(b) * s_dob;
const __nv_bfloat16* k_head = K + static_cast<int64_t>(b) * s_kb + static_cast<int64_t>(hkv) * s_kh;
const __nv_bfloat16* v_head = k_eq_v ? k_head : (V + static_cast<int64_t>(b) * s_vb + static_cast<int64_t>(hkv) *
        s_vh);
__nv_bfloat16* dq_batch = dQ + static_cast<int64_t>(b) * s_dqb;
#pragma unroll 1
for (int sl = 0; sl < 4; ++sl) {
    cp_async_load_slab_gqa_packed(q_smem_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, q_batch, s_qh, s_qm, h_q_base,
            pack_gqa, q_seq_start, S, sl * 64, tid);
    cp_async_load_slab_gqa_packed(do_smem_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, do_batch, s_doh, s_dom,
            h_q_base, pack_gqa, q_seq_start, S, sl * 64, tid);
}
cp_async_commit();
const int q_seq0 = q_seq_start + (r0 / pack_gqa);
const int h_q0 = h_q_base + (r0 % pack_gqa);
const int q_seq1 = q_seq_start + (r1 / pack_gqa);
const int h_q1 = h_q_base + (r1 % pack_gqa);
const float lse0 = (q_seq0 < S) ? LSE[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q0) * s_lh + q_seq0] :
        NEG_LARGE;
const float lse1 = (q_seq1 < S) ? LSE[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q1) * s_lh + q_seq1] :
        NEG_LARGE;
const float del0 = (q_seq0 < S) ? Delta[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q0) * s_lh + q_seq0] :
        0.0f;
const float del1 = (q_seq1 < S) ? Delta[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q1) * s_lh + q_seq1] :
        0.0f;
float dq_a[32], dq_b[32];
#pragma unroll
for (int i = 0; i < 32; ++i) {
    dq_a[i] = 0.0f;
    dq_b[i] = 0.0f;
}
const int q_seq_max = min(S - 1, q_seq_start + block_seq_m - 1);
const int kv_start_seq = has_window ? max(0, q_seq_start - win_span) : 0;
const int kv_start_blk = kv_start_seq / 64;
const int kv_end_seq = causal ? min(S, q_seq_max + 1) : S;
const int kv_end_blk = (kv_end_seq + 63) / 64;
cp_async_wait_0();
__syncthreads();
if (kv_start_blk < kv_end_blk) {
#pragma unroll 1
for (int sl = 0; sl < 4; ++sl) {
    cp_async_load_slab_seq(kv_stage0_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, k_head, s_km, kv_start_blk * 64, S,
            sl * 64, tid);
}
cp_async_commit();
}
const float sm_scale_log2 = sm_scale * LOG2E_F;
const float softcap_log2 = softcap * LOG2E_F;
const uint32_t wg_2sl_off = static_cast<uint32_t>(wg_id * 2) * SLAB_BYTES;
for (int j = kv_start_blk; j < kv_end_blk; ++j) {
const int kv_n = j * 64;
const int iter = j - kv_start_blk;
const uint32_t k_buf = (iter & 1) ? kv_stage1_u32 : kv_stage0_u32;
const uint32_t v_buf = (iter & 1) ? kv_stage0_u32 : kv_stage1_u32;
if (!k_eq_v) {
#pragma unroll 1
for (int sl = 0; sl < 4; ++sl) {
    cp_async_load_slab_seq(v_buf + static_cast<uint32_t>(sl) * SLAB_BYTES, v_head, s_vm, kv_n, S, sl * 64, tid);
}
cp_async_commit();
cp_async_wait_1();
}
else {
if (j + 1 < kv_end_blk) {
#pragma unroll 1
for (int sl = 0; sl < 4; ++sl) {
    cp_async_load_slab_seq(v_buf + static_cast<uint32_t>(sl) * SLAB_BYTES, k_head, s_km, (j + 1) * 64, S, sl * 64,
            tid);
}
cp_async_commit();
cp_async_wait_1();
}
else {
cp_async_wait_0();
}
}
__syncthreads();
float acc[32];
wgmma_fence();
wgmma_slab_qk_ss_nofence<true>(acc, q_smem_u32 + wg_2sl_off, k_buf + wg_2sl_off);
wgmma_slab_qk_ss_nofence<false>(acc, q_smem_u32 + wg_2sl_off + SLAB_BYTES, k_buf + wg_2sl_off + SLAB_BYTES);
wgmma_commit_group();
wgmma_wait_group_0();
__syncthreads();
reduce_2wg_s32_to_sbuf(acc, s_buf, wg_id, lane_in_wg);
{
const int nb_base = wg_id * 4;
const bool need_mask = (kv_n + 64 > S) || (q_seq_start + block_seq_m > S) || (causal && (kv_n + 63 > q_seq_start)) ||
        (has_window && (q_seq_max - kv_n > win_span));
#pragma unroll 1
for (int k = 0; k < 4; ++k) {
    const int nb = nb_base + k;
    const int c0 = kv_n + 8 * nb + 2 * tid_in_group;
    const int c1 = c0 + 1;
    const bool v00 = !need_mask ? true : ((q_seq0 < S) && (c0 < S) && (!causal || c0 <= q_seq0) && (!has_window || (
            q_seq0 - c0 <= win_span)));
    const bool v01 = !need_mask ? true : ((q_seq0 < S) && (c1 < S) && (!causal || c1 <= q_seq0) && (!has_window || (
            q_seq0 - c1 <= win_span)));
    const bool v10 = !need_mask ? true : ((q_seq1 < S) && (c0 < S) && (!causal || c0 <= q_seq1) && (!has_window || (
            q_seq1 - c0 <= win_span)));
    const bool v11 = !need_mask ? true : ((q_seq1 < S) && (c1 < S) && (!causal || c1 <= q_seq1) && (!has_window || (
            q_seq1 - c1 <= win_span)));
    w_buf[(4 * nb + 0) * 128 + lane_in_wg] = (v00 ? ptx_exp2(s_buf[(4 * nb + 0) * 128 + lane_in_wg] * sm_scale_log2 -
            lse0) : 0.0f) * sm_scale;
    w_buf[(4 * nb + 1) * 128 + lane_in_wg] = (v01 ? ptx_exp2(s_buf[(4 * nb + 1) * 128 + lane_in_wg] * sm_scale_log2 -
            lse0) : 0.0f) * sm_scale;
    w_buf[(4 * nb + 2) * 128 + lane_in_wg] = (v10 ? ptx_exp2(s_buf[(4 * nb + 2) * 128 + lane_in_wg] * sm_scale_log2 -
            lse1) : 0.0f) * sm_scale;
    w_buf[(4 * nb + 3) * 128 + lane_in_wg] = (v11 ? ptx_exp2(s_buf[(4 * nb + 3) * 128 + lane_in_wg] * sm_scale_log2 -
            lse1) : 0.0f) * sm_scale;
}
}
if (!k_eq_v) {
cp_async_wait_0();
__syncthreads();
}
const uint32_t v_src = k_eq_v ? k_buf : v_buf;
wgmma_fence();
wgmma_slab_qk_ss_nofence<true>(acc, do_smem_u32 + wg_2sl_off, v_src + wg_2sl_off);
wgmma_slab_qk_ss_nofence<false>(acc, do_smem_u32 + wg_2sl_off + SLAB_BYTES, v_src + wg_2sl_off + SLAB_BYTES);
wgmma_commit_group();
wgmma_wait_group_0();
__syncthreads();
if (!k_eq_v && (j + 1 < kv_end_blk)) {
#pragma unroll 1
for (int sl = 0; sl < 4; ++sl) {
    cp_async_load_slab_seq(v_buf + static_cast<uint32_t>(sl) * SLAB_BYTES, k_head, s_km, (j + 1) * 64, S, sl * 64,
            tid);
}
cp_async_commit();
}
reduce_2wg_s32_to_sbuf(acc, s_buf, wg_id, lane_in_wg);
uint32_t ds_reg[16];
pack_ds_from_smem_to_rs16(w_buf, s_buf, del0, del1, lane_in_wg, ds_reg);
wgmma_fence();
wgmma_slab_pv_rs_nofence(dq_a, ds_reg, k_buf + wg_2sl_off);
wgmma_slab_pv_rs_nofence(dq_b, ds_reg, k_buf + wg_2sl_off + SLAB_BYTES);
wgmma_commit_group();
wgmma_wait_group_0();
__syncthreads();
}
epilogue_store_2wg_gqa_stg128(smem, dq_batch, s_dqh, s_dqm, h_q_base, pack_gqa, q_seq_start, S, 0,  128, dq_a, 1.0f,
        1.0f, wg_id, lane_in_wg, tid);
epilogue_store_2wg_gqa_stg128(smem, dq_batch, s_dqh, s_dqm, h_q_base, pack_gqa, q_seq_start, S, 64, 192, dq_b, 1.0f,
        1.0f, wg_id, lane_in_wg, tid);
}
__global__ void __launch_bounds__(512, 1) gemma4_swa256_bwd_dkv_kernel(const __nv_bfloat16* __restrict__ Q, const
        __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V, const __nv_bfloat16* __restrict__ dO, const
        float* __restrict__ LSE, const float* __restrict__ Delta, __nv_bfloat16* __restrict__ dK, __nv_bfloat16*
        __restrict__ dV, int64_t s_qb, int64_t s_qh, int64_t s_qm, int64_t s_kb, int64_t s_kh, int64_t s_km, int64_t
        s_vb, int64_t s_vh, int64_t s_vm, int64_t s_dob, int64_t s_doh, int64_t s_dom, int64_t s_lb, int64_t s_lh,
        int64_t s_dkb, int64_t s_dkh, int64_t s_dkm, int64_t s_dvb, int64_t s_dvh, int64_t s_dvm, int H_out, int
        gqa_group, int gqa_loop, int S, int win_span, bool causal, bool k_eq_v, bool fuse_dkv, float sm_scale) {
const bool has_window = (win_span >= 0);
extern __shared__ __align__(1024) uint8_t smem_raw[];
const uint32_t smem_raw_u32 = smem_ptr_to_u32(smem_raw);
const uint32_t align_delta = ((smem_raw_u32 + 1023u) & ~1023u) - smem_raw_u32;
uint8_t* smem = smem_raw + align_delta;
const uint32_t sb_u32 = smem_raw_u32 + align_delta;
const int kv_block_idx = static_cast<int>(blockIdx.x), kv_n = kv_block_idx * 64, b_hout = static_cast<int>(blockIdx.y),
        b = b_hout / H_out, h_out = b_hout - b * H_out, hkv = (gqa_loop == 1) ? (h_out / gqa_group) : h_out, h_q_start
        = (gqa_loop == 1) ? h_out : (hkv * gqa_group);
{
const int tid = threadIdx.x;
const __nv_bfloat16* k_head = K + static_cast<int64_t>(b) * s_kb + static_cast<int64_t>(hkv) * s_kh;
const __nv_bfloat16* v_head = k_eq_v ? k_head : (V + static_cast<int64_t>(b) * s_vb + static_cast<int64_t>(hkv) *
        s_vh);
#pragma unroll 1
for (int sl = 0; sl < 4; ++sl) {
    cp_async_load_slab_seq_512(sb_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, k_head, s_km, kv_n, S, sl * 64, tid);
    if (!k_eq_v) {
        cp_async_load_slab_seq_512(sb_u32 + static_cast<uint32_t>(4 + sl) * SLAB_BYTES, v_head, s_vm, kv_n, S, sl * 64,
                tid);
    }
}
cp_async_commit();
}
float dk[32], dv[32];
#pragma unroll
for (int i = 0; i < 32; ++i) {
    dk[i] = 0.0f;
    dv[i] = 0.0f;
}
cp_async_wait_0();
__syncthreads();
const int q_start_blk = causal ? kv_block_idx : 0, q_end_seq = has_window ? min(S, kv_n + 63 + win_span + 1) : S,
        q_end_blk = (q_end_seq + 63) / 64;
const float sm_scale_log2 = sm_scale * LOG2E_F;
for (int g = 0; g < gqa_loop; ++g) {
    const int hq = h_q_start + g;
    if (q_start_blk < q_end_blk) {
        const __nv_bfloat16* q_head = Q + static_cast<int64_t>(b) * s_qb + static_cast<int64_t>(hq) * s_qh;
#pragma unroll 1
for (int sl = 0; sl < 4; ++sl) {
    cp_async_load_slab_seq_512(sb_u32 + static_cast<uint32_t>(8 + sl) * SLAB_BYTES, q_head, s_qm, q_start_blk * 64, S,
            sl * 64, threadIdx.x);
}
cp_async_commit();
}
for (int mb = q_start_blk; mb < q_end_blk; ++mb) {
const int q_m = mb * 64, iter = mb - q_start_blk;
const uint32_t q_cur = sb_u32 + ((iter & 1) ? 12u : 8u) * SLAB_BYTES;
{
    const __nv_bfloat16* do_head = dO + static_cast<int64_t>(b) * s_dob + static_cast<int64_t>(hq) * s_doh;
#pragma unroll 1
for (int sl = 0; sl < 4; ++sl) {
    cp_async_load_slab_seq_512(sb_u32 + static_cast<uint32_t>(16 + sl) * SLAB_BYTES, do_head, s_dom, q_m, S, sl * 64,
            threadIdx.x);
}
cp_async_commit();
cp_async_wait_1();
__syncthreads();
}
{
float acc[32];
const int wg_id = threadIdx.x >> 7, lane_in_wg = threadIdx.x & 127;
const uint32_t wg_sl = static_cast<uint32_t>(wg_id) * SLAB_BYTES;
float* s_buf0 = reinterpret_cast<float*>(smem + 21u * SLAB_BYTES);
wgmma_fence();
wgmma_slab_qk_ss_nofence<true>(acc, q_cur + wg_sl, sb_u32 + wg_sl);
wgmma_commit_group();
wgmma_wait_group_0();
reduce_4wg_s32_to_sbuf2(acc, s_buf0, s_buf0 + 4096, wg_id, lane_in_wg);
}
{
const int wg_id = threadIdx.x >> 7, lane_in_wg = threadIdx.x & 127, r0 = 16 * (lane_in_wg >> 5) + ((lane_in_wg & 31) >>
        2), r1 = r0 + 8, tig = lane_in_wg & 3, m0 = q_m + r0, m1 = q_m + r1, nb_base = wg_id * 2;
const float* lse_head = LSE + static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(hq) * s_lh;
const float lse0 = (m0 < S) ? lse_head[m0] : NEG_LARGE, lse1 = (m1 < S) ? lse_head[m1] : NEG_LARGE;
const bool need_mask = (q_m + 64 > S) || (kv_n + 64 > S) || (causal && (q_m == kv_n)) || (has_window && (q_m + 63 -
        kv_n > win_span));
uint8_t* p_ptr = smem + 20u * SLAB_BYTES;
const float* s_buf0 = reinterpret_cast<const float*>(smem + 21u * SLAB_BYTES);
const float* s_buf1 = s_buf0 + 4096;
float* w_buf = reinterpret_cast<float*>(smem + 21u * SLAB_BYTES) + 8192;
#pragma unroll
for (int k = 0; k < 2; ++k) {
    const int nb = nb_base + k, n0 = kv_n + 8 * nb + 2 * tig, n1 = n0 + 1;
    const bool v00 = !need_mask || ((m0 < S) && (n0 < S) && (!causal || m0 >= n0) && (!has_window || (m0 - n0 <=
            win_span))), v01 = !need_mask || ((m0 < S) && (n1 < S) && (!causal || m0 >= n1) && (!has_window || (m0 - n1
            <= win_span))), v10 = !need_mask || ((m1 < S) && (n0 < S) && (!causal || m1 >= n0) && (!has_window || (m1 -
            n0 <= win_span))), v11 = !need_mask || ((m1 < S) && (n1 < S) && (!causal || m1 >= n1) && (!has_window || (
            m1 - n1 <= win_span)));
    const int i0 = (4 * nb + 0) * 128 + lane_in_wg, i1 = i0 + 128, i2 = i0 + 256, i3 = i0 + 384;
    float p00 = v00 ? ptx_exp2((s_buf0[i0] + s_buf1[i0]) * sm_scale_log2 - lse0) : 0.0f, p01 = v01 ? ptx_exp2((
            s_buf0[i1] + s_buf1[i1]) * sm_scale_log2 - lse0) : 0.0f, p10 = v10 ? ptx_exp2((s_buf0[i2] + s_buf1[i2]) *
            sm_scale_log2 - lse1) : 0.0f, p11 = v11 ? ptx_exp2((s_buf0[i3] + s_buf1[i3]) * sm_scale_log2 - lse1) :
            0.0f;
    w_buf[i0] = p00 * sm_scale;
    w_buf[i1] = p01 * sm_scale;
    w_buf[i2] = p10 * sm_scale;
    w_buf[i3] = p11 * sm_scale;
    *reinterpret_cast<uint32_t*>(p_ptr + r0 * 128 + (nb ^ (r0 & 7)) * 16 + tig * 4) = pack_bf162_rn(p00, p01);
    *reinterpret_cast<uint32_t*>(p_ptr + r1 * 128 + (nb ^ (r1 & 7)) * 16 + tig * 4) = pack_bf162_rn(p10, p11);
}
}
cp_async_wait_0();
__syncthreads();
fence_proxy_async_shared();
{
float acc[32];
const int wg_id = threadIdx.x >> 7, lane_in_wg = threadIdx.x & 127;
const uint32_t wg_sl = static_cast<uint32_t>(wg_id) * SLAB_BYTES, do_u32 = sb_u32 + 16u * SLAB_BYTES + wg_sl, v_u32 =
        (k_eq_v ? sb_u32 : (sb_u32 + 4u * SLAB_BYTES)) + wg_sl, p_u32 = sb_u32 + 20u * SLAB_BYTES;
float* s_buf0 = reinterpret_cast<float*>(smem + 21u * SLAB_BYTES);
wgmma_fence();
wgmma_slab_qk_ss_nofence<true>(acc, do_u32, v_u32);
wgmma_slab_pt_do_ss_nofence(dv, p_u32, do_u32);
wgmma_commit_group();
wgmma_wait_group_0();
reduce_4wg_s32_to_sbuf2(acc, s_buf0, s_buf0 + 4096, wg_id, lane_in_wg);
}
{
const int wg_id = threadIdx.x >> 7, lane_in_wg = threadIdx.x & 127, r0 = 16 * (lane_in_wg >> 5) + ((lane_in_wg & 31) >>
        2), r1 = r0 + 8, tig = lane_in_wg & 3, m0 = q_m + r0, m1 = q_m + r1, nb_base = wg_id * 2;
const float* del_head = Delta + static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(hq) * s_lh;
const float del0 = (m0 < S) ? del_head[m0] : 0.0f, del1 = (m1 < S) ? del_head[m1] : 0.0f;
uint8_t* p_ptr = smem + 20u * SLAB_BYTES;
const float* s_buf0 = reinterpret_cast<const float*>(smem + 21u * SLAB_BYTES);
const float* s_buf1 = s_buf0 + 4096;
const float* w_buf = s_buf0 + 8192;
#pragma unroll
for (int k = 0; k < 2; ++k) {
    const int nb = nb_base + k, i0 = (4 * nb + 0) * 128 + lane_in_wg, i1 = i0 + 128, i2 = i0 + 256, i3 = i0 + 384;
    float ds00 = w_buf[i0] * ((s_buf0[i0] + s_buf1[i0]) - del0), ds01 = w_buf[i1] * ((s_buf0[i1] + s_buf1[i1]) - del0),
            ds10 = w_buf[i2] * ((s_buf0[i2] + s_buf1[i2]) - del1), ds11 = w_buf[i3] * ((s_buf0[i3] + s_buf1[i3]) -
            del1);
    *reinterpret_cast<uint32_t*>(p_ptr + r0 * 128 + (nb ^ (r0 & 7)) * 16 + tig * 4) = pack_bf162_rn(ds00, ds01);
    *reinterpret_cast<uint32_t*>(p_ptr + r1 * 128 + (nb ^ (r1 & 7)) * 16 + tig * 4) = pack_bf162_rn(ds10, ds11);
}
}
__syncthreads();
fence_proxy_async_shared();
wgmma_fence();
wgmma_slab_pt_do_ss_nofence(dk, sb_u32 + 20u * SLAB_BYTES, q_cur + static_cast<uint32_t>(threadIdx.x >> 7) *
        SLAB_BYTES);
wgmma_commit_group();
if (mb + 1 < q_end_blk) {
const uint32_t q_nxt = sb_u32 + ((iter & 1) ? 8u : 12u) * SLAB_BYTES;
const __nv_bfloat16* q_head = Q + static_cast<int64_t>(b) * s_qb + static_cast<int64_t>(hq) * s_qh;
#pragma unroll 1
for (int sl = 0; sl < 4; ++sl) {
    cp_async_load_slab_seq_512(q_nxt + static_cast<uint32_t>(sl) * SLAB_BYTES, q_head, s_qm, (mb + 1) * 64, S, sl * 64,
            threadIdx.x);
}
cp_async_commit();
}
wgmma_wait_group_0();
__syncthreads();
}
}
if (fuse_dkv) {
#pragma unroll
for (int i = 0; i < 32; ++i) {
    dk[i] += dv[i];
}
}
const int tid = threadIdx.x, wg_id = tid >> 7, lane_in_wg = tid & 127;
__nv_bfloat16* dk_head = dK + static_cast<int64_t>(b) * s_dkb + static_cast<int64_t>(h_out) * s_dkh;
epilogue_store_4wg_seq_stg128(smem, dk_head, s_dkm, kv_n, S, dk, wg_id, lane_in_wg, tid);
if (!fuse_dkv) {
__nv_bfloat16* dv_head = dV + static_cast<int64_t>(b) * s_dvb + static_cast<int64_t>(h_out) * s_dvh;
epilogue_store_4wg_seq_stg128(smem, dv_head, s_dvm, kv_n, S, dv, wg_id, lane_in_wg, tid);
}
}
template <typename KernelFn> static inline void set_max_dynamic_smem(KernelFn fn, int smem_bytes) {
TORCH_CHECK(smem_bytes <= 232448, "Dynamic SMEM ", smem_bytes, " exceeds Hopper 228 KB limit (232448 B)");
cudaError_t err = cudaFuncSetAttribute(reinterpret_cast<const void*>(fn), cudaFuncAttributeMaxDynamicSharedMemorySize,
        smem_bytes);
TORCH_CHECK(err == cudaSuccess, "cudaFuncSetAttribute failed: ", cudaGetErrorString(err));
}
}
std::vector<torch::Tensor> hd512_fwd_bf16(torch::Tensor q, torch::Tensor k, torch::Tensor v,
        c10::optional<torch::Tensor> s_aux, double sm_scale, double softcap, bool causal, bool output_bshd, int64_t
        pack_gqa, bool k_eq_v) {
const at::cuda::OptionalCUDAGuard dg(q.device());
cudaStream_t st = at::cuda::getCurrentCUDAStream();
const int B = int(q.size(0)), H_q = int(q.size(1)), S = int(q.size(2)), D = int(q.size(3)), H_kv = int(k.size(1));
TORCH_CHECK(D == 512 && q.scalar_type() == torch::kBFloat16);
const int gqa = H_q / H_kv, pg = int(pack_gqa), bm = 64 / pg, gpk = gqa / pg;
auto out = output_bshd ? torch::empty({B, S, H_q, D}, q.options()) : torch::empty({B, H_q, S, D}, q.options());
auto lse = torch::empty({B, H_q, S}, q.options().dtype(torch::kFloat32));
const int64_t sob = out.stride(0), soh = output_bshd ? out.stride(2) : out.stride(1), som = output_bshd ? out.stride(1)
        : out.stride(2);
const bool hsc = softcap > 0.0, hsk = s_aux.has_value() && s_aux->defined();
const float isc = hsc ? float(1.0 / softcap) : 0.0f;
auto sf = hsk ? s_aux->to(torch::kFloat32).contiguous() : torch::empty({0}, q.options().dtype(torch::kFloat32));
const int sm = 64 * 512 * 2 + 2 * 64 * 512 * 2 + 64 * 64 * 4 + 3072;
dim3 gr((S + bm - 1) / bm, B * H_kv * gpk, 1);
gemma4_sm90::set_max_dynamic_smem(gemma4_sm90::gemma4_hd512_fwd_kernel, sm);
gemma4_sm90::gemma4_hd512_fwd_kernel<<<gr, 512, sm, st>>>(reinterpret_cast<const __nv_bfloat16*>(
        q.data_ptr<at::BFloat16>()), reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()), hsk ? sf.data_ptr<float>() : nullptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), lse.data_ptr<float>(), q.stride(0), q.stride(
        1), q.stride(2), k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2), sob, soh, som,
        lse.stride(0), lse.stride(1), H_kv, gqa, pg, S, causal, hsc, hsk, k_eq_v, float(sm_scale), float(softcap),
        isc);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {out, lse};
}
std::vector<torch::Tensor> hd512_bwd_bf16(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out,
        torch::Tensor lse, torch::Tensor go, c10::optional<torch::Tensor> s_aux, double sm_scale, double softcap, bool
        causal, bool output_bshd, int64_t pack_gqa, bool k_eq_v, bool fuse_dkv, bool nq, bool nk, bool nv, bool) {
const at::cuda::OptionalCUDAGuard dg(q.device());
cudaStream_t st = at::cuda::getCurrentCUDAStream();
const int B = int(q.size(0)), H_q = int(q.size(1)), S = int(q.size(2)), D = int(q.size(3)), H_kv = int(k.size(1)), gqa
        = H_q / H_kv, pg = int(pack_gqa), bm = 64 / pg, gpk = gqa / pg;
const int64_t sob = out.stride(0), soh = output_bshd ? out.stride(2) : out.stride(1), som = output_bshd ? out.stride(1)
        : out.stride(2), sdob = go.stride(0), sdoh = output_bshd ? go.stride(2) : go.stride(1), sdom = output_bshd ?
        go.stride(1) : go.stride(2);
const auto* qp = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>());
const auto* kp = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>());
const auto* vp = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>());
const auto* op = reinterpret_cast<const __nv_bfloat16*>(out.data_ptr<at::BFloat16>());
const auto* dop = reinterpret_cast<const __nv_bfloat16*>(go.data_ptr<at::BFloat16>());
const float* lp = lse.data_ptr<float>();
auto del = torch::empty({B, H_q, S}, q.options().dtype(torch::kFloat32));
gemma4_sm90::gemma4_bwd_delta_kernel<512><<<dim3((S + 7) / 8, B * H_q, 1), 256, 0, st>>>(op, dop, del.data_ptr<float>(
        ), sob, soh, som, sdob, sdoh, sdom, del.stride(0), del.stride(1), H_q, S);
const bool hsc = softcap > 0.0;
const float isc = hsc ? float(1.0 / softcap) : 0.0f;
auto dq = nq ? torch::empty({B, H_q, S, D}, q.options()) : torch::empty({0}, q.options());
if (nq) {
const int sm = 64 * 512 * 2 + 64 * 512 * 2 + 2 * 64 * 256 * 2 + 2 * 64 * 64 * 4 + 1024;
gemma4_sm90::set_max_dynamic_smem(gemma4_sm90::gemma4_hd512_bwd_dq_kernel, sm);
gemma4_sm90::gemma4_hd512_bwd_dq_kernel<<<dim3((S + bm - 1) / bm, B * H_kv * gpk, 1), 512, sm, st>>>(qp, kp, vp, dop,
        lp, del.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(dq.data_ptr<at::BFloat16>()), q.stride(0),
        q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2), sdob,
        sdoh, sdom, lse.stride(0), lse.stride(1), dq.stride(0), dq.stride(1), dq.stride(2), H_kv, gqa, pg, S, causal,
        hsc, k_eq_v, float(sm_scale), float(softcap), isc);
}
auto dk = (nk || fuse_dkv) ? torch::empty({B, H_kv, S, D}, k.options()) : torch::empty({0}, k.options()), dv = (nv &&
        !fuse_dkv) ? torch::empty({B, H_kv, S, D}, v.options()) : torch::empty({0}, v.options());
if (nk || nv) {
const bool qhp = (gqa > 1) && (static_cast<int64_t>(B) * H_q * S * D <= 134217728LL);
const int Ho = qhp ? H_q : H_kv, gl = qhp ? 1 : gqa;
auto dkw = qhp ? torch::empty({B, H_q, S, D}, k.options()) : dk, dvw = fuse_dkv ? dkw : (qhp ? torch::empty({B, H_q, S,
        D}, v.options()) : dv);
auto* dkp = reinterpret_cast<__nv_bfloat16*>(dkw.data_ptr<at::BFloat16>());
auto* dvp = reinterpret_cast<__nv_bfloat16*>(dvw.data_ptr<at::BFloat16>());
const int sm = 2 * 64 * 512 * 2 + 2 * 64 * 256 * 2 + 2 * 64 * 64 * 4 + 1024;
gemma4_sm90::set_max_dynamic_smem(gemma4_sm90::gemma4_hd512_bwd_dkv_kernel, sm);
gemma4_sm90::gemma4_hd512_bwd_dkv_kernel<<<dim3((S + 63) / 64, B * Ho, 2), 512, sm, st>>>(qp, kp, vp, dop, lp,
        del.data_ptr<float>(), dkp, dvp, q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), sdob, sdoh, sdom, lse.stride(0), lse.stride(1), dkw.stride(0),
        dkw.stride(1), dkw.stride(2), dvw.stride(0), dvw.stride(1), dvw.stride(2), Ho, gqa, gl, S, causal, k_eq_v,
        fuse_dkv, float(sm_scale));
if (qhp) {
dim3 gr(unsigned(((static_cast<int64_t>(S) * D) / 8 + 255) / 256), B * H_kv, 1);
if (nk || fuse_dkv) gemma4_sm90::gemma4_reduce_gqa_bf16_kernel<<<gr, 256, 0, st>>>(dkp,
        reinterpret_cast<__nv_bfloat16*>(dk.data_ptr<at::BFloat16>()), H_kv, gqa, S, D);
if (nv && !fuse_dkv) gemma4_sm90::gemma4_reduce_gqa_bf16_kernel<<<gr, 256, 0, st>>>(dvp,
        reinterpret_cast<__nv_bfloat16*>(dv.data_ptr<at::BFloat16>()), H_kv, gqa, S, D);
}
}
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {dq, dk, dv, torch::empty({0}, q.options().dtype(torch::kFloat32))};
}
std::vector<torch::Tensor> swa256_fwd_bf16(torch::Tensor q, torch::Tensor k, torch::Tensor v,
        c10::optional<torch::Tensor> s_aux, double sm_scale, double softcap, int64_t win_span, bool causal, bool
        output_bshd, int64_t pack_gqa, bool k_eq_v) {
const at::cuda::OptionalCUDAGuard dg(q.device());
cudaStream_t st = at::cuda::getCurrentCUDAStream();
const int B = int(q.size(0)), H_q = int(q.size(1)), S = int(q.size(2)), D = int(q.size(3)), H_kv = int(k.size(1));
TORCH_CHECK(D == 256 && q.scalar_type() == torch::kBFloat16);
const int gqa = H_q / H_kv, pg = int(pack_gqa), bm = 64 / pg, gpk = gqa / pg;
auto out = output_bshd ? torch::empty({B, S, H_q, D}, q.options()) : torch::empty({B, H_q, S, D}, q.options());
auto lse = torch::empty({B, H_q, S}, q.options().dtype(torch::kFloat32));
const int64_t sob = out.stride(0), soh = output_bshd ? out.stride(2) : out.stride(1), som = output_bshd ? out.stride(1)
        : out.stride(2);
const bool hsc = softcap > 0.0, hsk = s_aux.has_value() && s_aux->defined();
const float isc = hsc ? float(1.0 / softcap) : 0.0f;
auto sf = hsk ? s_aux->to(torch::kFloat32).contiguous() : torch::empty({0}, q.options().dtype(torch::kFloat32));
const int sm = 64 * 256 * 2 + 2 * 64 * 256 * 2 + 64 * 64 * 4 + 2048;
dim3 gr((S + bm - 1) / bm, B * H_kv * gpk, 1);
gemma4_sm90::set_max_dynamic_smem(gemma4_sm90::gemma4_swa256_fwd_kernel, sm);
gemma4_sm90::gemma4_swa256_fwd_kernel<<<gr, 256, sm, st>>>(reinterpret_cast<const __nv_bfloat16*>(
        q.data_ptr<at::BFloat16>()), reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()), hsk ? sf.data_ptr<float>() : nullptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), lse.data_ptr<float>(), q.stride(0), q.stride(
        1), q.stride(2), k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2), sob, soh, som,
        lse.stride(0), lse.stride(1), H_kv, gqa, pg, S, int(win_span), causal, hsc, hsk, k_eq_v, float(sm_scale),
        float(softcap), isc);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {out, lse};
}
std::vector<torch::Tensor> swa256_bwd_bf16(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor out,
        torch::Tensor lse, torch::Tensor go, c10::optional<torch::Tensor> s_aux, double sm_scale, double softcap,
        int64_t win_span, bool causal, bool output_bshd, int64_t pack_gqa, bool k_eq_v, bool fuse_dkv, bool nq, bool
        nk, bool nv, bool) {
const at::cuda::OptionalCUDAGuard dg(q.device());
cudaStream_t st = at::cuda::getCurrentCUDAStream();
const int B = int(q.size(0)), H_q = int(q.size(1)), S = int(q.size(2)), D = int(q.size(3)), H_kv = int(k.size(1)), gqa
        = H_q / H_kv, pg = int(pack_gqa), bm = 64 / pg, gpk = gqa / pg;
const int64_t sob = out.stride(0), soh = output_bshd ? out.stride(2) : out.stride(1), som = output_bshd ? out.stride(1)
        : out.stride(2), sdob = go.stride(0), sdoh = output_bshd ? go.stride(2) : go.stride(1), sdom = output_bshd ?
        go.stride(1) : go.stride(2);
const auto* qp = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>());
const auto* kp = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>());
const auto* vp = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>());
const auto* op = reinterpret_cast<const __nv_bfloat16*>(out.data_ptr<at::BFloat16>());
const auto* dop = reinterpret_cast<const __nv_bfloat16*>(go.data_ptr<at::BFloat16>());
const float* lp = lse.data_ptr<float>();
auto del = torch::empty({B, H_q, S}, q.options().dtype(torch::kFloat32));
gemma4_sm90::gemma4_bwd_delta_kernel<256><<<dim3((S + 7) / 8, B * H_q, 1), 256, 0, st>>>(op, dop, del.data_ptr<float>(
        ), sob, soh, som, sdob, sdoh, sdom, del.stride(0), del.stride(1), H_q, S);
const bool hsc = softcap > 0.0;
const float isc = hsc ? float(1.0 / softcap) : 0.0f;
auto dq = nq ? torch::empty({B, H_q, S, D}, q.options()) : torch::empty({0}, q.options());
if (nq) {
const int sm = 4 * 64 * 256 * 2 + 2 * 64 * 64 * 4 + 1024;
gemma4_sm90::set_max_dynamic_smem(gemma4_sm90::gemma4_swa256_bwd_dq_kernel, sm);
gemma4_sm90::gemma4_swa256_bwd_dq_kernel<<<dim3((S + bm - 1) / bm, B * H_kv * gpk, 1), 256, sm, st>>>(qp, kp, vp, dop,
        lp, del.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(dq.data_ptr<at::BFloat16>()), q.stride(0),
        q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2), sdob,
        sdoh, sdom, lse.stride(0), lse.stride(1), dq.stride(0), dq.stride(1), dq.stride(2), H_kv, gqa, pg, S, int(
        win_span), causal, hsc, k_eq_v, float(sm_scale), float(softcap), isc);
}
auto dk = (nk || fuse_dkv) ? torch::empty({B, H_kv, S, D}, k.options()) : torch::empty({0}, k.options()), dv = (nv &&
        !fuse_dkv) ? torch::empty({B, H_kv, S, D}, v.options()) : torch::empty({0}, v.options());
if (nk || nv) {
const bool qhp = (gqa > 1) && (static_cast<int64_t>((S + 63) / 64) * B * H_kv < 132);
const int Ho = qhp ? H_q : H_kv, gl = qhp ? 1 : gqa;
auto dkw = qhp ? torch::empty({B, H_q, S, D}, k.options()) : dk, dvw = fuse_dkv ? dkw : (qhp ? torch::empty({B, H_q, S,
        D}, v.options()) : dv);
const int sm = 21 * 64 * 64 * 2 + 3 * 64 * 64 * 4 + 1024;
auto* dkp = reinterpret_cast<__nv_bfloat16*>(dkw.data_ptr<at::BFloat16>());
auto* dvp = reinterpret_cast<__nv_bfloat16*>(dvw.data_ptr<at::BFloat16>());
gemma4_sm90::set_max_dynamic_smem(gemma4_sm90::gemma4_swa256_bwd_dkv_kernel, sm);
gemma4_sm90::gemma4_swa256_bwd_dkv_kernel<<<dim3((S + 63) / 64, B * Ho, 1), 512, sm, st>>>(qp, kp, vp, dop, lp,
        del.data_ptr<float>(), dkp, dvp, q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2), sdob, sdoh, sdom, lse.stride(0), lse.stride(1), dkw.stride(0),
        dkw.stride(1), dkw.stride(2), dvw.stride(0), dvw.stride(1), dvw.stride(2), Ho, gqa, gl, S, int(win_span),
        causal, k_eq_v, fuse_dkv, float(sm_scale));
if (qhp) {
dim3 gr(unsigned(((static_cast<int64_t>(S) * D) / 8 + 255) / 256), B * H_kv, 1);
if (nk || fuse_dkv) gemma4_sm90::gemma4_reduce_gqa_bf16_kernel<<<gr, 256, 0, st>>>(dkp,
        reinterpret_cast<__nv_bfloat16*>(dk.data_ptr<at::BFloat16>()), H_kv, gqa, S, D);
if (nv && !fuse_dkv) gemma4_sm90::gemma4_reduce_gqa_bf16_kernel<<<gr, 256, 0, st>>>(dvp,
        reinterpret_cast<__nv_bfloat16*>(dv.data_ptr<at::BFloat16>()), H_kv, gqa, S, D);
}
}
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {dq, dk, dv, torch::empty({0}, q.options().dtype(torch::kFloat32))};
}
"""


# =============================================================================
_ext_lock, _ext_mod, _ext_failed = threading.Lock(), None, False


def get_sm90_ptx_extension(*, verbose: bool = False) -> Any:
    """Compile once and return the Hopper sm_90a FlashAttention PTX extension."""
    global _ext_mod, _ext_failed
    if _ext_mod is not None:
        return _ext_mod
    if _ext_failed or not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9):
        return None
    with _ext_lock:
        if _ext_mod is not None:
            return _ext_mod
        sm_major, _ = torch.cuda.get_device_capability()
        sig = hashlib.sha256((CPP_HEADER_SOURCE + CUDA_PTX_SOURCE).encode()).hexdigest()[:12]
        ext_name = f"gemma4_sm90_ptx_ext_{sig}"
        root = os.environ.get("TORCH_EXTENSIONS_DIR") or os.path.join(tempfile.gettempdir(), "halo_torch_ext")
        bdir = os.path.join(root, ext_name)
        os.makedirs(bdir, exist_ok=True)
        fns = ["hd512_fwd_bf16", "hd512_bwd_bf16", "swa256_fwd_bf16", "swa256_bwd_bf16"]
        cflags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr", "--threads=8"]
        try:
            with open(os.path.join(root, f"{ext_name}.lock"), "w") as lf:
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
                _ext_mod = load_inline(
                    name=ext_name,
                    cpp_sources=[CPP_HEADER_SOURCE],
                    cuda_sources=[CUDA_PTX_SOURCE],
                    functions=fns,
                    extra_cflags=["-O3"],
                    extra_cuda_cflags=cflags,
                    build_directory=bdir,
                    with_cuda=True,
                    verbose=verbose,
                )
            return _ext_mod
        except Exception as exc:
            if sm_major == 9:
                raise RuntimeError(f"gemma4_sm90_ptx_ext failed on Hopper sm_90a: {exc}") from exc
            _ext_failed = True
            return None


def is_hopper_sm90_device(device: Any) -> bool:
    if not torch.cuda.is_available():
        return False
    dev = torch.device(device)
    return dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] == 9


def _torch_exact_attention_fallback(
    q, k, v, sm_scale: float, sc: float, causal: bool, win: int | None, out_bshd: bool
):
    """Exact IEEE FP32 chunked attention fallback for non-Hopper or non-BF16 callers."""
    dt, qf, kf, vf = q.dtype, q.float(), k.float(), (k.float() if v is k else v.float())
    if (grp := qf.shape[1] // kf.shape[1]) > 1:
        kf, vf = kf.repeat_interleave(grp, dim=1), vf.repeat_interleave(grp, dim=1)
    ws = (int(win) - 1) if (win is not None and int(win) > 0) else None
    S_q, S_k, ki, chunks = qf.shape[2], kf.shape[2], torch.arange(kf.shape[2], device=q.device)[None, :], []
    for q0 in range(0, S_q, 512):
        q1 = min(S_q, q0 + 512)
        s = torch.matmul(qf[:, :, q0:q1, :], kf.transpose(-2, -1)) * float(sm_scale)
        if sc > 0.0:
            s = sc * torch.tanh(s / sc)
        qi = torch.arange(q0, q1, device=q.device)[:, None]
        m = (ki <= qi) if causal else torch.ones((q1 - q0, S_k), device=q.device, dtype=torch.bool)
        if ws is not None:
            m = m & ((qi - ki) <= ws)
        chunks.append(torch.matmul(torch.softmax(s.masked_fill(~m[None, None], float("-inf")), dim=-1), vf))
    out = torch.cat(chunks, dim=2).to(dt)
    return out.transpose(1, 2).contiguous() if out_bshd else out


def _ldc(t: torch.Tensor) -> torch.Tensor:
    ok = t.stride(-1) == 1 and all(s > 0 or d <= 1 for s, d in zip(t.stride(), t.shape, strict=True))
    return t if ok else t.contiguous()


class _Gemma4FlashFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cfg: tuple) -> torch.Tensor:
        is512, sm_scale, win_span, causal, out_bshd, pg_req, replay_slot, is_recompute, can_cache = cfg
        k_is_v = k is v
        keqv = k_is_v or (k.data_ptr() == v.data_ptr() and k.shape == v.shape and k.stride() == v.stride())
        qc, kc = _ldc(q), _ldc(k)
        vc = kc if keqv else _ldc(v)
        pg = resolve_pack_gqa(qc.shape[1] // kc.shape[1], 64, pg_req, max_pack=8 if is512 else 2)
        if replay_slot is not None and is_recompute and "out" in replay_slot:
            out, lse = replay_slot.pop("out"), replay_slot.pop("lse")
        else:
            ext, args = get_sm90_ptx_extension(), (qc, kc, vc, None, sm_scale, 0.0)
            out, lse = (
                ext.hd512_fwd_bf16(*args, causal, out_bshd, pg, keqv)
                if is512
                else ext.swa256_fwd_bf16(*args, win_span, causal, out_bshd, pg, keqv)
            )
            if replay_slot is not None and not is_recompute and can_cache:
                replay_slot["out"], replay_slot["lse"] = out.detach(), lse.detach()
        ctx.save_for_backward(qc, kc, vc, out, lse)
        ctx.meta = (is512, sm_scale, win_span, causal, out_bshd, pg, keqv, k_is_v)
        return out.view_as(out)

    @staticmethod
    def backward(ctx: Any, go: torch.Tensor) -> tuple[Any, ...]:
        qc, kc, vc, out, lse = ctx.saved_tensors
        is512, sm_scale, win_span, causal, out_bshd, pg, keqv, k_is_v = ctx.meta
        nq, nk, nv = (bool(x) for x in ctx.needs_input_grad[:3])
        fdkv = keqv and k_is_v and nk and nv
        ext = get_sm90_ptx_extension()
        base, tail = (
            (qc, kc, vc, out, lse, _ldc(go), None, sm_scale, 0.0),
            (causal, out_bshd, pg, keqv, fdkv, nq, nk, nv, False),
        )
        dq, dk, dv, _ = ext.hd512_bwd_bf16(*base, *tail) if is512 else ext.swa256_bwd_bf16(*base, win_span, *tail)
        return dq if nq else None, dk if (fdkv or nk) else None, None if fdkv else (dv if nv else None), None


def _run_flash(
    q,
    k,
    v,
    is512: bool,
    sm_scale,
    softcap,
    win,
    s_aux,
    causal: bool,
    out_bshd: bool,
    pack_gqa: int,
    replay_slot: dict | None = None,
    is_recompute: bool = False,
    can_cache: bool = False,
):
    scale = (1.0 / math.sqrt(q.shape[-1])) if sm_scale is None else float(sm_scale)
    sc = float(softcap) if (softcap is not None and float(softcap) > 0.0) else 0.0
    ws, hd = (int(win) - 1) if (win is not None and int(win) > 0) else -1, (512 if is512 else 256)
    ok = q.dtype == torch.bfloat16 and q.shape[-1] == hd and q.shape[-2] == k.shape[-2]
    if ok and sc == 0.0 and s_aux is None and is_hopper_sm90_device(q.device):
        cfg = (is512, scale, ws, bool(causal), bool(out_bshd), int(pack_gqa), replay_slot, is_recompute, can_cache)
        return _Gemma4FlashFn.apply(q, k, v, cfg)
    return _torch_exact_attention_fallback(q, k, v, scale, sc, causal, win, out_bshd)


def gemma4_hd512_sm90_ptx(
    q,
    k,
    v,
    *,
    sm_scale=None,
    softcap=0.0,
    causal=True,
    s_aux=None,
    output_bshd=False,
    pack_gqa=0,
    replay_slot: dict | None = None,
    is_recompute: bool = False,
    can_cache: bool = False,
):
    return _run_flash(
        q,
        k,
        v,
        True,
        sm_scale,
        softcap,
        None,
        s_aux,
        causal,
        output_bshd,
        pack_gqa,
        replay_slot,
        is_recompute,
        can_cache,
    )


def gemma4_swa256_sm90_ptx(
    query,
    key,
    value,
    *,
    sm_scale=None,
    softcap=None,
    sliding_window=None,
    sinks=None,
    causal=True,
    output_bshd=True,
    pack_gqa=0,
    replay_slot: dict | None = None,
    is_recompute: bool = False,
    can_cache: bool = False,
):
    return _run_flash(
        query,
        key,
        value,
        False,
        sm_scale,
        softcap,
        sliding_window,
        sinks,
        causal,
        output_bshd,
        pack_gqa,
        replay_slot,
        is_recompute,
        can_cache,
    )
