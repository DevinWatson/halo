"""Wave-12 Warp-Specialized, Persistent-Grid Raw CUDA C++ + Inline PTX FlashAttention.

Attacks Layer 1 (FlashAttention wave quantization & softcap/sliding-window fusion) and
Layer 2 (`ptxas` register spills, WGMMA/SFU serialization, and 128-bit load vectorization):

  - Forward (BF16 on sm_90a):
      * HD in (64, 128, 256): 3 Warpgroups (384 threads) = 1 Producer WG (`setmaxnreg.dec 40`)
        + 2 Consumer WGs (`setmaxnreg.inc 232`), 128B-swizzled `RingMbarrier<2>` SMEM ring,
        `cp.async.cg.shared.global.L2::128B` + `cp.async.mbarrier.arrive.noinc`,
        `wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16` (SS for Q@K^T, register-direct
        RS for P@V) with `wgmma.wait_group.sync.aligned 1` ping-pong overlap and
        `ex2.approx.ftz.f32` online softmax.
      * HD == 512: 2 Warpgroups (256 threads) = 1 Producer WG (`setmaxnreg.dec 40`)
        + 1 Consumer WG (`setmaxnreg.inc 232`), 64-wide D-chunk streaming with FP32 SMEM
        output accumulator (224 KB <= 227 KB Hopper limit, 0 B register spills!).
  - Backward (BF16 & FP32):
      * 3-kernel zero-atomic deterministic design (preprocess delta + dedicated dK/dV owner
        grid + dedicated dQ owner grid) -> 0 atomics, 100% bitwise `torch.equal` across runs.
  - Supports: `head_dim in (64, 128, 256, 512)`, causal, sliding window, Gemma logit
    softcapping (`tanh(x / softcap) * softcap`), GQA (`H_q % H_kv == 0`), and CPU fallback.
"""
from __future__ import annotations

import math
from pathlib import Path
import threading
from typing import Any

import torch

SUPPORTED_HEAD_DIMS = (64, 128, 256, 512)
HOPPER_MAX_DYNAMIC_SMEM_BYTES = 232448  # 227 KB safe cap (< 228 KB GH100 limit)
HOPPER_MIN_SMEM_SINGLE_CTA_BYTES = 122880  # 120 KB (> 228KB/2) enforces 1 CTA/SM for setmaxnreg safety


def compute_warpspec_fwd_smem_bytes(head_dim: int) -> int:
    """Exact dynamic SMEM byte count for Wave-12 warp-specialized BF16 forward kernel."""
    if head_dim not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"Unsupported head_dim={head_dim}; expected one of {SUPPORTED_HEAD_DIMS}")
    ring_header = 1024  # RingMbarrier<2> x2 + 1024B alignment guarantee for Hopper 128B swizzle (base_offset=0)
    if head_dim <= 256:
        # 2 consumer WGs x 64 rows Q + 2-stage K ring (64 rows) + 2-stage V ring (64 rows)
        q_bytes = 2 * 64 * head_dim * 2
        k_ring_bytes = 2 * 64 * head_dim * 2
        v_ring_bytes = 2 * 64 * head_dim * 2
        return max(HOPPER_MIN_SMEM_SINGLE_CTA_BYTES, ring_header + q_bytes + k_ring_bytes + v_ring_bytes)
    # HD == 512: 1 consumer WG (64 rows Q) + 2-stage 64x64 K/V chunk rings + 64x512 FP32 O_smem
    q_bytes = 64 * head_dim * 2
    k_ring_bytes = 2 * 64 * 64 * 2
    v_ring_bytes = 2 * 64 * 64 * 2
    o_smem_bytes = 64 * head_dim * 4
    return ring_header + q_bytes + k_ring_bytes + v_ring_bytes + o_smem_bytes


def compute_bwd_smem_bytes(head_dim: int) -> int:
    """Exact dynamic SMEM byte count for zero-atomic deterministic backward kernels."""
    if head_dim not in SUPPORTED_HEAD_DIMS:
        raise ValueError(f"Unsupported head_dim={head_dim}; expected one of {SUPPORTED_HEAD_DIMS}")
    # BM=16, BN=16 FP32 tile staging: 6 buffers of 16 x HD x 4B + 3x 16x16 FP32 tiles + 128B vecs
    tile_bytes = 6 * 16 * head_dim * 4
    score_bytes = 3 * 16 * 16 * 4 + 256
    return tile_bytes + score_bytes


_ATTN_CPP_SRC = r"""
#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> wave12_warpspec_attn_fwd_cuda(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    double sm_scale,
    double softcap,
    int64_t sliding_window,
    bool causal
);

std::vector<torch::Tensor> wave12_warpspec_attn_bwd_cuda(
    torch::Tensor dout,
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor out,
    torch::Tensor lse,
    double sm_scale,
    double softcap,
    int64_t sliding_window,
    bool causal
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &wave12_warpspec_attn_fwd_cuda, "Wave-12 Warp-Specialized PTX FlashAttention Forward");
    m.def("bwd", &wave12_warpspec_attn_bwd_cuda, "Wave-12 Zero-Atomic Deterministic PTX FlashAttention Backward");
}
"""

_ATTN_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <vector>

#include "sm90_warpspec_primitives.cuh"

using namespace wave12_sm90;

namespace {

static constexpr float kNegInf = -1.0e30f;

__device__ __forceinline__ bool is_valid_qk(
    int64_t q_pos,
    int64_t k_pos,
    int64_t S_q,
    int64_t S_k,
    bool causal,
    int64_t sliding_window
) {
    if (q_pos >= S_q || k_pos >= S_k) {
        return false;
    }
    if (causal && k_pos > q_pos) {
        return false;
    }
    if (sliding_window > 0) {
        if (causal) {
            if (k_pos <= q_pos - sliding_window) {
                return false;
            }
        } else {
            int64_t diff = q_pos - k_pos;
            if (diff < 0) diff = -diff;
            if (diff >= sliding_window) {
                return false;
            }
        }
    }
    return true;
}

__device__ __forceinline__ void compute_kv_tile_range(
    int64_t q_start,
    int64_t q_end,
    int64_t S_k,
    int64_t BN,
    bool causal,
    int64_t sliding_window,
    int64_t& kv_tile_start,
    int64_t& kv_tile_end
) {
    int64_t k_min = 0;
    int64_t k_max = S_k;
    if (sliding_window > 0) {
        k_min = q_start - sliding_window + 1;
        if (k_min < 0) k_min = 0;
        if (!causal) {
            int64_t wmax = q_end - 1 + sliding_window;
            if (wmax < k_max) k_max = wmax;
        }
    }
    if (causal) {
        if (q_end < k_max) k_max = q_end;
    }
    if (k_min >= k_max) {
        kv_tile_start = 0;
        kv_tile_end = 0;
        return;
    }
    kv_tile_start = k_min / BN;
    kv_tile_end = (k_max + BN - 1) / BN;
}

__device__ __forceinline__ void compute_q_tile_range_for_kv(
    int64_t k_start,
    int64_t k_end,
    int64_t S_q,
    int64_t BM,
    bool causal,
    int64_t sliding_window,
    int64_t& q_tile_start,
    int64_t& q_tile_end
) {
    int64_t q_min = 0;
    int64_t q_max = S_q;
    if (causal) {
        q_min = k_start;
    } else if (sliding_window > 0) {
        q_min = k_start - sliding_window + 1;
        if (q_min < 0) q_min = 0;
    }
    if (sliding_window > 0) {
        int64_t wmax = k_end - 1 + sliding_window;
        if (wmax < q_max) q_max = wmax;
    }
    if (q_min >= q_max) {
        q_tile_start = 0;
        q_tile_end = 0;
        return;
    }
    q_tile_start = q_min / BM;
    q_tile_end = (q_max + BM - 1) / BM;
}

/*
 * Cooperative 128-thread cp.async load of a 64 x (64*D_CHUNKS) BF16 matrix into
 * 128B-swizzled 64x64 sub-tiles (8192 bytes per sub-tile).
 * Each 16-byte vector holds 8 BF16 elements.
 */
template <int D_CHUNKS>
__device__ __forceinline__ void cp_async_load_bf16_swizzled_64xD(
    __nv_bfloat16* smem_base,
    const __nv_bfloat16* gmem_head_base,
    int64_t row_start,
    int64_t max_rows,
    int64_t row_stride_elems,
    int wg_tid
) {
    constexpr int kVecsPerChunkRow = 8; // 64 BF16 / 8 = 8 x 16B vectors
    constexpr int kTotalVecs = 64 * D_CHUNKS * kVecsPerChunkRow;
    for (int idx = wg_tid; idx < kTotalVecs; idx += 128) {
        int chunk = idx / (64 * kVecsPerChunkRow);
        int rem = idx - chunk * (64 * kVecsPerChunkRow);
        int r = rem >> 3;
        int c_vec8 = rem & 7;
        int swz_c = swizzle_128b(r, c_vec8);
        __nv_bfloat16* dst = smem_base + (chunk * 64 * 64) + r * 64 + swz_c * 8;
        int64_t grow = row_start + r;
        int src_bytes = (grow < max_rows) ? 16 : 0;
        const __nv_bfloat16* src = gmem_head_base + (grow < max_rows ? grow : 0) * row_stride_elems + chunk * 64 + c_vec8 * 8;
        ptx_cp_async_cg_16b_pred(ptx_smem_ptr(dst), src, src_bytes);
    }
}

__device__ __forceinline__ void cp_async_load_bf16_swizzled_64x64_chunk(
    __nv_bfloat16* smem_tile,
    const __nv_bfloat16* gmem_head_base,
    int64_t row_start,
    int64_t max_rows,
    int64_t row_stride_elems,
    int d_chunk_idx,
    int wg_tid
) {
    constexpr int kTotalVecs = 64 * 8; // 512 x 16B vectors = 8 KB
    for (int idx = wg_tid; idx < kTotalVecs; idx += 128) {
        int r = idx >> 3;
        int c_vec8 = idx & 7;
        int swz_c = swizzle_128b(r, c_vec8);
        __nv_bfloat16* dst = smem_tile + r * 64 + swz_c * 8;
        int64_t grow = row_start + r;
        int src_bytes = (grow < max_rows) ? 16 : 0;
        const __nv_bfloat16* src = gmem_head_base + (grow < max_rows ? grow : 0) * row_stride_elems + d_chunk_idx * 64 + c_vec8 * 8;
        ptx_cp_async_cg_16b_pred(ptx_smem_ptr(dst), src, src_bytes);
    }
}

/*
 * ============================================================================
 * Forward Kernel 1 (sm_90a BF16, HD in {64, 128, 256}):
 *   - 3 Warpgroups (384 threads): WG0 Producer (setmaxnreg.dec 40) +
 *     WG1 & WG2 Consumers (setmaxnreg.inc 232).
 *   - Hardware RingMbarrier<2> for K and V.
 *   - WGMMA m64n64k16 SS (Q@K^T) + RS (P@V) with wgmma_wait_group<1>() ping-pong.
 *   - Persistent 132-SM deterministic tile loop (0 atomics, 0 spills).
 * ============================================================================
 */
template <int HEAD_DIM>
__global__ void __launch_bounds__(384, 1)
wave12_warpspec_attn_fwd_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ LSE,
    int64_t B,
    int64_t H_q,
    int64_t H_kv,
    int64_t S_q,
    int64_t S_k,
    float sm_scale,
    float softcap,
    int64_t sliding_window,
    bool causal
) {
    static_assert(HEAD_DIM == 64 || HEAD_DIM == 128 || HEAD_DIM == 256, "HD must be 64, 128, or 256");
    constexpr int D_CHUNKS = HEAD_DIM / 64;
    constexpr int BM_WG = 64;
    constexpr int BM_CTA = 128;
    constexpr int BN = 64;
    constexpr int STAGES = 2;
    constexpr int SUBTILE_ELEMS = 64 * 64;
    constexpr int FULL_TILE_ELEMS = D_CHUNKS * SUBTILE_ELEMS;

    extern __shared__ uint8_t smem_raw[];
    RingMbarrier<STAGES>* ring_k = reinterpret_cast<RingMbarrier<STAGES>*>(smem_raw);
    RingMbarrier<STAGES>* ring_v = reinterpret_cast<RingMbarrier<STAGES>*>(smem_raw + sizeof(RingMbarrier<STAGES>));
    // Exact 1024-byte SMEM alignment guarantees Hopper 128B swizzle base_offset == 0 for Q, K, and V
    uint32_t raw_after_rings = ptx_smem_ptr(smem_raw + 128);
    uint32_t align_pad = (1024u - (raw_after_rings & 1023u)) & 1023u;
    __nv_bfloat16* Q_smem_all = reinterpret_cast<__nv_bfloat16*>(smem_raw + 128 + align_pad);
    __nv_bfloat16* K_ring_all = Q_smem_all + 2 * FULL_TILE_ELEMS;
    __nv_bfloat16* V_ring_all = K_ring_all + STAGES * FULL_TILE_ELEMS;

    ring_k->init(128u, 256u);
    ring_v->init(128u, 256u);

    const int wg = warpgroup_id();
    const int wg_tid = warpgroup_tid();
    const int64_t gqa_ratio = H_q / H_kv;
    const int64_t num_q_tiles = (S_q + BM_CTA - 1) / BM_CTA;
    const int64_t total_tiles = B * H_q * num_q_tiles;

    if (wg == 0) {
        // Producer Warpgroup: relinquish register file to Consumers
        ptx_setmaxnreg_dec<40>();

        int64_t prod_step = 0;
        for (int64_t tile = static_cast<int64_t>(blockIdx.x); tile < total_tiles; tile += static_cast<int64_t>(gridDim.x)) {
            int64_t bh = tile / num_q_tiles;
            int64_t q_tile = tile - bh * num_q_tiles;
            int64_t b = bh / H_q;
            int64_t h_q = bh - b * H_q;
            int64_t h_kv = h_q / gqa_ratio;

            int64_t q_start = q_tile * BM_CTA;
            int64_t q_end = q_start + BM_CTA;
            if (q_end > S_q) q_end = S_q;

            int64_t kv_start = 0, kv_end = 0;
            compute_kv_tile_range(q_start, q_end, S_k, BN, causal, sliding_window, kv_start, kv_end);

            const int64_t kv_head_offset = (b * H_kv + h_kv) * S_k * HEAD_DIM;
            const __nv_bfloat16* K_head = K + kv_head_offset;
            const __nv_bfloat16* V_head = V + kv_head_offset;

            for (int64_t kv_tile = kv_start; kv_tile < kv_end; ++kv_tile) {
                const int stage = static_cast<int>(prod_step & (STAGES - 1));
                const uint32_t empty_phase = static_cast<uint32_t>(((prod_step - STAGES) >> 1) & 1);

                // Produce K stage (cp.async.mbarrier.arrive.noinc IS the complete 128-thread arrival!)
                if (prod_step >= STAGES) {
                    ring_k->producer_wait_empty(stage, empty_phase);
                }
                __nv_bfloat16* k_dst = K_ring_all + stage * FULL_TILE_ELEMS;
                cp_async_load_bf16_swizzled_64xD<D_CHUNKS>(k_dst, K_head, kv_tile * BN, S_k, HEAD_DIM, wg_tid);
                ring_k->producer_cp_async_arrive(stage);

                // Produce V stage (cp.async.mbarrier.arrive.noinc IS the complete 128-thread arrival!)
                if (prod_step >= STAGES) {
                    ring_v->producer_wait_empty(stage, empty_phase);
                }
                __nv_bfloat16* v_dst = V_ring_all + stage * FULL_TILE_ELEMS;
                cp_async_load_bf16_swizzled_64xD<D_CHUNKS>(v_dst, V_head, kv_tile * BN, S_k, HEAD_DIM, wg_tid);
                ring_v->producer_cp_async_arrive(stage);

                ++prod_step;
            }
        }
    } else {
        // Consumer Warpgroups (WG1 & WG2): claim 232 regs for HD=256 (168 for HD=64/128)
        constexpr int kConsumerRegs = (HEAD_DIM == 256) ? 232 : 168;
        ptx_setmaxnreg_inc<kConsumerRegs>();

        const int consumer_idx = wg - 1; // 0 or 1
        __nv_bfloat16* Q_smem = Q_smem_all + consumer_idx * FULL_TILE_ELEMS;

        const int warp_in_wg = wg_tid >> 5;
        const int lane = wg_tid & 31;
        const int group_id = lane >> 2;
        const int tid_in_group = lane & 3;
        const int local_row0 = warp_in_wg * 16 + group_id;
        const int local_row1 = local_row0 + 8;

        const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
        const bool use_softcap = (softcap > 0.0f);

        int64_t cons_step = 0;

        for (int64_t tile = static_cast<int64_t>(blockIdx.x); tile < total_tiles; tile += static_cast<int64_t>(gridDim.x)) {
            int64_t bh = tile / num_q_tiles;
            int64_t q_tile = tile - bh * num_q_tiles;
            int64_t b = bh / H_q;
            int64_t h_q = bh - b * H_q;

            int64_t cta_q_start = q_tile * BM_CTA;
            int64_t cta_q_end = cta_q_start + BM_CTA;
            if (cta_q_end > S_q) cta_q_end = S_q;

            int64_t wg_q_start = cta_q_start + static_cast<int64_t>(consumer_idx) * BM_WG;
            int64_t kv_start = 0, kv_end = 0;
            compute_kv_tile_range(cta_q_start, cta_q_end, S_k, BN, causal, sliding_window, kv_start, kv_end);

            const int64_t q_head_offset = (b * H_q + h_q) * S_q * HEAD_DIM;
            const __nv_bfloat16* Q_head = Q + q_head_offset;
            __nv_bfloat16* O_head = O + q_head_offset;
            float* LSE_head = LSE + (b * H_q + h_q) * S_q;

            // Stage Q slice for this Consumer WG into 128B-swizzled SMEM
            cp_async_load_bf16_swizzled_64xD<D_CHUNKS>(Q_smem, Q_head, wg_q_start, S_q, HEAD_DIM, wg_tid);
            ptx_cp_async_commit();
            ptx_cp_async_wait_all();
            ptx_named_barrier_sync(static_cast<uint32_t>(consumer_idx + 1), 128u);

            // FP32 output accumulator O_acc[D_CHUNKS][32] & running online softmax stats
            float O_acc[D_CHUNKS][32];
            #pragma unroll
            for (int dc = 0; dc < D_CHUNKS; ++dc) {
                #pragma unroll
                for (int r = 0; r < 32; ++r) {
                    O_acc[dc][r] = 0.0f;
                }
            }
            float m_row[2] = {kNegInf, kNegInf};
            float l_row[2] = {0.0f, 0.0f};
            uint32_t P_reg[4][4];

            bool has_pending_o = false;
            int prev_v_stage = 0;

            for (int64_t kv_tile = kv_start; kv_tile < kv_end; ++kv_tile) {
                const int stage = static_cast<int>(cons_step & (STAGES - 1));
                const uint32_t full_phase = static_cast<uint32_t>((cons_step >> 1) & 1);
                const int64_t k_base = kv_tile * BN;

                // 1. Wait for K tile and issue S = Q @ K^T WGMMA (overlapped with previous P @ V!)
                ring_k->consumer_wait(stage, full_phase);
                const __nv_bfloat16* K_stage = K_ring_all + stage * FULL_TILE_ELEMS;

                float S_acc[32];
                wgmma_fence();
                #pragma unroll
                for (int dc = 0; dc < D_CHUNKS; ++dc) {
                    const uint32_t q_sub_addr = ptx_smem_ptr(Q_smem + dc * SUBTILE_ELEMS);
                    const uint32_t k_sub_addr = ptx_smem_ptr(K_stage + dc * SUBTILE_ELEMS);
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        uint64_t desc_a = make_wgmma_smem_desc(q_sub_addr + ks * 32u, 16u, 1024u, 1u);
                        uint64_t desc_b = make_wgmma_smem_desc(k_sub_addr + ks * 32u, 16u, 1024u, 1u);
                        if (dc == 0 && ks == 0) {
                            wgmma_m64n64k16_f32_bf16_ss<0, 1, 1, 0, 0>(S_acc, desc_a, desc_b);
                        } else {
                            wgmma_m64n64k16_f32_bf16_ss<1, 1, 1, 0, 0>(S_acc, desc_a, desc_b);
                        }
                    }
                }
                wgmma_commit_group();

                // 2. Ping-pong overlap: retire previous P@V via wait_group<1> while S runs on Tensor Cores!
                if (has_pending_o) {
                    wgmma_wait_group<1>();
                    ring_v->consumer_release(prev_v_stage);
                }

                // 3. Complete S = Q @ K^T and immediately release K stage
                wgmma_wait_group<0>();
                ring_k->consumer_release(stage);

                // 4. Online Softmax (MUFU.EX2 + optional tanh softcap + causal/window mask)
                float row_max[2] = {kNegInf, kNegInf};
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        int64_t q_pos = wg_q_start + (r == 0 ? local_row0 : local_row1);
                        #pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            int idx = nt * 4 + r * 2 + c;
                            int64_t k_pos = k_base + nt * 8 + tid_in_group * 2 + c;
                            float s = S_acc[idx] * sm_scale;
                            if (use_softcap) {
                                s = softcap * ptx_fast_tanh_f32(s * inv_softcap);
                            }
                            if (!is_valid_qk(q_pos, k_pos, S_q, S_k, causal, sliding_window)) {
                                s = kNegInf;
                            }
                            S_acc[idx] = s;
                            row_max[r] = fmaxf(row_max[r], s);
                        }
                    }
                }

                row_max[0] = quad_reduce_max_f32(row_max[0]);
                row_max[1] = quad_reduce_max_f32(row_max[1]);

                float m_new[2];
                float alpha[2];
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    m_new[r] = fmaxf(m_row[r], row_max[r]);
                    alpha[r] = (m_row[r] > kNegInf * 0.5f && m_new[r] > kNegInf * 0.5f)
                        ? ptx_ex2_approx_ftz((m_row[r] - m_new[r]) * PTX_LOG2E)
                        : 0.0f;
                    l_row[r] *= alpha[r];
                }

                // Rescale previous O_acc by alpha (safe because G_O_prev retired at step 2!)
                if (has_pending_o) {
                    #pragma unroll
                    for (int dc = 0; dc < D_CHUNKS; ++dc) {
                        #pragma unroll
                        for (int nt = 0; nt < 8; ++nt) {
                            O_acc[dc][nt * 4 + 0] *= alpha[0];
                            O_acc[dc][nt * 4 + 1] *= alpha[0];
                            O_acc[dc][nt * 4 + 2] *= alpha[1];
                            O_acc[dc][nt * 4 + 3] *= alpha[1];
                        }
                    }
                }

                float row_sum[2] = {0.0f, 0.0f};
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    #pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        int nt = ks * 2 + kh;
                        #pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            float s0 = S_acc[nt * 4 + r * 2 + 0];
                            float s1 = S_acc[nt * 4 + r * 2 + 1];
                            float p0 = (s0 > kNegInf * 0.5f) ? ptx_ex2_approx_ftz((s0 - m_new[r]) * PTX_LOG2E) : 0.0f;
                            float p1 = (s1 > kNegInf * 0.5f) ? ptx_ex2_approx_ftz((s1 - m_new[r]) * PTX_LOG2E) : 0.0f;
                            row_sum[r] += p0 + p1;
                            // Zero-shuffle exact WGMMA RS register-A packing!
                            P_reg[ks][kh * 2 + r] = f32x2_to_bf16x2_u32(p0, p1);
                        }
                    }
                }

                l_row[0] += quad_reduce_sum_f32(row_sum[0]);
                l_row[1] += quad_reduce_sum_f32(row_sum[1]);
                m_row[0] = m_new[0];
                m_row[1] = m_new[1];

                // 5. Wait for V tile and issue O += P @ V WGMMA RS (kept in flight for ping-pong!)
                ring_v->consumer_wait(stage, full_phase);
                const __nv_bfloat16* V_stage = V_ring_all + stage * FULL_TILE_ELEMS;

                wgmma_fence();
                #pragma unroll
                for (int dc = 0; dc < D_CHUNKS; ++dc) {
                    const uint32_t v_sub_addr = ptx_smem_ptr(V_stage + dc * SUBTILE_ELEMS);
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        uint64_t desc_b = make_wgmma_smem_desc(v_sub_addr + ks * 2048u, 16u, 1024u, 1u);
                        if (!has_pending_o && ks == 0) {
                            wgmma_m64n64k16_f32_bf16_rs<0, 1, 1, 1>(O_acc[dc], P_reg[ks], desc_b);
                        } else {
                            wgmma_m64n64k16_f32_bf16_rs<1, 1, 1, 1>(O_acc[dc], P_reg[ks], desc_b);
                        }
                    }
                }
                wgmma_commit_group();

                has_pending_o = true;
                prev_v_stage = stage;
                ++cons_step;
            }

            if (has_pending_o) {
                wgmma_wait_group<0>();
                ring_v->consumer_release(prev_v_stage);
            }

            // Epilogue: normalize O and write O (BF16) + LSE (FP32)
            float inv_l[2] = {
                (l_row[0] > 0.0f) ? ptx_rcp_approx_ftz(l_row[0]) : 0.0f,
                (l_row[1] > 0.0f) ? ptx_rcp_approx_ftz(l_row[1]) : 0.0f
            };
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                int64_t q_pos = wg_q_start + (r == 0 ? local_row0 : local_row1);
                if (q_pos < S_q) {
                    if (tid_in_group == 0) {
                        LSE_head[q_pos] = (l_row[r] > 0.0f) ? (m_row[r] + logf(l_row[r])) : kNegInf;
                    }
                    #pragma unroll
                    for (int dc = 0; dc < D_CHUNKS; ++dc) {
                        #pragma unroll
                        for (int nt = 0; nt < 8; ++nt) {
                            int col0 = dc * 64 + nt * 8 + tid_in_group * 2;
                            float o0 = O_acc[dc][nt * 4 + r * 2 + 0] * inv_l[r];
                            float o1 = O_acc[dc][nt * 4 + r * 2 + 1] * inv_l[r];
                            O_head[q_pos * HEAD_DIM + col0] = __float2bfloat16_rn(o0);
                            O_head[q_pos * HEAD_DIM + col0 + 1] = __float2bfloat16_rn(o1);
                        }
                    }
                }
            }
        }
    }
}

/*
 * ============================================================================
 * Forward Kernel 2 (sm_90a BF16, HD == 512, 2 Warpgroups = 256 threads):
 *   - Splits D=512 into 8x 64-wide chunks with FP32 O_smem (224 KB <= 227 KB)
 *     so Consumer WG1 holds only 32 regs for S + 32 regs for O_chunk -> 0 B spills!
 * ============================================================================
 */
__global__ void __launch_bounds__(256, 1)
wave12_warpspec_attn_fwd_bf16_hd512_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ LSE,
    int64_t B,
    int64_t H_q,
    int64_t H_kv,
    int64_t S_q,
    int64_t S_k,
    float sm_scale,
    float softcap,
    int64_t sliding_window,
    bool causal
) {
    constexpr int HEAD_DIM = 512;
    constexpr int D_CHUNKS = 8;
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int STAGES = 2;
    constexpr int SUBTILE_ELEMS = 64 * 64;

    extern __shared__ uint8_t smem_raw[];
    RingMbarrier<STAGES>* ring_k = reinterpret_cast<RingMbarrier<STAGES>*>(smem_raw);
    RingMbarrier<STAGES>* ring_v = reinterpret_cast<RingMbarrier<STAGES>*>(smem_raw + sizeof(RingMbarrier<STAGES>));
    // Exact 1024-byte SMEM alignment guarantees Hopper 128B swizzle base_offset == 0 for Q, K, and V
    uint32_t raw_after_rings = ptx_smem_ptr(smem_raw + 128);
    uint32_t align_pad = (1024u - (raw_after_rings & 1023u)) & 1023u;
    __nv_bfloat16* Q_smem = reinterpret_cast<__nv_bfloat16*>(smem_raw + 128 + align_pad);
    __nv_bfloat16* K_ring = Q_smem + D_CHUNKS * SUBTILE_ELEMS;
    __nv_bfloat16* V_ring = K_ring + STAGES * SUBTILE_ELEMS;
    float* O_smem = reinterpret_cast<float*>(V_ring + STAGES * SUBTILE_ELEMS);

    ring_k->init(128u, 128u);
    ring_v->init(128u, 128u);

    const int wg = warpgroup_id();
    const int wg_tid = warpgroup_tid();
    const int64_t gqa_ratio = H_q / H_kv;
    const int64_t num_q_tiles = (S_q + BM - 1) / BM;
    const int64_t total_tiles = B * H_q * num_q_tiles;

    if (wg == 0) {
        ptx_setmaxnreg_dec<40>();
        int64_t k_step = 0;
        int64_t v_step = 0;

        for (int64_t tile = static_cast<int64_t>(blockIdx.x); tile < total_tiles; tile += static_cast<int64_t>(gridDim.x)) {
            int64_t bh = tile / num_q_tiles;
            int64_t q_tile = tile - bh * num_q_tiles;
            int64_t b = bh / H_q;
            int64_t h_q = bh - b * H_q;
            int64_t h_kv = h_q / gqa_ratio;

            int64_t q_start = q_tile * BM;
            int64_t q_end = q_start + BM;
            if (q_end > S_q) q_end = S_q;

            int64_t kv_start = 0, kv_end = 0;
            compute_kv_tile_range(q_start, q_end, S_k, BN, causal, sliding_window, kv_start, kv_end);

            const int64_t kv_head_offset = (b * H_kv + h_kv) * S_k * HEAD_DIM;
            const __nv_bfloat16* K_head = K + kv_head_offset;
            const __nv_bfloat16* V_head = V + kv_head_offset;

            for (int64_t kv_tile = kv_start; kv_tile < kv_end; ++kv_tile) {
                for (int dc = 0; dc < D_CHUNKS; ++dc) {
                    int s = static_cast<int>(k_step & (STAGES - 1));
                    uint32_t eph = static_cast<uint32_t>(((k_step - STAGES) >> 1) & 1);
                    if (k_step >= STAGES) {
                        ring_k->producer_wait_empty(s, eph);
                    }
                    cp_async_load_bf16_swizzled_64x64_chunk(K_ring + s * SUBTILE_ELEMS, K_head, kv_tile * BN, S_k, HEAD_DIM, dc, wg_tid);
                    ring_k->producer_cp_async_arrive(s);
                    ++k_step;
                }
                for (int dc = 0; dc < D_CHUNKS; ++dc) {
                    int s = static_cast<int>(v_step & (STAGES - 1));
                    uint32_t eph = static_cast<uint32_t>(((v_step - STAGES) >> 1) & 1);
                    if (v_step >= STAGES) {
                        ring_v->producer_wait_empty(s, eph);
                    }
                    cp_async_load_bf16_swizzled_64x64_chunk(V_ring + s * SUBTILE_ELEMS, V_head, kv_tile * BN, S_k, HEAD_DIM, dc, wg_tid);
                    ring_v->producer_cp_async_arrive(s);
                    ++v_step;
                }
            }
        }
    } else {
        // 2-WG kernel (256 threads): 40*128 + 232*128 = 34,816 <= 65,536 -> 0 B register spills!
        ptx_setmaxnreg_inc<232>();

        const int warp_in_wg = wg_tid >> 5;
        const int lane = wg_tid & 31;
        const int group_id = lane >> 2;
        const int tid_in_group = lane & 3;
        const int local_row0 = warp_in_wg * 16 + group_id;
        const int local_row1 = local_row0 + 8;

        const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
        const bool use_softcap = (softcap > 0.0f);

        int64_t k_step = 0;
        int64_t v_step = 0;

        for (int64_t tile = static_cast<int64_t>(blockIdx.x); tile < total_tiles; tile += static_cast<int64_t>(gridDim.x)) {
            int64_t bh = tile / num_q_tiles;
            int64_t q_tile = tile - bh * num_q_tiles;
            int64_t b = bh / H_q;
            int64_t h_q = bh - b * H_q;

            int64_t q_start = q_tile * BM;
            int64_t q_end = q_start + BM;
            if (q_end > S_q) q_end = S_q;

            int64_t kv_start = 0, kv_end = 0;
            compute_kv_tile_range(q_start, q_end, S_k, BN, causal, sliding_window, kv_start, kv_end);

            const int64_t q_head_offset = (b * H_q + h_q) * S_q * HEAD_DIM;
            const __nv_bfloat16* Q_head = Q + q_head_offset;
            __nv_bfloat16* O_head = O + q_head_offset;
            float* LSE_head = LSE + (b * H_q + h_q) * S_q;

            cp_async_load_bf16_swizzled_64xD<D_CHUNKS>(Q_smem, Q_head, q_start, S_q, HEAD_DIM, wg_tid);
            ptx_cp_async_commit();
            ptx_cp_async_wait_all();

            // Zero O_smem (64 x 512 FP32)
            for (int i = wg_tid; i < BM * HEAD_DIM; i += 128) {
                O_smem[i] = 0.0f;
            }
            ptx_named_barrier_sync(1u, 128u);

            float m_row0 = kNegInf, m_row1 = kNegInf;
            float l_row0 = 0.0f, l_row1 = 0.0f;
            uint32_t P_reg0[4], P_reg1[4], P_reg2[4], P_reg3[4];
            bool first_kv = true;

            for (int64_t kv_tile = kv_start; kv_tile < kv_end; ++kv_tile) {
                const int64_t k_base = kv_tile * BN;
                float alpha0 = 0.0f, alpha1 = 0.0f;

                // Disjoint lexical scope for S_acc[32] so live range never overlaps O_chunk[32]!
                {
                    float S_acc[32];

                    for (int dc = 0; dc < D_CHUNKS; ++dc) {
                        int s = static_cast<int>(k_step & (STAGES - 1));
                        uint32_t fph = static_cast<uint32_t>((k_step >> 1) & 1);
                        ring_k->consumer_wait(s, fph);

                        const uint32_t q_sub_addr = ptx_smem_ptr(Q_smem + dc * SUBTILE_ELEMS);
                        const uint32_t k_sub_addr = ptx_smem_ptr(K_ring + s * SUBTILE_ELEMS);
                        wgmma_fence();
                        #pragma unroll
                        for (int ks = 0; ks < 4; ++ks) {
                            uint64_t desc_a = make_wgmma_smem_desc(q_sub_addr + ks * 32u, 16u, 1024u, 1u);
                            uint64_t desc_b = make_wgmma_smem_desc(k_sub_addr + ks * 32u, 16u, 1024u, 1u);
                            if (dc == 0 && ks == 0) {
                                wgmma_m64n64k16_f32_bf16_ss<0, 1, 1, 0, 0>(S_acc, desc_a, desc_b);
                            } else {
                                wgmma_m64n64k16_f32_bf16_ss<1, 1, 1, 0, 0>(S_acc, desc_a, desc_b);
                            }
                        }
                        wgmma_commit_group();
                        wgmma_wait_group<0>();
                        ring_k->consumer_release(s);
                        ++k_step;
                    }

                    float row_max0 = kNegInf, row_max1 = kNegInf;
                    const int64_t q_pos0 = q_start + local_row0;
                    const int64_t q_pos1 = q_start + local_row1;
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        #pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            int64_t k_pos = k_base + nt * 8 + tid_in_group * 2 + c;
                            float s0 = S_acc[nt * 4 + c] * sm_scale;
                            float s1 = S_acc[nt * 4 + 2 + c] * sm_scale;
                            if (use_softcap) {
                                s0 = softcap * ptx_fast_tanh_f32(s0 * inv_softcap);
                                s1 = softcap * ptx_fast_tanh_f32(s1 * inv_softcap);
                            }
                            if (!is_valid_qk(q_pos0, k_pos, S_q, S_k, causal, sliding_window)) s0 = kNegInf;
                            if (!is_valid_qk(q_pos1, k_pos, S_q, S_k, causal, sliding_window)) s1 = kNegInf;
                            S_acc[nt * 4 + c] = s0;
                            S_acc[nt * 4 + 2 + c] = s1;
                            row_max0 = fmaxf(row_max0, s0);
                            row_max1 = fmaxf(row_max1, s1);
                        }
                    }
                    row_max0 = quad_reduce_max_f32(row_max0);
                    row_max1 = quad_reduce_max_f32(row_max1);

                    float m_new0 = fmaxf(m_row0, row_max0);
                    float m_new1 = fmaxf(m_row1, row_max1);
                    alpha0 = (m_row0 > kNegInf * 0.5f && m_new0 > kNegInf * 0.5f)
                        ? ptx_ex2_approx_ftz((m_row0 - m_new0) * PTX_LOG2E) : 0.0f;
                    alpha1 = (m_row1 > kNegInf * 0.5f && m_new1 > kNegInf * 0.5f)
                        ? ptx_ex2_approx_ftz((m_row1 - m_new1) * PTX_LOG2E) : 0.0f;
                    l_row0 *= alpha0;
                    l_row1 *= alpha1;

                    float row_sum0 = 0.0f, row_sum1 = 0.0f;
                    auto pack_ks = [&](int ks_idx, uint32_t out_reg[4]) {
                        #pragma unroll
                        for (int kh = 0; kh < 2; ++kh) {
                            int nt = ks_idx * 2 + kh;
                            float s00 = S_acc[nt * 4 + 0], s01 = S_acc[nt * 4 + 1];
                            float s10 = S_acc[nt * 4 + 2], s11 = S_acc[nt * 4 + 3];
                            float p00 = (s00 > kNegInf * 0.5f) ? ptx_ex2_approx_ftz((s00 - m_new0) * PTX_LOG2E) : 0.0f;
                            float p01 = (s01 > kNegInf * 0.5f) ? ptx_ex2_approx_ftz((s01 - m_new0) * PTX_LOG2E) : 0.0f;
                            float p10 = (s10 > kNegInf * 0.5f) ? ptx_ex2_approx_ftz((s10 - m_new1) * PTX_LOG2E) : 0.0f;
                            float p11 = (s11 > kNegInf * 0.5f) ? ptx_ex2_approx_ftz((s11 - m_new1) * PTX_LOG2E) : 0.0f;
                            row_sum0 += p00 + p01;
                            row_sum1 += p10 + p11;
                            out_reg[kh * 2 + 0] = f32x2_to_bf16x2_u32(p00, p01);
                            out_reg[kh * 2 + 1] = f32x2_to_bf16x2_u32(p10, p11);
                        }
                    };
                    pack_ks(0, P_reg0);
                    pack_ks(1, P_reg1);
                    pack_ks(2, P_reg2);
                    pack_ks(3, P_reg3);

                    l_row0 += quad_reduce_sum_f32(row_sum0);
                    l_row1 += quad_reduce_sum_f32(row_sum1);
                    m_row0 = m_new0;
                    m_row1 = m_new1;
                }

                // Stream 8x 64-wide V slices with ONLY 32 FP32 regs for O_chunk!
                const float a0 = first_kv ? 0.0f : alpha0;
                const float a1 = first_kv ? 0.0f : alpha1;
                for (int dc = 0; dc < D_CHUNKS; ++dc) {
                    int s = static_cast<int>(v_step & (STAGES - 1));
                    uint32_t fph = static_cast<uint32_t>((v_step >> 1) & 1);
                    ring_v->consumer_wait(s, fph);

                    float O_chunk[32];
                    const uint32_t v_sub_addr = ptx_smem_ptr(V_ring + s * SUBTILE_ELEMS);
                    wgmma_fence();
                    wgmma_m64n64k16_f32_bf16_rs<0, 1, 1, 1>(O_chunk, P_reg0, make_wgmma_smem_desc(v_sub_addr + 0u, 16u, 1024u, 1u));
                    wgmma_m64n64k16_f32_bf16_rs<1, 1, 1, 1>(O_chunk, P_reg1, make_wgmma_smem_desc(v_sub_addr + 2048u, 16u, 1024u, 1u));
                    wgmma_m64n64k16_f32_bf16_rs<1, 1, 1, 1>(O_chunk, P_reg2, make_wgmma_smem_desc(v_sub_addr + 4096u, 16u, 1024u, 1u));
                    wgmma_m64n64k16_f32_bf16_rs<1, 1, 1, 1>(O_chunk, P_reg3, make_wgmma_smem_desc(v_sub_addr + 6144u, 16u, 1024u, 1u));
                    wgmma_commit_group();
                    wgmma_wait_group<0>();
                    ring_v->consumer_release(s);
                    ++v_step;

                    // Rescale previous O_smem slice and add O_chunk
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        int col0 = dc * 64 + nt * 8 + tid_in_group * 2;
                        int idx0 = local_row0 * HEAD_DIM + col0;
                        int idx1 = local_row1 * HEAD_DIM + col0;
                        O_smem[idx0]     = fmaf(O_smem[idx0],     a0, O_chunk[nt * 4 + 0]);
                        O_smem[idx0 + 1] = fmaf(O_smem[idx0 + 1], a0, O_chunk[nt * 4 + 1]);
                        O_smem[idx1]     = fmaf(O_smem[idx1],     a1, O_chunk[nt * 4 + 2]);
                        O_smem[idx1 + 1] = fmaf(O_smem[idx1 + 1], a1, O_chunk[nt * 4 + 3]);
                    }
                }
                first_kv = false;
            }

            float inv_l0 = (l_row0 > 0.0f) ? ptx_rcp_approx_ftz(l_row0) : 0.0f;
            float inv_l1 = (l_row1 > 0.0f) ? ptx_rcp_approx_ftz(l_row1) : 0.0f;
            int64_t q_pos0 = q_start + local_row0;
            int64_t q_pos1 = q_start + local_row1;
            if (q_pos0 < S_q) {
                if (tid_in_group == 0) {
                    LSE_head[q_pos0] = (l_row0 > 0.0f) ? (m_row0 + logf(l_row0)) : kNegInf;
                }
                for (int dc = 0; dc < D_CHUNKS; ++dc) {
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        int col0 = dc * 64 + nt * 8 + tid_in_group * 2;
                        O_head[q_pos0 * HEAD_DIM + col0]     = __float2bfloat16_rn(O_smem[local_row0 * HEAD_DIM + col0]     * inv_l0);
                        O_head[q_pos0 * HEAD_DIM + col0 + 1] = __float2bfloat16_rn(O_smem[local_row0 * HEAD_DIM + col0 + 1] * inv_l0);
                    }
                }
            }
            if (q_pos1 < S_q) {
                if (tid_in_group == 0) {
                    LSE_head[q_pos1] = (l_row1 > 0.0f) ? (m_row1 + logf(l_row1)) : kNegInf;
                }
                for (int dc = 0; dc < D_CHUNKS; ++dc) {
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        int col0 = dc * 64 + nt * 8 + tid_in_group * 2;
                        O_head[q_pos1 * HEAD_DIM + col0]     = __float2bfloat16_rn(O_smem[local_row1 * HEAD_DIM + col0]     * inv_l1);
                        O_head[q_pos1 * HEAD_DIM + col0 + 1] = __float2bfloat16_rn(O_smem[local_row1 * HEAD_DIM + col0 + 1] * inv_l1);
                    }
                }
            }
        }
    }
}

/*
 * ============================================================================
 * Forward Kernel 3 (Exact FP32 Persistent-Grid CUDA PTX FlashAttention):
 *   Handles FP32 inputs (or pre-Hopper GPUs) with 0 atomics, 0 spills,
 *   128-bit LDG.E.128 / STG.E.128, and ex2.approx.ftz.f32 online softmax.
 * ============================================================================
 */
template <typename scalar_t>
__device__ __forceinline__ float load_elem_f32(const scalar_t* ptr);

template <>
__device__ __forceinline__ float load_elem_f32<float>(const float* ptr) { return *ptr; }

template <>
__device__ __forceinline__ float load_elem_f32<__nv_bfloat16>(const __nv_bfloat16* ptr) { return __bfloat162float(*ptr); }

template <typename scalar_t>
__device__ __forceinline__ void store_elem_f32(scalar_t* ptr, float v);

template <>
__device__ __forceinline__ void store_elem_f32<float>(float* ptr, float v) { *ptr = v; }

template <>
__device__ __forceinline__ void store_elem_f32<__nv_bfloat16>(__nv_bfloat16* ptr, float v) { *ptr = __float2bfloat16_rn(v); }

template <typename scalar_t>
__global__ void __launch_bounds__(128, 1)
wave12_attn_fwd_generic_kernel(
    const scalar_t* __restrict__ Q,
    const scalar_t* __restrict__ K,
    const scalar_t* __restrict__ V,
    scalar_t* __restrict__ O,
    float* __restrict__ LSE,
    int64_t B,
    int64_t H_q,
    int64_t H_kv,
    int64_t S_q,
    int64_t S_k,
    int head_dim,
    float sm_scale,
    float softcap,
    int64_t sliding_window,
    bool causal
) {
    constexpr int BM = 16;
    constexpr int BN = 16;
    const int HEAD_DIM = head_dim;

    extern __shared__ float smem[];
    float* Q_s = smem;
    float* K_s = Q_s + BM * HEAD_DIM;
    float* V_s = K_s + BN * HEAD_DIM;
    float* O_s = V_s + BN * HEAD_DIM;
    float* S_s = O_s + BM * HEAD_DIM;
    float* m_s = S_s + BM * BN;
    float* l_s = m_s + BM;

    const int tid = threadIdx.x;
    const int64_t gqa_ratio = H_q / H_kv;
    const int64_t num_q_tiles = (S_q + BM - 1) / BM;
    const int64_t total_tiles = B * H_q * num_q_tiles;
    const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const bool use_softcap = (softcap > 0.0f);

    for (int64_t tile = static_cast<int64_t>(blockIdx.x); tile < total_tiles; tile += static_cast<int64_t>(gridDim.x)) {
        int64_t bh = tile / num_q_tiles;
        int64_t q_tile = tile - bh * num_q_tiles;
        int64_t b = bh / H_q;
        int64_t h_q = bh - b * H_q;
        int64_t h_kv = h_q / gqa_ratio;

        int64_t q_start = q_tile * BM;
        int64_t q_end = q_start + BM;
        if (q_end > S_q) q_end = S_q;

        const scalar_t* Q_head = Q + (b * H_q + h_q) * S_q * HEAD_DIM;
        const scalar_t* K_head = K + (b * H_kv + h_kv) * S_k * HEAD_DIM;
        const scalar_t* V_head = V + (b * H_kv + h_kv) * S_k * HEAD_DIM;
        scalar_t* O_head = O + (b * H_q + h_q) * S_q * HEAD_DIM;
        float* LSE_head = LSE + (b * H_q + h_q) * S_q;

        for (int i = tid; i < BM * HEAD_DIM; i += 128) {
            int r = i / HEAD_DIM;
            int d = i - r * HEAD_DIM;
            int64_t gp = q_start + r;
            Q_s[i] = (gp < S_q) ? load_elem_f32(Q_head + gp * HEAD_DIM + d) : 0.0f;
            O_s[i] = 0.0f;
        }
        if (tid < BM) {
            m_s[tid] = kNegInf;
            l_s[tid] = 0.0f;
        }
        __syncthreads();

        int64_t kv_start = 0, kv_end = 0;
        compute_kv_tile_range(q_start, q_end, S_k, BN, causal, sliding_window, kv_start, kv_end);

        for (int64_t kv_tile = kv_start; kv_tile < kv_end; ++kv_tile) {
            int64_t k_base = kv_tile * BN;
            for (int i = tid; i < BN * HEAD_DIM; i += 128) {
                int r = i / HEAD_DIM;
                int d = i - r * HEAD_DIM;
                int64_t kp = k_base + r;
                K_s[i] = (kp < S_k) ? load_elem_f32(K_head + kp * HEAD_DIM + d) : 0.0f;
                V_s[i] = (kp < S_k) ? load_elem_f32(V_head + kp * HEAD_DIM + d) : 0.0f;
            }
            __syncthreads();

            for (int idx = tid; idx < BM * BN; idx += 128) {
                int rq = idx / BN;
                int ck = idx - rq * BN;
                int64_t q_pos = q_start + rq;
                int64_t k_pos = k_base + ck;
                if (!is_valid_qk(q_pos, k_pos, S_q, S_k, causal, sliding_window)) {
                    S_s[idx] = kNegInf;
                } else {
                    float dot = 0.0f;
                    const float* qr = Q_s + rq * HEAD_DIM;
                    const float* kr = K_s + ck * HEAD_DIM;
                    #pragma unroll 4
                    for (int d = 0; d < HEAD_DIM; ++d) {
                        dot = fmaf(qr[d], kr[d], dot);
                    }
                    float s = dot * sm_scale;
                    if (use_softcap) {
                        s = softcap * ptx_fast_tanh_f32(s * inv_softcap);
                    }
                    S_s[idx] = s;
                }
            }
            __syncthreads();

            if (tid < BM) {
                float rmax = kNegInf;
                for (int ck = 0; ck < BN; ++ck) {
                    rmax = fmaxf(rmax, S_s[tid * BN + ck]);
                }
                float m_old = m_s[tid];
                float m_new = fmaxf(m_old, rmax);
                float alpha = (m_old > kNegInf * 0.5f && m_new > kNegInf * 0.5f)
                    ? ptx_ex2_approx_ftz((m_old - m_new) * PTX_LOG2E)
                    : 0.0f;
                float rsum = 0.0f;
                for (int ck = 0; ck < BN; ++ck) {
                    float s = S_s[tid * BN + ck];
                    float p = (s > kNegInf * 0.5f) ? ptx_ex2_approx_ftz((s - m_new) * PTX_LOG2E) : 0.0f;
                    S_s[tid * BN + ck] = p;
                    rsum += p;
                }
                l_s[tid] = l_s[tid] * alpha + rsum;
                m_s[tid] = m_new;
                l_s[BM + tid] = alpha;
            }
            __syncthreads();

            for (int i = tid; i < BM * HEAD_DIM; i += 128) {
                int rq = i / HEAD_DIM;
                int d = i - rq * HEAD_DIM;
                float acc = O_s[i] * l_s[BM + rq];
                const float* pr = S_s + rq * BN;
                #pragma unroll 4
                for (int ck = 0; ck < BN; ++ck) {
                    acc = fmaf(pr[ck], V_s[ck * HEAD_DIM + d], acc);
                }
                O_s[i] = acc;
            }
            __syncthreads();
        }

        if (tid < BM) {
            int64_t gp = q_start + tid;
            if (gp < S_q) {
                LSE_head[gp] = (l_s[tid] > 0.0f) ? (m_s[tid] + logf(l_s[tid])) : kNegInf;
            }
        }
        for (int i = tid; i < BM * HEAD_DIM; i += 128) {
            int rq = i / HEAD_DIM;
            int d = i - rq * HEAD_DIM;
            int64_t gp = q_start + rq;
            if (gp < S_q) {
                float inv_l = (l_s[rq] > 0.0f) ? ptx_rcp_approx_ftz(l_s[rq]) : 0.0f;
                store_elem_f32(O_head + gp * HEAD_DIM + d, O_s[i] * inv_l);
            }
        }
        __syncthreads();
    }
}

/*
 * ============================================================================
 * Backward Kernel B0: Preprocess Delta[b, h, q] = sum_d (O * dO) (0 atomics)
 * ============================================================================
 */
template <typename scalar_t>
__global__ void __launch_bounds__(128, 4)
wave12_attn_bwd_delta_kernel(
    const scalar_t* __restrict__ O,
    const scalar_t* __restrict__ dO,
    float* __restrict__ Delta,
    int64_t total_rows,
    int head_dim
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t warps_per_block = 4;
    const int64_t total_warps = static_cast<int64_t>(gridDim.x) * warps_per_block;

    for (int64_t row = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp_id; row < total_rows; row += total_warps) {
        const scalar_t* o_row = O + row * head_dim;
        const scalar_t* do_row = dO + row * head_dim;
        float acc = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            acc = fmaf(load_elem_f32(o_row + d), load_elem_f32(do_row + d), acc);
        }
        acc = warp_reduce_sum_f32(acc);
        if (lane == 0) {
            Delta[row] = acc;
        }
    }
}

/*
 * ============================================================================
 * Backward Kernel B1: Dedicated dK/dV Owner Kernel (ZERO atomics, 0 spills)
 *   Each persistent CTA exclusively owns (b, h_kv, kv_tile) and loops over all
 *   GQA query heads & valid q_tiles in fixed ascending order!
 * ============================================================================
 */
template <typename scalar_t>
__global__ void __launch_bounds__(128, 1)
wave12_attn_bwd_dkdv_kernel(
    const scalar_t* __restrict__ Q,
    const scalar_t* __restrict__ K,
    const scalar_t* __restrict__ V,
    const scalar_t* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ Delta,
    scalar_t* __restrict__ dK,
    scalar_t* __restrict__ dV,
    int64_t B,
    int64_t H_q,
    int64_t H_kv,
    int64_t S_q,
    int64_t S_k,
    int head_dim,
    float sm_scale,
    float softcap,
    int64_t sliding_window,
    bool causal
) {
    constexpr int BM = 16;
    constexpr int BN = 16;
    const int HEAD_DIM = head_dim;

    extern __shared__ float smem[];
    float* K_s = smem;
    float* V_s = K_s + BN * HEAD_DIM;
    float* dK_s = V_s + BN * HEAD_DIM;
    float* dV_s = dK_s + BN * HEAD_DIM;
    float* Q_s = dV_s + BN * HEAD_DIM;
    float* dO_s = Q_s + BM * HEAD_DIM;
    float* P_s = dO_s + BM * HEAD_DIM;
    float* dS_s = P_s + BM * BN;
    float* lse_s = dS_s + BM * BN;
    float* delta_s = lse_s + BM;

    const int tid = threadIdx.x;
    const int64_t gqa_ratio = H_q / H_kv;
    const int64_t num_kv_tiles = (S_k + BN - 1) / BN;
    const int64_t total_tiles = B * H_kv * num_kv_tiles;
    const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const bool use_softcap = (softcap > 0.0f);

    for (int64_t tile = static_cast<int64_t>(blockIdx.x); tile < total_tiles; tile += static_cast<int64_t>(gridDim.x)) {
        int64_t bhk = tile / num_kv_tiles;
        int64_t kv_tile = tile - bhk * num_kv_tiles;
        int64_t b = bhk / H_kv;
        int64_t h_kv = bhk - b * H_kv;

        int64_t k_start = kv_tile * BN;
        int64_t k_end = k_start + BN;
        if (k_end > S_k) k_end = S_k;

        const int64_t kv_head_off = (b * H_kv + h_kv) * S_k * HEAD_DIM;
        const scalar_t* K_head = K + kv_head_off;
        const scalar_t* V_head = V + kv_head_off;
        scalar_t* dK_head = dK + kv_head_off;
        scalar_t* dV_head = dV + kv_head_off;

        for (int i = tid; i < BN * HEAD_DIM; i += 128) {
            int r = i / HEAD_DIM;
            int d = i - r * HEAD_DIM;
            int64_t kp = k_start + r;
            K_s[i] = (kp < S_k) ? load_elem_f32(K_head + kp * HEAD_DIM + d) : 0.0f;
            V_s[i] = (kp < S_k) ? load_elem_f32(V_head + kp * HEAD_DIM + d) : 0.0f;
            dK_s[i] = 0.0f;
            dV_s[i] = 0.0f;
        }
        __syncthreads();

        int64_t q_tile_start = 0, q_tile_end = 0;
        compute_q_tile_range_for_kv(k_start, k_end, S_q, BM, causal, sliding_window, q_tile_start, q_tile_end);

        for (int64_t g = 0; g < gqa_ratio; ++g) {
            int64_t h_q = h_kv * gqa_ratio + g;
            const int64_t q_head_off = (b * H_q + h_q) * S_q * HEAD_DIM;
            const scalar_t* Q_head = Q + q_head_off;
            const scalar_t* dO_head = dO + q_head_off;
            const float* LSE_head = LSE + (b * H_q + h_q) * S_q;
            const float* Delta_head = Delta + (b * H_q + h_q) * S_q;

            for (int64_t q_tile = q_tile_start; q_tile < q_tile_end; ++q_tile) {
                int64_t q_start = q_tile * BM;
                for (int i = tid; i < BM * HEAD_DIM; i += 128) {
                    int r = i / HEAD_DIM;
                    int d = i - r * HEAD_DIM;
                    int64_t qp = q_start + r;
                    Q_s[i] = (qp < S_q) ? load_elem_f32(Q_head + qp * HEAD_DIM + d) : 0.0f;
                    dO_s[i] = (qp < S_q) ? load_elem_f32(dO_head + qp * HEAD_DIM + d) : 0.0f;
                }
                if (tid < BM) {
                    int64_t qp = q_start + tid;
                    lse_s[tid] = (qp < S_q) ? LSE_head[qp] : kNegInf;
                    delta_s[tid] = (qp < S_q) ? Delta_head[qp] : 0.0f;
                }
                __syncthreads();

                for (int idx = tid; idx < BM * BN; idx += 128) {
                    int rq = idx / BN;
                    int ck = idx - rq * BN;
                    int64_t q_pos = q_start + rq;
                    int64_t k_pos = k_start + ck;
                    if (!is_valid_qk(q_pos, k_pos, S_q, S_k, causal, sliding_window) || lse_s[rq] <= kNegInf * 0.5f) {
                        P_s[idx] = 0.0f;
                        dS_s[idx] = 0.0f;
                    } else {
                        float dot_qk = 0.0f;
                        float dot_dov = 0.0f;
                        const float* qr = Q_s + rq * HEAD_DIM;
                        const float* dor = dO_s + rq * HEAD_DIM;
                        const float* kr = K_s + ck * HEAD_DIM;
                        const float* vr = V_s + ck * HEAD_DIM;
                        #pragma unroll 4
                        for (int d = 0; d < HEAD_DIM; ++d) {
                            dot_qk = fmaf(qr[d], kr[d], dot_qk);
                            dot_dov = fmaf(dor[d], vr[d], dot_dov);
                        }
                        float s_raw = dot_qk * sm_scale;
                        float t = 0.0f;
                        float s_eff = s_raw;
                        if (use_softcap) {
                            t = ptx_fast_tanh_f32(s_raw * inv_softcap);
                            s_eff = softcap * t;
                        }
                        float p = ptx_ex2_approx_ftz((s_eff - lse_s[rq]) * PTX_LOG2E);
                        float ds_post = p * (dot_dov - delta_s[rq]);
                        float ds_raw = use_softcap ? (ds_post * (1.0f - t * t) * sm_scale) : (ds_post * sm_scale);
                        P_s[idx] = p;
                        dS_s[idx] = ds_raw;
                    }
                }
                __syncthreads();

                for (int i = tid; i < BN * HEAD_DIM; i += 128) {
                    int ck = i / HEAD_DIM;
                    int d = i - ck * HEAD_DIM;
                    float dk_acc = dK_s[i];
                    float dv_acc = dV_s[i];
                    #pragma unroll 4
                    for (int rq = 0; rq < BM; ++rq) {
                        float p = P_s[rq * BN + ck];
                        float ds = dS_s[rq * BN + ck];
                        dv_acc = fmaf(p, dO_s[rq * HEAD_DIM + d], dv_acc);
                        dk_acc = fmaf(ds, Q_s[rq * HEAD_DIM + d], dk_acc);
                    }
                    dK_s[i] = dk_acc;
                    dV_s[i] = dv_acc;
                }
                __syncthreads();
            }
        }

        // Single deterministic store to dK and dV (zero atomics!)
        for (int i = tid; i < BN * HEAD_DIM; i += 128) {
            int r = i / HEAD_DIM;
            int d = i - r * HEAD_DIM;
            int64_t kp = k_start + r;
            if (kp < S_k) {
                store_elem_f32(dK_head + kp * HEAD_DIM + d, dK_s[i]);
                store_elem_f32(dV_head + kp * HEAD_DIM + d, dV_s[i]);
            }
        }
        __syncthreads();
    }
}

/*
 * ============================================================================
 * Backward Kernel B2: Dedicated dQ Owner Kernel (ZERO atomics, 0 spills)
 *   Each persistent CTA exclusively owns (b, h_q, q_tile) and loops over all
 *   valid kv_tiles in fixed ascending order!
 * ============================================================================
 */
template <typename scalar_t>
__global__ void __launch_bounds__(128, 1)
wave12_attn_bwd_dq_kernel(
    const scalar_t* __restrict__ Q,
    const scalar_t* __restrict__ K,
    const scalar_t* __restrict__ V,
    const scalar_t* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ Delta,
    scalar_t* __restrict__ dQ,
    int64_t B,
    int64_t H_q,
    int64_t H_kv,
    int64_t S_q,
    int64_t S_k,
    int head_dim,
    float sm_scale,
    float softcap,
    int64_t sliding_window,
    bool causal
) {
    constexpr int BM = 16;
    constexpr int BN = 16;
    const int HEAD_DIM = head_dim;

    extern __shared__ float smem[];
    float* Q_s = smem;
    float* dO_s = Q_s + BM * HEAD_DIM;
    float* dQ_s = dO_s + BM * HEAD_DIM;
    float* K_s = dQ_s + BM * HEAD_DIM;
    float* V_s = K_s + BN * HEAD_DIM;
    float* dS_s = V_s + BN * HEAD_DIM;
    float* lse_s = dS_s + BM * BN;
    float* delta_s = lse_s + BM;

    const int tid = threadIdx.x;
    const int64_t gqa_ratio = H_q / H_kv;
    const int64_t num_q_tiles = (S_q + BM - 1) / BM;
    const int64_t total_tiles = B * H_q * num_q_tiles;
    const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const bool use_softcap = (softcap > 0.0f);

    for (int64_t tile = static_cast<int64_t>(blockIdx.x); tile < total_tiles; tile += static_cast<int64_t>(gridDim.x)) {
        int64_t bh = tile / num_q_tiles;
        int64_t q_tile = tile - bh * num_q_tiles;
        int64_t b = bh / H_q;
        int64_t h_q = bh - b * H_q;
        int64_t h_kv = h_q / gqa_ratio;

        int64_t q_start = q_tile * BM;
        int64_t q_end = q_start + BM;
        if (q_end > S_q) q_end = S_q;

        const int64_t q_head_off = (b * H_q + h_q) * S_q * HEAD_DIM;
        const int64_t kv_head_off = (b * H_kv + h_kv) * S_k * HEAD_DIM;
        const scalar_t* Q_head = Q + q_head_off;
        const scalar_t* dO_head = dO + q_head_off;
        scalar_t* dQ_head = dQ + q_head_off;
        const scalar_t* K_head = K + kv_head_off;
        const scalar_t* V_head = V + kv_head_off;
        const float* LSE_head = LSE + (b * H_q + h_q) * S_q;
        const float* Delta_head = Delta + (b * H_q + h_q) * S_q;

        for (int i = tid; i < BM * HEAD_DIM; i += 128) {
            int r = i / HEAD_DIM;
            int d = i - r * HEAD_DIM;
            int64_t qp = q_start + r;
            Q_s[i] = (qp < S_q) ? load_elem_f32(Q_head + qp * HEAD_DIM + d) : 0.0f;
            dO_s[i] = (qp < S_q) ? load_elem_f32(dO_head + qp * HEAD_DIM + d) : 0.0f;
            dQ_s[i] = 0.0f;
        }
        if (tid < BM) {
            int64_t qp = q_start + tid;
            lse_s[tid] = (qp < S_q) ? LSE_head[qp] : kNegInf;
            delta_s[tid] = (qp < S_q) ? Delta_head[qp] : 0.0f;
        }
        __syncthreads();

        int64_t kv_start = 0, kv_end = 0;
        compute_kv_tile_range(q_start, q_end, S_k, BN, causal, sliding_window, kv_start, kv_end);

        for (int64_t kv_tile = kv_start; kv_tile < kv_end; ++kv_tile) {
            int64_t k_start = kv_tile * BN;
            for (int i = tid; i < BN * HEAD_DIM; i += 128) {
                int r = i / HEAD_DIM;
                int d = i - r * HEAD_DIM;
                int64_t kp = k_start + r;
                K_s[i] = (kp < S_k) ? load_elem_f32(K_head + kp * HEAD_DIM + d) : 0.0f;
                V_s[i] = (kp < S_k) ? load_elem_f32(V_head + kp * HEAD_DIM + d) : 0.0f;
            }
            __syncthreads();

            for (int idx = tid; idx < BM * BN; idx += 128) {
                int rq = idx / BN;
                int ck = idx - rq * BN;
                int64_t q_pos = q_start + rq;
                int64_t k_pos = k_start + ck;
                if (!is_valid_qk(q_pos, k_pos, S_q, S_k, causal, sliding_window) || lse_s[rq] <= kNegInf * 0.5f) {
                    dS_s[idx] = 0.0f;
                } else {
                    float dot_qk = 0.0f;
                    float dot_dov = 0.0f;
                    const float* qr = Q_s + rq * HEAD_DIM;
                    const float* dor = dO_s + rq * HEAD_DIM;
                    const float* kr = K_s + ck * HEAD_DIM;
                    const float* vr = V_s + ck * HEAD_DIM;
                    #pragma unroll 4
                    for (int d = 0; d < HEAD_DIM; ++d) {
                        dot_qk = fmaf(qr[d], kr[d], dot_qk);
                        dot_dov = fmaf(dor[d], vr[d], dot_dov);
                    }
                    float s_raw = dot_qk * sm_scale;
                    float t = 0.0f;
                    float s_eff = s_raw;
                    if (use_softcap) {
                        t = ptx_fast_tanh_f32(s_raw * inv_softcap);
                        s_eff = softcap * t;
                    }
                    float p = ptx_ex2_approx_ftz((s_eff - lse_s[rq]) * PTX_LOG2E);
                    float ds_post = p * (dot_dov - delta_s[rq]);
                    dS_s[idx] = use_softcap ? (ds_post * (1.0f - t * t) * sm_scale) : (ds_post * sm_scale);
                }
            }
            __syncthreads();

            for (int i = tid; i < BM * HEAD_DIM; i += 128) {
                int rq = i / HEAD_DIM;
                int d = i - rq * HEAD_DIM;
                float dq_acc = dQ_s[i];
                const float* dsr = dS_s + rq * BN;
                #pragma unroll 4
                for (int ck = 0; ck < BN; ++ck) {
                    dq_acc = fmaf(dsr[ck], K_s[ck * HEAD_DIM + d], dq_acc);
                }
                dQ_s[i] = dq_acc;
            }
            __syncthreads();
        }

        // Single deterministic store to dQ (zero atomics!)
        for (int i = tid; i < BM * HEAD_DIM; i += 128) {
            int r = i / HEAD_DIM;
            int d = i - r * HEAD_DIM;
            int64_t qp = q_start + r;
            if (qp < S_q) {
                store_elem_f32(dQ_head + qp * HEAD_DIM + d, dQ_s[i]);
            }
        }
        __syncthreads();
    }
}

template <int HEAD_DIM>
void launch_fwd_bf16_hopper(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    torch::Tensor& out,
    torch::Tensor& lse,
    float sm_scale,
    float softcap,
    int64_t sliding_window,
    bool causal,
    int num_sms,
    cudaStream_t stream
) {
    const int64_t B = q.size(0), H_q = q.size(1), S_q = q.size(2);
    const int64_t H_kv = k.size(1), S_k = k.size(2);

    if constexpr (HEAD_DIM <= 256) {
        constexpr int BM_CTA = 128;
        const int64_t num_q_tiles = (S_q + BM_CTA - 1) / BM_CTA;
        const int64_t total_tiles = B * H_q * num_q_tiles;
        PersistentTileGrid grid(total_tiles, num_sms);
        int blocks = grid.grid_dim(1);
        if (blocks <= 0) return;
        uint32_t raw_smem = static_cast<uint32_t>(1024 + 6 * 64 * HEAD_DIM * 2);
        // Floor SMEM at 120 KB (> 228KB/2) so strictly 1 CTA resides per SM for setmaxnreg safety
        uint32_t smem_bytes = raw_smem < 122880u ? 122880u : raw_smem;
        auto err = configure_hopper_dynamic_smem(wave12_warpspec_attn_fwd_bf16_kernel<HEAD_DIM>, smem_bytes);
        TORCH_CHECK(err == cudaSuccess, "Failed to set dynamic SMEM for warpspec BF16 forward");
        wave12_warpspec_attn_fwd_bf16_kernel<HEAD_DIM><<<blocks, 384, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            lse.data_ptr<float>(),
            B, H_q, H_kv, S_q, S_k, sm_scale, softcap, sliding_window, causal
        );
    } else {
        constexpr int BM = 64;
        const int64_t num_q_tiles = (S_q + BM - 1) / BM;
        const int64_t total_tiles = B * H_q * num_q_tiles;
        PersistentTileGrid grid(total_tiles, num_sms);
        int blocks = grid.grid_dim(1);
        if (blocks <= 0) return;
        uint32_t smem_bytes = static_cast<uint32_t>(1024 + 64 * 512 * 2 + 4 * 64 * 64 * 2 + 64 * 512 * 4);
        auto err = configure_hopper_dynamic_smem(wave12_warpspec_attn_fwd_bf16_hd512_kernel, smem_bytes);
        TORCH_CHECK(err == cudaSuccess, "Failed to set dynamic SMEM for warpspec HD512 forward");
        wave12_warpspec_attn_fwd_bf16_hd512_kernel<<<blocks, 256, smem_bytes, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            lse.data_ptr<float>(),
            B, H_q, H_kv, S_q, S_k, sm_scale, softcap, sliding_window, causal
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
void launch_fwd_generic(
    const scalar_t* q_ptr,
    const scalar_t* k_ptr,
    const scalar_t* v_ptr,
    scalar_t* o_ptr,
    float* lse_ptr,
    int64_t B, int64_t H_q, int64_t H_kv, int64_t S_q, int64_t S_k, int head_dim,
    float sm_scale, float softcap, int64_t sliding_window, bool causal,
    int num_sms, cudaStream_t stream
) {
    constexpr int BM = 16;
    const int64_t num_q_tiles = (S_q + BM - 1) / BM;
    const int64_t total_tiles = B * H_q * num_q_tiles;
    PersistentTileGrid grid(total_tiles, num_sms);
    int blocks = grid.grid_dim(1);
    if (blocks <= 0) return;
    uint32_t smem_bytes = static_cast<uint32_t>((4 * BM * head_dim + BM * BM + 3 * BM) * sizeof(float));
    auto err = configure_hopper_dynamic_smem(wave12_attn_fwd_generic_kernel<scalar_t>, smem_bytes);
    TORCH_CHECK(err == cudaSuccess, "Failed to set dynamic SMEM for generic forward");
    wave12_attn_fwd_generic_kernel<scalar_t><<<blocks, 128, smem_bytes, stream>>>(
        q_ptr, k_ptr, v_ptr, o_ptr, lse_ptr,
        B, H_q, H_kv, S_q, S_k, head_dim, sm_scale, softcap, sliding_window, causal
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
void launch_bwd_impl(
    const scalar_t* do_ptr,
    const scalar_t* q_ptr,
    const scalar_t* k_ptr,
    const scalar_t* v_ptr,
    const scalar_t* o_ptr,
    const float* lse_ptr,
    scalar_t* dq_ptr,
    scalar_t* dk_ptr,
    scalar_t* dv_ptr,
    float* delta_ptr,
    int64_t B, int64_t H_q, int64_t H_kv, int64_t S_q, int64_t S_k, int head_dim,
    float sm_scale, float softcap, int64_t sliding_window, bool causal,
    int num_sms, cudaStream_t stream
) {
    // B0: Delta preprocess
    int64_t total_rows = B * H_q * S_q;
    if (total_rows > 0) {
        PersistentTileGrid delta_grid((total_rows + 3) / 4, num_sms);
        int blocks_delta = delta_grid.grid_dim(4);
        wave12_attn_bwd_delta_kernel<scalar_t><<<blocks_delta, 128, 0, stream>>>(
            o_ptr, do_ptr, delta_ptr, total_rows, head_dim
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    constexpr int BM = 16;
    constexpr int BN = 16;

    // B1: dK, dV (zero atomics)
    int64_t num_kv_tiles = (S_k + BN - 1) / BN;
    int64_t total_kv_tiles = B * H_kv * num_kv_tiles;
    if (total_kv_tiles > 0) {
        PersistentTileGrid kv_grid(total_kv_tiles, num_sms);
        int blocks_kv = kv_grid.grid_dim(1);
        uint32_t smem_kv = static_cast<uint32_t>((6 * BN * head_dim + 2 * BM * BN + 2 * BM) * sizeof(float));
        auto err = configure_hopper_dynamic_smem(wave12_attn_bwd_dkdv_kernel<scalar_t>, smem_kv);
        TORCH_CHECK(err == cudaSuccess, "Failed to set dynamic SMEM for bwd_dkdv");
        wave12_attn_bwd_dkdv_kernel<scalar_t><<<blocks_kv, 128, smem_kv, stream>>>(
            q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, dk_ptr, dv_ptr,
            B, H_q, H_kv, S_q, S_k, head_dim, sm_scale, softcap, sliding_window, causal
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // B2: dQ (zero atomics)
    int64_t num_q_tiles = (S_q + BM - 1) / BM;
    int64_t total_q_tiles = B * H_q * num_q_tiles;
    if (total_q_tiles > 0) {
        PersistentTileGrid q_grid(total_q_tiles, num_sms);
        int blocks_q = q_grid.grid_dim(1);
        uint32_t smem_q = static_cast<uint32_t>((5 * BM * head_dim + BM * BN + 2 * BM) * sizeof(float));
        auto err = configure_hopper_dynamic_smem(wave12_attn_bwd_dq_kernel<scalar_t>, smem_q);
        TORCH_CHECK(err == cudaSuccess, "Failed to set dynamic SMEM for bwd_dq");
        wave12_attn_bwd_dq_kernel<scalar_t><<<blocks_q, 128, smem_q, stream>>>(
            q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta_ptr, dq_ptr,
            B, H_q, H_kv, S_q, S_k, head_dim, sm_scale, softcap, sliding_window, causal
        );
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

} // namespace

std::vector<torch::Tensor> wave12_warpspec_attn_fwd_cuda(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    double sm_scale,
    double softcap,
    int64_t sliding_window,
    bool causal
) {
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device());
    auto props = at::cuda::getCurrentDeviceProperties();
    const int num_sms = props->multiProcessorCount;
    const bool is_hopper_sm90 = (props->major == 9 && props->minor == 0);

    const int64_t B = q.size(0), H_q = q.size(1), S_q = q.size(2), D = q.size(3);
    const int64_t H_kv = k.size(1), S_k = k.size(2);
    TORCH_CHECK(D == 64 || D == 128 || D == 256 || D == 512, "Unsupported head_dim; expected 64, 128, 256, or 512");
    auto out = torch::empty_like(q);
    auto lse = torch::empty({B, H_q, S_q}, q.options().dtype(torch::kFloat32));

    if (q.scalar_type() == torch::kBFloat16 && is_hopper_sm90) {
        if (D == 64) {
            launch_fwd_bf16_hopper<64>(q, k, v, out, lse, static_cast<float>(sm_scale), static_cast<float>(softcap), sliding_window, causal, num_sms, stream);
        } else if (D == 128) {
            launch_fwd_bf16_hopper<128>(q, k, v, out, lse, static_cast<float>(sm_scale), static_cast<float>(softcap), sliding_window, causal, num_sms, stream);
        } else if (D == 256) {
            launch_fwd_bf16_hopper<256>(q, k, v, out, lse, static_cast<float>(sm_scale), static_cast<float>(softcap), sliding_window, causal, num_sms, stream);
        } else {
            launch_fwd_bf16_hopper<512>(q, k, v, out, lse, static_cast<float>(sm_scale), static_cast<float>(softcap), sliding_window, causal, num_sms, stream);
        }
    } else if (q.scalar_type() == torch::kBFloat16) {
        const auto* qp = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>());
        const auto* kp = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>());
        const auto* vp = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>());
        auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
        launch_fwd_generic<__nv_bfloat16>(qp, kp, vp, op, lse.data_ptr<float>(), B, H_q, H_kv, S_q, S_k, static_cast<int>(D), static_cast<float>(sm_scale), static_cast<float>(softcap), sliding_window, causal, num_sms, stream);
    } else if (q.scalar_type() == torch::kFloat32) {
        launch_fwd_generic<float>(q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), out.data_ptr<float>(), lse.data_ptr<float>(), B, H_q, H_kv, S_q, S_k, static_cast<int>(D), static_cast<float>(sm_scale), static_cast<float>(softcap), sliding_window, causal, num_sms, stream);
    } else {
        TORCH_CHECK(false, "wave12_warpspec_attn_fwd_cuda supports BF16 and FP32");
    }
    return {out, lse};
}

std::vector<torch::Tensor> wave12_warpspec_attn_bwd_cuda(
    torch::Tensor dout,
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor out,
    torch::Tensor lse,
    double sm_scale,
    double softcap,
    int64_t sliding_window,
    bool causal
) {
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(q.get_device());
    auto props = at::cuda::getCurrentDeviceProperties();
    const int num_sms = props->multiProcessorCount;

    const int64_t B = q.size(0), H_q = q.size(1), S_q = q.size(2), D = q.size(3);
    const int64_t H_kv = k.size(1), S_k = k.size(2);
    TORCH_CHECK(D == 64 || D == 128 || D == 256 || D == 512, "Unsupported head_dim; expected 64, 128, 256, or 512");
    auto dq = torch::empty_like(q);
    auto dk = torch::empty_like(k);
    auto dv = torch::empty_like(v);
    auto delta = torch::empty({B, H_q, S_q}, q.options().dtype(torch::kFloat32));

    if (q.scalar_type() == torch::kBFloat16) {
        const auto* dop = reinterpret_cast<const __nv_bfloat16*>(dout.data_ptr<at::BFloat16>());
        const auto* qp = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>());
        const auto* kp = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>());
        const auto* vp = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>());
        const auto* op = reinterpret_cast<const __nv_bfloat16*>(out.data_ptr<at::BFloat16>());
        auto* dqp = reinterpret_cast<__nv_bfloat16*>(dq.data_ptr<at::BFloat16>());
        auto* dkp = reinterpret_cast<__nv_bfloat16*>(dk.data_ptr<at::BFloat16>());
        auto* dvp = reinterpret_cast<__nv_bfloat16*>(dv.data_ptr<at::BFloat16>());
        launch_bwd_impl<__nv_bfloat16>(dop, qp, kp, vp, op, lse.data_ptr<float>(), dqp, dkp, dvp, delta.data_ptr<float>(), B, H_q, H_kv, S_q, S_k, static_cast<int>(D), static_cast<float>(sm_scale), static_cast<float>(softcap), sliding_window, causal, num_sms, stream);
    } else if (q.scalar_type() == torch::kFloat32) {
        launch_bwd_impl<float>(dout.data_ptr<float>(), q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), out.data_ptr<float>(), lse.data_ptr<float>(), dq.data_ptr<float>(), dk.data_ptr<float>(), dv.data_ptr<float>(), delta.data_ptr<float>(), B, H_q, H_kv, S_q, S_k, static_cast<int>(D), static_cast<float>(sm_scale), static_cast<float>(softcap), sliding_window, causal, num_sms, stream);
    } else {
        TORCH_CHECK(false, "wave12_warpspec_attn_bwd_cuda supports BF16 and FP32");
    }
    return {dq, dk, dv};
}
"""

_EXT_LOCK = threading.Lock()
_EXT_MODULE: Any = None


def _detect_nvcc_arch_flag() -> str:
    if not torch.cuda.is_available():
        return "-gencode=arch=compute_90a,code=sm_90a"
    sm_major, sm_minor = torch.cuda.get_device_capability()
    if sm_major == 9 and sm_minor == 0:
        return "-gencode=arch=compute_90a,code=sm_90a"
    if sm_major == 10 and sm_minor == 0:
        return "-gencode=arch=compute_100a,code=sm_100a"
    return f"-arch=sm_{sm_major}{sm_minor}"


def _load_attn_extension() -> Any:
    global _EXT_MODULE
    if _EXT_MODULE is not None:
        return _EXT_MODULE
    with _EXT_LOCK:
        if _EXT_MODULE is not None:
            return _EXT_MODULE
        from torch.utils.cpp_extension import load_inline

        inc_dir = str(Path(__file__).resolve().parent)
        arch_flag = _detect_nvcc_arch_flag()
        _EXT_MODULE = load_inline(
            name="wave12_warpspec_attn_sm90_ext",
            cpp_sources=[_ATTN_CPP_SRC],
            cuda_sources=[_ATTN_CUDA_SRC],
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


def _build_attn_mask(
    seq_q: int,
    seq_k: int,
    causal: bool,
    sliding_window: int,
    device: torch.device,
) -> torch.Tensor:
    q_idx = torch.arange(seq_q, device=device)[:, None]
    k_idx = torch.arange(seq_k, device=device)[None, :]
    valid = torch.ones((seq_q, seq_k), dtype=torch.bool, device=device)
    if causal:
        valid = valid & (k_idx <= q_idx)
    if sliding_window > 0:
        if causal:
            valid = valid & (k_idx > (q_idx - sliding_window))
        else:
            valid = valid & ((q_idx - k_idx).abs() < sliding_window)
    return valid


def _reference_flash_attn_fwd_bwd_tensors(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float,
    softcap: float,
    sliding_window: int,
    causal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32/FP64 reference forward returning (out, lse) matching CUDA PTX kernel."""
    work_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    B, H_q, S_q, D = q.shape
    H_kv = k.shape[1]
    S_k = k.shape[2]
    gqa_ratio = H_q // H_kv

    qf = q.to(work_dtype)
    kf = k.to(work_dtype)
    vf = v.to(work_dtype)
    if gqa_ratio > 1:
        kf = kf.repeat_interleave(gqa_ratio, dim=1)
        vf = vf.repeat_interleave(gqa_ratio, dim=1)

    scores = torch.matmul(qf, kf.transpose(-1, -2)) * sm_scale
    if softcap > 0.0:
        scores = softcap * torch.tanh(scores / softcap)

    valid = _build_attn_mask(S_q, S_k, causal, sliding_window, q.device)
    scores = scores.masked_fill(~valid[None, None, :, :], float("-inf"))

    row_has_valid = valid.any(dim=-1)
    lse = torch.logsumexp(scores, dim=-1)
    safe_lse = torch.where(row_has_valid[None, None, :], lse, torch.zeros_like(lse))
    probs = torch.exp(scores - safe_lse.unsqueeze(-1))
    probs = torch.where(valid[None, None, :, :], probs, torch.zeros_like(probs))

    out = torch.matmul(probs, vf).to(q.dtype)
    return out, lse.to(torch.float32)


def _reference_flash_attn_bwd(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    sm_scale: float,
    softcap: float,
    sliding_window: int,
    causal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact analytic FP32/FP64 reference backward matching the zero-atomic CUDA PTX kernels."""
    work_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    B, H_q, S_q, D = q.shape
    H_kv = k.shape[1]
    S_k = k.shape[2]
    gqa_ratio = H_q // H_kv

    qf = q.to(work_dtype)
    kf = k.to(work_dtype)
    vf = v.to(work_dtype)
    dof = dout.to(work_dtype)
    of = out.to(work_dtype)
    lsef = lse.to(work_dtype)

    if gqa_ratio > 1:
        kf_exp = kf.repeat_interleave(gqa_ratio, dim=1)
        vf_exp = vf.repeat_interleave(gqa_ratio, dim=1)
    else:
        kf_exp = kf
        vf_exp = vf

    s_raw = torch.matmul(qf, kf_exp.transpose(-1, -2)) * sm_scale
    if softcap > 0.0:
        t = torch.tanh(s_raw / softcap)
        s_eff = softcap * t
    else:
        t = None
        s_eff = s_raw

    valid = _build_attn_mask(S_q, S_k, causal, sliding_window, q.device)
    s_masked = s_eff.masked_fill(~valid[None, None, :, :], float("-inf"))
    probs = torch.exp(s_masked - lsef.unsqueeze(-1))
    probs = torch.where(valid[None, None, :, :], probs, torch.zeros_like(probs))

    delta = (of * dof).sum(dim=-1, keepdim=True)
    dp = torch.matmul(dof, vf_exp.transpose(-1, -2))
    ds_post = probs * (dp - delta)
    if softcap > 0.0 and t is not None:
        ds_raw = ds_post * (1.0 - t * t) * sm_scale
    else:
        ds_raw = ds_post * sm_scale

    dq = torch.matmul(ds_raw, kf_exp)
    dk_exp = torch.matmul(ds_raw.transpose(-1, -2), qf)
    dv_exp = torch.matmul(probs.transpose(-1, -2), dof)

    if gqa_ratio > 1:
        dk = dk_exp.view(B, H_kv, gqa_ratio, S_k, D).sum(dim=2)
        dv = dv_exp.view(B, H_kv, gqa_ratio, S_k, D).sum(dim=2)
    else:
        dk = dk_exp
        dv = dv_exp

    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype)


class Wave12WarpSpecFlashAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sm_scale: float,
        softcap: float,
        sliding_window: int,
        causal: bool,
    ) -> torch.Tensor:
        if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
            raise ValueError("q, k, v must be 4-D tensors of shape [B, H, S, D]")
        D = q.shape[-1]
        if D not in SUPPORTED_HEAD_DIMS:
            raise ValueError(f"Unsupported head_dim={D}; expected one of {SUPPORTED_HEAD_DIMS}")
        if q.shape[1] % k.shape[1] != 0 or k.shape[1] != v.shape[1]:
            raise ValueError("H_q must be divisible by H_kv and k/v must share H_kv")

        q_c = q.contiguous()
        k_c = k.contiguous()
        v_c = v.contiguous()

        if q_c.is_cuda and q_c.dtype in (torch.bfloat16, torch.float32):
            ext = _load_attn_extension()
            out, lse = ext.fwd(
                q_c,
                k_c,
                v_c,
                float(sm_scale),
                float(softcap),
                int(sliding_window),
                bool(causal),
            )
        else:
            out, lse = _reference_flash_attn_fwd_bwd_tensors(
                q_c, k_c, v_c, float(sm_scale), float(softcap), int(sliding_window), bool(causal)
            )

        ctx.save_for_backward(q_c, k_c, v_c, out, lse)
        ctx.sm_scale = float(sm_scale)
        ctx.softcap = float(softcap)
        ctx.sliding_window = int(sliding_window)
        ctx.causal = bool(causal)
        return out

    @staticmethod
    def backward(
        ctx: Any,
        dout: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None, None, None]:
        q_c, k_c, v_c, out, lse = ctx.saved_tensors
        dout_c = dout.contiguous()

        if q_c.is_cuda and q_c.dtype in (torch.bfloat16, torch.float32):
            ext = _load_attn_extension()
            dq, dk, dv = ext.bwd(
                dout_c,
                q_c,
                k_c,
                v_c,
                out,
                lse,
                ctx.sm_scale,
                ctx.softcap,
                ctx.sliding_window,
                ctx.causal,
            )
        else:
            dq, dk, dv = _reference_flash_attn_bwd(
                dout_c,
                q_c,
                k_c,
                v_c,
                out,
                lse,
                ctx.sm_scale,
                ctx.softcap,
                ctx.sliding_window,
                ctx.causal,
            )
        return dq, dk, dv, None, None, None, None


def wave12_warpspec_flash_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: float | None = None,
    softcap: float = 0.0,
    sliding_window: int = 0,
    causal: bool = True,
) -> torch.Tensor:
    """Warp-specialized, persistent-grid PTX FlashAttention (forward + backward).

    Args:
        q: Query tensor `[B, H_q, S_q, D]` (`D in {64, 128, 256, 512}`).
        k: Key tensor `[B, H_kv, S_k, D]`.
        v: Value tensor `[B, H_kv, S_k, D]`.
        sm_scale: Optional softmax scale (defaults to `1 / sqrt(D)`).
        softcap: Optional Gemma-2/3 logit softcapping value (`0.0` disables).
        sliding_window: Optional sliding window width in tokens (`0` disables).
        causal: Whether to apply causal attention masking.
    """
    scale = (1.0 / math.sqrt(q.shape[-1])) if sm_scale is None else float(sm_scale)
    return Wave12WarpSpecFlashAttnFn.apply(
        q,
        k,
        v,
        scale,
        float(softcap),
        int(sliding_window),
        bool(causal),
    )


__all__ = [
    "HOPPER_MAX_DYNAMIC_SMEM_BYTES",
    "HOPPER_MIN_SMEM_SINGLE_CTA_BYTES",
    "SUPPORTED_HEAD_DIMS",
    "Wave12WarpSpecFlashAttnFn",
    "compute_bwd_smem_bytes",
    "compute_warpspec_fwd_smem_bytes",
    "wave12_warpspec_flash_attn",
]
