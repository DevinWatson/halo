"""Wave-11 v2 Raw CUDA C++ + Inline PTX (sm_90a) Hopper wgmma FlashAttention Engine for Gemma-4.

100% ZERO external libraries:
- ZERO Triton, ZERO CUTLASS/CuTe, ZERO FlashAttention, ZERO Liger.
- Pure standard CUDA headers + raw sm_90a inline PTX (`wgmma.mma_async.sync.aligned.m64n64k16`,
  `cp.async.cg.shared.global.L2::128B`, `ex2.approx.ftz.f32`, `cvt.rn.bf16x2.f32`)
  compiled via `torch.utils.cpp_extension.load_inline` with:
  `-arch=sm_90a -O3 -std=c++17 --use_fast_math -Xptxas -v -lineinfo`.

v2 Silicon Overhaul (fixing H100 live telemetry findings):
- ZERO register spills (`0 B` STACK, `0 LDL`, `0 STL`) across every kernel (`W_buf` SMEM staging +
  non-unrolled softcap loop keeps peak regs <= 200 << 255 under `__launch_bounds__(256, 1)`).
- High-throughput HGMMA pipelines:
  * `hd512_fwd`: 1-pass full-512B register-resident `O` (ZERO `O_swap`!), full `64x512` 2-stage
    SMEM (`209 KB`), **16 back-to-back HGMMA**s per commit, reverse causal CTA order, `STG.E.128`.
  * `hd512_bwd_dq`: **Grid Z=1** (1-pass, 2x fewer FLOPs & HBM!), **16 back-to-back HGMMA**s per
    commit, `W_buf` SMEM staging (`225 KB`), `STG.E.128`.
  * `hd512_bwd_dkv`: **Grid Z=2** (2x fewer FLOPs & HBM vs Z=4!), 8–16 HGMMA per commit,
    `W_buf` SMEM staging (`201 KB`), `0 B` spills, `0` atomics, `STG.E.128`.
  * `swa256_fwd` / `bwd_dq` / `bwd_dkv`: ALL **1-pass Grid Z=1**, `113–169 KB` SMEM, `STG.E.128`.
- Fast cold `nvcc` compilation (< 25s): ONLY 6 heavy wgmma kernel instantiations (down from 28!).
- ZERO atomics -> 100% bitwise deterministic across repeated runs (`torch.equal`).
- Direct drop-in autograd wrappers matching `cand_E_gqa_packed_2way_hd512` and
  `gemma4_swa256_v8_triton` signatures for `wave8_single_mode.py`.
"""
from __future__ import annotations

import math
import os
import threading
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

_LOG2E_F = 1.4426950408889634
_HOPPER_MAX_SMEM_BYTES = 232_448  # 228 KB opt-in dynamic SMEM on GH100 sm_90a


# =============================================================================
# 1. Pure-Python Hopper Hardware Geometry, Swizzle & SMEM Budget Models
# =============================================================================


def encode_wgmma_smem_desc_py(
    smem_addr: int,
    lbo_bytes: int = 16,
    sbo_bytes: int = 1024,
    swizzle_mode: int = 1,
    matrix_base_offset: int = 0,
) -> int:
    """Exact 64-bit Hopper wgmma SMEM matrix descriptor bit-encoder (PTX ISA 8.4+)."""
    desc = 0
    desc |= ((smem_addr & 0x3FFFF) >> 4)
    desc |= (((lbo_bytes & 0x3FFFF) >> 4) << 16)
    desc |= (((sbo_bytes & 0x3FFFF) >> 4) << 32)
    desc |= ((matrix_base_offset & 0x7) << 49)
    desc |= ((swizzle_mode & 0x3) << 62)
    return desc


def swizzle_128b_chunk_py(row: int, chunk: int) -> int:
    """Hopper 128B swizzle bijection on 16-byte chunk index (0..7) for a given row."""
    return (chunk & 7) ^ (row & 7)


def swizzle_128b_byte_offset_py(row: int, col_bf16: int) -> int:
    """Byte offset of BF16 element (row, col_bf16) inside a 64x64 BF16 128B-swizzled slab."""
    chunk = (col_bf16 >> 3) & 7
    in_chunk = col_bf16 & 7
    chunk_phys = swizzle_128b_chunk_py(row, chunk)
    return row * 128 + chunk_phys * 16 + in_chunk * 2


def wgmma_m64n64k16_acc_coords_py(lane_in_wg: int) -> list[tuple[int, int]]:
    """Return the exact 32 (row, col) coordinates owned by `lane_in_wg` (0..127) in D (64x64)."""
    warp_id = lane_in_wg >> 5
    lane_id = lane_in_wg & 31
    group_id = lane_id >> 2
    tid_in_group = lane_id & 3
    r0 = 16 * warp_id + group_id
    r1 = r0 + 8
    coords: list[tuple[int, int]] = []
    for n_blk in range(8):
        c0 = 8 * n_blk + 2 * tid_in_group
        c1 = c0 + 1
        coords.append((r0, c0))
        coords.append((r0, c1))
        coords.append((r1, c0))
        coords.append((r1, c1))
    return coords


def wgmma_m64n64k16_rs_a_coords_py(lane_in_wg: int, k_step: int) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    """Return the 4 packed BF16x2 register pairs ((lo_r, lo_k), (hi_r, hi_k)) for RS A fragment."""
    warp_id = lane_in_wg >> 5
    lane_id = lane_in_wg & 31
    group_id = lane_id >> 2
    tid_in_group = lane_id & 3
    r0 = 16 * warp_id + group_id
    r1 = r0 + 8
    k0 = 16 * k_step + 2 * tid_in_group
    k8 = k0 + 8
    return [
        ((r0, k0), (r0, k0 + 1)),
        ((r1, k0), (r1, k0 + 1)),
        ((r0, k8), (r0, k8 + 1)),
        ((r1, k8), (r1, k8 + 1)),
    ]


def compute_smem_bytes_hd512_fwd() -> int:
    """Dynamic SMEM for hd=512 Fwd (1-pass, 0 O_swap): Q(64KB) + KV_stage[2](128KB) + S_buf(16KB) + 1KB = 209 KB."""
    q_bytes = 64 * 512 * 2        # 65,536 B
    kv_bytes = 2 * 64 * 512 * 2   # 131,072 B (2-stage full 512-wide BF16!)
    s_buf = 64 * 64 * 4           # 16,384 B
    align_pad = 1024              # 1,024 B
    return q_bytes + kv_bytes + s_buf + align_pad


def compute_smem_bytes_hd512_bwd_dq() -> int:
    """Dynamic SMEM for hd=512 Bwd dQ (Grid Z=1): Q(64KB) + dO(64KB) + KV[2x256](64KB) + S_buf(16KB) + W_buf(16KB) + 1KB = 225 KB."""
    q_bytes = 64 * 512 * 2        # 65,536 B
    do_bytes = 64 * 512 * 2       # 65,536 B
    kv_bytes = 2 * 64 * 256 * 2   # 65,536 B (2 x 256-wide BF16)
    s_buf = 64 * 64 * 4           # 16,384 B
    w_buf = 64 * 64 * 4           # 16,384 B
    align_pad = 1024
    return q_bytes + do_bytes + kv_bytes + s_buf + w_buf + align_pad


def compute_smem_bytes_hd512_bwd_dkv(k_eq_v: bool = False) -> int:
    """Dynamic SMEM for hd=512 Bwd dK/dV (Grid Z=2): K(64KB) + V(64KB) + QO_256(32KB) + P(8KB) + S(16KB) + W(16KB) + 1KB = 201 KB."""
    _ = k_eq_v
    k_bytes = 64 * 512 * 2        # 65,536 B
    v_bytes = 64 * 512 * 2        # 65,536 B
    qo_bytes = 64 * 256 * 2       # 32,768 B (256-wide BF16)
    p_smem = 64 * 64 * 2          # 8,192 B
    s_buf = 64 * 64 * 4           # 16,384 B
    w_buf = 64 * 64 * 4           # 16,384 B
    align_pad = 1024
    return k_bytes + v_bytes + qo_bytes + p_smem + s_buf + w_buf + align_pad


def compute_smem_bytes_swa256_fwd() -> int:
    """Dynamic SMEM for swa256 Fwd: Q(32KB) + KV_stage[2](64KB) + S_buf(16KB) + 1KB = 113 KB."""
    q_bytes = 64 * 256 * 2        # 32,768 B
    kv_bytes = 2 * 64 * 256 * 2   # 65,536 B
    s_buf = 64 * 64 * 4           # 16,384 B
    align_pad = 1024
    return q_bytes + kv_bytes + s_buf + align_pad


def compute_smem_bytes_swa256_bwd_dq() -> int:
    """Dynamic SMEM for swa256 Bwd dQ (1-pass): Q(32KB) + dO(32KB) + KV_stage[2](64KB) + S(16KB) + W(16KB) + 1KB = 161 KB."""
    q_bytes = 64 * 256 * 2
    do_bytes = 64 * 256 * 2
    kv_bytes = 2 * 64 * 256 * 2
    s_buf = 64 * 64 * 4
    w_buf = 64 * 64 * 4
    align_pad = 1024
    return q_bytes + do_bytes + kv_bytes + s_buf + w_buf + align_pad


def compute_smem_bytes_swa256_bwd_dkv(k_eq_v: bool = False) -> int:
    """Dynamic SMEM for swa256 Bwd dK/dV (Grid Z=1): K(32KB) + V(32KB) + Q(32KB) + dO(32KB) + P(8KB) + S(16KB) + W(16KB) + 1KB = 169 KB."""
    _ = k_eq_v
    k_bytes = 64 * 256 * 2
    v_bytes = 64 * 256 * 2
    q_bytes = 64 * 256 * 2
    do_bytes = 64 * 256 * 2
    p_smem = 64 * 64 * 2
    s_buf = 64 * 64 * 4
    w_buf = 64 * 64 * 4
    align_pad = 1024
    return k_bytes + v_bytes + q_bytes + do_bytes + p_smem + s_buf + w_buf + align_pad


def resolve_pack_gqa(group: int, block_m: int = 64, pack_req: int = 0, max_pack: int = 8) -> int:
    """Resolve power-of-2 GQA packing factor dividing both `group` and `block_m`."""
    if pack_req > 0:
        p = int(pack_req)
        if p <= max_pack and (p & (p - 1)) == 0 and (group % p == 0) and (block_m % p == 0):
            return p
        return 1
    p = min(group, max_pack, block_m)
    while p > 1:
        if (p & (p - 1)) == 0 and (group % p == 0) and (block_m % p == 0):
            return p
        p -= 1
    return 1


# =============================================================================
# 2. Pure Raw CUDA C++ + Inline PTX (sm_90a) Kernel Suite (6 Lean HGMMA Kernels)
# =============================================================================

CPP_HEADER_SOURCE = r"""
#include <torch/extension.h>

std::vector<torch::Tensor> hd512_fwd_bf16(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    c10::optional<torch::Tensor> s_aux,
    double sm_scale,
    double softcap,
    bool causal,
    bool output_bshd,
    int64_t pack_gqa,
    bool k_eq_v
);

std::vector<torch::Tensor> hd512_bwd_bf16(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor out,
    torch::Tensor lse,
    torch::Tensor grad_out,
    c10::optional<torch::Tensor> s_aux,
    double sm_scale,
    double softcap,
    bool causal,
    bool output_bshd,
    int64_t pack_gqa,
    bool k_eq_v,
    bool fuse_dkv,
    bool needs_q,
    bool needs_k,
    bool needs_v,
    bool needs_sink
);

std::vector<torch::Tensor> swa256_fwd_bf16(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    c10::optional<torch::Tensor> s_aux,
    double sm_scale,
    double softcap,
    int64_t win_span,
    bool causal,
    bool output_bshd,
    int64_t pack_gqa,
    bool k_eq_v
);

std::vector<torch::Tensor> swa256_bwd_bf16(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor out,
    torch::Tensor lse,
    torch::Tensor grad_out,
    c10::optional<torch::Tensor> s_aux,
    double sm_scale,
    double softcap,
    int64_t win_span,
    bool causal,
    bool output_bshd,
    int64_t pack_gqa,
    bool k_eq_v,
    bool fuse_dkv,
    bool needs_q,
    bool needs_k,
    bool needs_v,
    bool needs_sink
);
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

static constexpr float LOG2E_F = 1.4426950408889634f;
static constexpr float NEG_LARGE = -1.0e30f;
static constexpr float NEG_THRESH = -0.5e30f;
static constexpr uint32_t SLAB_BYTES = 64u * 64u * 2u; // 8192 B (64x64 BF16, 128B swizzled)

// =============================================================================
// Raw sm_90a Inline PTX Primitives
// =============================================================================

__device__ __forceinline__ uint32_t smem_ptr_to_u32(const void* ptr) {
    uint32_t addr;
    asm volatile(
        "{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }\n"
        : "=r"(addr)
        : "l"(ptr)
    );
    return addr;
}

__device__ __forceinline__ uint64_t encode_wgmma_smem_desc(
    uint32_t smem_addr,
    uint32_t lbo_bytes,
    uint32_t sbo_bytes,
    uint32_t swizzle_mode
) {
    uint64_t desc = 0ULL;
    desc |= static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4);
    desc |= static_cast<uint64_t>((lbo_bytes & 0x3FFFFu) >> 4) << 16;
    desc |= static_cast<uint64_t>((sbo_bytes & 0x3FFFFu) >> 4) << 32;
    desc |= static_cast<uint64_t>(swizzle_mode & 0x3u) << 62;
    return desc;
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

__device__ __forceinline__ void cp_async_cg_16_zfill(
    uint32_t smem_dst,
    const void* gmem_src,
    int src_size
) {
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
        :: "r"(smem_dst), "l"(gmem_src), "r"(src_size)
        : "memory"
    );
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    float ax = fabsf(x);
    if (ax < 1.0e-3f) {
        return x * (1.0f - (1.0f / 3.0f) * x * x);
    }
    float u = ptx_exp2(-2.8853900817779268f * ax);
    float t = (1.0f - u) / (1.0f + u);
    return copysignf(t, x);
#endif
}

__device__ __forceinline__ uint32_t pack_bf162_rn(float lo_f, float hi_f) {
    uint32_t packed;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(packed) : "f"(lo_f), "f"(hi_f));
    return packed;
}

__device__ __forceinline__ float row_reduce_max4(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, 2));
    return v;
}

__device__ __forceinline__ float row_reduce_sum4(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    return v;
}

// Hopper wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 — SS (5 trailing immediates)
template <int ScaleD, int TransA, int TransB>
__device__ __forceinline__ void wgmma_ss_m64n64k16(
    float d[32],
    uint64_t desc_a,
    uint64_t desc_b
) {
    if constexpr (ScaleD == 0) {
        asm volatile(
            "{\n"
            "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
            "{%0, %1, %2, %3, %4, %5, %6, %7, "
            "%8, %9, %10, %11, %12, %13, %14, %15, "
            "%16, %17, %18, %19, %20, %21, %22, %23, "
            "%24, %25, %26, %27, %28, %29, %30, %31}, "
            "%32, %33, 0, 1, 1, %34, %35;\n"
            "}\n"
            : "=f"(d[0]),  "=f"(d[1]),  "=f"(d[2]),  "=f"(d[3]),
              "=f"(d[4]),  "=f"(d[5]),  "=f"(d[6]),  "=f"(d[7]),
              "=f"(d[8]),  "=f"(d[9]),  "=f"(d[10]), "=f"(d[11]),
              "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]),
              "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]),
              "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]),
              "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]),
              "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
            : "l"(desc_a), "l"(desc_b), "n"(TransA), "n"(TransB)
            : "memory"
        );
    } else {
        asm volatile(
            "{\n"
            "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
            "{%0, %1, %2, %3, %4, %5, %6, %7, "
            "%8, %9, %10, %11, %12, %13, %14, %15, "
            "%16, %17, %18, %19, %20, %21, %22, %23, "
            "%24, %25, %26, %27, %28, %29, %30, %31}, "
            "%32, %33, 1, 1, 1, %34, %35;\n"
            "}\n"
            : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
              "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
              "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
              "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
              "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
              "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
              "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
              "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
            : "l"(desc_a), "l"(desc_b), "n"(TransA), "n"(TransB)
            : "memory"
        );
    }
}

// Hopper wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 — RS (4 trailing immediates, NO imm_trans_a!)
template <int ScaleD, int TransB>
__device__ __forceinline__ void wgmma_rs_m64n64k16(
    float d[32],
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint64_t desc_b
) {
    asm volatile(
        "{\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31}, "
        "{%32, %33, %34, %35}, %36, %37, 1, 1, %38;\n"
        "}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc_b), "n"(ScaleD), "n"(TransB)
        : "memory"
    );
}

// Fire 4 HGMMA (64x64 slab) without intermediate fence/wait — caller batches 8-16 HGMMAs per group!
template <bool FirstAccum>
__device__ __forceinline__ void wgmma_slab_qk_ss_nofence(
    float acc[32],
    uint32_t a_slab_u32,
    uint32_t b_slab_u32
) {
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        uint64_t da = encode_wgmma_smem_desc(a_slab_u32 + static_cast<uint32_t>(ks * 32), 16u, 1024u, 1u);
        uint64_t db = encode_wgmma_smem_desc(b_slab_u32 + static_cast<uint32_t>(ks * 32), 16u, 1024u, 1u);
        if constexpr (FirstAccum) {
            if (ks == 0) {
                wgmma_ss_m64n64k16<0, 0, 0>(acc, da, db);
            } else {
                wgmma_ss_m64n64k16<1, 0, 0>(acc, da, db);
            }
        } else {
            wgmma_ss_m64n64k16<1, 0, 0>(acc, da, db);
        }
    }
}

__device__ __forceinline__ void wgmma_slab_pv_rs_nofence(
    float acc[32],
    const uint32_t p_reg[16],
    uint32_t v_slab_u32
) {
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        uint64_t db = encode_wgmma_smem_desc(v_slab_u32 + static_cast<uint32_t>(ks * 2048), 16u, 1024u, 1u);
        wgmma_rs_m64n64k16<1, 1>(
            acc,
            p_reg[4 * ks + 0],
            p_reg[4 * ks + 1],
            p_reg[4 * ks + 2],
            p_reg[4 * ks + 3],
            db
        );
    }
}

__device__ __forceinline__ void wgmma_slab_pt_do_ss_nofence(
    float acc[32],
    uint32_t a_slab_u32,
    uint32_t b_slab_u32
) {
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        uint64_t da = encode_wgmma_smem_desc(a_slab_u32 + static_cast<uint32_t>(ks * 2048), 16u, 1024u, 1u);
        uint64_t db = encode_wgmma_smem_desc(b_slab_u32 + static_cast<uint32_t>(ks * 2048), 16u, 1024u, 1u);
        wgmma_ss_m64n64k16<1, 1, 1>(acc, da, db);
    }
}

__device__ __forceinline__ void pack_f32_32_to_rs_bf16_16(const float src[32], uint32_t dst[16]) {
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int base = 8 * ks;
        dst[4 * ks + 0] = pack_bf162_rn(src[base + 0], src[base + 1]);
        dst[4 * ks + 1] = pack_bf162_rn(src[base + 2], src[base + 3]);
        dst[4 * ks + 2] = pack_bf162_rn(src[base + 4], src[base + 5]);
        dst[4 * ks + 3] = pack_bf162_rn(src[base + 6], src[base + 7]);
    }
}

// Bank-conflict-free write of 32 FP32 values (scaled by scale0/scale1) into 64x64 BF16 128B-swizzled slab
__device__ __forceinline__ void store_f32_32_scaled_to_swizzled_bf16_slab(
    uint8_t* slab_ptr,
    const float src[32],
    float scale0,
    float scale1,
    int lane_in_wg
) {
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

// Cooperative 256-thread cp.async load of ONE 64x64 BF16 slab (8192 B, 128B swizzled, LDGSTS.128)
__device__ __forceinline__ void cp_async_load_slab_seq(
    uint32_t smem_slab_u32,
    const __nv_bfloat16* gmem_head_base,
    int64_t stride_m,
    int seq_start,
    int seq_len,
    int d_offset,
    int tid
) {
    #pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        int idx = tid + iter * 256;
        int r = idx >> 3;
        int chunk = idx & 7;
        int chunk_phys = chunk ^ (r & 7);
        uint32_t dst = smem_slab_u32 + static_cast<uint32_t>(r * 128 + chunk_phys * 16);
        int seq_pos = seq_start + r;
        int in_bounds = (seq_pos < seq_len);
        const __nv_bfloat16* src = in_bounds
            ? (gmem_head_base + static_cast<int64_t>(seq_pos) * stride_m + d_offset + chunk * 8)
            : gmem_head_base;
        cp_async_cg_16_zfill(dst, src, in_bounds ? 16 : 0);
    }
}

__device__ __forceinline__ void cp_async_load_slab_gqa_packed(
    uint32_t smem_slab_u32,
    const __nv_bfloat16* gmem_batch_base,
    int64_t stride_h,
    int64_t stride_m,
    int h_q_base,
    int pack_gqa,
    int q_seq_start,
    int seq_len,
    int d_offset,
    int tid
) {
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
        const __nv_bfloat16* src = in_bounds
            ? (gmem_batch_base + static_cast<int64_t>(h_q) * stride_h + static_cast<int64_t>(q_seq) * stride_m + d_offset + chunk * 8)
            : gmem_batch_base;
        cp_async_cg_16_zfill(dst, src, in_bounds ? 16 : 0);
    }
}

// 100% coalesced 128-bit STG.E.128 (uint4) epilogue store for a pair of slabs (wg0 + wg1) via dead SMEM
__device__ __forceinline__ void epilogue_store_2wg_gqa_stg128(
    uint8_t* epilogue_smem,
    __nv_bfloat16* gmem_batch_base,
    int64_t stride_h,
    int64_t stride_m,
    int h_q_base,
    int pack_gqa,
    int q_seq_start,
    int seq_len,
    int d_off_wg0,
    int d_off_wg1,
    const float acc[32],
    float scale0,
    float scale1,
    int wg_id,
    int lane_in_wg,
    int tid
) {
    __syncthreads();
    store_f32_32_scaled_to_swizzled_bf16_slab(
        epilogue_smem + static_cast<uint32_t>(wg_id) * SLAB_BYTES,
        acc, scale0, scale1, lane_in_wg
    );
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
                __nv_bfloat16* dst = gmem_batch_base
                    + static_cast<int64_t>(h_q) * stride_h
                    + static_cast<int64_t>(q_seq) * stride_m
                    + d_off + chunk * 8;
                *reinterpret_cast<uint4*>(dst) = vec;
            }
        }
    }
}

__device__ __forceinline__ void epilogue_store_2wg_seq_stg128(
    uint8_t* epilogue_smem,
    __nv_bfloat16* gmem_head_base,
    int64_t stride_m,
    int seq_start,
    int seq_len,
    int d_off_wg0,
    int d_off_wg1,
    const float acc[32],
    int wg_id,
    int lane_in_wg,
    int tid
) {
    __syncthreads();
    store_f32_32_scaled_to_swizzled_bf16_slab(
        epilogue_smem + static_cast<uint32_t>(wg_id) * SLAB_BYTES,
        acc, 1.0f, 1.0f, lane_in_wg
    );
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
                __nv_bfloat16* dst = gmem_head_base
                    + static_cast<int64_t>(seq) * stride_m
                    + d_off + chunk * 8;
                *reinterpret_cast<uint4*>(dst) = vec;
            }
        }
    }
}

// 2-warpgroup bank-conflict-free sum reduction of 32 FP32 accumulators into s_buf (SMEM)
__device__ __forceinline__ void reduce_2wg_s32_to_sbuf(
    const float s[32],
    float* s_buf,
    int wg_id,
    int lane_in_wg
) {
    if (wg_id == 0) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            s_buf[i * 128 + lane_in_wg] = s[i];
        }
    }
    __syncthreads();
    if (wg_id == 1) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            s_buf[i * 128 + lane_in_wg] = s[i] + s_buf[i * 128 + lane_in_wg];
        }
    }
    __syncthreads();
}

// Pack dS = W_buf * (dP_sbuf - Delta) directly from SMEM into 16 uint32_t RS A-fragment regs (0 extra FP32 regs!)
__device__ __forceinline__ void pack_ds_from_smem_to_rs16(
    const float* w_buf,
    const float* dp_sbuf,
    float del0,
    float del1,
    int lane_in_wg,
    uint32_t ds_reg[16]
) {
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
    return make_float2(
        __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(u & 0xFFFFu))),
        __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(u >> 16)))
    );
}

// =============================================================================
// Shared Utility Kernels (100% 128-bit Vectorized, 0 Atomics, 0 Spills)
// =============================================================================

template <int HEAD_DIM>
__global__ void __launch_bounds__(256, 2) gemma4_bwd_delta_kernel(
    const __nv_bfloat16* __restrict__ O,
    const __nv_bfloat16* __restrict__ dO,
    float* __restrict__ Delta,
    int64_t s_ob, int64_t s_oh, int64_t s_om,
    int64_t s_dob, int64_t s_doh, int64_t s_dom,
    int64_t s_db, int64_t s_dh,
    int H_q,
    int S
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int seq = blockIdx.x * 8 + warp_id;
    const int bh = blockIdx.y;
    const int b = bh / H_q;
    const int hq = bh - b * H_q;
    if (seq >= S) return;

    const __nv_bfloat16* o_row = O + static_cast<int64_t>(b) * s_ob + static_cast<int64_t>(hq) * s_oh + static_cast<int64_t>(seq) * s_om;
    const __nv_bfloat16* do_row = dO + static_cast<int64_t>(b) * s_dob + static_cast<int64_t>(hq) * s_doh + static_cast<int64_t>(seq) * s_dom;

    float sum = 0.0f;
    constexpr int PASSES = HEAD_DIM / 256;
    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int off = p * 256 + lane_id * 8;
        uint4 ov = *reinterpret_cast<const uint4*>(o_row + off);
        uint4 dv = *reinterpret_cast<const uint4*>(do_row + off);
        float2 of0 = u32_to_bf162_f2(ov.x); float2 df0 = u32_to_bf162_f2(dv.x);
        float2 of1 = u32_to_bf162_f2(ov.y); float2 df1 = u32_to_bf162_f2(dv.y);
        float2 of2 = u32_to_bf162_f2(ov.z); float2 df2 = u32_to_bf162_f2(dv.z);
        float2 of3 = u32_to_bf162_f2(ov.w); float2 df3 = u32_to_bf162_f2(dv.w);
        sum = fmaf(of0.x, df0.x, sum); sum = fmaf(of0.y, df0.y, sum);
        sum = fmaf(of1.x, df1.x, sum); sum = fmaf(of1.y, df1.y, sum);
        sum = fmaf(of2.x, df2.x, sum); sum = fmaf(of2.y, df2.y, sum);
        sum = fmaf(of3.x, df3.x, sum); sum = fmaf(of3.y, df3.y, sum);
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, mask);
    }
    if (lane_id == 0) {
        Delta[static_cast<int64_t>(b) * s_db + static_cast<int64_t>(hq) * s_dh + seq] = sum;
    }
}

__global__ void __launch_bounds__(256, 2) gemma4_bwd_dsink_kernel(
    const float* __restrict__ s_aux,
    const float* __restrict__ lse,
    const float* __restrict__ delta,
    float* __restrict__ dsink_out,
    int B,
    int H_q,
    int S
) {
    const int hq = blockIdx.x;
    const int tid = threadIdx.x;
    const float sink_log2 = s_aux[hq] * LOG2E_F;
    const int64_t total = static_cast<int64_t>(B) * static_cast<int64_t>(S);

    float acc = 0.0f;
    for (int64_t idx = tid; idx < total; idx += 256) {
        int b = static_cast<int>(idx / S);
        int s = static_cast<int>(idx - static_cast<int64_t>(b) * S);
        int64_t off = (static_cast<int64_t>(b) * H_q + hq) * S + s;
        float p_sink = ptx_exp2(sink_log2 - lse[off]);
        acc -= p_sink * delta[off];
    }

    __shared__ float smem[256];
    smem[tid] = acc;
    __syncthreads();
    for (int stride = 128; stride >= 1; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        dsink_out[hq] = smem[0];
    }
}

// 100% 128-bit LDG.E.128 / STG.E.128 deterministic GQA reduction (0 atomics!)
__global__ void __launch_bounds__(256, 2) gemma4_reduce_gqa_bf16_kernel(
    const __nv_bfloat16* __restrict__ src_qh,
    __nv_bfloat16* __restrict__ dst_kv,
    int H_kv,
    int gqa_group,
    int S,
    int D
) {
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
        a0 += f0.x; a1 += f0.y;
        a2 += f1.x; a3 += f1.y;
        a4 += f2.x; a5 += f2.y;
        a6 += f3.x; a7 += f3.y;
    }
    uint4 out_v;
    out_v.x = pack_bf162_rn(a0, a1);
    out_v.y = pack_bf162_rn(a2, a3);
    out_v.z = pack_bf162_rn(a4, a5);
    out_v.w = pack_bf162_rn(a6, a7);
    int64_t dst_off = static_cast<int64_t>(b_hkv) * h_stride + elem_off;
    *reinterpret_cast<uint4*>(dst_kv + dst_off) = out_v;
}

// =============================================================================
// SUITE 1 FWD: Global head_dim=512 (1-Pass, 0 O_swap, 16 HGMMAs/commit, 209 KB)
// =============================================================================

__global__ void __launch_bounds__(256, 1) gemma4_hd512_fwd_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const float* __restrict__ s_aux,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ LSE,
    int64_t s_qb, int64_t s_qh, int64_t s_qm,
    int64_t s_kb, int64_t s_kh, int64_t s_km,
    int64_t s_vb, int64_t s_vh, int64_t s_vm,
    int64_t s_ob, int64_t s_oh, int64_t s_om,
    int64_t s_lb, int64_t s_lh,
    int H_kv,
    int gqa_group,
    int pack_gqa,
    int S,
    bool causal,
    bool has_softcap,
    bool has_sink,
    bool k_eq_v,
    float sm_scale,
    float softcap,
    float inv_softcap
) {
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    const uint32_t smem_raw_u32 = smem_ptr_to_u32(smem_raw);
    const uint32_t align_delta = ((smem_raw_u32 + 1023u) & ~1023u) - smem_raw_u32;
    uint8_t* smem = smem_raw + align_delta;
    const uint32_t smem_base_u32 = smem_raw_u32 + align_delta;

    // SMEM Layout (209 KB = 214,016 B <= 228 KB Hopper):
    //   Q:          8 slabs (64 KB)
    //   KV_stage0:  8 slabs (64 KB, full 512-wide!)
    //   KV_stage1:  8 slabs (64 KB, full 512-wide!)
    //   S_buf:      32 x 128 floats (16 KB)
    const uint32_t q_smem_u32 = smem_base_u32;
    const uint32_t kv_stage0_u32 = q_smem_u32 + 8u * SLAB_BYTES;
    const uint32_t kv_stage1_u32 = kv_stage0_u32 + 8u * SLAB_BYTES;
    float* s_buf = reinterpret_cast<float*>(smem + 24u * SLAB_BYTES);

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
    // Reverse causal CTA order: longest query blocks launch FIRST to eliminate tail wave stragglers!
    const int q_block_idx = causal ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) : static_cast<int>(blockIdx.x);
    const int q_seq_start = q_block_idx * block_seq_m;

    const int b_hk_g = blockIdx.y;
    const int subgrp = b_hk_g % groups_per_kv;
    const int b_hkv = b_hk_g / groups_per_kv;
    const int hkv = b_hkv % H_kv;
    const int b = b_hkv / H_kv;
    const int h_q_base = hkv * gqa_group + subgrp * pack_gqa;

    const __nv_bfloat16* q_batch = Q + static_cast<int64_t>(b) * s_qb;
    const __nv_bfloat16* k_head = K + static_cast<int64_t>(b) * s_kb + static_cast<int64_t>(hkv) * s_kh;
    const __nv_bfloat16* v_head = k_eq_v ? k_head : (V + static_cast<int64_t>(b) * s_vb + static_cast<int64_t>(hkv) * s_vh);
    __nv_bfloat16* o_batch = O + static_cast<int64_t>(b) * s_ob;

    // Preload all 8 slabs of Q (64x512 BF16) once
    #pragma unroll 1
    for (int sl = 0; sl < 8; ++sl) {
        cp_async_load_slab_gqa_packed(
            q_smem_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES,
            q_batch, s_qh, s_qm, h_q_base, pack_gqa, q_seq_start, S, sl * 64, tid
        );
    }
    cp_async_commit();

    // Full 512-dim O held 100% in registers across 2 warpgroups (128 regs/thread -> 0 O_swap!)
    // wg 0 owns d=0..255 (slabs 0,1,2,3); wg 1 owns d=256..511 (slabs 4,5,6,7)
    float o0[32], o1[32], o2[32], o3[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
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
    const int kv_end_seq = causal ? min(S, q_seq_max + 1) : S;
    const int num_kv_blocks = (kv_end_seq + 63) / 64;

    cp_async_wait_0();
    __syncthreads();

    // Pre-issue K[0] (all 8 slabs = 64 KB) into stage 0
    if (num_kv_blocks > 0) {
        #pragma unroll 1
        for (int sl = 0; sl < 8; ++sl) {
            cp_async_load_slab_seq(kv_stage0_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, k_head, s_km, 0, S, sl * 64, tid);
        }
        cp_async_commit();
    }

    const float sm_scale_log2 = sm_scale * LOG2E_F;
    const float softcap_log2 = softcap * LOG2E_F;
    const uint32_t wg_slab_off = static_cast<uint32_t>(wg_id * 4) * SLAB_BYTES;

    for (int j = 0; j < num_kv_blocks; ++j) {
        const int kv_n = j * 64;
        const uint32_t k_buf = k_eq_v ? ((j & 1) ? kv_stage1_u32 : kv_stage0_u32) : kv_stage0_u32;
        const uint32_t v_buf = k_eq_v ? k_buf : kv_stage1_u32;

        if (!k_eq_v) {
            #pragma unroll 1
            for (int sl = 0; sl < 8; ++sl) {
                cp_async_load_slab_seq(kv_stage1_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, v_head, s_vm, kv_n, S, sl * 64, tid);
            }
            cp_async_commit();
            cp_async_wait_1();
        } else {
            if (j + 1 < num_kv_blocks) {
                const uint32_t nxt_buf = (j & 1) ? kv_stage0_u32 : kv_stage1_u32;
                #pragma unroll 1
                for (int sl = 0; sl < 8; ++sl) {
                    cp_async_load_slab_seq(nxt_buf + static_cast<uint32_t>(sl) * SLAB_BYTES, k_head, s_km, (j + 1) * 64, S, sl * 64, tid);
                }
                cp_async_commit();
                cp_async_wait_1();
            } else {
                cp_async_wait_0();
            }
        }
        __syncthreads();

        // Phase 1: S = Q @ K^T — 16 BACK-TO-BACK HGMMAs in ONE wgmma group!
        float s_reg[32];
        const uint32_t q_wg = q_smem_u32 + wg_slab_off;
        const uint32_t k_wg = k_buf + wg_slab_off;
        wgmma_fence();
        wgmma_slab_qk_ss_nofence<true>(s_reg, q_wg + 0u * SLAB_BYTES, k_wg + 0u * SLAB_BYTES);
        wgmma_slab_qk_ss_nofence<false>(s_reg, q_wg + 1u * SLAB_BYTES, k_wg + 1u * SLAB_BYTES);
        wgmma_slab_qk_ss_nofence<false>(s_reg, q_wg + 2u * SLAB_BYTES, k_wg + 2u * SLAB_BYTES);
        wgmma_slab_qk_ss_nofence<false>(s_reg, q_wg + 3u * SLAB_BYTES, k_wg + 3u * SLAB_BYTES);
        wgmma_commit_group();
        wgmma_wait_group_0();
        __syncthreads();

        reduce_2wg_s32_to_sbuf(s_reg, s_buf, wg_id, lane_in_wg);

        // Phase 2: Softcap + Causal Mask + Online Softmax in log2 domain (100% full unroll on s_reg -> 0 B stack!)
        const bool need_mask = (kv_n + 64 > S) || (q_seq_start + block_seq_m > S) || (causal && (kv_n + 63 > q_seq_start));
        float row_max0 = NEG_LARGE;
        float row_max1 = NEG_LARGE;

        if (has_softcap) {
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                const int c0 = kv_n + 8 * nb + 2 * tid_in_group;
                const int c1 = c0 + 1;
                const bool v00 = !need_mask ? true : ((q_seq0 < S) && (c0 < S) && (!causal || c0 <= q_seq0));
                const bool v01 = !need_mask ? true : ((q_seq0 < S) && (c1 < S) && (!causal || c1 <= q_seq0));
                const bool v10 = !need_mask ? true : ((q_seq1 < S) && (c0 < S) && (!causal || c0 <= q_seq1));
                const bool v11 = !need_mask ? true : ((q_seq1 < S) && (c1 < S) && (!causal || c1 <= q_seq1));
                float x00 = v00 ? (softcap_log2 * ptx_softcap_tanh(s_buf[(4 * nb + 0) * 128 + lane_in_wg] * sm_scale * inv_softcap)) : NEG_LARGE;
                float x01 = v01 ? (softcap_log2 * ptx_softcap_tanh(s_buf[(4 * nb + 1) * 128 + lane_in_wg] * sm_scale * inv_softcap)) : NEG_LARGE;
                float x10 = v10 ? (softcap_log2 * ptx_softcap_tanh(s_buf[(4 * nb + 2) * 128 + lane_in_wg] * sm_scale * inv_softcap)) : NEG_LARGE;
                float x11 = v11 ? (softcap_log2 * ptx_softcap_tanh(s_buf[(4 * nb + 3) * 128 + lane_in_wg] * sm_scale * inv_softcap)) : NEG_LARGE;
                s_reg[4 * nb + 0] = x00; s_reg[4 * nb + 1] = x01;
                s_reg[4 * nb + 2] = x10; s_reg[4 * nb + 3] = x11;
                row_max0 = fmaxf(row_max0, fmaxf(x00, x01));
                row_max1 = fmaxf(row_max1, fmaxf(x10, x11));
            }
        } else {
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                const int c0 = kv_n + 8 * nb + 2 * tid_in_group;
                const int c1 = c0 + 1;
                const bool v00 = !need_mask ? true : ((q_seq0 < S) && (c0 < S) && (!causal || c0 <= q_seq0));
                const bool v01 = !need_mask ? true : ((q_seq0 < S) && (c1 < S) && (!causal || c1 <= q_seq0));
                const bool v10 = !need_mask ? true : ((q_seq1 < S) && (c0 < S) && (!causal || c0 <= q_seq1));
                const bool v11 = !need_mask ? true : ((q_seq1 < S) && (c1 < S) && (!causal || c1 <= q_seq1));
                float x00 = v00 ? (s_buf[(4 * nb + 0) * 128 + lane_in_wg] * sm_scale_log2) : NEG_LARGE;
                float x01 = v01 ? (s_buf[(4 * nb + 1) * 128 + lane_in_wg] * sm_scale_log2) : NEG_LARGE;
                float x10 = v10 ? (s_buf[(4 * nb + 2) * 128 + lane_in_wg] * sm_scale_log2) : NEG_LARGE;
                float x11 = v11 ? (s_buf[(4 * nb + 3) * 128 + lane_in_wg] * sm_scale_log2) : NEG_LARGE;
                s_reg[4 * nb + 0] = x00; s_reg[4 * nb + 1] = x01;
                s_reg[4 * nb + 2] = x10; s_reg[4 * nb + 3] = x11;
                row_max0 = fmaxf(row_max0, fmaxf(x00, x01));
                row_max1 = fmaxf(row_max1, fmaxf(x10, x11));
            }
        }

        row_max0 = row_reduce_max4(row_max0);
        row_max1 = row_reduce_max4(row_max1);
        const float m0_new = fmaxf(m0, row_max0);
        const float m1_new = fmaxf(m1, row_max1);
        const float alpha0 = (m0 > NEG_THRESH) ? ptx_exp2(m0 - m0_new) : 0.0f;
        const float alpha1 = (m1 > NEG_THRESH) ? ptx_exp2(m1 - m1_new) : 0.0f;

        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            o0[4 * nb + 0] *= alpha0; o0[4 * nb + 1] *= alpha0; o0[4 * nb + 2] *= alpha1; o0[4 * nb + 3] *= alpha1;
            o1[4 * nb + 0] *= alpha0; o1[4 * nb + 1] *= alpha0; o1[4 * nb + 2] *= alpha1; o1[4 * nb + 3] *= alpha1;
            o2[4 * nb + 0] *= alpha0; o2[4 * nb + 1] *= alpha0; o2[4 * nb + 2] *= alpha1; o2[4 * nb + 3] *= alpha1;
            o3[4 * nb + 0] *= alpha0; o3[4 * nb + 1] *= alpha0; o3[4 * nb + 2] *= alpha1; o3[4 * nb + 3] *= alpha1;
        }

        float row_sum0 = 0.0f;
        float row_sum1 = 0.0f;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            float p00 = (s_reg[4 * nb + 0] > NEG_THRESH) ? ptx_exp2(s_reg[4 * nb + 0] - m0_new) : 0.0f;
            float p01 = (s_reg[4 * nb + 1] > NEG_THRESH) ? ptx_exp2(s_reg[4 * nb + 1] - m0_new) : 0.0f;
            float p10 = (s_reg[4 * nb + 2] > NEG_THRESH) ? ptx_exp2(s_reg[4 * nb + 2] - m1_new) : 0.0f;
            float p11 = (s_reg[4 * nb + 3] > NEG_THRESH) ? ptx_exp2(s_reg[4 * nb + 3] - m1_new) : 0.0f;
            s_reg[4 * nb + 0] = p00; s_reg[4 * nb + 1] = p01;
            s_reg[4 * nb + 2] = p10; s_reg[4 * nb + 3] = p11;
            row_sum0 += (p00 + p01);
            row_sum1 += (p10 + p11);
        }
        row_sum0 = row_reduce_sum4(row_sum0);
        row_sum1 = row_reduce_sum4(row_sum1);
        l0 = l0 * alpha0 + row_sum0;
        l1 = l1 * alpha1 + row_sum1;
        m0 = m0_new;
        m1 = m1_new;

        uint32_t p_reg[16];
        pack_f32_32_to_rs_bf16_16(s_reg, p_reg);

        if (!k_eq_v) {
            if (j + 1 < num_kv_blocks) {
                #pragma unroll 1
                for (int sl = 0; sl < 8; ++sl) {
                    cp_async_load_slab_seq(kv_stage0_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, k_head, s_km, (j + 1) * 64, S, sl * 64, tid);
                }
                cp_async_commit();
                cp_async_wait_1();
            } else {
                cp_async_wait_0();
            }
            __syncthreads();
        }

        // Phase 3: O += P @ V — 16 BACK-TO-BACK RS HGMMAs in ONE wgmma group!
        const uint32_t v_wg = v_buf + wg_slab_off;
        wgmma_fence();
        wgmma_slab_pv_rs_nofence(o0, p_reg, v_wg + 0u * SLAB_BYTES);
        wgmma_slab_pv_rs_nofence(o1, p_reg, v_wg + 1u * SLAB_BYTES);
        wgmma_slab_pv_rs_nofence(o2, p_reg, v_wg + 2u * SLAB_BYTES);
        wgmma_slab_pv_rs_nofence(o3, p_reg, v_wg + 3u * SLAB_BYTES);
        wgmma_commit_group();
        wgmma_wait_group_0();
        __syncthreads();
    }

    // 100% coalesced STG.E.128 epilogue reusing dead SMEM
    const float inv_l0 = (l0 > 0.0f) ? ptx_rcp(l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? ptx_rcp(l1) : 0.0f;
    epilogue_store_2wg_gqa_stg128(smem, o_batch, s_oh, s_om, h_q_base, pack_gqa, q_seq_start, S, 0,   256, o0, inv_l0, inv_l1, wg_id, lane_in_wg, tid);
    epilogue_store_2wg_gqa_stg128(smem, o_batch, s_oh, s_om, h_q_base, pack_gqa, q_seq_start, S, 64,  320, o1, inv_l0, inv_l1, wg_id, lane_in_wg, tid);
    epilogue_store_2wg_gqa_stg128(smem, o_batch, s_oh, s_om, h_q_base, pack_gqa, q_seq_start, S, 128, 384, o2, inv_l0, inv_l1, wg_id, lane_in_wg, tid);
    epilogue_store_2wg_gqa_stg128(smem, o_batch, s_oh, s_om, h_q_base, pack_gqa, q_seq_start, S, 192, 448, o3, inv_l0, inv_l1, wg_id, lane_in_wg, tid);

    if (wg_id == 0 && tid_in_group == 0) {
        if (q_seq0 < S) {
            LSE[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q0) * s_lh + q_seq0] = (l0 > 0.0f) ? (m0 + log2f(l0)) : NEG_LARGE;
        }
        if (q_seq1 < S) {
            LSE[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q1) * s_lh + q_seq1] = (l1 > 0.0f) ? (m1 + log2f(l1)) : NEG_LARGE;
        }
    }
}

// =============================================================================
// SUITE 1 BWD dQ: head_dim=512 (Grid Z=1, 16 HGMMAs/commit, W_buf, 225 KB SMEM)
// =============================================================================

__global__ void __launch_bounds__(256, 1) gemma4_hd512_bwd_dq_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ Delta,
    __nv_bfloat16* __restrict__ dQ,
    int64_t s_qb, int64_t s_qh, int64_t s_qm,
    int64_t s_kb, int64_t s_kh, int64_t s_km,
    int64_t s_vb, int64_t s_vh, int64_t s_vm,
    int64_t s_dob, int64_t s_doh, int64_t s_dom,
    int64_t s_lb, int64_t s_lh,
    int64_t s_dqb, int64_t s_dqh, int64_t s_dqm,
    int H_kv,
    int gqa_group,
    int pack_gqa,
    int S,
    bool causal,
    bool has_softcap,
    bool k_eq_v,
    float sm_scale,
    float softcap,
    float inv_softcap
) {
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    const uint32_t smem_raw_u32 = smem_ptr_to_u32(smem_raw);
    const uint32_t align_delta = ((smem_raw_u32 + 1023u) & ~1023u) - smem_raw_u32;
    uint8_t* smem = smem_raw + align_delta;
    const uint32_t smem_base_u32 = smem_raw_u32 + align_delta;

    // SMEM Layout (225 KB = 230,400 B <= 228 KB Hopper):
    //   Q:         8 slabs (64 KB)
    //   dO:        8 slabs (64 KB)
    //   KV_lo/hi:  8 slabs (64 KB = full 512-wide: stage0=0..255, stage1=256..511)
    //   S_buf:     32 x 128 floats (16 KB)
    //   W_buf:     32 x 128 floats (16 KB — frees 32 regs/thread!)
    const uint32_t q_smem_u32 = smem_base_u32;
    const uint32_t do_smem_u32 = q_smem_u32 + 8u * SLAB_BYTES;
    const uint32_t kv_lo_u32 = do_smem_u32 + 8u * SLAB_BYTES;
    float* s_buf = reinterpret_cast<float*>(smem + 24u * SLAB_BYTES);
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
    const int q_block_idx = causal ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) : static_cast<int>(blockIdx.x);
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
    const __nv_bfloat16* v_head = k_eq_v ? k_head : (V + static_cast<int64_t>(b) * s_vb + static_cast<int64_t>(hkv) * s_vh);
    __nv_bfloat16* dq_batch = dQ + static_cast<int64_t>(b) * s_dqb;

    #pragma unroll 1
    for (int sl = 0; sl < 8; ++sl) {
        cp_async_load_slab_gqa_packed(q_smem_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, q_batch, s_qh, s_qm, h_q_base, pack_gqa, q_seq_start, S, sl * 64, tid);
        cp_async_load_slab_gqa_packed(do_smem_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, do_batch, s_doh, s_dom, h_q_base, pack_gqa, q_seq_start, S, sl * 64, tid);
    }
    cp_async_commit();

    const int q_seq0 = q_seq_start + (r0 / pack_gqa);
    const int h_q0 = h_q_base + (r0 % pack_gqa);
    const int q_seq1 = q_seq_start + (r1 / pack_gqa);
    const int h_q1 = h_q_base + (r1 % pack_gqa);

    const float lse0 = (q_seq0 < S) ? LSE[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q0) * s_lh + q_seq0] : NEG_LARGE;
    const float lse1 = (q_seq1 < S) ? LSE[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q1) * s_lh + q_seq1] : NEG_LARGE;
    const float del0 = (q_seq0 < S) ? Delta[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q0) * s_lh + q_seq0] : 0.0f;
    const float del1 = (q_seq1 < S) ? Delta[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q1) * s_lh + q_seq1] : 0.0f;

    // Full 512-dim dQ in registers across 2 warpgroups (Grid Z=1 -> 2x less FLOPs & HBM!)
    float dq0[32], dq1[32], dq2[32], dq3[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        dq0[i] = 0.0f; dq1[i] = 0.0f; dq2[i] = 0.0f; dq3[i] = 0.0f;
    }

    const int q_seq_max = min(S - 1, q_seq_start + block_seq_m - 1);
    const int kv_end_seq = causal ? min(S, q_seq_max + 1) : S;
    const int num_kv_blocks = (kv_end_seq + 63) / 64;

    cp_async_wait_0();
    __syncthreads();

    const float sm_scale_log2 = sm_scale * LOG2E_F;
    const float softcap_log2 = softcap * LOG2E_F;
    const uint32_t wg_slab_off = static_cast<uint32_t>(wg_id * 4) * SLAB_BYTES;

    for (int j = 0; j < num_kv_blocks; ++j) {
        const int kv_n = j * 64;

        // Load full 512-wide K[j] into kv_lo (0..255) + kv_hi (256..511)
        #pragma unroll 1
        for (int sl = 0; sl < 8; ++sl) {
            cp_async_load_slab_seq(kv_lo_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, k_head, s_km, kv_n, S, sl * 64, tid);
        }
        cp_async_commit();
        cp_async_wait_0();
        __syncthreads();

        // 1. S = Q @ K^T — 16 BACK-TO-BACK HGMMAs in ONE wgmma group!
        float acc[32];
        const uint32_t q_wg = q_smem_u32 + wg_slab_off;
        const uint32_t kv_wg = kv_lo_u32 + wg_slab_off;
        wgmma_fence();
        wgmma_slab_qk_ss_nofence<true>(acc, q_wg + 0u * SLAB_BYTES, kv_wg + 0u * SLAB_BYTES);
        wgmma_slab_qk_ss_nofence<false>(acc, q_wg + 1u * SLAB_BYTES, kv_wg + 1u * SLAB_BYTES);
        wgmma_slab_qk_ss_nofence<false>(acc, q_wg + 2u * SLAB_BYTES, kv_wg + 2u * SLAB_BYTES);
        wgmma_slab_qk_ss_nofence<false>(acc, q_wg + 3u * SLAB_BYTES, kv_wg + 3u * SLAB_BYTES);
        wgmma_commit_group();
        wgmma_wait_group_0();
        __syncthreads();

        reduce_2wg_s32_to_sbuf(acc, s_buf, wg_id, lane_in_wg);

        // Compute W = P * (1 - t^2) * sm_scale reading S from s_buf (SMEM -> 0 B stack & 0 extra regs!)
        if (wg_id == 0) {
            const bool need_mask = (kv_n + 64 > S) || (q_seq_start + block_seq_m > S) || (causal && (kv_n + 63 > q_seq_start));
            if (has_softcap) {
                #pragma unroll 1
                for (int nb = 0; nb < 8; ++nb) {
                    const int c0 = kv_n + 8 * nb + 2 * tid_in_group;
                    const int c1 = c0 + 1;
                    const bool v00 = !need_mask ? true : ((q_seq0 < S) && (c0 < S) && (!causal || c0 <= q_seq0));
                    const bool v01 = !need_mask ? true : ((q_seq0 < S) && (c1 < S) && (!causal || c1 <= q_seq0));
                    const bool v10 = !need_mask ? true : ((q_seq1 < S) && (c0 < S) && (!causal || c0 <= q_seq1));
                    const bool v11 = !need_mask ? true : ((q_seq1 < S) && (c1 < S) && (!causal || c1 <= q_seq1));
                    float t00 = ptx_softcap_tanh(s_buf[(4 * nb + 0) * 128 + lane_in_wg] * sm_scale * inv_softcap);
                    float t01 = ptx_softcap_tanh(s_buf[(4 * nb + 1) * 128 + lane_in_wg] * sm_scale * inv_softcap);
                    float t10 = ptx_softcap_tanh(s_buf[(4 * nb + 2) * 128 + lane_in_wg] * sm_scale * inv_softcap);
                    float t11 = ptx_softcap_tanh(s_buf[(4 * nb + 3) * 128 + lane_in_wg] * sm_scale * inv_softcap);
                    w_buf[(4 * nb + 0) * 128 + lane_in_wg] = (v00 ? ptx_exp2(softcap_log2 * t00 - lse0) : 0.0f) * (1.0f - t00 * t00) * sm_scale;
                    w_buf[(4 * nb + 1) * 128 + lane_in_wg] = (v01 ? ptx_exp2(softcap_log2 * t01 - lse0) : 0.0f) * (1.0f - t01 * t01) * sm_scale;
                    w_buf[(4 * nb + 2) * 128 + lane_in_wg] = (v10 ? ptx_exp2(softcap_log2 * t10 - lse1) : 0.0f) * (1.0f - t10 * t10) * sm_scale;
                    w_buf[(4 * nb + 3) * 128 + lane_in_wg] = (v11 ? ptx_exp2(softcap_log2 * t11 - lse1) : 0.0f) * (1.0f - t11 * t11) * sm_scale;
                }
            } else {
                #pragma unroll 1
                for (int nb = 0; nb < 8; ++nb) {
                    const int c0 = kv_n + 8 * nb + 2 * tid_in_group;
                    const int c1 = c0 + 1;
                    const bool v00 = !need_mask ? true : ((q_seq0 < S) && (c0 < S) && (!causal || c0 <= q_seq0));
                    const bool v01 = !need_mask ? true : ((q_seq0 < S) && (c1 < S) && (!causal || c1 <= q_seq0));
                    const bool v10 = !need_mask ? true : ((q_seq1 < S) && (c0 < S) && (!causal || c0 <= q_seq1));
                    const bool v11 = !need_mask ? true : ((q_seq1 < S) && (c1 < S) && (!causal || c1 <= q_seq1));
                    w_buf[(4 * nb + 0) * 128 + lane_in_wg] = (v00 ? ptx_exp2(s_buf[(4 * nb + 0) * 128 + lane_in_wg] * sm_scale_log2 - lse0) : 0.0f) * sm_scale;
                    w_buf[(4 * nb + 1) * 128 + lane_in_wg] = (v01 ? ptx_exp2(s_buf[(4 * nb + 1) * 128 + lane_in_wg] * sm_scale_log2 - lse0) : 0.0f) * sm_scale;
                    w_buf[(4 * nb + 2) * 128 + lane_in_wg] = (v10 ? ptx_exp2(s_buf[(4 * nb + 2) * 128 + lane_in_wg] * sm_scale_log2 - lse1) : 0.0f) * sm_scale;
                    w_buf[(4 * nb + 3) * 128 + lane_in_wg] = (v11 ? ptx_exp2(s_buf[(4 * nb + 3) * 128 + lane_in_wg] * sm_scale_log2 - lse1) : 0.0f) * sm_scale;
                }
            }
        }

        // 2. dP = dO @ V^T (if k_eq_v, V==K is already in kv_lo — 0 reload!)
        if (!k_eq_v) {
            #pragma unroll 1
            for (int sl = 0; sl < 8; ++sl) {
                cp_async_load_slab_seq(kv_lo_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, v_head, s_vm, kv_n, S, sl * 64, tid);
            }
            cp_async_commit();
            cp_async_wait_0();
            __syncthreads();
        }

        const uint32_t do_wg = do_smem_u32 + wg_slab_off;
        wgmma_fence();
        wgmma_slab_qk_ss_nofence<true>(acc, do_wg + 0u * SLAB_BYTES, kv_wg + 0u * SLAB_BYTES);
        wgmma_slab_qk_ss_nofence<false>(acc, do_wg + 1u * SLAB_BYTES, kv_wg + 1u * SLAB_BYTES);
        wgmma_slab_qk_ss_nofence<false>(acc, do_wg + 2u * SLAB_BYTES, kv_wg + 2u * SLAB_BYTES);
        wgmma_slab_qk_ss_nofence<false>(acc, do_wg + 3u * SLAB_BYTES, kv_wg + 3u * SLAB_BYTES);
        wgmma_commit_group();
        wgmma_wait_group_0();
        __syncthreads();

        reduce_2wg_s32_to_sbuf(acc, s_buf, wg_id, lane_in_wg);

        // Compute dS = W_buf * (dP_sbuf - Delta) directly into ds_reg[16] (acc[32] is DEAD -> 0 B stack!)
        uint32_t ds_reg[16];
        pack_ds_from_smem_to_rs16(w_buf, s_buf, del0, del1, lane_in_wg, ds_reg);

        // 3. dQ += dS @ K — 16 BACK-TO-BACK RS HGMMAs in ONE wgmma group! (0 reload if k_eq_v!)
        if (!k_eq_v) {
            #pragma unroll 1
            for (int sl = 0; sl < 8; ++sl) {
                cp_async_load_slab_seq(kv_lo_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, k_head, s_km, kv_n, S, sl * 64, tid);
            }
            cp_async_commit();
            cp_async_wait_0();
            __syncthreads();
        }
        wgmma_fence();
        wgmma_slab_pv_rs_nofence(dq0, ds_reg, kv_wg + 0u * SLAB_BYTES);
        wgmma_slab_pv_rs_nofence(dq1, ds_reg, kv_wg + 1u * SLAB_BYTES);
        wgmma_slab_pv_rs_nofence(dq2, ds_reg, kv_wg + 2u * SLAB_BYTES);
        wgmma_slab_pv_rs_nofence(dq3, ds_reg, kv_wg + 3u * SLAB_BYTES);
        wgmma_commit_group();
        wgmma_wait_group_0();
        __syncthreads();
    }

    // 100% coalesced STG.E.128 epilogue
    epilogue_store_2wg_gqa_stg128(smem, dq_batch, s_dqh, s_dqm, h_q_base, pack_gqa, q_seq_start, S, 0,   256, dq0, 1.0f, 1.0f, wg_id, lane_in_wg, tid);
    epilogue_store_2wg_gqa_stg128(smem, dq_batch, s_dqh, s_dqm, h_q_base, pack_gqa, q_seq_start, S, 64,  320, dq1, 1.0f, 1.0f, wg_id, lane_in_wg, tid);
    epilogue_store_2wg_gqa_stg128(smem, dq_batch, s_dqh, s_dqm, h_q_base, pack_gqa, q_seq_start, S, 128, 384, dq2, 1.0f, 1.0f, wg_id, lane_in_wg, tid);
    epilogue_store_2wg_gqa_stg128(smem, dq_batch, s_dqh, s_dqm, h_q_base, pack_gqa, q_seq_start, S, 192, 448, dq3, 1.0f, 1.0f, wg_id, lane_in_wg, tid);
}

// =============================================================================
// SUITE 1 BWD dK/dV: head_dim=512 (Grid Z=2, W_buf -> 0 B Spills!, 201 KB SMEM)
// =============================================================================

__global__ void __launch_bounds__(256, 1) gemma4_hd512_bwd_dkv_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ Delta,
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    int64_t s_qb, int64_t s_qh, int64_t s_qm,
    int64_t s_kb, int64_t s_kh, int64_t s_km,
    int64_t s_vb, int64_t s_vh, int64_t s_vm,
    int64_t s_dob, int64_t s_doh, int64_t s_dom,
    int64_t s_lb, int64_t s_lh,
    int64_t s_dkb, int64_t s_dkh, int64_t s_dkm,
    int64_t s_dvb, int64_t s_dvh, int64_t s_dvm,
    int H_out,
    int H_kv,
    int gqa_group,
    int gqa_loop,
    int S,
    bool causal,
    bool has_softcap,
    bool k_eq_v,
    bool fuse_dkv,
    float sm_scale,
    float softcap,
    float inv_softcap
) {
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    const uint32_t smem_raw_u32 = smem_ptr_to_u32(smem_raw);
    const uint32_t align_delta = ((smem_raw_u32 + 1023u) & ~1023u) - smem_raw_u32;
    uint8_t* smem = smem_raw + align_delta;
    const uint32_t smem_base_u32 = smem_raw_u32 + align_delta;

    // SMEM Layout (201 KB = 205,824 B <= 228 KB Hopper):
    //   K:        8 slabs (64 KB)
    //   V:        8 slabs (64 KB)
    //   QO_256:   4 slabs (32 KB, 256-wide!)
    //   P_smem:   1 slab  (8 KB, 128B swizzled P / dS)
    //   S_buf:    32 x 128 floats (16 KB)
    //   W_buf:    32 x 128 floats (16 KB — frees 32 regs/thread -> GUARANTEED 0 B spills!)
    const uint32_t k_smem_u32 = smem_base_u32;
    const uint32_t v_smem_u32 = k_eq_v ? k_smem_u32 : (k_smem_u32 + 8u * SLAB_BYTES);
    const uint32_t qo_smem_u32 = k_smem_u32 + 16u * SLAB_BYTES;
    const uint32_t p_smem_u32 = qo_smem_u32 + 4u * SLAB_BYTES;
    uint8_t* p_smem_ptr = smem + 20u * SLAB_BYTES;
    float* s_buf = reinterpret_cast<float*>(p_smem_ptr + SLAB_BYTES);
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

    const int kv_block_idx = blockIdx.x;
    const int kv_n = kv_block_idx * 64;
    const int b_hout = blockIdx.y;
    const int b = b_hout / H_out;
    const int h_out = b_hout - b * H_out;
    const int hkv = (gqa_loop == 1) ? (h_out / gqa_group) : h_out;
    const int h_q_start = (gqa_loop == 1) ? h_out : (hkv * gqa_group);

    // Grid Z = 2: z=0 -> d=0..255, z=1 -> d=256..511 (2x less redundant FLOPs & HBM vs Z=4!)
    const int z_half = blockIdx.z;
    const int d_half_base = z_half * 256;

    const __nv_bfloat16* k_head = K + static_cast<int64_t>(b) * s_kb + static_cast<int64_t>(hkv) * s_kh;
    const __nv_bfloat16* v_head = k_eq_v ? k_head : (V + static_cast<int64_t>(b) * s_vb + static_cast<int64_t>(hkv) * s_vh);

    #pragma unroll 1
    for (int sl = 0; sl < 8; ++sl) {
        cp_async_load_slab_seq(k_smem_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, k_head, s_km, kv_n, S, sl * 64, tid);
        if (!k_eq_v) {
            cp_async_load_slab_seq(v_smem_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, v_head, s_vm, kv_n, S, sl * 64, tid);
        }
    }
    cp_async_commit();

    // wg 0 owns d_half + 0..127 (dk0, dk1, dv0, dv1); wg 1 owns d_half + 128..255 (128 regs total!)
    float dk0[32], dk1[32], dv0[32], dv1[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        dk0[i] = 0.0f; dk1[i] = 0.0f; dv0[i] = 0.0f; dv1[i] = 0.0f;
    }

    cp_async_wait_0();
    __syncthreads();

    const int q_start_blk = causal ? kv_block_idx : 0;
    const int num_q_blocks = (S + 63) / 64;
    const float sm_scale_log2 = sm_scale * LOG2E_F;
    const float softcap_log2 = softcap * LOG2E_F;
    const uint32_t wg_2sl_off = static_cast<uint32_t>(wg_id * 2) * SLAB_BYTES;

    for (int g = 0; g < gqa_loop; ++g) {
        const int hq = h_q_start + g;
        const __nv_bfloat16* q_head = Q + static_cast<int64_t>(b) * s_qb + static_cast<int64_t>(hq) * s_qh;
        const __nv_bfloat16* do_head = dO + static_cast<int64_t>(b) * s_dob + static_cast<int64_t>(hq) * s_doh;
        const float* lse_head = LSE + static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(hq) * s_lh;
        const float* del_head = Delta + static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(hq) * s_lh;

        for (int mb = q_start_blk; mb < num_q_blocks; ++mb) {
            const int q_m = mb * 64;
            const int m0 = q_m + r0;
            const int m1 = q_m + r1;
            const float lse0 = (m0 < S) ? lse_head[m0] : NEG_LARGE;
            const float lse1 = (m1 < S) ? lse_head[m1] : NEG_LARGE;
            const float del0 = (m0 < S) ? del_head[m0] : 0.0f;
            const float del1 = (m1 < S) ? del_head[m1] : 0.0f;

            // 1. S = Q @ K^T across 2 x 256-wide halves (8 HGMMAs per commit!)
            float acc[32];
            #pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const int d_h = half * 256;
                #pragma unroll 1
                for (int sl = 0; sl < 4; ++sl) {
                    cp_async_load_slab_seq(qo_smem_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, q_head, s_qm, q_m, S, d_h + sl * 64, tid);
                }
                cp_async_commit();
                cp_async_wait_0();
                __syncthreads();

                const uint32_t q_wg = qo_smem_u32 + wg_2sl_off;
                const uint32_t k_wg = k_smem_u32 + static_cast<uint32_t>(half * 4) * SLAB_BYTES + wg_2sl_off;
                wgmma_fence();
                if (half == 0) {
                    wgmma_slab_qk_ss_nofence<true>(acc, q_wg, k_wg);
                    wgmma_slab_qk_ss_nofence<false>(acc, q_wg + SLAB_BYTES, k_wg + SLAB_BYTES);
                } else {
                    wgmma_slab_qk_ss_nofence<false>(acc, q_wg, k_wg);
                    wgmma_slab_qk_ss_nofence<false>(acc, q_wg + SLAB_BYTES, k_wg + SLAB_BYTES);
                }
                wgmma_commit_group();
                wgmma_wait_group_0();
                __syncthreads();
            }

            reduce_2wg_s32_to_sbuf(acc, s_buf, wg_id, lane_in_wg);

            // Compute P -> P_smem, W -> W_buf reading S from s_buf (SMEM -> 0 B stack, 0 extra regs!)
            if (wg_id == 0) {
                const bool need_mask = (q_m + 64 > S) || (kv_n + 64 > S) || (causal && (q_m == kv_n));
                if (has_softcap) {
                    #pragma unroll 1
                    for (int nb = 0; nb < 8; ++nb) {
                        const int n0 = kv_n + 8 * nb + 2 * tid_in_group;
                        const int n1 = n0 + 1;
                        const bool v00 = !need_mask ? true : ((m0 < S) && (n0 < S) && (!causal || m0 >= n0));
                        const bool v01 = !need_mask ? true : ((m0 < S) && (n1 < S) && (!causal || m0 >= n1));
                        const bool v10 = !need_mask ? true : ((m1 < S) && (n0 < S) && (!causal || m1 >= n0));
                        const bool v11 = !need_mask ? true : ((m1 < S) && (n1 < S) && (!causal || m1 >= n1));
                        float t00 = ptx_softcap_tanh(s_buf[(4 * nb + 0) * 128 + lane_in_wg] * sm_scale * inv_softcap);
                        float t01 = ptx_softcap_tanh(s_buf[(4 * nb + 1) * 128 + lane_in_wg] * sm_scale * inv_softcap);
                        float t10 = ptx_softcap_tanh(s_buf[(4 * nb + 2) * 128 + lane_in_wg] * sm_scale * inv_softcap);
                        float t11 = ptx_softcap_tanh(s_buf[(4 * nb + 3) * 128 + lane_in_wg] * sm_scale * inv_softcap);
                        float p00 = v00 ? ptx_exp2(softcap_log2 * t00 - lse0) : 0.0f;
                        float p01 = v01 ? ptx_exp2(softcap_log2 * t01 - lse0) : 0.0f;
                        float p10 = v10 ? ptx_exp2(softcap_log2 * t10 - lse1) : 0.0f;
                        float p11 = v11 ? ptx_exp2(softcap_log2 * t11 - lse1) : 0.0f;
                        w_buf[(4 * nb + 0) * 128 + lane_in_wg] = p00 * (1.0f - t00 * t00) * sm_scale;
                        w_buf[(4 * nb + 1) * 128 + lane_in_wg] = p01 * (1.0f - t01 * t01) * sm_scale;
                        w_buf[(4 * nb + 2) * 128 + lane_in_wg] = p10 * (1.0f - t10 * t10) * sm_scale;
                        w_buf[(4 * nb + 3) * 128 + lane_in_wg] = p11 * (1.0f - t11 * t11) * sm_scale;
                        const int csw0 = nb ^ (r0 & 7);
                        const int csw1 = nb ^ (r1 & 7);
                        *reinterpret_cast<uint32_t*>(p_smem_ptr + r0 * 128 + csw0 * 16 + tid_in_group * 4) = pack_bf162_rn(p00, p01);
                        *reinterpret_cast<uint32_t*>(p_smem_ptr + r1 * 128 + csw1 * 16 + tid_in_group * 4) = pack_bf162_rn(p10, p11);
                    }
                } else {
                    #pragma unroll 1
                    for (int nb = 0; nb < 8; ++nb) {
                        const int n0 = kv_n + 8 * nb + 2 * tid_in_group;
                        const int n1 = n0 + 1;
                        const bool v00 = !need_mask ? true : ((m0 < S) && (n0 < S) && (!causal || m0 >= n0));
                        const bool v01 = !need_mask ? true : ((m0 < S) && (n1 < S) && (!causal || m0 >= n1));
                        const bool v10 = !need_mask ? true : ((m1 < S) && (n0 < S) && (!causal || m1 >= n0));
                        const bool v11 = !need_mask ? true : ((m1 < S) && (n1 < S) && (!causal || m1 >= n1));
                        float p00 = v00 ? ptx_exp2(s_buf[(4 * nb + 0) * 128 + lane_in_wg] * sm_scale_log2 - lse0) : 0.0f;
                        float p01 = v01 ? ptx_exp2(s_buf[(4 * nb + 1) * 128 + lane_in_wg] * sm_scale_log2 - lse0) : 0.0f;
                        float p10 = v10 ? ptx_exp2(s_buf[(4 * nb + 2) * 128 + lane_in_wg] * sm_scale_log2 - lse1) : 0.0f;
                        float p11 = v11 ? ptx_exp2(s_buf[(4 * nb + 3) * 128 + lane_in_wg] * sm_scale_log2 - lse1) : 0.0f;
                        w_buf[(4 * nb + 0) * 128 + lane_in_wg] = p00 * sm_scale;
                        w_buf[(4 * nb + 1) * 128 + lane_in_wg] = p01 * sm_scale;
                        w_buf[(4 * nb + 2) * 128 + lane_in_wg] = p10 * sm_scale;
                        w_buf[(4 * nb + 3) * 128 + lane_in_wg] = p11 * sm_scale;
                        const int csw0 = nb ^ (r0 & 7);
                        const int csw1 = nb ^ (r1 & 7);
                        *reinterpret_cast<uint32_t*>(p_smem_ptr + r0 * 128 + csw0 * 16 + tid_in_group * 4) = pack_bf162_rn(p00, p01);
                        *reinterpret_cast<uint32_t*>(p_smem_ptr + r1 * 128 + csw1 * 16 + tid_in_group * 4) = pack_bf162_rn(p10, p11);
                    }
                }
            }
            __syncthreads();

            // 2. dP = dO @ V^T AND in-place dV += P^T @ dO[z_half] (0 dO reloads!)
            #pragma unroll 1
            for (int half = 0; half < 2; ++half) {
                const int d_h = half * 256;
                #pragma unroll 1
                for (int sl = 0; sl < 4; ++sl) {
                    cp_async_load_slab_seq(qo_smem_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, do_head, s_dom, q_m, S, d_h + sl * 64, tid);
                }
                cp_async_commit();
                cp_async_wait_0();
                __syncthreads();

                const uint32_t do_wg = qo_smem_u32 + wg_2sl_off;
                const uint32_t v_wg = v_smem_u32 + static_cast<uint32_t>(half * 4) * SLAB_BYTES + wg_2sl_off;
                wgmma_fence();
                if (half == 0) {
                    wgmma_slab_qk_ss_nofence<true>(acc, do_wg, v_wg);
                    wgmma_slab_qk_ss_nofence<false>(acc, do_wg + SLAB_BYTES, v_wg + SLAB_BYTES);
                } else {
                    wgmma_slab_qk_ss_nofence<false>(acc, do_wg, v_wg);
                    wgmma_slab_qk_ss_nofence<false>(acc, do_wg + SLAB_BYTES, v_wg + SLAB_BYTES);
                }
                if (half == z_half) {
                    wgmma_slab_pt_do_ss_nofence(dv0, p_smem_u32, do_wg);
                    wgmma_slab_pt_do_ss_nofence(dv1, p_smem_u32, do_wg + SLAB_BYTES);
                }
                wgmma_commit_group();
                wgmma_wait_group_0();
                __syncthreads();
            }

            // 3. Reduce dP -> compute dS = W_buf * (dP_sbuf - Delta) -> P_smem (SMEM -> 0 B stack!)
            reduce_2wg_s32_to_sbuf(acc, s_buf, wg_id, lane_in_wg);
            if (wg_id == 0) {
                #pragma unroll 1
                for (int nb = 0; nb < 8; ++nb) {
                    float ds00 = w_buf[(4 * nb + 0) * 128 + lane_in_wg] * (s_buf[(4 * nb + 0) * 128 + lane_in_wg] - del0);
                    float ds01 = w_buf[(4 * nb + 1) * 128 + lane_in_wg] * (s_buf[(4 * nb + 1) * 128 + lane_in_wg] - del0);
                    float ds10 = w_buf[(4 * nb + 2) * 128 + lane_in_wg] * (s_buf[(4 * nb + 2) * 128 + lane_in_wg] - del1);
                    float ds11 = w_buf[(4 * nb + 3) * 128 + lane_in_wg] * (s_buf[(4 * nb + 3) * 128 + lane_in_wg] - del1);
                    const int csw0 = nb ^ (r0 & 7);
                    const int csw1 = nb ^ (r1 & 7);
                    *reinterpret_cast<uint32_t*>(p_smem_ptr + r0 * 128 + csw0 * 16 + tid_in_group * 4) = pack_bf162_rn(ds00, ds01);
                    *reinterpret_cast<uint32_t*>(p_smem_ptr + r1 * 128 + csw1 * 16 + tid_in_group * 4) = pack_bf162_rn(ds10, ds11);
                }
            }
            // Load Q[z_half] (256-wide from L2) into qo_smem_u32
            #pragma unroll 1
            for (int sl = 0; sl < 4; ++sl) {
                cp_async_load_slab_seq(qo_smem_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, q_head, s_qm, q_m, S, d_half_base + sl * 64, tid);
            }
            cp_async_commit();
            cp_async_wait_0();
            __syncthreads();

            // 4. dK += dS^T @ Q[z_half] — 8 HGMMAs in ONE wgmma group!
            const uint32_t q_out_wg = qo_smem_u32 + wg_2sl_off;
            wgmma_fence();
            wgmma_slab_pt_do_ss_nofence(dk0, p_smem_u32, q_out_wg);
            wgmma_slab_pt_do_ss_nofence(dk1, p_smem_u32, q_out_wg + SLAB_BYTES);
            wgmma_commit_group();
            wgmma_wait_group_0();
            __syncthreads();
        }
    }

    if (fuse_dkv) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            dk0[i] += dv0[i];
            dk1[i] += dv1[i];
        }
    }

    __nv_bfloat16* dk_head = dK + static_cast<int64_t>(b) * s_dkb + static_cast<int64_t>(h_out) * s_dkh;
    epilogue_store_2wg_seq_stg128(smem, dk_head, s_dkm, kv_n, S, d_half_base + 0,  d_half_base + 128, dk0, wg_id, lane_in_wg, tid);
    epilogue_store_2wg_seq_stg128(smem, dk_head, s_dkm, kv_n, S, d_half_base + 64, d_half_base + 192, dk1, wg_id, lane_in_wg, tid);
    if (!fuse_dkv) {
        __nv_bfloat16* dv_head = dV + static_cast<int64_t>(b) * s_dvb + static_cast<int64_t>(h_out) * s_dvh;
        epilogue_store_2wg_seq_stg128(smem, dv_head, s_dvm, kv_n, S, d_half_base + 0,  d_half_base + 128, dv0, wg_id, lane_in_wg, tid);
        epilogue_store_2wg_seq_stg128(smem, dv_head, s_dvm, kv_n, S, d_half_base + 64, d_half_base + 192, dv1, wg_id, lane_in_wg, tid);
    }
}

// =============================================================================
// SUITE 2: Sliding-Window head_dim=256 (ALL 1-Pass Grid Z=1, 0 Spills, STG.128)
// =============================================================================

__global__ void __launch_bounds__(256, 1) gemma4_swa256_fwd_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const float* __restrict__ s_aux,
    __nv_bfloat16* __restrict__ O,
    float* __restrict__ LSE,
    int64_t s_qb, int64_t s_qh, int64_t s_qm,
    int64_t s_kb, int64_t s_kh, int64_t s_km,
    int64_t s_vb, int64_t s_vh, int64_t s_vm,
    int64_t s_ob, int64_t s_oh, int64_t s_om,
    int64_t s_lb, int64_t s_lh,
    int H_kv,
    int gqa_group,
    int pack_gqa,
    int S,
    int win_span,
    bool causal,
    bool has_softcap,
    bool has_sink,
    bool k_eq_v,
    float sm_scale,
    float softcap,
    float inv_softcap
) {
    const bool has_window = (win_span >= 0);

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    const uint32_t smem_raw_u32 = smem_ptr_to_u32(smem_raw);
    const uint32_t align_delta = ((smem_raw_u32 + 1023u) & ~1023u) - smem_raw_u32;
    uint8_t* smem = smem_raw + align_delta;
    const uint32_t smem_base_u32 = smem_raw_u32 + align_delta;

    // SMEM Layout (113 KB = 115,712 B): Q(32KB) + KV_stage0(32KB) + KV_stage1(32KB) + S_buf(16KB)
    const uint32_t q_smem_u32 = smem_base_u32;
    const uint32_t kv_stage0_u32 = q_smem_u32 + 4u * SLAB_BYTES;
    const uint32_t kv_stage1_u32 = kv_stage0_u32 + 4u * SLAB_BYTES;
    float* s_buf = reinterpret_cast<float*>(smem + 12u * SLAB_BYTES);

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
    const int q_block_idx = causal ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) : static_cast<int>(blockIdx.x);
    const int q_seq_start = q_block_idx * block_seq_m;

    const int b_hk_g = blockIdx.y;
    const int subgrp = b_hk_g % groups_per_kv;
    const int b_hkv = b_hk_g / groups_per_kv;
    const int hkv = b_hkv % H_kv;
    const int b = b_hkv / H_kv;
    const int h_q_base = hkv * gqa_group + subgrp * pack_gqa;

    const __nv_bfloat16* q_batch = Q + static_cast<int64_t>(b) * s_qb;
    const __nv_bfloat16* k_head = K + static_cast<int64_t>(b) * s_kb + static_cast<int64_t>(hkv) * s_kh;
    const __nv_bfloat16* v_head = k_eq_v ? k_head : (V + static_cast<int64_t>(b) * s_vb + static_cast<int64_t>(hkv) * s_vh);
    __nv_bfloat16* o_batch = O + static_cast<int64_t>(b) * s_ob;

    #pragma unroll 1
    for (int sl = 0; sl < 4; ++sl) {
        cp_async_load_slab_gqa_packed(q_smem_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, q_batch, s_qh, s_qm, h_q_base, pack_gqa, q_seq_start, S, sl * 64, tid);
    }
    cp_async_commit();

    float o_a[32], o_b[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        o_a[i] = 0.0f; o_b[i] = 0.0f;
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
            cp_async_load_slab_seq(kv_stage0_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, k_head, s_km, kv_start_blk * 64, S, sl * 64, tid);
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
                cp_async_load_slab_seq(kv_stage1_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, v_head, s_vm, kv_n, S, sl * 64, tid);
            }
            cp_async_commit();
            cp_async_wait_1();
        } else {
            if (j + 1 < kv_end_blk) {
                const uint32_t nxt_buf = (iter & 1) ? kv_stage0_u32 : kv_stage1_u32;
                #pragma unroll 1
                for (int sl = 0; sl < 4; ++sl) {
                    cp_async_load_slab_seq(nxt_buf + static_cast<uint32_t>(sl) * SLAB_BYTES, k_head, s_km, (j + 1) * 64, S, sl * 64, tid);
                }
                cp_async_commit();
                cp_async_wait_1();
            } else {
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

        const bool need_mask = (kv_n + 64 > S)
            || (q_seq_start + block_seq_m > S)
            || (causal && (kv_n + 63 > q_seq_start))
            || (has_window && (q_seq_max - kv_n > win_span));

        float row_max0 = NEG_LARGE;
        float row_max1 = NEG_LARGE;
        if (has_softcap) {
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                const int c0 = kv_n + 8 * nb + 2 * tid_in_group;
                const int c1 = c0 + 1;
                const bool v00 = !need_mask ? true : ((q_seq0 < S) && (c0 < S) && (!causal || c0 <= q_seq0) && (!has_window || (q_seq0 - c0 <= win_span)));
                const bool v01 = !need_mask ? true : ((q_seq0 < S) && (c1 < S) && (!causal || c1 <= q_seq0) && (!has_window || (q_seq0 - c1 <= win_span)));
                const bool v10 = !need_mask ? true : ((q_seq1 < S) && (c0 < S) && (!causal || c0 <= q_seq1) && (!has_window || (q_seq1 - c0 <= win_span)));
                const bool v11 = !need_mask ? true : ((q_seq1 < S) && (c1 < S) && (!causal || c1 <= q_seq1) && (!has_window || (q_seq1 - c1 <= win_span)));
                float x00 = v00 ? (softcap_log2 * ptx_softcap_tanh(s_buf[(4 * nb + 0) * 128 + lane_in_wg] * sm_scale * inv_softcap)) : NEG_LARGE;
                float x01 = v01 ? (softcap_log2 * ptx_softcap_tanh(s_buf[(4 * nb + 1) * 128 + lane_in_wg] * sm_scale * inv_softcap)) : NEG_LARGE;
                float x10 = v10 ? (softcap_log2 * ptx_softcap_tanh(s_buf[(4 * nb + 2) * 128 + lane_in_wg] * sm_scale * inv_softcap)) : NEG_LARGE;
                float x11 = v11 ? (softcap_log2 * ptx_softcap_tanh(s_buf[(4 * nb + 3) * 128 + lane_in_wg] * sm_scale * inv_softcap)) : NEG_LARGE;
                s_reg[4 * nb + 0] = x00; s_reg[4 * nb + 1] = x01;
                s_reg[4 * nb + 2] = x10; s_reg[4 * nb + 3] = x11;
                row_max0 = fmaxf(row_max0, fmaxf(x00, x01));
                row_max1 = fmaxf(row_max1, fmaxf(x10, x11));
            }
        } else {
            #pragma unroll
            for (int nb = 0; nb < 8; ++nb) {
                const int c0 = kv_n + 8 * nb + 2 * tid_in_group;
                const int c1 = c0 + 1;
                const bool v00 = !need_mask ? true : ((q_seq0 < S) && (c0 < S) && (!causal || c0 <= q_seq0) && (!has_window || (q_seq0 - c0 <= win_span)));
                const bool v01 = !need_mask ? true : ((q_seq0 < S) && (c1 < S) && (!causal || c1 <= q_seq0) && (!has_window || (q_seq0 - c1 <= win_span)));
                const bool v10 = !need_mask ? true : ((q_seq1 < S) && (c0 < S) && (!causal || c0 <= q_seq1) && (!has_window || (q_seq1 - c0 <= win_span)));
                const bool v11 = !need_mask ? true : ((q_seq1 < S) && (c1 < S) && (!causal || c1 <= q_seq1) && (!has_window || (q_seq1 - c1 <= win_span)));
                float x00 = v00 ? (s_buf[(4 * nb + 0) * 128 + lane_in_wg] * sm_scale_log2) : NEG_LARGE;
                float x01 = v01 ? (s_buf[(4 * nb + 1) * 128 + lane_in_wg] * sm_scale_log2) : NEG_LARGE;
                float x10 = v10 ? (s_buf[(4 * nb + 2) * 128 + lane_in_wg] * sm_scale_log2) : NEG_LARGE;
                float x11 = v11 ? (s_buf[(4 * nb + 3) * 128 + lane_in_wg] * sm_scale_log2) : NEG_LARGE;
                s_reg[4 * nb + 0] = x00; s_reg[4 * nb + 1] = x01;
                s_reg[4 * nb + 2] = x10; s_reg[4 * nb + 3] = x11;
                row_max0 = fmaxf(row_max0, fmaxf(x00, x01));
                row_max1 = fmaxf(row_max1, fmaxf(x10, x11));
            }
        }

        row_max0 = row_reduce_max4(row_max0);
        row_max1 = row_reduce_max4(row_max1);
        const float m0_new = fmaxf(m0, row_max0);
        const float m1_new = fmaxf(m1, row_max1);
        const float alpha0 = (m0 > NEG_THRESH) ? ptx_exp2(m0 - m0_new) : 0.0f;
        const float alpha1 = (m1 > NEG_THRESH) ? ptx_exp2(m1 - m1_new) : 0.0f;

        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            o_a[4 * nb + 0] *= alpha0; o_a[4 * nb + 1] *= alpha0; o_a[4 * nb + 2] *= alpha1; o_a[4 * nb + 3] *= alpha1;
            o_b[4 * nb + 0] *= alpha0; o_b[4 * nb + 1] *= alpha0; o_b[4 * nb + 2] *= alpha1; o_b[4 * nb + 3] *= alpha1;
        }

        float row_sum0 = 0.0f;
        float row_sum1 = 0.0f;
        #pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
            float p00 = (s_reg[4 * nb + 0] > NEG_THRESH) ? ptx_exp2(s_reg[4 * nb + 0] - m0_new) : 0.0f;
            float p01 = (s_reg[4 * nb + 1] > NEG_THRESH) ? ptx_exp2(s_reg[4 * nb + 1] - m0_new) : 0.0f;
            float p10 = (s_reg[4 * nb + 2] > NEG_THRESH) ? ptx_exp2(s_reg[4 * nb + 2] - m1_new) : 0.0f;
            float p11 = (s_reg[4 * nb + 3] > NEG_THRESH) ? ptx_exp2(s_reg[4 * nb + 3] - m1_new) : 0.0f;
            s_reg[4 * nb + 0] = p00; s_reg[4 * nb + 1] = p01;
            s_reg[4 * nb + 2] = p10; s_reg[4 * nb + 3] = p11;
            row_sum0 += (p00 + p01);
            row_sum1 += (p10 + p11);
        }
        row_sum0 = row_reduce_sum4(row_sum0);
        row_sum1 = row_reduce_sum4(row_sum1);
        l0 = l0 * alpha0 + row_sum0;
        l1 = l1 * alpha1 + row_sum1;
        m0 = m0_new;
        m1 = m1_new;

        uint32_t p_reg[16];
        pack_f32_32_to_rs_bf16_16(s_reg, p_reg);

        if (!k_eq_v) {
            if (j + 1 < kv_end_blk) {
                #pragma unroll 1
                for (int sl = 0; sl < 4; ++sl) {
                    cp_async_load_slab_seq(kv_stage0_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, k_head, s_km, (j + 1) * 64, S, sl * 64, tid);
                }
                cp_async_commit();
                cp_async_wait_1();
            } else {
                cp_async_wait_0();
            }
            __syncthreads();
        }

        wgmma_fence();
        wgmma_slab_pv_rs_nofence(o_a, p_reg, v_buf + wg_2sl_off);
        wgmma_slab_pv_rs_nofence(o_b, p_reg, v_buf + wg_2sl_off + SLAB_BYTES);
        wgmma_commit_group();
        wgmma_wait_group_0();
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.0f) ? ptx_rcp(l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? ptx_rcp(l1) : 0.0f;
    epilogue_store_2wg_gqa_stg128(smem, o_batch, s_oh, s_om, h_q_base, pack_gqa, q_seq_start, S, 0,  128, o_a, inv_l0, inv_l1, wg_id, lane_in_wg, tid);
    epilogue_store_2wg_gqa_stg128(smem, o_batch, s_oh, s_om, h_q_base, pack_gqa, q_seq_start, S, 64, 192, o_b, inv_l0, inv_l1, wg_id, lane_in_wg, tid);

    if (wg_id == 0 && tid_in_group == 0) {
        if (q_seq0 < S) {
            LSE[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q0) * s_lh + q_seq0] = (l0 > 0.0f) ? (m0 + log2f(l0)) : NEG_LARGE;
        }
        if (q_seq1 < S) {
            LSE[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q1) * s_lh + q_seq1] = (l1 > 0.0f) ? (m1 + log2f(l1)) : NEG_LARGE;
        }
    }
}

__global__ void __launch_bounds__(256, 1) gemma4_swa256_bwd_dq_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ Delta,
    __nv_bfloat16* __restrict__ dQ,
    int64_t s_qb, int64_t s_qh, int64_t s_qm,
    int64_t s_kb, int64_t s_kh, int64_t s_km,
    int64_t s_vb, int64_t s_vh, int64_t s_vm,
    int64_t s_dob, int64_t s_doh, int64_t s_dom,
    int64_t s_lb, int64_t s_lh,
    int64_t s_dqb, int64_t s_dqh, int64_t s_dqm,
    int H_kv,
    int gqa_group,
    int pack_gqa,
    int S,
    int win_span,
    bool causal,
    bool has_softcap,
    bool k_eq_v,
    float sm_scale,
    float softcap,
    float inv_softcap
) {
    const bool has_window = (win_span >= 0);

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    const uint32_t smem_raw_u32 = smem_ptr_to_u32(smem_raw);
    const uint32_t align_delta = ((smem_raw_u32 + 1023u) & ~1023u) - smem_raw_u32;
    uint8_t* smem = smem_raw + align_delta;
    const uint32_t smem_base_u32 = smem_raw_u32 + align_delta;

    // SMEM Layout (161 KB = 164,864 B): Q(32) + dO(32) + KV0(32) + KV1(32) + S(16) + W(16)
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
    const int q_block_idx = causal ? (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) : static_cast<int>(blockIdx.x);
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
    const __nv_bfloat16* v_head = k_eq_v ? k_head : (V + static_cast<int64_t>(b) * s_vb + static_cast<int64_t>(hkv) * s_vh);
    __nv_bfloat16* dq_batch = dQ + static_cast<int64_t>(b) * s_dqb;

    #pragma unroll 1
    for (int sl = 0; sl < 4; ++sl) {
        cp_async_load_slab_gqa_packed(q_smem_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, q_batch, s_qh, s_qm, h_q_base, pack_gqa, q_seq_start, S, sl * 64, tid);
        cp_async_load_slab_gqa_packed(do_smem_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, do_batch, s_doh, s_dom, h_q_base, pack_gqa, q_seq_start, S, sl * 64, tid);
    }
    cp_async_commit();

    const int q_seq0 = q_seq_start + (r0 / pack_gqa);
    const int h_q0 = h_q_base + (r0 % pack_gqa);
    const int q_seq1 = q_seq_start + (r1 / pack_gqa);
    const int h_q1 = h_q_base + (r1 % pack_gqa);

    const float lse0 = (q_seq0 < S) ? LSE[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q0) * s_lh + q_seq0] : NEG_LARGE;
    const float lse1 = (q_seq1 < S) ? LSE[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q1) * s_lh + q_seq1] : NEG_LARGE;
    const float del0 = (q_seq0 < S) ? Delta[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q0) * s_lh + q_seq0] : 0.0f;
    const float del1 = (q_seq1 < S) ? Delta[static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(h_q1) * s_lh + q_seq1] : 0.0f;

    float dq_a[32], dq_b[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        dq_a[i] = 0.0f; dq_b[i] = 0.0f;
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
            cp_async_load_slab_seq(kv_stage0_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, k_head, s_km, kv_start_blk * 64, S, sl * 64, tid);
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
        } else {
            if (j + 1 < kv_end_blk) {
                #pragma unroll 1
                for (int sl = 0; sl < 4; ++sl) {
                    cp_async_load_slab_seq(v_buf + static_cast<uint32_t>(sl) * SLAB_BYTES, k_head, s_km, (j + 1) * 64, S, sl * 64, tid);
                }
                cp_async_commit();
                cp_async_wait_1();
            } else {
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

        if (wg_id == 0) {
            const bool need_mask = (kv_n + 64 > S)
                || (q_seq_start + block_seq_m > S)
                || (causal && (kv_n + 63 > q_seq_start))
                || (has_window && (q_seq_max - kv_n > win_span));
            if (has_softcap) {
                #pragma unroll 1
                for (int nb = 0; nb < 8; ++nb) {
                    const int c0 = kv_n + 8 * nb + 2 * tid_in_group;
                    const int c1 = c0 + 1;
                    const bool v00 = !need_mask ? true : ((q_seq0 < S) && (c0 < S) && (!causal || c0 <= q_seq0) && (!has_window || (q_seq0 - c0 <= win_span)));
                    const bool v01 = !need_mask ? true : ((q_seq0 < S) && (c1 < S) && (!causal || c1 <= q_seq0) && (!has_window || (q_seq0 - c1 <= win_span)));
                    const bool v10 = !need_mask ? true : ((q_seq1 < S) && (c0 < S) && (!causal || c0 <= q_seq1) && (!has_window || (q_seq1 - c0 <= win_span)));
                    const bool v11 = !need_mask ? true : ((q_seq1 < S) && (c1 < S) && (!causal || c1 <= q_seq1) && (!has_window || (q_seq1 - c1 <= win_span)));
                    float t00 = ptx_softcap_tanh(s_buf[(4 * nb + 0) * 128 + lane_in_wg] * sm_scale * inv_softcap);
                    float t01 = ptx_softcap_tanh(s_buf[(4 * nb + 1) * 128 + lane_in_wg] * sm_scale * inv_softcap);
                    float t10 = ptx_softcap_tanh(s_buf[(4 * nb + 2) * 128 + lane_in_wg] * sm_scale * inv_softcap);
                    float t11 = ptx_softcap_tanh(s_buf[(4 * nb + 3) * 128 + lane_in_wg] * sm_scale * inv_softcap);
                    w_buf[(4 * nb + 0) * 128 + lane_in_wg] = (v00 ? ptx_exp2(softcap_log2 * t00 - lse0) : 0.0f) * (1.0f - t00 * t00) * sm_scale;
                    w_buf[(4 * nb + 1) * 128 + lane_in_wg] = (v01 ? ptx_exp2(softcap_log2 * t01 - lse0) : 0.0f) * (1.0f - t01 * t01) * sm_scale;
                    w_buf[(4 * nb + 2) * 128 + lane_in_wg] = (v10 ? ptx_exp2(softcap_log2 * t10 - lse1) : 0.0f) * (1.0f - t10 * t10) * sm_scale;
                    w_buf[(4 * nb + 3) * 128 + lane_in_wg] = (v11 ? ptx_exp2(softcap_log2 * t11 - lse1) : 0.0f) * (1.0f - t11 * t11) * sm_scale;
                }
            } else {
                #pragma unroll 1
                for (int nb = 0; nb < 8; ++nb) {
                    const int c0 = kv_n + 8 * nb + 2 * tid_in_group;
                    const int c1 = c0 + 1;
                    const bool v00 = !need_mask ? true : ((q_seq0 < S) && (c0 < S) && (!causal || c0 <= q_seq0) && (!has_window || (q_seq0 - c0 <= win_span)));
                    const bool v01 = !need_mask ? true : ((q_seq0 < S) && (c1 < S) && (!causal || c1 <= q_seq0) && (!has_window || (q_seq0 - c1 <= win_span)));
                    const bool v10 = !need_mask ? true : ((q_seq1 < S) && (c0 < S) && (!causal || c0 <= q_seq1) && (!has_window || (q_seq1 - c0 <= win_span)));
                    const bool v11 = !need_mask ? true : ((q_seq1 < S) && (c1 < S) && (!causal || c1 <= q_seq1) && (!has_window || (q_seq1 - c1 <= win_span)));
                    w_buf[(4 * nb + 0) * 128 + lane_in_wg] = (v00 ? ptx_exp2(s_buf[(4 * nb + 0) * 128 + lane_in_wg] * sm_scale_log2 - lse0) : 0.0f) * sm_scale;
                    w_buf[(4 * nb + 1) * 128 + lane_in_wg] = (v01 ? ptx_exp2(s_buf[(4 * nb + 1) * 128 + lane_in_wg] * sm_scale_log2 - lse0) : 0.0f) * sm_scale;
                    w_buf[(4 * nb + 2) * 128 + lane_in_wg] = (v10 ? ptx_exp2(s_buf[(4 * nb + 2) * 128 + lane_in_wg] * sm_scale_log2 - lse1) : 0.0f) * sm_scale;
                    w_buf[(4 * nb + 3) * 128 + lane_in_wg] = (v11 ? ptx_exp2(s_buf[(4 * nb + 3) * 128 + lane_in_wg] * sm_scale_log2 - lse1) : 0.0f) * sm_scale;
                }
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
                cp_async_load_slab_seq(v_buf + static_cast<uint32_t>(sl) * SLAB_BYTES, k_head, s_km, (j + 1) * 64, S, sl * 64, tid);
            }
            cp_async_commit();
        }

        reduce_2wg_s32_to_sbuf(acc, s_buf, wg_id, lane_in_wg);
        uint32_t ds_reg[16];
        pack_ds_from_smem_to_rs16(w_buf, s_buf, del0, del1, lane_in_wg, ds_reg);

        // dQ += dS @ K[j] directly from resident k_buf (ZERO K reload!)
        wgmma_fence();
        wgmma_slab_pv_rs_nofence(dq_a, ds_reg, k_buf + wg_2sl_off);
        wgmma_slab_pv_rs_nofence(dq_b, ds_reg, k_buf + wg_2sl_off + SLAB_BYTES);
        wgmma_commit_group();
        wgmma_wait_group_0();
        __syncthreads();
    }

    epilogue_store_2wg_gqa_stg128(smem, dq_batch, s_dqh, s_dqm, h_q_base, pack_gqa, q_seq_start, S, 0,  128, dq_a, 1.0f, 1.0f, wg_id, lane_in_wg, tid);
    epilogue_store_2wg_gqa_stg128(smem, dq_batch, s_dqh, s_dqm, h_q_base, pack_gqa, q_seq_start, S, 64, 192, dq_b, 1.0f, 1.0f, wg_id, lane_in_wg, tid);
}

// SUITE 2 BWD dK/dV: 1-Pass Grid Z=1 (ALL 256 dims in 1 CTA -> 2x fewer FLOPs & HBM!, 169 KB SMEM)
__global__ void __launch_bounds__(256, 1) gemma4_swa256_bwd_dkv_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dO,
    const float* __restrict__ LSE,
    const float* __restrict__ Delta,
    __nv_bfloat16* __restrict__ dK,
    __nv_bfloat16* __restrict__ dV,
    int64_t s_qb, int64_t s_qh, int64_t s_qm,
    int64_t s_kb, int64_t s_kh, int64_t s_km,
    int64_t s_vb, int64_t s_vh, int64_t s_vm,
    int64_t s_dob, int64_t s_doh, int64_t s_dom,
    int64_t s_lb, int64_t s_lh,
    int64_t s_dkb, int64_t s_dkh, int64_t s_dkm,
    int64_t s_dvb, int64_t s_dvh, int64_t s_dvm,
    int H_out,
    int H_kv,
    int gqa_group,
    int gqa_loop,
    int S,
    int win_span,
    bool causal,
    bool has_softcap,
    bool k_eq_v,
    bool fuse_dkv,
    float sm_scale,
    float softcap,
    float inv_softcap
) {
    const bool has_window = (win_span >= 0);

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    const uint32_t smem_raw_u32 = smem_ptr_to_u32(smem_raw);
    const uint32_t align_delta = ((smem_raw_u32 + 1023u) & ~1023u) - smem_raw_u32;
    uint8_t* smem = smem_raw + align_delta;
    const uint32_t smem_base_u32 = smem_raw_u32 + align_delta;

    // SMEM Layout (169 KB = 173,056 B <= 228 KB Hopper):
    //   K(32) + V(32) + Q(32) + dO(32) + P_smem(8) + S_buf(16) + W_buf(16)
    const uint32_t k_smem_u32 = smem_base_u32;
    const uint32_t v_smem_u32 = k_eq_v ? k_smem_u32 : (k_smem_u32 + 4u * SLAB_BYTES);
    const uint32_t q_smem_u32 = k_smem_u32 + 8u * SLAB_BYTES;
    const uint32_t do_smem_u32 = q_smem_u32 + 4u * SLAB_BYTES;
    const uint32_t p_smem_u32 = do_smem_u32 + 4u * SLAB_BYTES;
    uint8_t* p_smem_ptr = smem + 16u * SLAB_BYTES;
    float* s_buf = reinterpret_cast<float*>(p_smem_ptr + SLAB_BYTES);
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

    const int kv_block_idx = blockIdx.x;
    const int kv_n = kv_block_idx * 64;
    const int b_hout = blockIdx.y;
    const int b = b_hout / H_out;
    const int h_out = b_hout - b * H_out;
    const int hkv = (gqa_loop == 1) ? (h_out / gqa_group) : h_out;
    const int h_q_start = (gqa_loop == 1) ? h_out : (hkv * gqa_group);

    const __nv_bfloat16* k_head = K + static_cast<int64_t>(b) * s_kb + static_cast<int64_t>(hkv) * s_kh;
    const __nv_bfloat16* v_head = k_eq_v ? k_head : (V + static_cast<int64_t>(b) * s_vb + static_cast<int64_t>(hkv) * s_vh);

    #pragma unroll 1
    for (int sl = 0; sl < 4; ++sl) {
        cp_async_load_slab_seq(k_smem_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, k_head, s_km, kv_n, S, sl * 64, tid);
        if (!k_eq_v) {
            cp_async_load_slab_seq(v_smem_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, v_head, s_vm, kv_n, S, sl * 64, tid);
        }
    }
    cp_async_commit();

    // Grid Z = 1: wg 0 owns d=0..127 (dk0, dk1, dv0, dv1); wg 1 owns d=128..255!
    float dk0[32], dk1[32], dv0[32], dv1[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        dk0[i] = 0.0f; dk1[i] = 0.0f; dv0[i] = 0.0f; dv1[i] = 0.0f;
    }

    cp_async_wait_0();
    __syncthreads();

    const int q_start_blk = causal ? kv_block_idx : 0;
    const int q_end_seq = has_window ? min(S, kv_n + 63 + win_span + 1) : S;
    const int q_end_blk = (q_end_seq + 63) / 64;

    const float sm_scale_log2 = sm_scale * LOG2E_F;
    const float softcap_log2 = softcap * LOG2E_F;
    const uint32_t wg_2sl_off = static_cast<uint32_t>(wg_id * 2) * SLAB_BYTES;

    for (int g = 0; g < gqa_loop; ++g) {
        const int hq = h_q_start + g;
        const __nv_bfloat16* q_head = Q + static_cast<int64_t>(b) * s_qb + static_cast<int64_t>(hq) * s_qh;
        const __nv_bfloat16* do_head = dO + static_cast<int64_t>(b) * s_dob + static_cast<int64_t>(hq) * s_doh;
        const float* lse_head = LSE + static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(hq) * s_lh;
        const float* del_head = Delta + static_cast<int64_t>(b) * s_lb + static_cast<int64_t>(hq) * s_lh;

        for (int mb = q_start_blk; mb < q_end_blk; ++mb) {
            const int q_m = mb * 64;
            const int m0 = q_m + r0;
            const int m1 = q_m + r1;
            const float lse0 = (m0 < S) ? lse_head[m0] : NEG_LARGE;
            const float lse1 = (m1 < S) ? lse_head[m1] : NEG_LARGE;
            const float del0 = (m0 < S) ? del_head[m0] : 0.0f;
            const float del1 = (m1 < S) ? del_head[m1] : 0.0f;

            #pragma unroll 1
            for (int sl = 0; sl < 4; ++sl) {
                cp_async_load_slab_seq(q_smem_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, q_head, s_qm, q_m, S, sl * 64, tid);
                cp_async_load_slab_seq(do_smem_u32 + static_cast<uint32_t>(sl) * SLAB_BYTES, do_head, s_dom, q_m, S, sl * 64, tid);
            }
            cp_async_commit();
            cp_async_wait_0();
            __syncthreads();

            // 1. S = Q @ K^T
            float acc[32];
            wgmma_fence();
            wgmma_slab_qk_ss_nofence<true>(acc, q_smem_u32 + wg_2sl_off, k_smem_u32 + wg_2sl_off);
            wgmma_slab_qk_ss_nofence<false>(acc, q_smem_u32 + wg_2sl_off + SLAB_BYTES, k_smem_u32 + wg_2sl_off + SLAB_BYTES);
            wgmma_commit_group();
            wgmma_wait_group_0();
            __syncthreads();

            reduce_2wg_s32_to_sbuf(acc, s_buf, wg_id, lane_in_wg);

            // Compute P -> P_smem and W -> W_buf reading S from s_buf (SMEM -> 0 B stack!)
            if (wg_id == 0) {
                const bool need_mask = (q_m + 64 > S)
                    || (kv_n + 64 > S)
                    || (causal && (q_m == kv_n))
                    || (has_window && (q_m + 63 - kv_n > win_span));
                if (has_softcap) {
                    #pragma unroll 1
                    for (int nb = 0; nb < 8; ++nb) {
                        const int n0 = kv_n + 8 * nb + 2 * tid_in_group;
                        const int n1 = n0 + 1;
                        const bool v00 = !need_mask ? true : ((m0 < S) && (n0 < S) && (!causal || m0 >= n0) && (!has_window || (m0 - n0 <= win_span)));
                        const bool v01 = !need_mask ? true : ((m0 < S) && (n1 < S) && (!causal || m0 >= n1) && (!has_window || (m0 - n1 <= win_span)));
                        const bool v10 = !need_mask ? true : ((m1 < S) && (n0 < S) && (!causal || m1 >= n0) && (!has_window || (m1 - n0 <= win_span)));
                        const bool v11 = !need_mask ? true : ((m1 < S) && (n1 < S) && (!causal || m1 >= n1) && (!has_window || (m1 - n1 <= win_span)));
                        float t00 = ptx_softcap_tanh(s_buf[(4 * nb + 0) * 128 + lane_in_wg] * sm_scale * inv_softcap);
                        float t01 = ptx_softcap_tanh(s_buf[(4 * nb + 1) * 128 + lane_in_wg] * sm_scale * inv_softcap);
                        float t10 = ptx_softcap_tanh(s_buf[(4 * nb + 2) * 128 + lane_in_wg] * sm_scale * inv_softcap);
                        float t11 = ptx_softcap_tanh(s_buf[(4 * nb + 3) * 128 + lane_in_wg] * sm_scale * inv_softcap);
                        float p00 = v00 ? ptx_exp2(softcap_log2 * t00 - lse0) : 0.0f;
                        float p01 = v01 ? ptx_exp2(softcap_log2 * t01 - lse0) : 0.0f;
                        float p10 = v10 ? ptx_exp2(softcap_log2 * t10 - lse1) : 0.0f;
                        float p11 = v11 ? ptx_exp2(softcap_log2 * t11 - lse1) : 0.0f;
                        w_buf[(4 * nb + 0) * 128 + lane_in_wg] = p00 * (1.0f - t00 * t00) * sm_scale;
                        w_buf[(4 * nb + 1) * 128 + lane_in_wg] = p01 * (1.0f - t01 * t01) * sm_scale;
                        w_buf[(4 * nb + 2) * 128 + lane_in_wg] = p10 * (1.0f - t10 * t10) * sm_scale;
                        w_buf[(4 * nb + 3) * 128 + lane_in_wg] = p11 * (1.0f - t11 * t11) * sm_scale;
                        const int csw0 = nb ^ (r0 & 7);
                        const int csw1 = nb ^ (r1 & 7);
                        *reinterpret_cast<uint32_t*>(p_smem_ptr + r0 * 128 + csw0 * 16 + tid_in_group * 4) = pack_bf162_rn(p00, p01);
                        *reinterpret_cast<uint32_t*>(p_smem_ptr + r1 * 128 + csw1 * 16 + tid_in_group * 4) = pack_bf162_rn(p10, p11);
                    }
                } else {
                    #pragma unroll 1
                    for (int nb = 0; nb < 8; ++nb) {
                        const int n0 = kv_n + 8 * nb + 2 * tid_in_group;
                        const int n1 = n0 + 1;
                        const bool v00 = !need_mask ? true : ((m0 < S) && (n0 < S) && (!causal || m0 >= n0) && (!has_window || (m0 - n0 <= win_span)));
                        const bool v01 = !need_mask ? true : ((m0 < S) && (n1 < S) && (!causal || m0 >= n1) && (!has_window || (m0 - n1 <= win_span)));
                        const bool v10 = !need_mask ? true : ((m1 < S) && (n0 < S) && (!causal || m1 >= n0) && (!has_window || (m1 - n0 <= win_span)));
                        const bool v11 = !need_mask ? true : ((m1 < S) && (n1 < S) && (!causal || m1 >= n1) && (!has_window || (m1 - n1 <= win_span)));
                        float p00 = v00 ? ptx_exp2(s_buf[(4 * nb + 0) * 128 + lane_in_wg] * sm_scale_log2 - lse0) : 0.0f;
                        float p01 = v01 ? ptx_exp2(s_buf[(4 * nb + 1) * 128 + lane_in_wg] * sm_scale_log2 - lse0) : 0.0f;
                        float p10 = v10 ? ptx_exp2(s_buf[(4 * nb + 2) * 128 + lane_in_wg] * sm_scale_log2 - lse1) : 0.0f;
                        float p11 = v11 ? ptx_exp2(s_buf[(4 * nb + 3) * 128 + lane_in_wg] * sm_scale_log2 - lse1) : 0.0f;
                        w_buf[(4 * nb + 0) * 128 + lane_in_wg] = p00 * sm_scale;
                        w_buf[(4 * nb + 1) * 128 + lane_in_wg] = p01 * sm_scale;
                        w_buf[(4 * nb + 2) * 128 + lane_in_wg] = p10 * sm_scale;
                        w_buf[(4 * nb + 3) * 128 + lane_in_wg] = p11 * sm_scale;
                        const int csw0 = nb ^ (r0 & 7);
                        const int csw1 = nb ^ (r1 & 7);
                        *reinterpret_cast<uint32_t*>(p_smem_ptr + r0 * 128 + csw0 * 16 + tid_in_group * 4) = pack_bf162_rn(p00, p01);
                        *reinterpret_cast<uint32_t*>(p_smem_ptr + r1 * 128 + csw1 * 16 + tid_in_group * 4) = pack_bf162_rn(p10, p11);
                    }
                }
            }
            __syncthreads();

            // 2. dP = dO @ V^T AND dV += P^T @ dO batched in ONE 16-HGMMA group!
            wgmma_fence();
            wgmma_slab_qk_ss_nofence<true>(acc, do_smem_u32 + wg_2sl_off, v_smem_u32 + wg_2sl_off);
            wgmma_slab_qk_ss_nofence<false>(acc, do_smem_u32 + wg_2sl_off + SLAB_BYTES, v_smem_u32 + wg_2sl_off + SLAB_BYTES);
            wgmma_slab_pt_do_ss_nofence(dv0, p_smem_u32, do_smem_u32 + wg_2sl_off);
            wgmma_slab_pt_do_ss_nofence(dv1, p_smem_u32, do_smem_u32 + wg_2sl_off + SLAB_BYTES);
            wgmma_commit_group();
            wgmma_wait_group_0();
            __syncthreads();

            // 3. Reduce dP -> dS = W_buf * (dP_sbuf - Delta) -> P_smem (SMEM -> 0 B stack!)
            reduce_2wg_s32_to_sbuf(acc, s_buf, wg_id, lane_in_wg);
            if (wg_id == 0) {
                #pragma unroll 1
                for (int nb = 0; nb < 8; ++nb) {
                    float ds00 = w_buf[(4 * nb + 0) * 128 + lane_in_wg] * (s_buf[(4 * nb + 0) * 128 + lane_in_wg] - del0);
                    float ds01 = w_buf[(4 * nb + 1) * 128 + lane_in_wg] * (s_buf[(4 * nb + 1) * 128 + lane_in_wg] - del0);
                    float ds10 = w_buf[(4 * nb + 2) * 128 + lane_in_wg] * (s_buf[(4 * nb + 2) * 128 + lane_in_wg] - del1);
                    float ds11 = w_buf[(4 * nb + 3) * 128 + lane_in_wg] * (s_buf[(4 * nb + 3) * 128 + lane_in_wg] - del1);
                    const int csw0 = nb ^ (r0 & 7);
                    const int csw1 = nb ^ (r1 & 7);
                    *reinterpret_cast<uint32_t*>(p_smem_ptr + r0 * 128 + csw0 * 16 + tid_in_group * 4) = pack_bf162_rn(ds00, ds01);
                    *reinterpret_cast<uint32_t*>(p_smem_ptr + r1 * 128 + csw1 * 16 + tid_in_group * 4) = pack_bf162_rn(ds10, ds11);
                }
            }
            __syncthreads();

            // 4. dK += dS^T @ Q (Q still resident in q_smem_u32!)
            wgmma_fence();
            wgmma_slab_pt_do_ss_nofence(dk0, p_smem_u32, q_smem_u32 + wg_2sl_off);
            wgmma_slab_pt_do_ss_nofence(dk1, p_smem_u32, q_smem_u32 + wg_2sl_off + SLAB_BYTES);
            wgmma_commit_group();
            wgmma_wait_group_0();
            __syncthreads();
        }
    }

    if (fuse_dkv) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            dk0[i] += dv0[i];
            dk1[i] += dv1[i];
        }
    }

    __nv_bfloat16* dk_head = dK + static_cast<int64_t>(b) * s_dkb + static_cast<int64_t>(h_out) * s_dkh;
    epilogue_store_2wg_seq_stg128(smem, dk_head, s_dkm, kv_n, S, 0,  128, dk0, wg_id, lane_in_wg, tid);
    epilogue_store_2wg_seq_stg128(smem, dk_head, s_dkm, kv_n, S, 64, 192, dk1, wg_id, lane_in_wg, tid);
    if (!fuse_dkv) {
        __nv_bfloat16* dv_head = dV + static_cast<int64_t>(b) * s_dvb + static_cast<int64_t>(h_out) * s_dvh;
        epilogue_store_2wg_seq_stg128(smem, dv_head, s_dvm, kv_n, S, 0,  128, dv0, wg_id, lane_in_wg, tid);
        epilogue_store_2wg_seq_stg128(smem, dv_head, s_dvm, kv_n, S, 64, 192, dv1, wg_id, lane_in_wg, tid);
    }
}

// =============================================================================
// Host Launch Helper with Dynamic SMEM Guard (<= 228 KB Hopper)
// =============================================================================

template <typename KernelFn>
static inline void set_max_dynamic_smem(KernelFn fn, int smem_bytes) {
    TORCH_CHECK(smem_bytes <= 232448, "Dynamic SMEM ", smem_bytes, " exceeds Hopper 228 KB limit (232448 B)");
    cudaError_t err = cudaFuncSetAttribute(
        reinterpret_cast<const void*>(fn),
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        smem_bytes
    );
    TORCH_CHECK(err == cudaSuccess, "cudaFuncSetAttribute failed: ", cudaGetErrorString(err));
}

} // namespace gemma4_sm90

// =============================================================================
// PyTorch C++ Bindings (6 Single-Instantiation Kernels -> Fast <25s Build!)
// =============================================================================

std::vector<torch::Tensor> hd512_fwd_bf16(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    c10::optional<torch::Tensor> s_aux,
    double sm_scale,
    double softcap,
    bool causal,
    bool output_bshd,
    int64_t pack_gqa,
    bool k_eq_v
) {
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int B = static_cast<int>(q.size(0));
    const int H_q = static_cast<int>(q.size(1));
    const int S = static_cast<int>(q.size(2));
    const int D = static_cast<int>(q.size(3));
    const int H_kv = static_cast<int>(k.size(1));
    TORCH_CHECK(D == 512, "hd512_fwd_bf16 requires head_dim == 512");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16, "hd512_fwd_bf16 requires bfloat16");

    const int gqa_group = H_q / H_kv;
    const int p_gqa = static_cast<int>(pack_gqa);
    const int block_seq_m = 64 / p_gqa;
    const int groups_per_kv = gqa_group / p_gqa;

    torch::Tensor out = output_bshd
        ? torch::empty({B, S, H_q, D}, q.options())
        : torch::empty({B, H_q, S, D}, q.options());
    torch::Tensor lse = torch::empty({B, H_q, S}, q.options().dtype(torch::kFloat32));

    const int64_t s_ob = out.stride(0);
    const int64_t s_oh = output_bshd ? out.stride(2) : out.stride(1);
    const int64_t s_om = output_bshd ? out.stride(1) : out.stride(2);

    const bool has_softcap = softcap > 0.0;
    const float inv_softcap = has_softcap ? static_cast<float>(1.0 / softcap) : 0.0f;
    const bool has_sink = s_aux.has_value() && s_aux->defined();
    torch::Tensor sink_f32 = has_sink ? s_aux->to(torch::kFloat32).contiguous() : torch::empty({0}, q.options().dtype(torch::kFloat32));
    const float* sink_ptr = has_sink ? sink_f32.data_ptr<float>() : nullptr;

    const int smem_bytes = 64 * 512 * 2 + 2 * 64 * 512 * 2 + 64 * 64 * 4 + 1024; // 214,016 B (209 KB)
    dim3 grid((S + block_seq_m - 1) / block_seq_m, B * H_kv * groups_per_kv, 1);

    gemma4_sm90::set_max_dynamic_smem(gemma4_sm90::gemma4_hd512_fwd_kernel, smem_bytes);
    gemma4_sm90::gemma4_hd512_fwd_kernel<<<grid, 256, smem_bytes, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
        sink_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        lse.data_ptr<float>(),
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        s_ob, s_oh, s_om,
        lse.stride(0), lse.stride(1),
        H_kv, gqa_group, p_gqa, S,
        causal, has_softcap, has_sink, k_eq_v,
        static_cast<float>(sm_scale), static_cast<float>(softcap), inv_softcap
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, lse};
}

std::vector<torch::Tensor> hd512_bwd_bf16(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor out,
    torch::Tensor lse,
    torch::Tensor grad_out,
    c10::optional<torch::Tensor> s_aux,
    double sm_scale,
    double softcap,
    bool causal,
    bool output_bshd,
    int64_t pack_gqa,
    bool k_eq_v,
    bool fuse_dkv,
    bool needs_q,
    bool needs_k,
    bool needs_v,
    bool needs_sink
) {
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int B = static_cast<int>(q.size(0));
    const int H_q = static_cast<int>(q.size(1));
    const int S = static_cast<int>(q.size(2));
    const int D = static_cast<int>(q.size(3));
    const int H_kv = static_cast<int>(k.size(1));
    const int gqa_group = H_q / H_kv;
    const int p_gqa = static_cast<int>(pack_gqa);
    const int block_seq_m = 64 / p_gqa;
    const int groups_per_kv = gqa_group / p_gqa;

    const int64_t s_ob = out.stride(0);
    const int64_t s_oh = output_bshd ? out.stride(2) : out.stride(1);
    const int64_t s_om = output_bshd ? out.stride(1) : out.stride(2);
    const int64_t s_dob = grad_out.stride(0);
    const int64_t s_doh = output_bshd ? grad_out.stride(2) : grad_out.stride(1);
    const int64_t s_dom = output_bshd ? grad_out.stride(1) : grad_out.stride(2);

    const auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>());
    const auto* k_ptr = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>());
    const auto* v_ptr = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>());
    const auto* o_ptr = reinterpret_cast<const __nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    const auto* do_ptr = reinterpret_cast<const __nv_bfloat16*>(grad_out.data_ptr<at::BFloat16>());
    const float* lse_ptr = lse.data_ptr<float>();

    torch::Tensor delta = torch::empty({B, H_q, S}, q.options().dtype(torch::kFloat32));
    {
        dim3 grid_d((S + 7) / 8, B * H_q, 1);
        gemma4_sm90::gemma4_bwd_delta_kernel<512><<<grid_d, 256, 0, stream>>>(
            o_ptr, do_ptr, delta.data_ptr<float>(),
            s_ob, s_oh, s_om,
            s_dob, s_doh, s_dom,
            delta.stride(0), delta.stride(1),
            H_q, S
        );
    }

    const bool has_softcap = softcap > 0.0;
    const float inv_softcap = has_softcap ? static_cast<float>(1.0 / softcap) : 0.0f;

    // 2. dQ (1-pass Grid Z = 1!)
    torch::Tensor dq = needs_q ? torch::empty({B, H_q, S, D}, q.options()) : torch::empty({0}, q.options());
    if (needs_q) {
        const int smem_dq = 64 * 512 * 2 + 64 * 512 * 2 + 2 * 64 * 256 * 2 + 2 * 64 * 64 * 4 + 1024; // 230,400 B (225 KB)
        dim3 grid_dq((S + block_seq_m - 1) / block_seq_m, B * H_kv * groups_per_kv, 1);
        gemma4_sm90::set_max_dynamic_smem(gemma4_sm90::gemma4_hd512_bwd_dq_kernel, smem_dq);
        gemma4_sm90::gemma4_hd512_bwd_dq_kernel<<<grid_dq, 256, smem_dq, stream>>>(
            q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(dq.data_ptr<at::BFloat16>()),
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            s_dob, s_doh, s_dom,
            lse.stride(0), lse.stride(1),
            dq.stride(0), dq.stride(1), dq.stride(2),
            H_kv, gqa_group, p_gqa, S,
            causal, has_softcap, k_eq_v,
            static_cast<float>(sm_scale), static_cast<float>(softcap), inv_softcap
        );
    }

    // 3. dK / dV (Grid Z = 2, 0 B spills, 0 atomics, deterministic!)
    torch::Tensor dk = (needs_k || fuse_dkv) ? torch::empty({B, H_kv, S, D}, k.options()) : torch::empty({0}, k.options());
    torch::Tensor dv = (needs_v && !fuse_dkv) ? torch::empty({B, H_kv, S, D}, v.options()) : torch::empty({0}, v.options());
    if (needs_k || needs_v) {
        const bool use_qh_parallel = (gqa_group > 1) && (static_cast<int64_t>(B) * S <= 16384);
        const int H_out = use_qh_parallel ? H_q : H_kv;
        const int gqa_loop = use_qh_parallel ? 1 : gqa_group;
        torch::Tensor dk_work = use_qh_parallel ? torch::empty({B, H_q, S, D}, k.options()) : dk;
        torch::Tensor dv_work = fuse_dkv ? dk_work : (use_qh_parallel ? torch::empty({B, H_q, S, D}, v.options()) : dv);

        const int smem_dkv = 2 * 64 * 512 * 2 + 64 * 256 * 2 + 64 * 64 * 2 + 2 * 64 * 64 * 4 + 1024; // 205,824 B (201 KB)
        dim3 grid_dkv((S + 63) / 64, B * H_out, 2);
        auto* dk_ptr = reinterpret_cast<__nv_bfloat16*>(dk_work.data_ptr<at::BFloat16>());
        auto* dv_ptr = reinterpret_cast<__nv_bfloat16*>(dv_work.data_ptr<at::BFloat16>());

        gemma4_sm90::set_max_dynamic_smem(gemma4_sm90::gemma4_hd512_bwd_dkv_kernel, smem_dkv);
        gemma4_sm90::gemma4_hd512_bwd_dkv_kernel<<<grid_dkv, 256, smem_dkv, stream>>>(
            q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta.data_ptr<float>(), dk_ptr, dv_ptr,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            s_dob, s_doh, s_dom,
            lse.stride(0), lse.stride(1),
            dk_work.stride(0), dk_work.stride(1), dk_work.stride(2),
            dv_work.stride(0), dv_work.stride(1), dv_work.stride(2),
            H_out, H_kv, gqa_group, gqa_loop, S,
            causal, has_softcap, k_eq_v, fuse_dkv,
            static_cast<float>(sm_scale), static_cast<float>(softcap), inv_softcap
        );

        if (use_qh_parallel) {
            const int64_t sd_vec8 = (static_cast<int64_t>(S) * D) / 8;
            dim3 grid_red(static_cast<unsigned int>((sd_vec8 + 255) / 256), B * H_kv, 1);
            if (needs_k || fuse_dkv) {
                gemma4_sm90::gemma4_reduce_gqa_bf16_kernel<<<grid_red, 256, 0, stream>>>(
                    dk_ptr, reinterpret_cast<__nv_bfloat16*>(dk.data_ptr<at::BFloat16>()),
                    H_kv, gqa_group, S, D
                );
            }
            if (needs_v && !fuse_dkv) {
                gemma4_sm90::gemma4_reduce_gqa_bf16_kernel<<<grid_red, 256, 0, stream>>>(
                    dv_ptr, reinterpret_cast<__nv_bfloat16*>(dv.data_ptr<at::BFloat16>()),
                    H_kv, gqa_group, S, D
                );
            }
        }
    }

    torch::Tensor dsink = (needs_sink && s_aux.has_value() && s_aux->defined())
        ? torch::empty({H_q}, q.options().dtype(torch::kFloat32))
        : torch::empty({0}, q.options().dtype(torch::kFloat32));
    if (needs_sink && s_aux.has_value() && s_aux->defined()) {
        torch::Tensor sink_f32 = s_aux->to(torch::kFloat32).contiguous();
        gemma4_sm90::gemma4_bwd_dsink_kernel<<<H_q, 256, 0, stream>>>(
            sink_f32.data_ptr<float>(), lse_ptr, delta.data_ptr<float>(), dsink.data_ptr<float>(),
            B, H_q, S
        );
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq, dk, dv, dsink};
}

std::vector<torch::Tensor> swa256_fwd_bf16(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    c10::optional<torch::Tensor> s_aux,
    double sm_scale,
    double softcap,
    int64_t win_span,
    bool causal,
    bool output_bshd,
    int64_t pack_gqa,
    bool k_eq_v
) {
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int B = static_cast<int>(q.size(0));
    const int H_q = static_cast<int>(q.size(1));
    const int S = static_cast<int>(q.size(2));
    const int D = static_cast<int>(q.size(3));
    const int H_kv = static_cast<int>(k.size(1));
    TORCH_CHECK(D == 256, "swa256_fwd_bf16 requires head_dim == 256");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16, "swa256_fwd_bf16 requires bfloat16");

    const int gqa_group = H_q / H_kv;
    const int p_gqa = static_cast<int>(pack_gqa);
    const int block_seq_m = 64 / p_gqa;
    const int groups_per_kv = gqa_group / p_gqa;

    torch::Tensor out = output_bshd
        ? torch::empty({B, S, H_q, D}, q.options())
        : torch::empty({B, H_q, S, D}, q.options());
    torch::Tensor lse = torch::empty({B, H_q, S}, q.options().dtype(torch::kFloat32));

    const int64_t s_ob = out.stride(0);
    const int64_t s_oh = output_bshd ? out.stride(2) : out.stride(1);
    const int64_t s_om = output_bshd ? out.stride(1) : out.stride(2);

    const bool has_softcap = softcap > 0.0;
    const float inv_softcap = has_softcap ? static_cast<float>(1.0 / softcap) : 0.0f;
    const bool has_sink = s_aux.has_value() && s_aux->defined();
    torch::Tensor sink_f32 = has_sink ? s_aux->to(torch::kFloat32).contiguous() : torch::empty({0}, q.options().dtype(torch::kFloat32));
    const float* sink_ptr = has_sink ? sink_f32.data_ptr<float>() : nullptr;

    const int smem_bytes = 64 * 256 * 2 + 2 * 64 * 256 * 2 + 64 * 64 * 4 + 1024; // 115,712 B (113 KB)
    dim3 grid((S + block_seq_m - 1) / block_seq_m, B * H_kv * groups_per_kv, 1);

    gemma4_sm90::set_max_dynamic_smem(gemma4_sm90::gemma4_swa256_fwd_kernel, smem_bytes);
    gemma4_sm90::gemma4_swa256_fwd_kernel<<<grid, 256, smem_bytes, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>()),
        sink_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        lse.data_ptr<float>(),
        q.stride(0), q.stride(1), q.stride(2),
        k.stride(0), k.stride(1), k.stride(2),
        v.stride(0), v.stride(1), v.stride(2),
        s_ob, s_oh, s_om,
        lse.stride(0), lse.stride(1),
        H_kv, gqa_group, p_gqa, S, static_cast<int>(win_span),
        causal, has_softcap, has_sink, k_eq_v,
        static_cast<float>(sm_scale), static_cast<float>(softcap), inv_softcap
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, lse};
}

std::vector<torch::Tensor> swa256_bwd_bf16(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor out,
    torch::Tensor lse,
    torch::Tensor grad_out,
    c10::optional<torch::Tensor> s_aux,
    double sm_scale,
    double softcap,
    int64_t win_span,
    bool causal,
    bool output_bshd,
    int64_t pack_gqa,
    bool k_eq_v,
    bool fuse_dkv,
    bool needs_q,
    bool needs_k,
    bool needs_v,
    bool needs_sink
) {
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int B = static_cast<int>(q.size(0));
    const int H_q = static_cast<int>(q.size(1));
    const int S = static_cast<int>(q.size(2));
    const int D = static_cast<int>(q.size(3));
    const int H_kv = static_cast<int>(k.size(1));
    const int gqa_group = H_q / H_kv;
    const int p_gqa = static_cast<int>(pack_gqa);
    const int block_seq_m = 64 / p_gqa;
    const int groups_per_kv = gqa_group / p_gqa;

    const int64_t s_ob = out.stride(0);
    const int64_t s_oh = output_bshd ? out.stride(2) : out.stride(1);
    const int64_t s_om = output_bshd ? out.stride(1) : out.stride(2);
    const int64_t s_dob = grad_out.stride(0);
    const int64_t s_doh = output_bshd ? grad_out.stride(2) : grad_out.stride(1);
    const int64_t s_dom = output_bshd ? grad_out.stride(1) : grad_out.stride(2);

    const auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<at::BFloat16>());
    const auto* k_ptr = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<at::BFloat16>());
    const auto* v_ptr = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<at::BFloat16>());
    const auto* o_ptr = reinterpret_cast<const __nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    const auto* do_ptr = reinterpret_cast<const __nv_bfloat16*>(grad_out.data_ptr<at::BFloat16>());
    const float* lse_ptr = lse.data_ptr<float>();

    torch::Tensor delta = torch::empty({B, H_q, S}, q.options().dtype(torch::kFloat32));
    {
        dim3 grid_d((S + 7) / 8, B * H_q, 1);
        gemma4_sm90::gemma4_bwd_delta_kernel<256><<<grid_d, 256, 0, stream>>>(
            o_ptr, do_ptr, delta.data_ptr<float>(),
            s_ob, s_oh, s_om,
            s_dob, s_doh, s_dom,
            delta.stride(0), delta.stride(1),
            H_q, S
        );
    }

    const bool has_softcap = softcap > 0.0;
    const float inv_softcap = has_softcap ? static_cast<float>(1.0 / softcap) : 0.0f;

    torch::Tensor dq = needs_q ? torch::empty({B, H_q, S, D}, q.options()) : torch::empty({0}, q.options());
    if (needs_q) {
        const int smem_dq = 4 * 64 * 256 * 2 + 2 * 64 * 64 * 4 + 1024; // 164,864 B (161 KB)
        dim3 grid_dq((S + block_seq_m - 1) / block_seq_m, B * H_kv * groups_per_kv, 1);
        gemma4_sm90::set_max_dynamic_smem(gemma4_sm90::gemma4_swa256_bwd_dq_kernel, smem_dq);
        gemma4_sm90::gemma4_swa256_bwd_dq_kernel<<<grid_dq, 256, smem_dq, stream>>>(
            q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(dq.data_ptr<at::BFloat16>()),
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            s_dob, s_doh, s_dom,
            lse.stride(0), lse.stride(1),
            dq.stride(0), dq.stride(1), dq.stride(2),
            H_kv, gqa_group, p_gqa, S, static_cast<int>(win_span),
            causal, has_softcap, k_eq_v,
            static_cast<float>(sm_scale), static_cast<float>(softcap), inv_softcap
        );
    }

    torch::Tensor dk = (needs_k || fuse_dkv) ? torch::empty({B, H_kv, S, D}, k.options()) : torch::empty({0}, k.options());
    torch::Tensor dv = (needs_v && !fuse_dkv) ? torch::empty({B, H_kv, S, D}, v.options()) : torch::empty({0}, v.options());
    if (needs_k || needs_v) {
        const bool use_qh_parallel = (gqa_group > 1) && (static_cast<int64_t>(B) * S <= 8192);
        const int H_out = use_qh_parallel ? H_q : H_kv;
        const int gqa_loop = use_qh_parallel ? 1 : gqa_group;
        torch::Tensor dk_work = use_qh_parallel ? torch::empty({B, H_q, S, D}, k.options()) : dk;
        torch::Tensor dv_work = fuse_dkv ? dk_work : (use_qh_parallel ? torch::empty({B, H_q, S, D}, v.options()) : dv);

        const int smem_dkv = 4 * 64 * 256 * 2 + 64 * 64 * 2 + 2 * 64 * 64 * 4 + 1024; // 173,056 B (169 KB)
        dim3 grid_dkv((S + 63) / 64, B * H_out, 1); // 1-pass Grid Z = 1!
        auto* dk_ptr = reinterpret_cast<__nv_bfloat16*>(dk_work.data_ptr<at::BFloat16>());
        auto* dv_ptr = reinterpret_cast<__nv_bfloat16*>(dv_work.data_ptr<at::BFloat16>());

        gemma4_sm90::set_max_dynamic_smem(gemma4_sm90::gemma4_swa256_bwd_dkv_kernel, smem_dkv);
        gemma4_sm90::gemma4_swa256_bwd_dkv_kernel<<<grid_dkv, 256, smem_dkv, stream>>>(
            q_ptr, k_ptr, v_ptr, do_ptr, lse_ptr, delta.data_ptr<float>(), dk_ptr, dv_ptr,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            s_dob, s_doh, s_dom,
            lse.stride(0), lse.stride(1),
            dk_work.stride(0), dk_work.stride(1), dk_work.stride(2),
            dv_work.stride(0), dv_work.stride(1), dv_work.stride(2),
            H_out, H_kv, gqa_group, gqa_loop, S, static_cast<int>(win_span),
            causal, has_softcap, k_eq_v, fuse_dkv,
            static_cast<float>(sm_scale), static_cast<float>(softcap), inv_softcap
        );

        if (use_qh_parallel) {
            const int64_t sd_vec8 = (static_cast<int64_t>(S) * D) / 8;
            dim3 grid_red(static_cast<unsigned int>((sd_vec8 + 255) / 256), B * H_kv, 1);
            if (needs_k || fuse_dkv) {
                gemma4_sm90::gemma4_reduce_gqa_bf16_kernel<<<grid_red, 256, 0, stream>>>(
                    dk_ptr, reinterpret_cast<__nv_bfloat16*>(dk.data_ptr<at::BFloat16>()),
                    H_kv, gqa_group, S, D
                );
            }
            if (needs_v && !fuse_dkv) {
                gemma4_sm90::gemma4_reduce_gqa_bf16_kernel<<<grid_red, 256, 0, stream>>>(
                    dv_ptr, reinterpret_cast<__nv_bfloat16*>(dv.data_ptr<at::BFloat16>()),
                    H_kv, gqa_group, S, D
                );
            }
        }
    }

    torch::Tensor dsink = (needs_sink && s_aux.has_value() && s_aux->defined())
        ? torch::empty({H_q}, q.options().dtype(torch::kFloat32))
        : torch::empty({0}, q.options().dtype(torch::kFloat32));
    if (needs_sink && s_aux.has_value() && s_aux->defined()) {
        torch::Tensor sink_f32 = s_aux->to(torch::kFloat32).contiguous();
        gemma4_sm90::gemma4_bwd_dsink_kernel<<<H_q, 256, 0, stream>>>(
            sink_f32.data_ptr<float>(), lse_ptr, delta.data_ptr<float>(), dsink.data_ptr<float>(),
            B, H_q, S
        );
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dq, dk, dv, dsink};
}
"""


# =============================================================================
# 3. JIT Extension Loader (`load_inline`, lean 6-kernel build < 25s on H100!)
# =============================================================================

_EXT_LOCK = threading.Lock()
_EXT_MOD: Any = None
_EXT_BUILD_DIR: str | None = None


def get_sm90_ptx_extension(*, verbose: bool = False) -> Any:
    """Compile (once per process) and return the raw CUDA/PTX sm_90a extension."""
    global _EXT_MOD, _EXT_BUILD_DIR
    if _EXT_MOD is not None:
        return _EXT_MOD
    if not (TORCH_AVAILABLE and torch.cuda.is_available()):
        raise RuntimeError("CUDA is required to compile gemma4_sm90_ptx_attn")
    with _EXT_LOCK:
        if _EXT_MOD is not None:
            return _EXT_MOD
        from torch.utils.cpp_extension import load_inline

        build_dir = os.environ.get("GEMMA4_SM90_PTX_BUILD_DIR")
        if build_dir:
            os.makedirs(build_dir, exist_ok=True)
            _EXT_BUILD_DIR = build_dir

        _EXT_MOD = load_inline(
            name="gemma4_sm90_ptx_ext",
            cpp_sources=CPP_HEADER_SOURCE,
            cuda_sources=CUDA_PTX_SOURCE,
            functions=[
                "hd512_fwd_bf16",
                "hd512_bwd_bf16",
                "swa256_fwd_bf16",
                "swa256_bwd_bf16",
            ],
            extra_cflags=["-O3", "-std=c++17"],
            extra_cuda_cflags=[
                "-gencode=arch=compute_90a,code=sm_90a",
                "-O3",
                "-std=c++17",
                "--use_fast_math",
                "-Xptxas",
                "-v",
                "-lineinfo",
            ],
            build_directory=build_dir,
            verbose=verbose,
        )
        return _EXT_MOD


def is_hopper_sm90_device(device: Any) -> bool:
    """Return True strictly on Hopper sm_90 (cc == (9, 0)); avoids sm_120 trap."""
    if not (TORCH_AVAILABLE and torch.cuda.is_available()):
        return False
    if getattr(device, "type", None) != "cuda":
        return False
    sm_major, sm_minor = torch.cuda.get_device_capability(device)
    return (sm_major == 9) and (sm_minor == 0)


# =============================================================================
# 4. Exact Chunked FP32 Reference Fallback (Zero Atomics, fp32_max_err <= 2e-6)
# =============================================================================


def _torch_exact_attention_fallback(
    q: Any,
    k: Any,
    v: Any,
    *,
    sm_scale: float,
    softcap: float = 0.0,
    causal: bool = True,
    sliding_window: int | None = None,
    s_aux: Any = None,
    output_bshd: bool = False,
    chunk_q: int = 512,
) -> Any:
    """Exact IEEE FP32 chunked attention fallback (preserves fp32_max_err <= 2e-6 and autograd)."""
    orig_dtype = q.dtype
    qf = q.float()
    kf = k.float()
    vf = kf if (v is k) else v.float()
    B, H_q, S_q, D = qf.shape
    _, H_kv, S_k, _ = kf.shape
    group = H_q // H_kv
    if group > 1:
        kf = kf.repeat_interleave(group, dim=1)
        vf = vf.repeat_interleave(group, dim=1)

    win_span = (int(sliding_window) - 1) if (sliding_window is not None and int(sliding_window) > 0) else None
    k_idx = torch.arange(S_k, device=q.device)[None, :]
    sink_col_base = s_aux.float().view(1, H_q, 1, 1) if (s_aux is not None) else None

    out_chunks = []
    for q0 in range(0, S_q, chunk_q):
        q1 = min(S_q, q0 + chunk_q)
        q_blk = qf[:, :, q0:q1, :]
        scores = torch.matmul(q_blk, kf.transpose(-2, -1)) * float(sm_scale)
        if softcap > 0.0:
            scores = float(softcap) * torch.tanh(scores / float(softcap))

        q_idx = torch.arange(q0, q1, device=q.device)[:, None]
        valid = torch.ones((q1 - q0, S_k), device=q.device, dtype=torch.bool)
        if causal:
            valid = valid & (q_idx >= k_idx)
        if win_span is not None:
            valid = valid & ((q_idx - k_idx) <= win_span)
        scores = scores.masked_fill(~valid[None, None, :, :], float("-inf"))

        if sink_col_base is not None:
            sink_col = sink_col_base.expand(B, H_q, q1 - q0, 1)
            full_logits = torch.cat([scores, sink_col], dim=-1)
            probs = torch.softmax(full_logits, dim=-1)[..., :-1]
        else:
            probs = torch.softmax(scores, dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0)

        out_chunks.append(torch.matmul(probs, vf))

    out_bhsd = torch.cat(out_chunks, dim=2).to(orig_dtype)
    if output_bshd:
        return out_bhsd.transpose(1, 2).contiguous()
    return out_bhsd


# =============================================================================
# 5. Pure-NumPy FP64 Reference & Verification Helpers (CPU/macOS Testable)
# =============================================================================


def _np_safe_tanh(x: np.ndarray) -> np.ndarray:
    ax = np.abs(x)
    u = np.exp(-2.0 * ax)
    return np.copysign((1.0 - u) / (1.0 + u), x)


def cpu_reference_gemma4_attn(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    sm_scale: float | None = None,
    softcap: float = 0.0,
    causal: bool = True,
    sliding_window: int | None = None,
    s_aux: np.ndarray | None = None,
    grad_out: np.ndarray | None = None,
    k_eq_v: bool = False,
) -> dict[str, np.ndarray | None]:
    """Exact FP64 forward + analytical backward for Gemma-4 attention (d=512 global or d=256 SWA)."""
    qf = q.astype(np.float64)
    kf = k.astype(np.float64)
    vf = kf if k_eq_v else v.astype(np.float64)
    B, H_q, S_q, D = qf.shape
    _, H_kv, S_k, _ = kf.shape
    group = H_q // H_kv
    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)

    k_rep = np.repeat(kf, group, axis=1)
    v_rep = np.repeat(vf, group, axis=1)

    raw_scores = np.einsum("bhmd,bhnd->bhmn", qf, k_rep) * scale
    if softcap > 0.0:
        t_val = _np_safe_tanh(raw_scores / softcap)
        logits = softcap * t_val
    else:
        t_val = np.zeros_like(raw_scores)
        logits = raw_scores

    q_idx = np.arange(S_q)[:, None]
    k_idx = np.arange(S_k)[None, :]
    valid = np.ones((S_q, S_k), dtype=bool)
    if causal:
        valid = valid & (q_idx >= k_idx)
    if sliding_window is not None and sliding_window > 0:
        valid = valid & ((q_idx - k_idx) <= (sliding_window - 1))
    c_mask = valid[None, None, :, :]
    logits_masked = np.where(c_mask, logits, -np.inf)

    if s_aux is not None:
        sink = s_aux.astype(np.float64).reshape(1, H_q, 1, 1)
        sink_col = np.broadcast_to(sink, (B, H_q, S_q, 1))
        full_logits = np.concatenate([logits_masked, sink_col], axis=-1)
        m = np.max(full_logits, axis=-1, keepdims=True)
        ex = np.exp(full_logits - m)
        denom = np.sum(ex, axis=-1, keepdims=True)
        probs = ex[..., :-1] / denom
        p_sink = ex[..., -1] / denom.squeeze(-1)
        lse = (m + np.log(denom)).squeeze(-1)
    else:
        m = np.max(logits_masked, axis=-1, keepdims=True)
        m_safe = np.where(np.isneginf(m), 0.0, m)
        ex = np.where(c_mask, np.exp(logits_masked - m_safe), 0.0)
        denom = np.sum(ex, axis=-1, keepdims=True)
        probs = np.where(denom > 0.0, ex / denom, 0.0)
        p_sink = None
        lse = np.where(denom.squeeze(-1) > 0.0, m_safe.squeeze(-1) + np.log(denom.squeeze(-1)), -np.inf)

    out = np.einsum("bhmn,bhnd->bhmd", probs, v_rep)

    if grad_out is None:
        return {"out": out, "lse": lse, "dq": None, "dk": None, "dv": None, "dsink": None}

    dof = grad_out.astype(np.float64)
    delta = np.sum(out * dof, axis=-1)
    dp = np.einsum("bhmd,bhnd->bhmn", dof, v_rep)
    dlogits = probs * (dp - delta[..., None])
    if softcap > 0.0:
        dscores = dlogits * (1.0 - t_val * t_val) * scale
    else:
        dscores = dlogits * scale

    dq = np.einsum("bhmn,bhnd->bhmd", dscores, k_rep)
    dk_rep = np.einsum("bhmn,bhmd->bhnd", dscores, qf)
    dv_rep = np.einsum("bhmn,bhmd->bhnd", probs, dof)

    dk = dk_rep.reshape(B, H_kv, group, S_k, D).sum(axis=2)
    dv = dv_rep.reshape(B, H_kv, group, S_k, D).sum(axis=2)
    if k_eq_v:
        dk = dk + dv
        dv = None

    dsink = None
    if s_aux is not None and p_sink is not None:
        dsink = -np.sum(p_sink * delta, axis=(0, 2))

    return {"out": out, "lse": lse, "dq": dq, "dk": dk, "dv": dv, "dsink": dsink}


# =============================================================================
# 6. PyTorch Autograd Functions & Drop-In Wrappers
# =============================================================================


def _ensure_last_dim_contig(t: Any) -> Any:
    return t if t.stride(-1) == 1 else t.contiguous()


if TORCH_AVAILABLE:

    class _Gemma4Hd512Sm90PtxFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            s_aux: torch.Tensor | None,
            sm_scale: float,
            softcap: float,
            causal: bool,
            output_bshd: bool,
            pack_gqa_req: int,
        ) -> torch.Tensor:
            k_is_v_obj = k is v
            k_eq_v = k_is_v_obj or (
                k.data_ptr() == v.data_ptr() and k.shape == v.shape and k.stride() == v.stride()
            )
            q_c = _ensure_last_dim_contig(q)
            k_c = _ensure_last_dim_contig(k)
            v_c = k_c if k_eq_v else _ensure_last_dim_contig(v)

            _, H_q, _, _ = q_c.shape
            _, H_kv, _, _ = k_c.shape
            group = H_q // H_kv
            pack_gqa = resolve_pack_gqa(group, 64, pack_gqa_req, max_pack=8)

            ext = get_sm90_ptx_extension()
            out, lse = ext.hd512_fwd_bf16(
                q_c, k_c, v_c, s_aux,
                float(sm_scale), float(softcap), bool(causal), bool(output_bshd),
                int(pack_gqa), bool(k_eq_v),
            )
            has_sink = s_aux is not None
            sink_saved = s_aux if has_sink else torch.empty(0, device=q_c.device, dtype=torch.float32)
            ctx.save_for_backward(q_c, k_c, v_c, out, lse, sink_saved)
            ctx.sm_scale = float(sm_scale)
            ctx.softcap = float(softcap)
            ctx.causal = bool(causal)
            ctx.output_bshd = bool(output_bshd)
            ctx.pack_gqa = int(pack_gqa)
            ctx.k_eq_v = bool(k_eq_v)
            ctx.k_is_v_obj = bool(k_is_v_obj)
            ctx.has_sink = bool(has_sink)
            ctx.sink_dtype = s_aux.dtype if has_sink else None
            return out

        @staticmethod
        def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
            q_c, k_c, v_c, out, lse, sink_saved = ctx.saved_tensors
            do_c = _ensure_last_dim_contig(grad_out)
            needs_q, needs_k, needs_v, needs_sink = ctx.needs_input_grad[:4]
            fuse_dkv = ctx.k_eq_v and ctx.k_is_v_obj and needs_k and needs_v
            s_aux_opt = sink_saved if ctx.has_sink else None

            ext = get_sm90_ptx_extension()
            dq, dk, dv, dsink = ext.hd512_bwd_bf16(
                q_c, k_c, v_c, out, lse, do_c, s_aux_opt,
                ctx.sm_scale, ctx.softcap, ctx.causal, ctx.output_bshd,
                ctx.pack_gqa, ctx.k_eq_v, fuse_dkv,
                bool(needs_q), bool(needs_k), bool(needs_v), bool(needs_sink),
            )
            dq_out = dq if needs_q else None
            if fuse_dkv:
                dk_out, dv_out = dk, None
            else:
                dk_out = dk if needs_k else None
                dv_out = dv if needs_v else None
            dsink_out = dsink.to(ctx.sink_dtype) if (ctx.has_sink and needs_sink) else None
            return dq_out, dk_out, dv_out, dsink_out, None, None, None, None, None

    class _Gemma4Swa256Sm90PtxFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            s_aux: torch.Tensor | None,
            sm_scale: float,
            softcap: float,
            win_span: int,
            causal: bool,
            output_bshd: bool,
            pack_gqa_req: int,
        ) -> torch.Tensor:
            k_is_v_obj = k is v
            k_eq_v = k_is_v_obj or (
                k.data_ptr() == v.data_ptr() and k.shape == v.shape and k.stride() == v.stride()
            )
            q_c = _ensure_last_dim_contig(q)
            k_c = _ensure_last_dim_contig(k)
            v_c = k_c if k_eq_v else _ensure_last_dim_contig(v)

            _, H_q, _, _ = q_c.shape
            _, H_kv, _, _ = k_c.shape
            group = H_q // H_kv
            pack_gqa = resolve_pack_gqa(group, 64, pack_gqa_req, max_pack=2)

            ext = get_sm90_ptx_extension()
            out, lse = ext.swa256_fwd_bf16(
                q_c, k_c, v_c, s_aux,
                float(sm_scale), float(softcap), int(win_span), bool(causal),
                bool(output_bshd), int(pack_gqa), bool(k_eq_v),
            )
            has_sink = s_aux is not None
            sink_saved = s_aux if has_sink else torch.empty(0, device=q_c.device, dtype=torch.float32)
            ctx.save_for_backward(q_c, k_c, v_c, out, lse, sink_saved)
            ctx.sm_scale = float(sm_scale)
            ctx.softcap = float(softcap)
            ctx.win_span = int(win_span)
            ctx.causal = bool(causal)
            ctx.output_bshd = bool(output_bshd)
            ctx.pack_gqa = int(pack_gqa)
            ctx.k_eq_v = bool(k_eq_v)
            ctx.k_is_v_obj = bool(k_is_v_obj)
            ctx.has_sink = bool(has_sink)
            ctx.sink_dtype = s_aux.dtype if has_sink else None
            return out

        @staticmethod
        def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[Any, ...]:
            q_c, k_c, v_c, out, lse, sink_saved = ctx.saved_tensors
            do_c = _ensure_last_dim_contig(grad_out)
            needs_q, needs_k, needs_v, needs_sink = ctx.needs_input_grad[:4]
            fuse_dkv = ctx.k_eq_v and ctx.k_is_v_obj and needs_k and needs_v
            s_aux_opt = sink_saved if ctx.has_sink else None

            ext = get_sm90_ptx_extension()
            dq, dk, dv, dsink = ext.swa256_bwd_bf16(
                q_c, k_c, v_c, out, lse, do_c, s_aux_opt,
                ctx.sm_scale, ctx.softcap, ctx.win_span, ctx.causal, ctx.output_bshd,
                ctx.pack_gqa, ctx.k_eq_v, fuse_dkv,
                bool(needs_q), bool(needs_k), bool(needs_v), bool(needs_sink),
            )
            dq_out = dq if needs_q else None
            if fuse_dkv:
                dk_out, dv_out = dk, None
            else:
                dk_out = dk if needs_k else None
                dv_out = dv if needs_v else None
            dsink_out = dsink.to(ctx.sink_dtype) if (ctx.has_sink and needs_sink) else None
            return dq_out, dk_out, dv_out, dsink_out, None, None, None, None, None, None


def gemma4_hd512_sm90_ptx(
    q: Any,
    k: Any,
    v: Any,
    *,
    sm_scale: float | None = None,
    softcap: float = 0.0,
    causal: bool = True,
    s_aux: Any = None,
    output_bshd: bool = False,
    pack_gqa: int = 0,
) -> Any:
    """Raw CUDA C++ + Inline PTX Hopper sm_90a wgmma Global Attention (head_dim=512)."""
    scale = (1.0 / math.sqrt(q.shape[-1])) if sm_scale is None else float(sm_scale)
    sc = float(softcap or 0.0)
    if (
        TORCH_AVAILABLE
        and q.dtype == torch.bfloat16
        and q.shape[-1] == 512
        and q.shape[-2] == k.shape[-2]
        and is_hopper_sm90_device(q.device)
    ):
        return _Gemma4Hd512Sm90PtxFn.apply(
            q, k, v, s_aux, scale, sc, bool(causal), bool(output_bshd), int(pack_gqa),
        )
    return _torch_exact_attention_fallback(
        q, k, v, sm_scale=scale, softcap=sc, causal=causal,
        sliding_window=None, s_aux=s_aux, output_bshd=output_bshd,
    )


def gemma4_swa256_sm90_ptx(
    query: Any,
    key: Any,
    value: Any,
    *,
    sm_scale: float | None = None,
    softcap: float | None = None,
    sliding_window: int | None = None,
    sinks: Any = None,
    causal: bool = True,
    output_bshd: bool = True,
    pack_gqa: int = 0,
) -> Any:
    """Raw CUDA C++ + Inline PTX Hopper sm_90a wgmma Sliding-Window Attention (head_dim=256)."""
    scale = (query.shape[-1] ** -0.5) if sm_scale is None else float(sm_scale)
    sc = float(softcap) if (softcap is not None and float(softcap) > 0.0) else 0.0
    win_span = (int(sliding_window) - 1) if (sliding_window is not None and int(sliding_window) > 0) else -1
    if (
        TORCH_AVAILABLE
        and query.dtype == torch.bfloat16
        and query.shape[-1] == 256
        and query.shape[-2] == key.shape[-2]
        and is_hopper_sm90_device(query.device)
    ):
        return _Gemma4Swa256Sm90PtxFn.apply(
            query, key, value, sinks, scale, sc, int(win_span), bool(causal),
            bool(output_bshd), int(pack_gqa),
        )
    return _torch_exact_attention_fallback(
        query, key, value, sm_scale=scale, softcap=sc, causal=causal,
        sliding_window=sliding_window, s_aux=sinks, output_bshd=output_bshd,
    )


# Drop-in exact-signature wrappers for wave8_single_mode.py
def cand_E_gqa_packed_2way_hd512(
    q: Any,
    k: Any,
    v: Any,
    *,
    sm_scale: float | None = None,
    softcap: float = 0.0,
    causal: bool = True,
    s_aux: Any = None,
    output_bshd: bool = False,
    pack_gqa: int = 0,
    dkv_mode: str = "auto",
    num_stages_override: int = 0,
    use_tma: bool = True,
) -> Any:
    """Drop-in replacement for `cand_E_gqa_packed_2way_hd512` powered by Wave-11 sm_90a raw PTX wgmma."""
    _ = (dkv_mode, num_stages_override, use_tma)
    return gemma4_hd512_sm90_ptx(
        q, k, v,
        sm_scale=sm_scale, softcap=softcap, causal=causal,
        s_aux=s_aux, output_bshd=output_bshd, pack_gqa=pack_gqa,
    )


def gemma4_swa256_v8_triton(
    query: Any,
    key: Any,
    value: Any,
    *,
    sm_scale: float | None = None,
    softcap: float | None = None,
    sliding_window: int | None = None,
    sinks: Any = None,
    output_bshd: bool = True,
    pack_gqa: int = 1,
    bwd_dkv_mode: str = "split",
    num_stages_override: int = 0,
    allow_cudnn_sdpa: bool = True,
    use_tma: bool = True,
) -> Any:
    """Drop-in replacement for `gemma4_swa256_v8_triton` powered by Wave-11 sm_90a raw PTX wgmma."""
    _ = (bwd_dkv_mode, num_stages_override, allow_cudnn_sdpa, use_tma)
    eff_pack = 0 if pack_gqa == 1 else int(pack_gqa)
    return gemma4_swa256_sm90_ptx(
        query, key, value,
        sm_scale=sm_scale, softcap=softcap, sliding_window=sliding_window,
        sinks=sinks, causal=True, output_bshd=output_bshd, pack_gqa=eff_pack,
    )


def warm_gemma4_sm90_ptx_kernels(device: Any = "cuda", verbose: bool = False) -> float:
    """Compile and warm both hd=512 and swa256 sm_90a raw CUDA/PTX kernels outside timed windows."""
    if not (TORCH_AVAILABLE and torch.cuda.is_available()):
        return 0.0
    import time

    get_sm90_ptx_extension(verbose=verbose)
    q512 = torch.randn((1, 16, 128, 512), device=device, dtype=torch.bfloat16, requires_grad=True)
    k512 = torch.randn((1, 2, 128, 512), device=device, dtype=torch.bfloat16, requires_grad=True)
    v512 = torch.randn((1, 2, 128, 512), device=device, dtype=torch.bfloat16, requires_grad=True)
    cand_E_gqa_packed_2way_hd512(q512, k512, v512, sm_scale=1.0, softcap=0.0, output_bshd=True).sum().backward()

    q256 = torch.randn((1, 16, 128, 256), device=device, dtype=torch.bfloat16, requires_grad=True)
    k256 = torch.randn((1, 8, 128, 256), device=device, dtype=torch.bfloat16, requires_grad=True)
    v256 = torch.randn((1, 8, 128, 256), device=device, dtype=torch.bfloat16, requires_grad=True)
    gemma4_swa256_v8_triton(q256, k256, v256, sm_scale=1.0, sliding_window=64, output_bshd=True).sum().backward()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = cand_E_gqa_packed_2way_hd512(q512.detach(), k512.detach(), v512.detach(), sm_scale=1.0, output_bshd=True)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e6
