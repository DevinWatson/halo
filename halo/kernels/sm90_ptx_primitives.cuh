#pragma once
#ifndef HALO_SM90_PTX_PRIMITIVES_CUH
#define HALO_SM90_PTX_PRIMITIVES_CUH

/*
 * Wave-11 Zero-Dependency NVIDIA Hopper (GH100 / sm_90a) Raw CUDA C++ & Inline PTX Primitives.
 *
 * Dependencies: ONLY standard CUDA headers (<cuda_runtime.h>, <cuda_bf16.h>, <cuda_fp16.h>, <stdint.h>).
 * Guarantees:
 *   - 0 external libraries (no CUTLASS, no CuTe, no CUB, no Triton).
 *   - 0 atomics anywhere (100% bitwise-deterministic warp/block reductions).
 *   - Exact Hopper sm_90a PTX ISA 8.x syntax for MUFU SFU ops, LDG.E.128/STG.E.128,
 *     cp.async.cg.shared.global.L2::128B, mbarrier, setmaxnreg, and wgmma.mma_async.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace halo_sm90 {

// ============================================================================
// Mathematical Constants (FP32)
// ============================================================================
static constexpr float PTX_LOG2E = 1.44269504088896340736f;
static constexpr float PTX_LN2 = 0.69314718055994530942f;
static constexpr float PTX_NEG_TWO_LOG2E = -2.88539008177792681472f;
static constexpr float PTX_SQRT_2_OVER_PI = 0.79788456080286535588f;
static constexpr float PTX_GELU_K = 0.044715f;
static constexpr int HOPPER_NUM_SMS = 132;
static constexpr uint32_t HOPPER_MAX_DYNAMIC_SMEM_BYTES = 232448u; // 227 KB safe cap (< 228 KB GH100 max)

// ============================================================================
// 1. Hopper SFU (MUFU) Inline PTX Math Wrappers
// ============================================================================

__device__ __forceinline__ float ptx_ex2_f32(float x) {
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_lg2_f32(float x) {
    float y;
    asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_rcp_f32(float x) {
    float y;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_rcp_rn_f32(float x) {
    float y;
    asm volatile("rcp.rn.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_rsqrt_f32(float x) {
    float y;
    asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_rsqrt_precise_f32(float x) {
    float y = ptx_rsqrt_f32(x);
    // Single Newton-Raphson step yields full 24-bit IEEE FP32 accuracy (< 1 ULP).
    return y * (1.5f - 0.5f * x * y * y);
}

/*
 * Native Hopper SFU 1-instruction tanh(x) via `tanh.approx.f32` (MUFU.TANH, PTX ISA 7.0+ / sm_75+).
 * Saturates cleanly to +/-1.0f for large |x| with zero NaNs and ~4x higher SFU throughput than ex2+rcp.
 */
__device__ __forceinline__ float ptx_fast_tanh_f32(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    float y;
    asm volatile("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    float ax = fabsf(x);
    float e = ptx_ex2_f32(PTX_NEG_TWO_LOG2E * ax);
    float t = (1.0f - e) * ptx_rcp_f32(1.0f + e);
    return (x < 0.0f) ? -t : t;
#endif
}

__device__ __forceinline__ float ptx_selp_f32(bool pred, float a, float b) {
    float out;
    int p = pred ? 1 : 0;
    asm volatile(
        "{\n\t"
        ".reg .pred %p;\n\t"
        "setp.ne.s32 %p, %3, 0;\n\t"
        "selp.f32 %0, %1, %2, %p;\n\t"
        "}\n\t"
        : "=f"(out)
        : "f"(a), "f"(b), "r"(p)
    );
    return out;
}

/*
 * Overflow-free fast sigmoid(x) via MUFU.EX2 + MUFU.RCP.
 * Clamps argument to [-88, 88] so ex2 never hits +inf (preventing (-inf)*0 NaN in SiLU).
 */
__device__ __forceinline__ float ptx_fast_sigmoid_f32(float x) {
    float xc = fminf(fmaxf(x, -88.0f), 88.0f);
    float e = ptx_ex2_f32(-PTX_LOG2E * xc);
    return ptx_rcp_f32(1.0f + e);
}

// ============================================================================
// 2. 128-bit Vectorized Global Memory Ops (LDG.E.128 / STG.E.128)
// ============================================================================

__device__ __forceinline__ uint4 ptx_ldg128(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.nc.v4.b32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
        : "memory"
    );
    return v;
}

__device__ __forceinline__ uint4 ptx_ldg128_cs(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.cs.v4.b32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
        : "memory"
    );
    return v;
}

__device__ __forceinline__ void ptx_stg128(void* ptr, uint4 v) {
    asm volatile(
        "st.global.v4.b32 [%0], {%1, %2, %3, %4};"
        :
        : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory"
    );
}

// ============================================================================
// 3. Shared Memory Address Conversion & Async Copy (cp.async)
// ============================================================================

__device__ __forceinline__ uint32_t ptx_smem_ptr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void ptx_cp_async_16b_cg(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16;"
        :
        : "r"(smem_addr), "l"(gmem_ptr)
        : "memory"
    );
}

__device__ __forceinline__ void ptx_cp_async_16b_cg_pred(
    uint32_t smem_addr,
    const void* gmem_ptr,
    int src_bytes
) {
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
        :
        : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
        : "memory"
    );
}

__device__ __forceinline__ void ptx_cp_async_16b_cg(void* smem_ptr, const void* gmem_ptr) {
    ptx_cp_async_16b_cg(ptx_smem_ptr(smem_ptr), gmem_ptr);
}

__device__ __forceinline__ void ptx_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void ptx_cp_async_wait_group() {
    static_assert(N >= 0, "cp.async wait_group N must be >= 0");
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ptx_cp_async_wait_all() {
    asm volatile("cp.async.wait_all;" ::: "memory");
}

// ============================================================================
// 4. Hopper sm_90a mbarrier & Dynamic Register Reallocation (setmaxnreg)
// ============================================================================

__device__ __forceinline__ void mbarrier_init(uint32_t smem_addr, uint32_t arrive_count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "mbarrier.init.shared::cta.b64 [%0], %1;"
        :
        : "r"(smem_addr), "r"(arrive_count)
        : "memory"
    );
#else
    (void)smem_addr;
    (void)arrive_count;
#endif
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint32_t smem_addr, uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
        :
        : "r"(smem_addr), "r"(tx_bytes)
        : "memory"
    );
#else
    (void)smem_addr;
    (void)tx_bytes;
#endif
}

__device__ __forceinline__ void mbarrier_expect_tx(uint32_t smem_addr, uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "mbarrier.expect_tx.shared::cta.b64 [%0], %1;"
        :
        : "r"(smem_addr), "r"(tx_bytes)
        : "memory"
    );
#else
    (void)smem_addr;
    (void)tx_bytes;
#endif
}

__device__ __forceinline__ void mbarrier_wait_parity(uint32_t smem_addr, uint32_t phase_parity) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t suspend_ticks = 0x989680u;
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "LAB_MBAR_WAIT_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n\t"
        "@P1 bra.uni LAB_MBAR_DONE_%=;\n\t"
        "bra.uni LAB_MBAR_WAIT_%=;\n\t"
        "LAB_MBAR_DONE_%=:\n\t"
        "}\n\t"
        :
        : "r"(smem_addr), "r"(phase_parity), "r"(suspend_ticks)
        : "memory"
    );
#else
    (void)smem_addr;
    (void)phase_parity;
#endif
}

template <int RegCount>
__device__ __forceinline__ void setmaxnreg_inc() {
    static_assert(RegCount >= 24 && RegCount <= 256 && (RegCount % 8 == 0),
                  "setmaxnreg_inc requires RegCount multiple of 8 in [24, 256]");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(RegCount));
#endif
}

template <int RegCount>
__device__ __forceinline__ void setmaxnreg_dec() {
    static_assert(RegCount >= 24 && RegCount <= 256 && (RegCount % 8 == 0),
                  "setmaxnreg_dec requires RegCount multiple of 8 in [24, 256]");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(RegCount));
#endif
}

// ============================================================================
// 5. Hopper sm_90a WGMMA Matrix Descriptor & m64n64k16 BF16->FP32 MMA Helpers
// ============================================================================

/*
 * Exact 64-bit Hopper WGMMA Shared Memory Matrix Descriptor (PTX ISA 8.x Sec. 9.7.14.5):
 *   Bits  0..13 (14b): (smem_addr & 0x3FFFF) >> 4   (start address in 16B units)
 *   Bits 16..29 (14b): (lbo       & 0x3FFFF) >> 4   (leading dimension byte offset in 16B units)
 *   Bits 32..45 (14b): (sbo       & 0x3FFFF) >> 4   (stride dimension byte offset in 16B units)
 *   Bits 49..51  (3b): base_offset & 0x7            (matrix base offset, 0 for 128B-aligned tiles)
 *   Bits 62..63  (2b): swizzle_mode & 0x3           (0=none, 1=128B, 2=64B, 3=32B)
 */
__host__ __device__ __forceinline__ uint64_t encode_wgmma_smem_desc(
    uint32_t smem_addr,
    uint32_t lbo,
    uint32_t sbo,
    uint32_t swizzle_mode = 1u,
    uint32_t base_offset = 0u
) {
    uint64_t desc = 0ULL;
    desc |= static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4);
    desc |= static_cast<uint64_t>((lbo & 0x3FFFFu) >> 4) << 16;
    desc |= static_cast<uint64_t>((sbo & 0x3FFFFu) >> 4) << 32;
    desc |= static_cast<uint64_t>(base_offset & 0x7u) << 49;
    desc |= static_cast<uint64_t>(swizzle_mode & 0x3u) << 62;
    return desc;
}

__device__ __forceinline__ void wgmma_fence() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void wgmma_commit_group() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void wgmma_wait_group() {
    static_assert(N >= 0 && N <= 7, "wgmma.wait_group N must be in [0, 7]");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
#endif
}

/*
 * Exact Warpgroup (128 threads) m64n64k16 accumulator D[0..31] coordinate mapping:
 *   reg_idx = n_tile * 4 + r * 2 + c, with n_tile in [0, 7], r in [0, 1], c in [0, 1].
 */
__host__ __device__ __forceinline__ void wgmma_m64n64_d_coord(
    int wg_tid,
    int reg_idx,
    int& row,
    int& col
) {
    int warp_id = wg_tid >> 5;
    int lane_id = wg_tid & 31;
    int group_id = lane_id >> 2;
    int tid_in_group = lane_id & 3;
    int n_tile = reg_idx >> 2;
    int r = (reg_idx >> 1) & 1;
    int c = reg_idx & 1;
    row = warp_id * 16 + group_id + r * 8;
    col = n_tile * 8 + tid_in_group * 2 + c;
}

/*
 * Exact Warpgroup (128 threads) m64n64k16 register-A (4x uint32_t = 8 BF16) coordinate mapping:
 *   elem_idx = reg_a_idx * 2 + half_idx, with reg_a_idx in [0, 3], half_idx in [0, 1].
 */
__host__ __device__ __forceinline__ void wgmma_m64k16_a_coord(
    int wg_tid,
    int reg_a_idx,
    int half_idx,
    int& row,
    int& col_k
) {
    int warp_id = wg_tid >> 5;
    int lane_id = wg_tid & 31;
    int group_id = lane_id >> 2;
    int tid_in_group = lane_id & 3;
    int k_half = (reg_a_idx >> 1) & 1;
    int r = reg_a_idx & 1;
    row = warp_id * 16 + group_id + r * 8;
    col_k = k_half * 8 + tid_in_group * 2 + half_idx;
}

/*
 * Hopper sm_90a WGMMA SS (A in SMEM desc_a, B in SMEM desc_b):
 *   wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16
 *       {d0..d31}, desc_a, desc_b, scale_d, imm_scale_a, imm_scale_b, imm_trans_a, imm_trans_b;
 */
template <int ScaleD = 1, int ScaleA = 1, int ScaleB = 1, int TransA = 0, int TransB = 0>
__device__ __forceinline__ void wgmma_m64n64k16_f32_bf16_ss(
    float d[32],
    uint64_t desc_a,
    uint64_t desc_b
) {
    static_assert(ScaleD == 0 || ScaleD == 1, "ScaleD must be 0 or 1");
    static_assert(ScaleA == 1 || ScaleA == -1, "ScaleA must be 1 or -1");
    static_assert(ScaleB == 1 || ScaleB == -1, "ScaleB must be 1 or -1");
    static_assert(TransA == 0 || TransA == 1, "TransA must be 0 or 1");
    static_assert(TransB == 0 || TransB == 1, "TransB must be 0 or 1");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "{\n\t"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31}, "
        "%32, %33, %34, %35, %36, %37, %38;\n\t"
        "}\n\t"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(desc_a), "l"(desc_b),
          "n"(ScaleD), "n"(ScaleA), "n"(ScaleB), "n"(TransA), "n"(TransB)
    );
#else
    (void)d;
    (void)desc_a;
    (void)desc_b;
#endif
}

/*
 * Hopper sm_90a WGMMA RS (A in 4x u32 registers, B in SMEM desc_b):
 *   wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16
 *       {d0..d31}, {a0, a1, a2, a3}, desc_b, scale_d, imm_scale_a, imm_scale_b, imm_trans_b;
 * Note: RS operand list intentionally has NO imm_trans_a flag per PTX ISA 8.x.
 */
template <int ScaleD = 1, int ScaleA = 1, int ScaleB = 1, int TransB = 0>
__device__ __forceinline__ void wgmma_m64n64k16_f32_bf16_rs(
    float d[32],
    const uint32_t a[4],
    uint64_t desc_b
) {
    static_assert(ScaleD == 0 || ScaleD == 1, "ScaleD must be 0 or 1");
    static_assert(ScaleA == 1 || ScaleA == -1, "ScaleA must be 1 or -1");
    static_assert(ScaleB == 1 || ScaleB == -1, "ScaleB must be 1 or -1");
    static_assert(TransB == 0 || TransB == 1, "TransB must be 0 or 1");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "{\n\t"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, "
        "%8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, "
        "%24, %25, %26, %27, %28, %29, %30, %31}, "
        "{%32, %33, %34, %35}, %36, %37, %38, %39, %40;\n\t"
        "}\n\t"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "l"(desc_b),
          "n"(ScaleD), "n"(ScaleA), "n"(ScaleB), "n"(TransB)
    );
#else
    (void)d;
    (void)a;
    (void)desc_b;
#endif
}

// ============================================================================
// 6. Deterministic Warp-Butterfly & Block Reductions (0 Atomics)
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

/*
 * Bitwise-deterministic block sum reduction across NumWarps warps (<= 32).
 * Sums warp partials in fixed ascending warp order 0 .. NumWarps-1 (zero atomics).
 */
template <int NumWarps>
__device__ __forceinline__ float block_reduce_sum_f32(float v, float smem_warp[NumWarps]) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_reduce_sum_f32(v);
    if (lane == 0) {
        smem_warp[warp] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < NumWarps; ++w) {
            acc += smem_warp[w];
        }
        smem_warp[0] = acc;
    }
    __syncthreads();
    float res = smem_warp[0];
    __syncthreads();
    return res;
}

/*
 * Bitwise-deterministic block max reduction across NumWarps warps (<= 32).
 */
template <int NumWarps>
__device__ __forceinline__ float block_reduce_max_f32(float v, float smem_warp[NumWarps]) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_reduce_max_f32(v);
    if (lane == 0) {
        smem_warp[warp] = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float acc = smem_warp[0];
        #pragma unroll
        for (int w = 1; w < NumWarps; ++w) {
            acc = fmaxf(acc, smem_warp[w]);
        }
        smem_warp[0] = acc;
    }
    __syncthreads();
    float res = smem_warp[0];
    __syncthreads();
    return res;
}

// ============================================================================
// 7. Strict-Aliasing-Safe 128-bit Vector Pack/Unpack Traits (BF16 / FP16 / FP32)
// ============================================================================

__device__ __forceinline__ float2 bf16x2_u32_to_f32x2(uint32_t packed) {
    __nv_bfloat162 b2(
        __ushort_as_bfloat16(static_cast<unsigned short>(packed & 0xFFFFu)),
        __ushort_as_bfloat16(static_cast<unsigned short>(packed >> 16))
    );
    return __bfloat1622float2(b2);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float a, float b) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(a, b);
    uint32_t lo = static_cast<uint32_t>(__bfloat16_as_ushort(b2.x));
    uint32_t hi = static_cast<uint32_t>(__bfloat16_as_ushort(b2.y));
    return lo | (hi << 16);
}

__device__ __forceinline__ float2 fp16x2_u32_to_f32x2(uint32_t packed) {
    __half2 h2(
        __ushort_as_half(static_cast<unsigned short>(packed & 0xFFFFu)),
        __ushort_as_half(static_cast<unsigned short>(packed >> 16))
    );
    return __half22float2(h2);
}

__device__ __forceinline__ uint32_t f32x2_to_fp16x2_u32(float a, float b) {
    __half2 h2 = __floats2half2_rn(a, b);
    uint32_t lo = static_cast<uint32_t>(__half_as_ushort(h2.x));
    uint32_t hi = static_cast<uint32_t>(__half_as_ushort(h2.y));
    return lo | (hi << 16);
}

template <typename T>
struct PtxVecTraits;

template <>
struct PtxVecTraits<float> {
    static constexpr int VEC = 4;

    __device__ __forceinline__ static float to_f32(float v) { return v; }
    __device__ __forceinline__ static float from_f32(float v) { return v; }
    __device__ __forceinline__ static float round_t(float v) { return v; }

    __device__ __forceinline__ static void load128(const float* ptr, float out[4]) {
        uint4 raw = ptx_ldg128(ptr);
        out[0] = __uint_as_float(raw.x);
        out[1] = __uint_as_float(raw.y);
        out[2] = __uint_as_float(raw.z);
        out[3] = __uint_as_float(raw.w);
    }

    __device__ __forceinline__ static void store128(float* ptr, const float in[4]) {
        uint4 raw;
        raw.x = __float_as_uint(in[0]);
        raw.y = __float_as_uint(in[1]);
        raw.z = __float_as_uint(in[2]);
        raw.w = __float_as_uint(in[3]);
        ptx_stg128(ptr, raw);
    }
};

template <>
struct PtxVecTraits<__nv_bfloat16> {
    static constexpr int VEC = 8;

    __device__ __forceinline__ static float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }
    __device__ __forceinline__ static __nv_bfloat16 from_f32(float v) { return __float2bfloat16_rn(v); }
    __device__ __forceinline__ static float round_t(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

    __device__ __forceinline__ static void load128(const __nv_bfloat16* ptr, float out[8]) {
        uint4 raw = ptx_ldg128(ptr);
        float2 f0 = bf16x2_u32_to_f32x2(raw.x);
        float2 f1 = bf16x2_u32_to_f32x2(raw.y);
        float2 f2 = bf16x2_u32_to_f32x2(raw.z);
        float2 f3 = bf16x2_u32_to_f32x2(raw.w);
        out[0] = f0.x; out[1] = f0.y;
        out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y;
        out[6] = f3.x; out[7] = f3.y;
    }

    __device__ __forceinline__ static void store128(__nv_bfloat16* ptr, const float in[8]) {
        uint4 raw;
        raw.x = f32x2_to_bf16x2_u32(in[0], in[1]);
        raw.y = f32x2_to_bf16x2_u32(in[2], in[3]);
        raw.z = f32x2_to_bf16x2_u32(in[4], in[5]);
        raw.w = f32x2_to_bf16x2_u32(in[6], in[7]);
        ptx_stg128(ptr, raw);
    }
};

template <>
struct PtxVecTraits<__half> {
    static constexpr int VEC = 8;

    __device__ __forceinline__ static float to_f32(__half v) { return __half2float(v); }
    __device__ __forceinline__ static __half from_f32(float v) { return __float2half_rn(v); }
    __device__ __forceinline__ static float round_t(float v) { return __half2float(__float2half_rn(v)); }

    __device__ __forceinline__ static void load128(const __half* ptr, float out[8]) {
        uint4 raw = ptx_ldg128(ptr);
        float2 f0 = fp16x2_u32_to_f32x2(raw.x);
        float2 f1 = fp16x2_u32_to_f32x2(raw.y);
        float2 f2 = fp16x2_u32_to_f32x2(raw.z);
        float2 f3 = fp16x2_u32_to_f32x2(raw.w);
        out[0] = f0.x; out[1] = f0.y;
        out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y;
        out[6] = f3.x; out[7] = f3.y;
    }

    __device__ __forceinline__ static void store128(__half* ptr, const float in[8]) {
        uint4 raw;
        raw.x = f32x2_to_fp16x2_u32(in[0], in[1]);
        raw.y = f32x2_to_fp16x2_u32(in[2], in[3]);
        raw.z = f32x2_to_fp16x2_u32(in[4], in[5]);
        raw.w = f32x2_to_fp16x2_u32(in[6], in[7]);
        ptx_stg128(ptr, raw);
    }
};

// Dynamic SMEM guard for Hopper 228 KB opt-in limit
template <typename KernelFn>
inline cudaError_t configure_hopper_dynamic_smem(KernelFn kernel, uint32_t smem_bytes) {
    if (smem_bytes > HOPPER_MAX_DYNAMIC_SMEM_BYTES) {
        return cudaErrorInvalidValue;
    }
    if (smem_bytes > 49152u) {
        return cudaFuncSetAttribute(
            kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem_bytes)
        );
    }
    return cudaSuccess;
}

} // namespace halo_sm90

#endif // HALO_SM90_PTX_PRIMITIVES_CUH
