#pragma once
#ifndef HALO_WAVE12_SM90A_WARPSPEC_CUH
#define HALO_WAVE12_SM90A_WARPSPEC_CUH

/*
 * Wave-12 Bare-Silicon NVIDIA Hopper (GH100 / sm_90a) Warp-Specialization,
 * Hardware mbarrier Ring Buffer, WGMMA Ping-Pong, & Persistent 132-SM Primitives.
 *
 * Dependencies: ONLY standard CUDA headers (<cuda_runtime.h>, <cuda_bf16.h>,
 *               <cuda_fp16.h>, <stdint.h>, <math.h>).
 * Guarantees:
 *   - 0 external libraries (no CUTLASS, no CuTe, no CUB, no Triton).
 *   - 0 atomics anywhere -> 100% bitwise-deterministic execution.
 *   - Hopper-only PTX guarded behind `#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)`.
 *   - Strict int64_t tensor offset helpers for 32K/128K sequence lengths.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace wave12_sm90 {

// ============================================================================
// Constants (Hopper GH100 / sm_90a Silicon Limits)
// ============================================================================
static constexpr int HOPPER_NUM_SMS = 132;
static constexpr uint32_t HOPPER_MAX_DYNAMIC_SMEM_BYTES = 232448u; // 227 KB safe cap (< 228 KB GH100 max)
static constexpr float PTX_LOG2E = 1.44269504088896340736f;
static constexpr float PTX_LN2 = 0.69314718055994530942f;
static constexpr float PTX_NEG_TWO_LOG2E = -2.88539008177792681472f;

// ============================================================================
// 1. Warp-Specialization Primitives (Warpgroup IDs, Named Barriers, setmaxnreg)
// ============================================================================

__device__ __forceinline__ int warpgroup_id() {
    return static_cast<int>(threadIdx.x >> 7);
}

__device__ __forceinline__ int warpgroup_tid() {
    return static_cast<int>(threadIdx.x & 127);
}

__device__ __forceinline__ int warpgroup_warp_id() {
    return static_cast<int>((threadIdx.x >> 5) & 3);
}

__device__ __forceinline__ int lane_id() {
    return static_cast<int>(threadIdx.x & 31);
}

template <int RegCount>
__device__ __forceinline__ void ptx_setmaxnreg_dec() {
    static_assert(RegCount >= 24 && RegCount <= 256 && (RegCount % 8 == 0),
                  "ptx_setmaxnreg_dec requires RegCount multiple of 8 in [24, 256]");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(RegCount));
#endif
}

template <int RegCount>
__device__ __forceinline__ void ptx_setmaxnreg_inc() {
    static_assert(RegCount >= 24 && RegCount <= 256 && (RegCount % 8 == 0),
                  "ptx_setmaxnreg_inc requires RegCount multiple of 8 in [24, 256]");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(RegCount));
#endif
}

__device__ __forceinline__ void ptx_named_barrier_sync(uint32_t bar_id, uint32_t thread_count) {
    asm volatile("bar.sync %0, %1;\n" :: "r"(bar_id), "r"(thread_count) : "memory");
}

// ============================================================================
// 2. Hopper SFU (MUFU) Math & 128-bit Vectorized Global Memory Ops
// ============================================================================

__device__ __forceinline__ float ptx_ex2_approx_ftz(float x) {
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_rcp_approx_ftz(float x) {
    float y;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_lg2_approx_ftz(float x) {
    float y;
    asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_rsqrt_approx_ftz(float x) {
    float y;
    asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

/*
 * Overflow-free fast tanh(x) via MUFU.EX2 + MUFU.RCP:
 *   tanh(x) = sign(x) * (1 - exp2(-2 * log2(e) * |x|)) / (1 + exp2(-2 * log2(e) * |x|))
 */
__device__ __forceinline__ float ptx_fast_tanh_f32(float x) {
    float ax = fabsf(x);
    float e = ptx_ex2_approx_ftz(PTX_NEG_TWO_LOG2E * ax);
    float t = (1.0f - e) * ptx_rcp_approx_ftz(1.0f + e);
    return (x < 0.0f) ? -t : t;
}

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

__device__ __forceinline__ void ptx_cp_async_cg_16b(uint32_t smem_addr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16;"
        :
        : "r"(smem_addr), "l"(gmem_ptr)
        : "memory"
    );
#else
    (void)smem_addr;
    (void)gmem_ptr;
#endif
}

__device__ __forceinline__ void ptx_cp_async_cg_16b_pred(
    uint32_t smem_addr,
    const void* gmem_ptr,
    int src_bytes
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
        :
        : "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
        : "memory"
    );
#else
    (void)smem_addr;
    (void)gmem_ptr;
    (void)src_bytes;
#endif
}

__device__ __forceinline__ void ptx_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void ptx_cp_async_wait_group() {
    static_assert(N >= 0, "cp.async wait_group N must be >= 0");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void ptx_cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_all;" ::: "memory");
#endif
}

// ============================================================================
// 4. Hardware mbarrier Primitives & Circular Ring Buffer (RingMbarrier<STAGES>)
// ============================================================================

__device__ __forceinline__ void ptx_mbarrier_init(uint32_t smem_addr, uint32_t arrive_count) {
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

__device__ __forceinline__ void ptx_mbarrier_init_fence() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
}

__device__ __forceinline__ void ptx_mbarrier_arrive(uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "mbarrier.arrive.shared::cta.b64 _, [%0];"
        :
        : "r"(smem_addr)
        : "memory"
    );
#else
    (void)smem_addr;
#endif
}

__device__ __forceinline__ void ptx_mbarrier_arrive_expect_tx(uint32_t smem_addr, uint32_t tx_bytes) {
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

__device__ __forceinline__ void ptx_cp_async_mbarrier_arrive_noinc(uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];"
        :
        : "r"(smem_addr)
        : "memory"
    );
#else
    (void)smem_addr;
#endif
}

__device__ __forceinline__ void ptx_mbarrier_try_wait_parity(uint32_t smem_addr, uint32_t phase_parity) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t suspend_ticks = 0x989680u;
    asm volatile(
        "{\n\t"
        ".reg .pred P1;\n\t"
        "W12_MBAR_WAIT_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n\t"
        "@P1 bra.uni W12_MBAR_DONE_%=;\n\t"
        "bra.uni W12_MBAR_WAIT_%=;\n\t"
        "W12_MBAR_DONE_%=:\n\t"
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

/*
 * Hardware mbarrier circular ring buffer for Producer-Consumer TMA / cp.async pipelining.
 * Placed in 8-byte-aligned shared memory. Each stage s in [0, STAGES-1] holds:
 *   - full_bar[s]  : signaled by Producer once stage s data has landed in SMEM; waited on by Consumer.
 *   - empty_bar[s] : signaled by Consumer once stage s SMEM is safe to overwrite; waited on by Producer.
 */
template <int STAGES>
struct alignas(16) RingMbarrier {
    static_assert(STAGES >= 1 && STAGES <= 8, "RingMbarrier STAGES must be in [1, 8]");
    uint64_t full_bar[STAGES];
    uint64_t empty_bar[STAGES];

    __device__ __forceinline__ void init(
        uint32_t producer_arrive_count,
        uint32_t consumer_arrive_count
    ) {
        if (threadIdx.x == 0) {
            #pragma unroll
            for (int s = 0; s < STAGES; ++s) {
                ptx_mbarrier_init(ptx_smem_ptr(&full_bar[s]), producer_arrive_count);
                ptx_mbarrier_init(ptx_smem_ptr(&empty_bar[s]), consumer_arrive_count);
            }
            ptx_mbarrier_init_fence();
        }
        __syncthreads();
    }

    __device__ __forceinline__ void producer_wait_empty(int stage, uint32_t phase_parity) {
        ptx_mbarrier_try_wait_parity(ptx_smem_ptr(&empty_bar[stage]), phase_parity);
    }

    // TMA path ONLY: expects tx_bytes from cp.async.bulk.tensor (do NOT mix with cp.async.cg).
    __device__ __forceinline__ void producer_expect_tx(int stage, uint32_t tx_bytes) {
        ptx_mbarrier_arrive_expect_tx(ptx_smem_ptr(&full_bar[stage]), tx_bytes);
    }

    // Plain thread arrival (use ONLY when no cp.async.mbarrier.arrive.noinc is issued).
    __device__ __forceinline__ void producer_arrive(int stage) {
        ptx_mbarrier_arrive(ptx_smem_ptr(&full_bar[stage]));
    }

    // Complete cp.async.cg arrival: .noinc ALREADY decrements pending count by 1 per thread
    // upon cp.async completion — NEVER pair with producer_arrive() or producer_expect_tx()!
    __device__ __forceinline__ void producer_cp_async_arrive(int stage) {
        ptx_cp_async_mbarrier_arrive_noinc(ptx_smem_ptr(&full_bar[stage]));
    }

    __device__ __forceinline__ void consumer_wait(int stage, uint32_t phase_parity) {
        ptx_mbarrier_try_wait_parity(ptx_smem_ptr(&full_bar[stage]), phase_parity);
    }

    __device__ __forceinline__ void consumer_release(int stage) {
        ptx_mbarrier_arrive(ptx_smem_ptr(&empty_bar[stage]));
    }
};

// ============================================================================
// 5. 128-Byte SMEM Swizzle Helper & SM90 WGMMA Descriptor + m64n64k16 Ops
// ============================================================================

/*
 * Bank-conflict-free 128-byte Hopper WGMMA SMEM swizzle index:
 *   - col_vec8: 16-byte (8x BF16) vector column index along the row.
 *   - XORs the low 3 bits of col_vec8 with (row & 7), bijectively permuting each
 *     8-chunk (128-byte) stripe so every 8-row core matrix has zero bank conflicts.
 */
__host__ __device__ __forceinline__ int swizzle_128b(int row, int col_vec8) {
    return col_vec8 ^ (row & 7);
}

__host__ __device__ __forceinline__ int swizzle_128b_elem(int row, int col_bf16) {
    return (swizzle_128b(row, col_bf16 >> 3) << 3) | (col_bf16 & 7);
}

/*
 * Exact 64-bit Hopper WGMMA Shared Memory Matrix Descriptor (PTX ISA 8.x Sec. 9.7.14.5):
 *   Bits  0..13 (14b): (smem_addr & 0x3FFFF) >> 4
 *   Bits 16..29 (14b): (lbo       & 0x3FFFF) >> 4
 *   Bits 32..45 (14b): (sbo       & 0x3FFFF) >> 4
 *   Bits 49..51  (3b): base_offset & 0x7
 *   Bits 62..63  (2b): swizzle_mode & 0x3  (0=none, 1=128B, 2=64B, 3=32B)
 */
__host__ __device__ __forceinline__ uint64_t make_wgmma_smem_desc(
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
    static_assert(N >= 0 && N <= 7, "wgmma_wait_group N must be in [0, 7]");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
#endif
}

__host__ __device__ __forceinline__ void wgmma_m64n64_d_coord(
    int wg_tid,
    int reg_idx,
    int& row,
    int& col
) {
    int warp_id = wg_tid >> 5;
    int lane = wg_tid & 31;
    int group_id = lane >> 2;
    int tid_in_group = lane & 3;
    int n_tile = reg_idx >> 2;
    int r = (reg_idx >> 1) & 1;
    int c = reg_idx & 1;
    row = warp_id * 16 + group_id + r * 8;
    col = n_tile * 8 + tid_in_group * 2 + c;
}

__host__ __device__ __forceinline__ void wgmma_m64k16_a_coord(
    int wg_tid,
    int reg_a_idx,
    int half_idx,
    int& row,
    int& col_k
) {
    int warp_id = wg_tid >> 5;
    int lane = wg_tid & 31;
    int group_id = lane >> 2;
    int tid_in_group = lane & 3;
    int k_half = (reg_a_idx >> 1) & 1;
    int r = reg_a_idx & 1;
    row = warp_id * 16 + group_id + r * 8;
    col_k = k_half * 8 + tid_in_group * 2 + half_idx;
}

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
// 6. Deterministic Warp / Quad Reductions & BF16 Pack/Unpack Helpers (0 Atomics)
// ============================================================================

__device__ __forceinline__ float quad_reduce_sum_f32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float quad_reduce_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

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

// ============================================================================
// 7. Persistent 132-SM Deterministic Tile Scheduler (0 Atomics, 0 Wave Quant.)
// ============================================================================

struct PersistentTileGrid {
    int64_t total_tiles;
    int num_sms;

    __host__ __device__ __forceinline__ PersistentTileGrid(
        int64_t total_tiles_,
        int num_sms_ = HOPPER_NUM_SMS
    ) : total_tiles(total_tiles_), num_sms(num_sms_ > 0 ? num_sms_ : HOPPER_NUM_SMS) {}

    __host__ __device__ __forceinline__ int grid_dim(int ctas_per_sm = 1) const {
        if (total_tiles <= 0) {
            return 0;
        }
        int64_t max_ctas = static_cast<int64_t>(num_sms) * static_cast<int64_t>(ctas_per_sm > 0 ? ctas_per_sm : 1);
        return static_cast<int>(total_tiles < max_ctas ? total_tiles : max_ctas);
    }

    __device__ __forceinline__ int64_t start_tile() const {
        return static_cast<int64_t>(blockIdx.x);
    }

    __device__ __forceinline__ int64_t stride() const {
        return static_cast<int64_t>(gridDim.x);
    }

    __device__ __forceinline__ static void decode_2d(
        int64_t linear_tile,
        int64_t tiles_per_row,
        int64_t& row_idx,
        int64_t& col_tile
    ) {
        row_idx = linear_tile / tiles_per_row;
        col_tile = linear_tile - row_idx * tiles_per_row;
    }
};

// Dynamic SMEM opt-in guard for Hopper 228 KB hardware limit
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

} // namespace wave12_sm90

#endif // HALO_WAVE12_SM90A_WARPSPEC_CUH
