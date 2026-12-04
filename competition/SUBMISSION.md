# Submission

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category: sft-step-time
- Reference row: gpt-oss-20b-sft-ep2
- Best-use tracks: none
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-gpt-oss (planned, not pushed)

## What changed and why

One CUDA extension for Hopper GPUs (`halo/kernels/gpt_oss_sm90_ptx.py`) replaces the MoE permute, GLU and unpermute steps, the active-token cross-entropy, the gradient norm and the AdamW step of gpt-oss-20b. The model patches pack the query, key and value projections into one and fuse RoPE, and the expert-parallel layer and the DeepEP wire padding call the new kernels. The aim is a shorter step on the 2-GPU expert-parallel SFT row.

## Result

Not measured yet. The result block in `submission.yaml` is empty, and no number is quoted here.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep2 --point 4096x1
```

It needs 2 GPUs on one node. The intended hardware is H200. The run time is not measured yet.

## What it builds on

FlashAttention-3, DeepEP, SonicMoE, Liger-Kernel and the Random123 Philox generator. Links are in `builds_on`.

## Differences from the base

- Hopper only: other GPUs keep the kernels off and use Python fallbacks.
- AdamW: tensors of at least 4096 elements, or with a size divisible by 8, take the CUDA step; smaller unaligned tensors take Halo's Triton step. The CUDA step uses the same Philox4x32-10 rounding stream, `sqrt.approx.ftz` and `div.full` as Halo's Triton step, and matches it bit for bit across all 399 scale shapes.
- Gradient norm: accumulated in FP64 by a kernel that can reuse the norm of the `lm_head` gradient, and the expert and FSDP norms share one all-reduce. Norms may differ in the last bits.
- Cross-entropy: ignored tokens are dropped first, logits are chunked, and the `lm_head` gradient sums over chunks in FP32. Only gpt-oss with a vocabulary divisible by 8 takes this path.
- Expert weights: on Hopper the layer keeps one interleaved `gate_up_proj` instead of the base's gate and up pair.
- Attention weights: `q_proj`, `k_proj` and `v_proj` become one `qkv_proj` before FSDP2, so parameter names and counts differ. Stochastic-rounding seeds are keyed by name.
- Router, GLU, unpermute, RoPE, RMSNorm and residual-plus-RMSNorm run as fused kernels, so bf16 rounding differs from the base.
- Float sums in some kernels use `atomicAdd`, so they are not run-to-run deterministic.
- DeepEP uses 10 SMs when `ep_size` is 2 inside one node.
- Code for an asynchronous expert-gradient path is in the diff but never runs under Halo's defaults.
- The extension compiles with nvcc at load, and its compile time is not measured.

## Shared components

The optimizer step, gradient norm, cross-entropy, QKV and RoPE, RMSNorm and SwiGLU kernels in this branch are the team's dense core, which is submitted in the opt-hf track. No uniqueness is claimed for them here.

## Platforms used

- Google Cloud, 1 x H100 80GB: development runs of a 6-layer gpt-oss test harness, not the reference row.
- Modal: per the team's notes, one pass of the 1k to 8k points at `ep_size` 2. No measurement was kept.
- Local Mac: code editing.
- Windows PC without a GPU: the review corrections, static checks and CPU tests.
- Local Jetson AGX Thor (`sm_110`): offline `sm_90a` nvcc compilation, `compute-sanitizer` runs, and Triton `AdamWBF16` parity checks.

## Limits

The kernels need compute capability 9.0. The reference row sets `reset_sinks: true`, so its attention does not use the live-sink path. Peak memory is not measured. The extension compiles cleanly for `sm_90a` and passes `compute-sanitizer` and Triton optimizer parity checks on a local GPU, while paired Hopper benchmark timings remain to be run.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
