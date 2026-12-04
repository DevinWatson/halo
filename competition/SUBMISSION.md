# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep2
- Best-use tracks: modal
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-gemma

## What changed and why

The branch holds CUDA kernels for Hopper (sm_90a) that run Gemma 4's head-dimension-512 global attention and its head-dimension-256 sliding-window attention, so with a plain causal mask these layers no longer go through SDPA, the matmul fallback or FlexAttention. Fused kernels also cover its RMSNorm and QKV-plus-RoPE step, router, expert permutation, softcap loss over the non-ignored tokens, and AdamW step. The attention call site is `halo/models/attention/sdpa_flex_sliding.py`, the kernels are in `halo/kernels/`, and the rest is wired in through `halo/model_loading/liger/fused_modules.py`, the expert-parallel layer and the optimizer.

## Result

Not measured yet: the result block in the manifest is empty. The code was last changed on a machine with no GPU, so it must be measured again with a paired `compare.py run` on 2 H200 GPUs before any number is quoted.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 4096x1
```

The row needs 2 GPUs. The planned hardware is H200; the manifest minutes are empty.

## What it builds on

Halo at the base commit, PyTorch, DeepEP, FlashAttention and SonicMoE, as in `builds_on`.

## Shared components

The optimizer step, gradient-norm, cross-entropy, QKV + RoPE, RMSNorm and SwiGLU kernels in this branch are the team's dense core, submitted in the opt-hf track. No uniqueness is claimed for them here.

## Differences from the base

- Hopper only: on other GPUs the kernels are off and patched Gemma 4 code falls back to Halo's or PyTorch's own paths.
- Attention: the new kernels sum in a different order from SDPA and FlexAttention, so outputs differ in the last bits. They run only for bf16 inputs, no dropout, and a mask that is `None` or plain causal; any other mask takes the base path.
- The loss and the GLU activations use hardware approximations (`tanh.approx`, `ex2.approx`, `rcp.approx`), and the loss runs only over non-ignored tokens, padded to a multiple of 64 rows.
- AdamW: bf16 tensors with at least 4096 elements and a multiple of 4 run in the CUDA kernel; smaller or odd tensors use Halo's Triton kernel, one tensor per launch. The CUDA kernel uses the same Philox4x32-10 rounding stream, approximate square root and full-range division as Halo's Triton step, and matches it bit for bit across all 399 scale shapes.
- Gradient norm: sums squares in float64 in the kernel's own order, not `torch._foreach_norm`'s.
- Expert parallelism: the expert permutation, gate-up and down kernels apply to any bf16 fused-GLU expert layer on Hopper whose width is a multiple of 8. DeepEP uses 10 SMs at EP 2. The asynchronous overlap code is off by default.
- The plain-causal mask check is cached per mask version. Extensions build at model load under torch's extension directory.
- No checkpoint skipping, no replay cache and no memory-for-speed trade.

## Limits

Offline `sm_90a` compilation uses zero register spills outside the deliberate 16 B stack frame in the head-dimension-512 attention kernels, and the non-tensor-core kernels pass `compute-sanitizer` and Halo's Triton optimizer checks on a local GPU, while paired Hopper timings remain to be run. The kernels read 8 bf16 values at a time, so shapes whose hidden size, expert width or vocabulary is not a multiple of 8 stay on PyTorch paths.

## Platforms used

- Modal: an earlier version of this code, 2 H200 GPUs, the reference row at two batch points and an nsys profile.
- Google Cloud: a storage bucket holds the results of earlier single-GPU H100 runs.
- A Mac: editing with Gemini 4 in Antigravity; no GPU there.
- Claude Code: review and corrections, on a machine with no GPU.
- Local Jetson AGX Thor (`sm_110`): offline `sm_90a` nvcc builds, `compute-sanitizer` runs on the non-WGMMA kernels, and Triton `AdamWBF16` parity checks.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
