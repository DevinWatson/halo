# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): qwen3-4b-sft-1gpu
- Best-use tracks: modal
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-hf

## What changed and why

This track is the home of the dense core, the part of a training step that every model in the team's other branches also runs: the optimizer step, the gradient norm, the cross-entropy over labelled tokens, QKV with RoPE, residual add with RMSNorm, and SwiGLU. They are Hopper CUDA kernels in `halo/kernels/sm90_ptx_norms_and_loss.py`, wired into single-GPU Qwen3 training by `halo/models/families/qwen3_sm90_ptx.py`. The second change is a Hopper backward kernel for Qwen3.5 gated-delta layers (`halo/kernels/sm90_ptx_gated_delta.py`), which the Qwen3-4B row does not run.

## Result

There is no result for this source yet. `artifacts/qwen3_4b_sft_1gpu_result.json` was measured before the corrections made in this branch and must be measured again.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-1gpu --point 4096x1
```

One H100. The run time is not measured.

## What it builds on

FlashAttention-3, flash-linear-attention, Liger-Kernel and the Philox generator of Random123. The links are in `builds_on`.

## Differences from the base

- The bf16 AdamW step runs in a CUDA kernel on Hopper. It divides with `div.full.f32`, which is not IEEE division, so results can differ from Halo's Triton kernel in the last bit before stochastic rounding.
- Tensors that are not contiguous, have a gradient other than bf16 or fp32, or have state in another dtype still use the Triton kernel.
- QKV and gate/up weights are merged into one parameter per layer, only when all of them are trainable and no optimizer exists yet. The optimizer steps 290 parameters instead of 398, its noise seeds follow the new names, and `state_dict()` keeps the old names.
- The single-GPU gradient clip computes the norm in fp32 with a CUDA kernel and hands the scale to the optimizer, so callbacks see unclipped gradients. It raises for a norm other than L2.
- On Hopper, the fused loss of every model that uses Halo's Liger path without label smoothing or z-loss runs in a CUDA kernel over labelled tokens only, in chunks sized from the GPU's memory.
- Qwen3 gets a Liger entry with the fused linear cross-entropy on by default.
- A Qwen3 layer returns the MLP output, and the residual passes to the next layer outside its return value.
- With gradient checkpointing on, Qwen3 projections keep their first-pass outputs instead of recomputing them while memory allows, with a 4 GiB reserve.
- The QKV and RoPE kernel raises for a cos/sin width other than 64 or 128.
- The gated-delta backward replaces the torch path for bf16, chunk size 64 and head size 128 on Hopper.

## Shared components

The dense core in this branch (optimizer step, gradient norm, active-token cross-entropy, QKV + RoPE, residual add + RMSNorm, SwiGLU) is submitted here and also runs in the team's other branches, where no uniqueness is claimed for it.

## Limits

The kernels build for sm_90a. On other GPUs Halo runs its own kernels and nothing changes. The corrections after the last measurement were checked by reading and linting, not on a GPU. The sweep, the AdamW test file and the gated-delta kernel on a Qwen3.5 model have not been run since.

## Platforms used

- Google Cloud: one H100, for the 12-point run of the row and the gated-delta checks.
- Modal: eight H100 GPUs, for the qwen3-8b-sft-tp2 row. Its tensor-parallel code is not in this branch.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
