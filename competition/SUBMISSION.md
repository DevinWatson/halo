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

On one H100 80GB in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, `compare.py` over `qwen3-4b-sft-1gpu` raises the geometric mean from `14377.7` to `17799.4` `tokens/s/GPU`, a `1.2380` gain or `+23.80%` over the 7 fitting points. Every run used `seed 42`, 3 interleaved repeats and 100 steps against base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, and every check passed on every repeat: see `artifacts/qwen3_4b_sft_1gpu_result.json`. Peak allocated memory drops from `78.4` to `62.9` GiB at max batch and from `59.8` to `50.0` GiB at `8k x 1`, while `16k` and `32k` do not fit on either side.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-1gpu --point 4096x1
```

One H100, about 3 minutes from a cold extension cache.

## What it builds on

The Philox generator of Random123, which the AdamW kernel re-implements for stochastic rounding. The link is in `builds_on`. Base Halo already uses FlashAttention, flash-linear-attention and Liger-Kernel, so they are not listed.

## Differences from the base

- The bf16 AdamW step runs in a CUDA kernel on Hopper. It uses the same Philox4x32-10 seed mix, lane order, and `sqrt.approx.ftz.f32` / `div.full.f32` instruction sequence as Halo's Triton step, so for a given parameter list it matches the Triton step bit for bit across all 399 FSDP2 scale shapes. When QKV or gate/up projections are packed into merged parameters, their seeds follow the merged names.
- Tensors that are not contiguous, have a gradient other than bf16 or fp32, or have state in another dtype still use the Triton kernel.
- QKV and gate/up weights are merged into one parameter per layer, only when all of them are trainable and no optimizer exists yet. The optimizer steps 290 parameters instead of 398, its noise seeds follow the new names, and `state_dict()` keeps the old names.
- The single-GPU gradient clip replaces Accelerate's clip on every single-GPU CUDA run with the bf16 optimizer, for any model and any GPU. It computes the norm in fp32 with a CUDA kernel on Hopper, hands the scale to the optimizer, so callbacks see unclipped gradients, and raises for a norm other than L2. Its norm dtype and NaN handling were not compared with the base clip.
- On Hopper, the fused loss of every model that uses Halo's Liger path without label smoothing or z-loss runs in a CUDA kernel over labelled tokens only, in chunks sized from the GPU's memory.
- Qwen3 gets a Liger entry, on every GPU and for LoRA runs too. It switches `Qwen3RMSNorm` to the native `rms_norm` kernel in llama casting mode, patches `Qwen3MLP` with the Liger GLU, leaves RoPE alone, and turns the fused linear cross-entropy on by default.
- A Qwen3 layer returns the MLP output, and the residual passes to the next layer outside its return value.
- With gradient checkpointing on, Qwen3 projections keep their first-pass outputs instead of recomputing them while memory allows, with a 4 GiB reserve.
- The QKV and RoPE kernel raises for a cos/sin width other than 64 or 128.
- The gated-delta backward replaces the torch path for bf16, chunk size 64 and head size 128 on Hopper.

## Shared components

The dense core in this branch (optimizer step, gradient norm, active-token cross-entropy, QKV + RoPE, residual add + RMSNorm, SwiGLU) is submitted here and also runs in the team's other branches, where no uniqueness is claimed for it.

## Limits

The kernels build for `sm_90a`, so the CUDA kernels run on Hopper only. On other GPUs the single-GPU clip with its deferred gradient scale and the Qwen3 Liger entry still apply, as listed under Differences. The 12-point `qwen3-4b-sft-1gpu` sweep, 2-GPU `tests/gpu/optimizers/test_adamw_bf16_fused.py` and `tests/gpu/kernels/test_gated_delta_torch_backward.py` all pass on Hopper, while a full Qwen3.5 reference row was not benchmarked separately.

## Platforms used

- Modal: one H100 for the 12-point `qwen3-4b-sft-1gpu` `compare.py` sweep and cold single-point measurement; two H100s for 2-GPU `AdamWBF16` and gated-delta Hopper kernel checks; eight H100s during earlier `qwen3-8b-sft-tp2` exploration whose tensor-parallel code is not in this branch.
- Google Cloud: one H100 during initial kernel development.
- Local Jetson AGX Thor: offline `sm_90a` compilation, `compute-sanitizer` checks and the AdamW oracle test.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
