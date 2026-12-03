# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category: sft-step-time
- Reference row: gemma4-26b-a4b-sft-ep2
- Best-use tracks: modal, white-circle
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-gemma

## What changed and why

This branch replaces the main Hopper SFT and DPO bottlenecks for Gemma-4 26B-A4B with two process-safe CUDA C++ and inline PTX extensions compiled for `sm_90a` with zero stack spills. Every original parameter module and parameter count stays identical to base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, so checkpoints, initial gradient norms, and optimizer updates match one-to-one.

First, `halo/kernels/gemma4_sm90_ptx_flash.py` and `halo/models/attention/sdpa_flex_sliding.py` add raw `sm_90a` WGMMA FlashAttention kernels for head dimension 512 global causal layers and head dimension 256 sliding-window layers. All three head-dimension 512 kernels run at 128 registers per thread for 4 warpgroups per SM, while the sliding-window kernels split MUFU work across warpgroups and keep `k_eq_v` layers from loading duplicate value slabs. This removes the quadratic attention buffer and avoids Triton FlexAttention compilation overhead.

Second, `halo/kernels/sm90_ptx_norms_and_loss.py`, `halo/kernels/head_logprobs.py`, `halo/model_loading/liger/fused_modules.py`, and `halo/trainers/preference/dpo.py` fuse the 262,144-vocabulary softcapped language-model head for both SFT and frozen-head LoRA DPO. A side stream compacts active non-ignored tokens asynchronously while chunked cuBLAS and a base-2 PTX softcap cross-entropy kernel compute the loss and gradient without materializing full logit tensors or recomputing the projection during backward.

Third, `halo/kernels/sm90_ptx_norms_and_loss.py`, `halo/optimizers/adamw_bf16.py`, `halo/optimizers/adamw_fused_sm90.py`, `halo/trainers/parallelism/grad_clipping.py`, and `halo/distributed/expert_parallel/` fuse the decoder, router, MoE, and optimizer paths. QKV RMSNorm, RoPE, and transpose run in one 128-bit launch, the router runs softmax, top-k, renormalization, and scaling in one warp, and the post-MLP dual normalization and residual scaling run in registers. Both `AdamWBF16` and `adamw_torch_fused` use persistent 128-bit streaming PTX kernels with work-stealing tiles across all SMs, and expert-parallel backward overlaps deferred weight-gradient `grouped_mm` calls with DeepEP combine communication.

Fourth, `halo/models/gradient_checkpointing.py` and `halo/model_loading/liger/fused_modules.py` add memory-budgeted selective checkpoint skipping and shared-input linear backward fusion. When token count is at most 4,096 and live device memory sits below 72 percent of total HBM, layers skip recomputation or replay cached outputs using an O(1) byte lease that queries `torch.cuda.memory_allocated()` at most once per step. Shared-input projections fuse their input-gradient accumulation through cuBLAS `addmm` with `beta=1.0`, removing separate BF16 addition launches.

## Result

All measurements below come from single-GPU H100 runs on `public.ecr.aws/whitecircle/halo:hopper-1.3.0` rebased on `db5cca3f2f529557a50dc9c76d116469dfbbdb32` at commit `384b695a`, plus an earlier 2x H200 multi-GPU check on `gemma4-26b-a4b-sft-ep2`. Official multi-GPU `compare.py` results for the final sealed commit are not yet populated in `competition/submission.yaml`.

On 1x H100 against base `db5cca3f2f52`, the 4096x1 SFT replay benchmark reached 71,671 tokens per second for a 2.9325x speedup, the 4096x1 no-checkpointing benchmark reached 2.716x, and the 1024x1 SFT benchmark reached 2.5399x. The 2048x2 DPO trainer benchmark reached 2.1897x with 6.96 GiB lower peak VRAM. The persistent FP32 `SM90FusedAdamW` kernel measured 2.795 TB/s on H100, and the head-dimension 512 backward kernel dropped to 5.659 ms at sequence length 4,096. On the earlier 2x H200 run, 1024x1 measured 1.215x at 3,503.1 tokens per second per GPU and 4096x1 saved 19.2 to 19.9 GiB per GPU.

Across verification checks, all 50 CPU pytest cases and 904 import-layering subtests passed, all 4 tests in `tests/gpu/optimizers/test_adamw_bf16_fused.py` passed with bit-exact equality, `compute-sanitizer` reported zero errors, and SASS inspection reported 0 bytes of stack spill.

## Platforms used

- modal: Used for 2x H200 SFT and 8x H100 DPO multi-GPU benchmarking, Nsight Systems profiling, and end-to-end equivalence checks on the `hopper-1.3.0` image.
- white-circle: Built on the White Circle Halo training framework, the `public.ecr.aws/whitecircle/halo:hopper-1.3.0` container image, the `scripts/benchmarks/reference/compare.py` harness, and the Gemma-4 26B-A4B reference recipes.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 4096x1
```

## What it builds on

nothing

## Limits

The custom WGMMA attention and inline PTX kernels activate only on `sm_90` Hopper GPUs; other architectures fall back to Halo's standard paths without changing numerics. Selective checkpoint skipping activates only when `B * S <= 4096` and HBM utilization is below 72 percent, so sequences of 8,192 tokens or longer revert automatically to full recomputation. The PTX `AdamWBF16` path gates on `numel >= 4096` and multiples of 4 so small or odd-length parameters route to Triton for exact bit parity; early attempts that dispatched odd-length test tensors to PTX failed the `(3, 1031)` unit test by 1 ULP and were removed. Earlier attempts to keep 255-register head-dimension 512 kernels hit a 2-warpgroup occupancy cliff and ran slower than the 4-warpgroup 128-register design.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
