# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category: sft-step-time
- Reference row: inkling2-mini-sft-lora-1gpu
- Best-use tracks: `white-circle`
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-inkling

## What changed and why

Inkling-2-Mini fine-tuning reaches 7,170.0 tokens per second per GPU on a single H100 80GB, a 3.6376x geometric mean speedup over the 1,971.1 tokens per second per GPU baseline at commit `db5cca3f2f529557a50dc9c76d116469dfbbdb32`. The run also unlocks 8,192 and 16,384 token sequences that run out of memory on the base commit.

The base commit spent most of each step in FlexAttention compilation overhead, Triton and eager PyTorch elementwise launches, redundant activation recomputation, and per-projection LoRA dispatch. We consolidated the hot path into a single Hopper `sm_90a` CUDA C++ and inline PTX extension in `halo/kernels/inkling2_sm90_ptx_flash.py`, compiled once via `torch.utils.cpp_extension.load_inline` with zero external kernel dependencies.

- Attention and convolutions: replaced FlexAttention relative-bias and sink attention with a Hopper WGMMA (`m64n64k16` and `m64n128k16`) two-stage `cp.async` kernel using bank-conflict-free shared memory, longest-first causal CTA scheduling, and compact position bias saving in `halo/models/attention/inkling2_relative_flex.py`. Added raw PTX kernels for `ShortConvolution`, `DynamicShortConvolution`, `L2Clip`, and sigmoid-gated output projection in `halo/models/families/inkling2.py`.
- Residuals and message gates: implemented register-resident 288-thread `BlockAttentionResidual` and `MessageAttentionResidual` kernels tuned for `D=2304`, plus `_Ink2FusedMessageGateFn` to fuse dual RMSNorm concatenation, down projection, packed forget and message projections, and gated combination with in-place gradient accumulation.
- Mixture-of-experts pipeline: implemented raw PTX `SoftcappedSwiGLU`, warp-register `TopKRouter` for 128 experts and top-8 routing, 32-token CTA counting `route_sort`, 128-bit gather-permute and gather-reduce kernels, and frozen-expert `grouped_mm` in `halo/distributed/expert_parallel/families/inkling2.py`, `halo/kernels/moe_permute.py`, `halo/kernels/moe_route_sort.py`, and `halo/kernels/grouped_mm.py`.
- Normalization, loss, LoRA, and optimizer: added a single-pass mixed-dtype PTX `RMSNorm`, a split-vocab Hopper WGMMA chunked softcap cross-entropy kernel with FP32 weight gradient accumulation in `halo/kernels/sm90_ptx_norms_and_loss.py`, auto-discovered shared-input packed LoRA (`_PackedFrozenBaseLoRAGroupFn`) with a single-launch 128-bit PTX split kernel and cached adapter weights in `halo/model_loading/parallel/peft_setup.py`, and a single-launch 128-bit Philox4x32-10 `AdamWBF16` kernel in `halo/optimizers/adamw_bf16.py`.
- Selective checkpointing and tiered replay: on single-GPU H100 runs with at most 2,048 tokens per microbatch, `halo/models/gradient_checkpointing.py` skips activation checkpointing because all 48 looped layers fit with over 9 GiB of headroom, removing pass-2 Python and CUDA launch overhead on small-batch points. For 4,096 tokens and above, checkpointing stays enabled and `RecomputeScope.slot()` replays cached pass-1 outputs under a three-tier memory budget (`_ReplayLease`), keeping peak memory at or below 74.3 GiB.
- Negative result on wider checkpoint skipping: an earlier wave (`w23`) raised the checkpoint-skip threshold to 8,192 tokens, which pushed peak memory to 78.93 GiB on 4,096-token and 6,144-token points and triggered allocator fragmentation stalls that dropped throughput by 19.8 percentage points. Restricting skipping strictly to 2,048 tokens and below eliminated the regression while raising 1,024-token batch-1 speedup from 2.476x to 3.732x and 2,048-token batch-1 speedup from 2.657x to 3.546x.
- Parameter integrity: all 240 trainable LoRA parameters keep their original names, shapes, and optimizer update counts across every repeat.

## Result

Measured on 1x NVIDIA H100 80GB inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with unmodified `scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --points all --repeats 3` on `HuggingFaceH4/ultrachat_200k` (`train_sft`, seed 42). The full artifact is committed at `artifacts/inkling2_mini_sft_lora_1gpu_result.json`.

| Point | Base tok/s/GPU | Head tok/s/GPU | Speedup | Base GiB | Head GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1k, batch 1 | 1,116.3 | 4,166.4 | 3.732x | 53.6 | 60.1 |
| 1k, batch 6 | 2,361.8 | 8,821.4 | 3.735x | 75.5 | 72.6 |
| 2k, batch 1 | 2,013.7 | 7,141.2 | 3.546x | 58.0 | 70.4 |
| 2k, batch 3 | 2,410.6 | 8,574.2 | 3.557x | 75.5 | 72.6 |
| 4k, batch 1 | 2,324.7 | 8,420.5 | 3.622x | 66.7 | 74.3 |
| 8k, batch 1 | OOM | 8,222.5 | unlocked | - | 71.0 |
| 16k, batch 1 | OOM | 7,673.9 | unlocked | - | 72.9 |
| 32k, batch 1 | OOM | OOM | - | - | - |

All 7 reference checks (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) passed on every repeat, all 5 fitting points were outside measurement noise, and the optimizer update record matched the first base repeat at 240 of 240 parameters. Kernel compilation produced zero bytes of register spills, zero local loads, zero local stores, and zero errors across `compute-sanitizer` memcheck, initcheck, synccheck, and racecheck.

## Platforms used

White Circle (`white-circle`): kernel development, numerical parity checks, and the 12-point paired benchmark ran inside White Circle's Hopper container (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) on Halo commit `db5cca3f2f529557a50dc9c76d116469dfbbdb32` using unmodified `scripts/benchmarks/reference/compare.py` on a single NVIDIA H100 80GB.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --points all --repeats 3
```

For a single-point measurement taking about 3 minutes per repeat on one H100 80GB:

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

## What it builds on

Halo (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`), PyTorch, and standard NVIDIA CUDA headers.

## Limits

The custom WGMMA and inline PTX kernels require Hopper (`sm_90a`) GPUs. Non-Hopper devices fall back to Halo's existing PyTorch paths without compiling the `sm_90a` extension.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
