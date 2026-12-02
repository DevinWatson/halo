# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-inkling

## What changed and why

We replaced Halo's Triton/FlexAttention/eager PyTorch bottlenecks for Inkling 2 and Inkling-2-Mini on Hopper (`sm_90a`) with zero-dependency raw CUDA C++ and inline PTX kernels compiled via `torch.utils.cpp_extension.load_inline` (zero Triton, zero Liger, zero new packages, 0 B spills, 100% deterministic, exact `gradient_checkpointing: true` preserved). Specifically, we added: (1) WGMMA (`m64n64k16`) + 2-stage `cp.async` relative-bias + dynamic-sink FlashAttention with WGMMA-overlapped coalesced `Bias`/`dBias` access and compact `position_bias` saving (`halo/kernels/inkling2_sm90_ptx_flash.py`, `halo/models/attention/inkling2_relative_flex.py`); (2) raw PTX `ShortConvolution`, `DynamicShortConvolution`, `BlockAttentionResidual`, `MessageAttentionResidual`, and memory-optimal fused `MessageGate` (`halo/models/families/inkling2.py`); (3) raw PTX `SoftcappedSwiGLU`, warp-register `TopKRouter (E=128, top_k=8)`, counting `route_sort`, `uint4` gather-permute / gather-reduce / unpermute-bwd, and zero-waste frozen-expert `grouped_mm` (`halo/distributed/expert_parallel/families/inkling2.py`, `halo/kernels/moe_permute.py`, `halo/kernels/moe_route_sort.py`, `halo/kernels/grouped_mm.py`); (4) zero-D2H-sync PTX `RMSNorm` + chunked softcap cross-entropy with exact on-GPU `token_accuracy` (`halo/kernels/sm90_ptx_norms_and_loss.py`, `halo/model_loading/liger/`); and (5) zero-extra-buffer fused frozen-base `addmm_` LoRA linear (`halo/model_loading/parallel/peft_setup.py`).

## Result

Measured on 1x NVIDIA H100 80GB (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) via unmodified `scripts/benchmarks/reference/compare.py` (`inkling2-mini-sft-lora-1gpu`, `seed=42`, `repeats=3`; full 12-point update in progress):

- `seq 4096, batch 1`: baseline `2334.4 tok/s` (`66.74 GiB`) -> head `3056.0 tok/s` (`57.31 GiB`, `1.309x`, 7/7 checks PASS, deterministic `step1_loss`)
- `seq 8192, batch 1`: baseline OOM -> head `3259.5 tok/s` (`65.35 GiB`, unlocked)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure --row inkling2-mini-sft-lora-1gpu --point 4096x1
```

Requires 1x NVIDIA H100 80GB GPU (~3 minutes per repeat).

## What it builds on

Nothing beyond Halo (`37fee13fca39a47b7ee4d3b357ec468f66b514ff`), PyTorch, and standard NVIDIA CUDA headers.

## Limits

The custom `sm_90a` WGMMA and inline PTX kernels target Hopper (`sm_90a`) GPUs; non-Hopper GPUs cleanly fall back to Halo's existing paths without attempting `sm_90a` compilation.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
