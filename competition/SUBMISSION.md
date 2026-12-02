# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: `white-circle`
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-inkling

## What changed and why

We replaced Halo's Triton/FlexAttention/eager PyTorch bottlenecks for Inkling 2 and Inkling-2-Mini on Hopper (`sm_90a`) with a single consolidated zero-dependency raw CUDA C++ and inline PTX extension compiled via `torch.utils.cpp_extension.load_inline` (`+1,774` net `halo/` LoC vs `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, zero Triton, zero Liger, zero new packages, `0 B` spills / `0` LDL / `0` STL across `179` kernels, 100% deterministic, exact `gradient_checkpointing: true` preserved). Specifically, we added:

1. **2-CTA/SM Hopper WGMMA (`m64n64k16` + wide `m64n128k16`) + 2-stage `cp.async` relative-bias + dynamic-sink FlashAttention** with 0-way bank-conflict padded SMEM, register-resident `dK`/`dV`/`P`, longest-first causal CTA scheduling, in-kernel `dB` tail-zeroing, and compact `position_bias` saving (`halo/kernels/inkling2_sm90_ptx_flash.py`, `halo/models/attention/inkling2_relative_flex.py`).
2. **Raw PTX `ShortConvolution`** (`32t x 32t` warp-coalesced + frozen-weight `dX`-only fast path), `DynamicShortConvolution`, `L2Clip`/`ScaledL2Clip`/`LogScaledL2Clip`, `SigGateMul` gated output projection, `288t` exact `D=2304` register-resident `BlockAttentionResidual` & `MessageAttentionResidual`, single-pass `DualRMSNormConcat`, cached frozen FP32 weight casts, and memory-optimal fused `MessageGate` (`halo/models/families/inkling2.py`).
3. **Raw PTX MoE pipeline**: `SoftcappedSwiGLU`, warp-register `TopKRouter (E=128, top_k=8)`, counting `route_sort`, `uint4` gather-permute / gather-reduce / unpermute-bwd, and zero-waste frozen-expert `grouped_mm` (`halo/distributed/expert_parallel/families/inkling2.py`, `halo/kernels/moe_permute.py`, `halo/kernels/moe_route_sort.py`, `halo/kernels/grouped_mm.py`).
4. **`288t` `M`-CTA single-pass mixed-dtype PTX `RMSNorm` + split-vocab (`200,000 + 58`) 8-row-aligned Hopper WGMMA chunked softcap cross-entropy** with exact on-GPU `token_accuracy` (`halo/kernels/sm90_ptx_norms_and_loss.py`, `halo/model_loading/liger/`).
5. **Zero-extra-buffer fused frozen-base `addmm_` LoRA linear** (`halo/model_loading/parallel/peft_setup.py`) and **1-launch bit-exact PTX Philox4x32-10 `AdamWBF16-SR`** (`halo/optimizers/adamw_bf16.py`).
6. **Exact parameter & optimizer integrity (`240/240` update record):** `opt-inkling` performs zero `nn.Parameter` packing, merging, or renaming — all `240` trainable LoRA parameters (`q_proj`, `k_proj`, `v_proj`, `relative_position_bias`, `o_proj` `lora_A`/`lora_B`) retain exact base names, shapes, `state_dict` hooks, and per-step update counts (`240/240`, matching the first base repeat on every fitting point).

## Result

Measured on 1x NVIDIA H100 80GB (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) via unmodified `scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --points all --repeats 3` (`base_commit=db5cca3f2f529557a50dc9c76d116469dfbbdb32`, `HuggingFaceH4/ultrachat_200k` `train_sft`, `seed=42`, full unmodified artifact at `artifacts/inkling2_mini_sft_lora_1gpu_result.json`):

- **Overall geometric mean gain (5 of 8 points fitting both sides):** **`2.6835x` (`+168.35%`)**, `2007.8 -> 5388.0 tokens/s/GPU`, `verdict.pass: true`, `points_complete: true`, `kit_modified: false`, `7/7` checks PASS (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`) on every repeat, `240/240` optimizer update record exact match:
  - `seq 1k, batch 1`: `1,204.8 -> 2,588.4 tok/s/GPU` (**`2.148x`**), peak VRAM `53.6 -> 50.9 GiB` (`-2.7 GiB`)
  - `seq 1k, batch 6 (max-bs)`: `2,353.3 -> 7,529.0 tok/s/GPU` (**`3.199x`**), peak VRAM `75.5 -> 58.8 GiB` (`-16.7 GiB`)
  - `seq 2k, batch 1`: `2,040.8 -> 4,842.1 tok/s/GPU` (**`2.373x`**), peak VRAM `58.0 -> 52.6 GiB` (`-5.4 GiB`)
  - `seq 2k, batch 3 (max-bs)`: `2,416.1 -> 7,324.1 tok/s/GPU` (**`3.031x`**), peak VRAM `75.5 -> 58.8 GiB` (`-16.7 GiB`)
  - `seq 4k, batch 1 (max-bs)`: `2,333.9 -> 6,570.0 tok/s/GPU` (**`2.815x`**), peak VRAM `66.7 -> 55.6 GiB` (`-11.1 GiB`)
  - `seq 8k, batch 1`: base OOM -> head **`7,277.8 tok/s/GPU`** (`62.0 GiB`, unlocked)
  - `seq 16k, batch 1`: base OOM -> head **`7,312.3 tok/s/GPU`** (`74.8 GiB`, unlocked)
  - `seq 32k, batch 1`: base OOM / head OOM
- **Hardware & kernel verification:** `0 B` spills / `0` LDL / `0` STL across `179` compiled cubin kernels (`56` WGMMA, `156` `cp.async`, `ldg128=52.2%`), `0.0%` Triton/Liger leak, `4/4` `compute-sanitizer` clean (`memcheck`/`initcheck`/`synccheck`/`racecheck`), `1973.7 MHz` (`throttled=false`).

## Platforms used

- **White Circle (`white-circle`):** All kernel integration, numerical parity verification, and official 12-point (`--points all --repeats 3`) paired benchmarking ran inside White Circle's official Hopper container (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) on top of White Circle's Halo training framework (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`) using the unmodified `scripts/benchmarks/reference/compare.py` harness on 1x NVIDIA H100 80GB.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --points all --repeats 3
```

Single-point quick measurement (`~3 minutes` per repeat on 1x NVIDIA H100 80GB):

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

## What it builds on

Nothing beyond Halo (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`), PyTorch, and standard NVIDIA CUDA headers.

## Limits

The custom `sm_90a` WGMMA and inline PTX kernels target Hopper (`sm_90a`) GPUs; non-Hopper GPUs cleanly fall back to Halo's existing paths without attempting `sm_90a` compilation.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
