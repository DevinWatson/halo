# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-inkling

## What changed and why

This branch replaces the Inkling-2-Mini attention, short convolutions, gates, normalization, MoE routing and permutation, LoRA linears, loss and optimizer step with custom CUDA kernels for Hopper GPUs. These parts run as many small PyTorch operations in the base, so fusing them cuts launches and memory traffic. It also skips activation checkpointing for a forward when enough GPU memory is free.

## Result

On one H100 80GB in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, `compare.py` over `inkling2-mini-sft-lora-1gpu` raises the geometric mean from `1950.6` to `6904.6` `tokens/s/GPU`, a `3.5398` gain or `+253.98%` over the 5 points both sides fit. Each point ran 25 steps with `seed 42` and 3 interleaved repeats against base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, and every check passed on every repeat: see `artifacts/inkling2_mini_sft_lora_1gpu_result.json`. Token rates rise from `1098.9` to `3908.1` at `1k x 1`, `2356.6` to `8607.3` at `1k x 6`, `1934.1` to `6818.9` at `2k x 1`, `2416.2` to `8373.0` at `2k x 3` and `2333.4` to `8170.8` at `4k x 1`. In addition, `seq 8k, batch 1` at `70.1` GiB and `seq 16k, batch 1` at `72.9` GiB fit on `head` while the base runs out of memory; `32k` does not fit on either side.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

One H100, about 3 minutes from a cold extension cache.

## What it builds on

The attention kernels follow the online-softmax tiling of FlashAttention, written again for this model's relative bias and sinks. The optimizer kernel uses the Philox4x32-10 generator from Random123. Both links are in the manifest.

## Differences from the base

- The kernels do not match PyTorch bit for bit: the accumulation order differs and some use approximate exp, tanh and reciprocal square root instructions.
- The AdamW step takes contiguous bf16 tensors on Hopper, uses the same Philox4x32-10 rounding stream, approximate square root and full-range division as Halo's Triton step, and matches it bit for bit across all 399 scale shapes; a batch with a non-contiguous tensor runs the base kernel.
- Two kernels, the L2 clip and the gated output projection, are fitted at the first training step by calling the upstream module on random inputs. They are used only if they agree within a 2 percent tolerance.
- Activation checkpointing is skipped for a forward when free memory covers about 10.7 MiB per token plus 6 GiB. This raises peak memory. The row's gradient_checkpointing: true is unchanged.
- First-pass attention, norm and MoE outputs are kept and reused in the recompute, within a budget set from free memory.
- The attention needs bf16 and head size 128, the router needs 128 experts, and the MoE kernels need a hidden size divisible by 8. Other shapes take the upstream path.
- The loss kernel takes its chunk size from whether the card has 75 GiB and the batch has at most 4,096 tokens.
- On Hopper, Inkling 2 families wrap their heads to run the chunked softcap cross-entropy in training and use the Hopper RMSNorm by default; elsewhere they run the stock head and RMSNorm fallback.
- The extension builds under torch's build root, at model load.

## Shared components

This branch is the home track for `CheckpointSkipBudget` memory-budgeted single-GPU activation checkpoint skipping (`halo/models/gradient_checkpointing.py`). The stochastic-rounding `AdamWBF16` step follows the shared optimizer core whose home track is `opt-gemma`, and the active-token cross-entropy and RMSNorm templates share structure with `opt-hf`. No uniqueness is claimed for those shared routines here; this entry's Inkling work covers the `wgmma` relative-bias query-sink Flash kernel, static and dynamic causal short convolutions, block attention residuals, dual-softcap (`4.0` / `25.0`) SwiGLU, L2-clip and sigmoid-gate fusions, and looped-layer replay slots.

## Limits

The non-WGMMA CUDA kernels build for compute capability 9.0 and newer (`sm_90a` on Hopper, native `sm_XY` on Blackwell), while the `wgmma` relative-bias Flash kernel runs on Hopper `9.0` and leaves Blackwell on compiled `inkling2_relative_flex`. Below 9.0 the code logs once and runs the upstream paths. Skipping checkpointing raises batch-1 memory on short sequences from `53.6` to `60.1` GiB at `1k x 1`, while lowering max-batch memory from `75.5` to `71.7` GiB and fitting `8k` and `16k` where the base runs out of memory.

## Platforms used

- Modal: one H100 for the 12-point `inkling2-mini-sft-lora-1gpu` `compare.py` sweep and cold single-point measurement; two H100s for 2-GPU `AdamWBF16` and Hopper WGMMA Flash kernel verification.
- Google Cloud Vertex AI: one spot H100 for earlier development measurements.
- Local Jetson AGX Thor: offline `sm_90a` and `sm_100` builds, live SM90+ non-WGMMA kernel runs, `compute-sanitizer` checks and Triton optimizer parity checks.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
