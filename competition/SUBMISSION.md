# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-inkling

## What changed and why

This branch replaces the Inkling-2-Mini attention, short convolutions, gates, normalization, MoE routing and permutation, LoRA linears, loss and optimizer step with custom CUDA kernels for Hopper GPUs. These parts run as many small PyTorch operations in the base, so fusing them cuts launches and memory traffic. It also skips activation checkpointing for a forward when enough GPU memory is free.

## Result

The manifest's result block is empty. artifacts/inkling2_mini_sft_lora_1gpu_result.json holds a measurement of earlier code. The code changed after it, so it must be measured again.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

One H100. The first launch builds the CUDA extension, which takes a few minutes.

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

The optimizer step, cross-entropy, RMSNorm and SwiGLU kernels here are the team's dense core, which is submitted in the opt-hf track. No uniqueness is claimed for them in this track.

## Limits

The kernels need a Hopper GPU. On another GPU the code logs once that they are not in use and runs the upstream paths, so no speedup is expected. The extension compiles cleanly for `sm_90a` and its non-WGMMA kernels pass `compute-sanitizer` and Triton `AdamWBF16` parity checks on a local GPU, while paired Hopper timings remain to be run.

## Platforms used

Google Cloud Vertex AI spot machines with one H100 ran the earlier measurements. Offline `sm_90a` builds, `compute-sanitizer` checks and Triton optimizer parity checks ran on a local Jetson AGX Thor (`sm_110`). No partner platform was used.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
