# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): other
- Reference row (optimization tracks): nemotron-3.5-lightning-smpo-ep8
- Best-use tracks: modal
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-nemotron

## What changed and why

One Hopper-only CUDA extension, `halo/kernels/nemotron_sm90_ptx_ssd.py`, holds kernels for the Mamba-2 scan and convolution, gated RMSNorm, MoE routing, the loss head and the AdamW step. Halo's Nemotron-H model, expert-parallel layer, loss, optimizer, gradient clipping and SMPO trainer call it. The aim is a faster training step on Hopper. The code has not been measured, so no speedup is claimed.

## Result

No result is reported. An earlier single-point measurement of older code on a previous base commit exists and is not reported. The code must be measured again against base db5cca3f with `compare.py run`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-smpo-ep8 --point 4096x4
```

It needs 8 Hopper GPUs on one node. The earlier measurement used H200. The run time is not measured.

## Differences from the base

- AdamW: bf16 parameters of 4096 elements or more, a multiple of 4, contiguous, step in the CUDA kernel; others use Halo's Triton kernel. Under unit expert gradient divisor, the CUDA kernel uses the same Philox4x32-10 noise, `sqrt.approx.ftz` and `div.full` as Halo's Triton step and matches it bit for bit across all 399 scale shapes.
- Expert gradients under one expert-parallel group stay undivided between sync and optimizer step; the step divides, and clipping rescales the norm to match.
- Gradient norm: contiguous shards use a CUDA double-precision sum, so last bits can differ from `torch._foreach_norm`.
- Loss head on Hopper with bf16 hidden states, an unsharded head, no label smoothing or z-loss: chunked CUDA cross entropy that skips ignored tokens, keeps logits in bf16 and reads the active-token count back to the host. The backward scales saved gradients out of place, which costs memory.
- SMPO on Nemotron-H: log probabilities come from active tokens only, and the mean-logit metrics use the mean hidden state and mean head row, equal in exact arithmetic but not bit for bit.
- Mamba-2: the bf16 tensor-core scan keeps inter-chunk states in bf16, where Halo's scan uses float32, and ignores `states_bf16`.
- Approximate instructions remain: exp2 in the scan decay, reciprocal square root in the gated norm, sigmoid and reciprocal in the router top-k.
- MoE routing weights stay float32 into the weighted unpermute instead of bf16.
- Checkpoint skip: a layer runs without checkpointing when memory left after the larger of 18 GiB and 22% of the card exceeds 12 times its input size. Each rank decides alone. Replay caches use a similar 18 GiB budget. Peak memory rises.
- Other models on Hopper load the extension too, for the optimizer, gradient norm, RMSNorm and loss.
- Size and alignment conditions send smaller or unaligned tensors to Halo's code: head size a multiple of 8, state size 128, chunk size 64 or 128, RMSNorm width up to 4096, 16-byte aligned pointers.
- The asynchronous DeepEP overlap is in the code and off (`ASYNC_COMBINE_OVERLAP = False`).

## Shared components

The optimizer step, gradient-norm, cross-entropy, QKV + RoPE, RMSNorm and SwiGLU kernels in this branch are the team's dense core submitted in the opt-hf track. No uniqueness is claimed for them here.

## What it builds on

Halo at the base commit, DeepEP, FlashAttention-3, the Mamba-2 scan from state-spaces/mamba and Liger-Kernel. Links are in `builds_on`.

## Platforms used

Modal ran earlier versions as 8-GPU `compare.py` jobs, H200 on the SMPO row and H100 on the SFT row; neither result is reported. The handoff also stores single-H100 runs in a Google Cloud Storage bucket. Development ran in Antigravity with Gemini 4. The review and initial corrections ran in Claude Code without a GPU, and offline `sm_90a` nvcc compilation, `compute-sanitizer` checks and Triton `AdamWBF16` parity checks ran on a local Jetson AGX Thor (`sm_110`).

## Limits

Hopper only. Other GPUs run Halo's code and log once that the Hopper kernels are not in use. The extension compiles cleanly for `sm_90a` and its non-WGMMA kernels pass `compute-sanitizer` and Triton optimizer parity checks on a local GPU, while 8-GPU Hopper timings remain to be run. The row is not final.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
