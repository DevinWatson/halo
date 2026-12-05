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

One SM90+ CUDA extension, `halo/kernels/nemotron_sm90_ptx_ssd.py`, holds Hopper `wgmma` kernels for the Mamba-2 SSD scan alongside SM90+ kernels for causal convolution, gated RMSNorm, `relu2`, MoE routing and permutation, the active-token SMPO loss head and the AdamW step. Halo's Nemotron-H model, expert-parallel layer, loss, optimizer, gradient clipping and SMPO trainer call it, and layers that fit in free memory skip activation checkpointing. The aim is a faster SMPO step at matching training signals.

## Result

On eight H200 GPUs in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, `compare.py` on `nemotron-3.5-lightning-smpo-ep8` raises throughput at `seq 4k, batch 4` from `1465.8` to `3071.5` `tokens/s/GPU`, a `2.0954` gain or `+109.54%`. Each side ran 100 steps with `seed 42`, one discarded warm-up launch and 3 interleaved repeats against base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`. Every check passed on every repeat: `finite_loss`, `batch_digests`, `order`, `data` and `signals`, with step-1 gradient norm `29.1` on base and `29.2` on head and all `378` optimizer parameter tensors updated (`artifacts/nemotron_3.5_lightning_smpo_ep8_result.json`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-smpo-ep8 --point 4096x4
```

Eight H200 GPUs on one node, about 8 minutes from a cold extension cache (`420.3` s measured).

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
- Extension warm-up runs only when a CUDA model holding `NemotronHMamba2Mixer` loads, leaving non-Nemotron models and CPU runs untouched.
- Size and alignment conditions send smaller or unaligned tensors to Halo's code: head size a multiple of 8, state size 128, chunk size 64 or 128, RMSNorm width up to 4096, 16-byte aligned pointers.
- The asynchronous DeepEP overlap is in the code and off (`ASYNC_COMBINE_OVERLAP = False`).

## Shared components

The stochastic-rounding `AdamWBF16` step and FP64 gradient norm follow the shared optimizer core whose home track is `opt-gemma`. The memory-budgeted checkpoint-skip idea follows `opt-inkling`, and the active-token cross-entropy template shares structure with `opt-hf`. No uniqueness is claimed for those shared routines here. This entry's Nemotron work covers the `wgmma` Mamba-2 SSD chunk scan with `seq_idx`, causal `conv1d`, gated RMSNorm, `relu2` expert kernels, top-k sigmoid routing with bias, undivided EP gradient scaling, and active-token SMPO scoring.

## What it builds on

Halo at the base commit, DeepEP, FlashAttention-3, the Mamba-2 scan from state-spaces/mamba and Liger-Kernel. Links are in `builds_on`.

## Platforms used

Modal ran the 8-H200 `nemotron-3.5-lightning-smpo-ep8` `compare.py` benchmark and cold single-point measurement, plus 2-H100 verification of the Mamba-2 SSD scan and 2-GPU `AdamWBF16` parity. An earlier Google Cloud Storage bucket held single-H100 development logs. Development ran in Antigravity with Gemini 4, and review ran in Claude Code. Offline `sm_90a` and `sm_100` compilation, live SM90+ kernel runs and `compute-sanitizer` checks ran on a local Jetson AGX Thor (`sm_110`).

## Limits

The non-WGMMA kernels build for compute capability 9.0 and newer, using `sm_90a` on Hopper and native `sm_XY` on Blackwell. The `wgmma` Mamba-2 SSD scan runs on Hopper `9.0` and leaves Blackwell on Halo's per-group chunk scan. GPUs below 9.0 run Halo's code and log once that the extension is off. Skipping activation checkpointing and keeping replay caches raises peak allocated memory at `seq 4k, batch 4` from `75.6` GiB on base to `119.9` GiB on head on H200 141GB cards.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
