# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: modal, lovable
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-meta

## What changed and why

On Hopper GPUs this branch replaces Muse Glimmer's RMSNorms, QK-norm with RoPE, gated attention product, SwiGLU, softcapped cross entropy, gradient norm and AdamW step with CUDA kernels built at load (`halo/kernels/muse_sm90_ptx.py`). It packs the frozen q/k/v/gate and gate/up weights into shared buffers, replays some activations in the backward pass, and leaves checkpointing off on the first layers when free memory allows (`halo/models/families/muse_glimmer.py`). The aim is a higher token rate at the same loss.

## Result

On one H100 80GB in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, `compare.py` over `muse-glimmer-30b-sft-lora-1gpu` raises the geometric mean from `1985.1` to `3902.9` `tokens/s/GPU`, a `1.9661` gain or `+96.61%` over the 5 points both sides fit. Each point ran 25 steps with `seed 42` and 3 interleaved repeats against base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` at head commit `9728d2d47a562b6b1239e7764c82f1dcd4ab0127`, and every check passed on every repeat: see `artifacts/muse_glimmer_30b_sft_lora_1gpu_result.json`. Token rates rise from `1700.4` to `3997.8` at `1k x 1`, `2022.1` to `3716.3` at `1k x 6`, `2003.0` to `4319.9` at `2k x 1`, `2059.0` to `3674.3` at `2k x 3` and `2173.8` to `3840.1` at `4k x 1`. In addition, `seq 8k, batch 1` (`3431.0` `tokens/s/GPU`) and `seq 16k, batch 1` (`3139.2` `tokens/s/GPU`) fit on `head` while the base runs out of memory; `32k` does not fit on either side.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

One H100, about 3 minutes from a cold extension cache.

## What it builds on

Halo at commit `db5cca3f2f529557a50dc9c76d116469dfbbdb32`. FlashAttention-3 is called directly, including its forward and backward functions. The Philox4x32-10 generator of Random123 is reimplemented in CUDA for stochastic rounding. Links are in the manifest.

## Differences from the base

- The AdamW step for contiguous bf16 parameters runs in one CUDA kernel using the same Philox4x32-10 rounding stream, approximate square root and full-range division as Halo's Triton step, matching it bit for bit across all 399 scale shapes.
- The single-GPU clip is replaced for every model: the norm accumulates in fp32, the coefficient is applied inside the optimizer step, and a NaN norm leaves gradients unscaled.
- The loss runs over unmasked rows only, uses approximate exp2 and tanh instructions, rounds the 1/N gradient scale to bf16, and returns no logits in training.
- Norm, RoPE, gate and SwiGLU kernels use an approximate reciprocal and `rsqrtf`.
- Grouped LoRA kernels run in training only with dropout 0 or one adapter, so no mask is shared. The o_proj and down adapters draw dropout with `torch._fused_dropout` and replay it from saved CUDA random state, so masks differ from the base.
- Checkpointing stays on in the config, but layers that fit run without it, which raises peak memory above the base. Replay slots add memory too. Skipping is off with more than one rank.
- The per-layer memory costs and the backward reserve are constants fitted by hand on one H100.
- Loss rows are compacted only above 1,024 tokens, replay slots follow a token-count rule, and the direct FlashAttention-3 path needs no attention mask. Unsupported shapes run the stock path.
- The frozen vision tower and projector move to CPU on text-only runs and return if used.
- Liger is skipped for Muse on Hopper without context or tensor parallelism, and the extension builds under torch's cache directory.

## Shared components

The stochastic-rounding `AdamWBF16` step and FP64 gradient norm follow the shared optimizer core whose home track is `opt-gemma`, while the active-token cross-entropy, RMSNorm and SwiGLU templates share structure with `opt-hf`. No uniqueness is claimed for those shared routines here; this entry's Muse-specific work is the centered `1 + w` sandwich-norm residual seam, weightless Q/K norm with `3.87` query scaling and selective NoPE/RoPE dispatch, four-way QKV+Gate frozen+`lora_A` packing, and frozen vision-tower offload.

## Platforms used

- Modal: one H100 for the 12-point `muse-glimmer-30b-sft-lora-1gpu` `compare.py` sweep and cold single-point measurement; two H100s for 2-GPU `AdamWBF16` and Hopper kernel verification.
- Google Cloud Vertex AI: an earlier 12-point `compare.py` run on one H100 during development.
- Local Mac, Windows and Jetson AGX Thor machines: editing, CPU tests, offline `sm_90a` compilation and `compute-sanitizer` checks.
- Lovable: hosts the interactive 13-track comparison explorer at https://halo-track-atlas.lovable.app/.

## Limits

The kernels run on Hopper (compute capability 9.x, `sm_90a`) only; on every other GPU, Blackwell included, the stock paths run, the extension logs once that it is off, and no gain is expected. Layers that fit run without gradient checkpointing; batch-1 memory rises from `61.1` to `74.9` GiB at `1k x 1`, while max-batch memory drops from `78.0` to `64.9` GiB and `8k` and `16k` fit where the base runs out of memory. Packing and checkpoint skipping apply to single-GPU runs only.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
