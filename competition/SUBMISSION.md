# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-meta (not pushed yet)

## What changed and why

On Hopper GPUs this branch replaces Muse Glimmer's RMSNorms, QK-norm with RoPE, gated attention product, SwiGLU, softcapped cross entropy, gradient norm and AdamW step with CUDA kernels built at load (`halo/kernels/muse_sm90_ptx.py`). It packs the frozen q/k/v/gate and gate/up weights into shared buffers, replays some activations in the backward pass, and leaves checkpointing off on the first layers when free memory allows (`halo/models/families/muse_glimmer.py`). The aim is a higher token rate at the same loss.

## Result

No result is reported. The branch was measured once, on earlier code. The corrections made since changed the code, so the reference row must be measured again, and the manifest result block is empty until then. The file under `artifacts/` belongs to that earlier code.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

One H100 is needed. The running time is not measured, and the first launch compiles the kernels.

## What it builds on

FlashAttention-3 is called directly, including its forward and backward functions. The Philox4x32-10 generator of Random123 is reimplemented in CUDA for stochastic rounding. Links are in the manifest.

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

The optimizer step, gradient norm, cross-entropy, QK-norm with RoPE, RMSNorm and SwiGLU kernels in this branch are the team's dense core submitted in the opt-hf track. No uniqueness is claimed for them here.

## Platforms used

- Google Cloud Vertex AI: the earlier 12-point `compare.py` run on one H100, per the development record. Nothing ran there for the corrections.
- A Mac: development with Antigravity (Gemini 4).
- A Windows machine with no GPU: review and corrections with Claude Code, CPU tests only.
- Local Jetson AGX Thor (`sm_110`): offline `sm_90a` nvcc compilation, `compute-sanitizer` checks, and Triton `AdamWBF16` parity checks.

## Limits

The kernels run on Hopper (SM 9.x) only, so on other GPUs the stock paths run and no gain is expected. The extension compiles cleanly for `sm_90a` and passes `compute-sanitizer` and Triton optimizer parity checks on a local GPU, while the memory budget, checkpoint skip and paired step time still need a Hopper run.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
