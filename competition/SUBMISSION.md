# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): none (custom 12-point FineWeb SFT sweep on meta-models/Muse-Glimmer-30B)
- Best-use tracks: none
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-meta

## What changed and why

We registered and optimized Meta's public `meta-models/Muse-Glimmer-30B` (29.8B params, 52 decoder layers, 16:1 GQA with 3:1 sliding-RoPE / full-NoPE hybrid attention, gated attention output, 4 centered RMSNorms per layer, `output_multiplier` + softcap=20 over `V=202,048`) in Halo using pure Hopper `sm_90a` raw CUDA C++ kernels (`halo/kernels/muse_sm90_ptx.py`) and a dedicated family module (`halo/models/families/muse_glimmer.py`), plus `MuseGlimmerHeadTransform` in `halo/models/head_transform.py`.
Our zero-D2H-sync 128-bit vectorized online-softmax softcapped fused linear cross-entropy eliminates the multi-GiB `[B, S, 202048]` logits materialization (unlocking 8k/16k/32k context lengths on 1× H100 80GB while returning exact GPU `token_accuracy`).
We also fuse Muse's `post_norm + residual + next_pre_norm` seams with single-launch deterministic Last-CTA `dW` reduction, fuse weightless scaled QK-Norm + optional RoPE/NoPE directly into coalesced BSHD Hopper FA3 (dense and packed multi-doc varlen), fuse `attn_out * sigmoid(gate)` and `SwiGLU + down_proj` backward recompute (saving only `gate_up`), and zero-copy pack frozen LoRA projections (`QKV+Gate` and `Gate+Up`) while preserving `gradient_checkpointing: true` and `state_dict()` compatibility.

## Result

Pending paired H100 80GB Base (`37fee13fca39`) vs Head 12-point sweep (`1k..32k x {1, max}`, 3 repeats, seed 42, FineWeb-Edu `sample-10BT`).

## How to reproduce

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/benchmarks/muse_glimmer_sft_bench.py \
  --base-repo <clean-37fee13f-checkout> --head-repo . --points all --repeats 3
```

Requires 1× H100 80GB GPU on the public Halo Hopper image.

## What it builds on

Nothing beyond Halo (`37fee13fca39`), PyTorch/cuBLAS, and FlashAttention-3 bundled in the Halo image.

## Limits

Custom `sm_90a` CUDA kernels target NVIDIA Hopper GPUs; non-Hopper devices fall back cleanly to eager PyTorch. Multi-GPU FSDP2/TP/CP runs skip single-GPU frozen LoRA packing automatically when weights are `DTensor`-sharded.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
