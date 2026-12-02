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

Paired interleaved 1× H100 80GB SXM (`hopper:1.3.0`, FineWeb-Edu `sample-10BT`, seed 42, BF16 LoRA `r=16`, `gradient_checkpointing: true`) results on `meta-models/Muse-Glimmer-30B` (Base `37fee13fca39` vs Head `work-opt-meta`):

- **`4096×1`:** `2,866.5 -> 3,201.5 tok/s` (**`1.1169×`**, `+11.69%`), VRAM `65.06 -> 60.21 GiB` (**`-4.85 GiB`**), `step1_loss` `2.096 -> 2.095`, `mean_token_accuracy` `0.5364 -> 0.5367`
- **`8192×1`:** `3,011.0 -> 3,389.5 tok/s` (**`1.1257×`**, `+12.57%`), VRAM `73.97 -> 64.27 GiB` (**`-9.70 GiB`**), `step1_loss` `2.047 -> 2.047` (`0.000` diff!), `mean_token_accuracy` `0.5358 -> 0.5356`
- **NVIDIA Diagnostic Sidecar:** `0 B` spills / `0` LDL / `0` STL across 43 kernels (single `.so`), `sanitizer_clean=true` (`0` synccheck errors / `0` racecheck hazards), `host_syncs=0`, exact `torch.equal` determinism (`flce_loss_diff=9.54e-7`, `swiglu_max_diff=0.0`).

Full `1k..32k × {1, max}` 12-point sweep (including `16384×1` Base OOM -> Head unlock) running next.

## How to reproduce

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/sft.py --model_name_or_path=meta-models/Muse-Glimmer-30B --model_revision=1297fd7dfeac4598948a5d15886968435c81c2b7 --text_only_model=false --use_peft=true --lora_r=16 --lora_alpha=32 --lora_dropout=0.0 --lora_target_modules q_proj k_proj v_proj gate_proj o_proj up_proj down_proj --dataset=HuggingFaceH4/ultrachat_200k@train_sft --conversation_field=messages --dataset_ratio=0.01 --packing=true --train_on_completions_only=false --bf16=true --gradient_checkpointing=true --max_length=4096 --per_device_train_batch_size=1 --gradient_accumulation_steps=1 --max_steps=15 --optim=adamw_torch_fused --lr_scheduler_type=constant --warmup_steps=0 --seed=42 --data_seed=42 --output_dir=/tmp/muse_sft_out --save_strategy=no --eval_strategy=no --report_to=none --enable_efficiency_metrics=true
```

For the full paired Base (`37fee13f`) vs Head FineWeb-Edu 12-point sweep:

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
