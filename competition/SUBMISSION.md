# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): `muse-glimmer-30b-sft-lora-1gpu` (base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- Best-use tracks: white-circle
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-meta

## What changed and why

We optimized Meta's public `meta-models/Muse-Glimmer-30B` (29.8B params, 52 decoder layers, 16:1 GQA with 3:1 sliding-RoPE / full-NoPE hybrid attention, gated attention output, 4 centered RMSNorms per layer, `output_multiplier` + softcap=20 over `V=202,048`) in Halo using pure Hopper `sm_90a` raw CUDA C++ + Inline PTX kernels (`halo/kernels/muse_sm90_ptx.py`) and a dedicated family module (`halo/models/families/muse_glimmer.py`), using upstream `MuseHeadTransform` (`halo/models/head_transform.py`).

1. **Active-row-compacted softcapped FLCE:** Roofline-tiled 128-bit online-softmax softcapped fused linear cross-entropy over `V=202,048` eliminates multi-GiB `[B, S, 202048]` logits materialization (cutting peak VRAM by up to `-13.71 GiB` and unlocking `8192x1` and `16384x1` Base OOMs on 1× H100 80GB) while compacting `ignore_index=-100` completion-only rows and returning exact GPU `token_accuracy`.
2. **SMEM-cached centered RMSNorm & fused `post_norm + residual + next_pre_norm`:** Caches `D=6656` rows in 16 KB SMEM (`1`-read pass) with single-launch deterministic Last-CTA `dW` reduction across all 4 norms per layer.
3. **Register-cached QK-Norm + RoPE/NoPE + contiguous V + direct Hopper FA3:** Fuses weightless scaled QK-Norm, RoPE/NoPE, and strided V copy into one BSHD kernel feeding direct Hopper FA3 (both dense and packed multi-doc varlen).
4. **Zero-copy packed frozen-base + packed `lora_A` projections (with exact `lora_dropout` support):** Packs frozen `QKV+Gate` (`[8704, 6656]`, supporting both LoRA-wrapped and plain frozen `self_attn.gate_proj`) and `Gate+Up` (`[39936, 6656]`) base weights and `lora_A` matrices at 1× VRAM, plus fused `GateMul+OProj` and `GateUp+SwiGLU+Down` backward recompute (with `4096`-row chunking above 16k tokens).
5. **Tiered HBM-gated `RecomputeScope.slot()` activation replay:** Reuses Halo's existing `RecomputeScope.slot()` (zero edits to `halo/models/gradient_checkpointing.py` or `args.gradient_checkpointing`) across all 3 heavy GEMM seams (`qkvg`, `o_proj`, `mlp`) with zero-mask Philox RNG replay (bit-exact `torch.equal` forward and gradients across both `use_reentrant=False` and `use_reentrant=True` with `lora_dropout=0.05`) and a zero-IOCTL HBM headroom guard (`n_rows <= 8192` + `7.5 GiB + 12*x_bytes + future_ckpt` reserve) that keeps `8192x1` and `16384x1` 100% OOM-unlocked while eliminating Pass-2 recompute GEMMs wherever HBM headroom exists.
6. **1-launch streaming `LDG128` `grad_norm` & bit-exact Philox4x32-10 `AdamWBF16-SR`:** Replaces 728 per-parameter Triton optimizer launches and multi-launch norm reductions with single-launch Hopper PTX kernels (`torch.equal` bit-exact to stock `AdamWBF16`).
7. **Zero-copy parameter-packing accounting (`728/728` exact):** Packed base weights (`_muse_packed_qkvg`, `_muse_packed_gu`) and packed `lora_A` weights (`_muse_packed_a_qkvg`, `_muse_packed_a_gu`) alias each original module's `weight.data` tensor as disjoint slices of one contiguous buffer, with a `state_dict()` hook cloning views on save so `safetensors` serialization stays intact. All **728/728** trainable LoRA `nn.Parameter` handles (`52 layers × 7 targets × 2`) remain distinct parameters and are updated identically to base (`728/728, as the first base repeat` across every measured point in `result.json`).

## Result

Official 12-point `compare.py run muse-glimmer-30b-sft-lora-1gpu --points all --repeats 3` (`1× NVIDIA H100 80GB HBM3`, `hopper:1.3.0`, Base `db5cca3f2f52` vs Head `08406d15`, `points_complete: true`, `kit_modified: false`, `verdict.pass: true`, `failed: []`, full `gradient_checkpointing: true`; unmodified artifact at [muse_glimmer_30b_sft_lora_1gpu_result.json](artifacts/muse_glimmer_30b_sft_lora_1gpu_result.json)):

- **Geometric Mean (all 5 points both sides fit):** `2,054.9 -> 3,587.1 tok/s/GPU` (**`1.7457×` / `+74.57%`**, `5/5` outside noise)
- **`seq 1k, batch 1`:** `1,603.8 -> 2,942.0 tok/s/GPU` (**`1.8344×`**), VRAM `61.1 -> 64.9 GiB`
- **`seq 1k, batch 6` (base max):** `2,275.6 -> 3,667.4 tok/s/GPU` (**`1.6116×`**), VRAM `78.0 -> 73.9 GiB` (**`-4.03 GiB`**)
- **`seq 2k, batch 1`:** `2,000.9 -> 4,140.1 tok/s/GPU` (**`2.0691×`**), VRAM `64.4 -> 71.8 GiB`
- **`seq 2k, batch 3` (base max):** `2,253.0 -> 3,610.4 tok/s/GPU` (**`1.6025×`**), VRAM `78.0 -> 73.9 GiB` (**`-4.03 GiB`**)
- **`seq 4k, batch 1` (base max):** `2,226.9 -> 3,682.6 tok/s/GPU` (**`1.6537×`**), VRAM `71.2 -> 73.1 GiB`
- **`seq 8k, batch 1`:** **Base OOM -> Head UNLOCKED at `3,479.7 tok/s/GPU`** (`74.9 GiB` peak)
- **`seq 16k, batch 1`:** **Base OOM -> Head UNLOCKED at `3,294.3 tok/s/GPU`** (`75.2 GiB` peak)
- **NVIDIA Diagnostic Sidecar:** `0 B` spills / `0` LDL / `0` STL across `58` kernels (single `.so`, `max_regs=123`), `sanitizer_clean=true` (`memcheck=0, initcheck=0, synccheck=0, racecheck=0`), `0.0%` Triton/Liger leak, `nvml_guard=0x0` (`throttled=false`), `80.9%` avg GPU util (`539.2W`).

## Platforms used

- **White Circle (`white-circle`):** Built directly on the White Circle Halo distributed training framework (`whitecircle/halo`, base `db5cca3f2f52`), using Halo's official `scripts/benchmarks/reference/compare.py` paired benchmark harness (`muse-glimmer-30b-sft-lora-1gpu` row, 12-point `--points all --repeats 3` interleaved lock-in on `HuggingFaceH4/ultrachat_200k`), the official `public.ecr.aws/whitecircle/halo:hopper-1.3.0` container image, `MuseHeadTransform`, `AdamWBF16` stochastic-rounding optimizer integration, and `patch_layer_forward` / `gradient_checkpointing` APIs.
- **GCP Vertex AI (`1× H100 80GB HBM3`):** Used for all paired `compare.py` runs, `cuobjdump` SASS spill audits, and `compute-sanitizer` verification.

## Datasets and Attribution

- **Benchmark dataset:** `HuggingFaceH4/ultrachat_200k` (`train_sft`, fixed reference row `muse-glimmer-30b-sft-lora-1gpu`).
- **Model & Framework:** `meta-models/Muse-Glimmer-30B` on `whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --points all --repeats 3
```

Quick single-point verification:

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Requires 1× H100 80GB GPU on the public Halo Hopper image (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`).

## What it builds on

Nothing beyond Halo (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`), PyTorch/cuBLAS, and FlashAttention-3 bundled in the Halo image.

## Limits

Custom `sm_90a` CUDA kernels target NVIDIA Hopper GPUs; non-Hopper devices fall back cleanly to eager PyTorch. Multi-GPU FSDP2/TP/CP runs skip single-GPU frozen LoRA packing automatically when weights are `DTensor`-sharded while retaining Hopper PTX norms, QK-Norm+RoPE, FA3, and softcap FLCE.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
