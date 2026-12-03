# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category: sft-step-time
- Reference row: `muse-glimmer-30b-sft-lora-1gpu` at base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Best-use tracks: white-circle
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-meta

## What changed and why

Meta's public `meta-models/Muse-Glimmer-30B` has 29.8B parameters across 52 decoder layers. Each block uses 16:1 grouped-query attention with a 3:1 sliding-RoPE and full-NoPE hybrid schedule, gated attention output, four centered RMSNorm layers, and a softcapped language model head over 202,048 vocabulary entries. The optimizations live in `halo/kernels/muse_sm90_ptx.py` and `halo/models/families/muse_glimmer.py`. They build on Halo's `MuseHeadTransform` and `RecomputeScope.slot()` primitives with custom Hopper `sm_90a` CUDA C++ and inline PTX kernels.

### Active-row-compacted softcapped fused linear cross-entropy

Materializing the `[B, S, 202048]` logits tensor dominates HBM usage at longer sequence lengths. A roofline-tiled 128-bit online-softmax fused linear cross-entropy kernel applies `output_multiplier = 0.19611613513818404` and `softcap = 20.0` directly in registers while computing exact GPU token accuracy. For sequences with `n_raw > 1024` tokens, the path compacts active rows where `labels != -100` to skip masked prompt tokens; for `n_raw <= 1024`, it avoids the host-synchronizing compaction query and runs directly over all rows. This frees up to 13.7 GiB of peak HBM and unlocks both `8192x1` and `16384x1` on a single 80 GiB H100 where the baseline runs out of memory.

### Fused norms, QK-Norm, RoPE, and direct Hopper FA3

Each decoder block has four centered RMSNorm operations and a weightless scaled QK-Norm with optional RoPE. The centered RMSNorm and fused `post_norm + residual + next_pre_norm` kernels cache the 6656-wide row in 16 KiB of shared memory for a single-read pass and use a single-launch deterministic last-CTA weight-gradient reduction. A dedicated 8-thread `uint4` kernel for `D = 128` fuses weightless scaled QK-Norm, RoPE or NoPE, and contiguous V packing in BSHD layout, feeding directly into Hopper FlashAttention-3 for both dense and packed variable-length batches.

### Zero-copy packed projections and tiered HBM-gated activation replay

Frozen `QKV+Gate` weights (`[8704, 6656]`) and `Gate+Up` weights (`[39936, 6656]`), along with their `lora_A` matrices, are packed into contiguous buffers at 1x weight memory. Each original module's `weight.data` aliases its disjoint slice of the packed buffer, and a `state_dict()` hook clones views on save so `safetensors` export remains valid. All 728 trainable LoRA parameters (`52 layers * 7 targets * 2`) remain distinct `nn.Parameter` objects and step identically to the baseline across every measured point (`728/728, as the first base repeat`).

Inside checkpointed layers, `GateMul+OProj` and `GateUp+SwiGLU+Down` fuse activation recomputation and dropout mask scaling in `muse_add_masked_scale_inplace_cuda`, `muse_packed_swiglu_bwd_kernel`, and `muse_gate_mul_bwd_kernel`. This removes PyTorch `CUDAFunctor_add` and `torch._masked_scale` launches. Above `n_rows > 16384`, the MLP backward switches to 4096-row chunking to bound temporary buffers. A memory-budgeted selective gradient-checkpointing pass upgrades individual `MuseGlimmerTextDecoderLayer` blocks from checkpointed replay to direct autograd only when the remaining layers still fit full replay inside the 4.5 GiB reserve (52/52 layers uncheckpointed at `1024x1`, about 20/52 at `2048x1`, and 0/52 at `>=4096x1`). For checkpointed layers at `n_rows <= 6144`, `RecomputeScope.slot()` caches forward tensors across `qkvg`, `o_proj`, `mlp`, and Hopper FA3 `(out, lse)` outputs, with Philox RNG replay keeping `lora_dropout` bit-exact across recomputation. On text-only SFT runs where the vision tower and multimodal projector are 100% frozen, those modules offload lazily to CPU to free about 3.5 GiB of HBM and restore automatically if a multimodal forward is called.

### Single-launch optimizer and gradient norm

A single-launch 128-bit streaming gradient-norm kernel and a bit-exact Philox4x32-10 Hopper PTX `AdamWBF16` stochastic-rounding kernel replace 728 per-parameter Triton optimizer launches per step. They use a 4-slot CUDA-event-synchronized host-to-device staging ring and an in-kernel `found_inf` guard.

### What did not work

A custom FP32 CUDA-core `dot16_u4` kernel for the small rank-16 `lora_B` projection lost to cuBLAS Tensor Core `addmm_` by 74.5 tokens/s at `4096x1`. Tensor Core throughput beat the reduced launch overhead. A flat 9.0 GiB replay reserve also evicted `o_proj` and `mlp` replay slots too early at `2048x1` and `4096x1`. That dropped the geometric mean to 1.7433x before we switched to the linear `5.5 GiB + 46 * x_bytes` reserve and `n_rows <= 6144` cap.

## Result

Official 12-point `compare.py run muse-glimmer-30b-sft-lora-1gpu --points all --repeats 3` on a single NVIDIA H100 80GB HBM3 GPU using `hopper:1.3.0`, comparing base `db5cca3f2f52` against head `7af25b8b` with `points_complete: true`, `kit_modified: false`, `verdict.pass: true`, `failed: []`, and `gradient_checkpointing: true`. The unmodified artifact is at [muse_glimmer_30b_sft_lora_1gpu_result.json](artifacts/muse_glimmer_30b_sft_lora_1gpu_result.json).

| Point | Baseline (tokens/s/GPU) | Head (tokens/s/GPU) | Speedup | Peak HBM base / head (GiB) |
| --- | ---: | ---: | ---: | ---: |
| Geometric mean (5 shared points) | 2,030.7 | 4,121.3 | 2.0295x | - |
| sequence 1k, batch 1 | 1,520.3 | 4,281.4 | 2.8162x | 61.1 / 66.3 |
| sequence 1k, batch 6 | 2,271.2 | 3,903.1 | 1.7185x | 78.0 / 75.9 |
| sequence 2k, batch 1 | 1,995.7 | 4,591.6 | 2.3007x | 64.4 / 72.7 |
| sequence 2k, batch 3 | 2,257.2 | 3,856.7 | 1.7087x | 78.0 / 75.9 |
| sequence 4k, batch 1 | 2,222.7 | 4,022.2 | 1.8096x | 71.2 / 74.8 |
| sequence 8k, batch 1 | OOM | 3,399.1 | Unlocked | - / 62.9 |
| sequence 16k, batch 1 | OOM | 3,351.3 | Unlocked | - / 71.5 |

All five shared points are outside noise. Static and runtime diagnostics recorded 0 bytes of register spills, 0 local loads, and 0 local stores across all 66 compiled kernels with a maximum of 106 registers and 33.2% 128-bit global loads. `compute-sanitizer` passed cleanly across `memcheck`, `initcheck`, `synccheck`, and `racecheck`, with 0% Triton or Liger usage.

## Platforms used

White Circle (`white-circle`): built directly on the `whitecircle/halo` distributed training framework at base `db5cca3f2f52`, using `scripts/benchmarks/reference/compare.py`, the `public.ecr.aws/whitecircle/halo:hopper-1.3.0` image, `MuseHeadTransform`, `AdamWBF16`, and Halo's `patch_layer_forward` and `RecomputeScope` hooks.

GCP Vertex AI: single NVIDIA H100 80GB HBM3 GPU used for all paired `compare.py` runs, `cuobjdump` SASS audits, and `compute-sanitizer` verification.

## Datasets and Attribution

Benchmark dataset: `HuggingFaceH4/ultrachat_200k` (`train_sft`, fixed reference row `muse-glimmer-30b-sft-lora-1gpu`).

Model and framework: `meta-models/Muse-Glimmer-30B` on `whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu \
  --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --points all --repeats 3
```

Single-point check:

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Requires one H100 80GB GPU with `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## What it builds on

Halo (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`), PyTorch and cuBLAS, and FlashAttention-3 bundled in the Halo image.

## Limits

Custom `sm_90a` CUDA kernels activate on NVIDIA Hopper GPUs; other architectures fall back to eager PyTorch. Multi-GPU FSDP2, tensor-parallel, and context-parallel runs skip single-GPU frozen LoRA packing automatically when weights are `DTensor`-sharded while keeping Hopper norms, QK-Norm with RoPE, FA3, and softcapped FLCE active.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
