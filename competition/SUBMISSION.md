# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): qwen3-4b-sft-1gpu
- Best-use tracks: none
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-hf

## What changed and why

We built a compact (`<= 1,800` net `halo/` LoC, 1 single `.so` extension), pure NVIDIA Hopper (`sm_90a`) raw CUDA C++ and inline PTX optimization suite (`-gencode=arch=compute_90a,code=sm_90a`, `0 B` register spills, `0` float atomics, `0` new dependencies):
1. **Zero-Sync Side-Stream Active-Token SM90A PTX FLCE (Single-GPU, TP Vocab-Parallel, and VLM):** Overlaps 0-atomic active-label compaction behind backbone layers (skipping ~50% ignored `-100` prompt tokens in all 3 `lm_head` GEMMs with zero main-stream D2H syncs while returning exact in-kernel `token_accuracy`). Extends cleanly to Tensor Parallelism (`Shard(0)` `lm_head`, eliminating `[B*S, V]` NVLink all-gather and FP32 logits plane via 16 KB bit-packed `(max, argmax)` + online-softmax collectives) and large-vocab multimodal wrappers (Qwen3.5 `V=248,320`).
2. **SonicMoE Saved-Tensor Surgery (`EPQwen3_5MoELayer` & Dense Qwen3 MLP):** Fuses 128-bit vectorized PTX packed SwiGLU + `down_proj` (`grouped_mm` / `mm`), dropping the `[N, M]` SwiGLU activation from autograd and recomputing `H` in registers inside the backward kernel (`need_h=False` for frozen-base LoRA).
3. **Dense & Zero-Copy LoRA Qwen3 Backbone Fusions + 1-Launch Persistent Streaming AdamWBF16 & GradNorm:** Packed `gate_proj`+`up_proj` and `q_proj`+`k_proj`+`v_proj` (with `state_dict` save/load hooks and view-unaliasing on export for `safetensors` compatibility), single-launch register-resident `HD=128` PTX QKV-split + QK-RMSNorm + RoPE emitting contiguous BSHD directly into FlashAttention-3 (dense and varlen), 0-atomic parallel L2 `dW`-reduced fused Add+RMSNorm paired with PyTorch native `F.rms_norm`, and 1-launch streaming (`ld.global.cs`/`st.global.cs`) Philox-4x32-10 SR `AdamWBF16` + persistent L2 `grad_norm` with deferred `grad_scale` clipping (`0.0%` Triton leak).

## Result

Official `scripts/benchmarks/reference/compare.py` results (hopper:1.3.0, seed 42, 3 repeats, all 7/7 checks PASS, `0` `memcheck`/`synccheck`/`racecheck` hazards, `0 B` spills / `0` LDL / `0` STL across 100 kernels, `0.0%` Triton leak):
- **1x H100 (`Qwen/Qwen3-4B-Instruct-2507`, `qwen3-4b-sft-1gpu`):**
  - seq 1k, batch 1: 6,410.0 -> 10,959.0 tok/s (1.710x, VRAM -0.71 GiB)
  - seq 2k, batch 1: 12,531.0 -> 15,752.0 tok/s (1.257x, VRAM -1.07 GiB)
  - seq 4k, batch 1: 16,197.1 -> 18,341.0 tok/s (1.132x, VRAM 41.1 -> 37.1 GiB)
  - seq 4k, batch 3: 18,569.2 -> 20,332.0 tok/s (1.095x, VRAM 78.4 -> 62.9 GiB)
  - seq 8k, batch 1: 1.071x (VRAM -9.73 GiB); seq 16k, batch 1: Base OOM -> Head unlocked at 14,368.5 tok/s (75.44 GiB)
- **8x H100 (`Qwen/Qwen3-8B`, `qwen3-8b-sft-tp2`, `base_commit=db5cca3f2f52`):**
  - seq 4k, batch 1: 5,462.4 -> 6,540.9 tok/s/GPU (1.197x, 52.3K tok/s node-wide, VRAM 22.6 -> 17.2 GiB/GPU = -43.2 GiB node-wide)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-1gpu --point 4096x1
```

Needs 1x NVIDIA H100 (80 GB) on the public `hopper:1.3.0` image; takes ~4 minutes per point.

## What it builds on

Nothing (100% original raw CUDA C++ + inline PTX kernels built on top of Halo's base commit `db5cca3f2f529557a50dc9c76d116469dfbbdb32`).

## Limits

Kernels target NVIDIA Hopper (`sm_90a`) and cleanly fall back to Halo's default paths on non-Hopper GPUs. Dense/LoRA single-GPU and TP2 Qwen3 fusions strictly respect `gradient_checkpointing` and FSDP2 sharding; checkpoint save/load hooks preserve stock HF keys.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
