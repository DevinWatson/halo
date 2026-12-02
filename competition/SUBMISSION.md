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

We replaced Triton Liger and per-tensor Triton AdamWBF16 paths for dense Qwen3 (full SFT and PEFT LoRA) on NVIDIA Hopper (H100 / sm_90a) with pure raw CUDA C++ and inline PTX (`-gencode=arch=compute_90a,code=sm_90a`, 0 B register spills, 0 float atomics, zero new dependencies):
1. Packed `gate_proj` + `up_proj` (full SFT `gate_up_weight` with state-dict save/load hooks, or zero-copy aliased frozen-base LoRA `W_gu` with `need_h=False`) + single-launch row-strided 128-bit PTX SwiGLU (`ptx_fused_packed_swiglu_mlp`) + zero-mask-memory 128-bit `Philox4x32-10` LoRA dropout.
2. Packed `q_proj` + `k_proj` + `v_proj` + single-launch register-resident `HD=128` PTX QKV-split + QK-RMSNorm + RoPE kernel emitting contiguous BSHD directly into FlashAttention-3 dense and varlen kernels (eliminating BSHD<->BHSD transposes and copies).
3. Single-launch deterministic Last-CTA `dW` reduction for all RMSNorm, fused Add+RMSNorm, and QK-Norm backwards (eliminating 145 kernel launches and 145 temporary allocations/step), paired with an L2-persisting (`cudaStreamAttributeAccessPolicyWindow`) 1024-thread base-2 chunked softcap cross-entropy kernel + side-stream 0-atomic active-label compaction overlapped behind all 36 backbone layers (skipping ~50% ignored prompt tokens in all 3 `lm_head` GEMMs with zero main-stream D2H syncs while computing real `token_accuracy` in Pass 1).
4. Replaced 398-launch per-tensor Triton `AdamWBF16` and the 16 GB `_foreach_mul_` gradient-clipping pass on H100 with single-launch persistent streaming PTX L2 gradient norm + deferred-scale Philox4x32-10 stochastic-rounding `AdamWBF16`.

## Result

Official `scripts/benchmarks/reference/compare.py` on 1x H100 (`hopper:1.3.0`, `Qwen/Qwen3-4B-Instruct-2507`, `qwen3-4b-sft-1gpu`, seed 42, 3 repeats, all 7/7 checks PASS):
- seq 4k, batch 1: 16,238.5 -> 17,673.9 tok/s (1.088x, VRAM 41.1 -> 36.6 GiB)
- seq 4k, batch 3: 18,561.4 -> 19,536.1 tok/s (1.053x, VRAM 78.4 -> 62.4 GiB)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure --row qwen3-4b-sft-1gpu --point 4096x1 --out /tmp/out.json
```

Needs 1x NVIDIA H100 (80 GB) on the public `hopper:1.3.0` image; takes ~4 minutes per point.

## What it builds on

Nothing (100% original raw CUDA C++ + inline PTX kernels built on top of Halo's base commit `37fee13fca39a47b7ee4d3b357ec468f66b514ff`).

## Limits

Kernels target NVIDIA Hopper (`sm_90a`) and cleanly fall back to Halo's default paths on non-Hopper GPUs. Dense and PEFT LoRA Qwen3 fusions currently target single-GPU non-sharded runs (strictly respecting `gradient_checkpointing`); checkpoint save/load hooks preserve stock HF keys.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
