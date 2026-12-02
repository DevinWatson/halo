# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep2
- Best-use tracks: none
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-gemma

## What changed and why

Replaces Gemma-4 26B-A4B's Hopper SFT bottlenecks with zero-spill (`0 B` stack, `0` STL/LDL), atomic-free, bitwise-deterministic pure `sm_90a` CUDA C++ + inline PTX kernels compiled via `load_inline` (`-gencode=arch=compute_90a,code=sm_90a`):
1. WGMMA FlashAttention (`halo/kernels/gemma4_sm90_ptx_flash.py`) wired into `halo/models/attention/sdpa_flex_sliding.py` for HD=512 global causal and HD=256 sliding-window causal layers (avoiding `[B, H, S, S]` matmul materialization and Triton FlexAttention compile overhead).
2. Chunked cuBLAS + L2-pinned base-2 PTX softcap cross-entropy (`halo/kernels/sm90_ptx_norms_and_loss.py`) wired onto `Gemma4ForConditionalGeneration` / `Gemma4ForCausalLM` in `halo/model_loading/liger/fused_modules.py` (eliminating `[B, S, 262144]` logits + tanh materialization).
3. Vectorized 128-bit PTX single-tensor Gemma-4 RoPE (`sub-warp16/32`), persistent Gemma-mode RMSNorm, dense GeGLU MLP, and atomic-free Hopper `match.any.sync.b32` MoE counting sort + gather-permute/unpermute + packed GeGLU (`halo/kernels/sm90_ptx_moe_ops.py`).

## Result

Pending official multi-GPU `compare.py` measurement on H100 (`gemma4-26b-a4b-sft-ep2` / `gemma4-26b-a4b-sft-ep8`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure --row gemma4-26b-a4b-sft-ep2 --point 4096x1
```

## What it builds on

nothing

## Limits

Hopper `sm_90a` raw WGMMA attention kernels activate strictly on `sm_90` (H100/H200); other GPU architectures fall back cleanly to Halo's standard paths.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
