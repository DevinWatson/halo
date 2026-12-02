# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `nemotron-3.5-lightning-sft-ep8`
- Best-use tracks: `none`
- Team lead: `@DevinWatson`
- Branch of the public fork that holds the final code: `work-opt-nemotron`

## What changed and why

Replaced Halo's eager FP32 Mamba-2 chunk scan (`torch.einsum`), unfused `causal_conv1d`, unfused grouped `NemotronHRMSNormGated`, unfused `ReLU²` MLP/MoE activation, Triton MoE routing/permute/unpermute kernels, and Triton cross-entropy with a zero-dependency Hopper (`sm_90a`) raw CUDA C++ + inline PTX engine (`halo/kernels/nemotron_sm90_ptx_ssd.py`) compiled via PyTorch `load_inline`. Key optimizations include `wgmma.mma_async` (`m64n64k16`) BF16 Mamba-2 SSD forward/backward with exact zero-cancellation `ddA_cs` and exact zero-decay/zero-state block skipping, 2-stage `cp.async` pipelines, shift-register `causal_conv1d + SiLU`, persistent 132-SM `NemotronHRMSNormGated`, zero-copy `sm90_fused_mamba2_core`, BF16-to-FP32 PTX MoE router linear and fused sigmoid+bias+top-k+renorm, atomic-free PTX MoE route counting sort + gather-permute + fused weighted-unpermute-add-residual, zero-sync chunked PTX softcap cross-entropy returning exact `token_accuracy`, and zero-waste LoRA `grouped_mm` backward. All kernels compile with `0 B` spills (`0` LDL / `0` STL), `0` atomics (`100%` bitwise `torch.equal` determinism), no `--use_fast_math`, and exact gradient-checkpointing parity.

## Result

Paired H100 (`hopper:1.3.0`) base (`37fee13fca39a47b7ee4d3b357ec468f66b514ff`) vs head seam benchmark (updating to full 8x H100 `compare.py` once Modal 8x H100 run completes):
- `4096x1` packed (52-layer exact-shape Lightning projection): `7,319.7 -> 18,602.4 tok/s` (`2.541x`, Mamba `4.05x`, MoE `1.20x`, LM Head `6.71x`, 550-tensor `AdamWBF16` `55.45 -> 6.75 ms` = `8.22x` with `0.0` bitwise `torch.equal` parity, VRAM `6.03 -> 4.83 GiB`, `parity_pass=true`, `head_token_accuracy_diff=0.0`, `deterministic=true`, `12/12` official Mamba mixer tests PASS, `triton_liger_leak_pct=0.0%`, `compute-sanitizer` CLEAN, `0 B` spills / `0` LDL / `0` STL / `120` WGMMA / `224` `cp.async`, single `.so`, `+1,793` net `halo/` LoC).
- `8192x1` packed (52-layer exact-shape Lightning projection): `7,697.6 -> 17,858.5 tok/s` (`2.320x`, Mamba `3.97x`, MoE `1.15x`, LM Head `3.82x`, VRAM `7.75 -> 5.58 GiB`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 4096x1
```

Requires 8x NVIDIA H100 80GB GPUs on one node (`hopper:1.3.0` image).

## What it builds on

nothing

## Limits

Targets NVIDIA Hopper (`sm_90a`) BF16/FP32 training; non-Hopper GPUs (`sm_80`, `sm_100`, `sm_120`) cleanly fall back to stock Halo paths without invoking `nvcc -arch=sm_90a`. Full 8x H100 `compare.py` sweep is pending multi-GPU quota availability.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
