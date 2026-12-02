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

Replaced Halo's eager FP32 Mamba-2 chunk scan (`torch.einsum`), unfused `causal_conv1d`, unfused grouped `NemotronHRMSNormGated`, unfused `ReLU²` MLP/MoE activation, Triton MoE routing/permute/unpermute kernels, Triton cross-entropy, per-tensor Triton `AdamWBF16` (~550 launches/step), and multi-launch `torch._foreach_norm` gradient clipping with a zero-dependency Hopper (`sm_90a`) raw CUDA C++ + inline PTX engine (`halo/kernels/nemotron_sm90_ptx_ssd.py`) compiled via PyTorch `load_inline`. Key optimizations include `wgmma.mma_async` (`m64n64k16`) BF16 Mamba-2 SSD forward/backward with exact zero-cancellation `ddA_cs` and exact zero-decay/zero-state block skipping, 2-stage `cp.async` pipelines, shift-register `causal_conv1d + SiLU`, 2-warp `uint4` `g512` & persistent 132-SM `NemotronHRMSNormGated`, zero-copy `sm90_fused_mamba2_core`, BF16-to-FP32 PTX MoE router linear and fused exact-sigmoid+bias+top-k+renorm, atomic-free PTX MoE route counting sort + gather-permute + fused weighted-unpermute-add-residual + EP shared-expert side-stream overlap behind DeepEP all-to-all, zero-sync 8-row-aligned chunked PTX softcap cross-entropy returning exact `token_accuracy`, single-launch streaming `ld.global.cs`/`st.global.cs` Philox-4x32-10 `AdamWBF16` (`8.22x` speedup, bitwise `0.0` diff), single-launch `LDG.E.128` 2-stage deterministic `sm90_grad_norm_sq`, and Hopper `FA3` unlock for padded Nemotron-H rows (DPO/SMPO). All kernels compile with `0 B` spills (`0` LDL / `0` STL), `0` atomics (`100%` bitwise `torch.equal` determinism), no `--use_fast_math`, and exact gradient-checkpointing parity.

## Result

Official 8x NVIDIA H100 (`hopper:1.3.0`) paired `compare.py` (`nemotron-3.5-lightning-sft-ep8`, base `37fee13fca39a47b7ee4d3b357ec468f66b514ff` vs head `7cb7ae53`, 3 repeats, 7/7 official checks PASS):
- `4096x1`: **`6,410.1 -> 10,196.1 tok/s/GPU` (`1.591x`, `+59.1%`, `81,568 tok/s` node-wide)**, VRAM `36.3 -> 35.9 GiB/GPU` (`-0.4 GiB/GPU`), `finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok` (`pass: true`), `0 B` spills / `0` LDL / `0` STL across all `53` kernels (`120` WGMMA, `224` `cp.async`).

Paired 1x H100 (`hopper:1.3.0`) component seam benchmark (`w13`, `8d252832` vs base `37fee13fca39`):
- `4096x1` packed (52-layer exact-shape Lightning projection): `7,319.7 -> 18,602.4 tok/s` (`2.541x`, Mamba `4.05x`, MoE `1.20x`, LM Head `6.71x`, 550-tensor `AdamWBF16` `55.45 -> 6.75 ms` = `8.22x` with `0.0` bitwise `torch.equal` parity, VRAM `6.03 -> 4.83 GiB`, `parity_pass=true`, `head_token_accuracy_diff=0.0`, `deterministic=true`, `12/12` official Mamba mixer tests PASS, `triton_liger_leak_pct=0.0%`, `compute-sanitizer` CLEAN).
- `8192x1` packed (52-layer exact-shape Lightning projection): `7,697.6 -> 17,858.5 tok/s` (`2.320x`, Mamba `3.97x`, MoE `1.15x`, LM Head `3.82x`, VRAM `7.75 -> 5.58 GiB`).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 4096x1
```

Requires 8x NVIDIA H100 80GB GPUs on one node (`hopper:1.3.0` image).

## What it builds on

nothing

## Limits

Targets NVIDIA Hopper (`sm_90a`) BF16/FP32 training; non-Hopper GPUs (`sm_80`, `sm_100`, `sm_120`) cleanly fall back to stock Halo paths without invoking `nvcc -arch=sm_90a`.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
