# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): `other` (SMPO step-time; also verified on `sft-step-time`)
- Reference row (optimization tracks): `nemotron-3.5-lightning-smpo-ep8` (also measured `nemotron-3.5-lightning-sft-ep8`)
- Best-use tracks: `none`
- Team lead: `@DevinWatson`
- Branch of the public fork that holds the final code: `work-opt-nemotron`

## What changed and why

Replaced Halo's eager FP32 Mamba-2 chunk scan (`torch.einsum`), unfused `causal_conv1d`, unfused grouped `NemotronHRMSNormGated`, unfused `ReLU²` MLP/MoE activation, Triton MoE routing/permute/unpermute kernels, Triton cross-entropy, per-tensor Triton `AdamWBF16` (~550 launches/step), and multi-launch `torch._foreach_norm` gradient clipping with a zero-dependency Hopper (`sm_90a`) raw CUDA C++ + inline PTX engine (`halo/kernels/nemotron_sm90_ptx_ssd.py`) compiled via PyTorch `load_inline`. Key optimizations include `wgmma.mma_async` (`m64n64k16`) BF16 Mamba-2 SSD forward/backward with exact zero-cancellation `ddA_cs` and exact zero-decay/zero-state block skipping, 2-stage `cp.async` pipelines, shift-register `causal_conv1d + SiLU`, 2-warp `uint4` `g512` & persistent 132-SM `NemotronHRMSNormGated`, zero-copy `sm90_fused_mamba2_core`, BF16-to-FP32 PTX MoE router linear and fused exact-sigmoid+bias+top-k+renorm, atomic-free PTX MoE route counting sort + gather-permute + fused weighted-unpermute-add-residual + EP shared-expert side-stream overlap behind DeepEP all-to-all, zero-sync 8-row-aligned chunked PTX softcap cross-entropy returning exact `token_accuracy`, single-launch streaming `ld.global.cs`/`st.global.cs` Philox-4x32-10 `AdamWBF16` (`7.90x–8.22x` speedup, bitwise `0.0` diff), single-launch `LDG.E.128` 2-stage deterministic `sm90_grad_norm_sq` (`8.54x` speedup), and Hopper `FA3` unlock for padded Nemotron-H rows (DPO/SMPO). All kernels compile with `0 B` spills (`0` LDL / `0` STL), `0` atomics (`100%` bitwise `torch.equal` determinism), no `--use_fast_math`, and exact gradient-checkpointing parity.

## Result

Official 8x NVIDIA Hopper (`hopper:1.3.0`) paired `compare.py` on **`nemotron-3.5-lightning-smpo-ep8 --points all --repeats 3`** (`100` steps, `points_complete: true`, `Not measured: none`, base `37fee13fca39a47b7ee4d3b357ec468f66b514ff` vs head `2962937c`, unmodified artifact at `artifacts/nemotron_smpo_ep8_result.json`):
- `seq 4k, batch 4` (`1 of 1 points`): **`1,453.7 -> 2,583.9 tok/s/GPU` (`1.778x`, `+77.8%`)**, ALL checks PASS (`finite_loss ok, batch_digests ok, order ok, data ok, signals ok`), peak allocated GiB `75.3 -> 76.6`, `0 B` spills / `0` LDL / `0` STL across all `55` kernels (`120` WGMMA, `224` `cp.async`), `compute-sanitizer` (`memcheck`/`initcheck`/`synccheck`/`racecheck`) 4/4 CLEAN, `host_syncs=0`, NVML `1975.6 MHz · 445.1 W (63.6% TDP) · 98.5% util · throttled=false`.

Official 8x NVIDIA H100 (`hopper:1.3.0`) paired `compare.py` on **`nemotron-3.5-lightning-sft-ep8 --point 4096x1 --repeats 3`** (`base=db5cca3f2f52` vs head `c89d1702`, `7/7` official checks PASS):
- `4096x1`: **`5,629.9 -> 9,385.6 tok/s/GPU` (`1.667x`, `+66.7%`, `75.1K tok/s` node-wide)**, VRAM `36.3 -> 35.9 GiB/GPU` (`-0.4 GiB/GPU`), `finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok` (`pass: true`), `0 B` spills / `0` LDL / `0` STL (`55` kernels), `4/4` `compute-sanitizer` CLEAN (`memcheck`/`initcheck`/`synccheck`/`racecheck`), `1979.3 MHz · 380.7 W · throttled=false`.

Paired 1x H100 (`hopper:1.3.0`) component seam benchmark (`w15b`, `c89d1702` vs base `db5cca3f2f52`):
- `4096x1` packed (52-layer exact-shape Lightning projection): `7,316.6 -> 18,738.4 tok/s` (`2.561x`), SMPO active-token head `8x2048` `102.72 -> 22.05 ms` (`4.660x`, VRAM `19.37 -> 11.61 GiB` = `-7.75 GiB`, `logps_max_diff=9.5e-7`), 550-tensor `AdamWBF16` `50.99 -> 6.41 ms` (`7.96x`, `0.0` bitwise `torch.equal` diff), 550-shard `local_grad_norm_sq` `3.62 -> 0.43 ms` (`8.44x`), `12/12` official Mamba mixer tests PASS, `triton_liger_leak_pct=0.0%`, `compute-sanitizer` CLEAN.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-smpo-ep8 --point 4096x4
```

Requires 8x NVIDIA Hopper (H100/H200) GPUs on one node (`hopper:1.3.0` image).

## What it builds on

nothing

## Limits

Targets NVIDIA Hopper (`sm_90a`) BF16/FP32 training; non-Hopper GPUs (`sm_80`, `sm_100`, `sm_120`) cleanly fall back to stock Halo paths without invoking `nvcc -arch=sm_90a`.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
