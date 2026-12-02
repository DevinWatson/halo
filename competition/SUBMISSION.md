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

Replaces Gemma-4 26B-A4B's Hopper SFT bottlenecks with zero-spill (`0 B` stack, `0` STL/LDL), atomic-free, bitwise-deterministic pure `sm_90a` CUDA C++ + inline PTX kernels consolidated into two `load_inline` modules (`-gencode=arch=compute_90a,code=sm_90a`, process-safe `fcntl.flock` JIT):
1. WGMMA FlashAttention (`halo/kernels/gemma4_sm90_ptx_flash.py`) wired into `halo/models/attention/sdpa_flex_sliding.py` for HD=512 global causal and HD=256 sliding-window causal layers (2-WG MUFU split, SS-mode PV WGMMA, avoiding `[B, H, S, S]` matmul materialization and Triton FlexAttention compile overhead).
2. Overlapped side-stream active-token compaction + chunked cuBLAS + base-2 PTX softcap cross-entropy (`halo/kernels/sm90_ptx_norms_and_loss.py`) wired onto `Gemma4ForConditionalGeneration` / `Gemma4ForCausalLM` in `halo/model_loading/liger/fused_modules.py` (eliminating `[B, S, 262144]` logits materialization and skipping `-100` prompt tokens with zero main-stream sync).
3. Unified Hopper PTX fusions in `halo/kernels/sm90_ptx_norms_and_loss.py`: 1-launch 128-bit QKV RMSNorm+RoPE+transpose (`k_eq_v` fusion), 1-warp softmax+topk+renorm+scale MoE router, register-resident `Gemma4TextDecoderLayer` triple-norm & add2+post-norm+res+scale fusions, Gemma RMSNorm, dense GeGLU MLP, single-launch streaming (`ld.global.cs`/`st.global.cs`) Philox4x32-10 SR `AdamWBF16` (`halo/optimizers/adamw_bf16.py`, replacing ~400 per-tensor Triton launches/step on H100), and SonicMoE saved-tensor VRAM surgery (`halo/distributed/expert_parallel/moe_layer/compute.py`, `halo/kernels/grouped_mm.py`).

## Result

Verified on H100 80GB (`hopper:1.3.0`) authentic 6L Gemma-4 26B-A4B seam (`w10`, 3 interleaved repeats):
- **`4096×1`**: `29,702.1 -> 47,269.0 tok/s` (**`1.5914×` / `+59.14%`**), VRAM `34.04 -> 26.57 GiB` (**`-7.46 GiB`**), TTFS `14.55s -> 11.15s`.
- **`8192×1`**: `26,543.6 -> 53,359.6 tok/s` (**`2.0103×` / `+101.03%`**), VRAM `46.38 -> 29.70 GiB` (**`-16.68 GiB`**), TTFS `14.90s -> 11.29s`.
- `parity_pass=true` (`step1_loss_rel_err=0.002013`), `deterministic=true` (`100%` `torch.equal`), `triton_liger_leak_pct=0.0%`, `sanitizer_clean=true`, `0 B` spills / `0` LDL / `0` STL across both `.so`s. Official multi-GPU `compare.py` run on `gemma4-26b-a4b-sft-ep2` / `ep8` pending.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 4096x1
```

## What it builds on

nothing

## Limits

Hopper `sm_90a` raw WGMMA attention kernels activate strictly on `sm_90` (H100/H200); other GPU architectures fall back cleanly to Halo's standard paths.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
