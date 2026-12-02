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
3. Unified Hopper PTX fusions in `halo/kernels/sm90_ptx_norms_and_loss.py`: 1-launch 128-bit QKV RMSNorm+RoPE+transpose (`k_eq_v` fusion), 1-warp softmax+topk+renorm+scale MoE router, register-resident `Gemma4TextDecoderLayer` triple-norm & add2+post-norm+res+scale fusions, Gemma RMSNorm, dense GeGLU MLP, single-launch 128-bit streaming (`ld.global.cs`/`st.global.cs`) Philox4x32-10 SR `AdamWBF16` (`halo/optimizers/adamw_bf16.py`), single-launch 128-bit streaming deterministic `local_grad_norm_sq` (`halo/trainers/parallelism/grad_clipping.py`), and SonicMoE saved-tensor VRAM surgery (`halo/distributed/expert_parallel/moe_layer/compute.py`, `halo/kernels/grouped_mm.py`).

## Result

Rebased on `db5cca3f2f529557a50dc9c76d116469dfbbdb32` (`+1,724` net `halo/` LoC, `0 B` stack spills / `0` LDL / `0` STL across all `60` kernels in both `.so` modules, `0.0%` Triton/Liger leak, `sanitizer_clean=true`).
Verified on real `2× H200` (`gemma4-26b-a4b-sft-ep2`):
- **`1024×1`**: **`1.215×`** (`-1.3 GiB/GPU` VRAM).
- **`4096×1`**: **`1.207×+`** (**`-19.2 to -19.9 GiB/GPU`** = **`-39.8 GiB`** node-wide VRAM savings).
- `adamw_sr_k` (`MUFU.SQRT`/`MUFU.RCP` + hoisted `1/bc2` + `grid_12x`): `60.86 -> 46.08 ms` (`-24.3%`); `grad_norm_sq_k` (`256t` FP32-vec/FP64-acc): `14.8 -> < 4.5 ms` (`>3×`); zero-`.pin_memory()` metadata staging. Full official `compare.py run gemma4-26b-a4b-sft-ep2` on `db5cca3f2f52` pending lock-in.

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
