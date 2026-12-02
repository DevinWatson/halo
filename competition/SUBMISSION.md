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
1. WGMMA FlashAttention (`halo/kernels/gemma4_sm90_ptx_flash.py`) wired into `halo/models/attention/sdpa_flex_sliding.py` for HD=512 global causal (including dedicated 1-pass `z=1` `k_eq_v + fuse_dkv` backward dKV kernel eliminating duplicate `QK^T`/`P`/`dOK^T`/`dS` recomputation and pipelining `cp.async` loads) and HD=256 sliding-window causal layers (2-WG MUFU split, SS-mode PV WGMMA, pipelined `cp.async` dKV backward, avoiding `[B, H, S, S]` matmul materialization and Triton FlexAttention compile overhead).
2. Overlapped side-stream active-token compaction + chunked cuBLAS + base-2 PTX softcap cross-entropy (`halo/kernels/sm90_ptx_norms_and_loss.py`) wired onto `Gemma4ForConditionalGeneration` / `Gemma4ForCausalLM` in `halo/model_loading/liger/fused_modules.py` (eliminating `[B, S, 262144]` logits materialization and skipping `-100` prompt tokens with zero main-stream sync).
3. Unified Hopper PTX fusions in `halo/kernels/sm90_ptx_norms_and_loss.py`: 1-launch 128-bit QKV RMSNorm+RoPE+transpose (`k_eq_v` fusion), 1-warp softmax+topk+renorm+scale MoE router, register-resident `Gemma4TextDecoderLayer` triple-norm & full post-FFN dual-norm (`post_feedforward_layernorm_1`/`2` + add2 + `post_feedforward_layernorm` + res + `layer_scalar`) fusions, 128-bit PTX MoE weighted unpermute replacing Triton `MoEWeightedUnpermute`, Gemma RMSNorm, dense GeGLU MLP, single-launch 256-thread (`4 CTAs/SM`) Philox-overlapped 128-bit streaming (`ld.global.cs`/`st.global.cs`) SR `AdamWBF16` with fused deferred EP expert grad division (`halo/optimizers/adamw_bf16.py`, `halo/trainers/parallelism/grad_sync.py`), merged single-AR `fsdp_full + expert` streaming deterministic `local_grad_norm_sq` with zero-sync pinned staging rings (`halo/trainers/parallelism/grad_clipping.py`), side-stream non-blocking DeepEP capacity AR (`halo/distributed/expert_parallel/deepep/backends.py`), and SonicMoE saved-tensor VRAM surgery (`halo/distributed/expert_parallel/moe_layer/compute.py`, `halo/kernels/grouped_mm.py`).

## Result

Rebased on `db5cca3f2f529557a50dc9c76d116469dfbbdb32` (`+1,795` net `halo/` LoC, `0 B` stack spills / `0` LDL / `0` STL, `0.0%` Triton/Liger leak, `sanitizer_clean=true`).
Prior `w4` baseline verified on real `2× H200` (`gemma4-26b-a4b-sft-ep2`):
- **`1024×1`**: **`1.215×`** (`3,503.1 tok/s/GPU`, `-1.3 GiB/GPU` VRAM).
- **`4096×1`**: **`1.207×+`** (**`-19.2 to -19.9 GiB/GPU`** = **`-39.8 GiB`** node-wide VRAM savings).
- `w18` targets the top `modal-ep2-w4` `nsys` sinks (1-pass `z=1` HD512 `k_eq_v` dKV + SWA256 `cp.async` pipelining, 256t Philox-overlapped `adamw_sr_k` with zero-copy deferred expert `div_` eliminating `3,000` `BUnaryFunctor` launches / `45.6 GB/step`, merged `fsdp_full+expert` `AllReduce_f32`, side-stream DeepEP capacity `AllReduce_u64`, fused `post_feedforward_layernorm_1/2`, and PTX MoE weighted unpermute). Ready for `modal-ep2-w6` validation on `db5cca3f2f52`.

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
