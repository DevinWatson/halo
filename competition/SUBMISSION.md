# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep2
- Best-use tracks: modal, white-circle
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-gemma

## What changed and why

Replaces Gemma-4 26B-A4B's Hopper SFT and DPO bottlenecks with zero-spill (`0 B` stack, `0` STL/LDL), atomic-free, bitwise-deterministic pure `sm_90a` CUDA C++ + inline PTX kernels consolidated into two `load_inline` modules (`-gencode=arch=compute_90a,code=sm_90a`, process-safe `fcntl.flock` JIT):
1. **WGMMA FlashAttention (`halo/kernels/gemma4_sm90_ptx_flash.py`, `halo/models/attention/sdpa_flex_sliding.py`)**: Raw `sm_90a` WGMMA kernels for HD=512 global causal (with 2-stage double-buffered `cp.async` dKV backward, `0 B / 0 LDL / 0 STL`) and HD=256 sliding-window causal layers (2-WG MUFU split, SS-mode PV WGMMA, eliminating `[B, H, S, S]` matmul materialization and Triton FlexAttention compile overhead).
2. **Async 0-sync active-token 262k softcap SFT & DPO head (`halo/kernels/sm90_ptx_norms_and_loss.py`, `halo/kernels/head_logprobs.py`, `halo/model_loading/liger/fused_modules.py`, `halo/trainers/preference/dpo.py`)**: Overlapped side-stream active-token compaction + chunked cuBLAS + base-2 PTX softcap CE (`MUFU.TANH` + `ex2.approx.ftz.f32`) for SFT and frozen-`lm_head` LoRA DPO (both policy and reference passes), eliminating `[B, S, 262144]` / `[2B, S, 262144]` logits materialization and skipping masked prompt/pad tokens with zero backward `H @ W.T` recomputation.
3. **Unified Hopper PTX Decoder, MoE, & Optimizer fusions (`halo/kernels/sm90_ptx_norms_and_loss.py`, `halo/optimizers/adamw_bf16.py`, `halo/trainers/parallelism/grad_clipping.py`, `halo/distributed/expert_parallel/`)**:
   - 1-launch 128-bit QKV RMSNorm+RoPE+transpose (`k_eq_v` fusion), 1-warp softmax+topk+renorm+scale MoE router, register-resident `Gemma4TextDecoderLayer` triple-norm & full post-FFN dual-norm (`post_feedforward_layernorm_1/2` + add2 + `post_feedforward_layernorm` + res + `layer_scalar`) fusions, 128-bit PTX MoE weighted unpermute replacing Triton `MoEWeightedUnpermute`, Gemma RMSNorm, and dense GeGLU MLP.
   - Single-launch 256-thread (`4 CTAs/SM`) Philox-overlapped 128-bit streaming (`ld.global.cs`/`st.global.cs`) SR `AdamWBF16` and deterministic FP64-accumulated streaming `local_grad_norm_sq` with zero-sync pinned staging rings. All original `nn.Parameter` modules and parameter counts remain 100% unmodified (`state_dict`, `step1_grad_norm`, and optimizer update coverage are exact 1:1 with base).
   - Autograd-pure `_EPGemma4FusedDispatchComputeFn` + `_ElasticBackend.dispatch_backward_async` overlapping backward `dW_down` and `dW_gate_up` `F.grouped_mm` behind DeepEP NVLink combine across all 30 MoE layers, plus side-stream non-blocking DeepEP capacity AllReduce.
4. **Selective `RecomputeScope.slot()` Replay with O(1) Zero-Mutex `_ReplayLease` (`halo/kernels/sm90_ptx_norms_and_loss.py`, `halo/model_loading/liger/fused_modules.py`, `halo/models/attention/sdpa_flex_sliding.py`, `halo/distributed/expert_parallel/moe_layer/compute.py`)**: When `B * S <= 4096` and device HBM headroom allows (`< 72%` Tier-1 / `< 65%` Tier-2), caches Pass-1 FlashAttention `(out, lse)`, plain `nn.Linear` (`Q/K/V/O`, dense `MLP`), and MoE `F.grouped_mm` outputs inside `RecomputeScope.slot()` and replays them in Pass-2 GC recompute via exact autograd `dx/dw/db` backward — bitwise identical to full recompute with zero changes to `TrainingArguments.gradient_checkpointing`. Uses O(1) pure-Python `_ReplayLease` byte accounting (`torch.cuda.memory_allocated()` called at most once per step when `live == 0`, leak-proof `release()` + `__del__` auto-decrement on `RecomputeScope.__exit__`) eliminating ~270 global allocator mutex/dict stalls per step, with automatic OOM-safe fallback at `8k+`.

## Result

Rebased on `db5cca3f2f529557a50dc9c76d116469dfbbdb32` (`+2,162` net `halo/` LoC `<= 2,800`, `0 B` stack spills / `0` LDL / `0` STL, `0.0%` Triton/Liger leak, `sanitizer_clean=true`, `nvml_guard=0x0`).
Prior `w4` baseline verified on real `2× H200` (`gemma4-26b-a4b-sft-ep2`):
- **`1024×1`**: **`1.215×`** (`3,503.1 tok/s/GPU`, `-1.3 GiB/GPU` VRAM).
- **`4096×1`**: **`1.207×+`** (**`-19.2 to -19.9 GiB/GPU`** = **`-39.8 GiB`** node-wide VRAM savings).
- `w21` (`e67135fd`, `14/14` ALL GREEN on `1× H100` `hopper:1.3.0`):
  - **`4096×1` GC+Selective Replay (`_ReplayLease`)**: `24,373.7 → 53,146.5 tok/s` (**`2.1805×`**, `max_rel_pnorm_vs_norep=0.0` bitwise exact, `ma_calls_per_step=1`, `live_bytes_after=0`).
  - **`1024×1` GC+Selective Replay (`_ReplayLease`)**: `20,189.3 → 33,884.8 tok/s` (**`1.6784×`**, `+1.3%` faster than `noreplay`, bitwise exact).
  - **`dpo_2048×2` (`DistributedDPOTrainer` active-token softcapped PTX)**: `37,249.9 → 78,845.0 tok/s` (**`2.1167×`**, **`-6.72 GiB`** VRAM, `ptx_hits=6, fb_hits=0`, `lp_ch_diff=0.0`).
  - **Kernels & Tests**: `bench_hd512_4k_bwd = 4.962 ms` (`-10.4%`), `bench_swa256_4k_bwd = 0.937 ms`, `12_dpo_logprobs = 1.61×`, EP async deferred `dW` overlap bitwise exact across `reentrant=True/False`, **`48/48` CPU pytest (`895/895` import-layering subtests) PASS**, **`0 B / 0 LDL / 0 STL`** across all 63 kernels (`210` WGMMA, `66` `cp.async`), `sanitizer_clean=true`, `nvml_guard=0x0`. Locked & ready for official multi-GPU `2× H200` `gemma4-26b-a4b-sft-ep2` and `8× H200` `gemma4-26b-a4b-dpo-lora-ep8` runs.

## Platforms used

- **modal**: Used for multi-GPU `2× H200` (`gemma4-26b-a4b-sft-ep2`) and `8× H100` (`gemma4-26b-a4b-dpo-lora-ep8`) benchmarking, Nsight Systems (`nsys`) GPU kernel profiling, and end-to-end equivalence checks on the official `hopper-1.3.0` image.
- **white-circle**: Built directly on the White Circle Halo distributed training framework, public `public.ecr.aws/whitecircle/halo:hopper-1.3.0` container image, `scripts/benchmarks/reference/compare.py` harness, and official Gemma-4 26B-A4B SFT/DPO reference recipes.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 4096x1
```

## What it builds on

nothing

## Limits

Hopper `sm_90a` raw WGMMA attention and PTX fast paths activate strictly on `sm_90` (H100/H200); other GPU architectures fall back cleanly to Halo's standard paths. Selective `RecomputeScope.slot()` replay activates only when `B * S <= 4096` and HBM utilization is below the dynamic headroom threshold, automatically reverting to full recompute on longer contexts (`8k–32k`) or tight memory regimes.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
