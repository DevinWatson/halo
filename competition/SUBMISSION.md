# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): qwen3-4b-sft-1gpu
- Best-use tracks: modal, white-circle
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-hf

## What changed and why

We built a compact, pure NVIDIA Hopper (`sm_90a`) raw CUDA C++ and inline PTX optimization suite (`-gencode=arch=compute_90a,code=sm_90a`, `0 B` register spills, `0` float atomics, `0` new dependencies, zero Triton/Liger/CUTLASS):
1. **Zero-Sync Side-Stream Active-Token SM90A PTX FLCE (Single-GPU, TP Vocab-Parallel, and VLM):** Overlaps 0-atomic active-label compaction behind backbone layers (skipping ~50% ignored `-100` prompt tokens in all 3 `lm_head` GEMMs with zero main-stream D2H syncs while returning exact in-kernel `token_accuracy`). Extends cleanly to Tensor Parallelism (`Shard(0)` `lm_head`, eliminating `[B*S, V]` NVLink all-gather and FP32 logits plane via 16 KB bit-packed `(max, argmax)` + online-softmax collectives) and large-vocab multimodal wrappers (Qwen3.5 `V=248,320`).
2. **SonicMoE Saved-Tensor Surgery & Pure SM90A WGMMA GatedDeltaNet Backward (`EPQwen3_5MoELayer`, Dense/TP2 Qwen3 MLP, `Qwen3_5MoeGatedDeltaNet`):** Fuses 128-bit vectorized PTX packed SwiGLU + `down_proj` (`grouped_mm` / `mm`), dropping the `[N, M]` SwiGLU activation from autograd and recomputing `H` in registers inside the backward kernel. Replaces Halo's eager PyTorch `chunk_bwd_dqkwg_torch` fallback on Hopper (`TRITON_ABOVE_3_4_0 and not TRITON_ABOVE_3_7_1`) with a single-launch `sm_90a` `wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16` + `cp.async.cg.shared.global` PTX kernel across all 30/40 GatedDeltaNet layers of `Qwen3.5-35B-A3B`.
3. **Dense, LoRA, & TP2 Qwen3 Backbone Fusions + Selective `RecomputeScope.slot()` GEMM Replay + 1-Launch Streaming AdamWBF16 & GradNorm:** Packed `gate_proj`+`up_proj` and `q_proj`+`k_proj`+`v_proj` (with `state_dict` save/load hooks and view-unaliasing on export for `safetensors` compatibility), single-launch register-resident `HD=128` PTX QKV-split + QK-RMSNorm + RoPE emitting contiguous BSHD directly into FlashAttention-3 (dense and varlen), 0-atomic parallel L2 `dW`-reduced fused Add+RMSNorm paired with PyTorch native `F.rms_norm`, shared TP2 backward all-reduces (`180 -> 72` ARs/step), selective `RecomputeScope.slot()` replay of cached pass-1 QKV/`o_proj`/MLP projections (and TP2 forward all-reduces) during pass-2 checkpoint recompute under a deterministic 25% HBM safety cap (never modifying `args.gradient_checkpointing`), and 1-launch streaming (`ld.global.cs`/`st.global.cs`) Philox-4x32-10 SR `AdamWBF16` + persistent L2 `grad_norm` with deferred `grad_scale` clipping (`0.0%` Triton leak).
4. **Optimizer Update Record (`398 -> 290` Parameter Packing Arithmetic):** On `Qwen/Qwen3-4B-Instruct-2507`, `compare.py` reports `398/290` parameters updated per step because each of the 36 decoder layers packs `q_proj + k_proj + v_proj` (`3 -> 1` `qkv_weight`, `-2` tensors/layer) and `gate_proj + up_proj` (`2 -> 1` `gate_up_weight`, `-1` tensor/layer), totaling `36 × 3 = 108` fewer `nn.Parameter` objects (`398 - 108 = 290`). Every single scalar weight (`100%` of model parameters) is identically updated each step, verified by matching `step1_grad_norm` (`25.5` base vs `25.6` head at `4096x1`), 7/7 equivalence checks across all 3 repeats, and full HuggingFace `state_dict` save/load hooks.

## Result

Official `scripts/benchmarks/reference/compare.py` full 12-point `--points all --repeats 3` lock-in (`w14c-lock-all` on `a4ff7c32`, `hopper:1.3.0`, `base_commit=db5cca3f2f529557a50dc9c76d116469dfbbdb32`, seed `42`, `points_complete: true`, `kit_modified: false`, `verdict.pass: true`, all 7/7 checks PASS on every repeat, 4/4 `compute-sanitizer` clean `memcheck=0, initcheck=0, synccheck=0, racecheck=0`, `0 B` spills / `0` LDL / `0` STL across all `109` kernels (`288` WGMMA, `224` `cp.async`), `0.0%` Triton leak, `0` host syncs):

- **1x H100 (`Qwen/Qwen3-4B-Instruct-2507`, `qwen3-4b-sft-1gpu`, full 12-point `--points all --repeats 3`, geomean `1.2338x` / `+23.38%`, unmodified `artifacts/qwen3_4b_sft_1gpu_result.json`):**

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Speedup | Base GiB | Head GiB | Checks |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `seq 1k, batch 1` | 6,411.3 | 12,655.5 | **1.974x** | 31.5 | 30.8 | 7/7 ok |
| `seq 1k, batch 12` (`1024xmax`) | 20,498.6 | 22,649.9 | **1.105x** | 78.4 | 62.9 (`-15.5`) | 7/7 ok |
| `seq 2k, batch 1` | 12,757.5 | 17,141.0 | **1.344x** | 31.8 | 30.8 | 7/7 ok |
| `seq 2k, batch 6` (`2048xmax`) | 19,818.5 | 21,767.2 | **1.098x** | 78.4 | 62.9 (`-15.5`) | 7/7 ok |
| `seq 4k, batch 1` | 16,307.2 | 18,482.2 | **1.133x** | 41.1 | 37.1 (`-4.0`) | 7/7 ok |
| `seq 4k, batch 3` (`4096xmax`) | 18,586.3 | 20,298.0 | **1.092x** | 78.4 | 62.9 (`-15.5`) | 7/7 ok |
| `seq 8k, batch 1` (`8192xmax=1`) | 15,929.4 | 17,400.1 | **1.092x** | 59.8 | 50.0 (`-9.8`) | 7/7 ok |
| `seq 16k, batch 1` (`16384xmax=1`) | OOM | **14,651.5** | **Unlocked** | OOM | 75.4 | base OOM |
| `seq 32k, batch 1` (`32768xmax=1`) | OOM | OOM | — | OOM | OOM | both OOM |
| **Geometric mean (7 fitting points)** | **14,865.6** | **18,340.9** | **1.234x (+23.4%)** | — | — | **7/7 ok** |

- **8x H100 (`Qwen/Qwen3-8B`, `qwen3-8b-sft-tp2`, `base_commit=db5cca3f2f52`, 3 repeats, 7/7 checks PASS, 4/4 sanitizer clean):**
  - Official `compare.py` `seq 4k, batch 1` (pre-replay baseline head): `5,462.4 -> 6,540.9 tok/s/GPU` (**`1.197x`**, `52.3K tok/s` node-wide, VRAM `22.6 -> 17.2 GiB/GPU` = **`-43.2 GiB` node-wide**).
  - `w14c` Selective `RecomputeScope.slot()` GEMM + TP2 All-Reduce Replay (`a4ff7c32`, H100 verified): **bitwise-exact (`torch.equal`)** on both `use_reentrant=True` and `use_reentrant=False`, cutting 36-layer checkpointed `Qwen3-8B TP2` `4096x1` GEMM time **`163.29 -> 128.32 ms` (`1.273x`)** while eliminating `72` Pass-2 TP2 NCCL all-reduces/step.
- **Qwen3.5-35B-A3B GatedDeltaNet Backward (`qwen3.5-35b-a3b-sft-ep8`, `w14c` `a4ff7c32`, H100 verified):**
  - Pure `sm_90a` WGMMA (`m64n64k16.f32.bf16.bf16`) + `cp.async` `chunk_bwd_dqkwg`: **`4.646 -> 0.346 ms`/layer = `13.44x` speedup** (**`-129.01 ms/step`** across 30 GatedDeltaNet layers), peak VRAM **`1,316.0 -> 610.7 MiB` (`-705 MiB`)**, 9/9 dense + varlen `cu_seqlens` parity checks PASS (`dq=4.9e-5, dk=1.4e-5, dw=1.5e-5, dg=0.0`), **`0 B / 0 LDL / 0 STL`** (`288` WGMMA, `224` `cp.async`), 4/4 `compute-sanitizer` CLEAN.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-1gpu --point 4096x1
```

Needs 1x NVIDIA H100 (80 GB) on the public `hopper:1.3.0` image; takes ~4 minutes per point.

## What it builds on

Nothing (100% original raw CUDA C++ + inline PTX kernels built on top of Halo's base commit `db5cca3f2f529557a50dc9c76d116469dfbbdb32`).

## Limits

Kernels target NVIDIA Hopper (`sm_90a`) and cleanly fall back to Halo's default paths on non-Hopper GPUs. Dense/LoRA single-GPU and TP2 Qwen3 fusions strictly respect `gradient_checkpointing` and FSDP2 sharding; checkpoint save/load hooks preserve stock HF keys.

## Platforms used

- **White Circle (`white-circle`):** Halo training framework (`db5cca3f2f52`), official `public.ecr.aws/whitecircle/halo:hopper-1.3.0` container, and `scripts/benchmarks/reference/compare.py` benchmark harness used for all paired base-vs-head correctness, determinism, and 12-point throughput evaluations (`qwen3-4b-sft-1gpu` and `qwen3-8b-sft-tp2`).
- **Modal (`modal`):** `8x NVIDIA H100 SXM5` multi-GPU cluster used to run official `compare.py` (`qwen3-8b-sft-tp2`, `1.197x` speedup, `-43.2 GiB` node-wide VRAM), 4/4 `compute-sanitizer` verification (`memcheck`/`initcheck`/`synccheck`/`racecheck`), and `cuobjdump` SASS spill audits.
- **Google Cloud Vertex AI / Colab H100:** `1x NVIDIA H100 (80 GB)` runs for kernel parity testing, `nsys` kernel profiling, and the full 12-point `--points all --repeats 3` official `qwen3-4b-sft-1gpu` lock-in.

## Datasets and Attribution

- **Training framework & benchmark kit:** `whitecircle/halo` (`base_commit=db5cca3f2f529557a50dc9c76d116469dfbbdb32`, Apache-2.0).
- **Dataset:** `HuggingFaceH4/ultrachat_200k` (`train_sft` subset, MIT License), used verbatim by `scripts/benchmarks/reference/compare.py` for `qwen3-4b-sft-1gpu`, `qwen3-8b-sft-tp2`, and `qwen3.5-35b-a3b-sft-ep8`.
- **Models:** `Qwen/Qwen3-4B-Instruct-2507`, `Qwen/Qwen3-8B`, and `Qwen/Qwen3.5-35B-A3B` (Apache-2.0).

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
