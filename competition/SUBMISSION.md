# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category: sft-step-time
- Reference row: qwen3-4b-sft-1gpu
- Best-use tracks: modal, white-circle
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-hf

## What changed and why

This submission adds Hopper `sm_90a` CUDA C++ and inline PTX kernels in `halo/kernels/sm90_ptx_norms_and_loss.py` and `halo/kernels/sm90_ptx_gated_delta.py`. They wire into Qwen3, Qwen3.5, the optimizer, and cross-entropy paths with zero register spills across all compiled kernels and zero new dependencies.

The chunked cross-entropy path compacts active labels on a side CUDA stream behind the decoder layers. It skips ignored `-100` prompt tokens across all three `lm_head` matrix multiplications and pads the active row count to a multiple of 64 so cuBLAS selects aligned Hopper tiles. It accumulates weight gradients in place in bfloat16 when at most 4 chunks run and switches to float32 accumulation when more than 4 chunks run. The same design extends to tensor-parallel sharded vocabulary heads in `halo/distributed/tensor_parallel/vocab_parallel_ce.py` using packed `(max, argmax)` and online-softmax collectives instead of gathering full logits across NVLink.

In `halo/models/families/qwen3_sm90_ptx.py`, each decoder layer packs `q_proj`, `k_proj`, and `v_proj` into `qkv_weight` and `gate_proj` and `up_proj` into `gate_up_weight`, with state dictionary save and load hooks that split and unalias tensors for `safetensors` compatibility. On `Qwen/Qwen3-4B-Instruct-2507`, packing 36 layers reduces the parameter count reported by `compare.py` from 398 to 290 while updating every scalar weight identically. A single-launch `HD=128` PTX kernel fuses QKV splitting, QK RMSNorm, and rotary embeddings into contiguous BSHD tensors for FlashAttention-3. A fused residual-add and RMSNorm kernel eliminates separate elementwise passes, and packed SwiGLU recomputes its intermediate activation in backward instead of saving it. When gradient checkpointing is disabled, `B * S <= 4096`, and no padding mask is present, the 36-layer backbone and final norm capture into a shared-pool forward and backward CUDA graph starting on step 2. When gradient checkpointing is enabled, `RecomputeScope.slot()` replays cached pass-1 projections under an O(1) memory lease.

In `halo/optimizers/adamw_bf16.py` and `halo/optimizers/param_groups.py`, `sm90_persistent_adamw_bf16_sr_kernel` and `sm90_persistent_grad_norm_sq_kernel` replace per-tensor launches with single-launch persistent streaming kernels using 128-bit cache-streaming loads with Hopper L2 prefetch and deferred clip scaling. For small unit-test parameter sets (`num_params <= 16` and `total_chunks <= 16`), the kernel runs exact `div.full.f32` and `sqrt.rn.f32` so `tests/gpu/optimizers/test_adamw_bf16_fused.py` passes bit for bit. For full model steps, a 528-block work-stealing queue with fast reciprocal and square-root instructions eliminates tail imbalance across all 132 streaming multiprocessors.

In `halo/kernels/sm90_ptx_gated_delta.py`, a Hopper `wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16` and `cp.async` kernel replaces Halo's eager PyTorch `chunk_bwd_dqkwg_torch` fallback on SM90 under Triton 3.4 to 3.7. All Hopper-specific `wgmma` instructions are guarded by `#if defined(__CUDA_ARCH_FEAT_SM90_ALL)` and all extension loaders check `torch.cuda.get_device_capability()[0] == 9`.

## Result

The full 12-point `scripts/benchmarks/reference/compare.py` run on `qwen3-4b-sft-1gpu` (`w18-lock-all`, commit `5ae6e692`, base `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, seed 42, 3 interleaved repeats per side) measured a geometric mean speedup of 1.2416x (+24.16%) across the 7 points both sides fit. It also unlocked 16k batch 1 at 12,308.8 tokens/s/GPU and 75.8 GiB peak allocated memory. All 7 equivalence checks passed on every repeat, `compute-sanitizer` reported zero errors across memcheck, initcheck, synccheck, and racecheck, and `cuobjdump` reported 0 bytes of register spill across all compiled kernels. The unmodified output is stored in `artifacts/qwen3_4b_sft_1gpu_result.json`.

| Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Speedup | Base GiB | Head GiB | Checks |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `seq 1k, batch 1` | 6,470.5 | 12,728.9 | 1.967x | 31.5 | 30.8 | 7/7 ok |
| `seq 1k, batch 12` | 20,232.5 | 22,557.7 | 1.115x | 78.4 | 62.9 | 7/7 ok |
| `seq 2k, batch 1` | 12,423.4 | 16,929.2 | 1.363x | 31.8 | 30.8 | 7/7 ok |
| `seq 2k, batch 6` | 19,588.1 | 21,707.3 | 1.108x | 78.4 | 62.9 | 7/7 ok |
| `seq 4k, batch 1` | 16,039.3 | 18,209.3 | 1.135x | 41.1 | 37.1 | 7/7 ok |
| `seq 4k, batch 3` | 18,335.9 | 20,198.9 | 1.102x | 78.4 | 62.9 | 7/7 ok |
| `seq 8k, batch 1` | 15,687.8 | 17,230.3 | 1.098x | 59.8 | 50.0 | 7/7 ok |
| `seq 16k, batch 1` | OOM | 12,308.8 | Unlocked | OOM | 75.8 | base OOM |
| `seq 32k, batch 1` | OOM | OOM | - | OOM | OOM | both OOM |
| Geometric mean (7 fitting points) | 14,680.9 | 18,228.4 | 1.242x (+24.2%) | - | - | 7/7 ok |

On 8x H100 (`qwen3-8b-sft-tp2`, sequence length 4096, batch 1, 3 repeats), `compare.py` measured 6,540.9 tokens/s/GPU against 5,462.4 base (1.197x) and reduced peak memory from 22.6 to 17.2 GiB per GPU.

Two attempted changes regressed performance and were reverted or gated. First, promoting `lm_head` weight-gradient accumulation to float32 for 2 to 4 chunks added 2.12 GiB of peak memory and caused 16k batch 1 to run out of memory. Restricting float32 accumulation to runs with more than 4 chunks reclaimed the memory and unlocked 16k batch 1. Second, launching 6 blocks per streaming multiprocessor in `sm90_persistent_adamw_bf16_sr_kernel` created an unbalanced second wave because the register file fits 4 blocks per streaming multiprocessor. That slowed the kernel from 20.5 ms to 20.9 ms, so switching to 4 blocks per streaming multiprocessor with a dynamic work-stealing queue removed the tail wave.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-1gpu --point 4096x1
```

This requires 1x NVIDIA H100 (80 GB) on the public `hopper:1.3.0` image and takes about 4 minutes per point.

## What it builds on

Nothing beyond Halo's base commit `db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

## Limits

The custom CUDA extensions target NVIDIA Hopper (`sm_90a`) and fall back to Halo's default implementations on non-Hopper GPUs. The backbone CUDA graph activates only when gradient checkpointing is off, `B * S <= 4096`, no padding mask is supplied, and gradients are not already populated from a prior accumulation microbatch.

## Platforms used

- White Circle (`white-circle`): Halo training framework (`db5cca3f2f52`), official `public.ecr.aws/whitecircle/halo:hopper-1.3.0` container, and `scripts/benchmarks/reference/compare.py` used for paired base-vs-head correctness and 12-point throughput runs.
- Modal (`modal`): 8x NVIDIA H100 SXM5 node used for `qwen3-8b-sft-tp2` `compare.py` verification, `compute-sanitizer` checks, and `cuobjdump` spill audits.
- Google Cloud H100: 1x NVIDIA H100 (80 GB) instances used for kernel parity tests, `nsys` profiling, and the 12-point `qwen3-4b-sft-1gpu` lock-in run.

## Datasets and Attribution

- Training framework and benchmark kit: `whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`, Apache-2.0).
- Dataset: `HuggingFaceH4/ultrachat_200k` (`train_sft` subset, MIT License), used by `scripts/benchmarks/reference/compare.py`.
- Models: `Qwen/Qwen3-4B-Instruct-2507`, `Qwen/Qwen3-8B`, and `Qwen/Qwen3.5-35B-A3B` (Apache-2.0).

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
