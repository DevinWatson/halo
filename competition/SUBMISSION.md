# Submission

## Track

- Track: `opt-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Category: `sft-step-time`
- Reference row: `gpt-oss-20b-sft-ep2`
- Best-use tracks: `modal`, `white-circle`
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: `work-opt-gpt-oss`

## What changed and why

This submission adds a single Hopper `sm_90a` CUDA and inline PTX extension in `halo/kernels/gpt_oss_sm90_ptx.py`, paired with model, optimizer, expert-parallel, and gradient-checkpointing hooks across `halo/`. All custom kernels compile with zero register spill bytes, zero local memory loads or stores, and zero `compute-sanitizer` errors.

1. Flat row-balanced SonicMoE and asynchronous DeepEP weight-gradient overlap in `halo/distributed/expert_parallel/families/gpt_oss.py` and `halo/distributed/expert_parallel/deepep/backends.py`.
   `SM90EPPermuteGroupedMM` keeps the compact unpermuted input tensor instead of saving four times as many permuted rows. `SM90InterleavedClampedGluDown` and `SM90EPWeightedUnpermute` use 128-bit `uint4` flat row-balanced kernels with boundary-only bias reduction to eliminate hot-expert load imbalance under skewed routing. `_ElasticBackend.dispatch_backward_async` overlaps both `down_proj` and `gate_up_proj` weight GEMMs behind NVLink combine, while `pad_last_dim_bf16_k` replaces the two-kernel wire pad from 2880 to 3072 with one 128-bit launch. Keeping the native interleaved `gate_up_proj` layout and packing `qkv_proj` before FSDP2 reduces optimizer tensor handles by 144 while updating the exact same scalar parameters and preserving `state_dict` round-trip compatibility.

2. Packed QKV projection, single-launch BSHD RoPE split, fused Add plus RMSNorm, and live-sink Hopper FlashAttention-3 in `halo/models/families/gpt_oss.py`.
   Packing `q_proj`, `k_proj`, and `v_proj` into one linear layer feeds `qkv_rope_split_u128_bf16_k`, removing 48 GEMMs, 48 backward input additions, and value copies per step. `_patch_gpt_oss_decoder_layer` replaces `residual + attn_out` followed by `post_attention_layernorm` with `fused_add_rmsnorm_bf16_fwd_k` and `fused_add_rmsnorm_bf16_bwd_k`, and runs `input_layernorm` through the same 128-bit single-pass kernel in Gemma FP32 weight mode. Live trainable sinks use an exact rescaled Hopper FlashAttention-3 wrapper across dense, packed varlen, and 2D padded batches.

3. Selective activation-checkpointing headroom lease in `halo/models/gradient_checkpointing.py` and `halo/kernels/gpt_oss_sm90_ptx.py`.
   When gradient checkpointing is active, `scoped_checkpoint_func` checks an O(1) pure-Python byte budget that calls `torch.cuda.memory_allocated()` at most once per step and reserves at least 18 GiB or 22 percent of device memory. Decoder layers that fit inside the reserve skip recomputation directly, while layers past the budget fall back to `RecomputeScope.slot()` replay so long sequences do not run out of memory.

4. Active-token fused linear cross-entropy and work-stealing `AdamWBF16` in `halo/model_loading/liger/cross_entropy.py`, `halo/optimizers/adamw_bf16.py`, and `halo/trainers/parallelism/grad_clipping.py`.
   `causal_lm_ptx_softcap_loss` compacts non-ignored tokens on a side stream, runs chunked cuBLAS with a 512 MiB buffer and in-place base-2 online softmax, and accumulates exact FP64 squared norm in registers during `scale_to_bf16_norm_cuda` so `ptx_local_grad_norm_sq` skips re-reading the 1.16 GiB `lm_head` gradient. `adamw_bf16_sr_multi_k` uses a persistent 132-SM work-stealing tile queue with 128-bit streaming loads and fuses deferred EP gradient scaling and divisor scaling.

Crossover thresholds and negative results:
- `adamw_bf16_sr_multi_k` uses fast Hopper SFU reciprocal and square-root instructions when the group has more than 16 tensors and falls back to exact IEEE math for 16 or fewer tensors, and routes tiny odd-length tensors smaller than 4096 elements to upstream Triton so `tests/gpu/optimizers/test_adamw_bf16_fused.py` passes bit-for-bit.
- Increasing `HOPPER_CHUNK_BUFFER_BYTES` from 512 MiB to 896 MiB to compute `lm_head` weight gradients in one BF16-output GEMM caused cuBLAS to pick a slow `320x64` tile, regressing by 2.5 ms per step compared with two 512 MiB FP32 chunks plus `scale_bf16_f32_k`. We kept 512 MiB.
- Raising the `glu_bwd_flat_bf16_k` persistent grid from 4x to 8x SMs doubled the boundary bias-reduction workspace and regressed backward time from 7.17 ms to 8.08 ms across 5 steps, whereas 8x sped up `glu_fwd_flat_bf16_k` from 4.57 ms to 3.41 ms. We kept 8x on forward and 4x on backward.

## Platforms used

- Modal (`modal`): multi-GPU Hopper execution of official `scripts/benchmarks/reference/compare.py` sweeps for `gpt-oss-20b-sft-ep2` inside the official Halo container image.
- White Circle (`white-circle`): Halo training stack at `db5cca3f2f52`, DeepEP V2 expert-parallel runtime, and the official `compare.py` benchmark and verification harness.

## Result

Verified on `1x H100 80GB` at wave `w29` commit `4c6dddcb` with zero register spills, clean `compute-sanitizer`, 20/20 `test_liger_upstream_delegation` passing, `test_adamw_bf16_fused.py` passing, and all nine torture gates passing. Official paired `2x H100` `compare.py` sweep is pending before setting `final_review: true`.

- `4096x1` with Halo EP grad-clip seam and GC: 34,268.1 to 51,940.0 tok/s, `1.5157x`, peak memory `-1.53 GiB`.
- `4096x1` with Halo EP grad-clip seam and No-GC (`gpt-oss-20b-sft-ep2` mode): 40,906.2 to 51,942.7 tok/s, `1.2698x`, peak memory `-2.85 GiB`.
- `4096x1` GC ablation: 32,672.0 to 47,586.4 tok/s, `1.4565x`.
- `1024x1` GC ablation: 12,456.4 to 19,053.9 tok/s, `1.5296x`.
- `ptx_add_rmsnorm` microbenchmark at `4096x2880`: `3.74x` over eager add plus FP32-cast RMSNorm, bitwise identical residual sum, `dw` relative error `0.0`.
- `adamw_bf16_sr_multi_k` bandwidth: `2,807.5 GB/s` on 265M BF16 parameters, zero diffs out of 23.7M elements on `div2` and `div8`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep2 --point 4096x1
```

Requires `2x H100 80GB` on a single node, taking about 8 minutes per side.

## What it builds on

Built on `whitecircle/halo` at `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, PyTorch, and Hopper FlashAttention-3. Custom kernels are written from scratch in CUDA C++ and inline `sm_90a` PTX. SFT completions-only benchmarking uses `HuggingFaceH4/ultrachat_200k` `train_sft` subset.

## Limits

- The custom `sm_90a` extension targets NVIDIA Hopper GPUs; non-Hopper GPUs and CPUs fall back to native PyTorch and upstream Halo paths.
- Multi-GPU `2x H100` official `compare.py` results will be pasted verbatim into `competition/submission.yaml` before setting `final_review: true`.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
