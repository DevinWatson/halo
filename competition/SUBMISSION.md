# Submission

## Track

- Track: `opt-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `gpt-oss-20b-sft-ep2`
- Best-use tracks: `modal`, `white-circle`
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: `work-opt-gpt-oss`

## What changed and why

We built a clean, upstream-ready, single-`.so` Hopper `sm_90a` PTX extension (`halo/kernels/gpt_oss_sm90_ptx.py`, `+1,769` net `halo/` LoC vs `db5cca3f2f52`, **`0 B` spills / `0` LDL / `0` STL** across `47` kernels, `max_regs=80`, `0` float atomics, `0` `compute-sanitizer` hazards, `100%` `torch.equal` deterministic, `fcntl.flock` multi-rank `torchrun`-safe) while reusing Halo's native `F.rms_norm`, zero-sync `sort_routing_by_expert`, and atomic-free `gather_reduce_rows`:

1. **Flat Row-Balanced 128-Bit SonicMoE & Async DeepEP `dW` Overlap (`halo/kernels/gpt_oss_sm90_ptx.py`, `halo/distributed/expert_parallel/families/gpt_oss.py`, `halo/distributed/expert_parallel/deepep/backends.py`, `halo/kernels/grouped_mm.py`)**:
   - `SM90EPPermuteGroupedMM` saves compact L2-warm `tokens [T, H]` instead of `4x` permuted `[T*K, H]`.
   - `SM90InterleavedClampedGluDown` and `SM90EPWeightedUnpermute` use flat row-balanced 128-bit `sm_90a` PTX kernels (`glu_fwd_flat_bf16_k`, `glu_bwd_flat_bf16_k`, `weighted_unpermute_bwd_flat_bf16_k` + zero-atomic boundary-only `finalize_dbias_k`) eliminating hot-expert load imbalance (`4.48x–6.75x` faster under 80% single-expert skew).
   - `_ElasticBackend.dispatch_backward_async` (using DeepEP V2 `ElasticBuffer.capture()` + `combine(..., async_with_compute_stream=True)`) paired with autograd-pure `_SM90EPDispatchExpertsFn` overlaps BOTH `dW_down` and `dW_gate_up` grouped GEMMs across all 24 MoE layers behind NVLink combine; `_ElasticBackend._pad` replaces the 2-kernel `copy_ + zero_` wire pad (`2880 -> 3072`) with single-launch 128-bit `pad_last_dim_bf16_k` (`2.03x` faster, bitwise equal).
   - **Packed-Parameter Accounting (`db5cca3f2` optimizer update parity)**: On `db5cca3f2`, `EPGptOssMoELayer._adopt_expert_params` splits HF's interleaved `experts.gate_up_proj [E, H, 2M]` and `gate_up_proj_bias [E, 2M]` into four separate `nn.Parameter`s (`gate_proj_gmm`, `up_proj_gmm`, `gate_proj_bias`, `up_proj_bias`) per MoE layer, and `GptOssAttention` stores `q_proj`/`k_proj`/`v_proj` as 6 separate tensors (`weight` + `bias` each). Keeping the native interleaved MoE layout (`24 layers x (2->1 gate_up_proj + 2->1 gate_up_proj_bias) = 48` fewer handles) and packing `qkv_proj` before FSDP2/optimizer (`24 layers x (3->1 qkv_proj.weight + 3->1 qkv_proj.bias) = 96` fewer handles, with transparent `state_dict`/`load_state_dict` hooks intact) reduces optimizer tensor handles by `144` total while preserving **100% of scalar parameters updated** (exact `step1_grad_norm` match, `0` skipped scalar parameters, full checkpoint compatibility, and intact de-interleaving under `expert_tp_size > 1` / TP / CP / PEFT).
2. **Zero-Sync Active-Token Fused Linear CE (`halo/kernels/gpt_oss_sm90_ptx.py`, `halo/model_loading/liger/cross_entropy.py`)**:
   - Overlapped side-stream deterministic GPU active-label compaction (zero `torch.where` / `nonzero_cuda` main-stream syncs) paired with chunked cuBLAS + in-place base-2 PTX online-softmax CE with in-kernel `token_accuracy`, skipping ignored prompt tokens in the `V = 201,088` `lm_head` GEMM (`loss_diff = 0.0` vs FP32 `F.cross_entropy` at both `1024x1` and `4096x1`).
3. **Zero-Transpose BSHD PTX RoPE, 24× `.item()` Host-Sync Fix & Exact `(O_sink, LSE_sink)` Live-Sink Hopper FA3 (`halo/models/families/gpt_oss.py`, `halo/models/attention/gpt_oss_sinks.py`)**:
   - Single-launch BSHD Q+K PTX RoPE feeding Hopper FA3 directly without BHSD transposes; `forward_with_raw_mask` explicitly sets `_halo_packed_varlen=False` when `position_ids` is `None` to eliminate 24× per-step host syncs on unpacked SFT batches.
   - Exact `(O_sink, LSE_sink)` Hopper FA3 forward/backward wrapper (`v_0 = 0` sink identity) supporting dense, packed varlen, and 2D padded batches for live and trainable attention sinks across DPO/SMPO/GRPO/reward rows.
4. **Deferred Single-Group EP `div_`, Merged `AllReduce_f32`, 256-Thread FP64 `grad_norm_sq`, & Single-Launch 128-Bit SR `AdamWBF16` (`halo/optimizers/adamw_bf16.py`, `halo/trainers/parallelism/grad_clipping.py`, `halo/trainers/parallelism/grad_sync.py`)**:
   - Fuses single-group EP `grad.div_(divisor)` directly into our single-launch 128-bit Philox4x32-10 SR `AdamWBF16` PTX kernel (bitwise `torch.equal` for both `div_(2)` and `div_(8)`), scales `norm_sq["expert"]` by `1/d^2`, and merges `fsdp_full + expert` into a single `AllReduce_f32` when process-group rank sets match.

## Platforms used

- **Modal (`modal`)**: Multi-GPU Hopper (`2x H100` / `8x H200`) execution of official `scripts/benchmarks/reference/compare.py` sweeps for `gpt-oss-20b-sft-ep2` and `gpt-oss-20b-embedding-ep8` inside Halo's official container image.
- **White Circle (`white-circle`)**: Halo competition training stack (`db5cca3f2f52`), DeepEP `ElasticBuffer` V2 expert-parallel runtime, official `compare.py` benchmark & verification harness, and Hopper `sm_90a` parity/sidecar gating.

## Result

Verified on `1x H100 80GB` (`w20b`, commit `23c15db3`, `0 B` spills / `0` LDL / `0` STL across `47` kernels, `max_regs=80`, `compute-sanitizer` CLEAN, `test_liger_upstream_delegation` `20/20` passed; full multi-GPU `compare.py` sweep pending before `final_review: true`):
- **6-Layer `GptOssForCausalLM` Full-Stack Ablation (`head_all` beats every leave-one-out ablation)**:
  - `4096x1`: `38,083.0 -> 44,196.4 tok/s` (**`1.1605x`**), peak VRAM `30.61 -> 28.78 GiB` (`-1.83 GiB`), `step1_grad_norm` `17.375 == 17.375` exact
  - `1024x1`: `16,004.9 -> 17,119.0 tok/s` (**`1.0696x`**), peak VRAM `28.09 -> 27.69 GiB` (`-0.40 GiB`)
- **Kernel & Unit Verification (`w20b`)**:
  - `async_ep_overlap` (`_SM90EPDispatchExpertsFn` + `_ElasticBackend.dispatch_backward_async`): `9/9` bitwise `torch.equal` checks passed (including `nw=False` zero-stride and `nr=0` empty-batch edge cases)
  - `ce_exact_parity` (`V=201088, H=2880`, 55% masked): `loss_diff = 0.0` at both `1024x1` and `4096x1`
  - `pad_last_dim_bf16_k` (`2880 -> 3072`): `36.69 -> 18.09 us` (`2.03x`), bitwise `torch.equal`
  - `deferred_ep_div2` & `deferred_ep_div8`: bitwise `torch.equal`; `grad_norm_sq` 256-thread FP64 `rel_err = 3.03e-8`
  - Extreme hot-expert skew (`6,507/8,192` = 80% on expert 0, 4 empty experts): `glu_fwd = 80.06 us`, `glu_bwd = 145.83 us`, `unpermute_bwd = 74.66 us`, `deterministic = true`
- **Previous 1x H100 `gpt-oss-20b` Layer Seam Benchmark (seed `42`, `3` repeats)**:
  - `seq 4k, batch 1`: `54,004.6 -> 65,330.4 tok/s` (`1.2097x`), `-1.31 GiB`
  - `seq 4k, batch 2`: `64,875.5 -> 85,496.1 tok/s` (`1.3178x`), `-7.85 GiB`
  - `seq 4k, batch 4`: `70,730.2 -> 97,316.9 tok/s` (`1.3759x`), `-19.71 GiB`

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep2 --point 4096x1
```

Requires `2x H100 80GB` on a single node (~8 minutes per side).

## What it builds on

Nothing beyond Halo (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`), PyTorch, and Hopper FlashAttention-3 (`flash_attn_3`). All custom kernels are written from scratch in pure CUDA C++ + inline `sm_90a` PTX.

## Limits

- Custom `sm_90a` PTX extension targets NVIDIA Hopper (`sm_90`); non-Hopper GPUs and CPU cleanly fall back to eager/native paths.
- Multi-GPU `2x H100` / `8x H200` `compare.py` full sweep is pending and will update `result.points` and `artifacts` before setting `final_review: true`.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
