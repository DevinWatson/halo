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

We built a clean, upstream-ready, single-`.so` Hopper `sm_90a` PTX extension (`halo/kernels/gpt_oss_sm90_ptx.py`, `+2,169` net `halo/` LoC vs `db5cca3f2f52`, **`0 B` spills / `0` LDL / `0` STL**, `max_regs=80`, `0` float atomics, `0` `compute-sanitizer` hazards, `100%` `torch.equal` deterministic, `fcntl.flock` multi-rank `torchrun`-safe) while reusing Halo's native `F.rms_norm`, zero-sync `sort_routing_by_expert`, atomic-free `gather_reduce_rows`, and `RecomputeScope.slot()`:

1. **Flat Row-Balanced 128-Bit SonicMoE & Async DeepEP `dW` Overlap (`halo/kernels/gpt_oss_sm90_ptx.py`, `halo/distributed/expert_parallel/families/gpt_oss.py`, `halo/distributed/expert_parallel/deepep/backends.py`, `halo/kernels/grouped_mm.py`)**:
   - `SM90EPPermuteGroupedMM` saves compact L2-warm `tokens [T, H]` instead of `4x` permuted `[T*K, H]`.
   - `SM90InterleavedClampedGluDown` and `SM90EPWeightedUnpermute` use flat row-balanced 128-bit `sm_90a` PTX kernels (`glu_fwd_flat_bf16_k`, `glu_bwd_flat_bf16_k`, `weighted_unpermute_bwd_flat_bf16_k` + zero-atomic boundary-only `finalize_dbias_k`) eliminating hot-expert load imbalance (`4.48x–6.75x` faster under 80% single-expert skew).
   - `_ElasticBackend.dispatch_backward_async` (using DeepEP V2 `ElasticBuffer.capture()` + `combine(..., async_with_compute_stream=True)`) paired with autograd-pure `_SM90EPDispatchExpertsFn` overlaps BOTH `dW_down` and `dW_gate_up` grouped GEMMs across all 24 MoE layers behind NVLink combine; `_ElasticBackend._pad` replaces the 2-kernel `copy_ + zero_` wire pad (`2880 -> 3072`) with single-launch 128-bit `pad_last_dim_bf16_k` (`2.03x` faster, bitwise equal).
   - **Packed-Parameter Accounting (`db5cca3f2` optimizer update parity)**: On `db5cca3f2`, `EPGptOssMoELayer._adopt_expert_params` splits HF's interleaved `experts.gate_up_proj [E, H, 2M]` and `gate_up_proj_bias [E, 2M]` into four separate `nn.Parameter`s (`gate_proj_gmm`, `up_proj_gmm`, `gate_proj_bias`, `up_proj_bias`) per MoE layer, and `GptOssAttention` stores `q_proj`/`k_proj`/`v_proj` as 6 separate tensors (`weight` + `bias` each). Keeping the native interleaved MoE layout (`24 layers x (2->1 gate_up_proj + 2->1 gate_up_proj_bias) = 48` fewer handles) and packing `qkv_proj` before FSDP2/optimizer (`24 layers x (3->1 qkv_proj.weight + 3->1 qkv_proj.bias) = 96` fewer handles, with transparent `state_dict`/`load_state_dict` hooks intact) reduces optimizer tensor handles by `144` total while preserving **100% of scalar parameters updated** (exact `step1_grad_norm` match `17.375 == 17.375` at `4096x1`, `0` skipped scalar parameters, full checkpoint compatibility, and intact de-interleaving under `expert_tp_size > 1` / TP / CP / PEFT).
2. **Packed QKV GEMM + Single-Launch BSHD `ptx_qkv_rope_split` & Live-Sink Hopper FA3 (`halo/models/families/gpt_oss.py`, `halo/trainers/parallelism/mode_setup.py`, `halo/models/attention/gpt_oss_sinks.py`)**:
   - Packs `(q_proj, k_proj, v_proj)` into a single `[5120, 2880]` + `bias [5120]` `qkv_proj` before FSDP2/optimizer (guarded off under TP/CP/PEFT, with verified `state_dict`/`load_state_dict` round-trip hooks) feeding single-launch `qkv_rope_split_k` (bitwise `torch.equal` to `split + ptx_rope_qk`, eliminating 48 GEMMs, 48 backward `dX` adds, `V` copies, and `torch.cat`).
   - `forward_with_raw_mask` sets `_halo_packed_varlen=False` when `position_ids` is `None` (eliminating 24× per-step `.item()` host syncs on unpacked SFT batches); exact `(O_sink, LSE_sink)` Hopper FA3 forward/backward wrapper (`v_0 = 0` sink identity) supports dense, packed varlen, and 2D padded batches for live/trainable sinks.
3. **True O(1) Zero-Mutex `_ReplayLease` Selective `RecomputeScope.slot()` Activation Replay (`halo/kernels/gpt_oss_sm90_ptx.py`, `halo/models/families/gpt_oss.py`, `halo/distributed/expert_parallel/families/gpt_oss.py`)**:
   - Uses Halo's existing `RecomputeScope.slot()` (zero edits to `gradient_checkpointing.py` or `args.gradient_checkpointing`) gated by a true O(1) pure-Python `_ReplayLease` byte accountant that queries `torch.cuda.memory_allocated()` **at most once per step** (when `_replay_live_bytes[idx] == 0`, eliminating per-layer C++ allocator mutex locks and 200-key stat dicts) with exact `max(18 GiB, 22% total)` OOM reserve and leak-proof `release()` + `__del__` cleanup.
   - Replays `qkv_proj`/`o_proj`, neutralized & live-sink Hopper FA3 `(out, lse)`, and all 3 SonicMoE stages (`gate_up`, `glu_down`, `unpermute`) on Pass 2 with exact `saved_tensors` parity across both `use_reentrant=True` and `use_reentrant=False` (`51/51` bitwise exact grad tensors, `mem_alloc_calls_step1 = 1`, `live_bytes = 0`, `0.0 MB` leak, zero overhead when GC is off).
4. **Zero-Sync Active-Token Fused Linear CE & Deferred EP Optimizer/Norm Fusions (`halo/kernels/gpt_oss_sm90_ptx.py`, `halo/model_loading/liger/cross_entropy.py`, `halo/optimizers/adamw_bf16.py`, `halo/trainers/parallelism/grad_clipping.py`, `halo/trainers/parallelism/grad_sync.py`)**:
   - Overlapped side-stream deterministic GPU active-label compaction + chunked cuBLAS + in-place base-2 PTX online-softmax CE with in-kernel `token_accuracy` (`loss_diff = 0.0` vs FP32 `F.cross_entropy` at `V = 201,088`).
   - Fuses single-group EP `grad.div_(divisor)` directly into single-launch 128-bit Philox4x32-10 SR `AdamWBF16` (bitwise `torch.equal` for `div_(2)` and `div_(8)`), scales `norm_sq["expert"]` by `1/d^2`, and merges `fsdp_full + expert` into one `AllReduce_f32` with 256-thread FP64 `grad_norm_sq`.

## Platforms used

- **Modal (`modal`)**: Multi-GPU Hopper (`2x H100` / `8x H200`) execution of official `scripts/benchmarks/reference/compare.py` sweeps for `gpt-oss-20b-sft-ep2` and `gpt-oss-20b-embedding-ep8` inside Halo's official container image.
- **White Circle (`white-circle`)**: Halo competition training stack (`db5cca3f2f52`), DeepEP `ElasticBuffer` V2 expert-parallel runtime, official `compare.py` benchmark & verification harness, and Hopper `sm_90a` parity/sidecar gating.

## Result

Verified on `1x H100 80GB` (`w23`, commit `a612fbf3`, **`0 B` spills / `0` LDL / `0` STL**, `max_regs=80`, `compute-sanitizer` CLEAN, `nvml_guard=0x0`, `test_liger_upstream_delegation` `20/20` passed; full multi-GPU `compare.py` sweep pending before `final_review: true`):
- **6-Layer `GptOssForCausalLM` Paired Base-vs-Head Benchmark (`w23`, `a612fbf3`, 4-pt geomean `1.2091x`)**:
  - `4096x1` (GC + O(1) `_ReplayLease`): `32,864.8 -> 43,894.5 tok/s` (**`1.3356x`** vs `base_gc`, `+11.86%` over `head_gc_no_replay`), peak VRAM `29.29 -> 28.65 GiB` (`-0.64 GiB`), exact `step1_grad_norm` `17.375 == 17.375`
  - `1024x1` (GC + O(1) `_ReplayLease`): `12,658.0 -> 16,006.3 tok/s` (**`1.2645x`** vs `base_gc`), peak VRAM `28.08 -> 27.69 GiB` (`-0.39 GiB`)
  - `4096x1` (No-GC, `sft-ep2`/`ep8` mode): `38,334.7 -> 45,037.4 tok/s` (**`1.1748x`**), peak VRAM `30.61 -> 28.78 GiB` (`-1.83 GiB`), exact `step1_grad_norm` `17.375 == 17.375`
  - `1024x1` (No-GC): `16,349.6 -> 17,612.0 tok/s` (**`1.0772x`**), peak VRAM `28.09 -> 27.69 GiB` (`-0.40 GiB`)
- **Kernel & Unit Verification (`w20b`–`w23`)**:
  - `gc_replay_parity`: BOTH `non_reent` and `reent` `51/51` bitwise exact grad tensors (`max_grad_rel_l2 = 0.0`, `loss_exact = true`, `mem_alloc_calls_step1 = 1`, `live_bytes = 0`, `mem_leak_mb = 0.0`)
  - `packed_qkv_rope`: `qkv_rope_split_bitwise_equal = true`, `state_dict_roundtrip_ok = true`, `1.11x` fwd+bwd microbench speedup
  - `async_ep_overlap`: `7/7` bitwise `torch.equal` checks passed; `ce_exact_parity` (`V=201088, H=2880`): `loss_diff = 0.0` at `1k` & `4k`
  - `pad_last_dim_bf16_k` (`2880 -> 3072`): `2.03x` bitwise `torch.equal`; `deferred_ep_div2`/`div8`: bitwise `torch.equal`; `grad_norm_sq` `rel_err = 3.03e-8`
- **1x H100 `gpt-oss-20b` Layer Seam Benchmark (seed `42`, `3` repeats)**:
  - `seq 4k, batch 1`: `54,004.6 -> 65,330.4 tok/s` (`1.2097x`), `-1.31 GiB`
  - `seq 4k, batch 2`: `64,875.5 -> 85,496.1 tok/s` (`1.3178x`), `-7.85 GiB`
  - `seq 4k, batch 4`: `70,730.2 -> 97,316.9 tok/s` (`1.3759x`), `-19.71 GiB`

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep2 --point 4096x1
```

Requires `2x H100 80GB` on a single node (~8 minutes per side).

## What it builds on

Nothing beyond `whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`), PyTorch, and Hopper FlashAttention-3 (`flash_attn_3`). All custom kernels are written from scratch in pure CUDA C++ + inline `sm_90a` PTX. SFT completions-only benchmarking uses `HuggingFaceH4/ultrachat_200k` (`train_sft` subset), matching the `gpt-oss-20b-sft-ep2` reference row.

## Limits

- Custom `sm_90a` PTX extension targets NVIDIA Hopper (`sm_90`); non-Hopper GPUs and CPU cleanly fall back to eager/native paths.
- Multi-GPU `2x H100` / `8x H200` `compare.py` full sweep is pending and will update `result.points` and `artifacts` before setting `final_review: true`.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
