# Submission

## Track

- Track: `opt-gpt-oss`
- Model: `openai/gpt-oss-20b`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `gpt-oss-20b-sft-ep2`
- Best-use tracks: none
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: `work-opt-gpt-oss`

## What changed and why

We built a clean, upstream-ready, single-`.so` Hopper `sm_90a` PTX extension (`halo/kernels/gpt_oss_sm90_ptx.py`, `<= 1,800` net `halo/` LoC, `0 B` spills, `0` float atomics, `0` `compute-sanitizer` hazards, `100%` `torch.equal` deterministic, `fcntl.flock` multi-rank `torchrun`-safe) while reusing Halo's native `F.rms_norm`, zero-sync `sort_routing_by_expert`, and atomic-free `gather_reduce_rows`:
1. **SonicMoE Saved-Tensor Surgery & Fused Bias/GLU/Unpermute (`halo/kernels/gpt_oss_sm90_ptx.py`, `halo/distributed/expert_parallel/families/gpt_oss.py`, `halo/kernels/grouped_mm.py`)**: `SM90EPPermuteGroupedMM` saves compact L2-warm `tokens [T, H]` instead of `4x` permuted `[T*K, H]`; `SM90InterleavedClampedGluDown` fuses expert-grouped register-cached `gate_up_proj_bias`, interleaved clamped-SwiGLU, and `down_proj` grouped GEMM with single-pass `bwd/dBias/glu_recomp` (saving only `gate_up`); `SM90EPWeightedUnpermute` fuses `down_proj_bias` + weighted unpermute with a 384-thread single-pass `bwd/dBias` kernel.
2. **Zero-Sync Active-Token Fused Linear CE (`halo/kernels/gpt_oss_sm90_ptx.py`, `halo/model_loading/liger/cross_entropy.py`)**: Overlapped side-stream deterministic GPU active-label compaction (zero `torch.where` / `nonzero_cuda` main-stream syncs) paired with chunked cuBLAS (`B_tile = 1024`) + in-place base-2 PTX online-softmax CE with in-kernel `token_accuracy`, skipping ignored prompt tokens in the `V = 201,088` `lm_head` GEMM and accumulating `dW` directly in BF16 (saving up to `19.7 GiB` peak VRAM).
3. **Zero-Transpose BSHD PTX RoPE & Exact `(O_sink, LSE_sink)` Live-Sink Hopper FA3 (`halo/models/families/gpt_oss.py`, `halo/models/attention/gpt_oss_sinks.py`)**: Single-launch BSHD Q+K PTX RoPE feeding Hopper FA3 directly without BHSD transposes, plus an exact mathematical `(O_sink, LSE_sink)` Hopper FA3 forward/backward wrapper (`v_0 = 0` sink identity) supporting dense, packed varlen, and 2D padded batches (`_upad_input`/`pad_input`) for live and trainable attention sinks across DPO/SMPO/GRPO/reward rows.

## Result

Measured on `1x H100 80GB` (`gpt-oss-20b-sft-ep2` architecture `H=2880, I=2880, E=32, K=4, V=201088`, seed `42`, `3` repeats, `0 B` spills, `compute-sanitizer` `synccheck`/`racecheck` `0` errors; full `2x H100` `compare.py` sweep pending):
- Headline (`seq 4k, batch 4`): `70,730.2` -> `97,316.9 tok/s` (**`1.3759x`**), peak VRAM `52.02 -> 32.31 GiB` (`-19.71 GiB`)
- `seq 4k, batch 1`: `54,004.6` -> `65,330.4 tok/s` (**`1.2097x`**), peak VRAM `24.61 -> 23.30 GiB` (`-1.31 GiB`)
- `seq 4k, batch 2`: `64,875.5` -> `85,496.1 tok/s` (**`1.3178x`**), peak VRAM `34.86 -> 27.02 GiB` (`-7.85 GiB`)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep2 --point 4096x1
```

Requires `2x H100 80GB` on a single node (~8 minutes per side).

## What it builds on

Nothing beyond Halo (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`), PyTorch, and Hopper FlashAttention-3 (`flash_attn_3`). All custom kernels are written from scratch in pure CUDA C++ + inline `sm_90a` PTX.

## Limits

- Custom `sm_90a` PTX extension targets NVIDIA Hopper (`sm_90`); non-Hopper GPUs and CPU cleanly fall back to eager/native paths.
- Multi-GPU `2x H100` `compare.py` full sweep is in progress and will update `result.points` before setting `final_review: true`.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
