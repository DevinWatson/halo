# Submission

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category: sft-step-time
- Reference row: gpt-oss-20b-sft-ep2
- Best-use tracks: modal
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-gpt-oss

## What changed and why

One SM90+ CUDA extension (`halo/kernels/gpt_oss_sm90_ptx.py`) replaces the MoE permute, interleaved SwiGLU and weighted unpermute steps, the active-token cross-entropy head, the FP64 gradient-norm reduction and the BF16 AdamW step for `gpt-oss-20b`. When FlashAttention-3 is available, model setup packs the query, key and value projections (`q_proj`, `k_proj`, `v_proj`) into one `qkv_proj` per attention layer with fused RoPE, merges the FSDP and expert gradient-norm reductions into one `all_reduce` when both share the same process group, and routes DeepEP wire padding through the CUDA extension. The aim is a faster expert-parallel SFT step and lower activation memory on two H200 GPUs.

## Result

On two H200 141GB GPUs in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, `compare.py` on `gpt-oss-20b-sft-ep2` raises geometric-mean throughput across the 7 points both sides fit from `11320.8` to `12100.7` `tokens/s/GPU`, a `1.0689` gain or `+6.89%`, with no points clamped to noise. Each side ran 25 steps with `seed 42`, one discarded warm-up launch and 3 interleaved repeats against base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` (`artifacts/gpt_oss_20b_sft_ep2_result.json`):

- `seq 1k, batch 1`: `4215.8` to `4654.7` `tokens/s/GPU`, `1.1041x`, `82.0` vs `82.0` GiB
- `seq 1k, largest batch that fits (8)`: `15258.7` to `16270.4` `tokens/s/GPU`, `1.0663x`, `100.6` vs `94.5` GiB
- `seq 2k, batch 1`: `8261.7` to `9042.6` `tokens/s/GPU`, `1.0945x`, `82.0` vs `82.0` GiB
- `seq 2k, largest batch that fits (6)`: `16136.0` to `17158.1` `tokens/s/GPU`, `1.0633x`, `119.7` vs `109.0` GiB
- `seq 4k, batch 1`: `12178.4` to `12865.5` `tokens/s/GPU`, `1.0564x`, `82.0` vs `82.0` GiB
- `seq 4k, largest batch that fits (3)`: `15956.8` to `16761.5` `tokens/s/GPU`, `1.0504x`, `119.7` vs `109.0` GiB
- `seq 8k, batch 1` and largest batch `1`: `14300.3` to `14993.2` `tokens/s/GPU`, `1.0485x`, `100.6` vs `94.5` GiB
- `seq 16k, batch 1`: base runs out of memory; head fits at `123.6` GiB and reaches `15018.0` `tokens/s/GPU`

Every check passed on every repeat: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band` and `loss_mean`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep2 --point 4096x1
```

Two H200 GPUs on one node, 3 minutes from a cold extension cache (`131.2` s measured).

## What it builds on

Halo at the base commit, FlashAttention-3, DeepEP, SonicMoE, Liger-Kernel and the Random123 Philox generator. Links are in `builds_on`.

## Differences from the base

- Architecture gate: GPUs below compute capability 9.0 keep the CUDA extension off and run Halo's stock paths; Hopper compiles for `sm_90a` and Blackwell compiles for the active `sm_XY` target.
- AdamW: bf16 tensors of at least 4096 elements or with a size divisible by 8 take the CUDA step; smaller unaligned tensors take Halo's Triton step. The CUDA step uses the same Philox4x32-10 rounding stream, `sqrt.approx.ftz` and `div.full` as Halo's Triton step and matches it bit for bit across all 399 scale shapes.
- Gradient norm: accumulated in FP64 by a multi-tensor CUDA kernel that can reuse the norm of the `lm_head` gradient, and the expert and FSDP norms share one `all_reduce` when their process groups match.
- Cross-entropy: ignored tokens are compacted asynchronously first, active logits are scored in chunks without materializing the full `[B*S, V]` tensor, and the `lm_head` gradient accumulates over chunks in FP32. Only `gpt-oss` with a vocabulary divisible by 8 takes this path.
- Expert weights: on Hopper the expert-parallel layer stores one interleaved `gate_up_proj` instead of separate gate and up tensors and recomputes the gated activation during backward to lower peak memory at high batch and long sequences.
- Attention weights: `q_proj`, `k_proj` and `v_proj` (weights and biases across 24 layers) pack into `qkv_proj` before FSDP2 (`435` to `339` parameter tensors), with `state_dict` and `load_state_dict` hooks that split and merge keys transparently. The fused RoPE kernel matches Triton's `sm_90` bf16 FMA rounding (`fma.rn.bf16`).
- Router, GLU, unpermute, RoPE, RMSNorm and residual-plus-RMSNorm run as fused CUDA kernels, so bf16 rounding can differ in the last bit.
- Float reductions in backward weight-gradient paths use `atomicAdd`, so they are not bitwise deterministic across runs.
- DeepEP uses 10 SMs when `ep_size` is 2 inside one node.

## Shared components

The stochastic-rounding `AdamWBF16` step and FP64 gradient norm share the optimizer core whose home track is `opt-gemma`, while the active-token cross-entropy and QKV/RoPE templates share structure with `opt-hf`. No uniqueness is claimed for those shared routines here. This entry's `gpt-oss` work covers the interleaved clamped-SwiGLU MoE kernels with fused bias gradients, weighted unpermute, live-sink rescaling, DeepEP wire-padding helpers, and single-`all_reduce` EP+FSDP gradient clipping.

## Platforms used

- Modal: ran the full 12-point `gpt-oss-20b-sft-ep2` paired `compare.py` sweep and cold single-point measurement on two H200 GPUs.
- Google Cloud, 1 x H100 80GB: early development runs on a 6-layer `gpt-oss` harness.
- Local Jetson AGX Thor (`sm_110`): offline `sm_90a` and `sm_100` nvcc compilation, `compute-sanitizer` checks, live SM90+ kernel runs and 399-shape `AdamWBF16` bit-identity checks.
- Local Mac and Windows workstations: code editing, static checks and CPU tests.

## Limits

The CUDA extension requires compute capability 9.0 or newer; older GPUs run Halo's stock paths with no speedup, and `qkv_proj` packing activates only when FlashAttention-3 is installed. The extension compiles with `nvcc` on first load, included in the 3-minute cold single-point measurement. The reference row sets `reset_sinks: true`, so attention does not exercise the live-sink path; `seq 32k` exceeds two-H200 memory on both base and head.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
