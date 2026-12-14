# Submission

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category: sft-step-time
- Reference row: gpt-oss-20b-sft-ep2
- Best-use tracks: modal, lovable
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-gpt-oss

## What changed and why

One Hopper CUDA extension (`halo/kernels/gpt_oss_sm90_ptx.py`) compiles 46 `sm_90a` kernels with zero register spills. It replaces the MoE permute, interleaved clamped-SwiGLU, and weighted-unpermute steps for `gpt-oss-20b`. It also provides the active-token cross-entropy head, FP64 gradient-norm reduction, and BF16 AdamW step. `openai/gpt-oss-20b` uses 32 experts with top-4 routing, clamped SwiGLU (`alpha=1.702`, `limit=7.0`), biased attention projections, and learned attention sinks. Keeping `gate_up_proj` in one interleaved SonicMoE tensor avoids splitting gate and up weights whenever the fused GLU path is active.

Inside the MoE GLU and weighted-unpermute kernels, hardware MUFU sigmoid instructions (`ex2.approx.ftz.f32`, `rcp.approx.ftz.f32`) speed up activation math. Streaming L2-bypass loads and stores (`ld.global.cs`, `st.global.cs`) reduce expert activation traffic while backward recomputes gated activations. Model setup packs `q_proj`, `k_proj`, and `v_proj` weights and biases across all 24 layers into `qkv_proj` before FSDP2 with fused RoPE. Active-token cross-entropy guards against sharded `lm_head` DTensors, EP and FSDP gradient-norm reductions share one `all_reduce` on matching process groups, and DeepEP wire padding runs in the Hopper extension.

## Result

On two H200 141GB GPUs in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, `compare.py` on `gpt-oss-20b-sft-ep2` raises geometric-mean throughput across the 7 shared points from `11303.1` to `12887.0` `tokens/s/GPU`. That is a `1.1401x` gain (`+14.01%`), with no points clamped to noise. Each side ran 25 steps with `seed 42`, one discarded warm-up launch, and 3 interleaved repeats against base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` at clean commit `19c171638cf0a966c0bd9a60358633d95c25605f` (`artifacts/gpt_oss_20b_sft_ep2_result.json`):

- `seq 1k, batch 1`: `4291.7` to `5367.7` `tokens/s/GPU`, `1.2507x`, `82.0` vs `81.8` GiB
- `seq 1k, batch 12`: `16117.4` to `18053.8` `tokens/s/GPU`, `1.1201x`, `119.6` vs `100.6` GiB
- `seq 2k, batch 1`: `8145.4` to `9548.9` `tokens/s/GPU`, `1.1723x`, `82.0` vs `81.8` GiB
- `seq 2k, batch 6`: `15898.4` to `17787.3` `tokens/s/GPU`, `1.1188x`, `119.7` vs `100.5` GiB
- `seq 4k, batch 1`: `11982.0` to `13360.1` `tokens/s/GPU`, `1.1150x`, `82.0` vs `81.9` GiB
- `seq 4k, batch 3`: `15634.7` to `17339.5` `tokens/s/GPU`, `1.1090x`, `119.7` vs `100.6` GiB
- `seq 8k, batch 1`: `14047.0` to `15481.1` `tokens/s/GPU`, `1.1021x`, `100.6` vs `88.4` GiB
- `seq 16k, batch 1`: base runs out of memory; head fits at `112.8` GiB and reaches `15522.0` `tokens/s/GPU`

Every check passed on every repeat: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep2 --point 4096x1
```

Two H200 GPUs on one node, 3 minutes from a cold extension cache (`127.0` s measured).

## What it builds on

Halo at commit `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, FlashAttention-3, DeepEP, SonicMoE, Liger-Kernel, and the Random123 Philox generator. Links are in `builds_on`.

## Differences from the base

- Hopper only: the extension compiles for `sm_90a` and runs on compute capability 9.x; every other GPU, Blackwell included, keeps it off, logs once that it is off, and runs Halo's stock paths.
- Interleaved SonicMoE storage and clamped-SwiGLU: on Hopper, `EPGptOssMoELayer` keeps `gate_up_proj` interleaved whenever the fused GLU path is active instead of splitting into `gate_proj_gmm` and `up_proj_gmm`. Backward recomputes gated activations using MUFU sigmoid (`ex2.approx.ftz.f32`, `rcp.approx.ftz.f32`) with streaming `ld.global.cs` and `st.global.cs` memory accesses.
- Attention weights: `q_proj`, `k_proj`, and `v_proj` weights and biases across 24 layers pack into `qkv_proj` before FSDP2 (together with interleaved `gate_up_proj`, reducing parameter tensors from `435` to `291`), with `state_dict` and `load_state_dict` hooks that split and merge keys. Fused RoPE matches Triton's `sm_90` bf16 FMA rounding (`fma.rn.bf16`).
- Cross-entropy: active tokens are compacted asynchronously, logits are scored in chunks without allocating `[B*S, V]`, and `lm_head` gradients accumulate in FP32. Only unsharded `gpt-oss` heads with a vocabulary divisible by 8 take this path; sharded `lm_head` DTensors fall back to Halo's Liger path.
- Gradient norm and AdamW: FP64 multi-tensor gradient norm reuses the `lm_head` norm and merges EP and FSDP `all_reduce` calls when process groups match. BF16 AdamW uses Philox4x32-10 stochastic rounding matching Halo's Triton step bit-for-bit across all 399 scale shapes.
- Backward weight-gradient reductions use `atomicAdd`, so runs are not bitwise deterministic. DeepEP uses 10 SMs when `ep_size` is 2 inside one node.

## Shared components

The stochastic-rounding `AdamWBF16` step and FP64 gradient norm share the optimizer core whose home track is `opt-gemma`. The active-token cross-entropy and QKV/RoPE templates share structure with `opt-hf`. No uniqueness is claimed for those shared routines here. Work specific to `opt-gpt-oss` covers interleaved SonicMoE `gate_up_proj` retention, MUFU clamped-SwiGLU kernels (`alpha=1.702`, `limit=7.0`) with `st.global.cs` L2 bypass, and fused bias gradients. It also covers weighted unpermute, live-sink FA3 rescaling, DeepEP wire-padding helpers, 24-layer biased `qkv_proj` FSDP2 packing, and single-`all_reduce` EP+FSDP gradient clipping.

## Platforms used

- Modal: ran the full 12-point `gpt-oss-20b-sft-ep2` paired `compare.py` sweep (3 repeats) and cold single-point measurement on two H200 GPUs plus the 50-row 1x H100 component ablation in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- Lovable: built and hosts the interactive Halo Track Atlas dashboard at `https://halo-track-atlas.lovable.app/` presenting verified speedups, component ablations, and LoC metrics across all tracks.
- Google Cloud, 1 x H100 80GB: early development runs on a 6-layer `gpt-oss` harness.
- Local Jetson AGX Thor (`sm_110`): offline `sm_90a` `nvcc` compilation, `compute-sanitizer` checks, and 399-shape `AdamWBF16` bit-identity checks.
- Local Mac and Windows workstations: code editing, static checks, and CPU unit tests.

## Limits

The kernels require Hopper (compute capability 9.x); other GPUs, Blackwell included, run Halo's stock paths with no speedup. The extension compiles with `nvcc` on first load, included in the 3-minute cold single-point measurement. The reference row sets `reset_sinks: true`, so attention does not exercise the live-sink path; `seq 32k` exceeds two-H200 memory on both base and head.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
