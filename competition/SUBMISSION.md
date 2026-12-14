# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3.5-9B
- Category (optimization tracks): other
- Reference row (optimization tracks): qwen3.5-9b-kto-fsdp2
- Best-use tracks: modal, lovable
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-hf

## What changed and why

Stock `qwen3.5-9b-kto-fsdp2` evaluates four full `[B, S, 248320]` vocabulary-head tensors per optimizer step across policy and reference models, hits Halo's PyTorch Hopper workaround for `Qwen3_5GatedDeltaNet` `chunk_bwd_dqkwg`, and routes right-padded 2D attention masks onto dense SDPA instead of Flash SDP.

This branch optimizes Halo's HuggingFace `trl` and `transformers` layers while keeping our dense Qwen3 SFT kernels:

1. FSDP2-safe hidden-state KTO scoring in `halo/trainers/preference/kto.py` runs the backbone through `_chunked_forward_redirection` so FSDP2 root hooks fire on forward and backward, then scores only the completion tokens through Halo's `HeadProjector` (`chunked_head_logprobs`), so no `[B, T, V]` logits tensor is built.
2. Single-pass reference concatenation right-pads the `no_grad` `[completion || KL]` batches to a common width and scores them in one FSDP2 reference forward before the policy pass, removing one full 32-layer FSDP2 all-gather sweep per step and avoiding simultaneous unsharded heads.
3. Hopper `sm_90a` WGMMA `chunk_bwd_dqkwg` (`halo/kernels/sm90_ptx_gated_delta.py`) replaces the PyTorch Hopper fallback on `Qwen3_5GatedDeltaNet`, paired with Flash SDP mask routing on right-padded 2D `Qwen3.5` batches.
4. Dense Qwen3 SM90+ norm, RoPE, SwiGLU and active-token cross-entropy kernels (`halo/models/families/qwen3_sm90_ptx.py` and `halo/kernels/sm90_ptx_norms_and_loss.py`) stay in the branch for single-GPU Qwen3 SFT. The result below does not measure them.

## Result

On eight H200 GPUs in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, `compare.py` on `qwen3.5-9b-kto-fsdp2` raises geometric-mean throughput across the row's fitting points from `2532.9` to `3246.3` `tokens/s/GPU`, a `1.2817` gain or `+28.17%` over 3 interleaved 100-step repeats with `seed 42` against base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` recorded in `artifacts/qwen3_5_9b_kto_fsdp2_result.json`:

- `seq 4k, batch 2` rose from `2448.2` to `3049.0` `tokens/s/GPU`.
- `seq 4k, largest batch that fits (8)` rose from `2620.6` to `3456.5` `tokens/s/GPU`.

Every check passed on every repeat: `finite_loss`, `batch_digests`, `order`, `data` and `signals`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3.5-9b-kto-fsdp2 --point 4096x2
```

Eight H200 GPUs on one node, `9` minutes from a cold scratch root (`489.0` s measured).

## What it builds on

Halo at `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, HuggingFace `transformers` and `trl`, Flash-Linear-Attention, and Random123 Philox4x32-10. Links are in `builds_on`.

## Shared components

`opt-hf` is the home track for the team's dense active-token cross-entropy, RMSNorm and SwiGLU CUDA templates (`halo/kernels/sm90_ptx_norms_and_loss.py`). The `AdamWBF16` step and FP64 gradient norm belong to `opt-gemma`, and no uniqueness is claimed for them here. Specific to `opt-hf` are FSDP2 hidden-state KTO completion scoring, `[completion || KL]` reference concatenation, Hopper WGMMA gated-delta backward, and Qwen3.5 Flash SDP mask routing.

## Differences from the base

- Hidden-state KTO scoring takes the log-probabilities of completion tokens only, through `chunked_head_logprobs`, which matches the full-logits path up to floating-point associativity. This path does not record TRL's `logits/chosen` and `logits/rejected` metrics; the loss and every other metric are unchanged. Quantized or non-`nn.Linear` heads, multimodal batches, tensor or pipeline parallelism, auxiliary losses and encoder-decoder models fall back to Halo's stock KTO path.
- Reference `[completion || KL]` batches are right-padded to the wider of the two widths and run in one concatenated `no_grad` forward, cutting one FSDP2 all-gather pass per step. Batches that carry extra model inputs or `KL_token_type_ids` run two forwards as before.
- On a right-padded `Qwen3.5` text batch under `sdpa`, the full-attention layers get no mask, since plain causal attention is identical at every real query position, so PyTorch can dispatch Flash SDP instead of dense SDPA. The linear-attention layers keep the 2D mask.
- Hopper `sm_90a` WGMMA `chunk_bwd_dqkwg` runs on compute capability 9.0 for bf16 chunk size 64 and head dim 128; Blackwell keeps Flash-Linear-Attention's Triton kernel.
- Single-GPU Qwen3 SFT packs trainable QKV and gate/up projections (`398` to `290` stepped tensors) and runs SM90+ dense kernels. This path is not part of the measured row.

## Limits

The WGMMA gated-delta backward kernel targets Hopper `9.0`, while the dense Qwen3 kernels build for compute capability 9.0 and newer. GPUs below 9.0 use Halo's upstream kernels while retaining the device-agnostic FSDP2 hidden-state KTO and reference-concatenation path.

## Platforms used

- Modal ran the 8-H200 paired `qwen3.5-9b-kto-fsdp2` `compare.py` benchmark and cold single-point measurement, plus 2-H100 kernel checks.
- Local Jetson AGX Thor (`sm_110`) ran 2-rank FSDP2 ZeRO-3 `gloo` unit tests, offline `sm_90a` and `sm_100` `nvcc` builds, and live SM90+ dense kernel checks.
- Lovable hosts the interactive 13-track comparison explorer at https://halo-track-atlas.lovable.app/.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
