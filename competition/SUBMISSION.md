# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category: sft-step-time
- Reference row: gemma4-26b-a4b-sft-ep2
- Best-use tracks: modal, lovable
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-gemma

## What changed and why

Two Hopper CUDA extensions (`halo/kernels/gemma4_sm90_ptx_flash.py` and `halo/kernels/sm90_ptx_norms_and_loss.py`) speed up `google/gemma-4-26B-A4B-it` expert-parallel SFT and lower activation memory on two H200 GPUs. Model setup packs `q_proj`, `k_proj` and `v_proj` into `qkv_proj` and dense `gate_proj` and `up_proj` into `gate_up_proj` across all 30 layers, fuses bit-exact BF16 RoPE and zero-copy strided GeGLU, caches plain-causal FlexAttention `BlockMask` structures across steps, merges the FSDP and expert gradient-norm reductions into one `all_reduce`, and routes active-token softcap cross-entropy, MoE gather/GeGLU/unpermute and the BF16 AdamW step through Hopper CUDA kernels. Past 4,096 tokens, head-dimension-512 global layers run on the `sm_90a` WGMMA Flash kernel, head-dimension-256 sliding-window layers run on Hopper FlashAttention-3, and MoE layers switch to backward activation recomputation so 8,192-token training fits in memory.

## Result

On two H200 141GB GPUs in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, `compare.py` on `gemma4-26b-a4b-sft-ep2` raises geometric-mean throughput across the shared points from `5828.6` to `6002.5` `tokens/s/GPU`, a `1.0298` gain or `+2.98%`, with `seq 1k, batch 1` and `seq 2k, batch 1` counted as `1.0` within repeat noise. Each side ran 25 steps with `seed 42`, one discarded warm-up launch and 3 interleaved repeats against base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` (`artifacts/gemma4_26b_a4b_sft_ep2_result.json`):

- `seq 1k, batch 1`: `2935.3` to `2979.3` `tokens/s/GPU`, counted as `1.0` within noise, `101.9` vs `100.5` GiB
- `seq 1k, largest batch that fits (5)`: `7594.8` to `7781.0` `tokens/s/GPU`, `1.0245x`, `126.0` vs `119.6` GiB
- `seq 2k, batch 1`: `5314.0` to `5381.8` `tokens/s/GPU`, counted as `1.0` within noise, `101.9` vs `100.5` GiB
- `seq 2k, largest batch that fits (2)`: `7564.0` to `8125.8` `tokens/s/GPU`, `1.0743x`, `118.1` vs `114.7` GiB
- `seq 4k, batch 1` and largest batch `1`: `7507.5` to `7901.2` `tokens/s/GPU`, `1.0524x`, `121.9` vs `118.5` GiB
- `seq 8k, batch 1`: base runs out of memory; head fits at `127.5` GiB and reaches `10137.5` `tokens/s/GPU`

Every check passed on every repeat: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band` and `loss_mean`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 4096x1
```

Two H200 GPUs on one node, 4 minutes from a cold extension cache (`207.7` s measured).

## What it builds on

Halo at commit `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, PyTorch `2.11.0+cu130`, DeepEP, FlashAttention, SonicMoE and the Random123 Philox generator. Links are in `builds_on`.

## Shared components

This branch is the home track for the team's single-launch Philox4x32-10 stochastic-rounding `AdamWBF16` and multi-tensor FP64 gradient-norm CUDA kernels (`gemma4-26b-a4b-sft-ep2` sets `fp32_experts: false`). The active-token softcap cross-entropy, RMSNorm and strided GLU templates share structure with `opt-hf`. The `global_head_dim=512` WGMMA Flash kernel, `k=v` global `qk` plus sliding `qkv` linear packing and sibling-router GeGLU MoE recompute threshold are specific to Gemma 4.

## Differences from the base

- Hopper only (compute capability 9.x, `sm_90a`): the core, MoE, cross-entropy and `AdamWBF16` extension (`halo/kernels/sm90_ptx_norms_and_loss.py`) and the WGMMA attention extension (`halo/kernels/gemma4_sm90_ptx_flash.py`) build only for `sm_90a`. Every other GPU, Blackwell included, runs Halo's stock paths and logs once that the extension is off.
- Linear packing: `pack_gemma4_linears` merges `q_proj`, `k_proj` and `v_proj` across the 25 sliding layers (`-50` tensors), `q_proj` and `k_proj` across the 5 `k=v` global layers (`-5` tensors), and `gate_proj` and `up_proj` across all 30 dense MLPs (`-30` tensors), lowering the optimizer's parameter tensor count from `627` to `542` while keeping `state_dict` and `load_state_dict` split/merge hooks compatible with upstream checkpoints.
- RoPE: the single-tensor BF16 RoPE kernel rounds intermediate products to BF16 to match PyTorch's `(x * cos) + (rotate_half(x) * sin)` bit for bit.
- Attention: up to 4,096 tokens, global layers keep matmul-global attention and sliding layers keep FlexAttention with cached plain-causal `BlockMask` structures; past 4,096 tokens (`8k`), global layers run on `gemma4_hd512_sm90_ptx` (`sm_90a` WGMMA) and sliding layers run on Hopper FlashAttention-3 or `gemma4_swa256_sm90_ptx`.
- Cross-entropy and GeGLU: the active-token softcap loss and strided GeGLU kernels run in FP32 internally over non-ignored tokens and widths divisible by 8, so bf16 outputs can differ in the last bit.
- Expert parallelism: below 45,056 routed token-expert rows (`1k` to `4k`), MoE layers keep gathered tokens and GeGLU activations for backward; past that threshold (`8k`), backward recomputes them to fit in H200 memory. DeepEP uses its full 22 SMs at EP 2, and asynchronous combine overlap is off.
- Gradient norm and AdamW: gradient norms sum in FP64 with merged FSDP and expert `all_reduce`, and aligned bf16 parameters of at least 4,096 elements step in the CUDA kernel matching Halo's Triton Philox4x32-10 rounding bit for bit across all 399 scale shapes.

## Limits

The CUDA extensions require compute capability 9.x (Hopper) and compile at model load, included in the 4-minute cold measurement. Shapes whose hidden size, expert width or vocabulary is not a multiple of 8 stay on stock PyTorch paths; `seq 16k` and `seq 32k` exceed two-H200 memory without gradient checkpointing.

## Platforms used

- Modal: ran the full 12-point `gemma4-26b-a4b-sft-ep2` paired `compare.py` sweep, 25-step parity checks and cold single-point measurement on two H200 GPUs.
- Google Cloud: single-H100 kernel development runs.
- Local Jetson AGX Thor (`sm_110`): offline `sm_90a` nvcc compilation, 0-ULP BF16 RoPE parity checks, `compute-sanitizer` runs and 399-shape `AdamWBF16` checks.
- Local Mac and Windows workstations: code editing, static checks and CPU tests.
- Lovable: hosts the interactive 13-track comparison explorer at https://halo-track-atlas.lovable.app/.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
