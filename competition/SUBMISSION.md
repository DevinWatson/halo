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

We replaced all Triton/Liger elementwise, routing, MoE activation, normalization, rotary-embedding, and cross-entropy overhead on `openai/gpt-oss-20b` with pure raw CUDA C++ + inline Hopper PTX (`-gencode=arch=compute_90a,code=sm_90a`) kernels that compile with `0 B` register spills, zero `atomicAdd` instructions, and `100%` 2-run `torch.equal` bitwise determinism. Specifically:
1. **Fused MoE Engine (`halo/kernels/gpt_oss_sm90_ptx_flash.py`, `halo/distributed/expert_parallel/families/gpt_oss.py`)**: 1-warp-per-token PTX TopK+Softmax router, `O(top_k)` warp-match zero-atomic route-permute, expert-grouped register-cached interleaved Clamped-SwiGLU fwd/bwd with fused `dBias` reduction (eliminating `189 MB/layer` HBM re-reads), and single-pass 384-thread weighted-unpermute + fused residual add + `dBias` reduction (eliminating `94.4 MB/layer` HBM re-reads), plus fused 1-CTA-per-layer PTX load-balancing `aux_loss`.
2. **Decoder & Attention Fusions (`halo/models/families/gpt_oss.py`, `halo/kernels/sm90_ptx_norms_and_loss.py`)**: Fused ResidualAdd + PostAttentionRMSNorm (`ptx_fused_add_rmsnorm`), zero-transpose direct BSHD PTX Q+K RoPE feeding Hopper FA3 directly (honoring `reset_sinks: true` and packed varlen `cu_seq_lens_q`), and multi-rank deadlock-free PTX extension pre-warming at model load.
3. **Zero-Sync Active-Token Fused Linear CE (`halo/kernels/sm90_ptx_norms_and_loss.py`, `halo/model_loading/liger/cross_entropy.py`)**: Overlapped side-stream deterministic GPU active-label compaction (zero `torch.where` / `nonzero_cuda` main-stream syncs) paired with chunked cuBLAS + in-place base-2 PTX online-softmax CE with in-kernel `token_accuracy`, skipping ignored prompt tokens in the `V = 201,088` `lm_head` GEMM and accumulating `dW` directly in BF16 (saving up to `19.8 GiB` peak VRAM).

## Result

Measured on `1x H100 80GB` (full 24-layer `GptOssForCausalLM` seam benchmark matching `gpt-oss-20b-sft-ep2` architecture `H=2880, I=2880, E=32, K=4, V=201088`, seed `42`, `3` repeats, `0 B` spills across `279/279` kernels, `100%` `torch.equal` deterministic; pending full `2x H100` `compare.py` sweep):
- Headline (`seq 4k, batch 4`): `70,530.2` -> `96,962.7 tok/s` (**`1.3748x`**), peak VRAM `52.02 -> 32.21 GiB` (`-19.81 GiB`)
- `seq 4k, batch 1`: `53,820.6` -> `65,827.8 tok/s` (**`1.2231x`**), peak VRAM `24.61 -> 23.20 GiB` (`-1.41 GiB`)
- `seq 4k, batch 2`: `65,130.0` -> `86,022.2 tok/s` (**`1.3208x`**), peak VRAM `34.86 -> 26.92 GiB` (`-7.95 GiB`)
- `seq 4k, batch 4`: `70,530.2` -> `96,962.7 tok/s` (**`1.3748x`**), peak VRAM `52.02 -> 32.21 GiB` (`-19.81 GiB`)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure --row gpt-oss-20b-sft-ep2 --points 4096x1,4096xmax --repeats 3
```

Requires `2x H100 80GB` on a single node (~8 minutes per side).

## What it builds on

Nothing beyond Halo (`37fee13fca39a47b7ee4d3b357ec468f66b514ff`), PyTorch, and Hopper FlashAttention-3 (`flash_attn_3`). All custom kernels are written from scratch in pure CUDA C++ + inline `sm_90a` PTX.

## Limits

- Custom `sm_90a` PTX extensions target NVIDIA Hopper (`sm_90`); non-Hopper GPUs cleanly fall back to eager/native paths.
- Zero-transpose direct FA3 path activates when `reset_sinks: true` neutralizes attention sinks (matching `gpt-oss-20b-sft-ep2` and `ep8`); live non-zero sinks fall back cleanly to the sink-aware attention implementation.
- Multi-GPU `2x H100` `compare.py` full 12-point sweep is in progress and will update `result.points` before setting `final_review: true`.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
