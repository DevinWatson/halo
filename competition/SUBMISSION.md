# Submission

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `mistral-small-4-sft-ep8`
- Best-use tracks: `none`
- Team lead: `@DevinWatson`
- Branch of the public fork that holds the final code: `work-opt-mistral`

## What changed and why

Replaced every Triton/Liger and eager PyTorch hot-path op in Mistral Small 4 (119B MoE + MLA + Interleaved YARN RoPE + Llama-4 log-scale Q) with a unified single-extension Hopper (`sm_90a`) CUDA C++ + inline PTX module (`halo/kernels/sm90_mistral4_ptx.py`, `<= 1,800` net LoC across `halo/`) compiled cleanly without `--use_fast_math`, with `0 B` local-memory spills, zero atomics, and `100%` bitwise determinism:
1. Single-launch zero-copy BSHD MLA Q/K/V prep (`ptx_mistral4_mla_prep_qkv`) fused directly into `Mistral4Attention.forward`, replacing 15+ eager transpose/split/interleaved-RoPE/Llama-4-log-scale/`expand_kv` ops.
2. Persistent 132-SM `ptx_rmsnorm` (strided zero-copy `kv_a_layernorm` + single-launch Last-CTA deterministic `dW` reduction), fused post-attention `ptx_fused_add_rmsnorm` in `Mistral4DecoderLayer.forward`, and overlapped side-stream zero-D2H-sync active-token compacted FLCE (`launch_async_active_labels` + `compact_active_labels_cuda` + `causal_lm_ptx_softcap_loss` skipping ignored `-100` SFT prompt tokens with real in-kernel `token_accuracy`) on both `Mistral4ForCausalLM` and `Mistral3ForConditionalGeneration`.
3. Pure `sm_90a` PTX zero-upcast BF16xFP32 router linear (`ptx_bf16_fp32_router_linear`), warp-per-token fused router softmax+top-k (`ptx_mistral4_router_softmax_topk`), `match.any.sync.b32` O(N) counting sort, `uint4` zero-copy strided/packed GLU with fused backward+activation emission (`packed_bwd_with_act`), MoE autograd saved-tensor surgery (`_PermuteGroupedMMFn` + `_FusedExpertGLUDownFn` eliminating 4x `sorted_tokens` and `glu_out` activation saves), zero-cast FP32-weight `uint4` MoE permute/unpermute, and deferred in-register gradient clipping on fused `AdamW` (`_DeferredClipFusedAdamW`) eliminating the separate full-HBM `_foreach_mul_` sweep on FP32 expert gradients.

## Result

Interim 1x H100 `hopper:1.3.0` seam benchmark (`w8`, `ad8e1e2a`): `1.1059x` geomean speedup (`1.1259x` at `4096x2`, `1.1100x` at `8192x1`, `1.0824x` at `4096x1`), `-2.25 GiB` VRAM, `0 B` spills / `0` LDL / `0` STL across all 57 kernels, `sanitizer_clean=true`, `0.0%` Triton leak, `100%` parity & bitwise determinism. Pending final 8x H100 `compare.py` run.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-sft-ep8 --point 4096x1
```

8x H100 80GB SXM5 on one node inside `hopper:1.3.0`.

## What it builds on

nothing

## Limits

Kernels target NVIDIA Hopper (`sm_90a`) GPUs and fall back cleanly to standard PyTorch ops on non-Hopper or CPU hosts.

## Acknowledgment

- Rules read and accepted by: `@DevinWatson`, 2026-12-01
