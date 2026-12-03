# Submission

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Category (optimization tracks): `sft-step-time`
- Reference row (optimization tracks): `mistral-small-4-sft-ep8`
- Dataset: `HuggingFaceH4/ultrachat_200k` (`train_sft`)
- Best-use tracks: `modal`, `white-circle`
- Team lead: `@DevinWatson`
- Branch of the public fork that holds the final code: `work-opt-mistral`

## What changed and why

I replaced the eager PyTorch and Triton hot paths in Mistral Small 4 with a single Hopper `sm_90a` CUDA and inline PTX extension in `halo/kernels/sm90_mistral4_ptx.py`. The extension compiles without `--use_fast_math` and reports 0 bytes of local-memory spills across all compiled kernels.

For multi-head latent attention in `Mistral4Attention.forward`, I fused query, key, and value preparation into `ptx_mistral4_mla_prep_qkv`. It caches `cos`, `sin`, and `k_rot` in shared memory and applies interleaved YARN rotary embeddings and Llama-4 log-scale query scaling. It pads value tensors from 128 to 192 only when asymmetric FlashAttention-3 is unavailable, and fuses the `q_a_proj` and `kv_a_proj_with_mqa` backward pass via `dx.addmm_`.

For normalization and the language-model head, I added persistent `ptx_rmsnorm` and `ptx_fused_add_rmsnorm` kernels with a vectorized `col_reduce_dw_k` backward pass. The fused linear cross-entropy path compacts active labels on a side stream without host synchronization and uses a 1 GiB single-chunk buffer for the 131,072-token vocabulary. It accumulates weight gradients in float32 and computes token accuracy inside the kernel for both `Mistral4ForCausalLM` and `Mistral3ForConditionalGeneration`.

For the mixture-of-experts layers, I wrote warp-per-token fused router softmax and top-k selection, `match.any.sync.b32` counting sort, and vectorized strided GLU kernels that emit activations during backward. I also fused routed-expert unpermute with shared-expert and residual addition. The autograd wrappers drop redundant intermediate saves and overlap DeepEP `EventOverlap` combine communication behind `shared_experts` in forward and behind deferred expert weight-gradient GEMMs in backward.

For gradient reduction and optimization, I merged the FSDP2 and expert float32 all-reduce path and fused deferred expert divisor scaling and gradient clipping into a single persistent `ptx_fused_adamw_step` kernel. That kernel also writes updated `bfloat16` shadow weights in registers for float32 expert parameters. Every `nn.Parameter` keeps its exact base `db5cca3f2f52` name, shape, count, and `state_dict` layout.

For activation memory, I added memory-budgeted selective layer-level checkpoint skipping in `halo/models/gradient_checkpointing.py`. I also added leak-proof `RecomputeScope.slot()` replay with direct FlashAttention-3 backward delegation in `halo/model_loading/liger/fused_modules.py`. Both mechanisms stay inside the available memory budget and fall back to full recomputation on longer sequences.

## Result

On a single H100 80GB SXM5 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, seam benchmark `w31b` at commit `f1be54d6` reached a 1.7250x geometric mean speedup over base `db5cca3f2f52` with full gradient checkpointing, float32 experts, and float32 routing enabled. Peak GPU memory was lower than base on all four benchmark shapes, `compute-sanitizer` reported zero errors, and all parity and determinism checks passed.

| Shape | Speedup over base | Throughput | Peak memory delta |
| --- | --- | --- | --- |
| `1024x1` | `1.8744x` | `21,006 tok/s` | `-0.25 GiB` |
| `4096x1` | `1.7481x` | `53,894 tok/s` | `-1.00 GiB` |
| `4096x2` | `1.6537x` | `68,287 tok/s` | `-0.35 GiB` |
| `8192x1` | `1.6340x` | `63,659 tok/s` | `-0.41 GiB` |

The full 8x H200 `scripts/benchmarks/reference/compare.py` run has not been executed yet; `competition/submission.yaml` remains unchanged until that run finishes.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-sft-ep8 --point 4096x1
```

Run on 8x H100 80GB SXM5 or 8x H200 SXM5 on one node inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`whitehalo==1.3.0`).

## Platforms used

- Modal (`modal`) is the target platform for 8x H200 SXM5 `mistral-small-4-sft-ep8` reference runs and multi-GPU DeepEP validation inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.
- White Circle (`white-circle`) provides the Halo training framework, the Hopper container image, the `compare.py` measurement harness, and the `mistral-small-4-sft-ep8` recipe.
- GCP Vertex AI on a single spot H100 80GB SXM5 was used for kernel development, CUPTI and Nsight Systems profiling, register and spill inspection, `compute-sanitizer`, and parity testing.

## What it builds on

nothing

## Limits

The custom CUDA and inline PTX kernels target NVIDIA Hopper (`sm_90a`) GPUs and fall back to standard PyTorch and Triton implementations on non-Hopper GPUs or CPU hosts. Multi-GPU 8x H200 end-to-end scaling is not yet measured.

## Acknowledgment

- Rules read and accepted by: `@DevinWatson`, 2026-12-01
