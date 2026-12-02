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

Replaced every Triton/Liger and eager PyTorch hot-path op in Mistral Small 4 (119B MoE + MLA + Interleaved YARN RoPE + Llama-4 log-scale Q) with a unified single-extension Hopper (`sm_90a`) CUDA C++ + inline PTX module (`halo/kernels/sm90_mistral4_ptx.py`, `+1,776` net LoC across `halo/`) compiled cleanly without `--use_fast_math`, with `0 B` local-memory spills, zero atomics, and `100%` bitwise determinism:
1. Token-per-CTA zero-copy BSHD MLA Q/K/V prep (`ptx_mistral4_mla_prep_qkv` with split 3-block/SM `mla_fwd_fast_k` / `mla_bwd_fast_k`, SMEM-cached `cos`/`sin`/`k_rot`, fused V-pad `128->192`, and 128-bit streaming `ptx_slice_pad_last_dim`) fused directly into `Mistral4Attention.forward`, replacing 15+ eager transpose/split/interleaved-RoPE/Llama-4-log-scale/`F.pad`/`expand_kv` ops.
2. Persistent 132-SM `ptx_rmsnorm` (strided zero-copy `kv_a_layernorm` + zero-atomic parallel L2 `col_reduce_dw_k` backward), fused post-attention `ptx_fused_add_rmsnorm` in `Mistral4DecoderLayer.forward`, and overlapped side-stream zero-D2H-sync active-token compacted FLCE (`launch_async_active_labels` + `compact_active_labels_cuda` + `causal_lm_ptx_softcap_loss` with `1 GiB` single-chunk LM head for `V=131072`, folded `inv_d`, `scale_if_not_one_inplace_cuda`, 8-row `nvjet_sm90` alignment padding, direct `out_dtype=torch.float32` `lm_head` wgrad, and real in-kernel `token_accuracy`) on both `Mistral4ForCausalLM` and `Mistral3ForConditionalGeneration`.
3. Pure `sm_90a` PTX warp-per-token fused router softmax+top-k (`ptx_mistral4_router_softmax_topk`), `match.any.sync.b32` O(N) counting sort, `uint4` zero-copy strided/packed GLU with fused backward+activation emission (`packed_bwd_with_act`), MoE autograd saved-tensor surgery (`_PermuteGroupedMMFn` + `_FusedExpertGLUDownFn` eliminating 4x `sorted_tokens` and `glu_out` activation saves) with autograd-pure DeepEP async combine (`EventOverlap`) overlapped behind `shared_experts` in forward and behind deferred expert `dW` GEMMs + FP32 casts in backward (`backends.py` + `dispatcher.py` + `layer.py` + `compute.py`), full-grid `128t` WB-store `LDG.E.128`/`STG.E.128` BF16->FP32 expert weight grad cast (`ptx_cast_fp32_to_bf16` / `ptx_cast_bf16_to_fp32`), 2x-unrolled zero-cast FP32-weight `uint4` MoE permute/unpermute, zero-copy deferred single-group EP expert `div_` + merged `fsdp_full + expert` `AllReduce_f32` (`grad_sync.py` + `grad_clipping.py`), 1-launch streaming `LDG.E.128` deterministic squared L2 grad norm (`ptx_persistent_grad_norm_sq`), and 4-block/SM MUFU `sqrt.approx`/`rcp.approx` WB-load/CS-store `LDG.E.128`/`STG.E.128` fused `AdamW` across both plain FP32 experts and FSDP2 `DTensor` shards with in-register deferred gradient clipping + EP divisor scaling (`_DeferredClipFusedAdamW` + `ptx_fused_adamw_step`).
4. **Optimizer parameter-count & update integrity (`db5cca3f2` update record):** `opt-mistral` performs **zero `nn.Parameter` weight-packing merges or renames** — every Mistral-Small-4 `nn.Parameter` (including Halo's native expert `gate_up_proj`/`down_proj`, FP32 router `gate.weight`, MLA projections, norms, shared experts, `embed_tokens`, and `lm_head`) retains its exact base `db5cca3f2f52` parameter count, name, shape, and `state_dict` layout. Inside `_DeferredClipFusedAdamW.step()`, mixed `(expert + router)` FP32 parameter groups are shallow-split transiently into `g_exp` (with folded EP `/8` divisor `coef * (1/8)`) and `g_non` (`coef`), so **100% of scalar parameters and `nn.Parameter` entries are updated every step** with identical `step1_grad_norm`, `state_dict` hooks, and optimizer update record as base `db5cca3f2f52`.

## Result

Interim 1x H100 `hopper:1.3.0` seam benchmarks (base `db5cca3f2f52`, Hopper `flash_attention_3`, `fp32_experts=True`, `fp32_router=True`, full `gradient_checkpointing=True`):
- `w21b` (`52367f8e`): `1.3816x` geomean speedup (`1.5194x` at `1024x1`, `1.3863x` at `4096x1`, `1.3307x` / `55,131 tok/s` at `4096x2`, `1.2999x` at `8192x1`), `-2.18 GiB` VRAM, `90.30 ms` CUDA, `0 B` spills / `0` LDL / `0` STL across all 75 kernels (`max_regs=120`), `sanitizer_clean=true`, `0.0%` Triton leak, `100%` parity & bitwise determinism.
- `w22` (`60145fcd`): verified `mixed_group_zero_copy=True` for shared FP32 expert+router param groups + new `1024x1` `17,182.3 tok/s` (`1.4728x`) high, `42,799 tok/s` (`1.3735x`) at `4096x1`, `54,710 tok/s` (`1.3272x`) at `4096x2`, `50,050 tok/s` (`1.2922x`) at `8192x1`, `4/4` parity+det PASS, `0 B` spills / `0` LDL / `0` STL across 75 kernels (`max_regs=120`), `0.0%` Triton leak, `sanitizer_clean=true`. Pending official 8x H200/H100 `compare.py` run.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-sft-ep8 --point 4096x1
```

8x H100 80GB SXM5 (or 8x H200 SXM5) on one node inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`whitehalo==1.3.0`).

## Platforms used

- **Modal (`modal`):** Target platform for full-scale 8x H200 SXM5 (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`) `mistral-small-4-sft-ep8` (`mistralai/Mistral-Small-4-119B-2603`, `EP=8`, DeepEP NVLink) official `compare.py` runs and multi-GPU end-to-end validation.
- **White Circle (`white-circle`):** White Circle Halo (`whitehalo==1.3.0`) training framework, `public.ecr.aws/whitecircle/halo:hopper-1.3.0` container image, `scripts/benchmarks/reference/compare.py` measurement/judging harness, and the `mistral-small-4-sft-ep8` reference benchmark recipe.
- **GCP Vertex AI (Spot 1x H100 80GB SXM5):** Used for fast inner-loop Hopper (`sm_90a`) PTX kernel benchmarking, CUPTI profiling, register/spill (`ptxas` / `nvdisasm`) verification, `compute-sanitizer`, and parity/determinism seam testing inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`.

## What it builds on

nothing

## Limits

Kernels target NVIDIA Hopper (`sm_90a`) GPUs and fall back cleanly to standard PyTorch ops on non-Hopper or CPU hosts.

## Acknowledgment

- Rules read and accepted by: `@DevinWatson`, 2026-12-01
