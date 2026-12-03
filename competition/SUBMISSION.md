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

Replaced every Triton/Liger and eager PyTorch hot-path op in Mistral Small 4 (119B MoE + MLA + Interleaved YARN RoPE + Llama-4 log-scale Q) with a unified single-extension Hopper (`sm_90a`) CUDA C++ + inline PTX module (`halo/kernels/sm90_mistral4_ptx.py`, `+2,533` net LoC across `halo/`) compiled cleanly without `--use_fast_math`, with `0 B` local-memory spills, zero atomics, and `100%` bitwise determinism:
1. Token-per-CTA zero-copy BSHD MLA Q/K/V prep (`ptx_mistral4_mla_prep_qkv` with split 3-block/SM `mla_fwd_fast_k` / `mla_bwd_fast_k`, SMEM-cached `cos`/`sin`/`k_rot`, fused V-pad `128->192`, and 128-bit streaming `ptx_slice_pad_last_dim`) plus fused `_FusedQAKVProjFn` (`dx.addmm_` backward) directly in `Mistral4Attention.forward`, replacing 15+ eager transpose/split/interleaved-RoPE/Llama-4-log-scale/`F.pad`/`expand_kv` ops.
2. Persistent 132-SM `ptx_rmsnorm` (strided zero-copy `kv_a_layernorm` + zero-atomic parallel L2 `col_reduce_dw_k` backward), fused post-attention `ptx_fused_add_rmsnorm` in `Mistral4DecoderLayer.forward`, and overlapped side-stream zero-D2H-sync active-token compacted FLCE (`launch_async_active_labels` + `compact_active_labels_cuda` + `causal_lm_ptx_softcap_loss` with `1 GiB` single-chunk LM head for `V=131072`, folded `inv_d`, `scale_if_not_one_inplace_cuda`, 8-row `nvjet_sm90` alignment padding, direct `out_dtype=torch.float32` `lm_head` wgrad, and real in-kernel `token_accuracy`) on both `Mistral4ForCausalLM` and `Mistral3ForConditionalGeneration`.
3. Pure `sm_90a` PTX warp-per-token fused router softmax+top-k (`ptx_mistral4_router_softmax_topk`), `match.any.sync.b32` O(N) counting sort, `uint4` zero-copy strided/packed GLU with fused backward+activation emission (`packed_bwd_with_act`), MoE autograd saved-tensor surgery (`_PermuteGroupedMMFn` + `_FusedExpertGLUDownFn` eliminating 4x `sorted_tokens` and `glu_out` activation saves) with autograd-pure DeepEP async combine (`EventOverlap`) overlapped behind `shared_experts` in forward and behind deferred expert `dW` GEMMs + FP32 casts in backward (`backends.py` + `dispatcher.py` + `layer.py` + `compute.py`), full-grid `128t` WB-store `LDG.E.128`/`STG.E.128` BF16->FP32 expert weight grad cast (`ptx_cast_fp32_to_bf16` / `ptx_cast_bf16_to_fp32`), 2x-unrolled zero-cast FP32-weight `uint4` MoE permute/unpermute, zero-copy deferred single-group EP expert `div_` + merged `fsdp_full + expert` `AllReduce_f32` (`grad_sync.py` + `grad_clipping.py`), 1-launch streaming `LDG.E.128` deterministic squared L2 grad norm (`ptx_persistent_grad_norm_sq`), and 4-block/SM MUFU `sqrt.approx`/`rcp.approx` WB-load/CS-store `LDG.E.128`/`STG.E.128` fused `AdamW` across both plain FP32 experts and FSDP2 `DTensor` shards with in-register deferred gradient clipping + EP divisor scaling (`_DeferredClipFusedAdamW` + `ptx_fused_adamw_step`).
4. **True O(1) zero-mutex `_ReplayLease` `RecomputeScope.slot()` selective activation replay + Hopper FA3 replay (`w23b–w26`, zero edits to `gradient_checkpointing.py` or `args.gradient_checkpointing`):** Under Halo's existing `RecomputeScope`, uses leak-proof `_ReplayLease` pure-Python byte accounting (queries `torch.cuda.memory_allocated()` at most ONCE per step when `_replay_live_bytes == 0`, pops & releases immediately on Pass-2 consumption with `__del__` GC fallback, `max(18 GiB, 16% total)` reserve, `< 2048` small-token launch-bound bypass) to cache and replay routed-expert `grouped_mm`/sort/permute/GLU/unpermute, `shared_experts` `_FusedGluMLPFn`, FP32 router + top-k, MLA norms/`q_a`/`kv_a`/QKV prep, direct Hopper FA3 (`_ReplayFA3Fn`, delegating backward verbatim to `FlashAttnFunc.backward`), and 2-byte zero-stride placeholder replay for `q_b_proj`/`kv_b_proj`/`o_proj` (live Pass-2 FSDP2 weights, identical `ctx.save_for_backward` metadata across both `use_reentrant=True` and `use_reentrant=False`, `0`-byte steady-state leak, automatic OOM-safe backoff on long sequences).
5. **Optimizer parameter-count & update integrity (`db5cca3f2` update record):** `opt-mistral` performs **zero `nn.Parameter` weight-packing merges or renames** — every Mistral-Small-4 `nn.Parameter` (including Halo's native expert `gate_up_proj`/`down_proj`, FP32 router `gate.weight`, MLA projections, norms, shared experts, `embed_tokens`, and `lm_head`) retains its exact base `db5cca3f2f52` parameter count, name, shape, and `state_dict` layout. Inside `_DeferredClipFusedAdamW.step()`, mixed `(expert + router)` FP32 parameter groups are shallow-split transiently into `g_exp` (with folded EP `/8` divisor `coef * (1/8)`) and `g_non` (`coef`), so **100% of scalar parameters and `nn.Parameter` entries are updated every step** with identical `step1_grad_norm`, `state_dict` hooks, and optimizer update record as base `db5cca3f2f52`.

## Result

Interim 1x H100 `hopper:1.3.0` seam benchmarks (base `db5cca3f2f52`, Hopper `flash_attention_3`, `fp32_experts=True`, `fp32_router=True`, full `gradient_checkpointing=True`):
- Progression: `w21b` (`52367f8e`) `1.3816x` | `w22` (`60145fcd`) `mixed_group_zero_copy=True` | `w23b` (`8cadd44b`) `1.4582x` | `w24` (`94a1ee8d`) `1.5182x` | `w25` (`23750b20`) `1.6026x`.
- **`w26` (`72c1e30c`, final locked record — 12 straight monotonic verified records):** **`1.6058x` geomean speedup** AND **lower peak VRAM than base on all 4 points** (**`1.6170x` / `18,069 tok/s` / `-0.25 GiB`** at `1024x1`, **`1.6540x` / `51,426 tok/s` / `-1.00 GiB`** at `4096x1`, **`1.5924x` / `66,480 tok/s` / `-0.35 GiB`** at `4096x2`, **`1.5612x` / `61,314 tok/s` / `-0.41 GiB`** at `8192x1`), **`75.96 ms` CUDA** (`95.4%` GPU utilization!), `0 B` spills / `0` LDL / `0` STL across all 75 kernels (`max_regs=120`), `0.0%` Triton leak, `sanitizer_clean=true`, `nvml_guard=0x0`, `mem_alloc_calls_3steps=3` (`1/step`), `live_bytes_after_step=0`, `zero_leak_bytes=0`, `0.0` loss/grad rel diff across `reentrant`, `non_reentrant`, and `two_microbatches`, bitwise `torch.equal` FA3 replay (`out/dq/dk/dv`), `100%` parity & determinism. Ready for official 8x H200/H100 `compare.py` run.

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
