# Submission

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): mistral-small-4-sft-ep8
- Best-use tracks: modal
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-mistral

## What changed and why

One Hopper-only CUDA extension, `halo/kernels/sm90_mistral4_ptx.py`, fuses the attention query, key and value preparation, RMSNorm, MoE routing and permutation, GLU and loss steps of Mistral Small 4, to cut launches and memory traffic. The DeepEP combine runs asynchronously behind shared-expert and weight-gradient work.

## Result

No official paired result exists. Unmodified base runs out of memory on `mistral-small-4-sft-ep8` on both 8 H100 and 8 H200, so no paired reference run was made and the manifest's result block is empty. On Hopper H100 in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, `halo/kernels/sm90_mistral4_ptx.py` compiled cleanly at default load paths and passed `ptx_mistral4_mla_prep_qkv` forward/backward and `tests/gpu/optimizers/test_adamw_bf16.py`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-sft-ep8 --point 4096x1
```

It needs 8 GPUs on one node. The target type is H200; nothing was measured on it and the run time is unknown. The team's notes say the base runs out of memory on this row.

## What it builds on

FlashAttention-3 (called directly), DeepEP (the asynchronous combine API) and the Hugging Face Transformers Mistral 4 attention code that the patched forward follows.

## Differences from the base

- Approximate PTX instructions (exp2, log2, tanh, reciprocal, rsqrt) in RMSNorm, softmax, routing, GLU, softcap and the query log-scale: not bit-identical.
- Loss and token accuracy run over unmasked tokens only, with float32 weight-gradient accumulation across chunks; summation order differs.
- One kernel computes the gradient norm, and the expert norm joins the FSDP reduction when the groups match; summation order and collective count differ.
- A layer's activation checkpointing is skipped when allocated memory + 36 x input bytes + max(8 GiB, 15% of GPU memory) is below the GPU total, decided per rank. Memory use is higher than the config says.
- Saved MLA, routing and GLU tensors of a checkpointed layer are replayed, not recomputed, when memory allows.
- Expert float32 weights get a cached bfloat16 copy when 16 GiB stay free (tensors of 1M elements or more).
- Routed, shared-expert and residual sums run in one kernel, rounded to bfloat16 after each add.
- Expert weight gradients run later, behind the combine. FlashAttention-3 gets unpadded 192/128 values when it supports them.
- Size conditions: bfloat16 or float32 CUDA tensors, 16-byte alignment, widths divisible by 8 (4 for float32). The MLA kernel needs bfloat16 and head dimensions up to 128. MoE sorting needs at most 512 local experts and top-k up to 256. Some failures raise.
- The grouped matrix multiply (halo/kernels/grouped_mm.py) saves only the operand each needed gradient uses, not both; this applies on any GPU and model.
- On Hopper, shared Halo modules (MoE permute, GLU, cross-entropy, gradient norm) call this extension for any model.
- The checkpoint skip, the deferred expert weight gradients, the asynchronous DeepEP combine and the merged expert norm are not Hopper-only or Mistral-only; they act on any CUDA GPU and any model that uses expert-parallel recompute scopes.

## Shared components

The gradient-norm, cross-entropy, RMSNorm, SwiGLU and QKV + RoPE kernels in this branch are the team's dense core, submitted in the opt-hf track, and no uniqueness is claimed for them here. The optimizer-step kernel was removed from this branch.

## Platforms used

- Modal: H100 GPUs in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` for `sm_90a` extension compilation, `ptx_mistral4_mla_prep_qkv` forward/backward execution, and `tests/gpu/optimizers/test_adamw_bf16.py`.
- Google Cloud Vertex AI: one spot H100 80GB during initial kernel development and profiling.
- Local Jetson AGX Thor and workstations: offline `sm_90a` nvcc compilation, `compute-sanitizer` checks, editing and CPU tests.

## Limits

The CUDA kernels need Hopper: elsewhere the extension does not load, one INFO line says so, and Halo's own kernels run for those steps. The checkpoint skip, the deferred expert weight gradients and asynchronous combine, the grouped matrix multiply change and the merged expert norm also act on other GPUs and models. The extension compiles and runs on Hopper H100, while an 8-GPU paired `mistral-small-4-sft-ep8` timing could not be run because unmodified base runs out of memory on 8 H200.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
