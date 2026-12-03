# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category: `other` (SMPO step time, also measured on `sft-step-time`)
- Reference row: `nemotron-3.5-lightning-smpo-ep8` (also measured `nemotron-3.5-lightning-sft-ep8`)
- Best-use tracks: `modal`, `white-circle`
- Team lead: `@DevinWatson`
- Branch of the public fork that holds the final code: `work-opt-nemotron`

## What changed and why

Nemotron-3.5-Lightning spends most of its baseline step time in eager FP32 Mamba-2 chunk scans, unfused causal convolutions, unfused grouped gated RMSNorms, Triton MoE routing and permutation kernels, full-logit cross-entropy materialization, and per-parameter Triton optimizer launches. We replaced those paths on Hopper GPUs with a raw CUDA C++ and inline PTX module in `halo/kernels/nemotron_sm90_ptx_ssd.py`, compiled through `torch.utils.cpp_extension.load_inline` with `-gencode=arch=compute_90a,code=sm_90a` and zero external kernel dependencies.

The Mamba-2 core uses `wgmma.mma_async` (`m64n64k16`) BF16 chunk scans with 2-stage `cp.async` pipelines, shift-register `causal_conv1d` plus SiLU with fused 2D padding masks, and a 2-warp `uint4` grouped gated RMSNorm for `group_size == 512`. Non-512 group sizes and unaligned channel counts fall back to the upstream PyTorch path so synthetic unit-test shapes continue to pass without dead scalar kernels in the cubin.

For gradient checkpointing, `halo/models/gradient_checkpointing.py` adds memory-budgeted selective layer skipping with an `18 GiB` free-memory floor, amortized to one `memory_allocated` check every four layers. When a layer does checkpoint, `RecomputeScope.slot` caches forward activations under an O(1) lease across Mamba-2, MLP, MoE, and FlashAttention-3 forward outputs so backward skips Pass-2 recomputation while staying leak-free.

The MoE and preference-head paths eliminate intermediate copies and host stalls. `EPNemotronHMoELayer` overlaps both `combine_forward_async` and `combine_backward_async` behind shared-expert work on `CUDA_DEVICE_MAX_CONNECTIONS=1`. The cross-entropy head pads active token counts to 64 rows for WGMMA alignment, folds the loss denominator into the row-scale register path inside the CE kernel to skip the 704 MB `grad_w` scaling pass when `grad_loss == 1.0`, and uses in-place BF16 `addmm_` for 4 or fewer chunks while keeping FP32 weight-gradient accumulation above 4 chunks. `SMPOTrainer` hoists `w.mean(dim=0, dtype=torch.float32)` out of its chunk loop.

In `halo/optimizers/adamw_bf16.py`, parameters with `numel >= 4096` and `numel % 4 == 0` run in a single-launch streaming `uint4` Philox-4x32-10 kernel with Hopper fast-SFU math when more than 16 tensors are stepped. Smaller or odd-sized parameters route to upstream Triton with Hopper `(9, 0)` multi-tensor batching enabled at up to 256 tensors per launch, and parameter-index lookups and step hyperparameters are cached per group. Zero parameter packing is used, so every `nn.Parameter` name, shape, and `state_dict` entry matches `db5cca3f2f52` one-to-one.

Two design attempts did not hold up and were reverted or revised. Gating PTX `AdamWBF16` only on `numel % 8 == 0` routed 190 odd-sized parameters to single-tensor Triton launches on Hopper and cut `opt_550` speedup from `10.87x` to `2.12x` until `(9, 0)` multi-tensor batching and the `numel >= 4096` threshold were combined. Disabling FMA contraction on `p * wd_f - update` inside the PTX optimizer kernel also introduced a 1-ULP mismatch against Triton's per-parameter kernel on `test_adamw_bf16_fused.py`, so the standard FMA form was restored.

## Result

Official 8x NVIDIA H200 paired `compare.py` on `nemotron-3.5-lightning-smpo-ep8 --points all --repeats 3` reached `2,583.9 tok/s/GPU` from a `1,453.7 tok/s/GPU` baseline, a `1.778x` gain over 100 steps at sequence length 4096 and batch size 4. All official checks passed with `0 B` spills across 55 kernels, 4 of 4 `compute-sanitizer` checks clean, zero host syncs, and NVML telemetry at `1975.6 MHz`, `445.1 W`, `98.5%` utilization, and no throttling. The unmodified artifact is stored at `artifacts/nemotron_smpo_ep8_result.json` against base `37fee13fca39a47b7ee4d3b357ec468f66b514ff` and head `2962937c`.

Official 8x NVIDIA H100 paired `compare.py` on `nemotron-3.5-lightning-sft-ep8 --point 4096x1 --repeats 3` reached `9,385.6 tok/s/GPU` from `5,629.9 tok/s/GPU`, a `1.667x` gain against `db5cca3f2f52` with head `c89d1702`. Peak memory fell from `36.3` to `35.9 GiB/GPU`, and all seven official equivalence checks passed.

Paired 1x H100 component seam measurements on `w26` (`252977e4` against `db5cca3f2f52`) reached `22,194 tok/s` at `4096x1` packed, a `2.9749x` gain with `-1.22 GiB` lower memory, and `22,841 tok/s` at `8192x1` packed, a `2.8066x` gain with `-2.22 GiB` lower memory. The active-token SMPO head at `8x2048` ran `4.9718x` faster with `-7.55 GiB` lower memory, and the 550-tensor `AdamWBF16` benchmark ran `9.064x` faster while passing all 4 single-GPU bitwise checks in `test_adamw_bf16_fused.py`. SASS auditing confirmed `0 B` spills, `0` LDL, `0` STL, `120` WGMMA instructions, and `224` `cp.async` instructions, with `compute-sanitizer` clean.

## Platforms used

Modal ran the 8x H100 and 8x H200 single-node paired `compare.py` runs inside the public `hopper:1.3.0` container, along with `compute-sanitizer`, `cuobjdump`, and NVML captures.

White Circle Halo provided the `whitecircle/halo` distributed post-training framework at `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, including `EPNemotronHMoELayer`, `DeepEP` `ElasticBuffer` communication, `RecomputeScope`, `AdamWBF16`, `SMPOTrainer`, and the `scripts/benchmarks/reference/compare.py` verification harness.

## Datasets and attribution

- Framework: `whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Reference datasets: `allenai/llama-3.1-tulu-3-8b-preference-mixture` (`nemotron-3.5-lightning-smpo-ep8`) and `HuggingFaceH4/ultrachat_200k` (`nemotron-3.5-lightning-sft-ep8`)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-smpo-ep8 --point 4096x4
```

This requires 8 NVIDIA Hopper GPUs on one node running the `hopper:1.3.0` image.

## What it builds on

All Hopper CUDA C++ and inline PTX kernels in `halo/kernels/nemotron_sm90_ptx_ssd.py` are original and use no external kernel libraries. The submission builds on `whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`) and uses `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, `allenai/llama-3.1-tulu-3-8b-preference-mixture`, and `HuggingFaceH4/ultrachat_200k`.

## Limits

The custom PTX kernels target NVIDIA Hopper (`sm_90a`) BF16 and FP32 training. Non-Hopper GPUs (`sm_80`, `sm_100`, `sm_120`) fall back to stock Halo paths without invoking `nvcc -arch=sm_90a`.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
