# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Category (optimization tracks): `other` (SMPO step-time; also verified on `sft-step-time`)
- Reference row (optimization tracks): `nemotron-3.5-lightning-smpo-ep8` (also measured `nemotron-3.5-lightning-sft-ep8`)
- Best-use tracks: `modal`, `white-circle`
- Team lead: `@DevinWatson`
- Branch of the public fork that holds the final code: `work-opt-nemotron`

## What changed and why

Replaced Halo's eager FP32 Mamba-2 chunk scan (`torch.einsum`), unfused `causal_conv1d`, unfused grouped `NemotronHRMSNormGated`, unfused `ReLU²` MLP/MoE activation, Triton MoE routing/permute/unpermute kernels, Triton cross-entropy, full-logit SMPO log-prob materialization, per-tensor Triton `AdamWBF16` (~550 launches/step), and multi-launch `torch._foreach_norm` gradient clipping with a zero-dependency Hopper (`sm_90a`) raw CUDA C++ + inline PTX engine (`halo/kernels/nemotron_sm90_ptx_ssd.py`) compiled via PyTorch `load_inline`. Key optimizations include `wgmma.mma_async` (`m64n64k16`) BF16 Mamba-2 SSD forward/backward with exact zero-cancellation `ddA_cs` and exact zero-decay/zero-state block skipping, 2-stage `cp.async` pipelines, shift-register `causal_conv1d + SiLU` with fused 2D `attention_mask` masking (unlocking `sm90_fused_mamba2_core` across all 23 Mamba-2 layers on padded SMPO/DPO batches as well as packed SFT), 2-warp `uint4` `g512` & persistent 132-SM `NemotronHRMSNormGated`, O(1) zero-mutex `_ReplayLease` HBM-headroom-gated (`18 GiB` free floor, 1 `memory_allocated()` query/step) `RecomputeScope.slot()` selective replay across all 52 decoder layers — 23 Mamba-2 (`in_proj`/`core`/`out_proj`), 23 `NemotronHMLP` (`shared_experts`), 23 EP8 MoE (`fc1`/`fc2`/`bwd_cache`), and 6 `NemotronHAttention` layers (`q/k/v/o_proj` + direct Hopper FA3 forward `(out, lse)` replay skipping Pass-2 `FlashAttnFwdSm90` across dense, packed varlen, and padded 2D `attention_mask` inputs, zero edits to `gradient_checkpointing.py`) — BF16-to-FP32 PTX MoE router linear and fused exact-sigmoid+bias+top-k+renorm, atomic-free PTX MoE route counting sort + gather-permute + fused weighted-unpermute-add-residual, autograd-pure DeepEP `ElasticBuffer` comm-stream overlap (`combine_forward_async` overlapping `shared_experts` forward + `dispatch_backward_async` overlapping both `dW_down` and `dW_up` `F.grouped_mm` across all 23 MoE layers even under `CUDA_DEVICE_MAX_CONNECTIONS=1`), zero-sync 8-row-aligned chunked PTX softcap cross-entropy returning exact `token_accuracy`, active-token chunked PTX SMPO log-probs with zero-copy `w.mean(dim=0, dtype=torch.float32)` (`4.913x` speedup, `-7.55 GiB` VRAM at `8x2k`), single-launch streaming `ld.global.cs`/`st.global.cs` Philox-4x32-10 `AdamWBF16` with folded single-group EP `div_(8)` (`10.520x` speedup, bitwise `0.0` diff), single-launch `LDG.E.128` 2-stage deterministic `sm90_grad_norm_sq` with merged `fsdp_full+expert` `AllReduce_f32` (`8.587x` speedup), and Hopper `FA3` unlock for padded Nemotron-H rows (DPO/SMPO). All kernels compile with `0 B` spills (`0` LDL / `0` STL), `0` atomics (`100%` bitwise `torch.equal` determinism), no `--use_fast_math`, and exact gradient-checkpointing parity.

- **Parameter-count & optimizer update accounting:** `opt-nemotron` performs **zero weight/parameter packing** — `100%` of upstream `nn.Parameter` tensors, shapes, names, and `state_dict` hooks are preserved 1:1 against `db5cca3f2f52` (exact parameter-count match in `db5cca3f2`'s optimizer update record). Our single-launch `sm90_adamw_bf16_multi_kernel` updates `100%` of scalar parameters with bitwise `torch.equal` `0.0` diff and matching `step1_grad_norm`.

## Result

Official 8x NVIDIA Hopper (`hopper:1.3.0`) paired `compare.py` on **`nemotron-3.5-lightning-smpo-ep8 --points all --repeats 3`** (`100` steps, `points_complete: true`, `Not measured: none`, base `37fee13fca39a47b7ee4d3b357ec468f66b514ff` vs head `2962937c`, unmodified artifact at `artifacts/nemotron_smpo_ep8_result.json`):
- `seq 4k, batch 4` (`1 of 1 points`): **`1,453.7 -> 2,583.9 tok/s/GPU` (`1.778x`, `+77.8%`)**, ALL checks PASS (`finite_loss ok, batch_digests ok, order ok, data ok, signals ok`), peak allocated GiB `75.3 -> 76.6`, `0 B` spills / `0` LDL / `0` STL across all `55` kernels (`120` WGMMA, `224` `cp.async`), `compute-sanitizer` (`memcheck`/`initcheck`/`synccheck`/`racecheck`) 4/4 CLEAN, `host_syncs=0`, NVML `1975.6 MHz · 445.1 W (63.6% TDP) · 98.5% util · throttled=false`.

Official 8x NVIDIA H100 (`hopper:1.3.0`) paired `compare.py` on **`nemotron-3.5-lightning-sft-ep8 --point 4096x1 --repeats 3`** (`base=db5cca3f2f52` vs head `c89d1702`, `7/7` official checks PASS):
- `4096x1`: **`5,629.9 -> 9,385.6 tok/s/GPU` (`1.667x`, `+66.7%`, `75.1K tok/s` node-wide)**, VRAM `36.3 -> 35.9 GiB/GPU` (`-0.4 GiB/GPU`), `finite_loss ok, batch_digests ok, order ok, data ok, step1_loss ok, loss_band ok, loss_mean ok` (`pass: true`), `0 B` spills / `0` LDL / `0` STL (`55` kernels), `4/4` `compute-sanitizer` CLEAN (`memcheck`/`initcheck`/`synccheck`/`racecheck`), `1979.3 MHz · 380.7 W · throttled=false`.

Paired 1x H100 (`hopper:1.3.0`) component seam benchmark (`w21b`, `af1a32ac` vs base `db5cca3f2f52`):
- `4096x1` packed (52-layer exact-shape Lightning projection with real Hopper FA3): **`7,384.1 -> 20,904.6 tok/s` (`2.831x`, `+183.1%`, `-1.22 GiB` VRAM)**, Mamba-2 **`4.957x`**, MoE **`1.186x`**, FA3 Attn **`1.065x`**, CE Head **`7.044x`**.
- `8192x1` packed: **`8,091.9 -> 21,978.3 tok/s` (`2.716x`, `+171.6%`, `-2.22 GiB` VRAM)**, Mamba-2 **`5.005x`**, FA3 Attn **`1.205x`** (`7.241 -> 6.007 ms`, `-17.0%`).
- SMPO active-token head `8x2048`: `104.36 -> 21.24 ms` (**`4.913x`**, `-7.55 GiB` VRAM); 550-tensor `AdamWBF16` + folded EP `div_(8)`: **`10.520x`** (`0.0` bitwise `torch.equal` diff); 550-shard `local_grad_norm_sq`: **`8.587x`**.
- Verification: `W21_FA3_REPLAY_BITWISE_ZERO_LEAK_OK` (`dense + packed_varlen + padded_2d`, `fa3_fwd` 2->1 skip, bitwise `torch.equal`, 0-byte steady-state leak, 0 live lease bytes, `reentrant + non_reentrant`), `W19_RECOMPUTE_REPLAY_BITWISE_ZERO_LEAK_BACKOFF_OK` (`mamba + mlp + ep8_moe`), padded `attention_mask` Mamba-2 fused core parity (`right_pad` & `left_pad` `y_rel=0.00000`, `dx_rel=0.00006–0.00007`), async DeepEP `combine_forward_async` + `shared_experts` and `dispatch_backward_async` + deferred `dW` overlaps bitwise `torch.equal`, `12/12` official Mamba mixer tests PASS, `triton_liger_leak_pct=0.0%`, `0 B / 0 LDL / 0 STL` (`55` kernels, `120` WGMMA, `224` `cp.async`, `max_regs=168`), `4/4` `compute-sanitizer` CLEAN.

## Platforms used

- **Modal:** Ran our official multi-GPU `8x H100` (`nemotron-3.5-lightning-sft-ep8`) and `8x H200` (`nemotron-3.5-lightning-smpo-ep8`) single-node paired `compare.py` benchmark runs (`100` steps × `3` interleaved repeats per side + warmup), plus end-to-end 4/4 `compute-sanitizer` (`memcheck`, `initcheck`, `synccheck`, `racecheck`), `cuobjdump` SASS spill audits, and NVML telemetry captures inside the public `hopper:1.3.0` container. Modal enabled fast, reproducible 8-GPU Hopper NVLink execution with cached HuggingFace checkpoints and persistent `--reuse-base` baselines.
- **White Circle (Halo):** Built directly on White Circle's `whitecircle/halo` distributed post-training framework (`base_commit: db5cca3f2f529557a50dc9c76d116469dfbbdb32`), integrating our `sm_90a` PTX kernels cleanly into Halo's `EPNemotronHMoELayer`, `DeepEP` `ElasticBuffer` transport (`backends.py` / `ReplayCombineFunction`), `RecomputeScope` gradient-checkpointing replay, `AdamWBF16` optimizer (`defer_grad_scale`), `SMPOTrainer` (`HiddenStateForwardMixin._chunked_forward_redirection`), and Halo's official `scripts/benchmarks/reference/compare.py` verification harness.

## Datasets and Attribution

- Framework: `whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Reference datasets: `allenai/llama-3.1-tulu-3-8b-preference-mixture` (`nemotron-3.5-lightning-smpo-ep8`), `HuggingFaceH4/ultrachat_200k` (`nemotron-3.5-lightning-sft-ep8`)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-smpo-ep8 --point 4096x4
```

Requires 8x NVIDIA Hopper (H100/H200) GPUs on one node (`hopper:1.3.0` image).

## What it builds on

All Hopper (`sm_90a`) raw CUDA C++ and inline PTX kernels in this submission are 100% original with zero external kernel libraries. Built on top of the upstream `whitecircle/halo` framework (`base_commit: db5cca3f2f529557a50dc9c76d116469dfbbdb32`) and benchmarked using the official competition model `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` and reference datasets `allenai/llama-3.1-tulu-3-8b-preference-mixture` (SMPO) and `HuggingFaceH4/ultrachat_200k` (SFT).

## Limits

Targets NVIDIA Hopper (`sm_90a`) BF16/FP32 training; non-Hopper GPUs (`sm_80`, `sm_100`, `sm_120`) cleanly fall back to stock Halo paths without invoking `nvcc -arch=sm_90a`.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
