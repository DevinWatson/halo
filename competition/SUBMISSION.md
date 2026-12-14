# Submission

## Track

- Track: ft-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16, revision `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`
- Best-use tracks: modal, lovable
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-ft-gpt-oss

## What we built and why

Binary wire protocols, saturating fixed-point arithmetic, branchless SWAR bitmasks, and frame CRC codecs fail on a single off-by-one shift, sign-extension mistake, or bit-order flip. Base `unsloth/gpt-oss-20b-BF16` reasons fluently in its Harmony analysis channel yet drops edge-case bit masks, two's-complement clamp boundaries, or LSB/MSB ordering in the final Python function.

We built `SiliconBit-Bench` from scratch in `projects/ft_gpt_oss/` under Apache-2.0. We post-trained `unsloth/gpt-oss-20b-BF16` at revision `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e` with stock Halo `1.3.0` (`whitehalo==1.3.0`) `scripts/training/grpo/offline.py` on four H200 GPUs. On Hopper, `EP=4`, `DP=4`, `attn_implementation: eager`, and `reset_sinks: false` preserve pretrained attention sinks. Each track in our competition portfolio uses a model-native silicon or RLVR architecture tailored to that model's bottlenecks with zero cross-track script copy-paste.

Our LoRA recipe targets non-expert attention projections `q_proj`, `k_proj`, `v_proj`, and `o_proj` with `lora_r: 32`, `lora_alpha: 64`, `loss_type: dapo`, `advantage_method: quantile_norm`, `best_completion_emphasis: auto`, and `use_chunked_grpo_logprobs: true`. Setting `kl_beta: 0.05`, `learning_rate: 3.0e-6`, `max_steps: 24`, and zero length penalty prevents Harmony reasoning collapse on multi-step codecs:

1. `projects/ft_gpt_oss/build_dataset.py` synthesizes `560` training tasks across four in-domain binary families and `240` held-out evaluation tasks: `120` unseen in-domain parameterizations, `80` unseen OOD LEB128/ZigZag and endian bitstream state-machine tasks, and `40` general coding/math anchors. Reference witnesses pass `32/32` vectors at build time and are stripped before export, with `0` exact duplicates and max 5-gram word Jaccard `0.008982` in `artifacts/overlap_audit.json`.
2. `projects/ft_gpt_oss/verifier.py` grades candidate Python functions on `32` deterministic edge-case bit vectors inside an isolated `python -I` subprocess with `RLIMIT_CPU=1s`, `RLIMIT_AS=512MB`, `RLIMIT_FSIZE=0`, and a strict AST and builtin whitelist, blocking `13/13` adversarial sandbox escape tests.
3. `projects/ft_gpt_oss/generate_rollouts.py` sampled `4480` on-policy completions across `560` groups of `8` from base `gpt-oss-20b-BF16` on `vllm==0.32.0`. Rollouts score `1.0` on strict `32/32` pass and `[0, 0.15]` bit-popcount partial credit on failing rollouts with zero length penalty, yielding `347` non-degenerate groups in training.

## Result

Evaluated identically across seeds `42, 43, 44` at `temperature 0.2`, `top_p 0.95`, `max_tokens 2048`, and `reasoning_effort medium` in `halo:vllm-0.32.0`, with per-item outcomes in `artifacts/eval_base_3seed.json` and `artifacts/eval_tuned_3seed.json` and sample SD at `ddof=1`:

- Overall strict `32/32` pass rate across all `240` items and `720` evaluations rose from `60.83%` (`438/720`, SD `0.72%`) to `69.58%` (`501/720`, SD `0.83%`), a `+8.75` percentage-point gain at paired `t = 10.09`, `p = 0.0097` and exact item-level McNemar `n01 = 112`, `n10 = 49`, `p = 7.52e-07`.
- In-domain unseen parameterizations across `120` `id_bit` items rose from `61.94%` to `70.83%`, a `+8.89` percentage-point gain at paired `t = 8.89`, `p = 0.0124` and McNemar `p = 3.78e-04`.
- Out-of-distribution unseen LEB128/ZigZag and endian bitstream state-machine families across `80` `ood_bit` items rose from `46.67%` to `57.08%`, a `+10.42` percentage-point gain at paired `t = 5.74`, `p = 0.0291` and McNemar `p = 4.07e-03`.
- General coding and math anchors across `40` `general_anchor` items rose from `85.83%` to `90.83%`, a `+5.00` percentage-point gain with zero forgetting across all `7/7` benchmark families.

## How to reproduce

```bash
# run.command, the fine-tuning run (4x H200 EP=4 under Halo 1.3.0, 377.61 seconds):
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node=4 scripts/training/grpo/offline.py projects/ft_gpt_oss/configs/gpt_oss_siliconbit_grpo_ep4.yaml --report_to=none

# Optional vLLM 0.32.0 server (1x H200 in halo:vllm-0.32.0); evaluate.py reads VLLM_SERVER_URL:
vllm serve unsloth/gpt-oss-20b-BF16 --revision 5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e --enable-lora --max-lora-rank 64 --lora-modules DevinWatson/gpt-oss-20b-siliconbit-lora=DevinWatson/gpt-oss-20b-siliconbit-lora --reasoning-parser openai_gptoss --chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja --port 8000

python projects/ft_gpt_oss/evaluate.py --model unsloth/gpt-oss-20b-BF16 --revision 5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e --eval-data DevinWatson/gpt-oss-20b-siliconbit-eval --seeds 42,43,44 --reasoning-effort medium --output /tmp/siliconbit_base.json
python projects/ft_gpt_oss/evaluate.py --model unsloth/gpt-oss-20b-BF16 --revision 5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e --adapter DevinWatson/gpt-oss-20b-siliconbit-lora --eval-data DevinWatson/gpt-oss-20b-siliconbit-eval --seeds 42,43,44 --reasoning-effort medium --output /tmp/siliconbit_tuned.json
```

## What it builds on

Built for the White Circle Halo Competition and trained with Halo `1.3.0` (`whitehalo==1.3.0`) at `db5cca3f2f529557a50dc9c76d116469dfbbdb32` on top of `unsloth/gpt-oss-20b-BF16` at `5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e` under Apache-2.0. No core Halo files are modified on this branch.

## Platforms used

- Modal ran `1x H200` vLLM base evaluation and `4480` rollout generations in `halo:vllm-0.32.0`, `4x H200` EP=4 Offline GRPO LoRA training for `377.61` seconds in `halo:hopper-1.3.0`, `1x H200` vLLM tuned LoRA evaluation, and our scale-to-zero live verifier arena at `https://devinwatson--halo-live-arena.us-east.modal.run` backed by network-blocked `modal.Sandbox` execution.
- Lovable at `https://halo-track-atlas.lovable.app/` hosts our public interactive multi-track portfolio and component-ablation explorer with live Modal Sandbox verification.
- HuggingFace Hub hosts `DevinWatson/gpt-oss-20b-siliconbit-lora`, `DevinWatson/gpt-oss-20b-siliconbit-grpo-train`, `DevinWatson/gpt-oss-20b-siliconbit-eval`, and `https://huggingface.co/spaces/DevinWatson/halo-ft-gpt-oss`.
- Local Jetson AGX Thor ran `ruff@0.9.10`, sandbox red-team security tests, contamination audits, and statistical verification.

## Limits

Training and evaluation target deterministic Python implementations of binary wire protocols, bit-manipulation primitives, fixed-point saturating arithmetic, and discrete coding anchors; open-ended prose and multi-file repositories were not trained or measured.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
