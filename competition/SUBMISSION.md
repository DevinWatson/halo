# Submission

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Best-use tracks: modal, lovable
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-ft-meta

## What we built and why

Engineering systems need structured configurations, schemas, functions and schedules that satisfy coupled arithmetic and relational invariants all at once. Base `meta-models/Muse-Glimmer-30B` reasons clearly in its `to=self` channel yet drops boundary conditions in its final `to=user` output.

We created `Glimmer-SpecVerify` in `projects/ft_meta/` under Apache-2.0 and post-trained `meta-models/Muse-Glimmer-30B` at revision `1297fd7dfeac4598948a5d15886968435c81c2b7` with stock Halo `scripts/training/grpo/offline.py` on four H200 GPUs under FSDP2. The LoRA recipe sets `lora_r: 32`, `lora_alpha: 64`, `loss_type: dapo`, `advantage_method: quantile_norm`, `best_completion_emphasis: auto`, `use_chunked_grpo_logprobs: true` and `kl_beta: 0.04`:

1. `projects/ft_meta/build_dataset.py` synthesizes 640 training specifications and 240 held-out evaluation specifications from constructive witnesses, with `0` exact duplicates and max 5-gram Jaccard `0.0213` recorded in `artifacts/overlap_audit.json`.
2. `projects/ft_meta/verifier.py` grades candidate artifacts deterministically with Python stdlib `ipaddress`, in-memory `sqlite3` with foreign keys enabled, AST-sandboxed Python unit tests, `re.fullmatch`, discrete-time DAG simulation and transitive RBAC closure checks.
3. `projects/ft_meta/generate_rollouts.py` sampled `5120` on-policy rollouts from base `Muse-Glimmer-30B` on vLLM, producing `204` non-degenerate groups recorded in `artifacts/rollout_stats.json`.

## Result

Evaluated across seeds `42, 43, 44` at `temperature 0.2`, `max_tokens 2048` and `reasoning_effort medium`, with per-seed outputs saved in `artifacts/eval_base_3seed.json` and `artifacts/eval_tuned_3seed.json`:

- Overall strict pass rate across all `240` items rose from `81.39%` to `83.75%`, a `+2.36` percentage-point gain.
- In-domain unseen parameterizations across `120` items rose from `73.61%` to `75.83%`, a `+2.22` percentage-point gain.
- Out-of-distribution unseen DAG scheduling and RBAC inheritance families across `80` items rose from `84.58%` to `88.75%`, a `+4.17` percentage-point gain.
- General math and combinatorics anchor accuracy across `40` items moved from `98.33%` to `97.50%`, a `-0.83` percentage-point change.

Across all `720` pooled evaluations, exact recovered pass counts rose from `586/720` to `603/720` overall, from `265/360` to `273/360` on `id_spec`, from `203/240` to `213/240` on `ood_spec`, and moved from `118/120` to `117/120` on `general_anchor`. Sample standard deviations across the three seeds (`ddof=1`) are `1.05%` base vs `2.92%` tuned overall, `2.41%` vs `3.82%` on `id_spec`, and `0.72%` vs `3.31%` on `ood_spec`. Paired seed deltas are positive on all three seeds overall (`+1.25`, `+4.58`, `+1.25` pp; `t_2 = 2.125`, `p = 0.1675`) and on `ood_spec` (`+2.50`, `+7.50`, `+2.50` pp; `t_2 = 2.500`, `p = 0.1296`).

Because `evaluate.py` aggregated split totals without saving item-level pass records, exact Fréchet–Hoeffding bounds over the `720` pooled evaluations give minimal-discordance McNemar `p = 1.5e-5` overall (`p < 0.05` holds up to `c <= 25` regressions) and `p = 0.00195` on `ood_spec` (`c <= 5`). Conservative unpaired Newcombe–Wilson 95% intervals span `[-1.56, +6.28]` pp overall and `[-1.96, +10.31]` pp on `ood_spec`.

## How to reproduce

```bash
# run.command, the fine-tuning run (4x H200 under FSDP2, 15 minutes):
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node=4 scripts/training/grpo/offline.py projects/ft_meta/configs/offline-grpo-muse-glimmer-30b-specverify-lora.yaml --report_to=none

# finetune.eval_command scores the base model, and the adapter when --adapter is passed.
# Optional vLLM server (halo:vllm-0.32.0 on 2x H200); evaluate.py reads VLLM_SERVER_URL automatically:
vllm serve meta-models/Muse-Glimmer-30B --revision 1297fd7dfeac4598948a5d15886968435c81c2b7 --tensor-parallel-size 2 --enable-lora --lora-modules DevinWatson/muse-glimmer-30b-specverify-lora=DevinWatson/muse-glimmer-30b-specverify-lora --reasoning-parser muse_glimmer --chat-template jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja --port 8000

python projects/ft_meta/evaluate.py --model meta-models/Muse-Glimmer-30B --eval-data DevinWatson/muse-glimmer-30b-specverify-eval --seeds 42,43,44 --output /tmp/glimmer_specverify_base.json
python projects/ft_meta/evaluate.py --model meta-models/Muse-Glimmer-30B --adapter DevinWatson/muse-glimmer-30b-specverify-lora --eval-data DevinWatson/muse-glimmer-30b-specverify-eval --seeds 42,43,44 --output /tmp/glimmer_specverify_tuned.json
```

## What it builds on

Halo at `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and `meta-models/Muse-Glimmer-30B` under Apache-2.0. No core Halo files are modified on this branch.

## Platforms used

- Modal ran `2x H200` vLLM base evaluation and 5,120 rollout generations in `halo:vllm-0.32.0`, `4x H200` FSDP2 Offline GRPO LoRA training for `15` minutes in `halo:hopper-1.3.0`, and `2x H200` vLLM tuned LoRA evaluation.
- HuggingFace Hub hosts `DevinWatson/muse-glimmer-30b-specverify-lora`, `DevinWatson/muse-glimmer-30b-specverify-grpo-train`, `DevinWatson/muse-glimmer-30b-specverify-eval` and `https://huggingface.co/spaces/DevinWatson/halo-ft-meta`. The [X post](https://x.com/DevinWatson89/status/2131886109013442640) links to the writeup.
- Local Jetson AGX Thor ran `ruff`, Halo convention suites, `OfflineGRPOConfig` checks and verifier unit tests.
- Lovable hosts the interactive 13-track comparison explorer at https://halo-track-atlas.lovable.app/.

## Limits

Training and evaluation target verifiable text specifications and discrete math anchors; open-ended prose and multimodal image inputs were not trained or measured.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
