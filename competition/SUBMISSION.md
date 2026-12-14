# Qwen3-4B Offline GRPO with Hosted `modal.Sandbox` RLVR

## What we built

We post-trained `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554` on **QwenInvariant-4B**, a deterministic algorithmic data-structure invariant benchmark of `560` train and `240` held-out eval tasks. Every task specifies an exact invariant-maintenance function and grades candidate Python code against `24` deterministic property and counterexample assertions. All training ran with stock Halo `1.3.0` (`whitehalo==1.3.0`, commit `db5cca3f2f529557a50dc9c76d116469dfbbdb32`) and zero edits to `halo/`.

We inspected `scripts/training/grpo/environmental.py` and `halo/environments/sandbox/modal_sandbox.py`. Halo's `ModalSandbox` class targets multi-turn REPL toolsets. For single-turn RLVR code synthesis, we paired stock Halo `scripts/training/grpo/offline.py` with parallel hosted `modal.Sandbox.create(..., block_network=True)` batch verification in `projects/ft_hf/modal_sandbox_grader.py`. Across rollout generation, base evaluation, and 3-arm tuned evaluation, `40` isolated `modal.Sandbox` CPU containers graded `7,360` candidate completions across `1,215.51` CPU-seconds while holding `0` GPU slots.

## Three-arm ablation and 3-seed results

We compared three 2-GPU LoRA training arms on the same `4,480` on-policy rollouts (`41.03%` train pass@1, `63.21%` train pass@8, `361/560` non-degenerate groups, `664` deduplicated verified traces):

| Arm | Method | Train time | Overall 3-seed | `id_inv` | `ood_inv` | `general_anchor` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Base | `Qwen/Qwen3-4B-Instruct-2507` | — | `48.47% ± 1.47%` | `35.00%` | `55.00%` | `75.83%` |
| **Arm A (winner)** | **48-step Offline GRPO (`lr=5e-6`, `kl_beta=0.04`, 0 length penalty)** | **`376.24 s`** | **`50.56% ± 1.88%`** | **`36.94%`** | **`55.42%`** | **`81.67%`** |
| Arm B | 50-step Verified-Trace SFT (`lr=1e-5`) | `163.41 s` | `47.78% ± 2.51%` | `35.56%` | `53.33%` | `73.33%` |
| Arm C | 25-step SFT then 25-step Offline GRPO | `326.98 s` | `46.53% ± 4.11%` | `36.67%` | `52.50%` | `64.17%` |

Arm A beats base on all 3 seeds (`42`: `50.00%` to `52.50%`, `43`: `47.08%` to `50.42%`, `44`: `48.33%` to `48.75%`), raising strict `24/24` pass count from `349/720` to `364/720` (`+2.09` pp, exact two-sided McNemar `n01=33`, `n10=18`, `chi2=3.84`, `p=0.0489`). Paired bootstrap 95% CI is `[-0.14, +4.31]` pp overall and `[+1.67, +10.83]` pp on `general_anchor`. Pure Offline GRPO with KL anchoring preserved general coding accuracy and improved `ood_inv` stability (`SD 3.31%` to `0.72%`), while both SFT arms regressed on `ood_inv` and `general_anchor`.

## Verification, contamination, and reproducibility

- **Security**: `projects/ft_hf/verifier.py` blocks `16/16` red-team sandbox escape and resource-bomb probes via AST allowlisting, `python -I -S`, and `RLIMIT_CPU`/`RLIMIT_AS`/`RLIMIT_FSIZE`. Hosted `modal.Sandbox` execution matches local verification with `0` parity mismatches.
- **Contamination**: `800/800` oracle witnesses passed `24/24` assertions during build and were stripped from released JSONL files. Train-vs-eval overlap is `0` exact duplicates and `0.011236` max 5-gram word Jaccard. Cross-track overlap against all sibling fine-tuning tracks is at most `0.037736`.
- **Single-command reproduction**:
  ```bash
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node=2 \
    scripts/training/grpo/offline.py projects/ft_hf/configs/qwen3_4b_invariant_grpo.yaml \
    --report_to=none
  ```

## Platforms used

- **Modal**: Ran `8` sharded `1x Hopper` `vLLM 0.32.0` rollout containers, `3` parallel `2x Hopper` training arms in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`, `1x Hopper` multi-LoRA 3-seed evaluation, and `40` isolated `block_network=True` `modal.Sandbox` CPU containers grading `7,360` completions (`1,215.51` CPU-seconds, `0` GPU slots). Modal also hosts our scale-to-zero live verifier arena at `https://devinwatson--halo-live-arena.us-east.modal.run`.
- **Lovable**: Hosts the public interactive multi-track portfolio and ablation explorer at `https://halo-track-atlas.lovable.app/`.

## What it builds on

Built on `whitecircle/halo` commit `db5cca3f2f529557a50dc9c76d116469dfbbdb32` (`whitehalo==1.3.0`), `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`, `vllm==0.32.0`, and `modal==1.7.0`.
