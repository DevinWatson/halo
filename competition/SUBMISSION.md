# GPT-OSS expert-parallel SFT on Hopper

- Track ID: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category: sft-step-time
- Team lead: @DevinWatson
- Planned public branch: work-opt-gpt-oss

## What changed

The candidate changes expert dispatch, attention projections and active-token loss. Cached gradient norms now track tensor identity and version.

## Evidence and limits

This candidate awaits a fresh paired measurement. Compare sink attention, gradient norm reuse after mutation and expert gradients against the base at EP2.

## Reproduction

Use one node with 2 x H200. The official row fixes the model revision and uses HuggingFaceH4/ultrachat_200k (train_sft). The first command measures both revisions. The second is the manifest command for a judge to run separately on each checkout.

```bash
python scripts/benchmarks/reference/compare.py run gpt-oss-20b-sft-ep2 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep2 --point 4096x1
```

## Third-party materials

The training and reference harness come from Halo. The method uses the existing PyTorch stack. It also calls FlashAttention-3. The expert-parallel path builds on DeepEP. Source links are in the manifest.

## Platforms used

The earlier development record lists Modal for multi-GPU development benchmarks. The training framework and Hopper image are provided by White Circle.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
