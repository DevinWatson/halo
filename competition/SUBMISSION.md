# Gemma 4 expert-parallel SFT on Hopper

- Track ID: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category: sft-step-time
- Team lead: @DevinWatson
- Planned public branch: work-opt-gemma

## What changed

The candidate changes sliding-window attention, active-token loss and expert-parallel scheduling. The sliding-mask cache now rechecks mutable inputs.

## Evidence and limits

This candidate awaits a fresh paired measurement. Establish fit and evaluate padding, causal masking and the initial loss trajectory at EP2.

## Reproduction

Use one node with 2 x H200. The official row fixes the model revision and uses HuggingFaceH4/ultrachat_200k (train_sft). The first command measures both revisions. The second is the manifest command for a judge to run separately on each checkout.

```bash
python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-sft-ep2 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 4096x1
```

## Third-party materials

The training and reference harness come from Halo. The method uses the existing PyTorch stack. The expert-parallel path builds on DeepEP. Source links are in the manifest.

## Platforms used

The earlier development record lists Modal for multi-GPU profiling and benchmarks. The training framework and Hopper image are provided by White Circle.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
