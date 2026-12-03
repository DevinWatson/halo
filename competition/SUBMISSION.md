# Mistral Small 4 expert-parallel SFT on Hopper

- Track ID: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category: sft-step-time
- Team lead: @DevinWatson
- Planned public branch: work-opt-mistral

## What changed

The candidate changes MLA preparation, normalization, expert routing and loss. The DeepEP V2 path requests communication-stream allocation for asynchronous combine where supported.

## Evidence and limits

This candidate awaits a fresh paired measurement. Validate the pinned weight conversion, eight-GPU fit, stream lifetimes and numerical parity.

## Reproduction

Use one node with 8 x H200. The official row fixes the model revision and uses HuggingFaceH4/ultrachat_200k (train_sft). The first command measures both revisions. The second is the manifest command for a judge to run separately on each checkout.

```bash
python scripts/benchmarks/reference/compare.py run mistral-small-4-sft-ep8 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32
python scripts/benchmarks/reference/compare.py measure mistral-small-4-sft-ep8 --point 4096x1
```

## Third-party materials

The training and reference harness come from Halo. The method uses the existing PyTorch stack. The expert-parallel path builds on DeepEP. Source links are in the manifest.

## Platforms used

The earlier development record lists Google Cloud Vertex AI for H100 development and describes Modal as a proposed eight-GPU target. The training framework and Hopper image are provided by White Circle.

## Acknowledgment

- Rules read and accepted by: `@DevinWatson`, 2026-12-01
