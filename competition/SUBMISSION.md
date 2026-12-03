# Muse Glimmer LoRA SFT on Hopper

- Track ID: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category: sft-step-time
- Team lead: @DevinWatson
- Planned public branch: work-opt-meta

## What changed

The candidate packs frozen projections and LoRA work and compacts active vocabulary-loss rows. The grouping guards preserve independent training dropout where multiple adapters would share a draw.

## Evidence and limits

This candidate awaits a fresh paired measurement. Compare sampled dropout, adapter gradients and updates over training against the base.

## Reproduction

Use one node with 1 x H100. The official row fixes the model revision and uses HuggingFaceH4/ultrachat_200k (train_sft). The first command measures both revisions. The second is the manifest command for a judge to run separately on each checkout.

```bash
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

## Third-party materials

The training and reference harness come from Halo. The method uses the existing PyTorch stack. It also calls FlashAttention-3. Source links are in the manifest.

## Platforms used

The earlier development record lists Google Cloud Vertex AI for the H100 benchmarks. The training framework and Hopper image are provided by White Circle.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
