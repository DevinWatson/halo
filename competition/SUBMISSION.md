# Inkling-2-Mini LoRA SFT on Hopper

- Track ID: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category: sft-step-time
- Team lead: @DevinWatson
- Planned public branch: work-opt-inkling

## What changed

The candidate fuses attention, convolution, normalization and loss operations around the frozen experts. Position-dependent clipping uses the upstream implementation.

## Evidence and limits

This candidate awaits a fresh paired measurement. Check gradient checkpointing, transformed-head loss and the frozen-expert LoRA recipe against base. Resolve the Mini terminology with the organizers.

## Reproduction

Use one node with 1 x H100. The official row fixes the model revision and uses HuggingFaceH4/ultrachat_200k (train_sft). The first command measures both revisions. The second is the manifest command for a judge to run separately on each checkout.

```bash
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

## Third-party materials

The training and reference harness come from Halo. The method uses the existing PyTorch stack. Source links are in the manifest.

## Platforms used

The earlier development record identifies the Halo Hopper image and one H100. The hosting provider requires confirmation. The training framework and Hopper image are provided by White Circle.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
