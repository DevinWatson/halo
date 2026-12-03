# Qwen3-4B SFT on Hopper

- Track ID: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category: sft-step-time
- Team lead: @DevinWatson
- Planned public branch: work-opt-hf

## What changed

The candidate packs dense projections, fuses normalization and reduces vocabulary-loss work for ignored tokens. Packing now respects prebuilt optimizers and trainability. Backward preserves saved cross-entropy gradients.

## Evidence and limits

This candidate awaits a fresh paired measurement. Check optimizer ownership, state-dictionary round trips, retained backward and CUDA graph replay before repeating the full sweep.

## Reproduction

Use one node with 1 x H100. The official row fixes the model revision and uses HuggingFaceH4/ultrachat_200k (train_sft). The first command measures both revisions. The second is the manifest command for a judge to run separately on each checkout.

```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-sft-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-1gpu --point 4096x1
```

## Third-party materials

The training and reference harness come from Halo. The method uses the existing PyTorch stack. It also calls FlashAttention-3. Source links are in the manifest.

## Platforms used

The earlier development record lists Modal for multi-GPU profiling and Google Cloud for single-GPU work. The training framework and Hopper image are provided by White Circle.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
