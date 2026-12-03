# Nemotron 3.5 Lightning expert-parallel SMPO on Hopper

- Track ID: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category: other
- Team lead: @DevinWatson
- Planned public branch: work-opt-nemotron

## What changed

The candidate changes Mamba and expert kernels and preference loss. The fused loss is gated on BF16 and backward preserves saved gradients.

## Evidence and limits

This candidate awaits a fresh paired measurement. Use the official SMPO row at 4096 x 4. Report tokens/s/GPU and peak memory and compare identical batches and chosen and rejected log probabilities over 100 steps. Confirm the declared Other category with organizers.

## Reproduction

Use one node with 8 x H200. The official row fixes the model revision and uses allenai/llama-3.1-tulu-3-8b-preference-mixture (train). The first command measures both revisions. The second is the manifest command for a judge to run separately on each checkout.

```bash
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-smpo-ep8 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-smpo-ep8 --point 4096x4
```

## Third-party materials

The training and reference harness come from Halo. The method uses the existing PyTorch stack. The expert-parallel path builds on DeepEP. Source links are in the manifest.

## Platforms used

The earlier development record lists Modal for prior multi-GPU measurements. The training framework and Hopper image are provided by White Circle.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
