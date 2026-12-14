# Submission

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category: tokenization
- Reference row: mistral-small-4-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @DevinWatson
- Branch of the public fork that holds the final code: work-opt-mistral

## What changed and why

Stock `tokenize_dataset` in raw-text preparation forks 16 Python worker processes through HuggingFace `datasets.map` and writes intermediate Arrow shards to disk. Before tokenization starts, `load_dataset_from_source` also converts local `.parquet` inputs into a cached Arrow dataset file. On `mistral-small-4-tokenization-cpu16` over 100,000 FineWeb-Edu documents and 104,641,091 Tekken tokens, worker startup, IPC and Arrow cache writes dominate the 22.5-second stage clock.

This branch adds an in-memory Arrow and Rust batch pipeline alongside Mistral-4-specific SM90+ training kernels:

1. Direct PyArrow Parquet table load in `halo/data/sources/loading.py`: single-process `.parquet` inputs read via `pyarrow.parquet.read_table` with `use_threads=True` and `memory_map=True` into `InMemoryTable` without writing a duplicate Arrow cache file.
2. Zero-copy SIMD and Rayon batch tokenization in `halo/data/pipeline/batched_text_tokenization.py`: empty and null strings are filtered in C++ `pyarrow.compute`, process threads are clamped to `os.sched_getaffinity(0)`, and `gigatoken` is probe-verified against the loaded Tekken tokenizer on ASCII, Unicode and special-token strings. The pipeline unwraps the Arrow string column's option layout without copying UTF-8 bytes, encodes flat token buffers in Rust and Rayon with fallback to `backend_tokenizer.encode_batch_fast`, and packs `eos_token_id` plus shared-offset `int32` `input_ids` and `int8` `attention_mask` `ListArray` columns in a small OpenMP C loop.
3. Mistral Small 4 SM90+ MLA and router kernels in `halo/kernels/sm90_mistral4_ptx.py`: fuses `192/128` Multi-Head Latent Attention Q/K/V preparation and 128-expert top-4 router softmax + transient bias selection, compiling dynamically for Hopper `sm_90a` and Blackwell `sm_100+`.

## Result

Measured with `compare.py run mistral-small-4-tokenization-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3` in `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 16 pinned CPUs, saved at `artifacts/mistral_small_4_tokenization_cpu16_result.json`:

- Baseline: `4,642,486.3` text-tokens/s, `43.1 s` median launch-to-exit.
- Optimized: `17,797,751.3` text-tokens/s, `26.9 s` median launch-to-exit, saving `16.7 s` in the clock and `16.2 s` end-to-end.
- Speedup: `3.8337x` (`+283.37%`), passing `inputs`, `batch_digests`, `cold_launches` and `whole_launch` on all 3 interleaved repeats across `104,641,091` tokens.
- Cold single-launch runtime: `71.0 s` (`run.minutes: 2`) from an empty scratch root and empty HuggingFace cache.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
python scripts/benchmarks/reference/compare.py run mistral-small-4-tokenization-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3
python scripts/benchmarks/reference/compare.py report ~/.cache/halo-reference/results/mistral-small-4-tokenization-cpu16
```

Runs on CPU only with 16 pinned CPUs inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` or `blackwell-1.3.0`.

## What it builds on

Halo (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`), `gigatoken` and HuggingFace `tokenizers` pre-installed in the Halo container images, PyArrow, and FlashAttention-3 for the Mistral 4 MLA path.

## Differences from the base

- Tokenization output: bit-identical `input_ids` to the base row-map path on the pinned sample (`batch_digests` hashes `input_ids` with sha256 `e9d042ae40e72f0aa2ef4b7bd7c3b31da081e2de6c58326f3dcd733cc5b410d9` on both base and head), with `attention_mask` and `input_ids` parity verified in unit tests. Under `tokenizer_backend: hf`, `gigatoken` runs only when probe outputs match `raw_tokenizer` with `add_special_tokens=False` and no custom `bos_token` override is set; otherwise `backend_tokenizer.encode_batch_fast` runs. The active encoder and packer are logged once at INFO. Output Arrow columns store `int32` token IDs and `int8` attention masks sharing one list-offset buffer (base row-map produces `int64`).
- Mistral 4 SM90+ MLA and router kernels: use approximate PTX instructions `ex2.approx`, `lg2.approx` and `rcp.rn` in softmax and query scaling, so training numerics on SM90+ GPUs are not bit-identical to eager PyTorch. Requires `bfloat16` or `float32`, 16-byte alignment, head dimensions divisible by 8 with `rot_dim <= 64`, `nope_dim <= 128`, `v_dim <= 128`, and router `num_experts <= 256`, `top_k <= 16`; other shapes fall back to Halo's PyTorch path.

## Shared components

Every file changed on this branch is specific to `opt-mistral`: batched raw-text tokenization plus Mistral 4 `192/128` MLA and 128-expert router. Generic MoE, norm and optimizer kernels used in other tracks were removed so no cross-track code is duplicated here.

## Platforms used

- Modal: 18-vCPU containers running `public.ecr.aws/whitecircle/halo:hopper-1.3.0` for the official `mistral-small-4-tokenization-cpu16` paired `compare.py run` and cold `compare.py measure`, plus H100 GPUs for `sm_90a` MLA kernel checks.
- Local Jetson AGX Thor (`sm_110`) and workstation: offline `nvcc` compilation for `sm_90a` and `sm_100`, live SM90+ MLA and router forward/backward parity checks, and CPU unit tests.

## Limits

The batched text tokenization path runs when `mode == "text"`, `train_on_completions_only == False` and `launcher_global_world_size() == 1`. Multi-rank training scripts and conversational datasets continue through `coordinated_map`. The Mistral 4 MLA and router CUDA kernels load on compute capability 9.0 and newer and fall back to upstream PyTorch on older GPUs.

## Acknowledgment

- Rules read and accepted by: @DevinWatson, 2026-12-01
