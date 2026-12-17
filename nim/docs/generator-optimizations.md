# Generator optimizations

The Generator builds a vLLM-Omni diffusion pipeline at startup. Choose the checkpoint precision, cache, attention backend, memory placement, and GPU layout when you launch the container. Choose the prompt, output resolution, frame count, and sampling steps in the request. The specialized four-step checkpoints supply their own sampling parameters. [Launch a Generator](../README.md#2-start-the-server) · [Request examples](../examples/README.md#generator)

## Diffusion caching

Use the [DiT caching skill](../../.agents/skills/optimizations/dit-caching/SKILL.md) to check whether the cache still helps after fine-tuning or distillation.

`COSMOS3_ACCELERATION__CACHE_BACKEND` accepts `sea_cache`, `cache_dit`, or `none`. SeaCache reuses intermediate results across denoising steps when the input has changed little. This can save a transformer pass, but approximation can change the output. The default is `sea_cache` except on `edge-droid`, which defaults to `none`. Multiview accepts `sea_cache` and `none`. To establish an uncached baseline, select `none` and omit `CACHE_CONFIG`. [Generator settings](../cosmos3_serving/configs/generator.py) · [Omni argument mapping](../cosmos3_serving/generator/runtime/diffusion.py)

Set `COSMOS3_ACCELERATION__CACHE_CONFIG` to a JSON object. With SeaCache, omitted keys inherit the defaults below. For example, add `-e 'COSMOS3_ACCELERATION__CACHE_CONFIG={"sea_max_consecutive_cached":1}'` to the launch command to require a full computation after at most one consecutive cached step.

| SeaCache JSON key            | Valid values      | Default                             | What changes                                                                                                     |
| ---------------------------- | ----------------- | ----------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `sea_threshold`              | Finite number ≥ 0 | `0.25`                              | Steps may reuse history while the accumulated change is below this threshold. A larger value permits more reuse. |
| `sea_max_consecutive_cached` | Integer ≥ 0       | `2`                                 | Caps consecutive cached steps. `0` removes this cap. The threshold and mandatory full steps still apply.         |
| `sea_residual_order`         | Integer ≥ 0       | `1`                                 | Sets the extrapolation order for residual history. Higher orders can retain more history buffers.                |
| `sea_power_exp`              | Finite number > 0 | `3.0`                               | Changes frequency weighting in the filter used to estimate change between steps.                                 |
| `sea_history_chunk_rows`     | Integer ≥ 0       | Profile-dependent (see below)       | Residual rows per chunk. `0` uses whole tensors. CPU-resident history needs a positive chunk size.               |

Multiview defaults to 65,536 history rows per chunk. The stock Super BF16 latency profile on one H200 keeps diffusion weights on the GPU and stores SeaCache history on the CPU in chunks of 16,384 rows. Other configurations default to whole tensors.

Cache-DiT uses the same JSON setting with its own keys. For example, `max_warmup_steps` counts initial compute steps, and `residual_diff_threshold` controls how much residual change the cache tolerates. The engine defines these keys and their defaults. [Pinned SeaCache validation](https://github.com/vllm-project/vllm-omni/blob/c6da726e2eb70664f632db74d1cafb9bdc599632/vllm_omni/diffusion/cache/seacache/config.py) · [Pinned diffusion cache schema](https://github.com/vllm-project/vllm-omni/blob/c6da726e2eb70664f632db74d1cafb9bdc599632/vllm_omni/diffusion/data.py)

## Attention and compilation

The following settings use the prefix `COSMOS3_ACCELERATION__`. For example, `ENABLE_SPARSE_ATTENTION=false` is set with `-e COSMOS3_ACCELERATION__ENABLE_SPARSE_ATTENTION=false`.

| Setting                       | Values and defaults                                                                                              | Effect                                                                                                                                                                                             |
| ----------------------------- | ---------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ATTENTION_BACKEND`           | Engine backend name. The resolver selects `SAGE_ATTN`, `FLASH_ATTN`, `CUDNN_ATTN`, or leaves the choice to Omni. | On compute capability 8.0–9.0 with Ulysses size 1 it selects Sage. On non-Multiview 10.x–11.x it selects Flash, and on 12.x cuDNN. Availability depends on the device, kernel, and attention mask. |
| `ENABLE_SPARSE_ATTENTION`     | Boolean, default `true`                                                                                          | Enables selection of a bundled sparse recipe for shipped Nano checkpoints on matching hardware and precision. Other combinations can still run dense.                                              |
| `ATTENTION_CONFIG_PATH`       | Path inside the container to a nonempty JSON object, unset by default                                            | Supplies your own attention strategy. Mount the JSON file and keep sparse attention enabled. See the [bundled strategies](../cosmos3_serving/configs/attention/).                                  |
| `SPARSE_ATTENTION_MIN_TOKENS` | Integer ≥ 0. Bundled schedules use `6144`.                                                                       | Requests below the threshold use the dense layout. `0` removes the small-request rule. A positive override needs a scheduled strategy with a `dense` layout.                                       |
| `TRANSFER_SPARSE_ATTENTION`   | Boolean, default `false`                                                                                         | With a scheduled strategy that has a dense layout, Transfer uses dense attention throughout by default. Set to `true` to allow the schedule.                                                       |
| `ENABLE_TORCH_COMPILE`        | Boolean, default `true`                                                                                          | Set to `false` for eager execution. Compare startup separately from requests after warmup.                                                                                                         |
| `LINEAR_BACKEND`              | `auto`, `cutlass`, `flashinfer_cutlass`, `flashinfer_cutedsl`, `torch`                                           | Selects the linear kernel implementation. Quantized checkpoints get a precision- and GPU-dependent default.                                                                                        |

Multiview derives its maskless kernel from the attention backend. To change it, set `COSMOS3_ACCELERATION__ATTENTION_BACKEND`. With automatic selection it uses Sage below compute capability 10.0 and Flash on newer devices. Multiview also exposes `MULTIVIEW_FA3_NUM_SPLITS` (integer ≥ 0, unset by default) and `MULTIVIEW_FUSED_INDEXED_MERGE` (boolean, default `true`) within the acceleration group. [Resolution rules](../cosmos3_serving/configs/generator.py) · [Runtime handling](../cosmos3_serving/generator/runtime/diffusion.py)

## Precision, memory, and VAE

To create FP8 or NVFP4 weights from a BF16 checkpoint, follow the [quantization skill](../../.agents/skills/cosmos3-quantization/SKILL.md). `COSMOS3_CORE__PRECISION` selects the checkpoint precision. It does not convert the weights.

For a local export, [prepare the workspace](../README.md#run) with the Generator guardrails first. Setting `COSMOS3_MODEL__MODEL_PATH` skips automatic downloads. Point it at the export inside the container, mount the source files its symlinks use, and match `COSMOS3_CORE__MODEL_VARIANT` and `COSMOS3_CORE__PRECISION` to the export.

Use the [offloading skill](../../.agents/skills/optimizations/offloading/SKILL.md#oss-nim-recipe) to choose between component and layer offloading, preview the launch and verify the mode in the server log.

| Environment variable                                                        | Values and defaults                                                                                    | When to use it                                                                                                                                                                                                                                          |
| --------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `COSMOS3_CORE__PRECISION`                                                   | `bf16` (default), `fp8`, `nvfp4`                                                                       | Select a matching checkpoint. Nano and Super have all three precisions. Multiview and specialized Super checkpoints have BF16 and FP8. DROID checkpoints use BF16.                                                                                      |
| `COSMOS3_MEMORY__OFFLOAD_MODE`                                              | `none` (default), `model`, `layer`                                                                     | Keep weights resident, move components to CPU between uses, or move layers as needed. Offloading exchanges GPU memory for host memory and transfer work. Multiview layer offload also enables VAE tiling and bounds attention and cache working memory. |
| `COSMOS3_MEMORY__TEXT_GUARD_OFFLOAD`, `COSMOS3_MEMORY__VIDEO_GUARD_OFFLOAD` | Boolean, see H200 defaults below                                                                       | Move the corresponding guardrail off GPU between uses while retaining the check.                                                                                                                                                                        |
| `COSMOS3_ACCELERATION__VAE_FAST_PATH`                                       | `off`, `lossless`, `channels_last` (default)                                                           | Select the engine's VAE fast path. Use `off` for a reference run or `channels_last` to allow its memory-layout optimization.                                                                                                                            |
| `COSMOS3_ACCELERATION__ENABLE_VAE_PARALLELISM`                              | Boolean. Automatically enabled for a multi-worker replica, disabled for a single worker and Multiview. | Split the VAE spatially among workers in one replica. With parallel VAE active, `COSMOS3_ACCELERATION__VAE_SPATIAL_TEMPORAL_CHUNK_SIZE` accepts an integer ≥ 1 to set the temporal chunk size.                                                          |

On H200, the stock BF16 latency profiles offload the text guard between uses for Super on one GPU with resident weights, and for Super and Super-I2V-4Step on eight GPUs. The eight-GPU profiles also default to a VAE temporal chunk size of 1. Both guard offload settings otherwise default to `false`.

On one H200, the stock Super BF16 latency profile allows two hours for a generation request. Set `COSMOS3_SERVER__REQUEST_TIMEOUT_S` to override that limit.

At startup, the container uses the variant and precision to select the weights and download any missing versions. If you prepare the cache for offline use, pass the same variant and precision to the download command. The profile contract lists combinations provided by the project. Memory fit also depends on the request. [Checkpoint and GPU combinations](../cosmos3_serving/model/profile_contract.py)

## Multi-GPU serving

`COSMOS3_CORE__NUM_GPUS` accepts `1`, `2`, `4`, or `8`. Expose the same number of devices to Docker. The default `COSMOS3_CORE__PERFORMANCE_PROFILE=latency` allocates workers to a single request. With two or more GPUs, `throughput` defaults to one independent replica per GPU.

For a custom layout, set `COSMOS3_PARALLELISM__CFG_SIZE` (classifier-free guidance), `TP_SIZE` (tensor parallelism), `ULYSSES_SIZE` (sequence parallelism), and `DP_REPLICAS` (independent replicas), each with the same `COSMOS3_PARALLELISM__` prefix. Each accepts a positive integer. Supplying any dimension sets omitted dimensions to 1. Allocate `CFG_SIZE × TP_SIZE × ULYSSES_SIZE` GPUs per replica, times `DP_REPLICAS` overall. The default latency layout skips CFG splitting for four-step checkpoints. Multiview accepts TP sizes 1 and 2. [Layout derivation](../cosmos3_serving/configs/core.py)

## Verify a change

From `nim/`, build the image once with `make build`. Run the same seeded text-to-video request against that image with the default cache and then with caching disabled. Change the output paths to keep an earlier comparison.

```bash
UV_NO_CONFIG=1 make gen-smoke-e2e RC=cosmos3-oss:local MODEL_ROOT="$HOME/cosmos3-models" CASE=t2v TEST_OUTPUT_ROOT=examples/outputs/sea
UV_NO_CONFIG=1 make gen-smoke-e2e RC=cosmos3-oss:local MODEL_ROOT="$HOME/cosmos3-models" CASE=t2v TEST_OUTPUT_ROOT=examples/outputs/uncached \
    EXTRA_RUN_DOCKER_ARGS='-e COSMOS3_ACCELERATION__CACHE_BACKEND=none'
```

Compare `t2v/vision.mp4` and `t2v/result.json` in the two output roots. On a persistent server, `docker logs cosmos3-serving` shows `Resolved generator config` and `Generator cache backend=`. The former records the resolved settings, the latter the values passed to Omni. [Where to change the defaults or engine wiring](code-structure.md)
