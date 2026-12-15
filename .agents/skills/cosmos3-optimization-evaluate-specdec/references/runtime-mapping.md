# Map speculation to the running engine

Identify the launcher and image revision first. The same chat request can reach three different launchers. Configure speculation at engine startup, not in the request. Use the same route for both arms.

## Framework OSS Reasoner

Select `COSMOS3_MODEL_TYPE=reasoner`. Match `COSMOS3_CORE__MODEL_VARIANT` and `COSMOS3_CORE__PRECISION` to the target. `COSMOS3_ACCELERATION__KV_CACHE_DTYPE` controls the cache separately. Trace [resolved settings](../../../../nim/cosmos3_serving/configs/reasoner.py#L305-L374) through the [engine argument builder](../../../../nim/cosmos3_serving/commands/vllm_startup.py#L42-L61):

- `COSMOS3_SPECULATIVE__METHOD=none` omits the speculative config. Remove any draft path and extra speculation JSON.
- `dflash` (default) uses the variant's draft, or `COSMOS3_SPECULATIVE__DFLASH_MODEL_PATH`. `COSMOS3_SPECULATIVE__ATTENTION_BACKEND` selects draft attention (default `FLASH_ATTN`), separately from target attention.
- `ngram` becomes `ngram_gpu`, without draft weights. `COSMOS3_SPECULATIVE__PROMPT_LOOKUP_MIN` and `COSMOS3_SPECULATIVE__PROMPT_LOOKUP_MAX` bound the matched prompt span (positive, ordered; defaults 2 and 5).
- `COSMOS3_SPECULATIVE__NUM_SPECULATIVE_TOKENS` caps proposals per step (positive; defaults 7 for DFlash, 3 for n-gram). `COSMOS3_SPECULATIVE__CONFIG` is an extra JSON object merged **last**. It can override the typed count. Set each option once; `method` and `model` are reserved.

For a custom target, `COSMOS3_MODEL__MODEL_PATH` selects a [local checkpoint instead of workspace preparation](../../../../nim/cosmos3_serving/configs/__init__.py#L19-L40). If its expected variant draft directory is absent, supply the matching draft separately or disable DFlash.

## Released Cosmos3 NIM

Use the cookbook for the deployed tag. [NIM 2.2.0](../../cookbooks/cosmos3/nim/release-notes.md#220) uses `NIM_MODEL_TYPE=reasoner` and shared [ordinary and streaming controls](../../cookbooks/cosmos3/nim/configuration.md#speculative-decoding):

- `NIM_SPECULATIVE_METHOD` selects `dflash` (default for Edge, Nano and Super; 7 proposals), `ngram` (GPU; 3 proposals) or `none`. Use `NIM_SPECULATIVE_CONFIG` for JSON overrides such as `num_speculative_tokens`. Do not put `method` or `model` there or pass nonempty overrides with `none`.
- Match `NIM_MODEL_VARIANT` and `NIM_PRECISION` to the profile. `NIM_KV_CACHE_DTYPE` overrides automatic cache selection (`bfloat16` or `fp8`). Streaming sessions and DFlash outside Hopper default to BF16 KV, even with an FP8 target.
- [Bring your own checkpoint (BYOC)](../../cookbooks/cosmos3/nim/bring-your-own-checkpoint.md#reasoner-checkpoint): `NIM_MODEL_PATH` accepts an absolute local target directory or pinned `hf://` source compatible with the selected Cosmos3 profile. **Neither fetches the profile draft.** For DFlash, mount a matching draft and set `NIM_DFLASH_MODEL_PATH`; otherwise start with `none`.

On both wrappers, draft overrides must be absolute, readable **inside the container**, with `config.json` and `model.safetensors`, not a Hub URI. [File validation](../../../../nim/cosmos3_serving/model/model_source.py#L257-L267) does not establish compatibility. Confirm the target revision, tokenizer, auxiliary layers and draft export match.

## Native vLLM and other model families

Use the installed version's [SpeculativeConfig](https://github.com/vllm-project/vllm/blob/main/vllm/config/speculative.py) via `--speculative-config` or Python `speculative_config`. Omit it for target-only. For DFlash the object itself carries `method`, draft `model` and `num_speculative_tokens`; the outer model is the target. For prompt lookup distinguish `ngram` from `ngram_gpu` and record the lookup bounds. Check method, architecture, attention and multimodal support for the exact build. For non-Cosmos targets use their own tokenizer, template, processor and compatible draft; Cosmos BYOC is not a general model loader.

## Confirm what ran

1. Wait up to the launch deadline for HTTP 200 after loading and warm-up. For [OSS](../../../../nim/README.md#2-start-the-server) and native vLLM use `/health` and check [Prometheus at `/metrics`](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/serve/instrumentator/metrics.py). The [OSS plugin](../../../../nim/cosmos3_serving/plugins/reasoner.py) also exposes `/v1/health/ready` and `/v1/metadata`. For [released NIM](../../cookbooks/cosmos3/nim/reasoning.md#prepare-the-client-and-verify-readiness) use `/v1/health/ready` and [`/v1/metrics`](../../cookbooks/cosmos3/nim/monitoring.md), not liveness or native metrics paths. On timeout inspect startup progress and the first error before retrying.
2. On both Cosmos wrappers require `/v1/metadata` to report `reasoner` and `/v1/chat/completions`. Check the NIM profile and checkpoint where available. Discover the ID via `/v1/models`, then complete a representative chat request. Health and model ID alone prove neither method nor draft activity.
3. Compare OSS `Resolved reasoner config`, the final launch plan and engine initialization, or the equivalent startup evidence for the deployed runtime. Record effective method, draft revision, proposal cap, lookup bounds, target and KV precision, batching and streaming. [Presets](../../../../nim/docs/reasoner-optimizations.md#prefill-batching-and-memory) can change several together. Mark unobserved settings unknown. Confirm activity with [draft counter deltas](metrics-and-decisions.md); a missing series is not zero acceptance.

## Check build-specific failures before retraining

- **Edge starts but accepts poorly:** check the [auxiliary capture test](../../../../nim/tests/test_edge_dflash.py#L53-L80). Each Edge HF block splits into attention and MLP. Keep original block IDs `i` in the draft; the [runtime remap](../../../../nim/patches/vllm/edge-dflash-support.patch) captures `2 * (i + 1)` exactly once. Check logged capture IDs; do not double-scale or apply this to other families.
- **Results change across builds:** check the [compiled RMSNorm rounding change](../../../../nim/engine-base/patches/dflash-qwen3vl-mrope-runtime-rmsnorm-rounding.patch), [Edge FP8 weight mapping](../../../../nim/patches/vllm/edge-modelopt-fp8.patch) and [KV scale precision](../../../../nim/patches/vllm/kv-scale-fp32.patch) before attributing the difference to draft training.
- **Media stalls or batched requests fail:** compare the build with the [OSS patch set](../../../../nim/Dockerfile#L51-L58), especially [multimodal boundary and draft attention metadata](../../../../nim/patches/vllm/dflash-mm-scheduler-boundary.patch), [partial prefill](../../../../nim/engine-base/patches/dflash-partial-prefill-backup.patch) and [discarded KV writes](../../../../nim/engine-base/patches/dflash-discarded-request-kv.patch). A matching vLLM version alone does not prove patch parity. Recheck the failing input target-only and with a compatible build at the original concurrency.
