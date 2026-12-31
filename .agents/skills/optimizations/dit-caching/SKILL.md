---
name: dit-caching
description: >-
  Use when deciding whether to keep SeaCache after fine-tuning, post-training or
  distilling a Cosmos3 Generator, adapting diffusion transformer (DiT) caching to
  a new architecture in OSS NIM, or diagnosing flicker and quality regressions
  involving guidance, FP32 sampling or FP8 checkpoints.
license: OpenMDW-1.1
---

# Should you keep DiT caching enabled?

The OSS NIM Generator [enables SeaCache by default](../../../../nim/cosmos3_serving/configs/generator.py#L229-L246)
except on `edge-droid`. If the stock model meets your latency and quality goals,
keep its settings.

SeaCache helps when transformer passes dominate latency. It keeps every solver
step but skips some transformer passes when filtered noisy latents change little.
On a skip, it adds a predicted residual to the current input and reruns the output
head. This can alter motion or detail.
[One Nano text-to-video run](https://github.com/vllm-project/vllm-omni/pull/6922)
took 51 instead of 93 seconds (vLLM-Omni, one GB200, September 2026, 720p,
189 frames, 35 steps).

## What changed?

- **New weights, same architecture.** Keep the cache code. Fine-tuning or other
  post-training can change how well past residuals predict the next one. Validate
  the defaults on the new checkpoint, especially the behavior you trained for.
- **New architecture.** Replacing an MLP inside a transformer block can leave
  the cache untouched. [Check the integration](#check-the-integration) if you
  changed the architecture, then validate the defaults.
- **Distillation or fewer steps.** Start with caching off. Keep the
  [distilled checkpoint’s own sampling settings](../../../../nim/examples/generator_cases.py#L59-L83).
  The [first and last steps always run](https://github.com/vllm-project/vllm-omni/blob/c6da726e2eb70664f632db74d1cafb9bdc599632/vllm_omni/diffusion/cache/seacache/hook.py#L278-L317).
  Two steps leave nothing to skip. With four, only the middle two can skip. If
  both skip, [both reuse the first residual](https://github.com/vllm-project/vllm-omni/blob/c6da726e2eb70664f632db74d1cafb9bdc599632/vllm_omni/diffusion/cache/seacache/sea_filter.py#L69-L93)
  because linear extrapolation needs two full passes. Test whether the savings
  outweigh cache overhead and any quality loss.

## Compare the same checkpoint with and without caching

1. Restart the [Generator](../../../../nim/docs/generator-optimizations.md#diffusion-caching)
   with `COSMOS3_ACCELERATION__CACHE_BACKEND=none`, then with `sea_cache`. Leave
   `COSMOS3_ACCELERATION__CACHE_CONFIG` unset for both. Verify `Generator cache backend=` in the logs.
   Keep the GPU, precision, attention, schedule and inputs identical.
2. Warm up each configuration. Compare median latency and peak memory over repeated
   requests with matched seeds. Review paired clips for flicker and task success,
   such as whether a gripper closes on the object. Keep defaults if quality holds
   and latency improves consistently. If there is no repeatable gain, disable caching.
3. **If quality drops**, [trace each branch](https://github.com/vllm-project/vllm-omni/blob/c6da726e2eb70664f632db74d1cafb9bdc599632/vllm_omni/diffusion/cache/seacache/hook.py#L418-L439).
   Check [guidance and sampling precision](#check-guidance-and-precision) before
   tuning. For drift after consecutive skips, keep linear extrapolation and try
   `COSMOS3_ACCELERATION__CACHE_CONFIG='{"sea_max_consecutive_cached":1}'`
   to reduce the cap from 2 to 1. Zero removes the cap. If isolated skips hurt
   quality, lower `sea_threshold` from 0.25 to tolerate less accumulated change.
   Retest one change at a time. If quality still fails, disable caching.

## Check the integration

[NIM forwards settings to vLLM-Omni](../../../../nim/cosmos3_serving/generator/runtime/diffusion.py#L123-L141).
Check that vLLM-Omni recognizes your [pipeline](https://github.com/vllm-project/vllm-omni/blob/c6da726e2eb70664f632db74d1cafb9bdc599632/vllm_omni/diffusion/cache/seacache/backend.py#L60-L83)
and can find the [transformer extractor](https://github.com/vllm-project/vllm-omni/blob/c6da726e2eb70664f632db74d1cafb9bdc599632/vllm_omni/diffusion/cache/teacache/extractors.py#L1724-L1791)
for your model. Verify the noisy target, step index, noise level and guidance
branches. To cache `output - input`, the stack must preserve shape, token order,
dtype and device. Reuse the existing code if these checks pass. Otherwise adapt
the registration, extractor or sampler where the mismatch occurs.

Before enabling skips, run `sea_cache` with `sea_threshold` set to 0. This forces
full passes through the hook. If results diverge from `none` beyond normal
run-to-run variation, fix the integration before tuning.

## Check guidance and precision

- **Align refresh steps.** When classifier-free guidance (CFG) uses positive and
  negative prompts, both branches should compute or skip together. Guidance
  amplifies errors in their difference. Compare the step indices of full passes
  on each branch, even when skip counts match. Keep each branch's residuals separate.
  Reset histories together on new requests or changes to the executing branches.
  For Transfer, keep control hints in the forward pass and use the shared noisy
  target alone to decide when to skip.
- **Keep sampling in FP32.** The [NIM engine](https://github.com/vllm-project/vllm-omni/blob/c6da726e2eb70664f632db74d1cafb9bdc599632/vllm_omni/diffusion/models/cosmos3/pipeline_cosmos3.py#L1402-L1454)
  keeps the latent state in FP32, casts inputs for transformer execution and
  converts each prediction back to FP32 before guidance and the scheduler update.
  Preserve that boundary on full and skipped passes. Keep residual history in
  the transformer's hidden-state dtype.

See [development findings and regression checks](references/diagnose-seacache.md)
for control guidance, FP8 flicker, custom samplers, sparse attention and memory.

## OSS NIM example

After the [GPU preflight and build](../../../../nim/README.md#prerequisites), run the
[seeded Nano comparison](../../../../nim/docs/generator-optimizations.md#verify-a-change)
from `nim/` to test both launches on a stock model. Check both
`t2v/result.json` files for 189 decoded frames. Each server handles one request,
so measure speed separately on your own checkpoint as described above.

For a CPU-only preview, insert `-n` after `make` in both smoke commands.
This checks launch arguments only.
