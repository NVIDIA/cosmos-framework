# Diagnose SeaCache regressions

## Flicker under classifier-free guidance

Log each [branch evaluation](https://github.com/vllm-project/vllm-omni/blob/c6da726e2eb70664f632db74d1cafb9bdc599632/vllm_omni/diffusion/cache/seacache/hook.py#L369-L439).
Record the solver index, active branches, current branch, decision (full, reuse
or bypass) and indices of full passes used for extrapolation. A step is fully
reused only when every executing branch reuses its own residual.

In this [synthetic example](../assets/guidance.csv), each branch skips twice.
At step 3 both skip, but the positive branch extrapolates from steps 0 and 2
while the negative branch uses 0 and 1. Suppose both branches have the same
toy residual `r(step) = step²`. [Linear extrapolation](https://github.com/vllm-project/vllm-omni/blob/c6da726e2eb70664f632db74d1cafb9bdc599632/vllm_omni/diffusion/cache/seacache/sea_filter.py#L69-L93)
predicts 6 for the positive branch and 3 for the negative branch. The true
difference is zero, yet guidance now scales a spurious difference of 3.

1. **Compare the inputs to the skip decision.** Text branches share the same
   noisy target and noise level. In Transfer, including a depth or edge hint in
   only one branch's indicator broke that symmetry. An [early fix](https://github.com/vllm-project/vllm-omni/pull/7738)
   required a vote across branches. The [merged fix](https://github.com/vllm-project/vllm-omni/pull/7939)
   uses the shared target for both decisions. Keep controls in the model
   computation. [Keep clean prefix frames](https://github.com/vllm-project/vllm-omni/blob/c6da726e2eb70664f632db74d1cafb9bdc599632/vllm_omni/diffusion/cache/teacache/extractors.py#L1784-L1790) inside a partially conditioned target.
2. **Check transitions.** [Vary only the hint](../../../../../cosmos_framework/inference/transfer_test.py#L889-L947)
   and assert equal refresh indices with separate residual buffers. Test a
   guidance interval that adds and removes a branch. [Reset all histories](https://github.com/vllm-project/vllm-omni/blob/c6da726e2eb70664f632db74d1cafb9bdc599632/tests/diffusion/cache/test_seacache.py#L300-L332)
   when the executed branches change. A scale change alone need not reset them.
   [Parallel text CFG](https://github.com/vllm-project/vllm-omni/blob/c6da726e2eb70664f632db74d1cafb9bdc599632/vllm_omni/diffusion/models/cosmos3/pipeline_cosmos3.py#L3083-L3119) can keep both branches running at scale 1.
3. **Check distributed execution.** Ranks sharing transformer collectives must
   [agree on whether to execute](https://github.com/vllm-project/vllm-omni/blob/c6da726e2eb70664f632db74d1cafb9bdc599632/vllm_omni/diffusion/cache/seacache/hook.py#L322-L366), or peers can hang.
   If a rank cannot cache, all participating ranks must take the full path.

## Precision changes the result

- **Trace the sampler first.** [Check the dtypes](https://github.com/vllm-project/vllm-omni/blob/c6da726e2eb70664f632db74d1cafb9bdc599632/tests/diffusion/models/cosmos3/test_cosmos3_pipeline.py#L2290-L2306)
  on the incoming latent, transformer input, returned prediction and next latent.
  With BF16 execution expect FP32 → BF16 → FP32 → FP32. Cast each prediction
  before subtraction. Casting the combined result cannot recover lost precision.
  Hold sampling precision fixed across cache comparisons.
- **Separate sampling gains from caching gains.** In [the September 2026 FP32 study](https://github.com/vllm-project/vllm-omni/pull/7592),
  Nano 720p image-to-video PaiBench overall rose from 82.65 to 82.75 with
  caching **off**. That comparison measures the sampler change alone.
- **If FP8 flickers**, compare BF16 and FP8 each against its own uncached run.
  Check branch alignment before changing extrapolation. On [one historical Nano
  Transfer clip](https://github.com/NVIDIA/cosmos-framework/pull/247) (GB200, September 2026),
  order 0 blurred detail, order 2 worsened flicker and a cap of 1 helped.
  The [Transfer bug](https://github.com/vllm-project/vllm-omni/pull/7939) also affected BF16 on some inputs.
  FP8 amplified it. [Cosmos Framework restored quantized caching](https://github.com/NVIDIA/cosmos-framework/pull/282)
  after guidance fixes. Treat cap 1 as a diagnostic and remeasure latency.
  If control adherence is poor even uncached, check [how text and control guidance combine](https://github.com/vllm-project/vllm-omni/blob/c6da726e2eb70664f632db74d1cafb9bdc599632/vllm_omni/diffusion/models/cosmos3/pipeline_cosmos3.py#L1484-L1505).

## Little speedup or unexpected memory use

- **Custom solver.** Use the [scheduler's actual sigma](https://github.com/vllm-project/vllm-omni/blob/c6da726e2eb70664f632db74d1cafb9bdc599632/tests/diffusion/models/cosmos3/test_cosmos3_pipeline.py#L2469-L2505)
  and the solver step index. Counting transformer calls advances time too fast
  under CFG. [Repeated or nonconsecutive indices reset history](https://github.com/vllm-project/vllm-omni/blob/c6da726e2eb70664f632db74d1cafb9bdc599632/vllm_omni/diffusion/cache/seacache/hook.py#L227-L241).
  Count bypasses separately from full evaluations. A configured cache can still
  [bypass every call](https://github.com/vllm-project/vllm-omni/blob/c6da726e2eb70664f632db74d1cafb9bdc599632/vllm_omni/diffusion/cache/seacache/hook.py#L383-L424). Search logs for
  `SeaCache input is ineligible` and check for a missing branch context or noisy target.
- **Sparse attention.** Benchmark dense and sparse attention with caching both
  off and on. Count actual full passes in each run. The [Nano FP8 sweep](../../../../../nim/cosmos3_serving/configs/generator.py#L45-L51)
  found that sparse attention needed longer sequences to win reliably with
  SeaCache enabled. A faster kernel can coincide with more full passes.
- **Large or packed inputs.** [Residual history](https://github.com/vllm-project/vllm-omni/blob/c6da726e2eb70664f632db74d1cafb9bdc599632/vllm_omni/diffusion/cache/seacache/hook.py#L526-L560)
  retains up to `sea_residual_order + 1` full-pass residuals per branch.
  [Chunking](../../../../../nim/docs/generator-optimizations.md#diffusion-caching)
  limits temporary memory. In [Multiview](https://github.com/vllm-project/vllm-omni/blob/c6da726e2eb70664f632db74d1cafb9bdc599632/vllm_omni/diffusion/cache/teacache/extractors.py#L1818-L1840),
  camera targets drive the decision, but downstream heads also consume LiDAR
  outputs. Retain all consumed rows when compacting history. Compare peak
  host and GPU memory and check every output modality.
