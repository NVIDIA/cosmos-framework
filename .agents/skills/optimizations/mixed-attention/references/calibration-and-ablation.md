# Calibrate attention and validate final quality

Finding the fastest acceptable assignment of kernels to layers and steps remains an open problem. Use local errors to prioritize experiments. Make deployment decisions from paired final outputs and measured latency.

## 1. Define the comparison

Freeze the checkpoint, sampler, guidance, seeds, conditioning, shape, precision and parallel configuration. Pick quality tolerances before looking at results. Separate calibration prompts from held-out evaluation prompts. Include difficult cases such as small moving objects, occlusions and camera motion. Cover both sides of the proposed token cutoff.

For a first Nano screen, use 32 representative prompts and 35 steps with the first ten dense. These are example settings. For another model, check where its schedule spends time and which roles carry conditioning first.

## 2. Screen on the dense trajectory

For each representative shape, discard candidates that consistently lose to dense after including block selection. For the remaining candidates, collect paired outputs on steps 10–34 in the example above.

```text
for each eligible attention call:
    reference = dense(Q, K, V, mask, scale)
    for each compatible candidate:
        trial = candidate(Q, K, V, mask, scale)
        error = sum((trial - reference)^2) / max(sum(reference^2), epsilon)
        record(prompt, seed, shape, step, role, layer, guidance_branch, candidate, error)
    return reference
```

Accumulate in FP32 over valid tokens. Record near-zero reference norms separately. This relative MSE is squared relative L2. Summarize mean, p95, maximum and sample count per layer and candidate. Inspect the worst prompts and steps before aggregating across shapes. Keep instrumentation outside compiled model code and out of timing runs.

Returning the dense output gives every candidate identical inputs. It also suppresses accumulated drift. A low average can hide a brief conditioning failure. Even uniformly small local errors may steer later denoising toward a different result.

## 3. Test causality on complete generations

| Comparison                                                | Question                                            |
| --------------------------------------------------------- | --------------------------------------------------- |
| Flash-only vs Sage on all generation calls                | Does reduced precision alone affect quality?        |
| Flash-only vs Flash + sparse                              | What changes when blocks are omitted?               |
| Flash + sparse vs Sage + sparse                           | What do the remaining dense calls contribute?       |
| Failing recipe vs the same recipe with one group restored | Does restoring that group recover the failed cases? |

For a concrete Nano ablation, start with all six exceptions intact. Allow sparsity in layer 22 alone on eligible steps. Repeat independently for the remaining exceptions. Conversely, if an aggressive layout fails, restore groups such as {1, 2}, {22} and {31, 32, 33}, then split any group that recovers quality. Include low-error layers in the search. If individual changes pass but their combination fails, test pairs and retain the last passing combination.

Keep the dense kernel fixed during layer tests. Then sweep prefix length, target sparsity and cutoff separately. Recheck the combined winner on held-out prompts. Record regressions by domain alongside aggregate PAI-Bench scores and inspect the worst paired videos.

## 4. Qualify transfer separately

Keep the published recipes dense for transfer. In an experimental copy, change only the named transfer schedule. Use identical source videos, controls and seeds. Compare control adherence frame by frame, temporal stability and final visual quality against dense transfer. For example, measure deviation from a supplied trajectory during and after occlusion. Report results by control type. Without an agreed fidelity criterion or adequate coverage, retain dense transfer.

## 5. Report the decision

Run baseline and candidate sequentially on the same hardware with matching compiler and parallel settings. Exclude one warmup and retain three raw measurements per configuration. Report median and range, repeat close baselines and check kernel dispatch separately. Compare output hashes first, then numerical errors and quality metrics for differing outputs. Save the exact JSON, software revisions, hardware, seeds, sample counts and worst failures. State which configurations remain untested.
