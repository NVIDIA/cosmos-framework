<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: OpenMDW-1.1 -->

# Metric selection and decision rules

Read this when selecting an evaluator, interpreting its signal, or choosing a trade-off. Reuse an existing evaluator or a user-supplied command/callable; the ranker consumes its recorded scores and does not execute arbitrary evaluator code.

## Define what the metric measures

For each metric, record:

- its name, implementation/entry point, pinned package/model revision, and units;
- direction (`min` or `max`) and any valid numeric range;
- required inputs and target: generated `baseline`, `ground_truth`, conditioning `input`, or `none`;
- decoding, normalization, frame sampling, region selection, and other preprocessing;
- per-case score definition and aggregation across cases; and
- intended behavior it should detect and known limitations observed during the pilot.

The target has a stable content hash. For a structured prompt, action sequence, or multiple inputs, hash a canonical manifest including constituent content hashes. For a reference-free evaluator use null, not a fabricated target. Keep the generated baseline for matched timing and visual review even when the metric uses another target.

Examples of choices to discuss, not automatically installed metrics:

| User objective                           | Possible measurement                              | Pilot check                                                                                                |
| ---------------------------------------- | ------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| Reproduce the baseline's pixels          | MSE or PSNR against aligned baseline frames       | Does alignment dominate the score? Does background hide the relevant motion?                               |
| Preserve perceptual appearance           | A user-selected perceptual distance               | Does its preprocessing preserve the detail the user cares about?                                           |
| Match prompt or input semantics          | An embedding similarity using a specified encoder | Can it distinguish the relevant changes, rather than assigning similar scores to visibly different motion? |
| Follow motion or structured conditioning | A task-specific tracker/error/success evaluator   | Are coordinates, timing, regions, units, and failure behavior defined?                                     |
| Improve intrinsic visual quality         | A reference-free evaluator                        | Does the score agree with review on this use case?                                                         |

A metric being available does not establish its usefulness. Try contrasting pilot outputs and inspect per-case scores alongside clips. Flat scores, inconsistent rankings across repeats, or disagreement with the intended behavior should be reported before expanding the search. User-selected metrics remain visible even if a complementary metric is added. Do not claim a universal ranking of metric quality from one pilot.

## Scalar helper boundary

The ranker supports finite, signed per-case scalar scores and `mean`, `median`, or `worst` aggregation. `worst` means maximum for a minimized metric and minimum for a maximized metric. It does not assume RGB, nonnegative error, a particular embodiment, or a common scale across metrics. All declared metrics participate in the Pareto frontier; retain diagnostic-only measurements in evaluator artifacts outside `metric_definitions`.

For a dataset-level metric that cannot be decomposed into per-case scores, use its evaluator's documented population and aggregation and report its result separately. Do not invent per-case scores or claim the scalar helper handles arbitrary distribution metrics. Explain any additional data or evaluation cost before running it.

Keep metric-specific math in the evaluator. For RGB24 pixel similarity, `video_metrics.py` returns whole-clip and first-frame-excluded MSE and PSNR. Exact-match PSNR is infinite, represented by `null` plus `exact_match: true`. The ranker rejects null/nonfinite scores. When the baseline is the target, use finite MSE for ranking and show PSNR from the helper; an explicit PSNR floor `p` is equivalent to MSE ceiling `255**2 * 10**(-p/10)` for the same pixels. Preserve sufficient numeric precision at the boundary. Do not replace infinity with an invented finite score. Record whether a reported aggregate is mean per-case PSNR or PSNR derived from mean MSE; these are different definitions. The ranker does not convert between them.

## Selection policies

Store `selection` with each ranking, and keep earlier decision records when the user changes it. Limits apply to the declared aggregate unless `scope: "each_case"` is chosen. `max_seconds` limits mean per-case median warm latency, not every request or a latency percentile.

| Policy              | Required choices                                           | Behavior                                                                                                     |
| ------------------- | ---------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `explore` (default) | None                                                       | Report results and frontier, with no selected/recommended recipe. Optional constraints can mark feasibility. |
| `fastest_feasible`  | At least one metric constraint and rationale               | Minimize latency among results satisfying all constraints.                                                   |
| `best_metric`       | Metric name and rationale; optional latency/quality limits | Optimize that metric in its declared direction, breaking ties by latency.                                    |
| `user_choice`       | Candidate ID and rationale; optional limits                | Select that exact candidate after the user chooses the trade-off. `baseline` is a valid ID.                  |

For example, minimizing latency subject to a case-specific metric ceiling:

```json
{
  "policy": "fastest_feasible",
  "rationale": "The user accepted this limit after inspecting the pilot.",
  "constraints": {"pixel_mse": {"max": 125, "scope": "each_case"}}
}
```

The number above is an illustrative user preference. A user who instead wants the highest task score under 200 seconds can use:

```json
{
  "policy": "best_metric",
  "metric": "task_score",
  "max_seconds": 200,
  "rationale": "Optimize task success within the user's warm latency budget."
}
```

`shortlisted_id` is the policy's numerical choice. `recommended_id` additionally requires visual passes for all cases and acknowledgment of observed baseline repeat variation. Automatic policies choose the best qualifying reviewed result, which may differ from the shortlist; `user_choice` never substitutes another candidate. A slower result or the baseline is valid when it satisfies the chosen policy. Pending/failed reviews, incomplete coverage, or unmet constraints can leave the recommendation empty.

Preserve all complete rows for review. Numerical dominance does not override a failed visual review, and a user can select a numerically dominated but visually preferred result. Do not invent composite speed/quality ratios or weights; metrics with different units remain separate objectives.
