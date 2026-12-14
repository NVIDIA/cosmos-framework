# Action Policy and combined evaluation

The framework entry `python -m cosmos_framework.inference` accepts
`model_mode: "policy"`. The default request uses each camera's first RGB frame and
its task text to predict 16 action steps (`num_frames: 17`, 10 sampling steps).
No future RGB enters the model, and Policy does not decode or save a generated video.
The action result is in `SampleOutputs.outputs[].content.action` and `output.safetensors`.
Other action horizons retain the explicit `num_frames - 1` contract independently of
RGB tokenizer alignment. A one-step request (`num_frames: 2`) keeps `[1,D]` actions
in the receipt, saved tensor and scoring input.

Dataset evaluation runs through
`python -m cosmos_framework.evaluation.inference_eval.run` and
`Inferencer.generate_prepared_batch`. Set `dataset.model_mode` to `policy` or
`policy_id_wam`; the latter iterates Policy, inverse dynamics, WAM in that order.
Each camera's caption keeps its camera dimension inside the sample's batch dimension.
Nested training loaders can be selected by a complete loader path or an unambiguous
cohort name, including the Super and Ultra Action loader layouts used by tracked change.

`dataset.num_samples` counts distinct source windows. Selection is deterministic
(seed 42 by default) and occurs before mode expansion and replica sharding.
`dataset.mode_sample_limits` optionally caps each mode from that shared cohort.
The historical tracked change profile is:

```yaml
dataset:
  model_mode: policy_id_wam
  num_samples: 84
  mode_sample_limits:
    policy: 84
    inverse_dynamics: 84
    wam: 82
  policy_num_steps: 10
```

Without explicit caps, 84 windows produce 252 requests, following current main's
window-count semantics. ID and WAM use their existing defaults (30 steps); Policy's
step override is independent of shared sampling overrides. Keep the training experiment,
evaluation split, cohort filters and calibration assets aligned with the benchmark recipe.
This change does not modify existing benchmark callers or their recipe registry.

The evaluation writes per-mode metrics and `metrics_aggregate.json`, including the
`policy` group. Unified-v1 actions use the tracked change metrics: valid-slot action MSE,
wrist translation MSE, SVD-projected rotation error in degrees, wrist and ego RRE/RTE/ATE,
fingertip MSE and openness MSE where those components exist. Camera-slot predictions and
GT are projected from disjoint camera-major rows only at scoring. For
`compact_wrist_slots`, physical 9-wide GT is first scattered into the recorded unified
slots to match 59-wide decoded predictions; it is not denormalized a second time. Partial components,
changing or overlapping slot ownership, nonfinite values and nonzero invalid slots are
rejected. Native action layouts retain the existing action MSE metric.

The reference is legacy tracked change (`3e30bb280df`); providers are framework request,
dataset, executor, postprocessing and metric implementations. Legacy code is not a
runtime provider. CPU tests cover admission, first-frame observations, action horizon,
output artifacts, mode quotas and metrics. These tests do not establish checkpoint
numerics or GPU Policy evaluation.
