# Shared CaPE and pose availability for Cosmos multiview

`model/attention/rotary_cape.py` owns the parameter-free CaPE tensor operations:
affine `cape_last_half`, rotary translation/rotation payloads, and their Q/K
transforms. The framework uses these functions for both robotics and AV. The operations keep the original rotate-half layout, fp32 arithmetic
and output casts. V, attention masks and the existing mRoPE operation are unchanged.

The domain adapters remain separate:

| Adapter                                                                                         | Responsibility                                                                                                      |
| ----------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `data/generator/conditioning/camera_pose_sets.py` and `model/mot/attention/pose_rotary_cape.py` | Resolve sampled poses and bind camera, caption and action tokens for `camera_pose.method="rotary_cape"`.            |
| `data/generator/conditioning/rotary_cape.py`                                                    | Static AV sensor-to-rig calibration, in sampled camera order followed by LiDAR.                                     |
| `model/mot/attention/av_rotary_cape.py`                                                         | Native AV caption/control/target/padding token binding and application after mRoPE and context-parallel all-to-all. |

This does not make the AV model inherit `CamUVAModel`. The AV integration uses the shared tensor functions. It is opt-in through
`geometry_position_encoding="rotary_cape"`, with 128-dimensional heads and decomposed multiview attention.
Every multiview backend (`maskless` and the `flex_*` kernels) consumes the same pose-transformed queries and keys. Existing experiment recipes and defaults are unchanged.
The AV path applies CaPE when static calibration covers every sampled sensor,
including `lidar_to_rig` when LiDAR is present. Missing poses emit a warning and
disable the extra CaPE transform for the entire sample, leaving original mRoPE
on all of its tokens; other calibrated samples in the batch are unaffected.
Malformed supplied transforms still raise. The AV path supports calibrated front and selected surround-radar extrinsics; action CaPE remains a separate adapter.
Radar tokens share the sensor mounting pose; no polar-grid-to-XYZ projection is performed. The optional caption prefix reports pose availability.
Inference carries `multiview.sensor_rig` through the native request, packing and
control-CFG paths. Both WSM transfer and hintless I2V preserve that calibration.

For full-history causal RGB + LiDAR sampling, set `joint_ar_use_persistent_kv=true`
on a joint multiview request. Baseline and rotary CaPE geometry both use the
training mask. For CaPE, supply `multiview.sensor_rig` with the selected camera
and LiDAR extrinsics. Use one per-view caption set for the full clip.
Set `multiview.add_camera_pose_info_to_caption=true` for models trained with the pose prefix.

This path needs eager `multiview_flex_kv` replay, causal controls, no rolling
window (`rolling_kv_cache_chunks=None`, `kv_cache_inference_size=None`) and
`attention_sink_size=0`. Each guidance branch caches clean keys after mRoPE
and, when enabled, CaPE at the original sensor positions. Each new chunk
attends to all eligible earlier chunks under the training mask. Cache memory
grows with clip length. Radar and segmented prompts do not use this path.

Every joint chunk must contain both RGB frames and LiDAR sweeps, including
the final chunk. A shorter final chunk is valid if it still contains both.
If a chunk contains only one sensor, set `joint_ar_use_persistent_kv=false`
for full-prefix replay. The cache rejects a single-sensor tail without
falling back automatically.

For mixed camera counts, the attention mask assigns LiDAR a view ID after the
batch's widest camera rig. The AV adapter maps that ID to the LiDAR calibration
after each sample's own cameras. Control and target tokens use the same sensor
pose, including when other samples have no LiDAR. The mask's view IDs stay unchanged.

## Missing poses and caption prefixes across domains

The same policy applies to AV and robotics CaPE adapters. If any pose required by
the retained sensors or action streams is missing, all tokens of that sample keep
their original mRoPE, and a `RuntimeWarning` identifies the fallback. Other samples
in the packed batch keep their own CaPE transforms. This includes robotics I2V,
FDM, Policy, WAM and IDM; the rule does not depend on whether action is an input or
a target. Malformed supplied poses still fail validation rather than being treated
as missing. Missing actions or images are not replaced by this fallback.

CAM UVA loaders explicitly set `camera_pose_available=False` before constructing
identity placeholders. If any pose input is present but a required tensor is
missing without that marker, training and serving raise instead of silently
disabling CaPE. Batches from other loaders with none of the pose inputs or the
availability marker use the identity dispatch without a warning or a fallback
count. On the AV path, a missing batch-level `camera_geometry` field is an error;
loaders must retain one entry per sample, using `None` for absent geometry.
Per-record missing camera/LiDAR extrinsics still use whole-sample fallback, while
malformed supplied transforms still raise.

The shared caption text is:

```text
Camera pose information: available.
<existing rig description and caption>
```

Use `unavailable` when the required pose set is incomplete. An identity placeholder
does not count as measured pose information. Existing rig descriptions and captions
are preserved; the new prefix does not insert AV camera names into robotics data.

| Data path                                                     | How to enable the caption line for a new training recipe                                                                     |
| ------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| Framework multiview Lance / WebDataset / wrist-camera dataset | `add_camera_pose_info_to_caption=True`                                                                                       |
| Robotics CAM UVA                                              | `model.model_tokenization_config.caption_tokenizer.add_camera_pose_info_to_caption=true` in the composed CAM UVA data config |

The framework augmentor accepts static rig extrinsics and valid per-frame camera
poses from non-AV domains. CAM UVA checks every selected RGB/latent view and active
action mount before constructing identity placeholders. Its caption token-budget
estimate, training input and serving input use the same prefixed text. Serving
accepts absent camera start poses, while still requiring its observations and action
inputs. Native AV inference uses `multiview.add_camera_pose_info_to_caption=true`.

The caption option remains off in existing defaults so loading an older checkpoint
does not silently change its prompts. The four new AV recipes enable it for both
CaPE and mRoPE controls; other new recipes can enable it regardless of domain or
position encoding. This is shared behavior, not a change to the current production
recipe. The pose adapters still support their existing modalities and coordinate
conventions; this change does not add action or radar support to the AV adapter.

## Why the mask-item method exists

George's wrapper-method question on tracked change
concerns `_multiview_sensor_mask_items`. The instance method is an override point:
the base implementation calls the module-level builder, while
`CamUVAStreamViewNetworkMixin` replaces action items with their mount-camera
bindings. For DROID, trajectory and gripper are two streams on the same wrist
camera. Treating their block indexes as camera indexes would bind them incorrectly.
Calling the module-level function directly from attention preparation would bypass
this override. The hook is retained and documented; no second mask implementation
is introduced.

## How unequal action and video lengths align

George's alignment question on tracked change
is resolved by the existing shared clock, not by requiring T-1 action frames and
T camera frames. The robotics adapter places raw step `i` at latent frame
`ceil(i / temporal_compression_factor)`; step zero is at frame zero. Its mask time
is that latent frame multiplied by `seconds_per_frame`.

For 15 Hz actions/video and 4x temporal compression:

| Raw action steps | Latent frame | Mask time |
| ---------------- | ------------ | --------- |
| 0                | 0            | 0 s       |
| 1–4              | 1            | 4/15 s    |
| 5–8              | 2            | 8/15 s    |
| 29–32            | 8            | 32/15 s   |

A policy sample can therefore have one observed video frame and 33 action steps.
A 31-step action chunk has a partial last latent group. Stream length sets the
horizon; mount view, frame offset and frame period set alignment. Existing tests
`test_a_streams_steps_set_its_frames_not_the_clip` and
`test_items_at_a_view_may_cover_other_frames_of_its_clock` cover these cases.
This change documents the rule without changing masks or timestamp validation.

## Refactor verification

The original robotics and AV calculations were compared with
the shared functions using CPU Torch 2.10.0, seed 704, seven random rigid poses
and Q/K/V tensors of shape `[7, 3, 128]`. Both FP32 and BF16 were tested.

| Original implementation | Methods                         | Maximum absolute difference: payload / attention output / Q,K,V gradients |
| ----------------------- | ------------------------------- | ------------------------------------------------------------------------- |
| Robotics                | `rotary_cape`, `cape_last_half` | 0 / 0 / 0 in both dtypes                                                  |
| AV                      | `rotary_cape`                   | 0 / 0 / 0 in both dtypes                                                  |

The tests also cover native AV packing, camera order, LiDAR dropout, per-view and
shared captions, control-CFG geometry preservation, calibration request handling,
and robotics config pickle identity. The CPU compiled test uses
`torch.compile(backend="aot_eager", fullgraph=True)` and compares outputs and
gradients with eager execution. The AV GPU dispatch/Inductor test remains an L1
test; CPU results do not establish GPU kernel, distributed training or full
checkpoint-resume parity. No parameters or buffers are added by the shared core.

## Retired generator geometry encodings

The unified generator supports ordinary mRoPE (`baseline`) and CaPE (`rotary_cape`).
Generator PRoPE/RigRoPE implementations, their preparation fields, configuration
selectors and algorithm-specific tests have been removed. Shared calibration,
ray unprojection, pose-sidecar sampling and ordinary mRoPE remain in their shared
owners; CaPE math lives in `model/attention/rotary_cape.py`.

Saved baseline/CaPE configurations may still contain unused `prope_*`/`rigrope_*`
fields; the existing checkpoint-config upgrade removes those fields. A saved
configuration selecting a retired encoding fails explicitly and requires its
original implementation. It is never silently interpreted as baseline or CaPE.
The independent MTV tokenizer PRoPE implementation is still used and is unchanged.

## Missing-pose training telemetry

The `cape_pose_stats` callback is enabled in the framework's `basic` callbacks and
`cam_uva_basic`. Every 100 optimizer steps, and at normal training end, it reports
CaPE coverage to W&B and prints a domain summary. Expected missing poses and
unclassified fallbacks also produce a dataset warning with up to three sample IDs
and reasons per reporting interval. The original first-occurrence warning remains.
Models with CaPE disabled do not collect these statistics or enter their reporting
collective. Participation follows the model configuration on every rank; enabled
CP replicas still participate even when they own no local counts.

Recipes with a custom callback list, including older Ultra action recipes that
do not select either group, must add
`cosmos_framework.callbacks.cape_pose_stats.CapePoseStats(every_n=100)`
before the W&B callback so the final partial interval is flushed before W&B closes.
This change does not modify already running training processes.

Look under `train_cape_pose/window/{all,domain,dataset}/...` for interval counts
and `train_cape_pose/since_start/...` for totals since this process started:

- `samples`, `cape_samples`, `cape_fraction`: consumed sample exposures and the
  fraction with a complete pose set used by the CaPE path.
- `expected_samples`, `missing_expected_samples`, `missing_expected_fraction`:
  missing poses among samples whose source declares poses expected. Deliberate
  dropout is excluded from this denominator. A zero denominator produces no ratio.
- `dropout_samples`: geometry deliberately withheld by augmentation.
- `unposed_samples`: fallback on a source explicitly configured without geometry.
- `unknown_fallback_samples`: fallback on a source that has not declared whether
  poses are expected. These remain visible and are not treated as normal unposed data.

Lance multiview loaders publish `camera_pose_metadata` per sample. Geometry is
expected when `load_camera_geometry` is enabled and the row is inside the configured
`camera_geometry_dataset_ids` population (all rows if unrestricted), regardless of
whether its sidecars are actually present. The wrist loader uses its geometry-loading
setting. Sources excluded by this policy are reported separately. Actual availability
comes from the complete retained sensor pose set, including LiDAR where present;
an identity transform does not imply missing calibration.

Domain/dataset labels come from row provenance or `LanceMultiviewDatasetSpec.data_domain`;
unknown domains stay `unknown`, never inferred from a camera rig or dataset name.
The cam_uva adapter expects poses for every retained view/action mount and provides
its dataset/episode identity. It does not assert a domain from its name, so its
per-dataset metrics are under `unknown` unless the batch supplies a domain label.
Other adapters can supply `camera_pose_metadata` entries with `domain`, `dataset`,
`sample`, `expected` (bool), `dropout` (bool), and optional `reason`.

Observations travel with the encoded CP payload and are counted at completed
microbatch boundaries, once per CP group; DP groups contribute their distinct
samples. Gradient accumulation contributes every microbatch, while repeated
forwards, sampling and callback re-entry do not add counts. Repeated sampling of the
same clip in different training steps counts again: these are training exposures,
not an inventory of unique dataset rows. Already rejected/skipped loader rows are
not consumed samples and remain in the loader rejection logs.

`tracking_start_iteration` marks the beginning of the current process. The totals
reset on resume; interval W&B history remains available across restarts. The monitor
does not change fallback behavior, training masks, sampling, weights or loss.
