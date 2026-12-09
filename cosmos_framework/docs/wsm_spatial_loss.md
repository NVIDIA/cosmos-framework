# WSM-guided latent loss weighting

This opt-in feature weights RGB flow-matching loss using the rendered WSM controls.
The implementation is self-contained in `cosmos_framework`; it does not require the
Auto post-training branch, RDS-HQ annotations, custom sampling, or its dataloader.
Existing experiments retain their unweighted loss because
`executor.config.spatial_loss` defaults to `None`.

## Example experiment

Registered name: `cosmos3_nano_joint_mads1m_urban_wsm_spatial_loss`.

It derives from `cosmos3_nano_joint_mads1m_urban_i7000_exact04_drop20_lidar10_128n`.
Camera selection, mixed resolutions, FPS/frame windows, LiDAR, captions, optimizer,
schedule and parallelism stay inherited. The new run starts from the released
`joint_mads1m_caption_mix_tier1_qwen_env_i15000_seed0/iter_000020000` EMA, with fresh
training state. It does not resume the parent's urban-7k optimizer state.
The matched unweighted control is
`cosmos3_nano_joint_mads1m_urban_wsm_spatial_loss_control`. Both arms use the same
builder, initializer, data and training settings; only the job name and WSM policy
differ. Both start at step zero and run 20,000 updates: 2,000 warmup updates to
5e-5, then linear decay to 1e-5 at step 20,000. Use matched runtime overrides,
sampling seeds and evaluation inputs for comparisons.

From the repository root in a configured framework environment:

```bash
python -m cosmos_framework.scripts.training.train \
  --config=cosmos_framework/configs/base/config.py \
  --experiment-module=cosmos_framework.configs.base.experiment.generator.multiview.av.wsm_spatial_loss \
  --dryrun -- experiment=cosmos3_nano_joint_mads1m_urban_wsm_spatial_loss
```

Use the usual framework launcher and the parent's allocation topology for training.
The recipe does not include H100 adaptation or a cluster launch script.
`checkpoint.load_path` can be overridden with another compatible initializer.

## Policy and normalization

| Region                                       | Config field    | Raw weight |
| -------------------------------------------- | --------------- | ---------: |
| Background                                   | `background`    |       0.25 |
| Ordinary foreground                          | `foreground`    |          1 |
| Specifically colored signs                   | `specific_sign` |          4 |
| Known lights, including recognized off faces | `known_light`   |          4 |
| Unknown-gray light faces                     | `unknown_light` |          4 |
| Generic bright-blue signs                    | `generic_sign`  |          4 |

Override these under `executor.config.spatial_loss.group_weights`. The multiview
dataset's `wsm_loss_config` controls palette matching and the mask grid. A recipe
provides both settings to enable weighting. Other data loaders can provide their
own region masks under `vision_spatial_presence`. Use a boolean `[G,V*T,LH,LW]`
tensor per sample, in camera-major order, aligned with the final target frames
and latent spatial grid. Configure `group_names` in mask channel order and
`group_priority` as a mapping from each non-fallback group to an integer.
Higher priorities win, then higher weights, then earlier channels.

For each RGB target latent frame, the spatial term is

```text
sum_over_channels_and_cells(weight * squared_velocity_error)
-----------------------------------------------------------
               channels * sum_over_cells(weight)
```

Existing noise-time weighting, conditioning masks and item reduction remain in
effect. The raw weights specify relative emphasis; multiplying every weight by
the same constant leaves the loss unchanged. An all-zero-weight frame contributes
zero with no direct gradient and does not produce NaN.

## Data path

1. The normal decoder produces the same RGB and WSM conditioning pixels as before.
2. When resizing is necessary, an additional decode of the same in-memory WSM bytes reads selected frames at
   native resolution, in chunks of at most 16 frames; no extra cloud download is
   required. It classifies colors before image resizing and preserves
   small decoded targets that might disappear after resizing. This extra read and
   mask computation have a CPU cost; measure that cost with the intended rig and
   frame window before scaling. Already-native frames are reused, and decoder
   validation reuses the masks rather than recomputing them.
3. Class-presence planes are projected conservatively through the same resize/crop
   geometry to the latent spatial grid. No class-ID averaging is used.
4. After joint sensor alignment, masks follow the formatter's final RGB frame IDs.
   The first frame is kept separate; subsequent groups of four frames form causal
   temporal bins. Camera boundaries are never pooled together. The defaults target
   Wan's 4x16x16 compression; incompatible latent dimensions fail explicitly.
5. Each cell receives one group's weight. Higher-weight sign/light targets win;
   ties prefer specific signs, then known lights, then generic signs. Unknown light
   faces win over ordinary foreground/background only when no target is present.
   This semantic priority is independent of foreground/background weights: zero
   or low target/unknown weights intentionally suppress those cells. It is not a
   global maximum over all six weights.
6. Only the last RGB item in each sample is weighted. `[WSM, RGB]` controls remain
   unweighted; `[RGB]` samples after control dropout retain masks computed earlier.
   LiDAR and other modality losses are unchanged.

The Lance multiview factory accepts the same `wsm_loss_config` for rendered WSM-only controls. It reuses this
native decoder/classifier/alignment path; derived controls, control mixtures and RGB identity controls are rejected.
Auto v2 enables masks only on its multiview control sources, including radar-bearing samples. Its executor sets
`allow_unweighted_batches=True` so editing and short-radar task batches retain uniform RGB loss. The default is
`False`, preserving required-mask validation for dedicated spatial-loss experiments. A requested control mask that
cannot be prepared still fails in the dataset; the hybrid option does not suppress mask preparation errors.

Static output-grid and temporal-compression errors fail during dataset construction.
Additional native-WSM decode/classification failures raise `WSMPreparationError`
instead of silently discarding otherwise usable training clips. Ordinary base
video decode errors retain the loader's existing handling.

The six-region classifier preserves the latest Auto `lightnet_v2` policy, including
competition against road/lane colors and housing/interior checks for dark/gray light
faces. These are color proxies, not exact object labels: codec/antialiasing errors
and palette ambiguity remain possible. Weighting a latent cell boosts everything
represented by that cell, not just the sign/light pixels.

## Code and checks

- Shared policy: `configs/base/defaults/spatial_loss.py`.
- WSM policy and native masks: `datasets/generator/multiview/wsm_spatial_config.py` and `wsm_spatial.py`.
- Decoder/final-frame alignment: `datasets/generator/multiview/multiview_dataset.py`.
- Target ownership/reduction: `trainer/pipelines/mot/spatial_loss.py`, `losses.py`,
  and the MoT executor. The normal CP batch payload carries the masks' latent weights.
- Detached diagnostics: `spatial_loss_share/*` and `spatial_loss_weight_share/*`. These are
  contribution shares, not unweighted regional validation metrics; no evaluation
  callback or W&B campaign is added.
- `flow_matching_loss_vision_uniform` evaluates the same predictions with uniform
  spatial weights, while retaining the baseline noise-time weighting, conditioning
  masks and item reduction. It is detached and does not change gradients. Compare
  it with the control's `flow_matching_loss_vision`; the weighted arm's ordinary
  `flow_matching_loss_vision` reports its weighted objective. This metric alone
  does not establish regional or perceptual improvements.

Focused tests cover palette collisions and housing guards, small targets,
crop/camera boundaries, original decoder pixels, sensor-window alignment, control
dropout, normalization/gradients, executor wiring and one real recipe composition.
CPU checks do not qualify full-model GPU training or performance.

## Evaluation considerations

Presence pooling can expand a tiny target to an entire spatial/temporal latent
cell. Inspect region weight shares and representative masks early, including
palette collisions. A minimum occupancy threshold would trade away small-target
recall and is not enabled implicitly. Evaluate full-frame quality as well as
sign/light precision and recall: down-weighting WSM background can affect buildings,
vegetation and other real content that is absent from the rendering. Use a fixed
held-out comparison set; training-loss curves use changing samples and noise.
