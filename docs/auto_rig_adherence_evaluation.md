# Auto Custom-Rig Adherence Evaluation

`cosmos_framework.scripts.evaluate_auto_rig` measures multi-view epipolar consistency for Cosmos3
Auto (`Transfer-Auto` and `Sim-Auto`) outputs under a fixed camera rig. For every overlapping
camera pair, it rectifies matched 2D correspondences from supported lens models (`ftheta`,
`pinhole`, `fisheye`) onto a shared virtual pinhole plane (`960×540`, `120°` HFOV by default) and
reports **two** Sampson errors on the exact same eligible correspondences:

- **Requested-rig Sampson error (`requested_rig_sampson`, \(F_{\text{req}}\))**: computed directly
  from the user-requested camera intrinsics, evidence-backed media-to-output affine, and fixed
  relative extrinsic pose \(T_{01} = T_0^{-1} T_1\) (invariant to overall baseline scale).
- **Fitted Sampson error (`fitted_sampson`, \(F_{\text{fit}}\))**: estimated from the observed 2D
  correspondences via deterministic Hartley-normalized 8-point RANSAC over unique rectified matches,
  followed by bounded-SVD consensus refit and rank-2 projection.

Reporting \(F_{\text{fit}}\) alone only checks whether the generated views are internally
self-consistent under *some* camera rig; a run that ignores a custom rig and reverts to a default
rig can still achieve a low \(F_{\text{fit}}\) error. Comparing \(F_{\text{req}}\) against
\(F_{\text{fit}}\) isolates custom-rig adherence from general multi-view correspondence quality:

| `requested_rig_sampson` | `fitted_sampson` | `adherence_gap_mean_px` | Interpretation                                                                                   |
| ----------------------- | ---------------- | ----------------------- | ------------------------------------------------------------------------------------------------ |
| Low (~1 px)             | Low (~1 px)      | Near 0 px               | Generated views are geometrically consistent and adhere to the requested custom rig              |
| High                    | Low              | Large positive          | Views are internally consistent under a *different* effective rig (custom rig drift or mismatch) |
| High                    | High             | Near 0 px               | Multi-view geometric inconsistency or noisy correspondences                                      |
| `null` (`unscorable`)   | `null`           | `null`                  | Insufficient overlap/matches, planar scene degeneracy, epipole singularity, or missing metadata  |

## Quick start

### 1. Define a custom rig (`configs/custom_rig.json`)

```json
{
  "calibration_in_media_domain": true,
  "geometry_units": "meters",
  "cameras": {
    "camera_front_wide_120fov": {
      "camera_model": "ftheta",
      "bw_poly": [0.0, 0.0010416667, -1e-8, 0.0],
      "cx": 960.0,
      "cy": 540.0,
      "width": 1920,
      "height": 1080,
      "extrinsic": {
        "translation": [1.6, 0.0, 1.5],
        "quaternion": [1.0, 0.0, 0.0, 0.0],
        "quaternion_order": "wxyz",
        "direction": "sensor_FLU_to_vehicle_FLU"
      }
    },
    "camera_cross_left_120fov": {
      "camera_model": "ftheta",
      "bw_poly": [0.0, 0.0010416667, -1e-8, 0.0],
      "cx": 960.0,
      "cy": 540.0,
      "width": 1920,
      "height": 1080,
      "extrinsic": {
        "translation": [1.2, 0.45, 1.5],
        "quaternion": [0.9659258, 0.0, 0.0, 0.258819],
        "quaternion_order": "wxyz",
        "direction": "sensor_FLU_to_vehicle_FLU"
      }
    }
  }
}
```

### 2. Validate rig and sample readiness (`doctor`) and score native Auto outputs

`--sample-dir` reads `sample_outputs.json` (`outputs[0].content.vision_files_by_camera`) and probes
pre-crop WSM source video headers from `args.multiview.views[*].control_path` (never substituting
`vision_path` or output-sized `control_files_by_camera`). Every camera listed in
`sample_outputs.json` must be present in the supplied rig (to score a subset of views from a larger
sample against a partial rig, pass `--view CAM=PATH` or `--views-map`):

```shell
python -m cosmos_framework.scripts.evaluate_auto_rig doctor \
  --sample-dir outputs/transfer_auto/custom_rig_2cam \
  --rig configs/custom_rig.json

python -m cosmos_framework.scripts.evaluate_auto_rig \
  --sample-dir outputs/transfer_auto/custom_rig_2cam \
  --rig configs/custom_rig.json \
  --save-correspondences outputs/transfer_auto/custom_rig_2cam/correspondences.npz \
  --output-json outputs/transfer_auto/custom_rig_2cam/rig_sampson_report.json
```

### 3. Score 7-view RDS-HQ `.ftheta_intrinsic.tar` / `.pose.tar` or Parquet camera sidecars

```shell
python -m cosmos_framework.scripts.evaluate_auto_rig \
  --sample-dir outputs/transfer_auto/daytime_scene \
  --ftheta-tar clip.ftheta_intrinsic.tar \
  --pose-tar clip.pose.tar \
  --resize-policy mads_center_crop \
  --output-json outputs/transfer_auto/daytime_scene/rig_sampson_report.json

python -m cosmos_framework.scripts.evaluate_auto_rig \
  --views-map views.json \
  --parquet-sidecars sidecars_dir/ \
  --output-json outputs/parquet_sampson_report.json
```

By default, `--pose-rig-mode verify_fixed` requires at least two distinct shared pose instants per
pair (`episode_time_ns` on `pose.parquet`, `frame_index` on `.pose` tars) and verifies rigid
relative transforms within `1e-3 m` and `1e-3 rad`. Pass `--pose-rig-mode single_frame_snapshot`
for single-frame static pose exports. Equal-tile stacked videos can also be scored via
`--grid-video stacked.mp4 --grid-layout 2x3 --grid-cameras CAM0,CAM1,...`, using `--matcher sift`
(default) or `--matcher orb`.

### 4. Replay versioned correspondences (`schema_version = "1.0"`) and batch manifests

Replaying `--correspondences` runs on CPU with NumPy, PyTorch, and PyArrow only (zero `cv2` or `av`
required), automatically inheriting saved `evaluation_config` thresholds, `pose_rig_mode`, view
affines, and selected pairs unless explicitly overridden on the CLI. When replaying against a
different `--rig` whose calibration dimensions or mapping changed, pass
`--recompute-calibration-affine` so view affines are recomputed instead of reusing the original
rig's saved `output_from_calibration`:

```shell
python -m cosmos_framework.scripts.evaluate_auto_rig \
  --correspondences outputs/transfer_auto/custom_rig_2cam/correspondences.npz \
  --rig configs/custom_rig.json \
  --output-json outputs/transfer_auto/custom_rig_2cam/replay_report.json
```

Pass `--manifest samples.jsonl` for multi-sample evaluation (`sample_macro`, `pair_macro`, and
`match_micro` aggregate strictly over `"scored"` items). In manifest JSON reports (distinct from
individual replay correspondence bundles), top-level `rectified_target` is derived from the scored
samples' effective pinhole intrinsics (or all samples when none are scored); when scored samples
span multiple distinct rectification targets, top-level `rectified_target`, `sample_macro`,
`pair_macro`, and `match_micro` are `null`, `cross_target_aggregate_reason` explains why, and
per-target summaries are reported in `aggregates_by_rectified_target`. Top-level
`evaluation_config` is populated when the relevant samples share one identical effective
configuration, and `null` otherwise (individual sample configs always remain in `samples[*].evaluation_config`).

## Calibration-to-output mapping policies

| `--resize-policy`  | Behavior                                                                                                                                              |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `auto_center_crop` | Default. Requires positive media-domain evidence (`media_size`, WSM `control_path` header, or `calibration_in_media_domain`), then composes Auto crop |
| `mads_center_crop` | Applies MADS RDS-HQ full-frame calibration-to-media mapping (including `-0.25 px` shifts) followed by Auto resize and center crop                     |
| `wsm_scale`        | Direct top-left origin pure scale `diag(W_obs / W_cal, H_obs / H_cal, 1)`                                                                             |
| `pixel_center`     | Direct pixel-center pure scale mapping `(-0.5, W_cal - 0.5)` to `(-0.5, W_obs - 0.5)`                                                                 |
| `exact`            | Explicit identity policy requiring `(W_obs, H_obs) == (W_cal, H_cal)`                                                                                 |

## Frame synchronization and exit codes

- `--frame-sync auto_strict` (default): enforces per-frame pairwise PTS alignment (`pts_strict`,
  default tolerance `0.5 / nominal_fps`) on video streams without subtracting initial stream
  offsets (pass `--start-offset-sec CAM=SEC` or `--frame-sync index` when container PTS is absent),
  and enforces exact filename stem equality (`stem_strict`, or `intersect_ids`) on image folders.
- Exit code `0`: at least one camera pair is `"scored"` (`"ready"` for `doctor`), or
  `--allow-unscorable` was passed.
- Exit code `2`: zero pairs are `"scored"` (`"unscorable"` or `"no_overlapping_pairs"`).
- Exit code `1`: invalid CLI arguments, missing files, schema error, or synchronization mismatch.
