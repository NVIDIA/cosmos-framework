# Auto Custom-Rig Adherence Evaluation

`cosmos_framework.scripts.evaluate_auto_rig` measures multi-view epipolar consistency for Cosmos3
Auto outputs under a fixed camera rig. For every overlapping camera pair, it rectifies matched 2D
correspondences from arbitrary supported lens models (`ftheta`, `pinhole`, `fisheye`) onto a shared
virtual pinhole plane and reports **two** Sampson errors side by side:

- **Requested-rig Sampson error (`requested_rig_sampson`, \(F_{\text{req}}\))**: computed directly
  from the user-requested camera intrinsics, media-to-output crop/scale affine, and fixed relative
  extrinsic pose \(T_{01} = T_0^{-1} T_1\).
- **Fitted Sampson error (`fitted_sampson`, \(F_{\text{fit}}\))**: estimated from the observed 2D
  correspondences via deterministic Hartley-normalized 8-point RANSAC on unique rectified matches,
  followed by consensus refit and rank-2 projection.

Reporting \(F_{\text{fit}}\) alone only checks whether the generated views are internally
self-consistent under *some* camera rig; a model that ignores a custom rig and falls back to its
training rig can still achieve a low \(F_{\text{fit}}\) error. Comparing \(F_{\text{req}}\) against
\(F_{\text{fit}}\) isolates custom-rig adherence from general multi-view correspondence quality:

| `requested_rig_sampson` | `fitted_sampson` | `adherence_gap_mean_px` | Interpretation                                                                                   |
| ----------------------- | ---------------- | ----------------------- | ------------------------------------------------------------------------------------------------ |
| Low (~1 px)             | Low (~1 px)      | Near 0 px               | Generated views are geometrically consistent and adhere to the requested custom rig              |
| High                    | Low              | Large positive          | Views are internally consistent under a *different* effective rig (custom rig drift or mismatch) |
| High                    | High             | Near 0 px               | Multi-view geometric inconsistency or noisy correspondences                                      |
| `null` (`unscorable`)   | `null`           | `null`                  | Insufficient overlap/matches, planar scene degeneracy, or unresolved media/pose metadata         |

## Quick start

### Score an Auto `sample_outputs.json` run with a rig JSON

When `sample_outputs.json` includes WSM `control_path` videos, `auto_center_crop` reads the
full-frame conditioning canvas dimensions from `control_path` headers (never `vision_path`). When
evaluating calibrated rigs whose intrinsics are already in the input media pixel domain, pass
`--assume-calibration-is-media` or set `"calibration_in_media_domain": true` in `rig.json`:

```shell
python -m cosmos_framework.scripts.evaluate_auto_rig \
  --sample-outputs outputs/transfer_auto/daytime_scene/sample_outputs.json \
  --rig rig.json \
  --assume-calibration-is-media \
  --output-json outputs/transfer_auto/daytime_scene/rig_sampson_report.json
```

### Score RDS-HQ native `.ftheta_intrinsic.tar` and `.pose.tar` archives

Native RDS-HQ calibrations (`1924×1084`, `1920×1080`, `1719×1080`, `1350×1080`) map through the
MADS full-frame export convention before Auto's resize-and-center-crop step:

```shell
python -m cosmos_framework.scripts.evaluate_auto_rig \
  --sample-outputs outputs/auto_multiview/sample_outputs.json \
  --ftheta-tar clip.ftheta_intrinsic.tar \
  --pose-tar clip.pose.tar \
  --resize-policy mads_center_crop \
  --output-json outputs/auto_multiview/rig_sampson_report.json
```

By default, `--pose-rig-mode verify_fixed` checks that every evaluated camera pair shares at least
two pose instants and maintains a rigid relative transform within `1e-3 m` and `1e-3 rad`. For
single-frame static pose exports, pass `--pose-rig-mode single_frame_snapshot`.

### Score canonical Parquet camera sidecars

Pass either a directory containing `<stream_id>/{calibration,pose,timestamps}.parquet` or a JSON
manifest mapping camera IDs to Parquet files:

```shell
python -m cosmos_framework.scripts.evaluate_auto_rig \
  --view cam_front=outputs/cam_front.mp4 \
  --view cam_front_left=outputs/cam_front_left.mp4 \
  --parquet-sidecars sidecars_dir/ \
  --output-json outputs/parquet_sampson_report.json
```

Parquet `v1.1.0` `nvidia_ftheta_polynomial` calibrations automatically convert into media-domain
`ftheta` coefficients; `v1.0.0` sidecars require explicit media-domain evidence (`--media-size` /
`--media-mapping` or `--assume-calibration-is-media`).

### Export and replay precomputed correspondences

Decouple feature matching from geometric scoring with `--save-correspondences` (`.npz` or `.json`).
Replaying `--correspondences` runs on CPU with NumPy, PyTorch, and PyArrow only (no `cv2` or `av`
required):

```shell
python -m cosmos_framework.scripts.evaluate_auto_rig \
  --correspondences outputs/correspondences.npz \
  --rig custom_rig.json \
  --output-json outputs/replay_report.json
```

### Batch evaluation across a manifest

Pass `--manifest samples.jsonl` (or a JSON list) where each entry specifies `sample_id`, `rig` (or
CLI default `--rig`), and one of `sample_outputs`, `views`, or `correspondences`. Manifest reports
aggregate `sample_macro`, `pair_macro`, and `match_micro` strictly over `"scored"` items while
tracking `sample_status_counts` and `unscorable_pair_reason_counts`.

## Calibration-to-output mapping policies

Cosmos3 Auto preprocesses full-frame input media via `resize_and_center_crop_affine` before
decoding `vision_*.mp4`. `--resize-policy` controls how calibration coordinates map to observed
output pixels (`output_from_calibration`):

| `--resize-policy`  | Behavior                                                                                                                                              |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `auto_center_crop` | Default. Requires positive media-domain evidence (`media_size`, WSM `control_path` header, or `calibration_in_media_domain`), then composes Auto crop |
| `mads_center_crop` | Applies MADS RDS-HQ full-frame calibration-to-media mapping (including principal-point shifts) followed by Auto resize and center crop                |
| `wsm_scale`        | Direct top-left origin pure scale `diag(W_obs / W_cal, H_obs / H_cal, 1)`                                                                             |
| `pixel_center`     | Direct pixel-center pure scale mapping `(-0.5, W_cal - 0.5)` to `(-0.5, W_obs - 0.5)`                                                                 |
| `exact`            | Requires `(W_obs, H_obs) == (W_cal, H_cal)` with identity mapping                                                                                     |

Under `auto_center_crop`, equal calibration and output sizes never silently shortcut to identity
without media-domain evidence, preventing mis-scoring when an intermediate aspect-changing canvas
was center-cropped back to the calibration dimensions.

## Frame synchronization and exit codes

- `--frame-sync auto_strict` (default): enforces per-frame PTS alignment (`pts_strict`) on MP4
  streams without subtracting initial stream offsets (pass `--start-offset-sec CAM=SEC` for known
  stream offsets, or `--frame-sync index` when container PTS is absent) and enforces exact filename
  stem equality (`stem_strict`) on image directories (`--frame-sync intersect_ids` intersects common
  stems).
- Exit code `0`: at least one camera pair was `"scored"` (or `--allow-unscorable` was passed).
- Exit code `2`: execution succeeded structurally, but zero pairs were `"scored"`
  (`sample_status` / `manifest_status` is `"unscorable"` or `"no_overlapping_pairs"`).
- Exit code `1`: invalid CLI arguments, missing files, schema error, or frame synchronization
  mismatch.
