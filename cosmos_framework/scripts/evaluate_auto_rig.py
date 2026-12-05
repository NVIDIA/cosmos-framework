# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Evaluate custom-rig epipolar adherence for Cosmos3 Auto multiview outputs.

Reports both requested-rig Sampson error (``F_req`` from user-specified camera
intrinsics and fixed relative poses) and fitted Sampson error (``F_fit`` from
multi-view correspondences) on a shared rectified virtual pinhole plane.

Example::

    python -m cosmos_framework.scripts.evaluate_auto_rig \
        --sample-outputs outputs/auto_multiview/sample_outputs.json \
        --rig rig.json \
        --output-json outputs/auto_multiview/rig_sampson_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cosmos_framework.evaluation.auto_rig.correspondences import (
    FRAME_SYNC_MODES,
    EvaluationConfig,
    evaluate_manifest,
    evaluate_sample,
)
from cosmos_framework.evaluation.auto_rig.rig import (
    MEDIA_MAPPINGS,
    PAIR_MODES,
    POSE_RIG_MODES,
    RESIZE_POLICIES,
    load_rig,
)
from cosmos_framework.evaluation.auto_rig.sampson import FIT_BACKENDS


def _parse_wh_arg(raw: str, *, flag_name: str) -> tuple[int, int]:
    sep = "x" if "x" in raw.lower() else ","
    parts = [p.strip() for p in raw.lower().split(sep)]
    if len(parts) != 2:
        raise ValueError(f"{flag_name} must have format WIDTHxHEIGHT (e.g. 1920x1080), got {raw!r}")
    w, h = int(parts[0]), int(parts[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"{flag_name} requires positive integer dimensions, got {raw!r}")
    return w, h


def _parse_pairs_arg(raw: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        if ":" not in token:
            raise ValueError(f"Expected CAM0:CAM1 in --pairs, got {token!r}")
        c0, c1 = (p.strip() for p in token.split(":", 1))
        if not c0 or not c1:
            raise ValueError(f"Expected non-empty camera IDs in --pairs, got {token!r}")
        pairs.append((c0, c1))
    if not pairs:
        raise ValueError("--pairs must specify at least one CAM0:CAM1 pair")
    return pairs


def _parse_kv_views(raw_views: Sequence[str]) -> dict[str, Path]:
    views: dict[str, Path] = {}
    for item in raw_views:
        if "=" not in item:
            raise ValueError(f"--view must have format CAMERA_ID=PATH, got {item!r}")
        cam_id, raw_p = item.split("=", 1)
        cam_id = cam_id.strip()
        if not cam_id or not raw_p.strip():
            raise ValueError(f"--view must have non-empty CAMERA_ID and PATH, got {item!r}")
        if cam_id in views:
            raise ValueError(f"Duplicate --view camera {cam_id!r}")
        views[cam_id] = Path(raw_p.strip())
    if len(views) < 2:
        raise ValueError("At least two --view CAMERA_ID=PATH arguments are required")
    return views


def _parse_start_offsets(raw_offsets: Sequence[str] | None) -> dict[str, float]:
    if not raw_offsets:
        return {}
    offsets: dict[str, float] = {}
    for item in raw_offsets:
        if "=" not in item:
            raise ValueError(f"--start-offset-sec must have format CAMERA_ID=SECONDS, got {item!r}")
        cam_id, val = item.split("=", 1)
        cam_id = cam_id.strip()
        if not cam_id:
            raise ValueError(f"Invalid empty camera ID in --start-offset-sec {item!r}")
        offsets[cam_id] = float(val.strip())
    return offsets


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cosmos_framework.scripts.evaluate_auto_rig",
        description="Report requested-rig (F_req) and fitted (F_fit) Sampson errors for Cosmos3 Auto multiview outputs.",
    )

    in_group = parser.add_argument_group("Input sources (choose one)")
    in_group.add_argument("--sample-outputs", type=Path, help="Path to Auto inference sample_outputs.json.")
    in_group.add_argument(
        "--view",
        action="append",
        dest="views",
        metavar="CAMERA_ID=PATH",
        help="Repeatable explicit view MP4 or frame directory (requires >= 2 views).",
    )
    in_group.add_argument(
        "--correspondences",
        type=Path,
        help="Precomputed .json or .npz correspondence bundle for matcher-free scoring.",
    )
    in_group.add_argument("--manifest", type=Path, help="Multi-sample JSON or JSONL manifest.")

    rig_group = parser.add_argument_group("Rig specification")
    rig_group.add_argument("--rig", type=Path, help="WSM/Hyperion rig JSON or structured custom-rig JSON.")
    rig_group.add_argument("--ftheta-tar", type=Path, help="RDS-HQ .ftheta_intrinsic tar archive.")
    rig_group.add_argument("--pose-tar", type=Path, help="RDS-HQ .pose tar archive.")
    rig_group.add_argument(
        "--parquet-sidecars",
        type=Path,
        help="Parquet sidecar manifest JSON or stream directory containing calibration/pose parquet files.",
    )

    pair_group = parser.add_argument_group("Pair selection and pose checks")
    pair_group.add_argument("--pairs", type=str, help="Comma-separated ordered pairs CAM0:CAM1,CAM2:CAM3.")
    pair_group.add_argument("--pair-mode", choices=PAIR_MODES, default="auto_overlap")
    pair_group.add_argument("--overlap-angle-threshold-deg", type=float, default=10.0)
    pair_group.add_argument("--min-mutual-grid-rays", type=int, default=4)
    pair_group.add_argument("--pose-rig-mode", choices=POSE_RIG_MODES, default="verify_fixed")
    pair_group.add_argument("--min-shared-pose-frames", type=int, default=2)
    pair_group.add_argument("--max-pose-translation-drift-m", type=float, default=1e-3)
    pair_group.add_argument("--max-pose-rotation-drift-rad", type=float, default=1e-3)

    map_group = parser.add_argument_group("Calibration-to-output mapping")
    map_group.add_argument(
        "--resize-policy",
        choices=RESIZE_POLICIES,
        default=None,
        help="Calibration-to-output mapping policy (default: auto_center_crop unless camera specifies one).",
    )
    map_group.add_argument(
        "--assume-calibration-is-media",
        action="store_true",
        help="Declare that calibration intrinsics are already expressed in full-frame input media coordinates.",
    )
    map_group.add_argument(
        "--media-size",
        type=str,
        default=None,
        help="Full-frame input media size WIDTHxHEIGHT before Auto resize+center-crop (e.g. 1920x1080).",
    )
    map_group.add_argument("--media-mapping", choices=MEDIA_MAPPINGS, default=None)
    map_group.add_argument(
        "--recompute-calibration-affine",
        action="store_true",
        help="Recompute output_from_calibration from the rig instead of reusing saved correspondence affines.",
    )

    sync_group = parser.add_argument_group("Synchronization and frame slicing")
    sync_group.add_argument("--frame-sync", choices=FRAME_SYNC_MODES, default="auto_strict")
    sync_group.add_argument("--pts-tolerance-sec", type=float, default=None)
    sync_group.add_argument(
        "--start-offset-sec",
        action="append",
        dest="start_offsets_sec",
        metavar="CAMERA_ID=SEC",
        help="Known per-camera stream start offset in seconds subtracted before PTS alignment.",
    )
    sync_group.add_argument("--frame-stride", type=int, default=1)
    sync_group.add_argument("--max-frames", type=int, default=None)
    sync_group.add_argument(
        "--reslice-correspondences",
        action="store_true",
        help="Explicitly allow --frame-stride / --max-frames to sub-slice precomputed --correspondences.",
    )

    fit_group = parser.add_argument_group("Matching, rectification, and RANSAC")
    fit_group.add_argument("--matcher", choices=("sift_ratio", "lightglue_aliked"), default="sift_ratio")
    fit_group.add_argument("--sift-ratio-thresh", type=float, default=0.75)
    fit_group.add_argument("--sift-max-features", type=int, default=4096)
    fit_group.add_argument("--fit-backend", choices=FIT_BACKENDS, default="numpy_8point_ransac")
    fit_group.add_argument("--rectified-fov-x-deg", type=float, default=120.0)
    fit_group.add_argument("--rectified-size", type=str, default="960x540")
    fit_group.add_argument("--min-ray-z", type=float, default=0.1)
    fit_group.add_argument("--min-baseline-m", type=float, default=1e-4)
    fit_group.add_argument("--min-matches", type=int, default=30)
    fit_group.add_argument("--ransac-thresh-px", type=float, default=1.5)
    fit_group.add_argument("--ransac-confidence", type=float, default=0.999)
    fit_group.add_argument("--ransac-max-iters", type=int, default=2000)
    fit_group.add_argument("--ransac-seed", type=int, default=0)
    fit_group.add_argument("--min-inliers", type=int, default=16)
    fit_group.add_argument("--min-inlier-ratio", type=float, default=0.2)
    fit_group.add_argument("--min-design-conditioning", type=float, default=1e-5)
    fit_group.add_argument("--epipole-grad-tol", type=float, default=1e-6)

    out_group = parser.add_argument_group("Reporting and exit behavior")
    out_group.add_argument("--sample-id", type=str, default="sample")
    out_group.add_argument("--output-json", type=Path, default=None, help="Path to write strict JSON report.")
    out_group.add_argument(
        "--save-correspondences",
        type=Path,
        default=None,
        help="Export finite evaluated correspondences and affines (.json or .npz) for replay.",
    )
    out_group.add_argument("--allow-unscorable", action="store_true", help="Exit 0 even when 0 pairs are scored.")
    out_group.add_argument("--quiet", action="store_true", help="Suppress human-readable summary table on stdout.")
    return parser


def _format_num(val: float | None, fmt: str = ".3f") -> str:
    return f"{val:{fmt}}" if val is not None else "n/a"


def _render_summary(report: dict[str, Any]) -> str:
    lines: list[str] = []
    if report["mode"] == "single_sample":
        lines.append(
            f"Auto Rig Sampson Report | sample={report['sample_id']} | status={report['sample_status']} "
            f"| scored_pairs={report['scored_pairs']}/{report['candidate_pairs']}"
        )
        header = (
            f"{'pair':<42} {'status':<10} {'elig':>6} {'req_mean':>9} "
            f"{'fit_mean':>9} {'gap_px':>9} {'ratio':>7}  reasons"
        )
        lines.append(header)
        lines.append("-" * len(header))
        for p in report["pairs"]:
            req_m = p["requested_rig_sampson"]["mean_px"] if p["requested_rig_sampson"] else None
            fit_m = p["fitted_sampson"]["mean_px"] if p["fitted_sampson"] else None
            reasons = ",".join(p["unscorable_reasons"]) if p["unscorable_reasons"] else "-"
            lines.append(
                f"{p['pair_id']:<42} {p['status']:<10} {p['eligible_matches']:>6d} "
                f"{_format_num(req_m):>9} {_format_num(fit_m):>9} "
                f"{_format_num(p['adherence_gap_mean_px']):>9} {_format_num(p['adherence_ratio_mean'], '.2f'):>7}  {reasons}"
            )
        if report["pair_macro"] is not None:
            pm = report["pair_macro"]
            lines.append(
                f"pair_macro: req_mean={pm['requested_rig_mean_px']:.3f}px "
                f"fit_mean={pm['fitted_mean_px']:.3f}px "
                f"gap={pm['adherence_gap_mean_px']:.3f}px "
                f"ratio={_format_num(pm['adherence_ratio_mean'], '.2f')}"
            )
    else:
        lines.append(
            f"Auto Rig Manifest Report | total_samples={report['total_samples']} "
            f"| status={report['manifest_status']} | counts={report['sample_status_counts']}"
        )
        if report["sample_macro"] is not None:
            sm = report["sample_macro"]
            lines.append(
                f"sample_macro ({sm['scored_samples']} samples): "
                f"req_mean={sm['requested_rig_mean_px']:.3f}px "
                f"fit_mean={sm['fitted_mean_px']:.3f}px "
                f"gap={sm['adherence_gap_mean_px']:.3f}px "
                f"ratio={_format_num(sm['adherence_ratio_mean'], '.2f')}"
            )
    return "\n".join(lines)


def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 1 if exc.code not in (0, None) else 0

    try:
        input_flags = [
            args.sample_outputs is not None,
            args.views is not None,
            args.correspondences is not None,
            args.manifest is not None,
        ]
        if sum(input_flags) != 1:
            raise ValueError("Specify exactly one of --sample-outputs, --view, --correspondences, or --manifest")
        if args.manifest is not None and args.save_correspondences is not None:
            raise ValueError("--save-correspondences is only supported in single-sample mode, not --manifest")

        has_any_rig = any(
            x is not None for x in (args.rig, args.ftheta_tar, args.pose_tar, args.parquet_sidecars)
        )
        rig = (
            load_rig(
                rig_json=args.rig,
                ftheta_tar=args.ftheta_tar,
                pose_tar=args.pose_tar,
                parquet_sidecars=args.parquet_sidecars,
            )
            if (has_any_rig or args.manifest is None)
            else None
        )

        rect_w, rect_h = _parse_wh_arg(args.rectified_size, flag_name="--rectified-size")
        media_wh = _parse_wh_arg(args.media_size, flag_name="--media-size") if args.media_size is not None else None
        explicit_pairs = _parse_pairs_arg(args.pairs) if args.pairs is not None else None
        start_offsets = _parse_start_offsets(args.start_offsets_sec)

        effective_matcher = "external" if args.correspondences is not None else args.matcher
        config = EvaluationConfig(
            pair_mode="explicit" if explicit_pairs is not None else args.pair_mode,
            pose_rig_mode=args.pose_rig_mode,
            min_shared_pose_frames=args.min_shared_pose_frames,
            max_pose_translation_drift_m=args.max_pose_translation_drift_m,
            max_pose_rotation_drift_rad=args.max_pose_rotation_drift_rad,
            resize_policy=args.resize_policy or "auto_center_crop",
            override_camera_resize_policy=args.resize_policy is not None,
            assume_calibration_is_media=bool(args.assume_calibration_is_media),
            media_size=media_wh,
            media_mapping=args.media_mapping,
            recompute_calibration_affine=bool(args.recompute_calibration_affine),
            frame_sync=args.frame_sync,
            pts_tolerance_sec=args.pts_tolerance_sec,
            start_offsets_sec=start_offsets,
            frame_stride=args.frame_stride,
            max_frames=args.max_frames,
            reslice_correspondences=bool(args.reslice_correspondences),
            matcher=effective_matcher,
            sift_ratio_thresh=args.sift_ratio_thresh,
            sift_max_features=args.sift_max_features,
            fit_backend=args.fit_backend,
            rectified_fov_x_deg=args.rectified_fov_x_deg,
            rectified_width=rect_w,
            rectified_height=rect_h,
            min_ray_z=args.min_ray_z,
            overlap_angle_threshold_deg=args.overlap_angle_threshold_deg,
            min_mutual_grid_rays=args.min_mutual_grid_rays,
            min_baseline_m=args.min_baseline_m,
            min_matches=args.min_matches,
            ransac_thresh_px=args.ransac_thresh_px,
            ransac_confidence=args.ransac_confidence,
            ransac_max_iters=args.ransac_max_iters,
            ransac_seed=args.ransac_seed,
            min_inliers=args.min_inliers,
            min_inlier_ratio=args.min_inlier_ratio,
            min_design_conditioning=args.min_design_conditioning,
            epipole_grad_tol=args.epipole_grad_tol,
        )

        if args.manifest is not None:
            report = evaluate_manifest(
                args.manifest,
                default_rig=rig,
                config=config,
                explicit_pairs=explicit_pairs,
            )
            top_status = report["manifest_status"]
        else:
            assert rig is not None
            views_dict = _parse_kv_views(args.views) if args.views is not None else None
            report = evaluate_sample(
                rig=rig,
                config=config,
                sample_id=args.sample_id,
                correspondences_path=args.correspondences,
                sample_outputs_path=args.sample_outputs,
                explicit_views=views_dict,
                explicit_pairs=explicit_pairs,
                save_correspondences_path=args.save_correspondences,
            )
            top_status = report["sample_status"]

        serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(serialized, encoding="utf-8")

        if not args.quiet:
            print(_render_summary(report))

        if top_status != "scored" and not args.allow_unscorable:
            return 2
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def main() -> None:
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
