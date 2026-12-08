# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Evaluate custom-rig epipolar adherence for Cosmos3 Auto multiview outputs.

Reports both requested-rig Sampson error (``F_req`` from user-specified camera
intrinsics and fixed relative poses) and fitted Sampson error (``F_fit`` from
multi-view correspondences) on a shared rectified virtual pinhole plane.

Examples::

    python -m cosmos_framework.scripts.evaluate_auto_rig \
        --sample-dir outputs/transfer_auto/daytime_scene \
        --rig configs/custom_rig.json \
        --output-json outputs/transfer_auto/daytime_scene/rig_sampson_report.json

    python -m cosmos_framework.scripts.evaluate_auto_rig doctor \
        --sample-dir outputs/transfer_auto/daytime_scene \
        --rig configs/custom_rig.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from cosmos_framework.evaluation.auto_rig.correspondences import (
    FRAME_SYNC_MODES,
    EvaluationConfig,
    doctor_sample,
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

_UNSET = object()


def _parse_wh_arg(raw: str, *, flag_name: str) -> tuple[int, int]:
    sep = "x" if "x" in raw.lower() else ","
    parts = [p.strip() for p in raw.lower().split(sep)]
    if len(parts) != 2:
        raise ValueError(f"{flag_name} must have format WIDTHxHEIGHT (e.g. 1920x1080), got {raw!r}")
    w, h = int(parts[0]), int(parts[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"{flag_name} requires positive integer dimensions, got {raw!r}")
    return w, h


def _parse_layout_arg(raw: str) -> tuple[int, int]:
    sep = "x" if "x" in raw.lower() else ","
    parts = [p.strip() for p in raw.lower().split(sep)]
    if len(parts) != 2:
        raise ValueError(f"--grid-layout must have format ROWSxCOLS (e.g. 2x3), got {raw!r}")
    rows, cols = int(parts[0]), int(parts[1])
    if rows <= 0 or cols <= 0:
        raise ValueError(f"--grid-layout requires positive integer rows and cols, got {raw!r}")
    return rows, cols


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


def _parse_views_inputs(
    views_map_raw: str | None,
    kv_views: Sequence[str] | None,
) -> dict[str, Path] | None:
    if views_map_raw is None and not kv_views:
        return None
    if views_map_raw is not None and kv_views:
        raise ValueError("Specify either --views-map or repeatable --view, not both")

    views: dict[str, Path] = {}
    if views_map_raw is not None:
        stripped = views_map_raw.strip()
        if stripped.startswith("{"):
            parsed = json.loads(stripped)
            base_dir = Path.cwd()
        else:
            map_path = Path(stripped)
            parsed = json.loads(map_path.read_text(encoding="utf-8"))
            base_dir = map_path.parent
        if not isinstance(parsed, dict) or len(parsed) < 2:
            raise ValueError("--views-map must be a JSON object mapping at least 2 camera IDs to paths")
        for k, v in parsed.items():
            p = Path(str(v))
            views[str(k)] = p if p.is_absolute() else (base_dir / p)
        return views

    assert kv_views is not None
    for item in kv_views:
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
    parser.add_argument(
        "command",
        nargs="?",
        choices=("score", "doctor"),
        default="score",
        help="Subcommand: 'score' (default) runs evaluation; 'doctor' validates rig/media/sync readiness.",
    )

    in_group = parser.add_argument_group("Input sources")
    in_group.add_argument(
        "--sample-dir",
        "--sample-outputs",
        dest="sample_dir",
        type=Path,
        default=None,
        help="Auto sample output directory containing sample_outputs.json (or path to sample_outputs.json).",
    )
    in_group.add_argument(
        "--views-map",
        type=str,
        default=None,
        help="JSON file or inline JSON object mapping camera_id -> MP4 or image-directory path.",
    )
    in_group.add_argument(
        "--view",
        action="append",
        dest="views",
        metavar="CAMERA_ID=PATH",
        help="Repeatable explicit view MP4 or frame directory (requires >= 2 views).",
    )
    in_group.add_argument("--grid-video", type=Path, default=None, help="Equal-tile multi-camera grid video MP4.")
    in_group.add_argument("--grid-layout", type=str, default=None, help="Grid tile layout ROWSxCOLS (e.g. 2x3).")
    in_group.add_argument(
        "--grid-cameras",
        type=str,
        default=None,
        help="Comma-separated row-major camera IDs for --grid-video tiles.",
    )
    in_group.add_argument(
        "--correspondences",
        type=Path,
        default=None,
        help="Precomputed .json or .npz correspondence bundle for matcher-free scoring.",
    )
    in_group.add_argument("--manifest", type=Path, default=None, help="Multi-sample JSON or JSONL manifest.")

    rig_group = parser.add_argument_group("Rig specification")
    rig_group.add_argument("--rig", type=Path, default=None, help="WSM/Hyperion or structured custom-rig JSON.")
    rig_group.add_argument("--ftheta-tar", type=Path, default=None, help="RDS-HQ .ftheta_intrinsic tar archive.")
    rig_group.add_argument("--pose-tar", type=Path, default=None, help="RDS-HQ .pose tar archive.")
    rig_group.add_argument(
        "--parquet-sidecars",
        type=Path,
        default=None,
        help="Parquet sidecar manifest JSON or stream directory containing calibration/pose parquet files.",
    )

    pair_group = parser.add_argument_group("Pair selection and pose checks")
    pair_group.add_argument(
        "--pairs", type=str, default=None, help="Comma-separated ordered pairs CAM0:CAM1,CAM2:CAM3."
    )
    pair_group.add_argument("--pair-mode", choices=PAIR_MODES, default=_UNSET)
    pair_group.add_argument("--overlap-angle-threshold-deg", type=float, default=_UNSET)
    pair_group.add_argument("--min-mutual-grid-rays", type=int, default=_UNSET)
    pair_group.add_argument("--pose-rig-mode", choices=POSE_RIG_MODES, default=_UNSET)
    pair_group.add_argument("--min-shared-pose-frames", type=int, default=_UNSET)
    pair_group.add_argument(
        "--max-translation-drift-m",
        "--max-pose-translation-drift-m",
        dest="max_translation_drift_m",
        type=float,
        default=_UNSET,
    )
    pair_group.add_argument(
        "--max-rotation-drift-rad",
        "--max-pose-rotation-drift-rad",
        dest="max_rotation_drift_rad",
        type=float,
        default=_UNSET,
    )

    map_group = parser.add_argument_group("Calibration-to-output mapping")
    map_group.add_argument("--resize-policy", choices=RESIZE_POLICIES, default=_UNSET)
    map_group.add_argument("--assume-calibration-is-media", action="store_true", default=_UNSET)
    map_group.add_argument(
        "--media-size",
        type=str,
        default=_UNSET,
        help="Full-frame input media size WIDTHxHEIGHT before Auto resize+center-crop (e.g. 1920x1080).",
    )
    map_group.add_argument("--media-mapping", choices=MEDIA_MAPPINGS, default=_UNSET)
    map_group.add_argument("--recompute-calibration-affine", action="store_true", default=_UNSET)

    sync_group = parser.add_argument_group("Synchronization and frame slicing")
    sync_group.add_argument("--frame-sync", choices=FRAME_SYNC_MODES, default=_UNSET)
    sync_group.add_argument("--pts-tolerance-sec", type=float, default=_UNSET)
    sync_group.add_argument(
        "--start-offset-sec",
        action="append",
        dest="start_offsets_sec",
        metavar="CAMERA_ID=SEC",
        help="Known per-camera stream start offset in seconds subtracted before PTS alignment.",
    )
    sync_group.add_argument("--frame-stride", type=int, default=_UNSET)
    sync_group.add_argument("--max-frames", type=int, default=_UNSET)
    sync_group.add_argument("--reslice-correspondences", action="store_true", default=_UNSET)

    fit_group = parser.add_argument_group("Matching, rectification, and RANSAC")
    fit_group.add_argument("--matcher", choices=("sift", "orb"), default=_UNSET)
    fit_group.add_argument(
        "--ratio-thresh",
        "--sift-ratio-thresh",
        dest="ratio_thresh",
        type=float,
        default=_UNSET,
    )
    fit_group.add_argument(
        "--max-features",
        "--sift-max-features",
        dest="max_features",
        type=int,
        default=_UNSET,
    )
    fit_group.add_argument("--rectified-fov-x-deg", type=float, default=_UNSET)
    fit_group.add_argument("--rectified-size", type=str, default=_UNSET)
    fit_group.add_argument("--min-ray-z", type=float, default=_UNSET)
    fit_group.add_argument("--min-baseline-m", type=float, default=_UNSET)
    fit_group.add_argument("--min-matches", type=int, default=_UNSET)
    fit_group.add_argument(
        "--ransac-threshold-px",
        "--ransac-thresh-px",
        dest="ransac_threshold_px",
        type=float,
        default=_UNSET,
    )
    fit_group.add_argument("--ransac-confidence", type=float, default=_UNSET)
    fit_group.add_argument("--ransac-max-iters", type=int, default=_UNSET)
    fit_group.add_argument("--ransac-seed", type=int, default=_UNSET)
    fit_group.add_argument("--min-inliers", type=int, default=_UNSET)
    fit_group.add_argument("--min-inlier-ratio", type=float, default=_UNSET)
    fit_group.add_argument("--min-design-conditioning", type=float, default=_UNSET)
    fit_group.add_argument("--epipole-grad-tol-sq", type=float, default=_UNSET)
    fit_group.add_argument("--include-per-frame-errors", action="store_true", default=_UNSET)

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


def _collect_explicit_overrides(args: argparse.Namespace, *, explicit_pairs_set: bool) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    direct_keys = (
        "pair_mode",
        "overlap_angle_threshold_deg",
        "min_mutual_grid_rays",
        "pose_rig_mode",
        "min_shared_pose_frames",
        "max_translation_drift_m",
        "max_rotation_drift_rad",
        "assume_calibration_is_media",
        "media_mapping",
        "recompute_calibration_affine",
        "frame_sync",
        "pts_tolerance_sec",
        "frame_stride",
        "max_frames",
        "reslice_correspondences",
        "matcher",
        "ratio_thresh",
        "max_features",
        "rectified_fov_x_deg",
        "min_ray_z",
        "min_baseline_m",
        "min_matches",
        "ransac_threshold_px",
        "ransac_confidence",
        "ransac_max_iters",
        "ransac_seed",
        "min_inliers",
        "min_inlier_ratio",
        "min_design_conditioning",
        "epipole_grad_tol_sq",
        "include_per_frame_errors",
    )
    for k in direct_keys:
        val = getattr(args, k)
        if val is not _UNSET:
            overrides[k] = val

    if args.resize_policy is not _UNSET:
        overrides["resize_policy"] = args.resize_policy
        overrides["override_camera_resize_policy"] = True
    if args.media_size is not _UNSET:
        overrides["media_size"] = _parse_wh_arg(args.media_size, flag_name="--media-size")
    if args.rectified_size is not _UNSET:
        rw, rh = _parse_wh_arg(args.rectified_size, flag_name="--rectified-size")
        overrides["rectified_width"] = rw
        overrides["rectified_height"] = rh
    if args.start_offsets_sec:
        overrides["start_offsets_sec"] = _parse_start_offsets(args.start_offsets_sec)
    if explicit_pairs_set:
        overrides["pair_mode"] = "explicit"
    return overrides


def _format_num(val: float | None, fmt: str = ".3f") -> str:
    return f"{val:{fmt}}" if val is not None else "n/a"


def _render_summary(report: dict[str, Any]) -> str:
    lines: list[str] = []
    if report["mode"] == "doctor":
        lines.append(
            f"Auto Rig Doctor | sample={report['sample_id']} | status={report['doctor_status']} "
            f"| ready_pairs={report['ready_pairs']}/{report['candidate_pairs']}"
        )
        for p in report["pairs"]:
            reasons = ",".join(p["unscorable_reasons"]) if p["unscorable_reasons"] else "-"
            lines.append(
                f"  {p['pair_id']:<42} {p['status']:<10} baseline={_format_num(p['baseline_m'])}m  reasons={reasons}"
            )
        return "\n".join(lines)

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
            tgt = report.get("rectified_target")
            if isinstance(tgt, Mapping):
                fov_v = float(tgt["fov_x_deg"])
                fov_str = str(int(fov_v)) if fov_v.is_integer() else str(fov_v)
                tgt_tag = f" @ {int(tgt['width'])}x{int(tgt['height'])} fov={fov_str}deg"
            else:
                tgt_tag = ""
            lines.append(
                f"sample_macro ({sm['scored_samples']} samples{tgt_tag}): "
                f"req_mean={sm['requested_rig_mean_px']:.3f}px "
                f"fit_mean={sm['fitted_mean_px']:.3f}px "
                f"gap={sm['adherence_gap_mean_px']:.3f}px "
                f"ratio={_format_num(sm['adherence_ratio_mean'], '.2f')}"
            )
        elif report.get("aggregates_by_rectified_target"):
            lines.append(
                f"cross-target aggregate declined ({report.get('cross_target_aggregate_reason')}); "
                "per-target sample_macro:"
            )
            for grp in report["aggregates_by_rectified_target"]:
                tgt = grp["rectified_target"]
                sm = grp["sample_macro"]
                fov_v = float(tgt["fov_x_deg"])
                fov_str = str(int(fov_v)) if fov_v.is_integer() else str(fov_v)
                lines.append(
                    f"  [{int(tgt['width'])}x{int(tgt['height'])} fov={fov_str}deg, "
                    f"{sm['scored_samples']} samples]: "
                    f"req_mean={sm['requested_rig_mean_px']:.3f}px "
                    f"fit_mean={sm['fitted_mean_px']:.3f}px "
                    f"gap={sm['adherence_gap_mean_px']:.3f}px "
                    f"ratio={_format_num(sm['adherence_ratio_mean'], '.2f')}"
                )
    return "\n".join(lines)


def run_cli(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if not raw_argv or raw_argv[0].startswith("-"):
        raw_argv = ["score", *raw_argv]
    try:
        args = parser.parse_args(raw_argv)
    except SystemExit as exc:
        return 1 if exc.code not in (0, None) else 0

    try:
        views_dict = _parse_views_inputs(args.views_map, args.views)
        input_flags = [
            args.sample_dir is not None,
            views_dict is not None,
            args.grid_video is not None,
            args.correspondences is not None,
            args.manifest is not None,
        ]
        if args.command == "score" and sum(input_flags) != 1:
            raise ValueError(
                "Specify exactly one of --sample-dir/--sample-outputs, --views-map/--view, "
                "--grid-video, --correspondences, or --manifest"
            )
        if args.command == "doctor":
            if args.manifest is not None or args.save_correspondences is not None:
                raise ValueError("doctor subcommand supports single-sample or rig-only checks, not --manifest")
            if sum(input_flags) > 1:
                raise ValueError("Specify at most one input source with doctor")
        if args.manifest is not None and args.save_correspondences is not None:
            raise ValueError("--save-correspondences is only supported in single-sample mode, not --manifest")

        grid_layout = _parse_layout_arg(args.grid_layout) if args.grid_layout is not None else None
        if args.grid_video is not None and grid_layout is None:
            raise ValueError("--grid-video requires --grid-layout ROWSxCOLS")
        grid_cams = (
            [c.strip() for c in args.grid_cameras.split(",") if c.strip()] if args.grid_cameras is not None else None
        )

        has_any_rig = any(x is not None for x in (args.rig, args.ftheta_tar, args.pose_tar, args.parquet_sidecars))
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

        explicit_pairs = _parse_pairs_arg(args.pairs) if args.pairs is not None else None
        overrides = _collect_explicit_overrides(args, explicit_pairs_set=explicit_pairs is not None)
        override_saved_pairs = explicit_pairs is not None or (args.pair_mode is not _UNSET)

        base_config = EvaluationConfig.from_saved_and_overrides(None, overrides)

        if args.command == "doctor":
            assert rig is not None
            report = doctor_sample(
                rig=rig,
                config=None if args.correspondences is not None else base_config,
                config_overrides=overrides if args.correspondences is not None else None,
                override_saved_pairs=override_saved_pairs,
                sample_id=args.sample_id,
                correspondences_path=args.correspondences,
                sample_outputs_path=args.sample_dir,
                explicit_views=views_dict,
                grid_video_path=args.grid_video,
                grid_layout=grid_layout,
                grid_cameras=grid_cams,
                explicit_pairs=explicit_pairs,
            )
            top_status = report["doctor_status"]
            ok_status = "ready"
        elif args.manifest is not None:
            report = evaluate_manifest(
                args.manifest,
                default_rig=rig,
                config=None,
                config_overrides=overrides,
                override_saved_pairs=override_saved_pairs,
                explicit_pairs=explicit_pairs,
            )
            top_status = report["manifest_status"]
            ok_status = "scored"
        else:
            assert rig is not None
            report = evaluate_sample(
                rig=rig,
                config=None if args.correspondences is not None else base_config,
                config_overrides=overrides if args.correspondences is not None else None,
                override_saved_pairs=override_saved_pairs,
                sample_id=args.sample_id,
                correspondences_path=args.correspondences,
                sample_outputs_path=args.sample_dir,
                explicit_views=views_dict,
                grid_video_path=args.grid_video,
                grid_layout=grid_layout,
                grid_cameras=grid_cams,
                explicit_pairs=explicit_pairs,
                save_correspondences_path=args.save_correspondences,
            )
            top_status = report["sample_status"]
            ok_status = "scored"

        serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(serialized, encoding="utf-8")

        if not args.quiet:
            print(_render_summary(report))

        if top_status != ok_status and not args.allow_unscorable:
            return 2
        return 0
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def main() -> None:
    raise SystemExit(run_cli())


if __name__ == "__main__":
    main()
