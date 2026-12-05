# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Correspondence I/O, strict multi-view frame synchronization, SIFT matching, and sample/manifest evaluation."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np

from cosmos_framework.evaluation.auto_rig.rig import (
    RigSpec,
    discover_candidate_pairs,
    load_rig,
    resolve_view_affine,
    validate_invertible_affine,
)
from cosmos_framework.evaluation.auto_rig.sampson import (
    FIT_BACKENDS,
    FrameMatchSlice,
    IdealPinholeTarget,
    RectifiedPairCorrespondences,
    evaluate_pair_correspondences,
    rectify_pair_correspondences,
)

CORRESPONDENCE_SCHEMA_VERSION = "cosmos_auto_rig_correspondences_v1"
FRAME_SYNC_MODES: tuple[str, ...] = ("auto_strict", "pts_strict", "index", "stem_strict", "intersect_ids")
MATCHERS: tuple[str, ...] = ("sift_ratio", "lightglue_aliked", "external")
_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})


def _safe_multiview_camera_name(camera_key: str, view_index: int) -> str:
    safe_camera_key = "".join(ch if ch.isalnum() else "_" for ch in camera_key).strip("_")
    return f"view{view_index:02d}_{safe_camera_key or 'camera'}"


@dataclass(frozen=True)
class EvaluationConfig:
    """Complete evaluation configuration persisted in reports and exported correspondences."""

    pair_mode: str = "auto_overlap"
    pose_rig_mode: str = "verify_fixed"
    min_shared_pose_frames: int = 2
    max_pose_translation_drift_m: float = 1e-3
    max_pose_rotation_drift_rad: float = 1e-3
    resize_policy: str = "auto_center_crop"
    override_camera_resize_policy: bool = False
    assume_calibration_is_media: bool = False
    media_size: tuple[int, int] | None = None
    media_mapping: str | None = None
    recompute_calibration_affine: bool = False
    frame_sync: str = "auto_strict"
    pts_tolerance_sec: float | None = None
    start_offsets_sec: dict[str, float] = field(default_factory=dict)
    frame_stride: int = 1
    max_frames: int | None = None
    reslice_correspondences: bool = False
    matcher: str = "sift_ratio"
    sift_ratio_thresh: float = 0.75
    sift_max_features: int = 4096
    fit_backend: Literal["numpy_8point_ransac", "cv2_ransac"] = "numpy_8point_ransac"
    rectified_fov_x_deg: float = 120.0
    rectified_width: int = 960
    rectified_height: int = 540
    min_ray_z: float = 0.1
    overlap_angle_threshold_deg: float = 10.0
    min_mutual_grid_rays: int = 4
    min_baseline_m: float = 1e-4
    min_matches: int = 30
    ransac_thresh_px: float = 1.5
    ransac_confidence: float = 0.999
    ransac_max_iters: int = 2000
    ransac_seed: int = 0
    min_inliers: int = 16
    min_inlier_ratio: float = 0.2
    min_design_conditioning: float = 1e-5
    epipole_grad_tol: float = 1e-6

    def __post_init__(self) -> None:
        if self.frame_sync not in FRAME_SYNC_MODES:
            raise ValueError(f"Unsupported frame_sync {self.frame_sync!r}; expected one of {FRAME_SYNC_MODES}")
        if self.matcher not in MATCHERS:
            raise ValueError(f"Unsupported matcher {self.matcher!r}; expected one of {MATCHERS}")
        if self.fit_backend not in FIT_BACKENDS:
            raise ValueError(f"Unsupported fit_backend {self.fit_backend!r}; expected one of {FIT_BACKENDS}")
        if self.frame_stride < 1:
            raise ValueError(f"frame_stride must be >= 1, got {self.frame_stride}")
        if self.max_frames is not None and self.max_frames < 1:
            raise ValueError(f"max_frames must be >= 1 when set, got {self.max_frames}")
        if self.pts_tolerance_sec is not None and self.pts_tolerance_sec < 0.0:
            raise ValueError(f"pts_tolerance_sec must be >= 0, got {self.pts_tolerance_sec}")
        if not (0.0 < self.sift_ratio_thresh < 1.0):
            raise ValueError(f"sift_ratio_thresh must lie in (0, 1), got {self.sift_ratio_thresh}")

    def target_pinhole(self) -> IdealPinholeTarget:
        return IdealPinholeTarget(
            fov_x_deg=self.rectified_fov_x_deg,
            width=self.rectified_width,
            height=self.rectified_height,
        )

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        if self.media_size is not None:
            raw["media_size"] = [int(self.media_size[0]), int(self.media_size[1])]
        return raw


@dataclass(frozen=True)
class ViewMetadata:
    """Observed image dimensions and resolved affine provenance for one camera view."""

    camera_id: str
    width: int
    height: int
    source_kind: str = "correspondences"
    source_path: str | None = None
    control_header_size: tuple[int, int] | None = None
    output_from_calibration: np.ndarray | None = None
    affine_unscorable_reason: str | None = None
    resolved_resize_policy: str | None = None

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "width": int(self.width),
            "height": int(self.height),
            "source_kind": self.source_kind,
            "source_path": self.source_path,
            "control_header_size": list(self.control_header_size) if self.control_header_size is not None else None,
            "output_from_calibration": (
                self.output_from_calibration.tolist() if self.output_from_calibration is not None else None
            ),
            "affine_unscorable_reason": self.affine_unscorable_reason,
            "resolved_resize_policy": self.resolved_resize_policy,
        }


@dataclass(frozen=True)
class FrameCorrespondences:
    """Per-frame 2D pixel correspondences in observed view coordinates."""

    frame_index: int
    kp0: np.ndarray  # [N, 2]
    kp1: np.ndarray  # [N, 2]
    confidence: np.ndarray | None = None  # [N]
    pre_dropped_nonfinite_matches: int = 0
    pts_sec_0: float | None = None
    pts_sec_1: float | None = None
    frame_id: str | None = None


@dataclass(frozen=True)
class PairCorrespondences:
    """All synchronized frame correspondence slices for an ordered camera pair."""

    camera_0: str
    camera_1: str
    frames: tuple[FrameCorrespondences, ...]


@dataclass(frozen=True)
class CorrespondenceDataset:
    """Portable correspondence bundle decoupleable from video decoding and feature matching."""

    sample_id: str
    views: dict[str, ViewMetadata]
    pairs: dict[tuple[str, str], PairCorrespondences]
    matcher: str = "external"
    frame_sync_used: str = "external"
    evaluation_config: dict[str, Any] = field(default_factory=dict)


def save_correspondences(dataset: CorrespondenceDataset, path: Path | str) -> None:
    """Write a ``CorrespondenceDataset`` to ``.json`` (strict JSON) or ``.npz``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()

    meta_pairs: list[dict[str, Any]] = []
    npz_arrays: dict[str, np.ndarray] = {}

    for pair_idx, ((c0, c1), pair_corr) in enumerate(dataset.pairs.items()):
        frames_meta: list[dict[str, Any]] = []
        for f_idx, fr in enumerate(pair_corr.frames):
            kp0 = np.asarray(fr.kp0, dtype=np.float64).reshape(-1, 2) if len(fr.kp0) else np.empty((0, 2), dtype=np.float64)
            kp1 = np.asarray(fr.kp1, dtype=np.float64).reshape(-1, 2) if len(fr.kp1) else np.empty((0, 2), dtype=np.float64)
            if not (np.isfinite(kp0).all() and np.isfinite(kp1).all()):
                raise ValueError("save_correspondences requires finite keypoint coordinates")
            conf = np.asarray(fr.confidence, dtype=np.float64).reshape(-1) if fr.confidence is not None else None
            if conf is not None and not np.isfinite(conf).all():
                raise ValueError("save_correspondences requires finite confidence values")
            if suffix == ".npz":
                key_prefix = f"p{pair_idx}_f{f_idx}"
                npz_arrays[f"{key_prefix}_kp0"] = kp0
                npz_arrays[f"{key_prefix}_kp1"] = kp1
                if conf is not None:
                    npz_arrays[f"{key_prefix}_conf"] = conf
                frames_meta.append(
                    {
                        "frame_index": int(fr.frame_index),
                        "array_prefix": key_prefix,
                        "has_confidence": conf is not None,
                        "pre_dropped_nonfinite_matches": int(fr.pre_dropped_nonfinite_matches),
                        "pts_sec_0": fr.pts_sec_0,
                        "pts_sec_1": fr.pts_sec_1,
                        "frame_id": fr.frame_id,
                    }
                )
            else:
                frames_meta.append(
                    {
                        "frame_index": int(fr.frame_index),
                        "kp0": kp0.tolist(),
                        "kp1": kp1.tolist(),
                        "confidence": conf.tolist() if conf is not None else None,
                        "pre_dropped_nonfinite_matches": int(fr.pre_dropped_nonfinite_matches),
                        "pts_sec_0": fr.pts_sec_0,
                        "pts_sec_1": fr.pts_sec_1,
                        "frame_id": fr.frame_id,
                    }
                )
        meta_pairs.append({"camera_0": c0, "camera_1": c1, "frames": frames_meta})

    header = {
        "schema_version": CORRESPONDENCE_SCHEMA_VERSION,
        "sample_id": dataset.sample_id,
        "matcher": dataset.matcher,
        "frame_sync_used": dataset.frame_sync_used,
        "evaluation_config": dataset.evaluation_config,
        "views": {cam_id: vm.to_json_dict() for cam_id, vm in dataset.views.items()},
        "pairs": meta_pairs,
    }

    if suffix == ".npz":
        meta_json = json.dumps(header, allow_nan=False)
        np.savez_compressed(out_path, metadata_json=np.array(meta_json), **npz_arrays)
    elif suffix == ".json":
        out_path.write_text(json.dumps(header, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    else:
        raise ValueError(f"Unsupported correspondence file extension {suffix!r}; use .json or .npz")


def load_correspondences(path: Path | str) -> CorrespondenceDataset:
    """Load a ``.json`` or ``.npz`` correspondence bundle without requiring cv2 or av."""
    in_path = Path(path)
    suffix = in_path.suffix.lower()
    npz_handle: Any = None
    try:
        if suffix == ".npz":
            npz_handle = np.load(in_path, allow_pickle=False)
            header = json.loads(str(npz_handle["metadata_json"].item()))
        elif suffix == ".json":
            header = json.loads(in_path.read_text(encoding="utf-8"))
        else:
            raise ValueError(f"Unsupported correspondence file extension {suffix!r}; use .json or .npz")

        if not isinstance(header, Mapping) or header.get("schema_version") != CORRESPONDENCE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported or missing correspondence schema_version in {in_path}: "
                f"{header.get('schema_version') if isinstance(header, Mapping) else None!r}"
            )
        raw_views = header.get("views")
        raw_pairs = header.get("pairs")
        if not isinstance(raw_views, Mapping) or not isinstance(raw_pairs, list):
            raise ValueError(f"Invalid views/pairs structure in correspondence file {in_path}")

        views: dict[str, ViewMetadata] = {}
        for cam_id, v_obj in raw_views.items():
            if not isinstance(v_obj, Mapping):
                raise ValueError(f"Invalid view entry {cam_id!r} in {in_path}")
            w = int(v_obj["width"])
            h = int(v_obj["height"])
            if w <= 0 or h <= 0:
                raise ValueError(f"Non-positive view dimensions ({w}, {h}) for {cam_id!r}")
            raw_aff = v_obj.get("output_from_calibration")
            aff_arr: np.ndarray | None = None
            aff_reason = v_obj.get("affine_unscorable_reason")
            if raw_aff is not None:
                valid_aff, aff_err = validate_invertible_affine(raw_aff)
                if aff_err is not None:
                    aff_arr = None
                    aff_reason = "invalid_camera_calibration"
                else:
                    aff_arr = valid_aff
            ctrl_wh_raw = v_obj.get("control_header_size")
            ctrl_wh = (int(ctrl_wh_raw[0]), int(ctrl_wh_raw[1])) if ctrl_wh_raw is not None else None
            views[str(cam_id)] = ViewMetadata(
                camera_id=str(cam_id),
                width=w,
                height=h,
                source_kind=str(v_obj.get("source_kind", "correspondences")),
                source_path=str(v_obj["source_path"]) if v_obj.get("source_path") is not None else None,
                control_header_size=ctrl_wh,
                output_from_calibration=aff_arr,
                affine_unscorable_reason=str(aff_reason) if aff_reason is not None else None,
                resolved_resize_policy=str(v_obj["resolved_resize_policy"]) if v_obj.get("resolved_resize_policy") is not None else None,
            )

        pairs: dict[tuple[str, str], PairCorrespondences] = {}
        for p_obj in raw_pairs:
            if not isinstance(p_obj, Mapping):
                raise ValueError(f"Invalid pair entry in {in_path}")
            c0 = str(p_obj["camera_0"])
            c1 = str(p_obj["camera_1"])
            if c0 not in views or c1 not in views:
                raise ValueError(f"Pair ({c0!r}, {c1!r}) references camera missing from views {sorted(views)}")
            frames_list: list[FrameCorrespondences] = []
            for f_obj in p_obj.get("frames", []):
                if suffix == ".npz":
                    prefix = str(f_obj["array_prefix"])
                    kp0 = np.asarray(npz_handle[f"{prefix}_kp0"], dtype=np.float64).reshape(-1, 2)
                    kp1 = np.asarray(npz_handle[f"{prefix}_kp1"], dtype=np.float64).reshape(-1, 2)
                    conf = (
                        np.asarray(npz_handle[f"{prefix}_conf"], dtype=np.float64).reshape(-1)
                        if f_obj.get("has_confidence")
                        else None
                    )
                else:
                    raw_kp0 = f_obj["kp0"]
                    raw_kp1 = f_obj["kp1"]
                    kp0 = np.asarray(raw_kp0, dtype=np.float64).reshape(-1, 2) if len(raw_kp0) else np.empty((0, 2), dtype=np.float64)
                    kp1 = np.asarray(raw_kp1, dtype=np.float64).reshape(-1, 2) if len(raw_kp1) else np.empty((0, 2), dtype=np.float64)
                    conf_raw = f_obj.get("confidence")
                    conf = np.asarray(conf_raw, dtype=np.float64).reshape(-1) if conf_raw is not None else None
                if kp0.shape != kp1.shape:
                    raise ValueError(f"Mismatched kp0/kp1 shape for pair ({c0}, {c1}): {kp0.shape} vs {kp1.shape}")
                frames_list.append(
                    FrameCorrespondences(
                        frame_index=int(f_obj["frame_index"]),
                        kp0=kp0,
                        kp1=kp1,
                        confidence=conf,
                        pre_dropped_nonfinite_matches=int(f_obj.get("pre_dropped_nonfinite_matches", 0)),
                        pts_sec_0=float(f_obj["pts_sec_0"]) if f_obj.get("pts_sec_0") is not None else None,
                        pts_sec_1=float(f_obj["pts_sec_1"]) if f_obj.get("pts_sec_1") is not None else None,
                        frame_id=str(f_obj["frame_id"]) if f_obj.get("frame_id") is not None else None,
                    )
                )
            pairs[(c0, c1)] = PairCorrespondences(camera_0=c0, camera_1=c1, frames=tuple(frames_list))

        return CorrespondenceDataset(
            sample_id=str(header.get("sample_id", in_path.stem)),
            views=views,
            pairs=pairs,
            matcher=str(header.get("matcher", "external")),
            frame_sync_used=str(header.get("frame_sync_used", "external")),
            evaluation_config=dict(header.get("evaluation_config") or {}),
        )
    finally:
        if npz_handle is not None:
            npz_handle.close()


@dataclass(frozen=True)
class _DecodedFrame:
    gray: np.ndarray  # [H, W] uint8
    pts_sec: float | None
    frame_id: str


@dataclass(frozen=True)
class _DecodedViewStream:
    camera_id: str
    width: int
    height: int
    source_kind: Literal["mp4", "image_dir"]
    source_path: str
    nominal_fps: float | None
    frames: tuple[_DecodedFrame, ...]
    control_header_size: tuple[int, int] | None = None


def _probe_video_header_wh(video_path: Path) -> tuple[int, int] | None:
    if not video_path.is_file():
        return None
    try:
        import av

        with av.open(str(video_path)) as container:
            if not container.streams.video:
                return None
            vstream = container.streams.video[0]
            w, h = int(vstream.codec_context.width), int(vstream.codec_context.height)
            return (w, h) if (w > 0 and h > 0) else None
    except Exception:
        pass
    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                return None
            w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
            h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            return (w, h) if (w > 0 and h > 0) else None
        finally:
            cap.release()
    except Exception:
        return None


def _decode_video_stream(
    camera_id: str,
    video_path: Path,
    *,
    control_header_size: tuple[int, int] | None = None,
) -> _DecodedViewStream:
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found for {camera_id!r}: {video_path}")

    frames: list[_DecodedFrame] = []
    nominal_fps: float | None = None
    width = 0
    height = 0

    used_av = False
    try:
        import av

        used_av = True
        with av.open(str(video_path)) as container:
            if not container.streams.video:
                raise ValueError(f"No video stream in {video_path}")
            stream = container.streams.video[0]
            rate = stream.average_rate or stream.base_rate
            if rate is not None and float(rate) > 0.0:
                nominal_fps = float(rate)
            time_base = float(stream.time_base) if stream.time_base is not None else None
            for idx, frame in enumerate(container.decode(stream)):
                gray = frame.to_ndarray(format="gray")
                h, w = gray.shape
                if idx == 0:
                    width, height = int(w), int(h)
                elif (int(w), int(h)) != (width, height):
                    raise ValueError(f"Inconsistent frame dimensions in {video_path}: ({w}, {h}) vs ({width}, {height})")
                pts_sec = float(frame.pts * time_base) if (frame.pts is not None and time_base is not None) else None
                frames.append(_DecodedFrame(gray=gray, pts_sec=pts_sec, frame_id=f"{idx:06d}"))
    except ImportError:
        used_av = False

    if not used_av:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                raise ValueError(f"Failed to open video {video_path}")
            fps_val = float(cap.get(cv2.CAP_PROP_FPS))
            if math.isfinite(fps_val) and fps_val > 0.0:
                nominal_fps = fps_val
            idx = 0
            while True:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
                h, w = gray.shape[:2]
                if idx == 0:
                    width, height = int(w), int(h)
                elif (int(w), int(h)) != (width, height):
                    raise ValueError(f"Inconsistent frame dimensions in {video_path}: ({w}, {h}) vs ({width}, {height})")
                msec = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                pts_sec = (msec * 1e-3) if (math.isfinite(msec) and (idx == 0 or msec > 0.0)) else None
                frames.append(_DecodedFrame(gray=gray, pts_sec=pts_sec, frame_id=f"{idx:06d}"))
                idx += 1
        finally:
            cap.release()

    if not frames:
        raise ValueError(f"Decoded 0 frames for {camera_id!r} from {video_path}")

    return _DecodedViewStream(
        camera_id=camera_id,
        width=width,
        height=height,
        source_kind="mp4",
        source_path=str(video_path),
        nominal_fps=nominal_fps,
        frames=tuple(frames),
        control_header_size=control_header_size,
    )


def _decode_image_dir_stream(camera_id: str, dir_path: Path) -> _DecodedViewStream:
    if not dir_path.is_dir():
        raise FileNotFoundError(f"Image directory not found for {camera_id!r}: {dir_path}")
    import cv2

    img_files = sorted(
        (p for p in dir_path.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_SUFFIXES),
        key=lambda p: (p.stem, p.name),
    )
    if not img_files:
        raise ValueError(f"Image directory for {camera_id!r} contains no supported images: {dir_path}")

    seen_stems: set[str] = set()
    frames: list[_DecodedFrame] = []
    width = 0
    height = 0
    for idx, img_p in enumerate(img_files):
        if img_p.stem in seen_stems:
            raise ValueError(f"Duplicate image stem {img_p.stem!r} in {dir_path}")
        seen_stems.add(img_p.stem)
        gray = cv2.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Failed to read image {img_p}")
        h, w = gray.shape[:2]
        if idx == 0:
            width, height = int(w), int(h)
        elif (int(w), int(h)) != (width, height):
            raise ValueError(f"Non-uniform image dimensions in {dir_path}: ({w}, {h}) vs ({width}, {height}) at {img_p.name}")
        frames.append(_DecodedFrame(gray=gray, pts_sec=None, frame_id=img_p.stem))

    return _DecodedViewStream(
        camera_id=camera_id,
        width=width,
        height=height,
        source_kind="image_dir",
        source_path=str(dir_path),
        nominal_fps=None,
        frames=tuple(frames),
    )


def _resolve_artifact_path(raw_path: str, base_dir: Path) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    for root in (base_dir, base_dir.parent, Path.cwd()):
        resolved = root / candidate
        if resolved.exists():
            return resolved
    return base_dir / candidate


def _resolve_sample_outputs_views(
    sample_outputs_path: Path,
) -> tuple[str, dict[str, Path], dict[str, tuple[int, int] | None]]:
    """Resolve per-view MP4 paths and strictly separated ``control_path`` header sizes."""
    payload = json.loads(sample_outputs_path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        if len(payload) != 1 or not isinstance(payload[0], Mapping):
            raise ValueError(
                f"{sample_outputs_path} contains {len(payload)} entries; use --manifest or pass a single-sample object"
            )
        entry = payload[0]
    elif isinstance(payload, Mapping):
        entry = payload
    else:
        raise ValueError(f"Unsupported sample_outputs JSON structure in {sample_outputs_path}")

    camera_keys = entry.get("sample_camera_keys")
    if not isinstance(camera_keys, list) or not camera_keys:
        raise ValueError(f"Missing or empty 'sample_camera_keys' in {sample_outputs_path}")
    sample_id = str(entry.get("sample_name") or entry.get("sample_id") or sample_outputs_path.parent.name)
    base_dir = sample_outputs_path.parent

    if isinstance(entry.get("view_paths"), Mapping):
        view_paths = {str(k): _resolve_artifact_path(str(v), base_dir) for k, v in entry["view_paths"].items()}
    else:
        vision_raw = entry.get("vision_path")
        if not vision_raw:
            raise ValueError(f"Missing 'vision_path' in {sample_outputs_path}")
        vision_p = _resolve_artifact_path(str(vision_raw), base_dir)
        stem = vision_p.stem
        suffix = vision_p.suffix or ".mp4"
        view_paths = {}
        for idx, cam_key in enumerate(camera_keys):
            safe_name = _safe_multiview_camera_name(str(cam_key), idx)
            per_view_p = vision_p.with_name(f"{stem}_{safe_name}{suffix}")
            if not per_view_p.is_file():
                raise FileNotFoundError(
                    f"Per-view output video not found for camera {cam_key!r}: expected {per_view_p}"
                )
            view_paths[str(cam_key)] = per_view_p

    # Strictly probe control_path ONLY (never vision_path) for WSM full-frame header evidence.
    control_headers: dict[str, tuple[int, int] | None] = {str(k): None for k in camera_keys}
    control_raw = entry.get("control_path")
    if isinstance(entry.get("control_view_paths"), Mapping):
        for k, raw_cp in entry["control_view_paths"].items():
            if str(k) in control_headers and raw_cp:
                control_headers[str(k)] = _probe_video_header_wh(_resolve_artifact_path(str(raw_cp), base_dir))
    elif control_raw:
        ctrl_p = _resolve_artifact_path(str(control_raw), base_dir)
        c_stem = ctrl_p.stem
        c_suffix = ctrl_p.suffix or ".mp4"
        found_per_view_ctrl = False
        for idx, cam_key in enumerate(camera_keys):
            safe_name = _safe_multiview_camera_name(str(cam_key), idx)
            cand_ctrl = ctrl_p.with_name(f"{c_stem}_{safe_name}{c_suffix}")
            if cand_ctrl.is_file():
                control_headers[str(cam_key)] = _probe_video_header_wh(cand_ctrl)
                found_per_view_ctrl = True
        if not found_per_view_ctrl and ctrl_p.is_file():
            shared_wh = _probe_video_header_wh(ctrl_p)
            if shared_wh is not None:
                for cam_key in camera_keys:
                    control_headers[str(cam_key)] = shared_wh

    return sample_id, view_paths, control_headers


def _synchronize_decoded_streams(
    streams: Mapping[str, _DecodedViewStream],
    *,
    frame_sync: str,
    pts_tolerance_sec: float | None,
    start_offsets_sec: Mapping[str, float],
    frame_stride: int,
    max_frames: int | None,
) -> tuple[str, list[tuple[int, dict[str, _DecodedFrame]]]]:
    """Synchronize decoded view streams before frame_stride / max_frames slicing."""
    if not streams:
        raise ValueError("No view streams provided for synchronization")

    kinds = {s.source_kind for s in streams.values()}
    if len(kinds) > 1 and frame_sync == "auto_strict":
        raise ValueError(
            "Mixed MP4 and image-directory views require an explicit --frame-sync mode (e.g., --frame-sync index)"
        )

    effective_sync = frame_sync
    if effective_sync == "auto_strict":
        effective_sync = "pts_strict" if next(iter(kinds)) == "mp4" else "stem_strict"

    cam_ids = list(streams.keys())
    aligned_full: list[tuple[int, dict[str, _DecodedFrame]]] = []

    if effective_sync == "pts_strict":
        if kinds != {"mp4"}:
            raise ValueError("frame_sync='pts_strict' is only valid for video streams")
        counts = {cid: len(streams[cid].frames) for cid in cam_ids}
        if len(set(counts.values())) != 1:
            raise ValueError(f"Mismatched frame counts across views under pts_strict: {counts}")
        n_frames = next(iter(counts.values()))

        fps_candidates = [s.nominal_fps for s in streams.values() if s.nominal_fps is not None and s.nominal_fps > 0.0]
        tol_sec = (
            float(pts_tolerance_sec)
            if pts_tolerance_sec is not None
            else ((0.25 / min(fps_candidates)) if fps_candidates else 5e-3)
        )

        for cid in cam_ids:
            pts_seq = [fr.pts_sec for fr in streams[cid].frames]
            if any(t is None or not math.isfinite(t) for t in pts_seq):
                raise ValueError(
                    f"Missing or non-finite PTS timestamps in view {cid!r}; pass --frame-sync index to align by frame index"
                )
            pts_floats = [float(t) for t in pts_seq if t is not None]
            if any(b <= a for a, b in zip(pts_floats, pts_floats[1:])):
                raise ValueError(f"Non-monotonic PTS timestamps in view {cid!r}")

        for idx in range(n_frames):
            shifted = {
                cid: float(streams[cid].frames[idx].pts_sec or 0.0) - float(start_offsets_sec.get(cid, 0.0))
                for cid in cam_ids
            }
            mean_t = sum(shifted.values()) / len(shifted)
            max_dev = max(abs(t - mean_t) for t in shifted.values())
            if max_dev > tol_sec:
                raise ValueError(
                    f"PTS synchronization mismatch at frame {idx}: max deviation {max_dev:.6f}s exceeds tolerance "
                    f"{tol_sec:.6f}s (timestamps={shifted})"
                )
            aligned_full.append((idx, {cid: streams[cid].frames[idx] for cid in cam_ids}))

    elif effective_sync == "index":
        counts = {cid: len(streams[cid].frames) for cid in cam_ids}
        if len(set(counts.values())) != 1:
            raise ValueError(f"Mismatched frame counts across views under frame_sync='index': {counts}")
        n_frames = next(iter(counts.values()))
        for idx in range(n_frames):
            aligned_full.append((idx, {cid: streams[cid].frames[idx] for cid in cam_ids}))

    elif effective_sync == "stem_strict":
        ref_cid = cam_ids[0]
        ref_stems = [fr.frame_id for fr in streams[ref_cid].frames]
        for cid in cam_ids[1:]:
            stems = [fr.frame_id for fr in streams[cid].frames]
            if stems != ref_stems:
                missing = sorted(set(ref_stems) - set(stems))[:5]
                extra = sorted(set(stems) - set(ref_stems))[:5]
                raise ValueError(
                    f"Frame stem mismatch between {ref_cid!r} and {cid!r} under stem_strict "
                    f"(missing={missing}, extra={extra}); pass --frame-sync intersect_ids if intentional"
                )
        for idx in range(len(ref_stems)):
            aligned_full.append((idx, {cid: streams[cid].frames[idx] for cid in cam_ids}))

    elif effective_sync == "intersect_ids":
        maps = {cid: {fr.frame_id: fr for fr in streams[cid].frames} for cid in cam_ids}
        common_ids = sorted(set.intersection(*(set(m.keys()) for m in maps.values())))
        if not common_ids:
            raise ValueError("Empty frame stem intersection across views under frame_sync='intersect_ids'")
        for idx, fid in enumerate(common_ids):
            aligned_full.append((idx, {cid: maps[cid][fid] for cid in cam_ids}))

    else:
        raise ValueError(f"Unsupported frame_sync: {effective_sync!r}")

    sliced = aligned_full[::frame_stride]
    if max_frames is not None:
        sliced = sliced[:max_frames]
    if not sliced:
        raise ValueError("No synchronized frames remain after applying frame_stride/max_frames")
    return effective_sync, sliced


def _match_sift_pair_frame(
    gray0: np.ndarray,
    gray1: np.ndarray,
    *,
    sift: Any,
    ratio_thresh: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import cv2

    kps0, desc0 = sift.detectAndCompute(gray0, None)
    kps1, desc1 = sift.detectAndCompute(gray1, None)
    if desc0 is None or desc1 is None or len(kps0) < 2 or len(kps1) < 2:
        return (
            np.empty((0, 2), dtype=np.float64),
            np.empty((0, 2), dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )

    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    knn_01 = bf.knnMatch(desc0, desc1, k=2)
    knn_10 = bf.knnMatch(desc1, desc0, k=2)

    forward_good: dict[int, tuple[int, float]] = {}
    for pair in knn_01:
        if len(pair) < 2:
            continue
        m, n = pair[0], pair[1]
        if n.distance > 0.0 and m.distance < ratio_thresh * n.distance:
            ratio_score = 1.0 - (m.distance / n.distance)
            forward_good[m.queryIdx] = (m.trainIdx, float(ratio_score))

    backward_good: dict[int, int] = {}
    for pair in knn_10:
        if len(pair) < 2:
            continue
        m, n = pair[0], pair[1]
        if n.distance > 0.0 and m.distance < ratio_thresh * n.distance:
            backward_good[m.queryIdx] = m.trainIdx

    pts0: list[tuple[float, float]] = []
    pts1: list[tuple[float, float]] = []
    confs: list[float] = []
    for idx0 in sorted(forward_good):
        idx1, score = forward_good[idx0]
        if backward_good.get(idx1) == idx0:
            pts0.append((float(kps0[idx0].pt[0]), float(kps0[idx0].pt[1])))
            pts1.append((float(kps1[idx1].pt[0]), float(kps1[idx1].pt[1])))
            confs.append(score)

    if not pts0:
        return (
            np.empty((0, 2), dtype=np.float64),
            np.empty((0, 2), dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    return (
        np.asarray(pts0, dtype=np.float64),
        np.asarray(pts1, dtype=np.float64),
        np.asarray(confs, dtype=np.float64),
    )


def extract_sample_correspondences(
    *,
    rig: RigSpec,
    config: EvaluationConfig,
    sample_id: str = "sample",
    sample_outputs_path: Path | str | None = None,
    explicit_views: Mapping[str, Path | str] | None = None,
    explicit_pairs: Sequence[tuple[str, str]] | None = None,
) -> CorrespondenceDataset:
    """Decode views, strictly verify frame synchronization, discover pairs, and extract correspondences."""
    if (sample_outputs_path is None) == (explicit_views is None):
        raise ValueError("Specify exactly one of sample_outputs_path or explicit_views")

    control_headers: dict[str, tuple[int, int] | None] = {}
    raw_paths: dict[str, Path] = {}
    if sample_outputs_path is not None:
        resolved_id, raw_paths, control_headers = _resolve_sample_outputs_views(Path(sample_outputs_path))
        if sample_id == "sample":
            sample_id = resolved_id
    else:
        assert explicit_views is not None
        raw_paths = {str(k): Path(v) for k, v in explicit_views.items()}

    streams: dict[str, _DecodedViewStream] = {}
    for cam_id, p in raw_paths.items():
        if cam_id not in rig.cameras:
            raise ValueError(f"Input view camera {cam_id!r} is absent from rig {sorted(rig.cameras)}")
        if p.is_dir():
            streams[cam_id] = _decode_image_dir_stream(cam_id, p)
        else:
            streams[cam_id] = _decode_video_stream(cam_id, p, control_header_size=control_headers.get(cam_id))

    sync_used, synced_frames = _synchronize_decoded_streams(
        streams,
        frame_sync=config.frame_sync,
        pts_tolerance_sec=config.pts_tolerance_sec,
        start_offsets_sec=config.start_offsets_sec,
        frame_stride=config.frame_stride,
        max_frames=config.max_frames,
    )

    observed_wh = {cid: (st.width, st.height) for cid, st in streams.items()}
    resolved_affines: dict[str, tuple[np.ndarray | None, str | None, str]] = {}
    view_metas: dict[str, ViewMetadata] = {}

    for cid, st in streams.items():
        aff, aff_err, policy_label = resolve_view_affine(
            rig.cameras[cid],
            (st.width, st.height),
            resize_policy=config.resize_policy,
            override_camera_resize_policy=config.override_camera_resize_policy,
            assume_calibration_is_media=config.assume_calibration_is_media,
            cli_media_size=config.media_size,
            cli_media_mapping=config.media_mapping,
            wsm_control_header_wh=st.control_header_size,
            recompute_calibration_affine=config.recompute_calibration_affine,
        )
        resolved_affines[cid] = (aff, aff_err, policy_label)
        view_metas[cid] = ViewMetadata(
            camera_id=cid,
            width=st.width,
            height=st.height,
            source_kind=st.source_kind,
            source_path=st.source_path,
            control_header_size=st.control_header_size,
            output_from_calibration=aff,
            affine_unscorable_reason=aff_err,
            resolved_resize_policy=policy_label,
        )

    selected_pairs, pair_geom = discover_candidate_pairs(
        rig,
        list(streams.keys()),
        observed_wh,
        resolved_affines,
        explicit_pairs=explicit_pairs,
        pair_mode=config.pair_mode,
        min_ray_z=config.min_ray_z,
        overlap_angle_threshold_deg=config.overlap_angle_threshold_deg,
        min_mutual_grid_rays=config.min_mutual_grid_rays,
        pose_rig_mode=config.pose_rig_mode,
        min_shared_pose_frames=config.min_shared_pose_frames,
        max_translation_drift_m=config.max_pose_translation_drift_m,
        max_rotation_drift_rad=config.max_pose_rotation_drift_rad,
    )

    pairs_dict: dict[tuple[str, str], PairCorrespondences] = {}
    has_healthy_pairs = any(not reasons for _, reasons in pair_geom.values())

    if config.matcher == "lightglue_aliked":
        try:
            import lightglue  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Matcher 'lightglue_aliked' requires optional dependency 'lightglue'; use --matcher sift_ratio"
            ) from exc

    sift = None
    if has_healthy_pairs and config.matcher == "sift_ratio":
        import cv2

        cv2.setRNGSeed(int(config.ransac_seed))
        sift = cv2.SIFT_create(nfeatures=int(config.sift_max_features))

    for c0, c1 in selected_pairs:
        _, pre_reasons = pair_geom[(c0, c1)]
        frame_corrs: list[FrameCorrespondences] = []
        for frame_idx, per_cam_frame in synced_frames:
            f0 = per_cam_frame[c0]
            f1 = per_cam_frame[c1]
            if pre_reasons or sift is None:
                kp0 = np.empty((0, 2), dtype=np.float64)
                kp1 = np.empty((0, 2), dtype=np.float64)
                conf = np.empty(0, dtype=np.float64)
            else:
                kp0, kp1, conf = _match_sift_pair_frame(
                    f0.gray,
                    f1.gray,
                    sift=sift,
                    ratio_thresh=config.sift_ratio_thresh,
                )
            frame_corrs.append(
                FrameCorrespondences(
                    frame_index=int(frame_idx),
                    kp0=kp0,
                    kp1=kp1,
                    confidence=conf,
                    pre_dropped_nonfinite_matches=0,
                    pts_sec_0=f0.pts_sec,
                    pts_sec_1=f1.pts_sec,
                    frame_id=f0.frame_id,
                )
            )
        pairs_dict[(c0, c1)] = PairCorrespondences(camera_0=c0, camera_1=c1, frames=tuple(frame_corrs))

    return CorrespondenceDataset(
        sample_id=sample_id,
        views=view_metas,
        pairs=pairs_dict,
        matcher=config.matcher,
        frame_sync_used=sync_used,
        evaluation_config=config.to_dict(),
    )


def _aggregate_scored_pairs(scored_pairs: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    if not scored_pairs:
        return None, None

    req_means = [float(p["requested_rig_sampson"]["mean_px"]) for p in scored_pairs]
    req_frame_means = [float(p["requested_rig_sampson"]["frame_mean_px"]) for p in scored_pairs]
    req_medians = [float(p["requested_rig_sampson"]["median_px"]) for p in scored_pairs]
    fit_means = [float(p["fitted_sampson"]["mean_px"]) for p in scored_pairs]
    fit_frame_means = [float(p["fitted_sampson"]["frame_mean_px"]) for p in scored_pairs]
    fit_medians = [float(p["fitted_sampson"]["median_px"]) for p in scored_pairs]
    gaps = [float(p["adherence_gap_mean_px"]) for p in scored_pairs]
    ratios = [float(p["adherence_ratio_mean"]) for p in scored_pairs if p["adherence_ratio_mean"] is not None]

    pair_macro = {
        "scored_pairs": len(scored_pairs),
        "requested_rig_mean_px": float(np.mean(req_means)),
        "requested_rig_frame_mean_px": float(np.mean(req_frame_means)),
        "requested_rig_median_px": float(np.mean(req_medians)),
        "fitted_mean_px": float(np.mean(fit_means)),
        "fitted_frame_mean_px": float(np.mean(fit_frame_means)),
        "fitted_median_px": float(np.mean(fit_medians)),
        "adherence_gap_mean_px": float(np.mean(gaps)),
        "adherence_ratio_mean": float(np.mean(ratios)) if ratios else None,
    }

    req_weights = [int(p["requested_rig_sampson"]["scored_matches"]) for p in scored_pairs]
    fit_weights = [int(p["fitted_sampson"]["scored_matches"]) for p in scored_pairs]
    total_req_m = sum(req_weights)
    total_fit_m = sum(fit_weights)
    micro_req = sum(m * w for m, w in zip(req_means, req_weights)) / total_req_m
    micro_fit = sum(m * w for m, w in zip(fit_means, fit_weights)) / total_fit_m
    match_micro = {
        "total_scored_matches_requested": int(total_req_m),
        "total_scored_matches_fitted": int(total_fit_m),
        "requested_rig_mean_px": float(micro_req),
        "fitted_mean_px": float(micro_fit),
        "adherence_gap_mean_px": float(micro_req - micro_fit),
        "adherence_ratio_mean": float(micro_req / micro_fit) if micro_fit > 1e-6 else None,
    }
    return pair_macro, match_micro


def evaluate_sample(
    *,
    rig: RigSpec,
    config: EvaluationConfig,
    sample_id: str = "sample",
    correspondences_path: Path | str | None = None,
    correspondence_dataset: CorrespondenceDataset | None = None,
    sample_outputs_path: Path | str | None = None,
    explicit_views: Mapping[str, Path | str] | None = None,
    explicit_pairs: Sequence[tuple[str, str]] | None = None,
    save_correspondences_path: Path | str | None = None,
) -> dict[str, Any]:
    """Evaluate a single multiview sample and optionally export replayable correspondences."""
    has_corr = correspondences_path is not None or correspondence_dataset is not None
    has_media = sample_outputs_path is not None or explicit_views is not None
    if has_corr == has_media:
        raise ValueError("Specify either correspondences or media inputs (sample_outputs / views), not both")

    if has_corr:
        if (config.frame_stride != 1 or config.max_frames is not None) and not config.reslice_correspondences:
            raise ValueError(
                "--frame-stride / --max-frames are disallowed with --correspondences unless --reslice-correspondences is passed"
            )
        dataset = (
            correspondence_dataset
            if correspondence_dataset is not None
            else load_correspondences(correspondences_path)  # type: ignore[arg-type]
        )
        if sample_id != "sample":
            dataset = replace(dataset, sample_id=sample_id)
    else:
        dataset = extract_sample_correspondences(
            rig=rig,
            config=config,
            sample_id=sample_id,
            sample_outputs_path=sample_outputs_path,
            explicit_views=explicit_views,
            explicit_pairs=explicit_pairs,
        )

    observed_wh = {cid: (vm.width, vm.height) for cid, vm in dataset.views.items()}
    resolved_affines: dict[str, tuple[np.ndarray | None, str | None, str]] = {}
    updated_views: dict[str, ViewMetadata] = {}

    for cid, vm in dataset.views.items():
        if cid not in rig.cameras:
            raise ValueError(f"Correspondence view camera {cid!r} is absent from rig {sorted(rig.cameras)}")
        aff, aff_err, policy_label = resolve_view_affine(
            rig.cameras[cid],
            (vm.width, vm.height),
            resize_policy=config.resize_policy,
            override_camera_resize_policy=config.override_camera_resize_policy,
            assume_calibration_is_media=config.assume_calibration_is_media,
            cli_media_size=config.media_size,
            cli_media_mapping=config.media_mapping,
            wsm_control_header_wh=vm.control_header_size,
            saved_output_from_calibration=vm.output_from_calibration,
            saved_affine_unscorable_reason=vm.affine_unscorable_reason,
            recompute_calibration_affine=config.recompute_calibration_affine,
        )
        resolved_affines[cid] = (aff, aff_err, policy_label)
        updated_views[cid] = replace(
            vm,
            output_from_calibration=aff,
            affine_unscorable_reason=aff_err,
            resolved_resize_policy=policy_label,
        )

    selected_pairs, pair_geom = discover_candidate_pairs(
        rig,
        list(updated_views.keys()),
        observed_wh,
        resolved_affines,
        explicit_pairs=explicit_pairs,
        pair_mode=config.pair_mode,
        min_ray_z=config.min_ray_z,
        overlap_angle_threshold_deg=config.overlap_angle_threshold_deg,
        min_mutual_grid_rays=config.min_mutual_grid_rays,
        pose_rig_mode=config.pose_rig_mode,
        min_shared_pose_frames=config.min_shared_pose_frames,
        max_translation_drift_m=config.max_pose_translation_drift_m,
        max_rotation_drift_rad=config.max_pose_rotation_drift_rad,
    )

    target = config.target_pinhole()
    pair_reports: list[dict[str, Any]] = []
    export_pairs: dict[tuple[str, str], PairCorrespondences] = {}

    for c0, c1 in selected_pairs:
        t01, pre_reasons = pair_geom[(c0, c1)]
        pair_corr = dataset.pairs.get((c0, c1))
        reversed_corr = False
        if pair_corr is None and (c1, c0) in dataset.pairs:
            pair_corr = dataset.pairs[(c1, c0)]
            reversed_corr = True
        if pair_corr is None and not pre_reasons:
            raise ValueError(
                f"Selected camera pair ({c0!r}, {c1!r}) is missing from correspondence file; "
                f"available pairs: {sorted(dataset.pairs.keys())}"
            )

        raw_frames = list(pair_corr.frames) if pair_corr is not None else []
        if has_corr and config.reslice_correspondences:
            raw_frames = raw_frames[:: config.frame_stride]
            if config.max_frames is not None:
                raw_frames = raw_frames[: config.max_frames]

        slices: list[FrameMatchSlice] = []
        for fr in raw_frames:
            kp0_f = fr.kp1 if reversed_corr else fr.kp0
            kp1_f = fr.kp0 if reversed_corr else fr.kp1
            pts0 = fr.pts_sec_1 if reversed_corr else fr.pts_sec_0
            pts1 = fr.pts_sec_0 if reversed_corr else fr.pts_sec_1
            slices.append(
                FrameMatchSlice(
                    frame_index=fr.frame_index,
                    kp0=kp0_f,
                    kp1=kp1_f,
                    pre_dropped_nonfinite_matches=fr.pre_dropped_nonfinite_matches,
                    pts_sec_0=pts0,
                    pts_sec_1=pts1,
                    frame_id=fr.frame_id,
                )
            )

        aff0, _, _ = resolved_affines[c0]
        aff1, _, _ = resolved_affines[c1]
        cal0 = rig.cameras[c0].calibration
        cal1 = rig.cameras[c1].calibration

        rectified: RectifiedPairCorrespondences | None = None
        if not pre_reasons and aff0 is not None and aff1 is not None and cal0 is not None and cal1 is not None:
            rectified = rectify_pair_correspondences(
                slices,
                calibration_0=cal0,
                calibration_1=cal1,
                output_from_calibration_0=aff0,
                output_from_calibration_1=aff1,
                target=target,
                min_ray_z=config.min_ray_z,
            )
            export_frames = tuple(
                FrameCorrespondences(
                    frame_index=fs.frame_index,
                    kp0=fs.kp0,
                    kp1=fs.kp1,
                    pre_dropped_nonfinite_matches=fs.pre_dropped_nonfinite_matches,
                    pts_sec_0=fs.pts_sec_0,
                    pts_sec_1=fs.pts_sec_1,
                    frame_id=fs.frame_id,
                )
                for fs in rectified.finite_slices
            )
        else:
            # Still sanitize any non-finite rows inductively when exporting unscorable pairs.
            sanitized_frames: list[FrameCorrespondences] = []
            for sl in slices:
                kp0_arr = np.asarray(sl.kp0, dtype=np.float64).reshape(-1, 2) if len(sl.kp0) else np.empty((0, 2), dtype=np.float64)
                kp1_arr = np.asarray(sl.kp1, dtype=np.float64).reshape(-1, 2) if len(sl.kp1) else np.empty((0, 2), dtype=np.float64)
                fmask = np.isfinite(kp0_arr).all(axis=1) & np.isfinite(kp1_arr).all(axis=1)
                newly_dropped = int(len(kp0_arr) - int(np.sum(fmask)))
                sanitized_frames.append(
                    FrameCorrespondences(
                        frame_index=sl.frame_index,
                        kp0=kp0_arr[fmask],
                        kp1=kp1_arr[fmask],
                        pre_dropped_nonfinite_matches=int(sl.pre_dropped_nonfinite_matches) + newly_dropped,
                        pts_sec_0=sl.pts_sec_0,
                        pts_sec_1=sl.pts_sec_1,
                        frame_id=sl.frame_id,
                    )
                )
            export_frames = tuple(sanitized_frames)

        export_pairs[(c0, c1)] = PairCorrespondences(camera_0=c0, camera_1=c1, frames=export_frames)

        pair_report = evaluate_pair_correspondences(
            camera_0=c0,
            camera_1=c1,
            rectified=rectified,
            target=target,
            T_0_from_1=t01,
            pre_unscorable_reasons=pre_reasons,
            min_baseline_m=config.min_baseline_m,
            min_matches=config.min_matches,
            ransac_thresh_px=config.ransac_thresh_px,
            ransac_confidence=config.ransac_confidence,
            ransac_max_iters=config.ransac_max_iters,
            ransac_seed=config.ransac_seed,
            min_inliers=config.min_inliers,
            min_inlier_ratio=config.min_inlier_ratio,
            min_design_conditioning=config.min_design_conditioning,
            epipole_grad_tol=config.epipole_grad_tol,
            fit_backend=config.fit_backend,
        )
        pair_reports.append(pair_report)

    if save_correspondences_path is not None:
        export_dataset = CorrespondenceDataset(
            sample_id=dataset.sample_id,
            views=updated_views,
            pairs=export_pairs,
            matcher=dataset.matcher,
            frame_sync_used=dataset.frame_sync_used,
            evaluation_config=config.to_dict(),
        )
        save_correspondences(export_dataset, save_correspondences_path)

    scored_list = [p for p in pair_reports if p["status"] == "scored"]
    unscorable_list = [p for p in pair_reports if p["status"] != "scored"]
    if not pair_reports:
        sample_status = "no_overlapping_pairs"
    elif scored_list:
        sample_status = "scored"
    else:
        sample_status = "unscorable"

    pair_macro, match_micro = _aggregate_scored_pairs(scored_list)
    reason_counts: dict[str, int] = {}
    for p in unscorable_list:
        for r in p["unscorable_reasons"]:
            reason_counts[r] = reason_counts.get(r, 0) + 1

    return {
        "schema_version": "cosmos_auto_rig_report_v1",
        "mode": "single_sample",
        "sample_id": dataset.sample_id,
        "sample_status": sample_status,
        "matcher": dataset.matcher,
        "frame_sync_used": dataset.frame_sync_used,
        "rig_provenance": rig.provenance,
        "rectified_target": target.to_dict(),
        "evaluation_config": config.to_dict(),
        "views": {cid: vm.to_json_dict() for cid, vm in updated_views.items()},
        "candidate_pairs": len(pair_reports),
        "scored_pairs": len(scored_list),
        "unscorable_pairs": len(unscorable_list),
        "unscorable_pair_reason_counts": reason_counts,
        "pair_macro": pair_macro,
        "match_micro": match_micro,
        "pairs": pair_reports,
    }


def _load_manifest_entries(manifest_path: Path) -> list[dict[str, Any]]:
    text = manifest_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty manifest file: {manifest_path}")
    if manifest_path.suffix.lower() == ".jsonl":
        entries = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        parsed = json.loads(text)
        if isinstance(parsed, Mapping) and isinstance(parsed.get("samples"), list):
            entries = list(parsed["samples"])
        elif isinstance(parsed, list):
            entries = list(parsed)
        else:
            raise ValueError(f"Manifest {manifest_path} must be a JSON list, {'samples': [...]}, or .jsonl")
    if not entries or not all(isinstance(e, Mapping) for e in entries):
        raise ValueError(f"Manifest {manifest_path} must contain one or more sample objects")
    return [dict(e) for e in entries]


def evaluate_manifest(
    manifest_path: Path | str,
    *,
    default_rig: RigSpec | None,
    config: EvaluationConfig,
    explicit_pairs: Sequence[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Evaluate a multi-sample manifest and aggregate sample_macro, pair_macro, and match_micro."""
    m_path = Path(manifest_path)
    base_dir = m_path.parent
    entries = _load_manifest_entries(m_path)

    sample_reports: list[dict[str, Any]] = []
    all_scored_pairs: list[dict[str, Any]] = []
    status_counts: dict[str, int] = {"scored": 0, "unscorable": 0, "no_overlapping_pairs": 0}
    reason_counts: dict[str, int] = {}

    for idx, item in enumerate(entries):
        sample_id = str(item.get("sample_id") or item.get("id") or f"sample_{idx:04d}")
        if any(k in item for k in ("rig", "ftheta_tar", "pose_tar", "parquet_sidecars")):
            sample_rig = load_rig(
                rig_json=_resolve_artifact_path(str(item["rig"]), base_dir) if item.get("rig") else None,
                ftheta_tar=_resolve_artifact_path(str(item["ftheta_tar"]), base_dir) if item.get("ftheta_tar") else None,
                pose_tar=_resolve_artifact_path(str(item["pose_tar"]), base_dir) if item.get("pose_tar") else None,
                parquet_sidecars=(
                    _resolve_artifact_path(str(item["parquet_sidecars"]), base_dir)
                    if item.get("parquet_sidecars")
                    else None
                ),
            )
        elif default_rig is not None:
            sample_rig = default_rig
        else:
            raise ValueError(f"Sample {sample_id!r} in {m_path} has no rig source and no CLI default rig was supplied")

        corr_p = _resolve_artifact_path(str(item["correspondences"]), base_dir) if item.get("correspondences") else None
        so_p = _resolve_artifact_path(str(item["sample_outputs"]), base_dir) if item.get("sample_outputs") else None
        views_map = (
            {str(k): _resolve_artifact_path(str(v), base_dir) for k, v in item["views"].items()}
            if isinstance(item.get("views"), Mapping)
            else None
        )

        report = evaluate_sample(
            rig=sample_rig,
            config=config,
            sample_id=sample_id,
            correspondences_path=corr_p,
            sample_outputs_path=so_p,
            explicit_views=views_map,
            explicit_pairs=explicit_pairs,
        )
        sample_reports.append(report)
        st = report["sample_status"]
        status_counts[st] = status_counts.get(st, 0) + 1
        for p in report["pairs"]:
            if p["status"] == "scored":
                all_scored_pairs.append(p)
            else:
                for r in p["unscorable_reasons"]:
                    reason_counts[r] = reason_counts.get(r, 0) + 1

    scored_samples = [s for s in sample_reports if s["sample_status"] == "scored" and s["pair_macro"] is not None]
    if scored_samples:
        s_ratios = [
            float(s["pair_macro"]["adherence_ratio_mean"])
            for s in scored_samples
            if s["pair_macro"]["adherence_ratio_mean"] is not None
        ]
        sample_macro: dict[str, Any] | None = {
            "scored_samples": len(scored_samples),
            "requested_rig_mean_px": float(np.mean([s["pair_macro"]["requested_rig_mean_px"] for s in scored_samples])),
            "requested_rig_frame_mean_px": float(
                np.mean([s["pair_macro"]["requested_rig_frame_mean_px"] for s in scored_samples])
            ),
            "requested_rig_median_px": float(
                np.mean([s["pair_macro"]["requested_rig_median_px"] for s in scored_samples])
            ),
            "fitted_mean_px": float(np.mean([s["pair_macro"]["fitted_mean_px"] for s in scored_samples])),
            "fitted_frame_mean_px": float(np.mean([s["pair_macro"]["fitted_frame_mean_px"] for s in scored_samples])),
            "fitted_median_px": float(np.mean([s["pair_macro"]["fitted_median_px"] for s in scored_samples])),
            "adherence_gap_mean_px": float(np.mean([s["pair_macro"]["adherence_gap_mean_px"] for s in scored_samples])),
            "adherence_ratio_mean": float(np.mean(s_ratios)) if s_ratios else None,
        }
    else:
        sample_macro = None

    pair_macro, match_micro = _aggregate_scored_pairs(all_scored_pairs)
    manifest_status = (
        "scored"
        if scored_samples
        else ("no_overlapping_pairs" if status_counts.get("unscorable", 0) == 0 else "unscorable")
    )

    return {
        "schema_version": "cosmos_auto_rig_report_v1",
        "mode": "manifest",
        "manifest_path": str(m_path),
        "manifest_status": manifest_status,
        "rectified_target": config.target_pinhole().to_dict(),
        "evaluation_config": config.to_dict(),
        "total_samples": len(sample_reports),
        "sample_status_counts": status_counts,
        "unscorable_pair_reason_counts": reason_counts,
        "sample_macro": sample_macro,
        "pair_macro": pair_macro,
        "match_micro": match_micro,
        "samples": sample_reports,
    }
