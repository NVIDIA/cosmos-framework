# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Radar and LiDAR KPI dumps of a joint sensor sample, in the training sampler's layout.

The fixed-clip reads score ``Iter<N>/<stem>_radar_kpi.npz`` and ``Iter<N>/<stem>_lidar_kpi.npz`` written by the training
sampler (``callbacks/every_n_draw_sample``: ``_radar_ambiguity_report`` and the LiDAR KPI dump). This module writes the
same files for an inference request, opt-in per sensor (``radar.write_kpi_dump`` / ``lidar.write_kpi_dump``), so the
same scorers read an inference run unchanged:

* radar: rows ``[map control, real scans, decoded clean radar tokens, generated]`` (the sparse encoding of
  ``evaluation/tokenizer/radar/kpi_dump``), ``labels``, ``shape`` ``[T,H,W]``, the true per-scan ambiguity ``true_a``,
  the radar's clean frames ``condition_frames``, ``radar_frame_indices`` (camera clock), ``radar_ego_speed`` (the
  sensor's own speed from the archive manifest), ``key`` (the clip) and ``url`` (the archive), ``summary_json``;
* LiDAR: ``rows_<i>`` ``[C,T,H,W]`` float16 for ``[real LiDAR, decoded clean tokens, generated]`` (no HD-map control,
  as the sampler drops it), ``labels``, ``key``, ``url``, ``condition_frames``.

"Decoded clean tokens" is the measured clip through the checkpoint's own sensor tokenizer (encode then decode): the
tokenizer ceiling the scorers normalise by. The real radar scans come from the request's ``radar_bev`` archive (the one
the map control is read from); the real LiDAR from ``lidar.reference_path``. Files go under
``<output_dir>/Iter000000000/``: an inference request has no training iteration, and the scorers glob ``Iter*/``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cosmos_framework.evaluation.tokenizer.radar.kpi_dump import (
    radar_target_latent_stats,
    sparse_radar_clip,
)
from cosmos_framework.inference.pipelines.joint_sensor_transfer import (
    JointCamLidarGenerationOutput,
    JointCamRadarGenerationOutput,
    decoded_radar_a_hat,
)
from cosmos_framework.inference.postprocessing.radar_bench_clips import load_reference_scans
from cosmos_framework.inference.preprocessing import joint_sensor_requests
from cosmos_framework.inference.preprocessing.lidar_ar_requests import (
    _as_lidar_control_uri,
    conform_lidar_control_width,
)
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleArgs
from cosmos_framework.runtime.logging import log

KPI_ITERATION_DIR = "Iter000000000"
RADAR_LABELS = ("radar control signal", "real radar", "decoded clean radar tokens")
LIDAR_LABELS = ("real LiDAR", "decoded clean tokens")


def kpi_dump_stem(sample: OmniSampleArgs) -> str:
    """``<name>_ReplicateID0000_Sample_Iter000000000``: the sampler's artifact stem, one replica, no iteration."""
    return f"{sample.name}_ReplicateID0000_Sample_{KPI_ITERATION_DIR}"


_MADS_CLIP_KEY = re.compile(r"^[0-9a-f-]{36}_\d+_\d+$")


def clip_key_of(path: str, sample_name: str) -> str:
    """The MADS clip key the fixed-clip scorers pair by: the archive's stem when it is one
    (``.../<session>_<start_us>_<end_us>.tar``), else the sample name up to any ``__<variant>`` suffix (an archive saved
    under a generic name, e.g. ``front_radar_ars620.tar`` pulled from Lance, must not merge every clip into one key)."""
    stem = Path(path.rsplit("/", 1)[-1]).stem
    return stem if _MADS_CLIP_KEY.match(stem) else sample_name.split("__", 1)[0]


def _device(pipeline: Any) -> torch.device:
    return torch.device(getattr(pipeline, "device", None) or ("cuda" if torch.cuda.is_available() else "cpu"))


def radar_kpi_payload(
    *,
    control: torch.Tensor,  # [6,T,H,W]
    real: torch.Tensor,  # [6,T,H,W]
    clean: torch.Tensor,  # [6,T,H,W]
    generated: torch.Tensor,  # [6,T,H,W]
    guidance: float,
    true_a: np.ndarray,  # [T]
    ego_speed: np.ndarray,  # [T]
    frame_ids: np.ndarray,  # [T]
    condition_frames: list[int],
    key: str,
    url: str,
    summary: dict[str, Any],
) -> dict[str, np.ndarray]:
    """The ``*_radar_kpi.npz`` arrays of one sample (the sampler's ``_radar_ambiguity_report`` layout)."""
    rows = [control, real, clean, generated]
    shapes = {tuple(row.shape[-3:]) for row in rows}
    if len(shapes) != 1:
        raise ValueError(f"radar KPI rows must share one [T,H,W], got {sorted(shapes)}")
    labels = [*RADAR_LABELS, f"generated radar (guidance {guidance})"]
    payload: dict[str, np.ndarray] = {
        "labels": np.array(labels),
        "shape": np.array(rows[0].shape[-3:], dtype=np.int32),
        "true_a": np.asarray(true_a, dtype=np.float32),
        "condition_frames": np.array(condition_frames, dtype=np.int32),
        "summary_json": np.array(json.dumps(summary)),
        "key": np.array(key),
        "url": np.array(url),
        "radar_frame_indices": np.asarray(frame_ids, dtype=np.float32),
        "radar_ego_speed": np.asarray(ego_speed, dtype=np.float32),
    }
    for row_index, row in enumerate(rows):
        for name, value in sparse_radar_clip(row).items():
            payload[f"row{row_index}_{name}"] = value
    return payload


def lidar_kpi_payload(
    *,
    real: torch.Tensor,  # [C,T,H,W]
    clean: torch.Tensor,  # [C,T,H,W]
    generated: torch.Tensor,  # [C,T,H,W]
    guidance: float,
    condition_frames: list[int],
    key: str,
    url: str,
) -> dict[str, np.ndarray]:
    """The ``*_lidar_kpi.npz`` arrays of one sample (the sampler's LiDAR KPI dump layout, HD-map control dropped)."""
    rows = [real, clean, generated]
    payload: dict[str, np.ndarray] = {
        "labels": np.array([*LIDAR_LABELS, f"generated LiDAR (guidance {guidance})"]),
        "key": np.array(key),
        "url": np.array(url),
        "condition_frames": np.array(condition_frames, dtype=np.int32),
    }
    for row_index, row in enumerate(rows):
        clip = row.reshape(-1, *row.shape[-3:]) if row.ndim > 4 else row  # [C,T,H,W]
        payload[f"rows_{row_index}"] = clip.detach().float().cpu().half().numpy()
    return payload


def radar_latent_payload(
    pipeline: Any, *, clean_latent: torch.Tensor | None, generated_latent: torch.Tensor | None
) -> dict[str, np.ndarray]:
    """``latent_clean`` / ``latent_generated0`` (float16 ``[C,T,H,W]``) and ``latent_raw_mean`` / ``latent_raw_std`` (``[C]``),
    the keys of the sampler's ``radar_kpi_dump_latents``; a missing latent or statistic is left out."""
    payload: dict[str, np.ndarray] = {}
    for name, latent in (("latent_clean", clean_latent), ("latent_generated0", generated_latent)):
        if latent is not None:
            payload[name] = latent.detach().float().reshape(latent.shape[-4:]).cpu().half().numpy()
    stats = radar_target_latent_stats(pipeline)
    if stats is not None:
        payload["latent_raw_mean"] = stats[0].detach().float().reshape(-1).cpu().numpy()
        payload["latent_raw_std"] = stats[1].detach().float().reshape(-1).cpu().numpy()
    return payload


@torch.no_grad()
def save_surround_radar_kpi_dumps(
    sample: OmniSampleArgs, joint_output: JointCamRadarGenerationOutput, *, pipeline: Any, output_dir: Path
) -> tuple[dict[str, Any], list[Path]]:
    """Write ``*_radar_kpi_<sensor>.npz`` for every corner radar of a surround request (``radar.write_kpi_dump``).

    The sampler's per-sensor layout: the rows of the corner's own polar grid, ``sensor``, the sensor's true ``A`` as
    ``true_a`` and the ``A'`` the model read as ``model_a``, its scan frame ids / times, its own mount speed
    (``radar_ego_speed``) and sensor-frame velocity (``radar_ego_velocity``) for the corner scorer's static-world Doppler.
    """
    radar = getattr(sample, "radar", None)
    if radar is None or not getattr(radar, "write_kpi_dump", False) or not joint_output.surround:
        return {}, []
    device = _device(pipeline)
    # The clip key every radar of the clip shares, from the front archive's manifest (as the front dump keys it).
    from cosmos_framework.data.tokenizer.radar.preprocessing import (
        load_radar_bev_bytes,
        load_radar_bev_manifest,
    )
    from cosmos_framework.runtime.io.tokenizer.radar_paths import s3_backend_args

    control_path = str(radar.control_path)
    manifest = load_radar_bev_manifest(load_radar_bev_bytes(control_path, backend_args=s3_backend_args()))
    key = manifest.get("clip_key") or clip_key_of(control_path, sample.name)
    paths: dict[str, str] = {}
    files: list[Path] = []
    for corner in joint_output.surround:
        real = corner.real_radar[0].float()  # [6,T,H,W]
        latent = pipeline.encode_radar(
            real.unsqueeze(0).to(device), doppler_ambiguity=corner.model_ambiguity.to(device), role="radar"
        )
        clean = pipeline.decode_radar(latent).float().cpu()  # [1,6,T,H,W]
        clean_a_hat = decoded_radar_a_hat(pipeline, clean, corner.name)  # also frees the raw decode
        speed = torch.linalg.vector_norm(corner.ego_velocity.float(), dim=-1)  # [T]
        payload = radar_kpi_payload(
            control=corner.control_radar[0].float(),
            real=real,
            clean=clean[0],
            generated=corner.output_radar.reshape(-1, *corner.output_radar.shape[-3:]).float(),
            guidance=float(sample.guidance),
            true_a=corner.true_ambiguity.numpy(),
            ego_speed=speed.numpy(),
            frame_ids=corner.frame_ids.float().numpy(),
            condition_frames=[],
            key=key,
            url=str(radar.surround.raw_path),
            summary={"iteration": 0, "tag": sample.name, "guidance": [float(sample.guidance)], "source": "inference"},
        )
        if clean_a_hat is not None:
            payload["clean_a_hat"] = clean_a_hat.numpy()
        payload["sensor"] = np.array(corner.name)
        payload["model_a"] = corner.model_ambiguity.float().numpy()
        payload["radar_ego_velocity"] = corner.ego_velocity.float().numpy()
        payload["radar_scan_seconds"] = corner.scan_seconds.float().numpy()
        if corner.generated_a_hat is not None:
            payload["generated0_a_hat"] = corner.generated_a_hat.float().numpy()
        payload.update(radar_latent_payload(pipeline, clean_latent=latent, generated_latent=corner.radar_latent))
        path = _write(output_dir, sample, f"radar_kpi_{corner.name}", payload)
        paths[corner.name] = str(path)
        files.append(path)
    log.info(f"Saved {len(files)} surround radar KPI dumps under '{output_dir}'")
    return {"surround_radar_kpi_dumps": paths}, files


def _write(output_dir: Path, sample: OmniSampleArgs, suffix: str, payload: dict[str, np.ndarray]) -> Path:
    path = output_dir / KPI_ITERATION_DIR / f"{kpi_dump_stem(sample)}_{suffix}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    return path


@torch.no_grad()
def save_radar_kpi_dump(
    sample: OmniSampleArgs, joint_output: JointCamRadarGenerationOutput, *, pipeline: Any, output_dir: Path
) -> tuple[dict[str, str | None], list[Path]]:
    """Write ``*_radar_kpi.npz`` when ``radar.write_kpi_dump`` is set; the manifest entry and the written file."""
    radar = getattr(sample, "radar", None)
    if radar is None or not getattr(radar, "write_kpi_dump", False):
        return {}, []
    control_path = str(sample.radar.control_path)
    reference = load_reference_scans(control_path, joint_output.radar_frame_ids.tolist())
    real = torch.from_numpy(np.stack(reference.grids, axis=1)).float()  # [6,T,H,W]
    if joint_sensor_requests.front_radar_upside_down(radar):
        # The control and the generated scans are upright (as training reads an upside-down mount); so is the real row.
        from cosmos_framework.data.tokenizer.radar.mount import undo_upside_down_mount

        real = undo_upside_down_mount(real)
    control = joint_output.control_radar.reshape(-1, *joint_output.control_radar.shape[-3:]).float()  # [6,T,H,W]
    generated = joint_output.output_radar.reshape(-1, *joint_output.output_radar.shape[-3:]).float()  # [6,T,H,W]
    # The tokenizer ceiling: the measured scans through the checkpoint's own radar tokenizer, with their true A, as the
    # sampler encodes its radar target.
    device = _device(pipeline)
    ambiguity = torch.from_numpy(reference.doppler_ambiguity.astype(np.float32))  # [T]
    latent = pipeline.encode_radar(real.unsqueeze(0).to(device), doppler_ambiguity=ambiguity.to(device), role="radar")
    clean = pipeline.decode_radar(latent).float().cpu()  # [1,6,T,H,W]
    decoded_ambiguity = getattr(pipeline, "decoded_radar_ambiguity", None)
    clean_a_hat = decoded_ambiguity(clean) if callable(decoded_ambiguity) else None  # also frees the raw decode
    payload = radar_kpi_payload(
        control=control,
        real=real,
        clean=clean,
        generated=generated,
        guidance=float(sample.guidance),
        true_a=reference.doppler_ambiguity,
        ego_speed=reference.ego_speed_mps,
        frame_ids=joint_output.radar_frame_ids.numpy(),
        condition_frames=[],  # a joint inference radar always starts from no clean prefix
        key=reference.clip_key or clip_key_of(control_path, sample.name),
        url=control_path,
        summary={
            "iteration": 0,
            "tag": sample.name,
            "guidance": [float(sample.guidance)],
            "camera_given": bool(getattr(sample.multiview, "camera_given", False)),
            "source": "inference",
        },
    )
    if clean_a_hat is not None:
        payload["clean_a_hat"] = clean_a_hat.reshape(-1).float().cpu().numpy()
    if joint_output.generated_a_hat is not None:
        payload["generated0_a_hat"] = joint_output.generated_a_hat.reshape(-1).float().numpy()
    # The latents, as the sampler's radar_kpi_dump_latents writes them, so the scorer can re-decode both rows at its own
    # calibrated occupancy cutoff: the clean target's latent and the generated one (the DiT's normalised scale, float16
    # [C,T,H,W]) and the tokenizer's raw latent statistics.
    payload.update(radar_latent_payload(pipeline, clean_latent=latent, generated_latent=joint_output.radar_latent))
    path = _write(output_dir, sample, "radar_kpi", payload)
    log.info(f"Saved radar KPI dump to '{path}'")
    return {"radar_kpi_dump": str(path)}, [path]


@torch.no_grad()
def save_lidar_kpi_dump(
    sample: OmniSampleArgs, joint_output: JointCamLidarGenerationOutput, *, pipeline: Any, output_dir: Path
) -> tuple[dict[str, str | None], list[Path]]:
    """Write ``*_lidar_kpi.npz`` when ``lidar.write_kpi_dump`` is set; the manifest entry and the written file."""
    lidar = getattr(sample, "lidar", None)
    if lidar is None or not getattr(lidar, "write_kpi_dump", False):
        return {}, []
    if sample.lidar.reference_path is None or joint_output.output_lidar is None:
        raise ValueError("lidar.write_kpi_dump needs lidar.reference_path and the generated LiDAR")
    generated = joint_output.output_lidar.reshape(-1, *joint_output.output_lidar.shape[-3:]).float()  # [C,T,H,W]
    num_sweeps = int(generated.shape[1])
    projection = joint_sensor_requests.joint_lidar_range_projection(pipeline)
    reference_uri = _as_lidar_control_uri(sample.lidar.reference_path)
    real = joint_sensor_requests.load_lidar_condition(
        sample.lidar.reference_path,
        count=num_sweeps,
        range_projection=projection,
        control_frame_ids=joint_output.lidar_frame_ids,
    )  # [3,T,H,W]
    real = conform_lidar_control_width(real, range_projection=projection, control_path=reference_uri).float()
    # Sweep ids are clip-relative: check the measured archive is the control's clip (rangemap members are <clip key>.<id>.*).
    control_key, reference_key = (
        joint_sensor_requests.rangemap_clip_key(str(path)) for path in (lidar.control_path, lidar.reference_path)
    )
    if control_key is not None and reference_key is not None and control_key != reference_key:
        raise ValueError(f"lidar.reference_path holds clip {reference_key}, the control {control_key}")
    latent = pipeline.encode_lidar(real.unsqueeze(0).to(_device(pipeline)))
    clean = pipeline.decode_lidar(latent).float().cpu()  # [1,C,T,H,W]
    payload = lidar_kpi_payload(
        real=real,
        clean=clean,
        generated=generated,
        guidance=float(sample.guidance),
        # A measured LiDAR prefix (lidar.condition_path) is clean, as the sampler records it; none under camera_given.
        condition_frames=list(range(sample.lidar.num_conditional_sweeps)) if sample.lidar.condition_path else [],
        key=control_key or clip_key_of(str(sample.lidar.control_path), sample.name),
        url=str(sample.lidar.reference_path),
    )
    path = _write(output_dir, sample, "lidar_kpi", payload)
    log.info(f"Saved LiDAR KPI dump to '{path}'")
    return {"lidar_kpi_dump": str(path)}, [path]
