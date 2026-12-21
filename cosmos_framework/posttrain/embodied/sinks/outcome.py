# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Bounded outcome recording with the existing atomic episode publication protocol.

An outcome directory contains episode.json, optional camera videos and READY. It
shares episode identity and resume with collection, but is not a training package.
No images, actions or state history accumulate in Python memory.
"""

from __future__ import annotations

import json
import math
import os
import textwrap
from dataclasses import asdict
from typing import Any, Literal, Mapping

import numpy as np

from cosmos_framework.posttrain.embodied.registry import register_sink
from cosmos_framework.posttrain.embodied.sink import RECORD_ARRAYS, is_terminated, package_id_for, sha256_file
from cosmos_framework.posttrain.embodied.sinks.package import (
    PackageEpisodeWriter,
    PackageSink,
    _fsync_dir,
    _fsync_path,
    _jsonable,
    canonical_json_dumps,
)
from cosmos_framework.posttrain.embodied.unit import TERMINAL_DATA, EpisodeKey, Outcome
from cosmos_framework.posttrain.schema.trajectory import Transition

OUTCOME_VERSION = 1


def read_outcome(path: str, key: EpisodeKey, config_sha: str) -> dict[str, Any] | None:
    if not os.path.isfile(os.path.join(path, "READY")):
        return None
    with open(os.path.join(path, "episode.json"), encoding="utf-8") as file:
        record = json.load(file)
    if not isinstance(record, dict) or not isinstance(record.get("metrics"), dict):
        raise ValueError(f"{path}: malformed outcome record")
    if record.get("kind") != "evaluation_outcome" or record.get("outcome_version") != OUTCOME_VERSION:
        raise ValueError(f"{path}: not a supported evaluation outcome")
    if record.get("episode") != asdict(key) or record.get("config_sha") != config_sha:
        raise ValueError(f"{path}: episode identity or evaluation config mismatch")
    if record.get("package_id") != package_id_for(key):
        raise ValueError(f"{path}: package identity mismatch")
    if record.get("outcome") not in {outcome.value for outcome in TERMINAL_DATA}:
        raise ValueError(f"{path}: an execution error is not a scored episode")
    if type(record.get("success")) is not bool or record["success"] != (record["outcome"] == "success"):
        raise ValueError(f"{path}: success and outcome disagree")
    if type(record.get("length")) is not int or record["length"] < 1:
        raise ValueError(f"{path}: invalid episode length")
    flags = [record.get("ended_terminated"), record.get("ended_truncated")]
    # Native termination and a time limit can coincide. SimSession permits both;
    # the simulator's latched outcome, not these flags, determines success.
    if any(type(flag) is not bool for flag in flags) or not any(flags):
        raise ValueError(f"{path}: incomplete episode ending")
    if type(record.get("reward_sum")) not in (float, int) or not math.isfinite(record["reward_sum"]):
        raise ValueError(f"{path}: invalid reward total")
    return record


class OutcomeWriter(PackageEpisodeWriter):
    """Reuse publication, duplicate arbitration and encoder cleanup from package recording."""

    _sink: OutcomeSink

    def __init__(self, sink: OutcomeSink, key: EpisodeKey, meta: Mapping[str, Any], tmp_dir: str) -> None:
        super().__init__(sink, key, meta, tmp_dir)
        self._length = 0
        self._reward = 0.0
        self._terminated = False
        self._truncated = False
        self._has_captions = False

    @property
    def length(self) -> int:
        return self._length

    def append(self, frame: Transition) -> None:
        if self._closed or self._terminated or self._truncated:
            raise ValueError(f"{self.package_id}: append after episode end")
        if frame.step_idx != self._length:
            raise ValueError(f"{self.package_id}: noncontiguous control steps")
        reward = float((frame.reward or {}).get("env", 0.0))
        if not math.isfinite(reward):
            raise ValueError(f"{self.package_id}: nonfinite environment reward")
        policy_info = frame.policy_info or {}
        if record := policy_info.get("dense_caption_record"):
            with open(os.path.join(self.tmp_dir, "dense_captions.jsonl"), "a", encoding="utf-8") as stream:
                stream.write(canonical_json_dumps({**record, "step_idx": frame.step_idx, "episode": asdict(self.key)}))
            self._has_captions = True
        if self._sink.video != "none":
            view = frame.obs.representations
            if self._sink.video_cameras is not None:
                if not set(self._sink.video_cameras) <= set(view):
                    raise ValueError(f"{self.package_id}: a requested video camera is missing")
                view = {
                    key: value for key, value in view.items() if key in RECORD_ARRAYS or key in self._sink.video_cameras
                }
            if not self.encoders:
                self._start(view, frame.info)
            if tuple(key for key in view if key not in RECORD_ARRAYS) != self.cameras:
                raise ValueError(f"{self.package_id}: camera set changed during the episode")
            for camera, encoder in self.encoders.items():
                pixels = np.asarray(view[camera])
                caption = policy_info.get("dense_caption") if policy_info.get("dense_caption_overlay", True) else None
                encoder.add_frame(_overlay_caption(pixels, caption) if caption else pixels)
        self._length += 1
        self._reward += reward
        self._terminated, self._truncated = is_terminated(frame), bool(frame.truncated)

    def _commit(self, outcome: Outcome, metrics: Mapping[str, Any]) -> str:
        if outcome not in TERMINAL_DATA or not self.length or not (self._terminated or self._truncated):
            raise ValueError(f"{self.package_id}: refusing an unscored or incomplete episode")
        keep_video = self._sink.video == "all" or (self._sink.video == "failures" and outcome is Outcome.FAILURE)
        for encoder in self.encoders.values():
            encoder.finish() if keep_video else encoder.abort()
        cameras = self.cameras if keep_video else ()
        payload = [f"{camera}.mp4" for camera in cameras]
        if self._has_captions:
            payload.append("dense_captions.jsonl")
        record = {
            **self._sink.static_meta,
            **_jsonable(self.meta),
            "kind": "evaluation_outcome",
            "outcome_version": OUTCOME_VERSION,
            "config_sha": self._sink.config_sha,
            "episode": asdict(self.key),
            "package_id": self.package_id,
            "suite": self.key.suite,
            "task_name": self.key.task,
            "length": self.length,
            "reward_sum": self._reward,
            "outcome": outcome.value,
            "success": outcome is Outcome.SUCCESS,
            "ended_terminated": self._terminated,
            "ended_truncated": self._truncated,
            "cameras": list(cameras),
            "metrics": _jsonable(metrics),
            "payload_sha256": {name: sha256_file(os.path.join(self.tmp_dir, name)) for name in payload},
        }
        with open(os.path.join(self.tmp_dir, "episode.json"), "w", encoding="utf-8") as file:
            file.write(canonical_json_dumps(record))
            file.flush()
            os.fsync(file.fileno())
        for name in payload:
            _fsync_path(os.path.join(self.tmp_dir, name))
        _fsync_path(os.path.join(self.tmp_dir, "READY"), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
        _fsync_dir(self.tmp_dir)
        before = self._sink.published
        uri = self._publish()
        if self._sink.published > before:
            counts = self._sink.sr.setdefault(self.key.task, [0, 0])
            counts[0] += int(outcome is Outcome.SUCCESS)
            counts[1] += 1
        return uri

    def _duplicate(self) -> str | None:
        existing = read_outcome(self._sink.staged_path(self.key), self.key, self._sink.config_sha)
        if existing is not None:
            with open(os.path.join(self.tmp_dir, "episode.json"), encoding="utf-8") as file:
                candidate = json.load(file)
            # A native sampler may replay completed slots to recover its layout cursor.
            # Never mix a changed sampling sequence with immutable earlier outcomes.
            previous = existing["metrics"].get("resume_identity")
            replayed = candidate["metrics"].get("resume_identity")
            if previous is not None or replayed is not None:
                for identity in (previous, replayed):
                    if (
                        not isinstance(identity, dict)
                        or not {"policy_queries", "unit_policy_draws", "unit_query_digest"} <= identity.keys()
                    ):
                        raise ValueError(
                            f"{self.package_id}: missing policy RNG replay identity; use a new output directory"
                        )
                if any(
                    previous[name] != replayed[name]
                    for name in ("policy_queries", "unit_policy_draws", "unit_query_digest")
                ):
                    raise ValueError(f"{self.package_id}: policy RNG consumption changed during resume")
            if previous != replayed:
                raise ValueError(f"{self.package_id}: native sampling sequence changed during resume")
            self._discard()
            self._sink.duplicates_discarded += 1
            return f"file://{self._sink.staged_path(self.key)}"
        return None


def _overlay_caption(pixels: np.ndarray, caption: str) -> np.ndarray:
    """Draw a bounded preview on a copy; the JSONL preserves the complete prompt head."""
    from PIL import Image, ImageDraw, ImageFont

    image = Image.fromarray(pixels).convert("RGB")
    font = ImageFont.load_default(size=max(10, image.width // 64))
    line_height = int(font.getbbox("Ag")[3]) + 4
    columns = max(1, int((image.width - 12) / max(1, font.getlength("M"))))
    lines = textwrap.wrap(caption, width=columns)
    count = max(1, min(6, image.height // (3 * line_height)))
    if len(lines) > count:
        lines = lines[:count]
        lines[-1] = lines[-1][:-3] + "..."
    draw = ImageDraw.Draw(image)
    top = max(0, image.height - len(lines) * line_height - 8)
    draw.rectangle((0, top, image.width, image.height), fill="black")
    draw.multiline_text((6, top + 4), "\n".join(lines), font=font, fill="white", spacing=4)
    return np.asarray(image)


class OutcomeSink(PackageSink):
    wants_extrinsics = False
    writer_type = OutcomeWriter

    def __init__(
        self,
        root: str,
        *,
        config_sha: str,
        video: Literal["none", "all", "failures"] = "none",
        video_cameras: list[str] | None = None,
        **options: Any,
    ) -> None:
        if not config_sha or video not in ("none", "all", "failures"):
            raise ValueError("outcome recording needs config_sha and video=none/all/failures")
        super().__init__(root, **options)
        self.config_sha = config_sha
        self.video = video
        if video_cameras is not None and (not video_cameras or len(set(video_cameras)) != len(video_cameras)):
            raise ValueError("video_cameras must be nonempty and distinct when supplied")
        self.video_cameras = tuple(video_cameras) if video_cameras is not None else None
        self.sr: dict[str, list[int]] = {}

    def already_landed(self, key: EpisodeKey) -> str | None:
        path = self.staged_path(key)
        return f"file://{path}" if read_outcome(path, key, self.config_sha) is not None else None


register_sink("outcome", OutcomeSink)
