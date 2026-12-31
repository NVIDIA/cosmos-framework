# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Admission for recorded rows that the native policy will pass to MRoPE."""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cosmos_framework.posttrain.data.agent.rows import EpisodeData
from cosmos_framework.posttrain.data.packer.agent_episode import IneligibleEpisode, image_item, tensor_parts
from cosmos_framework.posttrain.roles.rollout.serving.rl_export import RL_TRACE_PROTOCOL, SPANLESS_RL_TRACE_PROTOCOL
from cosmos_framework.posttrain.roles.rollout.serving.sessions import RETRY_MARKERS, TraceSummary, trace_summary
from cosmos_framework.posttrain.roles.rollout.serving.trace_refs import processed_items, trajectory_reader
from cosmos_framework.posttrain.roles.rollout.serving.vision import INVALID_VISION_TOKENS, VisionIssue, VisionValidator

if TYPE_CHECKING:
    from transformers import PretrainedConfig


class InvalidVisionTokens(IneligibleEpisode):
    def __init__(self, trace: Mapping[str, Any] | TraceSummary, issue: VisionIssue | None) -> None:
        super().__init__(INVALID_VISION_TOKENS)
        self.issue = issue
        self.summary = trace if isinstance(trace, TraceSummary) else trace_summary(trace)


def _image_grid(encoded: bytes, index: int) -> tuple[int, int, int]:
    """Read the processed grid without materializing pixels. Corrupt storage must still fail the run."""
    item = image_item(encoded, index)
    dtype, shape, raw = tensor_parts(item["image_grid_thw"]["data"], "image_grid_thw")
    if shape != [3] or dtype not in ("int32", "int64"):
        raise ValueError(f"image {index}: invalid grid {dtype} {shape}")
    grid = struct.unpack("=3q" if dtype == "int64" else "=3i", raw)
    _, patches, _ = tensor_parts(item["pixel_values"]["data"], "pixel_values")
    if len(patches) != 2 or patches[0] != math.prod(grid):
        raise ValueError(f"image {index}: {patches} patches disagree with grid {grid}")
    return grid


class RecordedVision:
    """Validate a recording using only the token contract, including on a sealing proxy."""

    def __init__(self, tokens: VisionValidator) -> None:
        self.tokens: VisionValidator = tokens

    def validate_requests(self, directory: Path | EpisodeData, trace: Mapping[str, Any]) -> None:
        """A sampled refusal has no segment. Even an unrouted one can invalidate the episode."""
        # Old traces predate this identity field. A changed model contract is not a sample failure.
        spec = trace["metadata"].get("resource_identity", {}).get("vision_tokens")
        if spec is not None and spec != self.tokens.identity:
            raise ValueError("recorded vision_tokens differ from the policy configuration")
        if trace.get("abort_reason") == INVALID_VISION_TOKENS:
            detail = trace.get("vision_issue")
            raise InvalidVisionTokens(trace, VisionIssue(**detail) if detail is not None else None)
        version = trace["metadata"]["weight_version"]
        minimal = trace["protocol"] in (RL_TRACE_PROTOCOL, SPANLESS_RL_TRACE_PROTOCOL)
        for record in trace["requests"]:
            if record["status"] in RETRY_MARKERS:
                continue
            request_id = record["request_id"]
            output = record["output_token_ids"]
            if issue := self.tokens.validate_generated_tokens(output):
                start = record["output_offset"] if record["status"] == "completed" else record["prompt_tokens"]
                index = trace["segments"].index(record["segment_id"]) if record["status"] == "completed" else None
                raise InvalidVisionTokens(
                    trace,
                    issue.locate(
                        request_id,
                        version,
                        offset=start,
                        segment=index,
                        output_start=start,
                        spans=record.get("weight_version_spans") or (),
                    ),
                )
            if record["status"] == "failed" and (output or not minimal):
                # A failure before any engine echo may have no input in the minimal export.
                if isinstance(directory, EpisodeData):
                    prepared = directory.failed_inputs.get(request_id)
                else:
                    path = directory / "requests" / request_id / "input.json"
                    prepared = json.loads(path.read_bytes()) if path.is_file() else None
                if prepared is None:
                    raise IneligibleEpisode(f"failed request {request_id}: its input was not handed over")
                if issue := self._prompt(directory, prepared, record):
                    raise InvalidVisionTokens(trace, issue.locate(request_id, version))

    def _prompt(
        self, directory: Path | EpisodeData, prepared: Mapping[str, Any], record: Mapping[str, Any]
    ) -> VisionIssue | None:
        features = prepared.get("features") or {}
        positions = features.get("mm_placeholders") or {}
        if positions != (record.get("media_positions") or {}):
            raise ValueError(f"request {record['request_id']}: saved media positions differ from the trace")
        grids = {}
        refs = features.get("kwargs_refs") or {}
        if isinstance(directory, EpisodeData):
            # Admission uses the recorded grid. The trainer checks it against the fetched tensor.
            if refs.get("image"):
                grids["image"] = [ref["grid_thw"] for ref in refs["image"]]
        elif features:
            items = processed_items(features, trajectory_reader(directory))
            if set(items) - {"image"}:
                raise ValueError(f"only image media are supported, got {sorted(items)}")
            if images := items.get("image"):
                grids["image"] = [_image_grid(data, i) for i, data in enumerate(images)]
        return self.tokens.validate_prompt_tokens(prepared["token_ids"], placeholders=positions, grids=grids)

    def validate_segment(
        self,
        directory: Path | EpisodeData,
        trace: Mapping[str, Any],
        records: Mapping[str, Mapping[str, Any]],
        index: int,
        segment: Mapping[str, Any],
    ) -> None:
        """The last input covers all earlier context, including copied history and excluded actions."""
        ids = segment["token_ids"]
        requests = segment["requests"]
        last = records[requests[-1]]
        # The trace summary alone cannot prove the absence of a grid. Check the actual
        # handover once, also for gridless prompts (the generic builder treats those as text).
        if isinstance(directory, EpisodeData):
            # The publisher checked the prefix before encoding the segment.
            stored = directory.segments[index]
            if stored.prompt_length != last["output_offset"]:
                raise ValueError(f"segment {index}: prompt length differs from the last output offset")
            prepared = {"token_ids": ids[: stored.prompt_length], "features": stored.features}
        else:
            prepared = json.loads((directory / "requests" / requests[-1] / "input.json").read_bytes())
            prompt = prepared["token_ids"]
            if len(prompt) != last["output_offset"] or ids[: len(prompt)] != prompt:
                raise ValueError(f"segment {index}: the last request's prompt is not the segment prefix")
        issue = self._prompt(directory, prepared, last)
        if issue is not None:
            owner = next((key for key in requests if records[key]["output_offset"] > issue.position), requests[-1])
            raise InvalidVisionTokens(trace, issue.locate(owner, trace["metadata"]["weight_version"], segment=index))


@dataclass(frozen=True)
class VisionAdmission(RecordedVision):
    config: PretrainedConfig
    tokens: VisionValidator

