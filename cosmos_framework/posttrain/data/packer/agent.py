# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Single-turn serving adaptation from exact recipe token IDs or server-rendered chat."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

from cosmos_framework.posttrain.roles.rollout.base import group_ids_for_prompt
from cosmos_framework.posttrain.roles.rollout.serving.protocols import normalize_request
from cosmos_framework.posttrain.roles.rollout.serving.sampling import SamplingContract
from cosmos_framework.posttrain.roles.rollout.serving.sessions import RETRY_MARKERS
from cosmos_framework.posttrain.roles.rollout.serving.types import JsonObject, JsonValue
from cosmos_framework.posttrain.roles.rollout.serving.versions import (
    check_single_weight_version,
    check_weight_version_window,
    trainable_window_start,
)
from cosmos_framework.posttrain.schema import (
    FINISH_REASON_KEY,
    ROLLOUT_TOPK_IDS_KEY,
    ROLLOUT_TOPK_LOGPROBS_KEY,
    ObsBundle,
    Status,
    Trajectory,
    Transition,
)
from cosmos_framework.posttrain.schema.routing import ROLLOUT_ROUTED_EXPERTS_KEY
from cosmos_framework.posttrain.schema.trajectory import completion_policy_info


def agent_request(obs: ObsBundle, model: str, sampling: JsonObject) -> JsonObject:
    if not obs.id:
        raise ValueError("AgentRolloutRole.generate requires a nonempty ObsBundle.id")
    if set(obs.representations) & {"image", "images", "video", "videos"}:
        raise ValueError(f"{obs.id}: direct generate requires image URLs/data URLs in message content blocks")
    value = obs.representations.get("messages", obs.representations.get("prompt"))
    if isinstance(value, str):
        messages = [{"role": "user", "content": value}]
    elif isinstance(value, list):
        messages = copy.deepcopy(value)
    else:
        raise ValueError(f"{obs.id}: expected prompt text or messages in ObsBundle.representations")
    if not messages:
        raise ValueError(f"{obs.id}: messages must be nonempty")
    if "max_tokens" in sampling and (type(sampling["max_tokens"]) is not int or sampling["max_tokens"] < 1):
        raise ValueError(f"{obs.id}: max_tokens must be a positive integer")
    for message in messages:
        if isinstance(message, dict) and isinstance(message.get("content"), list):
            if any(
                isinstance(part, dict) and part.get("type") in {"video", "video_url", "input_video"}
                for part in message["content"]
            ):
                raise ValueError(f"{obs.id}: direct generate supports text/images; use the HTTP API for video")
    request = {"model": model, "messages": messages, **sampling, "stream": False, "n": 1}
    normalize_request("chat", request)
    json.dumps(request, allow_nan=False)
    return request


def served_single_turn_trajectory(
    obs: ObsBundle,
    payload: bytes | JsonObject,
    *,
    submitted_prompt_ids: JsonValue,
    sample_index: int,
    session_id: str,
    weight_version: int | None,
    sampling: SamplingContract | None,
    max_model_len: int | None,
    expected_logprobs_mode: str,
    prepared_prompt_id: str | None = None,
    frozen_video_uuids: tuple[str, ...] = (),
    sampler_top_k: int = 0,
    min_weight_version: int | None = None,
) -> Trajectory:
    """Bind a completed single-turn response to its original draw before scoring or training. A training row trains as
    sampled by ``weight_version``; with ``min_weight_version``, a ``retract`` sample admits the same window as
    ``read_episode`` (``versions.trainable_window_start``) and its row carries ``weight_version``, the trainer's."""
    import torch

    result = payload if isinstance(payload, dict) else json.loads(payload)
    group_id, (trajectory_id,) = group_ids_for_prompt(obs, 1, start=sample_index)
    if (result["task_id"], result["sample_index"], result["session_id"]) != (obs.id, sample_index, session_id):
        raise ValueError(f"{trajectory_id}: service returned a different single-turn sample")
    if result.get("prepared_prompt_id") != prepared_prompt_id:
        raise ValueError(f"{trajectory_id}: service returned a different prepared prompt")
    prompt_ids = result["prompt_token_ids"]
    ids, probs, text = result["output_token_ids"], result["output_logprobs"], result["completion_text"]
    if (
        not isinstance(prompt_ids, list)
        or prompt_ids != submitted_prompt_ids
        or len(ids) != len(probs)
        or not isinstance(text, str)
    ):
        raise ValueError(f"{trajectory_id}: service prompt, sampled tokens or text do not match the draw")
    if any(type(token) is not int or token < 0 for token in ids) or any(
        type(prob) not in (int, float) or not math.isfinite(prob) or prob > 1e-6 for prob in probs
    ):
        raise ValueError(f"{trajectory_id}: invalid sampled token or logprob")
    if max_model_len is not None and len(prompt_ids) + len(ids) > max_model_len:
        raise ValueError(f"{trajectory_id}: sampled sequence exceeds the training token budget")
    identity = result["resource_identity"]
    if sampling is not None and (
        identity.get("logprobs_mode") != expected_logprobs_mode or sampling.violations(result["effective_sampling"])
    ):
        raise ValueError(f"{trajectory_id}: incompatible service sampling contract")
    version = result["weight_version"]
    spans = result["weight_version_spans"]
    if weight_version is not None:
        # The admitted version alone does not say which weights sampled each token; every token must be trainable.
        try:
            window_start = trainable_window_start(
                version, result.get("weight_update_mode"), weight_version, min_weight_version
            )
            if window_start is None:
                check_single_weight_version(spans, len(ids), weight_version)
            else:
                check_weight_version_window(spans, len(ids), window_start, weight_version)
        except ValueError as error:
            raise ValueError(f"{trajectory_id}: {error}") from error
        version = weight_version
    prompt = torch.tensor(prompt_ids, dtype=torch.long)  # [P]
    transition = Transition(
        obs=obs,
        action=torch.tensor(ids, dtype=torch.long),  # [T]
        done=True,
        truncated=result["finish_reason"] == "length",
        policy_info=completion_policy_info(prompt, ids, text)
        | {
            "rollout_logprobs": probs,
            FINISH_REASON_KEY: result["finish_reason"],
            "serving_identity": identity,
            "weight_version": version,
            "weight_version_spans": spans,
            "media": [],
        },
    )
    if sampler_top_k:
        from cosmos_framework.posttrain.roles.rollout.serving.sampler_head import served_sampler_head

        head_ids, head_lps = served_sampler_head(result.get("sampler_head"), sampler_top_k, ids, probs)  # [T,k], [T,k]
        transition.policy_info[ROLLOUT_TOPK_IDS_KEY] = head_ids
        transition.policy_info[ROLLOUT_TOPK_LOGPROBS_KEY] = head_lps
    if result.get("routed_experts") is not None:
        from cosmos_framework.posttrain.roles.rollout.routed_experts import decode_routed_experts

        transition.policy_info[ROLLOUT_ROUTED_EXPERTS_KEY] = decode_routed_experts(
            result["routed_experts"], prompt_token_count=len(prompt_ids), completion_token_count=len(ids)
        )  # [P+N-1,L,K]
    if frozen_video_uuids:
        # The policy packer verifies these against the frames it actually trains on.
        transition.policy_info["frozen_video_uuids"] = frozen_video_uuids
    return Trajectory(
        id=trajectory_id,
        group_id=group_id,
        session=session_id,
        transitions=[transition],
        status=Status.COMPLETED,
    )


def single_turn_trajectory(
    obs: ObsBundle,
    directory: Path,
    *,
    sample_index: int = 0,
    weight_version: int | None = None,
    sampling: SamplingContract | None = None,
    max_model_len: int | None = None,
) -> Trajectory:
    """Read one sealed session's exact evidence; never re-encode model text."""
    import torch

    trace = json.loads((directory / "trace.json").read_text())
    group_id, (trajectory_id,) = group_ids_for_prompt(obs, 1, start=sample_index)
    metadata = trace["metadata"]
    if metadata["task_id"] != obs.id or metadata.get("sample_index", sample_index) != sample_index:
        raise ValueError(f"{trajectory_id}: trace belongs to a different sample")
    recorded = None
    if sampling is not None:
        from cosmos_framework.posttrain.data.packer.agent_episode import read_episode

        if weight_version is None or max_model_len is None:
            raise ValueError("training a recorded trajectory requires a committed version and sequence budget")
        episode = read_episode(
            directory,
            weight_version=weight_version,
            sampling=sampling,
            max_tokens=max_model_len,
        )
        if len(episode.segments) != 1:
            raise ValueError(f"{trajectory_id}: expected one trainable segment")
        recorded = episode.segments[0]
    elif weight_version is not None and metadata["weight_version"] != weight_version:
        raise ValueError(f"{trajectory_id}: validation requires committed version {weight_version}")
    generations = [record for record in trace["requests"] if record["status"] not in RETRY_MARKERS]
    if not trace["complete"] or trace["state"] != "SEALED" or len(generations) != 1 or len(trace["segments"]) != 1:
        raise ValueError(f"{obs.id}: direct sampling requires one complete sealed request/segment")
    request = generations[0]
    segment = json.loads((directory / "segments/000000.json").read_bytes())
    if request["status"] != "completed" or segment["requests"] != [request["request_id"]]:
        raise ValueError(f"{obs.id}: segment ownership differs from the completed request")
    ids, probabilities = request["output_token_ids"], request["output_logprobs"]
    prompt_count = request["prompt_tokens"]
    if (
        len(ids) != len(probabilities)
        or segment["token_ids"][prompt_count:] != ids
        or segment["token_logprobs"][prompt_count:] != probabilities
        or segment["loss_mask"] != [0] * prompt_count + [1] * len(ids)
        or len(segment["token_ids"]) != prompt_count + len(ids)
    ):
        raise ValueError(f"{obs.id}: generated tokens, logprobs and segment mask are not aligned")
    if any(type(value) not in (int, float) or math.isnan(value) or value > 1e-6 for value in probabilities):
        raise ValueError(f"{obs.id}: invalid sampled-token logprob")
    for media in request["media"]:
        for artifact in media["artifacts"].values():
            if isinstance(artifact, dict) and "path" in artifact and "sha256" in artifact:
                path = directory / artifact["path"]
                if not path.resolve().is_relative_to(directory.resolve()):
                    raise ValueError("media path escapes the handed-over trajectory")
                with path.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != artifact["sha256"]:
                        raise ValueError(f"media evidence changed: {path}")
    chunks = directory / "requests" / request["request_id"] / "chunks.jsonl"
    text = "".join(
        choice.get("text", "")
        for line in chunks.read_bytes().splitlines()
        for choice in json.loads(line).get("choices", [])
    )
    prompt_ids = torch.tensor(segment["token_ids"][:prompt_count], dtype=torch.long)  # [P]
    transition = Transition(
        obs=obs,
        action=torch.tensor(ids, dtype=torch.long),  # [T]
        done=True,
        recorded=recorded,
        truncated=request["finish_reason"] == "length",
        policy_info=completion_policy_info(prompt_ids, ids, text)
        | {
            "rollout_logprobs": probabilities,
            FINISH_REASON_KEY: request["finish_reason"],
            "serving_identity": metadata["resource_identity"],
            "weight_version": metadata["weight_version"],
            "weight_version_spans": request.get("weight_version_spans"),
            "trajectory_directory": str(directory),
            "media": request["media"],
        },
    )
    return Trajectory(
        id=trajectory_id,
        group_id=group_id,
        session=trace["session_id"],
        transitions=[transition],
        status=Status.COMPLETED,
    )
