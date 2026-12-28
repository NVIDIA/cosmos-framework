# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Stored agent trajectories in the proxy's trace layout, built from token plans (test fixture).

A plan lists segments; each segment lists its requests as ``(context, output)`` token lists: the
context tokens the request appends before generating and the tokens it samples. ``failed`` lists
generations the proxy refused after sampling, as ``(prompt, output)``: they own no segment. Images are
attached to a segment's last request as vLLM's msgpack item encoding with their placeholder spans: from
``protocol`` v7 on (the default is ``TRACE_PROTOCOL``) as ``media/<sha>.mm`` objects named by ``kwargs_refs``, in v6
inline as base64 ``kwargs_data`` (``serving/trace_refs.py``). The session is a ``training`` one whose engines record
processed logprobs unless ``purpose`` or ``logprobs_mode`` say otherwise.

Requests run one after another in lineage order (``started_at``/``completed_at`` ten seconds apart unless
``times`` overrides them) and answer with response id ``resp-<request id>``. The root agent's events name every
completed request as an ``assistant/message`` except the ``subagent`` ones, which a Harbor trial trajectory under
``trial`` names instead; ``events`` replaces the root agent's events. ``branches`` maps a request that opens a
segment to the earlier request it continues (``split_reason`` ``branch``); its plan's context carries the history
it copied.

``routing=(layers, top_k)`` records the session as routing replay does (trace v8): each completed request stores the
routed experts of the positions it computed, ``routing/<request id>.npy`` (`routed_experts`), from where its
segment's routing ended, referenced from its record and its segment.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import msgpack
import numpy as np
import torch

from cosmos_framework.posttrain.data.packer.agent_episode import SPANLESS_TRACE_PROTOCOL
from cosmos_framework.posttrain.roles.rollout.serving.sampling import TRAINING_LOGPROBS_MODE
from cosmos_framework.posttrain.roles.rollout.serving.sessions import TRACE_PROTOCOL

TRAIN_SAMPLING = {"temperature": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0}


@dataclass
class Image:
    """One processed image: its placeholder span in the segment and its patches [grid product, width]."""

    offset: int
    length: int
    grid: tuple[int, int, int]
    pixels: torch.Tensor


@dataclass
class SegmentPlan:
    requests: list[tuple[list[int], list[int]]]
    images: list[Image] = field(default_factory=list)


def _tensor(value: torch.Tensor) -> list:
    dtype = str(value.dtype).removeprefix("torch.")
    raw = (
        value.contiguous().view(torch.uint8).numpy().tobytes()
        if value.dtype == torch.bfloat16
        else value.numpy().tobytes()
    )
    return [dtype, list(value.shape), msgpack.ExtType(3, raw)]


def encode_item(image: Image) -> bytes:
    item = {
        "image_grid_thw": {"data": _tensor(torch.tensor(image.grid, dtype=torch.int64)), "field": ["batched", {}]},
        "pixel_values": {"data": _tensor(image.pixels), "field": ["flat", {"dim": 0}]},
    }
    return msgpack.packb(item, use_bin_type=True)


def encode_image(image: Image) -> str:
    return base64.b64encode(encode_item(image)).decode()


def routed_experts(start: int, rows: int, layers: int, top_k: int) -> np.ndarray:
    """Deterministic distinct expert ids of positions ``[start, start + rows)``, ``[rows, layers, top_k]`` uint8."""
    position = np.arange(start, start + rows)[:, None, None]
    return ((position + np.arange(layers)[None, :, None] + 3 * np.arange(top_k)[None, None, :]) % 251).astype(np.uint8)


def _routing_piece(directory: Path, request_id: str, array: np.ndarray, start: int) -> dict:
    sink = io.BytesIO()
    np.save(sink, array, allow_pickle=False)
    (directory / "routing").mkdir(exist_ok=True)
    (directory / "routing" / f"{request_id}.npy").write_bytes(sink.getvalue())
    return {"start": start, "rows": len(array), "sha256": hashlib.sha256(sink.getvalue()).hexdigest()}


def _stored(directory: Path, image: Image) -> dict:
    data = encode_item(image)
    digest = hashlib.sha256(data).hexdigest()
    (directory / "media").mkdir(exist_ok=True)
    (directory / "media" / f"{digest}.mm").write_bytes(data)
    return {"path": f"media/{digest}.mm", "sha256": digest, "size": len(data)}


def logprob(token: int) -> float:
    """A deterministic sampled-token logprob for a token id."""
    return -0.01 * (token % 97) - 0.001


def event(kind: str, seconds: float, response_id: str | None = None) -> dict:
    """One root agent event as the proxy stores it: an ATIF step with its type and response id."""
    extra = {"event_type": kind, **({"response_id": response_id} if response_id is not None else {})}
    return {"timestamp": datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat(), "extra": extra}


def write_episode(
    directory: Path,
    segments: Sequence[SegmentPlan],
    *,
    weight_version: int = 3,
    sampling: dict | None = None,
    session_id: str = "s",
    failed: Sequence[tuple[list[int], list[int]]] = (),
    subagent: Collection[str] = (),
    events: Sequence[dict] | None = None,
    times: Mapping[str, tuple[float, float]] | None = None,
    trial: Path | None = None,
    branches: Mapping[str, str] | None = None,
    protocol: str = TRACE_PROTOCOL,
    purpose: str = "training",
    logprobs_mode: str = TRAINING_LOGPROBS_MODE,
    routing: tuple[int, int] | None = None,
    agent: str | None = "dsh",
    origins: Mapping[str, Mapping[str, object] | None] | None = None,
    weight_update_mode: str | None = None,
) -> Path:
    """Write ``trace.json``, ``segments/`` and each request's ``input.json`` for one sealed session; ``agent`` names the
    session's agent in its metadata."""
    (directory / "segments").mkdir(parents=True)
    records = []

    def spans(output: Sequence[int]) -> dict:
        # Every token sampled under the admitted version; the spanless protocol records none.
        if protocol == SPANLESS_TRACE_PROTOCOL:
            return {}
        span = {"start": 0, "end": len(output), "weight_version": weight_version}
        return {"weight_version_spans": [span] if output else []}

    previous = None
    for index, plan in enumerate(segments):
        segment_id = f"seg{index}"
        ids: list[int] = []
        mask: list[int] = []
        probs: list[float | None] = []
        request_ids = []
        pieces = []
        for number, (context, output) in enumerate(plan.requests):
            request_id = f"r{index}{number}"
            prompt = ids + context
            features = None
            if number == len(plan.requests) - 1 and plan.images:
                features = {
                    "mm_hashes": {"image": [f"h{i}" for i in range(len(plan.images))]},
                    "mm_placeholders": {
                        "image": [{"offset": im.offset, "length": im.length, "is_embed": None} for im in plan.images]
                    },
                }
                if protocol == "posttrain.agent-trace.v6":
                    features["kwargs_data"] = {"image": [encode_image(im) for im in plan.images]}
                else:
                    features["kwargs_refs"] = {"image": [_stored(directory, im) for im in plan.images]}
            input_dir = directory / "requests" / request_id
            input_dir.mkdir(parents=True)
            (input_dir / "input.json").write_text(
                json.dumps({"chat": {"messages": []}, "token_ids": prompt, "features": features, "media": []})
            )
            branched = (branches or {}).get(request_id)
            records.append(
                {
                    "request_id": request_id,
                    "segment_id": segment_id,
                    "parent_request_id": branched or previous,
                    "split_reason": "branch"
                    if branched
                    else "initial"
                    if previous is None
                    else ("append" if number else "template_rewrite"),
                    "status": "completed",
                    "output_token_ids": list(output),
                    "output_logprobs": [logprob(token) for token in output],
                    **spans(output),
                    "output_offset": len(prompt),
                    "effective_sampling": dict(TRAIN_SAMPLING if sampling is None else sampling),
                    "media_positions": (features or {}).get("mm_placeholders", {}),
                    "finish_reason": "stop",
                    "segment_recorded": True,
                }
            )
            if routing is not None:
                start = max(len(ids) - 1, 0)
                array = routed_experts(start, len(prompt) + len(output) - 1 - start, *routing)
                piece = _routing_piece(directory, request_id, array, start)
                records[-1]["routing"] = {**piece, "layers": routing[0], "top_k": routing[1], "dtype": "uint8"}
                pieces.append({"request_id": request_id, **piece})
            ids = prompt + list(output)
            mask += [0] * len(context) + [1] * len(output)
            probs += [None] * len(context) + [logprob(token) for token in output]
            request_ids.append(request_id)
            previous = request_id
        (directory / "segments" / f"{index:06d}.json").write_text(
            json.dumps(
                {
                    "segment_id": segment_id,
                    "parent_request_id": None,
                    "split_reason": "initial",
                    "token_ids": ids,
                    "loss_mask": mask,
                    "token_logprobs": probs,
                    "requests": request_ids,
                    "status": "completed",
                    **({"routing": pieces} if routing is not None else {}),
                }
            )
        )
    for number, (prompt, output) in enumerate(failed):
        request_id = f"f{number}"
        (directory / "requests" / request_id).mkdir(parents=True)
        (directory / "requests" / request_id / "input.json").write_text(
            json.dumps({"chat": {"messages": []}, "token_ids": list(prompt), "features": None, "media": []})
        )
        records.append(
            {
                "request_id": request_id,
                "segment_id": f"failed{number}",
                "parent_request_id": previous,
                "split_reason": "append",
                "status": "failed",
                "error": "ValueError: model emitted undeclared tool 'tool_code'",
                "prompt_tokens": len(prompt),
                "output_token_ids": list(output),
                "output_logprobs": [logprob(token) for token in output],
                **spans(output),
                "effective_sampling": dict(TRAIN_SAMPLING if sampling is None else sampling),
                "media_positions": {},
                "finish_reason": "stop",
                "segment_recorded": False,
            }
        )
    for number, record in enumerate(records):
        started, completed = (times or {}).get(record["request_id"], (100.0 + 10 * number, 105.0 + 10 * number))
        record.update(started_at=started, completed_at=completed, response_id=f"resp-{record['request_id']}")
        if origins is not None and origins.get(record["request_id"]) is not None:
            record["origin"] = dict(origins[record["request_id"]])  # type: ignore[arg-type]
    if events is None:
        events = (
            [
                event("assistant/message", record["completed_at"], record["response_id"])
                for record in records
                if record["status"] == "completed" and record["request_id"] not in subagent
            ]
            if agent == "dsh"
            else []
        )
    metadata: dict = {
        "weight_version": weight_version,
        "purpose": purpose,
        "resource_identity": {"logprobs_mode": logprobs_mode},
        **({"agent": agent} if agent is not None else {}),
        **({"weight_update_mode": weight_update_mode} if weight_update_mode is not None else {}),
    }
    if trial is not None:
        metadata["attempt_id"] = str(trial)
        steps = [{"extra": {"response_id": f"resp-{request_id}"}} for request_id in subagent]
        (trial / "agent").mkdir(parents=True, exist_ok=True)
        (trial / "agent" / "trajectory.json").write_text(json.dumps({"subagent_trajectories": [{"steps": steps}]}))
    trace = {
        "protocol": protocol,
        **({"routed_experts": routing is not None} if protocol == TRACE_PROTOCOL else {}),
        "session_id": session_id,
        "state": "SEALED",
        "metadata": metadata,
        "complete": True,
        "requests": records,
        "segments": [f"seg{index}" for index in range(len(segments))],
        "events": list(events),
    }
    (directory / "trace.json").write_text(json.dumps(trace))
    return directory


def record_policy_logprobs(
    directory: Path, full_logits: Callable[[torch.Tensor], torch.Tensor], temperature: float
) -> None:
    """Re-record a written episode's sampled-token logprobs as a processed-logprob engine serving a policy at
    ``temperature`` would: ``log_softmax(full_logits(ids) / temperature)`` ([L] -> [L,V]) at each sampled position."""
    trace = json.loads((directory / "trace.json").read_text())
    records = {record["request_id"]: record for record in trace["requests"]}
    for path in sorted((directory / "segments").glob("*.json")):
        segment = json.loads(path.read_text())
        ids = torch.tensor(segment["token_ids"])  # [L]
        with torch.no_grad():
            logp = torch.log_softmax(full_logits(ids).float() / temperature, dim=-1)  # [L,V]
        segment["token_logprobs"] = [
            float(logp[position - 1, token]) if keep else None
            for position, (token, keep) in enumerate(zip(segment["token_ids"], segment["loss_mask"], strict=True))
        ]
        for request_id in segment["requests"]:
            record = records[request_id]
            offset = record["output_offset"]
            record["output_logprobs"] = segment["token_logprobs"][offset : offset + len(record["output_token_ids"])]
        path.write_text(json.dumps(segment))
    (directory / "trace.json").write_text(json.dumps(trace))
