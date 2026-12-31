# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Multi-turn agent episodes as policy-gradient rows: recorded segments and their root-action selection.

An episode is one sealed ``training`` proxy session (``trace.json`` of ``SPAN_TRACE_PROTOCOLS``, the current
``TRACE_PROTOCOL`` first, or ``SPANLESS_TRACE_PROTOCOL``) handed over with its ``segments`` and ``requests`` parts. ``read_episode`` admits it for
training only when its engines recorded processed logprobs, every generated token was sampled under the expected
committed weights (its ``weight_version_spans``) and every generation ran under the run's sampling
contract (``serving/sampling.py``), and every segment satisfies the trace's token invariants; anything else
raises ``IneligibleEpisode`` with the reason, never a repaired episode. A generation the proxy refused after
sampling (an undeclared tool, malformed tool arguments) owns no segment, so it becomes its own row, its prompt plus
its sampled tokens. The session's ``complete`` flag (every tool call answered) is not required: an
agent that ends with an unanswered call or past its context window still recorded what it sampled.
``episode_trajectory`` puts the episode's terminal reward on its last row, so the group-relative
estimator broadcasts one advantage over all of them; ``segment_rows`` then splits the scored episodes
into single-transition rows, each carrying its prompt's trained-token count M_p (``PROMPT_TRAINED_TOKENS``), its own
episode's trained-token count M_e (``EPISODE_TRAINED_TOKENS``) and, for an update of B episodes with E kept episodes,
the row weight ``(n_r / M_e) * (B / E)`` (``UPDATE_ROW_WEIGHT``, equal to ``B / R`` when each episode keeps one row).

Online RL and offline RFT/SFT share per-request attribution (``_main_by_request``). Main-agent turns and main-flow
compaction/summarization train; task-delegation branches do not. Token recordings (``episode_actions``) keep delegated
tokens as context (``ActionSpan.main == False``, masked via ``RecordedSegment.excluded_spans``). Message-level SFT
(``root_sft_segments``) can only drop whole segments and refuses episodes with mixed segments. Neither subagents nor
automatic compaction are disabled; delegated calls are excluded first, and the serial root-chain order is checked
over the remaining ``main`` generations, never re-sorted:

- ``dsh`` (``EVENT_ATTRIBUTED_AGENTS``): reconciled against its native session events (``trace["events"]``). A
  generation is ``main`` when its response id is a single root ``assistant/message``, ran inside a summarized root
  compaction window, or is the closing call a root ``assistant/attempt`` failed before ``turn/end``; one named by the
  Harbor trial's ``subagent_trajectories`` is ``main=False``; missing events or an unnamed generation raises
  ``IneligibleEpisode``.
- Claude Code (2.1.280, ``origin["kind"] == "claude-code"`` from ``/v1/messages`` headers): ``X-Claude-Code-Session-Id``
  identifies the root session (nonempty and uniform across the episode) and ``x-claude-code-agent-id`` identifies a
  foreground or background delegated subagent (``main=False``); main turns and automatic compaction carry no subagent
  id and train (``main=True``).
- Codex (``origin["kind"] == "codex"`` from ``/v1/responses`` ``client_metadata``): ordinary top-level turns
  identify the root thread. Those turns and every root-owned compaction train (``main=True``). In-thread compaction
  belongs to the thread itself; a ``compact``/``compaction`` helper in ``subagent`` or ``source`` belongs to its
  parent thread when given. Delegated threads (``parent_thread_id`` on a non-helper, or ``subagent`` such as
  ``"thread_spawn"``/``"collab_spawn"``/``"review"``/``"memory_consolidation"``), their summaries and auxiliary
  requests (``request_kind`` ``"memory"``/``"prewarm"``) stay context (``main=False``).
- Partial or conflicting ``origin`` records within an episode (some requests attributed and others missing ``origin``,
  mixed/mismatched origin kinds, or missing/conflicting root session or thread ids) raise ``IneligibleEpisode``.
- Direct training has one completed root generation and no native event stream.
- Agent sessions carrying no request-level ``origin`` on any generation -- the built-in ``pi``, ``stirrup`` and
  ``terminus-2`` paths (whose main loops and built-in compaction/summarization, including Terminus-2's three-step
  ``summary``/``questions``/``answers`` handoff, run without task delegation), unknown Harbor agents, or older CLI
  versions without ``origin`` -- emit one deduplicated warning per agent name and fall back to ``main=True`` across
  the session, still subject to the serial root-chain check (so concurrent unlabelled subagent calls are refused).

``longest_root_segment`` keeps one sequence of a root-action episode (``root_episode``), as verl's agent loop does
(``trajectory_selection="longest"``): the recorded segment with the most root-agent sampled tokens, ties to the
later one.

Rows reference their recording (``schema.RecordedSegment``). On the training rank, ``load_segment`` reads
the pinned segment or failed request. File replay checks the digest and prompt prefix before decoding
the processed media. Full TQ checks the prompt prefix at publication and loads immutable tensor rows
by key for training.

Routing replay (``routing=True``, ``rl.routing_replay='rollout'``) trains on the experts the engine routed: the
session must have recorded them (trace v8), each segment's routing pieces must tile its positions
``[0, len(token_ids) - 1)`` in request order, and ``load_segment`` concatenates them into the
``schema/routing.py`` record ``[T-1, L, K]``. A refused generation was never finished by the engine and has no
routing, so under routing replay it does not train (``Episode.untrained_refusals`` counts it). Only these
sampled refusals are exempt from root-chain timing, not from sampling, version or attribution checks.
"""

from __future__ import annotations

import collections
import hashlib
import io
import itertools
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cosmos_framework.posttrain.data.agent.rows import EpisodeData
from cosmos_framework.posttrain.data.packer import agent_tq as tq_episode
from cosmos_framework.posttrain.roles.rollout.serving.rl_export import RL_TRACE_PROTOCOL, SPANLESS_RL_TRACE_PROTOCOL
from cosmos_framework.posttrain.roles.rollout.serving.sampling import TRAINING_LOGPROBS_MODE, SamplingContract
from cosmos_framework.posttrain.roles.rollout.serving.sessions import (
    RETRY_MARKERS,
    TRACE_PROTOCOL,
)
from cosmos_framework.posttrain.roles.rollout.serving.sessions import (
    TraceSummary as TraceSummary,
)
from cosmos_framework.posttrain.roles.rollout.serving.sessions import (
    read_trace_summary as read_trace_summary,
)
from cosmos_framework.posttrain.roles.rollout.serving.sessions import (
    request_span_bounds as _request_span_bounds,
)
from cosmos_framework.posttrain.roles.rollout.serving.sft_export import (
    SFT_TRACE_PROTOCOL,
    collection_sft_root,
    validate_sft_segment_payload,
)
from cosmos_framework.posttrain.roles.rollout.serving.trace_refs import processed_items, trajectory_reader
from cosmos_framework.posttrain.roles.rollout.serving.versions import (
    TokenVersionBounds,
    check_single_weight_version,
    check_weight_version_window,
    merge_version_bounds,
    span_version_bounds,
    trainable_window_start,
)
from cosmos_framework.posttrain.roles.rollout.serving.vision import INVALID_VISION_TOKENS
from cosmos_framework.posttrain.schema import (
    FINAL_REWARD_KEY,
    ObsBundle,
    RecordedSegment,
    Status,
    Trajectory,
    Transition,
    is_length_verdict,
)
from cosmos_framework.posttrain.storage import is_storage_uri
from cosmos_framework.posttrain.utils.log import logger

if TYPE_CHECKING:
    import torch

    from cosmos_framework.posttrain.data.packer.agent_vision import RecordedVision, VisionAdmission

# ``Transition.algo_extra`` key of a row: the trained tokens of every eligible segment of its prompt's group.
PROMPT_TRAINED_TOKENS = "agent_prompt_trained_tokens"
# ``Transition.algo_extra`` key of a row: the trained tokens of every retained segment of its own episode.
EPISODE_TRAINED_TOKENS = "agent_episode_trained_tokens"
# ``Transition.algo_extra`` key of a row: ``(n_r / M_e) * (B / E)`` (``B / R`` when one row per episode).
UPDATE_ROW_WEIGHT = "agent_update_row_weight"
# ``Transition.algo_extra`` key of a row: tokens excluded post-advantage by ``exclude_recovered_tool_errors``.
RECOVERED_TOOL_ERROR_MASKED_TOKENS = "agent_recovered_tool_error_masked_tokens"
# ``Transition.algo_extra`` key of a row: rows dropped post-advantage by ``exclude_recovered_tool_errors``.
RECOVERED_TOOL_ERROR_MASKED_ROWS = "agent_recovered_tool_error_masked_rows"
# Seconds of clock difference tolerated between the proxy's request timestamps and the agent's event timestamps
# when a model call is matched to the agent's compaction window (two hosts' clocks).
_EVENT_CLOCK_TOLERANCE_SECONDS = 1.0
# Agents whose sessions reconcile attribution through native session event records (``_root_attribution``).
EVENT_ATTRIBUTED_AGENTS = frozenset({"dsh"})
_CODEX_COMPACT_KINDS = frozenset({"compact", "compaction"})
_CODEX_AUX_REQUEST_KINDS = frozenset({"memory", "prewarm"})
_WARNED_FALLBACK_AGENTS: set[str] = set()
# vLLM's msgpack extension type for an inline raw tensor buffer (``vllm.v1.serial_utils``).
_RAW_VIEW_EXT = 3
_ELEMENT_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4, "int32": 4, "int64": 8}
# Processed image inputs of the Qwen3.5 family, by vLLM field kind: one grid row per image, patches
# concatenated across images.
_IMAGE_FIELDS = {"image_grid_thw": "batched", "pixel_values": "flat"}


class IneligibleEpisode(ValueError):
    """An episode that cannot be trained on as recorded; the message is the reason."""


class EmptyEpisode(IneligibleEpisode):
    """No sampled root actions. A partial MOPD group can still use its other members."""


class AbortedEpisode(IneligibleEpisode):
    """Preserve the proxy's cause for distinguishing version expiry from a general abort."""

    def __init__(self, message: str, *, abort_reason: str | None = None) -> None:
        super().__init__(message)
        self.abort_reason = abort_reason


class TrainingContractError(IneligibleEpisode):
    """Evaluation or off-policy sampling evidence is never a filterable task failure."""


class OutOfWindowEpisode(IneligibleEpisode):
    """An episode whose admitted version or token spans fall outside the trainable version window."""


@dataclass(frozen=True)
class Episode:
    """An admitted episode: its session and segments, in the trace's creation order."""

    directory: str
    session_id: str
    weight_version: int | None
    segments: tuple[RecordedSegment, ...]
    # A generation the agent acted on ended at the engine's token budget (``finish_reason == "length"``).
    truncated: bool = False
    # Refused generations left untrained because routing replay has no routing for them (module docstring).
    untrained_refusal_ids: frozenset[str] = frozenset()
    # Recorded session admission metadata and token span bounds for in-memory rebind window validation.
    admitted_weight_version: int | None = None
    weight_update_mode: str | None = None
    oldest_weight_version: int | None = None
    newest_weight_version: int | None = None

    @property
    def untrained_refusals(self) -> int:
        return len(self.untrained_refusal_ids)

    @property
    def trained_tokens(self) -> int:
        return sum(segment.trained_tokens for segment in self.segments)


@dataclass(frozen=True)
class ActionSpan:
    """One recorded generation's sampled tokens inside a training row."""

    request_id: str
    row: int  # index into ``Episode.segments``
    start: int  # the first sampled token, an unshifted index into the row's token_ids
    length: int
    main: bool  # a generation of the root agent's chain; False: a subagent's, recorded context only
    truncated: bool  # this generation ended at the engine's token budget
    finish_reason: str | None = None  # the recorded engine verdict, before wire-protocol normalization
    # The weight versions of its sampled tokens; None without versioned spans (fixed weights, a spanless trace
    # protocol) or when it sampled nothing.
    sampled_versions: TokenVersionBounds | None = None
    recovered_tool_error: bool = False  # generation emitted a recovered undeclared tool or malformed JSON arguments


@dataclass(frozen=True)
class RecordedTokenSequence:
    """One segment as the engine scored it, ready for a training forward."""

    token_ids: torch.Tensor  # [L] long
    loss_mask: torch.Tensor  # [L] bool, unshifted: True at trainable sampled tokens after exclusions
    logprobs: torch.Tensor  # [N] float32, the sampled tokens' recorded logprobs in position order, N = loss_mask.sum()
    media: dict[str, torch.Tensor]  # model inputs: pixel_values [P,D], image_grid_thw [I,3]; empty for text
    routing: torch.Tensor | None = None  # [L-1,layers,top_k] integer expert ids under routing replay, else None
    sampling_support_ids: torch.Tensor | None = None  # [N,K] long, -1 padded, in kept logprob order
    # Reuse the selected TQ row's descriptor when a teacher requests its decoded pixels.
    tq_image_input: dict | None = None


def _segment_problem(
    segment: Mapping[str, Any],
    records: Mapping[str, Mapping[str, Any]],
    max_tokens: int,
    *,
    require_logprobs: bool,
    file_record: bool,
) -> str | None:
    """The first violated invariant of one exported segment, else None (``tests/helpers/agent_trace.py``)."""
    ids, mask = segment["token_ids"], segment["loss_mask"]
    probs = segment.get("token_logprobs") if require_logprobs else None
    if require_logprobs:
        if not ids or not isinstance(probs, list) or not (len(ids) == len(mask) == len(probs)):
            return "token, mask and logprob arrays differ in length or are empty"
    elif not ids or len(ids) != len(mask):
        return "token and mask arrays differ in length or are empty"
    if len(ids) > max_tokens:
        return f"{len(ids)} tokens exceed the trainable length {max_tokens}"
    # Only the JSON representation has integer flags and null context logprobs.
    if file_record and any(type(value) is not int or value not in (0, 1) for value in mask):
        return "loss mask holds a value other than 0 or 1"
    if mask[0]:
        return "the first token is marked sampled; nothing conditions it"
    if probs is not None:
        for prob, keep in zip(probs, mask, strict=True):
            if file_record and not keep and prob is not None:
                return "a context token owns a logprob"
            if keep and (type(prob) not in (int, float) or not math.isfinite(prob) or prob > 1e-6):
                return "a sampled token has no finite logprob"
    end = 0
    for request_id in segment["requests"]:
        record = records.get(request_id)
        if record is None or record["segment_id"] != segment["segment_id"] or record["status"] != "completed":
            return f"request {request_id} is not a completed generation of this segment"
        offset, output = record["output_offset"], record["output_token_ids"]
        if type(offset) is not int or offset < end or any(mask[end:offset]):
            return f"request {request_id} output offset breaks the context/action layout"
        stop = offset + len(output)
        if ids[offset:stop] != output or not all(mask[offset:stop]):
            return f"request {request_id} sampled tokens or logprobs differ from the segment"
        if probs is not None and probs[offset:stop] != record["output_logprobs"]:
            return f"request {request_id} sampled tokens or logprobs differ from the segment"
        end = stop
    if end != len(ids):
        return "the segment holds tokens no request generated"
    return None


def _routing_problem(
    segment: Mapping[str, Any],
    records: Mapping[str, Mapping[str, Any]],
    directory: Path | EpisodeData,
) -> str | None:
    """The first violated invariant of one segment's routing pieces (module docstring), else None."""
    end, shapes = 0, set()
    pieces = segment.get("routing") or []
    for piece, request_id in itertools.zip_longest(pieces, segment["requests"]):
        if piece is None or request_id is None or piece["request_id"] != request_id:
            return "its routing pieces do not follow its requests"
        if piece["start"] != end:
            return (
                f"request {request_id} routing starts at {piece['start']}, not where the segment's routing ends ({end})"
            )
        if isinstance(directory, EpisodeData):
            rows, layers, top_k = piece["shape"]
            shapes.add((layers, top_k, piece["dtype"]))
            end += rows
        else:
            recorded = records[request_id].get("routing") or {}
            if any(recorded.get(key) != piece[key] for key in ("start", "rows", "sha256")):
                return f"request {request_id} routing differs from its record"
            if not (directory / "routing" / f"{request_id}.npy").is_file():
                return f"request {request_id} routing was not handed over"
            shapes.add((recorded["layers"], recorded["top_k"], recorded["dtype"]))
            end += piece["rows"]
    if end != len(segment["token_ids"]) - 1 or len(shapes) > 1:
        return f"its routing covers positions [0, {end}) in {len(shapes)} layouts, not [0, {len(segment['token_ids']) - 1}) in one"
    return None


def _record_digest(record: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _failed_row(
    directory: Path | EpisodeData,
    record: Mapping[str, Any],
    trace: Mapping[str, Any],
    weight_version: int,
    max_tokens: int,
) -> RecordedSegment:
    """A refused generation's row: its prompt (``input.json``) plus its sampled tokens and logprobs."""
    output, probs = record["output_token_ids"], record["output_logprobs"]
    if len(probs) != len(output) or any(
        type(prob) not in (int, float) or not math.isfinite(prob) or prob > 1e-6 for prob in probs
    ):
        raise IneligibleEpisode(f"failed request {record['request_id']}: a sampled token has no finite logprob")
    present = (
        record["request_id"] in directory.failed_inputs
        if isinstance(directory, EpisodeData)
        else (directory / "requests" / record["request_id"] / "input.json").is_file()
    )
    if not present:
        raise IneligibleEpisode(f"failed request {record['request_id']}: its input was not handed over")
    tokens = record["prompt_tokens"] + len(output)
    if not record["prompt_tokens"] or tokens > max_tokens:
        raise IneligibleEpisode(f"failed request {record['request_id']}: {tokens} tokens outside (0, {max_tokens}]")
    return RecordedSegment(
        directory=str(directory),
        index=-1,
        # Failed TQ requests share the episode index and are selected by request ID.
        sha256=directory.uri.rsplit("/", 1)[-1] if isinstance(directory, EpisodeData) else _record_digest(record),
        last_request_id=record["request_id"],
        session_id=trace["session_id"],
        segment_id=record["segment_id"],
        tokens=tokens,
        trained_tokens=len(output),
        weight_version=weight_version,
        failed=True,
    )


# The protocol before ``weight_version_spans``: its sessions generated only under their admitted version, so their
# episodes stay trainable.
SPANLESS_TRACE_PROTOCOL = "posttrain.agent-trace.v9"
# Earlier protocols with spans that read_episode still admits: v10 and v11 lack only fields it does not read (v11's
# failure fields, v12's publication fields); without v12's ``weight_update_mode`` a session drained.
SPAN_TRACE_PROTOCOLS = (TRACE_PROTOCOL, "posttrain.agent-trace.v11", "posttrain.agent-trace.v10")


def _version_problem(
    record: Mapping[str, Any], weight_version: int, window_start: int | None, *, required: bool
) -> str | None:
    """Why ``record`` holds tokens this update cannot train. Exact version (``window_start`` None): every row trains as
    sampled by ``weight_version``'s weights, so every span must name it. Version window: every span names a version in
    ``[window_start, weight_version]``. A record without spans (``SPANLESS_TRACE_PROTOCOL``, or
    ``SPANLESS_RL_TRACE_PROTOCOL``, the RL export written before the spans) ran under the session's admitted version."""
    spans = record.get("weight_version_spans")
    if spans is None:
        return "records no weight_version_spans" if required else None
    tokens = len(record["output_token_ids"])
    try:
        if window_start is None:
            check_single_weight_version(spans, tokens, weight_version)
        else:
            check_weight_version_window(spans, tokens, window_start, weight_version)
    except ValueError as error:
        return str(error)
    return None


@dataclass(frozen=True)
class _Recording:
    """Admission-local evidence, dropped before the role caches its handles and action spans."""

    episode: Episode
    trace: Mapping[str, Any]
    requests: list[list[str]]


def _read_episode(
    directory: Path | EpisodeData,
    *,
    max_tokens: int,
    weight_version: int | None,
    min_weight_version: int | None,
    sampling: SamplingContract | None,
    routing: bool,
    check_weight_version: bool = True,
    require_training_purpose: bool = True,
    require_processed_logprobs: bool = True,
    require_logprobs: bool = True,
    require_model_inputs: bool = True,
    include_failed: bool = True,
    vision: RecordedVision | None = None,
) -> _Recording:
    trace = (
        directory.trace if isinstance(directory, EpisodeData) else json.loads((directory / "trace.json").read_text())
    )
    # Older protocols recorded no session purpose and raw (temperature-1) logprobs: never training rows. The minimal RL
    # export (``serving/rl_export.py``) keeps everything this reads.
    admitted = (*SPAN_TRACE_PROTOCOLS, SPANLESS_TRACE_PROTOCOL, RL_TRACE_PROTOCOL, SPANLESS_RL_TRACE_PROTOCOL)
    if trace.get("protocol") not in admitted:
        raise IneligibleEpisode(f"trace protocol {trace.get('protocol')!r} is not one of {admitted}")
    invalid = vision is not None and trace.get("abort_reason") == INVALID_VISION_TOKENS
    if not invalid and trace.get("abort_reason"):
        raise AbortedEpisode(
            f"session ended {trace['state']}: {trace['abort_reason']}", abort_reason=trace["abort_reason"]
        )
    if require_training_purpose and trace["metadata"].get("purpose") != "training":
        raise TrainingContractError(f"session purpose {trace['metadata'].get('purpose')!r} is not training")
    if require_processed_logprobs:
        logprobs_mode = trace["metadata"].get("resource_identity", {}).get("logprobs_mode")
        if logprobs_mode != TRAINING_LOGPROBS_MODE:
            raise TrainingContractError(f"engines recorded {logprobs_mode!r} logprobs, not {TRAINING_LOGPROBS_MODE!r}")
    metadata = trace["metadata"]
    recorded_version = metadata.get("weight_version")
    recorded_mode = metadata.get("weight_update_mode")
    window_start = None
    if check_weight_version:
        assert weight_version is not None
        try:
            window_start = trainable_window_start(recorded_version, recorded_mode, weight_version, min_weight_version)
        except ValueError as error:
            raise OutOfWindowEpisode(f"session {error}") from error
    else:
        if recorded_version is not None and type(recorded_version) is not int:
            raise IneligibleEpisode(f"invalid weight version {recorded_version!r}")
        weight_version = recorded_version
    records = {record["request_id"]: record for record in trace["requests"]}
    if routing and len(records) != len(trace["requests"]):
        raise IneligibleEpisode("routing replay cannot disambiguate duplicate request IDs")
    generations = []
    for record in trace["requests"]:
        if record["status"] in RETRY_MARKERS:
            continue  # a superseded generation or a replayed reply: nothing the agent acted on
        if record["status"] not in ("completed", "failed"):
            raise IneligibleEpisode(f"request {record['request_id']} {record['status']}")
        if record["status"] == "failed" and not record["output_token_ids"]:
            continue  # refused before sampling anything: nothing of the policy's to train
        if check_weight_version:
            assert weight_version is not None
            problem = _version_problem(
                record,
                weight_version,
                window_start,
                required=trace["protocol"] in (*SPAN_TRACE_PROTOCOLS, RL_TRACE_PROTOCOL),
            )
            if problem is not None:
                raise OutOfWindowEpisode(f"request {record['request_id']}: {problem}")
        generations.append(record)

    if sampling is not None:
        for record in generations:
            problems = sampling.violations(record.get("effective_sampling") or {})
            if record.get("effective_sampling") is None or problems:
                raise TrainingContractError(
                    f"request {record['request_id']} sampled off contract: {problems or 'unrecorded'}"
                )

    # An ordinary abort may be a filterable failure, but not if its session or sampling evidence is off contract.
    if trace["state"] != "SEALED" and not invalid:
        raise IneligibleEpisode(f"session ended {trace['state']}")
    if routing and trace.get("routed_experts") is not True:
        raise IneligibleEpisode("the session recorded no routed experts, which routing replay trains on")
    # Versions and sampling precede data filtering even for an aborted session. Inspect the original outputs
    # before routing can exclude refusals and before attribution can discard entire segments.
    if vision is not None:
        vision.validate_requests(directory, trace)
    failed = []
    truncated = False
    untrained_refusal_ids: set[str] = set()
    for record in generations:
        truncated = truncated or is_length_verdict(record.get("finish_reason"))
        if record["status"] == "failed" and routing:
            if record.get("routing") is not None:
                raise IneligibleEpisode(f"failed request {record['request_id']} unexpectedly carries routing")
            untrained_refusal_ids.add(record["request_id"])
        elif record["status"] == "failed" and include_failed:
            assert weight_version is not None
            failed.append(_failed_row(directory, record, trace, weight_version, max_tokens))
    segments = []
    requests: list[list[str]] = []
    if isinstance(directory, Path):
        names = sorted(path.name for path in (directory / "segments").glob("*.json"))
        if names != [f"{index:06d}.json" for index in range(len(trace["segments"]))]:
            raise IneligibleEpisode("segment files differ from the trace inventory")
    for index, segment_id in enumerate(trace["segments"]):
        if isinstance(directory, EpisodeData):
            item = directory.segments[index]
            segment = item.admission_view()
            digest = item.digest
        else:
            data = (directory / "segments" / f"{index:06d}.json").read_bytes()
            segment = json.loads(data)
            digest = hashlib.sha256(data).hexdigest()
        if segment["segment_id"] != segment_id or not segment["requests"]:
            raise IneligibleEpisode(f"segment {index} does not hold segment {segment_id}")
        problem = _segment_problem(
            segment, records, max_tokens, require_logprobs=require_logprobs, file_record=isinstance(directory, Path)
        )
        if problem is None and routing:
            problem = _routing_problem(segment, records, directory)
        if problem is not None:
            raise IneligibleEpisode(f"segment {index}: {problem}")
        last = segment["requests"][-1]
        if (
            require_model_inputs
            and isinstance(directory, Path)
            and not (directory / "requests" / last / "input.json").is_file()
        ):
            raise IneligibleEpisode(f"segment {index}: its last request's input was not handed over")
        if vision is not None:
            vision.validate_segment(directory, trace, records, index, segment)
        requests.append(segment["requests"])
        segments.append(
            RecordedSegment(
                directory=str(directory),
                index=index,
                sha256=digest,
                last_request_id=last,
                session_id=trace["session_id"],
                segment_id=segment_id,
                tokens=len(segment["token_ids"]),
                trained_tokens=sum(segment["loss_mask"]),
                weight_version=weight_version,
            )
        )
    admitted_int = recorded_version if type(recorded_version) is int else None
    oldest_ver, newest_ver = _request_span_bounds(trace["requests"], admitted_int)
    episode = Episode(
        str(directory),
        trace["session_id"],
        weight_version,
        tuple(segments) + tuple(failed),
        truncated=truncated,
        untrained_refusal_ids=frozenset(untrained_refusal_ids),
        admitted_weight_version=admitted_int,
        weight_update_mode=recorded_mode if isinstance(recorded_mode, str) else None,
        oldest_weight_version=oldest_ver,
        newest_weight_version=newest_ver,
    )
    if not episode.trained_tokens:
        raise EmptyEpisode("the episode sampled no tokens")
    return _Recording(episode, trace, requests)


def read_attributed_episode(
    directory: Path | EpisodeData,
    *,
    weight_version: int,
    sampling: SamplingContract,
    max_tokens: int,
    routing: bool,
    min_weight_version: int | None,
    vision: RecordedVision | None,
    direct: bool = False,
) -> tuple[Episode, tuple[ActionSpan, ...]]:
    """Apply attribution to the very same records that passed admission, without a second file pass."""
    recording = _read_episode(
        directory,
        max_tokens=max_tokens,
        weight_version=weight_version,
        min_weight_version=min_weight_version,
        sampling=sampling,
        routing=routing,
        vision=vision,
    )
    if direct:
        # An agent can end with an outstanding tool call, or train a sampled refusal. A direct
        # answer must be the sole completed generation, including in the minimal RL export.
        trace = recording.trace
        calls = [record for record in trace["requests"] if record["status"] not in RETRY_MARKERS]
        if (
            trace.get("complete") is not True
            or len(calls) != 1
            or calls[0]["status"] != "completed"
            or recording.requests != [[calls[0]["request_id"]]]
        ):
            raise IneligibleEpisode("direct training requires one complete request and its segment")
    return recording.episode, _recorded_actions(recording)


def read_episode(
    directory: Path | EpisodeData,
    *,
    weight_version: int,
    sampling: SamplingContract,
    max_tokens: int,
    routing: bool = False,
    require_model_inputs: bool = True,
    min_weight_version: int | None = None,
    vision: VisionAdmission | None = None,
) -> Episode:
    """Admit one stored episode for training, or raise ``IneligibleEpisode`` naming why not; ``routing``: routing
    replay trains on the episode (module docstring).

    A session admitted under ``weight_version`` trains as sampled by it. With ``min_weight_version``, a ``retract``
    session (one whose requests publications may have crossed) is admitted when it was admitted under a version ``a``
    in ``[min_weight_version, weight_version]`` and every token was sampled under a version in
    ``[max(min_weight_version, a), weight_version]``; its rows still carry ``weight_version``, the trainer's."""
    return _read_episode(
        directory,
        max_tokens=max_tokens,
        weight_version=weight_version,
        min_weight_version=min_weight_version,
        sampling=sampling,
        routing=routing,
        require_model_inputs=require_model_inputs,
        vision=vision,
    ).episode


def read_rft_episode(
    directory: Path,
    *,
    max_tokens: int,
    sampling: SamplingContract | None = None,
    require_model_inputs: bool = False,
) -> Episode:
    """Read one stored episode for offline RFT/SFT without online-RL-only checks.

    Skips ``purpose == 'training'``, ``logprobs_mode == 'processed_logprobs'``, committed ``weight_version`` matching
    (allowing ``None`` from fixed-weight serving) and per-token logprob checks while preserving protocol, seal,
    segment token/mask structure and optional sampling-contract verification. Refused generations are omitted.
    """
    return _read_episode(
        directory,
        max_tokens=max_tokens,
        weight_version=None,
        check_weight_version=False,
        min_weight_version=None,
        sampling=sampling,
        routing=False,
        require_training_purpose=False,
        require_processed_logprobs=False,
        require_logprobs=False,
        require_model_inputs=require_model_inputs,
        include_failed=False,
    ).episode


def _event_seconds(event: Mapping[str, Any]) -> float:
    return datetime.fromisoformat(event["timestamp"]).timestamp()


def _root_attribution(trace: Mapping[str, Any]) -> tuple[collections.Counter, list[tuple[float, float]], bool]:
    """The root agent's records: its message response ids, its compaction windows, and whether its turn ended on a
    model call that returned no message (``assistant/attempt`` after its last message, then ``turn/end``)."""
    events = trace.get("events") or []
    if not events:
        raise IneligibleEpisode("the trace carries no agent events to attribute its generations")
    kinds = [(event.get("extra") or {}).get("event_type") for event in events]
    messages = collections.Counter(
        (event.get("extra") or {}).get("response_id")
        for event, kind in zip(events, kinds, strict=True)
        if kind == "assistant/message"
    )
    windows, opened, summarized = [], None, False
    for event, kind in zip(events, kinds, strict=True):
        if kind == "compaction/start":
            opened, summarized = _event_seconds(event), False
        elif kind == "compaction/summary" and opened is not None:
            summarized = True
        elif kind == "compaction/end" and opened is not None:
            if summarized:
                windows.append((opened, _event_seconds(event)))
            opened = None
    last_message = max((index for index, kind in enumerate(kinds) if kind == "assistant/message"), default=-1)
    tail = kinds[last_message + 1 :]
    closing_attempt = "assistant/attempt" in tail and "turn/end" in tail[tail.index("assistant/attempt") :]
    return messages, windows, closing_attempt


def _subagent_response_ids(trace: Mapping[str, Any]) -> frozenset[str]:
    """Response ids of the subagents' model calls, from the Harbor trial's ATIF trajectory, if it was kept."""
    if "subagent_response_ids" in trace:
        return frozenset(trace["subagent_response_ids"])
    attempt = (trace.get("metadata") or {}).get("attempt_id")
    path = Path(attempt) / "agent" / "trajectory.json" if attempt else None
    if path is None or not path.is_file():
        return frozenset()
    trajectory = json.loads(path.read_text())
    return frozenset(
        (step.get("extra") or {}).get("response_id")
        for sub in trajectory.get("subagent_trajectories") or []
        for step in sub.get("steps") or []
        if (step.get("extra") or {}).get("response_id")
    )


def _nonempty_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise IneligibleEpisode(f"{label} must be a nonempty string, got {value!r}")
    return value.strip()


def _optional_nonempty_str(origin: Mapping[str, Any], key: str, request_id: str) -> str | None:
    if key not in origin or origin[key] is None:
        return None
    return _nonempty_str(origin[key], f"request {request_id} origin.{key}")


def _codex_source_subagent(source: Any, request_id: str) -> str | None:
    """Return the kind, not just a delegation flag: compaction helpers have an owner but are not roots."""
    if source is None:
        return None
    label = f"request {request_id} origin.source"
    if isinstance(source, str):
        text = _nonempty_str(source, label)
        if text.startswith("subagent:"):
            return _nonempty_str(text.removeprefix("subagent:"), label)
        return text if text == "subagent" or text in _CODEX_COMPACT_KINDS else None
    if not isinstance(source, Mapping):
        raise IneligibleEpisode(f"{label} has unsupported type {type(source).__name__}")
    if "subagent" not in source:
        return None
    kind = source["subagent"]
    if isinstance(kind, Mapping):
        # Serialized SessionSource variants carry the kind in the tag, never in its payload.
        if len(kind) != 1:
            raise IneligibleEpisode(f"{label}.subagent must have one variant key, got {kind!r}")
        kind = next(iter(kind))
    return _nonempty_str(kind, f"{label}.subagent")


def _claude_code_main_map(generations: list[Mapping[str, Any]]) -> dict[str, bool]:
    session_ids: set[str] = set()
    main_by_request: dict[str, bool] = {}
    for record in generations:
        request_id = record["request_id"]
        origin = record["origin"]
        session_id = _optional_nonempty_str(origin, "session_id", request_id)
        if session_id is None:
            raise IneligibleEpisode(f"Claude Code request {request_id} carries no root session_id")
        session_ids.add(session_id)
        agent_id = _optional_nonempty_str(origin, "agent_id", request_id)
        main_by_request[request_id] = agent_id is None
    if len(session_ids) > 1:
        raise IneligibleEpisode(f"Claude Code session carries conflicting root session_ids: {sorted(session_ids)}")
    return main_by_request


def _codex_main_map(generations: list[Mapping[str, Any]]) -> dict[str, bool]:
    owners: dict[str, str | None] = {}
    root_threads: set[str] = set()
    for record in generations:
        request_id = record["request_id"]
        origin = record["origin"]
        thread_id = _optional_nonempty_str(origin, "thread_id", request_id)
        if thread_id is None:
            raise IneligibleEpisode(f"Codex request {request_id} carries no thread_id")
        parent_id = _optional_nonempty_str(origin, "parent_thread_id", request_id)
        if parent_id == thread_id:
            raise IneligibleEpisode(f"Codex request {request_id} names its own thread_id as parent_thread_id")
        subagent = _optional_nonempty_str(origin, "subagent", request_id)
        request_kind = _optional_nonempty_str(origin, "request_kind", request_id)
        if request_kind is not None and request_kind not in (
            {"turn"} | _CODEX_COMPACT_KINDS | _CODEX_AUX_REQUEST_KINDS
        ):
            raise IneligibleEpisode(f"Codex request {request_id} carries unknown request_kind {request_kind!r}")
        source_kind = _codex_source_subagent(origin.get("source"), request_id)
        kinds = {kind for kind in (subagent, source_kind) if kind is not None}
        # Either field can mark a delegation. A summary of delegated work is still delegated.
        if request_kind in _CODEX_AUX_REQUEST_KINDS or kinds - _CODEX_COMPACT_KINDS:
            owners[request_id] = None
        elif kinds:
            # A fresh helper thread may compact the same parent any number of times.
            owners[request_id] = parent_id or thread_id
        elif parent_id is not None:
            owners[request_id] = None
        else:
            owners[request_id] = thread_id
            if request_kind not in _CODEX_COMPACT_KINDS:
                root_threads.add(thread_id)
    if len(root_threads) > 1:
        raise IneligibleEpisode(f"Codex session carries conflicting root thread_ids: {sorted(root_threads)}")
    return {request_id: owner in root_threads for request_id, owner in owners.items()}


def _origin_main_map(trace: Mapping[str, Any], generations: list[Mapping[str, Any]]) -> dict[str, bool]:
    """Per-request root/compaction vs delegated-subagent attribution for non-dsh sessions (module docstring)."""
    agent = (trace.get("metadata") or {}).get("agent")
    attributed = [record for record in generations if record.get("origin") is not None]
    if not attributed:
        agent_key = str(agent or "unrecorded")
        if agent_key != "direct-generate" and agent_key not in _WARNED_FALLBACK_AGENTS:
            _WARNED_FALLBACK_AGENTS.add(agent_key)
            logger.warning(
                f"agent {agent_key!r} carries no request-level origin attribution; falling back to attributing all "
                "recorded generations (including built-in compaction/summarization) to the root chain"
            )
        return {record["request_id"]: True for record in generations}
    if len(attributed) != len(generations):
        missing = next(record["request_id"] for record in generations if record.get("origin") is None)
        raise IneligibleEpisode(f"request {missing} lacks origin attribution in an attributed session")
    kinds: set[str] = set()
    for record in generations:
        origin = record["origin"]
        if not isinstance(origin, Mapping) or not isinstance(origin.get("kind"), str):
            raise IneligibleEpisode(f"request {record['request_id']} carries a malformed origin record")
        kinds.add(origin["kind"])
    if len(kinds) != 1:
        raise IneligibleEpisode(f"session mixes request origin kinds: {sorted(kinds)}")
    (kind,) = tuple(kinds)
    if agent in {"claude-code", "codex"} and kind != agent:
        raise IneligibleEpisode(f"session agent {agent!r} disagrees with request origin kind {kind!r}")
    if kind == "claude-code":
        return _claude_code_main_map(generations)
    if kind == "codex":
        return _codex_main_map(generations)
    raise IneligibleEpisode(f"unsupported request origin kind {kind!r}")


def _dsh_main_map(
    trace: Mapping[str, Any],
    lineage: list[Mapping[str, Any]],
    generations: list[Mapping[str, Any]],
) -> dict[str, bool]:
    """Event-reconciled root-chain attribution for ``dsh`` sessions."""
    messages, windows, closing_attempt = _root_attribution(trace)
    completed = [record for record in lineage if record["status"] == "completed"]
    subagents: frozenset[str] | None = None
    main_by_request = {record["request_id"]: True for record in generations if record["status"] != "completed"}
    for record in completed:
        request_id = record["request_id"]
        response_id = record.get("response_id")
        # A single assistant/message event can account for at most one generation.
        if isinstance(response_id, str) and response_id and messages.pop(response_id, 0) == 1:
            main = True
        elif any(
            opened - _EVENT_CLOCK_TOLERANCE_SECONDS <= record["started_at"]
            and record["completed_at"] <= closed + _EVENT_CLOCK_TOLERANCE_SECONDS
            for opened, closed in windows
        ):
            main = True
        elif closing_attempt and record is completed[-1]:
            main = True
        else:
            if subagents is None:
                subagents = _subagent_response_ids(trace)
            if not isinstance(response_id, str) or response_id not in subagents:
                raise IneligibleEpisode(f"generation {request_id} belongs to no recorded agent")
            main = False
        main_by_request[request_id] = main
    return main_by_request


def _main_by_request(
    trace: Mapping[str, Any],
    lineage: list[Mapping[str, Any]],
    *,
    untrained_refusal_ids: frozenset[str] = frozenset(),
) -> dict[str, bool]:
    """Attribute all generations, then check root calls in recorded segment order. Refusals without a segment
    still count for timing unless admission explicitly skipped them for lack of routing.
    """
    generations = [record for record in trace["requests"] if record["status"] not in RETRY_MARKERS]
    if (trace.get("metadata") or {}).get("agent") in EVENT_ATTRIBUTED_AGENTS:
        main_by_request = _dsh_main_map(trace, lineage, generations)
    else:
        main_by_request = _origin_main_map(trace, generations)
    chain = [record for record in lineage if main_by_request[record["request_id"]]]
    for previous, following in zip(chain, chain[1:]):
        if following["started_at"] < previous["completed_at"]:
            raise IneligibleEpisode(
                f"root-chain generations {previous['request_id']} and {following['request_id']} overlap in time"
            )
    finished = max((record["completed_at"] for record in chain if record["status"] == "completed"), default=None)
    for record in generations:
        if (
            record["status"] == "failed"
            and record["request_id"] not in untrained_refusal_ids
            and main_by_request[record["request_id"]]
            and finished is not None
            and record["started_at"] < finished
        ):
            raise IneligibleEpisode(f"refused generation {record['request_id']} precedes the end of the root chain")
    return main_by_request


def episode_actions(episode: Episode, *, stored: EpisodeData | None = None) -> tuple[ActionSpan, ...]:
    """The episode's sampled generations in lineage order, each attributed to the root agent's chain or not.

    A branch segment (a request that continues a reply its segment has since moved past) holds the history it
    copied as context only, so its generations join the chain at their place in lineage order like any other
    segment's. Delegated subagent generations (``main == False``) are excluded before checking the root chain's
    serial order, so background subagents may overlap with root turns or root compaction. Raises
    ``IneligibleEpisode`` when attribution or root-chain order cannot be proven: missing/conflicting attribution
    records, root-chain generations that overlap in time, or a root-chain refused generation before the end of
    the root chain unless skipped for routing replay. For ``dsh``, a compaction call is matched to its event window within
    ``_EVENT_CLOCK_TOLERANCE_SECONDS``.
    """
    if stored is None and is_storage_uri(episode.directory):
        stored = tq_episode.load_episodes([episode.directory])[episode.directory]
    if stored is not None and stored.uri != episode.directory:
        raise ValueError("Unexpected episode reference for attribution")
    if stored is not None:
        requests = [stored.segments[s.index].meta["requests"] for s in episode.segments if not s.failed]
        return _recorded_actions(_Recording(episode, stored.trace, requests))
    directory = Path(episode.directory)
    trace = json.loads((directory / "trace.json").read_text())
    requests = [
        json.loads((directory / "segments" / f"{segment.index:06d}.json").read_bytes())["requests"]
        for segment in episode.segments
        if not segment.failed
    ]
    return _recorded_actions(_Recording(episode, trace, requests))


def _recorded_actions(recording: _Recording) -> tuple[ActionSpan, ...]:
    episode, trace = recording.episode, recording.trace
    records = {record["request_id"]: record for record in trace["requests"]}
    requests = iter(recording.requests)
    lineage: list[tuple[Mapping[str, Any], int, int]] = []  # (record, row, start)
    for row, segment in enumerate(episode.segments):
        if segment.failed:
            record = records[segment.last_request_id]
            lineage.append((record, row, record["prompt_tokens"]))
            continue
        lineage.extend((records[key], row, records[key]["output_offset"]) for key in next(requests))
    main_by_request = _main_by_request(
        trace, [record for record, _, _ in lineage], untrained_refusal_ids=episode.untrained_refusal_ids
    )
    spans = [
        ActionSpan(
            record["request_id"],
            row,
            start,
            len(record["output_token_ids"]),
            main_by_request[record["request_id"]],
            is_length_verdict(record.get("finish_reason")),
            record.get("finish_reason"),
            _request_sampled_versions(record),
            bool(record.get("recovered_tool_error")),
        )
        for record, row, start in lineage
    ]
    if not any(span.main and span.length for span in spans):
        raise EmptyEpisode("the root agent's chain sampled no tokens")
    return tuple(spans)


def _request_sampled_versions(record: Mapping[str, Any]) -> TokenVersionBounds | None:
    """The versions of every token a request sampled, from its request-local spans; ``None`` when they name none.

    Admission has already refused malformed spans where the update checks versions; spans an unchecked read (fixed
    weights) carries without committed versions simply give no evidence."""
    spans = record.get("weight_version_spans")
    if not isinstance(spans, list):
        return None
    try:
        return span_version_bounds(spans, [(0, len(record["output_token_ids"]))])
    except ValueError:
        return None


def episode_trained_versions(
    episode: Episode, spans: tuple[ActionSpan, ...], trained: Episode
) -> TokenVersionBounds | None:
    """The versions of the tokens ``trained`` (``root_episode``, optionally ``longest_root_segment``, of ``episode``)
    feeds the loss: the root agent's generations in the rows it keeps. Subagent generations, copied history and rows
    selection left out do not count. ``None`` when one of those generations has no versioned spans, or when their
    token count disagrees with the rows' trained tokens: evidence only, so it never changes what admission decides."""
    kept = {(segment.index, segment.last_request_id) for segment in trained.segments}
    parts = []
    for span in spans:
        segment = episode.segments[span.row]
        if not span.main or not span.length or (segment.index, segment.last_request_id) not in kept:
            continue
        if span.sampled_versions is None:
            return None
        parts.append(span.sampled_versions)
    bounds = merge_version_bounds(parts)
    counted = 0 if bounds is None else bounds.tokens
    if counted != trained.trained_tokens:
        logger.warning(f"{episode.directory}: trained versions cover {counted} of {trained.trained_tokens} tokens")
        return None
    return bounds


def root_episode(episode: Episode, spans: tuple[ActionSpan, ...]) -> Episode:
    """Replay only root actions, preserving the stored tokens and media as conditioning context."""
    by_row: dict[int, list[ActionSpan]] = collections.defaultdict(list)
    for span in spans:
        by_row[span.row].append(span)
    segments = []
    for row, segment in enumerate(episode.segments):
        trained = sum(span.length for span in by_row[row] if span.main)
        if trained:
            segments.append(
                replace(
                    segment,
                    trained_tokens=trained,
                    excluded_spans=tuple(
                        (span.start, span.length) for span in by_row[row] if not span.main and span.length
                    ),
                )
            )
    return replace(episode, segments=tuple(segments), truncated=any(span.main and span.truncated for span in spans))


def exclude_recovered_tool_errors(original: Episode, spans: tuple[ActionSpan, ...], trained: Episode) -> Episode:
    """Exclude recovered malformed/undeclared tool-call turns across an episode's trained segments when the episode
    wins (positive advantage), dropping any segment left with no clean root action and matching spans by original
    segment identity ``(index, last_request_id)``."""
    by_seg_key: dict[tuple[int, str], list[ActionSpan]] = collections.defaultdict(list)
    for span in spans:
        if span.main and span.length:
            orig_seg = original.segments[span.row]
            by_seg_key[orig_seg.index, orig_seg.last_request_id].append(span)
    segments = []
    changed = False
    for segment in trained.segments:
        row_spans = by_seg_key.get((segment.index, segment.last_request_id), ())
        bad_spans = [s for s in row_spans if s.recovered_tool_error]
        if not bad_spans:
            segments.append(segment)
            continue
        changed = True
        clean_tokens = sum(s.length for s in row_spans if not s.recovered_tool_error)
        if clean_tokens > 0:
            merged = tuple(sorted({*segment.excluded_spans, *((s.start, s.length) for s in bad_spans)}))
            segments.append(replace(segment, trained_tokens=clean_tokens, excluded_spans=merged))
    return replace(trained, segments=tuple(segments)) if changed else trained


def longest_root_segment(episode: Episode) -> Episode:
    """A root-action episode (``root_episode``) as its one trained sequence (module docstring): the recorded segment
    with the most root-agent sampled tokens, ties to the later one; refused generations are never selected.
    ``IneligibleEpisode`` when none qualifies."""
    candidates = [
        index for index, segment in enumerate(episode.segments) if not segment.failed and segment.trained_tokens
    ]
    if not candidates:
        raise IneligibleEpisode("the root agent recorded no segment with sampled tokens")
    best = max(candidates, key=lambda index: (episode.segments[index].trained_tokens, index))
    return replace(episode, segments=(episode.segments[best],))


def episode_trajectory(episode: Episode, *, reward: float, group_id: str, episode_id: str) -> Trajectory:
    """One trajectory per episode: a transition per segment, the terminal reward on the last."""
    if isinstance(reward, bool) or not math.isfinite(float(reward)):
        raise ValueError(f"episode {episode_id}: reward must be a finite number, got {reward!r}")
    last = len(episode.segments) - 1
    transitions = [
        Transition(
            obs=ObsBundle(id=group_id),
            step_idx=index,
            done=index == last,
            reward={FINAL_REWARD_KEY: float(reward)} if index == last else None,
            policy_info={"weight_version": episode.weight_version},
            recorded=segment,
        )
        for index, segment in enumerate(episode.segments)
    ]
    return Trajectory(
        transitions=transitions, id=episode_id, session=episode.session_id, status=Status.COMPLETED, group_id=group_id
    )


def segment_rows(episodes: list[Trajectory], *, update_episodes: int | None = None) -> list[Trajectory]:
    """Split scored episodes into one single-transition row per segment, carrying M_p and M_e.

    M_p sums the trained tokens of every segment of every episode in the prompt's group, so a row's
    loss numerator divided by M_p weights every prompt equally however its episodes segment. M_e sums
    the trained tokens of the row's own episode across its segments; with ``update_episodes`` (B, the
    update's episodes, rowless ones included; E the episodes that kept rows) every row carries
    ``(n_r / M_e) * (B / E)`` (``B / R`` when every kept episode has one row).
    """
    totals: dict[str, int] = {}
    episode_totals: list[int] = []
    kept_episodes = 0
    for episode in episodes:
        if any(transition.advantage is None or transition.recorded is None for transition in episode.transitions):
            raise ValueError(f"episode {episode.id}: every segment needs its recording and an advantage")
        episode_tokens = sum(transition.recorded.trained_tokens for transition in episode.transitions)
        if episode.transitions and episode_tokens <= 0:
            raise ValueError(f"episode {episode.id}: retained segments need positive trained_tokens")
        if episode.transitions:
            kept_episodes += 1
        episode_totals.append(episode_tokens)
        totals[episode.group_id] = totals.get(episode.group_id, 0) + episode_tokens
    rows = []
    for episode, episode_tokens in zip(episodes, episode_totals, strict=True):
        for position, transition in enumerate(episode.transitions):
            transition.algo_extra[PROMPT_TRAINED_TOKENS] = totals[episode.group_id]
            transition.algo_extra[EPISODE_TRAINED_TOKENS] = episode_tokens
            if update_episodes is not None:
                assert transition.recorded is not None
                count = transition.recorded.trained_tokens
                transition.algo_extra[UPDATE_ROW_WEIGHT] = (
                    update_episodes / kept_episodes
                    if count == episode_tokens
                    else (count / episode_tokens) * (update_episodes / kept_episodes)
                )
            rows.append(
                Trajectory(
                    transitions=[transition],
                    id=f"{episode.id}/{position:03d}",
                    session=episode.session,
                    status=episode.status,
                    group_id=episode.group_id,
                )
            )
    return rows


def tensor_parts(spec: Any, name: str) -> tuple[str, list[int], bytes]:
    """Check the recorded vLLM encoding before either metadata inspection or materialization."""
    import msgpack

    if not isinstance(spec, list) or len(spec) != 3:
        raise ValueError(f"{name}: expected [dtype, shape, buffer]")
    dtype, shape, payload = spec
    if dtype not in _ELEMENT_BYTES or not isinstance(payload, msgpack.ExtType) or payload.code != _RAW_VIEW_EXT:
        raise ValueError(f"{name}: unsupported tensor encoding {dtype!r}/{type(payload).__name__}")
    if (
        any(type(n) is not int or n <= 0 for n in shape)
        or len(payload.data) != math.prod(shape) * _ELEMENT_BYTES[dtype]
    ):
        raise ValueError(f"{name}: payload size disagrees with {dtype} {shape}")
    return dtype, shape, payload.data


def _tensor(spec: Any, name: str) -> torch.Tensor:
    import torch

    dtype, shape, payload = tensor_parts(spec, name)
    return torch.frombuffer(bytearray(payload), dtype=getattr(torch, dtype)).reshape(shape)


def image_item(encoded: bytes, position: int) -> dict[str, Any]:
    import msgpack

    item = msgpack.unpackb(encoded, raw=False, strict_map_key=False)
    if set(item) != set(_IMAGE_FIELDS):
        raise ValueError(f"image {position}: fields {sorted(item)}, expected {sorted(_IMAGE_FIELDS)}")
    for key, kind in _IMAGE_FIELDS.items():
        if item[key]["field"][0] != kind:
            raise ValueError(f"image {position}: {key} is a {item[key]['field'][0]} field, expected {kind}")
    return item


def decode_media(items: Mapping[str, list[bytes]]) -> dict[str, torch.Tensor]:
    """The engine's processed image inputs (msgpack bytes per item, ``trace_refs.processed_items``) as model
    kwargs: ``pixel_values`` [P,D], ``image_grid_thw`` [I,3]."""
    import torch

    if set(items) - {"image"}:
        raise ValueError(f"only image media are supported, got {sorted(items)}")
    grids, patches = [], []
    for position, encoded in enumerate(items.get("image", [])):
        item = image_item(encoded, position)
        grid = _tensor(item["image_grid_thw"]["data"], f"image {position} image_grid_thw")  # [3]
        pixels = _tensor(item["pixel_values"]["data"], f"image {position} pixel_values")  # [P_i,D]
        if tuple(grid.shape) != (3,) or pixels.ndim != 2 or pixels.shape[0] != int(grid.prod()):
            raise ValueError(f"image {position}: {tuple(pixels.shape)} patches disagree with grid {grid.tolist()}")
        grids.append(grid)
        patches.append(pixels)
    if not grids:
        return {}
    return {"pixel_values": torch.cat(patches), "image_grid_thw": torch.stack(grids).to(torch.long)}


@dataclass(frozen=True)
class SegmentImage:
    """One image of a segment's last request: its placeholder run and the decoded pixels the engine processed."""

    offset: int
    length: int
    pixels: Any  # numpy [H,W,C] array, as the serving's media connector decoded it (``record_decoded_media``)
    sha256: str  # the recorded digest of those decoded bytes


def segment_images(segment: RecordedSegment, *, sequence: RecordedTokenSequence | None = None) -> list[SegmentImage]:
    """The images a row's last request rendered, in prompt order, for a scorer that re-processes them.

    Placeholder runs come from the request's ``features`` and pixels from its recorded ``media`` occurrences
    (message order), each read through the trajectory and checked against its recorded digest.
    """
    import io

    import numpy as np

    directory = segment.directory
    if is_storage_uri(directory):
        prepared = (sequence or load_segment(segment)).tq_image_input
        assert prepared is not None
    else:
        prepared = json.loads((Path(directory) / "requests" / segment.last_request_id / "input.json").read_text())
    placeholders = (prepared.get("features") or {}).get("mm_placeholders") or {}
    if set(placeholders) - {"image"}:
        raise ValueError(
            f"{directory} segment {segment.index}: only image media are supported, got {sorted(placeholders)}"
        )
    spans = sorted(placeholders.get("image", []), key=lambda span: span["offset"])
    media = sorted(
        (item for item in prepared.get("media") or [] if item["modality"] == "image"),
        key=lambda item: (item["message_index"], item["part_index"]),
    )
    if len(media) != len(spans):
        raise ValueError(
            f"{directory} segment {segment.index}: {len(media)} recorded images for {len(spans)} placeholders"
        )
    if not spans:
        return []
    refs = [item["artifacts"]["decoded"] for item in media]
    if is_storage_uri(directory):
        from cosmos_framework.posttrain.storage import StorageUri

        payloads = tq_episode.decoded_images(StorageUri.parse(directory).namespace, refs)
    else:
        read = trajectory_reader(Path(directory))
        payloads = (read(ref["path"]) for ref in refs)
    images = []
    for span, decoded, data in zip(spans, refs, payloads, strict=True):
        if len(data) != decoded.get("size", len(data)) or hashlib.sha256(data).hexdigest() != decoded["sha256"]:
            raise ValueError(f"{directory}: decoded image {decoded['sha256']} changed after it was recorded")
        pixels = np.load(io.BytesIO(data), allow_pickle=False)
        images.append(SegmentImage(int(span["offset"]), int(span["length"]), pixels, decoded["sha256"]))
    return images


def _failed_recording(
    directory: Path | EpisodeData,
    segment: RecordedSegment,
    prompt: list[int],
) -> tuple[list, list, list, dict]:
    """Return tokens, the unshifted mask, logprobs and the admitted request for support replay."""
    trace = (
        directory.trace if isinstance(directory, EpisodeData) else json.loads((directory / "trace.json").read_text())
    )
    record = next((r for r in trace["requests"] if r["request_id"] == segment.last_request_id), None)
    if record is None or (isinstance(directory, Path) and _record_digest(record) != segment.sha256):
        raise ValueError(f"{directory} failed request {segment.last_request_id} changed after admission")
    if len(prompt) != record["prompt_tokens"]:
        raise ValueError(f"{directory} failed request {segment.last_request_id}: its input is not the prompt it ran on")
    output = record["output_token_ids"]
    return (
        prompt + output,
        [0] * len(prompt) + [1] * len(output),
        [None] * len(prompt) + record["output_logprobs"],
        record,
    )


def _verified_routing_bytes(directory: Path, piece: Mapping[str, Any]) -> bytes:
    data = (directory / "routing" / f"{piece['request_id']}.npy").read_bytes()
    if hashlib.sha256(data).hexdigest() != piece["sha256"]:
        raise ValueError(f"{directory} routing of request {piece['request_id']} changed after admission")
    return data


def _load_routing(directory: Path, recorded: Mapping[str, Any], length: int) -> torch.Tensor:
    """A segment's routing pieces concatenated, ``[length-1, L, K]``, each checked against its pinned digest."""
    import numpy as np
    import torch

    from cosmos_framework.posttrain.data.packer.first_routes import read_first

    parallel = read_first(directory, recorded, length, _verified_routing_bytes)
    if parallel is not None:
        return parallel
    arrays = []
    for piece in recorded.get("routing") or []:
        data = _verified_routing_bytes(directory, piece)
        arrays.append(np.load(io.BytesIO(data), allow_pickle=False))
    if not arrays or sum(len(array) for array in arrays) != length - 1:
        raise ValueError(
            f"{directory} segment {recorded['segment_id']}: its routing does not cover {length - 1} positions"
        )
    return torch.from_numpy(np.concatenate(arrays))  # [L-1,layers,top_k]


def _sampling_support(data: Any, ids: list[int] | torch.Tensor, mask: list[int] | torch.Tensor) -> torch.Tensor:
    """Decode one nonempty set of unique candidate IDs per sampled token."""
    import numpy as np
    import torch

    if not isinstance(data, dict):
        raise TrainingContractError("sampling support must contain ids and offsets")
    flat = np.asarray(data.get("ids"))
    offsets = np.asarray(data.get("offsets"))
    targets = np.asarray(ids)[np.asarray(mask, dtype=bool)]
    if flat.ndim != 1 or flat.dtype.kind != "i" or offsets.dtype.kind != "i" or offsets.shape != (len(targets) + 1,):
        raise TrainingContractError("invalid sampling support arrays")
    lengths = np.diff(offsets)
    if offsets[0] != 0 or offsets[-1] != flat.size or (lengths <= 0).any() or (flat < 0).any():
        raise TrainingContractError("invalid sampling support boundaries or IDs")
    rows = np.repeat(np.arange(len(lengths)), lengths)
    padded = np.full((len(lengths), lengths.max()), -1, dtype=np.int64)
    padded[rows, np.arange(flat.size) - offsets[rows]] = flat
    if not (padded == targets[:, None]).any(axis=1).all():
        raise TrainingContractError("sampled token missing from its support")
    ordered = np.sort(padded, axis=1)
    if ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any():
        raise TrainingContractError("duplicate sampling support IDs")
    return torch.from_numpy(padded)


def _load_tq_segment(segment: RecordedSegment, *, routing: bool, require_model_inputs: bool) -> RecordedTokenSequence:
    """Read only this row and its referenced fields. No path, ATIF or whole-episode lookup on the normal path."""
    import torch

    from cosmos_framework.posttrain.storage import StorageUri

    address = StorageUri.parse(segment.directory)
    if segment.failed:
        if routing:
            raise ValueError("Cannot replay a refused generation with no routing")
        source = tq_episode.load_failed_inputs(address)
        if source.trace["session_id"] != segment.session_id:
            raise ValueError("Unexpected TQ session")
        inp = source.failed_inputs[segment.last_request_id]
        prompt_len = len(inp["token_ids"])
        ids, mask, probs, recorded = _failed_recording(source, segment, inp["token_ids"])
        tokens = torch.tensor(ids, dtype=torch.long)
        selected = torch.tensor(mask, dtype=torch.bool)
        logprobs = torch.tensor([p if p is not None else 0.0 for p in probs], dtype=torch.float64)
        features, pieces = inp.get("features") or {}, []
        occurrences = inp.get("media") or []
    else:
        row = tq_episode.load_row(address, segment.session_id, segment.index, segment.sha256)
        if row.meta["segment_id"] != segment.segment_id or row.meta["requests"][-1] != segment.last_request_id:
            raise ValueError("Mismatched TQ segment")
        recorded = row.meta
        tokens, selected, logprobs = row.ids, row.mask, row.logprobs
        prompt_len = row.prompt_length
        features, pieces = row.features, recorded.get("routing") or []
        occurrences = row.media
    if len(tokens) != segment.tokens:
        raise ValueError("TQ segment length changed after admission")
    routed, media = tq_episode.training_inputs(
        address.namespace,
        segment.session_id,
        pieces if routing else [],
        features if require_model_inputs else {},
    )
    if routing and (routed is None or routed.ndim != 3 or len(routed) != len(tokens) - 1):
        raise ValueError("Incomplete TQ routing")
    if require_model_inputs:
        spans = (features.get("mm_placeholders") or {}).get("image", [])
        if len(spans) != len(media.get("image_grid_thw", ())):
            raise ValueError("TQ image placeholder count differs from the input")
        for span in spans:
            start, length = span["offset"], span["length"]
            if start < 0 or length <= 0 or start + length > prompt_len or selected[start : start + length].any():
                raise ValueError("Invalid TQ image placeholder")
    support = None
    if "sampling_support_ids" in recorded:
        support = _sampling_support(recorded["sampling_support_ids"], tokens, selected)
    if segment.excluded_spans:
        sampled = selected
        selected = sampled.clone()
        for start, length in segment.excluded_spans:
            if not 0 < start < start + length <= len(selected) or not selected[start : start + length].all():
                raise ValueError("Invalid excluded TQ action")
            selected[start : start + length] = False
        if support is not None:
            # Each support row belongs to one originally sampled position.
            support = support[selected[sampled]]
    if int(selected.sum()) != segment.trained_tokens:
        raise ValueError("TQ masked token count changed after admission")
    return RecordedTokenSequence(
        sampling_support_ids=support,
        token_ids=tokens,
        loss_mask=selected,
        logprobs=logprobs[selected].to(torch.float32),
        media=media,
        routing=routed,
        tq_image_input={"features": features, "media": occurrences},
    )


def load_segment(
    segment: RecordedSegment, *, routing: bool = False, require_model_inputs: bool = True
) -> RecordedTokenSequence:
    """Materialize the admitted file or immutable TQ row, optionally with recorded routing.

    Callers using ``require_model_inputs=False`` must reject multimodal traces.
    """
    import torch

    if is_storage_uri(segment.directory):
        return _load_tq_segment(segment, routing=routing, require_model_inputs=require_model_inputs)
    directory = Path(segment.directory)
    prepared = None
    prompt: list[int] | None = None
    if require_model_inputs or segment.failed:
        prepared = json.loads((directory / "requests" / segment.last_request_id / "input.json").read_text())
        prompt = prepared["token_ids"]
    routed = None
    if segment.failed:
        if routing:
            raise ValueError(f"{directory} refused request {segment.last_request_id} has no routing to replay")
        assert prompt is not None
        ids, mask, probs, recorded = _failed_recording(directory, segment, prompt)
    else:
        data = (directory / "segments" / f"{segment.index:06d}.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != segment.sha256:
            raise ValueError(f"{directory} segment {segment.index} changed after admission")
        recorded = json.loads(data)
        if recorded["segment_id"] != segment.segment_id or recorded["requests"][-1] != segment.last_request_id:
            raise ValueError(f"{directory} segment {segment.index} is not segment {segment.segment_id}")
        ids, mask, probs = recorded["token_ids"], recorded["loss_mask"], recorded.get("token_logprobs")
        if routing:
            from cosmos_framework.posttrain.integrations.framework_trainer.performance import phase

            with phase("r3_read"):
                routed = _load_routing(directory, recorded, len(ids))
    if len(ids) != segment.tokens or any(type(token) is not int or token < 0 for token in ids):
        raise ValueError(f"{directory} segment {segment.index}: invalid token IDs or token count")
    if len(mask) != len(ids) or any(type(value) is not int or value not in (0, 1) for value in mask):
        raise ValueError(f"{directory} segment {segment.index}: invalid loss mask")
    if prompt is not None:
        if not 0 < len(prompt) < len(ids) or ids[: len(prompt)] != prompt or not all(mask[len(prompt) :]):
            raise ValueError(
                f"{directory} segment {segment.index}: the last request's prompt is not the segment prefix"
            )
    media: dict[str, torch.Tensor] = {}
    if require_model_inputs:
        assert prepared is not None and prompt is not None
        features = prepared.get("features") or {}
        media = decode_media(processed_items(features, trajectory_reader(directory)))
        spans = (features.get("mm_placeholders") or {}).get("image", [])
        if len(spans) != len(media.get("image_grid_thw", ())):
            raise ValueError(
                f"{directory} segment {segment.index}: {len(spans)} image placeholders for the decoded images"
            )
        if any(
            span["offset"] + span["length"] > len(prompt) or any(mask[span["offset"] : span["offset"] + span["length"]])
            for span in spans
        ):
            raise ValueError(f"{directory} segment {segment.index}: an image placeholder leaves the prompt context")
    # CSR rows refer to sampled positions before root-agent exclusions.
    support = None
    if "sampling_support_ids" in recorded:
        support = _sampling_support(recorded["sampling_support_ids"], ids, mask)
        sampled = torch.tensor(mask, dtype=torch.bool)
    for start, length in segment.excluded_spans:
        stop = start + length
        if not 0 < start < stop <= len(mask) or not all(mask[start:stop]):
            raise ValueError(f"{directory} segment {segment.index}: excluded span {(start, length)} is not sampled")
        mask[start:stop] = [0] * length
    if sum(mask) != segment.trained_tokens:
        raise ValueError(f"{directory} segment {segment.index}: replay mask differs from admitted trained_tokens")
    if probs is None:
        if require_model_inputs:
            raise ValueError(f"{directory} segment {segment.index}: missing token_logprobs")
        kept_probs: list[float] = []
    else:
        raw_kept = [prob for prob, keep in zip(probs, mask, strict=True) if keep]
        if any(prob is None for prob in raw_kept):
            if require_model_inputs:
                raise ValueError(f"{directory} segment {segment.index}: missing sampled token logprob")
            kept_probs = []
        else:
            kept_probs = raw_kept
    if support is not None and segment.excluded_spans:
        support = support[torch.tensor(mask, dtype=torch.bool)[sampled]]
    return RecordedTokenSequence(
        sampling_support_ids=support,
        token_ids=torch.tensor(ids, dtype=torch.long),
        loss_mask=torch.tensor(mask, dtype=torch.bool),
        logprobs=torch.tensor(kept_probs, dtype=torch.float32),
        media=media,
        routing=routed,
    )


@dataclass(frozen=True)
class SFTSegment:
    """One pure ``messages`` + ``tools`` segment from a ``posttrain.agent-trace.sft.v1`` trajectory."""

    directory: str
    index: int
    sha256: str
    last_request_id: str
    session_id: str
    segment_id: str
    requests: tuple[str, ...]
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    output_tokens: int
    truncated: bool = False


@dataclass(frozen=True)
class SFTEpisode:
    """An admitted ``posttrain.agent-trace.sft.v1`` episode and its segments in creation order."""

    directory: str
    session_id: str
    segments: tuple[SFTSegment, ...]
    truncated: bool = False


def _sft_segment_has_unparsed_tool_args(messages: list[dict[str, Any]]) -> bool:
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for call in msg.get("tool_calls") or []:
            fn = call.get("function") if isinstance(call, dict) else None
            if not isinstance(fn, dict) or not isinstance(fn.get("arguments"), dict):
                return True
    return False


def read_sft_episode(
    directory: Path,
    *,
    sampling: SamplingContract | None = None,
    sft_root: Path | None = None,
) -> SFTEpisode:
    """Read one ``posttrain.agent-trace.sft.v1`` trajectory for pure messages+tools SFT."""
    if sft_root is None and directory.parent.name == "sft_trajectories":
        sft_root = collection_sft_root(directory.parent.parent)
    if any(
        path.is_symlink() for path in (directory.parent, directory, directory / "trace.json", directory / "segments")
    ):
        raise IneligibleEpisode("SFT paths must not contain symbolic links")
    trace = json.loads((directory / "trace.json").read_text())
    if trace.get("protocol") != SFT_TRACE_PROTOCOL:
        raise IneligibleEpisode(f"unsupported SFT trace protocol {trace.get('protocol')!r}")
    if trace.get("state") != "SEALED":
        raise IneligibleEpisode(f"session state {trace.get('state')!r} is not sealed")
    if not trace.get("segments"):
        raise IneligibleEpisode("the episode recorded no segments")
    records: dict[str, dict[str, Any]] = {}
    truncated = False
    for record in trace.get("requests") or []:
        if record.get("status") in RETRY_MARKERS:
            continue
        if record.get("status") not in ("completed", "failed"):
            raise IneligibleEpisode(f"request {record.get('request_id')} {record.get('status')}")
        if record.get("status") == "failed" and int(record.get("output_tokens", 0)) == 0:
            continue
        req_id = record["request_id"]
        records[req_id] = record
        if is_length_verdict(record.get("finish_reason")):
            truncated = True
        if sampling is not None:
            problems = sampling.violations(record.get("effective_sampling") or {})
            if record.get("effective_sampling") is None or problems:
                raise IneligibleEpisode(f"request {req_id} sampled off contract: {problems or 'unrecorded'}")

    names = sorted(path.name for path in (directory / "segments").glob("*.json"))
    if names != [f"{index:06d}.json" for index in range(len(trace["segments"]))]:
        raise IneligibleEpisode("segment files differ from the trace inventory")

    segments: list[SFTSegment] = []
    last = {r["segment_id"]: r for r in records.values() if r["status"] == "completed"}
    verified_images: dict[Path, int] = {}
    for index, segment_id in enumerate(trace["segments"]):
        seg_path = directory / "segments" / f"{index:06d}.json"
        if seg_path.is_symlink():
            raise IneligibleEpisode(f"SFT segment is a symbolic link: {seg_path}")
        raw_bytes = seg_path.read_bytes()
        seg = json.loads(raw_bytes)
        try:
            validate_sft_segment_payload(
                seg,
                str(seg_path),
                last_request=last.get(segment_id, {}),
                sft_root=sft_root,
                verified_images=verified_images,
            )
        except ValueError as err:
            raise IneligibleEpisode(str(err)) from err
        if seg["segment_id"] != segment_id:
            raise IneligibleEpisode(f"segment {index} does not hold segment {segment_id}")
        req_ids = tuple(str(r) for r in seg["requests"])
        if any(r not in records or records[r].get("status") != "completed" for r in req_ids):
            raise IneligibleEpisode(f"segment {index} references unknown or non-completed requests")
        if _sft_segment_has_unparsed_tool_args(seg["messages"]):
            raise IneligibleEpisode(f"segment {index}: incomplete or non-object tool arguments")
        out_tokens = sum(int(records[r].get("output_tokens", 0)) for r in req_ids)
        seg_trunc = any(is_length_verdict(records[r].get("finish_reason")) for r in req_ids)
        segments.append(
            SFTSegment(
                directory=str(directory),
                index=index,
                sha256=hashlib.sha256(raw_bytes).hexdigest(),
                last_request_id=req_ids[-1],
                session_id=trace["session_id"],
                segment_id=segment_id,
                requests=req_ids,
                messages=seg["messages"],
                tools=seg["tools"],
                output_tokens=out_tokens,
                truncated=seg_trunc,
            )
        )
    if sum(s.output_tokens for s in segments) <= 0:
        raise EmptyEpisode("the episode sampled no tokens")
    return SFTEpisode(
        directory=str(directory), session_id=trace["session_id"], segments=tuple(segments), truncated=truncated
    )


def root_sft_segments(episode: SFTEpisode) -> tuple[SFTSegment, ...]:
    """Return the root-agent segments of ``episode`` under the same attribution contract as ``episode_actions``."""
    directory = Path(episode.directory)
    trace = json.loads((directory / "trace.json").read_text())
    records = {record["request_id"]: record for record in trace["requests"]}
    lineage = [records[req_id] for seg in episode.segments for req_id in seg.requests]
    main_by_request = _main_by_request(trace, lineage)
    kept_segments: list[SFTSegment] = []
    for seg in episode.segments:
        flags = [main_by_request[req_id] for req_id in seg.requests]
        if any(flags) and not all(flags):
            raise IneligibleEpisode(
                f"segment {seg.index} mixes root and subagent turns; message-level SFT cannot split it"
            )
        if all(flags) and seg.output_tokens > 0:
            kept_segments.append(seg)

    if not kept_segments:
        raise EmptyEpisode("the root agent's chain sampled no tokens")
    return tuple(kept_segments)
