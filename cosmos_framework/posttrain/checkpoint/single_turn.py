# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Resumable single-turn GRPO async prompt-stream state, bound to a committed checkpoint's source cursor."""

from __future__ import annotations

import hashlib
import io
from typing import TYPE_CHECKING, Any

from cosmos_framework.posttrain.schema import ObsBundle, Trajectory
from cosmos_framework.posttrain.utils.batch_stats import RewardBatchStats

if TYPE_CHECKING:
    from cosmos_framework.posttrain.config.rl import GRPOConfig, RolloutConfig

PENDING_BATCH = "grpo_pending_batch"
STREAM_SCHEMA_VERSION = 4


def check_restored_cursor(saved: dict[str, Any], live: dict[str, Any] | None) -> None:
    """Compare the traversal and prompt-ID clocks of every restored source replica."""
    from cosmos_framework.posttrain.checkpoint.data import unpack_replica_states

    def position(state: dict[str, Any]) -> dict[str, Any]:
        cursor = state.get("cursor")
        if isinstance(cursor, dict) and "dataset_state" in cursor:
            return state | {"cursor": cursor | {"dataset_state": cursor["dataset_state"] is not None}}
        return state

    expected, restored = unpack_replica_states(saved), unpack_replica_states(live)
    if len(expected) != len(restored):
        raise ValueError("pending GRPO batch differs from the restored source replica count")
    for before, after in zip(expected, restored, strict=True):
        if position(before) != position(after):
            raise ValueError("pending GRPO batch does not match the restored prompt source cursors")


def reservation_settings(
    rl: GRPOConfig,
    rollout: RolloutConfig,
    *,
    replicas: int,
    prompts_per_replica: int,
    packer_identity: str | None = None,
) -> dict[str, Any]:
    """Fingerprint sampling and scoring settings used for both saving and restoring async prompt groups."""
    from cosmos_framework.posttrain.algorithm.reward import resolve_reward_provider_catalog
    from cosmos_framework.posttrain.config.build import rollout_records_routing, rollout_topk_logprobs

    catalog_name = str(rl.reward_provider_catalog)
    spec = resolve_reward_provider_catalog(catalog_name).spec(str(rl.reward))
    evidence: dict[str, Any] = {}
    if packer_identity is not None:
        evidence["packer_semantics_sha256"] = packer_identity
    if width := rollout_topk_logprobs(rl):
        evidence["sampler_top_k"] = width
    if rollout_records_routing(rl):
        evidence["record_routed_experts"] = True
    return {
        "group": int(rl.group_size),
        "replicas": replicas,
        "prompts_per_replica": prompts_per_replica,
        "reward_identity": {
            "provider": str(rl.reward),
            "catalog": catalog_name,
            "revision": spec.revision,
            "identity_hash": spec.identity_hash,
            "prefix_filter": rl.min_filter_prefix_tokens,
            "unbiased_advantage": rl.unbiased_advantage,
        },
        "sampling_identity": {
            **evidence,
            "model": rollout.name_or_path,
            "revision": rollout.revision,
            "max_model_len": rollout.max_model_len,
            "max_tokens": rollout.max_tokens,
            "temperature": rollout.temperature,
            "top_p": rollout.top_p,
            "top_k": rollout.top_k,
            "repetition_penalty": rollout.repetition_penalty,
            "seed": rollout.seed,
        },
    }


def _validate_scored_group(rows: list[Trajectory], report: RewardBatchStats, *, group: int) -> None:
    from cosmos_framework.posttrain.comm.codec import collect_bulk_refs
    from cosmos_framework.posttrain.roles.rollout.base import group_ids_for_prompt

    if len(rows) != group or report.trajectories != group or report.groups != 1:
        raise ValueError("incomplete prompt group in checkpointed single-turn stream")
    if collect_bulk_refs(rows):
        raise ValueError("checkpointed single-turn stream rows contain live bulk references")
    group_id, expected_ids = group_ids_for_prompt(rows[0].transitions[0].obs, group)
    if [row.id for row in rows] != expected_ids:
        raise ValueError("invalid sibling order in checkpointed single-turn stream")
    for row in rows:
        (transition,) = row.transitions
        if (
            row.group_id != group_id
            or transition.obs.id != group_id
            or transition.action is None
            or transition.recorded is not None
            or transition.reward is None
            or transition.advantage is None
        ):
            raise ValueError(f"{row.id}: checkpoint requires a fully materialized, scored single-turn trajectory")


def pack_stream_shard(
    ready_groups: dict[str, tuple[list[Trajectory], RewardBatchStats, int, int]],
    inflight_obs: dict[str, ObsBundle],
    *,
    replica: int,
    group: int,
) -> tuple[str, bytes]:
    """Serialize one replica's ready scored prompt groups and in-flight prompt observations."""
    import torch
    from ray import cloudpickle

    from cosmos_framework.posttrain.comm.codec import collect_bulk_refs

    for _gid, (rows, report, oldest, newest) in ready_groups.items():
        if type(oldest) is not int or type(newest) is not int or oldest < 0 or newest < oldest:
            raise ValueError(f"invalid version range ({oldest!r}, {newest!r}) in checkpointed single-turn stream")
        _validate_scored_group(rows, report, group=group)
    if collect_bulk_refs(inflight_obs):
        raise ValueError("checkpointed single-turn in-flight observations contain live bulk references")
    buf = io.BytesIO()
    torch.save(
        {
            "schema_version": STREAM_SCHEMA_VERSION,
            "replica": replica,
            "ready": ready_groups,
            "inflight_obs": inflight_obs,
        },
        buf,
        pickle_module=cloudpickle,
    )
    payload = buf.getvalue()
    return hashlib.sha256(payload).hexdigest(), payload


def unpack_stream_shard(
    shard: tuple[str, bytes], *, replica: int
) -> tuple[dict[str, tuple[list[Trajectory], RewardBatchStats, int, int]], dict[str, ObsBundle]]:
    """Restore one replica's ready scored prompt groups and in-flight prompt observations."""
    import torch

    digest, payload = shard
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("checkpointed single-turn stream shard checksum differs")
    state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
    if state.get("schema_version") != STREAM_SCHEMA_VERSION or state.get("replica") != replica:
        raise ValueError("invalid schema version or replica in checkpointed single-turn stream shard")
    ready = state.get("ready")
    inflight = state.get("inflight_obs")
    if not isinstance(ready, dict) or not isinstance(inflight, dict):
        raise ValueError("corrupted checkpointed single-turn stream shard payload")
    return ready, inflight
