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

"""Checkpointed emitted/physical cursors for recipe-global packing.

Track delivered packs separately from skipped physical occurrences.
On resume workers before the delivery rotation emit one throwaway placeholder,
not a replayed historical sample (whose transient media failure may have changed).
The rank parent discards these placeholders before batching or model preparation.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from cosmos_framework.datasets.generator.lance.deterministic_pack_preprocessing import (
    align_default_system_prompt_stage,
)
from cosmos_framework.datasets.generator.lance.offline_pack_rollout import (
    canonical_json_sha256,
    canonicalize_rollout_value,
    model_preprocessing_artifacts,
)

RESUME_FORMAT = "lance_vlm_schedule_v2"
RESUME_KEY = "_lance_vlm_resume_state"
RESUME_ENV_PREFIX = "LANCE_VLM_RESUME_STATE_WORKER_"


def pack_resume_fingerprint(
    *,
    artifact_id: str,
    source: str,
    ordering_mode: str,
    ordering_seed: int,
    sampling_seed: int,
    packs_per_batch: int,
    rank: int,
    world_size: int,
    num_workers: int,
) -> str:
    return canonical_json_sha256(
        {
            "kind": "global_pack_cursor_v1",
            "artifact_id": artifact_id,
            "source": source,
            "ordering_mode": ordering_mode,
            "ordering_seed": ordering_seed,
            "sampling_seed": sampling_seed,
            "packs_per_batch": packs_per_batch,
            "rank": rank,
            "world_size": world_size,
            "num_workers": num_workers,
        }
    )


def _runtime_processor_artifacts(
    config: Any, *, _checked_models: dict[str, dict[str, Any]] | None = None
) -> dict[str, str]:
    """Bind opted-in local processors to their current non-weight file contents."""
    artifacts: dict[str, str] = {}

    def visit(value: Any) -> None:
        if isinstance(value, list):
            for item in value:
                visit(item)
        elif isinstance(value, Mapping):
            target = value.get("_target_")
            factories = (
                "cosmos_framework.data.reasoner.processors.factory.build_processor",
                "cosmos_framework.data.reasoner.processors.factory.build_processor_lazy",
            )
            if any(target == name or target == {"python_callable": name} for name in factories):
                path = value.get("tokenizer_type")
                if value.get("repository") is not None or not isinstance(path, str) or not Path(path).is_absolute():
                    raise ValueError("Augmentor mismatch opt-in requires an absolute local processor directory.")
                if path not in artifacts:
                    # The configured path is already part of the cursor identity; resolved
                    # mount aliases may differ between the submission host and container.
                    if _checked_models is None:
                        evidence = model_preprocessing_artifacts(path)
                    else:
                        if path not in _checked_models:
                            _checked_models[path] = model_preprocessing_artifacts(path)
                        evidence = _checked_models[path]
                    artifacts[path] = evidence["combined_sha256"]
            for item in value.values():
                visit(item)

    visit(canonicalize_rollout_value(config))
    return artifacts


def runtime_pack_artifact_identity(
    artifact_id: str,
    augmentor_config: Any,
    *,
    allow_augmentor_mismatch: bool = False,
    allow_length_mismatch: bool = False,
    _processor_artifacts: Mapping[str, str] | None = None,
) -> str:
    """Preserve strict cursors; bind opt-in cursors to policies and actual preprocessing."""
    if not allow_augmentor_mismatch and not allow_length_mismatch:
        return artifact_id
    # Keep the pre-stage cursor identity for the equivalent default prompt policy.
    augmentor_config = align_default_system_prompt_stage(augmentor_config)
    return canonical_json_sha256(
        {
            "artifact_id": artifact_id,
            "allow_augmentor_mismatch": allow_augmentor_mismatch,
            "allow_length_mismatch": allow_length_mismatch,
            "augmentor_config": augmentor_config,
            "augmentor_order": list(augmentor_config),
            "runtime_processor_artifacts": (
                (
                    _runtime_processor_artifacts(augmentor_config)
                    if _processor_artifacts is None
                    else _processor_artifacts
                )
                if allow_augmentor_mismatch
                else {}
            ),
        }
    )


def pack_cursor_fingerprint_matches(saved: object, fingerprint: str, strict_fingerprint: str | None = None) -> bool:
    """Accept current identity or a validated strict-to-opt-in cursor migration.

    Callers derive the strict identity from the same artifact, order and topology.
    It is not an alternative runtime identity: opted-in runtime changes still fail.
    """
    return saved == fingerprint or (strict_fingerprint is not None and saved == strict_fingerprint)


def restore_pack_worker_cursor(
    environment: Mapping[str, str],
    *,
    pack_offset: int,
    worker_id: int,
    num_workers: int,
    fingerprint: str,
    source: str,
    strict_fingerprint: str | None = None,
) -> tuple[int, int, bool]:
    """Return emitted count, physical cursor and whether to discard one slot.

    Inspect every delivered worker record before any scanner/augmentor access.
    During the first worker round, an unvisited worker starts at zero. Never infer
    a missing delivered cursor or silently replace its identity with iteration.
    """
    if type(pack_offset) is not int or pack_offset < 0 or not 0 <= worker_id < num_workers:
        raise ValueError("Invalid pack resume position.")
    present = [f"{RESUME_ENV_PREFIX}{worker}" in environment for worker in range(num_workers)]
    if pack_offset == 0:
        if any(present):
            raise ValueError("Packed cursor checkpoint present at iteration zero; refusing accidental restart.")
        return 0, 0, False
    rounds, prefix = divmod(pack_offset, num_workers)
    if any(not present[worker] and (rounds or worker < prefix) for worker in range(num_workers)):
        raise ValueError(
            "Packed resume requires checkpointed cursors for every delivered worker; iteration alone is unsafe."
        )
    selected = None
    for worker in range(num_workers):
        if not present[worker]:
            if worker == worker_id:
                selected = (0, 0, False)
            continue
        pair = json.loads(environment[f"{RESUME_ENV_PREFIX}{worker}"])
        current = pair.get("current") if isinstance(pair, dict) else None
        if not isinstance(current, dict) or current.get("format") != RESUME_FORMAT:
            raise ValueError("Invalid worker cursor checkpoint format.")
        if type(current.get("worker_id")) is not int or current["worker_id"] != worker:
            raise ValueError("Packed cursor worker identity mismatch.")
        # Only the same artifact/order/topology strict identity may migrate to opt-in.
        if not pack_cursor_fingerprint_matches(current.get("fingerprint"), fingerprint, strict_fingerprint):
            raise ValueError("Packed cursor runtime/catalog/topology identity changed.")
        draws = current.get("draw_count")
        if type(draws) is not int or draws != rounds + int(worker < prefix):
            raise ValueError("Packed cursor draw count does not match the trainer pack offset.")
        cursors = current.get("source_cursors")
        if not isinstance(cursors, dict) or set(cursors) != {source}:
            raise ValueError("Packed cursor source identity mismatch.")
        cursor = cursors[source]
        if type(cursor) is not int or cursor < draws:
            raise ValueError("Invalid physical occurrence cursor.")
        # Older offline checkpoints omit this field; complete offline packs never retain a pool.
        if current.get("pool", []) != []:
            raise ValueError("Packed checkpoints must not contain a dynamic packing pool.")
        if worker == worker_id:
            selected = (draws, cursor, worker < prefix)
    assert selected is not None
    return selected


def pack_worker_update(
    *,
    worker_id: int,
    draw_count: int,
    fingerprint: str,
    source: str,
    cursor: int,
    strict_fingerprint: str | None = None,
) -> dict[str, Any]:
    return {
        # The loader validates migration before emitting; the callback consumes this
        # transition identity without persisting it in the new checkpoint state.
        **(
            {"strict_fingerprint": strict_fingerprint}
            if strict_fingerprint != fingerprint and strict_fingerprint
            else {}
        ),
        "format": RESUME_FORMAT,
        "worker_id": worker_id,
        "draw_count": draw_count,
        "fingerprint": fingerprint,
        "source_cursors": {source: cursor},
        "source_drops": {},
        # Offline packs are complete samples; the shared callback still requires an explicit pool.
        "pool": [],
    }
