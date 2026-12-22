# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Restore online prompt traversal from the same checkpoint generation as the policy."""

from __future__ import annotations

from typing import Any

from cosmos_framework.posttrain.checkpoint.data import require_saved_data, unpack_replica_states
from cosmos_framework.posttrain.utils.dist import rank_identical, run_rank_converged
from cosmos_framework.posttrain.utils.log import info0, logger


def prepare_prompt_continuation(env: Any, config: Any, rl: Any, shard: dict[str, int]) -> None:
    """Qualify a worker-local source before rollout construction, then restore its own shard."""
    mode = str(rl.data.cursor_resume)
    if mode == "off":
        logger.warning("prompt cursor persistence is off; source continuation is non-exact")
        return
    supported = run_rank_converged(lambda: env.state_dict() is not None, "prompt source cursor capability")
    supported = rank_identical(supported, "prompt source cursor capability")
    if not supported:
        if mode == "strict":
            raise RuntimeError("strict prompt continuation requires a checkpointable source")
        logger.warning("prompt source has no supported cursor; source continuation is non-exact")
        return
    if config is None:
        return
    from cosmos_framework.posttrain.control.checkpointing import CheckpointLifecycle

    lifecycle = CheckpointLifecycle.from_config(config, rl)
    checkpoint = lifecycle.resume_checkpoint
    if checkpoint is None:
        return
    index, count = shard.get("shard_index", 0), shard.get("shard_count", 1)

    def restore() -> None:
        trainer_state = lifecycle.manager.load_component(checkpoint, "trainer") or {}
        require_saved_data(lifecycle.manager, checkpoint, trainer_state)
        component = lifecycle.manager.load_component(checkpoint, "data")
        if component is None:
            if mode == "strict":
                raise RuntimeError("strict prompt continuation requires checkpoint data state")
            logger.warning("checkpoint has no saved prompt cursor; source restarts non-exactly")
            return
        ordered = unpack_replica_states(component)
        if len(ordered) != count:
            if mode == "strict":
                raise RuntimeError(f"checkpoint has {len(ordered)} data replicas; current source has {count}")
            logger.warning("data-replica topology changed; prompt source restarts non-exactly")
            return
        try:
            restored = env.load_state_dict(ordered[index])
        except ValueError as error:
            raise ValueError(
                f"{error}; the checkpointed prompt cursor does not match this run's prompt source. "
                "Restore the original data, or set rl.data.cursor_resume=off to restart the source deliberately"
            ) from error
        if not restored:
            raise RuntimeError("checkpointable prompt source declined its restored cursor")
        info0(f"restored prompt cursor for data replica {index}/{count} from {checkpoint}")

    _, provenance = lifecycle.manager.load_checkpoint(
        checkpoint, lambda: run_rank_converged(restore, "prompt cursor restore")
    )
    if provenance is not None:
        env.set_loaded_checkpoint_provenance(provenance)
