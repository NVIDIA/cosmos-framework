# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Checkpoint the Lance Action sampler cursor."""

from __future__ import annotations

import copy
import threading
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import torch

from cosmos_framework.callbacks.base import Callback
from cosmos_framework.runtime.logging import log

if TYPE_CHECKING:
    from cosmos_framework.trainer.pipelines.base import PipelineBase
from cosmos_framework.datasets.generator.joint_dataloader import ACTION_SAMPLER_DROPPED_DRAW_COUNT_KEY

_STATE_FORMAT_VERSION: int = 2
_STATE_KIND: str = "lance_action_sampler"
_LOADED_LANCE_ACTION_SAMPLER_STATE: dict[str, Any] | None = None
_ACCEPTED_LANCE_ACTION_SAMPLER_STATE: dict[str, Any] | None = None
_CURRENT_LANCE_ACTION_SAMPLER_IDENTITY: dict[str, Any] | None = None
# A hybrid loader may start the Action loader on a background thread. Its hand-over from the
# loaded to the accepted state and a checkpoint's read of both hold this lock, so the
# checkpoint never sees the state between the two.
_RESUME_STATE_LOCK: threading.Lock = threading.Lock()


def _as_list(value: Any) -> list[Any]:
    """Convert scalar/list/tensor batch metadata into a Python list."""
    if isinstance(value, torch.Tensor):
        tensor_value = value.detach().cpu()  # [N] or []
        raw_value = tensor_value.tolist()
        return raw_value if isinstance(raw_value, list) else [raw_value]
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _single_observed_value(data_batch: Mapping[str, Any], key: str) -> Any | None:
    """Return a unique metadata value from a packed batch, or raise if mixed."""
    if key not in data_batch:
        return None
    values = [value for value in _as_list(data_batch[key]) if value is not None]
    if not values:
        return None
    first_value = values[0]
    if any(value != first_value for value in values[1:]):
        raise ValueError(f"Lance Action sampler metadata {key!r} has multiple values in one batch: {values}.")
    return first_value


def stash_lance_action_sampler_resume_state(state_dict: Mapping[str, Any]) -> None:
    """Store loaded Lance Action sampler state until the dataloader first iterates."""
    global _ACCEPTED_LANCE_ACTION_SAMPLER_STATE, _LOADED_LANCE_ACTION_SAMPLER_STATE
    _LOADED_LANCE_ACTION_SAMPLER_STATE = dict(state_dict)
    _ACCEPTED_LANCE_ACTION_SAMPLER_STATE = None


def consume_lance_action_sampler_resume_state() -> dict[str, Any] | None:
    """Return and clear the loaded Lance Action sampler state."""
    global _LOADED_LANCE_ACTION_SAMPLER_STATE
    state_dict = _LOADED_LANCE_ACTION_SAMPLER_STATE
    _LOADED_LANCE_ACTION_SAMPLER_STATE = None
    return state_dict


def stash_accepted_lance_action_sampler_resume_state(state_dict: Mapping[str, Any]) -> None:
    """Store a validated Lance Action sampler state for callback cursor adoption."""
    global _ACCEPTED_LANCE_ACTION_SAMPLER_STATE
    _ACCEPTED_LANCE_ACTION_SAMPLER_STATE = dict(state_dict)


def accept_lance_action_sampler_resume_state(load_state_dict: Callable[[dict[str, Any]], bool]) -> None:
    """Consume the loaded state and stash it for cursor adoption if ``load_state_dict`` accepts it.

    Holds the lock that ``LanceActionSamplerStateCallback.state_dict`` takes, so a
    checkpoint saved from another thread meanwhile keeps the pending state. The
    loaded state is consumed only once ``load_state_dict`` returns, either accepting
    it or falling back to random sampling. If it raises, the state stays pending: on
    a background startup thread the error reaches training only at a later fetch,
    and a checkpoint saved before then must still carry the cursor.
    """
    with _RESUME_STATE_LOCK:
        state_dict = _LOADED_LANCE_ACTION_SAMPLER_STATE
        if state_dict is None:
            return
        accepted = load_state_dict(state_dict)
        consume_lance_action_sampler_resume_state()
        if accepted:
            stash_accepted_lance_action_sampler_resume_state(state_dict)


def stash_current_lance_action_sampler_identity_state(state_dict: Mapping[str, Any]) -> None:
    """Store current Lance Action sampler identity details for checkpoint saving."""
    global _CURRENT_LANCE_ACTION_SAMPLER_IDENTITY
    _CURRENT_LANCE_ACTION_SAMPLER_IDENTITY = dict(state_dict)


def current_lance_action_sampler_identity_state() -> dict[str, Any] | None:
    """Return the current Lance Action sampler identity details."""
    if _CURRENT_LANCE_ACTION_SAMPLER_IDENTITY is None:
        return None
    return dict(_CURRENT_LANCE_ACTION_SAMPLER_IDENTITY)


def consume_accepted_lance_action_sampler_resume_state() -> dict[str, Any] | None:
    """Return and clear the validated Lance Action sampler state."""
    global _ACCEPTED_LANCE_ACTION_SAMPLER_STATE
    state_dict = _ACCEPTED_LANCE_ACTION_SAMPLER_STATE
    _ACCEPTED_LANCE_ACTION_SAMPLER_STATE = None
    return state_dict


def clear_lance_action_sampler_resume_state() -> None:
    """Clear pending and accepted process-local Lance Action sampler state."""
    global _ACCEPTED_LANCE_ACTION_SAMPLER_STATE, _LOADED_LANCE_ACTION_SAMPLER_STATE
    global _CURRENT_LANCE_ACTION_SAMPLER_IDENTITY
    _LOADED_LANCE_ACTION_SAMPLER_STATE = None
    _ACCEPTED_LANCE_ACTION_SAMPLER_STATE = None
    _CURRENT_LANCE_ACTION_SAMPLER_IDENTITY = None


class LanceActionSamplerStateCallback(Callback):
    """Save/load the rank-local Lance Action sampler cursor."""

    checkpoint_component: str = "dataloader"
    dataloader_state_key: str = _STATE_KIND

    def __init__(self, enabled: bool = False) -> None:
        super().__init__()
        self.enabled: bool = bool(enabled)
        self.config: Any = None
        self.trainer: Any = None
        self._next_draw_count: int | None = None
        self._consumed_draw_counts_after_cursor: set[int] = set()
        self._last_observed_identity: dict[str, Any] = {}

    def has_checkpoint_state(self) -> bool:
        """Return whether this callback should participate in checkpointing."""
        return self.enabled

    @staticmethod
    def _context_parallel_size(model: PipelineBase) -> int:
        """Return the model CP size, or 1 when context parallelism is disabled."""
        parallel_dims = getattr(model, "parallel_dims", None)
        if parallel_dims is None or not getattr(parallel_dims, "cp_enabled", False):
            return 1
        return int(parallel_dims.cp_mesh.size())

    def _grad_accum_iter(self) -> int:
        """Return optimizer-step gradient accumulation, in consumed data microsteps."""
        return max(1, int(getattr(self.config.trainer, "grad_accum_iter", 1)))

    def _cp_window_offset_for_iteration(self, iteration: int, cp_size: int) -> int:
        """Return the CP data-window offset after an optimizer iteration completes."""
        return (int(iteration) * self._grad_accum_iter()) % cp_size

    def _require_cp_boundary_iteration(self, *, name: str, iteration: int, cp_size: int, fix_hint: str) -> None:
        """Raise if an optimizer iteration is not at a CP raw-batch boundary."""
        cp_window_offset = self._cp_window_offset_for_iteration(iteration, cp_size)
        if cp_window_offset == 0:
            return
        raise ValueError(
            "Lance Action sampler checkpoint resume with context parallelism requires "
            f"{name} to land at a CP data-window boundary. "
            f"{name}={iteration}, trainer.grad_accum_iter={self._grad_accum_iter()}, "
            f"context_parallel_size={cp_size} leaves window offset {cp_window_offset}/{cp_size}. "
            f"{fix_hint} or disable trainer.callbacks.lance_action_sampler_state.enabled."
        )

    def on_train_start(self, model: PipelineBase, iteration: int = 0) -> None:
        """Fail early when configured checkpoint saves cannot align with CP raw-batch windows."""
        if not self.enabled:
            return
        cp_size = self._context_parallel_size(model)
        if cp_size <= 1:
            return

        self._require_cp_boundary_iteration(
            name="checkpoint iteration",
            iteration=iteration,
            cp_size=cp_size,
            fix_hint="Resume from an aligned checkpoint",
        )

        save_iter = int(self.config.checkpoint.save_iter)
        if save_iter <= 0:
            raise ValueError(f"checkpoint.save_iter must be positive, got {save_iter}.")
        self._require_cp_boundary_iteration(
            name="checkpoint.save_iter",
            iteration=save_iter,
            cp_size=cp_size,
            fix_hint="Adjust checkpoint.save_iter/trainer.grad_accum_iter",
        )

        max_iter = int(self.config.trainer.max_iter)
        if max_iter % save_iter == 0:
            return
        self._require_cp_boundary_iteration(
            name="trainer.max_iter",
            iteration=max_iter,
            cp_size=cp_size,
            fix_hint="Adjust trainer.max_iter or checkpoint.save_iter",
        )

    def on_save_checkpoint_start(self, model: PipelineBase, iteration: int = 0) -> None:
        """Require every Lance sampler checkpoint to align with CP raw-batch windows."""
        if not self.enabled:
            return
        cp_size = self._context_parallel_size(model)
        if cp_size <= 1:
            return

        trainer = getattr(self, "trainer", None)
        cp_data_window = getattr(trainer, "_cp_data_window", None)
        if cp_data_window is None:
            raise RuntimeError(
                "Lance Action sampler checkpoint resume with context parallelism requires "
                "ImaginaireTrainer._cp_data_window to validate checkpoint boundaries."
            )

        cp_window_offset = int(getattr(cp_data_window, "offset", 0))
        if cp_window_offset == 0:
            return
        raise ValueError(
            "Lance Action sampler checkpoint resume with context parallelism requires "
            f"checkpoint saves to happen at CP data-window boundaries, but iteration {iteration} is at "
            f"window offset {cp_window_offset}/{cp_size}. The cached raw batch for an unfinished CP window is not saved. "
            "Save at a CP boundary or disable trainer.callbacks.lance_action_sampler_state.enabled."
        )

    def _adopt_accepted_resume_state_if_needed(self) -> None:
        """Initialize callback cursor from dataloader-validated resume state."""
        if self._next_draw_count is not None:
            return
        state_dict = consume_accepted_lance_action_sampler_resume_state()
        if state_dict is None:
            return

        self._next_draw_count = int(state_dict["next_draw_count"])
        self._consumed_draw_counts_after_cursor = {
            int(draw_count) for draw_count in state_dict.get("consumed_draw_counts_after_cursor", [])
        }
        self._last_observed_identity = {
            key: state_dict[key]
            for key in (
                "rank_group",
                "rank",
                "world_size",
                "rank_group_rank_start",
                "rank_group_rank_end",
                "rank_group_members",
                "rank_group_fingerprint",
                "sampler_seed",
            )
            if key in state_dict
        }
        if "rank_group_fingerprint_inputs" in state_dict:
            self._last_observed_identity["rank_group_fingerprint_inputs"] = state_dict["rank_group_fingerprint_inputs"]
        log.info(
            f"Adopted validated Lance Action sampler cursor: rank_group={state_dict.get('rank_group')!r} "
            f"rank={state_dict.get('rank')}/{state_dict.get('world_size')} "
            f"next_draw_count={state_dict.get('next_draw_count')}",
            rank0_only=False,
        )

    @staticmethod
    def _draw_counts_from_batch(data_batch: Mapping[str, Any]) -> list[int]:
        """Return trained and permanently dropped Lance sampler draw counts."""
        draw_counts: list[int] = []
        for key in ("action_sampler_draw_count", ACTION_SAMPLER_DROPPED_DRAW_COUNT_KEY):
            if key in data_batch:
                # Aligned mixed batches have None for samples from other sources.
                draw_counts.extend(int(value) for value in _as_list(data_batch[key]) if value is not None)
        return draw_counts

    def _update_state_from_batch(self, data_batch: Mapping[str, Any]) -> None:
        """Advance the consumed cursor from trained and permanently dropped samples."""
        draw_counts = self._draw_counts_from_batch(data_batch)
        if not draw_counts:
            return
        self._adopt_accepted_resume_state_if_needed()
        if self._next_draw_count is None:
            self._next_draw_count = 0
        for draw_count in draw_counts:
            if draw_count >= self._next_draw_count:
                self._consumed_draw_counts_after_cursor.add(draw_count)
        while self._next_draw_count in self._consumed_draw_counts_after_cursor:
            self._consumed_draw_counts_after_cursor.remove(self._next_draw_count)
            self._next_draw_count += 1

        observed_identity: dict[str, Any] = {}
        for source_key, state_key in (
            ("action_sampler_rank_group", "rank_group"),
            ("action_sampler_rank", "rank"),
            ("action_sampler_world_size", "world_size"),
            ("action_sampler_rank_group_rank_start", "rank_group_rank_start"),
            ("action_sampler_rank_group_rank_end", "rank_group_rank_end"),
            ("action_sampler_rank_group_members", "rank_group_members"),
            ("action_sampler_rank_group_fingerprint", "rank_group_fingerprint"),
            ("action_sampler_seed", "sampler_seed"),
        ):
            value = _single_observed_value(data_batch, source_key)
            if value is not None:
                observed_identity[state_key] = value
        # A batch can contain dropped Action draws but no accepted Action samples.
        # Keep the previous identity, or use the loader registration on the first such batch.
        if observed_identity:
            self._last_observed_identity = observed_identity
        elif not self._last_observed_identity:
            self._last_observed_identity = current_lance_action_sampler_identity_state() or {}

    def on_training_step_batch_end(
        self,
        model: PipelineBase,
        data_batch: dict[str, torch.Tensor],
        output_batch: dict[str, torch.Tensor],
        loss: torch.Tensor,
        iteration: int = 0,
    ) -> None:
        if not self.enabled:
            return
        self._update_state_from_batch(data_batch)

    def state_dict(self) -> dict[str, Any]:
        """Return the checkpoint payload for this rank."""
        if not self.enabled:
            return {}
        with _RESUME_STATE_LOCK:
            self._adopt_accepted_resume_state_if_needed()
            if self._next_draw_count is None:
                # A selectively started Action child may not have been visited yet.
                # Preserve the pending payload without adopting its cursor. The loader
                # still validates identity/topology when it starts; a random fallback
                # consumes and clears this stash, so an incompatible cursor cannot
                # reappear. A strict rejection raises and keeps it, so the checkpoint
                # it may still reach saves the loaded cursor, not an empty state.
                if _LOADED_LANCE_ACTION_SAMPLER_STATE is not None:
                    return {self.dataloader_state_key: copy.deepcopy(_LOADED_LANCE_ACTION_SAMPLER_STATE)}
                return {}

        required_identity_keys = (
            "rank_group",
            "rank",
            "world_size",
            "rank_group_rank_start",
            "rank_group_rank_end",
            "rank_group_members",
            "rank_group_fingerprint",
            "sampler_seed",
        )
        missing_keys = [key for key in required_identity_keys if key not in self._last_observed_identity]
        if missing_keys:
            raise ValueError(
                f"Cannot save Lance Action sampler state because batch metadata is incomplete: missing {missing_keys}."
            )

        state = dict(self._last_observed_identity)
        current_identity = current_lance_action_sampler_identity_state()
        if current_identity is not None and all(
            state.get(key) == current_identity.get(key) for key in required_identity_keys
        ):
            if "rank_group_fingerprint_inputs" in current_identity:
                state["rank_group_fingerprint_inputs"] = current_identity["rank_group_fingerprint_inputs"]
        state.update(
            {
                "format_version": _STATE_FORMAT_VERSION,
                "kind": _STATE_KIND,
                "next_draw_count": self._next_draw_count,
                "consumed_draw_counts_after_cursor": sorted(self._consumed_draw_counts_after_cursor),
            }
        )
        log.info(
            f"Saved Lance Action sampler cursor: rank_group={state['rank_group']!r} "
            f"rank={state['rank']}/{state['world_size']} next_draw_count={state['next_draw_count']}",
            rank0_only=False,
        )
        return {self.dataloader_state_key: state}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore the checkpointed sampler cursor before workers start."""
        if not self.enabled:
            return
        if not state_dict:
            clear_lance_action_sampler_resume_state()
            log.info("No Lance Action sampler state found in checkpoint.", rank0_only=False)
            return
        if self.dataloader_state_key in state_dict:
            component_state = state_dict[self.dataloader_state_key]
            if not isinstance(component_state, dict):
                clear_lance_action_sampler_resume_state()
                raise TypeError(
                    f"Lance Action sampler checkpoint component {self.dataloader_state_key!r} must be a dict, "
                    f"got {type(component_state).__name__}."
                )
            state_dict = component_state
        if state_dict.get("kind") != _STATE_KIND:
            clear_lance_action_sampler_resume_state()
            log.info(
                "Dataloader checkpoint payload is not Lance Action sampler state; "
                f"kind={state_dict.get('kind')!r}. Skipping Lance Action sampler resume.",
                rank0_only=False,
            )
            return
        format_version = int(state_dict.get("format_version", -1))
        if format_version != _STATE_FORMAT_VERSION:
            clear_lance_action_sampler_resume_state()
            raise ValueError(
                "Unsupported Lance Action sampler state format: "
                f"expected {_STATE_FORMAT_VERSION}, got {format_version}."
            )

        stash_lance_action_sampler_resume_state(state_dict)
        log.info(
            f"Stashed Lance Action sampler cursor for dataloader validation: "
            f"rank_group={state_dict.get('rank_group')!r} "
            f"rank={state_dict.get('rank')}/{state_dict.get('world_size')} "
            f"next_draw_count={state_dict.get('next_draw_count')}",
            rank0_only=False,
        )
