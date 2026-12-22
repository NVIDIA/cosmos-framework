# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""The half of a vLLM-Omni-served policy that is the same for π0.5 and GR00T-N1.7.

Both models already have a serving body behind one contract --
``roles/rollout/vllm_omni.py::OmniPolicyBody.infer_batch(obs_list, *, seed, weight_version)``
-> ``list[dict]`` carrying ``"action"`` (``model/pi05/serving/body.py``,
``model/gr00t/serving/body.py``). Neither was reachable from
:func:`~cosmos_framework.posttrain.embodied.driver.run_unit`, which speaks
:class:`~cosmos_framework.posttrain.embodied.rollout.Rollout` instead. This module is that
adaptation, written once: the per-model subclasses supply only an observation mapping.

What is genuinely shared, and why it is not copied twice:

``act`` seeding
    ``OmniPolicyBody.infer_batch`` takes an explicit ``seed`` and π0.5 *refuses* a
    non-integer one (``"pi05 rollout requires an explicit nonnegative integer seed"``), so a
    seed is not optional on this path. The driver's observation carries no episode identity --
    ``embodiment.to_policy_obs`` adds ``task_name`` and nothing else -- so the adapter cannot
    key a seed off the episode and derives it from a per-process request counter instead. See
    :meth:`_next_seed` for what that does and does not reproduce.

chunk geometry
    ``act`` must return one ``[H, action_dim]`` array per observation; the driver indexes
    ``chunks[lane][idxs[lane]]`` one row per control step and re-queries when the rows run
    out, so the returned ROW COUNT *is* the closed-loop re-plan cadence. A short or ragged
    chunk is not an error anywhere downstream -- it silently changes the control rate -- so it
    is checked here.

sampling mode
    ``infer_batch``'s ``sampling_mode`` defaults to ``"default"``, which is the body's PPO
    sampler, not its evaluation one. A subclass whose body has a distinct evaluation sampler
    names it in :attr:`OmniChunkRollout._sampling_mode`; otherwise nothing is sent and the
    body's default applies.

Imports stay free at module scope (numpy + ``embodied`` core only). The bodies pull torch and
vLLM-Omni, so they are imported inside :meth:`_build_body`, which is what
``tests/test_import_discipline.py::test_the_backends_import_without_their_engines`` requires of
every module under ``embodied/rollouts/``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Sequence

import numpy as np

from cosmos_framework.posttrain.embodied.rollout import RolloutInfo


class OmniChunkRollout:
    """Adapts an ``OmniPolicyBody`` to :class:`~embodied.rollout.Rollout`.

    Subclasses implement :meth:`_to_body_obs` (the driver's flattened observation -> the
    body's own observation schema) and :meth:`_build_body`. Everything else -- seeding,
    batching, chunk validation, horizon reconciliation -- is here.
    """

    #: Rows to execute per chunk before re-querying. ``0`` = execute whatever the body
    #: returned, which is the right default for BOTH models in tree: π0.5 emits exactly
    #: ``action_chunk`` rows, and ``Gr00tPolicyBody`` has already truncated to its own
    #: ``execution_horizon`` before the chunk reaches us. A nonzero value here would
    #: truncate a second time, at a different number, and the only visible effect would be a
    #: faster control loop.
    _execution_horizon = 0

    #: Forwarded as ``infer_batch(sampling_mode=...)`` on every request when set. ``None``
    #: sends nothing, leaving the body on its own default.
    _sampling_mode: str | None = None

    def __init__(
        self,
        *,
        action_dim: int,
        horizon: int,
        embodiment: str,
        name: str,
        execution_horizon: int = 0,
        weight_version: int = 0,
        seed: int = 0,
        body: Any | None = None,
        **body_kw: Any,
    ) -> None:
        if int(action_dim) < 1:
            raise ValueError(f"{type(self).__name__} needs action_dim >= 1, got {action_dim!r}")
        if int(horizon) < 1:
            # `validate_rollout` rejects horizon < 1 at bind time; failing here names the
            # adapter instead of the seam, and does it before a checkpoint is loaded.
            raise ValueError(f"{type(self).__name__} needs horizon >= 1, got {horizon!r}")
        # Same predicate as Pi05PolicyBody._build_request. int() first would accept 2.9 as 2,
        # True as 1, and -0.5 as 0, and isinstance accepts True because bool is an int subclass.
        if type(seed) is not int or seed < 0:
            raise ValueError(f"{type(self).__name__} needs a nonnegative integer seed, got {seed!r}")
        self._execution_horizon = max(0, int(execution_horizon))
        self._seed_base = seed
        self._requests = 0
        self._horizon_checked = False
        #: Injected rather than built when a caller already holds a body. This is the seam the
        #: smoke harness and the L0 tests use: constructing the real body needs a vLLM-Omni
        #: engine, a GPU and a staged checkpoint, none of which the adaptation logic touches.
        self._body = body if body is not None else self._build_body(**body_kw)
        self._info = RolloutInfo(
            name=name,
            action_dim=int(action_dim),
            horizon=int(horizon),
            weight_version=int(weight_version),
            embodiment=embodiment,
        )

    # -- subclass contract ---------------------------------------------------
    def _build_body(self, **body_kw: Any) -> Any:
        raise NotImplementedError

    def _to_body_obs(self, obs: Mapping[str, Any]) -> dict:
        """One driver observation -> one observation in the body's own schema."""
        raise NotImplementedError

    # -- Rollout -------------------------------------------------------------
    def act(
        self,
        obs_batch: Sequence[Mapping[str, Any]],
        *,
        seed: int | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> list[Any]:
        """One batched forward; one ``[H, action_dim]`` chunk per observation.

        Empty in, empty out, and WITHOUT advancing the seed counter: the driver only calls
        ``act`` for lanes that need a chunk, so an empty batch is reachable and must not
        consume a seed that a later request would then skip.

        An explicit ``seed`` is used as given and leaves the counter untouched, so a caller that
        derives seeds from its own identity (a fixed evaluation case and decision) is independent
        of every other request this rollout serves.
        """
        del context  # seeds here come from ``seed`` or this rollout's own counter
        if seed is not None and (type(seed) is not int or seed < 0):
            raise ValueError(f"{type(self).__name__} needs a nonnegative integer seed, got {seed!r}")
        if not obs_batch:
            return []
        mode = {} if self._sampling_mode is None else {"sampling_mode": self._sampling_mode}
        rows = self._body.infer_batch(
            [self._to_body_obs(obs) for obs in obs_batch],
            seed=self._next_seed() if seed is None else seed,
            weight_version=self._info.weight_version,
            **mode,
        )
        if len(rows) != len(obs_batch):
            raise ValueError(
                f"{self._info.name}: body returned {len(rows)} rows for {len(obs_batch)} "
                f"observations. The driver pairs them by position, so a mismatch hands a lane "
                f"another lane's actions."
            )
        chunks = [self._chunk(row, index) for index, row in enumerate(rows)]
        self._reconcile_horizon(chunks)
        if self._execution_horizon:
            chunks = [chunk[: max(1, self._execution_horizon)] for chunk in chunks]
        return chunks

    def describe(self) -> RolloutInfo:
        return self._info

    # -- internals -----------------------------------------------------------
    def _next_seed(self) -> int:
        """A fresh nonnegative seed per request, deterministic in the REQUEST ORDER.

        **It is not per-episode, and it cannot be.** The driver builds the policy payload with
        ``to_policy_obs(obs, emb, task=...)``, which forwards the raw observation plus
        ``task_name``; the episode's :class:`~embodied.unit.EpisodeKey` never crosses that
        call. So an adapter cannot derive ``seed`` from the episode, and this counter is the
        honest alternative: a run replays exactly when ``seed`` and the ORDER of ``act`` calls
        are both reproduced, and two runs that interleave lanes differently will not match.

        Both bodies in tree are stateless across requests -- π0.5 is the "stateless RLinf
        OpenPI" configuration and GR00T's action head draws its noise from this seed alone --
        so this counter is the only per-episode state the adapter holds, and the only thing an
        episode reset would need to touch. Nothing in the loop resets it, which is why the
        reproducibility statement above is written in terms of request order rather than
        episodes.
        """
        seed = self._seed_base + self._requests
        self._requests += 1
        return seed

    def _chunk(self, row: Any, index: int) -> np.ndarray:
        """One body row -> a validated ``[H, action_dim]`` float array.

        Accepts the body's ``{"action": ...}`` dict and a bare array alike:
        ``Gr00tPolicyBody`` returns dicts and some OSS paths return arrays.

        The width check is the one that matters. A chunk of the wrong width is not refused
        anywhere below this point -- ``driver.run_unit`` slices a row per step and the
        simulator applies whatever it is handed -- so a policy serving another embodiment's
        weights produces well-formed actions and a robot that flails, with no error. That is
        the same failure :func:`~embodied.rollout.validate_rollout` exists to catch at bind
        time; this catches it per request, because ``action_dim`` can also be read from a
        checkpoint at load time and disagree with what the recipe declared.
        """
        action = np.asarray(row["action"] if isinstance(row, Mapping) else row)
        if action.ndim != 2:
            raise ValueError(
                f"{self._info.name}: action chunk {index} has shape {action.shape}; "
                f"act() must return one [H, action_dim] chunk per observation"
            )
        if action.shape[0] < 1:
            # An empty chunk makes `run_unit` re-query without ever stepping: the lane's
            # `idxs[lane] >= len(chunks[lane])` is true immediately and stays true.
            raise ValueError(f"{self._info.name}: action chunk {index} is empty; the driver would re-query forever")
        if action.shape[1] != self._info.action_dim:
            raise ValueError(
                f"{self._info.name}: action chunk {index} is {action.shape[1]} wide, but this "
                f"rollout declares action_dim={self._info.action_dim}. Serving another "
                f"embodiment's weights yields well-formed actions and a flailing robot."
            )
        if not np.isfinite(action).all():
            # The simulator applies this row-by-row; a NaN reaches the physics as a command.
            raise ValueError(f"{self._info.name}: action chunk {index} contains non-finite values")
        return action

    def _reconcile_horizon(self, chunks: Sequence[np.ndarray]) -> None:
        """Correct ``RolloutInfo.horizon`` from the first real inference, once, and say so.

        Same treatment as ``Cosmos3Rollout._update_action_horizon_from_model_output`` and for the same
        reason: ``horizon`` is provenance, nothing branches on it, so a disagreement is
        reported rather than raised. Measured BEFORE the ``execution_horizon`` truncation --
        the field answers what the model EMITS, not how much of it is executed.
        """
        if self._horizon_checked or not chunks:
            return
        self._horizon_checked = True
        emitted = int(chunks[0].shape[0])
        if emitted == self._info.horizon:
            return
        print(
            f"[rollout] {self._info.name}: declared horizon {self._info.horizon}, body emits "
            f"{emitted} rows per chunk; describe() now reports the measured value",
            flush=True,
        )
        self._info = replace(self._info, horizon=emitted)


def require_hwc_uint8(obs: Mapping[str, Any], key: str, who: str) -> np.ndarray:
    """Read one camera and refuse anything that is not already an HWC RGB ``uint8`` frame.

    Refused rather than cast, matching ``Gr00tPolicyBody._require_image``: ``astype(uint8)``
    on a float frame produces plausible pixels that no downstream check can tell from a real
    observation, and π0.5's processor asserts the same three properties a layer later
    (``model/pi05/processing.py``), where the error names a tensor rather than an obs key.
    """
    try:
        value = obs[key]
    except KeyError:
        raise KeyError(
            f"{who}: observation has no key {key!r}. Present: {sorted(obs)}. "
            f"Fix the camera mapping on the rollout, not the call site."
        ) from None
    frame = np.asarray(value)
    if frame.ndim == 3 and frame.shape[-1] == 4:
        # RGBA is what the b1k cameras actually emit (`embodiment.ArraySpec.channels` records
        # 4, measured); `to_record_view` narrows the same way for the sink.
        frame = frame[..., :3]
    if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
        raise ValueError(
            f"{who}: observation[{key!r}] is {frame.shape} {frame.dtype}, expected an HWC RGB "
            f"uint8 frame. Casting here would hide a wrong camera behind valid-looking pixels."
        )
    return frame
