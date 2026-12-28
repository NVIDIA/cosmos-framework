# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""GR00T-N1.7 behind the :class:`~embodied.rollout.Rollout` seam.

A thin adapter over ``model/gr00t/serving/body.py::Gr00tPolicyBody``, which already owns the
vLLM-Omni engine, the reference image transform, per-request seeding, the startup check against
the loaded processor's modality contract, and truncation of the ``[B, H, D]`` chunk to
``execution_horizon``.

**The observation mapping is NOT repeated here, and that is the point.**
``Gr00tN1d7ModelConfig.camera_map`` / ``state_map`` already express "GR00T modality key -> env
observation key", and ``Gr00tPolicyBody._build_robot_obs`` applies them and re-verifies the left
side against the loaded checkpoint at startup. So :meth:`Gr00tRollout._to_body_obs` forwards the
driver's flattened observation unchanged and the mapping stays in the one place that validates
it; what this adapter supplies instead is ``prompt_key``, because the driver names the
instruction ``task_name`` (``embodiment.to_policy_obs``) while the config defaults to
``"prompt"``.

The model contract comes from ``configs/gr00t_n1d7_droid.py::make_model_config`` -- the recipe
that ``the policy evaluation entry point`` already uses for ``BACKEND=gr00t`` -- so the trainer, the
eval entry and this rollout all build the same object and cannot drift.

Registered as ``gr00t``, so ``registry.build_rollout("gr00t", ...)`` reaches it without the core
importing torch or vLLM-Omni.

## Embodiment caveat, carried from ``docs/eval/gr00t.md``

The DROID checkpoint's action space is **relative EEF / relative joint**, and the recipe's
``state_map`` requires an ``eef_9d`` reference state. RoboLab provides raw end-effector
position/quaternion and separate cameras, and accepts 8 absolute joint/gripper values
where the default head emits 17. Those are real contract gaps, not configuration: pointing
``camera_map`` / ``state_map`` at a simulator that does not publish those keys fails in
``_build_robot_obs`` with the keys the env actually sent. This adapter makes GR00T reachable
through the ``Rollout`` seam; its default 17D path does not close that gap.
With ``embodiment="robolab_droid"``, this rollout instead selects ``model/gr00t/serving/robolab.py`` to convert RoboLab
observations and return 8D absolute joint/gripper controls.
"""

from __future__ import annotations

import numbers
from typing import Any, Mapping

from cosmos_framework.posttrain.embodied.registry import register_rollout
from cosmos_framework.posttrain.embodied.rollouts.omni import OmniChunkRollout

#: Restated from ``configs/gr00t_n1d7_droid.py`` so this module imports free: that recipe pulls
#: ``algorithm.flow_bc``, and the registry's value is that naming a rollout costs no engine.
#: ``tests/test_embodied_rollouts_gr00t.py`` pins both against the recipe, so they cannot drift.
GR00T_ACTION_DIM = 17  # eef_9d(9) + gripper_position(1) + joint_position(7)
GR00T_EXECUTION_HORIZON = 8  # robolab's own DROID eval re-plans every 8 steps


class Gr00tRollout(OmniChunkRollout):
    """GR00T as a ``Rollout``: ``[H, 17]`` by default, ``[H, 8]`` for RoboLab DROID.

    ``horizon`` is the EXECUTION horizon (default 8) rather than the model's 40-row
    ``model_action_horizon``, because the body truncates before the chunk reaches this adapter.
    ``RolloutInfo.horizon`` documents what ``act`` returns, and the driver re-queries on exactly
    that many steps -- so reporting 40 here would both misdescribe the array and misstate the
    closed-loop cadence. :meth:`OmniChunkRollout._reconcile_horizon` corrects a declared horizon
    the first real inference disagrees with.

    ``execution_horizon`` is a recipe override, applied before the body exists. The base class
    consumes that name as a second truncation of whatever the body already emitted and strips it
    from the kwargs :meth:`_build_body` forwards, so the body would stay on the recipe's eight
    rows: a smaller value would only slice the result while ``describe()`` kept reporting eight,
    and a larger value would do nothing, never reaching the recipe's horizon check.
    """

    def __init__(
        self,
        *,
        prompt_key: str = "task_name",
        embodiment: str = "droid",
        name: str = "",
        control_freq: int = 15,
        action_dim: int = GR00T_ACTION_DIM,
        horizon: int = GR00T_EXECUTION_HORIZON,
        **kw: Any,
    ) -> None:
        if embodiment == "robolab_droid":
            if control_freq != 15:
                raise ValueError("GR00T RoboLab serving supports only DROID at 15 Hz")
            action_dim = 8
            prompt_key = "prompt"
        # Popped before super() so OmniChunkRollout cannot post-truncate the default chunk.
        # The body truncates to its own config; this value is that config and the reported horizon.
        # Rejected rather than coerced: int(16.5) would bypass the recipe's horizon ordering check.
        raw_execution_horizon = kw.pop("execution_horizon", None)
        if raw_execution_horizon is not None and (
            isinstance(raw_execution_horizon, bool) or not isinstance(raw_execution_horizon, numbers.Integral)
        ):
            raise TypeError(
                f"execution_horizon must be an integer, got {type(raw_execution_horizon).__name__} "
                f"{raw_execution_horizon!r}"
            )
        self._recipe_execution_horizon = None if raw_execution_horizon is None else int(raw_execution_horizon)
        if self._recipe_execution_horizon is not None:
            horizon = self._recipe_execution_horizon
        super().__init__(
            action_dim=action_dim,
            horizon=horizon,
            embodiment=embodiment,
            name=name or f"gr00t-n1.7:{embodiment}",
            prompt_key=prompt_key,
            **kw,
        )

        if embodiment == "robolab_droid":
            from cosmos_framework.posttrain.model.gr00t.serving.robolab import Gr00tRoboLabPolicy

            self._body = Gr00tRoboLabPolicy(self._body)

    def close(self) -> None:
        self._body.close()

    def _build_body(self, *, prompt_key: str, **overrides: Any) -> Any:
        """Construct the real body from the recipe. Imported HERE, not at module scope.

        ``make_model_config`` re-runs ``__post_init__`` after applying overrides, so a horizon
        ordering an override would violate fails before the engine starts. It also rejects an
        unknown field name, which is why ``**overrides`` can be forwarded wholesale.

        ``execution_horizon`` is merged from :meth:`__init__`. :class:`OmniChunkRollout` consumes
        that parameter, so it is never present in ``overrides``.
        """
        from cosmos_framework.posttrain.configs.gr00t_n1d7_droid import make_model_config
        from cosmos_framework.posttrain.model.gr00t.serving.body import Gr00tPolicyBody

        if self._recipe_execution_horizon is not None:
            overrides["execution_horizon"] = self._recipe_execution_horizon
        return Gr00tPolicyBody(make_model_config(prompt_key=prompt_key, **overrides))

    def _to_body_obs(self, obs: Mapping[str, Any]) -> dict:
        """Forwarded unchanged: the selected serving implementation owns observation conversion.

        A plain ``dict`` rather than the mapping itself -- the body indexes it and the driver
        reuses its payload across lanes, so handing over a copy keeps a body that mutates its
        input from reaching back into the observation the sink also records.
        """
        return dict(obs)


register_rollout("gr00t", Gr00tRollout)
