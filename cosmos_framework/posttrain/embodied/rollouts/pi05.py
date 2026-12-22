# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""π0.5 behind the :class:`~embodied.rollout.Rollout` seam.

A thin adapter over ``model/pi05/serving/body.py::Pi05PolicyBody``, which already owns
checkpoint loading, the processor, the samplers and action decoding. What is added here is
the observation mapping -- ``driver.run_unit`` hands a rollout the simulator's FLATTENED
observation (plus ``task_name``), and the π0.5 processor wants four named fields -- and the
choice of sampler: every request asks for ``sampling_mode="ode"``, the deterministic sampler
``Pi05PolicyBody._evaluation_actions`` uses. Left at the body's default, a request runs the
Flow-SDE PPO sampler instead, so the same weights and seeds would score differently than the
reference evaluator, which samples by ODE.

The observation contract is read off ``model/pi05/processing.py``, which validates it per
    request and is therefore the authority rather than this docstring:

    ============  ====================================  =====================================
    field         type                                  source
    ============  ====================================  =====================================
    ``image``     HWC RGB ``uint8``                     ``image_key``
    ``wrist_image``  HWC RGB ``uint8``                  ``wrist_image_key``
    ``state``     ``(8,)`` finite                       ``state_key``, first 8 entries
    ``prompt``    ``str``                               ``prompt_key`` (driver: ``task_name``)
    ============  ====================================  =====================================

The body returns ``(batch, action_chunk, 7)`` float64, so ``action_dim`` is 7 and ``horizon``
is the configured ``action_chunk`` -- 5 on the supported recipe.

**The checkpoint is a local directory and this adapter does not download it.** Per
``docs/guides/pi05-training.md`` the supported source is the RLinf π0.5 LIBERO SFT checkpoint
(``RLinf/RLinf-Pi05-LIBERO-SFT`` at revision ``45ccfcc4e28634f1576ebf78cab0fbe2fd82432d``),
staged as exactly one ``model.safetensors`` alongside the PaliGemma tokenizer and the LIBERO
``norm_stats.json``; ``model/pi05/source.py`` validates that inventory before any tensor is
read. ``PI05_*_DEFAULT`` below mirror that document's staging table.

Registered as ``pi05``, so ``registry.build_rollout("pi05", ...)`` reaches it without the core
importing torch.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np

from cosmos_framework.posttrain.embodied.registry import register_rollout
from cosmos_framework.posttrain.embodied.rollouts.omni import OmniChunkRollout, require_hwc_uint8

#: π0.5 emits a 7-DoF LIBERO action and the body validates that width on every request
#: (``model/pi05/serving/body.py``: ``actions.shape != (n, action_chunk, 7)`` raises).
PI05_ACTION_DIM = 7
#: The processor asserts exactly this width (``model/pi05/processing.py``: ``("state", 8)``).
PI05_STATE_DIM = 8

#: Staging defaults from ``docs/guides/pi05-training.md`` §2. Paths, not repo ids: the model
#: builder does not download, and ``Pi05Source.resolve`` fails on a missing file.
PI05_CHECKPOINT_DEFAULT = "/resources/checkpoints/pi05_libero"
PI05_TOKENIZER_DEFAULT = "/resources/tokenizers/paligemma_tokenizer.model"
PI05_NORM_STATS_DEFAULT = "/resources/checkpoints/pi05_libero/physical-intelligence/libero/norm_stats.json"


class Pi05Rollout(OmniChunkRollout):
    """``Pi05PolicyBody`` as a ``Rollout``: flattened observation in, ``[chunk, 7]`` out."""

    _sampling_mode = "ode"

    def __init__(
        self,
        *,
        image_key: str,
        wrist_image_key: str,
        state_key: str,
        prompt_key: str = "task_name",
        action_chunk: int = 5,
        embodiment: str = "libero",
        name: str = "",
        **kw: Any,
    ) -> None:
        self._image_key = str(image_key)
        self._wrist_image_key = str(wrist_image_key)
        self._state_key = str(state_key)
        self._prompt_key = str(prompt_key)
        self._action_chunk = int(action_chunk)
        super().__init__(
            action_dim=PI05_ACTION_DIM,
            horizon=self._action_chunk,
            embodiment=embodiment,
            name=name or f"pi05:{embodiment}",
            action_chunk=self._action_chunk,
            **kw,
        )

    def _build_body(
        self,
        *,
        output: str,
        action_chunk: int,
        checkpoint_path: str = PI05_CHECKPOINT_DEFAULT,
        tokenizer_path: str = PI05_TOKENIZER_DEFAULT,
        norm_stats_path: str = PI05_NORM_STATS_DEFAULT,
        denoise_steps: int = 3,
        **engine_kw: Any,
    ) -> Any:
        """Construct the real body. Imported HERE, not at module scope.

        ``Pi05PolicyBody`` reaches vLLM-Omni and torch, and the registry's whole purpose is
        that naming a rollout does not pay for an engine the process may not have. The
        import-discipline gate asserts this module stays free.
        """
        from cosmos_framework.posttrain.model.pi05.config import Pi05ModelConfig
        from cosmos_framework.posttrain.model.pi05.serving.body import Pi05PolicyBody

        return Pi05PolicyBody(
            Pi05ModelConfig(
                checkpoint_path=checkpoint_path,
                tokenizer_path=tokenizer_path,
                norm_stats_path=norm_stats_path,
                action_chunk=action_chunk,
                denoise_steps=denoise_steps,
            ),
            output=output,
            **engine_kw,
        )

    def _to_body_obs(self, obs: Mapping[str, Any]) -> dict:
        """Flattened simulator observation -> the four fields the π0.5 processor reads.

        ``state`` is NARROWED to the first :data:`PI05_STATE_DIM` entries and a shorter vector
        is refused. Narrowing matches ``embodiment.to_record_view``, which takes
        ``proprio[: state_dim]`` from a wider raw vector; padding a short one would invent
        proprioception, and the processor's own check would then pass on fabricated values.
        """
        who = self._info.name
        state = np.asarray(_require(obs, self._state_key, who), dtype=np.float64).reshape(-1)
        if state.size < PI05_STATE_DIM:
            raise ValueError(
                f"{who}: observation[{self._state_key!r}] is {state.size} wide, but π0.5 reads a "
                f"{PI05_STATE_DIM}-element state. Padding would feed the policy invented "
                f"proprioception that its own validation would then accept."
            )
        prompt = _require(obs, self._prompt_key, who)
        if not isinstance(prompt, str) or not prompt:
            # The processor requires a str; an empty instruction is accepted there but is
            # never what a task meant, and it is invisible in a success rate.
            raise ValueError(
                f"{who}: observation[{self._prompt_key!r}] is {prompt!r}, expected a non-empty "
                f"task instruction. The driver supplies it as `task_name` from "
                f"`WorkUnit.scenario['task']`."
            )
        return {
            "image": require_hwc_uint8(obs, self._image_key, who),
            "wrist_image": require_hwc_uint8(obs, self._wrist_image_key, who),
            "state": state[:PI05_STATE_DIM],
            "prompt": prompt,
        }


def _require(obs: Mapping[str, Any], key: str, who: str) -> Any:
    try:
        return obs[key]
    except KeyError:
        raise KeyError(
            f"{who}: observation has no key {key!r}. Present: {sorted(obs)}. "
            f"Fix the key mapping on the rollout, not the call site."
        ) from None


register_rollout("pi05", Pi05Rollout)
