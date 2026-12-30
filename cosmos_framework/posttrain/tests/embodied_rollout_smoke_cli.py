# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Real-weight closed-loop smoke test for the π0.5 and GR00T-N1.7 rollout adapters.

A test LAUNCHER, not a pytest -- the same shape as ``tests/gr00t_parity_cli.py``, and for the
same reason: it needs a GPU and a staged checkpoint, so it cannot live in a collected suite.
``tests/test_embodied_rollouts_{omni,pi05,gr00t}.py`` cover the adaptation on CPU with a
stand-in body; this covers what those structurally cannot -- that real weights load, that the
observation the adapter builds is accepted by the model's OWN processor, and that the action
geometry the driver slices is the geometry the model actually emits.

**The body here is the in-process reference, NOT the vLLM-Omni serving body.** Both production
bodies (``model/pi05/serving/body.py``, ``model/gr00t/serving/body.py``) construct a vLLM-Omni
engine, which this does not. What is exercised instead is the same model code the engine
wraps, reached through the documented ``body=`` injection seam on ``OmniChunkRollout``:

| layer | this CLI | production |
|---|---|---|
| checkpoint load + processor | REAL | real |
| sampler / action head | REAL | real |
| action decode | REAL | real |
| `[H, action_dim]` contract into `run_unit` | REAL | real |
| `embodied/driver.py::run_unit` loop | REAL | real |
| vLLM-Omni engine, worker RPC, weight plane | **absent** | real |

So a green run here is evidence about the adapters and the loop, and says nothing about
engine serving. Do not quote it as a serving result.

## π0.5

Runs ``Pi05TrainPolicy`` -- the learner-side policy, which loads the same ``model.safetensors``
the Omni worker does and owns the same ``Pi05Processor``. The chain mirrors
``Pi05PolicyBody``'s: ``ppo_condition`` -> ``ppo_ode_actions`` -> ``Pi05Processor.decode``,
ending in the ``(n, action_chunk, 7)`` float64 the serving body validates.

```bash
python -m cosmos_framework.posttrain.tests.embodied_rollout_smoke_cli --model pi05 \
    --checkpoint   /path/to/pi05_libero \
    --tokenizer    /path/to/paligemma_tokenizer.model \
    --norm-stats   /path/to/pi05_libero/physical-intelligence/libero/norm_stats.json
```

The tokenizer is not in the RLinf repository. openpi's canonical public copy is
``https://storage.googleapis.com/big_vision/paligemma_tokenizer.model`` (4,264,023 bytes,
SentencePiece vocab 257,152 == ``config.PALIGEMMA_VOCAB_SIZE``).

## GR00T-N1.7

Runs Isaac-GR00T's ``Gr00tPolicy``, built exactly as ``tests/helpers/gr00t_parity_gate.py::
reference_run`` builds it, and fed by the production ``Gr00tPolicyBody._build_robot_obs``.

```bash
python -m cosmos_framework.posttrain.tests.embodied_rollout_smoke_cli --model gr00t \
    --checkpoint /path/to/GR00T-N1.7-DROID
```

**Not executed as of 2026-10-07.** Every GR00T checkpoint loads the backbone
``nvidia/Cosmos-Reason2-2B``, which is a GATED Hugging Face repository, so
``Gr00tPolicy.__init__`` raises before any weight is read without an authorised `HF_TOKEN`.
That is an access blocker, not a code one; the branch below is written against
``gr00t_parity_gate``'s construction and remains unverified until a token is available.

## The simulator

``tests/helpers/embodied_contract_sim.py``, publishing each recipe's declared observation
keys. It is a stand-in: it produces well-formed observations of the right dtype and width, not
physically meaningful ones. **Outcomes printed below are therefore not task success** -- the
session terminates on a step budget. What the run demonstrates is that the loop closes and the
contracts hold, which is what an adapter smoke test can honestly demonstrate.
"""

from __future__ import annotations

import argparse
from typing import Any, Mapping, Sequence

import numpy as np

from cosmos_framework.posttrain.embodied.embodiment import EmbodimentMap
from cosmos_framework.posttrain.tests.helpers.embodied_contract_sim import ObsContract, run_contract_unit

PI05_TASK = "pick up the black bowl and place it on the plate"
GR00T_TASK = "put the spoon in the drawer"

_PI05_IMAGE = "libero::agentview::rgb"
_PI05_WRIST = "libero::wrist::rgb"
_PI05_STATE = "libero::proprio"


class _Pi05ReferenceBody:
    """``Pi05TrainPolicy`` behind the ``infer_batch`` contract ``OmniChunkRollout`` calls.

    The seed check is copied from ``Pi05PolicyBody._sampling_request`` deliberately: a seed is
    not optional on this path, and reproducing the refusal here keeps the adapter honest about
    supplying one.
    """

    def __init__(self, config: Any, *, device: str) -> None:
        from cosmos_framework.posttrain.model.pi05.policy import Pi05TrainPolicy

        self.config = config
        self._policy = Pi05TrainPolicy(config, device=device)

    def infer_batch(
        self,
        obs_list: Sequence[Mapping[str, Any]],
        *,
        seed: Any = None,
        weight_version: Any = None,
        sampling_mode: str = "default",
    ) -> list[dict]:
        del weight_version
        if sampling_mode != "ode":
            # This body samples by ODE only; anything else would score a sampler the
            # production body would not have run.
            raise ValueError(f"pi05 reference body samples by ODE only, got sampling_mode={sampling_mode!r}")
        if type(seed) is not int or seed < 0:
            raise ValueError("pi05 rollout requires an explicit nonnegative integer seed")
        # `ppo_condition` IS `processor.encode` followed by materialization, so the adapter's
        # observation is validated by the real processor here -- the check the CPU tests can
        # only transcribe.
        condition = self._policy.ppo_condition([dict(obs) for obs in obs_list])
        normalized = self._policy.ppo_ode_actions(condition, seed=seed)
        actions = self._policy.processor.decode(normalized).detach().cpu().numpy()
        expected = (len(obs_list), self.config.action_chunk, 7)
        if actions.dtype != np.float64 or actions.shape != expected or not np.isfinite(actions).all():
            raise ValueError(f"pi05 decoded actions are {actions.shape} {actions.dtype}, expected {expected} float64")
        return [{"action": action} for action in actions]


class _Gr00tReferenceBody:
    """Isaac-GR00T's ``Gr00tPolicy`` behind the same contract. See the module docstring: UNVERIFIED."""

    def __init__(self, config: Any, *, device: str) -> None:
        from gr00t.policy.gr00t_policy import Gr00tPolicy

        from cosmos_framework.posttrain.model.gr00t.serving.body import Gr00tPolicyBody
        from cosmos_framework.posttrain.tests.helpers.gr00t_parity_gate import isaac_auto_classes

        self.config = config
        #: A real `Gr00tPolicyBody` with no engine, used ONLY for `_build_robot_obs`. It has to
        #: be the real class rather than this object: `_build_robot_obs` reaches `self.
        #: _require_image` / `self._require`, which are `Gr00tPolicyBody` staticmethods.
        self._obs_builder = object.__new__(Gr00tPolicyBody)
        self._obs_builder.config = config
        with isaac_auto_classes():
            self._policy = Gr00tPolicy(
                embodiment_tag=config.embodiment_tag,
                model_path=config.resolved_checkpoint_path(),
                device=device,
            )

    def infer_batch(
        self,
        obs_list: Sequence[Mapping[str, Any]],
        *,
        seed: Any = None,
        weight_version: Any = None,
        sampling_mode: str = "default",
    ) -> list[dict]:
        import torch

        del weight_version, sampling_mode
        if type(seed) is not int or seed < 0:
            raise ValueError("gr00t rollout requires an explicit nonnegative integer seed")
        # The PRODUCTION observation builder, reading only its own `config` -- the same seam
        # `tests/gr00t_parity_cli.py` uses to hand both sides a byte-identical input.
        robot_obs, _ = self._obs_builder._build_robot_obs([dict(obs) for obs in obs_list])
        torch.manual_seed(seed)
        output = self._policy.get_action(robot_obs)
        if isinstance(output, tuple):
            output = output[0]
        if isinstance(output, Mapping):
            # Concatenated in the processor's modality order, as `_extract_actions` does.
            keys = tuple(self._policy.modality_configs["action"].modality_keys)
            output = np.concatenate([np.asarray(output[key], dtype=np.float32) for key in keys], axis=-1)
        actions = np.asarray(output, dtype=np.float32)[:, : self.config.execution_horizon]
        return [{"action": action} for action in actions]


def _pi05(args: argparse.Namespace) -> tuple[Any, ObsContract, str]:
    from cosmos_framework.posttrain.embodied.rollouts.pi05 import PI05_ACTION_DIM, PI05_STATE_DIM, Pi05Rollout
    from cosmos_framework.posttrain.model.pi05.config import Pi05ModelConfig

    config = Pi05ModelConfig(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        norm_stats_path=args.norm_stats,
    )
    print(f"[smoke] pi05 config: {config}", flush=True)
    rollout = Pi05Rollout(
        image_key=_PI05_IMAGE,
        wrist_image_key=_PI05_WRIST,
        state_key=_PI05_STATE,
        action_chunk=config.action_chunk,
        body=_Pi05ReferenceBody(config, device=args.device),
    )
    contract = ObsContract(
        embodiment=EmbodimentMap(
            name="pi05_libero_smoke",
            cameras={"head": _PI05_IMAGE, "wrist": _PI05_WRIST},
            proprio_key=_PI05_STATE,
            action_dim=PI05_ACTION_DIM,
            state_dim=PI05_STATE_DIM,
        ),
        camera_hw=(args.image, args.image),
    )
    return rollout, contract, PI05_TASK


def _gr00t(args: argparse.Namespace) -> tuple[Any, ObsContract, str]:
    from cosmos_framework.posttrain.configs.gr00t_n1d7_droid import make_model_config
    from cosmos_framework.posttrain.embodied.rollouts.gr00t import GR00T_ACTION_DIM, Gr00tRollout

    config = make_model_config(prompt_key="task_name", checkpoint_path=args.checkpoint)
    print(f"[smoke] gr00t action_dim={config.action_dim} execution_horizon={config.execution_horizon}", flush=True)
    rollout = Gr00tRollout(
        horizon=config.execution_horizon,
        body=_Gr00tReferenceBody(config, device=args.device),
    )
    contract = ObsContract(
        embodiment=EmbodimentMap(
            name="gr00t_droid_smoke",
            cameras=dict(zip(("exterior", "wrist"), config.camera_map.values())),
            proprio_key=config.state_map["joint_position"],
            action_dim=GR00T_ACTION_DIM,
            state_dim=7,
        ),
        camera_hw=(args.image, args.image),
        extra_vectors={config.state_map["eef_9d"]: 9, config.state_map["gripper_position"]: 1},
    )
    return rollout, contract, GR00T_TASK


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--model", choices=("pi05", "gr00t"), required=True)
    ap.add_argument("--checkpoint", required=True, help="local checkpoint directory")
    ap.add_argument("--tokenizer", default="", help="pi05 only: the PaliGemma SentencePiece model")
    ap.add_argument("--norm-stats", default="", help="pi05 only: norm_stats.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--lanes", type=int, default=2)
    # Longer than either chunk on purpose: the driver must re-plan, so the run measures the
    # closed-loop cadence rather than a single inference.
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--image", type=int, default=256, help="square camera resolution the stand-in sim renders")
    args = ap.parse_args(argv)

    rollout, contract, task = (_pi05 if args.model == "pi05" else _gr00t)(args)
    info = rollout.describe()
    print(f"[smoke] rollout {info.name}: action_dim={info.action_dim} horizon={info.horizon}", flush=True)

    result, sim = run_contract_unit(
        rollout,
        contract,
        task=task,
        episodes=args.episodes,
        lanes=args.lanes,
        max_steps=args.max_steps,
    )

    print(f"[smoke] unit={result.unit_id} wall={result.wall_s:.2f}s boot={result.boot_s:.2f}s")
    for episode in result.episodes:
        print(f"[smoke]   {episode.key.slug()}  {episode.outcome.name:<9} steps={episode.steps}")
    if result.error:
        print(f"[smoke] ERROR {result.error_class}: {result.error}")
        return 1

    applied = np.stack([row for _, row in sim.applied]) if sim.applied else np.zeros((0, 0))
    print(
        f"[smoke] applied {applied.shape[0]} actions of width {applied.shape[1] if applied.size else 0} "
        f"(expected {args.episodes * args.max_steps} x {contract.embodiment.action_dim})"
    )
    if applied.size:
        print(f"[smoke] action range [{applied.min():.4f}, {applied.max():.4f}] finite={np.isfinite(applied).all()}")
    # `describe()` is re-read AFTER the run: the rollout corrects the horizon from the first
    # real inference, so this line is the measured chunk width, not the declared one.
    print(f"[smoke] measured horizon after inference: {rollout.describe().horizon}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
