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

"""CPU regression: ``generate_latents`` runs the independent action noise schedule of the original model.

A model trained with ``independent_action_schedule=True`` denoises its action block on its own UniPC schedule
(``shift_action``) next to the vision schedule (the caller's ``shift``), and the network sees each block's own
timestep (legacy ``omni_mot_model.py`` ``_action_inference_schedule`` :4551-4595 and the sampler call :5210-5266).
The tiny fake model of ``generate_latents_action_test.py`` records the timestep it receives for the vision tokens and
for the action tokens on every forward; the expected schedules come from plain shared-schedule runs at each shift. The
schedule is published in the snapshot's ``model.config.rectified_flow_training_config``, as an exported checkpoint
carries it, and reaches the executor through the normal snapshot loading.
"""

from __future__ import annotations

import json
import os
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cosmos_framework.checkpoint.formats.diffusers import DiffusersSnapshot
from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.data.sequence_packing import PackedSequence, SequencePlan
from cosmos_framework.generation.diffusion.solvers.fixed_step import FixedStepSampler
from cosmos_framework.parallelism.mesh import ParallelDims
from cosmos_framework.runtime.manifests.mot_inference import build_mot_inference_executor
from cosmos_framework.trainer.pipelines.mot.executor import (
    MoTPipelineExecutor,
    _resolve_modality_shifts,
)
from cosmos_framework.trainer.pipelines.mot.generate_latents_action_test import (
    CHUNK,
    MAX_ACTION_DIM,
    _ActionDenoiser,
    _ActionTokenizer,
    _options,
    _sample_data,
    _snapshot,
)
from cosmos_framework.trainer.pipelines.mot.generate_latents_regression_test import _TextTokenizer

pytestmark = [pytest.mark.L0, pytest.mark.CPU]

VISION_SHIFT, ACTION_SHIFT = 10.0, 1.0


class _TimestepDenoiser(_ActionDenoiser):
    """The action denoiser that also records the (vision, action) timestep of every forward."""

    def __init__(self) -> None:
        super().__init__()
        self.timesteps: list[tuple[float, float]] = []

    def forward(self, packed_seq: PackedSequence, **kwargs: Any) -> dict[str, Any]:
        assert packed_seq.vision is not None and packed_seq.action is not None
        vision = packed_seq.vision.timesteps.flatten()  # [N_noisy_vision]
        action = packed_seq.action.timesteps.flatten()  # [N_noisy_action]
        # Each modality carries one timestep per forward (every sample shares the step). Inverse dynamics conditions
        # every vision frame, so its vision timesteps are empty (recorded as NaN).
        assert action.numel() and torch.all(action == action[0])
        assert torch.all(vision == vision[0]) if vision.numel() else True
        self.timesteps.append((float(vision[0]) if vision.numel() else float("nan"), float(action[0])))
        return super().forward(packed_seq, **kwargs)


def _published_snapshot(path: Path, *, independent: bool, shift_action: int | None) -> DiffusersSnapshot:
    """The action snapshot with the training noise schedule in its published root ``model.config``."""
    base = _snapshot(path)
    schedule = {"independent_action_schedule": independent, "shift_action": shift_action}
    return DiffusersSnapshot(
        path, {"model": {"config": {"rectified_flow_training_config": schedule}}}, base.transformer, base.vae, {}
    )


def _executor(
    tmp_path: Path,
    *,
    independent: bool,
    shift_action: int | None = int(ACTION_SHIFT),
    net: _ActionDenoiser | None = None,
) -> tuple[MoTPipelineExecutor, Any]:
    snapshot = _published_snapshot(tmp_path, independent=independent, shift_action=shift_action)
    net = net or _TimestepDenoiser()
    return build_mot_inference_executor(net, _ActionTokenizer(), _TextTokenizer(), snapshot), net


def _run(
    tmp_path: Path, *, independent: bool, shift: float, num_steps: int = 3, mode: str = "wam", **options: Any
) -> tuple[dict[str, list[torch.Tensor]], _TimestepDenoiser]:
    executor, net = _executor(tmp_path, independent=independent)
    result = executor.generate_latents(
        ["Pick up the cup"], **_options(_sample_data(mode), shift=shift, num_steps=num_steps, **options)
    )
    assert isinstance(result, dict) and set(result) == {"vision", "action"}
    return result, net


def _shared_schedule(tmp_path: Path, shift: float, num_steps: int) -> list[float]:
    """The one shared schedule at ``shift``: the timesteps both blocks see without an independent action schedule."""
    _, net = _run(tmp_path / f"shared-{shift}", independent=False, shift=shift, num_steps=num_steps)
    assert all(vision == action for vision, action in net.timesteps)
    return [vision for vision, _ in net.timesteps]


@pytest.mark.parametrize(
    ("guidance", "use_batched_cfg"),
    [(1.0, False), (2.0, False), (2.0, True)],
    ids=["unguided", "guided-sequential", "guided-batched"],
)
def test_independent_action_schedule_gives_the_action_block_its_own_timesteps(
    tmp_path: Path, guidance: float, use_batched_cfg: bool
) -> None:
    num_steps = 3
    vision_schedule = _shared_schedule(tmp_path, VISION_SHIFT, num_steps)
    action_schedule = _shared_schedule(tmp_path, ACTION_SHIFT, num_steps)
    assert vision_schedule[1:] != action_schedule[1:]  # the two shifts give different schedules after the first step

    _, net = _run(
        tmp_path / "independent",
        independent=True,
        shift=VISION_SHIFT,
        num_steps=num_steps,
        guidance=guidance,
        use_batched_cfg=use_batched_cfg,
    )
    # One forward per step unguided, two guided sequential, one doubled forward guided batched.
    forwards_per_step = 2 if guidance != 1.0 and not use_batched_cfg else 1
    assert len(net.timesteps) == num_steps * forwards_per_step
    per_step = net.timesteps[::forwards_per_step]
    assert net.timesteps == [step for step in per_step for _ in range(forwards_per_step)]
    assert [vision for vision, _ in per_step] == vision_schedule
    assert [action for _, action in per_step] == action_schedule


def test_each_block_follows_its_own_schedule_numerically(tmp_path: Path) -> None:
    # The fake model's vision velocity reads only the vision tokens and its action velocity only the action tokens,
    # so with a correct [vision | action] split each returned block equals the one of a shared-schedule run at that
    # block's shift (a wrong split or a swapped shift order mixes the two).
    independent, _ = _run(tmp_path / "independent", independent=True, shift=VISION_SHIFT)
    at_vision_shift, _ = _run(tmp_path / "vision", independent=False, shift=VISION_SHIFT)
    at_action_shift, _ = _run(tmp_path / "action", independent=False, shift=ACTION_SHIFT)
    torch.testing.assert_close(independent["vision"][0], at_vision_shift["vision"][0], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(independent["action"][0], at_action_shift["action"][0], rtol=1e-6, atol=1e-6)
    assert not torch.allclose(at_vision_shift["action"][0], at_action_shift["action"][0], rtol=1e-3, atol=1e-3)


def test_inverse_dynamics_denoises_its_actions_on_the_action_schedule(tmp_path: Path) -> None:
    # Inverse dynamics keeps every vision frame clean and denoises only the actions: the action block follows
    # shift_action and the returned action equals a shared-schedule run at that shift.
    action_schedule = _shared_schedule(tmp_path, ACTION_SHIFT, 3)
    independent, net = _run(tmp_path / "independent", independent=True, shift=VISION_SHIFT, mode="inverse_dynamics")
    at_action_shift, _ = _run(tmp_path / "action", independent=False, shift=ACTION_SHIFT, mode="inverse_dynamics")
    assert [action for _, action in net.timesteps] == action_schedule
    torch.testing.assert_close(independent["action"][0], at_action_shift["action"][0], rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(independent["vision"][0], at_action_shift["vision"][0], rtol=0.0, atol=1e-6)


def test_without_independent_action_schedule_both_blocks_share_the_vision_timesteps(tmp_path: Path) -> None:
    _, net = _run(tmp_path, independent=False, shift=VISION_SHIFT)
    assert len(net.timesteps) == 3 and all(vision == action for vision, action in net.timesteps)


def test_independent_action_schedule_leaves_clean_action_batches_on_one_schedule(tmp_path: Path) -> None:
    # forward_dynamics denoises no action: there is no action block in the solver stream, so the original applied no
    # component schedule and the vision schedule is the caller's shift.
    vision_schedule = _shared_schedule(tmp_path, VISION_SHIFT, 3)
    executor, net = _executor(tmp_path / "fd", independent=True, net=_ActionDenoiser())
    result = executor.generate_latents(
        ["Pick up the cup"], **_options(_sample_data("forward_dynamics"), shift=VISION_SHIFT, num_steps=3)
    )
    assert isinstance(result, dict) and set(result) == {"vision"}
    assert [timestep for _, timestep in net.calls] == vision_schedule


def test_independent_action_schedule_requires_shift_action(tmp_path: Path) -> None:
    executor, _ = _executor(tmp_path, independent=True, shift_action=None)
    with pytest.raises(ValueError, match="explicit shift_action"):
        executor.generate_latents(["Pick up the cup"], **_options(_sample_data("wam"), shift=VISION_SHIFT))


@pytest.mark.parametrize("independent", [False, True], ids=["shared", "independent"])
@pytest.mark.parametrize("shift_action", [None, 1], ids=["no-shift-action", "shift-action"])
@pytest.mark.parametrize("uses_unipc", [True, False], ids=["unipc", "other-solver"])
def test_both_inference_entries_resolve_the_action_schedule_with_one_resolver(
    tmp_path: Path, independent: bool, shift_action: int | None, uses_unipc: bool
) -> None:
    """``generate_latents`` and ``generate_samples_from_batch`` must not drift: both end in ``_resolve_modality_shifts``.

    The latents entry's schedule decision (``_independent_action_schedule``) is compared with the resolver called the
    way ``generate_samples_from_batch`` calls it (explicit vision shift, no explicit action shift, noisy actions),
    for every combination of the opt-in flag, ``shift_action`` and solver.
    """
    executor, _ = _executor(tmp_path, independent=independent, shift_action=shift_action)
    sampler = executor.sampler if uses_unipc else FixedStepSampler(t_list=[1.0, 0.5, 0.0])
    spec = SimpleNamespace(vision_numel=4, numel=6)

    def reference() -> tuple[float, float | None]:
        return _resolve_modality_shifts(
            executor.pipeline.config.rectified_flow_training_config,
            shift=VISION_SHIFT,
            explicit_vision_shift=True,
            has_vision=True,
            has_noisy_actions=True,
            action_shift=None,
            uses_unipc=uses_unipc,
            has_velocity_postprocess=False,
            resolve_vision_shift=lambda: pytest.fail("an explicit vision shift is never re-resolved"),
        )

    def latents() -> Any:
        return executor._independent_action_schedule([spec], None, shift=VISION_SHIFT, sampler=sampler)

    try:
        expected = reference()
    except ValueError as error:
        with pytest.raises(ValueError, match=str(error)):
            latents()
        return
    schedule = latents()
    if expected[1] is None:
        assert schedule is None
    else:
        assert schedule is not None and schedule.shifts == (VISION_SHIFT, float(expected[1]))


def test_both_inference_entries_build_the_same_schedule_for_a_batch_of_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real B=2 run of ``generate_latents`` gets the schedule ``generate_samples_from_batch`` builds for that layout.

    The schedule ``generate_latents`` hands to the sampler is captured from a two-sample run. The reference is
    ``_action_inference_schedule`` (the ``generate_samples_from_batch`` entry) on the same two flat [vision | action]
    samples, sized from the vision latents the run returned and the padded action block of the checkpoint, so the
    per-sample lengths are checked rather than only the shared shifts.
    """
    executor, _ = _executor(tmp_path, independent=True)
    captured: list[Any] = []
    build = executor._independent_action_schedule

    def capture(*args: Any, **kwargs: Any) -> Any:
        schedule = build(*args, **kwargs)
        captured.append(schedule)
        return schedule

    monkeypatch.setattr(executor, "_independent_action_schedule", capture)
    samples = [_sample_data("wam", seed=5), _sample_data("wam", seed=6)]
    result = executor.generate_latents(
        ["Pick up the cup", "Put down the cup"], **_options(samples[0], seed=[3, 4], action=samples, shift=VISION_SHIFT)
    )
    assert isinstance(result, dict) and len(result["vision"]) == 2
    (latents_schedule,) = captured
    assert latents_schedule is not None

    vision = [latent.reshape(-1) for latent in result["vision"]]  # 2 x [V]
    action = [torch.zeros(CHUNK, MAX_ACTION_DIM) for _ in vision]  # 2 x [T,D_padded]
    clean = GenerationDataClean(
        batch_size=2,
        is_image_batch=False,
        x0_tokens_vision=[latent.reshape(1, *latent.shape[1:]) for latent in result["vision"]],
        x0_tokens_action=action,
    )
    noise = [torch.cat((v, a.flatten())) for v, a in zip(vision, action, strict=True)]  # 2 x [V + T*D_padded]
    _, reference = executor._action_inference_schedule(
        data_batch={},
        gen_data_clean=clean,
        sequence_plans=[SequencePlan(has_text=True, has_vision=True, has_action=True)] * 2,
        initial_noise=noise,
        has_noisy_actions=True,
        shift=VISION_SHIFT,
        explicit_vision_shift=True,
        action_shift=None,
        scheduler_type="unipc",
        sampler=executor.sampler,
        velocity_postprocess=None,
    )
    assert reference is not None
    assert len(latents_schedule.lengths) == 2
    assert latents_schedule.shifts == reference.shifts == (VISION_SHIFT, ACTION_SHIFT)
    assert latents_schedule.lengths == reference.lengths


def test_independent_action_schedule_refuses_an_explicit_fixed_step_sampler(tmp_path: Path) -> None:
    """A distilled fixed-step solver has no per-modality schedule: the call is refused, not silently run on one."""
    executor, _ = _executor(tmp_path, independent=True)
    options = _options(_sample_data("wam"), shift=VISION_SHIFT)
    with pytest.raises(ValueError, match="requires UniPC"):
        executor.generate_latents(["Pick up the cup"], **options, sampler=FixedStepSampler(t_list=[1.0, 0.5, 0.0]))


# ---- two FSDP shard ranks: the refusal is collective-safe -----------------------------------------------------------
#
# Both ranks hold an ``independent_action_schedule`` checkpoint without ``shift_action`` and share one dp_shard=2 group.
# Rank 0 asks for WAM (noisy actions, refused: no action shift), rank 1 for forward dynamics (no noisy actions, allowed).
# Rank 1 must refuse too, before any shard collective; otherwise it enters the denoiser's shard-group reductions
# alone and stalls until the process-group timeout.


def _shard_refusal_worker(rank: int, directory: str) -> None:
    root = Path(directory)
    os.environ.update(RANK=str(rank), WORLD_SIZE="2", LOCAL_RANK=str(rank))
    dist.init_process_group(
        "gloo", init_method=f"file://{root / 'gloo-init'}", rank=rank, world_size=2, timeout=timedelta(seconds=15)
    )
    report: dict[str, Any] = {"rank": rank}
    try:
        net = _ActionDenoiser()
        net.parallel_dims = dims = ParallelDims(  # type: ignore[attr-defined]
            world_size=2, dp_shard=2, dp_replicate=1, cp=1, cfgp=1, enable_inference_mode=True
        )
        dims.build_meshes(device_type="cpu")
        executor, _ = _executor(root / f"rank-{rank}", independent=True, shift_action=None, net=net)
        mode = "wam" if rank == 0 else "forward_dynamics"
        started = time.monotonic()
        try:
            executor.generate_latents(["Pick up the cup"], **_options(_sample_data(mode), shift=VISION_SHIFT))
            report["outcome"] = "ok"
        except Exception as error:  # recorded so the test process can assert on it
            report["outcome"] = f"{type(error).__name__}: {error}"
        report.update(seconds=time.monotonic() - started, forwards=len(net.calls))
    finally:
        (root / f"rank-{rank}.json").write_text(json.dumps(report))
        dist.destroy_process_group()


def test_independent_action_refusal_is_agreed_across_fsdp_shard_ranks(tmp_path: Path) -> None:
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    context = mp.spawn(_shard_refusal_worker, args=(str(tmp_path),), nprocs=2, join=False)
    try:
        deadline = time.monotonic() + 180
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail("The two shard ranks did not finish within 180 seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
    wam, forward_dynamics = (json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in range(2))
    assert wam["outcome"].startswith("ValueError: Independent action inference requires an explicit shift_action")
    assert forward_dynamics["outcome"].startswith(
        "ValueError: Independent action inference was refused on another FSDP shard rank"
    ), forward_dynamics["outcome"]
    # Both refuse before the denoiser runs, and well inside the 15 s process-group timeout (no stall).
    assert wam["forwards"] == forward_dynamics["forwards"] == 0
    assert max(wam["seconds"], forward_dynamics["seconds"]) < 10
