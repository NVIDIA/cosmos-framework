# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""FusedAdam fp32 master weights through the causal-policy trainers' checkpoints (`OptimizerConfig.checkpoint_master_weights`).

Both `rl.trainer_backend` values are covered: the posttrain engine (`LLMTrainer`) and the embedded framework
Trainer (`FrameworkTrainer`), which extracts and restores the optimizer state through the framework's state ports
but checkpoints it through the same posttrain transaction, so the masters must survive identically on both.

Every case runs real ranks -- the framework's Transformer Engine FusedAdam on a bf16 FSDP2 net over NCCL -- as
separate process generations:
a continuous reference run, a run that saves at step `SAVE_AT` and keeps going, and a FRESH generation that
loads that checkpoint and finishes. The learning rate sits below bf16 resolution of the weights, so the
masters carry updates the bf16 parameters cannot show. With the switch on, every rank's master shard,
moments and bf16 parameter shard at the last step equal the continuous run's bit for bit; off (the default,
cosmos-rl's semantics) resume rebuilds the masters from bf16 and diverges.
"""

from __future__ import annotations

import functools
import logging
import traceback
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

STEPS, SAVE_AT, LR = 6, 3, 1e-4
KEYS = ("params", "exp_avg", "exp_avg_sq", "master")


def _local(tensor: Any) -> Any:
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


def _objective(net: Any, batch: list[int]) -> tuple[Any, dict[str, float]]:
    import torch.distributed as dist

    (step,) = batch
    generator = torch.Generator().manual_seed(1000 * step + dist.get_rank())
    inputs = torch.randn(8, 64, generator=generator).to("cuda", torch.bfloat16)  # [8,64]
    loss = net(inputs).float().square().mean()  # []
    return loss, {"loss": float(loss.detach())}


def _snapshot(optimizer: Any) -> dict[str, list[bytes]]:
    """This rank's local shards as raw bytes, in optimizer order (bytes cross the process boundary safely)."""
    from cosmos_framework.posttrain.utils.fused_adam import MASTER_KEY  # the key both implementations use

    out: dict[str, list[bytes]] = {key: [] for key in KEYS}
    for group_index, group in enumerate(optimizer.param_groups):
        for param_index, param in enumerate(group["params"]):
            state = optimizer.state[param]
            master = (
                state[MASTER_KEY]
                if optimizer.masters_in_state
                else optimizer.param_groups_master[group_index]["params"][param_index]
            )
            for key, value in zip(KEYS, (param, state["exp_avg"], state["exp_avg_sq"], master), strict=True):
                out[key].append(_local(value).detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return out


def _run(rank: int, world: int, rendezvous: str, case: dict[str, Any]) -> dict[str, Any]:
    import torch.distributed as dist
    import torch.nn as nn
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    from cosmos_framework.posttrain.algorithm.primitives.objective import Objective, Reduction
    from cosmos_framework.posttrain.config.build import build_optimizer
    from cosmos_framework.posttrain.config.rl import OptimizerConfig
    from cosmos_framework.posttrain.roles.trainer.factory import causal_trainer_type

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{rendezvous}", rank=rank, world_size=world, device_id=torch.device("cuda", rank)
    )
    try:
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(64, 96), nn.Tanh(), nn.Linear(96, 32)).to("cuda", torch.bfloat16)
        if world > 1:
            mesh = init_device_mesh("cuda", (world,))
            fully_shard(model[0], mesh=mesh)
            fully_shard(model[2], mesh=mesh)
            fully_shard(model, mesh=mesh)
        optimizer = build_optimizer(
            model,
            OptimizerConfig(name="fusedadam", impl=case["impl"], lr=LR, checkpoint_master_weights=case["on"]),
        )
        trainer = causal_trainer_type(case["backend"])(
            model, Objective(_objective, reduction=Reduction.MEAN), optimizer, checkpoint_format=case["layout"]
        )
        warnings: list[str] = []
        handler = logging.Handler(logging.WARNING)
        handler.emit = lambda record: warnings.append(record.getMessage())  # type: ignore[method-assign]
        logging.getLogger("posttrain").addHandler(handler)
        # The optimizer is the framework's FusedAdam: its rebuilt-masters warning goes to the framework's loguru
        # logger, not to the posttrain logger, so both are captured.
        from cosmos_framework.runtime.logging import log as framework_log

        sink = framework_log.logger.add(lambda message: warnings.append(message.record["message"]), level="WARNING")
        first = 1
        if case["mode"] == "resume":
            assert trainer.load(case["checkpoint"]) == SAVE_AT
            first = SAVE_AT + 1
        for step in range(first, case["stop"] + 1):
            trainer.train([step])
            if case["mode"] == "save" and step == SAVE_AT:
                if case["offload"]:
                    assert trainer.offload() > 0
                trainer.save(case["checkpoint"])
                trainer.finalize_checkpoints()
        logging.getLogger("posttrain").removeHandler(handler)
        framework_log.logger.remove(sink)
        return {"shards": _snapshot(optimizer), "warnings": warnings}
    finally:
        dist.destroy_process_group()


def _rank(rank: int, world: int, rendezvous: str, queue: Any, case: dict[str, Any]) -> None:
    try:
        queue.put((rank, _run(rank, world, rendezvous, case)))
    except BaseException:
        queue.put((rank, {"worker_error": traceback.format_exc()}))


def _generation_with(tmp: Path, label: str, world: int, **case: Any) -> dict[int, dict[str, Any]]:
    from cosmos_framework.posttrain.tests.helpers.distributed import run_spawned_ranks

    case = {
        "backend": "posttrain",
        "on": True,
        "layout": "dcp",
        "mode": "reference",
        "offload": False,
        "checkpoint": None,
        "impl": "",
        "stop": STEPS,
        **case,
    }
    return run_spawned_ranks(
        _rank,
        world_size=world,
        rendezvous_path=tmp / f"{label}.rendezvous",
        args=(case,),
        timeout_seconds=300.0,
        context=label,
    )


def _differing(expected: dict[int, dict[str, Any]], actual: dict[int, dict[str, Any]]) -> list[str]:
    """`rank/key[index]` of every local shard that is not bitwise equal."""
    return [
        f"{rank}/{key}[{index}]"
        for rank in expected
        for key in KEYS
        for index, (a, b) in enumerate(zip(expected[rank]["shards"][key], actual[rank]["shards"][key], strict=True))
        if a != b
    ]


@pytest.fixture(scope="module")
def world() -> int:
    pytest.importorskip("transformer_engine")
    if torch.cuda.device_count() < 2:
        pytest.skip("needs at least two GPUs")
    return min(4, torch.cuda.device_count())


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.parametrize("backend", ["posttrain", "framework"])
def test_masters_resume_exactly_through_every_checkpoint_layout(tmp_path: Path, world: int, backend: str) -> None:
    _generation = functools.partial(_generation_with, backend=backend)
    reference = _generation(tmp_path, "reference", world)
    # The switch moves the masters, not the arithmetic: off and on train identically.
    assert not _differing(reference, _generation(tmp_path, "reference-off", world, on=False))

    for label, layout, offload in (("dcp-offloaded", "dcp", True), ("mixed", "consolidated", False)):
        checkpoint = str(tmp_path / label / f"iter_{SAVE_AT:06d}")
        saved = _generation(
            tmp_path, f"{label}-save", world, mode="save", layout=layout, offload=offload, checkpoint=checkpoint
        )
        assert not _differing(reference, saved), f"{label}: saving changed training"
        resumed = _generation(tmp_path, f"{label}-resume", world, mode="resume", layout=layout, checkpoint=checkpoint)
        assert not _differing(reference, resumed), f"{label}: resume is not exact"
        assert not any(result["warnings"] for result in resumed.values())
    assert (tmp_path / "mixed" / f"iter_{SAVE_AT:06d}" / "optim" / ".metadata").is_file()

    # One unsharded rank writes plain `optim.pt`, read back by `FusedAdam.load_state_dict` alone.
    single = _generation(tmp_path, "single", 1)
    checkpoint = str(tmp_path / "single" / f"iter_{SAVE_AT:06d}")
    _generation(tmp_path, "single-save", 1, mode="save", layout="consolidated", checkpoint=checkpoint)
    assert (tmp_path / "single" / f"iter_{SAVE_AT:06d}" / "optim.pt").is_file()
    resumed = _generation(tmp_path, "single-resume", 1, mode="resume", layout="consolidated", checkpoint=checkpoint)
    assert not _differing(single, resumed), "unsharded: resume is not exact"


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.parametrize("backend", ["posttrain", "framework"])
def test_masters_off_resume_diverges_and_an_old_checkpoint_rebuilds_with_a_warning(
    tmp_path: Path, world: int, backend: str
) -> None:
    _generation = functools.partial(_generation_with, backend=backend)
    reference = _generation(tmp_path, "reference", world, on=False)
    checkpoint = str(tmp_path / "off" / f"iter_{SAVE_AT:06d}")
    _generation(tmp_path, "off-save", world, on=False, mode="save", checkpoint=checkpoint)

    # The default is today's behavior: the masters come back as bf16 values and the run drifts.
    resumed = _generation(tmp_path, "off-resume", world, on=False, mode="resume", checkpoint=checkpoint)
    assert any("/master[" in shard for shard in _differing(reference, resumed))
    assert not any(result["warnings"] for result in resumed.values())

    # The same checkpoint resumed with the switch on: it has no masters, so they are rebuilt, and said so.
    upgraded = _generation(tmp_path, "on-resume", world, mode="resume", checkpoint=checkpoint)
    assert any("/master[" in shard for shard in _differing(reference, upgraded))
    for result in upgraded.values():
        # Either of the framework FusedAdam's two rebuild warnings (load template hook or `load_state_dict`).
        assert any(
            "not exact" in message.lower() or "not an exact resume" in message.lower() for message in result["warnings"]
        ), result["warnings"]


def _max_abs_diff(expected: dict[int, dict[str, Any]], actual: dict[int, dict[str, Any]], key: str) -> float:
    """Largest elementwise difference between two generations' fp32 shards of ``key`` (``master`` or the moments)."""
    import numpy as np

    worst = 0.0
    for rank in expected:
        for a, b in zip(expected[rank]["shards"][key], actual[rank]["shards"][key], strict=True):
            if a:
                worst = max(worst, float(np.abs(np.frombuffer(a, np.float32) - np.frombuffer(b, np.float32)).max()))
    return worst


@pytest.fixture(scope="module")
def world_with_apex(world: int) -> int:
    pytest.importorskip("apex")
    return world


@pytest.mark.L1
@pytest.mark.GPU
@pytest.mark.parametrize("backend", ["posttrain", "framework"])
def test_the_deprecated_apex_route_and_the_default_load_each_other(
    tmp_path: Path, world_with_apex: int, backend: str
) -> None:
    """The explicit `impl="apex"` route (posttrain's wrapper, kept for existing jobs) and the default TE
    implementation share the `master_param` state key: a checkpoint written by either loads into the other exactly,
    so an existing apex run switches to the default and keeps its masters, and a TE run can fall back; the two
    kernels agree on the arithmetic to fp32 rounding."""
    world = world_with_apex
    _generation = functools.partial(_generation_with, backend=backend)
    _apex_generation = functools.partial(_generation_with, backend=backend, impl="apex")
    reference = _generation(tmp_path, "te-reference", world)

    # Cross-implementation loads: the state a run saved at SAVE_AT is what the other implementation holds right after
    # its load (`stop=SAVE_AT`: no further step), masters included, with no rebuild warning either way.
    apex_checkpoint = str(tmp_path / "apex" / f"iter_{SAVE_AT:06d}")
    at_apex_save = _apex_generation(tmp_path, "apex-save", world, mode="save", checkpoint=apex_checkpoint, stop=SAVE_AT)
    te_loaded = _generation(tmp_path, "te-loads-apex", world, mode="resume", checkpoint=apex_checkpoint, stop=SAVE_AT)
    assert not _differing(at_apex_save, te_loaded), "the TE implementation did not take the apex masters as saved"
    assert not any(result["warnings"] for result in te_loaded.values())
    te_checkpoint = str(tmp_path / "te" / f"iter_{SAVE_AT:06d}")
    at_te_save = _generation(tmp_path, "te-save-stop", world, mode="save", checkpoint=te_checkpoint, stop=SAVE_AT)
    apex_loaded = _apex_generation(
        tmp_path, "apex-loads-te", world, mode="resume", checkpoint=te_checkpoint, stop=SAVE_AT
    )
    assert not _differing(at_te_save, apex_loaded), "the apex implementation did not take the TE masters as saved"
    assert not any("rebuilt" in message for result in apex_loaded.values() for message in result["warnings"])

    # Numerics: the two kernels implement the same update; over STEPS steps the fp32 masters agree to rounding.
    apex_reference = _apex_generation(tmp_path, "apex-reference", world)
    assert _max_abs_diff(apex_reference, reference, "master") <= 1e-6
    assert _max_abs_diff(apex_reference, reference, "exp_avg") <= 1e-6
