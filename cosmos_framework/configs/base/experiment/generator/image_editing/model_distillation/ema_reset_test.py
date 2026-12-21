# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""The requested EMA reset copies once and preserves same-experiment recovery."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cosmos_framework.checkpoint.dcp import DistributedCheckpointer
from cosmos_framework.configs.base.experiment.generator.image_editing.model_distillation.ema_reset import (
    EMAResetDistributedCheckpointer,
    initialize_ema,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_reset_and_recovery_preserve_the_requested_states() -> None:
    regular = torch.nn.Linear(2, 2)
    ema = torch.nn.Linear(2, 2)
    regular.register_buffer("counter", torch.tensor([7]))  # [1]
    ema.register_buffer("counter", torch.tensor([0]))  # [1]
    model = SimpleNamespace(
        net=regular,
        net_ema=ema,
        config=SimpleNamespace(ema=SimpleNamespace(iteration_shift=-741260)),
        net_ema_worker=SimpleNamespace(
            copy_to=lambda src_model, tgt_model: tgt_model.load_state_dict(src_model.state_dict())
        ),
    )
    receipt = initialize_ema(model, 741260, warm_start=True)
    assert receipt["local_ema_equals_regular"]
    assert all(torch.equal(value, ema.state_dict()[key]) for key, value in regular.state_dict().items())
    with torch.no_grad():
        regular.weight.add_(1)  # [2,2]
    saved = ema.weight.detach().clone()  # [2,2]
    for iteration in (746260, 767260, 779260, 781260):
        assert initialize_ema(model, iteration, warm_start=False)["saved_ema_preserved"]
        assert torch.equal(ema.weight, saved)
    with pytest.raises(ValueError, match="only at production"):
        initialize_ema(model, 746260, warm_start=True)


def test_restore_receipts_are_distinct_across_workers_and_attempts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = SimpleNamespace(warm_start=False, path="/checkpoints/iter_000741270")

    def load_state(*_args: object, **_kwargs: object) -> int:
        return 741270

    monkeypatch.setattr(DistributedCheckpointer, "load", load_state)
    monkeypatch.setattr(EMAResetDistributedCheckpointer, "keys_to_resume_during_load", lambda _self: (set(), source))
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: int(os.environ["RANK"]))
    monkeypatch.setenv("SLURM_PROCID", "0")
    monkeypatch.setenv("SLURM_LOG_DIR", str(tmp_path))
    model = SimpleNamespace(config=SimpleNamespace(ema=SimpleNamespace(iteration_shift=-741260, rate=0.99)))
    scheduler = SimpleNamespace(
        schedulers=[
            SimpleNamespace(
                last_epoch=741270,
                base_lrs=[1e-4],
                lr_lambdas=[lambda _iteration: 1.0],
                optimizer=SimpleNamespace(param_groups=[{"lr": 1e-4}]),
            )
        ]
    )
    checkpointer = object.__new__(EMAResetDistributedCheckpointer)
    for attempt in range(2):
        monkeypatch.setenv("TORCHELASTIC_RESTART_COUNT", str(attempt))
        for rank in range(4):
            monkeypatch.setenv("RANK", str(rank))
            assert checkpointer.load(model, scheduler=scheduler) == 741270

    for attempt in range(2):
        for rank in range(4):
            receipt = json.loads((tmp_path / f"ema-reset-rank-{rank}-attempt-{attempt}.json").read_text())
            assert receipt["rank"] == rank
            assert receipt["restart_attempt"] == attempt
            assert receipt["saved_ema_preserved"] is True

    # A repeated restore for the same worker and attempt must not replace its audit receipt.
    with pytest.raises(FileExistsError):
        checkpointer.load(model, scheduler=scheduler)
