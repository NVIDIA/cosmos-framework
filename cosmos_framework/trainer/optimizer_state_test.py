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
"""The optimizer state dict is complete from the first save, even for parameters the data never exercises."""

import pytest
import torch

from cosmos_framework.trainer.optimizer_state import eager_init_optimizer_state

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _model() -> tuple[torch.nn.Module, torch.nn.Parameter, torch.nn.Parameter]:
    model = torch.nn.ModuleDict({"used": torch.nn.Linear(4, 2), "unused": torch.nn.Linear(3, 2)})
    return model, model["used"].weight, model["unused"].weight


@pytest.mark.parametrize("fused", [False, True])
def test_unused_parameters_get_optimizer_state_before_the_first_step(fused: bool) -> None:
    model, used, unused = _model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=fused, foreach=None if fused else False)
    model["used"](torch.randn(5, 4)).sum().backward()  # the unused module receives no gradient
    assert unused.grad is None

    eager_init_optimizer_state(optimizer, "optimizer")
    optimizer.step()

    for param in (used, unused):
        state = optimizer.state[param]
        assert set(state) >= {"exp_avg", "exp_avg_sq", "step"}
        assert state["exp_avg"].shape == param.shape
    # The untouched parameter keeps zero moments and did not move; the exercised one did.
    assert torch.count_nonzero(optimizer.state[unused]["exp_avg"]) == 0
    assert torch.count_nonzero(optimizer.state[used]["exp_avg"]) > 0
    saved = optimizer.state_dict()["state"]
    assert len(saved) == len(list(model.parameters()))


def test_eager_init_is_idempotent_and_keeps_existing_state() -> None:
    model, used, _ = _model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
    model["used"](torch.randn(5, 4)).sum().backward()
    optimizer.step()
    before = optimizer.state[used]["exp_avg"].clone()
    eager_init_optimizer_state(optimizer, "optimizer")
    torch.testing.assert_close(optimizer.state[used]["exp_avg"], before)


class _MuonLike(torch.optim.Optimizer):
    """Owns its state layout (momentum buffers), like MuonWithAuxAdamW / AdamH: eager init defers to it."""

    def __init__(self, params) -> None:
        super().__init__(params, {"lr": 1e-3})
        self.initialized = 0

    @torch.no_grad()
    def initialize_state_for_checkpoint(self) -> None:
        self.initialized += 1
        for group in self.param_groups:
            for param in group["params"]:
                self.state[param].setdefault("momentum_buffer", torch.zeros_like(param).float())

    def step(self, closure=None):  # pragma: no cover - not exercised
        return None


class Dion2WithAuxAdamW(torch.optim.Optimizer):
    """Same name as the production optimizer, no checkpoint initializer, not Adam-family: eager init leaves it alone."""

    def step(self, closure=None):  # pragma: no cover - not exercised
        return None


def test_an_optimizer_with_its_own_initializer_is_asked_instead_of_getting_adam_state() -> None:
    model, used, _ = _model()
    optimizer = _MuonLike(model.parameters())
    eager_init_optimizer_state(optimizer, "optimizer")
    assert optimizer.initialized == 1
    assert set(optimizer.state[used]) == {"momentum_buffer"}


@pytest.mark.parametrize(
    "make",
    [
        lambda params: torch.optim.SGD(params, lr=0.1),
        lambda params: Dion2WithAuxAdamW(params, {"lr": 0.1}),
        lambda params: torch.optim.Adamax(params, lr=0.1),  # exp_inf is its own
        lambda params: torch.optim.NAdam(params, lr=0.1),  # mu_product is its own
    ],
)
def test_non_adam_optimizers_without_an_initializer_are_left_untouched(make) -> None:
    model, used, unused = _model()
    optimizer = make(model.parameters())
    eager_init_optimizer_state(optimizer, "optimizer")
    assert not optimizer.state[used] and not optimizer.state[unused]


@pytest.mark.parametrize("error", [RuntimeError("invalid checkpoint"), torch.OutOfMemoryError("out of memory")])
def test_owned_initializer_propagates_original_failure(monkeypatch, error):
    optimizer = _MuonLike(torch.nn.Linear(2, 1).parameters())

    def fail():
        raise error

    monkeypatch.setattr(optimizer, "initialize_state_for_checkpoint", fail)
    with pytest.raises(type(error)) as caught:
        eager_init_optimizer_state(optimizer, "optimizer")
    assert caught.value is error


def test_uncategorized_optimizer_can_retry(monkeypatch):
    from cosmos_framework.trainer.optimizer_state import UncategorizedMuonParametersError

    optimizer = _MuonLike(torch.nn.Linear(2, 1).parameters())
    initialize = optimizer.initialize_state_for_checkpoint

    def defer_once():
        monkeypatch.setattr(optimizer, "initialize_state_for_checkpoint", initialize)
        raise UncategorizedMuonParametersError("not categorized")

    monkeypatch.setattr(optimizer, "initialize_state_for_checkpoint", defer_once)
    assert not eager_init_optimizer_state(optimizer, "optimizer")
    assert not optimizer.state
    assert eager_init_optimizer_state(optimizer, "optimizer")
    assert optimizer.initialized == 1


def _cpu_adamw():
    params = [torch.nn.Parameter(torch.tensor([1.0, -1.0])), torch.nn.Parameter(torch.tensor([2.0, 3.0]))]
    return params, torch.optim.AdamW(params, lr=0.01, foreach=False)


def test_default_adamw_resume_two_updates(tmp_path):
    from types import SimpleNamespace

    from cosmos_framework.configs.base.config import TrainerConfig
    from cosmos_framework.trainer.trainer import Trainer

    params, optimizer = _cpu_adamw()
    params[0].grad = torch.tensor([0.5, -0.125])
    optimizer.step()
    assert params[1] not in optimizer.state
    checkpoint = tmp_path / "partial.pt"
    torch.save({"weights": [p.detach() for p in params], "optimizer": optimizer.state_dict()}, checkpoint)

    def restore():
        params, opt = _cpu_adamw()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        with torch.no_grad():
            for param, weight in zip(params, state["weights"], strict=True):
                param.copy_(weight)
        opt.load_state_dict(state["optimizer"])
        return params, opt

    expected, reference = restore()
    actual, candidate = restore()
    trainer = Trainer.__new__(Trainer)
    trainer._eager_init_enabled = TrainerConfig().eager_init_optimizer_state
    trainer._eager_init_done = False
    trainer.optimizer = candidate
    trainer.scheduler = None
    trainer.grad_scaler = torch.amp.GradScaler("cpu", enabled=False)
    trainer._step_output = {}
    trainer.executor = SimpleNamespace(
        run_update_stage=lambda fn, *, stage: fn(),
        on_after_optimizer_step=lambda *args: None,
        should_step_scheduler=lambda *args, **kwargs: False,
    )
    for iteration in (1, 2):
        for active, delayed in (expected, actual):
            active.grad = torch.tensor([-0.25, 0.375])
            delayed.grad = None if iteration == 1 else torch.tensor([0.125, -0.75])
        reference.step()
        trainer._optimizer_step(iteration)
        for index, (ref, got) in enumerate(zip(expected, actual, strict=True)):
            torch.testing.assert_close(got, ref, atol=0, rtol=0)
            assert (ref in reference.state) == (got in candidate.state) == (index == 0 or iteration == 2)
            if ref in reference.state:
                assert reference.state[ref].keys() == candidate.state[got].keys() == {"step", "exp_avg", "exp_avg_sq"}
                for key, value in reference.state[ref].items():
                    torch.testing.assert_close(candidate.state[got][key], value, atol=0, rtol=0)
