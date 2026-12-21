# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Tests for grad_clip._fused_nan_to_num plus the GradClip hot-path behavior.

``_fused_nan_to_num`` must run EAGER (not @torch.compile): a compiled Triton nan_to_num kernel is
GPU-only and crashes when any grad is a CPU tensor ("Pointer argument cannot be accessed from
Triton" / static-launcher stream=0 invalid argument), which is exactly what broke replay-TF +
torch.compile at 720. Running these assertions on CPU tensors would fail if the @torch.compile
decorator were reintroduced.

The GradClip tests pin the two properties that keep the callback off the critical path: the module
tree is walked once rather than per optimizer step, and gradients are only sanitized on the steps
where the computed norm is non-finite.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from cosmos_framework.callbacks import grad_clip as grad_clip_module
from cosmos_framework.callbacks.grad_clip import (
    GradClip,
    _fused_nan_to_num,
    _group_params_by_mesh,
    _total_norm_by_mesh,
)


class _WalkCountingModel(torch.nn.Module):
    """Records how many times ``parameters()`` is iterated."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(4, 4, bias=False)
        self.walks = 0

    def parameters(self, recurse: bool = True):  # type: ignore[override]
        self.walks += 1
        return super().parameters(recurse)


def _callback(
    clip_norm: float = 1.0,
    force_finite: bool = True,
    error_if_nonfinite: bool = False,
    release_cuda_cache_before_first_step: bool = False,
) -> GradClip:
    callback = GradClip(
        clip_norm=clip_norm,
        force_finite=force_finite,
        error_if_nonfinite=error_if_nonfinite,
        release_cuda_cache_before_first_step=release_cuda_cache_before_first_step,
    )
    # CallBackGroup normally injects this; on_training_step_end reads
    # trainer.logging_iter to decide when to flush the windowed accumulators.
    callback.config = SimpleNamespace(trainer=SimpleNamespace(logging_iter=100))
    return callback


def _step(callback: GradClip, model: torch.nn.Module, iteration: int = 1) -> None:
    callback.on_before_optimizer_step(model, None, None, None, iteration=iteration)


@pytest.mark.L0
@pytest.mark.CPU
def test_fused_nan_to_num_sanitizes_cpu_grads_in_place():
    g = torch.tensor([float("nan"), float("inf"), float("-inf"), 1.5], device="cpu")
    _fused_nan_to_num([g])
    assert torch.equal(g, torch.tensor([0.0, 0.0, 0.0, 1.5]))


@pytest.mark.L0
@pytest.mark.CPU
def test_fused_nan_to_num_skips_non_float_grads():
    f = torch.tensor([float("nan"), 2.0])
    i = torch.tensor([1, 2], dtype=torch.int64)  # non-floating-point -> skipped, left untouched
    _fused_nan_to_num([f, i])
    assert torch.equal(f, torch.tensor([0.0, 2.0]))
    assert torch.equal(i, torch.tensor([1, 2], dtype=torch.int64))


@pytest.mark.L0
@pytest.mark.CPU
def test_group_params_by_mesh_buckets_plain_params_under_default():
    params = [torch.zeros(2), torch.zeros(3)]
    grouped = _group_params_by_mesh(params)
    assert list(grouped) == ["default"]
    assert grouped["default"] == params


@pytest.mark.L0
@pytest.mark.CPU
def test_params_without_grad_are_excluded_from_the_groups():
    model = torch.nn.Linear(4, 4)
    model.weight.grad = torch.ones_like(model.weight)  # bias deliberately left without a grad

    callback = _callback()
    _step(callback, model)

    assert model.bias.grad is None
    # Only the grad-carrying param was measured, so the norm is the weight's alone.
    recorded = callback._states[""]["default"]
    assert recorded.state is not None
    torch.testing.assert_close(recorded.state, torch.linalg.vector_norm(torch.ones(4, 4)))


@pytest.mark.L0
@pytest.mark.CPU
def test_norm_across_mesh_groups_combines_scalars_without_reshaping():
    first = torch.nn.Parameter(torch.zeros(4))
    first.grad = torch.full((4,), 3.0)  # norm 6
    second = torch.nn.Parameter(torch.zeros(4))
    second.grad = torch.full((4,), 4.0)  # norm 8

    total_norm, per_mesh_norms = _total_norm_by_mesh({"a": [first], "b": [second]}, foreach=True)

    assert total_norm.shape == torch.Size([])
    for norm in per_mesh_norms.values():
        assert norm.shape == torch.Size([])
    torch.testing.assert_close(per_mesh_norms["a"], torch.tensor(6.0))
    torch.testing.assert_close(per_mesh_norms["b"], torch.tensor(8.0))
    # sqrt(6^2 + 8^2); the per-mesh norms must survive the in-place pow.
    torch.testing.assert_close(total_norm, torch.tensor(10.0))


@pytest.mark.L0
@pytest.mark.CPU
def test_error_if_nonfinite_checks_combined_mesh_norm(monkeypatch: pytest.MonkeyPatch) -> None:
    param = torch.nn.Parameter(torch.zeros(1))
    param.grad = torch.ones(1)
    mesh_norms = iter((torch.tensor(2e19), torch.tensor(2e19)))

    def _finite_mesh_norm(*args: object, **kwargs: object) -> torch.Tensor:
        del args, kwargs
        return next(mesh_norms)

    monkeypatch.setattr(grad_clip_module, "_mesh_group_norm", _finite_mesh_norm)

    with pytest.raises(RuntimeError, match="is non-finite"):
        _total_norm_by_mesh({"a": [param], "b": [param]}, error_if_nonfinite=True, foreach=True)


@pytest.mark.L0
@pytest.mark.CPU
def test_norm_without_any_mesh_group_is_rejected():
    # GradClip returns before this call on a no-grad step; any other caller gets a
    # named error instead of an IndexError from the single-group path.
    with pytest.raises(ValueError, match="no mesh groups"):
        _total_norm_by_mesh({}, foreach=True)


@pytest.mark.L0
@pytest.mark.CPU
def test_norm_of_a_group_with_a_gradless_parameter_is_rejected():
    # GradClip drops gradless parameters before this call; any other caller gets a named
    # error instead of a None reaching the norm kernels.
    with_grad = torch.nn.Parameter(torch.zeros(2))
    with_grad.grad = torch.ones(2)
    without_grad = torch.nn.Parameter(torch.zeros(2))
    with pytest.raises(ValueError, match="without a gradient"):
        _total_norm_by_mesh({"default": [with_grad, without_grad]}, foreach=True)


@pytest.mark.L0
@pytest.mark.CPU
def test_module_tree_is_walked_once_across_steps():
    model = _WalkCountingModel()
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    model.walks = 0  # discard the walk used to seed grads

    callback = _callback()
    _step(callback, model, iteration=1)
    _step(callback, model, iteration=2)

    assert model.walks == 1, "GradClip must cache the parameter walk instead of redoing it per step"


@pytest.mark.L0
@pytest.mark.CPU
def test_reusing_one_callback_across_models_raises():
    first = torch.nn.Linear(4, 4, bias=False)
    second = torch.nn.Linear(4, 4, bias=False)
    for model in (first, second):
        model.weight.grad = torch.ones_like(model.weight)

    callback = _callback()
    _step(callback, first)

    # Serving `second` from `first`'s cache would clip the wrong parameter set.
    with pytest.raises(RuntimeError, match="different model parts"):
        _step(callback, second)


@pytest.mark.L0
@pytest.mark.CPU
def test_finite_grads_never_touch_nan_to_num(monkeypatch: pytest.MonkeyPatch):
    model = torch.nn.Linear(4, 4, bias=False)
    model.weight.grad = torch.full_like(model.weight, 0.5)

    calls = 0

    def _counting_nan_to_num(grads: list[torch.Tensor]) -> None:
        nonlocal calls
        calls += 1

    monkeypatch.setattr(grad_clip_module, "_fused_nan_to_num", _counting_nan_to_num)
    _step(_callback(), model)

    assert calls == 0, "the finite path must not issue per-tensor nan_to_num"


@pytest.mark.L0
@pytest.mark.CPU
def test_non_finite_grads_are_sanitized_and_renormalized():
    model = torch.nn.Linear(2, 2, bias=False)
    model.weight.grad = torch.tensor([[float("nan"), 1.0], [float("inf"), 1.0]])

    callback = _callback(clip_norm=1.0)
    _step(callback, model)

    assert torch.isfinite(model.weight.grad).all()
    assert model.weight.grad[0, 0] == 0.0
    assert model.weight.grad[1, 0] == 0.0
    # sqrt(1 + 1) > clip_norm, so the surviving entries are scaled down, not zeroed.
    assert 0.0 < model.weight.grad[0, 1] < 1.0
    # The logged global norm is measured after sanitization, so it must be finite.
    recorded = callback._states[""]["global"]
    assert recorded.state is not None and torch.isfinite(recorded.state).all()


@pytest.mark.L0
@pytest.mark.CPU
def test_error_if_nonfinite_raises_before_sanitization_or_clipping() -> None:
    model = torch.nn.Linear(2, 2, bias=False)
    model.weight.grad = torch.tensor([[float("nan"), 1.0], [2.0, 1.0]])

    callback = _callback(force_finite=True, error_if_nonfinite=True)
    with pytest.raises(RuntimeError, match="is non-finite"):
        _step(callback, model, iteration=7)

    assert torch.isnan(model.weight.grad[0, 0])
    assert model.weight.grad[0, 1] == 1.0


@pytest.mark.L0
@pytest.mark.CPU
def test_force_finite_false_leaves_non_finite_grads_alone(monkeypatch: pytest.MonkeyPatch):
    model = torch.nn.Linear(2, 2, bias=False)
    model.weight.grad = torch.tensor([[float("nan"), 1.0], [2.0, 1.0]])

    def _unexpected(grads: list[torch.Tensor]) -> None:
        raise AssertionError("force_finite=False must never sanitize grads")

    monkeypatch.setattr(grad_clip_module, "_fused_nan_to_num", _unexpected)
    _step(_callback(force_finite=False), model)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("enabled", [False, True])
def test_first_step_cache_release_precedes_norm_and_preserves_clipping(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    model = torch.nn.Linear(4, 4, bias=False)
    callback = _callback(release_cuda_cache_before_first_step=enabled)
    events: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("cache_release"))
    original_norm = grad_clip_module._total_norm_by_mesh

    def recorded_norm(
        parameters_by_mesh: dict[str, list[torch.Tensor]],
        norm_type: float = 2.0,
        error_if_nonfinite: bool = False,
        foreach: bool | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        events.append("norm")
        return original_norm(parameters_by_mesh, norm_type, error_if_nonfinite, foreach)

    monkeypatch.setattr(grad_clip_module, "_total_norm_by_mesh", recorded_norm)
    for iteration in (1, 2):
        model.weight.grad = torch.ones_like(model.weight)
        _step(callback, model, iteration=iteration)
        torch.testing.assert_close(model.weight.grad, torch.full_like(model.weight, 0.25), rtol=1e-5, atol=1e-6)
    assert events == (["cache_release", "norm", "norm"] if enabled else ["norm", "norm"])


@pytest.mark.L0
@pytest.mark.CPU
def test_logging_window_resets_without_wandb(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(grad_clip_module, "wandb", None)
    callback = _callback()
    model = torch.nn.Linear(2, 1, bias=False)
    model.weight.grad = torch.tensor([[3.0, 4.0]])
    _step(callback, model, iteration=99)
    callback.on_training_step_end(model, {}, {}, torch.tensor(0.0), iteration=99)
    records = callback._states[""]
    assert set(records) == {"default", "global"}
    assert all(record.iter_count == 1 for record in records.values())

    callback.on_training_step_end(model, {}, {}, torch.tensor(0.0), iteration=100)
    assert all(record.iter_count == 0 and record.state is None for record in records.values())

    wandb = Mock(run=object())
    monkeypatch.setattr(grad_clip_module, "wandb", wandb)
    model.weight.grad = torch.tensor([[0.0, 2.0]])
    _step(callback, model, iteration=200)
    callback.on_training_step_end(model, {}, {}, torch.tensor(0.0), iteration=200)
    wandb.log.assert_called_once_with(
        {"iteration": 200, "clip_grad_norm/default": 2.0, "clip_grad_norm/global": 2.0}, step=200
    )
