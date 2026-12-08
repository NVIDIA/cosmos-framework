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

"""CPU numerical contract for complete-matrix AdamH updates."""

import copy

import pytest
import torch

from cosmos_framework.trainer.optimization.adamh import AdamH

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_adamh_validates_newly_unfrozen_parameters() -> None:
    optimizer = AdamH([torch.nn.Parameter(torch.eye(2))], lr=0.0)  # [2,2]
    weight = torch.nn.Parameter(torch.eye(2))  # [2,2]
    bias = torch.nn.Parameter(torch.ones(2))  # [2]

    with pytest.raises(ValueError, match="weight_decay=0"):
        optimizer.add_param_group({"params": [weight], "weight_decay": 1.0})
    with pytest.raises(ValueError, match="two-dimensional"):
        optimizer.add_param_group({"params": [bias]})
    assert len(optimizer.param_groups) == 1

    optimizer.add_param_group({"params": iter([weight]), "lr": 0.25})
    weight.grad = torch.ones_like(weight)  # [2,2]
    optimizer.step()
    assert weight[0, 1].item() < 0.0  # The newly added group's nonzero LR moves the weight.


@pytest.mark.parametrize(
    ("lr", "grad_row", "expected_unit_row", "rtol"),
    [
        pytest.param(0.0, (0.0, 0.0), (1.0, 0.0), 0.0, id="zero-update"),
        pytest.param(1.0, (0.0, 1.0), (2**-0.5, -(2**-0.5)), 1e-6, id="orthogonal-update"),
        pytest.param(1.0, (1.0, 0.0), (1.0, 0.0), 0.0, id="zero-trial"),
    ],
)
def test_adamh_projects_small_matrices(
    lr: float, grad_row: tuple[float, float], expected_unit_row: tuple[float, float], rtol: float
) -> None:
    radius = 1e-10
    weight = torch.nn.Parameter(torch.tensor([[radius, 0.0], [0.0, 0.0]], dtype=torch.float32))  # [2,2]
    gradient = torch.tensor([grad_row, (0.0, 0.0)], dtype=torch.float32)  # [2,2]
    optimizer = AdamH([weight], lr=lr, betas=(0.0, 0.0), eps=1.0)
    weight.grad = gradient  # [2,2]
    optimizer.step()

    expected = radius * torch.tensor([expected_unit_row, (0.0, 0.0)], dtype=torch.float32)  # [2,2]
    torch.testing.assert_close(weight, expected, rtol=rtol, atol=0.0)
    state = optimizer.state[weight]
    assert state["step"] == 1
    torch.testing.assert_close(state["exp_avg"], gradient, rtol=0, atol=0)
    torch.testing.assert_close(state["exp_avg_sq"], gradient.square(), rtol=0, atol=0)  # [2,2]


def test_clamped_direction_projects_a_tiny_overshoot_to_the_opposite_weight() -> None:
    initial = torch.tensor([[0.5, 2.0**-30]], dtype=torch.float32)  # [1,2]
    weight = torch.nn.Parameter(initial.clone())  # [1,2]
    optimizer = AdamH([weight], lr=2.0, betas=(0.0, 0.0), eps=1.0, hyperball_eps=1.0)
    weight.grad = torch.tensor([[1.0, 2.0**-30]], dtype=torch.float32)  # [1,2], first Adam direction equals initial
    optimizer.step()

    # The clamp makes the trial (1 - 2 * ||W||) * W. Its coefficient is negative even though ||W|| rounds to 0.5.
    torch.testing.assert_close(weight, -initial, rtol=0, atol=0)  # [1,2]


def _reference_adamh_step_fp64(
    weight: torch.Tensor,  # [2,3], FP64
    exp_avg: torch.Tensor,  # [2,3], FP64
    exp_avg_sq: torch.Tensor,  # [2,3], FP64
    gradient: torch.Tensor,  # [2,3], actual FP32 input converted to FP64
    step: int,
    *,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    hyperball_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:  # three [2,3] FP64 tensors
    """Independent Adam direction and spherical update, without optimizer helpers.

    FP64 checks the equations, not the reference implementation's rounding order.
    The final projection uses the actual nonzero trial norm, including below hyperball_eps.
    """
    beta1, beta2 = betas
    exp_avg = beta1 * exp_avg + (1 - beta1) * gradient  # [2,3]
    exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * gradient.square()  # [2,3]
    mean = exp_avg / (1 - beta1**step)  # [2,3]
    variance = exp_avg_sq / (1 - beta2**step)  # [2,3]
    direction = mean / (variance.sqrt() + eps)  # [2,3]
    radius = torch.linalg.vector_norm(weight)  # []
    unit_direction = direction / torch.linalg.vector_norm(direction).clamp_min(hyperball_eps)  # [2,3]
    trial = weight - lr * radius * unit_direction  # [2,3]
    trial_norm = torch.linalg.vector_norm(trial)  # []
    updated = (radius * (trial / trial_norm)) if trial_norm != 0 else weight  # [2,3]
    return updated, exp_avg, exp_avg_sq  # each [2,3]


@pytest.mark.parametrize(
    "gradient_scale",
    [pytest.param(1.0, id="ordinary_gradients"), pytest.param(1e-8, id="epsilon_scale_gradients")],
)
@torch.no_grad()
def test_adamh_matches_multistep_reference(gradient_scale: float) -> None:
    """Catch incorrect Adam direction, spherical projection, or persistent moments."""
    initial = torch.tensor([[1.0, -2.0, 0.5], [3.0, 0.25, -1.0]], device="cpu", dtype=torch.float32)  # [2,3]
    gradients = (
        torch.tensor(
            [
                [[0.2, -0.1, 0.4], [-0.3, 0.5, 0.1]],
                [[-0.4, 0.3, 0.2], [0.1, -0.2, 0.6]],
                [[0.15, 0.45, -0.25], [-0.5, 0.2, -0.35]],
            ],
            device="cpu",
            dtype=torch.float32,
        )
        * gradient_scale
    )  # [3,2,3]
    weight = torch.nn.Parameter(initial.clone())  # [2,3]
    lr = 0.01
    betas = (0.9, 0.95)
    eps = 1e-8
    hyperball_eps = 1e-8
    optimizer = AdamH([weight], lr=lr, betas=betas, eps=eps, hyperball_eps=hyperball_eps)

    expected_weight = initial.double()  # [2,3]
    expected_avg = torch.zeros_like(expected_weight)  # [2,3]
    expected_avg_sq = torch.zeros_like(expected_weight)  # [2,3]
    for step, gradient in enumerate(gradients, start=1):  # gradient: [2,3]
        expected_radius = torch.linalg.vector_norm(expected_weight)  # []
        expected_weight, expected_avg, expected_avg_sq = _reference_adamh_step_fp64(
            expected_weight,
            expected_avg,
            expected_avg_sq,
            gradient.double(),  # [2,3]
            step,
            lr=lr,
            betas=betas,
            eps=eps,
            hyperball_eps=hyperball_eps,
        )  # each [2,3]
        weight.grad = gradient.clone()  # [2,3]
        optimizer.step()

        state = optimizer.state[weight]
        observed_step = state["step"]
        if isinstance(observed_step, torch.Tensor):
            observed_step = observed_step.item()
        assert observed_step == step, f"update {step}: incorrect parameter update count"

        # An absolute tolerance would hide lost moments for epsilon-scale gradients.
        comparisons = (
            ("weight", weight, expected_weight, 1e-6),
            ("exp_avg", state["exp_avg"], expected_avg, 0.0),
            ("exp_avg_sq", state["exp_avg_sq"], expected_avg_sq, 0.0),
            ("radius", weight.norm(), expected_radius, 1e-6),  # scalar norms: []
        )
        for label, actual, expected, atol in comparisons:  # tensors: [2,3] or []
            context = f"gradient_scale={gradient_scale:g}, update={step}, {label}"
            assert actual.dtype == torch.float32, f"{context}: expected FP32 storage/computation"
            actual64 = actual.double()  # [2,3] or []
            difference = actual64 - expected  # [2,3] or []
            max_abs = difference.abs().max().item()
            relative_norm = (difference.norm() / expected.norm()).item()
            print(f"{context}: max_abs={max_abs:.9e}, relative_norm={relative_norm:.9e}")
            torch.testing.assert_close(actual64, expected, atol=atol, rtol=1e-5, msg=context)


@torch.no_grad()
def test_adamh_skipped_and_zero_gradients_resume_the_same_trajectory() -> None:
    """Preserve per-parameter participation and history across an optimizer restart."""
    initial = torch.tensor(
        [
            [[1.0, -2.0, 0.5], [3.0, 0.25, -1.0]],
            [[0.5, 1.0, -1.5], [-0.25, 2.0, 0.75]],
        ],
        dtype=torch.float32,
        device="cpu",
    )  # [2,2,3]
    gradients = torch.tensor(
        [
            [[0.2, -0.1, 0.4], [-0.3, 0.5, 0.1]],
            [[-0.4, 0.3, 0.2], [0.1, -0.2, 0.6]],
            [[0.15, 0.45, -0.25], [-0.5, 0.2, -0.35]],
        ],
        dtype=torch.float32,
        device="cpu",
    )  # [3,2,3]
    weights = [torch.nn.Parameter(matrix.clone()) for matrix in initial]  # two [2,3] parameters
    lr, betas, eps, hyperball_eps = 0.01, (0.9, 0.95), 1e-8, 1e-8
    optimizer = AdamH(weights, lr=lr, betas=betas, eps=eps, hyperball_eps=hyperball_eps)
    expected_weights = [matrix.double() for matrix in initial]  # two [2,3] tensors
    expected_avgs = [torch.zeros_like(matrix) for matrix in expected_weights]  # two [2,3] tensors
    expected_avg_sqs = [torch.zeros_like(matrix) for matrix in expected_weights]  # two [2,3] tensors
    expected_steps = [0, 0]
    participation = (
        (gradients[0], None),  # [2,3], None: the second parameter stays cold
        (None, gradients[1]),  # None, [2,3]: the first parameter keeps its history
        (torch.zeros_like(gradients[0]), None),  # [2,3], None: zero still advances the first parameter
    )
    for call, step_gradients in enumerate(participation, start=1):
        before_weights = [weight.detach().clone() for weight in weights]  # two [2,3] tensors
        before_states = [copy.deepcopy(optimizer.state.get(weight)) for weight in weights]
        for weight, gradient in zip(weights, step_gradients, strict=True):  # each [2,3], [2,3] or None
            weight.grad = None if gradient is None else gradient.clone()  # [2,3] or None
        optimizer.step()

        for index, (weight, gradient) in enumerate(zip(weights, step_gradients, strict=True)):
            context = f"call {call}, parameter {index}"
            if gradient is None:
                torch.testing.assert_close(weight, before_weights[index], atol=0, rtol=0, msg=context)
                before_state = before_states[index]
                if before_state is None:
                    state = optimizer.state.get(weight, {})
                    assert state.get("step", 0) == 0, f"{context}: None advanced the counter"
                    for key in ("exp_avg", "exp_avg_sq"):
                        if key in state:
                            torch.testing.assert_close(
                                state[key], torch.zeros_like(weight), atol=0, rtol=0, msg=context
                            )  # [2,3]
                else:
                    state = optimizer.state[weight]
                    assert state["step"] == before_state["step"], f"{context}: None advanced the counter"
                    for key in ("exp_avg", "exp_avg_sq"):
                        torch.testing.assert_close(state[key], before_state[key], atol=0, rtol=0, msg=context)
                continue

            expected_steps[index] += 1
            expected_weights[index], expected_avgs[index], expected_avg_sqs[index] = _reference_adamh_step_fp64(
                expected_weights[index],
                expected_avgs[index],
                expected_avg_sqs[index],
                gradient.double(),  # [2,3]
                expected_steps[index],
                lr=lr,
                betas=betas,
                eps=eps,
                hyperball_eps=hyperball_eps,
            )  # each [2,3]
            state = optimizer.state[weight]
            assert state["step"] == expected_steps[index], f"{context}: incorrect participation count"
            comparisons = (
                ("weight", weight, expected_weights[index], 1e-6),
                ("exp_avg", state["exp_avg"], expected_avgs[index], 0.0),
                ("exp_avg_sq", state["exp_avg_sq"], expected_avg_sqs[index], 0.0),
            )
            for label, actual, expected, atol in comparisons:  # each [2,3]
                actual64 = actual.double()  # [2,3]
                torch.testing.assert_close(actual64, expected, atol=atol, rtol=1e-5, msg=f"{context}: {label}")

    # Copies keep the saved boundary independent of subsequent in-place updates.
    saved_weights = [weight.detach().clone() for weight in weights]  # two [2,3] tensors
    saved_state = copy.deepcopy(optimizer.state_dict())
    restored_weights = [torch.nn.Parameter(weight.clone()) for weight in saved_weights]  # two [2,3] parameters
    restored = AdamH(restored_weights, lr=lr / 2, betas=betas, eps=eps, hyperball_eps=hyperball_eps)
    restored.load_state_dict(saved_state)

    # Loading must restore the saved LR as well as each parameter's unequal history.
    continuation = (
        (gradients[2], gradients[0]),  # two [2,3] gradients
        (None, torch.zeros_like(gradients[1])),  # None, [2,3]
    )
    for call, step_gradients in enumerate(continuation, start=1):
        for current_optimizer, current_weights in ((optimizer, weights), (restored, restored_weights)):
            for weight, gradient in zip(current_weights, step_gradients, strict=True):  # each [2,3], [2,3] or None
                weight.grad = None if gradient is None else gradient.clone()  # [2,3] or None
            current_optimizer.step()

        for index, (weight, restored_weight) in enumerate(zip(weights, restored_weights, strict=True)):
            context = f"resumed call {call}, parameter {index}"
            torch.testing.assert_close(restored_weight, weight, atol=0, rtol=0, msg=context)
            state, restored_state = optimizer.state[weight], restored.state[restored_weight]
            assert restored_state["step"] == state["step"], f"{context}: restored counter diverged"
            for key in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(restored_state[key], state[key], atol=0, rtol=0, msg=context)


def test_adamh_checks_the_norm_at_the_first_update_not_at_construction() -> None:
    """The trainer builds the optimizer on zero placeholders and restores the checkpoint weights afterwards."""
    initial = torch.tensor([[1.0, -2.0, 0.5], [3.0, 0.25, -1.0]], dtype=torch.float32)  # [2,3]
    gradient = torch.tensor([[0.2, -0.1, 0.4], [-0.3, 0.5, 0.1]], dtype=torch.float32)  # [2,3]
    weight = torch.nn.Parameter(torch.zeros(2, 3))  # [2,3], not restored yet
    optimizer = AdamH([weight], lr=0.01)  # Construction accepts the placeholder.

    # Updating a matrix that was never restored is still an error, and the step is not counted.
    weight.grad = gradient.clone()  # [2,3]
    with pytest.raises(ValueError, match="finite, nonzero parameter norms at the first update"):
        optimizer.step()
    assert torch.count_nonzero(weight).item() == 0 and optimizer.state[weight]["step"] == 0

    # After the restore, the optimizer behaves as if it had been built on the restored weights.
    with torch.no_grad():
        weight.copy_(initial)  # [2,3]
    reference = torch.nn.Parameter(initial.clone())  # [2,3]
    reference_optimizer = AdamH([reference], lr=0.01)
    for scale in (1.0, -0.5):
        weight.grad = scale * gradient  # [2,3]
        reference.grad = scale * gradient  # [2,3]
        optimizer.step()
        reference_optimizer.step()
        torch.testing.assert_close(weight, reference, rtol=0, atol=0)  # [2,3]


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
def test_adamh_rejects_nonfinite_norms_at_the_first_update(bad_value: float) -> None:
    weight = torch.nn.Parameter(torch.tensor([[1.0, bad_value], [0.5, -1.0]], dtype=torch.float32))  # [2,2]
    optimizer = AdamH([weight], lr=0.01)
    weight.grad = torch.ones_like(weight)  # [2,2]
    with pytest.raises(ValueError, match="finite, nonzero parameter norms at the first update"):
        optimizer.step()
