# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Analytic gradients, precision, and native-coordinate checks for Signed-RF signed regression."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
import torch

from cosmos_framework.posttrain.algorithm.signed_rf import (
    SignedRFObjectiveConfig,
    make_objective,
    signed_rf_loss_terms,
    signed_rf_objective,
)
from cosmos_framework.posttrain.config.signed_rf import SignedRFConfig
from cosmos_framework.posttrain.schema import (
    WFM_CONDITIONING_KEY,
    ObsBundle,
    Status,
    Trajectory,
    Transition,
    WFMConditioningInput,
)
from cosmos_framework.posttrain.tests.helpers.toy_model import ToyFlowModel

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _trajectories(generated: torch.Tensor, advantage: float) -> list[Trajectory]:
    source = WFMConditioningInput(
        id="prompt", template_identity="test", model_batch={"x": torch.zeros(1, 2)}, prompt="test"
    )
    transition = Transition(
        obs=ObsBundle(representations={WFM_CONDITIONING_KEY: source}), action=generated, advantage=advantage
    )
    return [Trajectory(transitions=[transition], id="sample", group_id="prompt", status=Status.COMPLETED)]


@pytest.mark.parametrize("form", ["signed", "detached"])
@pytest.mark.parametrize("prices", [(0.7, 0.3), (1.0, 0.0), (0.0, 0.2), (0.001, 0.0001)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_signed_rf_matches_analytic_gradient_and_detaches_nonpolicy_fields(
    form: str,
    prices: tuple[float, float],
    dtype: torch.dtype,
) -> None:
    gen = torch.Generator().manual_seed(92)
    policy, target, reference, old = [
        torch.randn(3, 2, 4, generator=gen).to(dtype).requires_grad_() for _ in range(4)
    ]  # [B,C,D]
    advantages = torch.tensor([-2.0, 0.0, 1.25], requires_grad=True)  # [B]
    config = SignedRFObjectiveConfig(form=form, ref_price=prices[0], policy_price=prices[1])
    loss, _ = signed_rf_loss_terms(
        v_policy=policy,
        target_velocity=target,
        advantages=advantages,
        v_ref=reference,
        v_old=old,
        config=config,
    )
    assert loss.dtype == torch.float32
    loss.backward()
    with torch.no_grad():
        expected = (
            2.0
            / policy.numel()
            * (
                advantages[:, None, None] * (policy.float() - target.float())
                + prices[0] * (policy.float() - reference.float())
                + prices[1] * (policy.float() - old.float())
            )
        )
    torch.testing.assert_close(
        policy.grad, expected.to(dtype), rtol=2e-5 if dtype == torch.float32 else 0.008, atol=2e-7
    )
    for value in (target, reference, old, advantages):
        assert value.grad is None


def test_signed_and_detached_values_differ_but_signals_agree() -> None:
    policy = torch.tensor([[0.25, 0.5], [-0.5, 1.25]], requires_grad=True)  # [B,D]
    inputs = dict(
        v_policy=policy,
        target_velocity=torch.zeros_like(policy),
        advantages=torch.tensor([-3.0, 1.0]),
        v_ref=torch.ones_like(policy),
        v_old=None,
    )
    signed, _ = signed_rf_loss_terms(**inputs, config=SignedRFObjectiveConfig())
    detached, _ = signed_rf_loss_terms(**inputs, config=SignedRFObjectiveConfig(form="detached"))
    assert not torch.isclose(signed, detached)
    torch.testing.assert_close(torch.autograd.grad(signed, policy)[0], torch.autograd.grad(detached, policy)[0])


@pytest.mark.parametrize("form", ["signed", "detached"])
def test_native_time_and_velocity_conversion_matches_research_gradient(form: str) -> None:
    gen = torch.Generator().manual_seed(301)
    noise, data, reference, old = [torch.randn(3, 4, generator=gen) for _ in range(4)]  # [B,D]
    research_t = torch.tensor([[0.0], [0.35], [1.0]])  # [B,1]
    sigma = 1.0 - research_t  # [B,1]
    point = (1.0 - research_t) * noise + research_t * data  # [B,D]
    torch.testing.assert_close(point, (1.0 - sigma) * data + sigma * noise)
    parameter = torch.randn(4, 4, generator=gen).requires_grad_()  # [D,D]
    research_v = point @ parameter  # [B,D]
    common = dict(
        advantages=torch.tensor([-1.0, 0.5, 2.0]), config=SignedRFObjectiveConfig(form=form, policy_price=0.5)
    )
    research, _ = signed_rf_loss_terms(
        v_policy=research_v, target_velocity=data - noise, v_ref=reference, v_old=old, **common
    )
    native, _ = signed_rf_loss_terms(
        v_policy=-research_v, target_velocity=noise - data, v_ref=-reference, v_old=-old, **common
    )
    torch.testing.assert_close(research, native)
    torch.testing.assert_close(
        torch.autograd.grad(research, parameter, retain_graph=True)[0], torch.autograd.grad(native, parameter)[0]
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ref_price": 0.0},
        {"ref_price": -1.0},
        {"policy_price": float("nan")},
        {"ref_price": float("inf")},
        {"form": "ram"},
        {"advantage_scale": 0.0},
    ],
)
def test_invalid_objective_settings_fail(kwargs: dict[str, object]) -> None:
    with pytest.raises((ValueError, TypeError)):
        SignedRFObjectiveConfig(**kwargs)


def test_missing_anchors_and_broadcasting_are_rejected() -> None:
    fields = dict(v_policy=torch.zeros(2, 3), target_velocity=torch.ones(2, 3), advantages=torch.ones(2), v_old=None)
    with pytest.raises(ValueError, match="anchor prediction"):
        signed_rf_loss_terms(**fields, v_ref=None, config=SignedRFObjectiveConfig())
    with pytest.raises(ValueError, match="shape and device"):
        signed_rf_loss_terms(**fields, v_ref=torch.ones(2, 1), config=SignedRFObjectiveConfig())
    with pytest.raises(ValueError, match=r"shape \[B\]"):
        signed_rf_loss_terms(
            **{**fields, "advantages": torch.ones(2, 1)}, v_ref=torch.ones(2, 3), config=SignedRFObjectiveConfig()
        )


def test_trajectory_adapter_uses_generated_latent_and_fresh_noise() -> None:
    model = ToyFlowModel(dim=2)
    # The toy builds its snapshots as bit-equal copies of the policy, which would make both anchor
    # terms zero. Move them apart by different amounts, and price them differently, so each anchor
    # is checked on its own network: a swapped reference / old-policy mapping changes the loss.
    with torch.no_grad():
        model.net_ref.weight.add_(0.3)
        model.net_old.bias.sub_(0.2)
    generated = torch.tensor([[2.0, -3.0]])  # [B,D]
    trajectories = _trajectories(generated, advantage=-1.0)
    epsilon = torch.tensor([[1.0, 4.0]])  # [B,D]
    sigma = torch.tensor([[0.3]])  # [B,1]
    # A run configuration in which both anchors act: snapshot mode, old policy refreshed every 10 updates.
    config = SignedRFConfig(kl_beta=0.7, policy_price=0.25).objective_config()
    assert (config.ref_price, config.policy_price) == (0.7, 0.25)
    actual, metrics = signed_rf_objective(model, trajectories, config, sigma=sigma, epsilon=epsilon)
    point = (1.0 - sigma) * generated + sigma * epsilon  # [B,D]
    v = model.net(point)  # [B,D]
    reference_term = (v - model.net_ref(point).detach()).square().mean()  # []
    old_term = (v - model.net_old(point).detach()).square().mean()  # []
    assert reference_term > 0.01 and old_term > 0.01 and abs(reference_term - old_term) > 0.01
    anchors = config.ref_price * reference_term + config.policy_price * old_term
    expected = -(v - (epsilon - generated)).square().mean() + anchors
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(metrics["signed_rf_anchor_term"], anchors.detach())
    torch.testing.assert_close(
        torch.autograd.grad(actual, model.net.weight)[0],
        torch.autograd.grad(expected, model.net.weight)[0],
    )
    identity = make_objective(config).identity
    assert identity["algorithm"] == "signed_rf"
    assert identity != make_objective(replace(config, form="detached")).identity


def test_uniform_timestep_keeps_the_adapter_draw_order_and_replaces_only_sigma() -> None:
    """The default path draws epsilon and the adapter's sigma as NFT does, then replaces sigma by a
    uniform time clamped to [1e-3, 1 - 1e-3]. A dropped branch or a changed draw order fails here."""
    model = ToyFlowModel(dim=2, seed=0)
    trajectories = _trajectories(torch.tensor([[2.0, -3.0]]), advantage=1.0)
    original_rand, original_randn, original_forward = torch.rand, torch.randn, model.nft_velocity_predictions
    events: list[str] = []
    seen: dict[str, torch.Tensor] = {}
    forced = 0.0

    def record_rand(*args: Any, **kwargs: Any) -> torch.Tensor:  # returns [B,1]
        value = original_rand(*args, **kwargs)
        events.append("uniform_timestep" if "adapter_sigma" in events else "adapter_sigma")
        if events[-1] == "adapter_sigma":
            seen["adapter_sigma"] = value
            return value
        return torch.full_like(value, forced)  # the uniform draw, forced to one value

    def record_randn(*args: Any, **kwargs: Any) -> torch.Tensor:  # returns [B,D]
        events.append("epsilon")
        seen["epsilon_draw"] = original_randn(*args, **kwargs)
        return seen["epsilon_draw"]

    def forward(**kwargs: Any) -> Any:
        seen["sigma"], seen["epsilon"] = kwargs["sigma"], kwargs["epsilon"]
        return original_forward(**kwargs)

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(torch, "rand", record_rand)
        monkeypatch.setattr(torch, "randn", record_randn)
        monkeypatch.setattr(model, "nft_velocity_predictions", forward)
        for forced, used in ((0.0, 1e-3), (0.4, 0.4), (1.0, 1.0 - 1e-3)):
            events.clear()
            signed_rf_objective(model, trajectories, SignedRFObjectiveConfig())
            assert events == ["epsilon", "adapter_sigma", "uniform_timestep"]
            torch.testing.assert_close(seen["sigma"], torch.full((1, 1), used), rtol=0, atol=0)
            assert seen["sigma"].dtype == seen["adapter_sigma"].dtype
            assert torch.equal(seen["epsilon"], seen["epsilon_draw"])
        # Without the branch the adapter's own sigma is used and nothing else is drawn.
        events.clear()
        signed_rf_objective(model, trajectories, SignedRFObjectiveConfig(uniform_timestep=False))
        assert events == ["epsilon", "adapter_sigma"]
        assert torch.equal(seen["sigma"], seen["adapter_sigma"])


def test_objective_draws_its_own_noise_and_reports_named_metrics() -> None:
    model = ToyFlowModel(dim=2)
    objective = make_objective(SignedRFObjectiveConfig())
    torch.manual_seed(73)
    first, metrics = objective(model, _trajectories(torch.tensor([[2.0, -3.0]]), advantage=1.0))
    torch.manual_seed(73)
    second, _ = objective(model, _trajectories(torch.tensor([[2.0, -3.0]]), advantage=1.0))
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert set(metrics) == {
        "signed_rf_loss",
        "signed_rf_signed_loss",
        "signed_rf_reward_term",
        "signed_rf_anchor_term",
        "signed_rf_advantage_mean",
    }


def test_missing_reference_and_fixed_frame_conditioning_fail_before_velocity_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = ToyFlowModel(dim=2)
    trajectories = _trajectories(torch.zeros(1, 2), advantage=1.0)
    calls: list[bool] = []
    original = model.nft_velocity_predictions

    def forward(**kwargs: object) -> object:
        calls.append(True)
        return original(**kwargs)

    monkeypatch.setattr(model, "nft_velocity_predictions", forward)
    monkeypatch.setattr(model, "condition_mask", lambda cond: torch.ones(1, 1))
    with pytest.raises(ValueError, match="no fixed latent frames"):
        signed_rf_objective(model, trajectories, SignedRFObjectiveConfig())
    monkeypatch.setattr(model, "net_ref", None)
    with pytest.raises(ValueError, match="frozen reference network"):
        signed_rf_objective(model, trajectories, SignedRFObjectiveConfig())
    assert calls == []
