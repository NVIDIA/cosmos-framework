# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Model-free UniPC schedule/final-latent contract for online NFT."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("diffusers")

from cosmos_framework.generation.diffusion.solvers.unipc import FlowUniPCMultistepScheduler
from cosmos_framework.inference.sampling.diffusion_policy import UniPCSampler, UniPCSamplerConfig
from cosmos_framework.posttrain.model.unipc import build_unipc_sampler
from cosmos_framework.posttrain.roles.rollout.wfm import WFMOnlineRollout
from cosmos_framework.posttrain.tests.helpers.toy_model import ToyFlowModel


@pytest.mark.L0
@pytest.mark.CPU
def test_wfm_rollout_identity_binds_native_unipc_schedule_config() -> None:
    policy = ToyFlowModel(dim=2, seed=0)
    first = UniPCSampler(
        cfg=UniPCSamplerConfig(num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False),
        tensor_kwargs={"device": torch.device("cpu")},
    )
    second = UniPCSampler(
        cfg=UniPCSamplerConfig(num_train_timesteps=999, shift=1.0, use_dynamic_shifting=False),
        tensor_kwargs={"device": torch.device("cpu")},
    )
    first_identity = WFMOnlineRollout(
        policy,
        sampler=first,
        num_steps=2,
        shift=5.0,
        guidance=3.0,
    ).validation_semantics_identity()
    second_identity = WFMOnlineRollout(
        policy,
        sampler=second,
        num_steps=2,
        shift=5.0,
        guidance=3.0,
    ).validation_semantics_identity()
    assert first_identity["sampler"]["config"]["num_train_timesteps"] == 1000
    assert first_identity != second_identity


@pytest.mark.L0
@pytest.mark.CPU
def test_unipc_applies_runtime_shift_once_and_matches_direct_scheduler() -> None:
    steps = 4
    runtime_shift = 5.0
    config = UniPCSamplerConfig(num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False)
    sampler = UniPCSampler(cfg=config, tensor_kwargs={"device": torch.device("cpu")})
    initial = torch.linspace(-1.0, 1.0, 16).reshape(1, 2, 2, 4)  # [C,T,H,W]

    def velocity(latent: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        scale = timestep.to(latent.dtype).reshape(1, 1, 1, 1) / 1000.0  # [1,1,1,1]
        return 0.25 * latent + scale  # [C,T,H,W]

    actual = sampler(
        velocity,
        initial.clone(),
        num_steps=steps,
        shift=runtime_shift,
        seed=123,
    )  # [C,T,H,W]
    assert isinstance(actual, torch.Tensor)

    scheduler = FlowUniPCMultistepScheduler(
        num_train_timesteps=1000,
        shift=1.0,
        use_dynamic_shifting=False,
    )
    scheduler.set_timesteps(steps, device=torch.device("cpu"), shift=runtime_shift)
    expected = initial.clone()  # [C,T,H,W]
    for timestep in scheduler.timesteps:
        prediction = velocity(expected, timestep.reshape(1, 1))  # [C,T,H,W]
        expected = scheduler.step(
            model_output=prediction,
            timestep=timestep,
            sample=expected.unsqueeze(0),  # [B,C,T,H,W]
            return_dict=False,
            generator=torch.Generator(device="cpu").manual_seed(123),
        )[0].squeeze(0)  # [C,T,H,W]

    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    assert scheduler.config.shift == 1.0
    assert scheduler.timesteps.numel() == steps


def _unipc_trajectory(scheduler_type: type) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    scheduler = scheduler_type(num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False)
    scheduler.set_timesteps(4, device=torch.device("cpu"), shift=5.0)
    sigmas = scheduler.sigmas.clone()
    timesteps = scheduler.timesteps.clone()
    sample = torch.linspace(-1.0, 1.0, 16).reshape(1, 1, 2, 2, 4)  # [B,C,T,H,W]
    samples = []
    for timestep in scheduler.timesteps:
        velocity = 0.25 * sample + timestep / 1000.0  # [B,C,T,H,W]
        sample = scheduler.step(velocity, timestep, sample, return_dict=False)[0]  # [B,C,T,H,W]
        samples.append(sample.clone())
    return sigmas, timesteps, torch.stack(samples)


def _public_unipc_trajectory() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Frozen standalone CPU outputs from NVIDIA/cosmos-framework at 737df55619877d4a1f0f91e3adcef32b915f3f51.

    The public generation/diffusion/solvers/unipc.py scheduler used the deterministic input
    in _unipc_trajectory. Keep these tensors independent of the scheduler under test.
    """
    sigmas = torch.tensor(
        [0.9997998476028442, 0.9372654557228088, 0.8330553770065308, 0.6246873736381531, 0.0], dtype=torch.float32
    )
    timesteps = torch.tensor([999, 937, 833, 624], dtype=torch.int64)
    samples = torch.tensor(
        [
            [
                [-1.0468382835388184, -0.9155893921852112, -0.7843405604362488, -0.6530916690826416],
                [-0.5218428373336792, -0.3905939757823944, -0.2593451142311096, -0.12809622287750244],
                [0.0031525157392024994, 0.1344013810157776, 0.26565027236938477, 0.39689910411834717],
                [0.5281479358673096, 0.6593968272209167, 0.7906457185745239, 0.9218945503234863],
            ],
            [
                [-1.1145652532577515, -0.986717164516449, -0.8588690161705017, -0.7310207486152649],
                [-0.6031726002693176, -0.475324422121048, -0.34747621417045593, -0.2196279764175415],
                [-0.0917799100279808, 0.03606829419732094, 0.16391654312610626, 0.2917647063732147],
                [0.4196128845214844, 0.5474610328674316, 0.6753093600273132, 0.8031575083732605],
            ],
            [
                [-1.2127866744995117, -1.0914769172668457, -0.9701671004295349, -0.8488571047782898],
                [-0.727547287940979, -0.6062374711036682, -0.48492753505706787, -0.3636176586151123],
                [-0.2423078715801239, -0.12099802494049072, 0.0003118477761745453, 0.12162170559167862],
                [0.24293152987957, 0.3642413914203644, 0.4855513572692871, 0.6068612337112427],
            ],
            [
                [-1.4131884574890137, -1.310823917388916, -1.2084592580795288, -1.106094479560852],
                [-1.0037298202514648, -0.9013651609420776, -0.7990004420280457, -0.6966357231140137],
                [-0.5942711234092712, -0.49190646409988403, -0.38954177498817444, -0.28717711567878723],
                [-0.18481247127056122, -0.08244779706001282, 0.01991698145866394, 0.12228164076805115],
            ],
        ],
        dtype=torch.float32,
    ).reshape(4, 1, 1, 2, 2, 4)  # [step,B,C,T,H,W]
    return sigmas, timesteps, samples


def _reference_unipc_trajectory() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _public_unipc_trajectory()


@pytest.mark.L0
@pytest.mark.CPU
def test_native_unipc_schedule_and_steps_match_same_revision_cosmos_rl() -> None:
    """Compare the complete schedule and every latent, including the final step."""
    expected_sigmas, expected_timesteps, expected_samples = _reference_unipc_trajectory()
    sigmas, timesteps, samples = _unipc_trajectory(FlowUniPCMultistepScheduler)
    torch.testing.assert_close(sigmas, expected_sigmas, rtol=0.0, atol=0.0)
    torch.testing.assert_close(timesteps, expected_timesteps, rtol=0.0, atol=0.0)
    torch.testing.assert_close(samples, expected_samples, rtol=0.0, atol=0.0)


@pytest.mark.L0
@pytest.mark.CPU
def test_online_policy_sampler_pins_base_shift_before_runtime_shift() -> None:
    class _Inference:
        num_train_timesteps: int = 1000
        scheduler_type: str = "unipc"

    class _Config:
        rectified_flow_inference_config: _Inference = _Inference()

    class _Omni:
        config: _Config = _Config()
        tensor_kwargs: dict[str, object] = {"device": torch.device("cpu")}

    class _Policy:
        omnimot: _Omni = _Omni()

    sampler = build_unipc_sampler(_Policy())

    assert sampler.cfg.num_train_timesteps == 1000
    assert sampler.cfg.shift == 1.0
    assert sampler.cfg.use_dynamic_shifting is False

    _Policy.omnimot.config.rectified_flow_inference_config.scheduler_type = "edm"
    with pytest.raises(ValueError, match="needs scheduler_type='unipc'"):
        build_unipc_sampler(_Policy())


@pytest.mark.L0
@pytest.mark.CPU
def test_online_policy_reuses_the_executor_sampler() -> None:
    sampler = UniPCSampler(
        cfg=UniPCSamplerConfig(num_train_timesteps=1000, shift=1.0, use_dynamic_shifting=False),
        tensor_kwargs={"device": torch.device("cpu")},
    )
    policy = SimpleNamespace(executor=SimpleNamespace(sampler=sampler))
    assert build_unipc_sampler(policy) is sampler


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("sampler", [None, object()], ids=["absent", "wrong_type"])
def test_online_policy_rejects_non_unipc_executor_sampler(sampler: object) -> None:
    policy = SimpleNamespace(executor=SimpleNamespace(sampler=sampler))
    with pytest.raises(ValueError, match="native UniPC sampler"):
        build_unipc_sampler(policy)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("shift", "dynamic"), [(2.0, False), (1.0, True)])
def test_online_policy_rejects_invalid_executor_shift(shift: float, dynamic: bool) -> None:
    sampler = UniPCSampler(
        cfg=UniPCSamplerConfig(num_train_timesteps=1000, shift=shift, use_dynamic_shifting=dynamic),
        tensor_kwargs={"device": torch.device("cpu")},
    )
    policy = SimpleNamespace(executor=SimpleNamespace(sampler=sampler))
    with pytest.raises(ValueError, match="fixed base shift"):
        build_unipc_sampler(policy)
