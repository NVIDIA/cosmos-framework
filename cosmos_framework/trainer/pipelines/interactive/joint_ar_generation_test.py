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

from __future__ import annotations

from types import MethodType, SimpleNamespace
from typing import Any, Callable, cast

import pytest
import torch

from cosmos_framework.data.generator.conditioning.data_and_condition import GenerationDataClean
from cosmos_framework.inference.sampling.diffusion_policy import UniPCSampler
from cosmos_framework.runtime.manifests.interactive.mot import joint_ar_chunks
from cosmos_framework.trainer.pipelines.interactive import joint_ar_generation as multiview_ar
from cosmos_framework.trainer.pipelines.interactive.ar_generation import InteractiveARGenerationOps
from cosmos_framework.trainer.pipelines.interactive.ar_layout import InteractiveARScheduleOps


class _ConstantVelocityHost:
    """Isolate chunk assembly from attention while retaining the real diffusion solvers."""

    sampler: UniPCSampler
    config: SimpleNamespace

    def __init__(self, device: str) -> None:
        self.pipeline = self
        # Pure clock/isolation tests do not require the training sampler stack.

        self.sampler = UniPCSampler(tensor_kwargs={"device": torch.device(device)})

    def _update_inference_pack_template(
        self,
        packed_sequence: Any,
        noise_x_vision: list[torch.Tensor],  # each [1,Cv,V*Tv,Hv,Wv]
        noise_x_lidar: list[torch.Tensor],  # each [1,Cl,Tl,Hl,Wl]
        noise_x_radar: None,
        noise_x_action: None,
        noise_x_sound: None,
        timestep: torch.Tensor,  # [1,1]
    ) -> None:
        packed_sequence.vision.tokens = noise_x_vision
        packed_sequence.lidar.tokens = noise_x_lidar

    def denoise(self, *, data_batch_packed: Any, memory: Any) -> dict[str, list[torch.Tensor]]:
        # Match _decode_grid_stream's actual per-item [1,C,T,H,W] contract.
        velocity_scale = getattr(data_batch_packed, "velocity_scale", 1.0)
        return {
            "preds_vision": [torch.full_like(item, 0.25 * velocity_scale) for item in data_batch_packed.vision.tokens],
            "preds_lidar": [torch.full_like(item, 1.5 * velocity_scale) for item in data_batch_packed.lidar.tokens],
        }  # each [1,C,T,H,W]

    def _run_ar_sampler(
        self,
        velocity: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        noise: torch.Tensor,  # [1,Dv+Dl]
        **settings: Any,
    ) -> torch.Tensor:  # [1,Dv+Dl]
        result = self.sampler(
            velocity,
            noise,
            num_steps=settings["num_steps"],
            shift=settings["shift"],
            seed=settings["seed"] + settings["sample_idx"],
        )  # [1,Dv+Dl]
        assert isinstance(result, torch.Tensor)
        return result  # [1,Dv+Dl]


@pytest.mark.L0
@pytest.mark.parametrize("device", [pytest.param("cpu", marks=pytest.mark.CPU), "cuda"])
@pytest.mark.parametrize("chunk_index", [0, 1])
@pytest.mark.parametrize("frames_per_chunk", [3, 4])
@pytest.mark.parametrize("persistent", [False, True])
def test_joint_chunk_updates_all_channels_with_actual_unipc(
    monkeypatch: pytest.MonkeyPatch, device: str, chunk_index: int, frames_per_chunk: int, persistent: bool
) -> None:
    """Cover LiDAR-only singleton zero and a joint chunk against an analytic ODE."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    vision = torch.full((1, 3, 18, 2, 2), 2.0, device=device)  # [1,3,2*9,2,2]
    lidar = torch.full((1, 5, 11, 2, 3), 3.0, device=device)  # [1,5,11,2,3]
    data = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[vision.clone(), torch.full_like(vision, 1000)],
        x0_tokens_lidar=[lidar.clone(), torch.full_like(lidar, 2000)],
        num_vision_items_per_sample=[2],
        num_views_per_vision_item=[2, 2],
        num_lidar_items_per_sample=[2],
    )
    chunk = joint_ar_chunks(
        vision_frames=9,
        lidar_frames=11,
        vision_seconds_per_frame=4 / 30,
        lidar_seconds_per_frame=0.1,
        frames_per_chunk=frames_per_chunk,
    )[chunk_index]

    def replay_branch(host: Any, plans: Any, prefix: GenerationDataClean, text: Any) -> tuple[SimpleNamespace, None]:
        return SimpleNamespace(vision=SimpleNamespace(), lidar=SimpleNamespace()), None

    monkeypatch.setattr(multiview_ar, "_build_replay_branch", replay_branch)
    committed: list[GenerationDataClean] = []

    def persistent_branch(
        host: Any, plans: Any, current: GenerationDataClean, text: Any, cache: Any, chunk: Any
    ) -> tuple[SimpleNamespace, None]:
        assert current.x0_tokens_vision is not None and current.x0_tokens_lidar is not None
        assert current.x0_tokens_vision[0].shape[2] == 2 * len(chunk.vision_frames)
        assert current.x0_tokens_lidar[0].shape[2] == len(chunk.lidar_frames)
        return SimpleNamespace(vision=SimpleNamespace(), lidar=SimpleNamespace()), None

    def commit_chunk(host: Any, plans: Any, current: GenerationDataClean, branches: Any, chunk: Any) -> None:
        committed.append(current)

    monkeypatch.setattr(multiview_ar, "_build_persistent_branch", persistent_branch)
    monkeypatch.setattr(multiview_ar, "_commit_persistent_joint_chunk", commit_chunk)
    rgb_indexes = [view * 9 + frame for view in range(2) for frame in chunk.vision_frames if frame >= 1]
    lidar_indexes = list(chunk.lidar_frames)
    rgb_size, lidar_size = 3 * len(rgb_indexes) * 4, 5 * len(lidar_indexes) * 6
    expected_noise = torch.randn(
        (1, rgb_size + lidar_size),
        device=device,
        generator=torch.Generator(device=device).manual_seed(7 + chunk.step),
    )  # [1,Dv+Dl]
    # The native 1000-timestep RF schedule starts at sigma=0.999 before
    # shifting, then integrates to zero. The analytic interval is not 1.
    sigma_start = 5.0 * 0.999 / (1.0 + 4.0 * 0.999)
    expected_vision = vision.clone()  # [1,3,18,2,2]
    expected_lidar = lidar.clone()  # [1,5,11,2,3]
    expected_vision[:, :, rgb_indexes] = (expected_noise[:, :rgb_size] - 0.25 * sigma_start).reshape(
        1, 3, len(rgb_indexes), 2, 2
    )  # [1,3,Tv_chunk,2,2]
    expected_lidar[:, :, lidar_indexes] = (expected_noise[:, rgb_size:] - 1.5 * sigma_start).reshape(
        1, 5, len(lidar_indexes), 2, 3
    )  # [1,5,Tl_chunk,2,3]
    multiview_ar._sample_joint_chunk(
        cast(Any, _ConstantVelocityHost(device)),
        plans=[],
        data=data,
        conditional_text=[],
        unconditional_text=[],
        guidance=3.0,
        seed=7,
        num_steps=2,
        shift=5.0,
        vision_target=vision,
        lidar_target=lidar,
        num_views=2,
        frames_per_view=9,
        vision_condition=1,
        lidar_condition=0,
        chunk=chunk,
        persistent_branches=cast(Any, [([], None), ([], None)]) if persistent else None,
        retain_history=chunk_index == 0,
    )
    torch.testing.assert_close(vision, expected_vision, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(lidar, expected_lidar, atol=2e-6, rtol=2e-6)
    assert len(committed) == int(persistent and chunk_index == 0)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("sample_type", ["ode", "sde"])
@pytest.mark.parametrize("chunk_index", [0, 1])
@pytest.mark.parametrize("guidance", [1.0, 3.0])
def test_joint_student_updates_both_sensors_with_actual_fixed_step_solver(
    monkeypatch: pytest.MonkeyPatch, sample_type: str, chunk_index: int, guidance: float
) -> None:
    """Compare complete sensor chunks to an independent constant-velocity solution."""
    vision = torch.full((1, 3, 18, 2, 2), 2.0)  # [1,3,2*9,2,2]
    lidar = torch.full((1, 5, 11, 2, 3), 3.0)  # [1,5,11,2,3]
    data = GenerationDataClean(
        batch_size=1,
        is_image_batch=False,
        x0_tokens_vision=[vision.clone(), torch.full_like(vision, 1000)],  # each [1,3,18,2,2]
        x0_tokens_lidar=[lidar.clone(), torch.full_like(lidar, 2000)],  # each [1,5,11,2,3]
        num_vision_items_per_sample=[2],
        num_views_per_vision_item=[2, 2],
        num_lidar_items_per_sample=[2],
    )
    chunk = joint_ar_chunks(
        vision_frames=9,
        lidar_frames=11,
        vision_seconds_per_frame=4 / 30,
        lidar_seconds_per_frame=0.1,
        frames_per_chunk=3,
    )[chunk_index]
    branches: list[list[list[int]]] = []

    def replay_branch(host: Any, plans: Any, prefix: GenerationDataClean, text: Any) -> tuple[SimpleNamespace, None]:
        branches.append(text)
        return SimpleNamespace(
            vision=SimpleNamespace(), lidar=SimpleNamespace(), velocity_scale=1.0 if text == [[1]] else 0.5
        ), None

    monkeypatch.setattr(multiview_ar, "_build_replay_branch", replay_branch)
    host = _ConstantVelocityHost("cpu")
    host.config = SimpleNamespace(
        fixed_step_sampler_config=SimpleNamespace(t_list=[1.0, 0.5], sample_type=sample_type),
        rectified_flow_inference_config=SimpleNamespace(num_train_timesteps=1000),
    )
    for owner, names in [
        (InteractiveARGenerationOps, ("_run_ar_sampler", "_run_distilled_ar_sampler")),
        (InteractiveARScheduleOps, ("_get_ar_distilled_timestep_schedule",)),
    ]:
        for name in names:
            monkeypatch.setattr(host, name, MethodType(getattr(owner, name), host), raising=False)
    rgb_indexes = [view * 9 + frame for view in range(2) for frame in chunk.vision_frames if frame >= 1]
    lidar_indexes = list(chunk.lidar_frames)
    rgb_size, lidar_size = 3 * len(rgb_indexes) * 4, 5 * len(lidar_indexes) * 6
    noise = torch.randn(
        (1, rgb_size + lidar_size), generator=torch.Generator().manual_seed(7 + chunk.step)
    )  # [1,Dv+Dl]
    velocity = torch.cat([torch.full((1, rgb_size), 0.25), torch.full((1, lidar_size), 1.5)], dim=1)  # [1,Dv+Dl]
    velocity = (0.5 + 0.5 * guidance) * velocity  # [1,Dv+Dl]
    expected = noise - velocity  # [1,Dv+Dl]
    if sample_type == "sde":
        reinjected = torch.randn(
            noise.shape, generator=torch.Generator().manual_seed(7 + chunk.step * 1_000_003 + 9_176)
        )  # [1,Dv+Dl]
        expected = 0.5 * expected + 0.5 * reinjected - 0.5 * velocity  # [1,Dv+Dl]
    expected_vision, expected_lidar = vision.clone(), lidar.clone()  # [1,3,18,2,2], [1,5,11,2,3]
    expected_vision[:, :, rgb_indexes] = expected[:, :rgb_size].reshape(1, 3, len(rgb_indexes), 2, 2)  # [1,3,Tv,2,2]
    expected_lidar[:, :, lidar_indexes] = expected[:, rgb_size:].reshape(1, 5, len(lidar_indexes), 2, 3)  # [1,5,Tl,2,3]
    multiview_ar._sample_joint_chunk(
        cast(Any, host),
        plans=[],
        data=data,
        conditional_text=[[1]],
        unconditional_text=[[2]],
        guidance=guidance,
        seed=7,
        num_steps=99,
        shift=9.0,
        vision_target=vision,
        lidar_target=lidar,
        num_views=2,
        frames_per_view=9,
        vision_condition=1,
        lidar_condition=0,
        chunk=chunk,
        sampler_mode="distilled",
    )
    assert branches == ([[[1]]] if guidance == 1.0 else [[[1]], [[2]]])
    torch.testing.assert_close(vision, expected_vision, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(lidar, expected_lidar, atol=2e-6, rtol=2e-6)
