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

"""Exercise cuDNN plans through the network's real multiview packer and dispatch."""

import pytest
import torch

from cosmos_framework.model.attention.flex.cudnn import flex_cudnn_unavailable_reason
from cosmos_framework.model.attention.flex.torch_backend import resolve_flex_backend
from cosmos_framework.model.mot import network_multiview_forward_test as harness
from cosmos_framework.model.mot.attention.mot_attention import SplitInfo


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuDNN flex attention requires CUDA.")
@pytest.mark.parametrize(("compiled", "cape"), [(False, False), (True, False), (True, True)])
def test_flex_cudnn_network_matches_reference_forward_and_backward(
    monkeypatch: pytest.MonkeyPatch, compiled: bool, cape: bool
) -> None:
    """The model builds the plan once; eager or compiled decoder dispatch consumes it."""
    device = torch.device("cuda")
    unavailable = flex_cudnn_unavailable_reason(device)
    if unavailable is not None:
        pytest.skip(unavailable)
    head_dim = 128 if cape else 64
    monkeypatch.setattr(harness, "HIDDEN_SIZE", harness.NUM_HEADS * head_dim)
    monkeypatch.setattr(harness, "HEAD_DIM", head_dim)
    monkeypatch.setattr(harness, "FRAMES_PER_VIEW", 8)
    monkeypatch.setattr(harness, "LATENT_T", 16)
    outputs: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []
    for backend in ("maskless" if cape else "flex_triton", "flex_cudnn"):
        torch.manual_seed(192)
        network = harness._multiview_network(
            backend=backend,
            device=device,
            temporal_window_seconds=(-0.67, 0.67),
            geometry_position_encoding="rotary_cape" if cape else "baseline",
        ).to(dtype=torch.bfloat16)
        network.config.multiview_attention_config.mask.cross_view.attends_first_frame = True
        if compiled and backend == "flex_cudnn":
            network.language_model.forward = torch.compile(
                network.language_model.forward, fullgraph=True, dynamic=False
            )
        packed = harness._multiview_packed_sequence()
        if cape:
            poses = torch.eye(4).repeat(harness.NUM_VIEWS, 1, 1)  # [V,4,4]
            poses[1, 0, 3] = 1.25
            packed.rotary_cape_poses_per_sample = [poses]
        predictions = network(packed)["preds_vision"][0]  # [1,C,V*T,H,W]
        predictions.float().square().mean().backward()  # []
        attention = network.language_model.seen_attention_mask
        assert isinstance(attention, SplitInfo)
        if backend == "flex_cudnn":
            assert attention.flex_cudnn_plan is not None
            assert attention.flex_block_mask is None
            assert attention.multiview_maskless is None
        outputs.append(predictions.detach().float())  # list[[1,C,V*T,H,W]]
        gradient = network.vae2llm.weight.grad  # [hidden,patch_features] | None
        assert gradient is not None
        assert bool(torch.isfinite(gradient).all())
        gradients.append(gradient.detach().float())  # list[[hidden,patch_features]]

    torch.testing.assert_close(outputs[1], outputs[0], atol=1e-2, rtol=2e-2)
    error = (gradients[1] - gradients[0]).norm() / gradients[0].norm().clamp_min(1e-12)  # []
    assert float(error) < 0.03


@pytest.mark.L0
@pytest.mark.GPU
@pytest.mark.skipif(not torch.cuda.is_available(), reason="FlexAttention kernels require CUDA.")
@pytest.mark.parametrize("backend", ["flex_triton", "flex_flash"])
def test_rotary_cape_flex_backends_match_maskless_forward_and_backward(
    monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    """CaPE rotates Q/K in dispatch, before the backend is chosen, so every Flex kernel matches the maskless folds.

    Compiled as training and inference compile (``use_duck_shape=False``): with duck shapes FA4 refuses this mask
    for capturing a symbolic scalar, with or without CaPE.
    """
    monkeypatch.setattr(torch.fx.experimental._config, "use_duck_shape", False)
    device = torch.device("cuda")
    try:
        resolve_flex_backend(device, backend)
    except ValueError as error:
        pytest.skip(str(error))
    monkeypatch.setattr(harness, "HIDDEN_SIZE", harness.NUM_HEADS * 128)
    monkeypatch.setattr(harness, "HEAD_DIM", 128)
    monkeypatch.setattr(harness, "FRAMES_PER_VIEW", 8)
    monkeypatch.setattr(harness, "LATENT_T", 16)
    outputs: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []
    for run_backend in ("maskless", backend):
        torch.manual_seed(192)
        network = harness._multiview_network(
            backend=run_backend,
            device=device,
            temporal_window_seconds=(-0.67, 0.67),
            geometry_position_encoding="rotary_cape",
        ).to(dtype=torch.bfloat16)
        network.config.multiview_attention_config.mask.cross_view.attends_first_frame = True
        packed = harness._multiview_packed_sequence()
        poses = torch.eye(4).repeat(harness.NUM_VIEWS, 1, 1)  # [V,4,4]
        poses[1, 0, 3] = 1.25
        packed.rotary_cape_poses_per_sample = [poses]
        predictions = network(packed)["preds_vision"][0]  # [1,C,V*T,H,W]
        predictions.float().square().mean().backward()  # []
        attention = network.language_model.seen_attention_mask
        assert isinstance(attention, SplitInfo)
        assert attention.rotary_cape_payload is not None
        if run_backend != "maskless":
            assert attention.flex_block_mask is not None
        outputs.append(predictions.detach().float())  # list[[1,C,V*T,H,W]]
        gradient = network.vae2llm.weight.grad  # [hidden,patch_features] | None
        assert gradient is not None
        gradients.append(gradient.detach().float())  # list[[hidden,patch_features]]

    torch.testing.assert_close(outputs[1], outputs[0], atol=1e-2, rtol=2e-2)
    error = (gradients[1] - gradients[0]).norm() / gradients[0].norm().clamp_min(1e-12)  # []
    assert float(error) < 0.03
