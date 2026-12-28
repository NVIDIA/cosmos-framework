# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Exercise replay backend selection before building a multiview model."""

import pytest
import torch

from cosmos_framework.model.mot.causal import cudnn_replay as replay


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize("capability", [(9, 0), (10, 0), (10, 3)])
@pytest.mark.parametrize("preference", ["auto", "maskless"])
def test_optional_replay_dependencies(monkeypatch, capability, preference):
    device = torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: capability)
    monkeypatch.setattr(replay, "flex_cudnn_unavailable_reason", lambda _: "missing optional packages")
    assert replay.resolve_replay_backend(preference, device) == "flex_triton"
    with pytest.raises(RuntimeError, match="missing optional packages"):
        replay.resolve_replay_backend("flex_cudnn", device)
    monkeypatch.setattr(replay, "flex_cudnn_unavailable_reason", lambda _: None)
    assert replay.resolve_replay_backend(preference, device) == "flex_cudnn"
    assert replay.resolve_replay_backend("flex_cudnn", device) == "flex_cudnn"
    assert replay.resolve_replay_backend("flex_flash", device) == "flex_flash"
    assert replay.resolve_replay_backend("flex_triton", device) == "flex_triton"


@pytest.mark.L0
@pytest.mark.CPU
def test_replay_fallback_requires_supported_cuda(monkeypatch):
    assert replay.resolve_replay_backend("maskless", None) == "flex_triton"
    with pytest.raises(RuntimeError, match="CUDA"):
        replay.resolve_replay_backend("maskless", torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (8, 9))
    assert replay.resolve_replay_backend("maskless", torch.device("cuda")) == "flex_triton"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (7, 5))
    with pytest.raises(RuntimeError, match="SM75"):
        replay.resolve_replay_backend("auto", torch.device("cuda"))
