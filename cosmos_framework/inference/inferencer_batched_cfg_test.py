# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1


"""Per-batch resolution of ``use_batched_cfg`` in the inferencer.

The policy itself is covered by ``batched_cfg_policy_test.py``; these tests cover the wiring: the token count a
packed batch carries (every sample counted, then sharded over context-parallel ranks), the device that is asked,
and the cases the inferencer declines because they were never measured.
"""

from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.inference import inferencer
from cosmos_framework.inference.preprocessing.omni_requests import ModelMode

_H100 = "NVIDIA H100 80GB HBM3"


def _pipeline() -> SimpleNamespace:
    return SimpleNamespace(
        tokenizer_vision_gen=SimpleNamespace(spatial_compression_factor=16, temporal_compression_factor=4),
        config=SimpleNamespace(diffusion_expert_config=SimpleNamespace(patch_spatial=2)),
    )


def _executor() -> SimpleNamespace:
    return SimpleNamespace(pipeline=_pipeline())


def _sample(width: int, height: int, num_frames: int, **overrides: Any) -> SimpleNamespace:
    fields: dict[str, Any] = {
        "model_mode": ModelMode.TEXT2VIDEO,
        "editing_instruction": None,
        "num_frames": num_frames,
        "vision_size": (width, height),
        "vision_tokenizer_resolution": None,
        "multiview": None,
        "autoregressive": False,
        "guidance": 6.0,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(("cp_size", "expected"), [(1, 5340), (2, 2670), (8, 668)])
def test_a_mixed_batch_is_counted_by_the_sum_of_its_samples(cp_size: int, expected: int) -> None:
    """A 60-token image, an 880-token image and a 4,400-token clip carry 5,340 tokens, not 3 x 60."""
    batch = [_sample(320, 192, 1), _sample(1280, 720, 1), _sample(1280, 720, 17)]

    assert inferencer._batched_cfg_gen_tokens(batch, _pipeline(), cp_size) == expected


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    "unmeasured",
    [
        {"model_mode": ModelMode.REASONER},
        {"model_mode": ModelMode.POLICY},
        {"multiview": object()},
        {"vision_tokenizer_resolution": "1080"},
        {"model_mode": ModelMode.VIDEO2VIDEO, "editing_instruction": "make it night"},
        {"autoregressive": True},
    ],
    ids=["reasoner", "policy", "multiview", "high-resolution", "editing", "autoregressive"],
)
def test_one_unmeasured_sample_makes_the_whole_batch_unknown(unmeasured: dict[str, Any]) -> None:
    batch = [_sample(320, 192, 1), _sample(1280, 720, 1, **unmeasured)]

    assert inferencer._batched_cfg_gen_tokens(batch, _pipeline(), 1) is None


@pytest.mark.L0
@pytest.mark.CPU
def test_a_pipeline_without_vision_geometry_is_unknown() -> None:
    assert inferencer._batched_cfg_gen_tokens([_sample(320, 192, 1)], SimpleNamespace(), 1) is None


@pytest.mark.L0
@pytest.mark.CPU
@pytest.mark.parametrize(
    ("mode", "size", "num_frames", "device", "cp_size", "cfgp_size", "expected"),
    [
        # auto: 256p x 25f is far under the 5,000-token ceiling on a measured device...
        ("auto", (448, 256), 25, _H100, 1, 1, True),
        # ...a 189-frame 480p clip is 18,720 tokens on one GPU but 2,340 per rank at CP=8...
        ("auto", (832, 480), 189, _H100, 1, 1, False),
        ("auto", (832, 480), 189, _H100, 8, 1, True),
        # ...an unmeasured or unknown device declines, including H100 variants that were never benchmarked.
        ("auto", (448, 256), 25, "NVIDIA A100-SXM4-80GB", 1, 1, False),
        ("auto", (448, 256), 25, "NVIDIA H100 PCIe", 1, 1, False),
        ("auto", (448, 256), 25, None, 1, 1, False),
        # CFG parallelism takes precedence over every mode.
        ("auto", (448, 256), 25, _H100, 1, 2, False),
        ("on", (448, 256), 25, _H100, 1, 2, False),
        # Forced modes skip the workload and the device.
        ("on", (832, 480), 189, None, 1, 1, True),
        ("off", (448, 256), 25, _H100, 1, 1, False),
    ],
)
def test_batch_resolution(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    size: tuple[int, int],
    num_frames: int,
    device: str | None,
    cp_size: int,
    cfgp_size: int,
    expected: bool,
) -> None:
    monkeypatch.setattr(inferencer, "_current_device_name", lambda: device)
    batch = [_sample(*size, num_frames)]

    resolved = inferencer._resolve_batch_batched_cfg(
        mode,
        batch,
        _executor(),
        cp_size=cp_size,
        cfgp_size=cfgp_size,  # type: ignore[arg-type]
    )

    assert resolved is expected


@pytest.mark.L0
@pytest.mark.CPU
def test_a_distilled_executor_runs_at_guidance_one_so_nothing_is_batched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inferencer, "_current_device_name", lambda: _H100)
    monkeypatch.setattr(inferencer, "distilled_sampling_options", lambda executor: {"guidance": 1.0})

    assert not inferencer._resolve_batch_batched_cfg(
        "auto", [_sample(448, 256, 25)], _executor(), cp_size=1, cfgp_size=1
    )


@pytest.mark.L0
@pytest.mark.CPU
def test_device_name_follows_the_current_cuda_device_not_gpu_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    names = {0: "NVIDIA A100-SXM4-80GB", 1: "NVIDIA H100 80GB HBM3"}
    monkeypatch.setattr(inferencer.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(inferencer.torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(inferencer.torch.cuda, "get_device_name", lambda index: names[index])
    inferencer._cuda_device_name.cache_clear()
    try:
        assert inferencer._current_device_name() == "NVIDIA H100 80GB HBM3"
    finally:
        inferencer._cuda_device_name.cache_clear()


@pytest.mark.L0
@pytest.mark.CPU
def test_device_name_is_unknown_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(inferencer.torch.cuda, "is_available", lambda: False)

    assert inferencer._current_device_name() is None
