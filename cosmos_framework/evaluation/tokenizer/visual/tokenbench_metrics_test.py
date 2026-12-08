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

"""Tests for shared TokenBench metric helpers."""

from __future__ import annotations

import importlib.util
import math
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

pytestmark = [pytest.mark.L1, pytest.mark.CPU]


def _make_video(fill_value: float, frames: int) -> torch.Tensor:
    """Create a deterministic ``[-1, 1]`` test video."""
    return torch.full((frames, 3, 16, 16), fill_value, dtype=torch.float32)  # [T,C,H,W]


def _official_tokenbench_repo_root() -> Path:
    """Return the local clone path for the official TokenBench repo."""
    repo_root = Path(__file__).resolve().parents[4] / "tutorial" / "TokenBench_official"
    if not repo_root.exists():
        pytest.skip(f"Official TokenBench repo not found at {repo_root}")
    return repo_root


def _load_official_tokenbench_module(relative_path: str, module_name: str) -> Any:
    """Import one module from the cloned official TokenBench repo."""
    repo_root = _official_tokenbench_repo_root()
    module_path = repo_root / relative_path
    if not module_path.exists():
        pytest.skip(f"Official TokenBench module not found at {module_path}")

    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module spec for {module_path}")

    module = importlib.util.module_from_spec(spec)
    original_argv = list(sys.argv)
    original_sys_path = list(sys.path)
    try:
        sys.argv = [
            str(module_path),
            "--gtpath",
            "/tmp/tokenbench_gt",
            "--targetpath",
            "/tmp/tokenbench_recon",
            "--mode",
            "all",
            "--device",
            "cpu",
            "--ext",
            "mp4",
        ]
        sys.path.insert(0, str(repo_root))
        spec.loader.exec_module(module)
    finally:
        sys.argv = original_argv
        sys.path[:] = original_sys_path
    return module


def test_tokenbench_psnr_matches_official_clip_formula() -> None:
    """Clip PSNR should use one global-MSE scalar per video."""
    from cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics import (
        _FLOAT32_EPS,
        compute_tokenbench_clip_psnr,
        quantize_tokenbench_video,
    )

    original = _make_video(-0.25, frames=3)  # [T,C,H,W]
    reconstructed = _make_video(0.10, frames=3)  # [T,C,H,W]
    original_uint8 = quantize_tokenbench_video(original)  # [T,C,H,W]
    reconstructed_uint8 = quantize_tokenbench_video(reconstructed)  # [T,C,H,W]

    mse = ((original_uint8.to(torch.float32) - reconstructed_uint8.to(torch.float32)) ** 2).mean()  # []
    expected = 20.0 * math.log10(255.0 / (math.sqrt(float(mse.item())) + _FLOAT32_EPS))

    actual = compute_tokenbench_clip_psnr(original_uint8, reconstructed_uint8)

    assert actual == pytest.approx(expected, abs=5e-6)


def test_tokenbench_psnr_identical_images_uses_epsilon_stabilization() -> None:
    """Identical inputs should use official epsilon stabilization instead of a 100 dB cap."""
    from cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics import (
        _FLOAT32_EPS,
        compute_tokenbench_clip_psnr,
        quantize_tokenbench_video,
    )

    video = _make_video(0.0, frames=2)  # [T,C,H,W]
    video_uint8 = quantize_tokenbench_video(video)  # [T,C,H,W]

    actual = compute_tokenbench_clip_psnr(video_uint8, video_uint8)
    expected = 20.0 * math.log10(255.0 / _FLOAT32_EPS)

    assert actual == pytest.approx(expected, abs=2e-5)
    assert actual > 180.0


def test_tokenbench_quantization_stable_under_bfloat16_input() -> None:
    """TokenBench quantization should match float32 reference even for bf16 inputs."""
    from cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics import (
        quantize_tokenbench_video,
    )

    original = torch.tensor(
        [
            [
                [[-0.99804, -0.12345], [0.00123, 0.99310]],
                [[-0.77770, -0.33330], [0.44440, 0.88880]],
                [[-0.99999, -0.50010], [0.50010, 0.99999]],
            ]
        ],
        dtype=torch.float32,
    )  # [T,C,H,W]
    quantized_float32 = quantize_tokenbench_video(original)  # [T,C,H,W]
    quantized_bfloat16 = quantize_tokenbench_video(original.to(torch.bfloat16))  # [T,C,H,W]

    assert torch.equal(quantized_bfloat16, quantized_float32)


def test_restore_tokenbench_batch_shapes_unpads_padded_videos() -> None:
    """TokenBench shape restoration should slice padded videos back to the recorded size."""
    from cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics import (
        restore_tokenbench_batch_shapes,
    )

    padded_video = torch.arange(4 * 3 * 16 * 16, dtype=torch.float32).reshape(4, 3, 16, 16)  # [T,C,H,W]
    restored = restore_tokenbench_batch_shapes(
        [padded_video],
        torch.tensor([[2, 8, 12]], dtype=torch.int32),  # [B,3]
    )

    assert len(restored) == 1
    assert tuple(restored[0].shape) == (2, 3, 8, 12)
    assert torch.equal(restored[0], padded_video[:2, :, :8, :12])


def test_tokenbench_metrics_are_video_weighted(monkeypatch: pytest.MonkeyPatch) -> None:
    """Batch TokenBench payloads should count videos, not frames."""
    from cosmos_framework.evaluation.tokenizer.visual import tokenbench_metrics

    monkeypatch.setattr(tokenbench_metrics, "compute_tokenbench_video_lpips", lambda *_args, **_kwargs: 0.0)

    video_a = _make_video(-1.0, frames=1)  # [T,C,H,W]
    video_b = _make_video(1.0, frames=4)  # [T,C,H,W]
    recon_a = _make_video(-0.75, frames=1)  # [T,C,H,W]
    recon_b = _make_video(0.0, frames=4)  # [T,C,H,W]

    payload = tokenbench_metrics.summarize_tokenbench_batch_metrics(
        original_videos=[video_a, video_b],
        reconstructed_videos=[recon_a, recon_b],
        device=torch.device("cpu"),
    )

    metrics_a = tokenbench_metrics.compute_tokenbench_video_metrics(video_a, recon_a, device=torch.device("cpu"))
    metrics_b = tokenbench_metrics.compute_tokenbench_video_metrics(video_b, recon_b, device=torch.device("cpu"))
    expected_video_mean = (metrics_a.psnr + metrics_b.psnr) / 2.0
    frame_weighted_mean = (metrics_a.psnr * 1.0 + metrics_b.psnr * 4.0) / 5.0

    assert payload["psnr"]["count"] == 2
    assert payload["psnr"]["sum"] / payload["psnr"]["count"] == pytest.approx(expected_video_mean, abs=1e-6)
    assert payload["psnr"]["sum"] / payload["psnr"]["count"] != pytest.approx(frame_weighted_mean, abs=1e-3)


def test_tokenbench_metrics_can_omit_lpips_without_constructing_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Online TokenBench summaries should skip LPIPS model construction entirely."""
    from cosmos_framework.evaluation.tokenizer.visual import tokenbench_metrics

    def fail_lpips(*_args: object, **_kwargs: object) -> float:
        raise AssertionError("LPIPS must not be computed when it is disabled.")

    monkeypatch.setattr(tokenbench_metrics, "compute_tokenbench_video_lpips", fail_lpips)
    video = _make_video(-1.0, frames=1)  # [T,C,H,W]
    reconstruction = _make_video(-0.75, frames=1)  # [T,C,H,W]

    payload = tokenbench_metrics.summarize_tokenbench_batch_metrics(
        original_videos=[video],
        reconstructed_videos=[reconstruction],
        device=torch.device("cpu"),
        compute_lpips=False,
    )

    assert set(payload) == {"psnr", "ssim"}


def test_tokenbench_metrics_compute_lpips_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Offline and existing callers should retain LPIPS unless they explicitly disable it."""
    from cosmos_framework.evaluation.tokenizer.visual import tokenbench_metrics

    lpips_calls: list[torch.device] = []

    def fake_lpips(
        _original_uint8: torch.Tensor,
        _reconstructed_uint8: torch.Tensor,
        device: torch.device,
    ) -> float:
        lpips_calls.append(device)
        return 0.125

    monkeypatch.setattr(tokenbench_metrics, "compute_tokenbench_video_lpips", fake_lpips)
    video = _make_video(-1.0, frames=1)  # [T,C,H,W]
    reconstruction = _make_video(-0.75, frames=1)  # [T,C,H,W]

    payload = tokenbench_metrics.summarize_tokenbench_batch_metrics(
        original_videos=[video],
        reconstructed_videos=[reconstruction],
        device=torch.device("cpu"),
    )

    assert lpips_calls == [torch.device("cpu")]
    assert payload["lpips"] == {"sum": 0.125, "count": 1}


def test_tokenbench_ssim_matches_skimage_defaults() -> None:
    """TokenBench SSIM should numerically match the official skimage implementation."""
    from skimage.metrics import structural_similarity as skimage_ssim  # noqa: I001

    from cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics import (
        compute_tokenbench_video_ssim,
        quantize_tokenbench_video,
    )

    torch.manual_seed(0)
    original = torch.rand(2, 3, 16, 16, dtype=torch.float32) * 2.0 - 1.0  # [T,C,H,W]
    reconstructed = (original * 0.8).clamp(-1.0, 1.0)  # [T,C,H,W]

    original_uint8 = quantize_tokenbench_video(original)  # [T,C,H,W]
    reconstructed_uint8 = quantize_tokenbench_video(reconstructed)  # [T,C,H,W]

    expected_scores: list[float] = []
    for frame_idx in range(original_uint8.shape[0]):
        original_frame = original_uint8[frame_idx].permute(1, 2, 0).cpu().numpy().astype("float32")
        reconstructed_frame = reconstructed_uint8[frame_idx].permute(1, 2, 0).cpu().numpy().astype("float32")
        expected_scores.append(
            float(
                skimage_ssim(
                    original_frame,
                    reconstructed_frame,
                    data_range=255.0,
                    multichannel=True,
                    channel_axis=-1,
                )
            )
        )
    expected = sum(expected_scores) / len(expected_scores)

    actual = compute_tokenbench_video_ssim(original_uint8, reconstructed_uint8)

    assert actual == pytest.approx(expected, abs=1e-7)


def test_tokenbench_psnr_matches_official_repo_function() -> None:
    """TokenBench PSNR should exactly match the cloned official repo implementation."""
    from cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics import (
        compute_tokenbench_clip_psnr,
    )

    official_metrics_cli = _load_official_tokenbench_module(
        "token_bench/metrics_cli.py",
        "tokenbench_official_metrics_cli_psnr",
    )

    original_pixels = torch.arange(3 * 3 * 8 * 8, dtype=torch.uint8).reshape(3, 3, 8, 8)  # [T,C,H,W]
    reconstructed_pixels = torch.flip(original_pixels, dims=[0])  # [T,C,H,W]
    original_hwtc = original_pixels.permute(0, 2, 3, 1).cpu().numpy().astype("float32")  # [T,H,W,C]
    reconstructed_hwtc = reconstructed_pixels.permute(0, 2, 3, 1).cpu().numpy().astype("float32")  # [T,H,W,C]

    official_value = official_metrics_cli.PSNR(original_hwtc, reconstructed_hwtc)
    current_value = compute_tokenbench_clip_psnr(original_pixels, reconstructed_pixels)

    assert current_value == pytest.approx(official_value, abs=1e-12)


def test_tokenbench_ssim_matches_official_repo_function() -> None:
    """TokenBench SSIM should exactly match the cloned official repo implementation."""
    from cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics import (
        compute_tokenbench_video_ssim,
    )

    official_metrics_cli = _load_official_tokenbench_module(
        "token_bench/metrics_cli.py",
        "tokenbench_official_metrics_cli_ssim",
    )

    original_pixels = torch.arange(4 * 3 * 8 * 8, dtype=torch.uint8).reshape(4, 3, 8, 8)  # [T,C,H,W]
    reconstructed_pixels = original_pixels.roll(shifts=1, dims=0)  # [T,C,H,W]
    original_hwtc = original_pixels.permute(0, 2, 3, 1).cpu().numpy().astype("float32")  # [T,H,W,C]
    reconstructed_hwtc = reconstructed_pixels.permute(0, 2, 3, 1).cpu().numpy().astype("float32")  # [T,H,W,C]

    official_value = official_metrics_cli.SSIM(original_hwtc, reconstructed_hwtc)
    current_value = compute_tokenbench_video_ssim(original_pixels, reconstructed_pixels)

    assert current_value == pytest.approx(float(official_value), abs=1e-12)


def test_tokenbench_lpips_conversion_matches_official_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    """TokenBench LPIPS preprocessing and frame averaging should match the official repo."""
    from cosmos_framework.evaluation.tokenizer.visual import tokenbench_metrics

    official_metrics_cli = _load_official_tokenbench_module(
        "token_bench/metrics_cli.py",
        "tokenbench_official_metrics_cli_lpips",
    )

    class FakeLPIPSModel:
        def __call__(self, original: torch.Tensor, reconstructed: torch.Tensor) -> torch.Tensor:
            delta = torch.mean(torch.abs(original - reconstructed))  # []
            return delta.reshape(1)  # [1]

    monkeypatch.setattr(tokenbench_metrics, "get_tokenbench_lpips_model", lambda _device: FakeLPIPSModel())

    original_pixels = torch.arange(3 * 3 * 8 * 8, dtype=torch.uint8).reshape(3, 3, 8, 8)  # [T,C,H,W]
    reconstructed_pixels = (255 - original_pixels).to(torch.uint8)  # [T,C,H,W]
    original_hwtc = original_pixels.permute(0, 2, 3, 1).cpu().numpy().astype("float32")  # [T,H,W,C]
    reconstructed_hwtc = reconstructed_pixels.permute(0, 2, 3, 1).cpu().numpy().astype("float32")  # [T,H,W,C]
    fake_model = FakeLPIPSModel()

    official_value = official_metrics_cli.LPIPS(original_hwtc, reconstructed_hwtc, fake_model)
    current_value = tokenbench_metrics.compute_tokenbench_video_lpips(
        original_pixels,
        reconstructed_pixels,
        device=torch.device("cpu"),
    )

    assert current_value == pytest.approx(float(official_value), abs=1e-12)


def test_tokenbench_fvd_preprocess_matches_official_repo() -> None:
    """TokenBench FVD preprocessing should match the cloned official repo implementation."""
    from cosmos_framework.evaluation.metrics.fvd import preprocess_single as current_preprocess_single

    official_fvd = _load_official_tokenbench_module(
        "token_bench/fvd.py",
        "tokenbench_official_fvd",
    )

    video = torch.linspace(0.0, 1.0, steps=3 * 10 * 12 * 18, dtype=torch.float32).reshape(3, 10, 12, 18)  # [C,T,H,W]
    official_value = official_fvd.preprocess_single(video.clone(), resolution=224, sequence_length=7)  # [C,T,H,W]
    current_value = current_preprocess_single(video.clone(), resolution=224, sequence_length=7)  # [C,T,H,W]

    assert torch.equal(current_value, official_value)


def test_tokenbench_video_metrics_raise_on_shape_mismatch() -> None:
    """TokenBench metric helpers should reject mismatched video shapes instead of cropping."""
    from cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics import (
        compute_tokenbench_video_metrics,
    )

    original = _make_video(-0.5, frames=3)  # [T,C,H,W]
    reconstructed = torch.full((3, 3, 14, 16), 0.5, dtype=torch.float32)  # [T,C,H,W]

    with pytest.raises(ValueError, match="matching TokenBench video shapes"):
        compute_tokenbench_video_metrics(original, reconstructed, device=torch.device("cpu"))


def test_construct_tokenbench_lpips_model_uses_vgg(monkeypatch: pytest.MonkeyPatch) -> None:
    """TokenBench LPIPS should request the VGG backbone from the lpips package."""
    from cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics import (
        _construct_tokenbench_lpips_model,
    )

    captured: dict[str, str] = {}

    class _FakeLPIPSModel:
        def __init__(self, net: str) -> None:
            captured["net"] = net

        def to(self, _device: torch.device) -> "_FakeLPIPSModel":
            return self

        def eval(self) -> "_FakeLPIPSModel":
            return self

        def parameters(self) -> list[torch.Tensor]:
            return []

    monkeypatch.setitem(sys.modules, "lpips", SimpleNamespace(LPIPS=_FakeLPIPSModel))

    _construct_tokenbench_lpips_model(torch.device("cpu"))

    assert captured["net"] == "vgg"


def test_tokenbench_lpips_uses_frame_mean(monkeypatch: pytest.MonkeyPatch) -> None:
    """TokenBench LPIPS should average one scalar per frame into one scalar per video."""
    from cosmos_framework.evaluation.tokenizer.visual import tokenbench_metrics

    class _FakeLPIPSModel:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, _original: torch.Tensor, _reconstructed: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return torch.tensor([float(self.calls)], dtype=torch.float32)

    monkeypatch.setattr(tokenbench_metrics, "get_tokenbench_lpips_model", lambda _device: _FakeLPIPSModel())

    original = _make_video(-0.2, frames=3)  # [T,C,H,W]
    reconstructed = _make_video(0.1, frames=3)  # [T,C,H,W]
    original_uint8 = tokenbench_metrics.quantize_tokenbench_video(original)  # [T,C,H,W]
    reconstructed_uint8 = tokenbench_metrics.quantize_tokenbench_video(reconstructed)  # [T,C,H,W]

    actual = tokenbench_metrics.compute_tokenbench_video_lpips(
        original_uint8,
        reconstructed_uint8,
        device=torch.device("cpu"),
    )

    assert actual == pytest.approx(2.0)


def test_tokenbench_lpips_model_init_uses_shared_cache_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    """LPIPS model initialization should warm shared weights once and cache per device."""
    from cosmos_framework.evaluation.tokenizer.visual import tokenbench_metrics

    cache_calls: list[tuple[str, tuple[str, ...]]] = []

    class _FakeLPIPSModel:
        pass

    def fake_warmup(
        cache_key: str,
        constructor: Callable[[], object],
        *,
        required_cache_filenames: tuple[str, ...] = (),
    ) -> object:
        cache_calls.append((cache_key, required_cache_filenames))
        return constructor()

    tokenbench_metrics._LPIPS_MODELS.clear()
    monkeypatch.setattr(tokenbench_metrics, "construct_with_shared_cache_warmup", fake_warmup)
    monkeypatch.setattr(tokenbench_metrics, "_construct_tokenbench_lpips_model", lambda _device: _FakeLPIPSModel())

    model_a = tokenbench_metrics.get_tokenbench_lpips_model(torch.device("cpu"))
    model_b = tokenbench_metrics.get_tokenbench_lpips_model(torch.device("cpu"))

    assert isinstance(model_a, _FakeLPIPSModel)
    assert model_a is model_b
    assert cache_calls == [("tokenbench_lpips_vgg_v1", ("vgg16-397923af.pth",))]


def test_tokenbench_frame_psnr_trace_uses_quantized_formula() -> None:
    """Per-frame diagnostic traces should reuse the quantized TokenBench PSNR formula."""
    from cosmos_framework.evaluation.tokenizer.visual.tokenbench_metrics import (
        compute_tokenbench_clip_psnr,
        compute_tokenbench_frame_psnr_trace,
        quantize_tokenbench_video,
    )

    original = _make_video(-0.3, frames=2)  # [T,C,H,W]
    reconstructed = _make_video(0.2, frames=2)  # [T,C,H,W]

    trace = compute_tokenbench_frame_psnr_trace(original, reconstructed)
    original_uint8 = quantize_tokenbench_video(original)  # [T,C,H,W]
    reconstructed_uint8 = quantize_tokenbench_video(reconstructed)  # [T,C,H,W]
    expected = [
        compute_tokenbench_clip_psnr(original_uint8[frame_idx], reconstructed_uint8[frame_idx])
        for frame_idx in range(original_uint8.shape[0])
    ]

    assert trace == pytest.approx(expected, abs=1e-6)


def test_tokenbench_frame_lpips_trace_returns_one_value_per_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """Per-frame LPIPS diagnostics should return one scalar per frame in order."""
    from cosmos_framework.evaluation.tokenizer.visual import tokenbench_metrics

    class _FakeLPIPSModel:
        def __init__(self) -> None:
            self.calls = 0

        def __call__(self, _original: torch.Tensor, _reconstructed: torch.Tensor) -> torch.Tensor:
            self.calls += 1
            return torch.tensor([float(self.calls)], dtype=torch.float32)

    monkeypatch.setattr(tokenbench_metrics, "get_tokenbench_lpips_model", lambda _device: _FakeLPIPSModel())

    original = _make_video(-0.3, frames=2)  # [T,C,H,W]
    reconstructed = _make_video(0.2, frames=2)  # [T,C,H,W]
    lpips_trace = tokenbench_metrics.compute_tokenbench_frame_lpips_trace(
        original,
        reconstructed,
        device=torch.device("cpu"),
    )

    assert lpips_trace == pytest.approx([1.0, 2.0])


class TestValidationMetricPrecision:
    """Validation metrics must not inherit the model's reduced-precision autocast."""

    def test_tokenbench_lpips_disables_outer_autocast(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Online and ActivityNet TokenBench LPIPS paths should stay in FP32."""
        from cosmos_framework.evaluation.tokenizer.visual import tokenbench_metrics

        class CaptureLPIPS(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.autocast_states: list[bool] = []
                self.input_dtypes: list[tuple[torch.dtype, torch.dtype]] = []

            def forward(self, original: torch.Tensor, reconstructed: torch.Tensor) -> torch.Tensor:  # returns: [1]
                self.autocast_states.append(torch.is_autocast_enabled("cpu"))
                self.input_dtypes.append((original.dtype, reconstructed.dtype))
                return torch.tensor([0.125], dtype=torch.float32)  # [1]

        capture_lpips = CaptureLPIPS()
        monkeypatch.setattr(tokenbench_metrics, "get_tokenbench_lpips_model", lambda _device: capture_lpips)
        original = torch.zeros(1, 3, 8, 8, dtype=torch.uint8)  # [T,C,H,W]
        reconstructed = torch.ones_like(original)  # [T,C,H,W]

        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            video_value = tokenbench_metrics.compute_tokenbench_video_lpips(
                original,
                reconstructed,
                torch.device("cpu"),
            )
            frame_values = tokenbench_metrics.compute_tokenbench_frame_lpips_trace(
                original.float().div(127.5).sub(1.0),  # [T,C,H,W]
                reconstructed.float().div(127.5).sub(1.0),  # [T,C,H,W]
                torch.device("cpu"),
            )

        assert video_value == pytest.approx(0.125)
        assert frame_values == pytest.approx([0.125])
        assert capture_lpips.autocast_states == [False, False]
        assert capture_lpips.input_dtypes == [(torch.float32, torch.float32)] * 2
