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

"""Codec/metric invariants for the vision reconstruction quality benchmark.

These pin the exact numerical contract the benchmark bundle and the reference
table were produced with. If any of these fail after an edit, the benchmark's
scores are no longer comparable with previously published numbers.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cosmos_framework.evaluation.tokenizer.visual.vision import codecs, metrics, seg_decode
from cosmos_framework.evaluation.tokenizer.visual.vision.cli import parse_args
from cosmos_framework.evaluation.tokenizer.visual.vision.runner import (
    UniAEEvalRunner,
    load_reconstructor,
)

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def test_depth_codec_is_continuous_and_bijective():
    depth = np.linspace(0, codecs.DEPTH_DMAX, 40000).reshape(200, 200)
    rgb = codecs.encode_depth(depth)
    decoded = codecs.decode_depth(rgb)
    rel = np.abs(decoded - depth) / np.maximum(depth, 0.1)
    # Continuous cube-edge codec: ~11-bit precision, far more than 256 colors.
    assert np.median(rel) < 0.005
    assert len(np.unique(rgb.reshape(-1, 3), axis=0)) > 1000


def test_depth_codec_clamps_out_of_range_to_dmax_color():
    far = np.array([[100.0, 160.0, 300.0, np.inf]])
    rgb = codecs.encode_depth(far)
    assert len(np.unique(rgb.reshape(-1, 3), axis=0)) == 1
    decoded = codecs.decode_depth(rgb)
    assert np.all(np.abs(decoded - codecs.DEPTH_DMAX) < 2.0)
    # NaN / negative collapse to the near color, not garbage.
    near = codecs.decode_depth(codecs.encode_depth(np.array([[np.nan, -5.0]])))
    assert np.all(near < 0.5)


def test_depth_codec_pinned_bytes():
    # Byte-level pin: bundle targets and reference scores depend on these exact colors.
    rgb = codecs.encode_depth(np.array([[0.0, 5.0, 10.0, 40.0, 80.0]]))
    expected = np.array(
        [[[0, 0, 0], [0, 255, 227], [64, 0, 255], [255, 184, 255], [255, 233, 255]]],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(rgb, expected)


def test_normal_codec_encode_decode():
    rng = np.random.default_rng(0)
    normal = rng.normal(size=(64, 64, 3)).astype(np.float32)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    decoded = codecs.decode_normal(codecs.encode_normal(normal))
    angles = np.degrees(np.arccos(np.clip((normal * decoded).sum(-1), -1, 1)))
    assert angles.max() < 0.5


def test_seg_palette_pinned():
    palette = codecs.seg_palette(150)
    assert len(palette) == 151
    assert palette[0] == [0, 0, 0]
    assert palette[1] == [230, 25, 75]  # "red" #E6194B
    assert palette[40] == [255, 140, 0]  # "darkorange" #FF8C00, last named color
    # First farthest-point-sampled extensions beyond the 40 named colors.
    assert palette[41:44] == [[0, 0, 255], [0, 255, 0], [0, 34, 0]]


def test_seg_guarded_decode_recovers_labels_through_boundary_blends():
    rng = np.random.default_rng(0)
    palette = np.asarray(codecs.seg_palette(150), np.uint8)
    label = np.zeros((96, 128), np.int32)
    label[10:50, 20:80] = 3
    label[40:90, 60:120] = 77
    ids = [0, 3, 77]
    image = palette[label].astype(np.float32)
    blurred = image.copy()
    blurred[1:-1, 1:-1] = (
        image[:-2, 1:-1] + image[2:, 1:-1] + image[1:-1, :-2] + image[1:-1, 2:] + image[1:-1, 1:-1]
    ) / 5.0
    noisy = np.clip(blurred + rng.normal(0, 6, blurred.shape), 0, 255).astype(np.uint8)

    predicted = seg_decode.decode_semantic_palette(noisy, palette, ids)
    cm, fn_bg = metrics.seg_confusion(predicted, label, 150)
    result = metrics.seg_aggregate([(cm, fn_bg)], 150)
    assert result["mIoU"] > 99.0
    # Perfect input decodes exactly.
    exact = seg_decode.decode_semantic_palette(palette[label], palette, ids)
    np.testing.assert_array_equal(exact, label)


def test_depth_metrics_protocol():
    rng = np.random.default_rng(1)
    gt = rng.uniform(0.5, 60.0, (200, 300))
    perfect = metrics.compute_depth(gt.copy(), gt, 0.001, 80.0, "eigen")
    assert perfect["d1"] == 1.0 and perfect["abs_rel"] < 1e-12
    # Eigen crop restricts the scored region.
    assert perfect["n"] < gt.size
    scaled = metrics.compute_depth(gt * 1.3, gt, 0.001, 80.0, "none")
    assert scaled["d1"] == 0.0  # ratio 1.3 > 1.25 everywhere
    empty = metrics.compute_depth(gt, np.zeros_like(gt), 0.001, 80.0, "none")
    assert empty is None


def test_normal_angular_error_masks_invalid():
    gt = np.zeros((4, 4, 3), np.float32)
    gt[..., 2] = 1.0
    pred = gt.copy()
    pred[0, 0] = [1.0, 0.0, 0.0]
    mask = np.ones((4, 4), bool)
    mask[0, 1] = False
    angles = metrics.normal_angular_error(pred, gt, mask)
    assert angles.size == 15
    assert np.isclose(angles.max(), 90.0)


def test_uniae_eval_runner_preserves_dense_media_layout() -> None:
    class _FakeTokenizer:
        patch_size: tuple[int, int, int] = (4, 16, 16)

        def encode(self, images: torch.Tensor, return_features: bool = False) -> dict[str, torch.Tensor | int]:
            assert not return_features
            assert images.ndim == 4
            latent = images[:, None].permute(0, 1, 2, 3, 4).contiguous()  # [B,T,C,H,W]
            return {"latent": latent, "original_temporal_length": 1}

        def decode(self, encoded: object, use_discrete: bool = False) -> torch.Tensor:
            assert not use_discrete
            assert isinstance(encoded, dict)
            latent = encoded["latent"]
            assert isinstance(latent, torch.Tensor)
            return latent * 2.0  # [B,T,C,H,W]

    media = torch.linspace(-1.0, 1.0, 2 * 3 * 1 * 4 * 5).reshape(2, 3, 1, 4, 5)  # [B,C,T,H,W]
    reconstruction = UniAEEvalRunner(_FakeTokenizer()).reconstruct(media)  # [B,C,T,H,W]

    assert reconstruction.shape == media.shape
    assert reconstruction.dtype == torch.float32
    expected = (media * 2.0).clamp(-1.0, 1.0)  # [B,C,T,H,W]
    torch.testing.assert_close(reconstruction, expected)


def test_uniae_load_requires_config_path() -> None:
    with pytest.raises(ValueError, match="config_path is required"):
        load_reconstructor(
            "uniae",
            "s3://bucket/checkpoint",
            device=torch.device("cpu"),
            s3_credential=None,
        )


def test_vision_cli_accepts_expected_checkpoint_sha256() -> None:
    args = parse_args(
        [
            "--recon_model",
            "wan2pt2",
            "--checkpoint",
            "s3://bucket/Wan2.2_VAE.pth",
            "--expected_checkpoint_sha256",
            "a" * 64,
            "--checkpoint_iteration",
            "0",
            "--job_id",
            "manual-wan-reference",
        ]
    )

    assert args.expected_checkpoint_sha256 == "a" * 64
    assert args.checkpoint_iteration == 0
    assert args.job_id == "manual-wan-reference"


def test_uniae_fp32_loader_enables_tf32(monkeypatch: pytest.MonkeyPatch) -> None:
    import cosmos_framework.configs.core as lazy_config
    import cosmos_framework.configs.core.lazy as lazy_module
    from cosmos_framework.evaluation.tokenizer import model_runners as checkpoint_module

    class _FakeNetwork(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))  # []

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.network = _FakeNetwork()

        def to(self, device: torch.device) -> "_FakeModel":
            assert device.type == "cuda"
            return self

    model = _FakeModel()
    config = type("_Config", (), {"model": object()})()
    monkeypatch.setattr(lazy_module.LazyConfig, "load", staticmethod(lambda _path: config))
    monkeypatch.setattr(lazy_config, "instantiate", lambda _config: model)
    monkeypatch.setattr(
        checkpoint_module,
        "load_torch_checkpoint",
        lambda *_args, **_kwargs: {"model": model.state_dict()},
    )
    # Record the loader's precision settings instead of applying them: writing the legacy TF32 flags (also through
    # monkeypatch's restore) after an earlier torch.set_float32_matmul_precision() in the same test process mixes the
    # legacy and new precision APIs, and a later test that reads the matmul precision then raises.
    precision: list[str] = []
    monkeypatch.setattr(torch, "set_float32_matmul_precision", precision.append)
    monkeypatch.setattr(torch.backends.cuda, "matmul", SimpleNamespace(allow_tf32=False))
    monkeypatch.setattr(torch.backends, "cudnn", SimpleNamespace(allow_tf32=False))

    checkpoint_module.load_uniae_model(
        "config.py",
        "checkpoint.pt",
        precision="float32",
        device=torch.device("cuda"),
    )

    assert precision == ["high"]
    assert torch.backends.cuda.matmul.allow_tf32 is True
    assert torch.backends.cudnn.allow_tf32 is True


@pytest.mark.parametrize(
    ("precision", "expected_compute_precision"),
    [(None, "float32"), ("bfloat16", "bfloat16")],
)
def test_uniae_reconstructor_keeps_fp32_input_and_parameters(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    precision: str | None,
    expected_compute_precision: str,
) -> None:
    from cosmos_framework.evaluation.tokenizer.visual.vision import runner as runner_module

    captured: dict[str, object] = {}

    class _FakeModel:
        pass

    class _FakeTokenizer:
        patch_size: tuple[int, int, int] = (4, 16, 16)

        def __init__(
            self,
            model: object,
            device: str,
            dtype: torch.dtype,
        ) -> None:
            captured.update(
                model=model,
                device=device,
                dtype=dtype,
            )

    def _load_uniae_model(**kwargs: object) -> tuple[_FakeModel, None]:
        captured.update(kwargs)
        return _FakeModel(), None

    monkeypatch.setattr(runner_module, "load_uniae_model", _load_uniae_model)
    monkeypatch.setattr(runner_module, "Tokenizer", _FakeTokenizer)
    checkpoint_path = tmp_path / "checkpoint.pt"
    checkpoint_path.write_bytes(b"checkpoint")

    reconstructor = load_reconstructor(
        "uniae",
        str(checkpoint_path),
        config_path="config.py",
        device=torch.device("cpu"),
        s3_credential=None,
        precision=precision,
    )

    assert captured["precision"] == expected_compute_precision
    assert captured["dtype"] == torch.float32
    assert reconstructor._dtype == torch.float32
