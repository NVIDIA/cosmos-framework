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

"""The published radar tokenizer binding (retirement row 14, the twin of ``loading/lidar.py``): the bundled document
and the model's declaration must agree, a checkpoint without the bundle fails by name."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cosmos_framework.inference.loading import radar

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _snapshot(tmp_path: Path, *, bundle: dict[str, Any] | None, model: dict[str, Any] | None = None) -> SimpleNamespace:
    config = {
        "radar_tokenizer": {
            "_target": "radar_tokenizer_interface",
            "load_checkpoint": True,
            "temporal_compression_factor": 1,
        },
        "radar_state_ch": 128,
        "radar_fps": 20.0,
    }
    if model is not None:
        config.update(model)
    if bundle is not None:
        directory = tmp_path / radar.RADAR_BUNDLE_DIRECTORY
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text(json.dumps(bundle))
        (directory / "diffusion_pytorch_model.safetensors").write_bytes(b"w")
    return SimpleNamespace(path=tmp_path, config={"model": {"config": config}}, transformer={})


def _bundle(**overrides: Any) -> dict[str, Any]:
    bundle: dict[str, Any] = {
        "dtype": "float32",
        "fps": 20.0,
        "latent_channels": 128,
        "temporal_compression_factor": 1,
        "spatial_compression_factor": 16,
        "network_config": {"z_dim": 128, "doppler_representation": "phase_plus_a"},
        "sample_posterior": False,
        "apply_validity_mask": True,
    }
    bundle.update(overrides)
    return bundle


def test_the_bundle_is_bound_with_its_constructor_fields(tmp_path: Path) -> None:
    settings = radar.published_radar_tokenizer_settings(_snapshot(tmp_path, bundle=_bundle()))  # type: ignore[arg-type]
    assert settings.weights == tmp_path / "radar_vae" / "diffusion_pytorch_model.safetensors"
    assert (settings.latent_channels, settings.fps, settings.dtype) == (128, 20.0, "float32")
    assert settings.constructor == {
        "network_config": {"z_dim": 128, "doppler_representation": "phase_plus_a"},
        "sample_posterior": False,
        "apply_validity_mask": True,
        "spatial_compression_factor": 16,
        "temporal_compression_factor": 1,
    }


def test_a_bfloat16_codec_policy_is_bound_and_constructed_in_bfloat16(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A DiT trained on bfloat16 radar latents (GTC Berlin Nano + front radar) reads them back with a bfloat16 codec."""
    import torch

    import cosmos_framework.runtime.manifests.radar_tokenizer as manifest

    snapshot = _snapshot(tmp_path, bundle=_bundle(dtype="bfloat16"), model={"radar_tokenizer": {"dtype": "bfloat16"}})
    assert radar.published_radar_tokenizer_settings(snapshot).dtype == "bfloat16"  # type: ignore[arg-type]
    seen: dict[str, Any] = {}

    class _Codec:
        latent_ch = 128

        def __init__(self, **kwargs: Any) -> None:
            seen.update(kwargs)

    monkeypatch.setattr(manifest, "RadarTokenizerInterface", _Codec)
    radar.load_snapshot_radar_tokenizer(snapshot, device="cpu")  # type: ignore[arg-type]
    assert seen["dtype"] is torch.bfloat16
    with pytest.raises(ValueError, match="tokenizer.dtype disagrees"):
        radar.published_radar_tokenizer_settings(
            _snapshot(tmp_path, bundle=_bundle(dtype="bfloat16"), model={"radar_tokenizer": {"dtype": "float32"}})  # type: ignore[arg-type]
        )


def test_a_checkpoint_without_the_bundle_fails_by_name(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="publishes no radar tokenizer bundle"):
        radar.published_radar_tokenizer_settings(_snapshot(tmp_path, bundle=None))  # type: ignore[arg-type]


def test_contradictory_declarations_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="latent channels disagree"):
        radar.published_radar_tokenizer_settings(_snapshot(tmp_path, bundle=_bundle(latent_channels=64)))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fps disagrees"):
        radar.published_radar_tokenizer_settings(_snapshot(tmp_path, bundle=_bundle(fps=10.0)))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="float32 or bfloat16 codec policy"):
        radar.published_radar_tokenizer_settings(_snapshot(tmp_path, bundle=_bundle(dtype="float16")))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tokenizer.temporal_compression_factor disagrees"):
        radar.published_radar_tokenizer_settings(
            _snapshot(tmp_path, bundle=_bundle(temporal_compression_factor=2))  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="Unsupported published radar tokenizer"):
        radar.published_radar_tokenizer_settings(
            _snapshot(tmp_path, bundle=_bundle(), model={"radar_tokenizer": {"_target": "other"}})  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="real checkpoint loading"):
        radar.published_radar_tokenizer_settings(
            _snapshot(  # type: ignore[arg-type]
                tmp_path,
                bundle=_bundle(),
                model={"radar_tokenizer": {"_target": "radar_tokenizer_interface", "load_checkpoint": False}},
            )
        )


def test_the_codec_is_constructed_from_the_local_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import cosmos_framework.runtime.manifests.radar_tokenizer as manifest

    seen: dict[str, Any] = {}

    class _Codec:
        latent_ch = 128

        def __init__(self, **kwargs: Any) -> None:
            seen.update(kwargs)

    monkeypatch.setattr(manifest, "RadarTokenizerInterface", _Codec)
    codec = radar.load_snapshot_radar_tokenizer(_snapshot(tmp_path, bundle=_bundle()), device="cpu")  # type: ignore[arg-type]
    assert isinstance(codec, _Codec)
    assert seen["vae_path"].endswith("radar_vae/diffusion_pytorch_model.safetensors")
    assert seen["bucket_name"] == "" and seen["object_store_credential_path_pretrained"] is None
    assert (
        seen["device"] == "cpu" and seen["network_config"]["z_dim"] == 128 and seen["temporal_compression_factor"] == 1
    )
    _Codec.latent_ch = 64
    with pytest.raises(ValueError, match="do not match the snapshot"):
        radar.load_snapshot_radar_tokenizer(_snapshot(tmp_path, bundle=_bundle()), device="cpu")  # type: ignore[arg-type]
