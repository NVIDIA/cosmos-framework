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

"""The component loader applies the original's vision-codec flags right after the codec is built (RF-033-4)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from cosmos_framework.data.generator.conditioning.superresolution_helpers import (
    sequence_lr_conditioning_enabled,
)
from cosmos_framework.inference.loading import pipeline as loading
from cosmos_framework.inference.loading.mot import DiffusersSnapshot
from cosmos_framework.inference.loading.mot_test import _write_snapshot_metadata
from cosmos_framework.inference.optimization.vae_compile import VisionCodecOptions

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


def _loader_fakes(monkeypatch: pytest.MonkeyPatch) -> tuple[object, list[dict[str, Any]], list[str]]:
    order: list[str] = []
    codec = SimpleNamespace(name="codec")
    monkeypatch.setattr(
        loading, "load_mot_network", lambda *args, **kwargs: order.append("network") or SimpleNamespace()
    )
    # ``_load_components`` imports the codec class locally; the class object is the same, so patch it there.
    from cosmos_framework.inference.codecs.wan import WanVideoCodec

    monkeypatch.setattr(
        WanVideoCodec, "from_pretrained", classmethod(lambda cls, *args, **kwargs: order.append("codec") or codec)
    )
    configured: list[dict[str, Any]] = []

    def configure_vision_codec(received: Any, **kwargs: Any) -> None:
        order.append("configure")
        configured.append({"codec": received, **kwargs})

    monkeypatch.setattr(loading, "configure_vision_codec", configure_vision_codec)
    monkeypatch.setattr(loading, "load_snapshot_processor", lambda *args, **kwargs: SimpleNamespace(tokenizer="tok"))
    return codec, configured, order


def _snapshot(tmp_path: Path) -> DiffusersSnapshot:
    _write_snapshot_metadata(tmp_path)
    snapshot = DiffusersSnapshot.from_pretrained(tmp_path)
    snapshot.config["model_type"] = "fake"  # route the text tokenizer through the patched processor loader
    return snapshot


def test_load_components_applies_the_codec_flags_after_the_codec_and_before_the_tokenizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codec, configured, order = _loader_fakes(monkeypatch)
    options = VisionCodecOptions(use_vae_decode_compile=True)
    components = loading._load_components(
        _snapshot(tmp_path),
        SimpleNamespace(resolution="480"),
        device="cpu",
        vision_codec=options,
        output_dir=tmp_path / "out",
        sample_resolution="256",
        sample_aspect_ratio="4,3",
        model_resolution="480",
    )
    assert components.video_tokenizer is codec and order == ["network", "codec", "configure"]
    assert configured == [
        {
            "codec": codec,
            "options": options,
            "output_dir": tmp_path / "out",
            "sample_resolution": "256",
            "sample_aspect_ratio": "4,3",
            "model_resolution": "480",
        }
    ]


def test_load_components_gives_the_taehv_decoder_the_published_tokenizers_object_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # legacy: inference.py:OmniInference._create reads the TAEHV Super weights with the tokenizer's own bucket and credential
    _, configured, _ = _loader_fakes(monkeypatch)
    snapshot = _snapshot(tmp_path)
    object_store = {"bucket_name": "checkpoints", "object_store_credential_path_pretrained": "credentials/s3.secret"}
    snapshot.config["model"] = {"config": {"tokenizer": dict(object_store)}}
    options = VisionCodecOptions(use_taehv_super_decoder=True)
    loading._load_components(
        snapshot, SimpleNamespace(resolution="480"), device="cpu", vision_codec=options, output_dir=tmp_path
    )
    assert configured[0]["options"] is options
    assert {name: configured[0][name] for name in object_store} == object_store


def test_load_components_passes_the_published_codec_policy_to_the_codec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The codec gets the published temporal bucketing policy explicitly (root block, else the packaged Edge document)
    instead of reading the root config itself, which Edge's root cannot supply (RF-030 loading follow-up, 2026-10-23)."""
    _loader_fakes(monkeypatch)
    received: list[dict[str, Any]] = []
    from cosmos_framework.inference.codecs.wan import WanVideoCodec

    monkeypatch.setattr(
        WanVideoCodec,
        "from_pretrained",
        classmethod(lambda cls, *args, **kwargs: received.append(dict(kwargs)) or SimpleNamespace(name="codec")),
    )
    policy = {"encode_chunk_frames": {"256": 68, "480": 24, "720": 12}, "encode_exact_durations": [17, 61, 73]}

    nano_like = _snapshot(tmp_path)
    nano_like.config["model"] = {"config": {"tokenizer": dict(policy)}}
    loading._load_components(nano_like, SimpleNamespace(resolution="480"), device="cpu")
    assert received[-1]["encode_chunk_frames"] == {"256": 68, "480": 24, "720": 12}
    assert received[-1]["encode_exact_durations"] == [17, 61, 73]
    assert received[-1]["dtype"] is torch.bfloat16 and received[-1]["device"] == "cpu"

    edge_like = _snapshot(tmp_path)
    edge_like.config.pop("model")
    edge_like.config["model_type"] = "cosmos3_edge"
    loading._load_components(edge_like, SimpleNamespace(resolution="480"), device="cpu")
    assert received[-1]["encode_chunk_frames"] == {"256": 68, "480": 24}
    assert received[-1]["encode_exact_durations"] == [17, 61, 73]

    # The loader-test snapshot carries a model block without a tokenizer block: the original interface's defaults.
    loading._load_components(_snapshot(tmp_path), SimpleNamespace(resolution="480"), device="cpu")
    assert received[-1]["encode_chunk_frames"] == {"256": 68, "480": 24, "720": 8}
    assert received[-1]["encode_exact_durations"] is None


def test_load_components_passes_the_model_resolution_through_without_a_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The pipeline config's ``resolution`` is a training default ("512", absent from the geometry table), never the
    # compiled encoder's: the hook sees exactly what the caller resolved (None here), the guard below refuses it.
    _, configured, _ = _loader_fakes(monkeypatch)
    loading._load_components(
        _snapshot(tmp_path),
        SimpleNamespace(resolution="512"),
        device="cpu",
        vision_codec=VisionCodecOptions(use_vae_decode_compile=True),
        output_dir=tmp_path,
    )
    assert configured[0]["model_resolution"] is None


def test_load_mot_inference_refuses_encode_compile_without_a_resolution_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cosmos_framework.inference.optimization.vae_compile import ENCODE_COMPILE_RESOLUTION_MESSAGE

    monkeypatch.setattr(
        loading.DiffusersSnapshot, "from_pretrained", classmethod(lambda cls, *a, **k: pytest.fail("loaded"))
    )
    with pytest.raises(ValueError) as refused:
        loading.load_mot_inference(
            tmp_path, device="cpu", vision_codec=VisionCodecOptions(use_vae_encode_compile=True), output_dir=tmp_path
        )
    assert str(refused.value) == ENCODE_COMPILE_RESOLUTION_MESSAGE
    # Either resolution source satisfies the guard (the load itself is then attempted).
    for resolved in ({"sample_resolution": "256"}, {"model_resolution": "720"}):
        with pytest.raises(pytest.fail.Exception):
            loading.load_mot_inference(
                tmp_path,
                device="cpu",
                vision_codec=VisionCodecOptions(use_vae_encode_compile=True),
                output_dir=tmp_path,
                sample_resolution=resolved.get("sample_resolution"),
                model_resolution=resolved.get("model_resolution"),
            )


def test_load_mot_inference_refuses_a_missing_spare_gpu_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # RF-033-4 follow-up: the original's spare-GPU check (inference.py:3046-3051) with its text, here before any load
    # (the encode-compile precedent above); the placement itself checks again where it moves the codec.
    from cosmos_framework.inference.optimization.vae_placement import SPARE_GPU_MESSAGE

    monkeypatch.setattr(
        loading.DiffusersSnapshot, "from_pretrained", classmethod(lambda cls, *a, **k: pytest.fail("loaded"))
    )
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    options = VisionCodecOptions(use_separate_pipeline_vision_decode_gpu=True)
    with pytest.raises(RuntimeError) as refused:
        loading.load_mot_inference(
            tmp_path, device="cuda", vision_codec=options, output_dir=tmp_path, cp_size=2, cfgp_size=1
        )
    assert str(refused.value) == SPARE_GPU_MESSAGE.format(index=2, count=2)
    # With the spare GPU visible (index 1 < 2 GPUs) the load itself is attempted.
    with pytest.raises(pytest.fail.Exception):
        loading.load_mot_inference(tmp_path, device="cuda", vision_codec=options, output_dir=tmp_path)


def test_load_components_places_the_codec_on_the_spare_gpu_after_the_codec_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The original moved the VAE after applying the codec flags (:3036-3080 after :2977-3020); the owner rule reads the
    # global rank (0 without a process group) and the replica degrees; a compile-only load never calls the placement.
    codec, _, order = _loader_fakes(monkeypatch)
    placed: list[dict[str, Any]] = []

    def place_vision_codec_on_spare_gpu(received: Any, **kwargs: Any) -> None:
        order.append("place")
        placed.append({"codec": received, **kwargs})

    monkeypatch.setattr(loading, "place_vision_codec_on_spare_gpu", place_vision_codec_on_spare_gpu)
    components = loading._load_components(
        _snapshot(tmp_path),
        SimpleNamespace(resolution="480"),
        device="cuda:0",
        vision_codec=VisionCodecOptions(use_separate_pipeline_vision_decode_gpu=True),
        output_dir=tmp_path,
        cp_size=2,
        cfgp_size=1,
    )
    assert components.video_tokenizer is codec and order == ["network", "codec", "configure", "place"]
    assert placed == [{"codec": codec, "rank": 0, "cp_size": 2, "cfgp_size": 1, "inference_device": "cuda:0"}]
    placed.clear()
    _, _, order = _loader_fakes(monkeypatch)
    loading._load_components(
        _snapshot(tmp_path),
        SimpleNamespace(resolution="480"),
        device="cpu",
        vision_codec=VisionCodecOptions(use_vae_decode_compile=True),
        output_dir=tmp_path,
        model_resolution="480",
    )
    assert placed == [] and order == ["network", "codec", "configure"]


@pytest.mark.parametrize("options", [None, VisionCodecOptions()])
def test_load_components_leaves_the_codec_alone_without_active_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: VisionCodecOptions | None
) -> None:
    _, configured, order = _loader_fakes(monkeypatch)
    loading._load_components(_snapshot(tmp_path), SimpleNamespace(resolution="480"), device="cpu", vision_codec=options)
    assert configured == [] and order == ["network", "codec"]


def test_load_mot_inference_binds_the_codec_options_only_when_a_flag_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A flag-off load is byte-for-byte the pre-RF-033-4 call (the pre-existing runner_test nodes pin it).
    bound: list[dict[str, Any]] = []

    def build_mot_executor_from_hf(snapshot: Any, *, component_loader: Any, config: Any) -> str:
        bound.append(dict(component_loader.keywords))
        return "executor"

    monkeypatch.setattr(loading, "build_mot_executor_from_hf", build_mot_executor_from_hf)
    snapshot = _snapshot(tmp_path)  # built before the patch: _snapshot itself calls the real from_pretrained
    monkeypatch.setattr(loading.DiffusersSnapshot, "from_pretrained", classmethod(lambda cls, *a, **k: snapshot))
    monkeypatch.setattr(loading, "resolve_public_model", lambda source: source)
    import cosmos_framework.inference.config.hf as hf

    monkeypatch.setattr(hf, "pipeline_config_from_hf", lambda *a, **k: SimpleNamespace(resolution="256"))
    (tmp_path / "scheduler").mkdir(exist_ok=True)
    (tmp_path / "scheduler" / "scheduler_config.json").write_text("{}")
    loading.load_mot_inference(tmp_path, device="cpu")
    assert "vision_codec" not in bound[-1]
    loading.load_mot_inference(tmp_path, device="cpu", vision_codec=VisionCodecOptions(), output_dir=tmp_path)
    assert "vision_codec" not in bound[-1]
    options = VisionCodecOptions(use_vae_encode_compile=True)
    loading.load_mot_inference(
        tmp_path, device="cpu", vision_codec=options, output_dir=tmp_path, sample_resolution="480"
    )
    assert bound[-1]["vision_codec"] is options and bound[-1]["output_dir"] == tmp_path
    assert bound[-1]["sample_resolution"] == "480" and bound[-1]["sample_aspect_ratio"] is None


_SOUND_BLOCK = {
    "audio_channels": 2,
    "hop_size": 1920,
    "io_channels": 64,
    "latent_mean": None,
    "latent_std": None,
    "normalization_type": "none",
    "sample_rate": 48000,
}


def test_load_components_builds_the_sound_codec_from_the_snapshot_when_the_family_enables_sound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``sound_gen`` builds the AVAE codec from ``sound_tokenizer/`` with the published settings block, as the original
    ``set_up_tokenizers`` built its tokenizer with the model (RF-032-7 S1); without ``sound_gen`` nothing is built."""
    _loader_fakes(monkeypatch)
    received: list[dict[str, Any]] = []
    from cosmos_framework.inference.codecs.avae import AVAEAudioCodec

    sound_codec = SimpleNamespace(name="sound")
    monkeypatch.setattr(
        AVAEAudioCodec,
        "from_pretrained",
        classmethod(
            lambda cls, directory, **kwargs: received.append({"directory": directory, **kwargs}) or sound_codec
        ),
    )
    snapshot = _snapshot(tmp_path)
    snapshot.config["model"] = {"config": {"sound_tokenizer": dict(_SOUND_BLOCK)}}
    (tmp_path / "sound_tokenizer").mkdir()
    (tmp_path / "sound_tokenizer" / "config.json").write_text("{}")

    components = loading._load_components(snapshot, SimpleNamespace(resolution="480", sound_gen=True), device="cpu")

    assert components.sound_tokenizer is sound_codec
    assert received == [
        {"directory": tmp_path / "sound_tokenizer", "settings": _SOUND_BLOCK, "device": "cpu", "dtype": torch.bfloat16}
    ]
    without = loading._load_components(snapshot, SimpleNamespace(resolution="480", sound_gen=False), device="cpu")
    assert without.sound_tokenizer is None and len(received) == 1


def test_load_components_seeds_the_process_before_the_network_as_the_original_loader_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The process enters the network build seeded 0 as on the original's snapshot path (``common/init.py:225`` ``set_seed(0)``
    in ``_init_script``; S7 corrects S4's anchor ``model_loader.py:468``, the DCP-module branch an HF snapshot never takes); the
    construction-time draws and the AVAE bottleneck's ``randn_like`` on a sound encode (the V2VS prefix latents) follow from
    that state (RF-032-7 S4 / S7)."""
    import random

    import numpy as np

    _loader_fakes(monkeypatch)
    seeds_at_network_load: list[int] = []
    monkeypatch.setattr(
        loading,
        "load_mot_network",
        lambda *args, **kwargs: seeds_at_network_load.append(torch.initial_seed()) or SimpleNamespace(),
    )
    torch.manual_seed(12345)
    random.seed(12345)
    np.random.seed(12345)
    loading._load_components(_snapshot(tmp_path), SimpleNamespace(resolution="480"), device="cpu")
    assert seeds_at_network_load == [loading.LEGACY_LOADER_SEED] == [0]
    assert torch.initial_seed() == 0
    expected_random, expected_numpy = random.Random(0).random(), np.random.RandomState(0).random_sample()
    assert random.random() == expected_random and np.random.random_sample() == expected_numpy


def test_load_components_seeds_every_rank_with_zero_as_the_original_snapshot_path_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``common/init.py:225`` ``set_seed(0)`` runs on every rank with no rank offset (the by-rank seeding at
    ``model_loader.py:468`` is the DCP-module branch, ``inference.py:2907``, which an HF snapshot never takes: :2951 / :2958).
    On rank 1 the route must still enter the network build at seed 0 -- S4's ``by_rank=True`` gave rank 1 seed 1 and a different
    AVAE bottleneck noise on the V2VS prefix (RF-032-7 S7; 2-rank rows rg-M-cfgp2-v2vs / rg-M-cp2c1-v2vs)."""
    import random

    import numpy as np

    from cosmos_framework.parallelism import context as distributed

    _loader_fakes(monkeypatch)
    monkeypatch.setattr(distributed, "get_rank", lambda *args, **kwargs: 1)
    seeds_at_network_load: list[int] = []
    monkeypatch.setattr(
        loading,
        "load_mot_network",
        lambda *args, **kwargs: seeds_at_network_load.append(torch.initial_seed()) or SimpleNamespace(),
    )
    torch.manual_seed(12345)
    random.seed(12345)
    np.random.seed(12345)
    loading._load_components(_snapshot(tmp_path), SimpleNamespace(resolution="480"), device="cpu")
    assert seeds_at_network_load == [0]
    assert torch.initial_seed() == 0
    expected_random, expected_numpy = random.Random(0).random(), np.random.RandomState(0).random_sample()
    assert random.random() == expected_random and np.random.random_sample() == expected_numpy


def test_load_components_refuses_a_sound_family_whose_snapshot_ships_no_sound_tokenizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HF snapshot only (RF-032-7 D5): no registry or object-store fallback, no silent disable."""
    _loader_fakes(monkeypatch)
    snapshot = _snapshot(tmp_path)
    snapshot.config["model"] = {"config": {"sound_tokenizer": dict(_SOUND_BLOCK)}}
    with pytest.raises(FileNotFoundError, match="ships no sound tokenizer"):
        loading._load_components(snapshot, SimpleNamespace(resolution="480", sound_gen=True), device="cpu")
    (tmp_path / "sound_tokenizer").mkdir()
    (tmp_path / "sound_tokenizer" / "config.json").write_text("{}")
    snapshot.config["model"] = {"config": {"sound_tokenizer": None}}
    with pytest.raises(FileNotFoundError, match="ships no sound tokenizer"):
        loading._load_components(snapshot, SimpleNamespace(resolution="480", sound_gen=True), device="cpu")


@pytest.mark.parametrize("separate_reasoner_mlp", [False, True])
def test_published_loader_preserves_reasoner_mlp_sharding_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, separate_reasoner_mlp: bool
) -> None:
    import cosmos_framework.inference.config.hf as hf

    snapshot = _snapshot(tmp_path)
    monkeypatch.setattr(
        loading.DiffusersSnapshot, "from_pretrained", classmethod(lambda cls, *args, **kwargs: snapshot)
    )
    monkeypatch.setattr(loading, "resolve_public_model", lambda source: source)
    config = SimpleNamespace(resolution="256", parallelism=SimpleNamespace(fsdp_separate_reasoner_mlp=False))
    monkeypatch.setattr(hf, "pipeline_config_from_hf", lambda *args, **kwargs: config)
    constructed: list[Any] = []
    monkeypatch.setattr(
        loading, "build_mot_executor_from_hf", lambda snapshot, **kwargs: constructed.append(kwargs["config"])
    )
    (tmp_path / "scheduler").mkdir(exist_ok=True)
    (tmp_path / "scheduler/scheduler_config.json").write_text("{}")
    loading.load_mot_inference(tmp_path, device="cpu", fsdp_separate_reasoner_mlp=separate_reasoner_mlp)
    assert constructed == [config]
    assert config.parallelism.fsdp_separate_reasoner_mlp is separate_reasoner_mlp


def test_published_loader_builds_the_pipeline_with_the_published_high_resolution_capabilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Review tracked change note_82983374: Inferencer._run -> load_mot_inference -> pipeline_config_from_hf ->
    # build_mot_executor_from_hf. The real adapter must hand the executor a config whose high_resolution enables the
    # published sequence-LR capability, or prepare_sampling_batch refuses every LR-to-HR request.
    from cosmos_framework.inference.config.hf_fields_test import (
        _nano_scheduler_config,
        _nano_sr_model_config,
        _nano_transformer_config,
        _nano_vae_config,
    )

    snapshot = DiffusersSnapshot(tmp_path, _nano_sr_model_config(), _nano_transformer_config(), _nano_vae_config(), {})
    monkeypatch.setattr(
        loading.DiffusersSnapshot, "from_pretrained", classmethod(lambda cls, *args, **kwargs: snapshot)
    )
    monkeypatch.setattr(loading, "resolve_public_model", lambda source: source)
    constructed: list[Any] = []
    monkeypatch.setattr(
        loading, "build_mot_executor_from_hf", lambda snapshot, **kwargs: constructed.append(kwargs["config"])
    )
    (tmp_path / "scheduler").mkdir(exist_ok=True)
    (tmp_path / "scheduler/scheduler_config.json").write_text(json.dumps(_nano_scheduler_config()))

    loading.load_mot_inference(tmp_path, device="cpu")

    (config,) = constructed
    assert sequence_lr_conditioning_enabled(config)
    assert config.high_resolution.inference_capabilities_enabled
    assert [
        (capability.modality, capability.lr_resolution, capability.hr_resolution)
        for capability in config.high_resolution.capabilities
    ] == [("image2image", "544", "1080")]
    assert config.max_num_tokens_after_packing == 74_000


def test_published_loader_builds_the_visual_tower_and_binds_its_processor_only_on_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The original built the tower from the registry document's ``include_visual: true``; the published route builds it
    # from the caller's request: the resolved config drives load_mot_network, and the loader binds the snapshot's
    # multimodal processor to the pipeline it built (the shared constructor binds none on this route).
    from cosmos_framework.inference.config.hf_fields_test import (
        _nano_model_config,
        _nano_scheduler_config,
        _nano_transformer_config,
        _nano_vae_config,
    )

    snapshot = DiffusersSnapshot(tmp_path, _nano_model_config(), _nano_transformer_config(), _nano_vae_config(), {})
    monkeypatch.setattr(
        loading.DiffusersSnapshot, "from_pretrained", classmethod(lambda cls, *args, **kwargs: snapshot)
    )
    monkeypatch.setattr(loading, "resolve_public_model", lambda source: source)
    constructed: list[dict[str, Any]] = []

    def build_mot_executor_from_hf(snapshot: Any, **kwargs: Any) -> SimpleNamespace:
        constructed.append(kwargs)
        return SimpleNamespace(pipeline=SimpleNamespace())

    monkeypatch.setattr(loading, "build_mot_executor_from_hf", build_mot_executor_from_hf)
    requested: list[DiffusersSnapshot] = []
    monkeypatch.setattr(
        loading, "load_snapshot_vlm_processor", lambda received: requested.append(received) or "processor"
    )
    (tmp_path / "scheduler").mkdir(exist_ok=True)
    (tmp_path / "scheduler/scheduler_config.json").write_text(json.dumps(_nano_scheduler_config()))

    # A load without the tower is the pre-existing one: no processor is read from the snapshot or bound.
    plain_executor = loading.load_mot_inference(tmp_path, device="cpu")
    assert not hasattr(plain_executor.pipeline, "vlm_processor") and requested == []
    visual_executor = loading.load_mot_inference(tmp_path, device="cpu", include_visual=True)
    assert visual_executor.pipeline.vlm_processor == "processor" and requested == [snapshot]

    plain, visual = constructed
    assert plain["config"].vlm_config.model_instance["include_visual"] is False
    assert visual["config"].vlm_config.model_instance["include_visual"] is True
    # The component loader is the same either way: the tower is the resolved config's, not a loader option.
    keywords = {"device": "cpu", "dp_shard_size": 1, "cp_size": 1, "cfgp_size": 1}
    assert plain["component_loader"].keywords == keywords and visual["component_loader"].keywords == keywords
