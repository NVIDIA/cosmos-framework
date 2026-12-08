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

"""LR-to-HR requests through the framework inference entry (legacy a51298a600c).

The recording executor stands in for the model: it establishes the request-to-output wiring (request build, raw
``[LR, HR]`` batch, raw batch entry, output crop and save), not model parity.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from cosmos_framework.data.generator.conditioning.data_and_condition import (
    INFERENCE_RAW_VISION_RETAINED_ITEMS_KEY,
)
from cosmos_framework.inference import inferencer, runner
from cosmos_framework.inference.inferencer import Inferencer
from cosmos_framework.inference.loading.mot import DiffusersSnapshot
from cosmos_framework.inference.preprocessing.omni_requests import OmniSampleOverrides
from cosmos_framework.inference.runner_test import RecordingPipeline
from cosmos_framework.runtime.manifests.wan2pt2 import Wan2pt2VAEInterface

pytestmark = [pytest.mark.L0, pytest.mark.CPU]


class _VisionTokenizer(Wan2pt2VAEInterface):
    """Runtime route stand-in; the raw batch entry below never encodes."""

    spatial_compression_factor: int = 16
    temporal_compression_factor: int = 4
    encode_chunk_frames: dict[str, int] = {"544": 8, "1080": 8}  # noqa: RUF012

    def __init__(self) -> None:
        pass

    def get_output_range(self) -> str:
        return "[-1,1]"  # the Wan decoder's declaration, which the save path normalizes by


def _sr_snapshot(root: Path, *, inference_capabilities_enabled: bool = True) -> DiffusersSnapshot:
    capability = {
        "modality": "image2image",
        "hr_resolution": "1080",
        "num_frames": 1,
        "tokenizer_resolution": "1080",
        "lr_resolution": "544",
    }
    return DiffusersSnapshot(
        root,
        {
            "model": {
                "config": {
                    "resolution": "720",
                    "input_caption_key": "ai_caption",
                    "parallelism": {"precision": "bfloat16"},
                    "tokenizer": {
                        "temporal_compression_factor": 4,
                        "spatial_compression_factor": 16,
                        "encode_chunk_frames": {"544": 8, "1080": 8},
                    },
                    "diffusion_expert_config": {"patch_spatial": 2},
                    "max_num_tokens_after_packing": 13_312,
                    "rectified_flow_inference_config": {"shift": 7.0},
                    "high_resolution": {
                        "enabled": True,
                        "inference_capabilities_enabled": inference_capabilities_enabled,
                        "sr_workflow": "sequence_lr_conditioning",
                        "capabilities": [capability],
                    },
                    "vlm_config": {"model_name": "nvidia/Cosmos3-Nano-Reasoner", "use_system_prompt": False},
                    "video_temporal_causal": False,
                    "sound_gen": False,
                }
            }
        },
        {"dtype": "bfloat16"},
        {},
        {},
    )


def _sr_executor(root: Path, calls: list[tuple[dict[str, Any], dict[str, Any]]], **snapshot: Any) -> Any:
    executor = RecordingPipeline(_sr_snapshot(root, **snapshot))
    setattr(
        executor,
        "pipeline",
        SimpleNamespace(
            input_caption_key="ai_caption",
            input_video_key="video",
            input_image_key="images",
            tokenizer_vision_gen=_VisionTokenizer(),
            llm_special_tokens={"eos_token_id": 0, "start_of_generation": 1, "end_of_generation": 2},
            _derive_include_end_of_generation_token=lambda: False,
            config=SimpleNamespace(
                video_temporal_causal=False,
                sound_gen=False,
                max_num_tokens_after_packing=13_312,
                diffusion_expert_config=SimpleNamespace(patch_spatial=2),
                high_resolution=SimpleNamespace(sr_workflow="sequence_lr_conditioning"),
            ),
            net=SimpleNamespace(),
            decode=lambda latent: latent,
        ),
    )

    def generate(data: dict[str, Any], **options: Any) -> dict[str, list[torch.Tensor]]:
        calls.append((data, options))
        # The HR canvas: content rows at -1 (black), the LR bucket's padding rows at +1 (white).
        hr = torch.full((1, 3, 1, 1088, 1920), -1.0, dtype=torch.bfloat16)  # [1,C,T,H,W]
        hr[..., 1080:, :] = 1.0
        return {"vision": [hr]}

    def unexpected(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("LR-to-HR requests must use the raw batch entry")

    setattr(executor, "generate_samples_from_batch", generate)
    setattr(executor, "generate", unexpected)
    setattr(executor, "generate_latents", unexpected)
    return executor


def _sr_request(tmp_path: Path, **fields: Any) -> Path:
    # A 960x540 vertical ramp, so the reflected padding rows of the 544-row LR bucket are distinguishable.
    rows = torch.arange(540, dtype=torch.int64).remainder(256).to(torch.uint8)  # [H_lr]
    Image.fromarray(rows[:, None, None].expand(540, 960, 3).numpy()).save(tmp_path / "lr.png")
    path = tmp_path / "sample.json"
    request = {
        "name": "sample",
        "prompt": "A red cube.",
        "model_mode": "image2image",
        "resolution": "1080",
        "aspect_ratio": "16,9",
        "num_frames": 1,
        "seed": 5,
        "lr_vision_path": "lr.png",
        **fields,
    }
    path.write_text(json.dumps(request))
    return path


@pytest.mark.parametrize("entry", ["file", "runner"])
def test_image_sr_request_runs_the_lr_hr_raw_batch_and_saves_the_cropped_content(tmp_path: Path, entry: str) -> None:
    calls: list[tuple[dict[str, Any], dict[str, Any]]] = []
    executor = _sr_executor(tmp_path, calls)
    request = _sr_request(tmp_path)
    output = tmp_path / "output"

    results = (
        Inferencer.from_executor(cast(Any, executor)).run([request], output)
        if entry == "file"
        else runner.run_inference([request], output, device="cpu", pipeline=cast(Any, executor))
    )

    assert len(results) == len(calls) == 1 and results[0].status == "success", results
    data, options = calls[0]
    lr, hr = data["images"]  # vision items [LR, HR]
    assert tuple(lr.shape) == (1, 3, 1, 544, 960) and lr.dtype == torch.bfloat16
    # The 960x540 source fills the top of the 544-row LR bucket; the last 4 rows reflect the content above.
    assert torch.equal(lr[..., 540:, :], lr[..., 535:539, :].flip(-2))
    assert tuple(hr.shape) == (1, 3, 1, 1088, 1920)
    assert data["num_vision_items_per_sample"] == [2]
    assert data["vision_tokenizer_resolution"] == ["544", "1080"]
    assert data[INFERENCE_RAW_VISION_RETAINED_ITEMS_KEY] == []
    (plan,) = data["sequence_plan"]
    assert plan.condition_frame_indexes_vision == []
    assert plan.share_vision_temporal_positions
    assert plan.vision_spatial_position_scales == [(1088 / 544, 1920 / 960), None]
    assert options["shift"] == 7.0 and options["seed"] == [5]
    # image2image saves a lossless PNG, as the original _save_vision did.
    saved = output / "sample" / "vision.png"
    assert results[0].outputs[0].files == [saved]
    with Image.open(saved) as picture:
        # The 960x540 LR content of the 960x544 bucket becomes the 1920x1080 HR content of the 1920x1088 canvas.
        assert picture.size == (1920, 1080)
        assert max(picture.getextrema(), key=lambda extrema: extrema[1])[1] < 128
    receipt = json.loads((output / "sample" / "sample_outputs.json").read_text())
    assert receipt["args"]["vision_tokenizer_resolution"] == "1080"
    assert receipt["args"]["lr_resolution"] == "544"


def test_training_only_capability_is_refused_before_generation(tmp_path: Path) -> None:
    calls: list[tuple[dict[str, Any], dict[str, Any]]] = []
    executor = _sr_executor(tmp_path, calls, inference_capabilities_enabled=False)
    output = tmp_path / "output"

    with pytest.raises(ValueError, match="All 1 inference samples were skipped"):
        Inferencer.from_executor(cast(Any, executor)).run([_sr_request(tmp_path)], output, skip_invalid_samples=True)

    assert calls == []
    receipt = json.loads(next(output.rglob("sample_outputs.json")).read_text())
    assert receipt["status"] == "skip"
    assert "training and architecture validation only" in str(receipt["message"])


def test_i2v_sr_uses_the_text_and_lr_video_without_the_original_source_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cosmos_framework.inference.preprocessing import super_resolution

    calls: list[tuple[dict[str, Any], dict[str, Any]]] = []
    executor = _sr_executor(tmp_path, calls)
    config = executor.snapshot.config["model"]["config"]
    config["high_resolution"]["capabilities"] = [
        {
            "modality": "image2video",
            "hr_resolution": "1080",
            "num_frames": 17,
            "tokenizer_resolution": "1080",
            "lr_resolution": "544",
        }
    ]
    config["max_num_tokens_after_packing"] = -1
    executor.pipeline.config.max_num_tokens_after_packing = -1

    def generate(data: dict[str, Any], **options: Any) -> dict[str, list[torch.Tensor]]:
        calls.append((data, options))
        return {"vision": [torch.zeros(1, 3, 17, 1088, 1920, dtype=torch.bfloat16)]}

    setattr(executor, "generate_samples_from_batch", generate)
    Image.new("RGB", (64, 36)).save(tmp_path / "source.png")
    (tmp_path / "lr.mp4").touch()
    refuse = AssertionError("the HR pass must not load the source image")
    monkeypatch.setattr(inferencer, "load_conditioning_image", lambda *args, **kwargs: (_ for _ in ()).throw(refuse))
    monkeypatch.setattr(
        inferencer, "load_prompt_upsampling_image", lambda *args, **kwargs: (_ for _ in ()).throw(refuse)
    )
    loaded: list[tuple[Path, dict[str, Any]]] = []

    def load_lr(path: Path, **kwargs: Any) -> torch.Tensor:
        loaded.append((path, kwargs))
        return torch.full((3, 17, 544, 960), 0.5)  # [C,T,H_lr,W_lr]

    monkeypatch.setattr(super_resolution, "load_super_resolution_source", load_lr)
    monkeypatch.setattr(super_resolution, "probe_super_resolution_source_size", lambda _path: (960, 540))
    saved: list[torch.Tensor] = []

    def save_vision(vision: torch.Tensor, vision_file: Path, **kwargs: Any) -> list[Path]:
        # Records the saved clip; the video writer itself is pinned by the media tests.
        saved.append(vision)
        return [vision_file]

    monkeypatch.setattr(inferencer, "_save_vision", save_vision)
    request = _sr_request(
        tmp_path,
        model_mode="image2video",
        num_frames=17,
        fps=24,
        vision_path="source.png",
        lr_vision_path="lr.mp4",
    )

    results = Inferencer.from_executor(cast(Any, executor)).run([request], tmp_path / "output")

    assert len(results) == len(calls) == 1 and results[0].status == "success", results
    ((path, kwargs),) = loaded
    assert path.name == "lr.mp4"
    assert kwargs == {
        "expected_width": 960,
        "expected_height": 544,
        "target_fps": 24.0,
        "num_frames": 17,
        "adapter_source_size": None,
    }
    data, _ = calls[0]
    lr, hr = data["video"]  # vision items [LR, HR]
    assert tuple(lr.shape) == (1, 3, 17, 544, 960) and lr.dtype == torch.bfloat16
    assert torch.all(lr == 0.5) and tuple(hr.shape) == (1, 3, 17, 1088, 1920)
    assert [size.reshape(-1).tolist() for size in data["image_size"]] == [
        [544, 960, 544, 960],
        [1088, 1920, 1088, 1920],
    ]
    assert data["num_vision_items_per_sample"] == [2]
    assert data["vision_tokenizer_resolution"] == ["544", "1080"]
    (plan,) = data["sequence_plan"]
    assert plan.condition_frame_indexes_vision == []
    assert plan.share_vision_temporal_positions
    assert plan.vision_spatial_position_scales == [(1088 / 544, 1920 / 960), None]
    assert "sr_lr_pixels" not in data
    assert "_prompt_upsampling_images" not in data
    # The HR pass keeps the request's text prompt; only the source image is left out.
    (caption,) = data["ai_caption"]
    assert caption.startswith("A red cube.")
    # The 960x540 LR content of the 960x544 bucket crops the 1920x1088 HR canvas to 1920x1080.
    assert [tuple(vision.shape) for vision in saved] == [(3, 17, 1080, 1920)]


def _refuse_lr_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    from cosmos_framework.inference.preprocessing import super_resolution

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the LR source must not load before the runtime checks pass")

    monkeypatch.setattr(super_resolution, "load_super_resolution_source", refuse)


# legacy: inference_test.py::test_explicit_route_batching_rejects_unsupported_runtime_tokenizer_before_data_loading
@pytest.mark.parametrize("failure", ["tokenizer", "route"])
def test_runtime_tokenizer_failures_are_refused_before_data_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    calls: list[tuple[dict[str, Any], dict[str, Any]]] = []
    executor = _sr_executor(tmp_path, calls)
    if failure == "tokenizer":
        executor.pipeline.tokenizer_vision_gen = SimpleNamespace(encode_chunk_frames={"544": 8, "1080": 8})
    else:
        executor.pipeline.tokenizer_vision_gen.encode_chunk_frames = {"480": 24}
    _refuse_lr_loading(monkeypatch)

    with pytest.raises(ValueError, match="Wan2.2 vision tokenizer|not available at runtime"):
        Inferencer.from_executor(cast(Any, executor)).run([_sr_request(tmp_path)], tmp_path / "output")

    assert calls == []


def test_runtime_packed_token_check_uses_the_loaded_pipeline_geometry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # legacy: inference.py:_compute_num_tokens_for_sample read the loaded model's tokenizer and patch size. The
    # published settings (2x2 patches) give 2550 + 2 packed tokens and pass planning; the loaded pipeline's 1x1
    # patches give 8160 (HR) + 2040 (LR) + 2 = 10202, which its own limit refuses before any LR media loads.
    calls: list[tuple[dict[str, Any], dict[str, Any]]] = []
    executor = _sr_executor(tmp_path, calls)
    executor.pipeline.config.diffusion_expert_config.patch_spatial = 1
    executor.pipeline.config.max_num_tokens_after_packing = 5_000
    _refuse_lr_loading(monkeypatch)

    with pytest.raises(ValueError, match="requires at least 10202 packed tokens"):
        Inferencer.from_executor(cast(Any, executor)).run([_sr_request(tmp_path)], tmp_path / "output")

    assert calls == []


@pytest.mark.parametrize("explicit_route", [False, True])
def test_sample_data_adds_explicit_route_metadata_without_changing_legacy_data(
    tmp_path: Path, explicit_route: bool
) -> None:
    # legacy: inference_test.py::test_explicit_route_sample_data_adds_tokenizer_metadata_without_changing_legacy_data
    calls: list[tuple[dict[str, Any], dict[str, Any]]] = []
    owner = Inferencer.from_executor(cast(Any, _sr_executor(tmp_path, calls)))
    _sr_request(tmp_path)
    fields: dict[str, Any] = {
        "name": "sample",
        "output_dir": tmp_path / "raw",
        "prompt": "A red cube.",
        "resolution_template": "Requested {height}x{width}.",
        "seed": 5,
    }
    if explicit_route:
        fields |= {
            "model_mode": "image2image",
            "resolution": "1080",
            "aspect_ratio": "16,9",
            "num_frames": 1,
            "lr_vision_path": str(tmp_path / "lr.png"),
        }
        width, height = 1920, 1088
    else:
        fields |= {"model_mode": "text2image", "resolution": "480", "aspect_ratio": "16,9", "num_frames": 1}
        width, height = 832, 480
    sample = OmniSampleOverrides.model_validate(fields).build_sample(model_config=owner.settings)

    out = owner.sample_data(sample)

    hr = out["images"][-1]
    assert tuple(hr.shape) == (1, 3, 1, height, width)
    assert f"Requested {height}x{width}" in out["ai_caption"][0]
    assert "output_canvas_plan" not in out
    if explicit_route:
        assert out["vision_tokenizer_resolution"] == ["544", "1080"]
        assert out[INFERENCE_RAW_VISION_RETAINED_ITEMS_KEY] == []
        assert out["num_vision_items_per_sample"] == [2]
    else:
        assert "vision_tokenizer_resolution" not in out
        assert INFERENCE_RAW_VISION_RETAINED_ITEMS_KEY not in out
        assert "num_vision_items_per_sample" not in out
    assert calls == []


@pytest.mark.parametrize("mixed_batch", [False, True])
def test_sr_batch_preparation_runs_no_collective_beside_the_error_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mixed_batch: bool
) -> None:
    # legacy: unit_tests/test_high_resolution_workflow.py::test_sr_batch_preparation_runs_no_collective_beside_the_error_sync
    # A rank that fails earlier in the block goes straight to the error sync, so peers must not wait in another
    # collective: the SR checks (here the no-mix refusal of a caller-owned batch) run no collective of their own.
    calls: list[tuple[dict[str, Any], dict[str, Any]]] = []
    executor = _sr_executor(tmp_path, calls)
    owner = Inferencer.from_executor(cast(Any, executor))
    _sr_request(tmp_path)
    common: dict[str, Any] = {"output_dir": tmp_path / "raw", "prompt": "A red cube.", "seed": 5, "num_frames": 1}
    sr_sample = OmniSampleOverrides.model_validate(
        common
        | {
            "name": "sr",
            "model_mode": "image2image",
            "resolution": "1080",
            "aspect_ratio": "16,9",
            "lr_vision_path": str(tmp_path / "lr.png"),
        }
    ).build_sample(model_config=owner.settings)
    # An image edit of the same source: it shares every per-batch attribute and the conditioning family the batch
    # validator checks first, so only the SR no-mix rule tells the two apart.
    plain_sample = OmniSampleOverrides.model_validate(
        common
        | {
            "name": "plain",
            "model_mode": "image2image",
            "vision_path": str(tmp_path / "lr.png"),
            "shift": sr_sample.shift,
        }
    ).build_sample(model_config=owner.settings)
    raw = owner.sample_data(sr_sample)
    monkeypatch.setattr(inferencer, "sync_distributed_errors", lambda *args, **kwargs: contextlib.nullcontext())
    # Rank 0 of a two-rank group whose ranks form one FSDP shard group, as the legacy test's shard mesh: each rank is
    # its own replica (cp = cfgp = 1), so a collective that a world size above one could add would be caught. The
    # rank queries answer locally; the collective under test is forbidden.
    shard_mesh = SimpleNamespace(size=lambda: 2, get_group=lambda: object())
    executor.pipeline.parallel_dims = SimpleNamespace(dp_shard=2, cp_size=1, cfgp_size=1, dp_shard_mesh=shard_mesh)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda *args, **kwargs: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *args, **kwargs: 2)
    for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK"):
        monkeypatch.delenv(name, raising=False)
    assert (owner.num_replicas, owner.is_writer) == (2, True)
    all_reduce = Mock(side_effect=AssertionError("unexpected collective"))
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)

    if mixed_batch:
        with pytest.raises(ValueError, match="Cannot mix LR-to-HR and non-SR requests in one batch"):
            owner.generate_prepared_batch([sr_sample, plain_sample], raw, save_outputs=False)
        assert calls == []
    else:
        assert owner.generate_prepared_batch([sr_sample], raw, save_outputs=False) == []
        assert len(calls) == 1
    all_reduce.assert_not_called()


def test_sample_data_rejects_an_hr_output_size_the_loaded_vae_cannot_encode_exactly(tmp_path: Path) -> None:
    # legacy: inference_test.py::test_explicit_route_sample_data_rejects_size_not_divisible_by_vae_factor. Every preset
    # HR bucket is 16-aligned, so a loaded VAE with a 128-pixel stride makes the 1920x1088 HR canvas unencodable.
    calls: list[tuple[dict[str, Any], dict[str, Any]]] = []
    executor = _sr_executor(tmp_path, calls)
    executor.pipeline.tokenizer_vision_gen.spatial_compression_factor = 128
    owner = Inferencer.from_executor(cast(Any, executor))
    _sr_request(tmp_path)
    sample = OmniSampleOverrides.model_validate(
        {
            "name": "sample",
            "output_dir": tmp_path / "raw",
            "prompt": "A red cube.",
            "seed": 5,
            "model_mode": "image2image",
            "resolution": "1080",
            "aspect_ratio": "16,9",
            "num_frames": 1,
            "lr_vision_path": str(tmp_path / "lr.png"),
        }
    ).build_sample(model_config=owner.settings)

    with pytest.raises(
        ValueError, match="HR output size 1920x1088 must be divisible by the VAE spatial compression factor 128"
    ):
        owner.sample_data(sample)

    assert calls == []
